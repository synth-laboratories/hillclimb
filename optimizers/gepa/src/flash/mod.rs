//! Flash scheduler planning for GEPA (doc 36): several candidates open at once.
//!
//! With `max_in_flight_candidates = K >= 2` (non-strict only; unset means K = 3 on a flash
//! run and 1 on a batch run) the controller keeps up to K
//! candidate lanes. Each lane runs one ordinary GEPA generation (parent minibatch, proposer,
//! materialize, child minibatch, optional confirmation, validation) by swapping its phase
//! and generation into the controller, so every per-candidate rule is the batch rule.
//! Lanes are created at apply time from the archive as it stands then (the configured
//! parent selector and sampler), which keeps `flash_plan` and `flash_cancel` pure.
//!
//! Identity: trial facts are keyed by their `TrialRequest`. Proposer turns are stamped with
//! their lane id (`input.flash.candidate`) and matched by intent in `apply_settled`, so
//! several proposers may be in flight; plain `apply` (no intent) falls back to the oldest
//! waiting lane, which is only exact with one turn in flight. Acceptance
//! is decided against the frontier at apply time. K = 1 never enters this module.

mod apply;
mod plan;
#[cfg(test)]
mod sim_tests;

use hillclimb_contracts::TrialRecord;
use serde::{Deserialize, Serialize};

use crate::{Decision, Generation, GepaController, GepaOptions, Panel, Phase, SearchMode, SearchStop};

pub(crate) const DEFAULT_DELTA_MAX: u64 = 2;
/// Lanes opened beyond K to pre-evaluate the next parent minibatch (W-MAPO pipeline).
pub(crate) const LOOKAHEAD_LANES: usize = 1;

/// Candidates open at once on a flash run that leaves `max_in_flight_candidates` unset
/// (W-GEPA-PLAN): two proposers plus one candidate evaluating; batch runs stay at 1.
pub(crate) const FLASH_DEFAULT_IN_FLIGHT: u32 = 3;
/// Unset and an explicit 1 serialize alike (the pre-flash-default bytes). An explicit 1
/// never creates a flash run, so reading it back as unset cannot widen a run's K.
pub(crate) fn is_unset_or_single(value: &Option<u32>) -> bool {
    matches!(value, None | Some(1))
}
pub(crate) fn default_delta_max() -> u64 {
    DEFAULT_DELTA_MAX
}
pub(crate) fn is_default_delta_max(value: &u64) -> bool {
    *value == DEFAULT_DELTA_MAX
}

/// How far a candidate's parent archive version may lag before validation spend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StalenessPolicy {
    /// Discard on any lag.
    Full,
    /// Discard when the lag exceeds `delta_max`.
    #[default]
    Guarded,
}

pub(crate) fn validate_options(options: &GepaOptions) -> Result<(), String> {
    match options.max_in_flight_candidates {
        Some(0) => return Err("GEPA max_in_flight_candidates must be positive".to_owned()),
        None | Some(1) => return Ok(()),
        Some(_) => {}
    }
    if options.mode == SearchMode::StrictGepaAiParity {
        return Err("strict GEPA parity runs one candidate at a time (no flash)".to_owned());
    }
    if options.proposal_fanout > 1 || options.analysts.enabled {
        return Err(
            "GEPA max_in_flight_candidates >= 2 excludes proposal_fanout and analysts".to_owned(),
        );
    }
    Ok(())
}

/// One open candidate: a GEPA generation with its own phase.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Lane {
    pub(crate) id: u64,
    /// Archive version when the parent was chosen.
    pub(crate) version: u64,
    /// Order of entry into the current Propose/Materialize phase (role/materialize owner).
    pub(crate) ticket: u64,
    pub(crate) phase: Phase,
    pub(crate) generation: Generation,
    /// Trial facts that arrived ahead of the lane's panel order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) pending: Vec<TrialRecord>,
    /// Rollout ids in `pending` already counted by another panel (one rollout, two lanes).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) shared: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct FlashState {
    /// Set by `begin_flash` (flash scheduler only): lanes run only on a flash run, so a
    /// batch run with `max_in_flight_candidates >= 2` behaves exactly as K = 1 (FIX 6).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) engaged: bool,
    /// True while search runs on lanes (the controller's own phase is a placeholder).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) active: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) lanes: Vec<Lane>,
    #[serde(default)]
    pub(crate) next_lane: u64,
    #[serde(default)]
    pub(crate) next_ticket: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stopping: Option<SearchStop>,
    /// Out-of-order facts for the controller's own panels (seed validation, final test).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) main_pending: Vec<TrialRecord>,
    /// Transient: a lane's generation is swapped into the controller.
    #[serde(skip)]
    pub(crate) lane_ctx: bool,
    /// Transient: the swapped-in lane's shared rollout ids.
    #[serde(skip)]
    pub(crate) swapped_shared: Vec<String>,
}

impl FlashState {
    pub(crate) fn is_empty(&self) -> bool {
        !self.active
            && !self.engaged
            && self.lanes.is_empty()
            && self.next_lane == 0
            && self.next_ticket == 0
            && self.stopping.is_none()
            && self.main_pending.is_empty()
    }
}

impl GepaController {
    /// Non-strict and `max_in_flight_candidates >= 2`, or unset with fan-out and analysts
    /// off (flash default K): the run may use the flash scheduler.
    pub(crate) fn flash_capable(&self) -> bool {
        if self.strict() {
            return false;
        }
        match self.options.max_in_flight_candidates {
            Some(k) => k >= 2,
            None => self.options.proposal_fanout <= 1 && !self.options.analysts.enabled,
        }
    }

    /// K for the lane machine: the explicit option or the flash default.
    pub(crate) fn in_flight_bound(&self) -> usize {
        self.options.max_in_flight_candidates.unwrap_or(FLASH_DEFAULT_IN_FLIGHT) as usize
    }

    /// Flash-capable and engaged by `begin_flash`: the lane machine is in use. A batch run
    /// never engages, so its options cannot silently switch it onto lanes.
    pub(crate) fn flash_lanes(&self) -> bool {
        self.flash_capable() && self.flash.engaged
    }

    pub(crate) fn engage_flash(&mut self) {
        self.flash.engaged = self.flash_capable();
    }

    /// Lane machine in use and no lane is swapped in.
    pub(crate) fn flash_routing(&self) -> bool {
        self.flash_lanes() && !self.flash.lane_ctx
    }

    /// Archive version: accepted candidates so far (a pure function of the history).
    pub(crate) fn archive_version(&self) -> u64 {
        self.history
            .iter()
            .filter(|result| result.decision == Decision::FrontierAccepted)
            .count() as u64
    }

    pub(crate) fn stale(&self, lane_version: u64) -> bool {
        let lag = self.archive_version().saturating_sub(lane_version);
        match self.options.staleness_policy {
            StalenessPolicy::Full => lag > 0,
            StalenessPolicy::Guarded => lag > self.options.delta_max,
        }
    }

    /// Lanes at or past their proposer turn (a `Propose` lane counts only while its turn is in
    /// `view`); at most K of them, so lookahead lanes never widen the candidate bound.
    pub(crate) fn committed_lanes(&self, view: Option<&hillclimb_contracts::FlightView>) -> usize {
        self.flash
            .lanes
            .iter()
            .filter(|lane| match &lane.phase {
                Phase::Evaluate(e) => e.panel != Panel::ParentMinibatch,
                Phase::Propose => view.is_some_and(|view| {
                    view.entries.iter().any(|f| plan::role_candidate(&f.intent) == Some(lane.id))
                }),
                _ => true,
            })
            .count()
    }

    pub(crate) fn flash_invariants(&self) -> Option<Result<(), String>> {
        if !self.flash_routing() || !self.flash.active {
            return None;
        }
        let bound = self.in_flight_bound() + LOOKAHEAD_LANES;
        if self.generation.is_some() || self.flash.lanes.len() > bound || self.committed_lanes(None) > bound - LOOKAHEAD_LANES {
            return Some(Err("GEPA flash lanes exceed the candidate bound".to_owned()));
        }
        for lane in &self.flash.lanes {
            if let Phase::Evaluate(e) = &lane.phase {
                if e.records.len() >= e.tasks.len() {
                    return Some(Err(format!(
                        "GEPA flash lane {} evaluation cursor must address an unscored task",
                        lane.id
                    )));
                }
            }
        }
        Some(Ok(()))
    }
}
