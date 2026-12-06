//! Proposal fan-out (doc 34 Phase 5a): one generation snapshot feeds N role turns.
//!
//! With `proposal_fanout = N > 1` the controller asks N proposers against the same
//! generation (parent, minibatch evidence, archive). Receipts arrive in request order;
//! the first is materialized and evaluated as a normal generation, and the rest are queued
//! and evaluated one by one against the same snapshot. Every transition is a pure function
//! of the ordered facts, so a replay reproduces the archive. N = 1 keeps the original
//! single-proposal path and serializes no fan-out state.

use std::collections::VecDeque;

use hillclimb_contracts::{EffectIntent, RoleTurnSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{Decision, Generation, GepaController, Phase, SearchMode};

pub(crate) fn default_fanout() -> u32 {
    1
}

pub(crate) fn is_single(value: &u32) -> bool {
    *value == 1
}

/// Fan-out round state. Empty (and not serialized) whenever no round is in flight.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Fanout {
    /// Outputs received for the current snapshot, in request order. `None` is a failed turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    received: Vec<Option<Value>>,
    /// The generation every proposal in the round was asked against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    snapshot: Option<Generation>,
    /// Received proposals still waiting for their own generation, in request order.
    #[serde(default, skip_serializing_if = "VecDeque::is_empty")]
    queue: VecDeque<Option<Value>>,
}

impl Fanout {
    pub(crate) fn is_idle(&self) -> bool {
        self.received.is_empty() && self.snapshot.is_none() && self.queue.is_empty()
    }

    /// True while some, but not all, proposals of a round have arrived.
    pub(crate) fn collecting(&self) -> bool {
        !self.received.is_empty()
    }

    pub(crate) fn received_len(&self) -> usize {
        self.received.len()
    }
}

impl GepaController {
    /// Proposals requested from the current snapshot. Strict parity always asks for one.
    pub(crate) fn fanout_width(&self) -> usize {
        if self.options.mode == SearchMode::StrictGepaAiParity {
            return 1;
        }
        let width = self.options.proposal_fanout.max(1);
        let width = match self.options.max_proposals {
            Some(limit) => width.min(limit.saturating_sub(self.proposals_completed).max(1)),
            None => width,
        };
        width as usize
    }

    /// The role turn for proposal `index` of the current snapshot. N = 1 is `role_spec`.
    pub(crate) fn fanout_spec(&self, index: usize) -> Result<RoleTurnSpec, String> {
        let mut spec = self.role_spec()?;
        self.inject_findings(&mut spec.input);
        let width = self.fanout_width();
        if width > 1 {
            spec.input["fanout"] = json!({"index": index, "count": width});
        }
        Ok(spec)
    }

    /// Role turns still owed for the current snapshot, starting at `next()`.
    pub(crate) fn fanout_role_batch(&self, limit: usize) -> Result<Vec<EffectIntent>, String> {
        let width = self.fanout_width();
        if width < 2 || !matches!(self.phase, Phase::Propose) {
            return Ok(Vec::new());
        }
        (self.fanout.received.len()..width)
            .take(limit)
            .map(|index| self.fanout_spec(index).map(EffectIntent::RoleTurn))
            .collect()
    }

    /// Applies one proposer outcome (`None` = `ProposalFailed`) in request order.
    pub(crate) fn receive_proposal(&mut self, output: Option<Value>) -> Result<(), String> {
        let width = self.fanout_width();
        self.fanout.received.push(output);
        if self.fanout.received.len() < width {
            return Ok(());
        }
        // `proposals_completed` moves only once the round closes, so every turn of the
        // round sees the same inputs.
        let mut received: VecDeque<_> = std::mem::take(&mut self.fanout.received).into();
        self.proposals_completed = self
            .proposals_completed
            .saturating_add(u32::try_from(received.len()).unwrap_or(u32::MAX));
        let first = received.pop_front().ok_or("GEPA fan-out round is empty")?;
        if !received.is_empty() {
            self.fanout.snapshot = Some(self.generation()?.clone());
            self.fanout.queue = received;
        }
        self.process_proposal(first)
    }

    fn process_proposal(&mut self, output: Option<Value>) -> Result<(), String> {
        let Some(output) = output else {
            if self.strict() {
                return Err("strict GEPA parity cannot skip a failed proposal".to_owned());
            }
            return self.finish_generation(Decision::ProposalFailed, None, None);
        };
        match self.validate_proposal(output) {
            Ok(intervention) => match self.screen_proposal(&intervention) {
                None => {
                    self.phase = Phase::Materialize(intervention);
                    Ok(())
                }
                Some(reason) => {
                    self.finish_generation(Decision::ProposalMalformed, None, Some(reason))
                }
            },
            Err(error) if self.strict() => Err(error),
            Err(reason) => self.finish_generation(Decision::ProposalMalformed, None, Some(reason)),
        }
    }

    /// Starts the next queued proposal against the round's snapshot. Returns false when the
    /// queue is empty or the run can no longer afford another generation, which drops it.
    pub(crate) fn resume_fanout(&mut self) -> Result<bool, String> {
        let Some(snapshot) = self.fanout.snapshot.clone() else {
            return Ok(false);
        };
        let required = if self.phase1_rules() {
            crate::admission::generation_reserve(
                snapshot.minibatch.len(),
                self.config.train.len(),
                self.config.validation.len(),
                self.options.confirm_full_train,
            )
        } else {
            snapshot.minibatch.len() + self.config.validation.len()
        };
        let affordable = self.history.len() < self.config.iterations as usize
            && self.can_schedule(required);
        let next = if affordable {
            self.fanout.queue.pop_front()
        } else {
            None
        };
        let Some(output) = next else {
            self.fanout = Fanout::default();
            return Ok(false);
        };
        if self.fanout.queue.is_empty() {
            self.fanout.snapshot = None;
        }
        self.generation = Some(snapshot);
        self.phase = Phase::Propose;
        self.process_proposal(output)?;
        Ok(true)
    }
}
