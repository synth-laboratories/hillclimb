//! Doc 34 Phase 3b controller wiring for async trace analysts (`GepaOptions.analysts`).
//!
//! - **Launch.** After every applied core fact the controller asks
//!   [`AnalystLane::decide_launch`] (at most once per generation) and, on `Launch`, records
//!   the analyst and a frozen `RoleTurn(TraceAnalyst)` spec. `background_intents(&self)`
//!   offers every recorded spec; the engine launches each one once (it dedupes identical
//!   intents), so the spec must stay byte-stable until its finding lands.
//! - **Budget.** GEPA sees no cost pool, so the controller-side guard runs with an unlimited
//!   [`PoolView`]. The engine is the sole budget guard, and that is sufficient: it refuses a
//!   launch when the pool's headroom is below the analyst ceiling plus the next core
//!   generation's reserve (or the reservation fails), and answers at once with a dropped
//!   `Fact::Finding` ([`Finding::is_dropped`]) that frees the slot here. The drop is recorded
//!   in the engine's applied-findings log, so replay re-applies it at the same step without
//!   reading the live pool; a controller-side pool view would add a second, non-replayed
//!   input for the same decision.
//! - **Settle.** `Fact::Finding` passes the leakage filter (the shared [`HeldoutRecorder`]'s
//!   guard over the validation and final-test row ids and quoted held-out row content;
//!   refused outright once the recorder is full), then [`AnalystLane::settle`]; an accepted finding is
//!   appended to the findings index with its `applied_step` and the workspace version
//!   advances. Proposer inputs then carry `findings` and `workspace_version`.
//! - **Drops.** The engine notifies every drop it attributes to an analyst (refused launch,
//!   failed launch or settle). A spec older than [`STALE_GENERATIONS`] generations is still
//!   dropped here as a backstop (e.g. a crash-reopen drop from an older engine).
//! - **Freeze.** Once the controller freezes a policy the lane freezes; nothing launches.
//!
//! Strict parity refuses the option (`validate_config`), and the default (off) leaves every
//! input and checkpoint byte-identical.

use std::collections::{BTreeMap, BTreeSet};

use hillclimb_contracts::{EffectIntent, Finding, Role, RoleTurnSpec, Split, TrialRecord};
use hillclimb_opt_shared::leakage_recorder::HeldoutRecorder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    analysts::{
        AnalystLane, FindingDraft, LaunchDecision, PoolView, RunSignals, SettleOutcome,
    },
    workspace::{FindingEntry, TrainingScore},
    Decision, GepaController, Phase,
};

/// Generations after which an unsettled analyst is presumed dropped by the engine.
pub const STALE_GENERATIONS: u64 = 4;

/// Controller-side analyst state (checkpointed; empty when analysts are off).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalystState {
    pub lane: AnalystLane,
    /// Launch specs by analyst id, offered until settled, stale, or frozen.
    pub specs: BTreeMap<String, RoleTurnSpec>,
    /// The findings index, in apply order.
    pub findings: Vec<Finding>,
    pub workspace_version: u64,
    /// Analyst ids whose findings the leakage filter refused.
    pub rejected: Vec<String>,
    /// Core facts applied while analysts are on: the launch step clock.
    pub steps: u64,
    /// Validation / held-out row contents seen in applied trial traces (input and expected
    /// fields), the leakage filter's quote sources. Bounded by
    /// [`hillclimb_opt_shared::leakage_recorder::MAX_FORBIDDEN`].
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub heldout_quotes: BTreeSet<String>,
    /// Accepted findings held back while a fan-out round is open, so every proposal of one
    /// round sees the same findings; published by [`GepaController::analyst_step`] once the
    /// round closes.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<Finding>,
}


impl GepaController {
    pub(crate) fn analysts_on(&self) -> bool {
        self.options.analysts.enabled && !self.strict()
    }

    /// Findings accepted so far (index order).
    #[must_use]
    pub fn analyst_findings(&self) -> &[Finding] {
        &self.analysts.findings
    }

    /// `background_intents`: every launched-but-unsettled analyst spec, in id order. The
    /// engine skips the ones it already launched, so `limit` is not applied here.
    pub(crate) fn analyst_intents(&self) -> Vec<EffectIntent> {
        if !self.analysts_on() {
            return Vec::new();
        }
        self.analysts
            .specs
            .values()
            .cloned()
            .map(EffectIntent::RoleTurn)
            .collect()
    }

    /// Runs after every applied core fact: freeze, stale drop, launch decision. Returns the
    /// invariant check so `apply` can tail-call it.
    pub(crate) fn analyst_step(&mut self) -> Result<(), String> {
        use hillclimb_contracts::OptimizerController;
        if self.analysts_on() {
            self.analysts.steps += 1;
            if !self.fanout_round_open() {
                self.publish_pending_findings();
            }
            if matches!(self.phase, Phase::Freeze(_) | Phase::Complete) || self.selected.is_some()
            {
                if !self.analysts.lane.frozen {
                    self.analysts.lane.freeze();
                    self.analysts.specs.clear();
                }
            } else {
                self.maybe_launch_analyst()?;
            }
        }
        self.assert_invariants()
    }

    fn maybe_launch_analyst(&mut self) -> Result<(), String> {
        let generation = self.history.len() as u64;
        let stale: Vec<String> = self
            .analysts
            .specs
            .iter()
            .filter(|(_, spec)| {
                spec.input["generation"]
                    .as_u64()
                    .is_some_and(|g| g + STALE_GENERATIONS <= generation)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in stale {
            self.analysts.lane.drop_failed(&id);
            self.analysts.specs.remove(&id);
        }
        let signals = self.analyst_signals();
        let decision =
            self.analysts
                .lane
                .decide_launch(&self.options.analysts, &signals, PoolView::default());
        let LaunchDecision::Launch(trigger) = decision else {
            return Ok(());
        };
        let launched = self.analysts.lane.launch(
            &self.options.analysts,
            trigger,
            self.analysts.steps,
            generation,
            self.analysts.workspace_version,
        );
        let (policy_id, evidence) = match &self.generation {
            Some(current) => (
                current.parent.clone(),
                current
                    .evidence
                    .iter()
                    .filter(|record| TrainingScore::from_trial(record).is_ok())
                    .take(self.options.max_reflection_records.max(1))
                    .cloned()
                    .collect(),
            ),
            None => (self.config.seed_policy.clone(), Vec::new()),
        };
        let mut input = json!({
            "analyst_id": launched.id,
            "author": launched.author,
            "base_version": launched.base_version,
            "generation": generation,
            "trigger": trigger,
            "findings": self.analysts.findings.iter().map(|f| &f.title).collect::<Vec<_>>(),
        });
        if let Some(config) = self.options.roles.as_ref().and_then(|r| r.analyst.as_ref()) {
            input["role_config"] = serde_json::to_value(config).map_err(|e| e.to_string())?;
        }
        self.inject_analyst_workspace(self.generation.as_ref(), &mut input)?;
        self.analysts.specs.insert(
            launched.id,
            RoleTurnSpec {
                role: Role::TraceAnalyst,
                policy_id,
                evidence,
                input,
            },
        );
        Ok(())
    }

    fn analyst_signals(&self) -> RunSignals {
        let accepted: Vec<bool> = self
            .history
            .iter()
            .map(|item| item.decision == Decision::FrontierAccepted)
            .collect();
        RunSignals {
            generation: accepted.len() as u64,
            generations_since_front_change: accepted.iter().rev().take_while(|a| !**a).count()
                as u64,
            new_front_member: accepted.last().copied().unwrap_or(false),
            rejected_history: accepted.iter().map(|a| !a).collect(),
        }
    }

    /// Before a trial applies: remember a validation / held-out row's content (the trace's
    /// input and expected fields, long enough to quote) for the leakage filter.
    pub(crate) fn note_heldout_trial(&mut self, record: &TrialRecord) {
        if !self.analysts_on() || record.request.split == Split::TrainReflect {
            return;
        }
        HeldoutRecorder::new(&mut self.analysts.heldout_quotes).note_trace(&record.trace);
    }

    /// `apply(Fact::Finding)`: leakage filter, settle, append to the index.
    pub(crate) fn apply_finding(&mut self, finding: Finding) -> Result<(), String> {
        if !self.analysts_on() {
            return Err("GEPA received a background finding with analysts off".to_owned());
        }
        let step = finding.applied_step.unwrap_or(self.analysts.steps);
        self.analysts.specs.remove(&finding.id);
        // The engine dropped this analyst: free its slot and reservation now rather than
        // after `STALE_GENERATIONS`.
        if finding.is_dropped() {
            self.analysts.lane.drop_failed(&finding.id);
            return Ok(());
        }
        let heldout_ids = self.config.validation.iter().chain(&self.config.final_test).cloned();
        let draft = FindingDraft {
            title: finding.title,
            body_md: finding.body_md,
            refs: finding.refs,
            scratch_files: BTreeMap::new(),
        };
        let analysts = &mut self.analysts;
        let settled = HeldoutRecorder::new(&mut analysts.heldout_quotes).settle(
            &mut analysts.lane,
            &finding.id,
            draft,
            step,
            heldout_ids,
        );
        match settled {
            Ok(SettleOutcome::Accepted { finding, .. }) => {
                self.analysts.pending.push(finding);
                if !self.fanout_round_open() {
                    self.publish_pending_findings();
                }
            }
            Ok(SettleOutcome::Rejected { id, .. }) => self.analysts.rejected.push(id),
            Ok(SettleOutcome::Ignored { .. }) => {}
            // Full guard: refused (typed in the recorder), slot freed.
            Err(_) => self.analysts.rejected.push(finding.id),
        }
        Ok(())
    }

    /// True while a fan-out round (N > 1 proposals of one snapshot) is being requested or
    /// collected: findings that land now wait for the round to close.
    fn fanout_round_open(&self) -> bool {
        self.fanout_width() > 1 && matches!(self.phase, Phase::Propose)
    }

    fn publish_pending_findings(&mut self) {
        for finding in std::mem::take(&mut self.analysts.pending) {
            self.analysts.findings.push(finding);
            self.analysts.workspace_version += 1;
        }
    }

    /// Adds `findings` and `workspace_version` to a proposer input once a finding exists.
    pub(crate) fn inject_findings(&self, input: &mut Value) {
        if !self.analysts_on() || self.analysts.findings.is_empty() {
            return;
        }
        input["findings"] = json!(self.analysts.findings);
        input["workspace_version"] = json!(self.analysts.workspace_version);
    }

    /// Findings as workspace index entries (for the Phase 3a summary).
    pub(crate) fn finding_entries(&self) -> Vec<FindingEntry> {
        self.analysts
            .findings
            .iter()
            .map(|f| FindingEntry {
                id: f.id.clone(),
                author: f.author.clone(),
                base_version: f.base_version.to_string(),
                applied_step: f.applied_step,
                title: f.title.clone(),
                refs: f
                    .refs
                    .iter()
                    .filter_map(|r| serde_json::to_string(r).ok())
                    .collect(),
                body_md: f.body_md.clone(),
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "analyst_wiring_tests.rs"]
mod tests;
