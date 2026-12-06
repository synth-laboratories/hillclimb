//! GEPA online operator commands, candidate injection, and proposer episode slicing.

use hillclimb_contracts::{InterventionSpec, OptimizerController};
use serde_json::{json, Value};

use crate::{
    evaluate, frontier::canonical_pair, validate_config, Evaluation, GepaController, OperatorCommand, Panel, Phase,
    ProposerGuidance, Reflector,
};

/// Campaign step safety cap (not a user limit); proposer episodes without an explicit step
/// count run until spend, proposal, or evaluation limits end them.
const STEPS_SAFETY_CAP: u32 = 10_000;

/// Online changes refused while a proposal fan-out round is collecting: every turn of a
/// round must see the same snapshot and the same round width N.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanoutRefusal {
    /// A minibatch resize would change the snapshot the round's turns were asked against.
    MinibatchResize,
    /// A proposal limit change would change the round width N.
    ProposalLimit,
}

impl std::fmt::Display for FanoutRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let what = match self {
            Self::MinibatchResize => "minibatch resize",
            Self::ProposalLimit => "max_proposals change",
        };
        write!(f, "GEPA fan-out round is collecting; {what} must wait until the round closes")
    }
}

impl From<FanoutRefusal> for String {
    fn from(refusal: FanoutRefusal) -> Self {
        refusal.to_string()
    }
}

impl GepaController {
    /// Forks an admitted proposer barrier into a one-proposal, search-only episode.
    /// The host owns new run identity and checkpoint/effect custody.
    pub fn slice_proposal(&self) -> Result<Self, String> {
        if self.proposer_step().is_none() {
            return Err("GEPA slice requires a proposer barrier".into());
        }
        self.proposer_episode(Some(1), None, None, None, None, None)
    }

    /// Inherit measured parent rows and evaluate only newly requested rows.
    /// `steps: None` runs until a limit (`max_proposals`, `max_metric_calls`, spend) ends the
    /// episode, bounded only by the campaign safety cap. `max_metric_calls` counts new rollouts.
    pub fn proposer_episode(
        &self,
        steps: Option<u32>,
        minibatch: Option<usize>,
        guidance: Option<ProposerGuidance>,
        reflector: Option<Reflector>,
        max_proposals: Option<u32>,
        max_metric_calls: Option<usize>,
    ) -> Result<Self, String> {
        if self.selected.is_some() || matches!(self.phase, Phase::Complete | Phase::Freeze(_)) {
            return Err("GEPA intervention requires a training checkpoint".into());
        }
        let mut slice = self.clone();
        slice.config.final_test.clear();
        let completed =
            u32::try_from(slice.history.len()).map_err(|_| "GEPA generation count overflow")?;
        let steps = steps.unwrap_or_else(|| STEPS_SAFETY_CAP.saturating_sub(completed));
        slice.config.iterations = completed
            .checked_add(steps)
            .ok_or("GEPA slice generation count overflow")?;
        if steps == 0 || slice.config.iterations > STEPS_SAFETY_CAP {
            return Err(
                "GEPA slice requires positive steps within the campaign iteration limit".into(),
            );
        }
        let collecting = self.fanout.collecting();
        if let Some(size) = minibatch {
            if collecting && size != slice.config.minibatch {
                return Err(FanoutRefusal::MinibatchResize.into());
            }
            if size == 0 || size > slice.config.train.len() {
                return Err("slice minibatch must fit the training split".into());
            }
            slice.config.minibatch = size;
            if matches!(slice.phase, Phase::Propose) {
                slice.resize_proposer_minibatch(size)?;
            }
        }
        if let Some(limit) = max_proposals {
            if limit == 0 {
                return Err("max_proposals must be positive".into());
            }
            slice.options.max_proposals = Some(
                slice
                    .proposals_completed
                    .checked_add(limit)
                    .ok_or("proposal limit overflow")?,
            );
            if collecting && slice.fanout_width() != self.fanout_width() {
                return Err(FanoutRefusal::ProposalLimit.into());
            }
        }
        if let Some(calls) = max_metric_calls {
            if calls == 0 {
                return Err("max_metric_calls must be positive".into());
            }
            slice.options.max_search_rollouts = Some(
                slice
                    .search_rollouts
                    .checked_add(calls)
                    .ok_or("search rollout limit overflow")?,
            );
        }
        if let Some(value) = guidance {
            slice.options.guidance = value;
        }
        if let Some(value) = reflector {
            slice.options.reflector = value;
            // Explicit roles follow the override; a run without them keeps `roles = None`.
            if let Some(roles) = slice.options.roles.as_mut() {
                let backend = crate::roles::RoleBackend::from_legacy(value);
                if roles.proposer.legacy_reflector() != value {
                    roles.proposer.backend = backend;
                }
                if let Some(merger) = roles.merger.as_mut() {
                    if merger.legacy_reflector() != value {
                        merger.backend = backend;
                    }
                }
            }
        }
        slice.config.options = serde_json::to_value(&slice.options).map_err(|e| e.to_string())?;
        validate_config(&slice.config, &slice.options)?;
        slice.assert_invariants()?;
        Ok(slice)
    }

    fn resize_proposer_minibatch(&mut self, size: usize) -> Result<(), String> {
        let generation = self
            .generation
            .as_mut()
            .ok_or("missing proposer generation")?;
        let sampled = generation.minibatch.len();
        if size < sampled {
            generation.minibatch.truncate(size);
            generation.parent_scores.truncate(size);
            generation.partner_scores.truncate(size);
            generation
                .evidence
                .retain(|row| generation.minibatch.contains(&row.request.task_id));
        } else if size > sampled {
            let additional: Vec<_> = self
                .config
                .train
                .iter()
                .filter(|row| !generation.minibatch.contains(row))
                .take(size - sampled)
                .cloned()
                .collect();
            // GEPA-ALIGN ruling 1: a merge's bound needs partner scores on every added row.
            if let Some(partner) = generation.merge_partner.clone() {
                let extra = self
                    .partner_row_scores(&partner, &additional)
                    .ok_or("merge minibatch cannot grow onto rows the partner was not measured on")?;
                let generation = self.generation.as_mut().ok_or("missing proposer generation")?;
                generation.partner_scores.extend(extra);
            }
            let generation = self.generation.as_mut().ok_or("missing proposer generation")?;
            generation.minibatch.extend(additional.iter().cloned());
            self.phase = evaluate(Panel::ParentMinibatch, generation.parent.clone(), additional);
        }
        Ok(())
    }

    pub(crate) fn inject_candidate_impl(
        &mut self,
        parent: &str,
        intervention: InterventionSpec,
    ) -> Result<(), String> {
        if self.strict()
            || !matches!(self.phase, Phase::Propose)
            || self.generation()?.parent != parent
        {
            return Err("injection requires the active adaptive proposal parent".into());
        }
        let output = match intervention {
            InterventionSpec::PromptPatch(patch) => json!({"kind":"prompt_patch","patch":patch}),
            InterventionSpec::SourceEdit(patch) => json!({"kind":"source_edit","patch":patch}),
            InterventionSpec::HarnessPatch(patch) => json!({"kind":"harness_patch","patch":patch}),
            _ => return Err("unsupported GEPA intervention".into()),
        };
        self.phase = Phase::Materialize(self.validate_proposal(output)?);
        self.assert_invariants()
    }

    pub(crate) fn apply_operator_command(&mut self, command: Value) -> Result<(), String> {
        let command = serde_json::from_value(command)
            .map_err(|error| format!("invalid optimizer command: {error}"))?;
        match command {
            OperatorCommand::LockPareto { policy_id } => {
                if self.strict() || !self.frontier.points().iter().any(|p| p.policy == policy_id) {
                    return Err("lock requires an adaptive frontier member".into());
                }
                self.locked.insert(policy_id);
            }
            OperatorCommand::SetMinibatch { size } => {
                if self.strict() || !(1..=self.config.train.len()).contains(&size) {
                    return Err("invalid adaptive minibatch".into());
                }
                if self.fanout.collecting() && size != self.config.minibatch {
                    return Err(FanoutRefusal::MinibatchResize.into());
                }
                self.config.minibatch = size;
            }
            OperatorCommand::ForceMerge { left, right } => {
                if self.strict()
                    || left == right
                    || [&left, &right]
                        .iter()
                        .any(|id| !self.frontier.points().iter().any(|p| &p.policy == *id))
                {
                    return Err("merge requires two distinct adaptive frontier policies".into());
                }
                let generation = self
                    .generation
                    .as_mut()
                    .ok_or("merge requires an open generation")?;
                if !matches!(
                    self.phase,
                    Phase::Propose
                        | Phase::Evaluate(Evaluation {
                            panel: Panel::ParentMinibatch,
                            ..
                        })
                ) {
                    return Err("proposal already materializing or closed".into());
                }
                let partner = if generation.parent == left {
                    right
                } else if generation.parent == right {
                    left
                } else {
                    return Err("one merge member must be the evaluated parent".into());
                };
                let pair = canonical_pair(&generation.parent, &partner);
                // GEPA-ALIGN ruling 1: the merge bound uses the partner's scores on the rows.
                // Operator override: the parent's rows are already chosen, so a partner not
                // measured on every row keeps the parent-only bound (documented deviation).
                let ancestor = self.ancestry.find_lca(&generation.parent, &partner);
                let rows = generation.minibatch.clone();
                let partner_scores = self.partner_row_scores(&partner, &rows).unwrap_or_default();
                let generation = self
                    .generation
                    .as_mut()
                    .ok_or("merge requires an open generation")?;
                generation.merge_ancestor = ancestor;
                generation.partner_scores = partner_scores;
                generation.merge_partner = Some(partner);
                // A merge forced at the proposal barrier skips the parent panel that records
                // the pair, so record it here (version 1).
                if self.phase1_rules() {
                    self.merges_attempted.insert(pair);
                }
                // At the proposal barrier, `code_first` composes disjoint parents as code.
                if matches!(self.phase, Phase::Propose) {
                    self.try_compose_merge()?;
                }
            }
        }
        self.assert_invariants()
    }
}

#[cfg(test)]
#[path = "online_tests.rs"]
mod tests;
