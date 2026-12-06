//! GEPA visual state projection and deterministic synthetic proposer role.

use std::collections::BTreeMap;

use hillclimb_contracts::{OptimizerController, Role, RoleTurnSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{GenerationResult, GepaController, Phase, Proposal};

#[derive(Serialize)]
struct DecisionEvidence<'a> {
    evidence_id: String,
    #[serde(flatten)]
    result: &'a GenerationResult,
}

impl GepaController {
    pub(crate) fn build_visual(&self) -> Value {
        json!({
            "algorithm": Self::ALGORITHM_ID,
            "evidence_schema": "hillclimb.gepa-evidence.v1",
            "mode": self.options.mode,
            "generation": self.history.len(),
            "proposal_turns": self.proposals_completed,
            "phase": match &self.phase {
                Phase::Evaluate(evaluation) => json!(evaluation.panel),
                Phase::Propose => json!("propose"),
                Phase::Materialize(_) => json!("materialize"),
                Phase::Freeze(_) => json!("freeze"),
                Phase::Complete => json!("complete"),
            },
            "frontier": self.frontier.points(),
            "locked": self.locked,
            "seed_policy": self.config.seed_policy,
            "seed_validation_score": self.seed_validation_score,
            "instance_coverage": self.instance_coverage(),
            "decisions": self.history.iter().enumerate().map(|(index, result)| DecisionEvidence {
                evidence_id: format!("generation-{}", index + 1),
                result,
            }).collect::<Vec<_>>(),
            "search_rollouts": self.search_rollouts,
            "merge_invocations": self.merge_invocations,
            "stagnation_escapes": self.stagnation_escapes,
            "component_selector": self.options.component_selector,
            "minibatch_sampler": self.options.minibatch_sampler,
            "multi_objective_frontier": self.multi_objective.points(),
            "selected_policy": self.selected,
            "final_scores": self.final_scores,
            "seed_final_scores": self.seed_final_scores,
            "search_stop_reason": self.stop_reason,
        })
    }
}

#[derive(Deserialize)]
struct SyntheticInput {
    prompt_lever: String,
    generation: u32,
    /// Present only for fan-out rounds; variants keep proposals of one snapshot distinct.
    #[serde(default)]
    fanout: Option<SyntheticFanout>,
}

#[derive(Deserialize)]
struct SyntheticFanout {
    index: u32,
}

/// Responds to GEPA turns for the deterministic synthetic profile.
pub fn synthetic_role(spec: &RoleTurnSpec) -> Result<Value, String> {
    if !matches!(
        spec.role,
        Role::ReflectiveProposer | Role::SystemAwareMerger
    ) {
        return Err(format!("unsupported synthetic GEPA role {:?}", spec.role));
    }
    let input: SyntheticInput = serde_json::from_value(spec.input.clone())
        .map_err(|error| format!("invalid synthetic GEPA input: {error}"))?;
    serde_json::to_value(Proposal::PromptPatch(BTreeMap::from([(
        input.prompt_lever,
        match input.fanout.filter(|fanout| fanout.index > 0) {
            None => format!(
                "Improved synthetic classification policy for generation {}.",
                input.generation + 1
            ),
            Some(fanout) => format!(
                "Improved synthetic classification policy for generation {} (variant {}).",
                input.generation + 1,
                fanout.index
            ),
        },
    )])))
    .map_err(|error| format!("cannot encode synthetic GEPA proposal: {error}"))
}
