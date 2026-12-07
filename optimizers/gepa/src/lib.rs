//! GEPA's search controller. See docs/09-FIRST-PASS-HANDOFF-CORE-GEPA-MIPROV2-GELO.md §6.1.

mod admission;
mod early_reject;
mod fanout;
pub mod analysts;
mod analyst_wiring;
mod frontier;
mod merge_ancestry;
#[cfg(test)]
mod merge_ancestry_tests;
mod merge;
mod minibatch;
#[cfg(test)]
mod minibatch_props_tests;
mod online;
mod phase4;
mod python_random;
mod reflection;
pub mod roles;
mod component_selector;
mod stagnation;
mod visuals;
mod validate;
mod flash;
pub(crate) use validate::validate_config;
pub mod candidate;
pub mod crossover;
pub mod objectives;
pub mod selectors;
pub mod summary;
pub mod workspace;
pub mod reflection_evidence;
mod workspace_input;

pub use merge::{MergePlan, MergeProposer, PolicyAncestry};
pub use reflection::{parse_guidance_toml, ProposerGuidance, RoleGuidance};
pub use component_selector::{ComponentSelector, EpochShuffledSampler, MinibatchSamplerMode};
pub use stagnation::StagnationEscape;
pub use visuals::synthetic_role;

use minibatch::Sampler;
use python_random::PythonRandom;
use std::collections::{BTreeMap, BTreeSet};

use hillclimb_contracts::{
    EffectIntent, Fact, InterventionSpec, OptimizerController, SearchConfig, Split, TrialRecord,
    TrialRequest,
};
use hillclimb_opt_shared::{
    fix_break::RowDelta,
    pareto::{MultiObjectiveFront, ParetoFront, ValidationPoint},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Adaptive,
    StrictGepaAiParity,
}

pub use hillclimb_opt_shared::roles::Reflector;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GepaOptions {
    pub mode: SearchMode,
    pub reflector: Reflector,
    pub prompt_lever: String,
    pub prompt_levers: Vec<String>,
    pub harness_levers: BTreeSet<String>,
    /// Require exact edits against this one harness file.
    pub source_file: Option<String>,
    pub fresh_training_reviews: bool,
    pub paired_final: bool,
    pub merge_every: Option<u32>,
    pub auto_merge: bool,
    pub max_proposals: Option<u32>,
    pub max_search_rollouts: Option<usize>,
    pub max_reflection_records: usize,
    pub confirm_full_train: bool,
    pub usage_tiebreak: bool,
    pub minibatch_early_stop: bool,
    pub component_selector: ComponentSelector,
    pub minibatch_sampler: MinibatchSamplerMode,
    pub lca_merge: bool,
    pub max_merge_invocations: Option<u32>,
    pub stagnation_escape_after: Option<u32>,
    pub retain_best_mean: bool,
    pub multi_objective_front: bool,
    pub objective_reward_floor: Option<f64>,
    pub objective_cost_ceiling_micros: Option<u64>,
    pub guidance: ProposerGuidance,
    /// Per-role configuration (doc 34 Phase 2). `None` maps `reflector` onto every role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roles: Option<roles::GepaRoles>,
    /// Non-strict only: inject the Phase 3a workspace summary into proposer inputs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub workspace_summary: bool,
    /// Non-strict only: proposals requested from one generation snapshot (doc 34 Phase 5a).
    #[serde(
        default = "fanout::default_fanout",
        skip_serializing_if = "fanout::is_single"
    )]
    pub proposal_fanout: u32,
    /// Non-strict only (doc 34 Phase 4): parent selection strategy. Default: leader cover.
    #[serde(default, skip_serializing_if = "is_default")]
    pub parent_selector: selectors::ParentSelector,
    /// Non-strict only: per-row cost tie-break, cost ceiling, opt-in full front.
    #[serde(default, skip_serializing_if = "is_default")]
    pub objectives: objectives::ObjectivesConfig,
    /// Non-strict only: reject a proposal whose content hash matches a known candidate.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reject_duplicates: bool,
    /// Non-strict only: how the reflection step picks its lever. Default: round robin.
    #[serde(default, skip_serializing_if = "is_default")]
    pub component_selection: candidate::ComponentSelection,
    /// Proposer per-row evidence detail. Default `auto`: full outside strict, compact under it.
    #[serde(default, skip_serializing_if = "is_default")]
    pub reflection_evidence: reflection_evidence::ReflectionEvidence,
    /// Non-strict only: how a merge produces its child. Default `llm`: today's merger turn.
    #[serde(default, skip_serializing_if = "is_default")]
    pub crossover: crossover::CrossoverMode,
    #[serde(default, skip_serializing_if = "is_default")] // Non-strict only (Phase 3b).
    pub analysts: analysts::AnalystOptions,
    /// Non-strict only (Phase 5b): reject a child minibatch at its first provable loss.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub early_reject: bool,
    /// Non-strict only (doc 36 flash): candidates open at once. Unset: 1 on a batch run and
    /// `flash::FLASH_DEFAULT_IN_FLIGHT` on a flash run (when fan-out and analysts are off).
    #[serde(default, skip_serializing_if = "flash::is_unset_or_single")]
    pub max_in_flight_candidates: Option<u32>,
    /// Flash only: discard a candidate whose parent archive version lags (`full`: any lag).
    #[serde(default, skip_serializing_if = "is_default")]
    pub staleness_policy: flash::StalenessPolicy,
    #[serde(default = "flash::default_delta_max", skip_serializing_if = "flash::is_default_delta_max")]
    pub delta_max: u64,
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

impl Default for GepaOptions {
    fn default() -> Self {
        Self {
            mode: SearchMode::Adaptive,
            reflector: Reflector::DirectReflector,
            prompt_lever: "stage2_system".to_owned(),
            prompt_levers: Vec::new(),
            harness_levers: BTreeSet::new(),
            source_file: None,
            fresh_training_reviews: false,
            paired_final: false,
            merge_every: None,
            auto_merge: true,
            max_proposals: None,
            max_search_rollouts: None,
            max_reflection_records: 8,
            confirm_full_train: false,
            usage_tiebreak: false,
            minibatch_early_stop: true,
            component_selector: ComponentSelector::RoundRobin,
            minibatch_sampler: MinibatchSamplerMode::Adaptive,
            lca_merge: false,
            max_merge_invocations: None,
            stagnation_escape_after: None,
            retain_best_mean: true,
            multi_objective_front: false,
            objective_reward_floor: None,
            objective_cost_ceiling_micros: None,
            guidance: ProposerGuidance::default(),
            roles: None,
            workspace_summary: false,
            proposal_fanout: 1,
            parent_selector: selectors::ParentSelector::default(),
            objectives: objectives::ObjectivesConfig::default(),
            reject_duplicates: false,
            component_selection: candidate::ComponentSelection::default(),
            reflection_evidence: reflection_evidence::ReflectionEvidence::Auto,
            crossover: crossover::CrossoverMode::Llm,
            analysts: Default::default(),
            early_reject: false,
            max_in_flight_candidates: None,
            staleness_policy: flash::StalenessPolicy::default(),
            delta_max: flash::DEFAULT_DELTA_MAX,
        }
    }
}

impl GepaOptions {
    /// Preset configuring native Rust `hillclimb-gepa` for `gepa-ai` parity-plus semantics:
    /// round-robin component rotation, epoch-shuffled minibatches, LCA merge enabled,
    /// mid-batch early-stop, and best-mean archive preservation.
    #[must_use]
    pub fn gepa_ai_preset() -> Self {
        Self {
            component_selector: ComponentSelector::RoundRobin,
            minibatch_sampler: MinibatchSamplerMode::EpochShuffled,
            auto_merge: true,
            lca_merge: true,
            max_merge_invocations: Some(5),
            minibatch_early_stop: true,
            retain_best_mean: true,
            ..Self::default()
        }
    }

    pub(crate) fn levers(&self) -> Vec<String> {
        if self.prompt_levers.is_empty() {
            vec![self.prompt_lever.clone()]
        } else {
            self.prompt_levers.clone()
        }
    }

    /// Effective role configuration: explicit `roles`, or the legacy `reflector` mapping.
    pub fn resolved_roles(&self) -> Result<roles::GepaRoles, String> {
        roles::GepaRoles::resolve(self.reflector, self.roles.as_ref()).map_err(|e| e.to_string())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "patch",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(crate) enum Proposal {
    PromptPatch(BTreeMap<String, String>),
    HarnessPatch(BTreeMap<String, String>),
    SourceEdit(hillclimb_contracts::SourceEdit),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Panel {
    SeedValidation,
    ParentMinibatch,
    ChildMinibatch,
    ParentConfirmation,
    ChildConfirmation,
    ChildValidation,
    FinalTest,
    SeedFinalTest,
}

impl Panel {
    pub(crate) fn split(self) -> Split {
        match self {
            Self::SeedValidation | Self::ChildValidation => Split::ValPareto,
            Self::ParentMinibatch
            | Self::ChildMinibatch
            | Self::ParentConfirmation
            | Self::ChildConfirmation => Split::TrainReflect,
            Self::FinalTest | Self::SeedFinalTest => Split::FinalTest,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Evaluation {
    pub(crate) panel: Panel,
    pub(crate) policy: String,
    pub(crate) tasks: Vec<String>,
    pub(crate) records: Vec<TrialRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Phase {
    Evaluate(Evaluation),
    Propose,
    Materialize(InterventionSpec),
    Freeze(String),
    Complete,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Generation {
    pub(crate) parent: String,
    #[serde(default)]
    pub(crate) lever: String,
    #[serde(default)]
    pub(crate) selected_levers: Vec<String>,
    pub(crate) merge_partner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) merge_ancestor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stagnation_escape: Option<Value>,
    pub(crate) child: Option<String>,
    pub(crate) minibatch: Vec<String>,
    pub(crate) parent_scores: Vec<f64>,
    /// A merge's partner scores on `minibatch`, row-aligned (empty for a mutation).
    #[serde(default)]
    pub(crate) partner_scores: Vec<f64>,
    pub(crate) child_minibatch_sum: f64,
    pub(crate) confirmation_scores: Vec<f64>,
    pub(crate) evidence: Vec<TrialRecord>,
    pub(crate) deltas: Vec<RowDelta>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Decision {
    PerfectParent,
    ProposalMalformed,
    PreparationRejected,
    MinibatchRejected,
    ConfirmationRejected,
    BudgetDeferred,
    FrontierRejected,
    FrontierAccepted,
    ProposalFailed,
    /// Flash only: the parent archive moved past the staleness bound before validation.
    StaleDiscarded,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ValidationComparison {
    pub(crate) examples: usize,
    pub(crate) parent_mean: f64,
    pub(crate) child_mean: f64,
    pub(crate) delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) child_frontier_coverage: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct GenerationResult {
    pub(crate) parent: String,
    #[serde(default)]
    pub(crate) lever: String,
    pub(crate) merge_partner: Option<String>,
    pub(crate) child: Option<String>,
    pub(crate) minibatch: Vec<String>,
    pub(crate) deltas: Vec<RowDelta>,
    pub(crate) decision: Decision,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rejection_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) validation: Option<ValidationComparison>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GepaController {
    config: SearchConfig,
    options: GepaOptions,
    phase: Phase,
    frontier: ParetoFront<String>,
    #[serde(default)]
    multi_objective: MultiObjectiveFront<String>,
    #[serde(default)]
    ancestry: PolicyAncestry,
    #[serde(default)]
    locked: BTreeSet<String>,
    #[serde(default)]
    lever_cursors: BTreeMap<String, usize>,
    #[serde(default)]
    merges_attempted: BTreeSet<(String, String)>,
    /// Tried merge triplets `(low, high, ancestor)` (GEPA-ALIGN ruling 3).
    #[serde(default)]
    merge_triplets: BTreeSet<(String, String, String)>,
    #[serde(default)]
    merge_invocations: u32,
    #[serde(default)]
    stagnation_escapes: u32,
    #[serde(default)]
    known_train_scores: BTreeMap<String, BTreeMap<String, f64>>,
    /// Every measured train score per policy and row, never cleared (unlike
    /// `known_train_scores`, which saturated cycles reset): the merge acceptance bound reads
    /// the partner's scores from here (GEPA-ALIGN ruling 1).
    #[serde(default)]
    measured_train_scores: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default)]
    proposals_completed: u32,
    #[serde(default)]
    seed_diversity_branches: u32,
    generation: Option<Generation>,
    history: Vec<GenerationResult>,
    search_rollouts: usize,
    sampler: Sampler,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    epoch_sampler: Option<EpochShuffledSampler>,
    selected: Option<String>,
    #[serde(default)]
    seed_validation_score: Option<f64>,
    final_scores: Vec<f64>,
    #[serde(default)]
    seed_final_scores: Vec<f64>,
    #[serde(default)]
    stop_reason: Option<SearchStop>,
    /// Rule set for this run (see `admission.rs`). Absent in checkpoints written before
    /// Phase 1, which resume with version 0.
    #[serde(default)]
    semantics_version: u32,
    /// Training rollouts not counted toward `max_search_rollouts` because the run already
    /// measured that policy on that row (version 1).
    #[serde(default)]
    replayed_rollouts: usize,
    /// Proposal fan-out round in flight (see `fanout.rs`); absent when idle.
    #[serde(default, skip_serializing_if = "fanout::Fanout::is_idle")]
    fanout: fanout::Fanout,
    /// Phase 4 objectives: per-row outcomes of archived policies (objectives on only).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    row_outcomes: BTreeMap<String, Vec<objectives::RowOutcome>>,
    /// Phase 4 duplicate screening (`reject_duplicates` only).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    lineages: BTreeMap<String, Vec<InterventionSpec>>,
    #[serde(default, skip_serializing_if = "is_default")]
    duplicates: candidate::DuplicateRegistry,
    #[serde(default, skip_serializing_if = "is_default")]
    component_ledger: candidate::ComponentLedger,
    #[serde(default, skip_serializing_if = "is_default")]
    analysts: analyst_wiring::AnalystState,
    /// Flash candidate lanes (doc 36); empty unless the run engaged the flash lane machine.
    #[serde(default, skip_serializing_if = "flash::FlashState::is_empty")]
    flash: flash::FlashState,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SearchStop {
    #[serde(alias = "round_limit")]
    StepLimit,
    ProposalLimit,
    RolloutLimit,
    AllParentsTrainingExhausted,
    SaturatedFrontier,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum OperatorCommand {
    #[serde(rename = "gepa_force_merge")]
    ForceMerge { left: String, right: String },
    #[serde(rename = "gepa_set_minibatch")]
    SetMinibatch { size: usize },
    #[serde(rename = "gepa_lock_pareto")]
    LockPareto { policy_id: String },
}

impl OptimizerController for GepaController {
    const ALGORITHM_ID: &'static str = "gepa";

    fn new(config: SearchConfig) -> Result<Self, String> {
        let options = if config.options.is_null() {
            GepaOptions::default()
        } else {
            serde_json::from_value::<GepaOptions>(config.options.clone())
                .map_err(|error| format!("invalid GEPA options: {error}"))?
        };
        validate_config(&config, &options)?;
        let strict = options.mode == SearchMode::StrictGepaAiParity;
        let tie_preserving = strict || !options.usage_tiebreak;
        let mut ancestry = PolicyAncestry::new();
        ancestry.record_seed(&config.seed_policy);
        let epoch_sampler = (!strict
            && options.minibatch_sampler == MinibatchSamplerMode::EpochShuffled)
            .then(|| EpochShuffledSampler::new(config.seed));
        let controller = Self {
            phase: evaluate(
                Panel::SeedValidation,
                config.seed_policy.clone(),
                config.validation.clone(),
            ),
            locked: Default::default(),
            lever_cursors: BTreeMap::new(),
            merges_attempted: BTreeSet::new(),
            merge_triplets: BTreeSet::new(),
            merge_invocations: 0,
            stagnation_escapes: 0,
            known_train_scores: BTreeMap::new(),
            measured_train_scores: BTreeMap::new(),
            proposals_completed: 0,
            seed_diversity_branches: 0,
            frontier: ParetoFront::new(config.validation.len(), tie_preserving)?,
            multi_objective: MultiObjectiveFront::new(),
            ancestry,
            sampler: if strict {
                Sampler::Strict {
                    random: PythonRandom::new(config.seed),
                    epoch: Vec::new(),
                }
            } else {
                Sampler::Adaptive(config.seed)
            },
            epoch_sampler,
            config,
            options,
            generation: None,
            history: Vec::new(),
            search_rollouts: 0,
            selected: None,
            seed_validation_score: None,
            final_scores: Vec::new(),
            seed_final_scores: Vec::new(),
            stop_reason: None,
            semantics_version: admission::CURRENT_SEMANTICS_VERSION,
            replayed_rollouts: 0,
            fanout: Default::default(),
            row_outcomes: BTreeMap::new(),
            lineages: BTreeMap::new(),
            duplicates: Default::default(),
            component_ledger: Default::default(),
            analysts: Default::default(),
            flash: Default::default(),
        };
        controller.assert_invariants()?;
        Ok(controller)
    }

    fn next(&self) -> Result<EffectIntent, String> {
        if let Some(intent) = self.flash_next()? {
            return Ok(intent);
        }
        match &self.phase {
            Phase::Evaluate(evaluation) => Ok(EffectIntent::Trial(self.request(evaluation)?)),
            Phase::Propose => Ok(EffectIntent::RoleTurn(
                self.fanout_spec(self.fanout.received_len())?,
            )),
            Phase::Materialize(intervention) => Ok(EffectIntent::Materialize {
                parent: self.generation()?.parent.clone(),
                intervention: intervention.clone(),
            }),
            Phase::Freeze(policy_id) => Ok(EffectIntent::Freeze {
                policy_id: policy_id.clone(),
            }),
            Phase::Complete => Ok(EffectIntent::Finish),
        }
    }

    fn apply(&mut self, fact: Fact) -> Result<(), String> {
        if self.flash_routing() {
            return self.flash_apply(fact);
        }
        self.apply_sequential(fact)
    }

    fn assert_invariants(&self) -> Result<(), String> {
        if let Some(result) = self.flash_invariants() {
            return result;
        }
        self.assert_sequential_invariants()
    }

    fn supports_flash(&self) -> bool {
        self.flash_capable()
    }
    fn begin_flash(&mut self) -> Result<(), String> {
        self.engage_flash();
        Ok(())
    }
    fn version(&self) -> u64 {
        self.archive_version()
    }
    fn flash_plan(
        &self,
        view: &hillclimb_contracts::FlightView,
        free: hillclimb_contracts::Slots,
    ) -> Result<Vec<EffectIntent>, String> {
        self.plan_flash(view, free)
    }
    fn apply_settled(&mut self, intent: &EffectIntent, _effect_id: &str, fact: Fact) -> Result<(), String> {
        self.flash_apply_settled(intent, fact)
    }
    fn flash_cancel(&self, view: &hillclimb_contracts::FlightView) -> Result<Vec<String>, String> {
        Ok(self.cancel_flash(view))
    }

    fn trial_batch(&self, limit: usize) -> Result<Vec<TrialRequest>, String> {
        self.plan_trial_batch(limit)
    }

    fn background_intents(&self, _limit: usize) -> Result<Vec<EffectIntent>, String> {
        Ok(self.analyst_intents())
    }
    fn void_admitted(&self, admitted_tail: &[EffectIntent]) -> Result<usize, String> {
        if self.flash_lanes() {
            return Ok(0);
        }
        self.void_rejected_tail(admitted_tail)
    }
    fn voids_in_flight(&self) -> bool {
        self.early_reject_enabled() && !self.flash_lanes()
    }
    fn role_batch(&self, limit: usize) -> Result<Vec<EffectIntent>, String> {
        self.fanout_role_batch(limit)
    }

    fn command_ready(&self, name: &str) -> bool {
        match name {
            "inject_candidate" | "gepa_force_merge" => {
                (matches!(self.phase, Phase::Propose) && !self.fanout.collecting()) || self.strict()
            }
            _ => true,
        }
    }

    fn inject_candidate(
        &mut self,
        parent: &str,
        intervention: InterventionSpec,
    ) -> Result<(), String> {
        self.inject_candidate_impl(parent, intervention)
    }

    fn command_schema(&self) -> Value {
        use hillclimb_contracts::command_parameters as parameters;
        json!({"gepa_force_merge":parameters(json!({"left":{"type":"string"},"right":{"type":"string"}})),
              "gepa_lock_pareto":parameters(json!({"policy_id":{"type":"string"}})),
              "gepa_set_minibatch":parameters(json!({"size":{"type":"integer","minimum":1}}))})
    }

    fn apply_command(&mut self, command: Value) -> Result<(), String> {
        self.apply_operator_command(command)
    }

    fn visual(&self) -> Value {
        self.build_visual()
    }
}

impl GepaController {
    pub(crate) fn apply_sequential(&mut self, fact: Fact) -> Result<(), String> {
        if let Fact::Finding(finding) = fact { return self.apply_finding(finding); }
        match (self.next()?, fact) {
            // FIX-INFRA-VOID: a no-measurement row is not evidence; nothing advances, so
            // `next()` redraws the identical request.
            (EffectIntent::Trial(request), Fact::Trial(record))
                if record.request == request && !record.is_measurement() => {}
            (EffectIntent::Trial(request), Fact::Trial(record)) if record.request == request => {
                self.note_heldout_trial(&record);
                self.apply_record(record)?;
            }
            (EffectIntent::RoleTurn(_), Fact::RoleTurn(receipt)) => {
                self.receive_proposal(Some(receipt.output))?;
            }
            (EffectIntent::RoleTurn(_), Fact::ProposalFailed(_)) => {
                self.receive_proposal(None)?;
            }
            // The engine rejects at preparation every intervention it prepares as source
            // (`SourceEdit` and `HarnessPatch`, which GEPA's reflection can propose); it never
            // sends this fact for a prompt patch (engine `receipt_match::settles`).
            (EffectIntent::Materialize { intervention, .. }, Fact::PreparationRejected { reason })
                if hillclimb_opt_shared::evidence::prepares_as_source(&intervention) =>
            {
                self.finish_generation(Decision::PreparationRejected, None, Some(reason))?;
            }
            (
                EffectIntent::Materialize {
                    parent,
                    intervention,
                },
                Fact::Materialized { policy_id },
            ) => {
                if policy_id.is_empty() {
                    return Err("GEPA received an empty materialized policy identity".to_owned());
                }
                if policy_id == parent
                    || self
                        .frontier
                        .points()
                        .iter()
                        .any(|point| point.policy == policy_id)
                {
                    self.generation_mut()?.child = Some(policy_id);
                    self.end_generation(Decision::FrontierRejected)?;
                } else {
                    self.record_lineage(&parent, &policy_id, &intervention);
                    self.record_crossover_lineage(&parent, &policy_id, &intervention);
                    let generation = self.generation_mut()?;
                    generation.child = Some(policy_id.clone());
                    self.phase = evaluate(
                        Panel::ChildMinibatch,
                        policy_id,
                        generation.minibatch.clone(),
                    );
                }
            }
            (
                EffectIntent::Freeze {
                    policy_id: expected,
                },
                Fact::Frozen { policy_id },
            ) if expected == policy_id => {
                self.selected = Some(policy_id.clone());
                self.phase = if self.config.final_test.is_empty() {
                    Phase::Complete
                } else {
                    evaluate(Panel::FinalTest, policy_id, self.config.final_test.clone())
                };
            }
            (expected, received) => {
                use hillclimb_opt_shared::evidence::wire_variant;
                return Err(format!(
                    "GEPA fact_mismatch: pending {} received {}",
                    wire_variant(&expected),
                    wire_variant(&received)
                ));
            }
        }
        if self.flash.lane_ctx {
            return Ok(()); // A swapped-in lane may end mid-panel; the lane driver checks.
        }
        self.analyst_step()
    }

    pub(crate) fn assert_sequential_invariants(&self) -> Result<(), String> {
        if let Sampler::Strict { random, .. } = &self.sampler {
            if !random.valid() {
                return Err("GEPA strict sampler checkpoint contains invalid RNG state".to_owned());
            }
        }
        let panel = match &self.phase {
            Phase::Evaluate(evaluation) => {
                if evaluation.records.len() >= evaluation.tasks.len() {
                    return Err("GEPA evaluation cursor must address an unscored task".to_owned());
                }
                Some(evaluation.panel)
            }
            Phase::Propose | Phase::Materialize(_) | Phase::Freeze(_) | Phase::Complete => None,
        };
        let needs_generation = matches!(&self.phase, Phase::Propose | Phase::Materialize(_))
            || panel.is_some_and(|panel| {
                !matches!(
                    panel,
                    Panel::SeedValidation | Panel::FinalTest | Panel::SeedFinalTest
                )
            });
        if self.generation.is_some() != needs_generation {
            return Err("GEPA generation does not match the active phase".to_owned());
        }
        if self.frontier.points().is_empty() != (panel == Some(Panel::SeedValidation)) {
            return Err(
                "GEPA requires a scored validation archive after initialization".to_owned(),
            );
        }
        let unsealed = matches!(panel, Some(Panel::FinalTest | Panel::SeedFinalTest))
            || matches!(&self.phase, Phase::Complete);
        if self.selected.is_some() != unsealed {
            return Err("GEPA final test requires a committed validation champion".to_owned());
        }
        if self
            .options
            .max_search_rollouts
            .is_some_and(|limit| self.search_rollouts > limit)
        {
            return Err("GEPA exceeded the declared search rollout limit".to_owned());
        }
        Ok(())
    }
}


impl GepaController {
    /// Every validated candidate (the archive; GEPA-ALIGN ruling 2).
    #[must_use]
    pub fn frontier(&self) -> &[ValidationPoint<String>] {
        self.frontier.points()
    }

    /// The per-instance Pareto front: archive members leading at least one validation row.
    #[must_use]
    pub fn pareto_front(&self) -> Vec<&ValidationPoint<String>> {
        let front = self.on_front();
        self.frontier
            .points()
            .iter()
            .zip(front)
            .filter_map(|(point, leads)| leads.then_some(point))
            .collect()
    }

    #[must_use]
    pub fn final_report_companion(&self) -> Option<&str> {
        self.selected
            .as_ref()
            .filter(|id| self.options.paired_final && **id != self.config.seed_policy)
            .map(|_| self.config.seed_policy.as_str())
    }

    /// Rule set this run follows: 0 for checkpoints from before doc 34 Phase 1, 1 for new runs.
    #[must_use]
    pub fn semantics_version(&self) -> u32 {
        self.semantics_version
    }

    /// Search rollouts counted toward `max_search_rollouts`.
    #[must_use]
    pub fn search_rollouts(&self) -> usize {
        self.search_rollouts
    }

    pub fn search_config(&self) -> &SearchConfig {
        &self.config
    }

    pub fn proposer_step(&self) -> Option<usize> {
        matches!(self.phase, Phase::Propose).then_some(self.history.len() + 1)
    }

    pub(crate) fn strict(&self) -> bool {
        self.options.mode == SearchMode::StrictGepaAiParity
    }

    pub(crate) fn generation(&self) -> Result<&Generation, String> {
        self.generation
            .as_ref()
            .ok_or_else(|| "GEPA has no active generation".to_owned())
    }

    pub(crate) fn generation_mut(&mut self) -> Result<&mut Generation, String> {
        self.generation
            .as_mut()
            .ok_or_else(|| "GEPA has no active generation".to_owned())
    }

    pub(crate) fn can_schedule(&self, count: usize) -> bool {
        self.options
            .max_search_rollouts
            .is_none_or(|limit| count <= limit.saturating_sub(self.search_rollouts))
    }

    pub(crate) fn end_generation(&mut self, decision: Decision) -> Result<(), String> {
        self.end_generation_with_validation(decision, None)
    }

    pub(crate) fn end_generation_with_validation(
        &mut self,
        decision: Decision,
        validation: Option<ValidationComparison>,
    ) -> Result<(), String> {
        self.finish_generation(decision, validation, None)
    }

    /// Records the decision, then starts the next queued fan-out proposal or a new generation.
    pub(crate) fn finish_generation(
        &mut self,
        decision: Decision,
        validation: Option<ValidationComparison>,
        rejection_reason: Option<String>,
    ) -> Result<(), String> {
        let generation = self
            .generation
            .take()
            .ok_or_else(|| "GEPA cannot finish an inactive generation".to_owned())?;
        self.history.push(GenerationResult {
            parent: generation.parent,
            lever: generation.lever,
            merge_partner: generation.merge_partner,
            child: generation.child,
            minibatch: generation.minibatch,
            deltas: generation.deltas,
            decision,
            rejection_reason,
            validation,
        });
        if self.flash.lane_ctx {
            return Ok(()); // A flash lane ends here; the lane driver starts the next one.
        }
        if self.resume_fanout()? {
            return Ok(());
        }
        self.start_generation()
    }

    pub(crate) fn stop_search(&mut self, reason: SearchStop) -> Result<(), String> {
        self.phase = Phase::Freeze(self.select_champion()?);
        self.stop_reason = Some(reason);
        Ok(())
    }
}

pub(crate) fn evaluate(panel: Panel, policy: String, tasks: Vec<String>) -> Phase {
    debug_assert!(!tasks.is_empty());
    Phase::Evaluate(Evaluation {
        panel,
        policy,
        tasks,
        records: Vec::new(),
    })
}

pub(crate) fn scores(records: &[TrialRecord]) -> Vec<f64> {
    records.iter().map(|record| record.score).collect()
}

pub(crate) fn child_id(generation: &Generation) -> Result<&str, String> {
    generation
        .child
        .as_deref()
        .ok_or_else(|| "GEPA generation has no materialized child".to_owned())
}

#[cfg(test)]
mod legacy_search_stop_tests {
    use super::SearchStop;

    #[test]
    fn reads_round_limit_and_writes_the_current_name() -> serde_json::Result<()> {
        let stop: SearchStop = serde_json::from_str(r#""round_limit""#)?;
        assert!(matches!(stop, SearchStop::StepLimit));
        assert_eq!(serde_json::to_string(&stop)?, r#""step_limit""#);
        assert!(serde_json::from_str::<SearchStop>(r#""unknown_limit""#).is_err());
        Ok(())
    }
}
