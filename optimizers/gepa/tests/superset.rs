//! Integration tests for GEPA Superset primitives: ComponentSelector, epoch minibatch sampler,
//! ancestry LCA MergeProposer, stagnation escape, best-mean retention, multi-objective front,
//! confirmation early-stop batching, and the `gepa-ai` preset.

use std::collections::BTreeSet;

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, Role, RoleTurnReceipt, SearchConfig, Split,
    TrialRecord, TrialRequest, WireCost,
};
use hillclimb_gepa::{
    synthetic_role, ComponentSelector, GepaController, GepaOptions, MinibatchSamplerMode,
};
use serde_json::json;

fn base_config() -> SearchConfig {
    SearchConfig {
        seed: 77,
        seed_policy: "seed".to_owned(),
        train: (0..6).map(|i| format!("train-{i}")).collect(),
        validation: vec!["val-0".into(), "val-1".into(), "val-2".into()],
        final_test: vec!["final-0".into()],
        iterations: 6,
        minibatch: 2,
        options: serde_json::Value::Null,
    }
}

fn trial_fact(request: TrialRequest, score: f64, cost_micros: u64, tokens: u64) -> Fact {
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("{}-{}", request.policy_id, request.task_id),
        request,
        score,
        trace: json!({"feedback": format!("score={score}")}),
        cost: WireCost::Known(cost_micros),
        tokens,
    })
}

#[test]
fn component_selector_all_exposes_all_levers_and_accepts_joint_patch() -> Result<(), String> {
    let mut cfg = base_config();
    cfg.iterations = 1;
    cfg.options = json!({
        "prompt_lever": "comp_a",
        "prompt_levers": ["comp_a", "comp_b"],
        "component_selector": "all",
    });
    let mut controller = GepaController::new(cfg)?;
    let mut saw_all_contract = false;
    for _ in 0..32 {
        match controller.next()? {
            EffectIntent::Trial(req) => {
                let score = if req.policy_id == "seed" { 0.2 } else { 0.9 };
                controller.apply(trial_fact(req, score, 10, 5))?;
            }
            EffectIntent::RoleTurn(spec) => {
                assert_eq!(spec.input["component_selector"], "all");
                assert_eq!(spec.input["selected_levers"], json!(["comp_a", "comp_b"]));
                assert!(spec.input["output_contract"]["patch"]["comp_a"].is_string());
                assert!(spec.input["output_contract"]["patch"]["comp_b"].is_string());
                saw_all_contract = true;
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: json!({
                        "kind": "prompt_patch",
                        "patch": {
                            "comp_a": "updated a",
                            "comp_b": "updated b",
                        }
                    }),
                    cost: WireCost::Known(0),
                    tokens: 10,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                controller.apply(Fact::Materialized {
                    policy_id: "child-all".to_owned(),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "child-all");
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => return Err("unexpected trial batch".into()),
        }
    }
    assert!(saw_all_contract);
    assert_eq!(controller.visual()["component_selector"], "all");
    Ok(())
}

#[test]
fn epoch_shuffled_sampler_covers_entire_trainset_before_repeating() -> Result<(), String> {
    let mut cfg = base_config();
    cfg.iterations = 3;
    cfg.minibatch = 2;
    cfg.options = json!({
        "minibatch_sampler": "epoch_shuffled",
        "auto_merge": false,
    });
    let mut controller = GepaController::new(cfg)?;
    let mut train_batches: Vec<Vec<String>> = Vec::new();
    let mut current = Vec::new();
    for _ in 0..64 {
        match controller.next()? {
            EffectIntent::Trial(req) => {
                if req.split == Split::TrainReflect {
                    current.push(req.task_id.clone());
                    if current.len() == 2 {
                        train_batches.push(std::mem::take(&mut current));
                    }
                }
                // Score 1.0 on train triggers PerfectParent -> advances directly to next batch.
                let score = if req.split == Split::TrainReflect { 1.0 } else { 0.5 };
                controller.apply(trial_fact(req, score, 10, 5))?;
            }
            EffectIntent::Freeze { policy_id } => {
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected effect: {other:?}")),
        }
    }
    assert_eq!(train_batches.len(), 3);
    let unique: BTreeSet<String> = train_batches.into_iter().flatten().collect();
    assert_eq!(unique.len(), 6, "epoch-shuffled sampler must cover all 6 training rows in 3 batches of 2");
    Ok(())
}

#[test]
fn lca_merge_proposer_passes_verified_ancestor_to_system_aware_merger() -> Result<(), String> {
    let mut cfg = base_config();
    cfg.iterations = 3;
    // The merge gate scores only training rows measured on both siblings.
    cfg.train.truncate(cfg.minibatch);
    cfg.options = json!({
        "prompt_lever": "comp_a",
        "prompt_levers": ["comp_a", "comp_b"],
        "component_selector": "round_robin",
        "minibatch_sampler": "epoch_shuffled",
        "parent_selector": "current_best",
        "auto_merge": true,
        "lca_merge": true,
        "merge_every": 3,
        "max_merge_invocations": 2,
    });
    let mut controller = GepaController::new(cfg)?;
    let mut mat = 0usize;
    let mut saw_lca_merge = false;
    for _ in 0..120 {
        match controller.next()? {
            EffectIntent::Trial(req) => {
                // Validation sums select seed (1.4) over branch-a (1.2) for the second
                // mutation, then branch-b (2.1) for the complementary merge.
                let score = match (req.split, req.policy_id.as_str(), req.task_id.as_str()) {
                    (Split::ValPareto, "seed", "val-0") => 0.2,
                    (Split::ValPareto, "seed", _) => 0.6,
                    (Split::ValPareto, "branch-a", "val-0") => 1.0,
                    (Split::ValPareto, "branch-a", _) => 0.1,
                    (Split::ValPareto, "branch-b", "val-1" | "val-2") => 1.0,
                    (Split::ValPareto, "branch-b", _) => 0.1,
                    (Split::ValPareto, "merged", _) => 1.0,
                    (Split::TrainReflect, "seed", _) => 0.2,
                    (Split::TrainReflect, "branch-a", _) => 0.8,
                    (Split::TrainReflect, "branch-b", _) => 0.9,
                    (Split::TrainReflect, "merged", _) => 1.0,
                    (Split::FinalTest, _, _) => 1.0,
                    _ => 0.5,
                };
                controller.apply(trial_fact(req, score, 10, 5))?;
            }
            EffectIntent::RoleTurn(spec) => {
                if spec.role == Role::SystemAwareMerger {
                    assert_eq!(spec.policy_id, "branch-b");
                    assert_eq!(spec.input["merge_partner"], "branch-a");
                    assert_eq!(spec.input["merge_ancestor"], "seed");
                    saw_lca_merge = true;
                } else {
                    assert_eq!(spec.policy_id, "seed", "both mutations must be siblings");
                }
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 5,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                mat += 1;
                let id = match mat {
                    1 => "branch-a",
                    2 => "branch-b",
                    _ => "merged",
                };
                controller.apply(Fact::Materialized {
                    policy_id: id.to_owned(),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => return Err("unexpected trial batch".into()),
        }
    }
    assert!(saw_lca_merge, "expected SystemAwareMerger with verified LCA 'seed'");
    assert!(controller.visual()["merge_invocations"].as_u64().is_some_and(|n| n >= 1));
    Ok(())
}

#[test]
fn stagnation_escape_activates_after_consecutive_rejections() -> Result<(), String> {
    let mut cfg = base_config();
    cfg.iterations = 5;
    cfg.options = json!({
        "auto_merge": false,
        "stagnation_escape_after": 2,
        "prompt_levers": ["comp_a", "comp_b"],
    });
    let mut controller = GepaController::new(cfg)?;
    let mut mat = 0usize;
    let mut saw_escape_signal = false;
    for _ in 0..120 {
        match controller.next()? {
            EffectIntent::Trial(req) => {
                let score = match (req.split, req.policy_id.as_str()) {
                    (Split::ValPareto, "seed") => 0.4,
                    (Split::ValPareto, "child-1") => 0.9,
                    (Split::TrainReflect, "seed") => 0.3,
                    (Split::TrainReflect, "child-1") => 0.6,
                    // Subsequent children fail minibatch so stagnation streak reaches 2.
                    (Split::TrainReflect, _) => 0.0,
                    _ => 0.5,
                };
                controller.apply(trial_fact(req, score, 10, 5))?;
            }
            EffectIntent::RoleTurn(spec) => {
                if spec.input["stagnation_escape"].is_object() {
                    saw_escape_signal = true;
                    assert!(spec.input["stagnation_escape"]["streak"].as_u64().is_some_and(|s| s >= 2));
                }
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 5,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                mat += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{mat}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => return Err("unexpected trial batch".into()),
        }
    }
    assert!(saw_escape_signal, "expected stagnation_escape signal after 2 non-improving generations");
    assert!(controller.visual()["stagnation_escapes"].as_u64().is_some_and(|n| n >= 1));
    Ok(())
}

#[test]
fn best_mean_generalist_and_multi_objective_constraints_govern_frontier_and_champion() -> Result<(), String> {
    let mut cfg = base_config();
    cfg.iterations = 3;
    cfg.options = json!({
        "auto_merge": false,
        "retain_best_mean": true,
        "multi_objective_front": true,
        "objective_reward_floor": 0.50,
        "objective_cost_ceiling_micros": 1_000,
    });
    let mut controller = GepaController::new(cfg)?;
    let mut mat = 0usize;
    let mut frozen = None;
    for _ in 0..120 {
        match controller.next()? {
            EffectIntent::Trial(req) => {
                // Seed: [1.0, 0.0, 0.0] (mean 0.333, below floor)
                // child-1: [0.0, 1.0, 1.0] (mean 0.667, cost 3*100 = 300 -> feasible)
                // child-2: [0.9, 0.9, 0.9] (mean 0.900, cost 3*150 = 450 -> feasible generalist, leads NO single row!)
                // child-3: [1.0, 1.0, 1.0] (mean 1.000, cost 3*500 = 1500 -> infeasible, exceeds cost ceiling 1000!)
                let (score, cost) = match (req.split, req.policy_id.as_str(), req.task_id.as_str()) {
                    (Split::ValPareto, "seed", "val-0") => (1.0, 100),
                    (Split::ValPareto, "seed", _) => (0.0, 100),
                    (Split::ValPareto, "child-1", "val-0") => (0.0, 100),
                    (Split::ValPareto, "child-1", _) => (1.0, 100),
                    (Split::ValPareto, "child-2", _) => (0.9, 150),
                    (Split::ValPareto, "child-3", _) => (1.0, 500),
                    (Split::TrainReflect, "seed", _) => (0.1, 100),
                    (Split::TrainReflect, "child-1", _) => (0.4, 100),
                    (Split::TrainReflect, "child-2", _) => (0.7, 150),
                    (Split::TrainReflect, "child-3", _) => (0.95, 500),
                    _ => (0.8, 100),
                };
                controller.apply(trial_fact(req, score, cost, 10))?;
            }
            EffectIntent::RoleTurn(spec) => {
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 5,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                mat += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{mat}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => return Err("unexpected trial batch".into()),
        }
    }
    // child-2 (feasible generalist, mean 0.90) MUST beat both child-1 (0.67) and infeasible child-3 (cost 1500 > 1000).
    assert_eq!(frozen.as_deref(), Some("child-2"));
    Ok(())
}

#[test]
fn gepa_ai_preset_sets_expected_superset_defaults() -> Result<(), String> {
    let preset = GepaOptions::gepa_ai_preset();
    assert_eq!(preset.component_selector, ComponentSelector::RoundRobin);
    assert_eq!(preset.minibatch_sampler, MinibatchSamplerMode::EpochShuffled);
    assert!(preset.auto_merge);
    assert!(preset.lca_merge);
    assert_eq!(preset.max_merge_invocations, Some(5));
    assert!(preset.minibatch_early_stop);
    assert!(preset.retain_best_mean);

    let mut cfg = base_config();
    cfg.options = serde_json::to_value(&preset).map_err(|e| e.to_string())?;
    let controller = GepaController::new(cfg)?;
    assert_eq!(controller.visual()["component_selector"], "round_robin");
    assert_eq!(controller.visual()["minibatch_sampler"], "epoch_shuffled");
    Ok(())
}
