//! Drive the real controller through its generic contract with scored, deterministic panels.

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, RoleTurnReceipt, SearchConfig, Split, TrialRecord,
    TrialRequest, WireCost,
};
use hillclimb_gepa::{synthetic_role, GepaController};
use serde_json::json;

fn config() -> SearchConfig {
    SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..5).map(|index| format!("train-{index}")).collect(),
        validation: vec!["validation-0".to_owned(), "validation-1".to_owned()],
        final_test: vec!["final-0".to_owned(), "final-1".to_owned()],
        iterations: 1,
        minibatch: 2,
        options: serde_json::Value::Null,
    }
}

fn score(request: TrialRequest, score: f64) -> Fact {
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("{}-{}", request.policy_id, request.task_id),
        request,
        score,
        trace: json!({"inputs": "customer question", "generated_outputs": "predicted label", "feedback": "check intent"}),
        cost: WireCost::Known(0),
        tokens: 3,
    })
}

#[test]
fn freezes_one_champion_before_touching_final_test() -> Result<(), String> {
    let mut controller = GepaController::new(config())?;
    let mut frozen = None;
    let mut final_test = Vec::new();
    let mut observed_train = Vec::new();
    for _ in 0..32 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                if request.split == Split::FinalTest {
                    assert_eq!(frozen.as_ref(), Some(&request.policy_id));
                    final_test.push(request.task_id.clone());
                }
                if request.split == Split::TrainReflect {
                    observed_train.push((request.policy_id.clone(), request.task_id.clone()));
                }
                let reward = f64::from(u32::from(request.policy_id == "child"));
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => {
                assert_eq!(spec.evidence.len(), 2);
                assert!(spec
                    .evidence
                    .iter()
                    .all(|record| record.request.split == Split::TrainReflect));
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => controller.apply(Fact::Materialized {
                policy_id: "child".to_owned(),
            })?,
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "child");
                assert!(frozen.replace(policy_id.clone()).is_none());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into())
            }
            EffectIntent::Finish => break,
        }
    }
    assert_eq!(controller.next()?, EffectIntent::Finish);
    assert_eq!(final_test, vec!["final-0", "final-1"]);
    assert_eq!(observed_train.len(), 4);
    assert_eq!(observed_train[0].1, observed_train[2].1);
    assert_eq!(observed_train[1].1, observed_train[3].1);
    assert_eq!(
        controller.visual()["decisions"][0]["decision"],
        "frontier_accepted"
    );
    assert_eq!(
        controller.visual()["decisions"][0]["evidence_id"],
        "generation-1"
    );
    assert_eq!(
        controller.visual()["decisions"][0]["validation"],
        json!({"examples": 2, "parent_mean": 0.0, "child_mean": 1.0, "delta": 1.0,
               "child_frontier_coverage": 2})
    );
    Ok(())
}

#[test]
fn adaptive_perfect_minibatch_skips_blind_proposal_and_respects_max_proposals() -> Result<(), String>
{
    let mut settings = config();
    settings.iterations = 6;
    settings.options = json!({
        "max_proposals": 1,
        "prompt_levers": ["stage1_system", "stage2_system"],
    });
    let mut controller = GepaController::new(settings)?;
    let mut proposals = Vec::new();
    let mut gen = 0usize;
    for _ in 0..48 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward =
                    if (request.split == Split::TrainReflect && gen == 0) || request.policy_id == "child" {
                        1.0
                    } else {
                        0.0
                    };
                controller.apply(score(request, reward))?;
                if controller.visual()["generation"].as_u64() == Some(1) && gen == 0 {
                    gen = 1;
                }
            }
            EffectIntent::RoleTurn(spec) => {
                proposals.push(spec.input["prompt_lever"].as_str().unwrap_or("").to_owned());
                assert_eq!(spec.evidence.len(), 2);
                assert!(spec.input["candidate_summary"].is_object());
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => controller.apply(Fact::Materialized {
                policy_id: "child".to_owned(),
            })?,
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "child");
                break;
            }
            _ => return Err("unexpected effect".into()),
        }
    }
    assert_eq!(proposals, vec!["stage1_system".to_owned()]);
    assert_eq!(
        controller.visual()["decisions"][0]["decision"],
        "perfect_parent"
    );
    assert_eq!(
        controller.visual()["decisions"][1]["decision"],
        "frontier_accepted"
    );
    assert_eq!(
        controller.visual()["decisions"].as_array().map(Vec::len),
        Some(2)
    );
    Ok(())
}

#[test]
fn adaptive_minibatch_rejects_a_provable_loss_at_panel_end() -> Result<(), String> {
    let mut settings = config();
    settings.minibatch = 3;
    let mut controller = GepaController::new(settings)?;
    let mut parent_rows = 0;
    let mut child_rows = 0;
    for _ in 0..16 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward = match (request.split, request.policy_id.as_str()) {
                    (Split::TrainReflect, "seed") => {
                        parent_rows += 1;
                        if parent_rows <= 2 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    (Split::TrainReflect, "child") => {
                        child_rows += 1;
                        0.0
                    }
                    _ => 0.0,
                };
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 0,
            }))?,
            EffectIntent::Materialize { .. } => controller.apply(Fact::Materialized {
                policy_id: "child".to_owned(),
            })?,
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "seed");
                break;
            }
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into())
            }
            EffectIntent::Finish => return Err("finished before the champion barrier".into()),
        }
    }
    assert_eq!(parent_rows, 3);
    // The child panel is admitted whole (no mid-panel stop can strand admitted rows); the
    // provable loss after row 1 is still rejected once the panel completes.
    assert_eq!(child_rows, 3);
    assert_eq!(
        controller.visual()["decisions"][0]["decision"],
        "minibatch_rejected"
    );
    Ok(())
}

#[test]
fn a_serialized_strict_cursor_preserves_the_python_epoch_schedule() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 4;
    settings.options = json!({"mode": "strict_gepa_ai_parity"});
    let mut controller = GepaController::new(settings)?;
    let mut minibatches = Vec::new();
    let mut current = Vec::new();
    for _ in 0..20 {
        let checkpoint = serde_json::to_vec(&controller).map_err(|error| error.to_string())?;
        let restored: GepaController =
            serde_json::from_slice(&checkpoint).map_err(|error| error.to_string())?;
        restored.assert_invariants()?;
        assert_eq!(controller.next()?, restored.next()?);
        controller = restored;
        match controller.next()? {
            EffectIntent::Trial(request) => {
                if request.split == Split::TrainReflect {
                    current.push(request.task_id.clone());
                    if current.len() == 2 {
                        minibatches.push(std::mem::take(&mut current));
                    }
                }
                controller.apply(score(request, 1.0))?;
            }
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "seed");
                break;
            }
            effect => {
                return Err(format!(
                    "unexpected effect for a perfect parent: {effect:?}"
                ));
            }
        }
    }
    assert_eq!(
        minibatches,
        vec![
            vec!["train-4", "train-1"],
            vec!["train-3", "train-0"],
            vec!["train-2", "train-2"],
            vec!["train-2", "train-1"],
        ]
    );
    Ok(())
}

#[test]
fn operator_merge_uses_two_complementary_frontier_policies() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 3;
    let mut controller = GepaController::new(settings)?;
    for _ in 0..64 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let value = match request.split {
                    Split::TrainReflect if request.policy_id == "child" => 0.75,
                    Split::TrainReflect => 0.25,
                    Split::ValPareto => f64::from(u32::from(
                        (request.policy_id == "seed") == (request.task_id == "validation-0"),
                    )),
                    Split::FinalTest => return Err("merge barrier was never reached".into()),
                };
                controller.apply(score(request, value))?;
            }
            EffectIntent::RoleTurn(spec) => {
                if controller.frontier().len() == 2 {
                    controller.apply_command(
                        json!({"gepa_force_merge": {"left": "seed", "right": "child"}}),
                    )?;
                    let EffectIntent::RoleTurn(merged) = controller.next()? else {
                        return Err("operator merge did not schedule a role turn".into());
                    };
                    assert_eq!(merged.role, hillclimb_contracts::Role::SystemAwareMerger);
                    assert_ne!(merged.input["merge_partner"], merged.policy_id.as_str());
                    return Ok(());
                }
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => controller.apply(Fact::Materialized {
                policy_id: "child".into(),
            })?,
            _ => return Err("controller closed before the merge proposal".into()),
        }
    }
    Err("merge proposal budget exhausted".into())
}

#[test]
fn auto_merge_executes_and_advances_when_parent_minibatch_is_perfect() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 4;
    settings.options = json!({"auto_merge": true});
    let mut controller = GepaController::new(settings)?;
    let mut materialized = 0usize;
    let mut merge_turns = 0usize;
    let mut frozen = None;

    for _ in 0..96 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let gen = controller.visual()["generation"].as_u64().unwrap_or(0);
                let reward = match (request.split, request.policy_id.as_str(), request.task_id.as_str()) {
                    // Seed scores [1.0, 0.0] on validation
                    (Split::ValPareto, "seed", "validation-0") => 1.0,
                    (Split::ValPareto, "seed", _) => 0.0,
                    // Specialist A ("child-1") scores [0.0, 1.0] on validation (complementary!)
                    (Split::ValPareto, "child-1", "validation-1") => 1.0,
                    (Split::ValPareto, "child-1", _) => 0.0,
                    // Merged policy ("merged") combines both specialists -> [1.0, 1.0]
                    (Split::ValPareto, "merged", _) => 1.0,
                    // Gen 0 & Gen 1: child scores 1.0 while parent fails (0.0) so child-1 / child-2 advance
                    (Split::TrainReflect, "child-1", _) if gen == 0 => 1.0,
                    (Split::TrainReflect, "child-2", _) if gen == 1 => 1.0,
                    (Split::TrainReflect, _, _) if gen < 2 => 0.0,
                    // Gen 2 (3rd generation, auto_merge due!): parent scores PERFECT 1.0 on ParentMinibatch,
                    // and merged candidate ALSO scores 1.0 (tie on perfect minibatch).
                    (Split::TrainReflect, _, _) => 1.0,
                    (Split::FinalTest, "merged", _) => 1.0,
                    _ => 0.0,
                };
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => {
                if spec.role == hillclimb_contracts::Role::SystemAwareMerger {
                    merge_turns += 1;
                }
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                let id = if merge_turns > 0 {
                    "merged".to_owned()
                } else {
                    format!("child-{materialized}")
                };
                controller.apply(Fact::Materialized { policy_id: id })?;
            }
            EffectIntent::Freeze { policy_id } => {
                frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into());
            }
        }
    }
    // GEPA-ALIGN ruling 3: the only complementary pair here is the seed and its own child
    // `child-1`; gepa-ai never merges a program with its ancestor (`find_common_ancestor_pair`),
    // so the run advances on mutations alone. This test previously pinned the deviation.
    assert_eq!(merge_turns, 0, "seed + descendant must not merge");
    assert!(frozen.is_some(), "run must still freeze a champion");
    Ok(())
}

#[test]
fn embedded_guidance_toml_parses_and_populates_role_spec() -> Result<(), String> {
    let parsed = hillclimb_gepa::ProposerGuidance::default();
    assert_eq!(parsed.schema_version, "hillclimb.gepa.guidance.v1");
    assert!(!parsed.reflective_proposer.guidelines.is_empty());
    assert!(!parsed.system_aware_merger.guidelines.is_empty());

    let mut controller = GepaController::new(config())?;
    for _ in 0..8 {
        match controller.next()? {
            EffectIntent::Trial(request) => controller.apply(score(request, 0.0))?,
            EffectIntent::RoleTurn(spec) => {
                assert_eq!(
                    spec.input["proposer_guidance"]["schema_version"],
                    "hillclimb.gepa.guidance.v1"
                );
                let guidelines = spec.input["proposer_guidance"]["reflective_proposer"]
                    ["guidelines"]
                    .as_array()
                    .ok_or("missing reflective_proposer.guidelines")?;
                assert!(!guidelines.is_empty());
                return Ok(());
            }
            _ => return Err("unexpected intent before first RoleTurn".into()),
        }
    }
    Err("did not reach RoleTurn".into())
}

#[test]
fn adaptive_champion_prefers_refined_or_merged_policy_on_validation_tie() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 2;
    let mut controller = GepaController::new(settings)?;
    let mut materialized = 0usize;
    let mut frozen = None;

    for _ in 0..64 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward = match (
                    request.split,
                    request.policy_id.as_str(),
                    request.task_id.as_str(),
                ) {
                    (Split::ValPareto, "seed", _) => 0.0,
                    // Both child-1 (from seed) and child-2 (refined from child-1) tie at 1.0/2.0 on val
                    // on complementary validation rows so both stay on the Pareto front!
                    (Split::ValPareto, "child-1", "validation-0") => 1.0,
                    (Split::ValPareto, "child-1", _) => 0.0,
                    (Split::ValPareto, "child-2", "validation-1") => 1.0,
                    (Split::ValPareto, "child-2", _) => 0.0,
                    (Split::TrainReflect, "seed", _) => 0.0,
                    (Split::TrainReflect, "child-1", "train-0") => 1.0,
                    (Split::TrainReflect, "child-1", _) => 0.0,
                    (Split::TrainReflect, "child-2", _) => 1.0,
                    (Split::FinalTest, _, _) => 1.0,
                    _ => 0.0,
                };
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => {
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into());
            }
        }
    }
    assert_eq!(frozen.as_deref(), Some("child-2"));
    Ok(())
}

#[test]
fn adaptive_perfect_parent_streak_triggers_diversity_merge_and_keeps_sampling() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 24;
    settings.minibatch = 2;
    settings.final_test.clear();
    settings.options = json!({
        "max_proposals": 10,
        "auto_merge": true,
    });
    let mut controller = GepaController::new(settings)?;
    let mut materialized = 0usize;
    let mut role_turns = Vec::new();
    let mut frozen = None;
    for _ in 0..400 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                // Seed fails train (so diversity branches can propose) and gets 0/2 val.
                // Every child masters 100% of train (causing PerfectParent saturation)
                // while reaching only 1/2 val (so !val_perfect remains true).
                let reward = match (request.split, request.policy_id.as_str(), request.task_id.as_str()) {
                    (Split::ValPareto, "seed", _) => 0.0,
                    (Split::ValPareto, _, "validation-0") => 1.0,
                    (Split::ValPareto, _, _) => 0.0,
                    (Split::TrainReflect, "seed", _) => 0.0,
                    (Split::TrainReflect, _, _) => 1.0,
                    _ => 0.0,
                };
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => {
                role_turns.push((spec.role.clone(), spec.policy_id.clone()));
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into());
            }
        }
    }
    assert!(frozen.is_some(), "expected clean champion freeze");
    // Must spawn diversity branches from seed and trigger at least one SystemAwareMerger across
    // the resulting specialists. A saturated frontier must not end the search while budget
    // remains (upstream gepa-ai skips perfect minibatches and keeps sampling): the search runs
    // until a budget limit, never `saturated_frontier`.
    let from_seed = role_turns
        .iter()
        .filter(|(role, pol)| *role == hillclimb_contracts::Role::ReflectiveProposer && pol == "seed")
        .count();
    let merges = role_turns
        .iter()
        .filter(|(role, _)| *role == hillclimb_contracts::Role::SystemAwareMerger)
        .count();
    let total_decisions = controller.visual()["decisions"]
        .as_array()
        .map(Vec::len)
        .unwrap_or(0);
    assert!(from_seed >= 2, "expected diversity branch from seed, got {role_turns:?}");
    assert!(merges >= 1, "expected SystemAwareMerger to unstick saturated specialists, got {role_turns:?}");
    let decisions = controller.visual()["decisions"].clone();
    let longest_perfect_streak = decisions
        .as_array()
        .map(|steps| {
            steps
                .iter()
                .fold((0usize, 0usize), |(run, best), step| {
                    let run = if step["decision"] == "perfect_parent" { run + 1 } else { 0 };
                    (run, best.max(run))
                })
                .1
        })
        .unwrap_or(0);
    // The old controller froze at a 4-long PerfectParent streak; sampling must continue past it.
    assert!(
        longest_perfect_streak >= 5,
        "expected sampling to continue past a saturated frontier, longest perfect_parent run {longest_perfect_streak}"
    );
    let stop_reason = controller.visual()["search_stop_reason"].clone();
    assert!(
        matches!(stop_reason.as_str(), Some("step_limit" | "proposal_limit")),
        "expected a budget stop, got {stop_reason}"
    );
    assert!(
        stop_reason != json!("step_limit") || total_decisions == 24,
        "step-limit stop must spend all 24 iterations, got {total_decisions}"
    );
    Ok(())
}

#[test]
fn adaptive_multi_lever_accepts_joint_cross_step_signature_patch() -> Result<(), String> {
    let mut settings = config();
    settings.iterations = 2;
    settings.minibatch = 2;
    settings.final_test.clear();
    settings.options = json!({
        "prompt_lever": "step1_signature",
        "prompt_levers": ["step1_signature", "step2_signature"],
        "max_proposals": 1,
    });
    let mut controller = GepaController::new(settings)?;
    let mut materialized_patch = None;
    for _ in 0..40 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward = if request.policy_id == "seed" { 0.0 } else { 1.0 };
                controller.apply(score(request, reward))?;
            }
            EffectIntent::RoleTurn(_spec) => {
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: json!({
                        "kind": "prompt_patch",
                        "patch": {
                            "step1_signature": "{\"name\":\"Step1\",\"instructions\":\"Extract red flags\",\"input_fields\":[],\"output_fields\":[{\"name\":\"red_flags\",\"type\":\"list[string]\",\"description\":\"urgent signs\",\"required\":true}]}",
                            "step2_signature": "{\"name\":\"Step2\",\"instructions\":\"Cite red_flags first\",\"input_fields\":[],\"output_fields\":[{\"name\":\"final_response\",\"type\":\"string\",\"description\":\"reply\",\"required\":true}]}"
                        }
                    }),
                    cost: WireCost::Known(0),
                    tokens: 2,
                }))?;
            }
            EffectIntent::Materialize { intervention, .. } => {
                materialized_patch = Some(intervention);
                controller.apply(Fact::Materialized {
                    policy_id: "co-evolved-child".to_owned(),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                assert_eq!(policy_id, "co-evolved-child");
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::Finish => break,
            EffectIntent::TrialBatch { .. } => {
                return Err("single-step controller emitted a dispatch envelope".into());
            }
        }
    }
    match materialized_patch {
        Some(hillclimb_contracts::InterventionSpec::PromptPatch(patch)) => {
            assert_eq!(patch.len(), 2);
            assert!(patch.contains_key("step1_signature"));
            assert!(patch.contains_key("step2_signature"));
        }
        other => return Err(format!("expected 2-lever PromptPatch, got {other:?}")),
    }
    Ok(())
}

#[test]
fn source_reviews_are_fresh_and_the_frozen_pair_survives_checkpointing() -> Result<(),String> {
    use hillclimb_contracts::InterventionSpec;
    let mut settings=config();
    settings.iterations=3;
    let path="submission/policy.rs";
    settings.options=json!({"source_file":path,"prompt_lever":path,"harness_levers":[path],
        "fresh_training_reviews":true,"paired_final":true,"auto_merge":false});
    let mut controller=GepaController::new(settings)?;
    let mut seed_reviews=std::collections::BTreeSet::new();
    let mut steps=0;
    let mut frozen=None;
    let mut tested=Vec::new();
    for _ in 0..64 {
        let intent=controller.next()?;
        controller=serde_json::from_value(serde_json::to_value(&controller).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        assert_eq!(controller.next()?,intent);
        let fact=match intent {
            EffectIntent::Trial(req)=>{
                if req.split==Split::FinalTest {
                    assert_eq!(frozen.as_deref(),Some("winner"));
                    tested.push((req.policy_id.clone(),req.task_id.clone()));
                }
                let reward=if req.policy_id=="winner"{0.75}else{0.25};
                score(req,reward)
            }
            EffectIntent::RoleTurn(spec)=>{
                steps+=1;
                for row in &spec.evidence {
                    assert_eq!(row.request.split,Split::TrainReflect);
                    if spec.policy_id=="seed"{assert!(seed_reviews.insert(row.request.task_id.clone()));}
                }
                let mut response=spec.input["output_contract"].clone();
                response["patch"]["before"]=json!("old"); response["patch"]["after"]=json!("new");
                Fact::RoleTurn(RoleTurnReceipt{output:response,cost:WireCost::Known(0),tokens:0})
            }
            EffectIntent::Materialize{parent,intervention:InterventionSpec::SourceEdit(edit)}=>{
                assert_eq!(edit.parent,parent);
                if steps==1{Fact::PreparationRejected{reason:"compiler diagnostic".into()}}
                else{Fact::Materialized{policy_id:"winner".into()}}
            }
            EffectIntent::Freeze{policy_id}=>{
                assert!(frozen.replace(policy_id.clone()).is_none());
                Fact::Frozen{policy_id}
            }
            EffectIntent::Finish=>break,
            other=>return Err(format!("unexpected native source effect {other:?}")),
        };
        controller.apply(fact)?;
    }
    assert_eq!(controller.next()?,EffectIntent::Finish);
    assert_eq!(tested.len(),4);
    assert_eq!(steps,3);
    let result=controller.visual();
    assert_eq!(result["search_stop_reason"],"step_limit");
    assert_eq!(result["decisions"][0]["rejection_reason"],"compiler diagnostic");
    assert_eq!(result["final_scores"],json!([0.75,0.75]));
    assert_eq!(result["seed_final_scores"],json!([0.25,0.25]));
    Ok(())
}
