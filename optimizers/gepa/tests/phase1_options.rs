//! Doc 34 Phase 1: tests for options that had none, and the `semantics_version` checkpoint rule.

use hillclimb_contracts::{
    EffectIntent, Fact, InterventionSpec, OptimizerController, Role, RoleTurnReceipt,
    SearchConfig, Split, TrialRecord, TrialRequest, WireCost,
};
use hillclimb_gepa::{synthetic_role, GepaController};
use serde_json::{json, Value};

fn config(iterations: u32, validation: usize, options: Value) -> SearchConfig {
    SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..5).map(|index| format!("train-{index}")).collect(),
        validation: (0..validation)
            .map(|index| format!("validation-{index}"))
            .collect(),
        final_test: vec!["final-0".to_owned()],
        iterations,
        minibatch: 2,
        options,
    }
}

fn trial(request: TrialRequest, score: f64, cost: u64) -> Fact {
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
        request,
        score,
        trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
        cost: WireCost::Known(cost),
        tokens: 1,
    })
}

#[derive(Default)]
struct Run {
    trials: Vec<TrialRequest>,
    roles: Vec<Role>,
    frozen: Option<String>,
}

/// Steps the controller one effect at a time. `stop` is checked before each effect and can
/// pause the drive (returns early); `role` answers each proposer turn.
fn drive(
    controller: &mut GepaController,
    first_child: usize,
    mut score: impl FnMut(&TrialRequest) -> (f64, u64),
    mut role: impl FnMut(&hillclimb_contracts::RoleTurnSpec) -> Result<Value, String>,
    mut stop: impl FnMut(&GepaController) -> bool,
) -> Result<Run, String> {
    let mut run = Run::default();
    let mut materialized = first_child;
    for _ in 0..1024 {
        if stop(controller) {
            return Ok(run);
        }
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let (reward, cost) = score(&request);
                run.trials.push(request.clone());
                controller.apply(trial(request, reward, cost))?;
            }
            EffectIntent::RoleTurn(spec) => {
                run.roles.push(spec.role.clone());
                let output = role(&spec)?;
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output,
                    cost: WireCost::Known(0),
                    tokens: 1,
                }))?;
            }
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                run.frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::TrialBatch { .. } => return Err("unexpected dispatch envelope".into()),
            EffectIntent::Finish => return Ok(run),
        }
    }
    Err("controller did not finish".into())
}

fn run_all(
    controller: &mut GepaController,
    score: impl FnMut(&TrialRequest) -> (f64, u64),
) -> Result<Run, String> {
    drive(controller, 0, score, synthetic_role, |_| false)
}

fn decisions(controller: &GepaController) -> Vec<String> {
    controller.visual()["decisions"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row["decision"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn at_proposal(generation: usize) -> impl FnMut(&GepaController) -> bool {
    move |c| c.visual()["generation"] == generation && c.visual()["phase"] == "propose"
}

/// Seed [1,0,0], child-1 [0,1,1], later children [0.9,0.9,0.9]: the Phase 0 best-average case.
fn best_average(request: &TrialRequest) -> (f64, u64) {
    let row = request.task_id.trim_start_matches("validation-");
    let score = match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => 0.0,
        (Split::TrainReflect, "child-1") => 0.5,
        (Split::TrainReflect, _) => 1.0,
        (_, "seed") => f64::from(u8::from(row == "0")),
        (_, "child-1") => f64::from(u8::from(row != "0")),
        (_, _) => 0.9,
    };
    (score, 0)
}

#[test]
fn confirm_full_train_runs_both_confirmation_panels_on_the_unsampled_rows() -> Result<(), String> {
    let mut controller =
        GepaController::new(config(1, 2, json!({"confirm_full_train": true})))?;
    let run = run_all(&mut controller, |request| match request.policy_id.as_str() {
        "seed" => (0.0, 0),
        _ => (1.0, 0),
    })?;
    assert_eq!(decisions(&controller), vec!["frontier_accepted"]);
    let train_rows = |policy: &str| {
        run.trials
            .iter()
            .filter(|r| r.split == Split::TrainReflect && r.policy_id == policy)
            .count()
    };
    // Minibatch 2 plus confirmation on the other 3 training rows, for parent and child.
    assert_eq!((train_rows("seed"), train_rows("child-1")), (5, 5));
    assert_eq!(run.frozen.as_deref(), Some("child-1"));
    Ok(())
}

#[test]
fn usage_tiebreak_credits_the_cheaper_policy_on_tied_rows() -> Result<(), String> {
    let score = |request: &TrialRequest| match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => (0.0, 5),
        (Split::TrainReflect, _) => (1.0, 5),
        (_, "seed") => (1.0, 5),
        (_, _) => (1.0, 1),
    };
    let mut tied = GepaController::new(config(1, 2, Value::Null))?;
    run_all(&mut tied, score)?;
    assert_eq!(tied.visual()["instance_coverage"], json!([2, 2]));
    let mut cheaper = GepaController::new(config(1, 2, json!({"usage_tiebreak": true})))?;
    run_all(&mut cheaper, score)?;
    // The seed is retained in adaptive mode but leads no row once the cheaper child ties it.
    assert_eq!(cheaper.visual()["instance_coverage"], json!([0, 2]));
    Ok(())
}

#[test]
fn harness_patches_are_advertised_and_bounded_by_the_write_set() -> Result<(), String> {
    let options = json!({"harness_levers": ["harness.py"]});
    let mut controller = GepaController::new(config(2, 2, options))?;
    let mut contracts = Vec::new();
    let mut materialized = Vec::new();
    let mut turn = 0;
    let mut materialized_count = 0;
    for _ in 0..256 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                // Children score 0.5 so the generation-2 parent is not perfect.
                let reward = if request.policy_id == "seed" { 0.0 } else { 0.5 };
                controller.apply(trial(request, reward, 0))?;
            }
            EffectIntent::RoleTurn(spec) => {
                contracts.push(spec.input["alternative_output_contracts"].clone());
                turn += 1;
                let key = if turn == 1 { "harness.py" } else { "other.py" };
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: json!({"kind": "harness_patch", "patch": {key: "print('x')"}}),
                    cost: WireCost::Known(0),
                    tokens: 1,
                }))?;
            }
            EffectIntent::Materialize { intervention, .. } => {
                materialized.push(intervention);
                materialized_count += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized_count}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => controller.apply(Fact::Frozen { policy_id })?,
            EffectIntent::TrialBatch { .. } => return Err("unexpected envelope".into()),
            EffectIntent::Finish => break,
        }
    }
    assert_eq!(
        contracts[0],
        json!([{"kind": "harness_patch", "patch": {"harness.py": "<complete replacement content>"}}])
    );
    assert!(matches!(
        materialized.as_slice(),
        [InterventionSpec::HarnessPatch(patch)] if patch.contains_key("harness.py")
    ));
    assert_eq!(
        decisions(&controller),
        vec!["frontier_accepted", "proposal_malformed"]
    );
    // Without harness levers the contract is unchanged.
    let mut plain = GepaController::new(config(1, 2, Value::Null))?;
    let mut seen = Value::Bool(false);
    drive(
        &mut plain,
        0,
        |r| (if r.policy_id == "seed" { 0.0 } else { 1.0 }, 0),
        |spec| {
            seen = spec.input.get("alternative_output_contracts").cloned().unwrap_or(Value::Null);
            synthetic_role(spec)
        },
        |_| false,
    )?;
    assert_eq!(seen, Value::Null);
    Ok(())
}

#[test]
fn max_search_rollouts_stops_cleanly_without_stranded_generations() -> Result<(), String> {
    for limit in [4usize, 6, 8, 11, 14] {
        let mut controller =
            GepaController::new(config(8, 2, json!({"max_search_rollouts": limit})))?;
        run_all(&mut controller, |request| {
            let score = if request.policy_id == "seed" { 0.0 } else { 1.0 };
            (score, 0)
        })?;
        let decided = decisions(&controller);
        assert!(controller.search_rollouts() <= limit, "limit {limit}");
        assert!(!decided.iter().any(|d| d == "budget_deferred"), "limit {limit}: {decided:?}");
        assert_eq!(controller.visual()["search_stop_reason"], "rollout_limit", "limit {limit}");
    }
    Ok(())
}

#[test]
fn lock_pareto_keeps_a_dominated_policy_in_the_archive() -> Result<(), String> {
    // child-1 [0,0.5] is strictly dominated by child-2 [1,1]; locking it keeps it.
    let score = |request: &TrialRequest| {
        let row = request.task_id.trim_start_matches("validation-");
        let score = match (&request.split, request.policy_id.as_str()) {
            (Split::TrainReflect, "seed") => 0.0,
            (Split::TrainReflect, "child-1") => 0.5,
            (Split::TrainReflect, _) => 1.0,
            (_, "seed") => 0.0,
            (_, "child-1") => if row == "1" { 0.5 } else { 0.0 },
            (_, _) => 1.0,
        };
        (score, 0)
    };
    let members = |controller: &GepaController| -> Vec<String> {
        controller
            .frontier()
            .iter()
            .map(|point| point.policy.clone())
            .collect()
    };
    for lock in [false, true] {
        let mut controller = GepaController::new(config(2, 2, Value::Null))?;
        drive(&mut controller, 0, score, synthetic_role, at_proposal(1))?;
        assert!(controller
            .apply_command(json!({"gepa_lock_pareto": {"policy_id": "missing"}}))
            .is_err());
        if lock {
            controller.apply_command(json!({"gepa_lock_pareto": {"policy_id": "child-1"}}))?;
        }
        drive(&mut controller, 1, score, synthetic_role, |_| false)?;
        // GEPA-ALIGN ruling 2: the archive keeps every validated policy (gepa-ai), locked or not.
        assert!(
            members(&controller).contains(&"child-1".to_owned()),
            "lock={lock}: {:?}",
            members(&controller)
        );
    }
    Ok(())
}

#[test]
fn set_minibatch_resizes_the_next_generation() -> Result<(), String> {
    let mut controller = GepaController::new(config(2, 2, Value::Null))?;
    let zero = |r: &TrialRequest| (if r.policy_id == "seed" { 0.0 } else { 1.0 }, 0);
    drive(&mut controller, 0, zero, synthetic_role, at_proposal(0))?;
    assert!(controller
        .apply_command(json!({"gepa_set_minibatch": {"size": 0}}))
        .is_err());
    assert!(controller
        .apply_command(json!({"gepa_set_minibatch": {"size": 6}}))
        .is_err());
    controller.apply_command(json!({"gepa_set_minibatch": {"size": 3}}))?;
    let run = drive(&mut controller, 0, zero, synthetic_role, |_| false)?;
    let history = controller.visual()["decisions"].clone();
    // Generation 1 was already sampled at size 2; generation 2 uses the new size.
    assert_eq!(history[0]["minibatch"].as_array().map(Vec::len), Some(2));
    assert_eq!(history[1]["minibatch"].as_array().map(Vec::len), Some(3));
    assert!(!run.trials.is_empty());
    Ok(())
}

#[test]
fn force_merge_at_the_proposal_barrier_records_the_pair() -> Result<(), String> {
    let mut controller = GepaController::new(config(3, 3, json!({"auto_merge": false})))?;
    drive(&mut controller, 0, best_average, synthetic_role, at_proposal(1))?;
    let parent = controller.visual()["frontier"]
        .as_array()
        .map(|points| points.len())
        .unwrap_or_default();
    assert_eq!(parent, 2);
    let state = serde_json::to_value(&controller).map_err(|e| e.to_string())?;
    assert_eq!(state["merges_attempted"], json!([]));
    controller.apply_command(json!({"gepa_force_merge": {"left": "seed", "right": "child-1"}}))?;
    let state = serde_json::to_value(&controller).map_err(|e| e.to_string())?;
    assert_eq!(state["merges_attempted"], json!([["child-1", "seed"]]));
    let mut roles = Vec::new();
    drive(
        &mut controller,
        1,
        best_average,
        |spec| {
            roles.push(spec.role.clone());
            synthetic_role(spec)
        },
        |_| false,
    )?;
    assert_eq!(roles.first(), Some(&Role::SystemAwareMerger));
    Ok(())
}

/// A checkpoint serialized by the controller before Phase 1 (no `semantics_version`), paused
/// at generation 2's proposal in the best-average scenario.
const V0_CHECKPOINT: &str = include_str!("fixtures/gepa_state_v0_best_average.json");

#[test]
fn pre_phase1_checkpoint_resumes_with_old_rules() -> Result<(), String> {
    let raw: Value = serde_json::from_str(V0_CHECKPOINT).map_err(|e| e.to_string())?;
    assert!(raw.get("semantics_version").is_none());
    let mut old: GepaController = serde_json::from_value(raw).map_err(|e| e.to_string())?;
    old.assert_invariants()?;
    assert_eq!(old.semantics_version(), 0);
    let resumed = drive(&mut old, 1, best_average, synthetic_role, |_| false)?;
    // Old rules: child-2 leads no row and is dropped; child-1 is frozen.
    assert_eq!(decisions(&old), vec!["frontier_accepted", "frontier_rejected"]);
    assert_eq!(resumed.frozen.as_deref(), Some("child-1"));
    let reserialized = serde_json::to_value(&old).map_err(|e| e.to_string())?;
    assert_eq!(reserialized["semantics_version"], 0);
    let reloaded: GepaController =
        serde_json::from_value(reserialized).map_err(|e| e.to_string())?;
    assert_eq!(reloaded.semantics_version(), 0);

    // A new run gets version 1, which survives a round trip, and keeps child-2.
    let mut fresh = GepaController::new(config(2, 3, Value::Null))?;
    assert_eq!(fresh.semantics_version(), 1);
    drive(&mut fresh, 0, best_average, synthetic_role, at_proposal(1))?;
    let mut fresh: GepaController = serde_json::from_value(
        serde_json::to_value(&fresh).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    assert_eq!(fresh.semantics_version(), 1);
    let run = drive(&mut fresh, 1, best_average, synthetic_role, |_| false)?;
    assert_eq!(decisions(&fresh), vec!["frontier_accepted", "frontier_accepted"]);
    assert_eq!(run.frozen.as_deref(), Some("child-2"));
    Ok(())
}

#[test]
fn best_mean_policy_survives_later_row_leaders() -> Result<(), String> {
    // seed [1,0,0], child-1 [0,1,1], child-2 [0.9,0.9,0.9] (best mean, leads no row),
    // child-3 [1,1,0] (ties the leaders of rows 0 and 1). Inserting child-3 must not evict
    // the best-mean child-2.
    let score = |request: &TrialRequest| {
        let row = request.task_id.trim_start_matches("validation-");
        let score = match (&request.split, request.policy_id.as_str()) {
            (Split::TrainReflect, "seed") => 0.0,
            (Split::TrainReflect, "child-1") => 0.5,
            (Split::TrainReflect, _) => 1.0,
            (_, "seed") => f64::from(u8::from(row == "0")),
            (_, "child-1") => f64::from(u8::from(row != "0")),
            (_, "child-2") => 0.9,
            // child-3 leads row 0 jointly with the seed and nothing else; mean 0.67.
            (_, _) => f64::from(u8::from(row != "2")),
        };
        (score, 0)
    };
    let mut controller = GepaController::new(config(3, 3, json!({"auto_merge": false})))?;
    let run = run_all(&mut controller, score)?;
    let members: Vec<String> = controller
        .frontier()
        .iter()
        .map(|point| point.policy.clone())
        .collect();
    assert!(members.contains(&"child-2".to_owned()), "{members:?}");
    assert_eq!(run.frozen.as_deref(), Some("child-2"));
    Ok(())
}

/// OPT-2: the engine rejects a harness patch at preparation (`receipt_match::settles`
/// admits `PreparationRejected` for `SourceEdit` and `HarnessPatch`). GEPA ends that
/// generation as `preparation_rejected` with the target's reason and keeps searching; a
/// prompt patch, which the engine never rejects, still gets the typed `fact_mismatch`.
#[test]
fn harness_patch_preparation_rejected_ends_the_generation_typed() -> Result<(), String> {
    let options = json!({"harness_levers": ["harness.py"]});
    let mut controller = GepaController::new(config(2, 2, options))?;
    let mut rejected = 0;
    for _ in 0..256 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward = if request.policy_id == "seed" { 0.0 } else { 0.5 };
                controller.apply(trial(request, reward, 0))?;
            }
            EffectIntent::RoleTurn(_) => controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                output: json!({"kind": "harness_patch", "patch": {"harness.py": "print('x')"}}),
                cost: WireCost::Known(0),
                tokens: 1,
            }))?,
            EffectIntent::Materialize { intervention: InterventionSpec::HarnessPatch(_), .. } => {
                rejected += 1;
                controller.apply(Fact::PreparationRejected { reason: "arm_config refused".into() })?;
            }
            EffectIntent::Freeze { policy_id } => controller.apply(Fact::Frozen { policy_id })?,
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected effect {other:?}")),
        }
    }
    assert!(rejected >= 1);
    assert_eq!(decisions(&controller), vec!["preparation_rejected"; rejected]);
    assert_eq!(controller.visual()["decisions"][0]["rejection_reason"], "arm_config refused");
    assert_eq!(controller.next()?, EffectIntent::Finish);

    let mut prompt = GepaController::new(config(1, 2, Value::Null))?;
    for _ in 0..64 {
        match prompt.next()? {
            EffectIntent::Trial(request) => prompt.apply(trial(request, 0.0, 0))?,
            EffectIntent::RoleTurn(spec) => prompt.apply(Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 1,
            }))?,
            EffectIntent::Materialize { intervention: InterventionSpec::PromptPatch(_), .. } => {
                let error = prompt
                    .apply(Fact::PreparationRejected { reason: "never sent".into() })
                    .err()
                    .ok_or("a prompt-patch PreparationRejected must be refused")?;
                assert_eq!(error, "GEPA fact_mismatch: pending materialize/prompt_patch received preparation_rejected");
                return Ok(());
            }
            other => return Err(format!("unexpected effect {other:?}")),
        }
    }
    Err("no prompt-patch materialization".into())
}
