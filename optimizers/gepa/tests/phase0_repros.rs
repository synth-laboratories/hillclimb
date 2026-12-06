//! Phase 0 reproductions for doc 34 (GEPA superset plan). Each test asserts the behaviour the
//! plan wants. They failed before Phase 1 and pass on new (semantics version 1) runs.

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, RoleTurnReceipt, SearchConfig, Split, TrialRecord,
    TrialRequest, WireCost,
};
use hillclimb_gepa::{synthetic_role, GepaController};
use serde_json::{json, Value};

/// The engine admits at most this many trials per batch (`hillclimb-engine/src/batch.rs`).
const ENGINE_MAX_BATCH: usize = 128;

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

fn trial(request: TrialRequest, score: f64) -> Fact {
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
        request,
        score,
        trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
        cost: WireCost::Known(0),
        tokens: 1,
    })
}

#[derive(Default)]
struct Drive {
    /// Admitted trials whose request no longer matched `controller.next()` when its receipt
    /// was applied: the engine's "admitted batch diverged from controller" condition.
    diverged: Vec<TrialRequest>,
    frozen: Option<String>,
    /// Every admitted multi-trial batch, in order.
    batches: Vec<Vec<TrialRequest>>,
}

/// Drives the controller the way the engine does: admit `trial_batch(MAX_BATCH)` when it has
/// at least two trials, then apply receipts in order, checking each against `next()` first
/// (`hillclimb-engine/src/step.rs` `pending_matches`).
fn drive(
    controller: &mut GepaController,
    mut score: impl FnMut(&TrialRequest) -> f64,
) -> Result<Drive, String> {
    let mut out = Drive::default();
    let mut materialized = 0usize;
    for _ in 0..512 {
        let batch = controller.trial_batch(ENGINE_MAX_BATCH)?;
        if batch.len() >= 2 {
            out.batches.push(batch.clone());
            for request in batch {
                if controller.next()? != EffectIntent::Trial(request.clone()) {
                    out.diverged.push(request);
                    break;
                }
                let reward = score(&request);
                controller.apply(trial(request, reward))?;
            }
            continue;
        }
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let reward = score(&request);
                controller.apply(trial(request, reward))?;
            }
            EffectIntent::RoleTurn(spec) => controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 1,
            }))?,
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => {
                out.frozen = Some(policy_id.clone());
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::TrialBatch { .. } => return Err("unexpected dispatch envelope".into()),
            EffectIntent::Finish => return Ok(out),
        }
    }
    Err("controller did not finish".into())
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

/// Finding: the child confirmation panel is admitted whole by `plan_trial_batch`
/// (`minibatch.rs:52-60`), but `apply_record` can reject it mid-panel (`minibatch.rs:118-131`).
/// The admitted tail then no longer matches `next()` and the engine fails with
/// "admitted batch diverged from controller" (`hillclimb-engine/src/step.rs:297`).
#[test]
fn confirmation_panel_rejection_never_strands_admitted_trials() -> Result<(), String> {
    let mut controller =
        GepaController::new(config(3, 2, json!({"confirm_full_train": true})))?;
    let mut seed_train = 0usize;
    let mut child_train = 0usize;
    let run = drive(&mut controller, |request| match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => {
            seed_train += 1;
            // Parent minibatch (2 rows) scores 0; parent confirmation (3 rows) scores 1.
            if seed_train <= 2 { 0.0 } else { 1.0 }
        }
        (Split::TrainReflect, _) => {
            child_train += 1;
            // Child minibatch (2 rows) scores 1; child confirmation scores 0, so the
            // rejection is provable after the second of three confirmation rows.
            if child_train <= 2 { 1.0 } else { 0.0 }
        }
        _ => 0.5,
    })?;
    assert!(
        decisions(&controller).iter().any(|d| d == "confirmation_rejected"),
        "scenario must reach a confirmation rejection: {:?}",
        decisions(&controller)
    );
    assert!(
        run.diverged.is_empty(),
        "admitted confirmation trials diverged from the controller: {:?}",
        run.diverged
    );
    Ok(())
}

/// Finding: a child with the best validation mean that strictly leads no validation row is
/// dropped from the archive (`optimizers/shared/src/pareto.rs:179-184`, via
/// `frontier.rs:57-59`), so it can never become champion. Upstream gepa-ai at 3f160c29 keeps
/// every validated candidate in `program_candidates` and picks the best by validation average
/// (`core/state.py:963-1026`, `strategies/eval_policy.py:43-53`).
#[test]
fn best_average_child_stays_in_archive_and_wins_freeze() -> Result<(), String> {
    let mut controller = GepaController::new(config(2, 3, Value::Null))?;
    let run = drive(&mut controller, |request| {
        let row = request.task_id.trim_start_matches("validation-");
        match (&request.split, request.policy_id.as_str()) {
            (Split::TrainReflect, "seed") => 0.0,
            (Split::TrainReflect, "child-1") => 0.5,
            (Split::TrainReflect, _) => 1.0,
            // seed [1, 0, 0] (mean 0.33), child-1 [0, 1, 1] (mean 0.67),
            // child-2 [0.9, 0.9, 0.9] (mean 0.9, leads no row).
            (_, "seed") => f64::from(u8::from(row == "0")),
            (_, "child-1") => f64::from(u8::from(row != "0")),
            (_, _) => 0.9,
        }
    })?;
    assert_eq!(
        decisions(&controller),
        vec!["frontier_accepted", "frontier_accepted"],
        "child-2 must enter the archive"
    );
    assert_eq!(run.frozen.as_deref(), Some("child-2"));
    Ok(())
}

/// Finding: `start_generation` reserves only 2 x minibatch rollouts (`minibatch.rs:292-298`)
/// and ignores the validation panel (and the confirmation panel when `confirm_full_train`).
/// A generation can then spend its minibatch rollouts on a child that can never be validated
/// and ends `BudgetDeferred` (`minibatch.rs:271-273`).
#[test]
fn generation_starts_only_when_budget_covers_validation() -> Result<(), String> {
    // Seed validation 2 + parent minibatch 2 + child minibatch 2 = 6; child validation needs 2 more.
    let mut controller =
        GepaController::new(config(3, 2, json!({"max_search_rollouts": 6})))?;
    drive(&mut controller, |request| {
        match (&request.split, request.policy_id.as_str()) {
            (_, "seed") => 0.0,
            _ => 1.0,
        }
    })?;
    let decided = decisions(&controller);
    assert!(
        !decided.iter().any(|d| d == "budget_deferred"),
        "a generation was started that the budget could not validate: {decided:?}"
    );
    Ok(())
}

/// Same finding with `confirm_full_train`: the reserve ignores the 2 x (train - minibatch)
/// confirmation rollouts as well as validation.
#[test]
fn generation_starts_only_when_budget_covers_confirmation() -> Result<(), String> {
    // Seed validation 2 + minibatches 4 = 6 fits; confirmation needs 6 more and validation 2.
    let mut controller = GepaController::new(config(
        3,
        2,
        json!({"max_search_rollouts": 9, "confirm_full_train": true}),
    ))?;
    drive(&mut controller, |request| {
        match (&request.split, request.policy_id.as_str()) {
            (_, "seed") => 0.0,
            _ => 1.0,
        }
    })?;
    let decided = decisions(&controller);
    assert!(
        !decided.iter().any(|d| d == "budget_deferred"),
        "a generation was started that the budget could not confirm and validate: {decided:?}"
    );
    Ok(())
}

/// Lane d1 finding: with a high-scoring parent the child minibatch shrank to `ceil(slack)`
/// rows and sent nothing when that was below 2, so the child ran one row at a time. The
/// non-strict child minibatch is now admitted whole; the loss is still rejected, and no
/// admitted row diverges from the controller.
#[test]
fn child_minibatch_is_admitted_whole_after_a_high_scoring_parent() -> Result<(), String> {
    let mut controller = GepaController::new(config(1, 2, Value::Null))?;
    let mut seed_train = 0usize;
    let run = drive(&mut controller, |request| match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => {
            seed_train += 1;
            // Parent minibatch [1, 0]: a child 0 on its first row has provably lost.
            if seed_train == 1 { 1.0 } else { 0.0 }
        }
        (Split::TrainReflect, _) => 0.0,
        _ => 0.5,
    })?;
    let child_batches: Vec<usize> = run
        .batches
        .iter()
        .filter(|batch| {
            batch
                .iter()
                .all(|r| r.split == Split::TrainReflect && r.policy_id != "seed")
        })
        .map(Vec::len)
        .collect();
    assert_eq!(child_batches, vec![2], "child minibatch must be one batch of 2");
    assert_eq!(decisions(&controller), vec!["minibatch_rejected"]);
    assert!(run.diverged.is_empty(), "diverged: {:?}", run.diverged);
    Ok(())
}

/// Lane d1 finding: on an exact validation-mean tie the non-strict champion was the later
/// child (lineage tier, training passes, frontier index). Upstream keeps the earliest.
#[test]
fn exact_validation_tie_keeps_the_earliest_frontier_point() -> Result<(), String> {
    let mut controller = GepaController::new(config(1, 2, Value::Null))?;
    let run = drive(&mut controller, |request| {
        let row = request.task_id.trim_start_matches("validation-");
        match (&request.split, request.policy_id.as_str()) {
            (Split::TrainReflect, "seed") => 0.0,
            (Split::TrainReflect, _) => 1.0,
            // seed [1, 0], child [0, 1]: equal means, each leads one row.
            (_, "seed") => f64::from(u8::from(row == "0")),
            (_, _) => f64::from(u8::from(row == "1")),
        }
    })?;
    assert_eq!(decisions(&controller), vec!["frontier_accepted"]);
    assert_eq!(run.frozen.as_deref(), Some("seed"));
    Ok(())
}
