//! Doc 34 Phase 4 wiring: parent selectors, objectives and candidate screening, end to end in
//! synthetic mode.

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, RoleTurnReceipt, RoleTurnSpec, SearchConfig, Split,
    TrialRecord, TrialRequest, WireCost,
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

/// Runs to completion. `score` returns (reward, cost micros or unknown).
fn run(
    controller: &mut GepaController,
    mut score: impl FnMut(&TrialRequest) -> (f64, Option<u64>),
    mut role: impl FnMut(&RoleTurnSpec) -> Result<Value, String>,
) -> Result<Vec<TrialRequest>, String> {
    let mut trials = Vec::new();
    let mut materialized = 0;
    for _ in 0..2048 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                let (reward, cost) = score(&request);
                trials.push(request.clone());
                controller.apply(Fact::Trial(TrialRecord {
                    domain_visuals: None,
                    rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
                    request,
                    score: reward,
                    trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                    cost: cost.map_or(WireCost::Absent, WireCost::Known),
                    tokens: 1,
                }))?;
            }
            EffectIntent::RoleTurn(spec) => {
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
                controller.apply(Fact::Frozen { policy_id })?;
            }
            EffectIntent::TrialBatch { .. } => return Err("unexpected dispatch envelope".into()),
            EffectIntent::Finish => return Ok(trials),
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

fn row(request: &TrialRequest) -> usize {
    request
        .task_id
        .trim_start_matches("validation-")
        .parse()
        .unwrap_or(usize::MAX)
}

/// Seed trains at 0, children at 1; validation from `val(policy, row)`.
fn scored(
    val: impl Fn(&str, usize) -> (f64, Option<u64>),
) -> impl FnMut(&TrialRequest) -> (f64, Option<u64>) {
    move |request| match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => (0.0, Some(1)),
        (Split::TrainReflect, "child-1") => (0.5, Some(1)),
        (Split::TrainReflect, _) => (1.0, Some(1)),
        (Split::ValPareto, policy) => val(policy, row(request)),
        _ => (0.5, Some(1)),
    }
}

#[test]
fn current_best_selector_never_returns_to_the_seed_and_is_deterministic() -> Result<(), String> {
    let val = |policy: &str, row: usize| match policy {
        "seed" => (f64::from(u8::from(row == 0)), Some(1)),
        "child-1" => (f64::from(u8::from(row != 0)), Some(1)),
        _ => (0.9, Some(1)),
    };
    let options = json!({"parent_selector": "current_best"});
    let mut first = GepaController::new(config(3, 2, options.clone()))?;
    let trials = run(&mut first, scored(val), synthetic_role)?;
    let mut second = GepaController::new(config(3, 2, options))?;
    assert_eq!(run(&mut second, scored(val), synthetic_role)?, trials);
    // child-1 ties the seed's mean and is later, so current_best never picks the seed again.
    let child_validated = trials
        .iter()
        .position(|r| r.split == Split::ValPareto && r.policy_id == "child-1")
        .ok_or("child-1 was never validated")?;
    assert!(trials[child_validated..]
        .iter()
        .all(|r| !(r.split == Split::TrainReflect && r.policy_id == "seed")));
    assert!(trials[child_validated..]
        .iter()
        .any(|r| r.split == Split::TrainReflect && r.policy_id == "child-1"));
    Ok(())
}

#[test]
fn invalid_selector_parameters_are_refused() {
    let options = json!({"parent_selector": {"top_k_pareto": {"k": 0}}});
    assert!(GepaController::new(config(1, 2, options)).is_err());
}

/// Seed [1,1,0] at cost 5; child [1,0,1] at cost `child_cost` on row 0.
fn tie_rows(child_cost: Option<u64>) -> impl Fn(&str, usize) -> (f64, Option<u64>) {
    move |policy, row| match (policy, row) {
        ("seed", 2) => (0.0, Some(5)),
        ("seed", _) => (1.0, Some(5)),
        (_, 0) => (1.0, child_cost),
        (_, 1) => (0.0, Some(5)),
        (_, _) => (1.0, Some(5)),
    }
}

#[test]
fn cost_tie_break_replaces_the_seed_on_exactly_the_tied_row() -> Result<(), String> {
    let mut reward_only = GepaController::new(config(1, 3, Value::Null))?;
    run(&mut reward_only, scored(tie_rows(Some(1))), synthetic_role)?;
    assert_eq!(reward_only.visual()["instance_coverage"], json!([2, 2]));

    let options = json!({"objectives": {"mode": "cost_tie_break"}});
    let mut tie_break = GepaController::new(config(1, 3, options))?;
    run(&mut tie_break, scored(tie_rows(Some(1))), synthetic_role)?;
    assert_eq!(decisions(&tie_break), vec!["frontier_accepted"]);
    // Row 0 (tied reward, child cheaper) moves to the child; row 1 stays with the seed.
    assert_eq!(tie_break.visual()["instance_coverage"], json!([1, 2]));
    Ok(())
}

#[test]
fn unknown_cost_gains_nothing_from_the_tie_break() -> Result<(), String> {
    let options = json!({"objectives": {"mode": "cost_tie_break"}});
    let mut controller = GepaController::new(config(1, 3, options))?;
    run(&mut controller, scored(tie_rows(None)), synthetic_role)?;
    assert_eq!(controller.visual()["instance_coverage"], json!([2, 2]));
    Ok(())
}

#[test]
fn cost_ceiling_rejects_the_child_before_archiving() -> Result<(), String> {
    let options = json!({"objectives": {"ceiling": {"cost_usd_max": 0.000002}}});
    let mut controller = GepaController::new(config(1, 3, options))?;
    run(&mut controller, scored(tie_rows(Some(1))), synthetic_role)?;
    assert_eq!(decisions(&controller), vec!["frontier_rejected"]);
    assert_eq!(controller.visual()["instance_coverage"], json!([3]));
    Ok(())
}

#[test]
fn full_front_keeps_candidates_below_the_reward_floor_off() -> Result<(), String> {
    let weak = |policy: &str, row: usize| match (policy, row) {
        ("seed", _) => (0.5, Some(5)),
        (_, 0) => (1.0, Some(1)),
        (_, _) => (0.0, Some(1)),
    };
    let options = json!({"objectives": {"mode": {"full_front": {"reward_floor": 0.6}}}});
    let mut controller = GepaController::new(config(1, 3, options))?;
    run(&mut controller, scored(weak), synthetic_role)?;
    assert_eq!(decisions(&controller), vec!["frontier_rejected"]);
    Ok(())
}

#[test]
fn duplicate_proposals_are_rejected_before_evaluation() -> Result<(), String> {
    let same = |_: &RoleTurnSpec| -> Result<Value, String> {
        Ok(json!({"kind": "prompt_patch", "patch": {"stage2_system": "same text"}}))
    };
    let val = |_: &str, _: usize| (0.5, Some(1));
    let mut plain = GepaController::new(config(3, 2, Value::Null))?;
    run(&mut plain, scored(val), same)?;
    assert!(!decisions(&plain).iter().any(|d| d == "proposal_malformed"));

    let mut dedupe = GepaController::new(config(3, 2, json!({"reject_duplicates": true})))?;
    let trials = run(&mut dedupe, scored(val), same)?;
    let decided = decisions(&dedupe);
    assert_eq!(decided.first().map(String::as_str), Some("frontier_accepted"));
    assert!(decided[1..].iter().all(|d| d == "proposal_malformed" || d == "perfect_parent"));
    // Only child-1 was ever evaluated.
    assert!(trials.iter().all(|r| r.policy_id == "seed" || r.policy_id == "child-1"));
    Ok(())
}

#[test]
fn loss_weighted_component_selection_runs_deterministically() -> Result<(), String> {
    let options = json!({
        "component_selection": "loss_weighted",
        "prompt_levers": ["stage2_system", "stage1_system"],
    });
    let val = |policy: &str, _: usize| if policy == "seed" { (0.0, Some(1)) } else { (0.5, Some(1)) };
    let mut first = GepaController::new(config(3, 2, options.clone()))?;
    let trials = run(&mut first, scored(val), synthetic_role)?;
    let mut second = GepaController::new(config(3, 2, options))?;
    assert_eq!(run(&mut second, scored(val), synthetic_role)?, trials);
    Ok(())
}
