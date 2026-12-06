//! Doc 34 Phase 5a: GEPA proposal fan-out and Phase 2b `ProposalFailed` handling.

use hillclimb_contracts::{
    AgentBackend, EffectIntent, Fact, OptimizerController, ProposalFailedReceipt,
    ProposalFailure, Role, RoleFailureClass, RoleTurnReceipt, RoleTurnSpec, SearchConfig, Split,
    TrialRecord, TrialRequest, WireCost,
};
use hillclimb_gepa::{synthetic_role, GepaController};
use serde_json::{json, Value};

fn config(iterations: u32, options: Value) -> SearchConfig {
    SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..5).map(|index| format!("train-{index}")).collect(),
        validation: (0..3).map(|index| format!("validation-{index}")).collect(),
        final_test: vec!["final-0".to_owned()],
        iterations,
        minibatch: 2,
        options,
    }
}

fn score(request: &TrialRequest) -> f64 {
    let row = request.task_id.trim_start_matches("validation-");
    match (&request.split, request.policy_id.as_str()) {
        (Split::TrainReflect, "seed") => 0.0,
        (Split::TrainReflect, _) => 1.0,
        (_, "seed") => f64::from(u8::from(row == "0")),
        (_, policy) => {
            // Distinct children lead distinct rows, so several can join the archive.
            let id: usize = policy.trim_start_matches("child-").parse().unwrap_or(0);
            if id % 3 == row.parse::<usize>().unwrap_or(0) % 3 {
                1.0
            } else {
                0.5
            }
        }
    }
}

fn trial(request: TrialRequest) -> Fact {
    let reward = score(&request);
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
        request,
        score: reward,
        trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
        cost: WireCost::Known(0),
        tokens: 1,
    })
}

fn role_fact(spec: &RoleTurnSpec) -> Result<Fact, String> {
    Ok(Fact::RoleTurn(RoleTurnReceipt {
        output: synthetic_role(spec)?,
        cost: WireCost::Known(0),
        tokens: 1,
    }))
}

fn failed_fact() -> Fact {
    Fact::ProposalFailed(ProposalFailedReceipt {
        failure: ProposalFailure {
            role: Role::ReflectiveProposer,
            policy_id: "seed".into(),
            backend: AgentBackend::Codex,
            class: RoleFailureClass::Timeout,
            attempts: 2,
            history: vec![RoleFailureClass::Timeout, RoleFailureClass::Timeout],
            detail: "timed out".into(),
        },
        cost: WireCost::Known(0),
        tokens: 0,
    })
}

/// Steps the controller to completion the way the engine does: when a role batch is
/// offered, every turn is admitted together and the facts are applied in request order,
/// checking after each that `next()` still matches the admitted tail. `fail` picks role
/// turns (by global index) answered with `ProposalFailed`.
fn drive(
    controller: &mut GepaController,
    fail: &dyn Fn(usize) -> bool,
    mut on_batch: impl FnMut(&GepaController, &[EffectIntent]) -> Result<(), String>,
) -> Result<usize, String> {
    let mut materialized = 0;
    let mut role_turns = 0;
    for _ in 0..4096 {
        match controller.next()? {
            EffectIntent::Trial(request) => controller.apply(trial(request))?,
            EffectIntent::RoleTurn(spec) => {
                let batch = controller.role_batch(16)?;
                let planned = if batch.is_empty() {
                    vec![EffectIntent::RoleTurn(spec)]
                } else {
                    on_batch(controller, &batch)?;
                    batch
                };
                for intent in planned {
                    if controller.next()? != intent {
                        return Err("admitted role batch diverged from controller".into());
                    }
                    let EffectIntent::RoleTurn(spec) = intent else {
                        return Err("role batch carried a non-role intent".into());
                    };
                    let fact = if fail(role_turns) {
                        failed_fact()
                    } else {
                        role_fact(&spec)?
                    };
                    role_turns += 1;
                    controller.apply(fact)?;
                }
            }
            EffectIntent::Materialize { .. } => {
                materialized += 1;
                controller.apply(Fact::Materialized {
                    policy_id: format!("child-{materialized}"),
                })?;
            }
            EffectIntent::Freeze { policy_id } => controller.apply(Fact::Frozen { policy_id })?,
            EffectIntent::TrialBatch { .. } => return Err("unexpected dispatch envelope".into()),
            EffectIntent::Finish => return Ok(role_turns),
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

fn checkpoint(controller: &GepaController) -> Result<Value, String> {
    serde_json::to_value(controller).map_err(|e| e.to_string())
}

#[test]
fn fanout_four_proposes_from_one_snapshot_and_replays_identically() -> Result<(), String> {
    let options = json!({"reflector": "direct_reflector", "proposal_fanout": 4});
    let mut controller = GepaController::new(config(6, options.clone()))?;
    let mut rounds = Vec::new();
    let turns = drive(&mut controller, &|_| false, |_, batch| {
        rounds.push(batch.to_vec());
        Ok(())
    })?;
    let first = rounds.first().ok_or("fan-out never offered a role batch")?;
    assert_eq!(first.len(), 4);
    let specs: Vec<&RoleTurnSpec> = first
        .iter()
        .filter_map(|intent| match intent {
            EffectIntent::RoleTurn(spec) => Some(spec),
            _ => None,
        })
        .collect();
    assert_eq!(specs.len(), 4);
    for (index, spec) in specs.iter().enumerate() {
        // One snapshot: same parent, evidence and inputs apart from the fan-out slot.
        assert_eq!(spec.policy_id, specs[0].policy_id);
        assert_eq!(spec.evidence, specs[0].evidence);
        assert_eq!(spec.input["fanout"], json!({"index": index, "count": 4}));
        let mut stripped = spec.input.clone();
        let mut base = specs[0].input.clone();
        stripped["fanout"] = Value::Null;
        base["fanout"] = Value::Null;
        assert_eq!(stripped, base);
    }
    assert_eq!(turns % 4, 0, "every round answers all four turns");
    let seen = decisions(&controller);
    assert!(seen.len() >= 4, "{seen:?}");
    assert!(seen.iter().any(|d| d == "frontier_accepted"), "{seen:?}");
    assert!(
        checkpoint(&controller)?.get("fanout").is_none(),
        "a finished run carries no fan-out state"
    );

    // Replay: the same ordered facts rebuild the same archive and history.
    let mut replay = GepaController::new(config(6, options.clone()))?;
    drive(&mut replay, &|_| false, |_, _| Ok(()))?;
    assert_eq!(checkpoint(&replay)?, checkpoint(&controller)?);

    // Resume from a checkpoint taken mid-round (two of four receipts applied).
    let mut partial = GepaController::new(config(6, options))?;
    loop {
        match partial.next()? {
            EffectIntent::Trial(request) => partial.apply(trial(request))?,
            EffectIntent::RoleTurn(_) => break,
            other => return Err(format!("unexpected intent before first proposal: {other:?}")),
        }
    }
    for _ in 0..2 {
        let EffectIntent::RoleTurn(spec) = partial.next()? else {
            return Err("fan-out round ended early".into());
        };
        partial.apply(role_fact(&spec)?)?;
    }
    let saved = checkpoint(&partial)?;
    assert!(saved.get("fanout").is_some(), "mid-round state is checkpointed");
    let mut resumed: GepaController =
        serde_json::from_value(saved).map_err(|e| e.to_string())?;
    assert_eq!(resumed.role_batch(16)?.len(), 2);
    drive(&mut resumed, &|_| false, |_, _| Ok(()))?;
    assert_eq!(checkpoint(&resumed)?, checkpoint(&controller)?);
    Ok(())
}

#[test]
fn fanout_one_matches_the_default_single_proposal_path() -> Result<(), String> {
    let mut default = GepaController::new(config(4, json!({"reflector": "direct_reflector"})))?;
    let mut explicit = GepaController::new(config(
        4,
        json!({"reflector": "direct_reflector", "proposal_fanout": 1}),
    ))?;
    let mut offered = 0;
    drive(&mut default, &|_| false, |_, _| {
        offered += 1;
        Ok(())
    })?;
    drive(&mut explicit, &|_| false, |_, _| {
        offered += 1;
        Ok(())
    })?;
    assert_eq!(offered, 0, "N = 1 never offers a role batch");
    // The checkpoint echoes the raw run config as given; everything derived from it
    // must be identical.
    let mut saved = checkpoint(&explicit)?;
    let mut baseline = checkpoint(&default)?;
    for state in [&mut saved, &mut baseline] {
        state
            .as_object_mut()
            .ok_or("checkpoint is not an object")?
            .remove("config");
    }
    assert_eq!(saved, baseline);
    assert!(saved.get("fanout").is_none());
    assert!(saved["options"].get("proposal_fanout").is_none());
    Ok(())
}

#[test]
fn fanout_zero_and_strict_fanout_are_rejected() {
    assert!(GepaController::new(config(2, json!({"proposal_fanout": 0}))).is_err());
    assert!(GepaController::new(config(
        2,
        json!({"mode": "strict_gepa_ai_parity", "proposal_fanout": 2}),
    ))
    .is_err());
}

#[test]
fn proposal_failed_is_no_proposal_and_the_run_advances() -> Result<(), String> {
    // Single proposal: the first turn fails, the generation ends without a child.
    let mut controller = GepaController::new(config(3, json!({"reflector": "direct_reflector"})))?;
    drive(&mut controller, &|turn| turn == 0, |_, _| Ok(()))?;
    let seen = decisions(&controller);
    assert_eq!(seen.first().map(String::as_str), Some("proposal_failed"));
    assert!(seen.len() >= 2, "{seen:?}");
    let first = &controller.visual()["decisions"][0];
    assert!(first["child"].is_null(), "{first}");

    // Fan-out: one failed slot in a round of four costs only that slot.
    let mut fanout = GepaController::new(config(
        4,
        json!({"reflector": "direct_reflector", "proposal_fanout": 4}),
    ))?;
    drive(&mut fanout, &|turn| turn == 1, |_, _| Ok(()))?;
    let seen = decisions(&fanout);
    assert_eq!(seen.get(1).map(String::as_str), Some("proposal_failed"));
    assert_eq!(
        seen.iter().filter(|d| *d == "proposal_failed").count(),
        1,
        "{seen:?}"
    );

    // Strict parity keeps failing loudly.
    let mut strict = GepaController::new(config(
        2,
        json!({"mode": "strict_gepa_ai_parity", "reflector": "direct_reflector"}),
    ))?;
    assert!(drive(&mut strict, &|_| true, |_, _| Ok(())).is_err());
    Ok(())
}
