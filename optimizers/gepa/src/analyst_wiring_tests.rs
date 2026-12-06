//! Analysts on: one launches, its finding lands later, proposers see it, replay is identical.
//! Analysts off: nothing changes. Strict: the option is refused.

use hillclimb_contracts::{
    EffectIntent, Fact, Finding, FindingRef, OptimizerController, Role, RoleTurnReceipt,
    RoleTurnSpec, SearchConfig, TrialRecord, WireCost,
};
use serde_json::{json, Value};

use crate::{synthetic_role, GepaController, GepaOptions};

fn config(options: Value) -> SearchConfig {
    SearchConfig {
        seed: 7,
        seed_policy: "seed".to_owned(),
        train: (0..6).map(|i| format!("train-{i}")).collect(),
        validation: (0..3).map(|i| format!("validation-{i}")).collect(),
        final_test: vec!["test-0".to_owned()],
        iterations: 8,
        minibatch: 2,
        options,
    }
}

fn analysts_on() -> Value {
    json!({"reflector": "direct_reflector",
           "analysts": {"enabled": true, "every_generations": 1, "max_concurrent": 1}})
}

struct Run {
    controller: GepaController,
    launched: Option<RoleTurnSpec>,
    applied_at: Option<u64>,
    proposer_inputs: Vec<(u64, Value)>,
}

/// Drives a synthetic run; the first analyst's finding lands `delay` steps after launch.
fn drive(options: Value, delay: u64, refs: Vec<FindingRef>) -> Result<Run, String> {
    let mut controller = GepaController::new(config(options))?;
    let mut run_launched: Option<(u64, RoleTurnSpec)> = None;
    let mut applied_at = None;
    let mut proposer_inputs = Vec::new();
    for step in 0..4000u64 {
        if run_launched.is_none() {
            if let Some(EffectIntent::RoleTurn(spec)) =
                controller.background_intents(1)?.into_iter().next()
            {
                run_launched = Some((step, spec));
            }
        }
        if let (Some((launch, spec)), None) = (&run_launched, applied_at) {
            if step == launch + delay {
                controller.apply(Fact::Finding(Finding {
                    id: spec.input["analyst_id"].as_str().unwrap_or_default().to_owned(),
                    author: String::new(),
                    base_version: 0,
                    applied_step: Some(step),
                    title: "rows fail on date parsing".to_owned(),
                    refs: refs.clone(),
                    body_md: "ISO dates break the parser.".to_owned(),
                }))?;
                applied_at = Some(step);
            }
        }
        let fact = match controller.next()? {
            EffectIntent::Trial(request) => {
                let score = ((request.policy_id.len() * 7 + request.task_id.len() + step as usize)
                    % 3) as f64
                    / 2.0;
                Fact::Trial(TrialRecord {
                    domain_visuals: None,
                    rollout_id: format!("{}-{}-{step}", request.policy_id, request.task_id),
                    request,
                    score,
                    trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                    cost: WireCost::Known(0),
                    tokens: 1,
                })
            }
            EffectIntent::RoleTurn(spec) => {
                proposer_inputs.push((step, spec.input.clone()));
                Fact::RoleTurn(RoleTurnReceipt {
                    output: synthetic_role(&spec)?,
                    cost: WireCost::Known(0),
                    tokens: 1,
                })
            }
            EffectIntent::Materialize { .. } => Fact::Materialized {
                policy_id: format!("p{step}"),
            },
            EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id },
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected intent {other:?}")),
        };
        controller.apply(fact)?;
    }
    Ok(Run {
        controller,
        launched: run_launched.map(|(_, spec)| spec),
        applied_at,
        proposer_inputs,
    })
}

#[test]
fn analyst_launches_finding_lands_later_and_reaches_the_proposer() -> Result<(), String> {
    let run = drive(analysts_on(), 5, vec![FindingRef::Row("train-1".into())])?;
    let spec = run.launched.ok_or("no analyst launched")?;
    assert_eq!(spec.role, Role::TraceAnalyst);
    assert_eq!(spec.input["analyst_id"], "ta-0000");
    assert_eq!(spec.input["author"], "trace_analyst#0");
    assert_eq!(spec.input["base_version"], 0);
    let applied = run.applied_at.ok_or("finding never applied")?;
    let findings = run.controller.analyst_findings();
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].applied_step, Some(applied));
    assert_eq!(findings[0].author, "trace_analyst#0");
    assert!(run
        .proposer_inputs
        .iter()
        .filter(|(step, _)| *step < applied)
        .all(|(_, input)| input.get("findings").is_none()));
    let after: Vec<&Value> = run
        .proposer_inputs
        .iter()
        .filter(|(step, _)| *step > applied)
        .map(|(_, input)| input)
        .collect();
    assert!(!after.is_empty(), "no proposal after the finding landed");
    for input in after {
        assert_eq!(input["findings"][0]["title"], "rows fail on date parsing");
        assert_eq!(input["findings"][0]["body_md"], "ISO dates break the parser.");
        assert_eq!(input["workspace_version"], 1);
    }
    Ok(())
}

#[test]
fn replay_with_the_same_apply_step_is_identical() -> Result<(), String> {
    let refs = vec![FindingRef::Candidate("seed".into())];
    let first = drive(analysts_on(), 3, refs.clone())?;
    let second = drive(analysts_on(), 3, refs)?;
    let state = |run: &Run| serde_json::to_value(&run.controller).map_err(|e| e.to_string());
    assert_eq!(state(&first)?, state(&second)?);
    assert_eq!(first.proposer_inputs, second.proposer_inputs);
    Ok(())
}

#[test]
fn leaked_validation_row_is_rejected() -> Result<(), String> {
    let run = drive(analysts_on(), 2, vec![FindingRef::Row("validation-0".into())])?;
    assert!(run.applied_at.is_some());
    assert!(run.controller.analyst_findings().is_empty());
    assert!(run
        .proposer_inputs
        .iter()
        .all(|(_, input)| input.get("findings").is_none()));
    Ok(())
}

#[test]
fn default_off_is_unchanged() -> Result<(), String> {
    let options = serde_json::to_value(GepaOptions::default()).map_err(|e| e.to_string())?;
    assert!(options.get("analysts").is_none());
    let run = drive(json!({"reflector": "direct_reflector"}), 3, vec![])?;
    assert!(run.launched.is_none());
    let state = serde_json::to_value(&run.controller).map_err(|e| e.to_string())?;
    assert!(state.get("analysts").is_none());
    let mut off = GepaController::new(config(json!({"reflector": "direct_reflector"})))?;
    assert!(off
        .apply(Fact::Finding(Finding {
            id: "ta-0000".into(),
            author: String::new(),
            base_version: 0,
            applied_step: Some(1),
            title: "t".into(),
            refs: vec![],
            body_md: String::new(),
        }))
        .is_err());
    Ok(())
}

#[test]
fn strict_refuses_analysts() {
    let error = GepaController::new(config(json!({
        "mode": "strict_gepa_ai_parity",
        "analysts": {"enabled": true}
    })))
    .err()
    .unwrap_or_default();
    assert!(error.contains("analysts"), "{error}");
}

/// Gap 5: the engine's drop notification (`Finding::dropped`) frees the analyst slot at
/// once, so the next generation can launch instead of waiting `STALE_GENERATIONS`.
#[test]
fn dropped_analyst_notification_frees_the_slot_immediately() -> Result<(), String> {
    let mut controller = GepaController::new(config(analysts_on()))?;
    let mut launches: Vec<u64> = Vec::new();
    for step in 0..4000u64 {
        if let Some(EffectIntent::RoleTurn(spec)) =
            controller.background_intents(1)?.into_iter().next()
        {
            if !launches.is_empty() {
                launches.push(spec.input["generation"].as_u64().unwrap_or(u64::MAX));
                break;
            }
            launches.push(spec.input["generation"].as_u64().unwrap_or(u64::MAX));
            let id = spec.input["analyst_id"].as_str().unwrap_or_default().to_owned();
            controller.apply(Fact::Finding(Finding::dropped(id, step)))?;
            assert!(controller.analysts.lane.in_flight.is_empty());
            assert!(controller.analysts.findings.is_empty());
        }
        let fact = match controller.next()? {
            EffectIntent::Trial(request) => Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{}-{step}", request.policy_id, request.task_id),
                request,
                score: 0.5,
                trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::RoleTurn(spec) => Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::Materialize { .. } => Fact::Materialized { policy_id: format!("p{step}") },
            EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id },
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected intent {other:?}")),
        };
        controller.apply(fact)?;
    }
    let [first, second] = launches[..] else {
        return Err(format!("expected two launches, got {launches:?}"));
    };
    assert!(second > first && second - first < 4, "relaunch gap {first}->{second}");
    Ok(())
}

fn row_text(task_id: &str) -> String {
    format!("Please convert the shipment date for {task_id} into ISO format today")
}

/// Leakage: a finding whose body quotes >= 40 chars of a validation row's input is refused,
/// using the row content the controller saw in validation trial traces; training row content
/// is never a quote source.
#[test]
fn finding_quoting_validation_row_content_is_rejected() -> Result<(), String> {
    let mut controller = GepaController::new(config(analysts_on()))?;
    let mut pending: Option<String> = None;
    for step in 0..4000u64 {
        if pending.is_none() {
            if let Some(EffectIntent::RoleTurn(spec)) =
                controller.background_intents(1)?.into_iter().next()
            {
                pending = spec.input["analyst_id"].as_str().map(str::to_owned);
            }
        }
        if let Some(id) = pending.clone().filter(|_| !controller.analysts.heldout_quotes.is_empty()) {
            assert!(controller.analysts.heldout_quotes.contains(&row_text("validation-0")));
            assert!(!controller.analysts.heldout_quotes.contains(&row_text("train-0")));
            let quoted = &row_text("validation-0")[5..60];
            controller.apply(Fact::Finding(Finding {
                id: id.clone(),
                author: String::new(),
                base_version: 0,
                applied_step: Some(step),
                title: "dates fail".to_owned(),
                refs: vec![],
                body_md: format!("The failing row reads: {quoted}"),
            }))?;
            assert_eq!(controller.analysts.rejected, vec![id]);
            assert!(controller.analysts.findings.is_empty());
            return Ok(());
        }
        let fact = match controller.next()? {
            EffectIntent::Trial(request) => Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{}-{step}", request.policy_id, request.task_id),
                trace: json!({"inputs": row_text(&request.task_id), "feedback": "f"}),
                request,
                score: 0.5,
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::RoleTurn(spec) => Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::Materialize { .. } => Fact::Materialized { policy_id: format!("p{step}") },
            EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id },
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected intent {other:?}")),
        };
        controller.apply(fact)?;
    }
    Err("no analyst launched after validation trials".to_owned())
}

/// A direct-reflector analyst has no workspace mount, so its input carries the bounded,
/// training-only workspace summary as text instead of the file map.
#[test]
fn direct_analyst_input_carries_the_bounded_training_summary() -> Result<(), String> {
    let run = drive(analysts_on(), 10_000, vec![])?;
    let spec = run.launched.ok_or("no analyst launched")?;
    let summary = spec.input["workspace_summary"]
        .as_str()
        .ok_or_else(|| format!("no workspace_summary in {}", spec.input))?;
    assert!(!summary.trim().is_empty());
    assert!(summary.len() <= crate::workspace::DEFAULT_SUMMARY_CAP_BYTES);
    assert!(!summary.contains("validation-0"), "summary leaked a validation row id");
    assert!(spec.input.get(crate::workspace_input::WORKSPACE_INPUT_KEY).is_none());
    assert!(spec.evidence.iter().all(|r| r.request.split == hillclimb_contracts::Split::TrainReflect));
    Ok(())
}

/// Fan-out: a finding that lands mid-round is held until the round closes, so every proposal
/// of one round sees the same findings; it is published right after.
#[test]
fn fanout_round_sees_one_findings_snapshot() -> Result<(), String> {
    let mut options = analysts_on();
    options["proposal_fanout"] = json!(2);
    let mut controller = GepaController::new(config(options))?;
    let mut pending: Option<String> = None;
    let mut held = false;
    for step in 0..4000u64 {
        if pending.is_none() {
            if let Some(EffectIntent::RoleTurn(spec)) =
                controller.background_intents(1)?.into_iter().next()
            {
                pending = spec.input["analyst_id"].as_str().map(str::to_owned);
            }
        }
        if let (Some(id), false) = (pending.clone(), held) {
            if controller.fanout.collecting() {
                let before = controller.fanout_spec(1)?.input;
                controller.apply(Fact::Finding(Finding {
                    id,
                    author: String::new(),
                    base_version: 0,
                    applied_step: Some(step),
                    title: "dates fail".to_owned(),
                    refs: vec![],
                    body_md: String::new(),
                }))?;
                assert_eq!(controller.fanout_spec(1)?.input, before, "round inputs changed");
                assert!(controller.analyst_findings().is_empty());
                assert_eq!(controller.analysts.pending.len(), 1);
                held = true;
            }
        }
        if held && !controller.fanout.collecting() && !matches!(controller.phase, crate::Phase::Propose) {
            assert_eq!(controller.analyst_findings().len(), 1);
            assert!(controller.analysts.pending.is_empty());
            return Ok(());
        }
        let fact = match controller.next()? {
            EffectIntent::Trial(request) => Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{}-{step}", request.policy_id, request.task_id),
                request,
                score: 0.5,
                trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::RoleTurn(spec) => Fact::RoleTurn(RoleTurnReceipt {
                output: synthetic_role(&spec)?,
                cost: WireCost::Known(0),
                tokens: 1,
            }),
            EffectIntent::Materialize { .. } => Fact::Materialized { policy_id: format!("p{step}") },
            EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id },
            EffectIntent::Finish => break,
            other => return Err(format!("unexpected intent {other:?}")),
        };
        controller.apply(fact)?;
    }
    Err(format!("held={held}: no mid-round finding was published"))
}
