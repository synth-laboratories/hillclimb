//! Seeded flash-window simulator driving GEPA's lanes to completion.

use std::collections::BTreeSet;

use hillclimb_contracts::{
    EffectIntent, Fact, FlightEntry, FlightView, OptimizerController, RoleTurnReceipt,
    SearchConfig, Slots, Split, TrialRecord, WireCost,
};
use serde_json::{json, Value};

use crate::{synthetic_role, Decision, GepaController, Phase};

fn config(options: Value) -> SearchConfig {
    config_train(options, 8)
}

fn config_train(options: Value, train: usize) -> SearchConfig {
    SearchConfig {
        seed: 7,
        seed_policy: "seed".to_owned(),
        train: (0..train).map(|i| format!("train-{i}")).collect(),
        validation: (0..4).map(|i| format!("val-{i}")).collect(),
        final_test: vec!["test-0".to_owned()],
        iterations: 10,
        minibatch: 3,
        options,
    }
}

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// Children named `child-n` get better with n, so some are accepted.
fn score(policy: &str, task: &str) -> f64 {
    let quality = policy.strip_prefix("child-").and_then(|n| n.parse::<u64>().ok()).map_or(30, |n| (35 + 8 * n).min(95));
    if mix(hash(policy) ^ hash(task)) % 100 < quality { 1.0 } else { 0.0 }
}

struct Flight {
    entry: FlightEntry,
    left: u32,
    trial: bool,
    role: bool,
}

#[derive(Default)]
struct Stats {
    busy: usize,
    possible: usize,
    overlap_ticks: usize,
    occupancy: usize,
    ticks: usize,
    applied_search_trials: usize,
    cancelled: BTreeSet<String>,
    /// Per tick: lane (id, parent, phase) and the admitted plan kinds.
    trace: Vec<String>,
}

/// How effects settle in [`simulate_with`].
#[derive(Clone, Copy)]
struct Shape {
    role_ticks: u32,
    /// Every trial takes one tick (a loaded engine tick settles the whole window at once);
    /// otherwise 1-3 ticks, seeded.
    wave: bool,
    score: fn(&str, &str) -> f64,
}

/// Admit via `flash_plan` with `k` trial and `r` role slots, settle in seeded-random order,
/// apply with `apply_settled`, loop until complete.
fn simulate(c: &mut GepaController, k: usize, r: usize, role_ticks: u32, seed: u64) -> Result<Stats, String> {
    simulate_with(c, k, r, Shape { role_ticks, wave: false, score }, seed)
}

fn phase_tag(phase: &Phase) -> String {
    match phase {
        Phase::Evaluate(e) => format!("eval:{:?}", e.panel),
        Phase::Propose => "propose".to_owned(),
        Phase::Materialize(_) => "materialize".to_owned(),
        other => format!("{other:?}").chars().take(12).collect(),
    }
}

fn simulate_with(c: &mut GepaController, k: usize, r: usize, shape: Shape, seed: u64) -> Result<Stats, String> {
    let Shape { role_ticks, wave, score } = shape;
    let mut rng = seed;
    let mut flights: Vec<Flight> = Vec::new();
    let mut stats = Stats::default();
    let mut admissions = 0u64;
    let mut children = 0u64;
    for _tick in 0..20_000 {
        if matches!(c.phase, Phase::Complete) {
            assert!(flights.is_empty(), "complete with work in flight");
            return Ok(stats);
        }
        // Cancel first; cancelled effects are never applied.
        let view = FlightView { entries: flights.iter().map(|f| f.entry.clone()).collect() };
        let cancel = c.flash_cancel(&view)?;
        assert_eq!(cancel, c.flash_cancel(&view)?, "cancel must be pure");
        flights.retain(|f| !cancel.contains(&f.entry.effect_id));
        stats.cancelled.extend(cancel);
        let view = FlightView { entries: flights.iter().map(|f| f.entry.clone()).collect() };
        let busy_trials = flights.iter().filter(|f| f.trial).count();
        let busy_roles = flights.iter().filter(|f| f.role).count();
        let free = Slots { trials: k - busy_trials, roles: r.saturating_sub(busy_roles) };
        let mut plan = c.flash_plan(&view, free)?;
        assert_eq!(plan, c.flash_plan(&view, free)?, "plan must be pure");
        assert!(
            !plan.iter().any(|i| matches!(i, EffectIntent::Freeze { .. } | EffectIntent::Finish)),
            "flash_plan returned a serial barrier: {plan:?}"
        );
        assert!(plan.iter().filter(|i| matches!(i, EffectIntent::Trial(_))).count() <= free.trials);
        assert!(plan.iter().filter(|i| matches!(i, EffectIntent::RoleTurn(_))).count() <= free.roles);
        for (index, intent) in plan.iter().enumerate() {
            assert!(!view.contains(intent), "duplicate of an in-flight intent: {intent:?}");
            assert!(!plan[..index].contains(intent), "duplicate within a plan: {intent:?}");
        }
        if plan.is_empty() && flights.is_empty() {
            let next = c.next()?;
            if next == EffectIntent::Finish {
                return Ok(stats);
            }
            // The engine's serial fall-through (freeze, final test).
            plan = vec![next];
        }
        for intent in plan {
            if intent == EffectIntent::Finish {
                return Ok(stats);
            }
            rng = mix(rng);
            let trial = matches!(intent, EffectIntent::Trial(_));
            let role = matches!(intent, EffectIntent::RoleTurn(_));
            let left = if trial && !wave { 1 + (rng % 3) as u32 } else if role { role_ticks } else { 1 };
            flights.push(Flight {
                entry: FlightEntry { effect_id: format!("run/{admissions}/0"), intent, admitted_version: c.version(), settled: false },
                left, trial, role,
            });
            admissions += 1;
        }
        let trials_now = flights.iter().filter(|f| f.trial).count();
        stats.trace.push(format!(
            "lanes {:?} | trials {trials_now} roles {} mats {}",
            c.flash.lanes.iter().map(|l| (l.id, l.generation.parent.clone(), phase_tag(&l.phase))).collect::<Vec<_>>(),
            flights.iter().filter(|f| f.role).count(),
            flights.iter().filter(|f| matches!(f.entry.intent, EffectIntent::Materialize { .. })).count(),
        ));
        let work = work_rows(c);
        stats.possible += k.min(work);
        stats.busy += trials_now.min(k.min(work));
        stats.occupancy += trials_now;
        stats.ticks += 1;
        if flights.iter().any(|f| f.role) && trials_now > 0 {
            stats.overlap_ticks += 1;
        }
        for flight in &mut flights {
            flight.left = flight.left.saturating_sub(1);
            flight.entry.settled = flight.left == 0;
        }
        let mut settled: Vec<Flight> = Vec::new();
        let mut rest = Vec::new();
        for flight in flights.drain(..) {
            if flight.entry.settled { settled.push(flight) } else { rest.push(flight) }
        }
        flights = rest;
        // Seeded-random settle order.
        for index in (1..settled.len()).rev() {
            rng = mix(rng);
            settled.swap(index, (rng % (index as u64 + 1)) as usize);
        }
        for flight in settled {
            assert!(!stats.cancelled.contains(&flight.entry.effect_id));
            let intent = flight.entry.intent;
            let fact = match &intent {
                EffectIntent::Trial(request) => {
                    if request.split != Split::FinalTest {
                        stats.applied_search_trials += 1;
                    }
                    Fact::Trial(TrialRecord {
                        domain_visuals: None,
                        rollout_id: format!("{}-{}", request.policy_id, request.task_id),
                        request: request.clone(),
                        score: score(&request.policy_id, &request.task_id),
                        trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                        cost: WireCost::Known(1),
                        tokens: 1,
                    })
                }
                EffectIntent::RoleTurn(spec) => Fact::RoleTurn(RoleTurnReceipt { output: synthetic_role(spec)?, cost: WireCost::Known(1), tokens: 1 }),
                EffectIntent::Materialize { .. } => {
                    children += 1;
                    Fact::Materialized { policy_id: format!("child-{children}") }
                }
                EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id: policy_id.clone() },
                other => return Err(format!("unexpected admitted intent {other:?}")),
            };
            c.apply_settled(&intent, &flight.entry.effect_id, fact)?;
            // Checkpoint round trip after every apply, as the engine does.
            let text = serde_json::to_string(&*c).map_err(|e| e.to_string())?;
            *c = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            c.assert_invariants().map_err(|e| format!("{e} after {intent:?}: phase {:?} active {} lanes {}", c.phase, c.flash.active, c.flash.lanes.len()))?;
        }
    }
    Err("simulation did not finish".to_owned())
}

/// Trial rows the controller still waits for (unrecorded, not buffered), from its state.
fn work_rows(c: &GepaController) -> usize {
    let open = |phase: &Phase, pending: &[TrialRecord]| match phase {
        Phase::Evaluate(e) => e.tasks[e.records.len()..]
            .iter()
            .filter(|t| !pending.iter().any(|r| &r.request.task_id == *t))
            .count(),
        _ => 0,
    };
    let main = if c.flash.active { 0 } else { open(&c.phase, &c.flash.main_pending) };
    main + c.flash.lanes.iter().map(|l| open(&l.phase, &l.pending)).sum::<usize>()
}

fn flash(extra: Value) -> Result<GepaController, String> {
    flash_train(extra, 8)
}

fn flash_train(extra: Value, train: usize) -> Result<GepaController, String> {
    let mut options = json!({"max_in_flight_candidates": 4});
    if let (Some(o), Some(e)) = (options.as_object_mut(), extra.as_object()) {
        o.extend(e.clone());
    }
    let mut controller = GepaController::new(config_train(options, train))?;
    controller.begin_flash()?;
    Ok(controller)
}

#[test]
fn flash_run_completes_without_duplicates_and_keeps_trial_slots_busy() -> Result<(), String> {
    let mut c = flash(json!({}))?;
    assert!(c.supports_flash());
    let stats = simulate(&mut c, 4, 2, 20, 11)?;
    assert!(c.selected.is_some());
    assert!(stats.possible > 0);
    let utilization = stats.busy as f64 / stats.possible as f64;
    assert!(utilization >= 0.8, "trial utilization {utilization}");
    let occupancy = stats.occupancy as f64 / (4 * stats.ticks) as f64;
    eprintln!("flash sim: utilization when work exists {utilization:.3}, raw occupancy {occupancy:.3}");
    assert!(stats.overlap_ticks > 0, "trials never overlapped a proposer turn");
    assert!(c.history.len() <= c.config.iterations as usize);
    Ok(())
}

#[test]
fn flash_archive_is_deterministic_for_a_fixed_seed() -> Result<(), String> {
    let run = |seed| -> Result<String, String> {
        let mut c = flash(json!({}))?;
        simulate(&mut c, 3, 2, 7, seed)?;
        serde_json::to_string(&(c.frontier(), &c.history, &c.selected)).map_err(|e| e.to_string())
    };
    assert_eq!(run(5)?, run(5)?);
    Ok(())
}

#[test]
fn strict_parity_refuses_flash_and_default_serializes_nothing() -> Result<(), String> {
    let strict = json!({"mode": "strict_gepa_ai_parity", "reflector": "direct_reflector"});
    let c = GepaController::new(config(strict.clone()))?;
    assert!(!c.supports_flash());
    assert!(c.flash_plan(&FlightView::default(), Slots { trials: 4, roles: 1 })?.is_empty());
    let mut both = strict;
    both["max_in_flight_candidates"] = json!(4);
    assert!(GepaController::new(config(both)).is_err());
    let default = GepaController::new(config(Value::Null))?;
    assert!(default.supports_flash(), "unset K takes the flash default on a flash run");
    let text = serde_json::to_value(&default).map_err(|e| e.to_string())?;
    assert!(text.get("flash").is_none());
    let options = text.get("options").ok_or("options")?;
    for key in ["max_in_flight_candidates", "staleness_policy", "delta_max"] {
        assert!(options.get(key).is_none(), "{key} serialized at default");
    }
    Ok(())
}

#[test]
fn stale_candidates_are_discarded_with_usage_kept() -> Result<(), String> {
    // Lanes wait while a parent has too few unheld unseen rows (OPT-3), so with 8 train rows
    // and minibatch 3 at most two seed lanes overlap and an acceptance rarely lands while a
    // sibling is still screening. 24 rows let 4 lanes overlap on the seed, which is the
    // schedule staleness guards: some seed in the sweep must discard a stale candidate under
    // each policy, and usage is checked on every seed.
    let wide = |options: Value| flash_train(options, 24);
    let (mut full_stale, mut guarded_stale) = (false, false);
    for seed in 0..32 {
        let mut c = wide(json!({"staleness_policy": "full", "max_in_flight_candidates": 4}))?;
        let stats = simulate(&mut c, 4, 4, 3, seed)?;
        full_stale |= c.history.iter().any(|g| g.decision == Decision::StaleDiscarded);
        assert_eq!(c.search_rollouts + c.replayed_rollouts, stats.applied_search_trials);
        let mut guarded = wide(json!({"delta_max": 0}))?;
        let stats = simulate(&mut guarded, 4, 4, 3, seed)?;
        assert_eq!(guarded.search_rollouts + guarded.replayed_rollouts, stats.applied_search_trials);
        guarded_stale |= guarded.history.iter().any(|g| g.decision == Decision::StaleDiscarded);
    }
    assert!(full_stale && guarded_stale, "no stale discard: full {full_stale}, guarded {guarded_stale}");
    Ok(())
}

#[test]
fn provably_rejected_rows_are_cancelled_and_never_applied() -> Result<(), String> {
    let mut cancelled = 0;
    for seed in 0..24 {
        let mut c = flash(json!({"confirm_full_train": true}))?;
        // `simulate` asserts no cancelled effect is ever applied.
        cancelled += simulate(&mut c, 8, 2, 4, seed)?.cancelled.len();
        assert!(c.selected.is_some());
    }
    assert!(cancelled > 0, "no in-flight row was cancelled");
    Ok(())
}

#[test]
fn concurrent_proposer_turns_are_matched_by_intent() -> Result<(), String> {
    let mut c = flash(json!({}))?;
    // Four role slots and slow proposers: several turns are in flight at once.
    simulate(&mut c, 4, 4, 15, 21)?;
    assert!(c.proposals_completed >= 2);
    Ok(())
}

#[test]
fn concurrent_lanes_never_overshoot_max_search_rollouts() -> Result<(), String> {
    for seed in 0..16 {
        for limit in [24usize, 40] {
            let mut c = flash(json!({"max_search_rollouts": limit, "confirm_full_train": true}))?;
            // `simulate` checks `assert_invariants` (search_rollouts <= limit) after every
            // apply; several lanes validate concurrently here (8 trial slots, fast proposers).
            simulate(&mut c, 8, 4, 2, seed)?;
            assert!(c.search_rollouts <= limit, "seed {seed}: {} > {limit}", c.search_rollouts);
        }
    }
    Ok(())
}

/// Serial driver (the batch scheduler's `next()` path): no `begin_flash`.
fn serial(c: &mut GepaController) -> Result<String, String> {
    let mut children = 0u64;
    for step in 0..20_000 {
        let intent = c.next()?;
        let fact = match &intent {
            EffectIntent::Finish => {
                let summary = (&c.history, &c.selected, c.search_rollouts, c.replayed_rollouts);
                return serde_json::to_string(&summary).map_err(|e| e.to_string());
            }
            EffectIntent::Trial(request) => Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{}", request.policy_id, request.task_id),
                request: request.clone(),
                score: score(&request.policy_id, &request.task_id),
                trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                cost: WireCost::Known(1),
                tokens: 1,
            }),
            EffectIntent::RoleTurn(spec) => Fact::RoleTurn(RoleTurnReceipt { output: synthetic_role(spec)?, cost: WireCost::Known(1), tokens: 1 }),
            EffectIntent::Materialize { .. } => {
                children += 1;
                Fact::Materialized { policy_id: format!("child-{children}") }
            }
            EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id: policy_id.clone() },
            other => return Err(format!("unexpected serial intent {other:?}")),
        };
        c.apply_settled(&intent, &format!("run/{step}/0"), fact)?;
    }
    Err("serial run did not finish".to_owned())
}

/// FIX 6: `max_in_flight_candidates >= 2` on a batch run (no `begin_flash`) must not
/// silently take the lane path (early rejection on, lane routing): it runs exactly as K = 1.
#[test]
fn batch_with_in_flight_candidates_runs_exactly_as_k1() -> Result<(), String> {
    let mut lanes_option = GepaController::new(config(json!({"max_in_flight_candidates": 4})))?;
    assert!(lanes_option.supports_flash(), "the option still allows a flash run");
    assert!(!lanes_option.early_reject_enabled(), "batch K=4 turned early rejection on");
    let mut k1 = GepaController::new(config(Value::Null))?;
    assert_eq!(serial(&mut lanes_option)?, serial(&mut k1)?);
    Ok(())
}

/// W-GEPA-PLAN: unset `max_in_flight_candidates` is K = 1 on a batch run (identical to an
/// explicit 1) and the flash default K on a flash run; fan-out keeps the default batch-only.
#[test]
fn unset_in_flight_is_one_on_batch_and_flash_default_on_flash() -> Result<(), String> {
    let mut unset = GepaController::new(config(Value::Null))?;
    let mut explicit = GepaController::new(config(json!({"max_in_flight_candidates": 1})))?;
    assert!(!explicit.supports_flash());
    assert_eq!(serial(&mut unset)?, serial(&mut explicit)?);
    let mut flash_default = GepaController::new(config(Value::Null))?;
    flash_default.begin_flash()?;
    assert!(flash_default.flash_lanes());
    assert_eq!(flash_default.in_flight_bound(), super::FLASH_DEFAULT_IN_FLIGHT as usize);
    let stats = simulate(&mut flash_default, 4, 4, 3, 3)?;
    assert!(stats.overlap_ticks > 0, "flash default never overlapped a trial with a proposer");
    let fanout = GepaController::new(config(json!({"proposal_fanout": 2})))?;
    assert!(!fanout.supports_flash());
    Ok(())
}

#[path = "no_measurement_tests.rs"]
mod no_measurement_tests;

/// GEPA-OVERLAP regression (engine `flash_int_e2e_tests::gepa_flash_end_to_end_with_three_
/// candidates_in_flight`): the engine's synthetic shape, 6 train rows, minibatch 3, K = 3,
/// two role slots, 4 iterations. Disjoint lanes cap the seed at two lanes (6 / 3), which
/// propose in lockstep; once every seed row is decided, the next lanes must still overlap a
/// proposer turn instead of opening one at a time (the replay wait made them serial, so no
/// trial ran during any role turn).
#[test]
fn engine_shaped_run_overlaps_trials_with_proposer_turns() -> Result<(), String> {
    for seed in 0..8 {
        let mut c = flash_train(json!({"max_in_flight_candidates": 3}), 6)?;
        c.config.iterations = 4;
        let stats = simulate(&mut c, 16, 2, 10, seed)?;
        assert!(c.history.len() <= 4);
        assert!(stats.overlap_ticks > 0, "seed {seed}: no trial ran during a proposer turn; history {:?}",
            c.history.iter().map(|g| (g.parent.clone(), g.minibatch.clone(), g.decision)).collect::<Vec<_>>());
    }
    Ok(())
}

/// Engine synthetic scores (`hillclimb-engine/src/runtime/synthetic.rs`): every child beats
/// the seed on every row, so each child is accepted and validated.
fn engine_score(policy: &str, task: &str) -> f64 {
    let variation = (mix(hash(policy) ^ hash(task)) % 256) as f64 / 4096.0;
    if policy.starts_with("child-") { 0.8125 + variation } else { 0.125 + variation }
}

/// The engine shape (6 train rows, minibatch 3, K = 3, two role slots) with `iterations`,
/// when a loaded engine tick settles the whole window at once: role turns and trials all
/// settle in the tick after admission, so a trial overlaps a proposer turn only when one
/// plan admits both. Returns overlapping ticks per seed 0..8 and each seed's trace.
fn wave_settled_engine_shape(iterations: u32) -> Result<Vec<(usize, String)>, String> {
    (0..8)
        .map(|seed| {
            let mut c = flash_train(json!({"max_in_flight_candidates": 3}), 6)?;
            c.config.iterations = iterations;
            let shape = Shape { role_ticks: 1, wave: true, score: engine_score };
            let stats = simulate_with(&mut c, 16, 2, shape, seed)?;
            assert!(c.history.len() <= iterations as usize);
            let history: Vec<_> = c.history.iter().map(|g| (g.parent.clone(), g.child.clone(), g.minibatch.clone(), g.decision)).collect();
            Ok((stats.overlap_ticks, format!("seed {seed}: history {history:?}\n{}", stats.trace.join("\n"))))
        })
        .collect()
}

/// GEPA-LOAD: the engine gate `gepa_flash_end_to_end_with_three_candidates_in_flight` (4
/// iterations) read overlap 0 in a loaded full-lib run.
#[test]
fn wave_settled_engine_shape_overlaps_trials_with_proposer_turns() -> Result<(), String> {
    let mut failed = Vec::new();
    for iterations in [4, 6] {
        for (overlap, trace) in wave_settled_engine_shape(iterations)? {
            eprintln!("iterations {iterations} overlap {overlap} {}", trace.lines().next().unwrap_or(""));
            if overlap == 0 {
                failed.push(format!("iterations {iterations}: {trace}"));
            }
        }
    }
    assert!(failed.is_empty(), "no trial admitted beside a proposer turn:\n{}", failed.join("\n\n"));
    Ok(())
}
