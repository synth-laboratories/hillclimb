//! FX-INFRA-WIRE (GEPA): a no-measurement row (`trace.no_measurement`, infra failed before
//! dispatch) is never scored. Batch redraws the identical request and decides exactly what a
//! clean run decides; flash lanes redraw it and no state ever holds the row.

use std::collections::BTreeSet;

use hillclimb_contracts::{
    EffectIntent, Fact, FlightEntry, FlightView, OptimizerController, RoleTurnReceipt, Slots, Split, TrialRecord,
    WireCost,
};
use serde_json::{json, Value};

use super::{config, score};
use crate::{synthetic_role, GepaController, Phase};

fn void(request: &hillclimb_contracts::TrialRequest, ordinal: usize) -> Fact {
    Fact::Trial(TrialRecord {
        domain_visuals: None,
        rollout_id: format!("no_measurement-{ordinal}"),
        request: request.clone(),
        score: 0.0,
        trace: json!({"no_measurement": {"code": "infra_unavailable", "by": "test", "cause": "never_spawned"}}),
        cost: WireCost::Known(0),
        tokens: 0,
    })
}

fn fact(intent: &EffectIntent, children: &mut u64) -> Result<Fact, String> {
    Ok(match intent {
        EffectIntent::Trial(request) => Fact::Trial(TrialRecord {
            domain_visuals: None,
            rollout_id: format!("{}-{}", request.policy_id, request.task_id),
            request: request.clone(),
            score: score(&request.policy_id, &request.task_id),
            trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
            cost: WireCost::Known(1),
            tokens: 1,
        }),
        EffectIntent::RoleTurn(spec) => {
            Fact::RoleTurn(RoleTurnReceipt { output: synthetic_role(spec)?, cost: WireCost::Known(1), tokens: 1 })
        }
        EffectIntent::Materialize { .. } => {
            *children += 1;
            Fact::Materialized { policy_id: format!("child-{children}") }
        }
        EffectIntent::Freeze { policy_id } => Fact::Frozen { policy_id: policy_id.clone() },
        other => return Err(format!("unexpected intent {other:?}")),
    })
}

/// Voids the first occurrence of every `stride`-th distinct trial request.
struct Voider {
    stride: usize,
    seen: BTreeSet<String>,
    ordinal: usize,
    splits: BTreeSet<String>,
}

impl Voider {
    fn new(stride: usize) -> Self {
        Self { stride, seen: BTreeSet::new(), ordinal: 0, splits: BTreeSet::new() }
    }

    fn take(&mut self, intent: &EffectIntent) -> Option<Fact> {
        let EffectIntent::Trial(request) = intent else { return None };
        let key = serde_json::to_string(request).ok()?;
        if self.stride == 0 || !self.seen.insert(key) {
            return None;
        }
        self.ordinal += 1;
        if !self.ordinal.is_multiple_of(self.stride) {
            return None;
        }
        self.splits.insert(format!("{:?}", request.split));
        Some(void(request, self.ordinal))
    }
}

fn serial(stride: usize) -> Result<(String, BTreeSet<String>), String> {
    let mut c = GepaController::new(config(Value::Null))?;
    let (mut voider, mut children) = (Voider::new(stride), 0u64);
    for step in 0..40_000 {
        let intent = c.next()?;
        if intent == EffectIntent::Finish {
            let summary = (&c.history, &c.selected, c.search_rollouts, c.replayed_rollouts);
            return Ok((serde_json::to_string(&summary).map_err(|e| e.to_string())?, voider.splits));
        }
        if let Some(void) = voider.take(&intent) {
            c.apply_settled(&intent, &format!("run/{step}/0"), void)?;
            if c.next()? != intent {
                return Err(format!("no-measurement row was not redrawn: {intent:?}"));
            }
            continue;
        }
        let fact = fact(&intent, &mut children)?;
        c.apply_settled(&intent, &format!("run/{step}/0"), fact)?;
    }
    Err("serial run did not finish".to_owned())
}

/// FIFO flash window (4 trial + 2 role slots), checkpoint round trip after every apply.
fn flash(stride: usize) -> Result<(GepaController, usize), String> {
    let mut c = GepaController::new(config(json!({"max_in_flight_candidates": 4})))?;
    c.begin_flash()?;
    let (mut voider, mut children) = (Voider::new(stride), 0u64);
    let mut window: Vec<FlightEntry> = Vec::new();
    let mut admitted = 0usize;
    for _ in 0..40_000 {
        if matches!(c.phase, Phase::Complete) {
            return Ok((c, voider.ordinal));
        }
        let cancel = c.flash_cancel(&FlightView { entries: window.clone() })?;
        window.retain(|e| !cancel.contains(&e.effect_id));
        let trials = window.iter().filter(|e| matches!(e.intent, EffectIntent::Trial(_))).count();
        let free = Slots { trials: 4 - trials, roles: 2usize.saturating_sub(window.len() - trials) };
        let mut plan = c.flash_plan(&FlightView { entries: window.clone() }, free)?;
        if plan.is_empty() && window.is_empty() {
            let next = c.next()?;
            if next == EffectIntent::Finish {
                return Ok((c, voider.ordinal));
            }
            plan = vec![next];
        }
        for intent in plan {
            admitted += 1;
            window.push(FlightEntry {
                effect_id: format!("run/{admitted}/0"),
                intent,
                admitted_version: c.version(),
                settled: true,
            });
        }
        let entry = window.remove(0);
        let fact = match voider.take(&entry.intent) {
            Some(void) => void,
            None => fact(&entry.intent, &mut children)?,
        };
        c.apply_settled(&entry.intent, &entry.effect_id, fact)?;
        let text = serde_json::to_string(&c).map_err(|e| e.to_string())?;
        c = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        c.assert_invariants()?;
    }
    Err("flash run did not finish".to_owned())
}

#[test]
fn gepa_batch_skips_no_measurement_rows_and_redraws_them() -> Result<(), String> {
    let (clean, _) = serial(0)?;
    for stride in [1, 2, 3] {
        let (state, splits) = serial(stride)?;
        assert_eq!(state, clean, "stride {stride}: a no-measurement row changed a decision");
        if stride == 1 {
            for split in [Split::TrainReflect, Split::ValPareto, Split::FinalTest] {
                assert!(splits.contains(&format!("{split:?}")), "stride 1 must void a {split:?} row");
            }
        }
    }
    Ok(())
}

#[test]
fn gepa_flash_lanes_never_hold_a_no_measurement_row() -> Result<(), String> {
    for stride in [1, 3] {
        let (c, voided) = flash(stride)?;
        assert!(voided > 0, "stride {stride}: nothing was voided");
        let text = serde_json::to_string(&c).map_err(|e| e.to_string())?;
        assert!(!text.contains("no_measurement"), "stride {stride}: a no-measurement row reached state");
    }
    Ok(())
}

/// Same-parent open lanes never share a fresh minibatch row (FX-INFRA-WIRE item 5): train is
/// wide enough that every draw can avoid the open lanes' rows.
fn assert_lanes_disjoint(c: &GepaController) -> Result<(), String> {
    for (index, lane) in c.flash.lanes.iter().enumerate() {
        for other in &c.flash.lanes[..index] {
            if other.generation.parent != lane.generation.parent {
                continue;
            }
            if let Some(row) = lane.generation.minibatch.iter().find(|row| other.generation.minibatch.contains(row)) {
                return Err(format!("lanes {} and {} both drew {row}", other.id, lane.id));
            }
        }
    }
    Ok(())
}

fn wide(options: Value) -> hillclimb_contracts::SearchConfig {
    let mut wide = config(options);
    wide.train = (0..64).map(|i| format!("train-{i}")).collect();
    wide
}

#[test]
fn gepa_flash_lanes_never_overlap_fresh_rows_and_screen_duplicates() -> Result<(), String> {
    let mut c = GepaController::new(wide(json!({"max_in_flight_candidates": 4, "fresh_training_reviews": true})))?;
    c.begin_flash()?;
    assert!(c.rejects_duplicates(), "flash lanes must screen duplicate children");
    let batch = GepaController::new(wide(json!({"fresh_training_reviews": true})))?;
    assert!(!batch.rejects_duplicates(), "batch keeps the configured default");
    let mut children = 0u64;
    let mut window: Vec<FlightEntry> = Vec::new();
    let (mut admitted, mut peak) = (0usize, 0usize);
    for _ in 0..40_000 {
        assert_lanes_disjoint(&c)?;
        peak = peak.max(c.flash.lanes.len());
        if matches!(c.phase, Phase::Complete) {
            break;
        }
        let cancel = c.flash_cancel(&FlightView { entries: window.clone() })?;
        window.retain(|e| !cancel.contains(&e.effect_id));
        let trials = window.iter().filter(|e| matches!(e.intent, EffectIntent::Trial(_))).count();
        let free = Slots { trials: 4 - trials, roles: 2usize.saturating_sub(window.len() - trials) };
        let mut plan = c.flash_plan(&FlightView { entries: window.clone() }, free)?;
        if plan.is_empty() && window.is_empty() {
            let next = c.next()?;
            if next == EffectIntent::Finish {
                break;
            }
            plan = vec![next];
        }
        for intent in plan {
            admitted += 1;
            window.push(FlightEntry { effect_id: format!("run/{admitted}/0"), intent, admitted_version: c.version(), settled: true });
        }
        let entry = window.remove(0);
        let fact = fact(&entry.intent, &mut children)?;
        c.apply_settled(&entry.intent, &entry.effect_id, fact)?;
    }
    assert!(peak >= 2, "the run never had two lanes open");
    Ok(())
}

#[path = "mut_audit_tests.rs"]
mod mut_audit_tests;
