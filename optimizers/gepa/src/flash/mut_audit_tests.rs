//! MUT-AUDIT (GEPA): a flash lane never consumes a no-measurement row as a score; it redraws
//! the identical request (FIX-INFRA-VOID). The FX-INFRA-WIRE flash test only checked that the
//! row's trace never reached state, so a mutant that scored the row 0 survived it.
//!
//! Flash decisions legitimately differ from a clean run (voids shift FIFO timing and child
//! naming), so the property is direct: every train score GEPA holds is the score the
//! simulator measures for that (policy, task), never the voided row's 0.

use hillclimb_contracts::{EffectIntent, FlightEntry, FlightView, OptimizerController, Slots};
use serde_json::json;

use super::super::{config, score};
use super::{fact, Voider};
use crate::{GepaController, Phase};

fn assert_scores_measured(c: &GepaController, stride: usize) -> Result<(), String> {
    for (policy, tasks) in &c.known_train_scores {
        for (task, held) in tasks {
            let measured = score(policy, task);
            if (held - measured).abs() > f64::EPSILON {
                return Err(format!("stride {stride}: {policy}/{task} holds {held}, measured {measured}"));
            }
        }
    }
    Ok(())
}

/// FIFO flash window (4 trial + 2 role slots); returns how many rows were voided.
fn flash_checked(stride: usize) -> Result<usize, String> {
    let mut c = GepaController::new(config(json!({"max_in_flight_candidates": 4})))?;
    c.begin_flash()?;
    let (mut voider, mut children, mut voided) = (Voider::new(stride), 0u64, 0usize);
    let mut window: Vec<FlightEntry> = Vec::new();
    let mut admitted = 0usize;
    for _ in 0..40_000 {
        if matches!(c.phase, Phase::Complete) {
            return Ok(voided);
        }
        let cancel = c.flash_cancel(&FlightView { entries: window.clone() })?;
        window.retain(|e| !cancel.contains(&e.effect_id));
        let trials = window.iter().filter(|e| matches!(e.intent, EffectIntent::Trial(_))).count();
        let free = Slots { trials: 4 - trials, roles: 2usize.saturating_sub(window.len() - trials) };
        let mut plan = c.flash_plan(&FlightView { entries: window.clone() }, free)?;
        if plan.is_empty() && window.is_empty() {
            let next = c.next()?;
            if next == EffectIntent::Finish {
                return Ok(voided);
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
            Some(void) => {
                voided += 1;
                void
            }
            None => fact(&entry.intent, &mut children)?,
        };
        c.apply_settled(&entry.intent, &entry.effect_id, fact)?;
        assert_scores_measured(&c, stride)?;
    }
    Err("flash run did not finish".to_owned())
}

#[test]
fn mut_audit_gepa_flash_redraws_and_measures_every_voided_request() -> Result<(), String> {
    for stride in [1, 2, 3] {
        assert!(flash_checked(stride)? > 0, "stride {stride}: nothing was voided");
    }
    Ok(())
}

/// A no-measurement row nobody waits for is not even an orphan score: without the flash guard
/// it reached `record_orphan`, which writes its 0 into `known_train_scores`.
#[test]
fn mut_audit_gepa_flash_never_records_a_no_measurement_orphan() -> Result<(), String> {
    let mut c = GepaController::new(config(json!({"max_in_flight_candidates": 4})))?;
    c.begin_flash()?;
    let request = hillclimb_contracts::TrialRequest {
        policy_id: "orphan-policy".into(),
        split: hillclimb_contracts::Split::TrainReflect,
        task_id: "train-1".into(),
        seed: 7,
        origin: hillclimb_contracts::TrialOrigin::Fresh,
    };
    let intent = EffectIntent::Trial(request.clone());
    let void = super::void(&request, 1);
    c.apply_settled(&intent, "run/1/0", void)?;
    assert!(!c.known_train_scores.contains_key("orphan-policy"), "a voided orphan was scored");
    let (search, replayed) = (c.search_rollouts, c.replayed_rollouts);
    let measured = fact(&intent, &mut 0)?;
    c.apply_settled(&intent, "run/2/0", measured)?;
    assert!(c.known_train_scores.contains_key("orphan-policy"), "control: a measured orphan is kept");
    assert_eq!((search + 1, replayed), (c.search_rollouts, c.replayed_rollouts));
    Ok(())
}
