//! Pure flash planning and cancellation over the open lanes.

use hillclimb_contracts::{
    EffectIntent, FlightView, OptimizerController, Slots, TrialOrigin, TrialRequest,
};
use serde_json::json;

use super::{apply::wants, Lane};
use crate::{Evaluation, GepaController, Panel, Phase};

fn rows<'a>(
    evaluation: &'a Evaluation,
    seed: u64,
    pending: &'a [hillclimb_contracts::TrialRecord],
) -> impl Iterator<Item = TrialRequest> + 'a {
    evaluation.tasks[evaluation.records.len().min(evaluation.tasks.len())..]
        .iter()
        .filter(move |task| !pending.iter().any(|r| &r.request.task_id == *task))
        .map(move |task| TrialRequest {
            policy_id: evaluation.policy.clone(),
            split: evaluation.panel.split(),
            task_id: task.clone(),
            seed,
            origin: TrialOrigin::Fresh,
        })
}

/// The lane id stamped into a flash proposer turn's input (stable across archive changes,
/// unlike the rest of the role input).
pub(crate) fn role_candidate(intent: &EffectIntent) -> Option<u64> {
    let EffectIntent::RoleTurn(spec) = intent else { return None };
    spec.input.get("flash")?.get("candidate")?.as_u64()
}

impl GepaController {
    /// `next()` while the lane machine runs the search: the head of an empty-window plan.
    pub(crate) fn flash_next(&self) -> Result<Option<EffectIntent>, String> {
        if !self.flash_routing() || !self.flash.active {
            return Ok(None);
        }
        self.plan_flash(&FlightView::default(), Slots { trials: 1, roles: 1 })?
            .into_iter()
            .next()
            .map(Some)
            .ok_or_else(|| "GEPA flash search has no plannable work".to_owned())
    }

    /// `flash_plan`: trial rows (minibatch panels first, then validation, by candidate age),
    /// one proposer turn and one materialize at a time. Pure; never repeats `view`.
    pub(crate) fn plan_flash(&self, view: &FlightView, free: Slots) -> Result<Vec<EffectIntent>, String> {
        if !self.flash_routing() {
            return Ok(Vec::new());
        }
        let seed = self.config.seed;
        let mut out: Vec<EffectIntent> = Vec::new();
        // `max_search_rollouts`: admission counts settled (`search_rollouts`) plus in-flight
        // search rows against the cap, so concurrent lanes never overshoot it.
        let mut trials = if self.flash.active {
            free.trials.min(self.search_rollouts_left(view))
        } else {
            free.trials
        };
        let mut admit_trial = |request: TrialRequest, out: &mut Vec<EffectIntent>| {
            let intent = EffectIntent::Trial(request);
            if trials > 0 && !view.contains(&intent) && !out.contains(&intent) {
                out.push(intent);
                trials -= 1;
            }
        };
        if !self.flash.active {
            match &self.phase {
                Phase::Evaluate(e) => {
                    for request in rows(e, seed, &self.flash.main_pending) {
                        admit_trial(request, &mut out);
                    }
                }
                _ => {
                    let intent = self.next()?;
                    // Freeze/Finish are serial: the engine drains the window and asks `next()`.
                    let serial = matches!(intent, EffectIntent::Freeze { .. } | EffectIntent::Finish);
                    if !serial && !view.contains(&intent) {
                        out.push(intent);
                    }
                }
            }
            return Ok(out);
        }
        let lanes = &self.flash.lanes;
        for validation in [false, true] {
            for lane in lanes {
                let Phase::Evaluate(e) = &lane.phase else { continue };
                if (e.panel == Panel::ChildValidation) != validation {
                    continue;
                }
                for request in rows(e, seed, &lane.pending) {
                    admit_trial(request, &mut out);
                }
            }
        }
        // Proposer turns (role slots) and materializations (no slot) for every lane that
        // waits on one, oldest entry first; each intent carries its lane id.
        let mut roles = free.roles;
        let mut committed = self.committed_lanes(Some(view));
        let bound = self.in_flight_bound();
        let mut waiting: Vec<&Lane> = lanes
            .iter()
            .filter(|lane| matches!(lane.phase, Phase::Propose | Phase::Materialize(_)))
            .collect();
        waiting.sort_by_key(|lane| lane.ticket);
        for lane in waiting {
            let role = matches!(lane.phase, Phase::Propose);
            if role && roles == 0 {
                continue;
            }
            let in_flight = view.entries.iter().any(|f| role_candidate(&f.intent) == Some(lane.id));
            if role && (in_flight || committed >= bound) {
                continue;
            }
            let intent = self.lane_intent(lane.id)?;
            if view.contains(&intent) || out.contains(&intent) {
                continue;
            }
            if role {
                roles -= 1;
                committed += 1;
            }
            out.push(intent);
        }
        Ok(out)
    }

    /// Search rows admissible under `max_search_rollouts`: the limit minus rows already
    /// counted minus search rows in flight (final-test rows never count).
    fn search_rollouts_left(&self, view: &FlightView) -> usize {
        let Some(limit) = self.options.max_search_rollouts else {
            return usize::MAX;
        };
        let in_flight = view
            .entries
            .iter()
            .filter(|entry| {
                matches!(&entry.intent, EffectIntent::Trial(r) if r.split != hillclimb_contracts::Split::FinalTest)
            })
            .count();
        limit.saturating_sub(self.search_rollouts).saturating_sub(in_flight)
    }

    /// The open lane whose own current request is exactly `intent` (oldest first).
    pub(crate) fn lane_for_intent(&self, intent: &EffectIntent) -> Result<Option<u64>, String> {
        let mut waiting: Vec<&Lane> = self
            .flash
            .lanes
            .iter()
            .filter(|lane| matches!(lane.phase, Phase::Propose | Phase::Materialize(_)))
            .collect();
        waiting.sort_by_key(|lane| lane.ticket);
        if let Some(id) = role_candidate(intent) {
            return Ok(waiting
                .iter()
                .find(|lane| lane.id == id && matches!(lane.phase, Phase::Propose))
                .map(|lane| lane.id));
        }
        for lane in waiting {
            if self.lane_intent(lane.id)? == *intent {
                return Ok(Some(lane.id));
            }
        }
        Ok(None)
    }

    /// The lane's sequential `next()` on a scratch copy, stamped with lane identity.
    fn lane_intent(&self, id: u64) -> Result<EffectIntent, String> {
        let lane: &Lane = self
            .flash
            .lanes
            .iter()
            .find(|lane| lane.id == id)
            .ok_or_else(|| format!("GEPA flash lane {id} is not open"))?;
        let mut scratch = self.clone();
        scratch.phase = lane.phase.clone();
        scratch.generation = Some(lane.generation.clone());
        scratch.flash.lane_ctx = true;
        let mut intent = scratch.next()?;
        if let EffectIntent::RoleTurn(spec) = &mut intent {
            if let Some(input) = spec.input.as_object_mut() {
                input.insert(
                    "flash".to_owned(),
                    json!({"candidate": lane.id, "archive_version": lane.version}),
                );
            }
        }
        Ok(intent)
    }

    /// `flash_cancel`: in-flight trial rows no open panel waits for (their candidate was
    /// rejected early, ended at confirmation, or discarded as stale).
    pub(crate) fn cancel_flash(&self, view: &FlightView) -> Vec<String> {
        if !self.flash_routing() {
            return Vec::new();
        }
        let seed = self.config.seed;
        view.entries
            .iter()
            .filter(|entry| match &entry.intent {
                EffectIntent::Trial(request) => {
                    let main = !self.flash.active
                        && matches!(&self.phase, Phase::Evaluate(e) if wants(e, seed, request));
                    let lane = self.flash.lanes.iter().any(|lane| {
                        matches!(&lane.phase, Phase::Evaluate(e) if wants(e, seed, request))
                    });
                    !main && !lane
                }
                _ => false,
            })
            .map(|entry| entry.effect_id.clone())
            .collect()
    }
}
