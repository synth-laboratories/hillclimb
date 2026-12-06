//! Any-order apply for flash lanes: trial facts keyed by request identity, buffered until
//! their panel order; role and materialize receipts go to the owning lane.

use hillclimb_contracts::{EffectIntent, Fact, Split, TrialRecord, TrialRequest};

use super::Lane;
use crate::{admission, Decision, Evaluation, GepaController, Panel, Phase};

pub(crate) fn wants(evaluation: &Evaluation, seed: u64, request: &TrialRequest) -> bool {
    evaluation.policy == request.policy_id
        && evaluation.panel.split() == request.split
        && seed == request.seed
        && evaluation.tasks[evaluation.records.len().min(evaluation.tasks.len())..]
            .contains(&request.task_id)
}

fn phase_kind(phase: &Phase) -> u8 {
    match phase {
        Phase::Evaluate(_) => 0,
        Phase::Propose => 1,
        Phase::Materialize(_) => 2,
        Phase::Freeze(_) | Phase::Complete => 3,
    }
}

impl GepaController {
    /// Flash routing entry for `apply`.
    pub(crate) fn flash_apply(&mut self, fact: Fact) -> Result<(), String> {
        match fact {
            Fact::Trial(record) => self.flash_trial(record)?,
            fact @ (Fact::RoleTurn(_) | Fact::ProposalFailed(_)) => {
                let id = self.owner(1).ok_or("GEPA flash has no lane awaiting a proposer receipt")?;
                self.with_lane(id, |c, _| c.apply_sequential(fact))?;
            }
            fact @ (Fact::Materialized { .. } | Fact::PreparationRejected { .. }) => {
                let id = self.owner(2).ok_or("GEPA flash has no lane awaiting materialization")?;
                self.with_lane(id, |c, _| c.apply_sequential(fact))?;
            }
            Fact::Finding(finding) => return self.apply_finding(finding),
            fact => self.apply_sequential(fact)?,
        }
        self.flash_after()
    }

    /// `apply_settled`: role and materialize receipts go to the lane whose own request is
    /// exactly `intent`; trial facts must carry `intent`'s request.
    pub(crate) fn flash_apply_settled(&mut self, intent: &EffectIntent, fact: Fact) -> Result<(), String> {
        if !self.flash_routing() {
            return self.apply_sequential(fact);
        }
        match (intent, fact) {
            (EffectIntent::Trial(request), Fact::Trial(record)) if record.request != *request => Err(
                format!("gepa_flash_unkeyed_fact: trial record does not settle {request:?}"),
            ),
            (EffectIntent::RoleTurn(_) | EffectIntent::Materialize { .. }, fact)
                if self.flash.active =>
            {
                let id = self.lane_for_intent(intent)?.ok_or_else(|| {
                    format!("gepa_flash_unkeyed_fact: no open candidate asked for {intent:?}")
                })?;
                self.with_lane(id, |c, _| c.apply_sequential(fact))?;
                self.flash_after()
            }
            (_, fact) => self.flash_apply(fact),
        }
    }

    /// Lane in `kind` (1 = Propose, 2 = Materialize) with the oldest entry ticket.
    pub(crate) fn owner(&self, kind: u8) -> Option<u64> {
        self.flash
            .lanes
            .iter()
            .filter(|lane| phase_kind(&lane.phase) == kind)
            .min_by_key(|lane| lane.ticket)
            .map(|lane| lane.id)
    }

    fn flash_trial(&mut self, record: TrialRecord) -> Result<(), String> {
        // FIX-INFRA-VOID: a no-measurement row reaches no lane (not even as an orphan); the
        // request is neither pending nor in flight, so the owning lane redraws it.
        if !record.is_measurement() {
            return Ok(());
        }
        let seed = self.config.seed;
        let mut wanted = false;
        if !self.flash.active {
            if let Phase::Evaluate(e) = &self.phase {
                if wants(e, seed, &record.request) {
                    self.flash.main_pending.push(record.clone());
                    wanted = true;
                    let mut pending = std::mem::take(&mut self.flash.main_pending);
                    let result = self.drain(&mut pending);
                    self.flash.main_pending = pending;
                    result?;
                }
            }
        }
        let mut counted = wanted;
        let ids: Vec<u64> = self
            .flash
            .lanes
            .iter_mut()
            .filter(|lane| {
                matches!(&lane.phase, Phase::Evaluate(e) if wants(e, seed, &record.request))
                    && !lane.pending.iter().any(|r| r.request == record.request)
            })
            .map(|lane| {
                lane.pending.push(record.clone());
                if std::mem::replace(&mut counted, true) {
                    lane.shared.push(record.rollout_id.clone());
                }
                lane.id
            })
            .collect();
        for id in &ids {
            self.with_lane(*id, |c, pending| c.drain(pending))?;
        }
        if !wanted && ids.is_empty() {
            self.record_orphan(&record);
        }
        Ok(())
    }

    /// Applies buffered records in panel order until the next one has not arrived.
    fn drain(&mut self, pending: &mut Vec<TrialRecord>) -> Result<(), String> {
        loop {
            let Phase::Evaluate(e) = &self.phase else { return Ok(()) };
            if !self.flash.lane_ctx
                && !matches!(e.panel, Panel::SeedValidation | Panel::FinalTest | Panel::SeedFinalTest)
            {
                return Ok(());
            }
            let want = self.request(e)?;
            let Some(pos) = pending.iter().position(|r| r.request == want) else {
                return Ok(());
            };
            let record = pending.remove(pos);
            let shared = self.take_shared(&record.rollout_id);
            let counts = (self.search_rollouts, self.replayed_rollouts);
            self.apply_sequential(hillclimb_contracts::Fact::Trial(record))?;
            if shared {
                (self.search_rollouts, self.replayed_rollouts) = counts;
            }
            if self.flash.lane_ctx && self.generation.is_none() {
                return Ok(());
            }
        }
    }

    /// True (and forgotten) when the swapped-in lane holds `rollout_id` as a shared copy.
    fn take_shared(&mut self, rollout_id: &str) -> bool {
        if !self.flash.lane_ctx {
            return false;
        }
        let shared = &mut self.flash.swapped_shared;
        shared.iter().position(|id| id == rollout_id).map(|i| shared.remove(i)).is_some()
    }

    /// A trial nobody waits for any more (its candidate ended): keep its usage.
    pub(crate) fn record_orphan(&mut self, record: &TrialRecord) {
        let mut replayed = false;
        if record.request.split == Split::TrainReflect {
            replayed = self
                .known_train_scores
                .entry(record.request.policy_id.clone())
                .or_default()
                .insert(record.request.task_id.clone(), record.score)
                .is_some();
            self.measured_train_scores
                .entry(record.request.policy_id.clone())
                .or_default()
                .insert(record.request.task_id.clone(), record.score);
        }
        if self.phase1_rules() && replayed {
            self.replayed_rollouts += 1;
        } else if record.request.split != Split::FinalTest {
            self.search_rollouts += 1;
        }
    }

    /// Swaps lane `id` into the controller, runs `step`, applies the staleness fence before
    /// validation spend, and swaps it back (or drops it when its generation ended).
    pub(crate) fn with_lane(
        &mut self,
        id: u64,
        step: impl FnOnce(&mut Self, &mut Vec<TrialRecord>) -> Result<(), String>,
    ) -> Result<(), String> {
        let index = self
            .flash
            .lanes
            .iter()
            .position(|lane| lane.id == id)
            .ok_or_else(|| format!("GEPA flash lane {id} is not open"))?;
        let mut lane = self.flash.lanes.remove(index);
        let saved = std::mem::replace(&mut self.phase, lane.phase.clone());
        self.generation = Some(lane.generation.clone());
        self.flash.lane_ctx = true;
        let before = self.history.len();
        let kind = phase_kind(&lane.phase);
        self.flash.swapped_shared = std::mem::take(&mut lane.shared);
        let result = step(self, &mut lane.pending).and_then(|()| self.stale_fence(&lane, before));
        self.flash.lane_ctx = false;
        let phase = std::mem::replace(&mut self.phase, saved);
        let generation = self.generation.take();
        lane.shared = std::mem::take(&mut self.flash.swapped_shared);
        result?;
        if self.history.len() > before {
            for record in std::mem::take(&mut lane.pending) {
                if !lane.shared.contains(&record.rollout_id) {
                    self.record_orphan(&record);
                }
            }
            return Ok(());
        }
        lane.generation = generation.ok_or("GEPA flash lane lost its generation")?;
        if phase_kind(&phase) != kind {
            lane.ticket = self.flash.next_ticket;
            self.flash.next_ticket += 1;
        }
        lane.phase = phase;
        self.flash.lanes.insert(index, lane);
        Ok(())
    }

    fn stale_fence(&mut self, lane: &Lane, before: usize) -> Result<(), String> {
        let entering_validation = matches!(&self.phase,
            Phase::Evaluate(e) if e.panel == Panel::ChildValidation && e.records.is_empty());
        if self.history.len() > before || !entering_validation || !self.stale(lane.version) {
            return Ok(());
        }
        let lag = self.archive_version().saturating_sub(lane.version);
        self.finish_generation(
            Decision::StaleDiscarded,
            None,
            Some(format!("parent archive version {} lags by {lag}", lane.version)),
        )
    }

    /// After every flash apply: hand the first generation to a lane, top lanes up to K,
    /// and freeze once the search has stopped and every lane has drained.
    pub(crate) fn flash_after(&mut self) -> Result<(), String> {
        if !self.flash.active {
            if self.generation.is_none() {
                return Ok(());
            }
            self.flash.active = true;
            self.adopt_generation();
        }
        // Staleness sweep: a lane whose validation has not recorded a row yet is re-fenced
        // after every apply, so an acceptance elsewhere stops its validation spend (its
        // in-flight rows become cancellable).
        let fenced: Vec<u64> = self
            .flash
            .lanes
            .iter()
            .filter(|lane| {
                matches!(&lane.phase, Phase::Evaluate(e)
                    if e.panel == Panel::ChildValidation && e.records.is_empty())
                    && lane.pending.is_empty()
                    && self.stale(lane.version)
            })
            .map(|lane| lane.id)
            .collect();
        for id in fenced {
            self.with_lane(id, |_, _| Ok(()))?;
        }
        // W-MAPO pipeline: one lookahead lane beyond K evaluates its parent minibatch while
        // proposers run; its proposer waits until fewer than K lanes are proposing or later
        // (`plan_flash`), so a freed role slot starts the next proposer at once.
        let limit = self.in_flight_bound() + super::LOOKAHEAD_LANES;
        while self.flash.lanes.len() < limit && self.flash.stopping.is_none() {
            let open = self.flash.lanes.len();
            let iterations_left =
                self.history.len() + open < self.config.iterations as usize;
            let proposals_left = self.options.max_proposals.is_none_or(|max| {
                (self.proposals_completed as usize) + open < max as usize
            });
            if open > 0 && (!iterations_left || !proposals_left) {
                break;
            }
            let held = self.reserve_for_open_lanes(open);
            self.search_rollouts += held;
            let started = self.start_generation();
            self.search_rollouts -= held;
            started?;
            if self.generation.is_some() {
                self.adopt_generation();
            } else if matches!(self.phase, Phase::Propose) {
                break;
            } else if open > 0 {
                self.flash.stopping = self.stop_reason.take().or(Some(crate::SearchStop::SaturatedFrontier));
                self.phase = Phase::Propose;
            } else {
                self.flash.active = false;
                return Ok(());
            }
        }
        if self.flash.lanes.is_empty() {
            let reason = self.flash.stopping.take().unwrap_or(crate::SearchStop::SaturatedFrontier);
            self.stop_search(reason)?;
            self.flash.active = false;
        }
        Ok(())
    }

    /// Moves the controller's fresh generation into a new lane.
    fn adopt_generation(&mut self) {
        let Some(generation) = self.generation.take() else { return };
        let phase = std::mem::replace(&mut self.phase, Phase::Propose);
        let lane = Lane {
            id: self.flash.next_lane,
            version: self.archive_version(),
            ticket: self.flash.next_ticket,
            phase,
            generation,
            pending: Vec::new(),
            shared: Vec::new(),
        };
        self.flash.next_lane += 1;
        self.flash.next_ticket += 1;
        self.flash.lanes.push(lane);
    }

    /// Rollouts the open lanes may still spend, held back while choosing a new candidate so
    /// `max_search_rollouts` is not oversubscribed.
    fn reserve_for_open_lanes(&self, open: usize) -> usize {
        if self.options.max_search_rollouts.is_none() || open == 0 {
            return 0;
        }
        let minibatch = self.config.minibatch.min(self.config.train.len());
        let reserve = admission::generation_reserve(
            minibatch,
            self.config.train.len(),
            self.config.validation.len(),
            self.options.confirm_full_train,
        );
        reserve.saturating_mul(open)
    }
}
