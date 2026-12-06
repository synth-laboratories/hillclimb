//! GEPA minibatch sampling, panel execution, early-stopping, and generation transitions.

use std::collections::{BTreeMap, BTreeSet};

use hillclimb_contracts::{Split, TrialOrigin, TrialRecord, TrialRequest};
use hillclimb_opt_shared::{
    curation::reflection_indices,
    fix_break::{can_improve, fix_break, RowDelta},
};
use serde::{Deserialize, Serialize};

use crate::{
    admission, child_id, evaluate, frontier::canonical_pair, python_random::PythonRandom, scores,
    component_selector::{EpochShuffledSampler, MinibatchSamplerMode},
    stagnation::plan_stagnation_escape, Decision, Evaluation, Generation, GepaController, Panel,
    Phase, SearchStop,
};

impl GepaController {
    pub(crate) fn plan_trial_batch(&self, limit: usize) -> Result<Vec<TrialRequest>, String> {
        let Phase::Evaluate(e) = &self.phase else {
            return Ok(Vec::new());
        };
        let first = self.request(e)?;
        // Non-strict child minibatch: admit the whole remaining panel (up to `limit`) at once.
        // Shrinking the batch to the rows that cannot yet prove a loss ran a high-scoring
        // parent's child one row at a time. The loss verdict is monotone (`can_improve` only
        // falls as rows arrive), so the rejection is taken at panel completion with the same
        // decision, and no admitted row is ever stranded by a mid-panel generation end.
        let mut take = limit;
        // With `early_reject` the whole confirmation panel is admitted: a mid-panel
        // `ConfirmationRejected` voids the child's unstarted rows instead of stranding them.
        if !self.strict()
            && self.options.minibatch_early_stop
            && e.panel == Panel::ChildConfirmation
            && !self.early_reject_enabled()
        {
            let gen = self.generation()?;
            take = admission::confirmation_safe_batch(
                gen.child_minibatch_sum,
                e.records.iter().map(|r| r.score).sum(),
                e.tasks.len().saturating_sub(e.records.len()),
                gen.parent_scores.iter().chain(&gen.confirmation_scores).sum(),
                limit,
            );
            if take < 2 {
                return Ok(Vec::new());
            }
        }
        Ok(e.tasks
            .iter()
            .skip(e.records.len())
            .take(take)
            .map(|task| TrialRequest {
                task_id: task.clone(),
                ..first.clone()
            })
            .collect())
    }

    pub(crate) fn request(&self, evaluation: &Evaluation) -> Result<TrialRequest, String> {
        let task_id = evaluation
            .tasks
            .get(evaluation.records.len())
            .ok_or_else(|| "GEPA has no next evaluation task".to_owned())?
            .clone();
        Ok(TrialRequest {
            policy_id: evaluation.policy.clone(),
            split: evaluation.panel.split(),
            task_id,
            seed: self.config.seed,
            origin: TrialOrigin::Fresh,
        })
    }

    pub(crate) fn apply_record(&mut self, record: TrialRecord) -> Result<(), String> {
        if !(0.0..=1.0).contains(&record.score) {
            return Err(format!(
                "GEPA rollout {} has a score outside [0, 1]",
                record.rollout_id
            ));
        }
        let strict = self.strict();
        let skip_replays = self.phase1_rules();
        let Phase::Evaluate(evaluation) = &mut self.phase else {
            return Err("GEPA received a trial outside an evaluation".to_owned());
        };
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
        evaluation.records.push(record);
        if skip_replays && replayed {
            self.replayed_rollouts += 1;
        } else if evaluation.panel.split() != Split::FinalTest {
            self.search_rollouts += 1;
        }
        if evaluation.records.len() == evaluation.tasks.len() {
            return self.complete_panel();
        }
        let child_minibatch = evaluation.panel == Panel::ChildMinibatch;
        if !strict && evaluation.panel == Panel::ChildConfirmation {
            let child_conf = scores(&evaluation.records);
            let remaining = evaluation.tasks.len().saturating_sub(child_conf.len());
            let generation = self.generation()?;
            let parent_total = generation
                .parent_scores
                .iter()
                .chain(&generation.confirmation_scores)
                .sum::<f64>();
            if admission::confirmation_rejected(
                generation.child_minibatch_sum,
                child_conf.iter().sum(),
                remaining,
                parent_total,
            ) {
                self.end_generation(Decision::ConfirmationRejected)?;
            }
        }
        if child_minibatch {
            self.early_reject_row()?;
        }
        Ok(())
    }

    fn complete_panel(&mut self) -> Result<(), String> {
        let Phase::Evaluate(evaluation) = &self.phase else {
            return Err("GEPA cannot finish an inactive panel".to_owned());
        };
        let child_scores = scores(&evaluation.records);
        match evaluation.panel {
            Panel::SeedValidation | Panel::ChildValidation => self.update_frontier(),
            Panel::ParentMinibatch => {
                // A fork can extend an already measured parent minibatch.
                if !self.generation()?.parent_scores.is_empty() {
                    let additional = evaluation.records.clone();
                    let generation = self.generation_mut()?;
                    generation.parent_scores.extend(child_scores);
                    generation.evidence.extend(additional);
                    if generation.parent_scores.len() != generation.minibatch.len() {
                        return Err("extended parent panel has incomplete paired scores".into());
                    }
                    self.phase = Phase::Propose;
                    return Ok(());
                }
                if self.generation()?.merge_partner.is_none()
                    && child_scores.iter().all(|&score| score == 1.0)
                {
                    return self.end_generation(Decision::PerfectParent);
                }
                let evidence = if self.strict() {
                    evaluation.records.clone()
                } else {
                    reflection_indices(&child_scores, self.options.max_reflection_records)
                        .into_iter()
                        .map(|index| evaluation.records[index].clone())
                        .collect()
                };
                let levers = self.options.levers();
                let parent_id = self.generation()?.parent.clone();
                if let Some(partner) = self.generation()?.merge_partner.clone() {
                    if let Some(ancestor) = self.merge_ancestor(&parent_id, &partner) {
                        self.merge_triplets
                            .insert(crate::merge_ancestry::triplet_key(&parent_id, &partner, ancestor));
                    }
                    self.merges_attempted
                        .insert(canonical_pair(&parent_id, &partner));
                    self.merge_invocations = self.merge_invocations.saturating_add(1);
                }
                let selected_levers = if self.options.component_selector == crate::ComponentSelector::RoundRobin {
                let failing: std::collections::BTreeSet<String> = evaluation
                    .records
                    .iter()
                    .filter(|record| record.score < 1.0)
                    .map(|record| record.request.task_id.clone())
                    .collect();
                vec![self.choose_lever(&parent_id, &levers, &failing)?]
                } else {
                    let cursor = self.lever_cursors.entry(parent_id).or_insert(0);
                    self.options.component_selector.select_levers(&levers, cursor)?
                };
                let chosen_lever = selected_levers
                    .first()
                    .cloned()
                    .ok_or_else(|| "GEPA component selector returned no levers".to_owned())?;
                let generation = self.generation_mut()?;
                generation.lever = chosen_lever;
                generation.selected_levers = selected_levers;
                generation.parent_scores = child_scores;
                generation.evidence = evidence;
                self.phase = Phase::Propose;
                self.try_compose_merge()?;
                Ok(())
            }
            Panel::ChildMinibatch => self.advance_minibatch(&child_scores),
            Panel::ParentConfirmation => {
                let tasks = evaluation.tasks.clone();
                let generation = self.generation_mut()?;
                generation.confirmation_scores = child_scores;
                let child = child_id(generation)?.to_owned();
                self.phase = evaluate(Panel::ChildConfirmation, child, tasks);
                Ok(())
            }
            Panel::ChildConfirmation => {
                let generation = self.generation()?;
                let parent_total = generation
                    .parent_scores
                    .iter()
                    .chain(&generation.confirmation_scores)
                    .sum::<f64>();
                if child_scores.iter().sum::<f64>() + generation.child_minibatch_sum > parent_total
                {
                    self.start_validation(evaluation.policy.clone())
                } else {
                    self.end_generation(Decision::ConfirmationRejected)
                }
            }
            Panel::FinalTest => {
                self.final_scores = child_scores;
                if let Some(seed) = self.final_report_companion() {
                    self.phase = evaluate(
                        Panel::SeedFinalTest,
                        seed.to_owned(),
                        self.config.final_test.clone(),
                    );
                } else {
                    if self.options.paired_final {
                        self.seed_final_scores.clone_from(&self.final_scores);
                    }
                    self.phase = Phase::Complete;
                }
                Ok(())
            }
            Panel::SeedFinalTest => {
                self.seed_final_scores = child_scores;
                self.phase = Phase::Complete;
                Ok(())
            }
        }
    }

    fn advance_minibatch(&mut self, child_scores: &[f64]) -> Result<(), String> {
        let generation = self.generation_mut()?;
        generation.deltas = deltas(&generation.parent_scores, child_scores)?;
        generation.child_minibatch_sum = child_scores.iter().sum();
        if !minibatch_viable(
            generation.merge_partner.is_some(),
            &generation.parent_scores,
            &generation.partner_scores,
            child_scores,
        ) {
            return self.end_generation(Decision::MinibatchRejected);
        }
        let generation = self.generation()?;
        let child = child_id(generation)?.to_owned();
        if self.strict()
            || !self.options.confirm_full_train
            || generation.minibatch.len() >= self.config.train.len()
        {
            return self.start_validation(child);
        }
        let sampled: BTreeSet<_> = generation.minibatch.iter().collect();
        let confirmation: Vec<_> = self
            .config
            .train
            .iter()
            .filter(|task| !sampled.contains(task))
            .cloned()
            .collect();
        if !self.can_schedule(confirmation.len().saturating_mul(2)) {
            return self.end_generation(Decision::BudgetDeferred);
        }
        self.phase = evaluate(
            Panel::ParentConfirmation,
            generation.parent.clone(),
            confirmation,
        );
        Ok(())
    }

    fn start_validation(&mut self, child: String) -> Result<(), String> {
        if !self.can_schedule(self.config.validation.len()) {
            return self.end_generation(Decision::BudgetDeferred);
        }
        self.phase = evaluate(
            Panel::ChildValidation,
            child,
            self.config.validation.clone(),
        );
        Ok(())
    }

    pub(crate) fn start_generation(&mut self) -> Result<(), String> {
        let minibatch_size = if self.strict() {
            self.config.minibatch
        } else {
            self.config.minibatch.min(self.config.train.len())
        };
        let proposals_exhausted = self
            .options
            .max_proposals
            .is_some_and(|limit| self.proposals_completed >= limit);
        let mut required = minibatch_size.saturating_mul(2);
        if self.phase1_rules() {
            required = admission::generation_reserve(
                minibatch_size,
                self.config.train.len(),
                self.config.validation.len(),
                self.options.confirm_full_train,
            );
        } else if self.options.fresh_training_reviews {
            if self.options.confirm_full_train {
                required = self.config.train.len().saturating_mul(2);
            }
            required = required.saturating_add(self.config.validation.len());
        } else if !self.strict() {
            // Non-strict: admit a generation only if the budget also covers the child's full
            // validation panel, so an accepted minibatch is never deferred unvalidated.
            // Strict stays lockstep with gepa-ai (reserve = both minibatches only).
            required = required.saturating_add(self.config.validation.len());
        }
        if self.history.len() >= self.config.iterations as usize {
            return self.stop_search(SearchStop::StepLimit);
        }
        if proposals_exhausted {
            return self.stop_search(SearchStop::ProposalLimit);
        }
        if !self.can_schedule(required) {
            return self.stop_search(SearchStop::RolloutLimit);
        }
        let mut sampler = self.sampler.clone();
        let stagnation = if !self.strict() {
            self.options.stagnation_escape_after.and_then(|threshold| {
                plan_stagnation_escape(
                    &self.history,
                    self.frontier.points(),
                    &self.config.seed_policy,
                    threshold,
                )
            })
        } else {
            None
        };
        let (parent_index, saturated_cycle, stagnation_signal, selection_commit) = if let Some(escape) = stagnation {
            (escape.parent_index, true, Some(escape.to_role_signal()), Default::default())
        } else {
            let Some(selection) = self.select_effective_parent_weights(&mut sampler)? else {
                return Ok(());
            };
            let effective_weights = selection.weights;
            let saturated_cycle = selection.saturated_cycle;
            let ticket = sampler
                .below(effective_weights.iter().map(|(_, weight)| weight).sum())?;
            let mut end = 0;
            let picked = effective_weights
                .into_iter()
                .find_map(|(index, weight)| {
                    end += weight;
                    (ticket < end).then_some(index)
                })
                .ok_or_else(|| {
                    "GEPA parent weights do not cover a validation instance".to_owned()
                })?;
            (picked, saturated_cycle, None, selection.commit)
        };
        let parent_index = if self.options.fresh_training_reviews {
            let front = self.on_front();
            let mut candidates: Vec<_> =
                (0..self.frontier.points().len()).filter(|&index| front[index]).collect();
            candidates.sort_by(|&a, &b| {
                let points = self.frontier.points();
                points[b]
                    .score_sum()
                    .total_cmp(&points[a].score_sum())
                    .then_with(|| a.cmp(&b))
            });
            match std::iter::once(parent_index).chain(candidates).find(|&index| {
                self.fresh_rows(&self.frontier.points()[index].policy, minibatch_size).len() >= minibatch_size
            }) {
                Some(index) => index,
                None => {
                    self.sampler = sampler;
                    self.commit_selection(selection_commit);
                    return self.stop_search(SearchStop::AllParentsTrainingExhausted);
                }
            }
        } else {
            parent_index
        };
        let parent = self.frontier.points()[parent_index].policy.clone();
        let (merge_partner, merge_ancestor) = match self.merge_partner(parent_index, saturated_cycle)?
        {
            Some((partner, ancestor)) => (Some(partner), ancestor),
            None => (None, None),
        };
        let default_lever = self.options.levers().into_iter().next().unwrap_or_default();
        let minibatch = if self.options.fresh_training_reviews {
            let available = self.fresh_rows(&parent, minibatch_size);
            sampler.minibatch(&available, self.history.len(), minibatch_size)?
        } else if self.strict() {
            sampler.minibatch(&self.config.train, self.history.len(), minibatch_size)?
        } else if self.options.minibatch_sampler == MinibatchSamplerMode::EpochShuffled {
            let epoch_sampler = self
                .epoch_sampler
                .get_or_insert_with(|| EpochShuffledSampler::new(self.config.seed));
            epoch_sampler.next_batch(&self.config.train, minibatch_size)?
        } else {
            let known_reset = stagnation_signal.is_some() || selection_commit.reset_known.contains(&parent);
            match self.adaptive_minibatch(&parent, minibatch_size, known_reset, &mut sampler)? {
                Some(rows) => rows,
                // Every free row is held by an open lane on this parent: wait for one to
                // settle (no generation, no state change; the opener stops this round).
                None => return Ok(()),
            }
        };
        self.sampler = sampler;
        self.commit_selection(selection_commit);
        if stagnation_signal.is_some() {
            self.stagnation_escapes = self.stagnation_escapes.saturating_add(1);
            self.known_train_scores.clear();
            let cursor = self.lever_cursors.entry(parent.clone()).or_insert(0);
            *cursor = cursor.wrapping_add(1);
        }
        // `crossover = "code_first"`: a merge scores on the parents' failing rows.
        let sampled = minibatch.clone();
        let minibatch = match &merge_partner {
            Some(partner) if !self.options.fresh_training_reviews => self
                .crossover_eval_rows(&parent, partner)?
                .unwrap_or(minibatch),
            _ => minibatch,
        };
        // GEPA-ALIGN ruling 1: gepa-ai scores a merge only on rows both parents are measured
        // on (`MergeProposer.select_eval_subsample_for_merged_program`, `common_ids`) and
        // accepts `new_sum >= max(parent_sums)` (core/engine.py). Keep the rows the partner has
        // a score for; with none, no merge is proposed and the step is a reflective mutation
        // on the sampled rows (engine.py falls through to the reflective proposer).
        let (merge_partner, minibatch, partner_scores) =
            self.merge_rows_with_partner(merge_partner, minibatch, sampled);
        self.generation = Some(Generation {
            parent: parent.clone(),
            lever: default_lever.clone(),
            selected_levers: vec![default_lever],
            merge_partner,
            merge_ancestor,
            stagnation_escape: stagnation_signal,
            child: None,
            minibatch: minibatch.clone(),
            parent_scores: Vec::new(),
            partner_scores,
            child_minibatch_sum: 0.0,
            confirmation_scores: Vec::new(),
            evidence: Vec::new(),
            deltas: Vec::new(),
        });
        self.phase = evaluate(Panel::ParentMinibatch, parent, minibatch);
        Ok(())
    }

    /// Train rows `parent` has not reviewed. Flash lanes open on the same parent also hold
    /// their minibatch rows out (FX-INFRA-WIRE: concurrent lanes never draw overlapping
    /// fresh rows), unless that leaves fewer than `size`, when only decided history counts.
    /// Lanes are controller state in open order, so the draw is identical on replay.
    fn fresh_rows(&self, parent: &str, size: usize) -> Vec<String> {
        let used: BTreeSet<_> = self
            .history
            .iter()
            .filter(|g| g.parent == parent)
            .flat_map(|g| &g.minibatch)
            .collect();
        let fresh: Vec<String> =
            self.config.train.iter().filter(|row| !used.contains(row)).cloned().collect();
        let open = self.held_rows(parent);
        let free: Vec<String> = fresh.iter().filter(|row| !open.contains(row)).cloned().collect();
        if free.len() >= size { free } else { fresh }
    }

    pub(crate) fn policy_mastered_all_train(&self, policy: &str) -> bool {
        let Some(known) = self.known_train_scores.get(policy) else {
            return false;
        };
        known.len() >= self.config.train.len()
            && self
                .config
                .train
                .iter()
                .all(|task| known.get(task).is_some_and(|&score| score >= 1.0))
    }

    /// Minibatch rows of the flash lanes open on `parent`: in flight, not yet decided.
    fn held_rows(&self, parent: &str) -> BTreeSet<&String> {
        self.flash
            .lanes
            .iter()
            .filter(|lane| lane.generation.parent == parent)
            .flat_map(|lane| &lane.generation.minibatch)
            .collect()
    }

    /// Whether a replay draw on `parent` is as good now as after its open lanes settle:
    /// every train row is already decided (settling reveals no unseen row), and no open lane
    /// without a child yet holds a row no child of `parent` screened (a lane that ends
    /// without a child would free such a row for a sibling-disjoint draw).
    ///
    /// GEPA-OVERLAP: without this, a parent whose train rows are all known hosts one lane
    /// at a time (6 train rows, minibatch 3: two disjoint lanes, then strictly serial), so
    /// no trial ever runs during a proposer turn. Held rows are still never drawn.
    fn replay_is_final(
        &self,
        parent: &str,
        known: &BTreeMap<String, f64>,
        screened: &BTreeSet<&String>,
    ) -> bool {
        let all_known = self.config.train.iter().all(|row| known.contains_key(row));
        let redeemable = self
            .flash
            .lanes
            .iter()
            .filter(|lane| lane.generation.parent == parent && lane.generation.child.is_none())
            .flat_map(|lane| &lane.generation.minibatch)
            .any(|row| !screened.contains(row));
        all_known && !redeemable
    }

    /// Adaptive draw: unseen rows first, then imperfect, then mastered (each shuffled).
    ///
    /// OPT-3 (bug 5): rows held by a flash lane open on the same parent are never drawn, so
    /// concurrent lanes screen disjoint rows and the parent is never re-admitted on a row
    /// already in flight. When fewer than `size` unheld rows remain, or another lane on the
    /// parent is open, fewer than `size` unseen rows remain and settling could improve the
    /// replay ([`Self::replay_is_final`]), the draw returns `None`: the caller opens no lane
    /// and waits for one to settle.
    ///
    /// GEPA-DEEP-2: a replayed (decided) row prefers rows that screened no child of this
    /// parent (their generation ended without a candidate, e.g. a malformed proposal or a
    /// perfect parent), so sibling children stay on disjoint rows while any remain. The
    /// shuffles consume the sampler exactly as before; only the pick order changes.
    ///
    /// Pure: `known_reset` views the parent's known scores as cleared by a pending
    /// selection commit, and `sampler` is the caller's draft.
    fn adaptive_minibatch(
        &self,
        parent: &str,
        size: usize,
        known_reset: bool,
        sampler: &mut Sampler,
    ) -> Result<Option<Vec<String>>, String> {
        let held = self.held_rows(parent);
        let eligible: Vec<String> =
            self.config.train.iter().filter(|row| !held.contains(row)).cloned().collect();
        if eligible.len() < size {
            return Ok(None);
        }
        let known = if known_reset { None } else { self.known_train_scores.get(parent) };
        let Some(known) = known else {
            return sampler.minibatch(&eligible, self.history.len(), size).map(Some);
        };
        let mut unseen = Vec::new();
        let mut imperfect = Vec::new();
        let mut mastered = Vec::new();
        for task in &eligible {
            match known.get(task) {
                None => unseen.push(task.clone()),
                Some(&score) if score < 1.0 => imperfect.push(task.clone()),
                Some(_) => mastered.push(task.clone()),
            }
        }
        let screened: BTreeSet<&String> = self
            .history
            .iter()
            .filter(|g| g.parent == parent && g.child.is_some())
            .flat_map(|g| &g.minibatch)
            .collect();
        // While another lane on this parent is open, a lane replays a decided row only when
        // waiting cannot give it a better draw (GEPA-OVERLAP); otherwise it waits, as in
        // batch (where the next generation sees the earlier one's outcome first).
        if !held.is_empty()
            && unseen.len() < size
            && !self.replay_is_final(parent, known, &screened)
        {
            return Ok(None);
        }
        for bucket in [&mut unseen, &mut imperfect, &mut mastered] {
            for index in 0..bucket.len() {
                let selected = index + sampler.below(bucket.len() - index)?;
                bucket.swap(index, selected);
            }
        }
        let decided = || imperfect.iter().chain(&mastered);
        let order = unseen
            .iter()
            .chain(decided().filter(|row| !screened.contains(row)))
            .chain(decided().filter(|row| screened.contains(row)));
        Ok(Some(order.take(size).cloned().collect()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Sampler {
    Adaptive(u64),
    Strict {
        random: PythonRandom,
        epoch: Vec<String>,
    },
}

impl Sampler {
    pub(crate) fn below(&mut self, bound: usize) -> Result<usize, String> {
        match self {
            Self::Adaptive(state) => random_below(state, bound),
            Self::Strict { random, .. } => random.below(bound),
        }
    }

    pub(crate) fn minibatch(
        &mut self,
        tasks: &[String],
        iteration: usize,
        size: usize,
    ) -> Result<Vec<String>, String> {
        match self {
            Self::Adaptive(state) => {
                let mut shuffled = tasks.to_vec();
                for index in 0..size {
                    let selected = index + random_below(state, shuffled.len() - index)?;
                    shuffled.swap(index, selected);
                }
                shuffled.truncate(size);
                Ok(shuffled)
            }
            Self::Strict { random, epoch } => {
                let batches = tasks.len().div_ceil(size);
                let batch = iteration % batches;
                if batch == 0 {
                    *epoch = tasks.to_vec();
                    for index in (1..epoch.len()).rev() {
                        let selected = random.below(index + 1)?;
                        epoch.swap(index, selected);
                    }
                    // Every initial frequency is one. The upstream Counter breaks ties
                    // by reversed insertion order before increasing a selected frequency.
                    let padding = size * batches - epoch.len();
                    let reversed: Vec<_> = epoch.iter().rev().cloned().collect();
                    epoch.extend(reversed.into_iter().take(padding));
                }
                let offset = batch * size;
                epoch
                    .get(offset..offset + size)
                    .map(<[String]>::to_vec)
                    .ok_or_else(|| {
                        "GEPA strict sampler checkpoint has an incomplete epoch".to_owned()
                    })
            }
        }
    }
}

/// Whether the child can still pass its minibatch gate given the scores seen so far.
/// A mutation must beat the parent (`>`). A merge must reach the better of both parents'
/// sums on the same rows (gepa-ai core/engine.py `new_sum >= max(parent_sums)`, GEPA-ALIGN
/// ruling 1); `partner_scores` is row-aligned with `parent_scores`.
pub(crate) fn minibatch_viable(
    is_merge: bool,
    parent_scores: &[f64],
    partner_scores: &[f64],
    child_scores: &[f64],
) -> bool {
    if !is_merge {
        return can_improve(parent_scores, child_scores);
    }
    if child_scores.len() > parent_scores.len() {
        return false;
    }
    let remaining = (parent_scores.len() - child_scores.len()) as f64;
    let parent_sum: f64 = parent_scores.iter().sum();
    let partner_sum: f64 = partner_scores.iter().sum();
    let child_sum: f64 = child_scores.iter().sum();
    child_sum + remaining + 1e-9 >= parent_sum.max(partner_sum)
}

fn deltas(parent: &[f64], child: &[f64]) -> Result<Vec<RowDelta>, String> {
    fix_break(parent, child)
        .ok_or_else(|| "GEPA minibatch contains misaligned or invalid scores".to_owned())
}

/// Uses persisted SplitMix64 state so a checkpoint consumes the same choices on resume.
fn random_below(state: &mut u64, bound: usize) -> Result<usize, String> {
    if bound == 0 {
        return Err("GEPA adaptive sampler requires a positive bound".to_owned());
    }
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mixed = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    Ok((((mixed ^ (mixed >> 31)) as u128 * bound as u128) >> 64) as usize)
}

impl GepaController {
    /// Restrict a merge's rows to those the partner has a measured train score on, returning
    /// the partner's row-aligned scores. No overlap drops the merge (sampled rows, no partner).
    pub(crate) fn merge_rows_with_partner(
        &self,
        merge_partner: Option<String>,
        rows: Vec<String>,
        sampled: Vec<String>,
    ) -> (Option<String>, Vec<String>, Vec<f64>) {
        let Some(partner) = merge_partner else {
            return (None, rows, Vec::new());
        };
        let measured = self.measured_train_scores.get(&partner);
        let (kept, scores): (Vec<String>, Vec<f64>) = rows
            .into_iter()
            .filter_map(|row| {
                let score = measured.and_then(|known| known.get(&row).copied())?;
                Some((row, score))
            })
            .unzip();
        if kept.is_empty() {
            return (None, sampled, Vec::new());
        }
        (Some(partner), kept, scores)
    }

    /// The partner's measured scores on `rows`, or `None` when any row is unmeasured.
    pub(crate) fn partner_row_scores(&self, partner: &str, rows: &[String]) -> Option<Vec<f64>> {
        let measured = self.measured_train_scores.get(partner)?;
        rows.iter().map(|row| measured.get(row).copied()).collect()
    }
}
