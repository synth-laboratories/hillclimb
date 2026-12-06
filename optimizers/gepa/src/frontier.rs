//! GEPA Pareto frontier updates, champion tie-breaking, and merge-partner selection.

use hillclimb_contracts::WireCost;
use hillclimb_opt_shared::pareto::{MultiObjectivePoint, ParetoObjectiveVector, ValidationPoint};

use crate::{admission, scores, Decision, GepaController, Panel, Phase, ValidationComparison};
use crate::merge::MergeProposer;

/// A parent-weight choice and the state changes it implies. Selection itself is pure: the
/// caller applies `commit` only once the generation's minibatch draw succeeds, so a flash
/// wait (no lane opens) leaves no trace (GEPA-DEEP-2).
pub(crate) struct ParentWeightSelection {
    pub(crate) weights: Vec<(usize, usize)>,
    pub(crate) saturated_cycle: bool,
    pub(crate) commit: SelectionCommit,
}

/// Deferred effects of a saturated-cycle selection.
#[derive(Default)]
pub(crate) struct SelectionCommit {
    /// Policies whose train-mastery epoch resets (`known_train_scores` cleared).
    pub(crate) reset_known: Vec<String>,
    /// The seed takes one controlled diversity branch.
    pub(crate) seed_branch: bool,
}

impl GepaController {
    pub(crate) fn update_frontier(&mut self) -> Result<(), String> {
        let Phase::Evaluate(evaluation) = &self.phase else {
            return Err("GEPA cannot archive a policy without completed validation".to_owned());
        };
        let point = ValidationPoint {
            policy: evaluation.policy.clone(),
            scores: scores(&evaluation.records),
            cost_micros: evaluation.records.iter().try_fold(0u64, |total, record| {
                match record.cost {
                    WireCost::Known(micros) => total.checked_add(micros),
                    WireCost::Absent => None,
                }
            }),
            tokens: evaluation
                .records
                .iter()
                .try_fold(0u64, |total, record| total.checked_add(record.tokens)),
        };
        let seed = evaluation.panel == Panel::SeedValidation;
        let seed_validation_score = seed.then(|| point.score_sum() / point.scores.len() as f64);
        // Inserting the child can evict the parent from the frontier.
        let mut comparison = self.generation.as_ref().and_then(|generation| {
            self.frontier
                .points()
                .iter()
                .find(|parent| parent.policy == generation.parent)
                .filter(|parent| !point.scores.is_empty() && parent.scores.len() == point.scores.len())
                .map(|parent| {
                    let examples = point.scores.len();
                    let parent_mean = parent.score_sum() / examples as f64;
                    let child_mean = point.score_sum() / examples as f64;
                    ValidationComparison {
                        examples,
                        parent_mean,
                        child_mean,
                        delta: child_mean - parent_mean,
                        child_frontier_coverage: None,
                    }
                })
        });
        let child = point.policy.clone();
        // Version 1: the best validation mean always stays in the archive (upstream keeps
        // every candidate and returns the argmax of the mean).
        let best_mean = if self.phase1_rules() {
            admission::best_mean_policies(self.frontier.points(), &point)
        } else {
            Default::default()
        };
        // Phase 4 objectives: cost ceiling and objective admission (non-strict only).
        let records = evaluation.records.clone();
        let retain_front = match self.objective_admission(&child, &records, seed, &best_mean)? {
            Ok(retain) => retain,
            Err(reason) => {
                self.end_generation_with_validation(Decision::FrontierRejected, comparison)?;
                self.history
                    .last_mut()
                    .ok_or("missing objective rejection decision")?
                    .rejection_reason = Some(reason);
                return Ok(());
            }
        };
        // GEPA-ALIGN ruling 2 (gepa-ai `GEPAState.update_state_with_new_program` keeps every
        // program): the archive keeps every validated candidate. Points leading no row stay as
        // merge ancestors but get no parent weight (`parent_weights_retaining`). `accepted`
        // still reports whether the child joined the per-instance front.
        // Pre-phase-1 checkpoints (semantics 0, non-strict) keep their eviction rule so a resumed
        // run replays identically.
        let keep_all = self.strict() || self.phase1_rules();
        let seed_id = &self.config.seed_policy;
        let multi_accepted = if !self.strict() && self.options.multi_objective_front {
            let mean_reward = point.score_sum() / (point.scores.len().max(1) as f64);
            let objectives = ParetoObjectiveVector::from_validation_metrics(
                mean_reward,
                point.cost_micros,
                point.tokens,
                self.options.objective_reward_floor,
                self.options.objective_cost_ceiling_micros,
            )?;
            self.multi_objective.insert_retaining(
                MultiObjectivePoint {
                    policy: child.clone(),
                    objectives,
                },
                |policy| self.locked.contains(policy) || policy == seed_id,
            )?
        } else {
            false
        };
        let accepted = self.frontier.insert_retaining(point, |policy| {
            keep_all
                || self.locked.contains(policy)
                || policy == seed_id
                || best_mean.contains(policy)
                || retain_front.contains(policy)
                || self.multi_objective.points().iter().any(|point| &point.policy == policy)
        })?
            || best_mean.contains(&child)
            || retain_front.contains(&child) || multi_accepted;
        if let Some(validation) = comparison.as_mut().filter(|_| accepted) {
            validation.child_frontier_coverage = self.frontier.points().iter()
                .position(|point| point.policy == child)
                .map(|index| self.frontier.coverage()[index]);
        }
        if seed {
            debug_assert!(accepted);
            self.ancestry.record_seed(&child);
            self.seed_validation_score = seed_validation_score;
            self.start_generation()
        } else {
            if self.strict() {
                // gepa-ai `update_state_with_new_program`: a new program inherits its parent's
                // round-robin component cursor as it stands now (already advanced this step).
                let parent = self.generation()?.parent.clone();
                let inherited = self.lever_cursors.get(&parent).copied().unwrap_or(0);
                self.lever_cursors.insert(child.clone(), inherited);
            }
            if accepted {
                if let Some(generation) = &self.generation {
                    let mutated = if generation.selected_levers.is_empty() {
                        vec![generation.lever.clone()]
                    } else {
                        generation.selected_levers.clone()
                    };
                    self.ancestry.record_child(
                        &child,
                        &generation.parent,
                        generation.merge_partner.as_deref(),
                        &mutated,
                    );
                    let parent_cursor = self
                        .lever_cursors
                        .get(&generation.parent)
                        .copied()
                        .unwrap_or(0);
                    let partner_cursor = generation
                        .merge_partner
                        .as_deref()
                        .and_then(|partner| self.lever_cursors.get(partner).copied())
                        .unwrap_or(0);
                    if !self.strict() {
                        self.lever_cursors.insert(child.clone(), parent_cursor.max(partner_cursor));
                    }
                }
            }
            let decision = if accepted {
                Decision::FrontierAccepted
            } else {
                Decision::FrontierRejected
            };
            self.end_generation_with_validation(decision, comparison)
        }
    }

    /// Pure parent-weight selection; `sampler` is the caller's draft copy (a Phase 4 selector
    /// may consume a draw), committed by the caller with the rest of the generation.
    pub(crate) fn select_effective_parent_weights(
        &self,
        sampler: &mut crate::minibatch::Sampler,
    ) -> Result<Option<ParentWeightSelection>, String> {
        let mut commit = SelectionCommit::default();
        let weights = if self.strict() {
            self.frontier.strict_parent_weights()
        } else if let Some(weights) = self.phase4_parent_weights(sampler)? {
            weights
        } else if !self.options.usage_tiebreak {
            self.frontier
                .parent_weights_retaining(|policy| self.locked.contains(policy))
        } else {
            // Archive-only points (coverage 0) carry no parent weight (GEPA-ALIGN ruling 2).
            self.frontier
                .coverage()
                .into_iter()
                .enumerate()
                .filter(|&(_, weight)| weight > 0)
                .collect()
        };

        let mut saturated_cycle = false;
        let effective_weights: Vec<(usize, usize)> = if self.strict()
            || self.options.fresh_training_reviews
        {
            weights
        } else {
            let perfect_streak = self.consecutive_perfect_parents();
            let active: Vec<(usize, usize)> = weights
                .iter()
                .copied()
                .filter(|&(index, _)| {
                    let pol = &self.frontier.points()[index].policy;
                    !self.policy_mastered_all_train(pol)
                        || self.best_complementary_partner(index).is_some()
                })
                .collect();
            if !active.is_empty() && perfect_streak < 3 {
                active
            } else {
                saturated_cycle = true;
                // Every dominant parent passed a full epoch of training rows (or we hit a
                // consecutive PerfectParent streak). Reset train-mastery epochs on saturated
                // leaders, prioritize any unmerged specialist pair via SystemAwareMerger, then
                // allow up to 2 controlled diversity branches from `seed` when validation is not
                // yet perfect. Otherwise keep sampling the saturated leaders on fresh minibatches
                // until a budget limit stops the search (upstream gepa-ai behaviour).
                commit.reset_known = weights
                    .iter()
                    .map(|&(idx, _)| self.frontier.points()[idx].policy.clone())
                    .collect();
                let val_perfect = self.frontier.champion().is_some_and(|pt| {
                    pt.score_sum() + 1e-9 >= (self.config.validation.len() as f64)
                });
                let merge_ready: Vec<(usize, usize)> = if !val_perfect && self.options.auto_merge {
                    weights
                        .iter()
                        .copied()
                        .filter(|&(idx, _)| self.best_unmerged_specialist_partner(idx).is_some())
                        .collect()
                } else {
                    Vec::new()
                };
                if !merge_ready.is_empty() {
                    merge_ready
                } else if !val_perfect && self.seed_diversity_branches < 2 {
                    match self
                        .frontier
                        .points()
                        .iter()
                        .position(|pt| pt.policy == self.config.seed_policy)
                    {
                        Some(seed_idx) if weights.iter().all(|&(idx, _)| idx != seed_idx) => {
                            commit.reset_known.push(self.config.seed_policy.clone());
                            commit.seed_branch = true;
                            vec![(seed_idx, 1)]
                        }
                        _ => weights,
                    }
                } else {
                    // A saturated frontier does not end the search while budget remains:
                    // upstream gepa-ai skips perfect minibatches and keeps sampling new
                    // ones until its budget is spent. The
                    // step, proposal, and rollout limits in `start_generation` remain the
                    // only stops, so each further PerfectParent still pays for its parent
                    // minibatch and cannot spin. `SearchStop::SaturatedFrontier` stays as
                    // a wire variant for receipts written before this change.
                    weights
                }
            }
        };
        Ok(Some(ParentWeightSelection {
            weights: effective_weights,
            saturated_cycle,
            commit,
        }))
    }

    /// Applies a selection's deferred effects (after the minibatch draw succeeded).
    pub(crate) fn commit_selection(&mut self, commit: SelectionCommit) {
        for policy in &commit.reset_known {
            self.known_train_scores.remove(policy);
        }
        if commit.seed_branch {
            self.seed_diversity_branches = self.seed_diversity_branches.saturating_add(1);
        }
    }

    pub(crate) fn select_champion(&self) -> Result<String, String> {
        if self.strict() {
            return self
                .frontier
                .champion()
                .map(|pt| pt.policy.clone())
                .ok_or_else(|| "GEPA cannot freeze an empty validation frontier".to_owned());
        }
        if self.options.multi_objective_front {
            if let Some(best) = self.multi_objective.best_by_primary() {
                return Ok(best.policy.clone());
            }
        }
        // Upstream gepa-ai keeps the earliest candidate on an exact validation-mean tie
        // (`best_idx` = first argmax), so the lowest frontier index wins the tie.
        self.frontier
            .points()
            .iter()
            .enumerate()
            .max_by(|(idx_a, pt_a), (idx_b, pt_b)| {
                pt_a.score_sum()
                    .total_cmp(&pt_b.score_sum())
                    .then_with(|| idx_b.cmp(idx_a))
            })
            .map(|(_, pt)| pt.policy.clone())
            .ok_or_else(|| "GEPA cannot freeze an empty validation frontier".to_owned())
    }

    fn consecutive_perfect_parents(&self) -> usize {
        self.history
            .iter()
            .rev()
            .take_while(|step| step.decision == Decision::PerfectParent)
            .count()
    }

    /// Archive members that lead at least one validation row (the per-instance Pareto front;
    /// gepa-ai `find_dominator_programs` draws merge candidates from it).
    pub(crate) fn on_front(&self) -> Vec<bool> {
        self.frontier.coverage().into_iter().map(|wins| wins > 0).collect()
    }

    pub(crate) fn best_complementary_partner(&self, parent_index: usize) -> Option<String> {
        let points = self.frontier.points();
        let parent = points.get(parent_index)?;
        let front = self.on_front();
        points
            .iter()
            .enumerate()
            .filter(|&(index, _)| front[index])
            .filter_map(|(_, point)| {
                if point.policy == parent.policy {
                    return None;
                }
                // GEPA-ALIGN ruling 3: gepa-ai merges only through an untried common ancestor.
                self.merge_ancestor(&parent.policy, &point.policy)?;
                let improves = point
                    .scores
                    .iter()
                    .zip(&parent.scores)
                    .filter(|(other, parent)| other > parent)
                    .count();
                let worsens = point
                    .scores
                    .iter()
                    .zip(&parent.scores)
                    .any(|(other, parent)| other < parent);
                (improves > 0 && worsens).then_some((improves, point.score_sum(), &point.policy))
            })
            .max_by(|(imp_a, sum_a, _), (imp_b, sum_b, _)| {
                imp_a.cmp(imp_b).then_with(|| sum_a.total_cmp(sum_b))
            })
            .map(|(_, _, policy)| policy.clone())
    }

    fn best_unmerged_specialist_partner(&self, parent_index: usize) -> Option<String> {
        if let Some(partner) = self.best_complementary_partner(parent_index) {
            return Some(partner);
        }
        let points = self.frontier.points();
        let parent = points.get(parent_index)?;
        if parent.policy == self.config.seed_policy || self.is_merged_policy(&parent.policy) {
            return None;
        }
        let front = self.on_front();
        points
            .iter()
            .enumerate()
            .filter(|&(index, _)| front[index])
            .map(|(_, point)| point)
            .filter(|point| {
                point.policy != parent.policy
                    && point.policy != self.config.seed_policy
                    && !self.is_merged_policy(&point.policy)
                    && self.merge_ancestor(&parent.policy, &point.policy).is_some()
            })
            .max_by(|a, b| a.score_sum().total_cmp(&b.score_sum()))
            .map(|point| point.policy.clone())
    }

    fn is_merged_policy(&self, policy: &str) -> bool {
        self.history
            .iter()
            .any(|step| step.child.as_deref() == Some(policy) && step.merge_partner.is_some())
    }

    pub(crate) fn merge_partner(
        &self,
        parent_index: usize,
        saturated_cycle: bool,
    ) -> Result<Option<(String, Option<String>)>, String> {
        let generation = self.history.len() + 1;
        if self.strict() {
            return Ok(None);
        }
        if self
            .options
            .max_merge_invocations
            .is_some_and(|limit| self.merge_invocations >= limit)
        {
            return Ok(None);
        }
        let parent = self
            .frontier
            .points()
            .get(parent_index)
            .ok_or_else(|| "GEPA merge parent is missing from the archive".to_owned())?;
        let cadence = self
            .options
            .merge_every
            .or_else(|| self.options.auto_merge.then_some(3));
        let due_by_cadence = cadence.is_some_and(|every| generation.is_multiple_of(every as usize));
        let due_by_saturation = self.options.auto_merge
            && (saturated_cycle
                || self.policy_mastered_all_train(&parent.policy)
                || self.consecutive_perfect_parents() >= 3);
        if !due_by_cadence && !due_by_saturation {
            return Ok(None);
        }
        if self.options.lca_merge {
            if let Some(plan) = MergeProposer::select_merge_plan(
                parent_index,
                self.frontier.points(),
                &self.ancestry,
                &self.merges_attempted,
                self.options.max_merge_invocations,
                self.merge_invocations,
            ) {
                return Ok(Some((plan.right, Some(plan.ancestor))));
            }
        }
        if due_by_saturation {
            Ok(self
                .best_unmerged_specialist_partner(parent_index)
                .map(|partner| (partner, None)))
        } else {
            Ok(self
                .best_complementary_partner(parent_index)
                .map(|partner| (partner, None)))
        }
    }
}

pub(crate) fn canonical_pair(left: &str, right: &str) -> (String, String) {
    if left <= right {
        (left.to_owned(), right.to_owned())
    } else {
        (right.to_owned(), left.to_owned())
    }
}
