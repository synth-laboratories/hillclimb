//! Doc 34 Phase 4 wiring: parent selectors, objectives and candidate screening in the
//! non-strict controller. Strict mode never reaches this module. Every option defaults to
//! today's behaviour: `parent_selector = leader_cover`, `objectives.mode = reward_only` with no
//! ceiling, `reject_duplicates = false`, `component_selection = round_robin`.

use std::collections::BTreeSet;

use hillclimb_contracts::{InterventionSpec, TrialRecord, WireCost};
use hillclimb_opt_shared::pareto::ValidationPoint;

use crate::candidate::{self, CandidateLineage, Component, ComponentSelection};
use crate::minibatch::Sampler;
use crate::objectives::{self, CandidateRows, ObjectiveMode, RowOutcome};
use crate::selectors::{ArchiveView, BoundedRng, ParentSelector};
use crate::GepaController;

impl BoundedRng for Sampler {
    fn below(&mut self, bound: usize) -> Result<usize, String> {
        Sampler::below(self, bound)
    }
}

/// Per-row outcomes of one validation panel, in task order.
pub(crate) fn row_outcomes(records: &[TrialRecord]) -> Vec<RowOutcome> {
    records
        .iter()
        .map(|record| RowOutcome {
            reward: record.score,
            cost_micros: match record.cost {
                WireCost::Known(micros) => Some(micros),
                WireCost::Absent => None,
            },
            tokens: Some(record.tokens),
        })
        .collect()
}

impl GepaController {
    fn objectives_active(&self) -> bool {
        !self.strict() && self.options.objectives.mode != ObjectiveMode::RewardOnly
    }

    /// Rows of every frontier point, in frontier order. Points without recorded outcomes
    /// (archived before objectives were on) use their scores with unknown usage.
    fn frontier_rows(&self) -> Vec<CandidateRows> {
        self.frontier
            .points()
            .iter()
            .map(|point| self.point_rows(point))
            .collect()
    }

    fn point_rows(&self, point: &ValidationPoint<String>) -> CandidateRows {
        let rows = self.row_outcomes.get(&point.policy).cloned().unwrap_or_else(|| {
            point
                .scores
                .iter()
                .map(|&reward| RowOutcome {
                    reward,
                    cost_micros: None,
                    tokens: None,
                })
                .collect()
        });
        CandidateRows {
            id: point.policy.clone(),
            rows,
        }
    }

    /// Row coverage the visuals report: objectives coverage when objectives are on.
    pub(crate) fn instance_coverage(&self) -> Vec<usize> {
        if self.objectives_active() {
            if let Ok(counts) = self.objective_coverage() {
                return counts;
            }
        }
        self.frontier.coverage()
    }

    fn objective_coverage(&self) -> Result<Vec<usize>, String> {
        let rows = self.frontier_rows();
        match self.options.objectives.mode {
            ObjectiveMode::RewardOnly => Ok(self.frontier.coverage()),
            ObjectiveMode::CostTieBreak => {
                objectives::coverage(ObjectiveMode::CostTieBreak, &rows)
            }
            ObjectiveMode::FullFront { reward_floor } => {
                let front: BTreeSet<usize> =
                    objectives::full_front(&rows, reward_floor)?.into_iter().collect();
                Ok((0..rows.len()).map(|index| usize::from(front.contains(&index))).collect())
            }
        }
    }

    /// Non-strict parent weights from Phase 4 options, or `None` for today's leader cover.
    pub(crate) fn phase4_parent_weights(&self, sampler: &mut Sampler) -> Result<Option<Vec<(usize, usize)>>, String> {
        if self.strict() {
            return Ok(None);
        }
        let index_of = |points: &[ValidationPoint<String>], id: &str| {
            points.iter().position(|point| point.policy == id)
        };
        if self.options.parent_selector != ParentSelector::LeaderCover {
            let mut pinned = self.locked.clone();
            pinned.insert(self.config.seed_policy.clone());
            let view = ArchiveView {
                front: &self.frontier,
                archive: &[],
                pinned: &pinned,
            };
            let weights = self.options.parent_selector.weights(&view, sampler)?;
            let points = self.frontier.points();
            return weights
                .into_iter()
                .map(|(id, weight)| {
                    index_of(points, &id)
                        .map(|index| (index, weight))
                        .ok_or_else(|| format!("GEPA selector chose unknown parent {id}"))
                })
                .collect::<Result<Vec<_>, String>>()
                .map(Some);
        }
        if !self.objectives_active() {
            return Ok(None);
        }
        let coverage = self.objective_coverage()?;
        let points = self.frontier.points();
        let weights: Vec<(usize, usize)> = coverage
            .into_iter()
            .enumerate()
            .map(|(index, count)| {
                let pinned = self.locked.contains(&points[index].policy);
                (index, if pinned { count.max(1) } else { count })
            })
            .filter(|&(_, weight)| weight > 0)
            .collect();
        Ok((!weights.is_empty()).then_some(weights))
    }

    /// Objective admission for a child validation panel. `Err(reason)` rejects the child before
    /// it is archived; `Ok(retain)` lists policies the archive must keep (full front members).
    pub(crate) fn objective_admission(
        &mut self,
        policy: &str,
        records: &[TrialRecord],
        seed: bool,
        best_mean: &BTreeSet<String>,
    ) -> Result<Result<BTreeSet<String>, String>, String> {
        if self.strict() {
            return Ok(Ok(BTreeSet::new()));
        }
        let child = CandidateRows {
            id: policy.to_owned(),
            rows: row_outcomes(records),
        };
        if !seed {
            if let Err(breach) = self.options.objectives.ceiling.check(&child) {
                let reason = serde_json::to_string(&breach).unwrap_or_default();
                return Ok(Err(format!("cost ceiling breached: {reason}")));
            }
        }
        if !self.objectives_active() {
            return Ok(Ok(BTreeSet::new()));
        }
        self.row_outcomes.insert(policy.to_owned(), child.rows.clone());
        let mut rows = self.frontier_rows();
        rows.retain(|candidate| candidate.id != policy);
        rows.push(child);
        let child_index = rows.len() - 1;
        let admitted = |members: &[usize]| seed || members.contains(&child_index) || best_mean.contains(policy);
        match self.options.objectives.mode {
            ObjectiveMode::RewardOnly => Ok(Ok(BTreeSet::new())),
            ObjectiveMode::CostTieBreak => {
                let coverage = objectives::coverage(ObjectiveMode::CostTieBreak, &rows)?;
                if seed || coverage[child_index] > 0 || best_mean.contains(policy) {
                    Ok(Ok(BTreeSet::new()))
                } else {
                    self.row_outcomes.remove(policy);
                    Ok(Err("child leads no validation row under cost_tie_break".to_owned()))
                }
            }
            ObjectiveMode::FullFront { reward_floor } => {
                let front = objectives::full_front(&rows, reward_floor)?;
                if admitted(&front) {
                    Ok(Ok(front.into_iter().map(|index| rows[index].id.clone()).collect()))
                } else {
                    self.row_outcomes.remove(policy);
                    Ok(Err(format!("child is not on the full front above reward floor {reward_floor}")))
                }
            }
        }
    }

    /// Duplicate screening is on with `reject_duplicates`, and always on flash lanes
    /// (FX-INFRA-WIRE): concurrent lanes can propose the same edit, and an identical child
    /// must never be evaluated twice.
    pub(crate) fn rejects_duplicates(&self) -> bool {
        self.options.reject_duplicates || self.flash_lanes()
    }

    /// Screen a validated proposal before it is materialized. `Some(reason)` rejects it.
    pub(crate) fn screen_proposal(&mut self, intervention: &InterventionSpec) -> Option<String> {
        if self.strict() {
            return None;
        }
        if let Err(error) = candidate::components(intervention) {
            return Some(format!("weight update rejected: {error:?}"));
        }
        if !self.rejects_duplicates() {
            return None;
        }
        let parent = self.generation().ok()?.parent.clone();
        let seed = self.config.seed_policy.clone();
        if !self.lineages.contains_key(&seed) {
            self.lineages.insert(seed.clone(), Vec::new());
            let _ = self.duplicates.admit(&CandidateLineage {
                policy: seed,
                lineage: Vec::new(),
            });
        }
        let mut lineage = self.lineages.get(&parent).cloned().unwrap_or_default();
        lineage.push(intervention.clone());
        let label = format!("{parent}+proposal-{}", self.proposals_completed);
        match self.duplicates.admit(&CandidateLineage {
            policy: label,
            lineage,
        }) {
            Ok(_) => None,
            Err(error) => Some(format!("duplicate candidate rejected: {error:?}")),
        }
    }

    /// Record a materialized child's lineage (duplicate screening only).
    pub(crate) fn record_lineage(&mut self, parent: &str, child: &str, intervention: &InterventionSpec) {
        if self.strict() || !self.rejects_duplicates() {
            return;
        }
        let mut lineage = self.lineages.get(parent).cloned().unwrap_or_default();
        lineage.push(intervention.clone());
        self.lineages.insert(child.to_owned(), lineage);
    }

    /// The next lever for `parent`. `round_robin` (the default) is today's rotation.
    pub(crate) fn choose_lever(
        &mut self,
        parent: &str,
        levers: &[String],
        failing_rows: &BTreeSet<String>,
    ) -> Result<String, String> {
        let cursor_slot = self.lever_cursors.entry(parent.to_owned()).or_insert(0);
        let cursor = *cursor_slot;
        *cursor_slot = cursor.wrapping_add(1);
        let selection = if self.strict() {
            ComponentSelection::RoundRobin
        } else {
            self.options.component_selection
        };
        match selection {
            // `agent_chosen` lets the proposer patch any lever; the hint stays round robin.
            ComponentSelection::RoundRobin | ComponentSelection::AgentChosen => {
                Ok(levers[cursor % levers.len()].clone())
            }
            ComponentSelection::LossWeighted => {
                let available: Vec<Component> =
                    levers.iter().cloned().map(Component::Prompt).collect();
                let chosen = self.component_ledger.choose(
                    selection,
                    &available,
                    cursor,
                    failing_rows,
                    None,
                    &mut self.sampler,
                )?;
                match chosen {
                    Component::Prompt(lever) => Ok(lever),
                    other => Err(format!("GEPA chose a non-lever component {other:?}")),
                }
            }
        }
    }
}
