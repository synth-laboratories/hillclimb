//! Code crossover for GEPA merges (doc 34, Phase 4: "Merge, partly as code").
//!
//! Non-strict only. Behind `crossover: "llm" | "code_first"` (serde default `llm`, today's
//! behavior). Under `code_first`, a merge whose two parents changed disjoint components relative
//! to their common ancestor is composed with [`candidate::compose`] and needs no LLM call; when
//! the components overlap, the merge falls back to the LLM merger (`SystemAwareMerger`). A
//! `code_first` merge child is scored on the union of both parents' failing minibatch rows,
//! deduplicated and capped at the minibatch size ([`merge_minibatch_rows`]).
//!
//! Integration (wired, lane h8; see `GepaController` impl below):
//! - `GepaOptions` gains `#[serde(default)] crossover: CrossoverMode`.
//! - Where the controller starts a merge generation (`merge_partner` is `Some`), call
//!   [`plan_merge`] with `strict = self.strict()`. On [`MergeRoute::Compose`], materialize
//!   `apply` onto `base` with no role turn; on [`MergeRoute::LlmMerger`], run today's merger
//!   turn. In both cases, when `eval_rows` is `Some`, evaluate the merge child (and the parents'
//!   paired scores) on those rows instead of the sampled minibatch; `None` keeps today's rows.
//! - [`resolve_merge`] is the same decision with the merger turn passed as a closure, for
//!   callers that run the merger synchronously.

use std::collections::{BTreeMap, BTreeSet};

use hillclimb_contracts::InterventionSpec;
use serde::{Deserialize, Serialize};

use crate::candidate::{compose, CandidateError, CandidateLineage, Component, Crossover};
use crate::selectors::CandidateId;
use crate::{Decision, GepaController, Phase};

/// How a merge produces its child.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossoverMode {
    /// Every merge goes to the LLM merger on the sampled minibatch (today's behavior).
    #[default]
    Llm,
    /// Disjoint components compose as code; overlaps fall back to the LLM merger.
    CodeFirst,
}

/// One merge parent: its lineage and its scores on its last minibatch.
#[derive(Clone, Copy, Debug)]
pub struct MergeParent<'a> {
    pub lineage: &'a CandidateLineage,
    pub minibatch_scores: &'a BTreeMap<String, f64>,
}

/// Why a merge goes to the LLM merger.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "reason")]
pub enum LlmFallback {
    /// `crossover = "llm"` (the default).
    ModeLlm,
    /// Strict gepa-ai parity is frozen: merges are always the LLM merger.
    Strict,
    /// Both parents changed these components since their common ancestor.
    Overlap { components: BTreeSet<Component> },
}

/// The planned merge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "route")]
pub enum MergeRoute {
    /// Materialize `apply` onto `base`; no role turn.
    Compose {
        base: CandidateId,
        apply: Vec<InterventionSpec>,
        lineage: Vec<InterventionSpec>,
        sources: BTreeMap<String, CandidateId>,
        eval_rows: Option<Vec<String>>,
    },
    /// Run the LLM merger turn.
    LlmMerger { fallback: LlmFallback, eval_rows: Option<Vec<String>> },
}

impl MergeRoute {
    /// Rows the merge child is scored on; `None` keeps the sampled minibatch.
    #[must_use]
    pub fn eval_rows(&self) -> Option<&[String]> {
        match self {
            Self::Compose { eval_rows, .. } | Self::LlmMerger { eval_rows, .. } => eval_rows.as_deref(),
        }
    }
}

/// Union of the parents' failing rows (score below 1.0), deduplicated, capped at
/// `minibatch_size`. When the union exceeds the cap, rows are taken round-robin across parents
/// (each parent's failures in sorted order) so both parents stay represented; the result is
/// sorted. `None` when no parent failed a row or the cap is zero (keep the sampled minibatch).
#[must_use]
pub fn merge_minibatch_rows(parents: &[MergeParent<'_>], minibatch_size: usize) -> Option<Vec<String>> {
    let failing: Vec<Vec<&String>> = parents
        .iter()
        .map(|parent| {
            parent.minibatch_scores.iter().filter(|(_, &score)| score < 1.0).map(|(row, _)| row).collect()
        })
        .collect();
    let mut chosen: BTreeSet<String> = BTreeSet::new();
    let longest = failing.iter().map(Vec::len).max().unwrap_or(0);
    'fill: for index in 0..longest {
        for rows in &failing {
            if chosen.len() >= minibatch_size {
                break 'fill;
            }
            if let Some(row) = rows.get(index) {
                chosen.insert((*row).clone());
            }
        }
    }
    (!chosen.is_empty()).then(|| chosen.into_iter().collect())
}

/// Decide how a merge of `left` and `right` produces its child. Pure and deterministic.
pub fn plan_merge(
    mode: CrossoverMode,
    strict: bool,
    left: MergeParent<'_>,
    right: MergeParent<'_>,
    minibatch_size: usize,
) -> Result<MergeRoute, CandidateError> {
    if strict {
        return Ok(MergeRoute::LlmMerger { fallback: LlmFallback::Strict, eval_rows: None });
    }
    if mode == CrossoverMode::Llm {
        return Ok(MergeRoute::LlmMerger { fallback: LlmFallback::ModeLlm, eval_rows: None });
    }
    let eval_rows = merge_minibatch_rows(&[left, right], minibatch_size);
    match compose(&[left.lineage.clone(), right.lineage.clone()])? {
        Crossover::Compose { base, apply, lineage, sources } => {
            Ok(MergeRoute::Compose { base, apply, lineage, sources, eval_rows })
        }
        Crossover::Overlap { components } => {
            Ok(MergeRoute::LlmMerger { fallback: LlmFallback::Overlap { components }, eval_rows })
        }
    }
}

/// A resolved merge child.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MergeChild {
    /// The interventions to materialize on `left`'s policy.
    pub apply: Vec<InterventionSpec>,
    /// True when the LLM merger produced `apply`.
    pub used_llm_merger: bool,
    pub eval_rows: Option<Vec<String>>,
}

/// [`plan_merge`], then run `merger` only when the plan needs the LLM merger. `merger` receives
/// the fallback reason and returns the interventions to apply on `left`.
pub fn resolve_merge<E: From<CandidateError>>(
    mode: CrossoverMode,
    strict: bool,
    left: MergeParent<'_>,
    right: MergeParent<'_>,
    minibatch_size: usize,
    merger: impl FnOnce(&LlmFallback) -> Result<Vec<InterventionSpec>, E>,
) -> Result<MergeChild, E> {
    match plan_merge(mode, strict, left, right, minibatch_size)? {
        MergeRoute::Compose { apply, eval_rows, .. } => Ok(MergeChild { apply, used_llm_merger: false, eval_rows }),
        MergeRoute::LlmMerger { fallback, eval_rows } => {
            Ok(MergeChild { apply: merger(&fallback)?, used_llm_merger: true, eval_rows })
        }
    }
}

/// Collapse a composed `apply` into the single intervention `Materialize` takes: one spec as is,
/// or same-kind key patches merged in order (later keys win; components are disjoint anyway).
/// `None` for an empty or mixed-kind `apply`, which falls back to the LLM merger.
#[must_use]
pub fn single_intervention(apply: &[InterventionSpec]) -> Option<InterventionSpec> {
    let [first, rest @ ..] = apply else {
        return None;
    };
    if rest.is_empty() {
        return Some(first.clone());
    }
    let mut merged = BTreeMap::new();
    for spec in apply {
        match (first, spec) {
            (InterventionSpec::PromptPatch(_), InterventionSpec::PromptPatch(map))
            | (InterventionSpec::HarnessPatch(_), InterventionSpec::HarnessPatch(map))
            | (InterventionSpec::EnvProjectionPatch(_), InterventionSpec::EnvProjectionPatch(map)) => {
                merged.extend(map.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            _ => return None,
        }
    }
    Some(match first {
        InterventionSpec::PromptPatch(_) => InterventionSpec::PromptPatch(merged),
        InterventionSpec::HarnessPatch(_) => InterventionSpec::HarnessPatch(merged),
        _ => InterventionSpec::EnvProjectionPatch(merged),
    })
}

impl GepaController {
    /// Record a materialized child's lineage when `code_first` needs it (non-strict only).
    pub(crate) fn record_crossover_lineage(&mut self, parent: &str, child: &str, intervention: &InterventionSpec) {
        if self.strict() || self.options.crossover != CrossoverMode::CodeFirst {
            return;
        }
        let mut lineage = self.lineages.get(parent).cloned().unwrap_or_default();
        lineage.push(intervention.clone());
        self.lineages.insert(child.to_owned(), lineage);
    }

    /// The `code_first` plan for merging `parent` with `partner`, from ledger facts only
    /// (recorded lineages and known train scores). `None` under strict or `crossover = "llm"`,
    /// when a parent's lineage was never recorded, or when one parent descends from the other
    /// (each keeps today's merger turn).
    pub(crate) fn crossover_plan(&self, parent: &str, partner: &str) -> Result<Option<MergeRoute>, String> {
        if self.strict() || self.options.crossover != CrossoverMode::CodeFirst {
            return Ok(None);
        }
        let lineage = |policy: &str| -> Option<CandidateLineage> {
            let specs = if policy == self.config.seed_policy {
                Vec::new()
            } else {
                self.lineages.get(policy)?.clone()
            };
            Some(CandidateLineage { policy: policy.to_owned(), lineage: specs })
        };
        let (Some(left), Some(right)) = (lineage(parent), lineage(partner)) else {
            return Ok(None);
        };
        // One parent descends from the other: composing would only clone the descendant.
        if left.lineage.starts_with(&right.lineage) || right.lineage.starts_with(&left.lineage) {
            return Ok(None);
        }
        let empty = BTreeMap::new();
        let scores = |policy: &str| self.known_train_scores.get(policy).unwrap_or(&empty);
        plan_merge(
            self.options.crossover,
            false,
            MergeParent { lineage: &left, minibatch_scores: scores(parent) },
            MergeParent { lineage: &right, minibatch_scores: scores(partner) },
            self.config.minibatch,
        )
        .map(Some)
        .map_err(|error| format!("GEPA crossover plan failed: {error:?}"))
    }

    /// Rows a planned merge generation scores on, replacing the sampled minibatch.
    pub(crate) fn crossover_eval_rows(&self, parent: &str, partner: &str) -> Result<Option<Vec<String>>, String> {
        Ok(self
            .crossover_plan(parent, partner)?
            .and_then(|route| route.eval_rows().map(<[String]>::to_vec)))
    }

    /// At the merge proposal barrier: on a composable plan, skip the merger role turn and go
    /// straight to `Materialize` (screened like any proposal). Returns false to keep the turn.
    pub(crate) fn try_compose_merge(&mut self) -> Result<bool, String> {
        let generation = self.generation()?;
        let Some(partner) = generation.merge_partner.clone() else {
            return Ok(false);
        };
        let parent = generation.parent.clone();
        let Some(MergeRoute::Compose { apply, .. }) = self.crossover_plan(&parent, &partner)? else {
            return Ok(false);
        };
        let Some(intervention) = single_intervention(&apply) else {
            return Ok(false);
        };
        // A composed child is a candidate: it consumes `max_proposals` like a merger turn.
        self.proposals_completed = self.proposals_completed.saturating_add(1);
        match self.screen_proposal(&intervention) {
            None => {
                self.phase = Phase::Materialize(intervention);
                Ok(true)
            }
            Some(reason) => {
                self.finish_generation(Decision::ProposalMalformed, None, Some(reason))?;
                Ok(true)
            }
        }
    }
}

#[cfg(test)]
#[path = "crossover_tests.rs"]
mod tests;
