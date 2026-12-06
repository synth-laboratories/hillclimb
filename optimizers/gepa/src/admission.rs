//! Non-strict GEPA admission rules gated by the controller's `semantics_version`.
//! See docs/34-GEPA-SUPERSET-PLAN.md, Phase 1.
//!
//! Version 0 is the rule set before Phase 1; a checkpoint without the field resumes with it.
//! Version 1 turns on, outside strict mode:
//! - best-mean archive admission: a child with the best validation mean always enters the
//!   archive and stays there while it is best, so the champion is the argmax of the mean;
//! - a generation reserve covering minibatch, confirmation and validation panels;
//! - in-run replays of an already measured training row do not count toward
//!   `max_search_rollouts`.
//!
//! The confirmation panel is bounded in every non-strict version: it changes only how many
//! trials the engine admits at once, never a decision.

use std::collections::BTreeSet;

use hillclimb_opt_shared::pareto::ValidationPoint;

use crate::GepaController;

/// Semantics a new run gets. Checkpoints without the field deserialize to 0.
pub(crate) const CURRENT_SEMANTICS_VERSION: u32 = 1;

const EPSILON: f64 = 1e-9;

impl GepaController {
    /// True when the Phase 1 rules apply: adaptive mode and semantics version 1 or later.
    pub(crate) fn phase1_rules(&self) -> bool {
        !self.strict() && self.semantics_version >= 1
    }
}

/// The child confirmation panel can no longer beat the parent even if every remaining row
/// scores 1. This is the rejection `apply_record` applies mid-panel.
pub(crate) fn confirmation_rejected(
    child_minibatch_sum: f64,
    child_confirmation_sum: f64,
    remaining: usize,
    parent_total: f64,
) -> bool {
    child_minibatch_sum + child_confirmation_sum + remaining as f64 <= parent_total
}

/// How many confirmation trials can be admitted so that no admitted trial follows the point
/// where a rejection becomes provable. Each admitted trial is assumed to score 0, and the
/// trial whose result proves the rejection may itself be admitted.
pub(crate) fn confirmation_safe_batch(
    child_minibatch_sum: f64,
    child_confirmation_sum: f64,
    remaining: usize,
    parent_total: f64,
    limit: usize,
) -> usize {
    let bound = remaining.min(limit);
    (1..=bound)
        .find(|&admitted| {
            confirmation_rejected(
                child_minibatch_sum,
                child_confirmation_sum,
                remaining - admitted,
                parent_total,
            )
        })
        .unwrap_or(bound)
}

/// Rollouts one generation may spend after it starts: parent and child minibatches, both
/// confirmation panels when `confirm_full_train` is on, and the child validation panel.
pub(crate) fn generation_reserve(
    minibatch: usize,
    train: usize,
    validation: usize,
    confirm_full_train: bool,
) -> usize {
    let confirmation = if confirm_full_train && minibatch < train {
        (train - minibatch).saturating_mul(2)
    } else {
        0
    };
    minibatch
        .saturating_mul(2)
        .saturating_add(confirmation)
        .saturating_add(validation)
}

/// Policies the archive must keep after `incoming` is inserted because they have the best
/// validation mean (every point shares the same panel, so the sum ranks the same way).
pub(crate) fn best_mean_policies(
    existing: &[ValidationPoint<String>],
    incoming: &ValidationPoint<String>,
) -> BTreeSet<String> {
    let best = existing
        .iter()
        .chain(std::iter::once(incoming))
        .map(ValidationPoint::score_sum)
        .fold(f64::NEG_INFINITY, f64::max);
    existing
        .iter()
        .chain(std::iter::once(incoming))
        .filter(|point| point.score_sum() + EPSILON >= best)
        .map(|point| point.policy.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(policy: &str, scores: &[f64]) -> ValidationPoint<String> {
        ValidationPoint {
            policy: policy.to_owned(),
            scores: scores.to_vec(),
            cost_micros: Some(0),
            tokens: Some(0),
        }
    }

    #[test]
    fn confirmation_batch_stops_at_the_first_provable_rejection() {
        // Child minibatch 2, parent total 3, three rows left: two zeros prove the loss.
        assert_eq!(confirmation_safe_batch(2.0, 0.0, 3, 3.0, 128), 2);
        // Slack of 2.5 needs three zeros.
        assert_eq!(confirmation_safe_batch(2.5, 0.0, 3, 3.0, 128), 3);
        // No rejection is possible: the whole panel, capped by the limit.
        assert_eq!(confirmation_safe_batch(9.0, 0.0, 3, 3.0, 128), 3);
        assert_eq!(confirmation_safe_batch(9.0, 0.0, 3, 3.0, 2), 2);
        assert!(confirmation_rejected(2.0, 0.0, 1, 3.0));
        assert!(!confirmation_rejected(2.0, 0.0, 2, 3.0));
    }

    #[test]
    fn reserve_covers_every_panel_a_generation_can_open() {
        assert_eq!(generation_reserve(2, 5, 2, false), 6);
        assert_eq!(generation_reserve(2, 5, 2, true), 12);
        assert_eq!(generation_reserve(5, 5, 2, true), 12);
    }

    #[test]
    fn best_mean_includes_ties_and_the_incoming_point() {
        let existing = [point("seed", &[1.0, 0.0, 0.0]), point("a", &[0.0, 1.0, 1.0])];
        let best = best_mean_policies(&existing, &point("b", &[0.9, 0.9, 0.9]));
        assert_eq!(best, BTreeSet::from(["b".to_owned()]));
        let tied = best_mean_policies(&existing, &point("c", &[1.0, 1.0, 0.0]));
        assert_eq!(tied, BTreeSet::from(["a".to_owned(), "c".to_owned()]));
    }
}
