//! Stagnation detection and deterministic escape strategy for non-strict GEPA.

use hillclimb_opt_shared::pareto::ValidationPoint;
use serde_json::{json, Value};

use crate::{Decision, GenerationResult};

/// Escape plan emitted when consecutive generations produce no frontier admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagnationEscape {
    pub parent_index: usize,
    pub avoided_parent: String,
    pub streak: u32,
    pub strategy: &'static str,
}

impl StagnationEscape {
    #[must_use]
    pub fn to_role_signal(&self) -> Value {
        json!({
            "streak": self.streak,
            "strategy": self.strategy,
            "avoided_parent": self.avoided_parent,
        })
    }
}

/// Count trailing generations since the most recent `Decision::FrontierAccepted`.
#[must_use]
pub(crate) fn consecutive_non_improving_generations(history: &[GenerationResult]) -> u32 {
    let count = history
        .iter()
        .rev()
        .take_while(|entry| entry.decision != Decision::FrontierAccepted)
        .count();
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Plan a deterministic stagnation escape once `threshold` consecutive non-improving
/// generations have elapsed.
///
/// Chooses an under-explored frontier member (fewest prior attempts as parent, avoiding the
/// most recently tried parent whenever another frontier member exists).
#[must_use]
pub(crate) fn plan_stagnation_escape(
    history: &[GenerationResult],
    frontier: &[ValidationPoint<String>],
    seed_policy: &str,
    threshold: u32,
) -> Option<StagnationEscape> {
    if threshold == 0 || frontier.is_empty() {
        return None;
    }
    let streak = consecutive_non_improving_generations(history);
    if streak < threshold {
        return None;
    }
    let last_parent = history
        .last()
        .map(|entry| entry.parent.as_str())
        .unwrap_or(seed_policy);

    let attempt_count = |policy: &str| -> usize {
        history
            .iter()
            .filter(|entry| entry.parent == policy)
            .count()
    };

    // Prefer an under-explored alternative parent distinct from `last_parent`.
    let alternative = frontier
        .iter()
        .enumerate()
        .filter(|(_, point)| point.policy != last_parent)
        .min_by(|(idx_a, pt_a), (idx_b, pt_b)| {
            attempt_count(&pt_a.policy)
                .cmp(&attempt_count(&pt_b.policy))
                .then_with(|| pt_b.score_sum().total_cmp(&pt_a.score_sum()))
                .then_with(|| idx_a.cmp(idx_b))
        });

    if let Some((parent_index, _)) = alternative {
        return Some(StagnationEscape {
            parent_index,
            avoided_parent: last_parent.to_owned(),
            streak,
            strategy: "underexplored_frontier_parent",
        });
    }

    // Single-member frontier: reset exploration on that member with a rotated lever/fresh batch.
    Some(StagnationEscape {
        parent_index: 0,
        avoided_parent: last_parent.to_owned(),
        streak,
        strategy: "reset_saturated_parent",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(parent: &str, decision: Decision) -> GenerationResult {
        GenerationResult {
            parent: parent.to_owned(),
            lever: "p".to_owned(),
            merge_partner: None,
            child: None,
            minibatch: vec!["t0".to_owned()],
            deltas: Vec::new(),
            decision,
            rejection_reason: None,
            validation: None,
        }
    }

    fn pt(policy: &str, scores: Vec<f64>) -> ValidationPoint<String> {
        ValidationPoint {
            policy: policy.to_owned(),
            scores,
            cost_micros: Some(0),
            tokens: Some(1),
        }
    }

    #[test]
    fn stagnation_escape_triggers_at_threshold_and_picks_underexplored_parent() {
        let frontier = vec![
            pt("seed", vec![0.4, 0.4]),
            pt("champ", vec![0.9, 0.4]),
            pt("alt", vec![0.4, 0.9]),
        ];
        let history = vec![
            entry("seed", Decision::FrontierAccepted),
            entry("champ", Decision::MinibatchRejected),
            entry("champ", Decision::FrontierRejected),
        ];
        assert_eq!(consecutive_non_improving_generations(&history), 2);
        assert!(plan_stagnation_escape(&history, &frontier, "seed", 3).is_none());

        let Some(escape) = plan_stagnation_escape(&history, &frontier, "seed", 2) else {
            panic!("expected stagnation escape at streak=2");
        };
        assert_eq!(escape.streak, 2);
        assert_eq!(escape.avoided_parent, "champ");
        // "alt" has 0 attempts vs "seed" with 1 attempt.
        assert_eq!(escape.parent_index, 2);
        assert_eq!(escape.strategy, "underexplored_frontier_parent");
    }
}
