//! Ancestry lowest-common-ancestor (LCA) tracking and crossover merge proposal for GEPA.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use hillclimb_opt_shared::pareto::ValidationPoint;
use serde::{Deserialize, Serialize};

use crate::frontier::canonical_pair;

/// Persisted candidate lineage graph tracking parents and mutated component levers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyAncestry {
    /// Maps each policy ID to its direct parent policy IDs (empty for seed).
    #[serde(default)]
    parents: BTreeMap<String, Vec<String>>,
    /// Maps each policy ID to the set of levers mutated when creating it from its parent.
    #[serde(default)]
    mutated_levers: BTreeMap<String, BTreeSet<String>>,
}

impl PolicyAncestry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_seed(&mut self, seed_policy: &str) {
        self.parents.entry(seed_policy.to_owned()).or_default();
    }

    pub fn record_child(
        &mut self,
        child: &str,
        parent: &str,
        merge_partner: Option<&str>,
        levers: &[String],
    ) {
        let mut parent_ids = vec![parent.to_owned()];
        if let Some(partner) = merge_partner {
            if partner != parent {
                parent_ids.push(partner.to_owned());
            }
        }
        self.parents.insert(child.to_owned(), parent_ids);
        let entry = self.mutated_levers.entry(child.to_owned()).or_default();
        for lever in levers {
            if !lever.is_empty() {
                entry.insert(lever.clone());
            }
        }
    }

    /// Return all ancestors of `policy` with shortest hop distance (`policy` itself at distance 0).
    #[must_use]
    pub fn ancestor_distances(&self, policy: &str) -> BTreeMap<String, usize> {
        let mut dists = BTreeMap::new();
        let mut queue = VecDeque::new();
        dists.insert(policy.to_owned(), 0);
        queue.push_back((policy.to_owned(), 0usize));
        while let Some((node, dist)) = queue.pop_front() {
            if let Some(parents) = self.parents.get(&node) {
                for parent in parents {
                    if !dists.contains_key(parent) {
                        dists.insert(parent.clone(), dist + 1);
                        queue.push_back((parent.clone(), dist + 1));
                    }
                }
            }
        }
        dists
    }

    /// Find the lowest common ancestor (LCA) of two non-linearly-related policies.
    ///
    /// Returns `None` if `left == right`, if one policy is an ancestor of the other,
    /// or if they share no common ancestor in the tracked graph.
    #[must_use]
    pub fn find_lca(&self, left: &str, right: &str) -> Option<String> {
        if left == right {
            return None;
        }
        let left_anc = self.ancestor_distances(left);
        if left_anc.contains_key(right) {
            return None;
        }
        let right_anc = self.ancestor_distances(right);
        if right_anc.contains_key(left) {
            return None;
        }
        left_anc
            .iter()
            .filter_map(|(ancestor, &d_left)| {
                let &d_right = right_anc.get(ancestor)?;
                if ancestor == left || ancestor == right {
                    return None;
                }
                Some((d_left + d_right, d_left.max(d_right), ancestor.as_str()))
            })
            .min()
            .map(|(_, _, ancestor)| ancestor.to_owned())
    }

    /// Collect the union of levers mutated along all paths from `ancestor` down to `descendant`.
    #[must_use]
    pub fn mutated_levers_since(&self, descendant: &str, ancestor: &str) -> BTreeSet<String> {
        let mut levers = BTreeSet::new();
        let mut visited = BTreeSet::new();
        let mut stack = vec![descendant.to_owned()];
        while let Some(node) = stack.pop() {
            if node == ancestor || !visited.insert(node.clone()) {
                continue;
            }
            if let Some(node_levers) = self.mutated_levers.get(&node) {
                levers.extend(node_levers.iter().cloned());
            }
            if let Some(parents) = self.parents.get(&node) {
                for parent in parents {
                    if parent != ancestor {
                        stack.push(parent.clone());
                    }
                }
            }
        }
        levers
    }
}

/// Selected crossover merge plan anchored at a verified lowest common ancestor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergePlan {
    pub left: String,
    pub right: String,
    pub ancestor: String,
    pub left_mutated_levers: BTreeSet<String>,
    pub right_mutated_levers: BTreeSet<String>,
    pub complementarity: usize,
}

/// Ancestry-LCA merge proposer matching upstream `gepa-ai` lineage-aware crossover.
pub struct MergeProposer;

impl MergeProposer {
    /// Select the strongest unattempted LCA merge partner for `parent_index` on `frontier`.
    #[must_use]
    pub fn select_merge_plan(
        parent_index: usize,
        frontier: &[ValidationPoint<String>],
        ancestry: &PolicyAncestry,
        merges_attempted: &BTreeSet<(String, String)>,
        max_invocations: Option<u32>,
        invocations_done: u32,
    ) -> Option<MergePlan> {
        if max_invocations.is_some_and(|limit| invocations_done >= limit) {
            return None;
        }
        let parent = frontier.get(parent_index)?;
        let mut best: Option<((usize, usize, f64), MergePlan)> = None;
        for candidate in frontier {
            if candidate.policy == parent.policy {
                continue;
            }
            let pair = canonical_pair(&parent.policy, &candidate.policy);
            if merges_attempted.contains(&pair) {
                continue;
            }
            let Some(ancestor) = ancestry.find_lca(&parent.policy, &candidate.policy) else {
                continue;
            };
            let left_wins = parent
                .scores
                .iter()
                .zip(&candidate.scores)
                .filter(|(l, r)| l > r)
                .count();
            let right_wins = parent
                .scores
                .iter()
                .zip(&candidate.scores)
                .filter(|(l, r)| r > l)
                .count();
            let complementarity = left_wins.min(right_wins);
            let left_mutated = ancestry.mutated_levers_since(&parent.policy, &ancestor);
            let right_mutated = ancestry.mutated_levers_since(&candidate.policy, &ancestor);
            let disjoint_components = !left_mutated.is_empty()
                && !right_mutated.is_empty()
                && left_mutated.is_disjoint(&right_mutated);
            if complementarity == 0 && !disjoint_components {
                continue;
            }
            let disjoint_bonus = usize::from(disjoint_components);
            let combined_sum = parent.score_sum() + candidate.score_sum();
            let rank = (disjoint_bonus, complementarity, combined_sum);
            let better = match &best {
                None => true,
                Some((best_rank, best_plan)) => {
                    rank.0
                        .cmp(&best_rank.0)
                        .then_with(|| rank.1.cmp(&best_rank.1))
                        .then_with(|| rank.2.total_cmp(&best_rank.2))
                        .then_with(|| best_plan.right.cmp(&candidate.policy))
                        .is_gt()
                }
            };
            if better {
                best = Some((
                    rank,
                    MergePlan {
                        left: parent.policy.clone(),
                        right: candidate.policy.clone(),
                        ancestor,
                        left_mutated_levers: left_mutated,
                        right_mutated_levers: right_mutated,
                        complementarity,
                    },
                ));
            }
        }
        best.map(|(_, plan)| plan)
    }

    /// Perform deterministic 3-way component crossover relative to `ancestor` when both
    /// branches edited disjoint keys (no LLM merger needed).
    ///
    /// Returns `None` if any mutable key was edited differently by both branches or if the
    /// composed map is identical to `left` or `right`.
    #[must_use]
    pub fn compose_disjoint_components(
        ancestor: &BTreeMap<String, String>,
        left: &BTreeMap<String, String>,
        right: &BTreeMap<String, String>,
        mutable_keys: &[String],
    ) -> Option<BTreeMap<String, String>> {
        let mut merged = ancestor.clone();
        for key in mutable_keys {
            let base = ancestor.get(key);
            let val_l = left.get(key);
            let val_r = right.get(key);
            let chosen = match (val_l == base, val_r == base) {
                (true, true) => base,
                (false, true) => val_l,
                (true, false) => val_r,
                (false, false) if val_l == val_r => val_l,
                (false, false) => return None,
            };
            if let Some(value) = chosen {
                merged.insert(key.clone(), value.clone());
            }
        }
        if &merged == left || &merged == right {
            return None;
        }
        Some(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(policy: &str, scores: Vec<f64>) -> ValidationPoint<String> {
        ValidationPoint {
            policy: policy.to_owned(),
            scores,
            cost_micros: Some(0),
            tokens: Some(1),
        }
    }

    #[test]
    fn ancestry_finds_deepest_lca_and_rejects_linear_descendants() {
        let mut ancestry = PolicyAncestry::new();
        ancestry.record_seed("seed");
        ancestry.record_child("a", "seed", None, &["comp_a".to_owned()]);
        ancestry.record_child("b", "a", None, &["comp_a".to_owned()]);
        ancestry.record_child("c", "a", None, &["comp_b".to_owned()]);
        ancestry.record_child("d", "seed", None, &["comp_b".to_owned()]);

        // Deepest LCA of siblings b and c is a (not seed).
        assert_eq!(ancestry.find_lca("b", "c").as_deref(), Some("a"));
        // Linear ancestor/descendant has no branching LCA.
        assert_eq!(ancestry.find_lca("seed", "b"), None);
        assert_eq!(ancestry.find_lca("a", "b"), None);
        // Branches b and d share seed.
        assert_eq!(ancestry.find_lca("b", "d").as_deref(), Some("seed"));
        assert_eq!(
            ancestry.mutated_levers_since("c", "a"),
            BTreeSet::from(["comp_b".to_owned()])
        );
    }

    #[test]
    fn merge_proposer_selects_disjoint_lca_pair_and_composes_3way() {
        let mut ancestry = PolicyAncestry::new();
        ancestry.record_seed("seed");
        ancestry.record_child("left", "seed", None, &["prompt_a".to_owned()]);
        ancestry.record_child("right", "seed", None, &["prompt_b".to_owned()]);
        let frontier = vec![
            pt("seed", vec![0.2, 0.2]),
            pt("left", vec![1.0, 0.2]),
            pt("right", vec![0.2, 1.0]),
        ];
        let plan = MergeProposer::select_merge_plan(
            1,
            &frontier,
            &ancestry,
            &BTreeSet::new(),
            Some(5),
            0,
        );
        let Some(plan) = plan else {
            panic!("expected LCA merge plan");
        };
        assert_eq!(plan.left, "left");
        assert_eq!(plan.right, "right");
        assert_eq!(plan.ancestor, "seed");
        assert_eq!(plan.complementarity, 1);

        let anc = BTreeMap::from([
            ("prompt_a".to_owned(), "seed_a".to_owned()),
            ("prompt_b".to_owned(), "seed_b".to_owned()),
        ]);
        let left_map = BTreeMap::from([
            ("prompt_a".to_owned(), "good_a".to_owned()),
            ("prompt_b".to_owned(), "seed_b".to_owned()),
        ]);
        let right_map = BTreeMap::from([
            ("prompt_a".to_owned(), "seed_a".to_owned()),
            ("prompt_b".to_owned(), "good_b".to_owned()),
        ]);
        let merged = MergeProposer::compose_disjoint_components(
            &anc,
            &left_map,
            &right_map,
            &["prompt_a".to_owned(), "prompt_b".to_owned()],
        );
        assert_eq!(
            merged,
            Some(BTreeMap::from([
                ("prompt_a".to_owned(), "good_a".to_owned()),
                ("prompt_b".to_owned(), "good_b".to_owned()),
            ]))
        );

        // Respects max_invocations cap.
        assert!(MergeProposer::select_merge_plan(
            1,
            &frontier,
            &ancestry,
            &BTreeSet::new(),
            Some(2),
            2,
        )
        .is_none());
    }
}
