//! GEPA-ALIGN ruling 3: gepa-ai's merge preconditions (`gepa/proposer/merge.py`, gepa 0.1.4):
//! - `find_common_ancestor_pair`: the two programs share an ancestor and neither descends
//!   from the other;
//! - `filter_ancestors`: the triplet `(i, j, ancestor)` was not merged before, the ancestor
//!   scores no higher than either descendant, and the triplet has a desirable predictor
//!   (`does_triplet_have_desirable_predictors`: some component where the ancestor equals one
//!   descendant and the descendants differ).
//!
//! Deterministic choice: gepa-ai samples the ancestor with probability proportional to its
//! aggregate score; here the highest validation sum wins, then the earliest archive entry.

use std::collections::{BTreeMap, BTreeSet};

use crate::candidate::{components, Component};
use crate::GepaController;

impl GepaController {
    /// Direct parents of `policy` from the generation history (main parent, merge partner).
    fn lineage_parents(&self, policy: &str) -> Vec<String> {
        self.history
            .iter()
            .filter(|step| step.child.as_deref() == Some(policy))
            .flat_map(|step| std::iter::once(step.parent.clone()).chain(step.merge_partner.clone()))
            .collect()
    }

    /// Every strict ancestor of `policy` (gepa-ai `get_ancestors`).
    pub(crate) fn ancestors(&self, policy: &str) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut stack = self.lineage_parents(policy);
        while let Some(next) = stack.pop() {
            if found.insert(next.clone()) {
                stack.extend(self.lineage_parents(&next));
            }
        }
        found
    }

    /// Each component's lineage specs (serialized), or `None` when the lineage is unrecorded.
    fn component_values(&self, policy: &str) -> Option<BTreeMap<Component, Vec<String>>> {
        let specs = if policy == self.config.seed_policy {
            Vec::new()
        } else {
            self.lineages.get(policy)?.clone()
        };
        let mut values: BTreeMap<Component, Vec<String>> = BTreeMap::new();
        for spec in &specs {
            let text = serde_json::to_string(spec).ok()?;
            for component in components(spec).ok()? {
                values.entry(component).or_default().push(text.clone());
            }
        }
        Some(values)
    }

    /// gepa-ai `does_triplet_have_desirable_predictors`. With any lineage unrecorded (an
    /// LLM-merger or role-turn proposal), the component check cannot be made and passes.
    fn has_desirable_component(&self, ancestor: &str, left: &str, right: &str) -> bool {
        let (Some(a), Some(l), Some(r)) = (
            self.component_values(ancestor),
            self.component_values(left),
            self.component_values(right),
        ) else {
            return true;
        };
        let keys: BTreeSet<&Component> = a.keys().chain(l.keys()).chain(r.keys()).collect();
        let none = Vec::new();
        let desirable = keys.into_iter().any(|key| {
            let (va, vl, vr) = (
                a.get(key).unwrap_or(&none),
                l.get(key).unwrap_or(&none),
                r.get(key).unwrap_or(&none),
            );
            (va == vl || va == vr) && vl != vr
        });
        desirable
    }

    /// The common ancestor a merge of `left` and `right` would use, or `None` when gepa-ai
    /// would not merge the pair.
    pub(crate) fn merge_ancestor(&self, left: &str, right: &str) -> Option<String> {
        if left == right {
            return None;
        }
        let (left_anc, right_anc) = (self.ancestors(left), self.ancestors(right));
        if left_anc.contains(right) || right_anc.contains(left) {
            return None;
        }
        let points = self.frontier.points();
        let sum = |policy: &str| {
            points
                .iter()
                .position(|point| point.policy == policy)
                .map(|index| (index, points[index].score_sum()))
        };
        let (_, left_sum) = sum(left)?;
        let (_, right_sum) = sum(right)?;
        let (low, high) = ordered(left, right);
        left_anc
            .intersection(&right_anc)
            .filter(|ancestor| {
                !self
                    .merge_triplets
                    .contains(&(low.to_owned(), high.to_owned(), (*ancestor).clone()))
            })
            .filter_map(|ancestor| sum(ancestor).map(|(index, total)| (index, total, ancestor)))
            .filter(|&(_, total, _)| total <= left_sum && total <= right_sum)
            .filter(|&(_, _, ancestor)| self.has_desirable_component(ancestor, left, right))
            .max_by(|(ia, sa, _), (ib, sb, _)| sa.total_cmp(sb).then_with(|| ib.cmp(ia)))
            .map(|(_, _, ancestor)| ancestor.clone())
    }

    /// Record a tried merge triplet (gepa-ai `merges_performed[0]`).
    #[cfg(test)]
    pub(crate) fn record_merge_triplet(&mut self, left: &str, right: &str, ancestor: String) {
        self.merge_triplets.insert(triplet_key(left, right, ancestor));
    }
}

/// The dedupe key of a merge triplet: the pair in canonical order, then the ancestor.
pub(crate) fn triplet_key(left: &str, right: &str, ancestor: String) -> (String, String, String) {
    let (low, high) = ordered(left, right);
    (low.to_owned(), high.to_owned(), ancestor)
}

fn ordered<'a>(left: &'a str, right: &'a str) -> (&'a str, &'a str) {
    if left <= right {
        (left, right)
    } else {
        (right, left)
    }
}
