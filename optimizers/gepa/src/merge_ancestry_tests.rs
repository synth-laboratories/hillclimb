//! GEPA-ALIGN ruling 3: merges need an untried common ancestor with a desirable component
//! (gepa-ai `gepa/proposer/merge.py`).

use std::collections::BTreeMap;

use hillclimb_contracts::{InterventionSpec, OptimizerController, SearchConfig};
use hillclimb_opt_shared::pareto::ValidationPoint;
use serde_json::json;

use crate::{Decision, GenerationResult, GepaController};

fn controller() -> Result<GepaController, String> {
    GepaController::new(SearchConfig {
        seed: 7,
        seed_policy: "seed".to_owned(),
        train: (0..4).map(|i| format!("train-{i}")).collect(),
        validation: (0..2).map(|i| format!("validation-{i}")).collect(),
        final_test: vec!["test-0".to_owned()],
        iterations: 8,
        minibatch: 2,
        options: json!({}),
    })
}

fn prompt(key: &str, value: &str) -> InterventionSpec {
    InterventionSpec::PromptPatch(BTreeMap::from([(key.to_owned(), value.to_owned())]))
}

/// Archive `child` (validation `scores`) as a child of `parent` with `lineage`.
fn add(
    c: &mut GepaController,
    parent: Option<&str>,
    child: &str,
    lineage: Vec<InterventionSpec>,
    scores: [f64; 2],
) -> Result<(), String> {
    c.frontier.insert_retaining(
        ValidationPoint { policy: child.to_owned(), scores: scores.to_vec(), cost_micros: None, tokens: None },
        |_| true,
    )?;
    if let Some(parent) = parent {
        c.lineages.insert(child.to_owned(), lineage);
        c.history.push(GenerationResult {
            parent: parent.to_owned(),
            lever: String::new(),
            merge_partner: None,
            child: Some(child.to_owned()),
            minibatch: Vec::new(),
            deltas: Vec::new(),
            decision: Decision::FrontierAccepted,
            rejection_reason: None,
            validation: None,
        });
    }
    Ok(())
}

#[test]
fn merge_needs_untried_common_ancestor_with_desirable_component() -> Result<(), String> {
    let mut c = controller()?;
    add(&mut c, None, "seed", Vec::new(), [0.0, 0.0])?;
    add(&mut c, Some("seed"), "a", vec![prompt("system", "a")], [1.0, 0.0])?;
    add(&mut c, Some("seed"), "b", vec![prompt("tools", "b")], [0.0, 1.0])?;
    // Disjoint components through the seed: gepa-ai merges them.
    assert_eq!(c.merge_ancestor("a", "b").as_deref(), Some("seed"));
    // A descendant never merges with its ancestor.
    add(&mut c, Some("a"), "a2", vec![prompt("system", "a"), prompt("tools", "a2")], [1.0, 0.0])?;
    assert_eq!(c.merge_ancestor("a", "a2"), None);
    // Tried triplet is not retried (gepa-ai `merges_performed[0]`).
    c.record_merge_triplet("b", "a", "seed".to_owned());
    assert_eq!(c.merge_ancestor("a", "b"), None);
    Ok(())
}

/// Failing before ruling 3: `a` and `d` are complementary on validation, but both changed
/// the same component differently from their ancestor, so gepa-ai has nothing to merge.
#[test]
fn same_component_rewrites_are_not_merge_partners() -> Result<(), String> {
    let mut c = controller()?;
    add(&mut c, None, "seed", Vec::new(), [0.0, 0.0])?;
    add(&mut c, Some("seed"), "a", vec![prompt("system", "a")], [1.0, 0.0])?;
    add(&mut c, Some("seed"), "d", vec![prompt("system", "d")], [0.0, 1.0])?;
    assert_eq!(c.merge_ancestor("a", "d"), None);
    let a = c.frontier.points().iter().position(|p| p.policy == "a").ok_or("a archived")?;
    assert_eq!(c.best_complementary_partner(a), None);
    Ok(())
}

/// An ancestor scoring above a descendant is filtered (gepa-ai `filter_ancestors`).
#[test]
fn ancestor_better_than_a_descendant_is_filtered() -> Result<(), String> {
    let mut c = controller()?;
    add(&mut c, None, "seed", Vec::new(), [1.0, 1.0])?;
    add(&mut c, Some("seed"), "a", vec![prompt("system", "a")], [1.0, 0.0])?;
    add(&mut c, Some("seed"), "b", vec![prompt("tools", "b")], [0.0, 1.0])?;
    assert_eq!(c.merge_ancestor("a", "b"), None);
    Ok(())
}

/// GEPA-ALIGN ruling 1 wiring: merge rows are cut to rows the partner is measured on and carry
/// its row-aligned scores; no overlap drops the merge to the sampled rows. The scores come from
/// `measured_train_scores`, so a saturated cycle clearing `known_train_scores` keeps them.
#[test]
fn merge_rows_carry_partner_scores() -> Result<(), String> {
    let mut c = controller()?;
    c.measured_train_scores.insert(
        "b".to_owned(),
        BTreeMap::from([("train-0".to_owned(), 1.0), ("train-2".to_owned(), 0.5)]),
    );
    c.known_train_scores.remove("b");
    let rows = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    let sampled = rows(&["train-3"]);
    // Full overlap.
    let (partner, kept, scores) =
        c.merge_rows_with_partner(Some("b".to_owned()), rows(&["train-0", "train-2"]), sampled.clone());
    assert_eq!((partner.as_deref(), kept, scores), (Some("b"), rows(&["train-0", "train-2"]), vec![1.0, 0.5]));
    // Partial overlap: unmeasured rows are dropped.
    let (partner, kept, scores) =
        c.merge_rows_with_partner(Some("b".to_owned()), rows(&["train-0", "train-1"]), sampled.clone());
    assert_eq!((partner.as_deref(), kept, scores), (Some("b"), rows(&["train-0"]), vec![1.0]));
    // No overlap: no merge, sampled rows.
    let (partner, kept, scores) =
        c.merge_rows_with_partner(Some("b".to_owned()), rows(&["train-1"]), sampled.clone());
    assert_eq!((partner, kept, scores), (None, sampled, Vec::new()));
    Ok(())
}
