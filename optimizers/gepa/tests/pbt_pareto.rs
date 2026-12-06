//! GEPA-DEEP: Pareto front invariants for the per-instance validation archive GEPA selects
//! parents from (`hillclimb_opt_shared::pareto::ParetoFront`).

#![allow(clippy::expect_used)] // test fixture construction; inputs are valid by strategy

use hillclimb_opt_shared::pareto::{ParetoFront, ValidationPoint};
use proptest::prelude::*;

const ROWS: usize = 4;

fn points() -> impl Strategy<Value = Vec<(Vec<u8>, Option<u64>)>> {
    // Scores on a coarse grid {0, .25, .5, .75, 1} so ties are common.
    prop::collection::vec(
        (prop::collection::vec(0u8..=4, ROWS), prop::option::of(0u64..4)),
        1..10,
    )
}

fn build(strict: bool, raw: &[(Vec<u8>, Option<u64>)]) -> (ParetoFront<String>, Vec<ValidationPoint<String>>) {
    build_with(strict, raw, false)
}

/// `keep_all` is the GEPA archive (GEPA-ALIGN ruling 2: gepa-ai keeps every program).
fn build_with(
    strict: bool,
    raw: &[(Vec<u8>, Option<u64>)],
    keep_all: bool,
) -> (ParetoFront<String>, Vec<ValidationPoint<String>>) {
    let mut front = ParetoFront::new(ROWS, strict).expect("rows > 0");
    let mut inserted = Vec::new();
    for (index, (scores, cost)) in raw.iter().enumerate() {
        let point = ValidationPoint {
            policy: format!("p{index}"),
            scores: scores.iter().map(|&s| f64::from(s) / 4.0).collect(),
            cost_micros: *cost,
            tokens: cost.map(|c| c * 10),
        };
        front.insert_retaining(point.clone(), |_| keep_all).expect("valid point");
        inserted.push(point);
    }
    (front, inserted)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    /// Every row's best score over everything ever inserted is held by a retained point.
    #[test]
    fn per_instance_best_is_kept(strict in any::<bool>(), raw in points()) {
        let (front, inserted) = build(strict, &raw);
        for row in 0..ROWS {
            let best = inserted.iter().map(|p| p.scores[row]).fold(0.0, f64::max);
            prop_assert!(front.points().iter().any(|p| p.scores[row] == best), "row {}", row);
        }
    }

    /// Every retained point leads (or ties) at least one row and no policy appears twice.
    /// Score dominance is pruned at parent selection, as in gepa-ai (`remove_dominated_programs`
    /// runs on the per-instance fronts, which keep exact ties): no parent-weighted point is
    /// score-dominated by another weighted point. With measured usage a dominated but cheaper
    /// tie leader may keep its row in non-strict mode, so that case is excluded.
    /// GEPA-ALIGN: the GEPA-DEEP version asserted dominance on retention and failed on its
    /// first run (an all-zero point ties a zero row and is retained, then pruned from weights).
    #[test]
    fn retained_points_are_non_dominated(strict in any::<bool>(), raw in points()) {
        let (front, _) = build(strict, &raw);
        prop_assert!(front.coverage().iter().all(|&wins| wins > 0));
        let pts = front.points();
        for (i, a) in pts.iter().enumerate() {
            for (j, b) in pts.iter().enumerate() {
                if i != j { prop_assert_ne!(&a.policy, &b.policy); }
            }
        }
        if !strict && pts.iter().any(|p| p.cost_micros.is_some()) {
            return Ok(());
        }
        let weighted: Vec<usize> =
            front.parent_weights_retaining(|_| false).into_iter().map(|(index, _)| index).collect();
        for &i in &weighted {
            for &j in &weighted {
                if i == j { continue; }
                let (a, b) = (&pts[i], &pts[j]);
                let dominates = a.scores.iter().zip(&b.scores).all(|(x, y)| x >= y)
                    && a.scores.iter().zip(&b.scores).any(|(x, y)| x > y);
                prop_assert!(!dominates, "{} dominates {}", a.policy, b.policy);
            }
        }
    }

    /// Parent weights cover every row once per row leader and are a deterministic function
    /// of the front (ties included): rebuilding from the same inserts gives the same weights.
    #[test]
    fn parent_weights_deterministic(strict in any::<bool>(), raw in points()) {
        let (front, _) = build(strict, &raw);
        let (again, _) = build(strict, &raw);
        let weights = front.parent_weights_retaining(|_| false);
        prop_assert_eq!(&weights, &again.parent_weights_retaining(|_| false));
        let total: usize = weights.iter().map(|(_, w)| w).sum();
        prop_assert!(total >= ROWS, "every row has a leader: {:?}", weights);
        prop_assert!(weights.iter().all(|&(index, w)| index < front.points().len() && w > 0));
        // The champion is the earliest point among the highest validation sums.
        if strict {
            let best = front.points().iter().map(ValidationPoint::score_sum).fold(f64::MIN, f64::max);
            let first = front.points().iter().find(|p| p.score_sum() == best).map(|p| &p.policy);
            prop_assert_eq!(first, front.champion().map(|p| &p.policy));
        }
    }

    /// GEPA-ALIGN ruling 2: the archive keeps every evaluated policy; only points leading a
    /// row (coverage > 0) carry parent weight, and every row still has a weighted leader.
    #[test]
    fn archive_keeps_all_and_weights_only_leaders(strict in any::<bool>(), raw in points()) {
        let (archive, inserted) = build_with(strict, &raw, true);
        prop_assert_eq!(archive.points().len(), inserted.len());
        let coverage = archive.coverage();
        let weights = archive.parent_weights_retaining(|_| false);
        prop_assert!(weights.iter().all(|&(index, w)| w > 0 && coverage[index] > 0), "{:?} {:?}", weights, coverage);
        let total: usize = weights.iter().map(|(_, w)| w).sum();
        prop_assert!(total >= ROWS);
    }

    /// GEPA-ALIGN ruling 4: parent weights use the coverage tie-break, so a point beaten on
    /// usage at a tied row gets no ticket for that row (in strict parity ties all lead).
    #[test]
    fn parent_weights_follow_coverage_tiebreak(strict in any::<bool>(), raw in points()) {
        let (front, _) = build(strict, &raw);
        let coverage = front.coverage();
        let weights = front.parent_weights_retaining(|_| false);
        prop_assert!(weights.iter().all(|&(index, w)| w <= coverage[index]), "{:?} {:?}", weights, coverage);
    }
}

/// GEPA-ALIGN ruling 4 (failing before): on a tied row the cheaper point leads for parent
/// weight exactly as it does for coverage; the costlier tie gets no ticket.
#[test]
fn tied_row_weight_goes_to_cheaper_point() {
    let point = |policy: &str, cost: u64| ValidationPoint {
        policy: policy.to_owned(),
        scores: vec![1.0, 0.0, 0.0, 0.0],
        cost_micros: Some(cost),
        tokens: Some(cost),
    };
    let mut front = ParetoFront::new(ROWS, false).expect("rows > 0");
    for p in [point("cheap", 1), point("dear", 5)] {
        front.insert_retaining(p, |_| true).expect("valid point");
    }
    let weights = front.parent_weights_retaining(|_| false);
    assert_eq!(front.coverage(), vec![4, 0]);
    assert!(weights.iter().all(|&(index, _)| index == 0), "{weights:?}");
}
