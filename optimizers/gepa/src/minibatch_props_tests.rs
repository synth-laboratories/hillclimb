//! GEPA-DEEP: minibatch acceptance is monotone as child rows arrive (an early loss verdict
//! never flips back), and the complete-panel verdict is gepa-ai's: a mutation child needs a
//! strictly higher minibatch sum, a merge child at least the better of both parents'
//! (GEPA-ALIGN ruling 1, gepa-ai core/engine.py `new_sum >= max(parent_sums)`).

use proptest::prelude::*;

use crate::minibatch::minibatch_viable;

fn score() -> impl Strategy<Value = f64> {
    (0u8..=4).prop_map(|s| f64::from(s) / 4.0)
}

/// Row-aligned (parent, partner, child) scores.
fn panel() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, Vec<f64>)> {
    (1usize..8).prop_flat_map(|n| {
        (
            prop::collection::vec(score(), n),
            prop::collection::vec(score(), n),
            prop::collection::vec(score(), n),
        )
    })
}

/// Failing before ruling 1: the merge child beats the parent but not the partner.
#[test]
fn merge_child_below_partner_is_rejected() {
    let (parent, partner, child) = (vec![0.0, 0.0], vec![1.0, 1.0], vec![0.5, 0.5]);
    assert!(!minibatch_viable(true, &parent, &partner, &child));
    assert!(minibatch_viable(true, &parent, &partner, &[1.0, 1.0]));
    // The partner's bound decides as soon as the remaining rows cannot reach it.
    assert!(!minibatch_viable(true, &parent, &partner, &[0.0]));
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1024, ..ProptestConfig::default() })]

    #[test]
    fn acceptance_is_monotone_in_arriving_rows(merge in any::<bool>(), (parent, partner, child) in panel()) {
        let partner = if merge { partner } else { Vec::new() };
        let mut was_viable = true;
        for seen in 0..=child.len() {
            let viable = minibatch_viable(merge, &parent, &partner, &child[..seen]);
            prop_assert!(was_viable || !viable, "verdict flipped back at row {}", seen);
            was_viable = viable;
        }
        let p: f64 = parent.iter().sum();
        let q: f64 = partner.iter().sum();
        let c: f64 = child.iter().sum();
        let full = minibatch_viable(merge, &parent, &partner, &child);
        if merge {
            prop_assert_eq!(full, c + 1e-9 >= p.max(q));
        } else {
            prop_assert_eq!(full, c > p);
        }
    }

    /// Raising one child score never turns an accept into a reject.
    #[test]
    fn acceptance_is_monotone_in_child_scores(merge in any::<bool>(), (parent, partner, child) in panel(),
                                              row in any::<prop::sample::Index>()) {
        let mut better = child.clone();
        let i = row.index(better.len());
        better[i] = 1.0;
        prop_assert!(!minibatch_viable(merge, &parent, &partner, &child)
            || minibatch_viable(merge, &parent, &partner, &better));
    }
}
