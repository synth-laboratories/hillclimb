//! Parent selectors for the non-strict GEPA path (doc 34, Phase 4).
//!
//! `LeaderCover` is today's default: it wraps `ParetoFront::parent_weights_retaining`, the
//! leader cover that `frontier.rs::select_effective_parent_weights` uses before it applies the
//! saturation and diversity overrides. The other selectors port the public `synth_gepa` crate
//! (`select_proposer_parent_candidate`): `pareto_weighted`, `uniform_pareto`, `random`,
//! `current_best`, `top_k_pareto` and `epsilon_greedy`. Draws use the controller's bounded
//! integer RNG (`PythonRandom`, or the controller `Sampler` through [`BoundedRng`]) instead of
//! the public crate's hash buckets, so every selection is reproducible from the run seed.
//!
//! Integration points (serial step, not wired yet):
//! - `GepaOptions` gains `parent_selector: ParentSelector` (serde default `leader_cover`).
//! - Strict mode never consults this module; `strict_parent_weights` stays as is.
//! - `minibatch.rs` (parent draw near `select_effective_parent_weights`) calls
//!   [`ParentSelector::select`] with an [`ArchiveView`] over `self.frontier`, every evaluated
//!   point the controller keeps, and `self.locked` plus the seed as `pinned`. For
//!   `LeaderCover` the controller keeps its saturation logic and may call
//!   [`ParentSelector::weights`] instead, then draw as it does today.

use std::collections::BTreeSet;

use hillclimb_opt_shared::pareto::{ParetoFront, ValidationPoint};
use serde::{Deserialize, Serialize};

use crate::python_random::PythonRandom;

/// A candidate is identified by its policy id.
pub type CandidateId = String;

/// A bounded integer source: `below(n)` returns a value in `0..n`.
pub trait BoundedRng {
    fn below(&mut self, bound: usize) -> Result<usize, String>;
}

impl BoundedRng for PythonRandom {
    fn below(&mut self, bound: usize) -> Result<usize, String> {
        PythonRandom::below(self, bound)
    }
}

/// Resolution of the epsilon draw; a fraction is `below(EPSILON_RESOLUTION) / EPSILON_RESOLUTION`.
const EPSILON_RESOLUTION: usize = 1 << 30;

const fn default_top_k() -> usize {
    3
}

const fn default_epsilon() -> f64 {
    0.1
}

/// Parent selection strategy. Serialized as snake_case; parameterized variants take a table,
/// for example `{"top_k_pareto": {"k": 3}}` or `{"epsilon_greedy": {"epsilon": 0.1}}`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParentSelector {
    /// Today's default: leader cover over the validation rows, pinned policies retained.
    #[default]
    LeaderCover,
    /// Frontier members weighted by the rows they lead or tie (at least 1).
    ParetoWeighted,
    /// Frontier members, uniform.
    UniformPareto,
    /// Every evaluated candidate, uniform.
    Random,
    /// The best mean validation score; ties go to the latest candidate.
    CurrentBest,
    /// The `k` frontier members with the most led rows (ties by id), uniform.
    TopKPareto {
        #[serde(default = "default_top_k")]
        k: usize,
    },
    /// With probability `epsilon` a uniform draw over every candidate, else `current_best`.
    EpsilonGreedy {
        #[serde(default = "default_epsilon")]
        epsilon: f64,
    },
}

/// Read-only view of the archive a selector draws from.
#[derive(Clone, Copy, Debug)]
pub struct ArchiveView<'a> {
    /// The validation frontier (leaders per row).
    pub front: &'a ParetoFront<CandidateId>,
    /// Every evaluated candidate in archive (insertion) order. When empty, the frontier points
    /// stand in for the archive.
    pub archive: &'a [ValidationPoint<CandidateId>],
    /// Policies the controller retains regardless of coverage (locked policies, the seed).
    pub pinned: &'a BTreeSet<CandidateId>,
}

impl<'a> ArchiveView<'a> {
    fn all(&self) -> &'a [ValidationPoint<CandidateId>] {
        if self.archive.is_empty() {
            self.front.points()
        } else {
            self.archive
        }
    }

    /// Frontier members (coverage > 0) with their led-row counts, sorted by candidate id.
    fn members(&self) -> Vec<(CandidateId, usize)> {
        let mut members: Vec<(CandidateId, usize)> = self
            .front
            .points()
            .iter()
            .zip(self.front.coverage())
            .filter(|(_, wins)| *wins > 0)
            .map(|(point, wins)| (point.policy.clone(), wins))
            .collect();
        members.sort_by(|left, right| left.0.cmp(&right.0));
        members
    }

    /// Highest mean score over every evaluated candidate; ties go to the latest.
    fn current_best(&self) -> Option<CandidateId> {
        let mut best: Option<(&ValidationPoint<CandidateId>, f64)> = None;
        for point in self.all() {
            let mean = mean_score(point);
            if best.is_none_or(|(_, incumbent)| mean >= incumbent) {
                best = Some((point, mean));
            }
        }
        best.map(|(point, _)| point.policy.clone())
    }
}

fn mean_score(point: &ValidationPoint<CandidateId>) -> f64 {
    if point.scores.is_empty() {
        0.0
    } else {
        point.score_sum() / point.scores.len() as f64
    }
}

/// Draw one entry from `(id, weight)` tickets: `ticket = below(total)`, cumulative scan.
/// This is the same ticket rule `minibatch.rs` uses for the leader-cover draw.
pub(crate) fn weighted_draw<T: Clone>(
    weights: &[(T, usize)],
    rng: &mut impl BoundedRng,
) -> Result<T, String> {
    let total = weights
        .iter()
        .try_fold(0usize, |sum, (_, weight)| sum.checked_add(*weight))
        .ok_or("GEPA selector weights overflow")?;
    if total == 0 {
        return Err("GEPA selector has no positive weight to draw from".to_owned());
    }
    let ticket = rng.below(total)?;
    let mut end = 0usize;
    weights
        .iter()
        .find_map(|(item, weight)| {
            end += weight;
            (ticket < end).then(|| item.clone())
        })
        .ok_or_else(|| "GEPA selector ticket fell outside its weights".to_owned())
}

impl ParentSelector {
    /// Validate parameters before a run starts.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::TopKPareto { k } if *k == 0 => {
                Err("parent selector top_k_pareto needs k >= 1".to_owned())
            }
            Self::EpsilonGreedy { epsilon } if !(0.0..=1.0).contains(epsilon) => {
                Err("parent selector epsilon_greedy needs epsilon in [0, 1]".to_owned())
            }
            _ => Ok(()),
        }
    }

    /// The ticket table the selector draws from, before any draw. `EpsilonGreedy` consumes one
    /// draw from `rng` to decide explore versus exploit; every other selector is pure here.
    pub fn weights(
        &self,
        view: &ArchiveView<'_>,
        rng: &mut impl BoundedRng,
    ) -> Result<Vec<(CandidateId, usize)>, String> {
        self.validate()?;
        let uniform_all = || -> Vec<(CandidateId, usize)> {
            view.all().iter().map(|point| (point.policy.clone(), 1)).collect()
        };
        let best = || -> Result<Vec<(CandidateId, usize)>, String> {
            view.current_best()
                .map(|id| vec![(id, 1)])
                .ok_or_else(|| "GEPA archive is empty".to_owned())
        };
        let weights = match self {
            Self::LeaderCover => {
                let points = view.front.points();
                view.front
                    .parent_weights_retaining(|policy| view.pinned.contains(policy))
                    .into_iter()
                    .map(|(index, weight)| (points[index].policy.clone(), weight))
                    .collect()
            }
            Self::ParetoWeighted => view
                .members()
                .into_iter()
                .map(|(id, wins)| (id, wins.max(1)))
                .collect(),
            Self::UniformPareto => view.members().into_iter().map(|(id, _)| (id, 1)).collect(),
            Self::Random => uniform_all(),
            Self::CurrentBest => best()?,
            Self::TopKPareto { k } => {
                let mut members = view.members();
                members.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
                members.truncate(*k);
                members.sort_by(|left, right| left.0.cmp(&right.0));
                members.into_iter().map(|(id, _)| (id, 1)).collect()
            }
            Self::EpsilonGreedy { epsilon } => {
                let fraction = rng.below(EPSILON_RESOLUTION)? as f64 / EPSILON_RESOLUTION as f64;
                if fraction < *epsilon {
                    uniform_all()
                } else {
                    best()?
                }
            }
        };
        Ok(weights)
    }

    /// Select one parent. Pure apart from the draws taken from `rng`.
    pub fn select(
        &self,
        view: &ArchiveView<'_>,
        rng: &mut impl BoundedRng,
    ) -> Result<CandidateId, String> {
        let weights = self.weights(view, rng)?;
        if let [(only, _)] = weights.as_slice() {
            return Ok(only.clone());
        }
        weighted_draw(&weights, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scripted RNG: returns queued values, checking each is in range.
    struct Script(Vec<usize>);

    impl BoundedRng for Script {
        fn below(&mut self, bound: usize) -> Result<usize, String> {
            let value = if self.0.is_empty() {
                return Err("script exhausted".to_owned());
            } else {
                self.0.remove(0)
            };
            if value < bound {
                Ok(value)
            } else {
                Err(format!("scripted {value} out of 0..{bound}"))
            }
        }
    }

    fn point(id: &str, scores: &[f64]) -> ValidationPoint<CandidateId> {
        ValidationPoint {
            policy: id.to_owned(),
            scores: scores.to_vec(),
            cost_micros: None,
            tokens: None,
        }
    }

    /// Archive: seed [0,0,0,1] (pinned), a [1,1,0,0], b [0,1,1,0], c [1,1,1,0], d [1,0,0,1],
    /// e [0,0,0,0]. Ties keep a, b and d on the instance-wise front (coverage a2 b2 c3 d2
    /// seed1); e leads no row and is evicted, so only the archive holds it.
    fn fixture() -> Result<(ParetoFront<CandidateId>, Vec<ValidationPoint<CandidateId>>), String> {
        let archive = vec![
            point("seed", &[0.0, 0.0, 0.0, 1.0]),
            point("a", &[1.0, 1.0, 0.0, 0.0]),
            point("b", &[0.0, 1.0, 1.0, 0.0]),
            point("c", &[1.0, 1.0, 1.0, 0.0]),
            point("d", &[1.0, 0.0, 0.0, 1.0]),
            point("e", &[0.0, 0.0, 0.0, 0.0]),
        ];
        let mut front = ParetoFront::new(4, false)?;
        for entry in &archive {
            front.insert_retaining(entry.clone(), |policy| policy == "seed")?;
        }
        Ok((front, archive))
    }

    fn with_view<T>(run: impl FnOnce(&ArchiveView<'_>) -> Result<T, String>) -> Result<T, String> {
        let (front, archive) = fixture()?;
        let pinned: BTreeSet<CandidateId> = ["seed".to_owned()].into();
        let view = ArchiveView { front: &front, archive: &archive, pinned: &pinned };
        run(&view)
    }

    fn ids(weights: &[(CandidateId, usize)]) -> Vec<(&str, usize)> {
        weights.iter().map(|(id, weight)| (id.as_str(), *weight)).collect()
    }

    #[test]
    fn serde_names_are_snake_case_with_defaults() -> Result<(), String> {
        let parse = |text: &str| serde_json::from_str::<ParentSelector>(text).map_err(|e| e.to_string());
        assert_eq!(parse("\"leader_cover\"")?, ParentSelector::LeaderCover);
        assert_eq!(parse("\"uniform_pareto\"")?, ParentSelector::UniformPareto);
        assert_eq!(parse("{\"top_k_pareto\":{}}")?, ParentSelector::TopKPareto { k: 3 });
        assert_eq!(
            parse("{\"epsilon_greedy\":{\"epsilon\":0.25}}")?,
            ParentSelector::EpsilonGreedy { epsilon: 0.25 }
        );
        assert_eq!(ParentSelector::default(), ParentSelector::LeaderCover);
        assert!(ParentSelector::TopKPareto { k: 0 }.validate().is_err());
        Ok(())
    }

    #[test]
    fn leader_cover_matches_front_parent_weights() -> Result<(), String> {
        with_view(|view| {
            let weights = ParentSelector::LeaderCover.weights(view, &mut Script(vec![]))?;
            // Cover pruning drops a, d and b (each only ties); the pinned seed keeps row 3.
            assert_eq!(ids(&weights), vec![("c", 3), ("seed", 1)]);
            assert_eq!(ParentSelector::LeaderCover.select(view, &mut Script(vec![2]))?, "c");
            assert_eq!(ParentSelector::LeaderCover.select(view, &mut Script(vec![3]))?, "seed");
            let pick = ParentSelector::LeaderCover.select(view, &mut PythonRandom::new(7))?;
            let again = ParentSelector::LeaderCover.select(view, &mut PythonRandom::new(7))?;
            assert_eq!(pick, again);
            Ok(())
        })
    }

    #[test]
    fn pareto_weighted_uses_led_rows_sorted_by_id() -> Result<(), String> {
        with_view(|view| {
            let weights = ParentSelector::ParetoWeighted.weights(view, &mut Script(vec![]))?;
            assert_eq!(ids(&weights), vec![("a", 2), ("b", 2), ("c", 3), ("d", 2), ("seed", 1)]);
            assert_eq!(ParentSelector::ParetoWeighted.select(view, &mut Script(vec![4]))?, "c");
            assert_eq!(ParentSelector::ParetoWeighted.select(view, &mut Script(vec![7]))?, "d");
            assert_eq!(ParentSelector::ParetoWeighted.select(view, &mut Script(vec![9]))?, "seed");
            Ok(())
        })
    }

    #[test]
    fn uniform_pareto_gives_each_member_one_ticket() -> Result<(), String> {
        with_view(|view| {
            let weights = ParentSelector::UniformPareto.weights(view, &mut Script(vec![]))?;
            assert_eq!(weights.len(), 5);
            assert!(weights.iter().all(|(id, weight)| *weight == 1 && id != "e"));
            assert_eq!(ParentSelector::UniformPareto.select(view, &mut Script(vec![1]))?, "b");
            Ok(())
        })
    }

    #[test]
    fn random_draws_over_the_whole_archive() -> Result<(), String> {
        with_view(|view| {
            let weights = ParentSelector::Random.weights(view, &mut Script(vec![]))?;
            assert_eq!(weights.len(), 6);
            // Index 5 of the archive is "e", which is off the front.
            assert_eq!(ParentSelector::Random.select(view, &mut Script(vec![5]))?, "e");
            Ok(())
        })
    }

    #[test]
    fn current_best_takes_the_latest_best_mean() -> Result<(), String> {
        with_view(|view| {
            // c has 3/4; nothing else ties it.
            assert_eq!(ParentSelector::CurrentBest.select(view, &mut Script(vec![]))?, "c");
            Ok(())
        })?;
        let mut front = ParetoFront::new(2, false)?;
        let archive = vec![point("x", &[1.0, 0.0]), point("y", &[0.0, 1.0])];
        for entry in &archive {
            front.insert(entry.clone())?;
        }
        let pinned = BTreeSet::new();
        let view = ArchiveView { front: &front, archive: &archive, pinned: &pinned };
        assert_eq!(ParentSelector::CurrentBest.select(&view, &mut Script(vec![]))?, "y");
        Ok(())
    }

    #[test]
    fn top_k_pareto_keeps_the_k_most_leading_members() -> Result<(), String> {
        with_view(|view| {
            let selector = ParentSelector::TopKPareto { k: 2 };
            let weights = selector.weights(view, &mut Script(vec![]))?;
            // Wins: c3 then a2 (a < b < d by id among the 2-row leaders).
            assert_eq!(ids(&weights), vec![("a", 1), ("c", 1)]);
            assert_eq!(selector.select(view, &mut Script(vec![1]))?, "c");
            Ok(())
        })
    }

    #[test]
    fn epsilon_greedy_explores_below_epsilon_and_exploits_otherwise() -> Result<(), String> {
        with_view(|view| {
            let selector = ParentSelector::EpsilonGreedy { epsilon: 0.5 };
            // Fraction 0.25 < 0.5: explore uniformly over the archive; ticket 2 is "b".
            let explore = selector.select(view, &mut Script(vec![EPSILON_RESOLUTION / 4, 2]))?;
            assert_eq!(explore, "b");
            // Fraction 0.75 >= 0.5: exploit current best.
            let exploit = selector.select(view, &mut Script(vec![3 * EPSILON_RESOLUTION / 4]))?;
            assert_eq!(exploit, "c");
            let first = selector.select(view, &mut PythonRandom::new(2026))?;
            assert_eq!(first, selector.select(view, &mut PythonRandom::new(2026))?);
            Ok(())
        })
    }
}
