//! Objectives over validation rows (doc 34, Phase 4; Decision 3).
//!
//! Three levels, all on the non-strict path:
//! 1. **Per-row cost tie-break** ([`ObjectiveMode::CostTieBreak`], the default once objectives
//!    are on). On one validation row, A beats B when A's reward is higher, or the rewards are
//!    equal and A's cost is lower (tokens decide when cost is equal or unmetered for both). An
//!    unknown cost (`None`) earns no tie-break advantage, and a known cost does not beat an
//!    unknown one either: unknown measurements prove nothing. Leader cover is otherwise unchanged,
//!    so a cheaper equal-reward candidate replaces the seed only on the rows where they tie.
//! 2. **Cost ceiling** ([`CostCeiling`]): a hard feasibility check named after the doc 33 limits
//!    (`cost_usd_max`, `tokens_max`). It applies to a candidate's validation panel spend. A set
//!    ceiling with unknown spend fails closed ([`CeilingBreach::Unmetered`]).
//! 3. **Full multi-objective front** ([`ObjectiveMode::FullFront`], opt-in): Pareto dominance over
//!    (every row reward, total cost, total tokens). Candidates whose mean reward is below
//!    `reward_floor` never enter, so the seed and cheap, weak candidates cannot squat on it.
//!
//! Row scores follow gepa-ai: one scalar per row from one evaluation, no noise margin.
//!
//! Integration points (serial step, not wired yet):
//! - `GepaOptions` gains `objectives: ObjectivesConfig` (serde default: `reward_only`, no ceiling).
//! - `frontier.rs::update_frontier` builds [`CandidateRows`] from `evaluation.records` (reward,
//!   `WireCost::Known` → `Some`, tokens) instead of summing cost and tokens per candidate.
//! - Parent weights under `CostTieBreak` come from [`row_leaders`]; `FullFront` replaces the
//!   archive's retention rule with [`full_front`]. A [`CostCeiling`] breach rejects the child
//!   before it is archived (Decision `FrontierRejected`).

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::selectors::CandidateId;

/// One validation row's outcome for one candidate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowOutcome {
    pub reward: f64,
    #[serde(default)]
    pub cost_micros: Option<u64>,
    #[serde(default)]
    pub tokens: Option<u64>,
}

/// A candidate's outcomes on every validation row, in validation order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateRows {
    pub id: CandidateId,
    pub rows: Vec<RowOutcome>,
}

impl CandidateRows {
    #[must_use]
    pub fn mean_reward(&self) -> f64 {
        if self.rows.is_empty() {
            return 0.0;
        }
        self.rows.iter().map(|row| row.reward).sum::<f64>() / self.rows.len() as f64
    }

    /// Total cost; `None` when any row is unmetered.
    #[must_use]
    pub fn total_cost_micros(&self) -> Option<u64> {
        self.rows
            .iter()
            .try_fold(0u64, |sum, row| sum.checked_add(row.cost_micros?))
    }

    /// Total tokens; `None` when any row is unmetered.
    #[must_use]
    pub fn total_tokens(&self) -> Option<u64> {
        self.rows
            .iter()
            .try_fold(0u64, |sum, row| sum.checked_add(row.tokens?))
    }
}

/// How rows and candidates are compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveMode {
    /// gepa-ai: reward only; equal rewards tie.
    #[default]
    RewardOnly,
    /// Level 1: reward, then lower cost (then tokens) on equal reward.
    CostTieBreak,
    /// Level 3: full front over (row rewards, cost, tokens) above a mean reward floor.
    FullFront { reward_floor: f64 },
}

/// Level 2: hard spend ceiling over a candidate's validation panel (doc 33 limit names).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CostCeiling {
    pub cost_usd_max: Option<f64>,
    pub tokens_max: Option<u64>,
}

/// Objective settings. Defaults keep today's behaviour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ObjectivesConfig {
    pub mode: ObjectiveMode,
    pub ceiling: CostCeiling,
}

/// Why a candidate breaks the ceiling.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "breach")]
pub enum CeilingBreach {
    Cost { spent_micros: u64, max_micros: u64 },
    Tokens { spent: u64, max: u64 },
    /// A ceiling is set but some row has no measurement, so compliance cannot be shown.
    Unmetered { limit: String },
}

impl CostCeiling {
    fn max_micros(&self) -> Option<u64> {
        // f64 → u64 saturates; negative ceilings clamp to zero.
        self.cost_usd_max.map(|usd| (usd * 1_000_000.0).floor().max(0.0) as u64)
    }

    /// Hard constraint check for one candidate's validation panel.
    pub fn check(&self, candidate: &CandidateRows) -> Result<(), CeilingBreach> {
        if let Some(max_micros) = self.max_micros() {
            let spent_micros = candidate.total_cost_micros().ok_or(CeilingBreach::Unmetered {
                limit: "cost_usd_max".to_owned(),
            })?;
            if spent_micros > max_micros {
                return Err(CeilingBreach::Cost { spent_micros, max_micros });
            }
        }
        if let Some(max) = self.tokens_max {
            let spent = candidate.total_tokens().ok_or(CeilingBreach::Unmetered {
                limit: "tokens_max".to_owned(),
            })?;
            if spent > max {
                return Err(CeilingBreach::Tokens { spent, max });
            }
        }
        Ok(())
    }
}

/// Lower usage wins only when both sides are measured. Cost decides first; tokens decide when
/// cost is equal, or when neither side has a cost. One-sided unknown cost decides nothing.
fn usage_order(left: &RowOutcome, right: &RowOutcome) -> Ordering {
    let tokens = || match (left.tokens, right.tokens) {
        (Some(a), Some(b)) => a.cmp(&b),
        _ => Ordering::Equal,
    };
    match (left.cost_micros, right.cost_micros) {
        (Some(a), Some(b)) => a.cmp(&b).then_with(tokens),
        (None, None) => tokens(),
        _ => Ordering::Equal,
    }
}

/// Level 1 row comparison: does `left` beat `right` on this row under `mode`?
#[must_use]
pub fn row_beats(mode: ObjectiveMode, left: &RowOutcome, right: &RowOutcome) -> bool {
    match left.reward.total_cmp(&right.reward) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match mode {
            ObjectiveMode::RewardOnly => false,
            ObjectiveMode::CostTieBreak | ObjectiveMode::FullFront { .. } => {
                usage_order(left, right) == Ordering::Less
            }
        },
    }
}

fn check_shapes(candidates: &[CandidateRows]) -> Result<usize, String> {
    let rows = candidates.first().map_or(0, |candidate| candidate.rows.len());
    if candidates.iter().any(|candidate| candidate.rows.len() != rows) {
        return Err("objective candidates must share one validation panel".to_owned());
    }
    Ok(rows)
}

/// Per row, the candidates no other candidate beats (indices into `candidates`).
pub fn row_leaders(mode: ObjectiveMode, candidates: &[CandidateRows]) -> Result<Vec<Vec<usize>>, String> {
    let rows = check_shapes(candidates)?;
    Ok((0..rows)
        .map(|row| {
            (0..candidates.len())
                .filter(|&index| {
                    candidates
                        .iter()
                        .all(|other| !row_beats(mode, &other.rows[row], &candidates[index].rows[row]))
                })
                .collect()
        })
        .collect())
}

/// Rows each candidate leads or ties (the coverage leader cover weights from).
pub fn coverage(mode: ObjectiveMode, candidates: &[CandidateRows]) -> Result<Vec<usize>, String> {
    let mut counts = vec![0usize; candidates.len()];
    for leaders in row_leaders(mode, candidates)? {
        for index in leaders {
            counts[index] += 1;
        }
    }
    Ok(counts)
}

/// Level 3 dominance: `left` is at least as good on every row reward, on cost and on tokens,
/// and strictly better somewhere. Unknown usage counts as worst, so it never dominates a known one.
fn dominates(left: &CandidateRows, right: &CandidateRows) -> bool {
    let usage = |value: Option<u64>| value.unwrap_or(u64::MAX);
    let mut strict = false;
    for (a, b) in left.rows.iter().zip(&right.rows) {
        match a.reward.total_cmp(&b.reward) {
            Ordering::Less => return false,
            Ordering::Greater => strict = true,
            Ordering::Equal => {}
        }
    }
    for (a, b) in [
        (usage(left.total_cost_micros()), usage(right.total_cost_micros())),
        (usage(left.total_tokens()), usage(right.total_tokens())),
    ] {
        match a.cmp(&b) {
            Ordering::Greater => return false,
            Ordering::Less => strict = true,
            Ordering::Equal => {}
        }
    }
    strict
}

/// Level 3: indices of candidates on the full front. Candidates below `reward_floor` (mean row
/// reward) never enter and do not dominate others.
pub fn full_front(candidates: &[CandidateRows], reward_floor: f64) -> Result<Vec<usize>, String> {
    check_shapes(candidates)?;
    if !reward_floor.is_finite() {
        return Err("full front reward_floor must be finite".to_owned());
    }
    let eligible: Vec<usize> = (0..candidates.len())
        .filter(|&index| candidates[index].mean_reward() >= reward_floor)
        .collect();
    Ok(eligible
        .iter()
        .copied()
        .filter(|&index| {
            !eligible
                .iter()
                .any(|&other| other != index && dominates(&candidates[other], &candidates[index]))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(reward: f64, cost: Option<u64>, tokens: Option<u64>) -> RowOutcome {
        RowOutcome { reward, cost_micros: cost, tokens }
    }

    fn rows(id: &str, values: &[(f64, Option<u64>)]) -> CandidateRows {
        CandidateRows {
            id: id.to_owned(),
            rows: values.iter().map(|&(reward, cost)| row(reward, cost, Some(100))).collect(),
        }
    }

    #[test]
    fn cheaper_equal_reward_replaces_seed_on_exactly_the_tied_rows() -> Result<(), String> {
        let seed = rows("seed", &[(1.0, Some(10)), (0.0, Some(10)), (1.0, Some(10)), (0.5, Some(10))]);
        let cheap = rows("cheap", &[(1.0, Some(4)), (0.0, Some(4)), (0.0, Some(4)), (0.5, Some(4))]);
        let candidates = [seed, cheap];
        let leaders = row_leaders(ObjectiveMode::CostTieBreak, &candidates)?;
        // Rows 0, 1 and 3 tie on reward: the cheaper candidate replaces the seed there only.
        assert_eq!(leaders, vec![vec![1], vec![1], vec![0], vec![1]]);
        assert_eq!(coverage(ObjectiveMode::CostTieBreak, &candidates)?, vec![1, 3]);
        // Reward only (gepa-ai): ties keep both.
        let reward_only = row_leaders(ObjectiveMode::RewardOnly, &candidates)?;
        assert_eq!(reward_only, vec![vec![0, 1], vec![0, 1], vec![0], vec![0, 1]]);
        Ok(())
    }

    #[test]
    fn unknown_cost_gains_nothing_from_the_tie_break() -> Result<(), String> {
        let seed = CandidateRows { id: "seed".into(), rows: vec![row(1.0, Some(10), Some(500))] };
        let unknown = CandidateRows { id: "unknown".into(), rows: vec![row(1.0, None, Some(1))] };
        let candidates = [seed, unknown];
        let mode = ObjectiveMode::CostTieBreak;
        assert!(!row_beats(mode, &candidates[1].rows[0], &candidates[0].rows[0]));
        assert!(!row_beats(mode, &candidates[0].rows[0], &candidates[1].rows[0]));
        assert_eq!(row_leaders(mode, &candidates)?, vec![vec![0, 1]]);
        // A higher reward still wins regardless of cost.
        assert!(row_beats(mode, &row(1.0, None, None), &row(0.5, Some(1), Some(1))));
        // Unmetered on both sides: tokens decide.
        assert!(row_beats(mode, &row(1.0, None, Some(1)), &row(1.0, None, Some(2))));
        Ok(())
    }

    #[test]
    fn candidates_below_the_reward_floor_stay_off_the_full_front() -> Result<(), String> {
        let seed = rows("seed", &[(0.2, Some(1)), (0.2, Some(1))]);
        let strong = rows("strong", &[(1.0, Some(50)), (0.8, Some(50))]);
        let lean = rows("lean", &[(0.8, Some(10)), (0.8, Some(10))]);
        let weak = rows("weak", &[(0.0, Some(0)), (0.4, Some(0))]);
        let dominated = rows("dominated", &[(0.8, Some(60)), (0.8, Some(60))]);
        let candidates = [seed, strong, lean, weak, dominated];
        // No floor: seed and weak survive on cost alone.
        assert_eq!(full_front(&candidates, 0.0)?, vec![0, 1, 2, 3]);
        // Floor 0.5: seed and weak are excluded; dominated stays dominated.
        assert_eq!(full_front(&candidates, 0.5)?, vec![1, 2]);
        Ok(())
    }

    #[test]
    fn cost_ceiling_is_a_hard_constraint() {
        let spent = rows("a", &[(1.0, Some(600_000)), (1.0, Some(600_000))]);
        let ceiling = CostCeiling { cost_usd_max: Some(1.0), tokens_max: None };
        assert_eq!(
            ceiling.check(&spent),
            Err(CeilingBreach::Cost { spent_micros: 1_200_000, max_micros: 1_000_000 })
        );
        let unmetered = rows("b", &[(1.0, None)]);
        assert!(matches!(ceiling.check(&unmetered), Err(CeilingBreach::Unmetered { .. })));
        let tokens = CostCeiling { cost_usd_max: Some(2.0), tokens_max: Some(150) };
        assert_eq!(tokens.check(&spent), Err(CeilingBreach::Tokens { spent: 200, max: 150 }));
        assert_eq!(CostCeiling::default().check(&unmetered), Ok(()));
    }

    #[test]
    fn config_defaults_keep_reward_only() -> Result<(), String> {
        let config: ObjectivesConfig = serde_json::from_str("{}").map_err(|e| e.to_string())?;
        assert_eq!(config, ObjectivesConfig::default());
        let config: ObjectivesConfig =
            serde_json::from_str(r#"{"mode":{"full_front":{"reward_floor":0.5}}}"#).map_err(|e| e.to_string())?;
        assert_eq!(config.mode, ObjectiveMode::FullFront { reward_floor: 0.5 });
        Ok(())
    }
}
