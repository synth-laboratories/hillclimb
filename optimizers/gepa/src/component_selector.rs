//! Pluggable component selection and epoch-shuffled minibatch sampling for GEPA.

use serde::{Deserialize, Serialize};

/// Strategy for choosing which prompt components a reflective turn may edit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentSelector {
    /// Rotate through configured prompt levers one at a time per parent lineage.
    #[default]
    RoundRobin,
    /// Expose all configured prompt levers together in each reflective turn.
    All,
}

impl ComponentSelector {
    /// Select the active levers for this generation and advance `cursor` when applicable.
    ///
    /// # Errors
    ///
    /// Returns an error if `levers` is empty.
    pub fn select_levers(
        self,
        levers: &[String],
        cursor: &mut usize,
    ) -> Result<Vec<String>, String> {
        if levers.is_empty() {
            return Err("ComponentSelector requires at least one lever".to_owned());
        }
        match self {
            Self::RoundRobin => {
                let index = *cursor % levers.len();
                *cursor = cursor.wrapping_add(1);
                Ok(vec![levers[index].clone()])
            }
            Self::All => {
                *cursor = cursor.wrapping_add(1);
                Ok(levers.to_vec())
            }
        }
    }
}

/// Minibatch sampling strategy for non-strict GEPA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MinibatchSamplerMode {
    /// Unseen-first, then imperfect, then mastered training rows.
    #[default]
    Adaptive,
    /// Deterministic epoch-shuffled batches padded to a multiple of minibatch size (`gepa-ai`).
    EpochShuffled,
}

/// Deterministic epoch-shuffled minibatch sampler matching upstream `gepa-ai` semantics,
/// with fully serializable SplitMix64 state for exact checkpoint/resume determinism.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochShuffledSampler {
    rng_state: u64,
    #[serde(default)]
    epoch: Vec<String>,
    #[serde(default)]
    cursor: usize,
    #[serde(default)]
    epoch_number: u64,
}

impl EpochShuffledSampler {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            rng_state: seed,
            epoch: Vec::new(),
            cursor: 0,
            epoch_number: 0,
        }
    }

    #[must_use]
    pub const fn epoch_number(&self) -> u64 {
        self.epoch_number
    }

    /// Return the next `size` task IDs from the current shuffled epoch, starting a new
    /// Fisher-Yates shuffled and padded epoch whenever the current epoch is exhausted.
    ///
    /// # Errors
    ///
    /// Returns an error if `tasks` is empty or `size == 0`.
    pub fn next_batch(&mut self, tasks: &[String], size: usize) -> Result<Vec<String>, String> {
        if tasks.is_empty() || size == 0 {
            return Err("EpochShuffledSampler requires nonempty tasks and positive size".to_owned());
        }
        let effective_size = size.min(tasks.len());
        if self.epoch.is_empty() || self.cursor + effective_size > self.epoch.len() {
            self.start_new_epoch(tasks, effective_size)?;
        }
        let end = self.cursor + effective_size;
        let batch = self
            .epoch
            .get(self.cursor..end)
            .ok_or_else(|| "EpochShuffledSampler cursor out of bounds".to_owned())?
            .to_vec();
        self.cursor = end;
        Ok(batch)
    }

    fn start_new_epoch(&mut self, tasks: &[String], size: usize) -> Result<(), String> {
        let mut shuffled = tasks.to_vec();
        for index in (1..shuffled.len()).rev() {
            let selected = splitmix_below(&mut self.rng_state, index + 1)?;
            shuffled.swap(index, selected);
        }
        let batches = shuffled.len().div_ceil(size);
        let target_len = batches.saturating_mul(size);
        let padding = target_len.saturating_sub(shuffled.len());
        if padding > 0 {
            // Pad using the reversed tail so least-recently-seen IDs balance the final batch.
            let tail: Vec<String> = shuffled.iter().rev().take(padding).cloned().collect();
            shuffled.extend(tail);
        }
        self.epoch = shuffled;
        self.cursor = 0;
        self.epoch_number = self.epoch_number.saturating_add(1);
        Ok(())
    }
}

fn splitmix_below(state: &mut u64, bound: usize) -> Result<usize, String> {
    if bound == 0 {
        return Err("EpochShuffledSampler requires a positive random bound".to_owned());
    }
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mixed = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    Ok((((mixed ^ (mixed >> 31)) as u128 * bound as u128) >> 64) as usize)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn component_selector_round_robin_and_all_behave_deterministically() -> Result<(), String> {
        let levers = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let mut cursor = 0usize;
        assert_eq!(
            ComponentSelector::RoundRobin.select_levers(&levers, &mut cursor)?,
            vec!["a"]
        );
        assert_eq!(
            ComponentSelector::RoundRobin.select_levers(&levers, &mut cursor)?,
            vec!["b"]
        );
        assert_eq!(
            ComponentSelector::RoundRobin.select_levers(&levers, &mut cursor)?,
            vec!["c"]
        );
        assert_eq!(
            ComponentSelector::RoundRobin.select_levers(&levers, &mut cursor)?,
            vec!["a"]
        );
        assert_eq!(
            ComponentSelector::All.select_levers(&levers, &mut cursor)?,
            vec!["a", "b", "c"]
        );
        assert!(ComponentSelector::RoundRobin
            .select_levers(&[], &mut cursor)
            .is_err());
        Ok(())
    }

    #[test]
    fn epoch_shuffled_sampler_covers_every_row_and_roundtrips_checkpoints() -> Result<(), String> {
        let tasks: Vec<String> = (0..5).map(|i| format!("train-{i}")).collect();
        let mut sampler_a = EpochShuffledSampler::new(42);
        let mut sampler_b = EpochShuffledSampler::new(42);

        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            let batch_a = sampler_a.next_batch(&tasks, 2)?;
            let serialized = serde_json::to_vec(&sampler_b).map_err(|e| e.to_string())?;
            sampler_b = serde_json::from_slice(&serialized).map_err(|e| e.to_string())?;
            let batch_b = sampler_b.next_batch(&tasks, 2)?;
            assert_eq!(batch_a, batch_b);
            assert_eq!(batch_a.len(), 2);
            seen.extend(batch_a);
        }
        assert_eq!(seen.len(), 5);
        assert_eq!(sampler_a.epoch_number(), 1);
        let _next_epoch = sampler_a.next_batch(&tasks, 2)?;
        assert_eq!(sampler_a.epoch_number(), 2);
        Ok(())
    }
}
