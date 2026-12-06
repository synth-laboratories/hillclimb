//! Doc 34 Phase 5b, non-strict and opt-in (`early_reject`): reject a child minibatch at the
//! first row where its loss is provable, and void the rest of its admitted rows. Likewise a
//! child confirmation panel admits whole and voids its tail on a mid-panel rejection.
//!
//! The loss verdict is monotone: `can_improve` (and the merge `minibatch_viable` bound) only
//! falls as rows arrive, so the early decision equals the decision at panel completion. The
//! void hook names only the rejected child's remaining minibatch rows, and `next()` never
//! requests them again because the generation has already ended.

use hillclimb_contracts::EffectIntent;
use hillclimb_opt_shared::fix_break::fix_break;

use crate::{minibatch::minibatch_viable, scores, Decision, GepaController, Panel, Phase};

impl GepaController {
    pub(crate) fn early_reject_enabled(&self) -> bool {
        (self.options.early_reject || self.flash_lanes()) && !self.strict()
    }

    /// After one child-minibatch row lands (panel still incomplete): end the generation as
    /// `MinibatchRejected` once the child provably cannot beat its parent. Returns whether it did.
    pub(crate) fn early_reject_row(&mut self) -> Result<bool, String> {
        if !self.early_reject_enabled() {
            return Ok(false);
        }
        let Phase::Evaluate(evaluation) = &self.phase else {
            return Ok(false);
        };
        if evaluation.panel != Panel::ChildMinibatch
            || evaluation.records.is_empty()
            || evaluation.records.len() >= evaluation.tasks.len()
        {
            return Ok(false);
        }
        let child = scores(&evaluation.records);
        let generation = self.generation()?;
        if child.len() > generation.parent_scores.len()
            || minibatch_viable(
                generation.merge_partner.is_some(),
                &generation.parent_scores,
                &generation.partner_scores,
                &child,
            )
        {
            return Ok(false);
        }
        let generation = self.generation_mut()?;
        generation.deltas = fix_break(&generation.parent_scores[..child.len()], &child)
            .ok_or_else(|| "GEPA early reject has misaligned minibatch scores".to_owned())?;
        generation.child_minibatch_sum = child.iter().sum();
        self.end_generation(Decision::MinibatchRejected)?;
        Ok(true)
    }

    /// Trailing admitted-tail entries that are the just-rejected child's remaining minibatch
    /// rows. Pure in controller state and `tail`, so a replay voids the same effects.
    pub(crate) fn void_rejected_tail(&self, tail: &[EffectIntent]) -> Result<usize, String> {
        if !self.early_reject_enabled() {
            return Ok(0);
        }
        let Some(last) = self.history.last() else {
            return Ok(0);
        };
        // A child that provably cannot be confirmed (`ConfirmationRejected`, decided mid-panel
        // by the monotone confirmation bound) is never evaluated again: void any of its rows.
        let confirmation = last.decision == Decision::ConfirmationRejected;
        if last.decision != Decision::MinibatchRejected && !confirmation {
            return Ok(0);
        }
        let Some(child) = &last.child else {
            return Ok(0);
        };
        if matches!(&self.phase, Phase::Evaluate(e) if &e.policy == child) {
            return Ok(0);
        }
        Ok(tail
            .iter()
            .rev()
            .take_while(|intent| {
                matches!(intent, EffectIntent::Trial(request)
                    if &request.policy_id == child
                        && (confirmation || last.minibatch.contains(&request.task_id)))
            })
            .count())
    }
}
