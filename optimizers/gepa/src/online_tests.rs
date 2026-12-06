//! Online changes are refused while a fan-out round is collecting and allowed between rounds.

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, RoleTurnReceipt, SearchConfig, TrialRecord, WireCost,
};
use serde_json::json;

use super::FanoutRefusal;
use crate::{synthetic_role, GepaController};

fn controller() -> Result<GepaController, String> {
    GepaController::new(SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..5).map(|index| format!("train-{index}")).collect(),
        validation: (0..3).map(|index| format!("validation-{index}")).collect(),
        final_test: vec![],
        iterations: 6,
        minibatch: 2,
        options: json!({"reflector": "direct_reflector", "proposal_fanout": 4}),
    })
}

/// Steps trials until the first fan-out round is offered (between rounds).
fn at_round_start(controller: &mut GepaController) -> Result<Vec<EffectIntent>, String> {
    for _ in 0..256 {
        match controller.next()? {
            EffectIntent::Trial(request) => controller.apply(Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{}", request.policy_id, request.task_id),
                request,
                score: 0.0,
                trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                cost: WireCost::Known(0),
                tokens: 1,
            }))?,
            EffectIntent::RoleTurn(_) => return controller.role_batch(16),
            other => return Err(format!("unexpected intent before the round: {other:?}")),
        }
    }
    Err("no fan-out round offered".into())
}

fn set_minibatch(size: usize) -> serde_json::Value {
    json!({"gepa_set_minibatch": {"size": size}})
}

#[test]
fn online_resizes_refused_while_round_collects_and_allowed_between_rounds() -> Result<(), String> {
    let mut idle = controller()?;
    let batch = at_round_start(&mut idle)?;
    assert_eq!(batch.len(), 4);
    let mut collecting = idle.clone();

    // Between rounds every change is allowed.
    assert!(idle.proposer_episode(None, Some(3), None, None, Some(1), None).is_ok());
    idle.apply_operator_command(set_minibatch(3))?;
    assert_eq!(idle.config.minibatch, 3);

    // One receipt in: the round is collecting.
    let EffectIntent::RoleTurn(spec) = &batch[0] else {
        return Err("fan-out batch must be role turns".into());
    };
    collecting.apply(Fact::RoleTurn(RoleTurnReceipt {
        output: synthetic_role(spec)?,
        cost: WireCost::Known(0),
        tokens: 1,
    }))?;
    assert!(collecting.fanout.collecting());
    let minibatch: String = FanoutRefusal::MinibatchResize.into();
    let limit: String = FanoutRefusal::ProposalLimit.into();
    assert_eq!(
        collecting
            .proposer_episode(None, Some(3), None, None, None, None)
            .err(),
        Some(minibatch.clone())
    );
    assert_eq!(
        collecting.clone().apply_operator_command(set_minibatch(3)).err(),
        Some(minibatch)
    );
    // A limit that shrinks N is refused; one that keeps N is allowed.
    assert_eq!(
        collecting
            .proposer_episode(None, None, None, None, Some(2), None)
            .err(),
        Some(limit)
    );
    assert!(collecting
        .proposer_episode(None, Some(2), None, None, Some(10), None)
        .is_ok());
    collecting.clone().apply_operator_command(set_minibatch(2))?;
    Ok(())
}
