//! GEPA configuration validation.

use std::collections::BTreeSet;

use hillclimb_contracts::SearchConfig;

use crate::{GepaOptions, ProposerGuidance, SearchMode};

pub(crate) fn validate_config(config: &SearchConfig, options: &GepaOptions) -> Result<(), String> {
    ProposerGuidance::try_default()?;
    options.parent_selector.validate()?;
    if options
        .guidance
        .schema_version
        .starts_with("invalid-embedded-guidance:")
    {
        return Err(options.guidance.schema_version.clone());
    }
    if config.seed_policy.is_empty()
        || config.train.is_empty()
        || config.validation.is_empty()
        || config.minibatch == 0
    {
        return Err("GEPA requires a seed policy, nonempty training and validation panels, and a positive minibatch".to_owned());
    }
    let mut seen = BTreeSet::new();
    if config
        .train
        .iter()
        .chain(&config.validation)
        .chain(&config.final_test)
        .any(|task| task.is_empty() || !seen.insert(task))
    {
        return Err(
            "GEPA requires disjoint panels with unique, nonempty task identities".to_owned(),
        );
    }
    if let Some(path) = &options.source_file {
        if path.is_empty()
            || options.harness_levers.len() != 1
            || !options.harness_levers.contains(path)
        {
            return Err("source review requires exactly one matching writable harness file".into());
        }
    }
    if options.mode == SearchMode::StrictGepaAiParity
        && (options.source_file.is_some() || options.fresh_training_reviews)
    {
        return Err("source edits and fresh training reviews require adaptive GEPA".into());
    }
    if options.prompt_lever.trim().is_empty()
        || options
            .prompt_levers
            .iter()
            .any(|lever| lever.trim().is_empty())
        || options.max_reflection_records == 0
        || options.merge_every == Some(0)
        || options.max_proposals == Some(0)
        || options.max_merge_invocations == Some(0)
        || options.stagnation_escape_after == Some(0)
        || options.proposal_fanout == 0
    {
        return Err(
            "GEPA requires nonempty prompt levers and positive evidence, proposal, and merge limits"
                .to_owned(),
        );
    }
    if options
        .max_search_rollouts
        .is_some_and(|limit| limit < config.validation.len())
    {
        return Err("GEPA rollout limit is below the seed validation panel size".to_owned());
    }
    if options.objective_reward_floor.is_some_and(|floor| !floor.is_finite()) {
        return Err("GEPA objective_reward_floor must be finite".into());
    }
    crate::flash::validate_options(options)?;
    let resolved_roles = options.resolved_roles()?;
    if options.mode == SearchMode::StrictGepaAiParity {
        resolved_roles.check_strict().map_err(|e| e.to_string())?;
        if options.proposal_fanout > 1 {
            return Err("strict GEPA parity asks for one proposal per generation".to_owned());
        }
        if options.workspace_summary || options.reflection_evidence.is_full() || options.analysts.enabled {
            return Err("strict GEPA parity uses no workspace summary, full evidence or analysts".to_owned());
        }
        if config.minibatch > config.train.len() {
            return Err("strict GEPA minibatch cannot exceed the training panel".to_owned());
        }
        if options.merge_every.is_some()
            || options.confirm_full_train
            || options.lca_merge
            || options.multi_objective_front
            || options.stagnation_escape_after.is_some()
            || options.component_selector != crate::ComponentSelector::RoundRobin
            || options.minibatch_sampler != crate::MinibatchSamplerMode::Adaptive
            || options.usage_tiebreak
        {
            return Err(
                "strict GEPA replay requires parity without merge or confirmation".to_owned(),
            );
        }
    }
    Ok(())
}
