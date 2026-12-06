//! Lane h8: `crossover = "code_first"` wired into the GEPA merge path (synthetic, non-strict).

use hillclimb_contracts::{
    EffectIntent, Fact, OptimizerController, Role, RoleTurnReceipt, RoleTurnSpec, SearchConfig,
    Split, TrialRecord, TrialRequest, WireCost,
};
use hillclimb_gepa::candidate::CandidateLineage;
use hillclimb_gepa::crossover::{merge_minibatch_rows, MergeParent};
use hillclimb_gepa::GepaController;
use std::collections::BTreeMap;
use serde_json::{json, Value};

fn config(options: Value) -> SearchConfig {
    SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..6).map(|index| format!("train-{index}")).collect(),
        validation: (0..3).map(|index| format!("validation-{index}")).collect(),
        final_test: vec!["final-0".to_owned()],
        iterations: 20,
        minibatch: 2,
        options,
    }
}

fn options(crossover: Option<&str>) -> Value {
    let mut options = json!({"prompt_levers": ["system", "user"], "merge_every": 2});
    if let Some(mode) = crossover {
        options["crossover"] = json!(mode);
    }
    options
}

/// Children of the seed improve on train; the k-th seed child wins validation row k (k < 2) and
/// the seed keeps row 2, so seed children are complementary siblings. Grandchildren (including
/// merge children) score 0 on train and are rejected at the minibatch.
fn score(request: &TrialRequest, seed_children: &[String]) -> f64 {
    let row: usize = request.task_id.rsplit('-').next().and_then(|n| n.parse().ok()).unwrap_or(9);
    let policy = request.policy_id.as_str();
    let sibling = seed_children.iter().position(|child| child == policy);
    match (&request.split, policy, sibling) {
        (Split::TrainReflect, _, Some(_)) => 0.5,
        (Split::TrainReflect, _, None) => 0.0,
        (Split::ValPareto, "seed", _) => f64::from(u8::from(row == 2)),
        (Split::ValPareto, _, Some(k)) => f64::from(u8::from(row == k)),
        _ => 0.0,
    }
}

struct Outcome {
    checkpoint: Value,
    /// (parent, partner) of every merger role turn.
    merger_turns: Vec<(String, String)>,
    /// Proposer role turns of every kind, merger included.
    role_turns: u32,
    /// Children materialized with no role turn since the previous materialization.
    composed: u32,
    /// Merge generations: (history index, controller state at the first parent-panel trial).
    merge_starts: Vec<(usize, Value)>,
    /// (history index, policy, row) of every train trial.
    train_trials: Vec<(usize, String, String)>,
}

/// Called at each proposer role turn before its receipt; returning true drops the receipt.
type Hook<'a> = &'a mut dyn FnMut(&mut GepaController, &RoleTurnSpec, &[String]) -> Result<bool, String>;

/// `same_lever` makes every proposal patch `system`, so sibling parents overlap.
fn run(options: Value, same_lever: bool) -> Result<Outcome, String> {
    run_with(options, same_lever, &mut |_, _, _| Ok(false))
}

fn run_with(options: Value, same_lever: bool, hook: Hook<'_>) -> Result<Outcome, String> {
    let mut controller = GepaController::new(config(options))?;
    let (mut merger_turns, mut materialized) = (Vec::new(), 0);
    let (mut role_turns, mut composed, mut turn_since_child) = (0, 0, false);
    let (mut merge_starts, mut train_trials) = (Vec::new(), Vec::new());
    let mut seed_children = Vec::new();
    for _ in 0..4096 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                if request.split == Split::TrainReflect {
                    let state = serde_json::to_value(&controller).map_err(|e| e.to_string())?;
                    let index = state["history"].as_array().map_or(0, Vec::len);
                    let merging = !state["generation"]["merge_partner"].is_null();
                    if merging && merge_starts.last().is_none_or(|(seen, _)| *seen != index) {
                        merge_starts.push((index, state));
                    }
                    train_trials.push((index, request.policy_id.clone(), request.task_id.clone()));
                }
                let reward = score(&request, &seed_children);
                controller.apply(Fact::Trial(TrialRecord {
                    domain_visuals: None,
                    rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
                    request,
                    score: reward,
                    trace: json!({"inputs": "q", "generated_outputs": "a", "feedback": "f"}),
                    cost: WireCost::Known(1),
                    tokens: 1,
                }))?;
            }
            EffectIntent::RoleTurn(spec) => {
                if hook(&mut controller, &spec, &seed_children)? {
                    continue;
                }
                role_turns += 1;
                turn_since_child = true;
                if spec.role == Role::SystemAwareMerger {
                    let partner = spec.input["merge_partner"].as_str().unwrap_or_default().to_owned();
                    merger_turns.push((spec.policy_id.clone(), partner));
                }
                controller.apply(Fact::RoleTurn(RoleTurnReceipt {
                    output: propose(&spec, same_lever),
                    cost: WireCost::Known(0),
                    tokens: 1,
                }))?;
            }
            EffectIntent::Materialize { parent, .. } => {
                materialized += 1;
                if !std::mem::take(&mut turn_since_child) {
                    composed += 1;
                }
                let policy_id = format!("child-{materialized}");
                if parent == "seed" {
                    seed_children.push(policy_id.clone());
                }
                controller.apply(Fact::Materialized { policy_id })?;
            }
            EffectIntent::Freeze { policy_id } => controller.apply(Fact::Frozen { policy_id })?,
            EffectIntent::TrialBatch { .. } => return Err("unexpected dispatch envelope".into()),
            EffectIntent::Finish => {
                let checkpoint = serde_json::to_value(&controller).map_err(|e| e.to_string())?;
                return Ok(Outcome { checkpoint, merger_turns, role_turns, composed, merge_starts, train_trials });
            }
        }
    }
    Err("controller did not finish".into())
}

fn propose(spec: &RoleTurnSpec, same_lever: bool) -> Value {
    let lever = if same_lever { "system" } else { spec.input["prompt_lever"].as_str().unwrap_or("system") };
    let text = format!("{:?} text for generation {}", spec.role, spec.input["generation"]);
    json!({"kind": "prompt_patch", "patch": {lever: text}})
}

/// Children the reflective proposer made from the seed (not merge children).
fn reflective_seed_children(outcome: &Outcome) -> Vec<String> {
    outcome.checkpoint["history"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["parent"] == "seed" && row["merge_partner"].is_null())
        .filter_map(|row| row["child"].as_str().map(str::to_owned))
        .collect()
}

/// Merge history rows whose parent and partner are both seed children (siblings).
fn sibling_merges(outcome: &Outcome) -> Vec<(String, String, Value)> {
    outcome.checkpoint["history"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| {
            let parent = row["parent"].as_str()?.to_owned();
            let partner = row["merge_partner"].as_str()?.to_owned();
            let siblings = [&parent, &partner].iter().all(|p| reflective_seed_children(outcome).contains(p));
            siblings.then(|| (parent, partner, row.clone()))
        })
        .collect()
}

fn had_merger_turn(outcome: &Outcome, parent: &str, partner: &str) -> bool {
    outcome.merger_turns.iter().any(|(p, q)| p == parent && q == partner)
}

#[test]
fn disjoint_levers_compose_without_a_merger_turn_and_replay_identically() -> Result<(), String> {
    let first = run(options(Some("code_first")), false)?;
    let merges = sibling_merges(&first);
    assert!(!merges.is_empty(), "no sibling merge: {:#}", first.checkpoint["history"]);
    for (parent, partner, row) in &merges {
        assert!(!had_merger_turn(&first, parent, partner), "merger turn for {parent}+{partner}");
        // The composed child's recorded lineage carries both levers.
        let child = row["child"].as_str().ok_or("sibling merge without a child")?;
        let specs = first.checkpoint["lineages"][child].as_array().cloned().unwrap_or_default();
        for lever in ["system", "user"] {
            assert!(specs.iter().any(|spec| spec["prompt_patch"].get(lever).is_some()), "{child} lacks {lever}");
        }
    }
    let replay = run(options(Some("code_first")), false)?;
    assert_eq!(replay.checkpoint, first.checkpoint);
    assert_eq!(replay.merger_turns, first.merger_turns);
    Ok(())
}

#[test]
fn overlapping_levers_fall_back_to_the_merger_turn() -> Result<(), String> {
    // GEPA-ALIGN ruling 3: siblings that rewrote the same lever have no desirable component
    // (gepa-ai `does_triplet_have_desirable_predictors`), so they are never merge partners;
    // any merge that does run on overlapping lineages still takes the merger turn.
    let outcome = run(options(Some("code_first")), true)?;
    for (parent, partner, _) in &sibling_merges(&outcome) {
        assert!(had_merger_turn(&outcome, parent, partner), "no merger turn for {parent}+{partner}");
    }
    Ok(())
}

#[test]
fn default_llm_mode_keeps_the_merger_turn_and_serializes_unchanged() -> Result<(), String> {
    let mut default = run(options(None), false)?;
    assert!(!default.merger_turns.is_empty());
    let mut explicit = run(options(Some("llm")), false)?;
    // Only the raw config echo differs; the controller state is identical.
    default.checkpoint["config"]["options"].take();
    explicit.checkpoint["config"]["options"].take();
    assert_eq!(explicit.checkpoint, default.checkpoint);
    assert_eq!(explicit.merger_turns, default.merger_turns);
    assert!(default.checkpoint["options"].get("crossover").is_none());
    assert!(explicit.checkpoint["options"].get("crossover").is_none());
    assert!(default.checkpoint.get("lineages").is_none());
    Ok(())
}

/// Item x3-1: a merge forced by operator command at the proposal barrier composes as code under
/// `code_first` (no merger turn), and keeps the merger turn under the default `llm`.
fn force_sibling_merge(mode: &str) -> Result<(Outcome, Option<(String, String)>), String> {
    let mut forced = None;
    let mut hook = |controller: &mut GepaController, spec: &RoleTurnSpec, siblings: &[String]| {
        let parent = spec.policy_id.clone();
        // The first two seed children patch different levers (the seed's lever cursor).
        let first_two = siblings.get(..2).unwrap_or_default();
        if forced.is_some() || spec.role == Role::SystemAwareMerger || !first_two.contains(&parent) {
            return Ok(false);
        }
        let Some(partner) = first_two.iter().find(|s| **s != parent).cloned() else {
            return Ok(false);
        };
        if !controller.command_ready("gepa_force_merge") {
            return Ok(false);
        }
        let command = json!({"gepa_force_merge": {"left": parent, "right": partner}});
        if controller.apply_command(command).is_err() {
            return Ok(false);
        }
        forced = Some((parent, partner));
        Ok(true)
    };
    let outcome = run_with(json!({"prompt_levers": ["system", "user"], "crossover": mode}), false, &mut hook)?;
    Ok((outcome, forced))
}

#[test]
fn forced_merge_at_the_proposal_barrier_composes_under_code_first() -> Result<(), String> {
    let (outcome, forced) = force_sibling_merge("code_first")?;
    let (parent, partner) = forced.ok_or("no sibling pair to force-merge")?;
    assert!(!had_merger_turn(&outcome, &parent, &partner), "merger turn for forced {parent}+{partner}");
    let row = outcome.checkpoint["history"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|row| row["parent"] == parent.as_str() && row["merge_partner"] == partner.as_str())
        .ok_or("forced merge not in history")?;
    let child = row["child"].as_str().ok_or("forced merge without a child")?;
    let specs = outcome.checkpoint["lineages"][child].as_array().cloned().unwrap_or_default();
    for lever in ["system", "user"] {
        assert!(specs.iter().any(|spec| spec["prompt_patch"].get(lever).is_some()), "{child} lacks {lever}");
    }
    assert!(outcome.composed >= 1);

    let (llm, llm_forced) = force_sibling_merge("llm")?;
    let (parent, partner) = llm_forced.ok_or("no sibling pair to force-merge (llm)")?;
    assert!(had_merger_turn(&llm, &parent, &partner), "llm mode must keep the merger turn");
    assert_eq!(llm.composed, 0);
    Ok(())
}

/// Item x3-2: composed merges are candidates and count toward `max_proposals`.
#[test]
fn composed_merges_count_as_proposals() -> Result<(), String> {
    let outcome = run(options(Some("code_first")), false)?;
    assert!(outcome.composed > 0, "no composed merge");
    assert_eq!(outcome.checkpoint["proposals_completed"], json!(outcome.role_turns + outcome.composed));

    // Default `llm`: every proposal is a role turn.
    let llm = run(options(None), false)?;
    assert_eq!(llm.composed, 0);
    assert_eq!(llm.checkpoint["proposals_completed"], json!(llm.role_turns));

    // The budget binds composed merges too.
    let limit = outcome.role_turns + outcome.composed - 1;
    let mut bounded_options = options(Some("code_first"));
    bounded_options["max_proposals"] = json!(limit);
    let bounded = run(bounded_options, false)?;
    assert!(bounded.role_turns + bounded.composed <= limit, "{} + {} > {limit}", bounded.role_turns, bounded.composed);
    Ok(())
}

/// Item x3-3: a `code_first` merge scores parent and child on exactly the union of the parents'
/// failing rows (capped at the minibatch), computed from the train scores known at its start.
#[test]
fn merge_generation_scores_parent_and_child_on_the_parents_failing_rows() -> Result<(), String> {
    let outcome = run(options(Some("code_first")), false)?;
    assert!(!outcome.merge_starts.is_empty(), "no merge generation");
    let history = outcome.checkpoint["history"].as_array().cloned().unwrap_or_default();
    let siblings = reflective_seed_children(&outcome);
    let mut checked = 0;
    for (index, state) in &outcome.merge_starts {
        let generation = &state["generation"];
        let parent = generation["parent"].as_str().ok_or("merge without parent")?;
        let partner = generation["merge_partner"].as_str().ok_or("merge without partner")?;
        // Only sibling merges are planned; a merge with an ancestor keeps the sampled minibatch.
        if ![parent, partner].iter().all(|p| siblings.iter().any(|s| s == p)) {
            continue;
        }
        let known = |policy: &str| -> Result<BTreeMap<String, f64>, String> {
            serde_json::from_value(state["known_train_scores"].get(policy).cloned().unwrap_or(json!({})))
                .map_err(|e| e.to_string())
        };
        let (left_scores, right_scores) = (known(parent)?, known(partner)?);
        let left = CandidateLineage { policy: parent.to_owned(), lineage: Vec::new() };
        let right = CandidateLineage { policy: partner.to_owned(), lineage: Vec::new() };
        let mut expected = merge_minibatch_rows(
            &[
                MergeParent { lineage: &left, minibatch_scores: &left_scores },
                MergeParent { lineage: &right, minibatch_scores: &right_scores },
            ],
            2,
        )
        .ok_or("parents have no failing rows")?;
        // GEPA-ALIGN ruling 1: only rows the partner was measured on (gepa-ai `common_ids`).
        let measured = &state["measured_train_scores"][partner];
        expected.retain(|row| measured.get(row.as_str()).is_some());
        let rows = |policy: &str| -> Vec<String> {
            let mut rows: Vec<String> = outcome
                .train_trials
                .iter()
                .filter(|(at, who, _)| at == index && who == policy)
                .map(|(_, _, row)| row.clone())
                .collect();
            rows.sort();
            rows
        };
        assert_eq!(generation["minibatch"], json!(expected), "generation {index} minibatch");
        assert_eq!(rows(parent), expected, "parent rows in generation {index}");
        if let Some(child) = history.get(*index).and_then(|row| row["child"].as_str()) {
            assert_eq!(rows(child), expected, "child rows in generation {index}");
            checked += 1;
        }
    }
    assert!(checked > 0, "no merge child was evaluated");
    Ok(())
}
