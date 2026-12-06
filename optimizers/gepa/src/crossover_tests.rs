use super::*;
use crate::candidate::{content_hash, lineage_components};
use hillclimb_contracts::SourceEdit;

#[derive(Debug)]
struct TestError(String);

impl From<CandidateError> for TestError {
    fn from(error: CandidateError) -> Self {
        Self(format!("{error:?}"))
    }
}

fn prompt(pairs: &[(&str, &str)]) -> InterventionSpec {
    InterventionSpec::PromptPatch(pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect())
}

fn harness(pairs: &[(&str, &str)]) -> InterventionSpec {
    InterventionSpec::HarnessPatch(pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect())
}

fn edit(parent: &str, path: &str, before: &str, after: &str) -> InterventionSpec {
    InterventionSpec::SourceEdit(SourceEdit {
        parent: parent.to_owned(),
        path: path.to_owned(),
        before: before.to_owned(),
        after: after.to_owned(),
    })
}

fn scores(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs.iter().map(|(row, score)| ((*row).to_owned(), *score)).collect()
}

/// Synthetic multi-component lineage: the seed's first accepted child changed the system prompt;
/// then specialist A changed the system prompt again and specialist B changed the harness, a
/// source file and the model route.
fn specialists() -> (CandidateLineage, CandidateLineage) {
    let shared = prompt(&[("system", "v1")]);
    let a = CandidateLineage {
        policy: "child-a".into(),
        lineage: vec![shared.clone(), prompt(&[("system", "v2: cite the rule")])],
    };
    let b = CandidateLineage {
        policy: "child-b".into(),
        lineage: vec![
            shared,
            harness(&[("tool_retry", "3")]),
            edit("child-1", "agent/parse.py", "split(',')", "split(';')"),
            InterventionSpec::ModelRoutePatch("small".into()),
        ],
    };
    (a, b)
}

/// One merge step of a synthetic run; counts merger role turns.
fn run_merge(mode: CrossoverMode, strict: bool) -> Result<(MergeChild, usize, String), String> {
    let (a, b) = specialists();
    let a_scores = scores(&[("r1", 1.0), ("r2", 0.0), ("r3", 1.0), ("r4", 0.0)]);
    let b_scores = scores(&[("r1", 0.0), ("r3", 1.0), ("r5", 0.5), ("r6", 1.0)]);
    let mut turns = 0;
    let child = resolve_merge::<TestError>(
        mode,
        strict,
        MergeParent { lineage: &a, minibatch_scores: &a_scores },
        MergeParent { lineage: &b, minibatch_scores: &b_scores },
        4,
        |_| {
            turns += 1;
            Ok(vec![prompt(&[("system", "llm-merged")])])
        },
    )
    .map_err(|error| error.0)?;
    let mut lineage = a.lineage.clone();
    lineage.extend(child.apply.clone());
    let hash = content_hash(&lineage).map_err(|error| format!("{error:?}"))?;
    Ok((child, turns, hash))
}

#[test]
fn code_first_disjoint_merge_composes_without_a_role_turn_and_replays_identically() -> Result<(), String> {
    let (first, turns, hash) = run_merge(CrossoverMode::CodeFirst, false)?;
    assert_eq!(turns, 0, "disjoint components must not call the LLM merger");
    assert!(!first.used_llm_merger);
    assert_eq!(first.apply.len(), 3);
    let (a, b) = specialists();
    let mut composed = a.lineage.clone();
    composed.extend(first.apply.clone());
    assert_eq!(
        lineage_components(&composed).map_err(|error| format!("{error:?}"))?,
        [
            Component::Prompt("system".into()),
            Component::Harness("tool_retry".into()),
            Component::Source("agent/parse.py".into()),
            Component::ModelRoute,
        ]
        .into()
    );
    assert_eq!(first.apply, b.lineage[1..].to_vec());
    // Union of failures {r2, r4} ∪ {r1, r5}, capped at 4.
    assert_eq!(first.eval_rows, Some(vec!["r1".into(), "r2".into(), "r4".into(), "r5".into()]));

    // Replay: same plan, same child, same content hash, byte-identical serialization.
    let (second, replay_turns, replay_hash) = run_merge(CrossoverMode::CodeFirst, false)?;
    assert_eq!(replay_turns, 0);
    assert_eq!(second, first);
    assert_eq!(replay_hash, hash);
    let a_scores = scores(&[("r2", 0.0)]);
    let b_scores = scores(&[("r1", 0.0)]);
    let plan = |left, right| {
        plan_merge(
            CrossoverMode::CodeFirst,
            false,
            MergeParent { lineage: left, minibatch_scores: &a_scores },
            MergeParent { lineage: right, minibatch_scores: &b_scores },
            3,
        )
        .map_err(|error| format!("{error:?}"))
        .and_then(|route| serde_json::to_string(&route).map_err(|error| error.to_string()))
    };
    assert_eq!(plan(&a, &b)?, plan(&a, &b)?);
    Ok(())
}

#[test]
fn overlapping_components_fall_back_to_the_llm_merger() -> Result<(), String> {
    let shared = prompt(&[("system", "v1")]);
    let a = CandidateLineage { policy: "a".into(), lineage: vec![shared.clone(), prompt(&[("system", "v2")])] };
    let b = CandidateLineage {
        policy: "b".into(),
        lineage: vec![shared, prompt(&[("system", "v3")]), harness(&[("tool_retry", "2")])],
    };
    let a_scores = scores(&[("r1", 0.0), ("r2", 1.0)]);
    let b_scores = scores(&[("r1", 0.0), ("r3", 0.0)]);
    let left = MergeParent { lineage: &a, minibatch_scores: &a_scores };
    let right = MergeParent { lineage: &b, minibatch_scores: &b_scores };
    let route = plan_merge(CrossoverMode::CodeFirst, false, left, right, 3).map_err(|e| format!("{e:?}"))?;
    assert_eq!(
        route,
        MergeRoute::LlmMerger {
            fallback: LlmFallback::Overlap { components: [Component::Prompt("system".into())].into() },
            eval_rows: Some(vec!["r1".into(), "r3".into()]),
        }
    );
    let mut turns = 0;
    let child = resolve_merge::<TestError>(CrossoverMode::CodeFirst, false, left, right, 3, |fallback| {
        turns += 1;
        assert!(matches!(fallback, LlmFallback::Overlap { .. }));
        Ok(vec![prompt(&[("system", "merged")])])
    })
    .map_err(|error| error.0)?;
    assert_eq!(turns, 1);
    assert!(child.used_llm_merger);
    assert_eq!(child.apply, vec![prompt(&[("system", "merged")])]);
    Ok(())
}

#[test]
fn default_is_llm_and_unchanged() -> Result<(), String> {
    assert_eq!(CrossoverMode::default(), CrossoverMode::Llm);
    #[derive(Deserialize)]
    struct Options {
        #[serde(default)]
        crossover: CrossoverMode,
    }
    let parse = |text: &str| serde_json::from_str::<Options>(text).map(|o| o.crossover).map_err(|e| e.to_string());
    assert_eq!(parse("{}")?, CrossoverMode::Llm);
    assert_eq!(parse(r#"{"crossover":"llm"}"#)?, CrossoverMode::Llm);
    assert_eq!(parse(r#"{"crossover":"code_first"}"#)?, CrossoverMode::CodeFirst);
    assert!(parse(r#"{"crossover":"other"}"#).is_err());

    // Default mode: disjoint parents still go to the merger, on the sampled minibatch.
    let (child, turns, _) = run_merge(CrossoverMode::Llm, false)?;
    assert_eq!(turns, 1);
    assert!(child.used_llm_merger);
    assert_eq!(child.eval_rows, None);
    // Strict parity is frozen even with code_first.
    let (strict, strict_turns, _) = run_merge(CrossoverMode::CodeFirst, true)?;
    assert_eq!(strict_turns, 1);
    assert_eq!(strict.eval_rows, None);
    let (a, b) = specialists();
    let empty = BTreeMap::new();
    let route = plan_merge(
        CrossoverMode::CodeFirst,
        true,
        MergeParent { lineage: &a, minibatch_scores: &empty },
        MergeParent { lineage: &b, minibatch_scores: &empty },
        3,
    )
    .map_err(|e| format!("{e:?}"))?;
    assert_eq!(route, MergeRoute::LlmMerger { fallback: LlmFallback::Strict, eval_rows: None });
    Ok(())
}

#[test]
fn merge_rows_are_deduplicated_capped_and_balanced() {
    let a = scores(&[("r1", 0.0), ("r2", 0.0), ("r3", 0.0), ("r9", 1.0)]);
    let b = scores(&[("r1", 0.0), ("r7", 0.2), ("r8", 0.0)]);
    let lineage = CandidateLineage { policy: "p".into(), lineage: Vec::new() };
    let parents = [
        MergeParent { lineage: &lineage, minibatch_scores: &a },
        MergeParent { lineage: &lineage, minibatch_scores: &b },
    ];
    // Round-robin r1(a), r1(b, dup), r2(a), r7(b): both parents represented under a cap of 3.
    assert_eq!(merge_minibatch_rows(&parents, 3), Some(vec!["r1".into(), "r2".into(), "r7".into()]));
    assert_eq!(
        merge_minibatch_rows(&parents, 10),
        Some(vec!["r1".into(), "r2".into(), "r3".into(), "r7".into(), "r8".into()])
    );
    assert_eq!(merge_minibatch_rows(&parents, 0), None);
    let perfect = scores(&[("r1", 1.0)]);
    let clean = [MergeParent { lineage: &lineage, minibatch_scores: &perfect }; 2];
    assert_eq!(merge_minibatch_rows(&clean, 3), None);
}
