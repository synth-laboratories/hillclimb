//! Doc 34 integration lane 1: structured component values, roles wiring, workspace summary.

use hillclimb_contracts::{
    EffectIntent, Fact, InterventionSpec, OptimizerController, RoleTurnReceipt, RoleTurnSpec,
    SearchConfig, TrialRecord, WireCost,
};
use hillclimb_gepa::{GepaController, GepaOptions};
use serde_json::{json, Value};

fn config(options: Value) -> SearchConfig {
    SearchConfig {
        seed: 2026,
        seed_policy: "seed".to_owned(),
        train: (0..4).map(|index| format!("train-{index}")).collect(),
        validation: (0..2).map(|index| format!("validation-{index}")).collect(),
        final_test: vec!["final-0".to_owned()],
        iterations: 2,
        minibatch: 2,
        options,
    }
}

/// Runs trials (score 0.5, so the seed is never perfect) until the first proposer turn.
fn first_role_turn(controller: &mut GepaController) -> Result<RoleTurnSpec, String> {
    for _ in 0..64 {
        match controller.next()? {
            EffectIntent::Trial(request) => {
                // Content is tagged with the row id, so a leaked validation/held-out row's
                // content (not only its id) shows up in the leak assertions.
                let trace = json!({
                    "inputs": format!("INPUT_{}", request.task_id),
                    "generated_outputs": format!("OUTPUT_{}", request.task_id),
                    "feedback": format!("FEEDBACK_{}", request.task_id),
                });
                controller.apply(Fact::Trial(TrialRecord {
                domain_visuals: None,
                rollout_id: format!("{}-{:?}-{}", request.policy_id, request.split, request.task_id),
                request,
                score: 0.5,
                trace,
                cost: WireCost::Known(1),
                tokens: 1,
            }))?
            }
            EffectIntent::RoleTurn(spec) => return Ok(spec),
            other => return Err(format!("unexpected effect before proposer: {other:?}")),
        }
    }
    Err("no proposer turn".into())
}

fn compact_adaptive_keys() -> Vec<&'static str> {
    let mut keys = vec![
        "reflector",
        "generation",
        "proposals_completed",
        "prompt_lever",
        "prompt_levers",
        "harness_levers",
        "merge_partner",
        "candidate_summary",
        "proposer_guidance",
        "output_contract",
        "task",
        "selected_levers",
        "component_selector",
        "merge_ancestor",
        "stagnation_escape",
        // Non-strict inputs always carry `role_config` (bounded retries, typed failures).
        "role_config",
    ];
    keys.sort_unstable();
    keys
}

fn keys(input: &Value) -> Vec<&str> {
    let mut keys: Vec<&str> = input
        .as_object()
        .map(|map| map.keys().map(String::as_str).collect())
        .unwrap_or_default();
    keys.sort_unstable();
    keys
}

#[test]
fn healthbench_object_component_values_are_accepted_as_json_text() -> Result<(), String> {
    let mut controller = GepaController::new(config(json!({
        "prompt_levers": ["sig_a", "sig_b"], "prompt_lever": "sig_a"
    })))?;
    first_role_turn(&mut controller)?;
    controller.apply(Fact::RoleTurn(RoleTurnReceipt {
        output: json!({"kind": "prompt_patch", "patch": {
            "sig_a": {"instructions": "Answer.", "fields": ["q"]},
            "sig_b": {"instructions": "Grade."},
        }}),
        cost: WireCost::Known(0),
        tokens: 1,
    }))?;
    match controller.next()? {
        EffectIntent::Materialize {
            intervention: InterventionSpec::PromptPatch(patch),
            ..
        } => {
            assert_eq!(patch["sig_a"], r#"{"fields":["q"],"instructions":"Answer."}"#);
            assert_eq!(patch["sig_b"], r#"{"instructions":"Grade."}"#);
        }
        other => return Err(format!("expected materialize, got {other:?}")),
    }
    Ok(())
}

#[test]
fn legacy_reflector_without_roles_keeps_role_input_shape() -> Result<(), String> {
    for reflector in ["direct_reflector", "role_agent"] {
        // `compact` evidence: the non-strict default (`auto`) adds a `reflection_evidence` key.
        let mut controller = GepaController::new(config(
            json!({"reflector": reflector, "reflection_evidence": "compact"}),
        ))?;
        let spec = first_role_turn(&mut controller)?;
        assert_eq!(keys(&spec.input), compact_adaptive_keys());
        assert_eq!(spec.input["reflector"], json!(reflector));
        assert_eq!(spec.input["component_selector"], "round_robin");
        assert_eq!(spec.input["selected_levers"], json!(["stage2_system"]));
        assert_eq!(spec.input["merge_ancestor"], Value::Null);
        assert_eq!(spec.input["stagnation_escape"], Value::Null);
    }
    // Default options serialize without the new fields, so stored option blobs are unchanged.
    let encoded = serde_json::to_value(GepaOptions::default()).map_err(|e| e.to_string())?;
    assert!(encoded.get("roles").is_none());
    assert!(encoded.get("workspace_summary").is_none());
    Ok(())
}

#[test]
fn explicit_roles_parse_and_add_role_config() -> Result<(), String> {
    let roles = json!({
        "proposer": {"backend": "codex", "timeout_s": 120, "retries": 2},
        "merger": {"backend": "temper"},
    });
    let mut controller = GepaController::new(config(json!({"roles": roles})))?;
    let spec = first_role_turn(&mut controller)?;
    assert_eq!(spec.input["reflector"], json!("role_agent"));
    assert_eq!(
        spec.input["role_config"],
        json!({"backend": "codex", "timeout_s": 120, "retries": 2, "evidence_profile": "minibatch"})
    );
    // An explicit non-default reflector must agree with the proposer backend.
    let conflict = GepaController::new(config(json!({
        "reflector": "role_agent", "roles": {"proposer": {"backend": "direct"}}
    })));
    assert!(conflict.is_err());
    // Strict mode refuses non-direct roles.
    let strict = GepaController::new(config(json!({
        "mode": "strict_gepa_ai_parity", "roles": {"proposer": {"backend": "codex"}}
    })));
    assert!(strict
        .err()
        .is_some_and(|e| e.contains("strict GEPA parity requires the direct reflector")));
    // Unknown role keys are rejected.
    assert!(GepaController::new(config(json!({
        "roles": {"proposer": {"backend": "direct"}, "critic": {"backend": "direct"}}
    })))
    .is_err());
    Ok(())
}

#[test]
fn workspace_summary_flag_injects_training_only_summary() -> Result<(), String> {
    let mut on = GepaController::new(config(json!({"workspace_summary": true})))?;
    let spec = first_role_turn(&mut on)?;
    let summary = spec.input["workspace_summary"]
        .as_str()
        .ok_or("missing workspace_summary")?;
    assert!(!summary.is_empty());
    assert!(spec.input["workspace_digest"]
        .as_str()
        .is_some_and(|d| d.starts_with("sha256:")));
    assert!(spec.input["workspace_summary_cap"].is_u64());
    let rendered = spec.input.to_string();
    for leaked in ["validation-0", "validation-1", "final-0"] {
        assert!(!summary.contains(leaked), "summary leaks {leaked}");
        assert!(!rendered.contains(leaked), "proposer input leaks {leaked}");
    }
    // Disabling the workspace leaves only the adaptive compact fields.
    let mut off = GepaController::new(config(json!({"reflection_evidence": "compact"})))?;
    let spec = first_role_turn(&mut off)?;
    assert_eq!(keys(&spec.input), compact_adaptive_keys());
    // The non-strict default (`auto`) only adds the full-evidence marker.
    let mut default = GepaController::new(config(Value::Null))?;
    let spec = first_role_turn(&mut default)?;
    assert_eq!(spec.input["reflection_evidence"], json!("full"));
    // Strict mode refuses the flag.
    assert!(GepaController::new(config(json!({
        "mode": "strict_gepa_ai_parity", "workspace_summary": true
    })))
    .is_err());
    Ok(())
}

/// The mountable workspace file map goes to hosted proposers only (contract in
/// `hillclimb-agents/src/runtime/hosted_mount.rs`), never to the direct reflector.
#[test]
fn workspace_file_map_is_emitted_for_hosted_proposers_only() -> Result<(), String> {
    let mut hosted = GepaController::new(config(json!({
        "workspace_summary": true, "reflector": "role_agent"
    })))?;
    let spec = first_role_turn(&mut hosted)?;
    let map = &spec.input["workspace"];
    assert_eq!(map["digest"], spec.input["workspace_digest"]);
    let files: std::collections::BTreeMap<String, Vec<u8>> =
        serde_json::from_value(map["files"].clone()).map_err(|e| e.to_string())?;
    assert!(files.contains_key("README.md"));
    assert_eq!(
        map["digest"].as_str(),
        Some(hillclimb_gepa::workspace::digest_files(&files).as_str())
    );
    let mut direct = GepaController::new(config(json!({"workspace_summary": true})))?;
    let spec = first_role_turn(&mut direct)?;
    assert!(spec.input.get("workspace").is_none());
    assert!(spec.input.get("workspace_summary").is_some());
    Ok(())
}
