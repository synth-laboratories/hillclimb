use super::*;
use crate::GepaOptions;
use hillclimb_opt_shared::research::levers_sensors::WriteMask;
use serde_json::{json, Value};

/// Legacy `search.options` blocks as real launchers write them.
fn legacy_configs() -> Vec<(&'static str, Value)> {
    vec![
        // benchmarks/healthbench2/run_gepa.py (guidance omitted)
        (
            "healthbench2",
            json!({
                "mode": "adaptive",
                "reflector": "role_agent",
                "prompt_lever": "system",
                "prompt_levers": ["system"],
                "max_proposals": 6,
                "max_reflection_records": 6,
                "max_search_rollouts": 400,
                "minibatch_early_stop": false,
            }),
        ),
        // benchmarks/gepa_parity/live_banking77.py
        (
            "banking77",
            json!({
                "mode": "adaptive",
                "reflector": "role_agent",
                "max_reflection_records": 8,
                "minibatch_early_stop": true,
            }),
        ),
        // hillclimb-engine/tests/baseline.rs
        ("engine-baseline", json!({"reflector": "direct_reflector"})),
        // compatibility/gepa_ai strict arm
        (
            "strict",
            json!({"mode": "strict_gepa_ai_parity", "reflector": "direct_reflector"}),
        ),
        // default options: no reflector key at all
        ("default", json!({})),
    ]
}

#[test]
fn legacy_reflector_configs_map_to_identical_roles() -> Result<(), String> {
    for (name, config) in legacy_configs() {
        let options: GepaOptions =
            serde_json::from_value(config).map_err(|e| format!("{name}: {e}"))?;
        let roles = GepaRoles::resolve(options.reflector, None).map_err(|e| e.to_string())?;
        assert_eq!(roles, GepaRoles::from_legacy_reflector(options.reflector));
        for role in [GepaRole::Proposer, GepaRole::Merger] {
            let config = roles.role(role).ok_or(name)?;
            // The role-turn input keeps `"reflector"` byte-identical.
            assert_eq!(
                json!(config.legacy_reflector()),
                json!(options.reflector),
                "{name}"
            );
            assert_eq!(config.retries, 0, "{name}");
            assert_eq!(config.model, None, "{name}");
            assert_eq!(config.timeout_s, None, "{name}");
            assert_eq!(config.write_mask, None, "{name}");
            assert_eq!(config.evidence_profile, EvidenceProfile::Minibatch);
        }
        assert!(roles.role(GepaRole::Analyst).is_none());
    }
    Ok(())
}

#[test]
fn legacy_variants_project_back_losslessly() {
    for reflector in [Reflector::DirectReflector, Reflector::RoleAgent] {
        let roles = GepaRoles::from_legacy_reflector(reflector);
        assert_eq!(roles.proposer.legacy_reflector(), reflector);
        assert_eq!(roles.role(GepaRole::Merger), Some(&roles.proposer));
    }
    assert_eq!(
        RoleBackend::from_legacy(Reflector::RoleAgent),
        RoleBackend::Hosted
    );
    assert_eq!(RoleBackend::Hosted.agent_backend_name(), None);
    assert_eq!(RoleBackend::Pi.agent_backend_name(), Some("pi_durable"));
    assert_eq!(
        RoleBackend::Direct.agent_backend_name(),
        Some("direct_reflector")
    );
}

#[test]
fn json_round_trips() -> Result<(), serde_json::Error> {
    let full = GepaRoles {
        proposer: RoleConfig {
            backend: RoleBackend::Codex,
            model: Some("gpt-fixture".to_owned()),
            timeout_s: Some(120),
            retries: 2,
            write_mask: Some(WriteMask {
                prompts: true,
                ..WriteMask::default()
            }),
            evidence_profile: EvidenceProfile::Workspace,
        },
        merger: Some(RoleConfig::from_legacy_reflector(Reflector::DirectReflector)),
        analyst: Some(RoleConfig {
            backend: RoleBackend::Pi,
            ..RoleConfig::from_legacy_reflector(Reflector::RoleAgent)
        }),
    };
    for roles in [
        full,
        GepaRoles::from_legacy_reflector(Reflector::RoleAgent),
        GepaRoles::default(),
    ] {
        let encoded = serde_json::to_value(&roles)?;
        assert_eq!(serde_json::from_value::<GepaRoles>(encoded)?, roles);
    }
    // Defaults fill every optional field.
    let minimal: GepaRoles = serde_json::from_value(json!({"proposer": {"backend": "temper"}}))?;
    assert_eq!(minimal.proposer.retries, 0);
    assert_eq!(minimal.role(GepaRole::Merger), Some(&minimal.proposer));
    assert_eq!(
        serde_json::to_value(&minimal)?,
        json!({"proposer": {"backend": "temper", "retries": 0, "evidence_profile": "minibatch"}})
    );
    Ok(())
}

#[test]
fn unknown_fields_are_rejected() {
    for bad in [
        json!({"proposer": {"backend": "direct"}, "critic": {"backend": "direct"}}),
        json!({"proposer": {"backend": "direct", "temperature": 0.5}}),
        json!({"proposer": {"backend": "openrouter"}}),
        json!({"proposer": {"backend": "direct", "write_mask": {"prompt": true}}}),
        json!({"merger": {"backend": "direct"}}),
    ] {
        assert!(
            serde_json::from_value::<GepaRoles>(bad.clone()).is_err(),
            "{bad}"
        );
    }
    // GepaOptions accepts `roles` since the integration step (lane i1).
    assert!(serde_json::from_value::<GepaOptions>(
        json!({"roles": {"proposer": {"backend": "direct"}}})
    )
    .is_ok());
}

#[test]
fn resolve_rejects_contradicting_reflector() {
    let direct: GepaRoles =
        serde_json::from_value(json!({"proposer": {"backend": "direct"}})).unwrap_or_default();
    assert_eq!(
        GepaRoles::resolve(Reflector::RoleAgent, Some(&direct)),
        Err(RolesError::ReflectorConflict {
            reflector: Reflector::RoleAgent,
            proposer: RoleBackend::Direct,
        })
    );
    let codex = GepaRoles {
        proposer: RoleConfig {
            backend: RoleBackend::Codex,
            ..RoleConfig::from_legacy_reflector(Reflector::RoleAgent)
        },
        merger: None,
        analyst: None,
    };
    assert_eq!(
        GepaRoles::resolve(Reflector::RoleAgent, Some(&codex)),
        Ok(codex.clone())
    );
    // The default reflector never conflicts: it is indistinguishable from unset.
    assert_eq!(
        GepaRoles::resolve(Reflector::DirectReflector, Some(&codex)),
        Ok(codex)
    );
}

#[test]
fn strict_mode_accepts_only_the_legacy_direct_reflector() {
    assert_eq!(GepaRoles::default().check_strict(), Ok(()));
    let mut roles = GepaRoles::default();
    roles.proposer.retries = 1;
    assert!(roles.check_strict().is_err());
    let roles = GepaRoles {
        merger: Some(RoleConfig::from_legacy_reflector(Reflector::RoleAgent)),
        ..GepaRoles::default()
    };
    assert!(roles.check_strict().is_err());
    let roles = GepaRoles {
        analyst: Some(RoleConfig::from_legacy_reflector(Reflector::DirectReflector)),
        ..GepaRoles::default()
    };
    assert!(roles.check_strict().is_err());
    assert!(GepaRoles::from_legacy_reflector(Reflector::RoleAgent)
        .check_strict()
        .is_err());
}
