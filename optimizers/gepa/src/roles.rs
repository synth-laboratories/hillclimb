//! GEPA roles as configuration (docs/34-GEPA-SUPERSET-PLAN.md, Phase 2).
//!
//! A [`GepaRoles`] value names one [`RoleConfig`] per GEPA role: `proposer`
//! (`Role::ReflectiveProposer`), `merger` (`Role::SystemAwareMerger`) and the
//! optional `analyst` (Phase 3b `TraceAnalyst`). It replaces the single
//! `GepaOptions.reflector` switch. This module is pure: nothing here is consumed
//! by the controller yet.
//!
//! # Legacy mapping
//!
//! [`GepaRoles::from_legacy_reflector`] maps the old `reflector` value onto
//! `proposer`, sets `merger` to the same config (merge turns use the same
//! reflector today) and leaves `analyst` empty. `retries` is 0, and `model`,
//! `timeout_s`, `write_mask` and `evidence_profile` inherit from the engine role
//! profile, so the mapped config changes nothing about a run.
//!
//! `reflector = "role_agent"` names no specific host: the engine's
//! `RoleProfile.agent` decides between Codex, Temper and Pi. It maps onto
//! [`RoleBackend::Hosted`], which keeps that meaning. [`RoleConfig::legacy_reflector`]
//! is the inverse projection and is what the role-turn input must keep emitting
//! under `"reflector"` (see below), so legacy runs keep identical cache keys.
//!
//! # Backend names
//!
//! [`RoleBackend`] uses the config names `direct|codex|temper|pi` plus `hosted`.
//! The engine-side `hillclimb_agents::AgentBackend` spells them
//! `direct_reflector|codex|temper|pi_durable`. The gepa crate does not depend on
//! `hillclimb-agents`; the engine maps with [`RoleBackend::agent_backend_name`].
//!
//! # Wiring (serial integration step)
//!
//! 1. `lib.rs`: add to `GepaOptions`
//!    ```ignore
//!    #[serde(default, skip_serializing_if = "Option::is_none")]
//!    pub roles: Option<roles::GepaRoles>,
//!    ```
//!    Keep `reflector: Reflector` as is (default `direct_reflector`) so every old
//!    config, checkpoint and cassette still parses. `None` is the default in
//!    `GepaOptions::default()`.
//! 2. Everywhere the controller needs a role config, call
//!    [`GepaRoles::resolve`]`(options.reflector, options.roles.as_ref())` once
//!    (at `GepaController::new` and after `online.rs` edits) and keep the result.
//!    `resolve` rejects a `roles.proposer` that contradicts an explicit
//!    non-default `reflector` (`role_agent` with a `direct` proposer).
//! 3. Strict check (`lib.rs` ~630, `options.reflector != DirectReflector`):
//!    replace with [`GepaRoles::check_strict`] on the resolved roles.
//! 4. `online.rs` ~87 (`reflector` override): after setting `reflector`, set
//!    `options.roles = None` only if the run never had explicit roles, otherwise
//!    set `roles.proposer.backend`/`roles.merger.backend` via
//!    [`RoleBackend::from_legacy`]. Re-run `resolve`.
//! 5. `reflection.rs` ~226: keep `"reflector": <resolved role>.legacy_reflector()`
//!    for the active role (merger when `merge_partner` is set). Add
//!    `"role_config"` to the input ONLY when `options.roles.is_some()`, so legacy
//!    inputs (and their cache identities) are byte-identical.
//! 6. Engine `hillclimb-engine/src/runtime/mod.rs::validate_gepa_reflector` and
//!    `runtime/real/role.rs` (`ReflectorInput`): keep decoding `reflector`; when
//!    `role_config` is present, decode it as [`RoleConfig`], check
//!    `backend.agent_backend_name()` against `RoleProfile.agent`, apply
//!    `timeout_s`/`model` overrides, and run
//!    `hillclimb_agents::retry::invoke_with_retries` with `retries`.

pub use hillclimb_opt_shared::roles::{EvidenceProfile, RoleBackend, RoleConfig};
use serde::{Deserialize, Serialize};

use crate::Reflector;

/// GEPA role, used to look up a [`RoleConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GepaRole {
    Proposer,
    Merger,
    Analyst,
}

/// Per-role configuration. A struct, not a free map, so an unknown role key
/// (a typo, or the deferred `critic`) is rejected like other `GepaOptions` fields.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GepaRoles {
    pub proposer: RoleConfig,
    /// `None` uses `proposer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub merger: Option<RoleConfig>,
    /// Optional async analyst (Phase 3b). `None` disables analysts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyst: Option<RoleConfig>,
}

impl Default for GepaRoles {
    fn default() -> Self {
        Self::from_legacy_reflector(Reflector::DirectReflector)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RolesError {
    /// `reflector` and `roles.proposer` name different reflector classes.
    ReflectorConflict {
        reflector: Reflector,
        proposer: RoleBackend,
    },
    /// Strict gepa-ai parity allows only the legacy direct reflector.
    StrictRequiresDirect(&'static str),
}

impl std::fmt::Display for RolesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReflectorConflict {
                reflector,
                proposer,
            } => write!(
                f,
                "GEPA reflector {reflector:?} conflicts with roles.proposer backend {proposer:?}"
            ),
            Self::StrictRequiresDirect(detail) => {
                write!(f, "strict GEPA parity requires the direct reflector: {detail}")
            }
        }
    }
}

impl std::error::Error for RolesError {}

impl GepaRoles {
    /// Map the legacy `reflector` value onto roles with identical behaviour.
    #[must_use]
    pub fn from_legacy_reflector(reflector: Reflector) -> Self {
        let config = RoleConfig::from_legacy_reflector(reflector);
        Self {
            proposer: config.clone(),
            merger: Some(config),
            analyst: None,
        }
    }

    /// Effective roles from both option fields. Without `roles`, the legacy
    /// mapping applies. With `roles`, a non-default `reflector` must agree with
    /// `roles.proposer` (the default `direct_reflector` is indistinguishable
    /// from "unset" and therefore never conflicts).
    pub fn resolve(reflector: Reflector, roles: Option<&Self>) -> Result<Self, RolesError> {
        let Some(roles) = roles else {
            return Ok(Self::from_legacy_reflector(reflector));
        };
        if reflector != Reflector::DirectReflector
            && roles.proposer.legacy_reflector() != reflector
        {
            return Err(RolesError::ReflectorConflict {
                reflector,
                proposer: roles.proposer.backend,
            });
        }
        Ok(roles.clone())
    }

    #[must_use]
    pub fn role(&self, role: GepaRole) -> Option<&RoleConfig> {
        match role {
            GepaRole::Proposer => Some(&self.proposer),
            GepaRole::Merger => Some(self.merger.as_ref().unwrap_or(&self.proposer)),
            GepaRole::Analyst => self.analyst.as_ref(),
        }
    }

    /// Strict mode keeps today's single direct reflector, no retries, no analyst.
    pub fn check_strict(&self) -> Result<(), RolesError> {
        let direct = RoleConfig::from_legacy_reflector(Reflector::DirectReflector);
        if self.proposer != direct {
            return Err(RolesError::StrictRequiresDirect("proposer"));
        }
        if self.role(GepaRole::Merger) != Some(&direct) {
            return Err(RolesError::StrictRequiresDirect("merger"));
        }
        if self.analyst.is_some() {
            return Err(RolesError::StrictRequiresDirect("analyst"));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "roles_tests.rs"]
mod tests;
