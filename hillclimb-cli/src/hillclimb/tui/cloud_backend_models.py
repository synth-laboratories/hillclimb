"""Cloud backend targets and endpoint resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

from ..tui_synth_v1 import SynthV1Endpoint

__all__ = ["CloudBackendKind", "CloudBackendResolution", "CloudBackendTarget"]


CloudBackendKind = Literal["prod", "staging", "slot", "custom"]


@dataclass(frozen=True, slots=True)
class CloudBackendTarget:
    """Public, secret-free descriptor for a selectable Synth Cloud backend."""

    name: str
    kind: CloudBackendKind
    url: str
    auth_token_env: Optional[str] = None
    slot_id: Optional[str] = None
    slot_phase: Optional[str] = None
    slot_ready: Optional[bool] = None
    slot_owner: Optional[str] = None
    slot_claim_state: Optional[str] = None
    has_credentials: bool = False
    credential_source: Optional[str] = None
    detail: Optional[str] = None
    reachable: Optional[bool] = None
    probe_status: Optional[int] = None
    probe_detail: Optional[str] = None

    def to_public_dict(
        self, *, active_url: Optional[str] = None, active_name: Optional[str] = None
    ) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary containing zero secret material."""
        norm_self = self.url.rstrip("/")
        norm_active = active_url.rstrip("/") if active_url else None
        is_active = (
            (active_name == self.name) if active_name else (norm_active == norm_self)
        )
        payload: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "url": norm_self,
            "active": is_active,
            "has_credentials": self.has_credentials,
            "credential_source": self.credential_source,
        }
        if self.auth_token_env is not None:
            payload["auth_token_env"] = self.auth_token_env
        if self.slot_id is not None:
            payload["slot_id"] = self.slot_id
            payload["slot_phase"] = self.slot_phase
            payload["slot_ready"] = self.slot_ready
            payload["slot_claim_state"] = self.slot_claim_state
            if self.slot_owner:
                payload["slot_owner"] = self.slot_owner
        if self.detail:
            payload["detail"] = self.detail
        if self.reachable is not None:
            payload["reachable"] = self.reachable
        if self.probe_status is not None:
            payload["probe_status"] = self.probe_status
        if self.probe_detail:
            payload["probe_detail"] = self.probe_detail
        return payload


@dataclass(frozen=True, slots=True)
class CloudBackendResolution:
    """Resolved backend target paired with its ready-to-use `SynthV1Endpoint`."""

    target: CloudBackendTarget
    endpoint: SynthV1Endpoint
    auth_token_env: str
