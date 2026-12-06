"""Cold scorer preparation & Rhodes deployment readiness readback contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
import re
from typing import Any

from .direct_sandboxes import (
    DirectSandboxReadState,
    classify_directory_conditions,
    parse_readback_envelope_status,
    validate_page_envelope,
    validate_refusal_code,
    validate_safe_label,
    validate_timestamp_offset,
)

__all__ = [
    "ScorerDeploymentRecord",
    "ScorerDeploymentState",
    "ScorerReadinessDirectory",
    "classify_scorer_deployment_state",
]

_DIGEST_RE = re.compile(r"[A-Za-z0-9:._-]{8,256}")
_MAX_PAGE_SIZE = 100

_PLACEMENT_CODES = frozenset(
    {
        "execution_offer_unqualified",
        "execution_offer_not_whitelisted",
        "sandbox_option_ambiguous",
        "sandbox_option_descriptor_skew",
        "sandbox_option_stale",
        "execution_adapter_limits_unsupported",
        "unsupported_disk_guarantee",
        "placement_rejected",
        "capacity_unavailable",
        "rhodes_deployment_network_refused",
        "execution_compute_hold_required",
    }
)
_BUILD_CODES = frozenset(
    {
        "deployment_build_failed",
        "execution_artifact_unverified",
        "execution_artifact_reference_unsupported",
        "execution_artifact_platform_mismatch",
        "execution_requirements_digest_mismatch",
        "execution_package_command_mismatch",
        "execution_package_metadata_too_large",
    }
)
_READINESS_CODES = frozenset(
    {
        "deployment_execution_interrupted",
        "private_service_readiness_unverified",
        "readiness_failed",
        "deployment_readiness_timeout",
        "deployment_unready",
    }
)
_INVALID_SCORE_CODES = frozenset(
    {
        "invalid_score",
        "score_invalid",
        "non_finite_score",
        "execution_verifier_phase_missing",
        "execution_verifier_phase_invalid",
        "execution_verifier_receipt_mismatch",
        "verifier_refused",
    }
)


class ScorerDeploymentState(StrEnum):
    PREPARING = "preparing"
    BUILDING = "building"
    VERIFYING = "verifying"
    READY = "ready"
    PLACEMENT_REJECTED = "placement_rejected"
    BUILD_FAILED = "build_failed"
    READINESS_FAILED = "readiness_failed"
    INVALID_SCORE = "invalid_score"
    REFUSED = "refused"
    UNKNOWN = "unknown"


def classify_scorer_deployment_state(
    raw_state: object,
    *,
    error_code: str | None = None,
    stage: str | None = None,
    failure_kind: object = None,
) -> ScorerDeploymentState:
    """Resolve preparation/build/readiness/placement/invalid-score states without conflation."""
    for explicit in (failure_kind, raw_state):
        if isinstance(explicit, str):
            norm = explicit.strip().lower()
            if norm in (
                ScorerDeploymentState.PLACEMENT_REJECTED,
                ScorerDeploymentState.BUILD_FAILED,
                ScorerDeploymentState.READINESS_FAILED,
                ScorerDeploymentState.INVALID_SCORE,
            ):
                return ScorerDeploymentState(norm)

    code_norm = error_code.strip().lower() if isinstance(error_code, str) else ""
    stage_norm = stage.strip().lower() if isinstance(stage, str) else ""

    if code_norm in _PLACEMENT_CODES or (
        stage_norm in ("placement", "scoring_dispatch") and (code_norm or raw_state in ("failed", "refused"))
    ):
        return ScorerDeploymentState.PLACEMENT_REJECTED
    if (
        code_norm in _INVALID_SCORE_CODES
        or "invalid_score" in code_norm
        or "score_invalid" in code_norm
        or "execution_verifier_" in code_norm
        or stage_norm in ("scoring", "verifier")
    ):
        if code_norm or raw_state in ("failed", "refused", "invalid_score"):
            return ScorerDeploymentState.INVALID_SCORE
    if (
        code_norm in _BUILD_CODES
        or code_norm.startswith("build_")
        or code_norm.startswith("deployment_build_")
        or code_norm.startswith("rhodes_deployment_inputs_")
        or code_norm.startswith("rhodes_deployment_inline_")
        or stage_norm == "build"
    ):
        return ScorerDeploymentState.BUILD_FAILED
    if (
        code_norm in _READINESS_CODES
        or "readiness" in code_norm
        or "unready" in code_norm
        or "unreachable" in code_norm
        or stage_norm == "readiness"
    ):
        return ScorerDeploymentState.READINESS_FAILED

    if isinstance(raw_state, str):
        norm = raw_state.strip().lower()
        if norm in ("preparing", "pending", "queued", "accepted"):
            return ScorerDeploymentState.PREPARING
        if norm == "building":
            return ScorerDeploymentState.BUILDING
        if norm == "verifying":
            return ScorerDeploymentState.VERIFYING
        if norm == "ready":
            return ScorerDeploymentState.READY
        if norm in ("refused", "failed"):
            return ScorerDeploymentState.REFUSED
        if norm == "unknown":
            return ScorerDeploymentState.UNKNOWN
    raise ValueError(f"unsupported scorer deployment state {raw_state!r}")


def _opt_digest(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    cleaned = validate_safe_label(value, field=field, max_len=256)
    if _DIGEST_RE.fullmatch(cleaned) is None:
        raise ValueError(f"invalid {field}")
    return cleaned


def _opt_label(value: object, *, field: str, max_len: int = 128) -> str | None:
    if value is None:
        return None
    return validate_safe_label(value, field=field, max_len=max_len)


@dataclass(frozen=True, slots=True)
class ScorerDeploymentRecord:
    pool_id: str
    task_id: str
    state: ScorerDeploymentState
    deployment_revision: str | None = None
    build_digest: str | None = None
    deployment_id: str | None = None
    package_digest: str | None = None
    source_content_hash: str | None = None
    image_ref: str | None = None
    interface_mode: str | None = None
    provider: str | None = None
    offer_id: str | None = None
    error_code: str | None = None
    stage: str | None = None
    failure_detail: str | None = None
    updated_at: str | None = None

    @property
    def identity(self) -> str:
        return self.deployment_id or f"{self.pool_id}:{self.task_id}"

    @classmethod
    def from_payload(cls, payload: object) -> ScorerDeploymentRecord:
        if not isinstance(payload, Mapping):
            raise TypeError("each scorer deployment must be an object")
        pool_id = validate_safe_label(payload.get("pool_id"), field="scorer.pool_id")
        task_id = validate_safe_label(payload.get("task_id"), field="scorer.task_id")
        raw_error = payload.get("error_code") if payload.get("error_code") is not None else (
            payload.get("refusal_code") if payload.get("refusal_code") is not None else payload.get("error")
        )
        error_code = (
            validate_refusal_code(raw_error, field="scorer.error_code")
            if raw_error not in (None, "")
            else None
        )
        stage = _opt_label(payload.get("stage"), field="scorer.stage")
        raw_state = payload.get("state") if payload.get("state") is not None else (
            payload.get("status") if payload.get("status") is not None else payload.get("readiness")
        )
        state = classify_scorer_deployment_state(
            raw_state,
            error_code=error_code,
            stage=stage,
            failure_kind=payload.get("failure_kind"),
        )
        updated_at = (
            validate_timestamp_offset(payload["updated_at"], field="scorer.updated_at")
            if payload.get("updated_at") is not None
            else None
        )
        return cls(
            pool_id=pool_id,
            task_id=task_id,
            state=state,
            deployment_revision=_opt_label(payload.get("deployment_revision"), field="deployment_revision"),
            build_digest=_opt_digest(
                payload.get("build_digest") if payload.get("build_digest") is not None else payload.get("resolved_image_digest"),
                field="build_digest",
            ),
            deployment_id=_opt_label(payload.get("deployment_id"), field="deployment_id"),
            package_digest=_opt_digest(
                payload.get("package_digest") if payload.get("package_digest") is not None else payload.get("scoring_package_digest"),
                field="package_digest",
            ),
            source_content_hash=_opt_digest(payload.get("source_content_hash"), field="source_content_hash"),
            image_ref=_opt_label(payload.get("image_ref"), field="image_ref", max_len=256),
            interface_mode=_opt_label(payload.get("interface_mode"), field="interface_mode"),
            provider=_opt_label(payload.get("provider"), field="provider"),
            offer_id=_opt_label(payload.get("offer_id"), field="offer_id"),
            error_code=error_code,
            stage=stage,
            failure_detail=_opt_label(
                payload.get("failure_detail") if payload.get("failure_detail") is not None else payload.get("detail"),
                field="failure_detail",
                max_len=240,
            ),
            updated_at=updated_at,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "task_id": self.task_id,
            "state": self.state.value,
            "deployment_revision": self.deployment_revision,
            "build_digest": self.build_digest,
            "deployment_id": self.deployment_id,
            "package_digest": self.package_digest,
            "source_content_hash": self.source_content_hash,
            "image_ref": self.image_ref,
            "interface_mode": self.interface_mode,
            "provider": self.provider,
            "offer_id": self.offer_id,
            "error_code": self.error_code,
            "stage": self.stage,
            "failure_detail": self.failure_detail,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True, slots=True)
class ScorerReadinessDirectory:
    state: DirectSandboxReadState
    items: tuple[ScorerDeploymentRecord, ...] = ()
    truncated: bool | None = None
    next_after: str | None = None
    refusal_code: str | None = None

    @property
    def is_empty(self) -> bool:
        return (
            self.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE)
            and not self.items
            and self.truncated is not True
        )

    @property
    def surface_conditions(self) -> tuple[str, ...]:
        return classify_directory_conditions(
            self.state, item_count=len(self.items), truncated=self.truncated
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "conditions": list(self.surface_conditions),
            "items": [item.to_payload() for item in self.items],
            "truncated": self.truncated,
            "next_after": self.next_after,
            "refusal_code": self.refusal_code,
        }

    @classmethod
    def from_bundle(
        cls,
        payload: Mapping[str, Any] | None,
        *,
        read_status: object = None,
    ) -> ScorerReadinessDirectory | None:
        if (explicit_err := parse_readback_envelope_status(read_status)) is not None:
            refusal_code = None
            if explicit_err is DirectSandboxReadState.REFUSED and isinstance(payload, Mapping):
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                if raw_ref is not None:
                    try:
                        refusal_code = validate_refusal_code(raw_ref)
                    except ValueError:
                        return cls(DirectSandboxReadState.INVALID_RESPONSE)
            return cls(explicit_err, refusal_code=refusal_code)
        if payload is None:
            return None
        try:
            if not isinstance(payload, Mapping):
                raise TypeError("scorer readiness payload must be an object")
            raw_status = payload.get("status")
            if raw_status is None and "items" not in payload and payload.get("pool_id") is None:
                raw_status = payload.get("state") or payload.get("readiness")
            if raw_status == DirectSandboxReadState.REFUSED and "pool_id" not in payload:
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                code = validate_refusal_code(raw_ref) if raw_ref is not None else None
                return cls(DirectSandboxReadState.REFUSED, refusal_code=code)
            if raw_status == DirectSandboxReadState.MISSING:
                return cls(DirectSandboxReadState.MISSING)
            if raw_status in (
                DirectSandboxReadState.TEMPORARILY_UNAVAILABLE,
                DirectSandboxReadState.ACCESS_DENIED,
            ):
                return cls(DirectSandboxReadState(str(raw_status)))

            if "items" in payload:
                items = payload.get("items")
                if not isinstance(items, list) or len(items) > _MAX_PAGE_SIZE:
                    raise ValueError("invalid scorer deployments item array")
                rows = tuple(ScorerDeploymentRecord.from_payload(item) for item in items)
                if len({row.identity for row in rows}) != len(rows):
                    raise ValueError("duplicate scorer deployment identity")
                truncated, next_after = validate_page_envelope(
                    payload,
                    extract_cursor_id=lambda v: validate_safe_label(v, field="scorer.next_after"),
                    item_ids=[row.identity for row in rows],
                    default_truncated_when_omitted=True,
                )
                return cls(DirectSandboxReadState.AVAILABLE, rows, truncated, next_after)

            single = ScorerDeploymentRecord.from_payload(payload)
            return cls(DirectSandboxReadState.AVAILABLE, (single,), False, None)
        except (TypeError, ValueError):
            return cls(DirectSandboxReadState.INVALID_RESPONSE)

    def mark_stale(self) -> ScorerReadinessDirectory:
        if self.state is DirectSandboxReadState.AVAILABLE:
            return replace(self, state=DirectSandboxReadState.STALE)
        return self
