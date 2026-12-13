"""Wire IDs, RFC 9457 Problem responses, and core synth-v1 lifecycle payload builders."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from secrets import randbits
from typing import TYPE_CHECKING, Any, Mapping
from uuid import UUID

import tomllib

from ..launcher import ALGORITHM_CHOICES, OptimizerType, optimizer_type_for

if TYPE_CHECKING:
    from starlette.requests import Request

__all__ = [
    "API_MAJOR",
    "API_VERSION",
    "CONTRACT_PAYLOAD_KINDS",
    "LIMITS_SCHEMA_VERSION",
    "LOCAL_PROVIDER",
    "LOCAL_SERVICE",
    "MINIMUM_SYNTH_AI_VERSION",
    "RECOMMENDED_SYNTH_AI_VERSION",
    "SwarmsHttpError",
    "build_control_receipt",
    "build_event_page",
    "build_output_page",
    "build_run_allocation",
    "build_run_configuration",
    "build_run_event",
    "build_run_labels",
    "build_run_limits",
    "build_run_message",
    "build_run_message_page",
    "build_run_milestone",
    "build_run_output",
    "build_run_page",
    "build_run_program",
    "build_run_report",
    "build_run_result",
    "build_run_sandboxes",
    "build_run_snapshot",
    "build_run_task_page",
    "build_run_wait",
    "build_version_info",
    "gateway_owner_authorized",
    "decode_wire_id",
    "encode_wire_id",
    "format_decimal_usd",
    "format_money",
    "format_opt_charge",
    "new_uuid7",
    "new_wire_id",
    "problem_payload",
    "problem_response",
    "request_body_hash",
    "resolve_record_optimizer_type",
    "resolve_sandbox_backend",
    "utc_now_ms",
    "utc_now_rfc3339",
    "validate_wire_id",
]

API_VERSION = "1.47.0"
API_MAJOR = 1
MINIMUM_SYNTH_AI_VERSION = "0.43.0"
RECOMMENDED_SYNTH_AI_VERSION = "0.44.2"
LIMITS_SCHEMA_VERSION = "synth.limits-progress.v1"
LOCAL_SERVICE = "hillclimb-local"
LOCAL_PROVIDER = "hillclimb-local"
_WIRE_SUFFIX_RE = re.compile(r"^[A-Za-z0-9_-]{22}$")


def _server_version() -> str:
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if pyproject.is_file():
        try:
            with pyproject.open("rb") as stream:
                proj_version = tomllib.load(stream).get("project", {}).get("version")
            if isinstance(proj_version, str) and proj_version.strip():
                return proj_version.strip()
        except (OSError, ValueError):
            pass
    try:
        return _pkg_version("synth-hillclimb")
    except PackageNotFoundError:
        return "0.1.0"


def build_version_info() -> dict[str, Any]:
    """Build the unauthenticated `synth.api-discovery.v1` payload for `/v1/version`."""
    server_version = _server_version()
    return {
        "schema": "synth.api-discovery.v1",
        "service": "hillclimb-swarms-server",
        "server": {
            "name": LOCAL_SERVICE,
            "version": server_version,
            "channel": "dev",
            "environment": "local",
        },
        "api": {
            "name": "synth.public",
            "major": API_MAJOR,
            "version": API_VERSION,
            "supported_majors": [API_MAJOR],
            "supported_versions": [API_VERSION],
            "swarms_api_version": API_VERSION,
        },
        "client_compatibility": {
            "minimum_synth_ai_version": MINIMUM_SYNTH_AI_VERSION,
            "recommended_synth_ai_version": RECOMMENDED_SYNTH_AI_VERSION,
        },
        "negotiation": {
            "version_header": "Synth-API-Version",
            "major_header": "Synth-API-Major",
            "server_version_header": "Synth-Server-Version",
            "client_header": "X-Synth-Client",
            "discovery_path": "/.well-known/synth-api",
        },
        "build": {
            "version": server_version,
            "channel": "dev",
            "build_time": "local",
            "commit": "local",
            "revision": "local",
            "source_sha256": "local",
            "build_revision": "local",
            "image_digest": "unpinned",
        },
    }


def gateway_owner_authorized(
    request: Request, *, no_auth: bool, owner_token_configured: bool
) -> bool:
    """Use the authenticated gateway owner or an explicitly private Unix socket."""
    if no_auth:
        return request.scope.get("client") is None
    return owner_token_configured and getattr(request.state, "gateway_owner_authenticated", False) is True


class SwarmsHttpError(Exception):
    """Structured HTTP refusal rendered as RFC 9457 `application/problem+json`."""

    def __init__(
        self,
        status: int,
        *,
        code: str,
        title: str,
        detail: str,
        type_uri: str | None = None,
        stage: str = "local_gateway",
        outcome: str = "not_accepted",
        retryable: bool | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {detail}")
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail
        self.type_uri = type_uri or f"urn:synth:error:{code}"
        self.stage = stage
        self.outcome = outcome
        self.retryable = retryable
        self.extra = dict(extra) if extra else {}


def utc_now_rfc3339() -> str:
    """Return current UTC timestamp in RFC 3339 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def utc_now_ms() -> int:
    """Return current UTC Unix epoch time in milliseconds."""
    return int(time.time() * 1000)


def new_uuid7() -> UUID:
    """Generate a monotonic-time UUIDv7."""
    ts_ms = time.time_ns() // 1_000_000
    value = (ts_ms << 80) | (7 << 76) | (randbits(12) << 64) | (2 << 62) | randbits(62)
    return UUID(int=value)


def encode_wire_id(prefix: str, uid: UUID) -> str:
    """Encode a 16-byte UUID into a 22-char URL-safe base64 wire ID with prefix."""
    token = base64.urlsafe_b64encode(uid.bytes).rstrip(b"=").decode("ascii")
    return f"{prefix}_{token}"


def new_wire_id(prefix: str) -> str:
    """Mint a fresh wire ID matching `^{prefix}_[A-Za-z0-9_-]{22}$`."""
    return encode_wire_id(prefix, new_uuid7())


def decode_wire_id(value: str, expected_prefix: str) -> UUID:
    """Decode a wire ID with `expected_prefix` back into its UUID."""
    prefix_token = f"{expected_prefix}_"
    if not isinstance(value, str) or not value.startswith(prefix_token):
        raise ValueError(f"Expected wire ID starting with {prefix_token!r}, got {value!r}")
    body = value[len(prefix_token) :]
    if not _WIRE_SUFFIX_RE.fullmatch(body):
        raise ValueError(f"Invalid wire ID payload for prefix {expected_prefix!r}: {value!r}")
    raw = base64.urlsafe_b64decode(body + "==")
    return UUID(bytes=raw)


def validate_wire_id(value: str, prefix: str) -> str:
    """Validate wire ID syntax and return it unchanged, raising ValueError on mismatch."""
    decode_wire_id(value, prefix)
    return value


def format_decimal_usd(amount: float | Decimal | str) -> str:
    """Format a finite USD decimal without scientific notation (matches Money regex)."""
    try:
        dec = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid USD amount: {amount!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite USD amount: {amount!r}")
    quantized = dec.quantize(Decimal("0.000001"))
    text = format(quantized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def format_money(amount: float | Decimal | str) -> dict[str, str]:
    """Build a strict synth-v1 `Money` wire dict."""
    return {"amount": format_decimal_usd(amount), "currency": "USD"}


def format_opt_charge(amount: float | None, *, final: bool) -> dict[str, Any] | None:
    """Build a `RunCharge` dict or `None` when spend is unmeasured."""
    if amount is None:
        return None
    return {"amount": format_money(amount), "final": bool(final)}


def request_body_hash(payload: Mapping[str, Any] | None) -> str:
    """Compute canonical SHA-256 hex digest of a request payload for idempotency checks."""
    canonical = json.dumps(payload or {}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def problem_payload(
    status: int,
    *,
    type_uri: str,
    title: str,
    detail: str,
    code: str,
    instance: str = "urn:hillclimb:request",
    stage: str = "local_gateway",
    outcome: str = "not_accepted",
    retryable: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an RFC 9457 Problem dict conforming strictly to `synth_ai` `Problem`."""
    doc: dict[str, Any] = {
        "type": type_uri,
        "title": title,
        "status": int(status),
        "detail": detail,
        "instance": instance,
        "code": code,
        "service": LOCAL_SERVICE,
        "stage": stage,
        "outcome": outcome,
    }
    if retryable is not None:
        doc["retryable"] = bool(retryable)
    if extra:
        for key, value in extra.items():
            if value is not None:
                doc[key] = value
    return doc


def problem_response(
    status: int,
    *,
    type_uri: str,
    title: str,
    detail: str,
    code: str,
    instance: str = "urn:hillclimb:request",
    stage: str = "local_gateway",
    outcome: str = "not_accepted",
    retryable: bool | None = None,
    extra: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> Any:
    """Return an HTTP JSONResponse with `application/problem+json` media type."""
    from fastapi.responses import JSONResponse

    body = problem_payload(
        status,
        type_uri=type_uri,
        title=title,
        detail=detail,
        code=code,
        instance=instance,
        stage=stage,
        outcome=outcome,
        retryable=retryable,
        extra=extra,
    )
    return JSONResponse(
        status_code=int(status),
        content=body,
        media_type="application/problem+json",
        headers=dict(headers) if headers else None,
    )


def resolve_record_optimizer_type(record: Mapping[str, Any]) -> str:
    """Resolve `specialty` or `autoresearch` for a persisted run record."""
    valid = {OptimizerType.SPECIALTY.value, OptimizerType.AUTORESEARCH.value}
    for container in (record, record.get("config"), record.get("metadata")):
        if isinstance(container, Mapping):
            raw = container.get("optimizer_type")
            if isinstance(raw, str) and raw.strip().lower() in valid:
                return raw.strip().lower()
    algo = str(record.get("algorithm") or "").strip().lower()
    if algo in ALGORITHM_CHOICES:
        return optimizer_type_for(algo).value
    profile = str(record.get("profile") or "").strip().lower()
    if profile.startswith("specialty-"):
        stripped = profile.removeprefix("specialty-")
        if stripped in ALGORITHM_CHOICES:
            return optimizer_type_for(stripped).value
        return OptimizerType.SPECIALTY.value
    return OptimizerType.AUTORESEARCH.value


def _resolved_optimizer_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    config = record.get("config") or {}
    raw_opt = config.get("optimizer")
    topology, version, reason = "swarms_v2", 1, "environment_default"
    params: dict[str, Any] = {}
    if isinstance(raw_opt, Mapping):
        raw_topo = str(raw_opt.get("topology") or "swarms_v2")
        topology = raw_topo if raw_topo in {"swarms_v2", "fork_flush"} else "swarms_v2"
        version = max(1, int(raw_opt.get("version") or 1))
        reason = "explicit_pin"
        raw_params = raw_opt.get("params")
        if isinstance(raw_params, Mapping):
            for key in ("max_tasks", "max_repairs_per_task", "branches", "exploit_bps"):
                if raw_params.get(key) is not None:
                    params[key] = int(raw_params[key])
    digest = "sha256:" + hashlib.sha256(
        f"{record['topology']}:{record['algorithm']}:{version}".encode("utf-8")
    ).hexdigest()
    return {
        "topology": topology,
        "version": version,
        "optimizer_type": resolve_record_optimizer_type(record),
        "params": params,
        "reason": reason,
        "definition_digest": digest,
    }


def resolve_sandbox_backend(
    record: Mapping[str, Any],
    *,
    sandboxes: list[Mapping[str, Any]] | None = None,
) -> str:
    """Resolve the execution sandbox backend (`docker`, `modal`, `local`) separate from gateway origin."""
    if sandboxes:
        for sb in sandboxes:
            if not isinstance(sb, Mapping):
                continue
            profile = sb.get("profile")
            for candidate in (
                sb.get("backend"),
                sb.get("sandbox_backend"),
                profile.get("provider") if isinstance(profile, Mapping) else None,
                profile.get("backend") if isinstance(profile, Mapping) else None,
                sb.get("provider"),
            ):
                if isinstance(candidate, str) and candidate.strip():
                    low = candidate.strip().lower()
                    if low not in {"—", LOCAL_PROVIDER}:
                        return low

    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    live_slots = metadata.get("live_slots")
    if isinstance(live_slots, list):
        for slot in live_slots:
            if isinstance(slot, Mapping):
                sb_backend = slot.get("sandbox_backend")
                if isinstance(sb_backend, str) and sb_backend.strip():
                    return sb_backend.strip().lower()
    for key in ("sandbox_backend", "execution_backend", "backend"):
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()

    cfg = record.get("config") if isinstance(record.get("config"), Mapping) else {}
    resolved_plan = cfg.get("resolved_plan") if isinstance(cfg.get("resolved_plan"), Mapping) else {}
    target_cfg = cfg.get("target") if isinstance(cfg.get("target"), Mapping) else {}
    for container in (cfg, resolved_plan, target_cfg):
        for key in ("sandbox_backend", "execution_backend", "backend"):
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return "local"


def build_run_snapshot(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project a persisted run record into a strict `RunSnapshot` payload."""
    opt_type = resolve_record_optimizer_type(record)
    metadata = dict(record.get("metadata") or {})
    metadata.setdefault("hillclimb_run_id", str(record["hillclimb_run_id"]))
    metadata.setdefault("hillclimb_topology", str(record["topology"]))
    metadata.setdefault("hillclimb_algorithm", str(record["algorithm"]))
    metadata.setdefault("gateway_origin", "local")
    metadata.setdefault("sandbox_backend", resolve_sandbox_backend(record))
    metadata.setdefault("hillclimb_profile", str(record["profile"]))
    metadata.setdefault("optimizer_type", opt_type)
    goal_message = str(record.get("goal_message") or "").strip()
    if goal_message:
        metadata.setdefault("goal_message", goal_message)
    if record.get("best_score") is not None:
        metadata["best_score"] = record["best_score"]
    if record.get("seed_score") is not None:
        metadata["seed_score"] = record["seed_score"]
    if record.get("total_tokens") is not None:
        metadata["total_tokens"] = int(record["total_tokens"])
    if record.get("metric_calls") is not None:
        metadata["metric_calls"] = int(record["metric_calls"])
    if (cutoff := record.get("wall_cutoff")) is not None:
        metadata["wall_cutoff"] = cutoff
        metadata["stop_reason"] = "wall_time_seconds_max"
    result_summary = record.get("result_summary")
    if isinstance(result_summary, Mapping):
        if isinstance(result_summary.get("stop_reason"), str):
            metadata["stop_reason"] = result_summary["stop_reason"]
        if isinstance(result_summary.get("model_usage"), list) and result_summary["model_usage"]:
            metadata["model_usage"] = result_summary["model_usage"]
        if isinstance(result_summary.get("temper"), Mapping):
            metadata["temper"] = dict(result_summary["temper"])
        if result_summary.get("wall_seconds") is not None:
            metadata.setdefault("wall_seconds", result_summary["wall_seconds"])

    accounting_final = bool(record["accounting_final"])
    cfg = record.get("config") or {}
    resolved_plan = cfg.get("resolved_plan")
    if isinstance(resolved_plan, Mapping):
        spec_id = resolved_plan.get("topology_spec_id")
        if isinstance(spec_id, str) and spec_id.strip():
            metadata.setdefault("topology_spec_id", spec_id.strip())
    raw_objs = cfg.get("objectives")
    if isinstance(raw_objs, list) and raw_objs:
        seed_objs = [item for item in raw_objs if isinstance(item, Mapping)]
    else:
        seed_objs = [
            {"id": str(s), "sensor_id": str(s), "direction": "maximize"}
            for s in (cfg.get("sensors") or ["reward"])
        ]
    objectives_list = [_project_run_objective(item) for item in seed_objs]
    guidance_cov: list[dict[str, Any]] = []
    for idx, g_item in enumerate(record.get("guidance") or ()):
        if isinstance(g_item, Mapping):
            guidance_cov.append(
                {
                    "id": str(g_item.get("id") or f"g-{idx + 1}"),
                    "status": "projected",
                }
            )
        elif isinstance(g_item, str) and g_item.strip():
            guidance_cov.append({"id": f"g-{idx + 1}", "status": "projected"})

    snap: dict[str, Any] = {
        "run_id": str(record["run_id"]),
        "api_version": API_VERSION,
        "state": str(record["state"]),
        "optimizer_type": opt_type,
        "model": str(record["model"]),
        "provider": str(record["provider"]),
        "labels": dict(record.get("labels") or {}),
        "labels_revision": int(record["labels_revision"]),
        "limits_revision": int(record["limits_revision"]),
        "objectives": objectives_list,
        "objectives_read": "ok",
        "guidance_coverage": guidance_cov,
        "metadata": metadata,
        "result_available": bool(record["result_available"]),
        "execution_closed": bool(record["execution_closed"]),
        "accounting_final": accounting_final,
        "cleanup_complete": bool(record["cleanup_complete"]),
        "problems": [],
        "problems_observed": True,
        "charge": format_opt_charge(record.get("spent_usd"), final=accounting_final),
        "optimizer": _resolved_optimizer_payload(record),
        "created_at": str(record["created_at"]),
        "started_at": record.get("started_at"),
        "closed_at": record.get("closed_at"),
    }
    if record.get("control") is not None:
        snap["control"] = dict(record["control"])
    if record.get("pause") is not None:
        snap["pause"] = dict(record["pause"])
    if record.get("failure") is not None:
        snap["failure"] = record["failure"]
    return snap


def build_run_page(
    items: list[dict[str, Any]], *, has_more: bool, next_cursor: str | None
) -> dict[str, Any]:
    """Build a strict `RunPage` response payload."""
    doc: dict[str, Any] = {"items": items, "has_more": bool(has_more)}
    if next_cursor is not None:
        doc["next_cursor"] = next_cursor
    return doc


# Event kinds whose `RunEvent.payload` the synth-v1 contract declares (synth-ai
# 0.44.2 `RunEvent.payload` discriminator). The SDK refuses a non-null payload on
# any other kind, so local extension kinds carry their data as top-level fields.
CONTRACT_PAYLOAD_KINDS = frozenset({
    "objective.progress",
    "objective.claimed",
    "objective.created",
    "objective.revised",
    "objective.revision_approved",
    "objective.not_applicable",
    "objective.answered",
    "objective.answer_exported",
    "objective.verified",
    "objective.rejected",
    "objective.partial",
    "limits.revised",
    "limit.reached",
    "run.paused",
    "run.resumed",
    "limit.warning",
    "actor.parked",
    "actor.unparked",
    "run.message.accepted",
    "run.message.delivered",
    "run.message.disposed",
    "run.message.expired",
    "run.message.posted",
    "approval.requested",
    "approval.decided",
    "research.artifact_published",
    "research.experiment_created",
    "research.experiment_revised",
    "research.trial_logged",
    "research.hypothesis_created",
    "research.correction_recorded",
    "research.log_appended",
    "sandbox_service.ready",
    "sandbox_service.refused",
    "sandbox_service.invoked",
    "sandbox_service.revoked",
    "sandbox_service.torn_down",
    "cold_scorer.ready",
    "cold_scorer.refused",
    "trial_child.ready",
    "trial_child.refused",
    "rollout.progress",
    "target.visual",
    "actor.action",
    "owner.observation",
    "resource.observation",
    "timer.fired",
    "effect.cancelled",
    "paused",
    "resumed",
    "cancel_requested",
    "usage_updated",
})


def build_run_event(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunEvent` response payload.

    Contract kinds keep `payload`; extension kinds send `payload: null` and lift
    payload fields to the top level, where envelope fields always win.
    """
    kind = str(row["kind"])
    payload = row.get("payload")
    doc: dict[str, Any] = {
        "event_id": str(row["event_id"]),
        "run_id": str(row["run_id"]),
        "sequence": int(row["sequence"]),
        "kind": kind,
        "original_kind": str(row["original_kind"]),
        "usage": row.get("usage"),
        "observed_at": row.get("observed_at"),
        "approval_id": row.get("approval_id"),
        "payload": payload if kind in CONTRACT_PAYLOAD_KINDS else None,
    }
    lifted = payload if kind not in CONTRACT_PAYLOAD_KINDS and isinstance(payload, Mapping) else {}
    extra = row.get("extra")
    for fields in (lifted, extra if isinstance(extra, Mapping) else {}):
        for key, value in fields.items():
            if key not in doc:
                doc[key] = value
    return doc


def build_event_page(
    items: list[dict[str, Any]],
    *,
    has_more: bool,
    next_cursor: str | None,
    resume_cursor: str | None,
) -> dict[str, Any]:
    """Build a strict `EventPage` response payload."""
    doc: dict[str, Any] = {
        "items": items,
        "has_more": bool(has_more),
        "resume_cursor": resume_cursor,
    }
    if next_cursor is not None:
        doc["next_cursor"] = next_cursor
    return doc


def build_run_milestone(
    record: Mapping[str, Any], *, milestone: str, final: bool
) -> dict[str, Any]:
    """Build a strict `RunMilestone` SSE frame payload."""
    return {
        "milestone": milestone,
        "run_id": str(record["run_id"]),
        "state": str(record["state"]),
        "execution_closed": bool(record["execution_closed"]),
        "accounting_final": bool(record["accounting_final"]),
        "cleanup_complete": bool(record["cleanup_complete"]),
        "result_available": bool(record["result_available"]),
        "failure": record.get("failure"),
        "final": bool(final),
    }


def build_run_wait(outcome: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunWait` response payload."""
    return {"outcome": outcome, "run": build_run_snapshot(record)}


def build_control_receipt(
    operation_id: str,
    record: Mapping[str, Any],
    *,
    command: str,
    state: str,
    reason: str,
) -> dict[str, Any]:
    """Build a strict `RunControlReceipt` response payload."""
    return {
        "operation_id": operation_id,
        "resource_id": str(record["run_id"]),
        "state": state,
        "command": command,
        "reason": reason,
        "execution_closed": bool(record["execution_closed"]),
        "accounting_final": bool(record["accounting_final"]),
        "cleanup_complete": bool(record["cleanup_complete"]),
    }


def build_run_labels(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunLabels` response payload."""
    return {
        "labels": dict(record.get("labels") or {}),
        "revision": int(record["labels_revision"]),
    }


from .wire_objectives import _project_run_objective as _project_run_objective
from .wire_views import (  # noqa: E402
    build_output_page,
    build_run_allocation,
    build_run_configuration,
    build_run_limits,
    build_run_message,
    build_run_message_page,
    build_run_output,
    build_run_program,
    build_run_report,
    build_run_result,
    build_run_sandboxes,
    build_run_task_page,
)
