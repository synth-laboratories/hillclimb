"""Strict StrEnum vocabularies, fail-closed parsers, and formatting helpers for TUI models."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
import math
import re
from typing import Optional
from urllib.parse import urlsplit  # noqa: F401 - available for companion validators

from .launcher import OptimizerType, optimizer_type_for

__all__ = [
    "CloudAuthState",
    "ConnectionState",
    "FieldAvailability",
    "LimitDimension",
    "RunLifecycleState",
    "RunOrigin",
    "SandboxLifecycleState",
    "SourceKind",
    "TAB_ORDER",
    "TuiTab",
    "WorkerLifecycleState",
    "_sanitize_terminal_text",
    "estimate_run_spend",
    "format_optional_duration",
    "format_optional_number",
    "format_optional_usd",
    "format_usd_measured",
    "optional_finite_float",
    "optional_non_negative_int",
    "parse_lifecycle_state",
    "parse_optimizer_type_strict",
    "parse_sandbox_lifecycle_state",
    "parse_source_kind",
    "parse_worker_lifecycle_state",
    "validate_source_name",
]

_SOURCE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class RunOrigin(StrEnum):
    LOCAL_DAEMON = "local_daemon"
    LOCAL_AR_BRIDGE = "local_ar"
    CLOUD_SWARMS = "cloud_swarms"
    SELF_HOSTED = "self_hosted"

    @property
    def badge(self) -> str:
        if self is RunOrigin.CLOUD_SWARMS:
            return "CLOUD"
        if self is RunOrigin.SELF_HOSTED:
            return "SELF-HOSTED"
        return "LOCAL"


class SourceKind(StrEnum):
    """Explicit deployment kind for a named monitoring source profile."""

    LOCAL = "local"
    CLOUD = "cloud"
    SELF_HOSTED = "self_hosted"


def validate_source_name(raw: object) -> str:
    """Validate a source profile name; forbids whitespace and ':' so canonical IDs stay bijective."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"source_name must be a non-empty string, got {raw!r}")
    if raw != raw.strip() or not _SOURCE_NAME_RE.match(raw):
        raise ValueError(
            f"invalid source_name {raw!r}; expected [A-Za-z0-9][A-Za-z0-9._-]{{0,63}} without ':' or whitespace"
        )
    return raw


def parse_source_kind(raw: object) -> SourceKind:
    """Parse a SourceKind fail-closed; raises ValueError on unknown values."""
    if isinstance(raw, SourceKind):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"missing or non-string source kind: {raw!r}")
    normalized = raw.strip().lower().replace("-", "_")
    try:
        return SourceKind(normalized)
    except ValueError as exc:
        valid = tuple(item.value for item in SourceKind)
        raise ValueError(f"unknown source kind {raw!r}; expected one of {valid}") from exc


class RunLifecycleState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    IN_DOUBT = "in_doubt"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in {
            RunLifecycleState.COMPLETED,
            RunLifecycleState.PARTIAL,
            RunLifecycleState.FAILED,
            RunLifecycleState.CANCELLED,
        }


class WorkerLifecycleState(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    RUNNING = "running"
    PAUSED = "paused"
    IN_DOUBT = "in_doubt"
    COMPLETED = "completed"
    CLOSED = "closed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STOPPED = "stopped"
    TERMINATED = "terminated"
    DISQUALIFIED = "disqualified"
    REJECTED = "rejected"
    ERROR = "error"

    @property
    def is_active(self) -> bool:
        return self in {WorkerLifecycleState.ACTIVE, WorkerLifecycleState.RUNNING}

    @property
    def is_terminal(self) -> bool:
        return self in {
            WorkerLifecycleState.COMPLETED,
            WorkerLifecycleState.CLOSED,
            WorkerLifecycleState.FAILED,
            WorkerLifecycleState.CANCELLED,
            WorkerLifecycleState.STOPPED,
            WorkerLifecycleState.TERMINATED,
            WorkerLifecycleState.DISQUALIFIED,
            WorkerLifecycleState.REJECTED,
            WorkerLifecycleState.ERROR,
        }


class SandboxLifecycleState(StrEnum):
    PENDING = "pending"
    STARTING = "starting"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    DESTROYED = "destroyed"
    TERMINATED = "terminated"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {
            SandboxLifecycleState.STOPPED,
            SandboxLifecycleState.DESTROYED,
            SandboxLifecycleState.TERMINATED,
            SandboxLifecycleState.FAILED,
        }


class FieldAvailability(StrEnum):
    AVAILABLE = "available"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    STALE = "stale"


class ConnectionState(StrEnum):
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    DEGRADED = "degraded"
    OFFLINE = "offline"


class CloudAuthState(StrEnum):
    UNCONFIGURED = "unconfigured"
    VALID = "valid"
    INVALID_KEY = "invalid_key"
    MISSING_KEY = "missing_key"
    UNREACHABLE = "unreachable"


class TuiTab(StrEnum):
    OVERVIEW = "overview"
    ALGO = "algo"
    RESEARCH_LOG = "research_log"
    EVENTS = "events"
    OUTPUTS = "outputs"
    BOXES = "boxes"


class LimitDimension(StrEnum):
    """Run limit dimensions the TUI tracks progress against."""

    SPEND = "spend"
    WALL_TIME = "wall_time"
    STEPS = "steps"
    TOKENS = "tokens"
    EVALUATIONS = "evaluations"


TAB_ORDER: tuple[TuiTab, ...] = (
    TuiTab.OVERVIEW,
    TuiTab.ALGO,
    TuiTab.RESEARCH_LOG,
    TuiTab.EVENTS,
    TuiTab.OUTPUTS,
    TuiTab.BOXES,
)

_LIFECYCLE_ALIASES: Mapping[str, RunLifecycleState] = {
    "starting": RunLifecycleState.PENDING,
    "queued": RunLifecycleState.PENDING,
    "created": RunLifecycleState.PENDING,
    "pausing": RunLifecycleState.PAUSED,
    "cancelling": RunLifecycleState.RUNNING,
    "stopped": RunLifecycleState.CANCELLED,
}


def parse_lifecycle_state(raw: object) -> RunLifecycleState:
    """Parse a lifecycle state string fail-closed; raises ValueError on unknown values."""
    if isinstance(raw, RunLifecycleState):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"missing or non-string lifecycle state: {raw!r}")
    normalized = raw.strip().lower()
    if normalized in _LIFECYCLE_ALIASES:
        return _LIFECYCLE_ALIASES[normalized]
    try:
        return RunLifecycleState(normalized)
    except ValueError as exc:
        valid = tuple(item.value for item in RunLifecycleState)
        raise ValueError(f"unknown lifecycle state {raw!r}; expected one of {valid}") from exc


_WORKER_LIFECYCLE_ALIASES: Mapping[str, WorkerLifecycleState] = {
    "ok": WorkerLifecycleState.COMPLETED,
    "done": WorkerLifecycleState.COMPLETED,
    "succeeded": WorkerLifecycleState.COMPLETED,
    "queued": WorkerLifecycleState.PENDING,
    "planned": WorkerLifecycleState.PENDING,
    "starting": WorkerLifecycleState.PENDING,
    "created": WorkerLifecycleState.PENDING,
    "verifying": WorkerLifecycleState.RUNNING,
    "canceled": WorkerLifecycleState.CANCELLED,
    "aborted": WorkerLifecycleState.CANCELLED,
    "timed_out": WorkerLifecycleState.FAILED,
    "exited": WorkerLifecycleState.STOPPED,
}


def parse_worker_lifecycle_state(raw: object) -> WorkerLifecycleState:
    """Parse a worker lifecycle state fail-closed; raises ValueError on unknown values."""
    if isinstance(raw, WorkerLifecycleState):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"missing or non-string worker lifecycle state: {raw!r}")
    normalized = raw.strip().lower()
    if normalized in _WORKER_LIFECYCLE_ALIASES:
        return _WORKER_LIFECYCLE_ALIASES[normalized]
    try:
        return WorkerLifecycleState(normalized)
    except ValueError as exc:
        valid = tuple(item.value for item in WorkerLifecycleState)
        raise ValueError(
            f"unknown worker lifecycle state {raw!r}; expected one of {valid}"
        ) from exc


_SANDBOX_LIFECYCLE_ALIASES: Mapping[str, SandboxLifecycleState] = {
    "creating": SandboxLifecycleState.STARTING,
    "provisioning": SandboxLifecycleState.STARTING,
    "queued": SandboxLifecycleState.PENDING,
    "requested": SandboxLifecycleState.PENDING,
    "created": SandboxLifecycleState.STARTING,
    "unobserved": SandboxLifecycleState.PENDING,
    "active": SandboxLifecycleState.RUNNING,
    "terminating": SandboxLifecycleState.STOPPING,
    "destroying": SandboxLifecycleState.STOPPING,
    "retained": SandboxLifecycleState.STOPPED,
    "never_allocated": SandboxLifecycleState.STOPPED,
    "never_created": SandboxLifecycleState.STOPPED,
    "not_requested": SandboxLifecycleState.STOPPED,
    "deleted": SandboxLifecycleState.DESTROYED,
    "never_started": SandboxLifecycleState.FAILED,
    "error": SandboxLifecycleState.FAILED,
}


def parse_sandbox_lifecycle_state(raw: object) -> SandboxLifecycleState:
    """Parse a sandbox lifecycle state fail-closed; raises ValueError on unknown values."""
    if isinstance(raw, SandboxLifecycleState):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"missing or non-string sandbox lifecycle state: {raw!r}")
    normalized = raw.strip().lower()
    if normalized in _SANDBOX_LIFECYCLE_ALIASES:
        return _SANDBOX_LIFECYCLE_ALIASES[normalized]
    try:
        return SandboxLifecycleState(normalized)
    except ValueError as exc:
        valid = tuple(item.value for item in SandboxLifecycleState)
        raise ValueError(
            f"unknown sandbox lifecycle state {raw!r}; expected one of {valid}"
        ) from exc


def parse_optimizer_type_strict(
    declared: object,
    *,
    algorithm_id: Optional[str] = None,
) -> OptimizerType:
    """Resolve OptimizerType fail-closed from explicit field or canonical algorithm_id."""
    if isinstance(declared, OptimizerType):
        return declared
    if declared is not None:
        if not isinstance(declared, str) or not declared.strip():
            raise ValueError(f"invalid optimizer_type: {declared!r}")
        normalized = declared.strip().lower()
        try:
            return OptimizerType(normalized)
        except ValueError as exc:
            valid = tuple(item.value for item in OptimizerType)
            raise ValueError(f"unknown optimizer_type {declared!r}; expected one of {valid}") from exc
    if algorithm_id is not None and algorithm_id.strip():
        norm_algo = algorithm_id.strip().lower()
        if norm_algo in {"swarms_v2", "swarms-v2", "fork_flush", "fork-flush"}:
            return OptimizerType.AUTORESEARCH
        return optimizer_type_for(algorithm_id)
    raise ValueError("optimizer_type is required when algorithm_id is absent")


def optional_finite_float(raw: object, *, field_name: str) -> Optional[float]:
    """Parse an optional finite float without coercing None to 0.0."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be numeric or null, got bool")
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            val = float(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} is not a valid float: {raw!r}") from exc
    else:
        raise ValueError(f"{field_name} must be numeric or null, got {type(raw).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {raw!r}")
    return val


def optional_non_negative_int(raw: object, *, field_name: str) -> Optional[int]:
    """Parse an optional non-negative integer without coercing None to 0."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{field_name} must be int or null, got {raw!r}")
    if raw < 0:
        raise ValueError(f"{field_name} must be >= 0, got {raw}")
    return raw


def estimate_run_spend(
    settled_usd: float | None, slot_costs: Iterable[tuple[str, float | None]],
) -> tuple[float | None, bool]:
    """Return the best available spend and whether it comes from live estimates."""
    costs = {
        tag: cost for tag, cost in slot_costs
        if cost is not None and math.isfinite(cost) and cost >= 0
    }
    if costs:
        live_usd = sum(costs.values())
        if settled_usd is None or live_usd > settled_usd:
            return live_usd, True
    return settled_usd, False


_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:"
    r"\[[0-?]*[ -/]*[@-~]"
    r"|\][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|[PX^_][^\x07\x1b]*(?:\x07|\x1b\\)"
    r"|[@-Z\\-_]"
    r")"
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _sanitize_terminal_text(text: object, *, max_len: int = 240) -> str:
    """Strip ANSI escapes and control chars, collapse multiline whitespace, and cap length."""
    if not isinstance(text, str) or not text:
        return ""
    stripped = _ANSI_ESCAPE_RE.sub("", text)
    stripped = _CONTROL_CHAR_RE.sub("", stripped)
    collapsed = " ".join(stripped.split())
    if max_len <= 0:
        return ""
    if len(collapsed) <= max_len:
        return collapsed
    if max_len == 1:
        return "…"
    return f"{collapsed[: max_len - 1].rstrip()}…"


def format_usd_measured(amount: Optional[float]) -> str:
    """Format a measured USD amount without rounding positive sub-cent values to '$0.00'."""
    if amount is None or not math.isfinite(amount):
        return "—"
    if amount == 0.0:
        return "$0.00"
    abs_val = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_val < 0.01:
        if abs_val < 0.000001:
            return f"{sign}<$0.000001"
        return f"{sign}${abs_val:.6f}".rstrip("0")
    return f"{sign}${abs_val:.2f}"


def format_optional_usd(amount: Optional[float]) -> str:
    """Format USD measurement; returns '—' when unmeasured (never '$0.00')."""
    return format_usd_measured(amount)


def format_optional_number(value: Optional[float | int], *, decimals: int = 3) -> str:
    """Format numeric measurement; returns '—' when unmeasured."""
    if value is None:
        return "—"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return f"{float(value):.{decimals}f}"


def format_optional_duration(seconds: Optional[float]) -> str:
    """Format elapsed duration in human-readable form; returns '—' when unmeasured."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "—"
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_s = int(seconds)
    mins, secs = divmod(total_s, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m"
