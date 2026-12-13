"""Frozen typed contracts and protocols for the unified Hillclimb + Swarms TUI.

Pure data models with zero I/O. Designed per SynthStyle:
- Homogeneous read model across local specialty daemons, local AR bridges, and future Cloud Swarms.
- Strict StrEnum vocabularies with fail-closed parsing (no_implicit_coercion).
- Missing measurements stay None (missing_measurement_is_never_zero).
- Explicit FieldAvailability and ConnectionState (projections_preserve_authority_and_uncertainty).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, runtime_checkable
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from .tui.models import TemperSummary

from .candidate_handoff import CandidateHandoff
from .ar_phase import ARPhase
from .direct_sandboxes import DirectSandboxDirectory
from .evaluation_progress import EvaluationProgress, format_evaluation_progress
from .launcher import OptimizerType
from .objective_measurements import ObjectiveMeasurement
from .objectives import (
    MetricDirection,
    ObjectiveDeclaration,
    ObjectiveKind,
    ObjectiveMetric,
)
from .private_services import PrivateServiceDirectory
from .readback_projection import project_readback_payload
from .scorer_readiness import ScorerReadinessDirectory
from .spend_authority import (
    ActorUsageSnapshot,
    SpendAuthoritySnapshot,
    UsageAuthority,
    UsageCoverage,
)
from .trial_comparisons import TrialComparisonDirectory
from .tui_problems import (
    ArtifactCustodyFailure,
    ProblemRecord,
    TaskSnapshot,
)
from .tui_model_parse import (
    CloudAuthState,
    ConnectionState,
    FieldAvailability,
    LimitDimension,
    RunLifecycleState,
    RunOrigin,
    SandboxLifecycleState,
    SourceKind,
    TAB_ORDER,
    TuiTab,
    WorkerLifecycleState,
    _sanitize_terminal_text,
    estimate_run_spend,
    format_optional_duration,
    format_optional_number,
    format_optional_usd,
    format_usd_measured,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
    parse_optimizer_type_strict,
    parse_sandbox_lifecycle_state,
    parse_source_kind,
    parse_worker_lifecycle_state,
    validate_source_name,
)

__all__ = [
    "ActorUsageSnapshot",
    "ArtifactCustodyFailure",
    "BudgetSnapshot",
    "CloudAuthState",
    "CommandReceipt",
    "ConnectionState",
    "EvaluationProgress",
    "EventEntry",
    "FieldAvailability",
    "FleetSnapshot",
    "LimitDimension",
    "LimitProgress",
    "LiveSlotProgress",
    "MAX_EVENT_ENTRIES",
    "MAX_OUTPUT_PREVIEW_BYTES",
    "MAX_RESEARCH_LOG_NODES",
    "MAX_RUN_LIST_ITEMS",
    "MAX_TRANSCRIPT_MESSAGES",
    "MetricDirection",
    "ModelTokenUsage",
    "ObjectiveDeclaration",
    "ObjectiveKind",
    "ObjectiveMetric",
    "ObjectiveSummary",
    "OutputArtifact",
    "ProblemRecord",
    "QualifiedCursor",
    "QualifiedRunId",
    "ResearchLogNode",
    "RunLifecycleState",
    "RunObservation",
    "RunOrigin",
    "RunProblem",
    "RunSource",
    "RunSummary",
    "SandboxLifecycleState",
    "SandboxSnapshot",
    "SourceCapabilities",
    "SourceHealthSnapshot",
    "SourceKind",
    "SourceProfile",
    "SpendAuthoritySnapshot",
    "TAB_ORDER",
    "TaskSnapshot",
    "TemperBoxSnapshot",
    "TuiTab",
    "UsageAuthority",
    "UsageCoverage",
    "WorkerLifecycleState",
    "WorkerSnapshot",
    "_sanitize_terminal_text",
    "estimate_run_spend",
    "format_evaluation_progress",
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

MAX_RUN_LIST_ITEMS = 200
MAX_EVENT_ENTRIES = 200
MAX_RESEARCH_LOG_NODES = 250
MAX_TRANSCRIPT_MESSAGES = 100
MAX_OUTPUT_PREVIEW_BYTES = 64 * 1024

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


ObjectiveSummary = ObjectiveDeclaration


@dataclass(frozen=True, slots=True)
class ModelTokenUsage:
    model: str
    uncached_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    calls: Optional[int] = None
    cost_usd: Optional[float] = None
    median_tps: Optional[float] = None


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    spent_usd: Optional[float] = None
    reserved_usd: Optional[float] = None
    in_doubt_usd: Optional[float] = None
    cap_usd: Optional[float] = None
    tokens_total: Optional[int] = None
    uncached_tokens_by_model: tuple[ModelTokenUsage, ...] = ()
    guard_used_usd: Optional[float] = None
    spend_authority: Optional[SpendAuthoritySnapshot] = None


@dataclass(frozen=True, slots=True)
class SourceCapabilities:
    """Explicit capability flags advertised by a monitoring source."""

    streaming: bool = True
    artifacts: bool = True
    controls: bool = True

    def __post_init__(self) -> None:
        for attr in ("streaming", "artifacts", "controls"):
            val = getattr(self, attr)
            if not isinstance(val, bool):
                raise ValueError(f"SourceCapabilities.{attr} must be bool, got {val!r}")

    def to_dict(self) -> dict[str, bool]:
        return {
            "streaming": self.streaming,
            "artifacts": self.artifacts,
            "controls": self.controls,
        }


@dataclass(frozen=True, slots=True)
class SourceProfile:
    """Immutable named source profile (never stores raw credentials)."""

    name: str
    kind: SourceKind
    endpoint: Optional[str] = None
    auth_token_env: Optional[str] = None
    capabilities: SourceCapabilities = field(default_factory=SourceCapabilities)
    account_scope: Optional[str] = None
    timeout_seconds: float = 5.0
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_source_name(self.name)
        if not isinstance(self.kind, SourceKind):
            object.__setattr__(self, "kind", parse_source_kind(self.kind))
        if self.endpoint is not None:
            if not isinstance(self.endpoint, str) or not self.endpoint.strip():
                raise ValueError("SourceProfile.endpoint must be a non-empty string or None")
            endpoint = self.endpoint.strip()
            parsed = urlsplit(endpoint)
            if (
                parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.query or parsed.fragment
            ):
                raise ValueError(f"Source profile {self.name!r} requires an HTTP(S) endpoint without embedded credentials, query, or fragment")
            object.__setattr__(self, "endpoint", endpoint)
        elif self.kind in {SourceKind.CLOUD, SourceKind.SELF_HOSTED}:
            raise ValueError(
                f"SourceProfile {self.name!r} of kind {self.kind.value!r} requires an endpoint"
            )
        if self.auth_token_env is not None:
            if (
                not isinstance(self.auth_token_env, str)
                or not _ENV_VAR_NAME_RE.match(self.auth_token_env)
            ):
                raise ValueError(
                    "SourceProfile.auth_token_env must be an environment variable name "
                    f"(never a raw secret), got {self.auth_token_env!r}"
                )
        if not isinstance(self.capabilities, SourceCapabilities):
            raise ValueError(
                f"SourceProfile.capabilities must be SourceCapabilities, got {type(self.capabilities).__name__}"
            )
        if self.account_scope is not None:
            if not isinstance(self.account_scope, str) or not self.account_scope.strip():
                raise ValueError("SourceProfile.account_scope must be non-empty string or None")
            object.__setattr__(self, "account_scope", self.account_scope.strip())
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or float(self.timeout_seconds) <= 0
        ):
            raise ValueError(
                f"SourceProfile.timeout_seconds must be finite > 0, got {self.timeout_seconds!r}"
            )
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        if not isinstance(self.enabled, bool):
            raise ValueError(f"SourceProfile.enabled must be bool, got {self.enabled!r}")

    @property
    def default_origin(self) -> RunOrigin:
        if self.kind is SourceKind.CLOUD:
            return RunOrigin.CLOUD_SWARMS
        if self.kind is SourceKind.SELF_HOSTED:
            return RunOrigin.SELF_HOSTED
        return RunOrigin.LOCAL_AR_BRIDGE

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile metadata without ever exposing credentials."""
        return {
            "name": self.name,
            "kind": self.kind.value,
            "endpoint": self.endpoint,
            "auth_token_env": self.auth_token_env,
            "account_scope": self.account_scope,
            "timeout_seconds": self.timeout_seconds,
            "enabled": self.enabled,
            "capabilities": self.capabilities.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class QualifiedRunId:
    """Source-qualified run identifier with canonical form '<source_name>:<run_id>'."""

    source_name: str
    run_id: str

    def __post_init__(self) -> None:
        validate_source_name(self.source_name)
        if not isinstance(self.run_id, str) or not self.run_id or self.run_id != self.run_id.strip():
            raise ValueError(
                f"QualifiedRunId.run_id must be a non-empty trimmed string, got {self.run_id!r}"
            )

    @property
    def canonical(self) -> str:
        return f"{self.source_name}:{self.run_id}"

    def __str__(self) -> str:
        return self.canonical

    @classmethod
    def parse(cls, raw: str) -> QualifiedRunId:
        """Strictly parse canonical '<source_name>:<run_id>'; fails closed on malformed input."""
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"QualifiedRunId must be a non-empty string, got {raw!r}")
        if raw != raw.strip():
            raise ValueError(f"QualifiedRunId must not have surrounding whitespace: {raw!r}")
        source_name, sep, run_id = raw.partition(":")
        if not sep:
            raise ValueError(
                f"QualifiedRunId must have '<source_name>:<run_id>' format, got {raw!r}"
            )
        return cls(source_name=source_name, run_id=run_id)


@dataclass(frozen=True, slots=True)
class QualifiedCursor:
    """Source-qualified SSE stream cursor preserving both monotonic seq and opaque event_id."""

    source_name: str
    run_id: str
    seq: int = 0
    event_id: Optional[str] = None

    def __post_init__(self) -> None:
        validate_source_name(self.source_name)
        if not isinstance(self.run_id, str) or not self.run_id or self.run_id != self.run_id.strip():
            raise ValueError(
                f"QualifiedCursor.run_id must be a non-empty trimmed string, got {self.run_id!r}"
            )
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"QualifiedCursor.seq must be int >= 0, got {self.seq!r}")
        if self.event_id is not None:
            if not isinstance(self.event_id, str) or not self.event_id.strip():
                raise ValueError(
                    f"QualifiedCursor.event_id must be non-empty string or None, got {self.event_id!r}"
                )
            object.__setattr__(self, "event_id", self.event_id.strip())

    @property
    def qualified_run_id(self) -> QualifiedRunId:
        return QualifiedRunId(source_name=self.source_name, run_id=self.run_id)

    @property
    def canonical_run_id(self) -> str:
        return f"{self.source_name}:{self.run_id}"

    @property
    def last_event_id(self) -> str:
        return self.event_id if self.event_id is not None else str(self.seq)


@dataclass(frozen=True, slots=True)
class SourceHealthSnapshot:
    """Per-source connectivity, auth, and capability state in a multi-source fleet."""

    source_name: str
    kind: SourceKind
    status: ConnectionState
    detail: Optional[str] = None
    auth_state: CloudAuthState = CloudAuthState.UNCONFIGURED
    auth_token_env: Optional[str] = None
    capabilities: SourceCapabilities = field(default_factory=SourceCapabilities)
    run_count: int = 0
    last_checked_epoch_s: Optional[float] = None

    def __post_init__(self) -> None:
        validate_source_name(self.source_name)
        if not isinstance(self.kind, SourceKind):
            object.__setattr__(self, "kind", parse_source_kind(self.kind))
        if isinstance(self.run_count, bool) or not isinstance(self.run_count, int) or self.run_count < 0:
            raise ValueError(f"SourceHealthSnapshot.run_count must be int >= 0, got {self.run_count!r}")


@dataclass(frozen=True, slots=True)
class RunSummary:
    run_id: str
    origin: RunOrigin
    algorithm_id: str
    optimizer_type: OptimizerType
    state: RunLifecycleState
    spent_usd: Optional[float] = None
    cap_usd: Optional[float] = None
    best_score: Optional[float] = None
    directory: Optional[Path] = None
    socket_path: Optional[Path] = None
    label: str = ""
    created_at: Optional[str] = None
    completed_at: Optional[str] = None
    algorithm_version: Optional[str] = None
    optimizer_revision: Optional[str] = None
    provenance_label: Optional[str] = None
    execution_topology: Optional[str] = None
    topology_spec_id: Optional[str] = None
    pause_pending: bool = False
    pause_reason: Optional[str] = None
    stop_reason: Optional[str] = None
    source_name: Optional[str] = None
    controls_enabled: bool = True
    drain_deadline_ms: Optional[int] = None
    drain_requested_at_ms: int | None = None
    drain_receipts: tuple[int, int, int] | None = None
    drain_actor_outcomes: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_draining(self) -> bool:
        return (
            self.drain_deadline_ms is not None
            and self.stop_reason != "wall_time_seconds_max"
            and self.state in {RunLifecycleState.RUNNING, RunLifecycleState.PAUSED}
        )

    @property
    def qualified_run_id(self) -> QualifiedRunId:
        return QualifiedRunId(
            source_name=self.source_name or self.origin.value,
            run_id=self.run_id,
        )

    @property
    def run_reference(self) -> str:
        return self.qualified_run_id.canonical if self.source_name is not None else self.run_id

    @property
    def display_state(self) -> str:
        if self.state is RunLifecycleState.PAUSED and self.pause_pending:
            return "pausing"
        return self.state.value

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("RunSummary.run_id must be non-empty")
        if not self.algorithm_id.strip():
            raise ValueError("RunSummary.algorithm_id must be non-empty")
        if self.source_name is not None:
            validate_source_name(self.source_name)


@dataclass(frozen=True, slots=True)
class WorkerSnapshot:
    worker_id: str
    role: str
    family: str = "—"
    experiment_id: str = "—"
    state: WorkerLifecycleState = WorkerLifecycleState.ACTIVE
    sandbox_id: Optional[str] = None
    sandbox_ids: tuple[str, ...] = ()
    sandbox_shared_with: tuple[str, ...] = ()
    sandbox_shared: bool = False
    placement_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, WorkerLifecycleState):
            object.__setattr__(self, "state", parse_worker_lifecycle_state(self.state))


@dataclass(frozen=True, slots=True)
class SandboxSnapshot:
    sandbox_id: str
    role: str = "worker"
    state: SandboxLifecycleState = SandboxLifecycleState.PENDING
    provider: str = "—"
    cpu_millis: Optional[int] = None
    memory_bytes: Optional[int] = None
    uptime_seconds: Optional[float] = None
    actor_id: Optional[str] = None
    image: Optional[str] = None
    profile_id: Optional[str] = None
    profile_digest: Optional[str] = None
    created_at_epoch_s: Optional[float] = None
    ready_at_epoch_s: Optional[float] = None
    destroyed_at_epoch_s: Optional[float] = None
    observed_at_epoch_s: Optional[float] = None
    image_digest: Optional[str] = None
    placement_id: Optional[str] = None
    assignment: Optional[str] = None
    created_at: Optional[str] = None
    observed_at: Optional[str] = None
    shared: bool = False
    actor_ids: tuple[str, ...] = ()
    observation: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, SandboxLifecycleState):
            object.__setattr__(self, "state", parse_sandbox_lifecycle_state(self.state))


@dataclass(frozen=True, slots=True)
class RunProblem:
    """Bounded, terminal-sanitized problem or blocker reported by the run gateway."""

    problem_id: str
    code: str
    cause: str
    task_id: Optional[str] = None
    source: Optional[str] = None
    stage: Optional[str] = None
    severity: str = "error"
    upstream_code: Optional[str] = None
    upstream_status: Optional[int] = None
    upstream_status_basis: Optional[str] = None
    in_doubt: bool = False
    since: Optional[str] = None
    last_seen: Optional[str] = None
    resolved: bool = False
    reference: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "problem_id", _sanitize_terminal_text(self.problem_id, max_len=256))
        object.__setattr__(self, "code", _sanitize_terminal_text(self.code, max_len=128))
        object.__setattr__(self, "cause", _sanitize_terminal_text(self.cause, max_len=4096))
        if self.task_id is not None:
            object.__setattr__(self, "task_id", _sanitize_terminal_text(self.task_id, max_len=256) or None)
        if self.source is not None:
            object.__setattr__(self, "source", _sanitize_terminal_text(self.source, max_len=128) or None)
        if self.stage is not None:
            object.__setattr__(self, "stage", _sanitize_terminal_text(self.stage, max_len=128) or None)
        sev = _sanitize_terminal_text(self.severity, max_len=32).lower() or "error"
        object.__setattr__(self, "severity", sev)
        if self.upstream_code is not None:
            object.__setattr__(self, "upstream_code", _sanitize_terminal_text(self.upstream_code, max_len=128) or None)
        if self.upstream_status_basis is not None:
            object.__setattr__(
                self,
                "upstream_status_basis",
                _sanitize_terminal_text(self.upstream_status_basis, max_len=64) or None,
            )
        if self.since is not None:
            object.__setattr__(self, "since", _sanitize_terminal_text(self.since, max_len=64) or None)
        if self.last_seen is not None:
            object.__setattr__(self, "last_seen", _sanitize_terminal_text(self.last_seen, max_len=64) or None)
        if self.reference is not None:
            object.__setattr__(self, "reference", _sanitize_terminal_text(self.reference, max_len=256) or None)


@dataclass(frozen=True, slots=True)
class EventEntry:
    seq: int
    kind: str
    timestamp: str
    summary: str
    severity: str = "info"
    slot_tag: Optional[str] = None
    public_score: Optional[float] = None
    public_episodes: Optional[int] = None
    public_attempt: Optional[str] = None

    attempt_status: Optional[str] = None
    attempt_score: Optional[float] = None
    slot_progress: Optional[LiveSlotProgress] = None
    journal_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError(f"EventEntry.seq must be >= 0, got {self.seq}")


@dataclass(frozen=True, slots=True)
class ResearchLogNode:
    entry_id: str
    parent_id: Optional[str]
    kind: str
    title: str
    score: Optional[float] = None
    delta: Optional[float] = None
    status: str = ""
    worker_id: Optional[str] = None
    wall_seconds: Optional[float] = None
    cost_usd: Optional[float] = None
    summary: Optional[str] = None
    rejection_reason: str | None = None


@dataclass(frozen=True, slots=True)
class OutputArtifact:
    name: str
    media_type: str
    size_bytes: Optional[int] = None
    path_or_id: str = ""
    publication: str | None = None
    revision_id: str | None = None
    digest_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class SwarmFinding:
    finding_id: str
    task_id: str
    title: str
    publication: str
    operation_id: str | None = None
    evidence_id: str | None = None
    artifact_id: str | None = None
    review: str | None = None
    problem: str | None = None
    recovered: bool = False


@dataclass(frozen=True, slots=True)
class SwarmActorUsage:
    actor_id: str
    role: str
    model: str | None = None
    effort: str | None = None
    calls: int | None = None
    tokens: int | None = None
    output_tokens_per_second: float | None = None
    cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class RhodesEvaluation:
    evaluation_id: str
    status: str
    revisions: tuple[tuple[str, str], ...] = ()
    attestation_digest: str | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True)
class ForgeTrial:
    trial_id: str
    revision: str
    state: str
    parent_id: str | None = None
    arm: str | None = None
    score_count: int = 0
    review_count: int = 0


@dataclass(frozen=True, slots=True)
class SwarmServiceEvidence:
    evaluations: tuple[RhodesEvaluation, ...] | None = None
    forge_trials: tuple[ForgeTrial, ...] | None = None
    forge_status: str | None = None
    parent_run: str | None = None
    inherited_artifact_count: int | None = None


@dataclass(frozen=True, slots=True)
class CommandReceipt:
    op_id: str
    command: str
    status: str
    reason: Optional[str] = None
    in_doubt: bool = False


@dataclass(frozen=True, slots=True)
class LiveSlotProgress:
    """Real-time intra-slot progress streamed from an active coding-agent sandbox."""

    slot_tag: str
    model: str
    role: str = "agent"
    step: Optional[int] = None
    elapsed_seconds: Optional[float] = None
    turns: int = 0
    input_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    last_action: Optional[str] = None
    public_score: Optional[float] = None
    public_episodes: Optional[int] = None
    public_attempt: Optional[str] = None
    sandbox_id: Optional[str] = None
    sandbox_backend: Optional[str] = None
    sandbox_phase: Optional[str] = None


@dataclass(frozen=True, slots=True)
class LimitProgress:
    """Progress against one run limit. `used`/`cap` stay `None` when unmeasured or unbounded."""

    dimension: LimitDimension
    used: Optional[float] = None
    cap: Optional[float] = None
    state: str = "ok"


@dataclass(frozen=True, slots=True)
class TemperBoxSnapshot:
    """Immutable projection of a server-backed Temper Box watcher or visual card."""

    box_id: str
    name: str
    template: str
    run_id: Optional[str] = None
    owner_kind: str = "system"
    owner_id: str = "system"
    updated_by: Optional[str] = None
    revision: int = 1
    phase: str = "armed"
    fire_count: int = 0
    max_fires: Optional[int] = None
    cooldown_seconds: Optional[float] = None
    actions: tuple[Any, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict)
    last_fired_at: Optional[str] = None
    last_evaluated_at: Optional[str] = None
    last_output: Optional[str | Mapping[str, Any]] = None
    last_sample: Optional[str] = None
    last_sample_at_epoch_s: Optional[float] = None
    storage: Literal["gateway", "local_tui"] = "gateway"
    state_cursor: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.box_id, str) or not self.box_id.strip():
            raise ValueError("TemperBoxSnapshot.box_id must be non-empty")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TemperBoxSnapshot.name must be non-empty")
        if not isinstance(self.template, str) or not self.template.strip():
            raise ValueError("TemperBoxSnapshot.template must be non-empty")
        if not isinstance(self.owner_kind, str) or not self.owner_kind.strip():
            raise ValueError("TemperBoxSnapshot.owner_kind must be non-empty")
        if not isinstance(self.owner_id, str) or not self.owner_id.strip():
            raise ValueError("TemperBoxSnapshot.owner_id must be non-empty")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError(f"TemperBoxSnapshot.revision must be int >= 0, got {self.revision!r}")
        if (
            isinstance(self.fire_count, bool)
            or not isinstance(self.fire_count, int)
            or self.fire_count < 0
        ):
            raise ValueError(
                f"TemperBoxSnapshot.fire_count must be int >= 0, got {self.fire_count!r}"
            )
        if self.max_fires is not None and (
            isinstance(self.max_fires, bool)
            or not isinstance(self.max_fires, int)
            or self.max_fires < 0
        ):
            raise ValueError(
                f"TemperBoxSnapshot.max_fires must be int >= 0 or null, got {self.max_fires!r}"
            )
        if self.cooldown_seconds is not None and (
            isinstance(self.cooldown_seconds, bool)
            or not isinstance(self.cooldown_seconds, (int, float))
            or not math.isfinite(float(self.cooldown_seconds))
            or float(self.cooldown_seconds) < 0
        ):
            raise ValueError(
                f"TemperBoxSnapshot.cooldown_seconds must be finite >= 0 or null, got {self.cooldown_seconds!r}"
            )
        if isinstance(self.actions, list):
            object.__setattr__(self, "actions", tuple(self.actions))
        if self.params is None:
            object.__setattr__(self, "params", {})
        if self.storage not in {"gateway", "local_tui"}:
            raise ValueError(
                f"TemperBoxSnapshot.storage must be 'gateway' or 'local_tui', got {self.storage!r}"
            )
        if self.state_cursor is None:
            object.__setattr__(self, "state_cursor", {})


@dataclass(frozen=True, slots=True)
class ObjectiveMetricState:
    """Values reported by the gateway for an objective sensor."""

    current: float | None
    best: float | None
    samples: int | None
    best_rollout_id: str | None = None
    best_policy_sha256: str | None = None
    best_receipt: Mapping[str, str] | None = None
    met: bool | None = None
    percent: int | None = None
    cached: bool = False


@dataclass(frozen=True, slots=True)
class RunObservation:
    summary: RunSummary
    event_seq: int
    epoch: int
    budget: BudgetSnapshot
    task_goal: Optional[str] = None
    task_labels: tuple[tuple[str, str], ...] = ()
    objectives: tuple[ObjectiveSummary, ...] = ()
    dev_score: Optional[float] = None
    seed_score: Optional[float] = None
    heldout_score: Optional[float] = None
    duration_seconds: Optional[float] = None
    rollouts_completed: Optional[int] = None
    rollouts_per_second: Optional[float] = None
    active_rollouts: Optional[int] = None
    cache_hits: Optional[int] = None
    workers: tuple[WorkerSnapshot, ...] = ()
    workers_availability: FieldAvailability = FieldAvailability.UNAVAILABLE
    sandboxes: tuple[SandboxSnapshot, ...] = ()
    sandboxes_availability: FieldAvailability = FieldAvailability.UNAVAILABLE
    sandbox_teardown: Optional[str] = None
    research_log: tuple[ResearchLogNode, ...] = ()
    research_log_availability: FieldAvailability = FieldAvailability.UNAVAILABLE
    events: tuple[EventEntry, ...] = ()
    outputs: tuple[OutputArtifact, ...] = ()
    outputs_availability: FieldAvailability = FieldAvailability.AVAILABLE
    inbox: tuple[CommandReceipt, ...] = ()
    raw_visuals: Mapping[str, object] = field(default_factory=dict)
    raw_status: Mapping[str, object] = field(default_factory=dict)
    observed_at_epoch_s: Optional[float] = None
    confirmed_at_epoch_s: Optional[float] = None
    cached_snapshot: bool = False
    connection_state: ConnectionState = ConnectionState.CONNECTED
    connection_detail: Optional[str] = None
    failure_code: Optional[str] = None
    failure_detail: Optional[str] = None
    problems: tuple[str, ...] = ()
    run_problems: tuple[RunProblem, ...] = ()
    pause_reason: Optional[str] = None
    problem_records: tuple[ProblemRecord, ...] = ()
    tasks: tuple[TaskSnapshot, ...] = ()
    actor_usage: tuple[ActorUsageSnapshot, ...] = ()
    artifact_custody_failures: tuple[ArtifactCustodyFailure, ...] = ()
    temper: Optional[TemperSummary] = None
    live_slots: tuple[LiveSlotProgress, ...] = ()
    last_event_at_epoch_s: Optional[float] = None
    last_progress_at_epoch_s: Optional[float] = None
    temper_boxes: tuple[TemperBoxSnapshot, ...] = ()
    limits: tuple[LimitProgress, ...] = ()
    research: Mapping[str, Any] = field(default_factory=dict)
    objective_measurements: tuple[ObjectiveMeasurement, ...] = ()
    best_public_checkpoint: Optional[CandidateHandoff] = None
    evaluation_progress: Optional[EvaluationProgress] = None
    ar_phase: ARPhase | None = None
    last_observed_slots: tuple[LiveSlotProgress, ...] = ()
    sparse_event_sequences: bool = False
    temper_firing_events: tuple[Mapping[str, Any], ...] = ()
    unfenced_poll: bool = False
    terminal_result_only: bool = False
    objective_metric_states: Mapping[str, ObjectiveMetricState] = field(default_factory=dict)
    temper_boxes_reported: bool = False
    swarm_findings: tuple[SwarmFinding, ...] = ()
    swarm_actors: tuple[SwarmActorUsage, ...] = ()
    task_states: tuple[tuple[str, str], ...] = ()
    observation_resources: Mapping[str, str] = field(default_factory=dict)
    swarm_services: SwarmServiceEvidence = field(default_factory=SwarmServiceEvidence)
    pause_drain_seconds: float | None = None
    direct_sandboxes: DirectSandboxDirectory | None = None
    private_services: PrivateServiceDirectory | None = None
    scorer_readiness: ScorerReadinessDirectory | None = None
    trial_comparisons: TrialComparisonDirectory | None = None

    def to_readback_payload(self) -> dict[str, Any]:
        """Project unified direct sandbox, private service, scorer, and trial readback."""
        return project_readback_payload(self)

    @property
    def requires_public_episode_count(self) -> bool:
        return dict(self.task_labels).get("benchmark_preset") in {"ar-single-classic", "ar-swarm-classic"}

    def __post_init__(self) -> None:
        if self.event_seq < 0:
            raise ValueError(f"RunObservation.event_seq must be >= 0, got {self.event_seq}")
        if self.epoch < 0:
            raise ValueError(f"RunObservation.epoch must be >= 0, got {self.epoch}")


@dataclass(frozen=True, slots=True)
class FleetSnapshot:
    runs: tuple[RunSummary, ...]
    local_status: ConnectionState = ConnectionState.CONNECTED
    local_detail: Optional[str] = None
    cloud_status: ConnectionState = ConnectionState.OFFLINE
    cloud_auth: CloudAuthState = CloudAuthState.UNCONFIGURED
    cloud_auth_env: Optional[str] = None
    cloud_detail: Optional[str] = None
    source_health: tuple[SourceHealthSnapshot, ...] = ()
    history_truncated: bool = False

    def health_for(self, source_name: str) -> Optional[SourceHealthSnapshot]:
        for entry in self.source_health:
            if entry.source_name == source_name:
                return entry
        return None

    def find_run(self, qualified_id: QualifiedRunId | str) -> Optional[RunSummary]:
        target = (
            qualified_id
            if isinstance(qualified_id, QualifiedRunId)
            else QualifiedRunId.parse(qualified_id)
        )
        for run in self.runs:
            if run.qualified_run_id == target:
                return run
        return None


@runtime_checkable
class RunSource(Protocol):
    """Transport boundary for observing and steering a single run (local or cloud)."""

    @property
    def run_id(self) -> str: ...

    @property
    def origin(self) -> RunOrigin: ...

    @property
    def observer_dir(self) -> Path: ...

    def observe(self, *, timeout_seconds: float = 5.0) -> RunObservation: ...

    def send_command(self, line: str, *, timeout_seconds: float = 5.0) -> CommandReceipt: ...

    def read_output(
        self, artifact: OutputArtifact, *, max_bytes: int = MAX_OUTPUT_PREVIEW_BYTES
    ) -> str: ...

    def close(self) -> None: ...
