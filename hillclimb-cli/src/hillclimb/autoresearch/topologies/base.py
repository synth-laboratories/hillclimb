"""Core abstractions for pluggable multi-agent Autoresearch swarm topologies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import inspect
from pathlib import Path
import subprocess
from types import MappingProxyType
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Mapping, Optional

from ..pricing import DEFAULT_AUTORESEARCH_MODEL
from .lane_diversity import AR_SEMANTICS_V1, resolve_ar_semantics_version

if TYPE_CHECKING:
    from ...request.plan_types import ResolvedRunPlan
    from ...request.skills import SkillBundle
    from .slot_context import SlotContextBundle

__all__ = [
    "AgentOutcome",
    "AgentSlot",
    "SwarmTopology",
    "TopologyConfig",
    "TopologyProvenance",
    "TopologyState",
    "topology_provenance",
]


@dataclass(frozen=True, slots=True)
class TopologyProvenance:
    """Immutable provenance identity for a swarm topology (semver + git commit + source digest)."""

    name: str
    version: str
    git_commit: str
    source_file: str
    source_sha256: str
    dirty: bool = False
    ar_semantics_version: str = AR_SEMANTICS_V1

    @property
    def spec_id(self) -> str:
        suffix = "-dirty" if self.dirty else ""
        return f"{self.name}@{self.version}+{self.git_commit}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "spec_id": self.spec_id,
            "ar_semantics_version": self.ar_semantics_version,
            "git_commit": self.git_commit,
            "dirty": self.dirty,
            "source_file": self.source_file,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    """Topology-facing subset of run limits, model pool, and topology-specific options."""

    models: tuple[str, ...]
    effort: str
    workers: int
    steps: int
    agent_timeout_sec: int
    max_cost_usd: float
    options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class AgentSlot:
    """One scheduled autonomous agent invocation inside a step."""

    tag: str
    role: str
    model: str
    effort: str
    timeout_sec: int
    cost_budget_usd: float
    seed_policy_code: Optional[str] = None
    extra_context: str = ""
    fork_session_id: Optional[str] = None
    fork_session_jsonl: Optional[str] = None
    resume_prompt: Optional[str] = None
    slot_token: Optional[str] = None
    startup_brief: str = ""
    sub_objective_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentOutcome:
    """Verified outcome of one completed agent slot."""

    step: int
    tag: str
    role: str
    model: str
    score: Optional[float]
    wall_seconds: float
    cost_usd: Optional[float]
    policy_code: Optional[str] = None
    sub_objective_ids: tuple[str, ...] = ()
    status: str = "completed"
    session_id: Optional[str] = None
    session_jsonl_path: Optional[str] = None
    summary: Optional[str] = None
    rejection_reason: str | None = None


@dataclass
class TopologyState:
    """Shared state visible to a topology when planning the next step."""

    config: TopologyConfig
    champion_score: float = 0.0
    champion_code: Optional[str] = None
    champion_tag: Optional[str] = None
    board_snapshot: str = ""
    outcomes: list[AgentOutcome] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)

    def pick_model(self, index: int) -> str:
        models = self.config.models or (DEFAULT_AUTORESEARCH_MODEL,)
        return models[index % len(models)]

    def per_agent_budget(self, planned_agents: int) -> float:
        return max(0.25, self.config.max_cost_usd / max(1, planned_agents))


class SwarmTopology(ABC):
    """Pluggable multi-agent coordination pattern (decoupled from sandbox & billing runtime)."""

    name: str
    version: str = "0.1.0"
    description: str
    supports_continuous_pool: bool = False

    @property
    def semantics_version(self) -> str:
        """Canonical AR semantics version stamped into provenance, receipts, and summaries."""
        return AR_SEMANTICS_V1

    def configured(self, options: Mapping[str, object] | None = None) -> SwarmTopology:
        """Return a topology instance validated and configured with ``options``."""
        resolve_ar_semantics_version(self.name, options)
        return self

    def provenance(self) -> TopologyProvenance:
        return topology_provenance(self)

    def total_steps(self, config: TopologyConfig) -> int:
        return max(1, int(config.steps))

    def planned_total_agents(self, config: TopologyConfig) -> int:
        return max(1, int(config.workers)) * self.total_steps(config)

    @abstractmethod
    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        """Return the parallel agent slots to spawn for `step` (1-indexed)."""

    def plan_next_slot(
        self,
        slot_index: int,
        worker_lane: int,
        state: TopologyState,
    ) -> Optional[AgentSlot]:
        """Return the next async slot for `worker_lane` (1-indexed) in continuous AGY mode."""
        del slot_index, worker_lane, state
        return None

    def on_slot_complete(
        self,
        outcome: AgentOutcome,
        state: TopologyState,
    ) -> None:
        """Hook invoked immediately when any single async slot settles (no wave barrier)."""
        del outcome, state

    def declare_skills(self) -> tuple[SkillBundle, ...]:
        """Declare role-scoped `topology/*` procedural skills served via `--agent-slot` MCP."""
        from .slot_context import default_topology_skills

        if getattr(self, "name", "") == "single":
            return ()
        return default_topology_skills(getattr(self, "name", "swarm"))

    def project_slot_context(
        self,
        slot: AgentSlot,
        plan: ResolvedRunPlan,
        state: TopologyState,
        *,
        wave_num: int = 1,
        run_id: str = "local",
        narrowed_levers: Optional[Sequence[str]] = None,
        allow_harness_override: Optional[bool] = None,
        questions_asked: int = 0,
    ) -> SlotContextBundle:
        """Project a capability-attenuated `SlotContextBundle` (`slot_scope ⊆ plan`, brief <= 1.5 KiB)."""
        from .slot_context import build_slot_context_bundle

        return build_slot_context_bundle(
            self,
            slot,
            plan,
            state,
            wave_num=wave_num,
            run_id=run_id,
            narrowed_levers=narrowed_levers,
            allow_harness_override=allow_harness_override,
            questions_asked=questions_asked,
        )

    def on_step_complete(
        self,
        step: int,
        step_outcomes: list[AgentOutcome],
        state: TopologyState,
    ) -> None:
        """Optional hook called after all agents in `step` finish."""


def _resolve_git_root(src_path: Path) -> Optional[Path]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(src_path.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode == 0 and proc.stdout.strip():
        return Path(proc.stdout.strip()).resolve()
    return None


def topology_provenance(topology: SwarmTopology) -> TopologyProvenance:
    """Resolve `(semver, git_commit, dirty, source_sha256)` for a topology instance."""
    src_path = Path(inspect.getfile(type(topology))).resolve()
    repo_root = _resolve_git_root(src_path)
    if repo_root is not None:
        try:
            rel_file = str(src_path.relative_to(repo_root))
        except ValueError:
            rel_file = str(src_path)
    else:
        rel_file = str(src_path)

    src_sha = "unknown"
    if src_path.is_file():
        try:
            src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()[:12]
        except OSError:
            src_sha = "unreadable"

    git_commit = "unknown"
    dirty = False
    if repo_root is not None:
        try:
            head = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if head.returncode == 0 and head.stdout.strip():
                git_commit = head.stdout.strip()
            st = subprocess.run(
                ["git", "-C", str(repo_root), "status", "--porcelain", "--", rel_file],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if st.returncode == 0 and st.stdout.strip():
                dirty = True
        except (subprocess.SubprocessError, OSError):
            git_commit = "git-unavailable"

    return TopologyProvenance(
        name=topology.name,
        version=topology.version,
        git_commit=git_commit,
        source_file=rel_file,
        source_sha256=src_sha,
        dirty=dirty,
        ar_semantics_version=topology.semantics_version,
    )
