"""Declarative OptimizationRequest schema (TOML / JSON) for `AR-SINGLE` and `AR-SWARM`.

Supports both:
1. Standalone autoresearch request TOML/JSON (`schema = "hillclimb.autoresearch_request.v1"`), and
2. Unified `optimizer.toml` with `optimizer_type = "autoresearch"` (`[autoresearch]` / `[swarm]`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import tomllib
from types import MappingProxyType
from typing import Any, Mapping, Optional

from ..removed_knobs import DEFAULT_PLATEAU_SECONDS, reject_plateau_rounds, reject_rounds
from .pricing import DEFAULT_MODEL_POOL, validate_allowed_model
from .role_roster import RoleModelRoster
from .topologies import get_topology

__all__ = [
    "AUTORESEARCH_ALGORITHMS",
    "OPTIMIZATION_REQUEST_SCHEMA",
    "OptimizationRequest",
    "canonical_autoresearch_algorithm",
    "canonical_autoresearch_mode",
    "is_autoresearch_algorithm",
    "is_autoresearch_config_mapping",
    "load_optimization_request",
]

OPTIMIZATION_REQUEST_SCHEMA = "hillclimb.autoresearch_request.v1"

AUTORESEARCH_ALGORITHMS: frozenset[str] = frozenset(
    {
        "autoresearch",
        "ar-single",
        "ar_single",
        "autoresearch-swarms",
        "ar-swarm",
        "ar_swarm",
    }
)

_SINGLE_ALIASES: frozenset[str] = frozenset({"single", "ar-single", "ar_single", "autoresearch"})
_SWARM_ALIASES: frozenset[str] = frozenset({"swarm", "ar-swarm", "ar_swarm", "autoresearch-swarms"})

_SUITE_TO_VARIANT: Mapping[str, str] = {
    "classic": "classic",
    "cybernetics-rs-classic": "classic",
    "craftax-classic": "classic",
    "full": "full",
    "cybernetics-rs-full": "full",
    "craftax-full": "full",
    "rogue": "rogue",
    "cybernetics-rs-rogue": "rogue",
    "nethack": "nethack",
    "cybernetics-rs-nethack": "nethack",
    "nethack-wizard-policy-v1": "nethack",
}

_VALID_TARGET_KINDS: frozenset[str] = frozenset({"suite", "container", "harbor", "workspace", "callback"})


def is_autoresearch_algorithm(name: Optional[str]) -> bool:
    """Return True if `name` is a canonical autoresearch algorithm id or alias."""
    if not isinstance(name, str):
        return False
    return name.strip().lower() in AUTORESEARCH_ALGORITHMS


def canonical_autoresearch_algorithm(name: str) -> str:
    """Return canonical algorithm id (`autoresearch` or `autoresearch-swarms`)."""
    low = (name or "").strip().lower()
    if low in _SINGLE_ALIASES:
        return "autoresearch"
    if low in _SWARM_ALIASES:
        return "autoresearch-swarms"
    raise ValueError(
        f"Unsupported autoresearch algorithm {name!r}; expected ar-single, ar-swarm, "
        "autoresearch, or autoresearch-swarms"
    )


def canonical_autoresearch_mode(name_or_topology: str) -> str:
    """Return `'single'` for `AR-SINGLE` / `single` topology, else `'swarm'`."""
    low = (name_or_topology or "").strip().lower()
    return "single" if low in _SINGLE_ALIASES else "swarm"


def is_autoresearch_config_mapping(raw: Mapping[str, Any]) -> bool:
    """Return True if a parsed TOML/JSON document represents an autoresearch request or optimizer.toml."""
    if "algorithm_id" in raw and "search" in raw and "runtime" in raw:
        return False
    if raw.get("schema") == OPTIMIZATION_REQUEST_SCHEMA:
        return True
    if str(raw.get("optimizer_type") or "").strip().lower() == "autoresearch":
        return True
    algo = raw.get("algorithm") or raw.get("algorithm_id")
    if isinstance(algo, str) and is_autoresearch_algorithm(algo):
        return True
    if "autoresearch" in raw or "request" in raw:
        return True
    if "swarm" in raw and ("target" in raw or "budget" in raw or "models" in raw):
        return True
    return False


@dataclass(frozen=True, slots=True)
class OptimizationRequest:
    """Validated optimization request configuring target, topology, models, budget, and sandbox."""

    target_kind: str = "suite"
    suite: str = "cybernetics-rs-classic"
    variant: Optional[str] = "classic"
    target_url: Optional[str] = None
    target_workspace: Optional[Path] = None
    target_tasks: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    seed_policy: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    topology: str = "parallel-relay"
    topology_options: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    workers: int = 3
    steps: int = 0  # internal loose wave bound; 0 = derive from wall time (never a user knob)
    models: tuple[str, ...] = DEFAULT_MODEL_POOL
    role_models: RoleModelRoster | None = None
    effort: str = "medium"
    agent_timeout_sec: int = 300
    max_wall_seconds: float = 1200.0
    max_cost_usd: float = 10.0
    max_tokens: Optional[int] = None  # >0: stop once the run has used this many tokens
    sandbox_provider: str = "modal"
    sandbox_topology: str = "isolated"
    sandbox_lease_scope: str = "worker"
    sandbox_batch_size: int = 1
    auto_scale: bool = True
    # Stop after this long without a champion gain (v2 plateau_seconds_max); 0 disables.
    plateau_seconds: float = DEFAULT_PLATEAU_SECONDS
    stop_on_root_verified: bool = True
    loopback: bool = False
    output_dir: Optional[Path] = None
    source_path: Optional[Path] = None
    # Explicit opt-in to experimental release modes; enforced at launch, not parse.
    experimental: bool = False

    def validate(self) -> None:
        from ..launcher import require_released_algorithm

        require_released_algorithm(self.algorithm)
        if type(self.experimental) is not bool:
            raise ValueError("experimental must be a boolean")
        if self.target_kind not in _VALID_TARGET_KINDS:
            raise ValueError(
                f"Unsupported target_kind {self.target_kind!r}; expected one of {sorted(_VALID_TARGET_KINDS)}"
            )
        get_topology(self.topology).configured(self.topology_options)
        if self.workers < 1:
            raise ValueError(f"swarm.workers must be >= 1, got {self.workers}")
        if self.steps < 0:
            raise ValueError(f"internal wave bound must be >= 0, got {self.steps}")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError(f"budget.max_tokens must be >= 1, got {self.max_tokens}")
        if not self.models:
            raise ValueError("models.pool must contain at least one model")
        for model in self.models:
            validate_allowed_model(model)
        if not (5 <= self.agent_timeout_sec <= 3600):
            raise ValueError(f"budget.agent_timeout_sec must be in 5..=3600, got {self.agent_timeout_sec}")
        if self.max_wall_seconds <= 0:
            raise ValueError(f"budget.max_wall_seconds must be > 0, got {self.max_wall_seconds}")
        if self.plateau_seconds < 0:
            raise ValueError(f"plateau_seconds must be >= 0, got {self.plateau_seconds}")
        if self.max_cost_usd < 0 or (not self.loopback and self.max_cost_usd <= 0):
            raise ValueError(
                f"budget.max_cost_usd must be > 0 (or >= 0 in loopback), got {self.max_cost_usd}"
            )
        if self.target_kind == "container" and not self.target_url:
            raise ValueError("target.base_url is required when target.kind == 'container'")
        if self.sandbox_topology not in ("isolated", "batch", "shared"):
            raise ValueError(
                f"sandbox.topology must be 'isolated', 'batch', or 'shared', got {self.sandbox_topology!r}"
            )
        if self.sandbox_lease_scope not in ("worker", "actor", "run"):
            raise ValueError(
                f"sandbox.lease_scope must be 'worker', 'actor', or 'run', got {self.sandbox_lease_scope!r}"
            )
        if self.sandbox_batch_size < 1:
            raise ValueError(f"sandbox.batch_size must be >= 1, got {self.sandbox_batch_size}")

    @property
    def mode(self) -> str:
        return "single" if self.topology.strip().lower() == "single" else "swarm"

    @property
    def algorithm(self) -> str:
        return "AR-SINGLE" if self.mode == "single" else "AR-SWARM"

    @property
    def canonical_algorithm_id(self) -> str:
        return "autoresearch" if self.mode == "single" else "autoresearch-swarms"

    @property
    def optimizer_type(self) -> str:
        return "autoresearch"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": OPTIMIZATION_REQUEST_SCHEMA,
            "optimizer_type": self.optimizer_type,
            "algorithm": self.algorithm,
            "algorithm_id": self.canonical_algorithm_id,
            "target": {
                "kind": self.target_kind,
                "suite": self.suite,
                "variant": self.variant,
                "base_url": self.target_url,
                "workspace": str(self.target_workspace) if self.target_workspace is not None else None,
            },
            "swarm": {
                "topology": self.topology,
                "workers": self.workers,
                "options": dict(self.topology_options),
            },
            "models": {
                "pool": list(self.models),
                "effort": self.effort,
            },
            "budget": {
                "agent_timeout_sec": self.agent_timeout_sec,
                "max_wall_seconds": self.max_wall_seconds,
                "plateau_seconds": self.plateau_seconds,
                "max_cost_usd": self.max_cost_usd,
                "max_tokens": self.max_tokens,
            },
            "sandbox": {
                "provider": self.sandbox_provider,
                "topology": self.sandbox_topology,
                "lease_scope": self.sandbox_lease_scope,
                "batch_size": self.sandbox_batch_size,
            },
            **(
                {"autoresearch": {"role_models": self.role_models.to_dict()}}
                if self.role_models is not None
                else {}
            ),
            "loopback": self.loopback,
            **({"experimental": True} if self.experimental else {}),
            "output_dir": str(self.output_dir) if self.output_dir is not None else None,
            "source_path": str(self.source_path) if self.source_path is not None else None,
        }

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        source_path: Optional[Path] = None,
    ) -> OptimizationRequest:
        """Parse standalone request TOML/JSON or `optimizer.toml` with `[autoresearch]`/`[swarm]`."""
        base_dir = source_path.parent if source_path is not None else Path.cwd()
        raw_exec_ov = raw.get("execution_override")
        if raw_exec_ov is not None and not isinstance(raw_exec_ov, Mapping):
            raise ValueError("execution_override must be a mapping")
        exec_ov = raw_exec_ov if isinstance(raw_exec_ov, Mapping) else {}
        ov_placement = _section(exec_ov, "sandbox_placement")
        req_sec = raw.get("request") if isinstance(raw.get("request"), Mapping) else {}
        ar_sec = raw.get("autoresearch") if isinstance(raw.get("autoresearch"), Mapping) else {}
        target = raw.get("target") if isinstance(raw.get("target"), Mapping) else {}
        swarm = raw.get("swarm") if isinstance(raw.get("swarm"), Mapping) else {}
        models_sec = raw.get("models") if isinstance(raw.get("models"), Mapping) else {}
        proposer_sec = raw.get("proposer") if isinstance(raw.get("proposer"), Mapping) else {}
        budget = raw.get("budget") if isinstance(raw.get("budget"), Mapping) else {}
        stop_sec = raw.get("stop") if isinstance(raw.get("stop"), Mapping) else {}
        sandbox = raw.get("sandbox") if isinstance(raw.get("sandbox"), Mapping) else {}

        topology = _requested_topology(raw)
        is_single = topology == "single"

        topo_opts = (
            exec_ov.get("controller_options")
            if isinstance(exec_ov.get("controller_options"), Mapping)
            else (
                swarm.get("options")
                if isinstance(swarm.get("options"), Mapping)
                else (ar_sec.get("options") if isinstance(ar_sec.get("options"), Mapping) else {})
            )
        )

        # Resolve target kind & details
        target_url = str(target.get("base_url") or target.get("url") or "").strip() or None
        raw_ws = target.get("workspace") or ar_sec.get("workspace")
        target_ws: Optional[Path] = None
        if raw_ws:
            ws_p = Path(str(raw_ws)).expanduser()
            target_ws = (ws_p if ws_p.is_absolute() else (base_dir / ws_p)).resolve()

        raw_kind = str(target.get("kind") or "").strip().lower()
        suite_raw = str(
            target.get("suite") or target.get("variant") or raw.get("variant") or ""
        ).strip().lower()

        if raw_kind in ("container", "http"):
            target_kind = "container"
            variant = None
            suite = suite_raw or "container"
        elif raw_kind == "harbor":
            target_kind = "harbor"
            variant = None
            suite = suite_raw or (target_ws.name if target_ws else "harbor")
        elif raw_kind in ("workspace", "local"):
            target_kind = "workspace"
            variant = None
            suite = suite_raw or (target_ws.name if target_ws else "workspace")
        elif raw_kind in ("python_callback", "callback"):
            target_kind = "callback"
            variant = None
            suite = suite_raw or "callback"
        elif target_url:
            target_kind = "container"
            variant = None
            suite = suite_raw or "container"
        elif target_ws is not None:
            target_kind = "harbor" if (target_ws / "tests").is_dir() else "workspace"
            variant = None
            suite = suite_raw or target_ws.name
        else:
            target_kind = "suite"
            suite_key = suite_raw or "classic"
            variant = _SUITE_TO_VARIANT.get(suite_key)
            if variant is None:
                raise ValueError(
                    f"Unsupported target suite/variant {suite_key!r}; expected classic, full, or rogue"
                )
            suite = f"cybernetics-rs-{variant}"

        workers = int(exec_ov.get("workers") or swarm.get("workers") or ar_sec.get("workers") or (1 if is_single else 3))
        for sec_name, sec in (("", raw), ("swarm", swarm), ("autoresearch", ar_sec), ("stop", stop_sec), ("budget", budget)):
            reject_rounds(sec, sec_name)  # RemovedKnobError is a ValueError
            reject_plateau_rounds(sec, sec_name)

        raw_pool = (
            exec_ov.get("model_pool")
            or models_sec.get("pool")
            or models_sec.get("models")
            or ar_sec.get("models")
            or raw.get("models")
        )
        if isinstance(raw_pool, str):
            pool = tuple(m.strip() for m in raw_pool.split(",") if m.strip())
        elif isinstance(raw_pool, (list, tuple)):
            pool = tuple(str(m).strip() for m in raw_pool if str(m).strip())
        elif proposer_sec.get("model"):
            pool = (str(proposer_sec["model"]).strip(),)
        else:
            pool = DEFAULT_MODEL_POOL

        effort = str(
            exec_ov.get("reasoning_effort")
            or models_sec.get("effort")
            or proposer_sec.get("effort")
            or ar_sec.get("effort")
            or raw.get("effort")
            or "medium"
        ).strip()

        default_timeout = 900 if is_single else 300
        default_cost = 5.0 if is_single else 10.0
        agent_timeout_sec = int(
            exec_ov.get("agent_timeout_seconds")
            or budget.get("agent_timeout_sec")
            or ar_sec.get("agent_timeout_sec")
            or target.get("timeout_seconds")
            or default_timeout
        )
        max_wall_seconds = float(
            budget.get("max_wall_seconds")
            or stop_sec.get("max_wall_seconds")
            or ar_sec.get("max_wall_seconds")
            or 1200.0
        )
        raw_max_cost = next(
            (
                v
                for v in (
                    budget.get("max_cost_usd"),
                    stop_sec.get("cap_usd"),
                    ar_sec.get("max_cost_usd"),
                )
                if v is not None
            ),
            default_cost,
        )
        max_cost_usd = float(raw_max_cost)
        raw_max_tokens = budget.get("max_tokens") or stop_sec.get("max_tokens") or ar_sec.get("max_tokens")
        max_tokens = int(raw_max_tokens) if raw_max_tokens else None
        sandbox_provider = str(
            sandbox.get("provider")
            or ar_sec.get("sandbox")
            or raw.get("sandbox")
            or "modal"
        ).strip().lower()
        sandbox_topology = str(
            ov_placement.get("topology")
            or sandbox.get("topology")
            or ar_sec.get("sandbox_topology")
            or raw.get("sandbox_topology")
            or "isolated"
        ).strip().lower()
        default_scope = "worker" if sandbox_topology == "isolated" else "run"
        sandbox_lease_scope = str(
            ov_placement.get("lease_scope")
            or sandbox.get("lease_scope")
            or ar_sec.get("sandbox_lease_scope")
            or raw.get("sandbox_lease_scope")
            or default_scope
        ).strip().lower()
        sandbox_batch_size = int(
            ov_placement.get("batch_size")
            or sandbox.get("batch_size")
            or ar_sec.get("sandbox_batch_size")
            or raw.get("sandbox_batch_size")
            or (4 if sandbox_topology == "batch" else 1)
        )

        raw_tasks = target.get("tasks") if isinstance(target.get("tasks"), Mapping) else {}
        raw_seed = raw.get("seed_policy") if isinstance(raw.get("seed_policy"), Mapping) else (
            ar_sec.get("seed_policy") if isinstance(ar_sec.get("seed_policy"), Mapping) else {}
        )
        out_raw = raw.get("output_dir") or req_sec.get("output_dir") or ar_sec.get("output_dir")
        out_dir = Path(str(out_raw)).expanduser().resolve() if out_raw else None
        loopback = bool(raw.get("loopback", ar_sec.get("loopback", req_sec.get("loopback", False))))

        req = cls(
            target_kind=target_kind,
            suite=suite,
            variant=variant,
            target_url=target_url,
            target_workspace=target_ws,
            target_tasks=MappingProxyType(dict(raw_tasks)),
            seed_policy=MappingProxyType({str(k): str(v) for k, v in raw_seed.items()}),
            topology=topology,
            topology_options=MappingProxyType(dict(topo_opts)),
            workers=workers,
            models=pool,
            role_models=(
                RoleModelRoster.from_mapping(ar_sec["role_models"])
                if "role_models" in ar_sec
                else None
            ),
            effort=effort,
            agent_timeout_sec=agent_timeout_sec,
            max_wall_seconds=max_wall_seconds,
            max_cost_usd=max_cost_usd,
            max_tokens=max_tokens,
            sandbox_provider=sandbox_provider,
            sandbox_topology=sandbox_topology,
            sandbox_lease_scope=sandbox_lease_scope,
            sandbox_batch_size=sandbox_batch_size,
            auto_scale=bool(ar_sec.get("auto_scale", raw.get("auto_scale", True))),
            plateau_seconds=float(
                next(
                    (sec[k] for sec in (budget, stop_sec, ar_sec) for k in ("plateau_seconds_max", "plateau_seconds") if sec.get(k) is not None),
                    DEFAULT_PLATEAU_SECONDS,
                )
            ),
            stop_on_root_verified=bool(ar_sec.get("stop_on_root_verified", True)),
            loopback=loopback,
            output_dir=out_dir,
            source_path=source_path,
            experimental=_requested_experimental(raw),
        )
        req.validate()
        return req


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name)
    return value if isinstance(value, Mapping) else {}


def _requested_topology(raw: Mapping[str, Any]) -> str:
    exec_ov = _section(raw, "execution_override")
    req_sec, ar_sec, swarm = _section(raw, "request"), _section(raw, "autoresearch"), _section(raw, "swarm")
    algo_raw = str(
        exec_ov.get("algorithm")
        or raw.get("algorithm")
        or raw.get("algorithm_id")
        or req_sec.get("algorithm")
        or ar_sec.get("algorithm")
        or ""
    ).strip().lower()
    raw_topology = str(
        exec_ov.get("topology")
        or swarm.get("topology")
        or ar_sec.get("topology")
        or req_sec.get("topology")
        or raw.get("topology")
        or ("single" if algo_raw in _SINGLE_ALIASES else _default_swarm_topology())
    ).strip().lower()
    return get_topology(raw_topology).name


def _default_swarm_topology() -> str:
    from ..launcher import pinned_temper_backend

    # Release AR-SWARM runs only on the Temper machine, which drives agy-inspired.
    return "agy-inspired" if pinned_temper_backend() is not None else "parallel-relay"


def _requested_experimental(raw: Mapping[str, Any]) -> bool:
    values = [
        section.get("experimental")
        for section in (raw, _section(raw, "request"), _section(raw, "autoresearch"))
        if "experimental" in section
    ]
    if any(type(value) is not bool for value in values):
        raise ValueError("experimental must be a boolean")
    return any(values)


def requested_autoresearch_admission(raw: Mapping[str, Any]) -> tuple[str, bool]:
    """Return the canonical AR algorithm and the document's experimental opt-in.

    Cheap: resolves only the topology, so launch surfaces can admit a request
    before full parsing resolves workspaces or providers.
    """
    single = _requested_topology(raw) == "single"
    return ("autoresearch" if single else "autoresearch-swarms"), _requested_experimental(raw)


def load_optimization_request(path: Path | str) -> OptimizationRequest:
    """Load and validate an OptimizationRequest from a `.toml` or `.json` file."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Optimization request file not found: {file_path}")
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Failed to read optimization request {file_path}: {exc}") from exc

    if file_path.suffix.lower() == ".toml":
        try:
            doc = tomllib.loads(raw_text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {file_path}: {exc}") from exc
    elif file_path.suffix.lower() == ".json":
        try:
            doc = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {file_path}: {exc}") from exc
    else:
        raise ValueError(f"Unsupported request file format {file_path.suffix!r}; use .toml or .json")

    if not isinstance(doc, Mapping):
        raise ValueError(f"Optimization request must be a table/object in {file_path}")
    return OptimizationRequest.from_mapping(doc, source_path=file_path)
