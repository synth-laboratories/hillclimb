"""Top-level ``optimizer.toml`` schema dataclasses, parsing, and loading."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..autoresearch.role_roster import RoleModelRoster, RoleRosterError
from ..launcher import ALGORITHM_CHOICES, OptimizerType, canonical_algorithm, optimizer_type_for
from ..removed_knobs import WALL_STOP_REASON, derived_step_bound, effective_wall_seconds
from ._common import (
    OptimizerConfigError,
    PathSecurityError,
    _SCHEMA_VERSION,
    _reject_unknown_keys,
    _require_bool,
    _require_float,
    _require_int,
    _require_mapping,
    _require_nonempty_str,
    _require_str_tuple,
)
from .algo_sections import (
    GeloSectionConfig,
    MapoSectionConfig,
    _parse_gelo_section,
    _parse_mapo_section,
)
from .context import (
    ProposerContextConfig,
    ProposerGuidelinesConfig,
    _parse_context,
    _parse_guidelines,
)
from .objectives import ObjectivesConfig, _parse_objectives
from .scoring import ScoringConfig, _parse_scoring
from .write_mask import WriteMaskConfig, _parse_write_mask
from ..target_identity import TargetPins


@dataclass(frozen=True, slots=True)
class LimitsConfig:
    max_rpm: int = 600
    max_tpm: int = 4_000_000
    rollout_parallelism: int = 8
    proposer_parallelism: int = 1
    request_timeout_seconds: float = 120.0
    max_retries_429: int = 3
    backoff_base_seconds: float = 0.5

    def to_queue_limits(self) -> dict[str, int]:
        proposer_slots = min(self.proposer_parallelism, 64)
        total_slots = min(1024, max(proposer_slots + 1, self.rollout_parallelism + proposer_slots))
        proposer_rpm = max(1, min(self.max_rpm - 1, max(10, self.max_rpm // 10)))
        total_rpm = min(100_000, max(proposer_rpm + 1, self.max_rpm))
        proposer_tpm = max(1, min(self.max_tpm - 1024, max(65_536, self.max_tpm // 4)))
        total_tpm = min(1_000_000_000, max(proposer_tpm + 32_768, self.max_tpm))
        return {
            "slots": total_slots,
            "requests_per_minute": total_rpm,
            "tokens_per_minute": total_tpm,
            "proposer_slots": proposer_slots,
            "proposer_requests_per_minute": proposer_rpm,
            "proposer_tokens_per_minute": proposer_tpm,
        }


def _parse_limits(raw: Mapping[str, object]) -> LimitsConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "max_rpm",
                "max_tpm",
                "rollout_parallelism",
                "proposer_parallelism",
                "request_timeout_seconds",
                "max_retries_429",
                "backoff_base_seconds",
            }
        ),
        "limits",
    )
    return LimitsConfig(
        max_rpm=_require_int(raw.get("max_rpm", 600), "limits.max_rpm", minimum=2, maximum=100_000),
        max_tpm=_require_int(
            raw.get("max_tpm", 4_000_000), "limits.max_tpm", minimum=2048, maximum=1_000_000_000
        ),
        rollout_parallelism=_require_int(
            raw.get("rollout_parallelism", 8), "limits.rollout_parallelism", minimum=1, maximum=960
        ),
        proposer_parallelism=_require_int(
            raw.get("proposer_parallelism", 1), "limits.proposer_parallelism", minimum=1, maximum=64
        ),
        request_timeout_seconds=_require_float(
            raw.get("request_timeout_seconds", 120.0),
            "limits.request_timeout_seconds",
            minimum=0.0,
            allow_zero=False,
        ),
        max_retries_429=_require_int(
            raw.get("max_retries_429", 3), "limits.max_retries_429", minimum=0, maximum=16
        ),
        backoff_base_seconds=_require_float(
            raw.get("backoff_base_seconds", 0.5),
            "limits.backoff_base_seconds",
            minimum=0.0,
            allow_zero=False,
        ),
    )


@dataclass(frozen=True, slots=True)
class StopConfig:
    cap_usd: float = 1.0
    max_metric_calls: Optional[int] = None
    # None = the shared default wall limit (`removed_knobs.DEFAULT_WALL_SECONDS`), still enforced.
    max_wall_seconds: Optional[float] = None
    plateau_seconds: Optional[float] = None
    tokens_max: Optional[int] = None
    target_score: Optional[float] = None

    def step_bound(self) -> int:
        """Internal daemon `iterations` bound: from wall time, never below the evaluation budget."""
        return derived_step_bound(self.max_wall_seconds, self.max_metric_calls)

    def check_stop(
        self,
        *,
        spent_usd: Optional[float],
        metric_calls: int,
        elapsed_seconds: float,
        best_score: Optional[float],
        seconds_since_improvement: Optional[float] = None,
        total_tokens: Optional[int] = None,
    ) -> Optional[str]:
        if self.target_score is not None and best_score is not None and best_score >= self.target_score:
            return "target_score"
        if spent_usd is not None and spent_usd >= self.cap_usd and self.cap_usd > 0.0:
            return "cap_usd"
        if self.tokens_max is not None and total_tokens is not None and total_tokens >= self.tokens_max:
            return "tokens_max"
        if self.max_metric_calls is not None and metric_calls >= self.max_metric_calls:
            return "max_metric_calls"
        if elapsed_seconds >= effective_wall_seconds(self.max_wall_seconds):
            return WALL_STOP_REASON
        if (
            self.plateau_seconds is not None
            and seconds_since_improvement is not None
            and seconds_since_improvement >= self.plateau_seconds
        ):
            return "plateau_seconds_max"
        return None


def _parse_stop(raw: Mapping[str, object]) -> StopConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "cap_usd",
                "max_metric_calls",
                "max_wall_seconds",
                "plateau_seconds_max",
                "tokens_max",
                "target_score",
            }
        ),
        "stop",
    )
    cap_usd = _require_float(raw.get("cap_usd", 1.0), "stop.cap_usd", minimum=0.0)
    max_metric_calls = (
        _require_int(raw["max_metric_calls"], "stop.max_metric_calls", minimum=1)
        if "max_metric_calls" in raw
        else None
    )
    max_wall_seconds = (
        _require_float(
            raw["max_wall_seconds"], "stop.max_wall_seconds", minimum=0.0, allow_zero=False
        )
        if "max_wall_seconds" in raw
        else None
    )
    plateau_seconds = (
        _require_float(
            raw["plateau_seconds_max"], "stop.plateau_seconds_max", minimum=0.0, allow_zero=False
        )
        if "plateau_seconds_max" in raw
        else None
    )
    tokens_max = (
        _require_int(raw["tokens_max"], "stop.tokens_max", minimum=1) if "tokens_max" in raw else None
    )
    target_score = (
        _require_float(raw["target_score"], "stop.target_score")
        if "target_score" in raw
        else None
    )
    return StopConfig(
        cap_usd=cap_usd,
        max_metric_calls=max_metric_calls,
        max_wall_seconds=max_wall_seconds,
        plateau_seconds=plateau_seconds,
        tokens_max=tokens_max,
        target_score=target_score,
    )


@dataclass(frozen=True, slots=True)
class ProposerConfig:
    model: Optional[str] = None
    provider: Optional[str] = None
    url: Optional[str] = None
    api_key_env: Optional[str] = None
    effort: str = "medium"
    guidelines: ProposerGuidelinesConfig = field(default_factory=ProposerGuidelinesConfig)
    context: ProposerContextConfig = field(default_factory=ProposerContextConfig)


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    model: Optional[str] = None
    provider: Optional[str] = None
    url: Optional[str] = None
    api_key_env: Optional[str] = None
    write_mask: WriteMaskConfig = field(
        default_factory=lambda: WriteMaskConfig(mutable_levers=("stage2_system",))
    )


@dataclass(frozen=True, slots=True)
class TargetConfig:
    kind: str = "python_callback"
    base_url: Optional[str] = None
    namespace: str = "default"
    harness: str = "prompt_program"
    provider: str = "default"
    timeout_seconds: int = 30
    suite: Optional[str] = None
    workspace: Optional[str] = None
    # Image / evaluator digests a harbor or container target must resolve to (`[target.pins]`).
    pins: Optional[TargetPins] = None

    def __post_init__(self) -> None:
        if self.pins is not None and self.kind not in _PINNABLE_TARGET_KINDS:
            raise OptimizerConfigError(
                f"target.pins requires target.kind 'harbor' or 'container', got {self.kind!r}"
            )


_PINNABLE_TARGET_KINDS = frozenset({"harbor", "container"})


@dataclass(frozen=True, slots=True)
class AutoresearchSectionConfig:
    """Declarative `[autoresearch]` table inside `optimizer.toml`."""

    topology: Optional[str] = None
    workers: Optional[int] = None
    models: tuple[str, ...] = ()
    effort: Optional[str] = None
    agent_timeout_sec: Optional[int] = None
    sandbox: Optional[str] = None
    auto_scale: bool = True
    plateau_seconds: Optional[float] = None  # `plateau_seconds_max`; None = runtime default
    stop_on_root_verified: bool = True
    loopback: bool = False
    role_models: RoleModelRoster | None = None


@dataclass(frozen=True, slots=True)
class SwarmSectionConfig:
    """Declarative `[swarm]` table inside `optimizer.toml` for `AR-SWARM` topologies."""

    topology: Optional[str] = None
    workers: Optional[int] = None
    options: Mapping[str, object] = field(default_factory=dict)


def _parse_autoresearch_section(raw: Mapping[str, object]) -> AutoresearchSectionConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "topology",
                "workers",
                "models",
                "effort",
                "agent_timeout_sec",
                "sandbox",
                "auto_scale",
                "plateau_seconds_max",
                "stop_on_root_verified",
                "loopback",
                "role_models",
            }
        ),
        "autoresearch",
    )
    models: tuple[str, ...] = ()
    if "models" in raw:
        models = _require_str_tuple(raw["models"], "autoresearch.models")
    try:
        role_models = (
            RoleModelRoster.from_mapping(raw["role_models"]) if "role_models" in raw else None
        )
    except RoleRosterError as error:
        raise OptimizerConfigError(str(error)) from error
    return AutoresearchSectionConfig(
        role_models=role_models,
        topology=_require_nonempty_str(raw["topology"], "autoresearch.topology") if "topology" in raw else None,
        workers=_require_int(raw["workers"], "autoresearch.workers", minimum=1, maximum=128) if "workers" in raw else None,
        models=models,
        effort=_require_nonempty_str(raw["effort"], "autoresearch.effort") if "effort" in raw else None,
        agent_timeout_sec=(
            _require_int(raw["agent_timeout_sec"], "autoresearch.agent_timeout_sec", minimum=5, maximum=3600)
            if "agent_timeout_sec" in raw
            else None
        ),
        sandbox=_require_nonempty_str(raw["sandbox"], "autoresearch.sandbox") if "sandbox" in raw else None,
        auto_scale=_require_bool(raw.get("auto_scale", True), "autoresearch.auto_scale"),
        plateau_seconds=(
            _require_float(raw["plateau_seconds_max"], "autoresearch.plateau_seconds_max", minimum=0.0, allow_zero=False)
            if "plateau_seconds_max" in raw
            else None
        ),
        stop_on_root_verified=_require_bool(
            raw.get("stop_on_root_verified", True), "autoresearch.stop_on_root_verified"
        ),
        loopback=_require_bool(raw.get("loopback", False), "autoresearch.loopback"),
    )


def _parse_swarm_section(raw: Mapping[str, object]) -> SwarmSectionConfig:
    _reject_unknown_keys(raw, frozenset({"topology", "workers", "options"}), "swarm")
    opts = _require_mapping(raw.get("options", {}), "swarm.options")
    return SwarmSectionConfig(
        topology=_require_nonempty_str(raw["topology"], "swarm.topology") if "topology" in raw else None,
        workers=_require_int(raw["workers"], "swarm.workers", minimum=1, maximum=128) if "workers" in raw else None,
        options=dict(opts),
    )


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    schema_version: str = _SCHEMA_VERSION
    algorithm: str = "gepa"
    optimizer_type: OptimizerType = OptimizerType.SPECIALTY
    seed: int = 0
    minibatch: int = 4
    proposer: ProposerConfig = field(default_factory=ProposerConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    objectives: ObjectivesConfig = field(default_factory=ObjectivesConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    stop: StopConfig = field(default_factory=StopConfig)
    autoresearch: Optional[AutoresearchSectionConfig] = None
    swarm: Optional[SwarmSectionConfig] = None
    mapo: Optional[MapoSectionConfig] = None
    gelo: Optional[GeloSectionConfig] = None
    source_path: Optional[Path] = None

    @classmethod
    def from_toml(
        cls, path: Path | str, *, base_dir: Optional[Path] = None
    ) -> OptimizerConfig:
        return load_optimizer_toml(path, base_dir=base_dir)

    @classmethod
    def from_mapping(
        cls,
        document: Mapping[str, object],
        *,
        base_dir: Optional[Path] = None,
        source_path: Optional[Path] = None,
    ) -> OptimizerConfig:
        root_dir = (base_dir or (source_path.parent if source_path else Path.cwd())).resolve()
        _reject_unknown_keys(
            document,
            frozenset(
                {
                    "schema_version",
                    "algorithm",
                    "optimizer_type",
                    "seed",
                    "minibatch",
                    "proposer",
                    "scoring",
                    "objectives",
                    "policy",
                    "target",
                    "limits",
                    "stop",
                    "autoresearch",
                    "swarm",
                    "mapo",
                    "gelo",
                }
            ),
            "optimizer",
        )
        schema_version = _require_nonempty_str(
            document.get("schema_version", _SCHEMA_VERSION), "schema_version"
        )
        if schema_version != _SCHEMA_VERSION:
            raise OptimizerConfigError(
                f"unsupported optimizer.toml schema_version {schema_version!r}"
            )
        raw_algo = _require_nonempty_str(document.get("algorithm", "gepa"), "algorithm").lower()
        if raw_algo not in ALGORITHM_CHOICES:
            raise OptimizerConfigError(
                f"unsupported algorithm {raw_algo!r}; expected one of {ALGORITHM_CHOICES}"
            )
        algorithm = canonical_algorithm(raw_algo)
        expected_type = optimizer_type_for(algorithm)
        if "optimizer_type" in document:
            raw_type = _require_nonempty_str(document["optimizer_type"], "optimizer_type").strip().lower()
            try:
                declared_type = OptimizerType(raw_type)
            except ValueError as error:
                valid = tuple(t.value for t in OptimizerType)
                raise OptimizerConfigError(
                    f"unsupported optimizer_type {raw_type!r}; expected one of {valid}"
                ) from error
            if declared_type is not expected_type:
                raise OptimizerConfigError(
                    f"optimizer_type {declared_type.value!r} does not match algorithm {algorithm!r} "
                    f"(expected {expected_type.value!r})"
                )
            optimizer_type = declared_type
        else:
            optimizer_type = expected_type
        seed = _require_int(document.get("seed", 0), "seed", minimum=0)
        minibatch = _require_int(document.get("minibatch", 4), "minibatch", minimum=1, maximum=1024)

        raw_proposer = _require_mapping(document.get("proposer", {}), "proposer")
        _reject_unknown_keys(
            raw_proposer,
            frozenset({"model", "provider", "url", "api_key_env", "effort", "guidelines", "context"}),
            "proposer",
        )
        proposer = ProposerConfig(
            model=(
                _require_nonempty_str(raw_proposer["model"], "proposer.model")
                if "model" in raw_proposer
                else None
            ),
            provider=(
                _require_nonempty_str(raw_proposer["provider"], "proposer.provider")
                if "provider" in raw_proposer
                else None
            ),
            url=(
                _require_nonempty_str(raw_proposer["url"], "proposer.url")
                if "url" in raw_proposer
                else None
            ),
            api_key_env=(
                _require_nonempty_str(raw_proposer["api_key_env"], "proposer.api_key_env")
                if "api_key_env" in raw_proposer
                else None
            ),
            effort=_require_nonempty_str(raw_proposer.get("effort", "medium"), "proposer.effort"),
            guidelines=_parse_guidelines(
                _require_mapping(raw_proposer.get("guidelines", {}), "proposer.guidelines"),
                root_dir,
            ),
            context=_parse_context(
                _require_mapping(raw_proposer.get("context", {}), "proposer.context"),
                root_dir,
            ),
        )

        scoring = _parse_scoring(
            _require_mapping(document.get("scoring", {}), "scoring"), root_dir
        )
        objectives = _parse_objectives(
            _require_mapping(document.get("objectives", {}), "objectives")
        )

        raw_policy = _require_mapping(document.get("policy", {}), "policy")
        _reject_unknown_keys(
            raw_policy,
            frozenset({"model", "provider", "url", "api_key_env", "write_mask"}),
            "policy",
        )
        write_mask = (
            _parse_write_mask(_require_mapping(raw_policy["write_mask"], "policy.write_mask"))
            if "write_mask" in raw_policy
            else WriteMaskConfig(mutable_levers=("stage2_system",))
        )
        policy = PolicyConfig(
            model=(
                _require_nonempty_str(raw_policy["model"], "policy.model")
                if "model" in raw_policy
                else None
            ),
            provider=(
                _require_nonempty_str(raw_policy["provider"], "policy.provider")
                if "provider" in raw_policy
                else None
            ),
            url=(
                _require_nonempty_str(raw_policy["url"], "policy.url")
                if "url" in raw_policy
                else None
            ),
            api_key_env=(
                _require_nonempty_str(raw_policy["api_key_env"], "policy.api_key_env")
                if "api_key_env" in raw_policy
                else None
            ),
            write_mask=write_mask,
        )

        raw_target = _require_mapping(document.get("target", {}), "target")
        _reject_unknown_keys(
            raw_target,
            frozenset(
                {"kind", "base_url", "namespace", "harness", "provider", "timeout_seconds", "suite", "workspace", "pins"}
            ),
            "target",
        )
        target = TargetConfig(
            kind=_require_nonempty_str(raw_target.get("kind", "python_callback"), "target.kind"),
            base_url=(
                _require_nonempty_str(raw_target["base_url"], "target.base_url")
                if "base_url" in raw_target
                else None
            ),
            namespace=_require_nonempty_str(raw_target.get("namespace", "default"), "target.namespace"),
            harness=_require_nonempty_str(raw_target.get("harness", "prompt_program"), "target.harness"),
            provider=_require_nonempty_str(
                raw_target.get("provider", policy.provider or "default"), "target.provider"
            ),
            timeout_seconds=_require_int(
                raw_target.get("timeout_seconds", 30), "target.timeout_seconds", minimum=1, maximum=3600
            ),
            suite=_require_nonempty_str(raw_target["suite"], "target.suite") if "suite" in raw_target else None,
            workspace=_require_nonempty_str(raw_target["workspace"], "target.workspace") if "workspace" in raw_target else None,
            # A malformed pin refuses with its typed TargetPinRefusal code (target_pin_invalid).
            pins=(
                TargetPins.from_mapping(_require_mapping(raw_target["pins"], "target.pins"))
                if "pins" in raw_target
                else None
            ),
        )

        limits = _parse_limits(_require_mapping(document.get("limits", {}), "limits"))
        stop = _parse_stop(_require_mapping(document.get("stop", {}), "stop"))

        autoresearch_cfg: Optional[AutoresearchSectionConfig] = None
        swarm_cfg: Optional[SwarmSectionConfig] = None
        if "autoresearch" in document or "swarm" in document:
            if optimizer_type is not OptimizerType.AUTORESEARCH:
                raise OptimizerConfigError(
                    "[autoresearch] and [swarm] sections require optimizer_type = 'autoresearch' "
                    "(algorithm ar-single/ar-swarm/autoresearch/autoresearch-swarms)"
                )
            if "autoresearch" in document:
                autoresearch_cfg = _parse_autoresearch_section(
                    _require_mapping(document["autoresearch"], "autoresearch")
                )
            if "swarm" in document:
                swarm_cfg = _parse_swarm_section(
                    _require_mapping(document["swarm"], "swarm")
                )

        mapo_cfg: Optional[MapoSectionConfig] = None
        if "mapo" in document:
            if algorithm != "mapo":
                raise OptimizerConfigError("[mapo] section requires algorithm = 'mapo'")
            mapo_cfg = _parse_mapo_section(_require_mapping(document["mapo"], "mapo"))

        gelo_cfg: Optional[GeloSectionConfig] = None
        if "gelo" in document:
            if algorithm != "go-ex":
                raise OptimizerConfigError("[gelo] section requires algorithm = 'gelo' or 'go-ex'")
            gelo_cfg = _parse_gelo_section(_require_mapping(document["gelo"], "gelo"))

        return cls(
            schema_version=schema_version,
            algorithm=algorithm,
            optimizer_type=optimizer_type,
            seed=seed,
            minibatch=minibatch,
            proposer=proposer,
            scoring=scoring,
            objectives=objectives,
            policy=policy,
            target=target,
            limits=limits,
            stop=stop,
            autoresearch=autoresearch_cfg,
            swarm=swarm_cfg,
            mapo=mapo_cfg,
            gelo=gelo_cfg,
            source_path=source_path.resolve() if source_path is not None else None,
        )


def parse_optimizer_toml(
    raw: str, *, base_dir: Optional[Path] = None
) -> OptimizerConfig:
    """Parse and validate an ``optimizer.toml`` string."""
    if not isinstance(raw, str):
        raise OptimizerConfigError("optimizer.toml content must be text")
    try:
        parsed = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as error:
        raise OptimizerConfigError(f"invalid optimizer.toml syntax: {error}") from error
    return OptimizerConfig.from_mapping(parsed, base_dir=base_dir)


def load_optimizer_toml(
    path: Path | str, *, base_dir: Optional[Path] = None
) -> OptimizerConfig:
    """Load and validate an ``optimizer.toml`` file from disk."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise PathSecurityError(f"optimizer config file does not exist: {file_path}")
    try:
        raw = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise OptimizerConfigError(f"failed to read {file_path}: {error}") from error
    try:
        parsed = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as error:
        raise OptimizerConfigError(f"invalid TOML in {file_path}: {error}") from error
    return OptimizerConfig.from_mapping(
        parsed,
        base_dir=base_dir or file_path.parent,
        source_path=file_path,
    )
