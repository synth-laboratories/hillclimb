"""Validated spec, checkout readiness, and 1-episode TOML config generation for Craftax ReAct."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Any

from . import launcher
from .logs import PreflightError

__all__ = [
    "CRAFTAX_REACT_POLICY_LABEL",
    "CRAFTAX_REACT_PROTOCOL",
    "CRAFTAX_REACT_TASK_ID",
    "DEFAULT_EPISODE_SPEC",
    "MAX_UNAUTHORISED_TRANCHE_USD",
    "CraftaxReactEpisodeSpec",
    "CraftaxReactLauncherError",
    "CraftaxReactReadiness",
    "EntrypointKind",
    "EntrypointPreference",
    "LaunchMode",
    "inspect_craftax_react_readiness",
    "render_single_episode_toml",
    "resolve_craftax_eval_synth_root",
    "write_single_episode_config",
]

CRAFTAX_REACT_TASK_ID = "craftax-eval-react-single-episode"
CRAFTAX_REACT_PROTOCOL = "craftax-synth-v2"
CRAFTAX_REACT_POLICY_LABEL = "luna6-low"
MAX_UNAUTHORISED_TRANCHE_USD = 50.0

_POLICY_REL = Path("examples/policies/luna6-low/policy.toml")
_COHORT_REL = Path("runs/configs/luna6-v2.toml")
_VENV_CLI_REL = Path(".venv/bin/craftax-eval")
_ENGINE_REL = Path(".build/native/release/craftax_gold")
_MODULE_RELS = (
    Path("src/craftax_eval/__init__.py"),
    Path("src/craftax_eval/cli.py"),
    Path("src/craftax_eval/runner.py"),
)


class LaunchMode(StrEnum):
    """Explicit task launch modes distinguishing standalone ReAct from Harbor/GELO/OHCO."""

    STANDALONE_CRAFTAX_EVAL = "standalone_craftax_eval"
    HARBOR = "harbor"
    GELO = "gelo"
    HH_OHCO = "hh_ohco"


class EntrypointKind(StrEnum):
    """Concrete invocation mechanism resolved for the standalone `craftax-eval` CLI."""

    VENV_CLI = "venv_cli"
    PYTHON_MODULE = "python_module"
    UNAVAILABLE = "unavailable"


class EntrypointPreference(StrEnum):
    """Caller selection policy for locating the `craftax-eval` runner entrypoint."""

    AUTO = "auto"
    VENV_ONLY = "venv_only"
    PYTHON_MODULE = "python_module"


class CraftaxReactLauncherError(PreflightError):
    """Typed failure raised when standalone Craftax ReAct preflight or verification fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _err(code: str, msg: str) -> CraftaxReactLauncherError:
    return CraftaxReactLauncherError(code, msg)


def _json_val(v: object) -> object:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, StrEnum):
        return v.value
    if isinstance(v, tuple):
        return [_json_val(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _json_val(val) for k, val in v.items()}
    return v


def _as_dict(inst: object, *, skip: frozenset[str] = frozenset()) -> dict[str, object]:
    return {
        f.name: _json_val(getattr(inst, f.name))
        for f in fields(inst)  # type: ignore[arg-type]
        if f.name not in skip
    }


def _finite_pos(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise _err("invalid_spec", f"{name} must be a finite positive number, got {val!r}")
    parsed = float(val)
    if parsed <= 0:
        raise _err("invalid_spec", f"{name} must be a finite positive number, got {val!r}")
    return parsed


@dataclass(frozen=True, slots=True)
class CraftaxReactEpisodeSpec:
    """Validated parameters for a single-episode non-HH Craftax ReAct launch."""

    seed: int = 0
    model: str = "gpt-6-luna"
    effort: str = "low"
    world: str = "craftax_default"
    rules: str = "symbolic_survival"
    max_steps: int = 450
    max_calls: int = 60
    max_seconds: int = 900
    max_usd: float = 0.48
    compact_every: int = 16
    parallelism: int = 1
    protocol: str = CRAFTAX_REACT_PROTOCOL
    policy_label: str = CRAFTAX_REACT_POLICY_LABEL

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise _err("invalid_spec", f"seed must be a nonnegative integer, got {self.seed!r}")
        for name in ("model", "effort", "world", "rules", "protocol", "policy_label"):
            val = getattr(self, name)
            if not isinstance(val, str) or not val.strip():
                raise _err("invalid_spec", f"{name} must be a non-empty string, got {val!r}")
        for name in ("max_steps", "max_calls", "max_seconds", "compact_every"):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise _err("invalid_spec", f"{name} must be a positive integer, got {val!r}")
        if type(self.parallelism) is not int or self.parallelism != 1:
            raise _err(
                "invalid_spec",
                f"single-episode ReAct requires parallelism == 1, got {self.parallelism!r}",
            )
        if _finite_pos(self.max_usd, "max_usd") > MAX_UNAUTHORISED_TRANCHE_USD:
            raise _err(
                "budget_exceeds_tranche",
                f"max_usd={self.max_usd:.2f} exceeds single-tranche limit ${MAX_UNAUTHORISED_TRANCHE_USD:.2f}",
            )

    @property
    def seeds(self) -> tuple[int, ...]:
        return (self.seed,)

    @property
    def aggregate_max_usd(self) -> float:
        return round(float(self.max_usd) * len(self.seeds), 6)

    def to_dict(self) -> dict[str, object]:
        return {
            **_as_dict(self),
            "seeds": [self.seed],
            "max_usd": float(self.max_usd),
            "aggregate_max_usd": self.aggregate_max_usd,
        }


DEFAULT_EPISODE_SPEC = CraftaxReactEpisodeSpec()


@dataclass(frozen=True, slots=True)
class CraftaxReactReadiness:
    """Structured checkout readiness report for standalone `craftax-eval-synth`."""

    repo_root: Path
    runnable: bool
    blocked_reason: str | None
    missing_paths: tuple[str, ...]
    entrypoint_kind: EntrypointKind
    entrypoint_argv_prefix: tuple[str, ...]
    env_overrides: Mapping[str, str]
    venv_cli_path: Path
    venv_cli_present: bool
    python_module_available: bool
    policy_path: Path
    cohort_config_path: Path
    engine_binary_path: Path
    engine_binary_present: bool

    def __post_init__(self) -> None:
        if self.runnable and (
            self.blocked_reason is not None
            or self.missing_paths
            or self.entrypoint_kind is EntrypointKind.UNAVAILABLE
            or not self.entrypoint_argv_prefix
            or not self.engine_binary_present
        ):
            raise _err("invalid_readiness", "runnable readiness invariant violated")
        if not self.runnable and not self.blocked_reason:
            raise _err("invalid_readiness", "non-runnable readiness must carry blocked_reason")

    def to_dict(self) -> dict[str, object]:
        return _as_dict(self)


def resolve_craftax_eval_synth_root(
    repo_root: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the sibling `craftax-eval-synth` checkout path without implicit fallbacks."""
    if repo_root is not None:
        return Path(repo_root).expanduser().resolve()
    active = os.environ if env is None else env
    for key in ("CRAFTAX_EVAL_SYNTH_ROOT", "HILLCLIMB_CRAFTAX_DONOR"):
        if (raw := active.get(key)) and raw.strip():
            return Path(raw.strip()).expanduser().resolve()
    if (local_src := launcher.local_source()) is not None:
        parent = (
            local_src.parent.parent if local_src.parent.name == "worktrees" else local_src.parent
        )
        sibling = (parent / "craftax-eval-synth").resolve()
        if sibling.is_dir():
            return sibling
    return (Path.home() / "GitHub" / "craftax-eval-synth").resolve()


def _resolve_python(python_executable: Path | str | None) -> Path | None:
    if python_executable is None or not str(python_executable).strip():
        return None
    raw = str(python_executable).strip()
    cand = Path(raw).expanduser()
    if cand.is_absolute() or os.sep in raw:
        res = cand.resolve()
        return res if res.is_file() and os.access(res, os.X_OK) else None
    found = shutil.which(raw)
    return Path(found).resolve() if found else None


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _parse_toml(path: Path, label: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        return None, f"invalid_{label}_toml: {path} ({exc})"
    if isinstance(parsed, dict):
        return parsed, None
    return None, f"invalid_{label}_toml: {path} not a table"


def inspect_craftax_react_readiness(
    repo_root: Path | str | None = None,
    *,
    entrypoint_mode: EntrypointPreference | str = EntrypointPreference.AUTO,
    python_executable: Path | str | None = sys.executable,
    env: Mapping[str, str] | None = None,
) -> CraftaxReactReadiness:
    """Validate `craftax-eval-synth` checkout readiness in a single preflight pass."""
    try:
        pref = (
            entrypoint_mode
            if isinstance(entrypoint_mode, EntrypointPreference)
            else EntrypointPreference(entrypoint_mode)
        )
    except ValueError as exc:
        raise _err(
            "invalid_entrypoint_mode", f"Unsupported entrypoint_mode {entrypoint_mode!r}"
        ) from exc

    active_env = os.environ if env is None else env
    root = resolve_craftax_eval_synth_root(repo_root, env=active_env)
    policy_path = (root / _POLICY_REL).resolve()
    cohort_path = (root / _COHORT_REL).resolve()
    venv_cli = (root / _VENV_CLI_REL).resolve()
    env_engine = (active_env.get("CRAFTAX_ENGINE_BIN") or "").strip()
    engine_bin = (
        Path(env_engine).expanduser().resolve() if env_engine else (root / _ENGINE_REL).resolve()
    )

    missing: list[str] = []
    blockers: list[str] = []
    if not root.is_dir():
        missing.append(str(root))
        blockers.append(f"missing_repo_root: {root}")
    for path, code, label in (
        (policy_path, "missing_policy_toml", "policy"),
        (cohort_path, "missing_cohort_config", "cohort_config"),
    ):
        if not path.is_file():
            missing.append(str(path))
            blockers.append(f"{code}: {path}")
        elif (err := _parse_toml(path, label)[1]) is not None:
            blockers.append(err)

    engine_ok = engine_bin.is_file() and os.access(engine_bin, os.X_OK)
    if not engine_bin.is_file():
        missing.append(str(engine_bin))
        blockers.append(f"missing_engine_binary: {engine_bin}")
    elif not engine_ok:
        blockers.append(f"engine_binary_not_executable: {engine_bin}")

    venv_ok = venv_cli.is_file() and os.access(venv_cli, os.X_OK)
    venv_non_exec = venv_cli.is_file() and not os.access(venv_cli, os.X_OK)
    missing_mod = [
        str((root / rel).resolve()) for rel in _MODULE_RELS if not (root / rel).is_file()
    ]
    resolved_py = _resolve_python(python_executable)
    py_ver_ok = resolved_py is not None and (
        resolved_py != Path(sys.executable).resolve() or sys.version_info >= (3, 11)
    )
    mod_ok = root.is_dir() and not missing_mod and resolved_py is not None and py_ver_ok

    env_overrides: dict[str, str] = {"CRAFTAX_ENGINE_BIN": str(engine_bin)} if env_engine else {}
    ep_kind, ep_prefix = EntrypointKind.UNAVAILABLE, ()
    if venv_ok and pref in {EntrypointPreference.AUTO, EntrypointPreference.VENV_ONLY}:
        ep_kind, ep_prefix = EntrypointKind.VENV_CLI, (str(venv_cli),)
    elif (
        mod_ok
        and resolved_py is not None
        and pref in {EntrypointPreference.AUTO, EntrypointPreference.PYTHON_MODULE}
    ):
        ep_kind, ep_prefix = (
            EntrypointKind.PYTHON_MODULE,
            (str(resolved_py), "-m", "craftax_eval.cli"),
        )
        env_overrides["PYTHONPATH"] = str((root / "src").resolve())
    elif pref is EntrypointPreference.VENV_ONLY:
        if venv_non_exec:
            blockers.append(f"venv_cli_not_executable: {venv_cli}")
        else:
            missing.append(str(venv_cli))
            blockers.append(f"missing_venv_cli: {venv_cli}")
    elif pref is EntrypointPreference.PYTHON_MODULE:
        missing.extend(missing_mod)
        if resolved_py is None:
            blockers.append("missing_python_interpreter: Python 3.11+ not available")
        elif not py_ver_ok:
            blockers.append("unsupported_python_version: Python 3.11+ required")
        if missing_mod:
            blockers.append(f"missing_craftax_eval_module_files: {', '.join(missing_mod)}")
    else:
        if venv_non_exec:
            blockers.append(f"venv_cli_not_executable: {venv_cli}")
        else:
            missing.append(str(venv_cli))
        missing.extend(missing_mod)
        blockers.append(
            "missing_craftax_eval_entrypoint: neither .venv/bin/craftax-eval nor craftax_eval.cli module is runnable"
        )

    return CraftaxReactReadiness(
        repo_root=root,
        runnable=not blockers and ep_kind is not EntrypointKind.UNAVAILABLE,
        blocked_reason="; ".join(blockers) if blockers else None,
        missing_paths=tuple(dict.fromkeys(missing)),
        entrypoint_kind=ep_kind,
        entrypoint_argv_prefix=ep_prefix,
        env_overrides=env_overrides,
        venv_cli_path=venv_cli,
        venv_cli_present=venv_ok,
        python_module_available=mod_ok,
        policy_path=policy_path,
        cohort_config_path=cohort_path,
        engine_binary_path=engine_bin,
        engine_binary_present=engine_ok,
    )


def _validate_policy_toml(policy_path: Path, spec: CraftaxReactEpisodeSpec) -> dict[str, Any]:
    if not policy_path.is_file():
        raise _err("missing_policy_toml", f"Luna-low policy.toml not found: {policy_path}")
    if policy_path.parent.name != spec.policy_label:
        raise _err(
            "policy_label_mismatch",
            f"Expected policy dir {spec.policy_label!r}, got {policy_path.parent.name!r}",
        )
    doc, err = _parse_toml(policy_path, "policy")
    if err is not None or doc is None:
        raise _err("invalid_policy_toml", err or "invalid policy.toml")
    if doc.get("model") != spec.model:
        raise _err(
            "policy_model_mismatch",
            f"{policy_path}: expected model={spec.model!r}, got {doc.get('model')!r}",
        )
    if doc.get("effort") != spec.effort:
        raise _err(
            "policy_effort_mismatch",
            f"{policy_path}: expected effort={spec.effort!r}, got {doc.get('effort')!r}",
        )
    pmin, pmax = doc.get("plan_min"), doc.get("plan_max")
    if type(pmin) is not int or type(pmax) is not int or not (1 <= pmin <= pmax <= 100):
        raise _err("invalid_policy_toml", f"{policy_path}: invalid plan bounds {pmin!r}..{pmax!r}")
    if doc.get("observation", "text") != "text":
        raise _err(
            "policy_observation_mismatch",
            f"{policy_path}: expected observation='text', got {doc.get('observation')!r}",
        )
    return doc


def _collect_contract_mismatches(
    table: Mapping[str, object],
    spec: CraftaxReactEpisodeSpec,
    *,
    check_parallelism: bool,
) -> list[str]:
    checks: list[tuple[str, object]] = [
        ("protocol", spec.protocol),
        ("world", spec.world),
        ("rules", spec.rules),
        ("max_steps", spec.max_steps),
        ("max_calls", spec.max_calls),
        ("max_seconds", spec.max_seconds),
        ("compact_every", spec.compact_every),
    ]
    if check_parallelism:
        checks.append(("parallelism", spec.parallelism))
    mismatches = [
        f"{k}={table.get(k)!r} != {want!r}"
        for k, want in checks
        if table.get(k) != want or (isinstance(want, int) and type(table.get(k)) is not int)
    ]
    raw_usd = table.get("max_usd")
    if (
        isinstance(raw_usd, bool)
        or not isinstance(raw_usd, (int, float))
        or not math.isfinite(float(raw_usd))
        or abs(float(raw_usd) - float(spec.max_usd)) > 1e-9
    ):
        mismatches.append(f"max_usd={raw_usd!r} != {spec.max_usd!r}")
    return mismatches


def render_single_episode_toml(
    policy_path: Path | str,
    spec: CraftaxReactEpisodeSpec = DEFAULT_EPISODE_SPEC,
) -> str:
    """Render and round-trip validate a 1-episode TOML config referencing `luna6-low/policy.toml`."""
    resolved = Path(policy_path).expanduser().resolve()
    _validate_policy_toml(resolved, spec)
    rendered = "\n".join(
        (
            f"protocol = {json.dumps(spec.protocol, ensure_ascii=False)}",
            f"policies = [{json.dumps(str(resolved), ensure_ascii=False)}]",
            f"seeds = [{spec.seed}]",
            f"world = {json.dumps(spec.world, ensure_ascii=False)}",
            f"rules = {json.dumps(spec.rules, ensure_ascii=False)}",
            f"max_steps = {spec.max_steps}",
            f"max_calls = {spec.max_calls}",
            f"max_seconds = {spec.max_seconds}",
            f"max_usd = {spec.max_usd:.2f}",
            f"compact_every = {spec.compact_every}",
            f"parallelism = {spec.parallelism}",
            "",
        )
    )
    parsed = tomllib.loads(rendered)
    if parsed.get("seeds") != [spec.seed] or len(parsed["seeds"]) != 1:
        raise _err(
            "config_roundtrip_error", f"Generated config did not round-trip to 1 seed [{spec.seed}]"
        )
    if abs(float(parsed["max_usd"]) * len(parsed["seeds"]) - spec.aggregate_max_usd) > 1e-9:
        raise _err(
            "config_roundtrip_error",
            "Generated config aggregate_max_usd drifted from single-episode cap",
        )
    return rendered


def write_single_episode_config(
    config_path: Path | str,
    *,
    repo_root: Path | str | None = None,
    spec: CraftaxReactEpisodeSpec = DEFAULT_EPISODE_SPEC,
    validate_cohort_reference: bool = True,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Write a validated 1-episode TOML config outside the `craftax-eval-synth` checkout."""
    root = resolve_craftax_eval_synth_root(repo_root, env=env)
    dest = Path(config_path).expanduser().resolve()
    if _is_relative_to(dest, root):
        raise _err(
            "repo_mutation_forbidden",
            f"Generated 1-episode config must be written outside {root}, got {dest}",
        )
    if validate_cohort_reference:
        cohort_path = (root / _COHORT_REL).resolve()
        if not cohort_path.is_file():
            raise _err("missing_cohort_config", f"Reference cohort config not found: {cohort_path}")
        cohort, err = _parse_toml(cohort_path, "cohort_config")
        if err is not None or cohort is None:
            raise _err("invalid_cohort_config", err or "invalid cohort config")
        if mismatches := _collect_contract_mismatches(cohort, spec, check_parallelism=False):
            raise _err("cohort_contract_mismatch", f"{cohort_path}: {'; '.join(mismatches)}")
    content = render_single_episode_toml((root / _POLICY_REL).resolve(), spec=spec)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, dest)
    except OSError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise _err(
            "config_write_failed", f"Failed to write generated 1-episode config {dest}: {exc}"
        ) from exc
    return dest
