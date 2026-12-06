"""Standalone non-HH Craftax Luna-low ReAct 1-episode launcher and catalog descriptor."""

from __future__ import annotations

import json
import math
import os
import shlex
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .craftax_react_spec import (
    CRAFTAX_REACT_POLICY_LABEL,
    CRAFTAX_REACT_PROTOCOL,
    CRAFTAX_REACT_TASK_ID,
    DEFAULT_EPISODE_SPEC,
    MAX_UNAUTHORISED_TRANCHE_USD,
    CraftaxReactEpisodeSpec,
    CraftaxReactLauncherError,
    CraftaxReactReadiness,
    EntrypointKind,
    EntrypointPreference,
    LaunchMode,
    _as_dict,
    _collect_contract_mismatches,
    _err,
    _finite_pos,
    _is_relative_to,
    _parse_toml,
    _validate_policy_toml,
    inspect_craftax_react_readiness,
    render_single_episode_toml,
    resolve_craftax_eval_synth_root,
    write_single_episode_config,
)

__all__ = [
    "CRAFTAX_REACT_POLICY_LABEL",
    "CRAFTAX_REACT_PROTOCOL",
    "CRAFTAX_REACT_TASK_ID",
    "DEFAULT_EPISODE_SPEC",
    "MAX_UNAUTHORISED_TRANCHE_USD",
    "CraftaxDescribeVerification",
    "CraftaxReactCommandPlan",
    "CraftaxReactEpisodeSpec",
    "CraftaxReactLauncherError",
    "CraftaxReactReadiness",
    "EntrypointKind",
    "EntrypointPreference",
    "LaunchMode",
    "build_launch_commands",
    "classify_launch_mode",
    "inspect_craftax_react_readiness",
    "render_single_episode_toml",
    "resolve_craftax_eval_synth_root",
    "run_describe_run",
    "standalone_task_catalog_entries",
    "verify_describe_run_payload",
    "write_single_episode_config",
]

_FORMAT_MODES = frozenset({"auto", "terminal", "plain", "json"})
_DISTINCT_SURFACES = ("craftax-hh-ohco", "craftax-classic-gelo", "cybernetics-rs-rust-policy")


@dataclass(frozen=True, slots=True)
class CraftaxReactCommandPlan:
    """Resolved `--describe-run` and live execution commands for 1-episode Craftax ReAct."""

    task_id: str
    launch_mode: LaunchMode
    config_path: Path
    output_dir: Path | None
    cwd: Path
    describe_argv: tuple[str, ...]
    execute_argv: tuple[str, ...]
    env_overrides: Mapping[str, str]
    spec: CraftaxReactEpisodeSpec
    readiness: CraftaxReactReadiness

    def to_dict(self) -> dict[str, object]:
        return {
            **_as_dict(self, skip=frozenset({"readiness", "spec"})),
            "describe_command": shlex.join(self.describe_argv),
            "execute_command": shlex.join(self.execute_argv),
            "spec": self.spec.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CraftaxDescribeVerification:
    """Verified plan summary parsed from `craftax-eval run --describe-run` JSON."""

    verified: bool
    task_id: str
    launch_mode: LaunchMode
    protocol: str
    policy_label: str
    model: str
    effort: str
    world: str
    rules: str
    seeds: tuple[int, ...]
    trial_count: int
    max_steps: int
    max_calls: int
    max_seconds: int
    max_usd: float
    aggregate_max_usd: float
    parallelism: int
    provider: tuple[str, ...]
    source_commit: str | None
    engine_binary_sha256: str | None
    raw_plan: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return _as_dict(self, skip=frozenset({"raw_plan"}))


def _validate_generated_config_file(
    config_path: Path,
    readiness: CraftaxReactReadiness,
    spec: CraftaxReactEpisodeSpec,
) -> None:
    if not config_path.is_file():
        raise _err("missing_generated_config", f"Single-episode config not found: {config_path}")
    if _is_relative_to(config_path, readiness.repo_root):
        raise _err(
            "repo_mutation_forbidden",
            f"Refusing to run generated config inside {readiness.repo_root}: {config_path}",
        )
    parsed, err = _parse_toml(config_path, "generated_config")
    if err is not None or parsed is None:
        raise _err("invalid_generated_config", err or "invalid generated config")
    if parsed.get("seeds") != [spec.seed]:
        raise _err(
            "seed_count_drift",
            f"{config_path}: expected seeds={[spec.seed]!r}, got {parsed.get('seeds')!r}",
        )
    if mismatches := _collect_contract_mismatches(parsed, spec, check_parallelism=True):
        raise _err("generated_config_drift", f"{config_path}: {'; '.join(mismatches)}")
    policies = parsed.get("policies")
    if not isinstance(policies, list) or len(policies) != 1 or not isinstance(policies[0], str):
        raise _err(
            "policy_drift", f"{config_path}: expected exactly 1 policy path, got {policies!r}"
        )
    resolved_policy = (config_path.parent / policies[0]).resolve()
    if resolved_policy != readiness.policy_path:
        raise _err(
            "policy_drift",
            f"{config_path}: expected policy {readiness.policy_path}, got {resolved_policy}",
        )
    _validate_policy_toml(resolved_policy, spec)


def build_launch_commands(
    readiness: CraftaxReactReadiness,
    config_path: Path | str,
    *,
    output_dir: Path | str | None = None,
    spec: CraftaxReactEpisodeSpec = DEFAULT_EPISODE_SPEC,
    format_mode: str = "json",
) -> CraftaxReactCommandPlan:
    """Construct plan-only (`--describe-run`) and live execution argv tuples."""
    if not readiness.runnable:
        raise _err(
            "checkout_not_runnable",
            f"craftax-eval-synth checkout is not runnable: {readiness.blocked_reason}",
        )
    if format_mode not in _FORMAT_MODES:
        raise _err("invalid_format_mode", f"Unsupported format_mode {format_mode!r}")
    cfg = Path(config_path).expanduser().resolve()
    _validate_generated_config_file(cfg, readiness, spec)
    resolved_out = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    if resolved_out is not None and _is_relative_to(resolved_out, readiness.repo_root):
        raise _err(
            "repo_mutation_forbidden",
            f"Output directory must live outside {readiness.repo_root}: {resolved_out}",
        )
    out_args = ("--output", str(resolved_out)) if resolved_out is not None else ()
    return CraftaxReactCommandPlan(
        task_id=CRAFTAX_REACT_TASK_ID,
        launch_mode=LaunchMode.STANDALONE_CRAFTAX_EVAL,
        config_path=cfg,
        output_dir=resolved_out,
        cwd=readiness.repo_root,
        describe_argv=(
            *readiness.entrypoint_argv_prefix,
            "run",
            "--config",
            str(cfg),
            *out_args,
            "--describe-run",
        ),
        execute_argv=(
            *readiness.entrypoint_argv_prefix,
            "run",
            "--config",
            str(cfg),
            *out_args,
            "--format",
            format_mode,
        ),
        env_overrides=dict(readiness.env_overrides),
        spec=spec,
        readiness=readiness,
    )


def verify_describe_run_payload(
    payload: Mapping[str, object],
    expected: CraftaxReactEpisodeSpec = DEFAULT_EPISODE_SPEC,
    *,
    require_engine_binary: bool = True,
) -> CraftaxDescribeVerification:
    """Fail closed unless `craftax-eval run --describe-run` confirms the 1-episode contract."""
    if not isinstance(payload, Mapping):
        raise _err(
            "invalid_describe_payload",
            f"--describe-run payload must be an object, got {type(payload).__name__}",
        )
    mismatches = _collect_contract_mismatches(payload, expected, check_parallelism=True)

    raw_policies = payload.get("policies")
    policy_label, model, effort = "", "", ""
    if (
        not isinstance(raw_policies, Sequence)
        or isinstance(raw_policies, (str, bytes))
        or len(raw_policies) != 1
        or not isinstance(raw_policies[0], Mapping)
    ):
        mismatches.append(f"policies length != 1: {raw_policies!r}")
    else:
        p0 = raw_policies[0]
        policy_label = str(p0.get("label") or "")
        model = str(p0.get("model") or "")
        effort = str(p0.get("effort") or "")
        for k, actual, want in (
            ("policy.label", policy_label, expected.policy_label),
            ("model", model, expected.model),
            ("effort", effort, expected.effort),
        ):
            if actual != want:
                mismatches.append(f"{k}={actual!r} != {want!r}")

    raw_seeds = payload.get("seeds")
    seeds: tuple[int, ...] = ()
    if (
        not isinstance(raw_seeds, Sequence)
        or isinstance(raw_seeds, (str, bytes))
        or len(raw_seeds) != 1
        or type(raw_seeds[0]) is not int
        or raw_seeds[0] != expected.seed
    ):
        mismatches.append(f"seeds={raw_seeds!r} != {[expected.seed]!r}")
    else:
        seeds = (raw_seeds[0],)

    trial_count = payload.get("trial_count")
    if type(trial_count) is not int or trial_count != 1:
        mismatches.append(f"trial_count={trial_count!r} != 1")

    raw_agg = payload.get("aggregate_max_usd")
    aggregate_max_usd = float("nan")
    if (
        isinstance(raw_agg, bool)
        or not isinstance(raw_agg, (int, float))
        or not math.isfinite(float(raw_agg))
    ):
        mismatches.append(f"aggregate_max_usd={raw_agg!r} != {expected.aggregate_max_usd!r}")
    else:
        aggregate_max_usd = float(raw_agg)
        if abs(aggregate_max_usd - expected.aggregate_max_usd) > 1e-9:
            mismatches.append(
                f"aggregate_max_usd={aggregate_max_usd!r} != {expected.aggregate_max_usd!r}"
            )

    raw_sha = payload.get("engine_binary_sha256")
    engine_sha = raw_sha if isinstance(raw_sha, str) and raw_sha.strip() else None
    if require_engine_binary and (engine_sha is None or len(engine_sha) != 64):
        mismatches.append(f"engine_binary_sha256 invalid or missing: {raw_sha!r}")

    if mismatches:
        raise _err(
            "describe_run_verification_failed",
            "craftax-eval --describe-run verification failed: " + "; ".join(mismatches),
        )

    raw_prov = payload.get("provider")
    provider = (
        tuple(str(x) for x in raw_prov)
        if isinstance(raw_prov, Sequence) and not isinstance(raw_prov, (str, bytes))
        else ()
    )
    src = payload.get("source")
    commit = (
        str(src.get("commit"))
        if isinstance(src, Mapping) and isinstance(src.get("commit"), str)
        else None
    )
    return CraftaxDescribeVerification(
        verified=True,
        task_id=CRAFTAX_REACT_TASK_ID,
        launch_mode=LaunchMode.STANDALONE_CRAFTAX_EVAL,
        protocol=str(payload["protocol"]),
        policy_label=policy_label,
        model=model,
        effort=effort,
        world=str(payload["world"]),
        rules=str(payload["rules"]),
        seeds=seeds,
        trial_count=int(trial_count),  # type: ignore[arg-type]
        max_steps=int(payload["max_steps"]),  # type: ignore[arg-type]
        max_calls=int(payload["max_calls"]),  # type: ignore[arg-type]
        max_seconds=int(payload["max_seconds"]),  # type: ignore[arg-type]
        max_usd=float(payload["max_usd"]),  # type: ignore[arg-type]
        aggregate_max_usd=aggregate_max_usd,
        parallelism=int(payload["parallelism"]),  # type: ignore[arg-type]
        provider=provider,
        source_commit=commit,
        engine_binary_sha256=engine_sha,
        raw_plan=dict(payload),
    )


def run_describe_run(
    plan: CraftaxReactCommandPlan,
    *,
    timeout_seconds: float = 30.0,
    require_engine_binary: bool = True,
) -> CraftaxDescribeVerification:
    """Execute `craftax-eval run --describe-run` in a bounded subprocess and verify the plan."""
    timeout = _finite_pos(timeout_seconds, "timeout_seconds")
    proc = subprocess.Popen(
        list(plan.describe_argv),
        cwd=plan.cwd,
        env={**os.environ, **plan.env_overrides},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise _err(
            "describe_run_timeout", f"craftax-eval --describe-run timed out after {timeout:.1f}s"
        ) from exc
    if proc.returncode != 0:
        raise _err(
            "describe_run_failed",
            f"craftax-eval --describe-run exited with {proc.returncode}: {(stderr or stdout or '').strip()}",
        )
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise _err(
            "describe_run_invalid_json", f"craftax-eval --describe-run emitted invalid JSON: {exc}"
        ) from exc
    return verify_describe_run_payload(
        payload, expected=plan.spec, require_engine_binary=require_engine_binary
    )


def _matches_query(text: str, query: str | None) -> bool:
    tokens = [
        tok
        for tok in (query or "").strip().lower().replace("-", " ").replace("_", " ").split()
        if tok
    ]
    if not tokens:
        return True
    low = text.lower()
    norm = low.replace("-", " ").replace("_", " ")
    return all(tok in low or tok in norm for tok in tokens)


def standalone_task_catalog_entries(
    query: str | None = None,
    *,
    craftax_eval_root: Path | str | None = None,
    entrypoint_mode: EntrypointPreference | str = EntrypointPreference.AUTO,
    python_executable: Path | str | None = sys.executable,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, object], ...]:
    """Return Hillclimb catalog descriptors for standalone non-HH Craftax ReAct runs."""
    readiness = inspect_craftax_react_readiness(
        craftax_eval_root,
        entrypoint_mode=entrypoint_mode,
        python_executable=python_executable,
        env=env,
    )
    blob = (
        f"{CRAFTAX_REACT_TASK_ID} craftax eval react luna luna6 low "
        f"standalone single episode gpt-6-luna {LaunchMode.STANDALONE_CRAFTAX_EVAL.value}"
    )
    if not _matches_query(blob, query):
        return ()
    return (
        {
            "name": CRAFTAX_REACT_TASK_ID,
            "task_id": CRAFTAX_REACT_TASK_ID,
            "suite": "craftax-eval-synth",
            "algorithm": "react",
            "runner": "craftax-eval",
            "kind": "standalone",
            "launch_mode": LaunchMode.STANDALONE_CRAFTAX_EVAL.value,
            "distinct_from": list(_DISTINCT_SURFACES),
            "workspace": str(readiness.repo_root),
            "policy": str(readiness.policy_path),
            "config": str(readiness.cohort_config_path),
            "runnable": readiness.runnable,
            "blocked_reason": readiness.blocked_reason,
            "missing_paths": list(readiness.missing_paths),
            "entrypoint_kind": readiness.entrypoint_kind.value,
            "venv_cli_present": readiness.venv_cli_present,
            "python_module_available": readiness.python_module_available,
            "engine_binary_present": readiness.engine_binary_present,
            "defaults": DEFAULT_EPISODE_SPEC.to_dict(),
            "description": (
                "Standalone non-HH Craftax GPT-6 Luna-low textual ReAct 1-episode launcher "
                "(craftax-eval-synth; distinct from Craftax HH OHCO, Craftax Classic GELO, "
                "and cybernetics-rs Harbor Rust-policy tasks)."
            ),
        },
    )


def classify_launch_mode(entry: Mapping[str, object]) -> LaunchMode:
    """Classify a Hillclimb task catalog entry into its explicit launch mode."""
    explicit = entry.get("launch_mode")
    if explicit is not None:
        try:
            return LaunchMode(str(explicit))
        except ValueError as exc:
            raise _err("unsupported_launch_mode", f"Unknown launch_mode {explicit!r}") from exc
    if entry.get("kind") == "harbor":
        return LaunchMode.HARBOR
    algorithm = str(entry.get("algorithm") or "").strip().lower()
    preset = str(entry.get("preset") or entry.get("name") or "").strip().lower()
    if algorithm == "ohco" or preset == "craftax-hh-ohco":
        return LaunchMode.HH_OHCO
    if algorithm == "go-ex" or str(entry.get("runner") or "") in {"craftax", "craftax_harness"}:
        return LaunchMode.GELO
    raise _err(
        "unsupported_launch_mode", f"Cannot classify launch_mode for catalog entry {entry!r}"
    )
