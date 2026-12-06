"""Declarative benchmark preset discovery and execution for `hillclimb bench`."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tomllib

from . import launcher
from .bench_results import add_results_arguments, execute_results
from .logs import ExitCode, PreflightError
from .removed_knobs import add_removed_rounds_flags

__all__ = [
    "BenchmarkPreset", "ResolvedCommand", "RunnerKind",
    "add_arguments", "discover_presets", "execute", "get_preset", "resolve_preset_command", "run_preset",
]

_ALLOWED_KEYS = frozenset({
    "id", "suite", "algorithm", "runner", "description",
    "script", "dashboard", "default_args", "smoke_args", "pass_config", "harbor_workspace", "target_suite",
})


class RunnerKind(StrEnum):
    PYTHON = "python"
    BANKING77 = "banking77"
    CRAFTAX = "craftax"
    CRAFTAX_HARNESS = "craftax_harness"
    DAEMON_CRAFTAX = "daemon_craftax"
    HEALTHBENCH2 = "healthbench2"


@dataclass(frozen=True, slots=True)
class BenchmarkPreset:
    id: str
    suite: str
    algorithm: str
    runner: RunnerKind
    description: str
    path: Path
    script: Path | None = None
    dashboard: Path | None = None
    default_args: tuple[str, ...] = ()
    smoke_args: tuple[str, ...] = ()
    pass_config: bool = False
    harbor_workspace: Path | None = None
    target_suite: str | None = None

    def to_dict(self, repo_root: Path | None = None) -> dict[str, object]:
        return {
            "id": self.id, "suite": self.suite, "algorithm": self.algorithm, "runner": self.runner.value,
            "description": self.description, "preset_path": _rel(self.path, repo_root),
            "script": _rel(self.script, repo_root) if self.script else None,
            "default_args": list(self.default_args), "smoke_args": list(self.smoke_args),
        }


@dataclass(frozen=True, slots=True)
class ResolvedCommand:
    preset_id: str
    argv: tuple[str, ...]
    env_overrides: dict[str, str]
    cwd: Path
    interactive_tui: bool
    dashboard: Path | None = None
    runner: RunnerKind = RunnerKind.PYTHON

    def to_dict(self) -> dict[str, object]:
        return {
            "preset_id": self.preset_id, "runner": self.runner.value, "cwd": str(self.cwd),
            "argv": list(self.argv), "command": shlex.join(self.argv),
            "env_overrides": dict(self.env_overrides), "interactive_tui": self.interactive_tui,
        }


def _rel(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return str(path.resolve().relative_to(root.resolve()))
        except ValueError:
            pass
    return str(path)


def _repo_root(repo_root: Path | None = None) -> Path:
    if repo_root is not None:
        return repo_root.expanduser().resolve()
    if (source := launcher.local_source()) is not None:
        return source
    cwd = Path.cwd().resolve()
    if (cwd / "benchmarks").is_dir():
        return cwd
    raise PreflightError("Unable to locate Hillclimb repository root (set HILLCLIMB_SOURCE)")


def _req_str(table: Mapping[str, object], key: str, path: Path) -> str:
    val = table.get(key)
    if not isinstance(val, str) or not val.strip():
        raise PreflightError(f"{path}: [preset].{key} must be a non-empty string")
    return val.strip()


def _str_tuple(table: Mapping[str, object], key: str, path: Path) -> tuple[str, ...]:
    raw = table.get(key, [])
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise PreflightError(f"{path}: [preset].{key} must be an array of strings")
    return tuple(raw)


def _load_preset(path: Path, repo_root: Path) -> BenchmarkPreset:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PreflightError(f"Invalid preset TOML {path}: {exc}") from exc
    table = raw.get("preset")
    if not isinstance(table, Mapping):
        raise PreflightError(f"{path}: missing [preset] table")
    if unknown := set(table) - _ALLOWED_KEYS:
        raise PreflightError(f"{path}: unknown [preset] keys: {sorted(unknown)}")
    algo = _req_str(table, "algorithm", path)
    if algo not in launcher.ALGORITHM_CHOICES:
        raise PreflightError(f"{path}: unknown algorithm {algo!r}")
    raw_runner = _req_str(table, "runner", path)
    try:
        runner = RunnerKind(raw_runner)
    except ValueError as exc:
        raise PreflightError(f"{path}: invalid runner {raw_runner!r}") from exc
    script: Path | None = None
    if "script" in table:
        script = (repo_root / _req_str(table, "script", path)).resolve()
        if not script.is_file():
            raise PreflightError(f"{path}: preset script not found: {script}")
    elif runner is not RunnerKind.DAEMON_CRAFTAX:
        raise PreflightError(f"{path}: runner {runner.value!r} requires [preset].script")
    dashboard = (repo_root / _req_str(table, "dashboard", path)).resolve() if "dashboard" in table else None
    pass_config = table.get("pass_config", False)
    if not isinstance(pass_config, bool):
        raise PreflightError(f"{path}: [preset].pass_config must be a boolean")
    return BenchmarkPreset(
        id=_req_str(table, "id", path),
        suite=_req_str(table, "suite", path),
        algorithm=launcher.canonical_algorithm(algo),
        runner=runner,
        description=_req_str(table, "description", path),
        path=path.resolve(),
        script=script,
        dashboard=dashboard,
        default_args=_str_tuple(table, "default_args", path),
        smoke_args=_str_tuple(table, "smoke_args", path),
        pass_config=pass_config,
        harbor_workspace=(
            (repo_root / _req_str(table, "harbor_workspace", path)).resolve()
            if "harbor_workspace" in table else None
        ),
        target_suite=_req_str(table, "target_suite", path) if "target_suite" in table else None,
    )


def discover_presets(repo_root: Path | None = None) -> tuple[BenchmarkPreset, ...]:
    """Discover and validate all declarative presets under `benchmarks/*/presets/*.toml`."""
    root = _repo_root(repo_root)
    bench_dir = root / "benchmarks"
    if not bench_dir.is_dir():
        return ()
    seen: dict[str, BenchmarkPreset] = {}
    for preset_path in sorted(bench_dir.glob("*/presets/*.toml")):
        preset = _load_preset(preset_path, root)
        if preset.id in seen:
            raise PreflightError(f"Duplicate benchmark preset id {preset.id!r}: {preset_path}")
        seen[preset.id] = preset
    return tuple(seen[key] for key in sorted(seen))


def get_preset(preset_id: str, repo_root: Path | None = None) -> BenchmarkPreset:
    presets = discover_presets(repo_root)
    for preset in presets:
        if preset.id == preset_id:
            return preset
    raise PreflightError(f"Unknown benchmark preset {preset_id!r}; available: {', '.join(p.id for p in presets)}")


def _first_exec(candidates: Sequence[Path]) -> Path | None:
    return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


def _python_bin(env: Mapping[str, str], *, prefer_local: bool) -> str:
    if configured := env.get("HILLCLIMB_PYTHON"):
        return configured
    if prefer_local and (local := Path.home() / ".local/bin/python3").is_file() and os.access(local, os.X_OK):
        return str(local)
    return sys.executable or "python3"


def _resolve_daemon(
    runner: RunnerKind, repo: Path, env: Mapping[str, str], override: str | None, extra: Sequence[str]
) -> str:
    if override and override != "hillclimb-daemon":
        return override
    if configured := env.get("HILLCLIMB_DAEMON"):
        return configured
    qual = repo / ".hillclimb/qualify-operator"
    if runner is RunnerKind.DAEMON_CRAFTAX:
        native = repo / ".hillclimb/bin/hillclimb-daemon-native-craftax"
        if native.is_file() and os.access(native, os.X_OK):
            return str(native)
        return shutil.which("hillclimb-daemon") or str(repo / ".hillclimb/bin/hillclimb-daemon")
    if runner is RunnerKind.HEALTHBENCH2:
        found = _first_exec((repo / ".hillclimb/bin/healthbench2-daemon", repo / ".hillclimb/bin/hillclimb-daemon"))
        return str(found or (repo / ".hillclimb/bin/hillclimb-daemon"))
    if runner is RunnerKind.BANKING77:
        found = _first_exec((qual / "hillclimb-daemon-seed-order", qual / "hillclimb-daemon", repo / ".hillclimb/bin/hillclimb-daemon"))
        return str(found or shutil.which("hillclimb-daemon") or (repo / ".hillclimb/bin/hillclimb-daemon"))
    chosen: Path | None = None
    if runner is RunnerKind.CRAFTAX_HARNESS:
        chosen = _first_exec((qual / "hillclimb-daemon-panel-batches", qual / "hillclimb-daemon-seed-order", qual / "hillclimb-daemon-consolidation"))
        if any(f in extra for f in ("--async-lookahead", "--scheduler-shadow")):
            chosen = _first_exec((qual / "hillclimb-daemon-async-lookahead",)) or chosen
        if any(f in extra for f in ("--async-panel-refill", "--adaptive-discovery")):
            chosen = _first_exec((qual / "hillclimb-daemon-panel-refill",)) or chosen
    found = chosen or _first_exec((qual / "hillclimb-daemon", repo / ".hillclimb/bin/hillclimb-daemon"))
    return str(found or shutil.which("hillclimb-daemon") or (repo / ".hillclimb/bin/hillclimb-daemon"))


def _append_overrides(
    argv: list[str],
    *,
    cap_usd: float | None,
    seed: int | None,
    seed_flag: str = "--seed",
) -> None:
    if cap_usd is not None:
        argv.extend(("--cap-usd", f"{cap_usd:g}"))
    if seed is not None:
        argv.extend((seed_flag, str(seed)))


def resolve_preset_command(
    preset: BenchmarkPreset,
    repo_root: Path | None = None,
    *,
    smoke: bool = False,
    headless: bool = False,
    cap_usd: float | None = None,
    seed: int | None = None,
    daemon: str | None = None,
    extra_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    is_tty: bool | None = None,
) -> ResolvedCommand:
    """Resolve the exact subprocess argv and environment overrides for a benchmark preset."""
    repo = _repo_root(repo_root)
    active_env = os.environ if env is None else env
    raw_extra = list(extra_args[1:] if extra_args and extra_args[0] == "--" else extra_args)
    if preset.suite == "autoresearch" and smoke:
        raise PreflightError("Autoresearch presets support live execution only. Use --dry-run to inspect the launch command.")
    plain = "--plain" in raw_extra
    if plain:
        raw_extra = [item for item in raw_extra if item != "--plain"]
    help_req = bool(raw_extra) and raw_extra[0] in {"-h", "--help"}
    tty = (sys.stdin.isatty() and sys.stdout.isatty() and active_env.get("TERM", "dumb") != "dumb") if is_tty is None else is_tty
    use_tui = preset.dashboard is not None and not (headless or plain) and not help_req and tty
    env_overrides: dict[str, str] = {}

    if preset.runner is RunnerKind.PYTHON:
        assert preset.script is not None
        argv = [_python_bin(active_env, prefer_local=False), "-B", str(preset.script), *preset.default_args]
        if smoke:
            argv.extend(a for a in preset.smoke_args if a not in argv)
        is_mapo_batch = preset.algorithm == "mapo" and preset.script.name == "batch_tqdm.py"
        if is_mapo_batch and daemon and daemon != "hillclimb-daemon" and "--daemon" not in raw_extra:
            argv.extend(("--daemon", daemon))
        _append_overrides(
            argv,
            cap_usd=cap_usd,
            seed=seed,
            seed_flag="--seed-base" if is_mapo_batch else "--seed",
        )
        return ResolvedCommand(preset.id, tuple(argv + raw_extra), env_overrides, repo, False, None, preset.runner)

    if preset.runner is RunnerKind.DAEMON_CRAFTAX:
        defaults = list(preset.default_args)
        if smoke:  # the $0 smoke takes no spend cap, so drop the live cap (which sets the step count)
            defaults = [a for a in defaults if a != "--live"]
            if "--cap-usd" in defaults:
                index = defaults.index("--cap-usd")
                del defaults[index : index + 2]
        if smoke:
            for a in reversed(preset.smoke_args):
                if a not in defaults and a not in raw_extra:
                    defaults.insert(0, a)
        argv = [_resolve_daemon(preset.runner, repo, active_env, daemon, raw_extra), "craftax", *defaults]
        _append_overrides(argv, cap_usd=cap_usd, seed=seed)
        return ResolvedCommand(preset.id, tuple(argv + raw_extra), env_overrides, repo, False, None, preset.runner)

    assert preset.script is not None
    if preset.runner is RunnerKind.HEALTHBENCH2:
        argv = [_python_bin(active_env, prefer_local=False), "-B", "-u", str(preset.script), *preset.default_args]
        if smoke:
            argv.extend(a for a in preset.smoke_args if a not in argv)
        argv.extend(("--daemon", _resolve_daemon(preset.runner, repo, active_env, daemon, raw_extra)))
        if dataset := active_env.get("HILLCLIMB_HEALTHBENCH_DATASET"):
            argv.extend(("--dataset", dataset))
        _append_overrides(argv, cap_usd=cap_usd, seed=seed)
        return ResolvedCommand(preset.id, tuple(argv + raw_extra), env_overrides, repo, False, None, preset.runner)

    py = _python_bin(active_env, prefer_local=True)
    if help_req:
        return ResolvedCommand(preset.id, (py, "-u", str(preset.script), "--help"), env_overrides, repo, False, None, preset.runner)
    daemon_bin = _resolve_daemon(preset.runner, repo, active_env, daemon, raw_extra)
    if preset.runner is RunnerKind.BANKING77:
        env_file = (
            active_env.get("HILLCLIMB_PROVIDER_ENV_FILE")
            or active_env.get("HILLCLIMB_OPENAI_ENV_FILE")
            or str(repo / ".env")
        )
        inner = [py, "-u", str(preset.script), "--daemon", daemon_bin, "--env-file", env_file]
        if preset.pass_config and not smoke and not ({"--config", "--proposer", "--classifier", "--replay"} & set(raw_extra)):
            inner.extend(("--config", str(preset.path)))
    else:
        harness = preset.runner is RunnerKind.CRAFTAX_HARNESS
        donor = active_env.get("HILLCLIMB_CRAFTAX_DONOR") or str(repo.parent / "craftax-eval-synth")
        env_file = (
            active_env.get("HILLCLIMB_PROVIDER_ENV_FILE")
            or active_env.get("HILLCLIMB_OPENAI_ENV_FILE")
            or str(repo / ".env")
        )
        inner = [py, "-u", str(preset.script), "--daemon", daemon_bin, "--donor", donor, "--env-file", env_file]
        report = harness and bool(raw_extra) and raw_extra[0] == "--report"
        if harness:
            temper_src = next(
                (str(base / "mloky/temper_runtime/python/src") for base in (repo.parent, *repo.parents[1:2]) if (base / "mloky/temper_runtime/python/src").is_dir()),
                str(repo.parent / "mloky/temper_runtime/python/src"),
            )
            prior = active_env.get("PYTHONPATH", "")
            env_overrides["PYTHONPATH"] = f"{temper_src}:{prior}" if prior else temper_src
            if not report:
                rt = active_env.get("HILLCLIMB_TEMPER") or shutil.which("mlok-temper-runtime") or str(repo / ".hillclimb/qualify-operator/mlok-temper-runtime")
                inner.extend(("--temper-runtime", rt))
        if report:
            use_tui = False
    if smoke:
        inner.extend(a for a in preset.smoke_args if a not in raw_extra)
    _append_overrides(inner, cap_usd=cap_usd, seed=seed)
    inner.extend(raw_extra)
    if use_tui and preset.dashboard is not None:
        return ResolvedCommand(preset.id, ("bun", str(preset.dashboard / "dashboard.ts"), *inner, "--json-events"), env_overrides, repo, True, preset.dashboard, preset.runner)
    return ResolvedCommand(preset.id, tuple(inner), env_overrides, repo, False, None, preset.runner)


def run_preset(resolved: ResolvedCommand, *, json_mode: bool = False) -> int:
    """Execute a resolved benchmark preset command."""
    if resolved.runner is RunnerKind.DAEMON_CRAFTAX:
        probe = subprocess.run([resolved.argv[0], "craftax", "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if probe.returncode != 0:
            raise PreflightError(f"{resolved.preset_id} requires native hillclimb-daemon with `craftax` (checked {resolved.argv[0]!r}; set HILLCLIMB_DAEMON)")
    if resolved.interactive_tui and resolved.dashboard is not None:
        if shutil.which("bun") is None:
            raise PreflightError(f"{resolved.preset_id} OpenTUI requires Bun 1.3.14+; pass --headless for plain output.")
        if not (resolved.dashboard / "node_modules/@opentui/core").exists():
            shared = resolved.cwd / "benchmarks/gepa_parity/tui/node_modules"
            if resolved.dashboard != shared.parent and (shared / "@opentui/core").is_dir():
                (resolved.dashboard / "node_modules").symlink_to(shared)
            else:
                subprocess.run(["bun", "install", "--frozen-lockfile", "--ignore-scripts"], cwd=resolved.dashboard, check=True)
    completed = subprocess.run(list(resolved.argv), cwd=resolved.cwd, env={**os.environ, **resolved.env_overrides},
                               stdout=sys.stderr if json_mode else None,
                               stdin=subprocess.DEVNULL if json_mode else None, check=False)
    return int(completed.returncode)


def add_arguments(parser: argparse.ArgumentParser, output: argparse.ArgumentParser) -> None:
    """Register `hillclimb bench {list,run,results}` subcommands."""
    sub = parser.add_subparsers(dest="bench_action", required=True)
    sub.add_parser("list", parents=[output], help="List declarative benchmark presets")
    run_p = sub.add_parser("run", parents=[output], help="Run (or --dry-run) a benchmark preset")
    run_p.add_argument("preset_id", help="Benchmark preset ID (see `hillclimb bench list`)")
    run_p.add_argument("--dry-run", action="store_true", help="Print resolved command without executing")
    run_p.add_argument("--smoke", action="store_true", help="Pass the preset's $0 smoke/replay flags")
    run_p.add_argument("--headless", action="store_true", help="Disable interactive OpenTUI dashboard")
    add_removed_rounds_flags(run_p, "--rounds", "--trials", "--iterations")
    run_p.add_argument("--cap-usd", type=float, default=None, help="Override spend cap in USD")
    run_p.add_argument("--seed", type=int, default=None, help="Override random seed")
    run_p.add_argument("extra_args", nargs="*", help="Extra arguments forwarded to the runner (after `--`)")
    add_results_arguments(sub.add_parser("results", parents=[output], help="Inspect, check quotas, or prune stored runs"))


def execute(arguments: argparse.Namespace, *, json_mode: bool) -> int:
    """Execute `hillclimb bench {list,run,results}`."""
    action = arguments.bench_action
    repo = _repo_root()
    if action == "list":
        presets = discover_presets(repo)
        if json_mode:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", "presets": [item.to_dict(repo) for item in presets]}, sort_keys=True))
        else:
            print(f"{'PRESET':<26} {'SUITE':<20} {'ALGO':<8} {'RUNNER':<16} DESCRIPTION")
            for item in presets:
                print(f"{item.id:<26} {item.suite:<20} {item.algorithm:<8} {item.runner.value:<16} {item.description}")
        return int(ExitCode.COMPLETED)
    if action == "run":
        resolved = resolve_preset_command(
            get_preset(arguments.preset_id, repo),
            repo,
            smoke=arguments.smoke,
            headless=(arguments.headless or json_mode or getattr(arguments, "non_interactive", False)
                      or not sys.stdin.isatty() or not sys.stdout.isatty()),
            cap_usd=arguments.cap_usd,
            seed=arguments.seed,
            daemon=getattr(arguments, "daemon", None),
            extra_args=arguments.extra_args,
        )
        if arguments.dry_run:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **resolved.to_dict()}, sort_keys=True) if json_mode else f"Command: {shlex.join(resolved.argv)}")
            return int(ExitCode.COMPLETED)
        code = run_preset(resolved, json_mode=json_mode)
        if json_mode:
            receipt = {"schema_version": "hillclimb.cli.bench.v1", "preset": resolved.preset_id,
                       "runner_exit_code": code}
            if code:
                code = code if code in (2, 3, 4, 5, 6, 75) else 5
                receipt["error"] = {"code": "benchmark_failed", "next_action": "Inspect the benchmark runner's stderr."}
            print(json.dumps({**receipt, "exit_code": code}))
        return code
    if action == "results":
        return execute_results(arguments, repo, json_mode=json_mode)
    raise PreflightError(f"Unsupported bench action {action!r}")
