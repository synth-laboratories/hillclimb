"""Local CLI updates and campaign selection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit

from .client import HillclimbError


class OptimizerType(StrEnum):
    """High-level optimizer paradigm: structured specialty vs open-ended autoresearch."""

    SPECIALTY = "specialty"
    AUTORESEARCH = "autoresearch"


_ALGORITHM_VERSIONS = json.loads(Path(__file__).with_name("algorithm_versions.json").read_text(encoding="utf-8"))
_ALGORITHM_ENTRIES = (
    {"id": "gepa", "name": "GEPA", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "Synth", "aliases": ()},
    {"id": "gepa-ai", "name": "GEPA (gepa-ai)", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "gepa-ai", "aliases": ("gepa_ai",)},
    {"id": "mipro", "name": "MIPROv2", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "Synth", "aliases": ("miprov2",)},
    {"id": "go-ex", "name": "GELO", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "Synth", "aliases": ("gelo",)},
    {"id": "mapo", "name": "MAPO", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "Synth", "aliases": ()},
    {"id": "ohco", "name": "OHCO", "optimizer_type": OptimizerType.SPECIALTY.value, "developer": "Synth", "aliases": ()},
    {"id": "autoresearch", "name": "AR-SINGLE", "optimizer_type": OptimizerType.AUTORESEARCH.value, "developer": "Synth", "aliases": ("ar-single",)},
    {"id": "autoresearch-swarms", "name": "AR-SWARM", "optimizer_type": OptimizerType.AUTORESEARCH.value, "developer": "Synth", "aliases": ("ar-swarm",)},
)
class AlgorithmNotShipped(HillclimbError):
    def __init__(self, algorithm: str):
        self.code = "algorithm_not_shipped"
        self.algorithm = algorithm
        self.planned_release = "0.3.0" if algorithm in ("autoresearch", "autoresearch-swarms") else None
        detail = f"{algorithm} is unavailable in Hillclimb 0.2.1"
        if self.planned_release:
            detail += f" (planned for {self.planned_release})"
        super().__init__(detail)


def _gepa_release() -> bool:
    manifest = Path(__file__).parent / "native" / "manifest.json"
    try:
        release = json.loads(manifest.read_bytes())
    except FileNotFoundError:
        return False
    return release.get("channel") == "release" and str(release.get("version", "")).startswith("0.2.")


GEPA_RELEASE = _gepa_release()


def require_shipped_algorithm(name: str) -> None:
    if GEPA_RELEASE and name not in ("gepa", "eval"):
        lowered = name.strip().lower()
        for entry in _ALGORITHM_ENTRIES:
            if lowered in (entry["id"], *entry["aliases"]):
                if entry["id"] == "gepa":
                    return
                raise AlgorithmNotShipped(entry["id"])
        raise AlgorithmNotShipped(lowered)


ALGORITHMS = tuple({**entry, "version": _ALGORITHM_VERSIONS[entry["id"]]} for entry in _ALGORITHM_ENTRIES
                   if not GEPA_RELEASE or entry["id"] == "gepa")
ALGORITHM_CHOICES = tuple(value for entry in ALGORITHMS for value in (entry["id"], *entry["aliases"]))


def algorithm_version(name: str) -> str | None:
    lowered = name.strip().lower()
    if lowered in _ALGORITHM_VERSIONS:
        return _ALGORITHM_VERSIONS[lowered]
    return next((entry["version"] for entry in ALGORITHMS if lowered in entry["aliases"]), None)


def _is_checkout(source: Path) -> bool:
    return all((source / path).is_file() for path in (
        "hillclimb", "hillclimb-cli/pyproject.toml", "hillclimb-cli/uv.lock",
    ))


def local_source() -> Path | None:
    """Find the source bound to a checkout launcher or a UV local install."""
    if configured := os.environ.get("HILLCLIMB_SOURCE"):
        return Path(configured).expanduser().resolve()
    source = Path(__file__).resolve().parents[3]
    if _is_checkout(source):
        return source
    try:
        direct_url = distribution("synth-hillclimb").read_text("direct_url.json")
        if direct_url is not None:
            url = urlsplit(json.loads(direct_url)["url"])
            if url.scheme == "file" and url.netloc in {"", "localhost"}:
                candidate = Path(unquote(url.path)).resolve().parent
                if _is_checkout(candidate):
                    return candidate
    except (OSError, PackageNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def default_daemon() -> str:
    if configured := os.environ.get("HILLCLIMB_DAEMON"):
        return configured
    bundled = Path(__file__).resolve().parent / "native" / "hillclimb-daemon"
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    source = local_source()
    if source is not None:
        daemon = source / ".hillclimb/bin/hillclimb-daemon"
        if daemon.is_file() and os.access(daemon, os.X_OK):
            return str(daemon)
    return "hillclimb-daemon"


def _algorithm_entry(name: str) -> dict:
    lowered = name.strip().lower()
    for entry in _ALGORITHM_ENTRIES:
        if lowered in (entry["id"], *entry["aliases"]):
            return entry
    raise HillclimbError(f"Unknown optimizer algorithm {name!r}")


def recorded_algorithm_id(name: str) -> str:
    """Resolve a stored run's algorithm, including profiles from older releases."""
    return str(_algorithm_entry(name)["id"])


def canonical_algorithm(name: str) -> str:
    require_shipped_algorithm(name)
    return recorded_algorithm_id(name)


def optimizer_type_for(name: str) -> OptimizerType:
    return OptimizerType(_algorithm_entry(name)["optimizer_type"])


def read_config(path: Path) -> dict:
    if path.suffix == ".toml":
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    else:
        config = json.loads(path.read_bytes())
    if not isinstance(config, dict):
        raise HillclimbError(f"Expected a campaign object in {path}")
    return config


@dataclass(frozen=True)
class Container:
    id: str
    kind: str
    algorithm: str
    tasks: int | None
    config: Path | None
    entrypoint: Path | None = None
    preset: object | None = None


def containers(project: Path, directory: Path | None = None) -> list[Container]:
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")).expanduser()
    if directory is not None:
        directory = directory.expanduser()
        if not directory.is_dir():
            raise HillclimbError(f"Container configuration directory does not exist: {directory}")
        paths = sorted(directory.glob("*"))
    else:
        paths = [project / "campaign.toml", project / "campaign.json"]
        for root in (project / ".hillclimb/containers", home / "containers"):
            paths.extend(sorted(root.glob("*")))
    result: dict[str, Container] = {}
    for path in paths:
        if path.suffix not in {".toml", ".json"} or not path.is_file() or path.stem in result:
            continue
        try:
            config = read_config(path)
        except (UnicodeError, ValueError):
            raise HillclimbError(f"Invalid campaign configuration: {path}") from None
        runtime = config.get("runtime")
        if not isinstance(runtime, dict):
            continue
        for kind in ("container", "harbor", "craftax"):
            if kind not in runtime:
                continue
            profile = runtime[kind]
            target = profile.get("target") if isinstance(profile, dict) else None
            row_field = "assignments" if kind == "craftax" else "tasks"
            tasks = target.get(row_field) if isinstance(target, dict) else None
            algorithm = config.get("algorithm_id")
            if isinstance(algorithm, str) and algorithm in ALGORITHM_CHOICES:
                algorithm = canonical_algorithm(algorithm)
            if (
                len(runtime) != 1 or not isinstance(tasks, dict) or not tasks
                or algorithm not in tuple(entry["id"] for entry in ALGORITHMS)
            ):
                raise HillclimbError(f"Invalid optimizer container campaign: {path}")
            result[path.stem] = Container(path.stem, kind, algorithm, len(tasks), path.resolve())
    source = local_source() if directory is None else None
    if source is not None:
        from . import bench

        for preset in bench.discover_presets(source):
            if preset.id not in result:
                result[preset.id] = Container(
                    preset.id,
                    "benchmark",
                    preset.algorithm,
                    None,
                    None,
                    preset.path,
                    preset=preset,
                )
        foreign_ohco = source / "craftax-hh-ohco"
        if "craftax-hh-ohco" not in result and foreign_ohco.is_file() and os.access(foreign_ohco, os.X_OK):
            result["craftax-hh-ohco"] = Container(
                "craftax-hh-ohco", "benchmark", "ohco", None, None, foreign_ohco.resolve()
            )
    return list(result.values())


def pick_campaign(
    targets: list[Container], algorithm: str | None,
) -> tuple[Container | None, str, dict | None] | None:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise HillclimbError("Use hillclimb start with a campaign file or --container outside a terminal")
    if sys.version_info < (3, 12):
        raise HillclimbError("The campaign picker requires Python 3.12 or newer")
    from prompt_toolkit.shortcuts import radiolist_dialog, yes_no_dialog

    if algorithm is None:
        algorithm = radiolist_dialog(
            title="Hillclimb", text="Algorithm",
            values=[(entry["id"], f"{entry['name']} · {entry['optimizer_type']}") for entry in ALGORITHMS],
            ok_text="Next",
        ).run()
    if algorithm is None:
        return None
    compatible = {target.id: target for target in targets if target.algorithm == algorithm}
    choices = [("", "Synthetic · local")]
    choices.extend(
        (target.id, f"{target.id} · {target.kind}" +
         (f" · {target.tasks} tasks" if target.tasks is not None else ""))
        for target in compatible.values()
    )
    selected = radiolist_dialog(
        title="Hillclimb", text="Target", values=choices, ok_text="Select",
    ).run()
    if selected is None:
        return None
    target = compatible.get(selected)
    config = read_config(target.config) if target and target.config else None
    label = "Synthetic · $0 cap"
    if config is not None:
        cap = config.get("cap_micros")
        if type(cap) is not int or cap < 0:
            raise HillclimbError("Campaign cap must be a nonnegative integer")
        label = f"{target.id} · ${cap / 1_000_000:.6f} cap"
    elif target is not None:
        profile = {"craftax-rs-gepa": "$0 smoke", "healthbench2": "$0 replay"}
        label = f"{target.id} · {profile.get(target.id, 'Live benchmark')}"
    if not yes_no_dialog(
        title="Start campaign", text=f"{algorithm} · {label}", yes_text="Start", no_text="Cancel",
    ).run():
        return None
    return target, algorithm, config


def craftax_daemon(selected: str, source: Path | None) -> str:
    if source is None or os.environ.get("HILLCLIMB_DAEMON"):
        return selected
    generic = source / ".hillclimb/bin/hillclimb-daemon"
    native = generic.with_name("hillclimb-daemon-native-craftax")
    if selected in {"hillclimb-daemon", str(generic)} and native.is_file() and os.access(native, os.X_OK):
        return str(native)
    return selected


def craftax_manifest(target: Container, arguments) -> dict:
    if target.preset is not None:
        from . import bench

        source = local_source()
        arguments.daemon = craftax_daemon(arguments.daemon, source)
        resolved = bench.resolve_preset_command(
            target.preset,
            source,
            smoke=True,
            seed=arguments.seed,
            daemon=arguments.daemon,
            extra_args=("--manifest",),
        )
        command = list(resolved.argv)
        environment = {**os.environ, **resolved.env_overrides}
    else:
        assert target.entrypoint is not None
        command = [str(target.entrypoint), "--smoke", "--manifest"]
        if arguments.seed is not None:
            command.extend(("--seed", str(arguments.seed)))
        environment = os.environ.copy()
        arguments.daemon = craftax_daemon(arguments.daemon, target.entrypoint.parent)
        if arguments.daemon != "hillclimb-daemon":
            environment["HILLCLIMB_DAEMON"] = arguments.daemon
    manifest = json.loads(subprocess.check_output(command, env=environment))
    if manifest.get("algorithm_id") != "gepa" or "craftax" not in manifest.get("runtime", {}):
        raise HillclimbError("Craftax launcher returned an incompatible manifest")
    return manifest


def start_benchmark(target: Container, arguments) -> None:
    if arguments.detach or arguments.run_id or arguments.seed is not None or arguments.tick_millis is not None:
        raise HillclimbError("This benchmark accepts --headless and --directory")
    if target.preset is not None:
        from . import bench

        extra = ["--output", str(arguments.directory.resolve())] if arguments.directory is not None else []
        resolved = bench.resolve_preset_command(
            target.preset,
            local_source(),
            headless=arguments.headless,
            daemon=arguments.daemon,
            extra_args=extra,
        )
        environment = {**os.environ, **resolved.env_overrides}
        subprocess.run(list(resolved.argv), env=environment, check=True)
        return
    command = [str(target.entrypoint)]
    if arguments.headless:
        command.append("--plain")
    if arguments.directory is not None:
        command.extend(("--output", str(arguments.directory.resolve())))
    environment = os.environ.copy()
    if arguments.daemon != "hillclimb-daemon":
        environment["HILLCLIMB_DAEMON"] = arguments.daemon
    subprocess.run(command, env=environment, check=True)


def update(source: Path | None) -> dict:
    source = source.expanduser().resolve() if source is not None else local_source()
    if source is None or not _is_checkout(source):
        raise HillclimbError("Specify a local Hillclimb checkout with --source")
    cli = source / "hillclimb-cli"
    launcher = source / "hillclimb"
    install = source / ".hillclimb/bin/hillclimb"
    if install.exists() or install.is_symlink():
        if not install.is_symlink() or install.resolve() != launcher:
            raise HillclimbError(f"An unrelated launcher already exists at {install}")
    subprocess.run(["uv", "sync", "--locked", "--project", str(cli)], check=True, stdout=sys.stderr)
    install.parent.mkdir(parents=True, exist_ok=True)
    try:
        install.symlink_to(launcher)
    except FileExistsError:
        if not install.is_symlink() or install.resolve() != launcher:
            raise HillclimbError(f"An unrelated launcher already exists at {install}") from None
    return {"source": str(source), "launcher": str(install), "path_entry": str(install.parent)}
