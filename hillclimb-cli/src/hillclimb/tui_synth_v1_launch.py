"""TUI `/launch` command parser for local and Cloud synth-v1 runs."""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from .harbor_context import validate_harbor_context
from .launcher import ALGORITHM_CHOICES, OptimizerType, canonical_algorithm, optimizer_type_for
from .local_run_request import build_local_run_request

__all__ = [
    "_TUI_RUN_LIMITS",
    "bind_cloud_role_assignments",
    "build_cloud_launch_payload",
    "build_local_v2_payload",
    "parse_launch_command",
]

_TUI_RUN_LIMITS: dict[str, int] = {"wall_time_seconds_max": 2400, "plateau_seconds_max": 900}


def build_local_v2_payload(
    profile: str, message: str, *, workers: Optional[int], cap_usd: float,
    model: Optional[str], workspace: Optional[str], suite: Optional[str],
    reasoning_effort: Optional[str], sandbox_backend: Optional[str],
    wall_time_seconds: Optional[int], preset: Optional[str], experimental: bool = False,
) -> dict[str, Any]:
    """Build the local `synth.run.request.v2` payload from a workspace or preset.

    `experimental` carries the operator's opt-in for an experimental algorithm.
    """
    cap_amount = f"{cap_usd:.2f}"
    if not math.isfinite(cap_usd) or float(cap_amount) <= 0:
        raise ValueError("cap_usd must represent a positive USD amount")
    if wall_time_seconds is not None and (type(wall_time_seconds) is not int or wall_time_seconds < 1):
        raise ValueError("wall_time_seconds must be a positive integer")
    if preset:
        return build_local_run_request({
            "profile": profile, "message": message, "workers": workers, "cap_usd": cap_usd,
            "model": model, "workspace": workspace, "suite": suite,
            "reasoning_effort": reasoning_effort, "sandbox_backend": sandbox_backend,
            "wall_time_seconds": wall_time_seconds, "preset": preset,
            "experimental": experimental,
        })
    if not workspace:
        raise ValueError("Local preflight requires a v2 launch with --workspace or --preset")
    sandbox_backend = sandbox_backend or "docker"
    norm_prof = profile.strip().lower()
    algorithm_name = norm_prof.removeprefix("specialty-")
    is_specialty = (
        algorithm_name in ALGORITHM_CHOICES
        and optimizer_type_for(algorithm_name) is OptimizerType.SPECIALTY
    )
    is_single = norm_prof in {"ar-single", "autoresearch"}
    if is_specialty:
        algorithm = canonical_algorithm(algorithm_name)
    else:
        algorithm = "ar-single" if is_single else "ar-swarm"
    eff_workers = 1 if is_single else max(1, int(workers or (1 if is_specialty else 5)))
    exec_override: dict[str, Any] = {
        "algorithm": algorithm,
        "workers": eff_workers,
        "agent_timeout_seconds": min(900, wall_time_seconds or 2400),
    }
    if not is_single and not is_specialty:
        exec_override["topology"] = "agy-inspired"
    if model:
        exec_override["model_pool"] = [model]
    if reasoning_effort and reasoning_effort.strip():
        exec_override["reasoning_effort"] = reasoning_effort.strip().lower()
    resolved_suite = (suite or "").strip() or (
        "cybernetics-rs-classic" if "craftax" in workspace.lower() else Path(workspace).name
    )
    payload: dict[str, Any] = {
        "schema_version": "synth.run.request.v2",
        "execution_mode": "live",
        "objectives": {"primary": "reward"},
        "limits": {
            "cost_usd_max": cap_amount,
            **_TUI_RUN_LIMITS,
            **({"wall_time_seconds_max": wall_time_seconds} if wall_time_seconds else {}),
        },
        "affordances": {
            "target": {
                "kind": "harbor",
                "suite": resolved_suite,
                "workspace": str(workspace),
                "provider": sandbox_backend,
            },
            "compute": {"sandbox_backends": [sandbox_backend]},
        },
        "execution_override": exec_override,
    }
    if message.strip():
        payload["preferences"] = {"guidance": [{"id": "g1", "text": message.strip()}]}
    if experimental:
        payload["experimental"] = True
    return payload


def bind_cloud_role_assignments(
    payload: dict[str, Any],
    assignments: Optional[Mapping[str, Any]],
    menu_revision: Optional[str],
    inference_profile: Optional[str],
) -> None:
    """Attach explicit role assignments pinned to a launch-menu revision."""
    if assignments is None and menu_revision is None:
        return
    if not isinstance(assignments, Mapping) or not assignments or not menu_revision:
        raise ValueError("role_assignments and launch_menu_revision are required together")
    if inference_profile:
        raise ValueError("Choose either role_assignments or inference_profile")
    payload["role_assignments"] = dict(assignments)
    payload["launch_menu_revision"] = menu_revision


def build_cloud_launch_payload(
    profile: str, message: str, *, workers: Optional[int], cap_usd: float,
    model: Optional[str], wall_time_seconds: Optional[int],
    input_files: Optional[list[dict[str, str]]], research_task: Optional[str],
    objective_metric: Optional[Mapping[str, str]] = None,
    harbor_context: Optional[Mapping[str, Any]] = None,
    all_files: bool = False,
    input_images: Optional[list[str]] = None,
    baseline_file_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build and validate the Cloud `/v1/runs` launch payload."""
    cap_amount = f"{cap_usd:.2f}"
    if not math.isfinite(cap_usd) or float(cap_amount) <= 0:
        raise ValueError("cap_usd must represent a positive USD amount")
    limits: dict[str, Any] = {"maximum_charge": {"currency": "USD", "amount": cap_amount}}
    if workers is not None and workers >= 1:
        limits["parallel_workers"] = workers
    if wall_time_seconds is not None:
        if type(wall_time_seconds) is not int or wall_time_seconds < 1:
            raise ValueError("wall_time_seconds must be a positive integer")
        limits["wall_time_seconds"] = wall_time_seconds
    payload: dict[str, Any] = {"profile": profile, "message": message.strip() or f"Run {profile}", "limits": limits}
    if model:
        payload["model"] = model
    inputs: dict[str, Any] = {}
    if type(all_files) is not bool:
        raise ValueError("all_files must be a boolean")
    if all_files and input_files:
        raise ValueError("Choose all_files or explicit file references")
    if all_files:
        inputs["all_files"] = True
    elif input_files is not None:
        if not isinstance(input_files, list) or len(input_files) > 10000:
            raise ValueError("Cloud inputs must be a list of at most 10000 file references")
        files = []
        required = {"file_id", "revision_id", "digest_sha256"}
        for ref in input_files:
            if (
                not isinstance(ref, Mapping) or set(ref) != required
                or any(not isinstance(value, str) or not value.strip() for value in ref.values())
                or not re.fullmatch(r"[0-9a-f]{64}", ref["digest_sha256"])
            ):
                raise ValueError("Cloud file references require file_id, revision_id, and a lowercase SHA-256 digest")
            files.append(dict(ref))
        inputs["files"] = files
    if input_images is not None:
        if not isinstance(input_images, list) or len(input_images) > 32:
            raise ValueError("Cloud inputs support at most 32 image IDs")
        if any(not isinstance(image, str) or not re.fullmatch(r"img_[a-z0-9]{20,48}", image) for image in input_images):
            raise ValueError("Cloud image attachments require image IDs from the image inventory")
        if len(set(input_images)) != len(input_images):
            raise ValueError("Cloud image attachments must be distinct")
        inputs["images"] = input_images
    if baseline_file_id is not None:
        if not isinstance(baseline_file_id, str) or not baseline_file_id.strip():
            raise ValueError("baseline_file_id must name an uploaded file")
        if not all_files and not any(ref["file_id"] == baseline_file_id for ref in input_files or []):
            raise ValueError("baseline_file_id must be included in the run's file attachments")
        inputs["baseline_file_id"] = baseline_file_id
    if harbor_context is not None:
        inputs["harbor_context"] = validate_harbor_context(harbor_context)
    if inputs:
        payload["inputs"] = inputs
    if research_task is not None:
        if not isinstance(research_task, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", research_task):
            raise ValueError("research_task must be a published Cloud task identifier")
        payload["research_task"] = research_task
    if objective_metric is not None:
        if not isinstance(objective_metric, Mapping) or set(objective_metric) != {"name", "direction", "target"}:
            raise ValueError("Cloud objective metric requires name, direction, and target")
        name = objective_metric["name"]
        direction = objective_metric["direction"]
        target = objective_metric["target"]
        if not isinstance(name, str) or not name.strip() or "\x00" in name or len(name.encode("utf-8")) > 128:
            raise ValueError("Cloud objective metric name must contain 1 to 128 UTF-8 bytes")
        if direction not in ("minimize", "maximize"):
            raise ValueError("Cloud objective metric direction must be minimize or maximize")
        if not isinstance(target, str) or not re.fullmatch(r"-?[0-9]{1,18}(?:\.[0-9]{1,18})?", target):
            raise ValueError("Cloud objective metric target must be a plain decimal string")
        payload["guidance"] = [{
            "id": "primary-rollout-score", "kind": "outcome", "priority": "must",
            "text": f"Reach the target for {name} using recorded rollout scores.",
            "metric": {"name": name, "direction": direction, "target": target, "source": "rollout_score"},
        }]
    return payload




def parse_launch_command(line: str) -> dict[str, Any]:
    """Parse a TUI launch command with optional budget, wall time, and routing flags."""
    tokens = shlex.split(line.strip())
    if not tokens or tokens[0].lower() != "/launch":
        raise ValueError("expected /launch <profile|--preset NAME> [options] [message]")
    if len(tokens) < 2:
        raise ValueError(
            "usage: /launch <profile|--preset NAME> [--workspace PATH] "
            "[--workers N] [--cap USD] [--wall-time-seconds N] [--cloud|--local] [--preflight] [--experimental] [message]"
        )
    raw_profile = "" if tokens[1] == "--preset" else tokens[1].strip().lower()
    if raw_profile == "inkling":
        profile = "ar-swarm"
        workers: Optional[int] = 5
        cap_usd = 5.0
        model: Optional[str] = "synth/inkling-2-mini"
        target = "local"
    elif raw_profile == "cloud":
        profile = "swarms-v2"
        workers = 1
        cap_usd = 5.0
        model = None
        target = "cloud"
    else:
        profile = raw_profile
        if profile == "gepa_ai":
            profile = "specialty-gepa-ai"
        elif profile in {"gepa", "gepa-ai", "mipro", "gelo", "mapo", "ohco"}:
            profile = f"specialty-{profile}"
        workers = 3 if profile == "ar-swarm" else None
        cap_usd = 5.0
        model = None
        target = "local"
    wall_time_seconds: int | None = None
    input_files: list[dict[str, str]] = []
    research_task: str | None = None
    objective_metric: dict[str, str] | None = None
    preflight = False
    experimental = False
    local_options: dict[str, str] = {}
    msg_parts: list[str] = []
    idx = 2 if raw_profile else 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"--workers", "-w"} and idx + 1 < len(tokens):
            workers = int(tokens[idx + 1])
            idx += 2
        elif tok in {"--rounds", "-r"}:
            raise ValueError("--rounds was removed: runs stop on --cap, wall time, or plateau")
        elif tok in {"--cap", "-c"} and idx + 1 < len(tokens):
            cap_usd = float(tokens[idx + 1])
            idx += 2
        elif tok in {"--model", "-m"} and idx + 1 < len(tokens):
            model = tokens[idx + 1]
            idx += 2
        elif tok == "--wall-time-seconds":
            if idx + 1 >= len(tokens):
                raise ValueError("--wall-time-seconds requires a positive integer")
            wall_time_seconds = int(tokens[idx + 1])
            if wall_time_seconds < 1:
                raise ValueError("--wall-time-seconds requires a positive integer")
            idx += 2
        elif tok == "--cloud":
            target = "cloud"
            idx += 1
        elif tok == "--local":
            target = "local"
            idx += 1
        elif tok == "--preflight":
            preflight = True
            idx += 1
        elif tok == "--experimental":
            # Opt in to an experimental algorithm (AR-single/AR-swarm in 0.3.0).
            experimental = True
            idx += 1
        elif tok in {"--workspace", "--preset", "--suite", "--sandbox-backend"}:
            if idx + 1 >= len(tokens) or tokens[idx + 1].startswith("-"):
                raise ValueError(f"{tok} requires a value")
            local_options[tok.removeprefix("--").replace("-", "_")] = tokens[idx + 1]
            idx += 2
        elif tok == "--file-ref":
            if idx + 3 >= len(tokens):
                raise ValueError("--file-ref requires a file ID, revision ID, and SHA-256 digest")
            file_id, revision_id, digest = tokens[idx + 1 : idx + 4]
            input_files.append(
                {"file_id": file_id, "revision_id": revision_id, "digest_sha256": digest}
            )
            idx += 4
        elif tok == "--research-task":
            if idx + 1 >= len(tokens) or tokens[idx + 1].startswith("-"):
                raise ValueError("--research-task requires a published Cloud task ID")
            research_task = tokens[idx + 1]
            idx += 2
        elif tok == "--metric":
            if idx + 3 >= len(tokens) or objective_metric is not None:
                raise ValueError("Use --metric once with a name, direction, and decimal target")
            name, direction, objective_target = tokens[idx + 1 : idx + 4]
            objective_metric = {"name": name, "direction": direction, "target": objective_target}
            idx += 4
        else:
            msg_parts.append(tok)
            idx += 1
    if target != "cloud" and (input_files or research_task is not None or objective_metric is not None):
        raise ValueError("--file-ref, --research-task, and --metric require a Cloud launch")
    if target == "cloud" and local_options:
        raise ValueError("--workspace, --preset, --suite, and --sandbox-backend require a local launch")
    if local_options.keys() & {"suite", "sandbox_backend"} and not local_options.keys() & {"workspace", "preset"}:
        raise ValueError("--suite and --sandbox-backend require --workspace or --preset")
    if not profile and "preset" not in local_options:
        raise ValueError("/launch requires a profile or --preset")
    return {
        "profile": profile,
        "workers": workers,
        "cap_usd": cap_usd,
        "model": model,
        "target": target,
        "message": " ".join(msg_parts) or f"Launch {profile or local_options['preset']}",
        **local_options,
        **({"wall_time_seconds": wall_time_seconds} if wall_time_seconds is not None else {}),
        **({"input_files": input_files} if input_files else {}),
        **({"research_task": research_task} if research_task is not None else {}),
        **({"objective_metric": objective_metric} if objective_metric is not None else {}),
        **({"preflight": True} if preflight else {}),
        **({"experimental": True} if experimental else {}),
    }
