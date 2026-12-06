"""TUI `/launch` command parser for local and Cloud synth-v1 runs."""

from __future__ import annotations

import shlex
from typing import Any, Optional

__all__ = ["parse_launch_command"]


def parse_launch_command(line: str) -> dict[str, Any]:
    """Parse a TUI launch command with optional budget, wall time, and routing flags."""
    tokens = shlex.split(line.strip())
    if not tokens or tokens[0].lower() != "/launch":
        raise ValueError("expected /launch <profile> [options] [message]")
    if len(tokens) < 2:
        raise ValueError(
            "usage: /launch <inkling|cloud|ar-swarm|ar-single|specialty-gepa|...> "
            "[--workers N] [--cap USD] [--wall-time-seconds N] [--cloud|--local] [--preflight] [message]"
        )
    raw_profile = tokens[1].strip().lower()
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
    msg_parts: list[str] = []
    idx = 2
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
    if target != "cloud" and (
        preflight or input_files or research_task is not None or objective_metric is not None
    ):
        raise ValueError(
            "--preflight, --file-ref, --research-task, and --metric require a Cloud launch"
        )
    return {
        "profile": profile,
        "workers": workers,
        "cap_usd": cap_usd,
        "model": model,
        "target": target,
        "message": " ".join(msg_parts) or f"Launch {profile}",
        **({"wall_time_seconds": wall_time_seconds} if wall_time_seconds is not None else {}),
        **({"input_files": input_files} if input_files else {}),
        **({"research_task": research_task} if research_task is not None else {}),
        **({"objective_metric": objective_metric} if objective_metric is not None else {}),
        **({"preflight": True} if preflight else {}),
    }
