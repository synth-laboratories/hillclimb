"""MCP protocol constants, the 12 canonical `run_*` operator tools, and live capability discovery."""

from __future__ import annotations

from enum import StrEnum
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tomllib
from typing import Optional

from .. import launcher
from ..client import HillclimbError
from ..logs import HttpClient, validate_daemon_url
from ..skill_template import TEMPLATE_NAMES

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MCP_TOOL_NAMES",
    "McpToolName",
    "_SUPPORTED_PROTOCOL_VERSIONS",
    "_probe_daemon_binary",
    "collect_capabilities",
    "served_tool_definitions",
]

MCP_PROTOCOL_VERSION = "2025-03-26"
_SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})


class McpToolName(StrEnum):
    """Canonical names of the 12 bounded outer operator `run_*` MCP tools."""

    CAPABILITIES = "run_capabilities"
    LAUNCH = "run_launch"
    GET = "run_get"
    LIST = "run_list"
    WAIT = "run_wait"
    CONTROL = "run_control"
    FORK = "run_fork"
    MESSAGES = "run_messages"
    EVENTS = "run_events"
    FAILURES = "run_failures"
    RESULT = "run_result"
    OUTPUT_READ = "run_output_read"


MCP_TOOL_NAMES: tuple[str, ...] = tuple(item.value for item in McpToolName)


def served_tool_definitions() -> list[dict[str, object]]:
    """The tool definitions the stdio operator server serves from ``tools/list``.

    ``capabilities.mcp.tools`` advertises exactly these names, so discovery never drifts
    from what ``tools/list`` serves.
    """
    from .evidence import evidence_tool_definitions
    from .harbor_tools import harbor_tool_definitions
    from .schemas import _tool_definitions

    return [
        *_tool_definitions(include_session_tools=True),
        *evidence_tool_definitions(),
        *harbor_tool_definitions(),
    ]



# Fallback when the package metadata is absent (a source checkout without an install).
_SOURCE_VERSION = "0.3.0"


def package_version() -> str:
    """The installed synth-hillclimb version, for CLI capabilities and MCP serverInfo."""
    try:
        return importlib.metadata.version("synth-hillclimb")
    except importlib.metadata.PackageNotFoundError:
        return _SOURCE_VERSION

def _probe_daemon_binary(daemon: str) -> dict[str, object]:
    daemon_path = Path(daemon)
    exists = daemon_path.is_file() and os.access(daemon_path, os.X_OK)
    if not exists:
        import shutil

        resolved = shutil.which(daemon)
        exists = resolved is not None
        if resolved is not None:
            daemon = resolved
    info: dict[str, object] = {
        "binary": daemon,
        "executable": exists,
        "capabilities": None,
    }
    if not exists:
        return info
    try:
        proc = subprocess.run(
            [daemon, "capabilities"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        info["probe_error"] = str(error)
        return info
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            info["capabilities"] = json.loads(proc.stdout)
        except ValueError as error:
            info["probe_error"] = f"invalid JSON from daemon capabilities: {error}"
    else:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        info["probe_error"] = detail[0] if detail else f"exit code {proc.returncode}"
    return info


def collect_capabilities(
    *,
    daemon: Optional[str] = None,
    url: Optional[str] = None,
    auth_token_env: Optional[str] = None,
) -> dict[str, object]:
    """Assemble live daemon, RunPlanner, template, and dual-profile MCP capability metadata."""
    cli_version = package_version()

    source = launcher.local_source()
    registry: Optional[dict[str, object]] = None
    if source is not None and (source / "capabilities.toml").is_file():
        with (source / "capabilities.toml").open("rb") as stream:
            registry = tomllib.load(stream)

    daemon_binary = daemon or launcher.default_daemon()
    daemon_info = _probe_daemon_binary(daemon_binary)

    server_capabilities: Optional[object] = None
    server_probe_error: Optional[str] = None
    if url is not None:
        clean_url, headers = validate_daemon_url(url, auth_token_env=auth_token_env)
        with HttpClient(clean_url, headers=headers, timeout=3.0) as client:
            try:
                server_capabilities = dict(client.capabilities())
            except HillclimbError as error:
                server_probe_error = str(error)

    surfaces = {
        "cli": True,
        "logs": True,
        "mcp_operator": True,
        "mcp_agent_slot": True,
        "sdk": importlib.util.find_spec("hillclimb.sdk") is not None,
        "request_v2": importlib.util.find_spec("hillclimb.request") is not None,
        "compat_dspy": importlib.util.find_spec("hillclimb.compat.dspy") is not None,
        "compat_gepa_ai": importlib.util.find_spec("hillclimb.compat.gepa_ai") is not None,
    }

    payload: dict[str, object] = {
        "schema": "hillclimb.capabilities.v1",
        "request_schema": "synth.run.request.v2",
        "cli_version": cli_version,
        "protocol_version": MCP_PROTOCOL_VERSION,
        "optimizer_types": list(dict.fromkeys(entry["optimizer_type"] for entry in launcher.ALGORITHMS)),
        "algorithms": [dict(entry) for entry in launcher.ALGORITHMS],
        "templates": list(TEMPLATE_NAMES),
        "targets": ["callback", "container", "harbor", "workspace"],
        "endpoints": [
            "/v1/runs",
            "/v1/skills",
            "/v1/status",
            "/v1/visuals",
            "/v1/commands",
            "/v1/slice",
            "/v1/events",
        ],
        "surfaces": surfaces,
        "exit_codes": {
            "completed": 0,
            "cap_reached": 2,
            "in_doubt": 3,
            "preflight_error": 4,
        },
        "mcp": {
            "transport": "stdio",
            "profiles": ["operator", "agent_slot"],
            "tools": [str(definition["name"]) for definition in served_tool_definitions()],
            "resources": [
                "hillclimb://skills/{skill_name}",
                "hillclimb://runs/{run_id}/status",
                "hillclimb://runs/{run_id}/events",
                "hillclimb://runs/{run_id}/research-log",
                "hillclimb://runs/{run_id}/research-log.jsonl",
                "hillclimb://runs/{run_id}/knowledge-brief",
                "hillclimb://runs/{run_id}/research-log-verify",
            ],
            "prompts": [
                "hillclimb_research_log_skill",
                "hillclimb_operator_skill",
            ],
            "push_notifications": [
                "notifications/progress",
                "notifications/message",
                "notifications/resources/updated",
            ],
        },
        "daemon": daemon_info,
    }
    if url is not None:
        payload["server_url"] = url
        payload["server_capabilities"] = server_capabilities
        if server_probe_error is not None:
            payload["server_probe_error"] = server_probe_error
    if registry is not None:
        payload["registry"] = registry
    return payload
