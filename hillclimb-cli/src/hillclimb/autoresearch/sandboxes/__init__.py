"""Ephemeral sandbox backends (`modal`, `daytona`, `docker`, `boat`) for Autoresearch & Swarms."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from .base import (
    SandboxBackend,
    SandboxExecutionResult,
    SandboxStatus,
    SandboxUsage,
    usd_to_micros,
)
from .boat_sb import BOATCTL_BIN, BoatJobSandbox, BoatVmInfo, parse_codex_jsonl_tokens
from .daytona_sb import DaytonaSandbox
from .docker_sb import DockerSandbox
from .modal_sb import (
    MODAL_BIN,
    PROTECTED_MODAL_APPS,
    ModalSandbox,
    cleanup_owned_modal_apps,
    fetch_modal_exact_billing,
)
from .placement import (
    SandboxPlacement,
    VALID_SANDBOX_LEASE_SCOPES,
    VALID_SANDBOX_TOPOLOGIES,
    resolve_sandbox_placement,
)
from .pooled_base import PooledContainerSandbox
from .slot_mcp_config import (
    SLOT_BRIEF_ENV_VAR,
    SLOT_BRIEF_FILENAME,
    SLOT_MCP_ENV_FILENAME,
    SLOT_MCP_SERVER_NAME,
    SLOT_TOKEN_ENV_VAR,
    materialize_slot_bundle_artifacts,
    read_slot_mcp_env,
    render_codex_slot_mcp_toml,
)

__all__ = [
    "BOATCTL_BIN",
    "BoatJobSandbox",
    "BoatVmInfo",
    "DaytonaSandbox",
    "DockerSandbox",
    "MODAL_BIN",
    "ModalSandbox",
    "PROTECTED_MODAL_APPS",
    "PooledContainerSandbox",
    "SLOT_BRIEF_ENV_VAR",
    "SLOT_BRIEF_FILENAME",
    "SLOT_MCP_ENV_FILENAME",
    "SLOT_MCP_SERVER_NAME",
    "SLOT_TOKEN_ENV_VAR",
    "SandboxBackend",
    "SandboxExecutionResult",
    "SandboxPlacement",
    "SandboxStatus",
    "SandboxUsage",
    "VALID_SANDBOX_LEASE_SCOPES",
    "VALID_SANDBOX_TOPOLOGIES",
    "cleanup_owned_modal_apps",
    "create_sandbox",
    "fetch_modal_exact_billing",
    "materialize_slot_bundle_artifacts",
    "parse_codex_jsonl_tokens",
    "read_slot_mcp_env",
    "render_codex_slot_mcp_toml",
    "resolve_sandbox_placement",
    "usd_to_micros",
]


def create_sandbox(
    provider: str,
    *,
    run_id: str,
    label_slug: str = "task",
    task_source_dir: Optional[Path] = None,
    workers: int = 1,
    placement: Optional[SandboxPlacement] = None,
    max_wall_seconds: float = 1200.0,
    emit_fn: Optional[Callable[[str], None]] = None,
    docker_image_id: Optional[str] = None,
) -> SandboxBackend:
    """Instantiate a sandbox backend by canonical provider name (`modal`, `daytona`, `docker`, `boat`)."""
    key = (provider or "modal").strip().lower()
    if docker_image_id is not None and key != "docker":
        raise ValueError("An immutable local Docker image ID requires the Docker backend")
    if key == "boat":
        return BoatJobSandbox(
            run_id=run_id,
            task_source_dir=task_source_dir,
            label_slug=label_slug,
            emit_fn=emit_fn,
        )
    if key == "modal":
        return ModalSandbox(
            run_id=run_id,
            label_slug=label_slug,
            task_source_dir=task_source_dir,
            workers=workers,
            placement=placement,
            max_wall_seconds=max_wall_seconds,
            emit_fn=emit_fn,
        )
    if key == "daytona":
        return DaytonaSandbox(
            run_id=run_id,
            label_slug=label_slug,
            task_source_dir=task_source_dir,
            workers=workers,
            placement=placement,
            max_wall_seconds=max_wall_seconds,
            emit_fn=emit_fn,
        )
    if key == "docker":
        return DockerSandbox(
            image=docker_image_id,
            run_id=run_id,
            label_slug=label_slug,
            task_source_dir=task_source_dir,
            workers=workers,
            placement=placement,
            max_wall_seconds=max_wall_seconds,
            emit_fn=emit_fn,
        )
    raise ValueError(f"Unsupported sandbox provider {provider!r}; expected modal, daytona, docker, or boat")
