"""Run launch orchestration helpers for `TuiMcpBridge`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import bench
from ..client import HillclimbError
from ..harbor_context import validate_harbor_context
from ..local_run_request import build_local_run_request
from ..logs import PreflightError
from ..tui_synth_v1 import SynthV1FleetDirectory
from ..typed_errors import live_execution_required
from .mcp_backend_handlers import resolve_cloud_bundle_input_files
from .task_readiness import TaskWorkspaceNotRunnableError, validate_task_workspace

__all__ = [
    "TaskWorkspaceNotRunnableError",
    "launch_run_tool",
    "validate_task_workspace",
]


def _validate_harbor_launch_workspace(args: Mapping[str, Any], *, target: str) -> None:
    if target != "local":
        return
    workspace = str(args.get("workspace") or "").strip()
    if not workspace or args.get("config"):
        return
    preset_id = str(args.get("preset") or "").strip()
    sandbox = str(args.get("sandbox_backend") or "").strip().lower() or None
    if preset_id:
        try:
            preset_obj = bench.get_preset(preset_id)
        except PreflightError:
            preset_obj = None
        if preset_obj is None or preset_obj.harbor_workspace is None:
            return
    elif (
        sandbox == "local"
        and args.get("wall_time_seconds") is not None
        and Path(workspace).expanduser().parent.name != "tasks"
    ):
        return
    readiness = validate_task_workspace(workspace)
    if not readiness["runnable"]:
        raise TaskWorkspaceNotRunnableError(readiness)


def _has_cloud_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, Mapping)):
        return len(value) > 0
    return bool(value)


def launch_run_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and execute the `launch_run` MCP tool for local or cloud targets."""
    if args.get("execution_mode") not in (None, "", "live"):
        raise live_execution_required("Only live execution is supported.")
    fleet_dir = bridge._hooks.get_fleet_directory()
    if not isinstance(fleet_dir, SynthV1FleetDirectory):
        raise ValueError("launch_run requires a synth-v1 server (--url or --cloud-url)")
    target = str(args.get("target") or "local").strip().lower()
    if target not in {"local", "cloud"}:
        raise ValueError(f"unsupported launch target: {target!r}")
    profile = str(args.get("profile") or "").strip()
    if not profile and not args.get("preset") and not args.get("config"):
        raise ValueError("launch_run requires a profile, preset, or config")
    requires_local = (
        any(args.get(k) for k in ("config", "preset")) or args.get("sandbox_backend") == "local"
    )
    if requires_local and target != "local":
        raise ValueError("config, preset, and sandbox_backend='local' require target='local'")
    wall_time = args.get("wall_time_seconds")

    cloud_options = (
        "input_files",
        "all_files",
        "input_images",
        "baseline_file_id",
        "harbor_context",
        "research_task",
        "objective_metric",
        "inference_profile",
        "role_assignments",
        "launch_menu_revision",
    )
    bundle_receipt_id = str(args.get("bundle_receipt_id") or "").strip() or None
    idempotency_key = str(args.get("idempotency_key") or "").strip() or None
    if target == "local" and (
        bundle_receipt_id is not None
        or any(_has_cloud_value(args.get(key)) for key in cloud_options)
    ):
        raise ValueError("Cloud inputs and resource assignments require target='cloud'")
    _validate_harbor_launch_workspace(args, target=target)
    resolved_harbor_context = (
        validate_harbor_context(args["harbor_context"])
        if _has_cloud_value(args.get("harbor_context"))
        else None
    )
    resolved_input_files = resolve_cloud_bundle_input_files(
        fleet_dir,
        bundle_receipt_id=bundle_receipt_id,
        input_files=args.get("input_files") if _has_cloud_value(args.get("input_files")) else None,
    )
    launch_options = {
        "profile": profile,
        "message": str(args.get("message") or ""),
        "workers": int(args["workers"]) if args.get("workers") is not None else None,
        "cap_usd": float(args["cap_usd"]) if args.get("cap_usd") is not None else 5.0,
        "model": str(args["model"]) if args.get("model") else None,
        "wall_time_seconds": wall_time,
        **{
            key: args[key]
            for key in (
                "research_task", "objective_metric", "inference_profile",
                "all_files", "input_images", "baseline_file_id",
            )
            if _has_cloud_value(args.get(key))
        },
        **{
            key: args[key]
            for key in ("role_assignments", "launch_menu_revision")
            if target == "cloud" and args.get(key) is not None
        },
        **({"input_files": resolved_input_files} if resolved_input_files is not None else {}),
        **({"harbor_context": resolved_harbor_context} if resolved_harbor_context is not None else {}),
    }
    workspace_options = {
        "workspace": str(args["workspace"]) if args.get("workspace") else None,
        "suite": str(args["suite"]) if args.get("suite") else None,
        "reasoning_effort": str(args["reasoning_effort"]) if args.get("reasoning_effort") else None,
        "sandbox_backend": str(args.get("sandbox_backend") or "docker"),
        "experimental": args.get("experimental") is True,
    }
    has_v2_opts = target == "local" and (requires_local or wall_time is not None)
    if args.get("preflight") is True:
        if target == "local":
            report = (
                fleet_dir.preflight_local_request(build_local_run_request(args))
                if has_v2_opts
                else fleet_dir.preflight_local_run(**launch_options, **workspace_options)
            )
            return {"launched": False, "preflight": report}
        if args.get("workspace") or args.get("suite"):
            raise ValueError(
                "Cloud preflight requires finalized file references (use upload_cloud_files -> bundle_receipt_id) "
                "instead of a local workspace or suite"
            )
        return {"launched": False, "preflight": fleet_dir.preflight_cloud_run(**launch_options)}
    created = (
        fleet_dir.launch_local_request(build_local_run_request(args), idempotency_key=idempotency_key)
        if has_v2_opts
        else fleet_dir.launch_run(
            **launch_options, **workspace_options, target=target, idempotency_key=idempotency_key,
        )
    )
    receipt = {
        "launched": True,
        "run_id": created.run_id,
        "state": created.state.value,
        "algorithm": created.algorithm_id,
        "switched": False,
    }
    if bridge._hooks.on_run_launched is not None:
        bridge._hooks.on_run_launched(created)
        receipt["switch_pending"] = True
    else:
        try:
            bridge._hooks.refresh_fleet()
            switched = bridge._hooks.switch_to_run_id(created.run_id)
            receipt["switched"] = switched.get("switched", True)
        except (ValueError, OSError, HillclimbError, TimeoutError) as error:
            receipt["switch_error"] = str(error)
    return receipt
