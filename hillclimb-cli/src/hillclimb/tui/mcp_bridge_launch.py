"""Run launch orchestration helpers for `TuiMcpBridge`."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from .. import bench, launcher
from ..client import HillclimbError
from ..harbor_context import validate_harbor_context
from ..logs import PreflightError
from ..tui_synth_v1 import SynthV1FleetDirectory, _parse_snapshot_summary
from .mcp_backend_handlers import resolve_cloud_bundle_input_files
from .mcp_temper_handlers import format_http_error
from .task_readiness import TaskWorkspaceNotRunnableError, validate_task_workspace

__all__ = [
    "TaskWorkspaceNotRunnableError",
    "launch_run_tool",
    "post_v2_launch",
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


def post_v2_launch(fleet_dir: SynthV1FleetDirectory, args: Mapping[str, Any]) -> Any:
    """Build and POST a `synth.run.request.v2` payload to the local synth-v1 endpoint."""
    endpoint, http_client = fleet_dir._local, fleet_dir._local_http
    if endpoint is None:
        raise ValueError("local synth-v1 endpoint not configured")
    profile = str(args.get("profile") or "").strip()
    message = str(args.get("message") or "").strip()
    workers = int(args["workers"]) if args.get("workers") is not None else None
    cap_usd = float(args["cap_usd"]) if args.get("cap_usd") is not None else 5.0
    model = str(args["model"]).strip() if args.get("model") else None
    workspace = str(args["workspace"]).strip() if args.get("workspace") else None
    suite = str(args["suite"]).strip() if args.get("suite") else None
    config_raw = str(args["config"]).strip() if args.get("config") else None
    preset_id = str(args["preset"]).strip() if args.get("preset") else None
    effort = str(args["reasoning_effort"]).strip().lower() if args.get("reasoning_effort") else None
    sandbox = str(args["sandbox_backend"]).strip().lower() if args.get("sandbox_backend") else None
    if sandbox is not None and sandbox not in {"local", "docker", "modal", "boat"}:
        raise ValueError(f"unsupported sandbox_backend: {sandbox!r}")

    payload: dict[str, Any] = {}
    if config_raw:
        from ..request import load_run_request, run_request_to_dict

        cfg_path = Path(config_raw).expanduser().resolve()
        if not cfg_path.is_file():
            raise ValueError(f"config file not found: {cfg_path}")
        payload = dict(run_request_to_dict(load_run_request(cfg_path, allow_legacy=True)))
    elif preset_id:
        target_kind = "workspace"
        try:
            preset_obj = bench.get_preset(preset_id)
            algo = preset_obj.algorithm
            suite_val = preset_obj.suite
            ws_val = str(preset_obj.path.parent.parent)
            if preset_obj.harbor_workspace is not None:
                target_kind = "harbor"
                harbor_workspace = (
                    Path(workspace).expanduser().resolve()
                    if workspace
                    else preset_obj.harbor_workspace
                )
                if not (harbor_workspace / "tests" / "test.sh").is_file():
                    raise ValueError(
                        f"Harbor workspace for preset {preset_id!r} does not contain tests/test.sh: {harbor_workspace}"
                    )
                ws_val = str(harbor_workspace)
                suite_val = preset_obj.target_suite or suite_val
        except PreflightError as exc:
            repo = launcher.local_source()
            if (
                preset_id == "craftax-hh-ohco"
                and repo is not None
                and (repo / "craftax-hh-ohco").is_file()
            ):
                algo, suite_val, ws_val = "ohco", "craftax", str(repo)
            else:
                raise ValueError(str(exc)) from exc
        payload = {
            "labels": {"benchmark_preset": preset_id},
            "affordances": {
                "target": {
                    "kind": target_kind,
                    "suite": suite_val,
                    "workspace": ws_val,
                    "provider": sandbox or ("docker" if target_kind == "harbor" else "local"),
                }
            },
            "execution_override": {"algorithm": algo},
        }

    payload["schema_version"] = "synth.run.request.v2"
    if payload.get("execution_mode") not in (None, "live"):
        raise ValueError(
            "Only live execution is supported. Set execution_mode='live' in the launch config."
        )
    payload["execution_mode"] = "live"
    limits = dict(payload.get("limits") or {})
    limits["cost_usd_max"] = (
        f"{cap_usd:.2f}"
        if (args.get("cap_usd") is not None or "cost_usd_max" not in limits)
        else limits["cost_usd_max"]
    )
    wall_time = args.get("wall_time_seconds")
    if wall_time is not None:
        if type(wall_time) is not int or wall_time < 1:
            raise ValueError("wall_time_seconds must be a positive integer")
        limits["wall_time_seconds_max"] = wall_time
    if limits.get("wall_time_seconds_max") is None:
        limits["wall_time_seconds_max"] = 2400
    limits.setdefault("plateau_seconds_max", 900)
    payload["limits"] = limits
    payload["objectives"] = payload.get("objectives") or {"primary": "reward"}

    affordances = dict(payload.get("affordances") or {})
    tgt = dict(affordances.get("target") or {})
    if workspace:
        tgt["workspace"] = workspace
    if suite:
        tgt["suite"] = suite
    eff_sb = sandbox or (
        str(tgt["provider"]) if tgt.get("provider") else ("local" if preset_id else "docker")
    )
    if not tgt and not (affordances.get("lineage") or {}).get("continue_from"):
        tgt = {
            "kind": "workspace",
            "suite": preset_id or suite or profile,
            "workspace": workspace or str(Path.cwd()),
            "provider": eff_sb,
        }
    elif tgt:
        tgt.setdefault(
            "kind",
            "harbor" if (workspace and eff_sb != "local" and not preset_id) else "workspace",
        )
        tgt["provider"] = eff_sb
    if tgt:
        affordances["target"] = tgt
    compute = dict(affordances.get("compute") or {})
    if eff_sb == "local":
        kept = [s for s in (compute.get("sandbox_backends") or []) if s != "local"]
        if kept:
            compute["sandbox_backends"] = kept
        else:
            compute.pop("sandbox_backends", None)
    else:
        compute["sandbox_backends"] = [eff_sb]
    if compute:
        affordances["compute"] = compute
    else:
        affordances.pop("compute", None)
    payload["affordances"] = affordances

    ov = dict(payload.get("execution_override") or {})
    norm_prof = profile.strip().lower()
    if "algorithm" not in ov and norm_prof:
        ov["algorithm"] = (
            "ar-single"
            if norm_prof in {"ar-single", "autoresearch"}
            else (
                "ar-swarm"
                if norm_prof in {"ar-swarm", "autoresearch-swarms"}
                else norm_prof.removeprefix("specialty-")
            )
        )
    if workers is not None:
        ov["workers"] = workers
    elif "algorithm" in ov:
        ov.setdefault("workers", 5 if ov["algorithm"] in {"ar-swarm", "autoresearch-swarms"} else 1)
    effective_wall = int(limits["wall_time_seconds_max"])
    if ov.get("agent_timeout_seconds") is None:
        ov["agent_timeout_seconds"] = min(900, effective_wall)
    elif wall_time is not None:
        ov["agent_timeout_seconds"] = min(int(ov["agent_timeout_seconds"]), effective_wall)
    if model:
        ov["model_pool"] = [model]
    if effort:
        ov["reasoning_effort"] = effort
    payload["execution_override"] = ov
    if message.strip():
        payload["preferences"] = {
            **dict(payload.get("preferences") or {}),
            "guidance": [{"id": "g1", "text": message.strip()}],
        }

    owns = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(
            base_url=endpoint.url.rstrip("/"),
            headers=endpoint.headers(),
            timeout=endpoint.timeout_seconds,
        )
    )
    try:
        resp = client.post(
            "/v1/runs",
            json=payload,
            headers={"Idempotency-Key": str(uuid.uuid4())},
        )
        if resp.status_code not in {200, 201, 202}:
            raise ValueError(format_http_error(resp, context="POST /v1/runs"))
        doc = resp.json()
        if not isinstance(doc, Mapping):
            raise ValueError("POST /v1/runs returned non-object payload")
        return _parse_snapshot_summary(doc, origin=endpoint.origin)
    finally:
        if owns:
            client.close()


def launch_run_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and execute the `launch_run` MCP tool for local or cloud targets."""
    if args.get("execution_mode") not in (None, "", "live"):
        raise ValueError("Only live execution is supported.")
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
        "harbor_context",
        "research_task",
        "objective_metric",
        "inference_profile",
    )
    bundle_receipt_id = str(args.get("bundle_receipt_id") or "").strip() or None
    idempotency_key = str(args.get("idempotency_key") or "").strip() or None
    if target == "local" and (
        args.get("preflight") is True
        or bundle_receipt_id is not None
        or any(_has_cloud_value(args.get(key)) for key in cloud_options)
    ):
        raise ValueError(
            "preflight, input_files, bundle_receipt_id, harbor_context, research_task, "
            "objective_metric, and inference_profile require target='cloud'"
        )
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
            for key in ("research_task", "objective_metric", "inference_profile")
            if _has_cloud_value(args.get(key))
        },
        **({"input_files": resolved_input_files} if resolved_input_files is not None else {}),
        **({"harbor_context": resolved_harbor_context} if resolved_harbor_context is not None else {}),
    }
    if args.get("preflight") is True:
        if args.get("workspace") or args.get("suite"):
            raise ValueError(
                "Cloud preflight requires finalized file references (use upload_cloud_files -> bundle_receipt_id) "
                "instead of a local workspace or suite"
            )
        return {"launched": False, "preflight": fleet_dir.preflight_cloud_run(**launch_options)}
    has_v2_opts = target == "local" and (requires_local or wall_time is not None)
    created = (
        bridge._post_v2_launch(fleet_dir, args)
        if has_v2_opts
        else fleet_dir.launch_run(
            **launch_options,
            target=target,
            workspace=str(args["workspace"]) if args.get("workspace") else None,
            suite=str(args["suite"]) if args.get("suite") else None,
            reasoning_effort=str(args["reasoning_effort"]) if args.get("reasoning_effort") else None,
            sandbox_backend=str(args.get("sandbox_backend") or "docker"),
            idempotency_key=idempotency_key,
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
