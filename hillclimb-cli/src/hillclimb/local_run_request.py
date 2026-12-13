"""Construct local v2 requests from benchmark presets, config files and overrides."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import bench
from .launcher import local_source
from .logs import PreflightError
from .typed_errors import live_execution_required

__all__ = ["build_local_run_request"]


def build_local_run_request(args: Mapping[str, Any]) -> dict[str, Any]:
    """Apply local v2 launch options without submitting a run."""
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
        from .request import load_run_request, run_request_to_dict

        cfg_path = Path(config_raw).expanduser().resolve()
        if not cfg_path.is_file():
            raise ValueError(f"config file not found: {cfg_path}")
        payload = dict(run_request_to_dict(load_run_request(cfg_path, allow_legacy=True)))
    elif preset_id:
        target_kind = "workspace"
        try:
            preset_obj = bench.get_preset(preset_id)
            algo, suite_val, ws_val = (
                preset_obj.algorithm,
                preset_obj.suite,
                str(preset_obj.path.parent.parent),
            )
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
            repo = local_source()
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
        raise live_execution_required(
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
    payload["limits"], payload["objectives"] = (
        limits,
        payload.get("objectives") or {"primary": "reward"},
    )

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
            "kind", "harbor" if (workspace and eff_sb != "local" and not preset_id) else "workspace"
        )
        tgt["provider"] = eff_sb
    if tgt:
        affordances["target"] = tgt
    compute = dict(affordances.get("compute") or {})
    if eff_sb == "local":
        if kept := [s for s in (compute.get("sandbox_backends") or []) if s != "local"]:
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
    if args.get("experimental") is True:
        payload["experimental"] = True
    return payload
