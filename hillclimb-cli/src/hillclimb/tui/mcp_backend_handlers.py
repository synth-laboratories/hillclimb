"""Cloud backend and provider connection handlers for `TuiMcpBridge`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import httpx

from ..client import HillclimbError
from ..tui_model import RunOrigin, SourceKind
from ..tui_synth_v1 import SynthV1FleetDirectory
from .approval_modal import ApprovalRequest

__all__ = [
    "active_cloud_endpoint",
    "connect_provider",
    "list_cloud_backends",
    "list_cloud_files_tool",
    "list_cloud_launch_choices_tool",
    "resolve_cloud_bundle_input_files",
    "resolve_upload_destination",
    "set_cloud_backend",
    "stage_cloud_bundle_tool",
    "upload_cloud_files_tool",
]


def list_cloud_backends(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    if bridge._hooks.list_cloud_backends is not None:
        return bridge._hooks.list_cloud_backends(args)
    from .cloud_backends import discover_cloud_backends, identify_cloud_backend

    raw_probe = args.get("probe", False)
    if type(raw_probe) is not bool:
        raise ValueError(f"probe must be a boolean, got {raw_probe!r}")
    backends, discovery_error = discover_cloud_backends(probe=raw_probe)
    fleet_dir = bridge._hooks.get_fleet_directory()
    cloud_ep = getattr(fleet_dir, "_cloud", None) if fleet_dir is not None else None
    active_url = cloud_ep.url.rstrip("/") if cloud_ep is not None else None
    active_name, active_kind = identify_cloud_backend(active_url, backends=backends)
    out: dict[str, Any] = {
        "dev_mode": bridge._dev_mode,
        "active_backend": active_name,
        "active_kind": active_kind,
        "active_url": active_url,
        "count": len(backends),
        "backends": [
            item.to_public_dict(active_url=active_url, active_name=active_name)
            for item in backends
        ],
    }
    if discovery_error:
        out["discovery_error"] = discovery_error
    return out


def set_cloud_backend(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    if bridge._hooks.set_cloud_backend is not None:
        return bridge._hooks.set_cloud_backend(args)
    from .cloud_backends import identify_cloud_backend, resolve_cloud_backend

    selector = str(args.get("backend") or "").strip()
    auth_env_raw = args.get("auth_token_env")
    auth_env = str(auth_env_raw).strip() or None if auth_env_raw is not None else None
    fleet_dir = bridge._hooks.get_fleet_directory()
    if not isinstance(fleet_dir, SynthV1FleetDirectory):
        raise ValueError("set_cloud_backend requires a synth-v1 fleet directory")
    prev_url = fleet_dir._cloud.url.rstrip("/") if fleet_dir._cloud is not None else None
    prev_name, _ = identify_cloud_backend(prev_url)
    resolved = resolve_cloud_backend(
        selector,
        auth_token_env=auth_env,
        require_credentials=True,
    )
    fleet_dir.set_cloud_endpoint(resolved.endpoint, auth_env=resolved.auth_token_env)
    fleet_snap = bridge._hooks.refresh_fleet()
    launch_choice_summary = fleet_dir.summarize_cloud_launch_choices()
    return {
        "switched": True,
        "dev_mode": bridge._dev_mode,
        "backend": resolved.target.name,
        "kind": resolved.target.kind,
        "url": resolved.target.url,
        "previous_backend": prev_name,
        "previous_url": prev_url,
        "has_credentials": resolved.target.has_credentials,
        "credential_source": resolved.target.credential_source,
        "slot_phase": resolved.target.slot_phase,
        "slot_ready": resolved.target.slot_ready,
        "cloud_status": fleet_snap.cloud_status.value if fleet_snap is not None else None,
        "cloud_auth": fleet_snap.cloud_auth.value if fleet_snap is not None else None,
        "cloud_detail": fleet_snap.cloud_detail if fleet_snap is not None else None,
        "cloud_runs": (
            sum(1 for r in fleet_snap.runs if r.origin is RunOrigin.CLOUD_SWARMS)
            if fleet_snap is not None
            else 0
        ),
        **launch_choice_summary,
    }


def connect_provider(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    from .providers import discover_local_provider_credential, get_provider

    prov_raw = str(args.get("provider") or "").strip().lower()
    source_path = str(args.get("source_path") or "").strip() or None
    adapter = get_provider(prov_raw)
    current = adapter.check_auth()
    if current.connected:
        return {
            "provider": adapter.name,
            "connected": True,
            "already_connected": True,
            "status": current.status,
            "auth_method": current.auth_method,
        }
    if adapter.name == "codex":
        return {
            "provider": "codex",
            "connected": False,
            "approved": False,
            "reason": "codex_requires_subscription_oauth",
            "instructions": "Run `codex login` in a terminal to authenticate via ChatGPT subscription OAuth (~/.codex/auth.json). API keys are never accepted.",
        }
    discovered = discover_local_provider_credential(adapter.name, source_path=source_path)
    if discovered is None:
        return {
            "provider": adapter.name,
            "connected": False,
            "approved": False,
            "reason": "credential_not_found_locally",
            "auth_hint": current.auth_hint,
        }
    title = f"Approve Provider Connection: {adapter.name}"
    body = (
        f"Provider: {adapter.name}\n"
        f"Source:   {discovered.source_path}\n"
        f"Key:      {discovered.variable} ({discovered.redacted_preview})\n"
        f"Target:   ~/.hillclimb/.env.hillclimb (0600)"
    )
    decision = bridge._request_user_approval(
        ApprovalRequest(
            title=title,
            body=body,
            scope_key=None,
            allow_always=False,
        )
    )
    if decision is None:
        return {
            "provider": adapter.name,
            "connected": False,
            "approved": False,
            "reason": "approval_modal_unavailable",
            "discovered": discovered.to_public_dict(),
        }
    if not decision.approved:
        return {
            "provider": adapter.name,
            "connected": False,
            "approved": False,
            "reason": "denied_by_user",
            "discovered": discovered.to_public_dict(),
        }
    saved = adapter.save_credential(discovered.raw_secret)
    return {
        "provider": saved.provider,
        "connected": saved.connected,
        "approved": True,
        "status": saved.status,
        "auth_method": saved.auth_method,
        "source_path": discovered.source_path,
        "redacted_preview": discovered.redacted_preview,
    }


def resolve_upload_destination(bridge: Any) -> tuple[Optional[str], Optional[str]]:
    """Resolve `(backend_name, backend_url)` for the active Synth Cloud backend."""
    from ..tui_sources import MultiSourceFleetManager
    from .cloud_backends import identify_cloud_backend

    fleet_dir = bridge._hooks.get_fleet_directory()
    cloud_url: Optional[str] = None
    if isinstance(fleet_dir, SynthV1FleetDirectory):
        if fleet_dir._cloud is not None:
            cloud_url = fleet_dir._cloud.url.rstrip("/")
    elif isinstance(fleet_dir, MultiSourceFleetManager):
        profile = fleet_dir.profile_for("cloud") or next(
            (p for p in fleet_dir.profiles() if p.kind is SourceKind.CLOUD and p.endpoint),
            None,
        )
        if profile is not None:
            provider = fleet_dir._providers.get(profile.name)
            if isinstance(provider, SynthV1FleetDirectory) and provider._cloud is not None:
                cloud_url = provider._cloud.url.rstrip("/")
            elif profile.endpoint:
                cloud_url = profile.endpoint.rstrip("/")
    else:
        cloud_ep = getattr(fleet_dir, "_cloud", None) if fleet_dir is not None else None
        if cloud_ep is not None and getattr(cloud_ep, "url", None):
            cloud_url = str(cloud_ep.url).rstrip("/")

    client_state = bridge._hooks.get_client_state()
    cloud_state = (
        client_state.get("cloud_backend") if isinstance(client_state, Mapping) else None
    )
    state_name: Optional[str] = None
    if isinstance(cloud_state, Mapping):
        raw_name = cloud_state.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            state_name = raw_name.strip()
        if cloud_url is None:
            raw_url = cloud_state.get("url")
            if isinstance(raw_url, str) and raw_url.strip():
                cloud_url = raw_url.strip().rstrip("/")

    identified_name, _ = identify_cloud_backend(cloud_url) if cloud_url else (None, None)
    backend_name = (
        identified_name
        if identified_name and identified_name != "custom"
        else (state_name or identified_name)
    )
    return backend_name, cloud_url


def active_cloud_endpoint(bridge: Any) -> tuple[Any, Optional[httpx.Client]]:
    fleet_dir = bridge._hooks.get_fleet_directory()
    if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._cloud is not None:
        return fleet_dir._cloud, fleet_dir._cloud_http
    raise HillclimbError(
        "No Synth Cloud backend configured (pass --cloud-url, --cloud-backend, or switch via set_cloud_backend)"
    )


def _stage_cloud_bundle_obj(bridge: Any, args: Mapping[str, Any]) -> Any:
    from .cloud_uploads import DEFAULT_EXCLUDES, stage_cloud_bundle

    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        raise ValueError("path is required")
    files_arg = args.get("files")
    if files_arg is not None and (
        not isinstance(files_arg, list) or not all(isinstance(x, str) for x in files_arg)
    ):
        raise ValueError("files must be an array of relative path strings")
    extra_excludes = args.get("exclude")
    if extra_excludes is not None and (
        not isinstance(extra_excludes, list) or not all(isinstance(x, str) for x in extra_excludes)
    ):
        raise ValueError("exclude must be an array of glob strings")
    require_dockerfile = bool(args.get("require_dockerfile", False))
    excludes = (*DEFAULT_EXCLUDES, *extra_excludes) if extra_excludes else DEFAULT_EXCLUDES
    target, ws_root = (
        bridge._workspace.bundle_scope(raw_path)
        if bridge._workspace is not None
        else (raw_path, None)
    )
    return stage_cloud_bundle(
        target,
        workspace_root=ws_root,
        files=files_arg,
        exclude=excludes,
        require_dockerfile=require_dockerfile,
        base_image_layout=args.get("base_image_layout"),
    )


def stage_cloud_bundle_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    return _stage_cloud_bundle_obj(bridge, args).to_public_dict()


def upload_cloud_files_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    from .cloud_uploads import upload_cloud_bundle

    endpoint, cloud_http = active_cloud_endpoint(bridge)
    staged = _stage_cloud_bundle_obj(bridge, args)
    idem = str(args.get("idempotency_key") or "").strip() or None
    receipt, receipt_path = upload_cloud_bundle(
        endpoint,
        staged,
        idempotency_key=idem,
        api_http_client=cloud_http,
    )
    return {
        "uploaded": True,
        "bundle_receipt_id": receipt.receipt_id,
        "receipt_path": str(receipt_path),
        "backend_url": receipt.backend_url,
        "idempotency_key": receipt.idempotency_key,
        "manifest_digest": receipt.manifest_digest,
        "file_count": len(receipt.files),
        "total_bytes": receipt.total_bytes,
        "has_dockerfile": staged.has_dockerfile,
        "reused_count": sum(1 for item in receipt.files if item.reused),
        "input_files": receipt.to_input_files()[:50],
        "input_files_truncated": len(receipt.files) > 50,
        "files": [item.to_dict() for item in receipt.files[:50]],
    }


def list_cloud_files_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    from .cloud_uploads import list_remote_cloud_files

    endpoint, cloud_http = active_cloud_endpoint(bridge)
    limit = int(args["limit"]) if args.get("limit") is not None else 50
    cursor = str(args.get("cursor") or "").strip() or None
    return list_remote_cloud_files(endpoint, limit=limit, cursor=cursor, http_client=cloud_http)


def list_cloud_launch_choices_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    fleet_dir = bridge._hooks.get_fleet_directory()
    if not isinstance(fleet_dir, SynthV1FleetDirectory):
        raise ValueError("list_cloud_launch_choices requires a synth-v1 fleet directory")
    cap_usd = float(args["cap_usd"]) if args.get("cap_usd") is not None else 5.0
    workers = int(args["workers"]) if args.get("workers") is not None else None
    return fleet_dir.get_cloud_launch_choices(
        cap_usd=cap_usd, workers=workers, profile=args.get("profile"),
        wall_time_seconds=args.get("wall_time_seconds"), include_wallet=True,
    )


def resolve_cloud_bundle_input_files(
    fleet_dir: SynthV1FleetDirectory,
    *,
    bundle_receipt_id: Optional[str],
    input_files: Any,
) -> Any:
    if bundle_receipt_id is None:
        return input_files
    if input_files is not None:
        raise ValueError("Specify either input_files or bundle_receipt_id, not both")
    from .cloud_uploads import load_upload_receipt

    if fleet_dir._cloud is None:
        raise HillclimbError("No cloud synth-v1 endpoint configured")
    receipt_obj = load_upload_receipt(bundle_receipt_id)
    active_cloud_url = fleet_dir._cloud.url.rstrip("/")
    if not receipt_obj.backend_url or receipt_obj.backend_url != active_cloud_url:
        raise HillclimbError(
            f"Upload receipt {bundle_receipt_id!r} belongs to {receipt_obj.backend_url!r}, "
            f"not the active Synth Cloud backend {active_cloud_url!r}"
        )
    return receipt_obj.to_input_files()
