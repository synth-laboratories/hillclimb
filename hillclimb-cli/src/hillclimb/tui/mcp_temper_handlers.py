"""Temper Box HTTP and local SQLite handlers for `TuiMcpBridge`."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Optional

import httpx

from ..client import HillclimbError
from ..gateway_observation import (
    _CLIENT_ROUTES_LOCK,
    _ENDPOINT_UNSUPPORTED_ROUTES,
    _client_base_url,
    get_endpoint_unsupported_routes,
)
from ..swarms_server.temper_boxes_store import TemperBoxError
from ..temper.authority import (
    CommitCommitted,
    SqliteTemperBoxRepository,
    TemperBoxAuthority,
    TemperBoxEvaluator,
    TemperBoxStorage,
    TemperBoxTarget,
    canonical_run_id,
    list_local_sqlite_boxes_for_run,
    resolve_temper_box_target,
    resolve_temper_boxes_db_path,
    state_to_snapshot,
)
from ..temper_boxes import (
    FLEET_ROWS_TEMPLATE,
    BoxReceipt,
    OwnerKind,
    TemperBoxState,
    TemperBoxValidationError,
    list_temper_box_templates,
)
from ..tui_model import RunOrigin, RunSummary, TemperBoxSnapshot
from ..tui_sources import source_run_reference
from ..tui_synth_v1 import SynthV1FleetDirectory, SynthV1RunSource

__all__ = [
    "commit_local_temper_box_step",
    "create_temper_box",
    "fleet_box_db_path",
    "format_http_error",
    "http_box_request",
    "list_temper_box_templates_tool",
    "list_temper_boxes_tool",
    "manage_temper_box",
    "read_fleet_temper_boxes",
    "read_local_temper_boxes",
]


def _iso_from_epoch(epoch_s: Optional[float]) -> Optional[str]:
    if epoch_s is None or not math.isfinite(epoch_s):
        return None
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _state_to_snapshot(state: TemperBoxState) -> TemperBoxSnapshot:
    return state_to_snapshot(state, storage="local_tui")


def _mcp_evaluator_label(evaluator: TemperBoxEvaluator) -> str:
    if evaluator is TemperBoxEvaluator.LOCAL_TUI:
        return "tui_client"
    return evaluator.value


def format_http_error(resp: httpx.Response, *, context: str) -> str:
    code, detail = "", resp.text[:240]
    try:
        err = resp.json()
    except ValueError:
        err = None
    if isinstance(err, Mapping):
        code = str(err.get("code") or err.get("error_code") or "").strip()
        parts = [str(err[k]).strip() for k in ("cause", "detail", "title") if err.get(k)]
        if parts:
            detail = " · ".join(dict.fromkeys(parts))
    return f"{code}: {detail}" if code else f"{context} failed ({resp.status_code}): {detail}"


def _extract_box_mutable_fields(args: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    raw_title = args.get("title") if "title" in args else args.get("name")
    if raw_title is not None and str(raw_title).strip():
        out["title"] = str(raw_title).strip()
    for key in ("params", "actions", "cooldown_seconds"):
        if args.get(key) is not None:
            out[key] = args[key]
    if "max_fires" in args:
        out["max_fires"] = args["max_fires"]
    return out


def _box_db_path(bridge: Any) -> Path:
    if bridge._temper_boxes_db is not None:
        return bridge._temper_boxes_db
    canonical_db = resolve_temper_boxes_db_path()
    if canonical_db.is_file():
        return canonical_db
    return Path.home() / ".hillclimb" / "temper_boxes.sqlite"


def fleet_box_db_path(bridge: Any) -> Path:
    """Return the SQLite store holding global `fleet_rows` Temper Fleet definitions."""
    if bridge._temper_boxes_db is not None:
        return bridge._temper_boxes_db
    return resolve_temper_boxes_db_path().with_name("temper_fleet_boxes.db")


def _notify_fleet_boxes_changed(bridge: Any) -> None:
    hook = getattr(bridge._hooks, "on_fleet_temper_boxes_changed", None)
    if callable(hook):
        hook()


def _fleet_box_dicts(bridge: Any) -> list[dict[str, Any]]:
    return [
        {**item, "storage": "local_tui", "evaluated_by": "tui_client"}
        for item in SqliteTemperBoxRepository(fleet_box_db_path(bridge)).list_box_dicts(include_global=True)
        if item.get("template") == FLEET_ROWS_TEMPLATE and item.get("run_id") is None
    ]


def _fleet_runs_safe(bridge: Any) -> tuple[RunSummary, ...]:
    try:
        fleet = bridge._hooks.refresh_fleet()
    except (HillclimbError, ValueError, OSError, httpx.HTTPError):
        return ()
    runs = getattr(fleet, "runs", ()) if fleet is not None else ()
    return tuple(runs)


def _temper_box_store_for_run(
    bridge: Any, run_id: Optional[str], *, require_controls: bool = False
) -> TemperBoxTarget:
    fleet_dir = bridge._hooks.get_fleet_directory()
    active_source = bridge._hooks.get_active_source()
    active_obs = bridge._hooks.get_observation()
    clean = str(run_id).strip() if run_id is not None else ""
    needs_fleet = bool(
        clean
        and ":" not in clean
        and fleet_dir is not None
        and (active_source is None or canonical_run_id(getattr(active_source, "run_id", None)) != canonical_run_id(clean))
        and (active_obs is None or canonical_run_id(active_obs.summary.run_id) != canonical_run_id(clean))
    )
    fleet_runs = _fleet_runs_safe(bridge) if needs_fleet else ()
    return resolve_temper_box_target(
        fleet_dir,
        run_id=clean or None,
        active_obs=active_obs,
        active_source=active_source,
        fleet_runs=fleet_runs,
        db_path=_box_db_path(bridge),
        require_controls=require_controls,
    )


def _notify_local_boxes_mutated(bridge: Any) -> None:
    hook = getattr(bridge._hooks, "on_local_boxes_mutated", None)
    if callable(hook):
        hook()


def _is_cloud_run_target(bridge: Any, run_id: Optional[str]) -> bool:
    """Return True when `run_id` (or active run) belongs to a Cloud Swarms source."""
    active_obs = bridge._hooks.get_observation()
    active_src = bridge._hooks.get_active_source()
    if run_id is None:
        if active_src is not None and getattr(active_src, "origin", None) is RunOrigin.CLOUD_SWARMS:
            return True
        return active_obs is not None and active_obs.summary.origin is RunOrigin.CLOUD_SWARMS
    if active_obs is not None and (
        active_obs.summary.run_id == run_id or active_obs.summary.run_reference == run_id
    ):
        return active_obs.summary.origin is RunOrigin.CLOUD_SWARMS
    if active_src is not None and getattr(active_src, "run_id", None) == run_id:
        return getattr(active_src, "origin", None) is RunOrigin.CLOUD_SWARMS
    fleet_dir = bridge._hooks.get_fleet_directory()
    if fleet_dir is not None:
        try:
            fleet = bridge._hooks.refresh_fleet()
        except (HillclimbError, OSError, ValueError):
            fleet = None
        if fleet is not None:
            for item in getattr(fleet, "runs", ()):
                if item.run_id == run_id or item.run_reference == run_id:
                    return item.origin is RunOrigin.CLOUD_SWARMS
    return False


def _resolve_box_store_target(
    bridge: Any, *, run_id: Optional[str] = None
) -> tuple[Optional[httpx.Client], bool]:
    if _is_cloud_run_target(bridge, run_id):
        return None, False
    fleet_dir = bridge._hooks.get_fleet_directory()
    if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._local is not None:
        if fleet_dir._local_http is not None:
            return fleet_dir._local_http, False
        ep = fleet_dir._local
        return httpx.Client(base_url=ep.url.rstrip("/"), headers=ep.headers(), timeout=ep.timeout_seconds), True
    src = bridge._hooks.get_active_source()
    if isinstance(src, SynthV1RunSource) and src.origin is not RunOrigin.CLOUD_SWARMS:
        return src._http, False
    return None, False


def _local_box_http_target(bridge: Any) -> tuple[Optional[httpx.Client], bool]:
    return _resolve_box_store_target(bridge)


def _overlay_live_box_liveness(bridge: Any, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach live `last_evaluated_at` / `last_sample` from active observation onto box dicts."""
    obs = bridge._hooks.get_observation()
    live_by_id = {b.box_id: b for b in obs.temper_boxes} if obs is not None else {}
    enriched: list[dict[str, Any]] = []
    for raw in items:
        item = dict(raw)
        bid = str(item.get("box_id") or item.get("id") or "")
        live = live_by_id.get(bid)
        if live is not None:
            if item.get("last_evaluated_at") is None and live.last_evaluated_at is not None:
                item["last_evaluated_at"] = live.last_evaluated_at
            if item.get("last_sample") is None and live.last_sample is not None:
                item["last_sample"] = live.last_sample
            if item.get("last_sample_at_epoch_s") is None and live.last_sample_at_epoch_s is not None:
                item["last_sample_at_epoch_s"] = live.last_sample_at_epoch_s
        item.setdefault("last_evaluated_at", None)
        item.setdefault("last_sample", None)
        enriched.append(item)
    return enriched


def _resolve_box_unsupported_routes(
    bridge: Any,
    client: Optional[httpx.Client],
    *,
    source: SynthV1RunSource | None = None,
) -> Optional[set[str]]:
    if source is not None:
        return source._unsupported_routes_for_endpoint()
    fleet_dir = bridge._hooks.get_fleet_directory()
    if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._local is not None:
        return get_endpoint_unsupported_routes(
            fleet_dir._local.url, registry=fleet_dir._unsupported_routes_cache
        )
    active_src = bridge._hooks.get_active_source()
    if isinstance(active_src, SynthV1RunSource) and active_src.origin is not RunOrigin.CLOUD_SWARMS:
        return active_src._unsupported_routes_for_endpoint()
    if client is not None:
        base_url = _client_base_url(client)
        if base_url:
            return get_endpoint_unsupported_routes(base_url, registry=_ENDPOINT_UNSUPPORTED_ROUTES)
    return None


def http_box_request(
    bridge: Any,
    method: str,
    path: str,
    *,
    params: Optional[Mapping[str, Any]] = None,
    json_body: Optional[Mapping[str, Any]] = None,
    source: SynthV1RunSource | None = None,
    target_run_id: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    client, owns = (
        (source._http, False)
        if source is not None
        else _resolve_box_store_target(bridge, run_id=target_run_id)
    )
    if client is None or (not hasattr(client, "request") and not hasattr(client, method.lower())):
        return None
    is_temper_boxes_route = path.startswith("/v1/temper-boxes")
    unsupported_routes = (
        _resolve_box_unsupported_routes(bridge, client, source=source)
        if is_temper_boxes_route
        else None
    )
    if unsupported_routes is not None:
        with _CLIENT_ROUTES_LOCK:
            if "temper_boxes" in unsupported_routes:
                if owns:
                    client.close()
                return None
    try:
        kwargs = {k: dict(v) for k, v in (("params", params), ("json", json_body)) if v is not None}
        resp: httpx.Response = (
            client.request(method.upper(), path, **kwargs)
            if hasattr(client, "request")
            else getattr(client, method.lower())(path, **kwargs)
        )
    except httpx.HTTPError as exc:
        raise HillclimbError(f"{method.upper()} {path}: {exc}") from exc
    finally:
        if owns:
            client.close()
    if resp.status_code == 404:
        try:
            err_doc = resp.json()
        except ValueError:
            err_doc = None
        if isinstance(err_doc, Mapping):
            code = (
                str(err_doc.get("code") or err_doc.get("error_code") or err_doc.get("type") or "")
                .rsplit(":", 1)[-1]
                .strip()
                .lower()
            )
            detail = str(err_doc.get("detail") or err_doc.get("message") or "").strip()
            if code == "route_not_found":
                if unsupported_routes is not None:
                    with _CLIENT_ROUTES_LOCK:
                        unsupported_routes.add("temper_boxes")
                return None
            if code == "temper_box_not_found":
                raise ValueError(format_http_error(resp, context=f"{method} {path}"))
            if code == "run_not_found" or "run not found" in detail.lower():
                raise HillclimbError(format_http_error(resp, context=f"{method} {path}"))
            if code and code != "not_found":
                raise HillclimbError(format_http_error(resp, context=f"{method} {path}"))
            if detail and detail != "Not Found":
                raise HillclimbError(format_http_error(resp, context=f"{method} {path}"))
        if unsupported_routes is not None:
            with _CLIENT_ROUTES_LOCK:
                unsupported_routes.add("temper_boxes")
        return None
    if resp.status_code >= 400:
        raise ValueError(format_http_error(resp, context=f"{method} {path}"))
    parsed = resp.json()
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def read_local_temper_boxes(bridge: Any, run_id: Optional[str]) -> tuple[TemperBoxSnapshot, ...]:
    """Read run Temper Boxes from the local SQLite store, excluding fleet definitions."""
    return tuple(
        box
        for box in list_local_sqlite_boxes_for_run(run_id, db_path=_box_db_path(bridge), include_global=True)
        if box.template != FLEET_ROWS_TEMPLATE
    )


def read_fleet_temper_boxes(bridge: Any) -> tuple[TemperBoxSnapshot, ...]:
    """Read global fleet definitions from the TUI's Temper store in creation order."""
    repository = SqliteTemperBoxRepository(fleet_box_db_path(bridge))
    return tuple(
        box
        for box in repository.list_boxes(include_global=True)
        if box.template == FLEET_ROWS_TEMPLATE and box.run_id is None
    )


def commit_local_temper_box_step(
    bridge: Any, next_box: TemperBoxState, receipt: Optional[BoxReceipt]
) -> Optional[TemperBoxSnapshot]:
    """Persist a stepped box transition into the local SQLite store when present."""
    res = TemperBoxAuthority(db_path=_box_db_path(bridge)).commit_step(next_box, receipt=receipt)
    return res.snapshot if isinstance(res, CommitCommitted) else None


def list_temper_box_templates_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    cat = str(args.get("category") or "all").strip().lower()
    db_path = _box_db_path(bridge)
    tpl_target = resolve_temper_box_target(bridge._hooks.get_fleet_directory(), run_id=None, db_path=db_path)
    try:
        tpls = TemperBoxAuthority(db_path=db_path).list_templates(tpl_target)
    finally:
        tpl_target.close()
    tpls = [t for t in tpls if t.get("name") != FLEET_ROWS_TEMPLATE]
    tpls += [t for t in list_temper_box_templates() if t["name"] == FLEET_ROWS_TEMPLATE]
    if cat in {"watcher", "panel"}:
        tpls = [t for t in tpls if t.get("category") == cat]
    elif cat != "all":
        raise ValueError(f"unsupported template category: {cat!r}")
    return {"count": len(tpls), "templates": tpls}


def list_temper_boxes_tool(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    scope = str(args.get("scope") or "").strip().lower()
    raw_rid = str(args.get("run_id") or "").strip() or None
    if raw_rid is None and scope == "active_run":
        obs = bridge._hooks.get_observation()
        if obs is not None:
            raw_rid = obs.summary.run_reference
        elif (active := bridge._hooks.get_active_source()) is not None:
            raw_rid = source_run_reference(active)

    db_path = _box_db_path(bridge)
    if scope == "fleet":
        if raw_rid is not None:
            raise ValueError("scope='fleet' cannot specify run_id")
        items = _fleet_box_dicts(bridge)
        return {"count": len(items), "items": items}
    authority = TemperBoxAuthority(db_path=db_path)
    if raw_rid is not None:
        target = _temper_box_store_for_run(bridge, raw_rid)
        try:
            rows, used_local = authority.list_box_dicts(target, run_id=raw_rid)
        finally:
            target.close()
    else:
        fleet_runs = _fleet_runs_safe(bridge)
        cloud_run_ids = frozenset(r.run_id for r in fleet_runs if r.origin is RunOrigin.CLOUD_SWARMS)
        target = resolve_temper_box_target(
            bridge._hooks.get_fleet_directory(),
            run_id=None,
            db_path=db_path,
        )
        try:
            rows, used_local = authority.list_box_dicts(target, run_id=None, cloud_run_ids=cloud_run_ids)
        finally:
            target.close()

    if used_local:
        bridge._used_local_box_store = True
    merged = [
        {**item, "storage": storage.value, "evaluated_by": _mcp_evaluator_label(evaluated_by)}
        for item, storage, evaluated_by in rows
    ]
    if raw_rid is None and fleet_box_db_path(bridge) != db_path:
        merged.extend(_fleet_box_dicts(bridge))
    enriched = _overlay_live_box_liveness(bridge, merged)
    return {"count": len(enriched), "items": enriched}


def create_temper_box(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    template = str(args.get("template") or "").strip()
    if not template:
        raise ValueError("create_temper_box requires template")
    obs = bridge._hooks.get_observation()
    raw_rid = args.get("run_id")
    is_fleet = template == FLEET_ROWS_TEMPLATE
    if is_fleet:
        if raw_rid is not None and str(raw_rid).strip():
            raise ValueError("fleet_rows applies to the fleet and cannot specify run_id")
        run_id = None
    elif raw_rid is None:
        if obs is not None:
            run_id = obs.summary.run_reference
        elif (active_src := bridge._hooks.get_active_source()) is not None:
            run_id = source_run_reference(active_src)
        else:
            run_id = None
    else:
        run_id = str(raw_rid).strip() or None
    fields = _extract_box_mutable_fields(args)
    target = (
        resolve_temper_box_target(None, db_path=fleet_box_db_path(bridge))
        if is_fleet
        else _temper_box_store_for_run(bridge, run_id, require_controls=True)
    )
    authority = TemperBoxAuthority(db_path=target.db_path)
    try:
        created, storage, evaluated_by = authority.create_box(
            target,
            template,
            owner_kind=OwnerKind.PI_AGENT,
            owner_id="pi",
            actor_kind=OwnerKind.PI_AGENT,
            actor_id="pi",
            **fields,
        )
    except (TemperBoxError, TemperBoxValidationError) as exc:
        raise ValueError(str(exc)) from exc
    finally:
        target.close()
    if storage is TemperBoxStorage.LOCAL_TUI:
        bridge._used_local_box_store = True
        _notify_local_boxes_mutated(bridge)
    if is_fleet:
        _notify_fleet_boxes_changed(bridge)
    return {**created, "storage": storage.value, "evaluated_by": _mcp_evaluator_label(evaluated_by)}


def manage_temper_box(bridge: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    box_id = str(args.get("box_id") or "").strip()
    if not box_id:
        raise ValueError("manage_temper_box requires non-empty box_id")
    expected_rev = args.get("expected_revision")
    if isinstance(expected_rev, bool) or not isinstance(expected_rev, int) or expected_rev < 1:
        raise ValueError(f"expected_revision must be an int >= 1, got {expected_rev!r}")
    action = str(args.get("action") or "").strip().lower()
    if action not in {"edit", "pause", "resume", "reset", "delete"}:
        raise ValueError(f"unsupported manage_temper_box action: {action!r}")

    db_path = _box_db_path(bridge)
    existing_local = SqliteTemperBoxRepository(db_path).get_box(box_id)
    fleet_db_path = fleet_box_db_path(bridge)
    fleet_box = (
        existing_local if fleet_db_path == db_path
        else SqliteTemperBoxRepository(fleet_db_path).get_box(box_id)
    )
    is_fleet = fleet_box is not None and fleet_box.template == FLEET_ROWS_TEMPLATE
    explicit_rid = str(args.get("run_id") or "").strip() or None
    if is_fleet and explicit_rid is not None:
        raise ValueError("fleet_rows applies to the fleet and cannot specify run_id")
    owning_rid = explicit_rid
    if owning_rid is None and existing_local is not None and existing_local.run_id:
        owning_rid = existing_local.run_id
    if owning_rid is None and (obs := bridge._hooks.get_observation()) is not None:
        matched_snap = next((b for b in obs.temper_boxes if b.box_id == box_id), None)
        if matched_snap is not None and matched_snap.run_id:
            owning_rid = (
                obs.summary.run_reference
                if canonical_run_id(matched_snap.run_id) == obs.summary.run_id
                else matched_snap.run_id
            )

    target = (
        resolve_temper_box_target(None, db_path=fleet_db_path)
        if is_fleet
        else _temper_box_store_for_run(bridge, owning_rid, require_controls=True)
    )
    authority = TemperBoxAuthority(db_path=target.db_path)
    prefer_local = is_fleet or existing_local is not None
    try:
        if action == "delete":
            result, storage, evaluated_by = authority.delete_box(
                target,
                box_id,
                expected_revision=expected_rev,
                actor_kind=OwnerKind.PI_AGENT,
                actor_id="pi",
                prefer_local=prefer_local,
            )
        elif action == "reset":
            result, storage, evaluated_by = authority.update_box(
                target,
                box_id,
                expected_revision=expected_rev,
                actor_kind=OwnerKind.PI_AGENT,
                actor_id="pi",
                reset=True,
                prefer_local=prefer_local,
            )
        elif action in {"pause", "resume"}:
            result, storage, evaluated_by = authority.update_box(
                target,
                box_id,
                expected_revision=expected_rev,
                actor_kind=OwnerKind.PI_AGENT,
                actor_id="pi",
                phase="paused" if action == "pause" else "armed",
                prefer_local=prefer_local,
            )
        else:
            result, storage, evaluated_by = authority.update_box(
                target,
                box_id,
                expected_revision=expected_rev,
                actor_kind=OwnerKind.PI_AGENT,
                actor_id="pi",
                prefer_local=prefer_local,
                **_extract_box_mutable_fields(args),
            )
    except (TemperBoxError, TemperBoxValidationError) as exc:
        raise ValueError(str(exc)) from exc
    finally:
        target.close()
    if storage is TemperBoxStorage.LOCAL_TUI:
        bridge._used_local_box_store = True
        _notify_local_boxes_mutated(bridge)
    if is_fleet:
        _notify_fleet_boxes_changed(bridge)
    return {**result, "storage": storage.value, "evaluated_by": _mcp_evaluator_label(evaluated_by)}
