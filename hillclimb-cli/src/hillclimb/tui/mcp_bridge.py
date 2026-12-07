"""In-process MCP JSON-RPC 2.0 tool bridge for the Hillclimb TUI Agent Session.

Exposes **server state/controls** (list/inspect/launch/pause/resume/cancel/steer/cap runs,
algorithm catalog, outputs paging, research log analysis, multi-run comparison, Temper Boxes)
and **client TUI controls** (switch active run, open/expand panels, filter fleet, skills, HTML export)
behind a single versioned MCP `tools/list` + `tools/call` interface.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
from threading import Event
import time  # noqa: F401
from typing import Any, Optional

import httpx

from .. import bench, launcher  # noqa: F401
from ..client import HillclimbError
from ..diagnostics_log import format_diagnostic_fields
from ..gateway_observation import ObservationRateLimit
from ..launcher import OptimizerType
from ..panel_streams.operator import STREAM_PANEL_TOOL_NAMES, STREAM_PANEL_TOOLS, StreamPanelOperator
from ..temper.authority import (
    canonical_run_id_set,
    list_local_sqlite_boxes_for_run,
    merge_temper_box_snapshots,
)
from ..temper_boxes import BoxReceipt, TemperBoxState
from ..tui_model import QualifiedRunId, RunObservation, RunSummary, TemperBoxSnapshot
from ..tui_sources import (
    MultiSourceFleetManager, find_fleet_run, observe_run_source, source_run_reference,
)
from ..tui_synth_v1 import SynthV1RunSource
from .approval_modal import ApprovalDecision, ApprovalRequest
from .harness_tools import HARNESS_COMMAND_SPEC, parse_harness_exec_args, run_harness_command
from .layout_state import LAYOUT_TOOL_NAMES, LAYOUT_TOOL_SPECS, panel_toggle_spec
from .mcp_backend_handlers import (
    connect_provider,
    list_cloud_backends,
    list_cloud_files_tool,
    list_cloud_launch_choices_tool,
    resolve_upload_destination,
    set_cloud_backend,
    stage_cloud_bundle_tool,
    upload_cloud_files_tool,
)
from .mcp_bridge_launch import launch_run_tool
from .mcp_temper_handlers import (
    _box_db_path,
    commit_local_temper_box_step,
    create_temper_box,
    fleet_box_db_path,
    http_box_request,
    list_temper_box_templates_tool,
    list_temper_boxes_tool,
    manage_temper_box,
    read_fleet_temper_boxes,
    read_local_temper_boxes,
)
from .mcp_tool_specs import (
    CAPTURE_PANELS,
    MUTATING_TOOLS,
    PANEL_CHOICES,
    build_cloud_backend_tool_specs,
    build_tool_specs,
    tool_spec,
)
from .mcp_tools_extended import (
    DEFAULT_OUTPUT_PAGE_CHARS, DEFAULT_RESEARCH_LOG_LIMIT,
    list_algorithms_catalog, list_run_outputs,
    read_run_output_paginated, read_run_research_log,
)
from .mcp_view_handlers import (
    capture_panel_tool,
    format_inspect_run_payload,
    list_tasks_tool,
    open_evidence_tool,
    tool_compare_runs,
    tool_control_or_steer,
)
from .pi_mode import export_live_html_dashboard
from .run_log_tools import RUN_LOG_TOOL_NAMES, RUN_LOG_TOOL_SPECS, call_run_log_tool
from .skills_loader import OperatorSkillRegistry
from .stream_runtime import _canonical_box_run_id
from .task_readiness import TaskWorkspaceNotRunnableError, validate_task_workspace
from .workspace_tools import FILE_TOOL_SPECS, WorkspaceFiles, WorkspaceGrant

__all__ = [
    "TaskWorkspaceNotRunnableError",
    "TuiClientHooks",
    "TuiMcpBridge",
    "_build_tool_specs",
    "_canonical_box_run_id",
    "read_local_temper_box_snapshots",
    "validate_task_workspace",
]


def read_local_temper_box_snapshots(
    db_path: Path, run_id: str | None, *, include_global: bool,
) -> tuple[TemperBoxSnapshot, ...]:
    return list_local_sqlite_boxes_for_run(run_id, db_path=db_path, include_global=include_global)

_build_tool_specs = build_tool_specs
_PANEL_CHOICES = PANEL_CHOICES
_CAPTURE_PANELS = CAPTURE_PANELS
_MUTATING_TOOLS = MUTATING_TOOLS
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TuiClientHooks:
    """Authoritative callbacks connecting the MCP bridge to live TUI client state."""

    get_fleet_directory: Callable[[], Any]
    get_active_source: Callable[[], Any]
    get_observation: Callable[[], Optional[RunObservation]]
    get_client_state: Callable[[], dict[str, Any]]
    switch_to_run_id: Callable[[str], dict[str, Any]]
    open_panel: Callable[[str], dict[str, Any]]
    set_filter: Callable[[Optional[OptimizerType]], dict[str, Any]]
    refresh_fleet: Callable[[], Any]
    open_panel_options: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    open_evidence: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    list_panels: Optional[Callable[[], dict[str, Any]]] = None
    close_panel: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    focus_panel: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    get_rendered_panels: Optional[Callable[[], dict[str, Any]]] = None
    get_layout: Optional[Callable[[], dict[str, Any]]] = None
    set_layout: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    manage_layout_preset: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    manage_pinned_cards: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    on_run_launched: Optional[Callable[[RunSummary], None]] = None
    on_fleet_temper_boxes_changed: Optional[Callable[[], None]] = None
    reload_temper_panel: Optional[Callable[[], dict[str, Any]]] = None
    stream_panel_operator: StreamPanelOperator | None = None
    request_approval: Optional[Callable[[str, str], bool]] = None
    request_approval_full: Optional[Callable[[ApprovalRequest], ApprovalDecision]] = None
    approval_mode: Optional[Callable[[], str]] = None
    request_exit: Optional[Callable[[], dict[str, Any]]] = None
    list_cloud_backends: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    set_cloud_backend: Optional[Callable[[Mapping[str, Any]], dict[str, Any]]] = None
    apply_observation: Optional[Callable[[RunObservation], bool]] = None
    on_local_boxes_mutated: Optional[Callable[[], None]] = None


class TuiMcpBridge:
    """MCP JSON-RPC 2.0 server/client tool dispatcher for the embedded Pi agent."""

    def __init__(
        self, hooks: TuiClientHooks, *, skill_registry: Optional[OperatorSkillRegistry] = None, temper_boxes_db: Optional[Path] = None,
        workspace: Optional[Path] = None, dev_mode: bool = False,
    ) -> None:
        self._hooks = hooks
        self._request_exit = getattr(hooks, "request_exit", None)
        self._skill_registry = skill_registry or OperatorSkillRegistry()
        self._temper_boxes_db = temper_boxes_db
        self._used_local_box_store = False
        self._workspace = WorkspaceFiles(workspace) if workspace is not None else None
        self._file_tool_names = frozenset(spec[0] for spec in FILE_TOOL_SPECS) if self._workspace else frozenset()
        self._file_tools = tuple(tool_spec(*spec) for spec in FILE_TOOL_SPECS) if self._workspace else ()
        self._workspace_access_tools = (
            (
                tool_spec(*HARNESS_COMMAND_SPEC),
                tool_spec(
                    "request_workspace_access",
                    "Request session-only read and Cloud bundle access to a specific existing directory. "
                    "Use this when a registered task is outside the current workspace.",
                    {"path": {"type": "string"}, "reason": {"type": "string", "maxLength": 500}},
                    ("path", "reason"),
                ),
            )
            if self._workspace is not None
            else ()
        )
        self._exit_tools = (
            (tool_spec("exit_tui", "When the user asks to exit, detach from the TUI after this turn and save the session. Active runs continue.", {}),)
            if self._request_exit is not None else ()
        )
        self._cloud_backend_tools = build_cloud_backend_tool_specs()
        self._dev_mode = bool(dev_mode)
        self._tools: tuple[dict[str, Any], ...] = ()
        self._tool_names: frozenset[str] = frozenset()
        self._rebuild_tools()

    def _rebuild_tools(self) -> None:
        stream_tools = (
            tuple(tool_spec(*spec) for spec in STREAM_PANEL_TOOLS)
            if getattr(self._hooks, "stream_panel_operator", None) is not None else ()
        )
        reload_tools = (
            (tool_spec(
                "reload_temper_panel",
                "Load the bundled Temper Fleet Python renderer from disk in dev mode. "
                "Return the available columns after reloading the running panel.",
                {},
            ),)
            if self._dev_mode and self._hooks.reload_temper_panel is not None else ()
        )
        self._tools = (
            *LAYOUT_TOOL_SPECS,
            *self._exit_tools,
            *build_tool_specs(),
            *reload_tools,
            *stream_tools,
            *self._cloud_backend_tools,
            *RUN_LOG_TOOL_SPECS,
            *self._file_tools,
            *self._workspace_access_tools,
        )
        self._tool_names = frozenset(tool["name"] for tool in self._tools)

    def list_workspace_grants(self) -> tuple[WorkspaceGrant, ...]:
        """Return active session-scoped external folder grants sorted by canonical path."""
        if self._workspace is None:
            return ()
        return self._workspace.list_read_grants()

    def revoke_workspace_grant(self, path: Path | str) -> bool:
        """Revoke one session-scoped external folder grant by path."""
        if self._workspace is None:
            return False
        return self._workspace.revoke_read_access(path)

    def clear_workspace_grants(self, *, auto_only: bool = False) -> tuple[WorkspaceGrant, ...]:
        """Clear session-scoped external folder grants (all or `yolo_auto` only)."""
        if self._workspace is None:
            return ()
        return self._workspace.clear_read_grants(auto_only=auto_only)

    @property
    def dev_mode(self) -> bool:
        """Whether developer mode is enabled."""
        return self._dev_mode

    def set_dev_mode(self, enabled: bool) -> None:
        """Toggle developer mode tools dynamically for subsequent agent turns."""
        self._dev_mode = bool(enabled)
        self._rebuild_tools()

    @property
    def skill_registry(self) -> OperatorSkillRegistry:
        """Operator skill registry mounted on this MCP bridge."""
        return self._skill_registry

    def mcp_tools_list(self) -> list[dict[str, Any]]:
        """Return MCP `tools/list` tool descriptors."""
        return [dict(t) for t in self._tools]

    def openai_tools_list(self) -> list[dict[str, Any]]:
        """Project MCP tool descriptors into OpenAI-compatible function-calling format."""
        return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}} for t in self._tools]

    def handle_jsonrpc(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Handle one MCP JSON-RPC 2.0 request (`initialize`, `tools/list`, `tools/call`)."""
        req_id = request.get("id")
        method = str(request.get("method") or "")
        params = request.get("params") if isinstance(request.get("params"), Mapping) else {}
        try:
            if method == "initialize":
                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {"protocolVersion": "2024-11-05", "serverInfo": {"name": "hillclimb-tui-mcp", "version": "1.0.0"}, "capabilities": {"tools": {}}},
                }
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.mcp_tools_list()}}
            if method == "tools/call":
                raw_args = params.get("arguments")
                out = self.call_tool(str(params.get("name") or ""), dict(raw_args) if isinstance(raw_args, Mapping) else {})
                return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": str(out)}], "structuredContent": out, "isError": False}}
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}

    def _box_db_path(self) -> Path:
        return _box_db_path(self)

    def _fleet_box_db_path(self) -> Path:
        return fleet_box_db_path(self)

    def read_local_temper_boxes(self, run_id: Optional[str]) -> tuple[TemperBoxSnapshot, ...]:
        """Read run Temper Boxes from the local SQLite store only if it already exists."""
        return read_local_temper_boxes(self, run_id)

    def read_fleet_temper_boxes(self) -> tuple[TemperBoxSnapshot, ...]:
        """Read global fleet definitions from the TUI's Temper store in creation order."""
        return read_fleet_temper_boxes(self)

    def _merged_observation_boxes(self, obs: RunObservation) -> tuple[TemperBoxSnapshot, ...]:
        local_snaps = self.read_local_temper_boxes(obs.summary.run_reference)
        return merge_temper_box_snapshots(
            obs.temper_boxes,
            local_snaps,
            canonical_run_ids=canonical_run_id_set(obs),
        )

    def commit_local_temper_box_step(
        self, next_box: TemperBoxState, receipt: Optional[BoxReceipt]
    ) -> Optional[TemperBoxSnapshot]:
        """Persist a stepped box transition into the local SQLite store when present."""
        return commit_local_temper_box_step(self, next_box, receipt)

    def _http_box_request(
        self, method: str, path: str, *, params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None, source: SynthV1RunSource | None = None,
    ) -> Optional[dict[str, Any]]:
        return http_box_request(self, method, path, params=params, json_body=json_body, source=source)

    def _resolve_target_source(self, run_id: Optional[str]) -> tuple[Any, bool]:
        if not run_id:
            src = self._hooks.get_active_source()
            if src is None:
                raise ValueError("no active run selected")
            return src, False
        active = self._hooks.get_active_source()
        fleet_dir = self._hooks.get_fleet_directory()
        if active is not None:
            reference = source_run_reference(active)
            if reference == run_id:
                return active, False
        if isinstance(fleet_dir, MultiSourceFleetManager) and ":" in run_id:
            return fleet_dir.open_qualified_run(QualifiedRunId.parse(run_id)), True
        if fleet_dir is not None:
            item = find_fleet_run(self._hooks.refresh_fleet().runs, run_id)
            if item is not None:
                if active is not None and source_run_reference(active) == item.run_reference:
                    return active, False
                return fleet_dir.open_source(item), True
        raise ValueError(f"run not found in fleet: {run_id!r}")

    def _observe_with_cached_fallback(
        self,
        src: Any,
        *,
        should_close: bool,
        fallback_obs: Optional[RunObservation],
        force: bool,
        source_label: str,
    ) -> tuple[Any, bool, RunObservation]:
        try:
            obs = observe_run_source(src, force=force)
        except (HillclimbError, ObservationRateLimit, httpx.HTTPError, OSError, ValueError) as exc:
            if fallback_obs is not None:
                endpoint = getattr(getattr(src, "endpoint", None), "url", None)
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "mcp.inspect_live_fallback",
                            run_id=fallback_obs.summary.run_id,
                            endpoint=str(endpoint).rstrip("/") if endpoint else None,
                            origin=fallback_obs.summary.origin.value,
                            source=source_label,
                            code=type(exc).__name__,
                            reason=(
                                f"live observation refresh failed; falling back to cached observation: {exc}"
                            ),
                        )
                    )
                return src, should_close, fallback_obs
            if should_close and src is not None:
                src.close()
            raise
        except Exception:
            if should_close and src is not None:
                src.close()
            raise
        return src, should_close, obs

    def _resolve_obs_and_source(
        self, run_id: Optional[str], *, force_refresh: bool = False
    ) -> tuple[Any, bool, RunObservation]:
        clean = str(run_id or "").strip() or None
        active_obs = self._hooks.get_observation()
        active_src = self._hooks.get_active_source()
        if clean is None:
            if force_refresh and active_src is not None:
                return self._observe_with_cached_fallback(
                    active_src,
                    should_close=False,
                    fallback_obs=active_obs,
                    force=True,
                    source_label="active_source",
                )
            if active_obs is None:
                raise ValueError("no active run observed")
            return active_src, False, active_obs
        if self._hooks.get_fleet_directory() is None and active_obs is not None:
            if active_obs.summary.run_id == clean or active_obs.summary.run_id.endswith(clean):
                if force_refresh and active_src is not None:
                    return self._observe_with_cached_fallback(
                        active_src,
                        should_close=False,
                        fallback_obs=active_obs,
                        force=True,
                        source_label="active_source",
                    )
                return active_src, False, active_obs
        src, should_close = self._resolve_target_source(clean)
        matching_active = (
            active_obs
            if (
                force_refresh
                and active_obs is not None
                and active_obs.summary.run_id == getattr(src, "run_id", None)
            )
            else None
        )
        return self._observe_with_cached_fallback(
            src,
            should_close=should_close,
            fallback_obs=matching_active,
            force=force_refresh,
            source_label="target_source",
        )

    def _inspect_run(self, args: Mapping[str, Any]) -> dict[str, Any]:
        req_id = str(args.get("run_id") or "").strip() or None
        resource_kind = str(args.get("resource_kind") or "").strip() or None
        resource_after = str(args.get("resource_after") or "").strip() or None
        src, should_close, obs = self._resolve_obs_and_source(req_id, force_refresh=True)
        try:
            if resource_kind is not None:
                if not isinstance(src, SynthV1RunSource):
                    raise ValueError("resource_kind pagination requires a synth-v1 run source")
                obs = src.observe_resource_page(obs, resource_kind, resource_after=resource_after)
            if self._hooks.apply_observation is not None:
                active_obs = self._hooks.get_observation()
                if (
                    active_obs is None
                    or active_obs.summary.qualified_run_id == obs.summary.qualified_run_id
                ):
                    self._hooks.apply_observation(obs)
            boxes = self._merged_observation_boxes(obs)
            return format_inspect_run_payload(
                obs,
                boxes,
                include_merge_trace=bool(args.get("include_merge_trace")),
            )
        finally:
            if should_close and src is not None:
                src.close()

    def _list_tasks(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return list_tasks_tool(args)

    def _launch_run(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return launch_run_tool(self, args)

    def _create_temper_box(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return create_temper_box(self, args)

    def _manage_temper_box(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return manage_temper_box(self, args)

    def _tool_control_or_steer(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        return tool_control_or_steer(self, name, args)

    def _tool_compare_runs(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return tool_compare_runs(self, args)

    def _capture_panel(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return capture_panel_tool(self, args)

    def _tool_open_evidence(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return open_evidence_tool(self, args)

    def _request_user_approval(self, request: ApprovalRequest) -> Optional[ApprovalDecision]:
        if self._hooks.request_approval_full is not None:
            return self._hooks.request_approval_full(request)
        if self._hooks.request_approval is not None:
            approved = bool(self._hooks.request_approval(request.title, request.body))
            return ApprovalDecision(approved=approved, choice="approve" if approved else "deny")
        return None

    def _request_workspace_access(self, args: Mapping[str, Any]) -> dict[str, Any]:
        workspace = self._workspace
        assert workspace is not None
        reason = args.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
            raise ValueError("reason must contain 1 to 500 characters")
        raw_path = args.get("path")
        path = workspace.request_directory(raw_path)
        if not workspace.has_read_access(path):
            mode = self._hooks.approval_mode() if self._hooks.approval_mode else None
            auto_grant = mode == "yolo" and workspace.can_auto_grant(raw_path, path)
            if not auto_grant:
                decision = self._request_user_approval(
                    ApprovalRequest(
                        title="Allow folder access?",
                        body=f"{str(path)!r}\n\n{reason.strip()}\n\nRead and Cloud bundle access for this session",
                        scope_key=f"workspace-access:{path}",
                    )
                )
                if decision is None or not decision.approved:
                    return {"granted": False, "path": str(path)}
            workspace.grant_read_access(
                path,
                access="read_and_bundle",
                source="yolo_auto" if auto_grant else "operator_approved",
            )
        return {
            "granted": True,
            "path": str(path),
            "access": "read_and_bundle",
            "duration": "session",
        }

    def _run_harness_command(self, args: Mapping[str, Any], cancel_event: Event | None) -> dict[str, Any]:
        workspace = self._workspace
        assert workspace is not None
        argv, timeout, network = parse_harness_exec_args(args)
        cwd = workspace.resolve(args.get("cwd", "."), allow_grants=True)
        if not cwd.is_dir():
            raise ValueError("cwd must name an existing directory")
        if self._hooks.approval_mode is None or self._hooks.approval_mode() != "yolo":
            decision = self._request_user_approval(ApprovalRequest(
                title="Run coding harness command?",
                body=f"{str(cwd)!r}\nNetwork {'on' if network else 'off'}\n\n"
                     f"{json.dumps(argv, ensure_ascii=False)[:600]}",
                scope_key="tool:harness_exec",
            ))
            if decision is None or not decision.approved:
                raise ValueError("Permission denied for harness_exec")
        return run_harness_command(
            argv, cwd=cwd, workspace=workspace.root, network=network, timeout_seconds=timeout,
            cancel=cancel_event,
        )

    def _build_tool_approval_request(self, name: str, args: Mapping[str, Any], *, mode: str) -> ApprovalRequest:
        if name == "upload_cloud_files":
            backend_name, backend_url = resolve_upload_destination(self)
            destination = (
                f"{backend_name} ({backend_url})"
                if backend_name and backend_url
                else (backend_url or backend_name or "unconfigured")
            )
            path_text = str(args.get("path") or "")[:500]
            detail = f"{name}\nPath: {path_text}\nDestination: {destination}"
            scope_key = f"tool:upload_cloud_files:{backend_url}" if backend_url else "tool:upload_cloud_files"
        elif name == "reload_temper_panel":
            detail = "Load and execute the bundled Temper Fleet renderer from disk in this TUI."
            scope_key = f"tool:{name}"
        else:
            target = args.get("path") or args.get("run_id") or args.get("box_id")
            detail = f"{name}\n{str(target)[:500]}" if target else name
            scope_key = f"tool:{name}"
        return ApprovalRequest(
            title=f"Approve {name}",
            body=detail,
            scope_key=scope_key,
            allow_always=mode == "manual",
        )

    def call_tool(
        self, name: str, args: Mapping[str, Any], *, cancel_event: Event | None = None,
    ) -> dict[str, Any]:
        """Execute one MCP tool deterministically and return a structured receipt dict."""
        if name not in self._tool_names:
            raise ValueError(f"unknown MCP tool: {name!r}")
        if name == "reload_temper_panel" and args:
            raise ValueError("reload_temper_panel takes no arguments")
        if name == "request_workspace_access":
            return self._request_workspace_access(args)
        if name == "harness_exec":
            return self._run_harness_command(args, cancel_event)
        if self._workspace is not None and name in self._file_tool_names:
            self._workspace.resolve(
                args.get("path"),
                allow_read_captures=(name == "read_file"),
                allow_grants=name in {"read_file", "list_directory"},
            )
        if self._workspace is not None and name in {"stage_cloud_bundle", "upload_cloud_files"}:
            raw_bundle_path = str(args.get("path") or "").strip()
            if not raw_bundle_path:
                raise ValueError("path is required")
            self._workspace.bundle_scope(raw_bundle_path)
        if self._hooks.approval_mode is not None and name != "connect_provider":
            mode = self._hooks.approval_mode()
            mutates = name in _MUTATING_TOOLS or (
                name == "capture_panel" and str(args.get("format")).strip().lower() == "image"
            )
            if name in {"manage_stream_temper", "watch_run_stream"} and args.get("action") == "status":
                mutates = False
            if mode == "strict" or (mode == "manual" and mutates):
                decision = self._request_user_approval(
                    self._build_tool_approval_request(name, args, mode=mode)
                )
                if decision is None or not decision.approved:
                    raise ValueError(f"Permission denied for {name}")
        if name == "reload_temper_panel":
            reload_panel = self._hooks.reload_temper_panel
            if not self._dev_mode or reload_panel is None:
                raise ValueError("Fleet panel source reload requires dev mode")
            return reload_panel()
        if name in STREAM_PANEL_TOOL_NAMES:
            stream_operator = getattr(self._hooks, "stream_panel_operator", None)
            if stream_operator is None:
                raise ValueError("The panel stream service is not configured")
            return stream_operator.call(name, args)
        if name in RUN_LOG_TOOL_NAMES:
            log_src, log_close = self._resolve_target_source(args.get("run_id") or None)
            try:
                return call_run_log_tool(name, args, log_src)
            finally:
                if log_close and hasattr(log_src, "close"):
                    log_src.close()

        if name in LAYOUT_TOOL_NAMES:
            if name == "manage_layout_preset":
                if self._hooks.manage_layout_preset is None:
                    raise ValueError(f"{name} is only available inside the Pi TUI")
                return self._hooks.manage_layout_preset(args)
            if name == "manage_pinned_cards":
                if self._hooks.manage_pinned_cards is None:
                    raise ValueError(f"{name} is only available inside the Pi TUI")
                return self._hooks.manage_pinned_cards(args)
            if name == "list_panels":
                if self._hooks.list_panels is None:
                    raise ValueError(f"{name} is only available inside the Pi TUI")
                return self._hooks.list_panels()
            if name == "close_panel":
                if self._hooks.close_panel is None:
                    raise ValueError(f"{name} is only available inside the Pi TUI")
                return self._hooks.close_panel(args)
            if name == "focus_panel":
                if self._hooks.focus_panel is None:
                    raise ValueError(f"{name} is only available inside the Pi TUI")
                return self._hooks.focus_panel(args)
            hook = self._hooks.get_layout if name == "get_layout" else self._hooks.set_layout
            if hook is None:
                raise ValueError(f"{name} is only available inside the Pi TUI")
            if name == "get_layout":
                return hook()
            return hook(panel_toggle_spec(name, args) if name in {"show_panel", "hide_panel"} else args)

        if name == "exit_tui" and self._request_exit is not None:
            return self._request_exit()

        if self._workspace is not None and name in self._file_tool_names:
            return self._workspace.run(name, args)
        if name == "get_client_state":
            return self._hooks.get_client_state()
        if name == "list_runs":
            fleet = self._hooks.refresh_fleet()
            opt_raw = str(args.get("optimizer_type") or "all").strip().lower()
            live_only = bool(args.get("live_only", False))
            items = [
                {"run_id": r.run_reference, "origin": r.origin.value, "algorithm": r.algorithm_id, "optimizer_type": r.optimizer_type.value, "state": r.state.value, "best_score": r.best_score, "spent_usd": r.spent_usd, "cap_usd": r.cap_usd, "model": r.label or None, "controls_enabled": r.controls_enabled}
                for r in fleet.runs if (opt_raw == "all" or r.optimizer_type.value == opt_raw) and (not live_only or not r.state.is_terminal)
            ]
            return {"count": len(items), "cloud_auth": fleet.cloud_auth.value, "runs": items[:40]}
        if name == "inspect_run":
            return self._inspect_run(args)
        if name == "switch_run":
            run_id = str(args.get("run_id") or "").strip()
            if not run_id:
                raise ValueError("switch_run requires run_id")
            return self._hooks.switch_to_run_id(run_id)
        if name == "open_panel":
            panel = str(args.get("panel") or "").strip().lower()
            if panel not in _PANEL_CHOICES:
                raise ValueError(f"unsupported panel {panel!r}; expected one of {_PANEL_CHOICES}")
            has_options = any(
                args.get(k) is not None for k in ("run_id", "placement", "size_percent", "focus", "fields", "theme")
            )
            if has_options and self._hooks.open_panel_options is not None:
                return self._hooks.open_panel_options({"panel": panel, **args})
            return self._hooks.open_panel(panel)
        if name == "open_evidence":
            return self._tool_open_evidence(args)
        if name == "set_filter":
            raw = str(args.get("optimizer_type") or "all").strip().lower()
            return self._hooks.set_filter(None if raw == "all" else OptimizerType(raw))
        if name == "list_algorithms":
            fleet = self._hooks.get_fleet_directory()
            cloud_ep = getattr(fleet, "_cloud", None) if fleet is not None else None
            cat = list_algorithms_catalog(cloud_endpoint=cloud_ep)
            fam = str(args.get("family") or "all").strip().lower()
            opt_type = str(args.get("optimizer_type") or "all").strip().lower()
            if fam != "all":
                if fam not in cat["groups"]:
                    raise ValueError(f"unsupported algorithm family: {fam!r}")
                items = list(cat["groups"][fam])
            else:
                items = list(cat["algorithms"])
            if opt_type != "all":
                if opt_type not in {"specialty", "autoresearch"}:
                    raise ValueError(f"unsupported optimizer_type: {opt_type!r}")
                items = [a for a in items if a.get("optimizer_type") == opt_type]
            return {**cat, "family": fam, "optimizer_type": opt_type, "count": len(items), "algorithms": items}
        if name == "list_tasks":
            return self._list_tasks(args)
        if name == "launch_run":
            return self._launch_run(args)
        if name in {"control_run", "steer_run"}:
            return self._tool_control_or_steer(name, args)
        if name == "set_budget_cap":
            raw_cap = args.get("cap_usd")
            if isinstance(raw_cap, bool) or not isinstance(raw_cap, (int, float)):
                raise ValueError("cap_usd must be a finite positive number")
            cap_usd = float(raw_cap)
            if not math.isfinite(cap_usd) or cap_usd <= 0:
                raise ValueError("cap_usd must be a finite positive number")
            src, should_close = self._resolve_target_source(str(args.get("run_id") or "").strip() or None)
            try:
                receipt = src.send_command(f"/cap {cap_usd:.2f}")
                return {
                    "run_id": getattr(src, "run_id", ""),
                    "command": receipt.command,
                    "status": receipt.status,
                    "in_doubt": receipt.in_doubt,
                    "operation_id": receipt.op_id,
                    "reason": receipt.reason,
                    "cap_usd": cap_usd,
                }
            finally:
                if should_close:
                    src.close()
        if name in {"list_outputs", "read_output", "read_research_log", "read_research_board"}:
            src, should_close, obs = self._resolve_obs_and_source(args.get("run_id"))
            try:
                if name == "read_research_board":
                    return {"run_id": obs.summary.run_id, "sequence": obs.event_seq, "research": dict(obs.research) or None}
                if name == "list_outputs":
                    return list_run_outputs(obs)
                if name == "read_output":
                    return read_run_output_paginated(
                        src, obs, output_name=str(args.get("output_name") or ""),
                        offset=int(args["offset"]) if args.get("offset") is not None else 0,
                        limit_chars=int(args["limit_chars"]) if args.get("limit_chars") is not None else DEFAULT_OUTPUT_PAGE_CHARS,
                    )
                return read_run_research_log(
                    obs,
                    limit=int(args["limit"]) if args.get("limit") is not None else DEFAULT_RESEARCH_LOG_LIMIT,
                    include_failures=bool(args.get("include_failures", True)),
                )
            finally:
                if should_close and src is not None:
                    src.close()
        if name == "compare_runs":
            return self._tool_compare_runs(args)
        if name == "list_skills":
            items = self._skill_registry.list_skills(query=str(args["query"]) if args.get("query") is not None else None)
            return {"count": len(items), "pinned": list(self._skill_registry.pinned_skills()), "skills": items}
        if name == "read_skill":
            return self._skill_registry.read_skill(str(args.get("skill_id") or ""), path=str(args.get("path") or "SKILL.md"))
        if name == "attach_skill":
            sid, act = str(args.get("skill_id") or "").strip(), str(args.get("action") or "pin").strip().lower()
            if act not in {"pin", "unpin"}:
                raise ValueError(f"unsupported attach_skill action: {act!r}")
            pinned = self._skill_registry.pin_skill(sid) if act == "pin" else self._skill_registry.unpin_skill(sid)
            meta = self._skill_registry.get_skill(sid)
            return {"action": act, "skill_id": sid, "pinned": act == "pin", "pinned_skills": list(pinned), "name": meta.name if meta else sid, "description": meta.description if meta else ""}
        if name == "list_temper_box_templates":
            return list_temper_box_templates_tool(self, args)
        if name == "list_temper_boxes":
            return list_temper_boxes_tool(self, args)
        if name == "create_temper_box":
            return self._create_temper_box(args)
        if name == "manage_temper_box":
            return self._manage_temper_box(args)
        if name == "export_dashboard":
            if (obs := self._hooks.get_observation()) is None:
                raise ValueError("no active run to export")
            return {"exported": True, "path": str(export_live_html_dashboard(obs)), "run_id": obs.summary.run_id}
        if name == "capture_panel":
            return self._capture_panel(args)
        if name == "connect_provider":
            return self._connect_provider(args)
        if name == "stage_cloud_bundle":
            return stage_cloud_bundle_tool(self, args)
        if name == "upload_cloud_files":
            return upload_cloud_files_tool(self, args)
        if name == "list_cloud_files":
            return list_cloud_files_tool(self, args)
        if name == "list_cloud_backends":
            return self._list_cloud_backends(args)
        if name == "set_cloud_backend":
            return self._set_cloud_backend(args)
        if name == "list_cloud_launch_choices":
            return list_cloud_launch_choices_tool(self, args)
        raise ValueError(f"unknown MCP tool: {name!r}")

    def _list_cloud_backends(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return list_cloud_backends(self, args)

    def _set_cloud_backend(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return set_cloud_backend(self, args)

    def _connect_provider(self, args: Mapping[str, Any]) -> dict[str, Any]:
        return connect_provider(self, args)
