"""MCP client hooks, run switching, cloud backend switching, and live attach server callbacks."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, Optional

from ..client import HillclimbError
from ..launcher import OptimizerType
from ..tui_model import (
    FleetSnapshot,
    QualifiedRunId,
    RunObservation,
    RunOrigin,
    RunSource,
    RunSummary,
    SourceCapabilities,
    SourceKind,
    SourceProfile,
)
from ..tui_sources import (
    FleetSourceProvider,
    LocalFleetDirectory,
    MultiSourceFleetManager,
    find_fleet_run,
    observe_run_source,
    source_run_reference,
)
from ..tui_synth_v1 import SynthV1FleetDirectory, SynthV1RunSource
from . import mcp_bridge as mcp_bridge_mod
from .app_operator_streams import build_stream_panel_operator, capture_stream_panel, reload_temper_panel
from .app_context import TuiSessionContext
from .app_panels import (
    close_panel,
    focus_panel,
    get_layout,
    list_panels,
    list_rex_panes,
    manage_layout_preset,
    manage_pinned_cards,
    open_agent_panel,
    open_agent_panel_options,
    open_evidence,
    set_layout,
)
from .app_status import ComposerMessage
from .approval_modal import ApprovalDecision, ApprovalRequest
from .cloud_backends import (
    discover_cloud_backends,
    identify_cloud_backend,
    resolve_cloud_backend,
)
from .panels import PANEL_RENDERERS
from .providers import get_synth_config_path, list_provider_statuses
from .session_attach import (
    AttributedPrompt,
    PromptSubmissionReceipt,
    SessionQueueFullError,
)

__all__ = [
    "activate_selected_run",
    "apply_inspected_observation",
    "attach_status_snapshot",
    "build_mcp_bridge",
    "enqueue_external_prompt",
    "get_client_state",
    "get_rendered_panels",
    "list_cloud_backends_hook",
    "on_run_launched",
    "request_approval",
    "request_approval_full",
    "request_exit",
    "set_cloud_backend_hook",
    "set_filter_hook",
    "switch_to_run_id",
]


def switch_to_run_id(ctx: TuiSessionContext, target_run_id: str) -> dict[str, Any]:
    """Switch the active TUI run source across UI/worker thread boundaries safely."""

    def _lookup() -> tuple[FleetSourceProvider, Optional[RunSummary], Optional[str], bool]:
        cur_fleet = ctx.fleet_dir
        found = find_fleet_run(ctx.controller.fleet.runs, target_run_id)
        cur_ref = source_run_reference(ctx.active_source) if ctx.active_source is not None else None
        direct_flag = isinstance(cur_fleet, MultiSourceFleetManager) and ":" in target_run_id
        return cur_fleet, found, cur_ref, direct_flag

    cur_fleet, chosen, cur_ref, direct = ctx.ui_mailbox.call_on_ui(_lookup)
    refreshed_fleet: Optional[FleetSnapshot] = None
    if chosen is None and not direct:
        refreshed_fleet = cur_fleet.list_fleet()
        chosen = find_fleet_run(refreshed_fleet.runs, target_run_id)
    if chosen is None and not direct:
        raise ValueError(f"run not found: {target_run_id!r}")
    reference = chosen.run_reference if chosen is not None else target_run_id
    needs_open = cur_ref != reference
    next_source: Optional[RunSource] = None
    preloaded_obs: Optional[RunObservation] = None
    if needs_open:
        if chosen is None:
            assert isinstance(cur_fleet, MultiSourceFleetManager)
            next_source = cur_fleet.open_qualified_run(QualifiedRunId.parse(reference))
        else:
            next_source = cur_fleet.open_source(chosen)
        try:
            ctx.attach_observer(next_source)
            preloaded_obs = observe_run_source(next_source)
        except (HillclimbError, OSError, ValueError):
            next_source.close()
            raise

    def _commit_switch() -> dict[str, Any]:
        if refreshed_fleet is not None:
            ctx.controller.fleet = refreshed_fleet
        switched_source = next_source is not None and (
            ctx.active_source is None or source_run_reference(ctx.active_source) != reference
        )
        if switched_source:
            assert next_source is not None
            previous_transcript = tuple(ctx.transcript) if ctx.pi_autoresearch else None
            try:
                ctx.bind_source(next_source, preloaded_obs=preloaded_obs)
            except (HillclimbError, OSError, ValueError):
                next_source.close()
                raise
            if previous_transcript is not None:
                ctx.transcript.clear()
                ctx.transcript.extend(previous_transcript)
            if ctx.active_source is not None:
                ctx.stream_supervisor.retire_source(ctx.active_source)
            ctx.active_source = next_source
            ctx.session_state.active_source = next_source
        elif next_source is not None:
            next_source.close()
        if chosen is not None:
            if chosen not in ctx.controller.visible_runs():
                ctx.controller.filter_type = None
            visible = ctx.controller.visible_runs()
            if chosen in visible:
                ctx.controller.selected_run_index = visible.index(chosen)
        ctx.controller.show_runs = False
        if switched_source:
            if ctx.log is not None:
                ctx.log.set_entries(ctx.visible_transcript())
            ctx.abort_active_stream()
            if ctx.pi_autoresearch:
                try:
                    ctx.persist_session()
                except OSError as error:
                    ctx.append("Server", f"Could not save the selected run. {error}")
        ctx.render_sidebar_now()
        ctx.request_repaint()
        observation = ctx.controller.observation
        assert observation is not None
        return {
            "switched": True,
            "run_id": observation.summary.run_reference,
            "state": observation.summary.state.value,
        }

    return ctx.ui_mailbox.call_on_ui(_commit_switch)


def activate_selected_run(ctx: TuiSessionContext) -> None:
    chosen = ctx.controller.selected_run()
    if chosen is None:
        return
    try:
        switch_to_run_id(ctx, chosen.run_reference)
    except (HillclimbError, OSError, ValueError) as error:
        ctx.append("Server", str(error))
        ctx.request_repaint()


def set_filter_hook(ctx: TuiSessionContext, opt: Optional[OptimizerType]) -> dict[str, Any]:
    def _apply() -> dict[str, Any]:
        ctx.controller.filter_type = opt
        ctx.controller.selected_run_index = 0
        ctx.request_repaint()
        return {
            "filter": opt.value if opt is not None else "all",
            "visible_runs": len(ctx.controller.visible_runs()),
        }

    return ctx.ui_mailbox.call_on_ui(_apply)


def get_client_state(ctx: TuiSessionContext) -> dict[str, Any]:
    active_p = ctx.pi_agent.route.provider if ctx.pi_agent.route is not None else None
    cloud_ep = ctx.current_cloud_endpoint()
    return {
        "active_run_id": (
            ctx.controller.observation.summary.run_reference
            if ctx.controller.observation is not None
            else None
        ),
        "active_tab": ctx.controller.active_tab.value,
        "pi_autoresearch": ctx.pi_autoresearch,
        "pi_expanded": ctx.pi_expanded,
        "dev_mode": ctx.dev_mode_enabled,
        "cloud_backend": {
            "name": ctx.active_cloud_backend_name,
            "kind": ctx.active_cloud_backend_kind,
            "url": cloud_ep.url.rstrip("/") if cloud_ep is not None else None,
            "cloud_status": ctx.controller.fleet.cloud_status.value,
            "cloud_auth": ctx.controller.fleet.cloud_auth.value,
            "cloud_detail": ctx.controller.fleet.cloud_detail,
        },
        "filter": (
            ctx.controller.filter_type.value if ctx.controller.filter_type is not None else "all"
        ),
        "visible_runs_count": len(ctx.controller.visible_runs()),
        "agent_model": ctx.pi_agent.model_label,
        "approval_mode": ctx.approval_mode,
        "workspace_grants": [
            grant.to_public_dict() for grant in ctx.mcp_bridge.list_workspace_grants()
        ],
        "theme": ctx.theme,
        "presentation_mode": "rex" if ctx.rex_panels is not None else "embedded",
        "workspace": str(ctx.workspace),
        "synth_config_path": str(get_synth_config_path()),
        "providers": [
            provider
            for provider in list_provider_statuses(active_provider=active_p)
            if provider["provider"] == "codex"
        ],
        "pinned_skills": list(ctx.mcp_bridge.skill_registry.pinned_skills()),
        "layout": get_layout(ctx) if ctx.pi_autoresearch else None,
        "native_panels": [
            name
            for name in sorted(PANEL_RENDERERS)
            if ctx.rex_panels is not None and ctx.rex_settings.pane(name).enabled
        ],
        "rex_panes": list_rex_panes(ctx, prune_closed=False),
    }


def get_rendered_panels(ctx: TuiSessionContext) -> dict[str, Any]:
    size = ctx.app.output.get_size() if ctx.app is not None else None
    right_text = ctx.last_rendered_text.get("right", "")
    if ctx.pi_layout.right_special_tab == "stream_panel" and ctx.embedded_stream_panel is not None:
        right_text = capture_stream_panel(ctx, ctx.embedded_stream_panel.panel_id)["text"]
    return {
        "ledger": ctx.last_rendered_text.get(ctx.pi_layout.top_tab, ""),
        "right": right_text,
        "right_bottom": ctx.last_rendered_text.get("right_bottom", ""),
        "boxes": ctx.last_rendered_text.get("boxes", ""),
        "chat": ctx.log.text,
        "width": size.columns if size is not None else 120,
        "height": size.rows if size is not None else 40,
    }


def on_run_launched(ctx: TuiSessionContext, summary: RunSummary) -> None:
    async def switch() -> None:
        ctx.controller.fleet = dataclasses.replace(
            ctx.controller.fleet,
            runs=(
                summary,
                *(run for run in ctx.controller.fleet.runs if run.run_id != summary.run_id),
            ),
        )
        if (
            ctx.controller.filter_type is not None
            and ctx.controller.filter_type is not summary.optimizer_type
        ):
            ctx.controller.filter_type = None
        try:
            await asyncio.to_thread(switch_to_run_id, ctx, summary.run_id)
        except (ValueError, OSError, HillclimbError, TimeoutError) as error:
            ctx.append("Server", f"Created {summary.run_id}. Could not switch view: {error}")
            ctx.request_repaint()

    ctx.schedule_ui(lambda: ctx.track(asyncio.create_task(switch())))


def request_approval_full(ctx: TuiSessionContext, request: ApprovalRequest) -> ApprovalDecision:
    is_tool = (request.scope_key or "").startswith("tool:")
    return ctx.approval_controller.request_decision(
        request,
        auto_approve=lambda: is_tool and ctx.approval_mode == "yolo",
    )


def request_approval(ctx: TuiSessionContext, title: str, body: str) -> bool:
    return ctx.approval_controller.request_simple(title, body)


def request_exit(ctx: TuiSessionContext) -> dict[str, Any]:
    ctx.exit_requested.set()
    return {"status": "scheduled", "session_id": ctx.session_id, "when": "after_current_turn"}


def list_cloud_backends_hook(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    raw_probe = args.get("probe", False)
    if type(raw_probe) is not bool:
        raise ValueError(f"probe must be a boolean, got {raw_probe!r}")
    backends, discovery_error = discover_cloud_backends(probe=raw_probe)
    cloud_ep = ctx.current_cloud_endpoint()
    active_url = cloud_ep.url.rstrip("/") if cloud_ep is not None else None
    resolved_name, resolved_kind = identify_cloud_backend(active_url, backends=backends)
    eff_name = ctx.active_cloud_backend_name or resolved_name
    eff_kind = ctx.active_cloud_backend_kind or resolved_kind
    out: dict[str, Any] = {
        "dev_mode": ctx.dev_mode_enabled,
        "active_backend": eff_name,
        "active_kind": eff_kind,
        "active_url": active_url,
        "cloud_status": ctx.controller.fleet.cloud_status.value,
        "cloud_auth": ctx.controller.fleet.cloud_auth.value,
        "cloud_detail": ctx.controller.fleet.cloud_detail,
        "count": len(backends),
        "backends": [
            item.to_public_dict(active_url=active_url, active_name=eff_name)
            for item in backends
        ],
    }
    if discovery_error:
        out["discovery_error"] = discovery_error
    return out


def set_cloud_backend_hook(ctx: TuiSessionContext, args: Mapping[str, Any]) -> dict[str, Any]:
    selector = str(args.get("backend") or "").strip()
    auth_env_raw = args.get("auth_token_env")
    auth_env = str(auth_env_raw).strip() or None if auth_env_raw is not None else None
    resolved = resolve_cloud_backend(selector, auth_token_env=auth_env, require_credentials=True)

    def _apply_backend() -> tuple[Optional[str], Optional[str], FleetSourceProvider]:
        prev_ep = ctx.current_cloud_endpoint()
        prev_url = prev_ep.url.rstrip("/") if prev_ep is not None else None
        prev_name = ctx.active_cloud_backend_name

        if isinstance(ctx.fleet_dir, SynthV1FleetDirectory):
            ctx.fleet_dir.set_cloud_endpoint(resolved.endpoint, auth_env=resolved.auth_token_env)
        elif isinstance(ctx.fleet_dir, MultiSourceFleetManager):
            existing_cloud = ctx.fleet_dir.profile_for("cloud") or next(
                (p for p in ctx.fleet_dir.profiles() if p.kind is SourceKind.CLOUD),
                None,
            )
            profile_name = existing_cloud.name if existing_cloud is not None else "cloud"
            cloud_profile = SourceProfile(
                name=profile_name,
                kind=SourceKind.CLOUD,
                endpoint=resolved.endpoint.url,
                auth_token_env=resolved.auth_token_env,
                capabilities=SourceCapabilities(streaming=True, artifacts=True, controls=True),
            )
            ctx.fleet_dir.register(
                cloud_profile,
                provider=SynthV1FleetDirectory(
                    cloud_endpoint=resolved.endpoint,
                    cloud_auth_env=resolved.auth_token_env,
                ),
            )
        elif isinstance(ctx.fleet_dir, LocalFleetDirectory):
            local_profile = SourceProfile(
                name="local",
                kind=SourceKind.LOCAL,
                capabilities=SourceCapabilities(streaming=True, artifacts=True, controls=True),
            )
            cloud_profile = SourceProfile(
                name="cloud",
                kind=SourceKind.CLOUD,
                endpoint=resolved.endpoint.url,
                auth_token_env=resolved.auth_token_env,
                capabilities=SourceCapabilities(streaming=True, artifacts=True, controls=True),
            )
            ctx.fleet_dir = MultiSourceFleetManager(
                (local_profile, cloud_profile),
                providers={
                    "local": ctx.fleet_dir,
                    "cloud": SynthV1FleetDirectory(
                        cloud_endpoint=resolved.endpoint,
                        cloud_auth_env=resolved.auth_token_env,
                    ),
                },
                runs_root=ctx.runs_root,
                config_path=None,
            )
            ctx.controller.fleet_directory = ctx.fleet_dir
        else:
            ctx.fleet_dir = SynthV1FleetDirectory(
                cloud_endpoint=resolved.endpoint,
                cloud_auth_env=resolved.auth_token_env,
            )
            ctx.controller.fleet_directory = ctx.fleet_dir

        ctx.session_state.fleet_dir = ctx.fleet_dir
        ctx.active_cloud_backend_name = resolved.target.name
        ctx.active_cloud_backend_kind = resolved.target.kind
        ctx.session_state.active_cloud_backend_name = ctx.active_cloud_backend_name
        ctx.session_state.active_cloud_backend_kind = ctx.active_cloud_backend_kind
        if resolved.auth_token_env:
            ctx.session_state.active_auth_token_env = resolved.auth_token_env

        if (
            isinstance(ctx.active_source, SynthV1RunSource)
            and ctx.active_source.origin is RunOrigin.CLOUD_SWARMS
            and prev_url is not None
            and ctx.active_source.endpoint.url.rstrip("/") == prev_url
            and prev_url != resolved.endpoint.url.rstrip("/")
        ):
            ctx.abort_active_stream()

        return prev_name, prev_url, ctx.fleet_dir

    prev_name, prev_url, updated_fleet_dir = ctx.ui_mailbox.call_on_ui(_apply_backend)
    fleet_snap = updated_fleet_dir.list_fleet()

    def _commit_fleet_snapshot() -> dict[str, Any]:
        ctx.controller.fleet = fleet_snap
        ctx.render_sidebar_now()
        ctx.snapshot_dirty.set()
        ctx.request_repaint()
        launch_choice_summary = (
            ctx.fleet_dir.summarize_cloud_launch_choices()
            if isinstance(ctx.fleet_dir, SynthV1FleetDirectory)
            else {}
        )
        return {
            "switched": True,
            "dev_mode": ctx.dev_mode_enabled,
            "backend": resolved.target.name,
            "kind": resolved.target.kind,
            "url": resolved.target.url,
            "previous_backend": prev_name,
            "previous_url": prev_url,
            "has_credentials": resolved.target.has_credentials,
            "credential_source": resolved.target.credential_source,
            "slot_phase": resolved.target.slot_phase,
            "slot_ready": resolved.target.slot_ready,
            "cloud_status": fleet_snap.cloud_status.value,
            "cloud_auth": fleet_snap.cloud_auth.value,
            "cloud_detail": fleet_snap.cloud_detail,
            "cloud_runs": sum(1 for r in fleet_snap.runs if r.origin is RunOrigin.CLOUD_SWARMS),
            **launch_choice_summary,
        }

    return ctx.ui_mailbox.call_on_ui(_commit_fleet_snapshot)


def apply_inspected_observation(ctx: TuiSessionContext, fresh_obs: RunObservation) -> bool:
    def _apply() -> None:
        if (
            ctx.controller.observation is not None
            and ctx.controller.observation.summary.qualified_run_id
            == fresh_obs.summary.qualified_run_id
        ):
            merged = ctx.merge_local_boxes(fresh_obs)
            if ctx.controller.apply_observation(merged, board_ref=ctx.board_ref):
                ctx.request_repaint()

    ctx.schedule_ui(_apply)
    return True


def attach_status_snapshot(ctx: TuiSessionContext) -> dict[str, Any]:
    def _read_snapshot() -> dict[str, Any]:
        active_id = (
            (source_run_reference(ctx.active_source) if ctx.active_source is not None else None)
            or (
                ctx.controller.observation.summary.run_reference
                if ctx.controller.observation
                else None
            )
            or (ctx.saved_session.active_run_id if ctx.saved_session is not None else None)
        )
        pending_apprs = ctx.approval_controller.pending_count
        if pending_apprs > 0:
            turn_state = "waiting_for_approval"
        elif ctx.active_cmd_task is not None and not ctx.active_cmd_task.done():
            turn_state = "running"
        elif ctx.pending_queue:
            turn_state = "queued"
        else:
            turn_state = "idle"
        agent_state = ctx.pi_agent.export_state()
        return {
            "model": agent_state.get("model"),
            "active_run_id": active_id,
            "title": ctx.session_title.strip() or "TUI session",
            "turn_state": turn_state,
            "queue_depth": len(ctx.pending_queue),
            "queue_capacity": ctx.pending_queue.maxlen or 20,
            "pending_approvals": pending_apprs,
            "approval_mode": ctx.approval_mode,
        }

    return ctx.ui_mailbox.call_on_ui(_read_snapshot)


def enqueue_external_prompt(
    ctx: TuiSessionContext,
    prompt: AttributedPrompt,
    *,
    run_and_drain_fn: Callable[[TuiSessionContext, str | ComposerMessage], Any],
) -> PromptSubmissionReceipt:
    def _on_ui() -> PromptSubmissionReceipt:
        capacity = ctx.pending_queue.maxlen or 20
        if len(ctx.pending_queue) >= capacity:
            raise SessionQueueFullError(
                f"Session {ctx.session_id} prompt queue is full ({capacity}/{capacity})"
            )
        message = ComposerMessage(
            prompt.text,
            author=prompt.author,
            client_id=prompt.client_id,
            turn_id=prompt.turn_id,
        )
        ctx.log.jump_to_bottom()
        if ctx.active_cmd_task is None or ctx.active_cmd_task.done():
            ctx.append(
                "You",
                message.display(),
                author=prompt.author,
                client_id=prompt.client_id,
                turn_id=prompt.turn_id,
            )
            ctx.active_cmd_task = ctx.track(
                ctx.app.create_background_task(run_and_drain_fn(ctx, message))
            )
            status_label = "running"
            queue_pos = 0
        else:
            ctx.pending_queue.append(message)
            preview = message.display()[:72] + ("…" if len(message.display()) > 72 else "")
            ctx.append(
                "Operator",
                f"queued ({len(ctx.pending_queue)}): {preview}",
                author=prompt.author,
                client_id=prompt.client_id,
                turn_id=prompt.turn_id,
            )
            status_label = "queued"
            queue_pos = len(ctx.pending_queue)
        ctx.request_repaint()
        snap = attach_status_snapshot(ctx)
        return PromptSubmissionReceipt(
            session_id=ctx.session_id,
            turn_id=prompt.turn_id,
            status=status_label,
            author=prompt.author,
            client_id=prompt.client_id,
            queue_position=queue_pos,
            turn_state=str(snap["turn_state"]),
            pending_approvals=int(snap["pending_approvals"]),
            operation_id=prompt.operation_id,
        )

    return ctx.ui_mailbox.call_on_ui(_on_ui, timeout=5.0)


def build_mcp_bridge(ctx: TuiSessionContext) -> Any:
    """Construct `TuiMcpBridge` via module lookup so test monkeypatches on `mcp_bridge.TuiMcpBridge` apply."""
    switch_fn = lambda run_id: switch_to_run_id(ctx, run_id)
    hooks = mcp_bridge_mod.TuiClientHooks(
        get_fleet_directory=lambda: ctx.fleet_dir,
        get_active_source=lambda: ctx.active_source,
        get_observation=lambda: ctx.controller.observation,
        get_client_state=lambda: get_client_state(ctx),
        switch_to_run_id=switch_fn,
        open_panel=lambda panel: open_agent_panel(ctx, panel, switch_to_run_fn=switch_fn),
        open_panel_options=lambda args: open_agent_panel_options(
            ctx, args, switch_to_run_fn=switch_fn
        ),
        open_evidence=lambda args: open_evidence(ctx, args),
        list_panels=lambda: list_panels(ctx),
        close_panel=lambda args: close_panel(ctx, args),
        focus_panel=lambda args: focus_panel(ctx, args),
        set_filter=lambda opt: set_filter_hook(ctx, opt),
        refresh_fleet=ctx.controller.refresh_fleet,
        get_rendered_panels=lambda: get_rendered_panels(ctx),
        on_fleet_temper_boxes_changed=lambda: ctx.schedule_ui(ctx.preview_wake.set),
        reload_temper_panel=(lambda: reload_temper_panel(ctx)) if ctx.pi_autoresearch else None,
        stream_panel_operator=build_stream_panel_operator(ctx),
        get_layout=lambda: get_layout(ctx),
        set_layout=lambda spec: set_layout(ctx, spec),
        manage_layout_preset=lambda args: manage_layout_preset(ctx, args),
        manage_pinned_cards=lambda args: manage_pinned_cards(ctx, args),
        request_exit=lambda: request_exit(ctx),
        on_run_launched=lambda summary: on_run_launched(ctx, summary),
        request_approval=(
            (lambda title, body: request_approval(ctx, title, body))
            if ctx.pi_autoresearch
            else None
        ),
        request_approval_full=(
            (lambda req: request_approval_full(ctx, req)) if ctx.pi_autoresearch else None
        ),
        approval_mode=(
            (lambda: "yolo" if ctx.operator_slash_depth > 0 else ctx.approval_mode)
            if ctx.pi_autoresearch
            else None
        ),
        list_cloud_backends=lambda args: list_cloud_backends_hook(ctx, args),
        set_cloud_backend=lambda args: set_cloud_backend_hook(ctx, args),
        apply_observation=lambda obs: apply_inspected_observation(ctx, obs),
        on_local_boxes_mutated=ctx.sync_local_boxes_now,
    )
    return mcp_bridge_mod.TuiMcpBridge(
        hooks,
        workspace=ctx.workspace if ctx.pi_autoresearch else None,
        dev_mode=ctx.dev_mode_enabled,
    )
