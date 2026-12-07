"""Detachable operator transcript and 5-tab declarative optimizer Canvas TUI.

Supports all local Hillclimb optimizers (specialty: GEPA, MIPROv2, GELO, MAPO, OHCO;
autoresearch: AR-SINGLE, AR-SWARM) via LocalUdsRunSource and LocalSnapshotRunSource,
with a unified fleet run switcher designed to plug in Cloud Swarms (SynthV1RunSource).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any, Optional

from prompt_toolkit import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.layout import Layout
from prompt_toolkit.output import ColorDepth

from ..client import HillclimbError, Run
from ..diagnostics_log import configure_tui_file_logging, restore_tui_file_logging
from ..launcher import OptimizerType
from ..rex import REX_PANEL_VIEWS, RexPanelError, RexPanels
from ..rex.protocol import Osc7501Emitter, Osc7577Emitter, write_osc_sequence
from ..rex.settings import RexSettings, load_rex_settings
from ..terminal_appearance import ThemeMode
from ..tui_model import QualifiedRunId, RunOrigin, RunSource, TuiTab
from ..tui_project import render_boxes_lines
from ..tui_sources import (
    FleetSourceProvider,
    LocalFleetDirectory,
    LocalUdsRunSource,
    MultiSourceFleetManager,
    default_sources_config_path,
    find_fleet_run,
    source_run_reference,
)
from ..tui_synth_v1 import (
    SynthV1Endpoint,
    SynthV1FleetDirectory,
    SynthV1RunSource,
    is_loopback_url,
    resolve_auth_token,
)
from ..tui_theme import TUI_STYLE, TerminalStyle, clear_terminal_title
from . import workspace_tools as _workspace_tools
from .app_commands import run_and_drain_queue
from .app_context import TuiSessionContext
from .app_controller import (
    Board,
    Divider,
    PaneAnsiMemo,
    TuiController,
    _format_heading,
    _live_slots_fingerprint,
    _observation_box_rev,
    _observation_state_fp,
    _optimizer_type,
    _pane_clock_bucket,
    _workers_fingerprint,
    apply_sse_stream_frame,
    board,
)
from .app_hooks import (
    attach_status_snapshot,
    build_mcp_bridge,
    enqueue_external_prompt,
)
from .app_fleet import init_fleet_panel, wake_previews_on_reveal
from .app_layout import build_root_layout, init_base_widgets
from .app_operator_streams import (
    close_stream_resources,
    drain_stream_temper_inbox,
    init_stream_state,
    refresh_stream_panel,
)
from .app_panels import restore_rex_workspace
from .app_refresh import refresh_loop
from .app_status import (
    ComposerMessage,
    _accepts_kwarg,
    _format_elapsed_duration,
    derive_operator_osc7501_state,
    format_compact_token_count,
    format_compaction_receipt,
    format_compaction_status_tokens,
    format_working_status_tokens,
)
from .app_stream import events_loop, refresh_previews
from .approval_modal import ApprovalQueueController
from . import codex_session as _codex_session
from .cloud_backends import (
    env_dev_mode_enabled,
    identify_cloud_backend,
    resolve_cloud_backend,
)
from .layout_state import PiLayout, layout_to_spec
from .pi_theme import PI_STYLE
from .presentation_model import PresentationSessionState, load_pinned_cards
from .providers import get_synth_config_path
from .session_attach import LiveSessionAttachServer, SessionTranscriptLog
from .session_state import TuiSessionState, UiMailbox
from .session_store import (
    SavedTuiSession,
    list_sessions,
    load_session,
    new_session_id,
    pick_session_interactive,
)
from .stream_protocol import ServerTemperBoxWakeConsumer, StreamCursor
from .stream_runtime import RunStreamSupervisor, TemperBoxTickEvaluator
from .viewport import install_synchronized_output

__all__ = [
    "Board",
    "Divider",
    "PaneAnsiMemo",
    "RunStreamSupervisor",
    "TemperBoxTickEvaluator",
    "TuiController",
    "TuiSessionState",
    "UiMailbox",
    "apply_sse_stream_frame",
    "attach",
    "derive_operator_osc7501_state",
    "attach_synth_v1",
    "board",
    "fleet_tui",
]

_LOGGER = logging.getLogger(__name__)


def _restore_agent_from_session(
    ctx: TuiSessionContext,
    saved_session: SavedTuiSession,
    *,
    agent_model: Optional[str],
) -> None:
    """Restore pinned skills, conversation history, usage, and model from a saved session."""
    for skill_id in saved_session.pinned_skills:
        if ctx.mcp_bridge.skill_registry.get_skill(skill_id) is not None:
            ctx.mcp_bridge.skill_registry.pin_skill(skill_id)
    saved_history = list(saved_session.history)
    if not saved_history and saved_session.last_response_id:
        roles = {"› ": "user", "✦ ": "assistant"}
        saved_history = [
            {"role": roles[line[:2]], "content": line[2:2502]}
            for line in saved_session.transcript
            if line[:2] in roles and not line.startswith("› /")
        ][-16:]
    restore_payload: dict[str, Any] = {
        "history": saved_history,
        "usage": dict(saved_session.usage),
        "context_summary": saved_session.context_summary,
        "codex_thread_id": saved_session.codex_thread_id,
        "agent_handoff": saved_session.agent_handoff,
    }
    same_or_default_model = (
        agent_model is None
        or not agent_model.strip()
        or agent_model.strip() == (saved_session.model or "").strip()
    )
    if same_or_default_model:
        restore_payload["model"] = saved_session.model
        restore_payload["last_response_id"] = saved_session.last_response_id
        if saved_session.effort is not None:
            restore_payload["effort"] = saved_session.effort
    ctx.pi_agent.restore_state(restore_payload)


def _select_initial_source(
    ctx: TuiSessionContext,
    initial_source: Optional[RunSource],
    *,
    initial_run_reference: Optional[str],
    saved_session: Optional[SavedTuiSession],
) -> tuple[Optional[RunSource], Optional[str]]:
    """Resolve the initial active run source and any user-facing restore notice."""
    active_source: Optional[RunSource] = initial_source
    restore_notice: str | None = None
    target_run_id = initial_run_reference or (saved_session.active_run_id if saved_session else None)
    fleet_dir = ctx.fleet_dir
    controller = ctx.controller
    if active_source is None and target_run_id:
        try:
            saved_run = find_fleet_run(controller.fleet.runs, target_run_id, allow_suffix=False)
        except ValueError as error:
            restore_notice = f"Could not reopen {target_run_id}: {error}"
            saved_run = None
        if saved_run is not None:
            if saved_run not in controller.visible_runs():
                controller.filter_type = None
            controller.selected_run_index = controller.visible_runs().index(saved_run)
            try:
                active_source = fleet_dir.open_source(saved_run)
            except (HillclimbError, OSError, ValueError) as error:
                restore_notice = f"Could not reopen {target_run_id}: {error}"
        elif isinstance(fleet_dir, MultiSourceFleetManager) and ":" in target_run_id:
            try:
                active_source = fleet_dir.open_qualified_run(QualifiedRunId.parse(target_run_id))
            except (HillclimbError, OSError, ValueError) as error:
                restore_notice = f"Could not reopen {target_run_id}: {error}"
        elif ":" in target_run_id:
            restore_notice = f"Source unavailable for {target_run_id}"
        elif initial_run_reference:
            restore_notice = f"Run {target_run_id!r} was not found in the fleet"
    if active_source is None and restore_notice is None:
        first = controller.selected_run()
        if first is not None:
            active_source = fleet_dir.open_source(first)
        else:
            controller.show_runs = True
    return active_source, restore_notice


async def _run_tui_session(
    initial_source: Optional[RunSource],
    *,
    after_seq: int = 0,
    runs_root: Optional[Path] = None,
    fleet_directory: Optional[FleetSourceProvider] = None,
    filter_type: Optional[OptimizerType] = None,
    pi_autoresearch: bool = False,
    agent_model: Optional[str] = None,
    resume: Optional[str] = None,
    initial_run_reference: Optional[str] = None,
    url: Optional[str] = None,
    cloud_url: Optional[str] = None,
    auth_token_env: str = "SYNTH_API_KEY",
    rex_panel_mode: str = "auto",
    theme: ThemeMode = "auto",
    enable_mcp_attach: bool = False,
    dev_mode: bool = False,
    cloud_backend: Optional[str] = None,
) -> None:
    from ..cli.parser import _cli_build_version

    tui_log_handler, prev_log_propagate = configure_tui_file_logging()
    workspace = _workspace_tools.workspace_root(Path.cwd())
    rex_panels = None
    rex_settings = RexSettings()
    rex_notice = None
    try:
        rex_settings = load_rex_settings(REX_PANEL_VIEWS)
        if pi_autoresearch and rex_panel_mode == "auto":
            rex_panels = await asyncio.to_thread(RexPanels.discover, explain_unavailable=True)
    except (RexPanelError, OSError, ValueError) as error:
        rex_notice = str(error)

    source_env = os.environ.get("HILLCLIMB_SOURCE")
    approval_mode = (
        _workspace_tools.load_approval_mode(
            workspace,
            get_synth_config_path(),
            source_checkout=Path(source_env) if source_env else None,
        )
        if pi_autoresearch
        else "manual"
    )
    client_version = _cli_build_version()
    permission_selection: str | None = None

    saved_session: Optional[SavedTuiSession] = None
    if resume is not None:
        if resume == "__pick__":
            saved_session = pick_session_interactive(list_sessions())
        else:
            saved_session = load_session(resume)

    resumed_session = saved_session is not None
    if (
        pi_autoresearch
        and saved_session is not None
        and saved_session.approval_workspace == str(workspace)
        and saved_session.approval_mode is not None
    ):
        permission_selection = approval_mode = saved_session.approval_mode

    session_id = saved_session.session_id if saved_session is not None else new_session_id()
    if rex_panels is not None and rex_settings.restore and saved_session is not None:
        rex_panels.remember(saved_session.rex_panes)
    session_created_at = (
        saved_session.created_at
        if saved_session is not None
        else datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    session_title = saved_session.title if saved_session is not None else ""

    pi_layout = PiLayout()
    if rex_panels is not None and any(rex_settings.pane(view).enabled for view in REX_PANEL_VIEWS):
        pi_layout.right_visibility = "hidden"
    presentation_state = PresentationSessionState(
        active_spec=layout_to_spec(pi_layout),
        pinned_cards=load_pinned_cards(),
    )
    mcp_attach_enabled = enable_mcp_attach or (
        os.environ.get("HILLCLIMB_MCP_SESSION_ATTACH", "").strip().lower() in {"1", "true", "yes"}
    )
    fleet_dir: FleetSourceProvider = (
        fleet_directory if fleet_directory is not None else LocalFleetDirectory(runs_root=runs_root)
    )
    event_loop = asyncio.get_running_loop()
    ui_mailbox = UiMailbox(event_loop)
    stream_supervisor = RunStreamSupervisor()
    session_state = TuiSessionState(
        fleet_dir=fleet_dir,
        mailbox=ui_mailbox,
        active_auth_token_env=auth_token_env,
    )
    dev_mode_enabled = bool(dev_mode or env_dev_mode_enabled() or cloud_backend is not None)
    controller = TuiController(
        fleet_directory=fleet_dir, filter_type=filter_type, panel_settings=rex_settings
    )
    controller.pinned_cards = presentation_state.pinned_cards
    controller.refresh_fleet()

    ctx = TuiSessionContext(
        runs_root=runs_root,
        pi_autoresearch=pi_autoresearch,
        agent_model=agent_model,
        url=url,
        cloud_url=cloud_url,
        auth_token_env=auth_token_env,
        rex_panel_mode=rex_panel_mode,
        theme=theme,
        mcp_attach_enabled=mcp_attach_enabled,
        dev_mode_enabled=dev_mode_enabled,
        workspace=workspace,
        client_version=client_version,
        saved_session=saved_session,
        resumed_session=resumed_session,
        session_id=session_id,
        session_created_at=session_created_at,
        session_title=session_title,
        fleet_dir=fleet_dir,
        controller=controller,
        session_state=session_state,
        ui_mailbox=ui_mailbox,
        stream_supervisor=stream_supervisor,
        stream_cursor=StreamCursor(),
        pane_memo=PaneAnsiMemo(),
        box_evaluator=TemperBoxTickEvaluator(),
        server_wake_consumer=ServerTemperBoxWakeConsumer(
            saved_session.temper_delivery_receipts if saved_session is not None else ()
        ),
        divider=Divider(),
        pi_layout=pi_layout,
        presentation_state=presentation_state,
        approval_controller=ApprovalQueueController(),
        osc7501_emitter=Osc7501Emitter(is_operator_pane=True),
        osc7577_emitter=Osc7577Emitter(is_operator_pane=True),
        session_transcript_log=SessionTranscriptLog(),
        rex_settings=rex_settings,
        rex_panels=rex_panels,
        approval_mode=approval_mode,
        permission_selection=permission_selection,
        initial_after_seq=after_seq,
    )
    ctx.ui_dirty.set()

    init_cloud_ep = ctx.current_cloud_endpoint()
    active_backend_name, active_backend_kind = identify_cloud_backend(
        init_cloud_ep.url if init_cloud_ep is not None else cloud_url
    )
    if cloud_backend is not None and cloud_backend.strip() and active_backend_name is None:
        active_backend_name = cloud_backend.strip().lower()
    ctx.active_cloud_backend_name = active_backend_name
    ctx.active_cloud_backend_kind = active_backend_kind
    session_state.active_cloud_backend_name = active_backend_name
    session_state.active_cloud_backend_kind = active_backend_kind
    if isinstance(fleet_dir, SynthV1FleetDirectory) and fleet_dir._cloud_auth_env:
        session_state.active_auth_token_env = fleet_dir._cloud_auth_env

    active_source, restore_notice = _select_initial_source(
        ctx,
        initial_source,
        initial_run_reference=initial_run_reference,
        saved_session=saved_session,
    )
    ctx.active_source = active_source
    if active_source is not None:
        try:
            ctx.bind_source(active_source)
        except (HillclimbError, OSError, ValueError) as error:
            restore_notice = f"Could not open {source_run_reference(active_source)}: {error}"
            active_source.close()
            ctx.active_source = None
    if saved_session is not None:
        ctx.transcript.clear()
        ctx.transcript.extend(saved_session.transcript)
    if restore_notice is not None:
        controller.show_runs = True
        ctx.transcript.append(f"Server  {restore_notice}")
    if rex_notice:
        ctx.transcript.append(f"Rex  {rex_notice} Using embedded panels.")

    init_stream_state(ctx)
    init_fleet_panel(ctx)
    pi_side_focus, selectable_side_focus = init_base_widgets(ctx)
    ctx.mcp_bridge = build_mcp_bridge(ctx)
    ctx.sync_local_boxes_now()
    ctx.pi_agent = _codex_session.CodexOperatorSession(
        ctx.mcp_bridge, workspace=workspace, model=agent_model, approval_mode=lambda: ctx.approval_mode,
    )
    if saved_session is not None:
        _restore_agent_from_session(ctx, saved_session, agent_model=agent_model)

    if pi_autoresearch:
        try:
            ctx.persist_session()
        except OSError as exc:
            _LOGGER.debug("Initial session persist failed: %s", exc)

    if mcp_attach_enabled:
        ctx.attach_server = LiveSessionAttachServer(
            session_id=session_id,
            get_status=lambda: attach_status_snapshot(ctx),
            transcript_log=ctx.session_transcript_log,
            submit_prompt=lambda prompt: enqueue_external_prompt(
                ctx, prompt, run_and_drain_fn=run_and_drain_queue
            ),
        )

    root_container, initial_focus = build_root_layout(
        ctx,
        pi_side_focus=pi_side_focus,
        selectable_side_focus=selectable_side_focus,
    )
    terminal_style = TerminalStyle(ctx.theme)
    ctx.terminal_style_ref.append(terminal_style)
    app = Application(
        layout=Layout(root_container, focused_element=initial_focus),
        key_bindings=ctx.keys,
        style=PI_STYLE if pi_autoresearch else TUI_STYLE,
        style_transformation=terminal_style,
        color_depth=ColorDepth.from_env() or ColorDepth.TRUE_COLOR,
        full_screen=True,
        mouse_support=Condition(lambda: ctx.mouse_capture),
        min_redraw_interval=1 / 60,
        max_render_postpone_time=0.016,
        # Terminal resizes redraw without applying a layout mutation.
        before_render=wake_previews_on_reveal(ctx) if pi_autoresearch else None,
    )
    ctx.app = app
    install_synchronized_output(app)

    def start() -> None:
        ctx.sync_terminal_title()
        ctx.sync_osc_status()
        ctx.sync_osc_resume()
        if ctx.attach_server is not None:
            ctx.attach_server.start()
        ctx.track(app.create_background_task(events_loop(ctx)))
        ctx.track(app.create_background_task(refresh_loop(ctx)))
        if pi_autoresearch:
            ctx.track(app.create_background_task(refresh_previews(ctx)))
        if ctx.stream_connection is not None:
            ctx.track(app.create_background_task(refresh_stream_panel(ctx)))
        if ctx.stream_temper_inbox is not None:
            ctx.track(app.create_background_task(
                drain_stream_temper_inbox(ctx, Path(ctx.stream_temper_inbox))
            ))
        if (
            rex_panels is not None
            and rex_settings.restore
            and saved_session is not None
            and saved_session.rex_panes
        ):
            ctx.track(app.create_background_task(restore_rex_workspace(ctx)))

    clean_exit = False
    try:
        async with terminal_style.follow(app):
            await app.run_async(pre_run=start)
        clean_exit = True
    except (KeyboardInterrupt, EOFError):
        clean_exit = True
    finally:
        ctx.exit_requested.set()
        ui_mailbox.close()
        if ctx.pi_cancel_event is not None and not ctx.pi_cancel_event.is_set():
            ctx.pi_cancel_event.set()
        ctx.approval_controller.cancel_all()
        if ctx.attach_server is not None:
            ctx.attach_server.close()
        for task in list(ctx.tracked_tasks):
            if not task.done():
                task.cancel()
        if ctx.tracked_tasks:
            await asyncio.gather(*ctx.tracked_tasks, return_exceptions=True)
        await close_stream_resources(ctx)
        await asyncio.to_thread(ctx.pi_agent.close)
        write_osc_sequence(app.output, ctx.osc7501_emitter.clear_sequence())
        clear_terminal_title(app.output)
        if ctx.operator is not None:
            await ctx.operator.close()
        ctx.close_retired_sources()
        if clean_exit and rex_panels is not None and rex_settings.restore:
            await asyncio.to_thread(rex_panels.saved_panes, prune_closed=True)
        if ctx.active_source is not None:
            ctx.active_source.close()
        stream_supervisor.close_all()
        restore_tui_file_logging(tui_log_handler, prev_log_propagate)

    if clean_exit:
        agent_state = ctx.pi_agent.export_state()
        agent_usage = (
            agent_state.get("usage") if isinstance(agent_state.get("usage"), Mapping) else {}
        )
        has_agent_activity = (
            bool(agent_state.get("history"))
            or agent_state.get("last_response_id") is not None
            or bool(agent_usage.get("calls"))
        )
        if (
            pi_autoresearch
            or ctx.messages_sent > 0
            or resumed_session
            or has_agent_activity
            or ctx.permission_selection is not None
        ):
            saved_doc, saved_path = ctx.persist_session()
            if pi_autoresearch:
                resume_cmd = ctx.build_resume_command(
                    resume_session_id=saved_doc.session_id,
                    agent_model_override=saved_doc.model,
                )
                print(
                    f"\nResume this session:\n  {resume_cmd}\nSaved: {saved_path}",
                    flush=True,
                )


async def _attach(run: Run, after_seq: int = 0) -> None:
    source = LocalUdsRunSource(run)
    await _run_tui_session(source, after_seq=after_seq)


def attach(run: Run, after_seq: int = 0) -> None:
    asyncio.run(_attach(run, after_seq))


def attach_synth_v1(
    url: str,
    run_id: str,
    *,
    auth_token_env: str = "SYNTH_API_KEY",
    after_seq: int = 0,
) -> None:
    """Attach thin client TUI to a local or Cloud Swarms synth-v1 run over HTTP+SSE."""
    token = resolve_auth_token(url, auth_token_env=auth_token_env)
    origin = RunOrigin.LOCAL_AR_BRIDGE if is_loopback_url(url) else RunOrigin.CLOUD_SWARMS
    endpoint = SynthV1Endpoint(url=url, origin=origin, auth_token=token)
    fleet = SynthV1FleetDirectory(
        local_endpoint=endpoint if origin is not RunOrigin.CLOUD_SWARMS else None,
        cloud_endpoint=endpoint if origin is RunOrigin.CLOUD_SWARMS else None,
    )
    source = fleet.open_run(run_id, origin=origin)
    asyncio.run(_run_tui_session(source, after_seq=after_seq, fleet_directory=fleet))


def fleet_tui(
    *,
    url: Optional[str] = None,
    cloud_url: Optional[str] = None,
    sources_config: Optional[Path] = None,
    auth_token_env: str = "SYNTH_API_KEY",
    runs_root: Optional[Path] = None,
    filter_type: Optional[OptimizerType] = None,
    pi_autoresearch: bool = False,
    agent_model: Optional[str] = None,
    resume: Optional[str] = None,
    initial_run_reference: Optional[str] = None,
    rex_panel_mode: str = "auto",
    theme: ThemeMode = "auto",
    enable_mcp_attach: bool = False,
    dev_mode: bool = False,
    cloud_backend: Optional[str] = None,
) -> None:
    """Launch the unified Hillclimb + Prod Swarms TUI (pure client/server when --url/--cloud-url given)."""
    effective_dev_mode = bool(dev_mode or env_dev_mode_enabled() or cloud_backend is not None)
    if cloud_backend is not None and cloud_url is not None:
        raise ValueError("--cloud-backend cannot be used with --cloud-url")

    fleet_dir: Optional[FleetSourceProvider] = None
    resolved_cloud_url = cloud_url
    if sources_config is not None or (
        url is None
        and cloud_url is None
        and cloud_backend is None
        and default_sources_config_path().is_file()
    ):
        if url is not None or cloud_url is not None or cloud_backend is not None:
            raise ValueError(
                "--sources-config cannot be used with --url, --cloud-url, or --cloud-backend"
            )
        fleet_dir = MultiSourceFleetManager.from_config(
            config_path=sources_config, runs_root=runs_root
        )
    elif url is not None or cloud_url is not None or cloud_backend is not None:
        local_ep: Optional[SynthV1Endpoint] = None
        cloud_ep: Optional[SynthV1Endpoint] = None
        cloud_auth_env_name: Optional[str] = auth_token_env
        raw_env_token = resolve_auth_token("http://127.0.0.1", auth_token_env=auth_token_env)
        if url is not None:
            if is_loopback_url(url):
                local_ep = SynthV1Endpoint(
                    url=url, origin=RunOrigin.LOCAL_AR_BRIDGE, auth_token=raw_env_token
                )
            else:
                cloud_ep = SynthV1Endpoint(
                    url=url, origin=RunOrigin.CLOUD_SWARMS, auth_token=raw_env_token
                )
        cloud_selector = cloud_backend if cloud_backend is not None else cloud_url
        if cloud_selector is not None:
            override_env = auth_token_env if auth_token_env != "SYNTH_API_KEY" else None
            resolved = resolve_cloud_backend(
                cloud_selector,
                auth_token_env=override_env,
                require_credentials=cloud_backend is not None,
            )
            cloud_ep = resolved.endpoint
            cloud_auth_env_name = resolved.auth_token_env
            resolved_cloud_url = resolved.target.url
        elif effective_dev_mode and cloud_ep is None:
            override_env = auth_token_env if auth_token_env != "SYNTH_API_KEY" else None
            resolved = resolve_cloud_backend("prod", auth_token_env=override_env)
            cloud_ep = resolved.endpoint
            cloud_auth_env_name = resolved.auth_token_env
            resolved_cloud_url = resolved.target.url
        if url is None and cloud_ep is not None:
            local_ep = SynthV1Endpoint(
                url="http://127.0.0.1:8787", origin=RunOrigin.LOCAL_AR_BRIDGE, timeout_seconds=1.5,
            )
        fleet_dir = SynthV1FleetDirectory(
            local_endpoint=local_ep,
            cloud_endpoint=cloud_ep,
            cloud_auth_env=cloud_auth_env_name if cloud_ep is not None else None,
        )
    asyncio.run(
        _run_tui_session(
            None,
            runs_root=runs_root,
            fleet_directory=fleet_dir,
            filter_type=filter_type,
            pi_autoresearch=pi_autoresearch,
            agent_model=agent_model,
            resume=resume,
            initial_run_reference=initial_run_reference,
            url=url,
            cloud_url=resolved_cloud_url,
            auth_token_env=auth_token_env,
            rex_panel_mode=rex_panel_mode,
            theme=theme,
            enable_mcp_attach=enable_mcp_attach,
            dev_mode=effective_dev_mode,
            cloud_backend=cloud_backend,
        )
    )
