"""Shared runtime state container and core session helpers for the Hillclimb TUI."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout

from ..operator import Operator
from ..rex.protocol import (
    Osc7501Emitter,
    Osc7577Emitter,
    format_operator_tab_label,
    format_osc2_title,
    short_run_id,
    write_osc_sequence,
)
from ..rex.settings import RexSettings
from ..temper_boxes import FLEET_ROWS_TEMPLATE
from ..terminal_appearance import ThemeMode
from ..tui_model import (
    MAX_TRANSCRIPT_MESSAGES,
    FleetSnapshot,
    QualifiedRunId,
    RunObservation,
    RunOrigin,
    RunSource,
    TemperBoxSnapshot,
)
from ..tui_project import render_runs_sidebar_lines
from ..tui_sources import (
    FleetSourceProvider,
    LocalUdsRunSource,
    MultiSourceFleetManager,
    observe_run_source,
    source_run_reference,
)
from ..tui_synth_v1 import (
    SynthV1Endpoint,
    SynthV1FleetDirectory,
    SynthV1RunSource,
)
from ..tui_theme import TerminalStyle, rich_lines_to_ansi
from .app_controller import Board, Divider, PaneAnsiMemo, TuiController
from .app_status import ComposerMessage, derive_operator_osc7501_state
from .approval_modal import ApprovalQueueController
from .image_attachments import ImageAttachment
from .layout_state import PiLayout, ensure_focus_visible
from .observation_feed import SharedRunObserver
from .presentation_model import PresentationSessionState
from .session_attach import LiveSessionAttachServer, SessionTranscriptLog
from .session_state import TuiSessionState, UiMailbox, resolve_resume_endpoints
from .session_store import SavedTuiSession, format_resume_command, save_session
from .stream_protocol import ServerTemperBoxWakeConsumer, StreamCursor
from .stream_runtime import (
    RunStreamSupervisor,
    TemperBoxTickEvaluator,
    is_local_tui_box,
    merge_local_temper_boxes,
    read_local_sqlite_temper_boxes,
)
from .codex_tool_transcript import collapse_tool_details
from .terminal_clipboard import is_model_reply, model_reply_at
from .viewport import coalesce_bullet_entry

__all__ = ["TuiSessionContext"]

_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass
class TuiSessionContext:
    """Explicit runtime state shared across all TUI session domain modules."""

    # Immutable / launch configuration
    runs_root: Optional[Path]
    pi_autoresearch: bool
    agent_model: Optional[str]
    url: Optional[str]
    cloud_url: Optional[str]
    auth_token_env: str
    rex_panel_mode: str
    theme: ThemeMode
    mcp_attach_enabled: bool
    dev_mode_enabled: bool
    workspace: Path
    client_version: str

    # Session identity & saved state
    saved_session: Optional[SavedTuiSession]
    resumed_session: bool
    session_id: str
    session_created_at: str
    session_title: str

    # Core controllers & supervisors
    fleet_dir: FleetSourceProvider
    controller: TuiController
    session_state: TuiSessionState
    ui_mailbox: UiMailbox
    stream_supervisor: RunStreamSupervisor
    stream_cursor: StreamCursor
    pane_memo: PaneAnsiMemo
    box_evaluator: TemperBoxTickEvaluator
    server_wake_consumer: ServerTemperBoxWakeConsumer
    divider: Divider
    pi_layout: PiLayout
    presentation_state: PresentationSessionState
    approval_controller: ApprovalQueueController
    osc7501_emitter: Osc7501Emitter
    osc7577_emitter: Osc7577Emitter
    session_transcript_log: SessionTranscriptLog
    rex_settings: RexSettings
    rex_panels: Any = None

    # Mutable session state
    active_source: Optional[RunSource] = None
    active_cloud_backend_name: Optional[str] = None
    active_cloud_backend_kind: Optional[str] = None
    approval_mode: str = "manual"
    permission_selection: Optional[str] = None
    permissions_visible: bool = False
    model_picker_dialog: Any = None
    run_controls_dialog: Any = None
    last_evidence_citation: Optional[str] = None
    messages_sent: int = 0
    pi_expanded: bool = False
    pi_busy_started_at: Optional[float] = None
    pi_busy_label: str = "Ready"
    pi_busy_phase: str = "idle"
    pi_busy_detail: dict[str, Any] = dataclasses.field(default_factory=dict)
    pi_stream_chars: int = 0
    compaction_started_at: Optional[float] = None
    compaction_info: dict[str, Any] = dataclasses.field(default_factory=dict)
    pi_cancel_event: Optional[Any] = None
    last_provider_error: Optional[str] = None
    exit_requested: threading.Event = dataclasses.field(default_factory=threading.Event)
    mouse_capture: bool = True
    pending_queue: deque[ComposerMessage] = dataclasses.field(default_factory=lambda: deque(maxlen=20))
    draft_images: list[ImageAttachment] = dataclasses.field(default_factory=list)
    selected_image_index: int = 0
    last_rendered_text: dict[str, str] = dataclasses.field(
        default_factory=lambda: {"ledger": "", "right": "", "boxes": ""}
    )
    runs_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    board_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    preview_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    side_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    side_bottom_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    preview_fleet: Optional[FleetSnapshot] = None
    preview_observations: dict[QualifiedRunId, RunObservation] = dataclasses.field(default_factory=dict)
    preview_revision: int = 0
    rex_panel_notice: str = ""
    local_boxes_dirty: bool = False
    operator_slash_depth: int = 0
    box_eval_last_mono: float = 0.0
    initial_after_seq: int = 0
    transcript: deque[str] = dataclasses.field(
        default_factory=lambda: deque(maxlen=MAX_TRANSCRIPT_MESSAGES)
    )
    picked_reply: Optional[str] = None
    operator: Optional[Operator] = None
    history_path: Optional[Path] = None
    board_ref: Optional[Board] = None
    last_gateway_box_ids: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    terminal_style_ref: list[TerminalStyle] = dataclasses.field(default_factory=list)
    last_terminal_title: Optional[str] = None

    # Async coordination primitives
    tracked_tasks: set[asyncio.Task[Any]] = dataclasses.field(default_factory=set)
    active_cmd_task: Optional[asyncio.Task[Any]] = None
    active_stream_task: Optional[asyncio.Task[Any]] = None
    stream_generation: int = 0
    stream_wake_event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    snapshot_dirty: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    ui_dirty: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    preview_wake: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

    # Late-bound widgets, bridge, agent, attach server, and modal callbacks
    app: Any = None
    keys: KeyBindings = dataclasses.field(default_factory=KeyBindings)
    entry: Any = None
    log: Any = None
    runs_pane: Any = None
    board_pane: Any = None
    board_control: Any = None
    pi_side_pane: Any = None
    pi_ledger_pane: Any = None
    approval_popup: Any = None
    mcp_bridge: Any = None
    pi_agent: Any = None
    attach_server: Optional[LiveSessionAttachServer] = None
    open_permissions_fn: Optional[Callable[[], None]] = None
    select_permission_fn: Optional[Callable[[str], None]] = None
    refresh_permissions_fn: Optional[Callable[[], None]] = None
    choose_agent_model_fn: Optional[Callable[[], Any]] = None

    # Codex transcript tool-detail toggle (Ctrl-T)
    show_tool_details: bool = False

    # Panel streams (configured from HILLCLIMB_PANEL_STREAM_* in pi mode)
    stream_connection: Any = None
    stream_temper_database: Optional[str] = None
    stream_temper_inbox: Optional[str] = None
    stream_browsers: Any = None
    run_stream_watchers: Any = None
    embedded_stream_panel: Any = None
    stream_panel_wake: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)

    # Temper Fleet panel
    fleet_panel_ansi: ANSI = dataclasses.field(default_factory=lambda: ANSI(""))
    fleet_panel_cache: Any = None
    fleet_renderer: Any = None
    fleet_panel_definition: Optional[TemperBoxSnapshot] = None
    fleet_panel_definition_unavailable: bool = False
    fleet_panel_revision: int = 0
    previous_preview_visibility: tuple[bool, bool] = (False, False)

    def schedule_ui(self, fn: Any) -> None:
        self.ui_mailbox.post_on_ui(fn)

    def request_repaint(self) -> None:
        self.ui_dirty.set()
        if self.app is not None:
            self.sync_osc_status()
            self.app.invalidate()

    def abort_active_stream(self) -> None:
        self.stream_generation += 1
        self.stream_supervisor.clear_stream_settlement()
        task = self.active_stream_task
        if task is not None and not task.done():
            task.cancel()
        self.stream_wake_event.set()

    def track(self, task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        self.tracked_tasks.add(task)
        task.add_done_callback(self.tracked_tasks.discard)
        return task

    def close_retired_sources(self) -> None:
        self.stream_supervisor.drain_retired_sources()

    def terminal_size(self) -> tuple[int, int]:
        size = self.app.output.get_size() if self.app is not None else None
        return (size.columns, size.rows) if size is not None else (120, 40)

    def reset_top_scroll(self) -> None:
        if self.pi_ledger_pane is not None:
            self.pi_ledger_pane.reset_scroll()

    def focus_composer(self, layout: Layout) -> None:
        self.log.buffer.exit_selection()
        layout.focus(self.entry)

    @staticmethod
    def is_reply(item: str) -> bool:
        return is_model_reply(item)

    def visible_transcript(self) -> tuple[str, ...]:
        if self.show_tool_details:
            return tuple(self.transcript)
        return tuple(map(collapse_tool_details, self.transcript))

    def reply_at(self, position: int) -> Optional[str]:
        return model_reply_at(self.visible_transcript(), position)

    def pi_visible_focus_windows(self, terminal_cols: int) -> list[Any]:
        windows: list[Any] = [self.entry.window]
        if self.pi_layout.right_full_width(terminal_cols):
            return [self.entry.window, self.pi_side_pane]
        if self.pi_layout.right_effective(terminal_cols):
            windows.append(self.pi_side_pane)
        if self.pi_layout.top_shown:
            windows.append(self.pi_ledger_pane)
        return windows

    def sync_pi_focus(self) -> None:
        if not self.pi_autoresearch or self.app is None:
            return
        if self.pi_side_pane is None or self.pi_ledger_pane is None:
            return
        cols = self.app.output.get_size().columns
        ensure_focus_visible(
            self.app.layout,
            self.pi_visible_focus_windows(cols),
            managed_windows=(self.pi_side_pane, self.pi_ledger_pane),
            fallback=self.entry.window,
        )

    def current_cloud_endpoint(self) -> Optional[SynthV1Endpoint]:
        if isinstance(self.fleet_dir, SynthV1FleetDirectory):
            return self.fleet_dir._cloud
        if isinstance(self.fleet_dir, MultiSourceFleetManager):
            from ..tui_model import SourceKind

            profile = self.fleet_dir.profile_for("cloud")
            if profile is None:
                profile = next(
                    (p for p in self.fleet_dir.profiles() if p.kind is SourceKind.CLOUD and p.endpoint),
                    None,
                )
            if profile is not None and profile.endpoint:
                provider = self.fleet_dir._providers.get(profile.name)
                if isinstance(provider, SynthV1FleetDirectory) and provider._cloud is not None:
                    return provider._cloud
                return SynthV1Endpoint(
                    url=profile.endpoint,
                    origin=RunOrigin.CLOUD_SWARMS,
                    auth_token=None,
                    timeout_seconds=profile.timeout_seconds,
                )
        return None

    def effective_auth_token_env(self, source: RunSource) -> str:
        profile = getattr(source, "source_profile", None)
        if profile is not None and getattr(profile, "auth_token_env", None):
            return str(profile.auth_token_env)
        if isinstance(source, SynthV1RunSource) and source.origin is RunOrigin.CLOUD_SWARMS:
            if self.session_state.active_auth_token_env:
                return self.session_state.active_auth_token_env
            if isinstance(self.fleet_dir, SynthV1FleetDirectory) and self.fleet_dir._cloud_auth_env:
                return self.fleet_dir._cloud_auth_env
        return self.auth_token_env

    def read_local_boxes_for_run(self, run_id: str) -> tuple[TemperBoxSnapshot, ...]:
        if self.mcp_bridge is None:
            return ()
        local_boxes = read_local_sqlite_temper_boxes(
            run_id,
            db_paths=(self.mcp_bridge._box_db_path(),),
            include_global=True,
        )
        return tuple(box for box in local_boxes if box.template != FLEET_ROWS_TEMPLATE)

    def merge_local_boxes(
        self,
        obs: RunObservation,
        *,
        from_gateway: bool = False,
    ) -> RunObservation:
        if from_gateway:
            self.last_gateway_box_ids[obs.summary.run_id] = frozenset(
                b.box_id for b in obs.temper_boxes if not is_local_tui_box(b)
            )
        if self.mcp_bridge is None:
            return obs
        local_snaps = self.read_local_boxes_for_run(obs.summary.run_id)
        gw_ids = self.last_gateway_box_ids.get(obs.summary.run_id)
        return merge_local_temper_boxes(
            obs,
            local_snaps,
            prev_obs=self.controller.observation,
            gateway_box_ids=gw_ids,
        )

    def apply_box_observation(self, next_obs: RunObservation) -> None:
        if not self.controller.apply_observation(next_obs, board_ref=self.board_ref) or (
            self.controller.observation is not None
            and self.controller.observation.temper_boxes != next_obs.temper_boxes
        ):
            self.controller.observation = dataclasses.replace(
                self.controller.observation or next_obs,
                temper_boxes=next_obs.temper_boxes,
            )
        self.session_state.sync_observation(self.controller.observation)

    def sync_local_boxes_now(self) -> None:
        def _do_sync() -> None:
            self.local_boxes_dirty = False
            obs_cur = self.controller.observation
            if obs_cur is None:
                return
            merged_obs = self.merge_local_boxes(obs_cur)
            if merged_obs is not obs_cur:
                self.apply_box_observation(merged_obs)
                self.box_eval_last_mono = 0.0
                self.request_repaint()
            self.last_rendered_text["boxes"] = ""

        self.ui_mailbox.call_on_ui(_do_sync)

    def active_observer_keys(self) -> tuple[tuple[str, str], ...]:
        cur = self.active_source
        if isinstance(cur, SynthV1RunSource):
            return ((source_run_reference(cur), cur.endpoint.url),)
        return ()

    def attach_observer(self, source: RunSource) -> None:
        if self.rex_panels is not None and isinstance(source, SynthV1RunSource):
            reference = source_run_reference(source)
            key = (reference, source.endpoint.url)

            def _make_observer() -> SharedRunObserver:
                upstream = SynthV1RunSource(
                    source.endpoint,
                    source.run_id,
                    snapshot_support_cache=source._snapshot_support_cache,
                    unsupported_routes_cache=source._unsupported_routes_cache,
                    rate_limit_backoff_cache=source._rate_limit_backoff_cache,
                    log_api_support_cache=source._log_api_support_cache,
                    endpoint_server_versions=source._endpoint_server_versions,
                )
                upstream.source_profile = getattr(source, "source_profile", None)
                try:
                    return SharedRunObserver(upstream, reference=reference)
                except OSError:
                    upstream.close()
                    raise

            observer = self.stream_supervisor.get_or_create_observer(
                key,
                _make_observer,
                active_keys=self.active_observer_keys(),
            )
            if observer is not None:
                source.observer_socket = observer.path

    def bind_source(
        self,
        source: RunSource,
        *,
        preloaded_obs: Optional[RunObservation] = None,
    ) -> None:
        self.attach_observer(source)
        obs = preloaded_obs if preloaded_obs is not None else observe_run_source(source)
        self.picked_reply = None
        self.transcript.clear()
        if isinstance(source, SynthV1RunSource):
            # OpenCode client/server split: zero local SQLite/disk persistence for synth-v1 clients.
            self.history_path = None
            self.board_ref = None
            self.operator = None
            for receipt in obs.inbox:
                self.transcript.append(f"Server  {receipt.command} ({receipt.status})")
        else:
            observer_root = source.observer_dir
            observer_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.history_path = observer_root / "transcript.sqlite"
            with closing(sqlite3.connect(self.history_path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS messages(seq INTEGER PRIMARY KEY, speaker TEXT, text TEXT)"
                )
                self.transcript.extend(
                    f"{who}  {text}"
                    for who, text in reversed(
                        db.execute(
                            "SELECT speaker,text FROM messages ORDER BY seq DESC LIMIT ?",
                            (MAX_TRANSCRIPT_MESSAGES,),
                        ).fetchall()
                    )
                )
            if isinstance(source, LocalUdsRunSource):
                self.board_ref = Board(source.client, obs.raw_status)
                self.operator = Operator(
                    source.run,
                    obs.summary.directory or observer_root.parent,
                    source.client,
                    obs.raw_status.get("optimizer_commands", {})
                    if isinstance(obs.raw_status.get("optimizer_commands"), Mapping)
                    else {},
                )
            else:
                self.board_ref = None
                self.operator = None
        self.box_evaluator.clear()
        self.pane_memo.invalidate()
        self.last_rendered_text["boxes"] = ""
        self.box_eval_last_mono = 0.0
        obs = self.merge_local_boxes(obs, from_gateway=True)
        seed_seq = max(obs.event_seq, self.initial_after_seq) if self.initial_after_seq > 0 else obs.event_seq
        self.initial_after_seq = 0
        if seed_seq > obs.event_seq:
            self.stream_cursor.seed(obs.summary.run_reference, seed_seq)
        else:
            self.stream_cursor.seed_observation(obs)
        self.controller.apply_observation(obs, board_ref=self.board_ref)
        self.session_state.active_source = source
        self.session_state.sync_observation(self.controller.observation)

    def append(
        self,
        who: str,
        text: str,
        *,
        author: Optional[str] = None,
        client_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        clear_streaming: bool = False,
    ) -> None:
        self.session_transcript_log.append(
            who, text, author=author, client_id=client_id, turn_id=turn_id
        )
        if who in {"You", "Pi"}:
            self.picked_reply = None
        if who != "Queue" and self.history_path is not None:
            with closing(sqlite3.connect(self.history_path)) as db, db:
                db.execute(
                    "INSERT INTO messages(speaker,text) VALUES(?,?)",
                    (who, text if who == "Pi" else text[:16000]),
                )
                db.execute(
                    "DELETE FROM messages WHERE seq <= (SELECT max(seq)-? FROM messages)",
                    (MAX_TRANSCRIPT_MESSAGES,),
                )
        if self.pi_autoresearch:
            if who == "You":
                formatted = f"› {text}"
            elif who == "Pi":
                formatted = f"✦ {text}"
            elif who == "MCP":
                formatted = f"  ● {text.removeprefix('▸ ')}"
            else:
                formatted = f"  ● {text}"
            coalesce_bullet_entry(self.transcript, formatted)
        else:
            self.transcript.append(f"{who}  {text}")
        if self.log is not None:
            if clear_streaming:
                self.log.update(entries=self.visible_transcript(), streaming_text="")
            else:
                self.log.set_entries(self.visible_transcript())

    def render_sidebar_now(self) -> None:
        cols = self.app.output.get_size().columns if self.app is not None else 120
        width = self.divider.columns or (cols // 2)
        active_id = (
            (source_run_reference(self.active_source) if self.active_source is not None else None)
            or (
                self.controller.observation.summary.run_reference
                if self.controller.observation
                else None
            )
        )
        self.runs_ansi = rich_lines_to_ansi(
            render_runs_sidebar_lines(
                self.controller.fleet,
                selected_index=self.controller.selected_run_index,
                active_run_id=active_id,
                filter_type=self.controller.filter_type,
            ),
            width=max(24, cols - width - 2),
        )
        if self.app is not None:
            self.app.invalidate()

    def build_saved_session(self) -> SavedTuiSession:
        state = self.pi_agent.export_state()
        active_id = (
            (source_run_reference(self.active_source) if self.active_source is not None else None)
            or (
                self.controller.observation.summary.run_reference
                if self.controller.observation
                else None
            )
            or (self.saved_session.active_run_id if self.saved_session is not None else None)
        )
        title = self.session_title.strip()
        if not title:
            for item in state.get("history", ()):
                if isinstance(item, Mapping) and item.get("role") == "user":
                    raw_content = item.get("content")
                    if isinstance(raw_content, str) and raw_content.strip():
                        title = " ".join(raw_content.split())[:80]
                        break
        if not title:
            for line_item in self.transcript:
                if line_item.startswith("› "):
                    title = " ".join(line_item[2:].split())[:80]
                    break
                if line_item.startswith("You  "):
                    title = " ".join(line_item[5:].split())[:80]
                    break
        if not title:
            title = "TUI session"
        raw_usage = state.get("usage")
        usage_dict = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
        cloud_ep = self.current_cloud_endpoint()
        return SavedTuiSession(
            session_id=self.session_id,
            created_at=self.session_created_at,
            updated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            title=title,
            model=state.get("model"),
            effort=state.get("effort"),
            active_run_id=active_id,
            last_response_id=state.get("last_response_id"),
            codex_thread_id=state.get("codex_thread_id"),
            agent_handoff=self.pi_agent.export_handoff(
                run_id=active_id, backend_url=cloud_ep.url if cloud_ep else None,
            ),
            history=tuple(dict(h) for h in state.get("history", ()) if isinstance(h, Mapping)),
            transcript=tuple(self.transcript),
            usage=usage_dict,
            approval_mode=self.permission_selection,
            approval_workspace=str(self.workspace) if self.permission_selection is not None else None,
            context_summary=state.get("context_summary"),
            pinned_skills=self.mcp_bridge.skill_registry.pinned_skills(),
            rex_panes=(
                self.rex_panels.saved_panes()
                if self.rex_panels is not None and self.rex_settings.restore
                else self.saved_session.rex_panes if self.saved_session is not None else ()
            ),
            temper_delivery_receipts=self.server_wake_consumer.receipts(),
        )

    def build_resume_command(
        self,
        *,
        resume_session_id: Optional[str] = None,
        agent_model_override: Optional[str] = None,
    ) -> str:
        endpoints = resolve_resume_endpoints(
            url=self.url,
            cloud_url=self.cloud_url,
            fleet_dir=self.fleet_dir,
            dev_mode_enabled=self.dev_mode_enabled,
            active_cloud_backend_name=self.active_cloud_backend_name,
            active_cloud_backend_kind=self.active_cloud_backend_kind,
        )
        model_name = agent_model_override
        if model_name is None:
            raw_model = self.pi_agent.export_state().get("model")
            model_name = raw_model if isinstance(raw_model, str) and raw_model.strip() else None
        return format_resume_command(
            resume_session_id or self.session_id,
            url=endpoints.url,
            cloud_url=endpoints.cloud_url,
            sources_config=endpoints.sources_config,
            pi_autoresearch=self.pi_autoresearch,
            agent_model=model_name,
            rex_panel_mode=self.rex_panel_mode,
            theme=self.theme,
            enable_mcp_attach=self.mcp_attach_enabled,
            dev_mode=self.dev_mode_enabled,
            cloud_backend=endpoints.cloud_backend,
        )

    def sync_osc_status(self) -> None:
        if self.app is None or self.exit_requested.is_set():
            return
        state, activity, label, osc_run_id = derive_operator_osc7501_state(
            pending_approvals=self.approval_controller.pending_count,
            agent_busy=self.pi_busy_started_at is not None or self.compaction_started_at is not None,
            agent_busy_label=(
                "Compacting"
                if self.compaction_started_at is not None
                else (self.pi_busy_label if self.pi_busy_started_at is not None else None)
            ),
            last_error=self.last_provider_error,
            observation=self.controller.observation,
        )
        seq = self.osc7501_emitter.emit(state, activity=activity, label=label, run_id=osc_run_id)
        write_osc_sequence(self.app.output, seq)

    def sync_osc_resume(self, saved_doc: Optional[SavedTuiSession] = None) -> None:
        if self.app is None or self.exit_requested.is_set():
            return
        target_sid = saved_doc.session_id if saved_doc is not None else self.session_id
        target_model = saved_doc.model if saved_doc is not None else None
        try:
            resume_cmd = self.build_resume_command(
                resume_session_id=target_sid,
                agent_model_override=target_model,
            )
            seq = self.osc7577_emitter.emit(
                resume_cmd, session_id=target_sid, cwd=str(self.workspace)
            )
        except ValueError:
            return
        write_osc_sequence(self.app.output, seq)

    def sync_terminal_title(self) -> None:
        obs_title = self.controller.observation
        run_label = None
        if obs_title is not None:
            run_label = obs_title.summary.label or short_run_id(obs_title.summary.run_id)
        next_title = format_operator_tab_label(run_label=run_label)
        if next_title != self.last_terminal_title:
            set_fn = getattr(self.app.output, "set_title", None)
            if callable(set_fn):
                set_fn(next_title)
            write_osc_sequence(self.app.output, format_osc2_title(next_title))
            self.last_terminal_title = next_title

    def persist_session(self) -> tuple[SavedTuiSession, Path]:
        snapshot = self.build_saved_session()
        saved_path = save_session(snapshot)
        self.sync_osc_resume(snapshot)
        return snapshot, saved_path
