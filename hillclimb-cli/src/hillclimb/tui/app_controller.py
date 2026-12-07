"""Headless-testable controller, board renderer, memoizer, and fingerprint helpers for the Hillclimb TUI."""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from prompt_toolkit.formatted_text import ANSI
from rich.console import Console
from rich.text import Text

from .research import render_research_lines
from ..canvas_renderer import Canvas
from ..client import Client, HillclimbError, Run
from ..launcher import OptimizerType, optimizer_type_for
from ..logs import TERMINAL_STATUSES
from ..rex.settings import RexSettings
from ..tui_model import (
    ConnectionState,
    FleetSnapshot,
    OutputArtifact,
    QualifiedRunId,
    RunLifecycleState,
    RunObservation,
    RunSource,
    RunSummary,
    TuiTab,
)
from ..tui_project import (
    format_header,
    format_tab_bar,
    render_boxes_lines,
    render_events_lines,
    render_fleet_lines,
    render_outputs_lines,
    render_overview_lines,
    render_research_log_lines,
    render_workers_summary_lines,
)
from ..tui_sources import FleetSourceProvider, LocalFleetDirectory
from ..tui_theme import save_board_png
from ..visuals import (
    _replace,
    lens_name,
    lens_registry,
    validate_view,
    view_lock,
    write_visuals,
)
from .candidates import CraftaxDetails, render_candidates_lines
from .research import render_research_lines
from .presentation_model import PinnedCard, render_pinned_cards_panel
from .stream_protocol import (
    SseFrame,
    StreamCursor,
    reconcile_run_observation,
    reduce_observation,
)

__all__ = [
    "Board",
    "Divider",
    "PaneAnsiMemo",
    "TuiController",
    "_format_heading",
    "_live_slots_fingerprint",
    "_observation_box_rev",
    "_observation_state_fp",
    "_optimizer_type",
    "_pane_clock_bucket",
    "_workers_fingerprint",
    "apply_sse_stream_frame",
    "board",
]


class Board:
    """Local declarative Canvas board adapter for live UDS runs."""

    def __init__(self, client: Client, status: Mapping[str, Any]) -> None:
        self.client = client
        self.algorithm = str(status["algorithm_id"])
        self.directory = Path(str(status["directory"])) / "observer" / "visuals"
        self.canvas = Canvas()
        self.revision: tuple[Any, ...] | None = None
        self.inbox: list[dict[str, Any]] = []
        self.view = self.directory / "view.active.json"

    def refresh(self) -> None:
        bundle = self.client.visuals()
        self.apply_bundle(bundle)

    def apply_bundle(self, bundle: Mapping[str, Any]) -> None:
        edits = bundle.get("edits") if isinstance(bundle.get("edits"), Mapping) else {}
        self.inbox = list(edits.get("inbox", []))
        queue_seq = max(
            (r.get("resolution_seq") or r.get("admitted_seq") or 0 for r in self.inbox),
            default=0,
        )
        core = bundle.get("core") if isinstance(bundle.get("core"), Mapping) else {}
        state_rail = core.get("state_rail") if isinstance(core.get("state_rail"), Mapping) else {}
        summary = (
            core.get("summary_metrics")
            if isinstance(core.get("summary_metrics"), Mapping)
            else {}
        )
        revision = (
            core.get("event_seq", 0),
            state_rail.get("current", ""),
            queue_seq,
            tuple(
                (r.get("role"), r.get("count"))
                for r in core.get("active_agents", [])
                if isinstance(r, Mapping)
            ),
            summary.get("active_rollouts"),
        )
        if revision != self.revision:
            write_visuals(self.directory, bundle, algorithm=self.algorithm)
            self.revision = revision
        self.canvas.load(str(self.view))
        if self.canvas.error:
            raise ValueError(self.canvas.error)

    def lines(self, width: int) -> list[Text]:
        return [
            line for line, _ in self.canvas.lines({}, self.revision, max(20, width))
        ]

    def edit(self, line: str) -> str | None:
        if line == "/reset-board":
            with view_lock(self.directory):
                _replace(
                    self.directory,
                    self.view.name,
                    (self.directory / "view.base.json").read_bytes(),
                )
            return "Restored base board"
        if line.startswith("/save-lens "):
            target = json.loads((self.directory / "target.json").read_bytes())[
                "target_id"
            ]
            lens = lens_name(self.algorithm, target)
            if line.split(maxsplit=1)[1] != lens:
                raise ValueError("Name must match the active optimizer and target")
            with view_lock(self.directory):
                payload = self.view.read_bytes()
                validate_view(payload)
            registry = lens_registry()
            registry.mkdir(parents=True, exist_ok=True, mode=0o700)
            _replace(registry, lens + ".canvas.json", payload)
            return f"Saved {lens}"
        return None


def board(run: Run, watch: bool, png: Path | None = None) -> None:
    """Render a standalone Canvas board to stdout or export a PNG snapshot."""
    console = Console()
    with Client(run) as client:
        display = Board(client, client.status())
        while True:
            display.refresh()
            if png is not None:
                save_board_png(display.lines(112), png)
                return
            if watch and console.is_terminal:
                console.clear()
            for line in display.lines(console.width):
                console.print(line)
            if not watch or (display.revision is not None and display.revision[1] in TERMINAL_STATUSES):
                return
            time.sleep(1)


def _optimizer_type(status: Mapping[str, object]) -> str:
    declared = status.get("optimizer_type")
    if isinstance(declared, str) and declared.strip():
        return declared.strip().lower()
    algorithm_id = str(status.get("algorithm_id") or "")
    try:
        return optimizer_type_for(algorithm_id).value
    except HillclimbError:
        return OptimizerType.SPECIALTY.value


def _format_heading(status: Mapping[str, object], revision: tuple[Any, ...] | None = None) -> str:
    opt_type = _optimizer_type(status)
    state = revision[1] if revision else status.get("status", "")
    return f"{status['algorithm_id']} ({opt_type})   {status['run_id']}   {state}"


class Divider:
    """Mutable split-pane divider state for the classic two-column TUI."""

    def __init__(self) -> None:
        self.panel = {"visible": True}
        self.panel_expanded = self.panel_dragging = False
        self.panel_boundary_x = 0
        self.columns: int | None = None

    def resize_panel(self, columns: int) -> None:
        self.columns = max(24, min(columns, shutil.get_terminal_size().columns - 22))


def _observation_box_rev(obs: RunObservation | None) -> tuple[Any, ...]:
    if obs is None:
        return ()
    return tuple(
        (b.box_id, b.revision, b.phase, b.fire_count, b.last_fired_at or "", b.last_sample or "")
        for b in obs.temper_boxes
    )


def _observation_state_fp(obs: RunObservation | None) -> tuple[Any, ...]:
    """Hashable render-invalidation fingerprint for fields that change without advancing `event_seq`."""
    if obs is None:
        return ()
    metric_states_fp = tuple(
        (
            key,
            val.current,
            val.best,
            val.samples,
            val.best_rollout_id,
            val.best_policy_sha256,
            tuple(sorted(val.best_receipt.items())) if isinstance(val.best_receipt, Mapping) else None,
            val.met,
            val.percent,
            val.cached,
        )
        for key, val in sorted(obs.objective_metric_states.items())
    )
    tasks_fp = tuple((t.task_id, t.state, t.actor_id, len(t.problems)) for t in obs.tasks)
    problems_fp = tuple(
        (r.problem_id, r.state, r.resolved, r.task_id, r.cause) for r in obs.problem_records
    )
    custody_fp = tuple(
        (f.operation, f.disposition, f.code, f.task_id, f.detail)
        for f in obs.artifact_custody_failures
    )
    return (
        obs.budget,
        obs.limits,
        obs.pause_reason,
        obs.summary.pause_reason,
        obs.summary.stop_reason,
        obs.failure_code,
        obs.failure_detail,
        tasks_fp,
        obs.task_states,
        problems_fp,
        obs.problems,
        obs.run_problems,
        custody_fp,
        obs.workers,
        obs.sandboxes,
        obs.outputs,
        obs.objectives,
        metric_states_fp,
        obs.research_log,
    )


class PaneAnsiMemo:
    """Dirty-pane ANSI memoizer keyed by `(run_id, event_seq, width, expanded, tab, box_rev)`."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[tuple[Any, ...], ANSI, str]] = {}

    def get_or_render(
        self,
        pane: str,
        key: tuple[Any, ...],
        render_fn: Any,
    ) -> tuple[ANSI, str, bool]:
        """Return `(ansi, plain_text, was_rendered)` reusing cached output on key hit."""
        cached = self._entries.get(pane)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2], False
        ansi_val, plain_val = render_fn()
        self._entries[pane] = (key, ansi_val, plain_val)
        return ansi_val, plain_val, True

    def invalidate(self, pane: str | None = None) -> None:
        if pane is None:
            self._entries.clear()
        else:
            self._entries.pop(pane, None)


class TuiController:
    """Headless-testable state controller for the 6-tab Hillclimb TUI & fleet switcher."""

    def __init__(
        self,
        *,
        fleet_directory: FleetSourceProvider | None = None,
        filter_type: OptimizerType | None = None,
        panel_settings: RexSettings | None = None,
    ) -> None:
        self.fleet_directory = fleet_directory or LocalFleetDirectory()
        self.panel_settings = panel_settings or RexSettings()
        self.active_tab: TuiTab = TuiTab.OVERVIEW
        self.show_runs: bool = False
        self.filter_type: OptimizerType | None = filter_type
        self.selected_run_index: int = 0
        self.selected_output_index: int = 0
        self.fleet: FleetSnapshot = FleetSnapshot(runs=())
        self.observation: RunObservation | None = None
        self._board: Board | None = None
        self._preview_text: str | None = None
        self._preview_error: str | None = None
        self._fence_run_id: QualifiedRunId | None = None
        self._fence_event_seq: int = 0
        self.candidate_details: CraftaxDetails | None = None
        self.pinned_cards: tuple[PinnedCard, ...] = ()

    def set_tab(self, tab: TuiTab) -> None:
        self.show_runs = False
        self.active_tab = tab

    def toggle_runs(self) -> None:
        self.show_runs = not self.show_runs

    def cycle_filter(self) -> OptimizerType | None:
        order: tuple[OptimizerType | None, ...] = (
            None,
            OptimizerType.SPECIALTY,
            OptimizerType.AUTORESEARCH,
        )
        idx = order.index(self.filter_type) if self.filter_type in order else 0
        self.filter_type = order[(idx + 1) % len(order)]
        self.selected_run_index = 0
        return self.filter_type

    def visible_runs(self) -> tuple[RunSummary, ...]:
        return tuple(
            r
            for r in self.fleet.runs
            if self.filter_type is None or r.optimizer_type is self.filter_type
        )

    def move_selection(self, delta: int) -> None:
        if self.show_runs:
            items = self.visible_runs()
            if items:
                self.selected_run_index = (self.selected_run_index + delta) % len(items)
        elif self.active_tab is TuiTab.OUTPUTS and self.observation and self.observation.outputs:
            count = len(self.observation.outputs)
            self.selected_output_index = (self.selected_output_index + delta) % count
            self._preview_text = None
            self._preview_error = None

    def move_run_selection(self, delta: int) -> None:
        items = self.visible_runs()
        if items:
            self.selected_run_index = (self.selected_run_index + delta) % len(items)

    def selected_run(self) -> RunSummary | None:
        items = self.visible_runs()
        if not items:
            return None
        clamped = max(0, min(self.selected_run_index, len(items) - 1))
        self.selected_run_index = clamped
        return items[clamped]

    def refresh_fleet(self) -> FleetSnapshot:
        self.fleet = self.fleet_directory.list_fleet()
        return self.fleet

    def apply_observation(self, obs: RunObservation, *, board_ref: Board | None = None) -> bool:
        """Apply an observation with a monotone sequence fence for the selected source and run."""
        run_id = obs.summary.qualified_run_id
        if self._fence_run_id != run_id:
            self._fence_run_id = run_id
            self._fence_event_seq = obs.event_seq
            self._preview_text = None
            self._preview_error = None
            self._board = board_ref
            self.candidate_details = None
        else:
            if self.observation is not None:
                reconciled = reconcile_run_observation(self.observation, obs)
                if reconciled is None:
                    return False
                obs = reconciled
            if obs.event_seq < self._fence_event_seq:
                return False
            self._fence_event_seq = max(self._fence_event_seq, obs.event_seq)
            if board_ref is not None:
                self._board = board_ref
        self.observation = obs
        if self._board is not None and obs.raw_visuals:
            self._board.apply_bundle(obs.raw_visuals)
        return True

    def mark_degraded(self, state: ConnectionState, detail: str) -> None:
        if self.observation is None:
            return
        self.observation = dataclasses.replace(
            self.observation,
            connection_state=state,
            connection_detail=detail,
        )

    def load_selected_output(self, source: RunSource) -> None:
        if self.observation is None or not self.observation.outputs:
            self._preview_text = None
            self._preview_error = None
            return
        idx = max(0, min(self.selected_output_index, len(self.observation.outputs) - 1))
        self.selected_output_index = idx
        artifact = self.observation.outputs[idx]
        try:
            self._preview_text = source.read_output(artifact)
            self._preview_error = None
        except (OSError, HillclimbError, ValueError) as exc:
            self._preview_text = None
            self._preview_error = str(exc)

    def heading_text(self) -> str:
        if self.observation is not None:
            return format_header(self.observation)
        return "hillclimb   no active run"

    def tab_bar_text(self) -> str:
        return format_tab_bar(self.active_tab, self.fleet, show_runs=self.show_runs)

    def render_tab_lines(
        self, tab: TuiTab, width: int, *, now_epoch_s: float | None = None
    ) -> list[Text]:
        """Purely render `tab` without mutating `active_tab` or `show_runs`."""
        return self._render_lines_for_tab(
            tab,
            show_runs=False,
            width=width,
            now_epoch_s=now_epoch_s,
        )

    def render_main_lines(
        self, width: int, *, now_epoch_s: float | None = None
    ) -> list[Text]:
        return self._render_lines_for_tab(
            self.active_tab,
            show_runs=self.show_runs,
            width=width,
            now_epoch_s=now_epoch_s,
        )

    def _render_lines_for_tab(
        self,
        tab: TuiTab,
        *,
        show_runs: bool,
        width: int,
        now_epoch_s: float | None = None,
    ) -> list[Text]:
        if show_runs or self.observation is None:
            return render_fleet_lines(
                self.fleet,
                selected_index=self.selected_run_index,
                width=width,
                filter_type=self.filter_type,
            )
        obs = self.observation
        if tab is TuiTab.OVERVIEW:
            if self._board is not None:
                from .run_header import render_objective_lines

                return [
                    *render_objective_lines(obs, width, full=True),
                    Text(""),
                    *self._board.lines(width),
                ]
            return render_overview_lines(obs, width=width, now_epoch_s=now_epoch_s)
        if tab is TuiTab.ALGO:
            worker_fields = self.panel_settings.selected_fields("workers")
            return render_workers_summary_lines(
                obs,
                width=width,
                worker_fields=",".join(worker_fields) if worker_fields is not None else None,
                evidence_fields=self.panel_settings.selected_fields("algorithm"),
                now_epoch_s=now_epoch_s,
            )
        if tab is TuiTab.RESEARCH_LOG:
            from .swarm_panels import is_swarm_findings_run

            log = render_research_log_lines(obs, width=width)
            if obs.requires_public_episode_count or is_swarm_findings_run(obs):
                research = [*render_research_lines(obs, width=width), Text("")] if obs.research else []
                return [
                    *research,
                    *render_candidates_lines(obs, width=width, details=self.candidate_details),
                    Text(""),
                    *log,
                ]
            return log
        if tab is TuiTab.EVENTS:
            return render_events_lines(obs, width=width)
        if tab is TuiTab.BOXES:
            lines = render_boxes_lines(obs, width=width, now_epoch_s=now_epoch_s)
            run_cards = tuple(
                card
                for card in self.pinned_cards
                if card.run_id in {obs.summary.run_id, obs.summary.run_reference}
            )
            if run_cards:
                lines = [
                    *lines,
                    Text(""),
                    *render_pinned_cards_panel(run_cards, width=width, run_id=obs.summary.run_id),
                ]
            return lines
        selected: OutputArtifact | None = None
        if obs.outputs:
            idx = max(0, min(self.selected_output_index, len(obs.outputs) - 1))
            selected = obs.outputs[idx]
        return render_outputs_lines(
            obs,
            selected_output=selected,
            preview_text=self._preview_text,
            preview_error=self._preview_error,
            width=width,
        )


def _pane_clock_bucket(
    tab: TuiTab | str,
    obs: RunObservation | None,
    now_wall: float,
    *,
    has_boxes: bool = False,
) -> int:
    """Return a 1s wall-clock memoization bucket when `tab` displays live-advancing clocks."""
    is_live = obs is not None and obs.summary.state in {
        RunLifecycleState.RUNNING,
        RunLifecycleState.PENDING,
    }
    disconnected = obs is not None and obs.connection_state is not ConnectionState.CONNECTED
    if (
        tab in {"ledger", "active_runs"}
        or (tab is TuiTab.BOXES and has_boxes)
        or (tab in {TuiTab.OVERVIEW, TuiTab.ALGO} and is_live)
        or disconnected
    ):
        return int(now_wall)
    return 0


def _live_slots_fingerprint(obs: RunObservation | None) -> tuple[Any, ...]:
    if obs is None:
        return ()
    return tuple(
        (
            s.slot_tag,
            s.turns,
            s.total_tokens,
            s.last_action,
            s.public_score,
            s.public_episodes,
            s.sandbox_phase,
            s.elapsed_seconds,
            s.cost_usd,
        )
        for s in obs.live_slots
    )


def _workers_fingerprint(obs: RunObservation | None) -> tuple[Any, ...]:
    if obs is None:
        return ()
    return tuple((w.worker_id, w.role, w.state) for w in obs.workers)


def apply_sse_stream_frame(
    controller: TuiController,
    stream_cursor: StreamCursor,
    frame: SseFrame,
    *,
    source_run_id: str,
    source_reference: str | None = None,
    board_ref: Board | None = None,
) -> tuple[bool, bool]:
    """Fold one parsed `SseFrame` into `controller.observation` with monotonic cursor checks.

    Returns `(applied, needs_snapshot_resync)`. Never performs network I/O.
    """
    raw_run_id = frame.data.get("run_id")
    if isinstance(raw_run_id, str) and raw_run_id.strip() and raw_run_id.strip() != source_run_id:
        return False, False

    obs = controller.observation
    if obs is None or obs.summary.run_id != source_run_id or (
        source_reference is not None and obs.summary.run_reference != source_reference
    ):
        return False, True

    disposition = stream_cursor.observe(
        source_reference or source_run_id,
        frame,
        allow_sparse=obs.sparse_event_sequences,
    )
    if disposition == "duplicate":
        return False, False
    if disposition == "gap":
        return False, True

    next_obs, frame_needs_resync = reduce_observation(obs, frame)
    applied = controller.apply_observation(next_obs, board_ref=board_ref)
    return applied, frame_needs_resync
