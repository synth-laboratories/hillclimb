"""Refresh loop, Temper Box tick evaluation, and dirty-pane ANSI rendering."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

from prompt_toolkit.formatted_text import ANSI
from rich.text import Text

from ..client import HillclimbError
from ..tui_model import (
    ConnectionState,
    QualifiedRunId,
    RunLifecycleState,
    RunObservation,
    RunSource,
    RunSummary,
    TuiTab,
)
from ..tui_project import render_runs_sidebar_lines
from ..tui_sources import observe_run_source
from ..tui_synth_v1 import SynthV1RunSource
from ..tui_theme import rich_lines_to_ansi
from .app_commands import run_and_drain_queue
from .app_fleet import fleet_panel_visible, render_fleet_pane
from .app_context import TuiSessionContext
from .app_controller import (
    _live_slots_fingerprint,
    _observation_box_rev,
    _observation_state_fp,
    _pane_clock_bucket,
    _workers_fingerprint,
)
from .app_status import ComposerMessage
from .app_stream import deliver_server_temper, is_active_preview
from .candidates import read_craftax_details
from .pi_mode import render_active_run_previews, render_pi_ledger_lines
from .stream_runtime import (
    commit_sqlite_temper_box_step,
    is_local_tui_box,
    periodic_snapshot_refresh_interval,
)

__all__ = ["refresh_loop"]


def _build_active_runs_lines(
    ctx: TuiSessionContext,
    obs_cur: Optional[RunObservation],
    target_width: int,
    now_wall_s: float,
) -> list[Text]:
    fleet = ctx.preview_fleet if ctx.preview_fleet is not None else ctx.controller.fleet
    selected = obs_cur.summary if obs_cur is not None else None
    entries: list[tuple[RunSummary, Optional[RunObservation]]] = []
    seen: set[QualifiedRunId] = set()
    candidates = fleet.runs
    selected_key = None
    if selected is not None:
        candidates = (*candidates, selected)
        selected_key = selected.qualified_run_id
    for summary in candidates:
        key = summary.qualified_run_id
        if key in seen:
            continue
        seen.add(key)
        observation = obs_cur if key == selected_key else ctx.preview_observations.get(key)
        latest = observation.summary if observation is not None else summary
        if is_active_preview(summary) and is_active_preview(latest):
            entries.append((latest, observation))
    return render_active_run_previews(
        entries,
        selected=selected,
        degraded=ConnectionState.DEGRADED in {fleet.local_status, fleet.cloud_status},
        width=target_width,
        now_epoch_s=now_wall_s,
        compact=ctx.pi_layout.is_compact,
        fields=ctx.rex_settings.selected_fields("preview"),
    )


def _evaluate_boxes_tick(
    ctx: TuiSessionContext, source: Optional[RunSource]
) -> tuple[bool, bool]:
    box_clock_tick = False
    box_events_emitted = False
    if ctx.controller.observation is None or not ctx.controller.observation.temper_boxes:
        return box_clock_tick, box_events_emitted
    only_ids: Optional[set[str]] = None
    if isinstance(source, SynthV1RunSource):
        tagged_local = {
            b.box_id
            for b in ctx.controller.observation.temper_boxes
            if is_local_tui_box(b)
        }
        if tagged_local:
            only_ids = tagged_local
        else:
            only_ids = {
                b.box_id
                for b in ctx.read_local_boxes_for_run(ctx.controller.observation.summary.run_id)
            }
    should_eval_boxes = only_ids is None or bool(only_ids)
    now_mono = time.monotonic()
    if not (should_eval_boxes and now_mono - ctx.box_eval_last_mono >= 1.0):
        return box_clock_tick, box_events_emitted

    ctx.box_eval_last_mono = now_mono
    box_clock_tick = True
    db_path = ctx.mcp_bridge._box_db_path()
    eval_obs, box_notifs, box_wakes = ctx.box_evaluator.evaluate(
        ctx.controller.observation,
        now_epoch_s=time.time(),
        commit_local_step=lambda next_state, receipt: commit_sqlite_temper_box_step(
            db_path, next_state, receipt
        ),
        only_box_ids=only_ids,
    )
    if ctx.box_evaluator.had_revision_conflict:
        ctx.local_boxes_dirty = True
    if eval_obs is not ctx.controller.observation:
        ctx.apply_box_observation(eval_obs)
    if box_notifs or box_wakes:
        box_events_emitted = True
    for box_name, notify in box_notifs:
        ctx.append("Box", f"⚡ [{box_name}] {notify.title}: {notify.message}")
    for box_name, wake in box_wakes:
        wake_prompt = f"[TemperBox: {box_name}] {wake.prompt}"
        if ctx.pi_agent.route is not None or ctx.pi_autoresearch:
            if ctx.active_cmd_task is None or ctx.active_cmd_task.done():
                ctx.append("Box", f"⏰ [{box_name}] {wake.title}: {wake.prompt}")
                ctx.active_cmd_task = ctx.track(
                    ctx.app.create_background_task(run_and_drain_queue(ctx, wake_prompt))
                )
            else:
                ctx.pending_queue.append(ComposerMessage(wake_prompt))
        else:
            ctx.append("Box", f"⏰ [{box_name}] {wake.title}: {wake.prompt}")
    return box_clock_tick, box_events_emitted


def _render_pi_panes(
    ctx: TuiSessionContext,
    obs_cur: Optional[RunObservation],
    cols_now: int,
    last_memo_box_rev: Optional[tuple[Any, ...]],
) -> tuple[bool, Optional[tuple[Any, ...]]]:
    rendered_any = False
    pi_layout = ctx.pi_layout
    controller = ctx.controller

    if pi_layout.top_tab == "active_runs" and pi_layout.top_shown:
        fleet = ctx.preview_fleet if ctx.preview_fleet is not None else controller.fleet
        right_cols = pi_layout.right_cols(cols_now) if pi_layout.right_effective(cols_now) else 0
        preview_width = max(24, cols_now - right_cols - 6)
        now_wall = time.time()
        selected = obs_cur.summary if obs_cur is not None else None
        preview_key = (
            ctx.preview_revision,
            fleet.runs,
            selected,
            obs_cur.event_seq if obs_cur else 0,
            obs_cur.live_slots if obs_cur else (),
            preview_width,
            int(now_wall),
            pi_layout.is_compact,
        )

        def _render_previews() -> tuple[ANSI, str]:
            lines = _build_active_runs_lines(ctx, obs_cur, preview_width, now_wall)
            return rich_lines_to_ansi(lines, width=preview_width), "\n".join(
                line.plain for line in lines
            )

        ctx.preview_ansi, preview_plain, was_preview = ctx.pane_memo.get_or_render(
            "active_runs", preview_key, _render_previews
        )
        ctx.last_rendered_text["active_runs"] = preview_plain
        rendered_any = rendered_any or was_preview

    if obs_cur is None:
        full_width_side = pi_layout.right_full_width(cols_now)
        show_side = pi_layout.right_effective(cols_now) or full_width_side
        if show_side and (
            pi_layout.right_special_tab == "active_runs"
            or (pi_layout.right_bottom_shown and pi_layout.right_bottom_tab == "active_runs")
        ):
            right_cols = (
                max(1, cols_now - 5)
                if full_width_side
                else max(24, pi_layout.right_cols(cols_now) - 5)
            )
            now_wall = time.time()
            fleet = ctx.preview_fleet if ctx.preview_fleet is not None else controller.fleet
            ar_key = (
                "no_obs_active_runs",
                ctx.preview_revision,
                fleet.runs,
                right_cols,
                int(now_wall),
                pi_layout.is_compact,
            )
            if pi_layout.right_special_tab == "active_runs":

                def _render_side_ar() -> tuple[ANSI, str]:
                    lines = _build_active_runs_lines(ctx, obs_cur, right_cols, now_wall)
                    return rich_lines_to_ansi(lines, width=right_cols), "\n".join(
                        line.plain for line in lines
                    )

                ctx.side_ansi, side_plain, was_side = ctx.pane_memo.get_or_render(
                    "right", ar_key, _render_side_ar
                )
                ctx.last_rendered_text["right"] = side_plain
                rendered_any = rendered_any or was_side
            if pi_layout.right_bottom_shown and pi_layout.right_bottom_tab == "active_runs":

                def _render_rb_ar() -> tuple[ANSI, str]:
                    lines = _build_active_runs_lines(ctx, obs_cur, right_cols, now_wall)
                    return rich_lines_to_ansi(lines, width=right_cols), "\n".join(
                        line.plain for line in lines
                    )

                ctx.side_bottom_ansi, rb_plain, was_rb = ctx.pane_memo.get_or_render(
                    "right_bottom", ar_key, _render_rb_ar
                )
                ctx.last_rendered_text["right_bottom"] = rb_plain
                rendered_any = rendered_any or was_rb
        return rendered_any, last_memo_box_rev

    now_wall = time.time()
    vis_runs = controller.visible_runs()
    run_pos = (
        (max(0, min(controller.selected_run_index, len(vis_runs) - 1)) + 1, len(vis_runs))
        if vis_runs
        else None
    )
    full_width_side = pi_layout.right_full_width(cols_now)
    show_side = pi_layout.right_effective(cols_now) or full_width_side
    if full_width_side:
        left_cols = cols_now
        right_cols = max(1, cols_now - 5)
    elif show_side:
        r_w = pi_layout.right_cols(cols_now)
        left_cols = max(42, cols_now - r_w - 1)
        right_cols = max(24, r_w - 5)
    else:
        left_cols = cols_now
        right_cols = 0
    ledger_width = max(40, left_cols - 6)
    box_rev = _observation_box_rev(obs_cur)
    boxes_strip_on = pi_layout.strip_shown("boxes_strip")
    if (
        last_memo_box_rev is not None
        and last_memo_box_rev != box_rev
        and controller.active_tab is not TuiTab.BOXES
    ):
        ctx.last_rendered_text["boxes"] = ""
    last_memo_box_rev = box_rev

    is_live = obs_cur.summary.state in {
        RunLifecycleState.RUNNING,
        RunLifecycleState.PENDING,
    }
    slots_fp = _live_slots_fingerprint(obs_cur)
    workers_fp = _workers_fingerprint(obs_cur)
    clock_bucket = (
        int(now_wall)
        if is_live or obs_cur.connection_state is not ConnectionState.CONNECTED
        else 0
    )
    state_fp = _observation_state_fp(obs_cur)
    ledger_key = (
        obs_cur.summary.qualified_run_id,
        obs_cur.event_seq,
        ledger_width,
        ctx.pi_expanded,
        TuiTab.OVERVIEW,
        box_rev,
        boxes_strip_on,
        run_pos,
        obs_cur.connection_state,
        obs_cur.connection_detail,
        obs_cur.summary.state,
        obs_cur.budget.spent_usd,
        obs_cur.budget.tokens_total,
        obs_cur.dev_score,
        obs_cur.last_event_at_epoch_s,
        state_fp,
        slots_fp,
        workers_fp,
        clock_bucket,
        pi_layout.is_compact,
    )

    def _render_ledger() -> tuple[ANSI, str]:
        lines = render_pi_ledger_lines(
            obs_cur,
            expanded=ctx.pi_expanded,
            width=ledger_width,
            now_epoch_s=now_wall,
            run_position=run_pos,
            compact=pi_layout.is_compact,
            preview_fields=ctx.rex_settings.selected_fields("preview"),
            show_boxes=boxes_strip_on,
        )
        return rich_lines_to_ansi(lines, width=ledger_width), "\n".join(
            line.plain for line in lines
        )

    ctx.board_ansi, ledger_plain, was_ledger = ctx.pane_memo.get_or_render(
        "ledger", ledger_key, _render_ledger
    )
    ctx.last_rendered_text["ledger"] = ledger_plain
    rendered_any = rendered_any or was_ledger

    if not show_side:
        return rendered_any, last_memo_box_rev

    right_special = pi_layout.right_special_tab
    right_tab = right_special if right_special is not None else controller.active_tab
    side_clock = _pane_clock_bucket(
        right_tab, obs_cur, now_wall, has_boxes=bool(obs_cur.temper_boxes)
    )
    outputs_fp = (
        (
            controller.selected_output_index,
            len(controller._preview_text or ""),
            controller._preview_error,
        )
        if right_special is None and controller.active_tab is TuiTab.OUTPUTS
        else None
    )
    fleet_fp_side = (
        tuple((r.run_id, r.state, r.best_score, r.spent_usd) for r in controller.fleet.runs)
        if (controller.show_runs or right_special == "active_runs")
        else ()
    )
    right_shared = (
        box_rev,
        boxes_strip_on,
        controller.show_runs,
        controller.selected_run_index,
        controller.filter_type,
        obs_cur.connection_state,
        obs_cur.summary.state,
        slots_fp,
        workers_fp,
        fleet_fp_side,
        outputs_fp,
        controller.candidate_details,
    )
    right_key = (
        obs_cur.summary.qualified_run_id,
        obs_cur.event_seq,
        right_cols,
        ctx.pi_expanded,
        right_tab,
        *right_shared,
        ctx.preview_revision if right_special == "active_runs" else 0,
        run_pos if right_special == "ledger" else None,
        pi_layout.is_compact,
        side_clock,
        state_fp,
    )

    def _render_side() -> tuple[ANSI, str]:
        if right_special == "ledger":
            lines = render_pi_ledger_lines(
                obs_cur,
                expanded=ctx.pi_expanded,
                width=right_cols,
                now_epoch_s=now_wall,
                run_position=run_pos,
                compact=pi_layout.is_compact,
                preview_fields=ctx.rex_settings.selected_fields("preview"),
                show_boxes=boxes_strip_on,
            )
        elif right_special == "active_runs":
            lines = _build_active_runs_lines(ctx, obs_cur, right_cols, now_wall)
        else:
            lines = controller.render_main_lines(right_cols, now_epoch_s=now_wall)
        return rich_lines_to_ansi(lines, width=right_cols), "\n".join(
            line.plain for line in lines
        )

    ctx.side_ansi, side_plain, was_side = ctx.pane_memo.get_or_render(
        "right", right_key, _render_side
    )
    ctx.last_rendered_text["right"] = side_plain
    if right_special is None and controller.active_tab is TuiTab.BOXES:
        ctx.last_rendered_text["boxes"] = side_plain
    rendered_any = rendered_any or was_side

    if pi_layout.right_bottom_shown:
        rb_tab = pi_layout.right_bottom_tab
        rb_clock = _pane_clock_bucket(
            rb_tab, obs_cur, now_wall, has_boxes=bool(obs_cur.temper_boxes)
        )
        rb_key = (
            obs_cur.summary.qualified_run_id,
            obs_cur.event_seq,
            right_cols,
            ctx.pi_expanded,
            rb_tab,
            *right_shared,
            ctx.preview_revision if rb_tab == "active_runs" else 0,
            run_pos if rb_tab == "ledger" else None,
            pi_layout.is_compact,
            rb_clock,
            state_fp,
        )

        def _render_side_bottom() -> tuple[ANSI, str]:
            if rb_tab == "ledger":
                lines = render_pi_ledger_lines(
                    obs_cur,
                    expanded=ctx.pi_expanded,
                    width=right_cols,
                    now_epoch_s=now_wall,
                    run_position=run_pos,
                    compact=pi_layout.is_compact,
                    preview_fields=ctx.rex_settings.selected_fields("preview"),
                    show_boxes=boxes_strip_on,
                )
            elif rb_tab == "active_runs":
                lines = _build_active_runs_lines(ctx, obs_cur, right_cols, now_wall)
            else:
                assert isinstance(rb_tab, TuiTab)
                lines = controller.render_tab_lines(rb_tab, right_cols, now_epoch_s=now_wall)
            return rich_lines_to_ansi(lines, width=right_cols), "\n".join(
                line.plain for line in lines
            )

        ctx.side_bottom_ansi, rb_plain, was_rb = ctx.pane_memo.get_or_render(
            "right_bottom", rb_key, _render_side_bottom
        )
        ctx.last_rendered_text["right_bottom"] = rb_plain
        if rb_tab is TuiTab.BOXES:
            ctx.last_rendered_text["boxes"] = rb_plain
        rendered_any = rendered_any or was_rb

    return rendered_any, last_memo_box_rev


def _render_classic_panes(
    ctx: TuiSessionContext,
    obs_cur: Optional[RunObservation],
    cols_now: int,
) -> bool:
    controller = ctx.controller
    width = ctx.divider.columns or (cols_now // 2)
    active_id = obs_cur.summary.run_reference if obs_cur else None
    rendered_any = False

    sidebar_w = max(24, cols_now - width - 2)
    fleet_fp = tuple((r.qualified_run_id, r.state, r.best_score) for r in controller.fleet.runs)
    runs_key = (
        active_id,
        0,
        sidebar_w,
        False,
        controller.active_tab,
        controller.selected_run_index,
        controller.filter_type,
        fleet_fp,
    )
    ctx.runs_ansi, _, was_runs = ctx.pane_memo.get_or_render(
        "runs",
        runs_key,
        lambda: (
            rich_lines_to_ansi(
                render_runs_sidebar_lines(
                    controller.fleet,
                    selected_index=controller.selected_run_index,
                    active_run_id=active_id,
                    filter_type=controller.filter_type,
                ),
                width=sidebar_w,
            ),
            "",
        ),
    )
    rendered_any = rendered_any or was_runs

    main_w = max(20, width - 2)
    box_rev = _observation_box_rev(obs_cur)
    now_wall = time.time()
    slots_fp = _live_slots_fingerprint(obs_cur)
    workers_fp = _workers_fingerprint(obs_cur)
    side_clock = _pane_clock_bucket(
        controller.active_tab, obs_cur, now_wall, has_boxes=bool(box_rev)
    )
    main_state_fp = _observation_state_fp(obs_cur)
    main_key = (
        active_id,
        obs_cur.event_seq if obs_cur is not None else 0,
        main_w,
        False,
        controller.active_tab,
        box_rev,
        controller.show_runs,
        controller.selected_run_index,
        controller.selected_output_index,
        len(controller._preview_text or ""),
        controller._preview_error,
        controller.candidate_details if controller.active_tab is TuiTab.RESEARCH_LOG else None,
        controller.filter_type,
        obs_cur.connection_state if obs_cur is not None else None,
        obs_cur.summary.state if obs_cur is not None else None,
        slots_fp,
        workers_fp,
        side_clock,
        main_state_fp,
    )

    def _render_main() -> tuple[ANSI, str]:
        lines = controller.render_main_lines(main_w, now_epoch_s=now_wall)
        return rich_lines_to_ansi(lines, width=main_w), "\n".join(line.plain for line in lines)

    ctx.board_ansi, main_plain, was_main = ctx.pane_memo.get_or_render(
        "main", main_key, _render_main
    )
    if controller.active_tab is TuiTab.BOXES:
        ctx.last_rendered_text["boxes"] = main_plain
    return rendered_any or was_main


async def refresh_loop(ctx: TuiSessionContext) -> None:
    """Coordinate snapshot resyncs, Temper Box evaluations, candidate reads, and memoized repaints."""
    observed_receipts: dict[str, str] = {}
    last_fleet_refresh = 0.0
    last_snapshot_poll = time.monotonic()
    last_memo_box_rev: Optional[tuple[Any, ...]] = None
    last_candidate_request: tuple[str, str] | None = None
    retry_candidate_at = 0.0
    while True:
        source = ctx.active_source
        try:
            if source is not None and not ctx.snapshot_dirty.is_set():
                poll_interval = periodic_snapshot_refresh_interval(ctx.controller.observation)
                if (
                    poll_interval is not None
                    and (time.monotonic() - last_snapshot_poll) >= poll_interval
                ):
                    ctx.snapshot_dirty.set()
            if ctx.snapshot_dirty.is_set():
                ctx.snapshot_dirty.clear()
                last_snapshot_poll = time.monotonic()
                if last_snapshot_poll - last_fleet_refresh >= 3.0 or not ctx.controller.fleet.runs:
                    await asyncio.to_thread(ctx.controller.refresh_fleet)
                    last_fleet_refresh = time.monotonic()
                source = ctx.active_source
                if source is not None:

                    def _observe_borrowed(target_src: RunSource) -> RunObservation:
                        with ctx.stream_supervisor.borrow_source(target_src):
                            return observe_run_source(target_src)

                    obs = await asyncio.to_thread(_observe_borrowed, source)
                    if ctx.active_source is not source:
                        ctx.close_retired_sources()
                        ctx.snapshot_dirty.set()
                        continue
                    ctx.local_boxes_dirty = False
                    obs = ctx.merge_local_boxes(obs, from_gateway=True)
                    reference = obs.summary.run_reference
                    previous = ctx.controller.observation
                    previous_sequence = ctx.stream_cursor.last_seq(reference)
                    ctx.stream_cursor.seed_observation(obs)
                    accepted = ctx.controller.apply_observation(obs, board_ref=ctx.board_ref)
                    ctx.session_state.sync_observation(ctx.controller.observation)
                    if (
                        ctx.controller.observation is not None
                        and ctx.controller.observation.summary.run_id == obs.summary.run_id
                        and ctx.controller.observation.temper_boxes != obs.temper_boxes
                    ):
                        ctx.sync_local_boxes_now()
                    if (
                        accepted
                        and isinstance(source, SynthV1RunSource)
                        and previous is not None
                        and previous.summary.run_reference == reference
                    ):
                        for frame in ctx.server_wake_consumer.snapshot_frames(
                            obs,
                            previous_sequence,
                            previous=previous,
                        ):
                            deliver_server_temper(ctx, frame, reference)
                    for receipt in reversed(obs.inbox):
                        if observed_receipts.get(receipt.op_id) != receipt.status:
                            detail = f"  {receipt.reason}" if receipt.reason else ""
                            ctx.append("Queue", f"{receipt.op_id}  {receipt.status}{detail}")
                    observed_receipts = {r.op_id: r.status for r in obs.inbox}
                ctx.close_retired_sources()
            elif ctx.local_boxes_dirty and ctx.controller.observation is not None:
                ctx.sync_local_boxes_now()

            box_clock_tick, box_events_emitted = _evaluate_boxes_tick(ctx, source)

            obs = ctx.controller.observation
            checkpoint = obs.best_public_checkpoint if obs is not None else None
            showing_candidates = ctx.controller.active_tab is TuiTab.RESEARCH_LOG or (
                ctx.pi_autoresearch
                and ctx.pi_layout.right_bottom_shown
                and ctx.pi_layout.right_bottom_tab is TuiTab.RESEARCH_LOG
            )
            if (
                source is not None
                and obs is not None
                and checkpoint is not None
                and checkpoint.report_output_id is not None
                and showing_candidates
            ):
                request = (obs.summary.run_reference, checkpoint.report_output_id)
                if request != last_candidate_request or time.monotonic() >= retry_candidate_at:
                    last_candidate_request = request
                    details = await asyncio.to_thread(
                        read_craftax_details,
                        obs,
                        ctx.controller.candidate_details,
                        read_output=source.read_output,
                        local_fallback=False,
                    )
                    if ctx.active_source is source:
                        ctx.controller.candidate_details = details
                    retry_candidate_at = time.monotonic() + 5.0

            cols_now = ctx.app.output.get_size().columns
            obs_cur = ctx.controller.observation
            ctx.sync_terminal_title()
            ctx.sync_osc_status()
            if ctx.pi_autoresearch:
                ctx.sync_pi_focus()
                rendered_any, last_memo_box_rev = _render_pi_panes(
                    ctx, obs_cur, cols_now, last_memo_box_rev
                )
                if fleet_panel_visible(ctx):
                    rendered_any = render_fleet_pane(ctx, cols_now) or rendered_any
            else:
                rendered_any = _render_classic_panes(ctx, obs_cur, cols_now)

            if (
                rendered_any
                or box_clock_tick
                or box_events_emitted
                or ctx.pi_busy_started_at is not None
                or ctx.compaction_started_at is not None
            ):
                ctx.app.invalidate()
        except asyncio.CancelledError:
            raise
        except (ValueError, HillclimbError, OSError, RuntimeError) as error:
            ctx.close_retired_sources()
            if ctx.active_source is not source:
                ctx.snapshot_dirty.set()
                continue
            ctx.controller.mark_degraded(ConnectionState.DEGRADED, str(error))
            ctx.sync_osc_status()
            width = ctx.divider.columns or (ctx.app.output.get_size().columns // 2)
            ctx.board_ansi = rich_lines_to_ansi(
                ctx.controller.render_main_lines(max(20, width - 2)),
                width=max(20, width - 2),
            )
            ctx.app.invalidate()
        ctx.ui_dirty.clear()
        wait_s = (
            0.12
            if (ctx.pi_busy_started_at is not None or ctx.compaction_started_at is not None)
            else 1.0
        )
        d_task = asyncio.create_task(ctx.snapshot_dirty.wait())
        u_task = asyncio.create_task(ctx.ui_dirty.wait())
        try:
            await asyncio.wait(
                {d_task, u_task}, timeout=wait_s, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for t in (d_task, u_task):
                if not t.done():
                    t.cancel()
