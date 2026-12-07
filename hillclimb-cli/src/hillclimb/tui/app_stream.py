"""SSE event streaming loop, server Temper Box delivery, and active-run preview poller."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import dataclasses
import logging
import sqlite3
import time
from typing import Optional

import httpx

from ..client import HillclimbError
from ..diagnostics_log import format_diagnostic_fields
from ..gateway_observation import ObservationRateLimit, _is_missing_route_404
from ..tui_model import (
    ConnectionState,
    RunLifecycleState,
    RunObservation,
    RunSource,
    RunSummary,
)
from ..tui_sources import (
    LocalUdsRunSource,
    MultiSourceFleetManager,
    observe_run_source,
    source_run_reference,
)
from ..tui_synth_v1 import SynthV1FleetDirectory, SynthV1RunSource
from .app_commands import run_and_drain_queue
from .app_context import TuiSessionContext
from .app_controller import apply_sse_stream_frame
from .app_fleet import fleet_panel_visible
from .app_status import ComposerMessage
from .fleet_panel import select_fleet_panel
from .observation_feed import SSE_STREAM_TIMEOUT, event_reader_options
from .stream_protocol import SseFrame, SseFrameParser, SseProtocolError
from .stream_runtime import merge_local_temper_boxes, should_continue_sse_stream

__all__ = [
    "active_runs_visible",
    "deliver_server_temper",
    "events_loop",
    "is_active_preview",
    "observe_preview",
    "refresh_fleet_panel",
    "refresh_previews",
]

_LOGGER = logging.getLogger(__name__)


def deliver_server_temper(ctx: TuiSessionContext, frame: SseFrame, reference: str) -> None:
    """Deliver server-originated Temper Box notifications and wake prompts from an SSE frame."""
    notifications, wakes = ctx.server_wake_consumer.consume_frame(
        frame, source_reference=reference
    )
    for box_name, notify in notifications:
        ctx.append("Box", f"⚡ [{box_name}] {notify.title}: {notify.message}")
    for box_name, wake in wakes:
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
    if (notifications or wakes) and ctx.pi_autoresearch:
        try:
            ctx.persist_session()
        except OSError as exc:
            _LOGGER.debug("Best-effort session persist after Temper wake failed: %s", exc)


async def _stream_single_run(
    ctx: TuiSessionContext, source: RunSource, gen: int
) -> tuple[bool, bool, bool, bool]:
    """Stream one SSE connection; returns `(ended_cleanly, applied_healthy, error_frame, non_retryable)`."""
    parser = SseFrameParser()
    reference = source_run_reference(source)
    profile = getattr(source, "source_profile", None)
    streaming = profile is None or profile.capabilities.streaming
    applied_any = False
    error_frame_seen = False
    non_retryable = False
    with ctx.stream_supervisor.borrow_source(source):
        if isinstance(source, SynthV1RunSource) and streaming:
            run_id = source.run_id
            is_direct_upstream = getattr(source, "observer_socket", None) is None
            if is_direct_upstream:
                if source.is_route_unsupported("events_sse"):
                    return False, False, False, True
                backoff_remaining = source._rate_limit_backoff_for_endpoint().remaining_seconds()
                if backoff_remaining > 0:
                    raise ObservationRateLimit(retry_after_seconds=backoff_remaining)
            reader_options, events_path = event_reader_options(source)
            headers = {
                "Accept": "text/event-stream",
                "Last-Event-ID": ctx.stream_cursor.last_event_id(reference),
            }
            resync_pending = False
            async with httpx.AsyncClient(**reader_options, timeout=SSE_STREAM_TIMEOUT) as reader:
                async with reader.stream("GET", events_path, headers=headers) as response:
                    if (
                        getattr(source, "observer_socket", None) is not None
                        and response.status_code == 409
                    ):
                        ctx.stream_cursor.reset(reference, ctx.stream_cursor.last_seq(reference))
                    if response.status_code == 429:
                        if is_direct_upstream:
                            raise source._rate_limit_backoff_for_endpoint().record_rate_limit(
                                response,
                                endpoint=source.endpoint.url.rstrip("/"),
                                run_id=run_id,
                                path=events_path,
                            )
                        raise ObservationRateLimit(response)
                    if response.status_code == 404 and is_direct_upstream:
                        await response.aread()
                        if _is_missing_route_404(response):
                            source.mark_route_unsupported("events_sse")
                            return False, applied_any, False, True
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").strip().lower()
                    if content_type and "text/event-stream" not in content_type:
                        raise SseProtocolError(
                            f"Gateway event stream returned non-SSE content-type {content_type!r}"
                        )
                    async for line in response.aiter_lines():
                        if ctx.active_source is not source or ctx.stream_generation != gen:
                            return False, applied_any, error_frame_seen, non_retryable
                        try:
                            frame = parser.feed_line(line)
                        except SseProtocolError as error:
                            ctx.controller.mark_degraded(ConnectionState.DEGRADED, str(error))
                            ctx.request_repaint()
                            if not resync_pending:
                                resync_pending = True
                                ctx.snapshot_dirty.set()
                            continue
                        if frame is None:
                            continue
                        is_error_frame = frame.event.strip().lower() == "error"
                        applied, needs_resync = apply_sse_stream_frame(
                            ctx.controller,
                            ctx.stream_cursor,
                            frame,
                            source_run_id=run_id,
                            source_reference=reference,
                            board_ref=ctx.board_ref,
                        )
                        if is_error_frame:
                            error_frame_seen = True
                            if frame.data.get("retryable") is False:
                                non_retryable = True
                            if applied:
                                ctx.session_state.sync_observation(ctx.controller.observation)
                                ctx.request_repaint()
                            if needs_resync and not resync_pending and not non_retryable:
                                resync_pending = True
                                ctx.snapshot_dirty.set()
                            break
                        if applied:
                            applied_any = True
                            ctx.session_state.sync_observation(ctx.controller.observation)
                            deliver_server_temper(ctx, frame, reference)
                            ctx.request_repaint()
                        if needs_resync and not resync_pending:
                            resync_pending = True
                            ctx.snapshot_dirty.set()
                        elif applied and not needs_resync:
                            resync_pending = False
            return (not error_frame_seen), applied_any, error_frame_seen, non_retryable
        if isinstance(source, LocalUdsRunSource) and streaming:
            transport = httpx.AsyncHTTPTransport(uds=str(source.run.socket))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://localhost", trust_env=False
            ) as reader:
                async with reader.stream(
                    "GET",
                    "/v1/events",
                    headers={"Last-Event-ID": ctx.stream_cursor.last_event_id(reference)},
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if ctx.active_source is not source or ctx.stream_generation != gen:
                            return False, applied_any, False, False
                        frame = parser.feed_line(line)
                        if frame is not None and frame.id_seq is not None:
                            applied_any = True
                            ctx.stream_cursor.seed(reference, frame.id_seq)
                        if line.startswith("id:") or frame is not None:
                            ctx.snapshot_dirty.set()
            return True, applied_any, False, False
        if not should_continue_sse_stream(ctx.controller.observation, stream_ended_cleanly=True):
            return True, True, False, False
        await asyncio.sleep(1.5)
        if ctx.active_source is source and ctx.stream_generation == gen:
            ctx.snapshot_dirty.set()
        return False, True, False, False


async def events_loop(ctx: TuiSessionContext) -> None:
    """Maintain the active run's live SSE stream with exponential backoff and clean cutovers."""
    sse_backoff_seconds = 1.0
    last_backoff_key: tuple[int, int] | None = None
    try:
        while True:
            ctx.stream_wake_event.clear()
            source = ctx.active_source
            if source is None:
                sse_backoff_seconds = 1.0
                last_backoff_key = None
                await ctx.stream_wake_event.wait()
                continue
            gen = ctx.stream_generation
            reference = source_run_reference(source)
            if ctx.stream_supervisor.is_terminal_stream_settled(
                ctx.controller.observation, reference=reference, generation=gen
            ):
                await ctx.stream_wake_event.wait()
                continue
            if not should_continue_sse_stream(ctx.controller.observation, stream_ended_cleanly=True):
                ctx.stream_supervisor.mark_terminal_stream_settled(reference, gen)
                await ctx.stream_wake_event.wait()
                continue
            backoff_key = (id(source), gen)
            if backoff_key != last_backoff_key:
                sse_backoff_seconds = 1.0
                last_backoff_key = backoff_key
            task = ctx.track(asyncio.create_task(_stream_single_run(ctx, source, gen)))
            ctx.active_stream_task = task
            ended_cleanly = False
            polling_sse_backoff_s = 1.0
            applied_any = False
            error_frame_seen = False
            non_retryable = False
            rate_limit_wait: float | None = None
            try:
                await asyncio.wait({task})
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        raise exc
                    ended_cleanly, applied_any, error_frame_seen, non_retryable = task.result()
            except (
                httpx.HTTPError,
                OSError,
                ValueError,
                RuntimeError,
                SseProtocolError,
                ObservationRateLimit,
            ) as error:
                src_run_id = getattr(source, "run_id", None)
                src_endpoint = getattr(getattr(source, "endpoint", None), "url", None)
                if isinstance(error, ObservationRateLimit):
                    rate_limit_wait = error.retry_after_seconds
                elif isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429:
                    if (
                        isinstance(source, SynthV1RunSource)
                        and getattr(source, "observer_socket", None) is None
                    ):
                        rl = source._rate_limit_backoff_for_endpoint().record_rate_limit(
                            error.response,
                            endpoint=str(src_endpoint).rstrip("/") if src_endpoint else None,
                            run_id=src_run_id,
                        )
                    else:
                        rl = ObservationRateLimit(error.response)
                    rate_limit_wait = rl.retry_after_seconds
                if _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.disconnected",
                            run_id=src_run_id,
                            endpoint=str(src_endpoint).rstrip("/") if src_endpoint else None,
                            source="tui_events_loop",
                            code=type(error).__name__,
                            retry_after_seconds=rate_limit_wait,
                            reason=str(error),
                        )
                    )
                if ctx.active_source is source and ctx.stream_generation == gen:
                    is_polling_unsupported = bool(
                        ctx.controller.observation is not None
                        and ctx.controller.observation.unfenced_poll
                        and (
                            isinstance(error, SseProtocolError)
                            or (
                                isinstance(error, httpx.HTTPStatusError)
                                and error.response.status_code in {404, 405, 406, 501, 503}
                            )
                        )
                    )
                    if is_polling_unsupported:
                        polling_sse_backoff_s = 15.0
                    else:
                        ctx.controller.mark_degraded(ConnectionState.RECONNECTING, str(error))
                    ctx.request_repaint()
                    if rate_limit_wait is None:
                        ctx.snapshot_dirty.set()
            finally:
                if ctx.active_stream_task is task:
                    ctx.active_stream_task = None

            if ctx.active_source is source and ctx.stream_generation == gen:
                if not should_continue_sse_stream(
                    ctx.controller.observation, stream_ended_cleanly=ended_cleanly
                ):
                    ctx.stream_supervisor.mark_terminal_stream_settled(reference, gen)
                    await ctx.stream_wake_event.wait()
                    continue
                src_run_id = getattr(source, "run_id", None)
                src_endpoint = getattr(getattr(source, "endpoint", None), "url", None)
                if non_retryable:
                    if _LOGGER.isEnabledFor(logging.WARNING):
                        _LOGGER.warning(
                            format_diagnostic_fields(
                                "sse.fallback_to_polling",
                                run_id=src_run_id,
                                endpoint=str(src_endpoint).rstrip("/") if src_endpoint else None,
                                source="tui_events_loop",
                                code="non_retryable_stream_error",
                                reason="non-retryable SSE stream error; suspending SSE reconnect loop",
                            )
                        )
                    await ctx.stream_wake_event.wait()
                    continue
                healthy = applied_any and not error_frame_seen and rate_limit_wait is None
                if healthy:
                    sse_backoff_seconds = 1.0
                elif error_frame_seen:
                    sse_backoff_seconds = min(15.0, max(sse_backoff_seconds * 2.0, 5.0))
                wait_seconds = (
                    rate_limit_wait
                    if rate_limit_wait is not None
                    else max(sse_backoff_seconds, polling_sse_backoff_s)
                )
                if not healthy and _LOGGER.isEnabledFor(logging.WARNING):
                    _LOGGER.warning(
                        format_diagnostic_fields(
                            "sse.reconnect_backoff",
                            run_id=src_run_id,
                            endpoint=str(src_endpoint).rstrip("/") if src_endpoint else None,
                            source="tui_events_loop",
                            code="sse_backoff",
                            wait_seconds=wait_seconds,
                            error_frame=error_frame_seen,
                            reason=f"reconnecting TUI SSE stream after {wait_seconds:.2f}s backoff",
                        )
                    )
                if not healthy and not error_frame_seen:
                    sse_backoff_seconds = min(15.0, sse_backoff_seconds * 2.0)
                with suppress(asyncio.TimeoutError):
                    async with asyncio.timeout(wait_seconds):
                        await ctx.stream_wake_event.wait()
                if (
                    rate_limit_wait is None
                    and isinstance(source, SynthV1RunSource)
                    and ctx.active_source is source
                    and ctx.stream_generation == gen
                    and should_continue_sse_stream(
                        ctx.controller.observation, stream_ended_cleanly=ended_cleanly
                    )
                    and source._rate_limit_backoff_for_endpoint().remaining_seconds() <= 0
                ):
                    ctx.snapshot_dirty.set()
    except asyncio.CancelledError:
        task = ctx.active_stream_task
        if task is not None and not task.done():
            task.cancel()
        raise


def observe_preview(
    ctx: TuiSessionContext, summary: RunSummary, *, include_local_boxes: bool = True,
) -> Optional[RunObservation]:
    try:
        source = ctx.controller.fleet_directory.open_source(summary)
        try:
            obs_preview = observe_run_source(source)
        finally:
            source.close()
    except (HillclimbError, OSError, ValueError):
        return None
    if include_local_boxes:
        local_snaps = ctx.read_local_boxes_for_run(obs_preview.summary.run_id)
        if local_snaps:
            return merge_local_temper_boxes(obs_preview, local_snaps)
    return obs_preview


def is_active_preview(summary: RunSummary) -> bool:
    return not summary.state.is_terminal and summary.state is not RunLifecycleState.IN_DOUBT


def active_runs_visible(ctx: TuiSessionContext, cols: int | None = None) -> bool:
    width_cols = (
        cols if cols is not None else (ctx.app.output.get_size().columns if ctx.app is not None else 120)
    )
    full_width_side = ctx.pi_layout.right_full_width(width_cols)
    if not full_width_side and ctx.pi_layout.top_shown and ctx.pi_layout.top_tab == "active_runs":
        return True
    if not (ctx.pi_layout.right_effective(width_cols) or full_width_side):
        return False
    return ctx.pi_layout.right_special_tab == "active_runs" or (
        ctx.pi_layout.right_bottom_shown and ctx.pi_layout.right_bottom_tab == "active_runs"
    )


async def refresh_fleet_panel(ctx: TuiSessionContext) -> None:
    """Reload the Temper Fleet definition, fleet rows, and due run observations."""
    try:
        definitions = await asyncio.to_thread(ctx.mcp_bridge.read_fleet_temper_boxes)
    except (HillclimbError, OSError, sqlite3.Error, ValueError):
        ctx.fleet_panel_definition_unavailable = True
    else:
        ctx.fleet_panel_definition_unavailable = False
        ctx.fleet_panel_definition = select_fleet_panel(definitions)
    definition = ctx.fleet_panel_definition
    ctx.request_repaint()
    if ctx.fleet_panel_definition_unavailable or definition is None or definition.phase == "paused":
        return
    directory = ctx.controller.fleet_directory
    history_options = (
        {"include_history": True}
        if isinstance(directory, (MultiSourceFleetManager, SynthV1FleetDirectory))
        else {}
    )
    cache = ctx.fleet_panel_cache
    try:
        fleet = await asyncio.to_thread(directory.list_fleet, live_only=False, **history_options)
    except (HillclimbError, OSError, ValueError):
        cache.mark_sources_unavailable()
    else:
        cache.update_fleet(fleet)
    ctx.fleet_panel_revision += 1
    ctx.request_repaint()
    if not fleet_panel_visible(ctx) or ctx.preview_wake.is_set():
        return
    batch = cache.due(definition.params["selection"])
    if batch:
        observations = await asyncio.gather(*(
            asyncio.to_thread(observe_preview, ctx, run, include_local_boxes=False) for run in batch
        ))
        checked_at = time.time()
        for run, observed in zip(batch, observations, strict=True):
            cache.update_observation(run.qualified_run_id, observed, now_epoch_s=checked_at)
        ctx.fleet_panel_revision += 1
        ctx.request_repaint()


async def refresh_previews(ctx: TuiSessionContext) -> None:
    """Periodically refresh lightweight observations for the Pi active-runs preview pane."""
    while True:
        ctx.preview_wake.clear()
        if fleet_panel_visible(ctx):
            await refresh_fleet_panel(ctx)
        if active_runs_visible(ctx):
            try:
                fleet = await asyncio.to_thread(
                    ctx.controller.fleet_directory.list_fleet, live_only=True
                )
            except (HillclimbError, OSError, ValueError):
                fleet = dataclasses.replace(
                    ctx.controller.fleet, local_status=ConnectionState.DEGRADED
                )
            ctx.preview_fleet = fleet
            active = [run for run in fleet.runs if is_active_preview(run)]
            keys = {run.qualified_run_id for run in active}
            for key in ctx.preview_observations.keys() - keys:
                ctx.preview_observations.pop(key)
            ctx.preview_revision += 1
            ctx.request_repaint()
            selected = ctx.controller.observation.summary if ctx.controller.observation else None
            remaining = [
                run
                for run in active
                if selected is None or run.qualified_run_id != selected.qualified_run_id
            ]
            for offset in range(0, len(remaining), 6):
                if not active_runs_visible(ctx):
                    break
                batch = remaining[offset : offset + 6]
                observations = await asyncio.gather(
                    *(asyncio.to_thread(observe_preview, ctx, run) for run in batch)
                )
                for run, observation in zip(batch, observations, strict=True):
                    key = run.qualified_run_id
                    if observation is None:
                        ctx.preview_observations.pop(key, None)
                    else:
                        ctx.preview_observations[key] = observation
                ctx.preview_revision += 1
                ctx.request_repaint()
        if active_runs_visible(ctx) or fleet_panel_visible(ctx):
            with suppress(asyncio.TimeoutError):
                async with asyncio.timeout(6.0):
                    await ctx.preview_wake.wait()
        else:
            await ctx.preview_wake.wait()
