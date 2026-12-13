"""Read and reconcile SSE updates for standalone panels."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Optional

import httpx

from ..client import HillclimbError
from ..gateway_observation import ObservationRateLimit, _is_missing_route_404
from ..tui_model import (
    RunObservation,
)
from ..tui_sources import (
    observe_run_source,
)
from ..tui_synth_v1 import (
    SynthV1RunSource,
)
from .observation_feed import (
    SSE_STREAM_TIMEOUT,
    event_reader_options,
)
from .stream_protocol import (
    CursorDisposition,
    SseFrame,
    SseFrameParser,
    SseProtocolError,
    StreamCursor,
    reconcile_run_observation,
    reduce_observation,
)

__all__ = [
    "PanelStreamResult",
    "PanelStreamStatus",
    "step_panel_sse_frame",
    "stream_panel_sse_once",
]


PanelStreamStatus = Literal["sse", "polling", "reconnecting"]


@dataclass(frozen=True, slots=True)
class PanelStreamResult:
    """Outcome of a single standalone-panel SSE streaming connection attempt."""

    observation: RunObservation
    status: PanelStreamStatus
    applied_frames: int = 0
    resyncs: int = 0
    stream_ended_cleanly: bool = False
    retry_after_seconds: float | None = None
    permanent_fallback: bool = False


def step_panel_sse_frame(
    observation: RunObservation,
    cursor: StreamCursor,
    frame: SseFrame,
    *,
    run_id: str,
) -> tuple[RunObservation, CursorDisposition, bool]:
    """Advance `cursor` and fold one `SseFrame` into `observation` without I/O.

    Returns `(next_observation, disposition, needs_resync)`.
    """
    if observation.summary.run_id != run_id:
        raise ValueError("Panel observation does not belong to the selected run")
    reference = observation.summary.run_reference
    cursor.seed_observation(observation)
    disposition = cursor.observe(
        reference, frame, allow_sparse=observation.sparse_event_sequences
    )
    if disposition == "duplicate":
        return observation, disposition, False
    if disposition == "gap":
        return observation, disposition, True
    next_obs, needs_resync = reduce_observation(observation, frame)
    cursor.seed_observation(next_obs)
    return next_obs, disposition, needs_resync


async def stream_panel_sse_once(
    source: SynthV1RunSource,
    observation: RunObservation,
    cursor: StreamCursor,
    *,
    stopping: asyncio.Event,
    on_observation: Optional[Callable[[RunObservation], None]] = None,
    on_status: Optional[Callable[[PanelStreamStatus], None]] = None,
    client_factory: Optional[Callable[..., Any]] = None,
    get_observation: Optional[Callable[[], RunObservation]] = None,
) -> PanelStreamResult:
    """Run one cursor-resumed SSE session for any standalone panel, repairing gaps via snapshot."""
    run_id = source.run_id

    def _sync_latest_observation() -> None:
        nonlocal observation
        if get_observation is None:
            return
        latest = get_observation()
        if latest is observation:
            return
        reconciled_latest = reconcile_run_observation(observation, latest)
        if reconciled_latest is not None:
            observation = reconciled_latest
            cursor.seed_observation(observation)

    _sync_latest_observation()
    reference = observation.summary.run_reference
    cursor.seed_observation(observation)
    reader_options, events_path = event_reader_options(source)
    headers = {
        "Accept": "text/event-stream",
        "Last-Event-ID": cursor.last_event_id(reference),
    }
    parser = SseFrameParser()
    applied_frames = 0
    resyncs = 0
    make_client = client_factory or httpx.AsyncClient
    is_direct_upstream = getattr(source, "observer_socket", None) is None
    if is_direct_upstream:
        if source.is_route_unsupported("events_sse"):
            if on_status is not None:
                on_status("polling")
            return PanelStreamResult(
                observation=observation,
                status="polling",
                applied_frames=0,
                resyncs=0,
                stream_ended_cleanly=False,
                permanent_fallback=True,
            )
        backoff_remaining = (
            source._rate_limit_backoff_for_endpoint().remaining_seconds()
        )
        if backoff_remaining > 0:
            if on_status is not None:
                on_status("polling")
            return PanelStreamResult(
                observation=observation,
                status="polling",
                applied_frames=0,
                resyncs=0,
                stream_ended_cleanly=False,
                retry_after_seconds=backoff_remaining,
            )
    try:
        reader_options["headers"] = {**reader_options.get("headers", {}), **headers}
        async with make_client(**reader_options, timeout=SSE_STREAM_TIMEOUT) as reader:
            async with reader.stream("GET", events_path) as response:
                if (
                    getattr(source, "observer_socket", None) is not None
                    and response.status_code == 409
                ):
                    # The relay can lose the opaque resume marker when its replay buffer rolls over.
                    cursor.reset(reference, cursor.last_seq(reference))
                if getattr(response, "status_code", None) == 429:
                    err = (
                        source._rate_limit_backoff_for_endpoint().record_rate_limit(
                            response
                        )
                        if is_direct_upstream
                        else ObservationRateLimit(response)
                    )
                    if on_status is not None:
                        on_status("polling")
                    return PanelStreamResult(
                        observation=observation,
                        status="polling",
                        applied_frames=applied_frames,
                        resyncs=resyncs,
                        stream_ended_cleanly=False,
                        retry_after_seconds=err.retry_after_seconds,
                    )
                if getattr(response, "status_code", None) == 404 and is_direct_upstream:
                    if hasattr(response, "aread"):
                        await response.aread()
                    if _is_missing_route_404(response):
                        source.mark_route_unsupported("events_sse")
                        if on_status is not None:
                            on_status("polling")
                        return PanelStreamResult(
                            observation=observation,
                            status="polling",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=False,
                            permanent_fallback=True,
                        )
                response.raise_for_status()
                raw_headers = getattr(response, "headers", None)
                content_type = (
                    (
                        raw_headers.get("content-type", "")
                        if raw_headers is not None
                        else ""
                    )
                    .strip()
                    .lower()
                )
                if content_type and "text/event-stream" not in content_type:
                    raise SseProtocolError(
                        f"Gateway event stream returned non-SSE content-type {content_type!r}"
                    )
                if on_status is not None:
                    on_status("sse")
                async for line in response.aiter_lines():
                    if stopping.is_set():
                        _sync_latest_observation()
                        return PanelStreamResult(
                            observation=observation,
                            status="sse",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=True,
                        )
                    frame = parser.feed_line(line)
                    if frame is None:
                        continue
                    _sync_latest_observation()
                    observation, disposition, needs_resync = step_panel_sse_frame(
                        observation, cursor, frame, run_id=run_id
                    )
                    if disposition == "apply":
                        applied_frames += 1
                        if on_observation is not None:
                            on_observation(observation)
                    if needs_resync:
                        resyncs += 1
                        try:
                            repaired = await asyncio.to_thread(
                                observe_run_source, source
                            )
                        except (HillclimbError, OSError, ValueError):
                            _sync_latest_observation()
                            if on_status is not None:
                                on_status("reconnecting")
                            return PanelStreamResult(
                                observation=observation,
                                status="reconnecting",
                                applied_frames=applied_frames,
                                resyncs=resyncs,
                                stream_ended_cleanly=False,
                            )
                        _sync_latest_observation()
                        reconciled = reconcile_run_observation(
                            observation, repaired, source="reconnect"
                        )
                        if reconciled is not None:
                            observation = reconciled
                            cursor.seed_observation(observation)
                            if on_observation is not None:
                                on_observation(observation)
                        if disposition == "gap":
                            return PanelStreamResult(
                                observation=observation,
                                status="reconnecting",
                                applied_frames=applied_frames,
                                resyncs=resyncs,
                                stream_ended_cleanly=False,
                            )
                    if observation.summary.state.is_terminal:
                        return PanelStreamResult(
                            observation=observation,
                            status="sse",
                            applied_frames=applied_frames,
                            resyncs=resyncs,
                            stream_ended_cleanly=True,
                        )
    except (httpx.HTTPError, SseProtocolError, ValueError, OSError) as exc:
        _sync_latest_observation()
        if on_status is not None:
            on_status("polling")
        retry_after = None
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
            err = (
                source._rate_limit_backoff_for_endpoint().record_rate_limit(
                    exc.response
                )
                if is_direct_upstream
                else ObservationRateLimit(exc.response)
            )
            retry_after = err.retry_after_seconds
        return PanelStreamResult(
            observation=observation,
            status="polling",
            applied_frames=applied_frames,
            resyncs=resyncs,
            stream_ended_cleanly=False,
            retry_after_seconds=retry_after,
        )
    _sync_latest_observation()
    return PanelStreamResult(
        observation=observation,
        status="reconnecting",
        applied_frames=applied_frames,
        resyncs=resyncs,
        stream_ended_cleanly=True,
    )
