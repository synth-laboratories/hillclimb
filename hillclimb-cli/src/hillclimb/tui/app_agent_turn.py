"""Pi agent turn streaming, compaction callbacks, and prompt queue draining."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import threading
import time
from typing import Any, Optional

from ..client import HillclimbError
from .app_context import TuiSessionContext
from .app_status import (
    ComposerMessage,
    _accepts_kwarg,
    format_compaction_receipt,
)
from .image_attachments import ImageAttachment

__all__ = [
    "force_queued_message",
    "handle_pi_agent_turn",
    "make_compaction_callback",
    "run_and_drain_queue",
]


def make_compaction_callback(
    ctx: TuiSessionContext,
    *,
    resume_label: Optional[str],
    on_done_seen: Optional[Callable[[], None]] = None,
    on_start_reset_stream: Optional[Callable[[], None]] = None,
) -> Callable[[str, dict[str, Any]], None]:
    """Create a thread-safe callback that updates compaction spinner state on the UI thread."""

    def _on_compaction(phase: str, info: dict[str, Any]) -> None:
        payload = dict(info)
        if phase == "done" and on_done_seen is not None:
            on_done_seen()

        def _apply() -> None:
            if phase == "start":
                ctx.compaction_started_at = time.monotonic()
                ctx.compaction_info = payload
                ctx.pi_busy_label = "Compacting"
                ctx.pi_busy_phase = "idle"
                ctx.pi_busy_detail = {}
                ctx.pi_stream_chars = 0
                if on_start_reset_stream is not None:
                    on_start_reset_stream()
            elif phase == "done":
                ctx.compaction_started_at = None
                ctx.compaction_info = {}
                if resume_label is not None:
                    ctx.pi_busy_label = resume_label
                    ctx.pi_busy_phase = "thinking"
                    ctx.pi_busy_detail = {}
                    ctx.pi_stream_chars = 0
                ctx.append("Operator", format_compaction_receipt(payload))
            elif phase == "error":
                ctx.compaction_started_at = None
                ctx.compaction_info = {}
                if resume_label is not None:
                    ctx.pi_busy_label = resume_label
                    ctx.pi_busy_phase = "thinking"
                    ctx.pi_busy_detail = {}
                    ctx.pi_stream_chars = 0
            ctx.sync_osc_status()
            ctx.request_repaint()

        ctx.schedule_ui(_apply)

    return _on_compaction


async def handle_pi_agent_turn(
    ctx: TuiSessionContext, line: str, images: tuple[ImageAttachment, ...]
) -> None:
    """Stream one conversational Pi agent turn with live status, tool calls, and compaction."""
    cancel_ev = threading.Event()
    ctx.pi_cancel_event = cancel_ev
    stream_buf: list[str] = []
    pi_ui = ctx.session_state.pi_ui

    def _sync_pi_ui_locals() -> None:
        ctx.pi_busy_started_at = pi_ui.busy_started_at
        ctx.pi_busy_label = pi_ui.busy_label
        ctx.pi_busy_phase = pi_ui.busy_phase
        ctx.pi_busy_detail = dict(pi_ui.busy_detail)
        ctx.pi_stream_chars = pi_ui.stream_chars

    def _on_tool_call(t_name: str, t_args: dict[str, Any], ok: bool, brief: str) -> None:
        arg_preview = ", ".join(f"{k}={v!r}" for k, v in list(t_args.items())[:3])
        mark = ("✓" if brief == "ok" else f"ℹ {brief}") if ok else f"✗ {brief}"
        mutated_server = t_name in {"control_run", "steer_run", "set_budget_cap"}
        mutated_boxes = t_name in {"create_temper_box", "manage_temper_box"}

        def _apply_on_main() -> None:
            pi_ui.apply_tool_finished()
            _sync_pi_ui_locals()
            ctx.append("MCP", f"▸ {t_name}({arg_preview}) {mark}")
            if mutated_server:
                ctx.snapshot_dirty.set()
            if mutated_boxes:
                ctx.sync_local_boxes_now()
            ctx.request_repaint()

        ctx.schedule_ui(_apply_on_main)

    def _on_status(phase: str, info: Mapping[str, Any]) -> None:
        payload = dict(info) if info else {}

        def _apply_status() -> None:
            pi_ui.apply_status(phase, payload)
            _sync_pi_ui_locals()
            ctx.request_repaint()

        ctx.schedule_ui(_apply_status)

    def _on_text_delta(chunk: str) -> None:
        def _apply_delta() -> None:
            if pi_ui.busy_started_at is None:
                return
            pi_ui.apply_text_delta(chunk)
            _sync_pi_ui_locals()
            stream_buf.append(chunk)
            ctx.log.set_streaming_text("✦ " + "".join(stream_buf))
            ctx.request_repaint()

        ctx.schedule_ui(_apply_delta)

    def _reset_stream_on_compaction() -> None:
        pi_ui.reset_stream_counters()
        _sync_pi_ui_locals()
        stream_buf.clear()
        ctx.log.set_streaming_text("")

    on_compaction_cb = make_compaction_callback(
        ctx,
        resume_label="Thinking",
        on_start_reset_stream=_reset_stream_on_compaction,
    )

    ctx.last_provider_error = None
    pi_ui.start_turn(time.monotonic(), cancel_ev)
    _sync_pi_ui_locals()
    ctx.log.set_streaming_text("")
    ctx.messages_sent += 1
    if not ctx.session_title:
        ctx.session_title = " ".join(line.split())[:80] or (images[0].name if images else "")
    ctx.request_repaint()
    try:
        send_turn_kwargs: dict[str, Any] = {
            "on_tool_call": _on_tool_call,
            "on_text_delta": _on_text_delta,
            "on_compaction": on_compaction_cb,
            "cancel_event": cancel_ev,
        }
        if _accepts_kwarg(ctx.pi_agent.send_turn, "on_status"):
            send_turn_kwargs["on_status"] = _on_status
        if images:
            send_turn_kwargs["images"] = images
        reply = await asyncio.to_thread(
            ctx.pi_agent.send_turn,
            line,
            **send_turn_kwargs,
        )
        ctx.last_provider_error = None
        ctx.append("Pi", reply, clear_streaming=True)
        ctx.persist_session()
        ctx.request_repaint()
    except (ValueError, HillclimbError, OSError, TimeoutError) as error:
        ctx.log.set_streaming_text("")
        ctx.last_provider_error = str(error)
        if images and not ctx.entry.text and not ctx.draft_images:
            ctx.entry.text = line
            ctx.entry.buffer.cursor_position = len(line)
            ctx.draft_images.extend(images)
        ctx.append("Operator", str(error))
    finally:
        ctx.log.set_streaming_text("")
        ctx.pi_cancel_event = None
        ctx.compaction_started_at = None
        ctx.compaction_info = {}
        pi_ui.reset_idle()
        _sync_pi_ui_locals()
        ctx.sync_osc_status()
        ctx.request_repaint()


async def run_and_drain_queue(
    ctx: TuiSessionContext,
    first: str | ComposerMessage,
    *,
    respond_fn: Callable[..., Any],
) -> None:
    """Run one turn and drain any subsequently queued messages sequentially."""
    current: Optional[ComposerMessage] = ComposerMessage(first) if isinstance(first, str) else first
    while current is not None:
        await respond_fn(ctx, current.text, images=current.images)
        if ctx.exit_requested.is_set():
            ctx.app.exit()
            return
        if ctx.pending_queue:
            next_line = ctx.pending_queue.popleft()
            ctx.append(
                "You",
                next_line.display(),
                author=next_line.author,
                client_id=next_line.client_id,
                turn_id=next_line.turn_id,
            )
            ctx.request_repaint()
            current = next_line
        else:
            current = None


def force_queued_message(
    ctx: TuiSessionContext,
    immediate: str | ComposerMessage | None = None,
    *,
    respond_fn: Callable[..., Any],
) -> bool:
    """Interrupt any in-flight Pi turn and force the next queued message through."""
    if isinstance(immediate, str):
        immediate = ComposerMessage(immediate.strip())
    if immediate is not None and (immediate.text or immediate.images):
        ctx.pending_queue.appendleft(immediate)
    if not ctx.pending_queue:
        return False
    ctx.log.jump_to_bottom()
    head = " ".join(ctx.pending_queue[0].display().split())
    preview = head[:72] + ("…" if len(head) > 72 else "")
    if ctx.active_cmd_task is not None and not ctx.active_cmd_task.done():
        forcing_label = f"Forcing: {preview[:36]}"
        ctx.session_state.pi_ui.mark_cancelling(forcing_label)
        if ctx.pi_cancel_event is not None and not ctx.pi_cancel_event.is_set():
            ctx.pi_cancel_event.set()
        ctx.pi_busy_phase = ctx.session_state.pi_ui.busy_phase
        ctx.pi_busy_detail = {}
        ctx.pi_busy_label = ctx.session_state.pi_ui.busy_label
        ctx.append("Operator", f"forcing queued message: {preview}")
        ctx.request_repaint()
        return True
    if ctx.app is None:
        return False
    next_line = ctx.pending_queue.popleft()
    ctx.append("You", next_line.display())
    ctx.active_cmd_task = ctx.track(
        ctx.app.create_background_task(run_and_drain_queue(ctx, next_line, respond_fn=respond_fn))
    )
    ctx.request_repaint()
    return True
