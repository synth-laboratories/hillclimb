"""Status, spinner, compaction formatting, OSC 7501 state derivation, and composer message model."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import dataclasses
import inspect
from typing import Any, Optional

from prompt_toolkit.formatted_text import StyleAndTextTuples

from ..rex.protocol import Osc7501State
from ..tui_model import ConnectionState, RunLifecycleState, RunObservation
from .image_attachments import ImageAttachment

__all__ = [
    "ComposerMessage",
    "_accepts_kwarg",
    "_format_elapsed_duration",
    "derive_operator_osc7501_state",
    "format_compact_token_count",
    "format_compaction_receipt",
    "format_compaction_status_tokens",
    "format_working_status_tokens",
]


@dataclasses.dataclass(frozen=True)
class ComposerMessage:
    """One queued or submitted composer turn with optional image attachments and attribution."""

    text: str
    images: tuple[ImageAttachment, ...] = ()
    author: Optional[str] = None
    client_id: Optional[str] = None
    turn_id: Optional[str] = None

    def display(self) -> str:
        base = "\n".join(
            part
            for part in (
                self.text,
                *(f"[Image: {image.name}]" for image in self.images),
            )
            if part
        )
        return f"[{self.author}] {base}" if self.author else base


def derive_operator_osc7501_state(
    *,
    pending_approvals: int,
    agent_busy: bool,
    agent_busy_label: Optional[str] = None,
    last_error: Optional[str] = None,
    observation: Optional[RunObservation] = None,
) -> tuple[Osc7501State, bool, Optional[str], Optional[str]]:
    """Derive `(state, activity, label, run_id)` for the operator pane's OSC 7501 record."""
    run_id = observation.summary.run_id if observation is not None else None
    run_label = (
        observation.summary.label if observation is not None and observation.summary.label else None
    )
    if pending_approvals > 0:
        return ("attention", True, "Approval needed", run_id)
    if agent_busy:
        return ("running", True, agent_busy_label or "Working", run_id)
    if last_error:
        return ("error", True, last_error, run_id)
    if observation is not None:
        if observation.connection_state is ConnectionState.DEGRADED:
            return ("error", True, observation.connection_detail or "Connection degraded", run_id)
        if observation.summary.state in {
            RunLifecycleState.FAILED,
            RunLifecycleState.CANCELLED,
        }:
            return ("error", True, run_label or "Run failed", run_id)
        if observation.summary.state is RunLifecycleState.BLOCKED:
            return ("attention", True, run_label or "Run blocked", run_id)
        if observation.summary.state in {
            RunLifecycleState.RUNNING,
            RunLifecycleState.PENDING,
        }:
            return ("running", True, run_label, run_id)
        if observation.summary.state in {
            RunLifecycleState.COMPLETED,
            RunLifecycleState.PARTIAL,
        }:
            return ("completed", False, run_label, run_id)
    return ("idle", False, None, run_id)


def format_compact_token_count(tokens: int) -> str:
    """Format a token count compactly for spinner and compaction receipts."""
    value = max(0, int(tokens))
    if value < 1_000:
        return str(value)
    if value < 100_000:
        return f"{value / 1_000:.1f}k".replace(".0k", "k")
    if value < 1_000_000:
        return f"{round(value / 1_000)}k"
    return f"{value / 1_000_000:.1f}M".replace(".0M", "M")


def format_compaction_status_tokens(
    *,
    frame: str,
    elapsed_s: float,
    info: Mapping[str, Any],
    queued_count: int = 0,
    scrolled: bool = False,
) -> StyleAndTextTuples:
    """Build styled activity-strip tokens for an active context compaction spinner."""
    reason = str(info.get("reason") or "auto")
    before = info.get("before_tokens")
    window = info.get("window_tokens")
    percent = info.get("percent_used")
    meta: list[str] = []
    if reason == "overflow":
        meta.append("context limit")
    elif (
        isinstance(before, int)
        and not isinstance(before, bool)
        and isinstance(window, int)
        and not isinstance(window, bool)
        and window > 0
    ):
        pct_val = (
            percent
            if isinstance(percent, int) and not isinstance(percent, bool)
            else round(before * 100 / window)
        )
        meta.append(
            f"{pct_val}% ({format_compact_token_count(before)}/{format_compact_token_count(window)})"
        )
    elif isinstance(before, int) and not isinstance(before, bool) and before > 0:
        meta.append(f"~{format_compact_token_count(before)} tok")
    meta.append(f"{int(max(0.0, elapsed_s))}s")
    q_suffix = f"  ·  {queued_count} queued" if queued_count else ""
    scroll_suffix = "  ·  scrolled (PgDn)" if scrolled else ""
    return [
        ("class:brand", f"{frame} Compacting context…"),
        ("class:muted", f"  ·  {' · '.join(meta)}{q_suffix}{scroll_suffix}"),
    ]


def _format_elapsed_duration(elapsed_s: float) -> str:
    """Format elapsed seconds compactly (<60s as '3s', >=60s as '1m 12s')."""
    total = int(max(0.0, elapsed_s))
    if total < 60:
        return f"{total}s"
    minutes, seconds = divmod(total, 60)
    return f"{minutes}m {seconds}s"


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if *fn* accepts keyword argument *name* explicitly or via **kwargs."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        for p in params
    )


def format_working_status_tokens(
    *,
    frame: str,
    elapsed_s: float,
    phase: str = "thinking",
    detail: Optional[Mapping[str, Any]] = None,
    label: str = "Thinking",
    queued_count: int = 0,
    scrolled: bool = False,
) -> StyleAndTextTuples:
    """Build styled activity-strip tokens for an active Pi working spinner."""
    info = detail or {}
    elapsed_text = _format_elapsed_duration(elapsed_s)
    meta: list[str] = []

    if phase == "thinking":
        headline = "Thinking…"
    elif phase == "tool_start":
        tool_name = str(info.get("name") or info.get("tool_name") or "").strip()
        headline = f"Running {tool_name}…" if tool_name else "Running tool…"
    elif phase == "generating":
        headline = "Generating…"
        est_tokens = info.get("est_tokens")
        if isinstance(est_tokens, int) and not isinstance(est_tokens, bool) and est_tokens > 0:
            meta.append(f"~{format_compact_token_count(est_tokens)} tok")
        elif est_tokens is None:
            chars = info.get("chars")
            if isinstance(chars, int) and not isinstance(chars, bool) and chars > 0:
                meta.append(f"~{format_compact_token_count(max(1, chars // 4))} tok")
    elif phase == "retrying":
        attempt = info.get("attempt")
        max_attempts = info.get("max_attempts")
        status = info.get("status")
        parts = ["Retrying"]
        if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 0:
            if isinstance(max_attempts, int) and not isinstance(max_attempts, bool) and max_attempts > 0:
                parts.append(f"({attempt}/{max_attempts})")
            else:
                parts.append(f"({attempt})")
        if isinstance(status, int) and not isinstance(status, bool) and status > 0:
            parts.append(f"HTTP {status}")
        headline = " ".join(parts) + "…"
    else:
        headline = label.strip() or "Working"

    meta.append(elapsed_text)
    q_suffix = f"  ·  {queued_count} queued" if queued_count > 0 else ""
    scroll_suffix = "  ·  scrolled (PgDn)" if scrolled else ""
    return [
        ("class:brand", f"{frame} "),
        ("class:strong", headline),
        ("class:muted", f" · {' · '.join(meta)}  ·  esc to interrupt{q_suffix}{scroll_suffix}"),
    ]


def format_compaction_receipt(info: Mapping[str, Any]) -> str:
    """Format a concise chat receipt after context compaction finishes."""
    before = info.get("before_tokens")
    after = info.get("after_tokens")
    elapsed = info.get("elapsed_s")
    parts: list[str] = []
    if (
        isinstance(before, int)
        and not isinstance(before, bool)
        and before > 0
        and isinstance(after, int)
        and not isinstance(after, bool)
        and after >= 0
    ):
        parts.append(
            f"{format_compact_token_count(before)} → {format_compact_token_count(after)} tokens"
        )
    elif isinstance(after, int) and not isinstance(after, bool) and after >= 0:
        parts.append(f"{format_compact_token_count(after)} tokens")
    if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
        parts.append(f"{max(0.0, float(elapsed)):.1f}s")
    if parts:
        return f"Context compacted ({' · '.join(parts)})"
    return "Context compacted"
