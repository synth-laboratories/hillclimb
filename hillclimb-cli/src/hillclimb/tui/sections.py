"""Composable pure ViewSection renderers for the Hillclimb TUI.

Each section takes immutable domain models and returns `list[rich.text.Text]`
with zero side effects, zero instructional prose, and strict SynthStyle #20
(`missing_measurement_is_never_zero`) compliance.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
import time
from typing import Optional

from rich.text import Text

from ..ar_phase import ARPhase
from ..domain.run_projection import (
    is_seed_worker as _domain_is_seed_worker,
    is_seed_worker_identity as _domain_is_seed_worker_identity,
    project_clock,
    project_worker_counts,
)
from ..temper_boxes import (
    BoxPhase,
    DEFAULT_WAKE_MAX_FIRES,
    FLEET_ROWS_TEMPLATE,
    MIN_WAKE_COOLDOWN_SECONDS,
    TemperBoxState,
    TemperBoxValidationError,
    list_temper_box_templates,
    parse_box_phase,
    parse_owner_kind,
    step_temper_box,
)
from ..tui_model import (
    FieldAvailability,
    LiveSlotProgress,
    ModelTokenUsage,
    ResearchLogNode,
    RunLifecycleState,
    RunObservation,
    RunOrigin,
    TemperBoxSnapshot,
    WorkerLifecycleState,
    WorkerSnapshot,
    format_optional_duration,
    format_optional_number,
    format_usd_measured,
)
from .models import TemperSummary
from .stream_protocol import parse_iso_timestamp_epoch_s

__all__ = [
    "compute_cache_hit_pct",
    "render_model_economics_rows",
    "render_research_log_tree",
    "render_temper_boxes_panel",
    "render_temper_panel_header",
    "render_temper_strip",
    "render_worker_swimlanes",
    "snapshot_to_temper_box_state",
]


def compute_cache_hit_pct(usage: ModelTokenUsage) -> Optional[float]:
    """Compute cache hit percentage over input tokens when both cached and total/uncached are measured."""
    if usage.cached_tokens is None:
        return None
    if usage.uncached_tokens is not None:
        denom = usage.cached_tokens + usage.uncached_tokens
        if denom > 0:
            return round((usage.cached_tokens / denom) * 100.0, 1)
    if usage.total_tokens is not None and usage.total_tokens > 0:
        return round((usage.cached_tokens / usage.total_tokens) * 100.0, 1)
    return None


def _truncate_cell(value: Optional[str], max_chars: int) -> str:
    """Normalize and truncate a table cell cleanly with an ellipsis (`…`), never mid-line."""
    if not value or not value.strip():
        return "—"
    cleaned = " ".join(value.strip().split())
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "…"
    return f"{cleaned[: max_chars - 1]}…"


def _append_wrapped_segments(
    lines: list[Text],
    head: Text,
    segments: Sequence[tuple[str, str]],
    *,
    sep: str,
    cont_indent: str,
    max_width: int,
) -> None:
    """Append `(text, style)` segments to `head`, wrapping cleanly at segment boundaries."""
    cur = head
    has_seg_on_cur = False
    for seg_text, seg_style in segments:
        prefix = sep if has_seg_on_cur else ""
        if len(cur.plain) + len(prefix) + len(seg_text) <= max_width:
            if prefix:
                cur.append(prefix, style="dim")
            cur.append(seg_text, style=seg_style)
            has_seg_on_cur = True
            continue
        if has_seg_on_cur or cur.plain.strip():
            lines.append(cur)
        avail = max(1, max_width - len(cont_indent))
        fitted = _truncate_cell(seg_text, avail) if len(seg_text) > avail else seg_text
        cur = Text(cont_indent)
        cur.append(fitted, style=seg_style)
        has_seg_on_cur = True
    lines.append(cur)


def render_temper_strip(
    temper: Optional[TemperSummary],
    *,
    width: Optional[int] = None,
) -> list[Text]:
    """Render a compact 1-line (or width-wrapped) Temper runtime status row."""
    if temper is None:
        return []
    phase_style = {
        "running": "bold green",
        "seeding": "bold cyan",
        "paused": "bold yellow",
        "draining": "yellow",
        "completed": "green",
        "cancelled": "yellow",
        "failed": "bold red",
    }.get(temper.phase.lower(), "white")

    segments: list[tuple[str, str]] = [
        (temper.phase, phase_style),
        (f"{temper.active_lanes} active", "white"),
        (f"{temper.settled}/{temper.dispatched} settled", "white"),
    ]
    if temper.warm_forks is not None and temper.warm_forks > 0:
        segments.append((f"{temper.warm_forks} warm-forks", "cyan"))
    segments.append((f"seq {temper.seq}", "dim"))
    if temper.stop_reason:
        segments.append((temper.stop_reason, "dim"))

    row = Text("  ")
    row.append(f"{'Temper':<11}", style="dim")
    for idx, (seg_txt, seg_style) in enumerate(segments):
        if idx > 0:
            row.append(" · ", style="dim")
        row.append(seg_txt, style=seg_style)
    if width is None:
        return [row]
    eff_width = max(24, width)
    if len(row.plain) <= eff_width:
        return [row]

    compact_head = Text("  ")
    compact_head.append("Temper ", style="dim")
    wrapped: list[Text] = []
    _append_wrapped_segments(
        wrapped,
        compact_head,
        segments,
        sep=" · ",
        cont_indent="    ",
        max_width=eff_width,
    )
    return wrapped


def render_model_economics_rows(
    usages: Sequence[ModelTokenUsage],
    *,
    fallback_models_label: str = "—",
    width: Optional[int] = None,
) -> list[Text]:
    """Render per-model uncached/cached tokens, cache hit %, calls, median tok/s, and USD cost."""
    eff_width = max(24, width) if width is not None else None
    if not usages:
        empty = Text("  ")
        if eff_width is not None:
            model_w = max(8, min(26, eff_width - 5))
            label = _truncate_cell(fallback_models_label, model_w)
            empty.append(
                f"{label:<{min(model_w, max(len(label), 8))}}",
                style="dim" if label == "—" else "bright_white",
            )
        else:
            empty.append(
                f"{fallback_models_label:<26}",
                style="dim" if fallback_models_label == "—" else "bright_white",
            )
        empty.append(" —", style="dim")
        return [empty]

    lines: list[Text] = []
    for usage in usages:
        segments: list[tuple[str, str]] = []
        if usage.uncached_tokens is not None:
            segments.append((f"{usage.uncached_tokens:>10,} uncached", "bold bright_cyan"))
        else:
            segments.append((f"{'—':>10} uncached", "dim"))
        if usage.cached_tokens is not None:
            hit_pct = compute_cache_hit_pct(usage)
            if hit_pct is not None and usage.cached_tokens > 0:
                segments.append((f"({usage.cached_tokens:,} cached · {hit_pct:.1f}%)", "dim"))
            else:
                segments.append((f"({usage.cached_tokens:,} cached)", "dim"))
        if usage.calls is not None:
            segments.append((f"{usage.calls} calls", "white"))
        if usage.median_tps is not None:
            segments.append((f"{usage.median_tps:.1f} tok/s med", "bold green"))
        if usage.cost_usd is not None:
            segments.append((format_usd_measured(usage.cost_usd), "bold yellow"))

        row = Text("  ")
        row.append(f"{usage.model:<26}", style="bright_white")
        row.append(" ")
        for idx, (seg_txt, seg_style) in enumerate(segments):
            if idx > 0:
                row.append("  ", style="dim")
            row.append(seg_txt, style=seg_style)

        if eff_width is None or len(row.plain) <= eff_width:
            lines.append(row)
            continue

        compact_segs = [
            (seg_txt.lstrip(), seg_style) if idx == 0 else (seg_txt, seg_style)
            for idx, (seg_txt, seg_style) in enumerate(segments)
        ]
        model_cap = max(10, min(26, eff_width - 18))
        model_txt = _truncate_cell(usage.model, model_cap)
        head = Text("  ")
        head.append(f"{model_txt}  ", style="bright_white")
        _append_wrapped_segments(
            lines,
            head,
            compact_segs,
            sep="  ",
            cont_indent="    ",
            max_width=eff_width,
        )
    return lines


_MAX_SANDBOX_ID_CHARS = 18


def _format_worker_sandbox_cell(
    sandbox_id: Optional[str],
    *,
    sandbox_ids: tuple[str, ...] = (),
    shared: bool = False,
    max_chars: int = _MAX_SANDBOX_ID_CHARS,
) -> str:
    if not sandbox_id:
        return "—"
    suffix = ""
    if len(sandbox_ids) > 1:
        suffix = f" (+{len(sandbox_ids) - 1} live)"
    elif shared:
        suffix = " (shared)"
    if not suffix:
        return _truncate_cell(sandbox_id, max_chars)
    if len(sandbox_id) + len(suffix) <= max_chars:
        return f"{sandbox_id}{suffix}"
    id_budget = max(4, max_chars - len(suffix))
    return f"{_truncate_cell(sandbox_id, id_budget)}{suffix}"


def _worker_state_style(state: WorkerLifecycleState) -> str:
    if state in {
        WorkerLifecycleState.FAILED,
        WorkerLifecycleState.ERROR,
        WorkerLifecycleState.DISQUALIFIED,
        WorkerLifecycleState.REJECTED,
    }:
        return "bold red"
    if state.is_terminal:
        return "green"
    if state is WorkerLifecycleState.IN_DOUBT:
        return "bold yellow"
    if state in {WorkerLifecycleState.RUNNING, WorkerLifecycleState.ACTIVE}:
        return "bold cyan"
    return "yellow"


def _truncate_sandbox_id(
    sandbox_id: Optional[str],
    max_chars: int = _MAX_SANDBOX_ID_CHARS,
) -> str:
    return _truncate_cell(sandbox_id, max_chars)


def _worker_sandbox_suffix(worker: WorkerSnapshot) -> str:
    markers: list[str] = []
    if len(worker.sandbox_ids) > 1:
        markers.append(f"(+{len(worker.sandbox_ids) - 1} live)")
    if worker.sandbox_shared_with or worker.sandbox_shared:
        markers.append("(shared)")
    return (" " + " ".join(markers)) if markers else ""


def _format_worker_sandbox(
    sandbox_id: Optional[str],
    worker: WorkerSnapshot,
    max_chars: int = _MAX_SANDBOX_ID_CHARS,
) -> str:
    if not sandbox_id or not sandbox_id.strip():
        return "—"
    cleaned = " ".join(sandbox_id.strip().split())
    suffix = _worker_sandbox_suffix(worker)
    if not suffix:
        return _truncate_cell(cleaned, max_chars)
    if len(cleaned) + len(suffix) <= max_chars:
        return f"{cleaned}{suffix}"
    id_budget = max_chars - len(suffix)
    if id_budget >= 4:
        return f"{_truncate_cell(cleaned, id_budget)}{suffix}"
    return _truncate_cell(f"{cleaned}{suffix}", max_chars)


def _allocate_column_widths(
    available: int,
    specs: Sequence[tuple[int, int, int, int]],
) -> list[int]:
    """Allocate widths within `available` from `(floor_w, needed_w, pref_w, weight)` specs."""
    prefs = [pref for _, _, pref, _ in specs]
    if sum(prefs) <= available:
        return prefs
    needed = [need for _, need, _, _ in specs]
    if sum(needed) <= available:
        widths = list(needed)
        extra = available - sum(widths)
        order = sorted(range(len(specs)), key=lambda i: specs[i][3], reverse=True)
        while extra > 0:
            progressed = False
            for idx in order:
                if extra <= 0:
                    break
                if widths[idx] < prefs[idx]:
                    widths[idx] += 1
                    extra -= 1
                    progressed = True
            if not progressed:
                break
        return widths
    floors = [floor for floor, _, _, _ in specs]
    if sum(floors) <= available:
        widths = list(floors)
        extra = available - sum(widths)
        order = sorted(range(len(specs)), key=lambda i: specs[i][3], reverse=True)
        for cap_idx in (1, 2):
            while extra > 0:
                progressed = False
                for idx in order:
                    if extra <= 0:
                        break
                    if widths[idx] < specs[idx][cap_idx]:
                        widths[idx] += 1
                        extra -= 1
                        progressed = True
                if not progressed:
                    break
        return widths
    total_floor = max(1, sum(floors))
    widths = [max(2, (floor * available) // total_floor) for floor in floors]
    while sum(widths) > available:
        widest = max(range(len(widths)), key=lambda i: widths[i])
        if widths[widest] <= 1:
            break
        widths[widest] -= 1
    return widths


def _pick_col_header(col_w: int, *choices: str) -> str:
    for choice in choices:
        if len(choice) <= col_w:
            return choice
    return _truncate_cell(choices[-1], col_w)


def _is_seed_worker(worker: WorkerSnapshot) -> bool:
    return _domain_is_seed_worker(worker)


def _live_slot_elapsed_delta(obs: RunObservation, now_epoch_s: Optional[float]) -> float:
    if now_epoch_s is None:
        return 0.0
    return project_clock(obs, now_epoch_s=now_epoch_s).live_tick_delta_s


def _worker_activity(
    slot: LiveSlotProgress,
    fields: Sequence[str],
    width: int,
    *,
    structured_public: bool,
    live_delta_s: float = 0.0,
    explicit_fields: bool = False,
) -> list[Text]:
    cost = slot.cost_usd
    cost_text = format_usd_measured(cost)
    measured_elapsed = slot.elapsed_seconds
    displayed_elapsed = (
        measured_elapsed + live_delta_s
        if measured_elapsed is not None and math.isfinite(measured_elapsed)
        else measured_elapsed
    )
    tokens = slot.total_tokens
    if tokens is None and slot.input_tokens is not None and slot.output_tokens is not None:
        tokens = slot.input_tokens + slot.output_tokens
    output_tps = (
        slot.output_tokens / measured_elapsed
        if slot.output_tokens is not None
        and measured_elapsed is not None
        and math.isfinite(measured_elapsed)
        and measured_elapsed > 0
        else None
    )
    public_score = slot.public_score if slot.public_episodes or not structured_public else None
    public_segments: list[tuple[str, str]] = []
    if public_score is not None:
        public = f"public {format_optional_number(public_score, decimals=4)}"
        if slot.public_episodes:
            public += f" ({slot.public_episodes} episodes)"
        if slot.public_attempt:
            public += f" #{slot.public_attempt}"
        public_segments.append((public, "dim"))
        public_segments.append(("unverified", "dim"))
    elif explicit_fields:
        public_segments.append(("public —", "dim"))

    action_text = " ".join((slot.last_action or "").split())
    phase_text = " ".join((slot.sandbox_phase or "").split())

    segments: list[tuple[str, str]] = []
    for field in fields:
        if field == "phase":
            if phase_text:
                segments.append((f"phase {phase_text}", "dim"))
            elif explicit_fields:
                segments.append(("phase —", "dim"))
        elif field == "turns":
            if slot.turns > 0 or explicit_fields:
                segments.append((f"turns {slot.turns}", "dim"))
        elif field == "elapsed":
            if displayed_elapsed is not None:
                segments.append((format_optional_duration(displayed_elapsed), "dim"))
            elif explicit_fields:
                segments.append(("—", "dim"))
        elif field == "public_score":
            segments.extend(public_segments)
        elif field == "tokens":
            if tokens is not None or explicit_fields:
                segments.append((f"tokens {format_optional_number(tokens)}", "dim"))
        elif field == "cached":
            if slot.cached_tokens is not None or explicit_fields:
                segments.append((f"cached {format_optional_number(slot.cached_tokens)}", "dim"))
        elif field == "cost":
            if cost is not None or explicit_fields:
                segments.append((f"cost {cost_text}", "dim"))
        elif field == "tps":
            if output_tps is not None or explicit_fields:
                segments.append((f"avg out tok/s {format_optional_number(output_tps, decimals=1)}", "dim"))
        elif field == "action":
            if action_text:
                segments.append((action_text, "dim"))
            elif explicit_fields:
                segments.append(("action —", "dim"))

    if not segments:
        segments.append(("action —", "dim"))
    out: list[Text] = []
    _append_wrapped_segments(
        out,
        Text("    "),
        segments,
        sep=" · ",
        cont_indent="    ",
        max_width=width,
    )
    return out


def render_worker_attempts(obs: RunObservation, *, width: int) -> list[Text]:
    """Show attempt outcomes alongside last measured, per-attempt usage."""
    progress = {}
    attempts = {}
    for event in sorted(obs.events, key=lambda item: item.seq):
        if not event.slot_tag:
            continue
        sample = event.slot_progress
        if sample is not None and (sample.total_tokens is not None or sample.cost_usd is not None):
            previous = progress.get(event.slot_tag)
            progress[event.slot_tag] = (
                sample.total_tokens if sample.total_tokens is not None else previous[0] if previous else None,
                sample.cost_usd if sample.cost_usd is not None else previous[1] if previous else None,
            )
        if event.attempt_status:
            attempts[event.slot_tag] = event
    if not attempts:
        return []
    rows = [Text("Recent attempts", style="bold")]
    for slot, event in list(attempts.items())[-3:]:
        status = event.attempt_status or ""
        label = {"ok": "succeeded", "timed_out": "timed out"}.get(status, status.replace("_", " "))
        row = Text(f"  {slot} · ")
        row.append(label, style="bold green" if status == "ok" else "bold yellow")
        if event.attempt_score is not None:
            row.append(f" · score {event.attempt_score:.4f}")
        tokens, cost = progress.get(slot, (None, None))
        if tokens is not None:
            row.append(f" · {tokens:,} tokens")
        if cost is not None:
            row.append(f" · ~${cost:.4f}")
        row.truncate(width, overflow="ellipsis")
        rows.append(row)
    return rows


def render_worker_swimlanes(
    obs: RunObservation, *, width: int = 100, worker_fields: str | None = None,
    now_epoch_s: float | None = None,
) -> list[Text]:
    """Render live worker/lane swimlanes table with width-responsive column caps."""
    eff_width = max(24, width)
    selection = "phase,turns,elapsed,public_score,tokens,tps,cost,action" if worker_fields is None else worker_fields
    valid_fields = {"phase", "tokens", "cached", "cost", "tps", "turns", "elapsed", "public_score", "action"}
    fields = tuple(dict.fromkeys(field for name in selection.split(",") if (field := name.strip()) in valid_fields))
    explicit_fields = worker_fields is not None
    live_delta = _live_slot_elapsed_delta(obs, now_epoch_s)
    recovered = obs.failure_code == "gateway_interrupted" and obs.raw_status.get("cleanup_complete") is True
    wc = project_worker_counts(obs)
    before_search = (
        obs.ar_phase in {ARPhase.SEED, ARPhase.AWAITING_SEARCH}
        and obs.summary.state is not RunLifecycleState.IN_DOUBT
        and wc.lanes_active == 0
        and wc.lanes_done == 0
    )
    if recovered or (not before_search and obs.workers_availability is not FieldAvailability.AVAILABLE):
        header = Text("Worker lanes  ", style="bold cyan")
        header.append("closed after restart" if recovered else obs.workers_availability.value, style="dim")
        header.truncate(eff_width)
        lines = [header]
        if obs.last_observed_slots:
            label = Text("Last observed attempts", style="bold yellow")
            label.truncate(eff_width)
            lines.append(label)
            for slot in obs.last_observed_slots:
                state = "interrupted" if recovered else "status unconfirmed"
                row = Text(f"  {slot.slot_tag} · {state}", style="yellow")
                if slot.sandbox_id:
                    row.append(f" · sandbox {slot.sandbox_id}", style="dim")
                row.truncate(eff_width, overflow="ellipsis")
                lines.append(row)
                if fields:
                    lines.extend(_worker_activity(
                        slot, fields, eff_width, structured_public=obs.requires_public_episode_count,
                        explicit_fields=explicit_fields,
                    ))
        return lines

    if before_search:
        lines: list[Text] = []
        if obs.ar_phase is ARPhase.SEED and not obs.summary.state.is_terminal:
            seed = next(
                (slot for slot in obs.live_slots if _domain_is_seed_worker_identity(slot.slot_tag, slot.role)),
                None,
            )
            if seed is not None:
                title = Text("Seed actor", style="bold cyan")
                if seed.model:
                    title.append(f" · {seed.model}", style="dim")
                if seed.sandbox_phase:
                    title.append(f" · {seed.sandbox_phase}", style="dim")
                title.truncate(eff_width, overflow="ellipsis")
                lines.append(title)
                seed_fields = tuple(field for field in fields if field not in {"action", "phase"})
                if seed_fields:
                    lines.extend(_worker_activity(
                        seed, seed_fields, eff_width,
                        structured_public=obs.requires_public_episode_count,
                        live_delta_s=live_delta,
                        explicit_fields=explicit_fields,
                    ))
        lines.append(Text("Worker lanes", style="bold cyan"))
        status = Text("  No search lanes dispatched", style="dim")
        if wc.lanes_configured:
            status.append(f" · {wc.lanes_configured} configured")
        status.truncate(eff_width, overflow="ellipsis")
        lines.append(status)
        return lines

    seed_workers = tuple(w for w in obs.workers if _is_seed_worker(w))
    lane_workers = tuple(w for w in obs.workers if not _is_seed_worker(w))
    slots = {slot.slot_tag: slot for slot in obs.live_slots}
    seed_slot = next(
        (slot for slot in obs.live_slots if _domain_is_seed_worker_identity(slot.slot_tag, slot.role)),
        None,
    )
    seed_active = wc.seed_active
    seed_pending = wc.seed_state == "pending"
    completed_count = wc.lanes_done
    active_count = wc.lanes_active
    pending_count = wc.lanes_pending
    total_count = wc.lanes_configured

    if not seed_active and not seed_pending and pending_count == 0 and not seed_workers:
        header = Text("Worker lanes  ", style="bold cyan")
        header.append(f"{active_count} active", style="bold green" if active_count > 0 else "dim")
        header.append(" · ", style="dim")
        header.append(f"{completed_count} closed", style="bright_cyan")
        header.append(f" ({total_count} total)", style="dim")
        if len(header.plain) > eff_width:
            header = Text("Worker lanes  ", style="bold cyan")
            header.append(f"{active_count} active", style="bold green" if active_count > 0 else "dim")
            header.append(" · ", style="dim")
            header.append(f"{completed_count} done", style="bright_cyan")
            if len(header.plain) > eff_width:
                header.truncate(eff_width)
    else:
        def _build_seed_header(*, compact: bool, ultra_compact: bool = False) -> Text:
            hdr = Text("Worker lanes  ", style="bold cyan")
            parts: list[tuple[str, str]] = []
            if seed_active:
                parts.append(("seed" if ultra_compact else "seed active", "bold cyan"))
            elif seed_pending:
                parts.append(("seed" if ultra_compact else "seed pending", "yellow"))
            parts.append((f"{active_count} active", "bold green" if active_count > 0 else "dim"))
            if pending_count > 0:
                parts.append((f"{pending_count} pending", "yellow"))
            if completed_count > 0 or (pending_count == 0 and not seed_active and not seed_pending):
                closed_label = "done" if compact else "closed"
                parts.append((f"{completed_count} {closed_label}", "bright_cyan"))
            for idx, (text, style) in enumerate(parts):
                if idx > 0:
                    hdr.append(" · ", style="dim")
                hdr.append(text, style=style)
            if not compact and total_count > 0:
                unit = "lanes" if (seed_active or seed_pending or seed_workers) else "total"
                hdr.append(f" ({total_count} {unit})", style="dim")
            return hdr

        header = _build_seed_header(compact=False)
        if len(header.plain) > eff_width:
            header = _build_seed_header(compact=True)
        if len(header.plain) > eff_width:
            header = _build_seed_header(compact=True, ultra_compact=True)
        if len(header.plain) > eff_width:
            header.truncate(eff_width, overflow="ellipsis")

    lines = [header]
    structured_public = obs.requires_public_episode_count
    matched_slots: set[str] = set()
    display_workers: list[WorkerSnapshot] = list(seed_workers)
    if seed_slot is not None and not seed_workers:
        display_workers.append(
            WorkerSnapshot(
                worker_id=seed_slot.slot_tag,
                role=seed_slot.role or "seed",
                family=seed_slot.model or "—",
                experiment_id=seed_slot.sandbox_phase or "seed",
                state=WorkerLifecycleState.RUNNING,
                sandbox_id=seed_slot.sandbox_id,
            )
        )
    display_workers.extend(lane_workers)
    if not display_workers and not slots:
        lines.append(Text("  none active", style="dim"))
        return lines

    max_state = max((len(w.state.value) for w in display_workers), default=5)
    max_lane = max((len(" ".join(w.worker_id.split())) for w in display_workers), default=4)
    max_role = max((len(" ".join(w.role.split())) for w in display_workers), default=4)
    max_model = max(
        (len(" ".join(w.family.split())) if w.family else 1 for w in display_workers),
        default=5,
    )
    max_exp = max(
        (len(" ".join(w.experiment_id.split())) if w.experiment_id else 1 for w in display_workers),
        default=3,
    )
    has_sb_markers = any(
        len(w.sandbox_ids) > 1 or bool(w.sandbox_shared_with) or w.sandbox_shared
        for w in display_workers
    )
    sb_cap = 26 if has_sb_markers else _MAX_SANDBOX_ID_CHARS
    max_sb = max(
        (
            len(label)
            for label in (
                *(
                    f"{w.sandbox_id.strip()}{_worker_sandbox_suffix(w)}"
                    for w in display_workers
                    if w.sandbox_id
                ),
                *(slot.sandbox_id.strip() for slot in obs.live_slots if slot.sandbox_id),
            )
        ),
        default=3,
    )

    # Overhead: 2 leading indent spaces + 5 single-space gaps between 6 columns = 7
    available = max(16, eff_width - 7)
    specs = (
        (min(9, max(5, max_state)), max(5, min(10, max_state)), 10, 2),
        (min(6, max(4, max_lane)), max(4, min(14, max_lane)), 14, 4),
        (min(5, max(4, max_role)), max(4, min(11, max_role)), 11, 3),
        (min(9, max(5, max_model)), max(5, min(24, max_model)), 24, 6),
        (min(5, max(3, max_exp)), max(3, min(14, max_exp)), 14, 4),
        (
            min(7, max(3, max_sb)),
            max(3, min(sb_cap, max_sb)),
            sb_cap,
            5,
        ),
    )
    state_w, lane_w, role_w, model_w, exp_w, sb_w = _allocate_column_widths(available, specs)

    h_state = _pick_col_header(state_w, "STATE", "ST")
    h_lane = _pick_col_header(lane_w, "LANE / ACTOR", "LANE", "LN")
    h_role = _pick_col_header(role_w, "ROLE", "RL")
    h_model = _pick_col_header(model_w, "MODEL / PROFILE", "MODEL", "MDL")
    h_exp = _pick_col_header(exp_w, "TASK / EXP", "EXP", "EX")
    h_sb = _pick_col_header(sb_w, "SANDBOX", "SBX")

    lines.append(
        Text(
            f"  {h_state:<{state_w}} {h_lane:<{lane_w}} {h_role:<{role_w}} "
            f"{h_model:<{model_w}} {h_exp:<{exp_w}} {h_sb}",
            style="bold",
        )
    )
    for worker in display_workers:
        slot = (
            slots.get(worker.experiment_id)
            or slots.get(worker.worker_id)
            or (seed_slot if _is_seed_worker(worker) else None)
        )
        state_label = _truncate_cell(worker.state.value, state_w)
        lane_label = _truncate_cell(worker.worker_id, lane_w)
        role_label = _truncate_cell(worker.role, role_w)
        model_label = _truncate_cell(worker.family, model_w)
        if worker.experiment_id and worker.experiment_id != "—":
            exp_raw = worker.experiment_id
        elif not worker.state.is_terminal and slot is not None and slot.sandbox_phase:
            exp_raw = slot.sandbox_phase
        else:
            exp_raw = "—"
        exp_label = _truncate_cell(exp_raw, exp_w)
        sandbox_id = (slot.sandbox_id if slot else None) or worker.sandbox_id
        if slot and slot.sandbox_backend == "docker" and slot.sandbox_id:
            sandbox_id = slot.sandbox_id.rsplit("-", 1)[-1]
        sandbox = _format_worker_sandbox(
            sandbox_id,
            worker if (slot is None or not slot.sandbox_id) else WorkerSnapshot(
                worker_id=worker.worker_id,
                role=worker.role,
                family=worker.family,
                experiment_id=worker.experiment_id,
                state=worker.state,
                sandbox_id=sandbox_id,
            ),
            sb_w,
        )

        row = Text("  ")
        row.append(f"{state_label:<{state_w}} ", style=_worker_state_style(worker.state))
        row.append(f"{lane_label:<{lane_w}} ", style="bold white")
        row.append(f"{role_label:<{role_w}} ", style="white")
        row.append(
            f"{model_label:<{model_w}} ",
            style="dim" if model_label == "—" else "bright_white",
        )
        row.append(f"{exp_label:<{exp_w}} ", style="dim" if exp_label == "—" else "bright_cyan")
        row.append(sandbox, style="dim" if sandbox == "—" else "magenta")
        if len(row.plain) > eff_width:
            row.truncate(eff_width, overflow="ellipsis")
        lines.append(row)
        if slot is not None and fields:
            matched_slots.add(slot.slot_tag)
            lines.extend(_worker_activity(
                slot, fields, eff_width, structured_public=structured_public, live_delta_s=live_delta,
                explicit_fields=explicit_fields,
            ))

    if fields:
        for slot_tag, slot in slots.items():
            if slot_tag not in matched_slots:
                label = Text(f"  {slot_tag} · live activity", style="cyan")
                label.truncate(eff_width, overflow="ellipsis")
                lines.append(label)
                lines.extend(_worker_activity(
                    slot, fields, eff_width, structured_public=structured_public, live_delta_s=live_delta,
                    explicit_fields=explicit_fields,
                ))
        if not slots and not obs.swarm_actors and any(worker.state.is_active for worker in display_workers):
            if obs.summary.origin is RunOrigin.CLOUD_SWARMS:
                active_sb = sum(1 for sb in obs.sandboxes if not sb.state.is_terminal)
                if active_sb > 0:
                    lines.append(Text(f"  Cloud sandboxes: {active_sb} active", style="dim"))
            else:
                lines.append(Text("  Worker telemetry unavailable", style="dim"))
    return lines


def render_research_log_tree(
    obs: RunObservation,
    *,
    width: Optional[int] = None,
) -> list[Text]:
    """Render hillclimb.research_log.v2 lineage tree with champion badge and colored deltas."""
    lines: list[Text] = [
        Text(
            f"Research Log Tree  ({obs.research_log_availability.value} · {len(obs.research_log)} entries)",
            style="bold",
        )
    ]
    if obs.research_log_availability is not FieldAvailability.AVAILABLE:
        lines.append(Text(f"status: {obs.research_log_availability.value}", style="dim"))
        return lines
    if not obs.research_log:
        lines.append(Text("empty", style="dim"))
        return lines

    from .pi_mode import extract_pi_ledger_rows

    minimize = bool(obs.objectives and obs.objectives[0].direction == "minimize")
    champion_id = next(
        (obs.research_log[row.index - 1].entry_id for row in extract_pi_ledger_rows(obs, minimize=minimize)
         if row.is_champion),
        None,
    )

    by_id: dict[str, ResearchLogNode] = {node.entry_id: node for node in obs.research_log}
    children: dict[Optional[str], list[ResearchLogNode]] = defaultdict(list)
    for node in obs.research_log:
        parent = node.parent_id if node.parent_id in by_id else None
        children[parent].append(node)

    visited: set[str] = set()

    def _walk(parent_id: Optional[str], prefix: str, depth: int) -> None:
        if depth > 24:
            return
        group = children.get(parent_id, [])
        for idx, node in enumerate(group):
            if node.entry_id in visited:
                continue
            visited.add(node.entry_id)
            is_last = idx == len(group) - 1
            is_champion = champion_id is not None and node.entry_id == champion_id
            branch = "" if depth == 0 else ("└─ " if is_last else "├─ ")

            row = Text()
            if prefix or branch:
                row.append(f"{prefix}{branch}", style="dim")
            if is_champion:
                row.append("★ ", style="bold bright_green")
            row.append(
                f"{node.kind} ",
                style="bold bright_green" if is_champion else "cyan",
            )
            row.append(
                node.entry_id,
                style="bold bright_white" if is_champion else "bold white",
            )
            if node.worker_id:
                row.append(f" [{node.worker_id}]", style="dim")

            score_txt = format_optional_number(node.score)
            row.append("  score=", style="dim")
            row.append(
                score_txt,
                style=(
                    "bold bright_green"
                    if is_champion
                    else ("dim" if score_txt == "—" else "white")
                ),
            )
            if node.delta is not None:
                delta_style = (
                    "bold green"
                    if node.delta > 0
                    else ("bold red" if node.delta < 0 else "dim")
                )
                row.append(f" ({node.delta:+.3f})", style=delta_style)
            if node.status:
                status_lower = node.status.lower()
                status_style = (
                    "bold red"
                    if "fail" in status_lower
                    else (
                        "green"
                        if status_lower in {"kept", "promoted", "accepted"}
                        else "dim"
                    )
                )
                row.append(f" {node.status}", style=status_style)
            if node.title:
                row.append(
                    f"  {node.title}",
                    style="bright_white" if is_champion else "white",
                )
            lines.append(row)
            next_prefix = prefix + ("" if depth == 0 else ("   " if is_last else "│  "))
            _walk(node.entry_id, next_prefix, depth + 1)

    _walk(None, "", 0)
    if width is not None:
        eff_width = max(24, width)
        for line in lines:
            if len(line.plain) > eff_width:
                line.truncate(eff_width - 1)
                line.append("…", style="dim")
    return lines


_WIRE_PHASE_ALIASES: Mapping[str, BoxPhase] = {"cooling": BoxPhase.COOLDOWN, "disabled": BoxPhase.PAUSED}
_VISUAL_PANEL_TEMPLATES: frozenset[str] = frozenset(
    {"metric_sparkline", "slot_telemetry", "budget_burn", "custom_card"}
)
_TEMPLATE_DEFAULTS_BY_NAME: Mapping[str, Mapping[str, object]] = {
    str(item["name"]): item for item in list_temper_box_templates()
}
_PHASE_STYLES: Mapping[str, str] = {
    "triggered": "bold green",
    "armed": "bold cyan",
    "cooldown": "bold yellow",
    "cooling": "bold yellow",
    "paused": "bold yellow",
    "disabled": "bold yellow",
    "exhausted": "bold red",
    "failed": "bold red",
    "completed": "green",
    "done": "green",
}
_PHASE_LABELS: Mapping[str, str] = {
    "armed": "armed",
    "triggered": "triggered",
    "cooldown": "cooldown",
    "cooling": "cooldown",
    "paused": "paused",
    "disabled": "paused",
    "completed": "done",
    "exhausted": "done",
}
_OWNER_STYLES: Mapping[str, str] = {
    "pi_agent": "bold magenta",
    "ar_worker": "bold cyan",
    "user": "bold yellow",
}


def _box_phase_label(phase: str) -> str:
    norm = phase.strip().lower()
    return _PHASE_LABELS.get(norm, norm or "armed")


def _box_phase_style(phase: str) -> str:
    return _PHASE_STYLES.get(phase.strip().lower(), "white")


def _box_owner_style(owner_kind: str) -> str:
    return _OWNER_STYLES.get(owner_kind.strip().lower(), "dim")


def _short_box_ts(raw: Optional[str]) -> str:
    if not raw or not raw.strip():
        return "—"
    text = raw.strip()
    return text.split("T", 1)[1][:8] if "T" in text else text[:8]


def _extract_last_output_lines(last_output: Optional[str | Mapping[str, object]]) -> list[str]:
    if isinstance(last_output, str) and last_output.strip():
        return [line for line in last_output.splitlines() if line.strip()]
    if isinstance(last_output, Mapping):
        raw_lines = last_output.get("lines")
        if isinstance(raw_lines, list) and raw_lines:
            return [str(line) for line in raw_lines if str(line).strip()]
        summary = last_output.get("summary")
        if isinstance(summary, str) and summary.strip():
            return [summary.strip()]
    return []


def temper_box_status_label(snap: TemperBoxSnapshot) -> str:
    phase = snap.phase.strip().lower()
    if phase == "armed":
        if snap.template in _VISUAL_PANEL_TEMPLATES or snap.template == FLEET_ROWS_TEMPLATE:
            return "Live"
        return "Watching"
    return {
        "triggered": "Alerted",
        "cooldown": "Cooldown",
        "cooling": "Cooldown",
        "disabled": "Paused",
        "done": "Completed",
        "exhausted": "Limit reached",
    }.get(phase, phase.capitalize() or "Status unavailable")


def render_temper_panel_header(snap: TemperBoxSnapshot, *, width: int) -> Text:
    """Identify the feeding box and keep its status visible in a narrow panel."""
    header = Text()
    header.append(f"[{temper_box_status_label(snap)}]", style=_box_phase_style(snap.phase))
    header.append(f" {snap.name}", style="bold")
    header.append(f" · rev {snap.revision}", style="dim")
    header.truncate(max(1, width), overflow="ellipsis")
    return header


def temper_box_activity(
    snap: TemperBoxSnapshot, *, now_epoch_s: float
) -> tuple[str, str | None, str | None]:
    """Return the latest observed value or recorded output with its own timestamp."""
    if snap.last_sample:
        content = snap.last_sample
        event_epoch = snap.last_sample_at_epoch_s
    else:
        output = snap.last_output
        summary = output.get("summary") if isinstance(output, Mapping) else None
        if isinstance(summary, str) and summary.strip():
            content = summary
        else:
            lines = _extract_last_output_lines(output)
            content = lines[0] if lines else ""
        if not content:
            active = snap.phase in {"armed", "triggered", "cooldown", "cooling"}
            status = "Awaiting data" if active else "No data observed"
            return status, None, None
        event_epoch = None
        if snap.last_fired_at:
            try:
                fired_at = datetime.fromisoformat(snap.last_fired_at.replace("Z", "+00:00"))
                if fired_at.tzinfo is None:
                    fired_at = fired_at.replace(tzinfo=timezone.utc)
                event_epoch = fired_at.timestamp()
            except (OverflowError, OSError, ValueError):
                pass
    content = " ".join(content.split())
    if event_epoch is None:
        return content, None, None
    try:
        observed_at = datetime.fromtimestamp(event_epoch, timezone.utc)
        today = datetime.fromtimestamp(now_epoch_s, timezone.utc).date()
    except (OverflowError, OSError, ValueError):
        return content, None, None
    timestamp = observed_at.strftime("%H:%M:%SZ" if observed_at.date() == today else "%Y-%m-%d %H:%M:%SZ")
    elapsed = max(0, int(now_epoch_s - event_epoch))
    for unit, seconds in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        if elapsed >= seconds:
            return content, timestamp, f"{elapsed // seconds}{unit} ago"
    return content, timestamp, "just now"


def _format_box_last_event(snap: TemperBoxSnapshot) -> str:
    lines = _extract_last_output_lines(snap.last_output)
    if lines:
        return " ".join(lines[0].split())
    if isinstance(snap.last_output, Mapping) and snap.last_output:
        return " ".join(f"{k}={v}" for k, v in list(snap.last_output.items())[:3])
    if snap.last_fired_at:
        return f"fired {_short_box_ts(snap.last_fired_at)}"
    if snap.last_evaluated_at:
        return f"eval {_short_box_ts(snap.last_evaluated_at)}"
    return "—"


def snapshot_to_temper_box_state(snap: TemperBoxSnapshot) -> TemperBoxState:
    """Convert a wire `TemperBoxSnapshot` into an executable `TemperBoxState`."""
    tpl_meta = _TEMPLATE_DEFAULTS_BY_NAME.get(snap.template, {})
    raw_phase = snap.phase.strip().lower()
    phase = _WIRE_PHASE_ALIASES[raw_phase] if raw_phase in _WIRE_PHASE_ALIASES else parse_box_phase(raw_phase)
    default_acts = tpl_meta.get("default_actions")
    actions = (
        tuple(str(a).strip() for a in snap.actions if str(a).strip())
        if snap.actions
        else (
            tuple(str(a) for a in default_acts)
            if isinstance(default_acts, (list, tuple)) and default_acts
            else ("render_panel",)
        )
    )
    has_wake = "wake_agent" in actions
    default_cd = tpl_meta.get("default_cooldown_seconds")
    cooldown_s = (
        int(round(float(snap.cooldown_seconds)))
        if snap.cooldown_seconds is not None
        else (int(default_cd) if isinstance(default_cd, int) else (MIN_WAKE_COOLDOWN_SECONDS if has_wake else 0))
    )
    default_mf = tpl_meta.get("default_max_fires")
    max_fires = (
        snap.max_fires
        if snap.max_fires is not None or not has_wake
        else (int(default_mf) if isinstance(default_mf, int) else DEFAULT_WAKE_MAX_FIRES)
    )
    if isinstance(snap.last_output, Mapping):
        last_output: Optional[dict[str, object]] = dict(snap.last_output)
    elif isinstance(snap.last_output, str) and snap.last_output.strip():
        last_output = {"summary": snap.last_output.strip(), "lines": [snap.last_output.strip()]}
    else:
        last_output = None

    return TemperBoxState(
        box_id=snap.box_id,
        template=snap.template,
        title=snap.name,
        owner_kind=parse_owner_kind(snap.owner_kind),
        owner_id=snap.owner_id,
        updated_by=snap.updated_by or f"{snap.owner_kind}:{snap.owner_id}",
        run_id=snap.run_id,
        revision=max(1, int(snap.revision)),
        phase=phase,
        params=dict(snap.params) if snap.params else {},
        actions=actions,
        cooldown_seconds=cooldown_s,
        max_fires=max_fires,
        fire_count=max(0, int(snap.fire_count)),
        last_fired_at=parse_iso_timestamp_epoch_s(snap.last_fired_at),
        last_output=last_output,
        state_cursor=dict(snap.state_cursor) if snap.state_cursor else {},
    )


def _format_box_name_with_rev(name: str, revision: int, max_chars: int) -> str:
    rev_tag = f" r{revision}"
    if max_chars <= len(rev_tag) + 2:
        return _truncate_cell(f"{name}{rev_tag}", max_chars)
    return f"{_truncate_cell(name, max_chars - len(rev_tag))}{rev_tag}"


def _style_panel_body_line(template: str, raw_line: str, max_width: int) -> Text:
    fitted = raw_line if len(raw_line) <= max_width else f"{raw_line[: max(1, max_width - 1)]}…"
    row = Text("    ")
    if template == "budget_burn":
        style = ("bold yellow" if "—%" in fitted else "bold green") if "%" in fitted else "bright_cyan"
    elif template == "metric_sparkline":
        style = "bright_cyan"
    elif template == "slot_telemetry" and fitted.startswith("SLOT "):
        style = "bold"
    else:
        style = "white"
    row.append(fitted, style=style)
    return row


def render_temper_boxes_panel(
    obs: RunObservation,
    *,
    width: int = 100,
    now_epoch_s: Optional[float] = None,
) -> list[Text]:
    """Render Temper Boxes status table (with owner + revision) and evaluated visual panels."""
    eff_width = max(24, width)
    boxes = obs.temper_boxes
    if not boxes and not obs.temper_boxes_reported:
        return [Text("Temper Boxes", style="bold cyan"), Text("  inventory unavailable", style="dim")]
    active_count = sum(
        1 for b in boxes if b.phase.strip().lower() not in {"paused", "completed", "exhausted", "disabled"}
    )
    header = Text("Temper Boxes  ", style="bold cyan")
    header.append(f"{active_count} active", style="bold green" if active_count > 0 else "dim")
    header.append(" · ", style="dim")
    header.append(f"{len(boxes)} total", style="bright_cyan")
    if len(header.plain) > eff_width:
        header.truncate(eff_width)

    lines: list[Text] = [header]
    if not boxes:
        lines.append(Text("  none configured", style="dim"))
        return lines

    now_s = float(now_epoch_s) if now_epoch_s is not None else time.time()
    box_cells = [f"{b.name} r{b.revision}" for b in boxes]
    owner_cells = [f"{b.owner_kind}:{b.owner_id}" for b in boxes]
    tpl_cells = [b.template for b in boxes]
    phase_cells = [_box_phase_label(b.phase) for b in boxes]
    fires_cells = [f"{b.fire_count}/{b.max_fires}" if b.max_fires is not None else str(b.fire_count) for b in boxes]
    last_cells = [_format_box_last_event(b) for b in boxes]

    available = max(16, eff_width - 7)  # 2 indent + 5 gaps
    specs = (
        (6, max(4, min(18, max((len(c) for c in box_cells), default=6))), 18, 4),
        (7, max(5, min(16, max((len(c) for c in owner_cells), default=7))), 16, 4),
        (6, max(8, min(16, max((len(c) for c in tpl_cells), default=8))), 16, 3),
        (5, max(5, min(10, max((len(c) for c in phase_cells), default=5))), 10, 2),
        (3, max(5, min(7, max((len(c) for c in fires_cells), default=5))), 7, 1),
        (4, max(10, min(28, max((len(c) for c in last_cells), default=10))), max(24, available - 67), 6),
    )
    box_w, owner_w, tpl_w, phase_w, fires_w, last_w = _allocate_column_widths(available, specs)
    hdr_line = Text(
        f"  {_pick_col_header(box_w, 'BOX', 'BX'):<{box_w}} "
        f"{_pick_col_header(owner_w, 'OWNER', 'OWN'):<{owner_w}} "
        f"{_pick_col_header(tpl_w, 'TEMPLATE', 'TPL'):<{tpl_w}} "
        f"{_pick_col_header(phase_w, 'PHASE', 'PH'):<{phase_w}} "
        f"{_pick_col_header(fires_w, 'FIRES', 'FR'):<{fires_w}} "
        f"{_pick_col_header(last_w, 'LAST EVENT', 'LAST')}",
        style="bold",
    )
    if len(hdr_line.plain) > eff_width:
        hdr_line.truncate(eff_width)
    lines.append(hdr_line)

    for snap, owner_txt, phase_txt, fires_txt, last_txt in zip(boxes, owner_cells, phase_cells, fires_cells, last_cells):
        c_last = _truncate_cell(last_txt, last_w)
        row = Text("  ")
        row.append(f"{_format_box_name_with_rev(snap.name, snap.revision, box_w):<{box_w}} ", style="bold bright_white")
        row.append(f"{_truncate_cell(owner_txt, owner_w):<{owner_w}} ", style=_box_owner_style(snap.owner_kind))
        row.append(f"{_truncate_cell(snap.template, tpl_w):<{tpl_w}} ", style="cyan")
        row.append(f"{_truncate_cell(phase_txt, phase_w):<{phase_w}} ", style=_box_phase_style(snap.phase))
        row.append(f"{_truncate_cell(fires_txt, fires_w):<{fires_w}} ", style="yellow" if snap.fire_count > 0 else "dim")
        row.append(c_last, style="dim" if c_last == "—" else "white")
        if len(row.plain) > eff_width:
            row.truncate(eff_width)
        lines.append(row)
        content, timestamp, age = temper_box_activity(snap, now_epoch_s=now_s)
        activity = Text("    ")
        if age:
            activity.append(f"{age} · ", style="cyan")
        if timestamp:
            activity.append(f"{timestamp} · ", style="dim")
        activity.append(
            content,
            style="bright_white" if snap.last_sample else ("white" if (age or timestamp) else "dim"),
        )
        activity.truncate(eff_width, overflow="ellipsis")
        lines.append(activity)

    panel_boxes = [b for b in boxes if b.template in _VISUAL_PANEL_TEMPLATES]
    if not panel_boxes:
        return lines

    lines.append(Text(""))
    sec_hdr = Text(f"── Live Panels ({len(panel_boxes)}) " + "─" * max(4, eff_width - 20), style="bold cyan")
    if len(sec_hdr.plain) > eff_width:
        sec_hdr.truncate(eff_width)
    lines.append(sec_hdr)

    body_max = max(16, eff_width - 4)
    for snap in panel_boxes:
        card_hdr = Text("  ▸ ", style="bold cyan")
        card_hdr.append_text(render_temper_panel_header(snap, width=eff_width - 4))
        lines.append(card_hdr)

        low_phase = snap.phase.strip().lower()
        if low_phase in {"paused", "completed", "exhausted", "disabled"}:
            rendered_lines = _extract_last_output_lines(snap.last_output) or [f"({low_phase})"]
        else:
            try:
                next_state, _intents, _receipt = step_temper_box(
                    snapshot_to_temper_box_state(snap), obs, now_epoch_s=now_s
                )
                rendered_lines = _extract_last_output_lines(next_state.last_output) or _extract_last_output_lines(
                    snap.last_output
                )
            except (TemperBoxValidationError, ValueError, TypeError) as exc:
                err_txt = Text(f"    ! box error: {exc}", style="bold red")
                if len(err_txt.plain) > eff_width:
                    err_txt.truncate(eff_width)
                lines.append(err_txt)
                continue

        if not rendered_lines:
            lines.append(Text("    —", style="dim"))
        else:
            lines.extend(_style_panel_body_line(snap.template, raw_body_line, body_max) for raw_body_line in rendered_lines)

    return lines
