"""Pi-autoresearch UX-compatible ledger view, confidence metric, and HTML export.

Pure projection functions over frozen `RunObservation` models from `tui_model.py`.
Follows SynthStyle:
- `missing_measurement_is_never_zero` (#20): unmeasured confidence, baseline, or cost stays `None`.
- `one_authoritative_source` (#22): reads `WorkerLifecycleState.is_terminal` and `RunLifecycleState`.
- Zero instructional prose; dense scannable experiment ledger matching `pi-autoresearch 2.0`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import html as _html
import math
from pathlib import Path
import statistics
import time
from typing import Any, Optional

from rich.text import Text

from ..domain.run_projection import live_slot_elapsed_seconds, project_run
from ..tui_model import (
    ResearchLogNode,
    RunLifecycleState,
    RunObservation,
    RunSummary,
    TemperBoxSnapshot,
    format_optional_duration,
    format_optional_usd,
)
from .run_header import (
    extract_pause_reason,
    format_run_spend,
    is_non_scoring_objective,
    live_wall_seconds,
    render_run_header_lines,
)
from .sections import compute_cache_hit_pct, temper_box_activity, temper_box_status_label

__all__ = [
    "PiLedgerRow",
    "compute_marginal_confidence",
    "export_live_html_dashboard",
    "extract_pi_ledger_rows",
    "format_pi_box_phase",
    "render_active_run_previews",
    "render_pi_boxes_stack_tokens",
    "render_pi_ledger_lines",
]

_DEFAULT_MAX_VISIBLE_ROWS = 10
_MAX_INLINE_BOXES = 3
_MAX_STACK_BOXES = 3
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_VISUAL_PANEL_TEMPLATES = frozenset({"metric_sparkline", "slot_telemetry", "budget_burn", "custom_card"})
_ACTIVE_BOX_PHASES = frozenset({"armed", "triggered", "firing", "cooldown", "cooling"})


def format_pi_box_phase(phase: str) -> str:
    """Return a clean, consistent display label for a Temper Box phase."""
    low = phase.strip().lower()
    return {
        "armed": "Armed",
        "triggered": "Triggered",
        "firing": "Triggered",
        "cooldown": "Cooling",
        "cooling": "Cooling",
        "paused": "Paused",
        "disabled": "Paused",
        "completed": "Done",
        "exhausted": "Done",
        "done": "Done",
        "failed": "Failed",
    }.get(low, low.capitalize() if low else "Armed")


def _truncate_text(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len == 1:
        return "…"
    return text[: max_len - 1] + "…"


def render_pi_boxes_stack_tokens(
    boxes: Sequence[TemperBoxSnapshot],
    *,
    width: int = 80,
    max_rows: int = _MAX_STACK_BOXES,
    now_epoch_s: Optional[float] = None,
    on_open_boxes: Optional[Callable[[Any], Any]] = None,
) -> list[tuple[Any, ...]]:
    """Render width-clamped `prompt_toolkit` formatted-text tokens for `pi_boxes_stack`."""
    eff_width = max(16, int(width))
    if not boxes:
        return [("class:muted", _truncate_text("Temper Boxes: 0 armed · [6] Boxes", eff_width))]

    active_n = sum(1 for b in boxes if b.phase.strip().lower() in _ACTIVE_BOX_PHASES)
    visible = min(_MAX_STACK_BOXES, max(1, int(max_rows)))
    now_wall = now_epoch_s if now_epoch_s is not None else time.time()

    header_title = f"Temper Boxes ({active_n}/{len(boxes)})"
    header_action = " · [6] Details"
    tokens: list[tuple[Any, ...]] = []
    if len(header_title) + len(header_action) <= eff_width:
        tokens.append(("class:pane-title", header_title))
        if on_open_boxes is not None:
            tokens.append(("class:user-text underline", header_action, on_open_boxes))
        else:
            tokens.append(("class:user-text underline", header_action))
    else:
        tokens.append(("class:pane-title", _truncate_text(header_title, eff_width)))

    for box in boxes[:visible]:
        tokens.append(("", "\n"))
        low_phase = box.phase.strip().lower()
        is_panel = box.template in _VISUAL_PANEL_TEMPLATES
        is_active = low_phase in _ACTIVE_BOX_PHASES
        is_cooling = low_phase in {"cooldown", "cooling"}
        glyph = "▤" if is_panel else ("●" if is_active else "○")
        glyph_style = (
            "class:tool-ok"
            if low_phase in {"armed", "triggered", "firing"}
            else ("class:brand" if is_cooling else "class:muted")
        )
        label = box.template if box.name == box.box_id else box.name
        status = "Cooling" if is_cooling else temper_box_status_label(box)
        status_tag = f" [{status}]"
        alerts_suffix = ""
        if not is_panel:
            if box.max_fires is not None:
                alerts_suffix = f" · {box.fire_count}/{box.max_fires} alerts"
            elif box.fire_count:
                alert_label = "alert" if box.fire_count == 1 else "alerts"
                alerts_suffix = f" · {box.fire_count} {alert_label}"

        glyph_prefix = f"{glyph} "
        reserved = len(glyph_prefix) + len(status_tag)
        if reserved + len(alerts_suffix) + 4 > eff_width:
            alerts_suffix = ""
        max_label = max(4, eff_width - reserved - len(alerts_suffix))
        clamped_label = _truncate_text(label, max_label)
        tokens.append((glyph_style, glyph_prefix))
        tokens.append(("class:user-text", clamped_label))
        tokens.append((glyph_style, status_tag))
        if alerts_suffix:
            tokens.append(("class:muted", alerts_suffix))

        content, _timestamp, age = temper_box_activity(box, now_epoch_s=now_wall)
        prefix = f"  {age} · " if age else "  "
        if len(prefix) >= eff_width:
            prefix = "  "
        clamped_content = _truncate_text(content, max(1, eff_width - len(prefix)))
        tokens.append(("class:muted", f"\n{prefix}"))
        tokens.append(("class:user-text" if age else "class:muted", clamped_content))

    if len(boxes) > visible:
        more_label = _truncate_text(f"+{len(boxes) - visible} more", eff_width)
        tokens.append(("class:muted", f"\n{more_label}"))
    return tokens


@dataclass(frozen=True, slots=True)
class PiLedgerRow:
    """One experiment row in the pi-autoresearch-compatible ledger table."""

    index: int
    commit: str
    lane: str
    score: Optional[float]
    delta: Optional[float]
    status: str
    description: str
    is_champion: bool = False
    wall_seconds: Optional[float] = None
    cost_usd: Optional[float] = None


def compute_marginal_confidence(
    scores: Sequence[float],
    *,
    minimize: bool = False,
) -> Optional[float]:
    """Compute improvement-to-noise ratio (`|best - baseline| / MAD_sigma`) after 3+ runs.

    Returns `None` when fewer than 3 finite scores exist or noise floor is zero (never fabricates).
    """
    clean = [float(s) for s in scores if s is not None]
    if len(clean) < 3:
        return None
    baseline = clean[0]
    best = min(clean) if minimize else max(clean)
    gain = abs(best - baseline)
    med = statistics.median(clean)
    abs_devs = [abs(x - med) for x in clean]
    mad = statistics.median(abs_devs)
    noise = mad * 1.4826
    if noise <= 1e-12:
        if len(clean) >= 3:
            stdev = statistics.pstdev(clean)
            if stdev <= 1e-12:
                return None
            noise = stdev
        else:
            return None
    return round(gain / noise, 1)


_REJECTED_OR_FAILED_STATUSES = frozenset({
    "discard",
    "discarded",
    "rejected",
    "disqualified",
    "checks",
    "checks_failed",
    "crash",
    "crashed",
    "error",
    "fail",
    "failed",
    "timeout",
    "timed_out",
    "canceled",
    "aborted",
    "cancelled",
})

_ACCEPTED_STATUSES = frozenset({"accepted", "keep", "kept", "promoted"})
_ATTEMPT_KINDS = frozenset({"experiment", "actor", "fork", "failure"})


def _is_baseline_node(node: ResearchLogNode) -> bool:
    return node.kind.lower() == "seed" or (
        node.kind.lower() == "observation" and node.title.strip().lower().startswith("seed (")
    )


def _is_incumbent_measurement(node: ResearchLogNode) -> bool:
    if node.score is None or not math.isfinite(node.score) or _is_rejected_or_failed_node(node):
        return False
    return _is_baseline_node(node) or node.kind.lower() in _ATTEMPT_KINDS | {"promotion"}


def _is_rejected_or_failed_node(node: ResearchLogNode) -> bool:
    """Return True when a research-log node was discarded, rejected, disqualified, or failed."""
    low_kind = node.kind.lower()
    low_status = str(getattr(node, "status", "") or "").strip().lower()
    low_title = node.title.lower()
    if low_status in _REJECTED_OR_FAILED_STATUSES:
        return True
    if low_kind == "seed":
        return False
    if any(tok in low_title or tok in low_status for tok in ("disqualified", "checks_failed", "rejected")):
        return True
    if any(tok in low_title or tok in low_status for tok in ("crash", "error", "fail", "timeout")):
        return True
    return False


def _node_status_label(
    node: ResearchLogNode,
    *,
    is_new_best: bool = False,
) -> str:
    low_title = node.title.lower()
    low_kind = node.kind.lower()
    low_status = str(getattr(node, "status", "") or "").strip().lower()
    if _is_baseline_node(node):
        return "base"
    if low_kind == "run_start":
        return "start"
    if low_kind not in _ATTEMPT_KINDS:
        return "record"
    if low_status in {"timeout", "timed_out"}:
        return "timeout"
    if low_status in {"aborted", "canceled", "cancelled"}:
        return "stopped"
    if any(tok in low_title or tok in low_status for tok in ("disqualified", "checks_failed", "rejected")):
        return "checks"
    if any(tok in low_title or tok in low_status for tok in ("crash", "error", "fail", "timeout")):
        return "crash"
    if low_status in {"discard", "discarded"}:
        return "discard"
    if node.score is None or not math.isfinite(node.score):
        return "unscored"
    if is_new_best or low_status in _ACCEPTED_STATUSES or "promoted" in low_title or "keep" in low_title:
        return "keep"
    return "discard"


def _extract_short_commit(node: ResearchLogNode) -> str:
    title = node.title.strip()
    if title.endswith(")") and "(" in title:
        candidate = title.rsplit("(", 1)[1].rstrip(")").strip()
        if 4 <= len(candidate) <= 16 and " " not in candidate:
            return candidate[:8]
    return node.entry_id[:8]


def _extract_clean_description(node: ResearchLogNode) -> str:
    desc = node.title.strip()
    if desc.endswith(")") and "(" in desc:
        head, tail = desc.rsplit("(", 1)
        inner = tail.rstrip(")").strip()
        if 4 <= len(inner) <= 16 and " " not in inner:
            desc = head.strip()
    return desc or node.kind


def extract_pi_ledger_rows(
    obs: RunObservation,
    *,
    minimize: bool = False,
) -> tuple[PiLedgerRow, ...]:
    """Project `obs.research_log` into ordered `PiLedgerRow` entries with champion badge.

    Discarded, rejected, disqualified, and failed nodes never become champion or
    update the running incumbent score.
    """
    nodes = list(obs.research_log)
    if not nodes:
        return ()

    eligible_scores = [
        n.score
        for n in nodes
        if _is_incumbent_measurement(n)
    ]
    best_score = (min(eligible_scores) if minimize else max(eligible_scores)) if eligible_scores else None
    champion_idx: Optional[int] = None
    if best_score is not None:
        for idx, node in enumerate(nodes):
            if (
                _is_incumbent_measurement(node)
                and node.score is not None
                and abs(node.score - best_score) <= 1e-12
            ):
                champion_idx = idx

    rows: list[PiLedgerRow] = []
    running_best: Optional[float] = None
    for idx, node in enumerate(nodes, start=1):
        is_new_best = False
        if node.score is not None and _is_incumbent_measurement(node):
            if running_best is None:
                running_best = node.score
            elif (node.score < running_best) if minimize else (node.score > running_best):
                running_best = node.score
                if not _is_baseline_node(node):
                    is_new_best = True
        desc = (
            node.summary.strip()
            if isinstance(node.summary, str) and node.summary.strip()
            else _extract_clean_description(node)
        )
        rows.append(
            PiLedgerRow(
                index=idx,
                commit=_extract_short_commit(node),
                lane=((node.worker_id or node.entry_id) if node.kind.lower() in _ATTEMPT_KINDS else node.entry_id)[:12],
                score=node.score,
                delta=node.delta,
                status=_node_status_label(node, is_new_best=is_new_best),
                description=desc,
                is_champion=(champion_idx is not None and (idx - 1) == champion_idx),
                wall_seconds=node.wall_seconds,
                cost_usd=node.cost_usd,
            )
        )
    return tuple(rows)


def _primary_metric_meta(obs: RunObservation) -> tuple[str, bool]:
    if obs.objectives:
        obj = obs.objectives[0]
        name = obj.metric.name if obj.metric is not None else obj.id
        return name or "score", obj.direction == "minimize"
    return "reward", False


def _status_style(status: str) -> str:
    if status == "keep":
        return "bold green"
    if status == "base":
        return "bold cyan"
    if status in {"discard", "timeout", "stopped"}:
        return "yellow"
    if status in {"start", "record", "unscored"}:
        return "dim"
    return "bold red"


def _format_compact_tokens(total: Optional[int]) -> Optional[str]:
    if total is None or total <= 0:
        return None
    if total >= 1_000_000:
        return f"{total / 1_000_000:.1f}M tok"
    if total >= 1_000:
        return f"{total / 1_000:.0f}k tok"
    return f"{total} tok"


def _render_live_slot_rows(
    obs: RunObservation,
    *,
    spinner: str,
    width: int,
    now_epoch_s: Optional[float] = None,
) -> list[Text]:
    """Render live intra-slot progress rows for active sandboxes and workers."""
    if obs.summary.state not in {RunLifecycleState.RUNNING, RunLifecycleState.PENDING}:
        return []
    out: list[Text] = []
    seen_tags: set[str] = set()
    for slot in obs.live_slots[:8]:
        seen_tags.add(slot.slot_tag)
        row = Text(f"  {spinner}  ", style="bold cyan")
        row.append(f"{slot.slot_tag:<12}", style="cyan")
        row.append("  running", style="bold green")
        elapsed = (
            live_slot_elapsed_seconds(obs, slot, now_epoch_s=now_epoch_s)
            if now_epoch_s is not None
            else slot.elapsed_seconds
        )
        if elapsed is not None:
            row.append(f"  {format_optional_duration(elapsed):>7}", style="white")
        bits: list[str] = []
        if slot.sandbox_phase:
            bits.append(slot.sandbox_phase)
        if slot.turns > 0:
            bits.append(f"{slot.turns}t")
        tok_str = _format_compact_tokens(slot.total_tokens)
        if tok_str:
            bits.append(tok_str)
        if slot.input_tokens and slot.cached_tokens is not None and slot.input_tokens > 0:
            hit_pct = max(0.0, min(100.0, (slot.cached_tokens / slot.input_tokens) * 100.0))
            bits.append(f"{hit_pct:.0f}% hit")
        if slot.public_score is not None and (slot.public_episodes or not obs.requires_public_episode_count):
            if slot.public_episodes:
                bits.append(f"public {slot.public_score:.4f} ({slot.public_episodes} ep, unverified)")
            else:
                bits.append(f"public {slot.public_score:.4f} (unverified)")
        if slot.cost_usd is not None:
            bits.append(format_optional_usd(slot.cost_usd))
        if bits:
            row.append("  " + " · ".join(bits), style="yellow")
        if slot.last_action:
            row.append(f"  {slot.last_action}", style="dim")
        if len(row.plain) > width:
            row.truncate(width)
        out.append(row)

    for w in obs.workers:
        if not w.state.is_active or w.worker_id in seen_tags or w.experiment_id in seen_tags:
            continue
        if len(out) >= 8:
            break
        row = Text(f"  {spinner}  ", style="bold cyan")
        row.append(f"{w.worker_id}", style="cyan")
        row.append("  running  ", style="bold green")
        row.append(f"{w.role} · {w.family}", style="dim")
        if len(row.plain) > width:
            row.truncate(width)
        out.append(row)
    return out


def render_active_run_previews(
    entries: Sequence[tuple[RunSummary, Optional[RunObservation]]],
    *,
    selected: Optional[RunSummary] = None,
    degraded: bool = False,
    width: int = 100,
    now_epoch_s: Optional[float] = None,
    compact: bool = False,
    fields: Sequence[str] | None = None,
) -> list[Text]:
    """Build the scrollable previews for the top-pane Active Runs tab."""
    from .run_preview import render_run_preview

    lines = [Text(f"Active Runs ({len(entries)})  ·  [F6] ledger  ·  [F7] controls", style="bold cyan")]
    if degraded:
        lines.append(Text("Fleet data incomplete", style="yellow"))
    if not entries:
        lines.append(Text("No active runs", style="dim"))
    for summary, observation in entries:
        is_selected = selected is not None and selected.qualified_run_id == summary.qualified_run_id
        if not compact:
            lines.append(Text(""))
        lines.extend(render_run_preview(
            summary,
            observation,
            width=width,
            one_line=compact,
            selected=is_selected,
            now_epoch_s=now_epoch_s,
            fields=fields if fields is not None else ("limits", "objective", "trial", "temper_boxes", "sandbox"),
        ))
    return lines


def render_pi_ledger_lines(
    obs: RunObservation,
    *,
    max_rows: int = _DEFAULT_MAX_VISIBLE_ROWS,
    expanded: bool = False,
    width: int = 100,
    now_epoch_s: Optional[float] = None,
    run_position: Optional[tuple[int, int]] = None,
    compact: bool = False,
    preview_fields: Sequence[str] | None = None,
    show_boxes: bool = True,
) -> list[Text]:
    """Render a compact pi-autoresearch-style experiment ledger for any local or cloud run."""
    if compact:
        from .run_preview import render_run_preview

        effective_width = max(36, width - 2)
        live_now = now_epoch_s if now_epoch_s is not None else time.time()
        return render_run_preview(
            obs.summary,
            obs,
            width=effective_width,
            one_line=True,
            selected=True,
            now_epoch_s=live_now,
            fields=preview_fields,
        )
    live_now = now_epoch_s if now_epoch_s is not None else time.time()
    proj = project_run(obs, now_epoch_s=live_now)
    metric_name = proj.primary_objective.name
    minimize = proj.primary_objective.minimize
    rows = extract_pi_ledger_rows(obs, minimize=minimize)
    summary = obs.summary
    budget = obs.budget

    dur_str = format_optional_duration(proj.clock.wall_seconds)

    # Top pi-style divider bar (reserve 2 cols for ScrollbarMargin gutter)
    effective_width = max(36, width - 2)
    mode_hint = "[x] collapse" if expanded else "[x] expand"
    left_prefix = "── "
    full_left_title = "hillclimb · autoresearch "
    short_left_title = "hillclimb "
    pos_prefix = f"Run {run_position[0]}/{run_position[1]} · " if run_position is not None else ""
    controls_hint = " · [Esc] pause" if summary.controls_enabled else " · read-only"
    full_right = f" {pos_prefix}{mode_hint} · [F6] active runs{controls_hint}"
    if len(left_prefix) + len(full_left_title) + 2 + len(full_right) <= effective_width:
        left_title = full_left_title
        right_text = full_right
    elif len(left_prefix) + len(short_left_title) + 2 + len(full_right) <= effective_width:
        left_title = short_left_title
        right_text = full_right
    else:
        left_title = short_left_title
        right_candidates = (
            f" {pos_prefix}{mode_hint}{controls_hint}",
            f" {pos_prefix}{mode_hint}",
            f" {mode_hint}",
        )
        right_text = next(
            (cand for cand in right_candidates if len(left_prefix) + len(left_title) + 2 + len(cand) <= effective_width),
            right_candidates[-1],
        )
    left_len = len(left_prefix) + len(left_title)
    right_len = len(right_text)
    rule_len = max(2, effective_width - left_len - right_len)
    top_bar = Text(left_prefix)
    top_bar.append(left_title, style="bold cyan")
    top_bar.append("─" * rule_len, style="dim")
    top_bar.append(right_text, style="dim")
    if len(top_bar.plain) > effective_width:
        top_bar.truncate(effective_width)

    # Counts & confidence
    attempts = [r for r in rows if r.status not in {"base", "start", "record"}]
    kept_count = sum(1 for r in attempts if r.status == "keep")
    discard_count = sum(1 for r in attempts if r.status == "discard")
    crash_count = sum(1 for r in attempts if r.status in {"crash", "checks", "timeout"})
    stopped_count = sum(1 for r in attempts if r.status == "stopped")
    unscored_count = sum(1 for r in attempts if r.status == "unscored")
    score_series = [
        r.score for r in rows
        if r.score is not None and r.status in {"base", "keep", "discard"}
    ]
    conf = compute_marginal_confidence(score_series, minimize=minimize)
    is_deliverable_only = bool(obs.objectives) and all(
        is_non_scoring_objective(obj, obs=obs) for obj in obs.objectives
    )

    if is_deliverable_only and not rows:
        runs_line = Text()
        if obs.workers:
            active_w = sum(1 for w in obs.workers if w.state.is_active)
            done_w = sum(1 for w in obs.workers if w.state.is_terminal)
            runs_line.append("Workers: ", style="dim")
            runs_line.append(f"{active_w} active · {done_w} done", style="bright_cyan")
            runs_line.append("   ", style="dim")
        else:
            runs_line.append("Deliverable   ", style="dim")
    else:
        runs_line = Text("Experiments: ", style="dim")
        runs_line.append(str(len(attempts)), style="bold bright_white")
        runs_line.append(f"   {kept_count} kept", style="bold green")
        runs_line.append(f"   {discard_count} discarded", style="yellow")
        if crash_count > 0:
            runs_line.append(f"   {crash_count} failed", style="bold red")
        if stopped_count:
            runs_line.append(f"   {stopped_count} stopped", style="yellow")
        if unscored_count:
            runs_line.append(f"   {unscored_count} unscored", style="dim")
        if conf is not None:
            conf_style = "bold green" if conf >= 2.0 else ("bold yellow" if conf >= 1.0 else "bold red")
            runs_line.append(f"   ({conf:.1f}× noise)", style=conf_style)
        runs_line.append("   ", style="dim")

    state_style = (
        "bold green"
        if summary.state in {RunLifecycleState.RUNNING, RunLifecycleState.COMPLETED}
        else ("bold red" if summary.state is RunLifecycleState.FAILED else "bold yellow")
    )
    pause_reason = extract_pause_reason(obs)
    state_label = summary.display_state.upper()
    state_pill = (
        f"[{state_label}: {pause_reason}]"
        if pause_reason
        else f"[{state_label}]"
    )
    runs_line.append(state_pill, style=state_style)
    runs_line.append(f"  {dur_str}", style="white")
    if proj.spend.amount_usd is not None or proj.spend.cap_usd is not None:
        runs_line.append(
            f"  {format_run_spend(obs)}/{format_optional_usd(proj.spend.cap_usd)}",
            style="bold yellow",
        )

    # Baseline & Progress lines
    base_row = next((r for r in rows if r.status == "base"), None)
    if base_row is not None:
        baseline_row = base_row if base_row.score is not None else None
        seed_val = baseline_row.score if baseline_row is not None else obs.seed_score
    else:
        baseline_row = next((r for r in rows if r.status == "start" and r.score is not None), None)
        seed_val = baseline_row.score if baseline_row is not None else obs.seed_score
    champ_row = next((r for r in rows if r.is_champion), None)
    best_val = champ_row.score if champ_row is not None else obs.dev_score

    lines: list[Text] = [
        top_bar,
        *render_run_header_lines(obs, width=width, now_epoch_s=live_now),
        runs_line,
    ]

    if seed_val is not None:
        base_line = Text("Baseline: ", style="dim")
        base_line.append(f"★ {metric_name}: ", style="dim")
        base_line.append(f"{seed_val:.4f}", style="white")
        if baseline_row is not None:
            base_line.append(f" #{baseline_row.index}", style="dim")
        lines.append(base_line)
    elif base_row is not None:
        base_line = Text("Baseline: ", style="dim")
        base_line.append("— (unmeasured)", style="dim")
        lines.append(base_line)

    if best_val is not None:
        prog_line = Text("Progress: ", style="dim")
        prog_line.append(f"★ {metric_name}: ", style="bold yellow")
        prog_line.append(f"{best_val:.4f}", style="bold bright_green")
        if champ_row is not None:
            prog_line.append(f" #{champ_row.index}", style="dim")
        if seed_val is not None and abs(seed_val) > 1e-12:
            pct = ((best_val - seed_val) / abs(seed_val)) * 100.0
            improved = (best_val < seed_val) if minimize else (best_val > seed_val)
            pct_style = "bold green" if improved else ("bold red" if best_val != seed_val else "dim")
            prog_line.append(f" ({pct:+.1f}%)", style=pct_style)
        lines.append(prog_line)

    # Compact inline telemetry strip (Temper + Model cache% / median TPS + last event age)
    telemetry_parts: list[tuple[str, str]] = []
    if obs.temper is not None:
        t = obs.temper
        wf = f" · {t.warm_forks} warm-forks" if t.warm_forks else ""
        telemetry_parts.append(
            (f"Temper {t.phase} {t.active_lanes}a {t.settled}/{t.dispatched}{wf}", "cyan")
        )
    if budget.uncached_tokens_by_model:
        u = budget.uncached_tokens_by_model[0]
        hit = compute_cache_hit_pct(u)
        m_bits = [u.model]
        if hit is not None:
            m_bits.append(f"{hit:.1f}% cached")
        if u.median_tps is not None:
            m_bits.append(f"{u.median_tps:.1f} tok/s")
        telemetry_parts.append((" · ".join(m_bits), "dim"))
    last_event_at = getattr(obs, "last_event_at_epoch_s", None)
    if (
        summary.state in {RunLifecycleState.RUNNING, RunLifecycleState.PENDING}
        and isinstance(last_event_at, (int, float))
        and not isinstance(last_event_at, bool)
        and math.isfinite(float(last_event_at))
    ):
        age_s = max(0, int(live_now - float(last_event_at)))
        telemetry_parts.append((f"last event {age_s}s ago", "dim"))
    if telemetry_parts:
        t_line = Text("          ")
        for idx, (seg, style) in enumerate(telemetry_parts):
            if idx > 0:
                t_line.append("   ", style="dim")
            t_line.append(seg, style=style)
        lines.append(t_line)

    if show_boxes and obs.temper_boxes:
        total_boxes = len(obs.temper_boxes)
        box_line = Text(f"Boxes ({total_boxes}): ", style="dim")
        shown_count = 0
        for idx, box in enumerate(obs.temper_boxes[:_MAX_INLINE_BOXES]):
            low_phase = box.phase.strip().lower()
            is_active = low_phase not in {"paused", "completed", "exhausted", "disabled", "failed"}
            dot = "●" if is_active else "○"
            dot_style = (
                "bold green"
                if low_phase in {"armed", "triggered", "firing"}
                else ("yellow" if low_phase in {"cooldown", "cooling"} else "dim")
            )
            phase_label = format_pi_box_phase(box.phase)
            if box.owner_kind == "pi_agent" and box.owner_id == "pi":
                owner_label = "pi"
            elif box.owner_kind == "user" and box.owner_id == "user":
                owner_label = "user"
            elif box.owner_kind == box.owner_id:
                owner_label = box.owner_kind
            else:
                owner_label = f"{box.owner_kind}:{box.owner_id}"
            seg_prefix = " · " if idx > 0 else ""
            seg_body = f"{dot} {box.name} [{owner_label} · {phase_label}]"
            remaining_after = total_boxes - (idx + 1)
            reserve_more = f" · +{remaining_after} more" if remaining_after > 0 else ""
            if len(box_line.plain) + len(seg_prefix) + len(seg_body) + len(reserve_more) > effective_width:
                remaining = total_boxes - shown_count
                more = f" · +{remaining} more" if shown_count > 0 else f"+{remaining} more"
                if len(box_line.plain) + len(more) <= effective_width:
                    box_line.append(more, style="dim")
                elif shown_count == 0:
                    room = max(4, effective_width - len(box_line.plain) - len(f" · +{total_boxes - 1} more" if total_boxes > 1 else ""))
                    trimmed = _truncate_text(seg_body, max(4, room))
                    box_line.append(trimmed, style="white")
                    shown_count = 1
                    if total_boxes > 1:
                        tail = f" · +{total_boxes - 1} more"
                        if len(box_line.plain) + len(tail) <= effective_width:
                            box_line.append(tail, style="dim")
                break
            if seg_prefix:
                box_line.append(seg_prefix, style="dim")
            box_line.append(dot, style=dot_style)
            box_line.append(f" {box.name} ", style="bright_white")
            box_line.append(
                f"[{owner_label} · {phase_label}]",
                style="cyan" if is_active else "dim",
            )
            shown_count += 1
        if shown_count < total_boxes and f"+{total_boxes - shown_count} more" not in box_line.plain:
            remaining = total_boxes - shown_count
            more = f" · +{remaining} more" if shown_count > 0 else f"+{remaining} more"
            if len(box_line.plain) + len(more) <= effective_width:
                box_line.append(more, style="dim")
            else:
                keep_prefix = max(0, effective_width - len(more))
                box_line.truncate(keep_prefix)
                box_line.append(more, style="dim")
        lines.append(box_line)

    lines.append(Text(""))

    spinner = _SPINNER_FRAMES[int(live_now) % len(_SPINNER_FRAMES)]
    live_rows = _render_live_slot_rows(obs, spinner=spinner, width=effective_width, now_epoch_s=live_now)

    # Experiment ledger table
    if rows:
        hdr = Text(f"{'#':>3}  {'commit':<8}  {'lane':<10}  ", style="dim")
        hdr.append(f"★ {metric_name:<9}", style="bold yellow")
        hdr.append(f"  {'delta':>8}  {'status':<8}  {'wall':>7}  {'cost':>6}  description", style="dim")
        lines.append(hdr)
        lines.append(Text("─" * min(effective_width, 124), style="dim"))

        limit = max(1, max_rows)
        if expanded or (len(rows) - limit) <= 1:
            visible_rows = rows
        else:
            visible_rows = rows[-limit:]
        hidden_count = len(rows) - len(visible_rows)
        if hidden_count > 0:
            lines.append(Text(f"… {hidden_count} earlier runs", style="dim italic"))

        for r in visible_rows:
            row_txt = Text(f"{r.index:>3}  ", style="dim")
            row_txt.append(f"{r.commit:<8}  ", style="cyan")
            row_txt.append(f"{r.lane:<10}  ", style="bright_white" if r.is_champion else "white")
            if r.score is not None:
                star = "★ " if r.is_champion else "  "
                sc_style = "bold bright_green" if r.is_champion else "white"
                row_txt.append(f"{star}{r.score:<9.4f}", style=sc_style)
            else:
                row_txt.append(f"  {'—':<9}", style="dim")
            if r.delta is not None:
                d_style = (
                    "bold green"
                    if ((r.delta < 0) if minimize else (r.delta > 0))
                    else ("bold red" if r.delta != 0 else "dim")
                )
                row_txt.append(f"  {r.delta:>+8.4f}", style=d_style)
            else:
                row_txt.append(f"  {'—':>8}", style="dim")
            row_txt.append(f"  {r.status:<8}", style=_status_style(r.status))
            wall_str = format_optional_duration(r.wall_seconds)
            cost_str = format_optional_usd(r.cost_usd)
            row_txt.append(f"  {wall_str:>7}", style="white" if r.wall_seconds is not None else "dim")
            row_txt.append(f"  {cost_str:>6}", style="yellow" if r.cost_usd is not None else "dim")
            row_txt.append(f"  {r.description[:60]}", style="bright_white" if r.is_champion else "dim")
            lines.append(row_txt)

        lines.extend(live_rows)
    else:
        # Cloud Swarms or runs without scalar experiments yet: show workers + live slots + recent events cleanly
        if obs.workers:
            wc = proj.workers
            w_line = Text("Workers: ", style="dim")
            w_line.append(
                f"{wc.lanes_active} active · {wc.lanes_done} done ({wc.lanes_configured} total)",
                style="bright_cyan",
            )
            lines.append(w_line)
        lines.extend(live_rows)
        substantive_events = [
            ev for ev in obs.events if ev.kind.strip().lower() != "resource.observation"
        ]
        recent_events = substantive_events[-6:] if substantive_events else list(obs.events[-6:])
        for ev in recent_events:
            ev_row = Text(f"  #{ev.seq:<4} ", style="dim")
            ev_row.append(f"{ev.kind:<24} ", style="cyan")
            ev_row.append(ev.summary[:64], style="white")
            lines.append(ev_row)

    return lines


def export_live_html_dashboard(
    obs: RunObservation,
    *,
    output_path: Optional[Path] = None,
) -> Path:
    """Export a self-contained dark-mode HTML experiment ledger for `/export`."""
    proj = project_run(obs)
    metric_name = proj.primary_objective.name
    minimize = proj.primary_objective.minimize
    rows = extract_pi_ledger_rows(obs, minimize=minimize)
    dest = (
        output_path
        if output_path is not None
        else Path.home() / ".hillclimb" / "exports" / f"{obs.summary.run_id}.html"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)

    table_rows_html: list[str] = []
    for r in rows:
        sc = f"{r.score:.4f}" if r.score is not None else "—"
        dl = f"{r.delta:+.4f}" if r.delta is not None else "—"
        wall = format_optional_duration(r.wall_seconds)
        cost = format_optional_usd(r.cost_usd)
        cls = "champ" if r.is_champion else r.status
        table_rows_html.append(
            f"<tr class='{cls}'><td>{r.index}</td><td><code>{_html.escape(r.commit)}</code></td>"
            f"<td>{_html.escape(r.lane)}</td><td>{sc}</td><td>{dl}</td>"
            f"<td>{r.status}</td><td>{_html.escape(wall)}</td><td>{_html.escape(cost)}</td>"
            f"<td>{_html.escape(r.description)}</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Hillclimb Ledger — {_html.escape(obs.summary.run_id)}</title>
<style>
body{{background:#0d1117;color:#e6edf3;font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;padding:24px;max-width:1100px;margin:0 auto}}
h1{{font-size:16px;color:#58a6ff;margin:0 0 8px}}
.meta{{color:#8b949e;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse}}
th,td{{text-align:left;padding:6px 10px;border-bottom:1px solid #21262d}}
th{{color:#8b949e;font-weight:600}}
tr.champ td{{color:#3fb950;font-weight:700}}
tr.discard td:nth-child(6){{color:#d29922}}
tr.crash td:nth-child(6),tr.checks td:nth-child(6){{color:#f85149}}
</style></head><body>
<h1>Hillclimb · {_html.escape(obs.summary.run_id)} ({_html.escape(obs.summary.state.value.upper())})</h1>
<div class="meta">Algorithm: {_html.escape(obs.summary.algorithm_id)} · Metric: {_html.escape(metric_name)} · Spent: {_html.escape(format_optional_usd(proj.spend.amount_usd))} / {_html.escape(format_optional_usd(proj.spend.cap_usd))}</div>
<table><thead><tr><th>#</th><th>commit</th><th>lane</th><th>★ {_html.escape(metric_name)}</th><th>delta</th><th>status</th><th>wall</th><th>cost</th><th>description</th></tr></thead>
<tbody>{''.join(table_rows_html) or '<tr><td colspan="9">No experiments recorded yet.</td></tr>'}</tbody></table>
</body></html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest
