"""Render the run research log for operator panels."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from rich.text import Text

from ..tui_model import (
    FieldAvailability,
    ResearchLogNode,
    RunObservation,
    format_optional_number,
)

__all__ = ["render_research_log_tree"]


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
        lines.append(
            Text(f"status: {obs.research_log_availability.value}", style="dim")
        )
        return lines
    if not obs.research_log:
        lines.append(Text("empty", style="dim"))
        return lines

    from .pi_mode import extract_pi_ledger_rows

    minimize = bool(obs.objectives and obs.objectives[0].direction == "minimize")
    champion_id = next(
        (
            obs.research_log[row.index - 1].entry_id
            for row in extract_pi_ledger_rows(obs, minimize=minimize)
            if row.is_champion
        ),
        None,
    )

    by_id: dict[str, ResearchLogNode] = {
        node.entry_id: node for node in obs.research_log
    }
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
