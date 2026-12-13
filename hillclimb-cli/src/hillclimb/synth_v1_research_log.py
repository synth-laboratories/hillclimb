"""Extract research log projections from Synth v1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from .tui_model import (
    MAX_RESEARCH_LOG_NODES,
    FieldAvailability,
    ResearchLogNode,
    optional_finite_float,
)

__all__ = []


def _extract_research_node_extras(
    entry: Mapping[str, Any],
    *,
    field_prefix: str,
) -> tuple[Optional[float], Optional[float], Optional[str]]:
    meta = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
    raw_wall = entry.get("wall_seconds")
    if raw_wall is None:
        raw_wall = entry.get("wall_s")
    if raw_wall is None:
        raw_wall = meta.get("wall_seconds")
    if raw_wall is None:
        raw_wall = meta.get("wall_s")
    wall_seconds = optional_finite_float(
        raw_wall, field_name=f"{field_prefix}.wall_seconds"
    )

    raw_cost = entry.get("cost_usd")
    if raw_cost is None:
        raw_cost = meta.get("cost_usd")
    cost_usd = optional_finite_float(raw_cost, field_name=f"{field_prefix}.cost_usd")

    raw_summary = entry.get("summary")
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        raw_summary = meta.get("summary")
    summary = (
        raw_summary.strip()[:240]
        if isinstance(raw_summary, str) and raw_summary.strip()
        else None
    )
    return wall_seconds, cost_usd, summary


def _extract_research_log_from_synth_v1(
    payload: Optional[Mapping[str, Any]],
) -> tuple[tuple[ResearchLogNode, ...], FieldAvailability]:
    if payload is None:
        return (), FieldAvailability.UNAVAILABLE
    raw_entries = payload.get("entries")
    if isinstance(raw_entries, list):
        nodes: list[ResearchLogNode] = []
        for idx, entry in enumerate(raw_entries[:MAX_RESEARCH_LOG_NODES]):
            if not isinstance(entry, Mapping):
                continue
            score = optional_finite_float(
                entry.get("score")
                if entry.get("score") is not None
                else entry.get("reward"),
                field_name="research_log.score",
            )
            delta = optional_finite_float(
                entry.get("delta"), field_name="research_log.delta"
            )
            wall_seconds, cost_usd, summary = _extract_research_node_extras(
                entry, field_prefix="research_log"
            )
            meta = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
            nodes.append(
                ResearchLogNode(
                    entry_id=str(
                        entry.get("entry_id") or entry.get("id") or f"e-{idx + 1}"
                    ),
                    parent_id=str(entry["parent_id"])
                    if entry.get("parent_id")
                    else None,
                    kind=str(
                        entry.get("category")
                        or entry.get("kind")
                        or entry.get("entry_type")
                        or "note"
                    ),
                    title=str(
                        entry.get("title")
                        or entry.get("hypothesis")
                        or entry.get("summary")
                        or ""
                    )[:160],
                    score=score,
                    delta=delta,
                    status=str(
                        entry.get("outcome")
                        or entry.get("status")
                        or meta.get("status")
                        or entry.get("verdict")
                        or ""
                    ),
                    worker_id=str(entry.get("worker_id") or entry.get("author") or "")
                    or None,
                    wall_seconds=wall_seconds,
                    cost_usd=cost_usd,
                    summary=summary,
                )
            )
        return tuple(nodes), FieldAvailability.AVAILABLE
    markdown = payload.get("markdown")
    if isinstance(markdown, str) and markdown.strip():
        first_lines = [line.strip() for line in markdown.splitlines() if line.strip()][
            :20
        ]
        nodes = tuple(
            ResearchLogNode(
                entry_id=f"md-{idx + 1}", parent_id=None, kind="log", title=line[:160]
            )
            for idx, line in enumerate(first_lines)
        )
        return nodes, FieldAvailability.AVAILABLE
    return (), FieldAvailability.AVAILABLE


def _extract_research_log_from_visuals(
    visuals_doc: Optional[Mapping[str, Any]],
) -> tuple[tuple[ResearchLogNode, ...], FieldAvailability]:
    """Project visuals.candidates.rows into a ResearchLogNode tree when /research-log is empty."""
    if not isinstance(visuals_doc, Mapping):
        return (), FieldAvailability.UNAVAILABLE
    candidates = visuals_doc.get("candidates")
    rows = candidates.get("rows") if isinstance(candidates, Mapping) else None
    if not isinstance(rows, list) or not rows:
        return (), FieldAvailability.UNAVAILABLE
    nodes: list[ResearchLogNode] = []
    champion_id: Optional[str] = None
    champion_score: Optional[float] = None
    step_champion_id: Optional[str] = None
    step_champion_score: Optional[float] = None
    last_step: Optional[int] = None
    for idx, row in enumerate(rows[:MAX_RESEARCH_LOG_NODES]):
        if not isinstance(row, Mapping):
            continue
        step = row.get("step") if isinstance(row.get("step"), int) else idx
        if last_step is not None and step != last_step and step_champion_id is not None:
            champion_id = step_champion_id
            champion_score = step_champion_score
        last_step = step
        slot_tag = str(row.get("slot_tag") or row.get("candidate_id") or f"c-{idx + 1}")
        role = str(row.get("role") or "worker")
        score = optional_finite_float(
            row.get("score"), field_name="visuals.candidates.score"
        )
        delta = (
            score - champion_score
            if score is not None
            and champion_score is not None
            and champion_id is not None
            else None
        )
        promoted = bool(row.get("promoted"))
        status = "promoted" if promoted else str(row.get("status") or "")
        cid_short = str(row.get("candidate_id") or "")[-8:]
        title = f"{role}  step {step}" + (f"  ({cid_short})" if cid_short else "")
        wall_seconds, cost_usd, summary = _extract_research_node_extras(
            row, field_prefix="visuals.candidates"
        )
        nodes.append(
            ResearchLogNode(
                entry_id=slot_tag,
                parent_id=champion_id if step > 0 else None,
                kind="seed" if step == 0 else "experiment",
                title=title[:160],
                score=score,
                delta=delta,
                status=status,
                worker_id=slot_tag,
                wall_seconds=wall_seconds,
                cost_usd=cost_usd,
                summary=summary,
            )
        )
        if promoted or step == 0:
            step_champion_id = slot_tag
            step_champion_score = score
            if step == 0:
                champion_id = slot_tag
                champion_score = score
    return tuple(nodes), FieldAvailability.AVAILABLE
