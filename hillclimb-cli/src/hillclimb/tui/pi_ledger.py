"""Project attempts and incumbents into Pi ledger rows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from ..tui_model import (
    ResearchLogNode,
    RunObservation,
)

__all__ = ["PiLedgerRow", "extract_pi_ledger_rows"]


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


_REJECTED_OR_FAILED_STATUSES = frozenset(
    {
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
    }
)


_ACCEPTED_STATUSES = frozenset({"accepted", "keep", "kept", "promoted"})


_ATTEMPT_KINDS = frozenset({"experiment", "actor", "fork", "failure"})


def _is_baseline_node(node: ResearchLogNode) -> bool:
    return node.kind.lower() == "seed" or (
        node.kind.lower() == "observation"
        and node.title.strip().lower().startswith("seed (")
    )


def _is_incumbent_measurement(node: ResearchLogNode) -> bool:
    if (
        node.score is None
        or not math.isfinite(node.score)
        or _is_rejected_or_failed_node(node)
    ):
        return False
    return _is_baseline_node(node) or node.kind.lower() in _ATTEMPT_KINDS | {
        "promotion"
    }


def _is_rejected_or_failed_node(node: ResearchLogNode) -> bool:
    """Return True when a research-log node was discarded, rejected, disqualified, or failed."""
    low_kind = node.kind.lower()
    low_status = str(getattr(node, "status", "") or "").strip().lower()
    low_title = node.title.lower()
    if low_status in _REJECTED_OR_FAILED_STATUSES:
        return True
    if low_kind == "seed":
        return False
    if any(
        tok in low_title or tok in low_status
        for tok in ("disqualified", "checks_failed", "rejected")
    ):
        return True
    if any(
        tok in low_title or tok in low_status
        for tok in ("crash", "error", "fail", "timeout")
    ):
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
    if any(
        tok in low_title or tok in low_status
        for tok in ("disqualified", "checks_failed", "rejected")
    ):
        return "checks"
    if any(
        tok in low_title or tok in low_status
        for tok in ("crash", "error", "fail", "timeout")
    ):
        return "crash"
    if low_status in {"discard", "discarded"}:
        return "discard"
    if node.score is None or not math.isfinite(node.score):
        return "unscored"
    if (
        is_new_best
        or low_status in _ACCEPTED_STATUSES
        or "promoted" in low_title
        or "keep" in low_title
    ):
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

    eligible_scores = [n.score for n in nodes if _is_incumbent_measurement(n)]
    best_score = (
        (min(eligible_scores) if minimize else max(eligible_scores))
        if eligible_scores
        else None
    )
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
            elif (
                (node.score < running_best) if minimize else (node.score > running_best)
            ):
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
                lane=(
                    (node.worker_id or node.entry_id)
                    if node.kind.lower() in _ATTEMPT_KINDS
                    else node.entry_id
                )[:12],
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
