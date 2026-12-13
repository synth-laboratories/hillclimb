"""Read-only projections of Temper-path AR runs for the browser dashboard.

A Temper-path run (`plan_runner.run_plan_autoresearch`) writes two journals beside each
other: `temper_transitions.jsonl` (one `TransitionReceipt.to_dict()` row plus the
`input` that drove it) and `events.jsonl` (the runner's typed events). This module folds
both into one JSON document per run: lanes, champion history, critic verdicts, applied
replies, budget pauses, and the machine's phase and counters. A torn final line (a run
killed mid-write) is skipped, never fatal. Nothing here writes to the run directory.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID

from .operator_report_runtime import TEMPER_TRANSITIONS

__all__ = [
    "RUN_VIEW_SCHEMA",
    "LaneState",
    "RunViewError",
    "RunViewErrorCode",
    "project_temper_run",
]

RUN_VIEW_SCHEMA = "hillclimb.dashboard.run.v1"
EVENTS_FILE = "events.jsonl"
RECEIPT_FILE = "receipt.json"
_MAX_JOURNAL_BYTES = 64 * 1024 * 1024
_TERMINAL_PHASES = frozenset({"completed", "cancelled", "failed"})


class RunViewErrorCode(StrEnum):
    RUN_NOT_FOUND = "run_not_found"
    NOT_TEMPER_RUN = "not_temper_run"
    UNSUPPORTED_NATIVE_ALGORITHM = "unsupported_native_algorithm"
    NATIVE_RESULTS_UNAVAILABLE = "native_results_unavailable"
    GLYPH_EVIDENCE_INVALID = "glyph_evidence_invalid"
    JOURNAL_TOO_LARGE = "journal_too_large"
    JOURNAL_UNREADABLE = "journal_unreadable"


class RunViewError(Exception):
    """A typed refusal for a run view; `code` is the stable wire code."""

    def __init__(self, code: RunViewErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class LaneState(StrEnum):
    ACTIVE = "active"
    SETTLED = "settled"
    FAILED = "failed"
    ABANDONED = "abandoned"


@dataclass(slots=True)
class _Lane:
    slot_index: int
    lane_id: int
    step: int | None
    dispatched_seq: int
    state: LaneState = LaneState.ACTIVE
    settled_seq: int | None = None
    tag: str | None = None
    score: float | None = None
    promoted: bool = False
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "lane_id": self.lane_id,
            "step": self.step,
            "state": self.state.value,
            "dispatched_seq": self.dispatched_seq,
            "settled_seq": self.settled_seq,
            "tag": self.tag,
            "score": self.score,
            "score_state": "measured" if self.score is not None else "unknown",
            "promoted": self.promoted,
            "error": self.error,
        }


@dataclass(slots=True)
class _Fold:
    lanes: list[_Lane] = field(default_factory=list)
    machine: dict[str, Any] | None = None
    transitions: int = 0
    torn_lines: int = 0


def _rows(path: Path) -> Iterator[dict[str, Any] | None]:
    """JSON objects from a JSONL journal; `None` marks a torn or non-object line."""
    try:
        if path.stat().st_size > _MAX_JOURNAL_BYTES:
            raise RunViewError(
                RunViewErrorCode.JOURNAL_TOO_LARGE,
                f"{path.name} exceeds {_MAX_JOURNAL_BYTES} bytes",
            )
        with path.open("rb") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except ValueError:
                    yield None
                    continue
                yield row if isinstance(row, dict) else None
    except FileNotFoundError:
        return
    except OSError as error:
        raise RunViewError(
            RunViewErrorCode.JOURNAL_UNREADABLE, f"Cannot read {path.name}: {error}"
        ) from error


def _int(value: object) -> int | None:
    return value if type(value) is int else None


def _number(value: object) -> float | None:
    return float(value) if type(value) in (int, float) else None


def _fold_transitions(path: Path) -> _Fold:
    fold = _Fold()
    for row in _rows(path):
        if row is None:
            fold.torn_lines += 1
            continue
        fold.transitions += 1
        seq = _int(row.get("seq")) or 0
        step_input = row.get("input") if isinstance(row.get("input"), Mapping) else {}
        if step_input.get("kind") == "slot_settled":
            lane_id = _int(step_input.get("lane_id"))
            open_lanes = [
                lane for lane in fold.lanes
                if lane.lane_id == lane_id and lane.state is LaneState.ACTIVE
            ]
            if open_lanes:
                lane = open_lanes[-1]
                lane.state = LaneState.SETTLED
                lane.settled_seq = seq
                lane.tag = step_input.get("tag") if isinstance(step_input.get("tag"), str) else None
                lane.score = _number(step_input.get("score"))
                lane.promoted = step_input.get("promoted") is True
        for intent in row.get("intents") or ():
            if not isinstance(intent, Mapping) or intent.get("kind") != "dispatch_lane":
                continue
            slot_index, lane_id = _int(intent.get("slot_index")), _int(intent.get("lane_id"))
            if slot_index is None or lane_id is None:
                continue
            lane = _Lane(slot_index, lane_id, _int(intent.get("step_num")), seq)
            fold.lanes.append(lane)
        definition = row.get("definition") if isinstance(row.get("definition"), Mapping) else {}
        fold.machine = {
            "phase": row.get("after_phase"),
            "previous_phase": row.get("before_phase"),
            "seq": seq,
            "version": _int(row.get("after_version")),
            "last_input": step_input.get("kind") or row.get("input_kind"),
            "active_lanes": _int(row.get("active_lane_count")),
            "dispatched": _int(row.get("dispatched")),
            "settled": _int(row.get("settled")),
            "stop_reason": row.get("stop_reason"),
            "definition_family": definition.get("family"),
            "definition_digest": definition.get("digest"),
        }
    return fold


def _event_ref(event: Mapping[str, Any]) -> dict[str, Any]:
    return {"seq": _int(event.get("seq")), "timestamp_utc": event.get("timestamp_utc")}


def _pick(event: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    return {key: event.get(key) for key in keys}


def project_temper_run(run_id: UUID, directory: Path) -> dict[str, Any]:
    """Fold one Temper-path run directory into the dashboard's run document."""
    if not directory.is_dir():
        raise RunViewError(
            RunViewErrorCode.RUN_NOT_FOUND, f"No run directory for {run_id} at {directory}"
        )
    transitions_path = directory / TEMPER_TRANSITIONS
    if not transitions_path.is_file():
        raise RunViewError(
            RunViewErrorCode.NOT_TEMPER_RUN,
            f"Run {run_id} has no {TEMPER_TRANSITIONS}; it is not a Temper-path run.",
        )
    fold = _fold_transitions(transitions_path)
    champions: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []
    pauses: list[dict[str, Any]] = []
    torn_events = 0
    for event in _rows(directory / EVENTS_FILE):
        if event is None:
            torn_events += 1
            continue
        kind = event.get("kind")
        ref = _event_ref(event)
        if kind == "champion_promoted":
            champions.append({**ref, **_pick(event, "step", "slot_tag", "policy_id", "val_score", "decision")})
        elif kind == "promotion_reviewed":
            verdicts.append({**ref, **_pick(
                event, "step", "slot_tag", "policy_id", "val_score", "verdict", "reason", "detail", "reviewer",
            )})
        elif kind == "reply_applied":
            replies.append({**ref, **_pick(event, "operation_id", "report_id", "step")})
        elif kind in ("operator_paused", "operator_resumed"):
            pauses.append({
                **ref,
                "action": "paused" if kind == "operator_paused" else "resumed",
                "reason": event.get("reason"),
                "detail": event.get("detail") if kind == "operator_paused" else None,
                "budget": event.get("reason") in ("spend_budget_reached", "spend_unknown"),
            })
        elif kind in ("lane_failed", "lane_abandoned_on_restart"):
            _mark_lane(fold.lanes, event, failed=kind == "lane_failed")
    paused_now = bool(pauses) and pauses[-1]["action"] == "paused"
    phase = fold.machine["phase"] if fold.machine else None
    counts = {state.value: 0 for state in LaneState}
    for lane in fold.lanes:
        counts[lane.state.value] += 1
    return {
        "schema": RUN_VIEW_SCHEMA,
        "run_id": str(run_id),
        "directory": str(directory),
        "finished": (directory / RECEIPT_FILE).is_file() or phase in _TERMINAL_PHASES,
        "machine": {**(fold.machine or {}), "transitions": fold.transitions},
        "lane_counts": counts,
        "lanes": [lane.to_dict() for lane in fold.lanes],
        "champions": champions,
        "critic_verdicts": verdicts,
        "replies_applied": replies,
        "operator_pauses": pauses,
        "paused": {"reason": pauses[-1]["reason"], "budget": pauses[-1]["budget"]} if paused_now else None,
        "torn_lines": {"transitions": fold.torn_lines, "events": torn_events},
    }


def _mark_lane(lanes: list[_Lane], event: Mapping[str, Any], *, failed: bool) -> None:
    """Attach a `lane_failed`/`lane_abandoned_on_restart` event to its dispatched lane."""
    lane_id, step = _int(event.get("lane_id")), _int(event.get("step"))
    matches = [lane for lane in lanes if lane.lane_id == lane_id and lane.step == step]
    if not matches:
        return
    lane = matches[-1]
    lane.state = LaneState.FAILED if failed else LaneState.ABANDONED
    if isinstance(event.get("tag"), str):
        lane.tag = event["tag"]
    lane.error = _pick(event, "error_type", "error") if failed else None
