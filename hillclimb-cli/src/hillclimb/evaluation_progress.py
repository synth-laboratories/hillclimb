"""Aggregate evaluation episode progress without leaking sealed seed identities or outcomes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any, Mapping, Optional

__all__ = [
    "EVALUATION_PHASES",
    "EVALUATION_PROGRESS_EVENT",
    "EVALUATION_SPLITS",
    "EvaluationProgress",
    "format_evaluation_progress",
    "merge_evaluation_progress",
    "parse_verifier_progress_json",
]

EVALUATION_PROGRESS_EVENT = "run.evaluation_progress"

EVALUATION_PHASES = frozenset(
    {
        "preparing_policy",
        "public_eval",
        "sealed_verification",
        "settled",
        "failed",
        "timed_out",
    }
)
_TERMINAL_EVAL_PHASES = frozenset({"settled", "failed", "timed_out"})
_PHASE_LABELS: Mapping[str, str] = {
    "preparing_policy": "preparing policy",
    "public_eval": "public eval",
    "sealed_verification": "sealed verification",
    "settled": "settled",
    "failed": "failed",
    "timed_out": "timed out",
}

EVALUATION_SPLITS = frozenset({"public", "sealed", "verification", "dev", "val", "heldout"})

_EVAL_ID_RE = re.compile(r"^[a-zA-Z0-9_.:-]{1,96}$")
_SLOT_TAG_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _parse_nonneg_int(raw: object) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    return None


def _parse_pos_int(raw: object) -> Optional[int]:
    val = _parse_nonneg_int(raw)
    return val if (val is not None and val > 0) else None


def _parse_nonneg_float(raw: object) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return round(val, 2)
    return None


def _format_elapsed(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total_s = int(seconds)
    mins, secs = divmod(total_s, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h {rem_mins:02d}m"


@dataclass(frozen=True, slots=True)
class EvaluationProgress:
    """Aggregate progress for one policy evaluation (never carries seed IDs or per-seed scores)."""

    evaluation_id: str
    phase: str
    split: str
    label: str = "Evaluation"
    slot_tag: Optional[str] = None
    completed_episodes: Optional[int] = None
    total_episodes: Optional[int] = None
    elapsed_seconds: Optional[float] = None
    updated_at_ms: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.evaluation_id, str) or not _EVAL_ID_RE.fullmatch(self.evaluation_id):
            raise ValueError(f"Invalid evaluation_id: {self.evaluation_id!r}")
        if self.phase not in EVALUATION_PHASES:
            raise ValueError(f"Invalid evaluation phase: {self.phase!r}")
        if self.split not in EVALUATION_SPLITS:
            raise ValueError(f"Invalid evaluation split: {self.split!r}")
        if (
            self.completed_episodes is not None
            and self.total_episodes is not None
            and self.completed_episodes > self.total_episodes
        ):
            raise ValueError(
                f"completed_episodes ({self.completed_episodes}) exceeds total_episodes ({self.total_episodes})"
            )

    def to_payload(self) -> dict[str, Any]:
        """Serialize strictly allowlisted aggregate fields (no sealed seeds or outcomes)."""
        return {
            "evaluation_id": self.evaluation_id,
            "phase": self.phase,
            "split": self.split,
            "label": self.label,
            "slot_tag": self.slot_tag,
            "completed_episodes": self.completed_episodes,
            "total_episodes": self.total_episodes,
            "elapsed_seconds": self.elapsed_seconds,
            "updated_at_ms": self.updated_at_ms,
        }

    @classmethod
    def parse(cls, raw: object) -> Optional[EvaluationProgress]:
        """Validate and sanitize an untrusted mapping into an aggregate `EvaluationProgress`."""
        if not isinstance(raw, Mapping):
            return None
        eval_id = raw.get("evaluation_id")
        phase = raw.get("phase")
        split = raw.get("split")
        if (
            not isinstance(eval_id, str)
            or not _EVAL_ID_RE.fullmatch(eval_id.strip())
            or not isinstance(phase, str)
            or phase not in EVALUATION_PHASES
            or not isinstance(split, str)
            or split not in EVALUATION_SPLITS
        ):
            return None

        raw_label = raw.get("label")
        label = (
            " ".join(raw_label.split()).strip()[:64]
            if isinstance(raw_label, str) and raw_label.strip()
            else "Evaluation"
        )
        raw_slot = raw.get("slot_tag")
        slot_tag: Optional[str] = None
        if isinstance(raw_slot, str) and _SLOT_TAG_RE.fullmatch(raw_slot.strip()):
            slot_tag = raw_slot.strip()

        completed = _parse_nonneg_int(raw.get("completed_episodes"))
        total = _parse_pos_int(raw.get("total_episodes"))
        if completed is not None and total is not None and completed > total:
            completed = total
        elapsed = _parse_nonneg_float(raw.get("elapsed_seconds"))
        updated = _parse_pos_int(raw.get("updated_at_ms"))
        return cls(
            evaluation_id=eval_id.strip(),
            phase=phase,
            split=split,
            label=label,
            slot_tag=slot_tag,
            completed_episodes=completed,
            total_episodes=total,
            elapsed_seconds=elapsed,
            updated_at_ms=updated,
        )


def merge_evaluation_progress(
    current: Optional[EvaluationProgress],
    update: EvaluationProgress,
) -> EvaluationProgress:
    """Apply a monotone progress update for the same `evaluation_id`, or switch to a new evaluation."""
    if current is None or current.evaluation_id != update.evaluation_id:
        return update
    if current.phase in _TERMINAL_EVAL_PHASES and update.phase not in _TERMINAL_EVAL_PHASES:
        return current

    total = update.total_episodes if update.total_episodes is not None else current.total_episodes
    if current.phase == update.phase or update.phase in _TERMINAL_EVAL_PHASES:
        if current.completed_episodes is not None and update.completed_episodes is not None:
            completed: Optional[int] = max(current.completed_episodes, update.completed_episodes)
        else:
            completed = (
                update.completed_episodes
                if update.completed_episodes is not None
                else current.completed_episodes
            )
    else:
        completed = update.completed_episodes
    if completed is not None and total is not None and completed > total:
        completed = total

    elapsed = update.elapsed_seconds if update.elapsed_seconds is not None else current.elapsed_seconds
    updated_at_ms = update.updated_at_ms if update.updated_at_ms is not None else current.updated_at_ms
    if (
        current.updated_at_ms is not None
        and updated_at_ms is not None
        and updated_at_ms < current.updated_at_ms
    ):
        updated_at_ms = current.updated_at_ms
    return EvaluationProgress(
        evaluation_id=update.evaluation_id,
        phase=update.phase,
        split=update.split,
        label=update.label or current.label,
        slot_tag=update.slot_tag or current.slot_tag,
        completed_episodes=completed,
        total_episodes=total,
        elapsed_seconds=elapsed,
        updated_at_ms=updated_at_ms,
    )


def format_evaluation_progress(progress: EvaluationProgress) -> str:
    """Render concise operator text, e.g. `Baseline · sealed verification · 10/100 episodes`."""
    phase_text = _PHASE_LABELS.get(progress.phase, progress.phase.replace("_", " "))
    parts = [progress.label, phase_text]
    if progress.completed_episodes is not None and progress.total_episodes is not None:
        parts.append(f"{progress.completed_episodes}/{progress.total_episodes} episodes")
    elif progress.completed_episodes is not None:
        parts.append(f"{progress.completed_episodes} episodes")
    elif progress.elapsed_seconds is not None:
        parts.append(_format_elapsed(progress.elapsed_seconds))
    return " · ".join(parts)


def parse_verifier_progress_json(
    raw_text: str,
    *,
    evaluation_id: str,
    label: str,
    split: str = "sealed",
    default_phase: str = "sealed_verification",
    slot_tag: Optional[str] = None,
    elapsed_seconds: Optional[float] = None,
) -> Optional[EvaluationProgress]:
    """Parse aggregate episode counts from a verifier progress JSON blob, dropping all private fields."""
    if not raw_text or not raw_text.strip():
        return None
    try:
        doc = json.loads(raw_text)
    except ValueError:
        return None
    if not isinstance(doc, Mapping):
        return None
    raw_phase = doc.get("phase")
    phase = raw_phase if isinstance(raw_phase, str) and raw_phase in EVALUATION_PHASES else default_phase
    completed = _parse_nonneg_int(
        doc.get("completed_episodes")
        if "completed_episodes" in doc
        else doc.get("completed")
    )
    total = _parse_pos_int(
        doc.get("total_episodes")
        if "total_episodes" in doc
        else doc.get("total")
    )
    updated_ms = _parse_pos_int(doc.get("updated_at_ms")) or int(time.time() * 1000)
    return EvaluationProgress.parse(
        {
            "evaluation_id": evaluation_id,
            "phase": phase,
            "split": split,
            "label": label,
            "slot_tag": slot_tag,
            "completed_episodes": completed,
            "total_episodes": total,
            "elapsed_seconds": elapsed_seconds,
            "updated_at_ms": updated_ms,
        }
    )
