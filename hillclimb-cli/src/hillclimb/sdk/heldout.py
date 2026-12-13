"""Post-search held-out split evaluation keeping failures explicit instead of dropping receipts."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Optional

__all__ = [
    "HELDOUT_EVALUATION_FAILED_REASON",
    "HeldoutEvaluation",
    "HeldoutSplitError",
    "HeldoutStatus",
    "copy_heldout_error",
    "evaluate_heldout_splits",
    "format_heldout_unavailable_log",
]

HELDOUT_EVALUATION_FAILED_REASON = "heldout_evaluation_failed"
_MAX_EXAMPLE_REF_CHARS = 256


class HeldoutStatus(StrEnum):
    """Outcome state for post-search held-out verification."""

    MEASURED = "measured"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class HeldoutSplitError:
    """Structured failure provenance for one post-search held-out split."""

    split: str
    error_class: str
    message: str
    example_index: int
    completed_examples: int
    total_examples: int
    example: int | str | None = None

    def __post_init__(self) -> None:
        if self.split not in {"seed", "champion"}:
            raise ValueError(
                f"HeldoutSplitError.split must be 'seed' or 'champion', got {self.split!r}"
            )
        if self.total_examples < 1:
            raise ValueError(
                f"HeldoutSplitError.total_examples must be >= 1, got {self.total_examples}"
            )
        if not (0 <= self.example_index < self.total_examples):
            raise ValueError(
                f"HeldoutSplitError.example_index out of range: "
                f"{self.example_index} (total={self.total_examples})"
            )
        if self.completed_examples != self.example_index:
            raise ValueError(
                f"HeldoutSplitError.completed_examples ({self.completed_examples}) "
                f"must equal example_index ({self.example_index})"
            )

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "split": self.split,
            "error_class": self.error_class,
            "message": self.message,
            "example_index": self.example_index,
            "completed_examples": self.completed_examples,
            "total_examples": self.total_examples,
        }
        if self.example is not None:
            payload["example"] = self.example
        return payload


@dataclass(frozen=True, slots=True)
class HeldoutEvaluation:
    """Paired seed/champion held-out scores; unmeasured splits remain ``None``, never ``0.0``."""

    heldout_score: Optional[float]
    seed_heldout_score: Optional[float]
    status: Optional[HeldoutStatus]
    error: Optional[dict[str, object]] = None


def _copy_plain_value(item: object) -> object:
    if isinstance(item, Mapping):
        return {str(key): _copy_plain_value(val) for key, val in item.items()}
    if isinstance(item, (list, tuple)):
        return [_copy_plain_value(val) for val in item]
    return item


def copy_heldout_error(value: Optional[Mapping[str, object]]) -> Optional[dict[str, object]]:
    """Deep-copy a structured held-out error mapping into plain JSON-serializable dicts."""
    if value is None:
        return None
    return {str(key): _copy_plain_value(item) for key, item in value.items()}


def _example_ref(row: object) -> int | str | None:
    """Return a bounded JSON-safe identifier without serializing arbitrary example payloads."""
    if type(row) is int:
        return row
    if isinstance(row, str):
        return (
            row
            if len(row) <= _MAX_EXAMPLE_REF_CHARS
            else f"{row[: _MAX_EXAMPLE_REF_CHARS - 3]}..."
        )
    if isinstance(row, Mapping):
        raw_id = row.get("id")
        if type(raw_id) is int or isinstance(raw_id, str):
            return _example_ref(raw_id)
    return None


def _evaluate_one_split(
    split_name: str,
    prompts: Mapping[str, str],
    rows: tuple[Any, ...],
    score_row: Callable[[Mapping[str, str], Any], float],
) -> tuple[Optional[float], Optional[HeldoutSplitError]]:
    scores: list[float] = []
    total = len(rows)
    for idx, row in enumerate(rows):
        try:
            raw_score = score_row(prompts, row)
            if isinstance(raw_score, bool):
                raise ValueError(f"held-out score must be numeric, got bool {raw_score!r}")
            score = float(raw_score)
            if not math.isfinite(score):
                raise ValueError(f"held-out score must be finite, got {raw_score!r}")
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except Exception as exc:
            return None, HeldoutSplitError(
                split=split_name,
                error_class=type(exc).__name__,
                message=str(exc),
                example_index=idx,
                completed_examples=idx,
                total_examples=total,
                example=_example_ref(row),
            )
        scores.append(score)
    mean = sum(scores) / len(scores)
    if not math.isfinite(mean):
        last_idx = total - 1
        return None, HeldoutSplitError(
            split=split_name,
            error_class="ValueError",
            message=f"held-out mean score must be finite, got {mean!r}",
            example_index=last_idx,
            completed_examples=last_idx,
            total_examples=total,
            example=_example_ref(rows[last_idx]),
        )
    return mean, None


def evaluate_heldout_splits(
    *,
    seed_map: Mapping[str, str],
    champion_map: Mapping[str, str],
    heldout: Optional[Sequence[Any]],
    score_row: Callable[[Mapping[str, str], Any], float],
) -> HeldoutEvaluation:
    """Score seed then champion independently on ``heldout`` without hiding evaluator failures."""
    if not heldout:
        return HeldoutEvaluation(
            heldout_score=None,
            seed_heldout_score=None,
            status=None,
            error=None,
        )
    rows = tuple(heldout)
    seed_score, seed_error = _evaluate_one_split("seed", seed_map, rows, score_row)
    champ_score, champ_error = _evaluate_one_split("champion", champion_map, rows, score_row)
    errors = [err for err in (seed_error, champ_error) if err is not None]
    if not errors:
        return HeldoutEvaluation(
            heldout_score=champ_score,
            seed_heldout_score=seed_score,
            status=HeldoutStatus.MEASURED,
            error=None,
        )
    primary = champ_error if champ_error is not None else seed_error
    assert primary is not None
    error_payload: dict[str, object] = {
        "reason_code": HELDOUT_EVALUATION_FAILED_REASON,
        **primary.to_dict(),
        "splits": {err.split: err.to_dict() for err in errors},
    }
    return HeldoutEvaluation(
        heldout_score=champ_score,
        seed_heldout_score=seed_score,
        status=HeldoutStatus.UNAVAILABLE,
        error=error_payload,
    )


def format_heldout_unavailable_log(error: Mapping[str, object]) -> str:
    """Render a concise single-line summary of a structured ``heldout_error`` mapping."""
    split = error.get("split", "unknown")
    error_class = error.get("error_class", "Exception")
    message = error.get("message", "")
    idx = error.get("example_index")
    total = error.get("total_examples")
    example = error.get("example")
    if isinstance(idx, int) and isinstance(total, int):
        loc = f"example {idx + 1}/{total}"
    else:
        loc = "example unknown"
    if example is not None:
        loc = f"{loc} ({example!r})"
    return f"held-out evaluation unavailable ({split} split, {loc}): {error_class}: {message}"
