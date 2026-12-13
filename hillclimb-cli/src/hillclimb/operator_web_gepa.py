"""Dashboard readback of a native GEPA ledger and its matching Glyph evidence (SYN-6532)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

from .operator_web_runs import RunViewError, RunViewErrorCode
from .run_results import COST_FIELDS, result_receipt

__all__ = ["GEPA_RUN_SCHEMA", "project_gepa_run"]

GEPA_RUN_SCHEMA = "hillclimb.dashboard.gepa-run.v1"
_TRIAL_LIMIT = 1000
_TERMINAL_PHASES = frozenset({"completed", "cancelled", "failed"})


def project_gepa_run(
    run_id: UUID,
    directory: Path,
    fold: Mapping[str, Any],
    *,
    daemon: str,
    immutable_backup: bool,
) -> dict[str, Any]:
    """Read the same exact ledger as `hillclimb results` and attach scoped Glyph trials."""
    identity = str(run_id)
    receipt, exit_code = result_receipt(
        directory, run_id, daemon=daemon, immutable_backup=immutable_backup
    )
    if exit_code:
        error = receipt["error"]
        raise RunViewError(
            RunViewErrorCode.NATIVE_RESULTS_UNAVAILABLE,
            f"Native results for {identity}: {error['code']}. {error['next_action']}",
        )
    summary = receipt["summary"]
    if summary.get("algorithm_id") != "gepa":
        raise RunViewError(
            RunViewErrorCode.UNSUPPORTED_NATIVE_ALGORITHM,
            f"Run {identity} has no GEPA projection for algorithm {summary.get('algorithm_id')!r}.",
        )
    numeric_fields = ("rollouts_completed", "cap_micros", *COST_FIELDS)
    if any(type(summary.get(key)) is not int or summary[key] < 0 for key in numeric_fields):
        raise RunViewError(
            RunViewErrorCode.NATIVE_RESULTS_UNAVAILABLE,
            f"Native results for {identity} lack typed rollout or accounting fields.",
        )
    try:
        glyph = _trial_projection(identity, fold)
    except (AttributeError, KeyError, TypeError, OverflowError) as error:
        raise RunViewError(
            RunViewErrorCode.GLYPH_EVIDENCE_INVALID,
            f"Invalid Glyph evidence for native run {identity}: {error}",
        ) from error
    return {
        "schema": GEPA_RUN_SCHEMA,
        "run_id": identity,
        "directory": str(directory),
        "algorithm": "gepa",
        "status": summary["status"],
        "finished": summary["status"] in _TERMINAL_PHASES,
        "rollouts_completed": summary["rollouts_completed"],
        "cap_micros": summary["cap_micros"],
        "cost": receipt["cost"],
        "champion": receipt["champion"],
        "held_out_score": summary["heldout"],
        "glyph": glyph,
    }


def _trial_projection(run_id: str, fold: Mapping[str, Any]) -> dict[str, Any]:
    source_run = fold.get("run_id")
    if source_run is not None and source_run != run_id:
        return {"status": "different_run", "watermark": None, "trials": [], "trial_count": None}

    records = fold.get("records", {})
    prefix = f"{run_id}/"
    attempts = {}
    for attempt_id, record in records.items():
        if record["kind"] != "attempt":
            continue
        effect = record["body"].get("effect_id")
        if isinstance(effect, str) and effect.startswith(prefix):
            attempts[attempt_id] = effect

    judgments = {}
    for judgment_id, record in records.items():
        if record["kind"] == "judgment" and record["body"]["attempt"] in attempts:
            attempt_id = record["body"]["attempt"]
            if attempt_id in judgments:
                raise RunViewError(
                    RunViewErrorCode.GLYPH_EVIDENCE_INVALID,
                    f"Multiple Glyph judgments for attempt {attempt_id} in run {run_id}.",
                )
            judgments[attempt_id] = (judgment_id, record["body"]["value"])
    if len(set(attempts.values())) != len(attempts):
        raise RunViewError(
            RunViewErrorCode.GLYPH_EVIDENCE_INVALID,
            f"More than one Glyph attempt names the same native effect in run {run_id}.",
        )

    selected = sorted(attempts.items(), key=lambda attempt: attempt[1])[:_TRIAL_LIMIT]
    trials = []
    for attempt_id, effect_id in selected:
        record = records[attempt_id]
        request = records[record["body"]["request"]]["body"]
        judgment_id, value = judgments.get(attempt_id, (None, {}))
        score = value.get("value")
        measured = (
            value.get("kind") == "measured" and type(score) in (int, float) and math.isfinite(score)
        )
        trials.append(
            {
                "attempt_id": attempt_id,
                "effect_id": effect_id,
                "task": request.get("task"),
                "split": request.get("split"),
                "termination": record["termination"],
                "judgment_id": judgment_id,
                "score": score if measured else None,
                "unit": value.get("unit") if measured else None,
            }
        )
    return {
        "status": "observed" if attempts or source_run == run_id else "unavailable",
        "watermark": fold.get("watermark") if source_run == run_id else None,
        "trials": trials,
        "trial_count": len(attempts) if attempts or source_run == run_id else None,
    }
