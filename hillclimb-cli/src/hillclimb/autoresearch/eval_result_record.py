"""Lossless JSON record of a `TargetEvalResult`'s usage and accounting fields (SYN-6787).

Every place that persists an evaluation and rebuilds it later (RPC workers,
replay fixtures, journals) must keep the proposal/evaluation usage split that
`apply_proposal_usage` stores in metadata, so the rebuilt result is priced by
`resolve_slot_llm_cost` exactly like the original. Unknown counts and charges
stay ``None``; they are never coerced to zero.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from .target_types import TargetEvalResult, TargetEvalStatus

__all__ = [
    "EVAL_RESULT_RECORD_SCHEMA",
    "EvalResultRecordError",
    "eval_result_from_record",
    "eval_result_record",
    "optional_count",
]

EVAL_RESULT_RECORD_SCHEMA = "hillclimb.eval-result-record.v1"


class EvalResultRecordError(ValueError):
    """A stored evaluation record cannot be rebuilt without losing accounting."""

    def __init__(self, code: str, field_name: str, detail: str) -> None:
        self.code = code
        self.field_name = field_name
        super().__init__(f"{code}: {field_name}: {detail}")


def optional_count(value: object, *, field_name: str = "count") -> int | None:
    """A nonnegative integer count or charge, or ``None`` when unknown."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalResultRecordError("eval_record_invalid", field_name, f"expected an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise EvalResultRecordError("eval_record_invalid", field_name, f"expected an integer, got {value!r}")
    if value < 0:
        raise EvalResultRecordError("eval_record_invalid", field_name, f"must be nonnegative, got {value!r}")
    return int(value)


def _optional_float(value: object, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalResultRecordError("eval_record_invalid", field_name, f"expected a number, got {value!r}")
    return float(value)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def eval_result_record(result: TargetEvalResult) -> dict[str, Any]:
    """JSON-safe record of a result, including metadata and every usage field."""
    record = {
        "schema": EVAL_RESULT_RECORD_SCHEMA,
        "status": result.status.value,
        "score": result.score,
        "raw_score": result.raw_score,
        "passed": result.passed,
        "wall_seconds": result.wall_seconds,
        "candidate_map": dict(result.candidate_map),
        "input_tokens": result.input_tokens,
        "cached_tokens": result.cached_tokens,
        "output_tokens": result.output_tokens,
        "llm_cost_micros": result.llm_cost_micros,
        "llm_cost_usd": result.llm_cost_usd,
        "compute_cost_micros": result.compute_cost_micros,
        "compute_cost_usd": result.compute_cost_usd,
        "artifact_code": result.artifact_code,
        "artifact_sha256": result.artifact_sha256,
        "diagnostics": list(result.diagnostics),
        "metadata": _plain(result.metadata),
        "rejection_reason": result.rejection_reason,
    }
    json.dumps(record)  # Fail here, not at the sink, when metadata is not JSON-safe.
    return record


def eval_result_from_record(record: Mapping[str, Any]) -> TargetEvalResult:
    """Rebuild a result from `eval_result_record` output (or a JSON copy of it)."""
    if record.get("schema") != EVAL_RESULT_RECORD_SCHEMA:
        raise EvalResultRecordError("eval_record_invalid", "schema", f"unknown schema {record.get('schema')!r}")
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise EvalResultRecordError("eval_record_invalid", "metadata", "must be an object")
    try:
        status = TargetEvalStatus(record["status"])
    except (KeyError, ValueError) as exc:
        raise EvalResultRecordError("eval_record_invalid", "status", str(exc)) from exc
    raw_rejection = record.get("rejection_reason")
    if raw_rejection is not None and not isinstance(raw_rejection, str):
        raise EvalResultRecordError(
            "eval_record_invalid", "rejection_reason", f"expected a string, got {raw_rejection!r}"
        )
    return TargetEvalResult(
        status=status,
        score=_optional_float(record.get("score"), field_name="score"),
        raw_score=_optional_float(record.get("raw_score"), field_name="raw_score"),
        passed=bool(record.get("passed")),
        wall_seconds=float(record.get("wall_seconds") or 0.0),
        candidate_map=MappingProxyType({str(k): str(v) for k, v in dict(record.get("candidate_map") or {}).items()}),
        input_tokens=optional_count(record.get("input_tokens"), field_name="input_tokens"),
        cached_tokens=optional_count(record.get("cached_tokens"), field_name="cached_tokens"),
        output_tokens=optional_count(record.get("output_tokens"), field_name="output_tokens"),
        llm_cost_micros=optional_count(record.get("llm_cost_micros"), field_name="llm_cost_micros"),
        llm_cost_usd=_optional_float(record.get("llm_cost_usd"), field_name="llm_cost_usd"),
        compute_cost_micros=optional_count(record.get("compute_cost_micros"), field_name="compute_cost_micros"),
        compute_cost_usd=_optional_float(record.get("compute_cost_usd"), field_name="compute_cost_usd"),
        artifact_code=record.get("artifact_code"),
        artifact_sha256=str(record.get("artifact_sha256") or ""),
        diagnostics=tuple(str(d) for d in record.get("diagnostics") or ()),
        metadata=MappingProxyType(dict(metadata)),
        rejection_reason=raw_rejection,
    )
