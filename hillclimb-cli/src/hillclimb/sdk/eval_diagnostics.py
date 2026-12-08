"""Per-case evaluator diagnostics for the GEPA reflector (Refs SYN-6473).

An SDK ``evaluate(policy, row)`` callback may return a mapping with a ``diagnostics`` object::

    {"score": 0.0, "feedback": "wrong",
     "diagnostics": {"error": "...", "failing_assertions": ["..."],
                     "trace_excerpt": "...", "feedback": "..."}}

:func:`normalize_eval_diagnostics` validates the shape, redacts secrets, then bounds each field
(redact before truncate, so a cap never leaves a secret prefix). The loopback target emits the
result in the ``task.scored`` trace payload, where the engine's proposer sheet
(``hillclimb_contracts::eval_diagnostics``) re-sanitizes it with the same caps and attributes it
to the case. Caps mirror the Rust constants.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from ..client import HillclimbError
from ..diagnostics_log import redact_secrets_counted

__all__ = [
    "EVAL_DIAGNOSTICS_SCHEMA",
    "MAX_ASSERTION_CHARS",
    "MAX_CASE_DIAGNOSTIC_CHARS",
    "MAX_DIAGNOSTIC_FIELD_CHARS",
    "MAX_FAILING_ASSERTIONS",
    "TRUNCATED_SUFFIX",
    "CaseDiagnostics",
    "EvalDiagnosticsError",
    "EvalDiagnosticsErrorCode",
    "normalize_eval_diagnostics",
]

EVAL_DIAGNOSTICS_SCHEMA = "hillclimb.eval_diagnostics.v1"
MAX_DIAGNOSTIC_FIELD_CHARS = 1200
MAX_ASSERTION_CHARS = 400
MAX_FAILING_ASSERTIONS = 8
MAX_CASE_DIAGNOSTIC_CHARS = 4000
TRUNCATED_SUFFIX = "…[truncated]"

_TEXT_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("error", ("error", "message")),
    ("feedback", ("feedback",)),
    ("trace_excerpt", ("trace_excerpt", "trace")),
)


class EvalDiagnosticsErrorCode(str, Enum):
    NOT_AN_OBJECT = "diagnostics_not_object"
    FIELD_NOT_STRING = "diagnostics_field_not_string"
    ASSERTIONS_NOT_STRINGS = "diagnostics_assertions_not_strings"


class EvalDiagnosticsError(HillclimbError):
    """An evaluator returned ``diagnostics`` in a shape the reflector cannot use."""

    def __init__(self, code: EvalDiagnosticsErrorCode, detail: str) -> None:
        super().__init__(f"{code.value}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class CaseDiagnostics:
    """Bounded, redacted diagnostics of one evaluated case."""

    error: Optional[str] = None
    feedback: Optional[str] = None
    failing_assertions: tuple[str, ...] = ()
    trace_excerpt: Optional[str] = None
    truncated: bool = False
    redactions: int = 0

    def to_wire(self) -> dict[str, object]:
        wire: dict[str, object] = {"schema": EVAL_DIAGNOSTICS_SCHEMA}
        for name in ("error", "feedback", "trace_excerpt"):
            value = getattr(self, name)
            if value is not None:
                wire[name] = value
        if self.failing_assertions:
            wire["failing_assertions"] = list(self.failing_assertions)
        wire["truncated"] = self.truncated
        wire["redactions"] = self.redactions
        return wire


@dataclass
class _Budget:
    remaining: int = MAX_CASE_DIAGNOSTIC_CHARS
    truncated: bool = False
    redactions: int = 0

    def take(self, raw: str, cap: int) -> Optional[str]:
        cleaned, redacted = redact_secrets_counted(raw.strip())
        self.redactions += redacted
        if not cleaned:
            return None
        if self.remaining <= 0:
            self.truncated = True
            return None
        limit = min(cap, self.remaining)
        if len(cleaned) > limit:
            cleaned = cleaned[: max(0, limit - len(TRUNCATED_SUFFIX))] + TRUNCATED_SUFFIX
            self.truncated = True
        self.remaining -= len(cleaned)
        return cleaned


def _text(raw: Mapping[str, Any], name: str, keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        if key in raw and raw[key] is not None:
            value = raw[key]
            if not isinstance(value, str):
                raise EvalDiagnosticsError(
                    EvalDiagnosticsErrorCode.FIELD_NOT_STRING,
                    f"`{name}` must be a string, got {type(value).__name__}",
                )
            return value
    return None


def _assertions(raw: Mapping[str, Any]) -> list[str]:
    for key in ("failing_assertions", "assertions"):
        value = raw.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
            return list(value)
        raise EvalDiagnosticsError(
            EvalDiagnosticsErrorCode.ASSERTIONS_NOT_STRINGS,
            "`failing_assertions` must be a string or a list of strings",
        )
    return []


def normalize_eval_diagnostics(raw: object) -> Optional[CaseDiagnostics]:
    """Validate, redact, and bound an evaluator's ``diagnostics`` value.

    Returns ``None`` when ``raw`` is ``None`` or carries no text. Unknown keys are dropped.
    Raises :class:`EvalDiagnosticsError` with a typed code on a malformed shape.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise EvalDiagnosticsError(
            EvalDiagnosticsErrorCode.NOT_AN_OBJECT,
            f"`diagnostics` must be a mapping, got {type(raw).__name__}",
        )
    texts = {name: _text(raw, name, keys) for name, keys in _TEXT_FIELDS}
    assertions = _assertions(raw)
    budget = _Budget()
    error = budget.take(texts["error"], MAX_DIAGNOSTIC_FIELD_CHARS) if texts["error"] else None
    feedback = (
        budget.take(texts["feedback"], MAX_DIAGNOSTIC_FIELD_CHARS) if texts["feedback"] else None
    )
    kept: list[str] = []
    for index, assertion in enumerate(assertions):
        if index >= MAX_FAILING_ASSERTIONS:
            budget.truncated = True
            break
        text = budget.take(assertion, MAX_ASSERTION_CHARS)
        if text is not None:
            kept.append(text)
    excerpt = (
        budget.take(texts["trace_excerpt"], MAX_DIAGNOSTIC_FIELD_CHARS)
        if texts["trace_excerpt"]
        else None
    )
    result = CaseDiagnostics(
        error=error,
        feedback=feedback,
        failing_assertions=tuple(kept),
        trace_excerpt=excerpt,
        truncated=budget.truncated,
        redactions=max(0, budget.redactions),
    )
    if not (error or feedback or kept or excerpt):
        return None
    return result
