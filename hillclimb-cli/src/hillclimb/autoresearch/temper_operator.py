"""Operator hooks for AR runs on the Temper machine (SYN-6478, SYN-6479).

The native daemon's AR controller carries the operator layer itself: critic review,
report and reply, Glyph records, budget pauses and project binding. A Temper-path run
(`plan_runner.run_plan_autoresearch`) reaches the same layer through one
`TemperOperator` passed by the caller. The runner calls it at four seams:

- `review` before a candidate becomes the incumbent (critic gate, fail closed);
- `observe` for every run event (Glyph, reporter, spend);
- `control` at each slot boundary (budget pause or stop, with a typed reason);
- `take_replies` at each slot boundary (user replies, each applied once).

`NullOperator` keeps runs without an operator unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Optional, Protocol, runtime_checkable

__all__ = [
    "TEMPER_GLYPH_FILE",
    "ControlAction",
    "ConsultCall",
    "ControlDecision",
    "NullOperator",
    "OperatorReply",
    "PromotionReview",
    "ReviewDecision",
    "ReviewVerdict",
    "TemperOperator",
]


# Run-local Glyph recording of a Temper-path run (native runs keep theirs in ledger.sqlite).
TEMPER_GLYPH_FILE = "glyph_temper.ndjson"


class ReviewVerdict(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    RERUN = "rerun"


@dataclass(frozen=True, slots=True)
class PromotionReview:
    """What the critic sees: one candidate's own evidence, never another candidate's panel."""

    candidate_id: str
    slot_tag: str
    step: int
    score: float
    incumbent_score: Optional[float]
    metrics: Mapping[str, float]
    # Per-split scores the runner knows for this candidate (e.g. {"train": 0.7, "validation": 0.4}).
    split_scores: Mapping[str, float] = field(default_factory=dict)
    candidate: Mapping[str, str] = field(default_factory=dict)
    # The run's frozen pre-registration (`PreRegistration.citation()`); the critic cites its digest.
    preregistration: Optional[Mapping[str, object]] = None
    # 0 for the first review; 1 after the runner re-evaluated the candidate on a RERUN verdict.
    review_round: int = 0
    # Scores of re-evaluations of this same candidate; `score` is the one promotion uses.
    rerun_scores: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ConsultCall:
    """One model-critic call, as the Glyph consult record carries it.

    Field names follow the native operator records (`hillclimb-glyph/src/operator.rs`:
    `Route {call_id, role, provider, model}`, `ReporterDraft {charge_micros}`). Unknown
    provider, model, tokens or charge stay None, never zero.
    """

    call_id: str
    role: str
    provider: Optional[str]
    model: Optional[str]
    # "completed", or the typed provider failure code that ended the call.
    outcome: str
    input_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    charge_micros: Optional[int] = None
    routes_attempted: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, object]:
        return {
            "call_id": self.call_id, "role": self.role, "provider": self.provider,
            "model": self.model, "outcome": self.outcome, "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens, "output_tokens": self.output_tokens,
            "charge_micros": self.charge_micros, "routes_attempted": list(self.routes_attempted),
        }


@dataclass(frozen=True, slots=True)
class ReviewDecision:
    verdict: ReviewVerdict
    # Typed reason code, e.g. "critic_accept", "train_only_gain", "critic_unavailable".
    reason: str
    detail: str = ""
    reviewer: Optional[str] = None
    # The pre-registration digest this decision was made against.
    preregistration_digest: Optional[str] = None
    # The model-critic call behind this decision, when one was made.
    consult: Optional[ConsultCall] = None


class ControlAction(StrEnum):
    PAUSE = "pause"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class ControlDecision:
    action: ControlAction
    # Typed reason code, e.g. "spend_budget_reached".
    reason: str
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OperatorReply:
    """A user reply to a report, applied to this run exactly once."""

    operation_id: str
    text: str
    report_id: Optional[str] = None


@runtime_checkable
class TemperOperator(Protocol):
    def review(self, review: PromotionReview) -> ReviewDecision: ...

    def observe(self, event: Mapping[str, object]) -> None: ...

    def control(self) -> Optional[ControlDecision]: ...

    def take_replies(self) -> Sequence[OperatorReply]: ...

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None: ...


class NullOperator:
    """No critic, no sinks, no budgets, no replies: the pre-operator behaviour."""

    def review(self, review: PromotionReview) -> ReviewDecision:
        return ReviewDecision(ReviewVerdict.ACCEPT, "no_critic")

    def observe(self, event: Mapping[str, object]) -> None:
        return None

    def control(self) -> Optional[ControlDecision]:
        return None

    def take_replies(self) -> Sequence[OperatorReply]:
        return ()

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None:
        return None
