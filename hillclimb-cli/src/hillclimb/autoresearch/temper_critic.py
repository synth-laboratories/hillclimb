"""Critic review for AR runs on the Temper path (SYN-6478, SYN-6479).

`TemperCritic.review` is the promotion gate a `TemperOperator` delegates to. It runs:

1. A deterministic pre-gate (no model): a candidate whose public score beats the
   incumbent while its sealed held-out score does not is rejected as
   `train_only_gain`.
2. One critic turn through the roster's critic routes, whose prompt carries only
   this candidate's own evidence: its scores, its metrics, and a bounded diff of its
   text against the incumbent's. The reply must be strict JSON; anything else is
   rejected as `critic_output_invalid`, and a typed provider failure is rejected as
   `critic_unavailable` with the provider code in the detail.

With critic reviews disabled in the roster only the pre-gate runs.
`review` is synchronous: the runner calls it from worker threads.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import threading
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from ..provider_policy import ProviderNotApproved
from ..subscription import SubscriptionError
from .role_roster import OperatorRole, RoleModelRoster
from .temper_operator import ConsultCall, PromotionReview, ReviewDecision, ReviewVerdict

if TYPE_CHECKING:
    from ..operator_spend import SpendReceiptSink

__all__ = [
    "CriticResponder",
    "CriticTurn",
    "TemperCritic",
    "critic_prompt",
    "parse_critic_reply",
]

DIFF_CHARS_MAX = 24_000
METRICS_MAX = 64
DETAIL_CHARS_MAX = 2_000
PRE_GATE_REVIEWER = "temper_critic:pre_gate"
_REASON = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_REPLY_KEYS = frozenset({"verdict", "reason", "detail"})
_VERDICTS = frozenset(verdict.value for verdict in ReviewVerdict)
# Codes this module or the runner emits for non-model outcomes; a model may not claim them.
RESERVED_REASONS = frozenset(
    {
        "train_only_gain",
        "critic_disabled",
        "critic_unavailable",
        "critic_output_invalid",
        "no_critic",
        "rerun_unavailable",
        "rerun_failed",
        "rerun_exhausted",
        "rerun_below_incumbent",
    }
)

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class CriticTurn:
    """One completed critic turn: the reply text and the route that produced it."""

    text: str
    provider: str
    model: str
    # Usage as the provider receipt reports it; None when unknown.
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    charge_micros: int | None = None
    routes_attempted: tuple[str, ...] = ()

    @property
    def reviewer(self) -> str:
        return f"{self.provider}:{self.model}"


CriticResponder = Callable[[str], Awaitable[CriticTurn]]


class TemperCritic:
    """Promotion critic for one Temper-path AR run."""

    def __init__(
        self,
        roster: RoleModelRoster | None,
        *,
        work_dir: Path,
        seed: Mapping[str, str] | None = None,
        incumbent: Callable[[], Mapping[str, str]] | None = None,
        minimize: bool = False,
        timeout_seconds: float = 600.0,
        spend: SpendReceiptSink | None = None,
        responder: CriticResponder | None = None,
    ) -> None:
        self._roster = roster
        self._work_dir = work_dir
        self._minimize = minimize
        self._timeout_seconds = timeout_seconds
        self._spend = spend
        self._responder = responder or self._fleet_turn
        # The incumbent's text comes from the caller, or is tracked here: an ACCEPT
        # is always promoted by the runner, so the accepted candidate becomes it.
        self._incumbent_source = incumbent
        self._incumbent: dict[str, str] = dict(seed or {})
        self._lock = threading.Lock()

    def review(self, review: PromotionReview) -> ReviewDecision:
        decision = self._decide(review)
        if review.preregistration is not None:
            # Every decision cites the pre-registration it was made against.
            digest = review.preregistration.get("digest")
            decision = replace(decision, preregistration_digest=str(digest) if digest else None)
        return decision

    def _decide(self, review: PromotionReview) -> ReviewDecision:
        if (gate := self._pre_gate(review)) is not None:
            return gate
        if self._roster is None or not self._roster.critic_enabled:
            # No roster (no critic route configured) runs the deterministic score check only.
            decision = ReviewDecision(ReviewVerdict.ACCEPT, "critic_disabled")
        else:
            decision = self._model_review(review)
        if decision.verdict is ReviewVerdict.ACCEPT and self._incumbent_source is None:
            with self._lock:
                self._incumbent = dict(review.candidate)
        return decision

    def _pre_gate(self, review: PromotionReview) -> ReviewDecision | None:
        split = review.split_scores
        incumbent = review.incumbent_score
        if incumbent is None or "public" not in split or "sealed" not in split:
            return None
        public, sealed = split["public"], split["sealed"]
        if self._beats(public, incumbent) and not self._beats(sealed, incumbent):
            return ReviewDecision(
                ReviewVerdict.REJECT,
                "train_only_gain",
                f"public {public:.6g} beats incumbent {incumbent:.6g} "
                f"but sealed {sealed:.6g} does not",
                reviewer=PRE_GATE_REVIEWER,
            )
        return None

    def _beats(self, score: float, incumbent: float) -> bool:
        return score < incumbent if self._minimize else score > incumbent

    def _model_review(self, review: PromotionReview) -> ReviewDecision:
        prompt = critic_prompt(review, self._incumbent_text(), minimize=self._minimize)
        call_id = str(uuid.uuid4())
        try:
            turn = _run_sync(self._responder(prompt))
        except SubscriptionError as error:
            return ReviewDecision(
                ReviewVerdict.REJECT,
                "critic_unavailable",
                f"provider error: {error.code}",
                consult=_failed_consult(call_id, error.code, None),
            )
        except ProviderNotApproved as error:
            return ReviewDecision(
                ReviewVerdict.REJECT,
                "critic_unavailable",
                f"provider error: {error.code} ({error.provider})",
                consult=_failed_consult(call_id, error.code, error.provider),
            )
        decision = parse_critic_reply(turn.text, reviewer=turn.reviewer)
        return replace(decision, consult=ConsultCall(
            call_id=call_id, role=OperatorRole.CRITIC.value, provider=turn.provider,
            model=turn.model, outcome="completed", input_tokens=turn.input_tokens,
            cached_input_tokens=turn.cached_input_tokens, output_tokens=turn.output_tokens,
            charge_micros=turn.charge_micros, routes_attempted=turn.routes_attempted,
        ))

    def _incumbent_text(self) -> Mapping[str, str]:
        if self._incumbent_source is not None:
            return dict(self._incumbent_source())
        with self._lock:
            return dict(self._incumbent)

    async def _fleet_turn(self, prompt: str) -> CriticTurn:
        from ..provider_fleet import ProviderRoute, RouteDecision, respond

        routes = tuple(
            ProviderRoute(route.provider, route.model)
            for route in self._roster.routes_for(OperatorRole.CRITIC)
        )
        completed: list[ProviderRoute] = []
        attempted: list[str] = []

        def on_route(decision: RouteDecision) -> None:
            if decision.state == "attempted":
                attempted.append(f"{decision.route.provider}/{decision.route.model}")
            if decision.state == "completed":
                completed.append(decision.route)

        spend = self._spend
        # Subscription CLIs run in a scratch directory under the run's critic folder.
        self._work_dir.mkdir(parents=True, exist_ok=True)
        outcome = await respond(
            routes,
            prompt,
            timeout_seconds=self._timeout_seconds,
            work_dir=self._work_dir,
            quota_used_percent_limit=self._roster.quota_used_percent_limit,
            on_route=on_route,
            reserve_spend=spend.reserve_provider if spend is not None else None,
            settle_spend=spend.finish_provider if spend is not None else None,
            metered_fallback=self._roster.metered_fallback,
        )
        if not completed:
            raise SubscriptionError("critic_route_unrecorded")
        route = completed[-1]
        usage = outcome.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        return CriticTurn(
            text=str(outcome["text"]),
            provider=route.provider,
            model=str(outcome.get("model") or route.model),
            input_tokens=_count(usage.get("input_tokens")),
            cached_input_tokens=_count(usage.get("cached_input_tokens")),
            output_tokens=_count(usage.get("output_tokens")),
            charge_micros=_count(outcome.get("charge_micros")),
            routes_attempted=tuple(attempted),
        )


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _failed_consult(call_id: str, code: str, provider: str | None) -> ConsultCall:
    return ConsultCall(
        call_id=call_id, role=OperatorRole.CRITIC.value, provider=provider, model=None, outcome=code,
    )


def critic_prompt(
    review: PromotionReview, incumbent: Mapping[str, str], *, minimize: bool = False
) -> str:
    """The critic's whole view: this candidate's evidence and its diff to the incumbent."""
    metrics = dict(sorted(review.metrics.items())[:METRICS_MAX])
    evidence = {
        "candidate_id": review.candidate_id,
        "step": review.step,
        "direction": "minimize" if minimize else "maximize",
        "score": review.score,
        "incumbent_score": review.incumbent_score,
        "split_scores": dict(sorted(review.split_scores.items())),
        "metrics": metrics,
        "metrics_omitted": max(0, len(review.metrics) - len(metrics)),
        "review_round": review.review_round,
        "rerun_scores": list(review.rerun_scores),
        "preregistration": dict(review.preregistration) if review.preregistration is not None else None,
    }
    return "\n".join(
        [
            "You are the promotion critic for an autoresearch run. A candidate scored",
            "better than the incumbent; decide whether it should become the incumbent.",
            "Reject gains that look like overfitting, evaluation exploits, or changes",
            "that cannot explain the score. Ask for a rerun when the evidence is too",
            "noisy to decide (at most one rerun per candidate; a rerun's review shows",
            "every score in rerun_scores). Judge against the run's pre-registration,",
            "frozen before the first slot: its criterion and evaluator digest are fixed,",
            "and your detail should cite its digest.",
            "",
            "Candidate evidence (JSON):",
            json.dumps(evidence, indent=2, sort_keys=True),
            "",
            "Diff of candidate against incumbent:",
            _bounded_diff(incumbent, review.candidate),
            "",
            "Reply with exactly one JSON object and nothing else, no code fence:",
            (
                '{"verdict": "accept" | "reject" | "rerun", "reason": "<snake_case>", '
                '"detail": "<one or two sentences>"}'
            ),
        ]
    )


def parse_critic_reply(text: str, *, reviewer: str | None) -> ReviewDecision:
    """Strictly parse a critic reply; any deviation rejects as `critic_output_invalid`."""
    try:
        reply = json.loads(text.strip())
    except ValueError:
        return _invalid("reply is not JSON", reviewer)
    if not isinstance(reply, dict) or reply.keys() != _REPLY_KEYS:
        return _invalid(
            "reply must be an object with verdict, reason and detail", reviewer
        )
    verdict, reason, detail = reply["verdict"], reply["reason"], reply["detail"]
    if not isinstance(verdict, str) or verdict not in _VERDICTS:
        return _invalid(f"unknown verdict {str(verdict)[:40]!r}", reviewer)
    if not isinstance(reason, str) or not _REASON.match(reason):
        return _invalid("reason must be snake_case", reviewer)
    if reason in RESERVED_REASONS:
        return _invalid(f"reason {reason!r} is reserved", reviewer)
    if not isinstance(detail, str):
        return _invalid("detail must be a string", reviewer)
    return ReviewDecision(
        ReviewVerdict(verdict), reason, detail[:DETAIL_CHARS_MAX], reviewer=reviewer
    )


def _invalid(why: str, reviewer: str | None) -> ReviewDecision:
    return ReviewDecision(
        ReviewVerdict.REJECT, "critic_output_invalid", why, reviewer=reviewer
    )


def _bounded_diff(incumbent: Mapping[str, str], candidate: Mapping[str, str]) -> str:
    chunks: list[str] = []
    for name in sorted({*incumbent, *candidate}):
        before = incumbent.get(name, "")
        after = candidate.get(name, "")
        if before == after:
            continue
        chunks.extend(
            difflib.unified_diff(
                before.splitlines(),
                after.splitlines(),
                fromfile=f"incumbent/{name}",
                tofile=f"candidate/{name}",
                lineterm="",
            )
        )
    diff = "\n".join(chunks)
    if not diff:
        return "(no text change)"
    if len(diff) > DIFF_CHARS_MAX:
        return f"{diff[:DIFF_CHARS_MAX]}\n... diff truncated ({len(diff)} chars total)"
    return diff


def _run_sync(turn: Coroutine[object, object, _T] | Awaitable[_T]) -> _T:
    """Run one critic turn to completion from synchronous code."""

    async def _await() -> _T:
        return await turn

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await())
    # Called from a thread with a running loop: run the turn on its own thread and loop.
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="temper-critic-turn"
    ) as pool:
        return pool.submit(asyncio.run, _await()).result()
