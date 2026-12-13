"""Stop-aware waits for in-flight optimizer slots and bounded adapter teardown.

A hung slot (sandbox setup, agent exec, verifier) must never hold a run past its
wall limit or a cancel: the runner polls its stop condition while it waits, then
leaves the hung threads behind instead of joining them. Spend from abandoned slots is
still counted: a slot that returns within a short grace adds its final usage, one that
does not adds its last progress usage as a lower bound and marks run spend unmeasured.
"""

from __future__ import annotations

import statistics
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass, field
from typing import Any

from .pricing import estimate_agent_cost_usd
from .proposers import Proposal, evaluation_usage_micros
from .provenance import sandbox_provider_uses_sandbox
from .target_types import TargetEvalResult, TargetEvalStatus

__all__ = [
    "ADAPTER_CLOSE_TIMEOUT_SECONDS",
    "SLOT_POLL_SECONDS",
    "SLOT_SPEND_GRACE_SECONDS",
    "AbandonedSlot",
    "AbandonedSpend",
    "abandon_pool",
    "add_model_usage",
    "bounded_close",
    "classify_drain_outcome",
    "new_model_usage_row",
    "record_model_tps",
    "wait_for_slots",
]

SLOT_POLL_SECONDS = 0.5
ADAPTER_CLOSE_TIMEOUT_SECONDS = 60.0
SLOT_SPEND_GRACE_SECONDS = 2.0
ABANDONED_SPEND_REASON = "abandoned_slot_spend_unreported"


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class AbandonedSlot:
    future: Future[Any]
    model: str
    evaluation_progress: Mapping[str, Any] | None
    proposal: Proposal | None = None


def _progress_price(
    model: str, llm: float | None, in_t: float | None, cached: float | None, out_t: float | None,
) -> float | None:
    if llm not in (None, 0.0) or (in_t or 0) + (out_t or 0) <= 0:
        return llm
    est_usd, _, _, _ = estimate_agent_cost_usd(
        {
            "n_input_tokens": int(in_t or 0),
            "n_cache_tokens": int(cached or 0),
            "n_output_tokens": int(out_t or 0),
        },
        model,
    )
    return est_usd if est_usd is not None and (llm is None or est_usd > 0.0) else llm


def _sum_usage(left: float | None, right: float | None) -> float | None:
    return None if left is None and right is None else (left or 0) + (right or 0)


@dataclass
class AbandonedSpend:
    """Usage of slots a stopped run left behind, merged into the run totals at the end."""

    llm_micros: int = 0
    sb_micros: int = 0
    tokens: int = 0
    saw_spend: bool = False
    saw_tokens: bool = False
    unmeasured: bool = False
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    def collect(self, slots: Sequence[AbandonedSlot], *, strict: bool) -> None:
        """Wait one bounded grace for abandoned slots, then count their usage.

        A returned slot adds its final usage. One still running adds its last progress usage as a
        lower bound and marks spend unmeasured (always when `strict`, else only if it reported usage).
        Slots cancelled before they started incurred nothing.
        """
        started = [slot.future for slot in slots if not slot.future.cancelled()]
        if started:
            futures_wait(started, timeout=SLOT_SPEND_GRACE_SECONDS)
        for slot in slots:
            fut, model = slot.future, slot.model
            if fut.cancelled():
                continue
            out = fut.result() if fut.done() and fut.exception() is None else None
            res = out[2] if isinstance(out, tuple) and len(out) > 2 else out
            last = slot.evaluation_progress or {}
            if slot.proposal is not None:
                self._collect_proposed(model, slot.proposal, last, res)
                continue
            progress_tokens = int(_num(last.get("input_tokens")) or 0) + int(_num(last.get("output_tokens")) or 0)
            reported = any(_num(last.get(k)) is not None for k in ("cost_usd", "input_tokens", "output_tokens"))
            if res is not None and hasattr(res, "llm_cost_usd"):
                final = (res.llm_cost_usd, res.compute_cost_usd, res.input_tokens, res.output_tokens)
                res_tokens = int(_num(res.input_tokens) or 0) + int(_num(res.output_tokens) or 0)
                # A returned slot counts as final unless it reports less usage than its own progress did.
                if not reported or (any(_num(v) is not None for v in final) and res_tokens >= progress_tokens):
                    res_meta = getattr(res, "metadata", None)
                    sb_prov = res_meta.get("sandbox_provider") if isinstance(res_meta, Mapping) else None
                    if res.compute_cost_usd is None and sandbox_provider_uses_sandbox(sb_prov):
                        self.unmeasured = True
                    self._add(model, res.llm_cost_usd, res.compute_cost_usd, res.input_tokens, res.cached_tokens, res.output_tokens)
                    continue
                self.unmeasured = True
            self.unmeasured = self.unmeasured or reported or (strict and res is None)
            self._add(model, last.get("cost_usd"), None, last.get("input_tokens"), last.get("cached_tokens"), last.get("output_tokens"))

    def _collect_proposed(
        self, model: str, proposal: Proposal, last: Mapping[str, Any], result: object,
    ) -> None:
        # Evaluation progress excludes the proposal. A late final result may
        # replace that progress only when it covers the tokens already observed.
        final = result.metadata.get("evaluation_usage") if isinstance(result, TargetEvalResult) else None
        progress_tokens = (_num(last.get("input_tokens")) or 0) + (_num(last.get("output_tokens")) or 0)
        has_final = isinstance(final, Mapping) and (
            (_num(final.get("input_tokens")) or 0) + (_num(final.get("output_tokens")) or 0)
            >= progress_tokens
        )
        evaluation = final if has_final else last
        in_t, cached, out_t = (
            _num(evaluation.get(field)) for field in ("input_tokens", "cached_tokens", "output_tokens")
        )
        eval_micros = evaluation_usage_micros(evaluation) if has_final else None
        eval_cost = (
            eval_micros / 1_000_000 if eval_micros is not None
            else _progress_price(
                model, _num(evaluation.get("llm_cost_usd" if has_final else "cost_usd")), in_t, cached, out_t,
            )
        )
        proposal_cost = (
            proposal.charge_micros / 1_000_000 if proposal.charge_micros is not None
            else _progress_price(model, None, proposal.input_tokens, proposal.cached_tokens, proposal.output_tokens)
        )
        partial = not has_final or eval_cost is None or proposal_cost is None
        self.unmeasured = self.unmeasured or partial
        self._add(
            model, _sum_usage(eval_cost, proposal_cost),
            result.compute_cost_usd if has_final and isinstance(result, TargetEvalResult) else None,
            _sum_usage(in_t, proposal.input_tokens), _sum_usage(cached, proposal.cached_tokens),
            _sum_usage(out_t, proposal.output_tokens), partial=partial, independently_priced=True,
        )

    def _add(
        self, model: str, llm: Any, compute: Any, in_t: Any, cached: Any, out_t: Any,
        *, partial: bool = False, independently_priced: bool = False,
    ) -> None:
        llm_f, compute_f, in_f, cached_f, out_f = (_num(v) for v in (llm, compute, in_t, cached, out_t))
        if not independently_priced:
            llm_f = _progress_price(model, llm_f, in_f, cached_f, out_f)
        row = self.by_model.setdefault(model, new_model_usage_row(model))
        if llm_f is not None or compute_f is not None:
            self.saw_spend = True
            self.llm_micros += round((llm_f or 0.0) * 1_000_000)
            self.sb_micros += round((compute_f or 0.0) * 1_000_000)
        if in_f is not None or out_f is not None:
            self.saw_tokens = True
            self.tokens += int(in_f or 0) + int(out_f or 0)
        add_model_usage(
            row, calls=1, input_tokens=int(in_f) if in_f is not None else None,
            cached_tokens=int(cached_f) if cached_f is not None else None,
            output_tokens=int(out_f) if out_f is not None else None,
            cost_usd=llm_f, unpriced=partial or llm_f is None,
        )

    def merge_model_usage(self, model_usage: dict[str, dict[str, Any]]) -> None:
        for model, row in self.by_model.items():
            mu = model_usage.setdefault(model, new_model_usage_row(model))
            add_model_usage(
                mu, calls=row["calls"], input_tokens=row["input_tokens"],
                cached_tokens=row["cached_tokens"], output_tokens=row["output_tokens"],
                cost_usd=row["priced_cost_usd"], unpriced=row["unpriced_calls"],
            )


def new_model_usage_row(model: str) -> dict[str, Any]:
    """A per-model usage row; token fields and the cost stay None until observed."""
    return {
        "model": model, "calls": 0, "input_tokens": None, "cached_tokens": None,
        "output_tokens": None, "total_tokens": None, "cost_usd": None,
        "priced_cost_usd": None, "unpriced_calls": 0,
    }


def _plus(current: Any, value: int | None) -> Any:
    return current if value is None else (current or 0) + value


def add_model_usage(
    row: dict[str, Any],
    *,
    calls: int,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
    cost_usd: float | None,
    unpriced: int,
) -> None:
    """Fold one or more calls into a usage row without turning unknowns into zeros.

    `cost_usd` is the model's complete charge, so it is None once any call on the model
    had no price (`unpriced_calls`); `priced_cost_usd` keeps the known part (a lower bound).
    """
    row["calls"] = int(row.get("calls") or 0) + calls
    row["input_tokens"] = _plus(row.get("input_tokens"), input_tokens)
    row["cached_tokens"] = _plus(row.get("cached_tokens"), cached_tokens)
    row["output_tokens"] = _plus(row.get("output_tokens"), output_tokens)
    if input_tokens is not None or output_tokens is not None:
        row["total_tokens"] = _plus(row.get("total_tokens"), (input_tokens or 0) + (output_tokens or 0))
    if cost_usd is not None:
        row["priced_cost_usd"] = round(float(row.get("priced_cost_usd") or 0.0) + float(cost_usd), 6)
    if unpriced:
        row["unpriced_calls"] = int(row.get("unpriced_calls") or 0) + unpriced
    priced = row.get("priced_cost_usd")
    row["cost_usd"] = priced if priced is not None and not row.get("unpriced_calls") else None


def record_model_tps(row: dict[str, Any], res: TargetEvalResult) -> None:
    """Append output throughput samples from `res` into `row` and update `median_tps`."""
    raw_tps = res.metadata.get("output_tps_samples")
    tps_bucket: list[float] = row.setdefault("_tps_samples", [])
    if isinstance(raw_tps, (list, tuple)):
        for sample in raw_tps:
            if isinstance(sample, (int, float)) and not isinstance(sample, bool) and sample > 0:
                tps_bucket.append(float(sample))
    elif (
        isinstance(res.output_tokens, int)
        and res.output_tokens > 0
        and isinstance(res.wall_seconds, (int, float))
        and res.wall_seconds > 0
    ):
        tps_bucket.append(float(res.output_tokens) / float(res.wall_seconds))
    if tps_bucket:
        row["median_tps"] = round(float(statistics.median(tps_bucket)), 1)


def classify_drain_outcome(res: TargetEvalResult) -> str:
    """Map a settled actor result onto its wall-drain outcome label."""
    actor_exit_code = res.metadata.get("actor_exit_code")
    if type(actor_exit_code) is int:
        return {0: "exited", 124: "timed_out"}.get(actor_exit_code, "failed")
    return {
        TargetEvalStatus.OK: "exited",
        TargetEvalStatus.TIMED_OUT: "timed_out",
        TargetEvalStatus.FAILED: "failed",
    }.get(res.status, "interrupted")


def wait_for_slots(
    futures: Iterable[Future[Any]],
    *,
    should_stop: Callable[[], bool],
    poll_seconds: float = SLOT_POLL_SECONDS,
) -> set[Future[Any]]:
    """Return settled futures, or an empty set once `should_stop()` is true and none settled."""
    pending = list(futures)
    while True:
        done, _ = futures_wait(pending, timeout=poll_seconds, return_when=FIRST_COMPLETED)
        if done or should_stop():
            return set(done)


def abandon_pool(pool: ThreadPoolExecutor) -> None:
    """Drop queued slots and return without joining slots that are still running."""
    pool.shutdown(wait=False, cancel_futures=True)


def bounded_close(close_fn: Callable[[], Any], *, timeout_seconds: float, label: str) -> bool:
    """Run `close_fn` on a daemon thread; False when it did not finish within the timeout.

    Errors raised by `close_fn` inside the timeout propagate to the caller.
    """
    box: dict[str, BaseException] = {}

    def _run() -> None:
        try:
            close_fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            box["error"] = exc

    worker = threading.Thread(target=_run, name=f"hillclimb-close-{label}", daemon=True)
    worker.start()
    worker.join(timeout_seconds)
    if worker.is_alive():
        return False
    if "error" in box:
        raise box["error"]
    return True
