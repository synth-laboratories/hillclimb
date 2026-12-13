"""Proposer contract for the legacy autoresearch loop plus the deterministic $0 loopback proposer."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..request.errors import RequestRefusalError
from ..typed_errors import ErrorCode
from .target_types import TargetEvalResult, TargetEvalStatus, public_callback_rejection_reason

if TYPE_CHECKING:
    from .topologies import AgentSlot, TopologyState

__all__ = [
    "Proposal",
    "ProposerFn",
    "apply_proposal_usage",
    "bind_proposer",
    "default_loopback_proposer",
    "evaluation_charge_micros",
    "evaluation_usage_micros",
    "normalize_proposal",
    "policy_sha",
    "no_candidate_reason",
    "propose_candidate",
    "refused_proposal_result",
]


@dataclass(frozen=True, slots=True)
class Proposal:
    """A candidate or refusal from an external autoresearch proposer.

    Supply an authoritative charge in microdollars when available. Otherwise the
    controller prices reported token usage or keeps the charge unknown.
    """

    candidate: Mapping[str, str] | str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    charge_micros: int | None = None
    refusal: str | None = None

    def __post_init__(self) -> None:
        if self.refusal is not None and (not isinstance(self.refusal, str) or not self.refusal.strip()):
            raise ValueError("Proposal refusal reason must be a non-empty string")
        if (self.candidate is None) != (self.refusal is not None):
            raise ValueError(
                "A proposal must provide either a candidate or a refusal reason"
            )
        candidate = self.candidate
        if not (
            candidate is None
            or isinstance(candidate, str)
            or (
                isinstance(candidate, Mapping)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in candidate.items())
            )
        ):
            raise ValueError(
                "Proposal candidate must be a mapping of str to str, a str, or None; "
                f"got {type(candidate).__name__}"
            )
        for name in ("input_tokens", "output_tokens", "cached_tokens", "charge_micros"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"Proposal {name} must be a nonnegative integer")
        if self.cached_tokens is not None and (
            self.input_tokens is None or self.cached_tokens > self.input_tokens
        ):
            raise ValueError("Proposal cached tokens must be included in input tokens")


def _add_optional(left: int | None, right: int | None) -> int | None:
    if left is None and right is None:
        return None
    return (left or 0) + (right or 0)


def _native_evaluation_micros(result: TargetEvalResult) -> int | None:
    tokens = (result.input_tokens or 0) + (result.output_tokens or 0)
    return None if result.llm_cost_micros == 0 and tokens else result.llm_cost_micros


def evaluation_usage_micros(usage: Mapping[str, object]) -> int | None:
    """Read exact native micros while preserving preexisting USD-only usage."""
    native = usage.get("reported_charge_micros")
    if type(native) is int:
        return native
    # Earlier records stored a rounded value in charge_micros even when the
    # evaluator only reported USD. The original USD is still in the record.
    legacy = usage.get("charge_micros")
    return legacy if usage.get("llm_cost_usd") is None and type(legacy) is int else None


def evaluation_charge_micros(result: TargetEvalResult) -> int | None:
    """The evaluation's own LLM charge when it is known without estimation.

    A zero charge reported alongside tokens is a placeholder that the controller
    prices from tokens, so it is not known here.
    """
    tokens = (result.input_tokens or 0) + (result.output_tokens or 0)
    reported = _native_evaluation_micros(result)
    if reported is not None:
        return reported
    if result.llm_cost_usd is not None and not (result.llm_cost_usd == 0.0 and tokens):
        return int(round(result.llm_cost_usd * 1_000_000))
    if tokens == 0 and result.metadata.get("evaluation_charge_micros") == 0:
        return 0
    return None


def apply_proposal_usage(
    result: TargetEvalResult,
    proposal: Proposal | None,
) -> TargetEvalResult:
    """Add the proposer's provider usage to an evaluation's own usage.

    Token counts are summed. The evaluation's and the proposal's usage are kept
    in metadata so the controller prices each side separately: a charge the
    proposer reported is authoritative (a measured zero stays zero), and an
    unknown charge on either side keeps the slot's charge unknown.
    """
    if proposal is None:
        return result
    eval_micros = evaluation_charge_micros(result)
    reported_micros = _native_evaluation_micros(result)
    charge_micros, charge_usd = None, None
    if proposal.charge_micros is not None and eval_micros is not None:
        if reported_micros is None and result.llm_cost_usd is not None:
            charge_usd = result.llm_cost_usd + proposal.charge_micros / 1_000_000
            charge_micros = round(charge_usd * 1_000_000)
        else:
            charge_micros = proposal.charge_micros + eval_micros
            charge_usd = charge_micros / 1_000_000
    metadata: dict[str, object] = {
        **result.metadata,
        "external_proposal": True,
        "evaluation_usage": {
            "charge_micros": eval_micros,
            "reported_charge_micros": reported_micros,
            "input_tokens": result.input_tokens,
            "cached_tokens": result.cached_tokens,
            "output_tokens": result.output_tokens,
            "llm_cost_usd": result.llm_cost_usd,
        },
        "proposal_usage": {
            "input_tokens": proposal.input_tokens,
            "cached_tokens": proposal.cached_tokens,
            "output_tokens": proposal.output_tokens,
            "charge_micros": proposal.charge_micros,
        },
    }
    return replace(
        result,
        input_tokens=_add_optional(result.input_tokens, proposal.input_tokens),
        cached_tokens=_add_optional(result.cached_tokens, proposal.cached_tokens),
        output_tokens=_add_optional(result.output_tokens, proposal.output_tokens),
        llm_cost_micros=charge_micros,
        llm_cost_usd=charge_usd,
        metadata=metadata,
    )


def refused_proposal_result(
    incumbent: Mapping[str, str], proposal: Proposal
) -> TargetEvalResult:
    """Settle a provider refusal: no candidate was produced or evaluated.

    The result is labeled ``proposal_refused`` so controllers count it apart
    from candidate rejections and never attribute it to the incumbent.
    """
    reason = proposal.refusal or "No candidate"
    result = TargetEvalResult(
        status=TargetEvalStatus.REJECTED,
        score=None,
        raw_score=None,
        passed=False,
        wall_seconds=0.0,
        candidate_map=MappingProxyType(dict(incumbent)),
        artifact_sha256=policy_sha(incumbent),
        diagnostics=(f"proposal refused: {reason}",),
        metadata={"proposal_refused": reason, "evaluation_charge_micros": 0},
        rejection_reason=public_callback_rejection_reason(reason),
    )
    return apply_proposal_usage(result, proposal)


ProposerFn = Callable[
    ["AgentSlot", Mapping[str, str], "TopologyState", int],
    Mapping[str, str] | str | Proposal,
]

_LOOPBACK_STRATEGIES: tuple[str, ...] = (
    "structured planner with explicit verify checks",
    "optimize cache reuse and structured verify invariants",
    "adversarial edge-case verify with deterministic planner",
    "architect clean modular state and optimize verify path",
)


def policy_sha(candidate: Mapping[str, str]) -> str:
    raw = json.dumps(
        dict(sorted(candidate.items())), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def default_loopback_proposer(
    slot: AgentSlot,
    base_candidate: Mapping[str, str],
    state: TopologyState,
    step: int,
) -> dict[str, str]:
    """Deterministic $0 proposer for loopback tests and dry runs (never touches network)."""
    del state
    updated = dict(base_candidate)
    if not updated:
        updated["stage2_system"] = ""
    first_key = next(iter(updated))
    idx = (step + len(slot.tag) + sum(ord(ch) for ch in slot.role)) % len(
        _LOOPBACK_STRATEGIES
    )
    strategy = _LOOPBACK_STRATEGIES[idx]
    existing = updated[first_key].rstrip()
    updated[first_key] = (
        f"{existing}\n[{slot.tag}/{slot.role}/step-{step}] {strategy}\n".lstrip("\n")
    )
    return updated


_SCALAR_VALUE_TYPES = (str, int, float, bool)


def normalize_proposal(
    raw: Mapping[str, Any] | str,
    base_candidate: Mapping[str, str],
) -> dict[str, str]:
    if isinstance(raw, str):
        first_key = next(iter(base_candidate), "stage2_system")
        updated = dict(base_candidate)
        updated[first_key] = raw
        return updated
    if isinstance(raw, Mapping):
        updated = dict(base_candidate)
        for key, value in raw.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Proposer mapping candidate keys must be str, got key={type(key).__name__}"
                )
            if isinstance(value, str):
                updated[key] = value
            elif isinstance(value, _SCALAR_VALUE_TYPES):
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(
                        f"Proposer mapping candidate value for {key!r} must be finite, got {value!r}"
                    )
                updated[key] = str(value)
            else:
                raise TypeError(
                    "Proposer mapping candidate values must be scalar (str, int, float, or bool), "
                    f"got key={key!r}, value={type(value).__name__}"
                )
        return updated
    raise TypeError(
        f"Proposer must return a string or mapping, got {type(raw).__name__}"
    )


_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)
_EXPECTED_SIGNATURES = "propose(slot, incumbent, state, step) or propose(incumbent)"


def _proposer_signature_refusal(fn: object, detail: str) -> RequestRefusalError:
    name = getattr(fn, "__qualname__", None) or type(fn).__name__
    return RequestRefusalError(
        f"Proposer {name} {detail}; expected {_EXPECTED_SIGNATURES}.",
        code=ErrorCode.PROPOSER_SIGNATURE_INVALID,
        field="proposer",
    )


def _accepts_positional(signature: inspect.Signature, count: int) -> bool:
    params = tuple(signature.parameters.values())
    if any(p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is p.empty for p in params):
        return False
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return sum(p.kind in _POSITIONAL_KINDS and p.default is p.empty for p in params) <= count
    positional = [p for p in params if p.kind in _POSITIONAL_KINDS]
    required = sum(p.default is p.empty for p in positional)
    return required <= count <= len(positional)


def bind_proposer(fn: Callable[..., object]) -> ProposerFn:
    """Bind a user proposer to the four-argument contract once, before the first attempt.

    A callable that accepts ``(slot, incumbent, state, step)`` is used as is. A callable
    that accepts one positional argument is called with ``dict(incumbent)``. Any other
    signature is refused with ``proposer_signature_invalid`` before launch. The arity is
    decided here, so a ``TypeError`` raised inside the proposer is never retried.
    """
    if not callable(fn):
        raise _proposer_signature_refusal(fn, "is not callable")
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise _proposer_signature_refusal(fn, "has no inspectable signature") from exc
    if _accepts_positional(signature, 4):
        return fn  # type: ignore[return-value]
    if not _accepts_positional(signature, 1):
        raise _proposer_signature_refusal(fn, f"has signature {signature}")
    single = fn

    def _single_argument_proposer(
        slot: AgentSlot,
        incumbent: Mapping[str, str],
        state: TopologyState,
        step: int,
    ) -> Mapping[str, str] | str | Proposal:
        del slot, state, step
        return single(dict(incumbent))  # type: ignore[return-value]

    return _single_argument_proposer


_NO_CANDIDATE_KEYS = ("proposal_refused", "proposer_error", "proposal_malformed")


def no_candidate_reason(result: TargetEvalResult) -> str | None:
    """Why an attempt produced no candidate: a refusal, a proposer error or a malformed candidate.

    Such a row carries the incumbent's content, so controllers never record it as a
    candidate and never count it as a metric call.
    """
    for key in _NO_CANDIDATE_KEYS:
        reason = result.metadata.get(key)
        if reason is not None:
            return str(reason)
    return None


def _no_candidate_result(
    incumbent: Mapping[str, str],
    status: TargetEvalStatus,
    diagnostic: str,
    metadata: dict[str, object],
) -> TargetEvalResult:
    return TargetEvalResult(
        status=status,
        score=None,
        raw_score=None,
        passed=False,
        wall_seconds=0.0,
        candidate_map=MappingProxyType(dict(incumbent)),
        artifact_sha256=policy_sha(incumbent),
        diagnostics=(diagnostic,),
        metadata=metadata,
    )


def propose_candidate(
    proposer: ProposerFn | None,
    slot: AgentSlot,
    base: Mapping[str, str],
    state: TopologyState,
    step: int,
) -> tuple[dict[str, str], Proposal | None, TargetEvalResult | None]:
    """Call the proposer once and return the candidate, its proposal, and a settled result.

    The settled result is set when no candidate can be evaluated:
    - the proposer raised (a provider error, rate limit or lost acknowledgement): FAILED
      with ``proposer_error``; its charge is unknown, never $0;
    - the proposer refused: REJECTED with ``proposal_refused`` and the proposal's charge;
    - the candidate is malformed: REJECTED with ``proposal_malformed`` and the proposal's charge.
    Only the proposer call is guarded; evaluation errors propagate as before.
    """
    if proposer is None:
        return dict(base), None, None
    try:
        raw = proposer(slot, base, state, step)
    except Exception as exc:  # noqa: BLE001 - every proposer failure is settled, never lost
        error = f"{type(exc).__name__}: {exc}"
        return dict(base), None, _no_candidate_result(
            base,
            TargetEvalStatus.FAILED,
            f"proposer failed: {error}",
            {"proposer_error": error, "external_proposal": True},
        )
    proposal = raw if isinstance(raw, Proposal) else None
    if proposal is not None:
        if proposal.candidate is None:
            return dict(base), proposal, refused_proposal_result(base, proposal)
        raw = proposal.candidate
    try:
        return normalize_proposal(raw, base), proposal, None
    except (TypeError, ValueError) as exc:
        rejected = _no_candidate_result(
            base,
            TargetEvalStatus.REJECTED,
            f"proposal malformed: {exc}",
            {"proposal_malformed": str(exc), "evaluation_charge_micros": 0},
        )
        return dict(base), proposal, apply_proposal_usage(rejected, proposal)
