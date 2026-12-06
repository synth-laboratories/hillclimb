"""Parent/child AR-SINGLE trial comparison readback contracts (Gap 12)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
import re
from typing import Any

from .autoresearch.comparison import ComparisonTerminalState
from .direct_sandboxes import (
    DirectSandboxReadState,
    classify_directory_conditions,
    has_control_chars,
    parse_readback_envelope_status,
    validate_page_envelope,
    validate_refusal_code,
    validate_safe_label,
)

__all__ = [
    "TrialComparisonDirectory",
    "TrialComparisonReceipt",
    "TrialLimitsSnapshot",
    "TrialObjectiveSnapshot",
]

_TRIAL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_SECRET_QUERY_RE = re.compile(r"[?&](?:token|key|secret|sig|signature|x-amz-signature)=", re.IGNORECASE)
_MAX_PAGE_SIZE = 100


def _opt_float(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric or null")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _opt_nonneg_int(value: object, *, field: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be non-negative int or null")
    return value


def _validate_trial_id(value: object, *, field: str = "trial_id") -> str:
    if not isinstance(value, str) or _TRIAL_ID_RE.fullmatch(value.strip()) is None:
        raise ValueError(f"invalid {field}")
    return value.strip()


def _validate_evidence_link(value: object) -> str:
    cleaned = validate_safe_label(value, field="evidence_link", max_len=512)
    if _SECRET_QUERY_RE.search(cleaned) or "://" in cleaned and "@" in cleaned.split("://", 1)[1].split("/", 1)[0]:
        raise ValueError("evidence link must not contain embedded credentials or tokens")
    return cleaned


@dataclass(frozen=True, slots=True)
class TrialLimitsSnapshot:
    """Resource limits and usage; unmeasured fields stay None (missing_measurement_is_never_zero)."""

    cost_usd_max: float | None = None
    wall_time_seconds_max: int | None = None
    tokens_max: int | None = None
    evaluations_max: int | None = None
    cost_used_usd: float | None = None
    wall_seconds_used: float | None = None
    tokens_used: int | None = None
    evaluations_used: int | None = None

    @classmethod
    def from_payload(cls, payload: object, *, fallback_cost: float | None = None) -> TrialLimitsSnapshot:
        if payload is None:
            return cls(cost_used_usd=fallback_cost)
        if not isinstance(payload, Mapping):
            raise TypeError("trial limits must be an object")
        wall_max_raw = payload.get("wall_time_seconds_max")
        wall_max = (
            _opt_nonneg_int(int(wall_max_raw), field="limits.wall_time_seconds_max")
            if type(wall_max_raw) is int
            else (_opt_nonneg_int(wall_max_raw, field="limits.wall_time_seconds_max"))
        )
        cost_used = (
            _opt_float(payload.get("cost_used_usd"), field="limits.cost_used_usd")
            if "cost_used_usd" in payload
            else fallback_cost
        )
        return cls(
            cost_usd_max=_opt_float(payload.get("cost_usd_max"), field="limits.cost_usd_max"),
            wall_time_seconds_max=wall_max,
            tokens_max=_opt_nonneg_int(payload.get("tokens_max"), field="limits.tokens_max"),
            evaluations_max=_opt_nonneg_int(payload.get("evaluations_max"), field="limits.evaluations_max"),
            cost_used_usd=cost_used,
            wall_seconds_used=_opt_float(payload.get("wall_seconds_used"), field="limits.wall_seconds_used"),
            tokens_used=_opt_nonneg_int(payload.get("tokens_used"), field="limits.tokens_used"),
            evaluations_used=_opt_nonneg_int(payload.get("evaluations_used"), field="limits.evaluations_used"),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "cost_usd_max": self.cost_usd_max,
            "wall_time_seconds_max": self.wall_time_seconds_max,
            "tokens_max": self.tokens_max,
            "evaluations_max": self.evaluations_max,
            "cost_used_usd": self.cost_used_usd,
            "wall_seconds_used": self.wall_seconds_used,
            "tokens_used": self.tokens_used,
            "evaluations_used": self.evaluations_used,
        }


@dataclass(frozen=True, slots=True)
class TrialObjectiveSnapshot:
    name: str = "reward"
    direction: str = "maximize"
    baseline_public_score: float | None = None
    candidate_public_score: float | None = None
    baseline_heldout_score: float | None = None
    candidate_heldout_score: float | None = None
    public_delta: float | None = None
    heldout_delta: float | None = None
    significance_threshold: float | None = None
    case_coverage: float | None = None
    ci95_lower: float | None = None
    ci95_upper: float | None = None

    @classmethod
    def from_payload(cls, raw: object, *, top_level: Mapping[str, Any]) -> TrialObjectiveSnapshot:
        obj = raw if isinstance(raw, Mapping) else {}
        if raw is not None and not isinstance(raw, Mapping):
            raise TypeError("trial objective must be an object")
        name = validate_safe_label(obj.get("name") or top_level.get("objective_name") or "reward", field="objective.name")
        direction = str(obj.get("direction") or top_level.get("objective_direction") or "maximize").strip().lower()
        if direction not in ("maximize", "minimize"):
            raise ValueError("unsupported trial objective direction")
        uncertainty = obj.get("uncertainty") if isinstance(obj.get("uncertainty"), Mapping) else (
            top_level.get("uncertainty") if isinstance(top_level.get("uncertainty"), Mapping) else {}
        )
        return cls(
            name=name,
            direction=direction,
            baseline_public_score=_opt_float(
                obj.get("baseline_public_score") if "baseline_public_score" in obj else top_level.get("baseline_public_score"),
                field="objective.baseline_public_score",
            ),
            candidate_public_score=_opt_float(
                obj.get("candidate_public_score") if "candidate_public_score" in obj else top_level.get("candidate_public_score"),
                field="objective.candidate_public_score",
            ),
            baseline_heldout_score=_opt_float(
                obj.get("baseline_heldout_score") if "baseline_heldout_score" in obj else top_level.get("baseline_heldout_score"),
                field="objective.baseline_heldout_score",
            ),
            candidate_heldout_score=_opt_float(
                obj.get("candidate_heldout_score") if "candidate_heldout_score" in obj else top_level.get("candidate_heldout_score"),
                field="objective.candidate_heldout_score",
            ),
            public_delta=_opt_float(
                obj.get("public_delta") if "public_delta" in obj else top_level.get("public_screening_delta"),
                field="objective.public_delta",
            ),
            heldout_delta=_opt_float(
                obj.get("heldout_delta") if "heldout_delta" in obj else top_level.get("best_verified_improvement_within_budget"),
                field="objective.heldout_delta",
            ),
            significance_threshold=_opt_float(
                obj.get("significance_threshold") if "significance_threshold" in obj else top_level.get("significance_threshold"),
                field="objective.significance_threshold",
            ),
            case_coverage=_opt_float(
                obj.get("case_coverage") if "case_coverage" in obj else top_level.get("case_coverage"),
                field="objective.case_coverage",
            ),
            ci95_lower=_opt_float(uncertainty.get("ci95_lower"), field="objective.ci95_lower"),
            ci95_upper=_opt_float(uncertainty.get("ci95_upper"), field="objective.ci95_upper"),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction,
            "baseline_public_score": self.baseline_public_score,
            "candidate_public_score": self.candidate_public_score,
            "baseline_heldout_score": self.baseline_heldout_score,
            "candidate_heldout_score": self.candidate_heldout_score,
            "public_delta": self.public_delta,
            "heldout_delta": self.heldout_delta,
            "significance_threshold": self.significance_threshold,
            "case_coverage": self.case_coverage,
            "ci95_lower": self.ci95_lower,
            "ci95_upper": self.ci95_upper,
        }


@dataclass(frozen=True, slots=True)
class TrialComparisonReceipt:
    """Stable parent/child AR-SINGLE trial comparison receipt with digests & evidence links."""

    trial_id: str
    comparison_id: str | None = None
    parent_trial_id: str | None = None
    parent_run_id: str | None = None
    child_run_id: str | None = None
    parent_status: str = "unknown"
    child_status: str = "unknown"
    terminal_state: ComparisonTerminalState | None = None
    promotion_verdict: str | None = None
    promoted: bool | None = None
    winner: str | None = None
    refusal_reason: str | None = None
    accounting_final: bool | None = None
    cleanup_complete: bool | None = None
    limits: TrialLimitsSnapshot = field(default_factory=TrialLimitsSnapshot)
    objective: TrialObjectiveSnapshot = field(default_factory=TrialObjectiveSnapshot)
    retained_digests: tuple[tuple[str, str | None], ...] = ()
    evidence_links: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_payload(cls, payload: object) -> TrialComparisonReceipt:
        if not isinstance(payload, Mapping):
            raise TypeError("each trial comparison receipt must be an object")
        raw_tid = payload.get("trial_id") if payload.get("trial_id") is not None else payload.get("comparison_id")
        trial_id = _validate_trial_id(raw_tid, field="trial_id")
        raw_cid = payload.get("comparison_id")
        comparison_id = _validate_trial_id(raw_cid, field="comparison_id") if raw_cid is not None else None
        parent_tid = (
            _validate_trial_id(payload["parent_trial_id"], field="parent_trial_id")
            if payload.get("parent_trial_id") is not None
            else None
        )
        parent_rid = (
            validate_safe_label(payload["parent_run_id"], field="parent_run_id")
            if payload.get("parent_run_id") is not None
            else None
        )
        child_rid = (
            validate_safe_label(payload["child_run_id"], field="child_run_id")
            if payload.get("child_run_id") is not None
            else None
        )
        cand_arm = payload.get("candidate_arm") if isinstance(payload.get("candidate_arm"), Mapping) else {}
        parent_status = validate_safe_label(
            payload.get("parent_status") or "unknown", field="parent_status"
        )
        child_status = validate_safe_label(
            payload.get("child_status") or cand_arm.get("terminal_status") or "unknown",
            field="child_status",
        )
        raw_term = payload.get("terminal_state")
        terminal_state: ComparisonTerminalState | None = None
        if raw_term is not None:
            try:
                terminal_state = ComparisonTerminalState(str(raw_term))
            except ValueError as exc:
                raise ValueError(f"unsupported ComparisonTerminalState {raw_term!r}") from exc

        winner = (
            validate_safe_label(payload["winner"], field="winner")
            if payload.get("winner") is not None
            else None
        )
        raw_promoted = payload.get("promoted")
        if raw_promoted is not None and type(raw_promoted) is not bool:
            raise ValueError("trial comparison promoted must be bool or null")
        if raw_promoted is None and terminal_state is not None:
            promoted: bool | None = terminal_state is ComparisonTerminalState.IMPROVED
        else:
            promoted = raw_promoted
        raw_verdict = payload.get("promotion_verdict")
        if raw_verdict is not None:
            promotion_verdict: str | None = validate_safe_label(raw_verdict, field="promotion_verdict")
        elif terminal_state is ComparisonTerminalState.IMPROVED:
            promotion_verdict = "promoted"
        elif terminal_state is not None:
            promotion_verdict = "not_promoted"
        else:
            promotion_verdict = None

        raw_refusal = payload.get("refusal_reason")
        refusal_reason = (
            validate_safe_label(raw_refusal, field="refusal_reason", max_len=240)
            if raw_refusal is not None
            else None
        )

        acct_final = payload.get("accounting_final")
        if acct_final is not None and type(acct_final) is not bool:
            raise ValueError("trial accounting_final must be bool or null")
        clean_final = payload.get("cleanup_complete")
        if clean_final is not None and type(clean_final) is not bool:
            raise ValueError("trial cleanup_complete must be bool or null")

        raw_cost = payload.get("total_comparison_cost_usd")
        fallback_cost = _opt_float(raw_cost, field="total_comparison_cost_usd")
        limits_raw = payload.get("limits")
        limits = TrialLimitsSnapshot.from_payload(limits_raw, fallback_cost=fallback_cost)
        objective = TrialObjectiveSnapshot.from_payload(payload.get("objective"), top_level=payload)

        raw_digests = payload.get("retained_digests")
        digests_list: list[tuple[str, str | None]] = []
        if raw_digests is not None:
            if not isinstance(raw_digests, Mapping):
                raise TypeError("retained_digests must be an object")
            for key, val in sorted(raw_digests.items()):
                k_clean = validate_safe_label(key, field="retained_digests.key")
                v_clean = (
                    validate_safe_label(val, field="retained_digests.value", max_len=256)
                    if val is not None
                    else None
                )
                digests_list.append((k_clean, v_clean))

        raw_links = payload.get("evidence_links")
        links_list: list[tuple[str, str]] = []
        if raw_links is not None:
            if not isinstance(raw_links, Mapping):
                raise TypeError("evidence_links must be an object")
            for key, val in sorted(raw_links.items()):
                k_clean = validate_safe_label(key, field="evidence_links.key")
                if not isinstance(val, str) or has_control_chars(val):
                    raise ValueError("invalid evidence link")
                links_list.append((k_clean, _validate_evidence_link(val)))

        return cls(
            trial_id=trial_id,
            comparison_id=comparison_id,
            parent_trial_id=parent_tid,
            parent_run_id=parent_rid,
            child_run_id=child_rid,
            parent_status=parent_status,
            child_status=child_status,
            terminal_state=terminal_state,
            promotion_verdict=promotion_verdict,
            promoted=promoted,
            winner=winner,
            refusal_reason=refusal_reason,
            accounting_final=acct_final,
            cleanup_complete=clean_final,
            limits=limits,
            objective=objective,
            retained_digests=tuple(digests_list),
            evidence_links=tuple(links_list),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "comparison_id": self.comparison_id,
            "parent_trial_id": self.parent_trial_id,
            "parent_run_id": self.parent_run_id,
            "child_run_id": self.child_run_id,
            "parent_status": self.parent_status,
            "child_status": self.child_status,
            "terminal_state": self.terminal_state.value if self.terminal_state is not None else None,
            "promotion_verdict": self.promotion_verdict,
            "promoted": self.promoted,
            "winner": self.winner,
            "refusal_reason": self.refusal_reason,
            "accounting_final": self.accounting_final,
            "cleanup_complete": self.cleanup_complete,
            "limits": self.limits.to_payload(),
            "objective": self.objective.to_payload(),
            "retained_digests": dict(self.retained_digests),
            "evidence_links": dict(self.evidence_links),
        }


@dataclass(frozen=True, slots=True)
class TrialComparisonDirectory:
    state: DirectSandboxReadState
    items: tuple[TrialComparisonReceipt, ...] = ()
    truncated: bool | None = None
    next_after: str | None = None
    refusal_code: str | None = None

    @property
    def is_empty(self) -> bool:
        return (
            self.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE)
            and not self.items
            and self.truncated is not True
        )

    @property
    def surface_conditions(self) -> tuple[str, ...]:
        return classify_directory_conditions(
            self.state, item_count=len(self.items), truncated=self.truncated
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "conditions": list(self.surface_conditions),
            "items": [item.to_payload() for item in self.items],
            "truncated": self.truncated,
            "next_after": self.next_after,
            "refusal_code": self.refusal_code,
        }

    @classmethod
    def from_bundle(
        cls,
        payload: Mapping[str, Any] | list[Any] | None,
        *,
        read_status: object = None,
    ) -> TrialComparisonDirectory | None:
        if (explicit_err := parse_readback_envelope_status(read_status)) is not None:
            refusal_code = None
            if explicit_err is DirectSandboxReadState.REFUSED and isinstance(payload, Mapping):
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                if raw_ref is not None:
                    try:
                        refusal_code = validate_refusal_code(raw_ref)
                    except ValueError:
                        return cls(DirectSandboxReadState.INVALID_RESPONSE)
            return cls(explicit_err, refusal_code=refusal_code)
        if payload is None:
            return None
        try:
            if isinstance(payload, list):
                if len(payload) > _MAX_PAGE_SIZE:
                    raise ValueError("too many trial comparisons")
                rows = tuple(TrialComparisonReceipt.from_payload(item) for item in payload)
                if len({row.trial_id for row in rows}) != len(rows):
                    raise ValueError("duplicate trial_id")
                return cls(DirectSandboxReadState.AVAILABLE, rows, False, None)

            if not isinstance(payload, Mapping):
                raise TypeError("trial comparisons payload must be an object or list")
            raw_status = payload.get("status")
            if raw_status is None and "items" not in payload and "trial_id" not in payload and "comparison_id" not in payload:
                raw_status = payload.get("state")
            if raw_status == DirectSandboxReadState.REFUSED and "trial_id" not in payload and "comparison_id" not in payload:
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                code = validate_refusal_code(raw_ref) if raw_ref is not None else None
                return cls(DirectSandboxReadState.REFUSED, refusal_code=code)
            if raw_status == DirectSandboxReadState.MISSING:
                return cls(DirectSandboxReadState.MISSING)
            if raw_status in (
                DirectSandboxReadState.TEMPORARILY_UNAVAILABLE,
                DirectSandboxReadState.ACCESS_DENIED,
            ):
                return cls(DirectSandboxReadState(str(raw_status)))

            if "items" in payload:
                items = payload.get("items")
                if not isinstance(items, list) or len(items) > _MAX_PAGE_SIZE:
                    raise ValueError("invalid trial comparison item array")
                rows = tuple(TrialComparisonReceipt.from_payload(item) for item in items)
                if len({row.trial_id for row in rows}) != len(rows):
                    raise ValueError("duplicate trial_id")
                truncated, next_after = validate_page_envelope(
                    payload,
                    extract_cursor_id=lambda v: _validate_trial_id(v, field="trial.next_after"),
                    item_ids=[row.trial_id for row in rows],
                    default_truncated_when_omitted=True,
                )
                return cls(DirectSandboxReadState.AVAILABLE, rows, truncated, next_after)

            single = TrialComparisonReceipt.from_payload(payload)
            return cls(DirectSandboxReadState.AVAILABLE, (single,), False, None)
        except (TypeError, ValueError):
            return cls(DirectSandboxReadState.INVALID_RESPONSE)

    def mark_stale(self) -> TrialComparisonDirectory:
        if self.state is DirectSandboxReadState.AVAILABLE:
            return replace(self, state=DirectSandboxReadState.STALE)
        return self
