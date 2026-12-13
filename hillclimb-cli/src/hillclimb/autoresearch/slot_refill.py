"""Bounded declined-slot refill, retryable-refusal allowlist, and empty-wave bookkeeping (SYN-6812)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .proposers import no_candidate_reason, policy_sha
from .target_types import TargetEvalResult
from .topologies.base import AgentSlot

__all__ = [
    "MAX_CONSECUTIVE_EMPTY_WAVES",
    "MIN_EVALS_FOR_EMPTY_EXTENSION",
    "RETRYABLE_REFUSAL_PREFIXES",
    "RETRYABLE_REFUSAL_REASONS",
    "SlotRefillTracker",
    "compute_max_empty_extensions",
    "is_extendable_non_eval_slot",
    "is_retryable_refusal",
    "parse_max_agents",
    "resolved_candidate",
    "resolved_candidate_id",
    "select_balanced_batch",
]

# Minimum explicit evaluations_max before retryable declined slots earn bounded refill capacity.
MIN_EVALS_FOR_EMPTY_EXTENSION = 5
# Consecutive empty waves/full-pool turns with zero new evaluated candidates before terminating early.
MAX_CONSECUTIVE_EMPTY_WAVES = 6

# Explicit allowlist of transient/format/parse/empty/duplicate proposal refusals eligible for refill.
# Deterministic or accounting refusals (e.g. `provider_output_limit`, `request_allowance_exhausted`,
# `wall_time_exhausted`, `provider_usage_missing`, `spend_unknown`) never qualify and never burn extra calls.
RETRYABLE_REFUSAL_REASONS: frozenset[str] = frozenset(
    {
        "empty_proposal",
        "parse_error",
        "proposal_duplicate",
        "proposal_empty",
        "proposal_malformed",
        "provider_rate_limited",
        "provider_timeout_in_doubt",
        "rate_limited",
    }
)
RETRYABLE_REFUSAL_PREFIXES: tuple[str, ...] = ("proposal_rejected_",)


def resolved_candidate(
    cand_map: Mapping[str, str],
    res: TargetEvalResult,
) -> tuple[dict[str, str], str]:
    """Return `(effective_candidate_map, candidate_id)` for a settled slot result."""
    effective = dict(cand_map)
    if res.artifact_code and effective:
        effective[next(iter(effective))] = res.artifact_code
    cand_id = (
        res.artifact_sha256.strip()[:16]
        if isinstance(res.artifact_sha256, str) and res.artifact_sha256.strip()
        else policy_sha(effective)
    )
    return effective, cand_id


def resolved_candidate_id(cand_map: Mapping[str, str], res: TargetEvalResult) -> str:
    """Return the canonical candidate identifier for a settled slot result."""
    _, cand_id = resolved_candidate(cand_map, res)
    return cand_id


def is_retryable_refusal(reason: object) -> bool:
    """Return True only when `reason` matches the explicit retryable-refusal allowlist."""
    if not isinstance(reason, str):
        return False
    cleaned = reason.strip().lower()
    if not cleaned:
        return False
    if cleaned in RETRYABLE_REFUSAL_REASONS:
        return True
    return any(
        cleaned.startswith(prefix) and len(cleaned) > len(prefix)
        for prefix in RETRYABLE_REFUSAL_PREFIXES
    )


def parse_max_agents(controller_options: Mapping[str, object]) -> int | None:
    """Validate optional `controller_options['max_agents']` as a positive int (never bool)."""
    if "max_agents" not in controller_options:
        return None
    raw = controller_options["max_agents"]
    if type(raw) is not int or raw < 1:
        raise ValueError(
            f"controller_options.max_agents must be a positive integer, got {raw!r}"
        )
    return raw


def select_balanced_batch(
    batch: Sequence[AgentSlot],
    limit: int,
    role_counts: Mapping[str, int] | None = None,
) -> list[AgentSlot]:
    """Truncate `batch` to at most `limit` slots while preserving role balance.

    Picks slots greedily from the role with the fewest prior+selected slots (breaking ties
    by original batch order) and restores the original relative slot ordering.
    """
    if limit <= 0 or not batch:
        return []
    if len(batch) <= limit:
        return list(batch)
    counts: dict[str, int] = dict(role_counts or {})
    selected_indices: list[int] = []
    remaining = list(range(len(batch)))
    for _ in range(limit):
        best_pos = min(
            range(len(remaining)),
            key=lambda pos: (counts.get(batch[remaining[pos]].role, 0), remaining[pos]),
        )
        chosen_idx = remaining.pop(best_pos)
        selected_indices.append(chosen_idx)
        role = batch[chosen_idx].role
        counts[role] = counts.get(role, 0) + 1
    selected_indices.sort()
    return [batch[idx] for idx in selected_indices]


def is_extendable_non_eval_slot(
    res: TargetEvalResult,
    *,
    evals_advanced: bool,
    metered_spend_unknown: bool,
) -> bool:
    """Return True when a settled slot spent no evaluation call due to an allowlisted retryable refusal."""
    if evals_advanced or metered_spend_unknown:
        return False
    if res.metadata.get("write_mask_refused") or res.metadata.get("constraint_disqualified") is not None:
        return False
    reason = no_candidate_reason(res)
    if reason is None:
        return False
    if res.metadata.get("proposal_malformed") is not None:
        return is_retryable_refusal("proposal_malformed")
    return is_retryable_refusal(reason)


def compute_max_empty_extensions(evaluations_max: int | None) -> int:
    """Compute the symmetric refill ceiling from `evaluations_max` (same rule for every topology)."""
    if evaluations_max is None or evaluations_max < MIN_EVALS_FOR_EMPTY_EXTENSION:
        return 0
    return max(2, evaluations_max // 2)


@dataclass(slots=True)
class SlotRefillTracker:
    """Bounded refill and consecutive-empty-wave state shared across continuous and wave loops."""

    max_extensions: int
    consecutive_empty_limit: int
    max_agents: int | None = None
    extensions_used: int = 0
    consecutive_empty: int = 0
    restart_recoveries: int = 0

    def __post_init__(self) -> None:
        assert self.max_extensions >= 0
        assert self.consecutive_empty_limit >= 1
        assert self.max_agents is None or self.max_agents >= 1

    @classmethod
    def for_continuous_pool(
        cls,
        evaluations_max: int | None,
        *,
        max_pool: int,
        max_agents: int | None,
    ) -> SlotRefillTracker:
        assert max_pool >= 1
        return cls(
            max_extensions=compute_max_empty_extensions(evaluations_max),
            consecutive_empty_limit=MAX_CONSECUTIVE_EMPTY_WAVES * max_pool,
            max_agents=max_agents,
        )

    @classmethod
    def for_wave_loop(
        cls,
        evaluations_max: int | None,
        *,
        max_agents: int | None,
    ) -> SlotRefillTracker:
        return cls(
            max_extensions=compute_max_empty_extensions(evaluations_max),
            consecutive_empty_limit=MAX_CONSECUTIVE_EMPTY_WAVES,
            max_agents=max_agents,
        )

    def note_restart_recovery(self) -> None:
        """Record a slot budget increment compensating for a restart-abandoned lane."""
        self.restart_recoveries += 1

    def to_counters(self) -> dict[str, int]:
        """Serialize refill counters for durable checkpoint persistence."""
        return {
            "refill_extensions_used": self.extensions_used,
            "refill_consecutive_empty": self.consecutive_empty,
            "refill_restart_recoveries": self.restart_recoveries,
        }

    def restore_counters(self, counters: Mapping[str, int]) -> None:
        """Restore persisted refill counters from a checkpoint `counters` mapping."""
        for attr, key in (
            ("extensions_used", "refill_extensions_used"),
            ("consecutive_empty", "refill_consecutive_empty"),
            ("restart_recoveries", "refill_restart_recoveries"),
        ):
            if key in counters:
                value = int(counters[key])
                if value < 0:
                    raise ValueError(f"Checkpoint counter {key} must be nonnegative, got {value!r}")
                setattr(self, attr, value)

    def record_continuous_slot(
        self,
        res: TargetEvalResult,
        *,
        evals_advanced: bool,
        metered_spend_unknown: bool,
        current_slot_budget: int,
        has_stop_reason: bool,
        has_eval_capacity: bool,
    ) -> tuple[bool, str | None]:
        """Advance refill/empty-slot accounting for one settled continuous-pool lane.

        Returns `(granted_extension, stop_reason_override)`.
        """
        if evals_advanced:
            self.consecutive_empty = 0
            return False, None
        if self.max_extensions <= 0 or not is_extendable_non_eval_slot(
            res,
            evals_advanced=False,
            metered_spend_unknown=metered_spend_unknown,
        ):
            return False, None
        self.consecutive_empty += 1
        if self.consecutive_empty >= self.consecutive_empty_limit:
            return False, "consecutive_empty_waves"
        within_agent_cap = (
            self.max_agents is None
            or current_slot_budget < self.max_agents + self.restart_recoveries
        )
        if (
            not has_stop_reason
            and self.extensions_used < self.max_extensions
            and has_eval_capacity
            and within_agent_cap
        ):
            self.extensions_used += 1
            return True, None
        return False, None

    def record_wave(
        self,
        *,
        wave_evals_advanced: bool,
        wave_had_extendable_non_eval: bool,
        dispatched_slots_total: int,
        has_stop_reason: bool,
        has_eval_capacity: bool,
    ) -> tuple[bool, str | None]:
        """Advance refill/empty-wave accounting at the end of a wave-loop step.

        Returns `(granted_extension, stop_reason_override)`.
        """
        if wave_evals_advanced:
            self.consecutive_empty = 0
            return False, None
        if self.max_extensions <= 0 or not wave_had_extendable_non_eval:
            return False, None
        self.consecutive_empty += 1
        if self.consecutive_empty >= self.consecutive_empty_limit:
            return False, "consecutive_empty_waves"
        within_agent_cap = (
            self.max_agents is None or dispatched_slots_total < self.max_agents
        )
        if (
            not has_stop_reason
            and self.extensions_used < self.max_extensions
            and has_eval_capacity
            and within_agent_cap
        ):
            self.extensions_used += 1
            return True, None
        return False, None
