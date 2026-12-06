"""Evidence carried from an evaluated policy checkpoint into sealed verification."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from typing import Mapping

CANDIDATE_HANDOFF = "run.candidate_handoff"
CRAFTAX_VERIFIER_SECONDS = 300
# Leave time to terminate the actor and start the clean verifier.
CRAFTAX_VERIFICATION_RESERVE = CRAFTAX_VERIFIER_SECONDS + 45
CRAFTAX_MIN_ACTOR_SECONDS = 30
CRAFTAX_SWARM_DRAIN_SECONDS = 30
CRAFTAX_SWARM_CLOSEOUT_SECONDS = 15
WALL_DRAIN_EVENT = "run.drain_requested"
DRAIN_ACTOR_EVENT = "run.drain_actor_status"
WALL_DRAIN_REASON = "wall_time_reserved_for_drain"


def drain_receipt_counts(drain: object) -> tuple[int, int, int] | None:
    """Return lanes at drain, notices delivered, and notices read when reported."""
    if not isinstance(drain, Mapping):
        return None
    lanes, actors = drain.get("active_lanes"), drain.get("actors")
    if type(lanes) is not int or lanes < 0 or not isinstance(actors, Mapping):
        return None
    delivered = sum(stage in ("delivered", "acknowledged") for stage in actors.values())
    acknowledged = sum(stage == "acknowledged" for stage in actors.values())
    if delivered > lanes:
        return None
    return lanes, delivered, acknowledged


def drain_actor_outcomes(drain: object) -> dict[str, str]:
    outcomes = drain.get("actor_outcomes") if isinstance(drain, Mapping) else None
    if not isinstance(outcomes, Mapping):
        return {}
    return {
        tag: outcome for tag, outcome in outcomes.items()
        if isinstance(tag, str) and outcome in ("exited", "timed_out", "failed", "interrupted")
    }


def craftax_swarm_verification_floor(observed_seconds: float) -> int:
    """Reserve a clean checkpoint evaluation plus setup and deadline margin."""
    if type(observed_seconds) not in (int, float) or not math.isfinite(observed_seconds):
        return 45
    return max(45, math.ceil(1.25 * observed_seconds + CRAFTAX_SWARM_CLOSEOUT_SECONDS))


def craftax_verification_reserve(observed_seconds: float) -> int:
    """Allow for a slower clean verifier and sandbox setup on the next slot."""
    return min(CRAFTAX_VERIFICATION_RESERVE, max(120, math.ceil(2 * observed_seconds + 45)))


@dataclass(frozen=True, slots=True)
class CandidateHandoff:
    slot_tag: str
    attempt: str
    policy_sha256: str
    public_score: float
    public_episodes: int
    state: str = "saved"
    sealed_score: float | None = None
    reason: str | None = None
    policy_output_id: str | None = None
    report_output_id: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {key: value for key, value in asdict(self).items()
                if value is not None or key not in {"policy_output_id", "report_output_id"}}

    @classmethod
    def parse(cls, raw: object) -> CandidateHandoff | None:
        if not isinstance(raw, Mapping):
            return None
        slot, attempt, digest, state = (raw.get(key) for key in ("slot_tag", "attempt", "policy_sha256", "state"))
        score, count, sealed = (raw.get(key) for key in ("public_score", "public_episodes", "sealed_score"))
        if (
            not isinstance(slot, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", slot)
            or not isinstance(attempt, str) or not re.fullmatch(r"[0-9]{1,8}", attempt)
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or state not in ("saved", "queued", "verifying", "verified", "accepted", "failed", "skipped")
            or type(score) not in (int, float) or not 0 <= score <= 1
            or type(count) is not int or count < 1
            or (sealed is not None and (type(sealed) not in (int, float) or not 0 <= sealed <= 1))
            or (state in ("verified", "accepted") and sealed is None)
        ):
            return None
        reason = raw.get("reason")

        def output_id(key: str) -> str | None:
            value = raw.get(key)
            return value if isinstance(value, str) and re.fullmatch(r"out_[a-zA-Z0-9_-]{22}", value) else None

        return cls(slot, attempt, digest, float(score), count, state, sealed,
                   reason[:240] if isinstance(reason, str) else None,
                   output_id("policy_output_id"), output_id("report_output_id"))


def best_handoff(current: CandidateHandoff | None, update: CandidateHandoff) -> CandidateHandoff:
    """Retain the public best and advance its status as the run verifies it."""
    if current is None or update.public_score > current.public_score:
        return update
    if (current.slot_tag, current.attempt, current.policy_sha256) != (
        update.slot_tag, update.attempt, update.policy_sha256
    ):
        return current
    order = ("saved", "queued", "verifying", "verified", "accepted", "failed", "skipped")
    result = current
    if current.state not in ("accepted", "failed", "skipped") and order.index(update.state) >= order.index(current.state):
        result = update
    if (current.policy_output_id, current.report_output_id) != (update.policy_output_id, update.report_output_id):
        return replace(
            result,
            policy_output_id=current.policy_output_id or update.policy_output_id,
            report_output_id=current.report_output_id or update.report_output_id,
        )
    return result
