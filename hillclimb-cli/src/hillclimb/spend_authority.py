"""Per-authority spend freshness reconciliation, effective spend projection, and merge-decision trace.

Pure projection logic (zero I/O) enforcing SynthStyle:
- Tracks freshness independently per spend authority (`charge`, `guard`, `allocation`)
  separate from journal cursor `event_seq` and `metadata.updated_at`.
- Preserves authoritative downward billing corrections when an explicit superseding revision
  or finality transition arrives, while rejecting stale/late usage regressions.
- Keeps `guard` usage vs `provisional/final cumulative charge` separately labeled with timestamps.
- Records untruncated merge decisions into a 1,024-entry ring buffer for local-slot diagnostics.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .actor_usage import (
    ActorUsageSnapshot,
    UsageAuthority,
    UsageCoverage,
    extract_actor_usage_from_synth_v1,
    format_actor_usage_line,
    parse_usage_authority,
    parse_usage_coverage,
)
from .diagnostics_log import format_diagnostic_fields
from .tui_model_parse import (
    LimitDimension,
    estimate_run_spend,
    format_optional_usd,
    optional_finite_float,
    optional_non_negative_int,
)

if TYPE_CHECKING:
    from .tui_model import LimitProgress, RunObservation

__all__ = [
    "MAX_MERGE_TRACE_ENTRIES",
    "ActorUsageSnapshot",
    "EffectiveSpendProjection",
    "MergeDecisionRecord",
    "MergeDecisionTrace",
    "SpendAuthoritySnapshot",
    "UsageAuthority",
    "UsageCoverage",
    "clear_reconcile_merge_trace",
    "extract_actor_usage_from_synth_v1",
    "extract_spend_authority",
    "format_actor_usage_line",
    "format_spend_authority_detail",
    "get_reconcile_merge_trace",
    "parse_usage_authority",
    "parse_usage_coverage",
    "project_effective_spend",
    "reconcile_spend_authority",
    "record_reconcile_merge_decision",
]

MAX_MERGE_TRACE_ENTRIES = 1024
_LOGGER = logging.getLogger(__name__)
_WARN_DECISIONS = frozenset({"rejected_stale_usage", "superseded_downward"})


@dataclass(frozen=True, slots=True)
class MergeDecisionRecord:
    """Untruncated observer/reconciler merge decision for debugging stale usage regressions."""

    ts: float
    run_id: str
    source: str
    incoming_seq: int
    kept_seq: int
    incoming_spend: float | None
    kept_spend: float | None
    authority: str
    decision: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "run_id": self.run_id,
            "source": self.source,
            "incoming_seq": self.incoming_seq,
            "kept_seq": self.kept_seq,
            "incoming_spend": self.incoming_spend,
            "kept_spend": self.kept_spend,
            "authority": self.authority,
            "decision": self.decision,
            "reason": self.reason,
        }


class MergeDecisionTrace:
    """Thread-safe ring buffer retaining up to 1,024 untruncated merge decisions."""

    def __init__(self, *, maxlen: int = MAX_MERGE_TRACE_ENTRIES) -> None:
        self._lock = threading.Lock()
        self._entries: deque[MergeDecisionRecord] = deque(maxlen=maxlen)

    def record(
        self,
        *,
        run_id: str,
        source: str,
        incoming_seq: int,
        kept_seq: int,
        incoming_spend: float | None,
        kept_spend: float | None,
        authority: str,
        decision: str,
        reason: str,
        ts: float | None = None,
    ) -> MergeDecisionRecord:
        entry = MergeDecisionRecord(
            ts=ts if ts is not None else time.time(),
            run_id=run_id,
            source=source,
            incoming_seq=incoming_seq,
            kept_seq=kept_seq,
            incoming_spend=incoming_spend,
            kept_spend=kept_spend,
            authority=authority,
            decision=decision,
            reason=reason,
        )
        with self._lock:
            self._entries.append(entry)
        if decision in _WARN_DECISIONS and _LOGGER.isEnabledFor(logging.WARNING):
            _LOGGER.warning(
                format_diagnostic_fields(
                    f"spend_authority.{decision}",
                    run_id=run_id,
                    source=source,
                    authority=authority,
                    code=decision,
                    reason=reason,
                    incoming_seq=incoming_seq,
                    kept_seq=kept_seq,
                    incoming_spend=incoming_spend,
                    kept_spend=kept_spend,
                )
            )
        return entry

    def snapshot(self, *, run_id: str | None = None) -> tuple[MergeDecisionRecord, ...]:
        with self._lock:
            if run_id is None:
                return tuple(self._entries)
            return tuple(entry for entry in self._entries if entry.run_id == run_id)

    def clear(self, *, run_id: str | None = None) -> None:
        with self._lock:
            if run_id is None:
                self._entries.clear()
                return
            kept = [entry for entry in self._entries if entry.run_id != run_id]
            self._entries.clear()
            self._entries.extend(kept)


_RECONCILE_MERGE_TRACE = MergeDecisionTrace(maxlen=MAX_MERGE_TRACE_ENTRIES)


def record_reconcile_merge_decision(
    *,
    run_id: str,
    source: str,
    incoming_seq: int,
    kept_seq: int,
    incoming_spend: float | None,
    kept_spend: float | None,
    authority: str,
    decision: str,
    reason: str,
    ts: float | None = None,
) -> MergeDecisionRecord:
    return _RECONCILE_MERGE_TRACE.record(
        run_id=run_id,
        source=source,
        incoming_seq=incoming_seq,
        kept_seq=kept_seq,
        incoming_spend=incoming_spend,
        kept_spend=kept_spend,
        authority=authority,
        decision=decision,
        reason=reason,
        ts=ts,
    )


def get_reconcile_merge_trace(*, run_id: str | None = None) -> tuple[MergeDecisionRecord, ...]:
    return _RECONCILE_MERGE_TRACE.snapshot(run_id=run_id)


def clear_reconcile_merge_trace(*, run_id: str | None = None) -> None:
    _RECONCILE_MERGE_TRACE.clear(run_id=run_id)


def _parse_iso_epoch(raw: object) -> tuple[str | None, float | None]:
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    text = raw.strip()
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return text, None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return text, dt.timestamp()


def _parse_money(raw: object) -> float | None:
    if not isinstance(raw, Mapping):
        return None
    if "amount" in raw:
        inner = raw.get("amount")
        if isinstance(inner, Mapping):
            return _parse_money(inner)
        return optional_finite_float(inner, field_name="spend.amount")
    if isinstance(raw.get("total"), Mapping):
        return _parse_money(raw["total"])
    return None


def _short_utc_time(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if "T" in text:
        tail = text.split("T", 1)[1]
        hms = tail[:8]
        return f"{hms}Z" if len(hms) == 8 else tail[:12]
    return text[:12]


@dataclass(frozen=True, slots=True)
class SpendAuthoritySnapshot:
    """Independent freshness/revision watermarks for charge, guard usage, and allocation usage."""

    provisional_charge_usd: float | None = None
    charge_final: bool = False
    charge_revision: int | None = None
    charge_supersedes: bool = False
    charge_observed_at: str | None = None
    charge_observed_epoch_s: float | None = None
    guard_used_usd: float | None = None
    guard_reserved_usd: float | None = None
    guard_in_doubt_usd: float | None = None
    guard_revision: int | None = None
    guard_observed_at: str | None = None
    guard_observed_epoch_s: float | None = None
    allocation_sequence: int | None = None
    allocation_final: bool = False
    allocation_settled_as_of: str | None = None
    allocation_settled_epoch_s: float | None = None


@dataclass(frozen=True, slots=True)
class EffectiveSpendProjection:
    """Shared effective spend projection consumed by both Preview and Run Activity."""

    limit: LimitProgress
    provisional_charge_usd: float | None = None
    charge_final: bool = False
    charge_observed_at: str | None = None
    guard_used_usd: float | None = None
    guard_observed_at: str | None = None

    @property
    def has_separate_guard_usage(self) -> bool:
        if self.guard_used_usd is None or self.provisional_charge_usd is None:
            return False
        return abs(self.guard_used_usd - self.provisional_charge_usd) >= 1e-6 or bool(
            self.guard_observed_at or self.charge_observed_at
        )


def extract_spend_authority(
    snap: Mapping[str, Any],
    limits: Mapping[str, Any] | None = None,
    allocation: Mapping[str, Any] | None = None,
) -> SpendAuthoritySnapshot:
    """Extract independent charge, guard-usage, and allocation watermarks from a raw bundle."""
    snap_charge = snap.get("charge") if isinstance(snap.get("charge"), Mapping) else None
    limits_charge = (
        limits.get("charge")
        if isinstance(limits, Mapping) and isinstance(limits.get("charge"), Mapping)
        else None
    )

    snap_amt = _parse_money(snap_charge)
    lim_amt = _parse_money(limits_charge)
    snap_final = bool(
        (isinstance(snap_charge, Mapping) and snap_charge.get("final") is True)
        or snap.get("accounting_final") is True
    )
    lim_final = bool(isinstance(limits_charge, Mapping) and limits_charge.get("final") is True)
    charge_final = snap_final or lim_final

    charge_rev: int | None = None
    charge_supersedes = False
    for candidate in (snap_charge, limits_charge, snap):
        if not isinstance(candidate, Mapping):
            continue
        for rev_key in ("accounting_revision", "billing_revision", "charge_revision", "revision"):
            if candidate is snap and rev_key == "revision":
                continue
            rev_val = optional_non_negative_int(candidate.get(rev_key), field_name=f"charge.{rev_key}")
            if rev_val is not None:
                charge_rev = max(charge_rev, rev_val) if charge_rev is not None else rev_val
        if (
            candidate.get("correction") is True
            or candidate.get("supersedes_revision") is not None
            or candidate.get("authoritative_correction") is True
        ):
            charge_supersedes = True

    if snap_final and snap_amt is not None:
        provisional_charge = snap_amt
    elif lim_final and lim_amt is not None:
        provisional_charge = lim_amt
    elif snap_amt is not None and lim_amt is not None:
        provisional_charge = max(snap_amt, lim_amt)
    else:
        provisional_charge = snap_amt if snap_amt is not None else lim_amt

    raw_charge_ts = None
    for candidate in (snap_charge, limits_charge):
        if isinstance(candidate, Mapping):
            raw_charge_ts = (
                candidate.get("settled_as_of")
                or candidate.get("as_of")
                or candidate.get("updated_at")
                or candidate.get("observed_at")
            )
            if raw_charge_ts:
                break
    charge_at, charge_epoch = _parse_iso_epoch(raw_charge_ts)

    guard_used: float | None = None
    guard_reserved: float | None = None
    guard_in_doubt: float | None = None
    guard_rev: int | None = None
    guard_at: str | None = None
    guard_epoch: float | None = None
    if isinstance(limits, Mapping):
        guard_rev = optional_non_negative_int(limits.get("revision"), field_name="limits.revision")
        freshness = limits.get("freshness") if isinstance(limits.get("freshness"), Mapping) else {}
        guard_at, guard_epoch = _parse_iso_epoch(
            limits.get("observed_at")
            or limits.get("updated_at")
            or limits.get("as_of")
            or freshness.get("observed_at")
        )
        for dim in limits.get("primary") or ():
            if not isinstance(dim, Mapping):
                continue
            dim_name = str(dim.get("dimension") or "").strip()
            dim_scope = str(dim.get("scope") or "").strip()
            dim_state = str(dim.get("state") or "").strip().lower()
            if dim_name in {"maximum_charge", "spend_micros"} and dim_scope in {"", "run"}:
                unit = str(dim.get("unit") or "").strip().lower()
                scale = 1.0 if unit == "usd" else 1_000_000.0
                if dim_state != "unavailable":
                    used_val = optional_finite_float(dim.get("used"), field_name=f"{dim_name}.used")
                    if used_val is not None and used_val >= 0:
                        guard_used = used_val / scale
                    res_val = optional_finite_float(dim.get("reserved"), field_name=f"{dim_name}.reserved")
                    if res_val is not None and res_val >= 0:
                        guard_reserved = res_val / scale
                    unk_val = optional_finite_float(
                        dim.get("unknown_reserved"), field_name=f"{dim_name}.unknown_reserved"
                    )
                    if unk_val is not None and unk_val >= 0:
                        guard_in_doubt = unk_val / scale
                    dim_at, dim_epoch = _parse_iso_epoch(dim.get("observed_at") or dim.get("as_of"))
                    if dim_at is not None:
                        guard_at, guard_epoch = dim_at, dim_epoch
                break
    if guard_rev is None:
        guard_rev = optional_non_negative_int(snap.get("limits_revision"), field_name="run.limits_revision")

    alloc_seq: int | None = None
    alloc_final = False
    alloc_as_of: str | None = None
    alloc_epoch: float | None = None
    if isinstance(allocation, Mapping):
        alloc_final = allocation.get("final") is True
        rt_inf = allocation.get("runtime_inference")
        if isinstance(rt_inf, Mapping):
            alloc_seq = optional_non_negative_int(
                rt_inf.get("sequence"), field_name="allocation.runtime_inference.sequence"
            )
        alloc_as_of, alloc_epoch = _parse_iso_epoch(
            allocation.get("settled_as_of") or allocation.get("as_of") or allocation.get("observed_at")
        )

    return SpendAuthoritySnapshot(
        provisional_charge_usd=provisional_charge,
        charge_final=charge_final,
        charge_revision=charge_rev,
        charge_supersedes=charge_supersedes,
        charge_observed_at=charge_at,
        charge_observed_epoch_s=charge_epoch,
        guard_used_usd=guard_used,
        guard_reserved_usd=guard_reserved,
        guard_in_doubt_usd=guard_in_doubt,
        guard_revision=guard_rev,
        guard_observed_at=guard_at,
        guard_observed_epoch_s=guard_epoch,
        allocation_sequence=alloc_seq,
        allocation_final=alloc_final,
        allocation_settled_as_of=alloc_as_of,
        allocation_settled_epoch_s=alloc_epoch,
    )


def _prefer_incoming_charge(
    current: SpendAuthoritySnapshot,
    incoming: SpendAuthoritySnapshot,
) -> bool:
    if incoming.provisional_charge_usd is None:
        return False
    if current.provisional_charge_usd is None:
        return True
    if current.charge_final and not incoming.charge_final:
        return False
    if incoming.charge_final and not current.charge_final:
        return True
    if current.charge_revision is not None and incoming.charge_revision is not None:
        if incoming.charge_revision > current.charge_revision:
            return True
        if incoming.charge_revision < current.charge_revision:
            return False
        if incoming.charge_supersedes and (
            current.charge_observed_epoch_s is None
            or incoming.charge_observed_epoch_s is None
            or incoming.charge_observed_epoch_s >= current.charge_observed_epoch_s
        ):
            return True
        return incoming.provisional_charge_usd >= current.provisional_charge_usd
    if incoming.charge_revision is not None and current.charge_revision is None and (
        incoming.charge_supersedes or (incoming.charge_final and incoming.charge_revision > 0)
    ):
        return True
    if (
        current.charge_observed_epoch_s is not None
        and incoming.charge_observed_epoch_s is not None
    ):
        if incoming.charge_observed_epoch_s < current.charge_observed_epoch_s:
            return False
        if incoming.charge_observed_epoch_s > current.charge_observed_epoch_s and incoming.charge_supersedes:
            return True
    if incoming.charge_supersedes and incoming.charge_final:
        return True
    return incoming.provisional_charge_usd >= current.provisional_charge_usd


def _prefer_incoming_guard(
    current: SpendAuthoritySnapshot,
    incoming: SpendAuthoritySnapshot,
) -> bool:
    if incoming.guard_used_usd is None:
        return False
    if current.guard_used_usd is None:
        return True
    if current.charge_final and not incoming.charge_final:
        return False
    if incoming.charge_final and not current.charge_final:
        return True
    if current.guard_revision is not None and incoming.guard_revision is not None:
        if incoming.guard_revision < current.guard_revision:
            return False
        if incoming.guard_revision > current.guard_revision:
            return bool(incoming.guard_used_usd >= current.guard_used_usd or incoming.charge_supersedes)
    if (
        current.guard_observed_epoch_s is not None
        and incoming.guard_observed_epoch_s is not None
        and incoming.guard_observed_epoch_s < current.guard_observed_epoch_s
    ):
        return False
    if incoming.charge_supersedes and incoming.charge_revision is not None and (
        current.charge_revision is None or incoming.charge_revision > current.charge_revision
    ):
        return True
    return incoming.guard_used_usd >= current.guard_used_usd


def _prefer_incoming_allocation(
    current: SpendAuthoritySnapshot,
    incoming: SpendAuthoritySnapshot,
) -> bool:
    if current.allocation_final and not incoming.allocation_final:
        return False
    if incoming.allocation_final and not current.allocation_final:
        return True
    if current.allocation_sequence is not None and incoming.allocation_sequence is not None:
        if incoming.allocation_sequence < current.allocation_sequence:
            return False
        if incoming.allocation_sequence > current.allocation_sequence:
            return True
    if (
        current.allocation_settled_epoch_s is not None
        and incoming.allocation_settled_epoch_s is not None
        and incoming.allocation_settled_epoch_s < current.allocation_settled_epoch_s
    ):
        return False
    return not (current.allocation_sequence is not None and incoming.allocation_sequence is None)


def reconcile_spend_authority(
    current: SpendAuthoritySnapshot | None,
    incoming: SpendAuthoritySnapshot | None,
) -> tuple[SpendAuthoritySnapshot | None, bool, bool, bool]:
    """Reconcile spend authorities independently.

    Returns `(merged, keep_current_charge, keep_current_guard, keep_current_allocation)`.
    """
    if current is None:
        return incoming, False, False, False
    if incoming is None:
        return current, True, True, True

    use_inc_charge = _prefer_incoming_charge(current, incoming)
    use_inc_guard = _prefer_incoming_guard(current, incoming)
    use_inc_alloc = _prefer_incoming_allocation(current, incoming)

    merged = SpendAuthoritySnapshot(
        provisional_charge_usd=(
            incoming.provisional_charge_usd if use_inc_charge else current.provisional_charge_usd
        ),
        charge_final=incoming.charge_final if use_inc_charge else current.charge_final,
        charge_revision=incoming.charge_revision if use_inc_charge else current.charge_revision,
        charge_supersedes=incoming.charge_supersedes if use_inc_charge else current.charge_supersedes,
        charge_observed_at=(
            incoming.charge_observed_at if use_inc_charge else current.charge_observed_at
        ),
        charge_observed_epoch_s=(
            incoming.charge_observed_epoch_s if use_inc_charge else current.charge_observed_epoch_s
        ),
        guard_used_usd=incoming.guard_used_usd if use_inc_guard else current.guard_used_usd,
        guard_reserved_usd=(
            incoming.guard_reserved_usd
            if (use_inc_guard and incoming.guard_reserved_usd is not None)
            else current.guard_reserved_usd
        ),
        guard_in_doubt_usd=(
            incoming.guard_in_doubt_usd
            if (use_inc_guard and incoming.guard_in_doubt_usd is not None)
            else current.guard_in_doubt_usd
        ),
        guard_revision=incoming.guard_revision if use_inc_guard else current.guard_revision,
        guard_observed_at=incoming.guard_observed_at if use_inc_guard else current.guard_observed_at,
        guard_observed_epoch_s=(
            incoming.guard_observed_epoch_s if use_inc_guard else current.guard_observed_epoch_s
        ),
        allocation_sequence=(
            incoming.allocation_sequence if use_inc_alloc else current.allocation_sequence
        ),
        allocation_final=incoming.allocation_final if use_inc_alloc else current.allocation_final,
        allocation_settled_as_of=(
            incoming.allocation_settled_as_of if use_inc_alloc else current.allocation_settled_as_of
        ),
        allocation_settled_epoch_s=(
            incoming.allocation_settled_epoch_s
            if use_inc_alloc
            else current.allocation_settled_epoch_s
        ),
    )
    return merged, (not use_inc_charge), (not use_inc_guard), (not use_inc_alloc)


def project_effective_spend(
    obs: RunObservation,
    recorded: LimitProgress | None = None,
) -> EffectiveSpendProjection:
    """Single authoritative effective-spend projection shared by Preview and Run Activity."""
    from .tui_model import LimitProgress

    if recorded is None:
        recorded = next((lim for lim in obs.limits if lim.dimension is LimitDimension.SPEND), None)
    auth = obs.budget.spend_authority
    cap = obs.budget.cap_usd if obs.budget.cap_usd is not None else (recorded.cap if recorded else None)
    provisional_charge = (
        auth.provisional_charge_usd
        if auth is not None and auth.provisional_charge_usd is not None
        else obs.budget.spent_usd
    )
    guard_used = (
        auth.guard_used_usd
        if auth is not None and auth.guard_used_usd is not None
        else (
            obs.budget.guard_used_usd
            if obs.budget.guard_used_usd is not None
            else (recorded.used if recorded is not None else None)
        )
    )
    raw_status = obs.raw_status if isinstance(obs.raw_status, Mapping) else {}
    charge = raw_status.get("charge")
    accounting_final = raw_status.get("accounting_final")
    charge_final = bool(
        (auth is not None and auth.charge_final)
        or accounting_final is True
        or (isinstance(charge, Mapping) and charge.get("final") is True)
    )

    if charge_final and provisional_charge is not None:
        used: float | None = provisional_charge
    elif charge_final and obs.summary.spent_usd is not None:
        used = obs.summary.spent_usd
    elif charge_final and guard_used is not None and (recorded is None or recorded.state != "unavailable"):
        used = guard_used
    elif provisional_charge is not None and guard_used is not None:
        used = max(provisional_charge, guard_used)
    elif provisional_charge is not None:
        used = provisional_charge
    elif obs.budget.spent_usd is not None:
        used = obs.budget.spent_usd
    elif guard_used is not None and guard_used > 0:
        used = guard_used
    else:
        used = None

    state = recorded.state if recorded else "ok"
    if used is None and state == "lower_bound":
        state = "unavailable"
    unfinalized = (not charge_final) and (
        accounting_final is False
        or (isinstance(charge, Mapping) and charge.get("final") is False)
        or (auth is not None and not auth.charge_final and isinstance(charge, Mapping))
    )
    if charge_final:
        if state in {"lower_bound", "estimated"} or (state == "unavailable" and used is not None):
            reached = used is not None and cap is not None and cap > 0 and used >= cap
            state = "reached" if reached else "measured"
    elif obs.summary.state.is_terminal and used is not None and (state == "lower_bound" or unfinalized):
        state = "lower_bound"
    elif not obs.summary.state.is_terminal and state != "reached":
        used, estimated = estimate_run_spend(
            used,
            (
                (
                    slot.slot_tag,
                    float(slot.cost_usd)
                    if not isinstance(slot.cost_usd, bool)
                    and isinstance(slot.cost_usd, (int, float))
                    and math.isfinite(float(slot.cost_usd))
                    else None,
                )
                for slot in obs.live_slots
            ),
        )
        if estimated:
            state = "estimated"
    return EffectiveSpendProjection(
        limit=LimitProgress(LimitDimension.SPEND, used=used, cap=cap, state=state),
        provisional_charge_usd=provisional_charge,
        charge_final=charge_final,
        charge_observed_at=auth.charge_observed_at if auth is not None else None,
        guard_used_usd=guard_used,
        guard_observed_at=auth.guard_observed_at if auth is not None else None,
    )


def format_spend_authority_detail(proj: EffectiveSpendProjection) -> str | None:
    """Format separate labels and timestamps for provisional cumulative charge vs guard usage."""
    parts: list[str] = []
    if proj.provisional_charge_usd is not None:
        tag = "final" if proj.charge_final else "provisional"
        ts = _short_utc_time(proj.charge_observed_at)
        ts_part = f" {ts}" if ts else ""
        parts.append(f"Charge {format_optional_usd(proj.provisional_charge_usd)} ({tag}{ts_part})")
    if proj.guard_used_usd is not None:
        ts = _short_utc_time(proj.guard_observed_at)
        ts_part = f" ({ts})" if ts else ""
        parts.append(f"Guard {format_optional_usd(proj.guard_used_usd)}{ts_part}")
    if len(parts) < 2 and not (proj.charge_observed_at or proj.guard_observed_at):
        return None
    return " · ".join(parts) if parts else None
