"""Per-actor allocation usage coverage, authority, receipt deduplication, and scoped token rates.

Pure projection helpers (zero I/O) enforcing SynthStyle `missing_measurement_is_never_zero`:
- Preserves explicit `usage_authority`, `usage_coverage`, and `settled_as_of`.
- Marks zero committed calls on an active actor as lagging/partial rather than authoritative 0.
- Deduplicates explicit receipt rows by receipt/call ID across attempts and replacements.
- Computes token rates only when coverage is `known`, `calls > 0`, and interval/scope match.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Optional

from .tui_model_parse import (
    format_optional_usd,
    optional_finite_float,
    optional_non_negative_int,
)

if TYPE_CHECKING:
    from .tui_model import SandboxSnapshot, WorkerSnapshot

__all__ = [
    "ActorUsageSnapshot",
    "UsageAuthority",
    "UsageCoverage",
    "extract_actor_usage_from_synth_v1",
    "format_actor_usage_line",
    "parse_usage_authority",
    "parse_usage_coverage",
]


class UsageAuthority(StrEnum):
    SETTLED = "settled"
    PROVISIONAL_INGESTED = "provisional_ingested"
    UNKNOWN = "unknown"


class UsageCoverage(StrEnum):
    KNOWN = "known"
    LAGGING_IN_FLIGHT = "lagging_in_flight"
    PARTIAL = "partial"
    UNMEASURED = "unmeasured"
    UNKNOWN = "unknown"


_AUTHORITY_ALIASES: Mapping[str, UsageAuthority] = {
    "settled": UsageAuthority.SETTLED,
    "final": UsageAuthority.SETTLED,
    "settled_gateway": UsageAuthority.SETTLED,
    "provisional_ingested": UsageAuthority.PROVISIONAL_INGESTED,
    "provisional": UsageAuthority.PROVISIONAL_INGESTED,
    "ingested": UsageAuthority.PROVISIONAL_INGESTED,
    "committed_receipts": UsageAuthority.PROVISIONAL_INGESTED,
    "unknown": UsageAuthority.UNKNOWN,
}

_COVERAGE_ALIASES: Mapping[str, UsageCoverage] = {
    "known": UsageCoverage.KNOWN,
    "complete": UsageCoverage.KNOWN,
    "settled": UsageCoverage.KNOWN,
    "lagging_in_flight": UsageCoverage.LAGGING_IN_FLIGHT,
    "lagging": UsageCoverage.LAGGING_IN_FLIGHT,
    "in_flight": UsageCoverage.LAGGING_IN_FLIGHT,
    "partial": UsageCoverage.PARTIAL,
    "unmeasured": UsageCoverage.UNMEASURED,
    "not_metered": UsageCoverage.UNMEASURED,
    "unavailable": UsageCoverage.UNMEASURED,
    "unknown": UsageCoverage.UNKNOWN,
}


def parse_usage_authority(raw: object) -> Optional[UsageAuthority]:
    if isinstance(raw, UsageAuthority):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _AUTHORITY_ALIASES.get(raw.strip().lower(), UsageAuthority.UNKNOWN)


def parse_usage_coverage(raw: object) -> Optional[UsageCoverage]:
    if isinstance(raw, UsageCoverage):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    return _COVERAGE_ALIASES.get(raw.strip().lower(), UsageCoverage.UNKNOWN)


def _parse_iso_epoch(raw: object) -> tuple[Optional[str], Optional[float]]:
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    text = raw.strip()
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return text, None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return text, dt.timestamp()


def _parse_money(raw: object) -> Optional[float]:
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


def _short_utc_time(raw: Optional[str]) -> Optional[str]:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if "T" in text:
        tail = text.split("T", 1)[1]
        hms = tail[:8]
        return f"{hms}Z" if len(hms) == 8 else tail[:12]
    return text[:12]


@dataclass(frozen=True, slots=True)
class ActorUsageSnapshot:
    """Per-actor allocation usage with explicit authority, coverage, freshness, and scoped rate."""

    actor_id: str
    role: str
    model: str = ""
    effort: Optional[str] = None
    calls: Optional[int] = None
    failed_calls: Optional[int] = None
    input_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    charge_usd: Optional[float] = None
    usage_authority: UsageAuthority = UsageAuthority.UNKNOWN
    usage_coverage: UsageCoverage = UsageCoverage.UNKNOWN
    settled_as_of: Optional[str] = None
    model_time_ms: Optional[float] = None
    interval_seconds: Optional[float] = None
    token_scope: Optional[str] = None
    token_rate_tps: Optional[float] = None
    replacements: int = 0
    attempts: int = 0
    active: bool = False


def _dedupe_receipt_usage(
    usage: Mapping[str, Any],
    attempts_raw: object,
) -> tuple[
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[int],
    Optional[float],
    Optional[float],
    int,
]:
    """Extract usage totals, deduplicating explicit receipt rows when supplied."""
    receipt_rows: list[Mapping[str, Any]] = []
    raw_receipts = usage.get("receipts")
    if isinstance(raw_receipts, list):
        receipt_rows.extend(r for r in raw_receipts if isinstance(r, Mapping))
    attempt_count = 0
    if isinstance(attempts_raw, list):
        attempt_count = sum(1 for item in attempts_raw if isinstance(item, Mapping))
        for item in attempts_raw:
            if isinstance(item, Mapping) and isinstance(item.get("receipts"), list):
                receipt_rows.extend(r for r in item["receipts"] if isinstance(r, Mapping))

    if receipt_rows:
        seen_ids: set[str] = set()
        deduped: list[Mapping[str, Any]] = []
        for idx, row in enumerate(receipt_rows):
            rid = str(row.get("receipt_id") or row.get("call_id") or row.get("id") or "").strip()
            key = rid if rid else f"anon:{idx}"
            if rid and key in seen_ids:
                continue
            seen_ids.add(key)
            deduped.append(row)
        calls = len(deduped)
        failed = sum(
            1
            for r in deduped
            if r.get("failed") is True or str(r.get("status") or "").lower() == "failed"
        )
        inp = sum(
            optional_non_negative_int(r.get("input_tokens"), field_name="receipt.input_tokens") or 0
            for r in deduped
        )
        cached = sum(
            optional_non_negative_int(
                r.get("cached_input_tokens")
                if r.get("cached_input_tokens") is not None
                else r.get("cached_tokens"),
                field_name="receipt.cached_tokens",
            )
            or 0
            for r in deduped
        )
        out = sum(
            optional_non_negative_int(r.get("output_tokens"), field_name="receipt.output_tokens") or 0
            for r in deduped
        )
        reasoning = sum(
            optional_non_negative_int(
                r.get("reasoning_tokens"), field_name="receipt.reasoning_tokens"
            )
            or 0
            for r in deduped
        )
        model_ms_vals = [
            optional_finite_float(r.get("model_time_ms"), field_name="receipt.model_time_ms")
            for r in deduped
        ]
        model_ms = (
            sum(v for v in model_ms_vals if v is not None and v >= 0)
            if any(v is not None for v in model_ms_vals)
            else None
        )
        charge_vals = [
            _parse_money(r.get("charge"))
            if isinstance(r.get("charge"), Mapping)
            else optional_finite_float(r.get("cost_usd"), field_name="receipt.cost_usd")
            for r in deduped
        ]
        charge = (
            sum(v for v in charge_vals if v is not None and v >= 0)
            if any(v is not None for v in charge_vals)
            else None
        )
        return (
            calls,
            failed,
            inp,
            cached,
            out,
            reasoning,
            charge,
            model_ms,
            max(attempt_count, 1 if calls > 0 else 0),
        )

    calls = optional_non_negative_int(usage.get("calls"), field_name="allocation.usage.calls")
    failed = optional_non_negative_int(
        usage.get("failed_calls"), field_name="allocation.usage.failed_calls"
    )
    inp = optional_non_negative_int(
        usage.get("input_tokens"), field_name="allocation.usage.input_tokens"
    )
    cached = optional_non_negative_int(
        usage.get("cached_input_tokens")
        if usage.get("cached_input_tokens") is not None
        else usage.get("cached_tokens"),
        field_name="allocation.usage.cached_input_tokens",
    )
    out = optional_non_negative_int(
        usage.get("output_tokens"), field_name="allocation.usage.output_tokens"
    )
    reasoning = optional_non_negative_int(
        usage.get("reasoning_tokens"), field_name="allocation.usage.reasoning_tokens"
    )
    charge = (
        _parse_money(usage.get("charge"))
        if isinstance(usage.get("charge"), Mapping)
        else optional_finite_float(usage.get("cost_usd"), field_name="allocation.usage.cost_usd")
    )
    model_ms = optional_finite_float(
        usage.get("model_time_ms"), field_name="allocation.usage.model_time_ms"
    )
    return calls, failed, inp, cached, out, reasoning, charge, model_ms, attempt_count


def _compute_scoped_token_rate(
    *,
    coverage: UsageCoverage,
    calls: Optional[int],
    output_tokens: Optional[int],
    input_tokens: Optional[int],
    cached_tokens: Optional[int],
    total_tokens: Optional[int],
    model_time_ms: Optional[float],
    usage_interval: Optional[Mapping[str, Any]],
) -> tuple[Optional[float], Optional[float], Optional[str]]:
    """Compute token rate ONLY when coverage is `known`, `calls > 0`, and interval/scope are consistent."""
    if coverage is not UsageCoverage.KNOWN or calls is None or calls <= 0:
        return None, None, None

    if isinstance(usage_interval, Mapping):
        raw_scope = str(usage_interval.get("token_scope") or "").strip().lower()
        scope = raw_scope or "output"
        interval_ms = optional_finite_float(
            usage_interval.get("model_time_ms"), field_name="usage_interval.model_time_ms"
        )
        interval_s: Optional[float] = None
        if interval_ms is not None and interval_ms > 0:
            interval_s = interval_ms / 1000.0
        elif scope != "input_includes_cached_output_includes_reasoning":
            _, first_ep = _parse_iso_epoch(usage_interval.get("first_observed_at"))
            _, last_ep = _parse_iso_epoch(usage_interval.get("last_observed_at"))
            if first_ep is not None and last_ep is not None and last_ep > first_ep:
                interval_s = last_ep - first_ep
        if interval_s is None or interval_s <= 0:
            norm_on_missing = (
                "output" if scope == "input_includes_cached_output_includes_reasoning" else scope
            )
            return None, None, norm_on_missing

        if scope in {
            "output",
            "output_tokens",
            "completion",
            "input_includes_cached_output_includes_reasoning",
        }:
            numerator = output_tokens
            norm_scope = "output"
        elif scope in {"total", "total_tokens"}:
            numerator = total_tokens
            norm_scope = "total"
        elif scope in {"uncached", "uncached_tokens"}:
            if input_tokens is not None:
                numerator = max(0, input_tokens - (cached_tokens or 0)) + (output_tokens or 0)
            else:
                numerator = None
            norm_scope = "uncached"
        else:
            return None, None, None

        if numerator is None or numerator <= 0:
            return None, interval_s, norm_scope
        return round(numerator / interval_s, 1), interval_s, norm_scope

    if output_tokens is not None and output_tokens > 0 and model_time_ms is not None and model_time_ms > 0:
        interval_s = model_time_ms / 1000.0
        return round(output_tokens / interval_s, 1), interval_s, "output"
    return None, None, None


def extract_actor_usage_from_synth_v1(
    allocation: Optional[Mapping[str, Any]],
    *,
    workers: Sequence[WorkerSnapshot] = (),
    sandboxes: Sequence[SandboxSnapshot] = (),
    limits: Optional[Mapping[str, Any]] = None,
) -> tuple[ActorUsageSnapshot, ...]:
    """Project `/allocation` actor usage with explicit authority, coverage, and scoped token rates."""
    if not isinstance(allocation, Mapping) or not isinstance(allocation.get("actors"), list):
        return ()

    alloc_final = allocation.get("final") is True
    top_authority = parse_usage_authority(allocation.get("usage_authority"))
    top_coverage = parse_usage_coverage(allocation.get("usage_coverage"))
    top_as_of, _ = _parse_iso_epoch(allocation.get("settled_as_of") or allocation.get("as_of"))

    active_actors: set[str] = set()
    for w in workers:
        if w.state.is_active:
            active_actors.add(w.worker_id)
            if "/" in w.worker_id:
                active_actors.add(w.worker_id.split("/", 1)[0])
    for sb in sandboxes:
        if not sb.state.is_terminal:
            if sb.actor_id:
                active_actors.add(sb.actor_id)
            for aid in sb.actor_ids:
                active_actors.add(aid)
    if isinstance(limits, Mapping) and isinstance(limits.get("actors"), list):
        for lim_actor in limits["actors"]:
            if not isinstance(lim_actor, Mapping):
                continue
            state_str = str(lim_actor.get("state") or "").strip().lower()
            if state_str in {"active", "running", "starting", "pending", "draining"}:
                aid = str(lim_actor.get("actor_id") or "").strip()
                if aid:
                    active_actors.add(aid)

    result: list[ActorUsageSnapshot] = []
    for raw_actor in allocation["actors"]:
        if not isinstance(raw_actor, Mapping):
            continue
        actor_id = str(raw_actor.get("actor_id") or "").strip()
        if not actor_id:
            continue
        role = str(raw_actor.get("role") or "worker").strip() or "worker"
        inf_assign = (
            raw_actor.get("inference_assignment")
            if isinstance(raw_actor.get("inference_assignment"), Mapping)
            else {}
        )
        launch = raw_actor.get("launch") if isinstance(raw_actor.get("launch"), Mapping) else {}
        launch_inf = launch.get("inference") if isinstance(launch.get("inference"), Mapping) else {}
        model = str(
            inf_assign.get("model")
            or launch_inf.get("profile_id")
            or inf_assign.get("profile_id")
            or ""
        ).strip()
        effort = str(inf_assign.get("effort") or "").strip() or None
        replacements = (
            optional_non_negative_int(raw_actor.get("replacements"), field_name="actor.replacements")
            or 0
        )
        placements = (
            raw_actor.get("placements") if isinstance(raw_actor.get("placements"), list) else []
        )
        usage = raw_actor.get("usage") if isinstance(raw_actor.get("usage"), Mapping) else {}
        usage_interval = (
            raw_actor.get("usage_interval")
            if isinstance(raw_actor.get("usage_interval"), Mapping)
            else (
                usage.get("usage_interval")
                if isinstance(usage.get("usage_interval"), Mapping)
                else None
            )
        )

        calls, failed_calls, inp, cached, out, reasoning, charge_usd, model_ms, attempt_count = (
            _dedupe_receipt_usage(usage, raw_actor.get("attempts"))
        )
        if attempt_count == 0 and placements:
            attempt_count = len(placements)
        total_tokens = optional_non_negative_int(
            usage.get("total_tokens"), field_name="allocation.usage.total_tokens"
        )
        if total_tokens is None and (inp is not None or out is not None):
            total_tokens = (inp or 0) + (out or 0)

        is_active = actor_id in active_actors
        explicit_auth = (
            parse_usage_authority(raw_actor.get("usage_authority"))
            or parse_usage_authority(usage.get("usage_authority"))
            or top_authority
        )
        explicit_cov = (
            parse_usage_coverage(raw_actor.get("usage_coverage"))
            or parse_usage_coverage(usage.get("usage_coverage"))
            or top_coverage
        )
        actor_as_of, _ = _parse_iso_epoch(
            raw_actor.get("settled_as_of") or usage.get("settled_as_of") or top_as_of
        )

        if explicit_auth is not None:
            authority = explicit_auth
        elif alloc_final:
            authority = UsageAuthority.SETTLED
        elif calls is not None and calls > 0:
            authority = UsageAuthority.PROVISIONAL_INGESTED
        else:
            authority = UsageAuthority.UNKNOWN

        if explicit_cov is not None:
            coverage = explicit_cov
        elif alloc_final:
            coverage = UsageCoverage.KNOWN
        elif is_active and (calls is None or calls == 0):
            coverage = UsageCoverage.LAGGING_IN_FLIGHT
        elif calls is not None and calls > 0:
            coverage = UsageCoverage.KNOWN
        elif placements or replacements > 0:
            coverage = UsageCoverage.PARTIAL
        else:
            coverage = UsageCoverage.UNKNOWN

        rate_tps, interval_s, scope = _compute_scoped_token_rate(
            coverage=coverage,
            calls=calls,
            output_tokens=out,
            input_tokens=inp,
            cached_tokens=cached,
            total_tokens=total_tokens,
            model_time_ms=model_ms,
            usage_interval=usage_interval,
        )
        result.append(
            ActorUsageSnapshot(
                actor_id=actor_id,
                role=role,
                model=model,
                effort=effort,
                calls=calls,
                failed_calls=failed_calls,
                input_tokens=inp,
                cached_input_tokens=cached,
                output_tokens=out,
                reasoning_tokens=reasoning,
                total_tokens=total_tokens,
                charge_usd=charge_usd,
                usage_authority=authority,
                usage_coverage=coverage,
                settled_as_of=actor_as_of,
                model_time_ms=model_ms,
                interval_seconds=interval_s,
                token_scope=scope,
                token_rate_tps=rate_tps,
                replacements=replacements,
                attempts=attempt_count,
                active=is_active,
            )
        )
    return tuple(result)


def format_actor_usage_line(actor: ActorUsageSnapshot) -> str:
    """Format one actor's usage row with explicit authority/coverage and scoped token rate."""
    parts: list[str] = [actor.actor_id, actor.role]
    as_of = _short_utc_time(actor.settled_as_of)

    if actor.usage_coverage is UsageCoverage.UNMEASURED:
        parts.append("usage unmeasured")
    elif actor.usage_coverage is UsageCoverage.UNKNOWN and (actor.calls is None or actor.calls == 0):
        parts.append("usage coverage unknown")
    elif actor.usage_coverage in {UsageCoverage.LAGGING_IN_FLIGHT, UsageCoverage.PARTIAL} and (
        actor.calls is None or actor.calls == 0
    ):
        label = "lagging" if actor.usage_coverage is UsageCoverage.LAGGING_IN_FLIGHT else "partial"
        parts.append(f"0 committed calls ({label} · receipts pending)")
    else:
        auth_tag = (
            "settled"
            if actor.usage_authority is UsageAuthority.SETTLED
            else ("committed" if actor.usage_authority is UsageAuthority.PROVISIONAL_INGESTED else "")
        )
        call_label = (
            f"{actor.calls:,} {auth_tag} calls".replace("  ", " ")
            if actor.calls is not None
            else "calls —"
        )
        if actor.usage_coverage in {UsageCoverage.LAGGING_IN_FLIGHT, UsageCoverage.PARTIAL}:
            call_label += f" ({actor.usage_coverage.value.replace('_', ' ')})"
        parts.append(call_label)
        if actor.total_tokens is not None:
            parts.append(f"{actor.total_tokens:,} tokens")
        if actor.token_rate_tps is not None and actor.token_scope:
            scope_short = "out" if actor.token_scope == "output" else actor.token_scope
            parts.append(f"{actor.token_rate_tps:.1f} {scope_short} tok/s")
        if actor.charge_usd is not None:
            parts.append(format_optional_usd(actor.charge_usd))

    if as_of:
        parts.append(f"as of {as_of}")
    if actor.replacements > 0:
        parts.append(f"{actor.replacements} repl")
    if actor.attempts > 1:
        parts.append(f"{actor.attempts} attempts")
    if actor.model:
        model_txt = f"{actor.model} {actor.effort}" if actor.effort else actor.model
        parts.append(model_txt)
    return " · ".join(parts)
