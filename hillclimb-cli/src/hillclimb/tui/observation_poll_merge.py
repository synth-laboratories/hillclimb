"""Reconcile polled readbacks against prior gateway authority."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..gateway_observation import (
    retain_newer_polled_metrics,
)
from ..tui_model import (
    RunLifecycleState,
    SandboxLifecycleState,
    parse_lifecycle_state,
    parse_sandbox_lifecycle_state,
)
from .stream_protocol import (
    parse_iso_timestamp_epoch_s,
)
from .stream_reconcile import (
    _sandbox_state_rank,
)
from .stream_reconcile import (
    is_wire_billing_supersession as _is_wire_billing_supersession,
)
from .stream_reconcile import (
    is_wire_charge_final as _is_wire_charge_final,
)
from .stream_reconcile import (
    parse_wire_money_amount as _parse_wire_money_amount,
)

__all__ = []


def _finite_non_negative(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    return val if math.isfinite(val) and val >= 0.0 else None


def _non_negative_int(raw: object) -> int | None:
    return raw if type(raw) is int and raw >= 0 else None


def _run_limits_revision(run: Mapping[str, Any]) -> int:
    rev = run.get("limits_revision")
    return rev if type(rev) is int and rev >= 0 else 0


def _retain_newer_charge_field(
    current_doc: Mapping[str, Any],
    previous_doc: Mapping[str, Any],
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
) -> dict[str, Any]:
    merged = dict(current_doc)
    if prev_charge_final and not curr_charge_final:
        if "charge" in previous_doc:
            merged["charge"] = previous_doc["charge"]
        if previous_doc.get("accounting_final") is True:
            merged["accounting_final"] = True
        return merged
    if not authoritative_billing and "charge" in previous_doc:
        prev_amount = _parse_wire_money_amount(previous_doc.get("charge"))
        curr_amount = _parse_wire_money_amount(current_doc.get("charge"))
        if prev_amount is not None and (
            curr_amount is None or curr_amount < prev_amount
        ):
            merged["charge"] = previous_doc["charge"]
    return merged


def _merge_limit_dimension_list(
    current_items: object,
    previous_items: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
    allow_wall_clamp: bool,
) -> object:
    if not isinstance(previous_items, list):
        return current_items
    if not isinstance(current_items, list):
        return list(previous_items)
    prev_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for item in previous_items:
        if isinstance(item, Mapping):
            dim = str(item.get("dimension") or "").strip()
            scope = str(item.get("scope") or "").strip()
            if dim:
                prev_by_key[(dim, scope)] = item
    merged: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for item in current_items:
        if not isinstance(item, Mapping):
            merged.append(item)
            continue
        dim = str(item.get("dimension") or "").strip()
        scope = str(item.get("scope") or "").strip()
        key = (dim, scope)
        prev = prev_by_key.get(key)
        seen.add(key)
        if prev is None:
            merged.append(dict(item))
            continue
        prev_used = _finite_non_negative(prev.get("used"))
        curr_used = _finite_non_negative(item.get("used"))
        is_spend = dim in {"spend_micros", "maximum_charge"}
        is_wall = dim in {"execution_ms", "wall_time_seconds"}
        if is_spend and prev_charge_final and not curr_charge_final:
            merged.append(dict(prev))
            continue
        if is_spend and authoritative_billing:
            merged.append(dict(item))
            continue
        if is_wall and allow_wall_clamp:
            merged.append(dict(item))
            continue
        if (
            not authoritative_billing
            and prev_used is not None
            and (curr_used is None or curr_used < prev_used)
        ):
            chosen = dict(item)
            chosen["used"] = prev["used"]
            for carry_key in ("reserved", "unknown_reserved", "remaining", "overshoot"):
                if carry_key in prev:
                    chosen[carry_key] = prev[carry_key]
            if prev.get("state") == "reached" or item.get("state") == "unavailable":
                chosen["state"] = prev.get("state")
            merged.append(chosen)
            continue
        merged.append(dict(item))
    for key, prev in prev_by_key.items():
        if key not in seen:
            merged.append(dict(prev))
    return merged


def _retain_newer_polled_limits(
    current_limits: object,
    previous_limits: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
    allow_wall_clamp: bool,
) -> object:
    if not isinstance(previous_limits, Mapping):
        return current_limits
    if not isinstance(current_limits, Mapping):
        return dict(previous_limits)
    prev_as_of = _non_negative_int(previous_limits.get("as_of_ms"))
    curr_as_of = _non_negative_int(current_limits.get("as_of_ms"))
    if (
        prev_as_of is not None
        and curr_as_of is not None
        and curr_as_of < prev_as_of
        and not authoritative_billing
        and not allow_wall_clamp
    ):
        return dict(previous_limits)
    merged = _retain_newer_charge_field(
        current_limits,
        previous_limits,
        authoritative_billing=authoritative_billing,
        prev_charge_final=prev_charge_final,
        curr_charge_final=curr_charge_final,
    )
    if (
        prev_as_of is not None
        and (curr_as_of is None or curr_as_of < prev_as_of)
        and not authoritative_billing
    ):
        merged["as_of_ms"] = prev_as_of
    for bucket in ("primary", "secondary"):
        if bucket in current_limits or bucket in previous_limits:
            merged[bucket] = _merge_limit_dimension_list(
                current_limits.get(bucket),
                previous_limits.get(bucket),
                authoritative_billing=authoritative_billing,
                prev_charge_final=prev_charge_final,
                curr_charge_final=curr_charge_final,
                allow_wall_clamp=allow_wall_clamp,
            )
    prev_actors = previous_limits.get("actors")
    curr_actors = current_limits.get("actors")
    if isinstance(prev_actors, list) and isinstance(curr_actors, list):
        prev_by_actor: dict[str, Mapping[str, Any]] = {}
        for actor in prev_actors:
            if isinstance(actor, Mapping):
                aid = str(
                    actor.get("actor_id") or actor.get("assignment") or ""
                ).strip()
                if aid:
                    prev_by_actor[aid] = actor
        merged_actors: list[Any] = []
        seen_actors: set[str] = set()
        for actor in curr_actors:
            if not isinstance(actor, Mapping):
                merged_actors.append(actor)
                continue
            aid = str(actor.get("actor_id") or actor.get("assignment") or "").strip()
            seen_actors.add(aid)
            prev_actor = prev_by_actor.get(aid)
            if prev_actor is None:
                merged_actors.append(dict(actor))
                continue
            actor_copy = dict(actor)
            actor_copy["limits"] = _merge_limit_dimension_list(
                actor.get("limits"),
                prev_actor.get("limits"),
                authoritative_billing=authoritative_billing,
                prev_charge_final=prev_charge_final,
                curr_charge_final=curr_charge_final,
                allow_wall_clamp=allow_wall_clamp,
            )
            merged_actors.append(actor_copy)
        for aid, prev_actor in prev_by_actor.items():
            if aid not in seen_actors:
                merged_actors.append(dict(prev_actor))
        merged["actors"] = merged_actors
    return merged


def _retain_newer_polled_allocation(
    current_alloc: object,
    previous_alloc: object,
    *,
    authoritative_billing: bool,
    prev_charge_final: bool,
    curr_charge_final: bool,
) -> object:
    if not isinstance(previous_alloc, Mapping):
        return current_alloc
    if not isinstance(current_alloc, Mapping):
        return dict(previous_alloc)
    if authoritative_billing:
        return dict(current_alloc)
    prev_actors = previous_alloc.get("actors")
    curr_actors = current_alloc.get("actors")
    if not isinstance(prev_actors, list):
        return dict(current_alloc)
    if not isinstance(curr_actors, list):
        return dict(previous_alloc)
    prev_by_id: dict[str, Mapping[str, Any]] = {}
    for actor in prev_actors:
        if isinstance(actor, Mapping):
            aid = str(actor.get("actor_id") or "").strip()
            if aid:
                prev_by_id[aid] = actor

    monotonic_int_fields = (
        "calls",
        "failed_calls",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "model_time_ms",
    )
    merged_actors: list[Any] = []
    seen: set[str] = set()
    for actor in curr_actors:
        if not isinstance(actor, Mapping):
            merged_actors.append(actor)
            continue
        aid = str(actor.get("actor_id") or "").strip()
        seen.add(aid)
        prev = prev_by_id.get(aid)
        if prev is None:
            merged_actors.append(dict(actor))
            continue
        prev_usage = prev.get("usage")
        curr_usage = actor.get("usage")
        if not isinstance(prev_usage, Mapping):
            merged_actors.append(dict(actor))
            continue
        if prev_charge_final and not curr_charge_final:
            merged_actors.append({**actor, "usage": dict(prev_usage)})
            continue
        if not isinstance(curr_usage, Mapping):
            merged_actors.append({**actor, "usage": dict(prev_usage)})
            continue
        usage_copy = dict(curr_usage)
        prev_charge = _parse_wire_money_amount(prev_usage.get("charge"))
        curr_charge = _parse_wire_money_amount(curr_usage.get("charge"))
        regressed = False
        advanced = False
        if prev_charge is not None and (
            curr_charge is None or curr_charge < prev_charge
        ):
            regressed = True
            usage_copy["charge"] = prev_usage["charge"]
        elif curr_charge is not None and (
            prev_charge is None or curr_charge > prev_charge
        ):
            advanced = True
        for field in monotonic_int_fields:
            p_val = _non_negative_int(prev_usage.get(field))
            c_val = _non_negative_int(curr_usage.get(field))
            if p_val is not None and (c_val is None or c_val < p_val):
                regressed = True
                usage_copy[field] = p_val
            elif c_val is not None and (p_val is None or c_val > p_val):
                advanced = True
        if regressed and not advanced:
            usage_copy = dict(prev_usage)
        merged_actors.append({**actor, "usage": usage_copy})
    for aid, prev in prev_by_id.items():
        if aid not in seen:
            merged_actors.append(dict(prev))
    return {**current_alloc, "actors": merged_actors}


def _parse_wire_sandbox_state(item: Mapping[str, Any]) -> SandboxLifecycleState | None:
    raw = item.get("state") or item.get("status")
    if raw is None or not str(raw).strip():
        return None
    try:
        return parse_sandbox_lifecycle_state(raw)
    except ValueError:
        return None


def _retain_newer_polled_sandboxes(
    current_sandboxes: object,
    previous_sandboxes: object,
    *,
    owner_unavailable: bool,
) -> object:
    if owner_unavailable:
        return current_sandboxes
    if not isinstance(previous_sandboxes, Mapping):
        return current_sandboxes
    if not isinstance(current_sandboxes, Mapping):
        return dict(previous_sandboxes)
    items_key = (
        "items"
        if isinstance(current_sandboxes.get("items"), list)
        else (
            "sandboxes"
            if isinstance(current_sandboxes.get("sandboxes"), list)
            else "items"
        )
    )
    prev_items = previous_sandboxes.get("items") or previous_sandboxes.get("sandboxes")
    curr_items = current_sandboxes.get("items") or current_sandboxes.get("sandboxes")
    if not isinstance(prev_items, list):
        return dict(current_sandboxes)
    if not isinstance(curr_items, list):
        return dict(previous_sandboxes)

    curr_by_id: dict[str, Mapping[str, Any]] = {}
    for item in curr_items:
        if isinstance(item, Mapping):
            sb_id = str(item.get("sandbox_id") or item.get("id") or "").strip()
            if sb_id:
                curr_by_id[sb_id] = item

    merged_items: list[Any] = []
    seen: set[str] = set()
    for prev in prev_items:
        if not isinstance(prev, Mapping):
            merged_items.append(prev)
            continue
        sb_id = str(prev.get("sandbox_id") or prev.get("id") or "").strip()
        if not sb_id or sb_id in seen:
            continue
        seen.add(sb_id)
        curr = curr_by_id.get(sb_id)
        if curr is None:
            merged_items.append(dict(prev))
            continue
        prev_state = _parse_wire_sandbox_state(prev)
        curr_state = _parse_wire_sandbox_state(curr)
        if prev_state is not None and curr_state is not None:
            prev_rank = _sandbox_state_rank(prev_state)
            curr_rank = _sandbox_state_rank(curr_state)
            if (
                prev_state.is_terminal and not curr_state.is_terminal
            ) or curr_rank < prev_rank:
                merged_items.append(dict(prev))
                continue
            if curr_rank == prev_rank:
                prev_obs = parse_iso_timestamp_epoch_s(prev.get("observed_at"))
                curr_obs = parse_iso_timestamp_epoch_s(curr.get("observed_at"))
                if (
                    prev_obs is not None
                    and curr_obs is not None
                    and curr_obs < prev_obs
                ):
                    merged_items.append(dict(prev))
                    continue
        merged_items.append(dict(curr))
    for item in curr_items:
        if not isinstance(item, Mapping):
            continue
        sb_id = str(item.get("sandbox_id") or item.get("id") or "").strip()
        if sb_id and sb_id not in seen:
            merged_items.append(dict(item))
            seen.add(sb_id)

    merged = dict(current_sandboxes)
    merged[items_key] = merged_items
    prev_teardown = str(previous_sandboxes.get("teardown") or "").strip().lower()
    curr_teardown = str(current_sandboxes.get("teardown") or "").strip().lower()
    if prev_teardown in {"complete", "completed", "done"} and curr_teardown not in {
        "complete",
        "completed",
        "done",
    }:
        merged["teardown"] = previous_sandboxes.get("teardown")
    return merged


def _reconcile_bundle_authorities(
    bundle: dict[str, Any],
    previous_bundle: Mapping[str, Any],
    *,
    current_run: Mapping[str, Any],
    previous_run: Mapping[str, Any],
    projected_state: RunLifecycleState,
) -> tuple[dict[str, Any], list[str]]:
    """Fence run charge, limits, allocation, sandboxes, and metrics independently."""
    authoritative_billing = _is_wire_billing_supersession(
        previous_run,
        current_run,
        current_epoch=_run_limits_revision(previous_run),
        incoming_epoch=_run_limits_revision(current_run),
    )
    prev_charge_final = _is_wire_charge_final(previous_run)
    curr_charge_final = _is_wire_charge_final(current_run)
    try:
        prev_lifecycle = parse_lifecycle_state(previous_run.get("state"))
    except ValueError:
        prev_lifecycle = None
    allow_wall_clamp = (
        prev_lifecycle is not None
        and projected_state != prev_lifecycle
        and (
            projected_state in {RunLifecycleState.PAUSED, RunLifecycleState.IN_DOUBT}
            or projected_state.is_terminal
        )
    )
    failure = current_run.get("failure")
    owner_unavailable = (
        projected_state is RunLifecycleState.IN_DOUBT
        and isinstance(failure, Mapping)
        and failure.get("code") == "run_owner_unavailable"
    )

    fenced_run = _retain_newer_charge_field(
        current_run,
        previous_run,
        authoritative_billing=authoritative_billing,
        prev_charge_final=prev_charge_final,
        curr_charge_final=curr_charge_final,
    )
    fenced_run_map, cached_metrics = retain_newer_polled_metrics(
        fenced_run, previous_run
    )

    reconciled = {**bundle, "run": dict(fenced_run_map)}
    if "limits" in reconciled or "limits" in previous_bundle:
        reconciled["limits"] = _retain_newer_polled_limits(
            reconciled.get("limits"),
            previous_bundle.get("limits"),
            authoritative_billing=authoritative_billing,
            prev_charge_final=prev_charge_final,
            curr_charge_final=curr_charge_final,
            allow_wall_clamp=allow_wall_clamp,
        )
    if "allocation" in reconciled or "allocation" in previous_bundle:
        reconciled["allocation"] = _retain_newer_polled_allocation(
            reconciled.get("allocation"),
            previous_bundle.get("allocation"),
            authoritative_billing=authoritative_billing,
            prev_charge_final=prev_charge_final,
            curr_charge_final=curr_charge_final,
        )
    if "sandboxes" in reconciled or "sandboxes" in previous_bundle:
        reconciled["sandboxes"] = _retain_newer_polled_sandboxes(
            reconciled.get("sandboxes"),
            previous_bundle.get("sandboxes"),
            owner_unavailable=owner_unavailable,
        )
    return reconciled, cached_metrics
