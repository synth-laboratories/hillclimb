"""Snapshot, budget, sandbox, worker, research-log, and model-token extractors for synth-v1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
import re
import time
from typing import Any, Optional

from .candidate_handoff import drain_actor_outcomes, drain_receipt_counts
from .spend_authority import (
    UsageAuthority,
    UsageCoverage,
    extract_spend_authority,
    parse_usage_authority,
    parse_usage_coverage,
)
from .tui_model import (
    BudgetSnapshot,
    FieldAvailability,
    MAX_RESEARCH_LOG_NODES,
    MAX_RUN_LIST_ITEMS,
    ModelTokenUsage,
    ObjectiveMetricState,
    ResearchLogNode,
    RunLifecycleState,
    RunOrigin,
    RunProblem,
    RunSummary,
    SandboxLifecycleState,
    SandboxSnapshot,
    WorkerLifecycleState,
    WorkerSnapshot,
    _sanitize_terminal_text,
    format_optional_duration,
    format_usd_measured,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
    parse_optimizer_type_strict,
    parse_sandbox_lifecycle_state,
    parse_worker_lifecycle_state,
)

__all__ = [
    "_extract_duration_seconds",
    "_extract_limits_budget",
    "_extract_pause_reason",
    "_extract_research_log_from_synth_v1",
    "_extract_research_log_from_visuals",
    "_extract_run_problems_from_synth_v1",
    "_extract_sandboxes_from_synth_v1",
    "_extract_uncached_tokens_by_model",
    "_extract_workers_from_synth_v1",
    "_parse_iso_ts",
    "_parse_money_amount",
    "_parse_objective_metric_state",
    "_parse_snapshot_summary",
    "extract_run_provenance_label",
    "extract_wire_pause_reason",
]


def _clean_version_token(raw: object) -> Optional[str]:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return str(raw) if raw > 0 else None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    return None


def extract_run_provenance_label(
    snap: Mapping[str, Any],
    *,
    origin: RunOrigin,
) -> Optional[str]:
    """Build a truthful pinned provenance label (variant/family, program, profile) without faking SemVer."""
    metadata = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    optimizer = snap.get("optimizer") if isinstance(snap.get("optimizer"), Mapping) else {}
    raw_profile = snap.get("profile")
    profile_obj = raw_profile if isinstance(raw_profile, Mapping) else {}
    parts: list[str] = []

    raw_family = (
        snap.get("variant")
        if snap.get("variant") is not None
        else (
            snap.get("family")
            if snap.get("family") is not None
            else (
                metadata.get("variant")
                if metadata.get("variant") is not None
                else metadata.get("family")
            )
        )
    )
    family_name: Optional[str] = None
    family_version = _clean_version_token(
        snap.get("variant_version")
        if snap.get("variant_version") is not None
        else (
            snap.get("family_version")
            if snap.get("family_version") is not None
            else (
                metadata.get("variant_version")
                if metadata.get("variant_version") is not None
                else metadata.get("family_version")
            )
        )
    )
    if isinstance(raw_family, Mapping):
        family_name = _clean_version_token(raw_family.get("id") or raw_family.get("name"))
        if family_version is None:
            family_version = _clean_version_token(raw_family.get("version"))
    elif isinstance(raw_family, str) and raw_family.strip():
        family_name = raw_family.strip()
    if family_name and "@" in family_name:
        parts.append(family_name)
    elif family_name and family_version:
        parts.append(f"{family_name}@{family_version}")
    elif family_version:
        parts.append(f"family {family_version}")
    elif family_name and origin is RunOrigin.CLOUD_SWARMS:
        parts.append(family_name)

    raw_program = snap.get("program") if isinstance(snap.get("program"), Mapping) else {}
    program_ver = _clean_version_token(
        snap.get("program_version")
        if snap.get("program_version") is not None
        else (
            raw_program.get("version")
            if raw_program.get("version") is not None
            else (
                profile_obj.get("program_version")
                if profile_obj.get("program_version") is not None
                else metadata.get("program_version")
            )
        )
    )
    program_name = _clean_version_token(
        snap.get("program_id")
        or raw_program.get("id")
        or raw_program.get("name")
        or (snap.get("program") if isinstance(snap.get("program"), str) else None)
        or profile_obj.get("program_id")
        or metadata.get("program_id")
    )
    if program_ver is None and origin is RunOrigin.CLOUD_SWARMS:
        opt_ver = optimizer.get("version")
        if type(opt_ver) is int and opt_ver > 0:
            program_ver = str(opt_ver)
    if program_ver is not None:
        if program_name and "@" in program_name:
            parts.append(program_name)
        elif program_name:
            sep = "@" if "." in program_ver else " program v"
            parts.append(f"{program_name}{sep}{program_ver}")
        else:
            prefix = "program v" if program_ver.isascii() and program_ver.isdecimal() else "program "
            parts.append(f"{prefix}{program_ver}")
    elif program_name and "@" in program_name:
        parts.append(program_name)

    profile_rev = _clean_version_token(
        snap.get("profile_revision")
        if snap.get("profile_revision") is not None
        else (
            profile_obj.get("revision")
            if profile_obj.get("revision") is not None
            else metadata.get("profile_revision")
        )
    )
    profile_name = _clean_version_token(
        (raw_profile if isinstance(raw_profile, str) else None)
        or profile_obj.get("id")
        or profile_obj.get("profile_id")
        or metadata.get("profile_id")
    )
    if profile_rev is not None:
        if profile_name:
            parts.append(f"{profile_name} rev {profile_rev}")
        else:
            parts.append(f"profile rev {profile_rev}")

    deduped = list(dict.fromkeys(parts))
    return " · ".join(deduped) if deduped else None


def extract_wire_pause_reason(
    pause: object = None,
    *,
    raw_pause_reason: object = None,
    trigger: object = None,
) -> Optional[str]:
    """Parse canonical pause/limit reason from Core `pause` or `limit.reached` payloads."""
    if isinstance(raw_pause_reason, str) and raw_pause_reason.strip():
        return raw_pause_reason.strip()
    if isinstance(pause, Mapping):
        cause = str(pause.get("cause") or "").strip()
        limit = pause.get("limit") if isinstance(pause.get("limit"), Mapping) else {}
        dimension = str(limit.get("dimension") or "").strip()
        limit_reason = str(limit.get("reason") or limit.get("detail") or "").strip()
        if cause and dimension:
            return f"{cause}:{dimension}"
        if dimension:
            return f"limit_reached:{dimension}"
        if limit_reason:
            return limit_reason
        for key in ("reason", "detail", "code", "cause"):
            val = pause.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    if isinstance(trigger, Mapping):
        dimension = str(trigger.get("dimension") or "").strip()
        trig_reason = str(trigger.get("reason") or trigger.get("code") or "").strip()
        if dimension:
            return f"limit_reached:{dimension}"
        if trig_reason:
            return trig_reason
    return None


def _parse_money_amount(raw: object) -> Optional[float]:
    if not isinstance(raw, Mapping):
        return None
    if "amount" in raw:
        inner = raw.get("amount")
        if isinstance(inner, Mapping):
            return _parse_money_amount(inner)
        return optional_finite_float(inner, field_name="money.amount")
    if isinstance(raw.get("total"), Mapping):
        return _parse_money_amount(raw["total"])
    return None


def _parse_objective_metric_state(raw: Mapping[str, Any], *, cached: bool = False) -> ObjectiveMetricState:
    def reference_field(value: object) -> str | None:
        return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._:-]{1,192}", value) else None

    receipt = None
    if isinstance(wire_receipt := raw.get("best_receipt"), Mapping):
        fields = ("authority", "kind", "record_id", "revision", "digest_sha256")
        valid_fields = {key: value for key in fields if (value := reference_field(wire_receipt.get(key))) is not None}
        if len(valid_fields) == len(fields) and re.fullmatch(r"[0-9a-f]{64}", valid_fields["digest_sha256"]):
            receipt = valid_fields
    policy_sha = raw.get("best_policy_sha256")
    percent = raw.get("percent")
    met = raw.get("met")
    return ObjectiveMetricState(
        current=optional_finite_float(raw.get("current"), field_name="metric_state.current"),
        best=optional_finite_float(raw.get("best"), field_name="metric_state.best"),
        samples=optional_non_negative_int(raw.get("samples"), field_name="metric_state.samples"),
        best_rollout_id=reference_field(raw.get("best_rollout_id")),
        best_policy_sha256=policy_sha if isinstance(policy_sha, str) and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", policy_sha) else None,
        best_receipt=receipt,
        met=met if isinstance(met, bool) else None,
        percent=percent if type(percent) is int and 0 <= percent <= 100 else None,
        cached=cached,
    )


def _parse_snapshot_summary(
    snap: Mapping[str, Any],
    *,
    origin: RunOrigin,
) -> RunSummary:
    run_id = str(snap.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("RunSnapshot missing required run_id")
    metadata = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    optimizer = snap.get("optimizer") if isinstance(snap.get("optimizer"), Mapping) else {}
    algorithm_id = str(
        metadata.get("hillclimb_algorithm")
        or metadata.get("algorithm_id")
        or optimizer.get("topology")
        or "autoresearch"
    )
    declared_type = (
        snap.get("optimizer_type")
        or metadata.get("optimizer_type")
        or optimizer.get("optimizer_type")
    )
    opt_type = parse_optimizer_type_strict(declared_type, algorithm_id=algorithm_id)
    state = parse_lifecycle_state(snap.get("state"))
    spent = _parse_money_amount(snap.get("charge"))
    best_score = optional_finite_float(metadata.get("best_score"), field_name="metadata.best_score")
    created_at = str(snap.get("created_at") or "").strip() or None
    completed_at = str(snap.get("closed_at") or snap.get("finished_at") or "").strip() or None
    algorithm_version = metadata.get("algorithm_version")
    optimizer_version = optimizer.get("version")
    optimizer_topology = optimizer.get("topology")
    optimizer_revision = (
        f"{optimizer_topology} v{optimizer_version}"
        if optimizer.get("reason") == "explicit_pin"
        and isinstance(optimizer_topology, str) and optimizer_topology.strip()
        and type(optimizer_version) is int and optimizer_version > 0 else None
    )
    execution_topology = metadata.get("hillclimb_topology")
    topology_spec_id = metadata.get("topology_spec_id")
    pause = snap.get("pause")
    pause_reason = extract_wire_pause_reason(
        pause,
        raw_pause_reason=snap.get("pause_reason") or metadata.get("pause_reason"),
    )
    temper = metadata.get("temper")
    stop_reason = metadata.get("stop_reason")
    if not stop_reason and isinstance(temper, Mapping):
        stop_reason = temper.get("stop_reason")
    wire_stop = snap.get("stop_reason")
    if not stop_reason and isinstance(wire_stop, Mapping):
        stop_reason = wire_stop.get("code")
    elif not stop_reason and isinstance(wire_stop, str) and wire_stop.strip():
        stop_reason = wire_stop.strip()
    drain = metadata.get("wall_drain")
    drain_deadline_ms = drain.get("deadline_ms") if isinstance(drain, Mapping) else None
    drain_requested_at_ms = drain.get("requested_at_ms") if isinstance(drain, Mapping) else None
    provenance_label = extract_run_provenance_label(snap, origin=origin)
    return RunSummary(
        run_id=run_id,
        origin=origin,
        algorithm_id=algorithm_id,
        optimizer_type=opt_type,
        drain_deadline_ms=drain_deadline_ms if type(drain_deadline_ms) is int and drain_deadline_ms > 0 else None,
        drain_requested_at_ms=drain_requested_at_ms if type(drain_requested_at_ms) is int else None,
        drain_receipts=drain_receipt_counts(drain),
        drain_actor_outcomes=drain_actor_outcomes(drain),
        state=state,
        pause_pending=(
            str(snap.get("state") or "").strip().lower() == "pausing"
            or (isinstance(pause, Mapping) and pause.get("drained_at_ms") is None)
        ),
        pause_reason=pause_reason,
        stop_reason=stop_reason if isinstance(stop_reason, str) else None,
        spent_usd=spent,
        cap_usd=None,
        best_score=best_score,
        label=str(snap.get("model") or ""),
        created_at=created_at,
        completed_at=completed_at,
        algorithm_version=str(algorithm_version).strip() or None
        if isinstance(algorithm_version, str) or type(algorithm_version) is int else None,
        optimizer_revision=optimizer_revision,
        provenance_label=provenance_label,
        execution_topology=execution_topology.strip() or None if isinstance(execution_topology, str) else None,
        topology_spec_id=topology_spec_id.strip() or None if isinstance(topology_spec_id, str) else None,
    )


def _extract_limits_budget(
    snap: Mapping[str, Any],
    limits: Optional[Mapping[str, Any]],
    *,
    allocation: Optional[Mapping[str, Any]] = None,
) -> BudgetSnapshot:
    authority = extract_spend_authority(snap, limits, allocation)
    charge_final = authority.charge_final
    spent = authority.provisional_charge_usd
    reserved: Optional[float] = authority.guard_reserved_usd
    in_doubt: Optional[float] = authority.guard_in_doubt_usd
    guard_used: Optional[float] = authority.guard_used_usd
    cap: Optional[float] = None
    tokens: Optional[int] = None
    explicit_unmeasured_charge = (
        ("charge" in snap and snap.get("charge") is None)
        or (isinstance(limits, Mapping) and "charge" in limits and limits.get("charge") is None)
    )

    if isinstance(limits, Mapping):
        for dim in limits.get("primary") or ():
            if not isinstance(dim, Mapping):
                continue
            dim_name = str(dim.get("dimension") or "").strip()
            dim_scope = str(dim.get("scope") or "").strip()
            dim_state = str(dim.get("state") or "").strip().lower()
            if dim_name in {"maximum_charge", "spend_micros"} and dim_scope in {"", "run"}:
                unit = str(dim.get("unit") or "").strip().lower()
                scale = 1.0 if unit == "usd" else 1_000_000.0
                raw_cap = dim.get("effective_cap")
                if raw_cap is None:
                    raw_cap = dim.get("cap")
                cap_val = optional_finite_float(raw_cap, field_name=f"{dim_name}.cap")
                if cap_val is not None and cap_val >= 0:
                    cap = cap_val / scale
                if dim_state != "unavailable":
                    if dim.get("used") is not None:
                        used_val = optional_finite_float(dim.get("used"), field_name=f"{dim_name}.used")
                        if used_val is not None and used_val >= 0:
                            limits_spent = used_val / scale
                            guard_used = limits_spent
                            if spent is None:
                                if limits_spent > 0 or (
                                    dim_state in {"ok", "metered", "reached"} or not explicit_unmeasured_charge
                                ):
                                    spent = limits_spent
                            elif not charge_final:
                                spent = max(spent, limits_spent)
                    if dim.get("reserved") is not None:
                        res_val = optional_finite_float(dim.get("reserved"), field_name=f"{dim_name}.reserved")
                        if res_val is not None and res_val >= 0:
                            reserved = res_val / scale
                    if dim.get("unknown_reserved") is not None:
                        unk_val = optional_finite_float(
                            dim.get("unknown_reserved"), field_name=f"{dim_name}.unknown_reserved"
                        )
                        if unk_val is not None and unk_val >= 0:
                            in_doubt = unk_val / scale
            elif (
                dim_name in {"tokens", "maximum_tokens"}
                and dim_scope in {"", "run"}
                and dim_state != "unavailable"
            ):
                tok = optional_non_negative_int(dim.get("used"), field_name=f"{dim_name}.used")
                if tok is not None:
                    tokens = tok
        for dim in limits.get("secondary") or ():
            if not isinstance(dim, Mapping):
                continue
            dim_name = str(dim.get("dimension") or "").strip()
            dim_scope = str(dim.get("scope") or "").strip()
            dim_state = str(dim.get("state") or "").strip().lower()
            if (
                tokens is None
                and dim_name in {"maximum_tokens", "tokens"}
                and dim_scope in {"", "run"}
                and dim_state != "unavailable"
            ):
                tokens = optional_non_negative_int(dim.get("used"), field_name=f"{dim_name}.used")

    return BudgetSnapshot(
        spent_usd=spent,
        reserved_usd=reserved,
        in_doubt_usd=in_doubt,
        cap_usd=cap,
        tokens_total=tokens,
        guard_used_usd=guard_used,
        spend_authority=authority,
    )


def _infer_actor_id_from_task(item: Mapping[str, Any]) -> Optional[str]:
    explicit = item.get("actor_id") or item.get("worker_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    tid = str(item.get("task_id") or item.get("id") or "").strip()
    if not tid or tid == "seed" or tid.startswith("step-"):
        return None
    for sep in ("-w", "-agent-"):
        if sep in tid:
            tail = tid.rsplit(sep, 1)[-1]
            if tail.isdigit():
                return f"worker-{int(tail)}"
    return None


def _normalize_sandbox_identity(
    item: Mapping[str, Any],
) -> tuple[Optional[str], tuple[str, ...], Optional[str], Optional[str], bool]:
    """Extract canonical sandbox `(actor_id, actor_ids, assignment, placement_id, shared)` once."""
    profile = item.get("profile") if isinstance(item.get("profile"), Mapping) else {}
    raw_actors: list[str] = []
    for candidate in (
        item.get("actor_id"),
        item.get("worker_id"),
        profile.get("actor_id"),
        profile.get("worker_id"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            raw_actors.append(candidate.strip())
    for list_key in ("actor_ids", "shared_actors", "workers"):
        for container in (item, profile):
            raw_list = container.get(list_key)
            if isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, str) and entry.strip():
                        raw_actors.append(entry.strip())
    deduped_actors = tuple(dict.fromkeys(raw_actors))
    actor_id = deduped_actors[0] if deduped_actors else None

    assignment: Optional[str] = None
    for candidate in (item.get("assignment"), profile.get("assignment")):
        if isinstance(candidate, str) and candidate.strip():
            assignment = candidate.strip()
            break

    placement_id: Optional[str] = None
    for candidate in (
        item.get("placement_id"),
        profile.get("placement_id"),
        item.get("assignment_id"),
        profile.get("assignment_id"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            placement_id = candidate.strip()
            break

    shared = bool(
        item.get("shared") is True
        or profile.get("shared") is True
        or str(item.get("scope") or "").strip().lower() == "shared"
        or len(deduped_actors) > 1
    )
    return actor_id, deduped_actors, assignment, placement_id, shared


_LIVE_SANDBOX_STATE_RANK: Mapping[SandboxLifecycleState, int] = {
    SandboxLifecycleState.RUNNING: 50,
    SandboxLifecycleState.READY: 40,
    SandboxLifecycleState.STARTING: 30,
    SandboxLifecycleState.PENDING: 20,
    SandboxLifecycleState.STOPPING: 10,
    SandboxLifecycleState.STOPPED: 4,
    SandboxLifecycleState.DESTROYED: 3,
    SandboxLifecycleState.TERMINATED: 2,
    SandboxLifecycleState.FAILED: 1,
}


def _sandbox_live_sort_key(
    sb: SandboxSnapshot,
    *,
    expected_digest: Optional[str] = None,
    expected_profile_id: Optional[str] = None,
) -> tuple[int, int, int, float, float, float, str]:
    """Order sandboxes deterministically independent of wire list position."""
    state_rank = _LIVE_SANDBOX_STATE_RANK.get(sb.state, 0)
    obs_s = sb.observed_at_epoch_s
    if obs_s is None and sb.observed_at:
        dt = _parse_iso_ts(sb.observed_at)
        obs_s = dt.timestamp() if dt is not None else None
    created_s = sb.created_at_epoch_s
    if created_s is None and sb.created_at:
        dt = _parse_iso_ts(sb.created_at)
        created_s = dt.timestamp() if dt is not None else None
    return (
        state_rank,
        1 if (expected_digest and sb.profile_digest == expected_digest) else 0,
        1 if (expected_profile_id and sb.profile_id == expected_profile_id) else 0,
        obs_s if obs_s is not None else -1.0,
        sb.ready_at_epoch_s if sb.ready_at_epoch_s is not None else -1.0,
        created_s if created_s is not None else -1.0,
        sb.sandbox_id,
    )


def _extract_sandboxes_from_synth_v1(
    sandboxes: Optional[Mapping[str, Any]],
    allocation: Optional[Mapping[str, Any]] = None,
    *,
    observed_at_epoch_s: Optional[float] = None,
    run_state: Optional[RunLifecycleState] = None,
) -> tuple[tuple[SandboxSnapshot, ...], FieldAvailability, Optional[str]]:
    if not isinstance(sandboxes, Mapping):
        return (), FieldAvailability.UNAVAILABLE, None
    teardown = str(sandboxes.get("teardown")) if sandboxes.get("teardown") else None
    raw_items = sandboxes.get("items") or sandboxes.get("sandboxes")
    if not isinstance(raw_items, list):
        return (), FieldAvailability.AVAILABLE, teardown

    default_provider = "—"
    if isinstance(allocation, Mapping) and isinstance(allocation.get("actors"), list):
        for actor in allocation["actors"]:
            if isinstance(actor, Mapping) and isinstance(actor.get("launch"), Mapping):
                sb_launch = actor["launch"].get("sandbox")
                if isinstance(sb_launch, Mapping) and isinstance(sb_launch.get("profile_id"), str):
                    default_provider = sb_launch["profile_id"].strip() or default_provider
                    break

    result: list[SandboxSnapshot] = []
    run_closed = run_state is not None and (
        run_state.is_terminal or run_state in {RunLifecycleState.PAUSED, RunLifecycleState.IN_DOUBT}
    )
    for item in raw_items[:MAX_RUN_LIST_ITEMS]:
        if not isinstance(item, Mapping):
            continue
        sb_id = str(item.get("sandbox_id") or item.get("id") or "").strip()
        if not sb_id:
            continue
        role = str(item.get("role") or "worker")
        raw_state = item.get("state") or item.get("status")
        state = parse_sandbox_lifecycle_state(
            raw_state if raw_state is not None and str(raw_state).strip() else SandboxLifecycleState.PENDING
        )
        raw_obs = item.get("observation")
        sb_observation: Optional[str] = None
        if isinstance(raw_obs, str) and raw_obs.strip():
            sb_observation = raw_obs.strip().lower()
        elif isinstance(raw_obs, Mapping):
            raw_obs_state = raw_obs.get("status") or raw_obs.get("state") or raw_obs.get("kind")
            if isinstance(raw_obs_state, str) and raw_obs_state.strip():
                sb_observation = raw_obs_state.strip().lower()
        profile = item.get("profile") if isinstance(item.get("profile"), Mapping) else {}
        profile_id = str(profile.get("profile_id") or item.get("profile_id") or "").strip() or None
        profile_digest = str(profile.get("profile_digest") or item.get("profile_digest") or "").strip() or None
        provider = (
            str(item.get("provider") or "").strip()
            or str(profile.get("size_id") or profile.get("profile_id") or "").strip()
            or default_provider
        )
        cpu_millis = optional_non_negative_int(item.get("cpu_millis"), field_name="sandbox.cpu_millis")
        memory_bytes = optional_non_negative_int(item.get("memory_bytes"), field_name="sandbox.memory_bytes")
        created_obj = item.get("created")
        ready_obj = item.get("ready")
        destroyed_obj = item.get("destroyed")
        raw_created = (
            created_obj.get("at") if isinstance(created_obj, Mapping) else (created_obj or item.get("created_at"))
        )
        raw_ready = (
            ready_obj.get("at") if isinstance(ready_obj, Mapping) else (ready_obj or item.get("ready_at"))
        )
        raw_destroyed = (
            destroyed_obj.get("at")
            if isinstance(destroyed_obj, Mapping)
            else (destroyed_obj or item.get("destroyed_at") or item.get("closed_at"))
        )
        created_dt = _parse_iso_ts(raw_created) or _parse_iso_ts(item.get("created_at"))
        ready_dt = _parse_iso_ts(raw_ready) or _parse_iso_ts(item.get("ready_at"))
        destroyed_dt = (
            _parse_iso_ts(raw_destroyed)
            or _parse_iso_ts(item.get("destroyed_at"))
            or _parse_iso_ts(item.get("closed_at"))
        )
        raw_observed = item.get("observed_at")
        observed_dt = _parse_iso_ts(raw_observed)
        raw_uptime = item.get("uptime_seconds")
        if raw_uptime is None:
            raw_uptime = item.get("uptime")
        parsed_uptime = optional_finite_float(raw_uptime, field_name="sandbox.uptime_seconds")
        server_uptime = parsed_uptime if (parsed_uptime is not None and parsed_uptime >= 0) else None
        uptime: Optional[float] = None
        if created_dt is not None and destroyed_dt is not None:
            uptime = max(0.0, (destroyed_dt - created_dt).total_seconds())
        elif server_uptime is not None:
            uptime = server_uptime
        elif (
            created_dt is not None
            and not state.is_terminal
            and not run_closed
            and sb_observation not in {"unavailable", "contradicted"}
        ):
            ref_epoch = observed_at_epoch_s if observed_at_epoch_s is not None else time.time()
            uptime = max(0.0, ref_epoch - created_dt.timestamp())
        img_obj = item.get("image")
        image: Optional[str] = None
        image_digest: Optional[str] = None
        if isinstance(img_obj, Mapping):
            digest = img_obj.get("digest") if img_obj.get("status") == "resolved" else None
            if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                image_digest = digest
            ref = img_obj.get("ref") or img_obj.get("digest") or img_obj.get("status")
            if isinstance(ref, str) and ref.strip() and ref.strip() != "not_applicable":
                image = ref.strip()
        elif isinstance(img_obj, str) and img_obj.strip():
            image = img_obj.strip()
        owner, actor_ids, assignment, placement_id, shared = _normalize_sandbox_identity(item)
        if owner is None and role.strip().lower() == "seed":
            owner = "seed"
            if not actor_ids:
                actor_ids = ("seed",)
        result.append(
            SandboxSnapshot(
                sandbox_id=sb_id,
                role=role,
                state=state,
                provider=provider,
                cpu_millis=cpu_millis,
                memory_bytes=memory_bytes,
                uptime_seconds=uptime,
                actor_id=owner,
                image=image,
                profile_id=profile_id,
                profile_digest=profile_digest,
                created_at_epoch_s=created_dt.timestamp() if created_dt is not None else None,
                ready_at_epoch_s=ready_dt.timestamp() if ready_dt is not None else None,
                destroyed_at_epoch_s=destroyed_dt.timestamp() if destroyed_dt is not None else None,
                observed_at_epoch_s=observed_dt.timestamp() if observed_dt is not None else None,
                image_digest=image_digest,
                placement_id=placement_id,
                assignment=assignment,
                created_at=str(raw_created).strip() if isinstance(raw_created, str) and raw_created.strip() else None,
                observed_at=str(raw_observed).strip() if isinstance(raw_observed, str) and raw_observed.strip() else None,
                shared=shared,
                actor_ids=actor_ids,
                observation=sb_observation,
            )
        )
    return tuple(result), FieldAvailability.AVAILABLE, teardown


def _resolve_worker_sandbox_placements(
    sandbox_items: tuple[SandboxSnapshot, ...],
) -> tuple[
    dict[str, list[SandboxSnapshot]],
    dict[str, list[SandboxSnapshot]],
    dict[str, list[SandboxSnapshot]],
]:
    """Index live sandboxes by placement_id, assignment, and normalized actor_id (order-independent)."""
    by_placement: dict[str, list[SandboxSnapshot]] = {}
    by_assignment: dict[str, list[SandboxSnapshot]] = {}
    by_actor: dict[str, list[SandboxSnapshot]] = {}
    for sb in sandbox_items:
        if sb.state.is_terminal:
            continue
        if sb.placement_id:
            by_placement.setdefault(sb.placement_id, []).append(sb)
        if sb.assignment:
            by_assignment.setdefault(sb.assignment, []).append(sb)
        owners = sb.actor_ids if sb.actor_ids else ((sb.actor_id,) if sb.actor_id else ())
        for owner in owners:
            by_actor.setdefault(owner, []).append(sb)
    for bucket in (by_placement, by_assignment, by_actor):
        for key, items in bucket.items():
            bucket[key] = sorted(items, key=_sandbox_live_sort_key, reverse=True)
    return by_placement, by_assignment, by_actor


def _extract_workers_from_synth_v1(
    limits: Optional[Mapping[str, Any]],
    tasks: Optional[Mapping[str, Any]],
    sandboxes: Optional[Mapping[str, Any]],
    allocation: Optional[Mapping[str, Any]] = None,
    *,
    sandbox_snapshots: Optional[tuple[SandboxSnapshot, ...]] = None,
    sandbox_items: Optional[Sequence[SandboxSnapshot]] = None,
    live_slots: Optional[Sequence[Any]] = None,
) -> tuple[tuple[WorkerSnapshot, ...], FieldAvailability]:
    workers: list[WorkerSnapshot] = []
    worker_actor_keys: list[str] = []
    if sandbox_snapshots is not None:
        projected_sandboxes = tuple(sandbox_snapshots)
    elif sandbox_items is not None:
        projected_sandboxes = tuple(sandbox_items)
    else:
        projected_sandboxes, _, _ = _extract_sandboxes_from_synth_v1(sandboxes, allocation=allocation)
    by_placement, by_assignment, by_actor = _resolve_worker_sandbox_placements(projected_sandboxes)

    alloc_by_actor: dict[str, Mapping[str, Any]] = {}
    placement_hints_by_actor: dict[str, tuple[Optional[str], Optional[str]]] = {}
    if isinstance(allocation, Mapping) and isinstance(allocation.get("actors"), list):
        for actor in allocation["actors"][:MAX_RUN_LIST_ITEMS]:
            if isinstance(actor, Mapping):
                aid = str(actor.get("actor_id") or "").strip()
                if aid:
                    alloc_by_actor[aid] = actor
                    placements = actor.get("placements")
                    if isinstance(placements, list) and placements and isinstance(placements[-1], Mapping):
                        latest = placements[-1]
                        p_digest = str(latest.get("profile_digest") or "").strip() or None
                        p_id = str(latest.get("profile_id") or "").strip() or None
                        placement_hints_by_actor[aid] = (p_digest, p_id)

    all_sandboxes_by_actor: dict[str, list[SandboxSnapshot]] = {}
    live_owners_by_sbx: dict[str, set[str]] = {}
    live_sbx_ids: set[str] = set()
    known_sbx_ids: set[str] = set()
    for sb in projected_sandboxes:
        known_sbx_ids.add(sb.sandbox_id)
        if not sb.state.is_terminal:
            live_sbx_ids.add(sb.sandbox_id)
        owners = sb.actor_ids if sb.actor_ids else ((sb.actor_id,) if sb.actor_id else ())
        for owner in owners:
            all_sandboxes_by_actor.setdefault(owner, []).append(sb)
            if not sb.state.is_terminal:
                live_owners_by_sbx.setdefault(sb.sandbox_id, set()).add(owner)

    def _pick_live_sandboxes(
        wid: str,
        *,
        worker_state: WorkerLifecycleState = WorkerLifecycleState.RUNNING,
        assignment: Optional[str] = None,
        placement_id: Optional[str] = None,
    ) -> tuple[Optional[str], tuple[str, ...], bool]:
        expected_digest, expected_profile_id = placement_hints_by_actor.get(wid, (None, None))
        matches: list[SandboxSnapshot] = []
        if placement_id and placement_id in by_placement:
            matches = list(by_placement[placement_id])
        if not matches and assignment and assignment in by_assignment:
            matches = list(by_assignment[assignment])
        if not matches:
            candidate_keys = [wid]
            if assignment and assignment not in candidate_keys:
                candidate_keys.append(assignment)
            if "/" in wid:
                head = wid.split("/", 1)[0]
                if head not in candidate_keys:
                    candidate_keys.append(head)
            if assignment and "/" in assignment:
                head = assignment.split("/", 1)[0]
                if head not in candidate_keys:
                    candidate_keys.append(head)
            seen_ids: set[str] = set()
            for key in candidate_keys:
                for sb in by_actor.get(key, ()):
                    if sb.sandbox_id not in seen_ids:
                        seen_ids.add(sb.sandbox_id)
                        matches.append(sb)
            matches.sort(
                key=lambda sb: _sandbox_live_sort_key(
                    sb, expected_digest=expected_digest, expected_profile_id=expected_profile_id
                ),
                reverse=True,
            )
        if not matches:
            if worker_state.is_terminal:
                term_cands = all_sandboxes_by_actor.get(wid) or []
                if term_cands:
                    ranked_term = sorted(
                        term_cands,
                        key=lambda sb: _sandbox_live_sort_key(
                            sb, expected_digest=expected_digest, expected_profile_id=expected_profile_id
                        ),
                        reverse=True,
                    )
                    return ranked_term[0].sandbox_id, (), False
            return None, (), False
        ids = tuple(dict.fromkeys(sb.sandbox_id for sb in matches))
        is_shared = any(sb.shared or len(sb.actor_ids) > 1 for sb in matches)
        return ids[0], ids, is_shared

    def _finalize_workers(
        raw_workers: list[WorkerSnapshot],
        actor_keys: list[str],
    ) -> tuple[WorkerSnapshot, ...]:
        owners_by_sbx: dict[str, set[str]] = {
            sb_id: set(owners) for sb_id, owners in live_owners_by_sbx.items()
        }
        counts: dict[str, int] = {}
        for actor_key, w in zip(actor_keys, raw_workers):
            if w.sandbox_id:
                counts[w.sandbox_id] = counts.get(w.sandbox_id, 0) + 1
                if not w.state.is_terminal and (w.sandbox_id in live_sbx_ids or w.sandbox_id not in known_sbx_ids):
                    owners_by_sbx.setdefault(w.sandbox_id, set()).add(actor_key)
        finalized: list[WorkerSnapshot] = []
        for actor_key, w in zip(actor_keys, raw_workers):
            sb_id = w.sandbox_id
            shared_with: tuple[str, ...] = ()
            if sb_id and not w.state.is_terminal and sb_id in owners_by_sbx:
                peers = sorted(a for a in owners_by_sbx[sb_id] if a != actor_key)
                if peers:
                    shared_with = tuple(peers)
            is_shared = bool(w.sandbox_shared or shared_with or (sb_id and counts.get(sb_id, 0) > 1))
            if shared_with != w.sandbox_shared_with or is_shared != w.sandbox_shared:
                w = replace(w, sandbox_shared_with=shared_with, sandbox_shared=is_shared)
            finalized.append(w)
        return tuple(finalized)

    latest_task_by_actor: dict[str, tuple[str, str]] = {}
    seed_task_state = ""
    if isinstance(tasks, Mapping) and isinstance(tasks.get("items"), list):
        for item in tasks["items"][:MAX_RUN_LIST_ITEMS]:
            if not isinstance(item, Mapping):
                continue
            raw_tid = str(item.get("task_id") or item.get("id") or "").strip()
            raw_tstate = str(item.get("state") or item.get("status") or "").strip().lower()
            if raw_tid.lower() == "seed":
                seed_task_state = raw_tstate
            owner = _infer_actor_id_from_task(item)
            if owner:
                tid = raw_tid or "—"
                latest_task_by_actor[owner] = (tid, raw_tstate)

    seed_running = seed_task_state in {"running", "active", "verifying", "starting"}

    seed_slot_model: Optional[str] = None
    seed_slot_sb: Optional[str] = None
    seed_slot_phase: Optional[str] = None
    has_seed_slot = False
    if live_slots:
        for slot in live_slots:
            if isinstance(slot, Mapping):
                s_tag = str(slot.get("slot_tag") or "").strip().lower()
                s_role = str(slot.get("role") or "").strip().lower()
                s_model = str(slot.get("model") or "").strip() or None
                s_sb = str(slot.get("sandbox_id") or "").strip() or None
                s_phase = str(slot.get("sandbox_phase") or "").strip().lower() or None
            else:
                s_tag = str(getattr(slot, "slot_tag", "") or "").strip().lower()
                s_role = str(getattr(slot, "role", "") or "").strip().lower()
                s_model = str(getattr(slot, "model", "") or "").strip() or None
                s_sb = str(getattr(slot, "sandbox_id", "") or "").strip() or None
                s_phase = str(getattr(slot, "sandbox_phase", "") or "").strip().lower() or None
            if s_tag == "seed" or s_role == "seed":
                has_seed_slot = True
                seed_slot_model = s_model
                seed_slot_sb = s_sb
                seed_slot_phase = s_phase
                break

    def _extract_alloc_model_profile(entry: Mapping[str, Any]) -> Optional[str]:
        inf_assign = entry.get("inference_assignment")
        if isinstance(inf_assign, Mapping):
            for key in ("model", "profile_id"):
                val = inf_assign.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        launch = entry.get("launch")
        if isinstance(launch, Mapping):
            inf = launch.get("inference")
            if isinstance(inf, Mapping):
                for key in ("model", "profile_id"):
                    val = inf.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        placements = entry.get("placements")
        if isinstance(placements, list) and placements and isinstance(placements[-1], Mapping):
            pid = placements[-1].get("profile_id")
            if isinstance(pid, str) and pid.strip():
                return pid.strip()
        return None

    run_level_model_profile: Optional[str] = None
    if isinstance(allocation, Mapping):
        run_level_model_profile = _extract_alloc_model_profile(allocation)
        if run_level_model_profile is None:
            for key in ("model", "profile_id"):
                val = allocation.get(key)
                if isinstance(val, str) and val.strip():
                    run_level_model_profile = val.strip()
                    break
        if run_level_model_profile is None and alloc_by_actor:
            distinct_models = {
                m for m in (_extract_alloc_model_profile(a) for a in alloc_by_actor.values()) if m is not None
            }
            if len(distinct_models) == 1:
                run_level_model_profile = next(iter(distinct_models))

    def _lookup_alloc(aid: str, assignment: Optional[str] = None) -> Optional[Mapping[str, Any]]:
        candidates: list[str] = [aid]
        if "/" in aid:
            head = aid.split("/", 1)[0].strip()
            if head and head not in candidates:
                candidates.append(head)
        if assignment:
            if assignment not in candidates:
                candidates.append(assignment)
            if "/" in assignment:
                head = assignment.split("/", 1)[0].strip()
                if head and head not in candidates:
                    candidates.append(head)
        for key in candidates:
            alloc = alloc_by_actor.get(key)
            if isinstance(alloc, Mapping):
                return alloc
        return None

    def _actor_model_profile(aid: str, assignment: Optional[str] = None) -> Optional[str]:
        alloc = _lookup_alloc(aid, assignment=assignment)
        if alloc is not None:
            profile = _extract_alloc_model_profile(alloc)
            if profile is not None:
                return profile
        return run_level_model_profile

    def _actor_placement_id(
        aid: str,
        actor_doc: Optional[Mapping[str, Any]] = None,
        *,
        assignment: Optional[str] = None,
    ) -> Optional[str]:
        if isinstance(actor_doc, Mapping):
            pid = actor_doc.get("placement_id") or actor_doc.get("assignment_id")
            if isinstance(pid, str) and pid.strip():
                return pid.strip()
        alloc = _lookup_alloc(aid, assignment=assignment)
        if isinstance(alloc, Mapping):
            placements = alloc.get("placements")
            if isinstance(placements, list) and placements and isinstance(placements[-1], Mapping):
                pid = placements[-1].get("placement_id") or placements[-1].get("assignment_id")
                if isinstance(pid, str) and pid.strip():
                    return pid.strip()
        return None

    def _synthesized_seed_worker() -> Optional[WorkerSnapshot]:
        if not seed_running and not has_seed_slot:
            return None
        if seed_slot_phase == "verifying":
            raw_state: str | WorkerLifecycleState = "verifying"
        elif seed_slot_phase in {"preparing", "starting", "creating", "provisioning"} and seed_task_state != "running":
            raw_state = "starting"
        elif seed_task_state:
            raw_state = seed_task_state
        else:
            raw_state = WorkerLifecycleState.RUNNING
        parsed_state = parse_worker_lifecycle_state(raw_state)
        resolved_sb, sb_ids, sb_shared = _pick_live_sandboxes("seed", worker_state=parsed_state)
        return WorkerSnapshot(
            worker_id="seed",
            role="seed",
            family=seed_slot_model or _actor_model_profile("seed") or "seed",
            experiment_id="seed",
            state=parsed_state,
            sandbox_id=seed_slot_sb or resolved_sb,
            sandbox_ids=sb_ids,
            sandbox_shared=sb_shared,
        )

    def _has_seed_worker(items: Sequence[WorkerSnapshot]) -> bool:
        return any(
            w.role.strip().lower() == "seed" or w.worker_id.strip().lower() == "seed"
            for w in items
        )

    if isinstance(limits, Mapping) and isinstance(limits.get("actors"), list) and limits["actors"]:
        freshness = limits.get("freshness")
        local_seed_stage = (
            (seed_running or has_seed_slot)
            and isinstance(freshness, Mapping)
            and freshness.get("mode") == "authoritative_local"
        )
        for idx, actor in enumerate(limits["actors"][:MAX_RUN_LIST_ITEMS]):
            if not isinstance(actor, Mapping):
                continue
            wid = str(actor.get("actor_id") or actor.get("assignment") or f"actor-{idx + 1}")
            assignment = str(actor.get("assignment") or "").strip() or None
            exp_id, task_state = latest_task_by_actor.get(wid, ("—", ""))
            if exp_id == "—" and assignment and "/" in assignment:
                exp_id = assignment.split("/", 1)[1].strip() or "—"
            model_profile = _actor_model_profile(wid, assignment=assignment)
            role_str = str(actor.get("role") or ("seed" if wid.strip().lower() == "seed" else "worker"))
            is_seed_actor = role_str.strip().lower() == "seed" or wid.strip().lower() == "seed"
            if is_seed_actor:
                if exp_id == "—":
                    exp_id = "seed"
                raw_actor_state = actor.get("state") or seed_task_state or WorkerLifecycleState.RUNNING
                worker_state = parse_worker_lifecycle_state(raw_actor_state)
            else:
                worker_state = parse_worker_lifecycle_state(
                    (task_state or WorkerLifecycleState.PENDING)
                    if local_seed_stage else actor.get("state") or WorkerLifecycleState.RUNNING
                )
            placement_id = _actor_placement_id(wid, actor, assignment=assignment)
            actor_sb = str(actor.get("sandbox_id") or "").strip() or None
            sb_id, sb_ids, sb_shared = _pick_live_sandboxes(
                wid, worker_state=worker_state, assignment=assignment, placement_id=placement_id
            )
            workers.append(
                WorkerSnapshot(
                    worker_id=wid,
                    role=role_str,
                    family=(
                        model_profile
                        or (seed_slot_model if is_seed_actor and seed_slot_model else None)
                        or "—"
                    ),
                    experiment_id=exp_id,
                    state=worker_state,
                    sandbox_id=actor_sb or (seed_slot_sb if is_seed_actor and seed_slot_sb else None) or sb_id,
                    sandbox_ids=sb_ids,
                    sandbox_shared=sb_shared,
                    placement_id=placement_id,
                )
            )
            worker_actor_keys.append(wid)
        if not _has_seed_worker(workers):
            synth_seed = _synthesized_seed_worker()
            if synth_seed is not None:
                workers.append(synth_seed)
                worker_actor_keys.append("seed")
        return _finalize_workers(workers, worker_actor_keys), FieldAvailability.AVAILABLE

    if alloc_by_actor:
        for wid, actor in alloc_by_actor.items():
            exp_id, tstate = latest_task_by_actor.get(wid, ("—", ""))
            role_str = str(actor.get("role") or "worker")
            placement_id = _actor_placement_id(wid, actor)
            worker_state = parse_worker_lifecycle_state(tstate or WorkerLifecycleState.RUNNING)
            sb_id, sb_ids, sb_shared = _pick_live_sandboxes(
                wid, worker_state=worker_state, placement_id=placement_id
            )
            workers.append(
                WorkerSnapshot(
                    worker_id=wid,
                    role=role_str,
                    family=_actor_model_profile(wid) or "—",
                    experiment_id=exp_id,
                    state=worker_state,
                    sandbox_id=sb_id,
                    sandbox_ids=sb_ids,
                    sandbox_shared=sb_shared,
                    placement_id=placement_id,
                )
            )
            worker_actor_keys.append(wid)
        if not _has_seed_worker(workers):
            synth_seed = _synthesized_seed_worker()
            if synth_seed is not None:
                workers.append(synth_seed)
                worker_actor_keys.append("seed")
        return _finalize_workers(workers, worker_actor_keys), FieldAvailability.AVAILABLE

    if isinstance(tasks, Mapping) and isinstance(tasks.get("items"), list):
        for idx, item in enumerate(tasks["items"][:MAX_RUN_LIST_ITEMS]):
            if not isinstance(item, Mapping):
                continue
            raw_tid = str(item.get("task_id") or item.get("id") or "").strip()
            is_seed_task = raw_tid.lower() == "seed"
            wid = "seed" if is_seed_task else (_infer_actor_id_from_task(item) or f"task-{idx + 1}")
            worker_state = parse_worker_lifecycle_state(
                item.get("state") or item.get("status") or WorkerLifecycleState.RUNNING
            )
            sb_id, sb_ids, sb_shared = _pick_live_sandboxes(wid, worker_state=worker_state)
            workers.append(
                WorkerSnapshot(
                    worker_id=wid,
                    role=str(item.get("role") or ("seed" if is_seed_task else "worker")),
                    family=(seed_slot_model if is_seed_task and seed_slot_model else None)
                    or str(item.get("kind") or ("seed" if is_seed_task else "task")),
                    experiment_id=raw_tid or "—",
                    state=worker_state,
                    sandbox_id=(seed_slot_sb if is_seed_task and seed_slot_sb else None) or sb_id,
                    sandbox_ids=sb_ids,
                    sandbox_shared=sb_shared,
                )
            )
            worker_actor_keys.append(wid)
        if not _has_seed_worker(workers):
            synth_seed = _synthesized_seed_worker()
            if synth_seed is not None:
                workers.append(synth_seed)
                worker_actor_keys.append("seed")
        return _finalize_workers(workers, worker_actor_keys), FieldAvailability.AVAILABLE

    synth_seed = _synthesized_seed_worker()
    if synth_seed is not None:
        return _finalize_workers([synth_seed], ["seed"]), FieldAvailability.AVAILABLE

    return (), FieldAvailability.UNAVAILABLE


def _extract_research_node_extras(
    entry: Mapping[str, Any],
    *,
    field_prefix: str,
) -> tuple[Optional[float], Optional[float], Optional[str]]:
    meta = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
    raw_wall = entry.get("wall_seconds")
    if raw_wall is None:
        raw_wall = entry.get("wall_s")
    if raw_wall is None:
        raw_wall = meta.get("wall_seconds")
    if raw_wall is None:
        raw_wall = meta.get("wall_s")
    wall_seconds = optional_finite_float(raw_wall, field_name=f"{field_prefix}.wall_seconds")

    raw_cost = entry.get("cost_usd")
    if raw_cost is None:
        raw_cost = meta.get("cost_usd")
    cost_usd = optional_finite_float(raw_cost, field_name=f"{field_prefix}.cost_usd")

    raw_summary = entry.get("summary")
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        raw_summary = meta.get("summary")
    summary = (
        raw_summary.strip()[:240]
        if isinstance(raw_summary, str) and raw_summary.strip()
        else None
    )
    return wall_seconds, cost_usd, summary


def _extract_research_log_from_synth_v1(
    payload: Optional[Mapping[str, Any]],
) -> tuple[tuple[ResearchLogNode, ...], FieldAvailability]:
    if payload is None:
        return (), FieldAvailability.UNAVAILABLE
    raw_entries = payload.get("entries")
    if isinstance(raw_entries, list):
        nodes: list[ResearchLogNode] = []
        for idx, entry in enumerate(raw_entries[:MAX_RESEARCH_LOG_NODES]):
            if not isinstance(entry, Mapping):
                continue
            score = optional_finite_float(
                entry.get("score") if entry.get("score") is not None else entry.get("reward"),
                field_name="research_log.score",
            )
            delta = optional_finite_float(entry.get("delta"), field_name="research_log.delta")
            wall_seconds, cost_usd, summary = _extract_research_node_extras(
                entry, field_prefix="research_log"
            )
            meta = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
            nodes.append(
                ResearchLogNode(
                    entry_id=str(entry.get("entry_id") or entry.get("id") or f"e-{idx + 1}"),
                    parent_id=str(entry["parent_id"]) if entry.get("parent_id") else None,
                    kind=str(entry.get("category") or entry.get("kind") or entry.get("entry_type") or "note"),
                    title=str(
                        entry.get("title")
                        or entry.get("hypothesis")
                        or entry.get("summary")
                        or ""
                    )[:160],
                    score=score,
                    delta=delta,
                    status=str(entry.get("outcome") or entry.get("status") or meta.get("status") or entry.get("verdict") or ""),
                    worker_id=str(entry.get("worker_id") or entry.get("author") or "") or None,
                    wall_seconds=wall_seconds,
                    cost_usd=cost_usd,
                    summary=summary,
                )
            )
        return tuple(nodes), FieldAvailability.AVAILABLE
    markdown = payload.get("markdown")
    if isinstance(markdown, str) and markdown.strip():
        first_lines = [line.strip() for line in markdown.splitlines() if line.strip()][:20]
        nodes = tuple(
            ResearchLogNode(entry_id=f"md-{idx + 1}", parent_id=None, kind="log", title=line[:160])
            for idx, line in enumerate(first_lines)
        )
        return nodes, FieldAvailability.AVAILABLE
    return (), FieldAvailability.AVAILABLE


def _parse_iso_ts(raw: object) -> Optional[datetime]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _extract_limits_wall_seconds(limits: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(limits, Mapping):
        return None
    for bucket in (limits.get("primary"), limits.get("secondary")):
        if not isinstance(bucket, list):
            continue
        for item in bucket:
            if not isinstance(item, Mapping):
                continue
            dim = str(item.get("dimension") or "").strip()
            if dim == "wall_time_seconds":
                used = optional_finite_float(item.get("used"), field_name="limits.wall_time_seconds.used")
                if used is not None:
                    return max(0.0, used)
            elif dim == "execution_ms":
                used = optional_finite_float(item.get("used"), field_name="limits.execution_ms.used")
                if used is not None:
                    return max(0.0, used / 1000.0)
    return None


def _extract_duration_seconds(
    snap: Mapping[str, Any],
    limits: Optional[Mapping[str, Any]],
    state: RunLifecycleState,
    *,
    observed_at_epoch_s: float | None = None,
) -> Optional[float]:
    if state is RunLifecycleState.IN_DOUBT:
        metadata = snap.get("metadata")
        cutoff = metadata.get("wall_cutoff") if isinstance(metadata, Mapping) else None
        elapsed_ms = cutoff.get("elapsed_ms") if isinstance(cutoff, Mapping) else None
        if type(elapsed_ms) is int and elapsed_ms >= 0:
            return elapsed_ms / 1000
    if isinstance(limits, Mapping):
        pause_lim = limits.get("pause")
        trigger = pause_lim.get("limit") if isinstance(pause_lim, Mapping) else None
        if isinstance(trigger, Mapping) and trigger.get("dimension") == "execution_ms":
            cutoff_ms = optional_finite_float(trigger.get("used"), field_name="limits.pause.limit.used")
            if cutoff_ms is not None and cutoff_ms >= 0:
                return cutoff_ms / 1000.0
    start_dt = _parse_iso_ts(snap.get("started_at")) or _parse_iso_ts(snap.get("created_at"))
    end_dt = _parse_iso_ts(snap.get("closed_at")) or _parse_iso_ts(snap.get("finished_at"))
    if state is RunLifecycleState.PAUSED:
        if (limits_wall := _extract_limits_wall_seconds(limits)) is not None:
            return limits_wall
        pause = snap.get("pause") if isinstance(snap.get("pause"), Mapping) else {}
        if start_dt is not None:
            for ms_key in ("drained_at_ms", "requested_at_ms"):
                raw_ms = pause.get(ms_key)
                if type(raw_ms) is int and raw_ms > 0:
                    return max(0.0, (raw_ms / 1000.0) - start_dt.timestamp())
            pause_dt = (
                _parse_iso_ts(pause.get("paused_at"))
                or _parse_iso_ts(snap.get("paused_at"))
                or _parse_iso_ts(snap.get("updated_at"))
            )
            if pause_dt is not None:
                return max(0.0, (pause_dt - start_dt).total_seconds())
            if end_dt is not None:
                return max(0.0, (end_dt - start_dt).total_seconds())
        return None
    if start_dt is not None:
        if end_dt is not None:
            return max(0.0, (end_dt - start_dt).total_seconds())
        if state is RunLifecycleState.RUNNING:
            now = observed_at_epoch_s if observed_at_epoch_s is not None else time.time()
            return max(0.0, now - start_dt.timestamp())
    return _extract_limits_wall_seconds(limits)


_PROBLEM_REFERENCE_KEYS: tuple[str, ...] = (
    "reference",
    "operation_id",
    "call_id",
    "receipt_id",
    "request_id",
    "event_id",
    "trace_id",
)


def _extract_problem_reference(prob: Mapping[str, Any]) -> Optional[str]:
    for key in _PROBLEM_REFERENCE_KEYS:
        val = prob.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = _sanitize_terminal_text(val, max_len=96)
            if cleaned:
                return cleaned
    detail = prob.get("upstream_detail")
    if isinstance(detail, Mapping):
        for key in _PROBLEM_REFERENCE_KEYS:
            val = detail.get(key)
            if isinstance(val, str) and val.strip():
                cleaned = _sanitize_terminal_text(val, max_len=96)
                if cleaned:
                    return cleaned
    return None


def _extract_run_problems_from_synth_v1(
    snap: Mapping[str, Any],
) -> tuple[tuple[RunProblem, ...], tuple[str, ...]]:
    raw_problems = snap.get("problems")
    if not isinstance(raw_problems, list):
        return (), ()
    by_id: dict[str, RunProblem] = {}
    for idx, prob in enumerate(raw_problems[:64]):
        if isinstance(prob, Mapping):
            code = _sanitize_terminal_text(prob.get("code") or prob.get("kind") or "", max_len=96)
            cause = _sanitize_terminal_text(
                prob.get("cause")
                or prob.get("detail")
                or prob.get("message")
                or prob.get("title")
                or "",
                max_len=4096,
            )
            if not code and not cause:
                continue
            task_id = _sanitize_terminal_text(prob.get("task_id") or "", max_len=128) or None
            problem_id = _sanitize_terminal_text(
                prob.get("id") or prob.get("problem_id") or "", max_len=160
            ) or f"{task_id or 'run'}:{code or idx}"
            source = _sanitize_terminal_text(prob.get("service") or prob.get("source") or "", max_len=64) or None
            stage = _sanitize_terminal_text(prob.get("stage") or "", max_len=64) or None
            severity = _sanitize_terminal_text(prob.get("severity") or "error", max_len=32).lower() or "error"
            upstream_code = _sanitize_terminal_text(prob.get("upstream_code") or "", max_len=96) or None
            raw_up_status = prob.get("upstream_status")
            upstream_status = (
                raw_up_status
                if type(raw_up_status) is int and 100 <= raw_up_status <= 599
                else None
            )
            upstream_status_basis = (
                _sanitize_terminal_text(prob.get("upstream_status_basis") or "", max_len=64) or None
            )
            in_doubt = prob.get("in_doubt") is True
            since = _sanitize_terminal_text(prob.get("since") or "", max_len=64) or None
            last_seen = _sanitize_terminal_text(prob.get("last_seen") or "", max_len=64) or None
            status_val = str(prob.get("status") or prob.get("state") or "").strip().lower()
            resolved = (
                prob.get("resolved") is True
                or status_val == "resolved"
                or bool(prob.get("resolved_at"))
            )
            reference = _extract_problem_reference(prob)
            parsed = RunProblem(
                problem_id=problem_id,
                code=code,
                cause=cause,
                task_id=task_id,
                source=source,
                stage=stage,
                severity=severity,
                upstream_code=upstream_code,
                upstream_status=upstream_status,
                upstream_status_basis=upstream_status_basis,
                in_doubt=in_doubt,
                since=since,
                last_seen=last_seen,
                resolved=resolved,
                reference=reference,
            )
        elif isinstance(prob, str) and prob.strip():
            cause = _sanitize_terminal_text(prob, max_len=4096)
            if not cause:
                continue
            parsed = RunProblem(problem_id=f"problem:{idx}", code="", cause=cause)
        else:
            continue

        prev = by_id.get(parsed.problem_id)
        if prev is not None:
            prev_ts = _parse_iso_ts(prev.last_seen) or _parse_iso_ts(prev.since)
            new_ts = _parse_iso_ts(parsed.last_seen) or _parse_iso_ts(parsed.since)
            if prev_ts is not None and new_ts is not None and new_ts < prev_ts:
                continue
        by_id[parsed.problem_id] = parsed

    run_problems = tuple(by_id.values())
    active_lines: list[str] = []
    for item in run_problems:
        if item.resolved:
            continue
        text = f"[{item.code}] {item.cause}".strip() if item.code else item.cause
        if text:
            active_lines.append(text)
    return run_problems, tuple(active_lines[:16])


def _extract_pause_reason(
    snap: Mapping[str, Any],
    limits: Optional[Mapping[str, Any]],
) -> Optional[str]:
    pause = snap.get("pause")
    if not isinstance(pause, Mapping):
        pause = limits.get("pause") if isinstance(limits, Mapping) else None
    meta = snap.get("metadata") if isinstance(snap.get("metadata"), Mapping) else {}
    wire_reason = extract_wire_pause_reason(
        pause,
        raw_pause_reason=snap.get("pause_reason") or meta.get("pause_reason"),
    )
    if wire_reason:
        return _sanitize_terminal_text(wire_reason, max_len=160) or wire_reason
    if not isinstance(pause, Mapping):
        return None
    detail = _sanitize_terminal_text(pause.get("detail") or pause.get("message") or "", max_len=160)
    if detail:
        return detail
    cause = _sanitize_terminal_text(pause.get("cause") or pause.get("reason") or "", max_len=96).lower()
    if cause:
        return cause.replace("_", " ")
    return None


def _parse_model_token_entry(model: str, raw: object) -> Optional[ModelTokenUsage]:
    if not model.strip():
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return ModelTokenUsage(model=model, uncached_tokens=max(0, raw), total_tokens=max(0, raw))
    if not isinstance(raw, Mapping):
        return None
    uncached = optional_non_negative_int(
        raw.get("uncached_tokens")
        if raw.get("uncached_tokens") is not None
        else raw.get("uncached_input_tokens"),
        field_name="usage.uncached_tokens",
    )
    cached = optional_non_negative_int(
        raw.get("cached_tokens")
        if raw.get("cached_tokens") is not None
        else raw.get("cached_input_tokens"),
        field_name="usage.cached_tokens",
    )
    total = optional_non_negative_int(raw.get("total_tokens"), field_name="usage.total_tokens")
    if uncached is None:
        inp = optional_non_negative_int(
            raw.get("input_tokens") if raw.get("input_tokens") is not None else raw.get("prompt_tokens"),
            field_name="usage.input_tokens",
        )
        out = optional_non_negative_int(
            raw.get("output_tokens") if raw.get("output_tokens") is not None else raw.get("completion_tokens"),
            field_name="usage.output_tokens",
        )
        if inp is not None:
            uncached = max(0, inp - (cached or 0)) + (out or 0)
            if total is None:
                total = inp + (out or 0)
    if uncached is None and cached is None and total is None:
        return None
    calls = optional_non_negative_int(raw.get("calls"), field_name="usage.calls")
    cost_usd = optional_finite_float(raw.get("cost_usd"), field_name="usage.cost_usd")
    if cost_usd is None and raw.get("charge") is not None:
        cost_usd = _parse_money_amount(raw.get("charge"))
    if cost_usd is None and raw.get("total_charge") is not None:
        cost_usd = _parse_money_amount(raw.get("total_charge"))
    median_tps = optional_finite_float(
        raw.get("median_tps")
        if raw.get("median_tps") is not None
        else (
            raw.get("median_output_tps")
            if raw.get("median_output_tps") is not None
            else raw.get("tps_median")
        ),
        field_name="usage.median_tps",
    )
    if median_tps is None:
        cov = parse_usage_coverage(raw.get("usage_coverage"))
        coverage_allows_rate = cov is None or cov is UsageCoverage.KNOWN
        out_tok = optional_non_negative_int(
            raw.get("output_tokens") if raw.get("output_tokens") is not None else raw.get("completion_tokens"),
            field_name="usage.output_tokens",
        )
        model_ms = optional_finite_float(raw.get("model_time_ms"), field_name="usage.model_time_ms")
        if (
            coverage_allows_rate
            and (calls is None or calls > 0)
            and out_tok is not None
            and out_tok > 0
            and model_ms is not None
            and model_ms > 0
        ):
            median_tps = round(out_tok / (model_ms / 1000.0), 1)
    return ModelTokenUsage(
        model=model,
        uncached_tokens=uncached,
        cached_tokens=cached,
        total_tokens=total,
        calls=calls,
        cost_usd=cost_usd,
        median_tps=median_tps,
    )


def _parse_model_token_collection(raw: object) -> tuple[ModelTokenUsage, ...]:
    if isinstance(raw, Mapping) and raw:
        entries: list[ModelTokenUsage] = []
        for model_name, model_data in raw.items():
            parsed = _parse_model_token_entry(str(model_name), model_data)
            if parsed is not None:
                entries.append(parsed)
        return tuple(entries)
    if isinstance(raw, list) and raw:
        entries = []
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            model_name = str(item.get("model") or item.get("model_id") or "")
            merged_item: Mapping[str, Any] = item
            nested_usage = item.get("usage")
            if isinstance(nested_usage, Mapping):
                merged_item = {**nested_usage, **item}
            parsed = _parse_model_token_entry(model_name, merged_item)
            if parsed is not None:
                entries.append(parsed)
        if not entries:
            return ()
        # Preserve order while combining duplicate model rows (e.g. multiple providers for one model).
        by_model: dict[str, ModelTokenUsage] = {}
        for entry in entries:
            prev = by_model.get(entry.model)
            if prev is None:
                by_model[entry.model] = entry
                continue
            uncached = (
                (prev.uncached_tokens or 0) + (entry.uncached_tokens or 0)
                if prev.uncached_tokens is not None or entry.uncached_tokens is not None
                else None
            )
            cached = (
                (prev.cached_tokens or 0) + (entry.cached_tokens or 0)
                if prev.cached_tokens is not None or entry.cached_tokens is not None
                else None
            )
            total = (
                (prev.total_tokens or 0) + (entry.total_tokens or 0)
                if prev.total_tokens is not None or entry.total_tokens is not None
                else None
            )
            calls = (
                (prev.calls or 0) + (entry.calls or 0)
                if prev.calls is not None or entry.calls is not None
                else None
            )
            cost_usd = (
                (prev.cost_usd or 0.0) + (entry.cost_usd or 0.0)
                if prev.cost_usd is not None or entry.cost_usd is not None
                else None
            )
            median_tps = entry.median_tps if entry.median_tps is not None else prev.median_tps
            by_model[entry.model] = ModelTokenUsage(
                model=entry.model,
                uncached_tokens=uncached,
                cached_tokens=cached,
                total_tokens=total,
                calls=calls,
                cost_usd=cost_usd,
                median_tps=median_tps,
            )
        return tuple(by_model.values())
    return ()


def _derive_run_tokens_total(
    snap: Mapping[str, Any],
    allocation: Optional[Mapping[str, Any]],
    run_tokens_total: Optional[int],
) -> Optional[int]:
    if type(run_tokens_total) is int and run_tokens_total >= 0:
        return run_tokens_total
    candidates: list[object] = [snap.get("tokens_total"), snap.get("total_tokens")]
    for key in ("metadata", "usage", "charge"):
        sub = snap.get(key)
        if isinstance(sub, Mapping):
            candidates.append(sub.get("total_tokens"))
            candidates.append(sub.get("tokens_total"))
    if isinstance(allocation, Mapping):
        candidates.append(allocation.get("total_tokens"))
        candidates.append(allocation.get("tokens_total"))
    for raw in candidates:
        val = optional_non_negative_int(raw, field_name="run.tokens_total")
        if val is not None:
            return val
    return None


def _extract_uncached_tokens_by_model(
    snap: Mapping[str, Any],
    visuals_doc: Optional[Mapping[str, Any]],
    allocation: Optional[Mapping[str, Any]] = None,
    report: Optional[Mapping[str, Any]] = None,
    *,
    run_tokens_total: Optional[int] = None,
) -> tuple[ModelTokenUsage, ...]:
    if isinstance(report, Mapping):
        for field_name in (
            "by_model",
            "uncached_tokens_by_model",
            "tokens_by_model",
            "usage_by_model",
            "model_usage",
        ):
            parsed_report = _parse_model_token_collection(report.get(field_name))
            if parsed_report:
                return parsed_report

    containers: list[Mapping[str, Any]] = [snap]
    for key in ("metadata", "charge", "usage"):
        sub = snap.get(key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    if isinstance(visuals_doc, Mapping):
        core = visuals_doc.get("core")
        if isinstance(core, Mapping):
            sm = core.get("summary_metrics")
            if isinstance(sm, Mapping):
                containers.append(sm)
    for container in containers:
        for field_name in (
            "uncached_tokens_by_model",
            "tokens_by_model",
            "usage_by_model",
            "model_usage",
        ):
            parsed_entries = _parse_model_token_collection(container.get(field_name))
            if parsed_entries:
                return parsed_entries

    effective_run_tokens_total = _derive_run_tokens_total(snap, allocation, run_tokens_total)
    suppress_zero_entries = (
        effective_run_tokens_total is not None and effective_run_tokens_total > 0
    )
    if isinstance(allocation, Mapping) and isinstance(allocation.get("actors"), list):
        top_auth = parse_usage_authority(allocation.get("usage_authority"))
        top_cov = parse_usage_coverage(allocation.get("usage_coverage"))
        agg: dict[str, list[int]] = {}
        for actor in allocation["actors"][:MAX_RUN_LIST_ITEMS]:
            if not isinstance(actor, Mapping):
                continue
            usage = actor.get("usage")
            if not isinstance(usage, Mapping):
                continue
            actor_auth = (
                parse_usage_authority(actor.get("usage_authority"))
                or parse_usage_authority(usage.get("usage_authority"))
                or top_auth
            )
            actor_cov = (
                parse_usage_coverage(actor.get("usage_coverage"))
                or parse_usage_coverage(usage.get("usage_coverage"))
                or top_cov
            )
            model_name = ""
            inf_assign = actor.get("inference_assignment")
            if isinstance(inf_assign, Mapping):
                model_name = str(inf_assign.get("model") or inf_assign.get("profile_id") or "")
            if not model_name:
                launch = actor.get("launch")
                if isinstance(launch, Mapping) and isinstance(launch.get("inference"), Mapping):
                    model_name = str(launch["inference"].get("profile_id") or "")
            if not model_name:
                placements = actor.get("placements")
                if isinstance(placements, list) and placements and isinstance(placements[-1], Mapping):
                    model_name = str(placements[-1].get("profile_id") or "")
            parsed = _parse_model_token_entry(model_name, usage)
            if parsed is None:
                continue
            zero_tokens = (
                (parsed.total_tokens is None or parsed.total_tokens == 0)
                and (parsed.uncached_tokens is None or parsed.uncached_tokens == 0)
                and (parsed.cached_tokens is None or parsed.cached_tokens == 0)
                and (parsed.calls is None or parsed.calls == 0)
            )
            if zero_tokens and (
                suppress_zero_entries
                or actor_auth is UsageAuthority.UNKNOWN
                or actor_cov
                in {
                    UsageCoverage.UNKNOWN,
                    UsageCoverage.UNMEASURED,
                    UsageCoverage.LAGGING_IN_FLIGHT,
                    UsageCoverage.PARTIAL,
                }
            ):
                continue
            bucket = agg.setdefault(parsed.model, [0, 0, 0, 0, 0, 0])
            if parsed.uncached_tokens is not None:
                bucket[0] += parsed.uncached_tokens
                bucket[3] = 1
            if parsed.cached_tokens is not None:
                bucket[1] += parsed.cached_tokens
                bucket[4] = 1
            if parsed.total_tokens is not None:
                bucket[2] += parsed.total_tokens
                bucket[5] = 1
        if agg:
            result_entries = [
                ModelTokenUsage(
                    model=m,
                    uncached_tokens=vals[0] if vals[3] else None,
                    cached_tokens=vals[1] if vals[4] else None,
                    total_tokens=vals[2] if vals[5] else None,
                )
                for m, vals in agg.items()
                if not (
                    suppress_zero_entries
                    and vals[0] == 0
                    and vals[1] == 0
                    and vals[2] == 0
                )
            ]
            if result_entries:
                return tuple(result_entries)
    return ()


def _extract_research_log_from_visuals(
    visuals_doc: Optional[Mapping[str, Any]],
) -> tuple[tuple[ResearchLogNode, ...], FieldAvailability]:
    """Project visuals.candidates.rows into a ResearchLogNode tree when /research-log is empty."""
    if not isinstance(visuals_doc, Mapping):
        return (), FieldAvailability.UNAVAILABLE
    candidates = visuals_doc.get("candidates")
    rows = candidates.get("rows") if isinstance(candidates, Mapping) else None
    if not isinstance(rows, list) or not rows:
        return (), FieldAvailability.UNAVAILABLE
    nodes: list[ResearchLogNode] = []
    champion_id: Optional[str] = None
    champion_score: Optional[float] = None
    step_champion_id: Optional[str] = None
    step_champion_score: Optional[float] = None
    last_step: Optional[int] = None
    for idx, row in enumerate(rows[:MAX_RESEARCH_LOG_NODES]):
        if not isinstance(row, Mapping):
            continue
        step = row.get("step") if isinstance(row.get("step"), int) else idx
        if last_step is not None and step != last_step and step_champion_id is not None:
            champion_id = step_champion_id
            champion_score = step_champion_score
        last_step = step
        slot_tag = str(row.get("slot_tag") or row.get("candidate_id") or f"c-{idx + 1}")
        role = str(row.get("role") or "worker")
        score = optional_finite_float(row.get("score"), field_name="visuals.candidates.score")
        delta = (
            score - champion_score
            if score is not None and champion_score is not None and champion_id is not None
            else None
        )
        promoted = bool(row.get("promoted"))
        status = "promoted" if promoted else str(row.get("status") or "")
        cid_short = str(row.get("candidate_id") or "")[-8:]
        title = f"{role}  step {step}" + (f"  ({cid_short})" if cid_short else "")
        wall_seconds, cost_usd, summary = _extract_research_node_extras(
            row, field_prefix="visuals.candidates"
        )
        nodes.append(
            ResearchLogNode(
                entry_id=slot_tag,
                parent_id=champion_id if step > 0 else None,
                kind="seed" if step == 0 else "experiment",
                title=title[:160],
                score=score,
                delta=delta,
                status=status,
                worker_id=slot_tag,
                wall_seconds=wall_seconds,
                cost_usd=cost_usd,
                summary=summary,
            )
        )
        if promoted or step == 0:
            step_champion_id = slot_tag
            step_champion_score = score
            if step == 0:
                champion_id = slot_tag
                champion_score = score
    return tuple(nodes), FieldAvailability.AVAILABLE
