"""Snapshot, budget, sandbox, worker, research-log, and model-token extractors for synth-v1."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from typing import Any, Optional

from .candidate_handoff import drain_actor_outcomes, drain_receipt_counts
from .spend_authority import (
    extract_spend_authority,
)
from .synth_v1_model_usage import _derive_run_tokens_total as _derive_run_tokens_total
from .synth_v1_model_usage import (
    _extract_uncached_tokens_by_model as _extract_uncached_tokens_by_model,
)
from .synth_v1_model_usage import _parse_model_token_entry as _parse_model_token_entry
from .synth_v1_model_usage import _parse_money_amount as _parse_money_amount
from .synth_v1_research_log import (
    _extract_research_log_from_synth_v1 as _extract_research_log_from_synth_v1,
)
from .synth_v1_research_log import (
    _extract_research_log_from_visuals as _extract_research_log_from_visuals,
)
from .synth_v1_workers import (
    _extract_sandboxes_from_synth_v1 as _extract_sandboxes_from_synth_v1,
)
from .synth_v1_workers import (
    _extract_workers_from_synth_v1 as _extract_workers_from_synth_v1,
)
from .synth_v1_workers import _parse_iso_ts as _parse_iso_ts
from .tui_model import (
    BudgetSnapshot,
    ObjectiveMetricState,
    RunLifecycleState,
    RunOrigin,
    RunProblem,
    RunSummary,
    _sanitize_terminal_text,
    optional_finite_float,
    optional_non_negative_int,
    parse_lifecycle_state,
    parse_optimizer_type_strict,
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
