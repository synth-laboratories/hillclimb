"""Resource, projection, report, and limits synth-v1 payload builders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Mapping

from ..ar_phase import ARPhase
from ..evaluation_progress import EvaluationProgress
from .wire import (
    LIMITS_SCHEMA_VERSION,
    build_event_page,
    build_run_event,
    build_run_snapshot,
    format_decimal_usd,
    format_money,
    format_opt_charge,
    resolve_record_optimizer_type,
    resolve_sandbox_backend,
    utc_now_ms,
)

__all__ = [
    "RunClosureState",
    "WireEventEnvelope",
    "build_output_page",
    "build_run_allocation",
    "build_run_configuration",
    "build_run_limits",
    "build_run_message",
    "build_run_message_page",
    "build_run_output",
    "build_run_program",
    "build_run_report",
    "build_run_result",
    "build_run_sandboxes",
    "build_run_snapshot_bundle",
    "build_run_task_page",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_STATES = frozenset({"completed", "partial", "failed", "cancelled"})
_TERMINAL_SANDBOX_STATES = frozenset({"destroyed", "stopped", "terminated", "failed", "retained"})
_SEED_ACTIVE_TASK_STATES = frozenset({"running", "active", "starting", "preparing", "verifying"})
_SEED_TERMINAL_TASK_STATES = frozenset({"completed", "failed", "aborted", "cancelled"})
_WORKER_OWNER_RE = re.compile(r"^(?:worker|lane)[-_]\d+$|^w\d+$")
_ENVELOPE_RESERVED_KEYS = frozenset({
    "type",
    "event_type",
    "kind",
    "seq",
    "sequence",
    "run_id",
    "event_id",
    "timestamp",
    "observed_at",
    "payload",
})


@dataclass(frozen=True, slots=True)
class RunClosureState:
    """Typed closure state for execution, accounting, and cleanup."""

    execution_closed: bool
    accounting_final: bool
    cleanup_complete: bool

    @property
    def is_fully_closed(self) -> bool:
        return self.execution_closed and self.accounting_final and self.cleanup_complete

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> RunClosureState:
        return cls(
            execution_closed=bool(record.get("execution_closed", False)),
            accounting_final=bool(record.get("accounting_final", False)),
            cleanup_complete=bool(record.get("cleanup_complete", False)),
        )

    def to_wire_dict(self) -> dict[str, bool]:
        return {
            "execution_closed": self.execution_closed,
            "accounting_final": self.accounting_final,
            "cleanup_complete": self.cleanup_complete,
        }


@dataclass(frozen=True, slots=True)
class WireEventEnvelope:
    """Typed wire event envelope separating transport metadata from payload.

    Eliminates raw `{**data, **payload}` flattening so payload keys can never
    silently overwrite reserved envelope fields (`type`, `seq`, `run_id`, `timestamp`).
    """

    seq: int
    event_type: str
    timestamp: str | None
    payload: Mapping[str, Any]
    run_id: str | None = None
    event_id: str | None = None
    original_kind: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"WireEventEnvelope.seq must be a non-negative int, got {self.seq!r}")
        if not isinstance(self.event_type, str) or not self.event_type.strip():
            raise ValueError("WireEventEnvelope.event_type must be a non-empty string")
        if not isinstance(self.payload, Mapping):
            raise TypeError("WireEventEnvelope.payload must be a Mapping")

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to a collision-proof wire dict with envelope fields authoritative."""
        doc: dict[str, Any] = {
            "type": self.event_type,
            "seq": self.seq,
            "timestamp": self.timestamp,
            "payload": dict(self.payload),
        }
        if self.run_id is not None:
            doc["run_id"] = self.run_id
        if self.event_id is not None:
            doc["event_id"] = self.event_id
        if self.original_kind is not None:
            doc["original_kind"] = self.original_kind
        return doc

    def to_flat_compat_dict(self) -> dict[str, Any]:
        """Project non-colliding payload fields alongside authoritative envelope fields."""
        doc = self.to_wire_dict()
        for key, value in self.payload.items():
            if key not in _ENVELOPE_RESERVED_KEYS and key not in doc:
                doc[key] = value
        return doc

    @classmethod
    def from_event_row(cls, row: Mapping[str, Any]) -> WireEventEnvelope:
        raw_payload = row.get("payload")
        payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
        return cls(
            seq=int(row["sequence"]),
            event_type=str(row["kind"]),
            timestamp=str(row["observed_at"]) if row.get("observed_at") is not None else None,
            payload=payload,
            run_id=str(row["run_id"]) if row.get("run_id") is not None else None,
            event_id=str(row["event_id"]) if row.get("event_id") is not None else None,
            original_kind=str(row["original_kind"]) if row.get("original_kind") is not None else None,
        )


def _zero_usage() -> dict[str, Any]:
    return {
        "calls": 0,
        "failed_calls": 0,
        "charge": format_money(0),
        "subsidized": format_money(0),
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "model_time_ms": 0,
    }


def _sandbox_moment(at: str | None, *, pending: bool = False) -> dict[str, Any]:
    if at is not None:
        return {"status": "observed", "at": at}
    return {"status": "pending" if pending else "not_recorded"}


def _build_usage_dict(record: Mapping[str, Any]) -> dict[str, Any]:
    spent = record.get("spent_usd")
    in_tok = record.get("input_tokens")
    cached_tok = record.get("cached_tokens")
    out_tok = record.get("output_tokens")
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    mu = meta.get("model_usage")
    if isinstance(mu, list) and mu:
        if in_tok is None:
            in_tok = sum(int(r.get("input_tokens") or 0) for r in mu if isinstance(r, Mapping))
        if cached_tok is None:
            cached_tok = sum(int(r.get("cached_tokens") or 0) for r in mu if isinstance(r, Mapping))
        if out_tok is None:
            out_tok = sum(int(r.get("output_tokens") or 0) for r in mu if isinstance(r, Mapping))
        if spent is None or float(spent) == 0.0:
            mu_cost = sum(
                float(r["cost_usd"])
                for r in mu
                if isinstance(r, Mapping)
                and isinstance(r.get("cost_usd"), (int, float))
                and not isinstance(r.get("cost_usd"), bool)
                and float(r["cost_usd"]) > 0.0
            )
            if mu_cost > 0.0:
                spent = round(mu_cost, 6)
    return {
        "calls": int(record.get("metric_calls") or 0),
        "failed_calls": 0,
        "charge": format_money(spent if spent is not None else 0),
        "subsidized": format_money(0),
        "input_tokens": int(in_tok or 0),
        "cached_input_tokens": int(cached_tok or 0),
        "output_tokens": int(out_tok or 0),
        "reasoning_tokens": 0,
        "model_time_ms": 0,
    }


def build_run_output(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunOutput` response payload."""
    return {
        "run_id": str(row["run_id"]),
        "output_id": str(row["output_id"]),
        "state": str(row["state"]),
        "filename": str(row["filename"]),
        "reference": {
            "revision_id": str(row["revision_id"]),
            "digest_sha256": str(row["digest_sha256"]),
            "byte_size": str(int(row["byte_size"])),
            "media_type": str(row["media_type"]),
        },
    }


def build_output_page(
    items: list[dict[str, Any]], *, has_more: bool, next_cursor: str | None
) -> dict[str, Any]:
    """Build a strict `OutputPage` response payload."""
    doc: dict[str, Any] = {"items": items, "has_more": bool(has_more)}
    if next_cursor is not None:
        doc["next_cursor"] = next_cursor
    return doc


def build_run_result(
    record: Mapping[str, Any],
    *,
    outputs: list[Mapping[str, Any]],
    answer_output: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build a strict `RunResult` response payload (`extra='forbid'`)."""
    run_id = str(record["run_id"])
    state = str(record["state"])
    status = state if state in _TERMINAL_STATES else "completed"
    closure = RunClosureState.from_record(record)
    spent = record.get("spent_usd")
    accounting_final = closure.accounting_final
    charge = format_opt_charge(spent, final=accounting_final)
    accounting = (
        format_opt_charge(spent, final=True) if (spent is not None and accounting_final) else None
    )

    result_file: dict[str, Any] | None = None
    for out in outputs:
        if (
            out.get("filename") == "result.md"
            and out.get("state") == "available"
            and out.get("media_type") == "text/markdown"
            and _SHA256_RE.fullmatch(str(out.get("digest_sha256") or ""))
        ):
            result_file = {
                "run_id": run_id,
                "output_id": str(out["output_id"]),
                "state": "available",
                "filename": "result.md",
                "reference": {
                    "revision_id": str(out["revision_id"]),
                    "digest_sha256": str(out["digest_sha256"]),
                    "byte_size": str(int(out["byte_size"])),
                    "media_type": "text/markdown",
                },
            }
            break

    return {
        "run_id": run_id,
        "status": status,
        "accounting": accounting,
        "lineage": None,
        "attempt_tree": {
            "state": "unavailable",
            "run_id": run_id,
            "code": "run_records_not_retained",
            "stage": "run_result",
            "cause": "Local Hillclimb gateway stores trial artifacts in run outputs (summary.json, RESEARCH_LOG.md).",
        },
        "result_file": result_file,
        "run": build_run_snapshot(record),
        "state": state,
        "answer": record.get("answer_text"),
        "answer_output": build_run_output(answer_output) if answer_output is not None else None,
        "objective_answer": None,
        "charge": charge,
    }


def build_run_configuration(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunConfiguration` response payload (`extra='forbid'`)."""
    cfg = dict(record.get("config") or {})
    cfg.setdefault("optimizer_type", resolve_record_optimizer_type(record))
    return {"run_id": str(record["run_id"]), "configuration": cfg}


def build_run_program(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunProgram` response payload (`extra='forbid'`)."""
    return {
        "program": {
            "id": f"hillclimb.{record['algorithm']}.{record['topology']}",
            "version": "1.0.0",
            "optimizer_type": resolve_record_optimizer_type(record),
        }
    }


def _parse_iso_datetime(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _wall_seconds_used(record: Mapping[str, Any]) -> int:
    """Whole seconds since `started_at` (until `closed_at` once closed); 0 before start."""
    start = _parse_iso_datetime(record.get("started_at"))
    if start is None:
        return 0
    end = _parse_iso_datetime(record.get("closed_at")) or datetime.now(timezone.utc)
    return max(0, int((end - start).total_seconds()))


def _is_seed_slot(slot: Mapping[str, Any]) -> bool:
    return (
        str(slot.get("slot_tag") or "").strip().lower() == "seed"
        or str(slot.get("role") or "").strip().lower() == "seed"
    )


def _is_worker_owned_sandbox(row: Mapping[str, Any]) -> bool:
    for key in ("actor_id", "worker_id"):
        raw = row.get(key)
        if isinstance(raw, str) and _WORKER_OWNER_RE.match(raw.strip().lower()):
            return True
    return False


@dataclass(frozen=True)
class _SeedStageContext:
    seed_active: bool
    seed_only_active: bool
    seed_done: bool
    seed_slot: Mapping[str, Any] | None
    seed_task_state: str
    seed_sandbox_id: str | None
    ar_phase: ARPhase | None


def _seed_stage_context(
    record: Mapping[str, Any],
    *,
    tasks: list[Mapping[str, Any]] | None = None,
    sandboxes: list[Mapping[str, Any]] | None = None,
) -> _SeedStageContext:
    run_state = str(record.get("state") or "").strip().lower()
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    ar_phase = ARPhase.parse(meta.get("ar_phase"))
    raw_slots = meta.get("live_slots")
    live_slots = [s for s in raw_slots if isinstance(s, Mapping)] if isinstance(raw_slots, list) else []
    task_rows = [t for t in (tasks or ()) if isinstance(t, Mapping)]
    sandbox_rows = [s for s in (sandboxes or ()) if isinstance(s, Mapping)]

    seed_slot = next((slot for slot in live_slots if _is_seed_slot(slot)), None)
    seed_task = next(
        (
            t for t in reversed(task_rows)
            if str(t.get("task_id") or t.get("id") or "").strip().lower() == "seed"
        ),
        None,
    )
    seed_task_state = (
        str(seed_task.get("state") or seed_task.get("status") or "").strip().lower()
        if seed_task is not None
        else ""
    )
    seed_done = (
        seed_task_state in _SEED_TERMINAL_TASK_STATES
        or ar_phase in {ARPhase.AWAITING_SEARCH, ARPhase.SEARCH}
    )
    seed_active = (
        run_state not in _TERMINAL_STATES
        and run_state != "in_doubt"
        and not seed_done
        and (
            ar_phase is ARPhase.SEED
            or seed_slot is not None
            or seed_task_state in _SEED_ACTIVE_TASK_STATES
        )
    )
    has_non_seed_live = any(not _is_seed_slot(slot) for slot in live_slots)
    has_non_seed_active_task = any(
        str(t.get("task_id") or t.get("id") or "").strip().lower() != "seed"
        and str(t.get("state") or t.get("status") or "").strip().lower() in _SEED_ACTIVE_TASK_STATES
        for t in task_rows
    )
    seed_only_active = seed_active and not has_non_seed_live and not has_non_seed_active_task

    seed_sandbox_id: str | None = None
    if seed_slot is not None:
        raw_sb = str(seed_slot.get("sandbox_id") or "").strip()
        if raw_sb:
            seed_sandbox_id = raw_sb
    if seed_sandbox_id is None and seed_active:
        explicit_seed_sb = next(
            (
                sb for sb in reversed(sandbox_rows)
                if str(sb.get("role") or "").strip().lower() == "seed"
                and str(sb.get("state") or "").strip().lower() not in _TERMINAL_SANDBOX_STATES
            ),
            None,
        )
        if explicit_seed_sb is not None:
            seed_sandbox_id = str(explicit_seed_sb.get("sandbox_id") or "").strip() or None
    if seed_sandbox_id is None and seed_only_active:
        unowned_live = [
            sb for sb in sandbox_rows
            if str(sb.get("state") or "").strip().lower() not in _TERMINAL_SANDBOX_STATES
            and not _is_worker_owned_sandbox(sb)
        ]
        if len(unowned_live) == 1:
            seed_sandbox_id = str(unowned_live[0].get("sandbox_id") or "").strip() or None

    return _SeedStageContext(
        seed_active=seed_active,
        seed_only_active=seed_only_active,
        seed_done=seed_done,
        seed_slot=seed_slot,
        seed_task_state=seed_task_state,
        seed_sandbox_id=seed_sandbox_id,
        ar_phase=ar_phase,
    )


def _seed_actor_state(run_state: str, seed_ctx: _SeedStageContext) -> str:
    if run_state == "paused":
        return "paused"
    if seed_ctx.seed_slot is not None:
        phase = str(seed_ctx.seed_slot.get("sandbox_phase") or "").strip().lower()
        last_action = str(seed_ctx.seed_slot.get("last_action") or "").strip().lower()
        if phase == "verifying":
            return "verifying"
        if phase in {"preparing", "starting", "creating", "provisioning"} or "starting sandbox" in last_action:
            return "starting"
        return "running"
    if seed_ctx.seed_task_state == "verifying":
        return "verifying"
    if seed_ctx.seed_task_state in {"starting", "preparing"}:
        return "starting"
    return "running"


def _lane_index_match(candidate: Any, idx: int) -> bool:
    if not isinstance(candidate, str) or not candidate.strip():
        return False
    low = candidate.strip().lower()
    if low == "seed":
        return False
    return (
        low in {f"worker-{idx}", f"worker_{idx}", f"w{idx}", f"lane-{idx}", f"lane_{idx}"}
        or f"worker-{idx}" in low
        or f"worker_{idx}" in low
        or re.search(rf"(?:^|[-_/])w{idx}(?:$|[-_/])", low) is not None
    )


def _project_actor_lanes(
    record: Mapping[str, Any],
    primary: list[dict[str, Any]],
    *,
    tasks: list[Mapping[str, Any]] | None = None,
    sandboxes: list[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Project configured worker lanes with truthful readiness states.

    Prepends an explicit `seed` actor while seed preparation is active, and
    splits configured lanes (`planned`), sandbox prep (`starting`), and
    confirmed active attempts (`running` / `verifying`) instead of copying run
    state blindly.
    """
    run_state = str(record.get("state") or "").strip().lower()
    parallel = max(1, int(record.get("parallel_workers") or 1))
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    raw_slots = meta.get("live_slots")
    live_slots = [s for s in raw_slots if isinstance(s, Mapping)] if isinstance(raw_slots, list) else []
    task_rows = [t for t in (tasks or ()) if isinstance(t, Mapping)]
    sandbox_rows = [s for s in (sandboxes or ()) if isinstance(s, Mapping)]
    seed_ctx = _seed_stage_context(record, tasks=task_rows, sandboxes=sandbox_rows)
    ar_phase = seed_ctx.ar_phase
    before_search = ar_phase in {ARPhase.SEED, ARPhase.AWAITING_SEARCH}

    actors: list[dict[str, Any]] = []
    if seed_ctx.seed_active:
        actors.append(
            {
                "assignment": "seed",
                "actor_id": "seed",
                "role": "seed",
                "state": _seed_actor_state(run_state, seed_ctx),
                "sandbox_id": seed_ctx.seed_sandbox_id,
                "limits": primary,
            }
        )

    for idx in range(1, parallel + 1):
        actor_id = f"worker-{idx}"
        matched_slot = next(
            (
                slot for slot in live_slots
                if not _is_seed_slot(slot)
                and any(
                    _lane_index_match(slot.get(k), idx)
                    for k in ("actor_id", "worker_id", "slot_tag", "lane")
                )
            ),
            None,
        )
        if matched_slot is None and parallel == 1:
            non_seed_slots = [slot for slot in live_slots if not _is_seed_slot(slot)]
            if non_seed_slots:
                matched_slot = non_seed_slots[0]

        matched_task = next(
            (
                t for t in reversed(task_rows)
                if any(
                    _lane_index_match(t.get(k), idx)
                    for k in ("actor_id", "worker_id", "task_id", "id")
                )
            ),
            None,
        )
        matched_sandbox = next(
            (
                sb for sb in reversed(sandbox_rows)
                if any(
                    _lane_index_match(sb.get(k), idx)
                    for k in ("actor_id", "worker_id", "role")
                )
            ),
            None,
        )

        if before_search and run_state not in {"in_doubt", "paused"}:
            lane_state = "planned"
        elif run_state in _TERMINAL_STATES:
            lane_state = (
                "completed" if run_state == "completed"
                else ("cancelled" if run_state == "cancelled" else "failed")
            )
        elif run_state == "in_doubt":
            lane_state = "in_doubt"
        elif run_state == "paused":
            lane_state = "paused"
        elif matched_slot is not None:
            phase = str(matched_slot.get("sandbox_phase") or "").strip().lower()
            last_action = str(matched_slot.get("last_action") or "").strip().lower()
            if phase == "verifying":
                lane_state = "verifying"
            elif phase in {"preparing", "starting", "creating", "provisioning"} or "starting sandbox" in last_action:
                lane_state = "starting"
            else:
                lane_state = "running"
        elif matched_task is not None:
            tstate = str(matched_task.get("state") or matched_task.get("status") or "").strip().lower()
            if tstate == "verifying":
                lane_state = "verifying"
            elif tstate in {"starting", "preparing"}:
                lane_state = "starting"
            elif tstate in {"running", "active"}:
                lane_state = "running"
            elif tstate in {"queued", "pending", "planned", ""}:
                lane_state = "planned"
            else:
                lane_state = tstate
        elif matched_sandbox is not None and ar_phase is None:
            sstate = str(matched_sandbox.get("state") or "").strip().lower()
            if sstate in {"pending", "requested", "created", "starting", "creating", "provisioning"}:
                lane_state = "starting"
            elif sstate in {"ready", "running", "active"}:
                lane_state = "running"
            else:
                lane_state = "planned"
        else:
            lane_state = "planned"

        actors.append(
            {
                "assignment": actor_id,
                "actor_id": actor_id,
                "role": "worker",
                "state": lane_state,
                "limits": primary,
            }
        )
    return actors


def build_run_limits(
    record: Mapping[str, Any],
    *,
    operation_id: str | None = None,
    tasks: list[Mapping[str, Any]] | None = None,
    sandboxes: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a strict `RunLimitsProgress` response payload."""
    raw_budget = record.get("budget_usd")
    budget_micros: int | None = None
    if raw_budget is not None:
        parsed_budget = float(raw_budget)
        if parsed_budget > 0:
            budget_micros = int(round(parsed_budget * 1_000_000))

    spent = record.get("spent_usd")
    used_micros: int | None = int(round(float(spent) * 1_000_000)) if spent is not None else None
    raw_reserved = record.get("reserved_usd")
    reserved_micros = int(round(float(raw_reserved) * 1_000_000)) if raw_reserved is not None else 0
    raw_unknown_reserved = record.get("unknown_reserved_usd")
    unknown_reserved_micros = (
        int(round(float(raw_unknown_reserved) * 1_000_000))
        if raw_unknown_reserved is not None
        else 0
    )

    if budget_micros is not None and used_micros is not None:
        remaining_micros: int | None = max(0, budget_micros - used_micros)
        overshoot_micros: int | None = max(0, used_micros - budget_micros)
    else:
        remaining_micros = None
        overshoot_micros = None

    if used_micros is None:
        spend_state = "unavailable"
    elif budget_micros is None:
        spend_state = "metered"
    elif used_micros >= budget_micros:
        spend_state = "reached"
    else:
        spend_state = "ok"

    requested_wall_cap = int(record.get("wall_time_seconds") or 1200)
    cutoff = record.get("wall_cutoff")
    wall_cap = cutoff["cap_seconds"] if cutoff else requested_wall_cap
    max_tokens = record.get("maximum_tokens")
    raw_tokens = record.get("total_tokens")
    total_tokens = int(raw_tokens or 0)
    wall_used = cutoff["elapsed_ms"] // 1000 if cutoff else _wall_seconds_used(record)
    wall_state = "ok" if wall_used < wall_cap else "reached"

    primary: list[dict[str, Any]] = [
        {
            "dimension": "spend_micros",
            "unit": "micro_usd",
            "scope": "run",
            "requested_cap": budget_micros,
            "effective_cap": budget_micros,
            "cap": budget_micros,
            "used": used_micros,
            "reserved": reserved_micros,
            "unknown_reserved": unknown_reserved_micros,
            "remaining": remaining_micros,
            "overshoot": overshoot_micros,
            "state": spend_state,
            "action": "stop",
        },
        {
            "dimension": "wall_time_seconds",
            "unit": "seconds",
            "scope": "run",
            "requested_cap": requested_wall_cap,
            "effective_cap": wall_cap,
            "cap": wall_cap,
            "used": wall_used,
            "reserved": 0,
            "unknown_reserved": 0,
            "remaining": max(0, wall_cap - wall_used),
            "overshoot": max(0, wall_used - wall_cap),
            "state": wall_state,
            "action": "stop",
        },
    ]
    secondary: list[dict[str, Any]] = []
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    steps_total = meta.get("steps_total")
    if isinstance(steps_total, int) and not isinstance(steps_total, bool) and steps_total > 0:
        raw_settled = meta.get("steps_settled")
        steps_used = raw_settled if isinstance(raw_settled, int) and not isinstance(raw_settled, bool) else 0
        secondary.append(
            {
                "dimension": "steps",
                "unit": "steps",
                "scope": "run",
                "requested_cap": steps_total,
                "effective_cap": steps_total,
                "cap": steps_total,
                "used": steps_used,
                "reserved": 0,
                "unknown_reserved": 0,
                "remaining": max(0, steps_total - steps_used),
                "overshoot": max(0, steps_used - steps_total),
                "state": "ok" if steps_used < steps_total else "reached",
                "action": "stop",
            }
        )
    if max_tokens is not None:
        tok_cap = int(max_tokens)
        # A path that cannot meter tokens reports the cap as unavailable (never a false "ok" at 0).
        tok_measured = raw_tokens is not None and meta.get("tokens_measured") is not False
        tok_used = total_tokens if tok_measured else None
        secondary.append(
            {
                "dimension": "maximum_tokens",
                "unit": "tokens",
                "scope": "run",
                "requested_cap": tok_cap,
                "effective_cap": tok_cap,
                "cap": tok_cap,
                "used": tok_used,
                "reserved": 0,
                "unknown_reserved": 0,
                "remaining": max(0, tok_cap - total_tokens) if tok_measured else None,
                "overshoot": max(0, total_tokens - tok_cap) if tok_measured else None,
                "state": ("ok" if total_tokens < tok_cap else "reached") if tok_measured else "unavailable",
                "action": "stop",
            }
        )

    payload: dict[str, Any] = {
        "schema_version": LIMITS_SCHEMA_VERSION,
        "run_id": str(record["run_id"]),
        "revision": int(record["limits_revision"]),
        "sequence": int(record["limits_revision"]),
        "as_of_ms": utc_now_ms(),
        "status": str(record["state"]),
        "pause": dict(record["pause"]) if record.get("pause") is not None else None,
        "primary": primary,
        "secondary": secondary,
        "actors": _project_actor_lanes(record, primary, tasks=tasks, sandboxes=sandboxes),
        "allocation": {"parallel_workers": int(record.get("parallel_workers") or 1)},
        "history": list(record.get("limits_history") or []),
        "freshness": {"mode": "authoritative_local"},
        "funding": {
            "held": format_decimal_usd(raw_budget) if budget_micros is not None else None,
            "settled": format_decimal_usd(spent) if spent is not None else None,
            "currency": "USD",
        },
        "charge": format_opt_charge(spent, final=bool(record["accounting_final"])),
    }
    if operation_id is not None:
        payload["operation_id"] = operation_id
    return payload


def build_run_message(row: Mapping[str, Any]) -> dict[str, Any]:
    """Build a strict `RunMessage` response payload (`extra='forbid'`)."""
    doc: dict[str, Any] = {
        "message_id": str(row["message_id"]),
        "run_id": str(row["run_id"]),
        "thread_id": str(row["thread_id"]),
        "author": str(row["author"]),
        "kind": str(row["kind"]),
        "sequence": int(row["sequence"]),
        "body": dict(row["body"]),
        "state": dict(row["state"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }
    if row.get("reply_to_message_id") is not None:
        doc["reply_to_message_id"] = str(row["reply_to_message_id"])
    return doc


def build_run_message_page(
    items: list[dict[str, Any]], *, has_more: bool, next_cursor: str | None
) -> dict[str, Any]:
    """Build a strict `RunMessagePage` response payload (`extra='forbid'`)."""
    return {
        "items": items,
        "next_cursor": next_cursor,
        "has_more": bool(has_more),
        "availability": {"kind": "available"},
    }


def build_run_task_page(
    items: list[Mapping[str, Any]], *, has_more: bool, next_cursor: str | None
) -> dict[str, Any]:
    """Build a strict `RunTaskPage` response payload (`extra='forbid'`)."""
    doc: dict[str, Any] = {
        "items": [{"task_id": str(item["task_id"]), "state": str(item["state"])} for item in items],
        "has_more": bool(has_more),
    }
    if next_cursor is not None:
        doc["next_cursor"] = next_cursor
    return doc


def build_run_allocation(
    record: Mapping[str, Any],
    *,
    sandboxes: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a strict `RunAllocation` response payload (`extra='forbid'`)."""
    workers = max(1, int(record.get("parallel_workers") or 1))
    model = str(record["model"])
    sandbox_backend = resolve_sandbox_backend(record, sandboxes=sandboxes)
    digest = "sha256:" + hashlib.sha256(model.encode("utf-8")).hexdigest()
    actors: list[dict[str, Any]] = []
    for idx in range(1, workers + 1):
        actors.append(
            {
                "actor_id": f"worker-{idx}",
                "role": "worker",
                "launch": {
                    "inference": {"state": "assigned", "source": "default", "profile_id": model},
                    "sandbox": {"state": "assigned", "source": "default", "profile_id": sandbox_backend},
                },
                "placements": [
                    {"assignment_generation": 0, "profile_id": model, "profile_digest": digest}
                ],
                "replacements": 0,
                "usage": _build_usage_dict(record) if idx == 1 else _zero_usage(),
                "compute_metering": "not_metered",
                "compute_charge": None,
            }
        )
    return {
        "run_id": str(record["run_id"]),
        "menu_revision": record.get("menu_revision"),
        "final": bool(record["accounting_final"]),
        "actors": actors,
    }


def _sandbox_uptime(
    row: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> tuple[int | None, float | None]:
    """Compute live or frozen sandbox uptime (`uptime_ms`, `uptime_seconds`).

    Live sandboxes advance from `created_at` to `now`; destroyed sandboxes
    freeze at `destroyed_at - created_at`, and closed runs freeze at
    `closed_at - created_at`. Terminal sandboxes lacking a valid end timestamp
    return `(None, None)` (`missing_measurement_is_never_zero`).
    """
    created_dt = _parse_iso_datetime(row.get("created_at"))
    if created_dt is None:
        return None, None
    state_low = str(row.get("state") or "").strip().lower()
    sandbox_terminal = state_low in _TERMINAL_SANDBOX_STATES
    run_state = str(record.get("state") or "").strip().lower()
    run_terminal = run_state in _TERMINAL_STATES
    destroyed_dt = _parse_iso_datetime(row.get("destroyed_at"))
    run_closed_dt = _parse_iso_datetime(record.get("closed_at"))
    observed_dt = _parse_iso_datetime(row.get("observed_at"))

    if destroyed_dt is not None:
        end_dt: datetime | None = destroyed_dt
    elif run_closed_dt is not None and (sandbox_terminal or run_terminal):
        end_dt = run_closed_dt
    elif sandbox_terminal or run_terminal:
        end_dt = observed_dt
    else:
        end_dt = now or datetime.now(timezone.utc)

    if end_dt is None or end_dt < created_dt:
        return None, None
    elapsed_s = (end_dt - created_dt).total_seconds()
    return int(round(elapsed_s * 1000)), round(elapsed_s, 3)


def _sandbox_item_base(
    row: Mapping[str, Any],
    *,
    record: Mapping[str, Any] | None = None,
    role_override: str | None = None,
    actor_id_override: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    state = str(row["state"])
    state_low = state.strip().lower()
    is_pending = state_low in {"pending", "requested", "created", "starting"}
    resolved_role = role_override or str(row["role"])
    uptime_ms, uptime_seconds = _sandbox_uptime(row, record or {}, now=now)
    item: dict[str, Any] = {
        "sandbox_id": str(row["sandbox_id"]),
        "role": resolved_role,
        "state": state,
        "image": {"status": "not_applicable"},
        "cpu_millis": int(row["cpu_millis"]),
        "memory_bytes": int(row["memory_bytes"]),
        "created": _sandbox_moment(row.get("created_at"), pending=is_pending),
        "ready": _sandbox_moment(row.get("ready_at"), pending=is_pending),
        "destroyed": _sandbox_moment(
            row.get("destroyed_at"), pending=state_low not in _TERMINAL_SANDBOX_STATES
        ),
        "observation": "current",
        "observed_at": row.get("observed_at"),
        "uptime_ms": uptime_ms,
        "uptime_seconds": uptime_seconds,
    }
    actor_id = actor_id_override or (
        str(row.get("actor_id") or "").strip() or ("seed" if resolved_role == "seed" else None)
    )
    if actor_id:
        item["actor_id"] = actor_id
    if row.get("provider"):
        item["provider"] = str(row["provider"])
    if row.get("profile") is not None:
        item["profile"] = dict(row["profile"])
    return item


def build_run_sandboxes(
    record: Mapping[str, Any],
    sandboxes: list[Mapping[str, Any]],
    *,
    tasks: list[Mapping[str, Any]] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a strict `RunSandboxes` response payload."""
    seed_ctx = _seed_stage_context(record, tasks=tasks, sandboxes=sandboxes)
    items: list[dict[str, Any]] = []
    for row in sandboxes:
        sb_id = str(row.get("sandbox_id") or "")
        role_override: str | None = None
        actor_override: str | None = None
        if seed_ctx.seed_sandbox_id and sb_id == seed_ctx.seed_sandbox_id:
            role_override = "seed"
            actor_override = "seed"
        items.append(
            _sandbox_item_base(
                row,
                record=record,
                role_override=role_override,
                actor_id_override=actor_override,
                now=now,
            )
        )
    closure = RunClosureState.from_record(record)
    return {
        "teardown": "complete" if closure.cleanup_complete else "pending",
        "items": items,
    }


def build_run_report(
    record: Mapping[str, Any], *, sandboxes: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Build a strict `RunReport` response payload."""
    closure = RunClosureState.from_record(record)
    spent = record.get("spent_usd")
    accounting_final = closure.accounting_final
    total_money = format_money(spent) if spent is not None else None
    usage = _build_usage_dict(record)
    report_sandboxes: list[dict[str, Any]] = []
    for row in sandboxes:
        base = _sandbox_item_base(row, record=record)
        base["usage"] = dict(row.get("usage") or _zero_usage())
        base["prepared"] = _sandbox_moment(row.get("ready_at"))
        base["compute_metering"] = "not_metered"
        base["compute_charge"] = None
        if base.get("uptime_ms") is not None:
            base["lifetime_ms"] = base["uptime_ms"]
        report_sandboxes.append(base)

    best_score = record.get("best_score")
    summary = record.get("result_summary") or {}
    rollouts = (
        [
            {
                "rollout_id": f"rol_{str(record['run_id'])[4:]}",
                "status": "completed",
                "seed": 0,
                "actor_id": "worker-1",
                "reward": float(best_score),
                "provider": str(record["provider"]),
            }
        ]
        if best_score is not None
        else []
    )
    wall_ms = (
        int(round(float(summary["wall_seconds"]) * 1000))
        if isinstance(summary.get("wall_seconds"), (int, float))
        else None
    )
    return {
        "run_id": str(record["run_id"]),
        "settlement": {
            "status": "settled" if accounting_final else "pending",
            "total": total_money,
            "gateway": total_money,
            "rollout": None,
            "other": None,
        },
        "attribution": "attributed" if accounting_final else "pending",
        "by_model": [{"provider": str(record["provider"]), "model": str(record["model"]), **usage}],
        "by_role": [{"role": "worker", **usage}],
        "sandboxes": report_sandboxes,
        "teardown": "complete" if bool(record["cleanup_complete"]) else "pending",
        "unattributed": _zero_usage(),
        "scoring": _zero_usage(),
        "sandbox_compute": "not_metered",
        "rollout_compute": "attributed" if accounting_final else "pending",
        "compute_by_provider": [],
        "reward": {
            "status": "scored" if best_score is not None else "no_rollouts",
            "best": float(best_score) if best_score is not None else None,
            "rollouts": rollouts,
        },
        "timings": {
            "created_at": str(record["created_at"]),
            "closed": _sandbox_moment(
                record.get("closed_at"), pending=not bool(record["execution_closed"])
            ),
            "accounting_final": _sandbox_moment(
                record.get("closed_at") if accounting_final else None,
                pending=not accounting_final,
            ),
            "executing_ms": wall_ms,
            "settling_ms": 0 if accounting_final else None,
        },
    }


def build_run_snapshot_bundle(
    snapshot_data: Mapping[str, Any],
    *,
    research_log: Mapping[str, Any],
    visuals: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build a single sequence-fenced `/v1/runs/{run_id}/snapshot` response payload."""
    record = snapshot_data["run"]
    run_state = str(record.get("state") or "").strip().lower()

    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    ar_phase = ARPhase.parse(metadata.get("ar_phase"))
    raw_tasks = list(snapshot_data.get("tasks") or [])
    if run_state in {"completed", "failed", "cancelled"}:
        terminal_task_state = "completed" if run_state == "completed" else "aborted"
        raw_tasks = [
            {**row, "state": "aborted" if ar_phase is ARPhase.SEED else terminal_task_state}
            if str(row.get("state") or "").strip().lower()
            in {"running", "queued", "pending", "active"}
            else row
            for row in raw_tasks
        ]

    raw_sandboxes = list(snapshot_data.get("sandboxes") or ())
    seed_ctx = _seed_stage_context(record, tasks=raw_tasks, sandboxes=raw_sandboxes)
    raw_live_slots = metadata.get("live_slots")
    live_slots = (
        [
            dict(entry) for entry in raw_live_slots
            if isinstance(entry, Mapping) and not (seed_ctx.seed_done and _is_seed_slot(entry))
        ]
        if (isinstance(raw_live_slots, list) and run_state not in _TERMINAL_STATES)
        else []
    )
    eval_progress_obj = EvaluationProgress.parse(metadata.get("evaluation_progress"))
    eval_progress_payload = eval_progress_obj.to_payload() if eval_progress_obj is not None else None

    events_page = build_event_page(
        [build_run_event(row) for row in (snapshot_data.get("events") or ())],
        has_more=bool(snapshot_data.get("events_has_more", False)),
        next_cursor=snapshot_data.get("events_next_cursor"),
        resume_cursor=snapshot_data.get("events_resume_cursor"),
    )
    tasks_page = build_run_task_page(
        raw_tasks,
        has_more=bool(snapshot_data.get("tasks_has_more", False)),
        next_cursor=snapshot_data.get("tasks_next_cursor"),
    )
    sandboxes_doc = build_run_sandboxes(record, raw_sandboxes, tasks=raw_tasks)
    outputs_page = build_output_page(
        [build_run_output(row) for row in (snapshot_data.get("outputs") or ())],
        has_more=bool(snapshot_data.get("outputs_has_more", False)),
        next_cursor=snapshot_data.get("outputs_next_cursor"),
    )
    messages_page = build_run_message_page(
        [build_run_message(row) for row in (snapshot_data.get("messages") or ())],
        has_more=bool(snapshot_data.get("messages_has_more", False)),
        next_cursor=snapshot_data.get("messages_next_cursor"),
    )
    return {
        "snapshot_seq": int(snapshot_data.get("snapshot_seq") or 0),
        "last_event_at": snapshot_data.get("last_event_at"),
        "run": build_run_snapshot(record),
        "limits": build_run_limits(record, tasks=raw_tasks, sandboxes=raw_sandboxes),
        "allocation": build_run_allocation(record, sandboxes=raw_sandboxes),
        "tasks": tasks_page,
        "sandboxes": sandboxes_doc,
        "research_log": dict(research_log),
        "events": events_page,
        "objective_measurements": [build_run_event(row) for row in (snapshot_data.get("objective_measurements") or ())],
        "temper_firing_events": [build_run_event(row) for row in (snapshot_data.get("temper_firing_events") or ())],
        "outputs": outputs_page,
        "messages": messages_page,
        "visuals": dict(visuals) if visuals is not None else None,
        "live_slots": live_slots,
        "evaluation_progress": eval_progress_payload,
        "ar_phase": ar_phase.to_payload() if ar_phase is not None else None,
        "temper_boxes": list(snapshot_data.get("temper_boxes") or ()),
    }
