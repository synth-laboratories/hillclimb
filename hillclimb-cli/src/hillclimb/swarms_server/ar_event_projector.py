"""Autoresearch event projection and per-slot sandbox lifecycle helpers."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..ar_phase import AR_PHASE_EVENT, ARPhase
from ..candidate_handoff import (
    CANDIDATE_HANDOFF,
    DRAIN_ACTOR_EVENT,
    WALL_DRAIN_EVENT,
    CandidateHandoff,
    best_handoff,
    drain_actor_outcomes,
)
from ..evaluation_progress import (
    EVALUATION_PROGRESS_EVENT,
    EvaluationProgress,
    merge_evaluation_progress,
)
from ..objective_measurements import OBJECTIVE_MEASURED
from ..research_work import RESEARCH_EVENT
from .checkpoint_artifacts import project_research_evidence, publish_checkpoint_artifacts
from .store import SwarmsStore
from .wire import utc_now_rfc3339

if TYPE_CHECKING:
    from .executor import LiveRun

__all__ = [
    "_SLOT_PROGRESS_FIELDS",
    "_close_remaining_slot_sandboxes",
    "_is_num",
    "_is_seed_slot_row",
    "_make_ar_event_handler",
    "_sandbox_state_from_phase",
    "_sleep_interruptible",
]

_LOGGER = logging.getLogger(__name__)
_TERMINAL_SANDBOX_STATES = frozenset({"destroyed", "retained", "stopped", "terminated", "failed"})

_SLOT_PROGRESS_FIELDS = (
    "slot_tag",
    "role",
    "model",
    "step",
    "sandbox_phase",
    "sandbox_id",
    "sandbox_backend",
    "last_action",
    "turns",
    "elapsed_seconds",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "total_tokens",
    "cost_usd",
    "public_score",
    "public_episodes",
    "public_attempt",
)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_seed_slot_row(row: Mapping[str, Any]) -> bool:
    return (
        str(row.get("slot_tag") or "").strip().lower() == "seed"
        or str(row.get("role") or "").strip().lower() == "seed"
    )


def _sandbox_state_from_phase(phase: str) -> str:
    low = phase.strip().lower()
    if low in {"starting", "preparing", "creating", "provisioning"}:
        return "starting"
    if low in {"agent", "running", "verifying"}:
        return "running"
    return "ready"


def _sleep_interruptible(live: LiveRun, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not live.stop_event.is_set():
        while live.pause_event.is_set() and not live.stop_event.is_set():
            time.sleep(0.02)
        time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))


def _close_remaining_slot_sandboxes(
    store: SwarmsStore,
    run_id: str,
    *,
    exclude_sandbox_id: str,
    closed_at: str,
) -> None:
    """Freeze any non-terminal per-slot sandboxes on run closeout."""
    for row in store.list_sandboxes(run_id):
        sb_id = str(row.get("sandbox_id") or "")
        if not sb_id or sb_id == exclude_sandbox_id:
            continue
        if str(row.get("state") or "").strip().lower() in _TERMINAL_SANDBOX_STATES:
            continue
        store.upsert_sandbox(
            run_id=run_id,
            sandbox_id=sb_id,
            role=str(row.get("role") or "worker"),
            state="destroyed",
            provider=str(row.get("provider") or "local"),
            created_at=row.get("created_at"),
            ready_at=row.get("ready_at"),
            destroyed_at=closed_at,
            observed_at=closed_at,
        )


def _make_ar_event_handler(
    *,
    store: SwarmsStore,
    emit_event: Callable[..., dict[str, Any]],
    run_id: str,
    live: LiveRun,
    step_delay: float,
    track_steps: bool = False,
    run_dir: Path | None = None,
) -> Callable[[Mapping[str, object]], None]:
    """Create the stateful AR event projector writing into `SwarmsStore` and SSE."""
    active_step: str | None = None
    seed_finished = False
    slot_sandboxes: dict[str, str] = {}

    def _merge_meta(patch: Mapping[str, Any]) -> dict[str, Any] | None:
        return {**dict(cur.get("metadata") or {}), **patch} if (cur := store.get_run(run_id)) is not None else None

    def _close_slot_sandbox(sb_id: str, *, expected_role: str | None = None) -> None:
        if not sb_id:
            return
        existing = next(
            (s for s in store.list_sandboxes(run_id) if str(s.get("sandbox_id") or "") == sb_id),
            None,
        )
        if existing is None:
            return
        if expected_role is not None and str(existing.get("role") or "").strip().lower() != expected_role:
            return
        if str(existing.get("state") or "").strip().lower() in _TERMINAL_SANDBOX_STATES:
            return
        now_ts = utc_now_rfc3339()
        store.upsert_sandbox(
            run_id=run_id,
            sandbox_id=sb_id,
            role=str(existing.get("role") or "worker"),
            state="destroyed",
            provider=str(existing.get("provider") or "local"),
            created_at=existing.get("created_at"),
            ready_at=existing.get("ready_at"),
            destroyed_at=now_ts,
            observed_at=now_ts,
        )

    def _upsert_slot_sandbox(
        *,
        slot_tag: str,
        slot_data: Mapping[str, Any],
        run_record: Mapping[str, Any],
    ) -> None:
        sb_id = str(slot_data.get("sandbox_id") or "").strip()
        if not sb_id:
            return
        if slot_tag:
            slot_sandboxes[slot_tag] = sb_id
        role_raw = str(slot_data.get("role") or "").strip().lower()
        sb_role = "seed" if (slot_tag.lower() == "seed" or role_raw == "seed") else (role_raw or "worker")
        phase = str(slot_data.get("sandbox_phase") or "")
        sb_state = _sandbox_state_from_phase(phase)
        now_ts = utc_now_rfc3339()
        ready_at = None if sb_state == "starting" else now_ts
        cfg = run_record.get("config") if isinstance(run_record.get("config"), Mapping) else {}
        sb_provider = (
            str(slot_data.get("sandbox_backend") or "").strip()
            or str(cfg.get("sandbox_backend") or "").strip()
            or str(run_record.get("provider") or "").strip()
            or "local"
        )
        store.upsert_sandbox(
            run_id=run_id,
            sandbox_id=sb_id,
            role=sb_role,
            state=sb_state,
            provider=sb_provider,
            created_at=now_ts,
            ready_at=ready_at,
            observed_at=now_ts,
        )

    def _handle(ev: Mapping[str, object]) -> None:
        nonlocal active_step, seed_finished
        kind = str(ev.get("kind") or "update")
        persisted_live_slots: list[dict[str, Any]] | None = None
        matched_slot_row: dict[str, Any] | None = None
        if kind == "started":
            seed_finished = True
            store.upsert_task(run_id, "seed", "completed")
            if seed_sb_id := slot_sandboxes.pop("seed", None):
                _close_slot_sandbox(seed_sb_id, expected_role="seed")
            started_updates: dict[str, Any] = {}
            if _is_num(ev.get("seed_score")):
                started_updates["seed_score"] = float(ev["seed_score"])
            if (cur := store.get_run(run_id)) is not None:
                cur_meta = dict(cur.get("metadata") or {})
                if isinstance(rl := ev.get("live_slots"), list):
                    persisted_live_slots = [
                        dict(r) for r in rl
                        if isinstance(r, Mapping) and not _is_seed_slot_row(r)
                    ]
                    cur_meta["live_slots"] = persisted_live_slots
                    started_updates["metadata"] = cur_meta
                elif isinstance(existing_slots := cur_meta.get("live_slots"), list):
                    pruned = [
                        dict(r) for r in existing_slots
                        if isinstance(r, Mapping) and not _is_seed_slot_row(r)
                    ]
                    if len(pruned) != len(existing_slots):
                        persisted_live_slots = pruned
                        cur_meta["live_slots"] = pruned
                        started_updates["metadata"] = cur_meta
            if started_updates:
                store.update_run(run_id, **started_updates)
        elif track_steps and kind == "step_started":
            rt = f"step-{int(ev.get('step') or 0)}"
            if active_step is not None and active_step != rt:
                store.upsert_task(run_id, active_step, "completed")
            store.upsert_task(run_id, rt, "running")
            active_step = rt
            if step_delay > 0:
                _sleep_interruptible(live, step_delay)
        elif track_steps and kind in {"step_end", "step_completed", "wave_end", "wave_completed"}:
            done = f"step-{int(ev['step'])}" if _is_num(ev.get("step")) else active_step
            if done is not None:
                store.upsert_task(run_id, done, "completed")
                active_step = None if active_step == done else active_step
        elif kind == "slot_progress":
            tag = str(ev.get("slot_tag") or "").strip()
            record = store.get_run(run_id)
            if record is None or record["execution_closed"]:
                return
            metadata = dict(record.get("metadata") or {})
            ar_phase = ARPhase.parse(metadata.get("ar_phase"))
            is_seed_tag = tag.lower() == "seed" or str(ev.get("role") or "").strip().lower() == "seed"
            if is_seed_tag and (seed_finished or (ar_phase is not None and ar_phase is not ARPhase.SEED)):
                return
            slot_patch = {k: ev[k] for k in _SLOT_PROGRESS_FIELDS if k in ev}
            if tag and "slot_tag" not in slot_patch:
                slot_patch["slot_tag"] = tag
            if isinstance(slots := ev.get("live_slots"), list):
                persisted_live_slots = [dict(row) for row in slots if isinstance(row, Mapping)]
                if tag:
                    for idx, row in enumerate(persisted_live_slots):
                        if str(row.get("slot_tag") or "").strip() == tag:
                            merged_row = {
                                **row,
                                **{k: v for k, v in slot_patch.items() if k not in row or row[k] is None},
                            }
                            persisted_live_slots[idx] = merged_row
                            matched_slot_row = merged_row
                            break
                metadata["live_slots"] = persisted_live_slots
                if not store.update_run(run_id, only_open=True, metadata=metadata):
                    return
            elif tag and slot_patch:
                cur_slots = [
                    dict(row) for row in (metadata.get("live_slots") or ())
                    if isinstance(row, Mapping)
                ]
                updated_existing = False
                for idx, row in enumerate(cur_slots):
                    if str(row.get("slot_tag") or "").strip() == tag:
                        merged_row = {**row, **slot_patch}
                        cur_slots[idx] = merged_row
                        matched_slot_row = merged_row
                        updated_existing = True
                        break
                if not updated_existing:
                    matched_slot_row = dict(slot_patch)
                    cur_slots.append(matched_slot_row)
                persisted_live_slots = cur_slots
                metadata["live_slots"] = persisted_live_slots
                if not store.update_run(run_id, only_open=True, metadata=metadata):
                    return
            if tag:
                store.upsert_task(run_id, tag, "running")
            _upsert_slot_sandbox(
                slot_tag=tag,
                slot_data=matched_slot_row or slot_patch or ev,
                run_record=record,
            )
        elif kind == "temper_transition" and isinstance(tp := ev.get("temper"), Mapping):
            if (m := _merge_meta({"temper": dict(tp)})) is not None:
                store.update_run(run_id, metadata=m)
        elif kind == "settled":
            tag = str(ev.get("slot_tag") or f"step-{ev.get('step')}")
            store.upsert_task(run_id, tag, str(ev.get("eval_status") or "completed"))
            settled_sb_id = str(ev.get("sandbox_id") or "").strip() or slot_sandboxes.pop(tag, "")
            if settled_sb_id:
                _close_slot_sandbox(settled_sb_id)
            if track_steps and ev.get("actors_active") == 0 and active_step is not None:
                store.upsert_task(run_id, active_step, "completed")
                active_step = None
            updates: dict[str, Any] = {}
            if isinstance(ev.get("rollouts_completed"), int):
                updates["metric_calls"] = int(ev["rollouts_completed"])
            if isinstance(ev.get("input_tokens"), int) and not isinstance(ev.get("input_tokens"), bool):
                updates["input_tokens"] = int(ev["input_tokens"])
            if isinstance(ev.get("cached_tokens"), int) and not isinstance(ev.get("cached_tokens"), bool):
                updates["cached_tokens"] = int(ev["cached_tokens"])
            if isinstance(ev.get("output_tokens"), int) and not isinstance(ev.get("output_tokens"), bool):
                updates["output_tokens"] = int(ev["output_tokens"])
            if isinstance(ev.get("total_tokens"), int):
                updates["total_tokens"] = int(ev["total_tokens"])
            if isinstance(ev.get("spent_micros"), int):
                updates["spent_usd"] = int(ev["spent_micros"]) / 1_000_000.0
            meta_patch: dict[str, Any] = {}
            if isinstance(mu := ev.get("model_usage"), list) and mu:
                mu_rows = [dict(r) for r in mu if isinstance(r, Mapping)]
                meta_patch["model_usage"] = mu_rows
                if "spent_usd" not in updates or updates["spent_usd"] == 0.0:
                    mu_cost_sum = sum(
                        float(r["cost_usd"])
                        for r in mu_rows
                        if isinstance(r.get("cost_usd"), (int, float))
                        and not isinstance(r.get("cost_usd"), bool)
                        and math.isfinite(float(r["cost_usd"]))
                        and float(r["cost_usd"]) > 0.0
                    )
                    if mu_cost_sum > 0.0:
                        updates["spent_usd"] = round(mu_cost_sum, 6)
            if isinstance(tp := ev.get("temper"), Mapping):
                meta_patch["temper"] = dict(tp)
            if isinstance(rl := ev.get("live_slots"), list):
                meta_patch["live_slots"] = [dict(r) for r in rl if isinstance(r, Mapping)]
            if meta_patch and (cur := store.get_run(run_id)) is not None:
                updates["metadata"] = {**dict(cur.get("metadata") or {}), **meta_patch}
            if updates:
                store.update_run(run_id, **updates)
            if track_steps and step_delay > 0:
                _sleep_interruptible(live, step_delay)
        elif kind == "champion_promoted" and _is_num(ev.get("val_score")):
            store.update_run(run_id, best_score=float(ev["val_score"]))  # type: ignore[arg-type]

        if kind == "candidate_handoff":
            handoff = CandidateHandoff.parse(ev)
            if handoff is not None and (record := store.get_run(run_id)) is not None and not record["execution_closed"]:
                handoff = replace(handoff, policy_output_id=None, report_output_id=None)
                if run_dir is not None:
                    try:
                        handoff = publish_checkpoint_artifacts(store, run_id, run_dir, handoff)
                    except (OSError, ValueError) as exc:
                        _LOGGER.warning("Could not pin public checkpoint for %s: %s", run_id, exc)
                metadata = dict(record.get("metadata") or {})
                current = CandidateHandoff.parse(metadata.get("best_public_checkpoint"))
                best = best_handoff(current, handoff)
                if store.update_run(
                    run_id,
                    only_open=True,
                    metadata={**metadata, "best_public_checkpoint": best.to_payload()},
                ):
                    emit_event(run_id, kind=CANDIDATE_HANDOFF, payload=handoff.to_payload())
        elif kind == "research":
            research = {key: value for key, value in ev.items() if key in (
                "schema_version", "revision", "closed", "objectives", "tasks", "measurements",
                "evaluations", "milestones", "findings", "attempts", "message_counts", "candidates", "changes", "coordination",
                "experiments", "trials", "handoffs",
            )}
            record = store.get_run(run_id)
            if (record is not None and not record.get("execution_closed")
                    and type(research.get("revision")) is int and research["revision"] > store.research_revision(run_id)):
                if run_dir is not None:
                    project_research_evidence(store, run_id, run_dir, research)
                emit_event(run_id, kind=RESEARCH_EVENT, original_kind=kind, payload=research)
        elif kind == "drain_requested":
            drain = {key: ev[key] for key in ("stop_reason", "requested_at_ms", "deadline_ms", "active_lanes")}
            drain["actors"] = {}
            if isinstance(ev.get("targets"), list):
                drain["targets"] = ev["targets"]
            if (metadata := _merge_meta({"wall_drain": drain})) is not None and store.update_run(
                run_id, only_open=True, metadata=metadata,
            ):
                emit_event(run_id, kind=WALL_DRAIN_EVENT, original_kind=kind, payload=drain)
        elif kind == "drain_actor_status":
            current = store.get_run(run_id)
            metadata = dict(current.get("metadata") or {}) if current is not None else {}
            drain = metadata.get("wall_drain")
            tag, stage = ev.get("slot_tag"), ev.get("stage")
            if (
                isinstance(drain, Mapping) and drain.get("requested_at_ms") == ev.get("requested_at_ms")
                and isinstance(tag, str) and tag and stage in ("delivered", "acknowledged")
                and ("targets" not in drain or tag in drain["targets"])
            ):
                actors = dict(drain.get("actors") or {})
                if actors.get(tag) == {"delivered": None, "acknowledged": "delivered"}[stage]:
                    actors[tag] = stage
                    updated = {**drain, "actors": actors}
                    if store.update_run(run_id, only_open=True, metadata={**metadata, "wall_drain": updated}):
                        emit_event(run_id, kind=DRAIN_ACTOR_EVENT, original_kind=kind, payload={
                            **updated, "slot_tag": tag, "stage": stage,
                        })
        elif kind == "drain_finished":
            metadata = dict((store.get_run(run_id) or {}).get("metadata") or {})
            drain = metadata.get("wall_drain")
            if (
                isinstance(drain, Mapping) and drain.get("requested_at_ms") == ev.get("requested_at_ms")
                and "actor_outcomes" not in drain
            ):
                outcomes = drain_actor_outcomes(ev)
                updated = {**drain, "actor_outcomes": outcomes}
                if store.update_run(run_id, only_open=True, metadata={**metadata, "wall_drain": updated}):
                    emit_event(run_id, kind=DRAIN_ACTOR_EVENT, original_kind=kind, payload=updated)
        elif kind == "ar_phase":
            phase = ARPhase.parse(ev)
            if phase is None or (record := store.get_run(run_id)) is None:
                return
            metadata = dict(record.get("metadata") or {})
            previous = ARPhase.parse(metadata.get("ar_phase"))
            if previous is not None and phase <= previous:
                return
            payload = phase.to_payload()
            if previous is ARPhase.SEED or phase > ARPhase.SEED:
                seed_finished = True
                if seed_sb_id := slot_sandboxes.pop("seed", None):
                    _close_slot_sandbox(seed_sb_id, expected_role="seed")
            if previous is ARPhase.SEED and isinstance(slots := metadata.get("live_slots"), list):
                metadata["live_slots"] = [
                    row for row in slots if isinstance(row, Mapping) and not _is_seed_slot_row(row)
                ]
            if store.update_run(run_id, only_open=True, metadata={**metadata, "ar_phase": payload}):
                if phase is ARPhase.AWAITING_SEARCH:
                    store.upsert_task(run_id, "seed", "completed")
                emit_event(run_id, kind=AR_PHASE_EVENT, original_kind=kind, payload=payload)
        elif kind == "evaluation_progress":
            progress = EvaluationProgress.parse(ev)
            if progress is not None and (record := store.get_run(run_id)) is not None:
                metadata = dict(record.get("metadata") or {})
                current_ep = EvaluationProgress.parse(metadata.get("evaluation_progress"))
                merged_ep = merge_evaluation_progress(current_ep, progress)
                if store.update_run(
                    run_id,
                    only_open=True,
                    metadata={**metadata, "evaluation_progress": merged_ep.to_payload()},
                ):
                    emit_event(
                        run_id,
                        kind=EVALUATION_PROGRESS_EVENT,
                        original_kind=kind,
                        payload=merged_ep.to_payload(),
                    )
        elif kind == "objective_measured":
            emit_event(run_id, kind=OBJECTIVE_MEASURED, original_kind=kind, payload={
                key: ev[key] for key in (
                    "schema_version", "objective_id", "value", "split",
                    "measurement_kind", "evidence_id", "unit",
                ) if key in ev
            })
        elif kind == "slot_progress":
            extra_fields: dict[str, Any] = {
                k: v for k, v in ev.items()
                if k not in {"kind", "run_id", "seq"} and isinstance(v, (str, int, float, bool, type(None)))
            }
            if matched_slot_row is not None:
                for k in _SLOT_PROGRESS_FIELDS:
                    if k in matched_slot_row and (k not in extra_fields or extra_fields[k] is None):
                        val = matched_slot_row[k]
                        if isinstance(val, (str, int, float, bool, type(None))):
                            extra_fields[k] = val
            payload_doc: dict[str, Any] = dict(extra_fields)
            if persisted_live_slots is not None:
                payload_doc["live_slots"] = persisted_live_slots
            emit_event(
                run_id,
                kind="run.slot_progress",
                original_kind=kind,
                payload=payload_doc,
                extra=extra_fields,
            )
        elif kind == "started":
            extra_fields = {
                k: v for k, v in ev.items()
                if k not in {"kind", "run_id", "seq"} and isinstance(v, (str, int, float, bool, type(None)))
            }
            payload_doc = {"live_slots": persisted_live_slots} if persisted_live_slots is not None else None
            emit_event(
                run_id,
                kind="run.started",
                original_kind=kind,
                payload=payload_doc,
                extra=extra_fields,
            )
        elif kind != "completed":
            emit_event(
                run_id,
                kind=f"run.{kind}",
                original_kind=kind,
                extra={
                    k: v for k, v in ev.items()
                    if k not in {"kind", "run_id", "seq"} and isinstance(v, (str, int, float, bool, type(None)))
                },
            )

    return _handle
