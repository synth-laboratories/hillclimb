"""Project workers and sandbox placement from Synth v1."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Optional

from .synth_v1_sandboxes import (
    _extract_sandboxes_from_synth_v1 as _extract_sandboxes_from_synth_v1,
)
from .synth_v1_sandboxes import _parse_iso_ts as _parse_iso_ts
from .synth_v1_sandboxes import _sandbox_live_sort_key as _sandbox_live_sort_key
from .tui_model import (
    MAX_RUN_LIST_ITEMS,
    FieldAvailability,
    SandboxSnapshot,
    WorkerLifecycleState,
    WorkerSnapshot,
    parse_worker_lifecycle_state,
)

__all__ = []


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
        owners = (
            sb.actor_ids if sb.actor_ids else ((sb.actor_id,) if sb.actor_id else ())
        )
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
        projected_sandboxes, _, _ = _extract_sandboxes_from_synth_v1(
            sandboxes, allocation=allocation
        )
    by_placement, by_assignment, by_actor = _resolve_worker_sandbox_placements(
        projected_sandboxes
    )

    alloc_by_actor: dict[str, Mapping[str, Any]] = {}
    placement_hints_by_actor: dict[str, tuple[Optional[str], Optional[str]]] = {}
    if isinstance(allocation, Mapping) and isinstance(allocation.get("actors"), list):
        for actor in allocation["actors"][:MAX_RUN_LIST_ITEMS]:
            if isinstance(actor, Mapping):
                aid = str(actor.get("actor_id") or "").strip()
                if aid:
                    alloc_by_actor[aid] = actor
                    placements = actor.get("placements")
                    if (
                        isinstance(placements, list)
                        and placements
                        and isinstance(placements[-1], Mapping)
                    ):
                        latest = placements[-1]
                        p_digest = (
                            str(latest.get("profile_digest") or "").strip() or None
                        )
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
        owners = (
            sb.actor_ids if sb.actor_ids else ((sb.actor_id,) if sb.actor_id else ())
        )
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
        expected_digest, expected_profile_id = placement_hints_by_actor.get(
            wid, (None, None)
        )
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
                    sb,
                    expected_digest=expected_digest,
                    expected_profile_id=expected_profile_id,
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
                            sb,
                            expected_digest=expected_digest,
                            expected_profile_id=expected_profile_id,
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
                if not w.state.is_terminal and (
                    w.sandbox_id in live_sbx_ids or w.sandbox_id not in known_sbx_ids
                ):
                    owners_by_sbx.setdefault(w.sandbox_id, set()).add(actor_key)
        finalized: list[WorkerSnapshot] = []
        for actor_key, w in zip(actor_keys, raw_workers):
            sb_id = w.sandbox_id
            shared_with: tuple[str, ...] = ()
            if sb_id and not w.state.is_terminal and sb_id in owners_by_sbx:
                peers = sorted(a for a in owners_by_sbx[sb_id] if a != actor_key)
                if peers:
                    shared_with = tuple(peers)
            is_shared = bool(
                w.sandbox_shared or shared_with or (sb_id and counts.get(sb_id, 0) > 1)
            )
            if shared_with != w.sandbox_shared_with or is_shared != w.sandbox_shared:
                w = replace(
                    w, sandbox_shared_with=shared_with, sandbox_shared=is_shared
                )
            finalized.append(w)
        return tuple(finalized)

    latest_task_by_actor: dict[str, tuple[str, str]] = {}
    seed_task_state = ""
    if isinstance(tasks, Mapping) and isinstance(tasks.get("items"), list):
        for item in tasks["items"][:MAX_RUN_LIST_ITEMS]:
            if not isinstance(item, Mapping):
                continue
            raw_tid = str(item.get("task_id") or item.get("id") or "").strip()
            raw_tstate = (
                str(item.get("state") or item.get("status") or "").strip().lower()
            )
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
                s_phase = (
                    str(getattr(slot, "sandbox_phase", "") or "").strip().lower()
                    or None
                )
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
        if (
            isinstance(placements, list)
            and placements
            and isinstance(placements[-1], Mapping)
        ):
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
                m
                for m in (
                    _extract_alloc_model_profile(a) for a in alloc_by_actor.values()
                )
                if m is not None
            }
            if len(distinct_models) == 1:
                run_level_model_profile = next(iter(distinct_models))

    def _lookup_alloc(
        aid: str, assignment: Optional[str] = None
    ) -> Optional[Mapping[str, Any]]:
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

    def _actor_model_profile(
        aid: str, assignment: Optional[str] = None
    ) -> Optional[str]:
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
            if (
                isinstance(placements, list)
                and placements
                and isinstance(placements[-1], Mapping)
            ):
                pid = placements[-1].get("placement_id") or placements[-1].get(
                    "assignment_id"
                )
                if isinstance(pid, str) and pid.strip():
                    return pid.strip()
        return None

    def _synthesized_seed_worker() -> Optional[WorkerSnapshot]:
        if not seed_running and not has_seed_slot:
            return None
        if seed_slot_phase == "verifying":
            raw_state: str | WorkerLifecycleState = "verifying"
        elif (
            seed_slot_phase in {"preparing", "starting", "creating", "provisioning"}
            and seed_task_state != "running"
        ):
            raw_state = "starting"
        elif seed_task_state:
            raw_state = seed_task_state
        else:
            raw_state = WorkerLifecycleState.RUNNING
        parsed_state = parse_worker_lifecycle_state(raw_state)
        resolved_sb, sb_ids, sb_shared = _pick_live_sandboxes(
            "seed", worker_state=parsed_state
        )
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

    if (
        isinstance(limits, Mapping)
        and isinstance(limits.get("actors"), list)
        and limits["actors"]
    ):
        freshness = limits.get("freshness")
        local_seed_stage = (
            (seed_running or has_seed_slot)
            and isinstance(freshness, Mapping)
            and freshness.get("mode") == "authoritative_local"
        )
        for idx, actor in enumerate(limits["actors"][:MAX_RUN_LIST_ITEMS]):
            if not isinstance(actor, Mapping):
                continue
            wid = str(
                actor.get("actor_id") or actor.get("assignment") or f"actor-{idx + 1}"
            )
            assignment = str(actor.get("assignment") or "").strip() or None
            exp_id, task_state = latest_task_by_actor.get(wid, ("—", ""))
            if exp_id == "—" and assignment and "/" in assignment:
                exp_id = assignment.split("/", 1)[1].strip() or "—"
            model_profile = _actor_model_profile(wid, assignment=assignment)
            role_str = str(
                actor.get("role")
                or ("seed" if wid.strip().lower() == "seed" else "worker")
            )
            is_seed_actor = (
                role_str.strip().lower() == "seed" or wid.strip().lower() == "seed"
            )
            if is_seed_actor:
                if exp_id == "—":
                    exp_id = "seed"
                raw_actor_state = (
                    actor.get("state")
                    or seed_task_state
                    or WorkerLifecycleState.RUNNING
                )
                worker_state = parse_worker_lifecycle_state(raw_actor_state)
            else:
                worker_state = parse_worker_lifecycle_state(
                    (task_state or WorkerLifecycleState.PENDING)
                    if local_seed_stage
                    else actor.get("state") or WorkerLifecycleState.RUNNING
                )
            placement_id = _actor_placement_id(wid, actor, assignment=assignment)
            actor_sb = str(actor.get("sandbox_id") or "").strip() or None
            sb_id, sb_ids, sb_shared = _pick_live_sandboxes(
                wid,
                worker_state=worker_state,
                assignment=assignment,
                placement_id=placement_id,
            )
            workers.append(
                WorkerSnapshot(
                    worker_id=wid,
                    role=role_str,
                    family=(
                        model_profile
                        or (
                            seed_slot_model
                            if is_seed_actor and seed_slot_model
                            else None
                        )
                        or "—"
                    ),
                    experiment_id=exp_id,
                    state=worker_state,
                    sandbox_id=actor_sb
                    or (seed_slot_sb if is_seed_actor and seed_slot_sb else None)
                    or sb_id,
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
        return _finalize_workers(
            workers, worker_actor_keys
        ), FieldAvailability.AVAILABLE

    if alloc_by_actor:
        for wid, actor in alloc_by_actor.items():
            exp_id, tstate = latest_task_by_actor.get(wid, ("—", ""))
            role_str = str(actor.get("role") or "worker")
            placement_id = _actor_placement_id(wid, actor)
            worker_state = parse_worker_lifecycle_state(
                tstate or WorkerLifecycleState.RUNNING
            )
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
        return _finalize_workers(
            workers, worker_actor_keys
        ), FieldAvailability.AVAILABLE

    if isinstance(tasks, Mapping) and isinstance(tasks.get("items"), list):
        for idx, item in enumerate(tasks["items"][:MAX_RUN_LIST_ITEMS]):
            if not isinstance(item, Mapping):
                continue
            raw_tid = str(item.get("task_id") or item.get("id") or "").strip()
            is_seed_task = raw_tid.lower() == "seed"
            wid = (
                "seed"
                if is_seed_task
                else (_infer_actor_id_from_task(item) or f"task-{idx + 1}")
            )
            worker_state = parse_worker_lifecycle_state(
                item.get("state") or item.get("status") or WorkerLifecycleState.RUNNING
            )
            sb_id, sb_ids, sb_shared = _pick_live_sandboxes(
                wid, worker_state=worker_state
            )
            workers.append(
                WorkerSnapshot(
                    worker_id=wid,
                    role=str(
                        item.get("role") or ("seed" if is_seed_task else "worker")
                    ),
                    family=(
                        seed_slot_model if is_seed_task and seed_slot_model else None
                    )
                    or str(item.get("kind") or ("seed" if is_seed_task else "task")),
                    experiment_id=raw_tid or "—",
                    state=worker_state,
                    sandbox_id=(seed_slot_sb if is_seed_task and seed_slot_sb else None)
                    or sb_id,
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
        return _finalize_workers(
            workers, worker_actor_keys
        ), FieldAvailability.AVAILABLE

    synth_seed = _synthesized_seed_worker()
    if synth_seed is not None:
        return _finalize_workers([synth_seed], ["seed"]), FieldAvailability.AVAILABLE

    return (), FieldAvailability.UNAVAILABLE
