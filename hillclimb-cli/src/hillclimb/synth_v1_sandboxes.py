"""Normalize sandbox records and order their live worker placement."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from .tui_model import (
    MAX_RUN_LIST_ITEMS,
    FieldAvailability,
    RunLifecycleState,
    SandboxLifecycleState,
    SandboxSnapshot,
    optional_finite_float,
    optional_non_negative_int,
    parse_sandbox_lifecycle_state,
)

__all__ = []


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
                if isinstance(sb_launch, Mapping) and isinstance(
                    sb_launch.get("profile_id"), str
                ):
                    default_provider = (
                        sb_launch["profile_id"].strip() or default_provider
                    )
                    break

    result: list[SandboxSnapshot] = []
    run_closed = run_state is not None and (
        run_state.is_terminal
        or run_state in {RunLifecycleState.PAUSED, RunLifecycleState.IN_DOUBT}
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
            raw_state
            if raw_state is not None and str(raw_state).strip()
            else SandboxLifecycleState.PENDING
        )
        raw_obs = item.get("observation")
        sb_observation: Optional[str] = None
        if isinstance(raw_obs, str) and raw_obs.strip():
            sb_observation = raw_obs.strip().lower()
        elif isinstance(raw_obs, Mapping):
            raw_obs_state = (
                raw_obs.get("status") or raw_obs.get("state") or raw_obs.get("kind")
            )
            if isinstance(raw_obs_state, str) and raw_obs_state.strip():
                sb_observation = raw_obs_state.strip().lower()
        profile = (
            item.get("profile") if isinstance(item.get("profile"), Mapping) else {}
        )
        profile_id = (
            str(profile.get("profile_id") or item.get("profile_id") or "").strip()
            or None
        )
        profile_digest = (
            str(
                profile.get("profile_digest") or item.get("profile_digest") or ""
            ).strip()
            or None
        )
        provider = (
            str(item.get("provider") or "").strip()
            or str(profile.get("size_id") or profile.get("profile_id") or "").strip()
            or default_provider
        )
        cpu_millis = optional_non_negative_int(
            item.get("cpu_millis"), field_name="sandbox.cpu_millis"
        )
        memory_bytes = optional_non_negative_int(
            item.get("memory_bytes"), field_name="sandbox.memory_bytes"
        )
        created_obj = item.get("created")
        ready_obj = item.get("ready")
        destroyed_obj = item.get("destroyed")
        raw_created = (
            created_obj.get("at")
            if isinstance(created_obj, Mapping)
            else (created_obj or item.get("created_at"))
        )
        raw_ready = (
            ready_obj.get("at")
            if isinstance(ready_obj, Mapping)
            else (ready_obj or item.get("ready_at"))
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
        parsed_uptime = optional_finite_float(
            raw_uptime, field_name="sandbox.uptime_seconds"
        )
        server_uptime = (
            parsed_uptime
            if (parsed_uptime is not None and parsed_uptime >= 0)
            else None
        )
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
            ref_epoch = (
                observed_at_epoch_s if observed_at_epoch_s is not None else time.time()
            )
            uptime = max(0.0, ref_epoch - created_dt.timestamp())
        img_obj = item.get("image")
        image: Optional[str] = None
        image_digest: Optional[str] = None
        if isinstance(img_obj, Mapping):
            digest = (
                img_obj.get("digest") if img_obj.get("status") == "resolved" else None
            )
            if isinstance(digest, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                image_digest = digest
            ref = img_obj.get("ref") or img_obj.get("digest") or img_obj.get("status")
            if isinstance(ref, str) and ref.strip() and ref.strip() != "not_applicable":
                image = ref.strip()
        elif isinstance(img_obj, str) and img_obj.strip():
            image = img_obj.strip()
        owner, actor_ids, assignment, placement_id, shared = (
            _normalize_sandbox_identity(item)
        )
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
                created_at_epoch_s=created_dt.timestamp()
                if created_dt is not None
                else None,
                ready_at_epoch_s=ready_dt.timestamp() if ready_dt is not None else None,
                destroyed_at_epoch_s=destroyed_dt.timestamp()
                if destroyed_dt is not None
                else None,
                observed_at_epoch_s=observed_dt.timestamp()
                if observed_dt is not None
                else None,
                image_digest=image_digest,
                placement_id=placement_id,
                assignment=assignment,
                created_at=str(raw_created).strip()
                if isinstance(raw_created, str) and raw_created.strip()
                else None,
                observed_at=str(raw_observed).strip()
                if isinstance(raw_observed, str) and raw_observed.strip()
                else None,
                shared=shared,
                actor_ids=actor_ids,
                observation=sb_observation,
            )
        )
    return tuple(result), FieldAvailability.AVAILABLE, teardown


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
