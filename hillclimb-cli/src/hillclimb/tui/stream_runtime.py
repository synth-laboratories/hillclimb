"""Run stream supervisor, bounded observer cache, source leases, and CAS Temper Box evaluator.

Follows SynthStyle:
- `delayed_effects_are_attempt_fenced`: Temper Box wakes/notifications emit ONLY
  after the CAS commit succeeds; revision conflicts suppress side effects cleanly.
- `terminal_outcome_is_not_cleanup`: terminal runs stop reconnecting SSE instead
  of spinning at 1 Hz; retired sources wait for active readers before closing.
- Zero bare `except:` / `except ...: pass`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import math
import os
from pathlib import Path
import threading
from typing import Any, Iterator, Literal, Optional, TypeVar

from ..swarms_server.temper_boxes_store import (
    BoxNotFoundError,
    RevisionConflictError,
    TemperBoxStore,
)
from ..temper_boxes import (
    BoxPhase,
    BoxReceipt,
    NotifyUserIntent,
    TemperBoxState,
    TemperBoxValidationError,
    WakeAgentIntent,
    step_temper_box,
    temper_box_sample,
)
from ..tui_model import RunObservation, TemperBoxSnapshot
from .sections import snapshot_to_temper_box_state

__all__ = [
    "CommitStepOutcome",
    "CommitStepStatus",
    "MAX_CACHED_OBSERVERS",
    "RunStreamSupervisor",
    "TemperBoxTickEvaluator",
    "commit_sqlite_temper_box_step",
    "hillclimb_home_dir",
    "is_local_tui_box",
    "local_temper_box_db_paths",
    "merge_local_temper_boxes",
    "periodic_snapshot_refresh_interval",
    "read_local_sqlite_temper_boxes",
    "should_continue_sse_stream",
    "state_to_temper_box_snapshot",
]

MAX_CACHED_OBSERVERS = 16
_ObsT = TypeVar("_ObsT")

_SNAPSHOT_FIELDS = frozenset(TemperBoxSnapshot.__dataclass_fields__.keys())
_HAS_STORAGE_FIELD = "storage" in _SNAPSHOT_FIELDS
_HAS_STATE_CURSOR_FIELD = "state_cursor" in _SNAPSHOT_FIELDS


class CommitStepStatus(StrEnum):
    """Typed outcome of committing a stepped Temper Box state via CAS."""

    COMMITTED = "committed"
    STALE_REVISION = "stale_revision"
    NOT_FOUND = "not_found"
    UNBACKED = "unbacked"


@dataclass(frozen=True, slots=True)
class CommitStepOutcome:
    """Result of attempting to persist a Temper Box step via CAS."""

    status: CommitStepStatus
    snapshot: Optional[TemperBoxSnapshot] = None
    current_revision: Optional[int] = None


def should_continue_sse_stream(
    obs: Optional[RunObservation],
    *,
    stream_ended_cleanly: bool,
) -> bool:
    """Return False when a terminal run's SSE stream closed cleanly (stop 1 Hz storm)."""
    if obs is None:
        return True
    if obs.summary.state.is_terminal and stream_ended_cleanly:
        return False
    return True


def periodic_snapshot_refresh_interval(obs: Optional[RunObservation]) -> Optional[float]:
    """Return periodic snapshot poll interval (seconds) for live runs, or None when terminal."""
    if obs is None or obs.summary.state.is_terminal:
        return None
    if obs.unfenced_poll:
        return 4.0
    return 10.0


def hillclimb_home_dir() -> Path:
    """Return `$HILLCLIMB_HOME` when configured, otherwise `~/.hillclimb`."""
    configured = os.environ.get("HILLCLIMB_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".hillclimb"


def local_temper_box_db_paths(home: Optional[Path] = None) -> tuple[Path, ...]:
    """Return ordered local SQLite Temper Box database candidate paths."""
    base = home if home is not None else hillclimb_home_dir()
    return (
        base / "temper_boxes.db",
        base / "temper_boxes.sqlite",
        base / "swarms-server" / "temper_boxes.sqlite",
    )


def _canonical_box_run_id(run_id: Optional[str]) -> Optional[str]:
    if not run_id:
        return None
    clean = run_id.strip()
    if not clean:
        return None
    if ":" in clean:
        prefix, _, bare = clean.partition(":")
        if prefix.strip() and bare.strip():
            return bare.strip()
    return clean


def is_local_tui_box(snap: TemperBoxSnapshot) -> bool:
    """Return True when `snap` is explicitly tagged as locally stored in TUI SQLite."""
    return getattr(snap, "storage", "gateway") == "local_tui"


def _format_epoch_iso(epoch_s: Optional[float]) -> Optional[str]:
    if epoch_s is None or not math.isfinite(epoch_s):
        return None
    return datetime.fromtimestamp(epoch_s, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def state_to_temper_box_snapshot(
    state: TemperBoxState,
    *,
    storage: Literal["gateway", "local_tui"] = "local_tui",
) -> TemperBoxSnapshot:
    """Convert `TemperBoxState` into `TemperBoxSnapshot`, populating W2-A fields when present."""
    kwargs: dict[str, Any] = {
        "box_id": state.box_id,
        "name": state.title,
        "template": state.template,
        "run_id": state.run_id,
        "owner_kind": state.owner_kind.value,
        "owner_id": state.owner_id,
        "updated_by": state.updated_by,
        "revision": state.revision,
        "phase": state.phase.value,
        "fire_count": state.fire_count,
        "max_fires": state.max_fires,
        "cooldown_seconds": float(state.cooldown_seconds),
        "actions": tuple(state.actions),
        "params": dict(state.params),
        "last_fired_at": _format_epoch_iso(state.last_fired_at),
        "last_output": dict(state.last_output) if state.last_output is not None else None,
    }
    if _HAS_STORAGE_FIELD:
        kwargs["storage"] = storage
    if _HAS_STATE_CURSOR_FIELD:
        kwargs["state_cursor"] = dict(state.state_cursor)
    return TemperBoxSnapshot(**kwargs)


def read_local_sqlite_temper_boxes(
    run_id: Optional[str],
    *,
    home: Optional[Path] = None,
    db_paths: Optional[Sequence[Path]] = None,
    include_global: bool = False,
) -> tuple[TemperBoxSnapshot, ...]:
    """Read local SQLite Temper Boxes for `run_id`, honoring `HILLCLIMB_HOME`."""
    target = _canonical_box_run_id(run_id)
    candidates = tuple(db_paths) if db_paths is not None else local_temper_box_db_paths(home)
    seen: dict[str, TemperBoxSnapshot] = {}
    for db_path in candidates:
        if not db_path.is_file():
            continue
        for state in TemperBoxStore.read_persisted_boxes(db_path):
            if state.box_id in seen:
                continue
            if (include_global and state.run_id is None) or (
                target is not None and _canonical_box_run_id(state.run_id) == target
            ):
                seen[state.box_id] = state_to_temper_box_snapshot(state, storage="local_tui")
    return tuple(seen.values())


def merge_local_temper_boxes(
    obs: RunObservation,
    local_snaps: Sequence[TemperBoxSnapshot],
    *,
    prev_obs: Optional[RunObservation] = None,
    gateway_box_ids: Optional[frozenset[str]] = None,
) -> RunObservation:
    """Deterministically merge local SQLite Temper Boxes onto `obs` without mutable ID sets."""
    prev_by_id: dict[str, TemperBoxSnapshot] = (
        {b.box_id: b for b in prev_obs.temper_boxes}
        if prev_obs is not None and prev_obs.summary.run_id == obs.summary.run_id
        else {}
    )
    for existing in obs.temper_boxes:
        if existing.last_sample is not None or existing.last_evaluated_at is not None:
            prev_by_id[existing.box_id] = existing

    def _stamp_local(snap: TemperBoxSnapshot) -> TemperBoxSnapshot:
        if _HAS_STORAGE_FIELD and getattr(snap, "storage", "gateway") != "local_tui":
            snap = dataclasses.replace(snap, storage="local_tui")
        prev = prev_by_id.get(snap.box_id)
        if prev is not None and (prev.revision, prev.template, prev.params) == (
            snap.revision,
            snap.template,
            snap.params,
        ):
            next_eval = snap.last_evaluated_at or prev.last_evaluated_at
            next_sample = snap.last_sample if snap.last_sample is not None else prev.last_sample
            next_sample_at = (
                snap.last_sample_at_epoch_s
                if snap.last_sample_at_epoch_s is not None
                else prev.last_sample_at_epoch_s
            )
            if (
                next_eval != snap.last_evaluated_at
                or next_sample != snap.last_sample
                or next_sample_at != snap.last_sample_at_epoch_s
            ):
                return dataclasses.replace(
                    snap,
                    last_evaluated_at=next_eval,
                    last_sample=next_sample,
                    last_sample_at_epoch_s=next_sample_at,
                )
        return snap

    local_by_id = {b.box_id: _stamp_local(b) for b in local_snaps}
    kept_existing: list[TemperBoxSnapshot] = []
    seen_ids: set[str] = set()
    for existing in obs.temper_boxes:
        if existing.box_id in seen_ids:
            continue
        if existing.box_id in local_by_id:
            kept_existing.append(local_by_id[existing.box_id])
            seen_ids.add(existing.box_id)
        elif is_local_tui_box(existing) or (
            gateway_box_ids is not None and existing.box_id not in gateway_box_ids
        ):
            continue
        else:
            kept_existing.append(existing)
            seen_ids.add(existing.box_id)
    for snap in local_snaps:
        if snap.box_id not in seen_ids:
            kept_existing.append(local_by_id[snap.box_id])
            seen_ids.add(snap.box_id)
    merged = tuple(kept_existing)
    return obs if merged == obs.temper_boxes else dataclasses.replace(obs, temper_boxes=merged)


def commit_sqlite_temper_box_step(
    db_path: Path,
    next_box: TemperBoxState,
    receipt: Optional[BoxReceipt],
) -> CommitStepOutcome:
    """Commit a stepped `TemperBoxState` to SQLite via CAS, returning a typed outcome."""
    if not db_path.is_file():
        return CommitStepOutcome(CommitStepStatus.UNBACKED)
    try:
        with TemperBoxStore(db_path) as store:
            updated = store.commit_step(
                next_box.box_id, expected_revision=next_box.revision, next_box=next_box, receipt=receipt
            )
    except RevisionConflictError as exc:
        return CommitStepOutcome(CommitStepStatus.STALE_REVISION, current_revision=exc.current_revision)
    except BoxNotFoundError:
        return CommitStepOutcome(CommitStepStatus.NOT_FOUND)
    return CommitStepOutcome(
        CommitStepStatus.COMMITTED, snapshot=state_to_temper_box_snapshot(updated, storage="local_tui")
    )


def _close_quietly(resource: Any) -> None:
    close_fn = getattr(resource, "close", None)
    if not callable(close_fn):
        return
    try:
        close_fn()
    except (OSError, RuntimeError):
        return


class RunStreamSupervisor:
    """Manages bounded `SharedRunObserver` caching, ref-counted retired sources, and SSE settlement."""

    def __init__(self, *, max_observers: int = MAX_CACHED_OBSERVERS) -> None:
        if isinstance(max_observers, bool) or not isinstance(max_observers, int) or max_observers < 1:
            raise ValueError(f"max_observers must be an integer >= 1, got {max_observers!r}")
        self._max_observers = max_observers
        self._observer_lock = threading.Lock()
        self._observers: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._source_lock = threading.Lock()
        self._source_refs: dict[int, int] = {}
        self._retired_sources: dict[int, Any] = {}
        self._terminal_settled_keys: set[tuple[str, int]] = set()

    @property
    def max_observers(self) -> int:
        return self._max_observers

    def observer_count(self) -> int:
        with self._observer_lock:
            return len(self._observers)

    def observer_keys(self) -> tuple[tuple[str, str], ...]:
        with self._observer_lock:
            return tuple(self._observers.keys())

    def get_or_create_observer(
        self,
        key: tuple[str, str],
        factory: Callable[[], _ObsT],
        *,
        active_keys: Iterable[tuple[str, str]] = (),
    ) -> Optional[_ObsT]:
        """Return an LRU-cached observer for `key`, evicting oldest inactive entries past cap."""
        protected = set(active_keys) | {key}
        evicted: list[Any] = []
        with self._observer_lock:
            existing = self._observers.get(key)
            if existing is not None:
                self._observers.move_to_end(key)
                return existing
            try:
                created = factory()
            except OSError:
                return None
            self._observers[key] = created
            self._observers.move_to_end(key)
            while len(self._observers) > self._max_observers:
                victim_key = next((cand for cand in self._observers if cand not in protected), None)
                if victim_key is None:
                    break
                evicted.append(self._observers.pop(victim_key))
        for obs_server in evicted:
            _close_quietly(obs_server)
        return created

    def close_all_observers(self) -> None:
        with self._observer_lock:
            items = list(self._observers.values())
            self._observers.clear()
        for obs_server in items:
            _close_quietly(obs_server)

    @contextmanager
    def borrow_source(self, source: Any) -> Iterator[Any]:
        """Pin `source` against retirement closing while a reader is using it."""
        if source is None:
            yield None
            return
        sid = id(source)
        with self._source_lock:
            self._source_refs[sid] = self._source_refs.get(sid, 0) + 1
        try:
            yield source
        finally:
            to_close: Any = None
            with self._source_lock:
                remaining = self._source_refs.get(sid, 1) - 1
                if remaining <= 0:
                    self._source_refs.pop(sid, None)
                    to_close = self._retired_sources.pop(sid, None)
                else:
                    self._source_refs[sid] = remaining
            if to_close is not None:
                _close_quietly(to_close)

    def active_reader_count(self, source: Any) -> int:
        with self._source_lock:
            return self._source_refs.get(id(source), 0)

    def pending_retired_count(self) -> int:
        with self._source_lock:
            return len(self._retired_sources)

    def retire_source(self, source: Any) -> bool:
        """Retire `source`, closing immediately if idle or deferring until readers release it."""
        if source is None:
            return False
        sid = id(source)
        should_close_now = False
        with self._source_lock:
            if self._source_refs.get(sid, 0) == 0:
                self._retired_sources.pop(sid, None)
                should_close_now = True
            else:
                self._retired_sources[sid] = source
        if should_close_now:
            _close_quietly(source)
            return True
        return False

    def drain_retired_sources(self) -> int:
        """Close every retired source whose reader ref-count is currently zero."""
        ready: list[Any] = []
        with self._source_lock:
            for sid in list(self._retired_sources):
                if self._source_refs.get(sid, 0) == 0:
                    ready.append(self._retired_sources.pop(sid))
        for src in ready:
            _close_quietly(src)
        return len(ready)

    def mark_terminal_stream_settled(self, reference: str, generation: int) -> None:
        self._terminal_settled_keys.add((reference, generation))

    def is_terminal_stream_settled(
        self,
        obs: Optional[RunObservation],
        *,
        reference: str,
        generation: int,
    ) -> bool:
        if obs is None or not obs.summary.state.is_terminal:
            self._terminal_settled_keys.discard((reference, generation))
            return False
        return (reference, generation) in self._terminal_settled_keys

    def clear_stream_settlement(self) -> None:
        self._terminal_settled_keys.clear()

    def close_all(self) -> None:
        """Close all cached observers and any remaining retired sources at shutdown."""
        self.close_all_observers()
        with self._source_lock:
            remaining = list(self._retired_sources.values())
            self._retired_sources.clear()
            self._source_refs.clear()
        for src in remaining:
            _close_quietly(src)


class TemperBoxTickEvaluator:
    """Stateful 1Hz Temper Box evaluator with CAS commit-before-emit guarantees."""

    def __init__(self) -> None:
        self._runtime: dict[
            str, tuple[tuple[str, int], TemperBoxState, tuple[str, float] | None]
        ] = {}
        self.had_revision_conflict: bool = False

    def clear(self) -> None:
        self._runtime.clear()
        self.had_revision_conflict = False

    def evaluate(
        self,
        obs: RunObservation,
        *,
        now_epoch_s: float,
        commit_local_step: Optional[Callable[[TemperBoxState, Optional[BoxReceipt]], Any]] = None,
        only_box_ids: Optional[set[str]] = None,
        only_local_storage: bool = False,
        require_commit_confirmation: bool = False,
    ) -> tuple[RunObservation, list[tuple[str, NotifyUserIntent]], list[tuple[str, WakeAgentIntent]]]:
        """Step active `obs.temper_boxes`, committing CAS transitions before emitting wakes."""
        self.had_revision_conflict = False
        if not obs.temper_boxes:
            self._runtime.clear()
            return obs, [], []

        live_ids = {b.box_id for b in obs.temper_boxes}
        for stale_id in [k for k in self._runtime if k not in live_ids]:
            del self._runtime[stale_id]

        notifications: list[tuple[str, NotifyUserIntent]] = []
        wakes: list[tuple[str, WakeAgentIntent]] = []
        updated_snapshots: list[TemperBoxSnapshot] = []
        changed = False
        evaluated_iso = _format_epoch_iso(now_epoch_s)

        for snap in obs.temper_boxes:
            if only_box_ids is not None and snap.box_id not in only_box_ids:
                updated_snapshots.append(snap)
                continue
            if only_local_storage and not is_local_tui_box(snap):
                updated_snapshots.append(snap)
                continue

            sync_sig = (snap.run_id or "", snap.revision)
            cached = self._runtime.get(snap.box_id)
            try:
                if (
                    cached is not None
                    and cached[0] == sync_sig
                    and cached[1].fire_count >= snap.fire_count
                ):
                    base_state = cached[1]
                else:
                    base_state = snapshot_to_temper_box_state(snap)
                    snap_cursor = getattr(snap, "state_cursor", None)
                    if (
                        isinstance(snap_cursor, Mapping)
                        and snap_cursor
                        and not base_state.state_cursor
                    ):
                        base_state = dataclasses.replace(
                            base_state, state_cursor=dict(snap_cursor)
                        )
                    elif (
                        not base_state.state_cursor
                        and cached is not None
                        and cached[0][0] == sync_sig[0]
                        and cached[1].state_cursor
                        and cached[1].template == base_state.template
                        and cached[1].params == base_state.params
                    ):
                        base_state = dataclasses.replace(
                            base_state, state_cursor=dict(cached[1].state_cursor)
                        )
                next_state, intents, receipt = step_temper_box(
                    base_state, obs, now_epoch_s=now_epoch_s
                )
            except (TemperBoxValidationError, ValueError, TypeError) as exc:
                err_msg = str(exc) or "Invalid Temper Box configuration"
                degraded = dataclasses.replace(
                    snap,
                    phase="failed",
                    last_output={
                        "error": err_msg,
                        "summary": f"Degraded: {err_msg}",
                        "degraded": True,
                    },
                    last_sample=f"Degraded: {err_msg}",
                    last_sample_at_epoch_s=now_epoch_s,
                )
                self._runtime.pop(snap.box_id, None)
                updated_snapshots.append(degraded)
                changed = changed or degraded != snap
                continue

            sample: tuple[str, float] | None = None
            if (
                cached is not None
                and cached[0][0] == sync_sig[0]
                and cached[1].params == base_state.params
                and cached[1].template == base_state.template
            ):
                sample = cached[2]
            if receipt is not None or (
                base_state.phase is not BoxPhase.PAUSED
                and not base_state.phase.is_terminal
                and next_state.phase is not BoxPhase.EXHAUSTED
                and (
                    next_state.phase is not BoxPhase.COOLDOWN
                    or next_state.state_cursor != base_state.state_cursor
                )
            ):
                sample_text = temper_box_sample(next_state, obs)
                if sample_text is not None and (sample is None or sample_text != sample[0]):
                    event_time = obs.last_event_at_epoch_s
                    if event_time is None or not math.isfinite(event_time):
                        event_time = now_epoch_s
                    sample = (sample_text, min(event_time, now_epoch_s))

            cursor_changed = next_state.state_cursor != base_state.state_cursor
            needs_commit = (
                receipt is not None
                or next_state.phase != base_state.phase
                or cursor_changed
            )

            committed_snap: Optional[TemperBoxSnapshot] = None
            commit_aborted = False
            deleted_box = False

            # Commit-before-emit barrier: persist via CAS BEFORE emitting notifications/wakes.
            if needs_commit and commit_local_step is not None:
                try:
                    raw_result = commit_local_step(next_state, receipt)
                except RevisionConflictError:
                    commit_aborted = True
                    self.had_revision_conflict = True
                except BoxNotFoundError:
                    commit_aborted = True
                    deleted_box = True
                else:
                    if isinstance(raw_result, CommitStepOutcome):
                        if raw_result.status is CommitStepStatus.COMMITTED:
                            committed_snap = raw_result.snapshot
                        elif raw_result.status is CommitStepStatus.STALE_REVISION:
                            commit_aborted = True
                            self.had_revision_conflict = True
                        elif raw_result.status is CommitStepStatus.NOT_FOUND:
                            commit_aborted = True
                            deleted_box = True
                        # UNBACKED falls through with committed_snap = None
                    elif isinstance(raw_result, TemperBoxSnapshot):
                        committed_snap = raw_result
                    elif raw_result is None and require_commit_confirmation:
                        commit_aborted = True
                        self.had_revision_conflict = True

            if commit_aborted:
                self._runtime.pop(snap.box_id, None)
                if deleted_box:
                    changed = True
                else:
                    updated_snapshots.append(snap)
                continue

            next_sync_sig = (
                (committed_snap.run_id or "", committed_snap.revision)
                if committed_snap is not None
                else sync_sig
            )
            self._runtime[snap.box_id] = (next_sync_sig, next_state, sample)

            for intent in intents:
                if isinstance(intent, NotifyUserIntent):
                    notifications.append((snap.name, intent))
                elif isinstance(intent, WakeAgentIntent):
                    wakes.append((snap.name, intent))

            updated = committed_snap or snap
            if committed_snap is None and (
                next_state.phase.value != snap.phase
                or next_state.fire_count != snap.fire_count
                or next_state.last_output != snap.last_output
                or (_HAS_STATE_CURSOR_FIELD and cursor_changed)
            ):
                last_fired_iso = (
                    _format_epoch_iso(next_state.last_fired_at)
                    if next_state.last_fired_at is not None
                    and math.isfinite(next_state.last_fired_at)
                    and next_state.last_fired_at != base_state.last_fired_at
                    else snap.last_fired_at
                )
                replace_fields: dict[str, Any] = {
                    "phase": next_state.phase.value,
                    "fire_count": next_state.fire_count,
                    "last_fired_at": last_fired_iso,
                    "last_output": dict(next_state.last_output) if next_state.last_output is not None else None,
                }
                if _HAS_STATE_CURSOR_FIELD:
                    replace_fields["state_cursor"] = dict(next_state.state_cursor)
                updated = dataclasses.replace(snap, **replace_fields)
            elif committed_snap is not None:
                committed_patch: dict[str, Any] = {}
                if (
                    _HAS_STORAGE_FIELD
                    and getattr(snap, "storage", "gateway") == "local_tui"
                    and getattr(committed_snap, "storage", "gateway") != "local_tui"
                ):
                    committed_patch["storage"] = "local_tui"
                if (
                    _HAS_STATE_CURSOR_FIELD
                    and next_state.state_cursor
                    and not getattr(committed_snap, "state_cursor", None)
                ):
                    committed_patch["state_cursor"] = dict(next_state.state_cursor)
                if committed_patch:
                    updated = dataclasses.replace(committed_snap, **committed_patch)

            if sample is not None or updated.last_sample is not None:
                updated = dataclasses.replace(
                    updated,
                    last_sample=sample[0] if sample is not None else None,
                    last_sample_at_epoch_s=sample[1] if sample is not None else None,
                )
            if evaluated_iso is not None and updated.last_evaluated_at != evaluated_iso:
                updated = dataclasses.replace(updated, last_evaluated_at=evaluated_iso)
            updated_snapshots.append(updated)
            changed = changed or updated != snap

        if not changed:
            return obs, notifications, wakes
        return dataclasses.replace(obs, temper_boxes=tuple(updated_snapshots)), notifications, wakes
