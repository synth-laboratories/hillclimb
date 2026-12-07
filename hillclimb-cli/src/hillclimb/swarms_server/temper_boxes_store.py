"""Standalone SQLite WAL + CAS revision registry for shared Temper Boxes."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ..temper_boxes import (
    FLEET_ROWS_TEMPLATE,
    MAX_TEMPER_BOXES,
    BoxPhase,
    BoxReceipt,
    OwnerKind,
    TemperBoxState,
    TemperBoxValidationError,
    parse_box_phase,
    parse_owner_kind,
    validate_temper_box_spec,
)
from .store_schema import dumps_json
from .wire import new_wire_id, utc_now_rfc3339

__all__ = [
    "BoxLimitExceededError",
    "BoxNotFoundError",
    "BoxOwnershipError",
    "BoxValidationError",
    "RevisionConflictError",
    "TemperBoxError",
    "TemperBoxFiring",
    "TemperBoxStore",
]

_UNSET = object()

_TEMPER_BOX_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS temper_boxes (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    box_id TEXT NOT NULL UNIQUE,
    run_id TEXT,
    template TEXT NOT NULL,
    title TEXT NOT NULL,
    owner_kind TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    phase TEXT NOT NULL,
    params_json TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    cooldown_seconds INTEGER NOT NULL DEFAULT 0 CHECK (cooldown_seconds >= 0),
    max_fires INTEGER CHECK (max_fires IS NULL OR max_fires >= 1),
    fire_count INTEGER NOT NULL DEFAULT 0 CHECK (fire_count >= 0),
    last_fired_at REAL,
    last_output_json TEXT,
    state_cursor_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_temper_boxes_run_id ON temper_boxes(run_id, seq_id);
CREATE INDEX IF NOT EXISTS idx_temper_boxes_phase ON temper_boxes(phase, seq_id);

CREATE TABLE IF NOT EXISTS temper_box_receipts (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id TEXT NOT NULL UNIQUE,
    box_id TEXT NOT NULL REFERENCES temper_boxes(box_id) ON DELETE CASCADE,
    run_id TEXT,
    template TEXT NOT NULL,
    revision INTEGER NOT NULL,
    before_phase TEXT NOT NULL,
    after_phase TEXT NOT NULL,
    fire_count INTEGER NOT NULL,
    fired_at REAL NOT NULL,
    intents_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_temper_box_receipts_box_id ON temper_box_receipts(box_id, seq_id);

CREATE TABLE IF NOT EXISTS temper_box_firings (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    firing_id TEXT NOT NULL UNIQUE,
    box_id TEXT NOT NULL REFERENCES temper_boxes(box_id) ON DELETE CASCADE,
    run_id TEXT,
    trigger_event_id TEXT NOT NULL,
    receipt_id TEXT,
    recipient_kind TEXT NOT NULL,
    recipient_id TEXT NOT NULL,
    route TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fired_at REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(box_id, trigger_event_id)
);
CREATE INDEX IF NOT EXISTS idx_temper_box_firings_run_id ON temper_box_firings(run_id, seq_id);
CREATE INDEX IF NOT EXISTS idx_temper_box_firings_box_id ON temper_box_firings(box_id, seq_id);
"""


@dataclass(frozen=True, slots=True)
class TemperBoxFiring:
    """Durable, idempotent record of one server-evaluated Temper Box firing and wake route."""

    firing_id: str
    box_id: str
    run_id: Optional[str]
    trigger_event_id: str
    receipt_id: Optional[str]
    recipient_kind: OwnerKind
    recipient_id: str
    route: str
    payload: Mapping[str, Any]
    fired_at_epoch_s: float
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "firing_id": self.firing_id,
            "box_id": self.box_id,
            "run_id": self.run_id,
            "trigger_event_id": self.trigger_event_id,
            "receipt_id": self.receipt_id,
            "recipient_kind": self.recipient_kind.value,
            "recipient_id": self.recipient_id,
            "route": self.route,
            "payload": dict(self.payload),
            "fired_at_epoch_s": self.fired_at_epoch_s,
            "created_at": self.created_at,
        }


class TemperBoxError(Exception):
    """Typed registry error mapping cleanly to RFC 9457 Problem responses."""

    def __init__(
        self,
        status: int,
        *,
        code: str,
        title: str,
        detail: str,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"{code}: {detail}")
        self.status = int(status)
        self.code = code
        self.title = title
        self.detail = detail
        self.extra = dict(extra) if extra else {}


class RevisionConflictError(TemperBoxError):
    """Raised on monotonic CAS `expected_revision` mismatch (maps to HTTP 409)."""

    def __init__(self, *, box_id: str, expected_revision: int, current_revision: int) -> None:
        self.box_id = box_id
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        super().__init__(
            409,
            code="revision_conflict",
            title="Temper Box revision conflict",
            detail=(
                f"Expected revision {expected_revision} for box {box_id!r}, "
                f"current revision is {current_revision}"
            ),
            extra={
                "box_id": box_id,
                "expected_revision": expected_revision,
                "current_revision": current_revision,
            },
        )


class BoxNotFoundError(TemperBoxError):
    """Raised when a referenced Temper Box does not exist (maps to HTTP 404)."""

    def __init__(self, box_id: str) -> None:
        self.box_id = box_id
        super().__init__(
            404,
            code="temper_box_not_found",
            title="Temper Box not found",
            detail=f"Temper Box {box_id!r} does not exist",
            extra={"box_id": box_id},
        )


class BoxOwnershipError(TemperBoxError):
    """Raised when an actor violates ownership or run-scoping rules (maps to HTTP 403)."""

    def __init__(self, detail: str, *, box_id: Optional[str] = None) -> None:
        super().__init__(
            403,
            code="temper_box_forbidden",
            title="Temper Box permission denied",
            detail=detail,
            extra={"box_id": box_id} if box_id else None,
        )


class BoxLimitExceededError(TemperBoxError):
    """Raised when creating a box would exceed `MAX_TEMPER_BOXES` (maps to HTTP 422)."""

    def __init__(self, current_count: int, *, run_id: Optional[str] = None) -> None:
        scope = f"run {run_id}" if run_id is not None else "the fleet scope"
        super().__init__(
            422,
            code="max_temper_boxes_exceeded",
            title="Temper Box limit exceeded",
            detail=(
                f"Maximum of {MAX_TEMPER_BOXES} Temper Boxes for {scope} reached "
                f"(current={current_count}); delete an existing box first"
            ),
            extra={"max_temper_boxes": MAX_TEMPER_BOXES, "current_count": current_count},
        )


class BoxValidationError(TemperBoxError):
    """Raised fail-closed on invalid Temper Box arguments (maps to HTTP 422)."""

    def __init__(self, detail: str, *, code: str = "invalid_temper_box") -> None:
        super().__init__(
            422,
            code=code,
            title="Invalid Temper Box specification",
            detail=detail,
        )


def _decode_box_row(row: sqlite3.Row) -> TemperBoxState:
    last_out_raw = row["last_output_json"]
    return TemperBoxState(
        box_id=str(row["box_id"]),
        run_id=str(row["run_id"]) if row["run_id"] is not None else None,
        template=str(row["template"]),
        title=str(row["title"]),
        owner_kind=parse_owner_kind(str(row["owner_kind"])),
        owner_id=str(row["owner_id"]),
        updated_by=str(row["updated_by"]),
        revision=int(row["revision"]),
        phase=parse_box_phase(str(row["phase"])),
        params=json.loads(str(row["params_json"])),
        actions=tuple(json.loads(str(row["actions_json"]))),
        cooldown_seconds=int(row["cooldown_seconds"]),
        max_fires=int(row["max_fires"]) if row["max_fires"] is not None else None,
        fire_count=int(row["fire_count"]),
        last_fired_at=float(row["last_fired_at"]) if row["last_fired_at"] is not None else None,
        last_output=json.loads(str(last_out_raw)) if last_out_raw is not None else None,
        state_cursor=json.loads(str(row["state_cursor_json"])),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _decode_receipt_row(row: sqlite3.Row) -> BoxReceipt:
    return BoxReceipt(
        receipt_id=str(row["receipt_id"]),
        box_id=str(row["box_id"]),
        run_id=str(row["run_id"]) if row["run_id"] is not None else None,
        template=str(row["template"]),
        revision=int(row["revision"]),
        before_phase=parse_box_phase(str(row["before_phase"])),
        after_phase=parse_box_phase(str(row["after_phase"])),
        fire_count=int(row["fire_count"]),
        fired_at_epoch_s=float(row["fired_at"]),
        intents=tuple(json.loads(str(row["intents_json"]))),
        output=json.loads(str(row["output_json"])),
        summary=str(row["summary"]),
    )


def _decode_firing_row(row: sqlite3.Row) -> TemperBoxFiring:
    return TemperBoxFiring(
        firing_id=str(row["firing_id"]),
        box_id=str(row["box_id"]),
        run_id=str(row["run_id"]) if row["run_id"] is not None else None,
        trigger_event_id=str(row["trigger_event_id"]),
        receipt_id=str(row["receipt_id"]) if row["receipt_id"] is not None else None,
        recipient_kind=parse_owner_kind(str(row["recipient_kind"])),
        recipient_id=str(row["recipient_id"]),
        route=str(row["route"]),
        payload=json.loads(str(row["payload_json"])),
        fired_at_epoch_s=float(row["fired_at"]),
        created_at=str(row["created_at"]),
    )


def _parse_actor(actor_kind: OwnerKind | str, actor_id: str) -> tuple[OwnerKind, str]:
    try:
        kind = parse_owner_kind(actor_kind)
    except TemperBoxValidationError as exc:
        raise BoxValidationError(str(exc), code="invalid_actor_kind") from exc
    if not isinstance(actor_id, str) or not actor_id.strip() or "\x00" in actor_id:
        raise BoxValidationError("actor_id must be a non-empty string without NUL bytes")
    return kind, actor_id.strip()


def _format_updated_by(kind: OwnerKind, actor_id: str) -> str:
    prefix = f"{kind.value}:"
    return actor_id if actor_id.startswith(prefix) else f"{prefix}{actor_id}"


class TemperBoxStore:
    """Thread-safe SQLite WAL registry for Temper Boxes and durable transition receipts."""

    @staticmethod
    def read_persisted_boxes(db_path: Path) -> list[TemperBoxState]:
        """Read the operator store without opening a writer or applying migrations."""
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM temper_boxes ORDER BY seq_id ASC").fetchall()
        return [_decode_box_row(row) for row in rows]

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._write_conn = self._open_write_connection()
        with self._lock:
            self._write_conn.executescript(_TEMPER_BOX_SCHEMA_SQL)

    def _open_write_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _open_read_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA query_only = ON")
        return conn

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._write_conn.close()

    def __enter__(self) -> TemperBoxStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def list_active_run_ids(self) -> list[str]:
        """Return distinct non-null `run_id`s that have non-paused, non-terminal Temper Boxes."""
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                """
                SELECT DISTINCT run_id FROM temper_boxes
                WHERE run_id IS NOT NULL
                  AND phase NOT IN ('paused', 'completed', 'exhausted')
                ORDER BY run_id ASC
                """
            ).fetchall()
        finally:
            conn.close()
        return [str(r["run_id"]) for r in rows if r["run_id"]]

    def list_boxes(self, run_id: Optional[str] = None) -> list[TemperBoxState]:
        """List persisted Temper Boxes ordered by creation sequence, optionally filtered by `run_id`."""
        conn = self._open_read_connection()
        try:
            if run_id is not None and run_id.strip():
                rows = conn.execute(
                    "SELECT * FROM temper_boxes WHERE run_id = ? ORDER BY seq_id ASC",
                    (run_id.strip(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM temper_boxes ORDER BY seq_id ASC").fetchall()
        finally:
            conn.close()
        return [_decode_box_row(r) for r in rows]

    def get_box(self, box_id: str) -> Optional[TemperBoxState]:
        """Return a persisted Temper Box by `box_id`, or `None` when absent."""
        if not isinstance(box_id, str) or not box_id.strip():
            return None
        conn = self._open_read_connection()
        try:
            row = conn.execute(
                "SELECT * FROM temper_boxes WHERE box_id = ?", (box_id.strip(),)
            ).fetchone()
        finally:
            conn.close()
        return _decode_box_row(row) if row is not None else None

    def create_box(
        self,
        template: str,
        *,
        owner_kind: OwnerKind | str = OwnerKind.USER,
        owner_id: str = "user",
        run_id: Optional[str] = None,
        title: Optional[str] = None,
        params: Optional[Mapping[str, Any]] = None,
        actions: Optional[Sequence[str]] = None,
        cooldown_seconds: Optional[int] = None,
        max_fires: Any = _UNSET,
        actor_run_id: Optional[str] = None,
        updated_by: Optional[str] = None,
        box_id: Optional[str] = None,
    ) -> TemperBoxState:
        """Validate, enforce `MAX_TEMPER_BOXES` + run-scoping, and persist a new Temper Box."""
        try:
            spec_kwargs: dict[str, Any] = {
                "title": title,
                "params": params,
                "actions": actions,
                "cooldown_seconds": cooldown_seconds,
                "owner_kind": owner_kind,
                "owner_id": owner_id,
                "run_id": run_id,
            }
            if max_fires is not _UNSET:
                spec_kwargs["max_fires"] = max_fires
            validated = validate_temper_box_spec(template, **spec_kwargs)
        except TemperBoxValidationError as exc:
            raise BoxValidationError(str(exc)) from exc

        if validated.owner_kind is OwnerKind.AR_WORKER:
            if validated.run_id is None:
                raise BoxOwnershipError("ar_worker cannot create a Temper Box without a run_id")
            if actor_run_id is not None and actor_run_id.strip() != validated.run_id:
                raise BoxOwnershipError(
                    f"ar_worker {validated.owner_id!r} cannot create a box for run_id={validated.run_id!r} "
                    f"outside its actor_run_id={actor_run_id!r}"
                )

        if box_id is not None:
            if not isinstance(box_id, str) or not box_id.strip() or "\x00" in box_id:
                raise BoxValidationError("box_id must be a non-empty string without NUL bytes")
            clean_box_id = box_id.strip()
        else:
            clean_box_id = new_wire_id("tbx")

        updated_by_str = (
            updated_by.strip()
            if isinstance(updated_by, str) and updated_by.strip()
            else _format_updated_by(validated.owner_kind, validated.owner_id)
        )
        now = utc_now_rfc3339()

        with self._lock:
            self._write_conn.execute("BEGIN IMMEDIATE")
            try:
                cnt_row = self._write_conn.execute(
                    "SELECT COUNT(*) AS cnt FROM temper_boxes WHERE run_id IS ?", (validated.run_id,)
                ).fetchone()
                cnt = int(cnt_row["cnt"]) if cnt_row is not None else 0
                if cnt >= MAX_TEMPER_BOXES:
                    raise BoxLimitExceededError(cnt, run_id=validated.run_id)
                dup = self._write_conn.execute(
                    "SELECT 1 FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                ).fetchone()
                if dup is not None:
                    raise TemperBoxError(
                        409,
                        code="temper_box_already_exists",
                        title="Temper Box already exists",
                        detail=f"Temper Box {clean_box_id!r} already exists",
                        extra={"box_id": clean_box_id},
                    )
                self._write_conn.execute(
                    """
                    INSERT INTO temper_boxes (
                        box_id, run_id, template, title, owner_kind, owner_id, updated_by,
                        revision, phase, params_json, actions_json, cooldown_seconds,
                        max_fires, fire_count, last_fired_at, last_output_json,
                        state_cursor_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_box_id,
                        validated.run_id,
                        validated.template,
                        validated.title,
                        validated.owner_kind.value,
                        validated.owner_id,
                        updated_by_str,
                        1,
                        BoxPhase.ARMED.value,
                        dumps_json(validated.params),
                        dumps_json(list(validated.actions)),
                        validated.cooldown_seconds,
                        validated.max_fires,
                        0,
                        None,
                        None,
                        "{}",
                        now,
                        now,
                    ),
                )
                created_row = self._write_conn.execute(
                    "SELECT * FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                ).fetchone()
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise

        assert created_row is not None
        return _decode_box_row(created_row)

    def update_box(
        self,
        box_id: str,
        *,
        expected_revision: int,
        actor_kind: OwnerKind | str,
        actor_id: str,
        actor_run_id: Optional[str] = None,
        title: Optional[str] = None,
        params: Optional[Mapping[str, Any]] = None,
        actions: Optional[Sequence[str]] = None,
        cooldown_seconds: Optional[int] = None,
        max_fires: Any = _UNSET,
        phase: Optional[BoxPhase | str] = None,
        fire_count: Optional[int] = None,
        last_fired_at: Any = _UNSET,
        last_output: Any = _UNSET,
        state_cursor: Optional[Mapping[str, Any]] = None,
        reset: bool = False,
    ) -> TemperBoxState:
        """Update a Temper Box with monotonic CAS `revision` and `ar_worker` run-scoping."""
        parsed_actor_kind, clean_actor_id = _parse_actor(actor_kind, actor_id)
        if type(expected_revision) is not int or expected_revision < 1:
            raise BoxValidationError(
                f"expected_revision must be an int >= 1, got {expected_revision!r}",
                code="invalid_expected_revision",
            )
        if not isinstance(reset, bool):
            raise BoxValidationError("reset must be a boolean", code="invalid_reset")
        if not isinstance(box_id, str) or not box_id.strip():
            raise BoxNotFoundError(str(box_id))
        clean_box_id = box_id.strip()

        with self._lock:
            self._write_conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._write_conn.execute(
                    "SELECT * FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                ).fetchone()
                if row is None:
                    raise BoxNotFoundError(clean_box_id)
                existing = _decode_box_row(row)

                if parsed_actor_kind is OwnerKind.AR_WORKER:
                    clean_actor_run = actor_run_id.strip() if isinstance(actor_run_id, str) else ""
                    if not clean_actor_run or existing.run_id != clean_actor_run:
                        raise BoxOwnershipError(
                            f"ar_worker {clean_actor_id!r} cannot write to box {clean_box_id!r} "
                            f"outside its run_id (box.run_id={existing.run_id!r}, actor_run_id={actor_run_id!r})",
                            box_id=clean_box_id,
                        )

                if existing.revision != expected_revision:
                    raise RevisionConflictError(
                        box_id=clean_box_id,
                        expected_revision=expected_revision,
                        current_revision=existing.revision,
                    )

                try:
                    next_params = existing.params if params is None else params
                    if existing.template == FLEET_ROWS_TEMPLATE and isinstance(params, Mapping):
                        next_params = {**existing.params, **params}
                    spec_kwargs: dict[str, Any] = {
                        "title": title if title is not None else existing.title,
                        "params": next_params,
                        "actions": actions if actions is not None else existing.actions,
                        "cooldown_seconds": (
                            cooldown_seconds
                            if cooldown_seconds is not None
                            else existing.cooldown_seconds
                        ),
                        "owner_kind": existing.owner_kind,
                        "owner_id": existing.owner_id,
                        "run_id": existing.run_id,
                    }
                    if max_fires is not _UNSET:
                        spec_kwargs["max_fires"] = max_fires
                    elif existing.max_fires is not None:
                        spec_kwargs["max_fires"] = existing.max_fires
                    validated = validate_temper_box_spec(existing.template, **spec_kwargs)
                    next_phase = parse_box_phase(phase) if phase is not None else existing.phase
                except TemperBoxValidationError as exc:
                    raise BoxValidationError(str(exc)) from exc

                next_fire_count = existing.fire_count if fire_count is None else int(fire_count)
                if next_fire_count < 0:
                    raise BoxValidationError(f"fire_count must be >= 0, got {next_fire_count}")
                next_last_fired = existing.last_fired_at if last_fired_at is _UNSET else last_fired_at
                next_last_output = (
                    existing.last_output
                    if last_output is _UNSET
                    else (dict(last_output) if last_output is not None else None)
                )
                next_cursor = (
                    dict(existing.state_cursor) if state_cursor is None else dict(state_cursor)
                )
                if reset:
                    if phase is not None and next_phase is not BoxPhase.ARMED:
                        raise BoxValidationError(
                            "reset=True cannot be combined with a non-armed phase",
                            code="invalid_reset",
                        )
                    next_phase = BoxPhase.ARMED
                    next_fire_count = 0
                    next_last_fired = None
                    next_cursor = {}
                next_rev = existing.revision + 1
                now = utc_now_rfc3339()
                updated_by_str = _format_updated_by(parsed_actor_kind, clean_actor_id)

                cur = self._write_conn.execute(
                    """
                    UPDATE temper_boxes
                    SET title = ?, updated_by = ?, revision = ?, phase = ?,
                        params_json = ?, actions_json = ?, cooldown_seconds = ?,
                        max_fires = ?, fire_count = ?, last_fired_at = ?,
                        last_output_json = ?, state_cursor_json = ?, updated_at = ?
                    WHERE box_id = ? AND revision = ?
                    """,
                    (
                        validated.title,
                        updated_by_str,
                        next_rev,
                        next_phase.value,
                        dumps_json(validated.params),
                        dumps_json(list(validated.actions)),
                        validated.cooldown_seconds,
                        validated.max_fires,
                        next_fire_count,
                        next_last_fired,
                        dumps_json(next_last_output) if next_last_output is not None else None,
                        dumps_json(next_cursor),
                        now,
                        clean_box_id,
                        expected_revision,
                    ),
                )
                if cur.rowcount != 1:
                    latest_row = self._write_conn.execute(
                        "SELECT revision FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                    ).fetchone()
                    cur_rev = int(latest_row["revision"]) if latest_row is not None else expected_revision
                    raise RevisionConflictError(
                        box_id=clean_box_id,
                        expected_revision=expected_revision,
                        current_revision=cur_rev,
                    )
                updated_row = self._write_conn.execute(
                    "SELECT * FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                ).fetchone()
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise

        assert updated_row is not None
        return _decode_box_row(updated_row)

    def commit_step(
        self,
        box_id: str,
        *,
        expected_revision: int,
        next_box: TemperBoxState,
        receipt: Optional[BoxReceipt] = None,
    ) -> TemperBoxState:
        """Persist pure `step_temper_box` state updates and optional receipt fenced by `revision`."""
        updated, _ = self.commit_step_with_firing(
            box_id,
            expected_revision=expected_revision,
            next_box=next_box,
            receipt=receipt,
            firing=None,
        )
        return updated

    def commit_step_with_firing(
        self,
        box_id: str,
        *,
        expected_revision: int,
        next_box: TemperBoxState,
        receipt: Optional[BoxReceipt] = None,
        firing: Optional[TemperBoxFiring] = None,
    ) -> tuple[TemperBoxState, bool]:
        """Atomically persist a step transition, optional receipt, and idempotent firing record.

        When `firing` is provided and `(firing.box_id, firing.trigger_event_id)` was already
        recorded, no state mutation or duplicate receipt/firing is written and `(current, False)`
        is returned.
        """
        now = utc_now_rfc3339()
        with self._lock:
            self._write_conn.execute("BEGIN IMMEDIATE")
            try:
                if firing is not None:
                    dup = self._write_conn.execute(
                        "SELECT 1 FROM temper_box_firings WHERE box_id = ? AND trigger_event_id = ?",
                        (firing.box_id, firing.trigger_event_id),
                    ).fetchone()
                    if dup is not None:
                        existing_row = self._write_conn.execute(
                            "SELECT * FROM temper_boxes WHERE box_id = ?", (box_id,)
                        ).fetchone()
                        self._write_conn.rollback()
                        if existing_row is None:
                            raise BoxNotFoundError(box_id)
                        return _decode_box_row(existing_row), False

                cur = self._write_conn.execute(
                    """
                    UPDATE temper_boxes
                    SET phase = ?, fire_count = ?, last_fired_at = ?,
                        last_output_json = ?, state_cursor_json = ?, updated_at = ?
                    WHERE box_id = ? AND revision = ?
                    """,
                    (
                        next_box.phase.value,
                        next_box.fire_count,
                        next_box.last_fired_at,
                        dumps_json(dict(next_box.last_output))
                        if next_box.last_output is not None
                        else None,
                        dumps_json(dict(next_box.state_cursor)),
                        now,
                        box_id,
                        expected_revision,
                    ),
                )
                if cur.rowcount != 1:
                    latest = self._write_conn.execute(
                        "SELECT revision FROM temper_boxes WHERE box_id = ?", (box_id,)
                    ).fetchone()
                    if latest is None:
                        raise BoxNotFoundError(box_id)
                    raise RevisionConflictError(
                        box_id=box_id,
                        expected_revision=expected_revision,
                        current_revision=int(latest["revision"]),
                    )
                if receipt is not None:
                    self._insert_receipt_locked(receipt, now)
                if firing is not None:
                    self._insert_firing_locked(firing, now)
                row = self._write_conn.execute(
                    "SELECT * FROM temper_boxes WHERE box_id = ?", (box_id,)
                ).fetchone()
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise
        assert row is not None
        return _decode_box_row(row), firing is not None

    def delete_box(
        self,
        box_id: str,
        *,
        actor_kind: OwnerKind | str,
        actor_id: str,
        actor_run_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
    ) -> TemperBoxState:
        """Delete a Temper Box while enforcing `ar_worker` run-scoping, `user`/`pi_agent` protection, and optional CAS."""
        parsed_actor_kind, clean_actor_id = _parse_actor(actor_kind, actor_id)
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            raise BoxValidationError(
                f"expected_revision must be an int >= 1, got {expected_revision!r}",
                code="invalid_expected_revision",
            )
        if not isinstance(box_id, str) or not box_id.strip():
            raise BoxNotFoundError(str(box_id))
        clean_box_id = box_id.strip()

        with self._lock:
            self._write_conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._write_conn.execute(
                    "SELECT * FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                ).fetchone()
                if row is None:
                    raise BoxNotFoundError(clean_box_id)
                existing = _decode_box_row(row)

                if parsed_actor_kind is OwnerKind.AR_WORKER:
                    clean_actor_run = actor_run_id.strip() if isinstance(actor_run_id, str) else ""
                    if not clean_actor_run or existing.run_id != clean_actor_run:
                        raise BoxOwnershipError(
                            f"ar_worker {clean_actor_id!r} cannot delete box {clean_box_id!r} "
                            f"outside its run_id (box.run_id={existing.run_id!r}, actor_run_id={actor_run_id!r})",
                            box_id=clean_box_id,
                        )
                    if existing.owner_kind in {OwnerKind.USER, OwnerKind.PI_AGENT}:
                        raise BoxOwnershipError(
                            f"ar_worker {clean_actor_id!r} cannot delete {existing.owner_kind.value}-owned "
                            f"box {clean_box_id!r}",
                            box_id=clean_box_id,
                        )

                if expected_revision is not None:
                    if existing.revision != expected_revision:
                        raise RevisionConflictError(
                            box_id=clean_box_id,
                            expected_revision=expected_revision,
                            current_revision=existing.revision,
                        )
                    cur = self._write_conn.execute(
                        "DELETE FROM temper_boxes WHERE box_id = ? AND revision = ?",
                        (clean_box_id, expected_revision),
                    )
                    if cur.rowcount != 1:
                        latest = self._write_conn.execute(
                            "SELECT revision FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                        ).fetchone()
                        if latest is None:
                            raise BoxNotFoundError(clean_box_id)
                        raise RevisionConflictError(
                            box_id=clean_box_id,
                            expected_revision=expected_revision,
                            current_revision=int(latest["revision"]),
                        )
                else:
                    self._write_conn.execute(
                        "DELETE FROM temper_boxes WHERE box_id = ?", (clean_box_id,)
                    )
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise
        return existing

    def _insert_receipt_locked(self, receipt: BoxReceipt, created_at: str) -> None:
        self._write_conn.execute(
            """
            INSERT INTO temper_box_receipts (
                receipt_id, box_id, run_id, template, revision, before_phase, after_phase,
                fire_count, fired_at, intents_json, output_json, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.receipt_id,
                receipt.box_id,
                receipt.run_id,
                receipt.template,
                receipt.revision,
                receipt.before_phase.value,
                receipt.after_phase.value,
                receipt.fire_count,
                receipt.fired_at_epoch_s,
                dumps_json(list(receipt.intents)),
                dumps_json(dict(receipt.output)),
                receipt.summary,
                created_at,
            ),
        )

    def append_receipt(self, receipt: BoxReceipt) -> BoxReceipt:
        """Persist one durable `BoxReceipt` for an existing Temper Box."""
        now = utc_now_rfc3339()
        with self._lock:
            self._write_conn.execute("BEGIN IMMEDIATE")
            try:
                exists = self._write_conn.execute(
                    "SELECT 1 FROM temper_boxes WHERE box_id = ?", (receipt.box_id,)
                ).fetchone()
                if exists is None:
                    raise BoxNotFoundError(receipt.box_id)
                self._insert_receipt_locked(receipt, now)
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise
        return receipt

    def _insert_firing_locked(self, firing: TemperBoxFiring, created_at: str) -> None:
        self._write_conn.execute(
            """
            INSERT INTO temper_box_firings (
                firing_id, box_id, run_id, trigger_event_id, receipt_id,
                recipient_kind, recipient_id, route, payload_json, fired_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                firing.firing_id,
                firing.box_id,
                firing.run_id,
                firing.trigger_event_id,
                firing.receipt_id,
                firing.recipient_kind.value,
                firing.recipient_id,
                firing.route,
                dumps_json(dict(firing.payload)),
                firing.fired_at_epoch_s,
                firing.created_at or created_at,
            ),
        )

    def list_receipts(self, box_id: str, *, limit: int = 100) -> list[BoxReceipt]:
        """List durable `BoxReceipt` records for `box_id` in chronological order."""
        bounded = max(1, min(500, int(limit)))
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM temper_box_receipts WHERE box_id = ? ORDER BY seq_id ASC LIMIT ?",
                (box_id, bounded),
            ).fetchall()
        finally:
            conn.close()
        return [_decode_receipt_row(r) for r in rows]

    def list_firings(
        self,
        *,
        run_id: Optional[str] = None,
        box_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[TemperBoxFiring]:
        """List durable `TemperBoxFiring` records in chronological order."""
        bounded = max(1, min(500, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if box_id is not None and box_id.strip():
            clauses.append("box_id = ?")
            params.append(box_id.strip())
        if run_id is not None and run_id.strip():
            clauses.append("run_id = ?")
            params.append(run_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(bounded)
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                f"SELECT * FROM temper_box_firings {where} ORDER BY seq_id ASC LIMIT ?",
                tuple(params),
            ).fetchall()
        finally:
            conn.close()
        return [_decode_firing_row(r) for r in rows]

    def get_firing(self, firing_id: str) -> Optional[TemperBoxFiring]:
        """Return a durable `TemperBoxFiring` by `firing_id`, or `None` when absent."""
        if not isinstance(firing_id, str) or not firing_id.strip():
            return None
        conn = self._open_read_connection()
        try:
            row = conn.execute(
                "SELECT * FROM temper_box_firings WHERE firing_id = ?", (firing_id.strip(),)
            ).fetchone()
        finally:
            conn.close()
        return _decode_firing_row(row) if row is not None else None
