"""Revisioned Temper rules over the generic panel event journal."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from ..temper_boxes import BoxPhase
from .contracts import (
    EventKind,
    validate_publication,
    validate_stored_event,
    validate_stream_id,
)
from .temper_rules import (
    _MAX_SAMPLE_SLOTS,
    _MODES,
    DerivedThresholdRule,
    PairedSeedRule,
    ScoreMeasurementRule,
    TemperStreamError,
    _RuleType,
    _select_output,
    _select_score,
)

__all__ = [
    "DerivedThresholdRule",
    "PairedSeedRule",
    "ScoreMeasurementRule",
    "StreamTemper",
    "TemperStreamError",
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stream_boxes (
    box_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, spec TEXT NOT NULL,
    cursor INTEGER NOT NULL DEFAULT 0, source_phase TEXT, result TEXT,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS stream_samples (
    box_id TEXT NOT NULL, cohort TEXT NOT NULL, seed TEXT NOT NULL, unit TEXT NOT NULL,
    measurement_kind TEXT NOT NULL, arm TEXT NOT NULL, value REAL, availability TEXT NOT NULL,
    PRIMARY KEY (box_id, cohort, seed, unit, measurement_kind, arm)
);
CREATE TABLE IF NOT EXISTS stream_temper_outbox (
    event_id TEXT PRIMARY KEY, box_id TEXT NOT NULL, revision INTEGER NOT NULL,
    source_cursor INTEGER NOT NULL, event TEXT NOT NULL, publication_cursor INTEGER,
    effect TEXT, effect_state TEXT
);
CREATE INDEX IF NOT EXISTS stream_temper_outbox_box
ON stream_temper_outbox(box_id, revision, source_cursor);
CREATE TABLE IF NOT EXISTS stream_temper_status (
    box_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, sequence INTEGER NOT NULL,
    state_key TEXT NOT NULL, event TEXT NOT NULL, publication_cursor INTEGER
);
"""
_TERMINAL_PHASES = frozenset({"completed", "partial", "failed", "cancelled", "closed"})
_MAX_RULES = 64
_STATUS_SCHEMA = "hillclimb.temper-status.v1"


class _Availability(StrEnum):
    OBSERVED = "observed"
    PROVISIONAL = "provisional"
    STALE = "stale"
    UNAVAILABLE = "unavailable"


class _Client(Protocol):
    def register(self, stream_id: str, producer_id: str) -> dict[str, Any]: ...
    def publish(
        self,
        stream_id: str,
        event_id: str,
        kind: str,
        payload: Mapping[str, object],
    ) -> dict[str, Any]: ...
    def events(
        self, stream_ids: Sequence[str] = (), *, after: int = 0
    ) -> dict[str, Any]: ...


_EffectDelivery = Callable[[dict[str, Any]], None]
_EffectLookup = Callable[[str], bool]


def _encode(value: Any) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _identity(*parts: str | int) -> str:
    return hashlib.sha256(_encode(parts).encode()).hexdigest()


def _read_rule(record: sqlite3.Row) -> _RuleType:
    spec = json.loads(record["spec"])
    mode = spec.pop("mode")
    if mode not in _MODES:
        raise TemperStreamError("invalid_rule", f"unknown stored rule mode {mode!r}")
    return _MODES[mode](**spec)


def _order(rules: Sequence[_RuleType]) -> list[_RuleType]:
    by_stream = {rule.output_stream_id: rule for rule in rules}
    if len(by_stream) != len(rules):
        raise TemperStreamError(
            "duplicate_output_stream", "each output stream must have one box"
        )
    pending = {rule.box_id: rule for rule in rules}
    ordered = []
    while pending:
        ready = [
            rule
            for rule in pending.values()
            if (source := by_stream.get(rule.input_stream_id)) is None
            or source.box_id not in pending
        ]
        if not ready:
            raise TemperStreamError(
                "dependency_cycle", "Temper stream dependency cycle"
            )
        for rule in ready:
            ordered.append(rule)
            del pending[rule.box_id]
    for rule in ordered:
        upstream = by_stream.get(rule.input_stream_id)
        if upstream is None:
            continue
        if not isinstance(rule, DerivedThresholdRule) or (
            rule.source_box_id,
            rule.source_output_name,
        ) != (upstream.box_id, upstream.output_name):
            raise TemperStreamError(
                "invalid_dependency",
                f"box {rule.box_id} must select {upstream.box_id}/{upstream.output_name}",
            )
    return ordered


class StreamTemper:
    """SQLite-backed stream Temper authority with idempotent journal publication."""

    def __init__(self, path: Path | str, *, producer_id: str = "temper:worker") -> None:
        self.path = Path(path).expanduser().resolve()
        self.producer_id = validate_stream_id(producer_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @contextmanager
    def _box_lock(self, box_id: str) -> Iterator[None]:
        path = self.path.with_name(f"{self.path.name}.{_identity(box_id)}.lock")
        with path.open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def install(self, spec: _RuleType, *, expected_revision: int = 0) -> dict[str, Any]:
        mode = next((name for name, cls in _MODES.items() if type(spec) is cls), None)
        if type(expected_revision) is not int or expected_revision < 0:
            raise TemperStreamError(
                "invalid_revision", "expected_revision must be a nonnegative integer"
            )
        if mode is None:
            raise TemperStreamError("invalid_rule", "unsupported stream rule")
        with self._box_lock(spec.box_id), self._write() as db:
            records = db.execute(
                "SELECT * FROM stream_boxes ORDER BY box_id"
            ).fetchall()
            current = next(
                (row["revision"] for row in records if row["box_id"] == spec.box_id), 0
            )
            if expected_revision != current:
                raise TemperStreamError(
                    "revision_conflict",
                    f"box {spec.box_id} expected revision {expected_revision} has revision {current}",
                )
            rules = [
                _read_rule(row) for row in records if row["box_id"] != spec.box_id
            ] + [spec]
            if len(rules) > _MAX_RULES:
                raise TemperStreamError(
                    "too_many_boxes", f"at most {_MAX_RULES} stream boxes are supported"
                )
            _order(rules)
            db.execute(
                """INSERT INTO stream_boxes(box_id, revision, spec) VALUES (?, ?, ?)
                ON CONFLICT(box_id) DO UPDATE SET revision=excluded.revision, spec=excluded.spec,
                    cursor=0, source_phase=NULL, result=NULL, last_error=NULL""",
                (spec.box_id, current + 1, _encode({"mode": mode, **asdict(spec)})),
            )
            db.execute("DELETE FROM stream_samples WHERE box_id=?", (spec.box_id,))
        return self.status(spec.box_id)

    def status(self, box_id: str | None = None) -> dict[str, Any]:
        """Read committed evaluation, provenance, and delivery state."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            if box_id is not None:
                return _status(db, _require_box(db, box_id))
            rows = db.execute("SELECT * FROM stream_boxes ORDER BY box_id")
            return {"boxes": [_status(db, row) for row in rows]}

    def step(
        self,
        client: _Client,
        box_id: str | None = None,
        *,
        deliver: _EffectDelivery | None = None,
        lookup_effect: _EffectLookup | None = None,
    ) -> dict[str, Any]:
        """Evaluate at most one input page per rule, in upstream-first order."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM stream_boxes ORDER BY box_id").fetchall()
            revisions = {row["box_id"]: row["revision"] for row in rows}
            if box_id is not None:
                _require_box(db, box_id)
        rules = _order([_read_rule(row) for row in rows])
        for rule in rules:
            if box_id is None or rule.box_id == box_id:
                revision = revisions[rule.box_id]
                try:
                    self._step_one(client, rule, revision, deliver, lookup_effect)
                    self._publish_status(client, rule, revision)
                except Exception as exc:  # noqa: BLE001
                    # One failed adapter, source, or reducer must not starve other boxes.
                    self._record_error(rule.box_id, revision, exc)
                    try:
                        self._publish_status(client, rule, revision)
                    except Exception as publish_error:  # noqa: BLE001
                        self._record_error(
                            rule.box_id, revision, exc, publication_error=publish_error
                        )
        return self.status(box_id)

    def _record_error(
        self,
        box_id: str,
        revision: int,
        error: Exception,
        *,
        publication_error: Exception | None = None,
    ) -> None:
        code = getattr(error, "code", None)
        fault = {
            "code": code if isinstance(code, str) and code else type(error).__name__,
            "message": str(error)[:1000],
        }
        if publication_error is not None:
            fault["status_publication_error"] = str(publication_error)[:1000]
        with self._write() as db:
            db.execute(
                "UPDATE stream_boxes SET last_error=? WHERE box_id=? AND revision=?",
                (_encode(fault), box_id, revision),
            )

    def _publish_status(self, client: _Client, rule: _RuleType, revision: int) -> None:
        with self._box_lock(rule.box_id):
            # Finish an uncertain transition before publishing a newer state.
            for _ in range(2):
                with self._write() as db:
                    event = _next_status(db, rule, revision)
                if event is None:
                    return
                client.register(rule.output_stream_id, self.producer_id)
                receipt = _publish_event(client, event)
                with self._write() as db:
                    db.execute(
                        """UPDATE stream_temper_status SET publication_cursor=?
                        WHERE box_id=? AND revision=?""",
                        (receipt, rule.box_id, revision),
                    )

    def _step_one(
        self,
        client: _Client,
        rule: _RuleType,
        revision: int,
        deliver: _EffectDelivery | None,
        lookup_effect: _EffectLookup | None,
    ) -> None:
        self._publish_status(client, rule, revision)
        with self._box_lock(rule.box_id):
            self._flush(client, rule, revision, deliver, lookup_effect)
        with closing(self._connect()) as db:
            row = _require_box(db, rule.box_id)
            cursor = row["cursor"]
        page = client.events((rule.input_stream_id,), after=cursor)
        with self._write() as db:
            current = _require_box(db, rule.box_id)
            if current["revision"] != revision or current["cursor"] != cursor:
                return
            _apply_page(db, rule, current, page)
        with self._box_lock(rule.box_id):
            self._flush(client, rule, revision, deliver, lookup_effect)

    def _flush(
        self,
        client: _Client,
        rule: _RuleType,
        revision: int,
        deliver: _EffectDelivery | None,
        lookup_effect: _EffectLookup | None,
    ) -> None:
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT o.* FROM stream_temper_outbox o
                JOIN stream_boxes b ON b.box_id=o.box_id AND b.revision=o.revision
                WHERE o.box_id=? AND o.revision=? AND (
                    o.publication_cursor IS NULL OR (? AND o.effect_state IN ('pending', 'in_doubt'))
                ) ORDER BY o.source_cursor""",
                (rule.box_id, revision, deliver is not None),
            ).fetchall()
        if any(row["publication_cursor"] is None for row in rows):
            client.register(rule.output_stream_id, self.producer_id)
        for row in rows:
            if row["publication_cursor"] is None:
                event = json.loads(row["event"])
                cursor = _publish_event(client, event)
                with self._write() as db:
                    db.execute(
                        "UPDATE stream_temper_outbox SET publication_cursor=? WHERE event_id=?",
                        (cursor, row["event_id"]),
                    )
            if deliver is not None and row["effect_state"] in ("pending", "in_doubt"):
                self._deliver(row, deliver, lookup_effect)

    def _deliver(
        self,
        row: sqlite3.Row,
        deliver: _EffectDelivery,
        lookup_effect: _EffectLookup | None,
    ) -> None:
        event_id = row["event_id"]
        effect = json.loads(row["effect"])
        with self._write() as db:
            current = db.execute(
                """SELECT o.effect_state FROM stream_temper_outbox o
                JOIN stream_boxes b ON b.box_id=o.box_id AND b.revision=o.revision
                WHERE o.event_id=?""",
                (event_id,),
            ).fetchone()
            if current is None or current["effect_state"] == "delivered":
                return
            in_doubt = current["effect_state"] == "in_doubt"
            db.execute(
                "UPDATE stream_temper_outbox SET effect_state='in_doubt' WHERE event_id=?",
                (event_id,),
            )
        if in_doubt and lookup_effect is None:
            raise TemperStreamError(
                "effect_in_doubt", f"look up effect {effect['effect_id']} before retry"
            )
        if not in_doubt or (
            lookup_effect is not None and not lookup_effect(effect["effect_id"])
        ):
            deliver(effect)
        with self._write() as db:
            db.execute(
                "UPDATE stream_temper_outbox SET effect_state='delivered' WHERE event_id=?",
                (event_id,),
            )


def _publish_event(client: _Client, event: dict[str, Any]) -> int:
    receipt = client.publish(
        event["stream_id"], event["event_id"], event["kind"], event["payload"]
    )
    cursor = receipt.get("cursor")
    if (
        (receipt.get("stream_id"), receipt.get("event_id"))
        != (event["stream_id"], event["event_id"])
        or type(cursor) is not int
        or cursor <= 0
    ):
        raise TemperStreamError(
            "publication_in_doubt", f"no receipt for event {event['event_id']}"
        )
    return cursor


def _next_status(
    db: sqlite3.Connection, rule: _RuleType, revision: int
) -> dict[str, Any] | None:
    row = _require_box(db, rule.box_id)
    if row["revision"] != revision:
        return None
    prior = db.execute(
        "SELECT * FROM stream_temper_status WHERE box_id=? AND revision=?",
        (rule.box_id, revision),
    ).fetchone()
    if prior is not None and prior["publication_cursor"] is None:
        return json.loads(prior["event"])
    state, error = _status_state(row)
    key = _encode((state, error))
    if prior is not None and prior["state_key"] == key:
        return None
    sequence = prior["sequence"] + 1 if prior is not None else 1
    event_id = _identity("temper-status-v1", rule.box_id, revision, sequence)
    data = {
        "box_id": rule.box_id,
        "box_revision": revision,
        "state": state,
        "source_stream_id": rule.input_stream_id,
        "source_cursor": row["cursor"],
    }
    if error is not None:
        data["error"] = error
    event = validate_publication(
        {
            "stream_id": rule.output_stream_id,
            "event_id": event_id,
            "kind": EventKind.EXTENSION.value,
            "payload": {"schema_id": _STATUS_SCHEMA, "data": data},
        }
    )
    db.execute(
        """INSERT INTO stream_temper_status(box_id, revision, sequence, state_key, event)
        VALUES (?, ?, ?, ?, ?) ON CONFLICT(box_id) DO UPDATE SET revision=excluded.revision,
        sequence=excluded.sequence, state_key=excluded.state_key, event=excluded.event,
        publication_cursor=NULL""",
        (rule.box_id, revision, sequence, key, _encode(event)),
    )
    return event


def _status_state(row: sqlite3.Row) -> tuple[str, str | None]:
    if row["last_error"] is not None:
        error = json.loads(row["last_error"])["code"]
        return "error", str(error)[:256]
    if row["result"] is None:
        return "pending", None
    value = json.loads(row["result"])["value"]
    phase = value["phase"]
    if phase == BoxPhase.ARMED and value["availability"] == "pending":
        return "pending", None
    return phase, None


def _require_box(db: sqlite3.Connection, box_id: str) -> sqlite3.Row:
    record = db.execute(
        "SELECT * FROM stream_boxes WHERE box_id=?", (box_id,)
    ).fetchone()
    if record is None:
        raise TemperStreamError(
            "box_not_found", f"stream box {box_id!r} does not exist"
        )
    return record


def _status(db: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    deliveries = db.execute(
        """SELECT event_id, publication_cursor, effect, effect_state FROM stream_temper_outbox
        WHERE box_id=? AND revision=? AND (publication_cursor IS NULL OR effect IS NOT NULL)
        ORDER BY source_cursor""",
        (row["box_id"], row["revision"]),
    )
    return {
        "box_id": row["box_id"],
        "box_revision": row["revision"],
        "input_cursor": row["cursor"],
        "spec": json.loads(row["spec"]),
        "source_phase": row["source_phase"],
        "output": json.loads(row["result"]) if row["result"] is not None else None,
        "last_error": json.loads(row["last_error"])
        if row["last_error"] is not None
        else None,
        "outbox": [
            {
                "event_id": item["event_id"],
                "published": item["publication_cursor"] is not None,
                "publication_cursor": item["publication_cursor"],
                "effect": json.loads(item["effect"])
                if item["effect"] is not None
                else None,
                "effect_state": item["effect_state"],
            }
            for item in deliveries
        ],
    }


def _apply_page(
    db: sqlite3.Connection,
    rule: _RuleType,
    row: sqlite3.Row,
    page: dict[str, Any],
) -> None:
    cursor = row["cursor"]
    through = page["cursor"]
    events = page["events"]
    if type(through) is not int or through < cursor or not isinstance(events, list):
        raise TemperStreamError(
            "invalid_event_page", f"invalid event page for {rule.input_stream_id}"
        )
    phase = row["source_phase"]
    result = row["result"]
    upstream_revision = _upstream_revision(db, rule)
    for raw in events:
        event = validate_stored_event(raw)
        event_cursor = event["cursor"]
        if (
            event["stream_id"] != rule.input_stream_id
            or not cursor < event_cursor <= through
        ):
            raise TemperStreamError(
                "invalid_event_page", "event is out of scope or cursor order"
            )
        cursor = event_cursor
        if isinstance(rule, PairedSeedRule):
            if event["kind"] == EventKind.PHASE:
                phase = event["payload"]["state"]
            elif not _retain_sample(db, rule, event):
                continue
            scalar = _paired_scalar(db, rule)
        elif isinstance(rule, ScoreMeasurementRule):
            if event["kind"] == EventKind.PHASE:
                phase = event["payload"]["state"]
                previous = json.loads(result)["value"] if result is not None else {}
                scalar = {name: previous.get(name) for name in ("unit", "value")}
                scalar["availability"] = previous.get("availability", "pending")
            else:
                scalar = _select_score(rule, event)
                if scalar is None:
                    continue
        else:
            projected = _select_output(rule, event, upstream_revision)
            if projected is None:
                continue
            phase, scalar = projected
        result = _queue_output(db, row["revision"], rule, event, phase, scalar)
    db.execute(
        """UPDATE stream_boxes SET cursor=?, source_phase=?, result=?, last_error=NULL
        WHERE box_id=?""",
        (through, phase, result, rule.box_id),
    )


def _upstream_revision(db: sqlite3.Connection, rule: _RuleType) -> int | None:
    if isinstance(rule, DerivedThresholdRule):
        source = db.execute(
            "SELECT revision FROM stream_boxes WHERE box_id=?", (rule.source_box_id,)
        ).fetchone()
        if source is not None:
            return source["revision"]
    return None


def _retain_sample(
    db: sqlite3.Connection, rule: PairedSeedRule, event: dict[str, Any]
) -> bool:
    if event["kind"] != EventKind.MEASUREMENT:
        return False
    payload = event["payload"]
    arm = payload.get("candidate_id")
    seed = payload.get("seed_id")
    cohort = payload.get("cohort")
    if (
        arm not in (rule.baseline_id, rule.candidate_id)
        or seed is None
        or payload["objective_id"] != rule.objective_id
        or payload["split"] != rule.split
        or (rule.cohort is not None and cohort != rule.cohort)
        or (
            rule.measurement_kind is not None
            and payload["measurement_kind"] != rule.measurement_kind
        )
    ):
        return False
    slot = (
        rule.box_id,
        cohort if cohort is not None else "",
        seed,
        payload["unit"],
        payload["measurement_kind"],
        arm,
    )
    exists = db.execute(
        """SELECT 1 FROM stream_samples WHERE box_id=? AND cohort=? AND seed=? AND unit=?
           AND measurement_kind=? AND arm=?""",
        slot,
    ).fetchone()
    if exists is None:
        size = db.execute(
            "SELECT COUNT(*) FROM stream_samples WHERE box_id=?", (rule.box_id,)
        ).fetchone()[0]
        if size >= _MAX_SAMPLE_SLOTS:
            raise TemperStreamError(
                "sample_capacity", f"box {rule.box_id} is at sample capacity"
            )
    db.execute(
        """INSERT INTO stream_samples(box_id, cohort, seed, unit, measurement_kind, arm,
                                      value, availability) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(box_id, cohort, seed, unit, measurement_kind, arm) DO UPDATE SET
        value=excluded.value, availability=excluded.availability""",
        (*slot, payload["value"], payload.get("availability", _Availability.OBSERVED)),
    )
    return True


def _paired_scalar(db: sqlite3.Connection, rule: PairedSeedRule) -> dict[str, Any]:
    pairs = db.execute(
        """SELECT candidate.unit, candidate.measurement_kind, candidate.value AS score,
                  baseline.value AS baseline, candidate.availability AS score_state,
                  baseline.availability AS baseline_state
        FROM stream_samples candidate JOIN stream_samples baseline
        USING (box_id, cohort, seed, unit, measurement_kind)
        WHERE candidate.box_id=? AND candidate.arm=? AND baseline.arm=?
        ORDER BY candidate.cohort, candidate.seed, candidate.unit, candidate.measurement_kind""",
        (rule.box_id, rule.candidate_id, rule.baseline_id),
    ).fetchall()
    units = {pair["unit"] for pair in pairs}
    kinds = {pair["measurement_kind"] for pair in pairs}
    usable = [
        pair
        for pair in pairs
        if pair["score"] is not None and pair["baseline"] is not None
    ]
    states = {
        pair[name] for pair in pairs for name in ("score_state", "baseline_state")
    }
    scalar = {
        "value": None,
        "unit": next(iter(units)) if len(units) == 1 else None,
        "pair_count": len(usable),
        "matched_count": len(pairs),
        "unavailable_count": len(pairs) - len(usable),
        "availability": "pending",
    }
    if not pairs:
        return scalar
    if len(units) != 1 or len(kinds) != 1:
        return {
            **scalar,
            "availability": "unavailable",
            "reason": "incompatible_measurements",
        }
    availability = "observed"
    if _Availability.STALE in states:
        availability = "stale"
    elif _Availability.PROVISIONAL in states or _Availability.UNAVAILABLE in states:
        availability = "provisional"
    if len(usable) < rule.min_pairs:
        if _Availability.UNAVAILABLE in states:
            return {
                **scalar,
                "availability": "unavailable",
                "reason": "unavailable_input",
            }
        return {
            **scalar,
            "availability": availability if availability != "observed" else "pending",
        }
    try:
        delta = math.fsum(
            pair["score"] / len(usable) - pair["baseline"] / len(usable)
            for pair in usable
        )
    except OverflowError:
        return {**scalar, "availability": "unavailable", "reason": "numeric_overflow"}
    if not math.isfinite(delta):
        return {**scalar, "availability": "unavailable", "reason": "numeric_overflow"}
    return {**scalar, "availability": availability, "value": delta}


def _queue_output(
    db: sqlite3.Connection,
    revision: int,
    rule: _RuleType,
    event: dict[str, Any],
    phase: str | None,
    scalar: dict[str, Any],
) -> str:
    cursor = event["cursor"]
    event_id = _identity("temper-output-v1", rule.box_id, revision, cursor)
    terminal = phase in _TERMINAL_PHASES
    existing = db.execute(
        """SELECT 1 FROM stream_temper_outbox WHERE box_id=? AND revision=?
        AND effect IS NOT NULL LIMIT 1""",
        (rule.box_id, revision),
    ).fetchone()
    effect = None
    box_phase = BoxPhase.COMPLETED if terminal else BoxPhase.ARMED
    if not terminal and existing:
        box_phase = BoxPhase.EXHAUSTED
    if (
        not terminal
        and existing is None
        and rule.effect_kind is not None
        and scalar["availability"] == "observed"
        and scalar["value"] is not None
        and scalar["value"] >= rule.effect_threshold
    ):
        box_phase = BoxPhase.TRIGGERED
        effect = {
            "effect_id": _identity(
                "temper-effect-v1", rule.box_id, revision, rule.effect_kind
            ),
            "kind": rule.effect_kind,
            "box_id": rule.box_id,
            "box_revision": revision,
            "source_stream_id": rule.input_stream_id,
            "source_cursor": cursor,
            "output_name": rule.output_name,
            "value": scalar["value"],
        }
    value = {
        **scalar,
        "name": rule.output_name,
        "phase": box_phase.value,
        "source_phase": phase,
        "evaluated_at": event["observed_at"],
        "input_event_id": event["event_id"],
    }
    payload = {
        "box_id": rule.box_id,
        "box_revision": revision,
        "value": value,
        "source_stream_id": rule.input_stream_id,
        "source_cursor": cursor,
    }
    publication = validate_publication(
        {
            "event_id": event_id,
            "stream_id": rule.output_stream_id,
            "kind": EventKind.DERIVED.value,
            "payload": payload,
        }
    )
    db.execute(
        """INSERT INTO stream_temper_outbox(event_id, box_id, revision, source_cursor,
        event, effect, effect_state) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            event_id,
            rule.box_id,
            revision,
            cursor,
            _encode(publication),
            _encode(effect) if effect is not None else None,
            "pending" if effect is not None else None,
        ),
    )
    return _encode(payload)
