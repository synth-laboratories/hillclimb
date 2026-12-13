"""Durable resume point for an AR run on the Temper machine (SYN-6478, SYN-6479).

The Temper runner commits the transition receipts, latest checkpoint, lane
intents and settlement receipt in a run-local SQLite transaction. The JSONL
journal and checkpoint file are compatibility projections. A reopened run
repairs its projection from the durable record and retains the incumbent,
usage, and lane identities. Legacy runs can still load a standalone checkpoint.

The checkpoint binds the run ID and the plan digest. A checkpoint from another run or
another plan refuses with `temper_checkpoint_mismatch`; an unreadable or unknown
checkpoint refuses with `temper_checkpoint_invalid`. The checkpoint also carries the
run's pre-registration digest; the runner refuses a resume whose freshly computed
pre-registration differs (`temper_checkpoint_mismatch`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Optional

from .temper_machine import (
    ActiveLane,
    DispatchLaneIntent,
    MachineDecision,
    SwarmInput,
    SwarmMachineState,
    SwarmPhase,
    TransitionReceipt,
)
from .topologies.base import AgentOutcome

__all__ = [
    "CHECKPOINT_FILE",
    "CHECKPOINT_SCHEMA",
    "AttemptState",
    "TemperTransition",
    "TemperCheckpoint",
    "TemperCheckpointError",
    "attempt_states",
    "claim_attempt",
    "commit_transition",
    "committed_temper_events",
    "has_checkpoint",
    "lane_turns_seen",
    "last_event_seq",
    "load_checkpoint",
    "plan_digest",
    "repair_transition_projection",
    "unsettled_slot_tags",
    "write_checkpoint",
]

CHECKPOINT_SCHEMA = "hillclimb.temper-checkpoint.v1"
CHECKPOINT_FILE = "temper_checkpoint.json"
_TRANSITIONS = "temper_transitions.jsonl"
_AUTHORITY = "temper_journal.sqlite"



class TemperCheckpointError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


def _checkpoint_object(value: object, *, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TemperCheckpointError(
            "temper_checkpoint_invalid", f"Temper checkpoint field {field_name} must be an object",
        )
    return value


def plan_digest(plan: object) -> str:
    """Stable identity of the resolved plan the checkpoint belongs to."""
    to_dict = getattr(plan, "to_dict", None)
    body = to_dict() if callable(to_dict) else repr(plan)
    encoded = json.dumps(body, sort_keys=True, default=str, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class TemperCheckpoint:
    run_id: str
    plan_digest: str
    machine: SwarmMachineState
    seed_policy_id: str
    seed_score: Optional[float]
    champion_id: str
    champion_score: Optional[float]
    candidates: Mapping[str, Mapping[str, str]]
    metrics: Mapping[str, Mapping[str, float]]
    val_scores: Mapping[str, float]
    feasible_ids: tuple[str, ...]
    critic_accepted: tuple[str, ...]
    critic_withheld: tuple[str, ...]
    operator_guidance: tuple[Mapping[str, object], ...]
    outcomes: tuple[AgentOutcome, ...]
    counters: Mapping[str, int]
    flags: Mapping[str, bool] = field(default_factory=dict)
    event_seq: int = 0
    # Digest of the run's frozen pre-registration (`temper_prereg`); a resume refuses on mismatch.
    preregistration_digest: str = ""
    # Per-model usage rows (`provider/model` -> public row), cumulative across restarts.
    model_usage: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Swarm lane -> last turn number issued (`r{turn}-w{lane}` tags); empty for old checkpoints.
    lane_turns: Mapping[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        machine = asdict(self.machine)
        machine["phase"] = self.machine.phase.value
        return {
            "schema": CHECKPOINT_SCHEMA,
            "run_id": self.run_id,
            "plan_digest": self.plan_digest,
            "machine": machine,
            "seed_policy_id": self.seed_policy_id,
            "seed_score": self.seed_score,
            "champion_id": self.champion_id,
            "champion_score": self.champion_score,
            "candidates": {key: dict(value) for key, value in self.candidates.items()},
            "metrics": {key: dict(value) for key, value in self.metrics.items()},
            "val_scores": dict(self.val_scores),
            "feasible_ids": list(self.feasible_ids),
            "critic_accepted": list(self.critic_accepted),
            "critic_withheld": list(self.critic_withheld),
            "operator_guidance": [dict(entry) for entry in self.operator_guidance],
            "outcomes": [asdict(outcome) for outcome in self.outcomes],
            "counters": dict(self.counters),
            "flags": dict(self.flags),
            "event_seq": self.event_seq,
            "preregistration_digest": self.preregistration_digest,
            "model_usage": {key: dict(row) for key, row in self.model_usage.items()},
            "lane_turns": {str(lane): int(turn) for lane, turn in self.lane_turns.items()},
        }

    @classmethod
    def from_dict(cls, document: object) -> TemperCheckpoint:
        raw = _checkpoint_object(document, field_name="checkpoint")
        if raw.get("schema") != CHECKPOINT_SCHEMA:
            raise TemperCheckpointError(
                "temper_checkpoint_invalid", f"Unknown checkpoint schema {raw.get('schema')!r}"
            )
        try:
            machine_raw = dict(_checkpoint_object(raw["machine"], field_name="machine"))
            machine_raw["phase"] = SwarmPhase(machine_raw["phase"])
            machine_raw["active_lanes"] = tuple(
                ActiveLane(**lane) for lane in machine_raw.get("active_lanes", ())
            )
            outcomes = tuple(
                AgentOutcome(**{**outcome, "sub_objective_ids": tuple(outcome.get("sub_objective_ids", ()))})
                for outcome in (
                    _checkpoint_object(row, field_name="outcomes entry") for row in raw["outcomes"]
                )
            )
            candidates = _checkpoint_object(raw["candidates"], field_name="candidates")
            metrics = _checkpoint_object(raw["metrics"], field_name="metrics")
            counters = _checkpoint_object(raw["counters"], field_name="counters")
            flags = _checkpoint_object(raw.get("flags", {}), field_name="flags")
            if any(type(value) is not bool for value in flags.values()):
                raise TemperCheckpointError(
                    "temper_checkpoint_invalid", "Temper checkpoint flags must be booleans",
                )
            model_usage = _checkpoint_object(raw.get("model_usage", {}), field_name="model_usage")
            lane_turns = _checkpoint_object(raw.get("lane_turns", {}), field_name="lane_turns")
            return cls(
                run_id=str(raw["run_id"]),
                plan_digest=str(raw["plan_digest"]),
                machine=SwarmMachineState(**machine_raw),
                seed_policy_id=str(raw["seed_policy_id"]),
                seed_score=raw["seed_score"],
                champion_id=str(raw["champion_id"]),
                champion_score=raw["champion_score"],
                candidates={
                    key: dict(_checkpoint_object(value, field_name="candidates entry"))
                    for key, value in candidates.items()
                },
                metrics={
                    key: dict(_checkpoint_object(value, field_name="metrics entry"))
                    for key, value in metrics.items()
                },
                val_scores=dict(raw["val_scores"]),
                feasible_ids=tuple(raw["feasible_ids"]),
                critic_accepted=tuple(raw["critic_accepted"]),
                critic_withheld=tuple(raw["critic_withheld"]),
                operator_guidance=tuple(dict(entry) for entry in raw["operator_guidance"]),
                outcomes=outcomes,
                counters={key: int(value) for key, value in counters.items()},
                flags=dict(flags),
                event_seq=int(raw.get("event_seq", 0)),
                preregistration_digest=str(raw.get("preregistration_digest", "")),
                model_usage={
                    key: dict(_checkpoint_object(row, field_name="model_usage entry"))
                    for key, row in model_usage.items()
                },
                lane_turns={int(lane): int(turn) for lane, turn in lane_turns.items()},
            )
        except TemperCheckpointError:
            raise
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise TemperCheckpointError(
                "temper_checkpoint_invalid", f"Malformed Temper checkpoint: {error}"
            ) from error


def has_checkpoint(run_dir: Path) -> bool:
    authority = run_dir / _AUTHORITY
    if authority.is_file():
        with closing(sqlite3.connect(authority.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if _journal_checkpoint(conn) is not None or _has_retained_journal_work(conn):
                return True
    return (run_dir / CHECKPOINT_FILE).is_file()


def _journal_checkpoint(conn: sqlite3.Connection) -> tuple[str, str, int, str] | None:
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'checkpoint'").fetchone():
        return None
    return conn.execute("SELECT run_id, plan_digest, version, payload FROM checkpoint WHERE singleton = 1").fetchone()


def _has_retained_journal_work(conn: sqlite3.Connection) -> bool:
    tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return any(
        conn.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone() is not None
        for name in ("transitions", "attempts", "committed_events") if name in tables
    )


def _load_journal_checkpoint(run_dir: Path) -> TemperCheckpoint | None:
    authority = run_dir / _AUTHORITY
    if not authority.is_file():
        return None
    with closing(sqlite3.connect(authority.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        retained = _journal_checkpoint(conn)
        if retained is None:
            if _has_retained_journal_work(conn):
                raise TemperCheckpointError("temper_checkpoint_mismatch", "Durable journal has no checkpoint row")
            return None
        run_id, digest, version, payload = retained
        checkpoint = TemperCheckpoint.from_dict(json.loads(payload))
        if (run_id, digest, version) != (checkpoint.run_id, checkpoint.plan_digest, checkpoint.machine.version):
            raise TemperCheckpointError("temper_checkpoint_mismatch", "Checkpoint row disagrees with its payload")
        first_version = _validate_journal(conn, checkpoint)
    _legacy_transition_prefix(run_dir / _TRANSITIONS, first_version)
    return checkpoint


def _validate_journal(conn: sqlite3.Connection, checkpoint: TemperCheckpoint) -> int:
    first, last, count = conn.execute("SELECT min(version), max(version), count(*) FROM transitions").fetchone()
    if first is None or first < 1 or last != checkpoint.machine.version or count != last - first + 1:
        raise TemperCheckpointError("temper_checkpoint_mismatch", "Transition journal is incomplete or has the wrong version")
    tail = None
    for version, raw in conn.execute("SELECT version, receipt FROM transitions ORDER BY version"):
        tail = _checkpoint_object(json.loads(raw), field_name="transition receipt")
        for name, expected in (("seq", version), ("before_version", version - 1), ("after_version", version)):
            if type(tail.get(name)) is not int or tail[name] != expected:
                raise TemperCheckpointError("temper_checkpoint_mismatch", f"Transition {version} has an inconsistent {name}")
    assert tail is not None
    machine = checkpoint.machine
    if any(tail.get(key) != value for key, value in (
        ("after_phase", machine.phase.value), ("dispatched", machine.dispatched), ("settled", machine.settled),
        ("active_lane_count", len(machine.active_lanes)), ("stop_reason", machine.stop_reason),
    )):
        raise TemperCheckpointError("temper_checkpoint_mismatch", "Last transition disagrees with the machine checkpoint")
    for sequence, raw in conn.execute("SELECT sequence, payload FROM committed_events ORDER BY sequence"):
        event = _checkpoint_object(json.loads(raw), field_name="committed event")
        if (
            not 0 < sequence <= checkpoint.event_seq
            or event.get("run_id") != checkpoint.run_id
            or type(event.get("seq")) is not int or event["seq"] != sequence
            or type(event.get("temper_source_seq")) is not int or event["temper_source_seq"] != sequence
        ):
            raise TemperCheckpointError("temper_checkpoint_mismatch", f"Committed event {sequence} disagrees with its journal")
    return first


class AttemptState(StrEnum):
    PLANNED = "planned"
    ISSUED = "issued"
    SETTLED = "settled"


@dataclass(frozen=True, slots=True)
class TemperTransition:
    input: SwarmInput
    receipt: TransitionReceipt
    planned_slots: tuple[int, ...]

    @classmethod
    def from_decision(cls, command: SwarmInput, decision: MachineDecision) -> TemperTransition:
        return cls(command, decision.receipt, tuple(
            intent.slot_index for intent in decision.intents if isinstance(intent, DispatchLaneIntent)
        ))

    def to_dict(self) -> dict[str, Any]:
        return {**self.receipt.to_dict(), "input": asdict(self.input)}


def commit_transition(
    run_dir: Path, checkpoint: TemperCheckpoint, transitions: Sequence[TemperTransition],
    *, settled_slot: int | None = None, events: Sequence[Mapping[str, object]] = (),
) -> None:
    """Commit the state and emitted intents before publishing or executing them."""
    payload = json.dumps(checkpoint.to_dict(), sort_keys=True, separators=(",", ":"))
    version = checkpoint.machine.version
    predecessor = version - len(transitions)
    if not transitions or any(
        row.receipt.seq != seq or row.receipt.before_version != seq - 1
        for seq, row in enumerate(transitions, predecessor + 1)
    ):
        raise TemperCheckpointError("temper_checkpoint_invalid", "Non-contiguous transition")
    with closing(sqlite3.connect(run_dir / _AUTHORITY)) as conn:
        conn.execute("PRAGMA synchronous = FULL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS transitions (
                version INTEGER PRIMARY KEY, receipt TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS committed_events (
                sequence INTEGER PRIMARY KEY, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                slot_index INTEGER PRIMARY KEY,
                state TEXT NOT NULL CHECK (state IN ('planned', 'issued', 'settled')),
                slot_tag TEXT, model TEXT
            );
            CREATE TABLE IF NOT EXISTS checkpoint (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                run_id TEXT NOT NULL, plan_digest TEXT NOT NULL,
                version INTEGER NOT NULL, payload TEXT NOT NULL
            );
        """)
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute(
                "SELECT run_id, plan_digest, version FROM checkpoint WHERE singleton = 1"
            ).fetchone()
            if previous is not None and previous != (
                checkpoint.run_id, checkpoint.plan_digest, predecessor,
            ):
                raise TemperCheckpointError("temper_checkpoint_mismatch", "Durable transition predecessor differs")
            for row in transitions:
                conn.execute(
                    "INSERT INTO transitions VALUES (?, ?)",
                    (row.receipt.seq, json.dumps(row.to_dict(), sort_keys=True, separators=(",", ":"))),
                )
                conn.executemany(
                    "INSERT INTO attempts (slot_index, state) VALUES (?, ?)",
                    ((slot, AttemptState.PLANNED) for slot in row.planned_slots),
                )
            for event in events:
                conn.execute(
                    "INSERT INTO committed_events VALUES (?, ?)",
                    (event["seq"], json.dumps(event, sort_keys=True, separators=(",", ":"))),
                )
            if settled_slot is not None:
                changed = conn.execute(
                    "INSERT INTO attempts (slot_index, state) VALUES (?, 'settled') "
                    "ON CONFLICT(slot_index) DO UPDATE SET state = 'settled' WHERE attempts.state <> 'settled'",
                    (settled_slot,),
                ).rowcount
                if changed != 1:
                    raise TemperCheckpointError("temper_attempt_conflict", f"Attempt {settled_slot} already settled")
            conn.execute(
                "INSERT INTO checkpoint VALUES (1, ?, ?, ?, ?) "
                "ON CONFLICT(singleton) DO UPDATE SET version = excluded.version, payload = excluded.payload",
                (checkpoint.run_id, checkpoint.plan_digest, version, payload),
            )


def committed_temper_events(run_dir: Path) -> list[dict[str, Any]]:
    authority = run_dir / _AUTHORITY
    if not authority.is_file():
        return []
    with closing(sqlite3.connect(authority)) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'committed_events'"
        ).fetchone():
            return []
        return [
            json.loads(row[0]) for row in conn.execute("SELECT payload FROM committed_events ORDER BY sequence")
        ]


def attempt_states(run_dir: Path) -> dict[int, AttemptState]:
    authority = run_dir / _AUTHORITY
    if not authority.is_file():
        return {}
    with closing(sqlite3.connect(authority)) as conn:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'attempts'"
        ).fetchone():
            return {}
        return {slot: AttemptState(state) for slot, state in conn.execute("SELECT slot_index, state FROM attempts")}


def claim_attempt(run_dir: Path, slot_index: int, *, slot_tag: str, model: str) -> None:
    """Record uncertainty before handing an attempt to an external executor."""
    with closing(sqlite3.connect(run_dir / _AUTHORITY)) as conn, conn:
        conn.execute("PRAGMA synchronous = FULL")
        changed = conn.execute(
            "UPDATE attempts SET state = 'issued', slot_tag = ?, model = ? "
            "WHERE slot_index = ? AND state = 'planned'",
            (slot_tag, model, slot_index),
        ).rowcount
        if changed != 1:
            raise TemperCheckpointError(
                "temper_attempt_conflict", f"Attempt {slot_index} is absent or already issued",
            )


def _legacy_transition_prefix(target: Path, first_version: int) -> list[bytes]:
    legacy: list[bytes] = []
    if first_version > 1 and target.is_file():
        with target.open("rb") as handle:
            for expected in range(1, first_version):
                line = handle.readline()
                try:
                    receipt = json.loads(line)
                except (ValueError, RecursionError) as error:
                    raise TemperCheckpointError(
                        "temper_checkpoint_invalid", f"Unreadable legacy transition {expected}",
                    ) from error
                if not isinstance(receipt, Mapping) or type(receipt.get("seq")) is not int or receipt["seq"] != expected:
                    raise TemperCheckpointError(
                        "temper_checkpoint_invalid", f"Legacy transition {expected} is out of order",
                    )
                legacy.append(line)
    return legacy


def repair_transition_projection(run_dir: Path, version: int) -> None:
    """Rebuild a lagging or torn JSONL suffix from committed transition receipts."""
    authority = run_dir / _AUTHORITY
    if not authority.is_file():
        return
    with closing(sqlite3.connect(authority)) as conn:
        rows = conn.execute("SELECT version, receipt FROM transitions ORDER BY version").fetchall()
    if not rows:
        return
    start = rows[0][0]
    if rows[-1][0] != version or len(rows) != version - start + 1:
        raise TemperCheckpointError("temper_checkpoint_mismatch", "Transition journal does not match checkpoint")
    target = run_dir / _TRANSITIONS
    legacy = _legacy_transition_prefix(target, start)
    staging = target.with_suffix(".tmp")
    with staging.open("wb") as handle:
        handle.writelines(legacy)
        for _, receipt in rows:
            handle.write(receipt.encode() + b"\n")
    os.replace(staging, target)


def write_checkpoint(run_dir: Path, checkpoint: TemperCheckpoint) -> Path:
    """Atomically replace the run's checkpoint (write, fsync, rename, fsync directory)."""
    target = run_dir / CHECKPOINT_FILE
    staging = run_dir / f".{CHECKPOINT_FILE}.tmp"
    data = json.dumps(checkpoint.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    with staging.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, target)
    directory = os.open(run_dir, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return target


def last_event_seq(events_jsonl: Path) -> int:
    """Highest `seq` in a run's events log (0 when absent); torn trailing lines are skipped."""
    if not events_jsonl.is_file():
        return 0
    highest = 0
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                seq = json.loads(line).get("seq")
            except ValueError:
                continue
            if type(seq) is int and seq > highest:
                highest = seq
    return highest


def unsettled_slot_tags(events_jsonl: Path, *, step: int) -> tuple[str, ...]:
    """Slot tags started at `step` that never settled (lanes cut off by a restart)."""
    if not events_jsonl.is_file():
        return ()
    started: dict[str, None] = {}
    settled: set[str] = set()
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("step") != step:
                continue
            # `lane_failed` names its slot `tag`; it already closed that attempt as an error.
            tag = event.get("tag") if event.get("kind") == "lane_failed" else event.get("slot_tag")
            if not isinstance(tag, str) or not tag:
                continue
            if event.get("kind") == "slot_progress":
                started[tag] = None
            elif event.get("kind") in ("settled", "lane_failed"):
                settled.add(tag)
    return tuple(tag for tag in started if tag not in settled)


_SWARM_TAG = re.compile(r"r([0-9]+)-w([0-9]+)")


def lane_turns_seen(events_jsonl: Path) -> dict[int, int]:
    """Highest turn per swarm lane among the slot tags in a run's events log."""
    if not events_jsonl.is_file():
        return {}
    seen: dict[int, int] = {}
    with events_jsonl.open("rb") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            for key in ("slot_tag", "tag"):
                tag = event.get(key)
                match = _SWARM_TAG.fullmatch(tag) if isinstance(tag, str) else None
                if match is not None:
                    turn, lane = int(match.group(1)), int(match.group(2))
                    seen[lane] = max(seen.get(lane, 0), turn)
    return seen


def load_checkpoint(run_dir: Path, *, run_id: str, plan: object) -> Optional[TemperCheckpoint]:
    """The run's checkpoint, or None when the run never reached its first one."""
    path = run_dir / CHECKPOINT_FILE
    try:
        checkpoint = _load_journal_checkpoint(run_dir)
        if checkpoint is None:
            if not path.is_file():
                return None
            checkpoint = TemperCheckpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except TemperCheckpointError:
        raise
    except (OSError, RecursionError, ValueError, sqlite3.Error) as error:
        raise TemperCheckpointError(
            "temper_checkpoint_invalid", f"Unreadable Temper checkpoint at {run_dir}: {error}"
        ) from error
    if checkpoint.run_id != run_id:
        raise TemperCheckpointError(
            "temper_checkpoint_mismatch",
            f"Checkpoint belongs to run {checkpoint.run_id}, not {run_id}",
        )
    expected = plan_digest(plan)
    if checkpoint.plan_digest != expected:
        raise TemperCheckpointError(
            "temper_checkpoint_mismatch", "Checkpoint was written for a different plan"
        )
    return checkpoint
