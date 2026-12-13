"""Bounded public projection of Temper's committed attempt journal."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import UUID

from ..run_results import ATTEMPTS_AFTER_ERROR, is_attempt_cursor
from .temper_glyph_journal import declared_id

__all__ = [
    "ATTEMPT_LIMIT", "TEMPER_JOURNAL", "TemperResultsNotReady", "attempt_id", "read_temper_summary",
    "settlement_id",
]

TEMPER_JOURNAL = "temper_journal.sqlite"
ATTEMPT_LIMIT = 100
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
_SQLITE_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


class TemperResultsNotReady(Exception):
    """The journal exists but holds no committed checkpoint yet, or a writer holds it: retry."""


def attempt_id(run_id: str, slot_index: int) -> str:
    return str(declared_id("hillclimb-temper-attempt", (run_id, str(slot_index))))


def settlement_id(run_id: str, sequence: int) -> str:
    return str(declared_id("hillclimb-temper-settlement", (run_id, str(sequence))))


def _read_object(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError("Temper receipt must be run-local")
    with path.open("rb") as stream:
        raw = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError("Temper receipt exceeds the read limit")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError("Expected a Temper receipt object")
    return value


def _settled_attempt(
    identity: str, sequence: int, slot_index: int, payload: dict
) -> dict:
    attempt = attempt_id(identity, slot_index)
    settlement = settlement_id(identity, sequence)
    if (payload.get("run_id"), payload.get("seq")) != (identity, sequence):
        raise ValueError("Temper settlement belongs to another run or sequence")
    if (
        payload.get("attempt_id", attempt) != attempt
        or payload.get("settlement_id", settlement) != settlement
    ):
        raise ValueError("Temper settlement disagrees with its committed identity")
    effect = f"{payload['step']}:{payload['slot_tag']}"
    status = payload["eval_status"]
    verdict = None
    if status != "cancelled":
        verdict = {
            "id": str(declared_id("trial-judgment", (identity, effect))),
            "status": status,
            "score": payload["val_score"] if status == "ok" else None,
            "promoted": payload["promoted"],
        }
    return {
        "verdict": verdict,
        "settlement": {
            "id": settlement,
            "producer_sequence": sequence,
            "cumulative_spend_micros": payload.get("spent_micros"),
        },
        "candidate_id": payload.get("candidate_id"),
    }


def read_temper_summary(
    directory: Path,
    run_id: UUID,
    *,
    immutable_backup: bool = False,
    attempts_after: int | None = None,
) -> dict:
    """Read one page of attempts and committed evaluations at one SQLite snapshot.

    A page holds at most ``ATTEMPT_LIMIT`` attempts with ``slot_index`` greater than
    ``attempts_after``. ``attempts_next_after`` names the cursor for the next page.
    """
    if attempts_after is not None and not is_attempt_cursor(attempts_after):
        raise TypeError(ATTEMPTS_AFTER_ERROR)
    after = -1 if attempts_after is None else attempts_after
    identity = str(run_id)
    journal = directory / TEMPER_JOURNAL
    if journal.is_symlink() or not journal.is_file():
        raise ValueError("Temper journal must be a run-local regular file")
    if immutable_backup and any(
        journal.with_name(journal.name + extension).exists()
        for extension in ("-wal", "-shm", "-journal")
    ):
        raise ValueError("Temper backup has journal sidecars")
    uri = journal.resolve().as_uri() + (
        "?mode=ro&immutable=1" if immutable_backup else "?mode=ro"
    )
    try:
        return _read_snapshot(directory, journal, uri, identity, after, attempts_after)
    except sqlite3.OperationalError as error:
        if (getattr(error, "sqlite_errorcode", 0) & 0xFF) in _SQLITE_BUSY_CODES:
            raise TemperResultsNotReady(f"Temper journal is busy: {error}") from error
        raise


def _read_snapshot(
    directory: Path, journal: Path, uri: str, identity: str, after: int, attempts_after: int | None,
) -> dict:
    # Closeout publishes the receipt after committing its checkpoint. Read it
    # before opening the SQLite snapshot so it cannot advance past that snapshot.
    try:
        receipt = _read_object(directory / "receipt.json")
    except FileNotFoundError:
        receipt = None
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
        conn.execute("BEGIN")
        registered = conn.execute(
            "SELECT run_id, plan_digest, version, payload FROM checkpoint WHERE singleton = 1"
        ).fetchone()
        if registered is None:
            raise TemperResultsNotReady("Temper journal has no committed checkpoint yet")
        if registered[0] != identity:
            raise ValueError("Temper checkpoint belongs to another run")
        _, digest, checkpoint, raw = registered
        state = json.loads(raw)
        if (state["run_id"], state["plan_digest"]) != (identity, digest):
            raise ValueError("Temper checkpoint disagrees with its journal")
        (attempts_total,) = conn.execute("SELECT count(*) FROM attempts").fetchone()
        (attempts_remaining,) = conn.execute(
            "SELECT count(*) FROM attempts WHERE slot_index > ?", (after,)
        ).fetchone()
        attempts = {}
        slots_by_tag = {}
        for slot, phase, tag in conn.execute(
            "SELECT slot_index, state, slot_tag FROM attempts WHERE slot_index > ?"
            " ORDER BY slot_index LIMIT ?",
            (after, ATTEMPT_LIMIT),
        ):
            attempts[slot] = {
                "id": attempt_id(identity, slot),
                "slot_index": slot,
                "state": phase,
                "slot_tag": tag,
                "verdict": None,
                "settlement": None,
                "candidate_id": None,
            }
            if tag is not None:
                if tag in slots_by_tag:
                    raise ValueError("Temper attempt tag is assigned more than once")
                slots_by_tag[tag] = slot
        for sequence, raw in conn.execute(
            """SELECT sequence, payload FROM committed_events
               WHERE json_extract(payload, '$.kind') = 'settled'
               AND json_extract(payload, '$.slot_tag') IN (SELECT value FROM json_each(?))
               ORDER BY sequence""",
            (json.dumps(list(slots_by_tag)),),
        ):
            payload = json.loads(raw)
            slot = payload.get("slot_index", slots_by_tag.get(payload["slot_tag"]))
            if slot not in attempts:
                continue
            attempt = attempts[slot]
            if (
                attempt["state"] != "settled"
                or attempt["slot_tag"] != payload["slot_tag"]
                or attempt["settlement"] is not None
            ):
                raise ValueError("Temper settlement does not bind one settled attempt")
            attempt.update(_settled_attempt(identity, sequence, slot, payload))
    resolved = _read_object(directory / "resolved_plan.json")
    encoded = json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()
    if "sha256:" + hashlib.sha256(encoded).hexdigest() != digest:
        raise ValueError("Temper resolved plan disagrees with its checkpoint")
    approved_digest = resolved["plan_digest_sha256"]
    summary = {
        "run_id": identity,
        "status": state["machine"]["phase"],
        "heldout": None,
        "plan_digest_sha256": approved_digest,
        "checkpoint_seq": checkpoint,
        "attempts": list(attempts.values()),
        "attempt_count": attempts_total,
        "attempt_page_limit": ATTEMPT_LIMIT,
        "attempts_after": attempts_after,
        "attempts_truncated": attempts_remaining > len(attempts),
        "attempts_next_after": (
            max(attempts) if attempts_remaining > len(attempts) else None
        ),
        "receipt_available": False,
    }
    if receipt is not None:
        if (
            receipt["run_id"] != identity
            or receipt["plan_digest_sha256"] != approved_digest
        ):
            raise ValueError("Temper receipt disagrees with its checkpoint")
        summary.update(
            {
                "status": receipt["status"],
                "heldout": receipt["heldout_score"],
                "receipt_available": True,
                "seed_heldout": receipt["seed_heldout_score"],
                "champion_policy_id": receipt["champion_policy_id"],
                "spent_usd_micros": receipt["spent_usd_micros"],
            }
        )
    return summary
