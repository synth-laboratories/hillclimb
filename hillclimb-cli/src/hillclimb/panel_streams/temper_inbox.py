"""Durable local recipient for stream Temper wake and notification intents."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .contracts import validate_stream_id
from .temper_rules import TemperStreamError, _is_number, _validate_identifier

__all__ = ["EffectInbox"]

_EFFECT_ID = re.compile(r"[0-9a-f]{64}")
_EFFECT_KEYS = frozenset(
    {
        "effect_id",
        "kind",
        "box_id",
        "box_revision",
        "source_stream_id",
        "source_cursor",
        "output_name",
        "value",
    }
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS temper_inbox (
    sequence INTEGER PRIMARY KEY,
    effect_id TEXT NOT NULL UNIQUE,
    intent TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS temper_inbox_pending ON temper_inbox(sequence)
WHERE acknowledged = 0;
"""


def _effect_id(value: object) -> str:
    if not isinstance(value, str) or _EFFECT_ID.fullmatch(value) is None:
        raise TemperStreamError(
            "invalid_effect", "effect_id must be a lowercase SHA-256 identity"
        )
    return value


def _encode(effect: dict[str, Any]) -> str:
    if not isinstance(effect, dict) or effect.keys() != _EFFECT_KEYS:
        raise TemperStreamError("invalid_effect", "unexpected Temper effect fields")
    _effect_id(effect["effect_id"])
    validate_stream_id(effect["source_stream_id"])
    _validate_identifier(effect["box_id"], "box_id")
    _validate_identifier(effect["output_name"], "output_name")
    if (
        effect["kind"] not in ("notify_user", "wake_agent")
        or not _is_number(effect["value"])
        or any(
            type(effect[name]) is not int or not 1 <= effect[name] < (1 << 53)
            for name in ("box_revision", "source_cursor")
        )
    ):
        raise TemperStreamError(
            "invalid_effect", "invalid Temper effect kind, value, revision, or cursor"
        )
    return json.dumps(effect, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EffectInbox:
    """Receipt store with idempotent acceptance and one-shot acknowledgement."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(_SCHEMA)

    def accept(self, effect: dict[str, Any]) -> None:
        """Persist an intent or return the receipt already bound to its identity."""
        body = _encode(effect)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            effect_id = effect["effect_id"]
            existing = db.execute(
                "SELECT intent FROM temper_inbox WHERE effect_id = ?",
                (effect_id,),
            ).fetchone()
            if existing is not None:
                if existing[0] != body:
                    raise TemperStreamError(
                        "effect_conflict",
                        f"effect ID {effect_id} has different content",
                    )
                return
            db.execute(
                "INSERT INTO temper_inbox(effect_id, intent) VALUES (?, ?)",
                (effect_id, body),
            )

    def contains(self, effect_id: str) -> bool:
        """Read back acceptance even after a recipient acknowledges the intent."""
        with closing(sqlite3.connect(self.path)) as db:
            return (
                db.execute(
                    "SELECT 1 FROM temper_inbox WHERE effect_id = ?",
                    (_effect_id(effect_id),),
                ).fetchone()
                is not None
            )

    def pending(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """List oldest unacknowledged intents without changing recipient state."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise TemperStreamError(
                "invalid_limit", "inbox limit must be between 1 and 1000"
            )
        with closing(sqlite3.connect(self.path)) as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    """SELECT intent FROM temper_inbox WHERE acknowledged = 0
                    ORDER BY sequence LIMIT ?""",
                    (limit,),
                )
            ]

    def acknowledge(self, effect_id: str) -> bool:
        """Acknowledge one accepted effect and retain its deduplication receipt."""
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute(
                """UPDATE temper_inbox SET acknowledged = 1
                WHERE effect_id = ? AND acknowledged = 0""",
                (_effect_id(effect_id),),
            )
            return result.rowcount == 1
