from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from .contracts import (
    SCHEMA_VERSION,
    StreamError,
    validate_publication,
    validate_stored_event,
    validate_stream_id,
)
from .views import parse_panel_views

__all__ = ["DEFAULT_MAXIMUM_JOURNAL_BYTES", "StreamStore", "validate_identifier"]

DEFAULT_MAXIMUM_JOURNAL_BYTES = 256 * 1024 * 1024
MAX_PAGE_EVENTS = 100
MAX_SNAPSHOT_EVENTS = 256
MAX_STREAM_SCOPES = 32
_MAX_CURSOR = (1 << 53) - 1
_DATABASE_TIMEOUT_SECONDS = 5
_SQLITE_MAXIMUM_PAGE_COUNT = 4_294_967_294

_SCHEMA = """
CREATE TABLE IF NOT EXISTS streams (
    stream_id TEXT PRIMARY KEY,
    producer_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    cursor INTEGER PRIMARY KEY AUTOINCREMENT,
    stream_id TEXT NOT NULL REFERENCES streams(stream_id),
    event_id TEXT NOT NULL,
    publication TEXT NOT NULL,
    observed_at REAL NOT NULL,
    schema_version TEXT NOT NULL,
    UNIQUE (stream_id, event_id)
);
CREATE INDEX IF NOT EXISTS events_by_stream ON events(stream_id, cursor);
CREATE INDEX IF NOT EXISTS streams_by_producer ON streams(producer_id, stream_id);
CREATE TABLE IF NOT EXISTS panels (
    panel_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    definition TEXT NOT NULL,
    PRIMARY KEY (panel_id, revision)
);
"""


class StreamStore:
    """Persist streams, event receipts, and panel revisions for SYN-6231."""

    def __init__(
        self, path: str | Path, *, maximum_journal_bytes: int = DEFAULT_MAXIMUM_JOURNAL_BYTES
    ) -> None:
        if type(maximum_journal_bytes) is not int or maximum_journal_bytes <= 0:
            raise StreamError(
                "invalid_journal_capacity", "Journal capacity must be a positive integer."
            )
        self.maximum_journal_bytes = maximum_journal_bytes
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDONLY, 0o600)
        os.close(descriptor)
        with _report_capacity_errors(), closing(self._connect()) as connection, connection:
            self._enforce_capacity(connection)
            # A rollback journal records a page at most once per transaction. A reader
            # cannot pin an accumulating WAL, and request I/O occurs outside transactions.
            mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            if mode != "delete":
                raise StreamError(
                    "storage_unavailable", "The stream store requires SQLite DELETE journal mode."
                )
            connection.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA + "\nCOMMIT;")

    def register(
        self, stream_id: object, producer_id: object, *, actor: str | None = None
    ) -> dict[str, Any]:
        stream_id = validate_stream_id(stream_id)
        producer_id = validate_identifier(producer_id, "producer_id")
        if actor is not None and actor != producer_id:
            raise StreamError("forbidden", "A producer may only register its own streams.")
        with self._transaction(write=True) as connection:
            existing = connection.execute(
                "SELECT producer_id FROM streams WHERE stream_id = ?", (stream_id,)
            ).fetchone()
            if actor is not None and (existing is None or existing["producer_id"] != actor):
                raise StreamError("forbidden", "Only the owner may assign a stream to a producer.")
            if existing is not None and existing["producer_id"] != producer_id:
                raise StreamError("stream_conflict", f"Stream {stream_id!r} already has an owner.")
            if existing is None:
                connection.execute(
                    "INSERT INTO streams (stream_id, producer_id) VALUES (?, ?)",
                    (stream_id, producer_id),
                )
        return {"stream_id": stream_id, "producer_id": producer_id}

    def describe(self, stream_id: object, *, actor: str | None = None) -> dict[str, Any]:
        stream_id = validate_stream_id(stream_id)
        with self._transaction() as connection:
            return dict(self._require_stream(connection, stream_id, actor))

    def list_streams(self, *, actor: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT stream_id, producer_id FROM streams"
        with self._transaction() as connection:
            if actor is None:
                rows = connection.execute(query + " ORDER BY stream_id")
            else:
                rows = connection.execute(
                    query + " WHERE producer_id = ? ORDER BY stream_id", (actor,)
                )
            return [dict(row) for row in rows]

    def publish(self, raw: object, *, actor: str | None = None) -> dict[str, Any]:
        event = validate_publication(raw)
        stream_id = event["stream_id"]
        event_id = event["event_id"]
        publication = _encode(event)
        with self._transaction(write=True) as connection:
            self._require_stream(connection, stream_id, actor)
            previous = connection.execute(
                "SELECT cursor, publication FROM events WHERE stream_id = ? AND event_id = ?",
                (stream_id, event_id),
            ).fetchone()
            if previous is not None:
                if previous["publication"] != publication:
                    raise StreamError(
                        "event_conflict", f"Event ID {event_id!r} has different content."
                    )
                cursor = previous["cursor"]
                duplicate = True
            else:
                inserted = connection.execute(
                    "INSERT INTO events (stream_id, event_id, publication, observed_at, schema_version)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (stream_id, event_id, publication, time.time(), SCHEMA_VERSION),
                )
                cursor = inserted.lastrowid
                assert cursor is not None
                duplicate = False
        return {
            "stream_id": stream_id,
            "event_id": event_id,
            "cursor": cursor,
            "duplicate": duplicate,
        }

    def snapshot(
        self, stream_ids: Sequence[str] = (), *, actor: str | None = None, at: int | None = None
    ) -> dict[str, Any]:
        with self._transaction() as connection:
            scope_sql, parameters = self._scope(connection, stream_ids, actor)
            head = self._head(connection, scope_sql, parameters)
            cursor = head if at is None else _check_cursor(at, head)
            rows = connection.execute(
                "SELECT cursor, publication, producer_id, observed_at, schema_version"
                " FROM events JOIN streams USING (stream_id)"
                f" WHERE cursor <= ?{scope_sql} ORDER BY cursor DESC LIMIT ?",
                (cursor, *parameters, MAX_SNAPSHOT_EVENTS + 1),
            ).fetchall()
            return {
                "events": [_stored_event(row) for row in reversed(rows[:MAX_SNAPSHOT_EVENTS])],
                "cursor": cursor,
                "truncated": len(rows) > MAX_SNAPSHOT_EVENTS,
            }

    def events_after(
        self,
        after: int,
        stream_ids: Sequence[str] = (),
        *,
        actor: str | None = None,
        limit: int = MAX_PAGE_EVENTS,
        max_lag: int | None = None,
    ) -> dict[str, Any]:
        if type(limit) is not int or not 1 <= limit <= MAX_PAGE_EVENTS:
            raise StreamError("invalid_limit", f"Page limit must be within 1–{MAX_PAGE_EVENTS}.")
        with self._transaction() as connection:
            scope_sql, parameters = self._scope(connection, stream_ids, actor)
            head = self._head(connection, scope_sql, parameters)
            _check_cursor(after, head)
            if max_lag is not None:
                overflow = connection.execute(
                    "SELECT 1 FROM events JOIN streams USING (stream_id)"
                    f" WHERE cursor > ?{scope_sql} ORDER BY cursor LIMIT 1 OFFSET ?",
                    (after, *parameters, max_lag),
                ).fetchone()
                if overflow is not None:
                    raise StreamError(
                        "snapshot_required",
                        "Follower exceeded its backlog limit. Fetch a snapshot.",
                    )
            rows = connection.execute(
                "SELECT cursor, publication, producer_id, observed_at, schema_version"
                " FROM events JOIN streams USING (stream_id)"
                f" WHERE cursor > ?{scope_sql} ORDER BY cursor LIMIT ?",
                (after, *parameters, limit + 1),
            ).fetchall()
            has_more = len(rows) > limit
            events = [_stored_event(row) for row in rows[:limit]]
            return {
                "events": events,
                "cursor": events[-1]["cursor"] if has_more else head,
                "has_more": has_more,
            }

    def get_panel(self, panel_id: str, *, revision: int | None = None) -> dict[str, Any]:
        panel_id = validate_identifier(panel_id, "panel_id")
        if revision is not None and (type(revision) is not int or not 1 <= revision <= _MAX_CURSOR):
            raise StreamError("invalid_revision", "Panel revision must be a positive integer.")
        with self._transaction() as connection:
            if revision is None:
                row = connection.execute(
                    "SELECT revision, definition FROM panels WHERE panel_id = ?"
                    " ORDER BY revision DESC LIMIT 1",
                    (panel_id,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT revision, definition FROM panels WHERE panel_id = ? AND revision = ?",
                    (panel_id, revision),
                ).fetchone()
            if row is None:
                raise StreamError(
                    "panel_not_found", f"Panel {panel_id!r} has no matching revision."
                )
            return {
                "panel_id": panel_id,
                "revision": row["revision"],
                "definition": json.loads(row["definition"]),
            }

    def preview_panel(
        self, panel_id: str, *, expected_revision: object, definition: object
    ) -> dict[str, Any]:
        panel_id = validate_identifier(panel_id, "panel_id")
        with self._transaction() as connection:
            revision, serialized = self._panel_candidate(
                connection, panel_id, expected_revision, definition
            )
        return {
            "panel_id": panel_id,
            "expected_revision": revision,
            "definition": json.loads(serialized),
            "definition_digest": _digest(serialized),
        }

    def put_panel(
        self,
        panel_id: str,
        *,
        expected_revision: object,
        definition: object,
        definition_digest: object = None,
    ) -> dict[str, Any]:
        panel_id = validate_identifier(panel_id, "panel_id")
        with self._transaction(write=True) as connection:
            revision, serialized = self._panel_candidate(
                connection, panel_id, expected_revision, definition
            )
            if definition_digest is not None and (
                not isinstance(definition_digest, str)
                or not definition_digest.isascii()
                or not hmac.compare_digest(definition_digest, _digest(serialized))
            ):
                raise StreamError("preview_mismatch", "Panel definition differs from its preview.")
            revision += 1
            connection.execute(
                "INSERT INTO panels (panel_id, revision, definition) VALUES (?, ?, ?)",
                (panel_id, revision, serialized),
            )
        return {"panel_id": panel_id, "revision": revision, "definition": json.loads(serialized)}

    def _panel_candidate(
        self,
        connection: sqlite3.Connection,
        panel_id: str,
        expected_revision: object,
        definition: object,
    ) -> tuple[int, str]:
        if type(expected_revision) is not int or not 0 <= expected_revision < _MAX_CURSOR:
            raise StreamError(
                "invalid_revision", "Expected revision must be a non-negative integer."
            )
        if not isinstance(definition, dict):
            raise StreamError("invalid_panel", "Panel definition must be an object.")
        unknown = definition.keys() - {"title", "stream_ids", "columns", "views"}
        if unknown:
            raise StreamError("invalid_panel", f"Unsupported panel fields: {', '.join(sorted(unknown))}.")
        title = definition.get("title")
        if not isinstance(title, str) or not title.strip() or len(title) > 256:
            raise StreamError("invalid_panel", "Panel title must be 1–256 characters.")
        stream_ids = definition.get("stream_ids")
        if not isinstance(stream_ids, list) or not stream_ids:
            raise StreamError("invalid_panel", "Panel stream_ids must be a nonempty array.")
        columns = definition.get("columns", [])
        if not isinstance(columns, list) or any(
            not isinstance(column, str) or not column.strip() for column in columns
        ):
            raise StreamError("invalid_panel", "Panel columns must be an array of field names.")
        parse_panel_views(definition)
        try:
            serialized = _encode(definition)
        except (TypeError, ValueError, RecursionError) as exc:
            raise StreamError("invalid_panel", "Panel definition must use finite JSON.") from exc
        if len(serialized.encode("utf-8")) > 32_768:
            raise StreamError("invalid_panel", "Panel definition exceeds 32768 bytes.")
        row = connection.execute(
            "SELECT COALESCE(MAX(revision), 0) FROM panels WHERE panel_id = ?", (panel_id,)
        ).fetchone()
        revision = row[0]
        if revision != expected_revision:
            raise StreamError(
                "revision_conflict",
                f"Panel {panel_id!r} expected revision {expected_revision}, current revision is {revision}.",
            )
        self._scope(connection, stream_ids, None)
        return revision, serialized

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=_DATABASE_TIMEOUT_SECONDS)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with _report_capacity_errors(), closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                self._enforce_capacity(connection)
            yield connection

    def _enforce_capacity(self, connection: sqlite3.Connection) -> None:
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        pages_max = min(self.maximum_journal_bytes // page_size, _SQLITE_MAXIMUM_PAGE_COUNT)
        if pages_max == 0:
            raise StreamError(
                "journal_capacity_exceeded", "Journal capacity cannot hold one SQLite page."
            )
        actual = connection.execute(f"PRAGMA max_page_count={pages_max}").fetchone()[0]
        if actual > pages_max:
            raise StreamError(
                "journal_capacity_exceeded",
                "The existing stream journal exceeds its capacity limit.",
            )

    @staticmethod
    def _require_stream(
        connection: sqlite3.Connection, stream_id: str, actor: str | None
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT stream_id, producer_id FROM streams WHERE stream_id = ?", (stream_id,)
        ).fetchone()
        if actor is not None and (row is None or row["producer_id"] != actor):
            raise StreamError("forbidden", f"Producer has no access to stream {stream_id!r}.")
        if row is None:
            raise StreamError("unknown_stream", f"Stream {stream_id!r} is not registered.")
        return row

    def _scope(
        self, connection: sqlite3.Connection, stream_ids: Sequence[str], actor: str | None
    ) -> tuple[str, tuple[str, ...]]:
        if len(stream_ids) > MAX_STREAM_SCOPES:
            raise StreamError("invalid_scope", f"View allows up to {MAX_STREAM_SCOPES} streams.")
        scopes = tuple(validate_stream_id(stream_id) for stream_id in stream_ids)
        if len(set(scopes)) != len(scopes):
            raise StreamError("invalid_scope", "Stream scope contains duplicate IDs.")
        for stream_id in scopes:
            self._require_stream(connection, stream_id, actor)
        if scopes:
            placeholders = ", ".join("?" for _ in scopes)
            return f" AND stream_id IN ({placeholders})", scopes
        if actor is not None:
            return " AND producer_id = ?", (actor,)
        return "", ()

    @staticmethod
    def _head(connection: sqlite3.Connection, scope_sql: str, parameters: tuple[str, ...]) -> int:
        if not scope_sql:
            return connection.execute("SELECT COALESCE(MAX(cursor), 0) FROM events").fetchone()[0]
        return connection.execute(
            "SELECT COALESCE(MAX(cursor), 0) FROM events JOIN streams USING (stream_id)"
            f" WHERE 1=1{scope_sql}",
            parameters,
        ).fetchone()[0]


@contextmanager
def _report_capacity_errors() -> Iterator[None]:
    try:
        yield
    except sqlite3.Error as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_FULL:
            raise StreamError(
                "journal_capacity_exceeded", "The stream journal cannot allocate more storage."
            ) from exc
        raise


def validate_identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 256:
        raise StreamError("invalid_identifier", f"{field} must be a bounded identifier.")
    if any(character.isspace() or not character.isprintable() for character in value):
        raise StreamError("invalid_identifier", f"{field} must be a bounded identifier.")
    return value


def _check_cursor(cursor: int, head: int) -> int:
    if type(cursor) is not int or not 0 <= cursor <= _MAX_CURSOR:
        raise StreamError("invalid_cursor", "Cursor must be a non-negative JSON-safe integer.")
    if cursor > head:
        raise StreamError("snapshot_required", "Cursor is ahead of this store. Fetch a snapshot.")
    return cursor


def _stored_event(row: sqlite3.Row) -> dict[str, Any]:
    return validate_stored_event(
        {
            **json.loads(row["publication"]),
            "cursor": row["cursor"],
            "producer_id": row["producer_id"],
            "observed_at": row["observed_at"],
            "schema_version": row["schema_version"],
        }
    )


def _digest(serialized: str) -> str:
    return hashlib.sha256(serialized.encode()).hexdigest()


def _encode(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
