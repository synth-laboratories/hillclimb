"""Durable SQLite WAL store + SHA-256 content-addressed storage for `hillclimb serve`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
import threading
from typing import Any

from ..research_work import RESEARCH_EVENT
from ..objective_measurements import MAX_OBJECTIVE_MEASUREMENTS, OBJECTIVE_MEASURED
from ..temper_boxes import MAX_TEMPER_FIRING_EVENTS
from .limit_watchdog import wall_cutoff
from .store_schema import (
    SCHEMA_SQL,
    decode_event,
    decode_message,
    decode_output,
    decode_run,
    decode_sandbox,
    dumps_json,
    parse_cursor,
)
from .wire import new_wire_id, utc_now_rfc3339

__all__ = ["SwarmsStore"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NON_TERMINAL_TASK_STATES = ("queued", "running", "pending", "paused", "pausing", "cancelling")
_TERMINAL_RUN_TO_TASK_STATE: dict[str, str] = {
    "completed": "completed",
    "partial": "completed",
    "cancelled": "cancelled",
    "failed": "failed",
}

_RUN_WITH_WALL_LIMIT = """
SELECT runs.*, CASE WHEN state = 'in_doubt' AND execution_closed = 0 THEN (
    SELECT payload_json FROM run_events
    WHERE run_events.run_id = runs.run_id AND kind = 'run.limit_reached'
      AND json_extract(payload_json, '$.stop_reason') = 'wall_time_seconds_max'
    ORDER BY sequence DESC LIMIT 1
) END AS wall_limit_event_json
FROM runs
"""


def _decode_observed_run(row: sqlite3.Row) -> dict[str, Any]:
    record = decode_run(row)
    if raw := row["wall_limit_event_json"]:
        event = json.loads(raw)
        # Old journals have the observation time but no cutoff details.
        cutoff = event.get("wall_cutoff")
        if cutoff is None and type(event.get("at_ms")) is int:
            cutoff = wall_cutoff(record, event["at_ms"])
        if cutoff is not None:
            record["wall_cutoff"] = cutoff
    return record


class SwarmsStore:
    """Thread-safe SQLite WAL + CAS storage for local multi-run Swarms gateway."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        directory_stat = self.state_dir.stat()
        self._directory_identity = f"{directory_stat.st_dev}:{directory_stat.st_ino}"
        self.db_path = self.state_dir / "serve.sqlite"
        self.cas_dir = self.state_dir / "cas" / "sha256"
        self.cas_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._idem_cond = threading.Condition()
        self._idem_inflight: set[tuple[str, str]] = set()
        self._write_conn = self._open_write_connection()
        with self._lock:
            self._write_conn.executescript(SCHEMA_SQL)
            self._write_conn.commit()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize SQLite writes with `BEGIN IMMEDIATE` and guaranteed rollback on any error."""
        with self._lock:
            if self._tx_depth > 0:
                sp = f"sp_{self._tx_depth}"
                self._tx_depth += 1
                self._write_conn.execute(f"SAVEPOINT {sp}")
                try:
                    yield self._write_conn
                except BaseException:
                    if self._write_conn.in_transaction:
                        self._write_conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                        self._write_conn.execute(f"RELEASE SAVEPOINT {sp}")
                    raise
                else:
                    self._write_conn.execute(f"RELEASE SAVEPOINT {sp}")
                finally:
                    self._tx_depth -= 1
                return
            self._write_conn.execute("BEGIN IMMEDIATE")
            self._tx_depth = 1
            try:
                yield self._write_conn
                self._write_conn.commit()
            except BaseException:
                if self._write_conn.in_transaction:
                    self._write_conn.rollback()
                raise
            finally:
                self._tx_depth = 0

    def _open_write_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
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
            self._write_conn.close()

    # -- CAS -----------------------------------------------------------------

    def put_cas_bytes(self, content: bytes) -> tuple[str, int]:
        """Atomically persist content bytes under `cas/sha256/<digest>`."""
        digest = hashlib.sha256(content).hexdigest()
        dest = self.cas_dir / digest
        if not dest.is_file():
            tmp_path: Path | None = None
            try:
                with NamedTemporaryFile(
                    mode="wb", dir=self.cas_dir, prefix=".cas.", delete=False
                ) as handle:
                    tmp_path = Path(handle.name)
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, dest)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        return digest, len(content)

    def get_cas_bytes(self, digest_sha256: str) -> bytes | None:
        """Read immutable CAS bytes after strict 64-hex digest validation."""
        if not _SHA256_RE.fullmatch(digest_sha256):
            return None
        path = self.cas_dir / digest_sha256
        return path.read_bytes() if path.is_file() else None

    # -- Idempotency ---------------------------------------------------------

    def lookup_idempotency(
        self, scope: str, key: str, request_hash: str
    ) -> tuple[str, tuple[int, dict[str, Any]] | None]:
        """Return `('miss', None)`, `('replay', (status, body))`, or `('conflict', None)`."""
        conn = self._open_read_connection()
        try:
            row = conn.execute(
                "SELECT request_hash, status_code, response_json FROM idempotency_keys "
                "WHERE scope = ? AND idem_key = ?",
                (scope, key),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return "miss", None
        if str(row["request_hash"]) != request_hash:
            return "conflict", None
        return "replay", (int(row["status_code"]), json.loads(str(row["response_json"])))

    def save_idempotency(
        self,
        scope: str,
        key: str,
        request_hash: str,
        status_code: int,
        payload: Mapping[str, Any],
    ) -> None:
        with self._write_tx():
            self._write_conn.execute(
                "INSERT OR REPLACE INTO idempotency_keys "
                "(scope, idem_key, request_hash, status_code, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (scope, key, request_hash, int(status_code), dumps_json(dict(payload)), utc_now_rfc3339()),
            )
        self.release_idempotency(scope, key)

    def save_idempotency_once(
        self,
        scope: str,
        key: str,
        request_hash: str,
        status_code: int,
        payload: Mapping[str, Any],
    ) -> tuple[str, tuple[int, dict[str, Any]] | None]:
        """Atomically insert an idempotency record once via `INSERT OR IGNORE`.

        Returns `('saved', (status_code, payload))` when inserted, `('replay', (status, body))`
        when an identical request already exists, or `('conflict', None)` on hash mismatch.
        """
        payload_copy = dict(payload)
        with self._write_tx():
            cur = self._write_conn.execute(
                "INSERT OR IGNORE INTO idempotency_keys "
                "(scope, idem_key, request_hash, status_code, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    scope,
                    key,
                    request_hash,
                    int(status_code),
                    dumps_json(payload_copy),
                    utc_now_rfc3339(),
                ),
            )
            if cur.rowcount == 1:
                result: tuple[str, tuple[int, dict[str, Any]] | None] = (
                    "saved",
                    (int(status_code), payload_copy),
                )
            else:
                row = self._write_conn.execute(
                    "SELECT request_hash, status_code, response_json FROM idempotency_keys "
                    "WHERE scope = ? AND idem_key = ?",
                    (scope, key),
                ).fetchone()
                assert row is not None
                if str(row["request_hash"]) != request_hash:
                    result = ("conflict", None)
                else:
                    result = (
                        "replay",
                        (int(row["status_code"]), json.loads(str(row["response_json"]))),
                    )
        self.release_idempotency(scope, key)
        return result

    def claim_idempotency(
        self, scope: str, key: str, request_hash: str
    ) -> tuple[str, tuple[int, dict[str, Any]] | None]:
        """Atomically serialize concurrent retries for `(scope, key)`.

        Waits while another in-process request owns `(scope, key)`, then checks durable state
        and either returns `('replay', (status, body))` / `('conflict', None)` or claims the
        in-flight slot and returns `('claimed', None)`.
        """
        slot = (scope, key)
        with self._idem_cond:
            while slot in self._idem_inflight:
                self._idem_cond.wait()
            with self._lock:
                row = self._write_conn.execute(
                    "SELECT request_hash, status_code, response_json FROM idempotency_keys "
                    "WHERE scope = ? AND idem_key = ?",
                    (scope, key),
                ).fetchone()
            if row is not None:
                if str(row["request_hash"]) != request_hash:
                    return "conflict", None
                return "replay", (int(row["status_code"]), json.loads(str(row["response_json"])))
            self._idem_inflight.add(slot)
            return "claimed", None

    def release_idempotency(self, scope: str, key: str) -> None:
        """Release an in-flight `(scope, key)` claim and wake waiting retries."""
        slot = (scope, key)
        with self._idem_cond:
            if slot in self._idem_inflight:
                self._idem_inflight.discard(slot)
                self._idem_cond.notify_all()

    @contextmanager
    def idempotency_slot(
        self, scope: str, key: str | None, request_hash: str
    ) -> Iterator[tuple[str, tuple[int, dict[str, Any]] | None]]:
        """Serialize `(scope, key)` execution and always release the in-flight claim on exit."""
        if not key:
            yield "unkeyed", None
            return
        status, cached = self.claim_idempotency(scope, key, request_hash)
        if status != "claimed":
            yield status, cached
            return
        try:
            yield "claimed", None
        finally:
            self.release_idempotency(scope, key)

    # -- Runs ----------------------------------------------------------------

    def create_run(
        self, record: Mapping[str, Any], *, owner_id: str | None = None,
    ) -> dict[str, Any]:
        now = str(record.get("created_at") or utc_now_rfc3339())
        with self._write_tx():
            self._write_conn.execute(
                """
                INSERT INTO runs (
                    run_id, hillclimb_run_id, thread_id, state, profile, topology, algorithm,
                    model, provider, goal_message, budget_usd, wall_time_seconds, maximum_tokens,
                    pause_retention_seconds, parallel_workers, labels_json, labels_revision,
                    limits_revision, limits_history_json, guidance_json, inputs_json, config_json,
                    metadata_json, control_json, pause_json, failure_json, result_summary_json,
                    spent_usd, total_tokens, input_tokens, output_tokens, cached_tokens,
                    metric_calls, best_score, seed_score, answer_text, menu_revision,
                    execution_closed, accounting_final, cleanup_complete, result_available,
                    created_at, started_at, closed_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    str(record["run_id"]),
                    str(record["hillclimb_run_id"]),
                    str(record["thread_id"]),
                    str(record["state"]),
                    str(record["profile"]),
                    str(record["topology"]),
                    str(record["algorithm"]),
                    str(record["model"]),
                    str(record["provider"]),
                    str(record["goal_message"]),
                    float(record["budget_usd"]),
                    record.get("wall_time_seconds"),
                    record.get("maximum_tokens"),
                    record.get("pause_retention_seconds"),
                    int(record.get("parallel_workers") or 1),
                    dumps_json(dict(record.get("labels") or {})),
                    int(record.get("labels_revision", 1)),
                    int(record.get("limits_revision", 0)),
                    dumps_json(list(record.get("limits_history") or [])),
                    dumps_json(list(record.get("guidance") or [])),
                    dumps_json(record["inputs"]) if record.get("inputs") is not None else None,
                    dumps_json(dict(record.get("config") or {})),
                    dumps_json(dict(record.get("metadata") or {})),
                    dumps_json(record["control"]) if record.get("control") is not None else None,
                    dumps_json(record["pause"]) if record.get("pause") is not None else None,
                    dumps_json(record["failure"]) if record.get("failure") is not None else None,
                    dumps_json(record["result_summary"]) if record.get("result_summary") is not None else None,
                    record.get("spent_usd"),
                    int(record.get("total_tokens") or 0),
                    int(record.get("input_tokens") or 0),
                    int(record.get("output_tokens") or 0),
                    int(record.get("cached_tokens") or 0),
                    int(record.get("metric_calls") or 0),
                    record.get("best_score"),
                    record.get("seed_score"),
                    record.get("answer_text"),
                    record.get("menu_revision"),
                    int(bool(record.get("execution_closed", False))),
                    int(bool(record.get("accounting_final", False))),
                    int(bool(record.get("cleanup_complete", False))),
                    int(bool(record.get("result_available", False))),
                    now,
                    record.get("started_at"),
                    record.get("closed_at"),
                    now,
                ),
            )
            if owner_id is not None:
                self._write_conn.execute(
                    "INSERT INTO run_execution_owners (run_id, owner_id, claimed_at) "
                    "VALUES (?, ?, ?)",
                    (record["run_id"], owner_id, now),
                )
        found = self.get_run(str(record["run_id"]))
        assert found is not None
        return found

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        conn = self._open_read_connection()
        try:
            row = conn.execute(_RUN_WITH_WALL_LIMIT + " WHERE run_id = ?", (run_id,)).fetchone()
        finally:
            conn.close()
        return _decode_observed_run(row) if row is not None else None

    def count_runs(self) -> int:
        conn = self._open_read_connection()
        try:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM runs").fetchone()
        finally:
            conn.close()
        return int(row["cnt"]) if row is not None else 0

    def list_runs(
        self,
        *,
        limit: int = 20,
        cursor: str | None = None,
        state: str | None = None,
        created_after: str | None = None,
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        bounded = max(1, min(100, int(limit)))
        after_seq = parse_cursor(cursor)
        clauses: list[str] = []
        params: list[Any] = []
        if after_seq is not None:
            clauses.append("seq_id < ?")
            params.append(after_seq)
        if state is not None and state.strip():
            clauses.append("state = ?")
            params.append(state.strip())
        if created_after is not None and created_after.strip():
            clauses.append("created_at > ?")
            params.append(created_after.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                _RUN_WITH_WALL_LIMIT + f" {where_sql} ORDER BY seq_id DESC LIMIT ?",
                (*params, bounded + 1),
            ).fetchall()
        finally:
            conn.close()
        has_more = len(rows) > bounded
        page = [_decode_observed_run(r) for r in rows[:bounded]]
        next_cursor = str(page[-1]["seq_id"]) if (has_more and page) else None
        return page, has_more, next_cursor

    def execution_owner(self, run_id: str) -> str | None:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT owner_id FROM run_execution_owners WHERE run_id = ?", (run_id,),
            ).fetchone()
        return str(row["owner_id"]) if row is not None else None

    def record_native_daemon(self, run_id: str, socket_path: str, pid: int) -> None:
        with self._write_tx():
            self._write_conn.execute(
                "INSERT INTO run_native_daemons (run_id, socket_path, pid) VALUES (?, ?, ?)",
                (run_id, socket_path, pid),
            )

    def native_daemon(self, run_id: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT socket_path, pid FROM run_native_daemons WHERE run_id = ?", (run_id,),
            ).fetchone()
            return (str(row["socket_path"]), int(row["pid"])) if row is not None else None

    def adopt_native_execution(
        self, run_id: str, owner_id: str, *, previous_pid: int, pid: int,
    ) -> bool:
        with self._write_tx():
            known = self._write_conn.execute(
                "SELECT pid FROM run_native_daemons WHERE run_id = ?", (run_id,),
            ).fetchone()
            if known is None or known["pid"] != previous_pid:
                return False
            adopted = self._write_conn.execute(
                "UPDATE run_execution_owners SET owner_id = ?, claimed_at = ? "
                "WHERE run_id = ? AND EXISTS (SELECT 1 FROM runs WHERE run_id = ? "
                "AND execution_closed = 0 AND state IN ('running', 'pausing', 'paused', 'cancelling'))",
                (owner_id, utc_now_rfc3339(), run_id, run_id),
            ).rowcount
            if adopted and pid != previous_pid:
                self._write_conn.execute("UPDATE run_native_daemons SET pid = ? WHERE run_id = ?", (pid, run_id))
            return bool(adopted)

    def adopt_temper_execution(self, run_id: str, owner_id: str) -> bool:
        """Claim an interrupted in-process (Temper-path) run for this gateway."""
        with self._write_tx():
            return bool(self._write_conn.execute(
                "UPDATE run_execution_owners SET owner_id = ?, claimed_at = ? "
                "WHERE run_id = ? AND NOT EXISTS (SELECT 1 FROM run_native_daemons WHERE run_id = ?) "
                "AND EXISTS (SELECT 1 FROM runs WHERE run_id = ? "
                "AND execution_closed = 0 AND state IN ('running', 'pausing', 'paused', 'cancelling'))",
                (owner_id, utc_now_rfc3339(), run_id, run_id, run_id),
            ).rowcount)

    def native_daemon_sequence(self, run_id: str) -> int:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT max(json_extract(extra_json, '$.native_sequence')) "
                "FROM run_events WHERE run_id = ?", (run_id,),
            ).fetchone()
            return int(row[0] or 0)

    def events_of_kind(self, run_id: str, kind: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND kind = ? ORDER BY sequence",
                (run_id, kind),
            ).fetchall()
            return [decode_event(row) for row in rows]

    def interrupted_executions(self) -> list[str]:
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT run_id FROM runs WHERE execution_closed = 0 "
                "AND state IN ('queued', 'running', 'pausing', 'paused', 'cancelling')"
            ).fetchall()
        return [str(row["run_id"]) for row in rows]

    def mark_execution_in_doubt(self, run_id: str, detail: str) -> bool:
        """Retain the control receipt and record unconfirmed execution ownership."""
        failure = {"code": "run_owner_unavailable", "detail": detail}
        now = utc_now_rfc3339()
        with self._write_tx():
            changed = self._write_conn.execute(
                "UPDATE runs SET state = 'in_doubt', pause_json = NULL, failure_json = ?, "
                "metadata_json = json_remove(json_set(metadata_json, '$.last_observed_slots', "
                "CASE WHEN json_type(metadata_json, '$.live_slots') = 'array' "
                "THEN json_extract(metadata_json, '$.live_slots') ELSE json('[]') END), '$.live_slots'), "
                "updated_at = ? "
                "WHERE run_id = ? AND execution_closed = 0 AND state <> 'in_doubt'",
                (dumps_json(failure), now, run_id),
            ).rowcount
            if changed:
                row = self._write_conn.execute(
                    "SELECT json_extract(metadata_json, '$.last_observed_slots') FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                last_slots = json.loads(row[0])
                self._insert_event_locked(
                    run_id=run_id,
                    event_id=new_wire_id("evt"),
                    kind="run.in_doubt",
                    original_kind="in_doubt",
                    observed_at=now,
                    payload={**failure, "last_observed_slots": last_slots},
                    extra=failure,
                )
        return changed == 1

    def update_run(
        self, run_id: str, *, only_open: bool = False, **fields: Any,
    ) -> dict[str, Any] | None:
        with self._write_tx():
            if not self._update_run_locked(run_id, only_open=only_open, fields=fields):
                return None
        return self.get_run(run_id)

    def update_labels_cas(
        self,
        run_id: str,
        *,
        expected_revision: int,
        labels: Mapping[str, str],
    ) -> tuple[dict[str, Any] | None, int | None]:
        """Atomically update run labels fenced by `labels_revision = expected_revision`.

        Returns `(updated_record, new_revision)` on success, `(None, current_revision)` on CAS
        conflict, or `(None, None)` when `run_id` does not exist.
        """
        now = utc_now_rfc3339()
        clean_labels = {str(k): str(v) for k, v in labels.items()}
        with self._write_tx():
            cur = self._write_conn.execute(
                "UPDATE runs SET labels_json = ?, labels_revision = labels_revision + 1, updated_at = ? "
                "WHERE run_id = ? AND labels_revision = ?",
                (dumps_json(clean_labels), now, run_id, int(expected_revision)),
            )
            if cur.rowcount == 1:
                row = self._write_conn.execute(
                    _RUN_WITH_WALL_LIMIT + " WHERE run_id = ?", (run_id,)
                ).fetchone()
                assert row is not None
                decoded = _decode_observed_run(row)
                return decoded, int(decoded["labels_revision"])
            row = self._write_conn.execute(
                "SELECT labels_revision FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None, None
            return None, int(row["labels_revision"])

    def _update_run_locked(self, run_id: str, *, only_open: bool, fields: Mapping[str, Any]) -> bool:
        json_map = {
            "labels": "labels_json",
            "limits_history": "limits_history_json",
            "guidance": "guidance_json",
            "inputs": "inputs_json",
            "config": "config_json",
            "metadata": "metadata_json",
            "control": "control_json",
            "pause": "pause_json",
            "failure": "failure_json",
            "result_summary": "result_summary_json",
        }
        bool_cols = {"execution_closed", "accounting_final", "cleanup_complete", "result_available"}
        now = utc_now_rfc3339()
        assignments: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]
        for key, value in fields.items():
            if key in json_map:
                assignments.append(f"{json_map[key]} = ?")
                values.append(dumps_json(value) if value is not None else None)
            elif key in bool_cols:
                assignments.append(f"{key} = ?")
                values.append(int(bool(value)))
            else:
                assignments.append(f"{key} = ?")
                values.append(value)
        values.append(run_id)
        terminal_task_state = _TERMINAL_RUN_TO_TASK_STATE.get(str(fields.get("state") or ""))
        open_condition = " AND execution_closed = 0" if only_open else ""
        changed = self._write_conn.execute(
            f"UPDATE runs SET {', '.join(assignments)} WHERE run_id = ?{open_condition}",
            values,
        ).rowcount
        if not changed:
            return False
        if terminal_task_state is not None:
            self._finalize_tasks_locked(run_id, terminal_task_state, now)
        return True

    def record_docker_lease(
        self, run_id: str, name: str, daemon_id: str, container_id: str | None,
    ) -> None:
        """Record a creation intent, then attach the immutable Docker ID before start."""
        with self._write_tx():
            if container_id is None:
                self._write_conn.execute(
                    "INSERT INTO run_docker_lease_scopes (run_id, directory_identity) VALUES (?, ?) "
                    "ON CONFLICT(run_id) DO NOTHING",
                    (run_id, self._directory_identity),
                )
                changed = self._write_conn.execute(
                    "INSERT INTO run_docker_leases (run_id, lease_name, daemon_id) "
                    "SELECT runs.run_id, ?, ? FROM runs JOIN run_docker_lease_scopes USING (run_id) "
                    "WHERE runs.run_id = ? AND execution_closed = 0 AND directory_identity = ?",
                    (name, daemon_id, run_id, self._directory_identity),
                ).rowcount
            else:
                changed = self._write_conn.execute(
                    "UPDATE run_docker_leases SET container_id = ? "
                    "WHERE run_id = ? AND lease_name = ? AND daemon_id = ? AND container_id IS NULL "
                    "AND EXISTS (SELECT 1 FROM runs JOIN run_docker_lease_scopes USING (run_id) "
                    "WHERE runs.run_id = ? AND execution_closed = 0 AND directory_identity = ?)",
                    (container_id, run_id, name, daemon_id, run_id, self._directory_identity),
                ).rowcount
            if changed != 1:
                raise RuntimeError(f"Could not record Docker lease {name} for {run_id}")

    def interrupted_docker_leases(self) -> dict[str, list[tuple[str, str | None]]]:
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT leases.run_id, leases.daemon_id, leases.container_id "
                "FROM run_docker_leases AS leases JOIN runs USING (run_id) "
                "JOIN run_docker_lease_scopes USING (run_id) "
                "WHERE runs.execution_closed = 0 AND directory_identity = ? AND NOT EXISTS "
                "(SELECT 1 FROM run_closeouts WHERE run_id = leases.run_id)",
                (self._directory_identity,),
            ).fetchall()
        leases: dict[str, list[tuple[str, str | None]]] = {}
        for row in rows:
            leases.setdefault(row["run_id"], []).append((row["daemon_id"], row["container_id"]))
        return leases

    def settle_recovered_docker_run(self, run_id: str) -> dict[str, Any] | None:
        """Close interrupted execution after all of its Docker leases are gone."""
        now = utc_now_rfc3339()
        detail = "Gateway restarted during execution and removed the recorded Docker workers"
        with self._write_tx():
            row = self._write_conn.execute(
                "SELECT * FROM runs WHERE run_id = ? AND execution_closed = 0", (run_id,),
            ).fetchone()
            if row is None:
                return None
            record = decode_run(row)
            metadata = dict(record["metadata"] or {})
            if "live_slots" in metadata:
                metadata["last_observed_slots"] = metadata.pop("live_slots")
            self._update_run_locked(run_id, only_open=True, fields={
                "state": "partial", "pause": None, "closed_at": now, "metadata": metadata,
                "failure": {"code": "gateway_interrupted", "detail": detail},
                "execution_closed": True, "cleanup_complete": True, "accounting_final": False,
            })
            self._write_conn.execute(
                "UPDATE run_sandboxes SET state = 'destroyed', destroyed_at = ?, observed_at = ? "
                "WHERE run_id = ?",
                (now, now, run_id),
            )
            return self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.partial",
                original_kind="partial", observed_at=now,
                payload={"detail": detail, "execution_closed": True, "cleanup_complete": True, "accounting_final": False},
            )

    def stage_closeout(
        self, run_id: str, *, fields: Mapping[str, Any], sandbox_id: str,
        outputs: list[tuple[str, bytes, str]], event_extra: Mapping[str, Any],
    ) -> bool:
        """Retain an owner's finished result before exposing it to clients."""
        references = []
        for filename, content, media_type in outputs:
            digest, size = self.put_cas_bytes(content)
            references.append((new_wire_id("out"), filename, digest, size, media_type))
        document = {
            "schema_version": "hillclimb.gateway-closeout.v1",
            "fields": dict(fields), "sandbox_id": sandbox_id, "outputs": references,
            "event_id": new_wire_id("evt"), "event_extra": dict(event_extra),
        }
        with self._write_tx():
            return bool(self._write_conn.execute(
                "INSERT INTO run_closeouts (run_id, owner_id, document_json) "
                "SELECT runs.run_id, owners.owner_id, ? FROM runs "
                "JOIN run_execution_owners AS owners ON owners.run_id = runs.run_id "
                "WHERE runs.run_id = ? AND execution_closed = 0 "
                "ON CONFLICT(run_id) DO NOTHING",
                (dumps_json(document), run_id),
            ).rowcount)

    def pending_closeouts(self) -> list[str]:
        with self._lock:
            return [str(row[0]) for row in self._write_conn.execute("SELECT run_id FROM run_closeouts")]

    def publish_closeout(self, run_id: str, *, recovering: bool = False) -> dict[str, Any] | None:
        """Commit a staged result, artifact references, and its terminal event together."""
        with self._write_tx():
            row = self._write_conn.execute(
                "SELECT pending.document_json FROM run_closeouts AS pending "
                "JOIN run_execution_owners AS owners USING (run_id) "
                "WHERE pending.run_id = ? AND pending.owner_id = owners.owner_id",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            document = json.loads(row["document_json"])
            if not isinstance(document, dict) or document.get("schema_version") != "hillclimb.gateway-closeout.v1":
                raise ValueError(f"Unsupported closeout schema for {run_id}")
            fields = document["fields"]
            if recovering:
                for _, filename, digest, size, _ in document["outputs"]:
                    content = self.get_cas_bytes(digest)
                    if content is None or len(content) != size or hashlib.sha256(content).hexdigest() != digest:
                        raise ValueError(f"Missing or corrupt closeout artifact {filename} for {run_id}")
            if not self._update_run_locked(run_id, only_open=True, fields=fields):
                return None
            closed_at = fields["closed_at"]
            self._write_conn.executemany(
                "INSERT INTO run_outputs (run_id, output_id, filename, state, revision_id, "
                "digest_sha256, byte_size, media_type, created_at) "
                "VALUES (?, ?, ?, 'available', 'rev_1', ?, ?, ?, ?)",
                ((run_id, *output, closed_at) for output in document["outputs"]),
            )
            if fields["cleanup_complete"]:
                self._write_conn.execute(
                    "UPDATE run_sandboxes SET state = 'destroyed', destroyed_at = ?, observed_at = ? "
                    "WHERE run_id = ? AND sandbox_id = ?",
                    (closed_at, closed_at, run_id, document["sandbox_id"]),
                )
            event = self._insert_event_locked(
                run_id=run_id, event_id=document["event_id"], kind=f"run.{fields['state']}",
                original_kind=fields["state"], observed_at=closed_at, extra=document["event_extra"],
            )
            self._write_conn.execute("DELETE FROM run_closeouts WHERE run_id = ?", (run_id,))
            return event

    # -- Events --------------------------------------------------------------

    def append_event(
        self,
        *,
        run_id: str,
        event_id: str,
        kind: str,
        original_kind: str,
        usage: Any = None,
        observed_at: str | None = None,
        approval_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._write_tx():
            if kind == RESEARCH_EVENT and payload is not None and type(payload.get("revision")) is int:
                prior = self._latest_research_event(self._write_conn, run_id)
                previous_revision = (prior["payload"] or {}).get("revision") if prior is not None else None
                if type(previous_revision) is int and previous_revision >= payload["revision"]:
                    return prior
            return self._insert_event_locked(
                run_id=run_id,
                event_id=event_id,
                kind=kind,
                original_kind=original_kind,
                usage=usage,
                observed_at=observed_at or utc_now_rfc3339(),
                approval_id=approval_id,
                payload=payload,
                extra=extra,
            )

    def _insert_event_locked(
        self,
        *,
        run_id: str,
        event_id: str,
        kind: str,
        original_kind: str,
        observed_at: str,
        usage: Any = None,
        approval_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = self._write_conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) AS max_seq FROM run_events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        seq = int(row["max_seq"]) + 1 if row is not None else 1
        self._write_conn.execute(
            """
            INSERT INTO run_events (
                run_id, event_id, sequence, kind, original_kind,
                usage_json, observed_at, approval_id, payload_json, extra_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event_id,
                seq,
                kind,
                original_kind,
                dumps_json(usage) if usage is not None else None,
                observed_at,
                approval_id,
                dumps_json(dict(payload)) if payload is not None else None,
                dumps_json(dict(extra)) if extra is not None else None,
            ),
        )
        created = self._write_conn.execute(
            "SELECT * FROM run_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        assert created is not None
        return decode_event(created)

    def list_events(
        self,
        run_id: str,
        *,
        limit: int = 20,
        cursor: str | None = None,
        after_sequence: int | None = None,
    ) -> tuple[list[dict[str, Any]], bool, str | None, str | None]:
        bounded = max(1, min(200, int(limit)))
        min_seq = after_sequence if after_sequence is not None else (parse_cursor(cursor) or 0)
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND sequence > ? "
                "ORDER BY sequence ASC LIMIT ?",
                (run_id, min_seq, bounded + 1),
            ).fetchall()
            latest = conn.execute(
                "SELECT MAX(sequence) AS max_seq FROM run_events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        finally:
            conn.close()
        has_more = len(rows) > bounded
        page = [decode_event(r) for r in rows[:bounded]]
        next_cursor = str(page[-1]["sequence"]) if (has_more and page) else None
        max_seq = latest["max_seq"] if latest is not None else None
        resume_cursor = str(int(max_seq)) if max_seq is not None else None
        return page, has_more, next_cursor, resume_cursor

    # -- Messages, Outputs, Tasks, Sandboxes ---------------------------------

    def append_message(
        self,
        *,
        run_id: str,
        message_id: str,
        thread_id: str,
        author: str,
        kind: str,
        body: Mapping[str, Any],
        state: Mapping[str, Any],
        reply_to_message_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_rfc3339()
        with self._write_tx():
            row = self._write_conn.execute(
                "SELECT COALESCE(MAX(sequence), 0) AS max_seq FROM run_messages WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            seq = int(row["max_seq"]) + 1 if row is not None else 1
            self._write_conn.execute(
                """
                INSERT INTO run_messages (
                    run_id, message_id, thread_id, author, kind, sequence,
                    body_json, state_json, reply_to_message_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    message_id,
                    thread_id,
                    author,
                    kind,
                    seq,
                    dumps_json(dict(body)),
                    dumps_json(dict(state)),
                    reply_to_message_id,
                    now,
                    now,
                ),
            )
            created = self._write_conn.execute(
                "SELECT * FROM run_messages WHERE message_id = ?", (message_id,)
            ).fetchone()
        assert created is not None
        return decode_message(created)

    def get_message(self, run_id: str, message_id: str) -> dict[str, Any] | None:
        conn = self._open_read_connection()
        try:
            row = conn.execute(
                "SELECT * FROM run_messages WHERE run_id = ? AND message_id = ?",
                (run_id, message_id),
            ).fetchone()
        finally:
            conn.close()
        return decode_message(row) if row is not None else None

    def list_messages(
        self, run_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        bounded = max(1, min(100, int(limit)))
        after_seq = parse_cursor(cursor) or 0
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM run_messages WHERE run_id = ? AND sequence > ? "
                "ORDER BY sequence ASC LIMIT ?",
                (run_id, after_seq, bounded + 1),
            ).fetchall()
        finally:
            conn.close()
        has_more = len(rows) > bounded
        page = [decode_message(r) for r in rows[:bounded]]
        next_cursor = str(page[-1]["sequence"]) if (has_more and page) else None
        return page, has_more, next_cursor

    def save_output(
        self,
        *,
        run_id: str,
        output_id: str,
        filename: str,
        content: bytes,
        media_type: str,
        revision_id: str = "rev_1",
    ) -> dict[str, Any]:
        digest, byte_size = self.put_cas_bytes(content)
        now = utc_now_rfc3339()
        with self._write_tx():
            self._write_conn.execute(
                """
                INSERT INTO run_outputs (
                    run_id, output_id, filename, state, revision_id,
                    digest_sha256, byte_size, media_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(output_id) DO NOTHING
                """,
                (run_id, output_id, filename, "available", revision_id, digest, byte_size, media_type, now),
            )
            created = self._write_conn.execute(
                "SELECT * FROM run_outputs WHERE output_id = ?", (output_id,)
            ).fetchone()
        assert created is not None
        if any(created[key] != value for key, value in {
            "run_id": run_id, "filename": filename, "revision_id": revision_id,
            "digest_sha256": digest, "media_type": media_type,
        }.items()):
            raise ValueError(f"Output ID {output_id} already refers to a different artifact")
        return decode_output(created)

    def get_output(self, run_id: str, output_id: str) -> dict[str, Any] | None:
        conn = self._open_read_connection()
        try:
            row = conn.execute(
                "SELECT * FROM run_outputs WHERE run_id = ? AND output_id = ?",
                (run_id, output_id),
            ).fetchone()
        finally:
            conn.close()
        return decode_output(row) if row is not None else None

    def list_outputs(
        self, run_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        bounded = max(1, min(100, int(limit)))
        after_id = parse_cursor(cursor) or 0
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM run_outputs WHERE run_id = ? AND id > ? ORDER BY id ASC LIMIT ?",
                (run_id, after_id, bounded + 1),
            ).fetchall()
        finally:
            conn.close()
        has_more = len(rows) > bounded
        page = [decode_output(r) for r in rows[:bounded]]
        next_cursor = str(page[-1]["id"]) if (has_more and page) else None
        return page, has_more, next_cursor

    def named_outputs(self, run_id: str, filenames: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        placeholders = ", ".join("?" for _ in filenames)
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                f"SELECT * FROM run_outputs WHERE run_id = ? AND filename IN ({placeholders}) ORDER BY id",
                (run_id, *filenames),
            ).fetchall()
        finally:
            conn.close()
        return {str(row["filename"]): decode_output(row) for row in rows}

    def upsert_task(self, run_id: str, task_id: str, state: str) -> None:
        now = utc_now_rfc3339()
        with self._write_tx():
            self._write_conn.execute(
                """
                INSERT INTO run_tasks (run_id, task_id, state, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, task_id) DO UPDATE SET state = excluded.state, updated_at = excluded.updated_at
                """,
                (run_id, task_id, state, now),
            )

    def _finalize_tasks_locked(self, run_id: str, final_state: str, now: str) -> int:
        placeholders = ", ".join("?" for _ in _NON_TERMINAL_TASK_STATES)
        cur = self._write_conn.execute(
            f"UPDATE run_tasks SET state = ?, updated_at = ? "
            f"WHERE run_id = ? AND state IN ({placeholders})",
            (final_state, now, run_id, *_NON_TERMINAL_TASK_STATES),
        )
        return int(cur.rowcount)

    def finalize_tasks(self, run_id: str, final_state: str) -> int:
        """Transition any remaining non-terminal tasks for `run_id` to `final_state`."""
        now = utc_now_rfc3339()
        with self._write_tx():
            return self._finalize_tasks_locked(run_id, final_state, now)

    def list_tasks(
        self, run_id: str, *, limit: int = 20, cursor: str | None = None
    ) -> tuple[list[dict[str, Any]], bool, str | None]:
        bounded = max(1, min(100, int(limit)))
        after_id = parse_cursor(cursor) or 0
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT id, task_id, state FROM run_tasks WHERE run_id = ? AND id > ? "
                "ORDER BY id ASC LIMIT ?",
                (run_id, after_id, bounded + 1),
            ).fetchall()
        finally:
            conn.close()
        has_more = len(rows) > bounded
        page = [
            {"id": int(r["id"]), "task_id": str(r["task_id"]), "state": str(r["state"])}
            for r in rows[:bounded]
        ]
        next_cursor = str(page[-1]["id"]) if (has_more and page) else None
        return page, has_more, next_cursor

    def upsert_sandbox(
        self,
        *,
        run_id: str,
        sandbox_id: str,
        role: str,
        state: str,
        provider: str,
        profile: Mapping[str, Any] | None = None,
        cpu_millis: int = 2000,
        memory_bytes: int = 4 * 1024 * 1024 * 1024,
        created_at: str | None = None,
        ready_at: str | None = None,
        destroyed_at: str | None = None,
        observed_at: str | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> None:
        now = observed_at or utc_now_rfc3339()
        with self._write_tx():
            self._write_conn.execute(
                """
                INSERT INTO run_sandboxes (
                    run_id, sandbox_id, role, state, provider, profile_json,
                    cpu_millis, memory_bytes, created_at, ready_at, destroyed_at,
                    observed_at, usage_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sandbox_id) DO UPDATE SET
                    role = excluded.role,
                    state = excluded.state,
                    ready_at = COALESCE(run_sandboxes.ready_at, excluded.ready_at),
                    destroyed_at = CASE
                        WHEN lower(trim(excluded.state)) IN ('destroyed', 'stopped', 'terminated', 'failed', 'retained')
                        THEN COALESCE(excluded.destroyed_at, run_sandboxes.destroyed_at)
                        ELSE NULL
                    END,
                    observed_at = excluded.observed_at,
                    usage_json = COALESCE(excluded.usage_json, run_sandboxes.usage_json)
                """,
                (
                    run_id,
                    sandbox_id,
                    role,
                    state,
                    provider,
                    dumps_json(dict(profile)) if profile is not None else None,
                    int(cpu_millis),
                    int(memory_bytes),
                    created_at,
                    ready_at,
                    destroyed_at,
                    now,
                    dumps_json(dict(usage)) if usage is not None else None,
                ),
            )

    def list_sandboxes(self, run_id: str) -> list[dict[str, Any]]:
        conn = self._open_read_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM run_sandboxes WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        finally:
            conn.close()
        return [decode_sandbox(r) for r in rows]

    @staticmethod
    def _latest_research_event(conn: sqlite3.Connection, run_id: str) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM run_events WHERE run_id = ? AND kind = ? ORDER BY sequence DESC LIMIT 1",
            (run_id, RESEARCH_EVENT),
        ).fetchone()
        return decode_event(row) if row is not None else None

    def research_revision(self, run_id: str) -> int:
        with closing(self._open_read_connection()) as conn:
            row = self._latest_research_event(conn, run_id)
        revision = (row["payload"] or {}).get("revision") if row is not None else None
        return revision if type(revision) is int else -1

    def get_run_snapshot_data(
        self,
        run_id: str,
        *,
        events_limit: int = 200,
        tasks_limit: int = 100,
        outputs_limit: int = 100,
        messages_limit: int = 100,
    ) -> dict[str, Any] | None:
        """Read a sequence-fenced point-in-time run snapshot inside one SQLite read transaction."""
        bounded_events = max(1, min(200, int(events_limit)))
        bounded_tasks = max(1, min(100, int(tasks_limit)))
        bounded_outputs = max(1, min(100, int(outputs_limit)))
        bounded_messages = max(1, min(100, int(messages_limit)))
        conn = self._open_read_connection()
        try:
            conn.execute("BEGIN DEFERRED")
            run_row = conn.execute(_RUN_WITH_WALL_LIMIT + " WHERE run_id = ?", (run_id,)).fetchone()
            if run_row is None:
                return None
            record = _decode_observed_run(run_row)

            latest_row = conn.execute(
                "SELECT sequence, observed_at FROM run_events "
                "WHERE run_id = ? ORDER BY sequence DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            snapshot_seq = int(latest_row["sequence"]) if latest_row is not None else 0
            last_event_at = str(latest_row["observed_at"]) if latest_row is not None else None

            event_rows_desc = conn.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND sequence <= ? "
                "ORDER BY sequence DESC LIMIT ?",
                (run_id, snapshot_seq, bounded_events + 1),
            ).fetchall()
            event_rows = [decode_event(r) for r in reversed(event_rows_desc[:bounded_events])]
            measurement_rows = [
                decode_event(row)
                for row in reversed(conn.execute(
                    "SELECT * FROM run_events WHERE run_id = ? AND kind = ? AND sequence <= ? "
                    "ORDER BY sequence DESC LIMIT ?",
                    (run_id, OBJECTIVE_MEASURED, snapshot_seq, MAX_OBJECTIVE_MEASUREMENTS),
                ).fetchall())
            ]
            firing_rows = [
                decode_event(row)
                for row in reversed(conn.execute(
                    "SELECT * FROM run_events WHERE run_id = ? AND kind = 'temper_box.fired' AND sequence <= ? "
                    "ORDER BY sequence DESC LIMIT ?",
                    (run_id, snapshot_seq, MAX_TEMPER_FIRING_EVENTS),
                ).fetchall())
            ]

            research = conn.execute(
                "SELECT * FROM run_events WHERE run_id = ? AND kind = ? AND sequence <= ? "
                "ORDER BY sequence DESC LIMIT 1",
                (run_id, RESEARCH_EVENT, snapshot_seq),
            ).fetchone()
            if research is not None:
                record["metadata"] = {**dict(record.get("metadata") or {}), "research": decode_event(research)["payload"]}

            task_rows_raw = conn.execute(
                "SELECT id, task_id, state FROM run_tasks WHERE run_id = ? "
                "ORDER BY id ASC LIMIT ?",
                (run_id, bounded_tasks + 1),
            ).fetchall()
            tasks_has_more = len(task_rows_raw) > bounded_tasks
            task_rows = [
                {"id": int(r["id"]), "task_id": str(r["task_id"]), "state": str(r["state"])}
                for r in task_rows_raw[:bounded_tasks]
            ]

            sandbox_rows = [
                decode_sandbox(r)
                for r in conn.execute(
                    "SELECT * FROM run_sandboxes WHERE run_id = ? ORDER BY id ASC",
                    (run_id,),
                ).fetchall()
            ]

            output_rows_raw = conn.execute(
                "SELECT * FROM run_outputs WHERE run_id = ? ORDER BY id ASC LIMIT ?",
                (run_id, bounded_outputs + 1),
            ).fetchall()
            outputs_has_more = len(output_rows_raw) > bounded_outputs
            output_rows = [decode_output(r) for r in output_rows_raw[:bounded_outputs]]

            rlog_rows_raw = conn.execute(
                "SELECT * FROM run_outputs WHERE run_id = ? "
                "AND filename IN ('RESEARCH_LOG.md', 'research_log.jsonl') ORDER BY id DESC",
                (run_id,),
            ).fetchall()
            rlog_outputs = [decode_output(r) for r in rlog_rows_raw]

            message_rows_raw = conn.execute(
                "SELECT * FROM run_messages WHERE run_id = ? ORDER BY sequence ASC LIMIT ?",
                (run_id, bounded_messages + 1),
            ).fetchall()
            messages_has_more = len(message_rows_raw) > bounded_messages
            message_rows = [decode_message(r) for r in message_rows_raw[:bounded_messages]]
        finally:
            try:
                if conn.in_transaction:
                    conn.rollback()
            finally:
                conn.close()

        return {
            "snapshot_seq": snapshot_seq,
            "last_event_at": last_event_at,
            "run": record,
            "events": event_rows,
            "objective_measurements": measurement_rows,
            "temper_firing_events": firing_rows,
            "events_has_more": False,
            "events_next_cursor": None,
            "events_resume_cursor": str(snapshot_seq) if snapshot_seq > 0 else None,
            "tasks": task_rows,
            "tasks_has_more": tasks_has_more,
            "tasks_next_cursor": str(task_rows[-1]["id"]) if (tasks_has_more and task_rows) else None,
            "sandboxes": sandbox_rows,
            "outputs": output_rows,
            "outputs_has_more": outputs_has_more,
            "outputs_next_cursor": (
                str(output_rows[-1]["id"]) if (outputs_has_more and output_rows) else None
            ),
            "research_log_outputs": rlog_outputs,
            "messages": message_rows,
            "messages_has_more": messages_has_more,
            "messages_next_cursor": (
                str(message_rows[-1]["sequence"])
                if (messages_has_more and message_rows)
                else None
            ),
            "temper_boxes": [],
        }
