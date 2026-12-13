"""Execution ownership, controls, leases, and closeouts in the gateway store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from typing import TYPE_CHECKING, Any

from .closeout import CLOSEOUT_SCHEMA, CloseoutEvidenceError, GatewayCloseout
from .limit_watchdog import LimitStopEvidenceError, LimitStopReceipt, wall_cutoff
from .store_schema import TERMINAL_SANDBOX_STATES, decode_event, decode_run, dumps_json
from .wire import (
    build_control_receipt,
    build_run_limits,
    build_run_snapshot,
    new_wire_id,
    request_body_hash,
    utc_now_ms,
    utc_now_rfc3339,
)

if TYPE_CHECKING:
    from .store import SwarmsStore

__all__ = ["RUN_WITH_WALL_LIMIT_SQL", "ExecutionStoreMixin", "LeaseRecoveryError", "decode_observed_run"]

_TERMINAL_RUN_TO_TASK_STATE: dict[str, str] = {
    "completed": "completed",
    "partial": "completed",
    "cancelled": "cancelled",
    "failed": "failed",
}

RUN_WITH_WALL_LIMIT_SQL = """
SELECT runs.*, CASE WHEN state = 'in_doubt' AND execution_closed = 0 THEN (
    SELECT payload_json FROM run_events
    WHERE run_events.run_id = runs.run_id AND kind = 'run.limit_reached'
    ORDER BY sequence LIMIT 1
) END AS wall_limit_event_json
FROM runs
"""


def decode_observed_run(row: sqlite3.Row) -> dict[str, Any]:
    record = decode_run(row)
    if raw := row["wall_limit_event_json"]:
        try:
            receipt = LimitStopReceipt.from_json(raw)
        except LimitStopEvidenceError:
            # An unverifiable receipt cannot pin elapsed time in the public view.
            return record
        if receipt.reason != "wall_time_seconds_max":
            return record
        # Old journals have the observation time but no cutoff details.
        cutoff = receipt.wall_cutoff
        if cutoff is None:
            cutoff = wall_cutoff(record, receipt.observed_at_ms)
        if cutoff is not None:
            record["wall_cutoff"] = cutoff
    return record


class LeaseRecoveryError(RuntimeError):
    """Lease evidence disagreed with the durable cleanup intent."""


class ExecutionStoreMixin:
    """Run execution records that share the gateway store transaction."""

    def execution_owner(self: SwarmsStore, run_id: str) -> str | None:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT owner_id FROM run_execution_owners WHERE run_id = ?", (run_id,),
            ).fetchone()
        return str(row["owner_id"]) if row is not None else None

    def record_native_daemon(self: SwarmsStore, run_id: str, socket_path: str, pid: int) -> None:
        with self._write_tx():
            self._write_conn.execute(
                "INSERT INTO run_native_daemons (run_id, socket_path, pid) VALUES (?, ?, ?)",
                (run_id, socket_path, pid),
            )

    def native_daemon(self: SwarmsStore, run_id: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT socket_path, pid FROM run_native_daemons WHERE run_id = ?", (run_id,),
            ).fetchone()
            return (str(row["socket_path"]), int(row["pid"])) if row is not None else None

    def adopt_native_execution(
        self: SwarmsStore, run_id: str, owner_id: str, *, previous_pid: int, pid: int,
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

    def adopt_temper_execution(self: SwarmsStore, run_id: str, owner_id: str) -> bool:
        """Claim an interrupted in-process (Temper-path) run for this gateway."""
        with self._write_tx():
            return bool(self._write_conn.execute(
                "UPDATE run_execution_owners SET owner_id = ?, claimed_at = ? "
                "WHERE run_id = ? AND NOT EXISTS (SELECT 1 FROM run_native_daemons WHERE run_id = ?) "
                "AND NOT EXISTS (SELECT 1 FROM run_closeouts WHERE run_closeouts.run_id = run_execution_owners.run_id) "
                "AND EXISTS (SELECT 1 FROM runs WHERE run_id = ? "
                "AND execution_closed = 0 AND state IN ('queued', 'running', 'pausing', 'paused', 'cancelling'))",
                (owner_id, utc_now_rfc3339(), run_id, run_id, run_id),
            ).rowcount)

    def native_daemon_sequence(self: SwarmsStore, run_id: str) -> int:
        with self._lock:
            row = self._write_conn.execute(
                "SELECT max(json_extract(extra_json, '$.native_sequence')) "
                "FROM run_events WHERE run_id = ?", (run_id,),
            ).fetchone()
            return int(row[0] or 0)

    def interrupted_executions(self: SwarmsStore) -> list[str]:
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT run_id FROM runs WHERE execution_closed = 0 "
                "AND state IN ('queued', 'running', 'pausing', 'paused', 'cancelling')"
                " AND NOT EXISTS (SELECT 1 FROM run_closeouts WHERE run_closeouts.run_id = runs.run_id)"
            ).fetchall()
        return [str(row["run_id"]) for row in rows]

    def mark_execution_in_doubt(self: SwarmsStore, run_id: str, detail: str, *, owner_id: str | None = None) -> bool:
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
                "WHERE run_id = ? AND execution_closed = 0 AND state <> 'in_doubt' "
                "AND (? IS NULL OR EXISTS (SELECT 1 FROM run_execution_owners AS owner "
                "WHERE owner.run_id = runs.run_id AND owner.owner_id = ?))",
                (dumps_json(failure), now, run_id, owner_id, owner_id),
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
        self: SwarmsStore, run_id: str, *, only_open: bool = False, **fields: Any,
    ) -> dict[str, Any] | None:
        with self._write_tx():
            if not self._update_run_locked(run_id, only_open=only_open, fields=fields):
                return None
        return self.get_run(run_id)

    def commit_dispatch_control(
        self: SwarmsStore, run_id: str, *, operation_id: str, paused: bool, pause: Mapping[str, Any] | None,
        observed_at_ms: int, idempotency_key: str | None,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Commit a dispatch change with its event and replayable HTTP receipt."""
        command = "pause" if paused else "resume"
        kind = "paused" if paused else "resumed"
        with self._write_tx():
            if not self._update_run_locked(run_id, only_open=True, fields={
                "state": "paused" if paused else "running", "pause": pause,
                "control": {"operation_id": operation_id, "command": command, "state": "accepted"},
            }):
                return None
            row = self._write_conn.execute(RUN_WITH_WALL_LIMIT_SQL + " WHERE run_id = ?", (run_id,)).fetchone()
            assert row is not None
            record = decode_observed_run(row)
            event = self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind=f"run.{kind}",
                original_kind=kind, observed_at=utc_now_rfc3339(),
                payload={"revision": record["limits_revision"], "at_ms": observed_at_ms, "pause": pause},
            )
            receipt = build_control_receipt(
                operation_id, record, command=command, state="accepted", reason=f"{command} requested",
            )
            self._retain_control_replay_locked(run_id, command, idempotency_key, 200, receipt)
            return receipt, event

    def _retain_control_replay_locked(
        self: SwarmsStore, run_id: str, command: str, key: str | None, status: int, receipt: Mapping[str, Any],
        *, request_hash: str | None = None,
    ) -> None:
        if key:
            self._write_conn.execute(
                "INSERT INTO idempotency_keys "
                "(scope, idem_key, request_hash, status_code, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (f"POST:/v1/runs/{run_id}/{command}", key,
                 request_hash if request_hash is not None else request_body_hash({}), status,
                 dumps_json(receipt), utc_now_rfc3339()),
            )

    def commit_limits_revision(
        self: SwarmsStore, run_id: str, *, expected_revision: int, updates: Mapping[str, Any],
        requested_changes: Mapping[str, Any], reason: Any, resume: bool,
        idempotency_key: str | None, request_hash: str,
    ) -> tuple[tuple[dict[str, Any], dict[str, Any], bool] | None, int]:
        """Revise limits, journal the change, and retain its HTTP receipt in one transaction."""
        with self._write_tx():
            row = self._write_conn.execute(RUN_WITH_WALL_LIMIT_SQL + " WHERE run_id = ?", (run_id,)).fetchone()
            assert row is not None
            record = decode_observed_run(row)
            current_revision = record["limits_revision"]
            if current_revision != expected_revision:
                return None, current_revision
            revision = current_revision + 1
            at_ms = utc_now_ms()
            entry = {"revision": revision, "at_ms": at_ms, "reason": reason, "changes": dict(requested_changes)}
            fields = {**updates, "limits_revision": revision, "limits_history": [*record["limits_history"], entry]}
            resumed = resume and record["state"] == "paused" and not record["execution_closed"]
            if resumed:
                fields.update(state="running", pause=None)
            changed = self._update_run_locked(run_id, only_open=False, fields=fields)
            assert changed
            row = self._write_conn.execute(RUN_WITH_WALL_LIMIT_SQL + " WHERE run_id = ?", (run_id,)).fetchone()
            assert row is not None
            updated = decode_observed_run(row)
            operation_id = new_wire_id("ctl")
            event = self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="limits.revised",
                original_kind="limits.revised", observed_at=utc_now_rfc3339(),
                payload={"revision": revision, "at_ms": at_ms, "pause": updated["pause"],
                         "operation_id": operation_id},
            )
            receipt = build_run_limits(updated, operation_id=operation_id)
            self._retain_control_replay_locked(
                run_id, "limits", idempotency_key, 200, receipt, request_hash=request_hash,
            )
            return (receipt, event, resumed), revision

    def commit_limit_stop(self: SwarmsStore, run_id: str, payload: Mapping[str, Any]) -> dict[str, Any] | None:
        """Commit the stop cause and any removal of the prior pause together."""
        LimitStopReceipt.from_payload(payload)
        with self._write_tx():
            record = self._write_conn.execute(
                "SELECT state FROM runs WHERE run_id = ? AND execution_closed = 0", (run_id,),
            ).fetchone()
            if record is None:
                return None
            existing = self._first_limit_stop(self._write_conn, run_id)
            if existing is not None:
                LimitStopReceipt.from_json(existing["payload_json"])
                return decode_event(existing)
            if record["state"] == "paused":
                self._update_run_locked(run_id, only_open=True, fields={"state": "running", "pause": None})
            return self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.limit_reached",
                original_kind="limit_reached", observed_at=utc_now_rfc3339(), payload=payload,
            )

    @staticmethod
    def _first_limit_stop(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM run_events WHERE run_id = ? AND kind = 'run.limit_reached' ORDER BY sequence LIMIT 1",
            (run_id,),
        ).fetchone()

    def retained_limit_stop(self: SwarmsStore, run_id: str) -> str | None:
        with closing(self._open_read_connection()) as conn:
            row = self._first_limit_stop(conn, run_id)
        if row is None:
            return None
        return LimitStopReceipt.from_json(row["payload_json"]).reason

    def commit_pause_drain(self: SwarmsStore, run_id: str, *, drained_at_ms: int) -> dict[str, Any] | None:
        """Publish an observed idle pause with its journal receipt in the same transaction."""
        with self._write_tx():
            row = self._write_conn.execute(
                "SELECT pause_json FROM runs WHERE run_id = ? AND state = 'paused' AND execution_closed = 0",
                (run_id,),
            ).fetchone()
            if row is None or row["pause_json"] is None:
                return None
            pause = json.loads(row["pause_json"])
            if pause.get("drained_at_ms") is None:
                pause["drained_at_ms"] = drained_at_ms
                self._update_run_locked(run_id, only_open=True, fields={"pause": pause})
            else:
                # Older gateways could retain this timestamp before committing its event.
                existing = self._write_conn.execute(
                    "SELECT 1 FROM run_events WHERE run_id = ? AND kind = 'run.pause_drained' "
                    "AND json_extract(payload_json, '$.pause.operation_id') IS ? "
                    "AND json_extract(payload_json, '$.pause.requested_at_ms') IS ? LIMIT 1",
                    (run_id, pause.get("operation_id"), pause.get("requested_at_ms")),
                ).fetchone()
                if existing is not None:
                    return None
            return self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.pause_drained",
                original_kind="run.pause_drained", observed_at=utc_now_rfc3339(), payload={"pause": pause},
            )

    def accept_cancel(
        self: SwarmsStore, run_id: str, *, reason: str | None = None, idempotency_key: str | None = None,
        before_dispatch: bool = False,
    ) -> dict[str, Any] | None:
        """Commit the cancellation control and its observer receipt together."""
        with self._write_tx():
            record = self._write_conn.execute(
                "SELECT execution_closed, control_json, state, started_at FROM runs WHERE run_id = ?", (run_id,),
            ).fetchone()
            if record is None or record["execution_closed"]:
                return None
            existing = json.loads(record["control_json"]) if record["control_json"] is not None else None
            if existing is not None and existing["command"] == "cancel":
                return None
            operation_id = new_wire_id("ctl")
            now = utc_now_rfc3339()
            self._update_run_locked(run_id, only_open=True, fields={
                "control": {"operation_id": operation_id, "command": "cancel", "state": "accepted"},
            })
            payload = {"operation_id": operation_id}
            if reason is not None:
                payload["reason"] = reason
            event = self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.cancel_requested",
                original_kind="cancel_requested", observed_at=now, payload=payload,
            )
            if before_dispatch:
                assert record["state"] == "queued" and record["started_at"] is None
                self._update_run_locked(run_id, only_open=True, fields={
                    "state": "cancelled", "closed_at": now, "spent_usd": 0.0,
                    "execution_closed": True, "accounting_final": True, "cleanup_complete": True,
                    "control": {"operation_id": operation_id, "command": "cancel", "state": "completed"},
                })
                self._write_conn.execute(
                    "UPDATE run_sandboxes SET state = 'destroyed', destroyed_at = ?, observed_at = ? WHERE run_id = ?",
                    (now, now, run_id),
                )
                event = self._insert_event_locked(
                    run_id=run_id, event_id=new_wire_id("evt"), kind="run.cancelled",
                    original_kind="cancelled", observed_at=now, payload={"operation_id": operation_id},
                )
            if idempotency_key:
                row = self._write_conn.execute(RUN_WITH_WALL_LIMIT_SQL + " WHERE run_id = ?", (run_id,)).fetchone()
                assert row is not None
                self._retain_control_replay_locked(
                    run_id, "cancel", idempotency_key, 200 if before_dispatch else 202,
                    build_run_snapshot(decode_observed_run(row)),
                )
            return event

    def _update_run_locked(self: SwarmsStore, run_id: str, *, only_open: bool, fields: Mapping[str, Any]) -> bool:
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
        self: SwarmsStore, run_id: str, name: str, daemon_id: str, container_id: str | None,
        *, owner_id: str | None = None,
    ) -> None:
        """Record a creation intent, then attach the immutable Docker ID before start."""
        with self._write_tx():
            if owner_id is not None:
                owner = self._write_conn.execute(
                    "SELECT owner_id FROM run_execution_owners WHERE run_id = ?", (run_id,)
                ).fetchone()
                if owner is None or owner["owner_id"] != owner_id:
                    raise RuntimeError(f"Stale Docker lease owner for {run_id}")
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

    def interrupted_docker_leases(self: SwarmsStore, run_id: str | None = None) -> dict[str, list[tuple[str, str | None]]]:
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT leases.run_id, leases.daemon_id, leases.container_id "
                "FROM run_docker_leases AS leases JOIN runs USING (run_id) "
                "JOIN run_docker_lease_scopes USING (run_id) "
                "WHERE (runs.execution_closed = 0 OR runs.cleanup_complete = 0) "
                "AND (? IS NULL OR leases.run_id = ?) "
                "AND directory_identity = ? AND NOT EXISTS "
                "(SELECT 1 FROM run_closeouts WHERE run_id = leases.run_id)",
                (run_id, run_id, self._directory_identity),
            ).fetchall()
        leases: dict[str, list[tuple[str, str | None]]] = {}
        for row in rows:
            leases.setdefault(row["run_id"], []).append((row["daemon_id"], row["container_id"]))
        return leases

    def unbound_docker_leases(self: SwarmsStore, run_id: str) -> list[tuple[str, str]]:
        """Return exact creation names and daemons for this owned state directory."""
        with self._lock:
            rows = self._write_conn.execute(
                "SELECT lease.lease_name, lease.daemon_id FROM run_docker_leases AS lease "
                "JOIN run_docker_lease_scopes USING (run_id) "
                "WHERE lease.run_id = ? AND container_id IS NULL AND directory_identity = ?",
                (run_id, self._directory_identity),
            ).fetchall()
        return [(row["lease_name"], row["daemon_id"]) for row in rows]

    def bind_recovered_docker_lease(self: SwarmsStore, run_id: str, *, name: str, daemon_id: str, container_id: str) -> None:
        """Bind the immutable ID before authorizing removal of an interrupted creation."""
        with self._write_tx():
            changed = self._write_conn.execute(
                "UPDATE run_docker_leases SET container_id = ? "
                "WHERE run_id = ? AND lease_name = ? AND daemon_id = ? AND container_id IS NULL "
                "AND EXISTS (SELECT 1 FROM runs JOIN run_docker_lease_scopes USING (run_id) "
                "WHERE runs.run_id = ? AND directory_identity = ? "
                "AND (runs.execution_closed = 0 OR runs.cleanup_complete = 0)) "
                "AND NOT EXISTS (SELECT 1 FROM run_closeouts WHERE run_closeouts.run_id = run_docker_leases.run_id)",
                (container_id, run_id, name, daemon_id, run_id, self._directory_identity),
            ).rowcount
            if changed != 1:
                raise LeaseRecoveryError(f"Docker creation intent {name} changed while recovering {run_id}")
            self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.docker_lease_recovered",
                original_kind="docker_lease_recovered", observed_at=utc_now_rfc3339(),
                payload={"lease_name": name, "daemon_id": daemon_id, "container_id": container_id},
            )

    def prepare_docker_recovery(self: SwarmsStore, run_id: str, leases: list[tuple[str, str | None]]) -> str:
        """Retain the exact termination scope before touching Docker."""
        payload = self._docker_lease_payload(leases)
        with self._write_tx():
            self._check_docker_recovery_leases(run_id, payload)
            intent = self._write_conn.execute(
                "SELECT event_id, payload_json FROM run_events WHERE run_id = ? "
                "AND kind = 'run.docker_cleanup_requested' ORDER BY sequence DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if intent is not None and json.loads(intent["payload_json"]) == payload:
                return str(intent["event_id"])
            intent_id = new_wire_id("evt")
            self._insert_event_locked(
                run_id=run_id, event_id=intent_id, kind="run.docker_cleanup_requested",
                original_kind="docker_cleanup_requested", observed_at=utc_now_rfc3339(), payload=payload,
            )
            return intent_id

    @staticmethod
    def _docker_lease_payload(leases: list[tuple[str, str | None]]) -> dict[str, object]:
        return {"leases": [
            {"daemon_id": daemon, "container_id": container}
            for daemon, container in sorted(leases, key=lambda lease: (lease[0], lease[1] or ""))
        ]}

    def _check_docker_recovery_leases(self: SwarmsStore, run_id: str, payload: dict[str, object]) -> None:
        rows = self._write_conn.execute(
            "SELECT lease.daemon_id, lease.container_id FROM run_docker_leases AS lease "
            "JOIN run_docker_lease_scopes USING (run_id) JOIN runs USING (run_id) "
            "WHERE lease.run_id = ? AND directory_identity = ? "
            "AND (runs.execution_closed = 0 OR runs.cleanup_complete = 0)",
            (run_id, self._directory_identity),
        ).fetchall()
        retained = self._docker_lease_payload([(row["daemon_id"], row["container_id"]) for row in rows])
        if not rows or retained != payload:
            raise LeaseRecoveryError(f"Docker leases changed while recovering {run_id}")

    def _verify_docker_recovery(self: SwarmsStore, run_id: str, intent_id: str) -> dict[str, object]:
        row = self._write_conn.execute(
            "SELECT payload_json FROM run_events WHERE run_id = ? AND event_id = ? "
            "AND kind = 'run.docker_cleanup_requested'",
            (run_id, intent_id),
        ).fetchone()
        if row is None:
            raise LeaseRecoveryError(f"Docker cleanup intent is absent for {run_id}")
        payload = json.loads(row["payload_json"])
        self._check_docker_recovery_leases(run_id, payload)
        return payload

    def settle_recovered_docker_run(self: SwarmsStore, run_id: str, *, intent_id: str) -> dict[str, Any] | None:
        """Close interrupted execution after all of its Docker leases are gone."""
        now = utc_now_rfc3339()
        detail = "Gateway restarted during execution and removed the recorded Docker workers"
        with self._write_tx():
            self._verify_docker_recovery(run_id, intent_id)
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
                payload={"detail": detail, "execution_closed": True, "cleanup_complete": True,
                         "accounting_final": False, "cleanup_intent_id": intent_id},
            )

    def confirm_interrupted_docker_cleanup(self: SwarmsStore, run_id: str, *, intent_id: str) -> None:
        """Retire verified leases and complete cleanup for an already closed execution."""
        with self._write_tx():
            payload = self._verify_docker_recovery(run_id, intent_id)
            now = utc_now_rfc3339()
            completed = self._write_conn.execute(
                "UPDATE runs SET cleanup_complete = 1, updated_at = ? "
                "WHERE run_id = ? AND execution_closed = 1 AND cleanup_complete = 0",
                (now, run_id),
            ).rowcount == 1
            if completed:
                self._write_conn.execute(
                    "UPDATE run_sandboxes SET state = 'destroyed', destroyed_at = ?, observed_at = ? "
                    "WHERE run_id = ? AND state <> 'destroyed'",
                    (now, now, run_id),
                )
            self._write_conn.execute("DELETE FROM run_docker_leases WHERE run_id = ?", (run_id,))
            self._insert_event_locked(
                run_id=run_id, event_id=new_wire_id("evt"), kind="run.docker_leases_reconciled",
                original_kind="docker_leases_reconciled", observed_at=now,
                payload={**payload, "cleanup_intent_id": intent_id, "cleanup_complete": completed},
            )

    def stage_closeout(
        self: SwarmsStore, run_id: str, *, owner_id: str, fields: Mapping[str, Any], sandbox_id: str,
        outputs: list[tuple[str, bytes, str]], event_extra: Mapping[str, Any],
    ) -> bool:
        """Retain an owner's finished result before exposing it to clients."""
        if self.execution_owner(run_id) != owner_id:
            return False
        references = []
        for filename, content, media_type in outputs:
            digest, size = self.put_cas_bytes(content)
            references.append((new_wire_id("out"), filename, digest, size, media_type))
        document = {
            "schema_version": CLOSEOUT_SCHEMA,
            "fields": dict(fields), "sandbox_id": sandbox_id, "outputs": references,
            "event_id": new_wire_id("evt"), "event_extra": dict(event_extra),
        }
        with self._write_tx():
            return bool(self._write_conn.execute(
                "INSERT INTO run_closeouts (run_id, owner_id, document_json) "
                "SELECT runs.run_id, owners.owner_id, ? FROM runs "
                "JOIN run_execution_owners AS owners ON owners.run_id = runs.run_id "
                "WHERE runs.run_id = ? AND execution_closed = 0 AND owners.owner_id = ? "
                "ON CONFLICT(run_id) DO NOTHING",
                (dumps_json(document), run_id, owner_id),
            ).rowcount)

    def pending_closeouts(self: SwarmsStore) -> list[str]:
        with self._lock:
            return [str(row[0]) for row in self._write_conn.execute("SELECT run_id FROM run_closeouts")]

    @staticmethod
    def _owned_closeout(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT pending.owner_id, pending.document_json FROM run_closeouts AS pending "
            "JOIN run_execution_owners AS owners USING (run_id) "
            "WHERE pending.run_id = ? AND pending.owner_id = owners.owner_id",
            (run_id,),
        ).fetchone()

    def publish_closeout(
        self: SwarmsStore, run_id: str, *, owner_id: str | None = None, recovering: bool = False,
    ) -> dict[str, Any] | None:
        """Verify the retained result, then atomically publish its outputs and terminal event."""
        with closing(self._open_read_connection()) as conn:
            retained = self._owned_closeout(conn, run_id)
        if retained is None or (owner_id is not None and retained["owner_id"] != owner_id):
            return None
        closeout = GatewayCloseout.from_json(retained["document_json"])
        if recovering:
            for output in closeout.outputs:
                content = self.get_cas_bytes(output.digest)
                if content is None or len(content) != output.size_bytes or hashlib.sha256(content).hexdigest() != output.digest:
                    raise CloseoutEvidenceError(f"Missing or corrupt closeout artifact {output.filename} for {run_id}")
        try:
            with self._write_tx():
                current = self._owned_closeout(self._write_conn, run_id)
                if current is None:
                    return None
                if current != retained:
                    raise CloseoutEvidenceError(f"Staged closeout changed before publication for {run_id}")
                return self._publish_closeout_locked(run_id, closeout)
        except sqlite3.IntegrityError as error:
            raise CloseoutEvidenceError(f"Conflicting staged closeout references for {run_id}") from error

    def _publish_closeout_locked(self: SwarmsStore, run_id: str, closeout: GatewayCloseout) -> dict[str, Any] | None:
        sandbox = self._write_conn.execute(
            "SELECT 1 FROM run_sandboxes WHERE run_id = ? AND sandbox_id = ?", (run_id, closeout.sandbox_id),
        ).fetchone()
        if sandbox is None:
            raise CloseoutEvidenceError(f"Staged closeout sandbox is not recorded for {run_id}")
        fields = closeout.fields
        if not self._update_run_locked(run_id, only_open=True, fields=fields):
            return None
        closed_at = fields["closed_at"]
        self._write_conn.executemany(
            "INSERT INTO run_outputs (run_id, output_id, filename, state, revision_id, "
            "digest_sha256, byte_size, media_type, created_at) "
            "VALUES (?, ?, ?, 'available', 'rev_1', ?, ?, ?, ?)",
            ((run_id, out.output_id, out.filename, out.digest, out.size_bytes, out.media_type, closed_at)
             for out in closeout.outputs),
        )
        if fields["cleanup_complete"]:
            placeholders = ", ".join("?" for _ in TERMINAL_SANDBOX_STATES)
            self._write_conn.execute(
                "UPDATE run_sandboxes SET state = 'destroyed', destroyed_at = ?, observed_at = ? "
                f"WHERE run_id = ? AND (sandbox_id = ? OR lower(trim(state)) NOT IN ({placeholders}))",
                (closed_at, closed_at, run_id, closeout.sandbox_id, *TERMINAL_SANDBOX_STATES),
            )
        event = self._insert_event_locked(
            run_id=run_id, event_id=closeout.event_id, kind=f"run.{fields['state']}",
            original_kind=fields["state"], observed_at=closed_at, extra=closeout.event_extra,
        )
        self._write_conn.execute("DELETE FROM run_closeouts WHERE run_id = ?", (run_id,))
        return event
