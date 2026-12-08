"""Injected operator store for zero-spend simulation.

A SQLite file with the Rust operator journal's `glyph_events` table and payload envelope
(`{"run_id", "kind", "body"}`), so `OperatorSpendLedger` reads it with its production SQL.
Writes apply the journal's rules: `hillclimb:` kind prefix, `schema_version` 1, project
membership for run records, stable record keys (a byte-identical retry is a no-op, a
different payload is `glyph_replay_conflict`). `fold()` returns the
`synth.glyph.fold.v1` shape the dashboard and report feed read. This stands in for
`hillclimb-daemon operator-glyph append|replay` plus `glyph replay`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from ..autoresearch.temper_sinks import declared_id
from ..operator_glyph import OperatorError
from ..operator_spend import OperatorSpendLedger, SpendObservation

__all__ = ["SimOperatorStore", "SimSpendLedger"]

_OPERATOR_PRODUCER = "operator"
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS glyph_events (producer TEXT NOT NULL, record_key TEXT NOT NULL,"
    " seq INTEGER NOT NULL, payload BLOB NOT NULL, PRIMARY KEY (producer, record_key),"
    " UNIQUE (producer, seq)) WITHOUT ROWID"
)


class SimOperatorStore:
    def __init__(self, database: Path) -> None:
        self.database = database
        self._lock = threading.Lock()
        self._members: dict[UUID, UUID] = {}
        with closing(sqlite3.connect(database)) as conn:
            conn.execute(_SCHEMA)
            # Simulation-only: global commit order, so the verifier can order runs' writes.
            conn.execute("CREATE TABLE IF NOT EXISTS sim_commit_order (n INTEGER PRIMARY KEY,"
                         " producer TEXT NOT NULL, record_key TEXT NOT NULL)")
            conn.commit()

    # --- writes -------------------------------------------------------------------------

    def append_record(
        self, record: Mapping[str, Any], *, operation_id: UUID, run_id: UUID | None = None,
    ) -> UUID:
        """`operator_glyph.append_record`'s contract over the local table."""
        kind = str(record["kind"])
        body = {key: value for key, value in record.items() if key != "kind"}
        body["schema_version"] = 1
        project = body.get("project_id")
        if run_id is not None and kind != "project_run":
            if project is None or self._members.get(run_id) != UUID(str(project)):
                raise OperatorError("project_membership_mismatch", f"{run_id} not in {project}")
        if kind == "project_run" and run_id is not None:
            self._members[run_id] = UUID(str(project))
        producer = str(declared_id("hillclimb-producer", [str(run_id or _OPERATOR_PRODUCER), "hillclimb-operator"]))
        key = f"hillclimb:{kind}:{operation_id}"
        payload = json.dumps(
            {"run_id": str(run_id) if run_id else None, "kind": f"hillclimb:{kind}", "body": body},
            sort_keys=True, allow_nan=False,
        ).encode()
        with self._lock, closing(sqlite3.connect(self.database, timeout=5.0)) as conn:
            stored = conn.execute(
                "SELECT payload FROM glyph_events WHERE producer = ? AND record_key = ?", (producer, key)
            ).fetchone()
            if stored is not None:
                if bytes(stored[0]) != payload:
                    raise OperatorError("glyph_replay_conflict", key)
                return uuid5(operation_id, "event")
            seq = conn.execute(
                "SELECT COALESCE(MAX(seq) + 1, 0) FROM glyph_events WHERE producer = ?", (producer,)
            ).fetchone()[0]
            conn.execute("INSERT INTO glyph_events VALUES (?, ?, ?, ?)", (producer, key, seq, payload))
            conn.execute("INSERT INTO sim_commit_order (producer, record_key) VALUES (?, ?)", (producer, key))
            conn.commit()
        return uuid5(operation_id, "event")

    def create_project(self, project_id: UUID, name: str) -> None:
        self.append_record(
            {"kind": "project", "project_id": str(project_id), "name": name, "status": "active"},
            operation_id=project_id,
        )

    def bind_run(self, project_id: UUID, *, run_id: UUID, algorithm: str, directory: Path | None) -> None:
        """`operator_projects.bind_run`'s signature: one `project_run` record per run."""
        self.append_record(
            {"kind": "project_run", "project_id": str(project_id), "algorithm": algorithm,
             "run_directory": str(directory) if directory is not None else None},
            operation_id=run_id, run_id=run_id,
        )

    def record_breach(self, record: Mapping[str, object], run_id: UUID) -> None:
        operation = declared_id("hillclimb-temper-breach", [str(run_id), str(record["meter"]), str(record["unit"])])
        self.append_record(record, operation_id=operation, run_id=run_id)

    # --- reads --------------------------------------------------------------------------

    def rows(self) -> list[dict[str, Any]]:
        """Every record in global insertion order: producer, key, per-producer seq, payload."""
        with closing(sqlite3.connect(self.database, timeout=5.0)) as conn:
            raw = conn.execute(
                "SELECT g.producer, g.record_key, g.seq, g.payload, o.n FROM glyph_events g"
                " JOIN sim_commit_order o USING (producer, record_key) ORDER BY o.n"
            ).fetchall()
        return [
            {"producer": p, "record_key": k, "seq": s, "commit": n, **json.loads(bytes(body))}
            for p, k, s, body, n in raw
        ]

    def fold(self) -> dict[str, Any]:
        """The `synth.glyph.fold.v1` operator fold in commit order."""
        extensions = []
        for index, row in enumerate(self.rows()):
            operation = row["record_key"].rsplit(":", 1)[-1]
            extensions.append({
                "kind": row["kind"], "event_id": str(uuid5(UUID(operation), "event")),
                "producer_id": row["producer"], "seq": index, "run_id": row["run_id"],
                "body": row["body"],
            })
        return {"schema": "synth.glyph.fold.v1", "run_id": None, "watermark": len(extensions),
                "extensions": extensions, "records": {}}

    def ledger(self, _database: Path | None = None) -> SimSpendLedger:
        return SimSpendLedger(self)


class SimSpendLedger(OperatorSpendLedger):
    """The production ledger reader; writes go to `SimOperatorStore.append_record`."""

    def __init__(self, store: SimOperatorStore) -> None:
        super().__init__(store.database)
        self._store = store

    def record(self, observation: SpendObservation) -> None:
        self._store.append_record(
            {"kind": "meter", "project_id": str(observation.project_id),
             "measurement_id": str(observation.measurement_id), "meter": observation.meter,
             "unit": observation.unit, "value": observation.value, "source": observation.source,
             "period": observation.period, "reset_at": None},
            operation_id=observation.measurement_id, run_id=observation.run_id,
        )
