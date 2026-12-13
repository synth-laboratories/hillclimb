"""SQLite schema DDL and row decoders for `SwarmsStore`."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

__all__ = [
    "SCHEMA_SQL",
    "TERMINAL_SANDBOX_STATES",
    "decode_event",
    "decode_experiment",
    "decode_message",
    "decode_output",
    "decode_run",
    "decode_sandbox",
    "dumps_json",
    "parse_cursor",
]

TERMINAL_SANDBOX_STATES = ("destroyed", "retained", "stopped", "terminated", "failed")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    hillclimb_run_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    state TEXT NOT NULL,
    profile TEXT NOT NULL,
    topology TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    goal_message TEXT NOT NULL,
    budget_usd REAL NOT NULL,
    wall_time_seconds INTEGER,
    maximum_tokens INTEGER,
    pause_retention_seconds INTEGER,
    parallel_workers INTEGER NOT NULL DEFAULT 1,
    labels_json TEXT NOT NULL,
    labels_revision INTEGER NOT NULL DEFAULT 1,
    limits_revision INTEGER NOT NULL DEFAULT 0,
    limits_history_json TEXT NOT NULL DEFAULT '[]',
    guidance_json TEXT NOT NULL DEFAULT '[]',
    inputs_json TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    control_json TEXT,
    pause_json TEXT,
    failure_json TEXT,
    result_summary_json TEXT,
    spent_usd REAL,
    total_tokens INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cached_tokens INTEGER,
    metric_calls INTEGER NOT NULL DEFAULT 0,
    best_score REAL,
    seed_score REAL,
    answer_text TEXT,
    menu_revision TEXT,
    execution_closed INTEGER NOT NULL DEFAULT 0,
    accounting_final INTEGER NOT NULL DEFAULT 0,
    cleanup_complete INTEGER NOT NULL DEFAULT 0,
    result_available INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    closed_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_execution_owners (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL,
    claimed_at TEXT NOT NULL
);

CREATE VIEW IF NOT EXISTS native_gateway_wall_deadlines AS
SELECT run_id AS run_key, hillclimb_run_id AS native_run_id,
       CAST(ROUND((julianday(started_at) - 2440587.5) * 86400000) AS INTEGER)
           + wall_time_seconds * 1000 AS deadline_ms
FROM runs
WHERE started_at IS NOT NULL AND wall_time_seconds > 0;

CREATE TABLE IF NOT EXISTS run_native_daemons (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    socket_path TEXT NOT NULL,
    pid INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS run_docker_lease_scopes (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    directory_identity TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_docker_leases (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    lease_name TEXT NOT NULL,
    daemon_id TEXT NOT NULL,
    container_id TEXT,
    PRIMARY KEY (run_id, lease_name)
);

CREATE TABLE IF NOT EXISTS run_closeouts (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL,
    document_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    event_id TEXT NOT NULL UNIQUE,
    sequence INTEGER NOT NULL,
    kind TEXT NOT NULL,
    original_kind TEXT NOT NULL,
    usage_json TEXT,
    observed_at TEXT NOT NULL,
    approval_id TEXT,
    payload_json TEXT,
    extra_json TEXT,
    UNIQUE(run_id, sequence)
);
CREATE INDEX IF NOT EXISTS idx_run_events_run_seq ON run_events(run_id, sequence);
CREATE INDEX IF NOT EXISTS idx_run_events_objective_measured
ON run_events(run_id, sequence) WHERE kind = 'run.objective_measured';
CREATE INDEX IF NOT EXISTS idx_run_events_temper_firing
ON run_events(run_id, sequence) WHERE kind = 'temper_box.fired';

CREATE TABLE IF NOT EXISTS run_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    message_id TEXT NOT NULL UNIQUE,
    thread_id TEXT NOT NULL,
    author TEXT NOT NULL,
    kind TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    body_json TEXT NOT NULL,
    state_json TEXT NOT NULL,
    reply_to_message_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, sequence)
);
CREATE INDEX IF NOT EXISTS idx_run_messages_run_seq ON run_messages(run_id, sequence);

-- MigrationClass: Expand
CREATE TABLE IF NOT EXISTS run_research_message_outbox (
    message_id TEXT PRIMARY KEY REFERENCES run_messages(message_id) ON DELETE CASCADE
);

-- MigrationClass: Expand
CREATE TABLE IF NOT EXISTS run_temper_firing_projections (
    firing_id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    output_id TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    state TEXT NOT NULL,
    revision_id TEXT NOT NULL,
    digest_sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    media_type TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_run_outputs_run_id ON run_outputs(run_id, id);

CREATE TABLE IF NOT EXISTS run_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    state TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, task_id)
);
CREATE INDEX IF NOT EXISTS idx_run_tasks_run_id ON run_tasks(run_id, id);

CREATE TABLE IF NOT EXISTS run_sandboxes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    sandbox_id TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    state TEXT NOT NULL,
    provider TEXT NOT NULL,
    profile_json TEXT,
    cpu_millis INTEGER NOT NULL,
    memory_bytes INTEGER NOT NULL,
    created_at TEXT,
    ready_at TEXT,
    destroyed_at TEXT,
    observed_at TEXT,
    usage_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_run_sandboxes_run_id ON run_sandboxes(run_id, id);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    scope TEXT NOT NULL,
    idem_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(scope, idem_key)
);

CREATE TABLE IF NOT EXISTS experiments (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL UNIQUE,
    notebook_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1,
    title TEXT NOT NULL,
    specification TEXT NOT NULL,
    hypothesis TEXT,
    arms_json TEXT NOT NULL,
    pinned_inputs_json TEXT NOT NULL DEFAULT '[]',
    stopping_criteria TEXT,
    provenance_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiments_notebook_run ON experiments(notebook_id, run_id, seq_id);
"""


def _loads_opt(raw: str | None) -> Any:
    return json.loads(raw) if raw is not None else None


def dumps_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_cursor(cursor: str | None) -> int | None:
    if cursor is None or not cursor.strip():
        return None
    raw = cursor.strip()
    if not raw.isdigit():
        raise ValueError(f"Invalid pagination cursor: {cursor!r}")
    return int(raw)


def decode_run(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "seq_id": int(row["seq_id"]),
        "run_id": str(row["run_id"]),
        "hillclimb_run_id": str(row["hillclimb_run_id"]),
        "thread_id": str(row["thread_id"]),
        "state": str(row["state"]),
        "profile": str(row["profile"]),
        "topology": str(row["topology"]),
        "algorithm": str(row["algorithm"]),
        "model": str(row["model"]),
        "provider": str(row["provider"]),
        "goal_message": str(row["goal_message"]),
        "budget_usd": float(row["budget_usd"]),
        "wall_time_seconds": row["wall_time_seconds"],
        "maximum_tokens": row["maximum_tokens"],
        "pause_retention_seconds": row["pause_retention_seconds"],
        "parallel_workers": int(row["parallel_workers"]),
        "labels": json.loads(str(row["labels_json"])),
        "labels_revision": int(row["labels_revision"]),
        "limits_revision": int(row["limits_revision"]),
        "limits_history": json.loads(str(row["limits_history_json"])),
        "guidance": json.loads(str(row["guidance_json"])),
        "inputs": _loads_opt(row["inputs_json"]),
        "config": json.loads(str(row["config_json"])),
        "metadata": json.loads(str(row["metadata_json"])),
        "control": _loads_opt(row["control_json"]),
        "pause": _loads_opt(row["pause_json"]),
        "failure": _loads_opt(row["failure_json"]),
        "result_summary": _loads_opt(row["result_summary_json"]),
        "spent_usd": row["spent_usd"],
        "total_tokens": int(row["total_tokens"]) if row["total_tokens"] is not None else None,
        "input_tokens": int(row["input_tokens"]) if row["input_tokens"] is not None else None,
        "output_tokens": int(row["output_tokens"]) if row["output_tokens"] is not None else None,
        "cached_tokens": int(row["cached_tokens"]) if row["cached_tokens"] is not None else None,
        "metric_calls": int(row["metric_calls"]),
        "best_score": row["best_score"],
        "seed_score": row["seed_score"],
        "answer_text": row["answer_text"],
        "menu_revision": row["menu_revision"],
        "execution_closed": bool(row["execution_closed"]),
        "accounting_final": bool(row["accounting_final"]),
        "cleanup_complete": bool(row["cleanup_complete"]),
        "result_available": bool(row["result_available"]),
        "created_at": str(row["created_at"]),
        "started_at": row["started_at"],
        "closed_at": row["closed_at"],
        "updated_at": str(row["updated_at"]),
    }


def decode_event(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "run_id": str(row["run_id"]),
        "event_id": str(row["event_id"]),
        "sequence": int(row["sequence"]),
        "kind": str(row["kind"]),
        "original_kind": str(row["original_kind"]),
        "usage": _loads_opt(row["usage_json"]),
        "observed_at": str(row["observed_at"]),
        "approval_id": row["approval_id"],
        "payload": _loads_opt(row["payload_json"]),
        "extra": _loads_opt(row["extra_json"]),
    }


def decode_message(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "run_id": str(row["run_id"]),
        "message_id": str(row["message_id"]),
        "thread_id": str(row["thread_id"]),
        "author": str(row["author"]),
        "kind": str(row["kind"]),
        "sequence": int(row["sequence"]),
        "body": json.loads(str(row["body_json"])),
        "state": json.loads(str(row["state_json"])),
        "reply_to_message_id": row["reply_to_message_id"],
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def decode_output(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "run_id": str(row["run_id"]),
        "output_id": str(row["output_id"]),
        "filename": str(row["filename"]),
        "state": str(row["state"]),
        "revision_id": str(row["revision_id"]),
        "digest_sha256": str(row["digest_sha256"]),
        "byte_size": int(row["byte_size"]),
        "media_type": str(row["media_type"]),
        "created_at": str(row["created_at"]),
    }


def decode_sandbox(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "sandbox_id": str(row["sandbox_id"]),
        "role": str(row["role"]),
        "state": str(row["state"]),
        "provider": str(row["provider"]),
        "profile": _loads_opt(row["profile_json"]),
        "cpu_millis": int(row["cpu_millis"]),
        "memory_bytes": int(row["memory_bytes"]),
        "created_at": row["created_at"],
        "ready_at": row["ready_at"],
        "destroyed_at": row["destroyed_at"],
        "observed_at": row["observed_at"],
        "usage": _loads_opt(row["usage_json"]),
    }


def decode_experiment(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "seq_id": int(row["seq_id"]),
        "experiment_id": str(row["experiment_id"]),
        "notebook_id": str(row["notebook_id"]),
        "run_id": str(row["run_id"]),
        "revision": int(row["revision"]),
        "title": str(row["title"]),
        "specification": str(row["specification"]),
        "hypothesis": row["hypothesis"],
        "arms": json.loads(str(row["arms_json"])),
        "pinned_inputs": json.loads(str(row["pinned_inputs_json"])),
        "stopping_criteria": row["stopping_criteria"],
        "provenance": json.loads(str(row["provenance_json"])),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }
