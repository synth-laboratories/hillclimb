"""Durable SQLite coordination board, telemetry store, and signed slot tokens for `--agent-slot` MCP."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional

__all__ = [
    "BOARD_CHANNELS",
    "RESEARCH_BOARD_FILENAME",
    "SlotBoardStore",
    "SlotTokenClaims",
    "decode_slot_token",
    "encode_slot_token",
    "resolve_research_board_path",
    "write_slot_bundle_manifest",
]

RESEARCH_BOARD_FILENAME = "research_board.sqlite"
BOARD_CHANNELS = frozenset({"hypotheses", "findings", "dead-ends"})
_DEFAULT_DEV_SECRET = b"hillclimb-local-slot-hmac-v2"


def resolve_research_board_path(run_dir: Path) -> Path:
    """Return the single authoritative SQLite WAL `ResearchBoard` path for a run."""
    return run_dir.resolve() / RESEARCH_BOARD_FILENAME


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slot_secret() -> bytes:
    env_val = os.environ.get("HILLCLIMB_SLOT_HMAC_SECRET")
    if env_val and env_val.strip():
        return env_val.strip().encode("utf-8")
    return _DEFAULT_DEV_SECRET


@dataclass(frozen=True, slots=True)
class SlotTokenClaims:
    """Verified identity claims embedded in a `--agent-slot <token>` bearer credential."""

    run_id: str
    slot_tag: str
    role: str
    manifest_path: str


def encode_slot_token(claims: SlotTokenClaims, *, secret: Optional[bytes] = None) -> str:
    """Encode and HMAC-SHA256 sign a slot token (`hcslot1.<b64payload>.<b64sig>`)."""
    key = secret if secret is not None else _slot_secret()
    payload = json.dumps(
        {
            "run_id": claims.run_id,
            "slot_tag": claims.slot_tag,
            "role": claims.role,
            "manifest_path": claims.manifest_path,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(key, b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"hcslot1.{b64_payload}.{b64_sig}"


def decode_slot_token(token: str, *, secret: Optional[bytes] = None) -> SlotTokenClaims:
    """Verify HMAC-SHA256 signature and decode a `hcslot1.*` token."""
    if not isinstance(token, str) or not token.startswith("hcslot1."):
        raise ValueError("Invalid agent slot token prefix; expected 'hcslot1.<payload>.<sig>'")
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("Invalid agent slot token structure")
    _, b64_payload, b64_sig = parts
    key = secret if secret is not None else _slot_secret()
    expected_sig = hmac.new(key, b64_payload.encode("ascii"), hashlib.sha256).digest()
    expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
    if not hmac.compare_digest(b64_sig, expected_b64):
        raise ValueError("Agent slot token signature verification failed")
    pad = "=" * ((4 - len(b64_payload) % 4) % 4)
    try:
        decoded = json.loads(base64.urlsafe_b64decode((b64_payload + pad).encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Corrupt agent slot token payload: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise ValueError("Agent slot token payload must be an object")
    for req_key in ("run_id", "slot_tag", "role", "manifest_path"):
        if not isinstance(decoded.get(req_key), str) or not str(decoded[req_key]).strip():
            raise ValueError(f"Agent slot token missing required claim {req_key!r}")
    return SlotTokenClaims(
        run_id=str(decoded["run_id"]),
        slot_tag=str(decoded["slot_tag"]),
        role=str(decoded["role"]),
        manifest_path=str(decoded["manifest_path"]),
    )


def write_slot_bundle_manifest(
    run_dir: Path,
    *,
    slot_manifest: Mapping[str, Any],
    secret: Optional[bytes] = None,
) -> tuple[Path, str]:
    """Persist `<run_dir>/slots/<slot_tag>.json` and return `(manifest_path, signed_token)`."""
    slots_dir = run_dir.resolve() / "slots"
    slots_dir.mkdir(parents=True, exist_ok=True)
    slot_tag = str(slot_manifest["slot_tag"])
    safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in slot_tag)
    manifest_path = (slots_dir / f"{safe_tag}.json").resolve()
    manifest_path.write_text(
        json.dumps(dict(slot_manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    token = encode_slot_token(
        SlotTokenClaims(
            run_id=str(slot_manifest["run_id"]),
            slot_tag=slot_tag,
            role=str(slot_manifest["role"]),
            manifest_path=str(manifest_path),
        ),
        secret=secret,
    )
    return manifest_path, token


class SlotBoardStore:
    """Thread-safe SQLite backing store for swarm board channels, claims, questions, and skill reads."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS board_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    slot_tag TEXT NOT NULL,
                    role TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    evidence TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS board_claims (
                    claim_key TEXT PRIMARY KEY,
                    slot_tag TEXT NOT NULL,
                    role TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS slot_questions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_hash TEXT NOT NULL UNIQUE,
                    slot_tag TEXT NOT NULL,
                    role TEXT NOT NULL,
                    question TEXT NOT NULL,
                    context TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skill_reads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot_tag TEXT NOT NULL,
                    skill_id TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS slot_eval_counts (
                    slot_tag TEXT PRIMARY KEY,
                    eval_calls INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS research_experiments (
                    experiment_id TEXT PRIMARY KEY,
                    intervention_id TEXT NOT NULL,
                    hypothesis_id TEXT NOT NULL,
                    slot_tag TEXT NOT NULL,
                    role TEXT NOT NULL,
                    family TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict TEXT,
                    parent_policy TEXT,
                    candidate_policy TEXT,
                    reward REAL,
                    utility_delta REAL,
                    cost_micros INTEGER,
                    tokens INTEGER,
                    result_artifact_id TEXT,
                    updated_step INTEGER NOT NULL DEFAULT 0,
                    updated_at_ms INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS research_hypotheses (
                    hypothesis_id TEXT PRIMARY KEY,
                    author TEXT NOT NULL,
                    family TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_step INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS research_findings (
                    finding_id TEXT PRIMARY KEY,
                    author TEXT NOT NULL,
                    experiment_id TEXT,
                    summary TEXT NOT NULL,
                    reward REAL,
                    artifact_id TEXT,
                    step INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS slot_heartbeats (
                    slot_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    active_experiment_id TEXT,
                    last_heartbeat_ms INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS asi_annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    finding_id TEXT,
                    observation_id TEXT,
                    envelope_digest TEXT NOT NULL,
                    summary TEXT,
                    payload_json TEXT NOT NULL,
                    ingested_at_ms INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(run_id, stream_id, seq)
                );
                CREATE TABLE IF NOT EXISTS asi_reviews (
                    review_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    lane TEXT NOT NULL,
                    state TEXT NOT NULL,
                    manifest_digest TEXT NOT NULL,
                    observation_count INTEGER NOT NULL,
                    admitted_child_digest TEXT,
                    payload_json TEXT NOT NULL,
                    updated_at_ms INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def claim_work(self, *, claim_key: str, slot_tag: str, role: str, hypothesis: str) -> dict[str, Any]:
        clean_key = claim_key.strip()
        if not clean_key:
            raise ValueError("claim_key must be non-empty")
        now = _now_iso()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT claim_key, slot_tag, role, hypothesis, created_at FROM board_claims WHERE claim_key = ?",
                (clean_key,),
            ).fetchone()
            if existing is not None and str(existing["slot_tag"]) != slot_tag:
                return {
                    "claimed": False,
                    "conflict": True,
                    "claim_key": clean_key,
                    "owner_slot": str(existing["slot_tag"]),
                    "hypothesis": str(existing["hypothesis"]),
                }
            self._conn.execute(
                """
                INSERT INTO board_claims(claim_key, slot_tag, role, hypothesis, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(claim_key) DO UPDATE SET hypothesis = excluded.hypothesis
                """,
                (clean_key, slot_tag, role, hypothesis.strip(), now),
            )
            self._conn.execute(
                "INSERT INTO board_entries(channel, slot_tag, role, title, body, evidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("hypotheses", slot_tag, role, clean_key, hypothesis.strip(), None, now),
            )
        return {"claimed": True, "conflict": False, "claim_key": clean_key, "owner_slot": slot_tag}

    def post_entry(
        self,
        *,
        channel: str,
        slot_tag: str,
        role: str,
        title: str,
        body: str,
        evidence: Optional[str] = None,
    ) -> dict[str, Any]:
        if channel not in BOARD_CHANNELS:
            raise ValueError(f"Unsupported board channel {channel!r}")
        now = _now_iso()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO board_entries(channel, slot_tag, role, title, body, evidence, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (channel, slot_tag, role, title.strip(), body.strip(), evidence, now),
            )
            entry_id = int(cur.lastrowid or 0)
        return {"entry_id": entry_id, "channel": channel, "slot_tag": slot_tag, "created_at": now}

    def list_channel(self, channel: str, *, limit: int = 50) -> list[dict[str, Any]]:
        if channel == "claims":
            with self._lock:
                rows = self._conn.execute(
                    "SELECT claim_key, slot_tag, role, hypothesis, created_at FROM board_claims ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(row) for row in rows]
        if channel not in BOARD_CHANNELS:
            raise ValueError(f"Unsupported board channel {channel!r}")
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, channel, slot_tag, role, title, body, evidence, created_at FROM board_entries WHERE channel = ? ORDER BY id DESC LIMIT ?",
                (channel, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_question(
        self,
        *,
        slot_tag: str,
        role: str,
        question: str,
        context: Optional[str],
        questions_max: int,
        pause_on_question: bool,
    ) -> dict[str, Any]:
        norm_q = " ".join(question.strip().lower().split())
        dedup = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()[:24]
        now = _now_iso()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT id, status, created_at FROM slot_questions WHERE dedup_hash = ?",
                (dedup,),
            ).fetchone()
            total = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM slot_questions").fetchone()["n"]
            )
            if existing is not None:
                return {
                    "question_id": int(existing["id"]),
                    "deduplicated": True,
                    "status": str(existing["status"]),
                    "questions_remaining": max(0, questions_max - total),
                }
            if total >= questions_max:
                raise ValueError(f"question_limit_reached: run already recorded {total}/{questions_max} questions")
            q_status = "paused_awaiting_user_input" if pause_on_question else "queued_nonblocking"
            cur = self._conn.execute(
                "INSERT INTO slot_questions(dedup_hash, slot_tag, role, question, context, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dedup, slot_tag, role, question.strip(), context, q_status, now),
            )
            q_id = int(cur.lastrowid or 0)
            remaining = max(0, questions_max - (total + 1))
        return {
            "question_id": q_id,
            "deduplicated": False,
            "status": q_status,
            "questions_remaining": remaining,
        }

    def count_questions(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM slot_questions").fetchone()
        return int(row["n"]) if row is not None else 0

    def record_skill_read(self, *, slot_tag: str, skill_id: str, rel_path: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO skill_reads(slot_tag, skill_id, rel_path, created_at) VALUES (?, ?, ?, ?)",
                (slot_tag, skill_id, rel_path, _now_iso()),
            )

    def distinct_skills_read(self) -> tuple[str, ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT skill_id FROM skill_reads ORDER BY skill_id ASC"
            ).fetchall()
        return tuple(str(row["skill_id"]) for row in rows)

    def increment_eval_calls(self, slot_tag: str, *, eval_calls_max: Optional[int]) -> int:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT eval_calls FROM slot_eval_counts WHERE slot_tag = ?",
                (slot_tag,),
            ).fetchone()
            current = int(row["eval_calls"]) if row is not None else 0
            if eval_calls_max is not None and current >= eval_calls_max:
                raise ValueError(
                    f"eval_calls_limit_reached: slot {slot_tag!r} reached eval_calls_max={eval_calls_max}"
                )
            updated = current + 1
            self._conn.execute(
                """
                INSERT INTO slot_eval_counts(slot_tag, eval_calls) VALUES (?, ?)
                ON CONFLICT(slot_tag) DO UPDATE SET eval_calls = excluded.eval_calls
                """,
                (slot_tag, updated),
            )
        return updated

    def get_eval_calls(self, slot_tag: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT eval_calls FROM slot_eval_counts WHERE slot_tag = ?",
                (slot_tag,),
            ).fetchone()
        return int(row["eval_calls"]) if row is not None else 0
