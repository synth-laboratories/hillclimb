"""Durable reply ledger for AR runs on the Temper path (SYN-6478, SYN-6329).

A native-daemon run receives report replies as STEER over its command socket. A
Temper-path run (`plan_runner.run_plan_autoresearch`) has no socket, so replies are
delivered into an append-only ledger in the run directory and consumed by
`TemperReplyInbox`, the `take_replies` / `replies_applied` half of `TemperOperator`.

Ledger (`operator_replies.jsonl`, one JSON object per line, fsynced):

- `{"record": "delivered", "seq": n, "operation_id", "report_id", "text"}`
- `{"record": "applied", "seq": n, "operation_id", "step"}`

Each operation_id is delivered at most once and applied at most once. Writers hold an
exclusive `flock` on `operator_replies.lock`, so concurrent deliveries and the run's own
`applied` records never interleave. A torn final line (a crash mid-append) is ignored
on read and truncated before the next append; corruption anywhere else is a typed error.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .temper_operator import NullOperator, OperatorReply

__all__ = [
    "REPLY_LEDGER",
    "ReplyDelivery",
    "TemperReplyError",
    "TemperReplyInbox",
    "deliver",
    "read_ledger",
]

REPLY_LEDGER = "operator_replies.jsonl"
_LOCK = "operator_replies.lock"
_MAX_TEXT_BYTES = 4096


class TemperReplyError(ValueError):
    """Typed reply-ledger failure; `code` is stable for callers and transports."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class ReplyDelivery:
    """Receipt for a delivery: the ledger seq of its `delivered` record."""

    operation_id: str
    seq: int
    duplicate: bool


@dataclass(frozen=True, slots=True)
class _Ledger:
    delivered: dict[str, dict[str, Any]]
    applied: dict[str, dict[str, Any]]
    order: list[str]
    next_seq: int


@contextmanager
def _locked(run_dir: Path) -> Iterator[None]:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / _LOCK).open("ab") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _parse(run_dir: Path) -> _Ledger:
    path = run_dir / REPLY_LEDGER
    delivered: dict[str, dict[str, Any]] = {}
    applied: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    next_seq = 0
    if not path.exists():
        return _Ledger(delivered, applied, order, next_seq)
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    complete, tail = lines[:-1], lines[-1]
    del tail  # a non-empty tail is a torn append: never acknowledged, so ignored
    for number, line in enumerate(complete, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise TemperReplyError(
                "reply_ledger_corrupt", f"{path}:{number} is not valid JSON"
            ) from error
        kind = row.get("record") if isinstance(row, dict) else None
        operation_id = row.get("operation_id") if isinstance(row, dict) else None
        if kind not in {"delivered", "applied"} or not isinstance(operation_id, str):
            raise TemperReplyError(
                "reply_ledger_corrupt", f"{path}:{number} is not a reply ledger record"
            )
        next_seq = max(next_seq, int(row.get("seq", 0)) + 1)
        if kind == "delivered":
            if operation_id not in delivered:
                delivered[operation_id] = row
                order.append(operation_id)
        elif operation_id not in applied:
            applied[operation_id] = row
    return _Ledger(delivered, applied, order, next_seq)


def _append(run_dir: Path, rows: Sequence[dict[str, Any]]) -> None:
    path = run_dir / REPLY_LEDGER
    payload = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            # Drop a torn, never-acknowledged tail so it cannot prefix our record.
            with path.open("r+b") as handle:
                handle.truncate(raw.rfind(b"\n") + 1)
                handle.flush()
                os.fsync(handle.fileno())
    with path.open("ab") as handle:
        handle.write(payload.encode())
        handle.flush()
        os.fsync(handle.fileno())


def read_ledger(run_dir: Path) -> list[dict[str, Any]]:
    """Delivered replies in delivery order, each with its `applied` record or None."""
    with _locked(run_dir):
        ledger = _parse(run_dir)
    return [
        {**ledger.delivered[op], "applied": ledger.applied.get(op)} for op in ledger.order
    ]


def deliver(run_dir: Path, reply: OperatorReply) -> ReplyDelivery:
    """Durably queue a reply for a Temper-path run. Idempotent by operation_id."""
    text = reply.text.strip()
    if not reply.operation_id or not text or len(text.encode()) > _MAX_TEXT_BYTES:
        raise TemperReplyError(
            "invalid_report_reply",
            "Reply needs an operation_id and 1 to 4096 UTF-8 bytes of text",
        )
    with _locked(run_dir):
        ledger = _parse(run_dir)
        existing = ledger.delivered.get(reply.operation_id)
        if existing is not None:
            # Text only: a decision-default replay of the same operation has no report_id.
            if existing["text"] != text:
                raise TemperReplyError(
                    "report_reply_conflict",
                    f"Reply {reply.operation_id} was delivered with different content",
                )
            return ReplyDelivery(reply.operation_id, int(existing["seq"]), duplicate=True)
        row = {
            "record": "delivered",
            "seq": ledger.next_seq,
            "operation_id": reply.operation_id,
            "report_id": reply.report_id,
            "text": text,
        }
        _append(run_dir, [row])
    return ReplyDelivery(reply.operation_id, ledger.next_seq, duplicate=False)


class TemperReplyInbox(NullOperator):
    """`TemperOperator` reply seam backed by the run directory's ledger.

    `take_replies` returns delivered replies with no `applied` record, each at most once
    per inbox; `replies_applied` commits the `applied` record. A new inbox on the same
    directory (a restarted run) never sees applied replies again; a reply taken but not
    committed before a crash is returned again, since the run never folded it durably.
    Compose with other operators by delegating these two methods.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self._taken: set[str] = set()

    def take_replies(self) -> Sequence[OperatorReply]:
        with _locked(self.run_dir):
            ledger = _parse(self.run_dir)
        replies = []
        for operation_id in ledger.order:
            if operation_id in ledger.applied or operation_id in self._taken:
                continue
            row = ledger.delivered[operation_id]
            replies.append(OperatorReply(operation_id, row["text"], report_id=row.get("report_id")))
            self._taken.add(operation_id)
        return replies

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None:
        if not replies:
            return
        with _locked(self.run_dir):
            ledger = _parse(self.run_dir)
            rows = []
            seq = ledger.next_seq
            for reply in replies:
                if reply.operation_id not in ledger.delivered:
                    raise TemperReplyError(
                        "reply_not_delivered",
                        f"Reply {reply.operation_id} is not in {self.run_dir / REPLY_LEDGER}",
                    )
                if reply.operation_id in ledger.applied:
                    continue
                rows.append({
                    "record": "applied", "seq": seq,
                    "operation_id": reply.operation_id, "step": step,
                })
                seq += 1
            if rows:
                _append(self.run_dir, rows)

