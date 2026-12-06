"""Run-local Index operation ledger and spend line (SYN-6222 / SYN-6220).

Every Index call a slot makes is recorded here *before* it is sent, under a stable
attempt key that doubles as the Core ``Idempotency-Key``. An ambiguous failure
(transport error, no reply) leaves the attempt ``pending`` so the next identical call
replays the same Core operation instead of dispatching a second one. A Core refusal
closes the attempt (``refused``) so the next identical call is a new attempt.

The spend line is computed from Core receipts only, grouped by Core ``operation_id``
so a replayed or re-polled operation counts once. A charge Core has not reported is
unknown, never zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Optional

__all__ = [
    "INDEX_LEDGER_FILENAME",
    "SLOT_BUDGET_EXHAUSTED",
    "AttemptState",
    "IndexAttempt",
    "IndexBudgetExhausted",
    "IndexLedger",
    "logical_operation_key",
    "run_index_spend_line",
]

INDEX_LEDGER_FILENAME = "index_ledger.sqlite"


SLOT_BUDGET_EXHAUSTED = "index_slot_budget_exhausted"


class IndexBudgetExhausted(Exception):
    """A new Index attempt would take the slot's Index commitment past its budget.

    The refusal is recorded in the ledger as a ``refused`` attempt with this code before it is raised.
    """

    code = SLOT_BUDGET_EXHAUSTED

    def __init__(self, *, committed: Decimal, reserve: Decimal, budget: Decimal) -> None:
        super().__init__(f"committed {committed} + this call {reserve} > slot budget {budget} USD")
        self.committed = committed
        self.reserve = reserve
        self.budget = budget


class AttemptState(StrEnum):
    PENDING = "pending"  # sent or about to be sent; outcome unknown
    ADMITTED = "admitted"  # Core returned a receipt
    REFUSED = "refused"  # Core returned a typed refusal; nothing admitted


@dataclass(frozen=True, slots=True)
class IndexAttempt:
    attempt_key: str
    logical_key: str
    attempt: int
    tool: str
    state: AttemptState
    search_id: Optional[str]


def logical_operation_key(run_id: str, slot_tag: str, tool: str, arguments: Mapping[str, Any]) -> str:
    """The logical operation: one run, one slot, one tool, one canonical argument set."""
    canonical = json.dumps([run_id, slot_tag, tool, dict(arguments)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS index_attempts (
    attempt_key TEXT PRIMARY KEY,
    logical_key TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    tool TEXT NOT NULL,
    mode TEXT NOT NULL,
    slot_tag TEXT NOT NULL,
    role TEXT NOT NULL,
    state TEXT NOT NULL,
    search_id TEXT,
    operation_id TEXT,
    receipt_id TEXT,
    receipt_state TEXT,
    hold_state TEXT,
    maximum_charge TEXT,
    customer_charge TEXT,
    charge_reason TEXT,
    refusal_code TEXT,
    reserve TEXT NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (logical_key, attempt)
);
CREATE INDEX IF NOT EXISTS index_attempts_search ON index_attempts (search_id);
"""


class IndexLedger:
    """SQLite ledger shared by every slot of one run (`<run_dir>/index_ledger.sqlite`)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), timeout=30.0, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        # Ledgers written by 3d12996b predate the per-attempt reserve column.
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(index_attempts)")}
        if "reserve" not in columns:
            self._db.execute("ALTER TABLE index_attempts ADD COLUMN reserve TEXT NOT NULL DEFAULT '0'")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def begin(
        self,
        *,
        logical_key: str,
        tool: str,
        mode: str,
        slot_tag: str,
        role: str,
        reserve: Decimal,
        budget: Decimal,
    ) -> IndexAttempt:
        """Reuse the open attempt of this logical operation, or open the next one.

        A new attempt is admitted only while the slot's Index commitment (settled charges,
        held maxima, open attempts at their reserve) plus ``reserve`` fits ``budget``. A budget
        of zero admits nothing. A refused attempt is written as ``refused`` with
        ``index_slot_budget_exhausted`` (never sent to Core), then raised.
        """
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                row = self._db.execute(
                    "SELECT attempt_key, attempt, state, search_id FROM index_attempts "
                    "WHERE logical_key = ? ORDER BY attempt DESC LIMIT 1",
                    (logical_key,),
                ).fetchone()
                if row is not None and AttemptState(row[2]) is not AttemptState.REFUSED:
                    self._db.execute("COMMIT")
                    return IndexAttempt(row[0], logical_key, int(row[1]), tool, AttemptState(row[2]), row[3])
                committed = self._slot_commitment(slot_tag)
                exhausted = committed + reserve > budget
                attempt = 1 if row is None else int(row[1]) + 1
                attempt_key = f"hc-{logical_key[:40]}-{attempt}"
                self._db.execute(
                    "INSERT INTO index_attempts (attempt_key, logical_key, attempt, tool, mode, slot_tag, role, "
                    "state, refusal_code, reserve, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (attempt_key, logical_key, attempt, tool, mode, slot_tag, role,
                     (AttemptState.REFUSED if exhausted else AttemptState.PENDING).value,
                     SLOT_BUDGET_EXHAUSTED if exhausted else None, str(reserve), time.time()),
                )
                self._db.execute("COMMIT")
                if exhausted:
                    raise IndexBudgetExhausted(committed=committed, reserve=reserve, budget=budget)
            except IndexBudgetExhausted:
                raise
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return IndexAttempt(attempt_key, logical_key, attempt, tool, AttemptState.PENDING, None)

    def record_receipt(
        self,
        attempt_key: str,
        *,
        search_id: Optional[str],
        receipt: Mapping[str, Any],
    ) -> None:
        """Store Core's receipt for an admitted attempt (latest observation wins)."""
        charge = receipt.get("customer_charge")
        maximum = receipt.get("maximum_charge")
        with self._lock:
            self._db.execute(
                "UPDATE index_attempts SET state = ?, search_id = COALESCE(?, search_id), operation_id = ?, "
                "receipt_id = ?, receipt_state = ?, hold_state = ?, maximum_charge = ?, customer_charge = ?, "
                "charge_reason = ?, updated_at = ? WHERE attempt_key = ?",
                (
                    AttemptState.ADMITTED.value,
                    search_id,
                    receipt.get("operation_id"),
                    receipt.get("receipt_id"),
                    receipt.get("state"),
                    receipt.get("hold_state"),
                    _amount(maximum),
                    _amount(charge),
                    receipt.get("charge_reason"),
                    time.time(),
                    attempt_key,
                ),
            )

    def _slot_commitment(self, slot_tag: str) -> Decimal:
        rows = self._db.execute(
            "SELECT state, receipt_state, maximum_charge, customer_charge, reserve FROM index_attempts "
            "WHERE slot_tag = ?",
            (slot_tag,),
        ).fetchall()
        total = Decimal(0)
        for state, receipt_state, maximum, charge, reserve in rows:
            if AttemptState(state) is AttemptState.REFUSED:
                continue
            if receipt_state == "settled" and charge is not None:
                total += Decimal(charge)
            else:
                total += Decimal(maximum) if maximum is not None and Decimal(maximum) > 0 else Decimal(reserve)
        return total

    def record_refusal(self, attempt_key: str, *, code: str) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE index_attempts SET state = ?, refusal_code = ?, updated_at = ? WHERE attempt_key = ?",
                (AttemptState.REFUSED.value, code, time.time(), attempt_key),
            )

    def attempt_for_search(self, search_id: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute(
                "SELECT attempt_key FROM index_attempts WHERE search_id = ? AND state = ?",
                (search_id, AttemptState.ADMITTED.value),
            ).fetchone()
        return None if row is None else str(row[0])

    def spend_line(self) -> dict[str, Any]:
        """Run-local Index spend line from Core receipts: settled, held and unknown kept apart."""
        with self._lock:
            rows = self._db.execute(
                "SELECT mode, state, operation_id, receipt_state, hold_state, maximum_charge, customer_charge, "
                "updated_at, refusal_code FROM index_attempts ORDER BY updated_at"
            ).fetchall()
        return _spend_line_from_rows(rows)


def run_index_spend_line(run_dir: Path, *, granted: bool) -> Optional[dict[str, Any]]:
    """The run's Index spend line for its final report, or ``None`` when the run had no Index grant.

    A granted run with no ledger made no Index call: its line is an explicit zero. The ledger
    is opened only when it exists, so reading the report never creates one. An ungranted run
    can hold only refused calls that never reached Core, so it has no line.
    """
    if not granted:
        return None
    path = run_dir / INDEX_LEDGER_FILENAME
    if not path.is_file():
        return _spend_line_from_rows(())
    ledger = IndexLedger(path)
    try:
        return ledger.spend_line()
    finally:
        ledger.close()


def _spend_line_from_rows(rows: Any) -> dict[str, Any]:
    latest: dict[str, tuple[Any, ...]] = {}
    pending = refused = 0
    refused_by_code: dict[str, int] = {}
    for row in rows:
        state = AttemptState(row[1])
        if state is AttemptState.PENDING:
            pending += 1
        elif state is AttemptState.REFUSED:
            refused += 1
            code = str(row[8] or "unknown")
            refused_by_code[code] = refused_by_code.get(code, 0) + 1
        elif row[2]:
            latest[str(row[2])] = row  # one operation, one line, latest receipt
    settled = Decimal(0)
    held = Decimal(0)
    by_mode: dict[str, dict[str, Any]] = {}
    unsettled = 0
    for mode, _, _, receipt_state, hold_state, maximum, charge, *_ in latest.values():
        line = by_mode.setdefault(mode, {"operations": 0, "settled_charge": Decimal(0)})
        line["operations"] += 1
        if receipt_state == "settled" and charge is not None:
            settled += Decimal(charge)
            line["settled_charge"] += Decimal(charge)
        else:
            unsettled += 1
            if hold_state == "held" and maximum is not None:
                held += Decimal(maximum)
    return {
        "currency": "USD",
        "operations": len(latest),
        "settled_charge": str(settled),
        "held_maximum": str(held),
        "unsettled_operations": unsettled,
        "unknown_outcome_attempts": pending,
        "refused_attempts": refused,
        "refused_by_code": dict(sorted(refused_by_code.items())),
        "operation_ids": sorted(latest),
        "by_mode": {
            mode: {"operations": v["operations"], "settled_charge": str(v["settled_charge"])}
            for mode, v in sorted(by_mode.items())
        },
    }


def _amount(money: object) -> Optional[str]:
    if isinstance(money, Mapping) and isinstance(money.get("amount"), str):
        if money.get("currency") != "USD":
            raise ValueError(f"Index receipt currency must be USD, got {money.get('currency')!r}")
        return str(Decimal(money["amount"]))
    return None
