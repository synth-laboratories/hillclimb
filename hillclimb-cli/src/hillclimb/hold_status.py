"""Operator view of a run that is held: why it stopped and the command that unblocks it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

__all__ = ["build_hold", "format_hold_lines"]

# Unsettled amounts a status payload may carry; any nonzero value keeps accounting open.
_UNSETTLED_KEYS = ("in_doubt_micros", "unknown_cost_ops", "breach_excess_micros")


def _count(status: Mapping[str, object], key: str) -> int:
    value = status.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _unblock_commands(status: Mapping[str, object], run_id: str, reason: str) -> list[str]:
    if "pricing" in reason:
        effect = status.get("pending") or "<effect-id>"
        first = f"hillclimb confirm-price {run_id} --effect-id {effect} --proof <artifact-hash>"
    else:
        first = f"hillclimb reconcile {run_id} --proof <artifact-hash>"
    return [first, f"hillclimb resume {run_id}"]


def build_hold(status: Mapping[str, object], run_id: str) -> Optional[dict[str, object]]:
    """The hold a status is blocked on, or `None` when nothing waits on an operator.

    A run `in_doubt` is held until reconciled (or its price confirmed) and resumed. A
    terminal run that still carries in-doubt charge is closed, but its accounting is not
    final until that charge is reconciled.
    """
    raw_status = str(status.get("status", ""))
    unsettled = {key: _count(status, key) for key in _UNSETTLED_KEYS if key in status}
    reason = str(status.get("reason") or "")
    if raw_status == "in_doubt":
        kind = "in_doubt"
        unblock = _unblock_commands(status, run_id, reason)
    elif raw_status in {"cancelled", "completed"} and any(unsettled.values()):
        kind = "accounting_open"
        unblock = [f"hillclimb reconcile {run_id} --proof <artifact-hash>"]
    else:
        return None
    hold: dict[str, object] = {"kind": kind, "reason": reason, "unblock": unblock, **unsettled}
    if status.get("pending"):
        hold["pending"] = status["pending"]
    return hold


def _usd(micros: int) -> str:
    return f"${micros / 1_000_000:.4f}"


def format_hold_lines(hold: Mapping[str, object]) -> list[str]:
    """Human lines for a hold: state and reason, unsettled amounts, then unblock commands."""
    label = "HELD in_doubt" if hold.get("kind") == "in_doubt" else "ACCOUNTING OPEN"
    lines = [f"{label}: {hold.get('reason') or 'no reason recorded'}"]
    amounts = []
    for key in ("in_doubt_micros", "breach_excess_micros"):
        value = hold.get(key)
        if isinstance(value, int) and value:
            amounts.append(f"{key.removesuffix('_micros')}={_usd(value)} ({value} micros)")
    ops = hold.get("unknown_cost_ops")
    if isinstance(ops, int) and ops:
        amounts.append(f"unknown_cost_ops={ops}")
    if amounts:
        lines.append("  " + " | ".join(amounts))
    unblock = hold.get("unblock")
    if isinstance(unblock, list):
        lines.extend(f"  unblock: {command}" for command in unblock)
    return lines
