"""Billing authority and amounts in streamed run observations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..tui_model import (
    optional_finite_float,
)

__all__ = [
    "is_wire_billing_supersession",
    "is_wire_charge_final",
    "parse_wire_money_amount",
]


def parse_wire_money_amount(raw: object) -> float | None:
    if not isinstance(raw, Mapping):
        return None
    if "amount" in raw:
        inner = raw.get("amount")
        if isinstance(inner, Mapping):
            return parse_wire_money_amount(inner)
        try:
            value = optional_finite_float(inner, field_name="charge.amount")
        except ValueError:
            return None
        return value if value is not None and value >= 0.0 else None
    if isinstance(raw.get("total"), Mapping):
        return parse_wire_money_amount(raw["total"])
    return None


def is_wire_charge_final(raw_status: Mapping[str, Any]) -> bool:
    charge = raw_status.get("charge")
    return bool(
        raw_status.get("accounting_final") is True
        or (isinstance(charge, Mapping) and charge.get("final") is True)
    )


def _wire_billing_revision(raw_status: Mapping[str, Any]) -> int | None:
    charge = raw_status.get("charge")
    candidates = (
        charge.get("revision") if isinstance(charge, Mapping) else None,
        raw_status.get("billing_revision"),
        raw_status.get("accounting_revision"),
    )
    for candidate in candidates:
        if type(candidate) is int and candidate >= 0:
            return candidate
    return None


def is_wire_billing_supersession(
    current_status: Mapping[str, Any],
    incoming_status: Mapping[str, Any],
    *,
    current_epoch: int,
    incoming_epoch: int,
) -> bool:
    """Return True only when `incoming_status` explicitly supersedes prior billing authority."""
    cur_final = is_wire_charge_final(current_status)
    inc_final = is_wire_charge_final(incoming_status)
    if inc_final and not cur_final:
        return True
    cur_rev = _wire_billing_revision(current_status)
    inc_rev = _wire_billing_revision(incoming_status)
    if inc_rev is not None and (cur_rev is None or inc_rev > cur_rev):
        return True
    if incoming_epoch > current_epoch:
        if (
            inc_final
            or incoming_status.get("execution_closed") is True
            or inc_rev is not None
        ):
            return True
    return False
