"""Typed preflight refusals, exact USD ``Money``, and fail-closed measurements for ``RunRequest``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Optional

from ..client import HillclimbError
from ..program import MeasuredU64

__all__ = [
    "MONEY_PATTERN",
    "MeasuredF64",
    "MeasuredU64",
    "Money",
    "RefusalItem",
    "RequestRefusalError",
    "known_u64",
    "unavailable_u64",
]

MONEY_PATTERN = re.compile(r"^(0|[1-9][0-9]*)(\.[0-9]{1,6})?$")
_MICROS_PER_USD = Decimal("1000000")
_MICRO_QUANTUM = Decimal("0.000001")


@dataclass(frozen=True, slots=True)
class RefusalItem:
    """Single unmet preflight precondition or schema violation."""

    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "field": self.field,
            "message": self.message,
        }


class RequestRefusalError(HillclimbError, ValueError):
    """Structured pre-admission refusal mapping directly to RFC 9457 ``422`` Problem JSON."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_run_request",
        field: Optional[str] = None,
        violations: Sequence[RefusalItem] = (),
        status_code: int = 422,
    ) -> None:
        items = tuple(violations)
        if not items:
            items = (RefusalItem(code=code, field=field or "request", message=message),)
        primary_code = code if code != "invalid_run_request" or len(items) > 1 else items[0].code
        super().__init__(message)
        self.code = primary_code
        self.field = field or (items[0].field if len(items) == 1 else None)
        self.violations = items
        self.status_code = int(status_code)

    @property
    def next_action(self) -> str:
        from ..typed_errors import request_refusal_next_action

        return request_refusal_next_action(self)

    @classmethod
    def from_violations(
        cls,
        violations: Sequence[RefusalItem],
        *,
        code: Optional[str] = None,
        status_code: int = 422,
    ) -> RequestRefusalError:
        items = tuple(violations)
        if not items:
            raise ValueError("RequestRefusalError.from_violations requires at least one item")
        if len(items) == 1:
            only = items[0]
            return cls(
                f"{only.field}: {only.message}",
                code=code or only.code,
                field=only.field,
                violations=items,
                status_code=status_code,
            )
        summary = "; ".join(f"{v.field} ({v.code}): {v.message}" for v in items)
        return cls(
            f"RunRequest preflight refused ({len(items)} violations): {summary}",
            code=code or items[0].code,
            field=items[0].field,
            violations=items,
            status_code=status_code,
        )

    def to_problem_dict(
        self,
        *,
        instance: str = "urn:hillclimb:request",
        service: str = "hillclimb-local",
        stage: str = "admission",
    ) -> dict[str, object]:
        """Render an RFC 9457 ``application/problem+json`` document."""
        doc: dict[str, object] = {
            "type": f"urn:synth:error:{self.code}",
            "title": "Run request refused at admission",
            "status": self.status_code,
            "detail": str(self),
            "instance": instance,
            "code": self.code,
            "service": service,
            "stage": stage,
            "outcome": "not_accepted",
            "retryable": False,
            "violations": [item.to_dict() for item in self.violations],
        }
        if self.field is not None:
            doc["field"] = self.field
        return doc


@dataclass(frozen=True, slots=True)
class Money:
    """Exact non-negative USD decimal amount backed by integer microdollars (never binary float)."""

    amount: str
    usd_micros: int

    @classmethod
    def parse(
        cls,
        raw: object,
        *,
        field: str = "money",
        allow_zero: bool = True,
    ) -> Money:
        if isinstance(raw, Money):
            if not allow_zero and raw.usd_micros <= 0:
                raise RequestRefusalError(
                    f"{field} must be > 0 USD, got {raw.amount!r}",
                    code="non_positive_money",
                    field=field,
                )
            return raw
        if isinstance(raw, bool) or isinstance(raw, float):
            raise RequestRefusalError(
                f"{field} must be an exact USD string or Decimal (binary float/bool forbidden), got {raw!r}",
                code="binary_float_money_forbidden",
                field=field,
            )
        if type(raw) is int:
            if raw < 0:
                raise RequestRefusalError(
                    f"{field} must be >= 0 USD, got {raw!r}",
                    code="negative_money",
                    field=field,
                )
            text = str(raw)
            dec = Decimal(raw)
        elif isinstance(raw, Decimal):
            if not raw.is_finite():
                raise RequestRefusalError(
                    f"{field} must be a finite USD Decimal, got {raw!r}",
                    code="non_finite_money",
                    field=field,
                )
            if raw < Decimal(0):
                raise RequestRefusalError(
                    f"{field} must be >= 0 USD, got {raw!r}",
                    code="negative_money",
                    field=field,
                )
            quantized = raw.quantize(_MICRO_QUANTUM)
            if quantized != raw:
                raise RequestRefusalError(
                    f"{field} exceeds microdollar precision (max 6 decimal places): {raw!r}",
                    code="money_precision_exceeded",
                    field=field,
                )
            dec = raw
            text = format(raw, "f")
            if "." in text:
                frac = text.split(".", 1)[1]
                if len(frac) > 6:
                    text = text.rstrip("0").rstrip(".")
        elif isinstance(raw, str):
            stripped = raw.strip()
            if stripped.startswith("$"):
                raise RequestRefusalError(
                    f"{field} must be a bare USD decimal string without '$', got {raw!r}",
                    code="invalid_money_format",
                    field=field,
                )
            if not MONEY_PATTERN.fullmatch(stripped):
                raise RequestRefusalError(
                    f"{field} must match non-negative USD decimal '0' or 'D[.dddddd]', got {raw!r}",
                    code="invalid_money_format",
                    field=field,
                )
            try:
                dec = Decimal(stripped)
            except InvalidOperation as error:
                raise RequestRefusalError(
                    f"{field} is not a valid decimal: {raw!r}",
                    code="invalid_money_format",
                    field=field,
                ) from error
            text = stripped
        else:
            raise RequestRefusalError(
                f"{field} must be a USD string, Decimal, or int, got {type(raw).__name__}",
                code="invalid_money_type",
                field=field,
            )

        micros = int((dec * _MICROS_PER_USD).to_integral_exact())
        if not allow_zero and micros <= 0:
            raise RequestRefusalError(
                f"{field} must be > 0 USD, got {text!r}",
                code="non_positive_money",
                field=field,
            )
        return cls(amount=text, usd_micros=micros)

    @classmethod
    def from_usd_micros(cls, usd_micros: int, *, field: str = "money") -> Money:
        if type(usd_micros) is not int or usd_micros < 0:
            raise RequestRefusalError(
                f"{field} usd_micros must be a non-negative integer, got {usd_micros!r}",
                code="invalid_money_micros",
                field=field,
            )
        dec = (Decimal(usd_micros) / _MICROS_PER_USD).quantize(_MICRO_QUANTUM)
        text = format(dec, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return cls(amount="0" if text in {"", "-0"} else text, usd_micros=usd_micros)

    def to_wire_money(self) -> dict[str, str]:
        return {"amount": self.amount, "currency": "USD"}

    def __str__(self) -> str:
        return self.amount


def known_u64(value: int) -> MeasuredU64:
    """Construct a measured unsigned integer reading."""
    if type(value) is not int or value < 0:
        raise ValueError(f"MeasuredU64 known value must be a non-negative int, got {value!r}")
    return MeasuredU64(state="measured", value=value)


def unavailable_u64(reason_code: str) -> MeasuredU64:
    """Construct an unavailable unsigned integer reading (never coerced to 0)."""
    clean = reason_code.strip()
    if not clean:
        raise ValueError("MeasuredU64 unavailable reason_code must be non-empty")
    return MeasuredU64(state="unavailable", reason_code=clean)


@dataclass(frozen=True, slots=True)
class MeasuredF64:
    """Explicit floating-point sensor reading keeping Unavailable distinct from 0.0."""

    state: str
    value: Optional[float] = None
    reason_code: Optional[str] = None

    @classmethod
    def known(cls, value: float | int) -> MeasuredF64:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"MeasuredF64 known value must be finite numeric, got {value!r}")
        return cls(state="measured", value=float(value))

    @classmethod
    def unavailable(cls, reason_code: str) -> MeasuredF64:
        clean = reason_code.strip()
        if not clean:
            raise ValueError("MeasuredF64 unavailable reason_code must be non-empty")
        return cls(state="unavailable", reason_code=clean)

    def to_dict(self) -> dict[str, object]:
        if self.state == "measured":
            return {"state": "measured", "value": self.value}
        return {"state": "unavailable", "reason_code": self.reason_code}

    @classmethod
    def from_wire(cls, raw: Mapping[str, object], name: str = "measurement") -> MeasuredF64:
        state = raw.get("state")
        if state == "measured":
            val = raw.get("value")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} measured value must be numeric")
            return cls.known(val)
        if state == "unavailable":
            reason = raw.get("reason_code")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{name} unavailable reason_code must be non-empty")
            return cls.unavailable(reason)
        raise ValueError(f"{name} state must be 'measured' or 'unavailable'")
