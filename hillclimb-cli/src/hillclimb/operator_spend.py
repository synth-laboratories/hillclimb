"""Compile operator and project budget rules into the native campaign configuration."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import subprocess
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import tomllib

from .client import HillclimbError
from .provider_policy import FLEET_ROUTE_KEYS, is_subscription, require_approved

if TYPE_CHECKING:
    from .codex_quota import CodexQuota, CodexQuotaWindow

__all__ = [
    "BATCH_RESERVING_PROVIDERS",
    "BUDGET_ACTIONS",
    "METERED_FLEET_PROVIDERS",
    "BUDGET_UNITS",
    "CodexQuotaWatch",
    "OperatorSpendLedger",
    "SpendObservation",
    "SpendReceiptSink",
    "compile_budget_policy",
    "compile_spend_policy",
    "native_rules",
]

# Fleet routes that charge per call (every approved route key that is not a subscription):
# each reserves its charge before the call, under the per-request ceiling.
METERED_FLEET_PROVIDERS = frozenset(key for key in FLEET_ROUTE_KEYS if not is_subscription(key))
# Provider batch APIs (`operator_batch`) reserve under the `batch:<provider>` meter.
BATCH_RESERVING_PROVIDERS = frozenset({"anthropic", "openai"})

BUDGET_UNITS = ("usd", "quota_percent", "wall_seconds", "gpu_hours", "tokens")
# Native runs always pause on a breach; a Temper-path run honours `stop`.
BUDGET_ACTIONS = ("pause", "stop")
# The fields core `spend::Rule` accepts (`deny_unknown_fields`).
_NATIVE_RULE_FIELDS = ("meter", "unit", "limit", "source", "period", "project_id")


def _rules(path: Path, project_id: UUID | None) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as stream:
            config = tomllib.load(stream)
    except FileNotFoundError:
        return []
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise HillclimbError(f"spend_budget_config_invalid: {path}: {error}") from error

    budgets = config.get("budgets", [])
    if not isinstance(budgets, list):
        raise HillclimbError(
            f"spend_budget_config_invalid: {path}: expected [[budgets]]"
        )
    rules = []
    for index, budget in enumerate(budgets, start=1):
        where = f"{path}: budgets[{index}]"
        if not isinstance(budget, dict) or set(budget) - {
            "meter",
            "unit",
            "limit",
            "source",
            "period",
            "action",
        }:
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: unexpected budget field"
            )
        meter = budget.get("meter")
        unit = budget.get("unit")
        limit = budget.get("limit")
        source = budget.get("source", "receipt")
        period = budget.get("period")
        action = budget.get("action", "pause")
        if not isinstance(meter, str) or not meter.strip():
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: expected a nonempty meter ID"
            )
        if unit not in BUDGET_UNITS:
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: unknown meter unit"
            )
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: expected a positive finite limit"
            )
        if unit == "quota_percent" and limit > 100:
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: quota percentage exceeds 100"
            )
        if source not in ("receipt", "estimate"):
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: unknown meter source"
            )
        if period is not None and (not isinstance(period, str) or not period.strip()):
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: expected a nonempty period"
            )
        if action not in BUDGET_ACTIONS:
            raise HillclimbError(
                f"spend_budget_config_invalid: {where}: unknown budget action"
            )
        rules.append(
            {
                "meter": meter,
                "unit": unit,
                "limit": limit,
                "source": source,
                "period": period,
                "project_id": str(project_id) if project_id is not None else None,
                "action": action,
            }
        )
    return rules


def native_rules(rules: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project compiled rules onto the shape the native engine and spend bridge accept.

    A native run pauses on every breach, so `action` is dropped; a `stop` rule still
    pauses a native run.
    """
    return [{key: rule[key] for key in _NATIVE_RULE_FIELDS} for rule in rules]


def compile_budget_policy(operator_dir: Path, project_id: UUID) -> dict[str, Any]:
    """Global and project-local rules with each rule's breach `action` (Temper path)."""
    operator = operator_dir.expanduser().resolve()
    rules = _rules(operator / "operator.toml", None)
    rules.extend(
        _rules(operator / "projects" / str(project_id) / "project.toml", project_id)
    )
    database = operator / "glyph.sqlite"
    if not database.is_file():
        raise HillclimbError(f"spend_budget_store_unavailable: {database}")
    return {"project_id": str(project_id), "database": str(database), "rules": rules}


def compile_spend_policy(operator_dir: Path, project_id: UUID) -> dict[str, Any]:
    """Read global and project-local rules without opening another store.

    The result is the native engine's `SpendPolicy` (`deny_unknown_fields`), so rules
    carry no `action`: a native run pauses on every breach, a `stop` rule included.
    """
    policy = compile_budget_policy(operator_dir, project_id)
    return {**policy, "rules": native_rules(policy["rules"])}


@dataclass(frozen=True, slots=True)
class SpendObservation:
    """One `hillclimb:meter` reading as the operator journal stores it."""

    measurement_id: UUID
    project_id: UUID
    meter: str
    unit: str
    value: float
    run_id: UUID | None = None
    source: str = "receipt"
    period: str = "lifetime"


# Lifetime receipts, as `SpendAuthority::reserve` totals them: one value per measurement.
_LIFETIME_RECEIPTS = """
WITH observations AS (
    SELECT json_extract(CAST(payload AS TEXT), '$.run_id') AS run_id,
           json_extract(CAST(payload AS TEXT), '$.body') AS reading
      FROM glyph_events WHERE record_key LIKE 'hillclimb:meter:%'
)
SELECT json_extract(reading, '$.measurement_id'), MAX(run_id),
       json_extract(reading, '$.project_id'), json_extract(reading, '$.meter'),
       json_extract(reading, '$.unit'), MAX(json_extract(reading, '$.value'))
  FROM observations
 WHERE json_extract(reading, '$.source') = 'receipt'
   AND json_extract(reading, '$.period') = 'lifetime'
   AND json_extract(reading, '$.value') IS NOT NULL
 GROUP BY 1, 3, 4, 5
"""


class OperatorSpendLedger:
    """Project spend totals in the operator Glyph store, read and written like native runs.

    Reads the store read-only with the native lifetime-receipt fold; writes go through
    the Rust journal (`operator-glyph append`), which requires the run's `project_run`
    membership and makes a retried measurement a no-op.
    """

    def __init__(self, database: Path) -> None:
        self.database = database

    def lifetime_receipts(self) -> list[SpendObservation]:
        from .operator_glyph import OperatorError

        try:
            uri = f"{self.database.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
                if not conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'glyph_events'"
                ).fetchone():
                    return []
                rows = conn.execute(_LIFETIME_RECEIPTS).fetchall()
        except sqlite3.Error as error:
            raise OperatorError(
                "spend_ledger_unavailable", f"{self.database}: {error}", exit_code=75
            ) from error
        try:
            return [
                SpendObservation(
                    measurement_id=UUID(measurement),
                    run_id=UUID(run) if run else None,
                    project_id=UUID(project),
                    meter=str(meter),
                    unit=str(unit),
                    value=float(value),
                )
                for measurement, run, project, meter, unit, value in rows
            ]
        except (TypeError, ValueError) as error:
            raise OperatorError(
                "glyph_record_invalid", f"{self.database}: invalid meter reading: {error}"
            ) from error

    def record(self, observation: SpendObservation) -> None:
        from .operator_glyph import append_record

        append_record(
            {
                "kind": "meter",
                "project_id": str(observation.project_id),
                "measurement_id": str(observation.measurement_id),
                "meter": observation.meter,
                "unit": observation.unit,
                "value": observation.value,
                "source": observation.source,
                "period": observation.period,
                # No observed_at: a retried write must be byte-identical to be a no-op.
                "reset_at": None,
            },
            operation_id=observation.measurement_id,
            run_id=observation.run_id,
            database=self.database,
        )


class SpendReceiptSink:
    """Commit typed observations through the existing operator Glyph authority."""

    def __init__(self, project_id: UUID, run_id: UUID) -> None:
        self.project_id = project_id
        self.run_id = run_id
        self.gateway_spend: tuple[str, dict[str, Any], int] | None = None

    def _gateway_operation(
        self, provider: str, *, batch: bool = False, **details: Any
    ) -> str:
        assert self.gateway_spend is not None
        daemon, policy, ceiling = self.gateway_spend
        result = subprocess.run(
            [daemon, "operator-glyph", "spend", policy["database"]],
            input=json.dumps(
                {
                    "run_id": str(self.run_id),
                    "project_id": str(self.project_id),
                    "rules": policy["rules"],
                    "meter": f"{'batch' if batch else 'inference'}:{provider}",
                    "ceiling_micros": ceiling,
                    **details,
                }
            ),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            from .subscription import SubscriptionError

            code = (
                "spend_budget_exposure_reached"
                if result.returncode == 4
                else "spend_authority_unavailable"
            )
            raise SubscriptionError(code)
        return result.stdout.strip()

    def reserve_provider(self, provider: str, *, batch: bool = False) -> str | None:
        """Reserve a metered call's charge before it is sent (None: nothing to reserve).

        Every metered fleet route reserves: each approved route key that is not a
        subscription. A provider outside the approved fleet is refused before any
        reservation with `provider_not_approved`.
        """
        if batch:
            supported: frozenset[str] = BATCH_RESERVING_PROVIDERS
        else:
            require_approved(provider, site="operator spend reservation")
            supported = METERED_FLEET_PROVIDERS
        if self.gateway_spend is None or provider not in supported:
            return None
        if self.gateway_spend[2] == 0:
            from .subscription import SubscriptionError

            raise SubscriptionError("paid_route_requires_charge_ceiling")
        return str(UUID(self._gateway_operation(provider, batch=batch)))

    def finish_provider(
        self,
        claim: str | None,
        provider: str,
        result: dict[str, Any] | None,
        *,
        batch: bool = False,
        source: str | None = None,
    ) -> None:
        if claim is not None:
            self._gateway_operation(
                provider,
                batch=batch,
                reservation=claim,
                cost_micros=result.get("charge_micros") if result is not None else None,
                **({"source": source} if source is not None else {}),
            )
        elif result is not None:
            self.provider_turn(result)

    def record(
        self,
        *,
        measurement_id: UUID,
        meter: str,
        unit: str,
        value: float | None,
        period: str,
        source: str = "receipt",
        reset_at: str | None = None,
        observed_at: str | None = None,
    ) -> None:
        from .operator_glyph import append_record

        append_record(
            {
                "kind": "meter",
                "project_id": str(self.project_id),
                "measurement_id": str(measurement_id),
                "meter": meter,
                "unit": unit,
                "value": value,
                "source": source,
                "period": period,
                "reset_at": reset_at,
                "observed_at": observed_at,
            },
            operation_id=measurement_id,
            run_id=self.run_id,
        )

    def provider_turn(self, result: dict[str, Any]) -> None:
        from .provider_policy import FLEET_ROUTE_KEYS

        provider = result.get("provider")
        # Approved fleet routes, plus legacy keys whose batch receipts may still land here.
        if provider not in FLEET_ROUTE_KEYS and provider not in (
            "openrouter",
            "anthropic",
            "claude-subscription",
            "gemini-subscription",
        ):
            return
        micros = result.get("charge_micros")
        self.record(
            measurement_id=uuid4(),
            meter=f"inference:{provider}",
            unit="usd",
            value=micros / 1_000_000 if type(micros) is int and micros >= 0 else None,
            period="lifetime",
            observed_at=datetime.now(UTC).isoformat(),
        )

    def modal_bill(
        self,
        bill: dict[str, float | None] | None,
        *,
        period: str,
        bill_id: str,
    ) -> None:
        from uuid import uuid5

        for unit, value_field in (("usd", "total_usd"), ("gpu_hours", "gpu_hours")):
            self.record(
                measurement_id=uuid5(self.run_id, f"modal/{bill_id}/{period}/{unit}"),
                meter="modal",
                unit=unit,
                value=bill.get(value_field) if bill is not None else None,
                period=period,
            )

    async def codex_quota(self, work_dir: Path) -> tuple[CodexQuotaWindow, ...]:
        from .codex_quota import read_codex_quota
        from .subscription import SubscriptionError

        try:
            receipt = await read_codex_quota(project=work_dir, timeout_seconds=3)
        except SubscriptionError:
            receipt = None
        await asyncio.to_thread(self.record_codex_quota, receipt)
        return receipt.windows if receipt is not None else ()

    def record_codex_quota(self, receipt: CodexQuota | None) -> None:
        windows = (
            {window.name: window for window in receipt.windows}
            if receipt is not None
            else {}
        )
        observed = datetime.now(UTC).isoformat()
        for name in ("primary", "secondary"):
            window = windows.get(name)
            reset = None
            if window is not None and window.resets_at is not None:
                try:
                    reset = datetime.fromtimestamp(window.resets_at, UTC).isoformat()
                except (ValueError, OverflowError, OSError):
                    reset = None
            self.record(
                measurement_id=uuid4(),
                meter=f"subscription:codex:{name}",
                unit="quota_percent",
                value=window.used_percent
                if window is not None and reset is not None
                else None,
                period=reset if reset is not None else "unknown",
                reset_at=reset,
                observed_at=observed,
            )


class CodexQuotaWatch:
    """Poll the official quota endpoint on one owned worker, independent of daemon status."""

    def __init__(self, sink: SpendReceiptSink, work_dir: Path) -> None:
        self._sink = sink
        self._work_dir = work_dir
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hillclimb-codex-quota"
        )
        self._pending: Future[None] | None = None
        self._next_poll = 0.0

    def _probe(self) -> None:
        asyncio.run(self._sink.codex_quota(self._work_dir))

    def tick(self, now: float) -> None:
        if self._pending is not None:
            if not self._pending.done():
                return
            self._pending.result()
            self._pending = None
        if now >= self._next_poll:
            self._pending = self._pool.submit(self._probe)
            self._next_poll = now + 60

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        if self._pending is not None and not self._pending.cancelled():
            self._pending.result()
