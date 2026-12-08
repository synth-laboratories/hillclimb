"""Read-only operator dashboard projected from the authoritative Glyph fold."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

__all__ = [
    "DashboardError",
    "load_dashboard",
    "project_dashboard",
    "read_fold",
    "render_dashboard",
]

_FOLD_SCHEMA = "synth.glyph.fold.v1"
_MAX_FOLD_BYTES = 32 * 1024 * 1024
_METER_UNITS = {"usd", "quota_percent", "wall_seconds", "gpu_hours", "tokens"}
_METER_SOURCES = {"receipt", "estimate"}


class DashboardError(ValueError):
    """Stable errors for the CLI, terminal panel, and MCP surfaces."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def read_fold(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as source:
            data = source.read(_MAX_FOLD_BYTES + 1)
    except FileNotFoundError as error:
        raise DashboardError(
            "fold_not_found", f"Glyph fold is missing at {path}"
        ) from error
    except OSError as error:
        raise DashboardError(
            "fold_unavailable", f"Cannot read Glyph fold at {path}: {error}"
        ) from error
    if len(data) > _MAX_FOLD_BYTES:
        raise DashboardError(
            "fold_too_large", f"Glyph fold exceeds {_MAX_FOLD_BYTES} bytes"
        )
    try:
        fold = json.loads(data)
    except (UnicodeError, ValueError) as error:
        raise DashboardError(
            "invalid_fold", f"Invalid Glyph fold JSON at {path}: {error}"
        ) from error
    if not isinstance(fold, dict) or fold.get("schema") != _FOLD_SCHEMA:
        raise DashboardError("invalid_fold", f"Expected {_FOLD_SCHEMA} at {path}")
    return fold


def _finite_number(value: object) -> float | None:
    if type(value) not in (float, int):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _meter_value(value: object) -> float | None:
    if value is None:
        return None
    number = _finite_number(value)
    if number is None or number < 0:
        raise ValueError("meter value must be finite and nonnegative")
    return number


def _timestamp(value: str | None) -> datetime | None:
    if value is None:
        return None
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("meter timestamps must include a UTC offset")
    return result


def _forecast(
    readings: list[dict[str, Any]], *, limit: float | None, usage: float | None
) -> dict[str, Any]:
    """Estimate depletion using the last two timed readings in one reset window."""
    result: dict[str, Any] = {
        "source": "estimate",
        "exhausted_at": None,
        "reason": "no_budget",
    }
    if limit is None:
        return result
    result["reason"] = "unknown_usage"
    if usage is None:
        return result
    result["reason"] = "budget_reached"
    if usage >= limit:
        return result
    result["reason"] = "insufficient_history"
    if len(readings) < 2 or any(row["observed_at"] is None for row in readings):
        return result
    before, after = readings[-2:]
    elapsed = (after["observed_at"] - before["observed_at"]).total_seconds()
    growth = (
        after["value"]
        if after["temporality"] == "delta"
        else after["value"] - before["value"]
    )
    if elapsed <= 0 or growth <= 0:
        return result
    seconds = (limit - usage) * elapsed / growth
    try:
        exhausted_at = after["observed_at"] + timedelta(seconds=seconds)
    except OverflowError:
        result["reason"] = "out_of_range"
        return result
    if after["reset_at"] is not None and exhausted_at >= after["reset_at"]:
        result["reason"] = "resets_before_depletion"
        return result
    result.update(
        exhausted_at=exhausted_at.isoformat(),
        reason=None,
        evidence=[before["event_id"], after["event_id"]],
    )
    return result


def _meter_key(
    body: Mapping[str, Any], *, allow_any_period: bool = False
) -> tuple[str, str, str | None]:
    meter, unit, period = body["meter"], body["unit"], body["period"]
    if unit not in _METER_UNITS or not isinstance(meter, str):
        raise ValueError("invalid meter or unit")
    if not isinstance(period, str) and not (allow_any_period and period is None):
        raise ValueError("invalid meter period")
    return meter, unit, period


def _reading(event: dict[str, Any]) -> dict[str, Any]:
    body = event["body"]
    source = body["source"]
    if source not in _METER_SOURCES:
        raise ValueError(f"unsupported meter source {source!r}")
    # Meter v1 declares non-quota readings as increments and quota as a window gauge.
    default_temporality = "cumulative" if body["unit"] == "quota_percent" else "delta"
    temporality = body.get("temporality", default_temporality)
    if temporality not in ("delta", "cumulative"):
        raise ValueError(f"unsupported meter temporality {temporality!r}")
    return {
        "value": _meter_value(body["value"]),
        "source": source,
        "event_id": event["event_id"],
        "measurement_id": body["measurement_id"],
        "observed_at": _timestamp(body.get("observed_at")),
        "reset_at": _timestamp(body["reset_at"]),
        "temporality": temporality,
    }


def _meter_view(
    key: tuple[str, str, str | None, str, datetime | None],
    readings: list[dict[str, Any]],
    budget: dict[str, Any] | None,
) -> dict[str, Any]:
    meter, unit, period, source, reset_at = key
    by_measurement = {}
    for row in readings:
        identity = row["measurement_id"]
        if identity in by_measurement and any(
            prior != row[field]
            for field, prior in by_measurement[identity].items()
            if field != "event_id"
        ):
            raise ValueError(f"conflicting meter reading {identity}")
        by_measurement[identity] = row
    readings = list(by_measurement.values())
    timed = all(row["observed_at"] is not None for row in readings)
    if timed:
        readings.sort(key=lambda row: row["observed_at"])
    latest = readings[-1]
    limit = budget["limit"] if budget else None
    temporality = latest["temporality"]
    usage = None
    if all(
        row["temporality"] == temporality and row["value"] is not None
        for row in readings
    ):
        if temporality == "delta":
            usage = _finite_number(sum(row["value"] for row in readings))
        elif unit == "quota_percent":
            usage = max(row["value"] for row in readings)
        elif timed or len(readings) == 1:
            usage = latest["value"]
    return {
        "meter": meter,
        "unit": unit,
        "period": period,
        "source": source,
        "reset_at": reset_at.isoformat() if reset_at else None,
        "value": usage,
        "limit": limit,
        "budget_event_id": budget["event_id"] if budget else None,
        "evidence": [row["event_id"] for row in readings],
        "forecast": _forecast(readings, limit=limit, usage=usage),
    }


def _project_row(
    project: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, Any]:
    meter_readings: dict[
        tuple[str, str, str | None, str, datetime | None], list[dict[str, Any]]
    ] = defaultdict(list)
    budgets: dict[tuple[str, str, str | None, str], dict[str, Any]] = {}
    budget_evidence: dict[tuple[str, str, str | None, str], dict[str, Any]] = {}
    reports: set[str] = set()
    read_reports: set[str] = set()
    activity = None
    last_error = None
    best_result = None
    breach = None
    body = project["body"]
    status = body["status"]
    for event in events:
        kind = event["kind"]
        payload = event["body"]
        evidence = {"event_id": event["event_id"]}
        if kind == "hillclimb:route":
            activity = {
                **evidence,
                **{key: payload[key] for key in ("role", "provider", "model")},
            }
        elif kind == "hillclimb:error" and "code" in payload:
            last_error = {
                **evidence,
                **{
                    key: payload[key]
                    for key in ("code", "disposition", "effect_id", "transcript_digest")
                    if key in payload
                },
            }
        elif kind == "hillclimb:report":
            reports.add(payload["report_id"])
        elif kind in ("hillclimb:reply", "hillclimb:report_read"):
            # Replying proves somebody has read that report.
            read_reports.add(payload["report_id"])
        elif kind == "hillclimb:meter":
            row = _reading(event)
            meter_readings[
                (*_meter_key(payload), row["source"], row["reset_at"])
            ].append(row)
        elif kind in (
            "hillclimb:budget",
            "hillclimb:budget_threshold",
            "hillclimb:breach",
        ):
            scope = (
                "project" if kind == "hillclimb:budget_threshold" else payload["scope"]
            )
            if scope == "project":
                source = payload.get("source", "receipt")
                if source not in _METER_SOURCES:
                    raise ValueError(f"unsupported budget source {source!r}")
                key = (
                    *_meter_key(payload, allow_any_period=kind == "hillclimb:budget"),
                    source,
                )
                limit = _meter_value(payload["limit"])
                if limit is None:
                    raise ValueError("budget limit is missing")
                if kind == "hillclimb:budget":
                    if key not in budgets or limit < budgets[key]["limit"]:
                        budgets[key] = {**evidence, "limit": limit}
                else:
                    budget_evidence[key] = {**evidence, "limit": limit}
            if kind == "hillclimb:breach":
                breach = {
                    **evidence,
                    "scope": scope,
                    "action": payload["action"],
                    "observed": _meter_value(payload["observed"]),
                }
        elif kind == "hillclimb:champion":
            interval = payload.get("ci")
            if interval is not None and (
                not isinstance(interval, list) or len(interval) != 2
            ):
                raise ValueError("champion confidence interval needs two bounds")
            ci = [_finite_number(bound) for bound in interval] if interval else None
            if ci is not None and (None in ci or ci[0] > ci[1]):
                raise ValueError("invalid champion confidence interval")
            best_result = {
                **evidence,
                "score": _finite_number(payload.get("score")),
                "ci": ci,
            }
    if status == "active" and breach is not None:
        status = {"pause": "paused", "stop": "stopped"}[breach["action"]]

    meters = []
    matched_budgets = set()
    for key, readings in meter_readings.items():
        meter, unit, period, source, _ = key
        exact = (meter, unit, period, source)
        wildcard = (meter, unit, None, source)
        applied = [
            budgets[candidate]
            for candidate in (exact, wildcard)
            if candidate in budgets
        ]
        if applied:
            budget = min(applied, key=lambda rule: rule["limit"])
            matched_budgets.update((exact, wildcard))
        else:
            budget = budget_evidence.get(exact)
            matched_budgets.add(exact)
        meters.append(_meter_view(key, readings, budget))
    unobserved_caps = {**budget_evidence, **budgets}
    for meter_key in unobserved_caps.keys() - matched_budgets:
        meter, unit, period, source = meter_key
        budget = unobserved_caps[meter_key]
        meters.append(
            {
                "meter": meter,
                "unit": unit,
                "period": period,
                "source": source,
                "reset_at": None,
                "value": None,
                "limit": budget["limit"],
                "budget_event_id": budget["event_id"],
                "evidence": [],
                "forecast": _forecast([], limit=budget["limit"], usage=None),
            }
        )
    meters.sort(
        key=lambda row: (
            row["meter"],
            row["unit"],
            row["period"] or "",
            row["source"] or "",
            row["reset_at"] or "",
        )
    )
    return {
        "project_id": body["project_id"],
        "name": body["name"],
        "status": status,
        "event_id": project["event_id"],
        "best_result": best_result,
        "last_activity": activity,
        **({"last_error": last_error} if last_error is not None else {}),
        "unread_reports": len(reports - read_reports),
        "meters": meters,
        "last_breach": breach,
    }


def project_dashboard(fold: Mapping[str, Any]) -> dict[str, Any]:
    try:
        events = fold["extensions"]
        if not isinstance(events, list):
            raise TypeError("expected Glyph fold extensions")
        if fold.get("schema") != _FOLD_SCHEMA and (
            events or fold.get("watermark") != 0
        ):
            raise ValueError(f"expected {_FOLD_SCHEMA}")
        ordered = sorted(events, key=lambda event: (event["seq"], event["event_id"]))
        projects: dict[str, dict[str, Any]] = {}
        by_project: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for event in ordered:
            if not event["kind"].startswith("hillclimb:"):
                continue
            body = event["body"]
            if body.get("schema_version") != 1:
                raise ValueError(
                    f"unknown Hillclimb extension version for {event['kind']}"
                )
            project_id = body.get("project_id")
            if project_id is None:
                continue
            if event["kind"] == "hillclimb:project":
                projects[project_id] = event
            by_project[project_id].append(event)
        return {
            "schema": "hillclimb.dashboard.v1",
            "run_id": fold.get("run_id"),
            "watermark": fold["watermark"],
            "projects": [
                _project_row(projects[project_id], by_project[project_id])
                for project_id in sorted(projects)
            ],
        }
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise DashboardError(
            "invalid_fold", f"Invalid Glyph operator extension: {error}"
        ) from error


def load_dashboard(fold_path: Path) -> dict[str, Any]:
    return project_dashboard(read_fold(fold_path))


def _display(value: object) -> str:
    if value is None:
        return "unknown"
    # Operator-authored names must never be allowed to inject terminal controls.
    return "".join(
        char if char.isprintable() else repr(char)[1:-1] for char in str(value)
    )


def render_dashboard(snapshot: Mapping[str, Any]) -> str:
    lines = ["Projects"]
    if not snapshot["projects"]:
        lines.append("No projects")
    for project in snapshot["projects"]:
        lines.append("")
        lines.append(
            f"{_display(project['name'])} [{_display(project['status'])}]"
            f" · {project['unread_reports']} unread"
        )
        best = project["best_result"]
        if best is not None:
            lines.append(
                f"  Best  {_display(best['score'])} · CI {_display(best['ci'])}"
            )
        activity = project["last_activity"]
        if activity is not None:
            lines.append(
                f"  Last activity  {_display(activity['role'])}"
                f" · {_display(activity['provider'])}/{_display(activity['model'])}"
            )
        if (error := project.get("last_error")) is not None:
            lines.append(
                f"  Last error  {_display(error['code'])} · {_display(error['disposition'])}"
            )
        for meter in project["meters"]:
            line = (
                f"  {_display(meter['meter'])} · {_display(meter['period'] if meter['period'] is not None else 'all periods')}"
                f" · {_display(meter['source'])}"
                f"  {_display(meter['value'])} / {_display(meter['limit'])} {_display(meter['unit'])}"
            )
            if meter["reset_at"] is not None:
                line += f" · resets {meter['reset_at']}"
            forecast = meter["forecast"]
            if forecast["exhausted_at"] is not None:
                line += f" · estimated depletion {forecast['exhausted_at']}"
            lines.append(line)
    return "\n".join(lines)
