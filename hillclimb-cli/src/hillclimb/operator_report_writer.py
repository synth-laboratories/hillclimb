"""Draft evidence-bound report prose through the configured S1 provider fleet."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID, uuid5

from .autoresearch.role_roster import OperatorRole, RoleModelRoster, RoleRosterError
from .client import HillclimbError
from .operator_glyph import OperatorError, append_record, operator_root
from .operator_reports import ReportError
from .operator_spend import compile_spend_policy
from .provider_fleet import ProviderRoute, QuotaWindow, respond
from .provider_policy import ProviderNotApproved
from .subscription import SubscriptionError

__all__ = ["FleetReportWriter"]

_DRAFT = "hillclimb:reporter_draft"
_USD_METER = "reporter/usd"
_TIMEOUT_SECONDS = 12
_NUMERIC_PROSE = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|"
    r"half|quarter|double|triple|percent)\b",
    re.IGNORECASE,
)


def _validate_summary(text: str, citations: list[str]) -> str:
    try:
        document = json.loads(text)
    except ValueError as error:
        raise ReportError(
            "reporter_output_invalid", "Reporter returned malformed JSON"
        ) from error
    if not isinstance(document, dict) or document.keys() != {"summary", "citations"}:
        raise ReportError(
            "reporter_output_invalid", "Reporter must return summary and citations"
        )
    summary = document["summary"]
    if (
        not isinstance(summary, str)
        or not 0 < len(summary.strip()) <= 500
        or not summary.isprintable()
        or _NUMERIC_PROSE.search(summary)
        or document["citations"] != citations
    ):
        raise ReportError(
            "reporter_output_invalid",
            "Reporter prose or citations conflicted with the source constraints",
        )
    return summary.strip()


class FleetReportWriter:
    """Persist reporter attempts and receipts beside the report in the same Glyph authority."""

    def __init__(
        self, project_id: UUID, config: Mapping[str, Any], fold: Mapping[str, Any]
    ) -> None:
        self.project_id = project_id
        self.events = list(fold["extensions"])
        self.roster = None
        ar = config.get("autoresearch", {})
        if not isinstance(ar, Mapping):
            raise ReportError(
                "reporter_config_invalid", "Project autoresearch config must be a table"
            )
        if "role_models" in ar:
            try:
                self.roster = RoleModelRoster.from_mapping(ar["role_models"])
            except ProviderNotApproved as error:
                raise ReportError(error.code, str(error)) from error
            except RoleRosterError as error:
                raise ReportError("reporter_config_invalid", str(error)) from error
        self.project_dir = operator_root() / "projects" / str(project_id)
        self.spend_policy = None
        if self.roster is not None:
            try:
                self.spend_policy = compile_spend_policy(operator_root(), project_id)
            except HillclimbError as error:
                code, _, message = str(error).partition(": ")
                if code == "spend_budget_store_unavailable":
                    raise OperatorError(code, message, exit_code=75) from error
                if code == "spend_budget_config_invalid":
                    raise ReportError(code, message) from error
                raise

    def _drafts(self, report_id: UUID) -> list[Mapping[str, Any]]:
        return sorted(
            (
                event
                for event in self.events
                if event["kind"] == _DRAFT
                and event["body"]["report_id"] == str(report_id)
            ),
            key=lambda event: event["seq"],
        )

    def _budget_reached(self) -> bool:
        if self.spend_policy is None:
            return False
        for rule in self.spend_policy["rules"]:
            if (
                rule["unit"] != "usd"
                or rule["meter"] != _USD_METER
                or rule["source"] != "receipt"
            ):
                continue
            relevant = [
                event["body"]["value"]
                for event in self.events
                if event["kind"] == "hillclimb:meter"
                and event["body"]["meter"] == _USD_METER
                and event["body"]["source"] == "receipt"
                and (
                    rule["period"] is None or event["body"]["period"] == rule["period"]
                )
                and (
                    rule["project_id"] is None
                    or event["body"]["project_id"] == rule["project_id"]
                )
            ]
            if (
                any(value is None for value in relevant)
                or sum(relevant) >= rule["limit"]
            ):
                return True
        return False

    def _quota(self) -> dict[str, list[QuotaWindow]]:
        windows: dict[str, list[QuotaWindow]] = {}
        for event in self.events:
            row = event["body"]
            if (
                event["kind"] != "hillclimb:meter"
                or row["unit"] != "quota_percent"
                or row["source"] != "receipt"
                or row.get("value") is None
                or row.get("reset_at") is None
            ):
                continue
            reset = datetime.fromisoformat(row["reset_at"])
            if reset.tzinfo is None:
                raise ReportError(
                    "invalid_report_measurement", "Quota reset has no timezone"
                )
            provider = row["meter"].partition("/")[0]
            windows.setdefault(provider, []).append(
                QuotaWindow(row["value"], int(reset.timestamp()))
            )
        return windows

    def _write(
        self, run_id: UUID | None, operation_id: UUID, body: dict[str, Any]
    ) -> Mapping[str, Any]:
        event_id = append_record(
            {"kind": "reporter_draft", **body}, operation_id=operation_id, run_id=run_id
        )
        envelope = {"kind": _DRAFT, "event_id": str(event_id), "body": body}
        return envelope

    def _record_usage(
        self, report_id: UUID, run_id: UUID | None, body: Mapping[str, Any]
    ) -> None:
        if body["provider"] is None and body["state"] not in {
            "in_doubt",
            "provider_deadline_exceeded",
            "provider_response_invalid",
        }:
            return
        route_id = uuid5(report_id, "reporter-route")
        if body["provider"] is not None:
            append_record(
                {
                    "kind": "route",
                    "project_id": str(self.project_id),
                    "call_id": str(route_id),
                    "provider": body["provider"],
                    "model": body["model"],
                    "role": "reporter",
                },
                operation_id=route_id,
                run_id=run_id,
            )
        measurement_id = uuid5(report_id, "reporter-charge")
        charge = body["charge_micros"]
        meter = {
            "kind": "meter",
            "project_id": str(self.project_id),
            "measurement_id": str(measurement_id),
            "meter": _USD_METER,
            "value": charge / 1_000_000 if charge is not None else None,
            "source": "receipt",
            "unit": "usd",
            "period": "lifetime",
            "reset_at": None,
        }
        event_id = str(append_record(meter, operation_id=measurement_id, run_id=run_id))
        if not any(event["event_id"] == event_id for event in self.events):
            self.events.append(
                {"kind": "hillclimb:meter", "event_id": event_id, "body": meter}
            )

    def __call__(
        self,
        report_id: UUID,
        run_id: UUID | None,
        heading: str,
        evidence: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any] | None:
        if self.roster is None:
            return None
        citations = [event["event_id"] for event in evidence]
        prior = self._drafts(report_id)
        claim_id = uuid5(report_id, "reporter-claim")
        settle_id = uuid5(report_id, "reporter-settle")
        body = {
            "project_id": str(self.project_id),
            "report_id": str(report_id),
            "citations": citations,
            "state": "claimed",
            "summary": None,
            "provider": None,
            "model": None,
            "charge_micros": None,
        }
        if prior:
            last = prior[-1]
            previous = last["body"]
            if previous["citations"] != citations:
                if previous["state"] != "claimed":
                    self._record_usage(report_id, run_id, previous)
                revision_id = uuid5(
                    report_id, f"reporter-source-change/{','.join(citations)}"
                )
                return self._write(
                    run_id, revision_id, {**body, "state": "stale_source"}
                )
            if previous["state"] != "claimed":
                self._record_usage(report_id, run_id, previous)
                return last
            body["state"] = "in_doubt"
            receipt = self._write(run_id, settle_id, body)
            self._record_usage(report_id, run_id, body)
            return receipt
        if self._budget_reached():
            return self._write(run_id, settle_id, {**body, "state": "budget_reached"})
        quota = self._quota()
        routes = tuple(
            ProviderRoute(route.provider, route.model)
            for route in self.roster.routes_for(OperatorRole.REPORTER)
        )
        source_facts = [
            {"event_id": event["event_id"], "kind": event["kind"]} for event in evidence
        ]
        prompt = (
            "Write a concise Hillclimb project report in plain language. Use only the event kinds "
            "below and the heading. Do not make numerical claims, include numbers or infer outcomes. "
            'Return one JSON object with keys "summary" and "citations". Copy the source event IDs '
            "into citations in the input order.\n"
            + json.dumps({"heading": heading, "source_facts": source_facts})
        )
        self._write(run_id, claim_id, body)
        try:
            answer = asyncio.run(
                respond(
                    routes,
                    prompt,
                    timeout_seconds=_TIMEOUT_SECONDS,
                    work_dir=self.project_dir,
                    quota=quota,
                    quota_used_percent_limit=self.roster.quota_used_percent_limit,
                    metered_fallback=self.roster.metered_fallback,
                )
            )
        except SubscriptionError as error:
            body["state"] = error.code
            receipt = self._write(run_id, settle_id, body)
            self._record_usage(report_id, run_id, body)
            return receipt
        body.update(
            provider=answer["provider"],
            model=answer["model"],
            charge_micros=answer["charge_micros"],
        )
        try:
            body.update(
                summary=_validate_summary(answer["text"], citations), state="completed"
            )
        except ReportError as error:
            body["state"] = error.code
        receipt = self._write(run_id, settle_id, body)
        self._record_usage(report_id, run_id, body)
        return receipt
