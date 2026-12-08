"""Project reports, steering replies, and decisions backed by the Glyph fold."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid5

__all__ = [
    "ReportError",
    "decision_due",
    "dispatch_reports",
    "feed",
    "render_feed",
    "reply_to_report",
    "resolve_expired_decisions",
    "verify_report",
]

_REPORT = "hillclimb:report"
_REPLY = "hillclimb:reply"
_REPORTER = "hillclimb:reporter_draft"
_METRIC_FIELDS = {
    "hillclimb:meter": ("value",),
    "hillclimb:breach": ("limit", "observed"),
    "hillclimb:budget_threshold": ("limit", "observed", "threshold_percent"),
    "hillclimb:champion": ("score",),
}
_TRIGGER_SUMMARIES = {
    "hillclimb:champion": "New champion",
    "hillclimb:stall": "Research stalled",
    "hillclimb:error": "Research encountered an error",
    "hillclimb:breach": "Budget limit reached",
    "hillclimb:budget_threshold": "Budget threshold reached",
    "hillclimb:decision_needed": "Decision needed",
}
_AppendRecord = Callable[..., UUID]
_Steer = Callable[[UUID, str, UUID], Mapping[str, Any]]
_Draft = Callable[
    [UUID, UUID | None, str, Sequence[Mapping[str, Any]]], Mapping[str, Any] | None
]


# A report cites Glyph events the fold no longer holds; the feed shows it without figures.
EVIDENCE_UNAVAILABLE = "report_evidence_unavailable"


class ReportError(ValueError):
    """Typed report failure at the headless command boundary."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


def _events(fold: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    events = fold.get("extensions")
    if not isinstance(events, list):
        raise ReportError(
            "invalid_report_fold", "Glyph fold is missing its extensions list"
        )
    return events


def _uuid(value: str, field: str) -> UUID:
    try:
        return UUID(value)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReportError("invalid_report_id", f"Invalid {field}: {value!r}") from exc


def _deadline(decision: Mapping[str, Any]) -> datetime:
    value = decision.get("deadline")
    action = decision.get("default_action")
    if not isinstance(value, str) or not isinstance(action, str) or not action.strip():
        raise ReportError(
            "invalid_report_decision", "A decision needs a deadline and default action"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ReportError(
            "invalid_report_decision", f"Invalid decision deadline: {value}"
        ) from exc
    if parsed.tzinfo is None:
        raise ReportError(
            "invalid_report_decision", "Decision deadline needs a timezone"
        )
    return parsed


def _measurements(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    body = event["body"]
    claims = []
    kind = event["kind"]
    fields = [(field, body.get(field)) for field in _METRIC_FIELDS.get(kind, ())]
    if kind == "hillclimb:champion" and body.get("ci") is not None:
        ci = body["ci"]
        if not isinstance(ci, list) or len(ci) != 2:
            raise ReportError(
                "invalid_report_measurement", "Champion CI requires two bounds"
            )
        fields.extend(zip(("ci_low", "ci_high"), ci, strict=True))
    for field, value in fields:
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ReportError(
                "invalid_report_measurement",
                f"Invalid {field} on Glyph event {event['event_id']}",
            )
        if kind == "hillclimb:champion":
            unit = "reward"
        else:
            unit = "percent" if field == "threshold_percent" else body.get("unit")
        if not isinstance(unit, str) or not unit:
            raise ReportError(
                "invalid_report_measurement",
                f"Missing unit on Glyph event {event['event_id']}",
            )
        claims.append(
            {
                "event_id": event["event_id"],
                "field": field,
                "value": value,
                "unit": unit,
                "source": body.get("source"),
                "period": body.get("period"),
            }
        )
    return claims


def _evidence_index(fold: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    index = {}
    for event in _events(fold):
        event_id = event["event_id"]
        if event_id in index:
            raise ReportError(
                "invalid_report_fold", f"Duplicate Glyph event {event_id}"
            )
        index[event_id] = event
    return index


def _verify_report(report: Mapping[str, Any], index: Mapping[str, Any]) -> None:
    summary = report.get("summary")
    evidence = report.get("evidence")
    if not isinstance(summary, str) or not summary.strip() or re.search(r"\d", summary):
        raise ReportError(
            "uncited_report_number", "Report prose must leave numbers to cited metrics"
        )
    if (
        not isinstance(evidence, list)
        or any(not isinstance(item, str) for item in evidence)
        or len(evidence) != len(set(evidence))
    ):
        raise ReportError(
            "invalid_report_evidence", "Report evidence must contain unique event IDs"
        )
    expected = []
    for event_id in evidence:
        source = index.get(event_id)
        if source is None:
            # The cited run's recording is gone (run directory moved, deleted or reused).
            raise ReportError(
                EVIDENCE_UNAVAILABLE, f"Cited project evidence {event_id} is unavailable"
            )
        if source["body"].get("project_id") != report.get("project_id"):
            raise ReportError(
                "invalid_report_evidence", f"Invalid project evidence {event_id}"
            )
        expected.extend(_measurements(source))
    metrics = report.get("metrics")
    if metrics is not None and (
        not isinstance(metrics, list)
        or any(
            not isinstance(metric, Mapping)
            or type(metric.get("value")) not in (int, float)
            for metric in metrics
        )
        or metrics != expected
    ):
        raise ReportError(
            "report_evidence_mismatch",
            f"Report {report.get('report_id')} metrics differ from their Glyph evidence",
        )
    reply_actions = report.get("reply_actions")
    if reply_actions is not None and reply_actions != [
        {"event_id": event_id, "action_taken": index[event_id]["body"]["action_taken"]}
        for event_id in evidence
        if index[event_id]["kind"] == _REPLY
    ]:
        raise ReportError(
            "report_evidence_mismatch", "Report reply actions differ from Glyph"
        )
    reporter_event = report.get("reporter_event_id")
    if reporter_event is not None:
        draft = index.get(reporter_event)
        if draft is None or draft["kind"] != _REPORTER:
            raise ReportError(
                "invalid_report_evidence", f"Missing reporter draft {reporter_event}"
            )
        body = draft["body"]
        if (
            body["project_id"] != report["project_id"]
            or body["report_id"] != report["report_id"]
            or body["citations"] != evidence
            or (body["state"] == "completed" and body["summary"] != summary)
        ):
            raise ReportError(
                "report_evidence_mismatch", "Report differs from its reporter receipt"
            )
    decision = report.get("decision")
    if decision is not None:
        _deadline(decision)
        if not any(
            index[event_id]["kind"] == "hillclimb:decision_needed"
            and index[event_id]["body"].get("decision") == decision
            for event_id in evidence
        ):
            raise ReportError(
                "report_evidence_mismatch", "Decision differs from Glyph evidence"
            )


def verify_report(report: Mapping[str, Any], fold: Mapping[str, Any]) -> None:
    """Refuse uncited or altered numeric claims before publishing or showing a report."""
    _verify_report(report, _evidence_index(fold))


def feed(
    fold: Mapping[str, Any], *, decisions_only: bool = False
) -> list[dict[str, Any]]:
    """Project reports across runs, with unanswered decisions first."""
    index = _evidence_index(fold)
    replies: dict[str, dict[str, Mapping[str, Any]]] = {}
    for event in sorted(index.values(), key=lambda row: row["seq"]):
        if event["kind"] == _REPLY:
            body = event["body"]
            candidates = replies.setdefault(body["report_id"], {})
            existing_reply = candidates.get(body["reply_id"])
            if existing_reply is None or body.get("action_taken"):
                candidates[body["reply_id"]] = {**body, "run_id": event["run_id"]}

    reports = []
    for event in index.values():
        if event["kind"] != _REPORT:
            continue
        body = event["body"]
        try:
            _verify_report(body, index)
        except ReportError as error:
            if error.code != EVIDENCE_UNAVAILABLE:
                raise
            # One run's missing recording must not hide every other report. The prose
            # carries no numbers; its figures are withheld because they cannot be checked.
            body = {**body, "metrics": [], "reply_actions": [],
                    "evidence_unavailable": EVIDENCE_UNAVAILABLE}
        report_replies = [
            reply
            for reply in replies.get(body["report_id"], {}).values()
            if reply["project_id"] == body["project_id"]
        ]
        pending = body.get("decision") is not None and not any(
            reply.get("action_taken") for reply in report_replies
        )
        if pending or not decisions_only:
            reports.append(
                {
                    **body,
                    "event_id": event["event_id"],
                    "run_id": event["run_id"],
                    "replies": report_replies,
                    "decision_pending": pending,
                    "reporter": (
                        index[body["reporter_event_id"]]["body"]
                        if body.get("reporter_event_id") in index
                        else None
                    ),
                }
            )
    reports.sort(key=lambda report: report["report_id"])
    reports.sort(key=lambda report: report.get("created_at", ""), reverse=True)
    reports.sort(
        key=lambda report: (
            not report["decision_pending"],
            _deadline(report["decision"])
            if report["decision_pending"]
            else datetime.max.replace(tzinfo=UTC),
        )
    )
    return reports


def render_feed(reports: Sequence[Mapping[str, Any]]) -> str:
    """Render the report feed with every structured figure and its Glyph link."""
    lines = []
    for report in reports:
        lines.append(f"{report['report_id']}  {report['summary']}")
        if (reporter := report.get("reporter")) is not None:
            lines.append(
                f"  Reporter {reporter['state']} [glyph:{report['reporter_event_id']}]"
            )
        if report.get("evidence_unavailable"):
            lines.append("  Evidence unavailable: its run recording is missing; figures withheld")
        if report.get("decision_pending"):
            decision = report["decision"]
            lines.append(
                f"  Decision by {decision['deadline']}: {decision['default_action']}"
            )
        for metric in report.get("metrics", ()):
            source = f" ({metric['source']})" if metric.get("source") else ""
            lines.append(
                f"  {metric['field']} {metric['value']} {metric['unit']}{source}"
                f" [glyph:{metric['event_id']}]"
            )
        for action in report.get("reply_actions", ()):
            lines.append(f"  {action['action_taken']} [glyph:{action['event_id']}]")
    return "\n".join(lines)


def reply_to_report(
    fold: Mapping[str, Any],
    report_id: UUID,
    text: str,
    *,
    send_steering: _Steer,
    append_record: _AppendRecord,
    operation_id: UUID,
    target_run_id: UUID | None = None,
) -> dict[str, Any]:
    """Use the native run's STEER operation and persist its confirmed action in Glyph."""
    message = text.strip()
    if not message or len(message.encode()) > 4096:
        raise ReportError(
            "invalid_report_reply", "Reply must contain 1 to 4096 UTF-8 bytes"
        )
    report = next(
        (item for item in feed(fold) if item["report_id"] == str(report_id)), None
    )
    if report is None:
        raise ReportError("report_not_found", f"Unknown report {report_id}")
    pending = False
    for existing in report["replies"]:
        if existing["reply_id"] == str(operation_id):
            if existing["message"] != message:
                raise ReportError(
                    "report_reply_conflict", f"Reply {operation_id} has different text"
                )
            if existing.get("action_taken"):
                return dict(existing)
            target_run_id = _uuid(existing["run_id"], "reply run ID")
            pending = True
        elif report.get("decision") is not None:
            code = (
                "report_decision_resolved"
                if existing.get("action_taken")
                else "report_decision_in_doubt"
            )
            raise ReportError(
                code, f"Decision {report_id} has reply {existing['reply_id']}"
            )
    run_id = _uuid(report["run_id"], "run ID")
    if run_id.int == 0:
        if target_run_id is None:
            raise ReportError(
                "report_run_unavailable", "The report project has no steerable run"
            )
        run_id = target_run_id
    elif target_run_id is not None and target_run_id != run_id:
        raise ReportError(
            "report_reply_conflict", "Reply target differs from the report's run"
        )
    record = {
        "kind": "reply",
        "project_id": report["project_id"],
        "report_id": str(report_id),
        "reply_id": str(operation_id),
        "message": message,
        "action_taken": None,
    }
    if not pending:
        append_record(record, operation_id=operation_id, run_id=run_id)
    receipt = send_steering(run_id, message, operation_id)
    sequence = receipt.get("resolution_seq")
    if type(sequence) is not int or sequence < 0:
        raise ReportError(
            "report_reply_refused", f"Run {run_id} did not apply steering: {receipt}"
        )
    # A Temper-path run takes the reply from its ledger at its next slot boundary and records
    # `hillclimb:reply_applied` then; a native run applies steering on receipt.
    action = (
        "Delivered to the run; applied at its next slot"
        if receipt.get("delivery") == "temper_reply_ledger"
        else "Applied as run steering"
    )
    applied = {**record, "action_taken": action}
    append_record(applied, operation_id=uuid5(operation_id, "applied"), run_id=run_id)
    return applied


def decision_due(report: Mapping[str, Any], *, now: datetime) -> bool:
    return bool(report.get("decision_pending")) and _deadline(report["decision"]) <= now


def resolve_expired_decisions(
    fold: Mapping[str, Any],
    *,
    now: datetime,
    run_id: UUID,
    send_steering: _Steer,
    append_record: _AppendRecord,
) -> list[dict[str, Any]]:
    """Apply overdue defaults through the same steering path and stable operation IDs."""
    resolved = []
    for report in feed(fold, decisions_only=True):
        if report["run_id"] != str(run_id) or not decision_due(report, now=now):
            continue
        report_id = _uuid(report["report_id"], "report ID")
        pending = next(iter(report["replies"]), None)
        message = (
            pending["message"]
            if pending is not None
            else report["decision"]["default_action"]
        )
        operation_id = (
            _uuid(pending["reply_id"], "reply ID")
            if pending is not None
            else uuid5(report_id, "decision-default")
        )
        resolved.append(
            reply_to_report(
                fold,
                report_id,
                message,
                send_steering=send_steering,
                append_record=append_record,
                operation_id=operation_id,
            )
        )
    return resolved


def dispatch_reports(
    fold: Mapping[str, Any],
    *,
    project_id: UUID,
    run_id: UUID | None,
    now: datetime,
    append_record: _AppendRecord,
    draft_summary: _Draft | None = None,
    report_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Emit event reports and one daily digest for a project on a native AR tick."""
    if now.tzinfo is None:
        raise ReportError("invalid_report_time", "Report dispatch requires a timezone")
    project = str(project_id)
    index = _evidence_index(fold)
    existing = feed(fold)
    emitted_report_ids = {report["report_id"] for report in existing}
    reported_replies = {
        ref
        for report in existing
        for ref in report["evidence"]
        if index[ref]["kind"] == _REPLY
    }
    previous_digest_evidence = {
        ref
        for report in existing
        if report.get("trigger") == "daily"
        for ref in report["evidence"]
    }
    sources = sorted(
        (
            event
            for event in index.values()
            if event["body"].get("project_id") == project
        ),
        key=lambda event: (event["producer_id"], event["seq"], event["event_id"]),
    )
    remaining_replies = [
        event
        for event in sources
        if event["kind"] == _REPLY
        and event["body"].get("action_taken")
        and event["event_id"] not in reported_replies
    ]
    now_utc = now.astimezone(UTC)
    digest_key = f"daily/{now_utc.date().isoformat()}"
    triggers = [
        (event["event_id"], event["kind"], [event], _uuid(event["run_id"], "run ID"))
        for event in sources
        if event["kind"] in _TRIGGER_SUMMARIES
        and (run_id is None or event["run_id"] == str(run_id))
    ]
    triggers.append(
        (
            digest_key,
            "daily",
            [
                event
                for event in sources
                if event["kind"] == "hillclimb:meter"
                and event["event_id"] not in previous_digest_evidence
            ],
            None,
        )
    )
    if remaining_replies:
        triggers.append((remaining_replies[0]["event_id"], "reply", [], None))
    reports = []
    for key, trigger, evidence, report_run in triggers:
        report_id = uuid5(project_id, key)
        if str(report_id) in emitted_report_ids:
            continue
        summary = _TRIGGER_SUMMARIES.get(
            trigger, "Daily digest" if trigger == "daily" else "Reply update"
        )
        decision = (
            evidence[0]["body"]["decision"]
            if trigger == "hillclimb:decision_needed"
            else None
        )
        actions = [
            {"event_id": e["event_id"], "action_taken": e["body"]["action_taken"]}
            for e in remaining_replies
        ]
        evidence = evidence + remaining_replies
        if trigger == "reply" and not evidence:
            continue
        draft = (
            draft_summary(report_id, report_run, summary, evidence)
            if draft_summary is not None
            else None
        )
        if draft is not None:
            if draft["body"]["state"] == "completed":
                summary = draft["body"]["summary"]
            index[draft["event_id"]] = draft
        record = {
            "kind": "report",
            "project_id": project,
            "report_id": str(report_id),
            "trigger": trigger,
            "created_at": now_utc.isoformat(),
            "summary": summary,
            "evidence": [event["event_id"] for event in evidence],
            "metrics": [
                metric for event in evidence for metric in _measurements(event)
            ],
            "decision": decision,
            "reply_actions": actions,
            "reporter_event_id": draft["event_id"] if draft is not None else None,
        }
        _verify_report(record, index)
        append_record(record, operation_id=report_id, run_id=report_run)
        reports.append(record)
        remaining_replies = []
        if report_limit is not None and len(reports) >= report_limit:
            break
    return reports
