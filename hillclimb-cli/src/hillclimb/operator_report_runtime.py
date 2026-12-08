"""Native AR observations and report scheduling over the operator Glyph journal."""

from __future__ import annotations

import fcntl
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from .autoresearch.temper_operator import OperatorReply
from .autoresearch.temper_replies import TemperReplyError, deliver
from .client import Client, Command, CommandOutcomeUnknown, HillclimbError, Run
from .operator_glyph import OperatorError, append_record, operator_root, read_fold
from .operator_projects import list_projects, show_project
from .operator_report_writer import FleetReportWriter
from .operator_reports import (
    ReportError,
    decision_due,
    dispatch_reports,
    feed,
    reply_to_report,
    resolve_expired_decisions,
)
from .operator_wiki import maintain_wiki_if_due
from .sdk._common import _allocate_socket

__all__ = [
    "TEMPER_TRANSITIONS",
    "NativeReportDispatch",
    "TemperReportDispatch",
    "dispatch_projects",
    "send_native_steering",
    "send_temper_steering",
    "steering_router",
    "submit_reply",
    "temper_run_directory",
]

# A Temper-path run (`plan_runner.run_plan_autoresearch`) journals its state machine
# here; a native-daemon run never writes it and owns a command socket instead.
TEMPER_TRANSITIONS = "temper_transitions.jsonl"
_TEMPER_RECEIPT = "receipt.json"
_TEMPER_EVENTS = "events.jsonl"


_LOGGER = logging.getLogger(__name__)


@contextmanager
def _project_report_lease(project_id: UUID) -> Iterator[bool]:
    directory = operator_root() / "report-locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{project_id}.lock").open("ab") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def _attach_run(run_id: UUID) -> Run:
    run = Run.locate(run_id)
    return Run(run_id, run.directory, _allocate_socket(run_id, attach=True))


def send_native_steering(
    run_id: UUID, text: str, operation_id: UUID
) -> Mapping[str, Any]:
    try:
        with Client(_attach_run(run_id)) as client:
            return client.command(Command.STEER, value=text, op_id=operation_id)
    except (CommandOutcomeUnknown, OSError) as error:
        raise OperatorError(
            "report_steering_in_doubt",
            f"Could not confirm steering on {run_id}. Retry with --op-id {operation_id}.",
            exit_code=75,
        ) from error
    except HillclimbError as error:
        raise OperatorError("report_steering_refused", str(error)) from error


def temper_run_directory(run: Run) -> Path | None:
    """The run directory when `run` is a Temper-path run: transitions, no native socket.

    Temper runs are found where `Run.locate` looks, so a caller that wants replies and
    reports for one runs `run_plan_autoresearch(output_dir=Run.locate(uuid).directory,
    run_id=str(uuid))`. Native daemon runs never write `temper_transitions.jsonl`.
    """
    if (run.directory / TEMPER_TRANSITIONS).is_file() and not Path(run.socket).exists():
        return run.directory
    return None


_TEMPER_TRANSITIONS = "temper_transitions.jsonl"
_TEMPER_TERMINAL_PHASES = frozenset({"completed", "cancelled", "failed"})


def _temper_terminal_phase(run_directory: Path) -> str | None:
    """The machine's terminal phase from the run's transition journal, if it reached one.

    A run killed with its process (gateway restart) never records one, so it stays
    steerable: the restarted gateway resumes it from its checkpoint.
    """
    path = run_directory / _TEMPER_TRANSITIONS
    if not path.is_file():
        return None
    phase = None
    with path.open("rb") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a torn final line
            if isinstance(row, dict) and isinstance(row.get("after_phase"), str):
                phase = row["after_phase"]
    return phase if phase in _TEMPER_TERMINAL_PHASES else None


def send_temper_steering(
    run_directory: Path, text: str, operation_id: UUID, *, report_id: UUID | None = None
) -> Mapping[str, Any]:
    """Deliver a reply into a Temper-path run's ledger; the run applies it at its next slot."""
    if (run_directory / _TEMPER_RECEIPT).exists():
        raise OperatorError(
            "report_steering_refused",
            f"Temper run at {run_directory} has finished and takes no more replies.",
        )
    phase = _temper_terminal_phase(run_directory)
    if phase is not None:
        # A crashed run ends its machine in `failed` without writing a receipt.
        raise OperatorError(
            "report_steering_refused",
            f"Temper run at {run_directory} ended {phase} and takes no more replies.",
        )
    try:
        delivery = deliver(
            run_directory,
            OperatorReply(
                str(operation_id), text, report_id=str(report_id) if report_id else None
            ),
        )
    except TemperReplyError as error:
        raise OperatorError(
            "report_steering_refused", f"{error.code}: {error}"
        ) from error
    except OSError as error:
        raise OperatorError(
            "report_steering_in_doubt",
            f"Could not confirm reply delivery to {run_directory}. "
            f"Retry with --op-id {operation_id}.",
            exit_code=75,
        ) from error
    return {"resolution_seq": delivery.seq, "delivery": "temper_reply_ledger"}


def steering_router(
    send_native: Callable[[UUID, str, UUID], Mapping[str, Any]],
    *,
    report_id: UUID | None = None,
    locate: Callable[[UUID], Run] | None = None,
) -> Callable[[UUID, str, UUID], Mapping[str, Any]]:
    """Wrap a native STEER sender: Temper-path runs get the reply ledger instead."""
    find = locate if locate is not None else _attach_run

    def send(run_id: UUID, text: str, operation_id: UUID) -> Mapping[str, Any]:
        directory = temper_run_directory(find(run_id))
        if directory is not None:
            return send_temper_steering(
                directory, text, operation_id, report_id=report_id
            )
        return send_native(run_id, text, operation_id)

    return send


def _steerable_run_ids(run_ids: list[str]) -> Iterator[UUID]:
    for value in sorted(run_ids, reverse=True):
        run_id = UUID(value)
        run = _attach_run(run_id)
        directory = temper_run_directory(run)
        if directory is not None:
            if not (directory / _TEMPER_RECEIPT).exists():
                yield run_id
            continue
        if not run.socket.is_socket():
            continue
        try:
            with Client(run, timeout=1.0) as client:
                status = client.status()
        except HillclimbError:
            # A stale socket has no current steering authority. Recheck next pass.
            continue
        if (
            status.get("run_id") == str(run_id)
            and status.get("status") in {"running", "paused"}
            and not status.get("frozen_policy")
        ):
            yield run_id


def submit_reply(
    report_id: UUID,
    text: str,
    *,
    operation_id: UUID,
    send_steering: Callable[[UUID, str, UUID], Mapping[str, Any]],
) -> dict[str, Any]:
    """Serialize project steering and resolve the latest report state under the lease."""
    report = next(
        (r for r in feed(read_fold()) if r["report_id"] == str(report_id)), None
    )
    if report is None:
        raise ReportError("report_not_found", f"Unknown report {report_id}")
    with _project_report_lease(UUID(report["project_id"])) as owned:
        if not owned:
            raise ReportError(
                "report_lease_busy", "Report dispatch is active. Retry this operation."
            )
        fold = read_fold()
        target_run = None
        if UUID(report["run_id"]).int == 0 and not any(
            reply["reply_id"] == str(operation_id) for reply in report["replies"]
        ):
            project = show_project(fold, UUID(report["project_id"]))
            target_run = next(_steerable_run_ids(project["run_ids"]), None)
        return reply_to_report(
            fold,
            report_id,
            text,
            send_steering=steering_router(send_steering, report_id=report_id),
            append_record=append_record,
            operation_id=operation_id,
            target_run_id=target_run,
        )


def dispatch_projects(*, project_id: UUID | None = None) -> dict[str, Any]:
    """Replay one scheduled pass across active and paused projects, including idle ones."""
    now = datetime.now(UTC)
    roster = read_fold(include_runs=False)
    projects = (
        [show_project(roster, project_id)]
        if project_id is not None
        else list_projects(roster)
    )
    reports = []
    deferred = []
    wiki = []
    for project in projects:
        if project["status"] == "archived":
            continue
        identifier = UUID(project["project_id"])
        with _project_report_lease(identifier) as owned:
            if not owned:
                deferred.append(
                    {"project_id": str(identifier), "code": "report_lease_busy"}
                )
                continue
            fold = read_fold()
            project = show_project(fold, identifier, local=True)
            if project["status"] == "archived":
                continue
            decision_runs = {
                item["run_id"]
                for item in feed(fold, decisions_only=True)
                if item["project_id"] == str(identifier) and decision_due(item, now=now)
            }
            live_runs = set(_steerable_run_ids(list(decision_runs)))
            for run_id in sorted(decision_runs):
                target = UUID(run_id)
                if target not in live_runs:
                    deferred.append(
                        {
                            "project_id": str(identifier),
                            "run_id": run_id,
                            "code": "report_run_unavailable",
                        }
                    )
                    continue
                try:
                    resolved = resolve_expired_decisions(
                        fold,
                        now=now,
                        run_id=target,
                        send_steering=steering_router(send_native_steering),
                        append_record=append_record,
                    )
                except OperatorError as error:
                    if error.code not in {
                        "report_steering_in_doubt",
                        "report_steering_refused",
                    }:
                        raise
                    deferred.append(
                        {
                            "project_id": str(identifier),
                            "run_id": run_id,
                            "code": error.code,
                        }
                    )
                else:
                    if resolved:
                        fold = read_fold()
            writer = FleetReportWriter(identifier, project["config"], fold)
            reports.extend(
                dispatch_reports(
                    fold,
                    project_id=identifier,
                    run_id=None,
                    now=now,
                    append_record=append_record,
                    draft_summary=writer if project["status"] == "active" else None,
                )
            )
        try:
            maintenance = maintain_wiki_if_due(identifier, fold, now=now)
        except OperatorError as error:
            wiki.append({"project_id": str(identifier), "status": "deferred", "code": error.code})
        except OSError as error:
            _LOGGER.warning("Wiki storage unavailable for project %s: %s", identifier, error)
            wiki.append({"project_id": str(identifier), "status": "deferred", "code": "wiki_io_failure"})
        else:
            if maintenance is not None:
                wiki.append({"project_id": str(identifier), **maintenance})
    result = {"reports": reports, "deferred": deferred}
    if wiki:
        result["wiki_maintenance"] = wiki
    return result


class NativeReportDispatch:
    def __init__(self, *, project_id: UUID, run_id: UUID, live: bool = False) -> None:
        self.project_id = project_id
        self.run_id = run_id
        self.live = live
        self._observed: set[UUID] = set()

    def _emit(self, kind: str, key: str, **fields: Any) -> None:
        operation_id = uuid5(self.run_id, f"report-source/{kind}/{key}")
        if operation_id in self._observed:
            return
        append_record(
            {"kind": kind, "project_id": str(self.project_id), **fields},
            operation_id=operation_id,
            run_id=self.run_id,
        )
        self._observed.add(operation_id)

    def _observe(self, status: Mapping[str, Any], client: Client) -> None:
        if status.get("daemon_error") is not None:
            self._emit("error", "native-run")
            return
        policy = status.get("frozen_policy")
        if isinstance(policy, str) and policy:
            operation_id = uuid5(self.run_id, f"report-source/champion/{policy}")
            if operation_id not in self._observed:
                visuals = client.visuals()
                score = next(
                    (
                        row["score"]
                        for row in visuals.get("candidates", {}).get("rows", [])
                        if row["candidate_id"] == policy
                    ),
                    None,
                )
                self._emit("champion", policy, policy_id=policy, score=score)

        cap = status.get("cap_micros")
        spent = status.get("spent_micros")
        if type(cap) is int and cap > 0 and type(spent) is int and spent >= 0:
            for threshold in (50, 80, 100):
                if spent * 100 >= cap * threshold:
                    self._emit(
                        "budget_threshold",
                        f"{cap}/{threshold}",
                        meter="native/run_spend",
                        unit="usd_micros",
                        limit=cap,
                        observed=spent,
                        threshold_percent=threshold,
                        source="receipt",
                        period="run",
                    )

        state = status.get("status")
        if state == "in_doubt":
            self._emit("stall", "in-doubt")

    def tick(self, status: Mapping[str, Any], client: Client) -> None:
        """Run one dispatch pass while the native owner has the command socket."""
        with _project_report_lease(self.project_id) as owned:
            if owned:
                self._tick(status, client)

    def _tick(self, status: Mapping[str, Any], client: Client) -> None:
        now = datetime.now(UTC)
        fold = read_fold()
        # Recovered runs may have reached a threshold before this process attached.
        # The first committed observation is the evidence for that crossing.
        for event in fold["extensions"]:
            body = event["body"]
            if event["run_id"] != str(self.run_id):
                continue
            key = {
                "hillclimb:stall": "report-source/stall/in-doubt",
                "hillclimb:error": "report-source/error/native-run",
            }.get(event["kind"])
            if key is not None:
                self._observed.add(uuid5(self.run_id, key))
            if event["kind"] == "hillclimb:champion":
                policy = body["policy_id"]
                self._observed.add(
                    uuid5(self.run_id, f"report-source/champion/{policy}")
                )
            if event["kind"] == "hillclimb:budget_threshold":
                key = f"{body['limit']}/{body['threshold_percent']}"
                self._observed.add(
                    uuid5(self.run_id, f"report-source/budget_threshold/{key}")
                )
        observed_before = len(self._observed)
        self._observe(status, client)
        if len(self._observed) != observed_before:
            fold = read_fold()
        if status.get("status") in {"running", "paused"} and not status.get(
            "frozen_policy"
        ):
            try:
                replies = resolve_expired_decisions(
                    fold,
                    now=now,
                    run_id=self.run_id,
                    send_steering=lambda _run, text, op: client.command(
                        Command.STEER, value=text, op_id=op
                    ),
                    append_record=append_record,
                )
            except HillclimbError as error:
                _LOGGER.warning(
                    "Decision steering unresolved; persisted operation will retry: %s",
                    error,
                )
                fold = read_fold()
            else:
                if replies:
                    fold = read_fold()
        writer = None
        if self.live:
            project = show_project(fold, self.project_id, local=True)
            if project["status"] == "active":
                writer = FleetReportWriter(self.project_id, project["config"], fold)
        dispatch_reports(
            fold,
            project_id=self.project_id,
            run_id=self.run_id,
            now=now,
            append_record=append_record,
            draft_summary=writer,
            report_limit=1
            if writer is not None and writer.roster is not None
            else None,
        )


class TemperReportDispatch:
    """Reports for a Temper-path run, pulled from its `events.jsonl` instead of native status.

    Each `tick` reads complete event lines past a byte cursor, records report sources in
    Glyph under the same operation IDs as `NativeReportDispatch` (so a recovered process
    never repeats one), resolves overdue decisions through the run's reply ledger, and
    dispatches verified reports with `FleetReportWriter` when `live`.
    """

    def __init__(
        self,
        *,
        project_id: UUID,
        run_id: UUID,
        run_directory: Path,
        live: bool = False,
        append_record: Callable[..., UUID] = append_record,
        read_fold: Callable[[], Mapping[str, Any]] = read_fold,
        lease: Callable[[UUID], AbstractContextManager[bool]] = _project_report_lease,
    ) -> None:
        self.project_id = project_id
        self.run_id = run_id
        self.run_directory = Path(run_directory)
        self.live = live
        self._append_record = append_record
        self._read_fold = read_fold
        self._lease = lease
        self._cursor = 0
        self._observed: set[UUID] = set()

    def _emit(self, kind: str, key: str, **fields: Any) -> None:
        operation_id = uuid5(self.run_id, f"report-source/{kind}/{key}")
        if operation_id in self._observed:
            return
        self._append_record(
            {"kind": kind, "project_id": str(self.project_id), **fields},
            operation_id=operation_id,
            run_id=self.run_id,
        )
        self._observed.add(operation_id)

    def _new_events(self) -> list[Mapping[str, Any]]:
        path = self.run_directory / _TEMPER_EVENTS
        if not path.exists():
            return []
        with path.open("rb") as handle:
            handle.seek(self._cursor)
            chunk = handle.read()
        end = chunk.rfind(b"\n") + 1  # a partial final line waits for the next tick
        events = []
        for line in chunk[:end].splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError as error:
                raise ReportError(
                    "invalid_temper_events", f"{path} has a malformed event line"
                ) from error
            if not isinstance(event, dict) or not isinstance(event.get("kind"), str):
                raise ReportError(
                    "invalid_temper_events", f"{path} has an event without a kind"
                )
            events.append(event)
        self._cursor += end
        return events

    def _observe(self, event: Mapping[str, Any]) -> None:
        kind = event["kind"]
        if kind == "champion_promoted":
            policy = event.get("policy_id")
            score = event.get("val_score")
            if isinstance(policy, str) and policy:
                self._emit(
                    "champion",
                    policy,
                    policy_id=policy,
                    score=score if type(score) in (int, float) else None,
                )
        elif kind == "lane_failed":
            self._emit("error", "temper-run")

    def _recover_observed(self, fold: Mapping[str, Any]) -> None:
        for event in fold["extensions"]:
            if event["run_id"] != str(self.run_id):
                continue
            if event["kind"] == "hillclimb:error":
                self._observed.add(uuid5(self.run_id, "report-source/error/temper-run"))
            elif event["kind"] == "hillclimb:champion":
                policy = event["body"]["policy_id"]
                self._observed.add(
                    uuid5(self.run_id, f"report-source/champion/{policy}")
                )

    def tick(self, *, now: datetime | None = None) -> list[dict[str, Any]]:
        """One pull pass; returns the reports it emitted (none when another owner holds the lease)."""
        with self._lease(self.project_id) as owned:
            if not owned:
                return []
            return self._tick(now or datetime.now(UTC))

    def _tick(self, now: datetime) -> list[dict[str, Any]]:
        fold = self._read_fold()
        self._recover_observed(fold)
        observed_before = len(self._observed)
        for event in self._new_events():
            self._observe(event)
        if len(self._observed) != observed_before:
            fold = self._read_fold()
        if not (self.run_directory / _TEMPER_RECEIPT).exists():
            directory = self.run_directory
            replies = resolve_expired_decisions(
                fold,
                now=now,
                run_id=self.run_id,
                send_steering=lambda _run, text, op: send_temper_steering(
                    directory, text, op
                ),
                append_record=self._append_record,
            )
            if replies:
                fold = self._read_fold()
        writer = None
        if self.live:
            project = show_project(fold, self.project_id, local=True)
            if project["status"] == "active":
                writer = FleetReportWriter(self.project_id, project["config"], fold)
        return dispatch_reports(
            fold,
            project_id=self.project_id,
            run_id=self.run_id,
            now=now,
            append_record=self._append_record,
            draft_summary=writer,
            report_limit=1
            if writer is not None and writer.roster is not None
            else None,
        )
