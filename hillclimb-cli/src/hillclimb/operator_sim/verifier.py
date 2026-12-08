"""Independent verifier for the three-project operator scenario.

It reads the raw records itself — each run's `receipt.json`, `events.jsonl`,
`temper_transitions.jsonl`, `glyph_temper.ndjson`, `operator_replies.jsonl` and the
operator store rows — and never the projections under test. It then serves the
localhost dashboard on a free port (closed in `finally`) and joins its JSON rows to
those records by exact run UUID, lane/step and transition/event seq.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

from ..operator_web import DashboardServer, DashboardSources
from .contract import Check, Outcome, OutcomeCause, Plant, Scenario
from .driver import PROJECT_A_CAP_USD, DriverRecord, SimDriverError, SimProject, drive

__all__ = ["run_scenario", "verify"]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _get(base: str, path: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


class _Runs:
    def __init__(self, project: SimProject) -> None:
        self.project = project
        self.events = _jsonl(project.run_dir / "events.jsonl")
        self.transitions = _jsonl(project.run_dir / "temper_transitions.jsonl")
        self.glyph = _jsonl(project.run_dir / "glyph_temper.ndjson")
        self.replies = _jsonl(project.run_dir / "operator_replies.jsonl")
        receipt = project.run_dir / "receipt.json"
        self.receipt = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else None

    def kinds(self, kind: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event.get("kind") == kind]


def _plant_checks(record: DriverRecord, runs: dict[str, _Runs]) -> list[Check]:
    """Did each planted fault leave its evidence? A missing one makes the run invalid."""
    plants = record.scenario.plants
    checks = []
    if Plant.BUDGET_CAP in plants:
        checks.append(Check("plant:budget_cap", bool(runs["A"].kinds("operator_paused"))))
    if Plant.REPLY in plants:
        checks.append(Check("plant:reply", any(r.get("record") == "delivered" for r in runs["B"].replies)))
    if Plant.RESTART in plants:
        checks.append(Check("plant:restart", bool(runs["C"].kinds("run_resumed"))))
    return checks


def _meters(rows: list[dict[str, Any]], project: UUID) -> list[dict[str, Any]]:
    return [r for r in rows if r["kind"] == "hillclimb:meter" and r["body"]["project_id"] == str(project)
            and r["body"]["meter"] == "temper:spend"]


def _oracle_checks(record: DriverRecord, runs: dict[str, _Runs]) -> list[Check]:
    rows = record.store.rows()
    checks: list[Check] = []
    bindings = {r["run_id"]: r["body"]["project_id"] for r in rows if r["kind"] == "hillclimb:project_run"}
    projects = {r["body"]["project_id"] for r in rows if r["kind"] == "hillclimb:project"}
    checks.append(Check("store:three_projects_one_store", len(projects) == 3 and all(
        bindings.get(str(p.run_uuid)) == str(p.project_id) for p in record.projects.values()), str(bindings)))
    keys = [(r["producer"], r["record_key"]) for r in rows]
    checks.append(Check("store:no_duplicate_rows", len(keys) == len(set(keys))))
    for label, run in runs.items():
        seqs = [e["seq"] for e in run.events]
        checks.append(Check(f"{label}:event_seq_unique_monotonic", seqs == sorted(set(seqs))))
        ids = [g["event_id"] for g in run.glyph]
        checks.append(Check(f"{label}:glyph_ids_unique", len(ids) == len(set(ids))))
        finished = {g["subject"] for g in run.glyph if g["kind"] == "finish"}
        open_attempts = [g["body"].get("effect_id") for g in run.glyph
                         if g["kind"] == "attempt" and g["subject"] not in finished]
        checks.append(Check(f"{label}:every_attempt_finishes", not open_attempts, str(open_attempts)))
        checks.append(Check(f"{label}:ended", run.receipt is not None, str(record.projects[label].status)))
    plants = record.scenario.plants
    a, b, c = runs["A"], runs["B"], runs["C"]
    if Plant.BUDGET_CAP in plants:
        spend = _meters(rows, record.projects["A"].project_id)
        totals, running = [], 0.0
        for row in spend:
            running += row["body"]["value"]
            totals.append(running)
        approaching = any(0 < t < PROJECT_A_CAP_USD for t in totals)
        checks.append(Check("A:approached_cap", approaching and totals[-1] >= PROJECT_A_CAP_USD, str(totals)))
        pause = a.kinds("operator_paused")
        checks.append(Check("A:paused_on_budget", len(pause) == 1 and pause[0].get("reason") == "spend_budget_reached"
                            and pause[0].get("detail", {}).get("scope") == "project"))
        settled_after = [e for e in a.kinds("settled") if e["seq"] > pause[0]["seq"]] if pause else []
        checks.append(Check("A:no_slot_after_pause", not settled_after))
        glyph_pause = [g for g in a.glyph if g["kind"] == "hillclimb:operator_control"
                       and g["body"].get("state") == "paused"]
        checks.append(Check("A:pause_in_glyph", len(glyph_pause) == 1 and pause != []
                            and glyph_pause[0]["body"]["source_event_seq"] == pause[0]["seq"]))
        breach = [r for r in rows if r["kind"] == "hillclimb:breach"]
        checks.append(Check("A:breach_recorded_once", len(breach) == 1 and breach[0]["body"]["project_id"]
                            == str(record.projects["A"].project_id)))
        cap_commit = breach[0]["commit"] if breach else None
        later = {r["body"]["project_id"] for r in rows if r["kind"] == "hillclimb:meter"
                 and cap_commit is not None and r["commit"] > cap_commit}
        checks.append(Check("BC:continued_after_A_paused", {str(record.projects["B"].project_id),
                            str(record.projects["C"].project_id)} <= later, str(sorted(later))))
    if Plant.REPLY in plants:
        op = record.reply_operation_id
        reports = [r for r in rows if r["kind"] == "hillclimb:report"
                   and r["body"].get("report_id") == record.report_id]
        checks.append(Check("B:report_exists", len(reports) == 1 and reports[0]["body"]["project_id"]
                            == str(record.projects["B"].project_id)))
        delivered = [r for r in b.replies if r.get("record") == "delivered" and r.get("operation_id") == op]
        applied_ledger = [r for r in b.replies if r.get("record") == "applied" and r.get("operation_id") == op]
        applied = [e for e in b.kinds("reply_applied") if e.get("operation_id") == op]
        glyph = [g for g in b.glyph if g["kind"] == "hillclimb:reply_applied" and g["body"]["operation_id"] == op]
        checks.append(Check("B:reply_delivered_once", len(delivered) == 1
                            and delivered[0].get("report_id") == record.report_id))
        checks.append(Check("B:reply_applied_once", len(applied) == 1 and len(applied_ledger) == 1
                            and applied[0].get("report_id") == record.report_id))
        checks.append(Check("B:reply_applied_in_glyph", len(glyph) == 1 and applied != []
                            and glyph[0]["body"]["step"] == applied[0]["step"]))
    if Plant.RESTART in plants:
        checks.append(Check("C:resumed_once", len(c.kinds("run_resumed")) == 1
                            and record.projects["C"].crashed_once))
        spend = _meters(rows, record.projects["C"].project_id)
        ids = [r["body"]["measurement_id"] for r in spend]
        checks.append(Check("C:no_duplicate_meter", len(ids) == len(set(ids))))
        settled = [(e["step"], e.get("slot_tag")) for e in c.kinds("settled")]
        checks.append(Check("C:no_duplicate_settle", len(settled) == len(set(settled)), str(settled)))
    return checks


def _dashboard_checks(record: DriverRecord, runs: dict[str, _Runs]) -> list[Check]:
    directories = {str(p.run_uuid): p.run_dir for p in record.projects.values()}

    def locate(run_id: UUID, recorded: Path | None) -> Path:
        return recorded if recorded is not None else directories.get(str(run_id), record.root / "missing")

    server = DashboardServer(DashboardSources(load_fold=record.store.fold, locate_run=locate))
    checks: list[Check] = []
    try:
        server.start()
        status, document = _get(server.url, "/api/projects")
        checks.append(Check("dash:projects_ok", status == 200, str(status)))
        rows = {p["project_id"]: p for p in document.get("projects", [])}
        for label, run in runs.items():
            project = record.projects[label]
            row = rows.get(str(project.project_id), {})
            dash_runs = [r for r in row.get("runs", []) if r["run_id"] == str(project.run_uuid)]
            checks.append(Check(f"dash:{label}:run_row_joined", len(dash_runs) == 1
                                and dash_runs[0].get("directory") == str(project.run_dir)))
            status, view = _get(server.url, f"/api/runs/{project.run_uuid}")
            if status != 200:
                checks.append(Check(f"dash:{label}:run_view", False, f"{status} {view.get('code')}"))
                continue
            by_seq = {t["seq"]: t for t in run.transitions}
            lane_ok = all(
                any(i.get("kind") == "dispatch_lane" and i.get("lane_id") == lane["lane_id"]
                    and i.get("step_num") == lane["step"] for i in by_seq.get(lane["dispatched_seq"], {}).get("intents", ()))
                for lane in view["lanes"]
            )
            checks.append(Check(f"dash:{label}:lanes_join_transitions", lane_ok and bool(view["lanes"])))
            last = run.transitions[-1] if run.transitions else {}
            checks.append(Check(f"dash:{label}:machine_cursor", view["machine"].get("seq") == last.get("seq")
                                and view["machine"].get("transitions") == len(run.transitions)
                                and view["machine"].get("phase") == last.get("after_phase")))
            replies = {(e["seq"], e.get("operation_id")) for e in run.kinds("reply_applied")}
            checks.append(Check(f"dash:{label}:replies_join_events",
                                {(r["seq"], r["operation_id"]) for r in view["replies_applied"]} == replies))
            pauses = {e["seq"] for e in run.kinds("operator_paused")}
            checks.append(Check(f"dash:{label}:pauses_join_events",
                                {p["seq"] for p in view["operator_pauses"] if p["action"] == "paused"} == pauses))
    finally:
        server.close()
    return checks


def verify(record: DriverRecord) -> Outcome:
    runs = {label: _Runs(project) for label, project in record.projects.items()}
    scenario_id = record.scenario.scenario_id
    plant_checks = _plant_checks(record, runs)
    if not all(check.ok for check in plant_checks):
        return Outcome(scenario_id, ended=True, valid=False, scored=False, passed=False,
                       cause=OutcomeCause.UNLANDED_PLANT, checks=plant_checks)
    checks = plant_checks + _oracle_checks(record, runs) + _dashboard_checks(record, runs)
    passed = all(check.ok for check in checks)
    return Outcome(scenario_id, ended=True, valid=True, scored=True, passed=passed,
                   cause=OutcomeCause.NONE if passed else OutcomeCause.PRODUCT, checks=checks)


def run_scenario(scenario: Scenario, root: Path, *, suppress: frozenset[Plant] = frozenset(),
                 driver: Callable[..., DriverRecord] = drive) -> Outcome:
    """Drive, then verify. A simulator failure is a driver outcome, never a product one."""
    try:
        record = driver(scenario, root, suppress=suppress)
    except SimDriverError as error:
        return Outcome(scenario.scenario_id, ended=False, valid=False, scored=False, passed=False,
                       cause=OutcomeCause.DRIVER, error=str(error))
    return verify(record)
