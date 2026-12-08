"""Multi-run local supervisor (`RunManager`) bridging synth-v1 HTTP to Hillclimb runtime."""

from __future__ import annotations

import asyncio
import fcntl
from importlib.util import find_spec
import json
import logging
import re
import os
from pathlib import Path
import sqlite3
import threading
import time
from collections.abc import AsyncGenerator, Mapping
from typing import Any

from ..autoresearch.temper_checkpoint import CHECKPOINT_FILE
from ..research_work import BOARD_NAME, RESEARCH_EVENT, ResearchBoard, snapshot_view
from ..autoresearch.sandboxes.docker_sb import recover_docker_leases
from ..client import Client, HillclimbError
from ..launcher import OptimizerType, ReleaseAlgorithmRefusal, algorithm_version, require_shipped_algorithm
from ..objectives import parse_objective_declaration
from ..request import (
    DEFAULT_SANDBOX_BACKENDS,
    RUN_REQUEST_SCHEMA_V2,
    ExecutionMode,
    RequestRefusalError,
    ResolvedRunPlan,
    RunRequest,
    TargetKind,
    plan_run,
    run_request_from_mapping,
)
from ..sdk.campaign import Campaign
from .catalog import (
    DEFAULT_LOCAL_PROFILE,
    build_launch_choices_payload,
    optimizer_type_for_name,
)
from .executor import (
    LiveRun,
    SwarmsServerConfig,
    execute_run_worker,
    parse_last_event_seq,
    parse_positive_usd,
    resolve_plan,
    validate_launch_body,
)
from .limit_watchdog import LimitWatchdog, enforce_run_limits, stop_run_for_limit
from .checkpoint_artifacts import project_research_evidence
from .store import SwarmsStore
from .temper_boxes_store import TemperBoxFiring, TemperBoxStore
from .temper_evaluator import TemperBoxEvaluationResult, evaluate_run_temper_boxes
from ..temper_boxes import WakeAgentIntent
from .wire import (
    LOCAL_PROVIDER,
    SwarmsHttpError,
    build_control_receipt,
    build_run_event,
    build_run_labels,
    build_run_limits,
    build_run_message,
    build_run_milestone,
    build_run_snapshot,
    build_run_wait,
    new_uuid7,
    new_wire_id,
    request_body_hash,
    utc_now_ms,
    utc_now_rfc3339,
    validate_wire_id,
)

__all__ = ["RunManager", "SwarmsServerConfig"]


_LOGGER = logging.getLogger(__name__)


def _sse_event_json(row: Mapping[str, Any]) -> str:
    event = build_run_event(row)
    serialized = json.dumps(event, separators=(",", ":"), allow_nan=False)
    if row["kind"] == RESEARCH_EVENT and len(serialized) >= 64_000:
        payload = event["payload"]
        event["payload"] = {
            "schema_version": payload["schema_version"],
            "revision": payload["revision"],
            "refresh_snapshot": True,
        }
        return json.dumps(event, separators=(",", ":"), allow_nan=False)
    return serialized


class RunManager:
    """Supervises concurrent local Hillclimb runs with durable SQLite state and SSE wakeups."""

    def __init__(
        self,
        config: SwarmsServerConfig,
        *,
        box_store: TemperBoxStore | None = None,
    ) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._temper_eval_lock = threading.RLock()
        self._evaluating_temper_runs: set[str] = set()
        self._live: dict[str, LiveRun] = {}
        self._subscribers: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
        self._owner_id = str(new_uuid7())
        self._shutting_down = False
        self._owns_box_store = box_store is None
        state_dir = config.state_dir.expanduser().resolve()
        state_dir.mkdir(parents=True, exist_ok=True)
        self._state_lock = (state_dir / "serve.lock").open("a+b")
        try:
            try:
                fcntl.flock(self._state_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A Hillclimb gateway already owns {state_dir}") from exc
            self.store = SwarmsStore(state_dir)
            self.box_store = (
                box_store
                if box_store is not None
                else TemperBoxStore(state_dir / "temper_boxes.sqlite")
            )
            try:
                for run_id in self.store.pending_closeouts():
                    try:
                        closeout = self.store.publish_closeout(run_id, recovering=True)
                    except (OSError, ValueError) as error:
                        _LOGGER.warning("Could not recover gateway closeout for %s: %s", run_id, error)
                    else:
                        if closeout is not None:
                            self._observe_closeout(closeout)
                for run_id, leases in self.store.interrupted_docker_leases().items():
                    if recover_docker_leases(run_id, leases):
                        settlement = self.store.settle_recovered_docker_run(run_id)
                        if settlement is not None:
                            self._observe_closeout(settlement)
                for run_id in self.store.interrupted_executions():
                    if not (
                        self._recover_native_execution(run_id, state_dir)
                        or self._recover_temper_execution(run_id, state_dir)
                    ):
                        self._mark_owner_unavailable(run_id, "Gateway restarted before execution closed")
                self._recover_research_snapshots(state_dir)
            except BaseException:
                if self._owns_box_store:
                    self.box_store.close()
                self.store.close()
                raise
        except BaseException:
            self._state_lock.close()
            raise
        self._watchdog = LimitWatchdog(self._enforce_limits)
        self._watchdog.start()

    def _recover_research_snapshots(self, state_dir: Path) -> None:
        for path in (state_dir / "runs").glob(f"run_*/{BOARD_NAME}"):
            run_id = path.parent.name
            run = self.store.get_run(run_id)
            if run is None:
                continue
            try:
                board = ResearchBoard(path.parent)
                state = board.state()
                if not state["closed"] and state.get("trials") and (run.get("execution_closed") or run["state"] == "in_doubt"):
                    board.close()
                    state = board.state()
                revision = self.store.research_revision(run_id)
                if state["revision"] <= revision:
                    continue
                snapshot = snapshot_view(state, operator_view=True)
                snapshot["changes"] = board.changes(revision, state["revision"])
                project_research_evidence(self.store, run_id, path.parent, snapshot)
                self._emit_event(run_id, kind=RESEARCH_EVENT, payload=snapshot)
            except (OSError, ValueError, sqlite3.Error):
                _LOGGER.warning("Could not recover research state for %s", run_id, exc_info=True)

    def _enforce_limits(self) -> None:
        with self._lock:
            if self._shutting_down:
                return
            now_ms = utc_now_ms()
            enforce_run_limits(
                live_runs=dict(self._live), get_run=self.store.get_run, update_run=self.store.update_run,
                emit_event=self._emit_event, now_ms=now_ms,
            )
            for run_id, live in self._live.items():
                if not live.pause_event.is_set() or live.stop_event.is_set() or not live.dispatch_guarded:
                    continue
                with live.dispatch_lock:
                    if live.active_dispatches:
                        continue
                    record = self.store.get_run(run_id)
                    pause = record.get("pause") if record else None
                    if not isinstance(pause, Mapping) or pause.get("drained_at_ms") is not None:
                        continue
                    drained = {**pause, "drained_at_ms": now_ms}
                    if self.store.update_run(run_id, only_open=True, pause=drained):
                        self._emit_event(run_id, kind="run.pause_drained", payload={"pause": drained})
        self._tick_temper_boxes()

    def _record_worker_wall_expiry(self, run_id: str) -> None:
        with self._lock:
            live = self._live.get(run_id)
            if live is None or live.stop_event.is_set():
                return
            record = self.store.get_run(run_id)
            if record is not None and not record["execution_closed"]:
                stop_run_for_limit(
                    live, record, "wall_time_seconds_max",
                    update_run=self.store.update_run, emit_event=self._emit_event, now_ms=utc_now_ms(),
                )

    def _tick_temper_boxes(self, *, now_epoch_s: float | None = None) -> None:
        if self._shutting_down:
            return
        for run_id in self.box_store.list_active_run_ids():
            if self._shutting_down:
                return
            self.evaluate_temper_boxes(run_id, trigger_event_id=None, now_epoch_s=now_epoch_s)

    def evaluate_temper_boxes(
        self,
        run_id: str,
        *,
        trigger_event_id: str | None = None,
        now_epoch_s: float | None = None,
    ) -> TemperBoxEvaluationResult:
        """Evaluate active Temper Boxes for `run_id` using gateway state with re-entrancy guard."""
        if self._shutting_down or not run_id:
            return TemperBoxEvaluationResult(run_id=run_id, evaluated_count=0)
        with self._temper_eval_lock:
            if run_id in self._evaluating_temper_runs:
                return TemperBoxEvaluationResult(run_id=run_id, evaluated_count=0)
            self._evaluating_temper_runs.add(run_id)
        try:
            return evaluate_run_temper_boxes(
                store=self.store,
                box_store=self.box_store,
                run_id=run_id,
                emit_event=self._emit_event,
                deliver_inbox_wake=self._deliver_temper_inbox_wake,
                trigger_event_id=trigger_event_id,
                now_epoch_s=now_epoch_s,
            )
        finally:
            with self._temper_eval_lock:
                self._evaluating_temper_runs.discard(run_id)

    def _deliver_temper_inbox_wake(
        self,
        run_id: str,
        *,
        firing: TemperBoxFiring,
        wake: WakeAgentIntent,
    ) -> None:
        record = self.store.get_run(run_id)
        if record is None:
            return
        msg_id = new_wire_id("msg")
        recipient = firing.recipient_id
        if re.fullmatch(r"worker-\d+", recipient):
            recipient = f"lane:{recipient}"
        with self._lock:
            self.store.append_message(
                run_id=run_id,
                message_id=msg_id,
                thread_id=str(record["thread_id"]),
                author="temper_box",
                kind="directive",
                body={
                    "kind": "available",
                    "text": wake.prompt,
                    "firing_id": firing.firing_id,
                    "box_id": firing.box_id,
                    "recipient_id": firing.recipient_id,
                },
                state={"kind": "accepted"},
            )
            live = self._live.get(run_id)
            research_dir = self.config.state_dir.resolve() / "runs" / run_id
            if (research_dir / BOARD_NAME).is_file():
                ResearchBoard(research_dir).publish(
                    f"temper:{firing.firing_id}", wake.prompt, recipient=recipient, sender="temper_box",
                )
            elif live is not None:
                live.steering_messages.append(wake.prompt)
        self._emit_event(
            run_id,
            kind="run.message.accepted",
            original_kind="run.message.accepted",
            payload={
                "message_id": msg_id,
                "state": {"kind": "accepted"},
                "author": "temper_box",
                "firing_id": firing.firing_id,
                "box_id": firing.box_id,
                "recipient_id": firing.recipient_id,
            },
        )

    def _observe_closeout(self, event: Mapping[str, Any]) -> None:
        run_id = str(event["run_id"])
        self._notify(run_id)
        self.evaluate_temper_boxes(run_id, trigger_event_id=str(event["event_id"]))

    def _mark_owner_unavailable(self, run_id: str, detail: str) -> None:
        if self.store.mark_execution_in_doubt(run_id, detail):
            self._notify(run_id)
            self.evaluate_temper_boxes(run_id, trigger_event_id=f"in_doubt:{run_id}")

    def shutdown(self) -> None:
        self._watchdog.stop()
        with self._lock:
            self._shutting_down = True
            active = list(self._live.values())
        for live in active:
            live.stop_event.set()
            live.pause_event.clear()
        for live in active:
            if live.thread is not None and live.thread.is_alive():
                live.thread.join(timeout=3.0)
        with self._lock:
            self._close_if_drained()

    def _close_if_drained(self) -> None:
        if self._shutting_down and not self._live and not self._state_lock.closed:
            if self._owns_box_store:
                self.box_store.close()
            self.store.close()
            self._state_lock.close()

    def _notify(self, run_id: str) -> None:
        with self._lock:
            subs = list(self._subscribers.get(run_id, ()))
        for loop, event in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event.set)

    def _subscribe(self, run_id: str) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        with self._lock:
            self._subscribers.setdefault(run_id, set()).add((loop, event))
        return loop, event

    def _unsubscribe(self, run_id: str, token: tuple[asyncio.AbstractEventLoop, asyncio.Event]) -> None:
        with self._lock:
            bucket = self._subscribers.get(run_id)
            if bucket is not None:
                bucket.discard(token)
                if not bucket:
                    self._subscribers.pop(run_id, None)

    def _clear_live(self, run_id: str) -> None:
        with self._lock:
            try:
                self._mark_owner_unavailable(run_id, "Worker exited before execution closed")
            finally:
                self._live.pop(run_id, None)
                self._close_if_drained()
        self._notify(run_id)

    def _has_live_worker(self, run_id: str) -> bool:
        with self._lock:
            live = self._live.get(run_id)
            return live is not None and live.thread is not None and live.thread.is_alive()

    def _is_terminal_for_observers(self, run_id: str, record: Mapping[str, Any]) -> bool:
        if not record["execution_closed"]:
            return False
        if record["accounting_final"] and record["cleanup_complete"]:
            return True
        return not self._has_live_worker(run_id)

    def _execution_for_control(self, run_id: str) -> tuple[dict[str, Any], LiveRun | None]:
        """Resolve a control against fresh durable state while holding the manager lock."""
        record = self._require_run(run_id)
        if record["execution_closed"]:
            return record, None
        live = self._live.get(run_id)
        if (
            record["state"] != "in_doubt"
            and live is not None
            and live.thread is not None
            and live.thread.is_alive()
            and self.store.execution_owner(run_id) == self._owner_id
        ):
            return record, live
        detail = "Gateway has no registered worker for this open execution"
        self._mark_owner_unavailable(run_id, detail)
        refreshed = self._require_run(run_id)
        if refreshed["execution_closed"]:
            return refreshed, None
        raise SwarmsHttpError(
            409, code="run_owner_unavailable", title="Run owner unavailable", detail=detail,
        )

    def _require_run(self, run_id: str) -> dict[str, Any]:
        try:
            validate_wire_id(run_id, "run")
        except ValueError as exc:
            raise SwarmsHttpError(
                404, code="run_not_found", title="Run not found", detail=f"Unknown run_id {run_id!r}"
            ) from exc
        record = self.store.get_run(run_id)
        if record is None:
            raise SwarmsHttpError(
                404, code="run_not_found", title="Run not found", detail=f"Run {run_id} does not exist"
            )
        return record

    def _check_idempotency(
        self, scope: str, idem_key: str | None, req_hash: str
    ) -> tuple[int, dict[str, Any]] | None:
        if not idem_key:
            return None
        status, cached = self.store.lookup_idempotency(scope, idem_key, req_hash)
        if status == "conflict":
            raise SwarmsHttpError(
                409,
                code="idempotency_conflict",
                title="Idempotency key conflict",
                detail="Idempotency-Key was already used with a different request payload",
            )
        return cached if (status == "replay" and cached is not None) else None

    def _emit_event(
        self,
        run_id: str,
        *,
        kind: str,
        original_kind: str | None = None,
        usage: Any = None,
        payload: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = self.store.append_event(
            run_id=run_id,
            event_id=new_wire_id("evt"),
            kind=kind,
            original_kind=original_kind or kind,
            usage=usage,
            payload=payload,
            extra=extra,
        )
        self._notify(run_id)
        if not kind.startswith("temper_box.") and not kind.startswith("run.message."):
            self.evaluate_temper_boxes(run_id, trigger_event_id=str(row["event_id"]))
        return row

    def _enqueue_and_start_run(
        self,
        *,
        record: Mapping[str, Any],
        run_id: str,
        sandbox_id: str,
        sandbox_provider: str,
        now: str,
        is_loopback: bool,
        idempotency_key: str | None,
        req_hash: str,
        resolved_plan: Any = None,
    ) -> dict[str, Any]:
        self.store.upsert_sandbox(
            run_id=run_id, sandbox_id=sandbox_id, role="worker", state="ready",
            provider=sandbox_provider, created_at=now, ready_at=now, observed_at=now,
        )
        self.store.upsert_task(run_id, "seed", "queued")
        self._emit_event(run_id, kind="run.queued", original_kind="queued")
        snapshot = build_run_snapshot(record)
        if idempotency_key:
            self.store.save_idempotency_once("POST:/v1/runs", idempotency_key, req_hash, 201, snapshot)
        self._start_worker(LiveRun(run_id=run_id), sandbox_id, is_loopback, resolved_plan)
        return snapshot

    def _recover_temper_execution(self, run_id: str, state_dir: Path) -> bool:
        """Resume an in-process Temper-path AR run from its last checkpoint."""
        record = self.store.get_run(run_id)
        run_dir = state_dir / "runs" / run_id
        if record is None or not (run_dir / CHECKPOINT_FILE).is_file():
            return False
        v2_body = (record.get("config") or {}).get("run_request_v2")
        if not isinstance(v2_body, Mapping):
            return False
        sandbox = self.store.list_sandboxes(run_id)
        if len(sandbox) != 1:
            return False
        if not self.store.adopt_temper_execution(run_id, self._owner_id):
            return False
        live = LiveRun(run_id=run_id, resume_checkpoint=True)
        if record["state"] in {"pausing", "paused"}:
            live.pause_event.set()
        if record["state"] == "cancelling":
            live.stop_event.set()
        is_loopback = str(v2_body.get("execution_mode", "")) in {"loopback", "synthetic"}
        self._emit_event(
            run_id, kind="run.execution_recovered",
            payload={"backend": "temper", "recovery": "checkpoint"},
        )
        self._start_worker(live, str(sandbox[0]["sandbox_id"]), is_loopback, None)
        return True

    def _recover_native_execution(self, run_id: str, state_dir: Path) -> bool:
        lease = self.store.native_daemon(run_id)
        record = self.store.get_run(run_id)
        if lease is None or record is None:
            return False
        socket_path, pid = lease
        sandbox = self.store.list_sandboxes(run_id)
        if len(sandbox) != 1:
            return False
        uuid = str(record["hillclimb_run_id"])
        reopened = False
        try:
            campaign = Campaign.attach(uuid, directory=state_dir / "runs" / run_id, socket_path=socket_path)
            if campaign.ledger_rows("SELECT run_id FROM runs") != [{"run_id": uuid}]:
                return False
            try:
                with Client(campaign.run, timeout=0.5) as client:
                    status = client.status()
            except HillclimbError:
                status = self._reopen_verified_native_checkpoint(campaign, pid, record["state"])
                reopened = True
            if status.get("run_id") != uuid:
                return False
            observed_pid = status.get("pid")
            if type(observed_pid) is not int or observed_pid <= 0 or (not reopened and observed_pid != pid):
                return False
        except (HillclimbError, OSError, ValueError, sqlite3.Error):
            return False
        if not self.store.adopt_native_execution(run_id, self._owner_id, previous_pid=pid, pid=observed_pid):
            return False
        live = LiveRun(
            run_id=run_id, native_campaign=campaign,
            native_wall_policy=status.get("gateway_wall_policy") is True,
        )
        if status.get("status") not in {"completed", "cancelled"}:
            if record["state"] in {"pausing", "paused"}:
                live.pause_event.set()
            if record["state"] == "cancelling":
                live.stop_event.set()
        payload = {"backend": "native_daemon"}
        if reopened:
            payload["recovery"] = "checkpoint"
        self._emit_event(run_id, kind="run.execution_recovered", payload=payload)
        self._start_worker(live, str(sandbox[0]["sandbox_id"]), False, None)
        return True

    @staticmethod
    def _reopen_verified_native_checkpoint(
        campaign: Campaign, previous_pid: int, gateway_state: str,
    ) -> dict[str, object]:
        if previous_pid <= 0:
            raise HillclimbError("Native daemon lease has no verifiable process identity")
        try:
            os.kill(previous_pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise HillclimbError("Recorded daemon process still exists")
        status = campaign._read_durable_status()
        saved_state = status.get("status")
        if (
            saved_state not in {"running", "completed", "cancelled"}
            or (saved_state == "running" and gateway_state != "running")
            or "pending" not in status or status["pending"] is not None
            or any(type(status.get(field)) is not int or status[field] != 0 for field in (
                "batch_remaining", "reserved_micros", "in_doubt_micros", "unknown_cost_ops",
            ))
        ):
            raise HillclimbError("Native checkpoint has an unsettled effect or unconfirmed state")
        [config] = campaign.ledger_rows("SELECT config_json FROM runs")
        payload = json.loads(config["config_json"])
        if not isinstance(payload, dict):
            raise HillclimbError("Native checkpoint config is not an object")
        return campaign._reopen_native_daemon(payload)

    def _start_worker(
        self, live: LiveRun, sandbox_id: str, is_loopback: bool, resolved_plan: Any,
    ) -> None:
        run_id = live.run_id
        worker = threading.Thread(
            target=execute_run_worker,
            kwargs={
                "config": self.config, "store": self.store, "emit_event": self._emit_event,
                "notify": self._notify, "on_done": self._clear_live, "run_id": run_id,
                "sandbox_id": sandbox_id, "live": live, "is_loopback": is_loopback,
                "step_delay": self.config.tick_delay_seconds, "resolved_plan": resolved_plan,
                "record_worker_wall_expiry": self._record_worker_wall_expiry,
                "on_closeout": self._observe_closeout,
            },
            name=f"hillclimb-run-{run_id[:12]}",
            daemon=True,
        )
        live.thread = worker
        with self._lock:
            self._live[run_id] = live
            try:
                worker.start()
            except RuntimeError:
                self._clear_live(run_id)
                raise

    def _resolve_v2_launch(
        self, body: Mapping[str, Any],
    ) -> tuple[RunRequest, ResolvedRunPlan, bool]:
        try:
            v2_req = run_request_from_mapping(body)
            if not self.config.loopback and v2_req.execution_mode is not ExecutionMode.LIVE:
                raise SwarmsHttpError(422, code="live_execution_required", title="Live execution required", detail="Only live execution is supported for new runs.")
            if self.config.loopback and v2_req.execution_mode is ExecutionMode.LIVE:
                from dataclasses import replace

                v2_req = replace(v2_req, execution_mode=ExecutionMode.LOOPBACK)
            target = v2_req.affordances.target if v2_req.affordances else None
            sandbox_order = None
            if target is not None and target.kind is TargetKind.HARBOR:
                sandbox_order = ("docker", *(name for name in DEFAULT_SANDBOX_BACKENDS if name != "docker"))
            resolved_plan = plan_run(v2_req, available_sandboxes=sandbox_order)
            require_shipped_algorithm(
                resolved_plan.algorithm, experimental=resolved_plan.request.experimental
            )
        except RequestRefusalError as refusal:
            raise SwarmsHttpError(
                422,
                code=refusal.code,
                title="RunRequest validation refused",
                detail=str(refusal),
                extra={"violations": [item.to_dict() for item in refusal.violations],
                       "next_action": refusal.next_action},
            ) from refusal

        is_loopback = resolved_plan.execution_mode in (ExecutionMode.LOOPBACK, ExecutionMode.SYNTHETIC)
        if (
            not is_loopback
            and resolved_plan.target is not None
            and resolved_plan.target.kind is TargetKind.HARBOR
            and resolved_plan.sandbox_backend == "modal"
            and find_spec("modal") is None
        ):
            raise SwarmsHttpError(
                422, code="modal_sdk_unavailable", title="Modal sandbox unavailable",
                detail="The gateway Python environment does not have the Modal SDK installed.",
            )

        return v2_req, resolved_plan, is_loopback

    def preflight_run(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve the launch plan without entering the idempotency or execution paths."""
        result: dict[str, Any] = {"schema_version": "synth.run-preflight.v1"}
        try:
            if body.get("schema_version") != RUN_REQUEST_SCHEMA_V2:
                raise SwarmsHttpError(
                    422,
                    code="run_request_v2_required",
                    title="RunRequest v2 required",
                    detail=f"Local preflight requires schema_version={RUN_REQUEST_SCHEMA_V2!r}.",
                )
            _, plan, _ = self._resolve_v2_launch(body)
        except SwarmsHttpError as refusal:
            if refusal.status != 422:
                raise
            return {
                **result,
                "admissible": False,
                "refusals": [{
                    "code": refusal.code,
                    "detail": refusal.detail,
                    **refusal.extra,
                }],
            }
        return {
            **result,
            "admissible": True,
            "refusals": [],
            "resolved_plan": plan.to_dict(),
        }

    def launch_run(
        self, body: Mapping[str, Any], *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any], bool]:
        """Validate `RunRequest` v2 or `LaunchRequest` v1.43, persist run, and start execution."""
        req_hash = request_body_hash(body)
        with self.store.idempotency_slot("POST:/v1/runs", idempotency_key, req_hash) as (idem_status, cached):
            if idem_status == "conflict":
                raise SwarmsHttpError(
                    409,
                    code="idempotency_conflict",
                    title="Idempotency key conflict",
                    detail="Idempotency-Key was already used with a different request payload",
                )
            if idem_status == "replay" and cached is not None:
                return cached[0], cached[1], True
            try:
                return self._launch_run_claimed(body, idempotency_key=idempotency_key, req_hash=req_hash)
            except ReleaseAlgorithmRefusal as refusal:
                raise SwarmsHttpError(
                    422, code=refusal.code,
                    title=(
                        "Experimental algorithm requires opt-in"
                        if refusal.code == "experimental_opt_in_required"
                        else "Algorithm unavailable in this release"
                    ),
                    detail=str(refusal),
                    extra={"next_action": refusal.next_action},
                ) from refusal

    def _launch_run_claimed(
        self, body: Mapping[str, Any], *, idempotency_key: str | None, req_hash: str
    ) -> tuple[int, dict[str, Any], bool]:

        if body.get("schema_version") == RUN_REQUEST_SCHEMA_V2:
            v2_req, resolved_plan, is_loopback = self._resolve_v2_launch(body)
            run_uuid = new_uuid7()
            run_id, thread_id, sandbox_id = new_wire_id("run"), new_wire_id("thr"), new_wire_id("sbx")
            now = utc_now_rfc3339()
            labels = dict(v2_req.labels or {})
            objs = [
                {
                    "id": m.sensor_id,
                    "sensor_id": m.sensor_id,
                    "direction": m.direction.value,
                    "weight": m.weight,
                }
                for m in (resolved_plan.objectives.metrics or ())
            ]
            guidance_items = [{"id": g.id, "text": g.text} for g in resolved_plan.guidance]
            if resolved_plan.engine_family == "specialty":
                raw_algo = resolved_plan.algorithm.strip().lower()
                profile_algo = {"go-ex": "gelo", "miprov2": "mipro"}.get(raw_algo, raw_algo)
                run_profile = f"specialty-{profile_algo}"
                opt_type_val = OptimizerType.SPECIALTY.value
            else:
                run_profile = "ar-swarm" if resolved_plan.workers > 1 else "ar-single"
                opt_type_val = resolved_plan.optimizer_type.value
            default_levers = (
                list(resolved_plan.target.seed_policy.keys())
                if (resolved_plan.target and resolved_plan.target.seed_policy)
                else ["stage2_system"] if resolved_plan.engine_family == "specialty" else ["policy"]
            )
            config_doc = {
                "schema_version": RUN_REQUEST_SCHEMA_V2, "run_request_v2": dict(body),
                "resolved_plan": resolved_plan.to_dict(), "profile": run_profile,
                "optimizer_type": opt_type_val, "topology": resolved_plan.topology or "single",
                "algorithm": resolved_plan.algorithm, "workers": resolved_plan.workers,
                "steps": resolved_plan.planned_waves, "objectives": objs,
                "levers": list(resolved_plan.write_mask.mutable_levers or default_levers),
                "sensors": [m["sensor_id"] for m in objs] or ["reward"],
            }
            record = self.store.create_run({
                "run_id": run_id, "hillclimb_run_id": str(run_uuid), "thread_id": thread_id,
                "state": "queued", "profile": run_profile,
                "topology": resolved_plan.topology or "single",
                "algorithm": resolved_plan.algorithm, "model": resolved_plan.role_models.author_balanced,
                "provider": LOCAL_PROVIDER,
                "goal_message": resolved_plan.objectives.goal or resolved_plan.objectives.primary or "RunRequest v2",
                "budget_usd": resolved_plan.cost_usd_max_micros / 1_000_000.0,
                "wall_time_seconds": resolved_plan.wall_time_seconds_max,
                "maximum_tokens": resolved_plan.tokens_max,
                "pause_retention_seconds": resolved_plan.pause_retention_seconds_max,
                "parallel_workers": resolved_plan.workers, "labels": labels,
                "labels_revision": 1, "limits_revision": 0, "limits_history": [],
                "guidance": guidance_items, "inputs": None, "config": config_doc,
                "metadata": {
                    "hillclimb_run_id": str(run_uuid), "optimizer_type": opt_type_val,
                    "hillclimb_topology": resolved_plan.topology or "single",
                    "hillclimb_algorithm": resolved_plan.algorithm, "hillclimb_profile": run_profile,
                    "algorithm_version": resolved_plan.algorithm_version,
                    "plan_digest_sha256": resolved_plan.plan_digest_sha256, "loopback": is_loopback,
                },
                "menu_revision": "v2", "created_at": now,
            }, owner_id=self._owner_id)
            snapshot = self._enqueue_and_start_run(
                record=record,
                run_id=run_id,
                sandbox_id=sandbox_id,
                sandbox_provider="loopback" if is_loopback else resolved_plan.sandbox_backend,
                now=now,
                is_loopback=is_loopback,
                idempotency_key=idempotency_key,
                req_hash=req_hash,
                resolved_plan=resolved_plan,
            )
            return 201, snapshot, False

        message, limits, budget_usd, labels, is_loopback = validate_launch_body(
            body, server_loopback=self.config.loopback
        )
        profile = str(body.get("profile") or DEFAULT_LOCAL_PROFILE).strip() or DEFAULT_LOCAL_PROFILE
        optimizer = body.get("optimizer")
        # Same limit fields as synth.run.request.v2; legacy `wall_time_seconds` still accepted.
        raw_wall = limits.get("wall_time_seconds_max", limits.get("wall_time_seconds"))
        wall_time = int(raw_wall) if isinstance(raw_wall, int) and raw_wall > 0 else 1200
        algorithm, topology, workers, steps, model = resolve_plan(
            profile=profile,
            labels=labels,
            limits=limits,
            optimizer=optimizer,
            requested_optimizer_type=body.get("optimizer_type"),
            requested_model=body.get("model"),
            wall_time_seconds=wall_time,
        )
        require_shipped_algorithm(algorithm, experimental=body.get("experimental") is True)
        opt_type = optimizer_type_for_name(algorithm)

        run_uuid = new_uuid7()
        run_id, thread_id, sandbox_id = new_wire_id("run"), new_wire_id("thr"), new_wire_id("sbx")
        menu_revision = body.get("launch_menu_revision") or build_launch_choices_payload(profile=profile)[
            "menu_revision"
        ]
        now = utc_now_rfc3339()
        max_tokens = limits.get("maximum_tokens")
        pause_ret = limits.get("pause_retention_seconds")

        declared_objectives: list[dict[str, Any]] = []
        raw_body_objs = body.get("objectives")
        if isinstance(raw_body_objs, list):
            for raw_obj in raw_body_objs[:16]:
                if isinstance(raw_obj, Mapping):
                    try:
                        declared_objectives.append(parse_objective_declaration(raw_obj).to_dict())
                    except ValueError as exc:
                        raise SwarmsHttpError(
                            422,
                            code="invalid_objective_declaration",
                            title="Invalid objective declaration",
                            detail=str(exc),
                        ) from exc
        config_doc: dict[str, Any] = {
            "profile": profile,
            "algorithm": algorithm,
            "optimizer_type": opt_type,
            "topology": topology,
            "workers": workers,
            "steps": steps,
            "model": model,
            "loopback": is_loopback,
            "goal": message,
            "limits": dict(limits),
            "optimizer": optimizer,
            "guidance": list(body.get("guidance") or []),
            "inputs": body.get("inputs"),
            "levers": ["stage2_system"] if opt_type == OptimizerType.SPECIALTY.value else ["policy"],
            "sensors": ["reward"],
        }
        if declared_objectives:
            config_doc["objectives"] = declared_objectives
        record = self.store.create_run(
            {
                "run_id": run_id,
                "hillclimb_run_id": str(run_uuid),
                "thread_id": thread_id,
                "state": "queued",
                "profile": profile,
                "topology": topology,
                "algorithm": algorithm,
                "model": model,
                "provider": LOCAL_PROVIDER,
                "goal_message": message,
                "budget_usd": budget_usd,
                "wall_time_seconds": wall_time,
                "maximum_tokens": int(max_tokens) if isinstance(max_tokens, int) else None,
                "pause_retention_seconds": int(pause_ret) if isinstance(pause_ret, int) else None,
                "parallel_workers": workers,
                "labels": labels,
                "labels_revision": 1,
                "limits_revision": 0,
                "limits_history": [],
                "guidance": list(body.get("guidance") or []),
                "inputs": body.get("inputs"),
                "config": config_doc,
                "metadata": {
                    "hillclimb_run_id": str(run_uuid),
                    "hillclimb_topology": topology,
                    "hillclimb_algorithm": algorithm,
                    "algorithm_version": algorithm_version(algorithm),
                    "hillclimb_profile": profile,
                    "optimizer_type": opt_type,
                    "loopback": is_loopback,
                },
                "menu_revision": str(menu_revision),
                "created_at": now,
            },
            owner_id=self._owner_id,
        )
        snapshot = self._enqueue_and_start_run(
            record=record, run_id=run_id, sandbox_id=sandbox_id,
            sandbox_provider="loopback" if is_loopback else "local",
            now=now, is_loopback=is_loopback, idempotency_key=idempotency_key, req_hash=req_hash,
        )
        return 201, snapshot, False

    def pause_run(
        self, run_id: str, *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any], bool]:
        return self._set_paused(run_id, paused=True, idempotency_key=idempotency_key)

    def resume_run(
        self, run_id: str, *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any], bool]:
        return self._set_paused(run_id, paused=False, idempotency_key=idempotency_key)

    def _set_paused(
        self, run_id: str, *, paused: bool, idempotency_key: str | None
    ) -> tuple[int, dict[str, Any], bool]:
        command = "pause" if paused else "resume"
        scope, req_hash = f"POST:/v1/runs/{run_id}/{command}", request_body_hash({})
        with self._lock:
            replayed = self._check_idempotency(scope, idempotency_key, req_hash)
            if replayed is not None:
                return replayed[0], replayed[1], True
            record, live = self._execution_for_control(run_id)
            op_id = new_wire_id("ctl")
            state, reason = "noop", "run already closed"
            if live is not None:
                self._require_not_stopping(live)
                if live.pause_event.is_set() == paused:
                    reason = "dispatch is already paused" if paused else "dispatch is already enabled"
                    receipt = build_control_receipt(op_id, record, command=command, state=state, reason=reason)
                    if idempotency_key:
                        self.store.save_idempotency(scope, idempotency_key, req_hash, 200, receipt)
                    return 200, receipt, False
                now_ms = utc_now_ms()
                pause = {
                    "cause": "customer", "operation_id": op_id, "limit": None,
                    "requested_at_ms": now_ms, "drained_at_ms": None, "mode": "warm",
                } if paused else None
                with live.dispatch_lock:
                    updated = self.store.update_run(
                        run_id, only_open=True, state="paused" if paused else "running",
                        pause=pause,
                        control={"operation_id": op_id, "command": command, "state": "accepted"},
                    )
                    if updated is not None:
                        if paused:
                            live.pause_event.set()
                        else:
                            live.pause_event.clear()
                if updated is not None:
                    record = updated
                    kind = "paused" if paused else "resumed"
                    self._emit_event(
                        run_id, kind=f"run.{kind}", original_kind=kind,
                        payload={"revision": int(record["limits_revision"]), "at_ms": now_ms, "pause": pause},
                    )
                    state, reason = "accepted", f"{command} requested"
                else:
                    record = self._require_run(run_id)
            receipt = build_control_receipt(op_id, record, command=command, state=state, reason=reason)
            if idempotency_key:
                self.store.save_idempotency(scope, idempotency_key, req_hash, 200, receipt)
            return 200, receipt, False

    @staticmethod
    def _require_not_stopping(live: LiveRun) -> None:
        if live.stop_event.is_set():
            raise SwarmsHttpError(
                409, code="run_cancelling", title="Run cancellation pending",
                detail="The worker is already stopping",
            )

    def cancel_run(
        self, run_id: str, *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any], bool]:
        scope, req_hash = f"POST:/v1/runs/{run_id}/cancel", request_body_hash({})
        live: Optional[LiveRun] = None
        with self._lock:
            replayed = self._check_idempotency(scope, idempotency_key, req_hash)
            if replayed is not None:
                return replayed[0], replayed[1], True
            record = self._require_run(run_id)
            if not record["execution_closed"]:
                cand = self._live.get(run_id)
                owner_alive = (
                    cand is not None
                    and cand.thread is not None
                    and cand.thread.is_alive()
                    and self.store.execution_owner(run_id) == self._owner_id
                )
                if owner_alive:
                    live = cand
                    assert live is not None
                    if not live.stop_event.is_set():
                        op_id = new_wire_id("ctl")
                        updated = self.store.update_run(
                            run_id, only_open=True,
                            control={"operation_id": op_id, "command": "cancel", "state": "accepted"},
                        )
                        if updated is not None:
                            live.stop_event.set()
                            live.pause_event.clear()
                            self._emit_event(
                                run_id, kind="run.cancel_requested", original_kind="cancel_requested",
                                payload={"operation_id": op_id},
                            )
                else:
                    self._mark_owner_unavailable(run_id, "Cannot verify that the worker stopped")
                    record = self._require_run(run_id)
                    control = record.get("control") or {}
                    if not record["execution_closed"] and control.get("command") != "cancel":
                        op_id = new_wire_id("ctl")
                        pending = self.store.update_run(
                            run_id, only_open=True,
                            control={"operation_id": op_id, "command": "cancel", "state": "accepted"},
                        )
                        if pending is not None:
                            self._emit_event(
                                run_id, kind="run.cancel_requested", original_kind="cancel_requested",
                                payload={"operation_id": op_id, "reason": "run_owner_unavailable"},
                            )
                        record = self._require_run(run_id)
        if live is not None:
            if live.thread is not None and live.thread.is_alive():
                live.thread.join(timeout=2.5)
            record = self._require_run(run_id)
        snapshot = build_run_snapshot(record)
        status = 200 if record["execution_closed"] else 202
        if idempotency_key:
            self.store.save_idempotency(scope, idempotency_key, req_hash, status, snapshot)
        return status, snapshot, False

    def update_labels(
        self, run_id: str, labels: Mapping[str, str], *, expected_revision: int
    ) -> dict[str, Any]:
        for k in labels:
            if str(k).strip().lower().startswith("hillclimb."):
                raise SwarmsHttpError(
                    422,
                    code="reserved_label_namespace",
                    title="Reserved label namespace",
                    detail=f"Label key {k!r} uses reserved 'hillclimb.*' control namespace",
                )
        try:
            validate_wire_id(run_id, "run")
        except ValueError as exc:
            raise SwarmsHttpError(
                404, code="run_not_found", title="Run not found", detail=f"Unknown run_id {run_id!r}"
            ) from exc
        updated, current_rev = self.store.update_labels_cas(
            run_id,
            expected_revision=int(expected_revision),
            labels={str(k): str(v) for k, v in labels.items()},
        )
        if updated is None:
            if current_rev is None:
                raise SwarmsHttpError(
                    404, code="run_not_found", title="Run not found", detail=f"Run {run_id} does not exist"
                )
            raise SwarmsHttpError(
                409,
                code="labels_revision_conflict",
                title="Labels revision conflict",
                detail=f"Expected labels revision {expected_revision}, current is {current_rev}",
                extra={"current_revision": current_rev},
            )
        return build_run_labels(updated)

    def update_limits(
        self, run_id: str, body: Mapping[str, Any], *, idempotency_key: str | None = None
    ) -> tuple[int, dict[str, Any], bool]:
        scope, req_hash = f"POST:/v1/runs/{run_id}/limits", request_body_hash(body)
        replayed = self._check_idempotency(scope, idempotency_key, req_hash)
        if replayed is not None:
            return replayed[0], replayed[1], True

        expected_rev = body.get("expected_revision")
        if type(expected_rev) is not int or expected_rev < 0:
            raise SwarmsHttpError(
                422,
                code="invalid_limit_update",
                title="Invalid expected_revision",
                detail="expected_revision must be a non-negative integer",
            )
        changes = body.get("limits")
        if not isinstance(changes, Mapping) or not any(
            changes.get(k) is not None
            for k in (
                "maximum_charge",
                "budget_usd",
                "maximum_tokens",
                "wall_time_seconds",
                "pause_retention_seconds",
            )
        ):
            raise SwarmsHttpError(
                422,
                code="invalid_limit_update",
                title="Empty limit update",
                detail="At least one limit field must be provided",
            )

        updates: dict[str, Any] = {}
        if changes.get("maximum_charge") is not None:
            mc = changes["maximum_charge"]
            if not isinstance(mc, Mapping) or mc.get("currency") != "USD":
                raise SwarmsHttpError(
                    422,
                    code="invalid_limit_update",
                    title="Invalid maximum_charge",
                    detail="maximum_charge must be a USD Money object",
                )
            updates["budget_usd"] = parse_positive_usd(mc.get("amount"), field_name="limits.maximum_charge")
        if changes.get("budget_usd") is not None:
            updates["budget_usd"] = parse_positive_usd(changes["budget_usd"], field_name="limits.budget_usd")
        if (wall_seconds := changes.get("wall_time_seconds")) is not None:
            if type(wall_seconds) is not int or wall_seconds <= 0:
                raise SwarmsHttpError(
                    422, code="invalid_limit_update", title="Invalid wall-time limit",
                    detail="wall_time_seconds must be a positive integer",
                )
            updates["wall_time_seconds"] = wall_seconds
        if (max_tokens := changes.get("maximum_tokens")) is not None:
            if type(max_tokens) is not int or max_tokens <= 0:
                raise SwarmsHttpError(
                    422,
                    code="invalid_limit_update",
                    title="Invalid maximum_tokens",
                    detail="maximum_tokens must be a positive integer",
                )
            updates["maximum_tokens"] = max_tokens
        if (pause_retention := changes.get("pause_retention_seconds")) is not None:
            if type(pause_retention) is not int or pause_retention <= 0:
                raise SwarmsHttpError(
                    422,
                    code="invalid_limit_update",
                    title="Invalid pause_retention_seconds",
                    detail="pause_retention_seconds must be a positive integer",
                )
            updates["pause_retention_seconds"] = pause_retention

        with self._lock:
            replayed = self._check_idempotency(scope, idempotency_key, req_hash)
            if replayed is not None:
                return replayed[0], replayed[1], True
            record = self._require_run(run_id)
            current_rev = int(record["limits_revision"])
            if expected_rev != current_rev:
                raise SwarmsHttpError(
                    409,
                    code="limits_revision_conflict",
                    title="Limits revision conflict",
                    detail=f"Expected limits revision {expected_rev}, current is {current_rev}",
                    extra={"current_revision": current_rev},
                )
            new_rev = current_rev + 1
            history = list(record.get("limits_history") or [])
            history.append(
                {"revision": new_rev, "at_ms": utc_now_ms(), "reason": body.get("reason"), "changes": dict(changes)}
            )
            updates["limits_revision"] = new_rev
            updates["limits_history"] = history
            live = None
            if body.get("resume") is True:
                current, live = self._execution_for_control(run_id)
                if live is not None:
                    self._require_not_stopping(live)
                    if current["state"] == "paused":
                        updates["state"] = "running"
                        updates["pause"] = None
            updated = self.store.update_run(run_id, only_open="state" in updates, **updates)
            if updated is None:
                updated = self._require_run(run_id)
            elif live is not None and "state" in updates:
                live.pause_event.clear()
            assert updated is not None
            op_id = new_wire_id("ctl")
            self._emit_event(
                run_id,
                kind="limits.revised",
                original_kind="limits.revised",
                payload={"revision": new_rev, "at_ms": utc_now_ms(), "pause": updated.get("pause")},
            )
            payload = build_run_limits(updated, operation_id=op_id)
            if idempotency_key:
                self.store.save_idempotency(scope, idempotency_key, req_hash, 200, payload)
        return 200, payload, False

    def send_message(
        self, run_id: str, *, kind: str, text: str, idempotency_key: str | None = None,
        recipient: str = "run",
    ) -> tuple[int, dict[str, Any], bool]:
        self._require_run(run_id)
        scope = f"POST:/v1/runs/{run_id}/messages"
        if not isinstance(recipient, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,47}", recipient):
            raise SwarmsHttpError(422, code="invalid_recipient", title="Invalid research recipient",
                                  detail="Use run, role:<role>, lane:<lane>, or an actor attempt ID.")
        req_hash = request_body_hash({"kind": kind, "text": text, **({"recipient": recipient} if recipient != "run" else {})})
        with self.store.idempotency_slot(scope, idempotency_key, req_hash) as (idem_status, cached):
            if idem_status == "conflict":
                raise SwarmsHttpError(
                    409,
                    code="idempotency_conflict",
                    title="Idempotency key conflict",
                    detail="Idempotency-Key was already used with a different request payload",
                )
            if idem_status == "replay" and cached is not None:
                return cached[0], cached[1], True

            if kind not in {"guidance", "directive", "question"}:
                raise SwarmsHttpError(
                    422, code="invalid_message", title="Invalid message kind", detail=f"Unsupported kind {kind!r}"
                )
            if not isinstance(text, str) or not text.strip() or "\0" in text or len(text.encode("utf-8")) > 8192:
                raise SwarmsHttpError(
                    422,
                    code="message_too_large" if isinstance(text, str) and len(text.encode("utf-8")) > 8192 else "invalid_message",
                    title="Invalid message text",
                    detail="Message text must be 1..8192 UTF-8 bytes without NUL",
                )

            msg_id, reply_id = new_wire_id("msg"), new_wire_id("msg")
            with self._lock:
                record = self._require_run(run_id)
                if kind in {"guidance", "directive"}:
                    record, live = self._execution_for_control(run_id)
                    if live is not None:
                        self._require_not_stopping(live)
                else:
                    live = self._live.get(run_id)
                research_dir = self.config.state_dir.resolve() / "runs" / run_id
                research_enabled = kind in {"guidance", "directive"} and (
                    (research_dir / BOARD_NAME).is_file()
                    or str(record.get("algorithm") or "") in {"autoresearch", "autoresearch-swarms", "ar-single", "ar-swarm"}
                )
                if recipient != "run" and not research_enabled:
                    raise SwarmsHttpError(422, code="targeted_message_unavailable", title="Targeted messaging unavailable",
                                          detail="Targeted delivery requires an AR research runtime.")
                msg_row = self.store.append_message(
                    run_id=run_id,
                    message_id=msg_id,
                    thread_id=str(record["thread_id"]),
                    author="customer",
                    kind=kind,
                    body={"kind": "available", "text": text, **({"recipient": recipient} if research_enabled else {})},
                    state={"kind": "accepted"},
                )
                if research_enabled:
                    research_dir.mkdir(parents=True, exist_ok=True)
                    ResearchBoard(research_dir).publish(msg_id, text, recipient=recipient)
                elif live is not None:
                    live.steering_messages.append(text)
            self._emit_event(
                run_id,
                kind="run.message.accepted",
                original_kind="run.message.accepted",
                payload={
                    "message_id": msg_id, "state": {"kind": "accepted"}, "author": "customer",
                    **({"recipient": recipient} if research_enabled else {}),
                },
            )
            self.store.append_message(
                run_id=run_id,
                message_id=reply_id,
                thread_id=str(record["thread_id"]),
                author="manager",
                kind="reply",
                body={"kind": "available", "text": f"Acknowledged {kind} for local run {run_id}."},
                state={"kind": "posted"},
                reply_to_message_id=msg_id,
            )
            self._emit_event(
                run_id,
                kind="run.message.posted",
                original_kind="run.message.posted",
                payload={
                    "message_id": reply_id,
                    "state": {"kind": "posted"},
                    "author": "manager",
                    "reply_to_message_id": msg_id,
                },
            )
            payload = build_run_message(msg_row)
            if idempotency_key:
                self.store.save_idempotency_once(scope, idempotency_key, req_hash, 201, payload)
            return 201, payload, False

    async def wait_for_run(self, run_id: str, *, timeout_seconds: int = 30) -> dict[str, Any]:
        """Wait up to `timeout_seconds` for terminal or paused run state."""
        self._require_run(run_id)
        deadline = time.monotonic() + max(1, min(300, int(timeout_seconds)))
        token = self._subscribe(run_id)
        try:
            while True:
                current = self._require_run(run_id)
                if self._is_terminal_for_observers(run_id, current):
                    return build_run_wait("terminal", current)
                if current["state"] == "paused":
                    return build_run_wait("paused", current)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return build_run_wait("timeout", current)
                token[1].clear()
                try:
                    await asyncio.wait_for(token[1].wait(), timeout=min(0.5, remaining))
                except TimeoutError:
                    continue
        finally:
            self._unsubscribe(run_id, token)

    async def subscribe_sse(
        self, run_id: str, *, last_event_id: str | None = None
    ) -> AsyncGenerator[str, None]:
        """Yield strict SSE `event` and `milestone` frames for `run_id`."""
        self._require_run(run_id)
        last_seq = parse_last_event_seq(last_event_id)
        token = self._subscribe(run_id)
        try:
            while True:
                while True:
                    events, has_more, _, _ = self.store.list_events(
                        run_id, limit=200, after_sequence=last_seq
                    )
                    for row in events:
                        last_seq = int(row["sequence"])
                        data_json = _sse_event_json(row)
                        yield f"id: {last_seq}\nevent: event\ndata: {data_json}\n\n"
                    if not has_more or not events:
                        break

                current = self.store.get_run(run_id)
                if current is None:
                    return
                if self._is_terminal_for_observers(run_id, current):
                    # Drain any tail events written concurrently with closeout before final milestones.
                    while True:
                        tail_events, tail_more, _, _ = self.store.list_events(
                            run_id, limit=200, after_sequence=last_seq
                        )
                        for row in tail_events:
                            last_seq = int(row["sequence"])
                            data_json = _sse_event_json(row)
                            yield f"id: {last_seq}\nevent: event\ndata: {data_json}\n\n"
                        if not tail_more or not tail_events:
                            break

                    milestone_names: list[str] = ["execution_closed"]
                    if current["accounting_final"]:
                        milestone_names.append("accounting_final")
                    if current["cleanup_complete"]:
                        milestone_names.append("cleanup_complete")
                    last_idx = len(milestone_names) - 1
                    for sub, m_name in enumerate(milestone_names, start=1):
                        m_payload = build_run_milestone(
                            current, milestone=m_name, final=(sub - 1 == last_idx)
                        )
                        m_json = json.dumps(m_payload, separators=(",", ":"), allow_nan=False)
                        yield f"id: {last_seq}.{sub}\nevent: milestone\ndata: {m_json}\n\n"
                    return

                token[1].clear()
                try:
                    await asyncio.wait_for(token[1].wait(), timeout=1.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self._unsubscribe(run_id, token)
