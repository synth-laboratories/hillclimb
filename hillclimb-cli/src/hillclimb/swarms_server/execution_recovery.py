"""Recover gateway execution from retained worker and lease evidence."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..autoresearch.sandboxes.docker_sb import (
    find_created_docker_container,
    recover_docker_leases,
)
from ..autoresearch.temper_checkpoint import (
    AttemptState,
    TemperCheckpointError,
    attempt_states,
    has_checkpoint,
    load_checkpoint,
)
from ..client import Client, HillclimbError
from ..launcher import ReleaseAlgorithmRefusal
from ..removed_knobs import strip_stored_rounds
from ..request import TargetKind
from ..research_work import ResearchBoard
from ..sdk.campaign import Campaign
from .executor import LiveRun
from .limit_watchdog import LimitStopEvidenceError
from .store import LeaseRecoveryError
from .wire import SwarmsHttpError

if TYPE_CHECKING:
    from .manager import RunManager

__all__ = ["recover_executions"]


def recover_executions(manager: RunManager, state_dir: Path) -> None:
    docker_leases = manager.store.interrupted_docker_leases()
    for run_id in dict.fromkeys((*manager.store.interrupted_executions(), *docker_leases)):
        run = manager.store.get_run(run_id)
        assert run is not None
        execution_closed = bool(run["execution_closed"])
        held = run["state"] == "in_doubt"
        limit_stop = None
        if not execution_closed and not held:
            try:
                limit_stop = manager.store.retained_limit_stop(run_id)
            except LimitStopEvidenceError as error:
                manager._mark_owner_unavailable(run_id, f"Limit stop recovery refused: {error}")
                held = True
        try:
            recoverable = not (execution_closed or held) and has_checkpoint(state_dir / "runs" / run_id)
        except (OSError, sqlite3.Error):
            manager._mark_owner_unavailable(run_id, "The durable Temper journal could not be read")
            continue
        if leases := docker_leases.get(run_id):
            try:
                if any(container_id is None for _, container_id in leases):
                    for name, daemon_id in manager.store.unbound_docker_leases(run_id):
                        container_id = find_created_docker_container(run_id, daemon_id=daemon_id, name=name)
                        if container_id is not None:
                            manager.store.bind_recovered_docker_lease(
                                run_id, name=name, daemon_id=daemon_id, container_id=container_id,
                            )
                    leases = manager.store.interrupted_docker_leases(run_id)[run_id]
                cleanup = manager.store.prepare_docker_recovery(run_id, leases)
                if not recover_docker_leases(run_id, leases):
                    manager._mark_owner_unavailable(run_id, "Previous Docker leases could not be reconciled")
                    continue
                if execution_closed or held:
                    manager.store.confirm_interrupted_docker_cleanup(run_id, intent_id=cleanup)
                    continue
                if not recoverable:
                    settlement = manager.store.settle_recovered_docker_run(run_id, intent_id=cleanup)
                    if settlement is not None:
                        manager._observe_committed_event(settlement)
                    continue
                manager.store.confirm_interrupted_docker_cleanup(run_id, intent_id=cleanup)
            except LeaseRecoveryError as error:
                manager._mark_owner_unavailable(run_id, str(error))
                continue
        if held:
            continue
        try:
            ResearchBoard(state_dir / "runs" / run_id).state()
        except (OSError, ValueError, sqlite3.Error) as error:
            manager._mark_owner_unavailable(run_id, f"Research board recovery refused: {error}")
            continue
        if not (
            _recover_native_execution(manager, run_id, state_dir, limit_stop=limit_stop)
            or _recover_temper_execution(manager, run_id, state_dir, recoverable=recoverable, limit_stop=limit_stop)
        ):
            manager._mark_owner_unavailable(run_id, "Gateway restarted before execution closed")

def _recover_temper_execution(
    manager: RunManager, run_id: str, state_dir: Path, *, recoverable: bool, limit_stop: str | None,
) -> bool:
    """Start a committed queue entry or resume a Temper checkpoint."""
    record = manager.store.get_run(run_id)
    if record is None:
        return False
    queued = record["state"] == "queued" and bool(manager.store.events_of_kind(run_id, "run.queued"))
    if not (recoverable or queued):
        return False
    v2_body = strip_stored_rounds((record.get("config") or {}).get("run_request_v2"))
    if not queued and not isinstance(v2_body, Mapping):
        return False
    metadata = record.get("metadata") or {}
    is_loopback = bool(metadata.get("loopback"))
    plan = None
    if isinstance(v2_body, Mapping):
        try:
            _, plan, _ = manager._resolve_v2_launch(v2_body)
            pinned_digest = metadata.get("plan_digest_sha256")
            if pinned_digest is not None and pinned_digest != plan.plan_digest_sha256:
                raise TemperCheckpointError(
                    "temper_checkpoint_mismatch", "The admitted plan cannot be reconstructed",
                )
            if recoverable:
                run_dir = state_dir / "runs" / run_id
                checkpoint = load_checkpoint(run_dir, run_id=record["hillclimb_run_id"], plan=plan)
                if checkpoint is None:
                    raise TemperCheckpointError("temper_checkpoint_invalid", "Committed checkpoint disappeared")
                attempts = attempt_states(run_dir)
        except (TemperCheckpointError, SwarmsHttpError, ReleaseAlgorithmRefusal, OSError, sqlite3.Error) as error:
            manager._mark_owner_unavailable(run_id, f"Temper recovery refused: {error}")
            return True
        if recoverable and not is_loopback and (
            checkpoint.flags.get("metered_spend_unknown")
            or any(
                attempts.get(lane.slot_index) is not AttemptState.PLANNED
                for lane in checkpoint.machine.active_lanes
            )
            or checkpoint.machine.phase.is_terminal
            or plan.target is not None and plan.target.kind is TargetKind.HARBOR and (
                plan.sandbox_backend != "docker"
                or Path(plan.target.workspace or "").name == "craftax-classic-rust-policy-v1"
            )
        ):
            manager._mark_owner_unavailable(
                run_id,
                "Paid Temper work requires reconciled provider and verifier receipts before resume",
            )
            return True
    sandbox_id = manager.store.execution_sandbox_id(run_id)
    if sandbox_id is None or not manager.store.adopt_temper_execution(run_id, manager._owner_id):
        return False
    live = LiveRun(run_id=run_id, resume_checkpoint=recoverable)
    _restore_execution_controls(live, record, limit_stop=limit_stop)
    manager._emit_event(
        run_id, kind="run.execution_recovered",
        payload={"backend": "temper" if recoverable else "gateway",
                 "recovery": "checkpoint" if recoverable else "queued"},
    )
    manager._start_worker(live, sandbox_id, is_loopback, plan)
    return True

def _restore_execution_controls(
    live: LiveRun, record: Mapping[str, Any], *, limit_stop: str | None,
) -> None:
    control = record.get("control") or {}
    cancelled = record["state"] == "cancelling" or (
        control.get("command") == "cancel" and control.get("state") == "accepted"
    )
    if limit_stop is not None:
        live.limit_stop_reason = limit_stop
    if limit_stop is not None or cancelled:
        live.stop_event.set()
    elif record["state"] in {"pausing", "paused"}:
        live.pause_event.set()

def _recover_native_execution(manager: RunManager, run_id: str, state_dir: Path, *, limit_stop: str | None) -> bool:
    lease = manager.store.native_daemon(run_id)
    record = manager.store.get_run(run_id)
    if lease is None or record is None:
        return False
    socket_path, pid = lease
    sandbox_id = manager.store.execution_sandbox_id(run_id)
    if sandbox_id is None:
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
            gateway_state = "cancelling" if limit_stop is not None else record["state"]
            status = _reopen_verified_native_checkpoint(campaign, pid, gateway_state)
            reopened = True
        if status.get("run_id") != uuid:
            return False
        observed_pid = status.get("pid")
        if type(observed_pid) is not int or observed_pid <= 0 or (not reopened and observed_pid != pid):
            return False
    except (HillclimbError, OSError, ValueError, sqlite3.Error):
        return False
    if not manager.store.adopt_native_execution(run_id, manager._owner_id, previous_pid=pid, pid=observed_pid):
        return False
    live = LiveRun(
        run_id=run_id, native_campaign=campaign,
        native_wall_policy=status.get("gateway_wall_policy") is True,
    )
    if status.get("status") not in {"completed", "cancelled"}:
        _restore_execution_controls(live, record, limit_stop=limit_stop)
    payload = {"backend": "native_daemon"}
    if reopened:
        payload["recovery"] = "checkpoint"
    manager._emit_event(run_id, kind="run.execution_recovered", payload=payload)
    manager._start_worker(live, sandbox_id, False, None)
    return True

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
