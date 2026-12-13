"""`hillclimb cancel`: a run that already finished is a typed, successful no-op (J9)."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping
from typing import Optional
from uuid import UUID, uuid4

from ..client import READ_TIMEOUT_SECONDS, Client, Command, DaemonNotRunning, HillclimbError, Run
from ..logs import HttpClient
from ..run_results import result_receipt
from ..settled_run import read_settled_snapshot
from ..typed_errors import ErrorCode
from .follow import _result


def _offline_status(daemon: str, run: Run, immutable_backup: bool = False) -> dict[str, object]:
    """Read a run's durable status offline from a settled local snapshot or native daemon."""
    directory = run.directory
    has_temper = (directory / "temper_journal.sqlite").exists() or (directory / "temper_journal.sqlite").is_symlink()
    has_ledger = (directory / "ledger.sqlite").exists() or (directory / "ledger.sqlite").is_symlink()
    has_fixture = (directory / "fixture-summary.json").exists()
    has_local_docs = (
        (directory / "receipt.json").exists()
        or (directory / "receipt.json").is_symlink()
        or (directory / "status.json").exists()
        or (directory / "status.json").is_symlink()
    )
    if has_temper or (not has_ledger and not has_fixture and has_local_docs):
        snapshot = read_settled_snapshot(directory, run.run_id)
        if snapshot is not None:
            from ..proposer_guidance import (
                attach_proposer_guidance_fields,
                read_run_dir_proposer_guidance,
            )

            out = dict(snapshot.status)
            return attach_proposer_guidance_fields(
                out,
                sources=[snapshot.receipt, read_run_dir_proposer_guidance(directory)],
            )
        if has_temper:
            from ..autoresearch.temper_results import read_temper_summary

            return read_temper_summary(directory, run.run_id, immutable_backup=immutable_backup)
        raise DaemonNotRunning(run.run_id)
    receipt = subprocess.run(
        [
            daemon,
            "status",
            "--directory",
            str(directory),
            "--run-id",
            str(run.run_id),
            *(["--immutable-backup"] if immutable_backup else []),
        ],
        check=True, capture_output=True, timeout=READ_TIMEOUT_SECONDS,
    )
    status = json.loads(receipt.stdout)
    if (
        isinstance(status, dict)
        and status.get("status") in _FINISHED_STATUSES
        and "heldout" not in status
    ):
        res, code = result_receipt(
            directory, run.run_id, daemon=daemon, immutable_backup=immutable_backup,
        )
        if code == 0:
            summary = res.get("summary")
            if isinstance(summary, Mapping):
                status["heldout"] = summary.get("heldout")
                if "seed_heldout" in summary and "seed_heldout" not in status:
                    status["seed_heldout"] = summary["seed_heldout"]
                if "dev" in summary and "dev" not in status:
                    status["dev"] = summary["dev"]
                if "heldout_status" in summary and "heldout_status" not in status:
                    status["heldout_status"] = summary["heldout_status"]
                if "heldout_error" in summary and "heldout_error" not in status:
                    status["heldout_error"] = summary["heldout_error"]
                if "proposer_guidance" in summary and "proposer_guidance" not in status:
                    status["proposer_guidance"] = summary["proposer_guidance"]
                if "proposer_guidance_sha256" in summary and "proposer_guidance_sha256" not in status:
                    status["proposer_guidance_sha256"] = summary["proposer_guidance_sha256"]
            if res.get("held_out") is not None and "held_out" not in status:
                status["held_out"] = res["held_out"]
    if isinstance(status, dict):
        from ..proposer_guidance import (
            attach_proposer_guidance_fields,
            read_run_dir_proposer_guidance,
        )

        attach_proposer_guidance_fields(status, sources=[read_run_dir_proposer_guidance(directory)])
    return status


# A cancel on a run in one of these states has nothing to stop. `in_doubt` is excluded:
# a held run needs reconcile/resume, and its cancel refusal must stay visible.
_FINISHED_STATUSES = frozenset({"cancelled", "completed", "failed", "cap_reached"})


def _cancel_finished_receipt(status: Mapping[str, object], run_id: UUID) -> Optional[dict[str, object]]:
    """The idempotent cancel receipt for a run that already finished, else None."""
    if status.get("status") not in _FINISHED_STATUSES:
        return None
    return {
        "schema_version": "hillclimb.cli.cancel.v1",
        "run_id": str(run_id),
        "code": ErrorCode.RUN_ALREADY_FINISHED,
        "status": status.get("status"),
        "message": f"Run {run_id} already finished ({status.get('status')}); nothing to cancel.",
        "next_action": f"Read its outcome with `hillclimb results {run_id}`; "
        f"`hillclimb daemon stop {run_id}` releases a daemon that is still up.",
    }


def _cancel(client: Client | HttpClient, run: Optional[Run], run_id: UUID, arguments: argparse.Namespace) -> None:
    """Cancel a run; a run that already finished is a typed, successful no-op (J9)."""
    try:
        receipt = client.command(
            Command.CANCEL, op_id=arguments.op_id or uuid4(), expected_epoch=arguments.expected_epoch
        )
    except DaemonNotRunning:
        if run is None:
            raise
        try:
            status = _offline_status(arguments.daemon, run)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            raise DaemonNotRunning(run_id) from error
        finished = _cancel_finished_receipt(status, run_id)
        if finished is None:
            raise
        _result(finished)
        return
    except HillclimbError as refusal:
        # The daemon refused the cancel: report a finished run by its state, not the HTTP text.
        try:
            status = dict(client.status())
        except HillclimbError as error:
            raise refusal from error
        finished = _cancel_finished_receipt(status, run_id)
        if finished is None:
            raise
        _result(finished)
        return
    _result(receipt)
