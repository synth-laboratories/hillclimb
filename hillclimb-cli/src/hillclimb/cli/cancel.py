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
from ..typed_errors import ErrorCode
from .follow import _result


def _offline_status(daemon: str, run: Run, immutable_backup: bool = False) -> dict[str, object]:
    """Read a run's durable status through the daemon binary, without a live daemon."""
    receipt = subprocess.run(
        [
            daemon,
            "status",
            "--directory",
            str(run.directory),
            "--run-id",
            str(run.run_id),
            *(["--immutable-backup"] if immutable_backup else []),
        ],
        check=True, capture_output=True, timeout=READ_TIMEOUT_SECONDS,
    )
    return json.loads(receipt.stdout)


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
