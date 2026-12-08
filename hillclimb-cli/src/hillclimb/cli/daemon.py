"""Inspect and gracefully stop the daemon bound to a particular local run."""

from __future__ import annotations

import argparse
import stat
import time

from ..client import Client, HillclimbError, Run, RunNotFound
from .follow import _result


def _socket_present(run: Run) -> bool:
    try:
        mode = run.socket.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISSOCK(mode):
        raise HillclimbError("expected the private daemon socket")
    return True


def lifecycle(arguments: argparse.Namespace) -> int:
    run = Run.locate(arguments.run_id, arguments.directory)
    receipt = {"schema_version": "hillclimb.cli.daemon.v1", "run_id": str(run.run_id)}
    if not _socket_present(run):
        if not run.directory.is_dir():
            # No socket and no run directory: a mistyped ID must not read as a clean stop.
            raise RunNotFound(run.run_id, run.directory)
        _result({**receipt, "daemon_state": "stopped"})
        return 0
    with Client(run) as client:
        status = client.status()
        if status.get("run_id") != str(run.run_id) or status.get("directory") != str(run.directory):
            _result({**receipt, "error": {"code": "daemon_identity_mismatch",
                     "next_action": "Verify --directory and the requested run ID."}})
            return 5
        if arguments.daemon_action == "status":
            _result({**receipt, "daemon_state": "running", "summary": status})
            return 0
        ack = client.stop_daemon(run.run_id)
        if ack.get("run_id") != str(run.run_id) or ack.get("daemon_state") != "stopping":
            raise HillclimbError("invalid daemon shutdown acknowledgement")
    deadline = time.monotonic() + 10
    while _socket_present(run):
        if time.monotonic() >= deadline:
            _result({**receipt, "error": {"code": "shutdown_pending",
                     "next_action": "Repeat daemon status for this run."}})
            return 75
        time.sleep(0.05)
    _result({**receipt, "daemon_state": "stopped"})
    return 0
