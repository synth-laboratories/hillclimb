"""Wait for a terminal receipt from the daemon that owns the named run."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time

from ..client import READ_TIMEOUT_SECONDS, HillclimbError, Run
from ..logs import RunStatusKind, TERMINAL_STATUSES, headless_exit_code, open_run_client
from ..settled_run import read_settled_snapshot
from .follow import _result


def wait_for_run(arguments: argparse.Namespace) -> int:
    timeout = arguments.timeout
    deadline = None if timeout is None else time.monotonic() + timeout
    schema = "hillclimb.cli.wait.v1"
    run_id = str(arguments.run_id)
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        _result({"schema_version": schema, "run_id": run_id, "error": {
            "code": "invalid_timeout", "next_action": "Pass a positive finite --timeout in seconds."}})
        return 2
    while True:
        remaining = READ_TIMEOUT_SECONDS if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            _result({"schema_version": schema, "run_id": run_id, "error": {
                "code": "wait_timeout", "next_action": "Repeat wait to check this run."}})
            return 75
        try:
            with open_run_client(run_id=arguments.run_id, directory=arguments.directory,
                                 timeout=min(remaining, READ_TIMEOUT_SECONDS)) as client:
                status = client.status()
        except HillclimbError:
            if deadline is not None and deadline - time.monotonic() <= 0:
                # The status call ran out the caller's --timeout: that is a wait timeout,
                # not evidence that the daemon is unavailable.
                _result({"schema_version": schema, "run_id": run_id, "error": {
                    "code": "wait_timeout", "next_action": "Repeat wait to check this run."}})
                return 75
            # Craftax exits at settlement. Its final checkpoint can outlive the socket.
            run = Run.locate(arguments.run_id, arguments.directory)
            remaining = READ_TIMEOUT_SECONDS if deadline is None else deadline - time.monotonic()
            status = None
            if remaining > 0 and not (run.directory / "ledger.sqlite").is_file():
                snapshot = read_settled_snapshot(run.directory, run.run_id)
                if snapshot is not None:
                    status = dict(snapshot.status)
            if status is None and remaining > 0 and (run.directory / "ledger.sqlite").is_file():
                try:
                    raw = subprocess.check_output(
                        [arguments.daemon, "status", "--directory", str(run.directory), "--run-id", run_id],
                        stderr=subprocess.PIPE, timeout=min(remaining, READ_TIMEOUT_SECONDS),
                    )
                    status = json.loads(raw)
                except (OSError, subprocess.SubprocessError, ValueError):
                    status = None
            if not isinstance(status, dict) or status.get("status") not in TERMINAL_STATUSES:
                _result({"schema_version": schema, "run_id": run_id, "error": {
                    "code": "status_unavailable",
                    "next_action": "Check the run daemon and repeat wait."}})
                return 75
        if status.get("run_id") != run_id or status.get("status") not in set(RunStatusKind):
            _result({"schema_version": schema, "run_id": run_id, "error": {
                "code": "invalid_status_receipt", "next_action": "Verify the daemon build and run ID."}})
            return 5
        if status["status"] in TERMINAL_STATUSES:
            _result({"schema_version": schema, "run_id": run_id, "summary": status})
            return headless_exit_code(status)
        delay = 0.25 if deadline is None else min(0.25, max(0.0, deadline - time.monotonic()))
        time.sleep(delay)
