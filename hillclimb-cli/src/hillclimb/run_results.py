"""Read the native result projection after the campaign daemon exits."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import subprocess

from uuid import UUID

from .client import READ_TIMEOUT_SECONDS

RESULTS_SCHEMA = "hillclimb.cli.results.v1"


# Native result.json includes optimizer history. Read a bounded, regular run-local
# report and expose only the fields tied to the committed checkpoint.
MAX_REPORT_BYTES = 32 * 1024 * 1024
COST_FIELDS = ("reported_spend_micros", "charged_micros", "reserved_micros",
               "in_doubt_micros", "unknown_cost_ops")


def _projection(directory: Path, summary: dict) -> dict:
    champion = summary.get("frozen_policy")
    result = {
        "champion": champion,
        "held_out": None,
        "cost": {key: summary.get(key) for key in COST_FIELDS},
        "receipt_paths": {"ledger": str(directory / "ledger.sqlite"), "result": None},
    }
    path = directory / "result.json"
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return result
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_REPORT_BYTES:
            raise ValueError("invalid native report file")
        raw = stream.read(MAX_REPORT_BYTES + 1)
    if len(raw) > MAX_REPORT_BYTES:
        raise ValueError("native report exceeds bound")
    report = json.loads(raw)
    termination = report.get("termination") if isinstance(report, dict) else None
    if not isinstance(termination, dict) or any(
        summary.get(key) != termination.get(key)
        for key in ("run_id", "status", "frozen_policy", "controller_identity", "epoch")
    ):
        raise ValueError("native report and committed checkpoint disagree")
    held_out = report.get("held_out")
    if not isinstance(held_out, dict) or not isinstance(held_out.get("pairs"), list):
        raise ValueError("missing native paired results")
    interval = held_out.get("paired_ci_95")
    if interval is not None:
        if not isinstance(interval, dict):
            raise ValueError("invalid native paired interval")
        bounds = [interval.get(key) for key in ("lower", "upper")]
        if (not isinstance(interval.get("method"), str) or not interval["method"]
                or type(interval.get("n")) is not int or interval["n"] < 2
                or interval["n"] != len(held_out["pairs"])
                or not all(type(value) in (float, int) and math.isfinite(value) for value in bounds)
                or bounds[0] > bounds[1]):
            raise ValueError("invalid native paired interval")
    result["held_out"] = {key: held_out.get(key) for key in ("pairs", "mean_delta", "paired_ci_95")}
    result["receipt_paths"]["result"] = str(path)
    return result


def result_receipt(directory: Path, run_id: UUID, *, daemon: str, immutable_backup: bool = False) -> tuple[dict, int]:
    identity = str(run_id)
    envelope = {"schema_version": RESULTS_SCHEMA, "run_id": identity}
    try:
        raw = subprocess.check_output(
            [daemon, "results", "--directory", str(directory), "--run-id", identity,
             *(["--immutable-backup"] if immutable_backup else [])],
            stderr=subprocess.PIPE, timeout=READ_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        code = "daemon_not_installed"
    except subprocess.TimeoutExpired:
        code = "results_timeout"
    except (OSError, subprocess.CalledProcessError):
        code = "results_read_failed"
    else:
        try:
            summary = json.loads(raw)
        except (UnicodeDecodeError, ValueError):
            summary = None
        if (isinstance(summary, dict) and summary.get("run_id") == identity
                and isinstance(summary.get("status"), str) and "heldout" in summary):
            try:
                projection = _projection(directory, summary)
            except (ValueError, OSError, OverflowError, RecursionError):
                code = "invalid_results_receipt"
            else:
                return {**envelope, "summary": summary, **projection}, 0
        code = "invalid_results_receipt"
    guidance = {
        "daemon_not_installed": "Install the platform wheel containing the native daemon.",
        "results_timeout": "Check storage availability and repeat results with the same run ID.",
        "results_read_failed": "Verify the directory and CAS. For a frozen SQLite backup use --immutable-backup.",
        "invalid_results_receipt": "Verify that the daemon, ledger and native report belong to the same run.",
    }
    return {**envelope, "error": {"code": code, "next_action": guidance[code]}}, 75
