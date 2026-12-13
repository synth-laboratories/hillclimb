"""Read the native result projection after the campaign daemon exits."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat
import sqlite3
import subprocess
from typing import TypeGuard

from uuid import UUID

from .client import LaunchRefusal, READ_TIMEOUT_SECONDS
from .settled_run import read_verified_receipt

RESULTS_SCHEMA = "hillclimb.cli.results.v1"
ATTEMPTS_AFTER_MAX = (1 << 63) - 1
ATTEMPTS_AFTER_ERROR = "attempts_after must be a non-negative signed 64-bit integer"


def is_attempt_cursor(value: object) -> TypeGuard[int]:
    """Validate a slot index before binding it as a SQLite INTEGER."""
    return type(value) is int and 0 <= value <= ATTEMPTS_AFTER_MAX


# Native result.json includes optimizer history. Read a bounded, regular run-local
# report and expose only the fields tied to the committed checkpoint.
MAX_REPORT_BYTES = 32 * 1024 * 1024
COST_FIELDS = ("reported_spend_micros", "charged_micros", "reserved_micros",
               "in_doubt_micros", "unknown_cost_ops")
_NOT_READY = {
    "code": "results_not_ready",
    "next_action": "The run has not committed a checkpoint yet. Retry results with the same run ID shortly.",
}


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _paired_mean(pairs: list[object], key: str) -> float | None:
    if not pairs:
        return None
    values: list[float] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            return None
        score = _finite_number(pair.get(key))
        if score is None:
            return None
        values.append(score)
    return sum(values) / len(values)


def _overlay_receipt_heldout(directory: Path, summary: dict, result: dict) -> dict:
    """Attach verified v2 `receipt.json` held-out results when a native report is absent."""
    receipt_path = directory / "receipt.json"
    if not (receipt_path.exists() or receipt_path.is_symlink()):
        return summary
    receipt = read_verified_receipt(directory, UUID(str(summary["run_id"])))
    if receipt is None:
        return summary
    if receipt.get("status") != summary.get("status"):
        raise ValueError("run receipt and committed checkpoint disagree on status")
    frozen = summary.get("frozen_policy")
    receipt_champ = receipt.get("champion_policy_id")
    if frozen is not None and receipt_champ is not None and frozen != receipt_champ:
        raise ValueError("run receipt and committed checkpoint disagree on champion")
    updated = dict(summary)
    receipt_heldout = _finite_number(receipt.get("heldout_score"))
    summary_heldout = _finite_number(updated.get("heldout"))
    if summary_heldout is not None and receipt_heldout is not None:
        if not math.isclose(summary_heldout, receipt_heldout, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("run receipt and committed checkpoint disagree on heldout")
    elif summary_heldout is None and receipt_heldout is not None:
        updated["heldout"] = receipt_heldout
    receipt_seed_heldout = _finite_number(receipt.get("seed_heldout_score"))
    if receipt_seed_heldout is not None and updated.get("seed_heldout") is None:
        updated["seed_heldout"] = receipt_seed_heldout
    if "heldout_status" in receipt and "heldout_status" not in updated:
        updated["heldout_status"] = receipt["heldout_status"]
    if "heldout_error" in receipt and "heldout_error" not in updated:
        updated["heldout_error"] = receipt["heldout_error"]
    from .proposer_guidance import attach_proposer_guidance_fields, read_run_dir_proposer_guidance

    attach_proposer_guidance_fields(
        updated,
        sources=[receipt, read_run_dir_proposer_guidance(directory)],
    )
    if result["champion"] is None and isinstance(receipt_champ, str):
        result["champion"] = receipt_champ
    result["receipt_paths"]["result"] = str(receipt_path)
    return updated


def _projection(directory: Path, summary: dict) -> tuple[dict, dict]:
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
        if path.is_symlink():
            raise ValueError("invalid native report file") from None
        return _overlay_receipt_heldout(directory, summary, result), result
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
    updated = summary
    if updated.get("heldout") is None:
        champ_mean = _paired_mean(held_out["pairs"], "champion")
        if champ_mean is not None:
            updated = {**updated, "heldout": champ_mean}
            seed_mean = _paired_mean(held_out["pairs"], "seed")
            if seed_mean is not None and updated.get("seed_heldout") is None:
                updated["seed_heldout"] = seed_mean
    return updated, result


def _standalone_receipt_envelope(directory: Path, run_id: UUID, envelope: dict) -> tuple[dict, int]:
    """Build a `hillclimb.cli.results.v1` envelope directly from a standalone SDK `receipt.json`."""
    try:
        receipt = read_verified_receipt(directory, run_id)
    except (LaunchRefusal, ValueError, OSError, OverflowError, RecursionError, KeyError, TypeError):
        return {**envelope, "error": {
            "code": "invalid_results_receipt",
            "next_action": "Verify that the standalone run receipt belongs to this run.",
        }}, 75
    if receipt is None:
        return {**envelope, "error": dict(_NOT_READY)}, 75
    spent = receipt.get("spent_usd_micros")
    spent_val = spent.get("value") if isinstance(spent, dict) and spent.get("state") in ("measured", "known") else None
    summary: dict[str, object] = {
        "run_id": str(run_id),
        "status": receipt["status"],
        "algorithm_id": receipt.get("algorithm"),
        "heldout": receipt.get("heldout_score"),
        "seed_heldout": receipt.get("seed_heldout_score"),
        "dev": receipt.get("best_score"),
        "best_score": receipt.get("best_score"),
        "seed_score": receipt.get("seed_score"),
        "champion_policy_id": receipt.get("champion_policy_id"),
        "frozen_policy": receipt.get("champion_policy_id"),
        "spent_usd_micros": spent,
        "stop_reason": receipt.get("stop_reason"),
        "steps": receipt.get("steps"),
        "metric_calls": receipt.get("metric_calls"),
        "receipt_available": True,
    }
    if "heldout_status" in receipt:
        summary["heldout_status"] = receipt["heldout_status"]
    if "heldout_error" in receipt:
        summary["heldout_error"] = receipt["heldout_error"]
    from .proposer_guidance import attach_proposer_guidance_fields, read_run_dir_proposer_guidance

    attach_proposer_guidance_fields(
        summary,
        sources=[receipt, read_run_dir_proposer_guidance(directory)],
    )
    receipt_path = str(directory / "receipt.json")
    return {
        **envelope,
        "summary": summary,
        "champion": receipt.get("champion_policy_id"),
        "held_out": None,
        "cost": {"reported_spend_micros": spent_val},
        "receipt_paths": {"ledger": receipt_path, "result": receipt_path},
    }, 0


def result_receipt(directory: Path, run_id: UUID, *, daemon: str, immutable_backup: bool = False,
                   attempts_after: int | None = None) -> tuple[dict, int]:
    """Return the results envelope; ``attempts_after`` pages a Temper attempt journal."""
    identity = str(run_id)
    envelope = {"schema_version": RESULTS_SCHEMA, "run_id": identity}
    if attempts_after is not None and not is_attempt_cursor(attempts_after):
        return {**envelope, "error": {
            "code": "invalid_results_receipt",
            "next_action": f"{ATTEMPTS_AFTER_ERROR}. Use the previous page's attempts_next_after.",
        }}, 75
    from .autoresearch.temper_results import TEMPER_JOURNAL, TemperResultsNotReady, read_temper_summary

    journal = directory / TEMPER_JOURNAL
    if journal.exists() or journal.is_symlink():
        try:
            summary = read_temper_summary(directory, run_id, immutable_backup=immutable_backup,
                                          attempts_after=attempts_after)
        except TemperResultsNotReady:
            return {**envelope, "error": dict(_NOT_READY)}, 75
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RecursionError):
            return {**envelope, "error": {
                "code": "invalid_results_receipt",
                "next_action": "Verify the registered Temper checkpoint and attempt journal.",
            }}, 75
        spent = summary.get("spent_usd_micros")
        return {
            **envelope, "summary": summary, "champion": summary.get("champion_policy_id"),
            "held_out": None, "cost": {
                "reported_spend_micros": spent.get("value") if isinstance(spent, dict) else None,
            },
            "receipt_paths": {"ledger": str(journal), "result": str(directory / "receipt.json")
                              if summary["receipt_available"] else None},
        }, 0
    if not directory.is_dir() or not any(directory.iterdir()):
        # A queued run has a registered directory but no journal, ledger or report yet.
        return {**envelope, "error": dict(_NOT_READY)}, 75
    if attempts_after is not None:
        return {**envelope, "error": {
            "code": "attempt_pages_unavailable",
            "next_action": "Only Temper runs page attempts. Repeat results without --attempts-after.",
        }}, 75
    receipt_file = directory / "receipt.json"
    if (
        (receipt_file.exists() or receipt_file.is_symlink())
        and not (directory / "ledger.sqlite").exists()
        and not (directory / "fixture-summary.json").exists()
    ):
        return _standalone_receipt_envelope(directory, run_id, envelope)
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
                projected_summary, projection = _projection(directory, summary)
            except (LaunchRefusal, ValueError, OSError, OverflowError, RecursionError, KeyError, TypeError):
                code = "invalid_results_receipt"
            else:
                return {**envelope, "summary": projected_summary, **projection}, 0
        code = "invalid_results_receipt"
    guidance = {
        "daemon_not_installed": "Install the platform wheel containing the native daemon.",
        "results_timeout": "Check storage availability and repeat results with the same run ID.",
        "results_read_failed": "Verify the directory and CAS. For a frozen SQLite backup use --immutable-backup.",
        "invalid_results_receipt": "Verify that the daemon, ledger and native report belong to the same run.",
    }
    return {**envelope, "error": {"code": code, "next_action": guidance[code]}}, 75
