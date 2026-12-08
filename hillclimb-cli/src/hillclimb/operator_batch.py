"""Durable API batch jobs for nonblocking AR project work."""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import httpx

from . import launcher
from .batch_provider import POLICIES, BatchProvider, cost_micros
from .client import HillclimbError
from .operator_glyph import OperatorError, operator_root, read_fold
from .operator_projects import show_project
from .operator_spend import SpendReceiptSink, compile_spend_policy
from .provider_auth import PROVIDERS, resolve_project_key
from .subscription import SubscriptionError

__all__ = ["JOB_KINDS", "advance", "submit"]

JOB_KINDS = ("heldout_rescore", "judge", "report_draft", "wiki_maintenance")
_MAX_REQUEST_BYTES = 256 * 1024
_TERMINAL = ("completed", "failed", "cancelled")


def _error(code: str, hint: str, exit_code: int = 2) -> OperatorError:
    return OperatorError(code, hint, exit_code=exit_code)


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _entries(source: Path) -> tuple[list[dict], str]:
    try:
        with source.open("rb") as stream:
            data = stream.read(_MAX_REQUEST_BYTES + 1)
        if len(data) > _MAX_REQUEST_BYTES:
            raise ValueError
        rows = json.loads(data)
    except (OSError, UnicodeError, ValueError):
        raise _error("batch_input_invalid", "Use a JSON array under 256 KiB.") from None
    if not isinstance(rows, list) or not 1 <= len(rows) <= 128:
        raise _error("batch_input_invalid", "Supply between 1 and 128 text requests.")
    ids = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "text", "max_output_tokens"}
            or not isinstance(row["id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["id"])
            or row["id"] in ids
            or not isinstance(row["text"], str)
            or not row["text"].strip()
            or type(row["max_output_tokens"]) is not int
            or not 1 <= row["max_output_tokens"] <= 4096
        ):
            raise _error(
                "batch_input_invalid",
                "Every request needs a unique id, text and output token limit (1–4096).",
            )
        try:
            row["text"].encode()
        except UnicodeError:
            raise _error(
                "batch_input_invalid", "Request text must be valid Unicode."
            ) from None
        ids.add(row["id"])
    return rows, sha256(_encode(rows).encode()).hexdigest()


def _batch_config(project: dict) -> dict:
    options = project["config"].get("autoresearch", {})
    config = options.get("batch") if isinstance(options, dict) else None
    if not isinstance(config, dict) or set(config) != {
        "provider",
        "kinds",
        "max_wall_seconds",
        "max_charge_micros",
    }:
        raise _error(
            "batch_config_invalid",
            "Configure [autoresearch.batch] with provider, kinds, max_wall_seconds and max_charge_micros.",
        )
    provider = config["provider"]
    kinds = config["kinds"]
    if (
        not isinstance(provider, str)
        or provider not in POLICIES
        or not isinstance(kinds, list)
        or not kinds
        or any(kind not in JOB_KINDS for kind in kinds)
        or type(config["max_wall_seconds"]) is not int
        or not 1 <= config["max_wall_seconds"] <= POLICIES[provider].window_seconds
        or type(config["max_charge_micros"]) is not int
        or config["max_charge_micros"] <= 0
    ):
        raise _error(
            "batch_config_invalid",
            "Use a supported batch provider, deferred job kinds and positive wall and charge limits.",
        )
    return config


@contextmanager
def _job(project_id: UUID, job_id: UUID):
    directory = operator_root() / "projects" / str(project_id) / "batches"
    if not directory.parent.is_dir():
        raise _error("project_not_found", "Unknown local AR project.")
    directory.mkdir(mode=0o700, exist_ok=True)
    journal = directory / f"{job_id}.json"
    fd = os.open(
        directory / f"{job_id}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with journal.open(encoding="utf-8") as stream:
                saved = json.load(stream)
        except FileNotFoundError:
            saved = None
        except (UnicodeError, ValueError):
            raise _error(
                "batch_journal_invalid", "Batch journal is unreadable.", 75
            ) from None
        yield journal, saved


def _save(path: Path, job: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(_encode(job) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _provider(job: dict, project: dict, env_file: Path | None, *, timeout: float = 10):
    name = job["provider"]
    credential = resolve_project_key(
        PROVIDERS[name],
        project=Path(project["config_path"]).parent,
        env_file=env_file,
    )
    if credential is None:
        raise _error(
            "batch_api_key_missing",
            f"Supply the project API key {PROVIDERS[name].variable}.",
        )
    with httpx.Client(timeout=max(0.05, min(timeout, 10)), trust_env=False) as client:
        yield BatchProvider(name, credential, client)


def _spend(job: dict, daemon: str) -> SpendReceiptSink:
    project_id, run_id = UUID(job["project_id"]), UUID(job["run_id"])
    sink = SpendReceiptSink(project_id, run_id)
    try:
        policy = compile_spend_policy(operator_root(), project_id)
        binary = launcher.craftax_daemon(daemon, launcher.local_source())
    except HillclimbError:
        raise _error(
            "batch_spend_authority_unavailable",
            "The AR project spend authority is unavailable.",
            75,
        ) from None
    sink.gateway_spend = (binary, policy, job["ceiling_micros"])
    return sink


def _reserve(job: dict, daemon: str) -> str:
    try:
        claim = _spend(job, daemon).reserve_provider(job["provider"], batch=True)
    except SubscriptionError as error:
        raise _error(
            str(error), "The batch charge reservation was refused.", 75
        ) from None
    if claim is None:
        raise _error(
            "batch_spend_authority_unavailable", "No charge reservation was issued.", 75
        )
    return claim


def _report(path: Path, job: dict, daemon: str) -> None:
    if job.get("meter_recorded"):
        return
    spend = _spend(job, daemon)
    pending_charge = job["charge_micros"]
    try:
        spend.finish_provider(
            job["reservation"],
            job["provider"],
            {"charge_micros": pending_charge},
            batch=True,
            source=job.get("charge_source", "estimate"),
        )
    except SubscriptionError as error:
        raise _error(
            str(error), "Could not settle batch spend. Run batch poll to retry.", 75
        ) from None
    spend.record(
        measurement_id=uuid5(UUID(job["job_id"]), "batch-wall-seconds"),
        meter=f"batch:{job['provider']}",
        unit="wall_seconds",
        value=job["wall_seconds"],
        period="lifetime",
        observed_at=datetime.fromtimestamp(job["finished_at"], UTC).isoformat(),
    )
    job["meter_recorded"] = True
    _save(path, job)


def submit(
    project_id: UUID,
    run_id: UUID,
    job_id: UUID,
    *,
    kind: str,
    source: Path,
    wall_seconds: int,
    daemon: str,
    env_file: Path | None,
    proof: bool = False,
) -> dict:
    started = time.time()
    if kind not in JOB_KINDS:
        raise _error(
            "batch_job_kind_refused",
            "Batch work must be independent of the optimization step.",
        )
    entries, digest = _entries(source)
    project = show_project(read_fold(include_runs=False), project_id, local=True)
    config = _batch_config(project)
    name = config["provider"]
    if proof and name == "openai":
        raise _error(
            "batch_proof_provider_refused", "Use Anthropic for batch proofs."
        )
    if project["status"] != "active" or str(run_id) not in project["run_ids"]:
        raise _error(
            "batch_run_membership_required", "Use a run bound to the active AR project."
        )
    if kind not in config["kinds"]:
        raise _error(
            "batch_job_kind_refused",
            "This deferred job kind is disabled for the project.",
        )
    if not 1 <= wall_seconds <= config["max_wall_seconds"]:
        raise _error(
            "batch_wall_limit_invalid", "Supply a wall budget within the project cap."
        )
    policy = POLICIES[name]
    ceiling = sum(
        cost_micros(
            policy,
            len(row["text"].encode()) + 1024,
            row["max_output_tokens"],
            batch=True,
        )
        for row in entries
    )
    if ceiling > config["max_charge_micros"]:
        raise _error(
            "batch_charge_ceiling_exceeded",
            "The submitted request exceeds the project batch charge cap.",
        )
    identity = {
        "project_id": str(project_id),
        "run_id": str(run_id),
        "job_id": str(job_id),
        "kind": kind,
        "input_sha256": digest,
        "provider": name,
        "wall_limit_seconds": wall_seconds,
    }
    with _job(project_id, job_id) as (path, old):
        if old is not None:
            if any(old.get(key) != value for key, value in identity.items()):
                raise _error(
                    "batch_job_conflict",
                    "Job ID is already bound to a different request.",
                )
            if old["state"] in ("reserving", "submitting"):
                raise _error(
                    "batch_submission_in_doubt",
                    "Existing submission requires provider reconciliation.",
                    75,
                )
            return old
        job = {
            **identity,
            "schema": "hillclimb.ar.batch_job.v1",
            "policy": asdict(policy),
            "created_at": started,
            "deadline_at": started + wall_seconds,
            "ceiling_micros": ceiling,
            "request_ids": [row["id"] for row in entries],
            "state": "reserving",
        }
        with _provider(
            job, project, env_file, timeout=job["deadline_at"] - time.time()
        ) as provider:
            _save(path, job)
            try:
                job["reservation"] = _reserve(job, daemon)
            except OperatorError as error:
                if error.code == "spend_budget_exposure_reached":
                    path.unlink()
                raise
            if time.time() >= job["deadline_at"]:
                _finish(
                    path,
                    job,
                    daemon,
                    "cancelled",
                    "batch_wall_limit_exceeded",
                    [],
                    charge=0,
                    charge_source="receipt",
                )
                return job
            job["state"] = "submitting"
            _save(path, job)
            job["remote_id"] = provider.submit(str(job_id), entries)
        job["state"] = "submitted"
        _save(path, job)
        return job


def _finish(
    path: Path,
    job: dict,
    daemon: str,
    state: str,
    reason: str | None,
    rows: list[dict],
    *,
    charge: int | None,
    charge_source: str = "estimate",
) -> None:
    job.update(
        state=state,
        reason=reason,
        finished_at=time.time(),
        charge_micros=charge,
        charge_source=charge_source,
        results=rows,
    )
    job["wall_seconds"] = max(0, job["finished_at"] - job["created_at"])
    _save(path, job)
    _report(path, job, daemon)


def _account_results(
    job: dict, rows: list[dict]
) -> tuple[list[dict], int | None, int | None]:
    expected = set(job["request_ids"])
    found = {}
    for row in rows:
        item_id = row.get("id")
        if not isinstance(item_id, str) or item_id not in expected or item_id in found:
            raise _error(
                "batch_result_identity_invalid",
                "Provider results did not match the submitted request IDs.",
                75,
            )
        found[item_id] = row
    ordered = [
        found.get(item_id, {"id": item_id, "status": "unknown"})
        for item_id in job["request_ids"]
    ]
    tokens = [(row.get("input_tokens"), row.get("output_tokens")) for row in ordered]
    if not all(type(value) is int and value >= 0 for pair in tokens for value in pair):
        return ordered, None, None
    policy = POLICIES[job["provider"]]
    if job["policy"] != asdict(policy):
        return ordered, None, None
    inputs = sum(pair[0] for pair in tokens)
    outputs = sum(pair[1] for pair in tokens)
    return (
        ordered,
        cost_micros(policy, inputs, outputs, batch=True),
        cost_micros(policy, inputs, outputs, batch=False),
    )


def advance(
    project_id: UUID,
    job_id: UUID,
    *,
    action: str,
    daemon: str,
    env_file: Path | None,
) -> dict:
    with _job(project_id, job_id) as (path, job):
        if job is None:
            raise _error("batch_job_not_found", "Unknown local batch job.")
        if action == "show":
            return job
        if job["state"] in _TERMINAL:
            _report(path, job, daemon)
            return job
        if job["state"] in ("reserving", "submitting"):
            raise _error(
                "batch_submission_in_doubt",
                "Existing submission requires provider reconciliation.",
                75,
            )
        project = show_project(read_fold(include_runs=False), project_id, local=True)
        expired = time.time() >= job["deadline_at"]
        if expired or action == "cancel":
            reason = (
                "batch_wall_limit_exceeded"
                if expired
                else "batch_cancelled_by_operator"
            )
            if job["state"] not in ("cancel_requested", "cancelling"):
                job.update(state="cancel_requested", reason=reason)
                _save(path, job)
        with _provider(job, project, env_file) as provider:
            if job["state"] == "cancel_requested":
                try:
                    provider.cancel(job["remote_id"])
                except OperatorError:
                    # A terminal provider job can reject a late cancellation.
                    state, rows = provider.poll(job["remote_id"])
                    if state == "running":
                        raise
                else:
                    job["state"] = "cancelling"
                    _save(path, job)
                    return job
            else:
                state, rows = provider.poll(job["remote_id"])
        if state != "running":
            ordered, charge, comparable = _account_results(job, rows)
            job["same_usage_sync_price_micros"] = comparable
            if charge is not None:
                job["charge_basis"] = "provider_usage_times_pinned_price"
            reason = job.get("reason")
            if reason is not None:
                state = "cancelled"
            elif any(row["status"] != "succeeded" for row in ordered):
                state = "failed"
                reason = "batch_results_incomplete"
            _finish(path, job, daemon, state, reason, ordered, charge=charge)
        return job
