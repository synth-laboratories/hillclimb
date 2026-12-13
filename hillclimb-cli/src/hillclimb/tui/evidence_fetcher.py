"""Imperative I/O fetcher for Craftax public candidate evidence reports.

Separates archive output fetches, local filesystem reads, and `docker exec`
subprocesses from the pure presentation/parsing logic in `tui/candidates.py`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from ..client import HillclimbError
from ..tui_model import OutputArtifact, RunObservation, RunOrigin

if TYPE_CHECKING:
    from .candidates import CraftaxDetails

__all__ = [
    "EvidenceFetchErrorCode",
    "EvidenceFetchUnavailable",
    "fetch_craftax_details",
    "read_craftax_details",
]

_LOGGER = logging.getLogger(__name__)
_MAX_REPORT_BYTES = 262_144
_READ_LIMIT_BYTES = _MAX_REPORT_BYTES + 1
_ATTEMPT_RE = re.compile(r"[0-9]{1,8}")
_RUN_ID_RE = re.compile(r"run_[a-zA-Z0-9_-]{1,64}")
_SLOT_TAG_RE = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_CRAFTAX_SANDBOX_RE = re.compile(r"hc-ar-craftax-classic-rust-policy-v1-[0-9a-f]{10}")


class EvidenceFetchErrorCode(StrEnum):
    """Typed reason codes when Craftax candidate details are unavailable."""

    NOT_APPLICABLE = "not_applicable"
    NO_CANDIDATE = "no_candidate"
    INVALID_ATTEMPT = "invalid_attempt"
    FETCH_UNAVAILABLE = "fetch_unavailable"


@dataclass(frozen=True, slots=True)
class EvidenceFetchUnavailable:
    """Structured unavailable result for `fetch_craftax_details`."""

    code: EvidenceFetchErrorCode
    detail: str


def _fetch_from_archive(
    *,
    report_output_id: str,
    read_output: Callable[..., str],
) -> object | None:
    artifact = OutputArtifact(
        "public evaluation report",
        "application/json",
        path_or_id=report_output_id,
    )
    try:
        raw_report = read_output(artifact, max_bytes=_READ_LIMIT_BYTES)
        if len(raw_report.encode("utf-8")) <= _MAX_REPORT_BYTES:
            return json.loads(raw_report)
    except (HillclimbError, OSError, ValueError) as exc:
        _LOGGER.debug("craftax archive report fetch failed for %s: %s", report_output_id, exc)
    return None


def _fetch_from_local_disk(
    *,
    run_id: str,
    slot_tag: str,
    attempt_dir: str,
    run_directory: Path | None,
) -> object | None:
    configured_home = os.environ.get("HILLCLIMB_HOME", "").strip()
    hillclimb_home = Path(configured_home).expanduser() if configured_home else Path.home() / ".hillclimb"
    base_dir = run_directory or hillclimb_home / "swarms-server" / "runs" / run_id
    report_path = base_dir / "public-candidates" / slot_tag / attempt_dir / "summary.json"
    try:
        with report_path.open("rb") as stream:
            raw = stream.read(_READ_LIMIT_BYTES)
        if len(raw) <= _MAX_REPORT_BYTES:
            return json.loads(raw)
    except (OSError, ValueError) as exc:
        _LOGGER.debug("craftax disk report fetch failed for %s: %s", report_path, exc)
    return None


def _fetch_from_docker_sandbox(*, sandbox_id: str, attempt: str) -> object | None:
    try:
        result = subprocess.run(
            [
                "docker",
                "exec",
                sandbox_id,
                "head",
                "-c",
                str(_READ_LIMIT_BYTES),
                f"/workspace/attempts/{attempt}/summary.json",
            ],
            capture_output=True,
            check=True,
            timeout=2,
        )
        if len(result.stdout) <= _MAX_REPORT_BYTES:
            return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        _LOGGER.debug(
            "craftax docker report fetch failed for %s attempt %s: %s",
            sandbox_id,
            attempt,
            exc,
        )
    return None


def fetch_craftax_details(
    obs: RunObservation,
    cached: CraftaxDetails | None = None,
    *,
    run_directory: Path | None = None,
    read_output: Callable[..., str] | None = None,
    local_fallback: bool = True,
) -> CraftaxDetails | EvidenceFetchUnavailable:
    """Fetch and parse the matching archive or local public evaluation report."""
    from .candidates import best_public_candidate, parse_craftax_details, public_candidates

    if not obs.requires_public_episode_count:
        return EvidenceFetchUnavailable(
            EvidenceFetchErrorCode.NOT_APPLICABLE,
            "run does not require public episode count",
        )
    best = best_public_candidate(obs, public_candidates(obs))
    if best is None:
        if cached is not None:
            return cached
        return EvidenceFetchUnavailable(
            EvidenceFetchErrorCode.NO_CANDIDATE,
            "no public candidate observed yet",
        )
    if cached is not None and cached.candidate == best:
        return cached
    if not _ATTEMPT_RE.fullmatch(best.attempt):
        if cached is not None:
            return cached
        return EvidenceFetchUnavailable(
            EvidenceFetchErrorCode.INVALID_ATTEMPT,
            f"invalid attempt token {best.attempt!r}",
        )

    checkpoint = obs.best_public_checkpoint
    matches_checkpoint = checkpoint is not None and (
        checkpoint.slot_tag,
        checkpoint.attempt,
        checkpoint.public_score,
        checkpoint.public_episodes,
    ) == (best.slot, best.attempt, best.score, best.episodes)

    if matches_checkpoint and checkpoint.report_output_id and read_output is not None:
        raw_archive = _fetch_from_archive(
            report_output_id=checkpoint.report_output_id,
            read_output=read_output,
        )
        if raw_archive is not None and (details := parse_craftax_details(raw_archive, best)):
            return details

    if not local_fallback or obs.summary.origin is not RunOrigin.LOCAL_AR_BRIDGE:
        if cached is not None:
            return cached
        return EvidenceFetchUnavailable(
            EvidenceFetchErrorCode.FETCH_UNAVAILABLE,
            "local fallback disabled or non-local run origin",
        )

    run_id = obs.summary.run_id
    disk_scope_known = run_directory is not None or obs.summary.source_name is None
    if (
        disk_scope_known
        and _RUN_ID_RE.fullmatch(run_id)
        and _SLOT_TAG_RE.fullmatch(best.slot)
    ):
        attempt_dir = f"{best.attempt}-{checkpoint.policy_sha256}" if matches_checkpoint else best.attempt
        raw_disk = _fetch_from_local_disk(
            run_id=run_id,
            slot_tag=best.slot,
            attempt_dir=attempt_dir,
            run_directory=run_directory,
        )
        if raw_disk is not None and (details := parse_craftax_details(raw_disk, best)):
            return details

    slot = next(
        (s for s in obs.live_slots if s.slot_tag == best.slot and s.sandbox_backend == "docker"),
        None,
    )
    sandbox_id = slot.sandbox_id if slot is not None else None
    if sandbox_id and _CRAFTAX_SANDBOX_RE.fullmatch(sandbox_id):
        raw_docker = _fetch_from_docker_sandbox(sandbox_id=sandbox_id, attempt=best.attempt)
        if raw_docker is not None and (details := parse_craftax_details(raw_docker, best)):
            return details

    if cached is not None:
        return cached
    return EvidenceFetchUnavailable(
        EvidenceFetchErrorCode.FETCH_UNAVAILABLE,
        f"report unavailable for {best.slot} attempt {best.attempt}",
    )


def read_craftax_details(
    obs: RunObservation,
    cached: CraftaxDetails | None = None,
    *,
    run_directory: Path | None = None,
    read_output: Callable[..., str] | None = None,
    local_fallback: bool = True,
) -> CraftaxDetails | None:
    """Backward-compatible wrapper returning `CraftaxDetails | None`."""
    result = fetch_craftax_details(
        obs,
        cached,
        run_directory=run_directory,
        read_output=read_output,
        local_fallback=local_fallback,
    )
    if isinstance(result, EvidenceFetchUnavailable):
        return None
    return result
