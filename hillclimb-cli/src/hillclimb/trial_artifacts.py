"""Custody for the public files that make a scored Craftax trial replayable."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

REPLAY_SCHEMA = "hillclimb.craftax-trial-replay.v1"
MAX_ARTIFACT_BYTES = 262144
PUBLIC_REPORT_SCHEMA = "cybernetics-rs.craftax-classic-rust-policy.summary.v1"
REPLAY_FILES = ("policy.rs", "suite.json", "summary.json")
_PATH = re.compile(r"public-trials/[A-Za-z0-9_-]+/[0-9]{3,8}/(policy\.rs|suite\.json|summary\.json|replay\.json)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def read_replay_file(run_dir: Path, pin: Mapping[str, Any]) -> bytes:
    """Read only the named trial archive artifact and verify its pinned digest."""
    source, expected = pin.get("path"), pin.get("sha256")
    if not (
        isinstance(source, str) and _PATH.fullmatch(source)
        and isinstance(expected, str) and _SHA256.fullmatch(expected)
    ):
        raise ValueError("Invalid trial artifact reference")
    path = run_dir / source
    if path.is_symlink() or not path.resolve().is_relative_to(run_dir.resolve()):
        raise ValueError("Trial artifact is outside the run archive")
    with path.open("rb") as stream:
        data = stream.read(MAX_ARTIFACT_BYTES + 1)
    if not data or len(data) > MAX_ARTIFACT_BYTES or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Trial artifact does not match its digest")
    return data


def validate_trial_replay(
    trial: Mapping[str, Any], files: Mapping[str, bytes], runner: Mapping[str, Any],
) -> dict[str, Any]:
    """Ensure the public report matches the pinned trial inputs and episode suite."""
    if any(not files[name] or len(files[name]) > MAX_ARTIFACT_BYTES for name in REPLAY_FILES):
        raise ValueError("Trial artifact is empty or too large")
    if (
        hashlib.sha256(files["policy.rs"]).hexdigest() != trial["policy_sha256"]
        or hashlib.sha256(files["suite.json"]).hexdigest() != trial["suite_sha256"]
    ):
        raise ValueError("Trial policy or suite does not match its starting digest")
    if not isinstance(runner, Mapping) or any(
        not isinstance(runner.get(key), str) or not _SHA256.fullmatch(runner[key])
        for key in ("binary_sha256", "build_script_sha256")
    ):
        raise ValueError("Missing runner executable or build script digest")
    files["policy.rs"].decode("utf-8")
    suite = json.loads(files["suite.json"])
    report = json.loads(files["summary.json"])
    score = report.get("score") if isinstance(report, dict) else None
    if (
        not isinstance(suite, dict) or not isinstance(suite.get("seeds"), list)
        or len(suite["seeds"]) != 100 or any(type(seed) is not int for seed in suite["seeds"])
        or len(set(suite["seeds"])) != 100
        or not isinstance(report, dict) or report.get("schema") != PUBLIC_REPORT_SCHEMA
        or report.get("episodes") != 100 or type(score) not in (int, float) or not 0 <= score <= 1
        or not isinstance(report.get("per_episode"), list) or len(report["per_episode"]) != 100
        or not all(
            isinstance(row, dict) and type(row.get("seed")) is int
            and isinstance(row.get("achievement_unlocks"), list)
            and all(isinstance(item, str) for item in row["achievement_unlocks"])
            and type(row.get("reward")) in (int, float) and math.isfinite(row["reward"])
            for row in report["per_episode"]
        )
        or [row["seed"] for row in report["per_episode"]] != suite["seeds"]
    ):
        raise ValueError("Invalid public report or seed list for the pinned suite")
    mean_reward = math.fsum(row["reward"] for row in report["per_episode"]) / 100
    if not math.isclose(score, min(1., max(0., mean_reward / 22.)), rel_tol=0, abs_tol=1e-9):
        raise ValueError("Public report score does not match the recorded episodes")
    return report


def archive_trial_replay(
    run_dir: Path, trial: Mapping[str, Any], files: Mapping[str, bytes], runner: Mapping[str, Any],
) -> dict[str, Any]:
    """Stage the complete archive before publishing the single directory entry."""
    relative_dir = Path("public-trials") / trial["attempt_id"] / trial["checkpoint"]
    archive = run_dir / relative_dir
    pins = {
        name: {"path": (relative_dir / name).as_posix(), "sha256": hashlib.sha256(files[name]).hexdigest()}
        for name in REPLAY_FILES
    }
    manifest = {"schema_version": REPLAY_SCHEMA, "trial_id": trial["id"], "files": pins, "runner": dict(runner)}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_pin = {
        "path": (relative_dir / "replay.json").as_posix(), "sha256": hashlib.sha256(encoded).hexdigest(),
    }
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with TemporaryDirectory(dir=archive.parent) as temporary:
            staged = Path(temporary) / "trial"
            staged.mkdir()
            for name, data in {**{name: files[name] for name in REPLAY_FILES}, "replay.json": encoded}.items():
                with (staged / name).open("wb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            try:
                staged.rename(archive)
            except OSError:
                if not archive.is_dir():
                    raise
    for pin in (*pins.values(), manifest_pin):
        read_replay_file(run_dir, pin)
    return {**manifest, "manifest": manifest_pin}
