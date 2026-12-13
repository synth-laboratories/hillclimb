"""Native release inventory, per-algorithm release status, and the AR promotion gate.

The 0.3.0 and 0.3.1 profiles ship GEPA as supported and AR-single/AR-swarm as opt-in
experimental modes backed by Temper Swarms (owner decision, 2026-12-07). The
two-workload held-out gate below is the bar for promoting AR-SWARM to
supported status; an experimental release does not require it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

__all__ = [
    "AR_GATE_BYTES_MAX",
    "AR_GATE_FILENAME",
    "EXPERIMENTAL",
    "RELEASE_OPERATOR_PROFILES",
    "RELEASE_PROFILES",
    "RELEASE_STATUS",
    "RELEASE_TEMPER_BACKEND",
    "SUPPORTED",
    "release_status",
    "validate_ar_swarm_qualification",
    "validate_release_inventory",
    "validate_release_manifest",
]

AR_GATE_FILENAME = "ar-swarm-qualification.json"
SUPPORTED = "supported"
EXPERIMENTAL = "experimental"
_TEMPER_RELEASES = ("0.3.0", "0.3.1")
_TEMPER_STATUS = {
    "gepa": SUPPORTED,
    "autoresearch": EXPERIMENTAL,
    "autoresearch-swarms": EXPERIMENTAL,
}
RELEASE_OPERATOR_PROFILES = frozenset(_TEMPER_RELEASES)
RELEASE_PROFILES = {
    "0.2.0": ("hillclimb-daemon/gepa-release", ("gepa",)),
    **{
        version: ("hillclimb-daemon/ar-release", tuple(_TEMPER_STATUS))
        for version in _TEMPER_RELEASES
    },
}
# Per-release status of each shipped algorithm. Experimental algorithms
# launch only with an explicit opt-in on every public surface.
RELEASE_STATUS = {
    "0.2.0": {"gepa": SUPPORTED},
    **{version: dict(_TEMPER_STATUS) for version in _TEMPER_RELEASES},
}
# The Temper machine every experimental AR run executes on, pinned per release.
# `source_sha256` is the exact `autoresearch/temper_machine.py` bytes; update it
# only in a deliberate commit that re-qualifies AR.
RELEASE_TEMPER_BACKEND = {
    version: {
        "family": "hillclimb.ar-swarm-runtime.v1",
        "definition_digest": "sha256:4b0c3bd9c3aec063e2fc962deb6d99e9702e335ec35c0045aa8b7f3f781a2be4",
        "source_sha256": "8a9ec8843af0b5f631ddc33df9a86f34a1adfe1c6d7a28c0b0ebd186c180fe73",
    }
    for version in _TEMPER_RELEASES
}
assert all(
    tuple(RELEASE_STATUS[version]) == algorithms
    for version, (_, algorithms) in RELEASE_PROFILES.items()
)
_AR_GATE_SCHEMA = "hillclimb.ar-swarm-release-gate.v1"
_AR_WORKLOAD_MINIMUM_PAIRS = {"craftax-classic": 39, "terminal-bench-2.1": 8}
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
AR_GATE_BYTES_MAX = 256 * 1024


def _digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _measurement_passed(row: dict[str, Any], minimum_pairs: int) -> bool:
    if type(row.get("pairs")) is not int or not 0 <= row["pairs"] <= 512:
        raise ValueError("AR-SWARM gate has an invalid measured pair count")
    if row.get("status") == "incomplete":
        if row.get("ci95") is not None:
            raise ValueError(
                "Incomplete AR-SWARM replicate cannot have a qualifying interval"
            )
        return False
    if row.get("status") != "complete" or row["pairs"] < minimum_pairs:
        raise ValueError(
            "Complete AR-SWARM replicate lacks the preregistered measurements"
        )
    interval = row.get("ci95")
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or any(
            type(bound) not in (float, int) or not math.isfinite(bound)
            for bound in interval
        )
    ):
        raise ValueError("AR-SWARM replicate requires a measured two-sided interval")
    if interval[0] > interval[1]:
        raise ValueError("AR-SWARM replicate interval bounds are reversed")
    return interval[0] > 0


def release_status(version: str, algorithm: str) -> str | None:
    """Return `supported`, `experimental`, or None when the release omits it."""
    return RELEASE_STATUS.get(version, {}).get(algorithm)


def validate_ar_swarm_qualification(path: Path, source_commit: str) -> str:
    """Validate the reviewed two-workload promotion gate and return its digest.

    Required when promoting AR-SWARM to supported status.
    """
    with path.open("rb") as stream:
        content = stream.read(AR_GATE_BYTES_MAX + 1)
    return _qualification_digest(content, source_commit)


def _qualification_digest(content: bytes, source_commit: object) -> str:
    if len(content) > AR_GATE_BYTES_MAX:
        raise ValueError("AR-SWARM release qualification exceeds the supported size")
    payload = json.loads(content)
    if (
        not isinstance(payload, dict)
        or payload.keys()
        != {
            "schema",
            "claim",
            "algorithm",
            "sourceCommit",
            "independentReviewSha256",
            "workloads",
        }
        or payload.get("schema") != _AR_GATE_SCHEMA
        or payload.get("claim") != "SYN-6334"
        or payload.get("algorithm") != "autoresearch-swarms"
        or not isinstance(source_commit, str)
        or not _COMMIT.fullmatch(source_commit)
        or payload.get("sourceCommit") != source_commit
        or not _digest(payload.get("independentReviewSha256"))
    ):
        raise ValueError(
            "AR-SWARM release qualification is missing candidate-bound review evidence"
        )
    workloads = payload.get("workloads")
    if (
        not isinstance(workloads, dict)
        or workloads.keys() != _AR_WORKLOAD_MINIMUM_PAIRS.keys()
    ):
        raise ValueError(
            "AR-SWARM requires both Craftax Classic and Terminal-Bench 2.1 workload gates"
        )
    receipts = set()
    for workload, minimum_pairs in _AR_WORKLOAD_MINIMUM_PAIRS.items():
        rows = workloads[workload]
        if not isinstance(rows, list) or len(rows) != 3:
            raise ValueError(
                f"AR-SWARM gate requires all three {workload} replicate receipts"
            )
        replicates = set()
        panels = set()
        positive = 0
        for row in rows:
            if (
                not isinstance(row, dict)
                or row.keys()
                != {
                    "replicate",
                    "status",
                    "pairs",
                    "ci95",
                    "panelSha256",
                    "receiptSha256",
                }
                or type(row.get("replicate")) is not int
                or (row["replicate"] not in (1, 2, 3) or row["replicate"] in replicates)
            ):
                raise ValueError(
                    f"AR-SWARM gate repeats or mislabels a {workload} replicate"
                )
            if (
                not _digest(row.get("receiptSha256"))
                or row["receiptSha256"] in receipts
            ):
                raise ValueError(
                    f"AR-SWARM gate requires distinct {workload} evidence receipts"
                )
            if not _digest(row.get("panelSha256")):
                raise ValueError(
                    f"AR-SWARM gate requires an audited {workload} panel digest"
                )
            replicates.add(row["replicate"])
            receipts.add(row["receiptSha256"])
            panels.add(row["panelSha256"])
            positive += _measurement_passed(row, minimum_pairs)
        if workload == "craftax-classic" and len(panels) != 3:
            raise ValueError(
                "AR-SWARM Craftax release replicates require distinct sealed panels"
            )
        if positive < 2:
            raise ValueError(f"AR-SWARM requires two positive {workload} replicates")
    return hashlib.sha256(content).hexdigest()


def validate_release_inventory(
    manifest: dict[str, Any], native_dir: Path
) -> tuple[str, ...]:
    """Check installed or staged wheel inventory against its native release profile."""
    gate = None
    if "arSwarmQualificationSha256" in manifest:
        with (native_dir / AR_GATE_FILENAME).open("rb") as stream:
            gate = stream.read(AR_GATE_BYTES_MAX + 1)
    return validate_release_manifest(manifest, gate=gate)


def validate_release_manifest(
    manifest: dict[str, Any], *, gate: bytes | None
) -> tuple[str, ...]:
    """Verify unpackaged manifest metadata and any bound promotion evidence."""
    version = manifest.get("version")
    if not isinstance(version, str) or version not in RELEASE_PROFILES:
        raise ValueError(
            f"No supported native release profile for Hillclimb {version!r}"
        )
    _, expected = RELEASE_PROFILES[version]
    if manifest.get("algorithms") != list(expected):
        raise ValueError(
            f"Hillclimb {version} release algorithms must be {list(expected)}"
        )
    bound = manifest.get("arSwarmQualificationSha256")
    if bound is None and gate is not None:
        raise ValueError(
            "AR-SWARM promotion evidence is present without a manifest digest"
        )
    if bound is not None:
        if gate is None:
            raise ValueError("AR-SWARM promotion evidence is missing from the wheel")
        qualification = _qualification_digest(gate, manifest.get("sourceCommit"))
        if bound != qualification:
            raise ValueError(
                "AR-SWARM promotion evidence digest disagrees with the wheel manifest"
            )
    return expected
