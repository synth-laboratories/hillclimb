"""Durable gateway outputs for an evaluated public Craftax checkpoint."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from ..candidate_handoff import CandidateHandoff
from ..trial_artifacts import REPLAY_FILES, read_replay_file
from .store import SwarmsStore
from .wire import encode_wire_id

_MAX_CHECKPOINT_BYTES = 262144


def publish_checkpoint_artifacts(
    store: SwarmsStore, run_id: str, run_dir: Path, checkpoint: CandidateHandoff,
) -> CandidateHandoff:
    """Pin a host-archived policy and its public report before referencing them in the journal."""
    identity = f"{checkpoint.slot_tag}-{checkpoint.attempt}-{checkpoint.policy_sha256}"
    output_ids = {
        name: encode_wire_id("out", uuid5(NAMESPACE_URL, f"hillclimb:{run_id}:checkpoint:{identity}:{name}"))
        for name in ("policy.rs", "summary.json")
    }
    if not all(store.get_output(run_id, output_id) for output_id in output_ids.values()):
        archive = run_dir.resolve() / "public-candidates"
        root = (archive / checkpoint.slot_tag / f"{checkpoint.attempt}-{checkpoint.policy_sha256}").resolve()
        if not root.is_relative_to(archive):
            raise ValueError("Checkpoint archive path is outside the run's public candidates")
        contents = {}
        for name in output_ids:
            path = root / name
            if path.is_symlink():
                raise ValueError("Checkpoint artifact is a symbolic link")
            with path.open("rb") as handle:
                contents[name] = handle.read(_MAX_CHECKPOINT_BYTES + 1)
            if not contents[name] or len(contents[name]) > _MAX_CHECKPOINT_BYTES:
                raise ValueError("Checkpoint artifact is empty or too large")
        if hashlib.sha256(contents["policy.rs"]).hexdigest() != checkpoint.policy_sha256:
            raise ValueError("Checkpoint policy digest does not match its event")
        report = json.loads(contents["summary.json"])
        if (
            not isinstance(report, dict)
            or report.get("schema") != "cybernetics-rs.craftax-classic-rust-policy.summary.v1"
            or report.get("score") != checkpoint.public_score
            or report.get("episodes") != checkpoint.public_episodes
        ):
            raise ValueError("Checkpoint report does not match its public evaluation")
        for name, media_type in (("policy.rs", "text/plain"), ("summary.json", "application/json")):
            store.save_output(
                run_id=run_id, output_id=output_ids[name], filename=f"public-checkpoint-{identity}-{name}",
                content=contents[name], media_type=media_type,
            )
    return replace(
        checkpoint, policy_output_id=output_ids["policy.rs"], report_output_id=output_ids["summary.json"],
    )


def publish_research_evidence(
    store: SwarmsStore, run_id: str, run_dir: Path, point: Mapping[str, object],
) -> dict[str, object]:
    """Expose evaluator-owned diagnostics with a deterministic output reference."""
    evidence = point.get("evidence")
    if not isinstance(evidence, str) or not re.fullmatch(
        r"(?:public-research/[A-Za-z0-9_.:-]+|public-trials/[A-Za-z0-9_-]+/[0-9]{3,8}|public-candidates/[A-Za-z0-9_.-]+/[0-9]+-[a-f0-9]{64})/summary\.json",
        evidence,
    ):
        return dict(point)
    output_id = encode_wire_id("out", uuid5(NAMESPACE_URL, f"hillclimb:{run_id}:research:{evidence}"))
    if store.get_output(run_id, output_id) is None:
        p = run_dir / evidence
        if not p.resolve().is_relative_to(run_dir.resolve()) or p.is_symlink():
            return dict(point)
        try:
            with p.open("rb") as stream:
                data = stream.read(_MAX_CHECKPOINT_BYTES + 1)
        except OSError:
            return dict(point)
        if not data or len(data) > _MAX_CHECKPOINT_BYTES:
            return dict(point)
        if (digest := point.get("evidence_sha256")) is not None and hashlib.sha256(data).hexdigest() != digest:
            return dict(point)
        store.save_output(
            run_id=run_id, output_id=output_id,
            filename=(f"research-{p.parent.parent.name}-{p.parent.name}.json"
                      if evidence.startswith("public-trials/") else f"research-{p.parent.name}.json"), content=data, media_type="application/json",
        )
    return {**dict(point), "output_id": output_id}

def _publish_trial_replay(
    store: SwarmsStore, run_id: str, run_dir: Path, trial: Mapping[str, object], known: dict[str, str],
) -> dict[str, object]:
    replay = trial.get("replay")
    if not isinstance(replay, Mapping):
        return publish_research_evidence(store, run_id, run_dir, trial)
    files, manifest = replay.get("files"), replay.get("manifest")
    evidence = trial.get("evidence")
    if not isinstance(files, Mapping) or not isinstance(manifest, Mapping) or not isinstance(evidence, str):
        return dict(trial)
    directory = Path(evidence).parent
    staged = []
    references: dict[str, str] = {}
    output_fields = {
        "summary.json": "output_id", "policy.rs": "policy_output_id",
        "suite.json": "suite_output_id", "replay.json": "replay_output_id",
    }
    for name in (*REPLAY_FILES, "replay.json"):
        pin = manifest if name == "replay.json" else files.get(name)
        relative = (directory / name).as_posix()
        if not isinstance(pin, Mapping) or pin.get("path") != relative or not isinstance(pin.get("sha256"), str):
            return dict(trial)
        output_id = encode_wire_id("out", uuid5(NAMESPACE_URL, f"hillclimb:{run_id}:research:{relative}"))
        digest = pin["sha256"]
        previous = known.get(output_id)
        if previous is None:
            try:
                data = read_replay_file(run_dir, pin)
            except (OSError, ValueError):
                return dict(trial)
            filename = f"research-{directory.parent.name}-{directory.name}"
            filename += ".json" if name == "summary.json" else f"-{name}"
            staged.append((output_id, digest, filename, data, "text/plain" if name == "policy.rs" else "application/json"))
        elif previous != digest:
            return dict(trial)
        references[output_fields[name]] = output_id

    for output_id, digest, filename, data, media_type in staged:
        store.save_output(
            run_id=run_id, output_id=output_id, filename=filename, content=data, media_type=media_type,
        )
        known[output_id] = digest
    return {**trial, **references}


def project_research_evidence(
    store: SwarmsStore, run_id: str, run_dir: Path, snapshot: dict[str, object],
) -> dict[str, object]:
    """Attach stable output IDs to the same research projection served by SSE and readback."""
    trials = snapshot.get("trials")
    if isinstance(trials, Mapping):
        known: dict[str, str] = {}
        if any(isinstance(point.get("replay"), Mapping) for point in trials.values()):
            cursor = None
            while True:
                outputs, more, cursor = store.list_outputs(run_id, limit=100, cursor=cursor)
                known.update((row["output_id"], row["digest_sha256"]) for row in outputs)
                if not more:
                    break
        snapshot["trials"] = {
            key: _publish_trial_replay(store, run_id, run_dir, point, known) for key, point in trials.items()
        }
    for section in ("measurements", "milestones"):
        raw = snapshot.get(section)
        if isinstance(raw, Mapping):
            snapshot[section] = {
                key: publish_research_evidence(store, run_id, run_dir, point) for key, point in raw.items()
            }
        elif isinstance(raw, list):
            snapshot[section] = [publish_research_evidence(store, run_id, run_dir, point) for point in raw]
    return snapshot
