"""Export and adopt replayable research findings within a local owner's gateways."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from ..research_work import ResearchBoard, finding_reference, finding_reference_key
from ..trial_artifacts import MAX_ARTIFACT_BYTES, read_replay_file
from .store import SwarmsStore
from .wire import encode_wire_id

SCHEMA = "hillclimb.research-handoff.v1"
FILES = {"policy.rs": "text/plain", "suite.json": "application/json", "summary.json": "application/json"}
MAX_PORTABLE_BYTES = 2_200_000


def _owner_key_path() -> Path:
    return Path.home() / ".hillclimb" / "research-handoff.key"


def _owner_key() -> bytes:
    path = _owner_key_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as handle:
            handle.write(secrets.token_bytes(32))
            handle.flush()
            os.fsync(handle.fileno())
            try:
                os.link(handle.name, path)
            except FileExistsError:
                pass
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Research handoff signing key must be private to the gateway owner")
        key = handle.read(33)
    if len(key) != 32:
        raise ValueError("Research handoff signing key is invalid")
    return key


def _signature(bundle: dict[str, Any]) -> str:
    canonical = json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hmac.new(_owner_key(), canonical, hashlib.sha256).hexdigest()


def _artifact(root: Path, pin: dict[str, Any], *, include_bytes: bool) -> dict[str, Any]:
    data = read_replay_file(root, pin)
    return {
        "sha256": pin["sha256"], "bytes": len(data),
        **({"base64": base64.b64encode(data).decode("ascii")} if include_bytes else {}),
    }


def export_finding(
    board: ResearchBoard, source: dict[str, str], *, include_artifacts: bool,
) -> dict[str, Any]:
    state = board.state()
    finding = next((item for item in state["findings"] if item["id"] == source["finding_id"]), None)
    if finding is None:
        raise LookupError("Finding does not exist")
    trials = state.get("trials", {})
    trial = trials.get(finding.get("trial_id")) or {}
    plan = state.get("experiments", {}).get(trial.get("experiment_id"), {})
    revision = next(
        (item for item in plan.get("revisions", []) if item["revision"] == trial.get("plan_revision")), {},
    )
    baseline = trials.get(revision.get("baseline_trial_id") or trial.get("parent_trial_id"))
    comparison = {}
    for name, item in (("baseline", baseline), ("candidate", trial)):
        if not item or item["status"] != "scored":
            continue
        replay = item.get("replay") or {}
        spec = {
            "trial_id": item["id"], "score": item["score"], "episodes": item["episodes"],
            "policy_sha256": item["policy_sha256"], "suite_sha256": item["suite_sha256"],
            "report_sha256": item["evidence_sha256"], "runner": replay.get("runner"),
            "files": {},
        }
        for filename, digest_field in (
            ("policy.rs", "policy_sha256"), ("suite.json", "suite_sha256"), ("summary.json", "evidence_sha256"),
        ):
            asset = replay.get("files", {}).get(filename) or {}
            if asset:
                if asset.get("sha256") != item[digest_field]:
                    raise ValueError("Replay artifact differs from its scored trial")
                spec["files"][filename] = _artifact(
                    board.path.parent, asset, include_bytes=include_artifacts,
                )
        comparison[name] = spec
    transferable = set(comparison) == {"baseline", "candidate"} and all(
        set(spec["files"]) == set(FILES) and spec["runner"] for spec in comparison.values()
    )
    if include_artifacts and not transferable:
        raise ValueError("The finding requires complete pinned baseline and candidate replays")
    bundle = {
        "schema_version": SCHEMA, "source": source,
        "finding": {key: finding[key] for key in ("id", "actor", "text", "status", "verdict", "disposition") if key in finding},
        "plan": {key: revision[key] for key in ("title", "objective_id", "hypothesis", "decision_rule") if key in revision},
        "trials": comparison, "transferable": transferable,
    }
    if include_artifacts:
        bundle["owner_uid"] = os.getuid()
        bundle["signature"] = _signature(bundle)
    return bundle


def adopt_finding(
    store: SwarmsStore, run_id: str, board: ResearchBoard, package: dict[str, Any],
) -> dict[str, Any]:
    signature = package.get("signature")
    bundle = {key: value for key, value in package.items() if key != "signature"}
    if (bundle.get("schema_version") != SCHEMA or bundle.get("owner_uid") != os.getuid()
            or not isinstance(signature, str) or not hmac.compare_digest(signature, _signature(bundle))):
        raise ValueError("Portable finding must be signed by the local gateway owner")
    source = finding_reference(bundle.get("source"))
    destination = board.path.parent / "research-handoffs" / finding_reference_key(source)
    pending = []
    comparison = {}
    for role in ("baseline", "candidate"):
        incoming = bundle["trials"][role]
        trial = {key: value for key, value in incoming.items() if key != "files"}
        trial["files"] = {}
        for name, media_type in FILES.items():
            asset = incoming["files"][name]
            data = base64.b64decode(asset["base64"], validate=True)
            digest = hashlib.sha256(data).hexdigest()
            if not data or len(data) > MAX_ARTIFACT_BYTES or asset["sha256"] != digest or asset["bytes"] != len(data):
                raise ValueError("Portable finding artifact does not match its pinned digest")
            path = destination / role / digest / name
            output = encode_wire_id("out", uuid5(NAMESPACE_URL, f"hillclimb:{run_id}:{destination.name}:{role}:{name}:{digest}"))
            pending.append((path, output, data, media_type))
            trial["files"][name] = {
                "sha256": digest, "bytes": len(data), "output_id": output,
                "path": path.relative_to(board.path.parent).as_posix(),
            }
        comparison[role] = trial

    for path, output, data, media_type in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        store.save_output(
            run_id=run_id, output_id=output, filename=f"research-handoff-{destination.name[:12]}-{path.parent.parent.name}-{path.name}",
            content=data, media_type=media_type,
        )
    return board.adopt_handoff({
        "source": source, "finding": bundle["finding"], "plan": bundle["plan"], "trials": comparison,
    })
