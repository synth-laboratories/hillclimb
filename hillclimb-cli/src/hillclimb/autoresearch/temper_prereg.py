"""Operator-pinned pre-registration for AR runs on the Temper machine (SYN-6478).

Before the first slot a Temper-path run freezes one `PreRegistration`: the baseline it
starts from, the evaluator it is judged by (with a digest of what that evaluator is),
the success criterion (primary metric, direction, minimum commit delta) and its limits.
The record is written once to `preregistration.json` in the run directory; its digest
goes into every checkpoint (a resume whose pre-registration differs refuses with
`temper_checkpoint_mismatch`), into the run's events and Glyph recording, and into
every critic review.

Nothing may change it afterwards: freezing a different record over an existing one
refuses with `preregistration_frozen`, and an unreadable record with
`preregistration_invalid`.

The digested body is deterministic across processes: no timestamps, absolute paths or
callable reprs, so a restarted gateway recomputes the same digest.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "PREREGISTRATION_FILE",
    "PREREGISTRATION_SCHEMA",
    "EvaluatorIdentity",
    "PreRegistration",
    "PreRegistrationError",
    "SuccessCriterion",
    "evaluator_identity",
    "freeze_preregistration",
    "load_preregistration",
    "preregister",
]

PREREGISTRATION_SCHEMA = "hillclimb.temper-preregistration.v1"
PREREGISTRATION_FILE = "preregistration.json"
# Bounded so a large workspace cannot stall the freeze; the count of files beyond it is
# recorded in `covers` so a truncated digest is visible.
_VERIFIER_FILES_MAX = 512


class PreRegistrationError(ValueError):
    """Typed refusal: `preregistration_frozen` or `preregistration_invalid`."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class EvaluatorIdentity:
    """What judges candidates, and what its digest covers.

    `basis` says how far the digest reaches: `verifier_files` (the bytes of the target's
    verifier directory), `container_contract` (the container's own contract digest) or
    `program_spec` (only the declared program: no file identity is available).
    """

    target: str
    basis: str
    digest: str
    covers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {"target": self.target, "basis": self.basis, "digest": self.digest, "covers": list(self.covers)}


@dataclass(frozen=True, slots=True)
class SuccessCriterion:
    primary_metric: str
    direction: str
    commit_delta_min: float

    def to_dict(self) -> dict[str, object]:
        return {
            "primary_metric": self.primary_metric,
            "direction": self.direction,
            "commit_delta_min": self.commit_delta_min,
        }


@dataclass(frozen=True, slots=True)
class PreRegistration:
    run_id: str
    plan_digest: str
    baseline_policy_id: str
    evaluator: EvaluatorIdentity
    criterion: SuccessCriterion
    limits: Mapping[str, Optional[float]] = field(default_factory=dict)

    def body(self) -> dict[str, object]:
        return {
            "schema": PREREGISTRATION_SCHEMA,
            "run_id": self.run_id,
            "plan_digest": self.plan_digest,
            "baseline_policy_id": self.baseline_policy_id,
            "evaluator": self.evaluator.to_dict(),
            "criterion": self.criterion.to_dict(),
            "limits": dict(sorted(self.limits.items())),
        }

    @property
    def digest(self) -> str:
        encoded = json.dumps(self.body(), sort_keys=True, separators=(",", ":")).encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {**self.body(), "digest": self.digest}

    def citation(self) -> dict[str, object]:
        """The compact form the critic sees and cites."""
        return {
            "digest": self.digest,
            "baseline_policy_id": self.baseline_policy_id,
            "evaluator": {"basis": self.evaluator.basis, "digest": self.evaluator.digest},
            "criterion": self.criterion.to_dict(),
            "limits": dict(sorted(self.limits.items())),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PreRegistration:
        if raw.get("schema") != PREREGISTRATION_SCHEMA:
            raise PreRegistrationError(
                "preregistration_invalid", f"Unknown pre-registration schema {raw.get('schema')!r}"
            )
        try:
            evaluator, criterion = raw["evaluator"], raw["criterion"]
            record = cls(
                run_id=str(raw["run_id"]),
                plan_digest=str(raw["plan_digest"]),
                baseline_policy_id=str(raw["baseline_policy_id"]),
                evaluator=EvaluatorIdentity(
                    target=str(evaluator["target"]), basis=str(evaluator["basis"]),
                    digest=str(evaluator["digest"]), covers=tuple(str(c) for c in evaluator["covers"]),
                ),
                criterion=SuccessCriterion(
                    primary_metric=str(criterion["primary_metric"]),
                    direction=str(criterion["direction"]),
                    commit_delta_min=float(criterion["commit_delta_min"]),
                ),
                limits={str(k): (None if v is None else float(v)) for k, v in raw["limits"].items()},
            )
        except (KeyError, TypeError, ValueError) as error:
            raise PreRegistrationError("preregistration_invalid", f"Malformed pre-registration: {error}") from error
        stored = raw.get("digest")
        if stored is not None and stored != record.digest:
            raise PreRegistrationError(
                "preregistration_invalid", "Pre-registration digest does not match its body"
            )
        return record


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _verifier_files(root: Path) -> tuple[str, tuple[str, ...]]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    covered: list[str] = []
    for path in files[:_VERIFIER_FILES_MAX]:
        rel = path.relative_to(root).as_posix()
        data = path.read_bytes()
        digest.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
        covered.append(rel)
    if len(files) > _VERIFIER_FILES_MAX:
        omitted = len(files) - _VERIFIER_FILES_MAX
        digest.update(f"omitted:{omitted}".encode())
        covered.append(f"(+{omitted} files not hashed)")
    return "sha256:" + digest.hexdigest(), tuple(covered)


def evaluator_identity(adapter: object) -> EvaluatorIdentity:
    """Digest the evaluator as far as the adapter exposes it, and say how far that is."""
    target = str(getattr(adapter, "name", type(adapter).__name__))
    workspace = getattr(adapter, "workspace", None)
    if isinstance(workspace, Path) and (workspace / "tests").is_dir():
        digest, covered = _verifier_files(workspace / "tests")
        if covered:
            return EvaluatorIdentity(target, "verifier_files", digest, tuple(f"tests/{c}" for c in covered))
    contract = getattr(adapter, "contract_digest", None)
    if isinstance(contract, str) and contract:
        return EvaluatorIdentity(target, "container_contract", contract)
    spec = None
    describe = getattr(adapter, "describe_program", None)
    if callable(describe):
        try:
            spec = describe()
        except (NotImplementedError, TypeError):
            spec = None
    program: dict[str, object] = {"target": target}
    if spec is not None:
        program.update({
            "task": getattr(spec, "task", None),
            "levers": list(getattr(spec, "levers", ()) or ()),
            "sensors": list(getattr(spec, "sensors", ()) or ()),
            "objective_sensor": getattr(spec, "objective_sensor", None),
            "objective_direction": getattr(spec, "objective_direction", None),
        })
    encoded = json.dumps(program, sort_keys=True, default=str, separators=(",", ":")).encode()
    return EvaluatorIdentity(target, "program_spec", _sha256(encoded))


def preregister(
    *,
    run_id: str,
    plan_digest: str,
    baseline_policy_id: str,
    evaluator: EvaluatorIdentity,
    primary_metric: str,
    minimize: bool,
    commit_delta_min: float,
    limits: Mapping[str, Optional[float]],
) -> PreRegistration:
    return PreRegistration(
        run_id=run_id,
        plan_digest=plan_digest,
        baseline_policy_id=baseline_policy_id,
        evaluator=evaluator,
        criterion=SuccessCriterion(
            primary_metric=primary_metric,
            direction="minimize" if minimize else "maximize",
            commit_delta_min=float(commit_delta_min),
        ),
        limits=dict(limits),
    )


def load_preregistration(run_dir: Path) -> Optional[PreRegistration]:
    path = run_dir / PREREGISTRATION_FILE
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PreRegistrationError("preregistration_invalid", f"Unreadable pre-registration {path}: {error}") from error
    if not isinstance(raw, Mapping):
        raise PreRegistrationError("preregistration_invalid", "Pre-registration is not an object")
    return PreRegistration.from_dict(raw)


def freeze_preregistration(run_dir: Path, record: PreRegistration) -> bool:
    """Write the record once; True when this call froze it, False when it was already frozen.

    A different record over a frozen one refuses with `preregistration_frozen`.
    """
    frozen = load_preregistration(run_dir)
    if frozen is not None:
        if frozen.digest != record.digest:
            raise PreRegistrationError(
                "preregistration_frozen",
                f"Run {record.run_id} is pre-registered as {frozen.digest}; refusing {record.digest}",
            )
        return False
    target = run_dir / PREREGISTRATION_FILE
    staging = run_dir / f".{PREREGISTRATION_FILE}.tmp"
    data = (json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n").encode()
    with staging.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, target)
    return True
