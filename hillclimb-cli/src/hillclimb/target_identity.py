"""Container image and evaluator pins for Harbor and Synth Containers targets.

A target resolves to a ``ResolvedTargetIdentity`` (image digest + evaluator digest). When the
caller pinned either digest, launch refuses with a typed ``TargetPinRefusal`` unless the resolved
identity matches exactly. Image resolution is injected (``ImageResolver``) so callers choose the
runtime (Docker, a registry, a fake in tests).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import re
from typing import Optional

from .client import LaunchRefusal

__all__ = [
    "IDENTITY_SCHEMA_VERSION",
    "ImageResolver",
    "ResolvedTargetIdentity",
    "TargetIdentityKind",
    "TargetPinCode",
    "TargetPinRefusal",
    "TargetPins",
    "digest_from_image_ref",
    "enforce_pins",
    "parse_digest",
    "resolve_container_identity",
    "sha256_json",
]

IDENTITY_SCHEMA_VERSION = "hillclimb.target-identity.v1"
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_REF_DIGEST = re.compile(r"@(sha256:[0-9a-f]{64})$")

ImageResolver = Callable[[str], str]
"""Resolve an image reference to its content digest (``sha256:<64 hex>``)."""


class TargetPinCode(str, Enum):
    """Typed refusal codes for target identity pins."""

    INVALID_PIN = "target_pin_invalid"
    IMAGE_UNRESOLVED = "target_image_unresolved"
    EVALUATOR_UNRESOLVED = "target_evaluator_unresolved"
    IMAGE_PIN_MISMATCH = "target_image_pin_mismatch"
    EVALUATOR_PIN_MISMATCH = "target_evaluator_pin_mismatch"


class TargetPinRefusal(LaunchRefusal):
    """Launch refused because a target's resolved identity does not satisfy its pins."""

    def __init__(
        self,
        code: TargetPinCode,
        message: str,
        *,
        expected: Optional[str] = None,
        actual: Optional[str] = None,
    ) -> None:
        super().__init__(code.value, message, 2)
        self.pin_code = code
        self.message = message
        self.expected = expected
        self.actual = actual

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.pin_code.value,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
        }


def parse_digest(raw: object, *, field: str) -> str:
    """Validate a ``sha256:<64 lowercase hex>`` digest; refuse anything else."""
    if not isinstance(raw, str) or not _DIGEST.fullmatch(raw):
        raise TargetPinRefusal(
            TargetPinCode.INVALID_PIN,
            f"{field} must be 'sha256:' followed by 64 lowercase hex characters",
            actual=raw if isinstance(raw, str) else None,
        )
    return raw


def digest_from_image_ref(image_ref: Optional[str]) -> Optional[str]:
    """The content digest of a digest-qualified reference (``repo@sha256:<hex>``), else ``None``."""
    if image_ref is None:
        return None
    match = _REF_DIGEST.search(image_ref.strip())
    return match.group(1) if match else None


def sha256_json(doc: Mapping[str, object]) -> str:
    """Canonical JSON digest in ``sha256:<hex>`` form."""
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class TargetPins:
    """Caller-declared digests a target must resolve to before launch."""

    image_digest: Optional[str] = None
    evaluator_digest: Optional[str] = None

    def __post_init__(self) -> None:
        if self.image_digest is not None:
            parse_digest(self.image_digest, field="pins.image_digest")
        if self.evaluator_digest is not None:
            parse_digest(self.evaluator_digest, field="pins.evaluator_digest")

    @property
    def is_empty(self) -> bool:
        return self.image_digest is None and self.evaluator_digest is None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> TargetPins:
        unknown = set(raw) - {"image_digest", "evaluator_digest"}
        if unknown:
            raise TargetPinRefusal(
                TargetPinCode.INVALID_PIN, f"unsupported pin fields: {', '.join(sorted(unknown))}"
            )
        image = raw.get("image_digest")
        evaluator = raw.get("evaluator_digest")
        return cls(
            image_digest=None if image is None else parse_digest(image, field="pins.image_digest"),
            evaluator_digest=None
            if evaluator is None
            else parse_digest(evaluator, field="pins.evaluator_digest"),
        )

    def to_dict(self) -> dict[str, Optional[str]]:
        return {"image_digest": self.image_digest, "evaluator_digest": self.evaluator_digest}


class TargetIdentityKind(str, Enum):
    HARBOR = "harbor"
    SYNTH_CONTAINERS = "synth_containers"


@dataclass(frozen=True, slots=True)
class ResolvedTargetIdentity:
    """Exact identity of the environment image and evaluator a run executes against."""

    kind: TargetIdentityKind
    task_id: str
    image_ref: Optional[str]
    image_digest: Optional[str]
    evaluator_digest: Optional[str]
    task_digest: Optional[str] = None

    def to_receipt(self, pins: Optional[TargetPins] = None) -> dict[str, object]:
        return {
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "kind": self.kind.value,
            "task_id": self.task_id,
            "image_ref": self.image_ref,
            "image_digest": self.image_digest,
            "evaluator_digest": self.evaluator_digest,
            "task_digest": self.task_digest,
            "pins": pins.to_dict() if pins is not None and not pins.is_empty else None,
        }


def enforce_pins(identity: ResolvedTargetIdentity, pins: Optional[TargetPins]) -> ResolvedTargetIdentity:
    """Return ``identity`` unchanged when it satisfies ``pins``; otherwise refuse with a typed code."""
    if pins is None:
        return identity
    if pins.image_digest is not None:
        if identity.image_digest is None:
            raise TargetPinRefusal(
                TargetPinCode.IMAGE_UNRESOLVED,
                f"{identity.kind.value} target {identity.task_id!r} pins an image digest but its image "
                "could not be resolved",
                expected=pins.image_digest,
            )
        if identity.image_digest != pins.image_digest:
            raise TargetPinRefusal(
                TargetPinCode.IMAGE_PIN_MISMATCH,
                f"{identity.kind.value} target {identity.task_id!r} resolved image "
                f"{identity.image_digest} but the pin requires {pins.image_digest}",
                expected=pins.image_digest,
                actual=identity.image_digest,
            )
    if pins.evaluator_digest is not None:
        if identity.evaluator_digest is None:
            raise TargetPinRefusal(
                TargetPinCode.EVALUATOR_UNRESOLVED,
                f"{identity.kind.value} target {identity.task_id!r} pins an evaluator digest but no "
                "evaluator identity was resolved",
                expected=pins.evaluator_digest,
            )
        if identity.evaluator_digest != pins.evaluator_digest:
            raise TargetPinRefusal(
                TargetPinCode.EVALUATOR_PIN_MISMATCH,
                f"{identity.kind.value} target {identity.task_id!r} resolved evaluator "
                f"{identity.evaluator_digest} but the pin requires {pins.evaluator_digest}",
                expected=pins.evaluator_digest,
                actual=identity.evaluator_digest,
            )
    return identity


def _optional_digest(metadata: Mapping[str, object], *keys: str) -> Optional[str]:
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and _DIGEST.fullmatch(value):
            return value
    return None


def _container_image_digest(metadata: Mapping[str, object], *, task_id: str) -> Optional[str]:
    runtime_identity = metadata.get("runtime_identity")
    nested = runtime_identity if isinstance(runtime_identity, Mapping) else {}
    candidates = (
        ("image_digest", metadata.get("image_digest")),
        ("imageDigest", metadata.get("imageDigest")),
        ("runtime_identity.image_digest", nested.get("image_digest")),
        ("runtime_identity.imageDigest", nested.get("imageDigest")),
    )
    valid: list[tuple[str, str]] = []
    malformed: list[str] = []
    for field, raw in candidates:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, str) and _DIGEST.fullmatch(raw):
            valid.append((field, raw))
        else:
            malformed.append(field)
    unique = {digest for _, digest in valid}
    if len(unique) > 1 or (unique and malformed):
        fields = ", ".join([*(field for field, _ in valid), *malformed])
        raise TargetPinRefusal(
            TargetPinCode.IMAGE_UNRESOLVED,
            f"synth_containers target {task_id!r} reported contradictory image digests across {fields}",
        )
    return next(iter(unique), None)


def resolve_container_identity(
    metadata: Mapping[str, object], *, task_id: str
) -> ResolvedTargetIdentity:
    """Resolve a Synth Containers target identity from its ``GET /metadata`` document.

    The image digest comes from the container's self-reported ``image_digest``, ``imageDigest``,
    ``runtime_identity.image_digest``, or ``runtime_identity.imageDigest`` (refusing contradictory
    values); the evaluator digest comes from ``evaluator_digest`` when reported, otherwise the
    canonical digest of the metadata document (which covers the container's versioned rollout
    contract).
    """
    image_ref = metadata.get("image") if isinstance(metadata.get("image"), str) else None
    return ResolvedTargetIdentity(
        kind=TargetIdentityKind.SYNTH_CONTAINERS,
        task_id=task_id,
        image_ref=image_ref,  # type: ignore[arg-type]
        image_digest=_container_image_digest(metadata, task_id=task_id),
        evaluator_digest=_optional_digest(metadata, "evaluator_digest") or sha256_json(metadata),
    )
