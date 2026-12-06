"""Shared validation helpers and `ar_single_source_manifest.v1` schema (Gap 2)."""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import subprocess
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from .controller_target import (
    ControllerTargetSpec,
    compute_tree_sha256,
    sha256_bytes,
    sha256_file,
)

__all__ = [
    "SOURCE_MANIFEST_SCHEMA",
    "BuildContextPin",
    "ExternalArtifactPin",
    "ManifestValidationError",
    "PinnedFileInput",
    "SourceManifestV1",
    "SourceRevisionPin",
    "_canonical_json_bytes",
    "_check_exact_keys",
    "_require_float",
    "_require_int",
    "_require_nonempty_str",
    "_require_sha256",
    "_validate_no_local_checkout_path",
    "_validate_rel_posix_path",
    "export_clean_source_bundle",
    "verify_hydrated_source_bundle",
]

SOURCE_MANIFEST_SCHEMA = "ar_single_source_manifest.v1"

_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_LOCAL_CHECKOUT_PREFIXES = ("/", "~/", "~\\", "./", "../", ".\\", "..\\", "file://")
_LOCAL_CHECKOUT_SEGMENTS = ("/Users/", "/home/", "/private/tmp/", "/var/folders/")


class ManifestValidationError(ValueError):
    """Fail-closed validation error for uploadable source and workload manifests."""


def _canonical_json_bytes(doc: Mapping[str, Any]) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _require_sha256(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ManifestValidationError(
            f"{field_name} must be 'sha256:<64 lowercase hex>', got {value!r}"
        )
    return value


def _require_nonempty_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_no_local_checkout_path(value: str, *, field_name: str) -> str:
    text = _require_nonempty_str(value, field_name=field_name)
    if "\x00" in text or text.startswith(_LOCAL_CHECKOUT_PREFIXES) or _WIN_DRIVE_RE.match(text):
        raise ManifestValidationError(f"{field_name} cannot contain local checkout path {value!r}")
    for seg in _LOCAL_CHECKOUT_SEGMENTS:
        if seg in text:
            raise ManifestValidationError(
                f"{field_name} cannot contain local host prefix {seg!r}: {value!r}"
            )
    return text


def _validate_rel_posix_path(value: object, *, field_name: str) -> str:
    text = _validate_no_local_checkout_path(
        _require_nonempty_str(value, field_name=field_name),
        field_name=field_name,
    )
    posix = PurePosixPath(text)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
        raise ManifestValidationError(f"{field_name} must be a normalized relative path, got {value!r}")
    return posix.as_posix()


def _check_exact_keys(
    raw: object,
    *,
    required: set[str],
    optional: set[str] = frozenset(),  # type: ignore[assignment]
    context: str,
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ManifestValidationError(f"{context} must be an object")
    keys = set(raw.keys())
    unknown = keys - required - set(optional)
    if unknown:
        raise ManifestValidationError(f"{context} contains unknown fields: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise ManifestValidationError(f"{context} missing required fields: {sorted(missing)}")
    return raw


def _require_int(value: object, *, field_name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ManifestValidationError(f"{field_name} must be an int >= {minimum}, got {value!r}")
    return value


def _require_float(
    value: object,
    *,
    field_name: str,
    minimum: float = 0.0,
    strict_gt: bool = False,
) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ManifestValidationError(f"{field_name} must be a finite number, got {value!r}")
    fval = float(value)
    if (fval <= minimum) if strict_gt else (fval < minimum):
        op = ">" if strict_gt else ">="
        raise ManifestValidationError(f"{field_name} must be {op} {minimum}, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class PinnedFileInput:
    """Content-addressed file pinned by relative path, SHA-256, and byte count."""

    relative_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "relative_path", _validate_rel_posix_path(self.relative_path, field_name="relative_path")
        )
        _require_sha256(self.sha256, field_name="sha256")
        _require_int(self.size_bytes, field_name="size_bytes", minimum=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_mapping(cls, raw: object, *, context: str = "PinnedFileInput") -> PinnedFileInput:
        obj = _check_exact_keys(raw, required={"relative_path", "sha256", "size_bytes"}, context=context)
        return cls(
            relative_path=str(obj["relative_path"]),
            sha256=str(obj["sha256"]),
            size_bytes=obj["size_bytes"],
        )


@dataclass(frozen=True, slots=True)
class SourceRevisionPin:
    """Immutable Hillclimb source revision identity."""

    repository: str
    commit_sha: str
    tree_sha256: str

    def __post_init__(self) -> None:
        _validate_no_local_checkout_path(self.repository, field_name="source_revision.repository")
        if not isinstance(self.commit_sha, str) or not _HEX40_RE.fullmatch(self.commit_sha):
            raise ManifestValidationError(
                f"source_revision.commit_sha must be 40-char hex, got {self.commit_sha!r}"
            )
        _require_sha256(self.tree_sha256, field_name="source_revision.tree_sha256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "repository": self.repository,
            "commit_sha": self.commit_sha,
            "tree_sha256": self.tree_sha256,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> SourceRevisionPin:
        obj = _check_exact_keys(
            raw, required={"repository", "commit_sha", "tree_sha256"}, context="source_revision"
        )
        return cls(
            repository=str(obj["repository"]),
            commit_sha=str(obj["commit_sha"]),
            tree_sha256=str(obj["tree_sha256"]),
        )


@dataclass(frozen=True, slots=True)
class BuildContextPin:
    """Immutable build recipe and digest-pinned container base input."""

    recipe_path: str
    recipe_sha256: str
    dockerfile_path: str
    dockerfile_sha256: str
    target_platform: str
    base_image_ref: str
    base_image_digest: str
    toolchain_pins: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "recipe_path", _validate_rel_posix_path(self.recipe_path, field_name="build_context.recipe_path")
        )
        _require_sha256(self.recipe_sha256, field_name="build_context.recipe_sha256")
        object.__setattr__(
            self,
            "dockerfile_path",
            _validate_rel_posix_path(self.dockerfile_path, field_name="build_context.dockerfile_path"),
        )
        _require_sha256(self.dockerfile_sha256, field_name="build_context.dockerfile_sha256")
        if self.target_platform not in ("linux/amd64", "linux/arm64"):
            raise ManifestValidationError(f"unsupported target_platform {self.target_platform!r}")
        ref = _validate_no_local_checkout_path(self.base_image_ref, field_name="build_context.base_image_ref")
        digest = _require_sha256(self.base_image_digest, field_name="build_context.base_image_digest")
        if "@" not in ref or ref.split("@", 1)[1] != digest:
            raise ManifestValidationError(
                f"build_context.base_image_ref {ref!r} must pin '@{digest}' (local-daemon-only tags forbidden)"
            )
        clean_tools: dict[str, str] = {}
        for k, v in dict(self.toolchain_pins).items():
            clean_tools[_require_nonempty_str(k, field_name="toolchain_pins key")] = (
                _validate_no_local_checkout_path(str(v), field_name=f"toolchain_pins[{k!r}]")
            )
        object.__setattr__(self, "toolchain_pins", MappingProxyType(clean_tools))

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_path": self.recipe_path,
            "recipe_sha256": self.recipe_sha256,
            "dockerfile_path": self.dockerfile_path,
            "dockerfile_sha256": self.dockerfile_sha256,
            "target_platform": self.target_platform,
            "base_image_ref": self.base_image_ref,
            "base_image_digest": self.base_image_digest,
            "toolchain_pins": dict(self.toolchain_pins),
        }

    @classmethod
    def from_mapping(cls, raw: object) -> BuildContextPin:
        obj = _check_exact_keys(
            raw,
            required={
                "recipe_path",
                "recipe_sha256",
                "dockerfile_path",
                "dockerfile_sha256",
                "target_platform",
                "base_image_ref",
                "base_image_digest",
                "toolchain_pins",
            },
            context="build_context",
        )
        if not isinstance(obj["toolchain_pins"], Mapping):
            raise ManifestValidationError("build_context.toolchain_pins must be an object")
        return cls(
            recipe_path=str(obj["recipe_path"]),
            recipe_sha256=str(obj["recipe_sha256"]),
            dockerfile_path=str(obj["dockerfile_path"]),
            dockerfile_sha256=str(obj["dockerfile_sha256"]),
            target_platform=str(obj["target_platform"]),
            base_image_ref=str(obj["base_image_ref"]),
            base_image_digest=str(obj["base_image_digest"]),
            toolchain_pins=obj["toolchain_pins"],
        )


@dataclass(frozen=True, slots=True)
class ExternalArtifactPin:
    """External task artifact declared by immutable revision and digest (never local checkout path)."""

    artifact_id: str
    repository: str
    revision: str
    digest_sha256: str
    bundle_rel_path: str
    sealed_suite_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.artifact_id, field_name="external_artifact.artifact_id")
        _validate_no_local_checkout_path(self.repository, field_name="external_artifact.repository")
        _validate_no_local_checkout_path(self.revision, field_name="external_artifact.revision")
        _require_sha256(self.digest_sha256, field_name="external_artifact.digest_sha256")
        object.__setattr__(
            self,
            "bundle_rel_path",
            _validate_rel_posix_path(self.bundle_rel_path, field_name="external_artifact.bundle_rel_path"),
        )
        if self.sealed_suite_sha256 is not None:
            _require_sha256(self.sealed_suite_sha256, field_name="external_artifact.sealed_suite_sha256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "repository": self.repository,
            "revision": self.revision,
            "digest_sha256": self.digest_sha256,
            "bundle_rel_path": self.bundle_rel_path,
            "sealed_suite_sha256": self.sealed_suite_sha256,
        }

    @classmethod
    def from_mapping(cls, raw: object, *, context: str = "external_artifact") -> ExternalArtifactPin:
        obj = _check_exact_keys(
            raw,
            required={"artifact_id", "repository", "revision", "digest_sha256", "bundle_rel_path"},
            optional={"sealed_suite_sha256"},
            context=context,
        )
        return cls(
            artifact_id=str(obj["artifact_id"]),
            repository=str(obj["repository"]),
            revision=str(obj["revision"]),
            digest_sha256=str(obj["digest_sha256"]),
            bundle_rel_path=str(obj["bundle_rel_path"]),
            sealed_suite_sha256=obj.get("sealed_suite_sha256"),
        )


@dataclass(frozen=True, slots=True)
class SourceManifestV1:
    """Versioned, digest-pinned uploadable source manifest (`ar_single_source_manifest.v1`)."""

    manifest_id: str
    source_revision: SourceRevisionPin
    target: ControllerTargetSpec
    lockfiles: tuple[PinnedFileInput, ...]
    build_context: BuildContextPin
    external_artifacts: tuple[ExternalArtifactPin, ...] = ()
    upload_bundle_sha256: str | None = None
    schema_version: str = SOURCE_MANIFEST_SCHEMA
    manifest_sha256: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != SOURCE_MANIFEST_SCHEMA:
            raise ManifestValidationError(f"invalid schema_version {self.schema_version!r}")
        _require_nonempty_str(self.manifest_id, field_name="manifest_id")
        if not self.lockfiles:
            raise ManifestValidationError("lockfiles must contain at least one pinned lockfile")
        if self.source_revision.commit_sha != self.target.base_commit:
            raise ManifestValidationError(
                f"source_revision.commit_sha {self.source_revision.commit_sha} != target.base_commit {self.target.base_commit}"
            )
        if self.upload_bundle_sha256 is not None:
            _require_sha256(self.upload_bundle_sha256, field_name="upload_bundle_sha256")
        computed = self.compute_digest()
        if not self.manifest_sha256:
            object.__setattr__(self, "manifest_sha256", computed)
        elif self.manifest_sha256 != computed:
            raise ManifestValidationError(
                f"SourceManifestV1 manifest_sha256 mismatch: {self.manifest_sha256} != {computed}"
            )

    def _unsigned_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "source_revision": self.source_revision.to_dict(),
            "target": self.target.to_dict(),
            "lockfiles": [item.to_dict() for item in self.lockfiles],
            "build_context": self.build_context.to_dict(),
            "external_artifacts": [item.to_dict() for item in self.external_artifacts],
            "upload_bundle_sha256": self.upload_bundle_sha256,
        }

    def compute_digest(self) -> str:
        return sha256_bytes(_canonical_json_bytes(self._unsigned_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {**self._unsigned_dict(), "manifest_sha256": self.manifest_sha256}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_mapping(cls, raw: object) -> SourceManifestV1:
        obj = _check_exact_keys(
            raw,
            required={
                "schema_version",
                "manifest_id",
                "source_revision",
                "target",
                "lockfiles",
                "build_context",
                "external_artifacts",
                "manifest_sha256",
            },
            optional={"upload_bundle_sha256"},
            context="SourceManifestV1",
        )
        if not isinstance(obj["lockfiles"], list):
            raise ManifestValidationError("lockfiles must be a list")
        if not isinstance(obj["external_artifacts"], list):
            raise ManifestValidationError("external_artifacts must be a list")
        return cls(
            schema_version=str(obj["schema_version"]),
            manifest_id=str(obj["manifest_id"]),
            source_revision=SourceRevisionPin.from_mapping(obj["source_revision"]),
            target=ControllerTargetSpec.from_mapping(obj["target"]),
            lockfiles=tuple(PinnedFileInput.from_mapping(item, context="lockfiles[]") for item in obj["lockfiles"]),
            build_context=BuildContextPin.from_mapping(obj["build_context"]),
            external_artifacts=tuple(
                ExternalArtifactPin.from_mapping(item, context="external_artifacts[]")
                for item in obj["external_artifacts"]
            ),
            upload_bundle_sha256=obj.get("upload_bundle_sha256"),
            manifest_sha256=str(obj["manifest_sha256"]),
        )

    @classmethod
    def load(cls, path: Path) -> SourceManifestV1:
        return cls.from_mapping(json.loads(path.read_text(encoding="utf-8")))


def export_clean_source_bundle(
    repo_root: Path,
    *,
    output_dir: Path,
    target: ControllerTargetSpec,
    build_context_base_image_ref: str,
    build_context_base_image_digest: str,
    target_platform: str = "linux/arm64",
    repository_name: str = "synth-laboratories/hillclimb-beta",
    lockfile_paths: tuple[str, ...] = (
        "Cargo.lock",
        "hillclimb-cli/pyproject.toml",
        "hillclimb-cli/uv.lock",
    ),
    external_artifacts_stage: Mapping[ExternalArtifactPin, Path] | None = None,
    scrub_dirs: tuple[str, ...] = (
        "docs",
        "compatibility",
        ".hillclimb",
        "evals",
        "optimizers-bench",
    ),
) -> tuple[SourceManifestV1, Path]:
    """Export history-free Hillclimb tree (`git archive`) + lockfiles + build context into ``output_dir``."""
    root = repo_root.resolve()
    out = output_dir.resolve()
    if out.exists():
        shutil.rmtree(out)
    source_dir = out / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=tar", target.base_commit],
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git archive {target.base_commit} failed: {proc.stderr.decode('utf-8', 'replace')}")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        tf.extractall(source_dir, filter="data")
    if (source_dir / ".git").exists():
        raise ManifestValidationError("clean source export leaked .git directory")
    for rel in scrub_dirs:
        scrub_target = source_dir / rel
        if scrub_target.is_symlink() or scrub_target.is_file():
            scrub_target.unlink()
        elif scrub_target.is_dir():
            shutil.rmtree(scrub_target)

    staged_pins: list[ExternalArtifactPin] = []
    for pin, src_path in (external_artifacts_stage or {}).items():
        dst = (source_dir / pin.bundle_rel_path).resolve()
        if not dst.is_relative_to(source_dir.resolve()):
            raise ManifestValidationError(f"external artifact path escapes bundle: {pin.bundle_rel_path}")
        if src_path.is_dir():
            shutil.copytree(src_path, dst, symlinks=False)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, dst)
        staged_pins.append(pin)

    lockfiles: list[PinnedFileInput] = []
    for rel in lockfile_paths:
        p = source_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing lockfile in clean source export: {rel}")
        lockfiles.append(PinnedFileInput(relative_path=rel, sha256=sha256_file(p), size_bytes=p.stat().st_size))

    recipe_rel = "benchmarks/autoresearch/prepare_craftax_worker.sh"
    dockerfile_rel = "benchmarks/autoresearch/craftax_worker.Dockerfile"
    recipe_path = source_dir / recipe_rel
    dockerfile_path = source_dir / dockerfile_rel
    if not recipe_path.is_file() or not dockerfile_path.is_file():
        raise FileNotFoundError(
            f"missing Craftax worker build recipe in clean source export: {recipe_rel}, {dockerfile_rel}"
        )

    tree_sha = compute_tree_sha256(source_dir)
    manifest = SourceManifestV1(
        manifest_id=f"{target.target_id}-{target.base_commit[:12]}",
        source_revision=SourceRevisionPin(
            repository=repository_name,
            commit_sha=target.base_commit,
            tree_sha256=tree_sha,
        ),
        target=target,
        lockfiles=tuple(lockfiles),
        build_context=BuildContextPin(
            recipe_path=recipe_rel,
            recipe_sha256=sha256_file(recipe_path),
            dockerfile_path=dockerfile_rel,
            dockerfile_sha256=sha256_file(dockerfile_path),
            target_platform=target_platform,
            base_image_ref=build_context_base_image_ref,
            base_image_digest=build_context_base_image_digest,
            toolchain_pins={
                "python": "3.12",
                "rust": "1.97.1",
                "codex_cli": "0.172.0",
                "pi_cli": "1.7.0",
                "mbx": "1.21.0",
            },
        ),
        external_artifacts=tuple(staged_pins),
        upload_bundle_sha256=tree_sha,
    )
    manifest_path = out / "ar_single_source_manifest.v1.json"
    manifest.save(manifest_path)
    return manifest, manifest_path


def verify_hydrated_source_bundle(bundle_dir: Path, manifest: SourceManifestV1) -> Path:
    """Verify a hydrated clean-source bundle from an empty workspace matches ``manifest`` byte-for-byte."""
    root = bundle_dir.resolve()
    source_dir = root / "source" if (root / "source").is_dir() else root
    if (source_dir / ".git").exists():
        raise ManifestValidationError("hydrated source bundle cannot contain .git/")
    actual_tree = compute_tree_sha256(source_dir)
    if actual_tree != manifest.source_revision.tree_sha256:
        raise ManifestValidationError(
            f"hydrated source tree digest {actual_tree} != manifest {manifest.source_revision.tree_sha256}"
        )
    for lock in manifest.lockfiles:
        p = source_dir / lock.relative_path
        if not p.is_file():
            raise ManifestValidationError(f"missing pinned lockfile {lock.relative_path}")
        if sha256_file(p) != lock.sha256 or p.stat().st_size != lock.size_bytes:
            raise ManifestValidationError(f"lockfile drift detected for {lock.relative_path}")
    for rel, expected_sha in (
        (manifest.build_context.recipe_path, manifest.build_context.recipe_sha256),
        (manifest.build_context.dockerfile_path, manifest.build_context.dockerfile_sha256),
    ):
        p = source_dir / rel
        if not p.is_file() or sha256_file(p) != expected_sha:
            raise ManifestValidationError(f"build context drift detected for {rel}")
    for editable in manifest.target.editable_paths:
        if not (source_dir / editable).is_file():
            raise ManifestValidationError(f"missing target editable path {editable}")
    for ext in manifest.external_artifacts:
        p = source_dir / ext.bundle_rel_path
        if not p.exists():
            raise ManifestValidationError(f"missing external artifact {ext.bundle_rel_path}")
        actual_ext = compute_tree_sha256(p) if p.is_dir() else sha256_file(p)
        if actual_ext != ext.digest_sha256:
            raise ManifestValidationError(f"external artifact digest mismatch for {ext.artifact_id}")
    return source_dir
