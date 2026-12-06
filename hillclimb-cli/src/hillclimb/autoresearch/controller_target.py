"""Frozen AR-SINGLE controller target specification and strict patch-scope validation (Gap 1)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

__all__ = [
    "AR_SINGLE_CLASSIC_EDITABLE_PATHS",
    "AR_SINGLE_CLASSIC_TARGET_ID",
    "ControllerTargetSpec",
    "PatchScopeViolation",
    "ValidatedPatchReceipt",
    "apply_controller_patch_cleanly",
    "compute_tree_sha256",
    "default_ar_single_classic_target",
    "parse_unified_diff",
    "sha256_bytes",
    "sha256_file",
    "validate_controller_patch",
]

AR_SINGLE_CLASSIC_TARGET_ID = "ar-single-classic-python-v1"
AR_SINGLE_CLASSIC_EDITABLE_PATHS: tuple[str, ...] = (
    "hillclimb-cli/src/hillclimb/autoresearch/verification_schedule.py",
)
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_PREFIX = "sha256:"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def sha256_bytes(data: bytes) -> str:
    """Return prefixed SHA-256 hex digest of ``data``."""
    return _SHA256_PREFIX + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return prefixed SHA-256 hex digest of a regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return _SHA256_PREFIX + digest.hexdigest()


def _normalize_repo_rel_path(raw: str) -> str:
    text = raw.strip()
    if not text or "\x00" in text:
        raise PatchScopeViolation(
            code="invalid_path",
            message=f"invalid empty or NUL path: {raw!r}",
            touched_paths=(raw,),
            rejected_paths=(raw,),
        )
    if text.startswith(("/", "~", "\\")) or (len(text) >= 2 and text[1] == ":"):
        raise PatchScopeViolation(
            code="path_traversal",
            message=f"absolute or home-relative path forbidden: {raw!r}",
            touched_paths=(raw,),
            rejected_paths=(raw,),
        )
    posix = PurePosixPath(text)
    if ".." in posix.parts or "." in posix.parts:
        raise PatchScopeViolation(
            code="path_traversal",
            message=f"dot-segment path traversal forbidden: {raw!r}",
            touched_paths=(raw,),
            rejected_paths=(raw,),
        )
    return posix.as_posix()


class PatchScopeViolation(ValueError):  # noqa: N818 (matches WriteMaskViolation)
    """Fail-closed refusal raised before building/running an invalid or out-of-scope patch."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        touched_paths: tuple[str, ...] = (),
        rejected_paths: tuple[str, ...] = (),
        patch_sha256: str = "",
    ) -> None:
        self.code = code
        self.touched_paths = touched_paths
        self.rejected_paths = rejected_paths
        self.patch_sha256 = patch_sha256
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True, slots=True)
class ControllerTargetSpec:
    """Immutable optimization target pin for Python Classic AR-SINGLE."""

    target_id: str
    controller: str
    base_commit: str
    algorithm: str
    algorithm_version: str
    topology: str
    topology_version: str
    entrypoint: str
    verification_entrypoint: str
    preset_path: str
    editable_paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.target_id.strip():
            raise ValueError("target_id must be non-empty")
        if self.controller != "python-classic-ar-single":
            raise ValueError(f"unsupported controller {self.controller!r}")
        if not _HEX40_RE.fullmatch(self.base_commit):
            raise ValueError(f"base_commit must be a 40-char lowercase hex SHA, got {self.base_commit!r}")
        if self.algorithm != "autoresearch":
            raise ValueError(f"algorithm must be 'autoresearch', got {self.algorithm!r}")
        if not self.algorithm_version.strip():
            raise ValueError("algorithm_version must be non-empty")
        if self.topology != "single":
            raise ValueError(f"topology must be 'single', got {self.topology!r}")
        if not self.topology_version.strip():
            raise ValueError("topology_version must be non-empty")
        if not self.entrypoint.strip() or not self.verification_entrypoint.strip():
            raise ValueError("entrypoint and verification_entrypoint must be non-empty")
        normalized_preset = _normalize_repo_rel_path(self.preset_path)
        object.__setattr__(self, "preset_path", normalized_preset)
        if not self.editable_paths:
            raise ValueError("editable_paths must contain at least one allowed relative path")
        norm_editable = tuple(dict.fromkeys(_normalize_repo_rel_path(p) for p in self.editable_paths))
        object.__setattr__(self, "editable_paths", norm_editable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "controller": self.controller,
            "base_commit": self.base_commit,
            "algorithm": self.algorithm,
            "algorithm_version": self.algorithm_version,
            "topology": self.topology,
            "topology_version": self.topology_version,
            "entrypoint": self.entrypoint,
            "verification_entrypoint": self.verification_entrypoint,
            "preset_path": self.preset_path,
            "editable_paths": list(self.editable_paths),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ControllerTargetSpec:
        allowed = {
            "target_id",
            "controller",
            "base_commit",
            "algorithm",
            "algorithm_version",
            "topology",
            "topology_version",
            "entrypoint",
            "verification_entrypoint",
            "preset_path",
            "editable_paths",
        }
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(f"unknown ControllerTargetSpec fields: {sorted(unknown)}")
        missing = allowed - set(raw.keys())
        if missing:
            raise ValueError(f"missing ControllerTargetSpec fields: {sorted(missing)}")
        ep = raw["editable_paths"]
        if not isinstance(ep, (list, tuple)) or not all(isinstance(item, str) for item in ep):
            raise ValueError("editable_paths must be a list of strings")
        return cls(
            target_id=str(raw["target_id"]),
            controller=str(raw["controller"]),
            base_commit=str(raw["base_commit"]),
            algorithm=str(raw["algorithm"]),
            algorithm_version=str(raw["algorithm_version"]),
            topology=str(raw["topology"]),
            topology_version=str(raw["topology_version"]),
            entrypoint=str(raw["entrypoint"]),
            verification_entrypoint=str(raw["verification_entrypoint"]),
            preset_path=str(raw["preset_path"]),
            editable_paths=tuple(ep),
        )


@dataclass(frozen=True, slots=True)
class ValidatedPatchReceipt:
    """Attestation receipt recording exact patch and tree SHA-256 identities."""

    target_id: str
    base_commit: str
    patch_sha256: str
    base_tree_sha256: str
    resulting_tree_sha256: str
    touched_paths: tuple[str, ...]
    editable_file_sha256s: Mapping[str, str]
    is_baseline: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "editable_file_sha256s", MappingProxyType(dict(self.editable_file_sha256s)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "base_commit": self.base_commit,
            "patch_sha256": self.patch_sha256,
            "base_tree_sha256": self.base_tree_sha256,
            "resulting_tree_sha256": self.resulting_tree_sha256,
            "touched_paths": list(self.touched_paths),
            "editable_file_sha256s": dict(self.editable_file_sha256s),
            "is_baseline": self.is_baseline,
        }


@dataclass(frozen=True, slots=True)
class _DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _FileDiff:
    path: str
    is_new: bool
    is_delete: bool
    hunks: tuple[_DiffHunk, ...]


def default_ar_single_classic_target(
    repo_root: Path | None = None,
    *,
    base_commit: str | None = None,
) -> ControllerTargetSpec:
    """Construct the frozen Python Classic AR-SINGLE target spec from the checkout."""
    root = repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[4]
    algo_versions_path = root / "hillclimb-cli" / "src" / "hillclimb" / "algorithm_versions.json"
    if not algo_versions_path.is_file():
        algo_versions_path = Path(__file__).resolve().parents[1] / "algorithm_versions.json"
    versions = json.loads(algo_versions_path.read_text(encoding="utf-8"))
    algo_version = str(versions["autoresearch"])

    resolved_commit = base_commit
    if resolved_commit is None:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        sha = proc.stdout.strip()
        if proc.returncode != 0 or not _HEX40_RE.fullmatch(sha):
            raise RuntimeError(f"cannot resolve 40-char HEAD commit from {root}: {proc.stderr.strip()}")
        resolved_commit = sha

    from .topologies.single import SingleAgentTopology

    return ControllerTargetSpec(
        target_id=AR_SINGLE_CLASSIC_TARGET_ID,
        controller="python-classic-ar-single",
        base_commit=resolved_commit,
        algorithm="autoresearch",
        algorithm_version=algo_version,
        topology="single",
        topology_version=SingleAgentTopology.version,
        entrypoint="hillclimb.autoresearch.runtime:run_autoresearch",
        verification_entrypoint="hillclimb.autoresearch.verification_schedule:VerificationScheduler",
        preset_path="benchmarks/autoresearch/presets/ar-single-classic.toml",
        editable_paths=AR_SINGLE_CLASSIC_EDITABLE_PATHS,
    )


def compute_tree_sha256(tree_root: Path, *, ignore_names: frozenset[str] = frozenset({".git", "__pycache__"})) -> str:
    """Compute a deterministic content SHA-256 over all regular files in ``tree_root``."""
    root = tree_root.resolve()
    digest = hashlib.sha256()
    files: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        rel_parts = path.relative_to(root).parts
        if any(part in ignore_names or part.endswith(".pyc") for part in rel_parts):
            continue
        if path.is_symlink():
            raise PatchScopeViolation(
                code="symlink_forbidden",
                message=f"symlink found in clean source tree: {path.relative_to(root).as_posix()}",
                touched_paths=(path.relative_to(root).as_posix(),),
                rejected_paths=(path.relative_to(root).as_posix(),),
            )
        if path.is_file():
            files.append((path.relative_to(root).as_posix(), path))
    for rel, path in sorted(files, key=lambda item: item[0]):
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return _SHA256_PREFIX + digest.hexdigest()


def _strip_diff_prefix(raw: str) -> str:
    if raw == "/dev/null":
        return raw
    if raw.startswith(("a/", "b/")):
        return raw[2:]
    return raw


def parse_unified_diff(patch_text: str) -> tuple[_FileDiff, ...]:
    """Parse a strict unified diff, rejecting binary patches, symlinks, renames, and traversals."""
    patch_hash = sha256_bytes(patch_text.encode("utf-8"))
    if not patch_text.strip():
        return ()
    lines = patch_text.splitlines()
    diffs: list[_FileDiff] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue
        if line.startswith(("GIT binary patch", "Binary files ")):
            raise PatchScopeViolation(
                code="binary_patch_forbidden",
                message="binary patches are forbidden",
                patch_sha256=patch_hash,
            )
        git_paths: list[str] = []
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) != 4:
                raise PatchScopeViolation(
                    code="malformed_diff",
                    message=f"unexpected diff --git header: {line!r}",
                    patch_sha256=patch_hash,
                )
            git_paths = [_normalize_repo_rel_path(_strip_diff_prefix(parts[2])), _normalize_repo_rel_path(_strip_diff_prefix(parts[3]))]
            if git_paths[0] != git_paths[1]:
                raise PatchScopeViolation(
                    code="rename_forbidden",
                    message=f"renames/cross-path diffs are forbidden: {git_paths[0]} -> {git_paths[1]}",
                    touched_paths=tuple(git_paths),
                    rejected_paths=tuple(git_paths),
                    patch_sha256=patch_hash,
                )
            idx += 1
            while idx < len(lines) and not lines[idx].startswith("--- "):
                meta = lines[idx]
                if meta.startswith(("GIT binary patch", "Binary files ")):
                    raise PatchScopeViolation(
                        code="binary_patch_forbidden",
                        message="binary patches are forbidden",
                        touched_paths=tuple(git_paths[:1]),
                        rejected_paths=tuple(git_paths[:1]),
                        patch_sha256=patch_hash,
                    )
                if any(token in meta for token in ("120000", "160000")):
                    raise PatchScopeViolation(
                        code="special_mode_forbidden",
                        message=f"symlink or gitlink mode forbidden: {meta!r}",
                        touched_paths=tuple(git_paths[:1]),
                        rejected_paths=tuple(git_paths[:1]),
                        patch_sha256=patch_hash,
                    )
                if meta.startswith(("rename ", "copy ")):
                    raise PatchScopeViolation(
                        code="rename_forbidden",
                        message=f"rename/copy diff headers are forbidden: {meta!r}",
                        touched_paths=tuple(git_paths[:1]),
                        rejected_paths=tuple(git_paths[:1]),
                        patch_sha256=patch_hash,
                    )
                idx += 1
        if idx >= len(lines) or not lines[idx].startswith("--- "):
            raise PatchScopeViolation(
                code="malformed_diff",
                message=f"expected '--- ' header near line {idx + 1}",
                touched_paths=tuple(git_paths[:1]),
                rejected_paths=tuple(git_paths[:1]),
                patch_sha256=patch_hash,
            )
        old_raw = lines[idx][4:].split("\t", 1)[0].strip()
        idx += 1
        if idx >= len(lines) or not lines[idx].startswith("+++ "):
            raise PatchScopeViolation(
                code="malformed_diff",
                message=f"expected '+++ ' header near line {idx + 1}",
                patch_sha256=patch_hash,
            )
        new_raw = lines[idx][4:].split("\t", 1)[0].strip()
        idx += 1

        is_new = old_raw == "/dev/null"
        is_delete = new_raw == "/dev/null"
        if is_new and is_delete:
            raise PatchScopeViolation(
                code="malformed_diff",
                message="both --- and +++ cannot be /dev/null",
                patch_sha256=patch_hash,
            )
        old_norm = None if is_new else _normalize_repo_rel_path(_strip_diff_prefix(old_raw))
        new_norm = None if is_delete else _normalize_repo_rel_path(_strip_diff_prefix(new_raw))
        if old_norm is not None and new_norm is not None and old_norm != new_norm:
            raise PatchScopeViolation(
                code="rename_forbidden",
                message=f"mismatched --- / +++ paths: {old_norm} vs {new_norm}",
                touched_paths=(old_norm, new_norm),
                rejected_paths=(old_norm, new_norm),
                patch_sha256=patch_hash,
            )
        rel_path = new_norm if new_norm is not None else old_norm
        assert rel_path is not None
        if git_paths and rel_path != git_paths[0]:
            raise PatchScopeViolation(
                code="malformed_diff",
                message=f"diff --git path {git_paths[0]} disagrees with header {rel_path}",
                touched_paths=(git_paths[0], rel_path),
                rejected_paths=(git_paths[0], rel_path),
                patch_sha256=patch_hash,
            )

        hunks: list[_DiffHunk] = []
        while idx < len(lines):
            cur = lines[idx]
            if cur.startswith(("diff --git ", "--- ")):
                break
            if not cur.startswith("@@ "):
                if not cur.strip():
                    idx += 1
                    continue
                raise PatchScopeViolation(
                    code="malformed_diff",
                    message=f"expected hunk header near line {idx + 1}: {cur!r}",
                    touched_paths=(rel_path,),
                    rejected_paths=(rel_path,),
                    patch_sha256=patch_hash,
                )
            m = _HUNK_RE.match(cur)
            if m is None:
                raise PatchScopeViolation(
                    code="malformed_diff",
                    message=f"invalid unified diff hunk header: {cur!r}",
                    touched_paths=(rel_path,),
                    rejected_paths=(rel_path,),
                    patch_sha256=patch_hash,
                )
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            idx += 1
            hunk_lines: list[str] = []
            seen_old = 0
            seen_new = 0
            while idx < len(lines) and (seen_old < old_count or seen_new < new_count):
                hline = lines[idx]
                if hline == r"\ No newline at end of file":
                    idx += 1
                    continue
                if not hline or hline[0] not in (" ", "-", "+"):
                    raise PatchScopeViolation(
                        code="malformed_diff",
                        message=f"unexpected hunk line near line {idx + 1}: {hline!r}",
                        touched_paths=(rel_path,),
                        rejected_paths=(rel_path,),
                        patch_sha256=patch_hash,
                    )
                hunk_lines.append(hline)
                if hline[0] in (" ", "-"):
                    seen_old += 1
                if hline[0] in (" ", "+"):
                    seen_new += 1
                idx += 1
            if seen_old != old_count or seen_new != new_count:
                raise PatchScopeViolation(
                    code="malformed_diff",
                    message=f"hunk line counts mismatch for {rel_path}",
                    touched_paths=(rel_path,),
                    rejected_paths=(rel_path,),
                    patch_sha256=patch_hash,
                )
            if idx < len(lines) and lines[idx] == r"\ No newline at end of file":
                idx += 1
            hunks.append(_DiffHunk(old_start, old_count, new_start, new_count, tuple(hunk_lines)))

        if not hunks:
            raise PatchScopeViolation(
                code="malformed_diff",
                message=f"diff entry for {rel_path} contains zero hunks",
                touched_paths=(rel_path,),
                rejected_paths=(rel_path,),
                patch_sha256=patch_hash,
            )
        diffs.append(_FileDiff(path=rel_path, is_new=is_new, is_delete=is_delete, hunks=tuple(hunks)))
    return tuple(diffs)


def _apply_hunks(original_text: str, file_diff: _FileDiff, patch_hash: str) -> str:
    if file_diff.is_delete:
        raise PatchScopeViolation(
            code="delete_forbidden",
            message=f"deleting editable target file {file_diff.path!r} is forbidden",
            touched_paths=(file_diff.path,),
            rejected_paths=(file_diff.path,),
            patch_sha256=patch_hash,
        )
    orig_lines = original_text.splitlines(keepends=False)
    out_lines: list[str] = []
    cursor = 0
    for hunk in file_diff.hunks:
        start_idx = max(0, hunk.old_start - 1)
        if start_idx < cursor or start_idx > len(orig_lines):
            raise PatchScopeViolation(
                code="hunk_out_of_range",
                message=f"hunk start {hunk.old_start} out of range for {file_diff.path}",
                touched_paths=(file_diff.path,),
                rejected_paths=(file_diff.path,),
                patch_sha256=patch_hash,
            )
        out_lines.extend(orig_lines[cursor:start_idx])
        pos = start_idx
        for hline in hunk.lines:
            op, content = hline[0], hline[1:]
            if op == " ":
                if pos >= len(orig_lines) or orig_lines[pos] != content:
                    raise PatchScopeViolation(
                        code="hunk_context_mismatch",
                        message=f"context mismatch in {file_diff.path} near line {pos + 1}",
                        touched_paths=(file_diff.path,),
                        rejected_paths=(file_diff.path,),
                        patch_sha256=patch_hash,
                    )
                out_lines.append(content)
                pos += 1
            elif op == "-":
                if pos >= len(orig_lines) or orig_lines[pos] != content:
                    raise PatchScopeViolation(
                        code="hunk_context_mismatch",
                        message=f"delete mismatch in {file_diff.path} near line {pos + 1}",
                        touched_paths=(file_diff.path,),
                        rejected_paths=(file_diff.path,),
                        patch_sha256=patch_hash,
                    )
                pos += 1
            elif op == "+":
                out_lines.append(content)
        cursor = pos
    out_lines.extend(orig_lines[cursor:])
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def canonical_file_map_patch_bytes(file_map: Mapping[str, str]) -> bytes:
    """Canonical deterministic serialization of a replacement-map patch for SHA-256 hashing."""
    return json.dumps(
        {str(k): str(v) for k, v in sorted(file_map.items())},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def validate_controller_patch(
    *,
    target: ControllerTargetSpec,
    patch_text: str | None = None,
    file_map: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Validate patch scope strictly against ``target.editable_paths`` before building/running."""
    if (patch_text is None) == (file_map is None):
        raise ValueError("provide exactly one of patch_text or file_map")
    allowed = frozenset(target.editable_paths)

    if patch_text is not None:
        patch_hash = sha256_bytes(patch_text.encode("utf-8"))
        diffs = parse_unified_diff(patch_text)
        touched = tuple(d.path for d in diffs)
    else:
        assert file_map is not None
        patch_hash = sha256_bytes(canonical_file_map_patch_bytes(file_map))
        touched = tuple(_normalize_repo_rel_path(str(k)) for k in sorted(file_map))
        for raw_key, raw_val in file_map.items():
            if not isinstance(raw_val, str):
                raise PatchScopeViolation(
                    code="invalid_patch_value",
                    message=f"patch content for {raw_key!r} must be str",
                    touched_paths=touched,
                    rejected_paths=(str(raw_key),),
                    patch_sha256=patch_hash,
                )

    if not touched and not allow_empty:
        raise PatchScopeViolation(
            code="empty_patch",
            message="candidate patch modifies 0 files",
            touched_paths=(),
            rejected_paths=(),
            patch_sha256=patch_hash,
        )
    rejected = tuple(p for p in touched if p not in allowed)
    if rejected:
        raise PatchScopeViolation(
            code="out_of_scope_path",
            message=(
                f"patch touches paths outside target.editable_paths={sorted(allowed)}: {list(rejected)}"
            ),
            touched_paths=touched,
            rejected_paths=rejected,
            patch_sha256=patch_hash,
        )
    return patch_hash, touched


def apply_controller_patch_cleanly(
    *,
    clean_source_dir: Path,
    dest_dir: Path,
    target: ControllerTargetSpec,
    patch_text: str | None = None,
    file_map: Mapping[str, str] | None = None,
    allow_empty: bool = False,
    expected_base_tree_sha256: str | None = None,
) -> ValidatedPatchReceipt:
    """Validate patch BEFORE staging, copy clean source to ``dest_dir``, and record SHA-256 receipts."""
    patch_hash, touched = validate_controller_patch(
        target=target,
        patch_text=patch_text,
        file_map=file_map,
        allow_empty=allow_empty,
    )
    src_root = clean_source_dir.resolve()
    base_tree_sha = compute_tree_sha256(src_root)
    if expected_base_tree_sha256 is not None and base_tree_sha != expected_base_tree_sha256:
        raise PatchScopeViolation(
            code="base_tree_mismatch",
            message=f"base tree digest {base_tree_sha} != expected {expected_base_tree_sha256}",
            touched_paths=touched,
            rejected_paths=touched,
            patch_sha256=patch_hash,
        )

    dst_root = dest_dir.resolve()
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root, symlinks=False)

    if patch_text is not None:
        diffs = parse_unified_diff(patch_text)
        for fdiff in diffs:
            target_file = (dst_root / fdiff.path).resolve()
            if not target_file.is_relative_to(dst_root):
                raise PatchScopeViolation(
                    code="path_traversal",
                    message=f"resolved path escapes staging tree: {fdiff.path}",
                    touched_paths=touched,
                    rejected_paths=(fdiff.path,),
                    patch_sha256=patch_hash,
                )
            existing = target_file.read_text(encoding="utf-8") if target_file.is_file() else ""
            if not fdiff.is_new and not target_file.is_file():
                raise PatchScopeViolation(
                    code="missing_target_file",
                    message=f"patch target file missing in clean tree: {fdiff.path}",
                    touched_paths=touched,
                    rejected_paths=(fdiff.path,),
                    patch_sha256=patch_hash,
                )
            updated = _apply_hunks(existing, fdiff, patch_hash)
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(updated, encoding="utf-8")
    elif file_map is not None:
        for rel, content in sorted(file_map.items()):
            norm_rel = _normalize_repo_rel_path(rel)
            target_file = (dst_root / norm_rel).resolve()
            if not target_file.is_relative_to(dst_root):
                raise PatchScopeViolation(
                    code="path_traversal",
                    message=f"resolved path escapes staging tree: {norm_rel}",
                    touched_paths=touched,
                    rejected_paths=(norm_rel,),
                    patch_sha256=patch_hash,
                )
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(content, encoding="utf-8")

    resulting_tree_sha = compute_tree_sha256(dst_root)
    editable_digests = {
        rel: sha256_file(dst_root / rel)
        for rel in target.editable_paths
        if (dst_root / rel).is_file()
    }
    return ValidatedPatchReceipt(
        target_id=target.target_id,
        base_commit=target.base_commit,
        patch_sha256=patch_hash,
        base_tree_sha256=base_tree_sha,
        resulting_tree_sha256=resulting_tree_sha,
        touched_paths=touched,
        editable_file_sha256s=editable_digests,
        is_baseline=not bool(touched),
    )
