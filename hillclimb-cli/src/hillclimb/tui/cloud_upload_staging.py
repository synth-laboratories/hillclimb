"""Local Cloud Swarms bundle staging, exclusion policy, and file-integrity validation.

Enforces Synth Core file-staging contracts before hashing or reading file bytes:
- Separates mandatory `PROTECTED_PATH_EXCLUDES` (`.git`, `.hillclimb`, `.env`, `.env.*`,
  `*.pem`, `*.key`, `dev-keys.json`) from optional caller exclusions in `DEFAULT_EXCLUDES`.
- Applies one shared case-insensitive exclusion matcher (`fnmatch.fnmatchcase` on lowercased
  path segments, prefixes, and relative paths) across target root validation, single-file
  selection, explicit `files=[...]` selection, and directory walking.
- Rejects symlinks, non-regular files, path traversal, and Core size/file-count limits fail-closed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

__all__ = [
    "DEFAULT_EXCLUDES",
    "ExcludedCloudPathError",
    "FILE_MAX_BYTES",
    "HARBOR_OCI_MAX_BYTES",
    "INLINE_CONTENT_MAX_BYTES",
    "LAUNCH_MAX_BYTES",
    "LAUNCH_MAX_FILES",
    "PROTECTED_PATH_EXCLUDES",
    "StagedBundle",
    "StagedFile",
    "ensure_cloud_path_not_excluded",
    "find_matching_exclude",
    "stage_cloud_bundle",
]

FILE_MAX_BYTES = 16 * 1024 * 1024  # 16 MiB
LAUNCH_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB
HARBOR_OCI_MAX_BYTES = 512 * 1024 * 1024
LAUNCH_MAX_FILES = 10_000
INLINE_CONTENT_MAX_BYTES = 32 * 1024  # 32 KiB

_MAX_PATH_BYTES = 1024
_MAX_SEGMENT_BYTES = 255
_CANONICAL_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HASH_CHUNK_BYTES = 64 * 1024

PROTECTED_PATH_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".hillclimb",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "dev-keys.json",
)

_OPTIONAL_DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".venv",
    "venv",
    "node_modules",
    "target",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".DS_Store",
)

DEFAULT_EXCLUDES: tuple[str, ...] = (
    *PROTECTED_PATH_EXCLUDES,
    *_OPTIONAL_DEFAULT_EXCLUDES,
)


class ExcludedCloudPathError(ValueError):
    """Raised when an explicit Cloud bundle path or file matches an exclusion rule."""

    def __init__(
        self,
        message: str,
        *,
        path: Optional[str] = None,
        pattern: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.path = path
        self.pattern = pattern


@dataclass(frozen=True, slots=True)
class StagedFile:
    """One validated, content-hashed regular file ready for Cloud upload."""

    relative_path: str
    absolute_path: Path
    size_bytes: int
    digest_sha256: str
    media_type: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "path": self.relative_path,
            "size_bytes": self.size_bytes,
            "digest_sha256": self.digest_sha256,
            "media_type": self.media_type,
        }


@dataclass(frozen=True, slots=True)
class StagedBundle:
    """Validated, immutable manifest of local files ready for Cloud upload."""

    root: Path
    manifest_digest: str
    files: tuple[StagedFile, ...]
    total_bytes: int
    has_dockerfile: bool
    skipped_excluded: int = 0

    def to_public_dict(self, *, max_files_preview: int = 50) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "manifest_digest": self.manifest_digest,
            "file_count": len(self.files),
            "total_bytes": self.total_bytes,
            "has_dockerfile": self.has_dockerfile,
            "skipped_excluded": self.skipped_excluded,
            "files": [f.to_public_dict() for f in self.files[:max_files_preview]],
            "files_truncated": len(self.files) > max_files_preview,
        }


def _infer_media_type(relative_path: str) -> str:
    low = relative_path.lower()
    if low.endswith(".txt"):
        return "text/plain"
    if low.endswith((".md", ".markdown")):
        return "text/markdown"
    if low.endswith(".json"):
        return "application/json"
    return "application/octet-stream"


def _validate_canonical_relative_path(rel_path: str) -> str:
    cleaned = rel_path.replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or cleaned.endswith("/") or "//" in cleaned:
        raise ValueError(f"Invalid canonical relative file path: {rel_path!r}")
    encoded = cleaned.encode("utf-8")
    if len(encoded) > _MAX_PATH_BYTES:
        raise ValueError(f"File path exceeds {_MAX_PATH_BYTES} bytes: {rel_path!r}")
    for segment in cleaned.split("/"):
        if segment in {"", ".", ".."}:
            raise ValueError(f"Invalid path segment {segment!r} in {rel_path!r}")
        if len(segment.encode("utf-8")) > _MAX_SEGMENT_BYTES:
            raise ValueError(f"Path segment exceeds {_MAX_SEGMENT_BYTES} bytes in {rel_path!r}")
        if _CANONICAL_SEGMENT_RE.fullmatch(segment) is None:
            raise ValueError(
                f"File path {rel_path!r} contains characters unsupported by Synth Cloud "
                f"(segment {segment!r}; allowed ASCII [A-Za-z0-9._-])"
            )
    return cleaned


def _normalize_exclude_patterns(exclude: Sequence[str]) -> tuple[str, ...]:
    """Merge mandatory `PROTECTED_PATH_EXCLUDES` with caller patterns, lowercased and deduplicated."""
    merged = [
        *(p.strip().lower() for p in PROTECTED_PATH_EXCLUDES),
        *(str(p).strip().lower() for p in exclude if str(p).strip()),
    ]
    return tuple(dict.fromkeys(p for p in merged if p))


def find_matching_exclude(rel_path: str, patterns: Sequence[str]) -> Optional[str]:
    """Return the matching exclude pattern if `rel_path` or any segment/prefix matches case-insensitively."""
    cleaned = rel_path.replace("\\", "/").strip("/")
    if not cleaned:
        return None
    segments = [seg for seg in cleaned.split("/") if seg and seg not in {".", ".."}]
    if not segments:
        return None
    lowered_segments = [seg.lower() for seg in segments]
    lowered_prefixes = [
        "/".join(lowered_segments[: idx + 1]) for idx in range(len(lowered_segments))
    ]
    for raw_pat in patterns:
        pat = str(raw_pat).strip().lower()
        if not pat:
            continue
        for seg in lowered_segments:
            if fnmatch.fnmatchcase(seg, pat):
                return str(raw_pat).strip()
        for prefix in lowered_prefixes:
            if fnmatch.fnmatchcase(prefix, pat):
                return str(raw_pat).strip()
    return None


def ensure_cloud_path_not_excluded(
    rel_path: str,
    patterns: Sequence[str] = (),
    *,
    context: str = "Cloud upload path",
) -> None:
    """Raise `ExcludedCloudPathError` if `rel_path` matches mandatory or optional exclusions."""
    effective = _normalize_exclude_patterns(patterns)
    matched = find_matching_exclude(rel_path, effective)
    if matched is not None:
        raise ExcludedCloudPathError(
            f"Refusing excluded {context}: {rel_path!r} (matched {matched!r})",
            path=rel_path,
            pattern=matched,
        )


def _check_target_path_not_excluded(
    target: Path,
    *,
    raw_input: Path,
    workspace_root: Optional[Path],
    effective_excludes: Sequence[str],
) -> None:
    """Reject staging targets that live at or beneath an excluded directory/file."""
    if workspace_root is not None:
        ws_resolved = workspace_root.expanduser().resolve()
        rel_parts = target.relative_to(ws_resolved).parts
        if rel_parts:
            rel_posix = "/".join(rel_parts)
            matched = find_matching_exclude(rel_posix, effective_excludes)
            if matched is not None:
                raise ExcludedCloudPathError(
                    f"Refusing excluded Cloud upload target {rel_posix!r} (matched {matched!r})",
                    path=rel_posix,
                    pattern=matched,
                )
        return

    # Without workspace_root, check target.name and non-escaping relative input segments
    # so parent OS/pytest temp directories (e.g. `.hillclimb/check.*`) are never matched.
    candidates: list[str] = []
    if target.name:
        candidates.append(target.name)
    if not raw_input.is_absolute():
        norm_raw = os.path.normpath(raw_input.as_posix()).replace("\\", "/")
        if norm_raw not in {"", "."} and norm_raw != ".." and not norm_raw.startswith("../"):
            candidates.append(norm_raw)
    for candidate in candidates:
        matched = find_matching_exclude(candidate, effective_excludes)
        if matched is not None:
            raise ExcludedCloudPathError(
                f"Refusing excluded Cloud upload target {candidate!r} (matched {matched!r})",
                path=candidate,
                pattern=matched,
            )


def _hash_regular_file_nofollow(path: Path) -> tuple[int, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ValueError(f"Cannot safely open regular file {path}: {exc}") from exc
    try:
        st_before = os.fstat(fd)
        if not stat.S_ISREG(st_before.st_mode):
            raise ValueError(f"Refusing non-regular file: {path}")
        if st_before.st_size > FILE_MAX_BYTES:
            raise ValueError(
                f"File {path.name!r} is {st_before.st_size} bytes, exceeding the {FILE_MAX_BYTES} byte limit (16 MiB)"
            )
        hasher = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, _HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > FILE_MAX_BYTES:
                raise ValueError(f"File {path.name!r} grew past {FILE_MAX_BYTES} bytes while reading")
            hasher.update(chunk)
        st_after = os.fstat(fd)
        if (
            st_after.st_size != total
            or st_after.st_mtime_ns != st_before.st_mtime_ns
            or st_after.st_ino != st_before.st_ino
        ):
            raise ValueError(f"File {path} changed concurrently while hashing")
        return total, hasher.hexdigest()
    finally:
        os.close(fd)


def _reject_symlink_components(anchor: Path, parts: Sequence[str], *, context: str) -> None:
    """Walk `parts` from `anchor` without resolving and reject any symlinked component."""
    current = anchor
    for part in parts:
        if part in {"", "."}:
            continue
        if part == "..":
            current = current.parent
            continue
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing symlink {context}: {current}")


def _reject_target_symlinks_pre_resolve(raw_path: Path, workspace_root: Optional[Path]) -> Path:
    """Check symlinks on the un-resolved expanded target (and every component under workspace_root)."""
    expanded = raw_path.expanduser()
    if not expanded.is_absolute() and workspace_root is not None:
        ws_expanded = workspace_root.expanduser()
        _reject_symlink_components(ws_expanded, expanded.parts, context="in upload path")
        combined = ws_expanded / expanded
        if combined.is_symlink():
            raise ValueError(f"Refusing symlink: {combined}")
        return combined

    if expanded.is_symlink():
        raise ValueError(f"Refusing symlink: {expanded}")
    if workspace_root is not None:
        ws_expanded = workspace_root.expanduser()
        rel_parts: Optional[tuple[str, ...]] = None
        anchor: Optional[Path] = None
        for candidate_ws in (ws_expanded, ws_expanded.resolve()):
            try:
                rel_parts = expanded.relative_to(candidate_ws).parts
                anchor = candidate_ws
                break
            except ValueError:
                continue
        if anchor is not None and rel_parts:
            _reject_symlink_components(anchor, rel_parts, context="in upload path")
    return expanded


def _ensure_within_workspace(candidate: Path, workspace_root: Optional[Path]) -> Path:
    resolved = candidate.expanduser().resolve()
    if workspace_root is not None:
        ws = workspace_root.expanduser().resolve()
        try:
            resolved.relative_to(ws)
        except ValueError as exc:
            raise ValueError(f"Path {candidate} is outside workspace {ws}") from exc
    return resolved


def _append_staged_file(
    staged: list[StagedFile],
    *,
    relative_path: str,
    absolute_path: Path,
    total_bytes: int,
    image_prefix: Optional[str] = None,
    image_bytes: list[int] | None = None,
) -> int:
    """Stage one file; OCI layout bytes under ``image_prefix`` count against their own limit."""
    size, digest = _hash_regular_file_nofollow(absolute_path)
    if len(staged) >= LAUNCH_MAX_FILES:
        raise ValueError(f"Bundle exceeds maximum file count ({LAUNCH_MAX_FILES})")
    new_total = total_bytes
    if image_prefix and image_bytes is not None and relative_path.startswith(image_prefix):
        image_bytes[0] += size
        if image_bytes[0] > HARBOR_OCI_MAX_BYTES:
            raise ValueError(f"OCI layout exceeds its {HARBOR_OCI_MAX_BYTES}-byte upload limit")
    else:
        new_total = total_bytes + size
        if new_total > LAUNCH_MAX_BYTES:
            raise ValueError(
                f"Bundle exceeds maximum aggregate upload size ({LAUNCH_MAX_BYTES} bytes / 64 MiB)"
            )
    staged.append(
        StagedFile(
            relative_path=relative_path,
            absolute_path=absolute_path,
            size_bytes=size,
            digest_sha256=digest,
            media_type=_infer_media_type(relative_path),
        )
    )
    return new_total


def stage_cloud_bundle(
    path: Path | str,
    *,
    workspace_root: Optional[Path] = None,
    files: Optional[Sequence[str]] = None,
    exclude: Sequence[str] = DEFAULT_EXCLUDES,
    require_dockerfile: bool = False,
    base_image_layout: Optional[str] = None,
) -> StagedBundle:
    """Validate and SHA-256 hash a local file or directory for Cloud Swarms upload."""
    raw_input = Path(path).expanduser()
    raw_target = _reject_target_symlinks_pre_resolve(Path(path), workspace_root)
    target = _ensure_within_workspace(raw_target, workspace_root)
    effective_excludes = _normalize_exclude_patterns(exclude)
    _check_target_path_not_excluded(
        target,
        raw_input=raw_input,
        workspace_root=workspace_root,
        effective_excludes=effective_excludes,
    )
    if not target.exists():
        raise ValueError(f"Upload path does not exist: {target}")

    staged: list[StagedFile] = []
    skipped_excluded = 0
    total_bytes = 0
    image_bytes = [0]
    image_prefix = _validate_canonical_relative_path(base_image_layout) + "/" if base_image_layout else None

    if target.is_file():
        if files:
            raise ValueError("files filter cannot be combined with a single file path")
        matched = find_matching_exclude(target.name, effective_excludes)
        if matched is not None:
            raise ExcludedCloudPathError(
                f"Refusing excluded Cloud upload file {target.name!r} (matched {matched!r})",
                path=target.name,
                pattern=matched,
            )
        rel = _validate_canonical_relative_path(target.name)
        total_bytes = _append_staged_file(
            staged,
            relative_path=rel,
            absolute_path=target,
            total_bytes=total_bytes,
        )
        root_dir = target.parent
    elif target.is_dir():
        root_dir = target
        if files:
            rel_candidates = sorted(
                {_validate_canonical_relative_path(str(f).strip()) for f in files if str(f).strip()}
            )
            for rel in rel_candidates:
                matched = find_matching_exclude(rel, effective_excludes)
                if matched is not None:
                    raise ExcludedCloudPathError(
                        f"Refusing excluded file in explicit Cloud bundle selection: {rel!r} "
                        f"(matched {matched!r})",
                        path=rel,
                        pattern=matched,
                    )
            for rel in rel_candidates:
                current = root_dir
                for segment in rel.split("/"):
                    current = current / segment
                    if current.is_symlink():
                        raise ValueError(f"Refusing symlink in upload bundle: {rel}")
                candidate = root_dir / rel
                resolved_cand = _ensure_within_workspace(candidate, root_dir)
                if not resolved_cand.is_file():
                    raise ValueError(f"Specified bundle file not found: {rel}")
                total_bytes = _append_staged_file(
                    staged,
                    relative_path=rel,
                    absolute_path=resolved_cand,
                    total_bytes=total_bytes,
                    image_prefix=image_prefix,
                    image_bytes=image_bytes,
                )
        else:
            stack: list[tuple[Path, str]] = [(root_dir, "")]
            while stack:
                current_dir, prefix = stack.pop()
                entries = sorted(os.scandir(current_dir), key=lambda e: e.name)
                subdirs: list[tuple[Path, str]] = []
                for entry in entries:
                    rel = f"{prefix}/{entry.name}" if prefix else entry.name
                    if find_matching_exclude(rel, effective_excludes) is not None:
                        skipped_excluded += 1
                        continue
                    if entry.is_symlink():
                        raise ValueError(f"Refusing symlink in upload bundle: {rel}")
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append((Path(entry.path), rel))
                    elif entry.is_file(follow_symlinks=False):
                        canon = _validate_canonical_relative_path(rel)
                        total_bytes = _append_staged_file(
                            staged,
                            relative_path=canon,
                            absolute_path=Path(entry.path),
                            total_bytes=total_bytes,
                            image_prefix=image_prefix,
                            image_bytes=image_bytes,
                        )
                    else:
                        raise ValueError(
                            f"Refusing non-regular filesystem entry in upload bundle: {rel}"
                        )
                for sub in reversed(subdirs):
                    stack.append(sub)
    else:
        raise ValueError(f"Refusing non-regular upload path: {target}")

    if not staged:
        raise ValueError(f"No uploadable files found under {target}")

    staged.sort(key=lambda item: item.relative_path)
    has_dockerfile = any(
        item.relative_path in {"Dockerfile", "environment/Dockerfile"} for item in staged
    )
    if require_dockerfile and not has_dockerfile:
        raise ValueError(
            f"Bundle at {root_dir} is missing a Dockerfile (expected Dockerfile or environment/Dockerfile)"
        )

    manifest_payload = [
        {
            "path": item.relative_path,
            "size_bytes": item.size_bytes,
            "digest_sha256": item.digest_sha256,
        }
        for item in staged
    ]
    manifest_digest = hashlib.sha256(
        json.dumps(manifest_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return StagedBundle(
        root=root_dir,
        manifest_digest=manifest_digest,
        files=tuple(staged),
        total_bytes=total_bytes + image_bytes[0],
        has_dockerfile=has_dockerfile,
        skipped_excluded=skipped_excluded,
    )
