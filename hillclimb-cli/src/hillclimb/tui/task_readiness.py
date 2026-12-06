"""Shared Harbor task workspace readiness validation for discovery and launch."""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cloud_uploads import DEFAULT_EXCLUDES

__all__ = [
    "HARBOR_DOCKERFILE_CANDIDATES",
    "HARBOR_REQUIRED_FILES",
    "NON_TASK_UTILITY_DIRS",
    "TaskWorkspaceNotRunnableError",
    "validate_task_workspace",
]

NON_TASK_UTILITY_DIRS: frozenset[str] = frozenset(
    {"__pycache__", "modal", "suites", "experiments"}
)
HARBOR_REQUIRED_FILES: tuple[str, ...] = (
    "instruction.md",
    "task.toml",
    "tests/test.sh",
)
HARBOR_DOCKERFILE_CANDIDATES: tuple[str, ...] = (
    "environment/Dockerfile",
    "Dockerfile",
)


class TaskWorkspaceNotRunnableError(ValueError):
    """Structured `ValueError` raised when launching a non-runnable Harbor workspace."""

    def __init__(self, readiness: Mapping[str, Any]) -> None:
        self.readiness = dict(readiness)
        self.workspace = str(readiness.get("workspace") or "")
        self.blocked_reason = str(readiness.get("blocked_reason") or "workspace not runnable")
        self.missing_paths = list(readiness.get("missing_paths") or ())
        super().__init__(
            f"Harbor task workspace is not runnable ({self.blocked_reason}): "
            f"{self.workspace}; missing_paths={json.dumps(self.missing_paths)}"
        )


def _is_excluded_name(name: str) -> bool:
    if name.startswith(".") and name in DEFAULT_EXCLUDES:
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in DEFAULT_EXCLUDES)


def _is_regular_unlinked_file(root: Path, rel_posix: str) -> bool:
    current = root
    for part in rel_posix.split("/"):
        current = current / part
        if current.is_symlink():
            return False
    return current.is_file()


def _count_uploadable_files(root: Path) -> int:
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if _is_excluded_name(dname) or (cur / dname).is_symlink():
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in filenames:
            if _is_excluded_name(fname):
                continue
            fpath = cur / fname
            if not fpath.is_symlink() and fpath.is_file():
                count += 1
    return count


def validate_task_workspace(path: Path | str) -> dict[str, Any]:
    """Validate whether `path` is a runnable Harbor task workspace without modifying files."""
    if not isinstance(path, (Path, str)) or not str(path).strip():
        raise ValueError("task workspace path must be a non-empty string or Path")
    expanded = Path(path).expanduser()
    if expanded.is_symlink():
        missing = [*HARBOR_REQUIRED_FILES, HARBOR_DOCKERFILE_CANDIDATES[0]]
        return {
            "workspace": str(expanded),
            "kind": "harbor",
            "runnable": False,
            "blocked_reason": f"Harbor task workspace symlink refused: {expanded}",
            "missing_paths": missing,
            "uploadable_file_count": 0,
            "has_dockerfile": False,
            "dockerfile_path": None,
        }
    if not expanded.exists():
        missing = [*HARBOR_REQUIRED_FILES, HARBOR_DOCKERFILE_CANDIDATES[0]]
        return {
            "workspace": str(expanded),
            "kind": "harbor",
            "runnable": False,
            "blocked_reason": f"Workspace directory does not exist: {expanded}",
            "missing_paths": missing,
            "uploadable_file_count": 0,
            "has_dockerfile": False,
            "dockerfile_path": None,
        }
    resolved = expanded.resolve()
    if not resolved.is_dir():
        missing = [*HARBOR_REQUIRED_FILES, HARBOR_DOCKERFILE_CANDIDATES[0]]
        return {
            "workspace": str(resolved),
            "kind": "harbor",
            "runnable": False,
            "blocked_reason": f"Workspace path is not a directory: {resolved}",
            "missing_paths": missing,
            "uploadable_file_count": 0,
            "has_dockerfile": False,
            "dockerfile_path": None,
        }

    missing_paths = [
        rel for rel in HARBOR_REQUIRED_FILES if not _is_regular_unlinked_file(resolved, rel)
    ]
    matched_dockerfile = next(
        (cand for cand in HARBOR_DOCKERFILE_CANDIDATES if _is_regular_unlinked_file(resolved, cand)),
        None,
    )
    has_dockerfile = matched_dockerfile is not None
    if not has_dockerfile:
        missing_paths.append(HARBOR_DOCKERFILE_CANDIDATES[0])

    uploadable_file_count = _count_uploadable_files(resolved)
    if missing_paths and uploadable_file_count == 0:
        blocked_reason: str | None = (
            f"Missing required Harbor files ({', '.join(missing_paths)}) and no uploadable files found"
        )
    elif missing_paths:
        blocked_reason = f"Missing required Harbor files: {', '.join(missing_paths)}"
    elif uploadable_file_count == 0:
        blocked_reason = "No uploadable files found"
    else:
        blocked_reason = None

    return {
        "workspace": str(resolved),
        "kind": "harbor",
        "runnable": blocked_reason is None,
        "blocked_reason": blocked_reason,
        "missing_paths": missing_paths,
        "uploadable_file_count": uploadable_file_count,
        "has_dockerfile": has_dockerfile,
        "dockerfile_path": matched_dockerfile,
    }
