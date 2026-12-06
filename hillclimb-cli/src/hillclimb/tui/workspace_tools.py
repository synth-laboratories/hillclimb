"""Workspace file tools, session grant records, and operator-selected approval settings for the TUI."""

from __future__ import annotations

import math
import os
import stat
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import tomllib

__all__ = [
    "APPROVAL_MODES",
    "FILE_TOOL_SPECS",
    "FILE_WRITE_TOOLS",
    "GrantSource",
    "MAX_FILE_BYTES",
    "MAX_READ_CHARS",
    "PATH_ARGUMENT",
    "WorkspaceFiles",
    "WorkspaceGrant",
    "format_workspace_grant_line",
    "format_workspace_grant_summary",
    "load_approval_mode",
    "workspace_root",
]

APPROVAL_MODES = {"manual": "writes", "strict": "always", "yolo": "never"}
GrantSource = Literal["yolo_auto", "operator_approved"]
DEFAULT_GRANT_ACCESS = "read_and_bundle"
MAX_READ_CHARS = 4_000
MAX_FILE_BYTES = 1_048_576
FILE_WRITE_TOOLS = frozenset({"write_file", "edit_file"})
PATH_ARGUMENT = {"path": {"type": "string"}}
FILE_TOOL_SPECS = (
    (
        "list_directory",
        "List entries in a directory in the current workspace or an approved external directory.",
        PATH_ARGUMENT,
        ("path",),
    ),
    (
        "read_file",
        "Read a page of UTF-8 text in the current workspace or an approved external directory.",
        {**PATH_ARGUMENT, "offset": {"type": "integer", "minimum": 0}},
        ("path",),
    ),
    (
        "write_file",
        "Create or replace a UTF-8 workspace file. Creates parent directories.",
        {**PATH_ARGUMENT, "content": {"type": "string"}},
        ("path", "content"),
    ),
    (
        "edit_file",
        "Replace one exact occurrence of old_text in a UTF-8 workspace file.",
        {
            **PATH_ARGUMENT,
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        ("path", "old_text", "new_text"),
    ),
)


@dataclass(frozen=True, slots=True)
class WorkspaceGrant:
    """Session-scoped read and Cloud bundle grant for an external directory."""

    path: Path
    access: str = DEFAULT_GRANT_ACCESS
    source: GrantSource = "operator_approved"
    granted_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValueError(f"WorkspaceGrant.path must be an absolute Path, got {self.path!r}")
        if not isinstance(self.access, str) or not self.access.strip():
            raise ValueError(f"WorkspaceGrant.access must be a non-empty string, got {self.access!r}")
        if self.source not in ("yolo_auto", "operator_approved"):
            raise ValueError(
                f"WorkspaceGrant.source must be 'yolo_auto' or 'operator_approved', got {self.source!r}"
            )
        if (
            isinstance(self.granted_at, bool)
            or not isinstance(self.granted_at, (int, float))
            or not math.isfinite(self.granted_at)
        ):
            raise ValueError(
                f"WorkspaceGrant.granted_at must be a finite timestamp, got {self.granted_at!r}"
            )
        object.__setattr__(self, "granted_at", float(self.granted_at))

    @property
    def source_label(self) -> str:
        return "auto" if self.source == "yolo_auto" else "approved"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "access": self.access,
            "source": self.source,
            "granted_at": self.granted_at,
        }


def format_workspace_grant_line(grant: WorkspaceGrant) -> str:
    """Format a session grant for permissions dialogs and `/permissions grants` output."""
    return f"{grant.path} · {grant.access} · {grant.source_label}"


def format_workspace_grant_summary(grant: WorkspaceGrant) -> str:
    """Format a concise grant label for Operator mode-change notices."""
    return f"{grant.path} ({grant.source_label})"


def workspace_root(cwd: Path) -> Path:
    return next((path for path in (cwd, *cwd.parents) if (path / ".git").exists()), cwd)


def load_approval_mode(
    workspace: Path,
    user_config: Path,
    *,
    source_checkout: Path | None = None,
) -> str:
    configs = [workspace / ".hillclimb" / "synth.toml"]
    if source_checkout is not None and source_checkout != workspace:
        configs.append(source_checkout / ".hillclimb" / "synth.toml")
    configs.append(user_config)
    for config in configs:
        if config.is_file():
            with config.open("rb") as handle:
                policy = tomllib.load(handle).get("approval")
            if policy is not None:
                for mode, value in APPROVAL_MODES.items():
                    if value == policy:
                        return mode
                raise ValueError(f"{config} approval must be writes, always, or never")
    return "manual"


def _captures_roots() -> tuple[Path, ...]:
    roots: list[Path] = []
    hc_home = os.environ.get("HILLCLIMB_HOME", "").strip()
    if hc_home:
        roots.append((Path(hc_home).expanduser() / "captures").resolve())
    roots.append((Path.home() / ".hillclimb" / "captures").resolve())
    return tuple(dict.fromkeys(roots))


class WorkspaceFiles:
    """Workspace file operations with session-scoped external read and bundle grants."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = threading.RLock()
        self._read_grants: dict[Path, WorkspaceGrant] = {}

    def _absolute_path(self, raw: object) -> Path:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("path must be a non-empty string")
        path = Path(raw).expanduser()
        return path if path.is_absolute() else self.root / path

    def normalize_grant_path(self, raw: Path | str) -> Path:
        """Normalize a string or `Path` grant reference to its canonical `Path`."""
        if isinstance(raw, str):
            candidate = self._absolute_path(raw)
        elif isinstance(raw, Path):
            expanded = raw.expanduser()
            candidate = expanded if expanded.is_absolute() else (self.root / expanded)
        else:
            raise ValueError("path must be a non-empty string or Path")
        try:
            return candidate.resolve()
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot resolve grant path {raw!r}") from exc

    def request_directory(self, raw: object) -> Path:
        """Validate and resolve a candidate external directory for session read/bundle access."""
        requested = self._absolute_path(raw)
        try:
            path = requested.resolve(strict=True)
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot resolve access directory {raw!r}") from exc
        if not path.is_dir():
            raise ValueError("Workspace access must name an existing directory")
        if self.root != path and self.root.is_relative_to(path):
            raise ValueError("Request a specific directory outside the workspace")
        if path == Path.home().resolve() or path == Path(path.anchor):
            raise ValueError("Workspace access cannot grant the home or filesystem root")
        return path

    def can_auto_grant(self, raw: object, path: Path) -> bool:
        """Allow YOLO auto-grants only for canonical non-hidden subdirectories of sibling git repos."""
        parent = self.root.parent
        if parent in (Path.home().resolve(), Path(parent.anchor)):
            return False
        if not path.is_relative_to(parent) or self._absolute_path(raw) != path:
            return False
        parts = path.relative_to(parent).parts
        if len(parts) < 2 or any(part.startswith(".") for part in parts):
            return False
        checkout = parent / parts[0]
        return checkout != self.root and (checkout / ".git").exists()

    def grant_read_access(
        self,
        path: Path,
        *,
        access: str = DEFAULT_GRANT_ACCESS,
        source: GrantSource = "operator_approved",
        granted_at: float | None = None,
    ) -> WorkspaceGrant:
        """Record a session-scoped read and Cloud bundle grant for an external directory."""
        canonical = self.request_directory(str(path))
        if canonical.is_relative_to(self.root):
            raise ValueError("Paths inside the workspace do not require an external grant")
        ts = time.time() if granted_at is None else granted_at
        grant = WorkspaceGrant(
            path=canonical,
            access=access,
            source=source,
            granted_at=ts,
        )
        with self._lock:
            existing = self._read_grants.get(canonical)
            if existing is not None and existing.source == "operator_approved" and source == "yolo_auto":
                return existing
            self._read_grants[canonical] = grant
            return grant

    def list_read_grants(self) -> tuple[WorkspaceGrant, ...]:
        """Return active session grants sorted deterministically by canonical path."""
        with self._lock:
            return tuple(sorted(self._read_grants.values(), key=lambda grant: str(grant.path)))

    def revoke_read_access(self, path: Path | str) -> bool:
        """Revoke one active session grant by canonical or matching path."""
        canonical = self.normalize_grant_path(path)
        with self._lock:
            return self._read_grants.pop(canonical, None) is not None

    def clear_read_grants(self, *, auto_only: bool = False) -> tuple[WorkspaceGrant, ...]:
        """Clear all session grants, or only `yolo_auto` grants, returning revoked records."""
        with self._lock:
            if auto_only:
                revoked = tuple(
                    sorted(
                        (grant for grant in self._read_grants.values() if grant.source == "yolo_auto"),
                        key=lambda grant: str(grant.path),
                    )
                )
                for grant in revoked:
                    self._read_grants.pop(grant.path, None)
                return revoked
            revoked = tuple(sorted(self._read_grants.values(), key=lambda grant: str(grant.path)))
            self._read_grants.clear()
            return revoked

    def _read_root(self, path: Path) -> Path | None:
        with self._lock:
            roots = tuple(self._read_grants)
        return max(
            (root for root in roots if path.is_relative_to(root)),
            key=lambda root: len(root.parts),
            default=None,
        )

    def has_read_access(self, path: Path) -> bool:
        try:
            resolved = self.normalize_grant_path(path)
        except ValueError:
            return False
        return resolved.is_relative_to(self.root) or self._read_root(resolved) is not None

    def resolve(
        self,
        raw: object,
        *,
        allow_read_captures: bool = False,
        allow_grants: bool = False,
    ) -> Path:
        absolute = self._absolute_path(raw)
        try:
            path = absolute.resolve()
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"Cannot resolve workspace path {raw!r}") from exc
        if path.is_relative_to(self.root):
            return path
        if allow_read_captures and any(path.is_relative_to(cap) for cap in _captures_roots()):
            return path
        if allow_grants:
            if self._read_root(path) is not None:
                return path
            raise ValueError(
                f"Path is outside the workspace: {raw!r}. "
                "Use request_workspace_access for the directory you need."
            )
        raise ValueError(f"Path is outside the workspace: {raw!r}")

    def bundle_scope(self, raw: str) -> tuple[Path, Path]:
        """Resolve `(target, workspace_root)` for `stage_cloud_bundle` and `upload_cloud_files`."""
        path = self.resolve(raw, allow_grants=True)
        if path.is_relative_to(self.root):
            return Path(raw), self.root
        root = self._read_root(path)
        if root is None:
            raise ValueError(f"Path is outside the workspace: {raw!r}")
        if self._absolute_path(raw) != path:
            raise ValueError(f"Use the approved directory's canonical path for bundle staging: {path}")
        return path, root

    def run(self, name: str, args: Mapping[str, Any]) -> dict[str, Any]:
        path = self.resolve(
            args.get("path"),
            allow_read_captures=(name == "read_file"),
            allow_grants=name in {"read_file", "list_directory"},
        )
        relative = (
            path.relative_to(self.root).as_posix()
            if path.is_relative_to(self.root)
            else str(path)
        )
        if name == "list_directory":
            with os.scandir(path) as entries:
                page = list(islice(entries, 81))
            return {
                "path": relative,
                "entries": sorted(
                    entry.name + ("/" if entry.is_dir(follow_symlinks=False) else "")
                    for entry in page[:80]
                ),
                "truncated": len(page) > 80,
            }
        if name == "read_file":
            offset = args.get("offset", 0)
            if type(offset) is not int or offset < 0:
                raise ValueError("offset must be a non-negative integer")
            text = self._read_text(path)
            page_end = offset + MAX_READ_CHARS
            return {
                "path": relative,
                "content": text[offset:page_end],
                "next_offset": page_end if page_end < len(text) else None,
            }
        if name == "write_file":
            updated = args.get("content")
            if not isinstance(updated, str):
                raise ValueError("content must be a string")
        elif name == "edit_file":
            old_text, new_text = args.get("old_text"), args.get("new_text")
            if (
                not isinstance(old_text, str)
                or not old_text
                or not isinstance(new_text, str)
            ):
                raise ValueError(
                    "old_text must be non-empty and new_text must be a string"
                )
            text = self._read_text(path)
            first = text.find(old_text)
            if first == -1 or text.find(old_text, first + 1) != -1:
                raise ValueError("old_text must match exactly once")
            updated = text[:first] + new_text + text[first + len(old_text) :]
        else:
            raise ValueError(f"Unknown workspace file tool {name!r}")
        contents = updated.encode("utf-8")
        if len(contents) > MAX_FILE_BYTES:
            raise ValueError(f"Workspace file exceeds {MAX_FILE_BYTES:,} bytes")
        self._write(path, contents)
        return {
            "path": relative,
            "absolute_path": str(path),
            "bytes_written": len(contents),
        }

    @staticmethod
    def _read_text(path: Path) -> str:
        if not path.is_file():
            raise ValueError("path must be an existing regular file")
        with path.open("rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"Workspace file exceeds {MAX_FILE_BYTES:,} bytes")
        return raw.decode("utf-8")

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        mode = 0o644
        if path.exists():
            existing = path.stat().st_mode
            if not stat.S_ISREG(existing):
                raise ValueError("path must name a regular file")
            mode = stat.S_IMODE(existing)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                temporary.chmod(mode)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
