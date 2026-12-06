"""First-class operator skill discovery, bounded reading, and session pinning for Hillclimb TUI.

Follows SynthStyle:
- `from __future__ import annotations` and explicit `__all__`.
- Frozen `OperatorSkillMeta(slots=True)` value objects with `__post_init__` invariants.
- Fail-closed path traversal & symlink escape enforcement via `PathSecurityError` (`ValueError`).
- Bounded file reads (`MAX_SKILL_READ_BYTES = 32_768`) without splitting UTF-8 codepoints.
- Zero swallowed errors.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..config_toml._common import (
    PathSecurityError,
    _ensure_within_base,
    _validate_relative_pattern,
)

__all__ = [
    "MAX_SKILL_READ_BYTES",
    "OperatorSkillMeta",
    "OperatorSkillRegistry",
    "PathSecurityError",
    "parse_skill_frontmatter",
]

MAX_SKILL_READ_BYTES = 32_768
_MAX_DISCOVERED_SKILLS = 256
_SKILL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True, slots=True)
class OperatorSkillMeta:
    """Immutable metadata for one discovered built-in or workspace operator skill."""

    skill_id: str
    name: str
    description: str
    source: str
    root_dir: Path
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.skill_id, str) or not self.skill_id.strip():
            raise ValueError("OperatorSkillMeta.skill_id must be a non-empty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("OperatorSkillMeta.name must be a non-empty string")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("OperatorSkillMeta.description must be a non-empty string")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("OperatorSkillMeta.source must be a non-empty string")
        if not isinstance(self.root_dir, Path):
            raise TypeError("OperatorSkillMeta.root_dir must be a pathlib.Path")
        if not isinstance(self.tags, tuple) or any(
            not isinstance(tag, str) or not tag.strip() for tag in self.tags
        ):
            raise ValueError(
                "OperatorSkillMeta.tags must be a tuple of non-empty strings"
            )

    def to_dict(self, *, pinned: bool = False) -> dict[str, Any]:
        """Serialize skill metadata into a JSON-safe summary dictionary."""
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "root_dir": str(self.root_dir),
            "tags": list(self.tags),
            "pinned": pinned,
        }


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and (
        (val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")
    ):
        return val[1:-1].strip()
    return val


def _parse_inline_tags(raw_val: str) -> list[str]:
    stripped = raw_val.strip()
    if not stripped:
        return []
    if stripped.startswith("[") and stripped.endswith("]"):
        inner = stripped[1:-1].strip()
        if not inner:
            return []
        return [
            item for part in inner.split(",") if (item := _unquote_yaml_scalar(part))
        ]
    if "," in stripped:
        return [
            item for part in stripped.split(",") if (item := _unquote_yaml_scalar(part))
        ]
    single = _unquote_yaml_scalar(stripped)
    return [single] if single else []


def parse_skill_frontmatter(
    markdown: str,
    *,
    source: str = "SKILL.md",
) -> tuple[str, str, tuple[str, ...], str]:
    """Parse YAML frontmatter ``(name, description, tags, body)`` from ``SKILL.md``."""
    if not isinstance(markdown, str) or not markdown.strip() or "\x00" in markdown:
        raise ValueError(
            f"{source}: SKILL.md must be non-empty UTF-8 text without NUL bytes"
        )

    normalized = markdown.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise ValueError(f"{source}: SKILL.md must begin with '---' YAML frontmatter")

    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        if normalized.endswith("\n---"):
            end_idx = len(normalized) - 4
            body = ""
        else:
            raise ValueError(f"{source}: unterminated YAML frontmatter")
    else:
        body = normalized[end_idx + 5 :]

    header_lines = normalized[4:end_idx].splitlines()
    scalars: dict[str, str] = {}
    tags_list: list[str] = []
    in_tags_block = False
    ignored_nested_indent: int | None = None
    block_scalar_key: str | None = None
    block_scalar_style: str | None = None
    block_scalar_lines: list[str] = []

    def _flush_block_scalar() -> None:
        nonlocal block_scalar_key, block_scalar_style, block_scalar_lines
        if block_scalar_key is None:
            return
        if block_scalar_style == "|":
            joined = "\n".join(line.strip() for line in block_scalar_lines).strip()
        else:
            joined = " ".join(
                line.strip() for line in block_scalar_lines if line.strip()
            ).strip()
        scalars[block_scalar_key] = joined
        block_scalar_key = None
        block_scalar_style = None
        block_scalar_lines = []

    for line in header_lines:
        if block_scalar_key is not None:
            if not line.strip():
                block_scalar_lines.append("")
                continue
            if line[0].isspace():
                block_scalar_lines.append(line)
                continue
            _flush_block_scalar()

        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(line.lstrip(" \t"))
        if ignored_nested_indent is not None:
            if indent > ignored_nested_indent:
                continue
            ignored_nested_indent = None

        if in_tags_block and stripped.startswith("- "):
            tag_val = _unquote_yaml_scalar(stripped[2:])
            if tag_val:
                tags_list.append(tag_val)
            continue
        in_tags_block = False

        if indent > 0 and stripped.startswith("- "):
            # Ignore YAML block lists belonging to non-core frontmatter keys (e.g. metadata/roles).
            continue

        key, sep, rest = line.partition(":")
        if not sep:
            raise ValueError(f"{source}: malformed YAML frontmatter line {line!r}")

        clean_key = key.strip()
        clean_val = rest.strip()
        if clean_key == "tags":
            if not clean_val:
                in_tags_block = True
            else:
                tags_list.extend(_parse_inline_tags(clean_val))
            continue

        if clean_key in {"name", "description"}:
            if clean_val in {">", "|", ">-", "|-"}:
                block_scalar_key = clean_key
                block_scalar_style = clean_val[0]
                block_scalar_lines = []
            else:
                scalars[clean_key] = _unquote_yaml_scalar(clean_val)
            continue

        if not clean_val:
            ignored_nested_indent = indent

    _flush_block_scalar()

    name = scalars.get("name", "").strip()
    description = scalars.get("description", "").strip()
    if not name:
        raise ValueError(f"{source}: YAML frontmatter requires non-empty 'name'")
    if not description:
        raise ValueError(f"{source}: YAML frontmatter requires non-empty 'description'")

    deduped_tags = tuple(dict.fromkeys(tag.strip() for tag in tags_list if tag.strip()))
    return name, description, deduped_tags, body


def _ensure_safe_skill_file_path(
    skill_root: Path, rel_path: str, *, skill_id: str
) -> Path:
    """Resolve ``rel_path`` strictly inside ``skill_root``, rejecting traversal and symlinks."""
    resolved_root = skill_root.resolve()
    rel = _validate_relative_pattern(rel_path, f"skill:{skill_id}")
    posix = PurePosixPath(rel.as_posix())
    if not posix.parts or "." in posix.parts or ".." in posix.parts:
        raise PathSecurityError(f"skill:{skill_id}: invalid relative path {rel_path!r}")

    candidate = resolved_root / rel
    current = candidate
    while True:
        if current.is_symlink():
            raise PathSecurityError(
                f"skill:{skill_id}: refuses symbolic link {current}"
            )
        if current == resolved_root or current == current.parent:
            break
        current = current.parent

    return _ensure_within_base(candidate, resolved_root, f"skill:{skill_id}")


def _decode_utf8_bounded(raw: bytes, max_bytes: int) -> tuple[str, bool]:
    """Decode bounded UTF-8 bytes without splitting a trailing multi-byte codepoint."""
    if len(raw) <= max_bytes:
        return raw.decode("utf-8"), False

    window = raw[:max_bytes]
    for cut in range(len(window), max(0, len(window) - 4), -1):
        try:
            return window[:cut].decode("utf-8"), True
        except UnicodeDecodeError as exc:
            # Only retry shorter slices when the failure is at the end of the cut window.
            if exc.start < max(0, cut - 4):
                raise ValueError(f"Skill file is not valid UTF-8: {exc}") from exc
    return window.decode("utf-8"), True


def _default_builtin_skills_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "skills"


class OperatorSkillRegistry:
    """Discover, query, safely read, and session-pin Hillclimb operator skills."""

    def __init__(
        self,
        *,
        builtin_dir: Path | None = None,
        workspace_root: Path | None = None,
        workspace_dirs: Sequence[Path] | None = None,
        max_read_bytes: int = MAX_SKILL_READ_BYTES,
    ) -> None:
        if max_read_bytes < 1:
            raise ValueError(f"max_read_bytes must be >= 1, got {max_read_bytes}")

        self._builtin_dir = builtin_dir
        self._explicit_builtin = builtin_dir is not None
        self._workspace_root = workspace_root
        self._workspace_dirs = (
            tuple(workspace_dirs) if workspace_dirs is not None else None
        )
        self._max_read_bytes = int(max_read_bytes)

        self._lock = threading.RLock()
        self._skills: dict[str, OperatorSkillMeta] = {}
        self._pinned: list[str] = []
        self.refresh()

    def _resolved_builtin_dir(self) -> Path | None:
        if self._builtin_dir is not None:
            return self._builtin_dir
        packaged = _default_builtin_skills_dir()
        if not packaged.is_dir():
            raise FileNotFoundError(
                f"Packaged operator skills directory missing: {packaged}"
            )
        return packaged

    def _resolved_workspace_dirs(self) -> tuple[Path, ...]:
        dirs: list[Path] = []
        if self._workspace_root is not None:
            dirs.append(self._workspace_root / ".agents" / "skills")
        if self._workspace_dirs is not None:
            dirs.extend(self._workspace_dirs)
        if self._workspace_root is None and self._workspace_dirs is None:
            dirs.append(Path.cwd() / ".agents" / "skills")
        return tuple(dict.fromkeys(dirs))

    def _scan_skills_dir(
        self, skills_dir: Path, *, source: str
    ) -> dict[str, OperatorSkillMeta]:
        if not skills_dir.is_dir():
            return {}
        discovered: dict[str, OperatorSkillMeta] = {}
        for child in sorted(skills_dir.iterdir(), key=lambda p: p.name):
            if child.name.startswith("."):
                continue
            if not child.is_dir():
                continue
            skill_id = child.name
            if not _SKILL_ID_RE.fullmatch(skill_id):
                raise ValueError(
                    f"Invalid skill directory name {skill_id!r} in {skills_dir}"
                )
            skill_root = child.resolve()
            skill_md = _ensure_safe_skill_file_path(
                skill_root, "SKILL.md", skill_id=skill_id
            )
            if not skill_md.is_file():
                continue
            raw_text = skill_md.read_text(encoding="utf-8")
            name, description, tags, _ = parse_skill_frontmatter(
                raw_text, source=str(skill_md)
            )
            discovered[skill_id] = OperatorSkillMeta(
                skill_id=skill_id,
                name=name,
                description=description,
                source=source,
                root_dir=skill_root,
                tags=tags,
            )
            if len(discovered) >= _MAX_DISCOVERED_SKILLS:
                break
        return discovered

    def refresh(self) -> None:
        """Reload built-in and optional workspace skills from disk."""
        loaded: dict[str, OperatorSkillMeta] = {}
        builtin_dir = self._resolved_builtin_dir()
        if builtin_dir is not None and (
            not self._explicit_builtin or builtin_dir.is_dir()
        ):
            loaded.update(self._scan_skills_dir(builtin_dir, source="builtin"))

        for ws_dir in self._resolved_workspace_dirs():
            loaded.update(self._scan_skills_dir(ws_dir, source="workspace"))

        with self._lock:
            self._skills = loaded
            self._pinned = [sid for sid in self._pinned if sid in loaded]

    def get_skill(self, skill_id: str) -> OperatorSkillMeta | None:
        """Return ``OperatorSkillMeta`` for ``skill_id`` or ``None`` if absent."""
        clean = skill_id.strip()
        if not clean:
            return None
        with self._lock:
            return self._skills.get(clean)

    def list_skills(self, query: str | None = None) -> list[dict[str, Any]]:
        """List discovered operator skills, optionally filtered by space/hyphen-separated tokens."""
        clean_query = (query or "").strip().lower()
        tokens = [
            tok
            for tok in clean_query.replace("-", " ").replace("_", " ").split()
            if tok
        ]
        with self._lock:
            pinned_set = set(self._pinned)
            metas = [self._skills[sid] for sid in sorted(self._skills)]

        results: list[dict[str, Any]] = []
        for meta in metas:
            if tokens:
                raw_haystack = " ".join(
                    (
                        meta.skill_id,
                        meta.name,
                        meta.description,
                        meta.source,
                        *meta.tags,
                    )
                ).lower()
                normalized_haystack = raw_haystack.replace("-", " ").replace("_", " ")
                if not all(
                    tok in raw_haystack or tok in normalized_haystack for tok in tokens
                ):
                    continue
            results.append(meta.to_dict(pinned=meta.skill_id in pinned_set))
        return results

    def read_skill(self, skill_id: str, path: str = "SKILL.md") -> dict[str, Any]:
        """Read a skill file safely within its root directory, bounded to ``32 KiB``."""
        clean_id = skill_id.strip() if isinstance(skill_id, str) else ""
        if not clean_id:
            raise ValueError("skill_id must be a non-empty string")
        with self._lock:
            meta = self._skills.get(clean_id)
            is_pinned = clean_id in self._pinned
        if meta is None:
            raise ValueError(f"Unknown operator skill: {clean_id!r}")

        safe_path = _ensure_safe_skill_file_path(meta.root_dir, path, skill_id=clean_id)
        if not safe_path.exists():
            raise FileNotFoundError(f"Skill file {path!r} not found in {clean_id!r}")
        if not safe_path.is_file():
            raise ValueError(
                f"Skill path {path!r} in {clean_id!r} is not a regular file"
            )

        total_bytes = safe_path.stat().st_size
        with safe_path.open("rb") as handle:
            raw = handle.read(self._max_read_bytes + 1)

        try:
            content, truncated = _decode_utf8_bounded(raw, self._max_read_bytes)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Skill file {path!r} in {clean_id!r} is not valid UTF-8"
            ) from exc

        rel_posix = safe_path.relative_to(meta.root_dir.resolve()).as_posix()
        return {
            "skill_id": meta.skill_id,
            "name": meta.name,
            "description": meta.description,
            "source": meta.source,
            "tags": list(meta.tags),
            "path": rel_posix,
            "content": content,
            "bytes_read": len(content.encode("utf-8")),
            "total_bytes": total_bytes,
            "max_bytes": self._max_read_bytes,
            "truncated": truncated,
            "pinned": is_pinned,
        }

    def pin_skill(self, skill_id: str) -> tuple[str, ...]:
        """Attach ``skill_id`` to the active TUI session in insertion order."""
        clean_id = skill_id.strip() if isinstance(skill_id, str) else ""
        if not clean_id:
            raise ValueError("skill_id must be a non-empty string")
        with self._lock:
            if clean_id not in self._skills:
                raise ValueError(f"Unknown operator skill: {clean_id!r}")
            if clean_id not in self._pinned:
                self._pinned.append(clean_id)
            return tuple(self._pinned)

    def unpin_skill(self, skill_id: str) -> tuple[str, ...]:
        """Detach ``skill_id`` from the active TUI session (idempotent for unpinned skills)."""
        clean_id = skill_id.strip() if isinstance(skill_id, str) else ""
        if not clean_id:
            raise ValueError("skill_id must be a non-empty string")
        with self._lock:
            if clean_id in self._pinned:
                self._pinned.remove(clean_id)
            return tuple(self._pinned)

    def pinned_skills(self) -> tuple[str, ...]:
        """Return currently session-pinned skill IDs in insertion order."""
        with self._lock:
            return tuple(self._pinned)
