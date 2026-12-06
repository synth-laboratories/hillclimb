"""Skill bundle validation, SHA-256 tree hashing, and namespace non-shadowing for MCP skills."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Optional

from ..config_toml._common import (
    PathSecurityError,
    _ensure_within_base,
    _is_heldout_relative_path,
    _validate_relative_pattern,
)
from .errors import RefusalItem, RequestRefusalError

__all__ = [
    "DEFAULT_SKILL_BYTES_MAX",
    "SkillBundle",
    "SkillFileEntry",
    "SkillNamespace",
    "build_skill_bundle",
    "compute_skill_digest",
    "load_skill_path",
    "parse_skill_markdown",
    "resolve_skill_catalog",
]

DEFAULT_SKILL_BYTES_MAX = 1_048_576
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ROLE_NAME_RE = re.compile(r"^(\*|[a-z0-9][a-z0-9_-]{0,63})$")
_ALLOWED_FRONTMATTER_KEYS = frozenset({"name", "description", "roles"})


class SkillNamespace(StrEnum):
    """Isolated skill authority namespaces served over ``--agent-slot`` MCP."""

    TOPOLOGY = "topology"
    CALLER = "caller"


@dataclass(frozen=True, slots=True)
class SkillFileEntry:
    """Single UTF-8 file inside a ``SkillBundle``."""

    rel_path: str
    content: str
    sha256: str
    size_bytes: int
    is_script: bool

    def to_dict(self, *, include_content: bool = False) -> dict[str, object]:
        doc: dict[str, object] = {
            "rel_path": self.rel_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "is_script": self.is_script,
        }
        if include_content:
            doc["content"] = self.content
        return doc


def _sha256_prefixed(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _normalize_skill_rel_path(rel_path: str, *, source: str) -> str:
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path or "\\" in rel_path:
        raise PathSecurityError(f"{source}: invalid skill file path {rel_path!r}")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or not posix.parts or ".." in posix.parts or "." in posix.parts:
        raise PathSecurityError(f"{source}: skill file path rejects traversal {rel_path!r}")
    if _is_heldout_relative_path(Path(posix.as_posix())):
        raise PathSecurityError(f"{source}: skill file cannot reference held-out split path {rel_path!r}")
    return posix.as_posix()


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1].strip()
    return val


def parse_skill_markdown(
    markdown: str,
    *,
    source: str = "SKILL.md",
) -> tuple[str, str, tuple[str, ...], str]:
    """Parse strict YAML frontmatter ``(name, description, roles, body)`` from ``SKILL.md``."""
    if not isinstance(markdown, str) or not markdown.strip() or "\x00" in markdown:
        raise RequestRefusalError(
            f"{source} must be non-empty UTF-8 markdown with YAML frontmatter",
            code="invalid_skill_frontmatter",
            field="affordances.skills",
        )
    normalized = markdown.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise RequestRefusalError(
            f"{source} must start with '---' YAML frontmatter defining name and description",
            code="invalid_skill_frontmatter",
            field="affordances.skills",
        )
    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        if normalized.endswith("\n---"):
            end_idx = len(normalized) - 4
            body = ""
        else:
            raise RequestRefusalError(
                f"{source} has unterminated YAML frontmatter",
                code="invalid_skill_frontmatter",
                field="affordances.skills",
            )
    else:
        body = normalized[end_idx + 5 :]

    header_lines = normalized[4:end_idx].splitlines()
    scalars: dict[str, str] = {}
    roles_list: list[str] = []
    in_roles_block = False

    for line in header_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if in_roles_block and stripped.startswith("- "):
            roles_list.append(_unquote_yaml_scalar(stripped[2:]))
            continue
        in_roles_block = False
        key, sep, rest = line.partition(":")
        if not sep:
            raise RequestRefusalError(
                f"{source} frontmatter contains malformed line: {line!r}",
                code="invalid_skill_frontmatter",
                field="affordances.skills",
            )
        clean_key = key.strip()
        if clean_key not in _ALLOWED_FRONTMATTER_KEYS:
            raise RequestRefusalError(
                f"{source} frontmatter contains unsupported key {clean_key!r}; "
                f"allowed: {sorted(_ALLOWED_FRONTMATTER_KEYS)}",
                code="unknown_skill_frontmatter_key",
                field="affordances.skills",
            )
        clean_val = rest.strip()
        if clean_key == "roles":
            if not clean_val:
                in_roles_block = True
            elif clean_val.startswith("[") and clean_val.endswith("]"):
                inner = clean_val[1:-1].strip()
                if inner:
                    roles_list.extend(_unquote_yaml_scalar(part) for part in inner.split(","))
            else:
                roles_list.append(_unquote_yaml_scalar(clean_val))
        else:
            scalars[clean_key] = _unquote_yaml_scalar(clean_val)

    name = scalars.get("name", "").strip().lower()
    description = scalars.get("description", "").strip()
    if not name or not _SKILL_NAME_RE.fullmatch(name):
        raise RequestRefusalError(
            f"{source} frontmatter requires slug 'name' matching {_SKILL_NAME_RE.pattern}, got {name!r}",
            code="invalid_skill_name",
            field="affordances.skills",
        )
    if not description:
        raise RequestRefusalError(
            f"{source} frontmatter requires non-empty 'description'",
            code="invalid_skill_description",
            field="affordances.skills",
        )

    roles = tuple(dict.fromkeys(r.strip().lower() for r in roles_list if r.strip())) or ("*",)
    for role in roles:
        if not _ROLE_NAME_RE.fullmatch(role):
            raise RequestRefusalError(
                f"{source} frontmatter role {role!r} is invalid",
                code="invalid_skill_role",
                field="affordances.skills",
            )
    return name, description, roles, body


def compute_skill_digest(
    *,
    namespace: SkillNamespace,
    name: str,
    description: str,
    roles: Sequence[str],
    files: Sequence[SkillFileEntry],
) -> str:
    """Compute canonical SHA-256 tree digest over skill metadata and sorted file hashes."""
    manifest = {
        "schema": "synth.skill.bundle.v1",
        "namespace": namespace.value,
        "name": name,
        "description": description,
        "roles": list(roles),
        "files": [
            {
                "rel_path": entry.rel_path,
                "sha256": entry.sha256,
                "size_bytes": entry.size_bytes,
                "is_script": entry.is_script,
            }
            for entry in sorted(files, key=lambda item: item.rel_path)
        ],
    }
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_prefixed(encoded)


@dataclass(frozen=True, slots=True)
class SkillBundle:
    """Immutable, content-addressed procedural skill package."""

    namespace: SkillNamespace
    name: str
    description: str
    roles: tuple[str, ...]
    skill_md: str
    files: tuple[SkillFileEntry, ...]
    has_scripts: bool
    total_bytes: int
    digest_sha256: str

    @property
    def skill_id(self) -> str:
        return f"{self.namespace.value}/{self.name}"

    @property
    def prompt_name(self) -> str:
        return f"skill:{self.namespace.value}:{self.name}"

    def matches_role(self, role: str) -> bool:
        clean = role.strip().lower().lstrip("@")
        return "*" in self.roles or clean in self.roles

    def read_file(self, rel_path: str = "SKILL.md", *, allow_scripts: bool = False) -> str:
        norm = _normalize_skill_rel_path(rel_path, source=self.skill_id)
        for entry in self.files:
            if entry.rel_path == norm:
                if entry.is_script and not allow_scripts:
                    raise RequestRefusalError(
                        f"Skill script {self.skill_id}:{norm} is disabled unless allow_scripts=true",
                        code="skill_scripts_disabled",
                        field="affordances.skills.allow_scripts",
                    )
                return entry.content
        raise KeyError(f"File {norm!r} not found in skill {self.skill_id!r}")

    def to_dict(self, *, include_content: bool = False) -> dict[str, object]:
        return {
            "namespace": self.namespace.value,
            "name": self.name,
            "skill_id": self.skill_id,
            "description": self.description,
            "roles": list(self.roles),
            "has_scripts": self.has_scripts,
            "total_bytes": self.total_bytes,
            "digest_sha256": self.digest_sha256,
            "files": [f.to_dict(include_content=include_content) for f in self.files],
        }

    @classmethod
    def from_wire(
        cls,
        raw: Mapping[str, object],
        *,
        expected_namespace: Optional[SkillNamespace] = SkillNamespace.CALLER,
    ) -> SkillBundle:
        raw_ns = str(raw.get("namespace", "caller")).strip().lower()
        try:
            ns = SkillNamespace(raw_ns)
        except ValueError as error:
            raise RequestRefusalError(
                f"Unsupported skill namespace {raw_ns!r}",
                code="invalid_skill_namespace",
                field="affordances.skills.bundles",
            ) from error
        if expected_namespace is not None and ns is not expected_namespace:
            raise RequestRefusalError(
                f"Caller skill bundle cannot declare namespace {ns.value!r} (expected {expected_namespace.value!r})",
                code="skill_namespace_collision",
                field="affordances.skills.bundles",
            )
        raw_files = raw.get("files")
        file_map: dict[str, str] = {}
        if isinstance(raw_files, Sequence) and not isinstance(raw_files, (str, bytes)):
            for item in raw_files:
                if not isinstance(item, Mapping):
                    raise RequestRefusalError(
                        "Skill bundle file entry must be an object",
                        code="invalid_skill_bundle",
                        field="affordances.skills.bundles",
                    )
                rel = str(item.get("rel_path", ""))
                content = item.get("content")
                if not isinstance(content, str):
                    raise RequestRefusalError(
                        f"Skill bundle file {rel!r} must include UTF-8 'content'",
                        code="invalid_skill_bundle",
                        field="affordances.skills.bundles",
                    )
                expected_file_sha = item.get("sha256")
                actual_file_sha = _sha256_prefixed(content.encode("utf-8"))
                if expected_file_sha is not None and expected_file_sha != actual_file_sha:
                    raise RequestRefusalError(
                        f"Skill file {rel!r} sha256 mismatch ({expected_file_sha!r} != {actual_file_sha!r})",
                        code="skill_digest_mismatch",
                        field="affordances.skills.bundles",
                    )
                file_map[rel] = content
        elif isinstance(raw.get("skill_md"), str):
            file_map["SKILL.md"] = str(raw["skill_md"])
        else:
            raise RequestRefusalError(
                "Skill bundle requires 'files' array or 'skill_md'",
                code="invalid_skill_bundle",
                field="affordances.skills.bundles",
            )

        bundle = build_skill_bundle(ns, file_map, source="affordances.skills.bundles")
        declared_digest = raw.get("digest_sha256")
        if declared_digest is not None and declared_digest != bundle.digest_sha256:
            raise RequestRefusalError(
                f"Skill bundle {bundle.skill_id!r} digest mismatch "
                f"({declared_digest!r} != {bundle.digest_sha256!r})",
                code="skill_digest_mismatch",
                field="affordances.skills.bundles",
            )
        return bundle


def build_skill_bundle(
    namespace: SkillNamespace,
    files_by_rel_path: Mapping[str, str],
    *,
    source: str = "skill",
) -> SkillBundle:
    """Build and hash a validated ``SkillBundle`` from ``{rel_path: utf8_text}``."""
    if "SKILL.md" not in files_by_rel_path:
        raise RequestRefusalError(
            f"{source}: skill bundle must include 'SKILL.md'",
            code="missing_skill_md",
            field="affordances.skills",
        )
    name, description, roles, _ = parse_skill_markdown(
        files_by_rel_path["SKILL.md"], source=f"{source}/SKILL.md"
    )
    entries: list[SkillFileEntry] = []
    for raw_rel, content in sorted(files_by_rel_path.items()):
        norm_rel = _normalize_skill_rel_path(raw_rel, source=source)
        if not isinstance(content, str) or "\x00" in content:
            raise RequestRefusalError(
                f"{source}/{norm_rel} must be valid UTF-8 text without NUL bytes",
                code="invalid_skill_file",
                field="affordances.skills",
            )
        raw_bytes = content.encode("utf-8")
        entries.append(
            SkillFileEntry(
                rel_path=norm_rel,
                content=content,
                sha256=_sha256_prefixed(raw_bytes),
                size_bytes=len(raw_bytes),
                is_script=norm_rel.startswith("scripts/"),
            )
        )
    sorted_entries = tuple(sorted(entries, key=lambda item: item.rel_path))
    total_bytes = sum(item.size_bytes for item in sorted_entries)
    has_scripts = any(item.is_script for item in sorted_entries)
    digest = compute_skill_digest(
        namespace=namespace,
        name=name,
        description=description,
        roles=roles,
        files=sorted_entries,
    )
    return SkillBundle(
        namespace=namespace,
        name=name,
        description=description,
        roles=roles,
        skill_md=files_by_rel_path["SKILL.md"],
        files=sorted_entries,
        has_scripts=has_scripts,
        total_bytes=total_bytes,
        digest_sha256=digest,
    )


def _ensure_no_symlinks_between(target: Path, resolved_base: Path, label: str) -> Path:
    if target.is_symlink():
        raise PathSecurityError(f"{label} refuses symbolic link: {target}")
    current = target
    while True:
        if current.is_symlink():
            raise PathSecurityError(f"{label} refuses symbolic link ancestor: {current}")
        if current == current.parent or current.resolve() == resolved_base:
            break
        current = current.parent
    return _ensure_within_base(target, resolved_base, label)


def load_skill_path(
    raw_path: str | Path,
    *,
    base_dir: Path,
    namespace: SkillNamespace = SkillNamespace.CALLER,
) -> SkillBundle:
    """Load a skill directory (or ``SKILL.md`` file) safely inside ``base_dir``."""
    resolved_base = base_dir.resolve()
    rel = _validate_relative_pattern(str(raw_path), "affordances.skills.paths")
    if _is_heldout_relative_path(rel):
        raise PathSecurityError(
            f"affordances.skills.paths refuses held-out split path: {raw_path!r}"
        )
    candidate = resolved_base / rel
    if not candidate.exists() and not candidate.is_symlink():
        raise PathSecurityError(f"Skill path does not exist: {raw_path!r}")
    resolved = _ensure_no_symlinks_between(candidate, resolved_base, "affordances.skills.paths")

    skill_root = resolved.parent if resolved.is_file() else resolved
    if resolved.is_file() and resolved.name != "SKILL.md":
        raise RequestRefusalError(
            f"Skill file path must point to a directory or 'SKILL.md', got {raw_path!r}",
            code="invalid_skill_path",
            field="affordances.skills.paths",
        )
    skill_md_path = skill_root / "SKILL.md"
    if not skill_md_path.exists() and not skill_md_path.is_symlink():
        raise RequestRefusalError(
            f"Skill directory {raw_path!r} does not contain 'SKILL.md'",
            code="missing_skill_md",
            field="affordances.skills.paths",
        )

    files_map: dict[str, str] = {}
    if resolved.is_file():
        candidates = [resolved]
    else:
        candidates = sorted(skill_root.rglob("*"))

    for entry in candidates:
        checked = _ensure_no_symlinks_between(entry, resolved_base, "affordances.skills.paths")
        if checked.is_dir():
            continue
        rel_inside = checked.relative_to(skill_root)
        if _is_heldout_relative_path(rel_inside):
            raise PathSecurityError(
                f"Skill bundle refuses held-out split file: {rel_inside.as_posix()!r}"
            )
        try:
            text = checked.read_bytes().decode("utf-8")
        except UnicodeDecodeError as error:
            raise RequestRefusalError(
                f"Skill file {rel_inside.as_posix()!r} must be valid UTF-8",
                code="invalid_skill_file",
                field="affordances.skills.paths",
            ) from error
        files_map[rel_inside.as_posix()] = text

    return build_skill_bundle(namespace, files_map, source=str(raw_path))


def resolve_skill_catalog(
    *,
    paths: Sequence[str] = (),
    bundles: Sequence[SkillBundle] = (),
    bytes_max: int = DEFAULT_SKILL_BYTES_MAX,
    allow_scripts: bool = False,
    allow_shell_in_sandbox: bool = False,
    topology_skills: Sequence[SkillBundle] = (),
    allow_topology_override: bool = False,
    base_dir: Optional[Path] = None,
) -> tuple[tuple[SkillBundle, ...], list[RefusalItem]]:
    """Validate and combine ``topology/*`` + ``caller/*`` skills, collecting preflight violations."""
    violations: list[RefusalItem] = []
    if allow_scripts and not allow_shell_in_sandbox:
        violations.append(
            RefusalItem(
                code="skill_scripts_require_shell",
                field="affordances.skills.allow_scripts",
                message=(
                    "affordances.skills.allow_scripts=true requires "
                    "affordances.tools.allow_shell_in_sandbox=true"
                ),
            )
        )

    topo_by_name: dict[str, SkillBundle] = {}
    for topo_skill in topology_skills:
        topo_by_name[topo_skill.name] = topo_skill

    root_dir = (base_dir or Path.cwd()).resolve()
    caller_loaded: list[SkillBundle] = []
    for raw_path in paths:
        try:
            caller_loaded.append(
                load_skill_path(raw_path, base_dir=root_dir, namespace=SkillNamespace.CALLER)
            )
        except RequestRefusalError as refusal:
            violations.extend(refusal.violations)

    for bundle in bundles:
        if bundle.namespace is not SkillNamespace.CALLER and not allow_topology_override:
            violations.append(
                RefusalItem(
                    code="skill_namespace_collision",
                    field="affordances.skills.bundles",
                    message=(
                        f"Caller skill {bundle.skill_id!r} cannot use reserved namespace 'topology' "
                        "without execution_override.allow_topology_skill_override=true"
                    ),
                )
            )
            continue
        caller_loaded.append(bundle)

    seen_caller: set[str] = set()
    accepted_caller: list[SkillBundle] = []
    for skill in caller_loaded:
        if skill.name in seen_caller:
            violations.append(
                RefusalItem(
                    code="duplicate_skill_name",
                    field="affordances.skills",
                    message=f"Duplicate caller skill name {skill.name!r}",
                )
            )
            continue
        if skill.name in topo_by_name and not allow_topology_override:
            violations.append(
                RefusalItem(
                    code="skill_namespace_collision",
                    field="affordances.skills",
                    message=(
                        f"Caller skill {skill.skill_id!r} cannot shadow topology skill "
                        f"'topology/{skill.name}'"
                    ),
                )
            )
            continue
        seen_caller.add(skill.name)
        accepted_caller.append(skill)

    caller_bytes = sum(item.total_bytes for item in accepted_caller)
    if caller_bytes > bytes_max:
        violations.append(
            RefusalItem(
                code="skill_bytes_exceeded",
                field="affordances.skills.bytes_max",
                message=f"Caller skills total {caller_bytes} bytes exceeds bytes_max ({bytes_max})",
            )
        )

    overridden_topo = (
        [s for s in topology_skills if s.name not in seen_caller]
        if allow_topology_override
        else list(topology_skills)
    )
    combined = tuple(overridden_topo + accepted_caller)
    return combined, violations
