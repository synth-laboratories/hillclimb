"""Proposer guidelines and read-only problem context materialization."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ._common import (
    OptimizerConfigError,
    PathSecurityError,
    _CONTEXT_MANIFEST_SCHEMA,
    _GUIDELINES_MANIFEST_SCHEMA,
    _ensure_within_base,
    _is_heldout_relative_path,
    _reject_unknown_keys,
    _require_int,
    _require_nonempty_str,
    _require_str_tuple,
    _sha256_bytes,
    _sha256_json,
    _validate_relative_pattern,
)

if TYPE_CHECKING:
    from .schema import OptimizerConfig


@dataclass(frozen=True, slots=True)
class StyleExampleDigest:
    path: str
    sha256: str
    size_bytes: int
    content: str


@dataclass(frozen=True, slots=True)
class ProposerGuidelinesConfig:
    format: str = "structured_markdown"
    max_chars: int = 4000
    required_placeholders: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    style_examples: tuple[StyleExampleDigest, ...] = ()
    manifest_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.manifest_sha256:
            object.__setattr__(
                self, "manifest_sha256", _sha256_json(self.to_manifest_body())
            )

    def to_manifest_body(self) -> dict[str, object]:
        return {
            "schema": _GUIDELINES_MANIFEST_SCHEMA,
            "format": self.format,
            "max_chars": self.max_chars,
            "required_placeholders": list(self.required_placeholders),
            "rules": list(self.rules),
            "style_examples": [
                {
                    "path": item.path,
                    "sha256": item.sha256,
                    "size_bytes": item.size_bytes,
                }
                for item in self.style_examples
            ],
        }

    def to_manifest(self) -> dict[str, object]:
        return {
            **self.to_manifest_body(),
            "manifest_sha256": self.manifest_sha256,
        }

    def to_gepa_guidance(self) -> dict[str, object]:
        guidelines = list(self.rules)
        if self.format:
            guidelines.append(f"Output format contract: {self.format} (max {self.max_chars} chars).")
        for placeholder in self.required_placeholders:
            guidelines.append(f"Preserve required placeholder `{placeholder}`.")
        for example in self.style_examples:
            excerpt = example.content.strip()
            if excerpt:
                guidelines.append(f"Style example ({example.path}): {excerpt}")
        return {
            "schema_version": "hillclimb.gepa.guidance.v1",
            "reflective_proposer": {
                "summary": (
                    "Improve the target lever instruction while strictly obeying the declared "
                    "guidelines, length limits, and required placeholders."
                ),
                "guidelines": guidelines
                or ["Keep instructions concise, deterministic, and grounded in feedback."],
            },
            "system_aware_merger": {
                "summary": "Merge complementary frontier instructions without violating guidelines.",
                "guidelines": guidelines
                or ["Combine complementary strengths concisely without duplication."],
            },
        }

    def validate_output(self, text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise OptimizerConfigError("proposed instruction must be non-empty text")
        if len(text) > self.max_chars:
            raise OptimizerConfigError(
                f"proposed instruction exceeds max_chars ({len(text)} > {self.max_chars})"
            )
        for placeholder in self.required_placeholders:
            if placeholder not in text:
                raise OptimizerConfigError(
                    f"proposed instruction is missing required placeholder {placeholder!r}"
                )


@dataclass(frozen=True, slots=True)
class ContextFileEntry:
    relative_path: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ContextManifest:
    dest_dir: Path
    manifest_path: Path
    manifest_sha256: str
    total_bytes: int
    allow_search: bool
    files: tuple[ContextFileEntry, ...]


@dataclass(frozen=True, slots=True)
class ProposerContextConfig:
    files: tuple[str, ...] = ()
    max_total_bytes: int = 262_144
    allow_search: bool = True
    base_dir: Optional[Path] = None


def _parse_guidelines(
    raw: Mapping[str, object], base_dir: Path
) -> ProposerGuidelinesConfig:
    _reject_unknown_keys(
        raw,
        frozenset({"format", "max_chars", "required_placeholders", "rules", "style_examples"}),
        "proposer.guidelines",
    )
    fmt = _require_nonempty_str(
        raw.get("format", "structured_markdown"), "proposer.guidelines.format"
    )
    max_chars = _require_int(
        raw.get("max_chars", 4000), "proposer.guidelines.max_chars", minimum=1, maximum=1_000_000
    )
    placeholders = _require_str_tuple(
        raw.get("required_placeholders", ()),
        "proposer.guidelines.required_placeholders",
    )
    rules = _require_str_tuple(raw.get("rules", ()), "proposer.guidelines.rules")
    raw_examples = _require_str_tuple(
        raw.get("style_examples", ()), "proposer.guidelines.style_examples"
    )

    digests: list[StyleExampleDigest] = []
    seen_paths: set[str] = set()
    for rel_text in raw_examples:
        rel_path = _validate_relative_pattern(rel_text, "proposer.guidelines.style_examples")
        resolved = _ensure_within_base(base_dir / rel_path, base_dir, "style_example")
        if not resolved.is_file():
            raise PathSecurityError(f"missing style example file: {rel_text}")
        raw_bytes = resolved.read_bytes()
        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise OptimizerConfigError(
                f"style example {rel_text!r} must be valid UTF-8"
            ) from error
        posix_rel = rel_path.as_posix()
        if posix_rel in seen_paths:
            raise OptimizerConfigError(f"duplicate style example path: {posix_rel!r}")
        seen_paths.add(posix_rel)
        digests.append(
            StyleExampleDigest(
                path=posix_rel,
                sha256=_sha256_bytes(raw_bytes),
                size_bytes=len(raw_bytes),
                content=content,
            )
        )
    return ProposerGuidelinesConfig(
        format=fmt,
        max_chars=max_chars,
        required_placeholders=placeholders,
        rules=rules,
        style_examples=tuple(digests),
    )


def _parse_context(raw: Mapping[str, object], base_dir: Path) -> ProposerContextConfig:
    _reject_unknown_keys(
        raw, frozenset({"files", "max_total_bytes", "allow_search"}), "proposer.context"
    )
    files = _require_str_tuple(raw.get("files", ()), "proposer.context.files")
    for pattern in files:
        rel = _validate_relative_pattern(pattern, "proposer.context.files")
        if _is_heldout_relative_path(rel):
            raise PathSecurityError(
                f"proposer.context cannot reference held-out split path {pattern!r}"
            )
    max_total_bytes = _require_int(
        raw.get("max_total_bytes", 262_144),
        "proposer.context.max_total_bytes",
        minimum=1,
        maximum=64 * 1024 * 1024,
    )
    allow_search = raw.get("allow_search", True)
    if type(allow_search) is not bool:
        raise OptimizerConfigError("proposer.context.allow_search must be boolean")
    return ProposerContextConfig(
        files=files,
        max_total_bytes=max_total_bytes,
        allow_search=allow_search,
        base_dir=base_dir.resolve(),
    )


def _matches_forbidden(
    resolved_file: Path,
    relative_file: Path,
    resolved_base: Path,
    forbidden_paths: Sequence[Path | str],
) -> bool:
    for item in forbidden_paths:
        raw_str = str(item)
        if any(ch in raw_str for ch in ("*", "?", "[")):
            if relative_file.match(raw_str) or resolved_file.match(raw_str):
                return True
            continue
        candidate = Path(item)
        if not candidate.is_absolute():
            candidate = resolved_base / candidate
        resolved_forbidden = candidate.resolve()
        if resolved_file == resolved_forbidden:
            return True
        try:
            resolved_file.relative_to(resolved_forbidden)
            return True
        except ValueError:
            pass
    return False


def _set_readonly_permissions(dest_dir: Path, created_files: Sequence[Path]) -> None:
    for file_path in created_files:
        os.chmod(file_path, stat.S_IRUSR)
    subdirs: list[Path] = []
    for root, dirnames, _ in os.walk(dest_dir):
        for name in dirnames:
            subdirs.append(Path(root) / name)
    for subdir in sorted(subdirs, key=lambda p: len(p.parts), reverse=True):
        os.chmod(subdir, stat.S_IRUSR | stat.S_IXUSR)
    os.chmod(dest_dir, stat.S_IRUSR | stat.S_IXUSR)


def materialize_problem_context(
    cfg: OptimizerConfig | ProposerContextConfig,
    dest_dir: Path | str,
    *,
    forbidden_paths: Optional[Sequence[Path | str]] = None,
    base_dir: Optional[Path] = None,
) -> ContextManifest:
    """Materialize declared ``[proposer.context]`` files read-only (0500/0400) with manifest.json."""
    context_cfg = cfg if isinstance(cfg, ProposerContextConfig) else cfg.proposer.context
    root_base = (base_dir or context_cfg.base_dir or Path.cwd()).resolve()
    dest = Path(dest_dir).resolve()
    forbidden = tuple(forbidden_paths or ())

    matched_files: dict[str, tuple[Path, bytes]] = {}
    for pattern in context_cfg.files:
        rel_pattern = _validate_relative_pattern(pattern, "proposer.context.files")
        if _is_heldout_relative_path(rel_pattern):
            raise PathSecurityError(
                f"proposer.context refuses held-out split pattern {pattern!r}"
            )
        if any(ch in pattern for ch in ("*", "?", "[")):
            hits = sorted(root_base.glob(pattern))
        else:
            hits = [root_base / rel_pattern]
        regular_hits = [path for path in hits if path.exists() or path.is_symlink()]
        if not regular_hits:
            raise PathSecurityError(
                f"proposer.context pattern matched no files: {pattern!r}"
            )
        for hit in regular_hits:
            resolved = _ensure_within_base(hit, root_base, "proposer.context file")
            if not resolved.is_file():
                raise PathSecurityError(
                    f"proposer.context entry is not a regular file: {hit}"
                )
            rel = resolved.relative_to(root_base)
            if _is_heldout_relative_path(rel) or _matches_forbidden(
                resolved, rel, root_base, forbidden
            ):
                raise PathSecurityError(
                    f"proposer.context refuses held-out or forbidden path: {rel.as_posix()!r}"
                )
            key = rel.as_posix()
            if key not in matched_files:
                matched_files[key] = (resolved, resolved.read_bytes())

    total_bytes = sum(len(data) for _, data in matched_files.values())
    if total_bytes > context_cfg.max_total_bytes:
        raise PathSecurityError(
            f"proposer.context total bytes ({total_bytes}) exceeds max_total_bytes "
            f"({context_cfg.max_total_bytes})"
        )

    if dest.exists():
        if dest.is_symlink() or not dest.is_dir():
            raise PathSecurityError(f"context destination must be a directory: {dest}")
        if any(dest.iterdir()):
            raise PathSecurityError(
                f"context destination directory must be empty: {dest}"
            )
    else:
        dest.mkdir(parents=True, mode=0o700)

    created_files: list[Path] = []
    entries: list[ContextFileEntry] = []
    for rel_posix in sorted(matched_files):
        _, payload = matched_files[rel_posix]
        target_path = dest / rel_posix
        target_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        target_path.write_bytes(payload)
        created_files.append(target_path)
        entries.append(
            ContextFileEntry(
                relative_path=rel_posix,
                sha256=_sha256_bytes(payload),
                size_bytes=len(payload),
            )
        )

    manifest_body = {
        "schema": _CONTEXT_MANIFEST_SCHEMA,
        "allow_search": context_cfg.allow_search,
        "max_total_bytes": context_cfg.max_total_bytes,
        "total_bytes": total_bytes,
        "files": [
            {
                "path": entry.relative_path,
                "sha256": entry.sha256,
                "size_bytes": entry.size_bytes,
            }
            for entry in entries
        ],
    }
    manifest_sha256 = _sha256_json(manifest_body)
    manifest_doc = {**manifest_body, "manifest_sha256": manifest_sha256}
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    created_files.append(manifest_path)

    _set_readonly_permissions(dest, created_files)

    return ContextManifest(
        dest_dir=dest,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        total_bytes=total_bytes,
        allow_search=context_cfg.allow_search,
        files=tuple(entries),
    )
