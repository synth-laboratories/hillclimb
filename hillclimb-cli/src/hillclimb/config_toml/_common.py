"""Shared errors, constants, and validation helpers for ``hillclimb.config_toml``."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

from ..client import HillclimbError
from ..removed_knobs import PLATEAU_ROUND_KEYS, PLATEAU_ROUNDS_REMOVED_MESSAGE, ROUND_KEYS, ROUNDS_REMOVED_MESSAGE

_SCHEMA_VERSION = "hillclimb.optimizer.v1"
_CONTEXT_MANIFEST_SCHEMA = "hillclimb.problem-context-manifest.v1"
_GUIDELINES_MANIFEST_SCHEMA = "hillclimb.proposer-guidelines.v1"
_HELD_OUT_STEMS = frozenset({"heldout", "held_out", "final_test"})


class OptimizerConfigError(HillclimbError, ValueError):
    """Raised when ``optimizer.toml`` or a derived runtime guard fails validation."""


class WriteMaskViolation(OptimizerConfigError):
    """Raised when a proposal or patch attempts to write a locked or undeclared lever."""


class PathSecurityError(OptimizerConfigError):
    """Raised on path traversal, symlink escape, missing input, or held-out split leaks."""


class RubricParseError(OptimizerConfigError):
    """Raised when rubric judge parse failures exceed the configured threshold."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json(value).encode("utf-8"))


def _require_mapping(value: object, section: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise OptimizerConfigError(f"[{section}] must be a TOML table")
    return value


def _reject_unknown_keys(
    table: Mapping[str, object], allowed: frozenset[str], section: str
) -> None:
    for key in sorted(set(table) & ROUND_KEYS - allowed):
        raise OptimizerConfigError(f"[{section}] {key}: {ROUNDS_REMOVED_MESSAGE}")
    for key in sorted(set(table) & PLATEAU_ROUND_KEYS - allowed):
        raise OptimizerConfigError(f"[{section}] {key}: {PLATEAU_ROUNDS_REMOVED_MESSAGE}")
    unknown = set(table) - allowed
    if unknown:
        joined = ", ".join(sorted(unknown))
        raise OptimizerConfigError(f"[{section}] contains unknown key(s): {joined}")


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise OptimizerConfigError(f"{label} must be a non-empty string")
    return value


def _require_str_tuple(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise OptimizerConfigError(f"{label} must be an array of strings")
    return tuple(_require_nonempty_str(item, label) for item in value)


def _require_bool(value: object, label: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    raise OptimizerConfigError(f"{label} must be a boolean")


def _require_int(
    value: object, label: str, *, minimum: int = 1, maximum: Optional[int] = None
) -> int:
    if type(value) is not int or value < minimum:
        raise OptimizerConfigError(f"{label} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise OptimizerConfigError(f"{label} must be <= {maximum}")
    return value


def _require_float(
    value: object, label: str, *, minimum: Optional[float] = None, allow_zero: bool = True
) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise OptimizerConfigError(f"{label} must be a finite number")
    result = float(value)
    if minimum is not None:
        if allow_zero and result < minimum:
            raise OptimizerConfigError(f"{label} must be >= {minimum}")
        if not allow_zero and result <= minimum:
            raise OptimizerConfigError(f"{label} must be > {minimum}")
    return result


def _validate_relative_pattern(raw_path: str, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise PathSecurityError(f"{label} must be a non-empty relative path")
    if raw_path.startswith("~") or "\\" in raw_path:
        raise PathSecurityError(f"{label} cannot use '~' or backslashes: {raw_path!r}")
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise PathSecurityError(f"{label} must be relative, not absolute: {raw_path!r}")
    if ".." in candidate.parts:
        raise PathSecurityError(f"{label} rejects path traversal ('..'): {raw_path!r}")
    return candidate


def _ensure_within_base(path: Path, base_dir: Path, label: str) -> Path:
    resolved_base = base_dir.resolve()
    if path.is_symlink():
        raise PathSecurityError(f"{label} refuses symbolic link: {path}")
    resolved = path.resolve()
    try:
        resolved.relative_to(resolved_base)
    except ValueError as error:
        raise PathSecurityError(
            f"{label} escapes base directory {resolved_base}: {resolved}"
        ) from error
    return resolved


def _is_heldout_relative_path(relative: Path) -> bool:
    for part in relative.parts:
        lower = part.lower()
        stem = Path(lower).stem
        if lower in _HELD_OUT_STEMS or stem in _HELD_OUT_STEMS:
            return True
        if any(
            stem.startswith(f"{token}_") or stem.startswith(f"{token}-")
            for token in _HELD_OUT_STEMS
        ):
            return True
    return False
