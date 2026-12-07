"""Validation and schema helpers for Harbor launch context (`synth.harbor-context.v1`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "HARBOR_CONTEXT_SCHEMA_VERSION",
    "harbor_context_tool_schema",
    "validate_harbor_context",
]

HARBOR_CONTEXT_SCHEMA_VERSION = "synth.harbor-context.v1"
_REQUIRED_KEYS = frozenset({"schema_version", "context_root", "dockerfile_path"})
_ALLOWED_KEYS = _REQUIRED_KEYS | frozenset({"required_files", "base_image_ref", "base_image_layout", "suite_path"})
_MAX_REL_PATH_BYTES = 1024
_MAX_IMAGE_REF_LEN = 512
_MAX_REQUIRED_FILES = 10_000


def harbor_context_tool_schema() -> dict[str, Any]:
    """Return the JSON schema for `launch_run.inputs.harbor_context` (`synth.harbor-context.v1`)."""
    return {
        "type": "object",
        "description": (
            "Validated Harbor environment context (`synth.harbor-context.v1`) serialized as "
            "`inputs.harbor_context` for Cloud preflight and run launch."
        ),
        "additionalProperties": False,
        "properties": {
            "schema_version": {
                "type": "string",
                "enum": [HARBOR_CONTEXT_SCHEMA_VERSION],
            },
            "context_root": {"type": "string", "minLength": 1, "maxLength": _MAX_REL_PATH_BYTES},
            "dockerfile_path": {"type": "string", "minLength": 1, "maxLength": _MAX_REL_PATH_BYTES},
            "required_files": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": _MAX_REL_PATH_BYTES},
                "maxItems": _MAX_REQUIRED_FILES,
            },
            "base_image_ref": {"type": "string", "minLength": 1, "maxLength": _MAX_IMAGE_REF_LEN},
            "base_image_layout": {
                "type": "string", "minLength": 1, "maxLength": _MAX_REL_PATH_BYTES,
                "description": "OCI layout path; it must be among required_files.",
            },
            "suite_path": {"type": "string", "minLength": 1, "maxLength": _MAX_REL_PATH_BYTES},
        },
        "required": ["schema_version", "context_root", "dockerfile_path"],
    }


def _validate_rel_path(raw: Any, *, field_name: str, allow_dot: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a non-empty relative path string")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ValueError(f"{field_name} must be a valid non-empty relative path")
    if len(cleaned.encode("utf-8")) > _MAX_REL_PATH_BYTES:
        raise ValueError(f"{field_name} exceeds {_MAX_REL_PATH_BYTES} UTF-8 bytes")
    if cleaned.startswith("/") or "\\" in cleaned:
        raise ValueError(f"{field_name} must be a clean POSIX relative path, got {cleaned!r}")
    if cleaned == ".":
        if allow_dot:
            return "."
        raise ValueError(f"{field_name} must name a concrete relative path, not '.'")
    if cleaned.endswith("/"):
        raise ValueError(f"{field_name} must not end with '/': {cleaned!r}")
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{field_name} must not contain traversal or empty segments: {cleaned!r}")
    return cleaned


def validate_harbor_context(raw: Any) -> dict[str, Any]:
    """Strictly validate and normalize a `synth.harbor-context.v1` payload for Cloud launch."""
    if not isinstance(raw, Mapping):
        raise ValueError("harbor_context must be an object matching synth.harbor-context.v1")
    if unknown := set(raw) - _ALLOWED_KEYS:
        raise ValueError(f"Unsupported harbor_context fields: {', '.join(sorted(unknown))}")
    if missing := _REQUIRED_KEYS - set(raw):
        raise ValueError(f"harbor_context missing required fields: {', '.join(sorted(missing))}")

    schema_version = raw.get("schema_version")
    if schema_version != HARBOR_CONTEXT_SCHEMA_VERSION:
        raise ValueError(
            f"harbor_context.schema_version must be {HARBOR_CONTEXT_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    out: dict[str, Any] = {
        "schema_version": HARBOR_CONTEXT_SCHEMA_VERSION,
        "context_root": _validate_rel_path(
            raw["context_root"], field_name="harbor_context.context_root", allow_dot=True
        ),
        "dockerfile_path": _validate_rel_path(
            raw["dockerfile_path"], field_name="harbor_context.dockerfile_path", allow_dot=False
        ),
    }

    if "required_files" in raw:
        req_files = raw["required_files"]
        if (
            not isinstance(req_files, Sequence)
            or isinstance(req_files, (str, bytes, bytearray, Mapping))
            or len(req_files) > _MAX_REQUIRED_FILES
        ):
            raise ValueError(
                f"harbor_context.required_files must be a list of at most {_MAX_REQUIRED_FILES} relative paths"
            )
        out["required_files"] = [
            _validate_rel_path(item, field_name="harbor_context.required_files", allow_dot=False)
            for item in req_files
        ]

    if "base_image_ref" in raw:
        raw_ref = raw["base_image_ref"]
        if not isinstance(raw_ref, str):
            raise ValueError("harbor_context.base_image_ref must be a non-empty string")
        cleaned_ref = raw_ref.strip()
        if (
            not cleaned_ref
            or len(cleaned_ref) > _MAX_IMAGE_REF_LEN
            or "\x00" in cleaned_ref
            or any(ch.isspace() for ch in cleaned_ref)
        ):
            raise ValueError("harbor_context.base_image_ref must be a valid image reference without whitespace")
        out["base_image_ref"] = cleaned_ref

    if "base_image_layout" in raw:
        out["base_image_layout"] = _validate_rel_path(
            raw["base_image_layout"], field_name="harbor_context.base_image_layout", allow_dot=False
        )

    if "suite_path" in raw:
        out["suite_path"] = _validate_rel_path(
            raw["suite_path"], field_name="harbor_context.suite_path", allow_dot=False
        )

    return out
