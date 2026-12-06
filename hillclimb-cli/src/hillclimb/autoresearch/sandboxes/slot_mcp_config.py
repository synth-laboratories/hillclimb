"""Codex & sandbox configuration materializer for inner `--agent-slot` MCP servers."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import re
import tomllib
from typing import Optional

__all__ = [
    "ALLOWED_SLOT_ENV_KEYS",
    "MAX_STARTUP_BRIEF_BYTES",
    "SLOT_BRIEF_ENV_VAR",
    "SLOT_BRIEF_FILENAME",
    "SLOT_MCP_ENV_FILENAME",
    "SLOT_MCP_SERVER_NAME",
    "SLOT_TOKEN_ENV_VAR",
    "materialize_slot_bundle_artifacts",
    "read_slot_mcp_env",
    "render_codex_slot_mcp_toml",
]

SLOT_MCP_SERVER_NAME = "hillclimb_slot"
SLOT_MCP_ENV_FILENAME = "slot_mcp_env.json"
SLOT_BRIEF_FILENAME = "SLOT_BRIEF.md"
SLOT_TOKEN_ENV_VAR = "HILLCLIMB_SLOT_TOKEN"
SLOT_BRIEF_ENV_VAR = "HILLCLIMB_SLOT_BRIEF"
ALLOWED_SLOT_ENV_KEYS = frozenset({SLOT_TOKEN_ENV_VAR, SLOT_BRIEF_ENV_VAR})
MAX_STARTUP_BRIEF_BYTES = 1536

_TABLE_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*(?:#.*)?$")
_SLOT_SECTION_RE = re.compile(r"^\s*\[mcp_servers\.hillclimb_slot(?:\.[^\]]+)?\]\s*(?:#.*)?$")


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _strip_existing_slot_section(base_toml: str) -> str:
    """Remove any pre-existing `[mcp_servers.hillclimb_slot]` table to keep merging idempotent."""
    if not base_toml.strip():
        return ""
    kept: list[str] = []
    skipping = False
    for line in base_toml.splitlines():
        if _SLOT_SECTION_RE.match(line):
            skipping = True
            continue
        if skipping and _TABLE_HEADER_RE.match(line):
            skipping = False
        if not skipping:
            kept.append(line)
    return "\n".join(kept).strip()


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "\n...[truncated]"
    budget = max(0, max_bytes - len(suffix.encode("utf-8")))
    return raw[:budget].decode("utf-8", errors="ignore").rstrip() + suffix


def render_codex_slot_mcp_toml(
    *,
    slot_token: str,
    hillclimb_cmd: Sequence[str] = ("hillclimb",),
    base_toml: str = "",
    startup_timeout_sec: int = 15,
    mcp_url: Optional[str] = None,
) -> str:
    """Render a valid Codex `config.toml` injecting `[mcp_servers.hillclimb_slot]`."""
    token = slot_token.strip()
    if not token or "\n" in token or "\r" in token or "\x00" in token:
        raise ValueError("slot_token must be a non-empty single-line capability token")

    cleaned_base = _strip_existing_slot_section(base_toml)
    if mcp_url is not None:
        clean_url = mcp_url.strip()
        if (
            not clean_url
            or "\n" in clean_url
            or "\r" in clean_url
            or "\x00" in clean_url
            or not clean_url.startswith(("http://", "https://"))
        ):
            raise ValueError("mcp_url must be a valid single-line http(s) URL")
        section_lines = [
            f"[mcp_servers.{SLOT_MCP_SERVER_NAME}]",
            f"url = {_toml_str(clean_url)}",
            f"bearer_token_env_var = {_toml_str(SLOT_TOKEN_ENV_VAR)}",
            f"startup_timeout_sec = {max(1, int(startup_timeout_sec))}",
        ]
    else:
        cmd_parts = [str(part) for part in hillclimb_cmd if str(part)]
        if not cmd_parts:
            raise ValueError("hillclimb_cmd must contain at least one executable token")
        command = cmd_parts[0]
        args = [*cmd_parts[1:], "mcp", "--agent-slot", token]
        args_literal = ", ".join(_toml_str(a) for a in args)
        section_lines = [
            f"[mcp_servers.{SLOT_MCP_SERVER_NAME}]",
            f"command = {_toml_str(command)}",
            f"args = [{args_literal}]",
            f"startup_timeout_sec = {max(1, int(startup_timeout_sec))}",
        ]

    rendered = (
        f"{cleaned_base}\n\n" + "\n".join(section_lines) + "\n"
        if cleaned_base
        else "\n".join(section_lines) + "\n"
    )
    # Fail closed if the merged TOML is not syntactically valid.
    tomllib.loads(rendered)
    return rendered


def materialize_slot_bundle_artifacts(
    bundle_dir: Path,
    *,
    slot_token: str,
    startup_brief: str = "",
    hillclimb_cmd: Sequence[str] = ("hillclimb",),
    mcp_url: Optional[str] = None,
) -> dict[str, Path]:
    """Write `config.toml`, `SLOT_BRIEF.md`, and `slot_mcp_env.json` into a worker bundle dir."""
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)

    brief_text = _truncate_utf8(startup_brief or "", MAX_STARTUP_BRIEF_BYTES)
    brief_path = root / SLOT_BRIEF_FILENAME
    brief_path.write_text(brief_text, encoding="utf-8")

    config_path = root / "config.toml"
    existing_toml = (
        config_path.read_text(encoding="utf-8", errors="replace")
        if config_path.is_file() and not config_path.is_symlink()
        else ""
    )
    merged_toml = render_codex_slot_mcp_toml(
        slot_token=slot_token,
        hillclimb_cmd=hillclimb_cmd,
        base_toml=existing_toml,
        mcp_url=mcp_url,
    )
    config_path.write_text(merged_toml, encoding="utf-8")

    env_payload = {
        SLOT_TOKEN_ENV_VAR: slot_token.strip(),
        SLOT_BRIEF_ENV_VAR: brief_text,
    }
    env_path = root / SLOT_MCP_ENV_FILENAME
    env_path.write_text(json.dumps(env_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass

    return {
        "config_toml": config_path,
        "slot_brief": brief_path,
        "slot_env_json": env_path,
    }


def read_slot_mcp_env(bundle_dir: Path, *, single_line_only: bool = False) -> dict[str, str]:
    """Read whitelisted `HILLCLIMB_SLOT_*` env vars from `bundle_dir/slot_mcp_env.json`."""
    env_path = Path(bundle_dir) / SLOT_MCP_ENV_FILENAME
    if not env_path.is_file() or env_path.is_symlink():
        return {}
    try:
        raw = json.loads(env_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}

    out: dict[str, str] = {}
    for key in sorted(ALLOWED_SLOT_ENV_KEYS):
        val = raw.get(key)
        if not isinstance(val, str) or not val or "\x00" in val:
            continue
        if key == SLOT_TOKEN_ENV_VAR and ("\n" in val or "\r" in val):
            continue
        if single_line_only and ("\n" in val or "\r" in val):
            continue
        out[key] = val
    return out
