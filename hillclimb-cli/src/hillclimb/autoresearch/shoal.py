"""Shoal v2 (`inkling-2-mini` / `inkling-2-mini-dedicated`) routing & Codex config helpers.

Centralizes model detection, base URL and API key resolution, sticky session & run identity
propagation (`X-Session-Id` / `X-Shoal-Session-Id` / `X-Shoal-Run-Id`), and Codex CLI
`config.toml` + `model_catalog_json` generation for Shoal v2 `/v1/responses` endpoints.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tomllib
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import urlparse

from ..model_context import SHOAL_MODEL_CONTEXT_WINDOW

__all__ = [
    "SHOAL_API_KEY_ENV",
    "SHOAL_API_KEY_FALLBACK_ENV",
    "SHOAL_BASE_URL",
    "SHOAL_BASE_URL_ENV",
    "SHOAL_BASE_URL_FALLBACK_ENV",
    "SHOAL_MODELS",
    "SHOAL_MODEL_AUTO_COMPACT_TOKEN_LIMIT",
    "SHOAL_MODEL_CONTEXT_WINDOW",
    "SHOAL_PROD_BASE_URL",
    "SHOAL_RUN_ID_ENV",
    "SHOAL_SESSION_ID_ENV",
    "apply_shoal_dispatch_env",
    "build_shoal_model_catalog",
    "build_shoal_model_catalog_json",
    "inject_shoal_codex_config",
    "is_shoal_model",
    "normalize_shoal_model",
    "resolve_shoal_api_key",
    "resolve_shoal_base_url",
    "resolve_shoal_run_id",
    "resolve_shoal_session_id",
    "shoal_allowed_host",
    "strip_shoal_provider",
]

SHOAL_PROD_BASE_URL = "https://shoal.usesynth.ai/v1"
SHOAL_STAGING_BASE_URL = "https://shoal-v2-staging-staging.up.railway.app/v1"
SHOAL_BASE_URL = SHOAL_PROD_BASE_URL
SHOAL_MODELS: tuple[str, ...] = (
    "synth/inkling-2-mini",
    "synth/inkling-2-mini-dedicated",
    "shoal/inkling-2-mini",
    "shoal/inkling-2-mini-dedicated",
)
SHOAL_MODEL_AUTO_COMPACT_TOKEN_LIMIT = 196_608  # 75% of 262,144 ctx, preserving 32K output headroom
SHOAL_API_KEY_ENV = "SHOAL_API_KEY"
SHOAL_API_KEY_FALLBACK_ENV = "SYNTH_API_KEY"
SHOAL_BASE_URL_ENV = "SHOAL_BASE_URL"
SHOAL_BASE_URL_FALLBACK_ENV = "SYNTH_SHOAL_URL"
SHOAL_SESSION_ID_ENV = "SHOAL_SESSION_ID"
SHOAL_RUN_ID_ENV = "SHOAL_RUN_ID"

_TOP_LEVEL_OVERRIDDEN_KEYS = frozenset(
    {
        "model_provider",
        "model",
        "model_context_window",
        "model_auto_compact_token_limit",
        "model_catalog_json",
    }
)


def is_shoal_model(model: str) -> bool:
    """Return True when `model` routes through Synth/Shoal v2 (`synth/inkling-*`, `shoal/*`, or `inkling-*`)."""
    low = (model or "").strip().lower()
    return low.startswith(("shoal/", "synth/inkling-", "inkling-"))


def strip_shoal_provider(model: str) -> str:
    """Strip any leading `synth/` or `shoal/` provider prefix for Synth/Shoal v2 HTTP requests."""
    text = (model or "").strip()
    low = text.lower()
    if low.startswith("shoal/"):
        return text[6:]
    if low.startswith("synth/"):
        return text[6:]
    return text


def normalize_shoal_model(model: str) -> str:
    """Ensure bare Inkling models carry an explicit provider prefix (preserving `synth/` or `shoal/`)."""
    text = (model or "").strip()
    low = text.lower()
    if is_shoal_model(text) and not low.startswith(("shoal/", "synth/")):
        return f"shoal/{text}"
    return text


def resolve_shoal_base_url(
    base_url: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Resolve the Shoal v2 `/v1` base URL from explicit arg, `SHOAL_BASE_URL`, `SYNTH_SHOAL_URL`, or default.

    Bare origin URLs (e.g. `https://shoal-v2-prod-production.up.railway.app`) are normalized to
    include the `/v1` API prefix required by Shoal v2 `/v1/responses` and `/v1/models`.
    """
    source = os.environ if env is None else env
    raw = (
        (base_url or "").strip()
        or source.get(SHOAL_BASE_URL_ENV, "").strip()
        or source.get(SHOAL_BASE_URL_FALLBACK_ENV, "").strip()
        or SHOAL_BASE_URL
    )
    cleaned = raw.rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme and parsed.netloc and parsed.path in ("", "/"):
        return f"{cleaned}/v1"
    return cleaned


def shoal_allowed_host(
    base_url: Optional[str] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Return the hostname component of the configured Shoal v2 endpoint."""
    resolved = resolve_shoal_base_url(base_url, env=env)
    host = urlparse(resolved).hostname
    if host:
        return host
    return urlparse(SHOAL_BASE_URL).hostname or "shoal.usesynth.ai"


def _read_dotenv_key(path: Path, keys: tuple[str, ...]) -> Optional[str]:
    if not path.is_file():
        return None
    found: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k_clean = k.strip()
            if k_clean in keys:
                val = v.strip().strip("'\"")
                if val:
                    found[k_clean] = val
    except OSError:
        return None
    for key in keys:
        if key in found:
            return found[key]
    return None


def resolve_shoal_api_key(
    env: Optional[Mapping[str, str]] = None,
    *,
    search_dotenv: bool = True,
) -> Optional[str]:
    """Resolve Synth/Shoal API key (`SYNTH_API_KEY` / `SHOAL_API_KEY`) from env, dotenv, or `~/.config/synth/`."""
    source = os.environ if env is None else env
    keys = (SHOAL_API_KEY_ENV, SHOAL_API_KEY_FALLBACK_ENV)
    for key in keys:
        direct = source.get(key, "").strip()
        if direct:
            return direct
    if not search_dotenv:
        return None
    candidates: list[Path] = []
    repo_root = Path(__file__).resolve().parents[4]
    for root in (Path.cwd(), repo_root):
        for name in (".env.hillclimb", ".env"):
            path = root / name
            if path not in candidates:
                candidates.append(path)
    for path in candidates:
        val = _read_dotenv_key(path, keys)
        if val:
            return val
    # Fall back to user-level Synth CLI credentials (`~/.config/synth/api_key` or `credentials.json`).
    if env is None or env is os.environ:
        try:
            from .. import provider_auth

            cred = provider_auth.resolve_inference_key("SYNTH_API_KEY")
            if cred is not None and cred.key:
                return cred.key
        except ValueError:
            return None
    return None


def resolve_shoal_session_id(
    session_id: Optional[str] = None,
    *,
    fallback: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve sticky session identity for Shoal v2 routing (`X-Session-Id`)."""
    source = os.environ if env is None else env
    for candidate in (session_id, source.get(SHOAL_SESSION_ID_ENV), fallback):
        clean = (candidate or "").strip()
        if clean:
            return clean
    return None


def resolve_shoal_run_id(
    run_id: Optional[str] = None,
    *,
    fallback: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve run identity for Shoal v2 request attribution (`X-Shoal-Run-Id`)."""
    source = os.environ if env is None else env
    for candidate in (run_id, source.get(SHOAL_RUN_ID_ENV), fallback):
        clean = (candidate or "").strip()
        if clean:
            return clean
    return None


def apply_shoal_dispatch_env(
    env: dict[str, str],
    *,
    session_id: Optional[str] = None,
    fallback_session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    search_dotenv: bool = True,
) -> dict[str, str]:
    """Configure a Harbor/sandbox dispatch env dict for Shoal v2 authentication and stickiness."""
    env.pop("CODEX_FORCE_AUTH_JSON", None)
    env.pop("CODEX_AUTH_JSON_PATH", None)
    shoal_key = resolve_shoal_api_key(env, search_dotenv=search_dotenv)
    if not shoal_key:
        raise RuntimeError(
            "SHOAL_API_KEY (or SYNTH_API_KEY) not found in environment or .env.hillclimb"
        )
    env[SHOAL_API_KEY_ENV] = shoal_key
    env[SHOAL_BASE_URL_ENV] = resolve_shoal_base_url(env=env)
    resolved_session = resolve_shoal_session_id(session_id, fallback=fallback_session_id, env=env)
    if resolved_session:
        env[SHOAL_SESSION_ID_ENV] = resolved_session
    resolved_run = resolve_shoal_run_id(run_id, env=env)
    if resolved_run:
        env[SHOAL_RUN_ID_ENV] = resolved_run
    return env


def _shoal_catalog_entry(slug: str, display_name: str, description: str, priority: int) -> dict[str, Any]:
    return {
        "slug": slug,
        "display_name": display_name,
        "description": description,
        "default_reasoning_level": "xhigh",
        "supported_reasoning_levels": [
            {"effort": "low", "description": "Fast responses with lighter reasoning"},
            {"effort": "medium", "description": "Balanced reasoning depth for coding tasks"},
            {"effort": "high", "description": "Greater reasoning depth for complex problems"},
            {"effort": "xhigh", "description": "Maximum reasoning depth for coding and optimization"},
        ],
        "shell_type": "shell_command",
        "visibility": "list",
        "supported_in_api": True,
        "priority": priority,
        "base_instructions": "You are a careful coding agent.",
        "support_verbosity": False,
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "context_window": SHOAL_MODEL_CONTEXT_WINDOW,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": ["text"],
        "supports_reasoning_summaries": False,
        "supports_parallel_tool_calls": True,
    }


def build_shoal_model_catalog(extra_models: Iterable[str] = ()) -> dict[str, Any]:
    """Return a Codex `model_catalog_json` dict defining Shoal v2 Inkling models."""
    models: list[dict[str, Any]] = [
        _shoal_catalog_entry(
            "inkling-2-mini",
            "Inkling 2 Mini",
            "Shoal v2 Inkling 2 Mini model routed over /v1/responses.",
            priority=1,
        ),
        _shoal_catalog_entry(
            "inkling-2-mini-dedicated",
            "Inkling 2 Mini (Dedicated)",
            "Shoal v2 Inkling 2 Mini dedicated model routed over /v1/responses.",
            priority=2,
        ),
    ]
    seen = {entry["slug"] for entry in models}
    for raw in extra_models:
        slug = strip_shoal_provider(raw)
        if slug and slug not in seen:
            models.append(
                _shoal_catalog_entry(
                    slug,
                    slug,
                    f"Shoal v2 model {slug} routed over /v1/responses.",
                    priority=len(models) + 1,
                )
            )
            seen.add(slug)
    return {"models": models}


def build_shoal_model_catalog_json(extra_models: Iterable[str] = ()) -> str:
    """Serialize the Codex `model_catalog_json` payload for Shoal v2 models."""
    return json.dumps(build_shoal_model_catalog(extra_models), indent=2) + "\n"


def _strip_conflicting_top_level_keys(codex_toml_text: str) -> str:
    kept: list[str] = []
    in_section = False
    for line in codex_toml_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_section = True
        if not in_section and "=" in stripped and not stripped.startswith("#"):
            key = stripped.split("=", 1)[0].strip()
            if key in _TOP_LEVEL_OVERRIDDEN_KEYS:
                continue
        kept.append(line)
    return "\n".join(kept).strip()


def inject_shoal_codex_config(
    codex_toml_text: str,
    *,
    model: str,
    base_url: Optional[str] = None,
    session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    model_catalog_path: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Inject Shoal v2 provider, model metadata, and sticky session/run headers into `codex.toml`.

    Idempotent when `[model_providers.shoal]` is already defined. Validates the resulting
    TOML with `tomllib.loads` before returning.
    """
    if "[model_providers.shoal]" in codex_toml_text:
        return codex_toml_text

    model_slug = strip_shoal_provider(model)
    resolved_base = resolve_shoal_base_url(base_url, env=env)
    resolved_session = resolve_shoal_session_id(session_id, env=env)
    resolved_run = resolve_shoal_run_id(run_id, env=env)
    remainder = _strip_conflicting_top_level_keys(codex_toml_text)

    header_lines = [
        'model_provider = "shoal"',
        f"model = {json.dumps(model_slug)}",
        f"model_context_window = {SHOAL_MODEL_CONTEXT_WINDOW}",
        f"model_auto_compact_token_limit = {SHOAL_MODEL_AUTO_COMPACT_TOKEN_LIMIT}",
    ]
    if model_catalog_path:
        header_lines.append(f"model_catalog_json = {json.dumps(str(model_catalog_path))}")

    provider_lines = [
        "[model_providers.shoal]",
        'name = "Shoal v2"',
        f"base_url = {json.dumps(resolved_base)}",
        f"env_key = {json.dumps(SHOAL_API_KEY_ENV)}",
        'wire_api = "responses"',
    ]
    http_headers: list[str] = []
    env_http_headers: list[str] = []
    if resolved_session:
        http_headers.append(f"X-Session-Id = {json.dumps(resolved_session)}")
        http_headers.append(f"X-Shoal-Session-Id = {json.dumps(resolved_session)}")
    else:
        env_http_headers.append(f"X-Session-Id = {json.dumps(SHOAL_SESSION_ID_ENV)}")
        env_http_headers.append(f"X-Shoal-Session-Id = {json.dumps(SHOAL_SESSION_ID_ENV)}")
    if resolved_run:
        http_headers.append(f"X-Shoal-Run-Id = {json.dumps(resolved_run)}")

    if http_headers:
        provider_lines.extend(["", "[model_providers.shoal.http_headers]", *http_headers])
    if env_http_headers:
        provider_lines.extend(["", "[model_providers.shoal.env_http_headers]", *env_http_headers])

    blocks = ["\n".join(header_lines)]
    if remainder:
        blocks.append(remainder)
    blocks.append("\n".join(provider_lines))
    rendered = "\n\n".join(blocks) + "\n"
    tomllib.loads(rendered)
    return rendered
