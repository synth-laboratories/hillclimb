"""Resolve and persist TUI source profiles."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import tomllib

from .client import HillclimbError
from .tui_model import (
    SourceCapabilities,
    SourceKind,
    SourceProfile,
    parse_source_kind,
)

__all__ = [
    "default_source_profiles",
    "default_sources_config_path",
    "load_source_profiles",
    "merge_source_profiles",
    "resolve_profile_auth_token",
]


_FORBIDDEN_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "auth_token",
        "api_key",
        "token",
        "secret",
        "password",
        "bearer_token",
        "access_token",
    }
)


def _is_loopback_endpoint(url: Optional[str]) -> bool:
    if not url:
        return True
    host = (urlparse(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def default_sources_config_path() -> Path:
    """Return the default path to `sources.toml` under `HILLCLIMB_HOME` (or `~/.hillclimb`)."""
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
    return home / "sources.toml"


def default_source_profiles(
    *,
    local_endpoint: Optional[str] = None,
    cloud_endpoint: Optional[str] = None,
    cloud_auth_token_env: str = "SYNTH_API_KEY",
    include_cloud: bool = False,
) -> tuple[SourceProfile, ...]:
    """Build built-in default local (and optional cloud) `SourceProfile` entries."""
    profiles: list[SourceProfile] = [
        SourceProfile(
            name="local",
            kind=SourceKind.LOCAL,
            endpoint=local_endpoint,
            capabilities=SourceCapabilities(
                streaming=True, artifacts=True, controls=True
            ),
        )
    ]
    if include_cloud or cloud_endpoint is not None:
        profiles.append(
            SourceProfile(
                name="cloud",
                kind=SourceKind.CLOUD,
                endpoint=cloud_endpoint or "https://api.usesynth.ai",
                auth_token_env=cloud_auth_token_env,
                capabilities=SourceCapabilities(
                    streaming=True, artifacts=True, controls=True
                ),
            )
        )
    return tuple(profiles)


def _parse_capabilities_table(raw: object, *, profile_name: str) -> SourceCapabilities:
    if raw is None:
        return SourceCapabilities()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Source profile {profile_name!r} capabilities must be a table, got {type(raw).__name__}"
        )
    unknown = set(raw.keys()) - {"streaming", "artifacts", "controls"}
    if unknown:
        raise ValueError(
            f"Source profile {profile_name!r} has unknown capabilities keys: {sorted(unknown)}"
        )
    return SourceCapabilities(
        streaming=raw.get("streaming", True),
        artifacts=raw.get("artifacts", True),
        controls=raw.get("controls", True),
    )


def load_source_profiles(
    path: Optional[Path] = None,
    *,
    required: bool = False,
) -> tuple[SourceProfile, ...]:
    """Load named `SourceProfile` definitions from `sources.toml` without ever accepting raw secrets."""
    target = path if path is not None else default_sources_config_path()
    if not target.is_file():
        if required:
            raise FileNotFoundError(f"Missing sources config: {target}")
        return ()
    doc = tomllib.loads(target.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"Invalid sources config in {target}: expected TOML table")
    raw_sources = doc.get("sources")
    if raw_sources is None:
        raw_sources = doc.get("profiles")
    if raw_sources is None:
        return ()
    if not isinstance(raw_sources, Mapping):
        raise ValueError(
            f"Invalid [sources] section in {target}: expected table of named profiles"
        )

    loaded: list[SourceProfile] = []
    for name, entry in raw_sources.items():
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"Source profile {name!r} in {target} must be a table, got {type(entry).__name__}"
            )
        forbidden = _FORBIDDEN_SECRET_KEYS.intersection(entry.keys())
        if forbidden:
            raise ValueError(
                f"Source profile {name!r} in {target} contains raw secret key(s) "
                f"{sorted(forbidden)}; use auth_token_env instead"
            )
        kind = parse_source_kind(entry.get("kind"))
        endpoint_raw = entry.get("endpoint")
        if endpoint_raw is not None and not isinstance(endpoint_raw, str):
            raise ValueError(f"Source profile {name!r} endpoint must be a string")
        auth_env_raw = entry.get("auth_token_env")
        if auth_env_raw is not None and not isinstance(auth_env_raw, str):
            raise ValueError(f"Source profile {name!r} auth_token_env must be a string")
        account_raw = entry.get("account_scope")
        if account_raw is not None and not isinstance(account_raw, str):
            raise ValueError(f"Source profile {name!r} account_scope must be a string")
        caps = _parse_capabilities_table(
            entry.get("capabilities"), profile_name=str(name)
        )
        loaded.append(
            SourceProfile(
                name=str(name),
                kind=kind,
                endpoint=endpoint_raw,
                auth_token_env=auth_env_raw,
                capabilities=caps,
                account_scope=account_raw,
                timeout_seconds=entry.get("timeout_seconds", 5.0),
                enabled=entry.get("enabled", True),
            )
        )
    return tuple(loaded)


def merge_source_profiles(
    *groups: Iterable[SourceProfile],
) -> tuple[SourceProfile, ...]:
    """Merge profile groups in precedence order; later profiles override earlier ones by name."""
    merged: dict[str, SourceProfile] = {}
    for group in groups:
        for profile in group:
            if not isinstance(profile, SourceProfile):
                raise ValueError(
                    f"Expected SourceProfile, got {type(profile).__name__}"
                )
            merged[profile.name] = profile
    return tuple(merged.values())


def resolve_profile_auth_token(
    profile: SourceProfile,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[str]:
    """Resolve bearer token for `profile` on demand; never stores or prints raw secrets."""
    env = environ if environ is not None else os.environ
    env_name = profile.auth_token_env
    if env_name is None and profile.kind is SourceKind.CLOUD:
        env_name = "SYNTH_API_KEY"

    if env_name is not None:
        raw_val = env.get(env_name, "")
        if isinstance(raw_val, str) and raw_val.strip():
            return raw_val.strip()
        if environ is None and env_name in {"SYNTH_API_KEY", "SHOAL_API_KEY"}:
            try:
                from . import provider_auth

                cred = provider_auth.resolve_key(env_name)
                if cred is not None and cred.key:
                    return cred.key
            except ValueError:
                pass

    if profile.kind in {
        SourceKind.CLOUD,
        SourceKind.SELF_HOSTED,
    } and not _is_loopback_endpoint(profile.endpoint):
        hint = env_name or "auth_token_env"
        raise HillclimbError(
            f"Missing credential for source profile {profile.name!r} "
            f"({profile.kind.value}); set {hint}"
        )
    return None
