"""Thread-safe per-endpoint capability and `Synth-Server-Version` cache helpers for synth-v1."""

from __future__ import annotations

from typing import Any, Optional

from .gateway_observation import (
    _CLIENT_ROUTES_LOCK,
    clear_endpoint_unsupported_routes,
    normalize_endpoint_key,
)

__all__ = [
    "_ENDPOINT_LOG_API_SUPPORT",
    "_ENDPOINT_SERVER_VERSIONS",
    "clear_endpoint_capability_caches",
    "extract_server_version",
    "get_log_api_supported",
    "record_endpoint_server_version",
    "set_log_api_supported",
]

_ENDPOINT_LOG_API_SUPPORT: dict[tuple[str, Optional[str]], bool] = {}
_ENDPOINT_SERVER_VERSIONS: dict[str, Optional[str]] = {}


def extract_server_version(response: Any) -> Optional[str]:
    """Return stripped `Synth-Server-Version` header value from an HTTP response if present."""
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("Synth-Server-Version")
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    return None


def record_endpoint_server_version(
    endpoint_url: str,
    response_or_version: Any,
    *,
    server_versions: dict[str, Optional[str]],
    log_api_support_cache: dict[tuple[str, Optional[str]], bool],
    unsupported_routes_cache: dict[str, set[str]],
) -> bool:
    """Update cached `Synth-Server-Version` for `endpoint_url` and invalidate `"logs"` on version change."""
    version = (
        response_or_version.strip() or None
        if isinstance(response_or_version, str)
        else extract_server_version(response_or_version)
    )
    if version is None:
        return False
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return False
    with _CLIENT_ROUTES_LOCK:
        had_prev = key in server_versions
        prev_version = server_versions.get(key)
        had_unversioned = (key, None) in log_api_support_cache
        routes = unsupported_routes_cache.get(key)
        had_unsupported_logs = routes is not None and "logs" in routes
        changed = (
            (had_prev and prev_version != version)
            or (not had_prev and (had_unversioned or had_unsupported_logs))
        )
        server_versions[key] = version
        if changed and routes is not None:
            routes.discard("logs")
        return changed


def get_log_api_supported(
    endpoint_url: str,
    *,
    server_versions: dict[str, Optional[str]],
    log_api_support_cache: dict[tuple[str, Optional[str]], bool],
    unsupported_routes_cache: dict[str, set[str]],
) -> Optional[bool]:
    """Return cached run-log capability for `(endpoint_url, server_version)`, or `None` to probe."""
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return None
    with _CLIENT_ROUTES_LOCK:
        version = server_versions.get(key)
        routes = unsupported_routes_cache.get(key)
        cached = log_api_support_cache.get((key, version))
        if cached is True:
            return True
        if cached is False:
            # Respect explicit clear_endpoint_unsupported_routes(url) if called directly.
            if routes is not None and "logs" in routes:
                return False
            log_api_support_cache.pop((key, version), None)
            return None
        if routes is not None and "logs" in routes:
            return False
        return None


def set_log_api_supported(
    endpoint_url: str,
    supported: bool,
    *,
    server_versions: dict[str, Optional[str]],
    log_api_support_cache: dict[tuple[str, Optional[str]], bool],
    unsupported_routes_cache: dict[str, set[str]],
) -> None:
    """Record run-log capability for `(endpoint_url, current_server_version)` and mirror `"logs"`."""
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return
    with _CLIENT_ROUTES_LOCK:
        version = server_versions.get(key)
        log_api_support_cache[(key, version)] = supported
        routes = unsupported_routes_cache.get(key)
        if supported:
            if routes is not None:
                routes.discard("logs")
        else:
            if routes is None:
                routes = set()
                unsupported_routes_cache[key] = routes
            routes.add("logs")


def clear_endpoint_capability_caches(
    endpoint_url: str,
    *,
    snapshot_support_cache: dict[str, bool],
    log_api_support_cache: dict[tuple[str, Optional[str]], bool],
    server_versions: dict[str, Optional[str]],
    unsupported_routes_cache: dict[str, set[str]],
    rate_limit_backoff_cache: dict[str, Any],
) -> None:
    """Clear all endpoint capability, server-version, route, and backoff caches for `endpoint_url`."""
    key = normalize_endpoint_key(endpoint_url)
    if not key:
        return
    snapshot_support_cache.pop(key, None)
    rate_limit_backoff_cache.pop(key, None)
    with _CLIENT_ROUTES_LOCK:
        server_versions.pop(key, None)
        for cache_key in [item for item in log_api_support_cache if item[0] == key]:
            log_api_support_cache.pop(cache_key, None)
    clear_endpoint_unsupported_routes(key, registry=unsupported_routes_cache)
