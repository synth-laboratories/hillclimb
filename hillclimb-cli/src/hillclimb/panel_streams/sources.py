"""Declarative gateway sources owned by the headless panel-stream service."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import signal
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import tomllib

from ..tui_model import (
    SourceCapabilities,
    SourceKind,
    SourceProfile,
    validate_source_name,
)
from ..tui_synth_v1 import SynthV1Endpoint, SynthV1RunSource
from .configuration import StreamConnection
from .contracts import validate_stream_id
from .run_watch import MAX_RUN_WATCHES, RunWatchers

if TYPE_CHECKING:
    from .service import _StreamServer

__all__ = ["ConfiguredRun", "load_sources", "serve_with_sources"]

_MAX_SOURCE_FILE_BYTES = 64 * 1024
_RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_ENVIRONMENT = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_DNS_NAME = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?")


@dataclass(frozen=True, slots=True)
class ConfiguredRun:
    profile: SourceProfile
    run_id: str
    stream_id: str
    include_artifact_content: bool
    token: str | None = field(repr=False)

    def binding(self) -> dict[str, str | None]:
        endpoint = self.profile.endpoint
        assert endpoint is not None
        return {
            "source": self.profile.name,
            "kind": self.profile.kind.value,
            "run_id": self.run_id,
            "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest(),
            "token_env": self.profile.auth_token_env,
        }

    def open_source(self) -> SynthV1RunSource:
        endpoint = self.profile.endpoint
        assert endpoint is not None
        source = SynthV1RunSource(
            SynthV1Endpoint(endpoint, self.profile.default_origin, self.token),
            self.run_id,
        )
        source.source_profile = self.profile
        return source


def _fields(
    value: object,
    required: set[str],
    optional: set[str],
    location: str,
) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or required - value.keys()
        or value.keys() - required - optional
    ):
        fields = ", ".join(sorted(required | optional))
        raise ValueError(f"{location} must be a table with fields from {fields}.")
    return value


def _endpoint(raw: object, kind: SourceKind) -> tuple[str, bool]:
    if (
        not isinstance(raw, str)
        or not raw.isascii()
        or any(character.isspace() or ord(character) < 32 for character in raw)
        or any(character in raw for character in "%?#\\")
    ):
        raise ValueError("Gateway URL must be a clean HTTP(S) origin.")
    try:
        url = urlsplit(raw)
        host, port = url.hostname, url.port
    except ValueError as exc:
        raise ValueError("Gateway URL has an invalid host or port.") from exc
    if (
        url.scheme not in {"http", "https"}
        or host is None
        or url.username is not None
        or url.password is not None
        or url.path not in {"", "/"}
        or (port is not None and not 1 <= port <= 65_535)
    ):
        raise ValueError("Gateway URL must be a clean HTTP(S) origin.")
    if host == "localhost":
        loopback = True
    else:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if not _DNS_NAME.fullmatch(host):
                raise ValueError("Gateway URL has an invalid hostname.") from None
            loopback = False
        else:
            host, loopback = str(ip), ip.is_loopback
    if kind is SourceKind.LOCAL and not loopback:
        raise ValueError("Local gateway URLs must use a loopback host.")
    if not loopback and url.scheme != "https":
        raise ValueError("Remote gateway URLs require HTTPS.")
    authority = f"[{host}]" if ":" in host else host
    default_port = 443 if url.scheme == "https" else 80
    if port is not None and port != default_port:
        authority = f"{authority}:{port}"
    return urlunsplit((url.scheme, authority, "", "", "")), loopback


def _source_token(
    token_env: object, *, loopback: bool, environ: Mapping[str, str]
) -> str | None:
    if token_env is None and loopback:
        return None
    if not isinstance(token_env, str) or not _ENVIRONMENT.fullmatch(token_env):
        raise ValueError(
            "Configure a gateway token using the token_env environment variable name."
        )
    token = environ.get(token_env)
    if (
        not token
        or len(token) > 4096
        or not token.isascii()
        or any(not 33 <= ord(character) <= 126 for character in token)
    ):
        raise ValueError(f"Set {token_env} to a valid gateway access token.")
    return token


def _parse_run(raw: object, profile: SourceProfile, token: str | None) -> ConfiguredRun:
    value = _fields(
        raw, {"id"}, {"alias", "include_artifact_content"}, f"Run from {profile.name}"
    )
    run_id = value["id"]
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError(f"Run from {profile.name} must name a pinned gateway run ID.")
    alias = value.get("alias", run_id)
    if not isinstance(alias, str) or not _RUN_ID.fullmatch(alias):
        raise ValueError(
            f"Run alias from {profile.name} must be a single qualified-name component."
        )
    include_artifacts = value.get("include_artifact_content", False)
    if type(include_artifacts) is not bool:
        raise ValueError("include_artifact_content must be a boolean.")
    stream_id = validate_stream_id(f"{profile.name}:{alias}")
    return ConfiguredRun(profile, run_id, stream_id, include_artifacts, token)


def load_sources(
    path: Path, *, environ: Mapping[str, str] | None = None
) -> tuple[ConfiguredRun, ...]:
    """Load and validate all source identities and token references before startup."""
    if not path.is_file():
        raise ValueError("Source configuration must be a regular TOML file.")
    with path.open("rb") as file:
        raw = file.read(_MAX_SOURCE_FILE_BYTES + 1)
    if len(raw) > _MAX_SOURCE_FILE_BYTES:
        raise ValueError("Source configuration exceeds 64 KiB.")
    try:
        document = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Source configuration must be valid UTF-8 TOML.") from exc
    value = _fields(document, {"version", "sources"}, set(), "Source configuration")
    if (
        type(value["version"]) is not int
        or value["version"] != 1
        or not isinstance(value["sources"], list)
    ):
        raise ValueError("Source configuration requires version 1 and a sources array.")

    env = os.environ if environ is None else environ
    configured: list[ConfiguredRun] = []
    names: set[str] = set()
    stream_ids: set[str] = set()
    upstreams: set[tuple[str, str, str | None]] = set()
    for raw_source in value["sources"]:
        item = _fields(
            raw_source, {"name", "kind", "url", "runs"}, {"token_env"}, "Gateway source"
        )
        name = validate_source_name(item["name"])
        if name in names:
            raise ValueError(f"Source name {name!r} is repeated.")
        names.add(name)
        try:
            kind = SourceKind(item["kind"])
        except ValueError as exc:
            raise ValueError(
                f"Source {name!r} kind must be local, self_hosted, or cloud."
            ) from exc
        endpoint, loopback = _endpoint(item["url"], kind)
        token_env = item.get("token_env")
        token = _source_token(token_env, loopback=loopback, environ=env)
        profile = SourceProfile(
            name,
            kind,
            endpoint=endpoint,
            auth_token_env=token_env,
            capabilities=SourceCapabilities(artifacts=True, controls=False),
        )
        if not isinstance(item["runs"], list) or not item["runs"]:
            raise ValueError(f"Source {name!r} must pin at least one run.")
        for raw_run in item["runs"]:
            run = _parse_run(raw_run, profile, token)
            upstream = (endpoint, run.run_id, token)
            if run.stream_id in stream_ids or upstream in upstreams:
                raise ValueError(
                    f"Run {run.stream_id!r} duplicates a stream or upstream binding."
                )
            if len(configured) >= MAX_RUN_WATCHES:
                raise ValueError(f"At most {MAX_RUN_WATCHES} runs can be configured.")
            configured.append(run)
            stream_ids.add(run.stream_id)
            upstreams.add(upstream)
    return tuple(configured)


def serve_with_sources(
    server: _StreamServer,
    runs: tuple[ConfiguredRun, ...],
    token_environment: str,
    *,
    ready: Callable[[dict[str, Any]], None],
) -> None:
    """Run the HTTP listener and source publishers for the same service lifetime."""
    host, port = server.server_address[:2]
    authority = f"[{host}]" if ":" in host else host
    connection = StreamConnection(f"http://{authority}:{port}", token_environment)
    watchers = RunWatchers(connection, log_failures=True)

    def serve_http() -> None:
        try:
            server.serve_forever()
        finally:
            server.stopping.set()

    def terminate(_signum: int, _frame: Any) -> None:
        server.stopping.set()

    previous = signal.signal(signal.SIGTERM, terminate)
    http_server = Thread(name="hillclimb-stream-http", target=serve_http)
    try:
        http_server.start()
        for run in runs:
            if server.stopping.is_set():
                return
            watchers.watch(
                run.stream_id,
                run.open_source,
                include_artifact_content=run.include_artifact_content,
                source_binding=run.binding(),
            )
        if not server.stopping.is_set():
            ready(
                {"host": host, "port": port, "streams": [run.stream_id for run in runs]}
            )
            server.stopping.wait()
    finally:
        try:
            watchers.close()
        finally:
            if http_server.is_alive():
                server.shutdown()
                http_server.join()
            signal.signal(signal.SIGTERM, previous)
