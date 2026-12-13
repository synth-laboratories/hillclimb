"""Validate and read the shared run observer socket."""

from __future__ import annotations

import os
import re
import stat
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx

from ..client import HillclimbError
from ..tui_synth_v1 import SynthV1RunSource

__all__ = [
    "event_reader_options",
    "read_shared_output",
    "read_shared_snapshot",
    "validate_observer_socket",
]


_OUTPUT_PATH = re.compile(r"/outputs/(out_[A-Za-z0-9_-]{22})")


def validate_observer_socket(path: Path) -> Path:
    path = path.absolute()
    parent = path.parent.lstat()
    socket = path.lstat()
    if (
        not stat.S_ISDIR(parent.st_mode)
        or not stat.S_ISSOCK(socket.st_mode)
        or parent.st_uid != os.getuid()
        or socket.st_uid != os.getuid()
        or parent.st_mode & 0o077
        or socket.st_mode & 0o077
    ):
        raise ValueError(
            "Shared observation requires a private, user-owned Unix socket"
        )
    return path


def _endpoint_id(url: str) -> str:
    return sha256(url.rstrip("/").encode()).hexdigest()


def read_shared_snapshot(
    path: Path, *, timeout: float, reference: str, endpoint: str, force: bool = False
) -> dict[str, Any]:
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path)),
            base_url="http://localhost",
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = client.get("/snapshot?force=1" if force else "/snapshot")
            response.raise_for_status()
            if response.headers.get(
                "X-Hillclimb-Run"
            ) != reference or response.headers.get(
                "X-Hillclimb-Endpoint"
            ) != _endpoint_id(endpoint):
                raise HillclimbError(
                    "Shared observer does not belong to the selected source and run"
                )
            bundle = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HillclimbError(f"Shared run observation unavailable: {exc}") from exc
    if not isinstance(bundle, dict) or not isinstance(bundle.get("run"), dict):
        raise HillclimbError("Shared observer returned an invalid run snapshot")
    return bundle


def read_shared_output(
    path: Path,
    output_id: str,
    *,
    timeout: float,
    reference: str,
    endpoint: str,
    max_bytes: int,
) -> str:
    route = f"/outputs/{output_id}"
    if _OUTPUT_PATH.fullmatch(route) is None:
        raise HillclimbError("Invalid shared output ID")
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path)),
            base_url="http://localhost",
            timeout=timeout,
            trust_env=False,
        ) as client:
            response = client.get(route)
            response.raise_for_status()
            if response.headers.get(
                "X-Hillclimb-Run"
            ) != reference or response.headers.get(
                "X-Hillclimb-Endpoint"
            ) != _endpoint_id(endpoint):
                raise HillclimbError(
                    "Shared observer does not belong to the selected source and run"
                )
            return response.content[:max_bytes].decode("utf-8", errors="replace")
    except httpx.HTTPError as exc:
        raise HillclimbError(f"Shared run output unavailable: {exc}") from exc


def event_reader_options(source: SynthV1RunSource) -> tuple[dict[str, Any], str]:
    socket = getattr(source, "observer_socket", None)
    if socket is not None:
        return {
            "base_url": "http://localhost",
            "transport": httpx.AsyncHTTPTransport(uds=str(socket)),
            "trust_env": False,
        }, "/events"
    return {
        "base_url": source.endpoint.url.rstrip("/"),
        "headers": source.endpoint.headers(),
    }, f"/v1/runs/{source.run_id}/events"
