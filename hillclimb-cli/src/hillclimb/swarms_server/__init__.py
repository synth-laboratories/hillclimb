"""Local multi-run Swarms endpoint-swap gateway (`hillclimb serve`)."""

from __future__ import annotations

from typing import Any

from .executor import default_state_dir
from .manager import RunManager, SwarmsServerConfig
from .store import SwarmsStore
from .wire import (
    API_VERSION,
    SwarmsHttpError,
    decode_wire_id,
    encode_wire_id,
    new_uuid7,
    new_wire_id,
)

__all__ = [
    "API_VERSION",
    "RunManager",
    "SwarmsHttpError",
    "SwarmsServerConfig",
    "SwarmsStore",
    "create_app",
    "create_swarms_app",
    "decode_wire_id",
    "default_state_dir",
    "encode_wire_id",
    "new_uuid7",
    "new_wire_id",
    "serve_uvicorn",
]


def create_app(
    config: SwarmsServerConfig | None = None,
    *,
    daemon_transport: Any | None = None,
) -> Any:
    """Build the FastAPI ASGI app implementing Bucket 1 `synth-v1` routes."""
    from .app import create_app as _create_app

    return _create_app(config, daemon_transport=daemon_transport)


create_swarms_app = create_app


def serve_uvicorn(config: SwarmsServerConfig) -> None:
    """Run the Swarms gateway synchronously under uvicorn."""
    from .app import serve_uvicorn as _serve_uvicorn

    _serve_uvicorn(config)
