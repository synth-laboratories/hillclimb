"""Explicit stream service connection configuration for CLI and TUI clients."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "STREAM_TOKEN_ENV",
    "STREAM_TOKEN_FILE_ENV",
    "STREAM_URL_ENV",
    "StreamConnection",
]

STREAM_URL_ENV = "HILLCLIMB_PANEL_STREAM_URL"
STREAM_TOKEN_ENV = "HILLCLIMB_PANEL_STREAM_TOKEN"
STREAM_TOKEN_FILE_ENV = "HILLCLIMB_PANEL_STREAM_TOKEN_FILE"


@dataclass(frozen=True, slots=True)
class StreamConnection:
    url: str
    token_environment: str = STREAM_TOKEN_ENV
    token_file: Path | None = None

    def token(self) -> str:
        if self.token_file is not None:
            with self.token_file.open(encoding="utf-8") as file:
                if os.fstat(file.fileno()).st_mode & 0o077:
                    raise ValueError(
                        "The stream service token file must be private (mode 0600)."
                    )
                token = file.read(4097).strip()
            if not token or len(token) > 4096:
                raise ValueError("The stream service token file is empty or too large.")
            return token
        token = os.environ.get(self.token_environment)
        if not token:
            raise ValueError(
                f"Set {self.token_environment} to the stream service access token."
            )
        return token

    @classmethod
    def from_environment(cls) -> StreamConnection | None:
        url = os.environ.get(STREAM_URL_ENV)
        token_file = os.environ.get(STREAM_TOKEN_FILE_ENV)
        return (
            cls(
                url,
                token_file=Path(token_file).expanduser().absolute()
                if token_file
                else None,
            )
            if url
            else None
        )
