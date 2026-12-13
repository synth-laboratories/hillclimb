"""Validate and parse typed operator evidence references."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from typing import Any

from ..tui_model import (
    QualifiedRunId,
    validate_source_name,
)

__all__ = ["EvidenceTarget", "parse_evidence_reference"]


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


_TRUE_TOKENS = frozenset({"true", "1", "yes", "on"})


_FALSE_TOKENS = frozenset({"false", "0", "no", "off"})


_KEY_ALIASES: dict[str, str] = {
    "run": "run_id",
    "run_id": "run_id",
    "source": "source_name",
    "source_name": "source_name",
    "worker": "worker_id",
    "worker_id": "worker_id",
    "slot": "worker_id",
    "stream": "stream",
    "cursor": "cursor",
    "seq": "cursor",
    "node": "node_id",
    "node_id": "node_id",
    "artifact": "artifact_name",
    "artifact_name": "artifact_name",
    "output": "artifact_name",
    "follow": "follow",
    "label": "label",
}


def _has_control_or_escape(value: str) -> bool:
    return bool(_CONTROL_CHAR_RE.search(value))


def _validate_identifier(
    value: object, *, field_name: str, allow_slash: bool = True
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    if _has_control_or_escape(cleaned):
        raise ValueError(f"{field_name} must not contain control or escape characters")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} must not contain whitespace: {value!r}")
    if not allow_slash and ("/" in cleaned or "\\" in cleaned):
        raise ValueError(f"{field_name} must not contain path separators: {value!r}")
    return cleaned


def _validate_artifact_name(value: object) -> str:
    cleaned = _validate_identifier(value, field_name="artifact_name", allow_slash=True)
    if cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"artifact_name must be a safe relative name: {value!r}")
    return cleaned


@dataclass(frozen=True, slots=True)
class EvidenceTarget:
    """Validated deep-link coordinates for opening evidence beside chat."""

    run_id: str
    source_name: str | None = None
    worker_id: str | None = None
    stream: str | None = None
    cursor: int | None = None
    node_id: str | None = None
    artifact_name: str | None = None
    follow: bool = False
    label: str | None = None

    def __post_init__(self) -> None:
        raw_run = _validate_identifier(
            self.run_id, field_name="run_id", allow_slash=False
        )
        source_name = self.source_name
        if source_name is not None:
            source_name = validate_source_name(source_name)
            if ":" in raw_run:
                parsed = QualifiedRunId.parse(raw_run)
                if parsed.source_name != source_name:
                    raise ValueError(
                        f"Conflicting source_name {source_name!r} and qualified run_id {raw_run!r}"
                    )
                raw_run = parsed.run_id
        elif ":" in raw_run:
            parsed = QualifiedRunId.parse(raw_run)
            source_name = parsed.source_name
            raw_run = parsed.run_id

        object.__setattr__(self, "run_id", raw_run)
        object.__setattr__(self, "source_name", source_name)

        if self.worker_id is not None:
            object.__setattr__(
                self,
                "worker_id",
                _validate_identifier(
                    self.worker_id, field_name="worker_id", allow_slash=False
                ),
            )
        if self.stream is not None:
            object.__setattr__(
                self,
                "stream",
                _validate_identifier(
                    self.stream, field_name="stream", allow_slash=True
                ),
            )
        if self.cursor is not None:
            if (
                isinstance(self.cursor, bool)
                or not isinstance(self.cursor, int)
                or self.cursor < 0
            ):
                raise ValueError(
                    f"cursor must be a non-negative integer, got {self.cursor!r}"
                )
        if self.node_id is not None:
            object.__setattr__(
                self,
                "node_id",
                _validate_identifier(
                    self.node_id, field_name="node_id", allow_slash=False
                ),
            )
        if self.artifact_name is not None:
            object.__setattr__(
                self, "artifact_name", _validate_artifact_name(self.artifact_name)
            )
        if type(self.follow) is not bool:
            raise ValueError(f"follow must be a bool, got {self.follow!r}")
        if self.label is not None:
            if not isinstance(self.label, str) or not self.label.strip():
                raise ValueError("label must be a non-empty string or None")
            object.__setattr__(self, "label", self.label.strip())

    @property
    def run_reference(self) -> str:
        if self.source_name is not None:
            return f"{self.source_name}:{self.run_id}"
        return self.run_id

    @property
    def has_coordinates(self) -> bool:
        return any(
            (
                self.worker_id is not None,
                self.stream is not None,
                self.cursor is not None,
                self.node_id is not None,
                self.artifact_name is not None,
            )
        )

    @property
    def evidence_key(self) -> str:
        """Deterministic coordinate key for Rex pane reuse."""
        parts: list[str] = []
        if self.worker_id is not None:
            parts.append(f"worker={self.worker_id}")
        if self.stream is not None:
            parts.append(f"stream={self.stream}")
        if self.cursor is not None:
            parts.append(f"cursor={self.cursor}")
        if self.node_id is not None:
            parts.append(f"node={self.node_id}")
        if self.artifact_name is not None:
            parts.append(f"artifact={self.artifact_name}")
        return "|".join(parts) if parts else "overview"

    def cli_args(self) -> list[str]:
        """Serialize evidence target coordinates into CLI flags for standalone viewer launch."""
        args: list[str] = []
        if self.worker_id is not None:
            args.extend(["--evidence-worker", self.worker_id])
        if self.stream is not None:
            args.extend(["--evidence-stream", self.stream])
        if self.cursor is not None:
            args.extend(["--evidence-cursor", str(self.cursor)])
        if self.node_id is not None:
            args.extend(["--evidence-node", self.node_id])
        if self.artifact_name is not None:
            args.extend(["--evidence-artifact", self.artifact_name])
        if self.follow:
            args.append("--follow")
        return args

    def to_tool_args(self) -> dict[str, Any]:
        """Serialize target into `open_evidence` MCP tool arguments."""
        out: dict[str, Any] = {"run_id": self.run_reference}
        if self.worker_id is not None:
            out["worker_id"] = self.worker_id
        if self.stream is not None:
            out["stream"] = self.stream
        if self.cursor is not None:
            out["cursor"] = self.cursor
        if self.node_id is not None:
            out["node_id"] = self.node_id
        if self.artifact_name is not None:
            out["artifact_name"] = self.artifact_name
        if self.follow:
            out["follow"] = True
        if self.label is not None:
            out["label"] = self.label
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_reference": self.run_reference,
            "source_name": self.source_name,
            "worker_id": self.worker_id,
            "stream": self.stream,
            "cursor": self.cursor,
            "node_id": self.node_id,
            "artifact_name": self.artifact_name,
            "follow": self.follow,
            "label": self.label,
        }


def _parse_bool_token(raw: str) -> bool:
    low = raw.strip().lower()
    if low in _TRUE_TOKENS:
        return True
    if low in _FALSE_TOKENS:
        return False
    raise ValueError(
        f"invalid boolean value for follow: {raw!r} (expected true or false)"
    )


def _parse_cursor_token(raw: str) -> int:
    cleaned = raw.strip()
    if not re.fullmatch(r"[0-9]+", cleaned):
        raise ValueError(f"cursor must be a non-negative integer, got {raw!r}")
    return int(cleaned)


def parse_evidence_reference(
    raw: str, *, default_run_id: str | None = None
) -> EvidenceTarget:
    """Parse concise CLI/slash evidence syntax into a validated `EvidenceTarget`.

    Supported syntax examples:
    - `worker=w3 cursor=42`
    - `run=lab:run_abc worker=w3 stream=verifier/w3 cursor=42 --follow`
    - `node=exp_04 artifact=verifier.log follow=true`
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "usage: /evidence [run=<id>] [worker=<id>] [stream=<name>] "
            "[cursor=<n>] [node=<id>] [artifact=<name>] [--follow]"
        )
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"invalid evidence syntax: {exc}") from exc
    if not tokens:
        raise ValueError("evidence reference cannot be empty")

    parsed: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"--follow", "-f"}:
            parsed["follow"] = True
            idx += 1
            continue
        if tok == "--no-follow":
            parsed["follow"] = False
            idx += 1
            continue
        if tok.startswith("--"):
            flag_body = tok[2:]
            if "=" in flag_body:
                raw_key, raw_val = flag_body.split("=", 1)
                idx += 1
            else:
                raw_key = flag_body
                if idx + 1 >= len(tokens):
                    raise ValueError(f"missing value for {tok}")
                raw_val = tokens[idx + 1]
                idx += 2
            key = _KEY_ALIASES.get(raw_key.strip().lower().replace("-", "_"))
            if key is None:
                raise ValueError(f"unknown evidence flag: {tok!r}")
        elif "=" in tok:
            raw_key, raw_val = tok.split("=", 1)
            key = _KEY_ALIASES.get(raw_key.strip().lower().replace("-", "_"))
            if key is None:
                raise ValueError(f"unknown evidence field: {raw_key!r}")
            idx += 1
        else:
            raise ValueError(
                f"unexpected token {tok!r}; expected key=value "
                "(run, worker, stream, cursor, node, artifact, label, follow)"
            )

        if key in parsed:
            raise ValueError(f"duplicate evidence field: {key!r}")
        if key == "cursor":
            parsed[key] = _parse_cursor_token(raw_val)
        elif key == "follow":
            parsed[key] = _parse_bool_token(raw_val)
        else:
            parsed[key] = raw_val

    explicit_run = parsed.pop("run_id", None)
    run_id = explicit_run if explicit_run is not None else default_run_id
    if run_id is None or not str(run_id).strip():
        raise ValueError(
            "run_id is required when no active run is selected (specify run=<run_id>)"
        )

    target = EvidenceTarget(
        run_id=str(run_id),
        source_name=parsed.get("source_name"),
        worker_id=parsed.get("worker_id"),
        stream=parsed.get("stream"),
        cursor=parsed.get("cursor"),
        node_id=parsed.get("node_id"),
        artifact_name=parsed.get("artifact_name"),
        follow=bool(parsed.get("follow", False)),
        label=parsed.get("label"),
    )
    if explicit_run is None and not target.has_coordinates:
        raise ValueError(
            "specify at least one evidence target (run, worker, stream, cursor, node, or artifact)"
        )
    return target
