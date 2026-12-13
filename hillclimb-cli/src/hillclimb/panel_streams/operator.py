"""Bound stream service operations exposed to the Hillclimb operator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .configuration import StreamConnection

__all__ = [
    "STREAM_PANEL_MUTATIONS",
    "STREAM_PANEL_TOOLS",
    "STREAM_PANEL_TOOL_NAMES",
    "StreamPanelOperator",
]

PANEL_ID = {"type": "string", "description": "Stable panel definition ID."}
EDIT_PROPERTIES = {
    "panel_id": PANEL_ID,
    "expected_revision": {"type": "integer", "minimum": 0},
    "definition": {"type": "object"},
}
STREAM_PANEL_TOOLS = (
    (
        "list_panel_streams",
        "Discover authorized stream IDs and their event catalog.",
        {},
        (),
    ),
    (
        "preview_stream_panel",
        "Validate a declarative stream panel and obtain its definition digest.",
        EDIT_PROPERTIES,
        ("panel_id", "expected_revision", "definition"),
    ),
    (
        "commit_stream_panel",
        "Publish the exact previewed panel definition at its expected revision.",
        {**EDIT_PROPERTIES, "definition_digest": {"type": "string"}},
        ("panel_id", "expected_revision", "definition", "definition_digest"),
    ),
    (
        "open_stream_panel",
        "Open a committed panel in the embedded TUI, a Rex split or an external browser.",
        {
            "panel_id": PANEL_ID,
            "surface": {"type": "string", "enum": ["embedded", "rex", "browser"]},
            "rex_client": {
                "type": "string",
                "description": "Optional Rex client for external browser launch.",
            },
        },
        ("panel_id",),
    ),
    (
        "capture_stream_panel",
        "Capture a terminal view from the embedded TUI or a managed Rex pane.",
        {"panel_id": PANEL_ID, "surface": {"type": "string", "enum": ["embedded", "rex"]}},
        ("panel_id",),
    ),
    (
        "watch_run_stream",
        "Publish or inspect a configured gateway run's stream.",
        {
            "run_id": {"type": "string", "description": "Source-qualified run ID."},
            "action": {"type": "string", "enum": ["watch", "status"]},
        },
        ("run_id",),
    ),
    (
        "manage_stream_temper",
        "Install, read or evaluate a rule in the configured stream Temper store.",
        {
            "action": {"type": "string", "enum": ["install", "status", "step"]},
            "box_id": {"type": "string"},
            "definition": {"type": "object"},
            "expected_revision": {"type": "integer", "minimum": 0},
        },
        ("action",),
    ),
)
STREAM_PANEL_TOOL_NAMES = frozenset(spec[0] for spec in STREAM_PANEL_TOOLS)
STREAM_PANEL_MUTATIONS = frozenset(
    {
        "commit_stream_panel",
        "open_stream_panel",
        "watch_run_stream",
        "manage_stream_temper",
    }
)


@dataclass(frozen=True, slots=True)
class StreamPanelOperator:
    """Only the configured service is reachable from an operator tool."""

    connection: StreamConnection
    open_panel: Callable[[str, str, str | None], dict[str, Any]]
    capture_panel: Callable[[str, str], dict[str, Any]]
    watch_run: Callable[[str, str], dict[str, Any]]
    temper_database: Path | None = None
    temper_inbox: Path | None = None

    def call(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        from .client import PanelStreamClient

        if name == "list_panel_streams":
            if arguments:
                raise ValueError("list_panel_streams takes no arguments")
            with PanelStreamClient(
                self.connection.url, self.connection.token(), timeout=5.0
            ) as client:
                return {**client.list_streams(), "catalog": client.catalog()}
        if name == "watch_run_stream":
            run_id = arguments.get("run_id")
            action = arguments.get("action", "watch")
            if not isinstance(run_id, str) or action not in ("watch", "status"):
                raise ValueError(
                    "watch_run_stream requires a source-qualified run_id and watch or status"
                )
            return self.watch_run(run_id, action)
        if name == "manage_stream_temper":
            return self._temper(arguments)
        panel_id = arguments.get("panel_id")
        if not isinstance(panel_id, str) or not panel_id.strip():
            raise ValueError(f"{name} requires a panel_id")
        if name == "capture_stream_panel":
            surface = arguments.get("surface", "embedded")
            if surface not in ("embedded", "rex"):
                raise ValueError("capture surface must be embedded or rex")
            return self.capture_panel(panel_id, surface)
        if name == "open_stream_panel":
            surface = arguments.get("surface", "embedded")
            if surface not in ("embedded", "rex", "browser"):
                raise ValueError("surface must be embedded, rex or browser")
            rex_client = arguments.get("rex_client")
            if rex_client is not None and (
                surface != "browser" or not isinstance(rex_client, str)
            ):
                raise ValueError("rex_client requires the browser surface")
            return self.open_panel(panel_id, surface, rex_client)
        definition = arguments.get("definition")
        revision = arguments.get("expected_revision")
        if (
            not isinstance(definition, dict)
            or type(revision) is not int
            or revision < 0
        ):
            raise ValueError(
                f"{name} requires an object definition and a nonnegative expected_revision"
            )
        with PanelStreamClient(
            self.connection.url, self.connection.token(), timeout=5.0
        ) as client:
            if name == "preview_stream_panel":
                from .terminal import preview_terminal_panel

                return preview_terminal_panel(
                    client, panel_id, definition, expected_revision=revision
                )
            if name == "commit_stream_panel":
                digest = arguments.get("definition_digest")
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError(
                        "commit_stream_panel requires the definition digest from preview"
                    )
                return client.put_panel(
                    panel_id,
                    definition,
                    expected_revision=revision,
                    definition_digest=digest,
                )
        raise ValueError(f"Unknown stream panel tool: {name}")

    def _temper(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        from .client import PanelStreamClient
        from .temper import StreamTemper
        from .temper_inbox import EffectInbox
        from .temper_operator import rule_from_document

        if self.temper_database is None:
            raise ValueError(
                "Configure HILLCLIMB_PANEL_TEMPER_DB for stream Temper rules."
            )
        box_id = arguments.get("box_id")
        if box_id is not None and not isinstance(box_id, str):
            raise ValueError("box_id must be a string")
        authority = StreamTemper(self.temper_database)
        action = arguments.get("action")
        if action == "status":
            return authority.status(box_id)
        if action == "install":
            definition = arguments.get("definition")
            revision = arguments.get("expected_revision", 0)
            if (
                not isinstance(definition, dict)
                or type(revision) is not int
                or revision < 0
            ):
                raise ValueError(
                    "install requires a definition and a nonnegative expected_revision"
                )
            return authority.install(
                rule_from_document(definition), expected_revision=revision
            )
        if action == "step":
            inbox = (
                EffectInbox(self.temper_inbox)
                if self.temper_inbox is not None
                else None
            )
            with PanelStreamClient(
                self.connection.url, self.connection.token(), timeout=5.0
            ) as client:
                return authority.step(
                    client,
                    box_id,
                    deliver=inbox.accept if inbox is not None else None,
                    lookup_effect=inbox.contains if inbox is not None else None,
                )
        raise ValueError("Stream Temper action must be install, status or step")
