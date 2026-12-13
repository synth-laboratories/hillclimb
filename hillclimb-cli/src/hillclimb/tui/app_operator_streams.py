"""Panel streams and Temper Fleet reload hooks for the Hillclimb operator TUI.

Stream panels mount in the embedded right pane, a Rex split, or a browser tab.
The Stream Temper inbox wakes the operator when a stream rule emits an effect.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from prompt_toolkit.formatted_text import ANSI

from ..client import HillclimbError
from ..rex import RexPanelError
from ..rex.panels import rex_source_digest
from ..temper_boxes import FLEET_ROWS_TEMPLATE
from ..tui_model import QualifiedRunId, RunSource
from ..tui_sources import MultiSourceFleetManager
from ..tui_theme import rich_lines_to_ansi
from .app_context import TuiSessionContext
from .app_status import ComposerMessage
from .fleet_panel import reload_fleet_renderer

__all__ = [
    "build_stream_panel_operator",
    "capture_stream_panel",
    "close_stream_resources",
    "drain_stream_temper_inbox",
    "init_stream_state",
    "open_preferred_stream_panel",
    "open_rex_stream_panel",
    "open_stream_panel",
    "refresh_stream_panel",
    "reload_temper_panel",
    "stream_panel_ansi",
    "stream_panel_dimensions",
]

_STREAM_FRAME_HEADER = re.compile(r"Revision (\d+)\s+·\s+Cursor (\d+)(?:\s+·.*)?")


def init_stream_state(ctx: TuiSessionContext) -> None:
    """Configure panel-stream clients from the environment (pi mode only)."""
    from ..panel_streams.configuration import StreamConnection

    connection = StreamConnection.from_environment() if ctx.pi_autoresearch else None
    ctx.stream_connection = connection
    if connection is None:
        return
    from ..panel_streams.clients import BrowserPanels
    from ..panel_streams.run_watch import RunWatchers

    ctx.stream_temper_database = os.environ.get("HILLCLIMB_PANEL_TEMPER_DB")
    ctx.stream_temper_inbox = os.environ.get("HILLCLIMB_PANEL_TEMPER_INBOX")
    ctx.stream_browsers = BrowserPanels()
    ctx.run_stream_watchers = RunWatchers(connection)


def build_stream_panel_operator(ctx: TuiSessionContext) -> Any:
    if ctx.stream_connection is None:
        return None
    from ..panel_streams.operator import StreamPanelOperator

    return StreamPanelOperator(
        ctx.stream_connection,
        lambda panel_id, surface, rex_client: open_stream_panel(ctx, panel_id, surface, rex_client),
        lambda panel_id, surface: capture_stream_panel(ctx, panel_id, surface),
        lambda run_id, action: watch_run_stream(ctx, run_id, action),
        temper_database=Path(ctx.stream_temper_database) if ctx.stream_temper_database else None,
        temper_inbox=Path(ctx.stream_temper_inbox) if ctx.stream_temper_inbox else None,
    )


def reload_temper_panel(ctx: TuiSessionContext) -> dict[str, Any]:
    def _reload_on_ui() -> dict[str, Any]:
        if not ctx.dev_mode_enabled:
            raise ValueError("Fleet panel source reload requires dev mode.")
        ctx.fleet_renderer, columns = reload_fleet_renderer(
            ctx.fleet_panel_cache, now_epoch_s=time.time(),
        )
        ctx.fleet_panel_revision += 1
        ctx.request_repaint()
        return {"reloaded": True, "template": FLEET_ROWS_TEMPLATE, "columns": list(columns)}

    return ctx.ui_mailbox.call_on_ui(_reload_on_ui)


def stream_panel_dimensions(ctx: TuiSessionContext) -> tuple[int, int]:
    size = ctx.app.output.get_size()
    width = max(1, ctx.pi_layout.right_cols(size.columns) - 6)
    return width, max(1, size.rows - 8)


def stream_panel_ansi(ctx: TuiSessionContext) -> ANSI:
    panel = ctx.embedded_stream_panel
    if panel is None:
        return ANSI("No stream panel selected")
    width, height = stream_panel_dimensions(ctx)
    return rich_lines_to_ansi(panel.render(width=width, height=height).split(), width=width)


def open_stream_panel(
    ctx: TuiSessionContext, panel_id: str, surface: str, rex_client: str | None,
) -> dict[str, Any]:
    connection = ctx.stream_connection
    if connection is None:
        raise ValueError("Configure HILLCLIMB_PANEL_STREAM_URL for stream panels.")
    if surface == "browser":
        assert ctx.stream_browsers is not None
        return ctx.stream_browsers.open(
            connection, panel_id, rex=bool(rex_client or os.environ.get("REX_BLOCK")),
            rex_client=rex_client,
        )
    if surface == "rex":
        return open_rex_stream_panel(ctx, panel_id)
    from ..panel_streams.terminal import TerminalPanel

    def _mount() -> Any:
        current = ctx.embedded_stream_panel
        if current is not None and current.panel_id == panel_id:
            previous = None
        else:
            ctx.embedded_stream_panel = TerminalPanel(
                connection.url, panel_id, token=connection.token(),
            )
            previous = current
        ctx.pi_layout.right_special_tab = "stream_panel"
        ctx.pi_layout.open_right()
        ctx.stream_panel_wake.set()
        ctx.request_repaint()
        return previous

    previous = ctx.ui_mailbox.call_on_ui(_mount)
    if previous is not None:
        previous.close()
    return {"panel_id": panel_id, "surface": "embedded", "opened": True}


def open_preferred_stream_panel(ctx: TuiSessionContext, panel_id: str) -> dict[str, Any]:
    """Open a stream panel in a Rex split when usable, otherwise in the embedded pane."""
    connection = ctx.stream_connection
    if connection is None:
        raise ValueError("Configure HILLCLIMB_PANEL_STREAM_URL for stream panels.")
    if (
        ctx.rex_panels is not None
        and ctx.rex_settings.pane("stream").enabled
        and connection.token_file is not None
    ):
        return open_rex_stream_panel(ctx, panel_id)
    return open_stream_panel(ctx, panel_id, "embedded", None)


def capture_stream_panel(
    ctx: TuiSessionContext, panel_id: str, surface: str = "embedded",
) -> dict[str, Any]:
    if surface == "rex":
        connection = ctx.stream_connection
        rex = ctx.rex_panels
        if connection is None or rex is None:
            raise RexPanelError(
                "A configured stream service and an attached Rex session are required to capture a native panel."
            )
        frame = rex.capture(view="stream", run_id=panel_id, source=connection.url)
        lines = frame["text"].splitlines()
        header = _STREAM_FRAME_HEADER.fullmatch(lines[1] if len(lines) > 1 else "")
        if header is None:
            raise RexPanelError(
                "The Rex frame does not show a complete panel revision and cursor."
            )
        return {
            **frame,
            "panel_id": panel_id,
            "surface": "rex",
            "revision": int(header[1]),
            "cursor": int(header[2]),
        }
    if surface != "embedded":
        raise ValueError("capture surface must be embedded or rex")

    def _capture() -> dict[str, Any]:
        panel = ctx.embedded_stream_panel
        if panel is None or panel.panel_id != panel_id:
            raise ValueError("Open this stream panel in the embedded TUI before capturing it.")
        width, height = stream_panel_dimensions(ctx)
        return panel.capture(width=width, height=height)

    return ctx.ui_mailbox.call_on_ui(_capture)


def watch_run_stream(ctx: TuiSessionContext, run_id: str, action: str) -> dict[str, Any]:
    watchers = ctx.run_stream_watchers
    if watchers is None:
        raise ValueError("Configure HILLCLIMB_PANEL_STREAM_URL for run streams.")
    reference = QualifiedRunId.parse(run_id)
    if action == "status":
        return watchers.status(reference.canonical)

    def _resolve_run_source() -> RunSource:
        directory, summaries = ctx.ui_mailbox.call_on_ui(
            lambda: (ctx.fleet_dir, ctx.controller.fleet.runs)
        )
        if isinstance(directory, MultiSourceFleetManager):
            return directory.open_qualified_run(reference)
        summary = next((item for item in summaries if item.qualified_run_id == reference), None)
        if summary is None:
            fleet = directory.list_fleet() if directory is not None else None
            summary = next(
                (item for item in fleet.runs if item.qualified_run_id == reference), None,
            ) if fleet is not None else None
        if summary is None or directory is None:
            raise ValueError(f"Run not found in the configured fleet: {reference}")
        return directory.open_source(summary)

    return watchers.watch(reference.canonical, _resolve_run_source)


def open_rex_stream_panel(
    ctx: TuiSessionContext, panel_id: str, *, expected_source: str | None = None,
) -> dict[str, Any]:
    from ..panel_streams.client import PanelStreamClient
    from ..panel_streams.store import validate_identifier

    connection = ctx.stream_connection
    if connection is None or ctx.rex_panels is None:
        raise RexPanelError("A configured stream service and an attached Rex session are required.")
    if connection.token_file is None:
        raise RexPanelError("Set HILLCLIMB_PANEL_STREAM_TOKEN_FILE for native Rex panels.")
    settings = ctx.rex_settings.pane("stream")
    if not settings.enabled:
        raise RexPanelError("Native stream panels are disabled in Rex panel settings.")
    source = connection.url
    if expected_source is not None and rex_source_digest(source) != expected_source:
        raise RexPanelError("The saved panel stream service has changed.")
    validate_identifier(panel_id, "panel_id")
    with PanelStreamClient(source, connection.token(), timeout=5.0) as client:
        client.get_panel(panel_id)
    package_path = str(Path(__file__).resolve().parents[2])
    command = [
        sys.executable,
        "-c",
        "import sys; sys.path.insert(0, sys.argv.pop(1)); from hillclimb.cli import main; main()",
        package_path,
        "stream",
        "view",
        "--url",
        source,
        "--token-file",
        str(connection.token_file),
        "--",
        panel_id,
    ]
    return {
        **ctx.rex_panels.open(
            view="stream",
            run_id=panel_id,
            source=source,
            cwd=ctx.workspace,
            command=command,
            settings=settings,
            restoring=expected_source is not None,
        ),
        "panel_id": panel_id,
        "surface": "rex",
    }


async def refresh_stream_panel(ctx: TuiSessionContext) -> None:
    last_frame: tuple[object, int, int] | None = None
    last_failure: str | None = None
    while True:
        ctx.stream_panel_wake.clear()
        panel = ctx.embedded_stream_panel
        if panel is not None and ctx.pi_layout.right_special_tab == "stream_panel":
            operation = asyncio.create_task(asyncio.to_thread(panel.refresh))
            try:
                projection = await asyncio.shield(operation)
            except asyncio.CancelledError:
                await asyncio.gather(operation, return_exceptions=True)
                raise
            except (HillclimbError, ValueError) as error:
                if str(error) != last_failure:
                    last_failure = str(error)
                    ctx.request_repaint()
            else:
                frame = (panel, projection.definition.revision, projection.cursor)
                if frame != last_frame or last_failure is not None:
                    last_frame = frame
                    last_failure = None
                    ctx.request_repaint()
        try:
            await asyncio.wait_for(ctx.stream_panel_wake.wait(), timeout=1.0)
        except TimeoutError:
            continue


def _command_idle(ctx: TuiSessionContext) -> bool:
    return ctx.active_cmd_task is None or ctx.active_cmd_task.done()


async def drain_stream_temper_inbox(ctx: TuiSessionContext, path: Path) -> None:
    from ..panel_streams.temper_inbox import EffectInbox
    from .app_commands import run_and_drain_queue

    inbox: EffectInbox | None = None
    claimed_effect: dict[str, Any] | None = None
    last_failure: str | None = None
    while True:
        try:
            if inbox is None:
                inbox = await asyncio.to_thread(EffectInbox, path)
            if claimed_effect is None and _command_idle(ctx):
                effects = await asyncio.to_thread(inbox.pending, limit=1)
                if effects and _command_idle(ctx):
                    effect = effects[0]
                    if await asyncio.to_thread(inbox.acknowledge, effect["effect_id"]):
                        claimed_effect = effect
            if claimed_effect is not None and _command_idle(ctx):
                effect = claimed_effect
                message = (
                    f"[Stream Temper: {effect['box_id']}] {effect['output_name']} "
                    f"is {effect['value']} from {effect['source_stream_id']} "
                    f"at cursor {effect['source_cursor']}."
                )
                ctx.append("Box", message)
                if effect["kind"] == "wake_agent":
                    ctx.active_cmd_task = ctx.track(
                        ctx.app.create_background_task(
                            run_and_drain_queue(ctx, ComposerMessage(message))
                        ),
                    )
                claimed_effect = None
                ctx.request_repaint()
            last_failure = None
        except (OSError, sqlite3.Error, ValueError) as error:
            if str(error) != last_failure:
                last_failure = str(error)
                ctx.append("Box", f"Stream Temper inbox unavailable. {error}")
                ctx.request_repaint()
        await asyncio.sleep(1.0)


async def close_stream_resources(ctx: TuiSessionContext) -> None:
    if ctx.embedded_stream_panel is not None:
        await asyncio.to_thread(ctx.embedded_stream_panel.close)
    if ctx.stream_browsers is not None:
        await asyncio.to_thread(ctx.stream_browsers.close)
    if ctx.run_stream_watchers is not None:
        await asyncio.to_thread(ctx.run_stream_watchers.close)
