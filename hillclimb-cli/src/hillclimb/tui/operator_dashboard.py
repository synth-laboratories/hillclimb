"""Refreshable project overview and reports panel, also hosted in a Rex split."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from prompt_toolkit import Application
from prompt_toolkit.cache import SimpleCache
from prompt_toolkit.document import Document
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout
from prompt_toolkit.widgets import Label, TextArea

from ..operator_dashboard import (
    DashboardError,
    project_dashboard,
    render_dashboard,
)
from ..operator_glyph import OperatorError, operator_root, read_fold
from ..operator_reports import ReportError, feed, render_feed
from ..rex.panels import RexPanelError, RexPanels
from ..rex.settings import load_rex_settings

__all__ = ["open_operator_rex", "run_operator_panel"]

_REFRESH_SECONDS = 5


def run_operator_panel(stream: Path | None = None) -> None:
    """Open the operator panel on an interactive terminal using one Glyph source."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise DashboardError(
            "terminal_required", "The operator panel requires a terminal"
        )

    fold = read_fold(stream)
    tab = "Dashboard"
    cache: SimpleCache[str, str] = SimpleCache(maxsize=2)
    title = Label(tab, style="class:status")
    body = TextArea(read_only=True, scrollbar=True, wrap_lines=True)
    status = Label("")
    bindings = KeyBindings()

    def render() -> str:
        if tab == "Dashboard":
            return render_dashboard(project_dashboard(fold))
        reports = feed(fold)
        if not reports:
            return "No reports"
        text = render_feed(reports)
        return "".join(
            char if char == "\n" or char.isprintable() else repr(char)[1:-1]
            for char in text
        )

    def refresh_panel() -> None:
        title.text = "[Dashboard]  Feed" if tab == "Dashboard" else "Dashboard  [Feed]"
        try:
            text = cache.get(tab, render)
        except (DashboardError, ReportError) as error:
            text = f"{error.code} · {error}"
        position = min(body.buffer.cursor_position, len(text))
        body.buffer.set_document(Document(text, position), bypass_readonly=True)

    @bindings.add("q")
    @bindings.add("c-c")
    def close(event) -> None:
        event.app.exit()

    @bindings.add("tab")
    def switch_tab(event) -> None:
        nonlocal tab
        tab = "Feed" if tab == "Dashboard" else "Dashboard"
        body.buffer.cursor_position = 0
        refresh_panel()
        event.app.invalidate()

    async def poll() -> None:
        nonlocal fold
        # Owned by the application, which cancels this polling task when it exits.
        while True:
            await asyncio.sleep(_REFRESH_SECONDS)
            try:
                updated = await asyncio.to_thread(read_fold, stream)
            except OperatorError as error:
                status.text = f"Stale · {error.code} · {error}"
            else:
                status.text = ""
                if updated != fold:
                    fold = updated
                    cache.clear()
                    refresh_panel()
            app.invalidate()

    refresh_panel()
    app: Application[None] = Application(
        full_screen=True,
        layout=Layout(HSplit([title, body, status]), focused_element=body),
        key_bindings=bindings,
    )
    app.run(pre_run=lambda: app.create_background_task(poll()))


def open_operator_rex(stream: Path | None = None) -> dict[str, object]:
    """Split the current Rex pane with the same refreshable operator view."""
    if stream is not None:
        stream = stream.resolve()
    read_fold(stream)
    try:
        settings = load_rex_settings(("dashboard",)).pane("dashboard")
    except (OSError, ValueError) as error:
        raise DashboardError("rex_settings_invalid", str(error)) from error
    if not settings.enabled:
        raise DashboardError("rex_panel_disabled", "The Rex dashboard pane is disabled")

    try:
        panels = RexPanels.discover(explain_unavailable=True)
        if panels is None:
            raise DashboardError(
                "rex_unavailable", "Open the operator dashboard from a Rex pane"
            )
        settings = load_rex_settings(("dashboard",)).pane("dashboard")
        if not settings.enabled:
            raise DashboardError(
                "rex_panel_disabled", "The Rex dashboard pane is disabled"
            )
        # A split starts in the server's environment. Carry the selected local
        # install and source lookup paths into its child.
        context = [
            f"{name}={os.environ[name]}"
            for name in ("PATH", "PYTHONPATH", "HILLCLIMB_DAEMON")
            if name in os.environ
        ]
        context.append(f"HILLCLIMB_HOME={operator_root().resolve().parent}")
        command = [
            "/usr/bin/env",
            *context,
            sys.executable,
            "-m",
            "hillclimb.cli",
            "dashboard",
            "--tui",
        ]
        if stream is not None:
            command.extend(("--glyph-stream", str(stream)))
        return panels.open(
            view="dashboard",
            run_id="",
            source=str(stream if stream is not None else operator_root().resolve()),
            cwd=Path.cwd(),
            command=command,
            settings=settings,
        )
    except RexPanelError as error:
        raise DashboardError("rex_panel_failed", str(error)) from error
