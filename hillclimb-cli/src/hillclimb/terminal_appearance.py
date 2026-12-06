"""Track terminal appearance without consuming typed keys."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import os
import re
import select
import sys
import time
from typing import Literal

from prompt_toolkit.application import Application, get_app_session

ThemeMode = Literal["auto", "light", "dark"]
Appearance = Literal["light", "dark"]

_SCHEME = re.compile(r"\x1b\[\?997;([12])n")
_BACKGROUND = re.compile(r"\x1b\]11;rgb:([0-9a-f]{1,4})/([0-9a-f]{1,4})/([0-9a-f]{1,4})(?:\x07|\x1b\\)", re.I)
_PROBE_TIMEOUT_SECONDS = 0.08
_BACKGROUND_REFRESH_SECONDS = 2.0
_QUERY_BACKGROUND = "\x1b]11;?\x1b\\"


def _can_query_terminal() -> bool:
    return os.name == "posix" and sys.stdin.isatty() and sys.stdout.isatty() and os.getenv("TERM") != "dumb"


def _appearance_from_rgb(channels: tuple[str, ...]) -> Appearance:
    r, g, b = (int(channel, 16) / (16 ** len(channel) - 1) for channel in channels)
    return "light" if 0.2126 * r + 0.7152 * g + 0.0722 * b >= 0.5 else "dark"


def probe_terminal_appearance() -> tuple[Appearance | None, bool]:
    """Return the startup appearance and whether the RGB report worked."""
    if not _can_query_terminal():
        return None, False

    from prompt_toolkit.input.vt100 import Vt100Input

    session = get_app_session()
    terminal = session.input
    if not isinstance(terminal, Vt100Input):
        return None, False
    pending = ""

    def query(request: str, response: re.Pattern[str]) -> tuple[str, ...] | None:
        nonlocal pending
        session.output.write_raw(request)
        session.output.flush()
        deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
        while (remaining := deadline - time.monotonic()) > 0:
            if not select.select([terminal.fileno()], [], [], remaining)[0]:
                break
            pending += terminal.stdin_reader.read()
            if match := response.search(pending):
                pending = pending[:match.start()] + pending[match.end():]
                return match.groups()
            if terminal.closed:
                break
        return None

    try:
        with terminal.raw_mode():
            background = query(_QUERY_BACKGROUND, _BACKGROUND)
            if background:
                return _appearance_from_rgb(background), True
            scheme = query("\x1b[?996n", _SCHEME)
            if scheme:
                return ("light" if scheme[0] == "2" else "dark"), False
    except (OSError, ValueError):
        return None, False
    finally:
        # A key typed while waiting belongs to the usual input decoder.
        terminal.vt100_parser.feed(_SCHEME.sub("", _BACKGROUND.sub("", pending)))
    return None, False


# The input decoder must see normal keys and complete bracketed pastes in order.
_PASTE_START = "\x1b[200~"
_PASTE_END = "\x1b[201~"
_REPORT = re.compile(
    f"(?P<scheme>{_SCHEME.pattern})|(?P<background>{_BACKGROUND.pattern})|(?P<paste>{re.escape(_PASTE_START)})",
    re.I,
)
_REPORT_PREFIXES = ("\x1b[?997;1n", "\x1b[?997;2n", "\x1b]11;rgb:", _PASTE_START)
_PARTIAL_RGB = re.compile(r"\x1b\]11;rgb:(?:[0-9a-f]{1,4}/){0,2}[0-9a-f]{0,4}\x1b?\Z", re.I)


class AppearanceReports:
    """Separate terminal reports from key and paste bytes before VT key parsing."""

    def __init__(
        self, forward: Callable[[str], None], report: Callable[[Appearance, bool], None],
    ) -> None:
        self.forward = forward
        self.report = report
        self.pending = ""
        self.pasting = False

    def feed(self, chunk: str) -> None:
        data = self.pending + chunk
        self.pending = ""
        while data:
            if self.pasting:
                end = data.find(_PASTE_END)
                if end < 0:
                    self._forward_prefix(data, (_PASTE_END,))
                    return
                end += len(_PASTE_END)
                self.forward(data[:end])
                self.pasting = False
                data = data[end:]
                continue

            match = _REPORT.search(data)
            if match is None:
                self._forward_prefix(data, _REPORT_PREFIXES, rgb=True)
                return
            self.forward(data[:match.start()])
            if match["paste"]:
                self.forward(match[0])
                self.pasting = True
            elif match["scheme"]:
                self.report("light" if match[0].endswith("2n") else "dark", False)
            else:
                background = _BACKGROUND.fullmatch(match[0])
                assert background is not None
                self.report(_appearance_from_rgb(background.groups()), True)
            data = data[match.end():]

    def _forward_prefix(self, data: str, prefixes: tuple[str, ...], *, rgb: bool = False) -> None:
        last_escape = data.rfind("\x1b")
        if rgb and data.endswith("\x1b"):
            # A split ST terminator can be the second escape in an OSC report.
            earlier = data.rfind("\x1b", 0, last_escape)
            if earlier >= 0 and _PARTIAL_RGB.fullmatch(data[earlier:]):
                last_escape = earlier
        suffix = data[last_escape:] if last_escape >= 0 else ""
        if suffix and (any(prefix.startswith(suffix) for prefix in prefixes) or rgb and _PARTIAL_RGB.fullmatch(suffix)):
            self.pending = suffix
            self.forward(data[:last_escape])
        else:
            self.forward(data)

    def flush(self) -> None:
        if self.pending:
            self.forward(self.pending)
            self.pending = ""


@asynccontextmanager
async def watch_terminal_appearance(
    app: Application, changed: Callable[[Appearance], None], *, background_available: bool,
) -> AsyncIterator[None]:
    """Receive scheme notifications and refresh responsive background colors."""
    if not _can_query_terminal():
        yield
        return

    from prompt_toolkit.input.vt100 import Vt100Input

    terminal = app.input
    if not isinstance(terminal, Vt100Input):
        yield
        return

    parser = terminal.vt100_parser
    feed, flush = parser.feed, parser.flush
    loop = asyncio.get_running_loop()
    fallback: asyncio.TimerHandle | None = None

    def send(request: str) -> None:
        try:
            app.output.write_raw(request)
            app.output.flush()
        except OSError:
            pass  # A PTY can close during a query or while the app exits.

    def report(scheme: Appearance, is_background: bool) -> None:
        nonlocal fallback, background_available
        if fallback is not None:
            fallback.cancel()
        if is_background:
            background_available = True
            changed(scheme)
        else:
            fallback = loop.call_later(_PROBE_TIMEOUT_SECONDS, changed, scheme)
            send(_QUERY_BACKGROUND)

    def flush_keys() -> None:
        reports.flush()
        flush()

    async def refresh_background() -> None:
        while True:
            await asyncio.sleep(_BACKGROUND_REFRESH_SECONDS)
            if background_available and app.is_running and not terminal.closed:
                send(_QUERY_BACKGROUND)

    reports = AppearanceReports(feed, report)
    parser.feed, parser.flush = reports.feed, flush_keys
    task = asyncio.create_task(refresh_background())
    try:
        send("\x1b[?2031h")
        yield
    finally:
        task.cancel()
        if fallback is not None:
            fallback.cancel()
        parser.feed, parser.flush = feed, flush
        reports.flush()
        send("\x1b[?2031l")
        await asyncio.gather(task, return_exceptions=True)
