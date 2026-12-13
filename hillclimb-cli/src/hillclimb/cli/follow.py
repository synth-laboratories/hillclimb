"""Interactive terminal composer, Rich live observer, and headless attach runners."""

from __future__ import annotations

import json
import os
import select
import shlex
import sys
import termios
import time
import tty
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Optional

from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from ..client import Client, Command, DaemonNotRunning, HillclimbError, Json, Run
from ..logs import TERMINAL_STATUSES, ExitCode, exit_code_for_status, format_event_line, open_run_client, stream_logs
from ..settled_run import read_settled_events, read_settled_snapshot

TERMINAL = TERMINAL_STATUSES
VISUAL_INTERVAL = 1.0
STATUS_INTERVAL = 0.20
COMPOSER_LIMIT = 4096


output_operation: ContextVar[str | None] = ContextVar("output_operation", default=None)


def _result(result: Json) -> None:
    operation = output_operation.get()
    if operation and "schema_version" not in result:
        result = {"schema_version": f"hillclimb.cli.{operation}.v1", **result}
    print(json.dumps(result, sort_keys=True), flush=True)


@contextmanager
def _terminal_input() -> Iterator[Optional[int]]:
    if not sys.stdin.isatty():
        yield None
        return
    descriptor = sys.stdin.fileno()
    settings = termios.tcgetattr(descriptor)
    tty.setcbreak(descriptor)
    try:
        yield descriptor
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, settings)


class Composer:
    def __init__(self, descriptor: Optional[int]) -> None:
        self._descriptor = descriptor
        self._line = bytearray()

    @property
    def text(self) -> str:
        return self._line.decode("utf-8", errors="replace")

    def ready(self) -> Iterator[str]:
        descriptor = self._descriptor
        if descriptor is None:
            return
        while select.select([descriptor], [], [], 0)[0]:
            fragment = os.read(descriptor, 1)
            if fragment in {b"", b"\x04"}:
                yield "/detach"
                return
            if fragment in {b"\n", b"\r"}:
                line = self.text.strip()
                self._line.clear()
                if line:
                    yield line
            elif fragment in {b"\x7f", b"\x08"}:
                if self._line:
                    previous = self.text[:-1]
                    self._line[:] = previous.encode()
            elif fragment >= b" " and len(self._line) < COMPOSER_LIMIT:
                self._line.extend(fragment)


def _compose(client: Client, line: str) -> str:
    name, _, payload = line.lstrip("/").partition(" ")
    if name == "inject":
        name = "inject_candidate"
    if name in client.status().get("optimizer_commands", {}):
        receipt = client.command(
            Command.ALGO, value={name: json.loads(payload or "{}")}, enqueue=True
        )
        return f"Queued {receipt['op_id']} at event {receipt['admitted_seq']}"
    if name in {"steer_proposer", "inject_candidate", "pin_or_ban_lever"}:
        receipt = client.command(Command(name), value=json.loads(payload), enqueue=True)
        return f"Queued {receipt['op_id']} at event {receipt['admitted_seq']}"
    words = shlex.split(line)
    if not words:
        raise HillclimbError("empty command")
    command = words[0].removeprefix("/")
    if command == "slice":
        proposal = len(words) == 3 and words[1] == "--proposal"
        if len(words) != 2 and not proposal:
            raise HillclimbError("/slice requires a destination")
        child = client.slice(Path(words[-1]), proposal=proposal)
        return f"Slice {child['run_id']}"
    control = Command(command)
    argument = " ".join(words[1:]) if len(words) > 1 else None
    if control is Command.CAP and argument is not None:
        argument = int(argument)
    receipt = client.command(control, value=argument, enqueue=True)
    return f"Queued {receipt['op_id']} at event {receipt['admitted_seq']}"


def _rails(
    status: Json,
    seq: int,
    seconds: float,
    rollout_start: int,
    notice: str,
    composer: str,
) -> Table:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold")
    table.add_column()
    table.add_row("Run", Text(str(status["run_id"])))
    table.add_row(
        "Campaign",
        Text(
            f"{status['algorithm_id']} · {status['status']} · epoch {status['epoch']}"
        ),
    )
    table.add_row(
        "Progress",
        Text(f"step {status['step']} · event {seq} · attached {seconds:.1f}s"),
    )

    rollouts = int(status["rollouts_completed"])
    rate = (rollouts - rollout_start) / seconds if seconds > 0 else 0
    table.add_row(
        "Rollouts", Text(f"{rollouts} completed · {rate:.1f}/s since attachment")
    )
    spent = int(status["spent_micros"])
    cap = int(status["cap_micros"])
    budget = Text(f"${spent / 1_000_000:.6f} / ${cap / 1_000_000:.6f}")
    if cap > 0:
        table.add_row(
            "Budget", Group(budget, ProgressBar(total=cap, completed=spent, width=28))
        )
    else:
        table.add_row("Budget", budget)
    if notice:
        table.add_row("Command", Text(notice))
    if composer:
        table.add_row("Input", Text(composer))
    if "daemon_error" in status:
        table.add_row("Daemon", Text(str(status["daemon_error"]), style="red"))
    return table


def _follow(run: Run, *, after_seq: int, output: Optional[Path] = None, interactive: bool = True) -> None:
    console = Console()
    with (
        Client(run) as client,
        (_terminal_input() if interactive else nullcontext(None)) as descriptor,
        (Live(console=console) if interactive else nullcontext(None)) as live,
    ):
        composer = Composer(descriptor)
        cursor = after_seq
        status = client.status()
        rollout_start = int(status["rollouts_completed"])
        started = time.monotonic()
        status_at = 0.0
        visual_at = 0.0
        notice = ""
        if live is not None:
            live.update(_rails(status, cursor, 0.0, rollout_start, notice, composer.text), refresh=True)
        else:
            _result(status)
        for event in client.event_frames(after_seq=cursor):
            if event is not None:
                cursor = event.seq
                if live is None:
                    _result(event.envelope)
            redraw = False
            for line in composer.ready():
                redraw = True
                if line == "/detach":
                    return
                try:
                    notice = _compose(client, line)
                except (HillclimbError, ValueError) as error:
                    notice = str(error)
            now = time.monotonic()
            if now - status_at >= STATUS_INTERVAL:
                status = client.status()
                status_at = now
                redraw = True
            terminal = str(status["status"]) in TERMINAL or "daemon_error" in status
            drained = terminal and cursor >= int(status["event_seq"])
            if output is not None and (now - visual_at >= VISUAL_INTERVAL or drained):
                from ..visuals import write_visuals

                write_visuals(
                    output, client.visuals(), algorithm=str(status["algorithm_id"])
                )
                visual_at = now
            if live is not None and (redraw or drained):
                live.update(
                    _rails(
                        status,
                        cursor,
                        now - started,
                        rollout_start,
                        notice,
                        composer.text,
                    ),
                    refresh=True,
                )
            if drained:
                if "daemon_error" in status:
                    raise HillclimbError(str(status["daemon_error"]))
                return


def _headless(
    run: Optional[Run],
    after_seq: int,
    *,
    json_mode: bool = False,
    plain_mode: bool = False,
    url: Optional[str] = None,
    auth_token_env: Optional[str] = None,
) -> Mapping[str, object]:
    from tqdm import tqdm

    def _open():
        if url is not None:
            return open_run_client(url=url, auth_token_env=auth_token_env)
        assert run is not None
        return Client(run)

    if plain_mode and not json_mode:
        try:
            with _open() as client:
                return stream_logs(client, follow=True, json_mode=False, after_seq=after_seq)
        except DaemonNotRunning:
            if url is not None or run is None:
                raise
            snapshot = read_settled_snapshot(run.directory, run.run_id)
            if snapshot is None:
                raise
            for event in read_settled_events(run.directory, run.run_id, after_seq=after_seq):
                print(format_event_line(event.envelope), flush=True)
            return snapshot.status

    cursor = after_seq
    emit_json = json_mode or not sys.stdout.isatty()
    try:
        with (
            _open() as client,
            tqdm(unit="rollout", disable=emit_json or plain_mode or not sys.stdout.isatty()) as progress,
        ):
            status = client.status()
            for event in client.event_frames(after_seq=after_seq):
                if event is not None:
                    cursor = event.seq
                    if emit_json:
                        _result(event.envelope)
                if event is None or event.envelope.get("kind") in {
                    "settled",
                    "cache_hit",
                    "completed",
                    "command",
                    "in_doubt",
                    "reservation_breached",
                    "budget_refused",
                }:
                    status = client.status()
                    progress.update(max(0, status["rollouts_completed"] - progress.n))
                    progress.set_postfix_str(status["status"], refresh=False)
                if "daemon_error" in status:
                    raise HillclimbError(status["daemon_error"])
                if (
                    status["status"] in TERMINAL
                    or exit_code_for_status(status) == int(ExitCode.CAP_REACHED)
                ) and cursor >= status["event_seq"]:
                    return status
            return status
    except DaemonNotRunning:
        if url is not None or run is None:
            raise
        snapshot = read_settled_snapshot(run.directory, run.run_id)
        if snapshot is None:
            raise
        for event in read_settled_events(run.directory, run.run_id, after_seq=after_seq):
            if emit_json:
                _result(event.envelope)
        return snapshot.status


def _attach(
    run: Optional[Run],
    after_seq: int,
    headless: bool,
    *,
    json_mode: bool = False,
    plain_mode: bool = False,
    url: Optional[str] = None,
    auth_token_env: Optional[str] = None,
) -> Optional[Mapping[str, object]]:
    if (
        url is None
        and run is not None
        and not headless
        and not json_mode
        and not plain_mode
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    ):
        if sys.version_info < (3, 12):
            raise HillclimbError(
                "Temper TUI requires Python 3.12 or newer. Use --headless on Python 3.11"
            )
        try:
            from ..tui import attach
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("prompt_toolkit"):
                return _headless(
                    run,
                    after_seq,
                    json_mode=json_mode,
                    plain_mode=plain_mode,
                    url=url,
                    auth_token_env=auth_token_env,
                )
            raise

        attach(run, after_seq)
        with Client(run) as client:
            return client.status()
    return _headless(
        run,
        after_seq,
        json_mode=json_mode,
        plain_mode=plain_mode,
        url=url,
        auth_token_env=auth_token_env,
    )
