"""Native daemon supervision for the specialty runner: pause bookkeeping and pid lifetime.

Split from `specialty_daemon_runner` to keep each executor module under 800 lines.
"""

from __future__ import annotations

import atexit
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable

from ..client import Command

__all__ = [
    "_RESUME_ACK_SECONDS",
    "_NativePauseControl",
    "_launched_daemon_pids",
    "_live_daemon_pids",
    "_reap_if_child",
    "_stop_abandoned_daemons",
    "_stop_daemon_pid",
    "_track_daemon_pid",
]

# How long a daemon may keep reporting "paused" after the runner enqueued RESUME before that
# status counts as the daemon pausing itself. Load-tolerant: the daemon applies queued commands
# on its own tick, which stretches under CPU pressure.
_RESUME_ACK_SECONDS = 30.0


class _NativePauseControl:
    """Runner-side pause state for one supervised native daemon.

    The runner reads the daemon status once per poll pass, before it forwards the customer's
    pause flag. A "paused" status is only evidence that the daemon paused itself when the runner
    has not asked for a pause and no RESUME it enqueued is still unacknowledged: a RESUME sent
    after the snapshot (or not yet applied by the daemon) leaves a stale "paused" that must not
    cancel a healthy run.
    """

    def __init__(self, *, paused: bool = False, clock: Callable[[], float] = time.monotonic) -> None:
        self.paused = paused
        self._clock = clock
        self._resume_sent_at: float | None = None
        # Whether the daemon has reported "paused" since the runner's last PAUSE. Until it has, a
        # "running" read may predate the PAUSE and so cannot acknowledge a later RESUME.
        self._daemon_paused_since_pause = paused

    def observe(self, daemon_status: object) -> None:
        """Record a status read taken at the start of a poll pass."""
        if daemon_status == "paused":
            if self.paused or self._resume_sent_at is not None:
                self._daemon_paused_since_pause = True
        elif self._resume_sent_at is not None and self._daemon_paused_since_pause:
            self._resume_sent_at = None

    def command_for(self, pause_requested: bool) -> Command | None:
        """Return the PAUSE/RESUME to forward for the customer's pause flag, if any."""
        if pause_requested and not self.paused:
            self.paused, self._resume_sent_at, self._daemon_paused_since_pause = True, None, False
            return Command.PAUSE
        if not pause_requested and self.paused:
            self.paused, self._resume_sent_at = False, self._clock()
            return Command.RESUME
        return None

    def is_self_pause(self, daemon_status: object, *, pause_requested: bool) -> bool:
        """True when a "paused" status cannot be explained by the runner's own commands."""
        if daemon_status != "paused" or pause_requested or self.paused:
            return False
        if self._resume_sent_at is not None and self._clock() - self._resume_sent_at < _RESUME_ACK_SECONDS:
            return False
        return True


# Daemons this process launched and has not yet stopped. The poll loop's `finally` stops its own
# daemon; the exit hook covers runner threads that the interpreter abandons at shutdown (daemon
# threads never reach their `finally`), so a gateway exit cannot orphan a native daemon.
_LIVE_DAEMON_PIDS: set[int] = set()
_LAUNCHED_DAEMON_PIDS: deque[int] = deque(maxlen=256)
_LIVE_DAEMON_LOCK = threading.Lock()


def _track_daemon_pid(pid: int | None) -> None:
    if isinstance(pid, int) and pid > 0:
        with _LIVE_DAEMON_LOCK:
            _LIVE_DAEMON_PIDS.add(pid)
            _LAUNCHED_DAEMON_PIDS.append(pid)


def _launched_daemon_pids() -> tuple[int, ...]:
    """Pids of the most recent daemons this process launched, oldest first."""
    with _LIVE_DAEMON_LOCK:
        return tuple(_LAUNCHED_DAEMON_PIDS)


def _live_daemon_pids() -> frozenset[int]:
    """Pids of daemons launched by this process that the runner has not stopped yet."""
    with _LIVE_DAEMON_LOCK:
        return frozenset(_LIVE_DAEMON_PIDS)


@atexit.register
def _stop_abandoned_daemons() -> None:
    for pid in _live_daemon_pids():
        _stop_daemon_pid(pid, fast=True)


def _reap_if_child(pid: int) -> bool:
    """Reap `pid` if it is an exited child of this process; True when it is gone."""
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return reaped == pid


def _stop_daemon_pid(pid: int | None, *, fast: bool) -> None:
    if not isinstance(pid, int) or pid <= 0:
        return
    with _LIVE_DAEMON_LOCK:
        _LIVE_DAEMON_PIDS.discard(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + (0.3 if fast else 1.5)
    while time.monotonic() < deadline:
        if _reap_if_child(pid):
            return
        try:
            os.kill(pid, 0)
        except OSError:
            return
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return
    _reap_if_child(pid)
