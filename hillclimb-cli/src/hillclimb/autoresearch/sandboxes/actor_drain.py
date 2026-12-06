"""Deliver a wall-time drain notice to one running sandbox actor."""

from __future__ import annotations

import logging
import shlex
import subprocess
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_LOGGER = logging.getLogger(__name__)


FINISH_MESSAGE = "Finish now. Keep your best completed public evaluation and exit. Do not start another evaluation."


class ActorDrain:
    def __init__(
        self,
        *,
        directory: str,
        notice: Callable[[], int | None],
        execute: Callable[[str], tuple[int, str, str]],
        report: Callable[[int, str], None],
    ) -> None:
        self.notice = notice
        self.execute = execute
        self.report = report
        self.inbox = shlex.quote(f"{directory}/wall-drain")
        self.receipt = shlex.quote(f"{directory}/wall-drain-read")
        self.delivered: int | None = None
        self.acknowledged = False

    def timer_preamble(self) -> str:
        """Show the pushed notice and leave a receipt when the worker checks its timer."""
        return (
            f'if IFS= read -r drain_request 2>/dev/null < {self.inbox}; then\n'
            f'  printf "%s\\n" "$drain_request" > {self.receipt}\n'
            f'  printf "%s\\n" {shlex.quote(FINISH_MESSAGE)}\n'
            '  exit 75\n'
            'fi\n'
        )

    def poll(self) -> None:
        if self.delivered is None:
            requested_at = self.notice()
            if requested_at is None:
                return
            code, _, _ = self.execute(
                f"printf '%s\\n' {requested_at:d} {shlex.quote(FINISH_MESSAGE)} "
                f"> {self.inbox}.tmp && mv -f {self.inbox}.tmp {self.inbox}"
            )
            if code != 0:
                return
            self.report(requested_at, "delivered")
            self.delivered = requested_at
        self.collect_receipt()

    def collect_receipt(self) -> None:
        if self.delivered is None or self.acknowledged:
            return
        code, output, _ = self.execute(f"test -f {self.receipt} && head -c 32 {self.receipt}")
        if code == 0 and output.strip() == str(self.delivered):
            self.report(self.delivered, "acknowledged")
            self.acknowledged = True

    @contextmanager
    def watch(self, cancelled: threading.Event | None) -> Iterator[None]:
        """Keep shutdown delivery independent of logs, checkpoint scans, and research polling."""
        stopped = threading.Event()

        def attempt(action: Callable[[], None]) -> None:
            try:
                action()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                _LOGGER.debug("Drain mailbox unavailable", exc_info=True)

        def run() -> None:
            while not stopped.wait(0.5) and not (cancelled is not None and cancelled.is_set()):
                if self.acknowledged:
                    return
                attempt(self.poll)

        thread = threading.Thread(target=run, name="actor-drain", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join(timeout=5)
            # Only collect receipts after exit. Delivery is useful while the actor is running.
            if not thread.is_alive() and not (cancelled is not None and cancelled.is_set()):
                attempt(self.collect_receipt)
