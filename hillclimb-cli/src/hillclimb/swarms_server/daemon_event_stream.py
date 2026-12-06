"""Event-driven UDS SSE stream listener for supervising `hillclimb-daemon` without tight SQLite polling."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Literal, Optional

from ..client import Client, Event, HillclimbError, Run

__all__ = ["DaemonEventStream", "StreamMessage"]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_FALLBACK_INITIAL_SECONDS = 0.10
_DEFAULT_FALLBACK_MAX_SECONDS = 0.50


@dataclass(frozen=True, slots=True)
class StreamMessage:
    """One wakeup frame delivered from the daemon's `/v1/events` UDS SSE stream."""

    kind: Literal["event", "heartbeat", "eof"]
    event: Optional[Event] = None
    error: Optional[str] = None


class DaemonEventStream:
    """Background UDS SSE subscriber that wakes the supervisor immediately on daemon events.

    Eliminates tight `20ms` SQLite `event_log` polling while preserving bounded exponential
    backoff if the UDS SSE connection closes before the campaign reaches a terminal state.
    """

    def __init__(
        self,
        run: Run,
        *,
        after_seq: int = 0,
        fallback_initial_seconds: float = _DEFAULT_FALLBACK_INITIAL_SECONDS,
        fallback_max_seconds: float = _DEFAULT_FALLBACK_MAX_SECONDS,
    ) -> None:
        self._run = run
        self._after_seq = max(0, int(after_seq))
        self._fallback_initial = max(0.05, float(fallback_initial_seconds))
        self._fallback_max = max(self._fallback_initial, float(fallback_max_seconds))
        self._fallback_delay = self._fallback_initial
        self._queue: queue.Queue[StreamMessage] = queue.Queue()
        self._stop = threading.Event()
        self._eof = threading.Event()
        self._client: Optional[Client] = None
        self._client_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"hc-sse-{str(run.run_id)[:8]}",
            daemon=True,
        )

    def start(self) -> DaemonEventStream:
        self._thread.start()
        return self

    @property
    def connected(self) -> bool:
        return not self._eof.is_set()

    def next_batch(self, *, timeout: float = 0.25) -> tuple[list[Event], bool]:
        """Block until at least one SSE event/heartbeat arrives or `timeout` elapses.

        Returns `(events, saw_eof)`. When SSE has disconnected (`saw_eof` or `not connected`),
        applies bounded exponential backoff instead of busy-looping.
        """
        events: list[Event] = []
        saw_eof = False
        wait_s = timeout if self.connected else self._fallback_delay
        try:
            first = self._queue.get(timeout=max(0.05, wait_s))
        except queue.Empty:
            if not self.connected:
                self._fallback_delay = min(self._fallback_max, self._fallback_delay * 1.5)
            return events, self._eof.is_set()

        self._handle_message(first, events)
        if first.kind == "eof":
            saw_eof = True

        # Drain any additional immediately queued frames so we batch-process bursts.
        while True:
            try:
                nxt = self._queue.get_nowait()
            except queue.Empty:
                break
            self._handle_message(nxt, events)
            if nxt.kind == "eof":
                saw_eof = True

        if events:
            self._fallback_delay = self._fallback_initial
        return events, saw_eof or self._eof.is_set()

    def _handle_message(self, msg: StreamMessage, out: list[Event]) -> None:
        if msg.kind == "event" and msg.event is not None:
            out.append(msg.event)

    def _reader_loop(self) -> None:
        client = Client(self._run, timeout=None)
        with self._client_lock:
            if self._stop.is_set():
                client.__exit__(None, None, None)
                self._eof.set()
                return
            self._client = client
        try:
            for frame in client.event_frames(after_seq=self._after_seq):
                if self._stop.is_set():
                    break
                if frame is None:
                    self._queue.put(StreamMessage(kind="heartbeat"))
                else:
                    self._queue.put(StreamMessage(kind="event", event=frame))
        except HillclimbError as err:
            if not self._stop.is_set():
                _LOGGER.debug("Daemon SSE stream ended for %s: %s", self._run.run_id, err)
                self._queue.put(StreamMessage(kind="eof", error=str(err)))
        except OSError as err:
            if not self._stop.is_set():
                _LOGGER.debug("Daemon SSE transport closed for %s: %s", self._run.run_id, err)
                self._queue.put(StreamMessage(kind="eof", error=str(err)))
        finally:
            self._eof.set()
            if not self._stop.is_set():
                self._queue.put(StreamMessage(kind="eof"))
            with self._client_lock:
                self._client = None
            try:
                client.__exit__(None, None, None)
            except OSError as close_err:
                _LOGGER.debug("Ignoring SSE client close error for %s: %s", self._run.run_id, close_err)

    def close(self) -> None:
        self._stop.set()
        self._eof.set()
        with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            try:
                client.__exit__(None, None, None)
            except OSError as close_err:
                _LOGGER.debug("Ignoring SSE client shutdown error for %s: %s", self._run.run_id, close_err)
        self._thread.join(timeout=1.0)
