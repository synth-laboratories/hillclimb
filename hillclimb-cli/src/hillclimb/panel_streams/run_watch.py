"""Bounded run publication jobs owned by an operator connection."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from typing import Any

from ..client import HillclimbError
from ..tui_sources import RunSource
from .client import PanelStreamClient
from .configuration import StreamConnection
from .publishers import publish_run

__all__ = ["MAX_RUN_WATCHES", "RunWatchers"]

MAX_RUN_WATCHES = 8
_log = logging.getLogger(__name__)
_PRODUCER = "hillclimb:gateway"


@dataclass(slots=True)
class _Watch:
    stop: Event = field(default_factory=Event)
    worker: Thread | None = None
    failure: str | None = None
    published: int | None = None


class RunWatchers:
    def __init__(
        self, connection: StreamConnection, *, log_failures: bool = False
    ) -> None:
        self._connection = connection
        self._log_failures = log_failures
        self._lock = Lock()
        self._active: dict[str, _Watch] = {}
        self._closed = False

    def watch(
        self,
        stream_id: str,
        open_source: Callable[[], RunSource],
        *,
        include_artifact_content: bool = True,
        source_binding: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                raise ValueError("The run stream publisher is closed.")
            existing = self._active.get(stream_id)
            if (
                existing is not None
                and existing.worker is not None
                and existing.worker.is_alive()
            ):
                return {"stream_id": stream_id, "watching": True, "reused": True}
            self._active = {
                key: watch
                for key, watch in self._active.items()
                if watch.worker is not None and watch.worker.is_alive()
            }
            if len(self._active) >= MAX_RUN_WATCHES:
                raise ValueError(
                    f"At most {MAX_RUN_WATCHES} run stream watchers may be active."
                )
            source = open_source()
            try:
                with PanelStreamClient(
                    self._connection.url,
                    self._connection.token(),
                    timeout=5.0,
                ) as client:
                    receipt = client.register(stream_id, _PRODUCER)
                    if source_binding is not None:
                        client.publish(
                            stream_id,
                            "gateway-source-binding-v1",
                            "extension",
                            {
                                "schema_id": "hillclimb.gateway-source-binding.v1",
                                "data": dict(source_binding),
                            },
                        )
            except (HillclimbError, OSError, ValueError):
                source.close()
                raise
            watch = _Watch()
            watch.worker = Thread(
                target=self._run,
                name="hillclimb-run-stream",
                args=(watch, source, stream_id, include_artifact_content),
            )
            self._active[stream_id] = watch
            watch.worker.start()
            return {"stream_id": stream_id, "watching": True, "registration": receipt}

    def status(self, stream_id: str) -> dict[str, Any]:
        with self._lock:
            watch = self._active.get(stream_id)
            if watch is None or watch.worker is None:
                return {"stream_id": stream_id, "watching": False}
            return {
                "stream_id": stream_id,
                "watching": watch.worker.is_alive(),
                "published": watch.published,
                "error": watch.failure,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            watches = tuple(self._active.values())
        for watch in watches:
            watch.stop.set()
        for watch in watches:
            if watch.worker is not None:
                watch.worker.join()

    def _run(
        self,
        watch: _Watch,
        source: RunSource,
        stream_id: str,
        include_artifact_content: bool,
    ) -> None:
        try:
            with PanelStreamClient(
                self._connection.url,
                self._connection.token(),
                timeout=5.0,
            ) as client:
                published = publish_run(
                    client,
                    source,
                    stream_id=stream_id,
                    producer_id=_PRODUCER,
                    follow=True,
                    include_artifact_content=include_artifact_content,
                    cancel=watch.stop,
                )
            with self._lock:
                watch.published = published
        except (HillclimbError, OSError, ValueError) as error:
            with self._lock:
                watch.failure = str(error)
            if self._log_failures:
                _log.error("Run stream %s stopped: %s", stream_id, type(error).__name__)
        finally:
            source.close()
