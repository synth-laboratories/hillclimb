"""Own browser viewers opened by a Hillclimb operator session."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from threading import Lock, Thread

from .client import PanelStreamClient
from .configuration import StreamConnection

__all__ = ["BrowserPanels"]

_MAX_BROWSER_PANELS = 8


@dataclass(frozen=True, slots=True)
class _BrowserPanel:
    client: PanelStreamClient
    server: ThreadingHTTPServer
    worker: Thread
    url: str

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.worker.join()
        self.client.close()


class BrowserPanels:
    def __init__(self) -> None:
        self._lock = Lock()
        self._panels: dict[str, _BrowserPanel] = {}

    def open(
        self,
        connection: StreamConnection,
        panel_id: str,
        *,
        rex: bool,
        rex_client: str | None,
    ) -> dict[str, object]:
        from .browser import create_browser_server, open_browser_url

        with self._lock:
            panel = self._panels.get(panel_id)
            reused = panel is not None
            if panel is None:
                if len(self._panels) >= _MAX_BROWSER_PANELS:
                    raise ValueError(
                        f"At most {_MAX_BROWSER_PANELS} browser panels can open per session."
                    )
                client = PanelStreamClient(
                    connection.url, connection.token(), timeout=5.0
                )
                try:
                    server, url = create_browser_server(client, panel_id)
                except (OSError, ValueError, RuntimeError):
                    client.close()
                    raise
                worker = Thread(
                    target=server.serve_forever, name="hillclimb-stream-browser"
                )
                worker.start()
                panel = _BrowserPanel(client, server, worker, url)
                self._panels[panel_id] = panel
            try:
                open_browser_url(panel.url, "rex" if rex else "browser", rex_client)
            except (OSError, ValueError, RuntimeError):
                if not reused:
                    del self._panels[panel_id]
                    panel.close()
                raise
            return {
                "panel_id": panel_id,
                "surface": "browser",
                "presentation": "external_browser",
                "launch_via": "rex" if rex else "system_browser",
                "opened": True,
                "reused": reused,
            }

    def close(self) -> None:
        with self._lock:
            panels = tuple(self._panels.values())
            self._panels.clear()
        for panel in panels:
            with suppress(OSError):
                panel.close()
