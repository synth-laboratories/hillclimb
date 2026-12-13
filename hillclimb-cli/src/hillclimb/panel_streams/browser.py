from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import socket
import subprocess
import webbrowser
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import BoundedSemaphore, Lock, Thread
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .client import PanelStreamClient, PanelStreamClientError
from .contracts import EventKind, StreamError
from .projection import (
    PanelDefinition,
    PanelProjection,
    TemperPanelReading,
    source_health,
    temper_context,
)

__all__ = [
    "create_browser_server",
    "export_browser",
    "open_browser_url",
    "serve_browser",
]

_MAX_CONNECTIONS = 16
_MAX_WINDOW_EVENTS = 256
_LOOPBACK = "127.0.0.1"
_ASSETS = files("hillclimb.panel_streams")


def export_browser(client: PanelStreamClient, panel_id: str, output: Path) -> None:
    """Write a self-contained browser capture of a stream panel (SYN-6236)."""
    output.write_text(_document(_read_panel(client, panel_id), live=False), encoding="utf-8")


def serve_browser(
    client: PanelStreamClient,
    panel_id: str,
    *,
    destination: str = "browser",
    rex_client: str | None = None,
    port: int = 0,
) -> None:
    """Keep a read-only loopback canvas running in the foreground (SYN-6236)."""
    server, url = create_browser_server(client, panel_id, port=port)
    with server:
        worker = Thread(target=server.serve_forever, name="hillclimb-stream-browser")
        worker.start()
        try:
            open_browser_url(url, destination, rex_client)
            print(url, flush=True)
            worker.join()
        except KeyboardInterrupt:
            return
        finally:
            server.shutdown()
            worker.join()


def create_browser_server(
    client: PanelStreamClient,
    panel_id: str,
    *,
    port: int = 0,
) -> tuple[ThreadingHTTPServer, str]:
    """Bind a local panel server and return its caller-owned handle and URL."""
    panel, snapshot = _get_snapshot(client, panel_id)
    current = _project(panel, snapshot)
    lock = Lock()
    route = f"/{secrets.token_urlsafe(24)}/"

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def do_GET(self) -> None:
            if not _loopback_host(self.headers.get("Host", "")):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            path, _, query = self.path.partition("?")
            if path == route:
                with lock:
                    document = _document(current, live=True)
                self._reply(HTTPStatus.OK, "text/html; charset=utf-8", document)
                return
            if path == f"{route}snapshot":
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                try:
                    parameters = parse_qs(query, max_num_fields=4)
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                self._snapshot(parameters)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def _snapshot(self, query: dict[str, list[str]]) -> None:
            nonlocal panel, snapshot, current
            try:
                with lock:
                    next_panel, next_snapshot = _refresh(client, panel, snapshot)
                    cursor = next_snapshot["cursor"]
                    revision = next_panel["revision"]
                    if cursor != current["cursor"] or revision != current["revision"]:
                        current = _project(next_panel, next_snapshot)
                    panel, snapshot = next_panel, next_snapshot
                    if query == {"cursor": [str(cursor)], "revision": [str(revision)]}:
                        body = None
                    else:
                        body = json.dumps(current, allow_nan=False)
            except (PanelStreamClientError, StreamError) as exc:
                message = str(exc)
            except (KeyError, TypeError, ValueError):
                message = "Panel stream returned an invalid snapshot"
            else:
                if body is None:
                    self._reply(HTTPStatus.NO_CONTENT, "application/json", "")
                else:
                    self._reply(HTTPStatus.OK, "application/json", body)
                return
            self._reply(HTTPStatus.BAD_GATEWAY, "application/json", json.dumps({"error": message}))

        def _reply(self, status: HTTPStatus, content_type: str, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Type", content_type)
            if status != HTTPStatus.NO_CONTENT:
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            # The URL path grants read access; it must stay out of HTTP access logs.
            return

    server = _BrowserServer((_LOOPBACK, port), Handler)
    return server, f"http://{_LOOPBACK}:{server.server_port}{route}"


class _BrowserServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> None:
        self.connections = BoundedSemaphore(_MAX_CONNECTIONS)
        super().__init__(address, handler)

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except RuntimeError:
            self.connections.release()
            raise

    def process_request_thread(
        self, request: socket.socket, client_address: tuple[str, int]
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()


def _loopback_host(value: str) -> bool:
    try:
        parsed = urlsplit(f"//{value}")
        port = parsed.port
    except ValueError:
        return False
    if parsed.hostname not in {_LOOPBACK, "localhost", "::1"}:
        return False
    if parsed.username is not None or parsed.path or parsed.query or parsed.fragment:
        return False
    return port is None or port > 0


def open_browser_url(url: str, destination: str, rex_client: str | None = None) -> None:
    """Open a panel with the chosen browser integration."""
    if destination not in {"browser", "rex", "url"}:
        raise ValueError(f"unknown panel browser destination {destination!r}")
    if rex_client is not None and destination != "rex":
        raise ValueError("a Rex client requires the Rex destination")
    if destination == "url":
        return
    if destination == "browser":
        if not webbrowser.open(url, new=2):
            raise RuntimeError("no browser could open the panel URL; use the URL destination")
        return

    help_text = _rex_command(["open", "--help"], operation="inspect open capability")
    if re.search(r"(?m)^\s+rex open(?:\s|$)", help_text):
        open_command = _rex_forwarding_command(help_text, url, rex_client)
        if open_command is not None:
            _rex_command(open_command, operation="open the panel URL")
            return
    _open_rex_local(url, rex_client)


def _rex_forwarding_command(help_text: str, url: str, rex_client: str | None) -> list[str] | None:
    if not re.search(r"\b(forward(?:s|ed|ing)?|tunnel(?:s|ed|ing)?)\b", help_text, re.IGNORECASE):
        return None
    if rex_client is None:
        return ["open", url]
    command_options, _, global_options = help_text.partition("Global options:")
    if re.search(r"(?m)^\s*(?:-C,\s*)?--client(?:[=\s]|$)", global_options):
        return ["--client", rex_client, "open", url]
    if re.search(r"(?m)^\s*(?:-C,\s*)?--client(?:[=\s]|$)", command_options):
        return ["open", "--client", rex_client, url]
    return None


def _open_rex_local(url: str, rex_client: str | None) -> None:
    identity = _rex_object(["whoami", "--json"], operation="identify the running server")
    selection = ["-C", rex_client] if rex_client is not None else []
    target = _rex_object(
        [*selection, "client", "inspect", "--json"], operation="identify the selected client"
    )
    client = target.get("client")
    if not isinstance(client, dict) or not isinstance(client.get("client_id"), str):
        raise TypeError("Rex client inspection returned no client identity")
    local = (
        isinstance(identity.get("endpoint"), str)
        and urlsplit(identity["endpoint"]).scheme == "unix"
        and _is_local_rex_peer(identity.get("principal"))
        and _is_local_rex_peer(client.get("principal"))
        and client.get("connection_state") == "connected"
    )
    if not local:
        raise RuntimeError(
            "This Rex version cannot forward the panel automatically to the selected client. "
            "Use the URL destination, then run rex -S HOST forward open URL on the browser host."
        )
    actions = target.get("actions")
    if not isinstance(actions, list) or not any(
        isinstance(action, dict) and action.get("name") == "client.url.open" for action in actions
    ):
        raise RuntimeError("The selected Rex client does not expose client.url.open")
    _rex_command(
        ["-C", client["client_id"], "do", "client.url.open", "--args", json.dumps({"url": url})],
        operation="open the panel URL on the local client",
    )


def _is_local_rex_peer(principal: object) -> bool:
    return (
        isinstance(principal, dict)
        and principal.get("kind") == "peer"
        and principal.get("transport") == "unix"
    )


def _rex_object(arguments: list[str], *, operation: str) -> dict:
    try:
        result = json.loads(_rex_command(arguments, operation=operation))
    except ValueError as exc:
        raise RuntimeError(f"Rex could not {operation}: invalid JSON response") from exc
    if not isinstance(result, dict):
        raise TypeError(f"Rex could not {operation}: expected a JSON object")
    return result


def _rex_command(arguments: list[str], *, operation: str) -> str:
    argv = ["rex", "--autostart=false", *arguments]
    try:
        result = subprocess.run(argv, check=True, timeout=15, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Rex CLI is unavailable") from exc
    except subprocess.CalledProcessError as exc:
        diagnostic = (exc.stderr or "").lower()
        if "remote control" in diagnostic and any(
            word in diagnostic for word in ("disabled", "denied", "enable", "allow")
        ):
            raise RuntimeError(
                "Enable Remote Control in Rex under Settings → General → Client Info."
            ) from exc
        raise RuntimeError(f"Rex could not {operation} (exit {exc.returncode})") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Rex could not {operation}: request timed out") from exc
    return result.stdout


def _read_panel(client: PanelStreamClient, panel_id: str) -> dict[str, object]:
    panel, snapshot = _get_snapshot(client, panel_id)
    return _project(panel, snapshot)


def _get_snapshot(client: PanelStreamClient, panel_id: str) -> tuple[dict, dict]:
    panel = client.get_panel(panel_id)
    definition = PanelDefinition.from_payload(panel)
    return panel, client.snapshot(definition.stream_ids)


def _refresh(client: PanelStreamClient, panel: dict, snapshot: dict) -> tuple[dict, dict]:
    definition = PanelDefinition.from_payload(panel)
    latest = client.get_panel(definition.panel_id)
    if latest["revision"] != definition.revision:
        new_definition = PanelDefinition.from_payload(latest)
        return latest, client.snapshot(new_definition.stream_ids)
    try:
        next_page = client.events(definition.stream_ids, after=snapshot["cursor"])
    except PanelStreamClientError as exc:
        if exc.code != "snapshot_required":
            raise
        return latest, client.snapshot(definition.stream_ids)
    if next_page["has_more"]:
        return latest, client.snapshot(definition.stream_ids)
    events = snapshot["events"] + next_page["events"]
    return latest, {
        "events": events[-_MAX_WINDOW_EVENTS:],
        "truncated": snapshot["truncated"] or len(events) > _MAX_WINDOW_EVENTS,
        "cursor": next_page["cursor"],
    }


def _project(panel: dict, snapshot: dict) -> dict[str, object]:
    definition = PanelDefinition.from_payload(panel)
    projection = PanelProjection.from_payloads(panel, snapshot)
    return {
        "panel_id": definition.panel_id,
        "title": definition.title,
        "revision": definition.revision,
        "columns": definition.columns,
        "views": definition.views,
        "cursor": projection.cursor,
        "truncated": projection.truncated,
        "events": _chart_events(projection.events),
        "sources": _source_summaries(projection.events),
        "rows": [
            {
                "key": row.key,
                "kind": row.kind,
                "stream_id": row.stream_id,
                "row_id": row.row_id,
                "cursor": row.cursor,
                "fields": row.fields,
            }
            for row in projection.rows
        ],
        "temper_readings": [_temper_reading(reading) for reading in projection.temper_readings],
    }


def _chart_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    result = []
    for event in events:
        kind = event["kind"]
        payload = event["payload"]
        item = {"kind": kind, "stream_id": event["stream_id"], "cursor": event["cursor"]}
        if kind == EventKind.CANDIDATE:
            item["payload"] = {key: payload[key] for key in ("candidate_id", "candidate_revision")}
        elif kind == EventKind.MEASUREMENT:
            item["event_id"] = event["event_id"]
            item["payload"] = {
                key: payload[key]
                for key in (
                    "candidate_id",
                    "cohort",
                    "objective_id",
                    "split",
                    "unit",
                    "measurement_kind",
                    "availability",
                    "value",
                )
                if key in payload
            }
        else:
            continue
        result.append(item)
    return result


def _source_summaries(events: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    sources: dict[str, dict[str, object]] = {}
    for event in events:
        kind = event["kind"]
        payload = event["payload"]
        if kind == EventKind.DERIVED or (
            kind == EventKind.EXTENSION
            and payload["schema_id"]
            in ("hillclimb.temper-status.v1", "hillclimb.gateway-source-binding.v1")
        ):
            continue
        stream_id = event["stream_id"]
        item = sources.setdefault(stream_id, {"stream_id": stream_id})
        if health := source_health(event):
            item["health"] = health["state"]
            continue
        item["observed_at"] = event["observed_at"]
        if kind == EventKind.PHASE:
            item["state"] = payload["state"]
    return list(sources.values())


def _temper_reading(reading: TemperPanelReading) -> dict[str, object]:
    context = temper_context(reading.current)
    value = context.get("value")
    if reading.current["kind"] == EventKind.EXTENSION:
        state = context["state"]
    else:
        state = value.get("phase") if isinstance(value, Mapping) else None
    return {
        "output_stream_id": reading.current["stream_id"],
        "context": {
            key: context[key]
            for key in ("box_id", "box_revision", "source_stream_id", "source_cursor", "error")
            if key in context
        },
        "state": state,
        "output": reading.sample["payload"]["value"] if reading.sample is not None else None,
        "has_output": reading.sample is not None,
    }


def _document(data: Mapping[str, object], *, live: bool) -> str:
    html = _ASSETS.joinpath("browser.html").read_text(encoding="utf-8")
    css = _ASSETS.joinpath("browser.css").read_text(encoding="utf-8")
    script = _ASSETS.joinpath("browser.js").read_text(encoding="utf-8")
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    connection = "'self'" if live else "'none'"
    policy = (
        "default-src 'none'; "
        f"script-src 'sha256-{digest}'; style-src 'unsafe-inline'; connect-src {connection}; "
        "base-uri 'none'; form-action 'none'"
    )
    payload = json.dumps(dict(data, live=live), ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    return (
        html.replace("{{POLICY}}", policy)
        .replace("{{STYLE}}", css)
        .replace("{{SCRIPT}}", script)
        .replace("{{PAYLOAD}}", payload)
    )
