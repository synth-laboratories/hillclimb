"""Streamable HTTP transport bridge for host-side `--agent-slot` MCP servers."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Optional

from .agent_slot import AgentSlotMcpServer
from .slot_board import decode_slot_token

__all__ = [
    "AgentSlotHttpBridge",
    "MAX_SLOT_HTTP_BODY_BYTES",
    "SLOT_MCP_HEALTH_PATH",
    "SLOT_MCP_HTTP_PATH",
]

SLOT_MCP_HTTP_PATH = "/mcp/slot"
SLOT_MCP_HEALTH_PATH = "/healthz"
MAX_SLOT_HTTP_BODY_BYTES = 2 * 1024 * 1024


class _SlotServerEntry:
    __slots__ = ("lock", "role", "server")

    def __init__(self, server: AgentSlotMcpServer, role: str) -> None:
        self.server = server
        self.role = role
        self.lock = threading.Lock()


class _SlotThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        bridge: AgentSlotHttpBridge,
    ) -> None:
        self.bridge = bridge
        super().__init__(server_address, handler_cls)


def _extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


class _AgentSlotHttpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _SlotThreadingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == SLOT_MCP_HEALTH_PATH:
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != SLOT_MCP_HTTP_PATH:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return

        token = _extract_bearer_token(self.headers.get("Authorization"))
        if not token:
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return

        entry = self.server.bridge._get_or_create_server(token)
        if entry is None:
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "length_required"})
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if content_length < 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if content_length > self.server.bridge._max_body_bytes:
            self.close_connection = True
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "payload_too_large"})
            return

        raw_body = self.rfile.read(content_length)
        try:
            decoded = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
            )
            return

        with entry.lock:
            resp = entry.server.handle_message(decoded)
        if resp is None:
            self._send_empty(HTTPStatus.ACCEPTED)
            return
        self._send_json(HTTPStatus.OK, resp)


class AgentSlotHttpBridge:
    """Host-side Streamable HTTP bridge exposing `AgentSlotMcpServer` to isolated sandboxes."""

    def __init__(
        self,
        *,
        bind_host: str = "127.0.0.1",
        port: int = 0,
        secret: Optional[bytes] = None,
        max_body_bytes: int = MAX_SLOT_HTTP_BODY_BYTES,
    ) -> None:
        self._bind_host = (bind_host or "127.0.0.1").strip()
        self._requested_port = int(port)
        self._secret = secret
        self._max_body_bytes = max(1024, int(max_body_bytes))
        self._state_lock = threading.Lock()
        self._servers: dict[tuple[str, str], _SlotServerEntry] = {}
        self._httpd: Optional[_SlotThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background `ThreadingHTTPServer` if not already running."""
        with self._state_lock:
            if self._httpd is not None:
                return
            httpd = _SlotThreadingHTTPServer(
                (self._bind_host, self._requested_port),
                _AgentSlotHttpHandler,
                self,
            )
            thread = threading.Thread(
                target=httpd.serve_forever,
                name=f"hillclimb-slot-http-{httpd.server_address[1]}",
                daemon=True,
            )
            self._httpd = httpd
            self._thread = thread
            thread.start()

    def close(self) -> None:
        """Shut down the HTTP server and close all cached slot MCP servers."""
        with self._state_lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
            entries = list(self._servers.values())
            self._servers.clear()

        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        for entry in entries:
            with entry.lock:
                entry.server.close()

    def __enter__(self) -> AgentSlotHttpBridge:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    @property
    def port(self) -> int:
        with self._state_lock:
            if self._httpd is None:
                raise RuntimeError("AgentSlotHttpBridge is not started")
            return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self._bind_host in ("0.0.0.0", "::", "") else self._bind_host
        return self.url_for_host(host)

    def url_for_host(self, host: str) -> str:
        clean_host = host.strip()
        if not clean_host or "\n" in clean_host or "\r" in clean_host or "/" in clean_host:
            raise ValueError(f"Invalid bridge host: {host!r}")
        return f"http://{clean_host}:{self.port}{SLOT_MCP_HTTP_PATH}"

    def _get_or_create_server(self, token: str) -> Optional[_SlotServerEntry]:
        try:
            claims = decode_slot_token(token, secret=self._secret)
        except ValueError:
            return None
        manifest_key = str(Path(claims.manifest_path).resolve())
        cache_key = (manifest_key, claims.slot_tag)
        norm_role = claims.role.strip().lower().lstrip("@")
        with self._state_lock:
            existing = self._servers.get(cache_key)
            if existing is not None:
                return existing if existing.role == norm_role else None
            try:
                server = AgentSlotMcpServer(slot_token=token, secret=self._secret)
            except (ValueError, OSError, json.JSONDecodeError):
                return None
            entry = _SlotServerEntry(server=server, role=norm_role)
            self._servers[cache_key] = entry
            return entry
