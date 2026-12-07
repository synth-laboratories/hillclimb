"""Session-local Streamable HTTP MCP transport for Hillclimb's operator tools."""

from __future__ import annotations

import hmac
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from .mcp_bridge import TuiMcpBridge

__all__ = ["OperatorMcpServer"]

_MAX_REQUEST_BYTES = 4 * 1024 * 1024
_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26")


class OperatorMcpServer:
    """Serve the existing UI-owned bridge to one authenticated agent runtime."""

    def __init__(self, bridge: TuiMcpBridge) -> None:
        self.token = secrets.token_urlsafe(32)
        expected = f"Bearer {self.token}".encode()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, _format: str, *_args: object) -> None:
                return

            def _check(self) -> bool:
                if self.path != "/mcp":
                    self.send_error(404)
                    return False
                if not hmac.compare_digest(
                    (self.headers.get("Authorization") or "").encode(), expected
                ):
                    self.send_error(401)
                    return False
                return True

            def do_GET(self) -> None:
                if self._check():
                    self.send_error(405)

            def do_POST(self) -> None:
                if not self._check():
                    return
                length = self.headers.get("Content-Length", "")
                if not length.isascii() or not length.isdecimal() or len(length) > 8:
                    self.send_error(411)
                    return
                count = int(length)
                if not 0 < count <= _MAX_REQUEST_BYTES:
                    self.send_error(413)
                    return
                self.connection.settimeout(30)
                try:
                    request = json.loads(self.rfile.read(count))
                except (ValueError, OSError):
                    self.send_error(400)
                    return
                if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                    self.send_error(400)
                    return
                if "id" not in request:
                    self.send_response(202)
                    self.end_headers()
                    return
                method = request.get("method")
                params = request.get("params")
                params = params if isinstance(params, dict) else {}
                if method == "ping":
                    response = {"jsonrpc": "2.0", "id": request["id"], "result": {}}
                elif method == "tools/call" and params.get("name") == "harness_exec":
                    response = {
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "error": {
                            "code": -32602,
                            "message": "Use the native Codex command tool",
                        },
                    }
                else:
                    response = bridge.handle_jsonrpc(request)
                if method == "initialize":
                    version = params.get("protocolVersion")
                    response["result"]["protocolVersion"] = (
                        version if version in _PROTOCOLS else _PROTOCOLS[0]
                    )
                if method == "tools/list":
                    response["result"]["tools"] = [
                        tool
                        for tool in response["result"]["tools"]
                        if tool["name"] != "harness_exec"
                    ]
                payload = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    # An interrupted native turn can close its HTTP request before the reply.
                    self.close_connection = True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/mcp"
        self._thread = Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="hillclimb-operator-mcp",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
