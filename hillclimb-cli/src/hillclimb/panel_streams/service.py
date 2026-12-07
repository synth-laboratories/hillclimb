from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import socket
import sqlite3
import threading
import time
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .contracts import StreamError, event_catalog
from .store import (
    DEFAULT_MAXIMUM_JOURNAL_BYTES,
    MAX_PAGE_EVENTS,
    MAX_STREAM_SCOPES,
    StreamStore,
    validate_identifier,
)

__all__ = ["create_server", "serve"]

_LOG = logging.getLogger(__name__)
_MAX_BODY_BYTES = 128 * 1024
_MAX_FOLLOW_LAG = 1_000
_MAX_CONNECTIONS = 64
_MAX_FOLLOW_CONNECTIONS = 32
_POLL_SECONDS = 0.25
_HEARTBEAT_SECONDS = 5
_SOCKET_TIMEOUT_SECONDS = 5

_ERROR_STATUSES = {
    "unauthorized": HTTPStatus.UNAUTHORIZED,
    "forbidden": HTTPStatus.FORBIDDEN,
    "unknown_stream": HTTPStatus.NOT_FOUND,
    "panel_not_found": HTTPStatus.NOT_FOUND,
    "not_found": HTTPStatus.NOT_FOUND,
    "snapshot_required": HTTPStatus.CONFLICT,
    "stream_conflict": HTTPStatus.CONFLICT,
    "event_conflict": HTTPStatus.CONFLICT,
    "revision_conflict": HTTPStatus.CONFLICT,
    "preview_mismatch": HTTPStatus.CONFLICT,
    "body_too_large": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "event_too_large": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "storage_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
    "journal_capacity_exceeded": HTTPStatus.SERVICE_UNAVAILABLE,
    "too_many_followers": HTTPStatus.SERVICE_UNAVAILABLE,
}
_STORAGE_ERROR = StreamError(
    "storage_unavailable", "The stream store could not complete the operation."
)


def create_server(
    db_path: str | Path,
    host: str,
    port: int,
    token: str,
    *,
    producer_tokens: Mapping[str, str] | None = None,
    maximum_journal_bytes: int = DEFAULT_MAXIMUM_JOURNAL_BYTES,
) -> _StreamServer:
    """Create a loopback-only authenticated stream service for SYN-6231."""
    address = "127.0.0.1" if host == "localhost" else host
    try:
        ip = ipaddress.ip_address(address)
    except ValueError as exc:
        raise StreamError(
            "invalid_host", "The stream service requires a loopback address."
        ) from exc
    if not ip.is_loopback:
        raise StreamError("invalid_host", "The stream service requires a loopback address.")

    owner_token = _token_bytes(token)
    identities = {
        validate_identifier(producer, "producer_id"): _token_bytes(secret)
        for producer, secret in (producer_tokens or {}).items()
    }
    if len(set(identities.values()) | {owner_token}) != len(identities) + 1:
        raise StreamError("invalid_token", "Owner and producer tokens must be distinct.")
    server_type = _IPv6StreamServer if ip.version == 6 else _StreamServer
    store = StreamStore(db_path, maximum_journal_bytes=maximum_journal_bytes)
    return server_type((address, port), store, owner_token, identities)


def serve(
    db_path: str | Path,
    host: str,
    port: int,
    token: str,
    *,
    producer_tokens: Mapping[str, str] | None = None,
    maximum_journal_bytes: int = DEFAULT_MAXIMUM_JOURNAL_BYTES,
) -> None:
    """Run the stream service until it is interrupted."""
    with create_server(
        db_path,
        host,
        port,
        token,
        producer_tokens=producer_tokens,
        maximum_journal_bytes=maximum_journal_bytes,
    ) as server:
        server.serve_forever()


class _StreamServer(ThreadingHTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        store: StreamStore,
        owner_token: bytes,
        producer_tokens: Mapping[str, bytes],
    ) -> None:
        self.store = store
        self.owner_token = owner_token
        self.producer_tokens = producer_tokens
        self.stopping = threading.Event()
        self.connections = threading.BoundedSemaphore(_MAX_CONNECTIONS)
        self.followers = threading.BoundedSemaphore(_MAX_FOLLOW_CONNECTIONS)
        super().__init__(address, _StreamHandler)

    def shutdown(self) -> None:
        self.stopping.set()
        super().shutdown()

    def server_close(self) -> None:
        self.stopping.set()
        super().server_close()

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


class _IPv6StreamServer(_StreamServer):
    address_family = socket.AF_INET6


class _StreamHandler(BaseHTTPRequestHandler):
    server: _StreamServer  # type: ignore[assignment]
    timeout = _SOCKET_TIMEOUT_SECONDS

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def log_message(self, format: str, *args: Any) -> None:
        _LOG.debug("Panel stream request from %s: " + format, self.client_address[0], *args)

    def _dispatch(self, method: str) -> None:
        try:
            try:
                self._route(method, self._authenticate())
            except StreamError as exc:
                if getattr(self, "_sse_open", False):
                    self._write_failure_event(exc)
                else:
                    self._write_json(
                        _ERROR_STATUSES.get(exc.code, HTTPStatus.BAD_REQUEST), _error_body(exc)
                    )
            except sqlite3.Error:
                _LOG.exception("Panel stream storage operation failed")
                if getattr(self, "_sse_open", False):
                    self._write_failure_event(_STORAGE_ERROR)
                else:
                    self._write_json(HTTPStatus.SERVICE_UNAVAILABLE, _error_body(_STORAGE_ERROR))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True

    def _route(self, method: str, actor: str | None) -> None:
        try:
            target = urlsplit(self.path)
            query = parse_qs(
                target.query, keep_blank_values=True, max_num_fields=MAX_STREAM_SCOPES + 2
            )
        except ValueError as exc:
            raise StreamError("invalid_query", "Malformed or excessive query parameters.") from exc

        store = self.server.store
        path = target.path
        scopes = query.get("stream_id", [])
        if method == "GET" and path == "/v1/catalog":
            _allow_query(query)
            self._write_json(HTTPStatus.OK, event_catalog())
            return
        if method == "GET" and path == "/v1/streams":
            _allow_query(query)
            self._write_json(HTTPStatus.OK, {"streams": store.list_streams(actor=actor)})
            return
        if method == "POST" and path == "/v1/streams":
            _allow_query(query)
            body = self._read_json()
            _require_fields(body, {"stream_id", "producer_id"})
            result = store.register(body["stream_id"], body["producer_id"], actor=actor)
            self._write_json(HTTPStatus.OK, result)
            return
        if method == "GET" and path.startswith("/v1/streams/"):
            _allow_query(query)
            result = store.describe(unquote(path.removeprefix("/v1/streams/")), actor=actor)
            self._write_json(HTTPStatus.OK, result)
            return
        if method == "POST" and path == "/v1/events":
            _allow_query(query)
            result = store.publish(self._read_json(), actor=actor)
            self._write_json(HTTPStatus.OK, result)
            return
        if method == "GET" and path == "/v1/snapshot":
            _allow_query(query, "stream_id", "at")
            at = _integer(query, "at", None)
            self._write_json(HTTPStatus.OK, store.snapshot(scopes, actor=actor, at=at))
            return
        if method == "GET" and path == "/v1/events":
            _allow_query(query, "after", "stream_id", "limit")
            after = _integer(query, "after", 0)
            limit = _integer(query, "limit", MAX_PAGE_EVENTS)
            assert after is not None
            assert limit is not None
            self._write_json(
                HTTPStatus.OK, store.events_after(after, scopes, actor=actor, limit=limit)
            )
            return
        if method == "GET" and path == "/v1/follow":
            _allow_query(query, "after", "stream_id")
            last_event_id = self.headers.get("Last-Event-ID")
            resume_query = {"after": [last_event_id]} if last_event_id else query
            after = _integer(resume_query, "after", 0)
            assert after is not None
            self._follow(after, scopes, actor=actor)
            return
        if path.startswith("/v1/panels/"):
            if actor is not None:
                raise StreamError("forbidden", "A producer token does not grant panel access.")
            panel_path = path.removeprefix("/v1/panels/")
            panel_id = unquote(panel_path)
            if method == "POST" and panel_path.endswith("/preview"):
                _allow_query(query)
                panel_id = unquote(panel_path.removesuffix("/preview"))
                body = self._read_json()
                _require_fields(body, {"expected_revision", "definition"})
                result = store.preview_panel(
                    panel_id,
                    expected_revision=body["expected_revision"],
                    definition=body["definition"],
                )
                self._write_json(HTTPStatus.OK, result)
                return
            if method == "GET":
                _allow_query(query, "revision")
                revision = _integer(query, "revision", None)
                self._write_json(HTTPStatus.OK, store.get_panel(panel_id, revision=revision))
                return
            if method == "PUT":
                _allow_query(query)
                body = self._read_json()
                _require_fields(
                    body, {"expected_revision", "definition"}, optional={"definition_digest"}
                )
                if "definition_digest" in body and not isinstance(body["definition_digest"], str):
                    raise StreamError("invalid_body", "definition_digest must be a string.")
                result = store.put_panel(
                    panel_id,
                    expected_revision=body["expected_revision"],
                    definition=body["definition"],
                    definition_digest=body.get("definition_digest"),
                )
                self._write_json(HTTPStatus.OK, result)
                return
        raise StreamError("not_found", "The requested stream service route does not exist.")

    def _authenticate(self) -> str | None:
        values = self.headers.get_all("Authorization", [])
        if len(values) == 1 and values[0].startswith("Bearer "):
            supplied = values[0][7:].encode("latin-1")
            if hmac.compare_digest(supplied, self.server.owner_token):
                return None
            for producer, token in self.server.producer_tokens.items():
                if hmac.compare_digest(supplied, token):
                    return producer
        raise StreamError("unauthorized", "A valid bearer token is required.")

    def _follow(self, after: int, scopes: list[str], *, actor: str | None) -> None:
        if not self.server.followers.acquire(blocking=False):
            raise StreamError("too_many_followers", "The service has reached its follower limit.")
        try:
            self._run_follow(after, scopes, actor=actor)
        finally:
            self.server.followers.release()

    def _run_follow(self, after: int, scopes: list[str], *, actor: str | None) -> None:
        store = self.server.store
        try:
            page = store.events_after(after, scopes, actor=actor, max_lag=_MAX_FOLLOW_LAG)
        except StreamError as exc:
            if exc.code == "snapshot_required":
                self._begin_follow()
            raise
        self._begin_follow()
        self.wfile.write(b": connected\n\n")
        heartbeat_at = time.monotonic() + _HEARTBEAT_SECONDS
        # A follower awaits future publications until the peer disconnects or the server stops.
        while not self.server.stopping.is_set():
            cursor = page["cursor"]
            if page["events"]:
                self._write_event("events", page, cursor=cursor)
            if time.monotonic() >= heartbeat_at:
                self.wfile.write(b": heartbeat\n\n")
                heartbeat_at = time.monotonic() + _HEARTBEAT_SECONDS
            if not page["has_more"] and self.server.stopping.wait(_POLL_SECONDS):
                return
            page = store.events_after(cursor, scopes, actor=actor, max_lag=_MAX_FOLLOW_LAG)

    def _begin_follow(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self._sse_open = True

    def _write_event(self, name: str, value: object, *, cursor: int | None = None) -> None:
        event_id = f"id: {cursor}\n" if cursor is not None else ""
        self.wfile.write(f"{event_id}event: {name}\ndata: {_json(value)}\n\n".encode())

    def _write_failure_event(self, exc: StreamError) -> None:
        name = "snapshot-required" if exc.code == "snapshot_required" else "error"
        self._write_event(name, _error_body(exc))

    def _read_json(self) -> dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise StreamError("invalid_body", "Content-Type must be application/json.")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
            raise StreamError("invalid_body", "Exactly one Content-Length is required.")
        length = lengths[0]
        if not length.isascii() or not length.isdecimal() or len(length) > 9:
            raise StreamError("invalid_body", "Invalid Content-Length.")
        length_bytes = int(length)
        if length_bytes > _MAX_BODY_BYTES:
            raise StreamError("body_too_large", "Request body exceeds the service size limit.")
        encoded = self.rfile.read(length_bytes)
        if len(encoded) != length_bytes:
            raise StreamError("invalid_body", "Request body is shorter than Content-Length.")
        try:
            body = json.loads(
                encoded.decode("utf-8"),
                parse_constant=_refuse_json_constant,
                object_pairs_hook=_unique_object,
            )
        except (ValueError, RecursionError) as exc:
            raise StreamError("invalid_body", "Expected a finite UTF-8 JSON object.") from exc
        if not isinstance(body, dict):
            raise StreamError("invalid_body", "Expected a JSON object.")
        return body

    def _write_json(self, status: HTTPStatus, value: object) -> None:
        body = _json(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.wfile.write(body)


def _error_body(error: StreamError) -> dict[str, dict[str, str]]:
    return {"error": {"code": error.code, "message": error.message}}


def _allow_query(query: Mapping[str, list[str]], *keys: str) -> None:
    if query.keys() - set(keys):
        raise StreamError("invalid_query", "The route does not accept a supplied query parameter.")


def _integer(query: Mapping[str, list[str]], key: str, default: int | None) -> int | None:
    values = query.get(key)
    if values is None:
        return default
    value = values[0]
    if len(values) != 1 or not value.isascii() or not value.isdecimal() or len(value) > 19:
        raise StreamError(
            "invalid_query", f"Query parameter {key!r} must be a non-negative integer."
        )
    return int(value)


def _token_bytes(token: str) -> bytes:
    if not isinstance(token, str) or not 1 <= len(token) <= 256:
        raise StreamError(
            "invalid_token", "Bearer tokens must have 1–256 printable ASCII characters."
        )
    if any(not 33 <= ord(character) <= 126 for character in token):
        raise StreamError("invalid_token", "Bearer tokens must use printable ASCII without spaces.")
    return token.encode("ascii")


def _require_fields(
    body: Mapping[str, Any], fields: set[str], *, optional: frozenset[str] | set[str] = frozenset()
) -> None:
    if not fields <= body.keys() <= fields | optional:
        raise StreamError(
            "invalid_body", f"Expected request fields: {', '.join(sorted(fields | optional))}."
        )


def _json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _refuse_json_constant(value: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON property: {key}")
        result[key] = value
    return result
