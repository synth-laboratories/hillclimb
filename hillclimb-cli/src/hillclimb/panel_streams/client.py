"""Synchronous HTTP client for the Hillclimb panel-stream service."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote

import httpx

from ..client import HillclimbError

_MAX_FOLLOW_FRAME_BYTES = 8 * 1024 * 1024


class PanelStreamClientError(HillclimbError):
    """A failed request, including whether a mutation may already have committed."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        in_doubt: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.in_doubt = in_doubt


def _stream_params(stream_ids: Iterable[str]) -> list[tuple[str, str]]:
    if isinstance(stream_ids, str):
        raise TypeError("stream_ids must be an iterable of stream IDs")
    return [("stream_id", stream_id) for stream_id in stream_ids]


class PanelStreamClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("panel stream timeout must be positive and finite")
        self._timeout_seconds = timeout
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        self._http = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            trust_env=False,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    @staticmethod
    def _check_response(response: httpx.Response) -> None:
        if response.is_success:
            return
        request = response.request
        code = None
        # Streaming error responses can be translated by their HTTP status alone.
        if response.is_stream_consumed and response.headers.get(
            "Content-Type", ""
        ).startswith("application/json"):
            try:
                document = response.json()
            except ValueError as exc:
                raise PanelStreamClientError(
                    f"Panel stream {request.method} {request.url.path} returned malformed HTTP {response.status_code}",
                    status_code=response.status_code,
                    in_doubt=request.method in {"POST", "PUT"}
                    and response.status_code >= 500,
                ) from exc
            if (
                isinstance(document, dict)
                and isinstance(error := document.get("error"), dict)
                and isinstance(value := error.get("code"), str)
            ):
                code = value
        raise PanelStreamClientError(
            f"Panel stream {request.method} {request.url.path} returned HTTP {response.status_code}",
            code=code,
            status_code=response.status_code,
            in_doubt=request.method in {"POST", "PUT"} and response.status_code >= 500,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, object] | None = None,
        params: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, json=body, params=params)
        except httpx.RequestError as exc:
            raise PanelStreamClientError(
                f"Panel stream {method} {path} failed: {type(exc).__name__}",
                in_doubt=method in {"POST", "PUT"},
            ) from exc
        self._check_response(response)
        try:
            document = response.json()
        except (ValueError, UnicodeError) as exc:
            raise PanelStreamClientError(
                f"Panel stream {method} {path} returned invalid JSON",
                in_doubt=method in {"POST", "PUT"},
            ) from exc
        if not isinstance(document, dict):
            raise PanelStreamClientError(
                f"Panel stream {method} {path} returned a non-object response",
                in_doubt=method in {"POST", "PUT"},
            )
        return document

    def register(self, stream_id: str, producer_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/streams",
            body={"stream_id": stream_id, "producer_id": producer_id},
        )

    def list_streams(self) -> dict[str, Any]:
        return self._request("GET", "/v1/streams")

    def catalog(self) -> dict[str, Any]:
        return self._request("GET", "/v1/catalog")

    def publish(
        self, stream_id: str, event_id: str, kind: str, payload: Mapping[str, object]
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/events",
            body={
                "stream_id": stream_id,
                "event_id": event_id,
                "kind": kind,
                "payload": dict(payload),
            },
        )

    def snapshot(
        self, stream_ids: Iterable[str] = (), *, at: int | None = None
    ) -> dict[str, Any]:
        params = _stream_params(stream_ids)
        if at is not None:
            params.append(("at", str(at)))
        return self._request("GET", "/v1/snapshot", params=params)

    def events(
        self,
        stream_ids: Iterable[str] = (),
        *,
        after: int = 0,
        limit: int | None = None,
    ) -> dict[str, Any]:
        params = [("after", str(after)), *_stream_params(stream_ids)]
        if limit is not None:
            params.append(("limit", str(limit)))
        return self._request("GET", "/v1/events", params=params)

    def follow(
        self, stream_ids: Iterable[str] = (), *, after: int = 0
    ) -> Iterator[dict[str, Any]]:
        params = [("after", str(after)), *_stream_params(stream_ids)]
        try:
            with self._http.stream(
                "GET",
                "/v1/follow",
                params=params,
                headers={"Accept": "text/event-stream"},
                timeout=httpx.Timeout(
                    self._timeout_seconds, read=max(15.0, self._timeout_seconds)
                ),
            ) as response:
                self._check_response(response)
                if (
                    response.headers.get("Content-Type", "").split(";", 1)[0]
                    != "text/event-stream"
                ):
                    raise PanelStreamClientError(
                        "Panel stream follow did not return text/event-stream"
                    )
                yield from _follow_pages(response.iter_lines())
        except httpx.RequestError as exc:
            raise PanelStreamClientError(
                f"Panel stream follow failed: {type(exc).__name__}"
            ) from exc

    def get_panel(
        self, panel_id: str, *, revision: int | None = None
    ) -> dict[str, Any]:
        params = [("revision", str(revision))] if revision is not None else None
        return self._request(
            "GET", f"/v1/panels/{quote(panel_id, safe='')}", params=params
        )

    def preview_panel(
        self, panel_id: str, definition: Mapping[str, object], *, expected_revision: int
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/v1/panels/{quote(panel_id, safe='')}/preview",
            body={
                "expected_revision": expected_revision,
                "definition": dict(definition),
            },
        )

    def put_panel(
        self,
        panel_id: str,
        definition: Mapping[str, object],
        *,
        expected_revision: int,
        definition_digest: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, object] = {
            "expected_revision": expected_revision,
            "definition": dict(definition),
        }
        if definition_digest is not None:
            body["definition_digest"] = definition_digest
        return self._request("PUT", f"/v1/panels/{quote(panel_id, safe='')}", body=body)


def _follow_pages(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Decode the service's SSE page and error frames."""
    event = "message"
    body: list[str] = []
    frame_bytes = 0
    for line in lines:
        if not line:
            if body:
                yield _decode_follow_event(event, body)
            event, body, frame_bytes = "message", [], 0
            continue
        frame_bytes += len(line.encode("utf-8")) + 1
        if frame_bytes > _MAX_FOLLOW_FRAME_BYTES:
            raise PanelStreamClientError(
                "Panel stream follow frame exceeds the byte limit"
            )
        field, _, value = line.partition(":")
        if field == "event":
            event = value.removeprefix(" ")
        elif field == "data":
            body.append(value.removeprefix(" "))
    if body:
        raise PanelStreamClientError(
            "Panel stream follow disconnected partway through a page"
        )


def _decode_follow_event(event: str, body: list[str]) -> dict[str, Any]:
    try:
        document = json.loads("\n".join(body))
    except (ValueError, RecursionError) as exc:
        raise PanelStreamClientError(
            "Panel stream follow returned invalid JSON"
        ) from exc
    if not isinstance(document, dict):
        raise PanelStreamClientError(
            "Panel stream follow returned a non-object response"
        )
    if event in {"snapshot-required", "error"}:
        error = document.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, str):
            code = None
        raise PanelStreamClientError(
            f"Panel stream follow returned {code or event}", code=code
        )
    if event != "events":
        raise PanelStreamClientError(f"Unexpected panel stream event {event!r}")
    return document
