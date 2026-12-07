"""OpenAI Responses API and Codex wire encoding, SSE streaming, and turn helpers.

Follows SynthStyle:
- Stateless (`store=False`) replay sanitization preserves encrypted reasoning while stripping server-only fields.
- Retries only before any text delta has streamed to avoid duplicate output.
- Zero bare `except:` or `except ...: pass`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
import json
import threading
import time
from typing import Any, Optional, Protocol

import httpx

from ..client import HillclimbError
from .agent_context import ContextBreakdown, measure_context
from .agent_retry import (
    ContextBudgetExceeded,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    RetryNotice,
    TRANSIENT_HTTP_STATUSES,
    TRANSIENT_TRANSPORT_ERRORS,
    emit_status,
    provider_error,
    retry_delay_seconds,
    sleep_with_cancel,
    sse_failure_retry_status,
    transient_error_reason,
)
from .image_attachments import ImageAttachment
from .providers import ProviderRoute

__all__ = [
    "ResponsesStreamOptions",
    "adapt_responses_tools",
    "compact_responses",
    "encode_responses_user_message",
    "extract_responses_text",
    "post_responses_stream",
    "run_responses_turn",
    "sanitize_stateless_output_item",
]


@dataclass(frozen=True, slots=True)
class ResponsesStreamOptions:
    """Configuration for a single Responses API streaming request."""

    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES


class _ResponsesSessionProtocol(Protocol):
    _history: list[dict[str, Any]]
    _last_response_id: Optional[str]
    _response_context_tokens: int
    _usage_lock: threading.Lock

    def _responses_tools(self) -> list[dict[str, Any]]: ...
    def _portable_history(self) -> list[dict[str, Any]]: ...
    def _trim_history(self) -> None: ...
    def _summary_messages(self) -> list[dict[str, str]]: ...
    def _system_prompt(self) -> str: ...
    def _reasoning_fields(self, route: ProviderRoute) -> dict[str, Any]: ...
    def _needs_compaction(self, route: ProviderRoute, context: ContextBreakdown) -> bool: ...
    def _context_tokens(self, context: ContextBreakdown) -> int: ...
    def _compact_turn(
        self,
        user_text: str,
        tool_receipts: list[str],
        *,
        reason: str = "auto",
        before_tokens: Optional[int] = None,
        on_compaction: Optional[Callable[[str, dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[list[dict[str, Any]]]: ...
    def _post_responses_stream(
        self,
        route: ProviderRoute,
        payload: dict[str, Any],
        *,
        on_text_delta: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[str, dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> dict[str, Any]: ...
    def _record_call_usage(
        self,
        route: ProviderRoute,
        body: Mapping[str, Any],
        *,
        elapsed_seconds: float,
        context: ContextBreakdown | None = None,
    ) -> None: ...
    def _execute_tool(
        self,
        tool_name: str,
        raw_args: Any,
        on_tool_call: Optional[Callable[[str, dict[str, Any], bool, str], None]],
        *,
        on_status: Optional[Callable[[str, dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str: ...
    def _remember_response_tool(self, name: str, arguments: Any, output: str) -> str: ...
    def _rollback_pending_history(
        self,
        saved_history: list[dict[str, Any]],
        *,
        saved_last_response_id: Optional[str],
        saved_response_context_tokens: int,
        compacted_in_turn: bool,
        tool_receipts: list[str],
    ) -> None: ...


def sanitize_stateless_output_item(item: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Strip server-only output fields from a Responses item before stateless replay (`store=False`)."""
    item_type = item.get("type")
    if item_type == "reasoning":
        encrypted = item.get("encrypted_content")
        has_encrypted = isinstance(encrypted, str) and bool(encrypted)
        raw_summary = item.get("summary")
        summary: list[Any] = []
        if isinstance(raw_summary, list):
            for part in raw_summary:
                if isinstance(part, Mapping):
                    if part.get("type") == "summary_text" and isinstance(part.get("text"), str):
                        summary.append({"type": "summary_text", "text": part["text"]})
                    else:
                        summary.append({k: v for k, v in part.items() if k not in {"status", "parsed"}})
                else:
                    summary.append(part)
        if not has_encrypted and not summary:
            return None
        cleaned: dict[str, Any] = {"type": "reasoning"}
        if has_encrypted:
            raw_id = item.get("id")
            if isinstance(raw_id, str) and raw_id.strip():
                cleaned["id"] = raw_id
        if "summary" in item or summary:
            cleaned["summary"] = summary
        if has_encrypted:
            cleaned["encrypted_content"] = encrypted
        return cleaned

    if item_type == "function_call":
        call_id = str(item.get("call_id") or item.get("id") or "")
        name = str(item.get("name") or "")
        raw_args = item.get("arguments")
        if isinstance(raw_args, str):
            arguments = raw_args
        elif raw_args is None:
            arguments = "{}"
        else:
            arguments = json.dumps(raw_args, ensure_ascii=False)
        return {
            "type": "function_call",
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
        }

    if item_type == "message":
        role = item.get("role")
        if not isinstance(role, str) or not role.strip():
            role = "assistant"
        raw_content = item.get("content")
        if isinstance(raw_content, str):
            if not raw_content:
                return None
            return {"type": "message", "role": role, "content": raw_content}
        if isinstance(raw_content, list):
            clean_parts: list[dict[str, Any]] = []
            for part in raw_content:
                if not isinstance(part, Mapping):
                    continue
                part_type = part.get("type")
                if part_type in {"output_text", "input_text"} and isinstance(part.get("text"), str):
                    clean_parts.append({"type": part_type, "text": part["text"]})
                elif part_type == "refusal" and isinstance(part.get("refusal"), str):
                    clean_parts.append({"type": "refusal", "refusal": part["refusal"]})
            if not clean_parts:
                return None
            return {"type": "message", "role": role, "content": clean_parts}
        return None

    cleaned_other = {
        k: v
        for k, v in item.items()
        if k not in {"status", "parsed", "id"}
    }
    return cleaned_other if cleaned_other else None


def adapt_responses_tools(mcp_tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions to OpenAI Responses API function tool schemas."""
    return [
        {
            "type": "function",
            "name": t["name"],
            "description": t["description"],
            "parameters": t["inputSchema"],
            "strict": False,
        }
        for t in mcp_tools
    ]


def encode_responses_user_message(
    user_text: str,
    images: tuple[ImageAttachment, ...],
) -> dict[str, Any]:
    """Encode a user turn message (optionally with image attachments) for Responses API."""
    if not images:
        return {"role": "user", "content": user_text}
    parts = [
        {"type": "input_text", "text": user_text},
        *({"type": "input_image", "image_url": image.data_url, "detail": "auto"} for image in images),
    ]
    return {"role": "user", "content": parts}


def extract_responses_text(body: Mapping[str, Any]) -> str:
    """Extract concatenated assistant text from a Responses API response object."""
    chunks: list[str] = []
    for item in body.get("output") or ():
        if isinstance(item, Mapping) and item.get("type") == "message":
            for part in item.get("content") or ():
                if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    if not chunks and isinstance(body.get("output_text"), str):
        chunks.append(body["output_text"])
    return "\n".join(chunk.strip() for chunk in chunks if chunk.strip())


def compact_responses(
    route: ProviderRoute,
    *,
    post_stream: Callable[..., dict[str, Any]],
    compaction_prompt: str,
    reasoning_fields: Mapping[str, Any],
    summary_messages: Sequence[Mapping[str, Any]],
    history_text: str,
    last_response_id: Optional[str],
    has_local_history: bool,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Issue a Responses API compaction request, falling back to inline history on overflow."""
    payload: dict[str, Any] = {
        "model": route.wire_model,
        "instructions": compaction_prompt,
        **reasoning_fields,
    }
    inline = [*summary_messages, {"role": "user", "content": history_text}]
    if last_response_id is None or route.provider == "codex":
        return post_stream(
            route,
            {**payload, "input": inline},
            cancel_event=cancel_event,
            max_retries=0,
        )
    try:
        return post_stream(
            route,
            {
                **payload,
                "input": [{"role": "user", "content": "Summarize the conversation so far."}],
                "previous_response_id": last_response_id,
            },
            cancel_event=cancel_event,
            max_retries=0,
        )
    except ContextBudgetExceeded:
        if not has_local_history:
            raise
        return post_stream(
            route,
            {**payload, "input": inline},
            cancel_event=cancel_event,
            max_retries=0,
        )


def post_responses_stream(
    route: ProviderRoute,
    payload: dict[str, Any],
    *,
    http_client: Optional[httpx.Client] = None,
    http_client_cls: type[httpx.Client] = httpx.Client,
    sleep_with_cancel_fn: Callable[[float, Optional[threading.Event]], bool] = sleep_with_cancel,
    provider_error_fn: Callable[..., HillclimbError] = provider_error,
    on_text_delta: Optional[Callable[[str], None]] = None,
    on_status: Optional[Callable[[str, dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """POST `/responses` with SSE streaming, transient retries, and cancellation."""
    headers = {
        "Authorization": f"Bearer {route.api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if route.provider == "codex" else "text/event-stream, application/json",
        **route.extra_headers,
    }
    stream_payload = dict(payload)
    if route.provider == "codex":
        stream_payload.update(store=False, stream=True, include=["reasoning.encrypted_content"])
        stream_payload.pop("previous_response_id", None)
    elif on_text_delta is not None:
        stream_payload["stream"] = True

    max_attempts = 1 + max(0, max_retries)
    for attempt in range(1, max_attempts + 1):
        if cancel_event is not None and cancel_event.is_set():
            return {"id": None, "output": [], "cancelled": True}

        retry_info: Optional[tuple[Optional[int], float, str]] = None
        streamed_chunks: list[str] = []
        total_chars = 0
        owns = http_client is None
        client = (
            http_client
            if http_client is not None
            else http_client_cls(timeout=timeout_seconds)
        )
        try:
            with client.stream(
                "POST",
                f"{route.base_url}/responses",
                headers=headers,
                json=stream_payload,
            ) as resp:
                if resp.is_redirect:
                    raise HillclimbError(
                        f"Agent {route.display_label} endpoint redirected the request (HTTP {resp.status_code})"
                    )
                if resp.status_code >= 400:
                    err_text = resp.read().decode("utf-8", errors="replace")
                    if resp.status_code in TRANSIENT_HTTP_STATUSES and attempt < max_attempts:
                        delay_s = retry_delay_seconds(attempt - 1, resp.headers)
                        reason = transient_error_reason(
                            resp.status_code, err_text, reason_phrase=resp.reason_phrase
                        )
                        retry_info = (resp.status_code, delay_s, reason)
                    else:
                        raise provider_error_fn(
                            route,
                            resp.status_code,
                            err_text,
                            headers=resp.headers,
                            reason_phrase=resp.reason_phrase,
                        )
                else:
                    content_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    lines = resp.iter_lines()
                    first_line = next((line.strip() for line in lines if line.strip()), "")
                    if not first_line:
                        raise HillclimbError(
                            f"Agent {route.display_label} returned an empty response (HTTP {resp.status_code})"
                        )
                    framed_stream = first_line.startswith(("data:", "event:", "id:", "retry:", ":"))
                    response_lines = chain((first_line,), lines)
                    if not framed_stream and content_type != "text/event-stream":
                        try:
                            body = json.loads("\n".join(response_lines))
                        except ValueError as exc:
                            message = f"HTTP {resp.status_code}, content type {content_type or 'unreported'}"
                            raise HillclimbError(
                                f"Agent {route.display_label} returned neither JSON nor an event stream ({message})"
                            ) from exc
                        if not isinstance(body, Mapping):
                            raise HillclimbError(f"Agent {route.display_label} returned non-object response")
                        return dict(body)

                    final_response: Optional[dict[str, Any]] = None
                    for raw_line in response_lines:
                        if cancel_event is not None and cancel_event.is_set():
                            return {"id": None, "output": [], "cancelled": True}
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(data_str)
                        except ValueError:
                            continue
                        if not isinstance(ev, Mapping):
                            continue
                        ev_type = str(ev.get("type") or "")
                        if ev_type == "response.output_text.delta":
                            delta = ev.get("delta")
                            if isinstance(delta, str) and delta:
                                streamed_chunks.append(delta)
                                total_chars += len(delta)
                                emit_status(
                                    on_status,
                                    "generating",
                                    {
                                        "chars": total_chars,
                                        "est_tokens": max(1, total_chars // 4),
                                    },
                                )
                                if on_text_delta is not None:
                                    on_text_delta(delta)
                        elif ev_type == "response.completed" and isinstance(ev.get("response"), Mapping):
                            final_response = dict(ev["response"])
                        elif ev_type in {"error", "response.failed"}:
                            failure = ev.get("response") if isinstance(ev.get("response"), Mapping) else ev
                            transient_status = sse_failure_retry_status(failure)
                            if (
                                transient_status is not None
                                and not streamed_chunks
                                and attempt < max_attempts
                            ):
                                delay_s = retry_delay_seconds(attempt - 1, resp.headers)
                                reason = transient_error_reason(
                                    transient_status, json.dumps(failure)
                                )
                                retry_info = (transient_status, delay_s, reason)
                                break
                            failure_status = transient_status if transient_status is not None else 400
                            raise provider_error_fn(
                                route,
                                failure_status,
                                json.dumps(failure),
                                headers=resp.headers,
                            )
                    if retry_info is None:
                        if final_response is not None:
                            return final_response
                        if streamed_chunks and route.provider != "codex":
                            return {"id": None, "output": [], "output_text": "".join(streamed_chunks)}
                        raise HillclimbError(
                            f"Agent {route.display_label} response stream ended before completion"
                        )
        except TRANSIENT_TRANSPORT_ERRORS as exc:
            if not streamed_chunks and attempt < max_attempts:
                delay_s = retry_delay_seconds(attempt - 1)
                retry_info = (None, delay_s, type(exc).__name__)
            else:
                raise HillclimbError(f"Agent {route.display_label} request failed: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HillclimbError(f"Agent {route.display_label} request failed: {exc}") from exc
        finally:
            if owns:
                client.close()

        assert retry_info is not None
        status_code, delay_s, reason = retry_info
        notice = RetryNotice(
            attempt=attempt + 1,
            max_attempts=max_attempts,
            status=status_code,
            delay_s=delay_s,
            reason=reason,
        )
        emit_status(on_status, "retrying", notice.to_payload())
        if sleep_with_cancel_fn(delay_s, cancel_event):
            return {"id": None, "output": [], "cancelled": True}

    raise AssertionError("unreachable retry loop exit")


def run_responses_turn(
    session: _ResponsesSessionProtocol,
    route: ProviderRoute,
    user_text: str,
    *,
    history_text: str,
    images: tuple[ImageAttachment, ...],
    on_tool_call: Optional[Callable[[str, dict[str, Any], bool, str], None]] = None,
    on_text_delta: Optional[Callable[[str], None]] = None,
    on_compaction: Optional[Callable[[str, dict[str, Any]], None]] = None,
    on_status: Optional[Callable[[str, dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Execute one Responses API / Codex turn with tool execution and auto-compaction."""
    tools = session._responses_tools()
    stateless = route.provider == "codex"
    prev_id = None if stateless else session._last_response_id
    user_message = encode_responses_user_message(user_text, images)
    next_input = [user_message] if prev_id else session._portable_history()
    if not prev_id:
        next_input.append(user_message)
    saved_history = list(session._history)
    saved_last_response_id = session._last_response_id
    with session._usage_lock:
        saved_response_context_tokens = session._response_context_tokens
    compacted_in_turn = False
    session._history.append({"role": "user", "content": history_text})
    session._trim_history()
    tool_names: dict[str, str] = {}
    tool_receipts: list[str] = []
    retried = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                session._rollback_pending_history(
                    saved_history,
                    saved_last_response_id=saved_last_response_id,
                    saved_response_context_tokens=saved_response_context_tokens,
                    compacted_in_turn=compacted_in_turn,
                    tool_receipts=tool_receipts,
                )
                return "Interrupted."
            summary = session._summary_messages() if prev_id is None else []
            instructions = session._system_prompt()
            context = measure_context(
                instructions=instructions,
                summary=summary,
                messages=next_input,
                tools=tools,
                provider_history=prev_id is not None,
                response_tool_names=tool_names,
            )
            payload: dict[str, Any] = {
                "model": route.wire_model,
                "instructions": instructions,
                "input": [*summary, *next_input],
                "tools": tools,
                **session._reasoning_fields(route),
            }
            if prev_id:
                payload["previous_response_id"] = prev_id
            started = time.monotonic()
            compact_reason: Optional[str] = None
            saw_generating = False

            def _track_status(phase: str, info: dict[str, Any]) -> None:
                nonlocal saw_generating
                if phase == "generating":
                    saw_generating = True
                emit_status(on_status, phase, info)

            try:
                if not retried and session._needs_compaction(route, context):
                    body = None
                    compact_reason = "auto"
                else:
                    emit_status(on_status, "thinking", {"model": route.display_label})
                    body = session._post_responses_stream(
                        route,
                        payload,
                        on_text_delta=on_text_delta,
                        on_status=_track_status if on_status is not None else None,
                        cancel_event=cancel_event,
                    )
            except ContextBudgetExceeded:
                if retried:
                    raise
                body = None
                compact_reason = "overflow"
            if body is None:
                compacted_input = session._compact_turn(
                    history_text,
                    tool_receipts,
                    reason=compact_reason or "auto",
                    before_tokens=session._context_tokens(context),
                    on_compaction=on_compaction,
                    cancel_event=cancel_event,
                )
                if compacted_input is None:
                    session._rollback_pending_history(
                        saved_history,
                        saved_last_response_id=saved_last_response_id,
                        saved_response_context_tokens=saved_response_context_tokens,
                        compacted_in_turn=compacted_in_turn,
                        tool_receipts=tool_receipts,
                    )
                    return "Interrupted."
                next_input = compacted_input
                compacted_in_turn = True
                next_input[0] = user_message
                prev_id = None
                tool_names = {}
                retried = True
                continue
            if body.get("cancelled"):
                session._rollback_pending_history(
                    saved_history,
                    saved_last_response_id=saved_last_response_id,
                    saved_response_context_tokens=saved_response_context_tokens,
                    compacted_in_turn=compacted_in_turn,
                    tool_receipts=tool_receipts,
                )
                return "Interrupted."
            retried = False
            session._record_call_usage(route, body, elapsed_seconds=time.monotonic() - started, context=context)
            if not stateless:
                prev_id = str(body.get("id") or "").strip() or None
                session._last_response_id = prev_id

            output = body.get("output")
            output_items = [item for item in output if isinstance(item, Mapping)] if isinstance(output, list) else []
            fn_calls = [item for item in output_items if item.get("type") == "function_call"]
            if fn_calls:
                tool_outputs: list[dict[str, Any]] = []
                tool_names = {}
                for call in fn_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        session._rollback_pending_history(
                            saved_history,
                            saved_last_response_id=saved_last_response_id,
                            saved_response_context_tokens=saved_response_context_tokens,
                            compacted_in_turn=compacted_in_turn,
                            tool_receipts=tool_receipts,
                        )
                        return "Interrupted."
                    call_id = str(call.get("call_id") or call.get("id") or "")
                    tool_name = str(call.get("name") or "")
                    tool_names[call_id] = tool_name
                    arguments = call.get("arguments")
                    result_json = session._execute_tool(
                        tool_name, arguments, on_tool_call, on_status=on_status,
                        cancel_event=cancel_event,
                    )
                    tool_receipts.append(session._remember_response_tool(tool_name, arguments, result_json))
                    tool_outputs.append({"type": "function_call_output", "call_id": call_id, "output": result_json})
                if prev_id:
                    next_input = tool_outputs
                else:
                    # Replay sanitized provider items with their paired outputs, preserving encrypted reasoning.
                    replayed_items = [
                        cleaned
                        for item in output_items
                        if (cleaned := sanitize_stateless_output_item(item)) is not None
                    ]
                    next_input = [*next_input, *replayed_items, *tool_outputs]
                continue

            answer_text = extract_responses_text(body)
            if answer_text and not saw_generating:
                emit_status(
                    on_status,
                    "generating",
                    {
                        "chars": len(answer_text),
                        "est_tokens": max(1, len(answer_text) // 4),
                    },
                )
            answer = answer_text or "Done."
            session._history.append({"role": "assistant", "content": answer})
            session._trim_history()
            return answer
    except BaseException:
        session._rollback_pending_history(
            saved_history,
            saved_last_response_id=saved_last_response_id,
            saved_response_context_tokens=saved_response_context_tokens,
            compacted_in_turn=compacted_in_turn,
            tool_receipts=tool_receipts,
        )
        raise
