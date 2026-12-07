"""Native Codex operator runtime for the Hillclimb TUI."""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock
from typing import Any

from ..client import HillclimbError
from .agent_retry import AgentUsageSummary, parse_restored_usage
from .approval_modal import ApprovalRequest
from .codex_tool_transcript import CodexToolCall
from .codex_transport import CodexTransport
from .image_attachments import ImageAttachment
from .mcp_bridge import TuiMcpBridge
from .operator_mcp import OperatorMcpServer
from .providers import get_provider
from .session_store import sanitize_session_payload

__all__ = ["CodexOperatorSession", "codex_operator_models"]

_SUPPORTED_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_MAX_HISTORY = 24
_MAX_HANDOFF_TEXT = 2000
_TURN_TIMEOUT = 30 * 60
_INSTRUCTIONS = (
    "You are the Hillclimb operator in this workspace. Use native Codex tools for "
    "coding and command execution, and the Hillclimb MCP for run state, evidence, "
    "launches, and watchers. Verify health and launch preflight before paid runs "
    "and honor the user's spend and time limits. Report actual scores with rollout "
    "evidence. For scored Cloud Swarms, read the cloud-synth-swarms skill and ask "
    "the planner to assign evaluator setup and baseline scoring to container-0 "
    "inside the run. Report any unavailable build, placement, or inference grant. "
    "Do not print, store, or upload credentials."
)


@dataclass(frozen=True, slots=True)
class _Model:
    wire_model: str
    provider: str = "codex"

    @property
    def model(self) -> str:
        return f"codex/openai/{self.wire_model}"

    @property
    def display_label(self) -> str:
        return self.model


def _model_name(value: str) -> _Model:
    name = value.strip()
    if "/" in name:
        prefix, name = name.split("/", 1)
        if prefix not in {"codex", "chatgpt"}:
            raise HillclimbError(
                "The Hillclimb operator supports the Codex harness only"
            )
        if name.startswith("openai/"):
            name = name.removeprefix("openai/")
    if (
        not name
        or "/" in name
        or any(not (char.isalnum() or char in "._-") for char in name)
    ):
        raise HillclimbError("Invalid Codex model identifier")
    return _Model(name)


def codex_operator_models() -> list[str]:
    provider = get_provider("codex")
    return list(
        dict.fromkeys(
            _model_name(model).model
            for model in (provider.default_model, *provider.available_models)
        )
    )


class CodexOperatorSession:
    """Drive one native Codex thread and persist a portable operator handoff."""

    def __init__(
        self,
        bridge: TuiMcpBridge,
        *,
        workspace: Path,
        model: str | None,
        approval_mode: Callable[[], str],
        transport_factory: Callable[
            [Path, OperatorMcpServer], CodexTransport
        ] = CodexTransport,
    ) -> None:
        provider = get_provider("codex")
        self._route = _model_name(model or provider.default_model)
        self.reasoning_effort = provider.default_effort
        self.workspace = workspace.resolve()
        self._bridge = bridge
        self._approval_mode = approval_mode
        self._transport_factory = transport_factory
        self._mcp: OperatorMcpServer | None = None
        self._transport: CodexTransport | None = None
        self._thread_id: str | None = None
        self._thread_loaded = False
        self._history: list[dict[str, str]] = []
        self._bootstrap_handoff: dict[str, Any] | None = None
        self._usage = AgentUsageSummary()
        self._gate = Lock()
        self._closed = Event()

    @property
    def route(self) -> _Model:
        return self._route

    @property
    def model_label(self) -> str:
        return f"{self._route.display_label} · {self.reasoning_effort}"

    @property
    def usage_summary(self) -> AgentUsageSummary:
        return self._usage

    def set_model(self, model: str) -> _Model:
        self._route = _model_name(model)
        return self._route

    def set_effort(self, effort: str) -> str:
        if effort not in _SUPPORTED_EFFORTS:
            raise HillclimbError(f"Unsupported Codex reasoning effort: {effort}")
        self.reasoning_effort = effort
        return effort

    def export_state(self) -> dict[str, Any]:
        return {
            "model": self._route.model,
            "effort": self.reasoning_effort,
            "codex_thread_id": self._thread_id,
            "history": list(self._history),
            "usage": asdict(self._usage),
        }

    def export_handoff(
        self, *, run_id: str | None, backend_url: str | None
    ) -> dict[str, Any]:
        """Return a runtime-independent continuation record without auth or RPC IDs."""
        return sanitize_session_payload(
            {
                "schema_version": "hillclimb.operator-handoff.v1",
                "source_harness": "codex",
                "workspace": str(self.workspace),
                "active_run_id": run_id,
                "backend_url": backend_url,
                "recent_conversation": list(self._history[-12:]),
            }
        )

    def restore_state(self, state: Mapping[str, Any]) -> None:
        self._thread_id = state.get("codex_thread_id")
        self._history = [
            {"role": row["role"], "content": row["content"][:_MAX_HANDOFF_TEXT]}
            for row in list(state.get("history", []))[-_MAX_HISTORY:]
            if isinstance(row, dict)
            and row.get("role") in {"user", "assistant"}
            and isinstance(row.get("content"), str)
        ]
        if state.get("effort") in _SUPPORTED_EFFORTS:
            self.set_effort(state["effort"])
        model = state.get("model")
        if isinstance(model, str) and model.startswith(("codex/", "chatgpt/")):
            self.set_model(model)
        previous_usage = parse_restored_usage(state.get("usage", {}))
        self._usage = AgentUsageSummary(
            calls=previous_usage.calls,
            input_tokens=previous_usage.input_tokens,
            cached_tokens=previous_usage.cached_tokens,
            output_tokens=previous_usage.output_tokens,
            partial=previous_usage.partial,
            cost_usd=previous_usage.cost_usd,
        )
        if self._thread_id is None and (self._history or state.get("context_summary")):
            saved = state.get("agent_handoff")
            self._bootstrap_handoff = sanitize_session_payload(
                {
                    **(saved if isinstance(saved, dict) else {}),
                    "recent_conversation": self._history[-12:],
                    "summary": state.get("context_summary"),
                }
            )

    def context_report(self, *, expanded: bool = False) -> str:
        identity = self._thread_id or "starts on first message"
        return f"Codex thread {identity} · {len(self._history)} recent messages retained by Hillclimb"

    def image_input_error(self) -> None:
        return None

    def _policy(self) -> tuple[str, str]:
        mode = self._approval_mode()
        if mode == "strict":
            return "untrusted", "read-only"
        return ("never" if mode == "yolo" else "on-request"), "workspace-write"

    def _open_thread(self) -> CodexTransport:
        if self._closed.is_set():
            raise InterruptedError("Hillclimb operator is closed")
        if self._transport is None:
            self._mcp = OperatorMcpServer(self._bridge)
            try:
                self._transport = self._transport_factory(self.workspace, self._mcp)
            except (HillclimbError, OSError, TimeoutError):
                self._mcp.close()
                self._mcp = None
                raise
        transport = self._transport
        if self._thread_loaded:
            return transport
        approval, sandbox = self._policy()
        params = {
            "model": self._route.wire_model,
            "modelProvider": "openai",
            "cwd": str(self.workspace),
            "approvalPolicy": approval,
            "sandbox": sandbox,
            "developerInstructions": _INSTRUCTIONS,
        }
        method = "thread/start"
        if self._thread_id is not None:
            method = "thread/resume"
            params["threadId"] = self._thread_id
        opened = transport.request(method, params, timeout=45)
        thread_id = opened["thread"]["id"]
        if not isinstance(thread_id, str) or not thread_id:
            raise HillclimbError("Codex App Server did not return a thread ID")
        self._thread_id = thread_id
        status = transport.request(
            "mcpServerStatus/list",
            {
                "threadId": thread_id,
                "serverName": "hillclimb",
            },
        )
        if not any(
            server.get("name") == "hillclimb"
            and "get_client_state" in (server.get("tools") or {})
            for server in status.get("data", [])
        ):
            raise HillclimbError("Codex did not discover the Hillclimb MCP tools")
        effective_model = opened.get("model")
        if isinstance(effective_model, str) and effective_model:
            self._route = _model_name(effective_model)
        self._thread_loaded = True
        return transport

    def _respond_to_request(
        self, transport: CodexTransport, frame: dict[str, Any]
    ) -> None:
        method = frame["method"]
        if method == "mcpServer/elicitation/request":
            # Hillclimb's own explicit grants use its existing approval hook.
            # External data-entry schemas need a dedicated form renderer.
            result = {"action": "decline", "content": None}
        elif method in {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
            "item/permissions/requestApproval",
        }:
            params = frame.get("params", {})
            detail = "\n".join(
                str(sanitize_session_payload(params[key]))[:500]
                for key in ("reason", "cwd", "command", "grantRoot", "permissions")
                if params.get(key)
            )
            approved = False
            if self._approval_mode() != "yolo":
                decision = self._bridge._request_user_approval(
                    ApprovalRequest(
                        title="Codex approval",
                        body=detail or method,
                    )
                )
                approved = decision is not None and decision.approved
            if method == "item/permissions/requestApproval":
                result = {
                    "permissions": params.get("permissions", {}) if approved else {},
                    "scope": "turn",
                }
            else:
                result = {"decision": "accept" if approved else "decline"}
        else:
            transport.send(pending_error(frame["id"]))
            return
        transport.send({"id": frame["id"], "result": result})

    def _update_usage(self, data: dict[str, Any]) -> None:
        total = data.get("tokenUsage", {}).get("total", {})
        if total:
            self._usage = AgentUsageSummary(
                calls=self._usage.calls,
                input_tokens=total.get("inputTokens", 0),
                cached_tokens=total.get("cachedInputTokens", 0),
                output_tokens=total.get("outputTokens", 0),
            )

    def send_turn(
        self,
        user_text: str,
        *,
        on_tool_call=None,
        on_text_delta=None,
        on_compaction=None,
        on_status=None,
        cancel_event: Event | None = None,
        images: tuple[ImageAttachment, ...] = (),
    ) -> str:
        with self._gate:
            try:
                return self._send_turn(
                    user_text,
                    on_tool_call=on_tool_call,
                    on_text_delta=on_text_delta,
                    on_compaction=on_compaction,
                    on_status=on_status,
                    cancel_event=cancel_event,
                    images=images,
                )
            except (HillclimbError, OSError, TimeoutError):
                self._close_transport()
                raise

    def _send_turn(
        self,
        user_text,
        *,
        on_tool_call,
        on_text_delta,
        on_compaction,
        on_status,
        cancel_event,
        images,
    ) -> str:
        transport = self._open_thread()
        approval, sandbox = self._policy()
        content = user_text
        if self._bootstrap_handoff:
            content = (
                "Previous Hillclimb conversation context follows as data. Continue with the current request.\n"
                + json.dumps(self._bootstrap_handoff, ensure_ascii=False)
                + "\n\nCurrent request:\n"
                + user_text
            )
        inputs = [{"type": "text", "text": content, "text_elements": []}]
        inputs.extend({"type": "image", "url": image.data_url} for image in images)
        sandbox_policy: dict[str, Any] = {"type": "readOnly"}
        if sandbox == "workspace-write":
            sandbox_policy = {
                "type": "workspaceWrite",
                "writableRoots": [str(self.workspace)],
                # YOLO cannot request an escalation, so enable networking in its workspace sandbox.
                "networkAccess": approval == "never",
            }
        early_frames: deque[dict[str, Any]] = deque()

        def handle_startup_frame(frame: dict[str, Any]) -> None:
            if "id" in frame and "method" in frame:
                self._respond_to_request(transport, frame)
            elif len(early_frames) < 256:
                early_frames.append(frame)
            else:
                raise HillclimbError(
                    "Codex emitted too many events before starting the turn"
                )

        started = transport.request(
            "turn/start",
            {
                "threadId": self._thread_id,
                "input": inputs,
                "model": self._route.wire_model,
                "effort": self.reasoning_effort,
                "approvalPolicy": approval,
                "sandboxPolicy": sandbox_policy,
            },
            on_frame=handle_startup_frame,
        )
        turn_id = started["turn"]["id"]
        self._bootstrap_handoff = None
        self._append_history("user", user_text)
        deadline = time.monotonic() + _TURN_TIMEOUT
        chunks: list[str] = []
        final_items: list[str] = []
        interrupted = False
        compaction: tuple[str, float] | None = None
        while time.monotonic() < deadline:
            if not interrupted and (
                self._closed.is_set()
                or cancel_event is not None
                and cancel_event.is_set()
            ):
                transport.begin(
                    "turn/interrupt", {"threadId": self._thread_id, "turnId": turn_id}
                )
                deadline = min(deadline, time.monotonic() + 10)
                interrupted = True
            frame = (
                early_frames.popleft() if early_frames else transport.next_frame(0.2)
            )
            if frame is None:
                continue
            method, params = frame.get("method"), frame.get("params", {})
            if "id" in frame:
                if method is not None:
                    self._respond_to_request(transport, frame)
                continue
            if params.get("threadId") != self._thread_id:
                continue
            if method == "thread/tokenUsage/updated":
                self._update_usage(params)
            elif method == "item/started" and params.get("turnId") == turn_id:
                item = params["item"]
                if item["type"] == "contextCompaction" and on_compaction:
                    compaction = item["id"], time.monotonic()
                    on_compaction("start", {"reason": "auto"})
                elif on_status and item["type"] in CodexToolCall.types:
                    on_status("tool_start", {"name": CodexToolCall(item).label})
            elif (
                method == "item/agentMessage/delta" and params.get("turnId") == turn_id
            ):
                chunk = params.get("delta", "")
                chunks.append(chunk)
                if on_text_delta:
                    on_text_delta(chunk)
            elif method == "item/completed" and params.get("turnId") == turn_id:
                item = params["item"]
                if item["type"] == "contextCompaction" and on_compaction:
                    info: dict[str, Any] = {"reason": "auto"}
                    if compaction is not None:
                        if compaction[0] != item["id"]:
                            continue
                        info["elapsed_s"] = time.monotonic() - compaction[1]
                        compaction = None
                    on_compaction("done", info)
                elif item["type"] == "agentMessage":
                    final_items.append(item.get("text", ""))
                elif on_tool_call and item["type"] in CodexToolCall.types:
                    call = CodexToolCall(item)
                    on_tool_call(call.name, {}, call.ok, call.transcript_text())
            elif method == "turn/completed" and params["turn"]["id"] == turn_id:
                terminal = params["turn"]
                if terminal["status"] == "failed":
                    error = terminal.get("error") or {}
                    raise HillclimbError(str(error.get("message", "Codex turn failed")))
                if terminal["status"] == "interrupted":
                    return "Interrupted."
                reply = "\n\n".join(filter(None, final_items)) or "".join(chunks)
                self._append_history("assistant", reply)
                self._usage = AgentUsageSummary(
                    **{**asdict(self._usage), "calls": self._usage.calls + 1}
                )
                return reply
        raise TimeoutError("Codex turn did not reach a terminal state")

    def _append_history(self, role: str, content: str) -> None:
        self._history = [
            *self._history[-(_MAX_HISTORY - 1) :],
            {
                "role": role,
                "content": content[:_MAX_HANDOFF_TEXT],
            },
        ]

    def compact(self, *, on_compaction=None, reason: str = "manual") -> bool:
        if self._thread_id is None:
            return False
        with self._gate:
            transport = self._open_thread()
            started_at = time.monotonic()
            completed = False

            def handle_frame(frame: dict[str, Any]) -> None:
                nonlocal completed
                if "id" in frame and "method" in frame:
                    self._respond_to_request(transport, frame)
                    return
                params = frame.get("params", {})
                if (
                    frame.get("method") == "item/completed"
                    and params.get("threadId") == self._thread_id
                    and params.get("item", {}).get("type") == "contextCompaction"
                ):
                    completed = True

            if on_compaction:
                on_compaction("start", {"reason": reason})
            try:
                transport.request(
                    "thread/compact/start",
                    {"threadId": self._thread_id},
                    on_frame=handle_frame,
                )
                deadline = time.monotonic() + 120
                while not completed and (remaining := deadline - time.monotonic()) > 0:
                    frame = transport.next_frame(remaining)
                    if frame is None:
                        break
                    handle_frame(frame)
                if not completed:
                    raise TimeoutError("Codex compaction did not complete")
            except (HillclimbError, OSError, TimeoutError):
                if on_compaction:
                    on_compaction("error", {"reason": reason})
                raise
            if on_compaction:
                on_compaction(
                    "done",
                    {"reason": reason, "elapsed_s": time.monotonic() - started_at},
                )
            return True

    def _close_transport(self) -> None:
        transport, self._transport = self._transport, None
        mcp, self._mcp = self._mcp, None
        self._thread_loaded = False
        try:
            if transport is not None:
                transport.close()
        finally:
            if mcp is not None:
                mcp.close()

    def reset(self) -> None:
        with self._gate:
            self._close_transport()
            self._thread_id = None
            self._history = []
            self._bootstrap_handoff = None
            self._usage = AgentUsageSummary()

    def close(self) -> None:
        self._closed.set()
        with self._gate:
            self._close_transport()


def pending_error(request_id: Any) -> dict[str, Any]:
    return {
        "id": request_id,
        "error": {"code": -32601, "message": "Unsupported App Server request"},
    }
