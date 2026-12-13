"""JSON-RPC 2.0 MCP server framing, resource endpoints, and dual-profile stdio transport."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from typing import Optional, TextIO
from uuid import UUID

import httpx

from .. import launcher
from ..client import HillclimbError, Run
from ..logs import validate_daemon_url
from ..operator_glyph import OperatorError
from ..provider_policy import ProviderNotApproved
from ..request.errors import RequestRefusalError
from ..run_id_errors import InvalidRunIdError
from ..typed_errors import typed_error_fields
from .agent_slot import serve_agent_slot_stdio
from .capabilities import (
    MCP_PROTOCOL_VERSION,
    _SUPPORTED_PROTOCOL_VERSIONS,
    package_version,
    served_tool_definitions,
)
from .evidence import EvidenceRefusal
from ..harbor_catalog import HarborDiscoveryError
from .harbor_tools import harbor_refusal_document
from .gateway import GatewayReader
from .gateway_evidence import GATEWAY_EVIDENCE_TOOLS, GatewayEvidence
from .operator_view import OPERATOR_VIEW_TOOLS, call_operator_view, operator_view_definitions
from .schemas import _tool_definitions
from .session import _JsonRpcError, _RunSession, _SessionWatcherMixin, _parse_resource_uri
from .skills import (
    MCP_SERVER_INSTRUCTIONS,
    get_skill_prompt,
    is_skill_uri,
    list_skill_prompts,
    list_skill_resources,
    read_run_knowledge_brief,
    read_run_research_log,
    read_skill_resource,
    verify_run_research_log,
)
from .tools import _ToolsMixin


class McpServer(_SessionWatcherMixin, _ToolsMixin):
    """Thread-safe JSON-RPC 2.0 operator MCP server bridging Hillclimb daemon HTTP/UDS+SSE."""

    def __init__(
        self,
        *,
        out: TextIO = sys.stdout,
        daemon: Optional[str] = None,
        default_url: Optional[str] = None,
        gateway_url: Optional[str] = None,
        auth_token_env: Optional[str] = None,
        default_run_id: Optional[UUID] = None,
        default_directory: Optional[Path] = None,
        sessions_root: Optional[Path] = None,
        operator_stream: Path | None = None,
        enable_operator_tools: bool = False,
        enable_operator_writes: bool = False,
        gateway_transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._out = out
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._daemon = daemon or launcher.default_daemon()
        self._default_url: Optional[str] = None
        self._default_headers: dict[str, str] = {}
        if default_url is not None:
            self._default_url, self._default_headers = validate_daemon_url(
                default_url, auth_token_env=auth_token_env
            )
        self._gateway: GatewayReader | None = None
        self._gateway_evidence: GatewayEvidence | None = None
        if gateway_url is not None:
            if default_url is not None or default_run_id is not None or default_directory is not None:
                raise ValueError("Gateway MCP takes run IDs in its tools and uses only --gateway-url")
            gateway_base, gateway_headers = validate_daemon_url(gateway_url, auth_token_env=auth_token_env)
            self._gateway = GatewayReader(
                gateway_base, gateway_headers, transport=gateway_transport,
                allow_launch=enable_operator_writes,
            )
            self._gateway_evidence = GatewayEvidence(gateway_base, gateway_headers, transport=gateway_transport)
        self._operator_stream = operator_stream
        self._operator_tools = (
            enable_operator_tools or operator_stream is not None
            or (enable_operator_writes and gateway_url is None)
        )
        self._operator_writes = enable_operator_writes
        if self._operator_tools and (gateway_url is not None or default_url is not None):
            raise OperatorError("operator_local_only", "Glyph operator tools require local stdio MCP")
        if self._operator_writes and operator_stream is not None:
            raise OperatorError("glyph_stream_read_only", "A Glyph recording cannot be opened with --operator-write")
        self._auth_token_env = auth_token_env
        self._runs: dict[str, _RunSession] = {}
        self._scope_run_id: Optional[str] = str(default_run_id) if default_run_id is not None else None
        self._sessions_root = sessions_root
        self._subscriptions: set[str] = set()
        self._closed = False
        self._initialized = False

        if default_run_id is not None:
            run_id_str = str(default_run_id)
            run = None if self._default_url is not None else Run.locate(default_run_id, default_directory)
            self._runs[run_id_str] = _RunSession(
                run_id=run_id_str,
                run=run,
                base_url=self._default_url,
                headers=dict(self._default_headers),
                directory=default_directory or (run.directory if run else None),
            )

    def _emit_json(self, payload: Mapping[str, object]) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._write_lock:
            if self._closed:
                return
            self._out.write(encoded + "\n")
            self._out.flush()

    def _emit_notification(self, method: str, params: Mapping[str, object]) -> None:
        self._emit_json({"jsonrpc": "2.0", "method": method, "params": dict(params)})

    def _list_resources(self) -> list[dict[str, object]]:
        resources: list[dict[str, object]] = list_skill_resources()
        with self._state_lock:
            run_ids = sorted(self._runs)
        for run_id in run_ids:
            resources.extend(
                [
                    {
                        "uri": f"hillclimb://runs/{run_id}/status",
                        "name": f"Run {run_id[:8]} status",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": f"hillclimb://runs/{run_id}/events",
                        "name": f"Run {run_id[:8]} events",
                        "mimeType": "application/json",
                    },
                    {
                        "uri": f"hillclimb://runs/{run_id}/research-log",
                        "name": f"Run {run_id[:8]} research log tree",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uri": f"hillclimb://runs/{run_id}/research-log.jsonl",
                        "name": f"Run {run_id[:8]} research log JSONL",
                        "mimeType": "application/x-ndjson",
                    },
                    {
                        "uri": f"hillclimb://runs/{run_id}/knowledge-brief",
                        "name": f"Run {run_id[:8]} split-fenced knowledge brief",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uri": f"hillclimb://runs/{run_id}/research-log-verify",
                        "name": f"Run {run_id[:8]} research log verification report",
                        "mimeType": "application/json",
                    },
                ]
            )
        return resources

    def _resolve_run_dir_for_log(self, session: _RunSession) -> Optional[Path]:
        if session.directory is not None:
            return session.directory
        if session.autoresearch_session is not None and getattr(session.autoresearch_session, "directory", None) is not None:
            return Path(session.autoresearch_session.directory)
        raw_dir = session.latest_status.get("directory")
        if isinstance(raw_dir, str) and raw_dir.strip():
            return Path(raw_dir)
        return None

    def _read_resource(self, uri: str) -> dict[str, object]:
        if is_skill_uri(uri):
            return read_skill_resource(uri)
        run_uuid, kind = _parse_resource_uri(uri)
        session = self._resolve_session(run_id_value=str(run_uuid))
        if kind in ("research-log", "research-log.jsonl"):
            mime, text = read_run_research_log(
                self._resolve_run_dir_for_log(session),
                run_id=str(run_uuid),
                raw_jsonl=(kind == "research-log.jsonl"),
            )
            return {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}
        if kind == "knowledge-brief":
            mime, text = read_run_knowledge_brief(
                self._resolve_run_dir_for_log(session),
                run_id=str(run_uuid),
            )
            return {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}
        if kind == "research-log-verify":
            vdoc = verify_run_research_log(self._resolve_run_dir_for_log(session))
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(vdoc, ensure_ascii=False),
                    }
                ]
            }
        if kind == "status":
            payload = self._read_session_status(session)
        else:
            payload = self._tail_raw(session, after_seq=0, limit=50)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            ]
        }

    def _subscribe_resource(self, uri: str, *, meta: Mapping[str, object]) -> dict[str, object]:
        run_uuid, _ = _parse_resource_uri(uri)
        session = self._resolve_session(run_id_value=str(run_uuid))
        progress_token = meta.get("progressToken")
        if isinstance(progress_token, (str, int)):
            with session.lock:
                session.progress_tokens.add(progress_token)
        with self._state_lock:
            self._subscriptions.add(uri)
        if session.autoresearch_session is None:
            self._ensure_watcher(session)
        return {}

    def _unsubscribe_resource(self, uri: str) -> dict[str, object]:
        _parse_resource_uri(uri)
        with self._state_lock:
            self._subscriptions.discard(uri)
        return {}

    def handle_message(self, message: object) -> Optional[dict[str, object]]:
        if not isinstance(message, Mapping):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
        has_id = "id" in message
        req_id = message.get("id")
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        method = str(message["method"])
        raw_params = message.get("params")
        if raw_params is None:
            params: Mapping[str, object] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            if not has_id:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: expected object"},
            }

        if not has_id:
            if method == "notifications/initialized":
                self._initialized = True
            return None

        try:
            result = self._dispatch_request(method, params)
        except _JsonRpcError as error:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": error.code,
                    "message": error.message,
                    **({"data": error.data} if error.data is not None else {}),
                },
            }
        except (HillclimbError, ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(error)},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _dispatch_request(self, method: str, params: Mapping[str, object]) -> dict[str, object]:
        if method == "initialize":
            client_version = params.get("protocolVersion")
            negotiated = (
                str(client_version)
                if isinstance(client_version, str) and client_version in _SUPPORTED_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": True, "listChanged": True},
                    "prompts": {"listChanged": False},
                    "logging": {},
                },
                "serverInfo": {"name": "hillclimb-mcp", "version": package_version()},
                "instructions": MCP_SERVER_INSTRUCTIONS,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            if self._gateway is not None:
                return {"tools": [*self._gateway.definitions(_tool_definitions()), *GatewayEvidence.definitions()]}
            definitions = served_tool_definitions()
            if self._operator_tools:
                definitions.extend(operator_view_definitions(allow_writes=self._operator_writes))
            return {"tools": definitions}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise _JsonRpcError(-32602, "tools/call requires a string tool name")
            raw_args = params.get("arguments")
            if raw_args is None:
                arguments: Mapping[str, object] = {}
            elif isinstance(raw_args, Mapping):
                arguments = raw_args
            else:
                raise _JsonRpcError(-32602, "tools/call arguments must be an object")
            raw_meta = params.get("_meta")
            meta = raw_meta if isinstance(raw_meta, Mapping) else {}
            try:
                if self._gateway_evidence is not None and name in GATEWAY_EVIDENCE_TOOLS:
                    payload = self._gateway_evidence.call(name, arguments)
                elif self._gateway is not None:
                    payload = self._gateway.call(name, arguments)
                elif name in OPERATOR_VIEW_TOOLS:
                    if not self._operator_tools:
                        raise _JsonRpcError(-32602, f"Unknown tool: {name}")
                    payload = call_operator_view(
                        name, arguments, stream=self._operator_stream, allow_writes=self._operator_writes
                    )
                else:
                    payload = self._call_tool(name, arguments, meta=meta)
            except OperatorError as error:
                from ..operator_transport import operator_error_document

                result = {
                    "code": error.code, "error": str(error), "exit_code": error.exit_code,
                    "operator_error": operator_error_document(name.removeprefix("hillclimb_"), error),
                }
                return {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "structuredContent": result,
                    "isError": True,
                }
            except _JsonRpcError:
                raise
            except HarborDiscoveryError as error:
                refusal = harbor_refusal_document(error)
                return {
                    "content": [{"type": "text", "text": json.dumps(refusal)}],
                    "structuredContent": refusal,
                    "isError": True,
                }
            except EvidenceRefusal as error:
                refusal = error.to_dict()
                return {
                    "content": [{"type": "text", "text": json.dumps(refusal)}],
                    "structuredContent": refusal,
                    "isError": True,
                }
            except launcher.ReleaseAlgorithmRefusal as error:
                result = {**typed_error_fields(error), "error": str(error)}
                return {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "structuredContent": result,
                    "isError": True,
                }
            except InvalidRunIdError as error:
                typed = {"error": error.to_error()}
                return {
                    "content": [{"type": "text", "text": json.dumps(typed)}],
                    "structuredContent": typed,
                    "isError": True,
                }
            except (RequestRefusalError, ProviderNotApproved) as error:
                # `error` keeps the pre-0.3.0 "code: message" text; the typed fields ride beside it.
                text = str(error)
                result = {**typed_error_fields(error),
                          "error": text if text.startswith(f"{error.code}:") else f"{error.code}: {text}"}
                return {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "structuredContent": result,
                    "isError": True,
                }
            except (HillclimbError, ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
                result = {**typed_error_fields(error), "error": str(error)}
                return {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "structuredContent": result,
                    "isError": True,
                }
            return {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "structuredContent": payload,
                "isError": (
                    (payload.get("schema_version") == "hillclimb.cli.results.v1"
                     or (self._gateway is not None and name in {"run_launch", "run_get"}))
                    and "error" in payload
                ),
            }
        if method == "prompts/list":
            return {"prompts": list_skill_prompts()}
        if method == "prompts/get":
            prompt_name = params.get("name")
            if not isinstance(prompt_name, str) or not prompt_name:
                raise _JsonRpcError(-32602, "prompts/get requires a string prompt name")
            raw_pargs = params.get("arguments")
            if raw_pargs is None:
                pargs: Mapping[str, object] = {}
            elif isinstance(raw_pargs, Mapping):
                pargs = raw_pargs
            else:
                raise _JsonRpcError(-32602, "prompts/get arguments must be an object")

            def _load_log(rid: str) -> str:
                sess = self._resolve_session(run_id_value=rid)
                _, md_text = read_run_research_log(self._resolve_run_dir_for_log(sess), run_id=sess.run_id)
                return md_text

            return get_skill_prompt(prompt_name, pargs, load_run_log=_load_log)
        if method == "resources/list":
            return {"resources": self._list_resources()}
        if method == "resources/templates/list":
            return {
                "resourceTemplates": [
                    {
                        "uriTemplate": "hillclimb://skills/{skill_name}",
                        "name": "Hillclimb agent skill markdown",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/status",
                        "name": "Hillclimb run status",
                        "mimeType": "application/json",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/events",
                        "name": "Hillclimb run event tail",
                        "mimeType": "application/json",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/research-log",
                        "name": "Hillclimb run append-only research log tree",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/research-log.jsonl",
                        "name": "Hillclimb run append-only research log JSONL",
                        "mimeType": "application/x-ndjson",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/knowledge-brief",
                        "name": "Hillclimb run split-fenced knowledge brief",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uriTemplate": "hillclimb://runs/{run_id}/research-log-verify",
                        "name": "Hillclimb run research log verification report",
                        "mimeType": "application/json",
                    },
                ]
            }
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str):
                raise _JsonRpcError(-32602, "resources/read requires uri")
            return self._read_resource(uri)
        if method == "resources/subscribe":
            uri = params.get("uri")
            if not isinstance(uri, str):
                raise _JsonRpcError(-32602, "resources/subscribe requires uri")
            raw_meta = params.get("_meta")
            meta = raw_meta if isinstance(raw_meta, Mapping) else {}
            return self._subscribe_resource(uri, meta=meta)
        if method == "resources/unsubscribe":
            uri = params.get("uri")
            if not isinstance(uri, str):
                raise _JsonRpcError(-32602, "resources/unsubscribe requires uri")
            return self._unsubscribe_resource(uri)
        raise _JsonRpcError(-32601, f"Method not found: {method}")

    def close(self) -> None:
        with self._write_lock:
            self._closed = True
        with self._state_lock:
            sessions = list(self._runs.values())
        for session in sessions:
            if session.autoresearch_session is not None:
                session.autoresearch_session.close()
            session.stop_event.set()
            with session.lock:
                stream_http = session.stream_http
                session.condition.notify_all()
            if stream_http is not None:
                stream_http.close()
        for session in sessions:
            thread = session.watcher_thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)

    def serve(self, *, inp: TextIO = sys.stdin) -> None:
        try:
            while True:
                line = inp.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    decoded = json.loads(stripped)
                except ValueError as error:
                    self._emit_json(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {error}"},
                        }
                    )
                    continue
                response = self.handle_message(decoded)
                if response is not None:
                    self._emit_json(response)
        finally:
            self.close()


def serve_stdio(
    *,
    daemon: Optional[str] = None,
    url: Optional[str] = None,
    gateway_url: Optional[str] = None,
    auth_token_env: Optional[str] = None,
    run_id: Optional[UUID] = None,
    directory: Optional[Path] = None,
    agent_slot: Optional[str] = None,
    operator_stream: Path | None = None,
    enable_operator_tools: bool = False,
    enable_operator_writes: bool = False,
    inp: TextIO = sys.stdin,
    out: TextIO = sys.stdout,
) -> None:
    """Start the dual-profile Hillclimb MCP server over stdio (`operator` or `--agent-slot`)."""
    if agent_slot is not None and agent_slot.strip():
        if gateway_url is not None:
            raise ValueError("--agent-slot and --gateway-url are mutually exclusive")
        if enable_operator_tools or enable_operator_writes or operator_stream is not None:
            raise OperatorError("operator_local_only", "Glyph operator tools require the local operator MCP profile")
        serve_agent_slot_stdio(agent_slot.strip(), inp=inp, out=out)
        return
    server = McpServer(
        out=out,
        daemon=daemon,
        default_url=url,
        gateway_url=gateway_url,
        auth_token_env=auth_token_env,
        default_run_id=run_id,
        default_directory=directory,
        operator_stream=operator_stream,
        enable_operator_tools=enable_operator_tools,
        enable_operator_writes=enable_operator_writes,
    )
    server.serve(inp=inp)
