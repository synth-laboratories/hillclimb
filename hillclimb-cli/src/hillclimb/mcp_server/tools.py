"""12-tool `run_*` operator MCP launch, query, event, failure, and dispatch handlers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
from typing import Optional
from uuid import UUID

from .. import launcher
from ..autoresearch.mcp_bridge import start_autoresearch_mcp_session, start_plan_mcp_session
from ..autoresearch.request import (
    is_autoresearch_algorithm, is_autoresearch_config_mapping, requested_autoresearch_admission,
)
from ..client import DaemonNotRunning, Event, HillclimbError, Run, launch
from ..settled_run import read_settled_events
from ..config_toml import (
    OptimizerConfig,
    compile_optimizer_toml_to_campaign,
    compile_plan_to_daemon_campaign,
    is_declarative_optimizer_toml,
    load_optimizer_toml,
)
from ..config_toml.compile import require_live_campaign
from ..target_admission import require_container_target_capabilities
from ..typed_errors import live_execution_required
from ..logs import HttpClient, format_event_line, validate_daemon_url
from ..removed_knobs import reject_plateau_rounds, reject_rounds
from ..request import (
    RUN_REQUEST_SCHEMA_V2,
    ExecutionMode,
    RequestRefusalError,
    load_run_request,
    plan_run,
    run_request_from_mapping,
)
from .capabilities import MCP_TOOL_NAMES, McpToolName, collect_capabilities
from .evidence import EvidenceToolName
from .harbor_tools import HarborToolName, harbor_list_document
from .failures import (
    _SEARCH_SPLITS,
    _inspect_ledger_failures,
    _inspect_visual_failures,
)
from .schemas import (
    SESSION_MCP_TOOL_NAMES,
    SessionToolName,
    _MAX_FAILURES_LIMIT,
    _MAX_TAIL_LIMIT,
    _tool_definitions,
    session_tool_definitions,
)
from .session import _JsonRpcError, _RunSession, _new_run_id, _parse_uuid
from .tools_control import _OperatorControlMixin
from .tools_io import _OperatorIoMixin
from .wire_ids import build_event_page
from ..typed_errors import ErrorCode

__all__ = [
    "MCP_TOOL_NAMES",
    "McpToolName",
    "SESSION_MCP_TOOL_NAMES",
    "SessionToolName",
    "_ToolsMixin",
    "_tool_definitions",
    "session_tool_definitions",
]



def _experimental_argument(arguments: Mapping[str, object]) -> bool:
    value = arguments.get("experimental", False)
    if type(value) is not bool:
        raise ValueError("experimental must be a boolean")
    return value


def _admit_mcp_launch(
    algorithm: Optional[str], document: Optional[Mapping[str, object]], *, experimental: bool
) -> None:
    """Admit a non-RunRequest launch; experimental algorithms need explicit opt-in."""
    requested = algorithm
    if document is not None and is_autoresearch_config_mapping(document):
        requested, document_opt_in = requested_autoresearch_admission(document)
        experimental = experimental or document_opt_in
    elif requested is None and document is not None:
        configured = document.get("algorithm_id") or document.get("algorithm")
        requested = configured if isinstance(configured, str) else None
    if requested is not None:
        launcher.require_shipped_algorithm(requested, experimental=experimental)

class _ToolsMixin(_OperatorIoMixin, _OperatorControlMixin):
    """Bounded 12-tool `run_*` operator and opt-in session-attach handlers mixed into ``McpServer``."""

    _state_lock: threading.Lock
    _daemon: str
    _default_url: Optional[str]
    _auth_token_env: Optional[str]
    _runs: dict[str, _RunSession]
    _sessions_root: Optional[Path]

    def _ensure_watcher(self, session: _RunSession) -> None:
        raise NotImplementedError

    def _handle_sse_event(self, session: _RunSession, frame: Event) -> None:
        raise NotImplementedError

    def _tool_run_capabilities(self, arguments: Mapping[str, object]) -> dict[str, object]:
        if arguments:
            raise ValueError("run_capabilities takes no arguments")
        return collect_capabilities(
            daemon=self._daemon,
            url=self._default_url,
            auth_token_env=self._auth_token_env,
        )

    def _tool_run_launch(
        self,
        arguments: Mapping[str, object],
        *,
        meta: Mapping[str, object],
    ) -> dict[str, object]:
        reject_rounds(arguments, "run_launch")
        reject_plateau_rounds(arguments, "run_launch")
        progress_token = arguments.get("progress_token")
        if progress_token is None:
            progress_token = meta.get("progressToken")
        if progress_token is not None and not isinstance(progress_token, (str, int)):
            raise ValueError("progressToken must be a string or integer")

        explicit_url = arguments.get("url")
        if explicit_url is not None and not isinstance(explicit_url, str):
            raise ValueError("url must be a string")

        req_obj = arguments.get("request")
        req_path = arguments.get("request_path")
        config_path = arguments.get("config_path")
        config_obj = arguments.get("config")
        top_proposer_guidance = arguments.get("proposer_guidance")
        exec_mode_raw = arguments.get("execution_mode")
        if exec_mode_raw not in (None, "live"):
            raise live_execution_required("Only live execution is supported.")
        dry_run = bool(arguments.get("dry_run", False))
        directory_raw = arguments.get("directory")
        directory = Path(str(directory_raw)).expanduser().resolve() if directory_raw is not None else None

        target_url = explicit_url
        if (
            target_url is None
            and self._default_url is not None
            and req_obj is None
            and req_path is None
            and config_path is None
            and config_obj is None
            and exec_mode_raw is None
        ):
            target_url = self._default_url

        if target_url is not None:
            clean_url, headers = validate_daemon_url(target_url, auth_token_env=self._auth_token_env)
            with HttpClient(clean_url, headers=headers) as client:
                status = dict(client.status())
            run_uuid = _parse_uuid(arguments.get("run_id") or status.get("run_id"), field_name="run_id")
            run_id_str = str(run_uuid)
            session = _RunSession(
                run_id=run_id_str,
                run=None,
                base_url=clean_url,
                headers=headers,
                directory=Path(str(status["directory"])) if status.get("directory") else directory,
                latest_status=status,
            )
            if progress_token is not None:
                session.progress_tokens.add(progress_token)
            with self._state_lock:
                existing = self._runs.get(run_id_str)
                if existing is not None:
                    session = existing
                    if progress_token is not None:
                        with session.lock:
                            session.progress_tokens.add(progress_token)
                else:
                    self._runs[run_id_str] = session
            self._ensure_watcher(session)
            return self._snapshot_for_session(session, status)

        is_v2_config = (
            isinstance(config_obj, Mapping)
            and config_obj.get("schema_version") == RUN_REQUEST_SCHEMA_V2
        )
        if req_obj is not None or req_path is not None or is_v2_config:
            if req_obj is not None and req_path is not None:
                raise ValueError("Specify either request or request_path, not both")
            try:
                if req_path is not None:
                    p_resolved = Path(str(req_path)).expanduser().resolve()
                    v2_req = load_run_request(p_resolved)
                    base_dir: Optional[Path] = p_resolved.parent
                else:
                    src_map = req_obj if req_obj is not None else config_obj
                    if not isinstance(src_map, Mapping):
                        raise ValueError("request must be an object")
                    v2_req = run_request_from_mapping(src_map)
                    base_dir = directory
                if v2_req.execution_mode is not ExecutionMode.LIVE:
                    raise live_execution_required("Only live execution is supported. Set execution_mode='live' in the run request.")
                if arguments.get("random_seed") is not None:
                    v2_req = replace(v2_req, random_seed=int(arguments["random_seed"]))  # type: ignore[arg-type]
                if top_proposer_guidance is not None:
                    from ..proposer_guidance import resolve_proposer_guidance_conflict

                    merged_pg = resolve_proposer_guidance_conflict(
                        top_proposer_guidance,
                        v2_req.proposer_guidance,
                        top_field="proposer_guidance",
                        nested_field="request.proposer_guidance",
                    )
                    v2_req = replace(v2_req, proposer_guidance=merged_pg)
                if _experimental_argument(arguments):
                    v2_req = replace(v2_req, experimental=True)
                resolved_plan = plan_run(v2_req, base_dir=base_dir, interactive_tty=True)
            except RequestRefusalError as refusal:
                if isinstance(refusal.__cause__, launcher.ReleaseAlgorithmRefusal):
                    raise refusal.__cause__
                raise  # The protocol layer renders the typed code, violations and next_action.

            if dry_run:
                return {"dry_run": True, "plan": resolved_plan.to_dict()}

            run_uuid = (
                _parse_uuid(arguments["run_id"], field_name="run_id", require_v7=True)
                if "run_id" in arguments
                else _new_run_id()
            )
            run_id_str = str(run_uuid)
            run = Run.locate(run_uuid, directory)
            labels = dict(v2_req.labels) if v2_req.labels else {}

            if resolved_plan.engine_family == "autoresearch":
                session = _RunSession(
                    run_id=run_id_str,
                    run=run,
                    base_url=None,
                    headers={},
                    directory=directory or run.directory,
                    plan=resolved_plan,
                    labels=labels,
                )
                if progress_token is not None:
                    session.progress_tokens.add(progress_token)
                with self._state_lock:
                    self._runs[run_id_str] = session

                def _emit_plan_ev(ev: dict[str, object]) -> None:
                    self._handle_sse_event(session, Event(seq=int(ev.get("seq", 0)), envelope=ev))

                try:
                    ar_sess = start_plan_mcp_session(
                        resolved_plan,
                        run_id=run_id_str,
                        directory=directory or run.directory,
                        on_event=_emit_plan_ev,
                    )
                except (HillclimbError, ValueError, OSError, RuntimeError, TypeError):
                    with self._state_lock:
                        self._runs.pop(run_id_str, None)
                    raise
                with session.lock:
                    session.autoresearch_session = ar_sess
                    session.latest_status = ar_sess.snapshot_status()
                return self._snapshot_for_session(session, session.latest_status)

            campaign = compile_plan_to_daemon_campaign(resolved_plan, run_id=run_uuid)
            require_container_target_capabilities(campaign)
            with ExitStack() as stack:
                run.directory.parent.mkdir(parents=True, exist_ok=True)
                temp = stack.enter_context(
                    tempfile.NamedTemporaryFile(mode="w+", dir=run.directory.parent, suffix=".json")
                )
                temp.write(json.dumps(campaign))
                temp.flush()
                status = dict(
                    launch(
                        run,
                        daemon=self._daemon,
                        mode="run",
                        config=Path(temp.name),
                        tick_millis=arguments.get("tick_millis"),  # type: ignore[arg-type]
                    )
                )
            session = _RunSession(
                run_id=run_id_str,
                run=run,
                base_url=None,
                headers={},
                directory=run.directory,
                latest_status=status,
                plan=resolved_plan,
                labels=labels,
            )
            if progress_token is not None:
                session.progress_tokens.add(progress_token)
            with self._state_lock:
                self._runs[run_id_str] = session
            self._ensure_watcher(session)
            return self._snapshot_for_session(session, status)

        if config_path is None and config_obj is None:
            raise RequestRefusalError(
                "specify request, request_path, config, config_path, or url",
                code=ErrorCode.MISSING_RUN_REQUEST, field="request",
            )

        run_uuid = (
            _parse_uuid(arguments["run_id"], field_name="run_id", require_v7=True)
            if "run_id" in arguments
            else _new_run_id()
        )
        run = Run.locate(run_uuid, directory)
        algorithm = arguments.get("algorithm")
        if algorithm is not None:
            if not isinstance(algorithm, str) or algorithm not in launcher.ALGORITHM_CHOICES:
                raise ValueError(f"Unsupported algorithm {algorithm!r}")
            algorithm = launcher.canonical_algorithm(algorithm)

        seed = arguments.get("random_seed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("random_seed must be a non-negative integer")
        tick_millis = arguments.get("tick_millis")

        ar_doc: Optional[dict[str, object]] = None
        ar_path: Optional[Path] = None
        if config_path is not None and config_obj is not None:
            raise ValueError("Specify either config_path or config, not both")
        if config_path is not None:
            ar_path = Path(str(config_path)).expanduser().resolve()
            ar_doc = launcher.read_config(ar_path)
            if ar_doc.get("schema_version") == RUN_REQUEST_SCHEMA_V2:
                return self._tool_run_launch(
                    {
                        **{k: v for k, v in arguments.items() if k != "config_path"},
                        "request_path": str(ar_path),
                    },
                    meta=meta,
                )
        elif config_obj is not None:
            if not isinstance(config_obj, Mapping):
                raise ValueError("config must be an object")
            ar_doc = dict(config_obj)
        if ar_doc is not None:
            require_live_campaign(ar_doc)
        _admit_mcp_launch(algorithm, ar_doc, experimental=_experimental_argument(arguments))

        if is_autoresearch_algorithm(algorithm) or (
            ar_doc is not None and is_autoresearch_config_mapping(ar_doc)
        ):
            run_id_str = str(run_uuid)
            session = _RunSession(
                run_id=run_id_str,
                run=run,
                base_url=None,
                headers={},
                directory=directory or run.directory,
            )
            if progress_token is not None:
                session.progress_tokens.add(progress_token)
            with self._state_lock:
                self._runs[run_id_str] = session

            def _emit_ar(ev: dict[str, object]) -> None:
                self._handle_sse_event(session, Event(seq=int(ev.get("seq", 0)), envelope=ev))

            try:
                ar_session = start_autoresearch_mcp_session(
                    run_id=run_id_str,
                    config_doc=ar_doc,
                    config_path=ar_path,
                    algorithm=algorithm,
                    directory=directory or run.directory,
                    loopback=False,
                    on_event=_emit_ar,
                )
            except (HillclimbError, ValueError, OSError, RuntimeError, TypeError):
                with self._state_lock:
                    self._runs.pop(run_id_str, None)
                raise
            with session.lock:
                session.autoresearch_session = ar_session
                session.latest_status = ar_session.snapshot_status()
            return self._snapshot_for_session(session, session.latest_status)

        with ExitStack() as stack:
            resolved_cfg_path: Optional[Path] = None
            if ar_doc is not None:
                if ar_path is not None and is_declarative_optimizer_toml(ar_doc):
                    opt_cfg = load_optimizer_toml(ar_path)
                    campaign = compile_optimizer_toml_to_campaign(
                        opt_cfg, run_id=run_uuid, seed_override=seed
                    )
                elif is_declarative_optimizer_toml(ar_doc):
                    opt_cfg = OptimizerConfig.from_mapping(ar_doc)
                    campaign = compile_optimizer_toml_to_campaign(
                        opt_cfg, run_id=run_uuid, seed_override=seed
                    )
                else:
                    campaign = dict(ar_doc)
                if top_proposer_guidance is not None:
                    from ..proposer_guidance import resolve_proposer_guidance_conflict

                    merged_pg = resolve_proposer_guidance_conflict(
                        top_proposer_guidance,
                        campaign.get("proposer_guidance"),
                        top_field="proposer_guidance",
                        nested_field="config.proposer_guidance",
                    )
                    if merged_pg is not None:
                        campaign["proposer_guidance"] = merged_pg.to_dict()
                from ..proposer_guidance import normalize_campaign_proposer_guidance

                normalize_campaign_proposer_guidance(campaign)
                campaign["run_id"] = str(run_uuid)
                require_container_target_capabilities(campaign)
                run.directory.parent.mkdir(parents=True, exist_ok=True)
                temp = stack.enter_context(
                    tempfile.NamedTemporaryFile(mode="w+", dir=run.directory.parent, suffix=".json")
                )
                temp.write(json.dumps(campaign))
                temp.flush()
                resolved_cfg_path = Path(temp.name)
                algorithm = None
                seed = None
            status = dict(
                launch(
                    run,
                    daemon=self._daemon,
                    mode="run",
                    algorithm=algorithm,
                    seed=seed,
                    config=resolved_cfg_path,
                    tick_millis=tick_millis if type(tick_millis) is int else None,
                )
            )

        run_id_str = str(run_uuid)
        session = _RunSession(
            run_id=run_id_str,
            run=run,
            base_url=None,
            headers={},
            directory=run.directory,
            latest_status=status,
        )
        if progress_token is not None:
            session.progress_tokens.add(progress_token)
        with self._state_lock:
            self._runs[run_id_str] = session
        self._ensure_watcher(session)
        return self._snapshot_for_session(session, status)

    def _tool_run_get(
        self,
        arguments: Mapping[str, object],
        *,
        meta: Mapping[str, object],
    ) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        progress_token = meta.get("progressToken")
        if isinstance(progress_token, (str, int)):
            with session.lock:
                session.progress_tokens.add(progress_token)
        status = self._read_session_status(session)
        return self._snapshot_for_session(session, status)

    def _tail_raw(
        self,
        session: _RunSession,
        *,
        after_seq: int,
        limit: int,
    ) -> dict[str, object]:
        if session.autoresearch_session is not None:
            return session.autoresearch_session.tail_events(after_seq=after_seq, limit=limit)
        try:
            with session.open_client() as client:
                status = dict(client.status())
                server_seq = status.get("event_seq")
                target_seq = int(server_seq) if isinstance(server_seq, int) else None
                if target_seq is not None and after_seq >= target_seq:
                    return {
                        "run_id": session.run_id,
                        "after_seq": after_seq,
                        "events": [],
                        "next_seq": after_seq,
                        "has_more": False,
                    }
                with session.condition:
                    watcher_alive = session.watcher_thread is not None and session.watcher_thread.is_alive()
                    if watcher_alive and target_seq is not None:
                        desired_seq = min(target_seq, after_seq + limit)
                        if session.cursor < desired_seq:
                            session.condition.wait(timeout=0.5)
                    buffered = [dict(ev) for ev in session.events if int(ev.get("seq", 0)) > after_seq]
                    earliest_buffered = int(session.events[0]["seq"]) if session.events else None
                if buffered and (earliest_buffered is None or after_seq + 1 >= earliest_buffered):
                    page = buffered[:limit]
                else:
                    page = []
                    for frame in client.event_frames(after_seq=after_seq):
                        if frame is None:
                            if target_seq is None or len(page) > 0:
                                break
                            continue
                        item = dict(frame.envelope)
                        item["seq"] = frame.seq
                        page.append(item)
                        if len(page) >= limit or (target_seq is not None and target_seq > 0 and frame.seq >= target_seq):
                            break
        except DaemonNotRunning:
            settled = self._read_settled_session(session)
            if settled is None:
                raise
            settled_events = read_settled_events(settled.directory, UUID(session.run_id), after_seq=after_seq)
            page = [{**dict(ev.envelope), "seq": ev.seq} for ev in settled_events[:limit]]
            target_seq = settled_events[-1].seq if settled_events else after_seq
        formatted = [{**item, "formatted": format_event_line(item)} for item in page]
        next_seq = int(formatted[-1]["seq"]) if formatted else after_seq
        has_more = target_seq is not None and next_seq < target_seq
        return {
            "run_id": session.run_id,
            "after_seq": after_seq,
            "events": formatted,
            "next_seq": next_seq,
            "has_more": has_more,
        }

    def _tool_run_events(
        self,
        arguments: Mapping[str, object],
        *,
        meta: Mapping[str, object],
    ) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        raw_cursor = arguments.get("cursor")
        after_seq = arguments.get("after_seq", 0)
        if raw_cursor is not None:
            if not isinstance(raw_cursor, str) or not raw_cursor.strip().isdigit():
                raise ValueError("cursor must be a non-negative integer string")
            after_seq = int(raw_cursor.strip())
        if type(after_seq) is not int or after_seq < 0:
            raise ValueError("after_seq must be a non-negative integer")
        limit = arguments.get("limit", 20)
        if type(limit) is not int or not 1 <= limit <= _MAX_TAIL_LIMIT:
            raise ValueError(f"limit must be an integer between 1 and {_MAX_TAIL_LIMIT}")

        progress_token = meta.get("progressToken")
        if isinstance(progress_token, (str, int)):
            with session.lock:
                session.progress_tokens.add(progress_token)
        tail = self._tail_raw(session, after_seq=after_seq, limit=limit)
        return build_event_page(UUID(session.run_id), tail)

    def _tool_run_failures(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        policy_id = arguments.get("policy_id")
        if policy_id is not None and (not isinstance(policy_id, str) or not policy_id.strip()):
            raise ValueError("policy_id must be a non-empty string")
        limit = arguments.get("limit", 10)
        if type(limit) is not int or not 1 <= limit <= _MAX_FAILURES_LIMIT:
            raise ValueError(f"limit must be an integer between 1 and {_MAX_FAILURES_LIMIT}")

        if session.autoresearch_session is not None:
            ar_session = session.autoresearch_session
            run_dir = session.directory or ar_session.directory
            if run_dir is not None and (run_dir / "ledger.sqlite").is_file():
                failures = _inspect_ledger_failures(run_dir, policy_id=policy_id, limit=limit)
            else:
                tail = ar_session.tail_events(after_seq=0, limit=200)
                failures = []
                for ev in tail.get("events", []):
                    if not isinstance(ev, Mapping) or ev.get("split") == "final_test":
                        continue
                    ev_pol = ev.get("policy_id") or ev.get("child")
                    if policy_id is not None and ev_pol != policy_id:
                        continue
                    if any(tok in str(ev.get("kind") or "") for tok in ("fail", "reject", "error", "dead_end", "abort", "disqualif")):
                        failures.append(dict(ev))
            return {
                "run_id": session.run_id,
                "policy_id": policy_id,
                "splits": sorted(_SEARCH_SPLITS),
                "failures": failures[:limit],
                "count": min(len(failures), limit),
            }

        try:
            with session.open_client() as client:
                status = dict(client.status())
                run_dir = session.directory or (
                    Path(str(status["directory"])) if status.get("directory") else None
                )
                if run_dir is not None and (run_dir / "ledger.sqlite").is_file():
                    failures = _inspect_ledger_failures(run_dir, policy_id=policy_id, limit=limit)
                else:
                    try:
                        visuals = client.visuals()
                    except HillclimbError as error:
                        if "HTTP 404" not in str(error):
                            raise
                        visuals = {}
                    failures = _inspect_visual_failures(visuals, policy_id=policy_id, limit=limit)
        except DaemonNotRunning:
            settled = self._read_settled_session(session)
            if settled is None:
                raise
            if (settled.directory / "ledger.sqlite").is_file():
                failures = _inspect_ledger_failures(settled.directory, policy_id=policy_id, limit=limit)
            else:
                settled_events = read_settled_events(settled.directory, UUID(session.run_id), after_seq=0)
                failures = []
                for ev in settled_events:
                    row = ev.envelope
                    if not isinstance(row, Mapping) or row.get("split") == "final_test":
                        continue
                    ev_pol = row.get("policy_id") or row.get("child")
                    if policy_id is not None and ev_pol != policy_id:
                        continue
                    if any(tok in str(row.get("kind") or "") for tok in ("fail", "reject", "error", "dead_end", "abort", "disqualif")):
                        failures.append(dict(row))
        return {
            "run_id": session.run_id,
            "policy_id": policy_id,
            "splits": sorted(_SEARCH_SPLITS),
            "failures": failures[:limit],
            "count": min(len(failures), limit),
        }

    def _tool_session_list(self, arguments: Mapping[str, object]) -> dict[str, object]:
        from ..tui.session_attach import list_live_sessions

        unknown = set(arguments) - {"limit"}
        if unknown:
            raise ValueError(f"session_list received unsupported arguments: {', '.join(sorted(unknown))}")
        limit = arguments.get("limit", 20)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        sessions = list_live_sessions(limit=limit, root=self._sessions_root)
        return {
            "sessions": [item.to_dict() for item in sessions],
            "count": len(sessions),
        }

    def _tool_session_read_transcript(self, arguments: Mapping[str, object]) -> dict[str, object]:
        from ..tui.session_attach import read_live_transcript

        unknown = set(arguments) - {"session_id", "after_cursor", "limit"}
        if unknown:
            raise ValueError(
                f"session_read_transcript received unsupported arguments: {', '.join(sorted(unknown))}"
            )
        session_id = arguments.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        raw_cursor = arguments.get("after_cursor", 0)
        if not isinstance(raw_cursor, (int, str)) or isinstance(raw_cursor, bool):
            raise ValueError("after_cursor must be a non-negative integer or integer string")
        limit = arguments.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_TAIL_LIMIT:
            raise ValueError(f"limit must be an integer between 1 and {_MAX_TAIL_LIMIT}")
        page = read_live_transcript(
            session_id,
            after_cursor=raw_cursor,
            limit=limit,
            root=self._sessions_root,
        )
        return page.to_dict()

    def _tool_session_submit_prompt(self, arguments: Mapping[str, object]) -> dict[str, object]:
        from ..tui.session_attach import submit_live_prompt

        unknown = set(arguments) - {"session_id", "prompt", "author", "client_id", "operation_id"}
        if unknown:
            raise ValueError(
                f"session_submit_prompt received unsupported arguments: {', '.join(sorted(unknown))}"
            )
        session_id = arguments.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        author = arguments.get("author")
        if not isinstance(author, str) or not author.strip():
            raise ValueError("author must be a non-empty string")
        client_id = arguments.get("client_id")
        if client_id is not None and (not isinstance(client_id, str) or not client_id.strip()):
            raise ValueError("client_id must be a non-empty string when provided")
        operation_id = arguments.get("operation_id")
        if operation_id is not None and (not isinstance(operation_id, str) or not operation_id.strip()):
            raise ValueError("operation_id must be a non-empty string when provided")
        receipt = submit_live_prompt(
            session_id,
            prompt=prompt,
            author=author,
            client_id=client_id,
            operation_id=operation_id,
            root=self._sessions_root,
        )
        return receipt.to_dict()

    def _call_tool(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        meta: Mapping[str, object],
    ) -> dict[str, object]:
        dispatch: dict[str, Callable[[], dict[str, object]]] = {
            McpToolName.CAPABILITIES.value: lambda: self._tool_run_capabilities(arguments),
            McpToolName.LAUNCH.value: lambda: self._tool_run_launch(arguments, meta=meta),
            McpToolName.GET.value: lambda: self._tool_run_get(arguments, meta=meta),
            McpToolName.LIST.value: lambda: self._tool_run_list(arguments),
            McpToolName.WAIT.value: lambda: self._tool_run_wait(arguments),
            McpToolName.CONTROL.value: lambda: self._tool_run_control(arguments),
            McpToolName.FORK.value: lambda: self._tool_run_fork(arguments),
            McpToolName.MESSAGES.value: lambda: self._tool_run_messages(arguments),
            McpToolName.EVENTS.value: lambda: self._tool_run_events(arguments, meta=meta),
            McpToolName.FAILURES.value: lambda: self._tool_run_failures(arguments),
            McpToolName.RESULT.value: lambda: self._tool_run_result(arguments),
            McpToolName.OUTPUT_READ.value: lambda: self._tool_run_output_read(arguments),
            EvidenceToolName.READ_RESEARCH_LOG.value: lambda: self._tool_read_research_log(arguments),
            EvidenceToolName.COMPARE_RUNS.value: lambda: self._tool_compare_runs(arguments),
            HarborToolName.LIST.value: lambda: harbor_list_document(arguments),
            SessionToolName.LIST.value: lambda: self._tool_session_list(arguments),
            SessionToolName.READ_TRANSCRIPT.value: lambda: self._tool_session_read_transcript(arguments),
            SessionToolName.SUBMIT_PROMPT.value: lambda: self._tool_session_submit_prompt(arguments),
        }
        handler = dispatch.get(name)
        if handler is not None:
            return handler()
        raise _JsonRpcError(-32602, f"Unknown tool: {name}")
