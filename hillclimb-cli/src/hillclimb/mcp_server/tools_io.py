"""Bounded operator MCP handlers for `run_list`, `run_wait`, `run_messages`, `run_output_read`, and `run_result`."""

from __future__ import annotations

import base64
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Optional
from uuid import UUID, uuid4

from ..client import Command, DaemonNotRunning, HillclimbError
from ..run_results import ATTEMPTS_AFTER_ERROR, RESULTS_SCHEMA, is_attempt_cursor, result_receipt
from ..settled_run import SettledRunSnapshot, read_settled_snapshot
from .failures import _preview_json_or_text, _read_cas_bytes
from .session import _TERMINAL_STATUSES, _RunSession
from .tools_evidence import _OperatorEvidenceMixin
from .evidence import EvidenceRefusal, EvidenceRefusalCode, parse_offset_cursor, run_reference
from .wire_ids import (
    MAX_INLINE_OUTPUT_BYTES,
    build_run_result_doc,
    build_run_snapshot,
    encode_wire_message_id,
    encode_wire_output_id,
    encode_wire_run_id,
    encode_wire_thread_id,
    map_status_to_state,
    now_rfc3339,
)

__all__ = ["_OperatorIoMixin"]

_OUTPUT_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("receipt.json", "application/json"),
    ("resolved_plan.json", "application/json"),
    ("RESEARCH_LOG.md", "text/markdown"),
    ("research_log.jsonl", "application/x-ndjson"),
    ("SWARM_BOARD.md", "text/markdown"),
    ("summary.json", "application/json"),
    ("events.jsonl", "application/x-ndjson"),
    ("messages.jsonl", "application/x-ndjson"),
    ("campaign.json", "application/json"),
)
_DEFAULT_OUTPUT_LIST_LIMIT = 50
_MAX_OUTPUT_LIST_LIMIT = 100
_ALLOWED_MESSAGE_KINDS = frozenset({"guidance", "directive", "reply"})


def _derive_op_id(operation_id: Optional[object]) -> UUID:
    if isinstance(operation_id, str) and operation_id.strip():
        raw = operation_id.strip()
        try:
            return UUID(raw)
        except ValueError:
            return UUID(bytes=hashlib.sha256(raw.encode("utf-8")).digest()[:16])
    return uuid4()


def _safe_run_dir(session: _RunSession, status: Mapping[str, object]) -> Optional[Path]:
    if session.directory is not None:
        return session.directory
    ar = session.autoresearch_session
    if ar is not None and getattr(ar, "directory", None) is not None:
        return Path(ar.directory)
    raw = status.get("directory")
    return Path(str(raw)) if isinstance(raw, str) and raw.strip() else None


class _OperatorIoMixin(_OperatorEvidenceMixin):
    """List, wait, messaging, output reading, and settled result handlers for `McpServer`."""

    _state_lock: threading.Lock
    _default_url: Optional[str]
    _runs: dict[str, _RunSession]

    def _resolve_session(
        self,
        *,
        run_id_value: Optional[object] = None,
        directory_value: Optional[object] = None,
    ) -> _RunSession:
        raise NotImplementedError

    def _read_settled_session(self, session: _RunSession) -> Optional[SettledRunSnapshot]:
        if session.base_url is not None:
            return None
        run_dir = session.directory or (session.run.directory if session.run is not None else None)
        if run_dir is None:
            return None
        run_uuid = UUID(session.run_id)
        settled = read_settled_snapshot(run_dir, run_uuid)
        if settled is not None:
            from ..proposer_guidance import (
                attach_proposer_guidance_fields,
                read_run_dir_proposer_guidance,
            )

            enriched_status = dict(settled.status)
            attach_proposer_guidance_fields(
                enriched_status,
                sources=[settled.receipt, read_run_dir_proposer_guidance(run_dir)],
            )
            return SettledRunSnapshot(
                run_id=settled.run_id,
                directory=settled.directory,
                status=enriched_status,
                visuals=settled.visuals,
                receipt=settled.receipt,
            )
        if (run_dir / "ledger.sqlite").is_file() or (run_dir / "fixture-summary.json").is_file():
            res, code = result_receipt(run_dir, run_uuid, daemon=self._daemon)
            if code == 0:
                summary = res.get("summary")
                if isinstance(summary, Mapping) and str(summary.get("status") or "") in _TERMINAL_STATUSES:
                    status_doc = dict(summary)
                    status_doc.setdefault("directory", str(run_dir))
                    status_doc.setdefault("source", "local_ledger")
                    visuals_doc: dict[str, Any] = {
                        "core": {
                            "summary_metrics": {
                                "dev": summary.get("dev"),
                                "heldout": summary.get("heldout"),
                            }
                        },
                        "algo": {"selected_policy": res.get("champion")},
                        "champion_policy_id": res.get("champion"),
                    }
                    return SettledRunSnapshot(
                        run_id=run_uuid,
                        directory=run_dir,
                        status=status_doc,
                        visuals=visuals_doc,
                        receipt=None,
                    )
        return None

    def _read_session_status(self, session: _RunSession) -> dict[str, object]:
        if session.autoresearch_session is not None:
            status = dict(session.autoresearch_session.snapshot_status())
        else:
            try:
                with session.open_client() as client:
                    status = dict(client.status())
            except DaemonNotRunning:
                settled = self._read_settled_session(session)
                if settled is None:
                    raise
                status = dict(settled.status)
        with session.lock:
            session.latest_status = status
        return status

    def _snapshot_for_session(self, session: _RunSession, status: Mapping[str, object]) -> dict[str, object]:
        with session.lock:
            labels = dict(session.labels)
            labels_rev = session.labels_revision
            limits_rev = session.limits_revision
            created_at = session.created_at
            plan = session.plan or (
                getattr(session.autoresearch_session, "plan", None)
                if session.autoresearch_session is not None
                else None
            )
        return build_run_snapshot(
            UUID(session.run_id),
            status,
            plan=plan,
            labels=labels,
            labels_revision=labels_rev,
            limits_revision=limits_rev,
            created_at=created_at,
        )

    def _tool_run_list(self, arguments: Mapping[str, object]) -> dict[str, object]:
        wanted_state = arguments.get("state")
        if wanted_state is not None and not isinstance(wanted_state, str):
            raise ValueError("state must be a string")
        limit = arguments.get("limit", 20)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")

        with self._state_lock:
            sessions = list(self._runs.values())
        if not sessions and self._default_url is not None:
            sessions = [self._resolve_session()]

        items: list[dict[str, object]] = []
        for session in sessions:
            status = self._read_session_status(session)
            snap = self._snapshot_for_session(session, status)
            if wanted_state is None or snap["state"] == wanted_state:
                items.append(snap)
        has_more = len(items) > limit
        return {"items": items[:limit], "has_more": has_more}

    def _tool_run_wait(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        raw_timeout = arguments.get("timeout_seconds", 30.0)
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
            raise ValueError("timeout_seconds must be a number between 0.05 and 50")
        timeout_sec = float(raw_timeout)
        if not 0.0 < timeout_sec <= 50.0:
            raise ValueError("timeout_seconds must be between 0.05 and 50")

        deadline = time.monotonic() + timeout_sec
        while True:
            status = self._read_session_status(session)
            raw_status = str(status.get("status") or "failed")
            state_name, terminal_status = map_status_to_state(
                raw_status, has_error=status.get("daemon_error") is not None
            )
            if terminal_status is not None:
                return {"outcome": "terminal", "run": self._snapshot_for_session(session, status)}
            if state_name == "paused":
                return {"outcome": "paused", "run": self._snapshot_for_session(session, status)}
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return {"outcome": "timeout", "run": self._snapshot_for_session(session, status)}
            step_wait = min(0.05, remaining)
            if session.autoresearch_session is not None:
                done_ev = getattr(session.autoresearch_session, "done_event", None)
                if isinstance(done_ev, threading.Event):
                    done_ev.wait(timeout=step_wait)
                else:
                    time.sleep(step_wait)
            else:
                with session.condition:
                    session.condition.wait(timeout=step_wait)

    def _load_messages(self, session: _RunSession, status: Mapping[str, object]) -> list[dict[str, object]]:
        with session.lock:
            items = [dict(m) for m in session.messages]
        if items:
            return items
        run_dir = _safe_run_dir(session, status)
        if run_dir is None:
            return []
        msg_file = run_dir / "messages.jsonl"
        if not msg_file.is_file() or msg_file.is_symlink():
            return []
        loaded: list[dict[str, object]] = []
        try:
            for line in msg_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                doc = json.loads(line)
                if isinstance(doc, Mapping):
                    loaded.append(dict(doc))
        except (OSError, ValueError):
            return []
        return loaded

    def _tool_run_messages(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        text = arguments.get("text")
        if text is not None:
            if not isinstance(text, str) or not text.strip() or "\x00" in text:
                raise ValueError("text must be a non-empty string without NUL bytes")
            if len(text.encode("utf-8")) > 8192:
                raise ValueError("text exceeds maximum length of 8192 bytes")
            kind = str(arguments.get("kind") or "guidance")
            if kind not in _ALLOWED_MESSAGE_KINDS:
                raise ValueError(f"kind must be one of {sorted(_ALLOWED_MESSAGE_KINDS)}")
            raw_op = arguments.get("operation_id")
            idem_key = raw_op.strip() if isinstance(raw_op, str) and raw_op.strip() else None
            if idem_key is not None:
                with session.lock:
                    cached = session.message_idempotency.get(idem_key)
                    if cached is not None:
                        return dict(cached)

            status = self._read_session_status(session)
            raw_status = str(status.get("status") or "")
            delivery_state = "accepted"
            op_id = _derive_op_id(idem_key)
            if session.autoresearch_session is None and raw_status not in _TERMINAL_STATUSES:
                try:
                    with session.open_client() as client:
                        client.command(
                            Command.STEER_PROPOSER,
                            value={"note": f"[{kind}] {text}"[:4096], "next_proposals": None},
                            op_id=op_id,
                            enqueue=True,
                        )
                    delivery_state = "delivered"
                except HillclimbError:
                    delivery_state = "accepted"

            run_uuid = UUID(session.run_id)
            now = now_rfc3339()
            with session.lock:
                seq = len(session.messages) + 1
                msg: dict[str, object] = {
                    "message_id": encode_wire_message_id(run_uuid, seq),
                    "run_id": encode_wire_run_id(run_uuid),
                    "thread_id": encode_wire_thread_id(run_uuid),
                    "author": "operator",
                    "kind": kind,
                    "sequence": seq,
                    "body": {"kind": "available", "text": text},
                    "state": {"kind": delivery_state},
                    "reply_to_message_id": arguments.get("reply_to_message_id"),
                    "created_at": now,
                }
                session.messages.append(msg)
                if idem_key is not None:
                    session.message_idempotency[idem_key] = dict(msg)

            run_dir = _safe_run_dir(session, status)
            if run_dir is not None and run_dir.is_dir():
                try:
                    with (run_dir / "messages.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(msg, separators=(",", ":")) + "\n")
                except OSError:
                    pass
            return dict(msg)

        raw_cursor = arguments.get("cursor")
        offset = 0
        if raw_cursor is not None:
            if not isinstance(raw_cursor, str) or not raw_cursor.strip().isdigit():
                raise ValueError("cursor must be a non-negative integer string")
            offset = int(raw_cursor.strip())
        limit = arguments.get("limit", 20)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")

        status = self._read_session_status(session)
        items = self._load_messages(session, status)
        page = items[offset : offset + limit]
        has_more = offset + limit < len(items)
        return {
            "items": page,
            "next_cursor": str(offset + len(page)) if has_more else None,
            "has_more": has_more,
        }

    def _champion_summary(self, session: _RunSession, status: Mapping[str, object]) -> dict[str, object]:
        if session.autoresearch_session is not None:
            return session.autoresearch_session.snapshot_champion()
        settled: Optional[SettledRunSnapshot] = None
        try:
            with session.open_client() as client:
                try:
                    visuals = dict(client.visuals())
                except HillclimbError as error:
                    if "HTTP 404" not in str(error):
                        raise
                    visuals = {}
        except DaemonNotRunning:
            settled = self._read_settled_session(session)
            if settled is None:
                raise
            visuals = dict(settled.visuals)

        core = visuals.get("core") if isinstance(visuals.get("core"), Mapping) else {}
        summary = core.get("summary_metrics") if isinstance(core.get("summary_metrics"), Mapping) else {}
        algo = visuals.get("algo") if isinstance(visuals.get("algo"), Mapping) else {}
        champion_id = (
            status.get("frozen_policy")
            or algo.get("selected_policy")
            or algo.get("champion")
            or algo.get("winner")
            or algo.get("incumbent_policy")
            or algo.get("best_base")
            or visuals.get("champion_policy_id")
        )
        if champion_id is None and isinstance(algo.get("frontier"), list) and algo["frontier"]:
            best = max(
                (pt for pt in algo["frontier"] if isinstance(pt, Mapping) and pt.get("scores")),
                key=lambda pt: sum(pt["scores"]) / len(pt["scores"]),
                default=None,
            )
            if best is not None:
                champion_id = best.get("policy") or best.get("policy_id")

        is_completed = str(status.get("status", "")) == "completed"
        heldout_score = summary.get("heldout") if is_completed else None
        if is_completed and heldout_score is None and status.get("heldout") is not None:
            heldout_score = status.get("heldout")
        val_score = summary.get("dev")
        if val_score is None and status.get("best_score") is not None:
            val_score = status.get("best_score")
        raw_spent = status.get("spent_micros")
        spent_usd: Optional[float] = (
            int(raw_spent) / 1_000_000.0
            if isinstance(raw_spent, (int, float)) and not isinstance(raw_spent, bool)
            else None
        )
        policy_preview: Optional[object] = visuals.get("champion_policy")
        if policy_preview is None and settled is not None and settled.receipt is not None:
            policy_preview = settled.receipt.get("best_candidate")
        run_dir = _safe_run_dir(session, status)
        if policy_preview is None and run_dir is not None and isinstance(champion_id, str):
            digest = champion_id.removeprefix("sha256:")
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                try:
                    policy_preview = _preview_json_or_text(_read_cas_bytes(run_dir, digest))
                except (OSError, ValueError):
                    policy_preview = None

        return {
            "run_id": session.run_id,
            "algorithm_id": status.get("algorithm_id"),
            "status": status.get("status"),
            "champion_policy_id": champion_id,
            "is_frozen": status.get("frozen_policy") is not None,
            "val_score": val_score,
            "heldout_score": heldout_score,
            "spent_usd": spent_usd,
            "policy_preview": policy_preview,
        }

    def _tool_run_result(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._resolve_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        if "projection" in arguments:
            if arguments["projection"] != RESULTS_SCHEMA:
                raise ValueError("Unknown run_result projection")
            if session.run is None:
                return {"schema_version": RESULTS_SCHEMA, "run_id": session.run_id,
                        "error": {"code": "projection_unavailable",
                                  "next_action": "Use --gateway-url for a gateway-owned run or --directory for a local run."}}
            after = arguments.get("attempts_after")
            if after is not None and not is_attempt_cursor(after):
                raise ValueError(ATTEMPTS_AFTER_ERROR)
            receipt, _ = result_receipt(session.run.directory, session.run.run_id, daemon=self._daemon,
                                        attempts_after=after)
            return receipt
        status = self._read_session_status(session)
        champion = self._champion_summary(session, status)
        allow_running = bool(arguments.get("include_champion_while_running", False))
        raw_status = str(status.get("status") or "failed")
        _, terminal_status = map_status_to_state(raw_status, has_error=status.get("daemon_error") is not None)
        if terminal_status is None and allow_running:
            return dict(champion)
        with session.lock:
            labels = dict(session.labels)
            labels_rev = session.labels_revision
            limits_rev = session.limits_revision
            created_at = session.created_at
            plan = session.plan or (
                getattr(session.autoresearch_session, "plan", None)
                if session.autoresearch_session is not None
                else None
            )
            receipt: Any = (
                getattr(session.autoresearch_session, "receipt", None)
                if session.autoresearch_session is not None
                else None
            )
        if receipt is None:
            settled = self._read_settled_session(session)
            if settled is not None and settled.receipt is not None:
                receipt = settled.receipt
        return build_run_result_doc(
            UUID(session.run_id),
            status,
            champion,
            plan=plan,
            receipt=receipt,
            labels=labels,
            labels_revision=labels_rev,
            limits_revision=limits_rev,
            created_at=created_at,
        )

    def _tool_run_output_read(self, arguments: Mapping[str, object]) -> dict[str, object]:
        session = self._scoped_session(
            run_id_value=arguments.get("run_id"),
            directory_value=arguments.get("directory"),
        )
        status = self._read_session_status(session)
        run_dir = _safe_run_dir(session, status)
        run_uuid = UUID(session.run_id)
        wire_run = encode_wire_run_id(run_uuid)

        entries: list[tuple[dict[str, object], Path]] = []
        if run_dir is not None and run_dir.is_dir():
            resolved_base = run_dir.resolve()
            for fname, media_type in _OUTPUT_CANDIDATES:
                fpath = run_dir / fname
                if not fpath.is_file() or fpath.is_symlink():
                    continue
                resolved = fpath.resolve()
                if not resolved.is_relative_to(resolved_base):
                    continue
                size_b = resolved.stat().st_size
                entries.append(
                    (
                        {
                            "output_id": encode_wire_output_id(run_uuid, fname),
                            "run_id": wire_run,
                            "name": fname,
                            "media_type": media_type,
                            "bytes": size_b,
                        },
                        resolved,
                    )
                )

        wanted_id = arguments.get("output_id")
        wanted_name = arguments.get("name")
        if wanted_id is None and wanted_name is None:
            start = parse_offset_cursor(arguments.get("cursor"), run_uuid=run_uuid)
            limit = arguments.get("limit", _DEFAULT_OUTPUT_LIST_LIMIT)
            if type(limit) is not int or not 1 <= limit <= _MAX_OUTPUT_LIST_LIMIT:
                raise ValueError(f"limit must be an integer between 1 and {_MAX_OUTPUT_LIST_LIMIT}")
            page = [meta for meta, _ in entries[start : start + limit]]
            has_more = start + limit < len(entries)
            return {
                "run": run_reference(run_uuid),
                "items": page,
                "next_cursor": str(start + len(page)) if has_more else None,
                "has_more": has_more,
            }

        clean_id = str(wanted_id).strip() if wanted_id is not None else None
        clean_name = str(wanted_name).strip() if wanted_name is not None else None
        for meta, fpath in entries:
            if (clean_id is not None and meta["output_id"] == clean_id) or (
                clean_name is not None and meta["name"] == clean_name
            ):
                return _read_output_page(meta, fpath, arguments)

        candidate_names = tuple(name for name, _ in _OUTPUT_CANDIDATES)
        if clean_id is not None:
            self._refuse_foreign_output(session, clean_id, candidate_names)
        known = (clean_name in candidate_names) or any(
            clean_id == encode_wire_output_id(run_uuid, name) for name in candidate_names
        )
        if known:
            raise EvidenceRefusal(
                EvidenceRefusalCode.OUTPUT_UNAVAILABLE,
                f"output {clean_id or clean_name} has not been written for run {wire_run}",
                "List outputs without output_id or name to see what is available now.",
                wire_run,
            )
        raise EvidenceRefusal(
            EvidenceRefusalCode.OUTPUT_NOT_FOUND,
            f"run {wire_run} has no output {clean_id or clean_name}; available={[m['name'] for m, _ in entries]}",
            "Pass an output_id or name returned by the output listing.",
            wire_run,
        )


def _read_output_page(
    meta: Mapping[str, object],
    fpath: Path,
    arguments: Mapping[str, object],
) -> dict[str, object]:
    """Read one byte-offset page of an output, pinned to the file's size and digest at read time."""
    offset = arguments.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    limit_bytes = arguments.get("limit_bytes", MAX_INLINE_OUTPUT_BYTES)
    if type(limit_bytes) is not int or not 1 <= limit_bytes <= MAX_INLINE_OUTPUT_BYTES:
        raise ValueError(f"limit_bytes must be an integer between 1 and {MAX_INLINE_OUTPUT_BYTES}")
    raw_bytes = fpath.read_bytes()
    total = len(raw_bytes)
    revision = {"bytes": total, "sha256": hashlib.sha256(raw_bytes).hexdigest()}
    clipped = raw_bytes[offset : offset + limit_bytes]
    page: dict[str, object] = {**meta, "offset": offset, "total_bytes": total, "revision": revision}
    try:
        text = _decode_utf8_prefix(clipped, at_end=offset + len(clipped) >= total)
    except UnicodeDecodeError:
        text = None
    if text is not None and (text or not clipped):
        consumed = len(text.encode("utf-8"))
        page.update({"encoding": "utf-8", "text": text})
    else:
        consumed = len(clipped)
        page.update({"encoding": "base64", "base64": base64.b64encode(clipped).decode("ascii")})
    end = offset + consumed
    truncated = end < total
    page.update({"truncated": truncated, "next_offset": end if truncated else None})
    return page


def _decode_utf8_prefix(chunk: bytes, *, at_end: bool) -> str:
    """Decode `chunk`, dropping at most 3 trailing bytes of a character split by the page boundary."""
    if at_end:
        return chunk.decode("utf-8")
    for trim in range(min(4, len(chunk))):
        try:
            return chunk[: len(chunk) - trim].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return chunk.decode("utf-8")
