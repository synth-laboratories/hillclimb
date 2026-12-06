"""Run log protocol (`hillclimb.run-log.v1`): live mirror, normalized records, bounded search.

Every hillclimb algorithm run owns one run directory. Its logs are plain files at fixed,
discoverable paths; this module is the single reader that turns them into normalized records
an agent can search while the run is live or after it settles.

Layout (relative to the run directory)::

    events.jsonl                                   runner/events
    work/<slot>/<provider>_trial/agent/codex.txt   agent/<slot>
    work/<slot>/<provider>_trial/verifier/test_stdout.txt   verifier/<slot>/stdout
    work/<slot>/<provider>_trial/verifier/error.txt         verifier/<slot>/error
    work/<slot>/<provider>_trial/verifier/research_events.jsonl  verifier/<slot>/events
    logs/<name>.jsonl                              emit/<name>   (any algorithm, via `RunLogEmitter`)

The agent stream is mirrored to the host while the slot runs (`start_agent_log_mirror`), so
search sees in-flight work, not only settled slots.

SynthStyle:
- `one_authoritative_source`: raw files are the source; records are derived at read time.
- `missing_measurement_is_never_zero`: absent exit codes and timestamps stay `None`.
- Bounded everything: result counts, snippet sizes, and scanned bytes are capped.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
import shlex
import threading
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "RUN_LOG_SCHEMA",
    "AgentLogMirror",
    "LogKind",
    "LogSource",
    "LogStream",
    "RunLogEmitter",
    "RunLogRecord",
    "list_run_log_streams",
    "search_run_logs",
    "start_agent_log_mirror",
]

RUN_LOG_SCHEMA = "hillclimb.run-log.v1"

_LOGGER = logging.getLogger(__name__)

SEARCH_LIMIT_MAX = 200
SEARCH_LIMIT_DEFAULT = 40
SNIPPET_CHARS_MAX = 2_000
SNIPPET_CHARS_DEFAULT = 400
STREAM_SCAN_BYTES_MAX = 64 * 1024 * 1024
MIRROR_CHUNK_LINES = 4_000

_SLOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_EMIT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SHELL_WRAPPERS = ("/bin/bash -lc ", "/bin/bash -c ", "bash -lc ", "bash -c ", "/bin/sh -c ", "sh -c ")


class LogSource(StrEnum):
    """Which part of a run produced a record."""

    RUNNER = "runner"
    AGENT = "agent"
    VERIFIER = "verifier"
    EMIT = "emit"


class LogKind(StrEnum):
    """Normalized record kinds across all sources."""

    EVENT = "event"
    COMMAND = "command"
    MESSAGE = "message"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    FILE_CHANGE = "file_change"
    ERROR = "error"
    USAGE = "usage"
    TEXT = "text"


@dataclass(frozen=True, slots=True)
class LogStream:
    """One discoverable log file inside a run directory."""

    stream_id: str
    source: LogSource
    slot: Optional[str]
    path: Path
    size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream": self.stream_id,
            "source": self.source.value,
            "slot": self.slot,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class RunLogRecord:
    """One normalized log record. `line` is the 1-based source line and the resume cursor."""

    stream: str
    source: LogSource
    slot: Optional[str]
    line: int
    kind: LogKind
    text: str
    timestamp: Optional[str] = None
    status: Optional[str] = None
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self, *, snippet: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stream": self.stream,
            "source": self.source.value,
            "slot": self.slot,
            "line": self.line,
            "kind": self.kind.value,
            "text": snippet,
        }
        if self.timestamp is not None:
            out["timestamp"] = self.timestamp
        if self.status is not None:
            out["status"] = self.status
        if self.data:
            out["data"] = dict(self.data)
        return out


# ---------------------------------------------------------------------------
# Stream discovery
# ---------------------------------------------------------------------------


def _stat_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def list_run_log_streams(run_dir: Path) -> tuple[LogStream, ...]:
    """Discover every log stream under `run_dir` in a stable order. Never follows caller paths."""
    root = Path(run_dir)
    streams: list[LogStream] = []
    events = root / "events.jsonl"
    if events.is_file():
        streams.append(LogStream("runner/events", LogSource.RUNNER, None, events, _stat_size(events)))
    emit_dir = root / "logs"
    if emit_dir.is_dir():
        for path in sorted(emit_dir.glob("*.jsonl")):
            if _EMIT_NAME_RE.fullmatch(path.stem) and path.is_file():
                streams.append(
                    LogStream(f"emit/{path.stem}", LogSource.EMIT, None, path, _stat_size(path))
                )
    work = root / "work"
    if work.is_dir():
        for slot_dir in sorted(p for p in work.iterdir() if p.is_dir()):
            slot = slot_dir.name
            if not _SLOT_NAME_RE.fullmatch(slot):
                continue
            for trial in sorted(p for p in slot_dir.glob("*_trial") if p.is_dir()):
                agent_log = trial / "agent" / "codex.txt"
                if agent_log.is_file():
                    streams.append(
                        LogStream(f"agent/{slot}", LogSource.AGENT, slot, agent_log, _stat_size(agent_log))
                    )
                for fname, suffix in (
                    ("test_stdout.txt", "stdout"),
                    ("error.txt", "error"),
                    ("research_events.jsonl", "events"),
                ):
                    vpath = trial / "verifier" / fname
                    if vpath.is_file():
                        streams.append(
                            LogStream(
                                f"verifier/{slot}/{suffix}",
                                LogSource.VERIFIER,
                                slot,
                                vpath,
                                _stat_size(vpath),
                            )
                        )
    return tuple(streams)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def _unwrap_shell(cmd: str) -> str:
    cleaned = cmd.strip()
    for prefix in _SHELL_WRAPPERS:
        if cleaned.startswith(prefix):
            inner = cleaned[len(prefix):].strip()
            if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in {"'", '"'}:
                inner = inner[1:-1]
            return inner
    return cleaned


def _short_json(value: Any, limit: int = 600) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tool_result_text(result: Any) -> str:
    if isinstance(result, Mapping):
        content = result.get("content")
        if isinstance(content, list):
            parts = [
                str(c.get("text"))
                for c in content
                if isinstance(c, Mapping) and isinstance(c.get("text"), str)
            ]
            if parts:
                return "\n".join(parts)
    return _short_json(result) if result is not None else ""


def _codex_item_record(
    item: Mapping[str, Any], *, base: dict[str, Any], status: str
) -> Optional[RunLogRecord]:
    itype = item.get("type")
    if itype == "command_execution":
        cmd = _unwrap_shell(str(item.get("command") or ""))
        output = str(item.get("aggregated_output") or "")
        exit_code = item.get("exit_code")
        data: dict[str, Any] = {"command": cmd[:400]}
        if isinstance(exit_code, int) and not isinstance(exit_code, bool):
            data["exit_code"] = exit_code
        text = f"$ {cmd}" + (f"\n{output}" if output else "")
        return RunLogRecord(kind=LogKind.COMMAND, text=text, status=status, data=data, **base)
    if itype == "agent_message":
        return RunLogRecord(kind=LogKind.MESSAGE, text=str(item.get("text") or ""), status=status, **base)
    if itype == "reasoning":
        return RunLogRecord(kind=LogKind.REASONING, text=str(item.get("text") or ""), status=status, **base)
    if itype == "mcp_tool_call":
        server = str(item.get("server") or "")
        tool = str(item.get("tool") or "")
        args = _short_json(item.get("arguments"), 300)
        err = item.get("error")
        result = _tool_result_text(item.get("result"))
        text = f"{server}.{tool}({args})" + (f"\n{result}" if result else "")
        if err:
            text += f"\nerror: {_short_json(err, 400)}"
        return RunLogRecord(
            kind=LogKind.TOOL_CALL,
            text=text,
            status="failed" if err else status,
            data={"server": server, "tool": tool},
            **base,
        )
    if itype == "file_change":
        changes = item.get("changes")
        paths: list[str] = []
        if isinstance(changes, list):
            for ch in changes[:50]:
                if isinstance(ch, Mapping) and ch.get("path"):
                    paths.append(f"{ch.get('kind') or 'update'} {ch['path']}")
        return RunLogRecord(
            kind=LogKind.FILE_CHANGE, text="\n".join(paths) or _short_json(item), status=status, **base
        )
    if itype == "error":
        return RunLogRecord(kind=LogKind.ERROR, text=str(item.get("message") or ""), status=status, **base)
    if itype in {"web_search", "todo_list"}:
        return RunLogRecord(kind=LogKind.TOOL_CALL, text=_short_json(item), status=status, data={"tool": itype}, **base)
    return None


def _normalize_codex_line(raw: str, *, base: dict[str, Any]) -> tuple[Optional[RunLogRecord], Optional[str]]:
    """Return `(record, started_item_id)`; started items are held until completion."""
    stripped = raw.strip()
    if not stripped:
        return None, None
    if not stripped.startswith("{"):
        return RunLogRecord(kind=LogKind.TEXT, text=stripped, **base), None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return RunLogRecord(kind=LogKind.TEXT, text=stripped, **base), None
    if not isinstance(obj, Mapping):
        return None, None
    etype = obj.get("type")
    item = obj.get("item")
    if etype == "item.completed" and isinstance(item, Mapping):
        return _codex_item_record(item, base=base, status="completed"), None
    if etype == "item.started" and isinstance(item, Mapping):
        return _codex_item_record(item, base=base, status="in_progress"), str(item.get("id") or "")
    if etype == "error":
        return RunLogRecord(kind=LogKind.ERROR, text=str(obj.get("message") or ""), **base), None
    if etype == "turn.failed":
        err = obj.get("error")
        msg = err.get("message") if isinstance(err, Mapping) else err
        return RunLogRecord(kind=LogKind.ERROR, text=str(msg or "turn failed"), status="failed", **base), None
    if etype == "turn.completed":
        usage = obj.get("usage") if isinstance(obj.get("usage"), Mapping) else {}
        keys = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")
        data = {k: usage[k] for k in keys if isinstance(usage.get(k), int)}
        text = " ".join(f"{k}={v}" for k, v in data.items()) or "turn completed"
        return RunLogRecord(kind=LogKind.USAGE, text=text, data=data, **base), None
    return None, None


def _event_record(obj: Mapping[str, Any], *, base: dict[str, Any]) -> RunLogRecord:
    kind = str(obj.get("kind") or obj.get("type") or "event")
    skip = {"kind", "type", "run_id", "seq", "timestamp_utc", "timestamp", "live_slots", "algorithm_id", "topology"}
    fields = {k: v for k, v in obj.items() if k not in skip and isinstance(v, (str, int, float, bool))}
    text = kind + ("  " + " ".join(f"{k}={v}" for k, v in fields.items()) if fields else "")
    ts = obj.get("timestamp_utc") or obj.get("timestamp")
    severity = str(obj.get("severity") or "")
    is_err = "fail" in kind or "error" in kind or severity == "error"
    return RunLogRecord(
        kind=LogKind.ERROR if is_err else LogKind.EVENT,
        text=text,
        timestamp=str(ts) if ts else None,
        data={"event": kind},
        **base,
    )


_LOG_KIND_VALUES = frozenset(k.value for k in LogKind)


def _emit_record(obj: Mapping[str, Any], *, base: dict[str, Any]) -> RunLogRecord:
    """Normalize a `RunLogEmitter` line: its `kind` is a `LogKind` when valid, else `event`."""
    raw_kind = str(obj.get("kind") or "event")
    custom = raw_kind not in _LOG_KIND_VALUES
    if not custom:
        kind = LogKind(raw_kind)
    else:
        is_err = "fail" in raw_kind or "error" in raw_kind or str(obj.get("severity") or "") == "error"
        kind = LogKind.ERROR if is_err else LogKind.EVENT
    skip = {"schema", "kind", "message", "timestamp_utc", "timestamp"}
    fields = {k: v for k, v in obj.items() if k not in skip and isinstance(v, (str, int, float, bool))}
    message = str(obj.get("message") or raw_kind)
    if custom and message != raw_kind:
        message = f"{raw_kind}: {message}"
    text = message + ("  " + " ".join(f"{k}={v}" for k, v in fields.items()) if fields else "")
    ts = obj.get("timestamp_utc") or obj.get("timestamp")
    data: dict[str, Any] = dict(fields)
    if custom:
        data["event"] = raw_kind
    return RunLogRecord(kind=kind, text=text, timestamp=str(ts) if ts else None, data=data, **base)


def _iter_lines(path: Path, start_line: int) -> Iterator[tuple[int, str]]:
    scanned = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, raw in enumerate(fh, start=1):
            scanned += len(raw)
            if scanned > STREAM_SCAN_BYTES_MAX:
                return
            if idx <= start_line:
                continue
            yield idx, raw


def _iter_stream_records(stream: LogStream, *, after_line: int = 0) -> Iterator[RunLogRecord]:
    """Yield normalized records from one stream, starting after `after_line`."""
    if stream.source is LogSource.AGENT:
        pending: dict[str, RunLogRecord] = {}
        for line_no, raw in _iter_lines(stream.path, 0):
            base = {"stream": stream.stream_id, "source": stream.source, "slot": stream.slot, "line": line_no}
            rec, started_id = _normalize_codex_line(raw, base=base)
            if rec is None:
                continue
            if started_id is not None:
                if started_id:
                    pending[started_id] = rec
                continue
            if rec.status == "completed" and pending:
                done_id = _completed_item_id(raw)
                if done_id:
                    pending.pop(done_id, None)
            if line_no > after_line:
                yield rec
        # Items that started but never completed are the agent's in-flight work.
        for rec in pending.values():
            if rec.line > after_line:
                yield rec
        return
    for line_no, raw in _iter_lines(stream.path, after_line):
        base = {"stream": stream.stream_id, "source": stream.source, "slot": stream.slot, "line": line_no}
        stripped = raw.strip()
        if not stripped:
            continue
        if stream.path.suffix == ".jsonl" and stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, Mapping):
                if stream.source is LogSource.EMIT:
                    yield _emit_record(obj, base=base)
                else:
                    yield _event_record(obj, base=base)
                continue
        kind = LogKind.ERROR if stream.stream_id.endswith("/error") else LogKind.TEXT
        yield RunLogRecord(kind=kind, text=stripped, **base)


def _completed_item_id(raw: str) -> str:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    item = obj.get("item") if isinstance(obj, Mapping) else None
    return str(item.get("id") or "") if isinstance(item, Mapping) else ""


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


def _snippet(text: str, match: Optional[re.Match[str]], limit: int) -> str:
    if len(text) <= limit:
        return text
    if match is None:
        return text[: limit - 1] + "…"
    half = max(0, (limit - (match.end() - match.start())) // 2)
    start = max(0, match.start() - half)
    end = min(len(text), start + limit)
    start = max(0, end - limit)
    return ("…" if start > 0 else "") + text[start:end] + ("…" if end < len(text) else "")


def _select_streams(
    streams: Sequence[LogStream], selectors: Optional[Sequence[str]], slot: Optional[str]
) -> list[LogStream]:
    chosen: list[LogStream] = []
    for s in streams:
        if slot is not None and s.slot != slot:
            continue
        if selectors:
            if not any(
                s.stream_id == sel or s.stream_id.startswith(sel.rstrip("/") + "/") or s.source.value == sel
                for sel in selectors
            ):
                continue
        chosen.append(s)
    return chosen


def _merge_tails(
    tails: Sequence[deque[tuple[RunLogRecord, Optional[re.Match[str]]]]], limit: int
) -> list[tuple[RunLogRecord, Optional[re.Match[str]]]]:
    """Take the newest records round-robin across streams so concurrent workers all appear."""
    pools = [list(t) for t in tails]
    taken: list[list[tuple[RunLogRecord, Optional[re.Match[str]]]]] = [[] for _ in pools]
    remaining = limit
    while remaining > 0 and any(pools):
        for idx, pool in enumerate(pools):
            if remaining == 0:
                break
            if pool:
                taken[idx].append(pool.pop())
                remaining -= 1
    return [item for group in taken for item in reversed(group)]


def search_run_logs(
    run_dir: Path,
    *,
    query: Optional[str] = None,
    regex: bool = False,
    streams: Optional[Sequence[str]] = None,
    slot: Optional[str] = None,
    kinds: Optional[Sequence[str]] = None,
    limit: int = SEARCH_LIMIT_DEFAULT,
    snippet_chars: int = SNIPPET_CHARS_DEFAULT,
    cursor: Optional[Mapping[str, int]] = None,
    tail: bool = False,
) -> dict[str, Any]:
    """Search normalized run logs.

    - `query`: case-insensitive substring (or regex with `regex=True`); `None` matches all.
    - `streams`: exact stream ids, stream prefixes (`agent/r1-agent-01`), or sources (`agent`).
    - `kinds`: restrict to `LogKind` values.
    - `cursor`: `{stream: line}` from a previous `next_cursor`; returns only newer records.
    - `tail`: return the newest `limit` matches, shared round-robin across streams.

    A non-tail search stops at the first unreturned match: `truncated` is true, `match_count` is a
    lower bound, and `next_cursor` resumes at the next unreturned record.
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"run directory not found: {root}")
    bounded_limit = max(1, min(SEARCH_LIMIT_MAX, int(limit)))
    bounded_snip = max(80, min(SNIPPET_CHARS_MAX, int(snippet_chars)))
    kind_set: Optional[set[LogKind]] = None
    if kinds:
        try:
            kind_set = {LogKind(k) for k in kinds}
        except ValueError as exc:
            valid = ", ".join(k.value for k in LogKind)
            raise ValueError(f"unknown log kind in {list(kinds)!r}; valid kinds: {valid}") from exc
    pattern: Optional[re.Pattern[str]] = None
    if query:
        try:
            pattern = re.compile(query if regex else re.escape(query), re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"invalid regex {query!r}: {exc}") from exc

    all_streams = list_run_log_streams(root)
    selected = _select_streams(all_streams, streams, slot)
    start_cursor = dict(cursor or {})
    next_cursor: dict[str, int] = dict(start_cursor)
    window: list[tuple[RunLogRecord, Optional[re.Match[str]]]] = []
    tails: list[deque[tuple[RunLogRecord, Optional[re.Match[str]]]]] = []
    total_matches = 0
    scanned_records = 0
    truncated = False

    def _advance(rec: RunLogRecord) -> None:
        if rec.status != "in_progress":
            next_cursor[rec.stream] = max(next_cursor.get(rec.stream, 0), rec.line)

    for stream in selected:
        after = int(start_cursor.get(stream.stream_id, 0))
        stream_tail: deque[tuple[RunLogRecord, Optional[re.Match[str]]]] = deque(maxlen=bounded_limit)
        for rec in _iter_stream_records(stream, after_line=after):
            scanned_records += 1
            if not rec.text.strip():
                _advance(rec)
                continue
            matched = kind_set is None or rec.kind in kind_set
            m = pattern.search(rec.text) if (matched and pattern is not None) else None
            if pattern is not None and m is None:
                matched = False
            if not matched:
                _advance(rec)
                continue
            total_matches += 1
            if not tail and len(window) >= bounded_limit:
                # Page is full: the cursor stays on the last returned record so a follow-up
                # call resumes exactly here instead of skipping unreturned matches.
                truncated = True
                break
            (stream_tail if tail else window).append((rec, m))
            _advance(rec)
        if tail:
            tails.append(stream_tail)
        elif truncated:
            break
    if tail:
        window = _merge_tails(tails, bounded_limit)
        truncated = total_matches > len(window)

    matches = [rec.to_dict(snippet=_snippet(rec.text, m, bounded_snip)) for rec, m in window]
    return {
        "schema": RUN_LOG_SCHEMA,
        "query": query,
        "matches": matches,
        "match_count": total_matches,
        "returned": len(matches),
        "truncated": truncated,
        "scanned_records": scanned_records,
        "streams": [s.to_dict() for s in selected],
        "next_cursor": next_cursor,
    }


# ---------------------------------------------------------------------------
# Write side: live agent mirror and algorithm-emitted streams
# ---------------------------------------------------------------------------


class AgentLogMirror:
    """Daemon that mirrors an in-container append-only log to a host file by byte offset.

    Only whole lines are mirrored, so multi-byte characters never split. Call `stop()` before
    the final post-run copy so the two writers never race.
    """

    def __init__(
        self,
        exec_fn: Callable[[str], tuple[int, str, str]],
        remote_path: str,
        local_path: Path,
        *,
        interval_seconds: float = 3.0,
    ) -> None:
        self._exec_fn = exec_fn
        self._remote_q = shlex.quote(remote_path)
        self._local_path = Path(local_path)
        self._interval = max(0.5, float(interval_seconds))
        self._offset = 0
        self._stop = threading.Event()
        # Held around every host-file append; `stop()` takes it so no append lands after it returns,
        # even when an in-flight remote poll outlives the join timeout.
        self._write_lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=f"run-log-mirror-{self._local_path.parent.parent.parent.name}", daemon=True)
        self.errors = 0
        self._last_error: Optional[str] = None

    @property
    def offset_bytes(self) -> int:
        return self._offset

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def start(self) -> "AgentLogMirror":
        self._local_path.parent.mkdir(parents=True, exist_ok=True)
        self._local_path.write_bytes(b"")
        self._thread.start()
        return self

    def poll_once(self) -> int:
        """Pull new whole lines once; return bytes appended.

        Bytes travel base64-encoded so exec transports that decode stdout as text can never
        corrupt the payload or shift the byte offset. Truncated/rotated remote logs reset the
        offset to 0 seamlessly; absent files return 0 without raising. Non-zero exec exit
        codes raise `RuntimeError` so transport failures are never mistaken for EOF.
        """
        return self._poll_once(allow_reset=True)

    def _poll_once(self, *, allow_reset: bool) -> int:
        cmd = (
            f"tail -c +{self._offset + 1} {self._remote_q} 2>/dev/null "
            f"| head -n {MIRROR_CHUNK_LINES} | base64 | tr -d '\\n'; "
            f"printf '\\n'; "
            f"if [ -f {self._remote_q} ]; then "
            f"wc -c < {self._remote_q} 2>/dev/null | tr -d '[:space:]'; "
            f"else printf 'MISSING'; fi"
        )
        rc, stdout, stderr = self._exec_fn(cmd)
        if rc != 0:
            detail = (stderr or stdout or "").strip()
            msg = f"run log mirror exec failed for {self._remote_q} (exit_code={rc})"
            if detail:
                msg = f"{msg}: {detail[:300]}"
            self._last_error = msg
            raise RuntimeError(msg)
        self._last_error = None
        lines = (stdout or "").splitlines()
        encoded = lines[0].strip() if lines else ""
        size_token = lines[1].strip() if len(lines) >= 2 else ""

        if size_token == "MISSING":
            if self._offset > 0:
                with self._write_lock:
                    if not self._stop.is_set():
                        self._offset = 0
            return 0

        remote_size: Optional[int] = int(size_token) if size_token.isdigit() else None
        if remote_size is not None and remote_size < self._offset and not encoded:
            with self._write_lock:
                if self._stop.is_set():
                    return 0
                self._offset = 0
            if allow_reset and remote_size > 0:
                return self._poll_once(allow_reset=False)
            return 0

        if not encoded:
            return 0
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"run log mirror received invalid base64 from {self._remote_q}: {exc}") from exc
        cut = raw.rfind(b"\n")
        if cut < 0:
            return 0
        chunk = raw[: cut + 1]
        with self._write_lock:
            if self._stop.is_set():
                return 0
            self._local_path.parent.mkdir(parents=True, exist_ok=True)
            with self._local_path.open("ab") as fh:
                fh.write(chunk)
            self._offset += len(chunk)
            if remote_size is not None and remote_size < self._offset:
                self._offset = 0
        return len(chunk)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                while self.poll_once() > 0 and not self._stop.is_set():
                    continue
            except Exception as exc:
                # Mirroring is telemetry; it must never fail the slot it observes.
                self.errors += 1
                self._last_error = str(exc)
                _LOGGER.debug("run log mirror poll error (%d): %s", self.errors, exc)

    def stop(self, timeout_seconds: float = 15.0) -> None:
        """Stop polling; once this returns the host file is never written again by this mirror."""
        with self._write_lock:
            self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_seconds)


def start_agent_log_mirror(
    exec_fn: Callable[[str], tuple[int, str, str]],
    remote_path: str,
    local_path: Path,
    *,
    interval_seconds: float = 3.0,
) -> AgentLogMirror:
    """Start mirroring `remote_path` into `local_path` (truncating it) and return the handle."""
    return AgentLogMirror(exec_fn, remote_path, local_path, interval_seconds=interval_seconds).start()


class RunLogEmitter:
    """Append-only `logs/<name>.jsonl` writer any algorithm can use for searchable records."""

    def __init__(self, run_dir: Path, name: str) -> None:
        if not _EMIT_NAME_RE.fullmatch(name):
            raise ValueError(f"run log stream name {name!r} must match {_EMIT_NAME_RE.pattern}")
        self._path = Path(run_dir) / "logs" / f"{name}.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def emit(self, kind: str, message: str, **fields: Any) -> None:
        record = {
            "schema": RUN_LOG_SCHEMA,
            "kind": kind,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "message": message,
            **{k: v for k, v in fields.items() if isinstance(v, (str, int, float, bool, type(None)))},
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line)
