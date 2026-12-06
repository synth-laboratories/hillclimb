"""Pure parser for live intra-slot `codex exec --json` progress telemetry.

Extracts live turn counts, cumulative token usage, latest tool/agent action, and
public eval score hints from an in-flight `codex.txt` JSONL stream without blocking
or mutating container state. Follows SynthStyle #20 (`missing_measurement_is_never_zero`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
import shlex
import threading
import time
from typing import Any, Callable, Optional

from .inference import pi_message_usage

__all__ = [
    "SlotProgressHighWater",
    "_extract_codex_hypothesis_summary",
    "apply_monotonic_high_water",
    "parse_live_codex_progress",
    "start_codex_progress_poller",
]

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SlotProgressHighWater:
    """Per-slot monotonic high-water marks for live progress telemetry."""

    turns: int = 0
    input_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    cost_usd: Optional[float] = None


def _valid_nonneg_int(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _valid_nonneg_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval) and fval >= 0.0:
            return fval
    return None


def _high_water_from(previous: Mapping[str, Any] | SlotProgressHighWater | None) -> Optional[SlotProgressHighWater]:
    if previous is None:
        return None
    if isinstance(previous, SlotProgressHighWater):
        return previous
    return SlotProgressHighWater(
        turns=_valid_nonneg_int(previous.get("turns")) or 0,
        input_tokens=_valid_nonneg_int(previous.get("input_tokens")),
        cached_tokens=_valid_nonneg_int(previous.get("cached_tokens")),
        output_tokens=_valid_nonneg_int(previous.get("output_tokens")),
        total_tokens=_valid_nonneg_int(previous.get("total_tokens")),
        cost_usd=_valid_nonneg_float(previous.get("cost_usd")),
    )


def apply_monotonic_high_water(
    payload: Mapping[str, Any],
    previous: Mapping[str, Any] | SlotProgressHighWater | None,
) -> tuple[dict[str, Any], SlotProgressHighWater]:
    """Clamp per-slot progress counters to monotonic high-water marks."""
    merged = dict(payload)
    hw = _high_water_from(previous)

    cur_turns = _valid_nonneg_int(merged.get("turns")) or 0
    eff_turns = max(hw.turns, cur_turns) if hw is not None else cur_turns
    merged["turns"] = eff_turns

    cur_in = _valid_nonneg_int(merged.get("input_tokens"))
    cur_cached = _valid_nonneg_int(merged.get("cached_tokens"))
    cur_out = _valid_nonneg_int(merged.get("output_tokens"))
    cur_total = _valid_nonneg_int(merged.get("total_tokens"))
    if cur_total is None and (cur_in is not None or cur_out is not None):
        cur_total = (cur_in or 0) + (cur_out or 0)

    if hw is not None and hw.total_tokens is not None and (cur_total is None or cur_total < hw.total_tokens):
        eff_total = hw.total_tokens
        eff_in = hw.input_tokens
        eff_out = hw.output_tokens
    else:
        eff_total = cur_total
        eff_in = cur_in
        eff_out = cur_out
    merged["input_tokens"] = eff_in
    merged["output_tokens"] = eff_out
    merged["total_tokens"] = eff_total

    if hw is not None and hw.cached_tokens is not None and (cur_cached is None or cur_cached < hw.cached_tokens):
        eff_cached = hw.cached_tokens
    else:
        eff_cached = cur_cached
    merged["cached_tokens"] = eff_cached

    cur_cost = _valid_nonneg_float(merged.get("cost_usd"))
    if hw is not None and hw.cost_usd is not None and (cur_cost is None or cur_cost < hw.cost_usd):
        eff_cost = hw.cost_usd
    else:
        eff_cost = cur_cost
    if "cost_usd" in merged or eff_cost is not None:
        merged["cost_usd"] = eff_cost

    next_hw = SlotProgressHighWater(
        turns=eff_turns,
        input_tokens=eff_in,
        cached_tokens=eff_cached,
        output_tokens=eff_out,
        total_tokens=eff_total,
        cost_usd=eff_cost,
    )
    return merged, next_hw

_PUBLIC_SCORE_RE = re.compile(r"\bpublic[_\s-]*score\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_CRAFTAX_PUBLIC_REPORT = """
import json
from pathlib import Path
import sys

for path in sorted(Path(sys.argv[1]).glob('*/summary.json'), reverse=True):
    try:
        if path.is_symlink() or path.stat().st_size > 1048576:
            continue
        report = json.loads(path.read_bytes())
        if report.get('schema') != 'cybernetics-rs.craftax-classic-rust-policy.summary.v1':
            continue
        print(json.dumps({
            'score': report.get('score'),
            'episodes': report.get('episodes'),
            'attempt': path.parent.name,
        }, allow_nan=False))
        break
    except (AttributeError, OSError, ValueError):
        continue
"""
_FENCE_PREFIXES = ("```", "~~~")
_HR_RE = re.compile(r"^\s*(?:[-*_=\s]{3,})\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(?:={3,}|-{3,})\s*$")
_BULLET_PREFIX_RE = re.compile(r"^(?:(?:[-*+•]|\d+[.)])\s+|>\s*)+")
_TASK_BOX_RE = re.compile(r"^\[[ xX]\]\s+")
_INLINE_EMPH_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_INLINE_ITALIC_RE = re.compile(r"(?<!\w)(\*|_)(?=\S)(.+?)(?<=\S)\1(?!\w)")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_BOILERPLATE_HEADINGS = frozenset(
    {
        "summary",
        "changes",
        "what changed",
        "key changes",
        "final state",
        "final state of the submission",
        "submission state",
        "overview",
        "verification",
        "testing",
        "tests",
        "results",
    }
)


_BEARER_SECRET_RE = re.compile(r"(?i)\b(Bearer\s+)(?:\"[^\"]*\"|'[^']*'|[^\s'\"\\]+)")
_KV_EQ_SECRET_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_-]*(?:API[-_]?KEY|ACCESS[-_]?KEY|AUTH[-_]?TOKEN|ACCESS[-_]?TOKEN|"
    r"REFRESH[-_]?TOKEN|TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE[-_]?KEY)\s*=\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s'\"]+)"
)
_KV_COLON_SECRET_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_-]*(?:API[-_]?KEY|ACCESS[-_]?KEY|AUTH[-_]?TOKEN|ACCESS[-_]?TOKEN|"
    r"REFRESH[-_]?TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE[-_]?KEY)\s*:\s*)"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s'\"]+)"
)
_STANDALONE_SECRET_RE = re.compile(
    r"\b(?:sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{8,}|"
    r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|"
    r"AKIA[0-9A-Z]{16})\b"
)


def _redact_secrets(text: str) -> str:
    redacted = _BEARER_SECRET_RE.sub(r"\1[REDACTED]", text)
    redacted = _KV_EQ_SECRET_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _KV_COLON_SECRET_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _STANDALONE_SECRET_RE.sub("[REDACTED]", redacted)
    return redacted


def _compact(text: str, limit: int = 80) -> str:
    cleaned = _redact_secrets(" ".join(text.split()).strip())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def _compact_cmd(cmd: str, limit: int = 64) -> str:
    cleaned = " ".join(cmd.split()).strip()
    for prefix in ("/bin/bash -lc ", "bash -lc ", "/bin/sh -c ", "sh -c "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
                cleaned = cleaned[1:-1].strip()
            break
    return _compact(cleaned, limit)


def parse_live_codex_progress(
    raw_jsonl: str,
    *,
    slot_tag: str,
    model: str,
    elapsed_seconds: float,
    previous: Mapping[str, Any] | SlotProgressHighWater | None = None,
) -> dict[str, Any]:
    """Parse live progress counters from an in-flight `codex exec --json` output stream."""
    turns = 0
    actions = 0
    input_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    last_action: Optional[str] = None
    public_score: Optional[float] = None
    live_usage: tuple[int, int, int] | None = None

    for raw_line in raw_jsonl.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = str(ev.get("type") or "")
        if (pi_usage := pi_message_usage(ev)) is not None:
            turns += 1
            input_tokens = (input_tokens or 0) + pi_usage[0]
            cached_tokens = (cached_tokens or 0) + pi_usage[1]
            output_tokens = (output_tokens or 0) + pi_usage[2]
        if ev_type == "tool_execution_start" and isinstance(ev.get("toolName"), str):
            actions += 1
            last_action = f"tool: {_compact(ev['toolName'], 64)}"
        if ev_type == "event_msg":
            payload = ev.get("payload")
            if isinstance(payload, dict) and payload.get("type") == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                usage = info.get("total_token_usage")
                fields = ("input_tokens", "cached_input_tokens", "output_tokens")
                if isinstance(usage, dict) and all(type(usage.get(key)) is int and usage[key] >= 0 for key in fields):
                    cand_usage = (usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"])
                    if live_usage is None or (cand_usage[0] + cand_usage[2]) >= (live_usage[0] + live_usage[2]):
                        live_usage = cand_usage
        if ev_type == "turn.completed":
            turns += 1
            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_t = usage.get("input_tokens")
                c_t = usage.get("cached_input_tokens")
                out_t = usage.get("output_tokens")
                if isinstance(in_t, int) and not isinstance(in_t, bool) and in_t >= 0:
                    input_tokens = (input_tokens or 0) + in_t
                if isinstance(c_t, int) and not isinstance(c_t, bool) and c_t >= 0:
                    cached_tokens = (cached_tokens or 0) + c_t
                if isinstance(out_t, int) and not isinstance(out_t, bool) and out_t >= 0:
                    output_tokens = (output_tokens or 0) + out_t
        elif ev_type in {"item.started", "item.completed"}:
            item = ev.get("item")
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type == "command_execution":
                if ev_type == "item.completed":
                    actions += 1
                cmd = str(item.get("command") or "").strip()
                if cmd:
                    last_action = f"cmd: {_compact_cmd(cmd, 64)}"
                agg_out = str(item.get("aggregated_output") or "")
                if agg_out:
                    for match in _PUBLIC_SCORE_RE.finditer(agg_out):
                        try:
                            val = float(match.group(1))
                            if 0.0 <= val <= 100.0:
                                public_score = round(val, 4)
                        except ValueError:
                            continue
            elif item_type == "file_change":
                if ev_type == "item.completed":
                    actions += 1
                changes = item.get("changes")
                if isinstance(changes, list) and changes and isinstance(changes[0], dict):
                    path = str(changes[0].get("path") or "").strip()
                    if path:
                        last_action = f"edit: {_compact(path, 64)}"
            elif item_type == "agent_message":
                txt = str(item.get("text") or "").strip()
                if txt:
                    first = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
                    if first:
                        last_action = _compact(first, 72)

    if live_usage is not None:
        live_in, live_cached, live_out = live_usage
        live_total = live_in + live_out
        tailed_total = (input_tokens or 0) + (output_tokens or 0)
        if (input_tokens is None and output_tokens is None) or live_total > tailed_total:
            input_tokens, cached_tokens, output_tokens = live_in, live_cached, live_out
        elif live_total == tailed_total and (cached_tokens is None or live_cached > cached_tokens):
            cached_tokens = live_cached
    total_tokens: Optional[int] = None
    if input_tokens is not None or output_tokens is not None:
        total_tokens = (input_tokens or 0) + (output_tokens or 0)

    result: dict[str, Any] = {
        "slot_tag": slot_tag,
        "model": model,
        "elapsed_seconds": round(max(0.0, float(elapsed_seconds)), 1),
        "turns": turns if turns > 0 else actions,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "last_action": last_action,
        "public_score": public_score,
    }
    if previous is not None:
        result, _ = apply_monotonic_high_water(result, previous)
    return result


def start_codex_progress_poller(
    exec_fn: Callable[[str], tuple[int, str, str]],
    remote_log_path: str,
    *,
    slot_tag: str,
    model: str,
    started_monotonic: float,
    on_progress: Callable[[dict[str, Any]], None] | None,
    interval_seconds: float = 6.0,
    session_directory: str | None = None,
    cancel_event: threading.Event | None = None,
    agent_process_file: str | None = None,
    public_attempts_path: str | None = None,
    on_poll: Callable[[], None] | None = None,
    on_control: Callable[[], None] | None = None,
    sandbox_id: str | None = None,
    sandbox_backend: str | None = None,
) -> Callable[[], None]:
    """Spawn a daemon poller that tails in-flight `codex.txt` and emits live progress updates.

    Returns a stop function that drains the poller before the caller removes its files.
    """
    stop_event = threading.Event()
    q_path = shlex.quote(remote_log_path)
    poll_cmd = f"tail -n 200 {q_path} 2>/dev/null || true"
    if session_directory is not None:
        token_event = shlex.quote('"type":"token_count"')
        poll_cmd += (
            f"\nfind {shlex.quote(session_directory)} -type f -name '*.jsonl' "
            f"-exec grep -hF {token_event} {{}} + 2>/dev/null | tail -n 20"
        )
    cancel_cmd = None
    if agent_process_file is not None:
        q_pf = shlex.quote(agent_process_file)
        cancel_cmd = (
            f"test -s {q_pf} || exit 1\n"
            f"pid=$(tr -d '[:space:]' < {q_pf})\n"
            'case "$pid" in ""|*[!0-9]*) exit 2;; esac\n'
            'test "$pid" -gt 1 || exit 2\n'
            "sent=0\n"
            'kill -TERM -- "-$pid" 2>/dev/null && sent=1\n'
            'if command -v pkill >/dev/null 2>&1; then pkill -TERM -P "$pid" 2>/dev/null && sent=1; fi\n'
            'kill -TERM "$pid" 2>/dev/null && sent=1\n'
            'test "$sent" -eq 1'
        )
    step_s = max(1.0, float(interval_seconds))

    def _loop() -> None:
        last_sig: Optional[tuple[Any, ...]] = None
        high_water: Optional[SlotProgressHighWater] = None
        last_emit_ts = 0.0
        cancelled = False
        next_poll = 0.0
        cadence = 0.5 if cancel_event is not None or on_control is not None else step_s
        while not stop_event.wait(cadence):
            try:
                if cancel_event is not None and cancel_event.is_set() and cancel_cmd and not cancelled:
                    status, _, _ = exec_fn(cancel_cmd)
                    cancelled = status == 0
                if on_control is not None and not (cancel_event is not None and cancel_event.is_set()):
                    on_control()
                now = time.monotonic()
                if on_progress is None or now < next_poll:
                    continue
                next_poll = now + step_s
                poll_rc, stdout, _ = exec_fn(poll_cmd)
                if poll_rc != 0 and not stdout:
                    _LOGGER.debug("codex progress poll failed for %s (rc=%s)", slot_tag, poll_rc)
                    continue
                now_mono = time.monotonic()
                payload = parse_live_codex_progress(
                    stdout or "",
                    slot_tag=slot_tag,
                    model=model,
                    elapsed_seconds=now_mono - started_monotonic,
                )
                payload, high_water = apply_monotonic_high_water(payload, high_water)
                if sandbox_id is not None:
                    payload.update(sandbox_id=sandbox_id, sandbox_backend=sandbox_backend, sandbox_phase="agent")
                if public_attempts_path is not None:
                    payload["public_score"] = None
                    report_cmd = f"python3 -c {shlex.quote(_CRAFTAX_PUBLIC_REPORT)} {shlex.quote(public_attempts_path)}"
                    try:
                        status, report_json, _ = exec_fn(report_cmd)
                    except Exception as exc:
                        _LOGGER.debug("craftax public report poll failed for %s: %s", slot_tag, exc)
                        status, report_json = 1, ""
                    if status == 0 and report_json.strip():
                        report = json.loads(report_json)
                        score, episodes = report.get("score"), report.get("episodes")
                        if (
                            type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1
                            and type(episodes) is int and episodes > 0
                        ):
                            payload.update(public_score=score, public_episodes=episodes, public_attempt=report["attempt"])
                if stop_event.is_set():
                    return
                if on_poll is not None:
                    on_poll()
                sig = (
                    payload["turns"],
                    payload["total_tokens"],
                    payload["cached_tokens"],
                    payload.get("cost_usd"),
                    payload["last_action"],
                    payload["public_score"],
                    payload.get("public_attempt"),
                )
                if sig != last_sig or (now_mono - last_emit_ts) >= 15.0:
                    last_sig = sig
                    last_emit_ts = now_mono
                    on_progress(payload)
            except Exception as exc:
                # Never allow telemetry polling to interrupt or fail an active Codex slot.
                _LOGGER.debug("codex progress poller error for %s: %s", slot_tag, exc)
                continue

    thread = threading.Thread(
        target=_loop,
        name=f"codex-progress-{slot_tag}",
        daemon=True,
    )
    thread.start()

    def stop() -> None:
        stop_event.set()
        thread.join(timeout=12.0)
        if thread.is_alive():
            raise RuntimeError(f"Agent progress poller did not stop for {slot_tag}")

    return stop


def _extract_assistant_text_from_event(obj: dict[str, Any]) -> Optional[str]:
    ev_type = obj.get("type")
    payload = obj.get("payload")
    if ev_type == "response_item" and isinstance(payload, dict):
        if payload.get("type") != "message" or payload.get("role") != "assistant":
            return None
        content = payload.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                b["text"]
                for b in content
                if isinstance(b, dict)
                and b.get("type") in ("output_text", "text", None)
                and isinstance(b.get("text"), str)
            ]
            return "\n".join(parts) if parts else None
    elif (
        ev_type == "event_msg"
        and isinstance(payload, dict)
        and payload.get("type") == "agent_message"
    ):
        return payload.get("message") if isinstance(payload.get("message"), str) else None
    elif ev_type == "item.completed":
        item = obj.get("item")
        if (
            isinstance(item, dict)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
        ):
            return item["text"]
    return None


def _clean_hypothesis_line(
    raw_line: str,
    *,
    next_line: Optional[str],
    in_fence: bool,
) -> tuple[Optional[str], bool]:
    stripped = raw_line.strip()
    if stripped.startswith(_FENCE_PREFIXES):
        return None, not in_fence
    if in_fence or not stripped:
        return None, in_fence
    if stripped.startswith("#") or _HR_RE.fullmatch(stripped):
        return None, False
    if stripped.startswith("|") and set(stripped) <= set("|-: \t"):
        return None, False
    if next_line is not None and _SETEXT_UNDERLINE_RE.fullmatch(next_line):
        return None, False

    candidate = _BULLET_PREFIX_RE.sub("", stripped)
    candidate = _TASK_BOX_RE.sub("", candidate).strip()
    candidate = _INLINE_EMPH_RE.sub(r"\2", candidate)
    candidate = _INLINE_ITALIC_RE.sub(r"\2", candidate)
    candidate = _INLINE_CODE_RE.sub(r"\1", candidate)
    cleaned = " ".join(candidate.strip("` \t").split())
    if not cleaned or cleaned.endswith(":"):
        return None, False
    if cleaned.lower().rstrip(".") in _BOILERPLATE_HEADINGS:
        return None, False
    return (cleaned[:120].rstrip() if len(cleaned) > 120 else cleaned), False


def _extract_codex_hypothesis_summary(session_jsonl_path: Optional[Path]) -> Optional[str]:
    """Extract a 1-line summary (<=120 chars) from the last assistant message in Codex JSONL."""
    if session_jsonl_path is None or not session_jsonl_path.is_file():
        return None
    try:
        raw_text = session_jsonl_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    last_text: Optional[str] = None
    for raw_line in raw_text.splitlines():
        s = raw_line.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            extracted = _extract_assistant_text_from_event(obj)
            if extracted and extracted.strip():
                last_text = extracted
    if not last_text:
        return None
    msg_lines = last_text.splitlines()
    in_fence = False
    for idx, raw_line in enumerate(msg_lines):
        next_line = msg_lines[idx + 1] if idx + 1 < len(msg_lines) else None
        cleaned, in_fence = _clean_hypothesis_line(raw_line, next_line=next_line, in_fence=in_fence)
        if cleaned:
            return cleaned
    return None
