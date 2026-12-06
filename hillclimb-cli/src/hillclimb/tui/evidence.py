"""Typed evidence target model, deep-link parser, citation formatter, and renderer.

Connects a claim in operator chat (e.g. "worker 3 failed verification") to the exact
run, worker, log stream/cursor, research-log node, or output artifact in a sibling Rex
pane or embedded fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
import shlex
from typing import Any

from rich.text import Text

from ..tui_model import (
    EventEntry,
    FieldAvailability,
    LiveSlotProgress,
    OutputArtifact,
    QualifiedRunId,
    ResearchLogNode,
    RunObservation,
    SandboxSnapshot,
    WorkerSnapshot,
    format_optional_duration,
    format_optional_number,
    format_optional_usd,
    validate_source_name,
)
from ..tui_problems import format_artifact_custody_summary, format_task_problem_line
from .session_store import redact_secrets_in_text

__all__ = [
    "EvidenceTarget",
    "format_evidence_citation",
    "infer_evidence_summary",
    "parse_evidence_reference",
    "render_evidence_lines",
    "sanitize_citation_text",
]

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9._-]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}\b"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|token|secret|password|authorization)(\s*[:=]\s*)([^\s,;\"']+)"
        ),
        r"\1\2[REDACTED]",
    ),
)

_TRUE_TOKENS = frozenset({"true", "1", "yes", "on"})
_FALSE_TOKENS = frozenset({"false", "0", "no", "off"})

_KEY_ALIASES: dict[str, str] = {
    "run": "run_id",
    "run_id": "run_id",
    "source": "source_name",
    "source_name": "source_name",
    "worker": "worker_id",
    "worker_id": "worker_id",
    "slot": "worker_id",
    "stream": "stream",
    "cursor": "cursor",
    "seq": "cursor",
    "node": "node_id",
    "node_id": "node_id",
    "artifact": "artifact_name",
    "artifact_name": "artifact_name",
    "output": "artifact_name",
    "follow": "follow",
    "label": "label",
}


def _has_control_or_escape(value: str) -> bool:
    return bool(_CONTROL_CHAR_RE.search(value))


def _validate_identifier(value: object, *, field_name: str, allow_slash: bool = True) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    if _has_control_or_escape(cleaned):
        raise ValueError(f"{field_name} must not contain control or escape characters")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} must not contain whitespace: {value!r}")
    if not allow_slash and ("/" in cleaned or "\\" in cleaned):
        raise ValueError(f"{field_name} must not contain path separators: {value!r}")
    return cleaned


def _validate_artifact_name(value: object) -> str:
    cleaned = _validate_identifier(value, field_name="artifact_name", allow_slash=True)
    if cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"artifact_name must be a safe relative name: {value!r}")
    return cleaned


def sanitize_citation_text(text: str, *, max_chars: int = 180) -> str:
    """Strip ANSI escapes/control chars and redact secrets for safe chat citations."""
    cleaned = _ANSI_OSC_RE.sub("", text)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    cleaned = redact_secrets_in_text(cleaned)
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 3 and len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


@dataclass(frozen=True, slots=True)
class EvidenceTarget:
    """Validated deep-link coordinates for opening evidence beside chat."""

    run_id: str
    source_name: str | None = None
    worker_id: str | None = None
    stream: str | None = None
    cursor: int | None = None
    node_id: str | None = None
    artifact_name: str | None = None
    follow: bool = False
    label: str | None = None

    def __post_init__(self) -> None:
        raw_run = _validate_identifier(self.run_id, field_name="run_id", allow_slash=False)
        source_name = self.source_name
        if source_name is not None:
            source_name = validate_source_name(source_name)
            if ":" in raw_run:
                parsed = QualifiedRunId.parse(raw_run)
                if parsed.source_name != source_name:
                    raise ValueError(
                        f"Conflicting source_name {source_name!r} and qualified run_id {raw_run!r}"
                    )
                raw_run = parsed.run_id
        elif ":" in raw_run:
            parsed = QualifiedRunId.parse(raw_run)
            source_name = parsed.source_name
            raw_run = parsed.run_id

        object.__setattr__(self, "run_id", raw_run)
        object.__setattr__(self, "source_name", source_name)

        if self.worker_id is not None:
            object.__setattr__(
                self,
                "worker_id",
                _validate_identifier(self.worker_id, field_name="worker_id", allow_slash=False),
            )
        if self.stream is not None:
            object.__setattr__(
                self,
                "stream",
                _validate_identifier(self.stream, field_name="stream", allow_slash=True),
            )
        if self.cursor is not None:
            if isinstance(self.cursor, bool) or not isinstance(self.cursor, int) or self.cursor < 0:
                raise ValueError(f"cursor must be a non-negative integer, got {self.cursor!r}")
        if self.node_id is not None:
            object.__setattr__(
                self,
                "node_id",
                _validate_identifier(self.node_id, field_name="node_id", allow_slash=False),
            )
        if self.artifact_name is not None:
            object.__setattr__(self, "artifact_name", _validate_artifact_name(self.artifact_name))
        if type(self.follow) is not bool:
            raise ValueError(f"follow must be a bool, got {self.follow!r}")
        if self.label is not None:
            if not isinstance(self.label, str) or not self.label.strip():
                raise ValueError("label must be a non-empty string or None")
            object.__setattr__(self, "label", self.label.strip())

    @property
    def run_reference(self) -> str:
        if self.source_name is not None:
            return f"{self.source_name}:{self.run_id}"
        return self.run_id

    @property
    def has_coordinates(self) -> bool:
        return any(
            (
                self.worker_id is not None,
                self.stream is not None,
                self.cursor is not None,
                self.node_id is not None,
                self.artifact_name is not None,
            )
        )

    @property
    def evidence_key(self) -> str:
        """Deterministic coordinate key for Rex pane reuse."""
        parts: list[str] = []
        if self.worker_id is not None:
            parts.append(f"worker={self.worker_id}")
        if self.stream is not None:
            parts.append(f"stream={self.stream}")
        if self.cursor is not None:
            parts.append(f"cursor={self.cursor}")
        if self.node_id is not None:
            parts.append(f"node={self.node_id}")
        if self.artifact_name is not None:
            parts.append(f"artifact={self.artifact_name}")
        return "|".join(parts) if parts else "overview"

    def cli_args(self) -> list[str]:
        """Serialize evidence target coordinates into CLI flags for standalone viewer launch."""
        args: list[str] = []
        if self.worker_id is not None:
            args.extend(["--evidence-worker", self.worker_id])
        if self.stream is not None:
            args.extend(["--evidence-stream", self.stream])
        if self.cursor is not None:
            args.extend(["--evidence-cursor", str(self.cursor)])
        if self.node_id is not None:
            args.extend(["--evidence-node", self.node_id])
        if self.artifact_name is not None:
            args.extend(["--evidence-artifact", self.artifact_name])
        if self.follow:
            args.append("--follow")
        return args

    def to_tool_args(self) -> dict[str, Any]:
        """Serialize target into `open_evidence` MCP tool arguments."""
        out: dict[str, Any] = {"run_id": self.run_reference}
        if self.worker_id is not None:
            out["worker_id"] = self.worker_id
        if self.stream is not None:
            out["stream"] = self.stream
        if self.cursor is not None:
            out["cursor"] = self.cursor
        if self.node_id is not None:
            out["node_id"] = self.node_id
        if self.artifact_name is not None:
            out["artifact_name"] = self.artifact_name
        if self.follow:
            out["follow"] = True
        if self.label is not None:
            out["label"] = self.label
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_reference": self.run_reference,
            "source_name": self.source_name,
            "worker_id": self.worker_id,
            "stream": self.stream,
            "cursor": self.cursor,
            "node_id": self.node_id,
            "artifact_name": self.artifact_name,
            "follow": self.follow,
            "label": self.label,
        }


def _parse_bool_token(raw: str) -> bool:
    low = raw.strip().lower()
    if low in _TRUE_TOKENS:
        return True
    if low in _FALSE_TOKENS:
        return False
    raise ValueError(f"invalid boolean value for follow: {raw!r} (expected true or false)")


def _parse_cursor_token(raw: str) -> int:
    cleaned = raw.strip()
    if not re.fullmatch(r"[0-9]+", cleaned):
        raise ValueError(f"cursor must be a non-negative integer, got {raw!r}")
    return int(cleaned)


def parse_evidence_reference(raw: str, *, default_run_id: str | None = None) -> EvidenceTarget:
    """Parse concise CLI/slash evidence syntax into a validated `EvidenceTarget`.

    Supported syntax examples:
    - `worker=w3 cursor=42`
    - `run=lab:run_abc worker=w3 stream=verifier/w3 cursor=42 --follow`
    - `node=exp_04 artifact=verifier.log follow=true`
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "usage: /evidence [run=<id>] [worker=<id>] [stream=<name>] "
            "[cursor=<n>] [node=<id>] [artifact=<name>] [--follow]"
        )
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"invalid evidence syntax: {exc}") from exc
    if not tokens:
        raise ValueError("evidence reference cannot be empty")

    parsed: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"--follow", "-f"}:
            parsed["follow"] = True
            idx += 1
            continue
        if tok == "--no-follow":
            parsed["follow"] = False
            idx += 1
            continue
        if tok.startswith("--"):
            flag_body = tok[2:]
            if "=" in flag_body:
                raw_key, raw_val = flag_body.split("=", 1)
                idx += 1
            else:
                raw_key = flag_body
                if idx + 1 >= len(tokens):
                    raise ValueError(f"missing value for {tok}")
                raw_val = tokens[idx + 1]
                idx += 2
            key = _KEY_ALIASES.get(raw_key.strip().lower().replace("-", "_"))
            if key is None:
                raise ValueError(f"unknown evidence flag: {tok!r}")
        elif "=" in tok:
            raw_key, raw_val = tok.split("=", 1)
            key = _KEY_ALIASES.get(raw_key.strip().lower().replace("-", "_"))
            if key is None:
                raise ValueError(f"unknown evidence field: {raw_key!r}")
            idx += 1
        else:
            raise ValueError(
                f"unexpected token {tok!r}; expected key=value "
                "(run, worker, stream, cursor, node, artifact, label, follow)"
            )

        if key in parsed:
            raise ValueError(f"duplicate evidence field: {key!r}")
        if key == "cursor":
            parsed[key] = _parse_cursor_token(raw_val)
        elif key == "follow":
            parsed[key] = _parse_bool_token(raw_val)
        else:
            parsed[key] = raw_val

    explicit_run = parsed.pop("run_id", None)
    run_id = explicit_run if explicit_run is not None else default_run_id
    if run_id is None or not str(run_id).strip():
        raise ValueError("run_id is required when no active run is selected (specify run=<run_id>)")

    target = EvidenceTarget(
        run_id=str(run_id),
        source_name=parsed.get("source_name"),
        worker_id=parsed.get("worker_id"),
        stream=parsed.get("stream"),
        cursor=parsed.get("cursor"),
        node_id=parsed.get("node_id"),
        artifact_name=parsed.get("artifact_name"),
        follow=bool(parsed.get("follow", False)),
        label=parsed.get("label"),
    )
    if explicit_run is None and not target.has_coordinates:
        raise ValueError("specify at least one evidence target (run, worker, stream, cursor, node, or artifact)")
    return target


def format_evidence_citation(target: EvidenceTarget, *, summary: str | None = None) -> str:
    """Format a concise, secret-free citation draft for inserting back into operator chat."""
    parts = [f"Evidence {sanitize_citation_text(target.run_reference, max_chars=96)}"]
    if target.worker_id is not None:
        parts.append(f"worker={sanitize_citation_text(target.worker_id, max_chars=64)}")
    if target.stream is not None:
        parts.append(f"stream={sanitize_citation_text(target.stream, max_chars=80)}")
    if target.cursor is not None:
        parts.append(f"cursor={target.cursor}")
    if target.node_id is not None:
        parts.append(f"node={sanitize_citation_text(target.node_id, max_chars=64)}")
    if target.artifact_name is not None:
        parts.append(f"artifact={sanitize_citation_text(target.artifact_name, max_chars=80)}")
    prefix = f"[{' · '.join(parts)}]"

    note_source = summary if summary is not None else target.label
    if note_source:
        clean_note = sanitize_citation_text(note_source, max_chars=160)
        if clean_note:
            return f"{prefix} {clean_note}"
    return prefix


def _research_nodes(obs: RunObservation) -> tuple[ResearchLogNode, ...]:
    nodes = getattr(obs, "research_log", None)
    if nodes is None:
        nodes = getattr(obs, "research_log_nodes", ())
    return tuple(nodes or ())


def _find_worker(obs: RunObservation, worker_id: str) -> WorkerSnapshot | None:
    return next((w for w in obs.workers if w.worker_id == worker_id), None)


def _find_live_slot(obs: RunObservation, worker_id: str) -> LiveSlotProgress | None:
    for slot in obs.live_slots:
        if slot.slot_tag == worker_id:
            return slot
    for slot in obs.last_observed_slots:
        if slot.slot_tag == worker_id:
            return slot
    return None


def _find_sandbox(obs: RunObservation, worker_id: str, sandbox_id: str | None) -> SandboxSnapshot | None:
    if sandbox_id:
        match = next((s for s in obs.sandboxes if s.sandbox_id == sandbox_id), None)
        if match is not None:
            return match
    return next((s for s in obs.sandboxes if s.actor_id == worker_id), None)


def _find_node(obs: RunObservation, node_id: str) -> ResearchLogNode | None:
    return next((n for n in _research_nodes(obs) if n.entry_id == node_id), None)


def _find_output(obs: RunObservation, artifact_name: str) -> OutputArtifact | None:
    return next(
        (a for a in obs.outputs if a.name == artifact_name or a.path_or_id == artifact_name),
        None,
    )


def _events_around_cursor(
    events: Sequence[EventEntry],
    cursor: int,
    *,
    radius: int = 3,
) -> tuple[EventEntry | None, list[EventEntry]]:
    ordered = sorted(events, key=lambda e: e.seq)
    exact = next((e for e in ordered if e.seq == cursor), None)
    if exact is not None:
        pos = ordered.index(exact)
        lo = max(0, pos - radius)
        hi = min(len(ordered), pos + radius + 1)
        return exact, ordered[lo:hi]
    nearby = [e for e in ordered if abs(e.seq - cursor) <= radius]
    if nearby:
        return None, nearby
    before = [e for e in ordered if e.seq < cursor][-2:]
    after = [e for e in ordered if e.seq > cursor][:2]
    return None, [*before, *after]


def infer_evidence_summary(obs: RunObservation | None, target: EvidenceTarget) -> str | None:
    """Extract a concise factual summary from the observation for citation drafts."""
    if target.label:
        return target.label
    if obs is None:
        return None
    if target.cursor is not None:
        exact = next((e for e in obs.events if e.seq == target.cursor), None)
        if exact is not None:
            return f"{exact.kind}: {exact.summary}".strip(": ")
    if target.node_id is not None:
        node = _find_node(obs, target.node_id)
        if node is not None:
            status = f" ({node.status})" if node.status else ""
            return f"{node.title or node.entry_id}{status}"
    if target.worker_id is not None:
        worker = _find_worker(obs, target.worker_id)
        if worker is not None:
            return f"{worker.role} {worker.state.value}"
        slot = _find_live_slot(obs, target.worker_id)
        if slot is not None:
            return slot.last_action or f"{slot.role} ({slot.model})"
    if target.artifact_name is not None:
        artifact = _find_output(obs, target.artifact_name)
        if artifact is not None:
            return f"{artifact.name} ({artifact.media_type})"
    return f"{obs.summary.algorithm_id} [{obs.summary.display_state}]"


def _event_style(ev: EventEntry) -> str:
    sev = ev.severity.lower()
    kind = ev.kind.lower()
    if sev in {"error", "err", "critical", "fatal"} or any(k in kind for k in ("fail", "error", "crash")):
        return "bold red"
    if sev in {"warn", "warning"}:
        return "bold yellow"
    if any(k in kind for k in ("promot", "complet", "pass", "accept")):
        return "bold green"
    return "bright_cyan"


def _short_ts(ts: str) -> str:
    if not ts:
        return ""
    if "T" in ts:
        _, _, tail = ts.partition("T")
        return tail[:8]
    return ts[:8]


def _truncate_line(line: Text, width: int) -> Text:
    line.truncate(max(20, width), overflow="ellipsis")
    return line


def render_evidence_lines(
    obs: RunObservation,
    target: EvidenceTarget,
    *,
    width: int = 80,
    log_excerpt: Sequence[str] | None = None,
    artifact_excerpt: str | None = None,
    follow_live: bool = False,
) -> list[Text]:
    """Render a focused, read-only evidence inspection view for `target` against `obs`."""
    usable = max(32, width)
    summary = obs.summary
    lines: list[Text] = []

    # ── Header ──────────────────────────────────────────────────────────
    header = Text("Evidence  ", style="bold cyan")
    header.append(f"{summary.run_reference}  ", style="bold white")
    if follow_live:
        header.append("[Following live]", style="bold green")
    elif target.cursor is not None:
        header.append(f"[Pinned @ cursor {target.cursor}]", style="bold yellow")
    else:
        header.append("[Pinned snapshot]", style="bold cyan")
    lines.append(_truncate_line(header, usable))

    coords = Text("  Target  ", style="dim")
    coord_parts: list[str] = [f"run={target.run_reference}", f"state={summary.display_state}"]
    if target.worker_id is not None:
        coord_parts.append(f"worker={target.worker_id}")
    if target.stream is not None:
        coord_parts.append(f"stream={target.stream}")
    if target.cursor is not None:
        coord_parts.append(f"cursor={target.cursor}")
    if target.node_id is not None:
        coord_parts.append(f"node={target.node_id}")
    if target.artifact_name is not None:
        coord_parts.append(f"artifact={target.artifact_name}")
    coords.append(" · ".join(coord_parts), style="white")
    lines.append(_truncate_line(coords, usable))

    if target.label:
        lbl = Text("  Label   ", style="dim")
        lbl.append(sanitize_citation_text(target.label, max_chars=usable - 12), style="italic bright_white")
        lines.append(_truncate_line(lbl, usable))

    if target.run_id != summary.run_id:
        warn = Text(
            f"  ! Observation run {summary.run_id} differs from requested target {target.run_id}",
            style="bold red",
        )
        lines.append(_truncate_line(warn, usable))

    # ── Worker Resolution ───────────────────────────────────────────────
    if target.worker_id is not None:
        lines.append(Text(""))
        lines.append(_truncate_line(Text("── Worker ──────────────────────────────────────────────", style="bold cyan"), usable))
        worker = _find_worker(obs, target.worker_id)
        slot = _find_live_slot(obs, target.worker_id)
        sandbox = _find_sandbox(obs, target.worker_id, worker.sandbox_id if worker else (slot.sandbox_id if slot else None))

        if worker is not None:
            state_style = (
                "bold red"
                if worker.state.value in {"failed", "error", "disqualified", "rejected"}
                else ("bold green" if worker.state.is_active or worker.state.value == "completed" else "yellow")
            )
            wrow = Text("  Worker  ", style="dim")
            wrow.append(f"{worker.worker_id} ", style="bold white")
            wrow.append(f"[{worker.state.value}]", style=state_style)
            wrow.append(f"  role={worker.role}  family={worker.family}  exp={worker.experiment_id}", style="white")
            lines.append(_truncate_line(wrow, usable))
            if worker.sandbox_id:
                srow = Text(f"  Sandbox {worker.sandbox_id}", style="dim")
                if sandbox is not None:
                    srow.append(f" [{sandbox.state.value}] provider={sandbox.provider}", style="white")
                lines.append(_truncate_line(srow, usable))
        elif slot is not None:
            srow = Text("  Slot    ", style="dim")
            srow.append(f"{slot.slot_tag} ", style="bold white")
            srow.append(f"role={slot.role}  model={slot.model}", style="white")
            lines.append(_truncate_line(srow, usable))
        else:
            avail = obs.workers_availability.value
            lines.append(
                _truncate_line(
                    Text(
                        f"  Worker {target.worker_id!r} not reported in observation "
                        f"(availability: {avail}, {len(obs.workers)} workers observed)",
                        style="yellow",
                    ),
                    usable,
                )
            )

        if slot is not None:
            detail_parts: list[str] = [f"model={slot.model}", f"turns={slot.turns}"]
            if slot.step is not None:
                detail_parts.append(f"step={slot.step}")
            if slot.elapsed_seconds is not None:
                detail_parts.append(f"elapsed={format_optional_duration(slot.elapsed_seconds)}")
            if slot.cost_usd is not None:
                detail_parts.append(f"cost={format_optional_usd(slot.cost_usd)}")
            if slot.public_score is not None and (slot.public_episodes or not obs.requires_public_episode_count):
                detail_parts.append(f"public={slot.public_score:.4f} (unverified)")
            lines.append(_truncate_line(Text("  Live    " + " · ".join(detail_parts), style="bright_cyan"), usable))
            if slot.last_action:
                action_text = sanitize_citation_text(slot.last_action, max_chars=usable - 12)
                lines.append(_truncate_line(Text(f"  Action  {action_text}", style="white"), usable))

    # ── Events / Cursor / Stream Resolution ─────────────────────────────
    show_events_section = (
        target.cursor is not None
        or target.stream is not None
        or log_excerpt is not None
        or follow_live
        or not target.has_coordinates
    )
    if show_events_section:
        lines.append(Text(""))
        stream_suffix = f" ({target.stream})" if target.stream else ""
        heading = f"── Events{stream_suffix} ─────────────────────────────────────────"
        lines.append(_truncate_line(Text(heading, style="bold cyan"), usable))

        if follow_live:
            matching = (
                [e for e in obs.events if e.slot_tag == target.worker_id]
                if target.worker_id is not None
                else list(obs.events)
            )
            display_events = sorted(matching or list(obs.events), key=lambda e: e.seq)[-10:]
            lines.append(
                _truncate_line(
                    Text(
                        f"  Live tail · latest observed seq #{obs.event_seq} ({len(display_events)} shown)",
                        style="green",
                    ),
                    usable,
                )
            )
            if not display_events:
                lines.append(Text("  No events reported in observation.", style="dim"))
            for ev in display_events:
                lines.append(_format_event_row(ev, highlight=(ev.seq == obs.event_seq), width=usable))
        elif target.cursor is not None:
            exact, window = _events_around_cursor(obs.events, target.cursor, radius=3)
            if exact is None:
                lines.append(
                    _truncate_line(
                        Text(
                            f"  Event cursor #{target.cursor} not reported in retained events "
                            f"(latest seq #{obs.event_seq})",
                            style="yellow",
                        ),
                        usable,
                    )
                )
            if window:
                for ev in window:
                    lines.append(_format_event_row(ev, highlight=(ev.seq == target.cursor), width=usable))
            elif exact is None:
                lines.append(Text("  No surrounding events available.", style="dim"))
        else:
            filtered = (
                [e for e in obs.events if e.slot_tag == target.worker_id]
                if target.worker_id is not None
                else list(obs.events)
            )
            display_events = sorted(filtered, key=lambda e: e.seq)[-8:]
            if not display_events:
                lines.append(Text("  No matching events reported in observation.", style="dim"))
            for ev in display_events:
                lines.append(_format_event_row(ev, highlight=False, width=usable))

    if log_excerpt is not None:
        lines.append(Text(""))
        excerpt_title = f"── Log Excerpt ({target.stream or 'stream'}) ──────────────────────────"
        lines.append(_truncate_line(Text(excerpt_title, style="bold cyan"), usable))
        if not log_excerpt:
            lines.append(Text("  No log lines reported for this stream.", style="dim"))
        else:
            for raw_line in list(log_excerpt)[:20]:
                clean_line = sanitize_citation_text(str(raw_line), max_chars=usable - 4)
                lines.append(_truncate_line(Text(f"  {clean_line}", style="white"), usable))

    # ── Research-Log Node Resolution ────────────────────────────────────
    if target.node_id is not None:
        lines.append(Text(""))
        lines.append(_truncate_line(Text("── Research Log Node ───────────────────────────────────", style="bold cyan"), usable))
        node = _find_node(obs, target.node_id)
        if node is None:
            avail = obs.research_log_availability.value
            lines.append(
                _truncate_line(
                    Text(
                        f"  Research-log node {target.node_id!r} not reported "
                        f"(availability: {avail}, {len(_research_nodes(obs))} nodes observed)",
                        style="yellow",
                    ),
                    usable,
                )
            )
        else:
            nrow = Text("  Node    ", style="dim")
            nrow.append(f"{node.entry_id} ", style="bold white")
            nrow.append(f"[{node.kind}]", style="bright_cyan")
            if node.status:
                n_style = "bold red" if any(t in node.status.lower() for t in ("fail", "crash", "reject")) else "bold green"
                nrow.append(f" {node.status}", style=n_style)
            if node.parent_id:
                nrow.append(f"  parent={node.parent_id}", style="dim")
            lines.append(_truncate_line(nrow, usable))
            if node.title:
                lines.append(_truncate_line(Text(f"  Title   {sanitize_citation_text(node.title, max_chars=usable - 10)}", style="white"), usable))
            metrics: list[str] = [f"score={format_optional_number(node.score)}"]
            if node.delta is not None:
                metrics.append(f"delta={node.delta:+.4f}")
            if node.worker_id:
                metrics.append(f"worker={node.worker_id}")
            if node.wall_seconds is not None:
                metrics.append(f"wall={format_optional_duration(node.wall_seconds)}")
            if node.cost_usd is not None:
                metrics.append(f"cost={format_optional_usd(node.cost_usd)}")
            lines.append(_truncate_line(Text("  Metrics " + " · ".join(metrics), style="white"), usable))
            if node.summary:
                lines.append(
                    _truncate_line(
                        Text(f"  Detail  {sanitize_citation_text(node.summary, max_chars=usable - 10)}", style="dim"),
                        usable,
                    )
                )

    # ── Output Artifact Resolution ──────────────────────────────────────
    if target.artifact_name is not None:
        lines.append(Text(""))
        lines.append(_truncate_line(Text("── Artifact ────────────────────────────────────────────", style="bold cyan"), usable))
        artifact = _find_output(obs, target.artifact_name)
        if artifact is None:
            lines.append(
                _truncate_line(
                    Text(
                        f"  Output artifact {target.artifact_name!r} not reported "
                        f"({len(obs.outputs)} outputs observed)",
                        style="yellow",
                    ),
                    usable,
                )
            )
        else:
            size_txt = f"{artifact.size_bytes:,} B" if artifact.size_bytes is not None else "size unreported"
            arow = Text("  Output  ", style="dim")
            arow.append(f"{artifact.name} ", style="bold white")
            arow.append(f"({artifact.media_type}, {size_txt})", style="bright_cyan")
            lines.append(_truncate_line(arow, usable))
            if artifact.path_or_id:
                lines.append(_truncate_line(Text(f"  Ref     {artifact.path_or_id}", style="dim"), usable))
        if artifact_excerpt is not None:
            excerpt_lines = artifact_excerpt.splitlines()[:16]
            if not excerpt_lines:
                lines.append(Text("  (artifact excerpt is empty)", style="dim"))
            for raw_line in excerpt_lines:
                clean_line = sanitize_citation_text(raw_line, max_chars=usable - 4)
                lines.append(_truncate_line(Text(f"  {clean_line}", style="white"), usable))

    # ── Problems & Artifact Custody ─────────────────────────────────────
    if obs.problem_records:
        lines.append(Text(""))
        lines.append(_truncate_line(Text("── Problems & Blockers ─────────────────────────────────", style="bold cyan"), usable))
        for rec in obs.problem_records:
            task_tag = f"{rec.task_id} · " if rec.task_id else ""
            lines.append(
                Text(
                    f"  {'✓' if rec.resolved else '!'} {task_tag}{format_task_problem_line(rec)}",
                    style="dim" if rec.resolved else "bold yellow",
                )
            )
    if obs.artifact_custody_failures:
        lines.append(Text(""))
        lines.append(_truncate_line(Text("── Artifact Custody ────────────────────────────────────", style="bold cyan"), usable))
        if not obs.outputs and obs.outputs_availability is FieldAvailability.AVAILABLE:
            lines.append(Text("  0 published outputs", style="dim"))
        for failure in obs.artifact_custody_failures:
            lines.append(Text(f"  ! {format_artifact_custody_summary(failure)}", style="bold red"))

    # ── Footer & Citation Draft ─────────────────────────────────────────
    lines.append(Text(""))
    citation = format_evidence_citation(target, summary=infer_evidence_summary(obs, target))
    footer_actions = Text("  Actions ", style="dim")
    footer_actions.append("f ", style="bold cyan")
    footer_actions.append("pin cursor" if follow_live else "follow live", style="white")
    footer_actions.append("  ·  ", style="dim")
    footer_actions.append("c ", style="bold cyan")
    footer_actions.append("cite to chat", style="white")
    lines.append(_truncate_line(footer_actions, usable))

    cite_line = Text("  Cite    ", style="dim")
    cite_line.append(citation, style="bright_white")
    lines.append(_truncate_line(cite_line, usable))

    return lines


def _format_event_row(ev: EventEntry, *, highlight: bool, width: int) -> Text:
    marker = "▶ " if highlight else "  "
    row = Text(f"  {marker}", style="bold yellow" if highlight else "dim")
    row.append(f"#{ev.seq:<4} ", style="bold yellow" if highlight else "dim")
    ts = _short_ts(ev.timestamp)
    if ts:
        row.append(f"{ts} ", style="dim")
    row.append(f"{ev.kind:<20} ", style=_event_style(ev))
    if ev.slot_tag:
        row.append(f"[{ev.slot_tag}] ", style="magenta")
    if ev.summary:
        row.append(sanitize_citation_text(ev.summary, max_chars=max(24, width - 38)), style="white")
    return _truncate_line(row, width)
