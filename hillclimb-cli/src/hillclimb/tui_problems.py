"""Bounded, sanitized problem records, task blockers, and artifact custody failures.

Pure projection helpers (zero I/O) designed per SynthStyle:
- Preserves task identity, `cause`, uncertainty (`in_doubt`, `effect_certainty`), and resolved state.
- Strips ANSI/OSC/CSI escapes and control characters; truncates deterministically.
- Surfaces upstream artifact custody failures (`research.artifact.write`, `output.publish`,
  `artifact_platform_unconfigured`, `effect_certainty=unknown`) independently of `/outputs`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import logging
import re
import threading
from typing import TYPE_CHECKING, Any, Optional

from .diagnostics_log import format_diagnostic_fields

if TYPE_CHECKING:
    from .tui_model import EventEntry

__all__ = [
    "ArtifactCustodyFailure",
    "MAX_PREVIEW_BLOCKER_CHARS",
    "ProblemRecord",
    "TaskSnapshot",
    "clear_logged_problem_diagnostics",
    "extract_artifact_custody_failures",
    "extract_problem_records",
    "extract_tasks_with_problems",
    "format_artifact_custody_summary",
    "format_preview_blocker",
    "format_problem_legacy_line",
    "format_task_problem_line",
    "log_observed_problem_diagnostics",
    "reconcile_problem_records",
    "sanitize_problem_text",
    "select_preview_blocker",
]

MAX_PREVIEW_BLOCKER_CHARS = 160
_MAX_DIAGNOSTIC_DEDUP_KEYS = 4096
_LOGGER = logging.getLogger(__name__)
_DIAGNOSTIC_LOG_LOCK = threading.Lock()
_LOGGED_DIAGNOSTIC_KEYS: dict[tuple[Any, ...], None] = {}
_TASK_BLOCKER_CODES = frozenset({"worker_give_up", "task_worker_failed"})

_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_ESC_RE = re.compile(r"\x1b[@-Z\\-_]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE_RE = re.compile(r"\s+")
_CALL_ID_RE = re.compile(r"\b(?:call_id|operation_id|op_id)\s*[:=]?\s*([A-Za-z0-9._:-]{4,})")
_EFFECT_CERTAINTY_RE = re.compile(r"\beffect_certainty\s*=\s*([a-z0-9_:-]{2,64})", re.IGNORECASE)

_RESOLVED_STATES = frozenset({"resolved", "cleared", "closed", "recovered"})

_ARTIFACT_WRITE_TOKENS = (
    "research.artifact.write",
    "memo creation",
    "artifact platform",
    "artifact_platform_unconfigured",
    "swarms_artifacts",
    "research.refused",
    "research/deliver",
)
_OUTPUT_PUBLISH_TOKENS = (
    "output.publish",
    "output.refused",
    "output_publish",
    "publish_output",
)


def sanitize_problem_text(raw: object, *, max_chars: Optional[int] = None) -> str:
    """Strip terminal escapes and control characters, collapse multiline text; preserve full text unless `max_chars` is set."""
    if not isinstance(raw, str) or not raw:
        return ""
    cleaned = _ANSI_OSC_RE.sub("", raw)
    cleaned = _ANSI_CSI_RE.sub("", cleaned)
    cleaned = _ANSI_ESC_RE.sub("", cleaned)
    cleaned = _CONTROL_CHAR_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars is None:
        return cleaned
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return "…"
    return cleaned[: max_chars - 1].rstrip() + "…"


def _clean_opt_str(raw: object) -> Optional[str]:
    text = sanitize_problem_text(raw)
    return text or None


def _parse_iso_epoch(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _detect_artifact_op(
    *,
    code: str,
    stage: Optional[str],
    upstream_code: Optional[str],
    cause: str,
    explicit_op: Optional[str] = None,
) -> Optional[str]:
    if explicit_op:
        low_op = explicit_op.lower()
        if any(tok in low_op for tok in ("output.publish", "output.refused", "publish")):
            return "output.publish"
        if any(tok in low_op for tok in ("artifact", "memo", "research.deliver", "research.refused")):
            return "research.artifact.write"
        return explicit_op
    haystack = " ".join(
        part.lower() for part in (code, stage or "", upstream_code or "", cause) if part
    )
    if any(tok in haystack for tok in _OUTPUT_PUBLISH_TOKENS):
        return "output.publish"
    if any(tok in haystack for tok in _ARTIFACT_WRITE_TOKENS):
        return "research.artifact.write"
    return None


@dataclass(frozen=True, slots=True)
class ProblemRecord:
    """Bounded, sanitized structured problem record preserved from API problem payloads."""

    problem_id: str
    code: str
    cause: str
    severity: str = "error"
    task_id: Optional[str] = None
    source: Optional[str] = None
    stage: Optional[str] = None
    upstream_code: Optional[str] = None
    upstream_status: Optional[int] = None
    since: Optional[str] = None
    last_seen: Optional[str] = None
    in_doubt: Optional[bool] = None
    effect_certainty: Optional[str] = None
    resolved: bool = False
    resolved_at: Optional[str] = None
    evidence_ref: Optional[str] = None
    artifact_op: Optional[str] = None
    effect_kind: Optional[str] = None
    actor_id: Optional[str] = None
    upstream_detail: Mapping[str, str] = field(default_factory=dict)
    state: str = "active"

    def __post_init__(self) -> None:
        normalized_state = (self.state or "active").strip().lower()
        if normalized_state not in {"active", "recovered", "resolved"}:
            normalized_state = "resolved" if normalized_state in _RESOLVED_STATES else "active"
        if normalized_state == "active" and self.resolved:
            normalized_state = "resolved"
        elif normalized_state in {"recovered", "resolved"} and not self.resolved:
            object.__setattr__(self, "resolved", True)
        if normalized_state != self.state:
            object.__setattr__(self, "state", normalized_state)
        if self.upstream_detail is None:
            object.__setattr__(self, "upstream_detail", {})

    @property
    def freshness_epoch_s(self) -> Optional[float]:
        for ts in (self.resolved_at, self.last_seen, self.since):
            epoch = _parse_iso_epoch(ts)
            if epoch is not None:
                return epoch
        return None

    @property
    def identity_key(self) -> tuple[str, ...]:
        if self.problem_id:
            return ("id", self.problem_id)
        return ("task_code", self.task_id or "", self.code)


@dataclass(frozen=True, slots=True)
class TaskSnapshot:
    """Task row projected from `/tasks` with matching problem records attached."""

    task_id: str
    state: str
    actor_id: Optional[str] = None
    problems: tuple[ProblemRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactCustodyFailure:
    """Upstream artifact write/publish failure surfaced independently of `/outputs`."""

    operation: str
    disposition: str
    code: str
    detail: str
    effect_certainty: Optional[str] = None
    task_id: Optional[str] = None
    operation_id: Optional[str] = None
    in_doubt: bool = False


def _extract_evidence_ref(prob: Mapping[str, Any], raw_cause: str) -> Optional[str]:
    for key in ("evidence_ref", "operation_id", "call_id", "receipt_id", "request_id"):
        val = _clean_opt_str(prob.get(key))
        if val:
            return f"{key}={val}" if key in {"operation_id", "call_id", "receipt_id"} else val
    upstream_detail = prob.get("upstream_detail")
    if isinstance(upstream_detail, Mapping):
        for key in ("operation_id", "call_id", "receipt_id", "deadline_kind"):
            val = _clean_opt_str(upstream_detail.get(key))
            if val:
                return f"{key}={val}"
    if match := _CALL_ID_RE.search(raw_cause):
        token = sanitize_problem_text(match.group(1)).rstrip(".,;:")
        if token:
            return f"ref={token}"
    return None


def _parse_single_problem(prob: object, *, index: int) -> Optional[ProblemRecord]:
    if isinstance(prob, str):
        clean = sanitize_problem_text(prob)
        if not clean:
            return None
        return ProblemRecord(
            problem_id=f"problem:{index}",
            code="problem",
            cause=clean,
            severity="error",
        )
    if not isinstance(prob, Mapping):
        return None
    code = _clean_opt_str(prob.get("code") or prob.get("kind")) or "problem"
    task_id = _clean_opt_str(prob.get("task_id"))
    problem_id = (
        _clean_opt_str(prob.get("id") or prob.get("problem_id"))
        or (f"task:{task_id}:{code}" if task_id else f"problem:{code}:{index}")
    )
    raw_cause = ""
    for field_name in ("cause", "detail", "message", "title", "reason"):
        val = prob.get(field_name)
        if isinstance(val, str) and val.strip():
            raw_cause = val
            break
    cause = sanitize_problem_text(raw_cause)
    severity = (_clean_opt_str(prob.get("severity")) or "error").lower()
    raw_upstream_detail = prob.get("upstream_detail")
    upstream_detail: dict[str, str] = {}
    if isinstance(raw_upstream_detail, Mapping):
        for raw_k, raw_v in raw_upstream_detail.items():
            clean_k = _clean_opt_str(str(raw_k))
            if not clean_k or raw_v is None:
                continue
            clean_v = _clean_opt_str(raw_v if isinstance(raw_v, str) else str(raw_v))
            if clean_v:
                upstream_detail[clean_k] = clean_v

    source = _clean_opt_str(prob.get("source") or prob.get("service"))
    stage = _clean_opt_str(prob.get("stage"))
    upstream_code = _clean_opt_str(
        prob.get("upstream_code")
        or upstream_detail.get("error_code")
        or upstream_detail.get("upstream_code")
    )
    effect_kind = _clean_opt_str(
        prob.get("effect_kind")
        or prob.get("tool")
        or upstream_detail.get("effect_kind")
        or upstream_detail.get("tool")
    )
    actor_id = _clean_opt_str(
        prob.get("actor_id")
        or prob.get("worker_id")
        or prob.get("container_id")
        or upstream_detail.get("actor_id")
    )
    raw_status = prob.get("upstream_status")
    upstream_status = raw_status if type(raw_status) is int and 100 <= raw_status <= 599 else None
    since = _clean_opt_str(prob.get("since") or prob.get("created_at"))
    last_seen = _clean_opt_str(prob.get("last_seen") or prob.get("updated_at"))
    raw_in_doubt = prob.get("in_doubt")
    in_doubt = raw_in_doubt if isinstance(raw_in_doubt, bool) else None

    effect_certainty = _clean_opt_str(
        prob.get("effect_certainty") or prob.get("uncertainty"),
    )
    if effect_certainty is None and upstream_detail:
        effect_certainty = _clean_opt_str(upstream_detail.get("effect_certainty"))
    if effect_certainty is None and raw_cause:
        if match := _EFFECT_CERTAINTY_RE.search(raw_cause):
            effect_certainty = match.group(1).lower()
    if effect_certainty is not None:
        effect_certainty = effect_certainty.lower()
        if effect_certainty == "unknown" and in_doubt is None:
            in_doubt = True

    resolved_at = _clean_opt_str(prob.get("resolved_at"))
    raw_state = (_clean_opt_str(prob.get("state") or prob.get("status")) or "").lower()
    raw_recovered = prob.get("recovered") is True
    raw_active = prob.get("active")
    if raw_recovered or raw_state == "recovered":
        state = "recovered"
        resolved = True
    elif (
        prob.get("resolved") is True
        or raw_state in _RESOLVED_STATES
        or resolved_at is not None
        or raw_active is False
    ):
        state = "resolved"
        resolved = True
    else:
        state = "active"
        resolved = False
    evidence_ref = _extract_evidence_ref(prob, raw_cause)
    explicit_op = _clean_opt_str(prob.get("operation") or prob.get("artifact_op") or prob.get("tool"))
    artifact_op = _detect_artifact_op(
        code=code,
        stage=stage,
        upstream_code=upstream_code,
        cause=cause,
        explicit_op=explicit_op,
    )
    if not cause and code == "problem":
        return None
    return ProblemRecord(
        problem_id=problem_id,
        code=code,
        cause=cause or upstream_code or code,
        severity=severity,
        task_id=task_id,
        source=source,
        stage=stage,
        upstream_code=upstream_code,
        upstream_status=upstream_status,
        since=since,
        last_seen=last_seen,
        in_doubt=in_doubt,
        effect_certainty=effect_certainty,
        resolved=resolved,
        resolved_at=resolved_at,
        evidence_ref=evidence_ref,
        artifact_op=artifact_op,
        effect_kind=effect_kind,
        actor_id=actor_id,
        upstream_detail=upstream_detail,
        state=state,
    )


def _should_supersede(existing: ProblemRecord, candidate: ProblemRecord) -> bool:
    existing_ts = existing.freshness_epoch_s
    candidate_ts = candidate.freshness_epoch_s
    if existing_ts is not None and candidate_ts is not None:
        if candidate_ts > existing_ts:
            return True
        if candidate_ts < existing_ts:
            return False
        if candidate.resolved and not existing.resolved:
            return True
        if existing.resolved and not candidate.resolved:
            return False
        return True
    if candidate.resolved and not existing.resolved:
        return True
    if existing.resolved and not candidate.resolved:
        return False
    return True


def _dedupe_records(records: Sequence[ProblemRecord]) -> tuple[ProblemRecord, ...]:
    merged: dict[tuple[str, ...], ProblemRecord] = {}
    order: list[tuple[str, ...]] = []
    for rec in records:
        key = rec.identity_key
        if key not in merged:
            merged[key] = rec
            order.append(key)
        elif _should_supersede(merged[key], rec):
            merged[key] = rec
    return tuple(merged[key] for key in order)


def extract_problem_records(raw_problems: object) -> tuple[ProblemRecord, ...]:
    """Parse API `problems` array into sanitized, deduplicated `ProblemRecord`s without truncating `cause`."""
    if not isinstance(raw_problems, list):
        return ()
    parsed: list[ProblemRecord] = []
    for idx, item in enumerate(raw_problems):
        record = _parse_single_problem(item, index=idx)
        if record is not None:
            parsed.append(record)
    return _dedupe_records(parsed)


def reconcile_problem_records(
    current: Sequence[ProblemRecord],
    incoming: Sequence[ProblemRecord],
    *,
    problems_observed: bool = False,
) -> tuple[ProblemRecord, ...]:
    """Merge problem records; an authoritative snapshot (`problems_observed=True`) marks absent prior problems resolved."""
    if not current:
        return _dedupe_records(incoming)
    if not problems_observed:
        if not incoming:
            return _dedupe_records(current)
        return _dedupe_records((*current, *incoming))

    cur_deduped = _dedupe_records(current)
    inc_deduped = _dedupe_records(incoming)
    inc_keys = {rec.identity_key for rec in inc_deduped}
    reconciled_current: list[ProblemRecord] = []
    for rec in cur_deduped:
        if rec.identity_key not in inc_keys and not rec.resolved:
            reconciled_current.append(replace(rec, resolved=True, state="resolved"))
        else:
            reconciled_current.append(rec)
    return _dedupe_records((*reconciled_current, *inc_deduped))


def extract_tasks_with_problems(
    raw_tasks: object,
    problems: Sequence[ProblemRecord],
) -> tuple[TaskSnapshot, ...]:
    """Extract tasks from `/tasks` and attach matching task-scoped `ProblemRecord`s."""
    by_task: dict[str, list[ProblemRecord]] = {}
    for rec in problems:
        if rec.task_id:
            by_task.setdefault(rec.task_id, []).append(rec)

    items: list[TaskSnapshot] = []
    seen_ids: set[str] = set()
    raw_list = raw_tasks.get("items") if isinstance(raw_tasks, Mapping) else None
    if isinstance(raw_list, list):
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                continue
            tid = _clean_opt_str(entry.get("task_id") or entry.get("id"))
            if not tid:
                continue
            state = _clean_opt_str(entry.get("state") or entry.get("status")) or "unknown"
            actor_id = _clean_opt_str(entry.get("actor_id") or entry.get("worker_id"))
            seen_ids.add(tid)
            items.append(
                TaskSnapshot(
                    task_id=tid,
                    state=state,
                    actor_id=actor_id,
                    problems=tuple(by_task.get(tid, ())),
                )
            )
    for tid, recs in by_task.items():
        if tid not in seen_ids:
            any_unresolved = any(not r.resolved for r in recs)
            items.append(
                TaskSnapshot(
                    task_id=tid,
                    state="blocked" if any_unresolved else "resolved",
                    problems=tuple(recs),
                )
            )
    return tuple(items)


def extract_artifact_custody_failures(
    problem_records: Sequence[ProblemRecord],
    *,
    events: Sequence[EventEntry] = (),
    raw_status: Optional[Mapping[str, Any]] = None,
    report: Optional[Mapping[str, Any]] = None,
) -> tuple[ArtifactCustodyFailure, ...]:
    """Extract upstream artifact custody failures independently of `/outputs`."""
    failures: list[ArtifactCustodyFailure] = []
    seen: set[tuple[str, str, Optional[str], Optional[str]]] = set()

    def _add(item: ArtifactCustodyFailure) -> None:
        key = (item.operation, item.code, item.task_id, item.operation_id)
        if key not in seen:
            seen.add(key)
            failures.append(item)

    for rec in problem_records:
        if rec.resolved or rec.artifact_op is None:
            continue
        if rec.effect_certainty == "not_applied":
            disposition = "refused"
        elif rec.effect_certainty == "unknown" or rec.in_doubt is True:
            disposition = "effect_certainty_unknown"
        else:
            disposition = "failed"
        _add(
            ArtifactCustodyFailure(
                operation=rec.artifact_op,
                disposition=disposition,
                code=rec.upstream_code or rec.code,
                detail=rec.cause,
                effect_certainty=rec.effect_certainty,
                task_id=rec.task_id,
                operation_id=rec.evidence_ref,
                in_doubt=bool(rec.in_doubt or rec.effect_certainty == "unknown"),
            )
        )

    for container in (raw_status, report):
        if not isinstance(container, Mapping):
            continue
        raw_custody = container.get("artifact_custody") or container.get("artifact_failures")
        raw_list = raw_custody.get("failures") if isinstance(raw_custody, Mapping) else raw_custody
        if not isinstance(raw_list, list):
            continue
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                continue
            op = _clean_opt_str(entry.get("operation") or entry.get("tool") or entry.get("kind"))
            code = _clean_opt_str(entry.get("code") or entry.get("refusal_code")) or "artifact_custody_failed"
            detail = sanitize_problem_text(
                entry.get("detail") or entry.get("cause") or entry.get("message") or code,
            )
            cert = _clean_opt_str(entry.get("effect_certainty"))
            cert_low = cert.lower() if cert else None
            if cert_low == "not_applied" or str(entry.get("disposition") or "").lower() == "refused":
                disposition = "refused"
            elif cert_low == "unknown" or entry.get("in_doubt") is True:
                disposition = "effect_certainty_unknown"
            else:
                disposition = _clean_opt_str(entry.get("disposition")) or "failed"
            _add(
                ArtifactCustodyFailure(
                    operation=op or _detect_artifact_op(code=code, stage=None, upstream_code=None, cause=detail) or "research.artifact.write",
                    disposition=disposition,
                    code=code,
                    detail=detail,
                    effect_certainty=cert_low,
                    task_id=_clean_opt_str(entry.get("task_id")),
                    operation_id=_clean_opt_str(entry.get("operation_id") or entry.get("call_id")),
                    in_doubt=bool(entry.get("in_doubt") is True or cert_low == "unknown"),
                )
            )

    for ev in events:
        kind_low = ev.kind.strip().lower()
        summary_clean = sanitize_problem_text(ev.summary)
        summary_low = summary_clean.lower()
        is_artifact_event = kind_low in {
            "research.artifact.write",
            "research.refused",
            "output.publish",
            "output.refused",
            "artifact.write_failed",
            "output.publish_failed",
        } or (
            any(tok in kind_low for tok in ("artifact", "output.publish", "research.refused"))
            and (ev.severity == "error" or any(tok in summary_low for tok in ("refused", "failed", "unconfigured", "unavailable", "unknown")))
        )
        if not is_artifact_event:
            continue
        is_failure = (
            ev.severity == "error"
            or "refused" in kind_low
            or "fail" in kind_low
            or any(tok in summary_low for tok in ("refused", "failed", "unconfigured", "unavailable", "effect_certainty=unknown", "not_applied"))
        )
        if not is_failure:
            continue
        op = "output.publish" if "output" in kind_low else "research.artifact.write"
        cert_match = _EFFECT_CERTAINTY_RE.search(summary_clean)
        cert_low = cert_match.group(1).lower() if cert_match else None
        if cert_low == "not_applied" or "refused" in kind_low or "unconfigured" in summary_low:
            disposition = "refused"
            cert_low = cert_low or ("not_applied" if "refused" in kind_low else None)
        elif cert_low == "unknown" or "in_doubt" in summary_low:
            disposition = "effect_certainty_unknown"
        else:
            disposition = "failed"
        _add(
            ArtifactCustodyFailure(
                operation=op,
                disposition=disposition,
                code="artifact_platform_unconfigured" if "artifact_platform_unconfigured" in summary_low else kind_low,
                detail=summary_clean or kind_low,
                effect_certainty=cert_low,
                in_doubt=(disposition == "effect_certainty_unknown"),
            )
        )

    return tuple(failures)


def select_preview_blocker(records: Sequence[ProblemRecord]) -> Optional[ProblemRecord]:
    """Select one actionable unresolved blocker for Preview (skipping resolved records)."""
    unresolved = [rec for rec in records if not rec.resolved]
    if not unresolved:
        return None
    severity_rank = {"fatal": 3, "critical": 3, "error": 2, "warning": 1, "warn": 1, "info": 0}
    return max(
        unresolved,
        key=lambda r: (
            severity_rank.get(r.severity, 2),
            1 if r.task_id else 0,
            r.freshness_epoch_s or 0.0,
        ),
    )


def format_problem_legacy_line(rec: ProblemRecord) -> str:
    """Format a full sanitized string for `RunObservation.problems` (never truncating `cause`)."""
    code_tag = (
        f"{rec.code}/{rec.upstream_code}"
        if rec.upstream_code and rec.upstream_code != rec.code
        else rec.code
    )
    prefix = f"[{code_tag}]"
    subject_parts: list[str] = []
    if rec.task_id:
        subject_parts.append(rec.task_id)
    if rec.actor_id and rec.actor_id != rec.task_id:
        subject_parts.append(rec.actor_id)
    if rec.effect_kind:
        subject_parts.append(rec.effect_kind)
    if subject_parts:
        prefix += " " + " · ".join(subject_parts)
    if rec.state == "recovered":
        prefix += " (recovered)"
    elif rec.resolved:
        prefix += " (resolved)"
    has_cause = bool(rec.cause and rec.cause not in {rec.code, rec.upstream_code})
    if has_cause:
        sep = ": " if (subject_parts or rec.resolved) else " "
        return sanitize_problem_text(f"{prefix}{sep}{rec.cause}")
    return sanitize_problem_text(prefix)


def format_preview_blocker(rec: ProblemRecord, *, max_chars: Optional[int] = MAX_PREVIEW_BLOCKER_CHARS) -> str:
    """Format one concise actionable task/run blocker for single-line Preview banners."""
    head = f"{rec.task_id}: " if rec.task_id else ""
    code_part = f"{rec.code}" + (f"/{rec.upstream_code}" if rec.upstream_code and rec.upstream_code != rec.code else "")
    text = f"{head}{code_part} — {rec.cause}" if rec.cause and rec.cause != rec.code else f"{head}{code_part}"
    return sanitize_problem_text(text, max_chars=max_chars)


def format_task_problem_line(rec: ProblemRecord, *, max_chars: Optional[int] = None) -> str:
    """Format a task-attached problem with full sanitized cause, uncertainty, and reference."""
    parts: list[str] = [f"[{rec.code}]"]
    if rec.state == "recovered":
        parts.append("recovered")
    elif rec.resolved:
        parts.append("resolved")
    if rec.upstream_code and rec.upstream_code != rec.code:
        parts.append(rec.upstream_code)
    if rec.actor_id and rec.actor_id != rec.task_id:
        parts.append(rec.actor_id)
    if rec.effect_kind:
        parts.append(rec.effect_kind)
    if rec.effect_certainty:
        parts.append(f"effect_certainty={rec.effect_certainty}")
    elif rec.in_doubt is True:
        parts.append("in_doubt")
    if rec.evidence_ref:
        parts.append(rec.evidence_ref)
    header = " · ".join(parts)
    body = f"{header}: {rec.cause}" if rec.cause and rec.cause != rec.code else header
    return sanitize_problem_text(body, max_chars=max_chars)


def format_artifact_custody_summary(failure: ArtifactCustodyFailure, *, max_chars: Optional[int] = None) -> str:
    """Format an artifact custody failure summary (untruncated unless `max_chars` is passed for compact Preview)."""
    bits = [failure.operation, failure.disposition]
    if failure.effect_certainty and failure.effect_certainty not in failure.disposition:
        bits.append(f"effect_certainty={failure.effect_certainty}")
    if failure.code and failure.code not in {failure.operation, failure.disposition}:
        bits.append(failure.code)
    if failure.task_id:
        bits.append(f"task={failure.task_id}")
    if failure.operation_id:
        bits.append(failure.operation_id)
    head = " · ".join(bits)
    if failure.detail and failure.detail not in {failure.code, failure.operation}:
        return sanitize_problem_text(f"{head} — {failure.detail}", max_chars=max_chars)
    return sanitize_problem_text(head, max_chars=max_chars)


def _claim_diagnostic_key(key: tuple[Any, ...]) -> bool:
    with _DIAGNOSTIC_LOG_LOCK:
        if key in _LOGGED_DIAGNOSTIC_KEYS:
            return False
        _LOGGED_DIAGNOSTIC_KEYS[key] = None
        while len(_LOGGED_DIAGNOSTIC_KEYS) > _MAX_DIAGNOSTIC_DEDUP_KEYS:
            _LOGGED_DIAGNOSTIC_KEYS.pop(next(iter(_LOGGED_DIAGNOSTIC_KEYS)))
        return True


def clear_logged_problem_diagnostics(*, run_id: Optional[str] = None) -> None:
    """Clear deduplication state for problem/custody diagnostic logs (optionally scoped to one run)."""
    with _DIAGNOSTIC_LOG_LOCK:
        if run_id is None:
            _LOGGED_DIAGNOSTIC_KEYS.clear()
            return
        for key in [k for k in _LOGGED_DIAGNOSTIC_KEYS if len(k) > 1 and k[1] == run_id]:
            _LOGGED_DIAGNOSTIC_KEYS.pop(key, None)


def log_observed_problem_diagnostics(
    run_id: str,
    problem_records: Sequence[ProblemRecord],
    artifact_custody_failures: Sequence[ArtifactCustodyFailure],
    *,
    origin: Optional[str] = None,
    source: str = "projection",
) -> None:
    """Log deduped WARNING diagnostics for new unresolved task blockers and artifact custody failures."""
    if not _LOGGER.isEnabledFor(logging.WARNING):
        return
    for rec in problem_records:
        if rec.resolved:
            continue
        is_blocker = (
            rec.code in _TASK_BLOCKER_CODES
            or rec.task_id is not None
            or rec.severity in {"error", "fatal", "critical"}
        )
        if not is_blocker:
            continue
        dedup_key = (
            "problem",
            run_id,
            rec.identity_key,
            rec.code,
            rec.upstream_code,
            rec.cause,
            rec.effect_certainty,
        )
        if not _claim_diagnostic_key(dedup_key):
            continue
        _LOGGER.warning(
            format_diagnostic_fields(
                "problem.task_blocker_observed",
                run_id=run_id,
                origin=origin,
                source=source,
                problem_id=rec.problem_id,
                task_id=rec.task_id,
                code=rec.code,
                upstream_code=rec.upstream_code,
                upstream_status=rec.upstream_status,
                severity=rec.severity,
                effect_certainty=rec.effect_certainty,
                in_doubt=rec.in_doubt,
                evidence_ref=rec.evidence_ref,
                reason=rec.cause,
            )
        )
    for failure in artifact_custody_failures:
        dedup_key = (
            "artifact_custody",
            run_id,
            failure.operation,
            failure.disposition,
            failure.code,
            failure.effect_certainty,
            failure.task_id,
            failure.operation_id,
            failure.detail,
        )
        if not _claim_diagnostic_key(dedup_key):
            continue
        _LOGGER.warning(
            format_diagnostic_fields(
                "artifact.custody_failure_observed",
                run_id=run_id,
                origin=origin,
                source=source,
                operation=failure.operation,
                disposition=failure.disposition,
                code=failure.code,
                effect_certainty=failure.effect_certainty,
                in_doubt=failure.in_doubt,
                task_id=failure.task_id,
                operation_id=failure.operation_id,
                reason=failure.detail,
            )
        )
