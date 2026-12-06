"""Typed `hillclimb.research_log.v2` schema, invariants, anomaly detection, and verifier.

Provides strict frozen dataclasses (`AuthorRef`, `CausalEdge`, `Measurement`,
`ArtifactRef`, `CitationRef`, `ResearchLogEntry`), a 15-category scientific
typology, strict verdict/authority enums, hash-chained append-only verification
(`verify_research_log`), and public-vs-sealed anomaly detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

__all__ = [
    "ANOMALY_CODES",
    "ArtifactRef",
    "AuthorRef",
    "CausalEdge",
    "CitationRef",
    "GENESIS_SHA256",
    "Measurement",
    "RESEARCH_LOG_ENTRY_SCHEMA",
    "RESEARCH_LOG_SCHEMA_V1",
    "RESEARCH_LOG_SCHEMA_V2",
    "ResearchLogEntry",
    "VALID_AUTHORITIES",
    "VALID_AUTHOR_KINDS",
    "VALID_EDGE_RELS",
    "VALID_LOG_CATEGORIES",
    "VALID_VERDICTS",
    "VerificationReport",
    "detect_actor_anomalies",
    "normalize_verdict",
    "sha256_line",
    "verify_research_log",
]

RESEARCH_LOG_SCHEMA_V1 = "hillclimb.research_log_entry.v1"
RESEARCH_LOG_SCHEMA_V2 = "hillclimb.research_log.v2"
RESEARCH_LOG_ENTRY_SCHEMA = RESEARCH_LOG_SCHEMA_V2
GENESIS_SHA256 = "sha256:genesis"

VALID_LOG_CATEGORIES: frozenset[str] = frozenset(
    {
        "run_start",
        "step",
        "actor",
        "fork",
        "objective",
        "observation",
        "hypothesis",
        "experiment",
        "dead_end",
        "correction",
        "takeaway",
        "synthesis",
        "promotion",
        "failure",
        "summary",
    }
)

VALID_AUTHORITIES: frozenset[str] = frozenset(
    {
        "runtime",
        "harness_public",
        "harness_sealed",
        "agent_claim",
        "coordinator_synthesis",
        "human_directive",
    }
)

VALID_AUTHOR_KINDS: frozenset[str] = frozenset(
    {"runtime", "harness", "agent", "coordinator", "human"}
)

VALID_EDGE_RELS: frozenset[str] = frozenset(
    {
        "forked_from",
        "tests",
        "derived_from",
        "evidenced_by",
        "corrects",
        "supersedes",
        "synthesizes",
    }
)

VALID_VERDICTS: frozenset[str] = frozenset(
    {"BASELINE", "KEEP", "DISCARD", "TIE", "ERROR"}
)

ANOMALY_CODES: frozenset[str] = frozenset(
    {
        "PUBLIC_SEALED_CRASH",
        "SUBMITTED_NOT_BEST_PUBLIC",
        "SUBMITTED_UNEVALUATED_EDIT",
        "LARGE_OVERFIT_GAP",
        "UNCHANGED_SUBMISSION",
        "ZERO_PUBLIC_EVALS",
    }
)


def sha256_line(raw_line: str) -> str:
    """Compute canonical `sha256:<hex>` digest over a single serialized JSONL line."""
    return "sha256:" + hashlib.sha256(raw_line.encode("utf-8")).hexdigest()


def normalize_verdict(raw: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Normalize any free-form verdict into `VALID_VERDICTS`, returning `(canonical, raw_if_mapped)`."""
    if raw is None:
        return None, None
    cleaned = raw.strip().upper()
    if not cleaned:
        return None, None
    if cleaned in VALID_VERDICTS:
        return cleaned, None
    if any(tok in cleaned for tok in ("REVERT", "REJECT", "DISCARD", "REGRESS", "WORSE")):
        return "DISCARD", cleaned
    if any(tok in cleaned for tok in ("FAIL", "ERR", "CRASH", "TIMEOUT", "INVALID")):
        return "ERROR", cleaned
    if any(tok in cleaned for tok in ("KEEP", "ACCEPT", "PROMOTE", "BEST", "WIN")):
        return "KEEP", cleaned
    if any(tok in cleaned for tok in ("BASE", "SEED", "INIT")):
        return "BASELINE", cleaned
    if any(tok in cleaned for tok in ("TIE", "NEUTRAL", "UNCHANGED", "SAME")):
        return "TIE", cleaned
    return "DISCARD", cleaned


@dataclass(frozen=True, slots=True)
class AuthorRef:
    """Structured provenance of who emitted a research-log node."""

    kind: str = "runtime"
    id: str = "runtime"
    role: str = ""
    model: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "role": self.role,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AuthorRef":
        kind = str(raw.get("kind") or "runtime").strip().lower()
        if kind not in VALID_AUTHOR_KINDS:
            kind = "agent" if kind else "runtime"
        return cls(
            kind=kind,
            id=str(raw.get("id") or "runtime"),
            role=str(raw.get("role") or ""),
            model=str(raw["model"]) if raw.get("model") else None,
        )


@dataclass(frozen=True, slots=True)
class CausalEdge:
    """Typed backward-pointing causal link (`target.seq < self.seq`)."""

    rel: str
    target_id: str

    def to_dict(self) -> dict[str, str]:
        return {"rel": self.rel, "target_id": self.target_id}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Optional["CausalEdge"]:
        rel = str(raw.get("rel") or "").strip().lower()
        target = str(raw.get("target_id") or "").strip()
        if not rel or not target:
            return None
        return cls(rel=rel, target_id=target)


@dataclass(frozen=True, slots=True)
class Measurement:
    """Unit-tagged ground-truth measurement separating raw domain units from 0..100 scale."""

    metric_name: str
    normalized_0_100: Optional[float] = None
    raw_value: Optional[float] = None
    raw_unit: str = ""
    split: str = ""
    baseline_0_100: Optional[float] = None
    delta_vs_incumbent: Optional[float] = None
    seeds_evaluated: Optional[int] = None
    strata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "normalized_0_100": self.normalized_0_100,
            "raw_value": self.raw_value,
            "raw_unit": self.raw_unit,
            "split": self.split,
            "baseline_0_100": self.baseline_0_100,
            "delta_vs_incumbent": self.delta_vs_incumbent,
            "seeds_evaluated": self.seeds_evaluated,
            "strata": dict(self.strata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Measurement":
        def _opt_float(key: str) -> Optional[float]:
            v = raw.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
            return None

        raw_seeds = raw.get("seeds_evaluated")
        raw_strata = raw.get("strata")
        return cls(
            metric_name=str(raw.get("metric_name") or "score"),
            normalized_0_100=_opt_float("normalized_0_100"),
            raw_value=_opt_float("raw_value"),
            raw_unit=str(raw.get("raw_unit") or ""),
            split=str(raw.get("split") or ""),
            baseline_0_100=_opt_float("baseline_0_100"),
            delta_vs_incumbent=_opt_float("delta_vs_incumbent"),
            seeds_evaluated=int(raw_seeds) if isinstance(raw_seeds, int) and not isinstance(raw_seeds, bool) else None,
            strata=MappingProxyType(dict(raw_strata)) if isinstance(raw_strata, Mapping) else MappingProxyType({}),
        )


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    """Content-addressed code/artifact provenance for an attempt or champion submission."""

    path: Optional[str] = None
    sha256: Optional[str] = None
    parent_sha256: Optional[str] = None
    attempt_id: Optional[str] = None
    diff_added: Optional[int] = None
    diff_removed: Optional[int] = None
    diff_symbols: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "path": self.path,
            "sha256": self.sha256,
            "parent_sha256": self.parent_sha256,
            "attempt_id": self.attempt_id,
            "diff_added": self.diff_added,
            "diff_removed": self.diff_removed,
        }
        if self.diff_symbols:
            doc["diff_symbols"] = list(self.diff_symbols)
        return doc

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArtifactRef":
        def _opt_int(key: str) -> Optional[int]:
            v = raw.get(key)
            return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

        raw_syms = raw.get("diff_symbols")
        syms = tuple(
            str(s).strip()
            for s in (raw_syms if isinstance(raw_syms, (list, tuple)) else ())
            if str(s).strip()
        )
        return cls(
            path=str(raw["path"]) if raw.get("path") else None,
            sha256=str(raw["sha256"]) if raw.get("sha256") else None,
            parent_sha256=str(raw["parent_sha256"]) if raw.get("parent_sha256") else None,
            attempt_id=str(raw["attempt_id"]) if raw.get("attempt_id") else None,
            diff_added=_opt_int("diff_added"),
            diff_removed=_opt_int("diff_removed"),
            diff_symbols=syms,
        )


@dataclass(frozen=True, slots=True)
class CitationRef:
    """Exact citation to a public eval result, trace, build log, or prior entry."""

    source: str
    ref: str
    seed: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"source": self.source, "ref": self.ref}
        if self.seed is not None:
            doc["seed"] = self.seed
        return doc

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Optional["CitationRef"]:
        src = str(raw.get("source") or "").strip()
        ref = str(raw.get("ref") or "").strip()
        if not src or not ref:
            return None
        raw_seed = raw.get("seed")
        seed = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
        return cls(source=src, ref=ref, seed=seed)


@dataclass(frozen=True, slots=True)
class ResearchLogEntry:
    """One immutable append-only node in the `hillclimb.research_log.v2` tree + causal DAG."""

    entry_id: str
    parent_id: Optional[str]
    ts: str
    category: str
    title: str
    text: str = ""
    author: str = "runtime"
    role: str = ""
    model: Optional[str] = None
    step: Optional[int] = None
    score: Optional[float] = None
    delta: Optional[float] = None
    verdict: Optional[str] = None
    correction_of: Optional[str] = None
    forked_from_entry: Optional[str] = None
    artifact: Optional[str] = None
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema: str = RESEARCH_LOG_SCHEMA_V2
    seq: int = 0
    prev_sha256: str = GENESIS_SHA256
    idempotency_key: Optional[str] = None
    authority: str = "runtime"
    author_ref: Optional[AuthorRef] = None
    edges: tuple[CausalEdge, ...] = ()
    measurement: Optional[Measurement] = None
    artifact_ref: Optional[ArtifactRef] = None
    citations: tuple[CitationRef, ...] = ()
    payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        author_obj = self.author_ref or AuthorRef(
            kind="runtime" if self.author == "runtime" else "agent",
            id=self.author,
            role=self.role,
            model=self.model,
        )
        return {
            "schema": self.schema,
            "entry_id": self.entry_id,
            "seq": self.seq,
            "prev_sha256": self.prev_sha256,
            "idempotency_key": self.idempotency_key,
            "parent_id": self.parent_id,
            "ts": self.ts,
            "category": self.category,
            "authority": self.authority,
            "title": self.title,
            "text": self.text,
            "author": self.author,
            "author_ref": author_obj.to_dict(),
            "role": self.role,
            "model": self.model,
            "step": self.step,
            "score": self.score,
            "delta": self.delta,
            "verdict": self.verdict,
            "correction_of": self.correction_of,
            "forked_from_entry": self.forked_from_entry,
            "artifact": self.artifact,
            "edges": [e.to_dict() for e in self.edges],
            "measurement": self.measurement.to_dict() if self.measurement is not None else None,
            "artifact_ref": self.artifact_ref.to_dict() if self.artifact_ref is not None else None,
            "citations": [c.to_dict() for c in self.citations],
            "payload": dict(self.payload),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ResearchLogEntry":
        raw_meta = raw.get("meta")
        meta = MappingProxyType(dict(raw_meta)) if isinstance(raw_meta, Mapping) else MappingProxyType({})
        raw_payload = raw.get("payload")
        payload = MappingProxyType(dict(raw_payload)) if isinstance(raw_payload, Mapping) else MappingProxyType({})
        raw_score = raw.get("score")
        raw_delta = raw.get("delta")
        raw_step = raw.get("step")
        raw_seq = raw.get("seq")
        raw_author_ref = raw.get("author_ref")
        author_ref = AuthorRef.from_dict(raw_author_ref) if isinstance(raw_author_ref, Mapping) else None
        raw_edges = raw.get("edges")
        edges = tuple(
            e
            for item in (raw_edges if isinstance(raw_edges, list) else ())
            if isinstance(item, Mapping) and (e := CausalEdge.from_dict(item)) is not None
        )
        raw_meas = raw.get("measurement")
        measurement = Measurement.from_dict(raw_meas) if isinstance(raw_meas, Mapping) else None
        raw_art_ref = raw.get("artifact_ref")
        artifact_ref = ArtifactRef.from_dict(raw_art_ref) if isinstance(raw_art_ref, Mapping) else None
        raw_cites = raw.get("citations")
        citations = tuple(
            c
            for item in (raw_cites if isinstance(raw_cites, list) else ())
            if isinstance(item, Mapping) and (c := CitationRef.from_dict(item)) is not None
        )
        entry_id = str(raw.get("entry_id") or "")
        seq_val = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else 0
        if seq_val == 0 and entry_id.startswith("rl-") and entry_id[3:].isdigit():
            seq_val = int(entry_id[3:])
        return cls(
            entry_id=entry_id,
            parent_id=str(raw["parent_id"]) if raw.get("parent_id") else None,
            ts=str(raw.get("ts") or ""),
            category=str(raw.get("category") or "observation"),
            title=str(raw.get("title") or ""),
            text=str(raw.get("text") or ""),
            author=str(raw.get("author") or (author_ref.id if author_ref else "runtime")),
            role=str(raw.get("role") or (author_ref.role if author_ref else "")),
            model=str(raw["model"]) if raw.get("model") else (author_ref.model if author_ref else None),
            step=int(raw_step) if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None,
            score=float(raw_score) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None,
            delta=float(raw_delta) if isinstance(raw_delta, (int, float)) and not isinstance(raw_delta, bool) else None,
            verdict=str(raw["verdict"]) if raw.get("verdict") else None,
            correction_of=str(raw["correction_of"]) if raw.get("correction_of") else None,
            forked_from_entry=str(raw["forked_from_entry"]) if raw.get("forked_from_entry") else None,
            artifact=str(raw["artifact"]) if raw.get("artifact") else (artifact_ref.path if artifact_ref else None),
            meta=meta,
            schema=str(raw.get("schema") or RESEARCH_LOG_SCHEMA_V1),
            seq=seq_val,
            prev_sha256=str(raw.get("prev_sha256") or GENESIS_SHA256),
            idempotency_key=str(raw["idempotency_key"]) if raw.get("idempotency_key") else None,
            authority=str(raw.get("authority") or "runtime"),
            author_ref=author_ref,
            edges=edges,
            measurement=measurement,
            artifact_ref=artifact_ref,
            citations=citations,
            payload=payload,
        )


def detect_actor_anomalies(
    *,
    sealed_score: float,
    best_public_score: Optional[float],
    verifier_error: Optional[str],
    seed_sha256: Optional[str],
    submitted_sha256: Optional[str],
    best_public_sha256: Optional[str],
    attempts_total: int,
    loopback: bool = False,
    best_public_shas: Sequence[str] | frozenset[str] | set[str] | None = None,
    evaluated_public_shas: Sequence[str] | frozenset[str] | set[str] | None = None,
) -> tuple[str, ...]:
    """Detect mechanical sanity anomalies between an actor's public trials and sealed submission."""
    flags: list[str] = []
    if verifier_error and best_public_score is not None and best_public_score >= 10.0:
        flags.append("PUBLIC_SEALED_CRASH")

    tied_best: set[str] = {s for s in (best_public_shas or ()) if s}
    if best_public_sha256:
        tied_best.add(best_public_sha256)
    eval_set: Optional[set[str]] = (
        {s for s in evaluated_public_shas if s} if evaluated_public_shas is not None else None
    )
    if (
        tied_best
        and submitted_sha256
        and submitted_sha256 not in tied_best
        and best_public_score is not None
    ):
        if eval_set is not None and submitted_sha256 not in eval_set:
            flags.append("SUBMITTED_UNEVALUATED_EDIT")
        elif best_public_score > sealed_score + 2.0:
            flags.append("SUBMITTED_NOT_BEST_PUBLIC")

    if (
        not verifier_error
        and best_public_score is not None
        and (best_public_score - sealed_score) >= 15.0
    ):
        flags.append("LARGE_OVERFIT_GAP")
    if seed_sha256 and submitted_sha256 and submitted_sha256 == seed_sha256:
        flags.append("UNCHANGED_SUBMISSION")
    if not loopback and attempts_total == 0:
        flags.append("ZERO_PUBLIC_EVALS")
    return tuple(flags)


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Result of auditing an append-only `research_log.jsonl` against v2 invariants."""

    ok: bool
    entry_count: int
    v2_count: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "entry_count": self.entry_count,
            "v2_count": self.v2_count,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def verify_research_log(
    jsonl_path: Path,
    *,
    score_unit: str = "",
) -> VerificationReport:
    """Audit `research_log.jsonl` for hash-chain integrity, acyclic DAG, cross-step forks, and enums."""
    if not jsonl_path.is_file():
        return VerificationReport(False, 0, 0, (f"Missing research log file: {jsonl_path}",), ())

    errors: list[str] = []
    warnings: list[str] = []
    by_id: dict[str, ResearchLogEntry] = {}
    seq_by_id: dict[str, int] = {}
    prev_line_digest = GENESIS_SHA256
    prev_seq = 0
    v2_count = 0

    raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            doc = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(doc, dict):
            errors.append(f"line {line_no}: expected JSON object")
            continue

        entry = ResearchLogEntry.from_dict(doc)
        if not entry.entry_id:
            errors.append(f"line {line_no}: missing entry_id")
            continue
        if entry.entry_id in by_id:
            errors.append(f"line {line_no}: duplicate entry_id {entry.entry_id}")
            continue

        is_v2 = entry.schema == RESEARCH_LOG_SCHEMA_V2
        if is_v2:
            v2_count += 1
            if entry.prev_sha256 != prev_line_digest:
                errors.append(
                    f"line {line_no} ({entry.entry_id}): prev_sha256 mismatch "
                    f"(expected {prev_line_digest}, got {entry.prev_sha256})"
                )
            if entry.seq <= prev_seq:
                errors.append(f"line {line_no} ({entry.entry_id}): non-monotonic seq {entry.seq} <= {prev_seq}")
            if entry.authority not in VALID_AUTHORITIES:
                errors.append(f"line {line_no} ({entry.entry_id}): invalid authority {entry.authority!r}")
            if entry.verdict is not None and entry.verdict not in VALID_VERDICTS:
                errors.append(f"line {line_no} ({entry.entry_id}): non-canonical verdict {entry.verdict!r}")

        if entry.category not in VALID_LOG_CATEGORIES:
            errors.append(f"line {line_no} ({entry.entry_id}): unknown category {entry.category!r}")

        eff_seq = entry.seq if entry.seq > 0 else line_no
        if entry.parent_id is not None:
            if entry.parent_id not in by_id:
                errors.append(f"line {line_no} ({entry.entry_id}): dangling parent_id {entry.parent_id!r}")
            elif seq_by_id[entry.parent_id] >= eff_seq:
                errors.append(f"line {line_no} ({entry.entry_id}): non-backward parent_id {entry.parent_id!r}")

        for edge in entry.edges:
            if edge.rel not in VALID_EDGE_RELS:
                errors.append(f"line {line_no} ({entry.entry_id}): invalid edge rel {edge.rel!r}")
            if edge.target_id not in by_id:
                errors.append(f"line {line_no} ({entry.entry_id}): dangling edge target {edge.target_id!r}")
            else:
                if seq_by_id[edge.target_id] >= eff_seq:
                    errors.append(f"line {line_no} ({entry.entry_id}): non-backward edge to {edge.target_id!r}")
                if edge.rel == "forked_from":
                    target_e = by_id[edge.target_id]
                    if (
                        entry.step is not None
                        and target_e.step is not None
                        and entry.step <= target_e.step
                    ):
                        errors.append(
                            f"line {line_no} ({entry.entry_id}): invalid same/earlier-step fork "
                            f"(step {entry.step} -> {edge.target_id} step {target_e.step})"
                        )

        if entry.correction_of is not None and entry.correction_of not in by_id:
            errors.append(f"line {line_no} ({entry.entry_id}): dangling correction_of {entry.correction_of!r}")

        if score_unit == "pct" and entry.measurement is not None and entry.measurement.normalized_0_100 is not None:
            val = entry.measurement.normalized_0_100
            if val < -1e-6 or val > 100.0 + 1e-6:
                warnings.append(f"line {line_no} ({entry.entry_id}): normalized_0_100={val} outside [0, 100]")

        by_id[entry.entry_id] = entry
        seq_by_id[entry.entry_id] = eff_seq
        prev_seq = eff_seq
        prev_line_digest = sha256_line(stripped)

    return VerificationReport(
        ok=len(errors) == 0,
        entry_count=len(by_id),
        v2_count=v2_count,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
