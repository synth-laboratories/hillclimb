"""Append-only tree-structured Research Log (`research_log.jsonl` + `RESEARCH_LOG.md`).

Implements `ResearchLogTree` over `hillclimb.research_log.v2`: hash-chained
append-only JSONL, typed causal DAG edges, cross-step split-fenced knowledge
briefs, compact terminal trees, and full Markdown lab-notebook export.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

from .research_log_ingest import (
    ParsedAgentEvent,
    ParsedHarnessEval,
    RESEARCH_LOG_SKILL_MARKDOWN,
    SANDBOX_RLOG_CLI_SOURCE,
    extract_diff_symbols,
    parse_agent_research_events,
    parse_harness_events,
)
from .research_log_schema import (
    ANOMALY_CODES,
    ArtifactRef,
    AuthorRef,
    CausalEdge,
    CitationRef,
    GENESIS_SHA256,
    Measurement,
    RESEARCH_LOG_ENTRY_SCHEMA,
    RESEARCH_LOG_SCHEMA_V1,
    RESEARCH_LOG_SCHEMA_V2,
    ResearchLogEntry,
    VALID_AUTHORITIES,
    VALID_AUTHOR_KINDS,
    VALID_EDGE_RELS,
    VALID_LOG_CATEGORIES,
    VALID_VERDICTS,
    VerificationReport,
    detect_actor_anomalies,
    normalize_verdict,
    sha256_line,
    verify_research_log,
)

__all__ = [
    "ANOMALY_CODES",
    "ArtifactRef",
    "AuthorRef",
    "CausalEdge",
    "CitationRef",
    "GENESIS_SHA256",
    "Measurement",
    "ParsedAgentEvent",
    "ParsedHarnessEval",
    "RESEARCH_LOG_ENTRY_SCHEMA",
    "RESEARCH_LOG_SCHEMA_V1",
    "RESEARCH_LOG_SCHEMA_V2",
    "RESEARCH_LOG_SKILL_MARKDOWN",
    "ResearchLogEntry",
    "ResearchLogTree",
    "SANDBOX_RLOG_CLI_SOURCE",
    "VALID_AUTHORITIES",
    "VALID_AUTHOR_KINDS",
    "VALID_EDGE_RELS",
    "VALID_LOG_CATEGORIES",
    "VALID_VERDICTS",
    "VerificationReport",
    "detect_actor_anomalies",
    "extract_diff_symbols",
    "normalize_verdict",
    "parse_agent_research_events",
    "parse_harness_events",
    "verify_research_log",
]

_CATEGORY_BADGE: Mapping[str, str] = {
    "run_start": "ROOT",
    "step": "STEP",
    "actor": "ACTOR",
    "fork": "FORK",
    "objective": "OBJ",
    "observation": "OBS",
    "hypothesis": "HYP",
    "experiment": "EXP",
    "dead_end": "DEAD",
    "correction": "CORR",
    "takeaway": "TAKE",
    "synthesis": "SYNTH",
    "promotion": "CHAMP",
    "failure": "FAIL",
    "summary": "SUM",
}


def _format_score(score: float, delta: Optional[float], *, score_unit: str, split: str = "") -> str:
    prefix = f"{split} " if split else ""
    if score_unit == "pct":
        if delta is not None:
            return f"{prefix}{score:.2f}/100 ({delta:+.2f})"
        return f"{prefix}{score:.2f}/100"
    if delta is not None:
        return f"{prefix}{score:.4f} ({delta:+.4f})"
    return f"{prefix}{score:.4f}"


def _format_entry_line(entry: ResearchLogEntry, *, score_unit: str = "") -> str:
    badge = _CATEGORY_BADGE.get(entry.category, entry.category.upper())
    parts: list[str] = [f"{entry.entry_id} [{badge}]"]
    if entry.author and entry.author != "runtime":
        model_short = f"/{entry.model.split('/')[-1]}" if entry.model else ""
        parts.append(f"{entry.author}{model_short}:")
    parts.append(entry.title)
    extras: list[str] = []

    split_tag = (
        entry.measurement.split
        if entry.measurement is not None and entry.measurement.split
        else str(entry.meta.get("split") or "")
    ).strip().lower()
    split_lbl = "pub" if split_tag == "public" else ("sealed" if split_tag == "sealed" else "")

    eff_score = (
        entry.measurement.normalized_0_100
        if entry.measurement is not None and entry.measurement.normalized_0_100 is not None
        else entry.score
    )
    eff_delta = (
        entry.measurement.delta_vs_incumbent
        if entry.measurement is not None and entry.measurement.delta_vs_incumbent is not None
        else entry.delta
    )
    if eff_score is not None:
        sc_txt = _format_score(eff_score, eff_delta, score_unit=score_unit, split=split_lbl)
        if entry.measurement is not None and entry.measurement.raw_value is not None and entry.measurement.raw_unit:
            sc_txt += f" [{entry.measurement.raw_value:.2f} {entry.measurement.raw_unit}]"
        extras.append(sc_txt)
    if entry.verdict:
        extras.append(entry.verdict.upper())
    if entry.artifact_ref is not None and entry.artifact_ref.attempt_id:
        att_s = entry.artifact_ref.attempt_id
        if entry.artifact_ref.diff_added is not None and entry.artifact_ref.diff_removed is not None:
            att_s += f" (+{entry.artifact_ref.diff_added}/-{entry.artifact_ref.diff_removed})"
        extras.append(att_s)
    elif entry.artifact:
        extras.append(f"artifact={entry.artifact}")
    if entry.meta.get("verifier_error"):
        extras.append(f"err={entry.meta['verifier_error']}")
    raw_anomalies = entry.payload.get("anomaly_flags") or entry.meta.get("anomaly_flags")
    if isinstance(raw_anomalies, (list, tuple)) and raw_anomalies:
        extras.append("ANOMALY=" + ",".join(str(a) for a in raw_anomalies))
    if entry.forked_from_entry:
        extras.append(f"fork<-{entry.forked_from_entry}")
    if entry.correction_of:
        extras.append(f"corrects:{entry.correction_of}")
    tests_targets = [e.target_id for e in entry.edges if e.rel == "tests"]
    if tests_targets:
        extras.append("tests:" + ",".join(tests_targets[:2]))

    line = " ".join(parts)
    if extras:
        line += " | " + " | ".join(extras)
    if entry.text and entry.text.strip() and entry.text.strip() != entry.title.strip():
        snippet = " ".join(entry.text.strip().splitlines())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        line += f" — {snippet}"
    elif entry.artifact_ref is not None and entry.artifact_ref.diff_symbols:
        line += f" — touched: {', '.join(entry.artifact_ref.diff_symbols[:4])}"
    return line


class ResearchLogTree:
    """Thread-safe, hash-chained, strict append-only `v2` Research Log tree + causal DAG."""

    def __init__(self, jsonl_path: Path, *, score_unit: str = "") -> None:
        self.path = jsonl_path.resolve()
        self.score_unit = score_unit
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._entries: list[ResearchLogEntry] = []
        self._by_id: dict[str, ResearchLogEntry] = {}
        self._by_idem: dict[str, ResearchLogEntry] = {}
        self._last_line_sha256: str = GENESIS_SHA256
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.is_file():
            return
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                doc = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(doc, dict) or not doc.get("entry_id"):
                continue
            entry = ResearchLogEntry.from_dict(doc)
            self._entries.append(entry)
            self._by_id[entry.entry_id] = entry
            if entry.idempotency_key:
                self._by_idem[entry.idempotency_key] = entry
            self._last_line_sha256 = sha256_line(stripped)

    def append(
        self,
        category: str,
        title: str,
        *,
        parent_id: Optional[str] = None,
        text: str = "",
        author: str = "runtime",
        author_kind: Optional[str] = None,
        authority: str = "runtime",
        role: str = "",
        model: Optional[str] = None,
        step: Optional[int] = None,
        score: Optional[float] = None,
        delta: Optional[float] = None,
        verdict: Optional[str] = None,
        correction_of: Optional[str] = None,
        forked_from_entry: Optional[str] = None,
        artifact: Optional[str] = None,
        edges: Sequence[CausalEdge] = (),
        measurement: Optional[Measurement] = None,
        artifact_ref: Optional[ArtifactRef] = None,
        citations: Sequence[CitationRef] = (),
        payload: Optional[Mapping[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        ts: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> ResearchLogEntry:
        """Append a single immutable, hash-chained `v2` entry to `research_log.jsonl`."""
        cat = category.strip().lower()
        if cat not in VALID_LOG_CATEGORIES:
            raise ValueError(f"Unsupported research log category {category!r}; expected one of {sorted(VALID_LOG_CATEGORIES)}")
        auth_level = authority.strip().lower()
        if auth_level not in VALID_AUTHORITIES:
            raise ValueError(f"Unsupported authority {authority!r}; expected one of {sorted(VALID_AUTHORITIES)}")
        canon_verdict, raw_verdict = normalize_verdict(verdict)
        clean_payload = dict(payload) if payload else {}
        if raw_verdict:
            clean_payload["raw_verdict"] = raw_verdict

        resolved_author_kind = (author_kind or ("runtime" if author == "runtime" else "agent")).strip().lower()
        if resolved_author_kind not in VALID_AUTHOR_KINDS:
            resolved_author_kind = "agent"

        with self._lock:
            if idempotency_key and idempotency_key in self._by_idem:
                return self._by_idem[idempotency_key]
            if parent_id is not None and parent_id not in self._by_id:
                raise KeyError(f"Unknown parent_id {parent_id!r} in research log {self.path}")
            if correction_of is not None and correction_of not in self._by_id:
                raise KeyError(f"Unknown correction_of {correction_of!r} in research log {self.path}")
            if forked_from_entry is not None:
                if forked_from_entry not in self._by_id:
                    raise KeyError(f"Unknown forked_from_entry {forked_from_entry!r} in research log {self.path}")
                target_fork = self._by_id[forked_from_entry]
                if step is not None and target_fork.step is not None and step <= target_fork.step:
                    raise ValueError(
                        f"Cross-step fork invariant violated: step {step} cannot fork from "
                        f"{forked_from_entry} (step {target_fork.step})"
                    )

            edge_list: list[CausalEdge] = list(edges)
            if forked_from_entry and not any(e.rel == "forked_from" and e.target_id == forked_from_entry for e in edge_list):
                edge_list.append(CausalEdge(rel="forked_from", target_id=forked_from_entry))
            if correction_of and not any(e.rel == "corrects" and e.target_id == correction_of for e in edge_list):
                edge_list.append(CausalEdge(rel="corrects", target_id=correction_of))

            for edge in edge_list:
                if edge.rel not in VALID_EDGE_RELS:
                    raise ValueError(f"Unsupported edge relation {edge.rel!r}")
                if edge.target_id not in self._by_id:
                    raise KeyError(f"Unknown edge target {edge.target_id!r} in research log {self.path}")

            seq = len(self._entries) + 1
            entry_id = f"rl-{seq:04d}"
            eff_score = round(float(score), 4) if score is not None else (
                round(float(measurement.normalized_0_100), 4)
                if measurement is not None and measurement.normalized_0_100 is not None
                else None
            )
            eff_delta = round(float(delta), 4) if delta is not None else (
                round(float(measurement.delta_vs_incumbent), 4)
                if measurement is not None and measurement.delta_vs_incumbent is not None
                else None
            )
            eff_artifact = artifact or (artifact_ref.path if artifact_ref is not None else None)

            entry = ResearchLogEntry(
                entry_id=entry_id,
                parent_id=parent_id,
                ts=ts.strip() if (isinstance(ts, str) and ts.strip()) else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                category=cat,
                title=(title.strip() or cat)[:160],
                text=text.strip()[:600],
                author=author,
                role=role,
                model=model,
                step=step,
                score=eff_score,
                delta=eff_delta,
                verdict=canon_verdict,
                correction_of=correction_of,
                forked_from_entry=forked_from_entry,
                artifact=eff_artifact,
                meta=MappingProxyType(dict(meta)) if meta else MappingProxyType({}),
                schema=RESEARCH_LOG_SCHEMA_V2,
                seq=seq,
                prev_sha256=self._last_line_sha256,
                idempotency_key=idempotency_key,
                authority=auth_level,
                author_ref=AuthorRef(kind=resolved_author_kind, id=author, role=role, model=model),
                edges=tuple(edge_list),
                measurement=measurement,
                artifact_ref=artifact_ref,
                citations=tuple(citations),
                payload=MappingProxyType(clean_payload),
            )
            encoded = json.dumps(entry.to_dict(), ensure_ascii=False)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(encoded + "\n")
                fh.flush()
            self._last_line_sha256 = sha256_line(encoded)
            self._entries.append(entry)
            self._by_id[entry_id] = entry
            if idempotency_key:
                self._by_idem[idempotency_key] = entry
            return entry

    def correct(
        self,
        target_entry_id: str,
        text: str,
        *,
        title: Optional[str] = None,
        author: str = "runtime",
        authority: str = "runtime",
        meta: Optional[Mapping[str, Any]] = None,
    ) -> ResearchLogEntry:
        """Append an explicit grounded correction child referencing `target_entry_id`."""
        return self.append(
            "correction",
            title or f"Correction to {target_entry_id}",
            parent_id=target_entry_id,
            text=text,
            author=author,
            authority=authority,
            correction_of=target_entry_id,
            meta=meta,
        )

    def entries(self) -> list[ResearchLogEntry]:
        with self._lock:
            return list(self._entries)

    def get(self, entry_id: str) -> Optional[ResearchLogEntry]:
        with self._lock:
            return self._by_id.get(entry_id)

    def verify(self) -> VerificationReport:
        """Verify all append-only `v2` invariants on disk."""
        return verify_research_log(self.path, score_unit=self.score_unit)

    def render_knowledge_brief(self, *, max_items: int = 10) -> str:
        """Build a split-fenced, deduplicated Step-to-Step knowledge brief (zero sealed leakage)."""
        all_entries = self.entries()
        obs_items: list[str] = []
        dead_items: list[str] = []
        take_items: list[str] = []
        seen: set[str] = set()

        for e in all_entries:
            if e.authority == "harness_sealed":
                continue
            if e.measurement is not None and e.measurement.split == "sealed":
                continue
            if e.meta.get("split") == "sealed":
                continue
            sig = e.title.strip().lower()[:64]
            if not sig or sig in seen:
                continue
            if e.category == "observation":
                seen.add(sig)
                detail = f": {e.text[:120]}" if e.text and e.text != e.title else ""
                obs_items.append(f"- [OBS] {e.title}{detail}")
            elif e.category in ("dead_end", "correction"):
                seen.add(sig)
                detail = f": {e.text[:120]}" if e.text and e.text != e.title else ""
                tag = "DEAD" if e.category == "dead_end" else "CORR"
                dead_items.append(f"- [{tag}] {e.title}{detail}")
            elif e.category == "takeaway":
                seen.add(sig)
                detail = f": {e.text[:120]}" if e.text and e.text != e.title else ""
                take_items.append(f"- [TAKE] {e.title}{detail}")

        lines: list[str] = []
        if take_items:
            lines.append("**Verified Takeaways:**")
            lines.extend(take_items[: max(2, max_items // 3)])
        if obs_items:
            lines.append("**Confirmed Environment / Engine Observations:**")
            lines.extend(obs_items[: max(3, max_items // 2)])
        if dead_items:
            lines.append("**Known Dead Ends & Corrections (do not repeat):**")
            lines.extend(dead_items[: max(3, max_items // 2)])
        return "\n".join(lines[: max_items + 4])

    def render_tree(
        self,
        *,
        compact: bool = False,
        max_lines: Optional[int] = None,
    ) -> str:
        """Render the append-only tree as Unicode box-drawing lines."""
        all_entries = self.entries()
        if not all_entries:
            return "(empty research log)"

        by_id = {e.entry_id: e for e in all_entries}
        children: dict[Optional[str], list[ResearchLogEntry]] = {}
        for e in all_entries:
            pid = e.parent_id if (e.parent_id in by_id) else None
            children.setdefault(pid, []).append(e)

        lines: list[str] = []

        def _has_notable_child(node: ResearchLogEntry) -> bool:
            raw_anoms = node.payload.get("anomaly_flags") or node.meta.get("anomaly_flags")
            if isinstance(raw_anoms, (list, tuple)) and any(
                a in ("PUBLIC_SEALED_CRASH", "SUBMITTED_NOT_BEST_PUBLIC", "SUBMITTED_UNEVALUATED_EDIT")
                for a in raw_anoms
            ):
                return True
            return any(ch.category in ("promotion", "failure") for ch in children.get(node.entry_id, []))

        def _should_collapse_under_step(node: ResearchLogEntry) -> bool:
            if node.category not in ("actor", "fork", "experiment"):
                return False
            if (node.verdict or "").upper() != "DISCARD":
                return False
            return not _has_notable_child(node)

        def _should_collapse_inner_discard(node: ResearchLogEntry) -> bool:
            if node.category != "experiment":
                return False
            if (node.verdict or "").upper() != "DISCARD":
                return False
            return len(children.get(node.entry_id, [])) == 0

        def _should_collapse_inner_tie(node: ResearchLogEntry) -> bool:
            if node.category != "experiment":
                return False
            if (node.verdict or "").upper() != "TIE":
                return False
            if (node.text or "").strip():
                return False
            if any(e.rel == "tests" for e in node.edges):
                return False
            return len(children.get(node.entry_id, [])) == 0

        def _walk(parent_id: Optional[str], prefix: str) -> None:
            raw_kids = children.get(parent_id, [])
            if not raw_kids:
                return
            parent_node = by_id.get(parent_id) if parent_id is not None else None
            parent_is_step = parent_node is not None and parent_node.category == "step"
            parent_is_actor = parent_node is not None and parent_node.category in ("actor", "fork", "experiment")

            shown: list[tuple[Optional[ResearchLogEntry], str]] = []
            discard_count = 0
            tie_count = 0
            discard_best: Optional[float] = None
            discard_titles: list[str] = []

            for kid in raw_kids:
                if compact and parent_is_step and _should_collapse_under_step(kid):
                    discard_count += 1
                    if kid.score is not None:
                        discard_best = kid.score if discard_best is None else max(discard_best, kid.score)
                elif compact and parent_is_actor and kid.category == "objective" and not children.get(kid.entry_id):
                    continue
                elif compact and parent_is_actor and _should_collapse_inner_tie(kid):
                    tie_count += 1
                elif compact and parent_is_actor and _should_collapse_inner_discard(kid):
                    discard_count += 1
                    if kid.score is not None:
                        discard_best = kid.score if discard_best is None else max(discard_best, kid.score)
                    if len(discard_titles) < 3:
                        discard_titles.append(kid.title[:40])
                else:
                    shown.append((kid, _format_entry_line(kid, score_unit=self.score_unit)))

            if discard_count > 0 or tie_count > 0:
                if discard_best is not None:
                    best_s = f", best={discard_best:.2f}/100" if self.score_unit == "pct" else f", best={discard_best:.4f}"
                else:
                    best_s = ""
                if parent_is_step:
                    shown.append((None, f"(+{discard_count} discarded actor(s){best_s}; see RESEARCH_LOG.md)"))
                else:
                    parts_c: list[str] = []
                    if tie_count > 0:
                        parts_c.append(f"+{tie_count} unannotated tie(s)")
                    if discard_count > 0:
                        ex_s = f": {', '.join(discard_titles)}" if discard_titles else ""
                        parts_c.append(f"+{discard_count} reverted/discarded public experiment(s){best_s}{ex_s}")
                    shown.append((None, f"({', '.join(parts_c)})"))

            for idx, (node, label) in enumerate(shown):
                is_last = idx == len(shown) - 1
                branch = "└── " if is_last else "├── "
                lines.append(f"{prefix}{branch}{label}")
                if node is not None:
                    ext = "    " if is_last else "│   "
                    _walk(node.entry_id, prefix + ext)

        roots = children.get(None, [])
        for r_idx, root in enumerate(roots):
            if r_idx > 0:
                lines.append("")
            lines.append(_format_entry_line(root, score_unit=self.score_unit))
            _walk(root.entry_id, "")

        if max_lines is not None and max_lines > 6 and len(lines) > max_lines:
            head_n = max_lines // 2
            tail_n = max_lines - head_n - 1
            omitted = len(lines) - head_n - tail_n
            lines = (
                lines[:head_n]
                + [f"... ({omitted} middle tree line(s) omitted; see full RESEARCH_LOG.md) ..."]
                + lines[-tail_n:]
            )
        return "\n".join(lines)

    def write_markdown(self, md_path: Path, *, header: Optional[str] = None) -> Path:
        """Render the full tree, Champion Lineage, Anomalies, and Key Findings to `RESEARCH_LOG.md`."""
        entries = self.entries()
        vrep = self.verify()
        promotions = [e for e in entries if e.category == "promotion"]
        kept_actors = [
            e for e in entries if e.category in ("actor", "fork") and (e.verdict or "").upper() == "KEEP"
        ]
        if not kept_actors:
            kept_actors = [
                e
                for e in entries
                if e.category == "experiment"
                and (e.verdict or "").upper() == "KEEP"
                and e.meta.get("split") != "public"
            ]
        pub_exps = [
            e
            for e in entries
            if e.category == "experiment"
            and (
                (e.measurement is not None and e.measurement.split == "public")
                or e.meta.get("split") == "public"
            )
        ]
        hyps = [e for e in entries if e.category == "hypothesis"]
        obs = [e for e in entries if e.category == "observation"]
        deads = [e for e in entries if e.category == "dead_end"]
        corrs = [e for e in entries if e.category == "correction"]
        takes = [e for e in entries if e.category == "takeaway"]
        fails = [e for e in entries if e.category == "failure"]
        anomalous = [
            e
            for e in entries
            if isinstance(e.payload.get("anomaly_flags") or e.meta.get("anomaly_flags"), (list, tuple))
            and (e.payload.get("anomaly_flags") or e.meta.get("anomaly_flags"))
        ]

        integrity_s = "VERIFIED" if vrep.ok else f"FAILED ({len(vrep.errors)} error(s))"
        lines: list[str] = [
            f"# {header or 'Research Log (Append-Only Tree)'}",
            "",
            f"- **Append-Only Backing Store:** `{self.path.name}` (`{RESEARCH_LOG_SCHEMA_V2}`, integrity=`{integrity_s}`, "
            f"`{len(entries)}` entries: `{len(kept_actors)}` kept actors, `{len(promotions)}` promotions, "
            f"`{len(pub_exps)}` public experiments, `{len(hyps)}` hypotheses, `{len(obs)}` observations, "
            f"`{len(deads)}` dead ends, `{len(takes)}` takeaways, `{len(corrs)}` corrections, `{len(fails)}` failures)",
            "",
            "## Append-Only Research Tree",
            "",
            "```text",
            self.render_tree(compact=False),
            "```",
            "",
        ]
        if promotions:
            lines.extend(
                [
                    "## Champion Lineage",
                    "",
                    "| Entry | Parent | Author | Model | Score | Delta | Artifact | SHA-256 |",
                    "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
                ]
            )
            for p in promotions:
                sc_s = (
                    (f"{p.score:.2f}/100" if self.score_unit == "pct" else f"{p.score:.4f}")
                    if p.score is not None
                    else "-"
                )
                dl_s = (
                    (f"{p.delta:+.2f}" if self.score_unit == "pct" else f"{p.delta:+.4f}")
                    if p.delta is not None
                    else "-"
                )
                mod_s = p.model.split("/")[-1] if p.model else "-"
                sha_s = (p.artifact_ref.sha256[:15] if p.artifact_ref and p.artifact_ref.sha256 else "-")
                lines.append(
                    f"| `{p.entry_id}` | `{p.parent_id or '-'}` | `{p.author}` | `{mod_s}` | "
                    f"{sc_s} | {dl_s} | `{p.artifact or '-'}` | `{sha_s}` |"
                )
            lines.append("")

        if anomalous:
            lines.extend(["## Anomalies & Public-vs-Sealed Discrepancies", ""])
            for a in anomalous:
                flags = a.payload.get("anomaly_flags") or a.meta.get("anomaly_flags") or ()
                flags_s = ", ".join(str(x) for x in flags)
                lines.append(f"- `{a.entry_id}` `{a.author}`: **`{flags_s}`** — {_format_entry_line(a, score_unit=self.score_unit)}")
            lines.append("")

        findings = [e for e in entries if e.category in ("takeaway", "dead_end", "correction", "failure")]
        if findings:
            lines.extend(["## Key Takeaways, Dead Ends & Failures", ""])
            for f in findings:
                badge = _CATEGORY_BADGE.get(f.category, f.category.upper())
                detail = f" — {f.text}" if f.text and f.text != f.title else ""
                lines.append(f"- `{f.entry_id}` **[{badge}]** `{f.author}`: {f.title}{detail}")
            lines.append("")

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return md_path
