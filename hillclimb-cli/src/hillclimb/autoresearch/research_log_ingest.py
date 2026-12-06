"""Sandbox `rlog` CLI, agent skill text, and harness/agent event ingestion for `research_log.v2`."""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping, Optional

from .research_log_schema import normalize_verdict

__all__ = [
    "ParsedAgentEvent",
    "ParsedHarnessEval",
    "RESEARCH_LOG_SKILL_MARKDOWN",
    "SANDBOX_RLOG_CLI_SOURCE",
    "extract_diff_symbols",
    "parse_agent_research_events",
    "parse_harness_events",
]

_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(fn|struct|enum|const|static|impl|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def extract_diff_symbols(prev_text: str, cur_text: str, *, max_symbols: int = 4) -> tuple[str, ...]:
    """Extract enclosing function/type declarations touched between `prev_text` and `cur_text`."""
    if not prev_text or not cur_text or max_symbols <= 0:
        return ()
    prev_lines = prev_text.splitlines()
    cur_lines = cur_text.splitlines()

    def _index_decls(lines: list[str]) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for idx, ln in enumerate(lines):
            m = _DECL_RE.match(ln)
            if m:
                out.append((idx, f"{m.group(1)} {m.group(2)}"))
        return out

    def _enclosing(decls: list[tuple[int, str]], pos: int) -> Optional[str]:
        hit: Optional[str] = None
        for idx, name in decls:
            if idx <= pos:
                hit = name
            else:
                break
        return hit

    prev_decls = _index_decls(prev_lines)
    cur_decls = _index_decls(cur_lines)
    syms: list[str] = []
    seen: set[str] = set()
    for tag, i1, _i2, j1, j2 in difflib.SequenceMatcher(None, prev_lines, cur_lines).get_opcodes():
        if tag == "equal":
            continue
        cands: list[str] = []
        if j2 > j1:
            enc = _enclosing(cur_decls, j1)
            if enc:
                cands.append(enc)
            cands.extend(nm for idx, nm in cur_decls if j1 <= idx < j2)
        else:
            enc = _enclosing(prev_decls, i1)
            if enc:
                cands.append(enc)
        for nm in cands:
            if nm not in seen:
                seen.add(nm)
                syms.append(nm)
            if len(syms) >= max_symbols:
                return tuple(syms)
    return tuple(syms)

SANDBOX_RLOG_CLI_SOURCE = '''#!/usr/bin/env python3
"""Zero-dep sandbox CLI for append-only `research_events.jsonl` (`hillclimb.research_log.v2`)."""
from __future__ import annotations
import argparse, json, pathlib, sys, time

LOG_PATH = pathlib.Path(__file__).resolve().parent / "submission" / "research_events.jsonl"

def _next_ev_id() -> str:
    n = 0
    if LOG_PATH.is_file():
        for ln in LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                n += 1
    return f"ev-{n + 1:04d}"

def _append(row: dict) -> str:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ev_id = _next_ev_id()
    row["ev_id"] = ev_id
    row["ts_ms"] = int(time.time() * 1000)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\\n")
    return ev_id

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rlog", description="Append structured research-log entries.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, kind in (("obj", "objective"), ("obs", "observation"), ("hyp", "hypothesis"), ("dead", "dead_end"), ("take", "takeaway"), ("synth", "synthesis")):
        sp = sub.add_parser(name)
        sp.add_argument("title", help="Concise 1-line summary (<=120 chars)")
        sp.add_argument("--notes", "--why", "--mechanism", dest="notes", default="")
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--attempt", default=None)
        sp.add_argument("--bottleneck", default=None)
        sp.add_argument("--confidence", choices=("low", "medium", "high"), default=None)
        sp.set_defaults(kind=kind)

    sp_c = sub.add_parser("corr", help="Append factual correction targeting an earlier ev-XXXX or title")
    sp_c.add_argument("title")
    sp_c.add_argument("--target", required=True, help="Prior ev-XXXX ID or title substring being corrected")
    sp_c.add_argument("--notes", "--why", dest="notes", default="")
    sp_c.set_defaults(kind="correction")

    sp_a = sub.add_parser("annotate", help="Attach reasoning/hypothesis link to an auto-logged attempt")
    sp_a.add_argument("attempt", help="Attempt path e.g. attempts/005")
    sp_a.add_argument("--title", default="")
    sp_a.add_argument("--tests", default=None, help="Hypothesis ev-XXXX ID tested by this attempt")
    sp_a.add_argument("--verdict", choices=("baseline", "keep", "discard", "tie", "error"), default=None)
    sp_a.add_argument("--why", "--notes", dest="notes", default="")
    sp_a.set_defaults(kind="annotate")

    args = p.parse_args(argv)
    if args.cmd == "annotate":
        row = {"kind": "annotate", "attempt_id": args.attempt, "title": args.title or f"Annotate {args.attempt}", "notes": args.notes}
        if args.tests:
            row["tests_ev_id"] = args.tests
        if args.verdict:
            row["verdict"] = args.verdict.upper()
        print(_append(row))
        return 0

    title = args.title.strip()
    if not title:
        sys.stderr.write("error: title must be non-empty\\n")
        return 2
    row = {"kind": args.kind, "title": title[:160], "notes": (args.notes or "").strip()[:400]}
    if getattr(args, "seed", None) is not None:
        row["seed"] = args.seed
    if getattr(args, "attempt", None):
        row["attempt_id"] = args.attempt
    if getattr(args, "bottleneck", None):
        row["remaining_bottleneck"] = args.bottleneck
    if getattr(args, "confidence", None):
        row["confidence"] = args.confidence
    if getattr(args, "target", None):
        row["correction_of"] = args.target
    print(_append(row))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

RESEARCH_LOG_SKILL_MARKDOWN = """---
name: research-log
description: Record structured, append-only hypotheses, observations, dead ends, takeaways, and annotations using the `rlog` CLI and inspect verified `hillclimb.research_log.v2` trees and knowledge briefs over MCP.
---

# Research Log Tree Skill (`hillclimb.research_log.v2`)

Hillclimb maintains a strict **hash-chained, append-only lab notebook** (`research_log.jsonl` + `RESEARCH_LOG.md`) separating **harness ground truth** from **agent reasoning**:
- **Ground truth (automatic):** Every `./run_public_eval.sh` run automatically appends a verified `harness_public` record (`attempt_id`, `policy_sha256`, `diff_stat`, exact `0..100` score, raw metric + unit, and `strata`) to `/workspace/submission/harness_events.jsonl`. You do **not** need to hand-type scores or units.
- **Your reasoning (`./rlog` CLI):** Use `./rlog` to log *why* you made a change, *what* traces showed, *what failed*, and *what it means* into `/workspace/submission/research_events.jsonl`.

## Using `./rlog` Inside Your Sandbox

```bash
./rlog obs "ASCII @ overlays staircase %" --seed 1075773683 --notes "here==% is never true"
./rlog hyp "Remember stair coords per level" --mechanism "unlocks depth 2-4 flags"
# run ./run_public_eval.sh (automatically logged as attempts/003 with exact score & sha256)
./rlog annotate attempts/003 --tests ev-0002 --verdict keep --why "depth 14/11/6, +10.77 pts"
./rlog dead "8-way diagonal BFS without corner clearance" --attempt attempts/007 --why "corner cuts rejected"
./rlog corr "Sleep is only costly at low energy" --target ev-0001 --why "full-energy sleep finishes in 1 tick"
./rlog take "Stair memory + hp>=5 melee drove +21 pts" --bottleneck "late-floor attrition" --confidence high
```

Each command validates immediately and prints its assigned `ev-XXXX` ID for causal linking (`--tests`, `--target`).

## Comprehensive Node Typology

- **Campaign / Execution:** `run_start` (`ROOT`) -> `step` (`STEP`) -> `actor` (`ACTOR`) / `fork` (`FORK`, faithfully linked via `forked_from` to its prior-step parent)
- **Why:** `objective` (`OBJ`), `observation` (`OBS`), `hypothesis` (`HYP`)
- **What & Results:** `experiment` (`EXP`, harness-measured `pub` / `sealed` with exact units & `sha256`), `dead_end` (`DEAD`), `failure` (`FAIL`)
- **Meaning & Integrity:** `takeaway` (`TAKE`), `correction` (`CORR`, requires explicit `target`), `synthesis` (`SYNTH`), `promotion` (`CHAMP`), `summary` (`SUM`)
- **Automatic Anomaly Checks:** `PUBLIC_SEALED_CRASH`, `SUBMITTED_NOT_BEST_PUBLIC`, `LARGE_OVERFIT_GAP`, `UNCHANGED_SUBMISSION`, `ZERO_PUBLIC_EVALS`

## Inspecting Research Logs Over MCP (`hillclimb mcp`)

- **Skill Resources (`resources/read`):** `hillclimb://skills/research-log`, `hillclimb://skills/hillclimb`, `hillclimb://skills/autoresearch`, `hillclimb://skills/autoresearch-swarms`
- **Live Run Resources (`resources/read`):**
  - `hillclimb://runs/{run_id}/research-log` (full Markdown tree + Champion Lineage + Anomalies + Takeaways)
  - `hillclimb://runs/{run_id}/research-log.jsonl` (raw hash-chained `v2` JSONL stream)
  - `hillclimb://runs/{run_id}/knowledge-brief` (split-fenced distilled `OBS`/`DEAD`/`TAKE` digest)
  - `hillclimb://runs/{run_id}/research-log-verify` (integrity & invariant verification JSON)
- **MCP Prompts (`prompts/get`):** `hillclimb_research_log_skill` (optional `run_id`), `hillclimb_operator_skill`
"""


@dataclass(frozen=True, slots=True)
class ParsedHarnessEval:
    """One harness-verified public eval emitted automatically by `./run_public_eval.sh`."""

    attempt_id: str
    ts_ms: int
    compile_ok: bool
    normalized_0_100: Optional[float]
    raw_value: Optional[float] = None
    raw_unit: str = ""
    metric_name: str = "score"
    policy_sha256: Optional[str] = None
    parent_policy_sha256: Optional[str] = None
    diff_added: Optional[int] = None
    diff_removed: Optional[int] = None
    diff_symbols: tuple[str, ...] = ()
    seeds_evaluated: Optional[int] = None
    strata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    error: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ParsedAgentEvent:
    """One normalized chronological reasoning/annotation event from `research_events.jsonl`."""

    category: str
    title: str
    notes: str = ""
    ev_id: Optional[str] = None
    ts_ms: int = 0
    score: Optional[float] = None
    delta: Optional[float] = None
    verdict: Optional[str] = None
    target_hint: Optional[str] = None
    tests_ev_id: Optional[str] = None
    attempt_id: Optional[str] = None
    seed: Optional[int] = None
    split: Optional[str] = None
    objective_id: Optional[str] = None
    parent_id: Optional[str] = None
    depends_on: tuple[str, ...] = ()
    sub_objective_ids: tuple[str, ...] = ()
    extra_payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


def parse_harness_events(work_dir: Path, *, limit: int = 60) -> list[ParsedHarnessEval]:
    """Read ground-truth public evals auto-logged by `./run_public_eval.sh` into `harness_events.jsonl`."""
    rows: list[ParsedHarnessEval] = []
    seen_attempts: set[str] = set()
    for ev_path in sorted(work_dir.rglob("harness_events.jsonl")):
        try:
            lines = ev_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                doc = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(doc, dict):
                continue
            attempt_id = str(doc.get("attempt_id") or "").strip()
            if not attempt_id or attempt_id in seen_attempts:
                continue
            seen_attempts.add(attempt_id)
            raw_norm = doc.get("normalized_0_100")
            norm_val: Optional[float] = None
            if isinstance(raw_norm, (int, float)) and not isinstance(raw_norm, bool):
                norm_val = round(float(raw_norm), 4)
            elif isinstance(doc.get("score_unit_0_1"), (int, float)) and not isinstance(doc.get("score_unit_0_1"), bool):
                norm_val = round(float(doc["score_unit_0_1"]) * 100.0, 4)
            raw_val_in = doc.get("raw_value")
            raw_val = float(raw_val_in) if isinstance(raw_val_in, (int, float)) and not isinstance(raw_val_in, bool) else None
            raw_strata = doc.get("strata")
            raw_syms = doc.get("diff_symbols")
            syms = tuple(
                str(s).strip()
                for s in (raw_syms if isinstance(raw_syms, (list, tuple)) else ())
                if str(s).strip()
            )
            rows.append(
                ParsedHarnessEval(
                    attempt_id=attempt_id,
                    ts_ms=int(doc.get("ts_ms") or 0) if isinstance(doc.get("ts_ms"), int) else 0,
                    compile_ok=bool(doc.get("compile_ok", True)),
                    normalized_0_100=norm_val,
                    raw_value=raw_val,
                    raw_unit=str(doc.get("raw_unit") or ""),
                    metric_name=str(doc.get("metric_name") or "score"),
                    policy_sha256=str(doc["policy_sha256"]) if doc.get("policy_sha256") else None,
                    parent_policy_sha256=str(doc["parent_policy_sha256"]) if doc.get("parent_policy_sha256") else None,
                    diff_added=int(doc["diff_added"]) if isinstance(doc.get("diff_added"), int) else None,
                    diff_removed=int(doc["diff_removed"]) if isinstance(doc.get("diff_removed"), int) else None,
                    diff_symbols=syms,
                    seeds_evaluated=int(doc["seeds_evaluated"]) if isinstance(doc.get("seeds_evaluated"), int) else None,
                    strata=MappingProxyType(dict(raw_strata)) if isinstance(raw_strata, Mapping) else MappingProxyType({}),
                    error=str(doc["error"]) if doc.get("error") else None,
                )
            )
            if len(rows) >= limit:
                return rows
    return rows


def parse_agent_research_events(
    work_dir: Path,
    *,
    score_unit: str = "pct",
    limit: int = 50,
) -> list[ParsedAgentEvent]:
    """Parse chronological agent `research_events.jsonl` into typed Research Log events."""
    raw_rows: list[tuple[int, int, dict[str, Any]]] = []
    seq = 0
    for ev_path in sorted(work_dir.rglob("research_events.jsonl")):
        try:
            lines = ev_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            raw_ts = row.get("ts_ms")
            ts_val = int(raw_ts) if isinstance(raw_ts, int) and not isinstance(raw_ts, bool) else 0
            raw_rows.append((ts_val, seq, row))
            seq += 1

    if any(ts > 0 for ts, _, _ in raw_rows):
        raw_rows.sort(key=lambda item: (item[0] if item[0] > 0 else 10**18, item[1]))

    parsed: list[ParsedAgentEvent] = []
    seen: set[tuple[str, str, Optional[float], Optional[str]]] = set()
    best_public: Optional[float] = None

    for ts_val, _, row in raw_rows:
        kind = str(row.get("kind") or "").strip().lower()
        title = str(row.get("title") or "").strip()
        notes = str(row.get("notes") or row.get("statement") or row.get("summary") or "").strip()
        ev_id = str(row["ev_id"]).strip() if isinstance(row.get("ev_id"), str) and row["ev_id"].strip() else None
        attempt_id = str(row["attempt_id"]).strip() if isinstance(row.get("attempt_id"), str) and row["attempt_id"].strip() else None
        tests_ev = str(row["tests_ev_id"]).strip() if isinstance(row.get("tests_ev_id"), str) and row["tests_ev_id"].strip() else None
        raw_seed = row.get("seed")
        seed_val = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
        raw_obj_id = row.get("objective_id")
        objective_id = str(raw_obj_id).strip() if isinstance(raw_obj_id, str) and raw_obj_id.strip() else None
        raw_parent_id = row.get("parent_id")
        parent_id = str(raw_parent_id).strip() if isinstance(raw_parent_id, str) and raw_parent_id.strip() else None
        raw_deps = row.get("depends_on")
        depends_on = (
            tuple(dict.fromkeys(str(d).strip() for d in raw_deps if isinstance(d, str) and d.strip()))
            if isinstance(raw_deps, (list, tuple))
            else ()
        )
        raw_sub_objs = row.get("sub_objective_ids")
        sub_objective_ids = (
            tuple(dict.fromkeys(str(s).strip() for s in raw_sub_objs if isinstance(s, str) and s.strip()))
            if isinstance(raw_sub_objs, (list, tuple))
            else ()
        )
        extra: dict[str, Any] = {}
        for k in ("remaining_bottleneck", "confidence"):
            if row.get(k):
                extra[k] = row[k]
        if not title and kind != "annotate":
            continue

        if kind == "annotate":
            canon_v, _ = normalize_verdict(str(row.get("verdict") or "") or None)
            ev = ParsedAgentEvent(
                category="annotate",
                title=title or f"Annotate {attempt_id or ''}".strip(),
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                verdict=canon_v,
                tests_ev_id=tests_ev,
                attempt_id=attempt_id,
                seed=seed_val,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind in ("objective", "sub_objective"):
            ev = ParsedAgentEvent(
                category="sub_objective" if kind == "sub_objective" else "objective",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                objective_id=objective_id,
                parent_id=parent_id,
                depends_on=depends_on,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "observation":
            ev = ParsedAgentEvent(
                category="observation",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                seed=seed_val,
                attempt_id=attempt_id,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "hypothesis":
            ev = ParsedAgentEvent(
                category="hypothesis",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                objective_id=objective_id,
                parent_id=parent_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind in ("dead_end", "dead-end", "deadend"):
            ev = ParsedAgentEvent(
                category="dead_end",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                attempt_id=attempt_id,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "takeaway":
            ev = ParsedAgentEvent(
                category="takeaway",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
                extra_payload=MappingProxyType(extra),
            )
        elif kind == "synthesis":
            ev = ParsedAgentEvent(
                category="synthesis",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "failure":
            ev = ParsedAgentEvent(
                category="failure",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                attempt_id=attempt_id,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "correction":
            raw_target = row.get("correction_of") or row.get("target")
            target_hint = str(raw_target).strip() if isinstance(raw_target, str) and raw_target.strip() else None
            ev = ParsedAgentEvent(
                category="correction",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                target_hint=target_hint,
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
            )
        elif kind == "experiment":
            raw_sc = row.get("public_score")
            if raw_sc is None:
                raw_sc = row.get("score")
            score_val: Optional[float] = None
            if isinstance(raw_sc, (int, float)) and not isinstance(raw_sc, bool):
                score_val = float(raw_sc)
                if score_unit == "pct" and 0.0 < score_val <= 1.0:
                    score_val *= 100.0
                score_val = round(score_val, 4)
            verdict_canon, raw_v = normalize_verdict(str(row.get("verdict") or "") or None)
            if raw_v:
                extra["raw_verdict"] = raw_v
            delta_val: Optional[float] = None
            if score_val is not None:
                if best_public is not None:
                    delta_val = round(score_val - best_public, 4)
                if verdict_canon not in ("DISCARD", "ERROR") and (best_public is None or score_val > best_public):
                    best_public = score_val
            ev = ParsedAgentEvent(
                category="experiment",
                title=title,
                notes=notes,
                ev_id=ev_id,
                ts_ms=ts_val,
                score=score_val,
                delta=delta_val,
                verdict=verdict_canon,
                attempt_id=attempt_id,
                tests_ev_id=tests_ev,
                split="public",
                objective_id=objective_id,
                sub_objective_ids=sub_objective_ids,
                extra_payload=MappingProxyType(extra),
            )
        else:
            continue

        dedup_key = (ev.category, ev.title, ev.score, ev.attempt_id)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        parsed.append(ev)
        if len(parsed) >= limit:
            break
    return parsed
