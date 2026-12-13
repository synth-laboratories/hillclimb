"""Persistent SQLite + JSONL results ledger for comparing Autoresearch topologies & runs."""

from __future__ import annotations

import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "DEFAULT_LEDGER_PATH",
    "ResultsLedger",
    "append_jsonl_record",
    "backfill_runs_dir",
    "record_run_summary",
    "sandbox_usage_count",
    "sandbox_usage_unmeasured",
]

DEFAULT_LEDGER_PATH = Path(
    os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb")
).expanduser() / "autoresearch_results.sqlite"

_VARIANT_TO_TASK_ID: Mapping[str, str] = {
    "classic": "craftax-classic-rust-policy-v1",
    "full": "craftax-full-rust-policy-v1",
    "rogue": "rogue-rust-policy-v1",
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at_utc TEXT NOT NULL,
    suite TEXT NOT NULL,
    task_id TEXT NOT NULL,
    subtask_label TEXT NOT NULL,
    mode TEXT NOT NULL,
    topology_name TEXT NOT NULL,
    topology_version TEXT NOT NULL,
    topology_commit TEXT NOT NULL,
    topology_dirty INTEGER NOT NULL DEFAULT 0,
    topology_sha256 TEXT NOT NULL DEFAULT '',
    topology_spec TEXT NOT NULL,
    workers INTEGER NOT NULL DEFAULT 1,
    steps INTEGER NOT NULL DEFAULT 1,
    agent_timeout_sec INTEGER NOT NULL DEFAULT 0,
    reward REAL,
    baseline_score REAL,
    delta_score REAL,
    llm_cost_usd REAL,
    sandbox_cost_usd REAL,
    combined_cost_usd REAL,
    wall_seconds REAL,
    sandbox_provider TEXT NOT NULL,
    sandbox_detail TEXT NOT NULL DEFAULT '',
    sandbox_count INTEGER NOT NULL DEFAULT 0,
    sandbox_vcpu_hours REAL,
    sandbox_gib_hours REAL,
    sandbox_wall_seconds REAL,
    total_tokens INTEGER,
    total_input_tokens INTEGER,
    total_cached_tokens INTEGER,
    total_output_tokens INTEGER,
    cache_hit_pct REAL,
    output_dir TEXT NOT NULL DEFAULT '',
    champion_policy_path TEXT NOT NULL DEFAULT '',
    models_json TEXT NOT NULL DEFAULT '[]',
    sandbox_json TEXT NOT NULL DEFAULT '[]',
    objectives_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS run_model_usage (
    run_id TEXT NOT NULL,
    model TEXT NOT NULL,
    agents INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL,
    wall_seconds REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (run_id, model),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runs_task_reward ON runs(task_id, reward DESC);
CREATE INDEX IF NOT EXISTS idx_runs_topo ON runs(topology_name, topology_version, created_at_utc DESC);
"""


def _fmt_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins}m{secs:02d}s" if mins else f"{secs}s"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_usd(value: Optional[float]) -> str:
    return "n/a" if value is None else f"${float(value):.4f}"


def _opt_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def sandbox_usage_count(row: Mapping[str, Any]) -> int | None:
    """Return the reported sandbox count when it is a nonnegative integer."""
    value = row.get("sandboxes")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        count = int(value)
    except ValueError:
        return None
    return count if count >= 0 else None


def sandbox_usage_unmeasured(row: Mapping[str, Any], count: int | None) -> bool:
    """A present usage row establishes zero usage only with an explicit zero count."""
    return count is None or (
        count > 0
        and (row.get("compute_cost_usd") is None or row.get("billing_source") == "unmeasured")
    )


def append_jsonl_record(jsonl_path: Path, record: Mapping[str, Any]) -> Path:
    """Append one immutable JSONL receipt line to `jsonl_path`."""
    target = Path(jsonl_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), sort_keys=True, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return target


class ResultsLedger:
    """SQLite-backed results ledger for cross-topology, cross-target, cross-sandbox comparisons."""

    def __init__(self, db_path: Path = DEFAULT_LEDGER_PATH) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            # compat: older ledgers lack `steps`; add it (additive, so older writers sharing the file keep working).
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(runs)")}
            if cols and "steps" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN steps INTEGER NOT NULL DEFAULT 1")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def record(
        self,
        summary: Mapping[str, Any],
        *,
        request_doc: Optional[Mapping[str, Any]] = None,
        output_dir: Optional[Path] = None,
        created_at_utc: Optional[str] = None,
        jsonl_path: Optional[Path] = None,
    ) -> str:
        run_id = str(summary.get("run_id") or "").strip()
        if not run_id:
            raise ValueError("summary missing run_id")

        variant = str(summary.get("variant") or "classic").strip().lower()
        suite = str(summary.get("suite") or f"cybernetics-rs-{variant}")
        task_id = str(summary.get("task_id") or _VARIANT_TO_TASK_ID.get(variant, suite))
        subtask_label = str(summary.get("subtask") or task_id)
        mode = str(summary.get("mode") or "swarm")

        prov = summary.get("topology_provenance") if isinstance(summary.get("topology_provenance"), Mapping) else {}
        topo_name = str(prov.get("name") or summary.get("topology") or ("single" if mode == "single" else "parallel-relay"))
        topo_ver = str(prov.get("version") or "0.1.0")
        topo_commit = str(prov.get("git_commit") or "unknown")
        topo_dirty = 1 if prov.get("dirty") else 0
        topo_sha = str(prov.get("source_sha256") or "")
        topo_spec = str(summary.get("topology_spec") or prov.get("spec_id") or f"{topo_name}@{topo_ver}+{topo_commit}")

        swarm_req = (request_doc.get("swarm") if isinstance(request_doc, Mapping) else None) or {}
        budget_req = (request_doc.get("budget") if isinstance(request_doc, Mapping) else None) or {}
        workers = int(swarm_req.get("workers") or (1 if mode == "single" else 3))
        # Steps completed is a report from the run summary, never the (removed) request knob.
        steps = int(summary.get("steps") or 0) if isinstance(summary.get("steps"), (int, float)) else 0
        agent_timeout_sec = int(budget_req.get("agent_timeout_sec") or 0)

        reward = _opt_float(summary.get("champion_score"))
        baseline = _opt_float(summary.get("baseline_score"))
        delta = (reward - baseline) if (reward is not None and baseline is not None) else None

        raw_llm = summary.get("llm_spend_usd") if "llm_spend_usd" in summary else summary.get("llm_cost_usd")
        raw_sb = summary.get("sandbox_spend_usd") if "sandbox_spend_usd" in summary else summary.get("sandbox_cost_usd")
        raw_combined = summary.get("combined_spend_usd")
        llm_cost = _opt_float(raw_llm)
        sb_cost = _opt_float(raw_sb)
        llm_unknown = raw_llm is None and ("llm_spend_usd" in summary or "llm_cost_usd" in summary)
        model_rows = summary.get("model_usage") if isinstance(summary.get("model_usage"), list) else []
        sb_rows = summary.get("sandbox_usage") if isinstance(summary.get("sandbox_usage"), list) else []
        # Keep original rows in sandbox_json for reconciliation when a count is malformed.
        counted_sandbox_rows = [
            (row, sandbox_usage_count(row)) for row in sb_rows if isinstance(row, Mapping)
        ]
        sb_row_unmeasured = any(
            sandbox_usage_unmeasured(row, count) for row, count in counted_sandbox_rows
        )
        if sb_row_unmeasured:
            sb_cost = None
        spend_unavailable = (
            summary.get("spend_state") in ("unavailable", "unknown")
            or bool(summary.get("spend_unknown"))
            or sb_row_unmeasured
        )
        # Normal local runs without a sandbox write `sandbox_spend_usd: None` alongside valid
        # `llm_spend_usd` and numeric `combined_spend_usd`; treat missing sandbox spend as
        # unknown only when the summary marks spend unavailable/unknown, `sandbox_usage`
        # reports an unmeasured sandbox, or `combined_spend_usd` is explicitly `None`.
        combined_unknown = (
            spend_unavailable
            or ("combined_spend_usd" in summary and raw_combined is None)
            or llm_unknown
        )
        if combined_unknown:
            # Reported-unknown spend keeps the combined charge unknown, never partial.
            combined_cost: Optional[float] = None
        elif raw_combined is not None:
            combined_cost = float(raw_combined)
        elif llm_cost is not None and sb_cost is not None:
            combined_cost = llm_cost + sb_cost
        elif llm_cost is not None:
            combined_cost = llm_cost
        elif sb_cost is not None:
            combined_cost = sb_cost
        else:
            combined_cost = None
        wall_s = _opt_float(summary.get("wall_seconds"))

        objs = summary.get("objectives") if isinstance(summary.get("objectives"), Mapping) else {}
        artifacts = summary.get("artifacts") if isinstance(summary.get("artifacts"), Mapping) else {}

        def _sum_opt_int(rows_seq: Sequence[Any], key: str) -> Optional[int]:
            vals = [int(r[key]) for r in rows_seq if isinstance(r, Mapping) and r.get(key) is not None]
            return sum(vals) if vals else None

        def _sum_opt_float(rows_seq: Sequence[Any], key: str) -> Optional[float]:
            vals = [float(r[key]) for r in rows_seq if isinstance(r, Mapping) and r.get(key) is not None]
            return sum(vals) if vals else None

        tot_in = _sum_opt_int(model_rows, "input_tokens")
        tot_ca = _sum_opt_int(model_rows, "cached_tokens")
        tot_out = _sum_opt_int(model_rows, "output_tokens")
        tot_tok = _sum_opt_int(model_rows, "total_tokens")
        if tot_tok is None and (tot_in is not None or tot_out is not None):
            tot_tok = (tot_in or 0) + (tot_out or 0)
        cache_pct = (tot_ca * 100.0 / tot_in) if (tot_in is not None and tot_in > 0 and tot_ca is not None) else None

        sb_provider = str(summary.get("sandbox_provider") or "modal")
        sb_detail = ", ".join(str(r.get("provider") or "") for r in sb_rows if isinstance(r, Mapping) and r.get("provider"))
        sb_count = sum(count for _, count in counted_sandbox_rows if count is not None)
        sb_vcpu_h = _sum_opt_float(sb_rows, "vcpu_hours")
        sb_gib_h = _sum_opt_float(sb_rows, "gib_hours")
        sb_wall_s = _sum_opt_float(sb_rows, "sandbox_seconds")

        ts = created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        out_dir_str = str(output_dir.resolve()) if output_dir is not None else str(summary.get("output_dir") or "")
        champ_path = str(artifacts.get("champion_policy_rs") or artifacts.get("champion_path") or "")

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, created_at_utc, suite, task_id, subtask_label, mode,
                    topology_name, topology_version, topology_commit, topology_dirty, topology_sha256, topology_spec,
                    workers, steps, agent_timeout_sec,
                    reward, baseline_score, delta_score,
                    llm_cost_usd, sandbox_cost_usd, combined_cost_usd, wall_seconds,
                    sandbox_provider, sandbox_detail, sandbox_count, sandbox_vcpu_hours, sandbox_gib_hours, sandbox_wall_seconds,
                    total_tokens, total_input_tokens, total_cached_tokens, total_output_tokens, cache_hit_pct,
                    output_dir, champion_policy_path, models_json, sandbox_json, objectives_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_id) DO UPDATE SET
                    reward=excluded.reward,
                    llm_cost_usd=excluded.llm_cost_usd,
                    sandbox_cost_usd=excluded.sandbox_cost_usd,
                    combined_cost_usd=excluded.combined_cost_usd,
                    wall_seconds=excluded.wall_seconds,
                    sandbox_detail=excluded.sandbox_detail,
                    models_json=excluded.models_json,
                    sandbox_json=excluded.sandbox_json,
                    objectives_json=excluded.objectives_json
                """,
                (
                    run_id, ts, suite, task_id, subtask_label, mode,
                    topo_name, topo_ver, topo_commit, topo_dirty, topo_sha, topo_spec,
                    workers, steps, agent_timeout_sec,
                    reward, baseline, delta,
                    llm_cost, sb_cost, combined_cost, wall_s,
                    sb_provider, sb_detail, sb_count, sb_vcpu_h, sb_gib_h, sb_wall_s,
                    tot_tok, tot_in, tot_ca, tot_out, round(cache_pct, 2) if cache_pct is not None else None,
                    out_dir_str, champ_path,
                    json.dumps(model_rows), json.dumps(sb_rows), json.dumps(dict(objs)),
                ),
            )
            conn.execute("DELETE FROM run_model_usage WHERE run_id = ?", (run_id,))
            for r in model_rows:
                if not isinstance(r, Mapping) or not r.get("model"):
                    continue
                conn.execute(
                    """
                    INSERT INTO run_model_usage (
                        run_id, model, agents, input_tokens, cached_tokens, output_tokens,
                        total_tokens, cost_usd, wall_seconds
                    ) VALUES (?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        run_id,
                        str(r["model"]),
                        int(r.get("calls") or 0),
                        int(r.get("input_tokens") or 0),
                        int(r.get("cached_tokens") or 0),
                        int(r.get("output_tokens") or 0),
                        int(r.get("total_tokens") or 0),
                        _opt_float(r.get("cost_usd")),
                        float(r.get("wall_seconds") or 0.0),
                    ),
                )
            conn.commit()

        if jsonl_path is not None:
            append_jsonl_record(
                jsonl_path,
                {
                    "run_id": run_id,
                    "created_at_utc": ts,
                    "suite": suite,
                    "task_id": task_id,
                    "mode": mode,
                    "topology_spec": topo_spec,
                    "reward": reward,
                    "baseline_score": baseline,
                    "llm_cost_usd": llm_cost,
                    "sandbox_cost_usd": sb_cost,
                    "combined_cost_usd": combined_cost,
                    "wall_seconds": wall_s,
                },
            )
        return run_id

    def query_runs(
        self,
        *,
        task: Optional[str] = None,
        topology: Optional[str] = None,
        sandbox: Optional[str] = None,
        sort: str = "reward",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if task:
            clauses.append("(task_id LIKE ? OR suite LIKE ? OR subtask_label LIKE ?)")
            like = f"%{task}%"
            params.extend([like, like, like])
        if topology:
            clauses.append("(topology_name LIKE ? OR topology_spec LIKE ?)")
            like = f"%{topology}%"
            params.extend([like, like])
        if sandbox:
            clauses.append("sandbox_provider LIKE ?")
            params.append(f"%{sandbox}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_map = {
            "reward": "reward DESC, COALESCE(combined_cost_usd, 1e9) ASC",
            "cost": "COALESCE(combined_cost_usd, 1e9) ASC, reward DESC",
            "wall": "wall_seconds ASC, reward DESC",
            "recent": "created_at_utc DESC",
        }
        order_by = order_map.get(sort, order_map["reward"])
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM runs {where} ORDER BY {order_by} LIMIT ?",
                (*params, max(1, int(limit))),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                d = dict(row)
                mrows = conn.execute(
                    "SELECT * FROM run_model_usage WHERE run_id = ? ORDER BY COALESCE(cost_usd, 0) DESC, model ASC",
                    (d["run_id"],),
                ).fetchall()
                d["model_usage_rows"] = [dict(mr) for mr in mrows]
                out.append(d)
            return out

    def render_comparison_table(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        show_models: bool = False,
    ) -> str:
        if not rows:
            return "(no runs recorded in ledger)"
        headers = (
            "Task ID",
            "Algo",
            "Topology",
            "Reward",
            "LLM $",
            "Sandbox $",
            "Total $",
            "Wall",
            "Tokens (Cache)",
            "Sandbox",
            "Run ID",
        )
        trows: list[tuple[str, ...]] = []
        for r in rows:
            tok_str = _fmt_tokens(int(r["total_tokens"])) if r.get("total_tokens") is not None else "n/a"
            ca = _opt_float(r.get("cache_hit_pct"))
            if ca is not None and ca > 0 and tok_str != "n/a":
                tok_str = f"{tok_str} ({ca:.0f}%)"
            algo = "AR-SINGLE" if str(r["mode"]) == "single" or str(r["topology_name"]) == "single" else "AR-SWARM"
            rew_val = _opt_float(r.get("reward"))
            wall_val = _opt_float(r.get("wall_seconds"))
            trows.append(
                (
                    str(r["task_id"])[:28],
                    algo,
                    str(r["topology_spec"])[:30],
                    f"{rew_val:.2f}" if rew_val is not None else "n/a",
                    _fmt_usd(_opt_float(r.get("llm_cost_usd"))),
                    _fmt_usd(_opt_float(r.get("sandbox_cost_usd"))),
                    _fmt_usd(_opt_float(r.get("combined_cost_usd"))),
                    _fmt_elapsed(wall_val) if wall_val is not None else "n/a",
                    tok_str,
                    str(r["sandbox_provider"]),
                    str(r["run_id"])[-22:],
                )
            )
        widths = [max(len(h), *(len(row[i]) for row in trows)) for i, h in enumerate(headers)]
        right = {3, 4, 5, 6, 7, 8}
        fmt = " | ".join(f"{{:>{w}}}" if i in right else f"{{:<{w}}}" for i, w in enumerate(widths))
        sep = "-+-".join("-" * w for w in widths)
        lines = [fmt.format(*headers), sep]
        for idx, row in enumerate(trows):
            lines.append(fmt.format(*row))
            if show_models:
                for mr in rows[idx].get("model_usage_rows") or []:
                    in_t = int(mr["input_tokens"])
                    ca_t = int(mr["cached_tokens"])
                    pct = f" ({ca_t * 100.0 / in_t:.0f}%)" if in_t > 0 and ca_t > 0 else ""
                    lines.append(
                        f"    model={mr['model']} | agents={mr['agents']} | "
                        f"in={_fmt_tokens(in_t)}{pct} out={_fmt_tokens(int(mr['output_tokens']))} | "
                        f"{_fmt_usd(_opt_float(mr.get('cost_usd')))} | {_fmt_elapsed(float(mr['wall_seconds']))}"
                    )
        return "\n".join(lines)


def record_run_summary(
    summary: Mapping[str, Any],
    *,
    request_doc: Optional[Mapping[str, Any]] = None,
    output_dir: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    jsonl_path: Optional[Path] = None,
) -> Path:
    path = ledger_path or Path(os.environ.get("AUTORESEARCH_LEDGER_PATH") or DEFAULT_LEDGER_PATH)
    ledger = ResultsLedger(path)
    ledger.record(summary, request_doc=request_doc, output_dir=output_dir, jsonl_path=jsonl_path)
    return ledger.db_path


def backfill_runs_dir(runs_dir: Path, *, ledger_path: Path = DEFAULT_LEDGER_PATH) -> int:
    """Import existing `summary.json` files from `runs_dir` into the SQLite results ledger."""
    ledger = ResultsLedger(ledger_path)
    count = 0
    for s_path in sorted(Path(runs_dir).glob("*/summary.json")):
        try:
            doc = json.loads(s_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, Mapping) or doc.get("schema") not in (
            "hillclimb.autoresearch_direct.v1",
            "hillclimb.autoresearch_run.v1",
        ):
            continue
        req_path = s_path.parent / "request.json"
        req_doc: Optional[Mapping[str, Any]] = None
        if req_path.is_file():
            try:
                loaded_req = json.loads(req_path.read_text(encoding="utf-8"))
                if isinstance(loaded_req, Mapping):
                    req_doc = loaded_req
            except (OSError, json.JSONDecodeError):
                req_doc = None
        mtime_utc = datetime.fromtimestamp(s_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        ledger.record(doc, request_doc=req_doc, output_dir=s_path.parent, created_at_utc=mtime_utc)
        count += 1
    return count


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    sub = parser.add_subparsers(dest="cmd")

    cmp_p = sub.add_parser("compare", help="Compare recorded runs across topologies, tasks, and sandboxes")
    cmp_p.add_argument("--task", type=str, default=None)
    cmp_p.add_argument("--topology", type=str, default=None)
    cmp_p.add_argument("--sandbox", type=str, default=None)
    cmp_p.add_argument("--sort", choices=("reward", "cost", "wall", "recent"), default="reward")
    cmp_p.add_argument("--limit", type=int, default=50)
    cmp_p.add_argument("--models", action="store_true")
    cmp_p.add_argument("--json", action="store_true")
    cmp_p.add_argument("--csv", action="store_true")

    bf_p = sub.add_parser("backfill", help="Import existing summary.json files from a runs directory")
    bf_p.add_argument("runs_dir", type=Path)

    args = parser.parse_args(argv)
    cmd = args.cmd or "compare"
    if cmd == "backfill":
        n = backfill_runs_dir(args.runs_dir, ledger_path=args.ledger)
        print(f"Imported {n} run(s) into {args.ledger}")
        return 0

    ledger = ResultsLedger(args.ledger)
    rows = ledger.query_runs(
        task=getattr(args, "task", None),
        topology=getattr(args, "topology", None),
        sandbox=getattr(args, "sandbox", None),
        sort=getattr(args, "sort", "reward"),
        limit=getattr(args, "limit", 50),
    )
    if getattr(args, "json", False):
        print(json.dumps(rows, indent=2))
        return 0
    if getattr(args, "csv", False):
        buf = io.StringIO()
        cols = [
            "run_id", "created_at_utc", "task_id", "topology_spec", "reward",
            "llm_cost_usd", "sandbox_cost_usd", "combined_cost_usd", "wall_seconds",
            "total_tokens", "cache_hit_pct", "sandbox_provider",
        ]
        writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        print(buf.getvalue(), end="")
        return 0
    print(f"=== Autoresearch Results Ledger ({args.ledger}) ===")
    print(ledger.render_comparison_table(rows, show_models=bool(getattr(args, "models", False))))
    return 0
