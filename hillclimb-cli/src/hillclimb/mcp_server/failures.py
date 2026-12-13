"""Split-fenced SQLite ledger and CAS trace inspection for ``hillclimb.mcp_server``."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Optional

_MAX_TRACE_BYTES = 512 * 1024
_MAX_PREVIEW_CHARS = 2048
_SEARCH_SPLITS = frozenset({"train_reflect", "val_pareto"})


def _read_cas_bytes(directory: Path, digest: str, *, limit: int = _MAX_TRACE_BYTES) -> bytes:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"invalid CAS digest: {digest!r}")
    import zstandard

    blob = directory / "cas" / "sha256" / digest[:2] / f"{digest}.zst"
    try:
        with (
            blob.open("rb") as raw,
            zstandard.ZstdDecompressor().stream_reader(raw) as reader,
        ):
            data = reader.read(limit + 1)
    except zstandard.ZstdError as error:
        raise ValueError(f"failed to decompress CAS artifact {digest}: {error}") from error
    if len(data) > limit:
        raise ValueError("CAS artifact exceeds read limit")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"CAS digest mismatch for {digest}")
    return data


def _preview_json_or_text(data: bytes) -> object:
    text = data.decode("utf-8", errors="replace")
    if len(text) <= _MAX_PREVIEW_CHARS:
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text[:_MAX_PREVIEW_CHARS] + "...(truncated)"


def _toml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_scalar(item) for item in value) + "]"
    raise ValueError(f"Unsupported TOML scalar value: {type(value).__name__}")


def _mapping_to_toml(table: Mapping[str, object], *, prefix: str = "") -> str:
    lines: list[str] = []
    nested: list[tuple[str, Mapping[str, object]]] = []
    for key, value in table.items():
        if isinstance(value, Mapping):
            nested.append((key, value))
        elif value is not None:
            lines.append(f"{key} = {_toml_scalar(value)}")
    for key, subtable in nested:
        section = f"{prefix}.{key}" if prefix else key
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        lines.append(_mapping_to_toml(subtable, prefix=section).rstrip())
    return "\n".join(lines) + "\n"


def _inspect_ledger_failures(
    directory: Path,
    *,
    policy_id: Optional[str],
    limit: int,
) -> list[dict[str, object]]:
    ledger = directory / "ledger.sqlite"
    if not ledger.is_file():
        return []
    uri = ledger.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {
            row["name"]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        if "trials" not in tables:
            return []
        has_assessments = "assessments" in tables
        where_parts = ["t.split IN ('train_reflect', 'val_pareto')"]
        params: list[object] = []
        if policy_id is not None:
            where_parts.append("t.policy_id = ?")
            params.append(policy_id)
        where_sql = " AND ".join(where_parts)
        if has_assessments:
            sql = (
                "SELECT t.trial_id, t.rollout_id, t.policy_id, t.split, t.task_id, "
                "t.trace_cas_sha256, a.primary_score, a.metrics_json "
                "FROM trials t "
                "LEFT JOIN assessments a ON a.effect_id = t.effect_id "
                f"WHERE {where_sql} "
                "ORDER BY CASE WHEN a.primary_score IS NULL THEN 1 ELSE 0 END ASC, "
                "a.primary_score ASC, t.rowid DESC LIMIT ?"
            )
        else:
            sql = (
                "SELECT t.trial_id, t.rollout_id, t.policy_id, t.split, t.task_id, "
                "t.trace_cas_sha256, NULL AS primary_score, NULL AS metrics_json "
                "FROM trials t "
                f"WHERE {where_sql} "
                "ORDER BY t.rowid DESC LIMIT ?"
            )
        params.append(limit)
        rows = db.execute(sql, params).fetchall()
        results: list[dict[str, object]] = []
        for row in rows:
            entry: dict[str, object] = {
                "trial_id": row["trial_id"],
                "rollout_id": row["rollout_id"],
                "policy_id": row["policy_id"],
                "split": row["split"],
                "task_id": row["task_id"],
                "score": row["primary_score"],
            }
            if row["metrics_json"]:
                try:
                    entry["metrics"] = json.loads(row["metrics_json"])
                except ValueError:
                    entry["metrics"] = str(row["metrics_json"])[:512]
            digest = row["trace_cas_sha256"]
            if isinstance(digest, str):
                try:
                    entry["trace"] = _preview_json_or_text(_read_cas_bytes(directory, digest))
                except (OSError, ValueError) as error:
                    entry["trace_error"] = str(error)
            results.append(entry)
        return results


def _inspect_visual_failures(
    visuals: Mapping[str, object],
    *,
    policy_id: Optional[str],
    limit: int,
) -> list[dict[str, object]]:
    failures: list[dict[str, object]] = []

    raw_failures = visuals.get("failures")
    if isinstance(raw_failures, list):
        for item in raw_failures:
            if not isinstance(item, Mapping):
                continue
            if item.get("split") == "final_test":
                continue
            if policy_id is not None and item.get("policy_id") != policy_id:
                continue
            failures.append(dict(item))

    target = visuals.get("target")
    if isinstance(target, Mapping) and isinstance(target.get("rows"), list):
        search_rows = [
            row
            for row in target["rows"]
            if isinstance(row, Mapping)
            and row.get("split") in _SEARCH_SPLITS
            and (policy_id is None or row.get("policy_id") == policy_id)
        ]

        def _row_score(row: Mapping[str, object]) -> Optional[float]:
            metrics = row.get("metrics")
            if isinstance(metrics, Mapping):
                for key in ("score", "primary_score", "reward", "mean_clipped"):
                    val = metrics.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        return float(val)
            score = row.get("score")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                return float(score)
            return None

        def _row_sort_key(row: Mapping[str, object]) -> tuple[int, float]:
            measured = _row_score(row)
            return (1, 0.0) if measured is None else (0, measured)

        for row in sorted(search_rows, key=_row_sort_key):
            failures.append(
                {
                    "trial_id": row.get("trial_id"),
                    "rollout_id": row.get("rollout_id"),
                    "policy_id": row.get("policy_id"),
                    "split": row.get("split"),
                    "task_id": row.get("task_id"),
                    "score": _row_score(row),
                    "metrics": row.get("metrics"),
                }
            )

    algo = visuals.get("algo")
    if isinstance(algo, Mapping) and isinstance(algo.get("decisions"), list):
        for decision in algo["decisions"]:
            if not isinstance(decision, Mapping):
                continue
            kind = str(decision.get("decision") or "")
            child = decision.get("child")
            parent = decision.get("parent")
            if policy_id is not None and policy_id not in {child, parent}:
                continue
            deltas = decision.get("deltas")
            has_breaks = isinstance(deltas, list) and "Break" in deltas
            if kind != "frontier_accepted" or has_breaks or decision.get("rejection_reason"):
                failures.append(
                    {
                        "kind": "decision",
                        "parent": parent,
                        "policy_id": child or parent,
                        "decision": kind,
                        "rejection_reason": decision.get("rejection_reason"),
                        "breaks": deltas.count("Break") if isinstance(deltas, list) else 0,
                        "fixes": deltas.count("Fix") if isinstance(deltas, list) else 0,
                    }
                )

    return failures[:limit]
