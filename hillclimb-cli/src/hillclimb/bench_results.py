"""Run-history inspection, disk-quota management, and pruning for `hillclimb bench results`."""

from __future__ import annotations

import argparse
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

from .logs import ExitCode, PreflightError

__all__ = ["add_results_arguments", "execute_results"]


def _load_run_storage(repo_root: Path) -> ModuleType:
    module_path = repo_root / "benchmarks/run_storage.py"
    spec = importlib.util.spec_from_file_location("_hillclimb_run_storage", module_path)
    if not module_path.is_file() or spec is None or spec.loader is None:
        raise PreflightError(f"Run storage module not found at {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _inspect_run(rec: object) -> dict[str, object]:
    run_path = Path(getattr(rec, "path"))
    ledgers: list[dict[str, object]] = []
    for sub in sorted(run_path.rglob("ledger.sqlite")):
        with closing(sqlite3.connect(sub.as_uri() + "?mode=ro", uri=True)) as db:
            trials = db.execute("SELECT split, origin_kind, COUNT(*) FROM trials GROUP BY split, origin_kind").fetchall()
            roles = db.execute("SELECT role, COUNT(*) FROM role_turns GROUP BY role").fetchall()
        cas_dir = sub.parent / "cas"
        ledgers.append({
            "ledger": str(sub.relative_to(run_path)),
            "cas_blobs": sum(1 for _ in cas_dir.rglob("*.zst")) if cas_dir.is_dir() else 0,
            "trials": {f"{s}/{o}": int(n) for s, o, n in trials},
            "roles": {str(r): int(n) for r, n in roles},
        })
    ho = run_path / "heldout.json"
    return {
        **{
            key: getattr(rec, key)
            for key in (
                "name", "bucket", "created_at", "algorithm", "target", "mode",
                "status", "active", "rollouts", "spent_micros", "size_bytes", "summary",
            )
        },
        "path": str(run_path),
        "ledgers": ledgers,
        "heldout": json.loads(ho.read_text(encoding="utf-8")) if ho.is_file() else None,
    }


def add_results_arguments(parser: argparse.ArgumentParser) -> None:
    """Register options for `hillclimb bench results`."""
    parser.add_argument("--home", type=Path, default=None, help="Hillclimb storage home (default: .hillclimb)")
    parser.add_argument("--limit", type=int, default=25, help="Maximum number of runs to display")
    parser.add_argument("--all", action="store_true", help="Include legacy pre-runs/ scratch folders")
    parser.add_argument("--inspect", type=str, default=None, help="Inspect SQLite ledgers, CAS blobs, and receipts")
    parser.add_argument("--limit-runs-mb", type=int, default=None, help="Update max_runs_disk_mb ceiling")
    parser.add_argument("--limit-total-mb", type=int, default=None, help="Update max_total_disk_mb ceiling")
    parser.add_argument("--prune", action="store_true", help="Prune inactive runs (dry-run unless --yes)")
    parser.add_argument("--keep-last", type=int, default=None)
    parser.add_argument("--older-than-hours", type=float, default=None)
    parser.add_argument("--below-mb", type=int, default=None)
    parser.add_argument("--include-legacy", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--rm", nargs="+", default=None, help="Delete specific run directories by name or prefix")
    parser.add_argument("--force", action="store_true")


def execute_results(args: argparse.Namespace, repo_root: Path, *, json_mode: bool) -> int:
    """Execute `hillclimb bench results` (supersedes root `./runs`)."""
    rs = _load_run_storage(repo_root)
    home = args.home if args.home is not None else rs.default_hillclimb_home(repo_root)

    if args.limit_runs_mb is not None or args.limit_total_mb is not None:
        cfg = rs.update_storage_limits(home, max_runs_disk_mb=args.limit_runs_mb, max_total_disk_mb=args.limit_total_mb)
        out = {
            "config_path": str(cfg.config_path),
            "max_runs_disk_mb": cfg.max_runs_disk_mb,
            "max_total_disk_mb": cfg.max_total_disk_mb,
            "warn_at_percent": cfg.warn_at_percent,
        }
        print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **out}, sort_keys=True) if json_mode else f"Updated {cfg.config_path}: runs={cfg.max_runs_disk_mb} MB, total={cfg.max_total_disk_mb} MB")
        return int(ExitCode.COMPLETED)

    if args.prune:
        keep = 10 if (args.keep_last is None and args.older_than_hours is None and args.below_mb is None) else args.keep_last
        removed, reclaimed = rs.prune_runs(
            home,
            keep_last=keep,
            older_than_hours=args.older_than_hours,
            below_mb=args.below_mb,
            include_legacy=args.include_legacy,
            dry_run=not args.yes,
        )
        out = {
            "dry_run": not args.yes,
            "reclaimed_bytes": reclaimed,
            "removed": [{"name": r.name, "bucket": r.bucket, "size_bytes": r.size_bytes, "status": r.status} for r in removed],
        }
        print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **out}, sort_keys=True) if json_mode else f"{'Pruned' if args.yes else 'Dry-run'}: {len(removed)} run(s) ({rs.format_bytes(reclaimed)})")
        return int(ExitCode.COMPLETED)

    if args.rm:
        _, _, items = rs.scan_storage(home, include_legacy=True)
        removed_names: list[str] = []
        reclaimed = 0
        for pat in args.rm:
            matches = [r for r in items if r.name == pat or r.name.startswith(pat)]
            if not matches or (len(matches) > 1 and all(r.name != pat for r in matches)):
                raise PreflightError(f"Run match failed for {pat!r} ({len(matches)} matches)")
            rec = next((r for r in matches if r.name == pat), matches[0])
            if rec.active and not args.force:
                raise PreflightError(f"Refusing to delete active run {rec.name!r} (pass --force)")
            shutil.rmtree(rec.path)
            removed_names.append(rec.name)
            reclaimed += rec.size_bytes
        print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", "removed": removed_names, "reclaimed_bytes": reclaimed}, sort_keys=True) if json_mode else f"Reclaimed {rs.format_bytes(reclaimed)} across {len(removed_names)} run(s).")
        return int(ExitCode.COMPLETED)

    cfg, usage, items = rs.scan_storage(home, include_legacy=True)
    if args.inspect:
        matches = [r for r in items if r.name == args.inspect or r.name.startswith(args.inspect) or args.inspect in r.name]
        if not matches:
            raise PreflightError(f"No run matching {args.inspect!r} under {cfg.runs_dir}")
        detail = _inspect_run(matches[0])
        if json_mode:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **detail}, sort_keys=True))
        else:
            print(f"Run Directory : {detail['path']}\nAlgorithm     : {detail['algorithm']} ({detail['target']})\nStatus        : {detail['status']} (active={detail['active']})\nSpent         : ${int(detail['spent_micros']) / 1e6:.6f}")
            for ledger in detail["ledgers"]:
                print(f"  Ledger {ledger['ledger']} (CAS blobs: {ledger['cas_blobs']}) trials={ledger['trials']} roles={ledger['roles']}")
        return int(ExitCode.COMPLETED)

    if args.limit <= 0:
        raise PreflightError("--limit must be positive")
    shown = [r for r in items if args.all or r.bucket == "runs"]
    sliced = shown[: args.limit]
    if json_mode:
        print(json.dumps({
            "schema_version": "hillclimb.cli.bench.v1",
            "home": str(cfg.home),
            "runs_dir": str(cfg.runs_dir),
            "quota": {
                "config_path": str(cfg.config_path),
                "max_runs_disk_mb": cfg.max_runs_disk_mb,
                "max_total_disk_mb": cfg.max_total_disk_mb,
                "warn_at_percent": cfg.warn_at_percent,
            },
            "usage": usage,
            "total_runs": len(shown),
            "runs": [
                {
                    "name": r.name, "path": str(r.path), "bucket": r.bucket, "created_at": r.created_at,
                    "algorithm": r.algorithm, "target": r.target, "mode": r.mode, "status": r.status,
                    "active": r.active, "rollouts": r.rollouts, "spent_micros": r.spent_micros,
                    "size_bytes": r.size_bytes, "summary": r.summary,
                }
                for r in sliced
            ],
        }, sort_keys=True))
        return int(ExitCode.COMPLETED)

    print(f"Hillclimb Bench Results ({cfg.runs_dir}) — {rs.format_bytes(usage['managed_run_bytes'])} / {cfg.max_runs_disk_mb} MB")
    if not sliced:
        print("No stored runs.")
        return int(ExitCode.COMPLETED)
    print(f"{'RUN DIRECTORY':<44} {'ALGOxTARGET':<23} {'STATUS':<10} {'ROLL':>5} {'SPENT':>9} {'DISK':>10}  SUMMARY")
    for rec in sliced:
        print(f"{rec.name[:44]:<44} {f'{rec.algorithm}x{rec.target}'[:23]:<23} {('*ACTIVE*' if rec.active else rec.status)[:10]:<10} {rec.rollouts:>5} ${rec.spent_micros / 1e6:>8.4f} {rs.format_bytes(rec.size_bytes):>10}  {rec.summary[:34]}")
    return int(ExitCode.COMPLETED)
