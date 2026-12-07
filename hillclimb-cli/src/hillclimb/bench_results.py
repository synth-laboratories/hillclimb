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
    parser.add_argument("--usage", action="store_true", help="Show quotas and largest entries under the storage home")
    parser.add_argument("--sort", choices=("recent", "size"), default="recent", help="Sort the run list")
    parser.add_argument("--all", action="store_true", help="Include legacy pre-runs/ scratch folders")
    parser.add_argument("--inspect", type=str, default=None, help="Inspect SQLite ledgers, CAS blobs, and receipts")
    parser.add_argument("--limit-runs-mb", type=int, default=None, help="Update max_runs_disk_mb ceiling")
    parser.add_argument("--limit-total-mb", type=int, default=None, help="Update max_total_disk_mb ceiling")
    parser.add_argument("--prune", action="store_true", help="Prune inactive runs (dry-run unless --yes)")
    parser.add_argument("--keep-last", type=int, default=None, help="Protect the newest N inactive runs per included bucket")
    parser.add_argument("--older-than-hours", type=float, default=None, help="Only prune runs at least this old")
    parser.add_argument("--below-mb", type=int, default=None, help="Remove the oldest eligible runs until the selected buckets fit")
    parser.add_argument("--include-legacy", action="store_true", help="Apply the same prune filters to recognized legacy runs")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--rm", nargs="+", default=None, help="Delete specific run directories by name or prefix")
    parser.add_argument("--dry-run", action="store_true", help="Preview a named removal with --rm")
    parser.add_argument("--force", action="store_true")


def execute_results(args: argparse.Namespace, repo_root: Path, *, json_mode: bool) -> int:
    """Execute `hillclimb bench results` (supersedes root `./runs`)."""
    rs = _load_run_storage(repo_root)
    home = args.home if args.home is not None else rs.default_hillclimb_home(repo_root)
    updating_limits = args.limit_runs_mb is not None or args.limit_total_mb is not None
    if sum(map(bool, (updating_limits, args.prune, args.rm, args.inspect, args.usage))) > 1:
        raise PreflightError("Choose one storage operation at a time")
    if args.yes and args.dry_run:
        raise PreflightError("--yes and --dry-run cannot be combined")
    if args.dry_run and not (args.prune or args.rm):
        raise PreflightError("--dry-run requires --prune or --rm")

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
        try:
            removed, reclaimed = rs.prune_runs(
                home, keep_last=keep, older_than_hours=args.older_than_hours,
                below_mb=args.below_mb, include_legacy=args.include_legacy, dry_run=not args.yes,
            )
        except (ValueError, OSError) as exc:
            raise PreflightError(str(exc)) from exc
        out = {
            "dry_run": not args.yes,
            "reclaimed_bytes": reclaimed,
            "size_basis": "allocated",
            "removed": [{"name": r.name, "bucket": r.bucket, "size_bytes": r.size_bytes, "status": r.status} for r in removed],
        }
        if json_mode:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **out}, sort_keys=True))
        else:
            print(f"{'Pruned' if args.yes else 'Would prune'} {len(removed)} run(s) ({rs.format_bytes(reclaimed)} estimated)")
            for rec in removed:
                print(f"  {rs.format_bytes(rec.size_bytes):>16}  {rec.bucket}/{rec.name}  {rec.status}")
        return int(ExitCode.COMPLETED)

    if args.rm:
        _, _, items = rs.scan_storage(home, include_legacy=True)
        selected = {}
        for pat in args.rm:
            matches = [r for r in items if r.name == pat or r.name.startswith(pat)]
            exact = [r for r in matches if r.name == pat]
            matches = exact or matches
            if len(matches) != 1:
                raise PreflightError(f"Run match failed for {pat!r} ({len(matches)} matches)")
            rec = matches[0]
            if rec.active and not args.force:
                raise PreflightError(f"Refusing to delete active run {rec.name!r} (pass --force)")
            selected[rec.path] = rec
        if not args.dry_run:
            try:
                rs.remove_runs(selected.values(), force=args.force)
            except (ValueError, OSError) as exc:
                raise PreflightError(str(exc)) from exc
        names = [rec.name for rec in selected.values()]
        reclaimed = sum(rec.size_bytes for rec in selected.values())
        out = {"dry_run": args.dry_run, "removed": names, "reclaimed_bytes": reclaimed, "size_basis": "allocated"}
        if json_mode:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **out}, sort_keys=True))
        else:
            print(f"{'Would remove' if args.dry_run else 'Removed'} {len(names)} run(s) ({rs.format_bytes(reclaimed)} estimated)")
            for rec in selected.values():
                print(f"  {rs.format_bytes(rec.size_bytes):>16}  {rec.bucket}/{rec.name}")
        return int(ExitCode.COMPLETED)

    if args.limit <= 0:
        raise PreflightError("--limit must be positive")
    breakdown = [] if args.usage else None
    cfg, usage, items = rs.scan_storage(home, include_legacy=True, breakdown=breakdown)
    quotas = {"managed": cfg.max_runs_disk_mb * 1024**2, "total": cfg.max_total_disk_mb * 1024**2}
    if breakdown is not None:
        largest = sorted(breakdown, key=lambda row: (-row["size_bytes"], row["name"]))[:args.limit]
        quota_usage = {"managed": usage["managed_run_bytes"], "total": usage["total_home_bytes"]}
        percentages = {key: quota_usage[key] * 100 / limit for key, limit in quotas.items() if limit > 0}
        volume_available = shutil.disk_usage(cfg.home).free
        out = {
            "home": str(cfg.home), "usage": usage, "quota_bytes": quotas, "quota_percent": percentages,
            "warn_at_percent": cfg.warn_at_percent, "largest_entries": largest,
            "size_basis": "allocated", "volume_available_bytes": volume_available,
        }
        if json_mode:
            print(json.dumps({"schema_version": "hillclimb.cli.bench.v1", **out}, sort_keys=True))
        else:
            print(f"Hillclimb storage ({cfg.home}, allocated file space)")
            for label, key in (("Managed runs", "managed"), ("Total storage", "total")):
                used = quota_usage[key]
                percent = percentages.get(key)
                fill = f" ({percent:.0f}%)" if percent is not None else ""
                if used >= quotas[key]:
                    fill += " — quota reached"
                elif percent is not None and percent >= cfg.warn_at_percent:
                    fill += " — near quota"
                print(f"  {label:<14} {rs.format_bytes(used)} / {rs.format_bytes(quotas[key])}{fill}")
            print(f"  Other data     {rs.format_bytes(usage['other_home_bytes'])}")
            print(f"  Volume free    {rs.format_bytes(volume_available)}")
            for entry in largest:
                print(f"  {rs.format_bytes(entry['size_bytes']):>16}  {entry['bucket']:<6}  {entry['name']}")
        return int(ExitCode.COMPLETED)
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

    shown = [r for r in items if args.all or r.bucket == "runs"]
    if args.sort == "size":
        shown.sort(key=lambda r: r.size_bytes, reverse=True)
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
            "size_basis": "allocated",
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
