"""Isolated subprocess worker executing a single staged AR-SINGLE controller revision via JSON-line RPC."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _install_staged_sys_path(staged_src: Path) -> None:
    """Force Python to resolve ``hillclimb`` strictly from ``staged_src`` (never editable checkout)."""
    resolved = staged_src.resolve()
    if not (resolved / "hillclimb" / "__init__.py").is_file():
        raise ValueError("staged_hillclimb_package_missing")
    cleaned: list[str] = [str(resolved)]
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry).resolve()
        if p == resolved:
            continue
        # The regular staged package wins by path order. A wheel install can
        # share its site-packages directory with required dependencies.
        cleaned.append(entry)
    sys.path[:] = cleaned
    for mod_name in list(sys.modules):
        if mod_name == "hillclimb" or mod_name.startswith(("hillclimb.", "__editable__")):
            sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


class _VirtualClock:
    """Thread-safe virtual monotonic clock synchronized from verifier RPC responses."""

    def __init__(self, start_seconds: float = 10_000.0) -> None:
        self._now = float(start_seconds)
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._now

    def sync(self, target_seconds: float) -> float:
        with self._lock:
            if target_seconds > self._now:
                self._now = float(target_seconds)
            return self._now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._now += max(0.0, float(seconds))


def _verify_staged_module_paths(staged_src: Path) -> tuple[str, str]:
    import hillclimb.autoresearch.runtime as rt_mod
    import hillclimb.autoresearch.verification_schedule as vs_mod

    rt_file = Path(inspect.getfile(rt_mod)).resolve()
    vs_file = Path(inspect.getfile(vs_mod)).resolve()
    root = staged_src.resolve()
    if not rt_file.is_relative_to(root):
        raise RuntimeError(f"shadowed runtime import: {rt_file} outside {root}")
    if not vs_file.is_relative_to(root):
        raise RuntimeError(f"shadowed verification_schedule import: {vs_file} outside {root}")
    return _sha256_file(rt_file), _sha256_file(vs_file)


def _run_compile_check(staged_src: Path) -> int:
    _install_staged_sys_path(staged_src)
    try:
        rt_sha, vs_sha = _verify_staged_module_paths(staged_src)
        from hillclimb.autoresearch.verification_schedule import (
            VerificationScheduleContext,
            VerificationScheduler,
        )

        sched = VerificationScheduler()
        _ = sched.should_dispatch_next(
            VerificationScheduleContext(
                step=1,
                remaining_wall_seconds=100.0,
                observed_verification_seconds=10.0,
            )
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "runtime_sha256": rt_sha,
                    "verification_schedule_sha256": vs_sha,
                    "scheduler_policy_name": getattr(sched, "policy_name", type(sched).__name__),
                },
                sort_keys=True,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001 (untrusted candidate code)
        print(
            json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True)
        )
        return 1


def _run_replay_mode(staged_src: Path, output_dir: Path) -> int:
    _install_staged_sys_path(staged_src)
    rt_sha, vs_sha = _verify_staged_module_paths(staged_src)
    from hillclimb.autoresearch.replay import build_default_replay_fixtures, run_replay_suite
    from hillclimb.autoresearch.verification_schedule import VerificationScheduler

    sched = VerificationScheduler()
    report = run_replay_suite(
        output_dir=output_dir / "replay",
        scheduler=sched,
        fixtures=build_default_replay_fixtures(),
    )
    payload = report.to_dict()
    payload["runtime_sha256"] = rt_sha
    payload["verification_schedule_sha256"] = vs_sha
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _run_benchmark_rpc(staged_src: Path, output_dir: Path) -> int:
    _install_staged_sys_path(staged_src)
    channel = sys.stdout
    sys.stdout = sys.stderr

    def _send(msg: dict[str, Any]) -> None:
        channel.write(json.dumps(msg, allow_nan=False, sort_keys=True) + "\n")
        channel.flush()

    def _rpc(name: str, payload: dict[str, Any], clock: _VirtualClock | None) -> dict[str, Any]:
        _send({"call": name, "payload": payload})
        raw = sys.stdin.readline()
        if not raw:
            raise RuntimeError(f"verifier closed RPC channel during {name}")
        resp = json.loads(raw)
        if clock is not None and isinstance(resp.get("clock_seconds"), (int, float)):
            clock.sync(float(resp["clock_seconds"]))
        if "error" in resp:
            raise RuntimeError(str(resp["error"]))
        return resp

    try:
        init_line = sys.stdin.readline()
        if not init_line:
            raise RuntimeError("missing init payload on stdin")
        cfg = json.loads(init_line)
        rt_sha, vs_sha = _verify_staged_module_paths(staged_src)

        import hillclimb.autoresearch.runtime as rt_mod
        from hillclimb.autoresearch.eval_result_record import optional_count
        from hillclimb.autoresearch.request import OptimizationRequest
        from hillclimb.autoresearch.target import (
            AutoresearchTarget,
            TargetEvalResult,
            TargetEvalStatus,
            TargetProgramSpec,
        )
        from hillclimb.autoresearch.verification_schedule import VerificationScheduler

        clock: _VirtualClock | None = None
        if cfg.get("use_virtual_clock", True):
            clock = _VirtualClock(start_seconds=float(cfg.get("clock_start", 10_000.0)))
            rt_mod.time = SimpleNamespace(
                monotonic=clock.monotonic, time=clock.monotonic, sleep=clock.sleep
            )  # type: ignore[assignment]

        scheduler = VerificationScheduler()
        _send(
            {
                "imported": True,
                "runtime_sha256": rt_sha,
                "verification_schedule_sha256": vs_sha,
                "scheduler_policy_name": getattr(scheduler, "policy_name", type(scheduler).__name__),
            }
        )

        rpc_lock = threading.Lock()
        seed_map = {str(k): str(v) for k, v in dict(cfg["seed_map"]).items()}
        history_path = output_dir / "iteration_history.jsonl"

        class _RpcTarget(AutoresearchTarget):
            name = str(cfg.get("task_id", "ar-single-target"))

            def initial_candidate(self) -> dict[str, str]:
                return dict(seed_map)

            def describe_program(self) -> TargetProgramSpec:
                return TargetProgramSpec(
                    task=str(cfg["task_id"]),
                    levers=tuple(cfg.get("levers", ["submission/policy.rs"])),
                    sensors=("public_selection_score", "verification_seconds"),
                    objective_direction=str(cfg["objective_direction"]),
                )

            def evaluate_slot(
                self, slot: Any, candidate: dict[str, str], *, work_dir: Path, step: int
            ) -> TargetEvalResult:
                del work_dir
                with rpc_lock:
                    resp = _rpc(
                        "evaluate_slot",
                        {
                            "slot_tag": slot.tag,
                            "role": slot.role,
                            "step": step,
                            "candidate_map": dict(candidate),
                        },
                        clock,
                    )
                ev = resp["value"]
                history_path.parent.mkdir(parents=True, exist_ok=True)
                with history_path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step": step,
                                "slot_tag": slot.tag,
                                "status": ev["status"],
                                "score": ev["score"],
                                "wall_seconds": ev["wall_seconds"],
                                "verification_seconds": ev["verification_seconds"],
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )
                return TargetEvalResult(
                    status=TargetEvalStatus(ev["status"]),
                    score=ev["score"],
                    raw_score=ev["raw_score"],
                    passed=bool(ev["passed"]),
                    wall_seconds=float(ev["wall_seconds"]),
                    candidate_map=dict(candidate),
                    input_tokens=optional_count(ev.get("input_tokens")),
                    cached_tokens=optional_count(ev.get("cached_tokens")),
                    output_tokens=optional_count(ev.get("output_tokens")),
                    llm_cost_micros=optional_count(ev.get("llm_cost_micros")),
                    llm_cost_usd=ev.get("llm_cost_usd"),
                    compute_cost_usd=ev["compute_cost_usd"],
                    artifact_code=next(iter(candidate.values()), None),
                    artifact_sha256=ev["artifact_sha256"],
                    diagnostics=tuple(ev.get("diagnostics", ())),
                    metadata=dict(ev.get("metadata", {})),
                )

        def _rpc_proposer(slot: Any, base: Any, state: Any, step: int) -> dict[str, str]:
            with rpc_lock:
                resp = _rpc(
                    "propose",
                    {
                        "slot_tag": slot.tag,
                        "role": slot.role,
                        "step": step,
                        "base_candidate": dict(base),
                        "champion_score": getattr(state, "champion_score", None),
                    },
                    clock,
                )
            return {str(k): str(v) for k, v in dict(resp["value"]).items()}

        req_cfg = dict(cfg["request"])
        req = OptimizationRequest(
            target_kind="callback",
            suite=str(cfg.get("suite", "autoresearch")),
            topology="single",
            models=tuple(req_cfg["models"]),
            effort=str(req_cfg["effort"]),
            workers=1,
            steps=int(req_cfg.get("steps") or 0),
            agent_timeout_sec=int(req_cfg["agent_timeout_sec"]),
            max_wall_seconds=float(req_cfg["max_wall_seconds"]),
            max_cost_usd=float(req_cfg["max_cost_usd"]),
            max_tokens=req_cfg.get("max_tokens"),
            plateau_seconds=float(req_cfg.get("plateau_seconds", 0.0)),
            loopback=False,
            auto_scale=False,
        )
        res = rt_mod.run_autoresearch(
            req,
            target=_RpcTarget(),
            proposer=_rpc_proposer,
            output_dir=output_dir,
            enable_daemon_bridge=False,
            scheduler=scheduler,
            enforce_verification_reserve=bool(cfg.get("enforce_verification_reserve", True)),
            base_reserve_seconds=int(cfg.get("base_reserve_seconds", 120)),
            min_actor_seconds=int(cfg.get("min_actor_seconds", 30)),
            promotion_epsilon=float(cfg.get("promotion_epsilon", 1e-9)),
            fail_on_invalid_baseline=bool(cfg.get("fail_on_invalid_baseline", True)),
        )
        summary_doc = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        _send(
            {
                "done": True,
                "status": res.status,
                "stop_reason": res.stop_reason,
                "champion_policy_id": res.champion_policy_id,
                "champion_map": dict(res.best_candidate_map),
                "seed_score": res.seed_score,
                "reported_best_score": res.best_score,
                "controller_provenance": summary_doc.get("controller_provenance", {}),
                "summary_path": str(output_dir / "summary.json"),
            }
        )
        return 0
    except Exception as exc:  # noqa: BLE001 (untrusted candidate boundary)
        _send({"failure": f"{type(exc).__name__}: {exc}"[:500]})
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("compile", "replay", "benchmark"), required=True)
    parser.add_argument("--staged-src", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "compile":
        return _run_compile_check(args.staged_src)
    if args.mode == "replay":
        return _run_replay_mode(args.staged_src, args.output_dir)
    return _run_benchmark_rpc(args.staged_src, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
