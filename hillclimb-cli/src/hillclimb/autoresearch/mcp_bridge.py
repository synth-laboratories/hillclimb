"""In-process MCP session bridge for `ResolvedRunPlan` and legacy Autoresearch runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Optional

from ..request.plan_types import ResolvedRunPlan
from .plan_runner import run_plan_autoresearch
from .request import OptimizationRequest, canonical_autoresearch_algorithm
from .runtime import run_autoresearch
from .target import build_target_adapter

from ..typed_errors import live_execution_required

__all__ = [
    "AutoresearchMcpSession",
    "start_autoresearch_mcp_session",
    "start_plan_mcp_session",
]


@dataclass
class AutoresearchMcpSession:
    """Thread-safe background session for an autoresearch run managed by `McpServer`."""

    run_id: str
    directory: Path
    status_doc: dict[str, object]
    request: Optional[OptimizationRequest] = None
    plan: Optional[ResolvedRunPlan] = None
    receipt: Optional[Any] = None
    events: list[dict[str, object]] = field(default_factory=list)
    champion_doc: dict[str, object] = field(default_factory=dict)
    stop_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    worker_thread: Optional[threading.Thread] = None

    def snapshot_status(self) -> dict[str, object]:
        with self.lock:
            return dict(self.status_doc)

    def tail_events(self, *, after_seq: int, limit: int) -> dict[str, object]:
        with self.lock:
            matched = [dict(ev) for ev in self.events if int(ev.get("seq", 0)) > after_seq]
            page = matched[:limit]
            next_seq = int(page[-1]["seq"]) if page else after_seq
            has_more = len(matched) > limit
        return {
            "run_id": self.run_id,
            "after_seq": after_seq,
            "events": page,
            "next_seq": next_seq,
            "has_more": has_more,
        }

    def snapshot_champion(self) -> dict[str, object]:
        with self.lock:
            return dict(self.champion_doc)

    def handle_control(self, action: str) -> dict[str, object]:
        if action == "pause":
            self.pause_event.set()
            with self.lock:
                self.status_doc["status"] = "paused"
            return {"accepted": True, "status": "paused"}
        if action == "resume":
            self.pause_event.clear()
            with self.lock:
                if self.status_doc.get("status") == "paused":
                    self.status_doc["status"] = "running"
            return {"accepted": True, "status": "running"}
        if action == "cancel":
            self.stop_event.set()
            self.pause_event.clear()
            with self.lock:
                self.status_doc["status"] = "cancelled"
                self.champion_doc["status"] = "cancelled"
            return {"accepted": True, "status": "cancelled"}
        raise ValueError(
            f"Unsupported autoresearch control action {action!r}; supported actions are pause, resume, cancel"
        )

    def close(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)


def start_plan_mcp_session(
    plan: ResolvedRunPlan,
    *,
    run_id: str,
    directory: Optional[Path] = None,
    on_event: Optional[Callable[[dict[str, object]], None]] = None,
) -> AutoresearchMcpSession:
    """Spawn a lossless background `ResolvedRunPlan` autoresearch session for `run_launch`."""
    out_dir = (directory or (Path.home() / ".hillclimb" / "runs" / run_id)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_status: dict[str, object] = {
        "run_id": run_id,
        "algorithm_id": plan.algorithm,
        "optimizer_type": "autoresearch",
        "topology": plan.topology,
        "status": "running",
        "step": 0,
        "event_seq": 0,
        "rollouts_completed": 0,
        "spent_micros": None,
        "cap_micros": plan.cost_usd_max_micros,
        "directory": str(out_dir),
    }
    initial_champion: dict[str, object] = {
        "run_id": run_id,
        "algorithm_id": plan.algorithm,
        "status": "running",
        "champion_policy_id": None,
        "is_frozen": False,
        "val_score": None,
        "heldout_score": None,
        "spent_usd": None,
        "policy_preview": None,
    }
    session = AutoresearchMcpSession(
        run_id=run_id,
        directory=out_dir,
        status_doc=initial_status,
        plan=plan,
        champion_doc=initial_champion,
    )

    def _on_ev(ev: Mapping[str, object]) -> None:
        ev_copy = dict(ev)
        with session.lock:
            session.events.append(ev_copy)
            session.status_doc["event_seq"] = int(ev_copy.get("seq", len(session.events)))
            if "step" in ev_copy:
                session.status_doc["step"] = ev_copy["step"]
            if "status" in ev_copy:
                session.status_doc["status"] = ev_copy["status"]
            if "policy_id" in ev_copy:
                session.champion_doc["champion_policy_id"] = ev_copy["policy_id"]
            if "val_score" in ev_copy:
                session.champion_doc["val_score"] = ev_copy["val_score"]
        if on_event is not None:
            on_event(ev_copy)

    def _worker() -> None:
        try:
            receipt, _ = run_plan_autoresearch(
                plan,
                output_dir=out_dir,
                run_id=run_id,
                on_event=_on_ev,
                stop_event=session.stop_event,
                pause_event=session.pause_event,
            )
            spent_m = (
                receipt.spent_usd_micros.value
                if receipt.spent_usd_micros.state == "measured"
                else None
            )
            spent_usd = (spent_m / 1_000_000.0) if spent_m is not None else None
            with session.lock:
                session.receipt = receipt
                session.status_doc["status"] = receipt.status
                session.status_doc["step"] = receipt.steps
                session.status_doc["rollouts_completed"] = receipt.metric_calls
                session.status_doc["spent_micros"] = spent_m
                session.champion_doc.update(
                    {
                        "status": receipt.status,
                        "champion_policy_id": receipt.champion_policy_id,
                        "is_frozen": receipt.status == "completed",
                        "val_score": receipt.best_score,
                        "heldout_score": receipt.heldout_score,
                        "spent_usd": spent_usd,
                        "policy_preview": receipt.best_candidate,
                    }
                )
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            with session.lock:
                session.status_doc["status"] = "failed"
                session.status_doc["daemon_error"] = str(exc)
                session.champion_doc["status"] = "failed"
        finally:
            session.done_event.set()

    thread = threading.Thread(target=_worker, name=f"hillclimb-plan-mcp-{run_id[:8]}", daemon=True)
    session.worker_thread = thread
    thread.start()
    return session


def start_autoresearch_mcp_session(
    *,
    run_id: str,
    config_doc: Optional[Mapping[str, Any]],
    config_path: Optional[Path],
    algorithm: Optional[str],
    directory: Optional[Path],
    loopback: bool,
    on_event: Optional[Callable[[dict[str, object]], None]] = None,
) -> AutoresearchMcpSession:
    """Legacy `OptimizationRequest` bridge retained for v1 callers."""
    raw: dict[str, Any] = dict(config_doc) if config_doc is not None else {}
    if algorithm is not None:
        canon = canonical_autoresearch_algorithm(algorithm)
        raw["algorithm"] = canon
        if canon == "autoresearch":
            swarm_tbl = dict(raw.get("swarm") or {}) if isinstance(raw.get("swarm"), Mapping) else {}
            swarm_tbl["topology"] = "single"
            swarm_tbl["workers"] = 1
            raw["swarm"] = swarm_tbl
    if loopback:
        raw["loopback"] = True

    req = OptimizationRequest.from_mapping(raw, source_path=config_path)
    if req.loopback and not loopback:
        raise live_execution_required("Only live execution is supported. Disable loopback in the run config.")
    out_dir = (directory or req.output_dir or (Path.home() / ".hillclimb" / "runs" / run_id)).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = AutoresearchMcpSession(
        run_id=run_id,
        request=req,
        directory=out_dir,
        status_doc={
            "run_id": run_id,
            "algorithm_id": req.canonical_algorithm_id,
            "optimizer_type": "autoresearch",
            "topology": req.topology,
            "status": "running",
            "step": 0,
            "event_seq": 0,
            "rollouts_completed": 0,
            "spent_micros": None,
            "cap_micros": int(round(req.max_cost_usd * 1_000_000)),
            "directory": str(out_dir),
        },
        champion_doc={
            "run_id": run_id,
            "algorithm_id": req.canonical_algorithm_id,
            "status": "running",
            "champion_policy_id": None,
            "is_frozen": False,
            "val_score": None,
            "heldout_score": None,
            "spent_usd": None,
            "policy_preview": None,
        },
    )

    def _on_runtime_event(ev: Mapping[str, object]) -> None:
        ev_copy = dict(ev)
        with session.lock:
            session.events.append(ev_copy)
            session.status_doc["event_seq"] = int(ev_copy.get("seq", len(session.events)))
            for k in ("step", "rollouts_completed", "status", "spent_micros"):
                if k in ev_copy:
                    session.status_doc[k] = ev_copy[k]
            if ev_copy.get("kind") == "champion_promoted":
                session.champion_doc["champion_policy_id"] = ev_copy.get("policy_id")
                session.champion_doc["val_score"] = ev_copy.get("val_score")
        if on_event is not None:
            on_event(ev_copy)

    def _worker() -> None:
        try:
            target = build_target_adapter(request=req)
            result = run_autoresearch(
                req,
                target=target,
                output_dir=out_dir,
                run_id=run_id,
                on_event=_on_runtime_event,
                stop_event=session.stop_event,
                pause_event=session.pause_event,
            )
            with session.lock:
                session.status_doc["status"] = result.status
                session.status_doc["step"] = result.steps
                session.status_doc["rollouts_completed"] = result.metric_calls
                session.status_doc["spent_micros"] = (
                    int(round(result.spent_usd * 1_000_000)) if result.spent_usd is not None else None
                )
                session.champion_doc.update(
                    {
                        "status": result.status,
                        "champion_policy_id": result.champion_policy_id,
                        "is_frozen": result.status == "completed",
                        "val_score": result.best_score,
                        "heldout_score": result.heldout_score,
                        "spent_usd": result.spent_usd,
                        "policy_preview": result.best_candidate,
                    }
                )
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            with session.lock:
                session.status_doc["status"] = "failed"
                session.status_doc["daemon_error"] = str(exc)
                session.champion_doc["status"] = "failed"
        finally:
            session.done_event.set()

    thread = threading.Thread(target=_worker, name=f"hillclimb-ar-mcp-{run_id[:8]}", daemon=True)
    session.worker_thread = thread
    thread.start()
    return session
