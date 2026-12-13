"""Shared Swarms-aligned pooled container sandbox base for Modal, Daytona, and Docker."""

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Optional

from ...candidate_handoff import (
    CRAFTAX_MIN_ACTOR_SECONDS,
    CRAFTAX_SWARM_CLOSEOUT_SECONDS,
    CRAFTAX_SWARM_DRAIN_SECONDS,
    CRAFTAX_VERIFICATION_RESERVE,
    CRAFTAX_VERIFIER_SECONDS,
    CandidateHandoff,
)
from ...evaluation_progress import EvaluationProgress, parse_verifier_progress_json
from .actor_drain import ActorDrain, FINISH_MESSAGE
from .craftax_checkpoint import CraftaxCheckpoint
from ... import provider_auth
from ..pricing import (
    build_shoal_model_catalog_json,
    estimate_agent_cost_usd,
    estimate_sandbox_cost_usd,
    inject_shoal_codex_config,
    is_morph_model,
    is_shoal_model,
    resolve_sandbox_provider_env,
    resolve_shoal_api_key,
    resolve_shoal_base_url,
    resolve_shoal_session_id,
    validate_allowed_model,
)
from .base import (
    SandboxBackend,
    SandboxCleanupError,
    SandboxExecutionResult,
    SandboxStatus,
    SandboxUsage,
    usd_to_micros,
)
from .boat_sb import parse_codex_jsonl_tokens
from .inference import (
    codex_auth_bytes,
    codex_catalog_rejected,
    is_chatgpt_model,
    morph_codex_config,
    reflection_models_json,
    reflection_script,
)
from .live_progress import _extract_codex_hypothesis_summary, start_codex_progress_poller
from .local_verifier_capacity import local_verifier_slot
from ..run_logs import start_agent_log_mirror
from .placement import SandboxPlacement, resolve_sandbox_placement
from .research_mailbox import ResearchHooks, ResearchMailbox
from .slot_mcp_config import SLOT_BRIEF_FILENAME, read_slot_mcp_env

__all__ = [
    "PooledContainerSandbox",
    "_ManagedSandbox",
    "_extract_codex_hypothesis_summary",
    "_safe_slug",
]

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9._-]+")


_LOGGER = logging.getLogger(__name__)
_VERIFIER_STAGES = frozenset({"setup", "build", "scoring"})


class _VerifierSetupError(RuntimeError):
    def __init__(self, detail: str, *, timed_out: bool = False) -> None:
        super().__init__(detail)
        self.timed_out = timed_out


def _safe_slug(raw: str) -> str:
    return _SAFE_TAG_RE.sub("_", raw).strip("_") or "actor"


@dataclass
class _ManagedSandbox:
    """One live pooled container handle with RW phase gate (`codex_active` vs `verify_active`)."""

    sandbox: Any
    object_id: str
    slot_index: int
    created_at: float
    active_actors: int = 0
    actors_served: int = 0
    terminated: bool = False
    codex_active: int = 0
    verify_active: int = 0
    phase_cond: threading.Condition = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.phase_cond is None:
            self.phase_cond = threading.Condition()


def _parse_codex_turn_tps_samples(sessions_dir: Path) -> list[float]:
    """Compute per-turn decode tokens/sec samples from Codex session JSONL timestamps."""
    combined = sessions_dir / "combined.jsonl"
    if not combined.is_file():
        return []
    samples: list[float] = []
    turn_start_ts: Optional[float] = None
    pending_turn_dt: Optional[float] = None
    last_tot_out: int = 0
    try:
        for raw_line in combined.read_text(encoding="utf-8", errors="replace").splitlines():
            s = raw_line.strip()
            if not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            raw_ts = obj.get("timestamp")
            if not isinstance(raw_ts, str):
                continue
            try:
                ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            ev_type = obj.get("type")
            payload = obj.get("payload")
            if not isinstance(payload, dict):
                continue
            pt = payload.get("type")
            if ev_type == "response_item":
                if pt == "function_call_output" or (pt == "message" and payload.get("role") in ("user", "developer")):
                    turn_start_ts = ts
                elif turn_start_ts is not None and (
                    (pt == "message" and payload.get("role") == "assistant")
                    or pt in ("reasoning", "function_call")
                ):
                    dt = ts - turn_start_ts
                    if 0.1 <= dt <= 300.0:
                        pending_turn_dt = dt
                continue
            if ev_type == "event_msg" and pt == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                tot = info.get("total_token_usage")
                tot_out = tot.get("output_tokens") if isinstance(tot, dict) else None
                if not isinstance(tot_out, int) or isinstance(tot_out, bool):
                    continue
                delta_out = tot_out - last_tot_out
                if delta_out <= 0:
                    continue
                last_tot_out = tot_out
                if pending_turn_dt is not None and pending_turn_dt >= 0.1:
                    tps = delta_out / pending_turn_dt
                    if 0.5 <= tps <= 2000.0:
                        samples.append(round(tps, 1))
                    pending_turn_dt = None
    except OSError:
        return []
    return samples


class PooledContainerSandbox(SandboxBackend):
    """Task-scoped container pool supporting `isolated`, `batch`, and `shared` placement."""

    provider: str = "container"

    def __init__(
        self,
        *,
        run_id: str,
        label_slug: str = "task",
        task_source_dir: Optional[Path] = None,
        workers: int = 1,
        placement: Optional[SandboxPlacement] = None,
        max_wall_seconds: float = 1200.0,
        emit_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.run_id = run_id
        self.label_slug = label_slug
        self.task_source_dir = task_source_dir.resolve() if task_source_dir is not None else None
        self.workers = max(1, int(workers))
        self.placement = placement or resolve_sandbox_placement(workers=self.workers)
        self.placement.validate()
        self.max_wall_seconds = max(180.0, float(max_wall_seconds))
        self._emit = emit_fn or (lambda _msg: None)

        self._lock = threading.Lock()
        self._all_sandboxes: list[_ManagedSandbox] = []
        self._idle_workers: deque[_ManagedSandbox] = deque()
        self._shared_pool: list[_ManagedSandbox] = []
        self._next_slot_idx = 0
        self._sandbox_seconds: float = 0.0
        self._estimated_compute_usd: Optional[float] = None
        self._compute_cost_unmeasured: bool = False
        self._llm_cost_usd_sum: Optional[float] = None
        self.sandboxes_created: int = 0
        self.actors_executed: int = 0

    def _pool_target_size(self) -> int:
        if self.placement.topology == "shared":
            return 1
        if self.placement.topology == "batch":
            return max(1, int(math.ceil(self.workers / max(1, self.placement.batch_size))))
        return self.workers

    def _provider_errors(self) -> tuple[type[BaseException], ...]:
        return (OSError, RuntimeError, TimeoutError, ValueError)

    def _resolve_dockerfile(self, bundle_dir: Optional[Path]) -> tuple[Path, Path]:
        src = self.task_source_dir or bundle_dir
        if src is not None:
            cand = src / "environment" / "Dockerfile"
            if cand.is_file():
                return cand, src / "environment"
            if (src / "Dockerfile").is_file():
                return src / "Dockerfile", src
        raise FileNotFoundError(
            f"{self.provider} task Dockerfile not found under {src} (expected environment/Dockerfile or Dockerfile)"
        )

    @abstractmethod
    def _ensure_image(self, bundle_dir: Optional[Path] = None) -> None:
        """Ensure provider image or snapshot is built/resolved before creating sandboxes."""

    @abstractmethod
    def _create_raw_sandbox(self, *, lifetime_seconds: int) -> tuple[Any, str]:
        """Provision one concrete sandbox and return `(handle, object_id)`."""

    @abstractmethod
    def _terminate_raw_sandbox(self, handle: Any, object_id: str) -> None:
        """Terminate one concrete sandbox handle."""

    @abstractmethod
    def _write_remote_bytes(self, handle: Any, remote_path: str, data: bytes) -> None:
        """Write bytes to `remote_path` inside `handle`."""

    @abstractmethod
    def _read_remote_bytes(self, handle: Any, remote_path: str) -> Optional[bytes]:
        """Read bytes from `remote_path` inside `handle`, returning `None` if absent."""

    @abstractmethod
    def _exec_bash(
        self,
        handle: Any,
        script: str,
        *,
        workdir: str = "/workspace",
        timeout: int = 300,
        env: Optional[dict[str, str]] = None,
    ) -> tuple[int, str, str]:
        """Execute bash script inside `handle` and return `(exit_code, stdout, stderr)`."""

    def _compute_cost_usd(self, wall_s: float) -> Optional[float]:
        return estimate_sandbox_cost_usd(
            provider=self.provider,
            wall_seconds=wall_s,
            cpus=self.placement.cpus,
            memory_gib=self.placement.memory_mb / 1024.0,
        )

    def _record_compute_cost(self, wall_s: float) -> Optional[float]:
        est = self._compute_cost_usd(wall_s)
        with self._lock:
            self._sandbox_seconds += wall_s
            if est is None:
                self._compute_cost_unmeasured = True
            else:
                self._estimated_compute_usd = round((self._estimated_compute_usd or 0.0) + est, 6)
        return est

    def _extra_metadata(self, entry: _ManagedSandbox) -> dict[str, Any]:
        del entry
        return {}

    def provision(self) -> None:
        self._emit(
            f"  [{self.provider}] preparing {self.placement.describe(self.provider)} controller "
            f"(pool_target={self._pool_target_size()})"
        )
        if self.task_source_dir is None:
            return
        self._ensure_image(self.task_source_dir)
        if self.placement.topology in ("batch", "shared"):
            target = self._pool_target_size()
            lifetime = min(7200, int(self.max_wall_seconds) + 600)
            with ThreadPoolExecutor(max_workers=min(32, target)) as pool:
                created = list(pool.map(lambda _: self._create_sandbox(lifetime_seconds=lifetime), range(target)))
            with self._lock:
                self._shared_pool.extend(created)

    def _create_sandbox(self, *, lifetime_seconds: int) -> _ManagedSandbox:
        t0 = time.monotonic()
        sb, oid = self._create_raw_sandbox(lifetime_seconds=lifetime_seconds)
        with self._lock:
            idx = self._next_slot_idx
            self._next_slot_idx += 1
            entry = _ManagedSandbox(
                sandbox=sb,
                object_id=oid,
                slot_index=idx,
                created_at=t0,
            )
            self._all_sandboxes.append(entry)
            self.sandboxes_created += 1
        return entry

    def _acquire_sandbox(self, *, agent_timeout_sec: int, bundle_dir: Path) -> tuple[_ManagedSandbox, bool]:
        self._ensure_image(bundle_dir)
        if self.placement.topology == "isolated" and self.placement.lease_scope == "actor":
            entry = self._create_sandbox(lifetime_seconds=agent_timeout_sec + 420)
            with self._lock:
                entry.active_actors += 1
            return entry, True

        if self.placement.topology == "isolated":
            with self._lock:
                if self._idle_workers:
                    entry = self._idle_workers.popleft()
                    entry.active_actors += 1
                    return entry, False
            entry = self._create_sandbox(lifetime_seconds=min(7200, int(self.max_wall_seconds) + 600))
            with self._lock:
                entry.active_actors += 1
            return entry, False

        target = self._pool_target_size()
        with self._lock:
            if len(self._shared_pool) >= target:
                entry = min(self._shared_pool, key=lambda e: (e.active_actors, e.actors_served, e.slot_index))
                entry.active_actors += 1
                return entry, False
        entry = self._create_sandbox(lifetime_seconds=min(7200, int(self.max_wall_seconds) + 600))
        with self._lock:
            self._shared_pool.append(entry)
            entry.active_actors += 1
        return entry, False

    def _release_sandbox(self, entry: _ManagedSandbox, *, terminate_now: bool) -> None:
        with self._lock:
            entry.active_actors = max(0, entry.active_actors - 1)
            entry.actors_served += 1
            self.actors_executed += 1
        if terminate_now:
            self._terminate_entry(entry)
        elif self.placement.topology == "isolated":
            with self._lock:
                if not entry.terminated:
                    self._idle_workers.append(entry)

    def _terminate_entry(self, entry: _ManagedSandbox) -> None:
        try:
            self._terminate_raw_sandbox(entry.sandbox, entry.object_id)
        except self._provider_errors() as exc:
            raise SandboxCleanupError(
                f"{self.provider} could not confirm removal of sandbox {entry.object_id}"
            ) from exc
        with self._lock:
            entry.terminated = True

    def _upload_submission(self, sb: Any, bundle_dir: Path, workspace: str) -> None:
        submission = bundle_dir / "submission"
        for path in sorted(p for p in submission.rglob("*") if p.is_file()):
            relative = path.relative_to(submission).as_posix()
            self._write_remote_bytes(sb, f"{workspace}/submission/{relative}", path.read_bytes())

    @staticmethod
    def _summary_episode_count(local_verifier_dir: Path) -> Optional[int]:
        summary_path = local_verifier_dir / "summary.json"
        if not summary_path.is_file():
            return None
        try:
            doc = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return None
        if not isinstance(doc, dict):
            return None
        raw = doc.get("episodes")
        if raw is None:
            raw = doc.get("total_episodes")
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
        return None

    @staticmethod
    def _emit_eval_progress(
        on_progress: Optional[Callable[[dict[str, Any]], None]],
        *,
        evaluation_id: str,
        phase: str,
        label: str,
        split: str = "sealed",
        slot_tag: Optional[str] = None,
        completed_episodes: Optional[int] = None,
        total_episodes: Optional[int] = None,
        elapsed_seconds: Optional[float] = None,
    ) -> None:
        if on_progress is None:
            return
        prog = EvaluationProgress.parse(
            {
                "evaluation_id": evaluation_id,
                "phase": phase,
                "split": split,
                "label": label,
                "slot_tag": slot_tag,
                "completed_episodes": completed_episodes,
                "total_episodes": total_episodes,
                "elapsed_seconds": elapsed_seconds,
                "updated_at_ms": int(time.time() * 1000),
            }
        )
        if prog is None:
            return
        try:
            on_progress({"evaluation_progress": prog.to_payload()})
        except Exception:
            pass

    def _run_verifier(
        self, sb: Any, tests: Path, workspace: str, logs: str, verifier_dir: str, *,
        timeout: int, shared: bool = False, remaining_wall: Callable[[], float] | None = None,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        evaluation_id: Optional[str] = None,
        label: str = "Evaluation",
        split: str = "sealed",
        slot_tag: Optional[str] = None,
    ) -> int:
        q_vd = shlex.quote(verifier_dir)
        try:
            rc, _, err = self._exec_bash(sb, f"rm -rf {q_vd} && mkdir -p {q_vd}", workdir="/", timeout=30)
            if rc:
                raise _VerifierSetupError(f"Could not prepare verifier directory: {err[-160:]}")
            for path in sorted(tests.iterdir()):
                if path.is_file():
                    self._write_remote_bytes(sb, f"{verifier_dir}/{path.name}", path.read_bytes())
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            raise _VerifierSetupError("Timed out uploading verifier files", timed_out=True) from exc
        except _VerifierSetupError:
            raise
        except self._provider_errors() + (subprocess.SubprocessError,) as exc:
            raise _VerifierSetupError(f"Could not upload verifier files ({type(exc).__name__})") from exc
        lock = "flock /tmp/cargo_build.lock " if shared else ""
        timer = ""
        if remaining_wall is not None:
            timeout = min(timeout, int(remaining_wall()) - 10)
            if timeout < 5:
                raise _VerifierSetupError("Run deadline reached before verifier could start", timed_out=True)
            timer = f"timeout --signal=TERM --kill-after=3 {timeout - 3} "
        command = (
            "set -uo pipefail\n"
            f"HARBOR_LOG_DIR={shlex.quote(logs)}/verifier {timer}{lock}bash {q_vd}/test.sh "
            f"> {shlex.quote(logs)}/verifier/test_stdout.txt 2>&1\n"
            "verifier_rc=$?\n"
            f"rm -rf {q_vd}\n"
            'exit "$verifier_rc"\n'
        )
        with self._watch_evaluation(
            sb, f"{logs}/verifier/progress.json", evaluation_id=evaluation_id, label=label, split=split,
            phase="sealed_verification", slot_tag=slot_tag, on_progress=on_progress,
        ):
            rc, _, _ = self._exec_bash(sb, command, workdir=workspace, timeout=timeout)
        return rc

    def _verifier_stage(self, sb: Any, logs: str, error: str = "") -> str:
        # The task script's marker distinguishes a compiler timeout from a rollout timeout.
        try:
            rc, output, _ = self._exec_bash(
                sb, f"cat {shlex.quote(f'{logs}/verifier/verifier_stage.txt')}", workdir="/", timeout=2,
            )
        except self._provider_errors() + (subprocess.SubprocessError,):
            rc, output = 1, ""
        stage = output.strip()
        if rc == 0 and stage in _VERIFIER_STAGES:
            return stage
        if "failed to compile" in error:
            return "build"
        return "execution"

    def _verifier_capacity(
        self, *, finalist: bool, started: float, timeout: int,
        stop_event: threading.Event | None, remaining_wall: Callable[[], float] | None,
        minimum_wall: int = 15,
    ) -> AbstractContextManager[bool]:
        if self.provider != "docker":
            return nullcontext(not (stop_event is not None and stop_event.is_set()))

        def should_stop() -> bool:
            return (
                (stop_event is not None and stop_event.is_set())
                or time.monotonic() - started >= timeout
                or (remaining_wall is not None and remaining_wall() < minimum_wall)
            )

        return local_verifier_slot(finalist=finalist, should_stop=should_stop)

    @contextmanager
    def _watch_evaluation(
        self, sb: Any, path: str, *, evaluation_id: str | None, label: str, split: str, phase: str,
        slot_tag: str | None, on_progress: Callable[[dict[str, Any]], None] | None,
    ):
        if on_progress is None or not evaluation_id:
            yield
            return
        stop = threading.Event()
        started = time.monotonic()

        def watch() -> None:
            last_count: tuple[int | None, int | None] | None = None
            while not stop.wait(0.5):
                try:
                    blob = self._read_remote_bytes(sb, path)
                    if not blob:
                        continue
                    progress = parse_verifier_progress_json(
                        blob.decode("utf-8", errors="replace"), evaluation_id=evaluation_id,
                        label=label, split=split, default_phase=phase, slot_tag=slot_tag,
                        elapsed_seconds=time.monotonic() - started,
                    )
                    if progress is not None:
                        count = progress.completed_episodes, progress.total_episodes
                        if count != last_count:
                            last_count = count
                            on_progress({"evaluation_progress": progress.to_payload()})
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                    continue

        thread = threading.Thread(target=watch, name=f"evaluation-{evaluation_id[:24]}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=3.0)

    @staticmethod
    def _verifier_result(local_verifier_dir: Path, verifier_rc: int | None) -> tuple[float | None, str | None]:
        score: Optional[float] = None
        verifier_error = None
        error_path = local_verifier_dir / "error.txt"
        if error_path.is_file():
            verifier_error = error_path.read_text(encoding="utf-8", errors="replace").strip()[:600] or None
        if verifier_error is None and verifier_rc not in (None, 0):
            verifier_error = f"Verifier exited with code {verifier_rc}"
        reward_txt = local_verifier_dir / "reward.txt"
        if verifier_rc == 0 and verifier_error is None and reward_txt.is_file():
            try:
                val = float(reward_txt.read_text(encoding="utf-8").strip())
                if math.isfinite(val):
                    score = max(0.0, min(1.0, val))
            except (OSError, ValueError):
                score = None
        if verifier_rc == 0 and score is None and verifier_error is None:
            verifier_error = "Verifier did not produce a finite reward"

        return score, verifier_error

    def _public_diagnostics(
        self, sb: Any, *, policy: bytes, research: ResearchHooks, evaluation_id: str,
        attempt: str, baseline: bool, timeout: int, on_progress: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        if timeout < 10:
            return
        started = time.monotonic()
        phase = partial(
            self._emit_eval_progress, on_progress, evaluation_id=evaluation_id,
            label="Public diagnostics", split="public", slot_tag=attempt, total_episodes=100,
        )
        phase(phase="public_eval", completed_episodes=0, elapsed_seconds=0)
        local = research.board.path.parent / "public-research" / evaluation_id
        remote = "/tmp/hillclimb-public-diagnostics"
        try:
            with self._watch_evaluation(
                sb, f"{remote}/progress.json", evaluation_id=evaluation_id, label="Public diagnostics",
                split="public", phase="public_eval", slot_tag=attempt, on_progress=on_progress,
            ):
                code, _, _ = self._exec_bash(
                    sb,
                    f"set -e; mkdir -p {remote}; "
                    f"/opt/build_runner.sh /workspace/submission/policy.rs {remote}/runner >{remote}/build.log 2>&1; "
                    f"{remote}/runner --suite /opt/agent-files/public_suite.json --jobs 4 --out {remote} >/dev/null",
                    workdir="/", timeout=timeout,
                )
            report_bytes = self._read_remote_bytes(sb, f"{remote}/summary.json") if code == 0 else None
            if report_bytes is None or len(report_bytes) > 262144:
                phase(phase="failed", elapsed_seconds=time.monotonic() - started)
                return
            report = json.loads(report_bytes)
            if not isinstance(report, dict) or report.get("episodes") != 100:
                phase(phase="failed", elapsed_seconds=time.monotonic() - started)
                return
            local.mkdir(parents=True, exist_ok=True)
            (local / "summary.json").write_bytes(report_bytes)
            research.board.measure_public(
                attempt=attempt, candidate=hashlib.sha256(policy).hexdigest(), evaluation_id=evaluation_id,
                evidence=f"public-research/{evaluation_id}/summary.json", report=report, baseline=baseline,
            )
            research.changed()
            phase(phase="settled", completed_episodes=100, elapsed_seconds=time.monotonic() - started)
        except (TimeoutError, subprocess.TimeoutExpired):
            phase(phase="timed_out", elapsed_seconds=time.monotonic() - started)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            _LOGGER.warning("Public research diagnostic failed for %s", attempt, exc_info=True)
            phase(phase="failed", elapsed_seconds=time.monotonic() - started)

    def verify_baseline(
        self, *, bundle_dir: Path, work_dir: Path, timeout: int, stop_event: threading.Event | None,
        checkpoint_policy: bytes | None = None,
        remaining_wall: Callable[[], float] | None = None,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        evaluation_id: Optional[str] = None,
        slot_tag: Optional[str] = None,
        research: ResearchHooks | None = None,
        public_diagnostics_budget: Callable[[float], int] | None = None,
        minimum_wall_for_admission: int = 15,
    ) -> SandboxExecutionResult:
        """Measure the seed or a checkpoint in a credential-free sandbox."""
        started = time.monotonic()
        label = "Baseline" if checkpoint_policy is None else "Checkpoint"
        eval_id = evaluation_id or ("eval-baseline-sealed" if checkpoint_policy is None else f"eval-{slot_tag or 'checkpoint'}-sealed")
        effective_slot = slot_tag or ("seed" if checkpoint_policy is None else None)
        self._emit_eval_progress(
            on_progress,
            evaluation_id=eval_id,
            phase="preparing_policy",
            label=label,
            split="sealed",
            slot_tag=effective_slot,
            elapsed_seconds=0.0,
        )
        provider_errors = self._provider_errors() + (subprocess.SubprocessError,)

        sandbox_created = False

        def failure(
            stage: str, detail: str, *, timed_out: bool = False, not_started: bool = False,
        ) -> SandboxExecutionResult:
            elapsed = time.monotonic() - started
            est = 0.0 if (not_started or not sandbox_created) else self._record_compute_cost(elapsed)
            self._emit_eval_progress(
                on_progress,
                evaluation_id=eval_id,
                phase="timed_out" if timed_out else "failed",
                label=label,
                split="sealed",
                slot_tag=effective_slot,
                elapsed_seconds=elapsed,
            )
            return SandboxExecutionResult(
                SandboxStatus.TIMED_OUT if timed_out else SandboxStatus.FAILED,
                124 if timed_out else None, None, None, elapsed,
                compute_cost_micros=usd_to_micros(est),
                compute_cost_usd=est,
                diagnostics=(f"{label} verifier {stage}: {detail}",),
                metadata={
                    "verifier_failure_stage": stage,
                    "verification_not_started": not_started,
                    "sandbox_provider": self.placement.describe(self.provider),
                },
            )

        with ExitStack() as stack:
            try:
                admitted = stack.enter_context(self._verifier_capacity(
                    finalist=checkpoint_policy is not None, started=started, timeout=timeout,
                    stop_event=stop_event, remaining_wall=remaining_wall, minimum_wall=minimum_wall_for_admission,
                ))
            except provider_errors as exc:
                return failure("admission", f"could not acquire local capacity ({type(exc).__name__})")
            if not admitted:
                detail = ("run stopped before verification" if stop_event is not None and stop_event.is_set()
                          else "local capacity was unavailable within the run's verification window")
                return failure("admission", detail, timed_out=True, not_started=True)

            verifier_started = time.monotonic()
            workspace = "/workspace"
            logs = "/tmp/logs-seed"
            local = work_dir / f"{self.provider}_trial" / "verifier"
            step = "image preparation"
            try:
                self._ensure_image(bundle_dir)
                if stop_event is not None and stop_event.is_set():
                    return failure("setup", "run stopped before sandbox startup", timed_out=True, not_started=True)
                step = "sandbox startup"
                entry = self._create_sandbox(lifetime_seconds=timeout + 120)
                sandbox_created = True
                stack.callback(self._terminate_entry, entry)
                sb = entry.sandbox
                step = "workspace preparation"
                local.mkdir(parents=True, exist_ok=True)
                rc, _, _ = self._exec_bash(
                    sb, f"rm -rf /workspace/submission {logs} && mkdir -p /workspace/submission {logs}/verifier",
                    workdir="/", timeout=30,
                )
                if rc:
                    return failure("setup", f"workspace preparation exited with code {rc}")
                step = "policy upload"
                if checkpoint_policy is None:
                    self._upload_submission(sb, bundle_dir, workspace)
                else:
                    self._write_remote_bytes(sb, f"{workspace}/submission/policy.rs", checkpoint_policy)
            except SandboxCleanupError:
                raise
            except (TimeoutError, subprocess.TimeoutExpired):
                return failure("setup", f"{step} timed out", timed_out=True)
            except provider_errors as exc:
                return failure("setup", f"{step} failed ({type(exc).__name__})")

            if remaining_wall is not None:
                timeout = min(timeout, int(remaining_wall()) - 10)
            if timeout < 1 or (stop_event is not None and stop_event.is_set()):
                return failure("setup", "run stopped before verifier execution", timed_out=True)
            self._emit_eval_progress(
                on_progress,
                evaluation_id=eval_id,
                phase="sealed_verification",
                label=label,
                split="sealed",
                slot_tag=effective_slot,
                elapsed_seconds=time.monotonic() - started,
            )
            try:
                rc = self._run_verifier(
                    sb, bundle_dir / "tests", workspace, logs, "/tmp/verifier-seed", timeout=timeout,
                    remaining_wall=remaining_wall,
                    on_progress=on_progress,
                    evaluation_id=eval_id,
                    label=label,
                    split="sealed",
                    slot_tag=effective_slot,
                )
            except _VerifierSetupError as exc:
                return failure("setup", str(exc), timed_out=exc.timed_out)
            except (subprocess.TimeoutExpired, TimeoutError):
                rc = 124
            except provider_errors as exc:
                return failure(self._verifier_stage(sb, logs), f"failed ({type(exc).__name__})")
            if rc == 124:
                return failure(self._verifier_stage(sb, logs), f"exceeded its {timeout}s timeout", timed_out=True)
            for name in ("reward.txt", "error.txt", "summary.json", "build.log", "stderr.txt", "test_stdout.txt"):
                try:
                    path = local / name
                    blob = self._read_remote_bytes(sb, f"{logs}/verifier/{name}")
                    if blob is None:
                        path.unlink(missing_ok=True)
                    else:
                        path.write_bytes(blob)
                except provider_errors as exc:
                    if name in {"reward.txt", "error.txt"}:
                        return failure("result", f"could not collect {name} ({type(exc).__name__})")
                    _LOGGER.warning("Could not collect verifier %s for %s", name, effective_slot, exc_info=True)
            score, error = self._verifier_result(local, rc)
            if score is None:
                detail = error or "verifier did not produce a score"
                return failure(self._verifier_stage(sb, logs, detail), detail)
            finished = time.monotonic()
            elapsed = finished - started
            sealed_wall_seconds = finished - verifier_started
            ep_count = self._summary_episode_count(local)
            self._emit_eval_progress(
                on_progress,
                evaluation_id=eval_id,
                phase="settled",
                label=label,
                split="sealed",
                slot_tag=effective_slot,
                completed_episodes=ep_count,
                total_episodes=ep_count,
                elapsed_seconds=elapsed,
            )
            if research is not None and self.placement.topology == "isolated":
                public_timeout = min(60, int(remaining_wall()) - 12) if remaining_wall is not None else 60
                if public_diagnostics_budget is not None:
                    public_timeout = min(public_timeout, public_diagnostics_budget(sealed_wall_seconds))
                if public_timeout >= 10:
                    try:
                        candidate = checkpoint_policy or self._read_remote_bytes(sb, "/workspace/submission/policy.rs")
                        if candidate is not None:
                            self._public_diagnostics(
                                sb, policy=candidate, research=research, evaluation_id=eval_id + "-public",
                                attempt=effective_slot or "seed", baseline=checkpoint_policy is None, timeout=public_timeout,
                                on_progress=on_progress,
                            )
                    except provider_errors:
                        _LOGGER.warning("Could not run public diagnostics for %s", effective_slot, exc_info=True)
            est = self._record_compute_cost(elapsed)
            return SandboxExecutionResult(
                SandboxStatus.COMPLETED, rc, score, score * 100.0, elapsed,
                compute_cost_micros=usd_to_micros(est),
                compute_cost_usd=est,
                metadata={
                    "sealed_wall_seconds": sealed_wall_seconds,
                    "sandbox_provider": self.placement.describe(self.provider),
                },
            )

    def execute_bundle(
        self,
        *,
        tag: str,
        bundle_dir: Path,
        work_dir: Path,
        model: str,
        reasoning_effort: str,
        agent_timeout_sec: int,
        verifier_network_disabled: bool = True,
        fork_session_id: Optional[str] = None,
        fork_session_jsonl: Optional[str] = None,
        resume_prompt: Optional[str] = None,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
        admit_dispatch: Optional[Callable[[], AbstractContextManager[bool]]] = None,
        remaining_wall: Callable[[], float] | None = None,
        verification_reserve_seconds: int = CRAFTAX_VERIFICATION_RESERVE,
        checkpoint_only: bool = False,
        drain_notice: Callable[[], int | None] | None = None,
        research: ResearchHooks | None = None,
    ) -> SandboxExecutionResult:
        del verifier_network_disabled
        selected_model = validate_allowed_model(model)
        work_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()

        safe_tag = _safe_slug(tag)
        is_shared = self.placement.topology in ("batch", "shared")
        actor_ws = f"/work/{safe_tag}" if is_shared else "/workspace"
        codex_home = f"/root/.codex-{safe_tag}"
        logs_dir = f"/tmp/logs-{safe_tag}"
        verifier_dir_remote = f"/tmp/verifier-{safe_tag}"
        instr_remote = f"/tmp/instruction-{safe_tag}.md"

        instr_path = bundle_dir / "instruction.md"
        instr_text = instr_path.read_text(encoding="utf-8") if instr_path.is_file() else ""
        if is_shared:
            instr_text = instr_text.replace("/workspace", actor_ws)

        codex_env = dict(resolve_sandbox_provider_env(self.provider, work_dir=work_dir))
        codex_env.update(read_slot_mcp_env(bundle_dir))
        codex_env.pop("OPENAI_API_KEY", None)
        codex_env["CODEX_HOME"] = codex_home
        model_arg = selected_model.split("/", 1)[1] if "/" in selected_model else selected_model
        is_morph = is_morph_model(selected_model)
        is_reflection = selected_model.lower().startswith("reflection/")
        is_chatgpt = is_chatgpt_model(selected_model)
        auth_bytes = codex_auth_bytes(selected_model) if is_chatgpt else None
        is_shoal = is_shoal_model(selected_model)
        shoal_session_id: Optional[str] = None
        if is_morph:
            credential = provider_auth.resolve_provider_credential("morph")
            if credential is None:
                raise RuntimeError(f"MORPH_API_KEY is required for model {selected_model!r}")
            codex_env["MORPH_API_KEY"] = credential.key
            morph_base_env = os.environ.get("MORPH_BASE_URL", "").strip()
            if morph_base_env:
                codex_env["MORPH_BASE_URL"] = morph_base_env
        elif is_reflection:
            credential = provider_auth.resolve_provider_credential("reflection")
            if credential is None:
                raise RuntimeError(f"REFLECTION_API_KEY is required for model {selected_model!r}")
            codex_env["REFLECTION_API_KEY"] = credential.key
            model_arg, models_json = reflection_models_json(selected_model)
        elif is_shoal:
            shoal_key = resolve_shoal_api_key(os.environ)
            if not shoal_key:
                raise RuntimeError(
                    f"SHOAL_API_KEY (or SYNTH_API_KEY) is required in environment for model {selected_model!r}"
                )
            shoal_base = resolve_shoal_base_url()
            shoal_session_id = resolve_shoal_session_id(fallback=f"{self.run_id}:{safe_tag}")
            codex_env["SHOAL_API_KEY"] = shoal_key
            codex_env["SHOAL_BASE_URL"] = shoal_base
            if shoal_session_id:
                codex_env["SHOAL_SESSION_ID"] = shoal_session_id
            if self.run_id:
                codex_env["SHOAL_RUN_ID"] = self.run_id

        entry, terminate_now = self._acquire_sandbox(agent_timeout_sec=agent_timeout_sec, bundle_dir=bundle_dir)
        sb = entry.sandbox
        local_agent_dir = work_dir / f"{self.provider}_trial" / "agent"
        local_verifier_dir = work_dir / f"{self.provider}_trial" / "verifier"
        local_agent_dir.mkdir(parents=True, exist_ok=True)
        local_verifier_dir.mkdir(parents=True, exist_ok=True)

        codex_rc: int | None = None
        verifier_rc: int | None = None
        verifier_failure_detail: str | None = None
        verifier_failure_stage: str | None = None
        fallback_verifier_started: float | None = None
        checkpoint_result: SandboxExecutionResult | None = None
        handoff: CandidateHandoff | None = None

        def emit_handoff(record: CandidateHandoff) -> None:
            if on_progress is not None:
                on_progress({"candidate_handoff": record.to_payload()})

        is_seed = tag == "seed"
        checkpoint = CraftaxCheckpoint(
            archive=work_dir.parent.parent / "public-candidates" / tag,
            slot_tag=tag,
            attempts_path=f"{actor_ws}/attempts",
            exec_fn=lambda command: self._exec_bash(sb, command, workdir="/", timeout=5),
            on_saved=emit_handoff,
        ) if remaining_wall is not None and not is_seed else None

        def report_drain(requested_at_ms: int, stage: str) -> None:
            if on_progress is not None:
                on_progress({"drain_status": {"requested_at_ms": requested_at_ms, "stage": stage}})

        actor_drain = ActorDrain(
            directory=f"{logs_dir}/agent",
            notice=drain_notice,
            execute=lambda command: self._exec_bash(sb, command, workdir="/", timeout=2),
            report=report_drain,
        ) if drain_notice is not None else None

        def publish_sandbox_phase(phase: str) -> None:
            if on_progress is not None:
                try:
                    on_progress({
                        "slot_tag": tag, "model": selected_model, "sandbox_id": entry.object_id,
                        "sandbox_backend": self.provider, "sandbox_phase": phase,
                    })
                except Exception:
                    # Telemetry must not abort a sandbox that is ready to execute.
                    pass

        dispatch = ExitStack()
        mailbox = ResearchMailbox(
            research.board, tag, f"{logs_dir}/agent/research",
            lambda command: self._exec_bash(sb, command, workdir="/", timeout=4),
            lambda path, data: self._write_remote_bytes(sb, path, data),
            research.changed, trial_workspace=actor_ws if checkpoint is not None else None,
        ) if research is not None and not is_seed else None

        try:
            publish_sandbox_phase("preparing")
            q_ws = shlex.quote(actor_ws)
            q_ch = shlex.quote(codex_home)
            q_lg = shlex.quote(logs_dir)
            setup_cmd = (
                "set -euo pipefail\n"
                f"rm -rf {q_ws} {q_ch} {q_lg}\n"
                f"mkdir -p {q_ws}/submission {q_ws}/attempts {q_lg}/agent {q_lg}/verifier\n"
                f"install -d -m 0700 {q_ch}\n"
                f"if [ -d /opt/agent-files ]; then cp -a /opt/agent-files/. {q_ws}/; fi\n"
            )
            rc, out, err = self._exec_bash(sb, setup_cmd, workdir="/", timeout=90)
            if rc != 0:
                raise RuntimeError(f"{self.provider} workspace setup failed (rc={rc}): {(err or out)[-600:]}")

            codex_cfg_text = ""
            for candidate_cfg in (bundle_dir / "config.toml", bundle_dir / "codex.toml"):
                if candidate_cfg.is_file():
                    codex_cfg_text = candidate_cfg.read_text(encoding="utf-8")
                    break
            if is_morph:
                codex_cfg_text = morph_codex_config(codex_cfg_text)
            elif is_reflection:
                self._write_remote_bytes(sb, f"{codex_home}/models.json", models_json)
            elif auth_bytes is not None:
                self._write_remote_bytes(sb, f"{codex_home}/auth.json", auth_bytes)
            elif is_shoal:
                catalog_remote = f"{codex_home}/shoal_models.json"
                catalog_json = build_shoal_model_catalog_json((selected_model,))
                self._write_remote_bytes(sb, catalog_remote, catalog_json.encode("utf-8"))
                codex_cfg_text = inject_shoal_codex_config(
                    codex_cfg_text,
                    model=selected_model,
                    base_url=codex_env.get("SHOAL_BASE_URL"),
                    session_id=shoal_session_id,
                    run_id=self.run_id,
                    model_catalog_path=catalog_remote,
                )
            if mailbox is not None:
                codex_cfg_text += (
                    "\n[mcp_servers.hillclimb_research]\ncommand = \"python3\"\n"
                    f"args = {json.dumps([mailbox.client, '--mcp'])}\n"
                )
            if codex_cfg_text.strip():
                self._write_remote_bytes(sb, f"{codex_home}/config.toml", codex_cfg_text.encode("utf-8"))
            brief_file = bundle_dir / SLOT_BRIEF_FILENAME
            if brief_file.is_file():
                self._write_remote_bytes(sb, f"{actor_ws}/{SLOT_BRIEF_FILENAME}", brief_file.read_bytes())
            # Inject champion/seeded submission files from bundle_dir into actor workspace
            # so every refill worker builds directly on top of the live champion policy.
            self._upload_submission(sb, bundle_dir, actor_ws)

            use_resume = False
            resume_sid = (fork_session_id or "").strip()
            if resume_sid and fork_session_jsonl:
                src_jsonl = Path(fork_session_jsonl)
                if src_jsonl.is_file():
                    sess_remote_dir = f"{codex_home}/sessions/2026/01/01"
                    self._exec_bash(sb, f"mkdir -p {shlex.quote(sess_remote_dir)}", workdir="/", timeout=15)
                    sess_remote = f"{sess_remote_dir}/rollout-2026-01-01T00-00-00-{resume_sid}.jsonl"
                    self._write_remote_bytes(sb, sess_remote, src_jsonl.read_bytes())
                    use_resume = True

            effective_instr = (resume_prompt.strip() if (use_resume and resume_prompt and resume_prompt.strip()) else instr_text)
            if is_shared:
                effective_instr = effective_instr.replace("/workspace", actor_ws)
            if mailbox is not None:
                effective_instr += mailbox.instruction()
            self._write_remote_bytes(sb, instr_remote, effective_instr.encode("utf-8"))

            admitted = dispatch.enter_context(admit_dispatch()) if admit_dispatch is not None else True
            if not admitted or (stop_event is not None and stop_event.is_set()):
                wall_s = time.monotonic() - t0
                est = self._record_compute_cost(wall_s)
                return SandboxExecutionResult(
                    status=SandboxStatus.TIMED_OUT, exit_code=None, score=None, raw_score=None,
                    wall_seconds=wall_s, compute_cost_micros=usd_to_micros(est), compute_cost_usd=est,
                    diagnostics=("Run stopped before actor launch",),
                    metadata={"sandbox_provider": self.placement.describe(self.provider)},
                )
            with entry.phase_cond:
                while entry.verify_active > 0:
                    entry.phase_cond.wait()
                entry.codex_active += 1
            try:
                if stop_event is not None and stop_event.is_set():
                    wall_s = time.monotonic() - t0
                    est = self._record_compute_cost(wall_s)
                    return SandboxExecutionResult(
                        status=SandboxStatus.TIMED_OUT, exit_code=None, score=None, raw_score=None,
                        wall_seconds=wall_s, compute_cost_micros=usd_to_micros(est), compute_cost_usd=est,
                        diagnostics=("Run stopped while waiting to launch actor",),
                        metadata={"sandbox_provider": self.placement.describe(self.provider)},
                    )
                if remaining_wall is not None:
                    rem_wall = float(remaining_wall())
                    if is_seed:
                        if rem_wall <= 0:
                            wall_s = time.monotonic() - t0
                            est = self._record_compute_cost(wall_s)
                            return SandboxExecutionResult(
                                SandboxStatus.TIMED_OUT, None, None, None, wall_s,
                                compute_cost_micros=usd_to_micros(est), compute_cost_usd=est,
                                diagnostics=("Run wall deadline reached before seed actor launch",),
                                metadata={"sandbox_provider": self.placement.describe(self.provider)},
                            )
                        seed_reserve = int(min(30.0, max(0.0, rem_wall * 0.1)))
                        agent_timeout_sec = max(1, min(int(agent_timeout_sec), max(1, int(rem_wall) - seed_reserve)))
                    else:
                        reserve = CRAFTAX_SWARM_CLOSEOUT_SECONDS if checkpoint_only else verification_reserve_seconds
                        agent_timeout_sec = min(int(agent_timeout_sec), int(rem_wall) - reserve)
                        if agent_timeout_sec < CRAFTAX_MIN_ACTOR_SECONDS:
                            wall_s = time.monotonic() - t0
                            est = self._record_compute_cost(wall_s)
                            return SandboxExecutionResult(
                                SandboxStatus.TIMED_OUT, None, None, None, wall_s,
                                compute_cost_micros=usd_to_micros(est), compute_cost_usd=est,
                                diagnostics=("Remaining wall time is reserved for sealed verification",),
                                metadata={
                                    "wall_reserve_exhausted": True,
                                    "sandbox_provider": self.placement.describe(self.provider),
                                },
                            )
                    actor_deadline = int(time.time()) + agent_timeout_sec
                    warning_seconds = (
                        CRAFTAX_SWARM_DRAIN_SECONDS - CRAFTAX_SWARM_CLOSEOUT_SECONDS
                        if checkpoint_only else 10
                    )
                    next_phase = (
                        "run wall limit" if is_seed
                        else ("checkpoint closeout follows" if checkpoint_only else "sealed verification follows")
                    )
                    timer = (
                        "#!/usr/bin/env bash\n"
                        + (actor_drain.timer_preamble() if actor_drain is not None else "")
                        + (mailbox.timer_notice() if mailbox is not None else "")
                        + f"left=$(({actor_deadline} - $(date +%s)))\n"
                        "((left >= 0)) || left=0\n"
                        f'printf "actor time left: %dm%02ds ({next_phase})\\n" "$((left/60))" "$((left%60))"\n'
                        f'if ((left <= {warning_seconds})); then printf "%s\\n" "{FINISH_MESSAGE}"; fi\n'
                    )
                    self._write_remote_bytes(sb, f"{actor_ws}/time_left.sh", timer.encode("utf-8"))
                    task_timeout_note = ""
                    task_toml = bundle_dir / "task.toml"
                    if task_toml.is_file():
                        try:
                            import tomllib

                            parsed_toml = tomllib.loads(task_toml.read_text(encoding="utf-8"))
                            raw_task_timeout = (parsed_toml.get("agent") or {}).get("timeout_sec")
                            if (
                                isinstance(raw_task_timeout, (int, float))
                                and not isinstance(raw_task_timeout, bool)
                                and float(raw_task_timeout) > agent_timeout_sec
                            ):
                                task_timeout_note = (
                                    f" This effective remaining run wall budget ({agent_timeout_sec}s) overrides the "
                                    f"longer static task.toml agent.timeout_sec ({int(raw_task_timeout)}s)."
                                )
                        except (OSError, ValueError, TypeError):
                            pass
                    if not task_timeout_note:
                        task_timeout_note = (
                            f" This effective remaining run wall budget ({agent_timeout_sec}s) overrides any longer "
                            "static task.toml agent.timeout_sec."
                        )
                    if is_seed:
                        timing = (
                            f"\n\nEffective seed phase budget: at most {agent_timeout_sec} seconds "
                            f"(remaining run wall time: {int(rem_wall)}s).{task_timeout_note} "
                            "Run bash ./time_left.sh to check remaining time before starting another build or "
                            "public evaluation, and finish cleanly before the cutoff."
                        )
                    else:
                        timing = (
                            f"\n\nThe actor phase has at most {agent_timeout_sec} seconds after setup.{task_timeout_note} "
                            "Run bash ./time_left.sh for the remaining actor time. Each completed public evaluation "
                            "can become a checkpoint. Check the timer before starting another public evaluation. "
                            "When it asks you to finish, preserve your best completed evaluation and exit. Leave enough time "
                            "for your last public evaluation to finish before the actor cutoff."
                            + (" Checkpoints can enter sealed verification while you work." if checkpoint_only
                               else " Sealed verification follows.")
                        )
                    self._write_remote_bytes(sb, instr_remote, (effective_instr + timing).encode("utf-8"))
                if mailbox is not None and research is not None:
                    research.board.admit(
                        tag, research.role, agent_timeout_sec, research.starting_policy, lane=research.lane,
                    )
                    mailbox.prepare()
                process_file = f"{logs_dir}/agent/process_id"
                process_wait = (
                    f'echo "$!" > {shlex.quote(process_file)}\n'
                    'wait "$!"\n'
                )
                pg_prefix = 'PG_EXEC=""; if command -v setsid >/dev/null 2>&1; then PG_EXEC="setsid"; fi\n'
                codex_provider = " -c " + shlex.quote('model_provider="openai"') if is_chatgpt else ""
                if is_reflection:
                    raw_reflection = reflection_script(
                        model=model_arg, effort=reasoning_effort, timeout=int(agent_timeout_sec),
                        instruction=instr_remote, home=codex_home, logs=f"{logs_dir}/agent",
                        process_wait=process_wait,
                    )
                    if "$PG_EXEC" not in raw_reflection and "timeout --signal=TERM " in raw_reflection:
                        raw_reflection = raw_reflection.replace(
                            "timeout --signal=TERM ",
                            "$PG_EXEC timeout --signal=TERM ",
                            1,
                        )
                    codex_script = pg_prefix + raw_reflection
                elif use_resume:
                    codex_script = (
                        "set -uo pipefail\n"
                        + pg_prefix
                        + f"$PG_EXEC timeout --signal=TERM --kill-after=15 {int(agent_timeout_sec)} "
                        f"codex exec resume --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
                        f"--model {shlex.quote(model_arg)} -c model_reasoning_effort={shlex.quote(reasoning_effort)}{codex_provider} "
                        f'--json {shlex.quote(resume_sid)} "$(cat {shlex.quote(instr_remote)})" < /dev/null > {q_lg}/agent/codex.txt 2>&1 &\n'
                        + process_wait
                        + "CODEX_RC=$?\n"
                        f"echo $CODEX_RC > {q_lg}/agent/exit_code.txt\n"
                        "exit 0\n"
                    )
                else:
                    codex_script = (
                        "set -uo pipefail\n"
                        + pg_prefix
                        + f"$PG_EXEC timeout --signal=TERM --kill-after=15 {int(agent_timeout_sec)} "
                        f"codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check "
                        f"--model {shlex.quote(model_arg)} -c model_reasoning_effort={shlex.quote(reasoning_effort)}{codex_provider} "
                        f'--json -- "$(cat {shlex.quote(instr_remote)})" < /dev/null > {q_lg}/agent/codex.txt 2>&1 &\n'
                        + process_wait
                        + "CODEX_RC=$?\n"
                        f"echo $CODEX_RC > {q_lg}/agent/exit_code.txt\n"
                        "exit 0\n"
                    )
                poll_stop = start_codex_progress_poller(
                    lambda c: self._exec_bash(sb, c, workdir="/", timeout=10),
                    f"{logs_dir}/agent/codex.txt", slot_tag=tag, model=selected_model,
                    started_monotonic=t0, on_progress=on_progress,
                    session_directory=None if use_resume or is_reflection else f"{codex_home}/sessions",
                    cancel_event=stop_event, agent_process_file=process_file,
                    sandbox_id=entry.object_id, sandbox_backend=self.provider,
                    on_poll=checkpoint.capture if checkpoint is not None else None,
                    on_control=mailbox.poll if mailbox is not None else None,
                    public_attempts_path=(
                        f"{actor_ws}/attempts"
                        if "craftax-classic-rust-policy" in self.label_slug else None
                    ),
                ) if on_progress is not None or stop_event is not None or mailbox is not None else None
                log_mirror = start_agent_log_mirror(lambda c: self._exec_bash(sb, c, workdir="/", timeout=15), f"{logs_dir}/agent/codex.txt", local_agent_dir / "codex.txt")
                try:
                    tight_wall_timeout = checkpoint is not None or (is_seed and remaining_wall is not None)
                    execute_timeout = agent_timeout_sec + (20 if tight_wall_timeout else 120)
                    try:
                        with actor_drain.watch(stop_event) if actor_drain is not None else nullcontext():
                            exec_rc, _, _ = self._exec_bash(
                                sb, codex_script, workdir=actor_ws, timeout=execute_timeout, env=codex_env,
                            )
                    except (subprocess.TimeoutExpired, TimeoutError):
                        if not tight_wall_timeout:
                            raise
                        exec_rc = 124
                finally:
                    if poll_stop is not None:
                        poll_stop()
                    log_mirror.stop()
                if mailbox is not None:
                    try:
                        mailbox.poll(force=True)
                    except (OSError, RuntimeError, subprocess.SubprocessError):
                        _LOGGER.debug("Could not collect final research commands for %s", tag, exc_info=True)
                if exec_rc != 0:
                    codex_rc = exec_rc
                else:
                    exit_receipt = self._read_remote_bytes(sb, f"{logs_dir}/agent/exit_code.txt")
                    if exit_receipt is not None:
                        try:
                            codex_rc = int(exit_receipt.strip())
                        except ValueError as exc:
                            raise RuntimeError(f"Invalid agent exit receipt for {tag}") from exc
            finally:
                with entry.phase_cond:
                    entry.codex_active = max(0, entry.codex_active - 1)
                    entry.phase_cond.notify_all()

            if checkpoint is not None:
                if stop_event is not None and stop_event.is_set():
                    # One provider-free pass over reports already completed when the actor exited.
                    checkpoint.capture(exec_fn=lambda cmd: self._exec_bash(sb, cmd, workdir="/", timeout=1))
                else:
                    checkpoint.capture()
            tests_src = bundle_dir / "tests"

            def fallback_verifier_allowed() -> bool:
                return not (stop_event and stop_event.is_set()) and (
                    not checkpoint_only or remaining_wall is None or remaining_wall() > CRAFTAX_SWARM_DRAIN_SECONDS
                )

            if not checkpoint_only and checkpoint is not None and checkpoint.best is not None and checkpoint.policy is not None:
                handoff = checkpoint.best
                if (stop_event and stop_event.is_set()) or remaining_wall() <= 10:
                    handoff = replace(handoff, state="skipped", reason="Run stopped before sealed verification")
                else:
                    handoff = replace(handoff, state="verifying")
                    emit_handoff(handoff)
                    publish_sandbox_phase("verifying")
                    try:
                        checkpoint_result = self.verify_baseline(
                            bundle_dir=bundle_dir, work_dir=work_dir / "checkpoint-verification",
                            timeout=CRAFTAX_VERIFIER_SECONDS, stop_event=stop_event,
                            checkpoint_policy=checkpoint.policy, remaining_wall=remaining_wall,
                            on_progress=on_progress, evaluation_id=f"eval-{tag}-checkpoint", slot_tag=tag,
                            research=research,
                        )
                    except SandboxCleanupError:
                        raise
                    except self._provider_errors() as exc:
                        handoff = replace(handoff, state="failed", reason=f"Sealed verifier error: {type(exc).__name__}")
                    else:
                        if checkpoint_result.status is SandboxStatus.COMPLETED and checkpoint_result.score is not None:
                            handoff = replace(handoff, state="verified", sealed_score=checkpoint_result.score)
                        else:
                            state = "skipped" if checkpoint_result.metadata.get("verification_not_started") else "failed"
                            handoff = replace(handoff, state=state, reason=next(
                                iter(checkpoint_result.diagnostics), "Sealed verification failed",
                            ))
                emit_handoff(handoff)
            elif (
                codex_rc == 0 and tests_src.is_dir() and fallback_verifier_allowed()
                and (not checkpoint_only or checkpoint is None or checkpoint.best is None)
            ):
                with entry.phase_cond:
                    while entry.codex_active > 0 and fallback_verifier_allowed():
                        entry.phase_cond.wait(timeout=0.5)
                    start_verifier = fallback_verifier_allowed()
                    if start_verifier:
                        entry.verify_active += 1
                if start_verifier:
                    try:
                        publish_sandbox_phase("verifying")
                        eval_id = f"eval-{tag}-sealed"
                        self._emit_eval_progress(
                            on_progress,
                            evaluation_id=eval_id,
                            phase="preparing_policy",
                            label=tag,
                            split="sealed",
                            slot_tag=tag,
                            elapsed_seconds=0.0,
                        )
                        fallback_verifier_started = time.monotonic()
                        try:
                            with self._verifier_capacity(
                                finalist=not is_seed, started=fallback_verifier_started, timeout=300,
                                stop_event=stop_event, remaining_wall=remaining_wall,
                            ) as admitted:
                                if admitted:
                                    self._emit_eval_progress(
                                        on_progress, evaluation_id=eval_id, phase="sealed_verification",
                                        label=tag, split="sealed", slot_tag=tag,
                                        elapsed_seconds=time.monotonic() - fallback_verifier_started,
                                    )
                                    verifier_rc = self._run_verifier(
                                        sb, tests_src, actor_ws, logs_dir, verifier_dir_remote,
                                        timeout=300, shared=is_shared, remaining_wall=remaining_wall,
                                        on_progress=on_progress, evaluation_id=eval_id, label=tag, split="sealed",
                                        slot_tag=tag,
                                    )
                                else:
                                    verifier_rc = 124
                                    verifier_failure_stage = "admission"
                                    verifier_failure_detail = "Local verifier capacity unavailable within the run's verification window"
                        except _VerifierSetupError as exc:
                            verifier_rc = 124 if exc.timed_out else 1
                            verifier_failure_stage = "setup"
                            verifier_failure_detail = str(exc)
                        except (subprocess.TimeoutExpired, TimeoutError):
                            verifier_rc = 124
                    finally:
                        with entry.phase_cond:
                            entry.verify_active = max(0, entry.verify_active - 1)
                            entry.phase_cond.notify_all()

            agent_files = ("codex.txt", "exit_code.txt")
            verifier_files = (
                "reward.txt", "summary.json", "policy.rs", "error.txt", "build.log", "stderr.txt",
                "test_stdout.txt", "research_events.jsonl", "verifier_stage.txt",
            )
            for remote_p, local_p in (
                *((f"{logs_dir}/agent/{n}", local_agent_dir / n) for n in agent_files),
                *((f"{logs_dir}/verifier/{n}", local_verifier_dir / n) for n in verifier_files),
            ):
                blob = self._read_remote_bytes(sb, remote_p)
                if blob is not None:
                    local_p.write_bytes(blob)

            sess_cmd = (
                f"if [ -d {shlex.quote(codex_home)}/sessions ]; then "
                f"find {shlex.quote(codex_home)}/sessions -type f -name '*.jsonl' -exec cat {{}} + 2>/dev/null || true; "
                "fi"
            )
            _, sess_out, _ = self._exec_bash(sb, sess_cmd, workdir="/", timeout=30)
            if sess_out.strip():
                sess_dir = local_agent_dir / "sessions"
                sess_dir.mkdir(exist_ok=True)
                (sess_dir / "combined.jsonl").write_text(sess_out, encoding="utf-8")

            cleanup_paths = [codex_home, logs_dir, verifier_dir_remote, instr_remote]
            if is_shared:
                cleanup_paths.append(actor_ws)
            self._exec_bash(
                sb,
                "rm -rf " + " ".join(shlex.quote(p) for p in cleanup_paths),
                workdir="/",
                timeout=30,
            )
        finally:
            try:
                if mailbox is not None and research is not None:
                    research.board.settle(tag, timed_out=codex_rc == 124)
                    research.changed()
            finally:
                try:
                    self._release_sandbox(entry, terminate_now=terminate_now)
                finally:
                    dispatch.close()

        wall_s = time.monotonic() - t0
        est = self._record_compute_cost(wall_s)

        in_tok, cache_tok, out_tok = parse_codex_jsonl_tokens(
            local_agent_dir / "codex.txt", local_agent_dir / "sessions"
        )
        llm_cost: Optional[float] = None
        if (in_tok is not None and in_tok > 0) or (out_tok is not None and out_tok > 0):
            llm_cost, _, _, _ = estimate_agent_cost_usd(
                {
                    "n_input_tokens": in_tok or 0,
                    "n_cache_tokens": cache_tok or 0,
                    "n_output_tokens": out_tok or 0,
                },
                selected_model,
            )
            if llm_cost is not None:
                with self._lock:
                    self._llm_cost_usd_sum = round((self._llm_cost_usd_sum or 0.0) + llm_cost, 6)

        score, verifier_error = self._verifier_result(local_verifier_dir, verifier_rc)
        if verifier_failure_detail is not None:
            verifier_error = verifier_failure_detail
        if fallback_verifier_started is not None:
            if verifier_error is not None and verifier_failure_stage is None:
                stage_path = local_verifier_dir / "verifier_stage.txt"
                marker = stage_path.read_text(encoding="utf-8", errors="replace").strip() if stage_path.is_file() else ""
                verifier_failure_stage = marker if marker in _VERIFIER_STAGES else (
                    "build" if "failed to compile" in verifier_error else "execution"
                )
            self._emit_eval_progress(
                on_progress,
                evaluation_id=f"eval-{tag}-sealed",
                phase="settled" if score is not None else ("timed_out" if verifier_rc == 124 else "failed"),
                label=tag,
                split="sealed",
                slot_tag=tag,
                elapsed_seconds=time.monotonic() - fallback_verifier_started,
            )

        artifact_text: Optional[str] = None
        artifact_sha = ""
        pol_path = local_verifier_dir / "policy.rs"
        if pol_path.is_file():
            raw_pol = pol_path.read_bytes()
            artifact_sha = hashlib.sha256(raw_pol).hexdigest()
            artifact_text = raw_pol.decode("utf-8", errors="replace")

        status = SandboxStatus.TIMED_OUT if codex_rc == 124 or verifier_rc == 124 else (
            SandboxStatus.COMPLETED if codex_rc == 0 and score is not None else SandboxStatus.FAILED
        )
        if checkpoint_only and codex_rc == 0 and checkpoint is not None and checkpoint.best is not None:
            status = SandboxStatus.COMPLETED
        if handoff is not None and checkpoint_result is not None:
            verifier_error = handoff.reason
            if handoff.state == "verified" and checkpoint is not None and checkpoint.policy is not None:
                score = handoff.sealed_score
                artifact_text = checkpoint.policy.decode("utf-8")
                artifact_sha = handoff.policy_sha256
                status = SandboxStatus.COMPLETED
        sb_desc = self.placement.describe(self.provider)
        meta: dict[str, Any] = {
            "sandbox_provider": sb_desc,
            "sandbox_topology": self.placement.topology,
            "sandbox_lease_scope": self.placement.lease_scope,
            "sandbox_id": entry.object_id,
            "sandboxes_created": self.sandboxes_created,
            "forked_from_session": resume_sid if use_resume else None,
        }
        # Extract Codex session ID + JSONL path so continuous-pool refills can warm-fork via `codex exec resume`.
        combined_sess = local_agent_dir / "sessions" / "combined.jsonl"
        codex_log = local_agent_dir / "codex.txt"
        extracted_sid: Optional[str] = None
        rate_limited = False
        launch_error = None
        if codex_rc == 127:
            launch_error = (
                "Reflection requires the Pi coding agent in the sandbox image"
                if is_reflection else "Codex requires the codex CLI in the sandbox image"
            )
        if codex_log.is_file():
            try:
                log_text = codex_log.read_text(encoding="utf-8", errors="replace")
                if is_chatgpt and codex_rc != 0 and codex_catalog_rejected(log_text):
                    launch_error = (
                        f"ChatGPT Codex rejected {selected_model} "
                        "(model_not_in_accessible_catalog)"
                    )
                if "429 Too Many Requests" in log_text or "rate_limit" in log_text.lower():
                    rate_limited = True
                for raw_line in log_text.splitlines()[:40]:
                    sline = raw_line.strip()
                    if not sline.startswith("{"):
                        continue
                    obj = json.loads(sline)
                    if isinstance(obj, dict) and obj.get("type") == "thread.started":
                        tid = obj.get("thread_id")
                        if isinstance(tid, str) and tid.strip():
                            extracted_sid = tid.strip()
                            break
            except (OSError, json.JSONDecodeError):
                pass
        if handoff is not None:
            meta["candidate_handoff"] = handoff.to_payload()
        if checkpoint_result is not None:
            meta["verification_seconds"] = checkpoint_result.wall_seconds
            verifier_failure_stage = checkpoint_result.metadata.get("verifier_failure_stage")
        if verifier_failure_stage is not None:
            meta["verifier_failure_stage"] = verifier_failure_stage
        if launch_error is not None and status is not SandboxStatus.COMPLETED:
            meta["agent_launch_error"] = launch_error
        if verifier_error is not None:
            meta["verifier_error"] = verifier_error
        if rate_limited and codex_rc != 0:
            meta["rate_limited"] = True
            if score == 0.0 and (handoff is None or handoff.state != "verified"):
                score = None
                status = SandboxStatus.FAILED
        if extracted_sid and combined_sess.is_file() and not rate_limited:
            meta["codex_session_id"] = extracted_sid
            meta["codex_session_jsonl_path"] = str(combined_sess)
        hypothesis_summary = _extract_codex_hypothesis_summary(combined_sess)
        if hypothesis_summary is None and codex_log.is_file():
            hypothesis_summary = _extract_codex_hypothesis_summary(codex_log)
        if hypothesis_summary is not None:
            meta["hypothesis_summary"] = hypothesis_summary
        tps_samples = _parse_codex_turn_tps_samples(local_agent_dir / "sessions")
        if tps_samples:
            meta["output_tps_samples"] = tps_samples
            meta["median_output_tps"] = round(float(statistics.median(tps_samples)), 1)
        meta.update(self._extra_metadata(entry))
        if checkpoint_only and codex_rc is not None:
            meta["actor_exit_code"] = codex_rc
        image = meta.get("image")
        if "agent_launch_error" in meta and isinstance(image, str) and image:
            launch_error = f"{launch_error} (image {image})"
            meta["agent_launch_error"] = launch_error
        has_tokens = (in_tok is not None and in_tok > 0) or (out_tok is not None and out_tok > 0)
        return SandboxExecutionResult(
            status=status,
            exit_code=codex_rc,
            score=score,
            raw_score=(score * 100.0) if score is not None else None,
            wall_seconds=wall_s,
            input_tokens=in_tok if has_tokens else None,
            cached_tokens=cache_tok if has_tokens else None,
            output_tokens=out_tok if has_tokens else None,
            llm_cost_micros=usd_to_micros(llm_cost),
            llm_cost_usd=llm_cost,
            compute_cost_micros=usd_to_micros(est),
            compute_cost_usd=est,
            artifact_text=artifact_text,
            artifact_sha256=artifact_sha,
            diagnostics=(
                *((launch_error,) if launch_error is not None else ()),
                *((verifier_error,) if verifier_error is not None else ()),
                f"{sb_desc}:{entry.object_id}:{tag} model={selected_model} rc={codex_rc} score={score}",
            ),
            metadata=MappingProxyType(meta),
        )

    def teardown(self) -> None:
        with self._lock:
            owned = [m for m in self._all_sandboxes if not m.terminated]
        if not owned:
            return

        with ThreadPoolExecutor(max_workers=min(32, len(owned))) as pool:
            list(pool.map(self._terminate_entry, owned))

    def usage(self) -> SandboxUsage:
        sb_desc = self.placement.describe(self.provider)
        if self.sandboxes_created == 0:
            return SandboxUsage(provider=sb_desc, sandboxes=0, billing_source="unmeasured")
        compute_usd = None if self._compute_cost_unmeasured else self._estimated_compute_usd
        bill_src = "exact" if (self.provider == "docker" and compute_usd == 0.0) else (
            "estimated" if compute_usd is not None else "unmeasured"
        )
        return SandboxUsage(
            provider=f"{sb_desc} ({bill_src})",
            sandboxes=self.sandboxes_created,
            sandbox_seconds=round(self._sandbox_seconds, 2),
            vcpu_hours=(self._sandbox_seconds * self.placement.cpus) / 3600.0,
            gib_hours=(self._sandbox_seconds * (self.placement.memory_mb / 1024.0)) / 3600.0,
            compute_cost_micros=usd_to_micros(compute_usd),
            compute_cost_usd=compute_usd,
            llm_cost_micros=usd_to_micros(self._llm_cost_usd_sum),
            llm_cost_usd=self._llm_cost_usd_sum,
            billing_source=bill_src,
        )
