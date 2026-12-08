"""Target adapters (`ContainerTargetAdapter`, `HarborTargetAdapter`, `CallbackTargetAdapter`, `WorkspaceTargetAdapter`)."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

from .sandboxes.research_mailbox import ResearchHooks
from ..candidate_handoff import CRAFTAX_VERIFIER_SECONDS
from .sandboxes.base import SandboxExecutionResult
from .sandboxes.docker_sb import DockerSandbox
from .sandboxes import (
    SLOT_BRIEF_ENV_VAR,
    SLOT_TOKEN_ENV_VAR,
    SandboxBackend,
    SandboxPlacement,
    SandboxStatus,
    create_sandbox,
    materialize_slot_bundle_artifacts,
    resolve_sandbox_placement,
)
from .target_container import ContainerTargetAdapter
from ..harbor_catalog import inspect_harbor_task, mint_harbor_trial_id, resolve_harbor_identity
from ..target_identity import ImageResolver, ResolvedTargetIdentity, TargetPins
from .target_types import (
    AutoresearchTarget,
    TargetEvalResult,
    TargetEvalStatus,
    TargetProgramSpec,
)
from .topologies.base import AgentSlot
from ..evaluation_progress import EvaluationProgress

if TYPE_CHECKING:
    from ..mcp_server.agent_slot_http import AgentSlotHttpBridge

__all__ = [
    "AutoresearchTarget",
    "CallbackTargetAdapter",
    "ContainerTargetAdapter",
    "HarborTargetAdapter",
    "TargetEvalResult",
    "TargetEvalStatus",
    "TargetProgramSpec",
    "WorkspaceTargetAdapter",
    "build_target_adapter",
]


def _sha256_mapping(candidate: Mapping[str, str]) -> str:
    payload = json.dumps(dict(sorted(candidate.items())), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class HarborTargetAdapter:
    """Adapts a Harbor task directory (`instruction.md` + isolated verifier) for local or sandbox runs."""

    def __init__(
        self,
        *,
        workspace: Path | str,
        sandbox_provider: str = "docker",
        loopback: bool = False,
        seed_policy: Optional[Mapping[str, str]] = None,
        timeout_seconds: int = 120,
        sandbox: Optional[SandboxBackend] = None,
        placement: Optional[SandboxPlacement] = None,
        workers: int = 1,
        max_wall_seconds: float = 1200.0,
        slot_mcp_url: Optional[str] = None,
        pins: Optional[TargetPins] = None,
        image_resolver: Optional[ImageResolver] = None,
        image_ref: Optional[str] = None,
        trial_id_factory: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        if not self.workspace.is_dir():
            raise FileNotFoundError(f"Harbor task workspace directory does not exist: {self.workspace}")
        self.pins = pins
        self._image_resolver = image_resolver
        self._image_ref = image_ref
        self._trial_id_factory = trial_id_factory or mint_harbor_trial_id
        self._identity: Optional[ResolvedTargetIdentity] = None
        self.sandbox_provider = (sandbox_provider or "docker").strip().lower()
        self.loopback = bool(loopback)
        self._seed_policy = {str(k): str(v) for k, v in (seed_policy or {}).items()}
        self.timeout_seconds = max(5, int(timeout_seconds))
        self._external_sandbox = sandbox
        self.workers = max(1, int(workers))
        self.max_wall_seconds = max(180.0, float(max_wall_seconds))
        self.placement = placement or resolve_sandbox_placement(workers=self.workers)
        self._slot_mcp_url = slot_mcp_url.strip() if isinstance(slot_mcp_url, str) and slot_mcp_url.strip() else None
        self._slot_http_bridge: Optional[AgentSlotHttpBridge] = None
        self._sandbox_run_id: str | None = None
        self._record_docker_lease: Callable[[str, str, str | None], None] | None = None
        self._owned_sandbox: Optional[SandboxBackend] = None
        self._sandbox_lock = threading.Lock()
        self.name = f"harbor:{self.workspace.name}"
        if pins is not None and not pins.is_empty:
            self.resolved_identity()

    def resolved_identity(self) -> ResolvedTargetIdentity:
        """Resolve (once) the task's image and evaluator digests, refusing on a pin mismatch."""
        if self._identity is None:
            self._identity = resolve_harbor_identity(
                inspect_harbor_task(self.workspace, require_layout=False),
                image_resolver=self._image_resolver,
                image_ref=self._image_ref,
                pins=self.pins,
            )
        return self._identity

    def run_identity_receipt(self) -> dict[str, object]:
        """Run-level identity receipt (image/evaluator/task digests and pins) for summaries."""
        return self.resolved_identity().to_receipt(self.pins)

    def _join_trial(self, result: TargetEvalResult, trial_id: str) -> TargetEvalResult:
        """Stamp the Harbor trial id and target identity onto a dispatched evaluation."""
        if result.status is TargetEvalStatus.REJECTED:
            return result
        meta = dict(result.metadata)
        reported = meta.get("harbor_trial_id")
        canonical = reported if isinstance(reported, str) and reported.strip() else trial_id
        if canonical != trial_id:
            meta["hillclimb_trial_id"] = trial_id
        meta["harbor_trial_id"] = canonical
        meta["target_identity"] = self.resolved_identity().to_receipt(self.pins)
        return replace(result, metadata=MappingProxyType(meta))

    def bind_run_id(
        self, run_id: str, *, record_docker_lease: Callable[[str, str, str | None], None] | None = None,
    ) -> None:
        """Bind the backend lease label before the first sandbox is provisioned."""
        with self._sandbox_lock:
            if self._sandbox_run_id == run_id:
                return
            if self._sandbox_run_id is not None or self._owned_sandbox is not None:
                raise RuntimeError("Cannot rebind a Harbor sandbox to a different run")
            self._sandbox_run_id = run_id
            self._record_docker_lease = record_docker_lease

    def _get_or_provision_sandbox(self) -> SandboxBackend:
        if self._external_sandbox is not None:
            return self._external_sandbox
        with self._sandbox_lock:
            if self._owned_sandbox is None:
                sb = create_sandbox(
                    self.sandbox_provider,
                    run_id=self._sandbox_run_id or f"{self.workspace.name}-{int(time.time())}",
                    label_slug=self.workspace.name,
                    task_source_dir=self.workspace,
                    workers=self.workers,
                    placement=self.placement,
                    max_wall_seconds=self.max_wall_seconds,
                )
                if isinstance(sb, DockerSandbox):
                    sb.record_lease = self._record_docker_lease
                sb.provision()
                self._owned_sandbox = sb
            return self._owned_sandbox

    def _resolve_slot_mcp_url(self) -> Optional[str]:
        if self._slot_mcp_url is not None:
            return self._slot_mcp_url
        if not self.loopback and self.sandbox_provider == "docker":
            with self._sandbox_lock:
                if self._slot_http_bridge is None:
                    from ..mcp_server.agent_slot_http import AgentSlotHttpBridge

                    bridge = AgentSlotHttpBridge(bind_host="0.0.0.0", port=0)
                    bridge.start()
                    self._slot_http_bridge = bridge
                return self._slot_http_bridge.url_for_host("host.docker.internal")
        return None

    def close(self) -> None:
        """Deterministically tear down the task-scoped sandbox controller and HTTP bridge if owned."""
        with self._sandbox_lock:
            sb = self._owned_sandbox
            self._owned_sandbox = None
            bridge = self._slot_http_bridge
            self._slot_http_bridge = None
        if sb is not None:
            sb.teardown()
        if bridge is not None:
            bridge.close()

    def describe_program(self) -> TargetProgramSpec:
        levers = tuple(self.initial_candidate())
        verifier = self.workspace / "tests" / "test.sh"
        cmds = {"verifier": str(verifier)} if verifier.is_file() else {}
        return TargetProgramSpec(
            task=self.workspace.name,
            levers=levers,
            sensors=("reward",),
            sensor_commands=MappingProxyType(cmds),
            objective_sensor="reward",
            objective_direction="maximize",
        )

    def initial_candidate(self) -> dict[str, str]:
        if self._seed_policy:
            return dict(self._seed_policy)
        for rel in ("submission/policy.rs", "submission/solution.py", "submission/policy.txt"):
            candidate_file = self.workspace / rel
            if candidate_file.is_file():
                return {rel: candidate_file.read_text(encoding="utf-8", errors="replace")}
        # Craftax ships its starter policy as a Docker image input.
        starter = self.workspace / "environment" / "files" / "policy.rs"
        if starter.is_file():
            return {"submission/policy.rs": starter.read_text(encoding="utf-8", errors="replace")}
        return {"submission/policy.txt": "baseline\n"}

    def _materialize_bundle(
        self,
        candidate: Mapping[str, str],
        dest: Path,
        *,
        slot: Optional[AgentSlot] = None,
    ) -> Path:
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.workspace, dest)
        dest_resolved = dest.resolve()
        for rel_path, content in candidate.items():
            clean = Path(rel_path)
            if clean.is_absolute() or ".." in clean.parts:
                raise ValueError(f"Harbor lever path escapes workspace: {rel_path!r}")
            target_file = (dest / clean).resolve()
            if not target_file.is_relative_to(dest_resolved):
                raise ValueError(f"Harbor lever path escapes workspace: {rel_path!r}")
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(content, encoding="utf-8")
        if slot is not None and slot.slot_token:
            materialize_slot_bundle_artifacts(
                dest,
                slot_token=slot.slot_token,
                startup_brief=slot.startup_brief,
                mcp_url=self._resolve_slot_mcp_url(),
            )
        return dest

    def _run_local_verifier(
        self,
        *,
        slot: AgentSlot,
        bundle_dir: Path,
        work_dir: Path,
        cand_map: dict[str, str],
        cand_sha: str,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        baseline_only: bool = False,
        trial_id: Optional[str] = None,
    ) -> TargetEvalResult:
        verifier_sh = bundle_dir / "tests" / "test.sh"
        if not verifier_sh.is_file():
            raise FileNotFoundError(f"Harbor verifier script not found: {verifier_sh}")
        logs_verifier = work_dir / "logs" / "verifier"
        logs_verifier.mkdir(parents=True, exist_ok=True)
        eval_id = f"eval-{slot.tag}-sealed"
        eval_label = "Baseline" if baseline_only or slot.role == "seed" else slot.tag

        def _emit_ep(
            phase: str,
            *,
            completed: Optional[int] = None,
            total: Optional[int] = None,
            elapsed: Optional[float] = None,
        ) -> None:
            if on_progress is None:
                return
            prog = EvaluationProgress.parse(
                {
                    "evaluation_id": eval_id,
                    "phase": phase,
                    "split": "sealed",
                    "label": eval_label,
                    "slot_tag": slot.tag,
                    "completed_episodes": completed,
                    "total_episodes": total,
                    "elapsed_seconds": elapsed,
                    "updated_at_ms": int(time.time() * 1000),
                }
            )
            if prog is not None:
                try:
                    on_progress({"evaluation_progress": prog.to_payload()})
                except Exception:
                    pass

        _emit_ep("preparing_policy", elapsed=0.0)
        env = dict(os.environ)
        env.pop("OPENAI_API_KEY", None)
        env.pop(SLOT_TOKEN_ENV_VAR, None)
        env.pop(SLOT_BRIEF_ENV_VAR, None)
        env["HARBOR_WORKSPACE"] = str(bundle_dir)
        env["VERIFIER_LOG_DIR"] = str(logs_verifier)
        if trial_id is not None:
            env["HARBOR_TRIAL_ID"] = trial_id
        t0 = time.monotonic()
        verifier_timeout = min(self.timeout_seconds, max(5, int(slot.timeout_sec)))
        _emit_ep("sealed_verification", elapsed=0.0)
        proc_obj = subprocess.Popen(
            ["bash", str(verifier_sh)],
            cwd=str(bundle_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc_obj.communicate(timeout=verifier_timeout)
            proc = subprocess.CompletedProcess(["bash", str(verifier_sh)], proc_obj.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc_obj.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                proc_obj.kill()
            try:
                proc_obj.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc_obj.kill()
            _emit_ep("timed_out", elapsed=time.monotonic() - t0)
            return TargetEvalResult(
                status=TargetEvalStatus.TIMED_OUT,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=time.monotonic() - t0,
                candidate_map=MappingProxyType(cand_map),
                compute_cost_micros=0,
                compute_cost_usd=0.0,
                artifact_sha256=cand_sha,
                diagnostics=(f"harbor-local:{slot.tag} verifier timed out",),
            )

        wall_s = time.monotonic() - t0
        score: Optional[float] = None
        parse_diags: list[str] = []
        for reward_path in (logs_verifier / "reward.txt", bundle_dir / "reward.txt"):
            if reward_path.is_file():
                try:
                    val = float(reward_path.read_text(encoding="utf-8").strip())
                    if math.isfinite(val):
                        score = val
                        break
                except (OSError, ValueError) as exc:
                    parse_diags.append(f"failed to parse {reward_path.name}: {exc}")
        if score is None:
            reward_json = logs_verifier / "reward.json"
            if reward_json.is_file():
                try:
                    doc = json.loads(reward_json.read_text(encoding="utf-8"))
                    if isinstance(doc, Mapping) and isinstance(doc.get("reward"), (int, float)):
                        score = float(doc["reward"])
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    parse_diags.append(f"failed to parse {reward_json.name}: {exc}")
                    score = None

        status = TargetEvalStatus.OK if (proc.returncode == 0 and score is not None) else TargetEvalStatus.FAILED
        ep_count: Optional[int] = None
        summary_json = logs_verifier / "summary.json"
        if summary_json.is_file():
            try:
                sdoc = json.loads(summary_json.read_text(encoding="utf-8", errors="replace"))
                if isinstance(sdoc, Mapping):
                    raw_ep = sdoc.get("episodes") if "episodes" in sdoc else sdoc.get("total_episodes")
                    if isinstance(raw_ep, int) and not isinstance(raw_ep, bool) and raw_ep > 0:
                        ep_count = raw_ep
            except (OSError, ValueError):
                pass
        _emit_ep(
            "settled" if status is TargetEvalStatus.OK else "failed",
            completed=ep_count if status is TargetEvalStatus.OK else None,
            total=ep_count,
            elapsed=wall_s,
        )
        return TargetEvalResult(
            status=status,
            score=score,
            raw_score=(score * 100.0 if score is not None and score <= 1.0 else score),
            passed=(status is TargetEvalStatus.OK and score is not None and score > 0.0),
            wall_seconds=wall_s,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=0 if self.loopback else None,
            llm_cost_usd=0.0 if self.loopback else None,
            compute_cost_micros=0,
            compute_cost_usd=0.0,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=cand_sha,
            diagnostics=(f"harbor-local:{slot.tag} rc={proc.returncode} score={score}", *parse_diags),
            metadata=MappingProxyType({"workspace": str(bundle_dir), "sandbox_provider": "local"}),
        )

    @property
    def supports_baseline_verifier(self) -> bool:
        sandbox = self._external_sandbox
        return (
            self.sandbox_provider == "docker"
            and self.placement.topology == "isolated"
            and (sandbox is None or callable(getattr(sandbox, "verify_baseline", None)))
        )

    @property
    def rescores_fixed_candidate(self) -> bool:
        """A `baseline_only` evaluation re-scores the given candidate without running a worker."""
        return self.supports_baseline_verifier

    @property
    def supports_craftax_checkpoint(self) -> bool:
        return self.supports_baseline_verifier and self.workspace.name == "craftax-classic-rust-policy-v1"

    def verify_craftax_checkpoint(
        self, *, bundle_dir: Path, work_dir: Path, policy: bytes,
        remaining_wall: Callable[[], float], stop_event: threading.Event,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        evaluation_id: Optional[str] = None,
        slot_tag: Optional[str] = None,
        research: ResearchHooks | None = None,
        public_diagnostics_budget: Callable[[float], int] | None = None,
        minimum_wall_for_admission: int = 15,
    ) -> SandboxExecutionResult:
        verify = self._get_or_provision_sandbox().verify_baseline
        parameters = inspect.signature(verify).parameters
        kwargs = {}
        if research is not None and "research" in parameters:
            kwargs["research"] = research
        if public_diagnostics_budget is not None and "public_diagnostics_budget" in parameters:
            kwargs["public_diagnostics_budget"] = public_diagnostics_budget
        if "minimum_wall_for_admission" in parameters:
            kwargs["minimum_wall_for_admission"] = minimum_wall_for_admission
        return verify(
            bundle_dir=bundle_dir, work_dir=work_dir, timeout=CRAFTAX_VERIFIER_SECONDS,
            stop_event=stop_event, checkpoint_policy=policy, remaining_wall=remaining_wall,
            on_progress=on_progress, evaluation_id=evaluation_id, slot_tag=slot_tag, **kwargs,
        )

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        stop_event: Optional[threading.Event] = None,
        admit_dispatch: Optional[Callable[[], AbstractContextManager[bool]]] = None,
        baseline_only: bool = False,
        remaining_wall: Optional[Callable[[], float]] = None,
        verification_reserve_seconds: Optional[int] = None,
        checkpoint_only: bool = False,
        drain_notice: Callable[[], int | None] | None = None,
        research: ResearchHooks | None = None,
    ) -> TargetEvalResult:
        trial_id = self._trial_id_factory(self.resolved_identity().task_id)
        result = self._evaluate_trial(
            slot, candidate, trial_id=trial_id, work_dir=work_dir, step=step, on_progress=on_progress,
            stop_event=stop_event, admit_dispatch=admit_dispatch, baseline_only=baseline_only,
            remaining_wall=remaining_wall, verification_reserve_seconds=verification_reserve_seconds,
            checkpoint_only=checkpoint_only, drain_notice=drain_notice, research=research,
        )
        return self._join_trial(result, trial_id)

    def _evaluate_trial(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        trial_id: str,
        work_dir: Path,
        step: int,
        on_progress: Optional[Callable[[dict[str, Any]], None]],
        stop_event: Optional[threading.Event],
        admit_dispatch: Optional[Callable[[], AbstractContextManager[bool]]],
        baseline_only: bool,
        remaining_wall: Optional[Callable[[], float]],
        verification_reserve_seconds: Optional[int],
        checkpoint_only: bool,
        drain_notice: Callable[[], int | None] | None,
        research: ResearchHooks | None,
    ) -> TargetEvalResult:
        del step
        cand_map = {str(k): str(v) for k, v in candidate.items()}
        cand_sha = _sha256_mapping(cand_map)
        def blocked() -> TargetEvalResult:
            return TargetEvalResult(
                status=TargetEvalStatus.REJECTED, score=None, raw_score=None, passed=False, wall_seconds=0.0,
                candidate_map=MappingProxyType(cand_map), artifact_sha256=cand_sha,
                diagnostics=(f"Harbor worker {slot.tag} stopped before dispatch",),
            )

        def admit() -> AbstractContextManager[bool]:
            return admit_dispatch() if admit_dispatch is not None else nullcontext(
                stop_event is None or not stop_event.is_set()
            )

        if stop_event is not None and stop_event.is_set():
            return blocked()
        bundle_dir = self._materialize_bundle(cand_map, work_dir / "bundle", slot=None if baseline_only else slot)
        if self.loopback or self.sandbox_provider == "local":
            with admit() as admitted:
                if admitted:
                    return self._run_local_verifier(
                        slot=slot,
                        bundle_dir=bundle_dir,
                        work_dir=work_dir,
                        cand_map=cand_map,
                        cand_sha=cand_sha,
                        on_progress=on_progress,
                        baseline_only=baseline_only,
                        trial_id=trial_id,
                    )
            return blocked()

        if baseline_only:
            with admit() as admitted:
                if not admitted:
                    return blocked()
                verify = getattr(self._get_or_provision_sandbox(), "verify_baseline", None)
                if not callable(verify):
                    raise RuntimeError("Harbor baseline verifier is unavailable")
                verify_kwargs: dict[str, Any] = {
                    "bundle_dir": bundle_dir,
                    "work_dir": work_dir,
                    "timeout": min(300, max(1, int(slot.timeout_sec))),
                    "stop_event": stop_event,
                }
                v_params = inspect.signature(verify).parameters
                if on_progress is not None and "on_progress" in v_params:
                    verify_kwargs["on_progress"] = on_progress
                if "slot_tag" in v_params:
                    verify_kwargs["slot_tag"] = slot.tag
                if "trial_id" in v_params:
                    verify_kwargs["trial_id"] = trial_id
                if research is not None and "research" in v_params:
                    verify_kwargs["research"] = research
                if remaining_wall is not None and "remaining_wall" in v_params:
                    verify_kwargs["remaining_wall"] = remaining_wall
                sb_res = verify(**verify_kwargs)
        else:
            sb = self._get_or_provision_sandbox()
            sb_kwargs: dict[str, Any] = {
                "tag": slot.tag,
                "bundle_dir": bundle_dir,
                "work_dir": work_dir,
                "model": slot.model,
                "reasoning_effort": slot.effort,
                "agent_timeout_sec": slot.timeout_sec,
            }
            if slot.fork_session_id and slot.fork_session_jsonl:
                sb_kwargs["fork_session_id"] = slot.fork_session_id
                sb_kwargs["fork_session_jsonl"] = slot.fork_session_jsonl
                if slot.resume_prompt:
                    sb_kwargs["resume_prompt"] = slot.resume_prompt
            parameters = inspect.signature(sb.execute_bundle).parameters
            if "trial_id" in parameters:
                sb_kwargs["trial_id"] = trial_id
            if research is not None and "research" in parameters:
                sb_kwargs["research"] = research
            if on_progress is not None and "on_progress" in parameters:
                sb_kwargs["on_progress"] = on_progress
            if stop_event is not None and "stop_event" in parameters:
                sb_kwargs["stop_event"] = stop_event
            if remaining_wall is not None and "remaining_wall" in parameters:
                sb_kwargs["remaining_wall"] = remaining_wall
            if checkpoint_only and "checkpoint_only" in parameters:
                sb_kwargs["checkpoint_only"] = True
            if drain_notice is not None and "drain_notice" in parameters:
                sb_kwargs["drain_notice"] = drain_notice
            if verification_reserve_seconds is not None and "verification_reserve_seconds" in parameters:
                sb_kwargs["verification_reserve_seconds"] = verification_reserve_seconds
            if admit_dispatch is not None and "admit_dispatch" in parameters:
                sb_res = sb.execute_bundle(**sb_kwargs, admit_dispatch=admit_dispatch)
            else:
                with admit() as admitted:
                    if not admitted:
                        return blocked()
                    sb_res = sb.execute_bundle(**sb_kwargs)

        status_map = {
            SandboxStatus.COMPLETED: TargetEvalStatus.OK,
            SandboxStatus.TIMED_OUT: TargetEvalStatus.TIMED_OUT,
            SandboxStatus.IN_DOUBT: TargetEvalStatus.IN_DOUBT,
            SandboxStatus.FAILED: TargetEvalStatus.FAILED,
        }
        return TargetEvalResult(
            status=status_map[sb_res.status],
            score=sb_res.score,
            raw_score=sb_res.raw_score,
            passed=sb_res.passed,
            wall_seconds=sb_res.wall_seconds,
            candidate_map=MappingProxyType(cand_map),
            input_tokens=sb_res.input_tokens,
            cached_tokens=sb_res.cached_tokens,
            output_tokens=sb_res.output_tokens,
            llm_cost_micros=sb_res.llm_cost_micros,
            llm_cost_usd=sb_res.llm_cost_usd,
            compute_cost_micros=sb_res.compute_cost_micros,
            compute_cost_usd=sb_res.compute_cost_usd,
            artifact_code=sb_res.artifact_text or next(iter(cand_map.values()), None),
            artifact_sha256=sb_res.artifact_sha256 or cand_sha,
            diagnostics=sb_res.diagnostics,
            metadata=sb_res.metadata,
        )


class CallbackTargetAdapter:
    """Adapts a Python `evaluate(candidate, example)` callback + `train`/`val`/`heldout` splits."""

    # `evaluate_slot` scores the candidate it is given; a critic RERUN can re-score it.
    rescores_fixed_candidate = True

    def __init__(
        self,
        *,
        seed_map: Mapping[str, str],
        seed_was_str: bool,
        evaluate: Callable[[Any, Any], Any],
        train: Sequence[Any],
        val: Sequence[Any],
        heldout: Optional[Sequence[Any]] = None,
        task_name: str = "python-callback",
    ) -> None:
        self.seed_map = {str(k): str(v) for k, v in seed_map.items()}
        self.seed_was_str = seed_was_str
        self.evaluate = evaluate
        self.train = tuple(train)
        self.val = tuple(val)
        self.heldout = tuple(heldout) if heldout is not None else None
        self.name = f"callback:{task_name}"
        self.metric_calls: int = 0

    def describe_program(self) -> TargetProgramSpec:
        return TargetProgramSpec(
            task=self.name,
            levers=tuple(self.seed_map.keys()),
            sensors=("val_score",),
            objective_sensor="val_score",
            objective_direction="maximize",
        )

    def initial_candidate(self) -> dict[str, str]:
        return dict(self.seed_map)

    def _call_eval(self, cand_map: Mapping[str, str], example: Any) -> tuple[float, dict[str, float]]:
        arg: Any = next(iter(cand_map.values())) if self.seed_was_str and len(cand_map) == 1 else dict(cand_map)
        raw = self.evaluate(arg, example)
        self.metric_calls += 1
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw), {}
        if isinstance(raw, tuple) and raw:
            extras: dict[str, float] = {}
            if len(raw) >= 2 and isinstance(raw[1], Mapping):
                for key, val in raw[1].items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        extras[str(key)] = float(val)
            return float(raw[0]), extras
        if isinstance(raw, Mapping) and "score" in raw:
            extras = {}
            for key, val in raw.items():
                if key in ("score", "feedback", "metrics"):
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    extras[str(key)] = float(val)
            nested = raw.get("metrics")
            if isinstance(nested, Mapping):
                for key, val in nested.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        extras[str(key)] = float(val)
            return float(raw["score"]), extras
        raise ValueError(f"Unsupported evaluate() return type: {type(raw).__name__}")

    def _evaluate_split_with_metrics(
        self,
        candidate: Mapping[str, str],
        split: Sequence[Any],
        *,
        on_episode: Optional[Callable[[int, int], None]] = None,
    ) -> tuple[float, dict[str, float]]:
        if not split:
            return 0.0, {}
        scores: list[float] = []
        extra_sums: dict[str, float] = {}
        extra_counts: dict[str, int] = {}
        total = len(split)
        for idx, ex in enumerate(split, start=1):
            sc, extras = self._call_eval(candidate, ex)
            scores.append(sc)
            for key, val in extras.items():
                extra_sums[key] = extra_sums.get(key, 0.0) + val
                extra_counts[key] = extra_counts.get(key, 0) + 1
            if on_episode is not None:
                on_episode(idx, total)
        averaged_extras = {key: extra_sums[key] / extra_counts[key] for key in extra_sums}
        return sum(scores) / len(scores), averaged_extras

    def evaluate_split(self, candidate: Mapping[str, str], split: Sequence[Any]) -> float:
        score, _ = self._evaluate_split_with_metrics(candidate, split)
        return score

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> TargetEvalResult:
        del work_dir
        t0 = time.monotonic()
        cand_map = {str(k): str(v) for k, v in candidate.items()}
        cand_sha = _sha256_mapping(cand_map)
        eval_id = f"eval-{slot.tag}-s{step}"
        eval_label = "Baseline" if slot.role == "seed" else slot.tag

        def _emit_cb_progress(phase: str, completed: Optional[int], total: Optional[int]) -> None:
            if on_progress is None:
                return
            prog = EvaluationProgress.parse(
                {
                    "evaluation_id": eval_id,
                    "phase": phase,
                    "split": "val",
                    "label": eval_label,
                    "slot_tag": slot.tag,
                    "completed_episodes": completed,
                    "total_episodes": total,
                    "elapsed_seconds": time.monotonic() - t0,
                    "updated_at_ms": int(time.time() * 1000),
                }
            )
            if prog is not None:
                try:
                    on_progress({"evaluation_progress": prog.to_payload()})
                except Exception:
                    pass

        try:
            train_score, _ = (
                self._evaluate_split_with_metrics(cand_map, self.train) if self.train else (0.0, {})
            )
            val_total = len(self.val) if self.val else None
            _emit_cb_progress("public_eval", 0 if val_total else None, val_total)
            val_score, val_extras = self._evaluate_split_with_metrics(
                cand_map,
                self.val,
                on_episode=(lambda done, tot: _emit_cb_progress("public_eval", done, tot))
                if on_progress is not None
                else None,
            )
            _emit_cb_progress("settled", val_total, val_total)
        except (ValueError, TypeError, RuntimeError) as exc:
            _emit_cb_progress("failed", None, len(self.val) if self.val else None)
            return TargetEvalResult(
                status=TargetEvalStatus.FAILED,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=time.monotonic() - t0,
                candidate_map=MappingProxyType(cand_map),
                artifact_sha256=cand_sha,
                diagnostics=(f"callback error ({slot.tag}): {exc}",),
            )
        wall_s = time.monotonic() - t0
        meta: dict[str, object] = dict(val_extras)
        meta["train_score"] = train_score
        meta["val_score"] = val_score
        return TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=val_score,
            raw_score=val_score * 100.0 if val_score <= 1.0 else val_score,
            passed=val_score > 0.0,
            wall_seconds=wall_s,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=0,
            llm_cost_usd=0.0,
            compute_cost_micros=0,
            compute_cost_usd=0.0,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=cand_sha,
            diagnostics=(f"callback:{slot.tag} train={train_score:.4f} val={val_score:.4f}",),
            metadata=MappingProxyType(meta),
        )


class WorkspaceTargetAdapter:
    """Deterministic $0 workspace/suite adapter for local request files and loopback smoke runs."""

    # `evaluate_slot` scores the candidate it is given; a critic RERUN can re-score it.
    rescores_fixed_candidate = True

    def __init__(
        self,
        *,
        suite: str,
        seed_policy: Optional[Mapping[str, str]] = None,
        scorer: Optional[Callable[[Mapping[str, str], AgentSlot, int], float]] = None,
    ) -> None:
        self.suite = suite
        self.name = f"workspace:{suite}"
        self._seed_policy = {str(k): str(v) for k, v in (seed_policy or {"policy": f"seed:{suite}"}).items()}
        self._scorer = scorer

    def describe_program(self) -> TargetProgramSpec:
        return TargetProgramSpec(
            task=self.suite,
            levers=tuple(self._seed_policy.keys()),
            sensors=("reward",),
            objective_sensor="reward",
            objective_direction="maximize",
        )

    def initial_candidate(self) -> dict[str, str]:
        return dict(self._seed_policy)

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> TargetEvalResult:
        del work_dir
        t0 = time.monotonic()
        cand_map = {str(k): str(v) for k, v in candidate.items()}
        cand_sha = _sha256_mapping(cand_map)
        if self._scorer is not None:
            score = float(self._scorer(cand_map, slot, step))
        else:
            joined = "\n".join(cand_map.values()).lower()
            bonus = sum(
                weight
                for kw, weight in (
                    ("structured", 0.12),
                    ("verify", 0.10),
                    ("optimize", 0.10),
                    ("planner", 0.12),
                    ("cache", 0.08),
                    ("step", 0.05),
                )
                if kw in joined
            )
            jitter = (int(cand_sha[:4], 16) % 100) / 2000.0
            score = max(0.0, min(1.0, 0.35 + bonus + min(0.15, 0.04 * step) + jitter))

        return TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=score,
            raw_score=score * 100.0 if score <= 1.0 else score,
            passed=score > 0.0,
            wall_seconds=time.monotonic() - t0,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=0,
            llm_cost_usd=0.0,
            compute_cost_micros=0,
            compute_cost_usd=0.0,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=cand_sha,
            diagnostics=(f"workspace:{self.suite}:{slot.tag} score={score:.4f}",),
            metadata=MappingProxyType({"suite": self.suite, "sandbox_provider": "loopback"}),
        )


def build_target_adapter(
    *,
    request: Any,
    target: Any = None,
    seed_map: Optional[Mapping[str, str]] = None,
    seed_was_str: bool = False,
    evaluate: Optional[Callable[[Any, Any], Any]] = None,
    train: Sequence[Any] = (),
    val: Sequence[Any] = (),
    heldout: Optional[Sequence[Any]] = None,
) -> AutoresearchTarget:
    """Resolve an SDK target, callback, or `OptimizationRequest` into an `AutoresearchTarget`."""
    if isinstance(target, AutoresearchTarget):
        return target
    if target is not None:
        if hasattr(target, "base_url"):
            return ContainerTargetAdapter(
                base_url=str(target.base_url),
                tasks=getattr(target, "tasks", {}),
                seed_policy=seed_map or getattr(target, "seed_policy", None),
                namespace=str(getattr(target, "namespace", "default")),
                harness=str(getattr(target, "harness", "prompt_program")),
                provider=str(getattr(target, "provider", "loopback")),
                timeout_seconds=float(getattr(target, "timeout_seconds", 30)),
                pins=getattr(target, "pins", None),
            )
        if hasattr(target, "workspace"):
            placement = resolve_sandbox_placement(
                topology=getattr(request, "sandbox_topology", None),
                lease_scope=getattr(request, "sandbox_lease_scope", None),
                batch_size=getattr(request, "sandbox_batch_size", None),
                workers=int(getattr(request, "workers", 1) or 1),
            )
            return HarborTargetAdapter(
                workspace=target.workspace,
                sandbox_provider=getattr(request, "sandbox_provider", "docker"),
                loopback=bool(getattr(request, "loopback", False)),
                seed_policy=seed_map,
                timeout_seconds=int(getattr(target, "timeout_seconds", 120)),
                placement=placement,
                workers=int(getattr(request, "workers", 1) or 1),
                max_wall_seconds=float(getattr(request, "max_wall_seconds", 1200.0) or 1200.0),
                pins=getattr(target, "pins", None),
                image_resolver=getattr(target, "image_resolver", None),
            )
        raise TypeError(f"Unsupported autoresearch target type: {type(target).__name__}")
    if evaluate is not None:
        return CallbackTargetAdapter(
            seed_map=seed_map or {"stage2_system": "baseline"},
            seed_was_str=seed_was_str,
            evaluate=evaluate,
            train=train,
            val=val,
            heldout=heldout,
        )
    if getattr(request, "target_kind", None) == "container" and getattr(request, "target_url", None):
        return ContainerTargetAdapter(
            base_url=str(request.target_url),
            tasks=getattr(request, "target_tasks", {}),
            seed_policy=seed_map or getattr(request, "seed_policy", None),
        )
    if getattr(request, "target_kind", None) == "harbor" and getattr(request, "target_workspace", None):
        placement = resolve_sandbox_placement(
            topology=getattr(request, "sandbox_topology", None),
            lease_scope=getattr(request, "sandbox_lease_scope", None),
            batch_size=getattr(request, "sandbox_batch_size", None),
            workers=int(getattr(request, "workers", 1) or 1),
        )
        return HarborTargetAdapter(
            workspace=request.target_workspace,
            sandbox_provider=str(getattr(request, "sandbox_provider", "docker")),
            loopback=bool(getattr(request, "loopback", False)),
            seed_policy=seed_map or getattr(request, "seed_policy", None),
            timeout_seconds=int(getattr(request, "agent_timeout_sec", 120)),
            placement=placement,
            workers=int(getattr(request, "workers", 1) or 1),
            max_wall_seconds=float(getattr(request, "max_wall_seconds", 1200.0) or 1200.0),
        )
    if not bool(getattr(request, "loopback", False)):
        raise ValueError(
            "Live autoresearch (loopback=False) requires a real target adapter "
            "(container, harbor, or callback); WorkspaceTargetAdapter is restricted to loopback=True"
        )
    return WorkspaceTargetAdapter(
        suite=str(getattr(request, "suite", "autoresearch")),
        seed_policy=seed_map or getattr(request, "seed_policy", None) or None,
    )
