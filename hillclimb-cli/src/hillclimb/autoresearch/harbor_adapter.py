"""Harbor trial materialization, execution, and verifier evidence."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

from ..candidate_handoff import CRAFTAX_VERIFIER_SECONDS
from ..diagnostics_log import redact_secrets_counted
from ..evaluation_progress import EvaluationProgress
from ..harbor_catalog import (
    inspect_harbor_task,
    mint_harbor_trial_id,
    resolve_harbor_identity,
)
from ..sdk.eval_diagnostics import MAX_DIAGNOSTIC_FIELD_CHARS, normalize_eval_diagnostics
from ..target_identity import ImageResolver, ResolvedTargetIdentity, TargetPins
from .provenance import sandbox_provider_uses_sandbox
from .sandboxes import (
    SLOT_BRIEF_ENV_VAR,
    SLOT_TOKEN_ENV_VAR,
    SandboxBackend,
    SandboxPlacement,
    SandboxStatus,
    SandboxUsage,
    create_sandbox,
    materialize_slot_bundle_artifacts,
    resolve_sandbox_placement,
)
from .sandboxes.base import SandboxExecutionResult
from .sandboxes.docker_sb import DockerSandbox
from .sandboxes.research_mailbox import ResearchHooks
from .target_types import (
    TargetEvalResult,
    TargetEvalStatus,
    TargetProgramSpec,
)
from .topologies.base import AgentSlot

if TYPE_CHECKING:
    from ..mcp_server.agent_slot_http import AgentSlotHttpBridge


__all__ = ["HarborTargetAdapter"]


def _sha256_mapping(candidate: Mapping[str, str]) -> str:
    payload = json.dumps(
        dict(sorted(candidate.items())), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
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
        docker_image_id: Optional[str] = None,
        trial_id_factory: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        if not self.workspace.is_dir():
            raise FileNotFoundError(
                f"Harbor task workspace directory does not exist: {self.workspace}"
            )
        self.pins = pins
        self._image_resolver = image_resolver
        self._docker_image_id = docker_image_id
        self._image_ref = docker_image_id or image_ref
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
        self._slot_mcp_url = (
            slot_mcp_url.strip()
            if isinstance(slot_mcp_url, str) and slot_mcp_url.strip()
            else None
        )
        self._slot_http_bridge: Optional[AgentSlotHttpBridge] = None
        self._sandbox_run_id: str | None = None
        self._record_docker_lease: Callable[[str, str, str | None], None] | None = None
        self._owned_sandbox: Optional[SandboxBackend] = None
        self._final_sandbox_usage: Optional[SandboxUsage] = None
        self._sandbox_lock = threading.Lock()
        self.name = f"harbor:{self.workspace.name}"
        if pins is not None and not pins.is_empty:
            self.resolved_identity()

    def resolved_identity(self) -> ResolvedTargetIdentity:
        """Resolve (once) the task's image and evaluator digests, refusing on a pin mismatch."""
        if self._identity is None:
            self._identity = resolve_harbor_identity(
                inspect_harbor_task(self.workspace, require_layout=False),
                image_resolver=(
                    (lambda image: image)
                    if self._docker_image_id is not None
                    else self._image_resolver
                ),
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
        canonical = (
            reported if isinstance(reported, str) and reported.strip() else trial_id
        )
        if canonical != trial_id:
            meta["hillclimb_trial_id"] = trial_id
        meta["harbor_trial_id"] = canonical
        meta["target_identity"] = self.resolved_identity().to_receipt(self.pins)
        return replace(result, metadata=MappingProxyType(meta))

    def bind_run_id(
        self,
        run_id: str,
        *,
        record_docker_lease: Callable[[str, str, str | None], None] | None = None,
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
                    run_id=self._sandbox_run_id
                    or f"{self.workspace.name}-{int(time.time())}",
                    label_slug=self.workspace.name,
                    task_source_dir=self.workspace,
                    workers=self.workers,
                    placement=self.placement,
                    max_wall_seconds=self.max_wall_seconds,
                    docker_image_id=self._docker_image_id,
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

    def sandbox_usage(self) -> Optional[SandboxUsage]:
        """Return the active or final sandbox usage receipt, when a sandbox backend ran."""
        with self._sandbox_lock:
            sb = self._external_sandbox or self._owned_sandbox
            cached = self._final_sandbox_usage
        if sb is not None:
            usage_fn = getattr(sb, "usage", None)
            if callable(usage_fn):
                return usage_fn()
        return cached

    def close(self) -> None:
        """Deterministically tear down the task-scoped sandbox controller and HTTP bridge if owned."""
        with self._sandbox_lock:
            sb = self._owned_sandbox
            self._owned_sandbox = None
            bridge = self._slot_http_bridge
            self._slot_http_bridge = None
        if sb is not None:
            try:
                sb.teardown()
            finally:
                usage_fn = getattr(sb, "usage", None)
                if callable(usage_fn):
                    with self._sandbox_lock:
                        self._final_sandbox_usage = usage_fn()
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
        for rel in (
            "submission/policy.rs",
            "submission/solution.py",
            "submission/policy.txt",
        ):
            candidate_file = self.workspace / rel
            if candidate_file.is_file():
                return {
                    rel: candidate_file.read_text(encoding="utf-8", errors="replace")
                }
        # Craftax ships its starter policy as a Docker image input.
        starter = self.workspace / "environment" / "files" / "policy.rs"
        if starter.is_file():
            return {
                "submission/policy.rs": starter.read_text(
                    encoding="utf-8", errors="replace"
                )
            }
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
            proc = subprocess.CompletedProcess(
                ["bash", str(verifier_sh)], proc_obj.returncode, stdout, stderr
            )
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
                    if isinstance(doc, Mapping) and isinstance(
                        doc.get("reward"), (int, float)
                    ):
                        score = float(doc["reward"])
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    parse_diags.append(f"failed to parse {reward_json.name}: {exc}")
                    score = None

        status = (
            TargetEvalStatus.OK
            if (proc.returncode == 0 and score is not None)
            else TargetEvalStatus.FAILED
        )
        ep_count: Optional[int] = None
        summary_json = logs_verifier / "summary.json"
        if summary_json.is_file():
            try:
                sdoc = json.loads(
                    summary_json.read_text(encoding="utf-8", errors="replace")
                )
                if isinstance(sdoc, Mapping):
                    raw_ep = (
                        sdoc.get("episodes")
                        if "episodes" in sdoc
                        else sdoc.get("total_episodes")
                    )
                    if (
                        isinstance(raw_ep, int)
                        and not isinstance(raw_ep, bool)
                        and raw_ep > 0
                    ):
                        ep_count = raw_ep
            except (OSError, ValueError):
                pass
        _emit_ep(
            "settled" if status is TargetEvalStatus.OK else "failed",
            completed=ep_count if status is TargetEvalStatus.OK else None,
            total=ep_count,
            elapsed=wall_s,
        )
        output_diags: list[str] = []
        raw_stderr, _ = redact_secrets_counted((proc.stderr or "").strip())
        raw_stdout, _ = redact_secrets_counted((proc.stdout or "").strip())
        norm_diags = normalize_eval_diagnostics(
            {
                "error": raw_stderr[-MAX_DIAGNOSTIC_FIELD_CHARS:] if raw_stderr else None,
                "trace_excerpt": raw_stdout[-MAX_DIAGNOSTIC_FIELD_CHARS:] if raw_stdout else None,
            }
        )
        if norm_diags is not None:
            if norm_diags.error:
                output_diags.append(f"stderr: {norm_diags.error}")
            if norm_diags.trace_excerpt:
                output_diags.append(f"stdout: {norm_diags.trace_excerpt}")
        return TargetEvalResult(
            status=status,
            score=score,
            raw_score=(score * 100.0 if score is not None and score <= 1.0 else score),
            passed=(
                status is TargetEvalStatus.OK and score is not None and score > 0.0
            ),
            wall_seconds=wall_s,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=0 if self.loopback else None,
            llm_cost_usd=0.0 if self.loopback else None,
            compute_cost_micros=0,
            compute_cost_usd=0.0,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=cand_sha,
            diagnostics=(
                f"harbor-local:{slot.tag} rc={proc.returncode} score={score}",
                *parse_diags,
                *output_diags,
            ),
            metadata=MappingProxyType(
                {"workspace": str(bundle_dir), "sandbox_provider": "local"}
            ),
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
        return (
            self.supports_baseline_verifier
            and self.workspace.name == "craftax-classic-rust-policy-v1"
        )

    def verify_craftax_checkpoint(
        self,
        *,
        bundle_dir: Path,
        work_dir: Path,
        policy: bytes,
        remaining_wall: Callable[[], float],
        stop_event: threading.Event,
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
        if (
            public_diagnostics_budget is not None
            and "public_diagnostics_budget" in parameters
        ):
            kwargs["public_diagnostics_budget"] = public_diagnostics_budget
        if "minimum_wall_for_admission" in parameters:
            kwargs["minimum_wall_for_admission"] = minimum_wall_for_admission
        return verify(
            bundle_dir=bundle_dir,
            work_dir=work_dir,
            timeout=CRAFTAX_VERIFIER_SECONDS,
            stop_event=stop_event,
            checkpoint_policy=policy,
            remaining_wall=remaining_wall,
            on_progress=on_progress,
            evaluation_id=evaluation_id,
            slot_tag=slot_tag,
            **kwargs,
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
            slot,
            candidate,
            trial_id=trial_id,
            work_dir=work_dir,
            step=step,
            on_progress=on_progress,
            stop_event=stop_event,
            admit_dispatch=admit_dispatch,
            baseline_only=baseline_only,
            remaining_wall=remaining_wall,
            verification_reserve_seconds=verification_reserve_seconds,
            checkpoint_only=checkpoint_only,
            drain_notice=drain_notice,
            research=research,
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
                status=TargetEvalStatus.REJECTED,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=0.0,
                candidate_map=MappingProxyType(cand_map),
                compute_cost_micros=0,
                compute_cost_usd=0.0,
                artifact_sha256=cand_sha,
                diagnostics=(f"Harbor worker {slot.tag} stopped before dispatch",),
                metadata=MappingProxyType({"dispatch_blocked": True}),
            )

        def admit() -> AbstractContextManager[bool]:
            return (
                admit_dispatch()
                if admit_dispatch is not None
                else nullcontext(stop_event is None or not stop_event.is_set())
            )

        if stop_event is not None and stop_event.is_set():
            return blocked()
        bundle_dir = self._materialize_bundle(
            cand_map, work_dir / "bundle", slot=None if baseline_only else slot
        )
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
                verify = getattr(
                    self._get_or_provision_sandbox(), "verify_baseline", None
                )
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
            if (
                verification_reserve_seconds is not None
                and "verification_reserve_seconds" in parameters
            ):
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
        res_meta: dict[str, Any] = dict(sb_res.metadata)
        res_meta.setdefault("sandbox_provider", self.sandbox_provider)
        if sb_res.compute_cost_usd is None and sandbox_provider_uses_sandbox(
            self.sandbox_provider, loopback=self.loopback
        ):
            res_meta.setdefault("spend_state", "unavailable")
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
            metadata=MappingProxyType(res_meta),
        )
