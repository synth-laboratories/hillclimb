"""Target adapters (`ContainerTargetAdapter`, `HarborTargetAdapter`, `CallbackTargetAdapter`, `WorkspaceTargetAdapter`)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence

from ..evaluation_progress import EvaluationProgress
from .harbor_adapter import HarborTargetAdapter as HarborTargetAdapter
from .harbor_adapter import _sha256_mapping as _sha256_mapping
from .sandboxes import (
    resolve_sandbox_placement,
)
from .target_container import ContainerTargetAdapter
from .target_types import (
    AutoresearchTarget,
    CallbackCandidateRejected,
    TargetEvalResult,
    TargetEvalStatus,
    TargetProgramSpec,
    public_callback_rejection_reason,
)
from .topologies.base import AgentSlot

__all__ = [
    "CallbackCandidateRejected",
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


@dataclass(slots=True)
class _EvalChargeTracker:
    """Per-call evaluation charge accumulator kept local to each `evaluate_slot` call."""

    known_eval_charge_micros: int = 0
    unknown_eval_charge: bool = False
    saw_charge_report: bool = False
    saw_unreported_row: bool = False

    def observe_charge(self, raw_charge: object) -> None:
        self.saw_charge_report = True
        if type(raw_charge) is int and raw_charge >= 0:
            self.known_eval_charge_micros += raw_charge
        else:
            # Explicit None, bool, float, negative, or non-numeric charge means unknown cost.
            self.unknown_eval_charge = True

    def observe_mapping(self, mapping: Mapping[Any, Any]) -> bool:
        if "evaluation_charge_micros" in mapping:
            self.observe_charge(mapping["evaluation_charge_micros"])
            return True
        nested = mapping.get("metrics")
        if isinstance(nested, Mapping) and "evaluation_charge_micros" in nested:
            self.observe_charge(nested["evaluation_charge_micros"])
            return True
        return False

    def observe_unreported(self) -> None:
        self.saw_unreported_row = True

    @property
    def is_metered(self) -> bool:
        return self.saw_charge_report

    def has_unknown_charge(self, *, failed_mid_split: bool = False) -> bool:
        return self.unknown_eval_charge or (
            self.saw_charge_report and (failed_mid_split or self.saw_unreported_row)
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
        evaluation_metered: bool | None = None,
    ) -> None:
        self.seed_map = {str(k): str(v) for k, v in seed_map.items()}
        self.seed_was_str = seed_was_str
        self.evaluate = evaluate
        self.train = tuple(train)
        self.val = tuple(val)
        self.heldout = tuple(heldout) if heldout is not None else None
        self.name = f"callback:{task_name}"
        self.evaluation_metered: bool | None = evaluation_metered
        self.metric_calls: int = 0
        try:
            # Non-boolean-comparable split items (e.g. numpy arrays) disable train/val deduplication.
            self._same_split = bool(self.train) and bool(self.train == self.val)
        except Exception:
            self._same_split = False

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

    def _call_eval(
        self,
        cand_map: Mapping[str, str],
        example: Any,
        *,
        charge_tracker: Optional[_EvalChargeTracker] = None,
    ) -> tuple[float, dict[str, float]]:
        arg: Any = next(iter(cand_map.values())) if self.seed_was_str and len(cand_map) == 1 else dict(cand_map)
        raw = self.evaluate(arg, example)
        self.metric_calls += 1
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            if charge_tracker is not None:
                charge_tracker.observe_unreported()
            return float(raw), {}
        if isinstance(raw, tuple) and raw:
            extras: dict[str, float] = {}
            reported_charge = False
            if len(raw) >= 2 and isinstance(raw[1], Mapping):
                if charge_tracker is not None:
                    reported_charge = charge_tracker.observe_mapping(raw[1])
                for key, val in raw[1].items():
                    if key == "evaluation_charge_micros":
                        continue
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        extras[str(key)] = float(val)
            if charge_tracker is not None and not reported_charge:
                charge_tracker.observe_unreported()
            return float(raw[0]), extras
        if isinstance(raw, Mapping) and "score" in raw:
            reported_charge = (
                charge_tracker.observe_mapping(raw) if charge_tracker is not None else False
            )
            if charge_tracker is not None and not reported_charge:
                charge_tracker.observe_unreported()
            extras = {}
            for key, val in raw.items():
                if key in ("score", "feedback", "metrics", "evaluation_charge_micros"):
                    continue
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    extras[str(key)] = float(val)
            nested = raw.get("metrics")
            if isinstance(nested, Mapping):
                for key, val in nested.items():
                    if key == "evaluation_charge_micros":
                        continue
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
        charge_tracker: Optional[_EvalChargeTracker] = None,
    ) -> tuple[float, dict[str, float]]:
        if not split:
            return 0.0, {}
        scores: list[float] = []
        extra_sums: dict[str, float] = {}
        extra_counts: dict[str, int] = {}
        total = len(split)
        for idx, ex in enumerate(split, start=1):
            sc, extras = self._call_eval(candidate, ex, charge_tracker=charge_tracker)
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

        charge_tracker = _EvalChargeTracker()
        same_split = self._same_split
        try:
            train_score = 0.0
            if self.train and not same_split:
                train_score, _ = self._evaluate_split_with_metrics(
                    cand_map, self.train, charge_tracker=charge_tracker
                )
            val_total = len(self.val) if self.val else None
            _emit_cb_progress("public_eval", 0 if val_total else None, val_total)
            val_score, val_extras = self._evaluate_split_with_metrics(
                cand_map,
                self.val,
                on_episode=(lambda done, tot: _emit_cb_progress("public_eval", done, tot))
                if on_progress is not None
                else None,
                charge_tracker=charge_tracker,
            )
            if same_split:
                train_score = val_score
            _emit_cb_progress("settled", val_total, val_total)
        except (ValueError, TypeError, RuntimeError) as exc:
            rejected = isinstance(exc, CallbackCandidateRejected)
            _emit_cb_progress("settled" if rejected else "failed", None, len(self.val) or None)
            eval_metered = (
                self.evaluation_metered
                if isinstance(self.evaluation_metered, bool)
                else charge_tracker.is_metered
            )
            charge_unknown = charge_tracker.has_unknown_charge(failed_mid_split=True) or (
                self.evaluation_metered is True
            )
            err_metadata: dict[str, object] = {}
            if eval_metered:
                err_metadata["evaluation_metered"] = True
            err_llm_micros: Optional[int] = None
            err_llm_usd: Optional[float] = None
            if not charge_unknown:
                err_llm_micros = charge_tracker.known_eval_charge_micros
                err_llm_usd = err_llm_micros / 1_000_000.0
                err_metadata["evaluation_charge_micros"] = err_llm_micros
            return TargetEvalResult(
                status=TargetEvalStatus.REJECTED if rejected else TargetEvalStatus.FAILED,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=time.monotonic() - t0,
                candidate_map=MappingProxyType(cand_map),
                llm_cost_micros=err_llm_micros,
                llm_cost_usd=err_llm_usd,
                artifact_sha256=cand_sha,
                diagnostics=() if rejected else (f"Callback evaluation failed for {slot.tag}.",),
                metadata=MappingProxyType(err_metadata),
                rejection_reason=public_callback_rejection_reason(exc.args[0])
                if rejected and exc.args else None,
            )
        wall_s = time.monotonic() - t0
        meta: dict[str, object] = dict(val_extras)
        meta["train_score"] = train_score
        meta["val_score"] = val_score
        eval_metered = (
            self.evaluation_metered
            if isinstance(self.evaluation_metered, bool)
            else charge_tracker.is_metered
        )
        charge_unknown = charge_tracker.has_unknown_charge(failed_mid_split=False) or (
            self.evaluation_metered is True and charge_tracker.saw_unreported_row
        )
        if eval_metered:
            meta["evaluation_metered"] = True
        ok_llm_micros: Optional[int] = None
        ok_llm_usd: Optional[float] = None
        if not charge_unknown:
            ok_llm_micros = charge_tracker.known_eval_charge_micros
            ok_llm_usd = ok_llm_micros / 1_000_000.0
            meta["evaluation_charge_micros"] = ok_llm_micros
        return TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=val_score,
            raw_score=val_score * 100.0 if val_score <= 1.0 else val_score,
            passed=val_score > 0.0,
            wall_seconds=wall_s,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=ok_llm_micros,
            llm_cost_usd=ok_llm_usd,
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
    evaluation_metered = False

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
