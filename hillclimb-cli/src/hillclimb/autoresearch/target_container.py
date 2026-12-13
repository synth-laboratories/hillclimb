"""HTTP Containers target adapter (`GET /program`, `/policy-revisions`, `/rollout`)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from urllib.parse import quote
from types import MappingProxyType
from typing import Any, Mapping, Optional

import httpx

from ..program import Program
from ..sdk.eval_diagnostics import EvalDiagnosticsError, normalize_eval_diagnostics
from ..target_identity import (
    ResolvedTargetIdentity,
    TargetIdentityKind,
    TargetPins,
    enforce_pins,
    resolve_container_identity,
)
from .sandboxes import usd_to_micros
from .target_types import TargetEvalResult, TargetEvalStatus, TargetProgramSpec
from .topologies.base import AgentSlot

__all__ = ["ContainerTargetAdapter"]


def _format_task_diagnostics(raw: object) -> list[str]:
    """Normalize either legacy ``list[str]`` or ``hillclimb.eval_diagnostics.v1`` dicts."""
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, str)]
    if isinstance(raw, Mapping):
        try:
            norm = normalize_eval_diagnostics(raw)
        except EvalDiagnosticsError as exc:
            raise ValueError(str(exc)) from exc
        if norm is None:
            return []
        return [
            part
            for part in (norm.error, norm.feedback, *norm.failing_assertions, norm.trace_excerpt)
            if part
        ]
    return []


def _sha256_mapping(candidate: Mapping[str, str]) -> str:
    payload = json.dumps(dict(sorted(candidate.items())), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _trial_join(task_id: str, rollout_doc: Mapping[str, Any]) -> dict[str, str]:
    """Join keys for one container rollout: its rollout id and, when Harbor ran it, the Harbor trial id."""
    join = {"task_id": task_id}
    for key in ("rollout_id", "harbor_trial_id"):
        value = rollout_doc.get(key)
        if isinstance(value, str) and value.strip():
            join[key] = value
    return join


class ContainerTargetAdapter:
    """Adapts an HTTP Containers target (`GET /program`, `/policy-revisions`, `/rollout`)."""

    def __init__(
        self,
        *,
        base_url: str,
        tasks: Mapping[str, Mapping[str, Any]] = MappingProxyType({}),
        seed_policy: Optional[Mapping[str, str]] = None,
        namespace: str = "default",
        harness: str = "prompt_program",
        provider: str = "loopback",
        timeout_seconds: float = 30.0,
        pins: Optional[TargetPins] = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"ContainerTargetAdapter requires an HTTP(S) base_url, got {base_url!r}")
        self.pins = pins
        self.base_url = base_url.rstrip("/")
        self.tasks = {str(k): dict(v) for k, v in tasks.items()}
        self._seed_policy = {str(k): str(v) for k, v in (seed_policy or {}).items()}
        self.namespace = namespace
        self.harness = harness
        self.provider = provider
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.name = f"container:{self.base_url}"
        self._cached_program: Optional[TargetProgramSpec] = None

    def run_identity_receipt(self) -> Optional[dict[str, object]]:
        """Resolve the container's image/evaluator identity from ``GET /metadata`` and enforce pins.

        Pinned: an unreadable ``/metadata`` refuses with ``target_image_unresolved`` /
        ``target_evaluator_unresolved`` and a mismatch with its ``*_pin_mismatch`` code.
        Unpinned: an unreadable ``/metadata`` records ``None``.
        """
        task_id = f"{self.namespace}/{self.harness}"
        try:
            with httpx.Client(timeout=self.timeout_seconds, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/metadata")
                resp.raise_for_status()
                doc = resp.json()
        except (httpx.HTTPError, ValueError):
            doc = None
        if not isinstance(doc, Mapping):
            if self.pins is None or self.pins.is_empty:
                return None
            unresolved = ResolvedTargetIdentity(
                kind=TargetIdentityKind.SYNTH_CONTAINERS, task_id=task_id,
                image_ref=None, image_digest=None, evaluator_digest=None,
            )
            enforce_pins(unresolved, self.pins)
            return None
        identity = enforce_pins(resolve_container_identity(doc, task_id=task_id), self.pins)
        return identity.to_receipt(self.pins)

    def describe_program(self) -> TargetProgramSpec:
        if self._cached_program is not None:
            return self._cached_program
        with httpx.Client(timeout=self.timeout_seconds, trust_env=False) as client:
            try:
                resp = client.get(f"{self.base_url}/program")
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Failed to probe GET {self.base_url}/program: {exc}") from exc

            if resp.status_code == 200:
                try:
                    doc = resp.json()
                except ValueError as exc:
                    raise ValueError(f"GET {self.base_url}/program returned invalid JSON") from exc
                if not isinstance(doc, Mapping):
                    raise ValueError("GET /program must return a JSON object")
                if doc.get("schema") in (
                    "hillclimb.optimize-anything.program.v1",
                    "hillclimb.optimize-anything.program.v2",
                ):
                    prog = Program.from_wire(doc)
                    spec = TargetProgramSpec(
                        task=prog.task,
                        levers=tuple(lv.binding for lv in prog.levers),
                        sensors=tuple(sn.id for sn in prog.sensors),
                        sensor_commands=MappingProxyType({}),
                        objective_sensor=prog.objective.sensor,
                        objective_direction=prog.objective.direction.value,
                        contract_digest=prog.digest,
                        program=prog,
                    )
                    self._cached_program = spec
                    return spec

                levers: list[str] = []
                if isinstance(doc.get("levers"), list):
                    for item in doc["levers"]:
                        if isinstance(item, str) and item.strip():
                            levers.append(item.strip())
                        elif isinstance(item, Mapping):
                            key = item.get("binding") or item.get("id") or item.get("name")
                            if isinstance(key, str) and key.strip():
                                levers.append(key.strip())
                sensors: list[str] = []
                sensor_cmds: dict[str, str] = {}
                if isinstance(doc.get("sensors"), list):
                    for item in doc["sensors"]:
                        if isinstance(item, str) and item.strip():
                            sensors.append(item.strip())
                        elif isinstance(item, Mapping):
                            sid = str(item.get("id") or item.get("name") or "").strip()
                            if sid:
                                sensors.append(sid)
                                if isinstance(item.get("command"), str):
                                    sensor_cmds[sid] = str(item["command"])
                if isinstance(doc.get("sensor_commands"), Mapping):
                    for k, v in doc["sensor_commands"].items():
                        sensor_cmds[str(k)] = str(v)
                obj_doc = doc.get("objective") if isinstance(doc.get("objective"), Mapping) else {}
                spec = TargetProgramSpec(
                    task=str(doc.get("task") or "container-task"),
                    levers=tuple(levers) or tuple(self._seed_policy.keys()) or ("stage2_system",),
                    sensors=tuple(sensors) or ("reward",),
                    sensor_commands=MappingProxyType(sensor_cmds),
                    objective_sensor=str(obj_doc.get("sensor") or "reward"),
                    objective_direction=str(obj_doc.get("direction") or "maximize"),
                    contract_digest=str(doc["contract_digest"]) if doc.get("contract_digest") else None,
                )
                self._cached_program = spec
                return spec
            if resp.status_code != 404:
                raise RuntimeError(f"GET {self.base_url}/program failed with HTTP {resp.status_code}")

        levers = tuple(self._seed_policy.keys()) or ("stage2_system",)
        spec = TargetProgramSpec(task="container-task", levers=levers, sensors=("reward",))
        self._cached_program = spec
        return spec

    def initial_candidate(self) -> dict[str, str]:
        spec = self.describe_program()
        if self._seed_policy:
            return dict(self._seed_policy)
        return {lever: f"Initial policy for {spec.task} ({lever})" for lever in spec.levers}

    def evaluate_slot(
        self,
        slot: AgentSlot,
        candidate: Mapping[str, str],
        *,
        work_dir: Path,
        step: int,
        task_id: str | None = None,
        capture_feedback: bool = False,
    ) -> TargetEvalResult:
        del work_dir
        t0 = time.monotonic()
        cand_map = {str(k): str(v) for k, v in candidate.items()}
        cand_sha = _sha256_mapping(cand_map)
        if task_id is not None and task_id not in self.tasks:
            raise ValueError(f"Unknown container task {task_id!r}")
        task_ids = [task_id] if task_id is not None else list(self.tasks) or ["default-0"]

        spec = self.describe_program()
        minimize = spec.objective_direction.strip().lower() == "minimize"
        _IN_DOUBT_HTTP_CODES = frozenset({502, 503, 504})

        try:
            with httpx.Client(timeout=self.timeout_seconds, trust_env=False) as client:
                pub = client.post(
                    f"{self.base_url}/policy-revisions",
                    json={"components": {"prompt_fields": cand_map, "harness_files": {}, "config": {}}},
                )
                if pub.status_code in _IN_DOUBT_HTTP_CODES:
                    return TargetEvalResult(
                        status=TargetEvalStatus.IN_DOUBT,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"upstream_http_{pub.status_code}:policy-revisions:{slot.tag}",),
                        metadata=MappingProxyType({"in_doubt": True, "http_status": pub.status_code, "peer": self.base_url}),
                    )
                if pub.status_code != 200:
                    return TargetEvalResult(
                        status=TargetEvalStatus.FAILED,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"container /policy-revisions failed HTTP {pub.status_code}: {pub.text[:240]}",),
                    )
                pub_doc = pub.json()
                rev_id = str(pub_doc.get("policy_revision_id") or "").strip() if isinstance(pub_doc, Mapping) else ""
                if not rev_id:
                    return TargetEvalResult(
                        status=TargetEvalStatus.FAILED,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"container /policy-revisions returned empty policy_revision_id for {slot.tag}",),
                    )

                prep = client.post(f"{self.base_url}/policy-revisions/{rev_id}/prepare")
                if prep.status_code in _IN_DOUBT_HTTP_CODES:
                    return TargetEvalResult(
                        status=TargetEvalStatus.IN_DOUBT,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"upstream_http_{prep.status_code}:prepare:{rev_id}:{slot.tag}",),
                        metadata=MappingProxyType({"in_doubt": True, "http_status": prep.status_code, "peer": self.base_url}),
                    )
                if prep.status_code == 422:
                    return TargetEvalResult(
                        status=TargetEvalStatus.REJECTED,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"container prepare rejected {rev_id}: {prep.text[:240]}",),
                    )
                if prep.status_code != 200:
                    return TargetEvalResult(
                        status=TargetEvalStatus.FAILED,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"container /prepare failed HTTP {prep.status_code} for {rev_id}: {prep.text[:240]}",),
                    )
                prep_doc = prep.json()
                if not isinstance(prep_doc, Mapping) or str(prep_doc.get("state") or "").strip().lower() not in ("ready", "prepared", "ok"):
                    return TargetEvalResult(
                        status=TargetEvalStatus.FAILED,
                        score=None,
                        raw_score=None,
                        passed=False,
                        wall_seconds=time.monotonic() - t0,
                        candidate_map=MappingProxyType(cand_map),
                        artifact_sha256=cand_sha,
                        diagnostics=(f"container /prepare unverified state for {rev_id}: {prep.text[:240]}",),
                    )

                scores: list[float] = []
                total_llm_usd: Optional[float] = None
                task_feedback: list[str] = []
                task_tokens: int | None = None
                trial_joins: list[dict[str, str]] = []
                for idx, rollout_task_id in enumerate(task_ids):
                    rollout_body: dict[str, Any] = {
                        "task_id": rollout_task_id,
                        "task": self.tasks.get(rollout_task_id, {"id": rollout_task_id}),
                        "seed": step if task_id is not None else step * 100 + idx,
                        "policy": cand_map,
                        "policy_revision_id": rev_id,
                        "slot_tag": slot.tag,
                    }
                    r_resp = client.post(f"{self.base_url}/rollout", json=rollout_body)
                    if r_resp.status_code in _IN_DOUBT_HTTP_CODES:
                        return TargetEvalResult(
                            status=TargetEvalStatus.IN_DOUBT,
                            score=None,
                            raw_score=None,
                            passed=False,
                            wall_seconds=time.monotonic() - t0,
                            candidate_map=MappingProxyType(cand_map),
                            artifact_sha256=cand_sha,
                            diagnostics=(f"upstream_http_{r_resp.status_code}:rollout:{rollout_task_id}:{slot.tag}",),
                            metadata=MappingProxyType({"in_doubt": True, "http_status": r_resp.status_code, "peer": self.base_url}),
                        )
                    r_resp.raise_for_status()
                    r_doc = r_resp.json()
                    if not isinstance(r_doc, Mapping):
                        raise ValueError("container rollout endpoint returned non-object JSON")
                    trial_joins.append(_trial_join(rollout_task_id, r_doc))
                    if task_id is not None and "rollout_id" in r_doc:
                        r_doc = self._read_task_reward(client, r_doc, rev_id, capture_feedback=capture_feedback)
                    raw_val = r_doc.get(spec.objective_sensor)
                    if raw_val is None:
                        raw_val = r_doc.get("reward", r_doc.get("score"))
                    if raw_val is None and isinstance(r_doc.get("metrics"), Mapping):
                        metrics_map = r_doc["metrics"]
                        raw_val = metrics_map.get(
                            spec.objective_sensor,
                            metrics_map.get("reward", metrics_map.get("score")),
                        )
                    if type(raw_val) in (int, float) and math.isfinite(float(raw_val)):
                        scores.append(float(raw_val))
                    cost_val = r_doc.get("cost_usd")
                    if (diagnostics := r_doc.get("diagnostics")) is not None:
                        task_feedback.extend(_format_task_diagnostics(diagnostics))
                    if isinstance(feedback := r_doc.get("feedback"), str):
                        task_feedback.append(feedback)
                    if task_id is not None:
                        if type(cost_micros := r_doc.get("cost_micros")) is int and cost_micros >= 0:
                            cost_val = cost_micros / 1_000_000
                        if type(tokens := r_doc.get("tokens")) is int and tokens >= 0:
                            task_tokens = tokens
                    if isinstance(cost_val, (int, float)) and math.isfinite(float(cost_val)):
                        total_llm_usd = (total_llm_usd or 0.0) + float(cost_val)
        except httpx.TimeoutException as exc:
            return TargetEvalResult(
                status=TargetEvalStatus.IN_DOUBT,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=time.monotonic() - t0,
                candidate_map=MappingProxyType(cand_map),
                artifact_sha256=cand_sha,
                diagnostics=(f"upstream_timeout:container:{slot.tag}: {exc}",),
                metadata=MappingProxyType({"in_doubt": True, "peer": self.base_url}),
            )
        except (httpx.HTTPError, ValueError) as exc:
            return TargetEvalResult(
                status=TargetEvalStatus.FAILED,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=time.monotonic() - t0,
                candidate_map=MappingProxyType(cand_map),
                artifact_sha256=cand_sha,
                diagnostics=(f"container evaluation error ({slot.tag}): {exc}",),
            )

        wall_s = time.monotonic() - t0
        if not scores:
            return TargetEvalResult(
                status=TargetEvalStatus.FAILED,
                score=None,
                raw_score=None,
                passed=False,
                wall_seconds=wall_s,
                candidate_map=MappingProxyType(cand_map),
                artifact_sha256=cand_sha,
                diagnostics=(f"container returned no finite reward for {slot.tag}",),
            )
        mean_score = sum(scores) / len(scores)
        return TargetEvalResult(
            status=TargetEvalStatus.OK,
            score=mean_score,
            raw_score=(mean_score if minimize else (mean_score * 100.0 if mean_score <= 1.0 else mean_score)),
            passed=(True if minimize else mean_score > 0.0),
            wall_seconds=wall_s,
            candidate_map=MappingProxyType(cand_map),
            llm_cost_micros=usd_to_micros(total_llm_usd),
            llm_cost_usd=total_llm_usd,
            compute_cost_micros=None,
            compute_cost_usd=None,
            artifact_code=next(iter(cand_map.values()), None),
            artifact_sha256=cand_sha,
            diagnostics=tuple(task_feedback) or (
                f"container:{slot.tag} mean={mean_score:.4f} ({spec.objective_direction}) over {len(scores)} task(s)",
            ),
            metadata=MappingProxyType(
                {
                    "task_count": len(scores),
                    "trials": tuple(trial_joins),
                    **({"tokens": task_tokens} if task_tokens is not None else {}),
                    "base_url": self.base_url,
                    "objective_direction": spec.objective_direction,
                    "objective_sensor": spec.objective_sensor,
                }
            ),
        )


    def _read_task_reward(
        self, client: httpx.Client, submission: Mapping[str, Any], revision_id: str,
        *, capture_feedback: bool,
    ) -> Mapping[str, Any]:
        rollout_id = submission["rollout_id"]
        if (
            not isinstance(rollout_id, str) or not rollout_id or rollout_id in {".", ".."}
            or submission.get("policy_revision_id") != revision_id
        ):
            raise ValueError("Container rollout did not bind the submitted policy revision")
        rollout_url = f"{self.base_url}/rollouts/{quote(rollout_id, safe='')}"
        readback = client.get(rollout_url)
        readback.raise_for_status()
        binding = readback.json()
        if (
            not isinstance(binding, Mapping) or binding.get("rollout_id") != rollout_id
            or binding.get("policy_revision_id") != revision_id
        ):
            raise ValueError("Container rollout readback changed the policy revision")
        response = client.get(f"{rollout_url}/reward")
        response.raise_for_status()
        reward = response.json()
        if not isinstance(reward, Mapping) or reward.get("rollout_id") != rollout_id:
            raise ValueError("Container reward did not match the submitted rollout")
        if capture_feedback and not (reward.get("diagnostics") or reward.get("feedback")):
            response = client.get(f"{rollout_url}/trace")
            response.raise_for_status()
            trace = response.json()
            if not isinstance(trace, Mapping) or trace.get("rollout_id") != rollout_id or trace.get("closed") is not True:
                raise ValueError("Container trace did not close for the submitted rollout")
            events = trace.get("events")
            if isinstance(events, list):
                for record in reversed(events):
                    payload = record.get("payload") if isinstance(record, Mapping) else None
                    if isinstance(payload, Mapping):
                        extra: dict[str, Any] = {}
                        if payload.get("diagnostics") is not None:
                            extra["diagnostics"] = payload["diagnostics"]
                        if isinstance(feedback := payload.get("feedback"), str):
                            extra["feedback"] = feedback
                        if extra:
                            return {**reward, **extra}
        return reward
