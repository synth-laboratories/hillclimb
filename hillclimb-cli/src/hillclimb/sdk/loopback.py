"""Loopback FastAPI callback target and deterministic proposer server for ``hillclimb.sdk``."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional
from uuid import uuid4

from ..config_toml import (
    OptimizerConfigError,
    ProposerConfig,
    ScoringConfig,
    ScoringMode,
    WriteMaskConfig,
    WriteMaskViolation,
    score_hybrid,
)
from ._common import (
    _POLICY_SCHEMA,
    _PROFILE,
    _TRACE_SCHEMA,
    _normalize_eval_output,
    _policy_digest,
    _sha256_hex,
)
from .eval_diagnostics import EvalDiagnosticsError, normalize_eval_diagnostics

_CLOSEOUT_SENTINEL_ID = "__hc_internal_closeout__"



def optimized_step_marker(step: int, hint: str = "") -> str:
    """Shared loopback-proposer edit marker: ``[Optimized step N]`` (optionally ``[Optimized step N: hint]``)."""
    hint = hint.strip()
    return f"[Optimized step {step}: {hint}]" if hint else f"[Optimized step {step}]"

def _scored_payload(item: Mapping[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {
        "task_id": item["task_id"],
        "reward": item["raw_score"],
        "feedback": item["feedback"],
    }
    if item.get("diagnostics") is not None:
        payload["diagnostics"] = item["diagnostics"]
    return payload


class _LoopbackCallbackTarget:
    """Loopback FastAPI Containers-compatible target wrapping a Python evaluate callback."""

    def __init__(
        self,
        *,
        seed_map: Mapping[str, str],
        seed_was_str: bool,
        evaluate: Callable[[Any, Any], Any],
        train_tasks: Mapping[str, Any],
        val_tasks: Mapping[str, Any],
        write_mask: WriteMaskConfig,
        guidelines: ProposerConfig,
        algo: str,
        seed_policy_id: str,
        model_route: str,
        scoring: Optional[ScoringConfig] = None,
        rubric_judge: Optional[Callable[[str, str], tuple[str, Mapping[str, object]]]] = None,
    ) -> None:
        self.seed_map = dict(seed_map)
        self.seed_was_str = seed_was_str
        self.evaluate = evaluate
        self.train_tasks = dict(train_tasks)
        self.val_tasks = dict(val_tasks)
        self.all_tasks = {**self.train_tasks, **self.val_tasks}
        self.write_mask = write_mask
        self.guidelines = guidelines.guidelines
        self.algo = algo
        self.seed_policy_id = seed_policy_id
        self.model_route = model_route
        self.scoring = scoring or ScoringConfig()
        self.rubric_judge = rubric_judge

        self._lock = threading.Lock()
        self.revisions: dict[str, dict[str, str]] = {}
        self.prepared: set[str] = set()
        self.rollouts: dict[str, dict[str, object]] = {}
        self.prompts_by_id: dict[str, dict[str, str]] = {seed_policy_id: dict(seed_map)}
        self.revision_to_prompts: dict[str, dict[str, str]] = {}
        self.val_scores_by_policy: dict[str, dict[str, float]] = {}
        self.val_metrics_by_policy: dict[str, dict[str, list[float]]] = {}
        self.metric_calls = 0
        self.total_tokens = 0
        self.write_mask_refusals = 0
        self.seen_task_ids: set[str] = set()
        self.candidate_order: list[str] = []

        self.metadata = {
            "runtime": {"runtime_id": "hillclimb-sdk-callback-target"},
            "program_route": "/program",
            "policy_revision": {
                "schema_version": _POLICY_SCHEMA,
                "profiles": [_PROFILE],
                "adapters": {"prompt_program": ["config", "prompt_fields"]},
            },
        }
        self.metadata_sha256 = _sha256_hex(self.metadata)

    def _canonical_prompts(self, prompts: Mapping[str, str]) -> dict[str, str]:
        canonical = {k: prompts.get(k, v) for k, v in self.seed_map.items()}
        if self.algo == "mipro":
            for k in self.seed_map:
                demo_key = f"{k}.demonstrations"
                raw = prompts.get(demo_key)
                if raw is not None and raw.strip() not in {"", "[]"}:
                    canonical[demo_key] = raw
        return canonical

    def _policy_arg(self, prompts: Mapping[str, str]) -> Any:
        if self.seed_was_str and len(self.seed_map) == 1:
            key = next(iter(self.seed_map))
            return prompts[key]
        return self._canonical_prompts(prompts)

    def policy_key(self, prompts: Mapping[str, str]) -> str:
        policy_content = {
            "prompts": dict(sorted(self._canonical_prompts(prompts).items())),
            "harness": {},
            "environment": {},
            "model_route": self.model_route,
            "sampler_weights": None,
        }
        return _policy_digest(policy_content)

    def _check_prompt_fields(self, prompt_fields: Mapping[str, object]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for key, value in prompt_fields.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise WriteMaskViolation("prompt_fields must map strings to strings")
            cleaned[key] = value
        changed: dict[str, str] = {}
        for key, value in cleaned.items():
            if self.algo == "mipro" and key.endswith(".demonstrations"):
                continue
            if key not in self.seed_map or self.seed_map[key] != value:
                changed[key] = value
        if changed:
            self.write_mask.validate_patch(changed)
            for value in changed.values():
                self.guidelines.validate_output(value)
        return cleaned

    def build_app(self) -> Any:
        from fastapi import FastAPI, HTTPException

        from ..program import (
            Authority,
            Capability,
            Direction,
            LeverOperation,
            Measurement,
            Split,
            Visibility,
            program_digest,
        )

        app = FastAPI()
        target = self

        @app.get("/metadata")
        def metadata() -> dict[str, object]:
            return target.metadata

        @app.get("/program")
        def program() -> dict[str, object]:
            levers = [
                {
                    "id": lever,
                    "operation": LeverOperation.REPLACE_TEXT,
                    "binding": lever,
                    "media_type": "text/plain",
                    "max_bytes": max(4096, target.guidelines.max_chars * 4),
                    "validate": "/policy-revisions",
                    "admit": "/policy-revisions/prepare",
                    "abi": None,
                    "constraints": list(target.guidelines.rules),
                }
                for lever in (target.write_mask.mutable_levers or tuple(target.seed_map))
            ]
            doc: dict[str, object] = {
                "schema": "hillclimb.optimize-anything.program.v1",
                "schema_version": "hillclimb.candidate_protocol.v1",
                "version": "prompt_program.v1",
                "program_id": "sdk_callback_target",
                "task": "sdk_callback_target",
                "summary": "Python SDK callback optimization target",
                "capabilities": [Capability.PREPARE_REVISION],
                "levers": levers,
                "sensors": [
                    {
                        "id": "sdk.reward",
                        "unit": "score",
                        "visibility": Visibility.SETTLEMENT_ONLY,
                        "authority": Authority.TARGET_EVALUATOR,
                        "measurement": Measurement.SETTLED,
                        "splits": [Split.TRAIN, Split.VALIDATION, Split.TEST],
                        "bounds": [0, 1],
                        "fields": ["reward"],
                    }
                ],
                "objective": {
                    "sensor": "sdk.reward",
                    "direction": Direction.MAXIMIZE,
                    "aggregation": "mean",
                    "replicate": "row",
                    "description": "Mean callback evaluation score.",
                },
                "fixed_options": {"profile": _PROFILE},
            }
            doc["contract_digest"] = program_digest(doc)
            return doc

        @app.post("/policy-revisions")
        def publish(document: dict[str, Any]) -> dict[str, str]:
            if document.get("schema_version") != _POLICY_SCHEMA:
                raise HTTPException(422, "unsupported policy revision schema")
            components = document.get("components") or {}
            prompt_fields = components.get("prompt_fields") or {}
            try:
                cleaned = target._check_prompt_fields(prompt_fields)
            except OptimizerConfigError as error:
                with target._lock:
                    target.write_mask_refusals += 1
                raise HTTPException(422, str(error)) from error
            revision_id = "polrev_" + _sha256_hex(document)
            with target._lock:
                target.revisions[revision_id] = cleaned
                pid = target.policy_key(cleaned)
                target.prompts_by_id[pid] = target._canonical_prompts(cleaned)
                target.revision_to_prompts[revision_id] = target.prompts_by_id[pid]
            return {"policy_revision_id": revision_id}

        @app.post("/policy-revisions/{revision_id}/prepare")
        def prepare(revision_id: str, body: dict[str, Any]) -> dict[str, object]:
            if revision_id not in target.revisions or body.get("profile") != _PROFILE:
                raise HTTPException(409, "unknown policy revision or profile")
            target.prepared.add(revision_id)
            return {
                "policy_revision_id": revision_id,
                "state": "ready",
                "actual_binding": {"policy_revision_id": revision_id},
            }

        @app.post("/rollout")
        def rollout(body: dict[str, Any]) -> dict[str, str]:
            revision_id = str(body.get("policy_revision_id", ""))
            task_id = str(body.get("task_id", ""))
            if revision_id not in target.prepared or revision_id not in target.revisions:
                raise HTTPException(409, "rollout requires a prepared policy revision")
            if task_id == _CLOSEOUT_SENTINEL_ID:
                rollout_id = str(uuid4())
                with target._lock:
                    target.rollouts[rollout_id] = {
                        "rollout_id": rollout_id,
                        "policy_revision_id": revision_id,
                        "task_id": task_id,
                        "reward": 0.0,
                        "raw_score": 0.0,
                        "feedback": "internal closeout sentinel (no validation row evaluated)",
                        "cost_micros": 0,
                        "tokens": 0,
                    }
                return {"rollout_id": rollout_id, "policy_revision_id": revision_id}
            if task_id not in target.all_tasks:
                raise HTTPException(422, f"task_id {task_id!r} is not in authorized search splits")
            prompts = target.revisions[revision_id]
            row = target.all_tasks[task_id]
            t0 = time.perf_counter()
            raw = target.evaluate(target._policy_arg(prompts), row)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            score, feedback, extra_metrics, cost_micros, tokens = _normalize_eval_output(raw)
            try:
                diagnostics = normalize_eval_diagnostics(
                    raw.get("diagnostics") if isinstance(raw, Mapping) else None
                )
            except EvalDiagnosticsError as error:
                raise HTTPException(422, str(error)) from error
            if target.scoring.mode is not ScoringMode.VERIFIER:
                response_text = (
                    str(raw.get("response") or raw.get("output") or feedback)
                    if isinstance(raw, Mapping)
                    else feedback
                )
                hybrid = score_hybrid(
                    target.scoring,
                    verifier_score=score if target.scoring.mode is ScoringMode.HYBRID else None,
                    verifier_feedback=feedback,
                    response_text=response_text,
                    task_context=str(row),
                    judge=target.rubric_judge,
                )
                score = hybrid.score
                feedback = hybrid.feedback
                if hybrid.cost_micros is not None:
                    cost_micros += hybrid.cost_micros
                if hybrid.total_tokens is not None:
                    tokens += hybrid.total_tokens
                if hybrid.rubric_score is not None:
                    extra_metrics["rubric_score"] = hybrid.rubric_score
                if hybrid.verifier_score is not None:
                    extra_metrics["verifier_score"] = hybrid.verifier_score
            bounded_score = max(0.0, min(1.0, float(score)))
            rollout_id = str(uuid4())
            pid = target.policy_key(prompts)

            with target._lock:
                target.metric_calls += 1
                target.total_tokens += max(0, tokens)
                target.seen_task_ids.add(task_id)
                if pid not in target.candidate_order:
                    target.candidate_order.append(pid)
                if task_id in target.val_tasks:
                    target.val_scores_by_policy.setdefault(pid, {})[task_id] = float(score)
                    bucket = target.val_metrics_by_policy.setdefault(pid, {})
                    bucket.setdefault("reward", []).append(float(score))
                    bucket.setdefault("cost_usd", []).append(cost_micros / 1_000_000.0)
                    bucket.setdefault("tokens", []).append(float(tokens))
                    bucket.setdefault("latency_ms", []).append(elapsed_ms)
                    for mk, mv in extra_metrics.items():
                        bucket.setdefault(mk, []).append(float(mv))
                target.rollouts[rollout_id] = {
                    "rollout_id": rollout_id,
                    "policy_revision_id": revision_id,
                    "task_id": task_id,
                    "reward": bounded_score,
                    "raw_score": float(score),
                    "feedback": feedback,
                    "diagnostics": diagnostics.to_wire() if diagnostics is not None else None,
                    "cost_micros": max(0, cost_micros),
                    "tokens": max(0, tokens),
                }
            return {"rollout_id": rollout_id, "policy_revision_id": revision_id}

        @app.get("/rollouts/{rollout_id}")
        def get_rollout(rollout_id: str) -> dict[str, object]:
            item = target.rollouts.get(rollout_id)
            if item is None:
                raise HTTPException(404, "unknown rollout")
            return {
                "rollout_id": rollout_id,
                "policy_revision_id": item["policy_revision_id"],
                "status": "completed",
            }

        @app.get("/rollouts/{rollout_id}/reward")
        def get_reward(rollout_id: str) -> dict[str, object]:
            item = target.rollouts.get(rollout_id)
            if item is None:
                raise HTTPException(404, "unknown rollout")
            return {
                "rollout_id": rollout_id,
                "reward": item["reward"],
                "cost_micros": item["cost_micros"],
                "tokens": item["tokens"],
            }

        @app.get("/rollouts/{rollout_id}/trace")
        def get_trace(rollout_id: str) -> dict[str, object]:
            item = target.rollouts.get(rollout_id)
            if item is None:
                raise HTTPException(404, "unknown rollout")
            return {
                "schema_version": _TRACE_SCHEMA,
                "rollout_id": rollout_id,
                "closed": True,
                "events": [
                    {
                        "event_type": "task.input",
                        "payload": {"task_id": item["task_id"]},
                    },
                    {
                        "event_type": "task.scored",
                        "payload": _scored_payload(item),
                    },
                ],
            }

        return app


class _LoopbackProposerServer:
    """Deterministic or callback-backed loopback OpenAI chat-completions proposer."""

    def __init__(
        self,
        *,
        proposer_fn: Optional[Callable[..., Any]],
        seed_map: Mapping[str, str],
        write_mask: WriteMaskConfig,
        guidelines: ProposerConfig,
    ) -> None:
        self.proposer_fn = proposer_fn
        self.seed_map = dict(seed_map)
        self.write_mask = write_mask
        self.guidelines = guidelines.guidelines
        self._lock = threading.Lock()
        self.turn = 0
        self.write_mask_refusals = 0
        self.last_refusal: Optional[str] = None
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _default_gepa_patch(self, lever: str, user_text: str) -> dict[str, str]:
        with self._lock:
            self.turn += 1
            turn = self.turn
        base = self.seed_map.get(lever, next(iter(self.seed_map.values())))
        feedback_hints: list[str] = []
        for line in user_text.splitlines():
            stripped = line.strip()
            if "feedback" in stripped.lower() or "expected" in stripped.lower() or "fail" in stripped.lower():
                feedback_hints.append(stripped[:160])
        rules = " ".join(self.guidelines.rules[:2])
        focus = "address feedback accurately." if feedback_hints else "apply domain rules cleanly."
        candidate_text = f"{base.rstrip()} {optimized_step_marker(turn, f'{focus} Guidance: {rules}' if rules else focus)}"
        if len(candidate_text) > self.guidelines.max_chars:
            candidate_text = candidate_text[: self.guidelines.max_chars]
        return {lever: candidate_text}

    def _extract_parent_map(
        self, user_text: str, payload: Optional[Mapping[str, Any]] = None
    ) -> dict[str, str]:
        parsed = payload
        if parsed is None and user_text.strip().startswith("{"):
            try:
                loaded = json.loads(user_text)
            except json.JSONDecodeError:
                loaded = None
            parsed = loaded if isinstance(loaded, Mapping) else None
        if not isinstance(parsed, Mapping):
            return dict(self.seed_map)
        sources: list[Mapping[str, Any]] = [parsed]
        nested_input = parsed.get("input")
        if isinstance(nested_input, Mapping):
            sources.append(nested_input)
        for source in sources:
            for key in ("parent_prompts", "current_prompts", "prompts", "parent", "parent_policy", "candidate"):
                raw = source.get(key)
                if not isinstance(raw, Mapping):
                    continue
                inner = raw.get("prompts") if isinstance(raw.get("prompts"), Mapping) else raw
                if (
                    inner
                    and all(isinstance(v, str) for v in inner.values())
                    and (any(str(k) in self.seed_map for k in inner) or not set(map(str, inner)) <= {"id", "policy_id"})
                ):
                    return {**self.seed_map, **{str(k): v for k, v in inner.items()}}
        return dict(self.seed_map)

    def _handle_gepa(
        self, system_text: str, user_text: str, payload: Optional[Mapping[str, Any]] = None
    ) -> str:
        lever = (
            self.write_mask.mutable_levers[0]
            if self.write_mask.mutable_levers
            else next(iter(self.seed_map))
        )
        for candidate_lever in self.seed_map:
            if f"`{candidate_lever}`" in system_text or f"`{candidate_lever}`" in user_text:
                lever = candidate_lever
                break
        parent_map = self._extract_parent_map(user_text, payload)
        if self.proposer_fn is not None:
            feedback_lines = [
                line.strip()
                for line in user_text.splitlines()
                if any(
                    token in line.lower()
                    for token in ("feedback", "expected", "predicted", "score", "reward", "fail")
                )
            ]
            proposed = self.proposer_fn(
                {
                    "lever": lever,
                    "parent": parent_map,
                    "feedback": feedback_lines,
                    "system": system_text,
                    "user": user_text,
                    "seed": dict(self.seed_map),
                }
            )
            if isinstance(proposed, str):
                patch = {lever: proposed}
            elif isinstance(proposed, Mapping):
                patch = dict(proposed.get("patch", proposed)) if "kind" in proposed else dict(proposed)
            else:
                raise WriteMaskViolation("proposer callable must return a str or mapping")
            try:
                self.write_mask.validate_patch(patch)
                for text in patch.values():
                    self.guidelines.validate_output(text)
            except OptimizerConfigError as error:
                with self._lock:
                    self.write_mask_refusals += 1
                    self.last_refusal = str(error)
                raise
            return json.dumps({"kind": "prompt_patch", "patch": patch})

        patch = self._default_gepa_patch(lever, user_text)
        return json.dumps({"kind": "prompt_patch", "patch": patch})

    def _handle_mipro(self, payload: Mapping[str, Any]) -> str:
        module = str(payload.get("module") or next(iter(self.seed_map)))
        count = int(payload.get("instruction_count") or 1)
        base = self.seed_map.get(module, next(iter(self.seed_map.values())))
        if self.proposer_fn is not None:
            proposed = self.proposer_fn(dict(payload))
            if isinstance(proposed, Mapping) and "instructions" in proposed:
                instructions = [str(item) for item in proposed["instructions"]][:count]
            elif isinstance(proposed, Sequence) and not isinstance(proposed, (str, bytes)):
                instructions = [str(item) for item in proposed][:count]
            else:
                instructions = [f"{proposed} (variant {idx + 1})" for idx in range(count)]
        else:
            strategies = (
                "Follow explicit decision boundaries and output format rules.",
                "Verify reasoning against all domain constraints before answering.",
                "Prioritize precision on ambiguous edge cases.",
            )
            instructions = [
                f"{base.rstrip()} [MIPRO #{idx + 1}: {strategies[idx % len(strategies)]}]"
                for idx in range(count)
            ]
        return json.dumps({"module": module, "instructions": instructions})

    def _handle_mapo(self, payload: Mapping[str, Any]) -> str:
        stage = str(payload.get("stage") or "prompt")
        proposal_idx = int(payload.get("proposal_index") or 0)
        write_mask_desc = payload.get("write_mask")
        prompt_fields = (
            list(write_mask_desc.get("prompt_fields") or ())
            if isinstance(write_mask_desc, Mapping)
            else []
        )
        harness_fields = (
            list(write_mask_desc.get("harness_fields") or ())
            if isinstance(write_mask_desc, Mapping)
            else []
        )
        lever = (
            str(prompt_fields[0])
            if prompt_fields
            else (
                self.write_mask.mutable_levers[0]
                if self.write_mask.mutable_levers
                else next(iter(self.seed_map))
            )
        )
        if self.proposer_fn is not None:
            proposed = self.proposer_fn(dict(payload))
            if isinstance(proposed, Mapping) and "intervention" in proposed:
                intervention = proposed["intervention"]
                if isinstance(intervention, Mapping):
                    for kind_key, patch_body in intervention.items():
                        if isinstance(patch_body, Mapping):
                            try:
                                self.write_mask.validate_patch(
                                    {"kind": str(kind_key), "patch": dict(patch_body)}
                                )
                                if kind_key == "prompt_patch":
                                    for text in patch_body.values():
                                        self.guidelines.validate_output(str(text))
                            except OptimizerConfigError as error:
                                with self._lock:
                                    self.write_mask_refusals += 1
                                    self.last_refusal = str(error)
                                raise
                return json.dumps(dict(proposed))
            if isinstance(proposed, str):
                patch = {lever: proposed}
            elif isinstance(proposed, Mapping):
                patch = dict(proposed.get("patch", proposed)) if "kind" in proposed else dict(proposed)
            else:
                raise WriteMaskViolation("MAPO proposer callable must return a str or mapping")
            kind = "harness_patch" if stage == "harness" else "prompt_patch"
            try:
                self.write_mask.validate_patch({"kind": kind, "patch": patch})
                if kind == "prompt_patch":
                    for text in patch.values():
                        self.guidelines.validate_output(text)
            except OptimizerConfigError as error:
                with self._lock:
                    self.write_mask_refusals += 1
                    self.last_refusal = str(error)
                raise
            return json.dumps(
                {
                    "hypothesis": f"MAPO {stage} proposal {proposal_idx}",
                    "target_actors": [next(iter(patch))],
                    "intervention": {kind: patch},
                }
            )

        if stage == "harness":
            field_name = (
                str(harness_fields[0])
                if harness_fields
                else (self.write_mask.harness_fields[0] if self.write_mask.harness_fields else "protocol.toml")
            )
            return json.dumps(
                {
                    "hypothesis": f"MAPO harness proposal {proposal_idx}",
                    "target_actors": [field_name],
                    "intervention": {
                        "harness_patch": {field_name: f"checkpoint_secs = {180 + proposal_idx * 30}\n"}
                    },
                }
            )
        if stage == "weights":
            training_kind = str(payload.get("weights_training_kind") or "rlvr")
            return json.dumps(
                {
                    "hypothesis": f"MAPO {training_kind} proposal {proposal_idx}",
                    "target_actors": [lever],
                    "intervention": {
                        training_kind: {"stage": "weights", "proposal_index": proposal_idx}
                    },
                }
            )
        patch = self._default_gepa_patch(lever, json.dumps(dict(payload), default=str))
        return json.dumps(
            {
                "hypothesis": f"MAPO prompt proposal {proposal_idx}",
                "target_actors": [lever],
                "intervention": {"prompt_patch": patch},
            }
        )

    def build_app(self) -> Any:
        from fastapi import FastAPI, HTTPException

        app = FastAPI()
        proposer = self

        @app.post("/v1/chat/completions")
        def completions(body: dict[str, Any]) -> dict[str, object]:
            messages = body.get("messages") or []
            system_text = "\n".join(
                str(msg.get("content", "")) for msg in messages if msg.get("role") == "system"
            )
            user_text = "\n".join(
                str(msg.get("content", "")) for msg in messages if msg.get("role") == "user"
            )
            try:
                parsed_user = json.loads(user_text) if user_text.strip().startswith("{") else None
            except json.JSONDecodeError:
                parsed_user = None

            try:
                mipro_payload: Optional[Mapping[str, Any]] = None
                mapo_payload: Optional[Mapping[str, Any]] = None
                if isinstance(parsed_user, Mapping):
                    if "module" in parsed_user and "instruction_count" in parsed_user:
                        mipro_payload = parsed_user
                    elif (
                        parsed_user.get("role") == "grounded_instruction_proposer"
                        and isinstance(parsed_user.get("input"), Mapping)
                        and "module" in parsed_user["input"]
                    ):
                        mipro_payload = dict(parsed_user["input"])
                        mipro_payload.setdefault("evidence", parsed_user.get("evidence", []))
                    elif parsed_user.get("optimizer") == "mapo" and "stage" in parsed_user:
                        mapo_payload = parsed_user
                    elif (
                        isinstance(parsed_user.get("input"), Mapping)
                        and parsed_user["input"].get("optimizer") == "mapo"
                        and "stage" in parsed_user["input"]
                    ):
                        mapo_payload = dict(parsed_user["input"])
                        mapo_payload.setdefault("evidence", parsed_user.get("evidence", []))
                if mipro_payload is not None:
                    reply_text = proposer._handle_mipro(mipro_payload)
                elif mapo_payload is not None:
                    reply_text = proposer._handle_mapo(mapo_payload)
                else:
                    reply_text = proposer._handle_gepa(
                        system_text,
                        user_text,
                        parsed_user if isinstance(parsed_user, Mapping) else None,
                    )
            except OptimizerConfigError as error:
                raise HTTPException(422, str(error)) from error

            with proposer._lock:
                proposer.prompt_tokens += 24
                proposer.completion_tokens += 16
            return {
                "id": f"loopback-{uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": 0,
                "model": str(body.get("model") or "loopback-proposer"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 24,
                    "completion_tokens": 16,
                    "total_tokens": 40,
                    "cost_micros": 0,
                },
            }

        return app
