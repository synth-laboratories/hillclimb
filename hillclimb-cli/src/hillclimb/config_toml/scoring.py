"""Verifier, rubric, and hybrid scoring configuration and evaluation."""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Optional

from ..program import MeasuredU64
from ..verification import VerificationDecision, VerificationQueue, VerificationRequest
from ._common import (
    OptimizerConfigError,
    PathSecurityError,
    RubricParseError,
    _ensure_within_base,
    _reject_unknown_keys,
    _require_float,
    _require_int,
    _require_mapping,
    _require_nonempty_str,
    _sha256_bytes,
    _sha256_json,
    _validate_relative_pattern,
)


class ScoringMode(StrEnum):
    VERIFIER = "verifier"
    RUBRIC = "rubric"
    HYBRID = "hybrid"


class VerifierKind(StrEnum):
    PYTHON_CALLBACK = "python_callback"
    HTTP = "http"
    CONTAINER = "container"
    HARBOR = "harbor"


class CriterionKind(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    GUARDRAIL = "guardrail"


@dataclass(frozen=True, slots=True)
class VerifierScoringConfig:
    kind: VerifierKind = VerifierKind.PYTHON_CALLBACK
    weight: float = 1.0
    url: Optional[str] = None


@dataclass(frozen=True, slots=True)
class RubricCriterion:
    id: str
    description: str
    points: float = 1.0
    kind: CriterionKind = CriterionKind.POSITIVE
    weight: float = 1.0


@dataclass(frozen=True, slots=True)
class RubricScoringConfig:
    rubric_file: Optional[str] = None
    criteria: tuple[RubricCriterion, ...] = ()
    rubric_sha256: Optional[str] = None
    judge_model: Optional[str] = None
    provider: Optional[str] = None
    url: Optional[str] = None
    api_key_env: Optional[str] = None
    judge_concurrency: int = 16
    max_parse_fail_rate: float = 0.01
    weight: float = 0.5


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    mode: ScoringMode = ScoringMode.VERIFIER
    verifier: VerifierScoringConfig = field(default_factory=VerifierScoringConfig)
    rubric: RubricScoringConfig = field(default_factory=RubricScoringConfig)


@dataclass(frozen=True, slots=True)
class CriterionResult:
    criterion_id: str
    met: bool
    points: float
    explanation: str
    status: str
    cost_micros: Optional[int]
    total_tokens: Optional[int]


@dataclass(frozen=True, slots=True)
class HybridScoreResult:
    score: float
    verifier_score: Optional[float]
    rubric_score: Optional[float]
    guardrail_failed: bool
    criteria_results: tuple[CriterionResult, ...]
    parse_failures: int
    parse_fail_rate: float
    cost_micros: Optional[int]
    total_tokens: Optional[int]
    feedback: str
    cost_micros_measured: MeasuredU64 = field(
        default_factory=lambda: MeasuredU64(state="unavailable", reason_code="unmeasured")
    )
    total_tokens_measured: MeasuredU64 = field(
        default_factory=lambda: MeasuredU64(state="unavailable", reason_code="unmeasured")
    )


def _parse_criterion_entry(raw: object, fallback_id: Optional[str] = None) -> RubricCriterion:
    table = _require_mapping(raw, "scoring.rubric.criteria")
    _reject_unknown_keys(
        table,
        frozenset({"id", "description", "points", "kind", "weight"}),
        "scoring.rubric.criteria",
    )
    cid = _require_nonempty_str(table.get("id", fallback_id), "criterion.id")
    description = _require_nonempty_str(table.get("description"), f"criterion[{cid}].description")
    points = _require_float(table.get("points", 1.0), f"criterion[{cid}].points")
    raw_kind = _require_nonempty_str(table.get("kind", "positive"), f"criterion[{cid}].kind")
    try:
        kind = CriterionKind(raw_kind)
    except ValueError as error:
        valid = tuple(item.value for item in CriterionKind)
        raise OptimizerConfigError(
            f"criterion[{cid}].kind must be one of {valid}, got {raw_kind!r}"
        ) from error
    weight = _require_float(
        table.get("weight", 1.0), f"criterion[{cid}].weight", minimum=0.0, allow_zero=False
    )
    return RubricCriterion(id=cid, description=description, points=points, kind=kind, weight=weight)


def _load_rubric_criteria(path: Path) -> tuple[tuple[RubricCriterion, ...], str]:
    raw_bytes = path.read_bytes()
    digest = _sha256_bytes(raw_bytes)
    try:
        decoded_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise OptimizerConfigError(f"rubric_file {path} must be valid UTF-8: {error}") from error
    if path.suffix == ".toml":
        try:
            parsed = tomllib.loads(decoded_text)
        except tomllib.TOMLDecodeError as error:
            raise OptimizerConfigError(f"invalid TOML in rubric_file {path}: {error}") from error
    elif path.suffix == ".json":
        try:
            parsed = json.loads(decoded_text)
        except json.JSONDecodeError as error:
            raise OptimizerConfigError(f"invalid JSON in rubric_file {path}: {error}") from error
    else:
        raise OptimizerConfigError(f"unsupported rubric file format: {path.suffix!r}")
    doc = _require_mapping(parsed, "rubric_file")
    items = doc.get("criteria")
    criteria: list[RubricCriterion] = []
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        for item in items:
            criteria.append(_parse_criterion_entry(item))
    elif isinstance(items, Mapping):
        for key, item in items.items():
            criteria.append(_parse_criterion_entry(item, fallback_id=str(key)))
    else:
        raise OptimizerConfigError("rubric_file must define a `criteria` array or table")
    if not criteria or len({c.id for c in criteria}) != len(criteria):
        raise OptimizerConfigError("rubric_file criteria must be non-empty with unique ids")
    return tuple(criteria), digest


def _parse_scoring(raw: Mapping[str, object], base_dir: Path) -> ScoringConfig:
    _reject_unknown_keys(raw, frozenset({"mode", "verifier", "rubric"}), "scoring")
    raw_mode = _require_nonempty_str(raw.get("mode", "verifier"), "scoring.mode")
    try:
        mode = ScoringMode(raw_mode)
    except ValueError as error:
        valid = tuple(item.value for item in ScoringMode)
        raise OptimizerConfigError(
            f"scoring.mode must be one of {valid}, got {raw_mode!r}"
        ) from error

    raw_verifier = _require_mapping(raw.get("verifier", {}), "scoring.verifier")
    _reject_unknown_keys(raw_verifier, frozenset({"kind", "weight", "url"}), "scoring.verifier")
    raw_v_kind = _require_nonempty_str(
        raw_verifier.get("kind", "python_callback"), "scoring.verifier.kind"
    )
    try:
        v_kind = VerifierKind(raw_v_kind)
    except ValueError as error:
        valid = tuple(item.value for item in VerifierKind)
        raise OptimizerConfigError(
            f"scoring.verifier.kind must be one of {valid}, got {raw_v_kind!r}"
        ) from error
    default_v_weight = 0.5 if mode is ScoringMode.HYBRID else 1.0
    v_weight = _require_float(
        raw_verifier.get("weight", default_v_weight),
        "scoring.verifier.weight",
        minimum=0.0,
    )
    v_url = raw_verifier.get("url")
    if v_url is not None:
        v_url = _require_nonempty_str(v_url, "scoring.verifier.url")
    verifier = VerifierScoringConfig(kind=v_kind, weight=v_weight, url=v_url)

    raw_rubric = _require_mapping(raw.get("rubric", {}), "scoring.rubric")
    _reject_unknown_keys(
        raw_rubric,
        frozenset(
            {
                "rubric_file",
                "criteria",
                "judge_model",
                "provider",
                "url",
                "api_key_env",
                "judge_concurrency",
                "max_parse_fail_rate",
                "weight",
            }
        ),
        "scoring.rubric",
    )
    rubric_file = raw_rubric.get("rubric_file")
    criteria: tuple[RubricCriterion, ...] = ()
    rubric_sha256: Optional[str] = None
    if rubric_file is not None:
        rel = _validate_relative_pattern(str(rubric_file), "scoring.rubric.rubric_file")
        resolved = _ensure_within_base(base_dir / rel, base_dir, "rubric_file")
        if not resolved.is_file():
            raise PathSecurityError(f"missing rubric file: {rubric_file}")
        rubric_file = rel.as_posix()
        criteria, rubric_sha256 = _load_rubric_criteria(resolved)
    if "criteria" in raw_rubric:
        if criteria:
            raise OptimizerConfigError(
                "specify either scoring.rubric.rubric_file or inline criteria, not both"
            )
        raw_criteria = raw_rubric["criteria"]
        if not isinstance(raw_criteria, Sequence) or isinstance(raw_criteria, (str, bytes)):
            raise OptimizerConfigError("scoring.rubric.criteria must be a list")
        criteria = tuple(_parse_criterion_entry(item) for item in raw_criteria)
        if not criteria or len({c.id for c in criteria}) != len(criteria):
            raise OptimizerConfigError("inline rubric criteria must be non-empty with unique ids")
        rubric_sha256 = _sha256_json([c.id for c in criteria])

    judge_model = (
        _require_nonempty_str(raw_rubric["judge_model"], "scoring.rubric.judge_model")
        if "judge_model" in raw_rubric
        else None
    )
    rubric_provider = (
        _require_nonempty_str(raw_rubric["provider"], "scoring.rubric.provider")
        if "provider" in raw_rubric
        else None
    )
    rubric_url = (
        _require_nonempty_str(raw_rubric["url"], "scoring.rubric.url")
        if "url" in raw_rubric
        else None
    )
    rubric_api_key_env = (
        _require_nonempty_str(raw_rubric["api_key_env"], "scoring.rubric.api_key_env")
        if "api_key_env" in raw_rubric
        else None
    )
    judge_concurrency = _require_int(
        raw_rubric.get("judge_concurrency", 16),
        "scoring.rubric.judge_concurrency",
        minimum=1,
        maximum=128,
    )
    max_parse_fail_rate = _require_float(
        raw_rubric.get("max_parse_fail_rate", 0.01),
        "scoring.rubric.max_parse_fail_rate",
        minimum=0.0,
    )
    if max_parse_fail_rate > 1.0:
        raise OptimizerConfigError("scoring.rubric.max_parse_fail_rate must be <= 1.0")
    r_weight = _require_float(
        raw_rubric.get("weight", 0.5),
        "scoring.rubric.weight",
        minimum=0.0,
    )
    rubric = RubricScoringConfig(
        rubric_file=rubric_file,
        criteria=criteria,
        rubric_sha256=rubric_sha256,
        judge_model=judge_model,
        provider=rubric_provider,
        url=rubric_url,
        api_key_env=rubric_api_key_env,
        judge_concurrency=judge_concurrency,
        max_parse_fail_rate=max_parse_fail_rate,
        weight=r_weight,
    )

    if mode in (ScoringMode.RUBRIC, ScoringMode.HYBRID) and not rubric.criteria:
        raise OptimizerConfigError(
            f"scoring.mode={mode.value!r} requires rubric criteria or rubric_file"
        )
    if mode is ScoringMode.HYBRID and (verifier.weight + rubric.weight) <= 0.0:
        raise OptimizerConfigError("hybrid scoring weights must sum to a positive number")

    return ScoringConfig(mode=mode, verifier=verifier, rubric=rubric)


def _default_rubric_decode(raw: str) -> Optional[VerificationDecision]:
    cleaned = raw.strip()
    if cleaned.startswith("{"):
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, Mapping) and type(payload.get("met")) is bool:
            return VerificationDecision(
                met=payload["met"],
                explanation=str(payload.get("explanation", "")),
            )
        return None
    lower = cleaned.lower()
    if lower in {"yes", "true", "pass", "met"}:
        return VerificationDecision(True, cleaned)
    if lower in {"no", "false", "fail", "unmet"}:
        return VerificationDecision(False, cleaned)
    return None


def score_hybrid(
    scoring: ScoringConfig,
    *,
    verifier_score: Optional[float] = None,
    verifier_feedback: str = "",
    response_text: str = "",
    task_context: str = "",
    judge: Optional[Callable[[str, str], tuple[str, Mapping[str, object]]]] = None,
    decode: Optional[Callable[[str], Optional[VerificationDecision]]] = None,
    queue: Optional[VerificationQueue] = None,
    protocol: str = "hillclimb.rubric.v1",
) -> HybridScoreResult:
    """Evaluate verifier, rubric (via VerificationQueue), or hybrid weighted score."""
    if scoring.mode in (ScoringMode.VERIFIER, ScoringMode.HYBRID):
        if verifier_score is None or not math.isfinite(verifier_score):
            raise OptimizerConfigError(
                f"scoring.mode={scoring.mode.value!r} requires a finite verifier_score"
            )
    if scoring.mode is ScoringMode.VERIFIER:
        score = float(verifier_score)  # type: ignore[arg-type]
        return HybridScoreResult(
            score=score,
            verifier_score=score,
            rubric_score=None,
            guardrail_failed=False,
            criteria_results=(),
            parse_failures=0,
            parse_fail_rate=0.0,
            cost_micros=None,
            total_tokens=None,
            feedback=verifier_feedback,
            cost_micros_measured=MeasuredU64(
                state="unavailable", reason_code="verifier_only_unmeasured"
            ),
            total_tokens_measured=MeasuredU64(
                state="unavailable", reason_code="verifier_only_unmeasured"
            ),
        )

    if judge is None:
        raise OptimizerConfigError("rubric or hybrid scoring requires a judge callable")
    criteria = scoring.rubric.criteria
    if not criteria:
        raise OptimizerConfigError("rubric scoring requires at least one criterion")

    decoder = decode or _default_rubric_decode
    model_clause = f" with model {scoring.rubric.judge_model}" if scoring.rubric.judge_model else ""
    requests = [
        VerificationRequest(
            criterion_id=criterion.id,
            system_prompt=(
                f"Evaluate criterion `{criterion.id}` ({criterion.kind.value}, "
                f"points={criterion.points}){model_clause}: "
                f"{criterion.description}\nReturn JSON {{\"met\": true|false, \"explanation\": \"...\"}}."
            ),
            user_prompt=(
                f"Task context:\n{task_context}\n\nCandidate response:\n{response_text}"
                if task_context
                else response_text
            ),
        )
        for criterion in criteria
    ]

    owns_queue = queue is None
    active_queue = queue or VerificationQueue(
        max_workers=scoring.rubric.judge_concurrency,
        max_attempts=2,
    )
    try:
        receipts = active_queue.verify_rollout(
            requests,
            protocol=protocol,
            verifier=judge,
            decode=decoder,
        )
    finally:
        if owns_queue:
            active_queue.close()

    by_id = {c.id: c for c in criteria}
    results: list[CriterionResult] = []
    parse_failures = 0
    total_cost = 0
    total_tokens = 0
    saw_cost = False
    saw_tokens = False
    earned_points = 0.0
    max_positive_points = 0.0
    guardrail_failed = False
    feedback_lines: list[str] = []
    if verifier_feedback:
        feedback_lines.append(f"verifier: {verifier_feedback}")

    for receipt in receipts:
        criterion = by_id[receipt.criterion_id]
        payload = receipt.to_payload()
        attempt_cost = payload.get("cost_micros")
        attempt_tokens = payload.get("total_tokens")
        if isinstance(attempt_cost, int) and not isinstance(attempt_cost, bool):
            saw_cost = True
            total_cost += attempt_cost
        if isinstance(attempt_tokens, int) and not isinstance(attempt_tokens, bool):
            saw_tokens = True
            total_tokens += attempt_tokens

        if receipt.decision is None:
            parse_failures += 1
            results.append(
                CriterionResult(
                    criterion_id=criterion.id,
                    met=False,
                    points=0.0,
                    explanation="judge output failed schema parse",
                    status=receipt.status.value,
                    cost_micros=attempt_cost if isinstance(attempt_cost, int) else None,
                    total_tokens=attempt_tokens if isinstance(attempt_tokens, int) else None,
                )
            )
            feedback_lines.append(f"[{criterion.id}:PARSE_ERROR] invalid judge response")
            continue

        met = receipt.decision.met
        delta_points = 0.0
        if criterion.kind is CriterionKind.POSITIVE:
            max_positive_points += abs(criterion.points) * criterion.weight
            if met:
                delta_points = criterion.points * criterion.weight
                earned_points += delta_points
        elif criterion.kind is CriterionKind.NEGATIVE:
            if met:
                delta_points = -abs(criterion.points) * criterion.weight
                earned_points += delta_points
        else:  # CriterionKind.GUARDRAIL
            if not met:
                guardrail_failed = True
        results.append(
            CriterionResult(
                criterion_id=criterion.id,
                met=met,
                points=delta_points,
                explanation=receipt.decision.explanation,
                status=receipt.status.value,
                cost_micros=attempt_cost if isinstance(attempt_cost, int) else None,
                total_tokens=attempt_tokens if isinstance(attempt_tokens, int) else None,
            )
        )
        tag = "PASS" if met else "FAIL"
        feedback_lines.append(
            f"[{criterion.id}:{tag}] {receipt.decision.explanation}".strip()
        )

    parse_fail_rate = parse_failures / len(criteria)
    if parse_fail_rate > scoring.rubric.max_parse_fail_rate:
        raise RubricParseError(
            f"rubric parse fail rate {parse_fail_rate:.4f} exceeds "
            f"max_parse_fail_rate={scoring.rubric.max_parse_fail_rate:.4f}"
        )

    if guardrail_failed:
        rubric_score = 0.0
    elif max_positive_points > 0.0:
        rubric_score = max(0.0, min(1.0, earned_points / max_positive_points))
    else:
        rubric_score = 1.0 if earned_points >= 0.0 else 0.0

    if scoring.mode is ScoringMode.RUBRIC:
        final_score = rubric_score
    else:
        v_score = float(verifier_score)  # type: ignore[arg-type]
        if guardrail_failed:
            final_score = 0.0
        else:
            denom = scoring.verifier.weight + scoring.rubric.weight
            final_score = (
                scoring.verifier.weight * v_score + scoring.rubric.weight * rubric_score
            ) / denom

    cost_opt: Optional[int] = total_cost if saw_cost else None
    tokens_opt: Optional[int] = total_tokens if saw_tokens else None
    return HybridScoreResult(
        score=final_score,
        verifier_score=float(verifier_score) if verifier_score is not None else None,
        rubric_score=rubric_score,
        guardrail_failed=guardrail_failed,
        criteria_results=tuple(results),
        parse_failures=parse_failures,
        parse_fail_rate=parse_fail_rate,
        cost_micros=cost_opt,
        total_tokens=tokens_opt,
        feedback=" | ".join(feedback_lines),
        cost_micros_measured=(
            MeasuredU64(state="measured", value=total_cost)
            if saw_cost
            else MeasuredU64(state="unavailable", reason_code="judge_usage_unreported")
        ),
        total_tokens_measured=(
            MeasuredU64(state="measured", value=total_tokens)
            if saw_tokens
            else MeasuredU64(state="unavailable", reason_code="judge_usage_unreported")
        ),
    )
