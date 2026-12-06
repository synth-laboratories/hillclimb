"""Hardened Python wire contracts for `synth.decision.*` v1 (re-exporting `hillclimb.asi.*`).

Matches Rust `hillclimb_opt_shared::research::{decision_primitives,wire_protocol}` with strict
unknown-field rejection, bounded quotas, and identical canonical SHA-256 digests / refusal codes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .asi_wire import (
    ASI_PREPARE_RECEIPT_SCHEMA_V1,
    ASI_REVIEW_BUNDLE_SCHEMA_V1,
    ASI_SUBMISSION_SCHEMA_V1,
    LIVE_ANNOTATION_SCHEMA_V1,
    MAX_COLLECTION_ITEMS,
    AnnotationEventEnvelope,
    LeverSubmission,
    PrepareReceipt,
    ProtocolRefusalError,
    ReviewBundle,
    _bounded_text,
    _exact_fields,
    _hex64,
    _is_normalized_relative_posix_path,
    _measured_u64,
    _obj,
    _prefixed_sha256,
    _require_schema,
    _u64,
    _unique_bounded_list,
    canonical_sha256_prefixed,
    validate_unified_diff_scope,
)
from .program import MeasuredU64, NoiseModel, Reversibility

__all__ = [
    "ASI_PREPARE_RECEIPT_SCHEMA_V1",
    "ASI_REVIEW_BUNDLE_SCHEMA_V1",
    "ASI_SUBMISSION_SCHEMA_V1",
    "DECISION_LEVER_INVOCATION_SCHEMA_V1",
    "DECISION_LEVER_SCHEMA_V1",
    "DECISION_PREFERENCE_SCHEMA_V1",
    "DECISION_SENSOR_READING_SCHEMA_V1",
    "DECISION_SENSOR_SCHEMA_V1",
    "LIVE_ANNOTATION_SCHEMA_V1",
    "AnnotationEventEnvelope",
    "DecisionSensorReading",
    "ExactReference",
    "LeverDeclaration",
    "LeverInvocation",
    "LeverSubmission",
    "MeasuredF64",
    "PrepareReceipt",
    "ProtocolRefusalError",
    "ReviewBundle",
    "SensorDeclaration",
    "canonical_sha256_prefixed",
    "validate_unified_diff_scope",
]

DECISION_LEVER_SCHEMA_V1 = "synth.decision.lever.v1"
DECISION_LEVER_INVOCATION_SCHEMA_V1 = "synth.decision.lever-invocation.v1"
DECISION_SENSOR_SCHEMA_V1 = "synth.decision.sensor.v1"
DECISION_SENSOR_READING_SCHEMA_V1 = "synth.decision.sensor-reading.v1"
DECISION_PREFERENCE_SCHEMA_V1 = "synth.decision.preference.v1"

MAX_SOURCE_LEVER_BYTES = 16 * 1024 * 1024
MAX_MISSING_EVIDENCE_ITEMS = 64

_VALID_WRITE_MASK_AXES = frozenset(
    {"prompts", "harness", "model", "topology", "compute", "readonly"}
)
_VALID_LEVER_KINDS = frozenset(
    {
        "prompt_patch",
        "source_edit",
        "hyperparam_or_route",
        "branch_action",
        "resource_allocation",
        "diagnostic_probe",
    }
)
_VALID_CHANNEL_KINDS = frozenset(
    {
        "forge_scorer",
        "rhodes_evaluator",
        "container_telemetry",
        "hosted_artifact",
        "research_log",
        "index_retrieval",
    }
)
_VALID_AUTHORITIES = frozenset(
    {"target_evaluator", "forge_verifier", "index_corpus", "observer"}
)
_VALID_MEASUREMENT_STATES = frozenset({"provisional", "settled"})
_VALID_VISIBILITIES = frozenset(
    {"train_only", "settlement_only", "org_scoped", "public"}
)
_VALID_SPLITS = frozenset({"train", "validation", "test"})


@dataclass(frozen=True, slots=True)
class MeasuredF64:
    state: str
    value: float | None = None
    reason_code: str | None = None

    @classmethod
    def from_wire(cls, raw: object, field: str) -> MeasuredF64:
        row = _obj(raw, field)
        state = row.get("state")
        if state == "measured":
            _exact_fields(row, {"state", "value"}, field)
            val = row["value"]
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ProtocolRefusalError(
                    "non_finite_value", f"{field} measured float must be finite"
                )
            return cls(state="measured", value=float(val))
        if state == "unavailable":
            _exact_fields(row, {"state", "reason_code"}, field)
            reason = _bounded_text(row["reason_code"], f"{field}.reason_code", 64)
            return cls(state="unavailable", reason_code=reason)
        raise ProtocolRefusalError(
            "wire_decode_error", f"{field} state must be 'measured' or 'unavailable'"
        )


@dataclass(frozen=True, slots=True)
class ExactReference:
    source: str
    kind: str
    record_id: str
    revision: str
    digest_sha256: str

    @classmethod
    def from_wire(cls, raw: object) -> ExactReference:
        row = _obj(raw, "exact_reference")
        _exact_fields(
            row,
            {"source", "kind", "record_id", "revision", "digest_sha256"},
            "exact_reference",
        )
        return cls(
            source=_bounded_text(row["source"], "exact_reference.source", 128),
            kind=_bounded_text(row["kind"], "exact_reference.kind", 128),
            record_id=_bounded_text(row["record_id"], "exact_reference.record_id", 256),
            revision=_bounded_text(row["revision"], "exact_reference.revision", 128),
            digest_sha256=_hex64(row["digest_sha256"], "exact_reference.digest_sha256"),
        )


@dataclass(frozen=True, slots=True)
class LeverDeclaration:
    schema_version: str
    lever_id: str
    kind: str
    binding: str
    write_mask_axis: str
    media_type: str
    max_bytes: int
    abi: str | None
    required_capabilities: tuple[str, ...]
    preconditions: tuple[str, ...]
    reversibility: Reversibility
    validator_ref: str
    admit_ref: str
    estimated_cost_micros: MeasuredU64
    estimated_latency_ms: int

    @classmethod
    def from_wire(cls, raw: object) -> LeverDeclaration:
        row = _obj(raw, "lever_declaration")
        _exact_fields(
            row,
            {
                "schema_version", "lever_id", "kind", "binding", "write_mask_axis",
                "media_type", "max_bytes", "abi", "required_capabilities",
                "preconditions", "reversibility", "validator_ref", "admit_ref",
                "estimated_cost_micros", "estimated_latency_ms",
            },
            "lever_declaration",
        )
        schema_version = _require_schema(row, DECISION_LEVER_SCHEMA_V1)
        lever_id = _bounded_text(row["lever_id"], "lever.lever_id", 128)
        kind = row["kind"]
        if not isinstance(kind, str) or kind not in _VALID_LEVER_KINDS:
            raise ProtocolRefusalError("wire_decode_error", f"unsupported lever kind {kind!r}")
        binding = _bounded_text(row["binding"], "lever.binding", 512)
        axis = row["write_mask_axis"]
        if not isinstance(axis, str) or axis not in _VALID_WRITE_MASK_AXES:
            raise ProtocolRefusalError(
                "invalid_write_mask_axis", f"invalid write_mask_axis {axis!r}"
            )
        media_type = _bounded_text(row["media_type"], "lever.media_type", 128)
        max_bytes = _u64(row["max_bytes"], "lever.max_bytes")
        if max_bytes > MAX_SOURCE_LEVER_BYTES:
            raise ProtocolRefusalError(
                "lever_max_bytes_exceeded",
                f"lever max_bytes {max_bytes} exceeds {MAX_SOURCE_LEVER_BYTES}",
            )
        raw_abi = row["abi"]
        abi = None if raw_abi is None else _bounded_text(raw_abi, "lever.abi", 512)
        req_caps = _unique_bounded_list(
            row["required_capabilities"], "lever.required_capabilities", MAX_COLLECTION_ITEMS, 128
        )
        preconds = _unique_bounded_list(
            row["preconditions"], "lever.preconditions", MAX_COLLECTION_ITEMS, 128
        )
        if kind == "source_edit":
            if max_bytes == 0 or abi is None or not _is_normalized_relative_posix_path(binding):
                raise ProtocolRefusalError(
                    "invalid_lever_abi",
                    "source_edit requires positive max_bytes, ABI, and normalized relative POSIX path",
                )
        elif kind == "prompt_patch":
            if max_bytes == 0 or abi is not None or "/" in binding or "\\" in binding:
                raise ProtocolRefusalError(
                    "invalid_lever_abi",
                    "prompt_patch requires positive max_bytes and forbids ABI/path separators",
                )
        try:
            rev = Reversibility.from_wire(row["reversibility"])
        except ValueError as exc:
            raise ProtocolRefusalError("wire_decode_error", str(exc)) from exc
        return cls(
            schema_version=schema_version,
            lever_id=lever_id,
            kind=kind,
            binding=binding,
            write_mask_axis=axis,
            media_type=media_type,
            max_bytes=max_bytes,
            abi=abi,
            required_capabilities=req_caps,
            preconditions=preconds,
            reversibility=rev,
            validator_ref=_bounded_text(row["validator_ref"], "lever.validator_ref", 256),
            admit_ref=_bounded_text(row["admit_ref"], "lever.admit_ref", 256),
            estimated_cost_micros=_measured_u64(
                row["estimated_cost_micros"], "lever.estimated_cost_micros"
            ),
            estimated_latency_ms=_u64(
                row["estimated_latency_ms"], "lever.estimated_latency_ms"
            ),
        )


@dataclass(frozen=True, slots=True)
class LeverInvocation:
    schema_version: str
    operation_id: str
    lever_id: str
    parent_digest: str
    contract_digest: str
    expected_generation: int
    hypothesis_ref: ExactReference
    payload_digest: str
    max_charge_micros: int
    resource_request_id: str | None

    @classmethod
    def from_wire(cls, raw: object) -> LeverInvocation:
        row = _obj(raw, "lever_invocation")
        _exact_fields(
            row,
            {
                "schema_version", "operation_id", "lever_id", "parent_digest",
                "contract_digest", "expected_generation", "hypothesis_ref",
                "payload_digest", "max_charge_micros", "resource_request_id",
            },
            "lever_invocation",
        )
        req_id = row["resource_request_id"]
        return cls(
            schema_version=_require_schema(row, DECISION_LEVER_INVOCATION_SCHEMA_V1),
            operation_id=_bounded_text(
                row["operation_id"], "lever_invocation.operation_id", 128
            ),
            lever_id=_bounded_text(row["lever_id"], "lever_invocation.lever_id", 128),
            parent_digest=_prefixed_sha256(
                row["parent_digest"], "lever_invocation.parent_digest"
            ),
            contract_digest=_prefixed_sha256(
                row["contract_digest"], "lever_invocation.contract_digest"
            ),
            expected_generation=_u64(
                row["expected_generation"], "lever_invocation.expected_generation"
            ),
            hypothesis_ref=ExactReference.from_wire(row["hypothesis_ref"]),
            payload_digest=_prefixed_sha256(
                row["payload_digest"], "lever_invocation.payload_digest"
            ),
            max_charge_micros=_u64(
                row["max_charge_micros"], "lever_invocation.max_charge_micros"
            ),
            resource_request_id=None
            if req_id is None
            else _bounded_text(req_id, "lever_invocation.resource_request_id", 128),
        )


@dataclass(frozen=True, slots=True)
class SensorDeclaration:
    schema_version: str
    sensor_id: str
    channel_kind: str
    authority: str
    measurement_state: str
    visibility: str
    splits: tuple[str, ...]
    unit: str
    bounds: tuple[float, float] | None
    latency_p50_ms: int
    latency_p95_ms: int
    cost_estimate_micros: MeasuredU64
    noise_model: NoiseModel
    fields: tuple[str, ...]

    @classmethod
    def from_wire(cls, raw: object) -> SensorDeclaration:
        row = _obj(raw, "sensor_declaration")
        _exact_fields(
            row,
            {
                "schema_version", "sensor_id", "channel_kind", "authority",
                "measurement_state", "visibility", "splits", "unit", "bounds",
                "latency_p50_ms", "latency_p95_ms", "cost_estimate_micros",
                "noise_model", "fields",
            },
            "sensor_declaration",
        )
        schema_version = _require_schema(row, DECISION_SENSOR_SCHEMA_V1)
        sensor_id = _bounded_text(row["sensor_id"], "sensor.sensor_id", 128)
        channel_kind = row["channel_kind"]
        authority = row["authority"]
        measurement_state = row["measurement_state"]
        visibility = row["visibility"]
        if (
            not isinstance(channel_kind, str)
            or channel_kind not in _VALID_CHANNEL_KINDS
            or not isinstance(authority, str)
            or authority not in _VALID_AUTHORITIES
            or not isinstance(measurement_state, str)
            or measurement_state not in _VALID_MEASUREMENT_STATES
            or not isinstance(visibility, str)
            or visibility not in _VALID_VISIBILITIES
        ):
            raise ProtocolRefusalError("wire_decode_error", "unsupported sensor enum field")
        splits = _unique_bounded_list(row["splits"], "sensor.splits", 3, 32)
        if not splits or any(s not in _VALID_SPLITS for s in splits):
            raise ProtocolRefusalError(
                "invalid_sensor_config", "splits must be nonempty subset of train|validation|test"
            )
        if visibility == "train_only" and splits != ("train",):
            raise ProtocolRefusalError(
                "invalid_sensor_config", "train_only sensor must bind only the 'train' split"
            )
        if authority == "observer" and measurement_state == "settled":
            raise ProtocolRefusalError(
                "invalid_sensor_config",
                "observer sensor cannot declare settled measurement authority",
            )
        raw_bounds = row["bounds"]
        bounds: tuple[float, float] | None = None
        if raw_bounds is not None:
            if (
                not isinstance(raw_bounds, list)
                or len(raw_bounds) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_bounds)
                or raw_bounds[0] >= raw_bounds[1]
            ):
                raise ProtocolRefusalError(
                    "invalid_sensor_config", "bounds must be finite increasing [lo, hi]"
                )
            bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
        p50 = _u64(row["latency_p50_ms"], "sensor.latency_p50_ms")
        p95 = _u64(row["latency_p95_ms"], "sensor.latency_p95_ms")
        if p95 < p50:
            raise ProtocolRefusalError(
                "invalid_sensor_config", "latency_p95_ms must be >= latency_p50_ms"
            )
        fields = _unique_bounded_list(
            row["fields"], "sensor.fields", MAX_COLLECTION_ITEMS, 128
        )
        if not fields:
            raise ProtocolRefusalError("invalid_sensor_config", "fields must be nonempty")
        try:
            noise = NoiseModel.from_wire(row["noise_model"])
        except ValueError as exc:
            raise ProtocolRefusalError("invalid_sensor_config", str(exc)) from exc
        return cls(
            schema_version=schema_version,
            sensor_id=sensor_id,
            channel_kind=channel_kind,
            authority=authority,
            measurement_state=measurement_state,
            visibility=visibility,
            splits=splits,
            unit=_bounded_text(row["unit"], "sensor.unit", 64),
            bounds=bounds,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            cost_estimate_micros=_measured_u64(
                row["cost_estimate_micros"], "sensor.cost_estimate_micros"
            ),
            noise_model=noise,
            fields=fields,
        )


@dataclass(frozen=True, slots=True)
class DecisionSensorReading:
    schema_version: str
    reading_id: str
    sensor_id: str
    intervention_id: str
    attempt_id: str
    candidate_digest: str
    authority: str
    measurement_state: str
    value: MeasuredF64
    uncertainty: float | None
    billed_micros: MeasuredU64
    provenance: ExactReference
    index_corpus: Mapping[str, object] | None
    missing_evidence: tuple[str, ...]
    telemetry: Mapping[str, object]

    @property
    def can_update_measured_reward(self) -> bool:
        return (
            self.authority in {"target_evaluator", "forge_verifier"}
            and self.measurement_state == "settled"
        )

    @classmethod
    def from_wire(cls, raw: object) -> DecisionSensorReading:
        row = _obj(raw, "sensor_reading")
        _exact_fields(
            row,
            {
                "schema_version", "reading_id", "sensor_id", "intervention_id",
                "attempt_id", "candidate_digest", "authority", "measurement_state",
                "value", "uncertainty", "billed_micros", "provenance",
                "index_corpus", "missing_evidence", "telemetry",
            },
            "sensor_reading",
        )
        schema_version = _require_schema(row, DECISION_SENSOR_READING_SCHEMA_V1)
        reading_id = _bounded_text(row["reading_id"], "sensor_reading.reading_id", 128)
        authority = row["authority"]
        measurement_state = row["measurement_state"]
        if (
            not isinstance(authority, str)
            or authority not in _VALID_AUTHORITIES
            or not isinstance(measurement_state, str)
            or measurement_state not in _VALID_MEASUREMENT_STATES
        ):
            raise ProtocolRefusalError("wire_decode_error", "unsupported reading authority/state")
        if authority == "observer" and measurement_state == "settled":
            raise ProtocolRefusalError(
                "invalid_sensor_reading", "observer telemetry cannot be marked settled"
            )
        unc = row["uncertainty"]
        if unc is not None:
            if type(unc) not in (int, float) or not math.isfinite(unc) or unc < 0:
                raise ProtocolRefusalError(
                    "invalid_sensor_reading", "uncertainty must be finite and >= 0"
                )
            unc = float(unc)
        tel = _obj(row["telemetry"], "sensor_reading.telemetry")
        _exact_fields(
            tel,
            {"observed_latency_ms", "preview_ref", "diagnostic_note"},
            "sensor_reading.telemetry",
        )
        if tel["observed_latency_ms"] is not None:
            _u64(tel["observed_latency_ms"], "telemetry.observed_latency_ms")
        if tel["preview_ref"] is not None:
            _bounded_text(tel["preview_ref"], "telemetry.preview_ref", 512)
        if tel["diagnostic_note"] is not None:
            _bounded_text(tel["diagnostic_note"], "telemetry.diagnostic_note", 4096)
        raw_corpus = row["index_corpus"]
        corpus: Mapping[str, object] | None = None
        if raw_corpus is not None:
            corpus = _obj(raw_corpus, "index_corpus")
            _exact_fields(
                corpus,
                {
                    "projection_version", "corpus_generation", "corpus_sequences",
                    "audience", "classification_generation", "disclosure_generation",
                },
                "index_corpus",
            )
            cg = _bounded_text(corpus["corpus_generation"], "index_corpus.corpus_generation", 128)
            if not cg.startswith("cg1.") or len(cg) <= 4:
                raise ProtocolRefusalError(
                    "invalid_bounded_text", "corpus_generation must start with 'cg1.'"
                )
            if corpus["audience"] not in {"synth-index-public-query", "synth-index-query"}:
                raise ProtocolRefusalError("invalid_bounded_text", "unsupported audience")
        return cls(
            schema_version=schema_version,
            reading_id=reading_id,
            sensor_id=_bounded_text(row["sensor_id"], "sensor_reading.sensor_id", 128),
            intervention_id=_bounded_text(
                row["intervention_id"], "sensor_reading.intervention_id", 128
            ),
            attempt_id=_bounded_text(row["attempt_id"], "sensor_reading.attempt_id", 128),
            candidate_digest=_prefixed_sha256(
                row["candidate_digest"], "sensor_reading.candidate_digest"
            ),
            authority=authority,
            measurement_state=measurement_state,
            value=MeasuredF64.from_wire(row["value"], "sensor_reading.value"),
            uncertainty=unc,
            billed_micros=_measured_u64(row["billed_micros"], "sensor_reading.billed_micros"),
            provenance=ExactReference.from_wire(row["provenance"]),
            index_corpus=corpus,
            missing_evidence=_unique_bounded_list(
                row["missing_evidence"],
                "sensor_reading.missing_evidence",
                MAX_MISSING_EVIDENCE_ITEMS,
                128,
            ),
            telemetry=tel,
        )
