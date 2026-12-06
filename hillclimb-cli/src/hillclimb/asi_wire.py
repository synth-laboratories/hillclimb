"""Hardened Python wire contracts for `hillclimb.asi.*` and `synth.live-annotation-protocol.v1`.

Provides strict unknown-field rejection, diff-scope enforcement, self-excluding canonical
SHA-256 digest verification, and exact refusal code parity with Rust.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import PurePosixPath
from string import hexdigits

from .program import MeasuredU64

__all__ = [
    "ASI_PREPARE_RECEIPT_SCHEMA_V1",
    "ASI_REVIEW_BUNDLE_SCHEMA_V1",
    "ASI_SUBMISSION_SCHEMA_V1",
    "LIVE_ANNOTATION_SCHEMA_V1",
    "AnnotationEventEnvelope",
    "LeverSubmission",
    "PrepareReceipt",
    "ProtocolRefusalError",
    "ReviewBundle",
    "canonical_sha256_prefixed",
    "validate_unified_diff_scope",
]

LIVE_ANNOTATION_SCHEMA_V1 = "synth.live-annotation-protocol.v1"
ASI_SUBMISSION_SCHEMA_V1 = "hillclimb.asi.submission.v1"
ASI_PREPARE_RECEIPT_SCHEMA_V1 = "hillclimb.asi.prepare-receipt.v1"
ASI_REVIEW_BUNDLE_SCHEMA_V1 = "hillclimb.asi.review-bundle.v1"

MAX_COLLECTION_ITEMS = 128
MAX_BUNDLE_OBSERVATIONS = 128
MAX_BUNDLE_FINDINGS = 256
MAX_BUNDLE_ARTIFACTS = 128
MAX_OBSERVATION_ATTACHMENTS = 32

_LOWERCASE_HEX = frozenset(hexdigits.lower())
_VALID_SPLITS = frozenset({"train", "validation", "test"})
_VALID_RETRY_DISPOSITIONS = frozenset({"retryable", "in_doubt", "terminal"})
_VALID_CLOSE_OUTCOMES = frozenset({"drain", "worker_failure", "stopped"})
_VALID_EVIDENCE_VISIBILITIES = frozenset(
    {"public_train", "private_verifier", "held_out"}
)


class ProtocolRefusalError(ValueError):
    """Fail-closed wire refusal carrying the exact machine-readable code shared with Rust."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def canonical_sha256_prefixed(payload: object) -> str:
    """Compute canonical `'sha256:<64 lowercase hex>'` matching Rust `canonical_sha256_prefixed`."""
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _obj(raw: object, label: str) -> Mapping[str, object]:
    if not isinstance(raw, Mapping) or any(not isinstance(k, str) for k in raw):
        raise ProtocolRefusalError("wire_decode_error", f"{label} must be a JSON object")
    return raw


def _exact_fields(row: Mapping[str, object], expected: AbstractSet[str], label: str) -> None:
    if row.keys() != expected:
        extra = sorted(set(row.keys()) - set(expected))
        missing = sorted(set(expected) - set(row.keys()))
        raise ProtocolRefusalError(
            "wire_decode_error",
            f"{label} fields differ from schema (extra={extra}, missing={missing})",
        )


def _require_schema(row: Mapping[str, object], expected: str) -> str:
    actual = row.get("schema_version")
    if not isinstance(actual, str) or actual != expected:
        raise ProtocolRefusalError(
            "schema_version_mismatch",
            f"expected schema_version '{expected}', got {actual!r}",
        )
    return actual


def _bounded_text(value: object, field: str, max_bytes: int) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or "\x00" in value
        or len(value.encode("utf-8")) > max_bytes
    ):
        raise ProtocolRefusalError(
            "invalid_bounded_text",
            f"{field} must be nonempty UTF-8 within {max_bytes} bytes without NUL",
        )
    return value


def _hex64(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not set(value).issubset(_LOWERCASE_HEX)
    ):
        raise ProtocolRefusalError(
            "invalid_sha256_hex", f"{field} must be 64 lowercase hex characters"
        )
    return value


def _prefixed_sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith("sha256:")
        or len(value) != 71
        or not set(value[7:]).issubset(_LOWERCASE_HEX)
    ):
        raise ProtocolRefusalError(
            "invalid_prefixed_sha256",
            f"{field} must be formatted as 'sha256:<64 lowercase hex>'",
        )
    return value


def _u64(value: object, field: str) -> int:
    if type(value) is not int or value < 0 or value >= 2**64:
        raise ProtocolRefusalError(
            "wire_decode_error", f"{field} must be an unsigned 64-bit integer"
        )
    return value


def _unique_bounded_list(
    raw: object, field: str, max_items: int, max_item_len: int
) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise ProtocolRefusalError("wire_decode_error", f"{field} must be a list")
    if len(raw) > max_items:
        raise ProtocolRefusalError(
            "collection_quota_exceeded", f"{field} exceeds quota of {max_items} items"
        )
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = _bounded_text(item, field, max_item_len)
        if text in seen:
            raise ProtocolRefusalError(
                "duplicate_entry", f"{field} contains duplicate entry '{text}'"
            )
        seen.add(text)
        out.append(text)
    return tuple(out)


def _is_normalized_relative_posix_path(path: str) -> bool:
    if not path or path.startswith("/") or "\\" in path or "\x00" in path:
        return False
    if any(part in {"", ".", ".."} for part in path.split("/")):
        return False
    return str(PurePosixPath(path)) == path


def _measured_u64(raw: object, field: str) -> MeasuredU64:
    try:
        return MeasuredU64.from_wire(raw, field)
    except ValueError as exc:
        msg = str(exc)
        if "reason_code" in msg:
            raise ProtocolRefusalError("invalid_bounded_text", msg) from exc
        raise ProtocolRefusalError("wire_decode_error", msg) from exc


def validate_unified_diff_scope(allowed_path: str, unified_diff: str) -> None:
    """Enforce single-file relative scope, forbidding out-of-scope renames and symlinks."""
    if not _is_normalized_relative_posix_path(allowed_path):
        raise ProtocolRefusalError(
            "diff_scope_violation", "allowed_path must be a normalized relative POSIX path"
        )
    if not isinstance(unified_diff, str) or not unified_diff.strip() or "\x00" in unified_diff:
        raise ProtocolRefusalError(
            "diff_scope_violation", "diff must be nonempty and free of NUL bytes"
        )
    saw_header = False
    for line in unified_diff.splitlines():
        if line.startswith(
            ("new file mode 120", "old mode 120", "new mode 120", "deleted file mode 120")
        ):
            raise ProtocolRefusalError(
                "diff_scope_violation", "symlink file mode 120xxx is forbidden"
            )
        for prefix in ("rename from ", "rename to ", "copy from ", "copy to "):
            if line.startswith(prefix) and line[len(prefix) :].strip() != allowed_path:
                raise ProtocolRefusalError(
                    "diff_scope_violation", "diff rename or copy escapes declared file scope"
                )
        if line.startswith(("--- ", "+++ ")):
            trimmed = line[4:].split("\t", 1)[0].strip()
            if trimmed == "/dev/null":
                raise ProtocolRefusalError(
                    "diff_scope_violation",
                    "creating or deleting files outside parent replacement is forbidden",
                )
            if trimmed.startswith(("a/", "b/")):
                trimmed = trimmed[2:]
            if not _is_normalized_relative_posix_path(trimmed) or trimmed != allowed_path:
                raise ProtocolRefusalError(
                    "diff_scope_violation", "diff header path escapes declared file scope"
                )
            saw_header = True
    if not saw_header:
        raise ProtocolRefusalError(
            "diff_scope_violation", "unified diff missing --- / +++ file headers"
        )


@dataclass(frozen=True, slots=True)
class LeverSubmission:
    schema_version: str
    operation_id: str
    review_id: str
    parent_digest: str
    contract_digest: str
    lever_id: str
    operation: Mapping[str, object]
    payload_digest: str

    @classmethod
    def from_wire(cls, raw: object) -> LeverSubmission:
        row = _obj(raw, "lever_submission")
        _exact_fields(
            row,
            {
                "schema_version", "operation_id", "review_id", "parent_digest",
                "contract_digest", "lever_id", "operation", "payload_digest",
            },
            "lever_submission",
        )
        schema_version = _require_schema(row, ASI_SUBMISSION_SCHEMA_V1)
        op = _obj(row["operation"], "submission.operation")
        kind = op.get("kind")
        if kind == "replace_text":
            _exact_fields(op, {"kind", "field_id", "utf8_text"}, "submission.operation")
            payload = op["utf8_text"]
        elif kind == "replace_source_file":
            _exact_fields(op, {"kind", "path", "utf8_text"}, "submission.operation")
            payload = op["utf8_text"]
        elif kind == "apply_source_diff":
            _exact_fields(
                op, {"kind", "tree_id", "path", "unified_diff"}, "submission.operation"
            )
            _bounded_text(op["tree_id"], "submission.operation.tree_id", 128)
            path, payload = op["path"], op["unified_diff"]
            if not isinstance(path, str) or not isinstance(payload, str):
                raise ProtocolRefusalError("wire_decode_error", "diff path/body must be strings")
            validate_unified_diff_scope(path, payload)
        else:
            raise ProtocolRefusalError("wire_decode_error", f"unsupported operation kind {kind!r}")
        if not isinstance(payload, str):
            raise ProtocolRefusalError("wire_decode_error", "payload must be a string")
        payload_bytes = payload.encode("utf-8")
        if not payload_bytes:
            raise ProtocolRefusalError(
                "empty_submission_payload", "submission payload must be nonempty"
            )
        declared = _prefixed_sha256(row["payload_digest"], "submission.payload_digest")
        computed = "sha256:" + hashlib.sha256(payload_bytes).hexdigest()
        if computed != declared:
            raise ProtocolRefusalError(
                "provenance_digest_mismatch",
                f"payload_digest mismatch: expected {declared}, computed {computed}",
            )
        return cls(
            schema_version=schema_version,
            operation_id=_bounded_text(row["operation_id"], "submission.operation_id", 128),
            review_id=_bounded_text(row["review_id"], "submission.review_id", 128),
            parent_digest=_prefixed_sha256(row["parent_digest"], "submission.parent_digest"),
            contract_digest=_prefixed_sha256(
                row["contract_digest"], "submission.contract_digest"
            ),
            lever_id=_bounded_text(row["lever_id"], "submission.lever_id", 128),
            operation=op,
            payload_digest=declared,
        )


@dataclass(frozen=True, slots=True)
class PrepareReceipt:
    schema_version: str
    operation_id: str
    parent_digest: str
    submitted_content_digest: str
    contract_digest: str
    target_identity: str
    result: Mapping[str, object]

    @classmethod
    def from_wire(cls, raw: object) -> PrepareReceipt:
        row = _obj(raw, "prepare_receipt")
        _exact_fields(
            row,
            {
                "schema_version", "operation_id", "parent_digest",
                "submitted_content_digest", "contract_digest", "target_identity", "result",
            },
            "prepare_receipt",
        )
        schema_version = _require_schema(row, ASI_PREPARE_RECEIPT_SCHEMA_V1)
        res = _obj(row["result"], "prepare_receipt.result")
        status = res.get("status")
        if status == "ready":
            _exact_fields(
                res,
                {"status", "child_digest", "target_binding_id", "validator_digest"},
                "prepare_result",
            )
            _prefixed_sha256(res["child_digest"], "prepare_result.child_digest")
            _bounded_text(res["target_binding_id"], "prepare_result.target_binding_id", 128)
            _prefixed_sha256(res["validator_digest"], "prepare_result.validator_digest")
        elif status == "candidate_invalid":
            _exact_fields(res, {"status", "rule_id", "diagnostic_ref"}, "prepare_result")
            _bounded_text(res["rule_id"], "prepare_result.rule_id", 128)
            _bounded_text(res["diagnostic_ref"], "prepare_result.diagnostic_ref", 512)
        elif status == "infrastructure_error":
            _exact_fields(
                res, {"status", "error_code", "retry_disposition"}, "prepare_result"
            )
            _bounded_text(res["error_code"], "prepare_result.error_code", 128)
            if res["retry_disposition"] not in _VALID_RETRY_DISPOSITIONS:
                raise ProtocolRefusalError(
                    "invalid_retry_disposition",
                    "retry_disposition must be retryable|in_doubt|terminal",
                )
        else:
            raise ProtocolRefusalError("wire_decode_error", f"unknown prepare status {status!r}")
        return cls(
            schema_version=schema_version,
            operation_id=_bounded_text(row["operation_id"], "prepare_receipt.operation_id", 128),
            parent_digest=_prefixed_sha256(
                row["parent_digest"], "prepare_receipt.parent_digest"
            ),
            submitted_content_digest=_prefixed_sha256(
                row["submitted_content_digest"], "prepare_receipt.submitted_content_digest"
            ),
            contract_digest=_prefixed_sha256(
                row["contract_digest"], "prepare_receipt.contract_digest"
            ),
            target_identity=_bounded_text(
                row["target_identity"], "prepare_receipt.target_identity", 256
            ),
            result=res,
        )


@dataclass(frozen=True, slots=True)
class ReviewBundle:
    schema_version: str
    review_id: str
    lane: str
    policy_digest: str
    input_high_waters: Mapping[str, int]
    trigger_event_id: str
    observation_ids: tuple[str, ...]
    finding_versions: Mapping[str, int]
    authorized_artifact_refs: tuple[str, ...]
    manifest_digest: str

    @classmethod
    def from_wire(cls, raw: object) -> ReviewBundle:
        row = _obj(raw, "review_bundle")
        _exact_fields(
            row,
            {
                "schema_version", "review_id", "lane", "policy_digest",
                "input_high_waters", "trigger_event_id", "observation_ids",
                "finding_versions", "authorized_artifact_refs", "manifest_digest",
            },
            "review_bundle",
        )
        schema_version = _require_schema(row, ASI_REVIEW_BUNDLE_SCHEMA_V1)
        high_waters = _obj(row["input_high_waters"], "review_bundle.input_high_waters")
        if not 0 < len(high_waters) <= MAX_COLLECTION_ITEMS:
            raise ProtocolRefusalError(
                "invalid_high_waters", "input_high_waters must contain 1..=128 streams"
            )
        hw_parsed = {k: _u64(v, f"input_high_waters.{k}") for k, v in high_waters.items()}
        obs_ids = _unique_bounded_list(
            row["observation_ids"], "review_bundle.observation_ids", MAX_BUNDLE_OBSERVATIONS, 256
        )
        if not obs_ids:
            raise ProtocolRefusalError(
                "empty_review_bundle", "review bundle must claim at least one observation"
            )
        fvs = _obj(row["finding_versions"], "review_bundle.finding_versions")
        if len(fvs) > MAX_BUNDLE_FINDINGS:
            raise ProtocolRefusalError(
                "collection_quota_exceeded", f"finding_versions exceeds {MAX_BUNDLE_FINDINGS}"
            )
        fv_parsed = {k: _u64(v, f"finding_versions.{k}") for k, v in fvs.items()}
        refs = _unique_bounded_list(
            row["authorized_artifact_refs"],
            "review_bundle.authorized_artifact_refs",
            MAX_BUNDLE_ARTIFACTS,
            512,
        )
        declared = _prefixed_sha256(row["manifest_digest"], "review_bundle.manifest_digest")
        body = dict(row)
        body.pop("manifest_digest", None)
        if canonical_sha256_prefixed(body) != declared:
            raise ProtocolRefusalError("contract_digest_mismatch", "manifest_digest mismatch")
        return cls(
            schema_version=schema_version,
            review_id=_bounded_text(row["review_id"], "review_bundle.review_id", 128),
            lane=_bounded_text(row["lane"], "review_bundle.lane", 256),
            policy_digest=_prefixed_sha256(row["policy_digest"], "review_bundle.policy_digest"),
            input_high_waters=hw_parsed,
            trigger_event_id=_bounded_text(
                row["trigger_event_id"], "review_bundle.trigger_event_id", 128
            ),
            observation_ids=obs_ids,
            finding_versions=fv_parsed,
            authorized_artifact_refs=refs,
            manifest_digest=declared,
        )


@dataclass(frozen=True, slots=True)
class AnnotationEventEnvelope:
    schema_version: str
    run_id: str
    target_identity: str
    stream_id: str
    seq: int | None
    protocol_revision_id: str
    event: Mapping[str, object]
    envelope_digest: str

    @classmethod
    def from_wire(cls, raw: object) -> AnnotationEventEnvelope:
        row = _obj(raw, "annotation_event")
        _exact_fields(
            row,
            {
                "schema_version", "run_id", "target_identity", "stream_id",
                "seq", "protocol_revision_id", "event", "envelope_digest",
            },
            "annotation_event",
        )
        schema_version = _require_schema(row, LIVE_ANNOTATION_SCHEMA_V1)
        prev = row["protocol_revision_id"]
        if (
            not isinstance(prev, str)
            or not prev.startswith("anprev_")
            or len(prev) != 23
            or not set(prev[7:]).issubset(_LOWERCASE_HEX)
        ):
            raise ProtocolRefusalError(
                "invalid_program", "protocol_revision_id must be anprev_<16 lowercase hex>"
            )
        seq = None if row["seq"] is None else _u64(row["seq"], "annotation.seq")
        ev = _obj(row["event"], "annotation.event")
        kind = ev.get("kind")
        if kind == "control":
            _exact_fields(ev, {"kind", "control_type"}, "annotation.event")
            _bounded_text(ev["control_type"], "annotation.control_type", 64)
            if seq is not None:
                raise ProtocolRefusalError(
                    "sequenced_control_frame_forbidden",
                    "unsequenced control frames must carry seq=null",
                )
        elif kind in {"finding", "supersession"}:
            if seq is None or seq == 0:
                raise ProtocolRefusalError(
                    "missing_semantic_sequence", "semantic annotation rows require seq >= 1"
                )
            req = {
                "kind", "finding_id", "observation_id", "parent_digest", "lever_id",
                "rollout_seq", "visibility", "split", "summary", "attachment_refs",
            }
            if kind == "supersession":
                req.add("replaces_finding_id")
            _exact_fields(ev, req, "annotation.event")
            if ev["visibility"] not in _VALID_EVIDENCE_VISIBILITIES:
                raise ProtocolRefusalError("wire_decode_error", "invalid evidence visibility")
            if ev["split"] not in _VALID_SPLITS:
                raise ProtocolRefusalError("invalid_program", "invalid annotation split")
            _prefixed_sha256(ev["parent_digest"], "annotation.parent_digest")
            _bounded_text(ev["summary"], "annotation.summary", 4096)
            _unique_bounded_list(
                ev["attachment_refs"],
                "annotation.attachment_refs",
                MAX_OBSERVATION_ATTACHMENTS,
                512,
            )
        elif kind == "retraction":
            if seq is None or seq == 0:
                raise ProtocolRefusalError(
                    "missing_semantic_sequence", "retraction rows require seq >= 1"
                )
            _exact_fields(ev, {"kind", "target_finding_id", "reason"}, "annotation.event")
            _bounded_text(ev["target_finding_id"], "annotation.target_finding_id", 128)
            _bounded_text(ev["reason"], "annotation.reason", 512)
        elif kind == "close":
            if seq is None or seq == 0:
                raise ProtocolRefusalError(
                    "missing_semantic_sequence", "close rows require seq >= 1"
                )
            _exact_fields(
                ev, {"kind", "outcome", "metered_micros", "tokens"}, "annotation.event"
            )
            if ev["outcome"] not in _VALID_CLOSE_OUTCOMES:
                raise ProtocolRefusalError("wire_decode_error", "invalid close outcome")
            _measured_u64(ev["metered_micros"], "annotation.close.metered_micros")
            _measured_u64(ev["tokens"], "annotation.close.tokens")
        else:
            raise ProtocolRefusalError("wire_decode_error", f"unsupported event kind {kind!r}")
        declared = _prefixed_sha256(row["envelope_digest"], "annotation.envelope_digest")
        body = dict(row)
        body.pop("envelope_digest", None)
        if canonical_sha256_prefixed(body) != declared:
            raise ProtocolRefusalError("contract_digest_mismatch", "envelope_digest mismatch")
        return cls(
            schema_version=schema_version,
            run_id=_bounded_text(row["run_id"], "annotation.run_id", 128),
            target_identity=_bounded_text(
                row["target_identity"], "annotation.target_identity", 256
            ),
            stream_id=_bounded_text(row["stream_id"], "annotation.stream_id", 128),
            seq=seq,
            protocol_revision_id=prev,
            event=ev,
            envelope_digest=declared,
        )
