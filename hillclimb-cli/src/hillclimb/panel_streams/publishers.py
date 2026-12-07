"""Publish bounded shell and Hillclimb run observations as panel-stream events."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Iterator, Mapping
from difflib import unified_diff
from threading import Event
from typing import Any, BinaryIO
from uuid import uuid4

import httpx

from ..client import HillclimbError
from ..gateway_observation import ObservationRateLimit
from ..tui_model import ConnectionState, OutputArtifact, RunObservation, RunSource
from ..tui_sources import observe_run_source
from .client import PanelStreamClient
from .contracts import EVENT_BYTES_MAX, EventKind, StreamError, validate_publication

# Allow a terminating CRLF beyond the maximum JSON record.
_JSONL_READ_MAX = EVENT_BYTES_MAX + 2
_MAX_INLINE_POLICY_BYTES = 16_384
_SHA256 = re.compile(r"[0-9a-f]{64}")
_CLOSEOUT_FLAGS = ("execution_closed", "accounting_final", "cleanup_complete")
_CLOSEOUT_TIMEOUT_SECONDS = 60.0
_MAX_OBSERVATION_BACKOFF_SECONDS = 30.0
_HTTP_STATUS = re.compile(r"\bHTTP ([1-5][0-9]{2})\b")


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"Duplicate JSON key {key!r}")
        document[key] = value
    return document


def iter_jsonl_publications(
    source: BinaryIO, *, stream_id: str
) -> Iterator[dict[str, Any]]:
    """Read producer-authored event_id, kind, and payload from one UTF-8 object per line."""
    line_number = 0
    while line := source.readline(_JSONL_READ_MAX + 1):
        line_number += 1
        record = line.removesuffix(b"\n").removesuffix(b"\r")
        if len(record) > EVENT_BYTES_MAX:
            raise StreamError(
                "event_too_large", f"JSONL line {line_number} exceeds the byte limit"
            )
        if not record.strip():
            continue
        try:
            row = json.loads(
                record.decode("utf-8"), object_pairs_hook=_unique_json_keys
            )
            if not isinstance(row, dict) or row.keys() != {
                "event_id",
                "kind",
                "payload",
            }:
                raise StreamError(
                    "invalid_event", "Expected event_id, kind, and payload"
                )
            yield validate_publication({"stream_id": stream_id, **row})
        except StreamError as exc:
            raise StreamError(exc.code, f"JSONL line {line_number}: {exc}") from exc
        except (ValueError, RecursionError) as exc:
            raise StreamError(
                "invalid_event", f"JSONL line {line_number}: invalid UTF-8 JSON"
            ) from exc


def _publish(
    client: PanelStreamClient,
    event: Mapping[str, Any],
    on_receipt: Callable[[dict[str, Any]], None] | None = None,
) -> bool:
    receipt = client.publish(
        event["stream_id"], event["event_id"], event["kind"], event["payload"]
    )
    if on_receipt is not None:
        on_receipt(receipt)
    return receipt["duplicate"] is False


def publish_jsonl(
    client: PanelStreamClient,
    source: BinaryIO,
    *,
    stream_id: str,
    producer_id: str,
    on_receipt: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    """Register a stream, report individual receipts, and count newly committed events."""
    client.register(stream_id, producer_id)
    return sum(
        _publish(client, event, on_receipt)
        for event in iter_jsonl_publications(source, stream_id=stream_id)
    )


def _run_event(
    stream_id: str,
    run_reference: str,
    kind: EventKind,
    identity: object,
    payload: dict[str, Any],
) -> dict[str, Any]:
    # Identical source content keeps its idempotency key across publisher restarts.
    encoded = json.dumps(
        [run_reference, kind, identity, payload], sort_keys=True, allow_nan=False
    )
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    return validate_publication(
        {
            "stream_id": stream_id,
            "event_id": f"run-{digest}",
            "kind": str(kind),
            "payload": payload,
        }
    )


def _record_map(value: object) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        return {}
    return {
        key: row
        for key, row in value.items()
        if isinstance(key, str) and isinstance(row, Mapping)
    }


def _trial_experiment(
    trial: Mapping[str, Any], experiments: Mapping[str, Mapping[str, Any]]
) -> Mapping[str, Any]:
    experiment_id = trial.get("experiment_id")
    revision = trial.get("plan_revision")
    if not isinstance(experiment_id, str) or type(revision) is not int or revision < 1:
        return {}
    revisions = experiments.get(experiment_id, {}).get("revisions")
    if not isinstance(revisions, list) or len(revisions) < revision:
        return {}
    item = revisions[revision - 1]
    return (
        item if isinstance(item, Mapping) and item.get("revision") == revision else {}
    )


def _trial_payload(
    trial_id: str,
    trial: Mapping[str, Any],
    trials: Mapping[str, Mapping[str, Any]],
    experiments: Mapping[str, Mapping[str, Any]],
    attempts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    candidate = trial.get("policy_sha256")
    phase = trial.get("status")
    experiment = _trial_experiment(trial, experiments)
    parent_id = trial.get("parent_trial_id")
    attempt_id = trial.get("attempt_id")
    attempt = attempts.get(attempt_id, {}) if isinstance(attempt_id, str) else {}
    if isinstance(parent_id, str):
        parent = trials.get(parent_id, {}).get("policy_sha256")
    elif trial.get("experiment_id") is not None:
        parent = experiment.get("baseline_policy_sha256")
    else:
        parent = attempt.get("starting_policy")
    if not all(
        isinstance(value, str) and value for value in (candidate, phase, parent)
    ):
        return None
    if not _SHA256.fullmatch(candidate) or not _SHA256.fullmatch(parent):
        return None
    payload = {
        "candidate_id": trial_id,
        "parent_revision": parent,
        "candidate_revision": candidate,
        "phase": phase,
    }
    if (
        isinstance(hypothesis := experiment.get("hypothesis"), str)
        and hypothesis.strip()
    ):
        payload["hypothesis"] = hypothesis
    if isinstance(lane := attempt.get("lane"), str) and lane:
        payload["lane"] = lane
    verification = trial.get("verification")
    if isinstance(verification, Mapping) and isinstance(
        state := verification.get("state"), str
    ):
        payload["decision"] = state
    return payload


def _project_research_trials(
    observation: RunObservation,
) -> Iterator[tuple[EventKind, object, dict[str, Any]]]:
    research = observation.research
    trials = _record_map(research.get("trials"))
    experiments = _record_map(research.get("experiments"))
    raw_attempts = research.get("attempts")
    attempts = (
        {
            row["id"]: row
            for row in raw_attempts
            if isinstance(row, Mapping) and isinstance(row.get("id"), str)
        }
        if isinstance(raw_attempts, list)
        else {}
    )
    for trial_id, trial in trials.items():
        payload = _trial_payload(trial_id, trial, trials, experiments, attempts)
        if payload is None:
            continue
        handoff = observation.best_public_checkpoint
        policy_output_id = trial.get("policy_output_id")
        if policy_output_id is None and (
            handoff is not None
            and trial.get("attempt_id") == handoff.slot_tag
            and trial.get("checkpoint") == handoff.attempt
            and trial.get("policy_sha256") == handoff.policy_sha256
        ):
            policy_output_id = handoff.policy_output_id
        if isinstance(policy_output_id, str) and policy_output_id:
            payload["artifact_id"] = policy_output_id
            yield (
                EventKind.ARTIFACT,
                policy_output_id,
                {
                    "artifact_id": policy_output_id,
                    "title": "Candidate policy",
                    "sha256": payload["candidate_revision"],
                },
            )
        yield EventKind.CANDIDATE, trial_id, payload
        evidence_id = trial.get("output_id") or trial.get("evaluation_id")
        if (
            trial.get("status") == "scored"
            and type(score := trial.get("score")) in (int, float)
            and isinstance(evidence_id, str)
            and evidence_id
        ):
            yield (
                EventKind.MEASUREMENT,
                trial_id,
                {
                    "candidate_id": trial_id,
                    "objective_id": "policy_reward",
                    "value": score,
                    "unit": "normalized_score",
                    "split": "public",
                    "measurement_kind": "evaluation",
                    "evidence_id": evidence_id,
                    "availability": "provisional",
                },
            )
        # Verification is tied to this trial and policy by the run service.
        verification = trial.get("verification")
        if isinstance(verification, Mapping) and type(
            score := verification.get("score")
        ) in (int, float):
            state = verification.get("state")
            if state in {"accepted", "verified"}:
                yield (
                    EventKind.MEASUREMENT,
                    trial_id,
                    {
                        "candidate_id": trial_id,
                        "objective_id": "policy_reward",
                        "value": score,
                        "unit": "normalized_score",
                        "split": "sealed",
                        "measurement_kind": "promotion"
                        if state == "accepted"
                        else "evaluation",
                        "evidence_id": trial_id,
                        "availability": "observed",
                    },
                )


def _project_run(
    observation: RunObservation,
) -> Iterator[tuple[EventKind, object, dict[str, Any]]]:
    # Lifecycle remains the only phase event so the AR stage cannot supersede it.
    yield (
        EventKind.PHASE,
        observation.event_seq,
        {"state": observation.summary.state.value, "label": "Run"},
    )
    closeout = _run_closeout(observation)
    if closeout:
        yield (
            EventKind.EXTENSION,
            "closeout",
            {
                "schema_id": "hillclimb.run-closeout.v1",
                "data": closeout,
            },
        )
    if observation.ar_phase is not None:
        yield (
            EventKind.EXTENSION,
            "ar",
            {
                "schema_id": "hillclimb.ar-phase.v1",
                "data": {"phase": observation.ar_phase.name.lower()},
            },
        )
    if observation.rollouts_completed is not None:
        yield (
            EventKind.PROGRESS,
            "rollouts",
            {"completed": observation.rollouts_completed, "unit": "rollout"},
        )
    evaluation = observation.evaluation_progress
    if evaluation is not None and evaluation.completed_episodes is not None:
        progress: dict[str, Any] = {
            "completed": evaluation.completed_episodes,
            "unit": "episode",
            "label": evaluation.label,
        }
        if evaluation.total_episodes is not None:
            progress["total"] = evaluation.total_episodes
        yield EventKind.PROGRESS, evaluation.evaluation_id, progress
    for point in observation.objective_measurements:
        payload = point.to_payload()
        del payload["schema_version"]
        if not point.unit:
            payload["unit"] = "unspecified"
        if point.split == "public":
            payload["availability"] = "provisional"
        yield EventKind.MEASUREMENT, point.identity, payload

    yield from _project_research_trials(observation)
    if handoff := observation.best_public_checkpoint:
        payload = {
            key: value
            for key, value in handoff.to_payload().items()
            if value is not None and key != "reason"
        }
        yield (
            EventKind.EXTENSION,
            handoff.policy_sha256,
            {
                "schema_id": "hillclimb.ar-candidate-handoff.v1",
                "data": payload,
            },
        )
        if handoff.policy_output_id is not None:
            yield (
                EventKind.ARTIFACT,
                handoff.policy_output_id,
                {
                    "artifact_id": handoff.policy_output_id,
                    "title": "Candidate policy",
                    "sha256": handoff.policy_sha256,
                },
            )


class _PolicyArtifacts:
    """Fetch each immutable run output at most once per observation."""

    def __init__(self, source: RunSource, outputs: tuple[OutputArtifact, ...]) -> None:
        self.source = source
        self.by_id = {artifact.path_or_id: artifact for artifact in outputs}
        self.by_digest = {
            artifact.digest_sha256: artifact
            for artifact in outputs
            if artifact.digest_sha256 is not None
            and artifact.revision_id
            and _can_inline(artifact)
        }
        self.content: dict[str, str] = {}

    def _read(self, artifact: OutputArtifact, expected: str) -> str:
        if artifact.digest_sha256 != expected or not artifact.revision_id:
            raise StreamError(
                "artifact_unpinned",
                "Policy output has no matching revision and digest",
            )
        cached = self.content.get(expected)
        size = artifact.size_bytes
        assert size is not None and 0 <= size <= _MAX_INLINE_POLICY_BYTES
        if cached is not None:
            if len(cached.encode("utf-8")) != size:
                raise StreamError(
                    "artifact_mismatch",
                    "Policy output byte size differs for the same digest",
                )
            return cached

        content = self.source.read_output(artifact, max_bytes=size + 1)
        raw = content.encode("utf-8")
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
            raise StreamError(
                "artifact_mismatch", "Policy bytes do not match the observed digest"
            )
        self.content[expected] = content
        return content

    def inline(self, payload: dict[str, Any]) -> dict[str, Any]:
        artifact = self.by_id.get(payload["artifact_id"])
        if artifact is None or not _can_inline(artifact):
            return payload
        content = self._read(artifact, payload["sha256"])
        return {**payload, "content": content, "media_type": artifact.media_type}

    def diff(self, candidate: Mapping[str, Any]) -> dict[str, Any] | None:
        candidate_artifact = self.by_id.get(candidate.get("artifact_id"))
        parent_sha = candidate["parent_revision"]
        candidate_sha = candidate["candidate_revision"]
        parent_artifact = self.by_digest.get(parent_sha)
        if (
            candidate_artifact is None
            or not _can_inline(candidate_artifact)
            or parent_artifact is None
            or parent_sha == candidate_sha
        ):
            return None
        before = self._read(parent_artifact, parent_sha)
        after = self._read(candidate_artifact, candidate_sha)
        chunk = _unified_policy_diff(before, after, parent_sha, candidate_sha)
        encoded = chunk.encode("utf-8")
        if not chunk or len(encoded) > _MAX_INLINE_POLICY_BYTES:
            return None
        digest = hashlib.sha256(encoded).hexdigest()
        return {
            "artifact_id": f"diff:{digest}",
            "title": "Policy diff",
            "media_type": "text/x-diff",
            "content": chunk,
            "sha256": digest,
        }


def _can_inline(artifact: OutputArtifact) -> bool:
    return (
        artifact.size_bytes is not None
        and 0 <= artifact.size_bytes <= _MAX_INLINE_POLICY_BYTES
    )


def _unified_policy_diff(
    before: str, after: str, parent_sha: str, candidate_sha: str
) -> str:
    return "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
        for line in unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"policy@{parent_sha}",
            tofile=f"policy@{candidate_sha}",
        )
    )


def _require_current(observation: RunObservation) -> None:
    if (
        observation.cached_snapshot
        or observation.connection_state is not ConnectionState.CONNECTED
    ):
        raise StreamError(
            "observation_unavailable",
            "Panel publisher requires a current run observation",
        )


def project_run_observation(
    observation: RunObservation,
    *,
    stream_id: str,
    artifact_source: RunSource | None = None,
) -> Iterator[dict[str, Any]]:
    """Translate typed read-side evidence; preserve absent and stale measurements."""
    _require_current(observation)
    run_reference = observation.summary.qualified_run_id.canonical
    assets = (
        _PolicyArtifacts(artifact_source, observation.outputs)
        if artifact_source is not None
        else None
    )
    for kind, identity, payload in _project_run(observation):
        if kind is EventKind.ARTIFACT and assets is not None:
            payload = assets.inline(payload)
        if (
            kind is EventKind.CANDIDATE
            and assets is not None
            and (diff := assets.diff(payload)) is not None
        ):
            diff_id = diff["artifact_id"]
            yield _run_event(
                stream_id, run_reference, EventKind.ARTIFACT, diff_id, diff
            )
            payload = {**payload, "diff_artifact_id": diff_id}
        yield _run_event(stream_id, run_reference, kind, identity, payload)


def publish_observation(
    client: PanelStreamClient,
    observation: RunObservation,
    *,
    stream_id: str,
    producer_id: str,
) -> int:
    """Commit a projected run observation and report the count of newly committed events."""
    events = tuple(project_run_observation(observation, stream_id=stream_id))
    client.register(stream_id, producer_id)
    return sum(_publish(client, event) for event in events)


def _run_closeout(observation: RunObservation) -> dict[str, bool]:
    return {
        flag: value
        for flag in _CLOSEOUT_FLAGS
        if type(value := observation.raw_status.get(flag)) is bool
    }


def _observation_error(error: BaseException) -> tuple[str, bool, float]:
    if isinstance(error, ObservationRateLimit):
        return "rate_limited", True, error.retry_after_seconds
    if isinstance(error, StreamError):
        return error.code, error.code == "observation_unavailable", 0.0
    if isinstance(error, HillclimbError):
        message = str(error)
        if (status := _HTTP_STATUS.search(message)) is not None:
            http_status = int(status[1])
            return (
                f"http_{http_status}",
                http_status in {408, 425, 429} or http_status >= 500,
                0.0,
            )
        if any(
            known_failure in message
            for known_failure in (
                "different run",
                "invalid payload",
                "invalid JSON",
                "non-object payload",
            )
        ):
            return "observation_invalid", False, 0.0
    if isinstance(error, ValueError):
        return "observation_invalid", False, 0.0
    return "observation_transport", True, 0.0


def _existing_outage(client: PanelStreamClient, stream_id: str) -> str | None:
    # An unavailable transition remains in the journal if the watcher restarts mid-incident.
    for event in reversed(client.snapshot([stream_id])["events"]):
        payload = event["payload"]
        if (
            event["kind"] == EventKind.EXTENSION
            and payload["schema_id"] == "hillclimb.source-health.v1"
        ):
            data = payload["data"]
            if isinstance(data, Mapping) and data.get("state") in (
                "available",
                "unavailable",
            ):
                return event["event_id"] if data["state"] == "unavailable" else None
    return None


def _source_health_event(
    stream_id: str, incident_id: str, *, state: str, code: str | None = None
) -> dict[str, Any]:
    data = {"state": state}
    if code is not None:
        data["code"] = code
    return _run_event(
        stream_id,
        stream_id,
        EventKind.EXTENSION,
        incident_id,
        {
            "schema_id": "hillclimb.source-health.v1",
            "data": data,
        },
    )


def _closeout_wait(
    delay: float, deadline: float | None, closeout: Mapping[str, bool]
) -> float:
    if deadline is None:
        return delay
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        pending = ", ".join(flag for flag, complete in closeout.items() if not complete)
        raise StreamError(
            "run_closeout_pending",
            f"Run still awaiting closeout receipts: {pending}",
        )
    return min(delay, remaining)


def publish_run(
    client: PanelStreamClient,
    source: RunSource,
    *,
    stream_id: str,
    producer_id: str,
    follow: bool = False,
    poll_interval: float = 2.0,
    include_artifact_content: bool = False,
    cancel: Event | None = None,
) -> int:
    """Publish once or follow a run through available terminal closeout receipts."""
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("poll_interval must be positive and finite")
    stopping = cancel if cancel is not None else Event()
    if stopping.is_set():
        return 0
    client.register(stream_id, producer_id)
    seen: set[str] = set()
    committed = 0
    closeout_deadline: float | None = None
    seen_closeout: dict[str, bool] = {}
    incident_id = _existing_outage(client, stream_id) if follow else None
    outage_backoff = min(poll_interval, _MAX_OBSERVATION_BACKOFF_SECONDS)
    while not stopping.is_set():
        try:
            observation = observe_run_source(source)
            _require_current(observation)
        except (HillclimbError, OSError, httpx.RequestError, ValueError) as error:
            if not follow:
                raise
            if stopping.is_set():
                return committed
            code, retryable, server_delay = _observation_error(error)
            if incident_id is None:
                incident_id = uuid4().hex
                committed += _publish(
                    client,
                    _source_health_event(
                        stream_id,
                        incident_id,
                        state="unavailable",
                        code=code,
                    ),
                )
            if not retryable:
                raise StreamError(
                    "source_observation_rejected",
                    f"Gateway observation rejected: {code}",
                ) from error
            delay = _closeout_wait(
                max(outage_backoff, server_delay), closeout_deadline, seen_closeout
            )
            stopping.wait(delay)
            outage_backoff = min(outage_backoff * 2, _MAX_OBSERVATION_BACKOFF_SECONDS)
            continue
        for flag, complete in _run_closeout(observation).items():
            seen_closeout[flag] = seen_closeout.get(flag, False) or complete
        current: set[str] = set()
        for event in project_run_observation(
            observation,
            stream_id=stream_id,
            artifact_source=source if include_artifact_content else None,
        ):
            if stopping.is_set():
                return committed
            event_id = event["event_id"]
            if event_id not in seen and event_id not in current:
                committed += _publish(client, event)
            current.add(event_id)
        if incident_id is not None and not stopping.is_set():
            committed += _publish(
                client,
                _source_health_event(
                    stream_id,
                    incident_id,
                    state="available",
                ),
            )
            incident_id = None
            outage_backoff = min(poll_interval, _MAX_OBSERVATION_BACKOFF_SECONDS)
        if not follow:
            return committed
        delay = poll_interval
        if observation.summary.state.is_terminal:
            pending = [flag for flag, complete in seen_closeout.items() if not complete]
            if not pending:
                return committed
            if closeout_deadline is None:
                closeout_deadline = time.monotonic() + _CLOSEOUT_TIMEOUT_SECONDS
            delay = _closeout_wait(delay, closeout_deadline, seen_closeout)
        seen = current
        stopping.wait(delay)
    return committed
