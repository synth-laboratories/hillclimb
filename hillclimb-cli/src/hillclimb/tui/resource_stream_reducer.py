"""SSE event folding and reconnect reconciliation for direct sandboxes, private services, scorer, and trials."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeVar

from ..direct_sandboxes import (
    DirectSandboxDirectory,
    DirectSandboxReadState,
    validate_refusal_code,
    validate_timestamp_offset,
)
from ..private_services import (
    PrivateServiceDirectory,
    PrivateServiceInvocation,
    PrivateServiceProbeHealth,
    PrivateServicePublicationStatus,
    PrivateServiceRecord,
    ProviderAbsenceState,
    TeardownReceiptState,
)
from ..scorer_readiness import ScorerDeploymentRecord, ScorerReadinessDirectory
from ..trial_comparisons import TrialComparisonDirectory, TrialComparisonReceipt
from ..tui_model import RunObservation

__all__ = [
    "RESOURCE_EVENT_KINDS",
    "fold_resource_event",
    "mark_all_readback_stale",
    "reconcile_one_directory",
    "reconcile_readback_directories",
]

_TDir = TypeVar(
    "_TDir",
    DirectSandboxDirectory,
    PrivateServiceDirectory,
    ScorerReadinessDirectory,
    TrialComparisonDirectory,
)

PRIVATE_SERVICE_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "private_service.published",
        "private_service.ready",
        "sandbox_service.published",
        "sandbox_service.ready",
        "private_service.probe",
        "private_service.probe_failed",
        "private_service.refused",
        "private_service.invocation",
        "private_service.invocation_settled",
        "private_service.invocation_in_doubt",
        "private_service.invocation_refused",
        "sandbox_service.invocation",
        "private_service.revoked",
        "private_service.teardown",
        "private_service.torndown",
        "private_service.provider_absence",
    }
)

SCORER_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "scorer.deployment",
        "scorer.preparing",
        "scorer.building",
        "scorer.verifying",
        "scorer.ready",
        "scorer.refused",
        "scorer.placement_rejected",
        "scorer.build_failed",
        "scorer.readiness_failed",
        "scorer.invalid_score",
        "rhodes.deployment.accepted",
        "rhodes.deployment.ready",
        "rhodes.deployment.failed",
        "rhodes.deployment.refused",
    }
)

TRIAL_COMPARISON_EVENT_KINDS: frozenset[str] = frozenset(
    {
        "ar_single.trial.updated",
        "ar_single.trial.completed",
        "ar_single.comparison",
        "trial.comparison",
        "comparison.recorded",
    }
)

RESOURCE_EVENT_KINDS: frozenset[str] = (
    frozenset({"resource.observation"})
    | PRIVATE_SERVICE_EVENT_KINDS
    | SCORER_EVENT_KINDS
    | TRIAL_COMPARISON_EVENT_KINDS
)


def mark_all_readback_stale(obs: RunObservation) -> dict[str, Any]:
    """Return updated stale copies for all four resource directories without mutating counts/cursors."""
    return {
        "direct_sandboxes": obs.direct_sandboxes.mark_stale() if obs.direct_sandboxes is not None else None,
        "private_services": obs.private_services.mark_stale() if obs.private_services is not None else None,
        "scorer_readiness": obs.scorer_readiness.mark_stale() if obs.scorer_readiness is not None else None,
        "trial_comparisons": obs.trial_comparisons.mark_stale() if obs.trial_comparisons is not None else None,
    }


def reconcile_one_directory(
    current: _TDir | None,
    incoming: _TDir | None,
    *,
    terminal_only: bool,
    unfenced_poll: bool,
) -> _TDir | None:
    """Reconcile one readback directory across reconnect, unavailability, and post-teardown."""
    if incoming is None:
        if current is None:
            return None
        if current.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE):
            if terminal_only or unfenced_poll:
                return current.mark_stale()
        return current
    if (
        current is not None
        and current.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE)
        and incoming.state is DirectSandboxReadState.TEMPORARILY_UNAVAILABLE
    ):
        return current.mark_stale()
    return incoming


def reconcile_readback_directories(
    current: RunObservation,
    incoming: RunObservation,
) -> dict[str, Any]:
    """Reconcile all four resource directories independently of run event cursors."""
    return {
        "direct_sandboxes": reconcile_one_directory(
            current.direct_sandboxes,
            incoming.direct_sandboxes,
            terminal_only=incoming.terminal_result_only,
            unfenced_poll=incoming.unfenced_poll,
        ),
        "private_services": reconcile_one_directory(
            current.private_services,
            incoming.private_services,
            terminal_only=incoming.terminal_result_only,
            unfenced_poll=incoming.unfenced_poll,
        ),
        "scorer_readiness": reconcile_one_directory(
            current.scorer_readiness,
            incoming.scorer_readiness,
            terminal_only=incoming.terminal_result_only,
            unfenced_poll=incoming.unfenced_poll,
        ),
        "trial_comparisons": reconcile_one_directory(
            current.trial_comparisons,
            incoming.trial_comparisons,
            terminal_only=incoming.terminal_result_only,
            unfenced_poll=incoming.unfenced_poll,
        ),
    }


def _upsert_service_record(
    directory: PrivateServiceDirectory | None,
    record: PrivateServiceRecord,
) -> PrivateServiceDirectory:
    existing_items = directory.items if directory is not None else ()
    existing_invs = directory.invocations if directory is not None else ()
    truncated = directory.truncated if directory is not None and directory.truncated is not None else False
    next_after = directory.next_after if directory is not None else None
    found = any(item.service_id == record.service_id for item in existing_items)
    if found:
        merged = tuple(
            record if item.service_id == record.service_id else item for item in existing_items
        )
    else:
        merged = existing_items + (record,)
    return PrivateServiceDirectory(
        state=DirectSandboxReadState.AVAILABLE,
        items=merged,
        invocations=existing_invs,
        truncated=truncated,
        next_after=next_after,
    )


def _upsert_invocation(
    directory: PrivateServiceDirectory | None,
    inv: PrivateServiceInvocation,
) -> PrivateServiceDirectory:
    existing_items = directory.items if directory is not None else ()
    existing_invs = directory.invocations if directory is not None else ()
    truncated = directory.truncated if directory is not None and directory.truncated is not None else False
    next_after = directory.next_after if directory is not None else None

    matched_service = False
    next_items: list[PrivateServiceRecord] = []
    for svc in existing_items:
        if svc.service_id != inv.service_id:
            next_items.append(svc)
            continue
        matched_service = True
        if any(x.invocation_id == inv.invocation_id for x in svc.invocations):
            svc_invs = tuple(inv if x.invocation_id == inv.invocation_id else x for x in svc.invocations)
        else:
            svc_invs = svc.invocations + (inv,)
        next_items.append(replace(svc, invocations=svc_invs))

    if matched_service:
        return PrivateServiceDirectory(
            state=DirectSandboxReadState.AVAILABLE,
            items=tuple(next_items),
            invocations=tuple(x for x in existing_invs if x.invocation_id != inv.invocation_id),
            truncated=truncated,
            next_after=next_after,
        )
    if any(x.invocation_id == inv.invocation_id for x in existing_invs):
        next_invs = tuple(inv if x.invocation_id == inv.invocation_id else x for x in existing_invs)
    else:
        next_invs = existing_invs + (inv,)
    return PrivateServiceDirectory(
        state=DirectSandboxReadState.AVAILABLE,
        items=existing_items,
        invocations=next_invs,
        truncated=truncated,
        next_after=next_after,
    )


def _fold_private_service_event(
    obs: RunObservation,
    base: RunObservation,
    kind: str,
    body: Mapping[str, Any],
    next_progress: float,
) -> tuple[RunObservation, bool]:
    payload = body.get("service") if isinstance(body.get("service"), Mapping) else body
    directory = obs.private_services
    if kind in {
        "private_service.invocation",
        "private_service.invocation_settled",
        "private_service.invocation_in_doubt",
        "private_service.invocation_refused",
        "sandbox_service.invocation",
    }:
        inv_raw = body.get("invocation") if isinstance(body.get("invocation"), Mapping) else body
        try:
            inv = PrivateServiceInvocation.from_payload(inv_raw)
        except (TypeError, ValueError):
            return replace(base, last_progress_at_epoch_s=next_progress), False
        return (
            replace(base, private_services=_upsert_invocation(directory, inv), last_progress_at_epoch_s=next_progress),
            False,
        )

    service_id = payload.get("service_id") if isinstance(payload.get("service_id"), str) else None
    existing = next(
        (svc for svc in (directory.items if directory is not None else ()) if svc.service_id == service_id),
        None,
    )

    if kind in {"private_service.probe", "private_service.probe_failed"} and existing is not None:
        raw_health = payload.get("probe_health") or payload.get("health") or (
            "unhealthy" if kind == "private_service.probe_failed" else "healthy"
        )
        try:
            probe_health = PrivateServiceProbeHealth(
                "healthy" if raw_health == "reachable" else str(raw_health)
            )
            raw_ref = payload.get("probe_refusal") or payload.get("refusal_code") or payload.get("refusal")
            probe_refusal = validate_refusal_code(raw_ref) if raw_ref is not None else None
            raw_ts = payload.get("probe_observed_at") or payload.get("observed_at")
            probe_ts = validate_timestamp_offset(raw_ts) if raw_ts is not None else existing.probe_observed_at
        except ValueError:
            return replace(base, last_progress_at_epoch_s=next_progress), False
        updated = replace(
            existing,
            probe_health=probe_health,
            probe_refusal=probe_refusal,
            probe_observed_at=probe_ts,
        )
        return replace(base, private_services=_upsert_service_record(directory, updated), last_progress_at_epoch_s=next_progress), False

    if kind in {
        "private_service.revoked",
        "private_service.teardown",
        "private_service.torndown",
        "private_service.provider_absence",
    } and existing is not None:
        try:
            changes: dict[str, Any] = {}
            if kind == "private_service.revoked":
                rev_at = payload.get("revoked_at")
                if rev_at is not None:
                    changes["revoked_at"] = validate_timestamp_offset(rev_at)
                changes["publication_status"] = PrivateServicePublicationStatus.REVOKED
                changes["teardown_state"] = TeardownReceiptState(
                    str(payload.get("teardown_state") or "revoked")
                )
            elif kind in {"private_service.teardown", "private_service.torndown"}:
                changes["teardown_state"] = TeardownReceiptState(
                    str(payload.get("teardown_state") or ("torndown" if kind.endswith("torndown") else "complete"))
                )
                if payload.get("teardown_confirmed_at") is not None:
                    changes["teardown_confirmed_at"] = validate_timestamp_offset(payload["teardown_confirmed_at"])
                if payload.get("custody_phase") is not None:
                    changes["custody_phase"] = str(payload["custody_phase"])
            elif kind == "private_service.provider_absence":
                raw_abs = payload.get("provider_absence") or "confirmed_absent"
                changes["provider_absence"] = ProviderAbsenceState(
                    "confirmed_absent" if raw_abs in (True, "absent") else str(raw_abs)
                )
                if payload.get("provider_absence_checked_at") is not None:
                    changes["provider_absence_checked_at"] = validate_timestamp_offset(payload["provider_absence_checked_at"])
            updated = replace(existing, **changes)
        except ValueError:
            return replace(base, last_progress_at_epoch_s=next_progress), False
        return replace(base, private_services=_upsert_service_record(directory, updated), last_progress_at_epoch_s=next_progress), False

    if kind == "private_service.refused" and existing is None and "resource_id" not in payload:
        raw_ref = payload.get("refusal_code") or payload.get("refusal") or payload.get("code")
        try:
            code = validate_refusal_code(raw_ref) if raw_ref is not None else None
        except ValueError:
            code = None
        return (
            replace(
                base,
                private_services=PrivateServiceDirectory(DirectSandboxReadState.REFUSED, refusal_code=code),
                last_progress_at_epoch_s=next_progress,
            ),
            False,
        )

    try:
        rec = PrivateServiceRecord.from_payload(payload)
    except (TypeError, ValueError):
        return replace(base, last_progress_at_epoch_s=next_progress), False
    return replace(base, private_services=_upsert_service_record(directory, rec), last_progress_at_epoch_s=next_progress), False


def _fold_scorer_event(
    obs: RunObservation,
    base: RunObservation,
    kind: str,
    body: Mapping[str, Any],
    next_progress: float,
) -> tuple[RunObservation, bool]:
    default_state_map = {
        "scorer.preparing": "preparing",
        "scorer.building": "building",
        "scorer.verifying": "verifying",
        "scorer.ready": "ready",
        "scorer.placement_rejected": "placement_rejected",
        "scorer.build_failed": "build_failed",
        "scorer.readiness_failed": "readiness_failed",
        "scorer.invalid_score": "invalid_score",
        "scorer.refused": "refused",
        "rhodes.deployment.accepted": "preparing",
        "rhodes.deployment.ready": "ready",
        "rhodes.deployment.failed": "failed",
        "rhodes.deployment.refused": "refused",
    }
    payload = dict(body.get("deployment") if isinstance(body.get("deployment"), Mapping) else body)
    if "state" not in payload and "status" not in payload and kind in default_state_map:
        payload["state"] = default_state_map[kind]
    directory = obs.scorer_readiness
    try:
        parsed = ScorerDeploymentRecord.from_payload(payload)
    except (TypeError, ValueError):
        return replace(base, last_progress_at_epoch_s=next_progress), False

    existing = directory.items if directory is not None else ()
    prev = next((item for item in existing if item.identity == parsed.identity), None)
    if prev is not None:
        parsed = ScorerDeploymentRecord(
            pool_id=parsed.pool_id,
            task_id=parsed.task_id,
            state=parsed.state,
            deployment_revision=parsed.deployment_revision or prev.deployment_revision,
            build_digest=parsed.build_digest or prev.build_digest,
            deployment_id=parsed.deployment_id or prev.deployment_id,
            package_digest=parsed.package_digest or prev.package_digest,
            source_content_hash=parsed.source_content_hash or prev.source_content_hash,
            image_ref=parsed.image_ref or prev.image_ref,
            interface_mode=parsed.interface_mode or prev.interface_mode,
            provider=parsed.provider or prev.provider,
            offer_id=parsed.offer_id or prev.offer_id,
            error_code=parsed.error_code,
            stage=parsed.stage or prev.stage,
            failure_detail=parsed.failure_detail,
            updated_at=parsed.updated_at or prev.updated_at,
        )
        merged = tuple(parsed if item.identity == parsed.identity else item for item in existing)
    else:
        merged = existing + (parsed,)
    next_dir = ScorerReadinessDirectory(
        state=DirectSandboxReadState.AVAILABLE,
        items=merged,
        truncated=directory.truncated if directory is not None and directory.truncated is not None else False,
        next_after=directory.next_after if directory is not None else None,
    )
    return replace(base, scorer_readiness=next_dir, last_progress_at_epoch_s=next_progress), False


def _fold_trial_comparison_event(
    obs: RunObservation,
    base: RunObservation,
    body: Mapping[str, Any],
    next_progress: float,
) -> tuple[RunObservation, bool]:
    payload = body.get("trial_comparison") if isinstance(body.get("trial_comparison"), Mapping) else (
        body.get("comparison") if isinstance(body.get("comparison"), Mapping) else body
    )
    try:
        receipt = TrialComparisonReceipt.from_payload(payload)
    except (TypeError, ValueError):
        return replace(base, last_progress_at_epoch_s=next_progress), False
    directory = obs.trial_comparisons
    existing = directory.items if directory is not None else ()
    if any(item.trial_id == receipt.trial_id for item in existing):
        merged = tuple(receipt if item.trial_id == receipt.trial_id else item for item in existing)
    else:
        merged = existing + (receipt,)
    next_dir = TrialComparisonDirectory(
        state=DirectSandboxReadState.AVAILABLE,
        items=merged,
        truncated=directory.truncated if directory is not None and directory.truncated is not None else False,
        next_after=directory.next_after if directory is not None else None,
    )
    return replace(base, trial_comparisons=next_dir, last_progress_at_epoch_s=next_progress), False


def fold_resource_event(
    obs: RunObservation,
    base: RunObservation,
    kind: str,
    body: Mapping[str, Any],
    next_progress: float,
) -> tuple[RunObservation, bool] | None:
    """Fold SSE resource/service/scorer/trial deltas without mutating unrelated axes or resource_after cursors."""
    if kind == "resource.observation":
        statuses = body.get("resources") if isinstance(body.get("resources"), Mapping) else {}
        next_obs = base
        if "sandboxes" in body or "sandboxes" in statuses:
            sb_dir = DirectSandboxDirectory.from_sandboxes(
                body.get("sandboxes") if isinstance(body.get("sandboxes"), Mapping) else None,
                read_status=statuses.get("sandboxes"),
            )
            if sb_dir is not None:
                next_obs = replace(next_obs, direct_sandboxes=sb_dir)
        if any(k in body for k in ("private_services", "services")) or any(k in statuses for k in ("private_services", "services")):
            raw_svc = body.get("private_services") if "private_services" in body else body.get("services")
            svc_dir = PrivateServiceDirectory.from_bundle(
                raw_svc if isinstance(raw_svc, Mapping) else None,
                read_status=statuses.get("private_services") or statuses.get("services"),
            )
            if svc_dir is not None:
                next_obs = replace(next_obs, private_services=svc_dir)
        if any(k in body for k in ("scorer_readiness", "scorer_deployment")) or any(k in statuses for k in ("scorer_readiness", "scorer_deployment")):
            raw_sc = body.get("scorer_readiness") if "scorer_readiness" in body else body.get("scorer_deployment")
            sc_dir = ScorerReadinessDirectory.from_bundle(
                raw_sc if isinstance(raw_sc, Mapping) else None,
                read_status=statuses.get("scorer_readiness") or statuses.get("scorer_deployment"),
            )
            if sc_dir is not None:
                next_obs = replace(next_obs, scorer_readiness=sc_dir)
        if any(k in body for k in ("trial_comparisons", "comparisons")) or any(k in statuses for k in ("trial_comparisons", "trials")):
            raw_tc = body.get("trial_comparisons") if "trial_comparisons" in body else body.get("comparisons")
            tc_dir = TrialComparisonDirectory.from_bundle(
                raw_tc if isinstance(raw_tc, (Mapping, list)) else None,
                read_status=statuses.get("trial_comparisons") or statuses.get("trials"),
            )
            if tc_dir is not None:
                next_obs = replace(next_obs, trial_comparisons=tc_dir)
        return next_obs, False

    if kind in PRIVATE_SERVICE_EVENT_KINDS:
        return _fold_private_service_event(obs, base, kind, body, next_progress)
    if kind in SCORER_EVENT_KINDS:
        return _fold_scorer_event(obs, base, kind, body, next_progress)
    if kind in TRIAL_COMPARISON_EVENT_KINDS:
        return _fold_trial_comparison_event(obs, base, body, next_progress)
    return None
