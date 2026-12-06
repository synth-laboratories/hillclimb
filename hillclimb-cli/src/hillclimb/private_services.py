"""Customer-safe private sandbox service readback contracts (publication, probe, invocation, teardown)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
import re
from typing import Any

from .direct_sandboxes import (
    DirectSandboxReadState,
    classify_directory_conditions,
    parse_readback_envelope_status,
    validate_page_envelope,
    validate_refusal_code,
    validate_safe_label,
    validate_timestamp_offset,
)

__all__ = [
    "PrivateInvocationFinality",
    "PrivateServiceAccountingState",
    "PrivateServiceDirectory",
    "PrivateServiceInvocation",
    "PrivateServiceProbeHealth",
    "PrivateServicePublicationStatus",
    "PrivateServiceRecord",
    "ProviderAbsenceState",
    "TeardownReceiptState",
]

_SERVICE_ID_RE = re.compile(r"svcr_[0-9a-f]{64}")
_INVOCATION_ID_RE = re.compile(r"svci_[0-9a-f]{64}")
_RESULT_REF_RE = re.compile(r"svrr_[0-9a-f]{64}")
_RESOURCE_ID_RE = re.compile(r"sbxr_[0-9a-f]{64}")
_SERVICE_NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,62}")
_CUSTODY_PHASES = frozenset(
    {"creating", "ready", "settling", "deleting", "destroyed", "create_refused", "unknown"}
)
_MAX_PAGE_SIZE = 100


class PrivateServicePublicationStatus(StrEnum):
    PENDING = "pending"
    PUBLISHING = "publishing"
    PUBLISHED = "published"
    REVOKED = "revoked"
    EXPIRED = "expired"
    TORNDOWN = "torndown"
    REFUSED = "refused"
    UNKNOWN = "unknown"


class PrivateServiceProbeHealth(StrEnum):
    UNPROBED = "unprobed"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNVERIFIED = "unverified"
    UNAVAILABLE = "unavailable"
    REFUSED = "refused"
    STALE = "stale"


class PrivateInvocationFinality(StrEnum):
    IN_DOUBT = "in_doubt"
    COMPLETED = "completed"
    REFUSED = "refused"


class PrivateServiceAccountingState(StrEnum):
    UNREPORTED = "unreported"
    PENDING = "pending"
    FINAL = "final"
    IN_DOUBT = "in_doubt"
    UNKNOWN_CHARGE = "unknown_charge"


class ProviderAbsenceState(StrEnum):
    UNCONFIRMED = "unconfirmed"
    PRESENT = "present"
    CONFIRMED_ABSENT = "confirmed_absent"
    IN_DOUBT = "in_doubt"
    REFUSED = "refused"


class TeardownReceiptState(StrEnum):
    UNREPORTED = "unreported"
    ACTIVE = "active"
    REVOKED = "revoked"
    TEARING_DOWN = "tearing_down"
    TORNDOWN = "torndown"
    COMPLETE = "complete"
    FAILED = "failed"
    REFUSED = "refused"


def _service_id(value: object) -> str:
    if not isinstance(value, str) or _SERVICE_ID_RE.fullmatch(value) is None:
        raise ValueError("invalid private service ID")
    return value


def _invocation_id(value: object) -> str:
    if not isinstance(value, str) or _INVOCATION_ID_RE.fullmatch(value) is None:
        raise ValueError("invalid private service invocation ID")
    return value


def _result_ref(value: object) -> str:
    if not isinstance(value, str) or _RESULT_REF_RE.fullmatch(value) is None:
        raise ValueError("invalid private service result_ref")
    return value


def _resource_id(value: object) -> str:
    if not isinstance(value, str) or _RESOURCE_ID_RE.fullmatch(value) is None:
        raise ValueError("invalid sandbox resource_id")
    return value


def _service_name(value: object) -> str:
    if not isinstance(value, str) or _SERVICE_NAME_RE.fullmatch(value) is None:
        raise ValueError("invalid private service name")
    return value


def _parse_probe_health(payload: Mapping[str, Any]) -> tuple[PrivateServiceProbeHealth, str | None, str | None]:
    raw_probe = payload.get("probe") if isinstance(payload.get("probe"), Mapping) else None
    raw_health = (
        raw_probe.get("health") if raw_probe is not None and "health" in raw_probe else (
            raw_probe.get("status") if raw_probe is not None else payload.get("probe_health")
        )
    )
    if raw_health is None:
        health = PrivateServiceProbeHealth.UNPROBED
    elif raw_health == "reachable":
        health = PrivateServiceProbeHealth.HEALTHY
    else:
        try:
            health = PrivateServiceProbeHealth(str(raw_health))
        except ValueError as exc:
            raise ValueError(f"unsupported private service probe_health {raw_health!r}") from exc

    raw_ref = (
        raw_probe.get("refusal") if raw_probe is not None else payload.get("probe_refusal")
    )
    probe_refusal = (
        validate_refusal_code(raw_ref, field="probe_refusal") if raw_ref is not None else None
    )
    raw_ts = (
        raw_probe.get("observed_at") if raw_probe is not None else payload.get("probe_observed_at")
    )
    probe_ts = (
        validate_timestamp_offset(raw_ts, field="probe_observed_at") if raw_ts is not None else None
    )
    return health, probe_refusal, probe_ts


def _parse_accounting(payload: Mapping[str, Any]) -> tuple[bool | None, PrivateServiceAccountingState]:
    raw_acct = payload.get("accounting") if isinstance(payload.get("accounting"), Mapping) else None
    raw_final = (
        raw_acct.get("final") if raw_acct is not None and "final" in raw_acct else payload.get("accounting_final")
    )
    if raw_final is not None and type(raw_final) is not bool:
        raise ValueError("accounting_final must be boolean or null")
    raw_state = (
        raw_acct.get("state") if raw_acct is not None and "state" in raw_acct else payload.get("accounting_state")
    )
    if raw_state is None:
        if raw_final is True:
            acct_state = PrivateServiceAccountingState.FINAL
        elif raw_final is False:
            acct_state = PrivateServiceAccountingState.PENDING
        else:
            acct_state = PrivateServiceAccountingState.UNREPORTED
    else:
        try:
            acct_state = PrivateServiceAccountingState(str(raw_state))
        except ValueError as exc:
            raise ValueError(f"unsupported accounting_state {raw_state!r}") from exc
    return raw_final, acct_state


def _parse_provider_absence(payload: Mapping[str, Any]) -> tuple[ProviderAbsenceState, str | None]:
    raw_abs = (
        payload.get("provider_absence") if isinstance(payload.get("provider_absence"), Mapping) else None
    )
    raw_state = raw_abs.get("state") if raw_abs is not None else payload.get("provider_absence")
    if raw_state is None:
        state = ProviderAbsenceState.UNCONFIRMED
    elif raw_state is True or raw_state == "absent":
        state = ProviderAbsenceState.CONFIRMED_ABSENT
    elif raw_state is False:
        state = ProviderAbsenceState.PRESENT
    else:
        try:
            state = ProviderAbsenceState(str(raw_state))
        except ValueError as exc:
            raise ValueError(f"unsupported provider_absence state {raw_state!r}") from exc
    raw_checked = (
        raw_abs.get("checked_at") if raw_abs is not None else payload.get("provider_absence_checked_at")
    )
    checked_at = (
        validate_timestamp_offset(raw_checked, field="provider_absence_checked_at")
        if raw_checked is not None
        else None
    )
    return state, checked_at


def _parse_teardown(
    payload: Mapping[str, Any], *, revoked_at: str | None
) -> tuple[TeardownReceiptState, str | None]:
    raw_td = payload.get("teardown") if isinstance(payload.get("teardown"), Mapping) else None
    raw_state = (
        raw_td.get("state") if raw_td is not None else payload.get("teardown_state")
    )
    if raw_state is None:
        td_state = (
            TeardownReceiptState.REVOKED if revoked_at is not None else TeardownReceiptState.UNREPORTED
        )
    else:
        try:
            td_state = TeardownReceiptState(str(raw_state))
        except ValueError as exc:
            raise ValueError(f"unsupported teardown_state {raw_state!r}") from exc
    raw_confirmed = (
        raw_td.get("confirmed_at") if raw_td is not None else payload.get("teardown_confirmed_at")
    )
    confirmed_at = (
        validate_timestamp_offset(raw_confirmed, field="teardown_confirmed_at")
        if raw_confirmed is not None
        else None
    )
    return td_state, confirmed_at


@dataclass(frozen=True, slots=True)
class PrivateServiceInvocation:
    invocation_id: str
    service_id: str
    state: PrivateInvocationFinality
    result_ref: str | None = None
    refusal_code: str | None = None
    admitted_at: str | None = None
    finished_at: str | None = None
    accounting_final: bool | None = None
    accounting_state: PrivateServiceAccountingState = PrivateServiceAccountingState.UNREPORTED

    @classmethod
    def from_payload(cls, payload: object) -> PrivateServiceInvocation:
        if not isinstance(payload, Mapping):
            raise TypeError("each private service invocation must be an object")
        inv_id = _invocation_id(payload.get("invocation_id"))
        svc_id = _service_id(payload.get("service_id"))
        raw_state = payload.get("state") or payload.get("finality")
        try:
            state = PrivateInvocationFinality(str(raw_state))
        except ValueError as exc:
            raise ValueError(f"unsupported private invocation finality {raw_state!r}") from exc
        raw_res = payload.get("result_ref")
        result_ref = _result_ref(raw_res) if raw_res not in (None, "") else None
        raw_refusal = payload.get("refusal_code") if payload.get("refusal_code") is not None else payload.get("refusal")
        refusal_code = (
            validate_refusal_code(raw_refusal, field="invocation refusal_code")
            if raw_refusal not in (None, "")
            else None
        )
        admitted_at = (
            validate_timestamp_offset(payload["admitted_at"], field="invocation.admitted_at")
            if payload.get("admitted_at") is not None
            else None
        )
        finished_at = (
            validate_timestamp_offset(payload["finished_at"], field="invocation.finished_at")
            if payload.get("finished_at") is not None
            else None
        )
        acct_final, acct_state = _parse_accounting(payload)
        return cls(
            invocation_id=inv_id,
            service_id=svc_id,
            state=state,
            result_ref=result_ref,
            refusal_code=refusal_code,
            admitted_at=admitted_at,
            finished_at=finished_at,
            accounting_final=acct_final,
            accounting_state=acct_state,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "invocation_id": self.invocation_id,
            "service_id": self.service_id,
            "state": self.state.value,
            "result_ref": self.result_ref,
            "refusal_code": self.refusal_code,
            "admitted_at": self.admitted_at,
            "finished_at": self.finished_at,
            "accounting_final": self.accounting_final,
            "accounting_state": self.accounting_state.value,
        }


@dataclass(frozen=True, slots=True)
class PrivateServiceRecord:
    service_id: str
    resource_id: str
    provider: str
    owner_actor_id: str
    name: str
    port: int
    publication_status: PrivateServicePublicationStatus
    custody_phase: str | None = None
    probe_health: PrivateServiceProbeHealth = PrivateServiceProbeHealth.UNPROBED
    probe_refusal: str | None = None
    probe_observed_at: str | None = None
    accounting_final: bool | None = None
    accounting_state: PrivateServiceAccountingState = PrivateServiceAccountingState.UNREPORTED
    provider_absence: ProviderAbsenceState = ProviderAbsenceState.UNCONFIRMED
    provider_absence_checked_at: str | None = None
    teardown_state: TeardownReceiptState = TeardownReceiptState.UNREPORTED
    teardown_confirmed_at: str | None = None
    created_at: str | None = None
    expires_at: str | None = None
    revoked_at: str | None = None
    refusal_code: str | None = None
    invocations: tuple[PrivateServiceInvocation, ...] = ()

    @classmethod
    def from_payload(cls, payload: object) -> PrivateServiceRecord:
        if not isinstance(payload, Mapping):
            raise TypeError("each private service record must be an object")
        service_id = _service_id(payload.get("service_id"))
        resource_id = _resource_id(payload.get("resource_id"))
        provider = payload.get("provider")
        if provider not in ("boat", "modal"):
            raise ValueError("unsupported private service provider")
        port = payload.get("port")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid private service port")
        created_at = (
            validate_timestamp_offset(payload["created_at"], field="service.created_at")
            if payload.get("created_at") is not None
            else None
        )
        expires_at = (
            validate_timestamp_offset(payload["expires_at"], field="service.expires_at")
            if payload.get("expires_at") is not None
            else None
        )
        revoked_at = (
            validate_timestamp_offset(payload["revoked_at"], field="service.revoked_at")
            if payload.get("revoked_at") is not None
            else None
        )
        raw_custody = payload.get("custody_phase") if payload.get("custody_phase") is not None else payload.get("phase")
        custody_phase = None
        if raw_custody is not None:
            if not isinstance(raw_custody, str) or raw_custody not in _CUSTODY_PHASES:
                raise ValueError(f"unsupported private service custody_phase {raw_custody!r}")
            custody_phase = raw_custody

        raw_pub = payload.get("publication_status") if payload.get("publication_status") is not None else payload.get("status")
        if raw_pub is None:
            pub_status = (
                PrivateServicePublicationStatus.REVOKED
                if revoked_at is not None
                else PrivateServicePublicationStatus.PUBLISHED
            )
        else:
            try:
                pub_status = PrivateServicePublicationStatus(str(raw_pub))
            except ValueError as exc:
                raise ValueError(f"unsupported private service publication_status {raw_pub!r}") from exc

        probe_health, probe_refusal, probe_ts = _parse_probe_health(payload)
        acct_final, acct_state = _parse_accounting(payload)
        absence_state, absence_ts = _parse_provider_absence(payload)
        td_state, td_ts = _parse_teardown(payload, revoked_at=revoked_at)

        raw_refusal = payload.get("refusal_code") if payload.get("refusal_code") is not None else payload.get("refusal")
        refusal_code = (
            validate_refusal_code(raw_refusal, field="service refusal_code")
            if raw_refusal not in (None, "")
            else None
        )
        raw_invocations = payload.get("invocations")
        invocations: tuple[PrivateServiceInvocation, ...] = ()
        if raw_invocations is not None:
            if not isinstance(raw_invocations, list) or len(raw_invocations) > _MAX_PAGE_SIZE:
                raise ValueError("invalid private service invocations array")
            parsed_invs = [PrivateServiceInvocation.from_payload(item) for item in raw_invocations]
            for inv in parsed_invs:
                if inv.service_id != service_id:
                    raise ValueError("invocation service_id does not match parent service")
            if len({inv.invocation_id for inv in parsed_invs}) != len(parsed_invs):
                raise ValueError("duplicate private service invocation_id")
            invocations = tuple(parsed_invs)

        return cls(
            service_id=service_id,
            resource_id=resource_id,
            provider=provider,
            owner_actor_id=validate_safe_label(payload.get("owner_actor_id"), field="owner_actor_id"),
            name=_service_name(payload.get("name")),
            port=port,
            publication_status=pub_status,
            custody_phase=custody_phase,
            probe_health=probe_health,
            probe_refusal=probe_refusal,
            probe_observed_at=probe_ts,
            accounting_final=acct_final,
            accounting_state=acct_state,
            provider_absence=absence_state,
            provider_absence_checked_at=absence_ts,
            teardown_state=td_state,
            teardown_confirmed_at=td_ts,
            created_at=created_at,
            expires_at=expires_at,
            revoked_at=revoked_at,
            refusal_code=refusal_code,
            invocations=invocations,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "service_id": self.service_id,
            "resource_id": self.resource_id,
            "provider": self.provider,
            "owner_actor_id": self.owner_actor_id,
            "name": self.name,
            "port": self.port,
            "publication_status": self.publication_status.value,
            "custody_phase": self.custody_phase,
            "probe_health": self.probe_health.value,
            "probe_refusal": self.probe_refusal,
            "probe_observed_at": self.probe_observed_at,
            "accounting_final": self.accounting_final,
            "accounting_state": self.accounting_state.value,
            "provider_absence": self.provider_absence.value,
            "provider_absence_checked_at": self.provider_absence_checked_at,
            "teardown_state": self.teardown_state.value,
            "teardown_confirmed_at": self.teardown_confirmed_at,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "refusal_code": self.refusal_code,
            "invocations": [inv.to_payload() for inv in self.invocations],
        }


@dataclass(frozen=True, slots=True)
class PrivateServiceDirectory:
    state: DirectSandboxReadState
    items: tuple[PrivateServiceRecord, ...] = ()
    invocations: tuple[PrivateServiceInvocation, ...] = ()
    truncated: bool | None = None
    next_after: str | None = None
    refusal_code: str | None = None

    @property
    def is_empty(self) -> bool:
        return (
            self.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE)
            and not self.items
            and not self.invocations
            and self.truncated is not True
        )

    @property
    def surface_conditions(self) -> tuple[str, ...]:
        return classify_directory_conditions(
            self.state, item_count=len(self.items) + len(self.invocations), truncated=self.truncated
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "conditions": list(self.surface_conditions),
            "items": [item.to_payload() for item in self.items],
            "invocations": [inv.to_payload() for inv in self.invocations],
            "truncated": self.truncated,
            "next_after": self.next_after,
            "refusal_code": self.refusal_code,
        }

    @classmethod
    def from_bundle(
        cls,
        payload: Mapping[str, Any] | None,
        *,
        read_status: object = None,
    ) -> PrivateServiceDirectory | None:
        if (explicit_err := parse_readback_envelope_status(read_status)) is not None:
            refusal_code = None
            if explicit_err is DirectSandboxReadState.REFUSED and isinstance(payload, Mapping):
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                if raw_ref is not None:
                    try:
                        refusal_code = validate_refusal_code(raw_ref)
                    except ValueError:
                        return cls(DirectSandboxReadState.INVALID_RESPONSE)
            return cls(explicit_err, refusal_code=refusal_code)
        if payload is None:
            return None
        try:
            if not isinstance(payload, Mapping):
                raise TypeError("private services directory must be an object")
            raw_status = payload.get("status") or payload.get("state")
            if raw_status == DirectSandboxReadState.REFUSED:
                raw_ref = payload.get("refusal") or payload.get("refusal_code")
                code = validate_refusal_code(raw_ref) if raw_ref is not None else None
                return cls(DirectSandboxReadState.REFUSED, refusal_code=code)
            if raw_status == DirectSandboxReadState.MISSING:
                return cls(DirectSandboxReadState.MISSING)
            if raw_status in (
                DirectSandboxReadState.TEMPORARILY_UNAVAILABLE,
                DirectSandboxReadState.ACCESS_DENIED,
            ):
                return cls(DirectSandboxReadState(str(raw_status)))

            items = payload.get("items")
            if not isinstance(items, list) or len(items) > _MAX_PAGE_SIZE:
                raise ValueError("invalid private services item array")
            records = tuple(PrivateServiceRecord.from_payload(item) for item in items)
            if len({rec.service_id for rec in records}) != len(records):
                raise ValueError("private service_id repeated")

            top_invs: tuple[PrivateServiceInvocation, ...] = ()
            if "invocations" in payload and payload["invocations"] is not None:
                raw_invs = payload["invocations"]
                if not isinstance(raw_invs, list) or len(raw_invs) > _MAX_PAGE_SIZE:
                    raise ValueError("invalid top-level private invocations array")
                parsed_invs = tuple(PrivateServiceInvocation.from_payload(x) for x in raw_invs)
                if len({inv.invocation_id for inv in parsed_invs}) != len(parsed_invs):
                    raise ValueError("duplicate invocation_id")
                top_invs = parsed_invs

            truncated, next_after = validate_page_envelope(
                payload,
                extract_cursor_id=_service_id,
                item_ids=[rec.service_id for rec in records],
                default_truncated_when_omitted=True,
            )
            return cls(
                DirectSandboxReadState.AVAILABLE,
                records,
                top_invs,
                truncated,
                next_after,
            )
        except (TypeError, ValueError):
            return cls(DirectSandboxReadState.INVALID_RESPONSE)

    def mark_stale(self) -> PrivateServiceDirectory:
        if self.state is DirectSandboxReadState.AVAILABLE:
            return replace(self, state=DirectSandboxReadState.STALE)
        return self
