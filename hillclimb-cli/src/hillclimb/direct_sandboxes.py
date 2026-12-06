"""Customer-safe direct sandbox custody and shared readback validation primitives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from enum import StrEnum
import re
from typing import Any

__all__ = [
    "DirectSandbox",
    "DirectSandboxDirectory",
    "DirectSandboxReadState",
    "classify_directory_conditions",
    "has_control_chars",
    "parse_readback_envelope_status",
    "validate_page_envelope",
    "validate_refusal_code",
    "validate_safe_label",
    "validate_timestamp_offset",
]

_RESOURCE_ID = re.compile(r"sbxr_[0-9a-f]{64}")
_REFUSAL = re.compile(r"[a-z0-9_:-]{1,128}")
_PHASES = ("creating", "ready", "settling", "deleting", "destroyed", "create_refused", "unknown")
_MAX_PAGE_SIZE = 100
_SENSITIVE_FIELDS = frozenset(
    {
        "provider_resource_id",
        "provider_id",
        "endpoint",
        "connect_token",
        "auth_token",
        "token",
        "secret",
        "api_key",
        "reservation_ref",
        "provider_generation",
    }
)


class DirectSandboxReadState(StrEnum):
    AVAILABLE = "available"
    STALE = "stale"
    REFUSED = "refused"
    MISSING = "missing"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    ACCESS_DENIED = "access_denied"
    INVALID_RESPONSE = "invalid_response"


def has_control_chars(value: str) -> bool:
    """Return True if value contains ASCII/Unicode control characters (including ESC/CR/LF)."""
    return any(ord(ch) < 32 or ord(ch) == 127 or not ch.isprintable() for ch in value)


def validate_safe_label(value: object, *, field: str = "label", max_len: int = 128) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= max_len or has_control_chars(value):
        raise ValueError(f"invalid {field}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"empty {field}")
    return cleaned


def validate_refusal_code(value: object, *, field: str = "refusal") -> str:
    if not isinstance(value, str) or _REFUSAL.fullmatch(value) is None or has_control_chars(value):
        raise ValueError(f"invalid {field} code")
    return value


def validate_timestamp_offset(value: object, *, field: str = "timestamp") -> str:
    if (
        not isinstance(value, str)
        or len(value) > 40
        or "T" not in value
        or has_control_chars(value)
    ):
        raise ValueError(f"invalid {field}")
    if datetime.fromisoformat(value).utcoffset() is None:
        raise ValueError(f"{field} requires an offset")
    return value


def parse_readback_envelope_status(
    read_status: object,
) -> DirectSandboxReadState | None:
    if read_status in (
        DirectSandboxReadState.REFUSED,
        DirectSandboxReadState.MISSING,
        DirectSandboxReadState.TEMPORARILY_UNAVAILABLE,
        DirectSandboxReadState.ACCESS_DENIED,
        DirectSandboxReadState.INVALID_RESPONSE,
    ):
        return DirectSandboxReadState(read_status)
    return None


def validate_page_envelope(
    page: Mapping[str, Any],
    *,
    extract_cursor_id: Any,
    item_ids: list[str],
    default_truncated_when_omitted: bool = False,
) -> tuple[bool, str | None]:
    """Validate `truncated` and `next_after` invariants consistently across directories."""
    if "truncated" in page:
        truncated = page.get("truncated")
        if type(truncated) is not bool:
            raise ValueError("directory truncated must be a boolean")
    elif default_truncated_when_omitted:
        truncated = "next_after" in page and page["next_after"] is not None
    else:
        raise ValueError("directory truncated must be a boolean")

    raw_next = page.get("next_after")
    if "next_after" in page and raw_next is not None and raw_next != "":
        next_after = extract_cursor_id(raw_next)
    else:
        next_after = None
    if next_after is not None and (not truncated or not item_ids or next_after != item_ids[-1]):
        raise ValueError("invalid directory page continuation")
    return truncated, next_after


def classify_directory_conditions(
    state: DirectSandboxReadState,
    *,
    item_count: int,
    truncated: bool | None,
) -> tuple[str, ...]:
    """Classify canonical readback condition tags cleanly without conflation."""
    if state is DirectSandboxReadState.MISSING:
        return ("missing",)
    if state in (DirectSandboxReadState.REFUSED, DirectSandboxReadState.ACCESS_DENIED):
        return ("refused",)
    if state is DirectSandboxReadState.TEMPORARILY_UNAVAILABLE:
        return ("temporarily_unavailable",)
    if state is DirectSandboxReadState.INVALID_RESPONSE:
        return ("invalid_response",)
    tags: list[str] = []
    if state is DirectSandboxReadState.STALE:
        tags.append("stale")
    if item_count == 0 and truncated is not True:
        tags.append("empty")
    if truncated is True:
        tags.append("truncated")
    if not tags:
        tags.append("available")
    return tuple(tags)


@dataclass(frozen=True, slots=True)
class DirectSandbox:
    resource_id: str
    provider: str
    owner_actor_id: str
    scope: str
    phase: str
    offer_id: str
    created_at: str | None = None
    expires_at: str | None = None
    refusal: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> DirectSandbox:
        if not isinstance(payload, Mapping):
            raise TypeError("each direct sandbox must be an object")
        resource_id = _resource_id(payload.get("resource_id"))
        provider = payload.get("provider")
        if provider not in ("boat", "modal"):
            raise ValueError("unsupported direct sandbox provider")
        scope = payload.get("scope")
        if scope not in ("actor", "run"):
            raise ValueError("unsupported direct sandbox scope")
        phase = payload.get("phase")
        if phase not in _PHASES:
            raise ValueError("unsupported direct sandbox custody phase")
        refusal = payload.get("refusal")
        if "refusal" in payload and refusal is not None:
            refusal = validate_refusal_code(refusal, field="direct sandbox refusal")
        return cls(
            resource_id=resource_id,
            provider=provider,
            owner_actor_id=_label(payload.get("owner_actor_id")),
            scope=scope,
            phase=phase,
            offer_id=_label(payload.get("offer_id")),
            created_at=_timestamp(payload["created_at"]) if payload.get("created_at") is not None else None,
            expires_at=_timestamp(payload["expires_at"]) if payload.get("expires_at") is not None else None,
            refusal=refusal,
        )


@dataclass(frozen=True, slots=True)
class DirectSandboxDirectory:
    state: DirectSandboxReadState
    items: tuple[DirectSandbox, ...] = ()
    truncated: bool | None = None
    next_after: str | None = None
    refusal_code: str | None = None

    @property
    def is_empty(self) -> bool:
        return (
            self.state in (DirectSandboxReadState.AVAILABLE, DirectSandboxReadState.STALE)
            and not self.items
            and self.truncated is not True
        )

    @property
    def surface_conditions(self) -> tuple[str, ...]:
        return classify_directory_conditions(
            self.state, item_count=len(self.items), truncated=self.truncated
        )

    def to_payload(self) -> dict[str, Any]:
        doc = asdict(self)
        if doc.get("refusal_code") is None:
            doc.pop("refusal_code", None)
        return doc

    @classmethod
    def from_sandboxes(
        cls,
        payload: Mapping[str, Any] | None,
        *,
        read_status: object = None,
    ) -> DirectSandboxDirectory | None:
        if (explicit_err := parse_readback_envelope_status(read_status)) is not None:
            refusal_code = None
            if (
                explicit_err is DirectSandboxReadState.REFUSED
                and isinstance(payload, Mapping)
                and isinstance(payload.get("resources"), Mapping)
            ):
                raw_ref = payload["resources"].get("refusal") or payload["resources"].get("refusal_code")
                if raw_ref is not None:
                    try:
                        refusal_code = validate_refusal_code(raw_ref)
                    except ValueError:
                        return cls(DirectSandboxReadState.INVALID_RESPONSE)
            return cls(explicit_err, refusal_code=refusal_code)
        if payload is None or "resources" not in payload:
            return None
        try:
            page = payload["resources"]
            if not isinstance(page, Mapping):
                raise TypeError("direct sandbox directory must be an object")
            raw_page_status = page.get("status")
            if raw_page_status == DirectSandboxReadState.REFUSED:
                raw_ref = page.get("refusal") or page.get("refusal_code")
                code = validate_refusal_code(raw_ref) if raw_ref is not None else None
                return cls(DirectSandboxReadState.REFUSED, refusal_code=code)
            if raw_page_status == DirectSandboxReadState.MISSING:
                return cls(DirectSandboxReadState.MISSING)
            if raw_page_status in (
                DirectSandboxReadState.TEMPORARILY_UNAVAILABLE,
                DirectSandboxReadState.ACCESS_DENIED,
            ):
                return cls(DirectSandboxReadState(raw_page_status))
            items = page.get("items")
            if not isinstance(items, list) or len(items) > _MAX_PAGE_SIZE:
                raise ValueError("invalid direct sandbox item array")
            rows = tuple(DirectSandbox.from_payload(item) for item in items)
            identities = {row.resource_id for row in rows}
            if len(identities) != len(rows):
                raise ValueError("direct sandbox resource ID repeated")
            truncated, next_after = validate_page_envelope(
                page,
                extract_cursor_id=_resource_id,
                item_ids=[row.resource_id for row in rows],
            )
            return cls(DirectSandboxReadState.AVAILABLE, rows, truncated, next_after)
        except (TypeError, ValueError):
            # A newer or malformed resource response must not erase the run observation.
            return cls(DirectSandboxReadState.INVALID_RESPONSE)

    def mark_stale(self) -> DirectSandboxDirectory:
        if self.state is DirectSandboxReadState.AVAILABLE:
            return replace(self, state=DirectSandboxReadState.STALE)
        return self


def _resource_id(value: object) -> str:
    if not isinstance(value, str) or _RESOURCE_ID.fullmatch(value) is None:
        raise ValueError("invalid direct sandbox resource ID")
    return value


def _label(value: object) -> str:
    return validate_safe_label(value, field="direct sandbox label")


def _timestamp(value: object) -> str:
    return validate_timestamp_offset(value, field="direct sandbox timestamp")
