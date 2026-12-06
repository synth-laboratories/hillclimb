"""Hillclimb Beta Index host adapter for Agent Slot MCP tools (SYN-6222).

Slot actors reach Synth Index only through Core's public ``/v1/index`` API with the
run's Synth credential, resolved host-side at call time (never written to the slot
manifest). The plan grant ``affordances.tools.allow_index_search`` gates every tool;
Deep additionally needs the run's opt-in cap
``affordances.tools.index_deep_max_charge_usd``. Ungranted tools are omitted from
``tools/list`` and refused fail-closed in the handler with a typed error.

Core is the authority for scope (``index:search``/``index:read``), org windows,
holds and settlement; its typed refusals pass through unchanged. Every billable call
carries a stable ``Idempotency-Key`` from :class:`IndexLedger`, so a retried call
replays one Core operation and is charged at most once.

Slot budget: a new attempt is admitted only while the slot's Index commitment plus the
call's reserve fits the slot manifest's ``cost_budget_usd_micros``. Zero (or a missing
value) means zero Index spend, the same rule as the Deep cap, never "unbounded". A budget
refusal is recorded in the run ledger as a refused attempt with code
``index_slot_budget_exhausted`` and counted in the spend line's ``refused_attempts``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
import os
from typing import Any, Optional, Protocol
from urllib.parse import quote

import httpx

from .index_ledger import SLOT_BUDGET_EXHAUSTED as _SLOT_BUDGET_EXHAUSTED, IndexBudgetExhausted, IndexLedger, logical_operation_key

__all__ = [
    "INDEX_TOOL_NAMES",
    "CoreIndexTransport",
    "IndexHost",
    "IndexHttpResponse",
    "IndexToolCode",
    "IndexToolError",
    "IndexTransport",
    "build_index_tool_schemas",
]

_STAGE = "hillclimb_index_host"
_DEFAULT_API_BASE = "https://api.usesynth.ai"
_FAST_TIMEOUT_SECONDS = 60.0
# Per-call reserve before Core answers (index-tariff-2026-12-02); Deep reserves its cap.
_FAST_RESERVE = Decimal("0.004")
_SOURCE_RESERVE = Decimal("0.001")


class IndexToolCode(StrEnum):
    NOT_GRANTED = "index_search_not_granted"
    DEEP_NOT_GRANTED = "index_deep_not_granted"
    INVALID_ARGUMENT = "index_invalid_argument"
    CREDENTIALS_UNAVAILABLE = "index_credentials_unavailable"
    OUTCOME_UNKNOWN = "index_outcome_unknown"
    SEARCH_NOT_IN_RUN = "index_search_not_in_run"
    SLOT_BUDGET_EXHAUSTED = _SLOT_BUDGET_EXHAUSTED
    UPSTREAM_INVALID = "index_upstream_response_invalid"


@dataclass(frozen=True, slots=True)
class IndexToolError(Exception):
    """Typed tool refusal; ``upstream`` carries Core's problem fields when Core decided it."""

    code: str
    message: str
    status: Optional[int] = None
    stage: str = _STAGE
    retry_after: Optional[str] = None
    upstream: Mapping[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "stage": self.stage, "message": self.message}
        if self.status is not None:
            out["status"] = self.status
        if self.retry_after is not None:
            out["retry_after"] = self.retry_after
        if self.upstream:
            out["upstream"] = dict(self.upstream)
        return {"error": out}


@dataclass(frozen=True, slots=True)
class IndexHttpResponse:
    status: int
    body: Mapping[str, Any]
    retry_after: Optional[str] = None


class IndexTransport(Protocol):
    def request(
        self, method: str, path: str, *, body: Optional[Mapping[str, Any]], idempotency_key: Optional[str]
    ) -> IndexHttpResponse: ...


class CoreIndexTransport:
    """HTTP transport to Core's public API with the host's Synth credential."""

    def __init__(self, *, api_base: Optional[str] = None, client: Optional[httpx.Client] = None) -> None:
        self._api_base = (api_base or os.getenv("SYNTH_API_BASE_URL") or _DEFAULT_API_BASE).strip().rstrip("/")
        self._client = client or httpx.Client(timeout=_FAST_TIMEOUT_SECONDS)

    def request(
        self, method: str, path: str, *, body: Optional[Mapping[str, Any]], idempotency_key: Optional[str]
    ) -> IndexHttpResponse:
        from .. import provider_auth

        cred = provider_auth.resolve_key("SYNTH_API_KEY")
        if cred is None:
            raise IndexToolError(
                IndexToolCode.CREDENTIALS_UNAVAILABLE,
                "No Synth credential on the slot host. Run `hillclimb login` or set SYNTH_API_KEY.",
            )
        headers = {"Authorization": f"Bearer {cred.key}", "Accept": "application/json"}
        if idempotency_key is not None:
            headers["Idempotency-Key"] = idempotency_key
        try:
            resp = self._client.request(method, self._api_base + path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise IndexToolError(
                IndexToolCode.OUTCOME_UNKNOWN,
                f"Core did not answer ({type(exc).__name__}). Retry with the same arguments; "
                "it replays the same operation and is charged at most once.",
            ) from exc
        try:
            payload = resp.json()
        except ValueError as exc:
            raise IndexToolError(
                IndexToolCode.UPSTREAM_INVALID,
                f"Core answered {resp.status_code} without a JSON body",
                status=resp.status_code,
            ) from exc
        if not isinstance(payload, Mapping):
            raise IndexToolError(IndexToolCode.UPSTREAM_INVALID, "Core body is not a JSON object", status=resp.status_code)
        return IndexHttpResponse(resp.status_code, payload, resp.headers.get("Retry-After"))


INDEX_TOOL_NAMES = frozenset(
    {"index_search", "index_read_source", "index_deep_search", "index_deep_result", "index_deep_cancel"}
)


def build_index_tool_schemas(*, allow_index_search: bool, deep_cap_usd_micros: int) -> list[dict[str, Any]]:
    """Index tools granted to this slot; empty when the plan does not grant Index."""
    if not allow_index_search:
        return []

    def tool(name: str, description: str, props: dict[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
        schema = {"type": "object", "properties": props, "additionalProperties": False, "required": list(required)}
        return {"name": name, "description": description, "inputSchema": schema}

    request_key = {
        "type": "string",
        "maxLength": 64,
        "description": "Optional. Change it to run an identical call again as a new billed operation.",
    }
    search_id = {"type": "string", "pattern": "^isr_[A-Za-z0-9_-]{22}$"}
    tools = [
        tool(
            "index_search",
            "Synth Index Fast search ($0.004 per completed search). Returns ranked exact references "
            "with highlights, the Core receipt and the run's Index spend line.",
            {
                "query": {"type": "string", "minLength": 1, "maxLength": 2048},
                "result_count": {"type": "integer", "minimum": 1, "maximum": 20},
                "request_key": request_key,
            },
            ("query",),
        ),
        tool(
            "index_read_source",
            "Read an exact-source byte window of a revision returned by index_search ($0.001 per read).",
            {
                "contribution_id": {"type": "string", "pattern": "^ctr_[0-9a-f]{32}$"},
                "revision_id": {"type": "string", "pattern": "^rev_[0-9a-f]{32}$"},
                "asset_id": {"type": "string", "minLength": 1},
                "start_byte": {"type": "integer", "minimum": 0},
                "max_bytes": {"type": "integer", "minimum": 1, "maximum": 16384},
                "request_key": request_key,
            },
            ("contribution_id", "revision_id"),
        ),
    ]
    if deep_cap_usd_micros > 0:
        cap = _usd(deep_cap_usd_micros)
        tools += [
            tool(
                "index_deep_search",
                f"Submit an asynchronous Synth Index Deep search (maximum charge {cap} USD; "
                "no answer = $0). Returns the search id; poll index_deep_result.",
                {
                    "query": {"type": "string", "minLength": 1, "maxLength": 2048},
                    "request_key": request_key,
                },
                ("query",),
            ),
            tool(
                "index_deep_result",
                "Reattach to a Deep search of this run: status, then the cited result once completed.",
                {"search_id": search_id},
                ("search_id",),
            ),
            tool("index_deep_cancel", "Cancel a Deep search of this run.", {"search_id": search_id}, ("search_id",)),
        ]
    return tools


def _usd(usd_micros: int) -> str:
    return str((Decimal(usd_micros) / Decimal(1_000_000)).quantize(Decimal("0.000001")).normalize())


class IndexHost:
    """Dispatches Index tool calls for one slot against Core and the run ledger."""

    def __init__(
        self,
        *,
        run_id: str,
        slot_tag: str,
        role: str,
        allow_index_search: bool,
        deep_cap_usd_micros: int,
        slot_budget_usd_micros: int,
        ledger: IndexLedger,
        transport: IndexTransport,
    ) -> None:
        self._run_id = run_id
        self._slot_tag = slot_tag
        self._role = role
        self._allowed = allow_index_search
        self._deep_cap = deep_cap_usd_micros if allow_index_search else 0
        # Zero means zero, as for the Deep cap: a slot with no Index budget admits no Index spend.
        self._budget = Decimal(max(0, slot_budget_usd_micros)) / Decimal(1_000_000)
        self._ledger = ledger
        self._transport = transport

    def call(self, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        if not self._allowed:
            raise IndexToolError(
                IndexToolCode.NOT_GRANTED,
                f"{name} needs affordances.tools.allow_index_search = true in the run request",
            )
        if name == "index_search":
            body: dict[str, Any] = {"query": _text(arguments, "query")}
            _copy_int(arguments, body, "result_count")
            return self._billable(name, "fast", "POST", "/v1/index/search", body, arguments)
        if name == "index_read_source":
            body = {"contribution_id": _text(arguments, "contribution_id"), "revision_id": _text(arguments, "revision_id")}
            if isinstance(arguments.get("asset_id"), str):
                body["asset_id"] = arguments["asset_id"]
            _copy_int(arguments, body, "start_byte")
            _copy_int(arguments, body, "max_bytes")
            return self._billable(name, "source", "POST", "/v1/index/contents", body, arguments)
        if self._deep_cap <= 0:
            raise IndexToolError(
                IndexToolCode.DEEP_NOT_GRANTED,
                f"{name} needs affordances.tools.index_deep_max_charge_usd (Deep opt-in) in the run request",
            )
        if name == "index_deep_search":
            # No deadline argument: Core's 180 s default. A 120 s deadline (inside Core's 30..600)
            # fails Agents' turn runway check on Staging (agents_turn_runway_insufficient).
            limits = {"maximum_charge": {"amount": _usd(self._deep_cap), "currency": "USD"}}
            body = {"query": _text(arguments, "query"), "limits": limits}
            return self._billable(name, "deep", "POST", "/v1/index/searches", body, arguments)
        if name == "index_deep_result":
            return self._deep_result(self._own_search(arguments))
        if name == "index_deep_cancel":
            sid = self._own_search(arguments)
            resp = self._transport.request(
                "POST", f"/v1/index/searches/{quote(sid)}/cancel", body=None, idempotency_key=f"hc-cancel-{sid}"
            )
            return self._observe(sid, resp)
        raise IndexToolError(IndexToolCode.INVALID_ARGUMENT, f"unknown Index tool {name!r}")

    def spend_line(self) -> dict[str, Any]:
        return self._ledger.spend_line()

    def close(self) -> None:
        self._ledger.close()

    def _billable(
        self, name: str, mode: str, method: str, path: str, body: Mapping[str, Any], arguments: Mapping[str, object]
    ) -> dict[str, Any]:
        logical = logical_operation_key(self._run_id, self._slot_tag, name, arguments)
        reserve = {"fast": _FAST_RESERVE, "source": _SOURCE_RESERVE}.get(mode) or Decimal(_usd(self._deep_cap))
        try:
            attempt = self._ledger.begin(logical_key=logical, tool=name, mode=mode, slot_tag=self._slot_tag,
                                         role=self._role, reserve=reserve, budget=self._budget)
        except IndexBudgetExhausted as exc:
            raise IndexToolError(IndexToolCode.SLOT_BUDGET_EXHAUSTED, f"{name} refused before dispatch: {exc}") from exc
        resp = self._transport.request(method, path, body=body, idempotency_key=attempt.attempt_key)
        if resp.status >= 300 or resp.status < 200:
            err = _core_refusal(resp)
            if _closes_attempt(resp):
                self._ledger.record_refusal(attempt.attempt_key, code=err.code)
            raise err
        # A source read settles in the response: IndexContents carries its charge inline.
        receipt = resp.body.get("receipt") if mode != "source" else {**resp.body, "state": "settled", "hold_state": "none"}
        if not isinstance(receipt, Mapping) or not receipt.get("operation_id"):
            raise IndexToolError(IndexToolCode.UPSTREAM_INVALID, f"Core {path} answered without a receipt", status=resp.status)
        search_id = resp.body.get("search_id") if isinstance(resp.body.get("search_id"), str) else None
        self._ledger.record_receipt(attempt.attempt_key, search_id=search_id, receipt=receipt)
        return {**dict(resp.body), "idempotency_key": attempt.attempt_key, "run_index_spend": self.spend_line()}

    def _own_search(self, arguments: Mapping[str, object]) -> str:
        sid = _text(arguments, "search_id")
        if self._ledger.attempt_for_search(sid) is None:
            raise IndexToolError(IndexToolCode.SEARCH_NOT_IN_RUN, f"{sid} was not admitted by this run")
        return sid

    def _deep_result(self, sid: str) -> dict[str, Any]:
        status = self._transport.request("GET", f"/v1/index/searches/{quote(sid)}", body=None, idempotency_key=None)
        observed = self._observe(sid, status)
        if observed.get("status") != "completed":
            return observed
        # A 202 (Monitor delivery review still running) is a pending observation, not an error.
        resp = self._transport.request("GET", f"/v1/index/searches/{quote(sid)}/result", body=None, idempotency_key=None)
        return self._observe(sid, resp)

    def _observe(self, sid: str, resp: IndexHttpResponse) -> dict[str, Any]:
        if resp.status >= 300:
            raise _core_refusal(resp)
        receipt = resp.body.get("receipt")
        attempt_key = self._ledger.attempt_for_search(sid)
        if isinstance(receipt, Mapping) and receipt.get("operation_id") and attempt_key is not None:
            self._ledger.record_receipt(attempt_key, search_id=sid, receipt=receipt)
        return {**dict(resp.body), "run_index_spend": self.spend_line()}


def _closes_attempt(resp: IndexHttpResponse) -> bool:
    """Whether Core decided this attempt, so an identical call needs a new key.

    4xx (except 409, a key reused with another body) and an explicit ``not_accepted`` or a
    named failed search close it. Any other 5xx is ambiguous: the attempt stays open and an
    identical call replays the same key, so Core never admits it twice.
    """
    if resp.status == 409:
        return False
    if 400 <= resp.status < 500:
        return True
    return resp.body.get("outcome") == "not_accepted" or isinstance(resp.body.get("search_id"), str)


def _core_refusal(resp: IndexHttpResponse) -> IndexToolError:
    body = resp.body
    code = body.get("code") if isinstance(body.get("code"), str) else f"index_http_{resp.status}"
    upstream = {
        k: body[k]
        for k in ("code", "service", "stage", "detail", "outcome", "search_id", "required_scope",
                  "upstream", "upstream_kind", "upstream_status", "upstream_code", "cause")
        if k in body
    }
    return IndexToolError(
        code=str(code),
        message=str(body.get("detail") or body.get("title") or f"Core answered {resp.status}"),
        status=resp.status,
        stage=str(body.get("stage") or _STAGE),
        retry_after=resp.retry_after,
        upstream=upstream,
    )


def _text(arguments: Mapping[str, object], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IndexToolError(IndexToolCode.INVALID_ARGUMENT, f"{key} must be a non-empty string")
    return value.strip()


def _copy_int(arguments: Mapping[str, object], out: dict[str, Any], key: str) -> None:
    value = arguments.get(key)
    if value is None:
        return
    if type(value) is not int:
        raise IndexToolError(IndexToolCode.INVALID_ARGUMENT, f"{key} must be an integer")
    out[key] = value
