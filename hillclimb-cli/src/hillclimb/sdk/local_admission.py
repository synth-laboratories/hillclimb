"""Public SDK admission for a registered target on a local Hillclimb gateway."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from urllib.parse import urlsplit
from uuid import UUID

from ..client import LaunchRefusal
from ..request import RunRequest, TargetKind, run_request_to_dict
from ..typed_errors import ErrorCode

__all__ = ["LocalRunAdmission", "launch_local"]

_FIXTURE_LABEL = "fixture_sha256"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True, slots=True)
class LocalRunAdmission:
    """Stable gateway identity and the exact payload bound to its launch key."""

    run_id: str
    run_uuid: UUID
    request_digest_sha256: str


def launch_local(
    request: RunRequest,
    *,
    gateway_url: str,
    api_token: str,
    idempotency_key: str,
    fixture_sha256: str,
) -> LocalRunAdmission:
    """Launch a registered workspace target using the local gateway's durable key.

    The caller must pin and verify the fixture digest before launch. The
    gateway binds the digest to the serialized request and key. An uncertain
    response raises a typed refusal without automatically repeating the POST.
    """
    from ..mcp_server.gateway import GatewayReader
    from ..swarms_server.wire import request_body_hash

    endpoint = urlsplit(gateway_url)
    if (
        endpoint.scheme not in {"http", "https"}
        or endpoint.hostname not in _LOCAL_HOSTS
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.path not in {"", "/"}
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Local admission requires a loopback gateway origin")
    if not re.fullmatch(r"[!-~]{1,128}", idempotency_key):
        raise ValueError("idempotency_key must contain 1 to 128 visible ASCII characters")
    if not re.fullmatch(r"[0-9a-f]{64}", fixture_sha256):
        raise ValueError("fixture_sha256 must be a lowercase SHA-256 hex digest")

    body = run_request_to_dict(request)
    affordances = body.get("affordances")
    target = affordances.get("target") if isinstance(affordances, Mapping) else None
    if not isinstance(target, Mapping) or target.get("kind") != TargetKind.WORKSPACE:
        raise ValueError("Local admission requires a registered workspace target")
    labels = dict(request.labels or {})
    if _FIXTURE_LABEL in labels and labels[_FIXTURE_LABEL] != fixture_sha256:
        raise ValueError("The request already names a different fixture digest")
    labels[_FIXTURE_LABEL] = fixture_sha256
    body["labels"] = labels
    digest = request_body_hash(body)
    reply = GatewayReader(
        gateway_url, {"Authorization": f"Bearer {api_token}"}, allow_launch=True,
    ).launch(body, idempotency_key)
    problem = reply.get("error")
    if isinstance(problem, Mapping):
        code = str(problem["code"])
        detail = problem.get("next_action") or problem.get("detail") or problem.get("message")
        exit_code = 75 if code == ErrorCode.IN_DOUBT else 2
        raise LaunchRefusal(code, str(detail or "Local gateway refused admission."), exit_code)

    metadata = reply.get("metadata")
    raw_uuid = metadata.get("hillclimb_run_id") if isinstance(metadata, Mapping) else None
    try:
        if not isinstance(raw_uuid, str):
            raise ValueError("Missing local run UUID")
        run_uuid = UUID(raw_uuid)
    except ValueError as error:
        raise LaunchRefusal(
            ErrorCode.IN_DOUBT,
            "The gateway returned no local run UUID. Replay the same request and key to reconcile admission.",
            75,
        ) from error
    return LocalRunAdmission(str(reply["run_id"]), run_uuid, digest)
