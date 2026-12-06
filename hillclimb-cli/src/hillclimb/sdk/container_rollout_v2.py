"""Synth Containers v0.5 direct rollouts and durable event pages."""

from __future__ import annotations

from collections.abc import Mapping
import math
import re

import httpx

from ..client import HillclimbError

__all__ = ["ContainerRolloutError"]

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_DIGEST = re.compile(r"[0-9a-f]{16}")


class ContainerRolloutError(HillclimbError):
    def __init__(self, code: str) -> None:
        super().__init__(f"Synth Containers rollout v2: {code}")
        self.code = code


def _rollout_id(value: object) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ContainerRolloutError("invalid_rollout_id")
    return value


def _text(doc: dict, field: str) -> str:
    value = doc.get(field)
    if not isinstance(value, str) or not value:
        raise ContainerRolloutError(f"invalid_or_missing_{field}")
    return value


class RolloutV2Client:
    __slots__ = ()
    base_url: str
    timeout_seconds: int

    def _rollout_wire(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            with httpx.Client(timeout=self.timeout_seconds, trust_env=False, follow_redirects=False) as client:
                response = client.request(method, self.base_url.rstrip("/") + path, json=body)
                response.raise_for_status()
                value = response.json()
        except httpx.HTTPStatusError as error:
            raise ContainerRolloutError(f"rollout_http_{error.response.status_code}") from error
        except httpx.RequestError as error:
            code = "rollout_outcome_unknown" if method == "POST" else "rollout_read_unavailable"
            raise ContainerRolloutError(code) from error
        except ValueError as error:
            raise ContainerRolloutError("invalid_rollout_json") from error
        if not isinstance(value, dict):
            raise ContainerRolloutError("invalid_rollout_json")
        return value

    @staticmethod
    def _rollout_response(doc: dict, expected: str | None) -> dict:
        rid = _rollout_id(doc.get("rollout_id"))
        if expected is not None and rid != expected:
            raise ContainerRolloutError("rollout_id_mismatch")
        for field in ("status", "success_status", "trace_correlation_id"):
            _text(doc, field)
        if "reward_info" in doc:
            reward = doc["reward_info"]
            if not isinstance(reward, dict) or "outcome_reward" not in reward:
                raise ContainerRolloutError("missing_outcome_reward")
            value = reward["outcome_reward"]
            if value is not None and (type(value) not in (float, int) or type(value) is float and not math.isfinite(value)):
                raise ContainerRolloutError("invalid_outcome_reward")
        return doc

    def submit_rollout_v2(self, request: Mapping[str, object]) -> dict:
        """Submit once and return the producer-assigned rollout ID and nullable reward."""
        body = dict(request)
        if "rollout_id" in body:
            _rollout_id(body["rollout_id"])
        for key in ("attempt_index", "replicate_index", "seed"):
            if key in body and (type(body[key]) is not int or (key != "seed" and body[key] < 0)):
                raise ContainerRolloutError(f"invalid_{key}")
        for key in ("retry_of", "policy_version"):
            if key in body:
                _text(body, key)
        return self._rollout_response(self._rollout_wire("POST", "/rollouts", body), None)

    def read_rollout_v2(self, rollout_id: str) -> dict:
        rid = _rollout_id(rollout_id)
        return self._rollout_response(self._rollout_wire("GET", f"/rollouts/{rid}"), rid)

    def rollout_events_v2(self, rollout_id: str, *, after: int = 0, limit: int = 1000) -> dict:
        """Read one bounded page. Resume with cursor.next after processing its events."""
        rid = _rollout_id(rollout_id)
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 10_000:
            raise ContainerRolloutError("invalid_event_range")
        page = self._rollout_wire("GET", f"/rollouts/{rid}/events?after={after}&limit={limit}")
        cursor = page.get("cursor")
        if (page.get("rollout_id") != rid or not isinstance(cursor, dict)
                or cursor.get("kind") != "sequence"
                or any(type(cursor.get(k)) is not int for k in ("after", "next", "high_water"))
                or any(type(cursor.get(k)) is not bool for k in ("closed", "has_more"))
                or cursor["after"] != after or not after <= cursor["next"] <= cursor["high_water"]
                or cursor["has_more"] and cursor["next"] in (after, cursor["high_water"])):
            raise ContainerRolloutError("invalid_rollout_cursor")
        events = page.get("events")
        if not isinstance(events, list):
            raise ContainerRolloutError("missing_events")
        sequence, count = after, 0
        for event in events:
            if (not isinstance(event, dict) or event.get("rollout_id", rid) != rid
                    or event.get("schema") != "synth.trace-stream-event.v1"
                    or event.get("digest_schema", "synth.envelope-digest.v2") != "synth.envelope-digest.v2"
                    or not isinstance(event.get("payload"), dict)
                    or not _DIGEST.fullmatch(_text(event, "digest"))):
                raise ContainerRolloutError("invalid_rollout_event")
            for field in ("event_id", "ts", "kind"):
                _text(event, field)
            seq = event.get("sequence")
            if event.get("control") is True and after == 0 and seq is None:
                continue
            if event.get("control") is not False or type(seq) is not int or not sequence < seq <= cursor["next"]:
                raise ContainerRolloutError("invalid_event_sequence")
            sequence = seq
            count += 1
        if sequence != cursor["next"] or count > limit:
            raise ContainerRolloutError("event_page_cursor_mismatch")
        return page
