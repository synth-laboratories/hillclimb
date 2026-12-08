"""Official API transports for bounded AR text batches."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Any

import httpx

from .operator_glyph import OperatorError
from .provider_auth import PROVIDERS, Credential, auth_headers

__all__ = ["POLICIES", "BatchProvider", "cost_micros"]

_READ_BYTES = 8 * 1024 * 1024
_OPENAI_ENDPOINT = "/v1/chat/completions"


@dataclass(frozen=True)
class Policy:
    origin: str
    model: str
    input_price: str
    output_price: str
    window_kind: str
    source: str
    window_seconds: int = 86_400
    discount_percent: int = 50
    expiration_seconds: int | None = None


POLICIES = {
    "anthropic": Policy(
        "https://api.anthropic.com/v1",
        "claude-haiku-4-5-20251001",
        "1",
        "5",
        "expiration",
        "https://platform.claude.com/docs/en/build-with-claude/batch-processing",
        expiration_seconds=86_400,
    ),
    "openai": Policy(
        "https://api.openai.com/v1",
        "gpt-5-mini-2025-08-07",
        "0.25",
        "2",
        "completion_window",
        "https://developers.openai.com/api/docs/guides/batch",
    ),
}

_ID_PATTERNS = {
    "anthropic": r"msgbatch_[A-Za-z0-9_-]+",
    "openai": r"batch_[A-Za-z0-9_-]+",
}


def cost_micros(
    policy: Policy, input_tokens: int, output_tokens: int, *, batch: bool
) -> int:
    amount = Decimal(policy.input_price) * input_tokens
    amount += Decimal(policy.output_price) * output_tokens
    if batch:
        amount *= Decimal(100 - policy.discount_percent) / 100
    return int(amount.to_integral_value(rounding=ROUND_CEILING))


def _invalid() -> OperatorError:
    return OperatorError(
        "batch_provider_response_invalid",
        "Provider response did not match the batch contract.",
        exit_code=75,
    )


class BatchProvider:
    def __init__(self, provider: str, credential: Credential, client: httpx.Client):
        self.provider = provider
        self.policy = POLICIES[provider]
        self.client = client
        self.headers = auth_headers(PROVIDERS[provider], credential)

    def _request(self, method: str, path: str, **kwargs: Any) -> bytes:
        try:
            with self.client.stream(
                method,
                self.policy.origin + path,
                headers=self.headers,
                follow_redirects=False,
                **kwargs,
            ) as response:
                if not response.is_success:
                    raise OperatorError(
                        "batch_provider_http_error",
                        f"Batch API returned HTTP {response.status_code}.",
                        exit_code=75,
                    )
                content = bytearray()
                for block in response.iter_bytes(chunk_size=65_536):
                    content.extend(block)
                    if len(content) > _READ_BYTES:
                        raise _invalid()
                return bytes(content)
        except httpx.HTTPError:
            raise OperatorError(
                "batch_provider_unavailable", "Batch API request failed.", exit_code=75
            ) from None

    def _json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            row = json.loads(self._request(method, path, **kwargs))
        except (ValueError, UnicodeError):
            raise _invalid() from None
        if not isinstance(row, dict):
            raise _invalid()
        return row

    def _id(self, value: Any) -> str:
        if not isinstance(value, str) or not re.fullmatch(
            _ID_PATTERNS[self.provider], value
        ):
            raise _invalid()
        return value

    def _job(self, remote_id: str) -> str:
        reference = self._id(remote_id)
        prefix = "/messages/batches" if self.provider == "anthropic" else "/batches"
        return f"{prefix}/{reference}"

    def submit(self, job_id: str, entries: list[dict[str, Any]]) -> str:
        model = self.policy.model
        if self.provider == "anthropic":
            requests = [
                {
                    "custom_id": row["id"],
                    "params": {
                        "model": model,
                        "max_tokens": row["max_output_tokens"],
                        "messages": [{"role": "user", "content": row["text"]}],
                    },
                }
                for row in entries
            ]
            created = self._json(
                "POST", "/messages/batches", json={"requests": requests}
            )
            return self._id(created.get("id"))
        rows = [
            {
                "custom_id": row["id"],
                "method": "POST",
                "url": _OPENAI_ENDPOINT,
                "body": {
                    "model": model,
                    "max_completion_tokens": row["max_output_tokens"],
                    "messages": [{"role": "user", "content": row["text"]}],
                },
            }
            for row in entries
        ]
        data = "".join(json.dumps(row) + "\n" for row in rows)
        uploaded = self._json(
            "POST",
            "/files",
            data={"purpose": "batch"},
            files={"file": (f"{job_id}.jsonl", data, "application/jsonl")},
        )
        file_id = self._file_id(uploaded.get("id"))
        created = self._json(
            "POST",
            "/batches",
            json={
                "input_file_id": file_id,
                "endpoint": _OPENAI_ENDPOINT,
                "completion_window": "24h",
                "metadata": {"hillclimb_job_id": job_id},
            },
        )
        return self._id(created.get("id"))

    @staticmethod
    def _file_id(value: Any) -> str:
        if not isinstance(value, str) or not re.fullmatch(
            r"file-[A-Za-z0-9_-]+", value
        ):
            raise _invalid()
        return value

    def cancel(self, remote_id: str) -> None:
        self._request("POST", self._job(remote_id) + "/cancel")

    def poll(self, remote_id: str) -> tuple[str, list[dict[str, Any]]]:
        path = self._job(remote_id)
        metadata = self._json("GET", path)
        if self.provider == "anthropic":
            state = metadata.get("processing_status")
            if state in ("in_progress", "canceling"):
                return "running", []
            if state != "ended":
                raise _invalid()
            raw = self._request("GET", path + "/results")
            return "completed", self._results(raw)
        state = metadata.get("status")
        if state in ("validating", "in_progress", "finalizing", "cancelling"):
            return "running", []
        if state in ("completed", "failed", "cancelled", "expired"):
            rows = []
            for key in ("output_file_id", "error_file_id"):
                if reference := metadata.get(key):
                    rows.extend(
                        self._results(
                            self._request(
                                "GET", f"/files/{self._file_id(reference)}/content"
                            )
                        )
                    )
            return ("completed" if state == "completed" else "failed"), rows
        raise _invalid()

    def _results(self, entries: bytes | list[Any]) -> list[dict[str, Any]]:
        try:
            if isinstance(entries, bytes):
                entries = [
                    json.loads(row) for row in entries.splitlines() if row.strip()
                ]
            return [self._result(row) for row in entries]
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            raise _invalid() from None

    def _result(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.provider == "anthropic":
            item_id = row["custom_id"]
            message = row["result"].get("message")
            if message is None:
                item = {"id": item_id, "status": "failed"}
                if row["result"].get("type") in ("errored", "expired", "canceled"):
                    item.update(input_tokens=0, output_tokens=0)
                return item
            usage = message.get("usage", {})
            text = "".join(
                part["text"] for part in message["content"] if part["type"] == "text"
            )
            input_tokens = usage.get("input_tokens")
            output_tokens = usage.get("output_tokens")
            if usage.get("cache_read_input_tokens") or usage.get(
                "cache_creation_input_tokens"
            ):
                input_tokens = None
        else:
            item_id = row["custom_id"]
            response = row.get("response") or {}
            if response.get("status_code") != 200:
                return {"id": item_id, "status": "failed"}
            message = response["body"]
            text = message["choices"][0]["message"].get("content") or ""
            usage = message.get("usage", {})
            input_tokens = usage.get("prompt_tokens")
            if (usage.get("prompt_tokens_details") or {}).get("cached_tokens"):
                input_tokens = None
            output_tokens = usage.get("completion_tokens")
        return {
            "id": item_id,
            "status": "succeeded",
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
