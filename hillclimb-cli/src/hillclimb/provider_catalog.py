"""Read current model IDs from provider catalogs without dispatching inference."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from . import provider_auth
from .subscription import SubscriptionError

__all__ = ["PUBLIC_CATALOGS", "read_catalog"]

PUBLIC_CATALOGS = {
    "morph": "https://www.morphllm.com/api/models/json",
    "openrouter": "https://openrouter.ai/api/v1/models",
}

_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def read_catalog(
    provider_id: str,
    *,
    project: Path,
    env_file: Path | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    provider = provider_auth.PROVIDERS.get(provider_id)
    if provider is None:
        raise SubscriptionError("unknown_catalog_provider")
    public_url = PUBLIC_CATALOGS.get(provider_id)
    headers: dict[str, str] = {}
    if public_url is not None:
        url = public_url
    else:
        credential = provider_auth.resolve_project_key(
            provider, project=project, env_file=env_file
        )
        if credential is None:
            raise SubscriptionError("provider_not_configured")
        headers = provider_auth.auth_headers(provider, credential)
        url = provider.check_url
    try:
        with (
            httpx.Client(
                timeout=10,
                trust_env=False,
                follow_redirects=False,
                transport=transport,
            ) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            if not response.is_success:
                raise SubscriptionError("provider_catalog_request_failed")
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=65_536):
                data.extend(chunk)
                if len(data) > _MAX_RESPONSE_BYTES:
                    raise SubscriptionError("provider_catalog_too_large")
    except httpx.RequestError:
        raise SubscriptionError("provider_catalog_unavailable") from None

    try:
        payload = json.loads(data)
        rows = payload["data"]
        if not isinstance(rows, list):
            raise TypeError("Catalog must contain a list")
        models = {}
        for row in rows:
            record = _model(provider_id, row)
            model = record["id"]
            current = models.get(model)
            if current is None or record["ready"] is True:
                models[model] = record
    except (AttributeError, KeyError, TypeError, ValueError):
        raise SubscriptionError("invalid_provider_catalog") from None
    return {
        "schema_version": "hillclimb.provider-catalog.v1",
        "provider": provider_id,
        "source": url,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "models": [models[key] for key in sorted(models)],
        "complete": not payload.get("has_more", False)
        and not payload.get("nextPageToken"),
    }


def _model(provider_id: str, row: dict[str, Any]) -> dict[str, Any]:
    model = row["id"]
    if not isinstance(model, str) or not model:
        raise ValueError("Missing model ID")
    readiness = row.get("is_ready")
    open_weight = row.get("is_open_weight")
    weights = row.get("hugging_face_id")
    return {
        "id": model,
        "open_weight": open_weight if type(open_weight) is bool else None,
        "weights_repository": weights if isinstance(weights, str) and weights else None,
        "ready": readiness if type(readiness) is bool else None,
    }
