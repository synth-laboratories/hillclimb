"""Container, Harbor, and online decision-routing target clients for ``hillclimb.sdk``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

import httpx

from ..client import HillclimbError
from ..config_toml import WriteMaskConfig
from ._common import _sha256_hex
from .container_rollout_v2 import RolloutV2Client


@dataclass(frozen=True, slots=True)
class ContainerTarget(RolloutV2Client):
    """HTTP Containers-compatible optimization target."""

    base_url: str
    namespace: str = "default"
    harness: str = "prompt_program"
    provider: str = "default"
    timeout_seconds: int = 30
    tasks: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    metadata_sha256: Optional[str] = None
    seed_policy: Optional[Mapping[str, object]] = None
    seed_harness: Optional[Mapping[str, str]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.startswith(("http://", "https://")):
            raise HillclimbError(f"ContainerTarget requires an HTTP(S) base_url, got {self.base_url!r}")
        if self.timeout_seconds <= 0:
            raise HillclimbError("ContainerTarget timeout_seconds must be positive")

    def probe_metadata(self) -> tuple[dict[str, object], str]:
        base = self.base_url.rstrip("/")
        try:
            with httpx.Client(timeout=float(self.timeout_seconds), trust_env=False) as client:
                response = client.get(f"{base}/metadata")
                response.raise_for_status()
                metadata = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise HillclimbError(f"failed to probe container metadata at {base}: {error}") from error
        if not isinstance(metadata, dict):
            raise HillclimbError("container /metadata must return a JSON object")
        return metadata, _sha256_hex(metadata)

    def probe_program(self) -> Optional[dict[str, object]]:
        base = self.base_url.rstrip("/")
        try:
            with httpx.Client(timeout=float(self.timeout_seconds), trust_env=False) as client:
                response = client.get(f"{base}/program")
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                doc = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise HillclimbError(f"failed to probe container program at {base}: {error}") from error
        if not isinstance(doc, dict):
            raise HillclimbError("container /program must return a JSON object")
        return doc

    def to_runtime_config(
        self,
        *,
        seed_policy_content: Mapping[str, object],
        write_mask: WriteMaskConfig,
        role_profile: Mapping[str, object],
        rollout_admission: Mapping[str, object],
        tasks_override: Optional[Mapping[str, Mapping[str, object]]] = None,
    ) -> dict[str, object]:
        metadata_sha = self.metadata_sha256
        if metadata_sha is None:
            _, metadata_sha = self.probe_metadata()
        task_map = dict(tasks_override if tasks_override is not None else self.tasks)
        if not task_map:
            raise HillclimbError("ContainerTarget requires non-empty tasks")
        return {
            "container": {
                "seed_policy": dict(seed_policy_content),
                "write_mask": write_mask.to_rust_write_mask(),
                "target": {
                    "base_url": self.base_url.rstrip("/"),
                    "timeout_seconds": self.timeout_seconds,
                    "namespace": self.namespace,
                    "harness": self.harness,
                    "provider": self.provider,
                    "tasks": {str(k): dict(v) for k, v in task_map.items()},
                },
                "target_metadata_sha256": metadata_sha,
                "rollout": dict(rollout_admission),
                "role": dict(role_profile),
            }
        }


@dataclass(frozen=True, slots=True)
class HarborTarget:
    """Harbor isolated-verifier optimization target."""

    workspace: Path | str
    timeout_seconds: int = 120
    tasks: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    agent_relay_host: str = "host.docker.internal"
    modal: Optional[Mapping[str, object]] = None
    rollout_proxy: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise HillclimbError("HarborTarget timeout_seconds must be positive")
        if not self.agent_relay_host or any(
            ch in self.agent_relay_host for ch in ("/", "\\", "@", "?", "#")
        ):
            raise HillclimbError(f"invalid Harbor agent_relay_host: {self.agent_relay_host!r}")
        for task_id, spec in self.tasks.items():
            agent_img = spec.get("agent_image")
            verifier_img = spec.get("verifier_image")
            if not agent_img or not verifier_img:
                raise HillclimbError(
                    f"Harbor task {task_id!r} requires both agent_image and verifier_image"
                )
            if agent_img == verifier_img:
                raise HillclimbError(
                    f"Harbor task {task_id!r} requires distinct agent and verifier images"
                )

    def to_runtime_config(
        self,
        *,
        seed_policy_content: Mapping[str, object],
        write_mask: WriteMaskConfig,
        role_profile: Mapping[str, object],
        rollout_admission: Mapping[str, object],
        tasks_override: Optional[Mapping[str, Mapping[str, str]]] = None,
    ) -> dict[str, object]:
        task_map = dict(tasks_override if tasks_override is not None else self.tasks)
        if not task_map:
            raise HillclimbError("HarborTarget requires non-empty tasks")
        rollout_proxy = dict(self.rollout_proxy) if self.rollout_proxy is not None else {
            "proxy": dict(role_profile["proxy"]),  # type: ignore[arg-type]
            "agent_relay_host": self.agent_relay_host,
        }
        return {
            "harbor": {
                "seed_policy": dict(seed_policy_content),
                "write_mask": write_mask.to_rust_write_mask(),
                "target": {
                    "workspace": str(Path(self.workspace).expanduser().resolve()),
                    "timeout_seconds": self.timeout_seconds,
                    "tasks": {str(k): dict(v) for k, v in task_map.items()},
                },
                "rollout": dict(rollout_admission),
                "rollout_proxy": rollout_proxy,
                "modal": dict(self.modal) if self.modal is not None else None,
                "role": dict(role_profile),
            }
        }


class OnlineClient:
    """Authenticated HTTP client for online decision-routing deployments."""

    def __init__(
        self,
        base_url: str,
        token: Optional[str] = None,
        *,
        timeout: float = 10.0,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise HillclimbError(f"OnlineClient requires an HTTP(S) base_url, got {base_url!r}")
        headers: dict[str, str] = {}
        if token is not None and token.strip():
            headers["Authorization"] = f"Bearer {token}"
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            trust_env=False,
        )

    def __enter__(self) -> OnlineClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def decide(
        self, input_data: str | Mapping[str, object], **extra: object
    ) -> dict[str, object]:
        body: dict[str, object] = (
            {"text": input_data, **extra}
            if isinstance(input_data, str)
            else {**input_data, **extra}
        )
        return self._request("POST", "/v1/decisions", body)

    def record_outcome(
        self,
        exposure_id: str | UUID,
        label: object,
        *,
        source: Optional[str] = None,
        **extra: object,
    ) -> dict[str, object]:
        body: dict[str, object] = {"exposure_id": str(exposure_id), "label": label, **extra}
        if source is not None:
            body["source"] = source
        return self._request("POST", "/v1/outcomes", body)

    def pause_optimizer(self, *, op_id: Optional[UUID] = None) -> dict[str, object]:
        return self._request(
            "POST",
            "/v1/commands",
            {"command": "pause", "op_id": str(op_id or uuid4())},
        )

    def resume_optimizer(self, *, op_id: Optional[UUID] = None) -> dict[str, object]:
        return self._request(
            "POST",
            "/v1/commands",
            {"command": "resume", "op_id": str(op_id or uuid4())},
        )

    def status(self) -> dict[str, object]:
        return self._request("GET", "/v1/status")

    def health(self) -> dict[str, object]:
        return self._request("GET", "/healthz")

    def _request(
        self, method: str, path: str, body: Optional[Mapping[str, object]] = None
    ) -> dict[str, object]:
        try:
            response = self._http.request(method, path, json=body)
        except httpx.RequestError as error:
            raise HillclimbError(f"{method} {path}: {error}") from error
        if response.is_error:
            raise HillclimbError(f"HTTP {response.status_code}: {response.text}")
        data = response.json()
        if not isinstance(data, dict):
            raise HillclimbError(f"{method} {path} did not return a JSON object")
        return data
