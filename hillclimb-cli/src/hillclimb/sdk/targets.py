"""Container, Harbor, and online decision-routing target clients for ``hillclimb.sdk``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

import httpx

from ..client import HillclimbError, LaunchRefusal
from ..config_toml import WriteMaskConfig
from ..harbor_catalog import (
    HarborDiscoveryError,
    inspect_harbor_task,
    is_harbor_task,
    resolve_harbor_identity,
    resolve_harbor_runtime_identity,
)
from ..target_admission import identity_metadata
from ..target_identity import (
    ImageResolver,
    ResolvedTargetIdentity,
    TargetPins,
    enforce_pins,
    resolve_container_identity,
)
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
    pins: Optional[TargetPins] = None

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
        # The daemon digests the identity view (no visuals, no active_leases counter); a
        # caller pinning this digest must get the value the daemon verifies.
        return metadata, _sha256_hex(identity_metadata(metadata))

    def resolve_identity(
        self, metadata: Optional[Mapping[str, object]] = None
    ) -> ResolvedTargetIdentity:
        """Resolve image/evaluator digests from ``/metadata`` and refuse on a pin mismatch."""
        doc = metadata if metadata is not None else self.probe_metadata()[0]
        identity = resolve_container_identity(doc, task_id=f"{self.namespace}/{self.harness}")
        return enforce_pins(identity, self.pins)

    def run_identity_receipt(self) -> Optional[dict[str, object]]:
        """Run-level identity receipt (digests + pins) recorded on the campaign and run receipt.

        A pinned target refuses on mismatch or an unreachable ``/metadata``. An unpinned target
        whose metadata digest the caller already fixed (``metadata_sha256``) is not re-probed and
        records ``None``; an unpinned target whose metadata cannot be read also records ``None``.
        """
        pinned = self.pins is not None and not self.pins.is_empty
        if not pinned and self.metadata_sha256 is not None:
            return None
        try:
            metadata, _ = self.probe_metadata()
        except HillclimbError:
            if pinned:
                raise
            return None
        return self.resolve_identity(metadata).to_receipt(self.pins)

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
        # The runtime block is the engine's tagged RuntimeConfig; pins refuse here, before launch,
        # and the resolved identity is reported by ``resolve_identity`` / per-trial receipts.
        metadata_sha = self.metadata_sha256
        if self.pins is not None and not self.pins.is_empty:
            metadata, probed_sha = self.probe_metadata()
            self.resolve_identity(metadata)
            metadata_sha = metadata_sha or probed_sha
        elif metadata_sha is None:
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


# SDK-only task keys: ``split`` partitions tasks into train/val/final (``_resolve_target_splits``)
# and is never forwarded, since the daemon's Harbor task schema rejects unknown fields.
HARBOR_SDK_ONLY_TASK_KEYS = frozenset({"split"})


def _harbor_runtime_task(spec: Mapping[str, str]) -> dict[str, str]:
    return {str(k): v for k, v in spec.items() if k not in HARBOR_SDK_ONLY_TASK_KEYS}


@dataclass(frozen=True, slots=True)
class HarborTarget:
    """Harbor isolated-verifier optimization target."""

    workspace: Path | str
    timeout_seconds: int = 120
    tasks: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    agent_relay_host: str = "host.docker.internal"
    modal: Optional[Mapping[str, object]] = None
    rollout_proxy: Optional[Mapping[str, object]] = None
    pins: Optional[TargetPins] = None
    image_resolver: Optional[ImageResolver] = None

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

    def resolve_identity(self) -> ResolvedTargetIdentity:
        """Resolve the task's environment image and evaluator digests and enforce ``pins``.

        The environment image is the single task's ``agent_image`` when exactly one task is
        configured, otherwise the task's declared ``environment.docker_image``.
        """
        agent_images = {spec.get("agent_image") for spec in self.tasks.values()}
        image_ref = next(iter(agent_images)) if len(agent_images) == 1 else None
        workspace = Path(self.workspace).expanduser().resolve()
        if not is_harbor_task(workspace):
            # A runtime workspace (per-rollout dirs, checkpoints) is never tree-hashed: record the
            # image identity only; an evaluator pin then refuses as unresolved.
            return resolve_harbor_runtime_identity(
                task_id=workspace.name,
                image_ref=image_ref,
                image_resolver=self.image_resolver,
                pins=self.pins,
            )
        return resolve_harbor_identity(
            inspect_harbor_task(Path(self.workspace), require_layout=False),
            image_resolver=self.image_resolver,
            image_ref=image_ref,
            pins=self.pins,
        )

    def run_identity_receipt(self) -> Optional[dict[str, object]]:
        """Run-level identity receipt (digests + pins) recorded on the campaign and run receipt.

        A pinned target refuses on mismatch; an unpinned target whose workspace is not a readable
        directory records ``None`` instead of refusing a launch that never asked for identity.
        """
        try:
            return self.resolve_identity().to_receipt(self.pins)
        except HarborDiscoveryError:
            if self.pins is not None and not self.pins.is_empty:
                raise
            return None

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
        if self.pins is not None and not self.pins.is_empty:
            self.resolve_identity()
        rollout_ceiling = int(rollout_admission["ceiling_micros"])  # type: ignore[call-overload]
        if self.rollout_proxy is not None:
            rollout_proxy = dict(self.rollout_proxy)
        else:
            # The agent's inference proxy inherits the role proxy's upstream, but one rollout's
            # requests are funded by that rollout's reservation, so its per-request ceiling is
            # the rollout ceiling (the engine refuses a Harbor proxy ceiling above it).
            default_proxy = dict(role_profile["proxy"])  # type: ignore[call-overload]
            default_proxy["request_ceiling_micros"] = min(
                int(default_proxy["request_ceiling_micros"]), rollout_ceiling
            )
            rollout_proxy = {"proxy": default_proxy, "agent_relay_host": self.agent_relay_host}
        proxy_block = rollout_proxy.get("proxy")
        proxy_ceiling = (
            proxy_block.get("request_ceiling_micros") if isinstance(proxy_block, Mapping) else None
        )
        if isinstance(proxy_ceiling, int) and proxy_ceiling > rollout_ceiling:
            raise LaunchRefusal(
                "harbor_proxy_ceiling_exceeds_rollout",
                f"HarborTarget.rollout_proxy request_ceiling_micros {proxy_ceiling} exceeds the "
                f"rollout ceiling {rollout_ceiling}; lower it to at most {rollout_ceiling} or "
                "raise the cap / lower rollout parallelism.",
                2,
            )
        return {
            "harbor": {
                "seed_policy": dict(seed_policy_content),
                "write_mask": write_mask.to_rust_write_mask(),
                "target": {
                    "workspace": str(Path(self.workspace).expanduser().resolve()),
                    "timeout_seconds": self.timeout_seconds,
                    "tasks": {str(k): _harbor_runtime_task(v) for k, v in task_map.items()},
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
