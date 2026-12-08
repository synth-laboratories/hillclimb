"""Admission checks a container campaign must pass before the daemon reserves any spend.

The daemon verifies a target's capabilities lazily, at the first rollout's Gate-0 prepare.
A target that cannot serve a fresh rollout then holds the run ``in_doubt`` with a booked
reservation. These checks read the same ``/metadata`` document first and refuse with a typed
code instead. They mirror ``hillclimb-targets`` ``require_capabilities`` and are never stricter.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from .client import LaunchRefusal

POLICY_REVISION_SCHEMA = "synth.policy-revision.v1"
FRESH_ROLLOUT_PROFILE = "next_rollout_update.v1"
_PROBE_TIMEOUT_SECONDS = 10.0


def identity_metadata(metadata: Mapping[str, object]) -> dict[str, object]:
    """Port of ``hillclimb_targets::identity::identity_metadata``: drop operational fields.

    ``visuals`` and an unsigned ``active_leases`` counter change between probes of one target,
    so neither enters the metadata digest. The nested ``metadata`` object gets the same pass.
    """
    stripped = _without_operational_fields(metadata)
    nested = stripped.get("metadata")
    if isinstance(nested, Mapping):
        stripped["metadata"] = _without_operational_fields(nested)
    return stripped


def _without_operational_fields(value: Mapping[str, object]) -> dict[str, object]:
    fields = dict(value)
    fields.pop("visuals", None)
    leases = fields.get("active_leases")
    if isinstance(leases, int) and not isinstance(leases, bool) and leases >= 0:
        fields.pop("active_leases")
    return fields


def missing_fresh_rollout_capability(metadata: Mapping[str, object]) -> str | None:
    """Return why ``metadata`` cannot serve a fresh rollout, or ``None`` when it can."""
    capability = metadata.get("policy_revision")
    if not isinstance(capability, Mapping):
        return f"/metadata has no policy_revision capability; {FRESH_ROLLOUT_PROFILE} is required"
    schema = capability.get("schema", capability.get("schema_version"))
    if schema != POLICY_REVISION_SCHEMA:
        return f"policy_revision schema is {schema!r}; expected {POLICY_REVISION_SCHEMA!r}"
    profiles = capability.get("profiles", capability.get("supported_profiles"))
    if not isinstance(profiles, list) or FRESH_ROLLOUT_PROFILE not in profiles:
        return f"policy_revision profiles {profiles!r} do not include {FRESH_ROLLOUT_PROFILE}"
    return None


def require_container_target_capabilities(campaign: Mapping[str, object]) -> None:
    """Refuse a container campaign whose target cannot serve a fresh rollout.

    A non-container campaign passes untouched. An unreachable target refuses with
    ``target_metadata_unreachable``; a target without the fresh-rollout profile refuses with
    ``target_capability_missing``. Both happen before the daemon starts, so nothing is booked.
    """
    runtime = campaign.get("runtime")
    container = runtime.get("container") if isinstance(runtime, Mapping) else None
    target = container.get("target") if isinstance(container, Mapping) else None
    base_url = target.get("base_url") if isinstance(target, Mapping) else None
    if not isinstance(base_url, str):
        return
    url = f"{base_url.rstrip('/')}/metadata"
    try:
        with httpx.Client(timeout=_PROBE_TIMEOUT_SECONDS, trust_env=False) as client:
            response = client.get(url)
            response.raise_for_status()
            metadata = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise LaunchRefusal(
            "target_metadata_unreachable",
            f"Start the container target, then retry. GET {url} failed: {error}",
            75,
        ) from error
    if not isinstance(metadata, Mapping):
        raise LaunchRefusal(
            "target_metadata_invalid", f"GET {url} must return a JSON object.", 2
        )
    missing = missing_fresh_rollout_capability(metadata)
    if missing is not None:
        raise LaunchRefusal(
            "target_capability_missing",
            f"Target {base_url} cannot serve Hillclimb rollouts: {missing}. "
            "Serve the synth.policy-revision.v1 routes or choose another target.",
            2,
        )
