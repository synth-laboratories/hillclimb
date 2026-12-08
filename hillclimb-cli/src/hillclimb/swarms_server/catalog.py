"""Local catalog builders for `/v1/families`, `/v1/profiles`, and `/v1/launch-choices`."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Any

from .. import provider_auth
from ..launcher import ALGORITHM_CHOICES, GEPA_RELEASE, RELEASE_BUILD, OptimizerType, optimizer_type_for
from ..model_context import (
    CODEX_TERRA_CONTEXT_WINDOW,
    MORPH_FLASH_CONTEXT_WINDOW,
    REFLECTION_BEAM_CONTEXT_WINDOW,
    SHOAL_MODEL_CONTEXT_WINDOW,
)
from .wire import format_money

__all__ = [
    "DEFAULT_LOCAL_PROFILE",
    "LOCAL_PROFILES",
    "build_families_payload",
    "build_launch_choices_payload",
    "build_profiles_payload",
    "optimizer_type_for_name",
]

# Release builds default to GEPA, the supported algorithm; AR profiles are experimental opt-ins.
DEFAULT_LOCAL_PROFILE = "specialty-gepa" if RELEASE_BUILD else "swarms-v2"

_AUTORESEARCH_CATALOG_ALIASES = frozenset(
    {
        "swarms.general",
        "swarms-v2",
        "single",
        "parallel-relay",
        "agy-inspired",
        "islands",
        "specialist-roles",
        "tournament-synth",
    }
)


def optimizer_type_for_name(name: str) -> str:
    """Resolve `specialty` or `autoresearch` for a family, profile, or algorithm name."""
    cleaned = name.strip().lower()
    if cleaned.startswith("specialty-"):
        cleaned = cleaned.removeprefix("specialty-")
    if cleaned in ALGORITHM_CHOICES:
        return optimizer_type_for(cleaned).value
    if cleaned in _AUTORESEARCH_CATALOG_ALIASES:
        return optimizer_type_for("ar-swarm").value
    return OptimizerType.AUTORESEARCH.value

_FAMILY_SPECS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("swarms.general", "1", "General local Swarms & Autoresearch family", ("planner", "worker", "reviewer")),
    ("ar-single", "1", "Single-agent Autoresearch loop (AR-SINGLE)", ("worker",)),
    ("ar-swarm", "1", "Multi-agent Autoresearch swarm (AR-SWARM)", ("planner", "worker", "reviewer")),
    ("parallel-relay", "1", "Parallel candidate relay swarm topology", ("planner", "worker")),
    ("agy-inspired", "1", "AGY-inspired coordinator + monitor + sharded swarm topology", ("planner", "worker", "reviewer")),
    ("islands", "1", "Multi-island evolutionary swarm topology", ("planner", "worker")),
    ("specialist-roles", "1", "Specialist role-partitioned swarm topology", ("planner", "worker", "reviewer")),
    ("tournament-synth", "1", "Tournament synthesis swarm topology", ("planner", "worker", "reviewer")),
    ("gepa", "1", "Genetic Pareto prompt/policy optimizer (GEPA)", ("worker",)),
    ("gepa-ai", "1", "Upstream gepa-ai reflective Pareto optimizer (MIT port)", ("worker",)),
    ("mipro", "1", "Multi-instruction prompt optimizer (MIPRO)", ("worker",)),
    ("gelo", "1", "Graph/evolutionary local optimizer (GELO)", ("worker",)),
    ("mapo", "1", "Multi-agent policy optimizer (MAPO)", ("planner", "worker")),
    ("ohco", "1", "Hill-clustered Pareto optimizer (OHCO)", ("worker",)),
)

LOCAL_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "swarms-v2",
        "revision": "local-v1",
        "name": "Swarms v2 (Local)",
        "description": "Default local Swarms / Autoresearch execution profile.",
        "optimizer_type": OptimizerType.AUTORESEARCH.value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": True,
        "available": True,
    },
    {
        "id": "ar-single",
        "revision": "local-v1",
        "name": "AR-SINGLE",
        "description": "Single-agent local Autoresearch profile.",
        "optimizer_type": optimizer_type_for("ar-single").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "ar-swarm",
        "revision": "local-v1",
        "name": "AR-SWARM",
        "description": "Multi-worker local Autoresearch swarm profile.",
        "optimizer_type": optimizer_type_for("ar-swarm").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-gepa",
        "revision": "local-v1",
        "name": "Specialty GEPA",
        "description": "Local GEPA specialty optimizer profile.",
        "optimizer_type": optimizer_type_for("gepa").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-gepa-ai",
        "revision": "local-v1",
        "name": "Specialty GEPA (gepa-ai)",
        "description": "Ported upstream gepa-ai reflective Pareto specialty optimizer.",
        "optimizer_type": optimizer_type_for("gepa-ai").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-mipro",
        "revision": "local-v1",
        "name": "Specialty MIPRO",
        "description": "Local MIPRO specialty optimizer profile.",
        "optimizer_type": optimizer_type_for("mipro").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-gelo",
        "revision": "local-v1",
        "name": "Specialty GELO",
        "description": "Local GELO specialty optimizer profile.",
        "optimizer_type": optimizer_type_for("gelo").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-mapo",
        "revision": "local-v1",
        "name": "Specialty MAPO",
        "description": "Local MAPO specialty optimizer profile.",
        "optimizer_type": optimizer_type_for("mapo").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
    {
        "id": "specialty-ohco",
        "revision": "local-v1",
        "name": "Specialty OHCO",
        "description": "Local OHCO specialty optimizer profile.",
        "optimizer_type": optimizer_type_for("ohco").value,
        "requires_research_task": False,
        "supports_guidance": True,
        "default": False,
        "available": True,
    },
)

if GEPA_RELEASE:
    _FAMILY_SPECS = tuple(spec for spec in _FAMILY_SPECS if spec[0] == "gepa")
    LOCAL_PROFILES = tuple(
        {**profile, "default": True} for profile in LOCAL_PROFILES
        if profile["id"] == DEFAULT_LOCAL_PROFILE
    )

elif RELEASE_BUILD:
    # Unshipped optimizers, plus wave topologies that do not run on the Temper machine.
    unshipped = {
        "gepa-ai", "mipro", "gelo", "mapo", "ohco",
        "parallel-relay", "islands", "specialist-roles", "tournament-synth",
    }
    _FAMILY_SPECS = tuple(spec for spec in _FAMILY_SPECS if spec[0] not in unshipped)
    LOCAL_PROFILES = tuple(
        {**profile, "default": profile["id"] == DEFAULT_LOCAL_PROFILE}
        for profile in LOCAL_PROFILES
        if profile["id"].removeprefix("specialty-") not in unshipped
    )


def _inkling_spec(provider_id: str, *, dedicated: bool) -> dict[str, Any]:
    """Build a Shoal v2 Inkling-2-Mini inference catalog spec matching live tariffs and 256K ctx."""
    suffix = "-dedicated" if dedicated else ""
    slug = f"inkling-2-mini{suffix}"
    return {
        "provider_id": provider_id,
        "profile_id": f"{provider_id}-{slug}",
        "model": f"{provider_id}/{slug}",
        "effort": "xhigh",
        "context_window": SHOAL_MODEL_CONTEXT_WINDOW,
        "maximum_output_tokens": 32768,
        "per_call_cap": "0.75" if dedicated else "0.50",
        "input_price": "0.15" if dedicated else "0.10",
        "cached_price": "0.015" if dedicated else "0.01",
        "output_price": "0.60" if dedicated else "0.40",
    }


# Supported local inference providers (strictly excluding disallowed provider keys and models).
_INFERENCE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "provider_id": "morph",
        "profile_id": "morph-dsv41flash",
        "model": "morph/morph-dsv41flash",
        "effort": "medium",
        "context_window": MORPH_FLASH_CONTEXT_WINDOW,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.50",
        "input_price": "0.12",
        "cached_price": "0.008",
        "output_price": "0.80",
    },
    _inkling_spec("synth", dedicated=False),
    _inkling_spec("synth", dedicated=True),
    _inkling_spec("shoal", dedicated=False),
    _inkling_spec("shoal", dedicated=True),
    {
        "provider_id": "reflection",
        "profile_id": "reflection-beam",
        "model": "reflection/beam-1.0",
        "effort": "medium",
        "context_window": REFLECTION_BEAM_CONTEXT_WINDOW,
        "maximum_output_tokens": 131072,
        "per_call_cap": "0.01",
        "input_price": "0",
        "cached_price": "0",
        "output_price": "0",
    },
    {
        "provider_id": "codex",
        "profile_id": "codex-oauth",
        "model": "codex/gpt-6.1-terra",
        "effort": "medium",
        "context_window": CODEX_TERRA_CONTEXT_WINDOW,
        "maximum_output_tokens": 32768,
        "per_call_cap": "1.00",
        "input_price": "1.25",
        "cached_price": "0.3125",
        "output_price": "5.00",
    },
    {
        "provider_id": "anthropic",
        "profile_id": "anthropic-claude-sonnet-4",
        "model": "anthropic/claude-sonnet-4",
        "effort": "medium",
        "context_window": 200000,
        "maximum_output_tokens": 16384,
        "per_call_cap": "2.00",
        "input_price": "3.00",
        "cached_price": "0.30",
        "output_price": "15.00",
    },
    {
        "provider_id": "gemini",
        "profile_id": "gemini-2-5-flash",
        "model": "gemini/gemini-2.5-flash",
        "effort": "medium",
        "context_window": 1000000,
        "maximum_output_tokens": 65536,
        "per_call_cap": "1.00",
        "input_price": "0.30",
        "cached_price": "0.075",
        "output_price": "2.50",
    },
    {
        "provider_id": "openrouter",
        "profile_id": "openrouter-deepseek-v3",
        "model": "openrouter/deepseek/deepseek-v3",
        "effort": "medium",
        "context_window": 131072,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.75",
        "input_price": "0.27",
        "cached_price": "0.07",
        "output_price": "1.10",
    },
    {
        "provider_id": "groq",
        "profile_id": "groq-llama-3-3-70b",
        "model": "groq/llama-3.3-70b-versatile",
        "effort": "medium",
        "context_window": 131072,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.50",
        "input_price": "0.59",
        "cached_price": "0.59",
        "output_price": "0.79",
    },
    {
        "provider_id": "fireworks",
        "profile_id": "fireworks-qwen3-235b",
        "model": "fireworks/qwen3-235b",
        "effort": "medium",
        "context_window": 131072,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.75",
        "input_price": "0.90",
        "cached_price": "0.90",
        "output_price": "0.90",
    },
    {
        "provider_id": "together",
        "profile_id": "together-llama-3-3-70b",
        "model": "together/meta-llama-3.3-70b-instruct",
        "effort": "medium",
        "context_window": 131072,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.75",
        "input_price": "0.90",
        "cached_price": "0.90",
        "output_price": "0.90",
    },
    {
        "provider_id": "xai",
        "profile_id": "xai-grok-3-mini",
        "model": "xai/grok-3-mini",
        "effort": "medium",
        "context_window": 131072,
        "maximum_output_tokens": 16384,
        "per_call_cap": "0.50",
        "input_price": "0.30",
        "cached_price": "0.075",
        "output_price": "0.50",
    },
    {
        "provider_id": "openai_compat",
        "profile_id": "ollama-local",
        "model": "ollama/local",
        "effort": "medium",
        "context_window": 65536,
        "maximum_output_tokens": 8192,
        "per_call_cap": "0",
        "input_price": "0",
        "cached_price": "0",
        "output_price": "0",
    },
)

_SANDBOX_SPECS: tuple[dict[str, Any], ...] = (
    {
        "profile_id": "local",
        "size_id": "local-host",
        "domicile": "local",
        "cpu_millis": 4000,
        "memory_bytes": 8 * 1024 * 1024 * 1024,
        "disk_bytes": 20 * 1024 * 1024 * 1024,
        "hourly_price": "0",
    },
    {
        "profile_id": "docker",
        "size_id": "docker-4vcpu-8g",
        "domicile": "local",
        "cpu_millis": 4000,
        "memory_bytes": 8 * 1024 * 1024 * 1024,
        "disk_bytes": 40 * 1024 * 1024 * 1024,
        "hourly_price": "0",
    },
    {
        "profile_id": "modal",
        "size_id": "modal-4vcpu-8g",
        "domicile": "us",
        "cpu_millis": 4000,
        "memory_bytes": 8 * 1024 * 1024 * 1024,
        "disk_bytes": 40 * 1024 * 1024 * 1024,
        "hourly_price": "0.252",
    },
    {
        "profile_id": "boat",
        "size_id": "boat-4vcpu-8g",
        "domicile": "us",
        "cpu_millis": 4000,
        "memory_bytes": 8 * 1024 * 1024 * 1024,
        "disk_bytes": 40 * 1024 * 1024 * 1024,
        "hourly_price": "0.036",
    },
)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sandbox_option_id(profile_id: str, size_id: str) -> str:
    prefix = _sha256_hex(f"{profile_id}:{size_id}")[:16]
    digest = _sha256_hex(f"hillclimb:sandbox:{profile_id}:{size_id}")
    return f"sbo1_{prefix}_{digest}"


def _provider_configured(provider_id: str) -> bool:
    try:
        return provider_auth.resolve_provider_credential(provider_id) is not None
    except (OSError, ValueError):
        return False


_SUPPORTED_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")


def _routing_catalog() -> dict[str, Any]:
    routes: list[dict[str, Any]] = []
    models: list[str] = []
    providers: list[str] = []
    capabilities: list[dict[str, Any]] = []
    for spec in _INFERENCE_SPECS:
        prov = spec["provider_id"]
        if prov not in providers:
            providers.append(prov)
        models.append(spec["model"])
        routes.append(
            {
                "preset": spec["profile_id"],
                "model": spec["model"],
                "providers": [prov],
            }
        )
        default_effort = str(spec["effort"])
        efforts = (
            list(_SUPPORTED_EFFORTS)
            if default_effort in _SUPPORTED_EFFORTS
            else [default_effort, *_SUPPORTED_EFFORTS]
        )
        capabilities.append(
            {
                "model": spec["model"],
                "efforts": efforts,
                "context_window": int(spec["context_window"]),
                "maximum_output_tokens": int(spec["maximum_output_tokens"]),
            }
        )
    rev_payload = {"routes": routes, "capabilities": capabilities}
    rev = "rc1_" + _sha256_hex(json.dumps(rev_payload, sort_keys=True))[:16]
    return {
        "revision": rev,
        "models": models,
        "capabilities": capabilities,
        "providers": providers,
        "routes": routes,
    }


def build_families_payload() -> dict[str, Any]:
    """Build strict `FamilyList` payload listing all local topologies & optimizers."""
    families = [
        {
            "id": fam_id,
            "version": version,
            "summary": summary,
            "optimizer_type": optimizer_type_for_name(fam_id),
            "research_binding": "hillclimb-local",
            "required_actor_types": list(actors),
            **(
                {"release_status": "experimental" if optimizer_type_for_name(fam_id) == "autoresearch" else "supported"}
                if RELEASE_BUILD else {}
            ),
        }
        for fam_id, version, summary, actors in _FAMILY_SPECS
    ]
    swarms_v2_digest = "sha256:" + _sha256_hex("hillclimb:topology:swarms_v2:1")
    fork_flush_digest = "sha256:" + _sha256_hex("hillclimb:topology:fork_flush:1")
    return {
        "topologies": [] if GEPA_RELEASE else [
            {
                "topology": "swarms_v2",
                "version": 1,
                "label": "default",
                "auto": True,
                "availability": "served",
                "definition_digest": swarms_v2_digest,
            },
            {
                "topology": "fork_flush",
                "version": 1,
                "label": "experimental",
                "auto": False,
                "availability": "served",
                "definition_digest": fork_flush_digest,
            },
        ],
        "families": families,
        "routing": _routing_catalog(),
    }


def build_profiles_payload(*, research_task: str | None = None) -> dict[str, Any]:
    """Build strict `RunProfileCatalog` payload for local execution profiles."""
    del research_task
    routing = _routing_catalog()
    profiles = [
        {
            **item,
            "unavailable_reason": None,
            "routing": routing,
        }
        for item in LOCAL_PROFILES
    ]
    return {
        "default_profile": DEFAULT_LOCAL_PROFILE,
        "profiles": profiles,
    }


def build_launch_choices_payload(
    *,
    profile: str | None = None,
    domicile_requirement: str | None = None,
    parallel_workers: int | None = None,
    wall_time_seconds: int | None = None,
    maximum_charge: str | None = None,
) -> dict[str, Any]:
    """Build strict `LaunchChoices` inspecting local `provider_auth` and sandbox options."""
    del parallel_workers
    run_profile = (profile or DEFAULT_LOCAL_PROFILE).strip() or DEFAULT_LOCAL_PROFILE
    domicile = (
        domicile_requirement
        if domicile_requirement in {"us_only", "us_or_europe", "unrestricted"}
        else "unrestricted"
    )
    wall_sec = int(wall_time_seconds) if wall_time_seconds is not None and wall_time_seconds > 0 else 1200

    afford_charge: dict[str, str] | None = None
    afford_status = "not_evaluated"
    if maximum_charge is not None and maximum_charge.strip():
        try:
            dec = Decimal(maximum_charge.strip())
            if dec.is_finite() and dec > 0:
                afford_charge = format_money(dec)
                afford_status = "evaluated"
        except InvalidOperation:
            pass

    inference_profiles: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for spec in _INFERENCE_SPECS:
        configured = _provider_configured(spec["provider_id"])
        profile_entry = {
            "profile_id": spec["profile_id"],
            "model": spec["model"],
            "effort": spec["effort"],
            "profile_digest": "sha256:" + _sha256_hex(f"{spec['profile_id']}:{spec['model']}"),
            "context_window": int(spec["context_window"]),
            "maximum_output_tokens": int(spec["maximum_output_tokens"]),
            "per_call_spend_cap": format_money(spec["per_call_cap"]),
            "input_price_per_million_tokens": format_money(spec["input_price"]),
            "cached_input_price_per_million_tokens": format_money(spec["cached_price"]),
            "output_price_per_million_tokens": format_money(spec["output_price"]),
        }
        if configured or spec["provider_id"] == "openai_compat":
            inference_profiles.append(profile_entry)
        else:
            exclusions.append(
                {
                    "kind": "inference",
                    "profile_id": spec["profile_id"],
                    "cause": "not_executable",
                    "code": "provider_credentials_missing",
                }
            )

    default_inf = inference_profiles[0]["profile_id"] if inference_profiles else None

    sandbox_profiles: list[dict[str, Any]] = []
    for sb in _SANDBOX_SPECS:
        opt_id = _sandbox_option_id(sb["profile_id"], sb["size_id"])
        price = format_money(sb["hourly_price"])
        sandbox_profiles.append(
            {
                "profile_id": sb["profile_id"],
                "size_id": sb["size_id"],
                "domicile": sb["domicile"],
                "gpu_kind": None,
                "gpu_count": None,
                "cpu_millis": int(sb["cpu_millis"]),
                "memory_bytes": int(sb["memory_bytes"]),
                "disk_bytes": int(sb["disk_bytes"]),
                "hourly_price": price,
                "option_required": False,
                "options": [{"option_id": opt_id, "hourly_price": price}],
            }
        )

    roles = [
        {
            "actor_id": "planner-1",
            "role": "planner",
            "default_inference_profile": default_inf,
            "default_sandbox_profile": "local",
            "planner_decides_allowed": True,
        },
        {
            "actor_id": "worker-1",
            "role": "worker",
            "default_inference_profile": default_inf,
            "default_sandbox_profile": "local",
            "planner_decides_allowed": True,
        },
        {
            "actor_id": "reviewer-1",
            "role": "reviewer",
            "default_inference_profile": default_inf,
            "default_sandbox_profile": "local",
            "planner_decides_allowed": True,
        },
    ]

    body_without_rev: dict[str, Any] = {
        "run_profile": run_profile,
        "optimizer_type": optimizer_type_for_name(run_profile),
        "domicile_requirement": domicile,
        "affordability": {
            "status": afford_status,
            "maximum_charge": afford_charge,
            "wall_time_seconds": wall_sec,
        },
        "roles": roles,
        "inference_profiles": inference_profiles,
        "sandbox_profiles": sandbox_profiles,
        "exclusions": exclusions,
    }
    menu_revision = "lcm1_" + _sha256_hex(json.dumps(body_without_rev, sort_keys=True, separators=(",", ":")))
    return {"menu_revision": menu_revision, **body_without_rev}
