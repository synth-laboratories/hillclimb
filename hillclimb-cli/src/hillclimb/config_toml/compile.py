"""Declarative ``optimizer.toml`` to daemon ``CampaignConfig`` compilation helpers."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from typing import Optional
from uuid import UUID

from ..autoresearch.pricing import is_morph_model
from ..autoresearch.shoal import is_shoal_model
from ..launcher import OptimizerType
from ..provider_policy import require_approved
from ._common import OptimizerConfigError
from .algo_sections import GeloSectionConfig
from .schema import OptimizerConfig
from ..target_identity import ImageResolver
from ..typed_errors import live_execution_required

_CHATGPT_CODEX_ORIGIN = "https://chatgpt.com/backend-api/codex"

PROVIDER_DEFAULTS: Mapping[str, tuple[str, str | None]] = {
    "synth": ("https://shoal.usesynth.ai/v1", "SYNTH_API_KEY"),
    "reflection": ("https://api.reflection.ai/openai/v1", "REFLECTION_API_KEY"),
    "chatgpt": (_CHATGPT_CODEX_ORIGIN, None),
    "morph": ("https://api.morphllm.com/v1", "MORPH_API_KEY"),
    "shoal": ("https://shoal.usesynth.ai/v1", "SHOAL_API_KEY"),
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openrouter": ("https://openrouter.ai/api", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai", "GROQ_API_KEY"),
    "together": ("https://api.together.xyz", "TOGETHER_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference", "FIREWORKS_API_KEY"),
}

_VALID_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def require_live_campaign(document: Mapping[str, object]) -> None:
    """Refuse non-live settings in legacy campaign documents at launch boundaries."""
    target = document.get("target")
    autoresearch = document.get("autoresearch")
    if (
        document.get("execution_mode") not in (None, "live")
        or document.get("runtime") == "synthetic"
        or document.get("loopback") is True
        or document.get("synthetic") is True
        or (isinstance(target, Mapping) and target.get("kind") == "synthetic")
        or (isinstance(autoresearch, Mapping) and autoresearch.get("loopback") is True)
    ):
        raise live_execution_required("Only live execution is supported. Supply a live campaign config.")


# The SDK's in-process proposer server (the caller's own function); not a model provider.
_SDK_LOOPBACK_PROPOSER = "loopback"


def _proposer_provider(
    model: str | None,
    explicit: str | None,
    *,
    origin: str | None,
    sdk_loopback: bool = False,
) -> str | None:
    selected = explicit.strip().lower() if explicit else ""
    if not selected and model:
        low = model.strip().lower()
        if is_shoal_model(model):
            selected = "shoal" if low.startswith("shoal/") else "synth"
        elif is_morph_model(model):
            selected = "morph"
        elif "/" in low:
            selected = low.split("/", 1)[0]
        elif origin in (None, _CHATGPT_CODEX_ORIGIN) and low.startswith(("gpt-", "o3", "o4")):
            selected = "chatgpt"
    if selected and not (sdk_loopback and selected == _SDK_LOOPBACK_PROPOSER):
        # A named or inferred proposer provider must be in the approved fleet.
        require_approved(selected, site="optimizer proposer")
    return "chatgpt" if selected == "codex" else selected or None


def resolve_proposer_endpoint(
    opt_cfg: OptimizerConfig,
    *,
    proposer_url: Optional[str] = None,
    proposer_provider: Optional[str] = None,
    proposer_api_key_env: Optional[str] = None,
    proposer_model: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve ``(upstream_origin, upstream_authorization_env)`` from kwargs + ``[proposer]``."""
    raw_url = proposer_url or opt_cfg.proposer.url
    provider_key = _proposer_provider(
        proposer_model or opt_cfg.proposer.model,
        proposer_provider or opt_cfg.proposer.provider,
        origin=raw_url,
        # Only an explicit in-process caller (the SDK loopback server) may name `loopback`;
        # a config file's `[proposer] provider = "loopback"` is still refused.
        sdk_loopback=proposer_provider == _SDK_LOOPBACK_PROPOSER,
    )
    defaults = PROVIDER_DEFAULTS.get(provider_key) if provider_key is not None else None
    if provider_key == "chatgpt" and raw_url is not None and raw_url.rstrip("/") != _CHATGPT_CODEX_ORIGIN:
        raise OptimizerConfigError("ChatGPT Codex OAuth requires the ChatGPT subscription endpoint")
    if raw_url is None:
        if provider_key in ("synth", "shoal"):
            from ..autoresearch.shoal import resolve_shoal_base_url

            raw_url = resolve_shoal_base_url()
        elif provider_key in ("morph", "reflection"):
            raw_url = os.environ.get(f"{provider_key.upper()}_BASE_URL", "").strip() or defaults[0]
        elif defaults is not None:
            raw_url = defaults[0]
    origin = raw_url.rstrip("/") if isinstance(raw_url, str) and raw_url.strip() else None
    api_key_env = (
        proposer_api_key_env
        or opt_cfg.proposer.api_key_env
        or (defaults[1] if defaults is not None else None)
    )
    return origin, api_key_env


def is_declarative_optimizer_toml(document: Mapping[str, object]) -> bool:
    """Return True when ``document`` is a declarative ``optimizer.toml`` (not raw CampaignConfig)."""
    if "algorithm_id" in document or "runtime" in document:
        return False
    return (
        document.get("schema_version") == "hillclimb.optimizer.v1"
        or "algorithm" in document
        or any(key in document for key in ("proposer", "scoring", "objectives", "policy", "target", "stop", "mapo", "gelo"))
    )


def _policy_digest(policy_content: Mapping[str, object]) -> str:
    ordered = {
        "prompts": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("prompts") or {}).items())),  # type: ignore[union-attr]
        "harness": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("harness") or {}).items())),  # type: ignore[union-attr]
        "environment": dict(sorted((str(k), str(v)) for k, v in (policy_content.get("environment") or {}).items())),  # type: ignore[union-attr]
        "model_route": str(policy_content["model_route"]),
        "sampler_weights": policy_content.get("sampler_weights"),
    }
    raw = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _sha256_hex(value: object) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_search_options(
    opt_cfg: OptimizerConfig,
    *,
    prompt_levers: Sequence[str],
    train_count: int,
    iterations: int,
    minibatch: int,
    callback_only: bool = False,
) -> dict[str, object]:
    """Build daemon ``search.options`` for GEPA, MIPRO, GELO, or MAPO."""
    if opt_cfg.algorithm in {"gepa", "gepa-ai"}:
        levers = list(prompt_levers) or ["stage2_system"]
        if opt_cfg.algorithm == "gepa-ai":
            options: dict[str, object] = {
                "mode": "adaptive",
                "reflector": "direct_reflector",
                "prompt_lever": levers[0],
                "prompt_levers": levers,
                "component_selector": "round_robin",
                "minibatch_sampler": "epoch_shuffled",
                "auto_merge": True,
                "lca_merge": True,
                "max_merge_invocations": 5,
                "minibatch_early_stop": True,
                "retain_best_mean": True,
                "max_reflection_records": min(8, max(4, minibatch)),
                "guidance": opt_cfg.proposer.guidelines.to_gepa_guidance(),
            }
        else:
            options = {
                "mode": "adaptive",
                "reflector": "direct_reflector",
                "prompt_lever": levers[0],
                "prompt_levers": levers,
                "max_reflection_records": min(8, max(4, minibatch)),
                "minibatch_early_stop": False,
                "guidance": opt_cfg.proposer.guidelines.to_gepa_guidance(),
            }
        if opt_cfg.stop.max_metric_calls is not None:
            options["max_search_rollouts"] = opt_cfg.stop.max_metric_calls
        return options
    if opt_cfg.algorithm == "mipro":
        levers = list(prompt_levers) or ["stage2_system"]
        return {
            "modules": [{"instruction_key": key, "depends_on": []} for key in levers],
            "dataset_description": "Hillclimb declarative campaign optimization",
            "demo_packs": 2,
            "max_demos": max(1, min(2, train_count)),
            "instructions": 3 if iterations >= 3 else 2,
            "proposer_examples": max(1, min(4, train_count)),
            "val_eval_every": 1,
            "tpe": {"startup": 2, "draws": 8, "gamma": 0.25},
        }
    if opt_cfg.algorithm == "mapo":
        if opt_cfg.mapo is not None:
            opts = opt_cfg.mapo.to_search_options()
            if callback_only and not opt_cfg.policy.write_mask.allow_harness:
                opts["stages"] = ["prompt"]
            if opts.get("allowed_prompt_fields") is None and prompt_levers:
                opts["allowed_prompt_fields"] = list(prompt_levers)
            if opts.get("allowed_harness_fields") is None and opt_cfg.policy.write_mask.harness_fields:
                opts["allowed_harness_fields"] = list(opt_cfg.policy.write_mask.harness_fields)
            return opts
        stages = ["prompt"] if (callback_only or not opt_cfg.policy.write_mask.allow_harness) else ["harness", "prompt"]
        return {
            "stages": stages,
            "proposals_per_stage": max(1, min(64, iterations)),
            "allowed_prompt_fields": list(prompt_levers) if prompt_levers else None,
            "allowed_harness_fields": (
                list(opt_cfg.policy.write_mask.harness_fields)
                if opt_cfg.policy.write_mask.harness_fields
                else None
            ),
        }
    if opt_cfg.algorithm == "ohco" and opt_cfg.policy.write_mask.harness_fields:
        return {"editable_files": list(opt_cfg.policy.write_mask.harness_fields)}
    if opt_cfg.algorithm == "go-ex":
        options = opt_cfg.gelo.to_search_options() if opt_cfg.gelo is not None else {}
        if opt_cfg.stop.max_metric_calls is not None:
            # Reserve heldout calls inside GELO's budget before the gateway cap applies.
            configured_max = (opt_cfg.gelo or GeloSectionConfig()).max_rollouts
            options["max_rollouts"] = min(configured_max, opt_cfg.stop.max_metric_calls)
        if opt_cfg.target.kind != "synthetic" and opt_cfg.policy.write_mask.restrict_to_mutable:
            options["allowed_prompt_fields"] = list(opt_cfg.policy.write_mask.mutable_levers)
        return options
    if opt_cfg.algorithm in {"autoresearch", "ar-single", "autoresearch-swarms", "ar-swarm"}:
        levers = [
            {
                "key": key,
                "kind": "prompt_patch",
                "mutable": True,
                "description": f"Editable prompt lever {key}",
                "max_bytes": 32768,
            }
            for key in (list(prompt_levers) or ["stage2_system"])
        ]
        ar_opts: dict[str, object] = {
            "levers": levers,
            "max_experiments": max(1, min(10_000, iterations)),
            "budget_cap_micros": max(0, round((opt_cfg.stop.cap_usd or 5.0) * 1_000_000)),
        }
        if opt_cfg.stop.tokens_max is not None:
            ar_opts["token_budget_max"] = int(opt_cfg.stop.tokens_max)
        if opt_cfg.stop.max_wall_seconds is not None:
            ar_opts["wall_time_seconds_max"] = max(1, round(opt_cfg.stop.max_wall_seconds))
        if opt_cfg.stop.target_score is not None:
            ar_opts["target_score"] = float(opt_cfg.stop.target_score)
        if opt_cfg.algorithm in {"autoresearch-swarms", "ar-swarm"}:
            ar_opts["explorer_slots"] = 1
            ar_opts["optimizer_slots"] = 1
            ar_opts["slot_turns_enabled"] = True
        return ar_opts
    return {}


def derive_spend_ceilings(cap_micros: int, queue: Mapping[str, int]) -> tuple[int, int]:
    """Return ``(rollout_ceiling_micros, effect_ceiling_micros)`` for a campaign.

    One rollout reserves at most ``min($0.025, cap / max(4, 2 * slots))``; a single effect
    (a proposer call) at most ``min($0.10, cap / 4)`` but never below the rollout ceiling.
    The engine requires rollout ceiling <= effect ceiling, and a Harbor agent proxy's
    per-request ceiling <= rollout ceiling (``HarborTarget.to_runtime_config`` clamps it).
    """
    rollout_slots = max(1, int(queue["slots"]))
    rollout_ceiling = max(1, min(25_000, cap_micros // max(4, rollout_slots * 2)))
    effect_ceiling = max(rollout_ceiling, min(100_000, max(1, cap_micros // 4)))
    return rollout_ceiling, effect_ceiling


def build_role_profile(
    opt_cfg: OptimizerConfig,
    *,
    upstream_origin: str,
    upstream_authorization_env: Optional[str],
    effect_ceiling_micros: int,
    queue: Mapping[str, int],
    proposer_model: Optional[str] = None,
    proposer_effort: Optional[str] = None,
    proposer_provider: Optional[str] = None,
) -> dict[str, object]:
    """Build daemon ``runtime.*.role`` profile with auth env and reasoning effort."""
    p_model = proposer_model or opt_cfg.proposer.model or "default"
    provider = _proposer_provider(
        p_model,
        proposer_provider or opt_cfg.proposer.provider,
        origin=upstream_origin.rstrip("/"),
        sdk_loopback=proposer_provider == _SDK_LOOPBACK_PROPOSER,
    )
    wire_model = p_model
    if provider in {"chatgpt", "morph", "reflection", "synth", "shoal"}:
        wire_model = p_model.split("/", 1)[-1]
    if provider == "reflection" and wire_model.lower() in {"beam", "beam1.0", "beam-1.0", "beam-501b-a23b"}:
        wire_model = "Beam-1.0-501B-A23B"
    p_effort = proposer_effort if proposer_effort is not None else opt_cfg.proposer.effort
    role_tokens_max = min(8192, int(queue["proposer_tokens_per_minute"]))
    role_proxy: dict[str, object] = {
        "upstream_origin": upstream_origin.rstrip("/"),
        "upstream_authorization_env": upstream_authorization_env,
        "request_ceiling_micros": effect_ceiling_micros,
        "request_tokens_max": role_tokens_max,
        "timeout_seconds": max(5, int(opt_cfg.limits.request_timeout_seconds)),
        "queue": dict(queue),
    }
    if provider in {"chatgpt", "synth", "shoal"}:
        role_proxy["upstream_api"] = "responses"
    if provider == "chatgpt":
        role_proxy["upstream_auth"] = {"scheme": "codex_oauth"}
    if provider == "reflection" and p_effort in {"none", "minimal"}:
        raise OptimizerConfigError("Reflection Beam requires reasoning effort low or higher")
    if p_effort and p_effort in _VALID_REASONING_EFFORTS:
        role_proxy["reasoning_effort"] = p_effort
    endpoint = upstream_origin.rstrip("/")
    if provider == "chatgpt":
        endpoint += "/responses"
    elif endpoint.endswith("/v1"):
        endpoint += "/chat/completions"
    else:
        endpoint += "/v1/chat/completions"
    revision = {"model": p_model, "effort": p_effort, "origin": upstream_origin.rstrip("/")}
    if provider in {"chatgpt", "morph", "reflection", "synth", "shoal"}:
        revision.update({"provider": provider, "wire_model": wire_model})
    return {
        "agent": {
            "kind": "direct_reflector",
            "endpoint": endpoint,
            "model": wire_model,
            "timeout_seconds": max(5, int(opt_cfg.limits.request_timeout_seconds)),
            "bearer_env": None,
            "output_tokens_max": min(4096 if opt_cfg.algorithm in {"go-ex", "ohco"} else 2048, role_tokens_max),
        },
        "runtime_revision": _sha256_hex(revision),
        "workspace_manifest_sha256": opt_cfg.proposer.guidelines.manifest_sha256.removeprefix(
            "sha256:"
        ),
        "proxy": role_proxy,
    }


def compile_optimizer_toml_to_campaign(
    opt_cfg: OptimizerConfig,
    *,
    run_id: Optional[UUID | str] = None,
    seed_prompts: Optional[Mapping[str, str]] = None,
    seed_harness: Optional[Mapping[str, str]] = None,
    train_tasks: Optional[Sequence[str]] = None,
    val_tasks: Optional[Sequence[str]] = None,
    final_test_tasks: Optional[Sequence[str]] = None,
    tasks: Optional[Mapping[str, Mapping[str, object]]] = None,
    target_metadata_sha256: Optional[str] = None,
    proposer_url: Optional[str] = None,
    proposer_provider: Optional[str] = None,
    proposer_api_key_env: Optional[str] = None,
    proposer_model: Optional[str] = None,
    proposer_effort: Optional[str] = None,
    iterations_override: Optional[int] = None,
    seed_override: Optional[int] = None,
    image_resolver: Optional[ImageResolver] = None,
) -> dict[str, object]:
    """Compile a declarative ``OptimizerConfig`` into a Rust daemon ``CampaignConfig`` dict.

    ``[target.pins]`` are enforced here, before launch: a Harbor image pin resolves through
    ``image_resolver`` (or a digest-qualified ``agent_image``). The resolved identity is recorded
    on the campaign as ``target_identity``.
    """
    if opt_cfg.optimizer_type is OptimizerType.AUTORESEARCH:
        raise OptimizerConfigError(
            "Autoresearch optimizer.toml should be dispatched via the autoresearch runtime, "
            "not compile_optimizer_toml_to_campaign"
        )
    if opt_cfg.target.kind == "python_callback":
        raise OptimizerConfigError(
            "Declarative optimizer.toml with target.kind = 'python_callback' requires a Python "
            "evaluate callback; run it via `hillclimb.optimize(config=..., evaluate=..., train=..., val=...)` "
            "or set `[target] kind = 'container' | 'harbor' | 'synthetic'`."
        )

    effective_seed = seed_override if seed_override is not None else opt_cfg.seed
    iterations = (
        iterations_override
        if iterations_override is not None
        else opt_cfg.stop.step_bound()
    )
    cap_micros = max(1, int(round(opt_cfg.stop.cap_usd * 1_000_000)))
    queue = opt_cfg.limits.to_queue_limits()
    rollout_ceiling_micros, effect_ceiling_micros = derive_spend_ceilings(cap_micros, queue)
    prompt_levers = tuple(opt_cfg.policy.write_mask.mutable_levers or ("stage2_system",))

    if opt_cfg.target.kind == "synthetic":
        synth_seed_content = {
            "prompts": {},
            "harness": {},
            "environment": {},
            "model_route": "fixture",
            "sampler_weights": None,
        }
        train_ids = list(train_tasks) if train_tasks else [f"train-{i}" for i in range(6)]
        val_ids = list(val_tasks) if val_tasks else [f"val-{i}" for i in range(4)]
        final_ids = list(final_test_tasks) if final_test_tasks else [f"test-{i}" for i in range(2)]
        effective_minibatch = max(1, min(len(train_ids), opt_cfg.minibatch))
        options = build_search_options(
            opt_cfg,
            prompt_levers=prompt_levers,
            train_count=len(train_ids),
            iterations=iterations,
            minibatch=effective_minibatch,
        )
        daemon_algorithm = "gepa" if opt_cfg.algorithm == "gepa-ai" else opt_cfg.algorithm
        campaign: dict[str, object] = {
            "algorithm_id": daemon_algorithm,
            "search": {
                "seed": effective_seed,
                "seed_policy": _policy_digest(synth_seed_content),
                "train": train_ids,
                "validation": val_ids,
                "final_test": final_ids,
                "iterations": iterations,
                "minibatch": effective_minibatch,
                "options": options if options else None,
            },
            "runtime": "synthetic",
            "cap_micros": 0,
            "effect_ceiling_micros": 0,
            "cache_mode": "off",
            "cache_dir": None,
        }
        if run_id is not None:
            campaign["run_id"] = str(run_id)
        return campaign

    if opt_cfg.target.kind not in {"container", "harbor"}:
        raise OptimizerConfigError(
            f"Unsupported target.kind {opt_cfg.target.kind!r} for daemon compilation; "
            "expected 'container', 'harbor', or 'synthetic'"
        )

    upstream_origin, upstream_auth_env = resolve_proposer_endpoint(
        opt_cfg,
        proposer_url=proposer_url,
        proposer_provider=proposer_provider,
        proposer_api_key_env=proposer_api_key_env,
        proposer_model=proposer_model,
    )
    if upstream_origin is None:
        raise OptimizerConfigError(
            "Compiling a container/harbor optimizer.toml requires `[proposer] url` or a known `[proposer] provider`"
        )

    prompts_map = (
        {str(k): str(v) for k, v in seed_prompts.items()}
        if seed_prompts
        else {lever: f"Seed instruction for {lever}." for lever in prompt_levers}
    )
    model_route = opt_cfg.policy.model or opt_cfg.proposer.model or "default"
    seed_policy_content = {
        "prompts": dict(sorted(prompts_map.items())),
        "harness": dict(sorted((seed_harness or {}).items())),
        "environment": {},
        "model_route": model_route,
        "sampler_weights": None,
    }
    seed_policy_id = _policy_digest(seed_policy_content)
    rollout_tokens_max = min(8192, queue["tokens_per_minute"] - queue["proposer_tokens_per_minute"])
    rollout_admission = {
        "ceiling_micros": rollout_ceiling_micros,
        "tokens_max": rollout_tokens_max,
        "queue": queue,
    }
    role_profile = build_role_profile(
        opt_cfg,
        upstream_origin=upstream_origin,
        upstream_authorization_env=upstream_auth_env,
        effect_ceiling_micros=effect_ceiling_micros,
        queue=queue,
        proposer_model=proposer_model,
        proposer_effort=proposer_effort,
        proposer_provider=proposer_provider,
    )

    task_map = {str(k): dict(v) for k, v in (tasks or {}).items()}
    if not task_map:
        raise OptimizerConfigError(
            f"target.kind = {opt_cfg.target.kind!r} requires explicit task definitions; "
            "use a CampaignConfig TOML with `[runtime.*.target.tasks]` or pass `target=ContainerTarget(..., tasks=...)` to `hillclimb.optimize()`."
        )

    train_ids = list(train_tasks or [])
    val_ids = list(val_tasks or [])
    final_ids = list(final_test_tasks or [])
    if not train_ids or not val_ids:
        for tid, meta in task_map.items():
            split = str(meta.get("split", "")).lower()
            if split in {"train", "train_reflect"}:
                train_ids.append(tid)
            elif split in {"val", "validation", "val_pareto"}:
                val_ids.append(tid)
            elif split in {"test", "final_test", "heldout"}:
                final_ids.append(tid)
    if not train_ids or not val_ids:
        raise OptimizerConfigError(
            "Compiled campaign requires non-empty train and validation task IDs"
        )

    effective_minibatch = max(1, min(len(train_ids), opt_cfg.minibatch))
    options = build_search_options(
        opt_cfg,
        prompt_levers=tuple(prompts_map),
        train_count=len(train_ids),
        iterations=iterations,
        minibatch=effective_minibatch,
    )

    from ..sdk.targets import ContainerTarget, HarborTarget

    runtime_mask = opt_cfg.policy.write_mask
    if opt_cfg.algorithm == "mipro":
        runtime_mask = runtime_mask.with_mipro_demonstrations()
    if opt_cfg.target.kind == "container":
        if not opt_cfg.target.base_url:
            raise OptimizerConfigError("[target] kind = 'container' requires target.base_url")
        target_obj = ContainerTarget(
            base_url=opt_cfg.target.base_url,
            namespace=opt_cfg.target.namespace,
            harness=opt_cfg.target.harness,
            provider=opt_cfg.target.provider,
            timeout_seconds=opt_cfg.target.timeout_seconds,
            tasks=task_map,
            metadata_sha256=target_metadata_sha256,
            pins=opt_cfg.target.pins,
        )
        runtime_block = target_obj.to_runtime_config(
            seed_policy_content=seed_policy_content,
            write_mask=runtime_mask,
            role_profile=role_profile,
            rollout_admission=rollout_admission,
        )
    else:
        if not opt_cfg.target.workspace:
            raise OptimizerConfigError("[target] kind = 'harbor' requires target.workspace")
        harbor_tasks = {str(k): {str(tk): str(tv) for tk, tv in v.items()} for k, v in task_map.items()}
        harbor_obj = HarborTarget(
            workspace=opt_cfg.target.workspace,
            timeout_seconds=opt_cfg.target.timeout_seconds,
            tasks=harbor_tasks,
            pins=opt_cfg.target.pins,
            image_resolver=image_resolver,
        )
        runtime_block = harbor_obj.to_runtime_config(
            seed_policy_content=seed_policy_content,
            write_mask=runtime_mask,
            role_profile=role_profile,
            rollout_admission=rollout_admission,
        )
    target_identity = (target_obj if opt_cfg.target.kind == "container" else harbor_obj).run_identity_receipt()

    daemon_algorithm = "gepa" if opt_cfg.algorithm == "gepa-ai" else opt_cfg.algorithm
    campaign_doc: dict[str, object] = {
        "algorithm_id": daemon_algorithm,
        "search": {
            "seed": effective_seed,
            "seed_policy": seed_policy_id,
            "train": train_ids,
            "validation": val_ids,
            "final_test": final_ids,
            "iterations": iterations,
            "minibatch": effective_minibatch,
            "options": options,
        },
        "runtime": runtime_block,
        "cap_micros": cap_micros,
        "effect_ceiling_micros": effect_ceiling_micros,
        "cache_mode": "off",
        "cache_dir": None,
    }
    if opt_cfg.algorithm in {"gepa", "gepa-ai"} and not final_ids:
        campaign_doc["final_evaluation"] = "external_sealed"
    if run_id is not None:
        campaign_doc["run_id"] = str(run_id)
    if target_identity is not None:
        campaign_doc["target_identity"] = target_identity
    return campaign_doc


def compile_plan_to_daemon_campaign(
    plan: object,
    *,
    run_id: Optional[UUID | str] = None,
    seed_prompts: Optional[Mapping[str, str]] = None,
    train_tasks: Optional[Sequence[str]] = None,
    val_tasks: Optional[Sequence[str]] = None,
    final_test_tasks: Optional[Sequence[str]] = None,
    tasks: Optional[Mapping[str, Mapping[str, object]]] = None,
    target_metadata_sha256: Optional[str] = None,
    proposer_url: Optional[str] = None,
    proposer_provider: Optional[str] = None,
    proposer_api_key_env: Optional[str] = None,
    daemon: Optional[str] = None,
) -> dict[str, object]:
    """Compile a Stage A ``ResolvedRunPlan`` directly into a Rust daemon ``CampaignConfig``."""
    from ..request.pillars import ExecutionMode, TargetKind
    from ..request.plan_types import ResolvedRunPlan
    from .schema import LimitsConfig, PolicyConfig, ProposerConfig, StopConfig, TargetConfig

    if not isinstance(plan, ResolvedRunPlan):
        raise TypeError(f"Expected ResolvedRunPlan, got {type(plan).__name__}")
    from .native_craftax import CRAFTAX_SUITE, compile_native_craftax

    if plan.target is not None and plan.target.suite == CRAFTAX_SUITE:
        from ..launcher import default_daemon

        if any(value is not None for value in (
            seed_prompts, train_tasks, val_tasks, final_test_tasks, tasks,
            target_metadata_sha256, proposer_url, proposer_provider, proposer_api_key_env,
        )):
            raise OptimizerConfigError("Native Craftax inputs must come from the approved request")
        return compile_native_craftax(plan, run_id, daemon if daemon is not None else default_daemon())
    if plan.engine_family not in {"specialty", "autoresearch"}:
        raise OptimizerConfigError(
            f"ResolvedRunPlan engine_family={plan.engine_family!r} is unsupported for daemon CampaignConfig"
        )

    primary_model = plan.role_models.author_balanced
    inferred_provider = primary_model.split("/", 1)[0] if "/" in primary_model else None
    tkind = (
        "synthetic"
        if plan.execution_mode is ExecutionMode.SYNTHETIC
        else (plan.target.kind.value if plan.target is not None else "synthetic")
    )
    if tkind == TargetKind.CALLBACK.value:
        tkind = "python_callback"

    synth_cfg = OptimizerConfig(
        algorithm=plan.algorithm,
        seed=plan.random_seed,
        minibatch=3 if plan.algorithm == "gepa-ai" else 4,
        proposer=ProposerConfig(
            model=primary_model,
            provider=proposer_provider or inferred_provider,
            url=proposer_url,
            api_key_env=proposer_api_key_env,
            effort=plan.role_models.reasoning_effort,
        ),
        policy=PolicyConfig(write_mask=plan.write_mask),
        target=TargetConfig(
            kind=tkind,
            base_url=plan.target.base_url if plan.target else None,
            namespace=(plan.target.namespace or "default") if plan.target else "default",
            harness=(plan.target.harness or "prompt_program") if plan.target else "prompt_program",
            provider=(plan.target.provider or "default") if plan.target else "default",
            timeout_seconds=(plan.target.timeout_seconds or 30) if plan.target else 30,
            suite=plan.target.suite if plan.target else None,
            workspace=plan.target.workspace if plan.target else None,
            pins=plan.target.pins if plan.target and tkind in {"harbor", "container"} else None,
        ),
        limits=LimitsConfig(
            max_rpm=plan.requests_per_minute_max,
            max_tpm=plan.tokens_per_minute_max,
            rollout_parallelism=plan.evaluations_concurrent_max,
            max_retries_429=plan.retries_429_max,
        ),
        stop=StopConfig(
            cap_usd=plan.cost_usd_max_micros / 1_000_000.0,
            max_metric_calls=plan.evaluations_max,
            max_wall_seconds=float(plan.wall_time_seconds_max),
            target_score=plan.target_score,
        ),
    )
    eff_tasks = tasks or (plan.target.tasks if plan.target and plan.target.tasks else None)
    eff_seed = seed_prompts or (
        {str(k): str(v) for k, v in plan.target.seed_policy.items()}
        if plan.target and plan.target.seed_policy
        else None
    )
    campaign = compile_optimizer_toml_to_campaign(
        synth_cfg,
        run_id=run_id,
        seed_prompts=eff_seed,
        seed_harness=plan.target.seed_harness if plan.target else None,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        final_test_tasks=final_test_tasks,
        tasks=eff_tasks,
        target_metadata_sha256=target_metadata_sha256,
        proposer_url=proposer_url,
        proposer_provider=proposer_provider,
        proposer_api_key_env=proposer_api_key_env,
        proposer_model=primary_model,
        proposer_effort=plan.role_models.reasoning_effort,
    )
    if plan.engine_family == "autoresearch":
        search_block = campaign.get("search")
        if isinstance(search_block, dict):
            opts = dict(search_block.get("options") or {}) if isinstance(search_block.get("options"), Mapping) else {}
            agg_val = plan.objectives.aggregation
            agg_str = agg_val.value if hasattr(agg_val, "value") else (str(agg_val) if agg_val else None)
            if agg_str in {"pareto", "constrained_argmax", "weighted_sum"}:
                opts["aggregation_mode"] = agg_str
            if plan.objectives.goal:
                opts["program_pack"] = {
                    "target_id": (plan.target.suite if plan.target and plan.target.suite else "target"),
                    "program_instructions": str(plan.objectives.goal),
                    "objective_summary": f"Primary: {plan.objectives.primary or 'reward'}",
                    "metric_names": [m.sensor_id for m in (plan.objectives.metrics or ())],
                }
            if plan.topology == "single":
                opts.setdefault("top_k_parent_sample", 2)
                campaign["algorithm_id"] = "autoresearch"
            elif plan.algorithm in {"autoresearch-swarms", "ar-swarm"} or (plan.workers or 1) > 1:
                workers = max(2, int(plan.workers or 2))
                opts["explorer_slots"] = max(1, workers // 2)
                opts["optimizer_slots"] = max(1, workers - opts["explorer_slots"])
                opts["slot_turns_enabled"] = True
                campaign["algorithm_id"] = "autoresearch-swarms"
            search_block["options"] = opts
    elif campaign.get("algorithm_id") == "gepa":
        from ..proposer_guidance import normalize_proposer_guidance

        search_block = campaign.get("search")
        if isinstance(search_block, dict):
            opts = (
                dict(search_block.get("options") or {})
                if isinstance(search_block.get("options"), Mapping)
                else {}
            )
            ov_opts = (
                plan.request.execution_override.controller_options
                if plan.request.execution_override is not None
                and plan.request.execution_override.controller_options is not None
                else None
            )
            if ov_opts is not None:
                for key in ("mode", "prompt_lever", "prompt_levers"):
                    if key in ov_opts and ov_opts[key] is not None:
                        opts[key] = ov_opts[key]
            pg_spec = normalize_proposer_guidance(
                getattr(plan, "proposer_guidance", None),
                allowed_levers=(
                    list(opts["prompt_levers"])
                    if isinstance(opts.get("prompt_levers"), Sequence)
                    and not isinstance(opts.get("prompt_levers"), (str, bytes))
                    and opts["prompt_levers"]
                    else ([str(opts["prompt_lever"])] if isinstance(opts.get("prompt_lever"), str) else None)
                ),
            )
            if pg_spec is not None:
                opts["proposer_guidance"] = pg_spec.to_dict()
            search_block["options"] = opts
    from ..launcher import algorithm_release_status

    request = getattr(plan, "request", None)
    if getattr(request, "experimental", False) and algorithm_release_status(
        str(campaign["algorithm_id"])
    ) == "experimental":
        # The plan passed release admission with the caller's opt-in; the daemon re-checks it.
        campaign["experimental"] = True
    return campaign
