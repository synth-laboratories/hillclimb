"""Pinned model candidates for deterministic, zero-cost admission planning.

Provider catalogs are checked separately from planning. The date and upstream
sources of the bundled snapshot are recorded here. Deployment-specific routing
can provide an explicit candidate catalog to the planner.
"""

from __future__ import annotations

from dataclasses import dataclass

from .pillars import Domicile

__all__ = [
    "CATALOG_CHECKED_ON",
    "CATALOG_SOURCES",
    "DEFAULT_MODEL_CATALOG",
    "ModelCandidate",
]

CATALOG_CHECKED_ON = "2026-12-05"
CATALOG_SOURCES = {
    "anthropic": "https://platform.claude.com/docs/en/models/overview",
    "google": "https://aistudio.google.com/docs/models",
    "morph": "https://www.morphllm.com/api/models/json",
    "openai": "https://developers.openai.com/api/docs/models",
    "openrouter": "https://openrouter.ai/api/v1/models",
}


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    """Catalog entry used by ``RunPlanner`` to intersect routing, domicile, and role tiers."""

    model_id: str
    provider: str
    domicile: Domicile
    tier: str  # "fast" | "balanced" | "strong"
    relative_cost: float


# This is a planner policy snapshot. Tier and relative_cost are ranking inputs,
# not a bill or a provider quality guarantee.
DEFAULT_MODEL_CATALOG: tuple[ModelCandidate, ...] = (
    ModelCandidate(
        "morph/morph-dsv41flash-1017", "morph", Domicile.US_ONLY, "fast", 0.12
    ),
    ModelCandidate("morph/morph-kimik31", "morph", Domicile.US_ONLY, "balanced", 2.50),
    ModelCandidate("morph/morph-ergo", "morph", Domicile.US_ONLY, "strong", 1.00),
    ModelCandidate(
        "anthropic/claude-haiku-5-5", "anthropic", Domicile.US_ONLY, "fast", 0.10
    ),
    ModelCandidate(
        "anthropic/claude-sonnet-5-5", "anthropic", Domicile.US_ONLY, "balanced", 2.00
    ),
    ModelCandidate(
        "anthropic/claude-opus-5-5", "anthropic", Domicile.US_ONLY, "strong", 4.00
    ),
    ModelCandidate(
        "google/gemini-3.5-flash-lite", "google", Domicile.US_ONLY, "fast", 0.25
    ),
    ModelCandidate(
        "google/gemini-3.8-flash", "google", Domicile.US_ONLY, "strong", 1.50
    ),
    ModelCandidate(
        "openrouter/deepseek/deepseek-v4.1-flash-1017",
        "openrouter",
        Domicile.UNRESTRICTED,
        "balanced",
        0.02,
    ),
    ModelCandidate(
        "openrouter/qwen/qwen4-35b-a3b",
        "openrouter",
        Domicile.UNRESTRICTED,
        "fast",
        0.06,
    ),
    ModelCandidate("openai/gpt-6-luna", "openai", Domicile.US_ONLY, "fast", 0.10),
    ModelCandidate("openai/gpt-6.2-sol", "openai", Domicile.US_ONLY, "balanced", 2.00),
    ModelCandidate("openai/gpt-6.2-astra", "openai", Domicile.US_ONLY, "strong", 8.00),
    ModelCandidate("synth/inkling-2-mini", "synth", Domicile.US_ONLY, "balanced", 0.25),
    ModelCandidate(
        "synth/inkling-2-mini-dedicated", "synth", Domicile.US_ONLY, "strong", 0.50
    ),
    ModelCandidate("shoal/inkling-2-mini", "shoal", Domicile.US_ONLY, "balanced", 0.25),
    ModelCandidate(
        "shoal/inkling-2-mini-dedicated", "shoal", Domicile.US_ONLY, "strong", 0.50
    ),
)
