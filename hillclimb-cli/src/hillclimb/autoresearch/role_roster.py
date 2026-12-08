"""User configuration for provider-independent autoresearch role routes (SYN-6328)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from ..provider_policy import FLEET_ROUTE_KEYS, require_approved

__all__ = [
    "CriticScope",
    "ModelTier",
    "OperatorRole",
    "RoleModelRoster",
    "RoleRosterError",
    "TierPreset",
]


class RoleRosterError(ValueError):
    """An invalid autoresearch role configuration."""


class OperatorRole(StrEnum):
    WORKER = "worker"
    CRITIC = "critic"
    CONSULT = "consult"
    GRINDER = "grinder"
    REPORTER = "reporter"
    JUDGE = "judge"


class ModelTier(StrEnum):
    FRONTIER = "frontier"
    SUB_FRONTIER = "sub-frontier"
    OPEN_WEIGHT = "open-weight"


class TierPreset(StrEnum):
    FRONTIER_LIGHT = "frontier-light"
    ALL_FRONTIER = "all-frontier"
    BUDGET = "budget"

    def tier_for(self, role: OperatorRole) -> ModelTier:
        if self is TierPreset.ALL_FRONTIER:
            return ModelTier.FRONTIER
        if self is TierPreset.BUDGET:
            if role in {OperatorRole.CRITIC, OperatorRole.CONSULT, OperatorRole.JUDGE}:
                return ModelTier.SUB_FRONTIER
            return ModelTier.OPEN_WEIGHT
        if role in {OperatorRole.CONSULT, OperatorRole.CRITIC}:
            return ModelTier.FRONTIER
        if role is OperatorRole.GRINDER:
            return ModelTier.OPEN_WEIGHT
        return ModelTier.SUB_FRONTIER


class CriticScope(StrEnum):
    SWARM = "swarm"
    MEMBER = "member"


@dataclass(frozen=True, slots=True)
class ModelRoute:
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class RoleModelRoster:
    """One project's tier preset and ordered routes, resolved by role at dispatch."""

    preset: TierPreset
    frontier: tuple[ModelRoute, ...]
    sub_frontier: tuple[ModelRoute, ...]
    open_weight: tuple[ModelRoute, ...]
    consult_calls_max: int
    critic_scope: CriticScope
    critic_enabled: bool
    quota_used_percent_limit: int
    # An unavailable subscription route starts a metered route only when this is set.
    metered_fallback: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "preset": self.preset.value,
            "frontier": _serialize_routes(self.frontier),
            "sub_frontier": _serialize_routes(self.sub_frontier),
            "open_weight": _serialize_routes(self.open_weight),
            "consult_calls_max": self.consult_calls_max,
            "critic_scope": self.critic_scope.value,
            "critic_enabled": self.critic_enabled,
            "quota_used_percent_limit": self.quota_used_percent_limit,
            "metered_fallback": self.metered_fallback,
        }

    def search_options(self, *, swarm: bool) -> dict[str, bool]:
        options = {
            "critic_review_required": self.critic_enabled,
            "consult_enabled": self.consult_calls_max > 0,
            "grinder_enabled": True,
        }
        if swarm:
            options["critic_per_member"] = self.critic_scope is CriticScope.MEMBER
            options["slot_turns_enabled"] = True
        return options

    def routes_for(self, role: OperatorRole) -> tuple[ModelRoute, ...]:
        tier = self.preset.tier_for(role)
        return {
            ModelTier.FRONTIER: self.frontier,
            ModelTier.SUB_FRONTIER: self.sub_frontier,
            ModelTier.OPEN_WEIGHT: self.open_weight,
        }[tier]

    @classmethod
    def from_mapping(cls, raw: object) -> RoleModelRoster:
        if not isinstance(raw, Mapping):
            raise RoleRosterError("autoresearch.role_models must be a table")
        unknown = raw.keys() - {
            "preset",
            "frontier",
            "sub_frontier",
            "open_weight",
            "consult_calls_max",
            "critic_scope",
            "critic_enabled",
            "quota_used_percent_limit",
            "metered_fallback",
        }
        if unknown:
            raise RoleRosterError(
                f"unknown autoresearch.role_models field {min(unknown, key=str)!r}"
            )
        try:
            preset = TierPreset(raw.get("preset", TierPreset.FRONTIER_LIGHT))
            critic_scope = CriticScope(raw.get("critic_scope", CriticScope.SWARM))
        except ValueError as error:
            raise RoleRosterError(
                f"invalid autoresearch.role_models preset or critic_scope: {error}"
            ) from error
        consult_calls_max = raw.get("consult_calls_max", 0)
        if type(consult_calls_max) is not int or not 0 <= consult_calls_max <= 10_000:
            raise RoleRosterError(
                "autoresearch.role_models.consult_calls_max must be an integer in 0..10000"
            )
        critic_enabled = raw.get("critic_enabled", True)
        if type(critic_enabled) is not bool:
            raise RoleRosterError(
                "autoresearch.role_models.critic_enabled must be a boolean"
            )
        quota_limit = raw.get("quota_used_percent_limit", 90)
        if type(quota_limit) is not int or not 1 <= quota_limit <= 100:
            raise RoleRosterError(
                "autoresearch.role_models.quota_used_percent_limit must be an integer in 1..100"
            )
        metered_fallback = raw.get("metered_fallback", False)
        if type(metered_fallback) is not bool:
            raise RoleRosterError(
                "autoresearch.role_models.metered_fallback must be a boolean"
            )
        roster = cls(
            preset=preset,
            frontier=_parse_routes(raw.get("frontier", []), "frontier"),
            sub_frontier=_parse_routes(raw.get("sub_frontier", []), "sub_frontier"),
            open_weight=_parse_routes(raw.get("open_weight", []), "open_weight"),
            consult_calls_max=consult_calls_max,
            critic_scope=critic_scope,
            critic_enabled=critic_enabled,
            quota_used_percent_limit=quota_limit,
            metered_fallback=metered_fallback,
        )
        for role in OperatorRole:
            if not roster.routes_for(role):
                raise RoleRosterError(
                    f"preset {preset} requires a {preset.tier_for(role)} route for {role}"
                )
        return roster


def _parse_routes(raw: object, field: str) -> tuple[ModelRoute, ...]:
    if not isinstance(raw, list) or len(raw) > 16:
        raise RoleRosterError(
            f"autoresearch.role_models.{field} must be an array of up to 16 routes"
        )
    routes: list[ModelRoute] = []
    for index, entry in enumerate(raw):
        location = f"autoresearch.role_models.{field}[{index}]"
        if not isinstance(entry, Mapping) or not (
            entry.keys() == {"provider", "model"}
        ):
            raise RoleRosterError(
                f"{location} must contain exactly provider and model"
            )
        provider, model = entry["provider"], entry["model"]
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (provider, model)
        ):
            raise RoleRosterError(
                f"{location} provider and model must be non-empty strings"
            )
        route = ModelRoute(provider=provider.strip(), model=model.strip())
        require_approved(route.provider, site=f"{location}.provider")
        if route.provider not in FLEET_ROUTE_KEYS:
            raise RoleRosterError(
                f"{location}.provider {route.provider!r} is a proposer alias; "
                f"use one of {', '.join(sorted(FLEET_ROUTE_KEYS))}"
            )
        if route in routes:
            raise RoleRosterError(f"{location} duplicates an earlier route")
        routes.append(route)
    return tuple(routes)


def _serialize_routes(routes: tuple[ModelRoute, ...]) -> list[dict[str, object]]:
    serialized: list[dict[str, object]] = []
    for route in routes:
        serialized.append({"provider": route.provider, "model": route.model})
    return serialized
