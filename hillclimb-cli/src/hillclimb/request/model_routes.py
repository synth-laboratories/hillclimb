"""Pinned proposer, executor, and verifier model routes for AR runs (SYN-6472).

A run has three model routes that a comparison must keep apart:

    proposer   the worker roster that writes candidates (explorer/author/synthesizer)
    executor   the model a candidate policy runs on when it is evaluated
    verifier   the judge that scores or reviews candidates

The request may pin the executor and verifier explicitly
(`execution_override.executor_route` / `.verifier_route`, each `{provider, model}`) and
may require them to be separate (`execution_override.require_separate_verifier`).
`route_changes` labels which of the three differs between two runs, so a proposer
change is never mistaken for an executor change.

The executor route is recorded only (owner ruling, Dec 7): it is digest-covered, written
to the receipt and checked for separation, but never passed to a target. A target's own
configuration decides what a candidate policy runs on.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Optional

from ..provider_policy import APPROVED_PROVIDERS, ProviderNotApproved, require_approved
from .errors import RequestRefusalError

__all__ = [
    "MODEL_ROUTES_SCHEMA",
    "ModelRoute",
    "ModelRouteSpec",
    "ReceiptRoutesMissing",
    "RouteChanges",
    "RouteRole",
    "RunModelRoutes",
    "model_route_from_id",
    "require_separation",
    "route_changes",
    "route_changes_from_receipts",
]

MODEL_ROUTES_SCHEMA = "synth.run.model-routes.v1"


class RouteRole(StrEnum):
    PROPOSER = "proposer"
    EXECUTOR = "executor"
    VERIFIER = "verifier"


@dataclass(frozen=True, slots=True)
class ModelRouteSpec:
    """A caller-pinned `{provider, model}` route; the provider must be approved."""

    provider: str
    model: str

    def validate(self, *, field: str) -> None:
        for name, value in (("provider", self.provider), ("model", self.model)):
            if not isinstance(value, str) or not value.strip():
                raise RequestRefusalError(
                    f"{field}.{name} must be a non-empty string",
                    code="invalid_field",
                    field=f"{field}.{name}",
                )
        try:
            require_approved(self.provider, site=f"{field}.provider")
        except ProviderNotApproved as refusal:
            raise RequestRefusalError(
                str(refusal), code=refusal.code, field=f"{field}.provider"
            ) from refusal

    def resolve(self) -> ModelRoute:
        return ModelRoute(provider=self.provider, model=self.model)


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """A resolved route. `provider` is None when a bare model id names no provider."""

    provider: Optional[str]
    model: str

    @property
    def route_id(self) -> str:
        return f"{self.provider}/{self.model}" if self.provider else self.model

    @property
    def family(self) -> Optional[str]:
        return APPROVED_PROVIDERS.get(self.provider) if self.provider else None

    def same_endpoint(self, other: ModelRoute) -> bool:
        """True when both routes reach one model, including through provider aliases."""
        if self.model != other.model:
            return False
        if self.family is not None and other.family is not None:
            return self.family == other.family
        return self.provider == other.provider

    def to_dict(self) -> dict[str, object]:
        return {"provider": self.provider, "model": self.model, "route_id": self.route_id}


def model_route_from_id(model_id: str, *, catalog_provider: Optional[str] = None) -> ModelRoute:
    """Split a planner model id (`provider/model`) into a route.

    `catalog_provider` (the catalog's provider for this id) wins when given, so ids like
    `openrouter/deepseek/x` keep the whole tail as the model.
    """
    if catalog_provider and model_id.startswith(f"{catalog_provider}/"):
        return ModelRoute(provider=catalog_provider, model=model_id[len(catalog_provider) + 1 :])
    head, sep, tail = model_id.partition("/")
    if sep and head and tail:
        return ModelRoute(provider=head, model=tail)
    return ModelRoute(provider=catalog_provider, model=model_id)


@dataclass(frozen=True, slots=True)
class RunModelRoutes:
    """The proposer roster, executor, and verifier routes one run is pinned to."""

    proposer: tuple[ModelRoute, ...]
    reasoning_effort: str
    executor: Optional[ModelRoute]
    verifier: ModelRoute
    separation_required: bool
    executor_pinned: bool
    verifier_pinned: bool

    @property
    def is_request_pinned(self) -> bool:
        return self.executor_pinned or self.verifier_pinned or self.separation_required

    def route_id_for(self, role: RouteRole) -> Optional[str]:
        if role is RouteRole.EXECUTOR:
            return self.executor.route_id if self.executor is not None else None
        if role is RouteRole.VERIFIER:
            return self.verifier.route_id
        return None

    def identity(self, role: RouteRole) -> object:
        """The comparable identity of one role's route."""
        if role is RouteRole.PROPOSER:
            return (tuple(r.route_id for r in self.proposer), self.reasoning_effort)
        if role is RouteRole.EXECUTOR:
            return self.executor.route_id if self.executor is not None else None
        return self.verifier.route_id

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": MODEL_ROUTES_SCHEMA,
            "proposer": {
                "routes": [r.to_dict() for r in self.proposer],
                "reasoning_effort": self.reasoning_effort,
            },
            "executor": (
                {**self.executor.to_dict(), "pinned": self.executor_pinned}
                if self.executor is not None
                # Unpinned: the target's own policy configuration decides.
                else {"route_id": None, "pinned": False, "source": "target"}
            ),
            "verifier": {**self.verifier.to_dict(), "pinned": self.verifier_pinned},
            "separation_required": self.separation_required,
        }


def require_separation(routes: RunModelRoutes) -> None:
    """Refuse a run whose verifier could grade its own executor's work."""
    if not routes.separation_required:
        return
    if routes.executor is None:
        raise RequestRefusalError(
            "execution_override.require_separate_verifier needs a pinned "
            "execution_override.executor_route to check against",
            code="executor_route_unpinned",
            field="execution_override.executor_route",
        )
    if routes.verifier.same_endpoint(routes.executor):
        raise RequestRefusalError(
            f"verifier route {routes.verifier.route_id!r} is the executor route "
            f"{routes.executor.route_id!r}; this request requires separate routes",
            code="verifier_route_not_separate",
            field="execution_override.verifier_route",
        )


@dataclass(frozen=True, slots=True)
class RouteChanges:
    """Which route roles differ between a baseline run and a comparison run."""

    changed: tuple[RouteRole, ...]
    baseline: Mapping[str, object]
    comparison: Mapping[str, object]

    @property
    def label(self) -> str:
        return "+".join(role.value for role in self.changed) if self.changed else "unchanged"

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "changed": [role.value for role in self.changed],
            "baseline": dict(self.baseline),
            "comparison": dict(self.comparison),
        }


def route_changes(baseline: RunModelRoutes, comparison: RunModelRoutes) -> RouteChanges:
    changed = tuple(
        role for role in RouteRole if baseline.identity(role) != comparison.identity(role)
    )
    return RouteChanges(
        changed=changed,
        baseline={role.value: baseline.identity(role) for role in changed},
        comparison={role.value: comparison.identity(role) for role in changed},
    )


class ReceiptRoutesMissing(ValueError):
    code = "receipt_model_routes_missing"


def _receipt_identity(doc: Mapping[str, object], role: RouteRole, *, which: str) -> object:
    routes = doc.get("model_routes")
    if not isinstance(routes, Mapping) or not isinstance(routes.get(role.value), Mapping):
        raise ReceiptRoutesMissing(
            f"receipt_model_routes_missing: {which} receipt has no model_routes.{role.value}"
        )
    entry = routes[role.value]
    assert isinstance(entry, Mapping)
    if role is RouteRole.PROPOSER:
        raw_routes = entry.get("routes")
        ids: Sequence[object] = raw_routes if isinstance(raw_routes, list) else ()
        return (
            tuple(r.get("route_id") for r in ids if isinstance(r, Mapping)),
            entry.get("reasoning_effort"),
        )
    return entry.get("route_id")


def route_changes_from_receipts(
    baseline: Mapping[str, object], comparison: Mapping[str, object]
) -> RouteChanges:
    """`route_changes` over two `receipt.json` documents."""
    base_ids = {r: _receipt_identity(baseline, r, which="baseline") for r in RouteRole}
    comp_ids = {r: _receipt_identity(comparison, r, which="comparison") for r in RouteRole}
    changed = tuple(role for role in RouteRole if base_ids[role] != comp_ids[role])
    return RouteChanges(
        changed=changed,
        baseline={role.value: base_ids[role] for role in changed},
        comparison={role.value: comp_ids[role] for role in changed},
    )
