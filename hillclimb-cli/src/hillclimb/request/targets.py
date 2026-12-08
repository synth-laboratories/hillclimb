"""Declarative target specifications (`CallbackTarget`, `WorkspaceTarget`, `TargetSpec`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Optional

from .enums import TargetKind
from ..target_identity import TargetPins
from .errors import RequestRefusalError

__all__ = [
    "CallbackTarget",
    "TargetSpec",
    "WorkspaceTarget",
    "normalize_target_spec",
]


@dataclass(frozen=True, slots=True)
class CallbackTarget:
    """In-process Python callable target specification."""

    evaluate: Optional[Callable[..., object]] = None
    seed_policy: Optional[Mapping[str, object]] = None
    train: Optional[Sequence[object]] = None
    validation: Optional[Sequence[object]] = None
    heldout: Optional[Sequence[object]] = None
    name: str = "callback"


@dataclass(frozen=True, slots=True)
class WorkspaceTarget:
    """Local source/workspace optimization target specification."""

    workspace: Path | str
    suite: Optional[str] = None
    timeout_seconds: int = 120
    seed_policy: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        if not str(self.workspace).strip():
            raise RequestRefusalError(
                "WorkspaceTarget.workspace must be non-empty",
                field="affordances.target.workspace",
            )
        if type(self.timeout_seconds) is not int or self.timeout_seconds <= 0:
            raise RequestRefusalError(
                "WorkspaceTarget.timeout_seconds must be > 0",
                field="affordances.target.timeout_seconds",
            )


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Serializable normalized target descriptor across TOML, JSON, HTTP, and SDK."""

    kind: TargetKind
    workspace: Optional[str] = None
    base_url: Optional[str] = None
    namespace: Optional[str] = None
    harness: Optional[str] = None
    provider: Optional[str] = None
    timeout_seconds: Optional[int] = None
    suite: Optional[str] = None
    tasks: Optional[Mapping[str, Mapping[str, object]]] = None
    seed_policy: Optional[Mapping[str, object]] = None
    seed_harness: Optional[Mapping[str, str]] = None
    pins: Optional[TargetPins] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", TargetKind(self.kind))
        if self.pins is not None and self.kind not in (TargetKind.HARBOR, TargetKind.CONTAINER):
            raise RequestRefusalError(
                "affordances.target.pins requires a harbor or container target",
                code="invalid_target_spec",
                field="affordances.target.pins",
            )
        if self.seed_harness is not None:
            if self.kind is not TargetKind.CONTAINER or not isinstance(self.seed_harness, Mapping):
                raise RequestRefusalError(
                    "affordances.target.seed_harness requires a container target and a map of file contents",
                    field="affordances.target.seed_harness",
                )
            for path, content in self.seed_harness.items():
                if (
                    not isinstance(path, str) or not isinstance(content, str)
                    or any(c in path for c in ("\x00", "\\", ":"))
                    or any(part in ("", ".", "..") for part in path.split("/"))
                    or not path.strip() or path.startswith("~")
                ):
                    raise RequestRefusalError(
                        "affordances.target.seed_harness requires relative file paths and string contents",
                        field="affordances.target.seed_harness",
                    )
            object.__setattr__(self, "seed_harness", MappingProxyType(dict(self.seed_harness)))
        if self.kind is TargetKind.CONTAINER and not (
            self.base_url and self.base_url.startswith(("http://", "https://"))
        ):
            raise RequestRefusalError(
                "affordances.target.base_url must be an HTTP(S) URL when kind='container'",
                code="invalid_target_spec",
                field="affordances.target.base_url",
            )
        if self.kind in (TargetKind.HARBOR, TargetKind.WORKSPACE) and not (
            self.workspace or self.suite
        ):
            raise RequestRefusalError(
                f"affordances.target requires 'workspace' or 'suite' when kind={self.kind.value!r}",
                code="invalid_target_spec",
                field="affordances.target.workspace",
            )


def normalize_target_spec(target: object) -> TargetSpec:
    """Convert any supported SDK or declarative target object into a ``TargetSpec``."""
    if isinstance(target, TargetSpec):
        return target
    if isinstance(target, CallbackTarget):
        return TargetSpec(
            kind=TargetKind.CALLBACK,
            suite=target.name,
            seed_policy=dict(target.seed_policy) if target.seed_policy else None,
        )
    if isinstance(target, WorkspaceTarget):
        return TargetSpec(
            kind=TargetKind.WORKSPACE,
            workspace=str(target.workspace),
            suite=target.suite,
            timeout_seconds=target.timeout_seconds,
            seed_policy=dict(target.seed_policy) if target.seed_policy else None,
        )
    cls_name = type(target).__name__
    if cls_name == "ContainerTarget" and hasattr(target, "base_url"):
        return TargetSpec(
            kind=TargetKind.CONTAINER,
            seed_harness=getattr(target, "seed_harness", None),
            base_url=str(getattr(target, "base_url")),
            namespace=str(getattr(target, "namespace", "default")),
            harness=str(getattr(target, "harness", "prompt_program")),
            provider=str(getattr(target, "provider", "default")),
            timeout_seconds=int(getattr(target, "timeout_seconds", 30)),
            tasks=dict(getattr(target, "tasks", {})) or None,
            seed_policy=dict(getattr(target, "seed_policy"))
            if getattr(target, "seed_policy", None)
            else None,
            pins=getattr(target, "pins", None),
        )
    if cls_name == "HarborTarget" and hasattr(target, "workspace"):
        return TargetSpec(
            kind=TargetKind.HARBOR,
            workspace=str(getattr(target, "workspace")),
            timeout_seconds=int(getattr(target, "timeout_seconds", 120)),
            tasks=dict(getattr(target, "tasks", {})) or None,
            pins=getattr(target, "pins", None),
        )
    raise RequestRefusalError(
        f"Unsupported target type {type(target).__name__}; expected TargetSpec, CallbackTarget, "
        "WorkspaceTarget, ContainerTarget, or HarborTarget",
        code="invalid_target_type",
        field="affordances.target",
    )
