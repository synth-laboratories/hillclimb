"""Policy write-mask configuration and fail-closed patch validation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._common import (
    OptimizerConfigError,
    WriteMaskViolation,
    _reject_unknown_keys,
    _require_bool,
    _require_str_tuple,
)

if TYPE_CHECKING:
    from .schema import OptimizerConfig


@dataclass(frozen=True, slots=True)
class WriteMaskConfig:
    mutable_levers: tuple[str, ...] = ()
    locked_levers: tuple[str, ...] = ()
    restrict_to_mutable: bool = True
    allow_harness: bool = False
    harness_fields: tuple[str, ...] = ()
    allow_environment: bool = False
    allow_model_route: bool = False
    allow_weights: bool = False

    def with_mipro_demonstrations(self) -> WriteMaskConfig:
        """Allow MIPRO's derived demonstration fields for mutable prompt modules."""
        if not self.restrict_to_mutable:
            return self
        demo_fields = (
            f"{lever}.demonstrations" for lever in self.mutable_levers
            if lever not in self.locked_levers
            and not lever.endswith(".demonstrations")
            and f"{lever}.demonstrations" not in self.locked_levers
        )
        return replace(self, mutable_levers=tuple(dict.fromkeys((*self.mutable_levers, *demo_fields))))

    def validate_patch(self, patch: object) -> Mapping[str, str]:
        """Fail closed if a patch touches any locked, undeclared, or disallowed lever."""
        if not isinstance(patch, Mapping) or not patch:
            raise WriteMaskViolation("patch must be a non-empty mapping")

        kind = "prompt_patch"
        fields_obj: object = patch
        if "kind" in patch or "patch" in patch:
            if set(patch) - {"kind", "patch"}:
                raise WriteMaskViolation("intervention envelope may only contain `kind` and `patch`")
            raw_kind = patch.get("kind")
            if not isinstance(raw_kind, str) or not raw_kind.strip():
                raise WriteMaskViolation("intervention envelope requires a string `kind`")
            kind = raw_kind
            fields_obj = patch.get("patch")

        if kind in {"harness_patch", "source_edit"} and not self.allow_harness:
            raise WriteMaskViolation(f"write_mask forbids {kind}")
        if kind == "environment_patch" and not self.allow_environment:
            raise WriteMaskViolation("write_mask forbids environment patches")
        if kind == "model_route_patch" and not self.allow_model_route:
            raise WriteMaskViolation("write_mask forbids model_route patches")
        if kind in {"sft", "fbc", "opsd", "rlvr", "weights"} and not self.allow_weights:
            raise WriteMaskViolation(f"write_mask forbids {kind} updates")
        if kind not in {
            "prompt_patch",
            "harness_patch",
            "source_edit",
            "environment_patch",
            "model_route_patch",
            "sft",
            "fbc",
            "opsd",
            "rlvr",
            "weights",
        }:
            raise WriteMaskViolation(f"unknown intervention kind: {kind!r}")

        if not isinstance(fields_obj, Mapping) or not fields_obj:
            raise WriteMaskViolation("patch payload must be a non-empty mapping of lever -> value")

        locked = set(self.locked_levers)
        mutable = set(self.mutable_levers)
        harness_allowed = set(self.harness_fields)
        is_harness_kind = kind in {"harness_patch", "source_edit"}
        validated: dict[str, str] = {}
        for key, value in fields_obj.items():
            if not isinstance(key, str) or not key.strip():
                raise WriteMaskViolation("patch lever key must be a non-empty string")
            if key in locked:
                raise WriteMaskViolation(f"lever {key!r} is locked by [policy.write_mask]")
            if is_harness_kind:
                if harness_allowed and key not in harness_allowed:
                    raise WriteMaskViolation(
                        f"harness field {key!r} is not in harness_fields={sorted(harness_allowed)!r}"
                    )
            else:
                if self.restrict_to_mutable and key not in mutable:
                    raise WriteMaskViolation(
                        f"lever {key!r} is not in mutable_levers={sorted(mutable)!r}"
                    )
                if not self.restrict_to_mutable and not mutable and not locked:
                    raise WriteMaskViolation("no mutable levers declared in [policy.write_mask]")
            if not isinstance(value, str):
                raise WriteMaskViolation(f"patch value for lever {key!r} must be a string")
            validated[key] = value
        return validated

    def to_rust_write_mask(self) -> dict[str, object]:
        return {
            "prompts": bool(self.mutable_levers) or not self.restrict_to_mutable,
            "prompt_fields": list(self.mutable_levers) if self.restrict_to_mutable else None,
            "harness": self.allow_harness,
            "harness_fields": list(self.harness_fields) if self.harness_fields else None,
            "environment": self.allow_environment,
            "environment_fields": None,
            "model_route": self.allow_model_route,
            "weights": self.allow_weights,
        }


def validate_patch(
    mask_or_config: WriteMaskConfig | OptimizerConfig, patch: object
) -> Mapping[str, str]:
    mask = (
        mask_or_config
        if isinstance(mask_or_config, WriteMaskConfig)
        else mask_or_config.policy.write_mask
    )
    return mask.validate_patch(patch)


def _parse_write_mask(raw: Mapping[str, object]) -> WriteMaskConfig:
    _reject_unknown_keys(
        raw,
        frozenset(
            {
                "mutable_levers",
                "locked_levers",
                "allow_harness",
                "harness_fields",
                "allow_environment",
                "allow_model_route",
                "allow_weights",
            }
        ),
        "policy.write_mask",
    )
    has_mutable = "mutable_levers" in raw
    mutable = _require_str_tuple(raw.get("mutable_levers", ()), "policy.write_mask.mutable_levers")
    locked = _require_str_tuple(raw.get("locked_levers", ()), "policy.write_mask.locked_levers")
    harness_fields = _require_str_tuple(
        raw.get("harness_fields", ()), "policy.write_mask.harness_fields"
    )
    overlap = set(mutable) & set(locked)
    if overlap:
        raise OptimizerConfigError(
            f"[policy.write_mask] mutable_levers and locked_levers overlap: {sorted(overlap)}"
        )
    harness_overlap = set(harness_fields) & set(locked)
    if harness_overlap:
        raise OptimizerConfigError(
            f"[policy.write_mask] harness_fields and locked_levers overlap: {sorted(harness_overlap)}"
        )
    flags: dict[str, bool] = {}
    for flag in ("allow_harness", "allow_environment", "allow_model_route", "allow_weights"):
        default_flag = bool(harness_fields) if flag == "allow_harness" else False
        flags[flag] = _require_bool(raw.get(flag, default_flag), f"policy.write_mask.{flag}")
    if harness_fields and not flags["allow_harness"]:
        raise OptimizerConfigError(
            "[policy.write_mask] harness_fields cannot be set when allow_harness is false"
        )
    restrict_to_mutable = has_mutable or not bool(locked)
    return WriteMaskConfig(
        mutable_levers=mutable,
        locked_levers=locked,
        restrict_to_mutable=restrict_to_mutable,
        harness_fields=harness_fields,
        **flags,
    )
