"""Select a stream Temper rule from declarative operator input."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .temper_rules import DerivedThresholdRule, PairedSeedRule, ScoreMeasurementRule

__all__ = ["rule_from_document"]

_RULES = {
    "paired_seed": PairedSeedRule,
    "score_measurement": ScoreMeasurementRule,
    "derived_threshold": DerivedThresholdRule,
}


def rule_from_document(
    document: Mapping[str, Any],
) -> PairedSeedRule | ScoreMeasurementRule | DerivedThresholdRule:
    fields = dict(document)
    name = fields.pop("mode", "paired_seed")
    if not isinstance(name, str) or name not in _RULES:
        raise ValueError(
            "Temper rule mode must be paired_seed, score_measurement or derived_threshold."
        )
    try:
        return _RULES[name](**fields)
    except TypeError as error:
        raise ValueError(f"Invalid Temper rule: {error}") from error
