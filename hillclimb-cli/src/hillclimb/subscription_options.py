"""Local configuration for eligible vendor CLI subscription routes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tomllib

__all__ = ["SubscriptionOptions", "read_subscription_options"]


@dataclass(frozen=True, slots=True)
class SubscriptionOptions:
    claude_commercial_terms_accepted: bool = False

    def __post_init__(self) -> None:
        if type(self.claude_commercial_terms_accepted) is not bool:
            raise ValueError("claude_commercial_terms_accepted must be a boolean")


def read_subscription_options(project: Path) -> SubscriptionOptions:
    path = project / ".hillclimb" / "providers.toml"
    try:
        with path.open("rb") as stream:
            if len(raw := stream.read(16_385)) > 16_384:
                raise ValueError("Provider configuration exceeds 16 KiB")
    except FileNotFoundError:
        return SubscriptionOptions()
    doc = tomllib.loads(raw.decode())
    if set(doc) != {"subscriptions"} or not isinstance(doc["subscriptions"], dict):
        raise ValueError("Provider configuration requires a [subscriptions] table")
    table = doc["subscriptions"]
    if "gemini_code_assist_project" in table:
        raise ValueError(
            "gemini_code_assist_project is retired: Gemini runs through the signed-in "
            "agy subscription; delete the key from .hillclimb/providers.toml"
        )
    if set(table) - {"claude_commercial_terms_accepted"}:
        raise ValueError("Unknown subscription configuration field")
    return SubscriptionOptions(**table)
