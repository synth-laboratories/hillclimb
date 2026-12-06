"""Local attribution and rendering for Pi's context inspection command."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ContextItem:
    category: str
    label: str
    tokens: int


@dataclass(frozen=True, slots=True)
class ContextBreakdown:
    items: tuple[ContextItem, ...]
    provider_history: bool = False

    @property
    def tokens(self) -> int:
        return sum(item.tokens for item in self.items)

    def render(
        self,
        *,
        model: str,
        window: int | None,
        last_request: bool,
        input_tokens: int | None,
        expanded: bool,
    ) -> str:
        totals: Counter[str] = Counter()
        for item in self.items:
            totals[item.category] += item.tokens
        local_tokens = sum(totals.values())
        origin = "Last request" if last_request else "Current context"
        if input_tokens is not None:
            usage = f"{input_tokens:,} input tokens (provider-reported)"
        else:
            scope = "local " if self.provider_history else ""
            usage = f"~{local_tokens:,} {scope}input tokens (estimated)"
        lines = [f"{model} · {origin}", usage]

        occupied = input_tokens
        if occupied is None and not self.provider_history:
            occupied = local_tokens
        if window is None:
            lines.append("Context window unknown")
        elif occupied is None:
            lines.append(f"{window:,} token window · remaining unknown")
        else:
            fraction = occupied / window
            filled = min(16, round(fraction * 16))
            bar = "█" * filled + "░" * (16 - filled)
            estimate = "~" if input_tokens is None else ""
            lines.append(
                f"{bar}  {estimate}{fraction:.1%} of {window:,} · "
                f"{estimate}{max(0, window - occupied):,} remaining"
            )

        lines.append("\nLocal breakdown (estimated at 4 UTF-8 bytes per token)")
        for category, tokens in totals.most_common():
            lines.append(f"  {category:<22} ~{tokens:>8,}")
        if self.provider_history:
            lines.append("  Provider history       unavailable by item")
        if expanded:
            lines.append("\nItems by estimated tokens")
            for item in sorted(self.items, key=lambda entry: -entry.tokens):
                lines.append(f"  ~{item.tokens:>8,}  {item.category} · {item.label}")
        return "\n".join(lines)


def measure_context(
    *,
    instructions: str,
    summary: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    provider_history: bool = False,
    response_tool_names: Mapping[str, str] | None = None,
) -> ContextBreakdown:
    """Estimate the local request parts and retain only labels and sizes."""
    items: list[ContextItem] = []

    def add(category: str, label: str, value: Any) -> None:
        encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        items.append(ContextItem(category, label, (len(encoded) + 3) // 4))

    add("System instructions", "system prompt", instructions)
    for tool in tools:
        schema = tool.get("function", tool)
        add("MCP tool definitions", str(schema["name"]), tool)
    for message in summary:
        add("Compacted summary", "conversation summary", message)
    for index, message in enumerate(messages, start=1):
        role = message.get("role")
        if role == "tool" or message.get("type") == "function_call_output":
            name = message.get("name") or (response_tool_names or {}).get(
                message.get("call_id")
            )
            category = "Skill results" if name == "read_skill" else "Tool results"
            add(category, f"{name or 'tool result'} #{index}", message)
        else:
            label = role if role in ("user", "assistant", "system") else "message"
            content = message.get("content")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") in ("input_image", "image_url"):
                        # Estimate image tokens by content type, independent of base64 length.
                        items.append(ContextItem("Images", f"image in {label} #{index}", 4096))
                    else:
                        text_parts.append(part)
                add("Messages", f"{label} #{index}", {**message, "content": text_parts})
            else:
                add("Messages", f"{label} #{index}", message)
    return ContextBreakdown(tuple(items), provider_history)
