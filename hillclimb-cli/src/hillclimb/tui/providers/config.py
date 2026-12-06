"""Persistent `~/.hillclimb/synth.toml` configuration for TUI LLM providers.

Manages provider defaults (`default_provider`, per-provider `default_model`,
`default_effort`, and optional `base_url`) using stdlib `tomllib` and atomic writes.
Never stores API keys or secret material.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import tomllib

from ...autoresearch.pricing import validate_allowed_model
from .base import hillclimb_home, validate_base_url, validate_effort

__all__ = [
    "DEFAULT_PROVIDER_NAME",
    "ProviderConfigEntry",
    "SynthTuiConfig",
    "ensure_synth_config",
    "get_synth_config_path",
    "load_synth_config",
    "save_synth_config",
]

DEFAULT_PROVIDER_NAME = "synth"

_PROVIDER_ALIASES: Mapping[str, str] = {
    "synth": "synth",
    "shoal": "synth",
    "morph": "morph",
    "reflection": "reflection",
    "openrouter": "reflection",
    "codex": "codex",
    "openai": "codex",
    "chatgpt": "codex",
}

_PROVIDER_ORDER: tuple[str, ...] = ("synth", "morph", "reflection", "codex")
_ALLOWED_TOP_KEYS = frozenset({"default_provider", "providers", "approval"})
_ALLOWED_ENTRY_KEYS = frozenset({"default_model", "default_effort", "base_url", "context_window", "compact_at_percent"})


@dataclass(frozen=True, slots=True)
class ProviderConfigEntry:
    """Per-provider TUI defaults stored under `[providers.<name>]` in `synth.toml`."""

    default_model: str
    default_effort: str
    base_url: str | None = None
    context_window: int | None = None
    compact_at_percent: int = 80

    def __post_init__(self) -> None:
        if self.context_window is not None and (type(self.context_window) is not int or self.context_window < 1):
            raise ValueError("context_window must be a positive integer")
        if type(self.compact_at_percent) is not int or not 1 <= self.compact_at_percent <= 99:
            raise ValueError("compact_at_percent must be an integer from 1 to 99")
        if not isinstance(self.default_model, str) or not self.default_model.strip():
            raise ValueError(
                "ProviderConfigEntry.default_model must be a non-empty string"
            )
        cleaned_model = validate_allowed_model(self.default_model)
        object.__setattr__(self, "default_model", cleaned_model)
        object.__setattr__(self, "default_effort", validate_effort(self.default_effort))
        if self.base_url is not None:
            object.__setattr__(
                self,
                "base_url",
                validate_base_url(self.base_url, field_name="base_url"),
            )


_DEFAULT_ENTRIES: Mapping[str, ProviderConfigEntry] = MappingProxyType(
    {
        "synth": ProviderConfigEntry(
            default_model="synth/inkling-2-mini",
            default_effort="xhigh",
        ),
        "morph": ProviderConfigEntry(
            default_model="morph/morph-dsv41flash",
            default_effort="high",
        ),
        "reflection": ProviderConfigEntry(
            default_model="reflection/beam-1.0",
            default_effort="max",
        ),
        "codex": ProviderConfigEntry(
            default_model="codex/gpt-6.1-terra",
            default_effort="low",
        ),
    }
)


def _canonical_provider_name(raw_name: str, *, context: str) -> str:
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError(f"{context} must be a non-empty provider name")
    canonical = _PROVIDER_ALIASES.get(raw_name.strip().lower())
    if canonical is None:
        allowed = ", ".join(_PROVIDER_ORDER)
        raise ValueError(
            f"Unknown provider {raw_name!r} in {context}; expected one of: {allowed}"
        )
    return canonical


@dataclass(frozen=True, slots=True)
class SynthTuiConfig:
    """Typed representation of `~/.hillclimb/synth.toml`."""

    default_provider: str = DEFAULT_PROVIDER_NAME
    providers: Mapping[str, ProviderConfigEntry] = field(
        default_factory=lambda: _DEFAULT_ENTRIES
    )
    approval: str | None = None

    def __post_init__(self) -> None:
        if self.approval not in (None, "writes", "always", "never"):
            raise ValueError("approval must be writes, always, or never")
        canonical_default = _canonical_provider_name(
            self.default_provider, context="default_provider"
        )
        if not isinstance(self.providers, Mapping):
            raise TypeError("SynthTuiConfig.providers must be a mapping")
        merged: dict[str, ProviderConfigEntry] = dict(_DEFAULT_ENTRIES)
        seen_canonical: set[str] = set()
        for raw_name, entry in self.providers.items():
            canonical = _canonical_provider_name(raw_name, context="providers")
            if canonical in seen_canonical:
                raise ValueError(
                    f"Duplicate provider entry for {canonical!r} in synth.toml"
                )
            if not isinstance(entry, ProviderConfigEntry):
                raise TypeError(
                    f"Provider entry for {canonical!r} must be a ProviderConfigEntry"
                )
            seen_canonical.add(canonical)
            merged[canonical] = entry
        ordered = {name: merged[name] for name in _PROVIDER_ORDER}
        object.__setattr__(self, "default_provider", canonical_default)
        object.__setattr__(self, "providers", MappingProxyType(ordered))

    @classmethod
    def default(cls) -> SynthTuiConfig:
        """Return the built-in default `SynthTuiConfig`."""
        return cls()


def get_synth_config_path() -> Path:
    """Return `~/.hillclimb/synth.toml` (honoring `HILLCLIMB_HOME` when set)."""
    return hillclimb_home() / "synth.toml"


def _parse_provider_entry(
    provider_name: str, raw_section: object
) -> ProviderConfigEntry:
    if not isinstance(raw_section, Mapping):
        raise TypeError(f"[providers.{provider_name}] in synth.toml must be a table")
    if "api_key" in raw_section:
        raise ValueError(
            f"Do not store api_key in synth.toml ([providers.{provider_name}]); "
            "use /providers auth or environment variables"
        )
    unknown = set(raw_section.keys()) - _ALLOWED_ENTRY_KEYS
    if unknown:
        keys = ", ".join(sorted(str(k) for k in unknown))
        raise ValueError(f"Unknown keys in [providers.{provider_name}]: {keys}")

    base = _DEFAULT_ENTRIES[provider_name]
    raw_model = raw_section.get("default_model", base.default_model)
    raw_effort = raw_section.get("default_effort", base.default_effort)
    raw_url = raw_section.get("base_url", base.base_url)

    if not isinstance(raw_model, str):
        raise TypeError(f"[providers.{provider_name}].default_model must be a string")
    if not isinstance(raw_effort, str):
        raise TypeError(f"[providers.{provider_name}].default_effort must be a string")
    if raw_url is not None and not isinstance(raw_url, str):
        raise TypeError(f"[providers.{provider_name}].base_url must be a string")

    return ProviderConfigEntry(
        default_model=raw_model,
        default_effort=raw_effort,
        base_url=raw_url,
        context_window=raw_section.get("context_window"),
        compact_at_percent=raw_section.get("compact_at_percent", base.compact_at_percent),
    )


def _parse_synth_toml(text: str, *, source: Path) -> SynthTuiConfig:
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in {source}: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise TypeError(f"Expected TOML table in {source}")

    unknown_top = set(doc.keys()) - _ALLOWED_TOP_KEYS
    if unknown_top:
        keys = ", ".join(sorted(str(k) for k in unknown_top))
        raise ValueError(f"Unknown top-level keys in {source}: {keys}")

    raw_default = doc.get("default_provider", DEFAULT_PROVIDER_NAME)
    if not isinstance(raw_default, str):
        raise TypeError(f"default_provider in {source} must be a string")

    raw_providers = doc.get("providers", {})
    if not isinstance(raw_providers, Mapping):
        raise TypeError(f"[providers] in {source} must be a table")

    parsed_entries: dict[str, ProviderConfigEntry] = {}
    for raw_name, raw_section in raw_providers.items():
        if not isinstance(raw_name, str):
            raise TypeError(f"Provider section key in {source} must be a string")
        canonical = _canonical_provider_name(raw_name, context=f"{source} [providers]")
        if canonical in parsed_entries:
            raise ValueError(
                f"Duplicate provider section for {canonical!r} in {source}"
            )
        parsed_entries[canonical] = _parse_provider_entry(canonical, raw_section)

    return SynthTuiConfig(
        default_provider=raw_default, providers=parsed_entries, approval=doc.get("approval"),
    )


def render_synth_config_toml(cfg: SynthTuiConfig) -> str:
    """Render a `SynthTuiConfig` to validated TOML text."""
    lines: list[str] = [
        "# Hillclimb TUI provider configuration (no secrets; store keys via /providers auth).",
        f"default_provider = {json.dumps(cfg.default_provider)}",
    ]
    if cfg.approval is not None:
        lines.append(f"approval = {json.dumps(cfg.approval)}")
    for name in _PROVIDER_ORDER:
        entry = cfg.providers[name]
        lines.extend(
            [
                "",
                f"[providers.{name}]",
                f"default_model = {json.dumps(entry.default_model)}",
                f"default_effort = {json.dumps(entry.default_effort)}",
            ]
        )
        if entry.base_url is not None:
            lines.append(f"base_url = {json.dumps(entry.base_url)}")
        if entry.context_window is not None:
            lines.append(f"context_window = {entry.context_window}")
        if entry.compact_at_percent != 80:
            lines.append(f"compact_at_percent = {entry.compact_at_percent}")
    rendered = "\n".join(lines) + "\n"
    tomllib.loads(rendered)
    return rendered


def load_synth_config(path: Path | None = None) -> SynthTuiConfig:
    """Load `synth.toml` if present, otherwise return built-in defaults without writing."""
    target = (path if path is not None else get_synth_config_path()).expanduser()
    if not target.exists():
        return SynthTuiConfig.default()
    text = target.read_text(encoding="utf-8")
    return _parse_synth_toml(text, source=target)


def save_synth_config(cfg: SynthTuiConfig, path: Path | None = None) -> Path:
    """Atomically write `cfg` as `synth.toml` and verify read-back."""
    target = (path if path is not None else get_synth_config_path()).expanduser()
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked config file: {target}")
    rendered = render_synth_config_toml(cfg)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

    reloaded = load_synth_config(target)
    if reloaded != cfg:
        raise ValueError(f"Read-back verification failed for {target}")
    return target


def ensure_synth_config(path: Path | None = None) -> Path:
    """Create `synth.toml` with defaults if absent; validate and preserve if already present."""
    target = (path if path is not None else get_synth_config_path()).expanduser()
    if target.exists():
        load_synth_config(target)
        return target
    return save_synth_config(SynthTuiConfig.default(), path=target)
