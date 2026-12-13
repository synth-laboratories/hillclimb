"""Validate and persist named presentation presets."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "NamedLayoutPreset",
    "delete_named_preset",
    "hillclimb_home",
    "load_named_presets",
    "presets_store_path",
    "save_named_preset",
    "save_named_presets",
]


_PRESET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def hillclimb_home() -> Path:
    """Resolve `$HILLCLIMB_HOME` (defaulting to `~/.hillclimb`)."""
    raw = os.environ.get("HILLCLIMB_HOME")
    return Path(raw).expanduser() if raw else Path.home() / ".hillclimb"


def presets_store_path(path: Path | None = None) -> Path:
    """Return the path to the persistent named presets JSON file."""
    return path if path is not None else hillclimb_home() / "presets.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically persist JSON to `path` via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _normalize_preset_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    if not cleaned or not _PRESET_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid layout preset name {name!r}; expected lowercase ASCII [a-z0-9_-] (1-64 chars)"
        )
    return cleaned


@dataclass(frozen=True, slots=True)
class NamedLayoutPreset:
    """A user- or agent-authored layout preset persisted in `presets.json`."""

    name: str
    spec: Mapping[str, Any]
    description: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _normalize_preset_name(self.name))
        if not isinstance(self.spec, Mapping):
            raise ValueError("NamedLayoutPreset.spec must be a mapping")
        object.__setattr__(self, "spec", deepcopy(dict(self.spec)))
        object.__setattr__(self, "description", str(self.description))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "spec": deepcopy(dict(self.spec)),
            "description": self.description,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NamedLayoutPreset:
        if not isinstance(data, Mapping):
            raise ValueError("Preset entry must be a JSON object")
        raw_name = data.get("name")
        raw_spec = data.get("spec")
        if not isinstance(raw_name, str) or not isinstance(raw_spec, Mapping):
            raise ValueError("Preset entry requires string 'name' and object 'spec'")
        raw_version = data.get("version", 1)
        if (
            isinstance(raw_version, bool)
            or not isinstance(raw_version, int)
            or raw_version < 1
        ):
            raise ValueError(f"Invalid preset version: {raw_version!r}")
        return cls(
            name=raw_name,
            spec=raw_spec,
            description=str(data.get("description") or ""),
            version=raw_version,
        )


def load_named_presets(path: Path | None = None) -> dict[str, NamedLayoutPreset]:
    """Load saved custom presets from `HILLCLIMB_HOME/presets.json`."""
    store = presets_store_path(path)
    if not store.exists():
        return {}
    try:
        raw = json.loads(store.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in presets store {store}: {exc.msg}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"Presets store {store} must contain a JSON object")
    entries = raw.get("presets", {})
    if not isinstance(entries, Mapping):
        raise ValueError(f"Presets store {store} field 'presets' must be a JSON object")
    loaded: dict[str, NamedLayoutPreset] = {}
    for key, entry in entries.items():
        if isinstance(entry, Mapping):
            merged = dict(entry)
            merged.setdefault("name", str(key))
            preset = NamedLayoutPreset.from_dict(merged)
            loaded[preset.name] = preset
    return loaded


def save_named_presets(
    presets: Mapping[str, NamedLayoutPreset],
    path: Path | None = None,
) -> None:
    """Atomically write the full named-presets registry to disk."""
    store = presets_store_path(path)
    payload = {
        "version": 1,
        "presets": {
            preset.name: preset.to_dict()
            for preset in sorted(presets.values(), key=lambda item: item.name)
        },
    }
    _atomic_write_json(store, payload)


def save_named_preset(
    preset: NamedLayoutPreset,
    path: Path | None = None,
) -> dict[str, NamedLayoutPreset]:
    """Upsert a single named preset atomically and return the updated registry."""
    presets = load_named_presets(path)
    presets[preset.name] = preset
    save_named_presets(presets, path)
    return presets


def delete_named_preset(name: str, path: Path | None = None) -> bool:
    """Delete a named preset from disk; returns True if it existed."""
    normalized = _normalize_preset_name(name)
    presets = load_named_presets(path)
    if normalized not in presets:
        return False
    del presets[normalized]
    save_named_presets(presets, path)
    return True
