"""Wire manifest for capability-scoped agent slots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

__all__ = ["build_slot_manifest"]


def build_slot_manifest(
    *,
    context_bundle: Any,
    run_dir: Path,
    objectives: Mapping[str, Any],
    constraints: Mapping[str, Any],
    preferences: Mapping[str, Any],
    questions_max: int = 0,
    champion: Optional[Mapping[str, Any]] = None,
    contenders: Sequence[Mapping[str, Any]] = (),
    workspace_root: Optional[Path] = None,
    temper_boxes_db: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Build a self-contained JSON manifest for `<run_dir>/slots/<slot_tag>.json`."""
    base = dict(context_bundle.to_manifest_dict())
    base.update(
        {
            "run_dir": str(run_dir.resolve()),
            "workspace_root": str((workspace_root or run_dir).resolve()),
            "objectives": dict(objectives),
            "constraints": dict(constraints),
            "preferences": dict(preferences),
            "questions_max": int(questions_max),
            "champion": dict(champion or {}),
            "contenders": [dict(c) for c in contenders],
            "skills": [
                b.to_dict(include_content=True) for b in context_bundle.visible_skills
            ],
        }
    )
    if temper_boxes_db is not None:
        base["temper_boxes_db"] = str(Path(temper_boxes_db).expanduser().resolve())
    return base
