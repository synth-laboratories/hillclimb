"""JSON Schema definitions for capability-gated inner `--agent-slot` MCP tools."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from .index_host import build_index_tool_schemas

__all__ = [
    "TEMPER_BOX_UPDATE_ACTIONS",
    "build_agent_slot_tool_schemas",
    "execute_slot_temper_box_tool",
]

TEMPER_BOX_UPDATE_ACTIONS: tuple[str, ...] = ("edit", "pause", "resume", "reset", "delete")
_TEMPER_BOX_TEMPLATE_NAMES: tuple[str, ...] = (
    "stall_watchdog",
    "champion_watch",
    "budget_guard",
    "plateau_watch",
    "completion_wake",
    "predicate_watch",
    "metric_sparkline",
    "slot_telemetry",
    "budget_burn",
    "custom_card",
)
_TEMPER_BOX_OWNER_KINDS: tuple[str, ...] = ("pi_agent", "ar_worker", "user", "system")
_TEMPER_BOX_PHASES: tuple[str, ...] = (
    "armed",
    "triggered",
    "cooldown",
    "paused",
    "completed",
    "exhausted",
)
_TEMPER_BOX_WRITABLE_PHASES: tuple[str, ...] = ("armed", "paused")
_TEMPER_BOX_ALLOWED_ACTIONS: tuple[str, ...] = ("notify_user", "render_panel", "wake_agent")


def _tool_def(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return {"name": name, "description": description, "inputSchema": schema}


def build_agent_slot_tool_schemas(
    *,
    allow_context_files: bool,
    allow_context_search: bool,
    questions_remaining: int,
    allow_index_search: bool = False,
    index_deep_cap_usd_micros: int = 0,
) -> list[dict[str, Any]]:
    template_names = list(_TEMPER_BOX_TEMPLATE_NAMES)
    owner_kinds = list(_TEMPER_BOX_OWNER_KINDS)
    box_phases = list(_TEMPER_BOX_PHASES)
    writable_phases = list(_TEMPER_BOX_WRITABLE_PHASES)
    allowed_actions = list(_TEMPER_BOX_ALLOWED_ACTIONS)

    tools: list[dict[str, Any]] = [
        _tool_def(
            "swarm_check_candidate",
            "$0 dry-run WriteMask and FormatConstraints check for a candidate lever mapping.",
            {"candidate": {"type": "object"}},
            ("candidate",),
        ),
        _tool_def(
            "swarm_evaluate_train",
            "Evaluate a candidate on the train split only (heldout/final_test remain sealed).",
            {"candidate": {"type": "object"}},
            ("candidate",),
        ),
        _tool_def(
            "swarm_skill_read",
            "Read SKILL.md or bundled references/examples for an authorized topology/* or caller/* skill.",
            {"skill_id": {"type": "string"}, "path": {"type": "string", "default": "SKILL.md"}},
            ("skill_id",),
        ),
        _tool_def(
            "swarm_list_algorithms",
            "List available first-class Hillclimb algorithms (name, specialty/autoresearch type, developer, aliases).",
            {"optimizer_type": {"type": "string", "enum": ["all", "specialty", "autoresearch"]}},
        ),
        _tool_def(
            "swarm_inspect_failures",
            "Inspect train/validation failure diagnostics (final_test is strictly sealed).",
            {
                "policy_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 25, "default": 10},
            },
        ),
        _tool_def(
            "swarm_claim_work",
            "Claim a hypothesis key on the shared swarm board before starting edits.",
            {"claim_key": {"type": "string"}, "hypothesis": {"type": "string"}},
            ("claim_key", "hypothesis"),
        ),
        _tool_def(
            "swarm_post_finding",
            "Publish a verified finding with evidence onto the swarm board.",
            {
                "title": {"type": "string"},
                "body": {"type": "string"},
                "evidence": {"type": "string"},
            },
            ("title", "body"),
        ),
        _tool_def(
            "swarm_record_dead_end",
            "Record a falsified hypothesis so peer agents do not repeat the dead end.",
            {"title": {"type": "string"}, "reason": {"type": "string"}},
            ("title", "reason"),
        ),
        _tool_def(
            "swarm_list_temper_box_templates",
            "List curated declarative Temper Box templates (watchers and live panels).",
            {"category": {"type": "string", "enum": ["watcher", "panel"]}},
        ),
        _tool_def(
            "swarm_list_temper_boxes",
            "List Temper Boxes scoped strictly to this worker's run.",
            {
                "owner_kind": {"type": "string", "enum": owner_kinds},
                "template": {"type": "string", "enum": template_names},
                "phase": {"type": "string", "enum": box_phases},
                "run_id": {"type": "string"},
            },
        ),
        _tool_def(
            "swarm_create_temper_box",
            (
                "Create a run-scoped Temper Box (watcher or panel). "
                "Automatically stamps owner_kind='ar_worker', owner_id=slot_tag, and run_id."
            ),
            {
                "template": {"type": "string", "enum": template_names},
                "title": {"type": "string"},
                "params": {"type": "object"},
                "actions": {"type": "array", "items": {"type": "string", "enum": allowed_actions}},
                "cooldown_seconds": {"type": "integer", "minimum": 0},
                "max_fires": {"type": ["integer", "null"], "minimum": 1},
                "box_id": {"type": "string"},
                "run_id": {"type": "string"},
            },
            ("template",),
        ),
        _tool_def(
            "swarm_update_temper_box",
            (
                "Edit, pause, resume, reset, or delete an ar_worker-owned Temper Box in this run "
                "with strict expected_revision compare-and-swap."
            ),
            {
                "box_id": {"type": "string"},
                "expected_revision": {"type": "integer", "minimum": 1},
                "action": {"type": "string", "enum": list(TEMPER_BOX_UPDATE_ACTIONS), "default": "edit"},
                "title": {"type": "string"},
                "params": {"type": "object"},
                "actions": {"type": "array", "items": {"type": "string", "enum": allowed_actions}},
                "cooldown_seconds": {"type": "integer", "minimum": 0},
                "max_fires": {"type": ["integer", "null"], "minimum": 1},
                "phase": {"type": "string", "enum": writable_phases},
                "last_output": {"type": ["object", "null"]},
                "run_id": {"type": "string"},
            },
            ("box_id", "expected_revision"),
        ),
    ]
    if allow_context_files:
        tools.append(
            _tool_def("swarm_context_list", "List explicitly granted read-only context files.", {})
        )
        tools.append(
            _tool_def(
                "swarm_context_read",
                "Read an explicitly granted context file within bytes_max.",
                {"path": {"type": "string"}},
                ("path",),
            )
        )
        if allow_context_search:
            tools.append(
                _tool_def(
                    "swarm_context_search",
                    "Search across explicitly granted context files.",
                    {"query": {"type": "string"}},
                    ("query",),
                )
            )
    if questions_remaining > 0:
        tools.append(
            _tool_def(
                "swarm_ask_question",
                "Ask a deduplicated operator question within the run communication budget.",
                {"question": {"type": "string"}, "context": {"type": "string"}},
                ("question",),
            )
        )
    tools.extend(
        build_index_tool_schemas(
            allow_index_search=allow_index_search, deep_cap_usd_micros=index_deep_cap_usd_micros
        )
    )
    return tools


def _as_box_dict(box: Any) -> dict[str, Any]:
    return box.to_dict() if hasattr(box, "to_dict") else dict(box)


def execute_slot_temper_box_tool(
    *,
    store: Any,
    run_id: str,
    slot_tag: str,
    name: str,
    arguments: Mapping[str, object],
) -> dict[str, Any]:
    """Execute one run-scoped, owner-stamped Temper Box tool against `TemperBoxStore`."""
    tb_mod = importlib.import_module("hillclimb.temper_boxes")
    store_mod = importlib.import_module("hillclimb.swarms_server.temper_boxes_store")
    box_phase = tb_mod.BoxPhase
    owner_kind = tb_mod.OwnerKind
    temper_box_error = getattr(store_mod, "TemperBoxError", ValueError)
    temper_box_validation_error = tb_mod.TemperBoxValidationError

    if name == "swarm_list_temper_box_templates":
        raw_cat = arguments.get("category")
        cat = str(raw_cat).strip().lower() if raw_cat is not None else None
        if cat is not None and cat not in {"watcher", "panel"}:
            raise ValueError(f"invalid_category: {raw_cat!r}; expected 'watcher' or 'panel'")
        templates = [
            t for t in tb_mod.list_temper_box_templates() if cat is None or t["category"] == cat
        ]
        return {
            "count": len(templates),
            "templates": templates,
            "guardrails": {
                "max_boxes": tb_mod.MAX_TEMPER_BOXES,
                "min_cooldown_seconds": tb_mod.MIN_WAKE_COOLDOWN_SECONDS,
                "default_max_fires": tb_mod.DEFAULT_WAKE_MAX_FIRES,
            },
        }

    req_run = arguments.get("run_id")
    if req_run is not None and str(req_run).strip() != run_id:
        raise ValueError(
            f"cross_run_refused: worker in run {run_id!r} cannot access run {req_run!r}"
        )

    try:
        if name == "swarm_list_temper_boxes":
            okind = (
                tb_mod.parse_owner_kind(arguments["owner_kind"]).value
                if arguments.get("owner_kind") is not None
                else None
            )
            phase_f = (
                tb_mod.parse_box_phase(arguments["phase"]).value
                if arguments.get("phase") is not None
                else None
            )
            tpl_f = str(arguments["template"]).strip() if arguments.get("template") is not None else None
            rows = [_as_box_dict(b) for b in store.list_boxes(run_id=run_id)]
            filtered = [
                b
                for b in rows
                if (okind is None or b.get("owner_kind") == okind)
                and (phase_f is None or b.get("phase") == phase_f)
                and (tpl_f is None or b.get("template") == tpl_f)
            ]
            return {"run_id": run_id, "count": len(filtered), "boxes": filtered}

        if name == "swarm_create_temper_box":
            raw_tpl = arguments.get("template")
            if not isinstance(raw_tpl, str) or not raw_tpl.strip():
                raise ValueError("invalid_template: template must be a non-empty string")
            create_kwargs: dict[str, Any] = {
                "owner_kind": owner_kind.AR_WORKER,
                "owner_id": slot_tag,
                "run_id": run_id,
                "actor_run_id": run_id,
                "title": arguments.get("title"),
                "params": arguments.get("params"),
                "actions": arguments.get("actions"),
                "cooldown_seconds": arguments.get("cooldown_seconds"),
                "box_id": arguments.get("box_id"),
            }
            if "max_fires" in arguments:
                create_kwargs["max_fires"] = arguments["max_fires"]
            return _as_box_dict(store.create_box(raw_tpl.strip(), **create_kwargs))

        raw_box_id = arguments.get("box_id")
        if not isinstance(raw_box_id, str) or not raw_box_id.strip():
            raise ValueError("invalid_box_id: box_id must be a non-empty string")
        clean_box_id = raw_box_id.strip()
        expected_rev = arguments.get("expected_revision")
        if type(expected_rev) is not int or expected_rev < 1:
            raise ValueError("invalid_expected_revision: expected_revision must be an integer >= 1")
        clean_action = str(arguments.get("action") or "edit").strip().lower()
        if clean_action not in TEMPER_BOX_UPDATE_ACTIONS:
            raise ValueError(f"invalid_action: {clean_action!r}")

        existing = store.get_box(clean_box_id)
        if existing is None:
            raise ValueError(f"temper_box_not_found: {clean_box_id!r}")
        existing_doc = _as_box_dict(existing)
        if existing_doc.get("run_id") != run_id:
            raise ValueError(
                f"cross_run_refused: box {clean_box_id!r} belongs to run {existing_doc.get('run_id')!r}, not {run_id!r}"
            )
        if (
            existing_doc.get("owner_kind") != owner_kind.AR_WORKER.value
            or existing_doc.get("owner_id") != slot_tag
        ):
            raise ValueError(
                f"cross_owner_refused: ar_worker:{slot_tag} cannot modify box owned by "
                f"{existing_doc.get('owner_kind')}:{existing_doc.get('owner_id')}"
            )
        if int(existing_doc["revision"]) != expected_rev:
            raise ValueError(
                f"revision_conflict: expected_revision={expected_rev}, current_revision={existing_doc['revision']}"
            )

        if clean_action == "delete":
            deleted = store.delete_box(
                clean_box_id,
                actor_kind=owner_kind.AR_WORKER,
                actor_id=slot_tag,
                actor_run_id=run_id,
            )
            return {
                "deleted": True,
                "box_id": clean_box_id,
                "run_id": run_id,
                "previous_revision": expected_rev,
                "box": _as_box_dict(deleted),
            }

        next_phase = arguments.get("phase")
        if clean_action == "pause":
            next_phase = box_phase.PAUSED
        elif clean_action in {"resume", "reset"}:
            next_phase = box_phase.ARMED
        update_kwargs: dict[str, Any] = {
            "expected_revision": expected_rev,
            "actor_kind": owner_kind.AR_WORKER,
            "actor_id": slot_tag,
            "actor_run_id": run_id,
            "title": arguments.get("title"),
            "params": arguments.get("params"),
            "actions": arguments.get("actions"),
            "cooldown_seconds": arguments.get("cooldown_seconds"),
            "phase": next_phase,
        }
        if "max_fires" in arguments:
            update_kwargs["max_fires"] = arguments["max_fires"]
        if clean_action == "reset":
            update_kwargs["fire_count"] = 0
            update_kwargs["last_fired_at"] = None
        if "last_output" in arguments:
            update_kwargs["last_output"] = arguments["last_output"]
        return _as_box_dict(store.update_box(clean_box_id, **update_kwargs))
    except (temper_box_error, temper_box_validation_error) as exc:
        raise ValueError(str(exc)) from exc
