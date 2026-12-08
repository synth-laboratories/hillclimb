"""MCP tool schema definitions for `TuiMcpBridge`."""

from __future__ import annotations

from typing import Any

from ..harbor_context import harbor_context_tool_schema
from ..panel_streams.operator import STREAM_PANEL_MUTATIONS
from ..temper_boxes import list_temper_box_templates
from ..tui_model import MAX_RESEARCH_LOG_NODES
from .mcp_tools_extended import MAX_OUTPUT_PAGE_CHARS
from .workspace_tools import FILE_WRITE_TOOLS

__all__ = [
    "CAPTURE_PANELS",
    "MUTATING_TOOLS",
    "PANEL_CHOICES",
    "build_cloud_backend_tool_specs",
    "build_dev_mode_tool_specs",
    "build_tool_specs",
    "tool_spec",
]

PANEL_CHOICES = (
    "overview",
    "objectives",
    "algorithm",
    "preview",
    "candidates",
    "research",
    "cards",
    "algo",
    "workers",
    "log_tree",
    "events",
    "outputs",
    "boxes",
    "runs",
    "active_runs",
    "ledger",
    "fleet",
    "expand",
    "collapse",
)
CAPTURE_PANELS = ("all", "ledger", "right", "chat", "boxes")
TEMPLATE_NAMES = [t["name"] for t in list_temper_box_templates()]
MUTATING_TOOLS = FILE_WRITE_TOOLS | STREAM_PANEL_MUTATIONS | {
    "launch_run",
    "control_run",
    "steer_run",
    "set_budget_cap",
    "attach_skill",
    "create_temper_box",
    "manage_temper_box",
    "export_dashboard",
    "write_report",
    "upload_cloud_files",
    "set_cloud_backend",
    "exit_tui",
    "reload_temper_panel",
}


def tool_spec(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    }


def build_tool_specs() -> tuple[dict[str, Any], ...]:
    opt_enum = ["all", "autoresearch", "specialty"]
    resource_enum = [
        "direct_sandboxes",
        "sandboxes",
        "private_services",
        "services",
        "scorer_readiness",
        "trial_comparisons",
    ]
    box_mut_props = {
        "title": {
            "type": "string",
            "description": "Short human-readable box label (e.g. 'craftax-stall', 'champ-watch', 'live-slots')",
        },
        "name": {
            "type": "string",
            "description": "Short human-readable box label (e.g. 'craftax-stall', 'champ-watch', 'live-slots')",
        },
        "params": {"type": "object"},
        "actions": {"type": "array", "items": {"type": "string"}},
        "cooldown_seconds": {"type": "integer", "minimum": 0},
        "max_fires": {"type": "integer", "minimum": 1},
    }
    specs: tuple[tuple[Any, ...], ...] = (
        ("get_client_state", "Read current TUI client state (active run, open panel, expanded state, filter, model).", {}),
        ("list_runs", "List all local and cloud runs in the fleet with state, algorithm, score, and spend.", {"optimizer_type": {"type": "string", "enum": opt_enum}, "live_only": {"type": "boolean"}}),
        (
            "inspect_run",
            "Inspect telemetry, custody, private sandbox services, scorer readiness, AR-SINGLE trial comparisons, Temper Boxes, and ledger rows.",
            {
                "run_id": {"type": "string"},
                "resource_kind": {"type": "string", "enum": resource_enum},
                "resource_after": {"type": "string"},
            },
        ),
        ("switch_run", "Switch the TUI view to a specific run_id (or unique suffix).", {"run_id": {"type": "string"}}, ("run_id",)),
        (
            "open_panel",
            f"Open a run view ({', '.join(PANEL_CHOICES)}). Events, Workers, Objectives, Research, Algorithm, Preview, Candidates, and Cards can open as native Rex panes when available. Pass optional run_id (to pin a specific run without switching chat), placement ('auto'|'right'|'left'|'above'|'below'|'embedded'), size_percent (10-90), or focus (bool). Use set_layout to tile embedded regions (including moving ledger/active_runs progress slugs to right or right_bottom).",
            {
                "panel": {"type": "string", "enum": list(PANEL_CHOICES)},
                "run_id": {"type": "string", "description": "Optional target run ID or source:run_id for native Rex panels (defaults to active run)."},
                "placement": {"type": "string", "enum": ["auto", "right", "left", "above", "below", "embedded"], "description": "Split placement in Rex, or 'embedded' to force the in-TUI panel."},
                "size_percent": {"type": "integer", "minimum": 10, "maximum": 90, "description": "Optional Rex split ratio percent (10-90)."},
                "focus": {"type": "boolean", "description": "Move focus to the opened Rex pane (default false keeps chat focused)."},
                "fields": {"type": "array", "items": {"type": "string"}, "maxItems": 16, "description": "Ordered field selection for a native preview, workers, or algorithm pane."},
                "theme": {"type": "string", "enum": ["auto", "light", "dark"], "description": "Appearance override for this native Rex pane."},
            },
            ("panel",),
        ),
        (
            "open_evidence",
            "Open a cited run, worker, log stream/cursor, research-log node, or artifact in a sibling Rex evidence pane (or embedded fallback). Returns presentation ('rex'|'embedded'), resolved target, citation draft, reused flag, and block_id.",
            {
                "run_id": {"type": "string", "description": "Target run ID or source:run_id (defaults to active run)."},
                "worker_id": {"type": "string", "description": "Worker or slot ID (e.g. 'w3')."},
                "stream": {"type": "string", "description": "Log stream name (e.g. 'verifier/w3', 'agent/w3', 'runner/events')."},
                "cursor": {"type": "integer", "minimum": 0, "description": "Event sequence number or log cursor."},
                "node_id": {"type": "string", "description": "Research-log node/entry ID."},
                "artifact_name": {"type": "string", "description": "Output artifact name."},
                "follow": {"type": "boolean", "description": "Follow live tail instead of staying pinned at cited cursor."},
                "label": {"type": "string", "description": "Optional concise label for the evidence view and citation."},
            },
        ),
        ("set_filter", "Filter the fleet sidebar by optimizer type.", {"optimizer_type": {"type": "string", "enum": opt_enum}}, ("optimizer_type",)),
        ("list_algorithms", "List available first-class algorithms (name, specialty/autoresearch type, developer, profile, defaults, and schemas).", {"family": {"type": "string", "enum": ["all", "local_autoresearch", "local_specialty", "cloud_swarms"]}, "optimizer_type": {"type": "string", "enum": opt_enum}}),
        ("list_tasks", "Discover Harbor task workspaces and local specialty benchmark presets (banking77, healthbench2, craftax, cybernetics-mapo, craftax-hh-ohco).", {"query": {"type": "string"}}),
        ("launch_run", "Launch a live local or cloud run and switch TUI. Supports Harbor workspaces, config TOML/JSON, presets, and sandbox_backend (local|docker|modal|boat). Supply a profile, preset, or config.", {
            "target": {"type": "string", "enum": ["local", "cloud"]}, "profile": {"type": "string"}, "message": {"type": "string"},
            "workers": {"type": "integer", "minimum": 1, "maximum": 32},
            "wall_time_seconds": {"type": "integer", "minimum": 1},
            "cap_usd": {"type": "number", "minimum": 0.1}, "model": {"type": "string"},
            "inference_profile": {
                "type": "string",
                "description": "Explicit Cloud inference profile ID from list_cloud_launch_choices (e.g. 'luna-openrouter-low', 'luna-low'); binds launch_menu_revision and role_assignments.",
            },
            "launch_menu_revision": {"type": "string", "description": "Revision returned by list_cloud_launch_choices for these exact launch limits."},
            "role_assignments": {
                "type": "object", "minProperties": 1,
                "description": "Cloud resource choices keyed by actor ID. Use with launch_menu_revision.",
                "additionalProperties": {
                    "type": "object", "additionalProperties": False, "minProperties": 1,
                    "properties": {
                        "inference_profile": {"type": "string"},
                        "sandbox_profile": {"type": "string"},
                        "sandbox_option": {"type": "string"},
                        "planner_decides": {"type": "array", "items": {"enum": ["inference", "sandbox"]}},
                    },
                },
            },
            "workspace": {"type": "string"},
            "suite": {"type": "string"}, "config": {"type": "string"}, "preset": {"type": "string"},
            "reasoning_effort": {"type": "string", "enum": ["low", "medium", "high", "xhigh"]},
            "sandbox_backend": {"type": "string", "enum": ["local", "docker", "modal", "boat"]},
            "preflight": {"type": "boolean", "description": "Return the admission report without creating a local v2 or Cloud run."},
            "experimental": {"type": "boolean", "description": "Opt in to an experimental algorithm (AR-single and AR-swarm in Hillclimb 0.3.0); without it they refuse with experimental_opt_in_required."},
            "research_task": {"type": "string", "description": "Published Cloud task ID for a profile that requires one."},
            "objective_metric": {
                "type": "object", "description": "Cloud objective measured from authoritative rollout scores.",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1, "maxLength": 128},
                    "direction": {"type": "string", "enum": ["minimize", "maximize"]},
                    "target": {"type": "string", "pattern": r"^-?[0-9]{1,18}(\.[0-9]{1,18})?$"},
                },
                "required": ["name", "direction", "target"],
            },
            "input_files": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "file_id": {"type": "string"},
                    "revision_id": {"type": "string"},
                    "digest_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                },
                "required": ["file_id", "revision_id", "digest_sha256"],
            }},
            "bundle_receipt_id": {
                "type": "string",
                "description": "Receipt ID returned by `upload_cloud_files` (attaches all finalized input_files automatically).",
            },
            "all_files": {"type": "boolean", "description": "Include all committed files in this Cloud run's upload inventory."},
            "baseline_file_id": {"type": "string", "description": "An attached file to score as the unchanged baseline."},
            "input_images": {
                "type": "array",
                "maxItems": 32,
                "uniqueItems": True,
                "items": {"type": "string", "pattern": "^img_[a-z0-9]{20,48}$"},
                "description": "Attach image IDs from the Cloud backend's image inventory.",
            },
            "harbor_context": harbor_context_tool_schema(),
            "idempotency_key": {
                "type": "string",
                "minLength": 1,
                "maxLength": 128,
                "description": "Optional stable Idempotency-Key for safe Cloud launch retries/replays.",
            },
        }, ("message",)),
        (
            "stage_cloud_bundle",
            "Validate and SHA-256 hash a local file or directory for Cloud Swarms upload without uploading. Rejects symlinks, secret files, and Core size/count limit violations (16 MiB/file, 64 MiB/launch, 10,000 files).",
            {
                "path": {"type": "string", "description": "Local file or directory path (relative to workspace or absolute inside workspace)."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit relative file list within `path`."},
                "exclude": {"type": "array", "items": {"type": "string"}, "description": "Optional additional glob patterns to exclude."},
                "require_dockerfile": {"type": "boolean", "description": "Fail if a top-level Dockerfile is absent."},
                "base_image_layout": {"type": "string", "description": "OCI layout path relative to the upload root."},
            },
            ("path",),
        ),
        (
            "upload_cloud_files",
            "Upload and finalize a local file or workspace directory to the active Synth Cloud backend via `/v1/uploads` -> presigned PUT -> `/v1/uploads/{id}/finalize`. Verifies returned SHA-256 digests and saves a receipt (`bundle_receipt_id`) usable directly in `launch_run(target='cloud', ...)`.",
            {
                "path": {"type": "string", "description": "Local file or directory path (relative to workspace or absolute inside workspace)."},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Optional explicit relative file list within `path`."},
                "exclude": {"type": "array", "items": {"type": "string"}, "description": "Optional additional glob patterns to exclude."},
                "require_dockerfile": {"type": "boolean", "description": "Fail if a top-level Dockerfile is absent."},
                "base_image_layout": {"type": "string", "description": "OCI layout path relative to the upload root."},
                "idempotency_key": {"type": "string", "minLength": 1, "maxLength": 128, "description": "Optional stable bundle idempotency key for deterministic resume."},
            },
            ("path",),
        ),
        (
            "list_cloud_files",
            "List committed files already uploaded to the active Synth Cloud backend (`GET /v1/files`).",
            {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "cursor": {"type": "string"},
            },
        ),
        ("control_run", "Pause dispatch, resume, or cancel a run. Returns the request status, confirmed run state when available, and separate execution, accounting, and cleanup flags.", {"action": {"type": "string", "enum": ["pause", "resume", "cancel"]}, "run_id": {"type": "string"}}, ("action",)),
        ("steer_run", "Send a live steering directive to the active or specified run.", {
            "message": {"type": "string"}, "run_id": {"type": "string"},
            "recipient": {"type": "string", "description": "Local AR inbox scope: run, role:<role>, lane:<lane>, or an attempt ID."},
        }, ("message",)),
        ("set_budget_cap", "Update a run's maximum USD spend cap live.", {"cap_usd": {"type": "number", "minimum": 0.1}, "run_id": {"type": "string"}}, ("cap_usd",)),
        ("list_outputs", "List output artifacts emitted by the active or specified run.", {"run_id": {"type": "string"}}),
        ("read_output", "Read a bounded character-offset slice of a run output artifact.", {
            "output_name": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
            "limit_chars": {"type": "integer", "minimum": 1, "maximum": MAX_OUTPUT_PAGE_CHARS}, "run_id": {"type": "string"},
        }, ("output_name",)),
        ("read_research_board", "Read the latest local AR objectives, tasks, attempts, metrics, findings, and message counts.",
         {"run_id": {"type": "string"}}),
        ("read_research_log", "Read structured parent->child experiment lineage, scores, deltas, hypotheses, and failure diagnostics.", {
            "run_id": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RESEARCH_LOG_NODES}, "include_failures": {"type": "boolean"},
        }),
        ("compare_runs", "Compare 2 to 6 runs side-by-side on score, gain, confidence, cost, cache %, TPS, and efficiency.", {"run_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 6}}, ("run_ids",)),
        ("list_skills", "Discover built-in and workspace Hillclimb operator skills with pin state.", {"query": {"type": "string"}}),
        ("read_skill", "Safely read SKILL.md or a bundled skill resource file (<= 32 KiB).", {"skill_id": {"type": "string"}, "path": {"type": "string"}}, ("skill_id",)),
        ("attach_skill", "Pin or unpin an operator skill in the active TUI session.", {"skill_id": {"type": "string"}, "action": {"type": "string", "enum": ["pin", "unpin"]}}, ("skill_id",)),
        ("list_temper_box_templates", "List curated Temper Box watcher and visual panel templates with schemas.", {"category": {"type": "string", "enum": ["all", "watcher", "panel"]}}),
        ("list_temper_boxes", "List Temper Boxes with owner, revision, phase, fire count, and last output.", {"run_id": {"type": "string"}, "scope": {"type": "string", "enum": ["active_run", "all", "fleet"]}}),
        ("create_temper_box", "Create a live Temper Box watcher, visual card, or fleet_rows panel owned by pi_agent:pi. Specify no run_id for fleet_rows.", {
            "template": {"type": "string", "enum": TEMPLATE_NAMES}, "run_id": {"type": "string"}, **box_mut_props,
        }, ("template",)),
        ("manage_temper_box", "Edit, pause, resume, reset, or delete a Temper Box with monotonic CAS expected_revision.", {
            "box_id": {"type": "string"}, "expected_revision": {"type": "integer", "minimum": 1},
            "action": {"type": "string", "enum": ["edit", "pause", "resume", "reset", "delete"]},
            "run_id": {"type": "string"}, **box_mut_props,
        }, ("box_id", "expected_revision", "action")),
        ("export_dashboard", "Export the active run's dark-mode HTML experiment ledger.", {}),
        ("capture_panel", "Capture visible TUI panels as plain text or SVG ('all'|'ledger'|'right'|'chat'|'boxes').", {
            "panel": {"type": "string", "enum": list(CAPTURE_PANELS)}, "format": {"type": "string", "enum": ["text", "image"]},
        }),
        ("connect_provider", "Discover a local credential for a disconnected provider (morph/synth/reflection/codex) and prompt the user with a TUI approval modal before saving it (never returns raw secrets).", {
            "provider": {"type": "string", "enum": ["synth", "morph", "reflection", "codex"]},
            "source_path": {"type": "string", "description": "Optional explicit .env file path to inspect."},
        }, ("provider",)),
    )
    return tuple(tool_spec(*spec) for spec in specs)


def build_cloud_backend_tool_specs() -> tuple[dict[str, Any], ...]:
    specs: tuple[tuple[Any, ...], ...] = (
        (
            "list_cloud_backends",
            "List selectable Synth Cloud backend targets (prod, staging, local Synth Dev slots, and the active backend) with slot phase, readiness, and credential status (never returns raw secrets).",
            {
                "probe": {
                    "type": "boolean",
                    "description": "When true, probe each backend's /readyz or /healthz endpoint with a short timeout.",
                },
            },
        ),
        (
            "set_cloud_backend",
            "Switch the active Synth Cloud backend used for Cloud Swarms (target='cloud') to 'prod', 'staging', a local Synth Dev slot (e.g. 'slot1', 'slot2', 'slot4', 'slot5', 'slot7', 'platform'), or an explicit http(s):// URL.",
            {
                "backend": {
                    "type": "string",
                    "description": "Target Synth Cloud backend: 'prod', 'staging', a local slot ('slot1', 'slot2', 'slot4', 'slot5', 'slot7', 'platform'), or an http(s):// URL.",
                },
                "auth_token_env": {
                    "type": "string",
                    "description": "Optional env var name overriding the bearer token source.",
                },
            },
            ("backend",),
        ),
        (
            "list_cloud_launch_choices",
            "Inspect executable Cloud inference profiles, sandbox profiles, actor roles, menu revision, exclusion reasons, and organization wallet headroom on the active backend.",
            {
                "cap_usd": {"type": "number", "minimum": 0.1, "description": "Optional budget cap in USD for affordability filtering (default 5.0)."},
                "workers": {"type": "integer", "minimum": 1, "maximum": 32, "description": "Optional parallel worker count."},
                "profile": {"type": "string"},
                "wall_time_seconds": {"type": "integer", "minimum": 1},
            },
        ),
    )
    return tuple(tool_spec(*spec) for spec in specs)


build_dev_mode_tool_specs = build_cloud_backend_tool_specs
