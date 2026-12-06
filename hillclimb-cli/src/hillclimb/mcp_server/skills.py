"""MCP skill resources, prompts, and per-run Research Log tree readers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import Optional

from .. import launcher
from ..autoresearch.research_log import RESEARCH_LOG_SKILL_MARKDOWN, ResearchLogTree, verify_research_log
from ..skill_template import SKILL_MARKDOWN
from .session import _JsonRpcError

__all__ = [
    "MCP_PROMPT_NAMES",
    "MCP_SERVER_INSTRUCTIONS",
    "SKILL_RESOURCE_NAMES",
    "get_skill_prompt",
    "list_skill_prompts",
    "list_skill_resources",
    "read_run_knowledge_brief",
    "read_run_research_log",
    "read_skill_resource",
    "verify_run_research_log",
]

SKILL_RESOURCE_NAMES: tuple[str, ...] = (
    "research-log",
    "hillclimb",
    "autoresearch",
    "autoresearch-swarms",
)

MCP_PROMPT_NAMES: tuple[str, ...] = (
    "hillclimb_research_log_skill",
    "hillclimb_operator_skill",
)

MCP_SERVER_INSTRUCTIONS = (
    "Hillclimb MCP exposes optimization tools, live SSE resources, and agent skills over MCP context. "
    "Read `hillclimb://skills/research-log` (or invoke prompt `hillclimb_research_log_skill`) to learn how "
    "to use the append-only Research Log Tree (`research_log.jsonl` + `RESEARCH_LOG.md`), and read "
    "`hillclimb://runs/{run_id}/research-log` to inspect any run's live hypothesis, fork, and champion tree."
)

_SKILL_URI_RE = re.compile(r"^hillclimb://skills/([a-z0-9-]+)$")

_FALLBACK_AUTORESEARCH_SKILL = """---
name: hillclimb-autoresearch
description: Single-agent belief-driven research loop with append-only Research Log Tree and MCP inspection.
---

# Autoresearch Operator Skill

- Propose edits only within declared mutable levers permitted by `write_mask`.
- Record hypotheses, observations, experiments, and append-only corrections via `research_events.jsonl` / `research_log.jsonl` (never rewrite prior entries).
- Inspect the live tree over MCP via `hillclimb://runs/{run_id}/research-log` or `prompts/get` `hillclimb_research_log_skill`.
- Never allow held-out (`final_test`) traces into proposer evidence.
"""

_FALLBACK_SWARMS_SKILL = """---
name: hillclimb-autoresearch-swarms
description: Multi-agent Autoresearch swarm with warm-fork lineage, append-only Research Log Tree, and MCP inspection.
---

# Autoresearch-Swarms Operator Skill

- Coordinate parallel actors via append-only tree entries (`run_start` -> `step` -> `experiment`/`fork` -> `hypothesis`/`observation`/`promotion`/`correction`).
- Warm-resumed actors link back to their parent session node with `fork<-rl-XXXX`.
- Inspect live run trees over MCP via `hillclimb://runs/{run_id}/research-log`, `hillclimb://runs/{run_id}/research-log.jsonl`, or `swarms_run_outputs`.
- Never allow held-out (`final_test`) traces into proposer evidence.
"""


def _load_repo_skill(rel_path: str, fallback: str) -> str:
    source = launcher.local_source()
    if source is not None:
        candidate = (source / rel_path).resolve()
        if candidate.is_file():
            try:
                return candidate.read_text(encoding="utf-8")
            except OSError:
                pass
    return fallback


def _skill_markdown_for(name: str) -> str:
    if name == "research-log":
        return RESEARCH_LOG_SKILL_MARKDOWN
    if name == "hillclimb":
        return SKILL_MARKDOWN
    if name == "autoresearch":
        return _load_repo_skill("optimizers/autoresearch/temper/SKILL.md", _FALLBACK_AUTORESEARCH_SKILL)
    if name == "autoresearch-swarms":
        return _load_repo_skill("optimizers/autoresearch_swarms/temper/SKILL.md", _FALLBACK_SWARMS_SKILL)
    raise _JsonRpcError(
        -32602,
        f"Unknown skill {name!r}; expected one of {', '.join(SKILL_RESOURCE_NAMES)}",
    )


def list_skill_resources() -> list[dict[str, object]]:
    """Return static MCP skill resources available to all connected agents."""
    descriptions = {
        "research-log": "How agents record and inspect the append-only Research Log Tree (`research_log.jsonl` + `RESEARCH_LOG.md`).",
        "hillclimb": "Core Hillclimb CLI & MCP operator skill.",
        "autoresearch": "Single-agent Autoresearch (`AR-SINGLE`) operator & research log skill.",
        "autoresearch-swarms": "Multi-agent Autoresearch Swarms (`AR-SWARM`) operator & research log skill.",
    }
    return [
        {
            "uri": f"hillclimb://skills/{name}",
            "name": f"Hillclimb skill: {name}",
            "description": descriptions[name],
            "mimeType": "text/markdown",
        }
        for name in SKILL_RESOURCE_NAMES
    ]


def is_skill_uri(uri: str) -> bool:
    return uri.strip().startswith("hillclimb://skills/")


def read_skill_resource(uri: str) -> dict[str, object]:
    match = _SKILL_URI_RE.fullmatch(uri.strip())
    if match is None:
        raise _JsonRpcError(
            -32602,
            f"Unsupported skill URI {uri!r}; expected hillclimb://skills/{{{'|'.join(SKILL_RESOURCE_NAMES)}}}",
        )
    skill_name = match.group(1)
    text = _skill_markdown_for(skill_name)
    return {
        "contents": [
            {
                "uri": f"hillclimb://skills/{skill_name}",
                "mimeType": "text/markdown",
                "text": text,
            }
        ]
    }


def read_run_research_log(
    run_dir: Optional[Path],
    *,
    run_id: str,
    raw_jsonl: bool = False,
) -> tuple[str, str]:
    """Return `(mime_type, text)` for a run's append-only Research Log Tree."""
    if raw_jsonl:
        if run_dir is not None and (run_dir / "research_log.jsonl").is_file():
            try:
                return "application/x-ndjson", (run_dir / "research_log.jsonl").read_text(encoding="utf-8")
            except OSError:
                pass
        return "application/x-ndjson", ""

    if run_dir is not None:
        jsonl_path = run_dir / "research_log.jsonl"
        if jsonl_path.is_file():
            tree = ResearchLogTree(jsonl_path)
            lines = [
                f"# Research Log Tree — `{run_id}`",
                "",
                f"- **Backing Store:** `{jsonl_path}` (`{len(tree.entries())}` entries)",
                "",
                "```text",
                tree.render_tree(compact=False),
                "```",
            ]
            return "text/markdown", "\n".join(lines) + "\n"
        md_path = run_dir / "RESEARCH_LOG.md"
        if md_path.is_file():
            try:
                return "text/markdown", md_path.read_text(encoding="utf-8")
            except OSError:
                pass
    return "text/markdown", f"# Research Log Tree — `{run_id}`\n\n(no research log entries recorded yet)\n"


def read_run_knowledge_brief(run_dir: Optional[Path], *, run_id: str) -> tuple[str, str]:
    """Return `(mime_type, markdown)` split-fenced Swarm Knowledge Brief for `run_id`."""
    if run_dir is not None and (run_dir / "research_log.jsonl").is_file():
        tree = ResearchLogTree(run_dir / "research_log.jsonl")
        brief = tree.render_knowledge_brief(max_items=12)
        if brief.strip():
            return "text/markdown", f"# Knowledge Brief — `{run_id}`\n\n{brief}\n"
    return "text/markdown", f"# Knowledge Brief — `{run_id}`\n\n(no verified public observations/dead ends yet)\n"


def verify_run_research_log(run_dir: Optional[Path]) -> dict[str, object]:
    """Run mechanical `v2` integrity & invariant verification on a run's `research_log.jsonl`."""
    if run_dir is None:
        return {"ok": False, "entry_count": 0, "v2_count": 0, "errors": ["Run directory not available"], "warnings": []}
    return verify_research_log(run_dir / "research_log.jsonl").to_dict()


def list_skill_prompts() -> list[dict[str, object]]:
    """Return MCP `prompts/list` catalog delivering agent skills directly into context."""
    return [
        {
            "name": "hillclimb_research_log_skill",
            "description": (
                "Load the append-only Research Log Tree agent skill (and optionally embed a run's live tree)."
            ),
            "arguments": [
                {
                    "name": "run_id",
                    "description": "Optional run ID whose current Research Log Tree will be embedded in context.",
                    "required": False,
                }
            ],
        },
        {
            "name": "hillclimb_operator_skill",
            "description": "Load the Hillclimb, Autoresearch, or Autoresearch-Swarms operator skill.",
            "arguments": [
                {
                    "name": "mode",
                    "description": "Skill variant: hillclimb | autoresearch | autoresearch-swarms (default: autoresearch-swarms).",
                    "required": False,
                }
            ],
        },
    ]


def get_skill_prompt(
    name: str,
    arguments: Mapping[str, object],
    *,
    load_run_log: Callable[[str], str],
) -> dict[str, object]:
    """Build an MCP `prompts/get` response injecting the requested skill (+ optional live run log)."""
    if name == "hillclimb_research_log_skill":
        messages: list[dict[str, object]] = [
            {
                "role": "user",
                "content": {"type": "text", "text": RESEARCH_LOG_SKILL_MARKDOWN},
            }
        ]
        raw_run_id = arguments.get("run_id")
        if raw_run_id is not None:
            if not isinstance(raw_run_id, str) or not raw_run_id.strip():
                raise _JsonRpcError(-32602, "run_id must be a non-empty string")
            log_md = load_run_log(raw_run_id.strip())
            messages.append(
                {
                    "role": "user",
                    "content": {"type": "text", "text": log_md},
                }
            )
        return {
            "description": "Append-only Research Log Tree skill and usage instructions for agents.",
            "messages": messages,
        }

    if name == "hillclimb_operator_skill":
        raw_mode = arguments.get("mode", "autoresearch-swarms")
        if not isinstance(raw_mode, str) or raw_mode not in ("hillclimb", "autoresearch", "autoresearch-swarms"):
            raise _JsonRpcError(
                -32602,
                "mode must be one of: hillclimb, autoresearch, autoresearch-swarms",
            )
        skill_text = _skill_markdown_for(raw_mode)
        return {
            "description": f"Hillclimb operator skill ({raw_mode}).",
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": skill_text},
                }
            ],
        }

    raise _JsonRpcError(-32602, f"Unknown prompt: {name}")
