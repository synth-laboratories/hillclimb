"""Topology skill declarations, ``SlotContextBundle`` attenuation, and sandbox script mounts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional

from ...request.plan_types import ResolvedRunPlan
from ...request.skills import (
    SkillBundle,
    SkillNamespace,
    build_skill_bundle,
    resolve_skill_catalog,
)
from .base import AgentSlot, SwarmTopology, TopologyState

__all__ = [
    "MAX_STARTUP_BRIEF_BYTES",
    "SlotContextBundle",
    "build_builtin_skill",
    "build_slot_context_bundle",
    "default_topology_skills",
    "materialize_sandbox_skill_scripts",
]

MAX_STARTUP_BRIEF_BYTES = 1536


def build_builtin_skill(
    *,
    name: str,
    description: str,
    body_markdown: str,
    roles: Sequence[str] = ("*",),
    extra_files: Sequence[tuple[str, str]] = (),
    namespace: SkillNamespace = SkillNamespace.TOPOLOGY,
) -> SkillBundle:
    """Construct an immutable in-memory ``SkillBundle`` with computed SHA-256 provenance."""
    roles_csv = ", ".join(roles)
    skill_md = (
        f"---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"roles: [{roles_csv}]\n"
        f"---\n\n"
        f"{body_markdown.strip()}\n"
    )
    files_map: dict[str, str] = {"SKILL.md": skill_md}
    for rel_path, text in extra_files:
        files_map[rel_path.strip().lstrip("/")] = text
    return build_skill_bundle(namespace, files_map, source=f"builtin:{namespace.value}/{name}")


def default_topology_skills(topology_name: str = "swarm") -> tuple[SkillBundle, ...]:
    """Return baseline role-scoped coordination skills shared by multi-agent topologies."""
    return (
        build_builtin_skill(
            name="board-hygiene",
            description="Claim hypotheses before editing, post concise verified findings, and record dead ends.",
            roles=("*",),
            body_markdown=(
                f"# Board Hygiene (`{topology_name}`)\n\n"
                "1. Inspect `swarm://board/claims` and `swarm://board/dead-ends` before starting an edit.\n"
                "2. Call `swarm_claim_work` with a short hypothesis key so peers do not duplicate your branch.\n"
                "3. Run `swarm_check_candidate` ($0) before `swarm_evaluate_train`.\n"
                "4. Post verified gains via `swarm_post_finding` and failed hypotheses via `swarm_record_dead_end`."
            ),
        ),
        build_builtin_skill(
            name="synthesizer",
            description="Combine non-overlapping mechanisms from top contenders without regressing constraints.",
            roles=("synthesizer", "coordinator"),
            body_markdown=(
                "# Synthesizer Playbook\n\n"
                "1. Read `swarm://lineage/champion` and `swarm://lineage/contenders`.\n"
                "2. Isolate orthogonal mechanisms across the #1 and #2 contenders.\n"
                "3. Validate write-mask and format rules with `swarm_check_candidate` before train evaluation."
            ),
            extra_files=(
                (
                    "references/merge-checklist.md",
                    "# Contender Merge Checklist\n- Preserve sensor constraints.\n- Verify train delta > commit_delta_min.\n",
                ),
            ),
        ),
        build_builtin_skill(
            name="verifier",
            description="Diagnose lowest-scoring train/validation failure modes and tighten edge-case handling.",
            roles=("verifier",),
            body_markdown=(
                "# Verifier Playbook\n\n"
                "1. Call `swarm_inspect_failures` to inspect search-split failure traces (`final_test` is sealed).\n"
                "2. Check `swarm://contract/constraints` for sensor thresholds and guardrails.\n"
                "3. Ship minimal targeted fixes and record confirmed root causes via `swarm_post_finding`."
            ),
        ),
        build_builtin_skill(
            name="monitor",
            description="Track wave convergence, dead-end density, and budget wrap-up pressure.",
            roles=("monitor",),
            body_markdown=(
                "# Monitor Playbook\n\n"
                "1. Read `swarm://run/budget` and `swarm://board/findings`.\n"
                "2. Flag duplicate claims or stalled waves so the next wave reallocates roles cleanly."
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class SlotContextBundle:
    """Capability-attenuated context projection for one ``AgentSlot`` (`slot_scope ⊆ plan`)."""

    run_id: str
    slot_tag: str
    role: str
    wave_num: int
    mutable_levers: tuple[str, ...]
    allow_harness: bool
    frozen_paths: tuple[str, ...]
    cost_budget_usd_micros: int
    wall_seconds_max: int
    eval_calls_max: Optional[int]
    allow_web_search: bool
    allow_index_search: bool
    index_deep_max_charge_usd_micros: int
    allow_shell_in_sandbox: bool
    allow_skill_scripts: bool
    allow_context_files: bool
    allow_context_search: bool
    context_files: tuple[str, ...]
    context_bytes_max: int
    question_mode: str
    questions_remaining: int
    visible_skills: tuple[SkillBundle, ...]
    skill_index: tuple[Mapping[str, str], ...]
    startup_brief: str

    def __post_init__(self) -> None:
        encoded = self.startup_brief.encode("utf-8")
        if len(encoded) > MAX_STARTUP_BRIEF_BYTES:
            raise ValueError(
                f"SlotContextBundle.startup_brief exceeds {MAX_STARTUP_BRIEF_BYTES} bytes "
                f"(got {len(encoded)} bytes)"
            )

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "slot_tag": self.slot_tag,
            "role": self.role,
            "wave_num": self.wave_num,
            "mutable_levers": list(self.mutable_levers),
            "allow_harness": self.allow_harness,
            "frozen_paths": list(self.frozen_paths),
            "cost_budget_usd_micros": self.cost_budget_usd_micros,
            "wall_seconds_max": self.wall_seconds_max,
            "eval_calls_max": self.eval_calls_max,
            "allow_web_search": self.allow_web_search,
            "allow_index_search": self.allow_index_search,
            "index_deep_max_charge_usd_micros": self.index_deep_max_charge_usd_micros,
            "allow_shell_in_sandbox": self.allow_shell_in_sandbox,
            "allow_skill_scripts": self.allow_skill_scripts,
            "allow_context_files": self.allow_context_files,
            "allow_context_search": self.allow_context_search,
            "context_files": list(self.context_files),
            "context_bytes_max": self.context_bytes_max,
            "question_mode": self.question_mode,
            "questions_remaining": self.questions_remaining,
            "skill_index": [dict(entry) for entry in self.skill_index],
            "startup_brief": self.startup_brief,
        }


def _render_compact_startup_brief(
    *,
    slot: AgentSlot,
    wave_num: int,
    primary_metric: str,
    direction: str,
    mutable_levers: Sequence[str],
    wall_seconds_max: int,
    cost_budget_usd_micros: int,
    champion_score: float,
    skill_index: Sequence[Mapping[str, str]],
) -> str:
    levers_txt = ", ".join(mutable_levers[:6]) if mutable_levers else "program-default"
    if len(mutable_levers) > 6:
        levers_txt += f" (+{len(mutable_levers) - 6} more)"
    budget_usd = cost_budget_usd_micros / 1_000_000.0
    lines = [
        f"# Slot `{slot.tag}` (`@{slot.role}`, Wave {wave_num})",
        f"- Objective: `{direction}` `{primary_metric}` (current champion: `{champion_score:.4f}`)",
        f"- Levers: `{levers_txt}` | Budget: `${budget_usd:.2f}` / `{wall_seconds_max}s`",
        "- Pull details on demand via MCP (`swarm://contract/*`, `swarm://run/budget`, `swarm://lineage/champion`, `swarm://board/*`).",
    ]
    if skill_index:
        lines.append("- Skills (`swarm_skill_read` or `prompts/get`):")
        for entry in skill_index[:8]:
            desc = str(entry["description"])
            if len(desc) > 72:
                desc = desc[:69] + "..."
            lines.append(f"  - `{entry['skill_id']}`: {desc}")
        if len(skill_index) > 8:
            lines.append(f"  - `+{len(skill_index) - 8} more` in `swarm://skills/catalog`")
    brief = "\n".join(lines) + "\n"
    raw = brief.encode("utf-8")
    if len(raw) <= MAX_STARTUP_BRIEF_BYTES:
        return brief
    suffix = "\n- See `swarm://skills/catalog`.\n"
    budget = max(0, MAX_STARTUP_BRIEF_BYTES - len(suffix.encode("utf-8")))
    trimmed = raw[:budget].decode("utf-8", errors="ignore").rsplit("\n", 1)[0]
    return trimmed + suffix


def build_slot_context_bundle(
    topology: SwarmTopology,
    slot: AgentSlot,
    plan: ResolvedRunPlan,
    state: TopologyState,
    *,
    wave_num: int = 1,
    run_id: str = "local",
    narrowed_levers: Optional[Sequence[str]] = None,
    allow_harness_override: Optional[bool] = None,
    questions_asked: int = 0,
) -> SlotContextBundle:
    """Project an attenuated ``SlotContextBundle`` enforcing `slot_scope ⊆ ResolvedRunPlan`."""
    plan_levers = tuple(plan.write_mask.mutable_levers or ())
    locked_levers = tuple(plan.write_mask.locked_levers or ())
    if narrowed_levers is not None:
        req_levers = tuple(str(x) for x in narrowed_levers)
        if any(lv in locked_levers for lv in req_levers):
            raise ValueError(
                f"authority_widening_refused: slot {slot.tag!r} requested locked levers {sorted(set(req_levers) & set(locked_levers))}"
            )
        if plan_levers and not set(req_levers).issubset(set(plan_levers)):
            widened = sorted(set(req_levers) - set(plan_levers))
            raise ValueError(
                f"authority_widening_refused: slot {slot.tag!r} requested levers {widened} outside ResolvedRunPlan.write_mask"
            )
        eff_levers = req_levers
    else:
        eff_levers = plan_levers

    if allow_harness_override is True and not plan.write_mask.allow_harness:
        raise ValueError(
            f"authority_widening_refused: slot {slot.tag!r} cannot enable allow_harness when plan.write_mask.allow_harness is False"
        )
    eff_harness = (
        bool(allow_harness_override)
        if allow_harness_override is not None
        else bool(plan.write_mask.allow_harness)
    )

    slot_micros = max(0, int(round(float(slot.cost_budget_usd) * 1_000_000)))
    eff_cost_micros = (
        min(slot_micros, plan.cost_usd_max_micros)
        if plan.cost_usd_max_micros > 0
        else slot_micros
    )
    eff_wall_sec = min(max(1, int(slot.timeout_sec)), max(1, int(plan.wall_time_seconds_max)))

    topo_skills = topology.declare_skills()
    caller_skills = tuple(s for s in plan.skills if s.namespace is SkillNamespace.CALLER)
    existing_topo = tuple(s for s in plan.skills if s.namespace is SkillNamespace.TOPOLOGY)
    merged_topo = topo_skills if topo_skills else existing_topo
    allow_override = bool(
        plan.request.execution_override
        and plan.request.execution_override.allow_topology_skill_override
    )
    all_skills, skill_violations = resolve_skill_catalog(
        bundles=caller_skills,
        topology_skills=merged_topo,
        allow_topology_override=allow_override,
        allow_scripts=plan.allow_skill_scripts,
        allow_shell_in_sandbox=plan.allow_shell_in_sandbox,
    )
    if skill_violations:
        first = skill_violations[0]
        raise ValueError(f"{first.code}: {first.message}")

    visible = tuple(bundle for bundle in all_skills if bundle.matches_role(slot.role))
    index = tuple(
        {"skill_id": bundle.skill_id, "description": bundle.description}
        for bundle in visible
    )

    aff = plan.request.affordances
    ctx_aff = aff.context if aff is not None else None
    ctx_files = tuple(ctx_aff.files) if (ctx_aff is not None and ctx_aff.files) else ()
    ctx_bytes_max = int(ctx_aff.bytes_max) if (ctx_aff is not None and ctx_aff.bytes_max) else 262_144
    allow_ctx_files = len(ctx_files) > 0
    allow_ctx_search = bool(allow_ctx_files and ctx_aff is not None and ctx_aff.allow_search)

    q_mode = plan.question_mode.value
    q_max = int(plan.questions_max or 0)
    q_rem = 0 if q_mode == "autonomous" else max(0, q_max - max(0, int(questions_asked)))

    primary_metric = str(plan.objectives.primary or "reward")
    direction = "maximize"
    if plan.objectives.metrics:
        matched = next(
            (m for m in plan.objectives.metrics if m.sensor_id == primary_metric),
            plan.objectives.metrics[0],
        )
        direction = matched.direction.value

    brief = _render_compact_startup_brief(
        slot=slot,
        wave_num=wave_num,
        primary_metric=primary_metric,
        direction=direction,
        mutable_levers=eff_levers,
        wall_seconds_max=eff_wall_sec,
        cost_budget_usd_micros=eff_cost_micros,
        champion_score=float(state.champion_score),
        skill_index=index,
    )

    return SlotContextBundle(
        run_id=run_id,
        slot_tag=slot.tag,
        role=slot.role,
        wave_num=wave_num,
        mutable_levers=eff_levers,
        allow_harness=eff_harness,
        frozen_paths=locked_levers,
        cost_budget_usd_micros=eff_cost_micros,
        wall_seconds_max=eff_wall_sec,
        eval_calls_max=plan.evaluations_max,
        allow_web_search=bool(plan.allow_web_search),
        allow_index_search=bool(plan.allow_index_search),
        index_deep_max_charge_usd_micros=_attenuate_index_deep_cap(
            int(plan.index_deep_max_charge_usd_micros), eff_cost_micros
        ),
        allow_shell_in_sandbox=bool(plan.allow_shell_in_sandbox),
        allow_skill_scripts=bool(plan.allow_skill_scripts and plan.allow_shell_in_sandbox),
        allow_context_files=allow_ctx_files,
        allow_context_search=allow_ctx_search,
        context_files=ctx_files,
        context_bytes_max=ctx_bytes_max,
        question_mode=q_mode,
        questions_remaining=q_rem,
        visible_skills=visible,
        skill_index=index,
        startup_brief=brief,
    )


# Core refuses a Deep maximum charge below $0.25 (index-tariff-2026-12-02).
_INDEX_DEEP_MIN_CHARGE_USD_MICROS = 250_000


def _attenuate_index_deep_cap(plan_cap_micros: int, slot_cost_micros: Optional[int]) -> int:
    """Narrow the plan's Deep cap to the slot budget (`slot_scope ⊆ plan`).

    ``plan_cap_micros <= 0`` disables Deep. ``slot_cost_micros == 0`` imposes no additional
    per-slot cap (keeps the plan cap), whereas ``None`` or a negative budget disables Deep.
    """
    if plan_cap_micros <= 0 or slot_cost_micros is None or slot_cost_micros < 0:
        return 0
    cap = min(plan_cap_micros, slot_cost_micros) if slot_cost_micros > 0 else plan_cap_micros
    return cap if cap >= _INDEX_DEEP_MIN_CHARGE_USD_MICROS else 0


def materialize_sandbox_skill_scripts(
    skills: Sequence[SkillBundle],
    sandbox_workspace: Path,
    *,
    allow_skill_scripts: bool,
    allow_shell_in_sandbox: bool,
) -> tuple[Path, ...]:
    """Materialize `0500` read/execute skill scripts inside an isolated sandbox workspace ONLY when authorized."""
    if not (allow_skill_scripts and allow_shell_in_sandbox):
        return ()
    ws_root = sandbox_workspace.resolve()
    skills_root = ws_root / ".skills"
    mounted: list[Path] = []
    for bundle in skills:
        for entry in bundle.files:
            if not entry.is_script:
                continue
            dest = (skills_root / bundle.namespace.value / bundle.name / entry.rel_path).resolve()
            if not dest.is_relative_to(skills_root):
                raise ValueError(f"Refusing out-of-sandbox skill script path: {entry.rel_path!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                os.chmod(dest, 0o700)
            dest.write_bytes(entry.content.encode("utf-8"))
            os.chmod(dest, 0o500)
            mounted.append(dest)
    return tuple(mounted)
