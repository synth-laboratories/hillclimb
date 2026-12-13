"""`agy-inspired@0.3.0`: True AGY `fork` (`codex exec resume`) + zero-bloat briefs + hybrid fresh/warm R2."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..pricing import DEFAULT_AUTORESEARCH_MODEL
from .base import AgentOutcome, AgentSlot, SwarmTopology, TopologyState
from .lane_diversity import (
    LaneDiversityConfig,
    SwarmDiversityMode,
    advance_lane_turn,
    build_lane_diversity_config,
    parse_lane_diversity_config,
    resolve_cold_slot_parent,
    resolve_initial_slot_seed,
    select_cold_peer,
    select_wave_peer,
)
from .lane_diversity import select_legacy_peer_branch as _select_peer_branch  # noqa: F401
from .slot_context import build_builtin_skill, default_topology_skills

if TYPE_CHECKING:
    from ...request.skills import SkillBundle

__all__ = ["AgyInspiredTopology"]

_FORK_DIRECTIONS: tuple[str, ...] = (
    "advancing the next bottleneck or unsolved subset of evaluation cases",
    "eliminating the highest-impact failure modes and edge-case regressions",
    "improving search, control flow, retrieval, or recovery on stalled cases",
    "making a high-ceiling structural refactor of the candidate logic and efficiency",
)

_NOTE_MAX_CHARS = 200
_RUNNER_UP_SNAPSHOT_MAX_CHARS = 4500
# Schedule a callback-mode top-2 crossover on the secondary lane every N waves once a distinct runner-up exists,
# independent of the narrower 15% `_is_close_runner_up` warm-fork branch threshold.
_CALLBACK_SYNTH_EVERY_N_WAVES = 2


def _is_minimize(state: TopologyState) -> bool:
    return bool(state.config.options.get("minimize", False))


def _is_better(candidate: float, reference: float, *, minimize: bool) -> bool:
    return candidate < reference if minimize else candidate > reference


def _is_strong_primary(primary_score: float, champ_score: float, *, minimize: bool) -> bool:
    margin = 0.10 * max(abs(champ_score), 1e-9)
    if minimize:
        return primary_score <= champ_score + margin
    return primary_score >= champ_score - margin


def _format_score(score: float | None) -> str:
    return "none" if score is None else f"{float(score):.4g}"


def _format_score_delta(runner_score: float, reference_score: float) -> str:
    return f"{runner_score - reference_score:+.4g}"


def _bounded_code_snapshot(code: str, *, max_chars: int = _RUNNER_UP_SNAPSHOT_MAX_CHARS) -> str:
    if len(code) <= max_chars:
        return code
    template = "\n... [truncated {omitted} chars]"
    omitted = len(code) - max_chars
    head_len = max(0, max_chars - len(template.format(omitted=omitted)))
    omitted = len(code) - head_len
    marker = template.format(omitted=omitted)
    head_len = max(0, max_chars - len(marker))
    return code[:head_len] + marker


def _build_runner_up_synthesis_block(
    runner_up: AgentOutcome,
    champ_score: float | None,
    *,
    minimize: bool,
) -> str:
    """Format a bounded, domain-neutral crossover brief comparing the runner-up against the incumbent."""
    assert runner_up.policy_code is not None
    r_txt = _format_score(runner_up.score)
    c_txt = _format_score(champ_score)
    delta_txt = (
        f", delta vs champion `{c_txt}`: `{_format_score_delta(float(runner_up.score), float(champ_score))}`"
        if runner_up.score is not None and champ_score is not None
        else ""
    )
    direction_txt = "lower is better" if minimize else "higher is better"
    note_txt = _outcome_notes(runner_up)
    snippet = _bounded_code_snapshot(runner_up.policy_code, max_chars=_RUNNER_UP_SNAPSHOT_MAX_CHARS)
    return (
        "Compare the runner-up branch below against the incumbent parent; combine complementary "
        "working mechanisms from both rather than repeating rejected attempts or blindly discarding "
        "the champion's strengths.\n\n"
        f"### Runner-Up Branch (`{runner_up.tag}`, score: `{r_txt}`{delta_txt}; {direction_txt}){note_txt}\n"
        f"```\n{snippet}\n```"
    )


def _callback_synth_due(
    last_turn: object,
    current_turn: int,
    peer_branch: AgentOutcome | None,
) -> bool:
    if peer_branch is None or not peer_branch.policy_code:
        return False
    if not isinstance(last_turn, int) or isinstance(last_turn, bool):
        return True
    return (current_turn - last_turn) >= _CALLBACK_SYNTH_EVERY_N_WAVES


def _clip_text(value: str | None, *, max_chars: int = _NOTE_MAX_CHARS) -> str:
    if not value:
        return ""
    compact = " ".join(value.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1] + "…"


def _outcome_notes(outcome: AgentOutcome, *, max_chars: int = _NOTE_MAX_CHARS) -> str:
    parts: list[str] = []
    reason = _clip_text(outcome.rejection_reason, max_chars=max_chars)
    if reason:
        parts.append(f"rejected: {reason}")
    summary = _clip_text(outcome.summary, max_chars=max_chars)
    if summary and summary != reason:
        parts.append(f"summary: {summary}")
    return f" — {'; '.join(parts)}" if parts else ""


def _cooled_models(state: TopologyState) -> set[str]:
    cooldown_map = state.meta.get("model_cooldown_until")
    if not isinstance(cooldown_map, Mapping):
        return set()
    now_m = time.monotonic()
    return {
        str(model)
        for model, until_ts in cooldown_map.items()
        if isinstance(until_ts, (int, float)) and not isinstance(until_ts, bool) and until_ts > now_m
    }


def _distinct_top_branches(
    outcomes: list[AgentOutcome],
    *,
    limit: int = 3,
    minimize: bool = False,
) -> list[AgentOutcome]:
    ranked = sorted(
        (o for o in outcomes if o.score is not None and o.policy_code and o.policy_code.strip()),
        key=lambda o: float(o.score),  # type: ignore[arg-type]
        reverse=not minimize,
    )
    seen_code: set[str] = set()
    distinct: list[AgentOutcome] = []
    for o in ranked:
        sig = (o.policy_code or "").strip()
        if sig in seen_code:
            continue
        seen_code.add(sig)
        distinct.append(o)
        if len(distinct) >= limit:
            break
    return distinct


def _is_close_runner_up(distinct: list[AgentOutcome]) -> bool:
    if len(distinct) < 2:
        return False
    champ_score = distinct[0].score
    runner_score = distinct[1].score
    if champ_score is None or runner_score is None:
        return False
    return abs(float(champ_score) - float(runner_score)) <= 0.15 * max(abs(float(champ_score)), 1e-9)


def _write_board_markdown(state: TopologyState) -> None:
    raw_dir = state.meta.get("output_dir")
    if not raw_dir:
        return
    out_dir = Path(str(raw_dir))
    if not out_dir.is_dir():
        return
    entries = state.meta.get("board_entries")
    if not isinstance(entries, list):
        return
    lines = [
        "# AGY-Inspired Swarm Board (`agy-inspired@0.4.0` — Temper Continuous Pool + Conversation Forking)",
        "",
        f"- **Current Champion:** `{_format_score(state.champion_score)}` (`{state.champion_tag or 'none'}`)",
        f"- **Completed Outcomes:** `{len(state.outcomes)}`",
        "",
        "## Thread",
        "",
    ]
    for item in entries:
        lines.append(str(item))
        lines.append("")
    try:
        (out_dir / "SWARM_BOARD.md").write_text("\n".join(lines), encoding="utf-8")
    except OSError:
        pass


class AgyInspiredTopology(SwarmTopology):
    """AGY-inspired v0.4: async continuous rolling pool + live `codex exec resume` forking + shared board."""

    name = "agy-inspired"
    version = "0.4.0"
    supports_continuous_pool: bool = True
    description = (
        "AGY-inspired v0.4 swarm: event-driven continuous rolling worker pool (zero wave barriers), "
        "staggered startup, shared public SWARM_BOARD.md, and immediate `codex exec resume` forking "
        "from the live champion/runner-up as soon as any actor settles."
    )

    def __init__(
        self,
        *,
        swarm_diversity_mode: SwarmDiversityMode | str | None = None,
        diversity_config: LaneDiversityConfig | None = None,
    ) -> None:
        self._diversity_config = build_lane_diversity_config(
            swarm_diversity_mode=swarm_diversity_mode, diversity_config=diversity_config
        )

    @property
    def diversity_config(self) -> LaneDiversityConfig:
        return self._diversity_config

    @property
    def semantics_version(self) -> str:
        return self._diversity_config.semantics_version

    def resolve_diversity_config(self, options: Mapping[str, object] | None = None) -> LaneDiversityConfig:
        return parse_lane_diversity_config(options, base=self._diversity_config)

    def configured(self, options: Mapping[str, object] | None = None) -> AgyInspiredTopology:
        return self if not options else AgyInspiredTopology(diversity_config=self.resolve_diversity_config(options))

    def declare_skills(self) -> tuple[SkillBundle, ...]:
        base = default_topology_skills(self.name)
        fork_skill = build_builtin_skill(
            name="fork-author",
            description="Push bold orthogonal improvements on a warm-resumed branch without repeating dead ends.",
            roles=("fork-author", "fresh-author", "author"),
            body_markdown=(
                "# AGY Fork-Author Playbook\n\n"
                "1. Inspect `swarm://board/dead-ends` and `swarm://lineage/champion`.\n"
                "2. Claim one orthogonal direction via `swarm_claim_work`.\n"
                "3. Validate edits with `swarm_check_candidate` before `swarm_evaluate_train`."
            ),
        )
        return (*base, fork_skill)

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        diversity = self.resolve_diversity_config(state.config.options)
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        base_idx = (step - 1) * workers
        board_entries = state.meta.setdefault("board_entries", [])

        cooled_models = _cooled_models(state)
        if step == 1:
            models = state.config.models or (DEFAULT_AUTORESEARCH_MODEL,)
            healthy_models = tuple(m for m in models if m not in cooled_models) or models
            slots = [
                AgentSlot(
                    tag=f"r1-w{w + 1}",
                    role="author",
                    model=healthy_models[(base_idx + w) % len(healthy_models)],
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget,
                    seed_policy_code=None,
                    extra_context="",
                )
                for w in range(workers)
            ]
            if isinstance(board_entries, list):
                board_entries.append(
                    f"### Step 1 — `@coordinator`\n"
                    f"Zero-bloat unconstrained exploration across {workers} parallel authors."
                )
                _write_board_markdown(state)
            return slots

        minimize = _is_minimize(state)
        distinct = _distinct_top_branches(state.outcomes, limit=3, minimize=minimize)
        primary = distinct[0] if distinct else None
        runner_up = distinct[1] if len(distinct) >= 2 else None
        close_runner = _is_close_runner_up(distinct)
        mins = state.config.agent_timeout_sec / 60.0

        can_fork_primary = bool(
            primary and primary.session_id and primary.session_jsonl_path and primary.model not in cooled_models
        )
        can_fork_runner = bool(
            runner_up and runner_up.session_id and runner_up.session_jsonl_path and runner_up.model not in cooled_models
        )
        warm_target = max(1, workers // 2) if can_fork_primary else 0

        slots: list[AgentSlot] = []
        roster_lines: list[str] = []
        raw_kb = str(state.meta.get("knowledge_brief") or "").strip()
        kb_block = (
            f"\n\n### Verified Swarm Knowledge from Step {step - 1} (Do Not Rediscover/Repeat)\n{raw_kb[:1200]}"
            if raw_kb
            else ""
        )

        for idx in range(warm_target):
            assert primary is not None
            p_txt = _format_score(primary.score)
            goal_phrase = (
                f"achieve a score strictly below {p_txt}"
                if minimize
                else f"strictly beat {p_txt}"
            )
            if idx == 0 and runner_up is not None and runner_up.policy_code:
                parent = primary
                role = "synthesizer"
                tag = f"r{step}-synt{idx + 1}"
                synth_block = _build_runner_up_synthesis_block(runner_up, primary.score, minimize=minimize)
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_txt} session). "
                    f"You have a fresh {mins:.1f}-minute window with your champion candidate artifact.\n"
                    f"Run the configured evaluator on your merged candidate and keep iterating until you {goal_phrase}.\n\n"
                    f"{synth_block}"
                )
            elif idx == 1 and warm_target >= 2:
                parent = primary
                role = "verifier"
                tag = f"r{step}-veri{idx + 1}"
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_txt} session). "
                    f"You have a fresh {mins:.1f}-minute window with your champion candidate artifact.\n"
                    f"Run the configured evaluator on your weakest evaluation cases, "
                    f"fix the biggest concrete failure modes without repeating dead ends you already tested, "
                    f"and keep pushing until you {goal_phrase}!"
                )
            elif idx == warm_target - 1 and close_runner and can_fork_runner and runner_up is not None:
                parent = runner_up
                role = "fork-author"
                tag = f"r{step}-fork{idx + 1}"
                r_txt = _format_score(runner_up.score)
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {r_txt} session; "
                    f"global leader is {p_txt}). You have a fresh {mins:.1f}-minute window.\n"
                    f"Do NOT repeat dead ends you already tried — push a bold structural improvement on your "
                    f"candidate artifact and keep iterating with the configured evaluator until you {goal_phrase}!"
                )
            else:
                parent = primary
                role = "fork-author"
                tag = f"r{step}-fork{idx + 1}"
                direction = _FORK_DIRECTIONS[(idx - 2) % len(_FORK_DIRECTIONS)]
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_txt} session). "
                    f"You have a fresh {mins:.1f}-minute window with your champion candidate artifact.\n"
                    f"Do NOT repeat dead ends you already tested — push a bold improvement focused on {direction}, "
                    f"verify every edit with the configured evaluator, and keep iterating until you {goal_phrase}!"
                )

            slot_model = parent.model or state.pick_model(base_idx + idx)
            slots.append(
                AgentSlot(
                    tag=tag,
                    role=role,
                    model=slot_model,
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget * (1.25 if role == "synthesizer" else 1.0),
                    seed_policy_code=parent.policy_code,
                    extra_context="",
                    fork_session_id=parent.session_id,
                    fork_session_jsonl=parent.session_jsonl_path,
                    resume_prompt=r_prompt + kb_block,
                )
            )
            roster_lines.append(
                f"- `{tag}` (`{role}`, **warm-resume** from `{parent.tag}` `{_format_score(parent.score)}`, model=`{slot_model.split('/')[-1]}`)"
            )

        champ_txt = _format_score(state.champion_score)
        board_ctx = (
            f"### Global Champion ({champ_txt} by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else ""
        )
        if kb_block:
            board_ctx = (board_ctx + kb_block).strip()
        models = state.config.models or (DEFAULT_AUTORESEARCH_MODEL,)
        healthy_models = tuple(m for m in models if m not in cooled_models) or models
        model_counts = {m: sum(1 for s in slots if s.model == m) for m in healthy_models}
        peer_branch = select_wave_peer(distinct, state.champion_code, config=diversity) if warm_target == 0 else None
        callback_synth = warm_target == 0 and _callback_synth_due(
            state.meta.get("last_callback_synth_step"), step, peer_branch
        )
        synth_worker_idx = (0 if workers == 1 else 1) if callback_synth else -1
        if callback_synth:
            state.meta["last_callback_synth_step"] = step
        ref_score = (
            primary.score
            if (primary is not None and primary.score is not None and state.champion_tag in (None, "none", primary.tag))
            else state.champion_score
        )
        ref_txt = _format_score(ref_score)
        cold_goal = (
            f"achieve a score strictly below {ref_txt}"
            if minimize
            else f"strictly beat {ref_txt}"
        )
        for w in range(warm_target, workers):
            picked = min(healthy_models, key=lambda m: (model_counts.get(m, 0), healthy_models.index(m)))
            model_counts[picked] = model_counts.get(picked, 0) + 1
            if warm_target > 0:
                role = "fresh-author"
                tag = f"r{step}-fresh{w + 1}"
                slot_extra = board_ctx
                slot_budget = budget
            elif w == synth_worker_idx and peer_branch is not None and peer_branch.policy_code:
                role = "synthesizer"
                tag = f"r{step}-synt{w + 1}"
                synth_block = _build_runner_up_synthesis_block(peer_branch, ref_score, minimize=minimize)
                role_brief = (
                    f"Swarm Step {step} synthesis slot `{tag}` building on champion "
                    f"`{state.champion_tag or 'seed'}` (@ {ref_txt}).\n"
                    f"Validate the combined candidate artifact with the configured evaluator and {cold_goal}.\n\n"
                    f"{synth_block}"
                )
                slot_extra = "\n\n".join(part for part in (role_brief, board_ctx) if part)
                slot_budget = budget * 1.25
            elif w > 0 and (workers == 2 or w % 2 == 1):
                role = "verifier"
                tag = f"r{step}-veri{w + 1}"
                role_brief = (
                    f"Swarm Step {step} verification slot `{tag}` starting from champion "
                    f"`{state.champion_tag or 'seed'}` (@ {ref_txt}).\n"
                    f"Focus on the weakest evaluation cases and concrete failure modes without repeating prior "
                    f"dead ends, refine the candidate artifact, validate with the configured evaluator, "
                    f"and {cold_goal}."
                )
                slot_extra = "\n\n".join(part for part in (role_brief, board_ctx) if part)
                slot_budget = budget
            else:
                role = "author"
                tag = f"r{step}-w{w + 1}"
                direction = _FORK_DIRECTIONS[(step + w) % len(_FORK_DIRECTIONS)]
                role_brief = (
                    f"Swarm Step {step} exploration slot `{tag}` starting from champion "
                    f"`{state.champion_tag or 'seed'}` (@ {ref_txt}).\n"
                    f"Push a bold orthogonal improvement on the candidate artifact focused on: {direction}. "
                    f"Validate with the configured evaluator and {cold_goal}."
                )
                slot_extra = "\n\n".join(part for part in (role_brief, board_ctx) if part)
                slot_budget = budget
            slots.append(
                AgentSlot(
                    tag=tag,
                    role=role,
                    model=picked,
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=slot_budget,
                    seed_policy_code=state.champion_code,
                    extra_context=slot_extra,
                )
            )
            roster_lines.append(
                f"- `{tag}` (`{role}`, **cold-start** from champion `{ref_txt}`, model=`{picked.split('/')[-1]}`)"
            )

        if isinstance(board_entries, list):
            board_entries.append(
                f"### Step {step} — `@coordinator` (hybrid: {warm_target} warm-resume + {workers - warm_target} fresh)\n"
                + "\n".join(roster_lines)
            )
            _write_board_markdown(state)
        return slots

    def on_step_complete(
        self,
        step: int,
        step_outcomes: list[AgentOutcome],
        state: TopologyState,
    ) -> None:
        if not step_outcomes:
            return
        minimize = _is_minimize(state)
        scored = [o for o in step_outcomes if o.score is not None]
        board_entries = state.meta.setdefault("board_entries", [])
        if not scored:
            if isinstance(board_entries, list):
                board_entries.append(
                    f"### Step {step} Results — `@monitor`\n"
                    f"- No scored outcomes ({len(step_outcomes)} attempts) | "
                    f"Global champion: `{_format_score(state.champion_score)}`"
                )
                _write_board_markdown(state)
            return
        extrema = min if minimize else max
        extrema_label = "min" if minimize else "max"
        best = extrema(scored, key=lambda o: float(o.score))  # type: ignore[arg-type]
        diag_map = state.meta.get("step_diagnostics")
        diag = diag_map if isinstance(diag_map, Mapping) else {}
        resumed_scores = [
            float(o.score)  # type: ignore[arg-type]
            for o in scored
            if isinstance(diag.get(o.tag), Mapping) and diag[o.tag].get("forked_from_session")
        ]
        fresh_scores = [
            float(o.score)  # type: ignore[arg-type]
            for o in scored
            if not (isinstance(diag.get(o.tag), Mapping) and diag[o.tag].get("forked_from_session"))
        ]
        split_note = ""
        if resumed_scores and fresh_scores:
            split_note = (
                f"\n- Warm-resume ({len(resumed_scores)}): mean=`{_format_score(sum(resumed_scores)/len(resumed_scores))}`, "
                f"{extrema_label}=`{_format_score(extrema(resumed_scores))}` | "
                f"Fresh ({len(fresh_scores)}): mean=`{_format_score(sum(fresh_scores)/len(fresh_scores))}`, "
                f"{extrema_label}=`{_format_score(extrema(fresh_scores))}`"
            )
        if isinstance(board_entries, list):
            board_entries.append(
                f"### Step {step} Results — `@monitor`\n"
                f"- Best in wave: `{best.tag}` (`{best.role}`, `{best.model.split('/')[-1]}`) "
                f"= `{_format_score(best.score)}` | Global champion: `{_format_score(state.champion_score)}`"
                f"{split_note}"
            )
            _write_board_markdown(state)

    def plan_next_slot(
        self,
        slot_index: int,
        worker_lane: int,
        state: TopologyState,
    ) -> AgentSlot:
        """AGY event-driven slot dispatch for `worker_lane` (1..W) with zero wave barriers."""
        diversity = self.resolve_diversity_config(state.config.options)
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        lane_turn = advance_lane_turn(state.meta, worker_lane=worker_lane, slot_index=slot_index, workers=workers)
        tag = f"r{lane_turn}-w{worker_lane}"
        board_entries = state.meta.setdefault("board_entries", [])
        mins = state.config.agent_timeout_sec / 60.0
        cooled_models = _cooled_models(state)

        def _pick_healthy(index: int) -> str:
            picked_model = state.pick_model(index)
            if picked_model in cooled_models and state.config.models:
                healthy = [m for m in state.config.models if m not in cooled_models]
                if healthy:
                    return healthy[index % len(healthy)]
            return picked_model

        if slot_index < workers:
            initial_seed = resolve_initial_slot_seed(slot_index, state.meta, state.champion_code, config=diversity)
            slot = AgentSlot(
                tag=tag,
                role="author",
                model=_pick_healthy(slot_index),
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=initial_seed,
                extra_context="",
            )
            if isinstance(board_entries, list):
                board_entries.append(
                    f"- `@coordinator` -> `{tag}` (`worker-{worker_lane}`, initial explore, model=`{slot.model.split('/')[-1]}`)"
                )
                _write_board_markdown(state)
            return slot

        minimize = _is_minimize(state)
        distinct = _distinct_top_branches(state.outcomes, limit=2, minimize=minimize)
        primary = distinct[0] if distinct else None
        runner_up = distinct[1] if len(distinct) >= 2 else None

        # Only warm-fork when primary is within 10% of the global champion
        # and its model is not currently rate-limited (prevents 429 spin-loops on weak branches).
        primary_is_strong = bool(
            primary is not None
            and primary.score is not None
            and _is_strong_primary(float(primary.score), float(state.champion_score), minimize=minimize)
            and primary.model not in cooled_models
        )
        can_fork_primary = bool(primary_is_strong and primary and primary.session_id and primary.session_jsonl_path)
        refill_idx = max(0, slot_index - workers)
        # 2-in-3 refills warm-fork from the live champion (compounding gains), 1-in-3 cold-start fresh-author for diversity.
        use_warm_fork = can_fork_primary and (refill_idx % 3 != 2)

        raw_kb = str(state.meta.get("knowledge_brief") or "").strip()
        kb_block = (
            f"\n\n### Verified Swarm Knowledge (Do Not Repeat Dead Ends)\n{raw_kb[:1200]}"
            if raw_kb
            else ""
        )

        if use_warm_fork and primary is not None:
            p_txt = _format_score(primary.score)
            goal_phrase = (
                f"achieve a score strictly below {p_txt}"
                if minimize
                else f"strictly beat {p_txt}"
            )
            if runner_up is not None and runner_up.policy_code and (slot_index % 4 == 0):
                role = "synthesizer"
                synth_block = _build_runner_up_synthesis_block(runner_up, primary.score, minimize=minimize)
                r_prompt = (
                    f"AGY async continuation `{tag}` (forked live from `{primary.tag}` @ {p_txt}). "
                    f"You have a fresh {mins:.1f}-minute window.\n"
                    f"Validate the combined candidate artifact with the configured evaluator "
                    f"and {goal_phrase}.\n\n"
                    f"{synth_block}{kb_block}"
                )
            else:
                role = "fork-author"
                direction = _FORK_DIRECTIONS[slot_index % len(_FORK_DIRECTIONS)]
                r_prompt = (
                    f"AGY async continuation `{tag}` (forked live from `{primary.tag}` @ {p_txt}). "
                    f"You have a fresh {mins:.1f}-minute window.\n"
                    f"Push a bold orthogonal improvement on the candidate artifact focused on: {direction}. "
                    f"Validate with the configured evaluator and {goal_phrase}.{kb_block}"
                )
            slot = AgentSlot(
                tag=tag,
                role=role,
                model=primary.model,
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=primary.policy_code or state.champion_code,
                extra_context="",
                fork_session_id=primary.session_id,
                fork_session_jsonl=primary.session_jsonl_path,
                resume_prompt=r_prompt,
            )
            if isinstance(board_entries, list):
                board_entries.append(
                    f"- `@coordinator` -> `{tag}` (`worker-{worker_lane}`, `{role}`, **warm-fork** from `{primary.tag}`, model=`{slot.model.split('/')[-1]}`)"
                )
                _write_board_markdown(state)
            return slot

        ref_score = (
            primary.score
            if (primary is not None and primary.score is not None and state.champion_tag in (None, "none", primary.tag))
            else state.champion_score
        )
        champ_txt = _format_score(ref_score)
        goal_phrase = (
            f"achieve a score strictly below {champ_txt}"
            if minimize
            else f"strictly beat {champ_txt}"
        )
        board_ctx = (
            f"### Live Global Champion ({champ_txt} by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else ""
        )
        peer_branch = None if can_fork_primary else select_cold_peer(
            state.outcomes, distinct, state.champion_code, state.champion_tag, minimize=minimize, config=diversity
        )
        is_synth_lane = (workers == 1) or (worker_lane == 2)
        synth_due = is_synth_lane and _callback_synth_due(
            state.meta.get("last_callback_synth_turn"), lane_turn, peer_branch
        )
        slot_seed_code = state.champion_code
        board_parent = f"champion `{champ_txt}`"
        if can_fork_primary:
            role = "fresh-author"
            direction = _FORK_DIRECTIONS[slot_index % len(_FORK_DIRECTIONS)]
            role_brief = (
                f"Cold-start diversity branch `{tag}` starting from champion `{state.champion_tag or 'seed'}` "
                f"(@ {champ_txt}).\n"
                f"Explore an orthogonal direction on the candidate artifact focused on: {direction}. "
                f"Validate with the configured evaluator and {goal_phrase}."
            )
        elif synth_due and peer_branch is not None and peer_branch.policy_code:
            role = "synthesizer"
            state.meta["last_callback_synth_turn"] = lane_turn
            synth_block = _build_runner_up_synthesis_block(peer_branch, ref_score, minimize=minimize)
            role_brief = (
                f"Swarm synthesis slot `{tag}` building on champion `{state.champion_tag or 'seed'}` "
                f"(@ {champ_txt}).\n"
                f"Validate the combined candidate artifact with the configured evaluator and {goal_phrase}.\n\n"
                f"{synth_block}"
            )
        else:
            slot_seed_code, parent_desc, board_parent = resolve_cold_slot_parent(
                state.outcomes, worker_lane=worker_lane, lane_turn=lane_turn, workers=workers,
                champion_code=state.champion_code, champion_tag=state.champion_tag,
                champion_score=ref_score, champ_txt=champ_txt, state_meta=state.meta,
                minimize=minimize, config=diversity,
            )
            if (workers == 1 and lane_turn % 2 == 1) or (workers >= 2 and (worker_lane == 2 or worker_lane % 2 == 1 and worker_lane != 1)):
                role = "verifier"
                role_brief = (
                    f"Swarm verification slot `{tag}` {parent_desc}.\n"
                    f"Focus on the weakest evaluation cases and concrete failure modes without repeating prior "
                    f"dead ends, refine the candidate artifact, validate with the configured evaluator, "
                    f"and {goal_phrase}."
                )
            else:
                role = "author"
                direction = _FORK_DIRECTIONS[(lane_turn + slot_index) % len(_FORK_DIRECTIONS)]
                role_brief = (
                    f"Swarm exploration slot `{tag}` {parent_desc}.\n"
                    f"Push a bold orthogonal improvement on the candidate artifact focused on: {direction}. "
                    f"Validate with the configured evaluator and {goal_phrase}."
                )
        cold_ctx = "\n\n".join(part for part in (role_brief, board_ctx, kb_block.strip()) if part)
        picked = _pick_healthy(slot_index)
        slot = AgentSlot(
            tag=tag,
            role=role,
            model=picked,
            effort=state.config.effort,
            timeout_sec=state.config.agent_timeout_sec,
            cost_budget_usd=budget,
            seed_policy_code=slot_seed_code,
            extra_context=cold_ctx,
        )
        if isinstance(board_entries, list):
            board_entries.append(
                f"- `@coordinator` -> `{tag}` (`worker-{worker_lane}`, `{role}`, **cold-start** from {board_parent}, model=`{picked.split('/')[-1]}`)"
            )
            _write_board_markdown(state)
        return slot

    def on_slot_complete(
        self,
        outcome: AgentOutcome,
        state: TopologyState,
    ) -> None:
        """Immediately post settled outcome to the shared SWARM_BOARD.md (AGY-style)."""
        minimize = _is_minimize(state)
        board_entries = state.meta.setdefault("board_entries", [])
        note = _outcome_notes(outcome)
        if isinstance(board_entries, list):
            board_entries.append(
                f"- `{outcome.tag}` (`{outcome.role}`, `{outcome.model.split('/')[-1]}`) settled: "
                f"score=`{_format_score(outcome.score)}` ({outcome.status}, {outcome.wall_seconds:.1f}s) | "
                f"champion=`{_format_score(state.champion_score)}` (`{state.champion_tag or 'seed'}`){note}"
            )
            _write_board_markdown(state)
        sections: list[str] = []
        top_branches = _distinct_top_branches(state.outcomes, limit=3, minimize=minimize)
        if top_branches:
            top_lines = [
                f"- `{b.tag}` (`{b.role}`, `{b.model.split('/')[-1]}`): `{_format_score(b.score)}`{_outcome_notes(b)}"
                for b in top_branches
            ]
            sections.append("Top branches:\n" + "\n".join(top_lines))
        scored_outcomes = [o for o in state.outcomes if o.score is not None]
        if scored_outcomes:
            low_branches = sorted(
                scored_outcomes,
                key=lambda o: float(o.score),  # type: ignore[arg-type]
                reverse=minimize,
            )[:3]
            low_lines = [
                f"- `{b.tag}` (`{b.model.split('/')[-1]}`): `{_format_score(b.score)}` ({b.status}){_outcome_notes(b)}"
                for b in low_branches
                if _is_better(float(state.champion_score), float(b.score), minimize=minimize)  # type: ignore[arg-type]
            ]
            if low_lines:
                sections.append("Lower-scoring attempts (avoid regressions):\n" + "\n".join(low_lines))
        dead_ends = [
            o
            for o in reversed(state.outcomes)
            if o.score is None and (o.rejection_reason or o.summary or o.status in ("rejected", "failed", "disqualified"))
        ][:3]
        if dead_ends:
            dead_lines = [
                f"- `{b.tag}` (`{b.model.split('/')[-1]}`): `{b.status}`{_outcome_notes(b)}"
                for b in dead_ends
            ]
            sections.append("Rejected or failed attempts (avoid dead ends):\n" + "\n".join(dead_lines))
        if sections:
            state.board_snapshot = "\n".join(sections)
