"""`agy-inspired@0.3.0`: True AGY `fork` (`codex exec resume`) + zero-bloat briefs + hybrid fresh/warm R2."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from .base import AgentOutcome, AgentSlot, SwarmTopology, TopologyState
from .slot_context import build_builtin_skill, default_topology_skills

if TYPE_CHECKING:
    from ...request.skills import SkillBundle

__all__ = ["AgyInspiredTopology"]

_FORK_DIRECTIONS: tuple[str, ...] = (
    "unlocking the next progression / crafting / depth milestone",
    "eliminating remaining mid-to-late-game deaths and hazard losses",
    "improving BFS/pathfinding, exploration reach, and unstuck recovery",
    "high-ceiling structural refactor of the priority planner and action efficiency",
)


def _score_val(outcome: AgentOutcome) -> float:
    return float(outcome.score) if outcome.score is not None else 0.0


def _distinct_top_branches(outcomes: list[AgentOutcome], *, limit: int = 3) -> list[AgentOutcome]:
    ranked = sorted(
        (o for o in outcomes if o.policy_code and o.policy_code.strip()),
        key=_score_val,
        reverse=True,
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
    champ_score = _score_val(distinct[0])
    runner_score = _score_val(distinct[1])
    if runner_score <= 0.0:
        return False
    return (champ_score - runner_score) <= max(5.0, 0.15 * champ_score)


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
        f"- **Current Champion:** `{state.champion_score:.3f}` (`{state.champion_tag or 'none'}`)",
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
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        base_idx = (step - 1) * workers
        board_entries = state.meta.setdefault("board_entries", [])

        if step == 1:
            slots = [
                AgentSlot(
                    tag=f"r1-w{w + 1}",
                    role="author",
                    model=state.pick_model(base_idx + w),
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

        distinct = _distinct_top_branches(state.outcomes, limit=3)
        primary = distinct[0] if distinct else None
        runner_up = distinct[1] if len(distinct) >= 2 and _score_val(distinct[1]) > 0.0 else None
        close_runner = _is_close_runner_up(distinct)
        mins = state.config.agent_timeout_sec / 60.0

        can_fork_primary = bool(primary and primary.session_id and primary.session_jsonl_path)
        can_fork_runner = bool(runner_up and runner_up.session_id and runner_up.session_jsonl_path)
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
            p_score = _score_val(primary)
            if idx == 0 and runner_up is not None and runner_up.policy_code:
                parent = primary
                role = "synthesizer"
                tag = f"r{step}-synt{idx + 1}"
                r_score = _score_val(runner_up)
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_score:.2f}/100 session). "
                    f"You have a fresh {mins:.1f}-minute window in `/workspace` with your champion `submission/policy.rs`.\n"
                    f"Another worker (`{runner_up.tag}`) independently reached `{r_score:.2f}/100`.\n"
                    f"Merge its best non-overlapping mechanisms into your policy, run `./run_public_eval.sh` immediately, "
                    f"and keep iterating boldly until you strictly beat {p_score:.2f}/100!\n\n"
                    f"### Secondary Branch (`{runner_up.tag}`, {r_score:.2f}/100)\n"
                    f"```rust\n{runner_up.policy_code[:12000]}\n```"
                )
            elif idx == 1 and warm_target >= 2:
                parent = primary
                role = "verifier"
                tag = f"r{step}-veri{idx + 1}"
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_score:.2f}/100 session). "
                    f"You have a fresh {mins:.1f}-minute window in `/workspace` with your champion `submission/policy.rs`.\n"
                    f"Run `./run_public_eval.sh` and `./show_readout.sh` on your lowest-scoring / early-death public seeds, "
                    f"fix the biggest concrete failure modes without repeating dead ends you already tested, "
                    f"and keep pushing until you strictly beat {p_score:.2f}/100!"
                )
            elif idx == warm_target - 1 and close_runner and can_fork_runner and runner_up is not None:
                parent = runner_up
                role = "fork-author"
                tag = f"r{step}-fork{idx + 1}"
                r_score = _score_val(runner_up)
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {r_score:.2f}/100 session; "
                    f"global leader is {p_score:.2f}/100). You have a fresh {mins:.1f}-minute window in `/workspace`.\n"
                    f"Do NOT repeat dead ends you already tried — push a bold structural improvement on your branch "
                    f"and keep iterating with `./run_public_eval.sh` until you beat {p_score:.2f}/100!"
                )
            else:
                parent = primary
                role = "fork-author"
                tag = f"r{step}-fork{idx + 1}"
                direction = _FORK_DIRECTIONS[(idx - 2) % len(_FORK_DIRECTIONS)]
                r_prompt = (
                    f"Swarm Step {step} continuation (forked from your {p_score:.2f}/100 session). "
                    f"You have a fresh {mins:.1f}-minute window in `/workspace` with your champion `submission/policy.rs`.\n"
                    f"Do NOT repeat dead ends you already tested — push a bold improvement focused on {direction}, "
                    f"verify every edit with `./run_public_eval.sh`, and keep iterating until you strictly beat {p_score:.2f}/100!"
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
                f"- `{tag}` (`{role}`, **warm-resume** from `{parent.tag}` `{_score_val(parent):.2f}`, model=`{slot_model.split('/')[-1]}`)"
            )

        board_ctx = (
            f"### Global Champion ({state.champion_score:.2f}/100 by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else ""
        )
        if kb_block:
            board_ctx = (board_ctx + kb_block).strip()
        models = state.config.models or ("morph/morph-dsv41flash",)
        model_counts = {m: sum(1 for s in slots if s.model == m) for m in models}
        for w in range(warm_target, workers):
            picked = min(models, key=lambda m: (model_counts.get(m, 0), models.index(m)))
            model_counts[picked] = model_counts.get(picked, 0) + 1
            tag = f"r{step}-fresh{w + 1}"
            slots.append(
                AgentSlot(
                    tag=tag,
                    role="fresh-author",
                    model=picked,
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget,
                    seed_policy_code=state.champion_code,
                    extra_context=board_ctx,
                )
            )
            roster_lines.append(
                f"- `{tag}` (`fresh-author`, **cold-start** from champion `{state.champion_score:.2f}`, model=`{picked.split('/')[-1]}`)"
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
        best = max(step_outcomes, key=_score_val)
        diag_map = state.meta.get("step_diagnostics")
        diag = diag_map if isinstance(diag_map, Mapping) else {}
        resumed_scores = [
            _score_val(o)
            for o in step_outcomes
            if isinstance(diag.get(o.tag), Mapping) and diag[o.tag].get("forked_from_session")
        ]
        fresh_scores = [
            _score_val(o)
            for o in step_outcomes
            if not (isinstance(diag.get(o.tag), Mapping) and diag[o.tag].get("forked_from_session"))
        ]
        split_note = ""
        if resumed_scores and fresh_scores:
            split_note = (
                f"\n- Warm-resume ({len(resumed_scores)}): mean=`{sum(resumed_scores)/len(resumed_scores):.2f}`, "
                f"max=`{max(resumed_scores):.2f}` | "
                f"Fresh ({len(fresh_scores)}): mean=`{sum(fresh_scores)/len(fresh_scores):.2f}`, "
                f"max=`{max(fresh_scores):.2f}`"
            )
        board_entries = state.meta.setdefault("board_entries", [])
        if isinstance(board_entries, list):
            board_entries.append(
                f"### Step {step} Results — `@monitor`\n"
                f"- Best in wave: `{best.tag}` (`{best.role}`, `{best.model.split('/')[-1]}`) "
                f"= `{_score_val(best):.2f}/100` | Global champion: `{state.champion_score:.2f}/100`"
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
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        lane_turns = state.meta.setdefault("lane_turns", {})
        if isinstance(lane_turns, dict):
            lane_turn = int(lane_turns.get(worker_lane, 0)) + 1
            lane_turns[worker_lane] = lane_turn
        else:
            lane_turn = (slot_index // workers) + 1
        tag = f"r{lane_turn}-w{worker_lane}"
        board_entries = state.meta.setdefault("board_entries", [])
        mins = state.config.agent_timeout_sec / 60.0

        if slot_index < workers:
            slot = AgentSlot(
                tag=tag,
                role="author",
                model=state.pick_model(slot_index),
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=None,
                extra_context="",
            )
            if isinstance(board_entries, list):
                board_entries.append(
                    f"- `@coordinator` -> `{tag}` (`worker-{worker_lane}`, initial explore, model=`{slot.model.split('/')[-1]}`)"
                )
                _write_board_markdown(state)
            return slot

        distinct = _distinct_top_branches(state.outcomes, limit=2)
        primary = distinct[0] if distinct else None
        runner_up = distinct[1] if len(distinct) >= 2 and _score_val(distinct[1]) > 0.0 else None
        cooldown_map = state.meta.get("model_cooldown_until")
        cooled_models: set[str] = set()
        if isinstance(cooldown_map, Mapping):
            import time as _time
            now_m = _time.monotonic()
            cooled_models = {str(m) for m, ts in cooldown_map.items() if isinstance(ts, (int, float)) and ts > now_m}

        # Only warm-fork when primary is a genuine strong branch (>= 90% of global champion, > 0)
        # and its model is not currently rate-limited (prevents 429 spin-loops on weak branches).
        primary_is_strong = bool(
            primary is not None
            and _score_val(primary) > 0.0
            and _score_val(primary) >= 0.90 * float(state.champion_score or 0.0)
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
            p_score = _score_val(primary)
            if runner_up is not None and runner_up.policy_code and (slot_index % 4 == 0):
                role = "synthesizer"
                r_score = _score_val(runner_up)
                r_prompt = (
                    f"AGY async continuation `{tag}` (forked live from `{primary.tag}` @ {p_score:.3f}). "
                    f"You have a fresh {mins:.1f}-minute window in `/workspace`.\n"
                    f"Peer `{runner_up.tag}` reached `{r_score:.3f}`. Merge its best orthogonal ideas "
                    f"and strictly beat {p_score:.3f}.\n\n"
                    f"### Peer Branch (`{runner_up.tag}`, {r_score:.3f})\n"
                    f"```rust\n{runner_up.policy_code[:12000]}\n```"
                )
            else:
                role = "fork-author"
                direction = _FORK_DIRECTIONS[slot_index % len(_FORK_DIRECTIONS)]
                r_prompt = (
                    f"AGY async continuation `{tag}` (forked live from `{primary.tag}` @ {p_score:.3f}). "
                    f"You have a fresh {mins:.1f}-minute window in `/workspace`.\n"
                    f"Push a bold orthogonal improvement focused on: {direction}. "
                    f"Strictly beat {p_score:.3f}.{kb_block}"
                )
            slot = AgentSlot(
                tag=tag,
                role=role,
                model=primary.model,
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=primary.policy_code or state.champion_code,
                extra_context=r_prompt,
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

        board_ctx = (
            f"### Live Global Champion ({state.champion_score:.3f} by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else ""
        )
        if kb_block:
            board_ctx = (board_ctx + kb_block).strip()
        picked = state.pick_model(slot_index)
        if picked in cooled_models and state.config.models:
            healthy = [m for m in state.config.models if m not in cooled_models]
            if healthy:
                picked = healthy[slot_index % len(healthy)]
        slot = AgentSlot(
            tag=tag,
            role="fresh-author",
            model=picked,
            effort=state.config.effort,
            timeout_sec=state.config.agent_timeout_sec,
            cost_budget_usd=budget,
            seed_policy_code=state.champion_code,
            extra_context=board_ctx,
        )
        if isinstance(board_entries, list):
            board_entries.append(
                f"- `@coordinator` -> `{tag}` (`worker-{worker_lane}`, `fresh-author`, **cold-start** from champion `{state.champion_score:.3f}`, model=`{picked.split('/')[-1]}`)"
            )
            _write_board_markdown(state)
        return slot

    def on_slot_complete(
        self,
        outcome: AgentOutcome,
        state: TopologyState,
    ) -> None:
        """Immediately post settled outcome to the shared SWARM_BOARD.md (AGY-style)."""
        board_entries = state.meta.setdefault("board_entries", [])
        if isinstance(board_entries, list):
            board_entries.append(
                f"- `{outcome.tag}` (`{outcome.role}`, `{outcome.model.split('/')[-1]}`) settled: "
                f"score=`{_score_val(outcome):.3f}` ({outcome.status}, {outcome.wall_seconds:.1f}s) | "
                f"champion=`{state.champion_score:.3f}` (`{state.champion_tag or 'seed'}`)"
            )
            _write_board_markdown(state)
        top_branches = _distinct_top_branches(state.outcomes, limit=3)
        if top_branches:
            top_lines = [
                f"- `{b.tag}` (`{b.role}`, `{b.model.split('/')[-1]}`): `{_score_val(b):.3f}`"
                for b in top_branches
            ]
            low_branches = sorted(state.outcomes, key=_score_val)[:3]
            low_lines = [
                f"- `{b.tag}` (`{b.model.split('/')[-1]}`): `{_score_val(b):.3f}` ({b.status})"
                for b in low_branches
                if _score_val(b) < state.champion_score
            ]
            snap = "Top branches:\n" + "\n".join(top_lines)
            if low_lines:
                snap += "\nLower-scoring attempts (avoid regressions):\n" + "\n".join(low_lines)
            state.board_snapshot = snap
