"""`islands` topology: K independent evolutionary islands that cross-pollinate on the final step."""

from __future__ import annotations

from .base import AgentOutcome, AgentSlot, SwarmTopology, TopologyState

__all__ = ["IslandsTopology"]


class IslandsTopology(SwarmTopology):
    name = "islands"
    version = "0.1.0"
    description = (
        "K independent lineages (each worker evolves its own branch to preserve diversity), "
        "then cross-pollinates top island champions on the final step."
    )

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        workers = max(1, int(state.config.workers))
        total_steps = self.total_steps(state.config)
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        islands: dict[int, tuple[float, str, str]] = state.meta.setdefault("islands", {})  # type: ignore[assignment]
        is_final_merge = total_steps > 1 and step == total_steps

        slots: list[AgentSlot] = []
        for w in range(workers):
            island_id = w + 1
            if is_final_merge:
                ranked = sorted(islands.items(), key=lambda kv: kv[1][0], reverse=True)
                alt_lines = [
                    f"- Island {iid}: best={sc:.2f}/100 ({tg})"
                    for iid, (sc, _code, tg) in ranked
                ]
                ctx = (
                    "### Final Cross-Pollination Step\n"
                    "You are seeded with the global champion across all islands. "
                    "Combine its strengths with lessons from the other islands on the blackboard:\n"
                    + "\n".join(alt_lines)
                )
                if state.board_snapshot.strip():
                    ctx += f"\n\n### Shared Swarm Blackboard\n{state.board_snapshot.strip()}"
                seed_code = state.champion_code
                role = f"island-{island_id}-merge"
            else:
                island_best = islands.get(island_id)
                seed_code = island_best[1] if island_best is not None else None
                ctx = (
                    f"### Independent Island {island_id} (Step {step}/{total_steps})\n"
                    "Explore a distinct architectural strategy on your own lineage without collapsing "
                    "into other islands' approach; cross-pollination happens on the final step."
                )
                if island_best is not None:
                    ctx += f"\nYour island's current best is {island_best[0]:.2f}/100 ({island_best[2]})."
                role = f"island-{island_id}"

            slots.append(
                AgentSlot(
                    tag=f"r{step}-i{island_id}",
                    role=role,
                    model=state.pick_model(w),
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget,
                    seed_policy_code=seed_code,
                    extra_context=ctx,
                )
            )
        return slots

    def on_step_complete(
        self,
        step: int,
        step_outcomes: list[AgentOutcome],
        state: TopologyState,
    ) -> None:
        del step
        islands: dict[int, tuple[float, str, str]] = state.meta.setdefault("islands", {})  # type: ignore[assignment]
        for out in step_outcomes:
            if not out.policy_code or out.score is None:
                continue
            parts = out.tag.split("-i")
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            iid = int(parts[1])
            prev = islands.get(iid)
            if prev is None or out.score > prev[0]:
                islands[iid] = (out.score, out.policy_code, out.tag)
