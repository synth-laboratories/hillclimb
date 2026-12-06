"""`parallel-relay` topology (`AR-SWARM` default): N parallel workers relaying the global champion."""

from __future__ import annotations

from .base import AgentSlot, SwarmTopology, TopologyState

__all__ = ["ParallelRelayTopology"]


class ParallelRelayTopology(SwarmTopology):
    name = "parallel-relay"
    version = "0.1.0"
    description = (
        "N parallel workers per step; every step seeds all workers from the global champion "
        "policy and shared objectives blackboard."
    )

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        board_ctx = (
            f"### Shared Swarm Blackboard (Global Champion: {state.champion_score:.2f}/100 by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else ""
        )
        base_idx = (step - 1) * workers
        return [
            AgentSlot(
                tag=f"r{step}-w{w + 1}",
                role="relay-worker",
                model=state.pick_model(base_idx + w),
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=state.champion_code,
                extra_context=board_ctx,
            )
            for w in range(workers)
        ]
