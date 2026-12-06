"""`single` topology (`AR-SINGLE`): one autonomous agent with zero handoffs."""

from __future__ import annotations

from .base import AgentSlot, SwarmTopology, TopologyConfig, TopologyState

__all__ = ["SingleAgentTopology"]


class SingleAgentTopology(SwarmTopology):
    name = "single"
    version = "0.1.0"
    description = "1 autonomous agent running the full time/cost budget in one continuous context."

    def total_steps(self, config: TopologyConfig) -> int:
        return max(1, int(config.steps))

    def planned_total_agents(self, config: TopologyConfig) -> int:
        return self.total_steps(config)

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        if step < 1 or step > self.total_steps(state.config):
            return []
        tag = "agent-01" if self.total_steps(state.config) == 1 else f"r{step}-agent-01"
        return [
            AgentSlot(
                tag=tag,
                role="single",
                model=state.pick_model(step - 1),
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=state.per_agent_budget(self.planned_total_agents(state.config)),
                seed_policy_code=state.champion_code,
                extra_context=state.board_snapshot.strip(),
            )
        ]
