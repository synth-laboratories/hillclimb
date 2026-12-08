"""`single` topology (`AR-SINGLE`): one autonomous agent with zero handoffs."""

from __future__ import annotations

from typing import Optional

from .base import AgentSlot, SwarmTopology, TopologyConfig, TopologyState

__all__ = ["SingleAgentTopology"]


class SingleAgentTopology(SwarmTopology):
    name = "single"
    version = "0.1.0"
    description = "1 autonomous agent running the full time/cost budget in one continuous context."
    # Runs on the Temper machine (`hillclimb.ar-swarm-runtime.v1`) with exactly one lane.
    supports_continuous_pool = True

    def total_steps(self, config: TopologyConfig) -> int:
        return max(1, int(config.steps))

    def planned_total_agents(self, config: TopologyConfig) -> int:
        return self.total_steps(config)

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        if step < 1 or step > self.total_steps(state.config):
            return []
        return [self._slot(step, state)]

    def _slot(self, step: int, state: TopologyState) -> AgentSlot:
        # A step past the plan is a slot re-dispatched after a restart abandoned one.
        tag = "agent-01" if self.total_steps(state.config) == 1 and step == 1 else f"r{step}-agent-01"
        return AgentSlot(
            tag=tag,
            role="single",
            model=state.pick_model(step - 1),
            effort=state.config.effort,
            timeout_sec=state.config.agent_timeout_sec,
            cost_budget_usd=state.per_agent_budget(self.planned_total_agents(state.config)),
            seed_policy_code=state.champion_code,
            extra_context=state.board_snapshot.strip(),
        )

    def plan_next_slot(
        self,
        slot_index: int,
        worker_lane: int,
        state: TopologyState,
    ) -> Optional[AgentSlot]:
        """One lane: the machine's slot `slot_index` (0-based) is step `slot_index + 1`."""
        if worker_lane != 1:
            raise ValueError(f"AR-SINGLE has exactly one worker lane, got lane {worker_lane}")
        # The machine bounds `slot_index` by `max_slots`; after a restart that includes the
        # slots re-dispatched for abandoned lanes, which run past the planned steps.
        return self._slot(slot_index + 1, state) if slot_index >= 0 else None
