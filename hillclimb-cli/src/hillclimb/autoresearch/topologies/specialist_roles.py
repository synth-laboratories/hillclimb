"""`specialist-roles` topology: parallel workers assigned complementary research lenses."""

from __future__ import annotations

from .base import AgentSlot, SwarmTopology, TopologyState

__all__ = ["SpecialistRolesTopology"]

_ROLE_LENSES: tuple[tuple[str, str], ...] = (
    (
        "explorer",
        "Focus on **high-ceiling breakthroughs**: unlock new capabilities or structural improvements "
        "that the current policy misses completely.",
    ),
    (
        "optimizer",
        "Focus on **tightening and perfecting the champion**: improve efficiency, priorities, "
        "and execution speed without regressing existing wins.",
    ),
    (
        "adversary",
        "Focus on **eliminating failure modes and worst-case inputs**: inspect failing cases "
        "and harden edge-case recovery.",
    ),
    (
        "architect",
        "Focus on **clean state representation and planning**: replace brittle ad-hoc heuristics "
        "with cleaner structured abstractions.",
    ),
)


class SpecialistRolesTopology(SwarmTopology):
    name = "specialist-roles"
    version = "0.1.0"
    description = (
        "Parallel workers with distinct research lenses (explorer, optimizer, adversary, architect) "
        "collaborating over the shared champion & blackboard."
    )

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))
        base_idx = (step - 1) * workers
        slots: list[AgentSlot] = []
        for w in range(workers):
            role_name, lens = _ROLE_LENSES[w % len(_ROLE_LENSES)]
            ctx = f"### Specialist Role: `{role_name}`\n{lens}"
            if state.board_snapshot.strip():
                ctx += (
                    f"\n\n### Shared Swarm Blackboard (Champion: {state.champion_score:.2f}/100)\n"
                    f"{state.board_snapshot.strip()}"
                )
            slots.append(
                AgentSlot(
                    tag=f"r{step}-{role_name[:4]}{w + 1}",
                    role=role_name,
                    model=state.pick_model(base_idx + w),
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget,
                    seed_policy_code=state.champion_code,
                    extra_context=ctx,
                )
            )
        return slots
