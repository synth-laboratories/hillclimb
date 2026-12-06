"""`tournament-synth` topology: parallel exploration -> dedicated synthesis of top-2 -> polish."""

from __future__ import annotations

from .base import AgentOutcome, AgentSlot, SwarmTopology, TopologyConfig, TopologyState

__all__ = ["TournamentSynthTopology"]


class TournamentSynthTopology(SwarmTopology):
    name = "tournament-synth"
    version = "0.1.0"
    description = (
        "Step 1 explores K diverse policies in parallel; Step 2 runs a dedicated synthesizer "
        "that merges the top-2 distinct policies; subsequent steps polish the synthesized champion."
    )

    def planned_total_agents(self, config: TopologyConfig) -> int:
        workers = max(1, int(config.workers))
        steps = self.total_steps(config)
        if steps == 1:
            return workers
        return workers + 1 + max(0, steps - 2) * workers

    def plan_step(self, step: int, state: TopologyState) -> list[AgentSlot]:
        workers = max(1, int(state.config.workers))
        budget = state.per_agent_budget(self.planned_total_agents(state.config))

        if step == 1:
            return [
                AgentSlot(
                    tag=f"r1-exp{w + 1}",
                    role="explorer",
                    model=state.pick_model(w),
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget,
                    seed_policy_code=None,
                    extra_context=(
                        f"### Tournament Exploration (Branch {w + 1}/{workers})\n"
                        "Build a strong, clean, self-contained candidate from scratch. "
                        "Top-2 branches from Step 1 will be synthesized in Step 2."
                    ),
                )
                for w in range(workers)
            ]

        if step == 2:
            ranked: list[AgentOutcome] = sorted(
                (o for o in state.outcomes if o.policy_code and o.score is not None),
                key=lambda o: float(o.score or 0.0),
                reverse=True,
            )
            primary = ranked[0] if ranked else None
            runner_up = ranked[1] if len(ranked) >= 2 else None
            ctx_parts = [
                "### Synthesis Step (Merge Top-2 Policies)",
                "You are seeded with the #1 Step-1 policy. Combine the strongest mechanisms from #1 and #2.",
            ]
            if primary is not None and primary.score is not None:
                ctx_parts.append(f"- **#1 Primary ({primary.tag}, {primary.model}):** {primary.score:.2f}/100")
            if runner_up is not None and runner_up.policy_code and runner_up.score is not None:
                snippet = runner_up.policy_code[:12000]
                ctx_parts.append(
                    f"- **#2 Runner-Up ({runner_up.tag}, {runner_up.model}):** {runner_up.score:.2f}/100\n\n"
                    f"```\n{snippet}\n```"
                )
            if state.board_snapshot.strip():
                ctx_parts.append(f"### Shared Swarm Blackboard\n{state.board_snapshot.strip()}")
            return [
                AgentSlot(
                    tag="r2-synth",
                    role="synthesizer",
                    model=state.pick_model(0),
                    effort=state.config.effort,
                    timeout_sec=state.config.agent_timeout_sec,
                    cost_budget_usd=budget * 1.5,
                    seed_policy_code=primary.policy_code if primary else state.champion_code,
                    extra_context="\n\n".join(ctx_parts),
                )
            ]

        board_ctx = (
            f"### Post-Synthesis Polish (Champion: {state.champion_score:.2f}/100 by {state.champion_tag})\n"
            f"{state.board_snapshot.strip()}"
            if state.board_snapshot.strip()
            else "### Post-Synthesis Polish\nRefine the synthesized champion for maximum verified score."
        )
        return [
            AgentSlot(
                tag=f"r{step}-pol{w + 1}",
                role="polisher",
                model=state.pick_model(w),
                effort=state.config.effort,
                timeout_sec=state.config.agent_timeout_sec,
                cost_budget_usd=budget,
                seed_policy_code=state.champion_code,
                extra_context=board_ctx,
            )
            for w in range(workers)
        ]
