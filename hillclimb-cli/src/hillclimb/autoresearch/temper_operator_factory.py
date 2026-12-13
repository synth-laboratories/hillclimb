"""Assemble the operator layer for one AR run on the Temper machine.

`build_temper_operator` joins the four parts every Temper-path run gets:

- critic review (`temper_critic.TemperCritic`; the score check always runs, the model
  critic only when the roster enables it);
- user replies from the run's ledger (`temper_replies.TemperReplyInbox`);
- Glyph evidence in the run directory (`temper_sinks.TemperGlyphSink`, read back by
  `operator_glyph.read_fold` for project runs);
- project binding and budget control (`temper_sinks.TemperBudget`), and the project's
  reporter (`temper_sinks.TemperReporter` over `TemperReportDispatch`), for project runs;
- for project runs, the critic's spend sink (`project_critic_spend`): a metered critic
  call reserves under `inference:<provider>` with a per-request ceiling, as the native
  role gateway does for the same call.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional
from uuid import UUID

from ..config_toml.compile import derive_spend_ceilings
from ..operator_spend import SpendReceiptSink, compile_spend_policy
from ..provider_policy import require_approved
from .role_roster import ModelRoute as RosterRoute
from .role_roster import ModelTier, OperatorRole, RoleModelRoster
from .temper_critic import TemperCritic
from .temper_operator import (
    TEMPER_GLYPH_FILE,
    NullOperator,
    OperatorReply,
    PromotionReview,
    ReviewDecision,
    TemperOperator,
)
from .temper_replies import TemperReplyInbox
from .temper_sinks import (
    NdjsonGlyphJournal,
    SinkOperator,
    TemperBudget,
    TemperGlyphSink,
    TemperReporter,
    run_uuid,
)

__all__ = ["TEMPER_GLYPH_FILE", "build_temper_operator", "project_roster", "with_pinned_verifier"]



@dataclass(slots=True)
class _CriticWithReplies(NullOperator):
    critic: TemperCritic
    inbox: TemperReplyInbox

    def review(self, review: PromotionReview) -> ReviewDecision:
        return self.critic.review(review)

    def take_replies(self) -> Sequence[OperatorReply]:
        return self.inbox.take_replies()

    def replies_applied(self, replies: Sequence[OperatorReply], *, step: int) -> None:
        self.inbox.replies_applied(replies, step=step)


def project_roster(project_id: UUID) -> Optional[RoleModelRoster]:
    """The project's operator roster, or None when its config sets no `role_models`."""
    from ..operator_glyph import OperatorError, read_fold
    from ..operator_projects import show_project
    from ..provider_policy import ProviderNotApproved
    from .role_roster import RoleRosterError

    project = show_project(read_fold(include_runs=False), project_id, local=True)
    autoresearch = project["config"].get("autoresearch")
    if not isinstance(autoresearch, Mapping) or "role_models" not in autoresearch:
        return None
    try:
        return RoleModelRoster.from_mapping(autoresearch["role_models"])
    except ProviderNotApproved as error:
        raise OperatorError(error.code, str(error)) from error
    except RoleRosterError as error:
        raise OperatorError("role_roster_invalid", str(error)) from error


_TIER_FIELD = {
    ModelTier.FRONTIER: "frontier",
    ModelTier.SUB_FRONTIER: "sub_frontier",
    ModelTier.OPEN_WEIGHT: "open_weight",
}


def with_pinned_verifier(plan: object, roster: Optional[RoleModelRoster]) -> Optional[RoleModelRoster]:
    """A request-pinned verifier route is the critic that runs (SYN-6472).

    The pinned route replaces the critic tier's routes, so the receipt's verifier and the
    reviewing model are the same route; with no roster, a critic-only roster is built.
    """
    routes = getattr(plan, "model_routes", None)
    if routes is None or not getattr(routes, "verifier_pinned", False):
        return roster
    pinned = routes.verifier
    if pinned.provider is None:
        return roster
    provider = require_approved(pinned.provider, site="execution_override.verifier_route")
    route = RosterRoute(provider=provider, model=pinned.model)
    if roster is None:
        return RoleModelRoster.from_mapping({
            "preset": "frontier-light",
            "frontier": [{"provider": provider, "model": pinned.model}],
            "sub_frontier": [{"provider": provider, "model": pinned.model}],
            "open_weight": [{"provider": provider, "model": pinned.model}],
        })
    tier = roster.preset.tier_for(OperatorRole.CRITIC)
    return replace(roster, **{_TIER_FIELD[tier]: (route,)})


def _minimize(plan: object) -> bool:
    metrics = getattr(getattr(plan, "objectives", None), "metrics", None) or ()
    return bool(metrics) and getattr(metrics[0].direction, "value", None) == "minimize"


def project_critic_spend(
    plan: object,
    *,
    project_id: UUID,
    run: UUID,
    operator_dir: Path,
    daemon: Optional[str] = None,
) -> SpendReceiptSink:
    """The critic's spend sink for a project run, wired as the native role gateway's.

    A metered critic route reserves its charge through `operator-glyph spend` before the
    call and settles it after, so the consult reaches `inference:<provider>` and the
    project rules refuse it once the budget is spent. The charge is not also folded into
    `model_usage`, so `TemperBudget` never counts it twice. The per-request ceiling is the
    native proposer effect ceiling for the run's cost cap; a run without a cost cap gets
    ceiling 0, which refuses paid routes (`paid_route_requires_charge_ceiling`).
    """
    if daemon is None:
        from ..launcher import default_daemon

        daemon = default_daemon()
    cap = getattr(plan, "cost_usd_max_micros", None)
    ceiling = (
        derive_spend_ceilings(int(cap), {"slots": 1})[1]
        if type(cap) is int and cap > 0 else 0
    )
    sink = SpendReceiptSink(project_id, run)
    sink.gateway_spend = (daemon, compile_spend_policy(operator_dir, project_id), ceiling)
    return sink


def build_temper_operator(
    plan: object,
    *,
    run_dir: Path,
    run_id: str,
    project_id: Optional[UUID] = None,
    roster: Optional[RoleModelRoster] = None,
    resolve_project_roster: bool = True,
    operator_dir: Optional[Path] = None,
    incumbent: Optional[Callable[[], Mapping[str, str]]] = None,
    daemon: Optional[str] = None,
) -> TemperOperator:
    """The full operator for one Temper-path run; budgets apply only to project runs.

    A project run takes its critic roster from the project's `autoresearch.role_models`
    unless the caller passes one; a run with no roster gets the score check only.
    """
    run_dir = Path(run_dir)
    run = run_uuid(run_id)
    if resolve_project_roster and roster is None and project_id is not None:
        roster = project_roster(project_id)
    roster = with_pinned_verifier(plan, roster)
    glyph = TemperGlyphSink(NdjsonGlyphJournal(run_dir / TEMPER_GLYPH_FILE, run=run), run=run)
    budget = None
    reporter = None
    spend = None
    if project_id is not None:
        if operator_dir is None:
            from ..operator_glyph import operator_root

            operator_dir = operator_root()
        budget = TemperBudget.bind(
            project_id=project_id, run_id=run, algorithm=str(getattr(plan, "algorithm", "")),
            operator_dir=operator_dir, run_directory=run_dir,
        )
        spend = project_critic_spend(
            plan, project_id=project_id, run=run, operator_dir=operator_dir, daemon=daemon,
        )
        from ..operator_report_runtime import TemperReportDispatch

        # Reports and reply deadlines, as a native project run's reporter does.
        reporter = TemperReporter(
            TemperReportDispatch(project_id=project_id, run_id=run, run_directory=run_dir, live=True),
            receipt=run_dir / "receipt.json",
        )
    critic = TemperCritic(
        roster, work_dir=run_dir / "critic", minimize=_minimize(plan), incumbent=incumbent,
        spend=spend,
    )
    base = _CriticWithReplies(critic=critic, inbox=TemperReplyInbox(run_dir))
    return SinkOperator(base=base, glyph=glyph, budget=budget, reporter=reporter)
