"""Built-in 7-scope default patches for `synth.visual-profile.v1`.

Kept strictly parallel with `hillclimb-core/src/visual_profile.rs` so Python
and Rust produce byte-identical canonical JSON manifests across all 6 traces.
"""

from __future__ import annotations

from .visual_profile import (
    ContainerHarborSelector,
    DeckSpec,
    DeckTier,
    ScopePatch,
    WidgetKind,
    WidgetSpec,
)

__all__ = [
    "algorithm_patches",
    "container_harbor_patches",
    "core_default_patches",
    "dataset_patches",
    "joint_patches",
]


def _w(
    wid: str,
    kind: WidgetKind,
    title: str,
    deck: DeckTier,
    fields: tuple[str, ...],
    *,
    overflow: str = "wrap",
    max_rows: int | None = None,
    max_items: int | None = None,
    max_height_rows: int | None = None,
) -> WidgetSpec:
    return WidgetSpec(
        widget_id=wid,
        kind=kind,
        title=title,
        source_deck=deck,
        fields=fields,
        overflow="scroll" if overflow == "scroll" else "wrap",
        max_rows=max_rows,
        max_items=max_items,
        max_height_rows=max_height_rows,
    )


def _deck(
    deck_id: str,
    tier: DeckTier,
    title: str,
    widgets: tuple[WidgetSpec, ...],
    *,
    required: bool = True,
    collapse_when_empty: bool = False,
    supersedes_decks: tuple[str, ...] = (),
) -> DeckSpec:
    return DeckSpec(
        deck_id=deck_id,
        tier=tier,
        title=title,
        required=required,
        collapse_when_empty=collapse_when_empty,
        widgets=widgets,
        supersedes_decks=supersedes_decks,
    )


def core_default_patches() -> tuple[ScopePatch, ScopePatch]:
    preview_deck = _deck(
        "core_summary",
        "core",
        "Core status",
        (
            _w("top_strip", "metric_strip", "Run strip", "core", ("core.state", "objectives.reward.best", "workers.active_count")),
            _w("progress_bar", "progress_4family", "4-family progress", "core", ("governance.limits.spend_usd", "objectives.reward.best")),
        ),
    )
    full_deck = _deck(
        "core_deck",
        "core",
        "Shared core",
        (
            _w("core_strip", "metric_strip", "Campaign", "core", ("core.state", "objectives.reward.best", "workers.active_count", "governance.limits.spend_usd")),
            _w("progress_bar", "progress_4family", "4-family progress", "core", ("governance.limits.spend_usd", "governance.limits.wall_time_seconds", "objectives.reward.best")),
            _w("reward_series", "series", "Objective series", "core", ("objectives.reward.best",), max_items=256),
            _w("tradeoff_scatter", "scatter", "Reward vs cost", "core", ("objectives.reward.best", "core.charge.settled_micros")),
            _w("event_log", "log_tail", "Recent events", "core", ("core.events.recent",), overflow="scroll", max_rows=64),
        ),
    )
    return (
        ScopePatch(
            scope="default",
            surface="preview",
            fields=("core.state", "objectives.reward.best", "workers.active_count", "governance.limits.spend_usd"),
            add_decks=(preview_deck,),
            title="Run preview",
            density="compact",
            show_milestones=True,
            show_pinned_cards=False,
            max_fields=6,
        ),
        ScopePatch(
            scope="default",
            surface="full",
            fields=(
                "core.state",
                "objectives.reward.best",
                "core.charge.settled_micros",
                "workers.active_count",
                "governance.limits.spend_usd",
                "governance.limits.wall_time_seconds",
            ),
            add_decks=(full_deck,),
            title="Run overview",
            density="detailed",
            show_milestones=True,
            show_pinned_cards=True,
            max_fields=16,
        ),
    )


def algorithm_patches(algorithm: str | None) -> tuple[ScopePatch, ...]:
    if algorithm == "ar-swarm":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.ar_swarm.wave_seq", "algo.ar_swarm.active_workers"), title="AR-SWARM preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.ar_swarm.wave_seq", "algo.ar_swarm.active_workers", "algo.ar_swarm.findings"),
                add_decks=(_deck("algo_ar_swarm", "algo", "AR-SWARM workers", (
                    _w("ar_swarm_workers", "table", "Active workers", "algo", ("algo.ar_swarm.active_workers",), max_rows=32),
                    _w("ar_swarm_findings", "table", "Swarm findings", "algo", ("algo.ar_swarm.findings",), max_rows=32),
                )),),
                title="AR-SWARM overview",
            ),
        )
    if algorithm == "ar-single":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.ar_single.phase", "algo.ar_single.experiments_completed"), title="AR-SINGLE preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.ar_single.phase", "algo.ar_single.experiments_completed", "algo.ar_single.hypotheses"),
                add_decks=(_deck("algo_ar_single", "algo", "AR-SINGLE state", (
                    _w("ar_single_state", "table", "Experiments", "algo", ("algo.ar_single.phase", "algo.ar_single.experiments_completed"), max_rows=32),
                )),),
                title="AR-SINGLE overview",
            ),
        )
    if algorithm == "gepa":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.gepa.frontier", "algo.gepa.latest_decision"), title="GEPA preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.gepa.frontier", "algo.gepa.latest_decision", "algo.gepa.coverage"),
                add_decks=(_deck("algo_gepa", "algo", "GEPA frontier", (
                    _w("gepa_frontier_table", "table", "Pareto archive", "algo", ("algo.gepa.frontier",), max_rows=32),
                    _w("gepa_coverage_scatter", "scatter", "Validation vs coverage", "algo", ("algo.gepa.frontier", "algo.gepa.coverage")),
                )),),
                title="GEPA overview",
            ),
        )
    if algorithm == "gelo":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.gelo.focus_theme", "algo.gelo.latest_promotion"), title="GELO preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.gelo.themes", "algo.gelo.checkpoints", "algo.gelo.promotions"),
                add_decks=(_deck("algo_gelo", "algo", "GELO themes", (
                    _w("gelo_themes_table", "table", "Themes", "algo", ("algo.gelo.themes",), max_rows=32),
                    _w("gelo_lineage_tree", "tree", "Checkpoint tree", "algo", ("algo.gelo.checkpoints",)),
                )),),
                title="GELO overview",
            ),
        )
    if algorithm == "ohco":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.ohco.frontier", "algo.ohco.hills"), title="OHCO preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.ohco.frontier", "algo.ohco.hills", "algo.ohco.hypervolume"),
                add_decks=(_deck("algo_ohco", "algo", "OHCO Pareto frontier", (
                    _w("ohco_frontier_scatter", "scatter", "Cost vs reward frontier", "algo", ("algo.ohco.frontier", "core.charge.settled_micros")),
                    _w("ohco_hills_table", "table", "Hill clusters", "algo", ("algo.ohco.hills",), max_rows=32),
                )),),
                title="OHCO overview",
            ),
        )
    if algorithm == "mipro":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.mipro.programs", "algo.mipro.paired_delta"), title="MIPRO preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.mipro.programs", "algo.mipro.paired_delta", "algo.mipro.demo_packs"),
                add_decks=(_deck("algo_mipro", "algo", "MIPRO programs", (
                    _w("mipro_programs_table", "table", "Programs", "algo", ("algo.mipro.programs",), max_rows=32),
                )),),
                title="MIPRO overview",
            ),
        )
    if algorithm == "mapo":
        return (
            ScopePatch("algorithm", "preview", add_fields=("algo.mapo.active_stage", "algo.mapo.actor_credits"), title="MAPO preview"),
            ScopePatch(
                "algorithm",
                "full",
                add_fields=("algo.mapo.active_stage", "algo.mapo.stage_champions", "algo.mapo.actor_credits"),
                add_decks=(_deck("algo_mapo", "algo", "MAPO stages", (
                    _w("mapo_credits_table", "table", "Actor credits", "algo", ("algo.mapo.actor_credits",), max_rows=32),
                )),),
                title="MAPO overview",
            ),
        )
    return ()


def dataset_patches(dataset: str | None) -> tuple[ScopePatch, ...]:
    if dataset == "craftax":
        lbl = {"objectives.reward.best": "Normalized episode reward"}
        return (
            ScopePatch("dataset", "preview", add_fields=("target.craftax.achievements",), labels=lbl),
            ScopePatch(
                "dataset",
                "full",
                add_fields=("target.craftax.achievements", "target.craftax.world_frame"),
                add_decks=(_deck("target_craftax", "target", "Craftax world", (
                    _w("craftax_map", "world_frame", "Active world frame", "target", ("target.craftax.world_frame",), max_height_rows=18),
                    _w("craftax_achievements", "table", "Achievement funnel", "target", ("target.craftax.achievements",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
                labels=lbl,
            ),
        )
    if dataset == "banking77":
        lbl = {"objectives.reward.best": "Intent accuracy"}
        return (
            ScopePatch("dataset", "preview", add_fields=("target.banking77.parse_validity",), labels=lbl),
            ScopePatch(
                "dataset",
                "full",
                add_fields=("target.banking77.confusion", "target.banking77.parse_validity"),
                add_decks=(_deck("target_banking77", "target", "Banking77 confusion", (
                    _w("banking77_confusion_table", "table", "Intent confusions", "target", ("target.banking77.confusion",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
                labels=lbl,
            ),
        )
    if dataset == "nethack":
        lbl = {"objectives.reward.best": "NetHack score"}
        return (
            ScopePatch("dataset", "preview", add_fields=("target.nethack.dungeon_depth",), labels=lbl),
            ScopePatch(
                "dataset",
                "full",
                add_fields=("target.nethack.dungeon_depth", "target.nethack.world_frame"),
                add_decks=(_deck("target_nethack", "target", "NetHack dungeon", (
                    _w("nethack_frame", "world_frame", "Dungeon frame", "target", ("target.nethack.world_frame",), max_height_rows=20),
                ), required=False, collapse_when_empty=True),),
                labels=lbl,
            ),
        )
    if dataset == "healthbench2":
        return (
            ScopePatch("dataset", "preview", add_fields=("target.healthbench2.axes",)),
            ScopePatch(
                "dataset",
                "full",
                add_fields=("target.healthbench2.axes", "target.healthbench2.penalties"),
                add_decks=(_deck("target_healthbench2", "target", "HealthBench2 axes", (
                    _w("healthbench2_axes_table", "table", "Clinical axes", "target", ("target.healthbench2.axes",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
            ),
        )
    return ()


def container_harbor_patches(ch: ContainerHarborSelector | None) -> tuple[ScopePatch, ...]:
    if ch is None:
        return ()
    if ch.container_subtype == "harbor":
        widgets: list[WidgetSpec] = [
            _w("harbor_progress", "progress_4family", "Harbor phase progress", "target", ("target.harbor.rollout_progress", "target.harbor.phase")),
        ]
        full_fields = ["target.harbor.phase", "target.harbor.rollout_progress"]
        if ch.capabilities is not None and ch.capabilities.live_frames:
            full_fields.append("target.harbor.world_frame")
            widgets.append(_w("harbor_live_frame", "world_frame", "Harbor live frame", "target", ("target.harbor.world_frame",), max_height_rows=18))
        return (
            ScopePatch("container_harbor", "preview", add_fields=("target.harbor.phase", "target.harbor.rollout_progress")),
            ScopePatch(
                "container_harbor",
                "full",
                add_fields=tuple(full_fields),
                add_decks=(_deck("target_harbor", "target", "Harbor container", tuple(widgets), required=False, collapse_when_empty=True),),
            ),
        )
    if ch.container_subtype == "container" and ch.capabilities is not None and ch.capabilities.live_frames:
        return (
            ScopePatch("container_harbor", "preview", add_fields=("target.container.live_frames",)),
            ScopePatch(
                "container_harbor",
                "full",
                add_fields=("target.container.live_frames",),
                add_decks=(_deck("target_container", "target", "Container live frames", (
                    _w("container_live_frame", "world_frame", "Container frame", "target", ("target.container.live_frames",), max_height_rows=18),
                ), required=False, collapse_when_empty=True),),
            ),
        )
    return ()


def joint_patches(algorithm: str | None, dataset: str | None) -> tuple[ScopePatch, ...]:
    pair = (algorithm, dataset)
    if pair == ("ar-swarm", "craftax"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.ar_swarm_craftax.wall_drain_status",), title="AR-SWARM x Craftax preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.ar_swarm_craftax.wall_drain_status", "joint.ar_swarm_craftax.frontier_delta"),
                add_decks=(_deck("joint_ar_swarm_craftax", "joint", "AR-SWARM x Craftax lens", (
                    _w("ar_swarm_craftax_card", "custom_card", "Wall-drain frontier summary", "joint", ("joint.ar_swarm_craftax.wall_drain_status", "joint.ar_swarm_craftax.frontier_delta")),
                ), required=False, collapse_when_empty=True),),
                title="AR-SWARM x Craftax board",
            ),
        )
    if pair == ("gelo", "craftax"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.gelo_craftax.paired_delta",), title="GELO x Craftax preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.gelo_craftax.paired_delta",),
                add_decks=(_deck("joint_gelo_craftax", "joint", "GELO x Craftax joint lens", (
                    _w("gelo_craftax_card", "custom_card", "Paired suffix fork diff", "joint", ("joint.gelo_craftax.paired_delta",)),
                ), required=False, collapse_when_empty=True, supersedes_decks=("target_craftax",)),),
                title="GELO x Craftax board",
            ),
        )
    if pair == ("gelo", "nethack"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.gelo_nethack.paired_delta",), title="GELO x NetHack preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.gelo_nethack.paired_delta", "joint.gelo_nethack.checkpoint_forks"),
                add_decks=(_deck("joint_gelo_nethack", "joint", "GELO x NetHack joint lens", (
                    _w("gelo_nethack_forks", "tree", "Paired checkpoint forks", "joint", ("joint.gelo_nethack.checkpoint_forks", "joint.gelo_nethack.paired_delta")),
                ), required=False, collapse_when_empty=True, supersedes_decks=("target_nethack",)),),
                title="GELO x NetHack board",
            ),
        )
    if pair == ("gepa", "banking77"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.gepa_banking77.confusion_delta",), title="GEPA x Banking77 preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.gepa_banking77.confusion_delta",),
                add_decks=(_deck("joint_gepa_banking77", "joint", "GEPA x Banking77 frontier confusions", (
                    _w("gepa_banking77_table", "table", "Frontier confusion delta", "joint", ("joint.gepa_banking77.confusion_delta",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
                title="GEPA x Banking77 board",
            ),
        )
    if pair == ("gepa", "craftax"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.gepa_craftax.specialists",), title="GEPA x Craftax preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.gepa_craftax.specialists",),
                add_decks=(_deck("joint_gepa_craftax", "joint", "GEPA x Craftax specialists", (
                    _w("gepa_craftax_specialists", "table", "Achievement specialists", "joint", ("joint.gepa_craftax.specialists",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
                title="GEPA x Craftax board",
            ),
        )
    if pair == ("gepa", "healthbench2"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.gepa_healthbench2.clinical_frontier",), title="GEPA x HealthBench2 preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.gepa_healthbench2.clinical_frontier",),
                add_decks=(_deck("joint_gepa_healthbench2", "joint", "GEPA x HealthBench2 clinical frontier", (
                    _w("gepa_healthbench2_scatter", "scatter", "Referral vs context seeking", "joint", ("joint.gepa_healthbench2.clinical_frontier",)),
                ), required=False, collapse_when_empty=True),),
                title="GEPA x HealthBench2 board",
            ),
        )
    if pair == ("mipro", "banking77"):
        return (
            ScopePatch("algorithm_dataset", "preview", add_fields=("joint.mipro_banking77.demo_confusion",), title="MIPRO x Banking77 preview"),
            ScopePatch(
                "algorithm_dataset",
                "full",
                add_fields=("joint.mipro_banking77.demo_confusion",),
                add_decks=(_deck("joint_mipro_banking77", "joint", "MIPRO x Banking77 demo confusion", (
                    _w("mipro_banking77_table", "table", "Demo coverage by confusion", "joint", ("joint.mipro_banking77.demo_confusion",), max_rows=32),
                ), required=False, collapse_when_empty=True),),
                title="MIPRO x Banking77 board",
            ),
        )
    return ()
