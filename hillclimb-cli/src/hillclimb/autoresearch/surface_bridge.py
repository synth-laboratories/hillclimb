"""SDK and CLI surface bridges for unified Autoresearch (`AR-SINGLE` / `AR-SWARM`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from uuid import UUID

from ..removed_knobs import DEFAULT_PLATEAU_SECONDS, effective_wall_seconds
from .request import (
    OptimizationRequest,
    canonical_autoresearch_algorithm,
    load_optimization_request,
)
from .runtime import ProposerFn, run_autoresearch
from .target import AutoresearchTarget, build_target_adapter
from .topologies import AgentSlot, TopologyState

__all__ = [
    "run_autoresearch_cli",
    "run_optimization_request",
    "run_sdk_autoresearch",
]


def run_optimization_request(
    request: OptimizationRequest,
    *,
    target: Optional[AutoresearchTarget] = None,
    proposer: Optional[ProposerFn] = None,
    output_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    loopback: Optional[bool] = None,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    ledger_path: Optional[Path] = None,
) -> Any:
    """Execute an `OptimizationRequest` end-to-end and return an `OptimizationResult`."""
    eff_req = request
    if loopback is not None and loopback != request.loopback:
        eff_req = OptimizationRequest.from_mapping(
            {**request.to_dict(), "loopback": bool(loopback)},
            source_path=request.source_path,
        )
    adapter = target or build_target_adapter(request=eff_req)
    return run_autoresearch(
        eff_req,
        target=adapter,
        proposer=proposer,
        output_dir=output_dir or eff_req.output_dir,
        run_id=run_id,
        on_event=on_event,
        ledger_path=ledger_path,
        record_ledger=not eff_req.loopback,
    )


def run_sdk_autoresearch(
    *,
    opt_cfg: Any,
    seed_map: Mapping[str, str],
    seed_was_str: bool,
    evaluate: Optional[Callable[[Any, Any], Any]] = None,
    train: Sequence[Any] = (),
    val: Sequence[Any] = (),
    heldout: Optional[Sequence[Any]] = None,
    target: Any = None,
    proposer: Optional[Callable[..., Any]] = None,
    directory: Optional[Path | str] = None,
    loopback: bool = False,
    on_event: Optional[Callable[[Mapping[str, object]], None]] = None,
    run_id: Optional[str] = None,
) -> Any:
    """SDK `hillclimb.optimize(...)` bridge for `ar-single` / `ar-swarm` / `autoresearch*`."""
    algo_id = canonical_autoresearch_algorithm(str(opt_cfg.algorithm))
    is_single = algo_id == "autoresearch"
    ar_cfg = getattr(opt_cfg, "autoresearch", None)
    sw_cfg = getattr(opt_cfg, "swarm", None)

    topology = (
        (sw_cfg.topology if sw_cfg is not None and sw_cfg.topology else None)
        or (ar_cfg.topology if ar_cfg is not None and ar_cfg.topology else None)
        or ("single" if is_single else "parallel-relay")
    )
    workers = (
        (sw_cfg.workers if sw_cfg is not None and sw_cfg.workers is not None else None)
        or (ar_cfg.workers if ar_cfg is not None and ar_cfg.workers is not None else None)
        or (1 if is_single else 3)
    )
    proposer_model = str(getattr(getattr(opt_cfg, "proposer", None), "model", "") or "").strip()
    models = (
        ar_cfg.models
        if ar_cfg is not None and ar_cfg.models
        else ((proposer_model,) if proposer_model else ("morph/morph-dsv41flash",))
    )
    sandbox_provider = (
        ar_cfg.sandbox if ar_cfg is not None and ar_cfg.sandbox else ("local" if loopback else "docker")
    )
    raw_cap_usd = opt_cfg.stop.cap_usd
    max_cost_usd = float(raw_cap_usd) if raw_cap_usd is not None else 1.0
    raw_wall_s = opt_cfg.stop.max_wall_seconds
    max_wall_seconds = effective_wall_seconds(raw_wall_s)
    plateau_seconds = next(
        (float(v) for v in (opt_cfg.stop.plateau_seconds, getattr(ar_cfg, "plateau_seconds", None)) if v is not None),
        DEFAULT_PLATEAU_SECONDS,
    )
    write_mask = getattr(getattr(opt_cfg, "policy", None), "write_mask", None)
    target_score = getattr(opt_cfg.stop, "target_score", None)
    req = OptimizationRequest(
        target_kind="callback" if evaluate is not None else ("container" if hasattr(target, "base_url") else "harbor"),
        suite="sdk-autoresearch",
        variant=None,
        target_url=str(target.base_url) if hasattr(target, "base_url") else None,
        target_workspace=Path(target.workspace) if hasattr(target, "workspace") else None,
        topology=topology,
        workers=1 if topology == "single" else int(workers),
        steps=0,  # runtime derives the internal step bound from wall time / evaluation budget
        models=tuple(models),
        effort=str(getattr(opt_cfg.proposer, "effort", "medium")),
        agent_timeout_sec=int(getattr(ar_cfg, "agent_timeout_sec", 120) or 120),
        max_wall_seconds=max_wall_seconds,
        max_cost_usd=max_cost_usd,
        sandbox_provider=sandbox_provider,
        auto_scale=False,
        plateau_seconds=plateau_seconds,
        max_tokens=opt_cfg.stop.tokens_max,
        loopback=loopback,
    )
    adapter = build_target_adapter(
        request=req,
        target=target,
        seed_map=seed_map if seed_map else None,
        seed_was_str=seed_was_str,
        evaluate=evaluate,
        train=train,
        val=val,
        heldout=heldout,
    )

    wrapped_proposer: Optional[ProposerFn] = None
    if proposer is not None:
        def _adapt_proposer(
            slot: AgentSlot,
            base: Mapping[str, str],
            state: TopologyState,
            step: int,
        ) -> Mapping[str, str] | str:
            try:
                return proposer(slot, base, state, step)
            except TypeError:
                return proposer(dict(base))
        wrapped_proposer = _adapt_proposer

    out_path = Path(directory).expanduser().resolve() if directory is not None else None
    return run_autoresearch(
        req,
        target=adapter,
        proposer=wrapped_proposer,
        output_dir=out_path,
        run_id=run_id,
        seed_was_str=seed_was_str,
        on_event=on_event,
        write_mask=write_mask,
        target_score=target_score,
    )


def run_autoresearch_cli(
    *,
    config_path: Optional[Path],
    config_doc: Optional[Mapping[str, Any]],
    algorithm: Optional[str],
    output_dir: Optional[Path],
    run_id: Optional[str],
    json_mode: bool,
    project_id: UUID | None = None,
) -> dict[str, Any]:
    """Thin CLI bridge invoked by `hillclimb run <request.toml>` for autoresearch requests."""
    if config_doc is not None:
        raw = dict(config_doc)
    elif config_path is not None:
        raw = load_optimization_request(config_path).to_dict()
    else:
        raw = {}

    if algorithm is not None:
        raw["algorithm"] = algorithm
        if canonical_autoresearch_algorithm(algorithm) == "autoresearch":
            swarm_tbl = dict(raw.get("swarm") or {}) if isinstance(raw.get("swarm"), Mapping) else {}
            swarm_tbl["topology"] = "single"
            swarm_tbl["workers"] = 1
            raw["swarm"] = swarm_tbl
    req = OptimizationRequest.from_mapping(raw, source_path=config_path)
    if req.loopback:
        raise ValueError("Only live execution is supported. Disable loopback in the run config.")
    from .. import launcher
    from ..client import LaunchRefusal

    # This route runs the in-process AR runtime, never the Temper machine: a topology the
    # Temper machine cannot run is refused by name, and a release build refuses the route.
    launcher.require_temper_backend(req.algorithm, req.topology)
    if launcher.RELEASE_BUILD:
        raise LaunchRefusal(
            "ar_request_file_unsupported",
            "AR request files do not run on the Temper machine in this release. Write a "
            "synth.run.request.v2 file and run hillclimb run --config request.json "
            "--experimental --project P.",
            2,
        )
    from ..operator_projects import bind_run

    if run_id is not None:
        bind_run(
            project_id, run_id=UUID(run_id), algorithm=req.algorithm,
            directory=output_dir or req.output_dir,
        )
    result = run_optimization_request(req, output_dir=output_dir, run_id=run_id)
    payload: dict[str, Any] = {
        "run_id": result.run_id,
        "status": result.status,
        "algorithm_id": result.algorithm,
        "optimizer_type": "autoresearch",
        "topology": req.topology,
        "champion_policy_id": result.champion_policy_id,
        "seed_score": result.seed_score,
        "best_score": result.best_score,
        "spent_usd": result.spent_usd,
        "steps": result.steps,
        "metric_calls": result.metric_calls,
        "stop_reason": result.stop_reason,
        "run_directory": str(result.run_directory) if result.run_directory is not None else None,
    }
    if json_mode:
        print(json.dumps(payload, sort_keys=True), flush=True)
    else:
        print(
            f"Hillclimb {req.algorithm} [{req.topology}] run={result.run_id} "
            f"status={result.status} best={result.best_score:.4f} steps={result.steps}",
            flush=True,
        )
    return payload
