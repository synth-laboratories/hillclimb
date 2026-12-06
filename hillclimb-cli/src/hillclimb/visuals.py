from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias
from contextlib import contextmanager

from .canvas_renderer import parse_canvas_spec
from .canvas_spec import table as _table, plot as _plot
from .lenses import project
from .lenses.panels import lens_panels as project_panels

if TYPE_CHECKING:
    from .tui.presentation_model import VisualProfile, VisualProfilePatch

__all__ = ["apply_visual_profile_to_canvas", "build_initial_visuals_bundle", "write_visuals"]

Document: TypeAlias = Mapping[str, object]
INPUTS = ("core", "candidates", "algo", "edits")
MAX_INPUT_BYTES = 512 * 1024
MAX_ROWS = 20_000


def _bounded(value: object, rows: list[int], *, array: bool = False) -> object:
    if isinstance(value, Mapping):
        return {name: _bounded(child, rows) for name, child in value.items()}
    if isinstance(value, list):
        result = []
        for child in value:
            if rows[0] == 0:
                break
            rows[0] -= 1
            result.append(_bounded(child, rows, array=True))
        return result
    if isinstance(value, str) and array:
        return value[:1024]
    return value


def _input(document: Document) -> bytes:
    budget = MAX_ROWS
    while budget > 0:
        bounded = _bounded(document, [budget])
        payload = json.dumps(bounded, separators=(",", ":"), allow_nan=False).encode()
        if len(payload) <= MAX_INPUT_BYTES:
            return payload
        budget //= 2
    raise ValueError("visual metadata exceeds the Canvas input limit")


def _replace(
    directory: Path, name: str, data: bytes, *, preserve: bool = False
) -> None:
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=f".{name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            if preserve:
                try:
                    os.link(temporary, directory / name)
                except FileExistsError:
                    pass
            else:
                temporary.replace(directory / name)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def view_lock(directory):
    with (directory / ".canvas.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def lens_registry():
    home = Path(os.environ.get("HILLCLIMB_HOME", Path.home() / ".hillclimb"))
    return home / "lenses"


def validate_view(payload):
    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError("Canvas spec exceeds 512 KiB")
    spec = parse_canvas_spec(payload.decode())
    allowed = {f"{name}.json" for name in (*INPUTS, "target", "joint")}
    if any(source["path"] not in allowed for source in spec.get("inputs", {}).values()):
        raise ValueError("Canvas input outside observer projections")
    return spec


def lens_name(algorithm, target):
    name = f"{algorithm}__{target}"
    if len(name) > 160 or not all(
        c.isascii() and (c.isalnum() or c in "_-") for c in name
    ):
        raise ValueError("Invalid lens identifier")
    return name


def _section_id_for_panel(panel: Mapping[str, object]) -> str:
    raw = str(panel.get("title") or "").strip().lower()
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in raw)
    return "_".join(part for part in cleaned.split("_") if part)


def apply_visual_profile_to_canvas(
    spec: Mapping[str, object],
    profile: VisualProfile,
) -> dict[str, object]:
    """Apply a resolved `"full"` `VisualProfile` to a Canvas v1 specification."""
    updated: dict[str, object] = dict(spec)
    raw_panels = updated.get("panels")
    if isinstance(raw_panels, list):
        hidden = set(profile.hidden_sections)
        kept: list[dict[str, object]] = []
        for panel in raw_panels:
            if not isinstance(panel, Mapping):
                continue
            panel_copy: dict[str, object] = dict(panel)
            sec_id = _section_id_for_panel(panel_copy)
            if sec_id and sec_id in hidden:
                continue
            if panel_copy.get("kind") == "metrics" and profile.labels:
                source_block = panel_copy.get("from")
                if isinstance(source_block, Mapping) and isinstance(source_block.get("items"), list):
                    relabeled_items = []
                    for item in source_block["items"]:
                        if isinstance(item, Mapping):
                            item_copy = dict(item)
                            val_key = str(item_copy.get("value") or "").strip().lower()
                            lbl_key = str(item_copy.get("label") or "").strip().lower()
                            if val_key in profile.labels:
                                item_copy["label"] = profile.labels[val_key]
                            elif lbl_key in profile.labels:
                                item_copy["label"] = profile.labels[lbl_key]
                            relabeled_items.append(item_copy)
                        else:
                            relabeled_items.append(item)
                    panel_copy["from"] = {**source_block, "items": relabeled_items}
            kept.append(panel_copy)
        if profile.setting_sources.get("sections") in {"run", "session"} and profile.sections:
            order_index = {name: idx for idx, name in enumerate(profile.sections)}
            kept.sort(key=lambda p: order_index.get(_section_id_for_panel(p), len(order_index)))
        updated["panels"] = kept

    if profile.setting_sources.get("title") in {"dataset", "algorithm_dataset", "run", "session"}:
        updated["title"] = profile.title
    updated["visual_profile"] = profile.to_dict()
    return updated


def build_initial_visuals_bundle(
    record: Mapping[str, object],
    *,
    dataset: str | None = None,
    run_patch: VisualProfilePatch | None = None,
    session_patch: VisualProfilePatch | None = None,
) -> dict[str, object]:
    """Build an initial Canvas visuals bundle for an accepted AR-SWARM / AR-SINGLE run.

    Rendered immediately upon run acceptance (before on-disk observer visuals exist) so
    the Canvas endpoint surfaces the task, configured lanes, and baseline state instead
    of failing with `visuals_unavailable`.
    """
    from .swarms_server.wire import resolve_sandbox_backend
    from .tui.presentation_model import resolve_visual_profile

    raw_algo = str(record.get("algorithm") or record.get("profile") or "autoresearch-swarms").strip().lower()
    if raw_algo in {"ar-swarm", "autoresearch_swarms", "autoresearch-swarms"}:
        algorithm = "autoresearch-swarms"
    elif raw_algo in {"ar-single", "autoresearch"}:
        algorithm = "autoresearch"
    else:
        algorithm = raw_algo
    raw_workers = record.get("parallel_workers")
    lanes = max(1, int(raw_workers)) if isinstance(raw_workers, (int, float)) and not isinstance(raw_workers, bool) else 1
    model = str(record.get("model") or "—")
    seed_score = record.get("seed_score")
    best_score = record.get("best_score")
    run_state = str(record.get("state") or "queued").strip().lower()
    task_goal = str(record.get("goal_message") or "").strip()
    sandbox_backend = resolve_sandbox_backend(record)
    run_id = str(record.get("run_id") or "")
    resolved_profile = resolve_visual_profile(
        "full",
        algorithm=algorithm,
        dataset=dataset or (str(record.get("dataset")) if record.get("dataset") else None),
        run_id=run_id or None,
        run_patch=run_patch,
        session_patch=session_patch,
    )

    baseline_state = "measured" if seed_score is not None else "pending"
    phase = "baseline" if seed_score is None and run_state in {"queued", "pending", "starting", "running"} else run_state

    worker_rows = [
        {
            "worker_id": f"worker-{idx}",
            "role": "worker",
            "family": model,
            "experiment_id": "—",
            "state": "planned",
            "aborted": False,
        }
        for idx in range(1, lanes + 1)
    ]

    algo_doc: dict[str, object] = {
        "phase": phase,
        "step": 0,
        "baseline_state": baseline_state,
        "baseline_score": seed_score,
        "incumbent_policy": None,
        "incumbent_reward": best_score,
        "incumbent_utility": None,
        "experiments_completed": 0,
        "artifact_count": 0,
        "active_dead_ends_count": 0,
        "rejected_proposals": 0,
        "configured_lanes": lanes,
    }
    if algorithm == "autoresearch-swarms":
        algo_doc["wave_seq"] = 0
        algo_doc["board_messages_count"] = 0
        algo_doc["active_workers"] = worker_rows

    return {
        "core": {
            "algorithm": algorithm,
            "run_id": run_id,
            "state": run_state,
            "task": task_goal,
            "gateway_origin": "local",
            "sandbox_backend": sandbox_backend,
            "configured_lanes": lanes,
            "baseline_state": baseline_state,
            "visual_profile": resolved_profile.to_dict(),
            "summary_metrics": {
                "dev": best_score,
                "heldout": None,
                "spent_usd": record.get("spent_usd"),
                "reserved_usd": record.get("reserved_usd"),
                "in_doubt_usd": record.get("unknown_reserved_usd"),
                "cap_usd": record.get("budget_usd"),
                "rollouts_completed": None,
            },
            "cost_series": [],
        },
        "candidates": {"rows": []},
        "algo": algo_doc,
        "edits": {"queue": []},
    }


def _optimizer_tables(algorithm, algo):
    panels = []
    if algorithm == "go-ex":
        algo["rulers"] = [
            {"metric": label, "value": algo.get(key) or "—"}
            for label, key in (
                ("Best base", "best_base"),
                ("Global leader", "global_leader"),
                ("Champion", "champion"),
            )
        ]
        algo["theme_rows"] = [
            dict(
                theme=ident,
                state="saturated" if t.get("saturated") else t.get("status", "—"),
                seeds=len(t.get("checkpoints") or ()),
                goal=t.get("goal", "—"),
                attempts=len(t.get("attempts", [])),
                winner=t.get("winner") or "—",
            )
            for ident, t in algo.get("themes", {}).items()
            if isinstance(t, Mapping)
        ]
        algo["theme_frontier_rows"] = [
            {"theme": ident, "winner": winner or "—"}
            for ident, winner in algo.get("theme_frontier", {}).items()
        ]
        panels.extend(
            [
                _table(
                    "GELO rulers",
                    "algo",
                    "rulers",
                    [("Ruler", "metric"), ("Policy", "value")],
                ),
                _table(
                    "Themes",
                    "algo",
                    "theme_rows",
                    [
                        ("Theme", "theme"),
                        ("State", "state"),
                        ("Seeds", "seeds"),
                        ("Attempts", "attempts"),
                    ],
                ),
                _table(
                    "Theme frontier",
                    "algo",
                    "theme_frontier_rows",
                    [("Theme", "theme"), ("Winner", "winner")],
                ),
            ]
        )
    elif algorithm == "mapo":
        algo["stage_champion_rows"] = [
            {"stage": stage, "policy": policy}
            for stage, policy in algo.get("stage_champions", {}).items()
        ]
        algo["actor_credit_rows"] = [
            {
                "role": item.get("role", "—"),
                "runs": item.get("runs", 0),
                "failures": item.get("failures", 0),
                "timeouts": item.get("timeouts", 0),
                "blame_score": item.get("blame_score"),
            }
            for item in algo.get("actor_credits", [])
            if isinstance(item, Mapping)
        ]
        panels.extend(
            [
                _table(
                    "Stage champions",
                    "algo",
                    "stage_champion_rows",
                    [("Stage", "stage"), ("Policy", "policy")],
                ),
                _table(
                    "Actor credits",
                    "algo",
                    "actor_credit_rows",
                    [
                        ("Role", "role"),
                        ("Runs", "runs"),
                        ("Failures", "failures"),
                        ("Timeouts", "timeouts"),
                        ("Blame", "blame_score"),
                    ],
                ),
            ]
        )
    elif algorithm in {"autoresearch", "autoresearch-swarms"}:
        summary_fields = (
            ("Phase", "phase"),
            ("Step", "step"),
            ("Incumbent", "incumbent_policy"),
            ("Reward", "incumbent_reward"),
            ("Utility", "incumbent_utility"),
            ("Experiments", "experiments_completed"),
            ("Artifacts", "artifact_count"),
            ("Dead ends", "active_dead_ends_count"),
            ("Rejected", "rejected_proposals"),
        )
        if algorithm == "autoresearch-swarms":
            summary_fields = (
                *summary_fields,
                ("Wave", "wave_seq"),
                ("Board messages", "board_messages_count"),
            )
        algo["ar_summary"] = [
            {"metric": label, "value": algo.get(key) if algo.get(key) is not None else "—"}
            for label, key in summary_fields
        ]
        panels.append(
            _table(
                "AR-SWARM state" if algorithm == "autoresearch-swarms" else "AR-SINGLE state",
                "algo",
                "ar_summary",
                [("Metric", "metric"), ("Value", "value")],
            )
        )
        if algorithm == "autoresearch-swarms":
            algo["worker_rows"] = [
                {
                    "worker_id": w.get("worker_id", "—"),
                    "role": w.get("role", "—"),
                    "family": w.get("family", "—"),
                    "experiment_id": w.get("experiment_id", "—"),
                    "aborted": bool(w.get("aborted", False)),
                }
                for w in algo.get("active_workers", [])
                if isinstance(w, Mapping)
            ]
            panels.append(
                _table(
                    "Active workers",
                    "algo",
                    "worker_rows",
                    [
                        ("Worker", "worker_id"),
                        ("Role", "role"),
                        ("Family", "family"),
                        ("Experiment", "experiment_id"),
                    ],
                )
            )
    elif algorithm == "gepa":
        coverage = algo.get("instance_coverage", [])
        algo["pareto"] = [
            dict(
                policy=p.get("policy", "—"),
                mean=sum(p["scores"]) / len(p["scores"]),
                coverage=c,
            )
            for p, c in zip(algo.get("frontier", []), coverage)
            if isinstance(p, Mapping) and isinstance(p.get("scores"), list) and p["scores"]
        ]
        algo["changes"] = [
            dict(
                child=d.get("child") or "—",
                fixes=d.get("deltas", []).count("Fix"),
                breaks=d.get("deltas", []).count("Break"),
            )
            for d in algo.get("decisions", [])
        ]
        panels.extend(
            [
                _table(
                    "Pareto archive",
                    "algo",
                    "pareto",
                    [("Policy", "policy"), ("Mean", "mean"), ("Coverage", "coverage")],
                ),
                _table(
                    "Matched examples",
                    "algo",
                    "changes",
                    [("Child", "child"), ("Fix", "fixes"), ("Break", "breaks")],
                ),
            ]
        )
    elif algorithm == "ohco":
        raw_frontier = algo.get("pareto_frontier")
        if not isinstance(raw_frontier, list):
            raw_frontier = algo.get("frontier", [])
        algo["ohco_frontier"] = [
            {
                "policy_id": item.get("policy_id") or item.get("policy") or "—",
                "reward": item.get("reward", item.get("score")),
                "cost_usd": item.get("cost_usd", item.get("cost")),
                "hill": item.get("hill", item.get("cluster", "—")),
            }
            for item in raw_frontier
            if isinstance(item, Mapping)
        ]
        raw_hills = algo.get("hills", [])
        algo["ohco_hills"] = [
            {
                "hill": item.get("hill") or item.get("hill_id") or "—",
                "leader": item.get("leader") or item.get("best_policy") or "—",
                "reward": item.get("reward", item.get("best_reward")),
                "cost_usd": item.get("cost_usd", item.get("min_cost_usd")),
                "members": item.get("members", item.get("count", 0)),
            }
            for item in raw_hills
            if isinstance(item, Mapping)
        ]
        panels.extend(
            [
                _table(
                    "Cost × Reward Pareto frontier",
                    "algo",
                    "ohco_frontier",
                    [
                        ("Policy", "policy_id"),
                        ("Reward", "reward"),
                        ("Cost USD", "cost_usd"),
                        ("Hill", "hill"),
                    ],
                ),
                _table(
                    "Hill clusters",
                    "algo",
                    "ohco_hills",
                    [
                        ("Hill", "hill"),
                        ("Leader", "leader"),
                        ("Reward", "reward"),
                        ("Members", "members"),
                    ],
                ),
            ]
        )
        if any(
            row["cost_usd"] is not None and row["reward"] is not None
            for row in algo["ohco_frontier"]
        ):
            panels.append(
                _plot(
                    "scatter",
                    "Cost × Reward frontier",
                    "algo",
                    "ohco_frontier",
                    x="cost_usd",
                    y="reward",
                    label="policy_id",
                )
            )
    elif algorithm == "mipro":
        algo["surface"] = [
            dict(
                program=p.get("policy_id", "—"),
                module=i // 2,
                instruction=values[i],
                demos=values[i + 1],
                delta=p.get("paired_delta"),
            )
            for p in algo.get("programs", [])
            if isinstance(p, Mapping)
            for values in [p.get("parameters", [])]
            for i in range(0, len(values) - 1, 2)
        ]
        panels.append(
            _table(
                "Instruction × demo pack",
                "algo",
                "surface",
                [
                    ("Module", "module"),
                    ("Instruction", "instruction"),
                    ("Pack", "demos"),
                    ("Paired Δ", "delta"),
                ],
            )
        )
    if algorithm == "mipro":
        cells = {}
        for row in algo["surface"]:
            if row["delta"] is not None:
                # One latest observed value per categorical coordinate for each module.
                cells[(row["module"], row["instruction"], row["demos"])] = dict(
                    instruction=f"m{row['module']}:i{row['instruction']}",
                    pack=f"d{row['demos']}",
                    delta=row["delta"],
                )
        algo["categories"] = list(cells.values())[-60:]
        if algo["categories"]:
            panels.append(
                _plot(
                    "heatmap",
                    "Observed TPE deltas",
                    "algo",
                    "categories",
                    row="instruction",
                    column="pack",
                    value="delta",
                )
            )
    if algorithm == "gepa" and algo["pareto"]:
        panels.append(
            _plot(
                "scatter",
                "Validation × coverage",
                "algo",
                "pareto",
                x="coverage",
                y="mean",
                label="policy",
            )
        )
    return panels


def _algorithm_panel(algorithm: str) -> Document:
    if algorithm == "gepa":
        title, path, columns = (
            "GEPA generations",
            "decisions",
            (
                ("Parent", "parent"),
                ("Child", "child"),
                ("Decision", "decision"),
            ),
        )
    elif algorithm == "mipro":
        title, path, columns = (
            "MIPRO programs",
            "programs",
            (
                ("Policy", "policy_id"),
                ("Examples", "examples"),
                ("Paired delta", "paired_delta"),
            ),
        )
    elif algorithm == "go-ex":
        title, path, columns = (
            "GELO promotions",
            "promotions",
            (
                ("Candidate", "candidate"),
                ("Paired seeds", "paired_seeds"),
                ("Mean delta", "mean_delta"),
            ),
        )
    elif algorithm == "ohco":
        title, path, columns = (
            "OHCO hill candidates",
            "candidates",
            (
                ("Candidate", "policy_id"),
                ("Hill", "hill"),
                ("Reward", "reward"),
                ("Cost USD", "cost_usd"),
                ("Frontier", "on_frontier"),
            ),
        )
    elif algorithm == "mapo":
        title, path, columns = (
            "MAPO candidates",
            "candidates",
            (
                ("Policy", "policy_id"),
                ("Stage", "stage"),
                ("Accepted", "accepted"),
            ),
        )
    elif algorithm in {"autoresearch", "autoresearch-swarms"}:
        title, path, columns = (
            "AR-SWARM summary" if algorithm == "autoresearch-swarms" else "AR-SINGLE summary",
            "ar_summary",
            (("Metric", "metric"), ("Value", "value")),
        )
    elif algorithm == "eval":
        title, path, columns = (
            "Baseline scores",
            "baseline_scores",
            (
                ("Split", "split"),
                ("Episode", "episode"),
                ("Score", "score"),
            ),
        )
    else:
        title, path, columns = (
            algorithm,
            "rows",
            (("Metric", "metric"), ("Value", "value")),
        )
    return {
        "kind": "table",
        "title": title,
        "from": {
            "source": {
                "input": "algo",
                "path": path,
                "transform": [{"op": "limit", "count": 400}],
            },
            "columns": [
                {"header": header, "field": field} for header, field in columns
            ],
        },
    }


def write_algorithm_evidence(directory: Path, evidence: Document) -> None:
    """Publish one bounded algorithm document without touching other Canvas inputs."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    _replace(directory, "algo.json", _input(evidence))


def write_visuals(
    directory: Path,
    bundle: Mapping[str, Document],
    *,
    algorithm: str,
    profile: VisualProfile | None = None,
    dataset: str | None = None,
    run_patch: VisualProfilePatch | None = None,
    session_patch: VisualProfilePatch | None = None,
) -> None:
    """Write bounded Canvas inputs and preserve the operator's current view."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    decks = project(bundle, algorithm)
    lens_panels = project_panels(decks)
    data = {name: bundle[name] for name in INPUTS}
    data.update(decks)
    data["algo"] = dict(data["algo"])
    primary_panel = _algorithm_panel(algorithm)
    data["algo"].setdefault(primary_panel["from"]["source"]["path"], [])
    panels = _optimizer_tables(algorithm, data["algo"])
    edits = dict(data["edits"])
    inbox = [dict(r) for r in edits.get("inbox", [])]
    admitted = {receipt["op_id"] for receipt in inbox}
    edits["queue"] = [
        *inbox,
        *(
            dict(row, status="applied")
            for row in reversed(edits.get("commands", []))
            if row.get("op_id") not in admitted
        ),
    ]
    for row in edits["queue"]:
        cmd = row["command"]
        row["label"] = (
            next(iter(cmd.get("algo", cmd)), "") if isinstance(cmd, dict) else cmd
        )
    data["edits"] = edits
    # Temper Canvas v1 binds four files. Fold shared tables into the core input when lenses mount.
    if decks:
        data["core"] = dict(
            data["core"], candidates=data["candidates"], edits=data["edits"]
        )
    documents = {name: _input(doc) for name, doc in data.items()}
    for name in {"target", "joint"} - decks.keys():
        (directory / f"{name}.json").unlink(missing_ok=True)
    for name, payload in documents.items():
        _replace(directory, f"{name}.json", payload)

    spec = {
        "version": 1,
        "title": f"{algorithm.upper()} campaign",
        "layout": {"columns": 2, "minColumnWidth": 36},
        "inputs": {name: {"path": f"{name}.json"} for name in INPUTS},
        "panels": [
            {
                "kind": "metrics",
                "title": "Campaign",
                "from": {
                    "source": {"input": "core", "path": "summary_metrics"},
                    "items": [
                        {"label": "Dev", "value": "dev"},
                        {"label": "Held out", "value": "heldout"},
                        {"label": "Spent USD", "value": "spent_usd"},
                        {"label": "Reserved USD", "value": "reserved_usd"},
                        {"label": "In doubt USD", "value": "in_doubt_usd"},
                        {"label": "Cap USD", "value": "cap_usd"},
                        {"label": "Rollouts", "value": "rollouts_completed"},
                        {"label": "Rollouts/s", "value": "rollouts_per_second"},
                        {"label": "Active rollouts", "value": "active_rollouts"},
                        {"label": "Cache hits", "value": "cache_hits"},
                    ],
                },
            },
            {
                "kind": "series",
                "title": "Cost",
                "from": {
                    "source": {"input": "core", "path": "cost_series"},
                    "x": "step",
                    "y": "spent_usd",
                },
            },
            {
                "kind": "table",
                "title": "Candidates",
                "from": {
                    "source": {
                        "input": "candidates",
                        "path": "rows",
                        "transform": [{"op": "limit", "count": 400}],
                    },
                    "columns": [
                        {"header": "Candidate", "field": "candidate_id"},
                        {"header": "Score", "field": "score"},
                    ],
                },
                "cellStyles": [
                    {"column": "Score", "op": "gt", "value": 0, "color": "#45B78D"},
                    {"column": "Score", "op": "lt", "value": 0, "color": "#CF655F"},
                ],
            },
            {
                "kind": "table",
                "title": "Commands",
                "from": {
                    "source": {
                        "input": "edits",
                        "path": "queue",
                        "transform": [{"op": "limit", "count": 400}],
                    },
                    "columns": [
                        {"header": "Operation", "field": "op_id"},
                        {"header": "Command", "field": "label"},
                        {"header": "State", "field": "status"},
                    ],
                },
            },
        ],
    }
    spec["panels"].extend([primary_panel, *panels])
    if decks:
        spec["inputs"] = {k: {"path": f"{k}.json"} for k in ("core", "algo", *decks)}
        for panel in spec["panels"]:
            source = panel["from"]["source"]
            if source["input"] in {"candidates", "edits"}:
                source["path"] = source["input"] + "." + source["path"]
                source["input"] = "core"
        for name, doc in decks.items():
            title = doc["target_id"] if name == "target" else doc["lens"]
            spec["panels"].append(
                {
                    "kind": "table",
                    "title": title,
                    "from": {
                        "source": {
                            "input": name,
                            "path": "summary",
                            "transform": [{"op": "limit", "count": 400}],
                        },
                        "columns": [
                            {"header": k.title(), "field": k}
                            for k in ("policy", "metric", "value")
                        ],
                    },
                }
            )
    if data["core"].get("active_agents"):
        spec["panels"].insert(
            1,
            _table(
                "Active roles",
                "core",
                "active_agents",
                [("Role", "role"), ("Count", "count")],
            ),
        )
    spec["panels"].extend(lens_panels)
    # Producers may supply bounded declarative panels using their own input.
    # Validate each candidate with Temper before replacing the portable default.
    for name, hints in (
        ("algo", data["algo"].get("board")),
        (
            "target",
            next(
                (
                    r.get("view")
                    for r in reversed(decks.get("target", {}).get("rows", []))
                    if r.get("view")
                ),
                None,
            ),
        ),
    ):
        if not isinstance(hints, dict) or not isinstance(hints.get("panels"), list):
            continue
        for panel in hints["panels"][:4]:
            if (
                not isinstance(panel, dict)
                or panel.get("from", {}).get("source", {}).get("input") != name
            ):
                continue
            candidate = dict(spec, panels=[*spec["panels"], panel])
            try:
                parse_canvas_spec(json.dumps(candidate))
            except (ValueError, TypeError):
                continue
            spec = candidate
    from .tui.presentation_model import resolve_visual_profile

    target_id = decks.get("target", {}).get("target_id")
    run_id_raw = data["core"].get("run_id") if isinstance(data.get("core"), Mapping) else None
    resolved_profile = profile or resolve_visual_profile(
        "full",
        algorithm=algorithm,
        dataset=dataset or (str(target_id) if target_id else None),
        run_id=str(run_id_raw) if isinstance(run_id_raw, str) and run_id_raw else None,
        run_patch=run_patch,
        session_patch=session_patch,
    )
    if target_id:
        spec["title"] = f"{algorithm.upper()} · {target_id}"
    spec = apply_visual_profile_to_canvas(spec, resolved_profile)
    payload = json.dumps(spec, separators=(",", ":")).encode()
    base, active = directory / "view.base.json", directory / "view.active.json"
    with view_lock(directory):
        owned_default = (
            base.exists()
            and active.exists()
            and active.read_bytes() == base.read_bytes()
        )
        # A new pair can first appear after several telemetry-free revisions.
        previous = json.loads(base.read_bytes()) if base.exists() else {}
        previous_target = previous.get("title")
        if target_id and (
            not active.exists()
            or owned_default
            and previous_target != f"{algorithm.upper()} · {target_id}"
        ):
            try:
                saved = lens_registry() / (
                    lens_name(algorithm, target_id) + ".canvas.json"
                )
            except ValueError:
                saved = None
            if saved and saved.is_file() and saved.stat().st_size <= MAX_INPUT_BYTES:
                cached = saved.read_bytes()
                try:
                    configured = validate_view(cached)
                    if configured.get("inputs", {}).keys() <= spec["inputs"].keys():
                        _replace(directory, "view.active.json", cached)
                        owned_default = False
                except (ValueError, TypeError, UnicodeError):
                    pass
        _replace(directory, "view.base.json", payload)
        _replace(directory, "view.active.json", payload, preserve=not owned_default)
