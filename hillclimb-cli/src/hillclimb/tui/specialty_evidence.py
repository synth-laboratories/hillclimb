"""Project published optimizer evidence into shared full-panel and preview rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from statistics import fmean

from rich.text import Text

from ..client import HillclimbError
from ..launcher import OptimizerType, recorded_algorithm_id
from ..tui_model import RunObservation

_UNREPORTED = "unreported"


def _doc(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _rows(value: object) -> list[Mapping]:
    return [row for row in value if isinstance(row, Mapping)] if isinstance(value, list) else []


def _text(value: object) -> str:
    if isinstance(value, str) and value.strip():
        return "".join(c for c in " ".join(value.split())[:240] if c.isprintable()) or _UNREPORTED
    if type(value) is int:
        return str(value)
    return _UNREPORTED


def _id(value: object) -> str:
    if isinstance(value, str) and value.startswith("sha256:") and len(value) > 22:
        return value[:22] + "…"
    return _text(value)


def _phase(value: object) -> str:
    if isinstance(value, Mapping) and len(value) == 1:
        value = next(iter(value))
    return _text(value).replace("_", " ")


def _number(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        val = float(value)
    except OverflowError:
        return None
    return val if math.isfinite(val) else None


def _score(value: object, *, signed: bool = False) -> str:
    known = _number(value)
    if known is None:
        return _UNREPORTED
    return f"{known:+.4f}" if signed else f"{known:.4f}"


def _list_count(value: object) -> str:
    return str(len(value)) if isinstance(value, list) else _UNREPORTED


@dataclass(frozen=True)
class SpecialtyEvidence:
    title: str
    fields: dict[str, tuple[str, str]]
    details: tuple[str, ...] = ()
    published: bool = True

    def preview(self, fields: Sequence[str]) -> str:
        if not any(field in self.fields for field in fields):
            return ""
        if not self.published:
            return f"{self.title} evidence unreported"
        return " · ".join(
            f"{self.fields[field][0]} {self.fields[field][1]}"
            for field in fields if field in self.fields
        )


def _gepa(algo: Mapping) -> SpecialtyEvidence:
    decisions = _rows(algo.get("decisions"))
    selected = algo.get("selected_policy")
    comparisons = [row for row in decisions if row.get("child")]
    latest = next(
        (row for row in reversed(comparisons)
         if selected and row.get("child") == selected and row.get("decision") == "frontier_accepted"),
        (comparisons or decisions or [{}])[-1],
    )
    frontier = _rows(algo.get("frontier"))
    points = {point["policy"]: point["scores"] for point in frontier
              if isinstance(point.get("policy"), str) and isinstance(point.get("scores"), list)}
    parent = latest.get("parent")
    child = latest.get("child")
    parent_scores = points.get(parent) if isinstance(parent, str) else None
    child_scores = points.get(child) if isinstance(child, str) else None
    validation = _doc(latest.get("validation"))
    delta = _number(validation.get("delta"))
    if delta is None and parent_scores and child_scores and len(parent_scores) == len(child_scores):
        scores = [_number(value) for value in (*parent_scores, *child_scores)]
        if all(value is not None for value in scores):
            n = len(parent_scores)
            try:
                delta = fmean(scores[n:]) - fmean(scores[:n])
            except OverflowError:
                pass

    coverage = _UNREPORTED
    recorded_coverage = validation.get("child_frontier_coverage")
    examples = validation.get("examples")
    weights = algo.get("instance_coverage")
    if type(recorded_coverage) is int and type(examples) is int and 0 <= recorded_coverage <= examples and examples > 0:
        coverage = f"{recorded_coverage}/{examples} instances led or tied at decision"
    elif isinstance(weights, list) and len(weights) == len(frontier):
        subject = algo.get("selected_policy") or child
        for point, count in zip(frontier, weights, strict=True):
            scores = point.get("scores")
            if subject and point.get("policy") == subject and type(count) is int and isinstance(scores, list) and 0 <= count <= len(scores):
                coverage = f"{count}/{len(scores)} instances led or tied"
                break

    history = tuple(
        f"{_id(row.get('parent'))}"
        + (f" → {_id(row['child'])}" if row.get("child") else "")
        + f" · {_phase(row.get('decision'))}"
        + (f" · {_text(row['rejection_reason'])}" if row.get("rejection_reason") else "")
        for row in reversed([row for row in decisions if row.get("decision") != "perfect_parent"][-5:])
    )
    paired = latest.get("deltas")
    details = (
        (f"Decision validation · {_text(examples)} matched examples",)
        if type(examples) is int and examples > 0 else ()
    ) + history + (
        (f"Latest minibatch evidence · {_list_count(paired)} matched comparisons",)
        if isinstance(paired, list) else ()
    )
    if latest.get("evidence_id"):
        details = (f"Decision evidence · {_text(latest['evidence_id'])}",) + details
    return SpecialtyEvidence("GEPA", {
        "stage": ("Stage", _phase(algo.get("phase"))),
        "latest_decision": ("Decision", _phase(latest.get("decision"))),
        "validation_delta": ("Validation Δ", _score(delta, signed=True)),
        "coverage": ("Coverage", coverage),
        "lineage": ("Selected policy", _id(algo.get("selected_policy"))),
    }, details, bool(algo))


def _gepa_ai(algo: Mapping) -> SpecialtyEvidence:
    if algo.get("evidence_schema") == "hillclimb.gepa-evidence.v1" or (
        isinstance(algo.get("decisions"), list)
        and any(isinstance(row, Mapping) and "decision" in row for row in algo["decisions"])
    ):
        native = _gepa(algo)
        return SpecialtyEvidence("GEPA (gepa-ai)", native.fields, native.details, native.published)
    decisions = _rows(algo.get("decisions"))
    latest = decisions[-1] if decisions else {}
    decision = _phase(latest.get("kind"))
    if latest.get("reason"):
        decision = f"{decision} ({_phase(latest['reason'])})"
    history = tuple(
        f"Generation {_text(row.get('step'))} · {_phase(row.get('kind'))} · "
        f"candidate {_id(row.get('candidate_id'))} · parents {_text(row.get('parents'))}"
        for row in reversed(decisions[-5:])
    )
    return SpecialtyEvidence("GEPA (gepa-ai)", {
        "stage": ("Stage", _phase(algo.get("phase"))),
        "latest_decision": ("Decision", decision),
        "validation_delta": ("Validation Δ", _score(latest.get("validation_delta"), signed=True)),
        "coverage": ("Validation examples", _text(latest.get("validation_examples"))),
        "lineage": ("Selected candidate", _text(algo.get("selected_candidate"))),
    }, history, bool(algo))


def _gelo(algo: Mapping) -> SpecialtyEvidence:
    promotions = _rows(algo.get("promotions"))
    latest = promotions[-1] if promotions else {}
    work = _doc(algo.get("theme_work"))
    themes = _doc(algo.get("themes"))
    scheduler = _doc(algo.get("scheduler"))
    verdict = {True: "promoted", False: "not promoted"}.get(latest.get("promoted")) if type(latest.get("promoted")) is bool else None
    if latest.get("superseded") is True:
        verdict = "superseded"
    base_mean = _number(latest.get("base_mean"))
    candidate_mean = _number(latest.get("candidate_mean"))
    paired_reward = (
        f"{_score(base_mean)} → {_score(candidate_mean)}"
        if base_mean is not None and candidate_mean is not None else _UNREPORTED
    )
    details = [
        f"Theme {_text(name)} · {_phase(item.get('status'))} · "
        f"{_list_count(item.get('checkpoints'))} checkpoints · winner {_id(item.get('winner'))}"
        for name, raw in list(themes.items())[:5] if (item := _doc(raw))
    ]
    if latest:
        details.append(f"Paired comparison · {_id(latest.get('base'))} → {_id(latest.get('candidate'))}")
    if work.get("checkpoints") is not None:
        details.append(f"Fork traversal · {_text(work.get('cursor'))}/{_list_count(work.get('checkpoints'))} checkpoints")
    rejections = _rows(algo.get("role_rejections"))
    if rejections:
        details.append(f"Latest role rejection · {_text(rejections[-1].get('message'))}")
    return SpecialtyEvidence("GELO", {
        "stage": ("Stage", _phase(algo.get("phase"))),
        "focus_theme": ("Theme", _text(work.get("theme"))),
        "latest_promotion": ("Decision", verdict or _UNREPORTED),
        "paired_delta": ("Paired Δ", _score(latest.get("mean_delta"), signed=True)),
        "paired_reward": ("Paired reward", paired_reward),
        "coverage": ("Paired seeds", _text(latest.get("paired_seeds"))),
        "forks": ("Verified forks awaiting fold", _text(scheduler.get("verified_forks_waiting_for_fold"))),
    }, tuple(details), bool(algo))


def _mapo(algo: Mapping) -> SpecialtyEvidence:
    candidates = _rows(algo.get("candidates"))
    latest = candidates[-1] if candidates else {}
    val = _doc(latest.get("val_metrics"))
    promoted = latest.get("promoted")
    verdict = ("promoted" if promoted else "not promoted") if type(promoted) is bool else _UNREPORTED
    if latest and latest.get("val_metrics") is None and promoted is False:
        verdict = "screened before validation"
    stage = algo.get("active_stage")
    stages = algo.get("stages")
    incumbent = _doc(algo.get("incumbent_val_metrics"))
    incumbent_count = incumbent.get("rollout_count")
    incumbent_measured = type(incumbent_count) is int and incumbent_count > 0
    details = [
        f"{_phase(row.get('stage'))} · "
        f"train {_score(_doc(row.get('train_metrics')).get('verified_score'))} · "
        f"validation {_score(_doc(row.get('val_metrics')).get('verified_score'))} · "
        f"{_id(row.get('parent_id'))} → {_id(row.get('policy_id'))}"
        for row in reversed(candidates[-5:])
    ]
    if incumbent_measured:
        details.insert(0, f"Incumbent validation · {_score(incumbent.get('verified_score'))} · {incumbent_count} rollouts")
    parent_validation = _doc(latest.get("incumbent_val_metrics"))
    parent_score = _number(parent_validation.get("verified_score"))
    candidate_score = _number(val.get("verified_score"))
    if parent_score is not None and candidate_score is not None:
        details.insert(0, f"Decision validation · {_score(parent_score)} → {_score(candidate_score)}")
    rejected = _rows(algo.get("rejected_proposals"))
    if rejected:
        details.append(f"Latest rejected proposal · {_phase(rejected[-1].get('stage'))} · {_text(rejected[-1].get('reason'))}")
    if isinstance(stages, list) and stages:
        details.append("Stage plan · " + " → ".join(_phase(item) for item in stages[:8]))
    return SpecialtyEvidence("MAPO", {
        "stage": ("Stage", _phase(stage)) if stage is not None else ("Phase", _phase(algo.get("phase"))),
        "latest_decision": ("Latest candidate", verdict),
        "coverage": ("Validation rollouts", _text(val.get("rollout_count"))),
        "validation": ("Validation score", _score(val.get("verified_score"))),
        "lineage": ("Incumbent", _id(algo.get("incumbent_policy"))),
    }, tuple(details), bool(algo))


def _mipro(algo: Mapping) -> SpecialtyEvidence:
    programs = _rows(algo.get("programs"))
    winner = algo.get("winner")
    selected = next((row for row in programs if winner and row.get("policy_id") == winner), {})
    label, selected_id = "Winner", winner
    if winner and programs and programs[0].get("policy_id") == winner:
        label = "Seed retained"
    if not winner:
        complete = [
            (score, row) for row in programs
            if row.get("full") is True and (score := _number(row.get("full_mean"))) is not None
        ]
        if complete:
            _, selected = max(complete, key=lambda item: item[0])
            label, selected_id = "Validation leader", selected.get("policy_id")
        elif programs:
            selected = programs[-1]
            label, selected_id = "Validating program", selected.get("policy_id")
    coverage = _text(selected.get("examples"))
    if type(selected.get("full")) is bool:
        coverage += " · full set" if selected["full"] else " · partial set"
    details = tuple(
        f"{_id(row.get('policy_id'))} · {_text(row.get('examples'))} validation examples · "
        f"paired Δ {_score(row.get('paired_delta'), signed=True)} · "
        f"full validation {_score(row.get('full_mean'))} · "
        f"acquisition {_score(row.get('acquisition'))}"
        for row in reversed(programs[-5:])
    )
    packs = algo.get("demo_packs")
    return SpecialtyEvidence("MIPRO", {
        "stage": ("Stage", _phase(algo.get("phase"))),
        "latest_decision": (label, _id(selected_id)),
        "coverage": ("Validation examples", coverage),
        "paired_delta": ("Paired Δ", _score(selected.get("paired_delta"), signed=True)),
        "demo_packs": ("Demo packs by module", ", ".join(_text(n) for n in packs[:8]) if isinstance(packs, list) and packs else _UNREPORTED),
    }, details, bool(algo))


def _ohco(algo: Mapping) -> SpecialtyEvidence:
    front = _rows(algo.get("pareto_front"))
    selected_id = algo.get("frozen_policy") or algo.get("best_base")
    selected = next((row for row in front if row.get("policy_id") == selected_id), {})
    cost = _number(selected.get("mean_cost_micros"))
    tradeoff = (
        f"reward {_score(selected.get('mean_reward'))} · cost ${cost / 1_000_000:.6f}"
        if cost is not None else _UNREPORTED
    )
    latest = next((row for row in reversed(_rows(algo.get("d2_log"))) if type(row.get("admitted")) is bool), {})
    decision = _UNREPORTED
    if latest:
        outcome = "admitted" if latest["admitted"] else "rejected"
        decision = f"{outcome} · {_text(latest.get('channel'))} · {_text(latest.get('paired_seeds'))} paired seeds"
    details = []
    parent_reward = _number(latest.get("parent_mean_reward"))
    child_reward = _number(latest.get("mean_reward"))
    if parent_reward is not None and child_reward is not None:
        details.append(f"Decision validation reward · {_score(parent_reward)} → {_score(child_reward)}")
    for row in front[-5:]:
        point_cost = _number(row.get("mean_cost_micros"))
        usd = f"${point_cost / 1_000_000:.6f}" if point_cost is not None else _UNREPORTED
        details.append(f"{_id(row.get('policy_id'))} · reward {_score(row.get('mean_reward'))} · cost {usd}")
    return SpecialtyEvidence("OHCO", {
        "stage": ("Stage", _phase(algo.get("phase"))),
        "latest_decision": ("Pareto decision", decision),
        "coverage": ("Pareto points", _list_count(algo.get("pareto_front"))),
        "hypervolume": ("Hypervolume", _score(algo.get("hypervolume"))),
        "tradeoff": ("Selected trade-off", tradeoff),
    }, tuple(details), bool(algo))


_BUILDERS = {
    "gepa": _gepa, "gepa-ai": _gepa_ai, "go-ex": _gelo, "mipro": _mipro,
    "mapo": _mapo, "ohco": _ohco,
}


def specialty_evidence(observation: RunObservation) -> SpecialtyEvidence | None:
    if observation.summary.optimizer_type is not OptimizerType.SPECIALTY:
        return None
    try:
        algorithm = recorded_algorithm_id(observation.summary.algorithm_id)
    except HillclimbError:
        return None
    build = _BUILDERS.get(algorithm)
    return build(_doc(observation.raw_visuals.get("algo"))) if build else None


def render_specialty_evidence(
    observation: RunObservation, *, width: int, fields: Sequence[str] | None = None,
) -> list[Text]:
    evidence = specialty_evidence(observation)
    if evidence is None:
        return []
    selected = evidence.fields if fields is None else {
        field: evidence.fields[field] for field in fields if field in evidence.fields
    }
    show_details = fields is None or "details" in fields
    if fields is not None and not selected and not show_details:
        return []
    rows = [Text(f"{evidence.title} evidence", style="bold cyan")]
    if evidence.published:
        rows.extend(Text(f"  {label} · {value}") for label, value in selected.values())
        if show_details:
            rows.extend(Text(f"  {detail}", style="dim") for detail in evidence.details)
    else:
        rows.append(Text("  Algorithm evidence unreported", style="dim"))
    for row in rows:
        row.truncate(width, overflow="ellipsis")
    return rows
