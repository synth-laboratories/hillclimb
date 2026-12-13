"""Domain-neutral per-lane lineage anchoring, peer selection, and AR semantics versioning."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .base import AgentOutcome

__all__ = [
    "AR_SEMANTICS_BY_DIVERSITY_MODE",
    "AR_SEMANTICS_V1",
    "AR_SEMANTICS_V2_LANE_ANCHORED",
    "DEFAULT_INITIAL_SEED_RETRY_MAX_TURN",
    "DEFAULT_NEAR_DUPLICATE_LINE_SIMILARITY",
    "DEFAULT_NEAR_DUPLICATE_MIN_LINES",
    "INITIAL_SEED_RETRY_MAX_TURN",
    "INITIAL_SEED_RETRY_MAX_TURN_OPTION",
    "LANE_ANCHORED_SUPPORTED_TOPOLOGIES",
    "LANE_DIVERSITY_TUNING_OPTIONS",
    "NEAR_DUPLICATE_LINE_SIMILARITY",
    "NEAR_DUPLICATE_LINE_SIMILARITY_OPTION",
    "NEAR_DUPLICATE_MIN_LINES",
    "NEAR_DUPLICATE_MIN_LINES_OPTION",
    "SWARM_DIVERSITY_MODE_OPTION",
    "VALID_AR_SEMANTICS_VERSIONS",
    "LaneDiversityConfig",
    "SwarmDiversityMode",
    "advance_lane_turn",
    "build_lane_diversity_config",
    "is_near_duplicate_code",
    "lane_anchor_outcome",
    "outcome_lane",
    "parse_lane_diversity_config",
    "parse_swarm_diversity_mode",
    "resolve_ar_semantics_version",
    "resolve_cold_lane_seed",
    "resolve_cold_slot_parent",
    "resolve_initial_slot_seed",
    "select_cold_peer",
    "select_cross_lane_peer",
    "select_legacy_peer_branch",
    "select_non_duplicate_peer",
    "select_wave_peer",
]

AR_SEMANTICS_V1: Final[str] = "ar-v1"
AR_SEMANTICS_V2_LANE_ANCHORED: Final[str] = "ar-v2-lane-anchored"

SWARM_DIVERSITY_MODE_OPTION: Final[str] = "swarm_diversity_mode"
NEAR_DUPLICATE_LINE_SIMILARITY_OPTION: Final[str] = "near_duplicate_line_similarity"
NEAR_DUPLICATE_MIN_LINES_OPTION: Final[str] = "near_duplicate_min_lines"
INITIAL_SEED_RETRY_MAX_TURN_OPTION: Final[str] = "initial_seed_retry_max_turn"
LANE_DIVERSITY_TUNING_OPTIONS: Final[frozenset[str]] = frozenset(
    {
        NEAR_DUPLICATE_LINE_SIMILARITY_OPTION,
        NEAR_DUPLICATE_MIN_LINES_OPTION,
        INITIAL_SEED_RETRY_MAX_TURN_OPTION,
    }
)
LANE_ANCHORED_SUPPORTED_TOPOLOGIES: Final[frozenset[str]] = frozenset({"agy-inspired"})
_TOPOLOGY_ALIAS_CANONICAL: Final[Mapping[str, str]] = MappingProxyType({"agy": "agy-inspired"})

# Documented default parameters for opt-in `ar-v2-lane-anchored` diversity controls.
# - 0.88 line-level ratio rejects 1-2 line cosmetic tweaks on multi-line artifacts while preserving
#   substantively different candidate lineages as distinct peers.
# - 10 minimum lines restricts fuzzy matching to multi-line artifacts so short prompts/snippets use
#   exact trimmed equality.
# - 3 initial seed retry turns caps how long a lane with zero scored outcomes retries from the
#   starter seed before falling back to the global champion.
DEFAULT_NEAR_DUPLICATE_LINE_SIMILARITY: Final[float] = 0.88
DEFAULT_NEAR_DUPLICATE_MIN_LINES: Final[int] = 10
DEFAULT_INITIAL_SEED_RETRY_MAX_TURN: Final[int] = 3

NEAR_DUPLICATE_LINE_SIMILARITY: Final[float] = DEFAULT_NEAR_DUPLICATE_LINE_SIMILARITY
NEAR_DUPLICATE_MIN_LINES: Final[int] = DEFAULT_NEAR_DUPLICATE_MIN_LINES
INITIAL_SEED_RETRY_MAX_TURN: Final[int] = DEFAULT_INITIAL_SEED_RETRY_MAX_TURN


class SwarmDiversityMode(str, Enum):
    """Named swarm lineage/diversity semantics for ``AgyInspiredTopology``."""

    LEGACY = "legacy"
    LANE_ANCHORED = "lane_anchored"


AR_SEMANTICS_BY_DIVERSITY_MODE: Final[Mapping[SwarmDiversityMode, str]] = MappingProxyType(
    {
        SwarmDiversityMode.LEGACY: AR_SEMANTICS_V1,
        SwarmDiversityMode.LANE_ANCHORED: AR_SEMANTICS_V2_LANE_ANCHORED,
    }
)
VALID_AR_SEMANTICS_VERSIONS: Final[frozenset[str]] = frozenset(
    AR_SEMANTICS_BY_DIVERSITY_MODE.values()
)


def parse_swarm_diversity_mode(raw: object) -> SwarmDiversityMode:
    """Strictly parse a ``SwarmDiversityMode``; unknown or non-string values fail closed."""
    if isinstance(raw, SwarmDiversityMode):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        for member in SwarmDiversityMode:
            if cleaned == member.value:
                return member
    valid = ", ".join(repr(m.value) for m in SwarmDiversityMode)
    raise ValueError(f"Unknown swarm_diversity_mode {raw!r}; expected one of: {valid}")


@dataclass(frozen=True, slots=True)
class LaneDiversityConfig:
    """Typed, fail-closed configuration for opt-in AR swarm lane diversity.

    Default mode is ``SwarmDiversityMode.LEGACY`` (``ar-v1``), preserving pre-``d641d105``
    behavior until ``ar-v2-lane-anchored`` is validated across non-Craftax benchmarks.
    """

    mode: SwarmDiversityMode = SwarmDiversityMode.LEGACY
    near_duplicate_line_similarity: float = DEFAULT_NEAR_DUPLICATE_LINE_SIMILARITY
    near_duplicate_min_lines: int = DEFAULT_NEAR_DUPLICATE_MIN_LINES
    initial_seed_retry_max_turn: int = DEFAULT_INITIAL_SEED_RETRY_MAX_TURN

    def __post_init__(self) -> None:
        resolved_mode = parse_swarm_diversity_mode(self.mode)
        object.__setattr__(self, "mode", resolved_mode)
        sim = self.near_duplicate_line_similarity
        if (
            isinstance(sim, bool)
            or not isinstance(sim, (int, float))
            or not math.isfinite(float(sim))
            or not (0.0 < float(sim) <= 1.0)
        ):
            raise ValueError(
                f"{NEAR_DUPLICATE_LINE_SIMILARITY_OPTION} must be a finite float in (0, 1], "
                f"got {sim!r}"
            )
        object.__setattr__(self, "near_duplicate_line_similarity", float(sim))
        if type(self.near_duplicate_min_lines) is not int or self.near_duplicate_min_lines < 1:
            raise ValueError(
                f"{NEAR_DUPLICATE_MIN_LINES_OPTION} must be a positive integer, "
                f"got {self.near_duplicate_min_lines!r}"
            )
        if type(self.initial_seed_retry_max_turn) is not int or self.initial_seed_retry_max_turn < 1:
            raise ValueError(
                f"{INITIAL_SEED_RETRY_MAX_TURN_OPTION} must be a positive integer, "
                f"got {self.initial_seed_retry_max_turn!r}"
            )

    @property
    def semantics_version(self) -> str:
        """Canonical AR semantics version stamped into provenance, receipts, and summaries."""
        return AR_SEMANTICS_BY_DIVERSITY_MODE[self.mode]

    @property
    def lane_anchoring_enabled(self) -> bool:
        return self.mode is SwarmDiversityMode.LANE_ANCHORED

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "ar_semantics_version": self.semantics_version,
            NEAR_DUPLICATE_LINE_SIMILARITY_OPTION: self.near_duplicate_line_similarity,
            NEAR_DUPLICATE_MIN_LINES_OPTION: self.near_duplicate_min_lines,
            INITIAL_SEED_RETRY_MAX_TURN_OPTION: self.initial_seed_retry_max_turn,
        }


def build_lane_diversity_config(
    *,
    swarm_diversity_mode: SwarmDiversityMode | str | None = None,
    diversity_config: LaneDiversityConfig | None = None,
) -> LaneDiversityConfig:
    """Construct a validated ``LaneDiversityConfig`` from explicit mode and/or config args."""
    if diversity_config is not None:
        if not isinstance(diversity_config, LaneDiversityConfig):
            raise ValueError(
                f"diversity_config must be LaneDiversityConfig, got {type(diversity_config).__name__}"
            )
        if swarm_diversity_mode is not None:
            parsed_mode = parse_swarm_diversity_mode(swarm_diversity_mode)
            if diversity_config.mode is not parsed_mode:
                raise ValueError(
                    f"Conflicting swarm_diversity_mode ({parsed_mode.value!r}) and "
                    f"diversity_config.mode ({diversity_config.mode.value!r})"
                )
        return diversity_config
    if swarm_diversity_mode is not None:
        return LaneDiversityConfig(mode=parse_swarm_diversity_mode(swarm_diversity_mode))
    return LaneDiversityConfig()


def parse_lane_diversity_config(
    options: Mapping[str, object] | None,
    *,
    base: LaneDiversityConfig | None = None,
) -> LaneDiversityConfig:
    """Resolve and validate ``LaneDiversityConfig`` from topology/controller options."""
    eff_base = base if base is not None else LaneDiversityConfig()
    if options is None:
        return eff_base
    if not isinstance(options, Mapping):
        raise TypeError(f"topology options must be a mapping, got {type(options).__name__}")

    mode = (
        parse_swarm_diversity_mode(options[SWARM_DIVERSITY_MODE_OPTION])
        if SWARM_DIVERSITY_MODE_OPTION in options
        else eff_base.mode
    )
    present_tuning = sorted(k for k in LANE_DIVERSITY_TUNING_OPTIONS if k in options)
    if present_tuning and mode is not SwarmDiversityMode.LANE_ANCHORED:
        raise ValueError(
            f"Lane diversity options {present_tuning} require "
            f"{SWARM_DIVERSITY_MODE_OPTION}={SwarmDiversityMode.LANE_ANCHORED.value!r}"
        )

    return LaneDiversityConfig(
        mode=mode,
        near_duplicate_line_similarity=options.get(  # type: ignore[arg-type]
            NEAR_DUPLICATE_LINE_SIMILARITY_OPTION,
            eff_base.near_duplicate_line_similarity,
        ),
        near_duplicate_min_lines=options.get(  # type: ignore[arg-type]
            NEAR_DUPLICATE_MIN_LINES_OPTION,
            eff_base.near_duplicate_min_lines,
        ),
        initial_seed_retry_max_turn=options.get(  # type: ignore[arg-type]
            INITIAL_SEED_RETRY_MAX_TURN_OPTION,
            eff_base.initial_seed_retry_max_turn,
        ),
    )


def resolve_ar_semantics_version(
    topology_name: str | None,
    options: Mapping[str, object] | None = None,
) -> str:
    """Validate options for ``topology_name`` and return its canonical ``ar_semantics_version``."""
    cfg = parse_lane_diversity_config(options)
    if cfg.lane_anchoring_enabled and topology_name is not None:
        norm = topology_name.strip().lower().replace("_", "-")
        norm = _TOPOLOGY_ALIAS_CANONICAL.get(norm, norm)
        if norm not in LANE_ANCHORED_SUPPORTED_TOPOLOGIES:
            supported = ", ".join(sorted(LANE_ANCHORED_SUPPORTED_TOPOLOGIES))
            raise ValueError(
                f"{SWARM_DIVERSITY_MODE_OPTION}={cfg.mode.value!r} is only supported for "
                f"topologies [{supported}], got {topology_name!r}"
            )
    return cfg.semantics_version


def _is_better(candidate: float, reference: float, *, minimize: bool) -> bool:
    return candidate < reference if minimize else candidate > reference


def _format_score_text(score: float | None) -> str:
    return "none" if score is None else f"{float(score):.4g}"


def outcome_lane(tag: str) -> int | None:
    """Parse worker lane id from a slot tag like ``r3-w2``; returns None if absent."""
    if not tag:
        return None
    marker = "-w"
    idx = tag.rfind(marker)
    if idx < 0:
        return None
    suffix = tag[idx + len(marker) :]
    if not suffix.isdigit():
        return None
    lane = int(suffix)
    return lane if lane >= 1 else None


def is_near_duplicate_code(
    left: str | None,
    right: str | None,
    *,
    threshold: float = DEFAULT_NEAR_DUPLICATE_LINE_SIMILARITY,
    min_lines: int = DEFAULT_NEAR_DUPLICATE_MIN_LINES,
) -> bool:
    """Return True when two candidate artifacts are identical or near-clone multi-line edits."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not (0.0 < float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be a finite float in (0, 1], got {threshold!r}")
    if type(min_lines) is not int or min_lines < 1:
        raise ValueError(f"min_lines must be a positive integer, got {min_lines!r}")
    a = (left or "").strip()
    b = (right or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    a_lines = a.splitlines()
    b_lines = b.splitlines()
    if len(a_lines) < min_lines or len(b_lines) < min_lines:
        return False
    shorter = min(len(a_lines), len(b_lines))
    longer = max(len(a_lines), len(b_lines))
    if shorter / longer < threshold:
        return False
    return difflib.SequenceMatcher(None, a_lines, b_lines).ratio() >= threshold


def lane_anchor_outcome(
    outcomes: Sequence[AgentOutcome],
    worker_lane: int,
    *,
    minimize: bool,
) -> AgentOutcome | None:
    """Return ``worker_lane``'s best scored lineage anchor, guarded against non-improving synth clones.

    A ``synthesizer`` outcome is seeded from the global champion (which may belong to another lane).
    It only advances ``worker_lane``'s own anchor when it strictly improves over all prior scores from
    other lanes (a genuine crossover breakthrough) or when no other lane has scored yet.
    """
    if type(worker_lane) is not int or worker_lane < 1:
        raise ValueError(f"worker_lane must be >= 1, got {worker_lane!r}")
    best_other_score: float | None = None
    best_anchor: AgentOutcome | None = None

    for out in outcomes:
        if out.score is None or not (out.policy_code or "").strip():
            continue
        score = float(out.score)
        lane = outcome_lane(out.tag)
        if lane != worker_lane:
            if best_other_score is None or _is_better(score, best_other_score, minimize=minimize):
                best_other_score = score
            continue
        if (
            out.role == "synthesizer"
            and best_other_score is not None
            and not _is_better(score, best_other_score, minimize=minimize)
        ):
            continue
        if best_anchor is None or _is_better(score, float(best_anchor.score), minimize=minimize):  # type: ignore[arg-type]
            best_anchor = out

    return best_anchor


def select_legacy_peer_branch(
    distinct: Sequence[AgentOutcome],
    incumbent_code: str | None,
) -> AgentOutcome | None:
    """Legacy ``ar-v1`` peer selector: strongest top-2 branch whose trimmed text differs from incumbent."""
    if len(distinct) < 2:
        return None
    incumbent_sig = (incumbent_code or "").strip()
    primary, runner_up = distinct[0], distinct[1]
    if incumbent_sig and (runner_up.policy_code or "").strip() == incumbent_sig:
        return primary if (primary.policy_code or "").strip() != incumbent_sig else None
    return runner_up


def select_cross_lane_peer(
    outcomes: Sequence[AgentOutcome],
    incumbent_code: str | None,
    incumbent_tag: str | None,
    *,
    minimize: bool,
    config: LaneDiversityConfig | None = None,
) -> AgentOutcome | None:
    """Select the strongest genuinely distinct peer branch for synthesis, preferring another lane."""
    cfg = config if config is not None else LaneDiversityConfig(mode=SwarmDiversityMode.LANE_ANCHORED)
    incumbent_lane = outcome_lane(incumbent_tag or "")
    other_lanes = sorted(
        {
            lane
            for out in outcomes
            if out.score is not None
            and (out.policy_code or "").strip()
            and (lane := outcome_lane(out.tag)) is not None
            and lane != incumbent_lane
        }
    )

    cross_lane_anchors: list[AgentOutcome] = []
    for lane in other_lanes:
        anchor = lane_anchor_outcome(outcomes, lane, minimize=minimize)
        if anchor is not None and not is_near_duplicate_code(
            anchor.policy_code,
            incumbent_code,
            threshold=cfg.near_duplicate_line_similarity,
            min_lines=cfg.near_duplicate_min_lines,
        ):
            cross_lane_anchors.append(anchor)
    if cross_lane_anchors:
        cross_lane_anchors.sort(key=lambda o: float(o.score), reverse=not minimize)  # type: ignore[arg-type]
        return cross_lane_anchors[0]

    scored = sorted(
        (out for out in outcomes if out.score is not None and (out.policy_code or "").strip()),
        key=lambda o: float(o.score),  # type: ignore[arg-type]
        reverse=not minimize,
    )
    for out in scored:
        if not is_near_duplicate_code(
            out.policy_code,
            incumbent_code,
            threshold=cfg.near_duplicate_line_similarity,
            min_lines=cfg.near_duplicate_min_lines,
        ):
            return out
    return None


def select_non_duplicate_peer(
    distinct: Sequence[AgentOutcome],
    incumbent_code: str | None,
    *,
    config: LaneDiversityConfig | None = None,
) -> AgentOutcome | None:
    """Return the strongest scored branch genuinely distinct from the incumbent."""
    if len(distinct) < 2:
        return None
    cfg = config if config is not None else LaneDiversityConfig(mode=SwarmDiversityMode.LANE_ANCHORED)
    for branch in (distinct[1], distinct[0], *distinct[2:]):
        if not is_near_duplicate_code(
            branch.policy_code,
            incumbent_code,
            threshold=cfg.near_duplicate_line_similarity,
            min_lines=cfg.near_duplicate_min_lines,
        ):
            return branch
    return None


def select_wave_peer(
    distinct: Sequence[AgentOutcome],
    incumbent_code: str | None,
    *,
    config: LaneDiversityConfig,
) -> AgentOutcome | None:
    """Dispatch wave-mode synthesis peer selection according to ``config.mode``."""
    if config.lane_anchoring_enabled:
        return select_non_duplicate_peer(distinct, incumbent_code, config=config)
    return select_legacy_peer_branch(distinct, incumbent_code)


def select_cold_peer(
    outcomes: Sequence[AgentOutcome],
    distinct: Sequence[AgentOutcome],
    incumbent_code: str | None,
    incumbent_tag: str | None,
    *,
    minimize: bool,
    config: LaneDiversityConfig,
) -> AgentOutcome | None:
    """Dispatch continuous-pool cold-start peer selection according to ``config.mode``."""
    if config.lane_anchoring_enabled:
        return select_cross_lane_peer(
            outcomes, incumbent_code, incumbent_tag, minimize=minimize, config=config
        )
    return select_legacy_peer_branch(distinct, incumbent_code)


def advance_lane_turn(
    state_meta: MutableMapping[str, object],
    *,
    worker_lane: int,
    slot_index: int,
    workers: int,
) -> int:
    """Increment and persist ``worker_lane``'s 1-indexed turn counter in ``state_meta``."""
    lane_turns = state_meta.setdefault("lane_turns", {})
    if isinstance(lane_turns, dict):
        lane_key = str(worker_lane)
        str_turn = lane_turns.get(lane_key)
        legacy_turn = lane_turns.pop(worker_lane, None)
        prev_turn = max(
            int(str_turn) if str_turn is not None else 0,
            int(legacy_turn) if legacy_turn is not None else 0,
        )
        lane_turn = prev_turn + 1
        lane_turns[lane_key] = lane_turn
        return lane_turn
    return (slot_index // workers) + 1


def resolve_initial_slot_seed(
    slot_index: int,
    state_meta: MutableMapping[str, object],
    champion_code: str | None,
    *,
    config: LaneDiversityConfig,
) -> str | None:
    """Return initial-wave slot ``seed_policy_code`` (`None` in legacy ``ar-v1``)."""
    if not config.lane_anchoring_enabled:
        return None
    if slot_index == 0 and champion_code:
        state_meta.setdefault("initial_seed_code", champion_code)
    raw_initial = state_meta.get("initial_seed_code")
    return raw_initial if isinstance(raw_initial, str) and raw_initial else None


def resolve_cold_lane_seed(
    outcomes: Sequence[AgentOutcome],
    *,
    worker_lane: int,
    lane_turn: int,
    workers: int,
    champion_code: str | None,
    champion_tag: str | None,
    champion_score: float | None,
    initial_seed_code: str | None,
    minimize: bool,
    config: LaneDiversityConfig | None = None,
) -> tuple[str | None, str, float | None, bool]:
    """Resolve ``(seed_code, parent_tag, parent_score, is_distinct_lane_branch)`` for a cold-start slot."""
    cfg = config if config is not None else LaneDiversityConfig(mode=SwarmDiversityMode.LANE_ANCHORED)
    champ_tag = champion_tag or "seed"
    if workers < 2:
        return champion_code, champ_tag, champion_score, False

    anchor = lane_anchor_outcome(outcomes, worker_lane, minimize=minimize)
    if anchor is not None and anchor.policy_code:
        is_distinct = (anchor.policy_code or "").strip() != (champion_code or "").strip()
        return anchor.policy_code, anchor.tag, anchor.score, is_distinct

    if (
        lane_turn <= cfg.initial_seed_retry_max_turn
        and initial_seed_code
        and initial_seed_code.strip() != (champion_code or "").strip()
    ):
        return initial_seed_code, "seed", None, True

    return champion_code, champ_tag, champion_score, False


def resolve_cold_slot_parent(
    outcomes: Sequence[AgentOutcome],
    *,
    worker_lane: int,
    lane_turn: int,
    workers: int,
    champion_code: str | None,
    champion_tag: str | None,
    champion_score: float | None,
    champ_txt: str,
    state_meta: Mapping[str, object],
    minimize: bool,
    config: LaneDiversityConfig,
) -> tuple[str | None, str, str]:
    """Resolve ``(slot_seed_code, parent_desc, board_parent)`` for a cold-start author/verifier slot."""
    champ_label = champion_tag or "seed"
    default_desc = f"starting from champion `{champ_label}` (@ {champ_txt})"
    default_board = f"champion `{champ_txt}`"
    if not config.lane_anchoring_enabled:
        return champion_code, default_desc, default_board

    raw_initial = state_meta.get("initial_seed_code")
    initial_seed = raw_initial if isinstance(raw_initial, str) and raw_initial else None
    slot_seed_code, parent_tag, parent_score, is_lane_branch = resolve_cold_lane_seed(
        outcomes,
        worker_lane=worker_lane,
        lane_turn=lane_turn,
        workers=workers,
        champion_code=champion_code,
        champion_tag=champion_tag,
        champion_score=champion_score,
        initial_seed_code=initial_seed,
        minimize=minimize,
        config=config,
    )
    if not is_lane_branch:
        return slot_seed_code, default_desc, default_board
    parent_desc = (
        f"continuing lane {worker_lane} branch `{parent_tag}` "
        f"(@ {_format_score_text(parent_score)}; global champion `{champ_label}` @ {champ_txt})"
    )
    return slot_seed_code, parent_desc, f"lane-{worker_lane} `{parent_tag}`"
