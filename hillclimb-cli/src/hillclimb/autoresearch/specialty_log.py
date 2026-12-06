"""Searchable `logs/specialty.jsonl` stream for specialty-optimizer runs (GEPA/MIPRO/GELO/MAPO/OHCO).

Writes candidate proposals, evaluation results, usage, errors, and phase transitions through
`RunLogEmitter` so `search_run_logs` and `GET /v1/runs/{id}/logs` find them while the run is live.
Every method swallows its own failures: logging must never fail a run.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .run_logs import LogKind, RunLogEmitter
from .target_types import TargetEvalResult, TargetEvalStatus

__all__ = ["SPECIALTY_STREAM", "NullRunLog", "SpecialtyRunLog", "specialty_run_log_for"]

SPECIALTY_STREAM = "specialty"
_TEXT_CHARS_MAX = 600
_TRACEBACK_FRAMES = 6

_log = logging.getLogger(__name__)
_RESERVED_FIELDS = frozenset({"kind", "message", "algorithm"})
_SCALAR = (str, int, float, bool, type(None))


def _clip(text: str, limit: int = _TEXT_CHARS_MAX) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class SpecialtyRunLog:
    """Best-effort observer that turns runner checkpoints into emit records."""

    def __init__(self, run_dir: Path, algorithm: str) -> None:
        self.algorithm = algorithm
        self._emitter: Optional[RunLogEmitter] = None
        try:
            self._emitter = RunLogEmitter(run_dir, SPECIALTY_STREAM)
        except Exception as exc:  # noqa: BLE001 - logging must never fail the run
            _log.warning("specialty run log disabled for %s: %s", run_dir, exc)

    def _emit(self, kind: LogKind, message: str, **fields: Any) -> None:
        if self._emitter is None:
            return
        try:
            self._emitter.emit(kind.value, message, algorithm=self.algorithm, **fields)
        except Exception as exc:  # noqa: BLE001
            _log.warning("specialty run log write failed: %s", exc)

    def phase(self, phase: str, message: str, **fields: Any) -> None:
        """Record a phase transition (seed, step start, stop)."""
        self._emit(LogKind.EVENT, message, phase=phase, **fields)

    def candidate(
        self,
        *,
        slot_tag: str,
        role: str,
        model: str,
        step: int,
        candidate_id: str,
        candidate_map: Mapping[str, str],
        res: TargetEvalResult,
        promoted: bool,
        champion_score: Optional[float],
    ) -> None:
        """Record one settled candidate: proposal, evaluation, usage, and any failure."""
        try:
            base = {"slot": slot_tag, "role": role, "model": model, "step": step, "candidate_id": candidate_id}
            summary = res.metadata.get("hypothesis_summary")
            proposal = (
                summary
                if isinstance(summary, str) and summary.strip()
                else (res.artifact_code or next(iter(candidate_map.values()), "") or "")
            )
            levers = ",".join(sorted(candidate_map)) or None
            self._emit(LogKind.MESSAGE, f"proposal {slot_tag}: {_clip(str(proposal))}", levers=levers, **base)

            verdict = "keep" if promoted else ("fail" if res.status is not TargetEvalStatus.OK else "discard")
            score_txt = "none" if res.score is None else f"{res.score:.4f}"
            champ_txt = "none" if champion_score is None else f"{champion_score:.4f}"
            self._emit(
                LogKind.EVENT,
                f"evaluated {slot_tag}: score={score_txt} status={res.status.value} verdict={verdict} champion={champ_txt}",
                phase="evaluated",
                score=res.score,
                raw_score=res.raw_score,
                eval_status=res.status.value,
                verdict=verdict,
                promoted=promoted,
                wall_seconds=round(float(res.wall_seconds), 2),
                **base,
            )

            if res.input_tokens is not None or res.output_tokens is not None or res.llm_cost_usd is not None:
                in_t, out_t = res.input_tokens or 0, res.output_tokens or 0
                cost_txt = "unmeasured" if res.llm_cost_usd is None else f"${res.llm_cost_usd:.4f}"
                self._emit(
                    LogKind.USAGE,
                    f"usage {slot_tag} {model}: in={in_t} cached={res.cached_tokens or 0} out={out_t} cost={cost_txt}",
                    input_tokens=res.input_tokens,
                    cached_tokens=res.cached_tokens,
                    output_tokens=res.output_tokens,
                    llm_cost_usd=res.llm_cost_usd,
                    compute_cost_usd=res.compute_cost_usd,
                    **base,
                )

            if res.status is not TargetEvalStatus.OK:
                diag = "; ".join(d for d in res.diagnostics if d) or "no diagnostics"
                self._emit(
                    LogKind.ERROR,
                    f"{res.status.value} {slot_tag}: {_clip(diag, 1_500)}",
                    eval_status=res.status.value,
                    in_doubt=res.in_doubt,
                    timed_out=res.timed_out,
                    **base,
                )
        except Exception as exc:  # noqa: BLE001
            _log.warning("specialty candidate log failed: %s", exc)

    def failure(self, exc: BaseException, *, stage: str) -> None:
        """Record a run-level exception with a bounded traceback summary."""
        try:
            frames = traceback.extract_tb(exc.__traceback__)[-_TRACEBACK_FRAMES:]
            where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(frames))
            self._emit(
                LogKind.ERROR,
                f"{stage} failed: {type(exc).__name__}: {_clip(str(exc), 1_000)}",
                phase=stage,
                error_type=type(exc).__name__,
                traceback=where or None,
            )
        except Exception as log_exc:  # noqa: BLE001
            _log.warning("specialty failure log failed: %s", log_exc)


    def runner_event(self, kind: str, extra: Mapping[str, Any]) -> None:
        """Mirror one runner event (e.g. a daemon specialty loop's `run.<kind>`) into the stream."""
        try:
            low = kind.lower()
            if any(w in low for w in ("fail", "error", "refus")):
                log_kind = LogKind.ERROR
            elif "usage" in low:
                log_kind = LogKind.USAGE
            elif any(w in low for w in ("propos", "candidate", "hypothes")):
                log_kind = LogKind.MESSAGE
            else:
                log_kind = LogKind.EVENT
            fields = {k: v for k, v in extra.items() if isinstance(v, _SCALAR) and k not in _RESERVED_FIELDS}
            detail = " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)
            self._emit(log_kind, _clip(f"{kind} {detail}".strip()), event=kind, **fields)
        except Exception as exc:  # noqa: BLE001
            _log.warning("specialty runner event log failed: %s", exc)

    def tee_emit(self, emit_event: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        """Wrap a server `emit_event(run_id, kind=..., extra=...)` so every event is also logged here."""

        def _emit_event(*args: Any, **kwargs: Any) -> dict[str, Any]:
            out = emit_event(*args, **kwargs)
            extra = kwargs.get("extra")
            self.runner_event(str(kwargs.get("kind") or "update").removeprefix("run."), extra if isinstance(extra, Mapping) else {})
            return out

        return _emit_event


class NullRunLog(SpecialtyRunLog):
    """No-op run log so runners call hooks unconditionally (non-specialty runs log nothing)."""

    def __init__(self) -> None:
        self.algorithm = ""
        self._emitter = None


def specialty_run_log_for(run_dir: Path, *, optimizer_type: Any, algorithm: Any) -> Optional[SpecialtyRunLog]:
    """Return a `SpecialtyRunLog` for specialty runs, `None` otherwise (or if anything goes wrong)."""
    try:
        if str(optimizer_type or "").strip().lower() != "specialty":
            return None
        return SpecialtyRunLog(Path(run_dir), str(algorithm or "specialty"))
    except Exception as exc:  # noqa: BLE001
        _log.warning("specialty run log unavailable: %s", exc)
        return None
