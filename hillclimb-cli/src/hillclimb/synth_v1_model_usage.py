"""Extract model usage and token totals from Synth v1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from .spend_authority import (
    UsageAuthority,
    UsageCoverage,
    parse_usage_authority,
    parse_usage_coverage,
)
from .tui_model import (
    MAX_RUN_LIST_ITEMS,
    ModelTokenUsage,
    optional_finite_float,
    optional_non_negative_int,
)

__all__ = []


def _parse_money_amount(raw: object) -> Optional[float]:
    if not isinstance(raw, Mapping):
        return None
    if "amount" in raw:
        inner = raw.get("amount")
        if isinstance(inner, Mapping):
            return _parse_money_amount(inner)
        return optional_finite_float(inner, field_name="money.amount")
    if isinstance(raw.get("total"), Mapping):
        return _parse_money_amount(raw["total"])
    return None


def _parse_model_token_entry(model: str, raw: object) -> Optional[ModelTokenUsage]:
    if not model.strip():
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return ModelTokenUsage(
            model=model, uncached_tokens=max(0, raw), total_tokens=max(0, raw)
        )
    if not isinstance(raw, Mapping):
        return None
    uncached = optional_non_negative_int(
        raw.get("uncached_tokens")
        if raw.get("uncached_tokens") is not None
        else raw.get("uncached_input_tokens"),
        field_name="usage.uncached_tokens",
    )
    cached = optional_non_negative_int(
        raw.get("cached_tokens")
        if raw.get("cached_tokens") is not None
        else raw.get("cached_input_tokens"),
        field_name="usage.cached_tokens",
    )
    total = optional_non_negative_int(
        raw.get("total_tokens"), field_name="usage.total_tokens"
    )
    if uncached is None:
        inp = optional_non_negative_int(
            raw.get("input_tokens")
            if raw.get("input_tokens") is not None
            else raw.get("prompt_tokens"),
            field_name="usage.input_tokens",
        )
        out = optional_non_negative_int(
            raw.get("output_tokens")
            if raw.get("output_tokens") is not None
            else raw.get("completion_tokens"),
            field_name="usage.output_tokens",
        )
        if inp is not None:
            uncached = max(0, inp - (cached or 0)) + (out or 0)
            if total is None:
                total = inp + (out or 0)
    if uncached is None and cached is None and total is None:
        return None
    calls = optional_non_negative_int(raw.get("calls"), field_name="usage.calls")
    cost_usd = optional_finite_float(raw.get("cost_usd"), field_name="usage.cost_usd")
    if cost_usd is None and raw.get("charge") is not None:
        cost_usd = _parse_money_amount(raw.get("charge"))
    if cost_usd is None and raw.get("total_charge") is not None:
        cost_usd = _parse_money_amount(raw.get("total_charge"))
    median_tps = optional_finite_float(
        raw.get("median_tps")
        if raw.get("median_tps") is not None
        else (
            raw.get("median_output_tps")
            if raw.get("median_output_tps") is not None
            else raw.get("tps_median")
        ),
        field_name="usage.median_tps",
    )
    if median_tps is None:
        cov = parse_usage_coverage(raw.get("usage_coverage"))
        coverage_allows_rate = cov is None or cov is UsageCoverage.KNOWN
        out_tok = optional_non_negative_int(
            raw.get("output_tokens")
            if raw.get("output_tokens") is not None
            else raw.get("completion_tokens"),
            field_name="usage.output_tokens",
        )
        model_ms = optional_finite_float(
            raw.get("model_time_ms"), field_name="usage.model_time_ms"
        )
        if (
            coverage_allows_rate
            and (calls is None or calls > 0)
            and out_tok is not None
            and out_tok > 0
            and model_ms is not None
            and model_ms > 0
        ):
            median_tps = round(out_tok / (model_ms / 1000.0), 1)
    return ModelTokenUsage(
        model=model,
        uncached_tokens=uncached,
        cached_tokens=cached,
        total_tokens=total,
        calls=calls,
        cost_usd=cost_usd,
        median_tps=median_tps,
    )


def _parse_model_token_collection(raw: object) -> tuple[ModelTokenUsage, ...]:
    if isinstance(raw, Mapping) and raw:
        entries: list[ModelTokenUsage] = []
        for model_name, model_data in raw.items():
            parsed = _parse_model_token_entry(str(model_name), model_data)
            if parsed is not None:
                entries.append(parsed)
        return tuple(entries)
    if isinstance(raw, list) and raw:
        entries = []
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            model_name = str(item.get("model") or item.get("model_id") or "")
            merged_item: Mapping[str, Any] = item
            nested_usage = item.get("usage")
            if isinstance(nested_usage, Mapping):
                merged_item = {**nested_usage, **item}
            parsed = _parse_model_token_entry(model_name, merged_item)
            if parsed is not None:
                entries.append(parsed)
        if not entries:
            return ()
        # Preserve order while combining duplicate model rows (e.g. multiple providers for one model).
        by_model: dict[str, ModelTokenUsage] = {}
        for entry in entries:
            prev = by_model.get(entry.model)
            if prev is None:
                by_model[entry.model] = entry
                continue
            uncached = (
                (prev.uncached_tokens or 0) + (entry.uncached_tokens or 0)
                if prev.uncached_tokens is not None or entry.uncached_tokens is not None
                else None
            )
            cached = (
                (prev.cached_tokens or 0) + (entry.cached_tokens or 0)
                if prev.cached_tokens is not None or entry.cached_tokens is not None
                else None
            )
            total = (
                (prev.total_tokens or 0) + (entry.total_tokens or 0)
                if prev.total_tokens is not None or entry.total_tokens is not None
                else None
            )
            calls = (
                (prev.calls or 0) + (entry.calls or 0)
                if prev.calls is not None or entry.calls is not None
                else None
            )
            cost_usd = (
                (prev.cost_usd or 0.0) + (entry.cost_usd or 0.0)
                if prev.cost_usd is not None or entry.cost_usd is not None
                else None
            )
            median_tps = (
                entry.median_tps if entry.median_tps is not None else prev.median_tps
            )
            by_model[entry.model] = ModelTokenUsage(
                model=entry.model,
                uncached_tokens=uncached,
                cached_tokens=cached,
                total_tokens=total,
                calls=calls,
                cost_usd=cost_usd,
                median_tps=median_tps,
            )
        return tuple(by_model.values())
    return ()


def _derive_run_tokens_total(
    snap: Mapping[str, Any],
    allocation: Optional[Mapping[str, Any]],
    run_tokens_total: Optional[int],
) -> Optional[int]:
    if type(run_tokens_total) is int and run_tokens_total >= 0:
        return run_tokens_total
    candidates: list[object] = [snap.get("tokens_total"), snap.get("total_tokens")]
    for key in ("metadata", "usage", "charge"):
        sub = snap.get(key)
        if isinstance(sub, Mapping):
            candidates.append(sub.get("total_tokens"))
            candidates.append(sub.get("tokens_total"))
    if isinstance(allocation, Mapping):
        candidates.append(allocation.get("total_tokens"))
        candidates.append(allocation.get("tokens_total"))
    for raw in candidates:
        val = optional_non_negative_int(raw, field_name="run.tokens_total")
        if val is not None:
            return val
    return None


def _extract_uncached_tokens_by_model(
    snap: Mapping[str, Any],
    visuals_doc: Optional[Mapping[str, Any]],
    allocation: Optional[Mapping[str, Any]] = None,
    report: Optional[Mapping[str, Any]] = None,
    *,
    run_tokens_total: Optional[int] = None,
) -> tuple[ModelTokenUsage, ...]:
    if isinstance(report, Mapping):
        for field_name in (
            "by_model",
            "uncached_tokens_by_model",
            "tokens_by_model",
            "usage_by_model",
            "model_usage",
        ):
            parsed_report = _parse_model_token_collection(report.get(field_name))
            if parsed_report:
                return parsed_report

    containers: list[Mapping[str, Any]] = [snap]
    for key in ("metadata", "charge", "usage"):
        sub = snap.get(key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    if isinstance(visuals_doc, Mapping):
        core = visuals_doc.get("core")
        if isinstance(core, Mapping):
            sm = core.get("summary_metrics")
            if isinstance(sm, Mapping):
                containers.append(sm)
    for container in containers:
        for field_name in (
            "uncached_tokens_by_model",
            "tokens_by_model",
            "usage_by_model",
            "model_usage",
        ):
            parsed_entries = _parse_model_token_collection(container.get(field_name))
            if parsed_entries:
                return parsed_entries

    effective_run_tokens_total = _derive_run_tokens_total(
        snap, allocation, run_tokens_total
    )
    suppress_zero_entries = (
        effective_run_tokens_total is not None and effective_run_tokens_total > 0
    )
    if isinstance(allocation, Mapping) and isinstance(allocation.get("actors"), list):
        top_auth = parse_usage_authority(allocation.get("usage_authority"))
        top_cov = parse_usage_coverage(allocation.get("usage_coverage"))
        agg: dict[str, list[int]] = {}
        for actor in allocation["actors"][:MAX_RUN_LIST_ITEMS]:
            if not isinstance(actor, Mapping):
                continue
            usage = actor.get("usage")
            if not isinstance(usage, Mapping):
                continue
            actor_auth = (
                parse_usage_authority(actor.get("usage_authority"))
                or parse_usage_authority(usage.get("usage_authority"))
                or top_auth
            )
            actor_cov = (
                parse_usage_coverage(actor.get("usage_coverage"))
                or parse_usage_coverage(usage.get("usage_coverage"))
                or top_cov
            )
            model_name = ""
            inf_assign = actor.get("inference_assignment")
            if isinstance(inf_assign, Mapping):
                model_name = str(
                    inf_assign.get("model") or inf_assign.get("profile_id") or ""
                )
            if not model_name:
                launch = actor.get("launch")
                if isinstance(launch, Mapping) and isinstance(
                    launch.get("inference"), Mapping
                ):
                    model_name = str(launch["inference"].get("profile_id") or "")
            if not model_name:
                placements = actor.get("placements")
                if (
                    isinstance(placements, list)
                    and placements
                    and isinstance(placements[-1], Mapping)
                ):
                    model_name = str(placements[-1].get("profile_id") or "")
            parsed = _parse_model_token_entry(model_name, usage)
            if parsed is None:
                continue
            zero_tokens = (
                (parsed.total_tokens is None or parsed.total_tokens == 0)
                and (parsed.uncached_tokens is None or parsed.uncached_tokens == 0)
                and (parsed.cached_tokens is None or parsed.cached_tokens == 0)
                and (parsed.calls is None or parsed.calls == 0)
            )
            if zero_tokens and (
                suppress_zero_entries
                or actor_auth is UsageAuthority.UNKNOWN
                or actor_cov
                in {
                    UsageCoverage.UNKNOWN,
                    UsageCoverage.UNMEASURED,
                    UsageCoverage.LAGGING_IN_FLIGHT,
                    UsageCoverage.PARTIAL,
                }
            ):
                continue
            bucket = agg.setdefault(parsed.model, [0, 0, 0, 0, 0, 0])
            if parsed.uncached_tokens is not None:
                bucket[0] += parsed.uncached_tokens
                bucket[3] = 1
            if parsed.cached_tokens is not None:
                bucket[1] += parsed.cached_tokens
                bucket[4] = 1
            if parsed.total_tokens is not None:
                bucket[2] += parsed.total_tokens
                bucket[5] = 1
        if agg:
            result_entries = [
                ModelTokenUsage(
                    model=m,
                    uncached_tokens=vals[0] if vals[3] else None,
                    cached_tokens=vals[1] if vals[4] else None,
                    total_tokens=vals[2] if vals[5] else None,
                )
                for m, vals in agg.items()
                if not (
                    suppress_zero_entries
                    and vals[0] == 0
                    and vals[1] == 0
                    and vals[2] == 0
                )
            ]
            if result_entries:
                return tuple(result_entries)
    return ()
