"""Reflective mutation proposer for the ported `gepa-ai` specialty optimizer.

Uses upstream `gepa-ai`'s `Inputs / Generated Outputs / Feedback` reflection
prompt template and routes LLM calls through Hillclimb's native provider stack
(`hillclimb.tui.providers`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any, Optional

import httpx

from ...autoresearch.pricing import estimate_agent_cost_usd, provider_completion_allowance
from .state import EvaluationBatch

__all__ = [
    "MergeProposal",
    "MergeProposer",
    "ProposalOutcome",
    "ReflectiveMutationProposer",
    "build_reflection_prompt",
    "extract_proposed_text",
    "make_reflective_dataset",
]

_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]*)\n(.*?)```", re.DOTALL)

_REFLECTION_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
{current_instruction}
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
{reflective_dataset}
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer detailed task description about the task I wish to solve with the assistant.

Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

Provide the new instructions within ``` blocks."""


@dataclass(frozen=True, slots=True)
class ProposalOutcome:
    """Result of one reflective mutation proposal call."""

    component: str
    proposed_text: str
    raw_response: str
    tokens: int = 0
    cost_micros: int = 0
    summary: str = ""
    refusal_reason: str | None = None


def make_reflective_dataset(
    batch_rows: Sequence[Any],
    eval_batch: EvaluationBatch,
    component: str,
) -> list[dict[str, Any]]:
    """Build upstream `gepa-ai` style `Inputs / Generated Outputs / Feedback` records."""
    records: list[dict[str, Any]] = []
    for idx, (row, out, score) in enumerate(zip(batch_rows, eval_batch.outputs, eval_batch.scores)):
        trace = (
            eval_batch.trajectories[idx]
            if eval_batch.trajectories is not None and idx < len(eval_batch.trajectories)
            else None
        )
        if isinstance(out, Mapping) and {"Inputs", "Generated Outputs", "Feedback"}.issubset(out.keys()):
            records.append(dict(out))
            continue
        feedback = ""
        if isinstance(out, Mapping):
            for key in ("Feedback", "feedback", "reason", "message"):
                if out.get(key):
                    feedback = str(out[key])
                    break
        if not feedback and trace is not None:
            feedback = str(trace)
        if not feedback:
            feedback = f"Score={score:.4f} on component `{component}`."
        records.append(
            {
                "Inputs": row if isinstance(row, Mapping) else {"input": str(row)},
                "Generated Outputs": out if not isinstance(out, Mapping) else {
                    k: v for k, v in out.items() if k not in {"Feedback", "feedback"}
                },
                "Feedback": feedback,
            }
        )
    return records


def build_reflection_prompt(current_instruction: str, records: Sequence[Mapping[str, Any]]) -> str:
    """Format the canonical `gepa-ai` reflective mutation prompt."""
    formatted_chunks: list[str] = []
    for idx, rec in enumerate(records, start=1):
        chunk_lines = [f"# Example {idx}"]
        for section in ("Inputs", "Generated Outputs", "Feedback"):
            val = rec.get(section, "")
            if isinstance(val, (dict, list)):
                rendered = json.dumps(val, ensure_ascii=False, indent=2)
            else:
                rendered = str(val)
            chunk_lines.append(f"## {section}\n{rendered}")
        formatted_chunks.append("\n".join(chunk_lines))
    dataset_block = "\n\n".join(formatted_chunks) or "(no examples)"
    return _REFLECTION_TEMPLATE.format(
        current_instruction=current_instruction,
        reflective_dataset=dataset_block,
    )


def extract_proposed_text(raw_response: str, fallback: str) -> str:
    """Extract the mutated instruction from the fenced code block in `raw_response`."""
    matches = _FENCE_RE.findall(raw_response or "")
    for block in reversed(matches):
        cleaned = block.strip()
        if cleaned:
            return cleaned
    stripped = (raw_response or "").strip()
    return stripped if stripped else fallback


def _deterministic_loopback_mutate(
    current_text: str,
    records: Sequence[Mapping[str, Any]],
    generation: int,
) -> str:
    """Zero-network deterministic mutation used in loopback/synthetic smoke mode."""
    feedback_notes: list[str] = []
    for rec in records:
        fb = str(rec.get("Feedback") or "").strip()
        if fb and fb not in feedback_notes:
            feedback_notes.append(fb[:160])
        if len(feedback_notes) >= 2:
            break
    hint = "; ".join(feedback_notes) if feedback_notes else "improve accuracy and clarity"
    base = current_text.splitlines()[0].strip() if current_text.strip() else "Solve the task accurately."
    return f"{base}\n[gepa-ai gen {generation}] Guidance: {hint}"


class ReflectionLimitReached(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ReflectionUsageUnknown(RuntimeError):
    """A dispatched reflection could have incurred a charge without a usage receipt."""


class ReflectiveMutationProposer:
    """Proposes mutated component text via a custom callable, Hillclimb provider, or loopback."""

    def __init__(
        self,
        *,
        reflection_fn: Optional[Callable[[str], str]] = None,
        model: Optional[str] = None,
        loopback: bool = False,
        timeout_seconds: float = 60.0,
        reasoning_effort: str | None = None,
    ) -> None:
        self._reflection_fn = reflection_fn
        self._model = model
        self._loopback = loopback
        self._timeout_seconds = timeout_seconds
        self._reasoning_effort = reasoning_effort

    def propose(
        self,
        *,
        component: str,
        current_text: str,
        records: Sequence[Mapping[str, Any]],
        generation: int,
        remaining_micros: int | None = None,
        remaining_tokens: int | None = None,
        remaining_seconds: float | None = None,
    ) -> ProposalOutcome:
        prompt = build_reflection_prompt(current_text, records)
        if self._reflection_fn is not None:
            raw = str(self._reflection_fn(prompt))
            proposed = extract_proposed_text(raw, current_text)
            return ProposalOutcome(
                component=component,
                proposed_text=proposed,
                raw_response=raw,
                summary=f"reflected on {len(records)} examples ({component})",
            )
        if self._loopback:
            proposed = _deterministic_loopback_mutate(current_text, records, generation)
            return ProposalOutcome(
                component=component,
                proposed_text=proposed,
                raw_response=f"```\n{proposed}\n```",
                summary=f"loopback reflection gen {generation} ({component})",
            )
        return self._call_hillclimb_provider(
            component=component, current_text=current_text, prompt=prompt,
            remaining_micros=remaining_micros, remaining_tokens=remaining_tokens, remaining_seconds=remaining_seconds,
        )

    def _call_hillclimb_provider(
        self,
        *,
        component: str,
        current_text: str,
        prompt: str,
        remaining_micros: int | None,
        remaining_tokens: int | None,
        remaining_seconds: float | None,
    ) -> ProposalOutcome:
        from ...tui.providers import resolve_provider_route

        route = resolve_provider_route(self._model)
        structured = route.provider == "morph"
        system_instruction = (
            'You revise a single instruction using the supplied evaluation feedback. '
            'Return one JSON object with a non-empty string field named "replacement". '
            'Put the complete revised instruction in that field.'
        )
        # A byte per input token plus room for the provider's single-message framing.
        max_input_tokens = len(prompt.encode("utf-8")) + 256
        if structured:
            max_input_tokens += len(system_instruction.encode("utf-8"))
        # Leave room for reasoning as well as the replacement instruction.
        max_output_tokens = 8192
        if remaining_tokens is not None:
            max_output_tokens = min(max_output_tokens, remaining_tokens - max_input_tokens)
        if max_output_tokens < 1:
            raise ReflectionLimitReached("tokens_cap")
        timeout = min(self._timeout_seconds, remaining_seconds) if remaining_seconds is not None else self._timeout_seconds
        if timeout <= 0:
            raise ReflectionLimitReached("wall_time_cap")
        output_allowance = provider_completion_allowance(
            route.model, max_input_tokens, max_output_tokens, remaining_micros,
        )
        if output_allowance is None:
            raise ValueError(f"GEPA-AI reflection requires catalog pricing for {route.model}")
        if output_allowance < 1:
            raise ReflectionLimitReached("budget_cap")
        max_output_tokens = output_allowance

        headers: dict[str, str] = {
            "Authorization": f"Bearer {route.api_key}",
            "Content-Type": "application/json",
            **dict(route.extra_headers),
        }
        url = route.base_url.rstrip("/")
        effort = self._reasoning_effort or route.default_effort
        if route.wire_api == "responses":
            payload: dict[str, Any] = {
                "model": route.wire_model,
                "input": [{"role": "user", "content": prompt}],
                "store": False,
                "max_output_tokens": max_output_tokens,
                "reasoning": {"effort": effort},
            }
            endpoint = f"{url}/responses"
        else:
            payload = {
                "model": route.wire_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_output_tokens,
                "reasoning_effort": effort,
            }
            endpoint = f"{url}/chat/completions"
            if structured:
                del payload["max_tokens"]
                payload.update(
                    n=1, stream=False, max_completion_tokens=max_output_tokens,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt.removesuffix(
                            "Provide the new instructions within ``` blocks."
                        )},
                    ],
                )
            else:
                payload["temperature"] = 0.7

        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ReflectionUsageUnknown("GEPA-AI reflection did not return a usage receipt") from exc
        usage = data.get("usage") if isinstance(data, Mapping) else None
        if not isinstance(usage, Mapping):
            raise ReflectionUsageUnknown("GEPA-AI reflection returned no usage")
        input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
        metering = dict(usage)
        if isinstance(input_details, Mapping) and "cached_tokens" in input_details:
            metering["cached_tokens"] = input_details["cached_tokens"]
        charge, inputs, _, outputs = estimate_agent_cost_usd(metering, route.model)
        if charge is None or inputs is None or outputs is None:
            raise ReflectionUsageUnknown("GEPA-AI reflection returned incomplete usage")

        raw_text = ""
        refusal_reason = None
        if route.wire_api == "responses":
            if data.get("status") == "incomplete":
                refusal_reason = "incomplete_response"
            for item in data.get("output") or ():
                if isinstance(item, Mapping):
                    for part in item.get("content") or ():
                        if isinstance(part, Mapping) and part.get("type") in {"output_text", "text"}:
                            raw_text += str(part.get("text") or "")
        else:
            choices = data.get("choices") or ()
            if choices and isinstance(choices[0], Mapping):
                if choices[0].get("finish_reason") == "length":
                    refusal_reason = "output_token_limit"
                msg = choices[0].get("message") or {}
                raw_text = str(msg.get("content") or "")

        refusal_reason = refusal_reason or ("empty_response" if not raw_text.strip() else None)
        proposed = current_text
        if refusal_reason is None:
            if structured:
                try:
                    document = json.loads(raw_text.strip())
                except ValueError:
                    document = None
                replacement = document.get("replacement") if isinstance(document, Mapping) else None
                if isinstance(replacement, str) and replacement.strip():
                    proposed = replacement.strip()
                else:
                    refusal_reason = "invalid_replacement"
            else:
                proposed = extract_proposed_text(raw_text, current_text)
        return ProposalOutcome(
            component=component,
            proposed_text=proposed,
            raw_response=raw_text,
            tokens=inputs + outputs,
            cost_micros=round(charge * 1_000_000),
            summary=f"reflected via {route.model} ({component})",
            refusal_reason=refusal_reason,
        )


@dataclass(frozen=True, slots=True)
class MergeProposal:
    """Result of a Pareto-frontier crossover merge proposal."""

    parent_a_id: int
    parent_b_id: int
    merged_program: dict[str, str]
    summary: str


class MergeProposer:
    """Upstream `gepa-ai` style Pareto-frontier crossover proposer."""

    def __init__(self) -> None:
        self._attempted_pairs: set[tuple[int, int]] = set()

    def propose_merge(
        self,
        state: Any,
        *,
        mutable_keys: Sequence[str],
    ) -> Optional[MergeProposal]:
        frontier = sorted(state.pareto_frontier_ids())
        if len(frontier) < 2:
            return None

        best_pair: Optional[tuple[int, int, int]] = None
        for idx_a, cid_a in enumerate(frontier):
            cand_a = state.candidates[cid_a]
            for cid_b in frontier[idx_a + 1 :]:
                pair = (cid_a, cid_b)
                if pair in self._attempted_pairs:
                    continue
                cand_b = state.candidates[cid_b]
                if dict(cand_a.program) == dict(cand_b.program):
                    continue
                a_wins = sum(1 for sa, sb in zip(cand_a.val_scores, cand_b.val_scores) if sa > sb + 1e-12)
                b_wins = sum(1 for sa, sb in zip(cand_a.val_scores, cand_b.val_scores) if sb > sa + 1e-12)
                if a_wins == 0 or b_wins == 0:
                    continue
                complementarity = min(a_wins, b_wins)
                if best_pair is None or complementarity > best_pair[2]:
                    best_pair = (cid_a, cid_b, complementarity)

        if best_pair is None:
            return None

        cid_a, cid_b, _ = best_pair
        self._attempted_pairs.add((cid_a, cid_b))
        cand_a = state.candidates[cid_a]
        cand_b = state.candidates[cid_b]
        seed_prog = state.seed_candidate.program

        merged = dict(cand_a.program if cand_a.val_aggregate >= cand_b.val_aggregate else cand_b.program)
        taken_from_a = 0
        taken_from_b = 0
        for key in mutable_keys:
            val_a = cand_a.program.get(key, "")
            val_b = cand_b.program.get(key, "")
            val_seed = seed_prog.get(key, "")
            if val_a == val_b:
                merged[key] = val_a
            elif val_a != val_seed and val_b == val_seed:
                merged[key] = val_a
                taken_from_a += 1
            elif val_b != val_seed and val_a == val_seed:
                merged[key] = val_b
                taken_from_b += 1
            elif cand_b.mutated_component == key and cand_a.mutated_component != key:
                merged[key] = val_b
                taken_from_b += 1
            else:
                merged[key] = val_a if cand_a.val_aggregate >= cand_b.val_aggregate else val_b
                if cand_a.val_aggregate >= cand_b.val_aggregate:
                    taken_from_a += 1
                else:
                    taken_from_b += 1

        if merged == dict(cand_a.program) or merged == dict(cand_b.program):
            return None
        return MergeProposal(
            parent_a_id=cid_a,
            parent_b_id=cid_b,
            merged_program=merged,
            summary=f"merged frontier #{cid_a} + #{cid_b} ({taken_from_a}a/{taken_from_b}b)",
        )
