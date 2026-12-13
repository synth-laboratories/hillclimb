"""Typed per-request GEPA ``proposer_guidance`` validation, digest, and prompt rendering.

Matches Rust ``hillclimb_contracts::proposer_guidance`` byte-for-byte:
- identical bounds (`MAX_PROGRAM_CHARS`, `MAX_LEVER_CHARS`, `MAX_TOTAL_CHARS`),
- identical typed refusal codes (`proposer_guidance_*`),
- identical canonical UTF-8 JSON and `proposer_guidance_sha256`, and
- identical `## Request Proposer Guidance` rendering for active levers across
  Hillclimb (`nonstrict`, `early_reject`, `strict`) and upstream `gepa-ai`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from types import MappingProxyType
from typing import Any, Optional

from .request.errors import RequestRefusalError

__all__ = [
    "DEFAULT_GEPA_AI_PROMPT_TEMPLATE",
    "MAX_LEVER_CHARS",
    "MAX_PROGRAM_CHARS",
    "MAX_TOTAL_CHARS",
    "PROPOSER_GUIDANCE_ERROR_CODES",
    "RESERVED_TEMPLATE_PLACEHOLDERS",
    "STRICT_GUIDANCE_POLICY",
    "ProposerGuidanceSpec",
    "ProposerGuidanceValidationError",
    "attach_proposer_guidance_fields",
    "build_gepa_ai_reflection_prompt_templates",
    "normalize_campaign_proposer_guidance",
    "normalize_proposer_guidance",
    "proposer_guidance_digest_tag",
    "read_run_dir_proposer_guidance",
    "render_gepa_ai_reflection_templates",
    "render_proposer_guidance_for_lever",
    "render_proposer_guidance_for_levers",
    "resolve_proposer_guidance_conflict",
]

MAX_PROGRAM_CHARS = 8_192
MAX_LEVER_CHARS = 4_096
MAX_TOTAL_CHARS = 16_384

RESERVED_TEMPLATE_PLACEHOLDERS: tuple[str, ...] = ("<curr_param>", "<side_info>")

PROPOSER_GUIDANCE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "proposer_guidance_empty",
        "proposer_guidance_blank_program",
        "proposer_guidance_invalid_char",
        "proposer_guidance_reserved_placeholder",
        "proposer_guidance_program_too_long",
        "proposer_guidance_blank_lever_name",
        "proposer_guidance_blank_lever_value",
        "proposer_guidance_lever_too_long",
        "proposer_guidance_total_too_long",
        "proposer_guidance_unknown_lever",
        "proposer_guidance_invalid_format",
        "proposer_guidance_conflict",
        "proposer_guidance_unsupported_algorithm",
    }
)

STRICT_GUIDANCE_POLICY = "shared_identical_prompt_guidance"

_ALLOWED_TOP_KEYS = frozenset({"program", "levers"})

# Byte-for-byte match with pinned upstream `gepa` (3f160c29)
# `gepa.strategies.instruction_proposal.InstructionProposalSignature.default_prompt_template`.
DEFAULT_GEPA_AI_PROMPT_TEMPLATE = (
    "I provided an assistant with the following instructions to perform a task for me:\n"
    "```\n"
    "<curr_param>\n"
    "```\n\n"
    "The following are examples of different task inputs provided to the assistant along with "
    "the assistant's response for each of them, and some feedback on how the assistant's "
    "response could be better:\n"
    "```\n"
    "<side_info>\n"
    "```\n\n"
    "Your task is to write a new instruction for the assistant.\n\n"
    "Read the inputs carefully and identify the input format and infer detailed task description "
    "about the task I wish to solve with the assistant.\n\n"
    "Read all the assistant responses and the corresponding feedback. Identify all niche and "
    "domain specific factual information about the task and include it in the instruction, as "
    "a lot of it may not be available to the assistant in the future. The assistant may have "
    "utilized a generalizable strategy to solve the task, if so, include that in the instruction "
    "as well.\n\n"
    "Provide the new instructions within ``` blocks."
)

_GEPA_AI_CLOSING_MARKER = "Provide the new instructions within ``` blocks."


class ProposerGuidanceValidationError(RequestRefusalError):
    """Typed refusal for invalid ``proposer_guidance`` payloads across SDK, CLI, and MCP."""


@dataclass(frozen=True, slots=True)
class ProposerGuidanceSpec:
    """Validated, immutable per-request GEPA proposer guidance (verbatim text preserved)."""

    program: Optional[str] = None
    levers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.program is not None and not isinstance(self.program, str):
            raise ProposerGuidanceValidationError(
                f"proposer_guidance.program must be a string, got {type(self.program).__name__}",
                code="proposer_guidance_invalid_format",
                field="proposer_guidance.program",
            )
        if not isinstance(self.levers, Mapping):
            raise ProposerGuidanceValidationError(
                f"proposer_guidance.levers must be a mapping, got {type(self.levers).__name__}",
                code="proposer_guidance_invalid_format",
                field="proposer_guidance.levers",
            )
        ordered: dict[str, str] = {}
        for key, value in sorted(self.levers.items(), key=lambda kv: str(kv[0])):
            if not isinstance(key, str):
                raise ProposerGuidanceValidationError(
                    f"proposer_guidance.levers keys must be strings, got {type(key).__name__}",
                    code="proposer_guidance_invalid_format",
                    field="proposer_guidance.levers",
                )
            if not isinstance(value, str):
                raise ProposerGuidanceValidationError(
                    f"proposer_guidance.levers[{key!r}] must be a string, got {type(value).__name__}",
                    code="proposer_guidance_invalid_format",
                    field=f"proposer_guidance.levers.{key}",
                )
            ordered[key] = value
        object.__setattr__(self, "levers", MappingProxyType(ordered))
        self.validate(allowed_levers=None)

    def validate(
        self,
        *,
        allowed_levers: Optional[Sequence[str]] = None,
        field: str = "proposer_guidance",
    ) -> None:
        """Validate non-emptiness, character bounds, NUL absence, and optional lever set."""
        if self.program is None and not self.levers:
            raise ProposerGuidanceValidationError(
                f"{field} must specify a non-empty program or at least one lever entry",
                code="proposer_guidance_empty",
                field=field,
            )

        total_chars = 0
        if self.program is not None:
            if "\x00" in self.program:
                raise ProposerGuidanceValidationError(
                    f"{field}.program must not contain NUL characters",
                    code="proposer_guidance_invalid_char",
                    field=f"{field}.program",
                )
            for placeholder in RESERVED_TEMPLATE_PLACEHOLDERS:
                if placeholder in self.program:
                    raise ProposerGuidanceValidationError(
                        f"{field}.program must not contain reserved template placeholder {placeholder!r}",
                        code="proposer_guidance_reserved_placeholder",
                        field=f"{field}.program",
                    )
            if not self.program.strip():
                raise ProposerGuidanceValidationError(
                    f"{field}.program must be a non-empty, non-whitespace string",
                    code="proposer_guidance_blank_program",
                    field=f"{field}.program",
                )
            prog_len = len(self.program)
            if prog_len > MAX_PROGRAM_CHARS:
                raise ProposerGuidanceValidationError(
                    f"{field}.program length ({prog_len} chars) exceeds limit ({MAX_PROGRAM_CHARS} chars)",
                    code="proposer_guidance_program_too_long",
                    field=f"{field}.program",
                )
            total_chars += prog_len

        for lever, text in self.levers.items():
            if "\x00" in lever:
                raise ProposerGuidanceValidationError(
                    f"{field}.levers key {lever!r} must not contain NUL characters",
                    code="proposer_guidance_invalid_char",
                    field=f"{field}.levers",
                )
            if not lever.strip() or lever.strip() != lever:
                raise ProposerGuidanceValidationError(
                    f"{field}.levers keys must be non-empty strings without leading/trailing whitespace",
                    code="proposer_guidance_blank_lever_name",
                    field=f"{field}.levers",
                )
            for placeholder in RESERVED_TEMPLATE_PLACEHOLDERS:
                if placeholder in lever:
                    raise ProposerGuidanceValidationError(
                        f"{field}.levers key {lever!r} must not contain reserved template placeholder {placeholder!r}",
                        code="proposer_guidance_reserved_placeholder",
                        field=f"{field}.levers",
                    )
            if "\x00" in text:
                raise ProposerGuidanceValidationError(
                    f"{field}.levers[{lever!r}] must not contain NUL characters",
                    code="proposer_guidance_invalid_char",
                    field=f"{field}.levers.{lever}",
                )
            for placeholder in RESERVED_TEMPLATE_PLACEHOLDERS:
                if placeholder in text:
                    raise ProposerGuidanceValidationError(
                        f"{field}.levers[{lever!r}] must not contain reserved template placeholder {placeholder!r}",
                        code="proposer_guidance_reserved_placeholder",
                        field=f"{field}.levers.{lever}",
                    )
            if not text.strip():
                raise ProposerGuidanceValidationError(
                    f"{field}.levers[{lever!r}] must be a non-empty, non-whitespace string",
                    code="proposer_guidance_blank_lever_value",
                    field=f"{field}.levers.{lever}",
                )
            lever_len = len(text)
            if lever_len > MAX_LEVER_CHARS:
                raise ProposerGuidanceValidationError(
                    f"{field}.levers[{lever!r}] length ({lever_len} chars) exceeds limit ({MAX_LEVER_CHARS} chars)",
                    code="proposer_guidance_lever_too_long",
                    field=f"{field}.levers.{lever}",
                )
            total_chars += lever_len

        if total_chars > MAX_TOTAL_CHARS:
            raise ProposerGuidanceValidationError(
                f"{field} total text length ({total_chars} chars) exceeds limit ({MAX_TOTAL_CHARS} chars)",
                code="proposer_guidance_total_too_long",
                field=field,
            )

        if allowed_levers is not None:
            allowed_set = {str(name) for name in allowed_levers if str(name).strip()}
            unknown = sorted(key for key in self.levers if key not in allowed_set)
            if unknown:
                raise ProposerGuidanceValidationError(
                    f"{field}.levers contains unknown lever(s) {unknown!r}; configured levers: {sorted(allowed_set)!r}",
                    code="proposer_guidance_unknown_lever",
                    field=f"{field}.levers",
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dict omitting absent fields."""
        out: dict[str, Any] = {}
        if self.levers:
            out["levers"] = {k: self.levers[k] for k in sorted(self.levers)}
        if self.program is not None:
            out["program"] = self.program
        return out

    def canonical_json(self) -> str:
        """Compact UTF-8 canonical JSON identical to Rust ``RequestProposerGuidance::canonical_json``."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    def sha256(self) -> str:
        """Deterministic ``sha256:<64hex>`` digest over :meth:`canonical_json`."""
        return "sha256:" + hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def digest_tag(self) -> str:
        """First 12 lowercase hex characters of :meth:`sha256`."""
        return proposer_guidance_digest_tag(self.sha256())

    def render_for_lever(self, active_lever: str) -> Optional[str]:
        """Render the canonical ``## Request Proposer Guidance`` block for one active lever."""
        return render_proposer_guidance_for_levers(self, (active_lever,))

    def render_for_levers(self, active_levers: Sequence[str]) -> Optional[str]:
        """Render the canonical ``## Request Proposer Guidance`` block for active levers."""
        return render_proposer_guidance_for_levers(self, active_levers)


def proposer_guidance_digest_tag(digest: Optional[str]) -> str:
    """Extract the 12-hex cohort suffix tag from a ``sha256:<64hex>`` digest."""
    if not isinstance(digest, str) or not digest.strip():
        return ""
    raw = digest.strip()
    if raw.startswith("sha256:"):
        raw = raw[len("sha256:") :]
    return raw[:12].lower()


def normalize_proposer_guidance(
    raw: object,
    *,
    allowed_levers: Optional[Sequence[str]] = None,
    field: str = "proposer_guidance",
) -> Optional[ProposerGuidanceSpec]:
    """Validate and normalize a raw mapping or ``ProposerGuidanceSpec`` (or ``None``)."""
    if raw is None:
        return None
    if isinstance(raw, ProposerGuidanceSpec):
        raw.validate(allowed_levers=allowed_levers, field=field)
        return raw
    if not isinstance(raw, Mapping):
        raise ProposerGuidanceValidationError(
            f"{field} must be an object with optional 'program' and 'levers' fields, got {type(raw).__name__}",
            code="proposer_guidance_invalid_format",
            field=field,
        )
    unknown_keys = sorted(str(k) for k in raw if str(k) not in _ALLOWED_TOP_KEYS)
    if unknown_keys:
        raise ProposerGuidanceValidationError(
            f"{field} contains unknown field(s): {unknown_keys!r}; allowed: ['levers', 'program']",
            code="proposer_guidance_invalid_format",
            field=field,
        )
    program = raw.get("program")
    if program is not None and not isinstance(program, str):
        raise ProposerGuidanceValidationError(
            f"{field}.program must be a string, got {type(program).__name__}",
            code="proposer_guidance_invalid_format",
            field=f"{field}.program",
        )
    if "levers" in raw:
        raw_levers = raw["levers"]
        if not isinstance(raw_levers, Mapping):
            raise ProposerGuidanceValidationError(
                f"{field}.levers must be an object mapping lever names to strings, got {type(raw_levers).__name__}",
                code="proposer_guidance_invalid_format",
                field=f"{field}.levers",
            )
        levers_dict: dict[str, str] = {}
        for key, value in raw_levers.items():
            if not isinstance(key, str):
                raise ProposerGuidanceValidationError(
                    f"{field}.levers keys must be strings, got {type(key).__name__}",
                    code="proposer_guidance_invalid_format",
                    field=f"{field}.levers",
                )
            if not isinstance(value, str):
                raise ProposerGuidanceValidationError(
                    f"{field}.levers[{key!r}] must be a string, got {type(value).__name__}",
                    code="proposer_guidance_invalid_format",
                    field=f"{field}.levers.{key}",
                )
            levers_dict[key] = value
    else:
        levers_dict = {}

    spec = ProposerGuidanceSpec(program=program, levers=levers_dict)
    spec.validate(allowed_levers=allowed_levers, field=field)
    return spec


def resolve_proposer_guidance_conflict(
    top_level: object,
    nested: object,
    *,
    allowed_levers: Optional[Sequence[str]] = None,
    top_field: str = "proposer_guidance",
    nested_field: str = "search.options.proposer_guidance",
) -> Optional[ProposerGuidanceSpec]:
    """Validate and reconcile optional top-level and nested ``proposer_guidance`` fields."""
    top_spec = normalize_proposer_guidance(
        top_level, allowed_levers=allowed_levers, field=top_field
    )
    nested_spec = normalize_proposer_guidance(
        nested, allowed_levers=allowed_levers, field=nested_field
    )
    if top_spec is not None and nested_spec is not None and top_spec != nested_spec:
        raise ProposerGuidanceValidationError(
            f"{top_field} conflicts with {nested_field}",
            code="proposer_guidance_conflict",
            field=top_field,
        )
    return top_spec if top_spec is not None else nested_spec


def _extract_nonempty_str_list(raw: object) -> Optional[list[str]]:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        cleaned = [str(item) for item in raw if isinstance(item, str) and item.strip()]
        if cleaned:
            return cleaned
    return None


def _extract_mapping_keys(raw: object) -> Optional[list[str]]:
    if isinstance(raw, Mapping):
        nested = raw.get("prompt_fields")
        if isinstance(nested, Mapping):
            keys = [str(k) for k in nested if isinstance(k, str) and k.strip()]
            if keys:
                return keys
        keys = [str(k) for k in raw if isinstance(k, str) and k.strip()]
        if keys:
            return keys
    return None


def _configured_levers_from_campaign(payload: Mapping[str, object]) -> Optional[list[str]]:
    search = payload.get("search")
    options = search.get("options") if isinstance(search, Mapping) else None
    if isinstance(options, Mapping):
        levers = _extract_nonempty_str_list(options.get("prompt_levers"))
        if levers:
            return levers
        raw_lever = options.get("prompt_lever")
        if isinstance(raw_lever, str) and raw_lever.strip():
            return [raw_lever]
        policy_mask = options.get("policy_mask")
        if isinstance(policy_mask, Mapping):
            levers = _extract_nonempty_str_list(
                policy_mask.get("prompt_fields") or policy_mask.get("mutable_levers")
            )
            if levers:
                return levers
        levers = _extract_nonempty_str_list(options.get("allowed_prompt_fields"))
        if levers:
            return levers
        for map_key in ("seed_prompts", "seed_candidate"):
            keys = _extract_mapping_keys(options.get(map_key))
            if keys:
                return keys
    top_mask = payload.get("policy_mask")
    if isinstance(top_mask, Mapping):
        levers = _extract_nonempty_str_list(
            top_mask.get("prompt_fields") or top_mask.get("mutable_levers")
        )
        if levers:
            return levers
    runtime = payload.get("runtime")
    if isinstance(runtime, Mapping):
        for profile in runtime.values():
            if not isinstance(profile, Mapping):
                continue
            pm = profile.get("policy_mask")
            if isinstance(pm, Mapping):
                levers = _extract_nonempty_str_list(
                    pm.get("prompt_fields") or pm.get("mutable_levers")
                )
                if levers:
                    return levers
            seed_pol = profile.get("seed_policy")
            keys = _extract_mapping_keys(seed_pol)
            if keys:
                return keys
    return None


def normalize_campaign_proposer_guidance(
    payload: dict[str, object],
) -> Optional[ProposerGuidanceSpec]:
    """Validate and normalize ``proposer_guidance`` in a daemon ``CampaignConfig`` dict in place."""
    raw_algo = payload.get("algorithm_id")
    canonical_algo = str(raw_algo).strip().lower() if isinstance(raw_algo, str) else ""
    if canonical_algo in {"gepa-ai", "gepa_ai"}:
        canonical_algo = "gepa"
    search = payload.get("search")
    options = search.get("options") if isinstance(search, Mapping) else None
    nested_raw = options.get("proposer_guidance") if isinstance(options, Mapping) else None
    top_raw = payload.get("proposer_guidance")
    if top_raw is None and nested_raw is None:
        return None
    if canonical_algo and canonical_algo != "gepa":
        raise ProposerGuidanceValidationError(
            f"proposer_guidance is only supported for gepa (got {canonical_algo!r})",
            code="proposer_guidance_unsupported_algorithm",
            field="proposer_guidance",
        )
    allowed = _configured_levers_from_campaign(payload)
    spec = resolve_proposer_guidance_conflict(
        top_raw,
        nested_raw,
        allowed_levers=allowed,
    )
    assert spec is not None
    canonical_dict = spec.to_dict()
    if isinstance(search, Mapping):
        search_dict = dict(search)
        opts_dict = dict(options) if isinstance(options, Mapping) else {}
        opts_dict["proposer_guidance"] = canonical_dict
        search_dict["options"] = opts_dict
        payload["search"] = search_dict
    if "proposer_guidance" in payload:
        payload["proposer_guidance"] = canonical_dict
    return spec


def render_proposer_guidance_for_lever(
    guidance: Optional[ProposerGuidanceSpec | Mapping[str, object]],
    active_lever: str,
) -> Optional[str]:
    """Render the canonical ``## Request Proposer Guidance`` block for a single active lever."""
    return render_proposer_guidance_for_levers(guidance, (active_lever,))


def render_proposer_guidance_for_levers(
    guidance: Optional[ProposerGuidanceSpec | Mapping[str, object]],
    active_levers: Sequence[str],
) -> Optional[str]:
    """Render the canonical ``## Request Proposer Guidance`` block for active levers.

    Exact byte-for-byte mirror of Rust ``RequestProposerGuidance::render_for_levers``.
    """
    spec = normalize_proposer_guidance(guidance)
    if spec is None:
        return None
    sections: list[str] = []
    if spec.program is not None:
        sections.append(f"### Program Guidance\n{spec.program}")
    seen: set[str] = set()
    for lever in active_levers:
        if lever in seen:
            continue
        seen.add(lever)
        text = spec.levers.get(lever)
        if text is not None:
            sections.append(f"### Lever Guidance (`{lever}`)\n{text}")
    if not sections:
        return None
    return "## Request Proposer Guidance\n\n" + "\n\n".join(sections)


def render_gepa_ai_reflection_templates(
    guidance: Optional[ProposerGuidanceSpec | Mapping[str, object]],
    levers: Sequence[str],
    *,
    base_template: str = DEFAULT_GEPA_AI_PROMPT_TEMPLATE,
) -> Optional[dict[str, str]]:
    """Build per-lever ``reflection_prompt_template`` mapping for upstream ``gepa.optimize``.

    Returns ``None`` when ``guidance`` is ``None`` so upstream ``gepa-ai`` uses its untouched
    default template. When ``guidance`` is set, every lever receives the exact same canonical
    ``## Request Proposer Guidance`` block injected by Hillclimb ``strict`` and ``nonstrict``.
    """
    spec = normalize_proposer_guidance(guidance, allowed_levers=levers)
    if spec is None:
        return None
    templates: dict[str, str] = {}
    for lever in levers:
        block = spec.render_for_lever(lever)
        if block is None:
            templates[lever] = base_template
        elif _GEPA_AI_CLOSING_MARKER in base_template:
            prefix, suffix = base_template.rsplit(_GEPA_AI_CLOSING_MARKER, 1)
            templates[lever] = f"{prefix}{block}\n\n{_GEPA_AI_CLOSING_MARKER}{suffix}"
        else:
            templates[lever] = f"{base_template}\n\n{block}"
    return templates


build_gepa_ai_reflection_prompt_templates = render_gepa_ai_reflection_templates


def attach_proposer_guidance_fields(
    target: dict[str, object],
    *,
    sources: Sequence[Optional[Mapping[str, object]]],
) -> dict[str, object]:
    """Copy verbatim ``proposer_guidance`` and ``proposer_guidance_sha256`` if missing on target."""
    if target.get("proposer_guidance") is not None and target.get("proposer_guidance_sha256"):
        return target
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        raw_pg = src.get("proposer_guidance")
        if raw_pg is None:
            continue
        spec = normalize_proposer_guidance(raw_pg)
        if spec is None:
            continue
        target.setdefault("proposer_guidance", spec.to_dict())
        digest = src.get("proposer_guidance_sha256")
        target.setdefault(
            "proposer_guidance_sha256",
            digest if isinstance(digest, str) and digest.strip() else spec.sha256(),
        )
        break
    return target


def read_run_dir_proposer_guidance(run_dir: Optional[object]) -> Optional[dict[str, object]]:
    """Read verbatim ``proposer_guidance`` metadata from persisted ``receipt.json`` / ``resolved_plan.json``."""
    from pathlib import Path

    if run_dir is None:
        return None
    base = Path(str(run_dir))
    if not base.is_dir():
        return None
    for name in ("receipt.json", "resolved_plan.json"):
        path = base / name
        if not path.is_file() or path.is_symlink():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, Mapping) and doc.get("proposer_guidance") is not None:
            spec = normalize_proposer_guidance(doc["proposer_guidance"])
            if spec is not None:
                digest = doc.get("proposer_guidance_sha256")
                return {
                    "proposer_guidance": spec.to_dict(),
                    "proposer_guidance_sha256": (
                        digest if isinstance(digest, str) and digest.strip() else spec.sha256()
                    ),
                }
    return None
