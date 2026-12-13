"""Strict TOML/JSON parser for ``RunRequest`` (`synth.run.request.v2`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import tomllib
from typing import Optional

from ..config_toml._common import (
    PathSecurityError,
    _is_heldout_relative_path,
    _validate_relative_pattern,
)
from ..target_identity import TargetPinRefusal, TargetPins
from .errors import RequestRefusalError
from .model_routes import ModelRouteSpec
from .parse_sections import (
    _opt_bool,
    _opt_enum,
    _opt_float,
    _opt_int,
    _opt_str,
    _opt_str_seq,
    _parse_constraints,
    _parse_limits,
    _parse_objectives,
    _parse_preferences,
    _reject_unknown,
    _require_table,
)
from .pillars import (
    RUN_REQUEST_SCHEMA_V2,
    Affordances,
    ApprovalGate,
    Communication,
    ComputeAffordances,
    ContextAffordances,
    ExecutionMode,
    ExecutionOverride,
    LineageAffordances,
    OptimizerType,
    QuestionMode,
    QuestionTimeoutAction,
    ReportingLevel,
    ResourceGrant,
    RunRequest,
    SandboxPlacementOverride,
    SkillAffordances,
    SteeringDelivery,
    TargetKind,
    TargetSpec,
    ToolAffordances,
)
from .serialize import run_request_to_dict
from .skills import SkillBundle, SkillNamespace

__all__ = [
    "load_run_request",
    "parse_run_request_json",
    "parse_run_request_toml",
    "run_request_from_mapping",
    "run_request_to_dict",
]


def _parse_affordances(raw: object) -> Affordances:
    tbl = _require_table(raw, "affordances")
    _reject_unknown(
        tbl, frozenset({"target", "compute", "context", "skills", "tools", "lineage"}), "affordances"
    )

    target_spec: Optional[TargetSpec] = None
    if "target" in tbl and tbl["target"] is not None:
        tt = _require_table(tbl["target"], "affordances.target")
        _reject_unknown(
            tt,
            frozenset(
                {
                    "kind",
                    "workspace",
                    "base_url",
                    "namespace",
                    "harness",
                    "provider",
                    "timeout_seconds",
                    "suite",
                    "tasks",
                    "seed_policy",
                    "seed_harness",
                    "pins",
                }
            ),
            "affordances.target",
        )
        kind = _opt_enum(tt, "kind", TargetKind, "affordances.target")
        if kind is None:
            raise RequestRefusalError(
                "affordances.target.kind is required", field="affordances.target.kind"
            )
        raw_tasks = tt.get("tasks")
        tasks = (
            {
                str(k): dict(_require_table(v, f"affordances.target.tasks.{k}"))
                for k, v in _require_table(raw_tasks, "affordances.target.tasks").items()
            }
            if raw_tasks is not None
            else None
        )
        raw_seed = tt.get("seed_policy")
        seed = (
            dict(_require_table(raw_seed, "affordances.target.seed_policy"))
            if raw_seed is not None
            else None
        )
        pins: Optional[TargetPins] = None
        if tt.get("pins") is not None:
            try:
                pins = TargetPins.from_mapping(_require_table(tt["pins"], "affordances.target.pins"))
            except TargetPinRefusal as error:
                raise RequestRefusalError(
                    error.message, code=error.pin_code.value, field="affordances.target.pins"
                ) from error
        target_spec = TargetSpec(
            kind=kind,
            pins=pins,
            workspace=_opt_str(tt, "workspace", "affordances.target"),
            base_url=_opt_str(tt, "base_url", "affordances.target"),
            namespace=_opt_str(tt, "namespace", "affordances.target"),
            harness=_opt_str(tt, "harness", "affordances.target"),
            provider=_opt_str(tt, "provider", "affordances.target"),
            timeout_seconds=_opt_int(tt, "timeout_seconds", "affordances.target"),
            suite=_opt_str(tt, "suite", "affordances.target"),
            tasks=tasks,
            seed_policy=seed,
            seed_harness=_require_table(tt["seed_harness"], "affordances.target.seed_harness")
            if tt.get("seed_harness") is not None else None,
        )

    compute: Optional[ComputeAffordances] = None
    if "compute" in tbl and tbl["compute"] is not None:
        ct = _require_table(tbl["compute"], "affordances.compute")
        _reject_unknown(
            ct, frozenset({"sandbox_backends", "allow_gpu", "resources"}), "affordances.compute"
        )
        resources: Optional[tuple[ResourceGrant, ...]] = None
        if "resources" in ct and ct["resources"] is not None:
            raw_r = ct["resources"]
            if isinstance(raw_r, (str, bytes)) or not isinstance(raw_r, Sequence):
                raise RequestRefusalError(
                    "affordances.compute.resources must be an array",
                    field="affordances.compute.resources",
                )
            r_items: list[ResourceGrant] = []
            for idx, entry in enumerate(raw_r):
                sec = f"affordances.compute.resources[{idx}]"
                rt = _require_table(entry, sec)
                _reject_unknown(
                    rt, frozenset({"plugin", "selection", "evaluation_templates"}), sec
                )
                plugin = _opt_str(rt, "plugin", sec)
                if plugin is None:
                    raise RequestRefusalError(f"{sec}.plugin is required", field=f"{sec}.plugin")
                sel = dict(_require_table(rt.get("selection", {}), f"{sec}.selection"))
                r_items.append(
                    ResourceGrant(
                        plugin=plugin,
                        selection=sel,
                        evaluation_templates=_opt_str_seq(rt, "evaluation_templates", sec) or (),
                    )
                )
            resources = tuple(r_items)
        compute = ComputeAffordances(
            sandbox_backends=_opt_str_seq(ct, "sandbox_backends", "affordances.compute"),
            allow_gpu=_opt_bool(ct, "allow_gpu", "affordances.compute"),
            resources=resources,
        )

    context: Optional[ContextAffordances] = None
    if "context" in tbl and tbl["context"] is not None:
        cxt = _require_table(tbl["context"], "affordances.context")
        _reject_unknown(cxt, frozenset({"files", "bytes_max", "allow_search"}), "affordances.context")
        files = _opt_str_seq(cxt, "files", "affordances.context")
        for pat in files or ():
            rel = _validate_relative_pattern(pat, "affordances.context.files")
            if _is_heldout_relative_path(rel):
                raise PathSecurityError(
                    f"affordances.context.files refuses held-out split path: {pat!r}"
                )
        context = ContextAffordances(
            files=files,
            bytes_max=_opt_int(cxt, "bytes_max", "affordances.context"),
            allow_search=_opt_bool(cxt, "allow_search", "affordances.context"),
        )

    skills: Optional[SkillAffordances] = None
    if "skills" in tbl and tbl["skills"] is not None:
        skt = _require_table(tbl["skills"], "affordances.skills")
        _reject_unknown(
            skt, frozenset({"paths", "bundles", "bytes_max", "allow_scripts"}), "affordances.skills"
        )
        paths = _opt_str_seq(skt, "paths", "affordances.skills")
        for sp in paths or ():
            rel = _validate_relative_pattern(sp, "affordances.skills.paths")
            if _is_heldout_relative_path(rel):
                raise PathSecurityError(
                    f"affordances.skills.paths refuses held-out split path: {sp!r}"
                )
        bundles: Optional[tuple[SkillBundle, ...]] = None
        if "bundles" in skt and skt["bundles"] is not None:
            raw_b = skt["bundles"]
            if isinstance(raw_b, (str, bytes)) or not isinstance(raw_b, Sequence):
                raise RequestRefusalError(
                    "affordances.skills.bundles must be an array", field="affordances.skills.bundles"
                )
            bundles = tuple(
                SkillBundle.from_wire(
                    _require_table(b, f"affordances.skills.bundles[{i}]"),
                    expected_namespace=SkillNamespace.CALLER,
                )
                for i, b in enumerate(raw_b)
            )
        skills = SkillAffordances(
            paths=paths,
            bundles=bundles,
            bytes_max=_opt_int(skt, "bytes_max", "affordances.skills"),
            allow_scripts=_opt_bool(skt, "allow_scripts", "affordances.skills"),
        )

    tools: Optional[ToolAffordances] = None
    if "tools" in tbl and tbl["tools"] is not None:
        tlt = _require_table(tbl["tools"], "affordances.tools")
        _reject_unknown(
            tlt,
            frozenset(
                {
                    "allow_web_search",
                    "allow_shell_in_sandbox",
                    "allow_index_search",
                    "index_deep_max_charge_usd",
                    "mcp_servers",
                }
            ),
            "affordances.tools",
        )
        tools = ToolAffordances(
            allow_web_search=_opt_bool(tlt, "allow_web_search", "affordances.tools"),
            allow_shell_in_sandbox=_opt_bool(tlt, "allow_shell_in_sandbox", "affordances.tools"),
            allow_index_search=_opt_bool(tlt, "allow_index_search", "affordances.tools"),
            index_deep_max_charge_usd=_opt_str(tlt, "index_deep_max_charge_usd", "affordances.tools"),
            mcp_servers=_opt_str_seq(tlt, "mcp_servers", "affordances.tools"),
        )

    lineage: Optional[LineageAffordances] = None
    if "lineage" in tbl and tbl["lineage"] is not None:
        lnt = _require_table(tbl["lineage"], "affordances.lineage")
        _reject_unknown(
            lnt, frozenset({"continue_from", "allow_checkpoint_fork"}), "affordances.lineage"
        )
        lineage = LineageAffordances(
            continue_from=_opt_str(lnt, "continue_from", "affordances.lineage"),
            allow_checkpoint_fork=_opt_bool(lnt, "allow_checkpoint_fork", "affordances.lineage"),
        )

    return Affordances(
        target=target_spec,
        compute=compute,
        context=context,
        skills=skills,
        tools=tools,
        lineage=lineage,
    )


def _parse_communication(raw: object) -> Communication:
    tbl = _require_table(raw, "communication")
    _reject_unknown(
        tbl,
        frozenset(
            {
                "question_mode",
                "questions_max",
                "question_timeout_seconds",
                "on_question_timeout",
                "allow_steering",
                "steering_delivery",
                "require_approval_for",
                "reporting_level",
                "include_research_log",
            }
        ),
        "communication",
    )
    approvals_raw = _opt_str_seq(tbl, "require_approval_for", "communication")
    approvals = (
        tuple(ApprovalGate(a.lower()) for a in approvals_raw) if approvals_raw is not None else None
    )
    return Communication(
        question_mode=_opt_enum(tbl, "question_mode", QuestionMode, "communication"),
        questions_max=_opt_int(tbl, "questions_max", "communication"),
        question_timeout_seconds=_opt_int(tbl, "question_timeout_seconds", "communication"),
        on_question_timeout=_opt_enum(
            tbl, "on_question_timeout", QuestionTimeoutAction, "communication"
        ),
        allow_steering=_opt_bool(tbl, "allow_steering", "communication"),
        steering_delivery=_opt_enum(tbl, "steering_delivery", SteeringDelivery, "communication"),
        require_approval_for=approvals,
        reporting_level=_opt_enum(tbl, "reporting_level", ReportingLevel, "communication"),
        include_research_log=_opt_bool(tbl, "include_research_log", "communication"),
    )


def _parse_execution_override(raw: object) -> ExecutionOverride:
    tbl = _require_table(raw, "execution_override")
    _reject_unknown(
        tbl,
        frozenset(
            {
                "optimizer_type",
                "engine_family",
                "algorithm",
                "topology",
                "workers",
                "agent_timeout_seconds",
                "model_pool",
                "reasoning_effort",
                "sandbox_placement",
                "allow_topology_skill_override",
                "controller_options",
                "executor_route",
                "verifier_route",
                "require_separate_verifier",
            }
        ),
        "execution_override",
    )
    placement: Optional[SandboxPlacementOverride] = None
    if "sandbox_placement" in tbl and tbl["sandbox_placement"] is not None:
        spt = _require_table(tbl["sandbox_placement"], "execution_override.sandbox_placement")
        _reject_unknown(
            spt,
            frozenset({"topology", "lease_scope", "batch_size", "cpus", "memory_mb"}),
            "execution_override.sandbox_placement",
        )
        placement = SandboxPlacementOverride(
            topology=_opt_str(spt, "topology", "execution_override.sandbox_placement"),
            lease_scope=_opt_str(spt, "lease_scope", "execution_override.sandbox_placement"),
            batch_size=_opt_int(spt, "batch_size", "execution_override.sandbox_placement"),
            cpus=_opt_float(spt, "cpus", "execution_override.sandbox_placement"),
            memory_mb=_opt_int(spt, "memory_mb", "execution_override.sandbox_placement"),
        )
    ctrl_opts = (
        dict(_require_table(tbl["controller_options"], "execution_override.controller_options"))
        if tbl.get("controller_options") is not None
        else None
    )
    return ExecutionOverride(
        optimizer_type=_opt_enum(tbl, "optimizer_type", OptimizerType, "execution_override"),
        engine_family=_opt_str(tbl, "engine_family", "execution_override"),
        algorithm=_opt_str(tbl, "algorithm", "execution_override"),
        topology=_opt_str(tbl, "topology", "execution_override"),
        workers=_opt_int(tbl, "workers", "execution_override"),
        agent_timeout_seconds=_opt_int(tbl, "agent_timeout_seconds", "execution_override"),
        model_pool=_opt_str_seq(tbl, "model_pool", "execution_override"),
        reasoning_effort=_opt_str(tbl, "reasoning_effort", "execution_override"),
        sandbox_placement=placement,
        allow_topology_skill_override=bool(
            _opt_bool(tbl, "allow_topology_skill_override", "execution_override") or False
        ),
        controller_options=ctrl_opts,
        executor_route=_opt_route(tbl, "executor_route"),
        verifier_route=_opt_route(tbl, "verifier_route"),
        require_separate_verifier=_opt_bool(tbl, "require_separate_verifier", "execution_override"),
    )


def _opt_route(tbl: Mapping[str, object], key: str) -> Optional[ModelRouteSpec]:
    if tbl.get(key) is None:
        return None
    where = f"execution_override.{key}"
    rt = _require_table(tbl[key], where)
    _reject_unknown(rt, frozenset({"provider", "model"}), where)
    provider = _opt_str(rt, "provider", where)
    model = _opt_str(rt, "model", where)
    if provider is None or model is None:
        raise RequestRefusalError(
            f"{where} requires provider and model", code="invalid_field", field=where
        )
    return ModelRouteSpec(provider=provider, model=model)


def run_request_from_mapping(
    document: Mapping[str, object],
    *,
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> RunRequest:
    """Validate and construct a ``RunRequest`` from a TOML/JSON mapping (rejecting all unknown keys)."""
    del base_dir
    tbl = _require_table(document, "request")
    _reject_unknown(
        tbl,
        frozenset(
            {
                "schema_version",
                "execution_mode",
                "operation_id",
                "random_seed",
                "labels",
                "objectives",
                "constraints",
                "limits",
                "preferences",
                "affordances",
                "communication",
                "proposer_guidance",
                "execution_override",
                "experimental",
            }
        ),
        "request",
    )
    schema_version = _opt_str(tbl, "schema_version", "request") or RUN_REQUEST_SCHEMA_V2
    labels: Optional[dict[str, str]] = None
    if "labels" in tbl and tbl["labels"] is not None:
        lt = _require_table(tbl["labels"], "labels")
        labels = {}
        for k, v in lt.items():
            if not isinstance(v, str):
                raise RequestRefusalError(f"labels.{k} must be a string", field=f"labels.{k}")
            labels[k] = v

    return RunRequest(
        schema_version=schema_version,
        execution_mode=_opt_enum(tbl, "execution_mode", ExecutionMode, "request")
        or ExecutionMode.LIVE,
        operation_id=_opt_str(tbl, "operation_id", "request"),
        random_seed=_opt_int(tbl, "random_seed", "request"),
        labels=labels,
        objectives=_parse_objectives(tbl["objectives"])
        if tbl.get("objectives") is not None
        else None,
        constraints=_parse_constraints(tbl["constraints"])
        if tbl.get("constraints") is not None
        else None,
        limits=_parse_limits(tbl["limits"]) if tbl.get("limits") is not None else None,
        preferences=_parse_preferences(tbl["preferences"])
        if tbl.get("preferences") is not None
        else None,
        affordances=_parse_affordances(tbl["affordances"])
        if tbl.get("affordances") is not None
        else None,
        communication=_parse_communication(tbl["communication"])
        if tbl.get("communication") is not None
        else None,
        execution_override=_parse_execution_override(tbl["execution_override"])
        if tbl.get("execution_override") is not None
        else None,
        proposer_guidance=tbl.get("proposer_guidance"),
        experimental=bool(_opt_bool(tbl, "experimental", "request")),
        source_path=source_path.resolve() if source_path is not None else None,
    )


def parse_run_request_toml(
    raw: str,
    *,
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> RunRequest:
    """Parse a ``synth.run.request.v2`` TOML string into a ``RunRequest``."""
    if not isinstance(raw, str):
        raise RequestRefusalError("RunRequest TOML content must be text", code="invalid_toml")
    try:
        parsed = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as error:
        raise RequestRefusalError(
            f"Invalid RunRequest TOML syntax: {error}", code="invalid_toml"
        ) from error
    return run_request_from_mapping(parsed, base_dir=base_dir, source_path=source_path)


def parse_run_request_json(
    raw: str,
    *,
    base_dir: Optional[Path] = None,
    source_path: Optional[Path] = None,
) -> RunRequest:
    """Parse a ``synth.run.request.v2`` JSON string into a ``RunRequest``."""
    if not isinstance(raw, str):
        raise RequestRefusalError("RunRequest JSON content must be text", code="invalid_json")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RequestRefusalError(
            f"Invalid RunRequest JSON syntax: {error}", code="invalid_json"
        ) from error
    return run_request_from_mapping(
        _require_table(parsed, "request"), base_dir=base_dir, source_path=source_path
    )


def load_run_request(
    path: Path | str,
    *,
    base_dir: Optional[Path] = None,
    allow_legacy: bool = False,
) -> RunRequest:
    """Load and validate a ``RunRequest`` from a ``.toml`` or ``.json`` file on disk."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise PathSecurityError(f"RunRequest file does not exist: {file_path}")
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RequestRefusalError(f"Failed to read {file_path}: {error}", code="io_error") from error

    suffix = file_path.suffix.lower()
    if suffix == ".toml":
        try:
            doc = tomllib.loads(raw_text)
        except tomllib.TOMLDecodeError as error:
            raise RequestRefusalError(
                f"Invalid TOML in {file_path}: {error}", code="invalid_toml"
            ) from error
    elif suffix == ".json":
        try:
            doc_raw = json.loads(raw_text)
        except json.JSONDecodeError as error:
            raise RequestRefusalError(
                f"Invalid JSON in {file_path}: {error}", code="invalid_json"
            ) from error
        doc = dict(_require_table(doc_raw, "request"))
    else:
        raise RequestRefusalError(
            f"Unsupported RunRequest file suffix {suffix!r}; expected .toml or .json",
            code="unsupported_format",
        )

    root = base_dir or file_path.parent
    if (
        allow_legacy
        and doc.get("schema_version") != RUN_REQUEST_SCHEMA_V2
        and (
            doc.get("schema_version") == "hillclimb.optimizer.v1"
            or doc.get("schema") == "hillclimb.autoresearch_request.v1"
            or "autoresearch" in doc
            or "stop" in doc
        )
    ):
        from .legacy import from_legacy_document

        return from_legacy_document(doc, source_path=file_path, base_dir=root)
    return run_request_from_mapping(doc, base_dir=root, source_path=file_path)
