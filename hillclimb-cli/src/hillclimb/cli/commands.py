"""CLI subcommand execution and dispatch for ``hillclimb``."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import tomllib
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from secrets import randbits
from typing import Optional
from uuid import UUID, uuid4

from .. import bench, inference, launcher
from ..client import (
    Client,
    Command,
    HillclimbError,
    Json,
    Run,
    launch as _default_launch,
)
from ..config_toml import (
    OptimizerConfigError,
    compile_optimizer_toml_to_campaign,
    is_declarative_optimizer_toml,
    load_optimizer_toml,
)
from ..config_toml.compile import require_live_campaign
from ..hold_status import build_hold, format_hold_lines
from ..logs import (
    ExitCode,
    TERMINAL_STATUSES,
    PreflightCode,
    PreflightError,
    exit_code_for_status,
    headless_exit_code,
    open_run_client,
    stream_logs,
)
from ..request import RUN_REQUEST_SCHEMA_V2
from ..skill_template import init_project, install_skill
from ..target_admission import require_container_target_capabilities
from .auth_commands import execute_auth
from .interaction import InputRequired, _is_json, _is_plain, can_prompt
from .cancel import _cancel, _offline_status
from .follow import _attach, _follow, _result
from .v2_commands import (
    execute_limits_command,
    execute_messages_or_reply,
    execute_operator_subcommand,
    execute_v2_run,
)


def _resolve_launch():
    cli_pkg = sys.modules.get("hillclimb.cli")
    if cli_pkg is not None and hasattr(cli_pkg, "launch"):
        return cli_pkg.launch
    return _default_launch


def _read_intervention(path: Optional[Path]) -> Optional[Json]:
    if path is None:
        return None
    if not path.is_file():
        raise PreflightError(f"Intervention file not found: {path}")
    try:
        with path.open("rb") as stream:
            arm = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PreflightError(f"Invalid intervention TOML {path}: {error}") from error
    gepa = arm.get("gepa", {})
    removed = sorted({"iterations", "rounds", "max_rounds"} & gepa.keys())
    if removed:
        raise PreflightError(
            f"[gepa] {removed[0]} was removed: proposer episodes stop on "
            "[stop] max_metric_calls, [stop] cap_usd, or [gepa] max_proposals"
        )
    if "guidance_toml" in gepa:
        if "guidance" in gepa:
            raise PreflightError("specify either guidance or guidance_toml")
        guidance_path = path.parent / gepa.pop("guidance_toml")
        try:
            with guidance_path.open("rb") as stream:
                gepa["guidance"] = tomllib.load(stream)
        except (OSError, tomllib.TOMLDecodeError) as error:
            raise PreflightError(f"Invalid guidance TOML {guidance_path}: {error}") from error
    return arm


def _experimental_opt_in(arguments: argparse.Namespace, contents: Optional[Mapping]) -> bool:
    """The user's explicit opt-in: `--experimental`, or `experimental = true` in an AR request."""
    if getattr(arguments, "experimental", False):
        return True
    if contents is None:
        return False
    from ..autoresearch.request import is_autoresearch_config_mapping, requested_autoresearch_admission

    if is_autoresearch_config_mapping(contents):
        return requested_autoresearch_admission(contents)[1]
    # A daemon-format CampaignConfig carries the opt-in as its own top-level field.
    return contents.get("experimental") is True


def _admit_preloaded_launch(arguments: argparse.Namespace, preloaded: Mapping) -> None:
    from ..autoresearch.request import is_autoresearch_config_mapping, requested_autoresearch_admission

    if is_autoresearch_config_mapping(preloaded):
        algorithm, _ = requested_autoresearch_admission(preloaded)
    else:
        algorithm = preloaded.get("algorithm_id")
    if isinstance(algorithm, str):
        launcher.require_shipped_algorithm(
            algorithm, experimental=_experimental_opt_in(arguments, preloaded)
        )


def _read_campaign_config(path: Path) -> dict:
    if not path.is_file():
        raise PreflightError(f"Campaign configuration file not found: {path}")
    try:
        return launcher.read_config(path)
    except (OSError, ValueError, tomllib.TOMLDecodeError, HillclimbError) as error:
        raise PreflightError(f"Invalid campaign configuration {path}: {error}") from error


def _new_run_id() -> UUID:
    timestamp = time.time_ns() // 1_000_000
    return UUID(
        int=(timestamp << 80)
        | (7 << 76)
        | (randbits(12) << 64)
        | (2 << 62)
        | randbits(62)
    )


def _control_value(
    command: Command, arguments: argparse.Namespace
) -> Optional[str | int | Json]:
    if command is Command.STEER:
        return arguments.direction
    if command is Command.CAP:
        return arguments.micros
    if command is Command.EDIT_RUNTIME:
        return {
            "expected_revision": arguments.expected_revision,
            "path": arguments.path,
            "content": arguments.content_file.read_text(encoding="utf-8"),
            "rationale": arguments.rationale,
        }
    if command is Command.REVERT_RUNTIME:
        return {
            "expected": arguments.expected_revision,
            "target": arguments.target_revision,
        }
    if command is Command.RECONCILE:
        return {"proof": arguments.proof}
    if command is Command.CONFIRM_PRICE:
        return {"effect_id": arguments.effect_id, "proof": arguments.proof}
    return None


def _status_result(
    status: dict[str, object], run_id: Optional[UUID], arguments: argparse.Namespace
) -> None:
    """Print status JSON; a held run also carries `hold` and, for humans, its unblock lines."""
    hold = build_hold(status, str(status.get("run_id") or run_id or "<run-id>"))
    if hold is not None:
        status["hold"] = hold
        if not getattr(arguments, "json", False):
            for line in format_hold_lines(hold):
                print(line, file=sys.stderr)
    _result(status)


def _discover_single_run() -> UUID:
    sockets = Run.locate(_new_run_id()).socket.parent
    live = []
    for socket in sorted(sockets.glob("*.sock")):
        candidate = Run.locate(UUID(socket.stem))
        try:
            with Client(candidate, timeout=0.5) as client:
                if client.status()["status"] in {"paused", "running", "in_doubt"}:
                    live.append(candidate.run_id)
        except HillclimbError:
            continue
    if len(live) != 1:
        raise PreflightError(f"Specify a run ID ({len(live)} attachable runs)")
    return live[0]


def _select_start(arguments: argparse.Namespace) -> bool:
    algorithm = launcher.canonical_algorithm(arguments.algorithm) if arguments.algorithm else None
    config = arguments.config or arguments.config_file
    if algorithm is not None and config is None:
        # No request document can carry the opt-in, so only the flag admits it.
        launcher.require_shipped_algorithm(algorithm, experimental=_experimental_opt_in(arguments, None))
    contents = None
    target = None
    if config is None:
        if not arguments.container and not can_prompt(arguments):
            raise InputRequired(arguments.operation, "request_required", "Pass --config PATH or --container ID.")
        targets = launcher.containers(Path.cwd(), arguments.config_dir)
        if arguments.container:
            target = next((item for item in targets if item.id == arguments.container), None)
            if target is None:
                raise PreflightError(f"Unknown container {arguments.container!r}")
        else:
            try:
                selection = launcher.pick_campaign(targets, algorithm)
            except HillclimbError as error:
                if "outside a terminal" in str(error):
                    raise PreflightError(str(error)) from error
                raise
            if selection is None:
                return False
            target, algorithm, contents = selection
    if target is not None:
        launcher.require_shipped_algorithm(
            target.algorithm, experimental=_experimental_opt_in(arguments, None)
        )
        if algorithm and target.algorithm != algorithm:
            raise PreflightError(f"Container algorithm is {target.algorithm!r}, expected {algorithm!r}")
        if target.id == "craftax-rs-gepa" and target.entrypoint is not None:
            arguments.config_contents = launcher.craftax_manifest(target, arguments)
            arguments.algorithm = None
            arguments.seed = None
            return True
        if target.entrypoint is not None:
            launcher.start_benchmark(target, arguments)
            return False
        config = target.config
    if config is not None:
        if contents is None:
            contents = _read_campaign_config(config)
        from ..autoresearch.request import is_autoresearch_config_mapping

        if is_autoresearch_config_mapping(contents):
            arguments.config = config
            arguments.config_contents = contents
            arguments.algorithm = algorithm
            return True
        if is_declarative_optimizer_toml(contents):
            try:
                opt_cfg = load_optimizer_toml(config)
                if algorithm and opt_cfg.algorithm != algorithm:
                    raise PreflightError(
                        f"Campaign algorithm is {opt_cfg.algorithm!r}, expected {algorithm!r}"
                    )
                contents = compile_optimizer_toml_to_campaign(opt_cfg, seed_override=arguments.seed)
            except OptimizerConfigError as error:
                raise PreflightError(str(error)) from error
            arguments.algorithm = None
            arguments.seed = None
            arguments.config = config
            arguments.config_contents = contents
            return True
        configured = contents.get("algorithm_id")
        if isinstance(configured, str):
            launcher.require_shipped_algorithm(
                configured, experimental=_experimental_opt_in(arguments, contents)
            )
        if not isinstance(configured, str) or configured not in launcher.ALGORITHM_CHOICES:
            expected = ", ".join(launcher.ALGORITHM_CHOICES)
            raise PreflightError(
                f"Unsupported campaign algorithm {configured!r}; expected one of {expected}"
            )
        configured = launcher.canonical_algorithm(configured)
        contents["algorithm_id"] = configured
        if algorithm and configured != algorithm:
            raise PreflightError(f"Campaign algorithm is {configured!r}, expected {algorithm!r}")
        if arguments.seed is not None:
            raise PreflightError("Set the seed in the campaign file")
        arguments.algorithm = None
    else:
        arguments.algorithm = algorithm
    arguments.config = config
    arguments.config_contents = contents
    return True


def _print_capabilities_human(payload: Mapping[str, object]) -> None:
    print(f"Hillclimb CLI {payload['cli_version']} | MCP {payload['protocol_version']}")
    entries = payload["algorithms"]
    assert isinstance(entries, Sequence)
    specialty = ", ".join(
        entry["id"] for entry in entries if entry.get("optimizer_type") == "specialty"  # type: ignore[union-attr]
    )
    autoresearch = ", ".join(
        f"{entry['id']} ({entry['name']})"
        for entry in entries
        if entry.get("optimizer_type") == "autoresearch"  # type: ignore[union-attr]
    )
    print(f"Specialty   : {specialty}")
    print(f"Autoresearch: {autoresearch}")
    print(f"Templates   : {', '.join(payload['templates'])}")  # type: ignore[arg-type]
    print(f"Targets     : {', '.join(payload['targets'])}")  # type: ignore[arg-type]
    surfaces = payload["surfaces"]
    assert isinstance(surfaces, Mapping)
    surface_list = ", ".join(f"{name}={'yes' if enabled else 'no'}" for name, enabled in surfaces.items())
    print(f"Surfaces    : {surface_list}")
    daemon_info = payload["daemon"]
    assert isinstance(daemon_info, Mapping)
    print(f"Daemon      : {daemon_info['binary']} (executable={daemon_info['executable']})")


def _execute(arguments: argparse.Namespace) -> int:
    if arguments.operation == "inference":
        inference.execute(arguments)
        return int(ExitCode.COMPLETED)
    operation = arguments.operation
    json_mode = _is_json(arguments)
    plain_mode = _is_plain(arguments)
    status_exit = headless_exit_code if json_mode else exit_code_for_status
    if operation in ("login", "logout", "whoami", "auth"):
        return execute_auth(arguments, operation, json_mode)
    if operation == "bench":
        return bench.execute(arguments, json_mode=json_mode)
    if operation == "stream":
        from ..panel_streams.command import execute

        return execute(arguments)
    if operation == "update":
        _result(launcher.update(arguments.source))
        return int(ExitCode.COMPLETED)
    if operation == "providers":
        _result(inference.provider_status(env_file=arguments.env_file, devkit=arguments.devkit))
        return int(ExitCode.COMPLETED)
    if operation == "algorithms":
        _result({
            "optimizer_types": list(dict.fromkeys(entry["optimizer_type"] for entry in launcher.ALGORITHMS)),
            "algorithms": launcher.ALGORITHMS,
        })
        return int(ExitCode.COMPLETED)
    if operation == "containers":
        _result({"containers": [
            {"id": item.id, "kind": item.kind, "algorithm": item.algorithm,
             "tasks": item.tasks, "config": str(item.config) if item.config else None,
             "launcher": str(item.entrypoint) if item.entrypoint else None}
            for item in launcher.containers(Path.cwd(), arguments.config_dir)
        ]})
        return int(ExitCode.COMPLETED)
    if operation == "capabilities":
        from ..mcp_server import collect_capabilities

        payload = collect_capabilities(
            daemon=arguments.daemon,
            url=arguments.url,
            auth_token_env=arguments.auth_token_env,
        )
        if getattr(arguments, "providers", False):
            payload["providers"] = inference.provider_status()
        if getattr(arguments, "containers", False):
            payload["containers"] = [
                {
                    "id": item.id,
                    "kind": item.kind,
                    "algorithm": item.algorithm,
                    "tasks": item.tasks,
                }
                for item in launcher.containers(Path.cwd(), None)
            ]
        if json_mode or not sys.stdout.isatty():
            _result(payload)
        else:
            _print_capabilities_human(payload)
        return int(ExitCode.COMPLETED)
    if operation == "init":
        result = init_project(arguments.template, arguments.dir, overwrite=arguments.force)
        if json_mode:
            _result(result.to_dict())
        else:
            print(f"Initialized {result.template.value} project in {result.directory}:")
            for file_path in result.files:
                print(f"  - {file_path}")
        return int(ExitCode.COMPLETED)
    if operation == "skill":
        if arguments.skill_action == "install":
            target_dir = arguments.dir
            if target_dir is None:
                target_dir = Path(".claude/skills/hillclimb" if arguments.claude else ".agents/skills/hillclimb")
            result = install_skill(target_dir, overwrite=arguments.force)
            if json_mode:
                _result(result.to_dict())
            else:
                print(f"Installed Hillclimb agent skill at {result.skill_path}")
            return int(ExitCode.COMPLETED)
        raise PreflightError(f"Unsupported skill action {arguments.skill_action!r}")
    if operation == "mcp":
        from ..mcp_server import serve_stdio

        serve_stdio(
            daemon=arguments.daemon,
            url=arguments.url,
            gateway_url=getattr(arguments, "gateway_url", None),
            auth_token_env=arguments.auth_token_env,
            run_id=arguments.run_id,
            directory=arguments.directory,
            agent_slot=getattr(arguments, "agent_slot", None),
            operator_stream=getattr(arguments, "glyph_stream", None),
            enable_operator_tools=getattr(arguments, "operator_tools", False),
            enable_operator_writes=getattr(arguments, "operator_write", False),
        )
        return int(ExitCode.COMPLETED)
    if operation == "serve":
        import os

        try:
            from ..swarms_server import SwarmsServerConfig, serve_uvicorn
        except ModuleNotFoundError as error:
            raise PreflightError(
                f"`hillclimb serve` requires optional HTTP server dependencies ({error.name}); "
                "install synth-hillclimb[server]"
            ) from error

        token_env = getattr(arguments, "auth_token_env", None) or "HILLCLIMB_API_TOKEN"
        token = os.environ.get(token_env, "").strip() or None
        raw_daemon_url = getattr(arguments, "daemon_url", None)
        daemon_url = str(raw_daemon_url).strip() or None if raw_daemon_url else None
        cfg = SwarmsServerConfig(
            host=str(arguments.host),
            port=int(arguments.port),
            state_dir=Path(arguments.state_dir).expanduser().resolve(),
            api_token=token,
            no_auth=bool(arguments.no_auth),
            daemon_url=daemon_url,
        )
        try:
            serve_uvicorn(cfg)
        except ModuleNotFoundError as error:
            raise PreflightError(
                f"`hillclimb serve` requires optional HTTP server dependencies ({error.name}); "
                "install synth-hillclimb[server]"
            ) from error
        return int(ExitCode.COMPLETED)
    if operation == "logs":
        if arguments.after_seq < 0:
            raise PreflightError("--after-seq must be non-negative")
        run_id = arguments.run_id
        if arguments.url is None and run_id is None:
            run_id = _discover_single_run()
        if run_id is not None and run_id.version != 7:
            raise PreflightError("run ID must be a UUIDv7", code=PreflightCode.RUN_ID_NOT_UUIDV7)
        with open_run_client(
            run_id=run_id,
            directory=arguments.directory,
            url=arguments.url,
            auth_token_env=arguments.auth_token_env,
        ) as client:
            final_status = stream_logs(
                client,
                follow=arguments.follow,
                json_mode=json_mode,
                after_seq=arguments.after_seq,
            )
        return status_exit(final_status)

    if operation == "tui":
        if json_mode or getattr(arguments, "non_interactive", False):
            raise InputRequired("tui", "terminal_required", "Use status --json or attach --headless.")
        from ..tui import fleet_tui

        panel = getattr(arguments, "panel", None)
        run_id = getattr(arguments, "run_id", None)
        run_plan = getattr(arguments, "run_plan", None)
        replay_summary = getattr(arguments, "replay_summary", None)
        swarm_evidence = getattr(arguments, "swarm_evidence", None)
        sources_config = getattr(arguments, "sources_config", None)
        source_name = getattr(arguments, "source", None)
        enable_mcp_attach = bool(getattr(arguments, "enable_mcp_attach", False))
        evidence_worker = getattr(arguments, "evidence_worker", None)
        evidence_stream = getattr(arguments, "evidence_stream", None)
        evidence_cursor = getattr(arguments, "evidence_cursor", None)
        evidence_node = getattr(arguments, "evidence_node", None)
        evidence_artifact = getattr(arguments, "evidence_artifact", None)
        evidence_follow = bool(getattr(arguments, "follow", False))
        has_evidence_flags = (
            any(
                val is not None
                for val in (evidence_worker, evidence_stream, evidence_cursor, evidence_node, evidence_artifact)
            )
            or evidence_follow
        )
        if (campaign := getattr(arguments, "campaign", None)) is not None:
            if any((panel, run_id, source_name, run_plan, replay_summary, swarm_evidence, has_evidence_flags,
                    arguments.url, arguments.cloud_url, getattr(arguments, "observer_socket", None))):
                raise ValueError("--campaign selects its runs and cannot be combined with single-run or endpoint flags")
            from ..tui.campaign import open_campaign

            open_campaign(
                campaign, sources_config=sources_config, runs_root=arguments.runs_dir,
                plain=bool(getattr(arguments, "plain", False)), theme=arguments.theme,
            )
            return int(ExitCode.COMPLETED)
        if has_evidence_flags and panel != "evidence":
            raise ValueError("Evidence flags (--evidence-*, --follow) require --panel evidence")
        if source_name and not panel:
            raise ValueError("--source requires --panel and --run-id")
        if panel and not run_id:
            raise ValueError("--panel requires --run-id")
        if enable_mcp_attach and panel:
            raise ValueError("--enable-mcp-attach cannot be combined with --panel")
        if run_plan and not panel:
            raise ValueError("--run-plan requires --panel and --run-id")
        if replay_summary and not panel:
            raise ValueError("--replay-summary requires --panel and --run-id")
        if swarm_evidence and panel not in {"preview", "workers", "candidates", "events"}:
            raise ValueError("--swarm-evidence requires a swarm run panel and --run-id")
        if panel and run_id:
            from ..tui.evidence import EvidenceTarget
            from ..tui.panels import open_run_panel

            evidence_target = (
                EvidenceTarget(
                    run_id=run_id,
                    source_name=source_name,
                    worker_id=evidence_worker,
                    stream=evidence_stream,
                    cursor=evidence_cursor,
                    node_id=evidence_node,
                    artifact_name=evidence_artifact,
                    follow=evidence_follow,
                )
                if panel == "evidence"
                else None
            )
            open_run_panel(
                panel,
                run_id,
                url=arguments.url,
                cloud_url=arguments.cloud_url,
                auth_token_env=arguments.auth_token_env,
                runs_root=arguments.runs_dir,
                plain=bool(getattr(arguments, "plain", False)),
                theme=getattr(arguments, "theme", "auto"),
                run_plan=run_plan,
                replay_summary=replay_summary,
                swarm_evidence=swarm_evidence,
                sources_config=sources_config,
                source_name=source_name,
                observer_socket=getattr(arguments, "observer_socket", None),
                evidence_target=evidence_target,
                worker_fields=getattr(arguments, "worker_fields", None),
            )
            return int(ExitCode.COMPLETED)

        opt_filter = (
            launcher.OptimizerType(arguments.optimizer_type)
            if getattr(arguments, "optimizer_type", None)
            else None
        )
        fleet_tui(
            url=getattr(arguments, "url", None),
            cloud_url=getattr(arguments, "cloud_url", None),
            sources_config=sources_config,
            auth_token_env=getattr(arguments, "auth_token_env", "SYNTH_API_KEY"),
            runs_root=getattr(arguments, "runs_dir", None),
            filter_type=opt_filter,
            pi_autoresearch=bool(getattr(arguments, "piautoresearch", False)),
            agent_model=getattr(arguments, "agent_model", None),
            resume=getattr(arguments, "resume", None),
            initial_run_reference=run_id,
            rex_panel_mode=getattr(arguments, "rex_panels", "auto"),
            theme=getattr(arguments, "theme", "auto"),
            enable_mcp_attach=enable_mcp_attach,
            dev_mode=bool(getattr(arguments, "dev_mode", False)),
            cloud_backend=getattr(arguments, "cloud_backend", None),
        )
        return int(ExitCode.COMPLETED)

    if operation == "start":
        if not _select_start(arguments):
            return int(ExitCode.COMPLETED)
        operation = "run"
    elif operation == "run" and getattr(arguments, "container", None):
        if not _select_start(arguments):
            return int(ExitCode.COMPLETED)
    elif (
        operation == "run"
        and arguments.config is None
        and arguments.config_file is None
    ):
        if not _select_start(arguments):
            return int(ExitCode.COMPLETED)

    if operation == "fork":
        operation = "slice"
    if operation == "operator":
        op_run = Run.locate(arguments.run_id, arguments.directory)
        return execute_operator_subcommand(arguments, run=op_run)

    target_url = getattr(arguments, "url", None)
    auth_token_env = getattr(arguments, "auth_token_env", None)
    if operation in {"run", "eval"}:
        run_id = arguments.run_id if arguments.run_id is not None else _new_run_id()
    elif target_url is not None:
        run_id = arguments.run_id
    elif arguments.run_id is not None:
        run_id = arguments.run_id
    elif operation == "attach":
        run_id = _discover_single_run()
    else:
        raise PreflightError(f"`hillclimb {operation}` requires a run_id or --url")
    if run_id is not None and run_id.version != 7:
        raise PreflightError("run ID must be a UUIDv7", code=PreflightCode.RUN_ID_NOT_UUIDV7)
    run = Run.locate(run_id, arguments.directory) if run_id is not None else None
    launch_fn = _resolve_launch()
    if operation in {"run", "eval"}:
        assert run is not None and run_id is not None
        config = arguments.config or arguments.config_file
        preloaded = getattr(arguments, "config_contents", None)
        if preloaded is None and config is not None and config.is_file():
            preloaded = _read_campaign_config(config)
        if isinstance(preloaded, Mapping):
            _admit_preloaded_launch(arguments, preloaded)
            require_live_campaign(preloaded)
        if (
            operation == "run"
            and getattr(arguments, "project", None) is not None
            and isinstance(preloaded, Mapping)
            and preloaded.get("algorithm_id") in ("autoresearch", "autoresearch-swarms")
            and isinstance(preloaded.get("runtime"), Mapping)
            and "craftax" in preloaded["runtime"]
        ):
            if launcher.pinned_temper_backend() is not None:
                raise launcher.TemperBackendRequired(str(preloaded["algorithm_id"]))
            from .native_project_run import run_native_project_campaign

            return run_native_project_campaign(
                arguments, preloaded, run, launch_fn, json_mode=json_mode, plain_mode=plain_mode,
            )
        if operation == "run":
            from ..autoresearch.request import is_autoresearch_algorithm, is_autoresearch_config_mapping
            from ..autoresearch.surface_bridge import run_autoresearch_cli

            if (
                config is not None
                and isinstance(preloaded, Mapping)
                and preloaded.get("schema_version") == RUN_REQUEST_SCHEMA_V2
            ):
                return execute_v2_run(
                    config,
                    arguments,
                    run_id=run_id,
                    json_mode=json_mode,
                    plain_mode=plain_mode,
                )
            if (preloaded is not None and is_autoresearch_config_mapping(preloaded)) or is_autoresearch_algorithm(
                getattr(arguments, "algorithm", None)
            ):
                run_autoresearch_cli(
                    config_path=config,
                    config_doc=preloaded,
                    algorithm=getattr(arguments, "algorithm", None),
                    output_dir=arguments.directory,
                    run_id=str(run_id),
                    json_mode=json_mode,
                    project_id=getattr(arguments, "project", None),
                )
                return int(ExitCode.COMPLETED)
        if getattr(arguments, "project", None) is not None:
            from ..operator_glyph import OperatorError

            raise OperatorError("project_ar_only", "--project is available for AR-SINGLE and AR-SWARM.")
        with ExitStack() as files:
            campaign = getattr(arguments, "config_contents", None)
            canonical_algo = (
                launcher.canonical_algorithm(arguments.algorithm)
                if getattr(arguments, "algorithm", None)
                else None
            )
            seed_arg = arguments.seed
            # Every file config is stamped with this run id, exactly as `--container` is; the
            # daemon requires the field and a JSON CampaignConfig may omit it.
            if campaign is not None or (config is not None and config.is_file()):
                run.directory.parent.mkdir(parents=True, exist_ok=True)
                temporary = files.enter_context(
                    tempfile.NamedTemporaryFile(mode="w+", dir=run.directory.parent)
                )
                if campaign is None:
                    assert config is not None
                    campaign = _read_campaign_config(config)
                if is_declarative_optimizer_toml(campaign):
                    assert config is not None
                    try:
                        opt_cfg = load_optimizer_toml(config)
                        if canonical_algo and opt_cfg.algorithm != canonical_algo:
                            raise PreflightError(
                                f"Campaign algorithm is {opt_cfg.algorithm!r}, expected {canonical_algo!r}"
                            )
                        campaign = compile_optimizer_toml_to_campaign(
                            opt_cfg,
                            run_id=run_id,
                            seed_override=seed_arg,
                        )
                    except OptimizerConfigError as error:
                        raise PreflightError(str(error)) from error
                    canonical_algo = None
                    seed_arg = None
                if isinstance(campaign.get("runtime"), dict) and "craftax" in campaign["runtime"]:
                    arguments.daemon = launcher.craftax_daemon(arguments.daemon, launcher.local_source())
                campaign["run_id"] = str(run_id)
                if _experimental_opt_in(arguments, campaign):
                    # The daemon applies its own release gate; carry the admitted opt-in to it.
                    campaign["experimental"] = True
                require_container_target_capabilities(campaign)
                temporary.write(json.dumps(campaign))
                temporary.flush()
                config = Path(temporary.name)
            elif config is not None and not config.is_file():
                raise PreflightError(f"Campaign configuration file not found: {config}")
            _result(
                launch_fn(
                    run,
                    daemon=arguments.daemon,
                    mode=operation,
                    algorithm=canonical_algo,
                    seed=seed_arg,
                    config=config,
                    tick_millis=arguments.tick_millis,
                    **({"experimental": True} if _experimental_opt_in(arguments, None) else {}),
                )
            )
        if not arguments.detach:
            final_status = _attach(
                run,
                0,
                getattr(arguments, "headless", False),
                json_mode=json_mode,
                plain_mode=plain_mode,
            )
            if final_status is not None:
                return status_exit(final_status)
        return int(ExitCode.COMPLETED)
    if operation == "resume" and not arguments.live and target_url is None:
        assert run is not None
        if (run.directory / "craftax").is_dir():
            arguments.daemon = launcher.craftax_daemon(arguments.daemon, launcher.local_source())
        _result(
            launch_fn(
                run,
                daemon=arguments.daemon,
                mode=operation,
                tick_millis=arguments.tick_millis,
            )
        )
        if not arguments.detach:
            final_status = _attach(
                run,
                0,
                getattr(arguments, "headless", False),
                json_mode=json_mode,
                plain_mode=plain_mode,
            )
            if final_status is not None:
                return status_exit(final_status)
        return int(ExitCode.COMPLETED)
    if operation == "status" and (arguments.offline or getattr(arguments, "immutable_backup", False)):
        if run is None:
            raise PreflightError("`hillclimb status --offline` requires a run_id")
        _status_result(
            _offline_status(arguments.daemon, run, getattr(arguments, "immutable_backup", False)),
            run_id,
            arguments,
        )
        return int(ExitCode.COMPLETED)
    if operation == "limits":
        return execute_limits_command(
            arguments,
            run=run,
            run_id=run_id,
            target_url=target_url,
            auth_token_env=auth_token_env,
        )
    if operation in {"messages", "reply"}:
        return execute_messages_or_reply(
            operation,
            arguments,
            run=run,
            run_id=run_id,
            target_url=target_url,
            auth_token_env=auth_token_env,
        )
    if operation == "attach":
        final_status = _attach(
            run,
            arguments.after_seq,
            arguments.headless,
            json_mode=json_mode,
            plain_mode=plain_mode,
            url=target_url,
            auth_token_env=auth_token_env,
        )
        if final_status is not None:
            return status_exit(final_status)
        return int(ExitCode.COMPLETED)
    if operation == "board":
        assert run is not None
        if json_mode and not arguments.png:
            with Client(run) as client:
                status = client.status()
                _result({"run_id": str(run.run_id), "summary": status, "visuals": client.visuals()})
                if arguments.watch and status.get("status") not in TERMINAL_STATUSES:
                    for event in client.events(after_seq=int(status.get("event_seq", 0))):
                        status = client.status()
                        _result({"run_id": str(run.run_id), "cursor": event.seq, "summary": status,
                                 "visuals": client.visuals()})
                        if status.get("status") in TERMINAL_STATUSES:
                            break
            return int(ExitCode.COMPLETED)
        try:
            from ..tui import board
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("prompt_toolkit"):
                raise PreflightError(
                    "Interactive board requires optional TUI dependency `prompt_toolkit` "
                    "(install `synth-hillclimb[tui]`)"
                ) from error
            raise

        board(run, arguments.watch, arguments.png)
        if json_mode:
            _result({"run_id": str(run.run_id), "png": str(arguments.png.resolve())})
        return int(ExitCode.COMPLETED)
    if operation == "send":
        assert run is not None
        with Client(run) as client:
            name = arguments.command
            value = arguments.payload
            if name in client.status().get("optimizer_commands", {}):
                command, value = Command.ALGO, {name: json.loads(value or "{}")}
            else:
                command = Command(name)
                if value is not None and command != Command.STEER:
                    value = json.loads(value)
            _result(
                client.command(
                    command,
                    value=value,
                    op_id=arguments.op_id or uuid4(),
                    expected_epoch=arguments.expected_epoch,
                    enqueue=True,
                )
            )
        return int(ExitCode.COMPLETED)
    if operation == "observe":
        assert run is not None
        output = arguments.output
        if output is None:
            with Client(run) as client:
                output = (
                    Path(str(client.status()["directory"])) / "observer" / "visuals"
                )
        _follow(run, after_seq=arguments.after_seq, output=output, interactive=can_prompt(arguments))
        return int(ExitCode.COMPLETED)

    client_ctx = (
        open_run_client(
            run_id=run_id,
            directory=arguments.directory,
            url=target_url,
            auth_token_env=auth_token_env,
        )
        if target_url is not None
        else Client(run)  # type: ignore[arg-type]
    )
    with client_ctx as client:
        if operation == "status":
            _status_result(dict(client.status()), run_id, arguments)
        elif operation == "slice":
            at_seq = getattr(arguments, "at_seq", None)
            if at_seq is not None and at_seq < 0:
                raise PreflightError("--at-seq must be non-negative")
            _result(
                client.slice(
                    arguments.destination,
                    proposal=arguments.proposal,
                    intervention=_read_intervention(arguments.intervention),
                    at_seq=at_seq,
                )
            )
        elif operation == "cancel":
            assert run_id is not None
            _cancel(client, run, run_id, arguments)
        else:
            command = Command(operation.replace("-", "_"))
            _result(
                client.command(
                    command,
                    value=_control_value(command, arguments),
                    op_id=arguments.op_id or uuid4(),
                    expected_epoch=arguments.expected_epoch,
                )
            )
    return int(ExitCode.COMPLETED)
