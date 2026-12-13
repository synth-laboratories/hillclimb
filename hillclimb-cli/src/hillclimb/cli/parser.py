"""CLI argument parser and global flag definitions for ``hillclimb``."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from uuid import UUID

from .. import bench, inference, launcher
from ..removed_knobs import add_removed_rounds_flags
from ..run_id_errors import (
    CLI_EXPECTED_FORM,
    CLI_NEXT_ACTION,
    CLI_TYPE_MESSAGE,
    INVALID_RUN_ID,
    last_rejected_cli_shape,
    parse_cli_run_id,
)
from ..run_results import ATTEMPTS_AFTER_ERROR, is_attempt_cursor
from ..skill_template import TEMPLATE_NAMES


def _parse_public_run_id(value: str):
    return value if value.startswith("run_") else parse_cli_run_id(value)


class _ArgumentParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        # Common output flags apply at any nesting depth. Preserve passthrough argv.
        argv = list(sys.argv[1:] if args is None else args)
        stop = argv.index("--") if "--" in argv else len(argv)
        options = argv[:stop]
        common = {flag for flag in ("--json", "--non-interactive") if flag in options}
        arguments = [arg for arg in options if arg not in common] + argv[stop:]
        parsed, unknown = super().parse_known_args(arguments, namespace)
        if unknown:
            if set(unknown) == {"--yes"} and "--yes" in options:
                parsed.non_interactive = True
            else:
                self.error("unrecognized arguments: " + " ".join(unknown))
        if "--json" in common:
            parsed.json = True
        if "--non-interactive" in common:
            parsed.non_interactive = True
        return parsed

    def error(self, message: str) -> None:
        argv = sys.argv[1:]
        options = argv[:argv.index("--")] if "--" in argv else argv
        if "--json" in options:
            # argparse diagnostics can contain a literal credential supplied by mistake.
            if CLI_TYPE_MESSAGE in message:
                error = {"code": INVALID_RUN_ID, "command": self.prog, "expected": CLI_EXPECTED_FORM,
                         "received_shape": last_rejected_cli_shape(), "next_action": CLI_NEXT_ACTION}
            else:
                error = {"code": "invalid_arguments", "command": self.prog,
                         "next_action": f"Check {self.prog} --help for accepted arguments."}
            receipt = {"schema_version": "hillclimb.cli.usage-error.v1", "error": error, "exit_code": 2}
            prefix = "the following arguments are required: "
            if message.startswith(prefix):
                receipt["error"]["required_arguments"] = message.removeprefix(prefix).split(", ")
            self.exit(2, json.dumps(receipt) + "\n")
        super().error(message)


def _parse_attempt_cursor(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(ATTEMPTS_AFTER_ERROR) from error
    if not is_attempt_cursor(parsed):
        raise argparse.ArgumentTypeError(ATTEMPTS_AFTER_ERROR)
    return parsed


def _output_parent() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--non-interactive", action="store_true", default=argparse.SUPPRESS)
    parent.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit machine-readable JSON")
    parent.add_argument("--plain", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY UI")
    return parent


def _cli_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    import tomllib

    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if pyproject.is_file():
        try:
            with pyproject.open("rb") as stream:
                proj_version = tomllib.load(stream).get("project", {}).get("version")
            if isinstance(proj_version, str) and proj_version.strip():
                return proj_version.strip()
        except (OSError, ValueError):
            pass
    try:
        return version("synth-hillclimb")
    except PackageNotFoundError:
        return "0.1.0"


def _cli_build_version() -> str:
    version = _cli_version()
    manifest_path = Path(__file__).resolve().parent.parent / "native" / "manifest.json"
    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if not isinstance(manifest, dict):
        manifest = {}
    source = launcher.local_source() if not manifest else None
    channel = manifest.get("channel")
    commit = manifest.get("sourceCommit")
    if channel not in ("dev", "nightly", "release"):
        if "nightly" in version.lower() or re.search(r"\.dev\d{8}(?:[.+]|$)", version):
            channel = "nightly"
        elif source is not None or ".dev" in version.lower():
            channel = "dev"
        else:
            channel = "release"
    if source is not None:
        try:
            probe = subprocess.run(
                ["git", "rev-parse", "--short=8", "HEAD"], cwd=source,
                capture_output=True, text=True, timeout=0.5, check=False,
            )
            commit = probe.stdout.strip() if probe.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            pass
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
        return f"{version} ({channel} {commit[:8]})"
    return f"{version} ({channel})"


def _parser() -> argparse.ArgumentParser:
    output = _output_parent()
    parser = _ArgumentParser(prog="hillclimb")
    parser.add_argument("--non-interactive", "--yes", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--plain", action="store_true", help="Disable interactive TTY UI")
    parser.add_argument(
        "--version",
        action="version",
        version=f"hillclimb {_cli_version()}",
    )
    parser.add_argument(
        "--daemon", default=launcher.default_daemon()
    )
    commands = parser.add_subparsers(dest="operation", required=True)

    from .operator_commands import execute_operator_view

    from .harbor_commands import register_harbor
    from .wiki_commands import register_wiki

    register_wiki(commands, output)
    register_harbor(commands, output)

    recording = argparse.ArgumentParser(add_help=False)
    recording.add_argument(
        "--glyph-stream", type=Path, default=argparse.SUPPRESS, help="Read a Glyph recording",
    )
    project = commands.add_parser(
        "project", parents=[output, recording], help="Manage AR projects",
    )
    project.set_defaults(handler=execute_operator_view, glyph_stream=None)
    project_actions = project.add_subparsers(dest="project_action", required=True)
    new_project = project_actions.add_parser("new", parents=[output, recording])
    new_project.add_argument("name")
    new_project.add_argument("--config", type=Path, help="Project configuration TOML to copy")
    new_project.add_argument("--project-id", type=UUID, help="Stable ID for retrying project creation")
    project_actions.add_parser("list", parents=[output, recording])
    for action in ("show", "archive"):
        target = project_actions.add_parser(action, parents=[output, recording])
        target.add_argument("project_id", type=UUID)

    from ..operator_batch import JOB_KINDS

    batch = commands.add_parser("batch", parents=[output], help="Manage deferred AR project batches")
    batch.set_defaults(handler=execute_operator_view, glyph_stream=None)
    batch_actions = batch.add_subparsers(dest="batch_action", required=True)
    for action in ("submit", "show", "poll", "cancel", "wait"):
        target = batch_actions.add_parser(action, parents=[output])
        target.add_argument("--project", type=UUID, required=True)
        target.add_argument("--job-id", type=UUID, required=True)
        if action != "show":
            target.add_argument("--env-file", type=Path)
        if action == "submit":
            target.add_argument("--run-id", type=UUID, required=True)
            target.add_argument("--kind", choices=JOB_KINDS, required=True)
            target.add_argument("--input", type=Path, required=True)
            target.add_argument("--wall-seconds", type=int, required=True)
            target.add_argument("--proof", action="store_true", help="Refuse OpenAI API for a Synth proof")

    feed = commands.add_parser("feed", parents=[output, recording], help="Read AR project reports")
    feed.set_defaults(handler=execute_operator_view, glyph_stream=None)
    feed.add_argument("--decisions-only", action="store_true")
    feed_actions = feed.add_subparsers(dest="feed_action")
    feed_reply = feed_actions.add_parser("reply", parents=[output, recording])
    feed_reply.add_argument("report_id", type=UUID)
    feed_reply.add_argument("text")
    feed_reply.add_argument("--op-id", type=UUID, help="Stable steering operation ID for retries")
    feed_dispatch = feed_actions.add_parser(
        "dispatch", parents=[output, recording], help="Dispatch due AR reports and decisions"
    )
    feed_dispatch.add_argument("--project", type=UUID)


    dashboard = commands.add_parser(
        "dashboard", parents=[output, recording], help="Show status across AR projects",
    )
    dashboard.set_defaults(handler=execute_operator_view, glyph_stream=None)
    dashboard_views = dashboard.add_mutually_exclusive_group()
    dashboard_views.add_argument("--tui", action="store_true")
    dashboard_views.add_argument("--rex", action="store_true")
    dashboard_views.add_argument(
        "--web", action="store_true", help="Serve a read-only browser dashboard on 127.0.0.1",
    )
    dashboard.add_argument(
        "--port", type=int, default=0, help="Port for --web (default: any free port)",
    )
    dashboard.add_argument(
        "--immutable-backup", action="store_true", help="With --web, read frozen native ledgers",
    )

    inference.add_arguments(commands.add_parser("inference", help="Local inference providers"))
    bench.add_arguments(commands.add_parser("bench", parents=[output], help="List, run, and inspect benchmark presets"), output)
    from ..panel_streams.command import add_arguments as add_stream_arguments

    add_stream_arguments(commands.add_parser("stream", help="Publish, observe, and visualize streams"))

    update = commands.add_parser("update", parents=[output], help="Refresh the CLI from a local checkout")
    update.add_argument("--source", type=Path)
    providers = commands.add_parser("providers", parents=[output], help="Show local inference providers")
    providers.add_argument("--env-file", type=Path)
    providers.add_argument("--devkit", type=Path)
    commands.add_parser("algorithms", parents=[output], help="List supported optimizers")

    def reject_inline_key(_: str) -> None:
        raise argparse.ArgumentTypeError("read the API key from stdin or use --api-key-file")

    def _add_login_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--yes", dest="non_interactive", action="store_true", default=argparse.SUPPRESS)
        methods = p.add_mutually_exclusive_group()
        methods.add_argument("--device", action="store_true", help="Use RFC 8628 device sign-in (SSH / headless)")
        methods.add_argument("--api-key", nargs="?", const=True, type=reject_inline_key, help="Read a Synth API key from stdin")
        methods.add_argument("--api-key-file", type=Path, help="Read a Synth API key from a file")
        p.add_argument("--api-base", type=str, default=None, help="Override Synth API origin (default https://api.usesynth.ai)")
        p.add_argument("--oauth-base", type=str, default=None, help="Override Synth OAuth origin (default https://mcp.usesynth.ai)")
        p.add_argument("--label", type=str, default=None, help="Label for checked-out Hillclimb API key")
        p.add_argument("--ttl-days", type=int, default=90, help="Lifetime in days for checked-out API key (1-365)")
        p.add_argument("--no-browser", action="store_true", help="Print sign-in URL without opening a browser")

    login_parser = commands.add_parser(
        "login", parents=[output], help="Sign in to Synth and check out a Hillclimb API key"
    )
    _add_login_flags(login_parser)
    commands.add_parser("logout", parents=[output], help="Remove local Synth CLI credentials")
    whoami_parser = commands.add_parser(
        "whoami", parents=[output], help="Show active Synth identity and inference status"
    )
    whoami_parser.add_argument("--api-base", type=str, default=None)
    whoami_parser.add_argument("--check", action="store_true", help="Verify live Synth/Inkling-2-Mini access")

    auth_parser = commands.add_parser("auth", parents=[output], help="Manage Synth sign-in and API key checkout")
    auth_sub = auth_parser.add_subparsers(dest="auth_action", required=True)
    auth_login = auth_sub.add_parser("login", parents=[output], help="Sign in to Synth and check out an API key")
    _add_login_flags(auth_login)
    auth_sub.add_parser("logout", parents=[output], help="Remove local Synth CLI credentials")
    auth_status = auth_sub.add_parser("status", parents=[output], help="Show Synth auth status")
    auth_status.add_argument("--api-base", type=str, default=None)
    auth_status.add_argument("--check", action="store_true", help="Verify live Synth/Inkling-2-Mini access")
    containers = commands.add_parser("containers", parents=[output], help="List configured container campaigns")
    containers.add_argument("--config-dir", type=Path)

    capabilities_parser = commands.add_parser(
        "capabilities", parents=[output], help="Show supported daemon, adapter, provider, and MCP capabilities"
    )
    capabilities_parser.add_argument("--url", type=str, help="Probe an HTTP daemon URL")
    capabilities_parser.add_argument("--auth-token-env", type=str, help="Bearer token env var for remote URL")
    capabilities_parser.add_argument("--providers", action="store_true", help="Include local provider auth status")
    capabilities_parser.add_argument("--containers", action="store_true", help="Include discoverable container targets")

    init_parser = commands.add_parser(
        "init", parents=[output], help="Initialize a starter Hillclimb project and optimizer.toml"
    )
    init_parser.add_argument(
        "template",
        nargs="?",
        default="python",
        help=f"Starter template ({', '.join(TEMPLATE_NAMES)})",
    )
    init_parser.add_argument("--dir", type=Path, default=Path("."), help="Destination directory")
    init_parser.add_argument("--force", action="store_true", help="Overwrite existing starter files")

    skill_parser = commands.add_parser("skill", parents=[output], help="Manage agent skill files")
    skill_commands = skill_parser.add_subparsers(dest="skill_action", required=True)
    skill_install = skill_commands.add_parser(
        "install", parents=[output], help="Install SKILL.md for coding agents"
    )
    skill_install.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Target skill directory (default .agents/skills/hillclimb)",
    )
    skill_install.add_argument(
        "--claude",
        action="store_true",
        help="Install under .claude/skills/hillclimb when --dir is omitted",
    )
    skill_install.add_argument("--force", action="store_true", help="Overwrite existing SKILL.md")

    logs_parser = commands.add_parser(
        "logs", parents=[output], help="Stream human-readable or NDJSON campaign logs"
    )
    logs_parser.add_argument("run_id", type=parse_cli_run_id, nargs="?")
    logs_parser.add_argument("-f", "--follow", action="store_true", help="Follow live SSE events until terminal state")
    logs_parser.add_argument("--after-seq", type=int, default=0, help="Replay events strictly after sequence number")
    logs_parser.add_argument("--directory", type=Path)
    logs_parser.add_argument("--url", type=str, help="Daemon HTTP URL for TCP/cloud campaigns")
    logs_parser.add_argument("--auth-token-env", type=str, help="Bearer token env var for remote URL")

    mcp_parser = commands.add_parser(
        "mcp", parents=[output], help="Run the dual-profile stdio JSON-RPC 2.0 MCP server (operator or --agent-slot)"
    )
    mcp_parser.add_argument("--call", dest="mcp_call", metavar="TOOL", help="Call one gateway MCP tool")
    mcp_parser.add_argument(
        "--arguments", dest="mcp_arguments", metavar="FILE",
        help="JSON arguments for --call (use - for stdin)",
    )
    mcp_parser.add_argument("--operator-tools", action="store_true", help="Expose AR operator views")
    mcp_parser.add_argument("--operator-write", action="store_true", help="Allow operator writes, including gateway run_launch")
    mcp_parser.add_argument("--glyph-stream", type=Path, help="Read a Glyph recording")
    mcp_parser.add_argument("--run-id", type=parse_cli_run_id, help="Attach default run UUID")
    mcp_parser.add_argument("--directory", type=Path, help="Run directory for --run-id")
    mcp_endpoint = mcp_parser.add_mutually_exclusive_group()
    mcp_endpoint.add_argument("--url", type=str, help="Daemon HTTP URL")
    mcp_endpoint.add_argument("--gateway-url", type=str, help="Read runs from a Swarms gateway HTTP URL")
    mcp_parser.add_argument("--auth-token-env", type=str, help="Bearer token env var for remote URL")

    tui_parser = commands.add_parser(
        "tui", parents=[output], help="Open the unified Hillclimb + Swarms TUI (client/server HTTP+SSE)"
    )
    tui_parser.add_argument("--url", type=str, default=None, help="Connect to a synth-v1 server URL (local or cloud)")
    tui_parser.add_argument("--cloud-url", type=str, default=None, help="Additional Cloud Swarms synth-v1 URL for unified fleet")
    tui_parser.add_argument(
        "--dev",
        "--dev-mode",
        dest="dev_mode",
        action="store_true",
        default=False,
        help="Enable developer mode (allows the agent and operator to switch Synth Cloud backends across prod, staging, and local slots)",
    )
    tui_parser.add_argument(
        "--cloud-backend",
        type=str,
        default=None,
        help="Initial Synth Cloud backend (prod, staging, slotN, platform, or URL; implies --dev)",
    )
    tui_parser.add_argument("--sources-config", type=Path, help="Use named endpoint profiles from a TOML file")
    tui_parser.add_argument("--source", help="Source profile for a standalone panel")
    tui_parser.add_argument("--campaign", type=Path, help="Watch a group of runs from a campaign TOML file")
    tui_parser.add_argument("--observer-socket", type=Path, help=argparse.SUPPRESS)
    tui_parser.add_argument("--auth-token-env", type=str, default="SYNTH_API_KEY", help="Bearer token env var for remote synth-v1 URL")
    tui_parser.add_argument("--runs-dir", type=Path, default=None, help="Local runs directory (when --url is omitted)")
    tui_parser.add_argument(
        "--rex-panels", choices=("auto", "embedded"), default="auto",
        help="Use native Rex panes where available, or keep all panels embedded",
    )
    tui_parser.add_argument(
        "--panel", choices=("events", "workers", "objectives", "research", "algorithm", "preview", "candidates", "cards", "evidence", "boxes", "lenses"),
        help="Open a standalone read-only panel for --run-id",
    )
    tui_parser.add_argument("--worker-fields", help="Comma-separated columns for the standalone Workers pane")
    tui_parser.add_argument("--evidence-worker", type=str, default=None, help="Target worker/slot ID for --panel evidence")
    tui_parser.add_argument("--evidence-stream", type=str, default=None, help="Target log stream name for --panel evidence")
    tui_parser.add_argument("--evidence-cursor", type=int, default=None, help="Target event cursor/sequence for --panel evidence")
    tui_parser.add_argument("--evidence-node", type=str, default=None, help="Target research-log node ID for --panel evidence")
    tui_parser.add_argument("--evidence-artifact", type=str, default=None, help="Target output artifact name for --panel evidence")
    tui_parser.add_argument("--follow", action="store_true", default=False, help="Follow live tail in --panel evidence")
    tui_parser.add_argument("--theme", choices=("auto", "light", "dark"), default="auto",
                            help="Match the terminal appearance or choose a palette explicitly")
    tui_parser.add_argument("--run-id", help="Open a run by ID or source:run_id in the workspace or selected panel")
    tui_parser.add_argument("--run-plan", type=Path, help="Read recorded provenance from a local run's resolved plan")
    tui_parser.add_argument("--replay-summary", type=Path, help="Show a local offline sealed replay alongside run scores")
    tui_parser.add_argument("--swarm-evidence", type=Path, help="Show run-bound, recovered swarm drafts alongside live readback")
    tui_parser.add_argument(
        "--type",
        dest="optimizer_type",
        choices=[item.value for item in launcher.OptimizerType],
        default=None,
        help="Initial OptimizerType filter (specialty or autoresearch)",
    )
    tui_parser.add_argument(
        "--piautoresearch",
        action="store_true",
        default=False,
        help="Launch in pi-autoresearch UX-compatible single-column ledger mode",
    )
    tui_parser.add_argument(
        "--agent-model",
        type=str,
        default=None,
        help="Model for the native Codex operator (e.g. codex/openai/gpt-6.1-terra)",
    )
    tui_parser.add_argument(
        "--resume",
        nargs="?",
        const="__pick__",
        default=None,
        help="Resume a previous TUI conversation (pass a session ID or omit to pick interactively)",
    )
    tui_parser.add_argument(
        "--enable-mcp-attach",
        action="store_true",
        default=False,
        help="Expose an opt-in loopback MCP live-session attach endpoint for external clients",
    )
    mcp_parser.add_argument("--agent-slot", type=str, default=None, help="Signed hcslot1.* bearer token for inner agent-slot MCP")

    serve_parser = commands.add_parser(
        "serve",
        parents=[output],
        help="Run the local multi-run Swarms endpoint-swap HTTP gateway (synth-v1)",
    )
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    serve_parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Durable SQLite + CAS state directory (default: $HILLCLIMB_HOME/swarms-server)",
    )
    serve_parser.add_argument(
        "--auth-token-env",
        type=str,
        default="HILLCLIMB_API_TOKEN",
        help="Env var holding expected Bearer token (default HILLCLIMB_API_TOKEN)",
    )
    serve_parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable bearer token validation for localhost development",
    )
    serve_parser.add_argument(
        "--daemon-url",
        type=str,
        default=None,
        help="Upstream Rust hillclimb-daemon base URL for forwarding /api/synth-v1/* requests",
    )

    for name in ("start", "run", "eval"):
        options = {"help": "Pick or start a campaign"} if name == "start" else {}
        run = commands.add_parser(name, parents=[output], **options)
        source = run.add_mutually_exclusive_group(required=name == "eval")
        source.add_argument("config_file", nargs="?", type=Path)
        source.add_argument("--config", type=Path)
        run.add_argument("--yes", dest="non_interactive", action="store_true", default=argparse.SUPPRESS)
        run.add_argument("--headless", action="store_true")
        if name in ("start", "run"):
            source.add_argument("--container", help="Start a configured container by ID")
            run.add_argument("--config-dir", type=Path)
            run.add_argument("--project", type=UUID, help="AR project UUID")
        if name != "eval":
            run.add_argument("--algorithm", choices=None if launcher.RELEASE_BUILD else launcher.ALGORITHM_CHOICES)
            run.add_argument(
                "--experimental", action="store_true",
                help="Opt in to experimental algorithms (AR-SINGLE, AR-SWARM)",
            )
            run.add_argument("--dry-run", action="store_true", help="Run $0 Stage A RunPlanner (hc.plan) without launching")
            run.add_argument("--cost-usd-max", type=str, help="Declarative Limits.cost_usd_max decimal cap")
            run.add_argument("--wall-seconds-max", type=int, help="Declarative Limits.wall_time_seconds_max cap")
            run.add_argument("--posture", choices=["fast", "frugal", "balanced", "max_reward"], help="Preferences.posture")
            run.add_argument(
                "--question-mode",
                choices=["autonomous", "ask_nonblocking", "pause_on_question"],
                help="Communication.question_mode",
            )
            run.add_argument(
                "--execution-mode",
                choices=["live"],
                help="RunRequest.execution_mode",
            )
            run.add_argument("--random-seed", type=int, help="RunRequest.random_seed")
        else:
            run.set_defaults(algorithm=None)
        add_removed_rounds_flags(run, "--iterations", "--trials", "--rounds")
        run.add_argument("--seed", type=int)
        run.add_argument("--run-id", type=parse_cli_run_id)
        run.add_argument("--directory", type=Path)
        run.add_argument("--detach", action="store_true")
        run.add_argument("--tick-millis", type=int)
        if name == "run":
            run.add_argument("--gateway-url", help="Submit a RunRequest v2 to a Swarms gateway")
            run.add_argument("--auth-token-env", help="Environment variable holding the gateway bearer token")
            run.add_argument("--idempotency-key", help="Stable key to retry an uncertain gateway launch")

    # Canonical v2 `fork`, `limits`, `messages`, `reply`, and `operator` commands
    fork_parser = commands.add_parser("fork", parents=[output], help="Fork a checkpoint slice at barrier or --at-seq")
    fork_parser.add_argument("run_id", type=parse_cli_run_id, nargs="?")
    fork_parser.add_argument("--destination", type=Path, required=True)
    fork_parser.add_argument("--proposal", action="store_true")
    fork_parser.add_argument("--intervention", type=Path)
    fork_parser.add_argument("--at-seq", type=int, default=None)
    fork_parser.add_argument("--directory", type=Path)
    fork_parser.add_argument("--url", type=str)
    fork_parser.add_argument("--auth-token-env", type=str)

    limits_parser = commands.add_parser("limits", parents=[output], help="Inspect or update live run limits")
    limits_parser.add_argument("run_id", type=parse_cli_run_id, nargs="?")
    limits_parser.add_argument("--cost-usd-max", type=str, help="New USD decimal spend cap")
    limits_parser.add_argument("--micros", type=int, help="New cap in USD micros")
    limits_parser.add_argument("--op-id", type=UUID)
    limits_parser.add_argument("--expected-epoch", type=int)
    limits_parser.add_argument("--directory", type=Path)
    limits_parser.add_argument("--url", type=str)
    limits_parser.add_argument("--auth-token-env", type=str)

    msgs_parser = commands.add_parser("messages", parents=[output], help="List run messages or send guidance")
    msgs_parser.add_argument("run_id", type=parse_cli_run_id, nargs="?")
    msgs_parser.add_argument("--text", type=str, help="Guidance message text to send")
    msgs_parser.add_argument("--op-id", type=UUID)
    msgs_parser.add_argument("--expected-epoch", type=int)
    msgs_parser.add_argument("--directory", type=Path)
    msgs_parser.add_argument("--url", type=str)
    msgs_parser.add_argument("--auth-token-env", type=str)

    reply_parser = commands.add_parser("reply", parents=[output], help="Send steering/reply text to an active run")
    reply_parser.add_argument("run_id", type=parse_cli_run_id, nargs="?")
    reply_parser.add_argument("text", type=str)
    reply_parser.add_argument("--op-id", type=UUID)
    reply_parser.add_argument("--expected-epoch", type=int)
    reply_parser.add_argument("--directory", type=Path)
    reply_parser.add_argument("--url", type=str)
    reply_parser.add_argument("--auth-token-env", type=str)

    operator_parser = commands.add_parser("operator", parents=[output], help="Low-level daemon ledger & runtime operator commands")
    op_subs = operator_parser.add_subparsers(dest="operator_action", required=True)
    for op_name in ("confirm-price", "reconcile", "edit-runtime", "revert-runtime", "send"):
        sub = op_subs.add_parser(op_name, parents=[output])
        sub.add_argument("run_id", type=parse_cli_run_id)
        sub.add_argument("--directory", type=Path)
        sub.add_argument("--op-id", type=UUID)
        sub.add_argument("--expected-epoch", type=int)
        if op_name == "send":
            sub.add_argument("command")
            sub.add_argument("payload", nargs="?")
        if op_name in {"edit-runtime", "revert-runtime"}:
            sub.add_argument("--expected-revision", required=True)
        if op_name == "edit-runtime":
            sub.add_argument("--path", required=True)
            sub.add_argument("--content-file", type=Path, required=True)
            sub.add_argument("--rationale", required=True)
        if op_name == "revert-runtime":
            sub.add_argument("--target-revision", required=True)
        if op_name in {"reconcile", "confirm-price"}:
            sub.add_argument("--proof", required=True)
        if op_name == "confirm-price":
            sub.add_argument("--effect-id", required=True)

    from .daemon import lifecycle
    from .results import read_results
    from .wait import wait_for_run

    daemon = commands.add_parser("daemon", parents=[output], help="Manage the local daemon for one run")
    daemon.add_argument("daemon_action", choices=("status", "stop"))
    daemon.add_argument("run_id", type=parse_cli_run_id)
    daemon.add_argument("--directory", type=Path)
    daemon.set_defaults(handler=lifecycle)

    results = commands.add_parser("results", parents=[output], help="Read committed metrics from a local run ledger")
    results.add_argument("run_id", type=_parse_public_run_id,
                         help="Native run UUID or public run ID returned by the gateway")
    results.add_argument("--gateway-url", help="Read the result from a Swarms gateway")
    results.add_argument("--auth-token-env", help="Environment variable holding the gateway bearer token")
    results.add_argument("--directory", type=Path)
    results.add_argument("--immutable-backup", action="store_true", help="Read a frozen SQLite backup with no journal sidecars")
    results.add_argument("--attempts-after", type=_parse_attempt_cursor, metavar="SLOT",
                         help="Read the next page of Temper attempts after this slot index (attempts_next_after)")
    results.set_defaults(handler=read_results)

    wait = commands.add_parser("wait", parents=[output], help="Wait for a terminal run receipt")
    wait.add_argument("run_id", type=parse_cli_run_id, help="Run UUID printed by `hillclimb run --detach --json`")
    wait.add_argument("--directory", type=Path)
    wait.add_argument("--timeout", type=float, metavar="SECONDS")
    wait.set_defaults(handler=wait_for_run)

    controls = {
        "pause",
        "resume",
        "cancel",
        "steer",
        "cap",
        "edit-runtime",
        "revert-runtime",
        "reconcile",
        "confirm-price",
    }
    url_enabled = {
        "status",
        "pause",
        "resume",
        "cancel",
        "steer",
        "cap",
        "slice",
        "attach",
    }
    for name in (
        "attach",
        "board",
        "send",
        "status",
        "slice",
        "observe",
        *sorted(controls),
    ):
        operation = commands.add_parser(name, parents=[output])
        operation.add_argument(
            "run_id", type=_parse_public_run_id if name == "status" else parse_cli_run_id,
            nargs="?" if name in url_enabled else None,
            help="Run UUID printed by `hillclimb run --detach --json`",
        )
        if name == "attach":
            operation.add_argument("--headless", action="store_true")
        if name == "board":
            render = operation.add_mutually_exclusive_group()
            render.add_argument("--watch", action="store_true")
            render.add_argument("--png", type=Path)
        if name == "send":
            operation.add_argument("command")
            operation.add_argument("payload", nargs="?")
            operation.add_argument("--op-id", type=UUID)
            operation.add_argument("--expected-epoch", type=int)
        operation.add_argument("--directory", type=Path)
        if name in {"attach", "observe"}:
            operation.add_argument("--after-seq", type=int, default=0)
        if name == "resume":
            operation.add_argument("--detach", action="store_true")
            operation.add_argument("--tick-millis", type=int)
            operation.add_argument("--live", action="store_true")
        if name == "observe":
            operation.add_argument("--output", type=Path)
        if name == "slice":
            operation.add_argument("--destination", type=Path, required=True)
            operation.add_argument("--proposal", action="store_true")
            operation.add_argument("--intervention", type=Path)
            operation.add_argument("--at-seq", type=int, default=None)
        if name in url_enabled:
            operation.add_argument("--url", type=str)
            operation.add_argument("--auth-token-env", type=str)
        if name == "status":
            operation.add_argument("--gateway-url", help="Read a run snapshot from a Swarms gateway")
            operation.add_argument("--offline", action="store_true")
            operation.add_argument("--immutable-backup", action="store_true", help="Read offline from a frozen SQLite backup")
        if name in controls:
            operation.add_argument(
                "--op-id",
                type=UUID,
                help="Operation id (default: one per invocation, reused on retries). Re-send "
                "a timed-out operation's id to read its committed outcome.",
            )
            operation.add_argument("--expected-epoch", type=int)
        if name == "steer":
            operation.add_argument("direction")
        if name == "cap":
            operation.add_argument("micros", type=int)
        if name in {"edit-runtime", "revert-runtime"}:
            operation.add_argument("--expected-revision", required=True)
        if name == "edit-runtime":
            operation.add_argument("--path", required=True)
            operation.add_argument("--content-file", type=Path, required=True)
            operation.add_argument("--rationale", required=True)
        if name == "revert-runtime":
            operation.add_argument("--target-revision", required=True)
        if name in {"reconcile", "confirm-price"}:
            operation.add_argument("--proof", required=True)
        if name == "confirm-price":
            operation.add_argument("--effect-id", required=True)

    return parser
