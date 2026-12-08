"""Local inference provider status and ChatGPT plan access."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import provider_auth
from .client import HillclimbError


DEVKIT_REPO = "https://github.com/openai/sign-in-with-chatgpt-devkit.git"
DEVKIT_COMMIT = "0a36fefeb913055c8c7a1a29b63d82b96b2e841a"
ELECTRON_VERSION = "42.11.18"
DEFAULT_DEVKIT = Path.home() / "Library/Application Support/Hillclimb/siwc-devkit"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    providers = parser.add_subparsers(dest="inference_provider", required=True)
    provider_auth.add_arguments(providers)
    inventory = providers.add_parser("providers", help="Print provider status as JSON")
    inventory.add_argument("--json", action="store_true", help="Emit the versioned provider inventory")
    inventory.add_argument("--check-quota", action="store_true", help="Read Codex subscription quota")
    catalog = providers.add_parser("catalog", help="Read the provider's current model listing")
    catalog.add_argument("provider", choices=tuple(provider_auth.PROVIDERS))
    catalog.add_argument("--env-file", type=Path, help="Read keys from this dotenv file first")
    catalog.add_argument("--json", action="store_true")
    turn = providers.add_parser("respond", help="Run a text turn through an ordered provider fleet")
    turn.add_argument("--route", action="append", required=True, metavar="PROVIDER:MODEL")
    turn.add_argument("--timeout-seconds", type=float, default=120)
    turn.add_argument("--json", action="store_true")
    turn.add_argument(
        "--metered-fallback", action="store_true",
        help="Let an unavailable subscription route fall back to a metered route",
    )
    server = providers.add_parser("serve", help="Serve provider status on a local Unix socket")
    server.add_argument("--socket", type=Path, help="Socket in a private directory")
    for command in (inventory, server):
        command.add_argument("--env-file", type=Path, help="Read keys from this dotenv file first")
        command.add_argument("--devkit", type=Path, help="Override the ChatGPT DevKit checkout")
    for route, cli in (("chatgpt", "Codex"), ("claude", "Claude Code"), ("gemini", "the Antigravity CLI (agy)")):
        subscription = providers.add_parser(
            f"{route}-subscription", help=f"Run a text role with {cli}",
        )
        turn = subscription.add_subparsers(dest="inference_command", required=True).add_parser(
            "respond", help="Read a prompt from stdin",
        )
        turn.add_argument("--model", required=True)
        turn.add_argument("--timeout-seconds", type=float, default=120)
        turn.add_argument("--json", action="store_true")
    chatgpt = providers.add_parser("chatgpt", help="Use a ChatGPT plan on this Mac")
    chatgpt.add_argument(
        "--devkit", type=Path, default=os.environ.get("HILLCLIMB_CHATGPT_DEVKIT", DEFAULT_DEVKIT),
        help="built OpenAI Sign in with ChatGPT DevKit checkout",
    )
    commands = chatgpt.add_subparsers(dest="inference_command", required=True)
    commands.add_parser("setup", help="Install the pinned OpenAI DevKit and Electron")
    login = commands.add_parser("login", help="Connect in the browser using macOS Keychain")
    login.add_argument("--reconsent", action="store_true", help="Request plan usage consent again")
    commands.add_parser("status", help="Show the local connection")
    commands.add_parser("models", help="List model slugs for the connected account")
    commands.add_parser("logout", help="Disconnect the local account")
    respond = commands.add_parser("respond", help="Run a text prompt supplied on stdin")
    respond.add_argument("model", help="slug from the models command")
    respond.add_argument("--json", action="store_true", help="Read input and instructions as JSON")
    respond.add_argument("--stream", action="store_true", help="Write text as it arrives")


def provider_status(
    *, project: Path | None = None, env_file: Path | None = None, devkit: Path | None = None,
    check_quota: bool = False,
) -> dict:
    """Return local provider state without exposing credentials or account metadata."""
    if devkit is None:
        devkit = Path(os.environ.get("HILLCLIMB_CHATGPT_DEVKIT", DEFAULT_DEVKIT))
    devkit = devkit.expanduser().resolve()
    statuses = []
    for name, provider in provider_auth.PROVIDERS.items():
        try:
            configured = provider_auth.resolve_key(
                provider.variable, project=project, env_file=env_file,
            ) is not None
            if not configured and name == "openai_compat":
                configured = bool(
                    os.getenv("OPENAI_COMPAT_BASE_URL", "").strip()
                    or os.getenv("OLLAMA_HOST", "").strip()
                )
            state = "configured" if configured else "not_configured"
        except (OSError, ValueError):
            configured = None
            state = "unavailable"
        statuses.append({
            "id": name, "auth": "api_key", "logged_in": configured,
            "ready": configured, "state": state,
        })
    codex = _codex_subscription_status()
    state, logged_in, ready = _chatgpt_status(devkit, codex)
    statuses.append({
        "id": "chatgpt", "auth": "oauth", "logged_in": logged_in,
        "ready": ready, "state": state,
    })
    project = Path.cwd() if project is None else project
    routes = _subscription_routes(codex, project)
    if check_quota and codex[1] is True:
        _add_codex_quota(routes[0], project)
    return {
        "schema_version": "hillclimb.providers.v1",
        "providers": statuses,
        "subscription_routes": routes,
    }


def _add_codex_quota(route: dict, project: Path) -> None:
    import asyncio
    from dataclasses import asdict

    from .codex_quota import read_codex_quota
    from .subscription import SubscriptionError

    try:
        quota = asyncio.run(read_codex_quota(project=project))
    except SubscriptionError as error:
        route["quota_state"] = error.code
        return
    route["plan"] = quota.plan
    route["quota_state"] = "observed" if quota.windows else "unknown"
    route["quota_windows"] = [asdict(window) for window in quota.windows]
    if quota.windows:
        limiting = max(quota.windows, key=lambda window: window.used_percent)
        route["quota_remaining"] = 100 - limiting.used_percent
        route["quota_resets_at"] = limiting.resets_at


def _subscription_routes(codex: tuple[str, bool | None, bool | None], project: Path) -> list[dict]:
    from .subscription_options import read_subscription_options
    from .agy_usage import AgyState, SignIn
    from .subscription_vendors import agy_status, claude_status

    options = read_subscription_options(project)
    capabilities = [
        ("chatgpt-subscription", "codex", (*codex, None), "codex login",
         "https://openai.com/index/unlocking-the-codex-harness/"),
        ("claude-subscription", "claude", claude_status(options), "claude auth login",
         "https://code.claude.com/docs/en/legal-and-compliance"),
    ]
    rows = [{
        "id": name, "cli": cli, "installed": shutil.which(cli) is not None,
        "state": status, "logged_in": login, "ready": available, "plan": plan,
        "status_cause": None, "quota_remaining": None, "quota_resets_at": None, "terms_url": terms,
        "terms_checked_on": "2026-12-05", "login_command": setup,
    } for name, cli, (status, login, available, plan), setup, terms in capabilities]
    # Gemini runs only through the signed-in Antigravity CLI; `agy usage` reports quota.
    agy = agy_status()
    rows.append({
        "id": "gemini-subscription", "cli": "agy", "installed": agy.state is not AgyState.NOT_INSTALLED,
        "state": agy.state.value, "logged_in": agy.sign_in.to_wire(), "ready": agy.readiness.to_wire(),
        "plan": "agy" if agy.sign_in is SignIn.SIGNED_IN else None,
        "status_cause": agy.detail,
        "quota_remaining": agy.quota_remaining, "quota_resets_at": agy.quota_resets_at,
        "terms_url": None, "terms_checked_on": "2026-12-07",
        "login_command": "agy (sign in with Google when prompted)",
    })
    return rows


def _codex_subscription_status() -> tuple[str, bool | None, bool | None]:
    """Let Codex distinguish a subscription login from an API-key session."""
    try:
        result = subprocess.run(
            ["codex", "login", "status"], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=5, env=_chatgpt_environment(),
        )
    except FileNotFoundError:
        return "not_installed", False, False
    except (OSError, subprocess.SubprocessError):
        return "unavailable", None, None
    lines = {line.strip().casefold() for line in ((result.stdout or "") + "\n" + (result.stderr or "")).splitlines()}
    if result.returncode == 0 and "logged in using chatgpt" in lines:
        return "signed_in_unprobed", True, None
    if "not logged in" in lines or any(line.startswith("logged in using an api key") for line in lines):
        return "subscription_not_signed_in", False, False
    return "unavailable", None, None


def _chatgpt_status(devkit: Path, codex: tuple[str, bool | None, bool | None]) -> tuple[str, bool | None, bool | None]:
    if sys.platform != "darwin":
        return codex
    try:
        command = _chatgpt_command(devkit, "status")
    except HillclimbError:
        return codex
    try:
        result = subprocess.run(
            command, env=_chatgpt_environment(), stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=5, check=True,
        )
        status = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return "unavailable", None, None
    if not isinstance(status, dict):
        return "unavailable", None, None
    state = status.get("status")
    if state == "connected":
        if status.get("error"):
            return "unavailable", None, None
        if status.get("chatgpt_plan") is True:
            return "connected", True, True
        return "consent_required", True, False
    if state in ("disconnected", "reauth_required", "connecting"):
        return state, False, False
    return "unavailable", None, None


def execute(arguments: argparse.Namespace) -> None:
    if arguments.inference_provider == "respond":
        import asyncio
        from .provider_fleet import ProviderRoute, respond

        routes = []
        for selector in arguments.route:
            provider, separator, model = selector.partition(":")
            if not separator:
                raise ValueError("An inference route must be formatted PROVIDER:MODEL")
            routes.append(ProviderRoute(provider, model))
        receipt = asyncio.run(respond(
            routes, sys.stdin.read(262145), timeout_seconds=arguments.timeout_seconds,
            work_dir=Path.cwd(), metered_fallback=arguments.metered_fallback,
        ))
        print(json.dumps(receipt) if arguments.json else receipt["text"])
        return
    if arguments.inference_provider in ("chatgpt-subscription", "claude-subscription", "gemini-subscription"):
        import asyncio
        from .provider_policy import require_approved
        from .subscription import respond

        require_approved(arguments.inference_provider, site="inference subscription respond")

        receipt = asyncio.run(respond(sys.stdin.read(262145), model=arguments.model,
                                      timeout_seconds=arguments.timeout_seconds, work_dir=Path.cwd(),
                                      provider=arguments.inference_provider))
        print(json.dumps(receipt) if arguments.json else receipt["text"])
        return
    if arguments.inference_provider == "catalog":
        from .provider_catalog import read_catalog

        print(json.dumps(read_catalog(
            arguments.provider, project=Path.cwd(), env_file=arguments.env_file,
        ), indent=2))
        return
    if arguments.inference_provider in ("providers", "serve"):
        project = Path.cwd()

        def read_status() -> dict:
            return provider_status(
                project=project, env_file=arguments.env_file, devkit=arguments.devkit,
                check_quota=getattr(arguments, "check_quota", False),
            )

        if arguments.inference_provider == "providers":
            print(json.dumps(read_status(), indent=2))
        else:
            from .provider_status_server import serve_provider_status

            serve_provider_status(read_status, arguments.socket)
        return
    if arguments.inference_provider in provider_auth.PROVIDERS:
        provider_auth.execute(arguments)
        return
    if arguments.inference_command == "login":
        from .cli.interaction import InputRequired, can_prompt

        if not can_prompt(arguments):
            raise InputRequired("inference", "desktop_login_required",
                                "Use the pre-provisioned chatgpt-subscription provider for headless runs.")
    if sys.platform != "darwin":
        raise HillclimbError("ChatGPT sign-in requires macOS Keychain")
    devkit = arguments.devkit.expanduser().resolve()
    runtime = devkit / ".hillclimb-electron/node_modules/electron"
    electron = runtime / "dist/Electron.app/Contents/MacOS/Electron"
    if arguments.inference_command == "setup":
        _setup(devkit, runtime, electron)
        return
    command = _chatgpt_command(devkit, arguments.inference_command)
    if arguments.inference_command == "login" and arguments.reconsent:
        command.append("--reconsent")
    if arguments.inference_command == "respond":
        command.append(arguments.model)
        if arguments.json:
            command.append("--json")
        if arguments.stream:
            command.append("--stream")
    status = subprocess.run(command, env=_chatgpt_environment(), check=False).returncode
    if status:
        raise SystemExit(status)


def _chatgpt_command(devkit: Path, action: str) -> list[str]:
    electron = devkit / ".hillclimb-electron/node_modules/electron/dist/Electron.app/Contents/MacOS/Electron"
    if not electron.is_file() or not (devkit / "packages/local/dist/index.js").is_file():
        raise HillclimbError("first run hillclimb inference chatgpt setup")
    return [str(electron), str(Path(__file__).with_name("chatgpt_host.cjs")), str(devkit), action]


def _chatgpt_environment() -> dict[str, str]:
    environment = os.environ.copy()
    strip_vars = [
        "ELECTRON_RUN_AS_NODE", "NODE_OPTIONS", "NODE_PATH", "OPENAI_LOG", "OPENAI_CUSTOM_HEADERS",
        "OPENAI_API_KEY", "CODEX_API_KEY",
    ]
    for provider in provider_auth.PROVIDERS.values():
        strip_vars.append(provider.variable)
        strip_vars.extend(provider.fallback_variables)
    for name in strip_vars:
        environment.pop(name, None)
    return environment


def _setup(devkit: Path, runtime: Path, electron: Path) -> None:
    if not devkit.exists():
        devkit.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", DEVKIT_REPO, str(devkit)], check=True)
        subprocess.run(["git", "checkout", "--detach", DEVKIT_COMMIT], cwd=devkit, check=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=devkit, text=True
    ).splitlines()
    if revision != [str(devkit), DEVKIT_COMMIT]:
        raise HillclimbError("choose an empty setup location or the pinned DevKit checkout")
    subprocess.run(
        ["npm", "ci", "-w", "@siwc/local", "--include-workspace-root", "--ignore-scripts"],
        cwd=devkit, check=True,
    )
    subprocess.run(["npm", "run", "build", "-w", "@siwc/local"], cwd=devkit, check=True)
    # The compiler needs its optional native binary. The runtime uses built-in fetch.
    subprocess.run(
        ["npm", "ci", "-w", "@siwc/local", "--omit=dev", "--omit=optional", "--ignore-scripts"],
        cwd=devkit, check=True,
    )
    runtime_project = runtime.parent.parent
    runtime_project.mkdir(exist_ok=True)
    subprocess.run(
        ["npm", "install", "--prefix", str(runtime_project), "--no-save",
         "--ignore-scripts", f"electron@{ELECTRON_VERSION}"],
        check=True,
    )
    subprocess.run(["node", str(runtime / "install.js")], cwd=runtime, check=True)
    if not electron.is_file():
        raise HillclimbError("Electron setup did not install its macOS executable")
    print(f"ChatGPT DevKit ready at {devkit}")
