"""User-facing command line for the standalone stream service and its clients."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .configuration import (
    STREAM_TOKEN_ENV,
    STREAM_TOKEN_FILE_ENV,
    STREAM_URL_ENV,
    StreamConnection,
)

__all__ = ["add_arguments", "execute"]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="stream_operation", required=True)
    server = commands.add_parser("serve", help="Run the headless panel stream service")
    server.add_argument("--database", type=Path, required=True)
    server.add_argument(
        "--sources", type=Path, help="Versioned TOML with pinned gateway runs"
    )
    server.add_argument(
        "--maximum-journal-mib",
        type=int,
        help="Maximum durable journal size in MiB (default 256)",
    )
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8766)
    server.add_argument("--token-env", default=STREAM_TOKEN_ENV)
    server.add_argument(
        "--producer-token-env", action="append", default=[], metavar="ID=ENV"
    )

    def client_command(name: str, description: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=description)
        command.add_argument("--url", help=f"Service URL, or set {STREAM_URL_ENV}")
        token_source = command.add_mutually_exclusive_group()
        token_source.add_argument("--token-env")
        token_source.add_argument(
            "--token-file",
            type=Path,
            help=f"Private token file, or set {STREAM_TOKEN_FILE_ENV}",
        )
        return command

    client_command("list", "Discover streams and schemas")
    register = client_command("register", "Assign a stream to its producer")
    register.add_argument("--stream", required=True)
    register.add_argument("--producer", required=True)
    publish = client_command("publish", "Publish JSON Lines from stdin")
    publish.add_argument("--stream", required=True)
    publish.add_argument("--producer", required=True)
    gateway = client_command("publish-run", "Publish a gateway run's observations")
    gateway.add_argument("--gateway", required=True)
    gateway.add_argument("--gateway-token-env")
    gateway.add_argument(
        "--origin", choices=("local_ar", "self_hosted", "cloud_swarms"), required=True
    )
    gateway.add_argument("--run-id", required=True)
    gateway.add_argument("--stream", required=True)
    gateway.add_argument("--producer", required=True)
    gateway.add_argument("--follow", action="store_true")
    gateway.add_argument(
        "--include-artifact-content",
        action="store_true",
        help="Read verified inline candidate artifacts when available",
    )

    snapshot = client_command("snapshot", "Read a bounded snapshot")
    snapshot.add_argument("--stream", action="append", default=[])
    follow = client_command("follow", "Follow a stream from a durable cursor")
    follow.add_argument("--stream", action="append", default=[])
    follow.add_argument("--after", type=int, default=0)

    for name in ("preview", "commit"):
        edit = client_command(
            name, f"{name.capitalize()} a declarative panel definition"
        )
        edit.add_argument("panel_id")
        edit.add_argument("definition", type=Path)
        edit.add_argument("--expected-revision", type=int, required=True)
        if name == "commit":
            edit.add_argument(
                "--digest", required=True, help="Definition digest from preview"
            )

    terminal = client_command("view", "Open a terminal panel or capture one frame")
    terminal.add_argument("panel_id")
    terminal.add_argument("--once", action="store_true")

    browser = client_command(
        "browser", "Open a live panel in a local browser or from Rex"
    )
    browser.add_argument("panel_id")
    browser.add_argument(
        "--destination", choices=("browser", "rex", "url"), default="browser"
    )
    browser.add_argument("--rex-client")
    browser.add_argument("--port", type=int, default=0)

    export = client_command("export-html", "Export a panel snapshot as HTML")
    export.add_argument("panel_id")
    export.add_argument("output", type=Path)

    install = commands.add_parser(
        "temper-install", help="Create or edit a stream Temper rule"
    )
    install.add_argument("--database", type=Path, required=True)
    install.add_argument("definition", type=Path)
    install.add_argument("--expected-revision", type=int, default=0)
    status = commands.add_parser(
        "temper-status", help="Read persisted stream Temper receipts"
    )
    status.add_argument("--database", type=Path, required=True)
    status.add_argument("--box-id")
    inbox = commands.add_parser(
        "temper-inbox", help="Read the durable Temper effect inbox"
    )
    inbox.add_argument("--inbox", type=Path, required=True)
    for name in ("temper-step", "temper-follow"):
        step = client_command(name, "Evaluate persisted stream Temper rules")
        step.add_argument("--database", type=Path, required=True)
        step.add_argument("--box-id")
        step.add_argument(
            "--inbox",
            type=Path,
            help="Commit wake or notification intents to this inbox",
        )
        if name == "temper-follow":
            step.add_argument("--interval", type=float, default=1.0)


def _write(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False), flush=True)


def _operator_token(environment: str) -> str:
    return StreamConnection("", environment).token()


def _connection(arguments: argparse.Namespace) -> StreamConnection:
    url = arguments.url or os.environ.get(STREAM_URL_ENV)
    if not url:
        raise ValueError(f"Pass --url or set {STREAM_URL_ENV}.")
    path = arguments.token_file
    if (
        path is None
        and arguments.token_env is None
        and (configured := os.environ.get(STREAM_TOKEN_FILE_ENV))
    ):
        path = Path(configured).expanduser()
    return StreamConnection(url, arguments.token_env or STREAM_TOKEN_ENV, path)


def _definition(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        raw = file.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError(f"Definition exceeds 256 KiB: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        from .contracts import StreamError

        raise StreamError(
            "invalid_definition", f"Definition must be a JSON object: {path}"
        )
    return value


def _serve(arguments: argparse.Namespace) -> None:
    from .service import create_server
    from .sources import load_sources, serve_with_sources
    from .store import DEFAULT_MAXIMUM_JOURNAL_BYTES

    maximum_journal_bytes = DEFAULT_MAXIMUM_JOURNAL_BYTES
    if arguments.maximum_journal_mib is not None:
        if arguments.maximum_journal_mib < 1:
            raise ValueError("--maximum-journal-mib must be positive.")
        maximum_journal_bytes = arguments.maximum_journal_mib * 1024 * 1024
    runs = load_sources(arguments.sources) if arguments.sources is not None else ()
    producer_tokens: dict[str, str] = {}
    for binding in arguments.producer_token_env:
        producer, separator, environment = binding.partition("=")
        if (
            not separator
            or not producer
            or not environment
            or producer in producer_tokens
        ):
            raise ValueError("Producer token bindings must be unique ID=ENV entries.")
        producer_tokens[producer] = _operator_token(environment)
    with create_server(
        arguments.database,
        arguments.host,
        arguments.port,
        _operator_token(arguments.token_env),
        producer_tokens=producer_tokens,
        maximum_journal_bytes=maximum_journal_bytes,
    ) as server:
        host, port = server.server_address[:2]
        if arguments.sources is None:
            _write({"host": host, "port": port})
            server.serve_forever()
        else:
            serve_with_sources(server, runs, arguments.token_env, ready=_write)


def execute(arguments: argparse.Namespace) -> int:
    operation = arguments.stream_operation
    if operation == "serve":
        _serve(arguments)
        return 0
    if operation == "temper-install":
        from .temper import StreamTemper
        from .temper_operator import rule_from_document

        rule = rule_from_document(_definition(arguments.definition))
        _write(
            StreamTemper(arguments.database).install(
                rule, expected_revision=arguments.expected_revision
            )
        )
        return 0
    if operation == "temper-status":
        from .temper import StreamTemper

        _write(StreamTemper(arguments.database).status(arguments.box_id))
        return 0
    if operation == "temper-inbox":
        from .temper_inbox import EffectInbox

        _write({"effects": EffectInbox(arguments.inbox).pending()})
        return 0

    from .client import PanelStreamClient

    connection = _connection(arguments)
    token = connection.token()
    if operation == "view":
        from .terminal import run_terminal_panel

        return run_terminal_panel(
            connection.url, arguments.panel_id, token=token, once=arguments.once
        )

    with PanelStreamClient(connection.url, token, timeout=5.0) as client:
        if operation == "list":
            _write({**client.list_streams(), "catalog": client.catalog()})
        elif operation == "register":
            _write(client.register(arguments.stream, arguments.producer))
        elif operation == "publish":
            from .publishers import publish_jsonl

            _write(
                {
                    "published": publish_jsonl(
                        client,
                        sys.stdin.buffer,
                        stream_id=arguments.stream,
                        producer_id=arguments.producer,
                        on_receipt=_write,
                    )
                }
            )
        elif operation == "publish-run":
            from ..tui_model import RunOrigin
            from ..tui_synth_v1 import SynthV1Endpoint, SynthV1RunSource
            from .publishers import publish_run

            gateway_token = (
                _operator_token(arguments.gateway_token_env)
                if arguments.gateway_token_env
                else None
            )
            endpoint = SynthV1Endpoint(
                arguments.gateway, RunOrigin(arguments.origin), gateway_token
            )
            source = SynthV1RunSource(endpoint, arguments.run_id)
            try:
                _write(
                    {
                        "published": publish_run(
                            client,
                            source,
                            stream_id=arguments.stream,
                            producer_id=arguments.producer,
                            follow=arguments.follow,
                            include_artifact_content=arguments.include_artifact_content,
                        )
                    }
                )
            finally:
                source.close()
        elif operation == "snapshot":
            _write(client.snapshot(tuple(arguments.stream)))
        elif operation == "follow":
            for page in client.follow(tuple(arguments.stream), after=arguments.after):
                _write(page)
        elif operation == "preview":
            from .terminal import preview_terminal_panel

            _write(
                preview_terminal_panel(
                    client,
                    arguments.panel_id,
                    _definition(arguments.definition),
                    expected_revision=arguments.expected_revision,
                )
            )
        elif operation == "commit":
            _write(
                client.put_panel(
                    arguments.panel_id,
                    _definition(arguments.definition),
                    expected_revision=arguments.expected_revision,
                    definition_digest=arguments.digest,
                )
            )
        elif operation == "browser":
            from .browser import serve_browser

            serve_browser(
                client,
                arguments.panel_id,
                destination=arguments.destination,
                rex_client=arguments.rex_client,
                port=arguments.port,
            )
        elif operation == "export-html":
            from .browser import export_browser

            export_browser(client, arguments.panel_id, arguments.output)
        elif operation in {"temper-step", "temper-follow"}:
            from .temper import StreamTemper
            from .temper_inbox import EffectInbox

            temper = StreamTemper(arguments.database)
            inbox = (
                EffectInbox(arguments.inbox) if arguments.inbox is not None else None
            )
            delivery = (
                {"deliver": inbox.accept, "lookup_effect": inbox.contains}
                if inbox is not None
                else {}
            )
            if operation == "temper-step":
                _write(temper.step(client, arguments.box_id, **delivery))
            else:
                if not 0.1 <= arguments.interval <= 60:
                    raise ValueError(
                        "Temper interval must be between 0.1 and 60 seconds."
                    )
                while True:
                    _write(temper.step(client, arguments.box_id, **delivery))
                    time.sleep(arguments.interval)
        else:
            raise ValueError(f"Unknown stream operation: {operation}")
    return 0
