"""Headless project wiki commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from uuid import UUID

from ..operator_glyph import OperatorError
from ..operator_transport import perform_operator_operation

__all__ = ["register_wiki"]


def _read_input(file: Path) -> str:
    try:
        if file == Path("-"):
            content = sys.stdin.read(65537)
        else:
            with file.open(encoding="utf-8") as stream:
                content = stream.read(65537)
    except (OSError, UnicodeError) as error:
        raise OperatorError(
            "wiki_input_invalid", "Could not read wiki input as UTF-8."
        ) from error
    if len(content.encode()) > 65536:
        raise OperatorError("wiki_input_invalid", "Wiki input must fit in 64 KiB.")
    return content


def _execute(args: argparse.Namespace) -> int:
    fields = {"project_id": str(args.project_id)}
    if args.wiki_action in {"show", "put", "import"}:
        fields["page"] = args.page
    if args.wiki_action == "search":
        fields["query"] = args.query
    elif args.wiki_action == "put":
        if args.claims == Path("-") and args.file == Path("-"):
            raise OperatorError(
                "wiki_input_invalid", "Use stdin for only one wiki input."
            )
        try:
            claims = (
                json.loads(_read_input(args.claims)) if args.claims is not None else []
            )
        except ValueError as error:
            raise OperatorError(
                "wiki_input_invalid", "Claims must be valid JSON."
            ) from error
        fields.update(
            markdown=_read_input(args.file),
            citations=args.cite,
            category=args.category,
            claims=claims,
        )
    elif args.wiki_action == "import":
        fields.update(
            source_project=str(args.source_project), source_page=args.source_page
        )
    result = perform_operator_operation(
        f"wiki_{args.wiki_action}", fields, owner_access=True
    )
    if not args.json and args.wiki_action == "show":
        page = result["page"]
        print(page["markdown"])
        for citation in page["citations"]:
            print(f"[glyph:{citation}]")
    else:
        print(json.dumps(result, allow_nan=False))
    return 0


def register_wiki(
    commands: argparse._SubParsersAction, output: argparse.ArgumentParser
) -> None:
    wiki = commands.add_parser(
        "wiki", parents=[output], help="Read and maintain AR project Markdown"
    )
    wiki.set_defaults(handler=_execute)
    actions = wiki.add_subparsers(dest="wiki_action", required=True)
    for action in ("show", "search", "put", "import", "maintain"):
        command = actions.add_parser(action, parents=[output])
        command.add_argument("project_id", type=UUID)
        if action in ("show", "put", "import"):
            command.add_argument("page")
        if action == "search":
            command.add_argument("query", nargs="?", default="")
        elif action == "put":
            command.add_argument(
                "--file", type=Path, required=True, help="Markdown file, or - for stdin"
            )
            command.add_argument(
                "--cite",
                action="append",
                required=True,
                help="event:UUID, record:UUID, run:UUID, or report:UUID",
            )
            command.add_argument(
                "--category",
                default="finding",
                choices=("finding", "dead_end", "environment", "preference"),
            )
            command.add_argument(
                "--claims", type=Path, help="JSON array of structured claims"
            )
        elif action == "import":
            command.add_argument("--source-project", type=UUID, required=True)
            command.add_argument("--source-page", required=True)
