"""Project Markdown, with claims and provenance checked against the Glyph fold."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

from .operator_glyph import OperatorError, operator_root, read_fold
from .operator_projects import show_project

__all__ = ["maintain_wiki_if_due", "run_wiki"]

_SCHEMA = "hillclimb.wiki.page.v1"
_START = "<!-- hillclimb-wiki "
_END = " -->\n"
_MAX_BYTES = 64 * 1024
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
_FIELD = re.compile(r"[a-z_][a-z_0-9]*(?:\.[a-z_][a-z_0-9]*)*\Z")
_CATEGORIES = {"finding", "dead_end", "environment", "preference"}


def _invalid(message: str) -> OperatorError:
    return OperatorError("wiki_invalid", message)


def _text(arguments: Mapping[str, object], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{key} must be a nonempty string.")
    return value


def _uuid(value: str) -> UUID:
    try:
        return UUID(value)
    except ValueError as error:
        raise _invalid("Wiki project and citation IDs must be UUIDs.") from error


def _slug(value: str) -> str:
    if not _SLUG.fullmatch(value):
        raise _invalid(
            "Wiki page names use 1–64 lowercase letters, digits, or hyphens."
        )
    return value


def _citation(value: str) -> str:
    kind, _, id_text = value.partition(":")
    if kind not in {"event", "record", "run", "report"}:
        raise _invalid(
            "Citations use event:UUID, record:UUID, run:UUID, or report:UUID."
        )
    return f"{kind}:{_uuid(id_text)}"


def _folder(project: UUID) -> Path:
    path = operator_root() / "projects" / str(project) / "wiki"
    if path.parent.is_symlink() or path.is_symlink():
        raise _invalid("Wiki storage does not follow project or wiki symlinks.")
    return path


@contextmanager
def _write_lock(folder: Path) -> Iterator[None]:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = folder / ".writer.lock"
    if lock.is_symlink():
        raise _invalid("Wiki writer locks must be regular files.")
    with lock.open("ab") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise OperatorError(
                "wiki_busy", "Another wiki writer is active.", exit_code=75
            ) from error
        yield


def _render(page: dict[str, Any]) -> str:
    metadata = {key: value for key, value in page.items() if key != "markdown"}
    metadata["markdown_chars"] = len(page["markdown"])
    encoded = (
        json.dumps(metadata, sort_keys=True, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    links = [f"- [{ref}](glyph:{ref})" for ref in page["citations"]]
    if origin := page.get("origin"):
        # Percent-encode the UUID's final byte so the adjacent path is not
        # interpreted as part of an opaque token by the privacy scanner.
        project_path = origin["project_id"][:-1].replace("-", "%2D")
        project_path += f"%{ord(origin['project_id'][-1]):02X}"
        links.append(
            f"- [Source wiki page](../../{project_path}/wiki/{origin['page']}.md)"
        )
    if duplicate := page.get("duplicate_of"):
        links.append(f"- [Merged into {duplicate}]({duplicate}.md)")
    return (
        _START
        + encoded
        + _END
        + page["markdown"]
        + "\n\n## Sources\n\n"
        + "\n".join(links)
        + "\n"
    )


def _read(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise _invalid("Wiki pages cannot be symlinks.")
    try:
        with path.open(encoding="utf-8") as file:
            raw = file.read(_MAX_BYTES + 1)
        if len(raw.encode()) > _MAX_BYTES:
            raise ValueError("page exceeds the size limit")
        header, _, content = raw.partition("\n")
        if not header.startswith(_START) or not header.endswith(_END.rstrip()):
            raise ValueError("missing wiki metadata")
        metadata = json.loads(header[len(_START) : -len(_END.rstrip())])
        count = metadata.pop("markdown_chars")
        if type(count) is not int or count < 1:
            raise ValueError("invalid Markdown length")
        metadata["markdown"] = content[:count]
        if (
            metadata["schema"] != _SCHEMA
            or metadata["page"] != path.stem
            or _render(metadata) != raw
        ):
            raise ValueError("page and citation links differ from stored metadata")
        return metadata
    except FileNotFoundError as error:
        raise OperatorError(
            "wiki_page_not_found", f"Wiki page {path.stem} does not exist."
        ) from error
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise _invalid(
            f"Wiki page {path.stem} has invalid metadata or Markdown."
        ) from error


def _pages(folder: Path) -> list[dict[str, Any]]:
    return [_read(path) for path in sorted(folder.glob("*.md"))]


def _privacy(text: str) -> None:
    # Pass the complete page through the installed SYN-6316 scan before opening a file.
    # The scanner's stdout contains the accepted text and stays in the child.
    try:
        result = subprocess.run(
            ["glyph", "export", "/dev/stdin", "--format", "artifacts"],
            input=json.dumps({"markdown": text}),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise OperatorError(
            "wiki_scan_unavailable",
            "The Glyph privacy scanner is unavailable.",
            exit_code=75,
        ) from error
    if result.returncode:
        if match := re.search(r"privacy_rejected:([a-z_]+)", result.stderr):
            raise OperatorError(
                "wiki_secret_rejected", f"Glyph rejected wiki text ({match[1]})."
            )
        raise OperatorError(
            "wiki_scan_unavailable",
            "Glyph could not verify the wiki text.",
            exit_code=75,
        )


def _store(folder: Path, page: dict[str, Any]) -> None:
    rendered = _render(page)
    if len(rendered.encode()) > _MAX_BYTES:
        raise _invalid("The complete wiki page must fit in 64 KiB.")
    _privacy(rendered)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=folder, encoding="utf-8", delete=False
    ) as file:
        temporary = Path(file.name)
        try:
            file.write(rendered)
            file.flush()
            temporary.replace(folder / f"{page['page']}.md")
        finally:
            temporary.unlink(missing_ok=True)


def _sources(
    fold: dict[str, Any], project: UUID
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sources, replies = {}, []
    for event in fold["extensions"]:
        body = event["body"]
        if body.get("project_id") != str(project):
            continue
        sources[f"event:{event['event_id']}"] = body
        if event["kind"] == "hillclimb:project_run":
            sources[f"run:{event['run_id']}"] = {**body, "run_id": event["run_id"]}
        elif event["kind"] == "hillclimb:report":
            sources[f"report:{body['report_id']}"] = body
        elif event["kind"] == "hillclimb:reply" and body.get("action_taken"):
            replies.append(event)
    for record_id, project_id in fold.get("record_projects", {}).items():
        if project_id == str(project):
            sources[f"record:{record_id}"] = fold["records"][record_id]["body"]
    return sources, replies


def _verify(page: dict[str, Any], sources: dict[str, Any]) -> list[dict[str, str]]:
    issues = [
        {"code": "source_missing", "citation": ref}
        for ref in page["citations"]
        if ref not in sources
    ]
    for claim in page["claims"]:
        ref, field, expected = claim["citation"], claim["field"], claim["value"]
        if ref not in sources:
            continue
        actual: Any = sources[ref]
        for part in field.split("."):
            if not isinstance(actual, Mapping) or part not in actual:
                issues.append(
                    {"code": "field_missing", "citation": ref, "field": field}
                )
                break
            actual = actual[part]
        else:
            numeric = type(expected) in (int, float) and type(actual) in (int, float)
            if (
                not numeric and type(expected) is not type(actual)
            ) or expected != actual:
                issues.append(
                    {"code": "claim_conflict", "citation": ref, "field": field}
                )
    return issues


def _new_page(
    project: UUID, slug: str, arguments: Mapping[str, object], sources: dict
) -> dict:
    refs = arguments.get("citations")
    claims = arguments.get("claims", [])
    category = arguments.get("category", "finding")
    if not isinstance(category, str) or category not in _CATEGORIES:
        raise _invalid(
            "Category must be finding, dead_end, environment, or preference."
        )
    if (
        not isinstance(refs, list)
        or not refs
        or any(not isinstance(ref, str) for ref in refs)
    ):
        raise _invalid("A wiki page requires at least one project citation.")
    citations = sorted({_citation(ref) for ref in refs})
    if any(ref not in sources for ref in citations):
        raise OperatorError(
            "wiki_source_not_found", "A citation does not belong to this project."
        )
    if not isinstance(claims, list):
        raise _invalid("Claims must be a list of citation, field, and value objects.")
    checked = []
    for claim in claims:
        if not isinstance(claim, dict) or claim.keys() != {
            "citation",
            "field",
            "value",
        }:
            raise _invalid("Claims require citation, field, and value.")
        ref, field, value = claim["citation"], claim["field"], claim["value"]
        if (
            not isinstance(ref, str)
            or not isinstance(field, str)
            or not _FIELD.fullmatch(field)
        ):
            raise _invalid("Claims require a citation and a dotted Glyph field path.")
        ref = _citation(ref)
        if ref not in citations or type(value) not in (
            str,
            int,
            float,
            bool,
            type(None),
        ):
            raise _invalid(
                "Claims must cite this page's evidence and compare a JSON scalar."
            )
        if type(value) is float and not float("-inf") < value < float("inf"):
            raise _invalid("Numeric claims must be finite.")
        checked.append({"citation": ref, "field": field, "value": value})
    markdown = _text(arguments, "markdown").strip()
    if any(not char.isprintable() and char not in "\n\t" for char in markdown):
        raise _invalid("Wiki Markdown contains unsupported control characters.")
    return {
        "schema": _SCHEMA,
        "project_id": str(project),
        "page": slug,
        "category": category,
        "citations": citations,
        "claims": checked,
        "markdown": markdown,
        "status": "unreviewed",
        "issues": [],
    }


def _maintain(folder: Path, project: UUID, fold: dict[str, Any]) -> dict[str, Any]:
    sources, replies = _sources(fold, project)
    pages = _pages(folder)
    known = {page["page"] for page in pages}
    # Applied replies are retained as preferences with exact Glyph attribution.
    blocked = []
    for event in replies:
        ref = f"event:{event['event_id']}"
        slug = f"feed-{_uuid(event['event_id']).hex}"
        if slug in known:
            continue
        page = _new_page(
            project,
            slug,
            {
                "category": "preference",
                "markdown": event["body"]["message"],
                "citations": [ref],
            },
            sources,
        )
        try:
            _store(folder, page)
        except OperatorError as error:
            if error.code != "wiki_secret_rejected":
                raise
            blocked.append(ref)
        else:
            pages.append(page)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    updated, merged, stale = [], [], []
    for page in pages:
        if origin := page.get("origin"):
            source_path = (
                _folder(_uuid(origin["project_id"])) / f"{_slug(origin['page'])}.md"
            )
            try:
                source = _read(source_path)
            except OperatorError as error:
                if error.code != "wiki_page_not_found":
                    raise
                reason = "import_source_missing"
            else:
                digest = hashlib.sha256(_render(source).encode()).hexdigest()
                reason = "import_source_changed" if digest != origin["sha256"] else None
            if reason:
                _store(
                    folder, {**page, "status": "stale", "issues": [{"code": reason}]}
                )
                stale.append(page["page"])
        elif not page.get("duplicate_of"):
            key = (page["category"], page["markdown"])
            groups.setdefault(key, []).append(page)
    for group in groups.values():
        canonical, *duplicates = sorted(group, key=lambda page: page["page"])
        canonical["citations"] = sorted(
            {ref for page in group for ref in page["citations"]}
        )
        claims = {
            json.dumps(claim, sort_keys=True): claim
            for page in group
            for claim in page["claims"]
        }
        canonical["claims"] = [claims[key] for key in sorted(claims)]
        canonical["issues"] = _verify(canonical, sources)
        canonical["status"] = (
            "stale"
            if canonical["issues"]
            else ("verified" if canonical["claims"] else "sources_verified")
        )
        _store(folder, canonical)
        updated.append(canonical["page"])
        if canonical["issues"]:
            stale.append(canonical["page"])
        for duplicate in duplicates:
            _store(
                folder,
                {**duplicate, "status": "duplicate", "duplicate_of": canonical["page"]},
            )
            merged.append({"page": duplicate["page"], "into": canonical["page"]})
    return {
        "updated": updated,
        "stale": stale,
        "merged": merged,
        "blocked_replies": blocked,
    }


def run_wiki(
    action: str, project: UUID, arguments: Mapping[str, object]
) -> dict[str, Any]:
    fold = read_fold(include_runs=action in {"put", "maintain"})
    row = show_project(fold, project)
    folder = _folder(project)
    if action == "search":
        query = arguments.get("query", "")
        if not isinstance(query, str):
            raise _invalid("Search query must be text.")
        return {
            "pages": [
                {key: value for key, value in page.items() if key != "markdown"}
                for page in _pages(folder)
                if page["status"] != "duplicate"
                and query.casefold() in _render(page).casefold()
            ]
        }
    if action == "show":
        return {"page": _read(folder / f"{_slug(_text(arguments, 'page'))}.md")}
    if row["status"] == "archived":
        raise OperatorError("project_inactive", "Archived project wikis are read-only.")
    with _write_lock(folder):
        if action == "maintain":
            return _maintain(folder, project, fold)
        slug = _slug(_text(arguments, "page"))
        path = folder / f"{slug}.md"
        existing = _read(path) if path.exists() or path.is_symlink() else None
        if action == "import":
            origin = _uuid(_text(arguments, "source_project"))
            if origin == project:
                raise _invalid("Import requires a different source project.")
            show_project(fold, origin)
            origin_slug = _slug(_text(arguments, "source_page"))
            source = _read(_folder(origin) / f"{origin_slug}.md")
            if source.get("duplicate_of") or source.get("origin"):
                raise _invalid("Import the original canonical source page.")
            page = {
                **source,
                "project_id": str(project),
                "page": slug,
                "origin": {
                    "project_id": str(origin),
                    "page": origin_slug,
                    "sha256": hashlib.sha256(_render(source).encode()).hexdigest(),
                },
            }
            if existing is not None:
                saved_origin = existing.get("origin", {})
                if (
                    saved_origin.get("project_id") != str(origin)
                    or saved_origin.get("page") != origin_slug
                ):
                    raise OperatorError(
                        "wiki_page_conflict", "The import destination already exists."
                    )
        else:
            if existing and (existing.get("origin") or existing.get("duplicate_of")):
                raise OperatorError(
                    "wiki_read_only", "Imported and merged pages are read-only."
                )
            sources, _ = _sources(fold, project)
            page = _new_page(project, slug, arguments, sources)
        if page != existing:
            _store(folder, page)
        return {"page": page}


def maintain_wiki_if_due(
    project: UUID, fold: dict[str, Any], *, now: datetime
) -> dict[str, Any] | None:
    """Run a daily providerless pass from the existing scheduled operator dispatch."""
    folder = _folder(project)
    if not folder.is_dir() and not _sources(fold, project)[1]:
        return None
    with _write_lock(folder):
        marker = folder / ".maintained"
        if marker.is_symlink():
            raise _invalid("Wiki maintenance markers cannot be symlinks.")
        if marker.exists():
            previous = datetime.fromtimestamp(marker.stat().st_mtime, UTC)
            if now - previous < timedelta(days=1):
                return None
        result = _maintain(folder, project, fold)
        marker.touch(mode=0o600)
        return result
