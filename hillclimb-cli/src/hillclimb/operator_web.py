"""Localhost browser dashboard for AR projects, Temper runs and native GEPA (read-only).

`hillclimb dashboard --web` serves one self-contained HTML page (inline CSS and JS, no
external assets) and three JSON endpoints, all bound to 127.0.0.1:

- `GET /api/projects` — the `hillclimb.dashboard.v1` projection of the operator fold,
  each project carrying the runs bound to it (and each Temper run's live summary).
- `GET /api/projects/<uuid>` — one project row with its runs.
- `GET /api/runs/<uuid>` — a Temper fold or the native GEPA results and matching Glyph attempts.

Errors are JSON `{"code", "error"}` with the producer's stable code. The fold loader
and run locator are constructor arguments so tests pass fixtures directly.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import UUID

from .operator_dashboard import DashboardError, project_dashboard
from .operator_glyph import OperatorError
from .operator_projects import list_projects
from .operator_report_runtime import TEMPER_TRANSITIONS
from .operator_web_gepa import GEPA_RUN_SCHEMA
from .operator_web_runs import RunViewError, RunViewErrorCode, project_temper_run

__all__ = [
    "DashboardServer",
    "DashboardSources",
    "WebDashboardError",
    "dashboard_html",
    "project_runs_document",
    "projects_document",
]

LOOPBACK_HOST = "127.0.0.1"
_PROJECTS_SCHEMA = "hillclimb.dashboard.projects.v1"

FoldLoader = Callable[[], Mapping[str, Any]]
RunLocator = Callable[[UUID, Path | None], Path]
NativeRunReader = Callable[[UUID, Path, Mapping[str, Any]], dict[str, Any]]


class WebDashboardError(Exception):
    """A typed refusal from a dashboard route."""

    def __init__(self, code: str, message: str, status: HTTPStatus) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True, slots=True)
class DashboardSources:
    """Where the dashboard reads from: the operator fold and run directories."""

    load_fold: FoldLoader
    locate_run: RunLocator
    read_native_run: NativeRunReader | None = None


def _run_view(
    run_id: UUID, recorded: Path | None, fold: Mapping[str, Any], sources: DashboardSources
) -> dict[str, Any]:
    directory = sources.locate_run(run_id, recorded)
    if (
        sources.read_native_run is not None
        and not (directory / TEMPER_TRANSITIONS).is_file()
        and (directory / "ledger.sqlite").is_file()
    ):
        return sources.read_native_run(run_id, directory, fold)
    return project_temper_run(run_id, directory)


def _run_summary(
    run_id: str, directory: Path | None, fold: Mapping[str, Any], sources: DashboardSources
) -> dict[str, Any]:
    row: dict[str, Any] = {"run_id": run_id, "directory": str(directory) if directory else None}
    try:
        view = _run_view(UUID(run_id), directory, fold, sources)
    except ValueError:
        return {**row, "path": "invalid", "error": {"code": "invalid_run_id"}}
    except RunViewError as error:
        path = "native" if error.code is RunViewErrorCode.NOT_TEMPER_RUN else "unavailable"
        return {**row, "path": path, "error": {"code": error.code.value, "message": str(error)}}
    if view["schema"] == GEPA_RUN_SCHEMA:
        return {
            **row,
            "directory": view["directory"],
            "path": "gepa",
            "phase": view["status"],
            "finished": view["finished"],
            "rollouts_completed": view["rollouts_completed"],
        }
    best = max(
        (c["val_score"] for c in view["champions"] if isinstance(c.get("val_score"), (int, float))),
        default=None,
    )
    return {
        **row,
        "directory": view["directory"],
        "path": "temper",
        "phase": view["machine"].get("phase"),
        "finished": view["finished"],
        "lane_counts": view["lane_counts"],
        "champions": len(view["champions"]),
        "best_score": best,
        "critic_verdicts": len(view["critic_verdicts"]),
        "replies_applied": len(view["replies_applied"]),
        "paused": view["paused"],
    }


def _run_directories(fold: Mapping[str, Any]) -> dict[str, Path | None]:
    """Each bound run's recorded directory from its `project_run` record (`None` = default home)."""
    directories: dict[str, Path | None] = {}
    for event in fold.get("extensions", ()):
        if event.get("kind") == "hillclimb:project_run":
            raw = event.get("body", {}).get("run_directory")
            directories[str(event.get("run_id"))] = Path(raw) if isinstance(raw, str) else None
    return directories


def project_runs_document(fold: Mapping[str, Any], sources: DashboardSources) -> dict[str, list[dict[str, Any]]]:
    """Runs bound to each project, keyed by project ID, with a summary per run."""
    directories = _run_directories(fold)
    return {
        project["project_id"]: [
            _run_summary(run_id, directories.get(run_id), fold, sources)
            for run_id in project["run_ids"]
        ]
        for project in list_projects(dict(fold))
    }


def projects_document(sources: DashboardSources) -> dict[str, Any]:
    try:
        fold = sources.load_fold()
        dashboard = project_dashboard(fold)
        runs = project_runs_document(fold, sources)
    except (DashboardError, OperatorError) as error:
        raise WebDashboardError(error.code, str(error), HTTPStatus.SERVICE_UNAVAILABLE) from error
    except (KeyError, TypeError) as error:
        raise WebDashboardError("invalid_fold", f"Invalid operator fold: {error}", HTTPStatus.SERVICE_UNAVAILABLE) from error
    return {
        "schema": _PROJECTS_SCHEMA,
        "watermark": dashboard["watermark"],
        "recording_run_id": fold.get("run_id"),
        "projects": [
            {**row, "runs": runs.get(row["project_id"], [])} for row in dashboard["projects"]
        ],
    }


def _uuid(raw: str, field: str) -> UUID:
    try:
        return UUID(raw)
    except ValueError as error:
        raise WebDashboardError(f"invalid_{field}", f"{field} must be a UUID", HTTPStatus.BAD_REQUEST) from error


def _route(path: str, sources: DashboardSources) -> dict[str, Any]:
    parts = [part for part in path.split("?", 1)[0].split("/") if part]
    if parts == ["api", "projects"]:
        return projects_document(sources)
    if len(parts) == 3 and parts[:2] == ["api", "projects"]:
        project_id = str(_uuid(parts[2], "project_id"))
        document = projects_document(sources)
        for project in document["projects"]:
            if project["project_id"] == project_id:
                return {"schema": _PROJECTS_SCHEMA, "watermark": document["watermark"], "project": project}
        raise WebDashboardError("project_not_found", f"Unknown project {project_id}", HTTPStatus.NOT_FOUND)
    if len(parts) == 3 and parts[:2] == ["api", "runs"]:
        run_id = _uuid(parts[2], "run_id")
        try:
            fold = sources.load_fold()
            recorded = _run_directories(fold).get(str(run_id))
        except (DashboardError, OperatorError, AttributeError, TypeError):
            recorded, fold = None, {}  # an unreadable fold still leaves the default run home
        try:
            return _run_view(run_id, recorded, fold, sources)
        except RunViewError as error:
            status = (
                HTTPStatus.NOT_FOUND
                if error.code in (
                    RunViewErrorCode.RUN_NOT_FOUND,
                    RunViewErrorCode.NOT_TEMPER_RUN,
                    RunViewErrorCode.UNSUPPORTED_NATIVE_ALGORITHM,
                )
                else HTTPStatus.SERVICE_UNAVAILABLE
            )
            raise WebDashboardError(error.code.value, str(error), status) from error
    raise WebDashboardError("route_not_found", f"No dashboard route {path}", HTTPStatus.NOT_FOUND)


class _Handler(BaseHTTPRequestHandler):
    server: _DashboardHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'",
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
        if self.path.split("?", 1)[0] in ("/", "/index.html"):
            self._send(HTTPStatus.OK, dashboard_html().encode("utf-8"), "text/html; charset=utf-8")
            return
        try:
            payload: dict[str, Any] = _route(self.path, self.server.sources)
            status = HTTPStatus.OK
        except WebDashboardError as error:
            payload, status = {"code": error.code, "error": str(error)}, error.status
        body = json.dumps(payload, allow_nan=False, default=str).encode("utf-8")
        self._send(status, body, "application/json")


class _DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, sources: DashboardSources) -> None:
        super().__init__((LOOPBACK_HOST, port), _Handler)
        self.sources = sources


class DashboardServer:
    """A loopback-only dashboard server; use as a context manager or call `serve_forever`."""

    def __init__(self, sources: DashboardSources, *, port: int = 0) -> None:
        self._httpd = _DashboardHTTPServer(port, sources)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> DashboardServer:
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="hillclimb-dashboard", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5)
        self._httpd.server_close()

    def __enter__(self) -> DashboardServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


def dashboard_html() -> str:
    return _HTML


# Every value from the API is inserted with textContent, never as markup.
_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Hillclimb dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light dark;--fg:#1d1f21;--muted:#6b7075;--bg:#fafafa;--card:#fff;--line:#e2e4e7;
--ok:#1f7a45;--warn:#a05a00;--bad:#b3261e;--accent:#2f5fb3}
@media (prefers-color-scheme:dark){:root{--fg:#e6e7e9;--muted:#9aa0a6;--bg:#141517;--card:#1c1e21;--line:#2c2f33}}
body{margin:0;font:14px/1.45 system-ui,-apple-system,sans-serif;color:var(--fg);background:var(--bg)}
header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline}
header h1{font-size:16px;margin:0}main{display:grid;grid-template-columns:320px 1fr;min-height:calc(100vh - 48px)}
nav{border-right:1px solid var(--line);padding:12px;overflow:auto}section{padding:16px 20px;overflow:auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin-bottom:10px}
.muted{color:var(--muted)}.run{cursor:pointer;padding:6px 8px;border-radius:4px}.run:hover,.run.sel{background:var(--line)}
button.run{display:block;width:100%;text-align:left;color:inherit;font:inherit;background:none;border:0}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
th{font-weight:600;color:var(--muted)}.pill{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid currentColor;font-size:12px}
.active{color:var(--accent)}.settled{color:var(--ok)}.failed,.reject{color:var(--bad)}.abandoned,.paused{color:var(--warn)}.accept{color:var(--ok)}
.counters{display:flex;gap:18px;flex-wrap:wrap}.counters div b{display:block;font-size:18px}h2{font-size:14px;margin:18px 0 6px}
.err{color:var(--bad)}
</style></head><body>
<header><h1>Hillclimb</h1><span class="muted" id="watermark"></span><span class="err" id="status"></span></header>
<main><nav id="projects"><p class="muted">Loading projects…</p></nav><section id="run"><p class="muted">Select a run.</p></section></main>
<script>
"use strict";
const $=(t,a={},...kids)=>{const e=document.createElement(t);for(const[k,v]of Object.entries(a))k==="text"?e.textContent=v:e.setAttribute(k,v);for(const c of kids)if(c!=null)e.append(c);return e;};
const fmt=v=>v===null||v===undefined?"unknown":typeof v==="number"?(Number.isInteger(v)?String(v):v.toFixed(4)):typeof v==="object"?JSON.stringify(v):String(v);
let selected=new URLSearchParams(location.search).get("run");
async function getJSON(url){const r=await fetch(url,{cache:"no-store"});const b=await r.json();if(!r.ok)throw new Error(`${b.code}: ${b.error}`);return b;}
function table(cols,rows){const t=$("table");t.append($("tr",{},...cols.map(c=>$("th",{text:c[0]}))));
 for(const r of rows)t.append($("tr",{},...cols.map(c=>{const v=c[1](r);return v instanceof Node?$("td",{},v):$("td",{text:fmt(v)});})));
 return rows.length?t:$("p",{class:"muted",text:"None recorded."});}
function pill(text,cls){return $("span",{class:"pill "+(cls||text),text:text});}
function chooseRun(runId){selected=runId;const url=new URL(location.href);url.searchParams.set("run",runId);history.replaceState(null,"",url);loadRun();loadProjects();}
function runButton(runId){const el=$("button",{type:"button",class:"run"+(runId===selected?" sel":""),"data-run":runId});
 el.addEventListener("click",()=>chooseRun(runId));return el;}
async function loadProjects(){
 const nav=document.getElementById("projects");
 try{const d=await getJSON("/api/projects");document.getElementById("watermark").textContent=`fold watermark ${d.watermark}`;
  nav.replaceChildren();if(!d.projects.length)nav.append($("p",{class:"muted",text:"No AR projects."}));
  if(d.recording_run_id&&!d.projects.some(p=>p.runs.some(r=>r.run_id===d.recording_run_id))){
   const el=runButton(d.recording_run_id);el.append("Recorded run ",$("code",{text:d.recording_run_id.slice(0,8)}));nav.append(el);}
  for(const p of d.projects){const c=$("div",{class:"card"});
   c.append($("div",{},$("b",{text:p.name})," ",pill(p.status)));
   c.append($("div",{class:"muted",text:`best ${fmt(p.best_result&&p.best_result.score)} · unread reports ${p.unread_reports}`}));
   for(const m of p.meters)c.append($("div",{class:"muted",text:`${m.meter} ${fmt(m.value)} / ${fmt(m.limit)} ${m.unit} (${m.source})`}));
   for(const r of p.runs){const available=r.path==="temper"||r.path==="gepa";
    const el=available?runButton(r.run_id):$("div",{class:"run","data-run":r.run_id});
    el.append($("code",{text:r.run_id.slice(0,8)})," ",pill(available?(r.paused?"paused":(r.phase||"unknown")):r.path,r.paused?"paused":""));
    if(r.path==="temper")el.append($("div",{class:"muted",text:`lanes ${r.lane_counts.active}/${r.lane_counts.settled}/${r.lane_counts.failed} · champions ${r.champions} · best ${fmt(r.best_score)}`}));
    if(r.path==="gepa")el.append($("span",{class:"muted",text:` GEPA · ${r.rollouts_completed} rollouts`}));
    c.append(el);}
   nav.append(c);}
  document.getElementById("status").textContent="";}
 catch(e){document.getElementById("status").textContent=e.message;}}
function renderGepa(s,v){
 s.append($("h2",{text:`GEPA run ${v.run_id}`}),$("div",{class:"muted",text:v.directory}));
 const counters=$("div",{class:"counters card"});
 for(const[label,value]of[["status",v.status],["rollouts",v.rollouts_completed],["cap (USD)",v.cap_micros/1e6],["charged (USD)",v.cost.charged_micros/1e6],["reserved (USD)",v.cost.reserved_micros/1e6],["in doubt (USD)",v.cost.in_doubt_micros/1e6],["unknown costs",v.cost.unknown_cost_ops],["held-out score",v.held_out_score]])
  counters.append($("div",{},$("b",{text:fmt(value)}),$("span",{class:"muted",text:label})));
 s.append(counters,$("h2",{text:"Glyph trials"}));
 if(v.glyph.status!=="observed")s.append($("p",{class:"muted",text:v.glyph.status==="different_run"?"Recording belongs to a different run.":"Glyph evidence unavailable."}));
 if(v.glyph.watermark!==null)s.append($("p",{class:"muted",text:`Glyph watermark ${v.glyph.watermark}`}));
 if(v.glyph.trial_count>v.glyph.trials.length)s.append($("p",{class:"muted",text:`${v.glyph.trials.length} of ${v.glyph.trial_count} trials`}));
 s.append(table([["effect",r=>r.effect_id],["attempt",r=>r.attempt_id],["task",r=>r.task],["split",r=>r.split],["status",r=>r.termination],["score",r=>r.score]],v.glyph.trials));
}
async function loadRun(){if(!selected)return;const s=document.getElementById("run"),runId=selected;
 try{const v=await getJSON("/api/runs/"+encodeURIComponent(runId));if(runId!==selected)return;s.replaceChildren();
  if(v.algorithm==="gepa"){renderGepa(s,v);return;}const m=v.machine;
  s.append($("h2",{text:`Run ${v.run_id}`}),$("div",{class:"muted",text:v.directory}));
  if(v.paused)s.append($("p",{class:"paused",text:`Paused: ${v.paused.reason}${v.paused.budget?" (spend budget reached)":""}`}));
  const ctr=$("div",{class:"counters card"});
  for(const[k,val]of[["phase",m.phase],["seq",m.seq],["active",m.active_lanes],["dispatched",m.dispatched],["settled",m.settled],["transitions",m.transitions],["stop",m.stop_reason],["machine",m.definition_family]])ctr.append($("div",{},$("b",{text:fmt(val)}),$("span",{class:"muted",text:k})));
  s.append(ctr);
  s.append($("h2",{text:"Lanes"}),table([["slot",r=>r.slot_index],["lane",r=>r.lane_id],["step",r=>r.step],["state",r=>pill(r.state)],["tag",r=>r.tag],["score",r=>r.score],["promoted",r=>r.promoted?"yes":""],["error",r=>r.error&&r.error.error]],v.lanes));
  s.append($("h2",{text:"Champion history"}),table([["seq",r=>r.seq],["time",r=>r.timestamp_utc],["step",r=>r.step],["slot",r=>r.slot_tag],["policy",r=>r.policy_id],["score",r=>r.val_score]],v.champions));
  s.append($("h2",{text:"Critic verdicts"}),table([["seq",r=>r.seq],["step",r=>r.step],["policy",r=>r.policy_id],["score",r=>r.val_score],["verdict",r=>pill(r.verdict||"unknown")],["reason",r=>r.reason],["reviewer",r=>r.reviewer],["detail",r=>r.detail]],v.critic_verdicts));
  s.append($("h2",{text:"Applied replies"}),table([["seq",r=>r.seq],["time",r=>r.timestamp_utc],["step",r=>r.step],["report",r=>r.report_id],["operation",r=>r.operation_id]],v.replies_applied));
  s.append($("h2",{text:"Pauses"}),table([["seq",r=>r.seq],["time",r=>r.timestamp_utc],["action",r=>pill(r.action,r.action==="paused"?"paused":"settled")],["reason",r=>r.reason],["detail",r=>r.detail]],v.operator_pauses));
  const torn=v.torn_lines.transitions+v.torn_lines.events;if(torn)s.append($("p",{class:"muted",text:`${torn} torn journal line(s) skipped.`}));}
 catch(e){if(runId===selected)s.replaceChildren($("p",{class:"err",text:e.message}));}}
loadProjects();loadRun();setInterval(()=>{loadProjects();loadRun();},5000);
</script></body></html>
"""
