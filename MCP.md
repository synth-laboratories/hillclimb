# Hillclimb Dual-Profile MCP Guide (`hillclimb mcp`)

`hillclimb mcp` is a zero-external-dependency stdio JSON-RPC 2.0 Model Context Protocol server (`2024-11-05`, `2025-03-26`, `2025-06-18`) operating in **two strict authority profiles**:

1. **Outer Operator Profile (`hillclimb mcp`)** — **18 bounded tools** (**12 `run_*`** operator tools, **2 evidence** tools `read_research_log` and `compare_runs`, the read-only **`harbor_list`** discovery tool, + **3 `session_*`** opt-in live TUI attach tools) for external coding agents (Claude Code, Codex, Antigravity, Cursor, Zed) launching, monitoring, steering, forking, and harvesting runs.
2. **Inner Agent-Slot Profile (`hillclimb mcp --agent-slot <token>`)** — Capability-attenuated (`slot_scope ⊆ ResolvedRunPlan`) MCP server for swarm workers inside isolated sandboxes, projecting `<= 1.5 KiB` Startup Briefs, `swarm://*` resources, capability-gated `swarm_*` tools, and **Skills Over MCP** (`topology/*` + `caller/*`).

For a plain terminal connected to a Swarms gateway, use [the gateway tool helper](#call-gateway-tools-from-a-terminal).

---

## 1. Outer Operator Profile: 18 tools

```json
{
  "mcpServers": {
    "hillclimb": {
      "command": "hillclimb",
      "args": ["mcp"]
    }
  }
}
```

| Tool | Purpose |
| --- | --- |
| `run_capabilities` | Inspect supported engines, topologies, targets, schemas (`synth.run.request.v2`), and daemon capabilities. |
| `run_launch` | Validate (`dry_run: true` → `hc.plan`) or launch a `RunRequest` v2 (`request` / `request_path`), campaign, or attach to `url`. **Never silently injects `synthetic=true`.** GEPA is the supported default. AR-single/AR-swarm (`autoresearch`, `autoresearch-swarms`) are experimental and require `"experimental": true`; without it the call fails with `experimental_opt_in_required`. There is no efficacy or uplift claim for AR. Release admission refuses unshipped algorithms with `algorithm_not_shipped`, AR wave topologies with `topology_not_temper_backed`, and unapproved providers with `provider_not_approved`. A legacy `config` call with explicit `algorithm: "mipro"` returns `invalid_request` during argument parsing. Refusals return `structuredContent` with a typed `code` and a `next_action`. |
| `run_get` | Read `RunSnapshot` (`state`, `objectives`, `guidance_coverage`, `charge`, `labels_revision`, `limits_revision`). |
| `run_list` | List tracked runs with optional `state` filter. |
| `run_wait` | Wait up to `timeout_seconds` (`<= 50s`) for `terminal` or `paused` state. |
| `run_control` | Idempotent `pause`, `resume`, `cancel`, `update_limits`, `update_labels` (refuses `hillclimb.*` smuggling), `steer_proposer`, `inject_candidate`, `algo_command`. |
| `run_fork` | Fork a checkpoint slice at the current barrier or `at_seq` with optional `intervention`. |
| `run_messages` | Paginate run messages/questions or send operator `guidance` / `directive` / `reply` (`operation_id` idempotent). |
| `run_events` | Cursor-paginated durable event reader (`evt_*` wire IDs, `<= 200` items). |
| `run_failures` | Split-fenced failure diagnostics (`train` / `validation` only; `final_test` / `heldout` sealed). |
| `run_result` | Settled `RunReceipt` (`synth.run.receipt.v2`), champion digest, validation/held-out scores, and fail-closed `MeasuredU64` spend (`null` when unmeasured). |
| `run_output_read` | List run output artifacts (`cursor`/`limit` pages) or read one `offset`/`limit_bytes` page (`<= 256 KiB`) pinned to the file's size and SHA-256 `revision`; continue with `next_offset`. |
| `read_research_log` | Read one `cursor` page (`limit <= 200` log lines) of a local run's research log. Each entry carries an exact `ref` (`run_…/research_log.jsonl#L<line>`), failure flag, and `score_state` (`unknown` when unmeasured); the page carries `evidence_revision`. |
| `compare_runs` | Compare 2 to 6 local runs. Unknown measurements stay `null` and are listed in `unknown_fields`; differing algorithms, metrics, or directions appear in `context_differences`, and differing metrics or directions suppress score leaders. |
| `harbor_list` | Read-only. List Harbor tasks and datasets under a local `root` with task, environment, and evaluator digests (`hillclimb.harbor-catalog.v1`, same as `hillclimb harbor list --json`); usable as `[target.pins]`. Refusals keep their codes (`harbor_root_missing`, `harbor_task_toml_invalid`). |
| `session_list` | Discover live opt-in attachable Hillclimb TUI sessions. |
| `session_read_transcript` | Read cursor-paginated transcript entries from a live opt-in TUI session. |
| `session_submit_prompt` | Submit an attributed prompt into a live opt-in TUI session's shared prompt queue. |

Evidence reads refuse other runs with a typed `structuredContent.code` and `next_action`:
`run_out_of_scope` (a server started with `--run-id` reads only that run),
`run_directory_mismatch` (`directory` belongs to another run),
`cross_run_output_refused` (an `output_id` listed for another run),
`output_unavailable` (a known output not written yet), `output_not_found`,
`run_evidence_unavailable`, and `invalid_cursor`.

Subscribable resources (`hillclimb://runs/{run_id}/status` and `hillclimb://runs/{run_id}/events`) push live `notifications/progress`, `notifications/message`, and `notifications/resources/updated` frames.


For a native run, request `run_result` with `{"run_id":"…","projection":"hillclimb.cli.results.v1"}`
to read the same result receipt as `hillclimb results --json`. Local operator MCP reads the run
ledger after daemon shutdown. Gateway MCP calls the registered run's
`GET /v1/runs/{run_id}/result?projection=hillclimb.cli.results.v1`. The gateway returns HTTP 503
when the native receipt is unavailable. MCP returns the same typed error in `structuredContent`
and sets `isError`. Omitting `projection` requests the standard Synth run result.

### Observe runs on a Swarms gateway

Run `hillclimb mcp --gateway-url http://127.0.0.1:8787` against
`hillclimb serve`. For a non-loopback gateway, add
`--auth-token-env YOUR_TOKEN_VARIABLE`. Configure one MCP connection per
gateway so run IDs and credentials stay scoped to their source.

This connection exposes read tools for run listing, status, snapshots, events,
results, and outputs. Pass the gateway's `run_…` ID to `run_snapshot` to read objective
measurements, worker allocation, evaluation progress, and sandbox records at one
cursor when the gateway supports snapshots. A gateway without that route may
return a polling observation with `snapshot_seq: null` and per-resource
availability in `observation.resources`. Polling reads may reflect different
instants. If a transient status failure is recovered from the closed result,
`observation.resources.run` is `"closed_result"`. Pass an event page's
`next_cursor` to `run_events` for the next page.
Use `run_outputs` to list artifacts. Pass a run ID and an output ID to
`run_output` to read text or JSON pinned to its stored revision and digest.
The public checkpoint's policy and report IDs also appear in its handoff
event and summary metadata.
The gateway supplies the documents and may return an HTTP error for a route
its deployment does not support.

---

### Preflight a Cloud launch from the TUI agent

Call the TUI agent's `launch_run` with `target: "cloud"`, a Cloud profile and
message, and `preflight: true`. The tool returns the admission report and
keeps the current run selected. Use the same budget, wall time, and inputs
when launching. Each entry in `input_files` pins a finalized Cloud file by
`file_id`, `revision_id`, and `digest_sha256`. A task-specific profile also
takes its published `research_task` identifier.
For a rollout-scored objective, set `objective_metric` with `name`, `direction`
(`maximize` or `minimize`), and a decimal string `target` such as `"0.05"`.
The preflight uses the same metric declaration as a launch.
`inspect_run` returns Cloud gateway readings under `objective_metric_states`.
Each reading can include the winning rollout, policy digest, score receipt,
and the gateway's target progress. A cached reading is marked as such.

### Build and open a live panel from the TUI agent

Set `HILLCLIMB_PANEL_STREAM_URL` and the operator token or private token
file before starting the TUI. The live TUI operator exposes these tools
through its existing MCP connection. Native Rex panes require
`HILLCLIMB_PANEL_STREAM_TOKEN_FILE` so the new process can read its credential.

| Tool | Purpose |
| --- | --- |
| `list_panel_streams` | Discover the available streams and versioned event catalog. |
| `watch_run_stream` | Start or inspect a publisher for a source-qualified run in the configured fleet. The TUI owns this watcher until exit. |
| `preview_stream_panel` | Validate the definition, render a draft, and return its digest and source cursor. |
| `commit_stream_panel` | Commit a preview using the same definition, digest, and expected revision. |
| `open_stream_panel` | Open an existing definition in `embedded`, a `rex` split, or an external `browser`. A browser request may name a Rex client. |
| `capture_stream_panel` | Capture the embedded projection by default. Pass `surface: "rex"` for the visible terminal frame, block ID, displayed revision and cursor of a managed Rex pane. |
| `manage_stream_temper` | Install or inspect a rule and evaluate its source stream. Requires `HILLCLIMB_PANEL_TEMPER_DB`. |

Read `temper-panel-visuals` with `read_skill` for panel layout and evidence
guidance. For a persistent Temper worker, use `hillclimb stream temper-follow`
and configure the same `HILLCLIMB_PANEL_TEMPER_INBOX` on the intended TUI
recipient. Keep the inbox local to that recipient and scoped to its runs.
The inbox records accepted intents and deduplicates retries. The TUI dispatches
these intents once while idle. Agent execution has its own lifecycle.
See the [stream CLI guide](CLI.md#5-live-stream-panels).

## 2. Inner Agent-Slot Profile (`--agent-slot <token>`) & Skills Over MCP

*"Runtime Enforces the Walls; MCP Projects the Map."*

Each scheduled `AgentSlot` receives a compact **`<= 1.5 KiB` Startup Brief** (containing only `{skill_id, description}` index entries for skills matching `slot.role`) plus an HMAC-signed `hcslot1.*` token passed to `hillclimb mcp --agent-slot <token>`.

### Skills Over MCP (`topology/*` & `caller/*`)
- **Topology-Declared Skills (`topology/*`):** Declared in Python via `SwarmTopology.declare_skills()` (`topology/board-hygiene`, `topology/synthesizer`, `topology/verifier`, `topology/monitor`, `topology/fork-author`) with role scoping (`roles=("synthesizer",)`).
- **Caller-Uploaded Skills (`caller/*`):** Supplied via `RunRequest.affordances.skills` (`paths` in SDK/CLI/TOML or CAS-verified `bundles` / `POST /v1/skills` over HTTP). Validated at admission for strict YAML frontmatter (`name`, `description`, `roles`), symlink/traversal safety, `heldout` split-fencing, and non-shadowing (`caller/*` cannot overwrite `topology/*` unless `execution_override.allow_topology_skill_override = true`).
- **Three Synchronized MCP Access Paths:**
  1. **MCP Prompts (`prompts/list`, `prompts/get`):** `skill:{namespace}:{name}` returning `SKILL.md` + bundled file links.
  2. **MCP Resources (`resources/list`, `resources/read`):** `swarm://skills/catalog`, `swarm://skills/{namespace}/{name}/SKILL.md`, and `swarm://skills/{namespace}/{name}/files/{rel_path}`.
  3. **Bounded Tool (`swarm_skill_read`):** `swarm_skill_read(skill_id="caller/lean4-tactics", path="SKILL.md")` (records `skills_read` into `RunReceipt`).
- **Deny-by-Default Skill Scripts:** When `affordances.skills.allow_scripts = false` (default), `scripts/*` are blocked over MCP and never mounted. Only when **both** `allow_scripts = true` and `allow_shell_in_sandbox = true` are `scripts/*` mounted `0500` inside the isolated worker sandbox workspace.

### Inner `swarm://*` Resources & Capability-Gated `swarm_*` Tools
- **Resources:** `swarm://contract/{objectives,constraints}`, `swarm://run/{budget,preferences,messages}`, `swarm://lineage/champion`, role-gated `swarm://lineage/contenders` (`@synthesizer` / `@coordinator` only), and SQLite-backed `swarm://board/{hypotheses,findings,dead-ends,claims}`.
- **Tools:** `swarm_check_candidate` (`$0` dry-run mask/format check), `swarm_evaluate_train` (`heldout` sealed), `swarm_skill_read`, `swarm_inspect_failures`, `swarm_claim_work`, `swarm_post_finding`, `swarm_record_dead_end`, plus capability-gated `swarm_context_{list,read,search}` (omitted unless `affordances.context.files` is non-empty) and `swarm_ask_question` (omitted in `autonomous` mode or when `questions_remaining == 0`; triggers `$0` sandbox release on `pause_on_question`).

---

## 3. Outer Subscribable Resources, Research Log & Skill Prompts

### Resource URI Templates (`resources/templates/list`, `resources/read`, `resources/subscribe`)
- `hillclimb://skills/{skill_name}` — Agent skill Markdown (`research-log`, `hillclimb`, `autoresearch`, `autoresearch-swarms`) exposed directly over MCP context (`resources/list` always advertises them).
- `hillclimb://runs/{run_id}/status` — Live campaign status JSON.
- `hillclimb://runs/{run_id}/events` — Latest 50 formatted campaign events.
- `hillclimb://runs/{run_id}/research-log` — Live append-only Research Log Tree (`RESEARCH_LOG.md` rendered from `research_log.jsonl`).
- `hillclimb://runs/{run_id}/research-log.jsonl` — Raw hash-chained `hillclimb.research_log.v2` JSONL node stream.
- `hillclimb://runs/{run_id}/knowledge-brief` — Split-fenced distilled `OBS`/`DEAD`/`TAKE` knowledge brief (zero sealed leakage).
- `hillclimb://runs/{run_id}/research-log-verify` — Mechanical integrity & DAG/fork/hash-chain verification JSON report.

### Operator Skill Prompts (`prompts/list`, `prompts/get`) & `initialize.instructions`
- `initialize` returns an `instructions` field orienting connected agents to the Research Log Tree skill and run resources.
- `hillclimb_research_log_skill` (`run_id` optional): injects the Research Log Tree skill Markdown (and, when `run_id` is supplied, that run's live tree) straight into the agent's context.
- `hillclimb_operator_skill` (`mode`: `hillclimb` | `autoresearch` | `autoresearch-swarms`): injects the corresponding operator skill Markdown.

## 4. Run Log Protocol (`hillclimb.run-log.v1`) & TUI Log Search

Every algorithm run keeps its logs as plain files at fixed paths under its run directory;
`hillclimb.autoresearch.run_logs` is the single reader that normalizes them.

| Stream | File (relative to the run directory) |
| --- | --- |
| `runner/events` | `events.jsonl` |
| `agent/<slot>` | `work/<slot>/<provider>_trial/agent/codex.txt` (mirrored live from the sandbox) |
| `verifier/<slot>/stdout` · `/error` · `/events` | `work/<slot>/<provider>_trial/verifier/{test_stdout.txt,error.txt,research_events.jsonl}` |
| `emit/<name>` | `logs/<name>.jsonl` written by any algorithm through `RunLogEmitter` |

Records carry `stream`, `source`, `slot`, `line` (1-based; also the resume cursor), `kind`
(`event|command|message|reasoning|tool_call|file_change|error|usage|text`), bounded `text`,
and optional `status`/`timestamp`/`data` (`exit_code`, `command`, `tool`, token counts).
Agent items that started but have not completed are reported with `status: in_progress`.

- HTTP: `GET /v1/runs/{run_id}/logs?q=&regex=&streams=&slot=&kinds=&limit=&snippet_chars=&cursor=&tail=`
  and `GET /v1/runs/{run_id}/logs/streams`.
- TUI agent MCP tools: `search_run_logs`, `list_run_log_streams` (HTTP for served runs, direct
  file reads for local run directories). Pass `next_cursor` back to read only new records.

## 5. TUI Agent Layout Tools (`get_layout`, `set_layout`, `hide_panel`, `show_panel`)

The Pi TUI (`hillclimb tui --piautoresearch`) has four sized regions and four strips the embedded agent controls live:

| Region | What it is | `visibility` | Size | `tab` |
| --- | --- | --- | --- | --- |
| `top` | run ledger (run header + experiment table), upper left | `shown` · `minimized` (4 rows) · `hidden` | `rows` or `percent` of height | — |
| `chat` | operator conversation, lower left | `shown` · `minimized` (composer only) | — | — |
| `right` | tabbed side panel | `shown` · `minimized` (28 cols) · `hidden` | `cols` or `percent` of width | `overview` `workers` `log_tree` `events` `outputs` `boxes` `runs` `fleet` |
| `right_bottom` | second pane under `right` | `shown` · `hidden` | `rows` or `percent` of height | same as `right` minus `runs` and `fleet` |
| `header` | status bar at the very top (run id, state, spend, connection) | `shown` · `hidden` | — | — |
| `boxes_strip` | Temper Boxes list at the bottom of the right column | `shown` · `hidden` | — | — |
| `activity` | agent activity line above the composer | `shown` · `hidden` | — | — |
| `footer` | bottom status line (model, tok/s, token totals) | `shown` · `hidden` | — | — |

- `hide_panel(region)` / `show_panel(region, tab?)` open or close any one panel by name; aliases
  such as `top_right`, `bottom_right`, `ledger`, `temper_boxes`, `status_bar` resolve. Panel requests
  are handled only by the agent calling these tools (no slash commands or text matching).
- Adding a panel: register it in `REGION_PANELS` / `STRIP_PANELS` (`tui/layout_state.py`) and gate its
  container on `pi_layout.strip_shown(name)`; tool schemas, validation and `get_layout.panels` follow.

- `set_layout` applies `reset` → `preset` → region overrides in one call, validates the whole spec
  before changing anything, clamps sizes to the terminal, and returns the resulting layout
  (the same document `get_layout` returns, also under `get_client_state.layout`).
- Presets: `balanced` (default), `focus_chat`, `focus_ledger`, `focus_right`, `chat_only`, `dashboard`
  (ledger + right panel split with Boxes below).
- Examples: minimize the top panel `{"top": {"visibility": "minimized"}}`; Boxes under Overview
  `{"right": {"tab": "overview"}, "right_bottom": {"tab": "boxes"}}`; back to default `{"reset": true}`.
- Keyboard still works on the same state: `ctrl+b` toggles `right`, `x`/`ctrl+x` expands the
  ledger (and restores a minimized one), `1-6` switch the `right` tab; dragging a divider resizes and restores a minimized region.

## AR projects dashboard and feed

Start the local stdio operator profile with `hillclimb mcp --operator-tools`.
To read a recording, use `hillclimb mcp --glyph-stream /path/to/session.ndjson`.
The server binds the Glyph source at launch.

- `hillclimb_dashboard` takes no arguments. It returns one row per project,
  including activity, champion evidence, unread count, and meter readings by
  unit, period, reset window, and source.
- `hillclimb_feed` accepts the optional Boolean `decisions_only`. It returns
  evidence-backed reports across projects with pending decisions first.

Both tools are read-only. Missing readings and forecasts remain null. Forecast
times are estimates from timed observations in the same meter series.

The read-only profile also exposes `hillclimb_project_list` and
`hillclimb_project_show` for project metadata. Local stdio clients may
start `hillclimb mcp --operator-write` to grant the session owner access
to `hillclimb_project_new`, `hillclimb_project_archive`,
`hillclimb_feed_reply`, and `hillclimb_feed_dispatch`, as well as local
project configuration in project readback. The write profile requires the
live local journal. Gateway MCP, agent-slot MCP, and MCP replay of a Glyph
recording retain their existing restrictions.

Project creation accepts `name`, optional `project_id`, and optional
inline `config_toml`. A feed reply accepts `report_id`, `text`, and optional
`operation_id`. Keep the same project or operation ID when retrying a
mutation with an uncertain acknowledgment. Operator failures include
`structuredContent.code`, `structuredContent.exit_code`, and `isError`.
`structuredContent.operator_error` carries the shared versioned error
document and its next action.

### Temper Fleet

Call `create_temper_box` with `template: "fleet_rows"` to create a panel
covering the connected fleet. The default includes active and completed runs.
Omit `run_id` and use `params.columns` to choose and order the fields listed
by `list_temper_box_templates`. For example, `["run", "state", "wall_progress",
"spend_progress", "score", "freshness"]` shows the two limits alongside each
run’s state and score. Set `params.selection` to `"active"` or `"completed"` to filter.

Open the view with `/panel fleet`. To open it and hide the top ledger in
one call, use `set_layout` with
`{"top":{"visibility":"hidden"},"right":{"visibility":"shown","tab":"fleet"}}`.
Use `list_temper_boxes` with `scope: "fleet"` to read the panel revision.
Apply edits, pause, resume, or delete with `manage_temper_box` and that
`expected_revision`. Definition edits apply in the running TUI.

In dev mode, use `reload_temper_panel` over MCP with no arguments or enter
`/panel reload` in the TUI. Both load the bundled Fleet renderer from disk
and refresh the columns returned by `list_temper_box_templates`. The MCP
tool returns the new column list and follows the current tool permission mode.
A failed load keeps the previous renderer. Use the `models` column for names
observed in worker slots or token usage records.

### Launch runs on a Swarms gateway

Start the gateway MCP client with `--operator-write` to enable `run_launch`.
Pass the RunRequest v2 object as `request` and a stable `idempotency_key`.
Repeat the same request and key after an uncertain response. Set `dry_run` to
submit preflight without dispatching. Gateway launch still applies the server's
authentication and admission policy. Remote launch requires HTTPS.

A fresh MCP process can call `run_get` with the returned public run ID and
`run_result` with `projection: "hillclimb.cli.results.v1"`. The native
projection binds the public ID to the registered producer run ID and includes
Temper's committed attempt, verdict, and settlement evidence. Attempts come in
pages of at most 100 (`summary.attempt_page_limit`) out of
`summary.attempt_count`. When `summary.attempts_truncated` is true, call
`run_result` again with `attempts_after` set to `summary.attempts_next_after`;
the gateway forwards it as `?attempts_after=` on the result route.

### Call gateway tools from a terminal

Call these tools directly from your MCP client. From a terminal, use
`hillclimb mcp --call`. It opens an initialized stdio MCP session, calls one
tool, and prints a JSON receipt. Save the whole receipt to retain the
negotiated `protocol_version`, `server_info`, and original JSON-RPC `reply`.
Read the tool payload at `reply.result.structuredContent`. Refusals keep their
original payload and return a nonzero exit status.

Set `GATEWAY_URL` and `HILLCLIMB_GATEWAY_TOKEN` to the gateway operator's URL
and scoped token. Make `launch-args.json` with the request under `request`
and a stable `idempotency_key`. The second call replays that exact request
and key. Compare the two public run IDs. The third call opens a fresh
process and reconnects using the original public run ID.

```sh
hillclimb mcp --gateway-url "$GATEWAY_URL" --auth-token-env HILLCLIMB_GATEWAY_TOKEN \
  --operator-write --call run_launch --arguments launch-args.json > launch-receipt.json
hillclimb mcp --gateway-url "$GATEWAY_URL" --auth-token-env HILLCLIMB_GATEWAY_TOKEN \
  --operator-write --call run_launch --arguments launch-args.json > replay-receipt.json

python3 -c 'import json; r = json.load(open("launch-receipt.json")); print(json.dumps({"run_id": r["reply"]["result"]["structuredContent"]["run_id"]}))' | \
  hillclimb mcp --gateway-url "$GATEWAY_URL" --auth-token-env HILLCLIMB_GATEWAY_TOKEN \
    --call run_get --arguments - > run-receipt.json
```

Use `--operator-write` only for an intended launch. A transport interruption
on a write, including Ctrl-C, can leave admission in doubt. Exit status 75
indicates that the launch outcome is uncertain. Retry the same request and
key to reconcile before using a new key. Use a new key for an adapted request. When
changing only the seed, preserve the objective, limits, and target.

| What to read | Tool arguments | Response fields |
| --- | --- | --- |
| Current run and reconnect identity | `run_get` with `run_id` | `run_id` and `metadata.hillclimb_run_id` give the public ID and producer UUID. |
| Settled attempt and rejection | `run_result` with `run_id` and `projection: "hillclimb.cli.results.v1"` | Find `summary.attempts` with `verdict.status == "rejected"`. Read `id`, `candidate_id` and `settlement.id`. The top-level `run_id` in this projection is the producer UUID. |
| Research-log citation | `read_research_log` with `run_id`, `include_failures: true` | Use the chosen `entries[].ref` with the whole-file `evidence_revision.sha256`. The entry may carry `rejection_reason`. The log does not bind that text to an attempt ID, so use a reason to correlate only when it uniquely identifies both records. |
| Comparison | `compare_runs` with `run_ids` | Read `runs`, `contexts`, `context_differences`, `score_comparable` and `leaders`. Compare scores only when the objective and direction agree. |

Save the launch and replay receipts under distinct names. Record the settled score and
the cited research-log line with its revision before launching an adapted run. This keeps
the evidence readable if the next launch is refused or the terminal session ends.
