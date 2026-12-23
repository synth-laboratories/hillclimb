# Hillclimb CLI Guide (`hillclimb`)

The `hillclimb` CLI (`synth-hillclimb`) exposes the operator surface over `RunRequest` v2 (`synth.run.request.v2`), Synth Cloud auth (`login`/`whoami`), `hillclimb-daemon`, `hillclimb.autoresearch`, local `synth-v1` HTTP (`hillclimb serve`), and dual-profile MCP (`hillclimb mcp`).

> **Install:** `uv tool install 'synth-hillclimb[all]==0.3.2'`. Do **not** run `pip install hillclimb`: that is an unrelated third-party PyPI package. A source checkout (`./hillclimb` or `uv pip install -e "./hillclimb-cli[all]"`) runs the development profile, which is not the release surface: it lists unshipped algorithms and does not enforce the experimental opt-in.

> **0.3.2 algorithms:** GEPA is supported and the default. AR-single (`autoresearch`) and AR-swarm (`autoresearch-swarms`) are experimental and need `--experimental`; without it `run` fails with `experimental_opt_in_required`. They run on the pinned Temper machine, and there is no efficacy or uplift claim. AR wave topologies are refused with `topology_not_temper_backed`. Other algorithms are refused with `algorithm_not_shipped`. Routes must use an approved provider (ChatGPT via the Codex subscription, Synth, Gemini, Morph, Reflection); others are refused with `provider_not_approved`.

---

## 1. Consolidated Command Reference

| Command | Purpose |
| --- | --- |
| `hillclimb login` | Sign in to Synth via OAuth PKCE (or `--device`, `--api-key` from stdin, or `--api-key-file PATH`) and check out a scoped Hillclimb API key (`--api-base`, `--oauth-base`, `--label`, `--ttl-days`, `--no-browser`). |
| `hillclimb logout` | Remove local Synth CLI credentials. |
| `hillclimb whoami` | Show active Synth identity and verify live Synth/Inkling-2-Mini access (`--api-base`, `--check`). |
| `hillclimb auth {login,logout,status}` | Manage Synth sign-in, credential removal, and auth status (`--check`, `--api-base`). |
| `hillclimb algorithms` | List shipped optimizers with their release `status` (`supported`/`experimental`) and AR backend (`--json`). |
| `hillclimb providers` | Show local inference provider auth and endpoint status (`--env-file`, `--devkit`, `--json`). |
| `hillclimb run [request.toml]` | Validate (`--dry-run` → `hc.plan`) or launch a `RunRequest` v2, interactive container picker, or campaign (`--algorithm`, `--experimental` (required for AR-single/AR-swarm), `--project` (required for live AR), `--cost-usd-max`, `--wall-seconds-max`, `--posture`, `--question-mode`, `--execution-mode live`, `--random-seed`, `--detach`). |
| `hillclimb eval <config>` | Evaluate a baseline policy without optimization. |
| `hillclimb results <run_id> --json [--directory PATH]` | Read the committed checkpoint, including held-out score and spend, even after the daemon stops. Unmeasured scores are null. Exit 0 on read and 75 when the receipt is unavailable. |
| `hillclimb wait <run_id> [--timeout SECONDS]` | Wait for a local daemon and print its terminal status as JSON. Exits use the JSON column of the [exit-code table](#6-exit-codes-held-runs-and-operation-ids); 2 also means an invalid timeout. |
| `hillclimb daemon status\|stop RUN [--directory PATH] --json` | Inspect or gracefully stop the local process that owns RUN. `--directory` is needed only for a run kept outside the default run directory. Repeating stop on an absent socket succeeds. Stop completes after the socket is released. An unknown run ID is refused with `run_not_found`. After `daemon stop`, commands that need the live daemon, such as `attach`, `logs`, `board`, `send` and `observe`, are refused with `daemon_not_running`; use `status --offline` or `results`, or `resume RUN` to start the daemon again. |
| `hillclimb status [run_id]` | Read live or `--offline` SQLite campaign status (`--url` supported). |
| `hillclimb logs [run_id] [-f]` | Stream human-readable or `--json` durable SSE events (`--after-seq`). |
| `hillclimb attach [run_id]` | Reattach TUI or `--headless` follower to a running campaign. |
| `hillclimb tui --piautoresearch` | Open the operator chat. In Rex, agent requests or `/panel preview`, `/panel candidates`, `/panel objectives`, `/panel events`, and `/panel workers` can open named splits beside chat. Use `--rex-panels embedded` to keep the views in the current terminal. `--theme auto\|light\|dark` applies to chat and standalone panels. Auto follows the terminal appearance when the terminal reports changes or answers background queries. |
| `hillclimb tui --panel {preview,objectives,events,workers,candidates} --run-id ID` | Open a read-only run viewer in any terminal. Press `o` in Preview to toggle full Objectives. Pass the matching `--url`, `--cloud-url`, or `--runs-dir` when needed. Press `q` to close the viewer. |
| `hillclimb board <run_id>` | Render or `--watch` the Temper operator board (`--png`). |
| `hillclimb limits [run_id]` | Inspect current spend/cap or update `--cost-usd-max <usd>` live. |
| `hillclimb messages` / `reply` | List run messages (`messages`) or send live steering/reply text (`reply <run_id> <text>`). |
| `hillclimb pause` / `resume` / `cancel` / `fork` | Idempotent lifecycle controls and barrier/`--at-seq` checkpoint forking (`fork --destination <dir>`). `cancel` on a run that has already finished is refused with `run_already_finished`. |
| `hillclimb bench {list,run,results}` | Discover, run (`--smoke`, `--dry-run`), and prune declarative benchmark presets. Requires a source checkout (or `HILLCLIMB_SOURCE`). |
| `hillclimb capabilities` | Inspect daemon, algorithms, MCP tools, `--providers`, and `--containers`. |
| `hillclimb serve` / `mcp` / `init` / `skill` / `operator` | Local `synth-v1` (v1.47.0) / `v2` HTTP gateway (`serve`), dual-profile stdio MCP (`mcp` / `mcp --agent-slot <token>`), project templates (`init`, `skill install`), and ledger/runtime governance (`operator {confirm-price,reconcile,edit-runtime,revert-runtime,send}`). |

For scripted runs, provision Synth device sign-in and Codex subscription access on the runner.
Run `scripts/ci_gepa_quickstart.sh CAMPAIGN.json NEW_RECEIPT_DIRECTORY` with the platform
wheel installed. The script checks the pre-provisioned identity, launches the declared GEPA
campaign, waits up to two hours, and retains the launch, wait, and result JSON. Launch
cost and duration follow the supplied campaign. A daemon that has already exited can still
be observed through its terminal ledger checkpoint.

On a repeated launch, keep the same `--run-id`, directory, and campaign inputs. The CLI
reuses the live daemon or returns the terminal checkpoint. A concurrent launch can return
75 during startup. Conflicting inputs return 2. Native launches report `glyph_path: null`. Glyph records
are produced by `operator-glyph replay-run` from the ledger and, for AR on Temper,
`glyph_temper.ndjson` in the run directory.

Exit codes are listed in [section 6](#6-exit-codes-held-runs-and-operation-ids).

With `--json`, invalid command arguments exit 2 and write a single `hillclimb.cli.usage-error.v1` receipt to stderr. Its `error.command` field identifies the command whose help describes the accepted arguments.

### AR projects and operator views

Create an AR project with `hillclimb project new NAME --json`. Use its `project_id`
with `hillclimb run REQUEST --project PROJECT_ID`, `project show PROJECT_ID`, or
`project archive PROJECT_ID`. A caller can supply `project new --project-id UUID`
to retry creation with the same identity. Archived projects remain visible in
`project list` and refuse new runs. Dry-run planning leaves project state untouched.

Project configuration lives at `$HILLCLIMB_HOME/operator/projects/PROJECT_ID/project.toml`
under the existing Hillclimb home directory, which defaults to `~/.hillclimb`.
Copy an initial file with `project new NAME --config FILE`. Its top-level
`schema = "hillclimb.project.v1"` and `name` identify the project format and name.
Project and global spend rules use `[[budgets]]` with `meter`, `unit`, and `limit`,
plus optional `source` (default `receipt`) and `period`. Global rules live in
`$HILLCLIMB_HOME/operator/operator.toml`.

Use `hillclimb feed --json` for reports, `feed --decisions-only` for pending decisions,
and `feed reply REPORT_ID TEXT --op-id UUID --json` for a retryable steering operation.
Run `hillclimb feed dispatch --json` from an external schedule for one dispatch
pass across active and paused projects, including idle ones. `--project UUID`
restricts the pass to one project. Each project receives one digest per UTC day.
Run decisions wait for the originating native socket and reuse the persisted
steering operation ID after a restart. The JSON result lists deferred work.

Projects can configure `[autoresearch.role_models]` to draft report prose through
the reporter role in the provider fleet. Glyph keeps draft state, routing and
reported charges. Figures are generated from cited source records regardless
of draft availability.
Use `hillclimb dashboard --json` for a project snapshot, `dashboard --tui` for the
terminal panel, or `dashboard --rex` for a panel beside the current Rex pane.
`dashboard --web` serves the read-only browser dashboard on `127.0.0.1`.
Its run view supports Temper and native GEPA. GEPA shows the committed native
results, cap and accounting alongside Glyph trials from the same run. Open a
run directly with `/?run=RUN_UUID` or the JSON route `/api/runs/RUN_UUID`.
With `--web --immutable-backup`, the dashboard reads frozen native ledgers at
their recorded location or under `$HILLCLIMB_HOME/runs/RUN_UUID`.
`hillclimb mcp --operator-tools` exposes the operator views over MCP.

Project views use the packaged daemon's Glyph journal and the installed `glyph`
executable on PATH. Install the `project` extra (`synth-hillclimb[project]`,
also included in `[all]`), which provides `synth-glyph`. Add `--glyph-stream RECORDING` to read a recorded Glyph stream.
The local journal is the write authority. With `--json`, operator commands write
one versioned receipt to stdout on success and one typed receipt to stderr on
failure. Successful commands exit 0, invalid requests exit 2, interruptions exit
6, and unavailable data or unconfirmed steering exits 75. A dispatch pass can
complete with deferred work. Its receipt lists those projects and their codes
under `deferred`.

#### Project wiki

```sh
hillclimb wiki put PROJECT elapsed --file NOTES.md --cite event:GLYPH_EVENT_ID --claims CLAIMS.json --json
hillclimb wiki show PROJECT elapsed --json
hillclimb wiki search PROJECT elapsed --json
hillclimb wiki maintain PROJECT --json
hillclimb wiki import DESTINATION copied --source-project SOURCE --source-page elapsed --json
```

Pages are Markdown in the project's `wiki/` folder. Use `--file -` for stdin.
A citation uses `event:UUID`, `record:UUID`, `run:UUID` or `report:UUID` and
must belong to the project. Optional claims compare scalar values with a
dotted field in a cited record. For example, a claims file can contain
`[{"citation":"event:GLYPH_EVENT_ID","field":"value","value":4}]`.
Maintenance verifies claim values and marks contradictory or missing evidence
stale. Prose without structured claims receives citation checking.

The configured `hillclimb feed dispatch` schedule runs a daily providerless
wiki pass and reports the result under `wiki_maintenance`. The pass merges
duplicate Markdown with its combined citations, saves applied user replies as
preferences, and marks imported snapshots stale when their source changes.
Imports keep the original provenance and a link back to the source page.
Glyph's installed privacy scanner checks each complete page before it is written.

The owner-scoped gateway exposes the same operations via
`POST /v1/operator/wiki/{show,search,put,import,maintain}`. On MCP, enable
`--operator-tools` for wiki reads and `--operator-write` for mutations.

Run the providerless wiki acceptance with the installed Hillclimb interpreter
and Glyph on PATH. Set a fresh, nonexistent state directory so verification
writes only its own projects. The script also admits `HILLCLIMB_DAEMON` for
a pinned development candidate.

```sh
HILLCLIMB_HOME="$VERIFY_ROOT/operator-home" "$WHEEL_PYTHON" scripts/qualify_project_wiki.py
```

---

The Workers view shows token count, output tokens per second, cost, turns, and latest action when a
worker reports live activity. In `~/.hillclimb/synth-rex.toml`, set `fields = ["tokens", "cost"]`
under `[panels.workers]` to choose the fields and their order. Supported fields are `tokens`,
`cached`, `cost`, `tps`, `turns`, `elapsed`, `public_score`, and `action`.
The TPS value averages output tokens over the worker attempt's elapsed time,
including tool time. An empty list hides the activity rows. The setting applies to embedded and newly
opened Rex Workers panes.

### Local benchmark storage

```sh
./hillclimb bench results --usage
./hillclimb bench results --all --sort size --limit 15
./hillclimb bench results --prune --include-legacy --keep-last 5 --older-than-hours 168 --below-mb 32768
./hillclimb bench results --rm RUN_NAME --dry-run
```

Usage shows both quotas and the largest entries under the benchmark storage home.
Use `--home PATH` to audit another directory and `--json` for automation.
Quotas count blocks allocated to regular files and count hard links once across the
storage home. Symlinks, virtual environments, dependency trees, and Python bytecode
caches are excluded. Usage also shows the filesystem's available space. APFS clones
can share allocated blocks, and snapshots can retain deleted blocks, so prune
estimates can differ from the change in available space.

Prune previews list each eligible run and its estimated reclaim. Active runs and the
newest `--keep-last` inactive runs in each included bucket are protected.
`--older-than-hours` sets a minimum age. `--below-mb` selects only as many eligible runs
as needed for the managed size target, starting with the oldest. Add `--yes` to apply
after reviewing the preview. For a specific run, remove `--dry-run` from the `--rm`
command to delete it. Unclassified directories are listed under other data in `--usage`.
`results --json` preserves the native checkpoint in `summary`. The top-level `champion` is
its frozen policy. `held_out` contains the native report’s pairs, mean delta, and nullable
`paired_ci_95` (method, n, lower, upper). A missing report yields a null `held_out`. The
`cost` object carries reported spend, charges, reservations, in-doubt micros, and the
number of unknown-cost operations, preserving missing measurements as null.
`receipt_paths.ledger` and `receipt_paths.result` identify the inputs, with null for an
absent report. A report that disagrees with the checkpoint yields exit 75.

For a frozen SQLite backup, `hillclimb results RUN --directory BACKUP --immutable-backup --json`
and `hillclimb status RUN --directory BACKUP --offline --immutable-backup --json` read the
database and CAS directly on a read-only mount. Finish the SQLite backup and freeze its directory
before use. A writer lock, WAL, shared-memory file or rollback journal makes this mode refuse
the directory. Use the ordinary reader for a live ledger. For wheels predating this flag, set
`PRAGMA journal_mode=DELETE` on the completed **destination** database before closing the export.


## 2. `RunRequest` v2 Workflow (`--dry-run` & Overrides)

For native Craftax Classic GEPA, use a `workspace` target with suite
`craftax-classic-rust-policy-v1`, provider `synth`, Docker compute, and
`inkling-2-mini` as the pinned proposer model. The request binds the
Rust policy at `affordances.target.seed_policy.path` and its source at
`affordances.target.seed_policy.source`. The private
`affordances.target.tasks.native_craftax` table carries the approved
`contract`, `public_suite`, and `sealed_suite` text, along with the
`train`, `validation`, `heldout`, and `steps` counts. Keep this request
private because it contains the held-out panel.

For this target, `--dry-run` compiles the exact inputs with the installed
daemon, verifies that the active Docker daemon holds the exact pinned compiler
image (`runtime.craftax.target.image`), and returns the resolved target, route,
spend cap, and `compiler_image` (`image`, `ready: true`, `docker_daemon_id`).
It needs no inference grant and refuses with a typed preflight error
(`craftax_docker_unavailable`, `craftax_image_unavailable`, or
`craftax_image_digest_mismatch`) before any spend grant when Docker or the
pinned image is unavailable. A detached launch also needs a Shoal credential in
its process environment. The daemon reads the durable wall deadline before
admitting new work.

```sh
# AR modes are experimental: every AR example needs --experimental.
# There is no efficacy or uplift claim for AR.

# 1. Stage A $0 dry-run: validate RunRequest v2 and inspect ResolvedRunPlan JSON
hillclimb --json run benchmarks/autoresearch/requests/classic_agy_inspired.toml \
  --experimental --dry-run --cost-usd-max 4.00 --posture balanced

# 2. Launch a live AR RunRequest v2 with a wall-time override (runs attached)
hillclimb --json run benchmarks/autoresearch/requests/classic_single.toml \
  --experimental --project "$PROJECT_ID" --execution-mode live --wall-seconds-max 300

# 3. Inspect or raise live spend cap & send operator guidance
hillclimb limits "$RUN_ID" --cost-usd-max 6.50
hillclimb reply "$RUN_ID" "Prioritize low-latency caching branches"
hillclimb fork "$RUN_ID" --destination ./runs/fork-seq-10 --at-seq 10
```

---

## 3. Local HTTP Gateway (`hillclimb serve`)

```sh
hillclimb serve --host 127.0.0.1 --port 8787 --no-auth
```

- `serve` keeps its SQLite and CAS state in `~/.hillclimb/swarms-server` by default
  and recovers runs from there on startup. It does not read `HILLCLIMB_HOME`; pass
  `--state-dir DIR` to use another directory.

- `/health`, `/healthz`, `/readyz`, `/v1/version`, and `/.well-known/synth-api` report unauthenticated local server health and `synth-ai==0.44.x` (`1.47.0`) contract compatibility.
- `POST /v1/runs` accepts **both** native `synth.run.request.v2` JSON payloads (including inline `affordances.skills.bundles`) and `synth-ai` (`1.47.0`) `LaunchRequest` payloads.
- `POST /v1/skills` validates and stores content-addressed `caller/*` `SkillBundle` packages in CAS (`422` on invalid frontmatter, path traversal, `heldout` split-fence violation, or SHA-256 mismatch).
- `GET /v1/runs/{run_id}/research-log` and `/v1/runs/{run_id}/outputs` serve local run artifacts, while `labels["hillclimb.*"]` control smuggling is rejected fail-closed with `422 reserved_label_namespace` and multi-tenant cloud routes (`account`, `billing`, `promo`, `uploads`) return `501 unsupported_in_local_mode`.

## 4. Launch preflight in the TUI

With the local gateway connected, check a Craftax Classic preset before launch.

```text
/launch --preset ar-single-classic --experimental --local --preflight --cap 5 --wall-time-seconds 600
```

AR presets are experimental and need `--experimental`. Use `ar-swarm-classic` to check the swarm preset. Local preflight resolves the
same plan as launch, returns its digest, and creates no run or sandbox. It
checks admission and plan resolution. Sandbox startup and scoring happen after
launch.

In a Hillclimb TUI connected to Cloud, run:

```text
/launch cloud --preflight --cap 5 --wall-time-seconds 600 Check the benchmark setup
```

Preflight returns admission checks and any refusal codes without starting a run
or placing a billing hold. Launch with the same arguments and message after
removing `--preflight`. The TUI sends the same request body in both cases.

Repeat `--file-ref FILE_ID REVISION_ID SHA256` to attach finalized Cloud inputs.
Use the reference values returned by the file service. A Cloud benchmark can
require a separately verified execution environment. When an account exposes
a task-specific profile, select that profile with `--cloud --research-task TASK_ID`.
Use `--metric NAME DIRECTION TARGET` to declare a Cloud objective measured
from recorded rollout scores. Choose `maximize` or `minimize` and pass a
plain decimal target such as `0.05`. Use the same metric for preflight and launch.
See the [Swarms API contract](https://www.usesynth.ai/synth-v1.openapi.yaml).

## 5. Live stream panels

Run the stream service alongside the gateway, or on its own for ad hoc jobs.
Set `HILLCLIMB_PANEL_STREAM_TOKEN` in the service environment. Operator
clients use the same token via the environment or a private token file set
with `HILLCLIMB_PANEL_STREAM_TOKEN_FILE`.

```sh
hillclimb stream serve --database .hillclimb/visual-streams.sqlite
export HILLCLIMB_PANEL_STREAM_URL=http://127.0.0.1:8766
hillclimb stream list
```

To publish a gateway run, specify its origin and keep the process running with
`--follow`. Add `--include-artifact-content` to include digest-verified,
size-bounded policy source and diffs when the gateway supplies both revisions.
An authenticated gateway also requires `--gateway-token-env`.

```sh
hillclimb stream publish-run --gateway http://127.0.0.1:8787 --origin local_ar \
  --run-id "$RUN_ID" --stream "local_ar:$RUN_ID" --producer hillclimb:gateway \
  --follow --include-artifact-content
```

For headless publishing, use `hillclimb stream serve --sources sources.toml`
to keep one watcher per configured run for the lifetime of the service.
The configured source name scopes run IDs, even when different gateways
return the same ID. Use `kind = "self_hosted"` or `kind = "cloud"` for a remote
HTTPS gateway and set `token_env` to the name of its credential variable.

```toml
version = 1

[[sources]]
name = "local"
kind = "local"
url = "http://127.0.0.1:8787"

[[sources.runs]]
id = "run_abc"
alias = "craftax"
include_artifact_content = true
```

This example publishes `local:craftax`. Keep the service on loopback
and forward its port when clients are on another host. A listener's
configured remote sources use their own gateway credentials.
The SQLite journal defaults to 256 MiB. Set `--maximum-journal-mib`
before startup to use a different budget. At capacity, new writes return
`journal_capacity_exceeded` and existing events and receipts remain readable.

Scripts can publish JSON Lines from standard input. Use stable event IDs so
retries return the original cursor. Start the service with
`--producer-token-env bench=BENCH_TOKEN` to give this script a scoped token.
Register the stream as the operator, then publish from the script.

```sh
hillclimb stream register --stream shell:bench --producer bench
printf '%s\n' '{"event_id":"step-1","kind":"progress","payload":{"completed":1,"total":4,"unit":"samples"}}' \
  | hillclimb stream publish --token-env BENCH_TOKEN --stream shell:bench --producer bench
```

A panel definition binds named streams and can choose columns and ordered
views. For example,

```json
{
  "title": "Benchmark progress",
  "stream_ids": ["shell:bench"],
  "views": ["timeline", "measurements", "evidence"]
}
```

```sh
hillclimb stream preview bench panel.json --expected-revision 0
hillclimb stream commit bench panel.json --expected-revision 0 --digest "$PREVIEW_DIGEST"
hillclimb stream view bench
hillclimb stream browser bench --destination rex
hillclimb stream export-html bench bench.html
```

For an edit, preview against the current revision. Open panes pick up the
committed definition and retain selections that still exist. Inside the
Hillclimb TUI, `/panel stream bench` opens a Rex side pane when native panes
are enabled and a private token file is configured. Otherwise it opens the
embedded pane. `hillclimb stream browser bench --destination rex` opens the
client machine's browser. Keep the
stream journal and any Temper databases on the service host's durable disk.
For a remote service, connect over an authenticated private network or
forwarded loopback. On Rex versions without automatic browser forwarding,
use `hillclimb stream browser bench --destination url` on the service host
and `rex -S HOST forward open URL` on the browser host.

To feed a panel from Temper, install a rule with
`hillclimb stream temper-install --database .hillclimb/temper.sqlite rule.json`.
Run `hillclimb stream temper-follow --database .hillclimb/temper.sqlite` and
add the rule's `output_stream_id` to the definition after it appears in
`hillclimb stream list`. The footer shows the box while it waits for input
and as it evaluates new data. The supported modes are `score_measurement`,
`paired_seed`, and `derived_threshold`.

See the [event protocol](hillclimb-cli/src/hillclimb/panel_streams/README.md).

## 6. Exit codes, held runs, and operation ids

`hillclimb run`, `resume`, `logs --follow`, `attach` and `wait` exit with the run's
outcome. Most commands pick the code by output mode: without `--json` they use the
semantic codes, and with `--json` (headless) they use the JSON codes. Two exceptions:
`wait` always uses the JSON codes, and `run REQUEST.toml` (a `RunRequest` v2 file)
uses the semantic codes for the run's outcome. Invalid arguments and request
refusals before a run starts, such as `provider_not_approved` or `unknown_field`,
follow the output mode on every command, `run REQUEST.toml` included: 4 without
`--json`, 2 with it (the first row of the table below).

| Outcome | Semantic code | JSON code |
| --- | ---: | ---: |
| Completed (or still running/paused when not following) | 0 | 0 |
| Cancelled with no typed reason | 1 | 6 |
| Failed with no typed reason | 1 | 5 |
| Cap reached: `cap_reached`, a budget pause, or a cancel with reason `budget_exhausted: ...` | 2 | 4 |
| In doubt: the run is held, or charge is still unknown | 3 | 75 |
| Cancelled with reason `infra_unavailable: ...` | 5 | 75 |
| Cancelled with reason `provider_quota_exhausted: ...` | 6 | 4 |
| Cancelled with reason `engine_step_failed: ...` | 7 | 5 |

Errors before or outside a run:

| Error | Semantic code | JSON code |
| --- | ---: | ---: |
| Invalid arguments or request (preflight error) | 4 | 2 |
| Refused algorithm (`experimental_opt_in_required`, `algorithm_not_shipped`) | 2 | 2 |
| Sign-in failure | 3 | 3 |
| Daemon or provider unavailable | 1 | 75 |
| Status unavailable or timeout (`wait`) | 75 | 75 |

An invalid provider configuration (`provider_config_invalid`) and a missing `agy`
install (`not_installed`) are setup errors, not transient ones: they exit 2 rather
than a retryable 75. For `not_installed`, the next_action names the `agy` install
and sign-in steps.

A run held in doubt is not finished. `hillclimb status` adds a `hold` object
with its reason, `in_doubt_micros`, `unknown_cost_ops`, and `breach_excess_micros`
when present. It also prints the commands that unblock the run to stderr:
`reconcile --proof` (or `confirm-price --effect-id --proof` for unconfirmed
pricing), then `resume`.

Each control command (`pause`, `resume`, `cancel`, `reconcile`, ...) sends one
operation id and reuses it when retrying a lost connection. If every attempt
times out, the error prints that id. The daemon may have applied the command
anyway. Re-run the same command with `--op-id <id>` to read its committed
outcome: the daemon returns the original result for a repeated id and never
applies the command twice.

### Native autoresearch project roles

Use `hillclimb project new NAME --config project.toml` to install the project configuration.
The `name` in the file must match `NAME`. The project fixes the cost tier and ordered provider
fallbacks for each model tier.

```toml
schema = "hillclimb.project.v1"
name = "Craftax research"

[autoresearch.role_models]
preset = "frontier-light"
critic_enabled = true
critic_scope = "swarm"
consult_calls_max = 3
quota_used_percent_limit = 90
frontier = [
  { provider = "chatgpt-subscription", model = "configured-frontier-model" },
  { provider = "gemini-subscription", model = "gemini-4-neon-medium" },
]
sub_frontier = [{ provider = "synth", model = "configured-sub-frontier-model" }]
open_weight = [{ provider = "morph", model = "configured-open-weight-model" }]
```

Use model IDs from your configured provider routes. Every route must use an approved
provider; others are refused with `provider_not_approved`. This covers
`execution_override.model_pool`, which is checked at plan time (`run --dry-run`,
`hc.plan`), and `hillclimb inference respond --route`. `gemini-subscription` runs
through the signed-in `agy` (Antigravity CLI) subscription and takes only `gemini-*`
model IDs that `agy models` lists (for example `gemini-4-neon-low`); install `agy` and
sign in first. If `agy` is not installed, Gemini routes fail with `not_installed` and a
next_action that names the install and sign-in steps. There is
no Gemini API key, Vertex AI or batch route; `gemini` and `google` are refused. For `frontier-light`, worker, reporter and judge
use sub-frontier routes, critic and consult use frontier routes, and grinder uses open-weight routes.
`all-frontier` uses frontier routes throughout. `budget` puts critic, consult and judge on
sub-frontier routes and the other roles on open-weight routes. Swarms may set
`critic_scope = "member"` to scope critic requests by worker.

Launch Temper-backed AR from a v2 run request with
`hillclimb run --config REQUEST.toml --experimental --project PROJECT_ID`.
Native campaign manifests are refused with `temper_backend_required`. Live AR
requires an evaluator for the selected target. Workspace targets without a live AR
evaluator are refused with `target_capability_missing`. Live container targets
require an explicit proposer callable through the Python SDK. A successful
`--dry-run` reports the resolved plan.

For local Craftax, set `affordances.target.kind = "harbor"`,
`affordances.target.suite = "craftax-classic-rust-policy-v1"`, and
`affordances.target.workspace` to the complete Craftax task directory. Set
`affordances.compute.sandbox_backends = ["docker"]`, keep isolated placement,
and pin a priced Morph or Synth/Shoal model in `execution_override.model_pool`.
Use `autoresearch` for AR-SINGLE or `autoresearch-swarms` for AR-SWARM and set a
positive USD cap, wall limit, and `limits.evaluations_max`. Provide the worker
grant through the local environment. The task image must already be in the
active Docker context. Preflight reports the exact cache tag when it is absent.
An optional `affordances.target.pins.image_digest` can pin its Docker image ID.

Direct Craftax AR runs in the foreground and accepts `--headless`, `--run-id`
(UUIDv7), and a fresh `--directory`. The process writes `launch.json` after
project binding and before submitting the sealed baseline. That receipt records
the run ID, project ID, resolved plan digest, immutable Docker image ID, and
limits. The run writes `events.jsonl` as it progresses and `receipt.json` on
normal termination. SIGINT and SIGTERM request cancellation.

On the Temper machine, a critic gate runs before each promotion and fails closed.
A worker can request a consult when blocked. Consult reservations count across
runs in the same project.

### AR operator HTTP

For service-owned runs, submit a v2 run request to the gateway's
`POST /v1/runs` with an `Idempotency-Key`. The owner endpoint accepts
`project_id` on an autoresearch launch and retains the project and its
resolved operator roster with the approved plan. Use the returned gateway
run ID for controls. Send the full `Last-Event-ID`, including the ordinal
on a closeout milestone, to resume after the last frame you acknowledged.
Execution, settlement, and cleanup have separate milestones.

Retry a pause, resume, cancellation, or limit revision with the same
`Idempotency-Key` to replay its durable receipt after a lost response.
Cancellation before dispatch closes the run without starting a worker.

For an autoresearch run, `POST /v1/runs/{run_id}/messages` durably accepts
guidance or a directive before delivering it to the Temper inbox. Retrying
with the same `Idempotency-Key` returns the original message. The event
stream reports `run.message.delivered` when the inbox retains it or
`run.message.delivery_refused` when the inbox closes before delivery.
Worker-directed Temper Box wakes use the same durable inbox. A committed
firing keeps its original identity across gateway restart and box deletion.

Gateway restart preserves the original run identity and wall-clock start.
Temper verifies its checkpoint against the committed transition journal and
event identities before taking over a worker. A disagreement holds the run
`in_doubt`.
Unissued lane intents can continue. Interrupted paid attempts with unresolved
usage, remote leases, or verifier receipts remain `in_doubt` for reconciliation.
A watchdog stop retains its original reason across restart. A paused run
publishes its drain event in the same transaction as the drain timestamp.
Unreadable stop receipts, guidance, or firing records hold the affected run
`in_doubt` when the gateway can verify its identity. Unresolved deliveries stay
pending while the gateway replays deliveries for other runs.
A staged closeout holds its original execution ownership until the gateway
can verify its terminal state, sandbox, and output references. A worker can
publish a closeout only under the execution owner that launched it. Rewriting
verified original bytes repairs a corrupt blob at the same digest.

The ordinary `hillclimb serve` gateway exposes the local AR journal under
`/v1/operator`. Send the gateway's configured owner bearer token with every
request. A private Unix-socket deployment can use the gateway's existing
socket owner access. An unauthenticated TCP gateway does not grant AR
operator access.

| Method | Path | Input |
| --- | --- | --- |
| GET | `/v1/operator/projects` | None |
| GET | `/v1/operator/projects/{project_id}` | Project UUID in URL |
| POST | `/v1/operator/projects` | JSON with `name`, optional `project_id` and inline `config_toml` |
| POST | `/v1/operator/projects/{project_id}/archive` | Project UUID in URL |
| GET | `/v1/operator/feed` | Optional `decisions_only=true` |
| POST | `/v1/operator/feed/{report_id}/reply` | JSON with `text` and optional `operation_id` |
| POST | `/v1/operator/feed/dispatch` | JSON with optional `project_id` |
| GET | `/v1/operator/dashboard` | None |

Responses carry the CLI's operator `schema_version`. Refusals use the
gateway's `application/problem+json` with the corresponding operator
`code` and versioned `operator_error` document. Missing projects or reports return 404, owner refusals return 403
after authentication, and an uncertain steering acknowledgment returns 503
with an `in_doubt` outcome. Use a stable `project_id` or `operation_id`
for safe retries.

### Launch and reattach through a Swarms gateway

Use a RunRequest v2 document and keep its idempotency key. Repeat the same
request and key if the launch response is lost. The gateway returns the public
run ID on both the original request and its replay. The gateway owns execution
after the CLI exits. Use `--dry-run` to send the request to gateway preflight.

```sh
hillclimb run request.json --gateway-url http://127.0.0.1:8787 \
  --idempotency-key research-try-1 --json
```

Pass the returned public run ID to `hillclimb status RUN --gateway-url URL --json`
or `hillclimb results RUN --gateway-url URL --json`. Status includes gateway
execution, settlement finality, and cleanup. Temper results include the
registered producer run ID, checkpoint sequence, and one page of at most 100
durable attempts (ordered by slot index) with their recorded verdicts and
settlements. `summary.attempt_count` is the journal total and
`summary.attempt_page_limit` is the page cap. When `summary.attempts_truncated`
is true, pass `summary.attempts_next_after` to `--attempts-after SLOT` to read
the next page; the last page returns `attempts_next_after: null`. The flag
works with `--directory` and `--gateway-url`; a non-Temper run refuses it with
`attempt_pages_unavailable`. A missing verdict or
settlement means the journal has no corresponding effect. An unfinished
Temper run may return attempts before its terminal receipt is available.
For a remote gateway, launch requires HTTPS and `--auth-token-env`.
