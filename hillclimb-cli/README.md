# Hillclimb CLI and SDK

> This page describes the development checkout. Release wheels ship GEPA as
> supported plus AR-single and AR-swarm as experimental, opt-in modes
> (`--experimental`). Other algorithms are refused with `algorithm_not_shipped`.
> Install the release with `uv tool install 'synth-hillclimb[all]==0.3.1'`.
> `[all]` includes the `project` extra (`synth-glyph`) that AR projects need;
> `synth-hillclimb[project]` installs that extra alone.

The Python client uses HTTP/1.1 and server-sent events over a Unix socket. The split-screen terminal and Canvas snapshots use Python 3.12+ and the sibling Temper Python package. The headless client also runs on Python 3.11.
Install the Rust `hillclimb-daemon` binary on PATH or set `HILLCLIMB_DAEMON`
to its path. The daemon keeps running when its Python client exits.

For a settled local autoresearch run, use `Campaign.attach(run_id, directory=run_directory)`
to reopen it after the original Python process exits. `status()`, `visuals()`,
`events(after_seq=…)` and `wait()` can read the durable snapshot without a
daemon. The snapshot reports `source="local_snapshot"`. Send lifecycle commands
through a live daemon. Use the run ID and the saved `research_log.jsonl` line
to cite an experiment; the snapshot leaves the saved evidence untouched.

### Idempotent SDK launch against a local gateway

Use `hillclimb.launch_local(request, gateway_url=..., api_token=...,
idempotency_key=..., fixture_sha256=...)` for a workspace target already
registered with the local gateway. `request` is a `RunRequest`, and
`fixture_sha256` is the digest of the caller's pinned fixture manifest.
The SDK sends it in the `fixture_sha256` request label. The returned
`LocalRunAdmission` includes the gateway run ID, local UUID, and exact
serialized request digest. Keep the same request, fixture digest, and key
when reconciling a typed `in_doubt` refusal. The gateway returns the
existing admission. A changed request or fixture on that key produces a
typed conflict. A gateway launch cannot accept in-process Python callbacks.

When the local gateway's runs root is readable from Python, construct the
run directory using the public run ID. Pass the local UUID to `Campaign.attach`.

```python
from pathlib import Path

from hillclimb import Campaign, LocalRunAdmission


def reopen_local_run(admission: LocalRunAdmission, gateway_runs_root: Path) -> Campaign:
    run_directory = gateway_runs_root / admission.run_id
    return Campaign.attach(admission.run_uuid, directory=run_directory)
```

For a research-log citation, pair the exact line with the SHA-256 of the
complete `research_log.jsonl`. A local citation can use the absolute file
path followed by `#L3` for line 3. For a portable citation, use the public
run ID as the directory, for example
`<public run ID>/research_log.jsonl#L3`. It can be resolved against a copy
of the same runs root.

## Install or run with uv

The Python package is `synth-hillclimb` and the executable is `hillclimb`.
From this checkout:

```sh
uvx --python 3.12 --from ./hillclimb-cli hillclimb providers
uv tool install --python 3.12 --editable ./hillclimb-cli
hillclimb start
```

The editable install runs Python directly from this checkout, so source edits
take effect on the next invocation. If project dependencies or entry points
change, rerun the install with `--force`. For one-shot runs, uv rebuilds
the local wheel when a packaged Python or JavaScript source file changes.

For the Python 3.12 TUI, keep the `mloky` repository beside this checkout. uv
resolves `mlok-temper-cli` from `../mloky/temper_runtime/python` relative to the
checkout root. The client and Temper dependency are currently sourced locally.
The Rust daemon is installed separately. Local source installs find
`.hillclimb/bin/hillclimb-daemon` in their source checkout when it exists.
Set `HILLCLIMB_DAEMON` or pass `--daemon` to override it.

For the lockfile-backed development environment, use the checkout launcher
below. [uv tool installs](https://docs.astral.sh/uv/guides/tools/)

## Launch from a local checkout

Run these from the repository root. The launcher reads the current local source.

```sh
./hillclimb update
export PATH="$PWD/.hillclimb/bin:$PATH"
hillclimb providers
hillclimb algorithms
hillclimb containers
hillclimb start
hillclimb start campaign.toml
```

`update` syncs the locked Python environment and installs the checkout's launcher
in `.hillclimb/bin`. It uses your local edits and keeps dependency versions pinned.
The launcher uses the checkout's `.hillclimb/bin/hillclimb-daemon` when present.
Set `HILLCLIMB_DAEMON` to use a different built daemon.

`start` opens a terminal picker for an algorithm and a compatible campaign.
It shows the campaign's configured cost cap before launch, then attaches to the
normal run TUI. A TOML or JSON campaign path bypasses the picker. Pass
`--headless` for a noninteractive run, or `--detach` to leave it running.

`containers` lists configured Containers and Harbor campaigns. The CLI looks for
`campaign.toml` and `campaign.json` in the current directory and for campaign files
in `.hillclimb/containers` and `$HILLCLIMB_HOME/containers`. Set `--config-dir`
to list a different directory. The filename stem is the ID accepted by
`hillclimb start --container ID`. Each file includes the full campaign and its
algorithm. The picker also offers a local synthetic campaign and includes the checkout's
Banking77 and Craftax benchmark launchers when present. Those entries open the
benchmark's own TUI and use its run settings and credential checks.

### Existing run commands

```sh
./hillclimb-cli/hillclimb-dev init container --dir starter
python starter/target_server.py &   # starter target on 127.0.0.1:8090
./hillclimb-cli/hillclimb-dev run --config starter/optimizer.toml --detach
./hillclimb-cli/hillclimb-dev run campaign.toml
./hillclimb-cli/hillclimb-dev run request.toml --dry-run --json
./hillclimb-cli/hillclimb-dev send RUN_ID steer "Keep the best validation specialist"
./hillclimb-cli/hillclimb-dev board RUN_ID --watch
./hillclimb-cli/hillclimb-dev board RUN_ID --png board.png
./hillclimb-cli/hillclimb-dev eval --config campaign.json
./hillclimb-cli/hillclimb-dev attach RUN_ID --after-seq 20
./hillclimb-cli/hillclimb-dev status RUN_ID
./hillclimb-cli/hillclimb-dev observe RUN_ID
./hillclimb-cli/hillclimb-dev slice RUN_ID --destination /absolute/path/to/child
```

There is no `--synthetic` flag. `run` takes a campaign or `RunRequest` file,
either as the positional argument or with `--config`, or a configured container
with `--container ID`. In a terminal, `run` with none of these opens the
container picker; a non-interactive `run` with none of them refuses with
`request_required`. `init container` writes a local starter target
(`target_server.py`) and a GEPA campaign (`optimizer.toml`) to try the loop;
the campaign sends proposer calls to `http://127.0.0.1:8091`, so point it at
your own proposer endpoint before expecting proposals. `eval` requires a config file (positional or
`--config`) and runs the configured baseline without optimization. See
`hillclimb run --help` and `hillclimb eval --help` for every flag.
Use Ctrl-D to detach. Attached terminals accept `/pause`, `/resume`,
`/cap 10000` (USD micros), `/steer DIRECTION`, `/cancel` and
`/slice DIRECTORY`. Restart a stopped daemon with `resume RUN_ID`;
`resume RUN_ID --live` submits a command to a live daemon. Submit revision-fenced Temper edits with `edit-runtime` and
undo an edit with `revert-runtime`. Supply
`--directory` when reopening a run kept outside the default run directory.
`status --offline` reads the last durable checkpoint through the Rust binary.
Use `HILLCLIMB_HOME` for an alternate local home. `hillclimb serve` does not
read `HILLCLIMB_HOME`: its state directory defaults to
`~/.hillclimb/swarms-server`, and it recovers runs from there on startup. Pass
`--state-dir DIR` to use another directory. The socket path must fit
the operating system's Unix-domain socket limit.

`observe` writes Canvas-compatible inputs under `observer/visuals` in the
run directory by default. Supply `--output` to place them elsewhere.
The active Canvas spec is safe to edit while a view is attached.

```python
from uuid import UUID
from hillclimb import Client, Run

with Client(Run.locate(UUID("00000000-0000-0000-0000-000000000001"))) as client:
    print(client.status())
    for event in client.events(after_seq=20):
        print(event.seq, event.envelope)
```

For retryable commands keep the same operation ID and command payload
across requests. If you supplied an expected epoch, keep that value too.

## Operator chat and boards

On a terminal, `run` and `attach` open the operator transcript and the campaign board.
Tab changes pane, the divider supports dragging, and Ctrl-D detaches. The daemon
continues the campaign. Pipes emit JSONL. Use `--headless` for compact progress.
A board can be opened with no model configuration. Use `send --op-id UUID` for
retryable steering. Admission and resolution have separate durable event numbers.
Optimizer commands and parameter schemas appear in `status` under `optimizer_commands`.

For conversational turns, point `HILLCLIMB_TEMPER` at the native
`mlok-temper-runtime` binary and `HILLCLIMB_OPERATOR_CONFIG` at a Temper profile.
Supply its configured credential through the environment. This example uses a
loopback Responses-compatible endpoint (`provider` names the Responses wire format).
Point the endpoint at an approved provider: ChatGPT via the Codex subscription,
Synth, Gemini via the signed-in `agy` subscription (any `gemini-*` model that `agy models` lists), Morph
or Reflection. There is no Gemini API key, Vertex AI or batch route.

```toml
[agent]
provider = "openai"
wire = "responses"
endpoint = "http://127.0.0.1:9000/v1/responses"
model = "operator"
api_key_env = "HILLCLIMB_OPERATOR_TOKEN"
max_model_calls = 4
```

The operator can inspect search-split traces, compare two policies, queue typed
commands and edit a declarative Canvas. The board adds target panels when the
producer emits telemetry. HealthBench 2 × GEPA compares paired search grades.
Development builds also have boards for Craftax × GELO and Banking77 × MIPROv2;
those algorithms are not in release wheels. The unmodified Banking77 scorer uses
the shared and optimizer panels. `/save-lens ALGORITHM__TARGET` saves the current
view under `$HILLCLIMB_HOME/lenses/` for future matching campaigns.
`/reset-board` restores the run's base layout.

`./check.sh` replays the retained runs and writes their rendered boards to the
qualification receipt directory. To exercise the native operator, run the
following with the two built binaries and a short writable scratch path.

```sh
uv run --project hillclimb-cli --locked python -B scripts/check_terminal.py \
  --daemon "$HILLCLIMB_DAEMON" --temper "$HILLCLIMB_TEMPER" --home "$HILLCLIMB_HOME"
```

`pin_or_ban_lever` accepts an intervention kind and one of `pin`, `ban`, or
`release`. Proposers receive the active constraints. If a proposal requests a
blocked kind, the campaign pauses before materialization. Release the blocking
constraint and resume to continue. The cap and per-profile write mask still apply.
