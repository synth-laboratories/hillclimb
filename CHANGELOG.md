# Changelog

## 0.3.2 (2026-12-22)

- Security: the native programs now bundle SQLite 3.54.1, QuickJS from `rquickjs`
  0.15.0 and `serde_json` 1.0.157. These fix published advisories in the versions
  that 0.3.1 bundled.
- The native programs no longer record the directory layout of the build host.
- Request files, run records, commands and the SDK are unchanged from 0.3.1.

## 0.3.1 (2026-12-13)

- **Breaking (SDK):** Invalid `max_agents` values (`<= 0` or non-integer) now
  raise `ValueError` in `parse_max_agents` instead of being silently ignored.
- **SDK, CLI, and MCP:** Settled local run readback across all optimizer types
  (AR, GEPA, and other specialty optimizers) is now visible through the SDK
  (`Campaign.attach`) as well as cold/offline CLI (`status`, `results`, `wait`,
  `logs`) and MCP (`run_get`, `run_result`) after the originating process or
  daemon exits.
- **GEPA (SDK, CLI, and MCP):** Added optional typed per-request
  `proposer_guidance` (`program` and per-lever `levers`) across the SDK,
  headless CLI request files, and MCP with typed refusals on invalid or unknown
  levers, unchanged readback, and canonical SHA-256 digest stamping in receipts
  and comparisons; default behavior without `proposer_guidance` stays neutral.
- **AR Swarms (opt-in):** Added opt-in `swarm_diversity_mode="lane_anchored"`
  (`ar-v2-lane-anchored`) for `agy-inspired` swarms with protected per-lane
  lineage anchors and non-clone peer selection, plus explicit
  `ar_semantics_version` stamping across resolved plans, provenance, receipts,
  events, research logs, and summaries (preserving legacy `ar-v1` as the
  unchanged default).
- GEPA remains the supported default. AR-single and AR-swarm require explicit
  experimental opt-in and run on the pinned Temper machine.
- SDK: `hc.launch_local` returns a durable run ID for reconnecting after client
  exit. `Campaign.attach` can read settled local autoresearch runs and their
  retained results.
- SDK: experimental AR proposers can return `hc.AutoresearchProposal` to report
  token usage, an authoritative charge in microdollars, or a paid refusal.
  Mapping and string proposers are unchanged. A measured zero charge stays zero;
  missing usage is reported as unknown, never as $0.
- SDK: `hc.CallbackCandidateRejected` lets a callback `evaluate` reject a
  candidate (for example, a compile error). The attempt settles as `rejected`
  instead of `failed`.
- CLI and MCP: gateway-owned runs can be launched with an idempotency key and
  recovered by public run ID after the client exits. See [CLI](CLI.md) and
  [MCP](MCP.md).

## 0.3.0

Full notes: [docs/release/v0.3.0-release-notes.md](https://github.com/synth-laboratories/hillclimb/releases/tag/v0.3.0).

- GEPA is the supported, default optimizer.
- AR-single (`autoresearch`) and AR-swarm (`autoresearch-swarms`) are
  experimental. They need an explicit opt-in: CLI `--experimental`, SDK
  `experimental=True` or `RunRequest(experimental=True)`, MCP and HTTP
  `"experimental": true`, TUI `/launch ... --experimental`. They run on the
  pinned Temper machine. There is no efficacy or uplift claim.
- AR wave topologies are refused with `topology_not_temper_backed`.
- Other optimizers (`mipro`, `gepa-ai` as an algorithm, `gelo`/`go-ex`, `mapo`,
  `ohco`) are refused with `algorithm_not_shipped` in release wheels.
- **Breaking:** model routes must use an approved provider: ChatGPT via the
  Codex subscription, Synth, Gemini, Morph or Reflection. Others, including
  `openrouter`, `anthropic` and `openai` routes from 0.2.x configs, are refused
  with `provider_not_approved`.
- **Breaking:** Gemini runs only through the signed-in `agy` (Antigravity CLI)
  subscription: `gemini-subscription` with `gemini-*` models that `agy models` lists. The Gemini API
  key (`gemini`, `google`), Vertex AI and Gemini batch routes are removed and
  refuse with `provider_not_approved`. Install `agy` and sign in first.
  Upgrade: delete `gemini_code_assist_project` from `.hillclimb/providers.toml`
  and any `vertex` table from role routes; both now refuse.
- The qualified target combinations are local Harbor task × Docker × GEPA,
  and the `hillclimb init container` starter (`next_rollout_update.v1`) × GEPA.
  Both were re-qualified on the final release wheel.
  Synth Containers 0.5.0 `serve` is not supported.
- Native Craftax carries the 0.2.2 fixes: campaigns compiled from approved v2
  requests, a pinned Shoal deployment, a `run_`-prefixed wall-policy run key, and
  queue caps that leave capacity in both daemon lanes.
- Known issues: offline `attach`/`logs` after the daemon exits, per-run daemons
  that outlive their runs, Harbor on Modal/Daytona and AR on Harbor not
  qualified, Craftax via Synth Containers not run. Batch is not offered for Gemini.
  See the release notes.

## 0.2.x

- 0.2.0: GEPA release of `synth-hillclimb`. See
  [docs/release/v0.2.0-signoff.md](https://github.com/synth-laboratories/hillclimb/releases/tag/v0.2.0).
