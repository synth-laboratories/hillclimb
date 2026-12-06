---
name: cloud-synth-swarms
description: Verify Synth Cloud auth, launch swarms-v2 with Idempotency-Key and spend_micros caps, read actor/sandbox states, and steer live Cloud Swarms.
tags: [cloud, swarms-v2, auth, idempotency-key, spend-micros, actors, sandboxes, steering]
---

# Cloud Synth Swarms (`swarms-v2`)

Use this skill when checking Synth Cloud connectivity, launching `swarms-v2` runs, auditing `spend_micros` limits, or steering live remote actors.

## 1. Check Synth Cloud Auth & Active Backend Before Launch

- Call `list_runs()` and inspect `cloud_auth` (`CloudAuthState`):
  - `valid`: Ready to launch and inspect cloud runs.
  - `missing_key` / `unconfigured` / `invalid_key`: Run `/login` (or `/login --device`) in the TUI, or `hillclimb login`, or export `SYNTH_API_KEY`.
  - `unreachable`: Remote endpoint did not answer cleanly; inspect `cloud_detail` before retrying.
- Remote non-loopback `--cloud-url` endpoints fail closed if no Bearer token resolves (`resolve_auth_token`).
- Call `list_cloud_backends(probe=True)` to inspect `prod`, `staging`, and local Synth Dev slots (`slot1`..`slot7`, `platform`), and `set_cloud_backend(backend=...)` to switch the active Synth Cloud endpoint directly via MCP (no `--dev` restart required).
- Call `list_cloud_launch_choices(cap_usd=..., workers=...)` to inspect executable `inference_profiles` (e.g. `luna-low`, `luna-openrouter-low`) and exclusions from `GET /v1/launch-choices`; pass `inference_profile=...` to `launch_run(target="cloud", ...)` whenever a non-default profile is needed.

## 2. Stage & Upload Local Files / Workspaces (`POST /v1/uploads`)

- Cloud Swarms launches require finalized Cloud file references (`file_id`, `revision_id`, `digest_sha256`), never raw local workspace paths.
- Use the two-step upload flow before preflight/launch:
  1. `stage_cloud_bundle(path=...)` — dry-run validate paths, symlinks, secret exclusions, Dockerfile presence, and Core limits (`16 MiB`/file, `64 MiB`/launch, `10,000` files).
  2. `upload_cloud_files(path=..., idempotency_key=...)` — runs the authoritative 3-step transfer (`POST /v1/uploads` -> direct presigned `PUT` with zero Synth credentials -> `POST /v1/uploads/{id}/finalize`), verifies returned SHA-256 digests, and saves a receipt returning `bundle_receipt_id` and `input_files`.
- Use `list_cloud_files()` to inspect already-committed files on the active Cloud backend.
- Note on hosted command-job scorers: uploading raw source files + a `Dockerfile` attaches them to `inputs/<name>` inside worker sandboxes, but hosted Modal `command_job` scoring (`scoring_preflight`) requires a published OCI image + verified execution package (see `docs/cloud_swarms_source_deployment_handoff.md`).
- Note on scoped inference (IG5 / ReAct workloads): never upload provider API keys in file bundles. Prepared workloads bind a named Gateway inference resource (`gw_...` session minted service-only per rollout/episode with child budget holds), and private inference reachability + gateway-only egress is a separate placement check from token issuance (see `docs/cloud_swarms_execution_primitives.md`).

## 3. Preflight & Launch `swarms-v2` with `Idempotency-Key` & `spend_micros` Caps

- Always dry-run first with `launch_run(target="cloud", profile="swarms-v2", preflight=True, bundle_receipt_id=..., message=..., cap_usd=..., objective_metric=...)` to verify zero-cost admission (`POST /v1/runs/preflight`) before creating a run.
- Launch via TUI `/launch cloud [--workers N] [--cap USD] <message>` or MCP `launch_run(target="cloud", profile="swarms-v2", message=..., bundle_receipt_id=..., workers=..., cap_usd=..., idempotency_key=...)`.
- **Idempotency**: Every `POST /v1/runs` (and control/limit/message mutation) sends a UUID `Idempotency-Key` header.
  - Reusing the exact key + identical payload safely replays (`Idempotent-Replayed: true`).
  - Reusing a key with a modified payload fails closed (`409 idempotency_conflict`). Mint a fresh UUID whenever parameters change.
- **Canonical budget units (`spend_micros`)**:
  - Gateway `/v1/runs/{run_id}/limits` tracks `dimension: "spend_micros"` (`unit: "micro_usd"`, `scope: "run"`) with `requested_cap`, `effective_cap`, `used`, `reserved`, `unknown_reserved`, `remaining`, `overshoot`, and `state` (`ok | metered | reached | unavailable`).
  - Raise or tighten the cap live via `set_budget_cap(cap_usd=..., run_id=...)` or `POST /v1/runs/{run_id}/limits` with `expected_revision` matching `limits_revision` and a new `Idempotency-Key`.

## 3. Read Actor & Sandbox States Accurately

- **Actors (`WorkerLifecycleState`)**:
  - Active/non-terminal: `pending`, `active`, `running`, `paused`.
  - Terminal (`is_terminal = True`): `completed`, `closed`, `failed`, `cancelled`, `stopped`, `terminated`, `disqualified`, `rejected`, `error`. Note: Cloud Swarms actors in `state: "closed"` are **done**, never active.
- **Sandboxes (`SandboxLifecycleState`)**:
  - Active/transitional: `pending`, `starting`, `ready`, `running`, `stopping`.
  - Terminal (`is_terminal = True`): `stopped`, `destroyed`, `terminated`, `failed`.
- Inspect details via `inspect_run(run_id)` and `open_panel("workers")` / `open_panel("events")` / `open_panel("outputs")`. Non-scoring coding runs omit `Progress` / `Dev / Best` / `Held out` metrics (unmeasured fields stay `—`).

## 4. Steer & Control Live Cloud Swarms

- Send live guidance: `steer_run(message=..., run_id=...)` or `/steer <guidance>` (`POST /v1/runs/{run_id}/messages` with `Idempotency-Key`).
- Lifecycle controls: `control_run(action="pause"|"resume"|"cancel", run_id=...)` or `/pause`, `/resume`, `/cancel` (empty-body POST with `Idempotency-Key`; inspect returned `operation_id` and `state`).
