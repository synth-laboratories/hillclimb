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
- Call `list_cloud_launch_choices(profile=..., cap_usd=..., workers=..., wall_time_seconds=...)` for the exact launch envelope. Read the organization wallet headroom, actor IDs, admitted inference and sandbox profiles, prices, caps, and exclusion reasons. Pass `role_assignments={actor_id: {inference_profile: profile_id}}` and the returned `launch_menu_revision` to both preflight and launch. Use `inference_profile` alone to select one profile for all declared actors. Only assign profiles returned by the backend. Wallet headroom is a Synth spend limit. Provider quota and workload-specific scorer admission need their own evidence.

## 2. Stage & Upload Local Files / Workspaces (`POST /v1/uploads`)

- Cloud Swarms launches require finalized Cloud file references (`file_id`, `revision_id`, `digest_sha256`), never raw local workspace paths.
- Use the two-step upload flow before preflight/launch:
  1. `stage_cloud_bundle(path=...)` — dry-run validate paths, symlinks, secret exclusions, Dockerfile presence, and Core limits (`16 MiB`/file, `64 MiB`/launch, `10,000` files).
  2. `upload_cloud_files(path=..., idempotency_key=...)` — runs the authoritative 3-step transfer (`POST /v1/uploads` -> direct presigned `PUT` with zero Synth credentials -> `POST /v1/uploads/{id}/finalize`), verifies returned SHA-256 digests, and saves a receipt returning `bundle_receipt_id` and `input_files`.
- Upload and attach the exact inputs for this run. Include the baseline, evaluator source, build recipe, runtime command, rollout contract, public seed schedule, data, and every required image or base image. Pin file revisions and image digests. A backend-local image, previous run's scorer, or organization image listing does not grant this run access to those bytes.
- If a required image cannot be uploaded and attached as an immutable run input, report the missing input or upload capability during preflight. Use the source and image uploads to bootstrap the setup worker. The worker builds the final scorer during this run.
- Keep provider keys out of attachments, images, and worker prompts. Use a configured gateway route for rollout inference. Actor reasoning profiles and rollout inference grants are separate. The rollout runtime needs a scoped gateway binding, a budget, and network access to the gateway.

## 3. Preflight & Launch `swarms-v2` with `Idempotency-Key` & `spend_micros` Caps

- Always dry-run first with `launch_run(target="cloud", profile="swarms-v2", preflight=True, bundle_receipt_id=..., message=..., cap_usd=..., objective_metric=...)` to verify zero-cost admission (`POST /v1/runs/preflight`) before creating a run.
- Every Swarms run starts with these two steps:
  1. **Set up the baseline.** Resolve the unchanged baseline and its digest from this run's inputs. For a scored workload, assign environment setup to `container-0`. It reads the run manifest, builds the evaluator from those inputs, deploys it to a new run-owned pool, and checks readiness.
  2. **Run the baseline.** Evaluate the unchanged baseline on the declared suite. Require a valid measurement and verified receipt before accepting `environment` or assigning candidate work. Keep the same evaluator and suite for subsequent comparisons. If baseline setup or evaluation fails, retain the typed blocker and conclude the attempt without proposing candidates.
- Give the planner both baseline steps and the input references, evaluation contract, and limits. Let the swarm inspect its grants with `read_run_resources` and `read_limits`, select an eligible placement, and work out the build, readiness checks, and recovery from the attached recipe and actual tool results.
- If the run-owned build or deployment path refuses, retain the exact operation and refusal. For example, `execution_artifact_unverified` from Modal `command_job` means the current path requires a verified package before it processes source. That is an in-run build/publish capability gap. Keep the verification gate, and do not substitute external manual deployment or report a score from a failed setup.
- Launch via TUI `/launch cloud [--workers N] [--cap USD] <message>` or MCP `launch_run(target="cloud", profile="swarms-v2", message=..., bundle_receipt_id=..., workers=..., cap_usd=..., idempotency_key=...)`.
- **Idempotency**: Every `POST /v1/runs` (and control/limit/message mutation) sends a UUID `Idempotency-Key` header.
  - Reusing the exact key + identical payload safely replays (`Idempotent-Replayed: true`).
  - Reusing a key with a modified payload fails closed (`409 idempotency_conflict`). Mint a fresh UUID whenever parameters change.
- **Canonical budget units (`spend_micros`)**:
  - Gateway `/v1/runs/{run_id}/limits` tracks `dimension: "spend_micros"` (`unit: "micro_usd"`, `scope: "run"`) with `requested_cap`, `effective_cap`, `used`, `reserved`, `unknown_reserved`, `remaining`, `overshoot`, and `state` (`ok | metered | reached | unavailable`).
  - Raise or tighten the cap live via `set_budget_cap(cap_usd=..., run_id=...)` or `POST /v1/runs/{run_id}/limits` with `expected_revision` matching `limits_revision` and a new `Idempotency-Key`.

## 4. Read Actor & Sandbox States Accurately

- **Actors (`WorkerLifecycleState`)**:
  - Active/non-terminal: `pending`, `active`, `running`, `paused`.
  - Terminal (`is_terminal = True`): `completed`, `closed`, `failed`, `cancelled`, `stopped`, `terminated`, `disqualified`, `rejected`, `error`. Note: Cloud Swarms actors in `state: "closed"` are **done**, never active.
- **Sandboxes (`SandboxLifecycleState`)**:
  - Active/transitional: `pending`, `starting`, `ready`, `running`, `stopping`.
  - Terminal (`is_terminal = True`): `stopped`, `destroyed`, `terminated`, `failed`.
- Inspect details via `inspect_run(run_id)` and `open_panel("workers")` / `open_panel("events")` / `open_panel("outputs")`. Non-scoring coding runs omit `Progress` / `Dev / Best` / `Held out` metrics (unmeasured fields stay `—`).

## 5. Steer & Control Live Cloud Swarms

- Send live guidance: `steer_run(message=..., run_id=...)` or `/steer <guidance>` (`POST /v1/runs/{run_id}/messages` with `Idempotency-Key`).
- Lifecycle controls: `control_run(action="pause"|"resume"|"cancel", run_id=...)` or `/pause`, `/resume`, `/cancel` (empty-body POST with `Idempotency-Key`; inspect returned `operation_id` and `state`).
