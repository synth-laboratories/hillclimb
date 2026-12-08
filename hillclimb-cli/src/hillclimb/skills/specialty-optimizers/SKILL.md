---
name: specialty-optimizers
description: Configure, launch, and interpret local GEPA runs (the supported Hillclimb 0.3.0 optimizer) with Pareto frontiers, dev vs heldout isolation, and write masks.
tags: [specialty, gepa, pareto, heldout, write-mask, optimizer-toml]
---

# Specialty Optimizers (`GEPA`)

Use this skill for structured, split-fenced local optimization campaigns configured via `optimizer.toml` (`schema_version = "hillclimb.optimizer.v1"`).

## 1. Release Scope (Hillclimb 0.3.0)

- **GEPA** (`gepa`, profile `specialty-gepa`) is the supported optimizer and the default. Use it for iterative prompt/policy reflection (`mode = "adaptive"`, `reflector = "direct_reflector"`, `prompt_levers`, `max_reflection_records`).
- AR-single (`autoresearch`) and AR-swarm (`autoresearch-swarms`) are experimental. They need an explicit opt-in; see the `ar-launch-and-monitor` skill.
- MIPRO, GELO/go-ex, MAPO, OHCO and `gepa-ai` as a Hillclimb algorithm are refused with `algorithm_not_shipped` in the release wheel. They exist only in development builds. Do not launch them or suggest them to the operator.
- `hillclimb init gepa-ai` is still fine: it writes `algorithm = "gepa"` and runs native GEPA.

## 2. Configure `optimizer.toml` & Write Masks Safely

- Scaffold a starter with `hillclimb init python|dspy|gepa-ai|container|harbor --dir .`.
- Qualified targets for GEPA in 0.3.0: local Harbor tasks with the Docker sandbox, and the container target from `hillclimb init container` (`next_rollout_update.v1`). Targets without `next_rollout_update.v1` (for example `synth-containers serve` 0.5.0) are refused with `target_capability_missing`.
- Route providers must be approved: ChatGPT via the Codex subscription, Synth, Gemini via the `agy` subscription, Morph, or Reflection. Anything else is refused with `provider_not_approved`.
- Always define `[policy.write_mask]` explicitly so mutations fail closed (`WriteMaskViolation`):
  - `mutable_levers = ["stage2_system"]` (must not overlap `locked_levers`).
  - Keep `allow_harness = false`, `allow_environment = false`, `allow_model_route = false`, `allow_weights = false` unless intentionally enabled (`harness_fields` requires `allow_harness = true`).
- Always bound `[stop]`: `cap_usd`, `max_wall_seconds`, and optional `max_metric_calls` (there is no iteration-count knob; runs stop on cost, tokens, wall time, plateau or evaluation budget).

## 3. Launch & Inspect

- CLI: `hillclimb run --config optimizer.toml --detach --json`, `hillclimb status <run_id> --json`, `hillclimb logs -f <run_id> --json`.
- TUI / MCP: `/launch specialty-gepa` (or `/launch gepa`), or `launch_run(target="local", profile="specialty-gepa", ...)`.
- Open `open_panel("algo")` and call `inspect_run(run_id)` to view model economics, candidate deltas, and `research_log` entries.
- Fork a checkpoint cleanly via `hillclimb fork <run_id> --destination <path> --proposal`.

## 4. Interpret Pareto Frontiers, Dev vs Heldout & Confidence

- **Pareto frontier**: Multi-objective runs retain non-dominated `pareto_frontier` candidate IDs across `ObjectiveSpec` axes (`maximize` / `minimize`, `weight`, `min_value` / `max_value`) and choose a champion via `weighted_sum`, `constrained_argmax`, `lexicographic`, or `python_callable`.
- **Dev (`validation` / `val_pareto`) vs Held-out (`final_test` / `heldout`)**:
  - Proposals and reflection traces read only `train` and `validation` splits.
  - Files or paths matching `heldout`, `held_out`, or `final_test` are strictly sealed (`PathSecurityError`) and never shown to proposers or `run_failures`.
  - Only promote a candidate if dev gain beats `seed_score` cleanly and the final frozen held-out pass confirms improvement.
- **Noise-floor check (`× noise`)**: `compute_marginal_confidence` returns `|best - baseline| / MAD_sigma` once `>= 3` scores exist (`—` otherwise). Treat `< 1.0×` as noise, `1.0–2.0×` as tentative, and `>= 2.0×` as real signal. Never treat missing metrics (`—`) as `0`.
