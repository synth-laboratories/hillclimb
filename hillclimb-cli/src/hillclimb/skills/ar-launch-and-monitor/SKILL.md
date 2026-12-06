---
name: ar-launch-and-monitor
description: Choose AR-SINGLE vs AR-SWARM, Docker vs Modal, provider models and effort, launch local Autoresearch, and immediately arm Temper Boxes.
tags: [autoresearch, ar-single, ar-swarm, docker, modal, shoal, morph, codex, reflection, temper-box]
---

# Autoresearch Launch & Monitor (`AR-SINGLE` / `AR-SWARM`)

Use this workflow before and immediately after launching a local Autoresearch Harbor or workspace run.

## 1. Discover Tasks First

- Call `list_tasks(query=...)` before calling `launch_run` so `workspace` and `suite` match a real task directory (e.g. `cybernetics-rs-classic` or `hillclimb-tasks`).
- Verify baseline credentials up front; never guess missing keys or fall back silently.

## 2. Choose `AR-SINGLE` vs `AR-SWARM`

| Profile | Workers | When to Use |
| --- | --- | --- |
| `ar-single` (`AR-SINGLE`) | `1` | Fast single-lane baseline check, deterministic serial debugging, tight USD budget (`<= $2`), or verifying a new Harbor task/verifier. |
| `ar-swarm` (`AR-SWARM`) | `3`–`5` (up to `32`) | Parallel hypothesis exploration with `agy-inspired` topology, continuous lane refill (`SwarmRuntimeMachine`), and warm-fork lineage (`fork<-rl-XXXX`). |

- Start with `/launch inkling` (`ar-swarm`, `workers=5`, `synth/inkling-2-mini`) or `launch_run(target="local", profile="ar-swarm", ...)`.

## 3. Choose Sandbox Backend (`docker` vs `modal`)

- `docker` (default): `$0` sandbox billing; host CPU (~90%) and RAM (~82%) are divided across `workers`. Best when local Docker/OrbStack is healthy and `workers <= 5` (image builds fit locally).
- `modal`: Remote isolated containers (`4.0` CPUs / `8192` MiB default for `isolated/worker`), billed via `modal billing report` (`cpu_usd`, `memory_usd`, `network_usd`). Use when scaling worker fan-out past local cores or isolating Linux container builds. Never stop or modify protected Shoal apps (`laguna-vllm`, `laguna-xs-vllm`, `laguna-xs-h100-vllm`, `shoal-vllm`).
- `boat`: Metered ephemeral VM (`boatctl`) only for Linux Docker-in-VM overflow.

## 4. Select Model & Reasoning Effort

| Route | Models | Cost / Notes |
| --- | --- | --- |
| `synth` / Shoal | `synth/inkling-2-mini`, `synth/inkling-2-mini-dedicated` | `$0.10`/`$0.15` in, `$0.01`/`$0.015` cached, `$0.40`/`$0.60` out per 1M tokens; high prefix-cache hit rate via `/login` or `SYNTH_API_KEY`. |
| `morph` | `morph/morph-dsv41flash`, `morph/morph-kimik31`, `morph/morph-glm53-744b` | Requires `MORPH_API_KEY`; `morph-dsv41flash` (`$0.12`/`$0.008`/`$0.80`) is fast default for high-throughput loops. |
| `codex` / OpenAI | `codex/gpt-5-mini`, `codex/gpt-6.1-terra` | Requires `CHATGPT_CODEX_API_KEY` or `OPENAI_API_KEY`. Never use disallowed `gpt-6.1-sol` / `gpt-6.2-sol`. |
| `reflection` / OpenRouter | `reflection/auto`, `openrouter/...` | Requires `REFLECTION_API_KEY` or `OPENROUTER_API_KEY`. |

- Set `reasoning_effort` (`low | medium | high | xhigh`) via `launch_run(..., reasoning_effort=...)` or `/effort <level>`:
  - `low` / `medium`: high-volume swarm exploration and quick smokes.
  - `high` / `xhigh`: stubborn Harbor tasks, tie-breaking, or root-cause synthesis.

## 5. Arm Temper Boxes Immediately After Launch

Do **not** poll `inspect_run` in a busy loop after `launch_run`. Report the `run_id` and immediately arm these four Temper Boxes (`cooldown_seconds >= 15` and `max_fires >= 1` whenever `wake_agent` is enabled):

1. **`stall_watchdog`**: Params `{"stall_seconds": 180.0}` (default `120.0`, `cooldown_seconds: 60`, `max_fires: 5`); wakes `pi_agent` if an active run makes no progress before hitting `plateau_seconds_max = 900`.
2. **`champion_watch`**: Params `{"min_delta": 0.0}` (`cooldown_seconds: 15`, `max_fires: 5`); fires on strict `best_score` improvement so you can inspect `%Δ` and noise-floor confidence (`× noise`).
3. **`slot_telemetry`**: Live panel (`render_panel`, `{"max_rows": 8}`); renders per-slot rows (`turns`, compact tokens, `cached%`, `public_score`, `cost_usd`, `last_action`) from `live_slots`.
4. **`completion_wake`**: Params `{"states": ["completed", "failed", "cancelled", "partial"]}`, `max_fires: 1`; fires once when the run reaches a terminal state with final score and `spent_usd/cap_usd`.
