---
name: ar-launch-and-monitor
description: Launch experimental AR-SINGLE or AR-SWARM runs with the explicit opt-in, choose sandbox, approved provider models and effort, and immediately arm Temper Boxes.
tags: [autoresearch, ar-single, ar-swarm, experimental, docker, modal, synth, morph, codex, gemini, reflection, temper-box]
---

# Autoresearch Launch & Monitor (`AR-SINGLE` / `AR-SWARM`)

Use this workflow before and immediately after launching a local Autoresearch run.

## 0. Experimental Opt-In (Hillclimb 0.3.0)

- AR-SINGLE (`autoresearch`) and AR-SWARM (`autoresearch-swarms`) are **experimental**. GEPA is the supported default; prefer it unless the operator asks for AR.
- Every AR launch needs an explicit opt-in. Without it the launch fails with `experimental_opt_in_required`:
  - TUI: `/launch ar-swarm --experimental ...`; MCP `launch_run(..., experimental=true)`.
  - CLI: `hillclimb run REQUEST.toml --experimental` (live runs also need `--project PROJECT_ID`; `--dry-run` does not).
  - Outer MCP / HTTP: `"experimental": true`. SDK: `RunRequest(..., experimental=True)` or `optimize(..., experimental=True)`.
- AR runs on the pinned Temper machine. Topologies: `single` (AR-SINGLE) and `agy-inspired` (AR-SWARM). Wave topologies (`parallel-relay`, `islands`, `specialist-roles`, `tournament-synth`) are refused with `topology_not_temper_backed`.
- There is no efficacy or uplift claim for AR in 0.3.0. Report results as measured, not as expected gains.
- AR on Harbor tasks is not qualified in 0.3.0.

## 1. Discover Tasks First

- Call `list_tasks(query=...)` before calling `launch_run` so `workspace` and `suite` match a real task directory (e.g. `cybernetics-rs-classic` or `hillclimb-tasks`).
- Verify baseline credentials up front; never guess missing keys or fall back silently.

## 2. Choose `AR-SINGLE` vs `AR-SWARM`

| Profile | Workers | When to Use |
| --- | --- | --- |
| `ar-single` (`AR-SINGLE`) | `1` | Fast single-lane baseline check, deterministic serial debugging, or a tight USD budget (`<= $2`). |
| `ar-swarm` (`AR-SWARM`) | `3`–`5` (up to `32`) | Parallel hypothesis exploration with the `agy-inspired` topology, continuous lane refill (`SwarmRuntimeMachine`), and warm-fork lineage (`fork<-rl-XXXX`). |

- Example: `/launch inkling --experimental` (`ar-swarm`, `workers=5`, `synth/inkling-2-mini`) or `launch_run(target="local", profile="ar-swarm", experimental=true, ...)`.

## 3. Choose Sandbox Backend (`docker` vs `modal`)

- `docker` (default): `$0` sandbox billing; host CPU (~90%) and RAM (~82%) are divided across `workers`. Best when local Docker/OrbStack is healthy and `workers <= 5` (image builds fit locally).
- `modal`: Remote isolated containers (`4.0` CPUs / `8192` MiB default for `isolated/worker`), billed via `modal billing report` (`cpu_usd`, `memory_usd`, `network_usd`). Use when scaling worker fan-out past local cores. Never stop or modify protected Shoal apps (`laguna-vllm`, `laguna-xs-vllm`, `laguna-xs-h100-vllm`, `shoal-vllm`).
- `boat`: Metered ephemeral VM (`boatctl`) only for Linux Docker-in-VM overflow.

## 4. Select Model & Reasoning Effort

Only approved providers are accepted: ChatGPT via the official Codex subscription, Synth, Gemini via the signed-in `agy` (Antigravity CLI) subscription, Morph, and Reflection. Any other provider (including OpenRouter, Anthropic, and the OpenAI API) is refused with `provider_not_approved`.

| Route | Models | Cost / Notes |
| --- | --- | --- |
| `synth` / Shoal | `synth/inkling-2-mini`, `synth/inkling-2-mini-dedicated` | `$0.10`/`$0.15` in, `$0.01`/`$0.015` cached, `$0.40`/`$0.60` out per 1M tokens; high prefix-cache hit rate via `/login` or `SYNTH_API_KEY`. |
| `morph` | `morph/morph-dsv41flash`, `morph/morph-kimik31`, `morph/morph-glm53-744b` | Requires `MORPH_API_KEY`; `morph-dsv41flash` (`$0.12`/`$0.008`/`$0.80`) is the fast default for high-throughput loops. |
| `codex` (ChatGPT subscription) | `codex/gpt-5-mini`, `codex/gpt-6.1-terra` | Requires a signed-in ChatGPT Codex subscription. Never use disallowed `gpt-6.1-sol` / `gpt-6.2-sol`. |
| `gemini-subscription` | `gemini-4-*` models through the signed-in `agy` CLI | No Gemini API key, Vertex AI or batch route. |
| `reflection` | `reflection/auto` | Requires `REFLECTION_API_KEY`. |

- Set `reasoning_effort` (`low | medium | high | xhigh`) via `launch_run(..., reasoning_effort=...)` or `/effort <level>`:
  - `low` / `medium`: high-volume swarm exploration and quick smokes.
  - `high` / `xhigh`: stubborn tasks, tie-breaking, or root-cause synthesis.

## 5. Arm Temper Boxes Immediately After Launch

Do **not** poll `inspect_run` in a busy loop after `launch_run`. Report the `run_id` and immediately arm these four Temper Boxes (`cooldown_seconds >= 15` and `max_fires >= 1` whenever `wake_agent` is enabled):

1. **`stall_watchdog`**: Params `{"stall_seconds": 180.0}` (default `120.0`, `cooldown_seconds: 60`, `max_fires: 5`); wakes `pi_agent` if an active run makes no progress before hitting `plateau_seconds_max = 900`.
2. **`champion_watch`**: Params `{"min_delta": 0.0}` (`cooldown_seconds: 15`, `max_fires: 5`); fires on strict `best_score` improvement so you can inspect `%Δ` and noise-floor confidence (`× noise`).
3. **`slot_telemetry`**: Live panel (`render_panel`, `{"max_rows": 8}`); renders per-slot rows (`turns`, compact tokens, `cached%`, `public_score`, `cost_usd`, `last_action`) from `live_slots`.
4. **`completion_wake`**: Params `{"states": ["completed", "failed", "cancelled", "partial"]}`, `max_fires: 1`; fires once when the run reaches a terminal state with final score and `spent_usd/cap_usd`.
