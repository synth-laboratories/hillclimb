---
name: temper-box-recipes
description: Compose Temper Box watchers, wakeups, and live visual panels with pi_agent vs ar_worker ownership rules and CAS revision edits.
tags: [temper-box, watchers, wakeups, panels, stall-watchdog, champion-watch, budget-guard, cas-revision]
---

# Temper Box Recipes (Watchers, Wakeups & Live Visual Panels)

Use Temper Boxes (`MAX_TEMPER_BOXES = 64` per run) for event-driven monitoring and dense live TUI panels instead of polling loops.

## 1. Watchers & Wakeups

Every box with `wake_agent` enabled **must** enforce `cooldown_seconds >= 15` (`MIN_WAKE_COOLDOWN_SECONDS`) and `max_fires >= 1` (default `5`), transitioning cleanly through `armed -> triggered -> cooldown -> exhausted/completed`.

| Template | Params & Defaults | Actions & Purpose |
| --- | --- | --- |
| `stall_watchdog` | `{"stall_seconds": 120.0}`, `cooldown_seconds=60`, `max_fires=5` | `notify_user`, `wake_agent` when an active run makes no progress for `stall_seconds`. |
| `champion_watch` | `{"min_delta": 0.0, "direction": null, "baseline_score": null}`, `cooldown_seconds=15`, `max_fires=5` | `notify_user`, `wake_agent` when `best_score` strictly improves over prior champion. |
| `budget_guard` | `{"threshold_pct": 80.0, "threshold_usd": null}`, `cooldown_seconds=60`, `max_fires=5` | `notify_user`, `wake_agent` when measured `spent_usd` crosses `%` of `cap_usd` or USD threshold. |
| `completion_wake` | `{"states": ["completed", "failed", "cancelled", "partial"]}`, `cooldown_seconds=15`, `max_fires=1` | `notify_user`, `wake_agent` once on terminal state, then marks box `completed`. |
| `plateau_watch` | `{"window": 5, "min_improvement": 0.005}`, `cooldown_seconds=60`, `max_fires=5` | `notify_user`, `wake_agent` when trailing scored experiments fail to improve. |
| `predicate_watch` | `{"field": "...", "op": "gt|gte|lt|lte|eq|ne|contains|in", "value": ...}` | Safe zero-`eval` comparison over allowlisted `RunObservation` fields (`notify_user`). |

## 2. Live Visual Panels (`render_panel`)

Use the `temper-panel-visuals` skill for fleet layouts, terminal observations, live edits, and render verification.

| Template | Params | Output |
| --- | --- | --- |
| `metric_sparkline` | `{"max_points": 24, "metric": null}` | Live Unicode sparkline (`▁▂▃▄▅▆▇█`) of scored experiments with best/latest summary. |
| `slot_telemetry` | `{"max_rows": 8}` | Per-slot rows (`turns`, tokens, `cached%`, `public_score`, `cost_usd`, `last_action`). |
| `budget_burn` | `{"bar_width": 20}` | Live USD progress bar, burn %, remaining cap, and total tokens (`—` if unmeasured). |
| `custom_card` | `{"fields": [{"label": "Best", "field": "dev_score"}, ...]}` (max `16`) | Operator-curated key/value card over allowlisted `RunObservation` fields or scalars. |

## 3. Ownership Rules (`pi_agent` vs `ar_worker`)

- **`pi_agent` (`OwnerKind.PI_AGENT`)**: Owns operator cockpit watchers (`stall_watchdog`, `champion_watch`, `budget_guard`, `completion_wake`, `plateau_watch`) and operator-curated `metric_sparkline` / `custom_card` panels.
- **`ar_worker` (`OwnerKind.AR_WORKER`)**: Owns worker/slot-emitted telemetry and `slot_telemetry` / lane diagnostic boxes.
- **Single-writer rule**: Never mutate or delete an `ar_worker`-owned box from `pi_agent` (and vice versa); create a companion `pi_agent` box or inspect the worker's output instead.

## 4. CAS Revision Edits

- Each `TemperBoxState` carries a monotonic integer `revision` (`>= 1`).
- Pass `expected_revision` equal to the box's current `revision` on every parameter edit, pause/resume, or removal.
- On a revision mismatch (`409` / CAS conflict), re-read the box state to observe the latest `revision` and `updated_by` before retrying—never blind-overwrite.
