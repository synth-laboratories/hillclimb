---
name: temper-panel-visuals
description: Build and verify live Hillclimb visuals for optimizer runs, ad hoc evals, and Temper outputs in the TUI, Rex, or a browser.
tags: [temper-box, fleet, visuals, stream-panels, rex, tui, browser]
---

# Temper Panel Visuals

Choose the question the panel should answer while the work is happening.
Lead with the current run phase, active candidate or progress, and the
latest decision supported by evidence. Put full IDs and verbose evidence
in the selected detail view. Include the Temper boxes that contribute data
so their revision, value, and source cursor can be inspected.

## Stream-backed panels

1. Call `list_panel_streams` for source-qualified IDs and the event catalog.
   Use `watch_run_stream` for a gateway run visible in the fleet. For a shell
   pipeline, read the `hillclimb stream publish --help` contract and emit
   structured measurements or progress under stable event IDs.
2. Bind only the streams needed for this question. Use ordered `views` to
   prioritize `timeline`, `evidence`, or `measurements`. Choose a few columns
   that fit the pane and preserve candidate and parent revision identities.
   Keep public, provisional, held-out, and unavailable evidence explicit.
   Include a pinned policy diff and matched-seed count when the sources have
   them. Compare candidates only when their objective, split, and cohort
   match.
3. Call `preview_stream_panel` with the current expected revision (zero for
   creation). Inspect the rendered draft and commit the exact definition with
   the returned digest. If a concurrent edit changed the revision, read the
   new revision and preview again.
4. Call `open_stream_panel` for the requested surface. Use a Rex split for a
   persistent compact view and the browser for linked charts, longer diffs,
   or several streams. Call `capture_stream_panel` and check the revision,
   source cursor, and selected evidence. When opening a browser, also check
   that chart and table selections agree on a candidate.

## Existing Temper Boxes

If the operator uses run-local cards or the fleet panel, use
`list_temper_box_templates`, `create_temper_box` or `manage_temper_box`,
and `show_panel`. Verify the displayed feeder status with `capture_panel`.
Apply edits with the current box revision and include completed runs when
the view needs to preserve the outcome.
