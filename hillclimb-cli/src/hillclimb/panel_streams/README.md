# Visual panel stream events

A publication is a JSON object with `stream_id`, `event_id`, `kind`, and `payload`.
A stream ID has the form `source:local_id`, for example
`benchmark:banking77/run-4`. A journal event adds the positive integer `cursor`,
the authenticated `producer_id`, `observed_at` in Unix epoch seconds, and
`schema_version` set to `hillclimb.stream-event.v1`.

| Kind | Required payload fields | Optional payload fields |
| --- | --- | --- |
| `progress` | `completed`, `unit` | `total`, `label` |
| `measurement` | `objective_id`, `value`, `unit`, `split`, `measurement_kind`, `evidence_id` | `candidate_id`, `seed_id`, `cohort`, `availability` |
| `candidate` | `candidate_id`, `parent_revision`, `candidate_revision`, `phase` | `hypothesis`, `lane`, `decision`, `artifact_id`, `diff_artifact_id` |
| `artifact` | `artifact_id`, `title` | `media_type`, `content`, `sha256` |
| `phase` | `state` | `label` |
| `derived` | `box_id`, `box_revision`, `value`, `source_stream_id`, `source_cursor` | |
| `extension` | `schema_id`, `data` | |

Text and identifiers are strings. Progress counts are nonnegative numbers, and
`completed` cannot exceed a supplied `total`. Measurement values are finite
numbers. An unavailable measurement includes `"availability": "unavailable"`
and `"value": null`. The other explicit availability values are `observed`,
`provisional`, and `stale`. The optional artifact `sha256` is a lowercase
hexadecimal digest. Artifact `content` preserves inline UTF-8 text such as
candidate source code and also accepts structured JSON. A candidate can reference
both its source code using `artifact_id` and a unified diff using
`diff_artifact_id`. The run publisher generates the diff when both policy
outputs are available within the inline limit and match their declared revisions.
Derived box revisions
and source cursors are positive integers. Derived `value` and extension
`data` accept bounded JSON.

The producer and journal boundaries both reject unknown fields, except inside
fields declared to accept arbitrary JSON. Publications are limited to 64 KiB of
compact UTF-8 JSON, 2,048 JSON nodes (including object keys), and depth 12
with the envelope at depth 0. Each string is limited to 16 KiB of UTF-8,
identifiers to 256 characters, and integers to the interoperable JSON range of
±(2⁵³ − 1). Journal validation allows additional space for observation metadata.

Python callers use `validate_publication` and `validate_stored_event` from
`hillclimb.panel_streams.contracts`. Validation failures expose a stable
`StreamError.code` and a field-oriented `StreamError.message`. From
`hillclimb-cli/`, run `PYTHONPATH=src python -m pytest tests/test_panel_stream_contracts.py`
to verify the contract.

The service assigns the cursor at durable commit. A bootstrap returns one
scoped snapshot and its cursor, and `follow` resumes after that cursor.
Heartbeats keep the connection active and carry no journal position.
Publish retries with the same stream, event ID, and payload return the
original cursor. Producer tokens can publish to their assigned streams.
The stream service grants no authority over gateway launches, promotions,
or accounting.

Temper publishes display status as `hillclimb.temper-status.v1` extension
events. Status includes the box ID, revision, state, input stream and
cursor, and a typed error code when present. Cursor zero represents a box
that has yet to consume input. A status update and a measurement output
are separate receipts. Both renderers show pending and error statuses, and
an update on one source leaves the other sources' observations intact.
