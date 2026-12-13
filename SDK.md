# Hillclimb Python SDK Guide (`import hillclimb as hc`)

The `synth-hillclimb` Python SDK (`hillclimb-cli/src/hillclimb/`, zero `litellm` dependency) exposes a clean ~25-symbol declarative surface built around **`Program`** (`Lever` + `Sensor`), **`RunRequest`** (`synth.run.request.v2`), **`hc.plan()`** (`ResolvedRunPlan`), **`hc.start()`** (`Campaign`), and **`hc.optimize()`** (`RunReceipt`).

---

## 1. Core Verbs & Nouns

- **Verbs:**
  - `hc.plan(request, *, overrides=None, program=None)` → `$0` Stage A admission preflight & engine/topology/schedule resolution (`ResolvedRunPlan`, refuses invalid/infeasible requests with RFC 9457 `RequestRefusalError`).
  - `hc.start(request)` → Launches an asynchronous `Campaign` handle over `RunRequest` v2 (or compiled daemon config).
  - `hc.optimize(request_or_seed, ...)` → Blocking optimization returning an immutable **`RunReceipt`** (`synth.run.receipt.v2`) in declarative `RunRequest` mode (or `OptimizationResult` with `.to_receipt()` in convenience keyword mode).
- **6 Orthogonal `RunRequest` Pillars:**
  1. `Objectives` (`goal`, `primary`, `metrics: tuple[ObjectiveMetric, ...]`, `aggregation`, `scoring`)
  2. `Constraints` (`routing: RoutingConstraints` w/ `AllowOnly` / `Exclude`, `domicile`, `write_mask: WriteMask`, `sandbox: SandboxConstraints`, `candidate: CandidateConstraints` w/ `SensorConstraint` + `FormatConstraints`)
  3. `Limits` (`cost_usd_max`, `llm_cost_usd_max`, `sandbox_cost_usd_max`, `wall_time_seconds_max`, `tokens_max`, `evaluations_max`, `plateau_seconds_max`, `requests_per_minute_max`, `evaluations_concurrent_max`, `per_resource`)
  4. `Preferences` (`posture`: `fast` | `frugal` | `balanced` | `max_reward`, `tradeoffs: Tradeoffs(reward, cost, time)`, `explore_bias`, `marginal_usd_per_point_max`, `risk_tolerance`, `guidance`)
  5. `Affordances` (`target`: `CallbackTarget` | `ContainerTarget` | `HarborTarget` | `WorkspaceTarget`, `compute`, `context`, `skills: SkillAffordances`, `tools`, `lineage`)
  6. `Communication` (`question_mode`: `autonomous` | `ask_nonblocking` | `pause_on_question`, `questions_max`, `question_timeout_seconds`, `on_question_timeout`, `allow_steering`, `reporting_level`, `include_research_log`)
- **Quarantined Benchmark Escape Hatch:** `ExecutionOverride` (`engine_family`, `algorithm`, `topology`, `workers`, `model_pool`, `sandbox_placement`, `allow_topology_skill_override`) — validated fail-closed against `Constraints` and `Limits`, setting `plan.is_pinned_override = True`.
- **Online Serving Namespace:** `from hillclimb.online import OnlineClient`.

---

## 2. Declarative `RunRequest` + `hc.plan` + `hc.optimize`

### Check a request file before launching

Use `hc.load_run_request` to load a JSON or TOML request. Call `hc.plan` to check
admission without starting a search. Save `plan.to_dict()` for an accepted plan
or `error.to_problem_dict()` for a typed refusal.

```python
import json
from pathlib import Path

import hillclimb as hc

try:
    request = hc.load_run_request(Path("run-request.json"))
    result = hc.plan(request).to_dict()
except hc.RequestRefusalError as error:
    result = error.to_problem_dict()

print(json.dumps(result, indent=2))
```

### Run a local callback

Install `synth-hillclimb[server]` for the local callbacks in this example.

```python
import hillclimb as hc
from hillclimb.request import CandidateConstraints

def evaluate(policy: dict[str, str], row: dict) -> dict:
    ok = float(row["label"] in policy["router"].lower())
    return {"score": ok, "metrics": {"compile_ok": 1.0}}

req = hc.RunRequest(
    execution_mode="live",
    random_seed=7,
    objectives=hc.Objectives(
        goal="Maximize intent accuracy subject to compile_ok == 1.0",
        primary="reward",
    ),
    constraints=hc.Constraints(
        routing=hc.RoutingConstraints(providers=hc.AllowOnly(("morph", "chatgpt"))),
        write_mask=hc.WriteMask(
            mutable_levers=("router",),
            locked_levers=("safety_guardrails",),
            allow_harness=False,
        ),
        candidate=CandidateConstraints(
            sensors=(
                hc.SensorConstraint(
                    constraint_id="must-compile",
                    sensor_id="compile_ok",
                    comparator=hc.Comparator.EQ,
                    threshold=1.0,
                ),
            ),
        ),
    ),
    limits=hc.Limits(cost_usd_max="2.50", wall_time_seconds_max=600, evaluations_max=50),
    preferences=hc.Preferences(
        posture=hc.Posture.BALANCED,
        guidance=(hc.Guidance(id="concise", text="Keep routing rules deterministic."),),
    ),
    affordances=hc.Affordances(
        target=hc.CallbackTarget(
            seed_policy={"router": "Route the request.", "safety_guardrails": "Never leak PII."},
            evaluate=evaluate,
            train=[{"label": "billing"}],
            validation=[{"label": "cards"}],
        ),
    ),
    communication=hc.Communication(question_mode=hc.QuestionMode.AUTONOMOUS),
)

plan = hc.plan(req)
assert plan.field_sources["limits.cost_usd_max"].value == "caller_explicit"

def propose(_context: dict) -> dict[str, str]:
    return {"router": "Route billing or cards."}

receipt = hc.optimize(req, proposer=propose)
assert receipt.best_score == 1.0
assert receipt.spent_usd_micros.state == "measured"
assert receipt.spent_usd_micros.value == 0
print(receipt.champion_policy_id, receipt.best_score)
```

> **Exact Decimal Money:** All USD caps (`cost_usd_max`, `marginal_usd_per_point_max`) accept decimal strings (`"2.50"`), `Decimal`, or integer dollars (`2`) and reject binary `float` (`RequestRefusalError(code="float_money_forbidden")`).

### Reporting proposer usage and candidate rejections (experimental AR)

An AR proposer is called as `propose(slot, incumbent, state, step)`, where
`incumbent` maps each lever to its current text. A one-argument
`propose(incumbent)` is also accepted and receives a copy of `incumbent`.
Hillclimb checks the signature once, before launch; any other signature is
refused with `RequestRefusalError(code="proposer_signature_invalid")` before
anything is evaluated. A `TypeError` raised inside the proposer settles that
attempt as failed and is never retried. It may return a mapping or
string as before. To report what the proposal cost, return
`hc.AutoresearchProposal` instead. GEPA proposers do not accept it.

```python
def propose(slot, incumbent, state, step) -> hc.AutoresearchProposal:
    reply = call_my_model(incumbent)  # your own provider call
    if reply.refused:
        # No candidate is evaluated. The charge is still settled.
        return hc.AutoresearchProposal(None, charge_micros=reply.charge_micros, refusal=reply.reason)
    return hc.AutoresearchProposal(
        {"router": reply.text},
        input_tokens=reply.input_tokens,
        cached_tokens=reply.cached_tokens,  # included in input_tokens
        output_tokens=reply.output_tokens,
        charge_micros=reply.charge_micros,  # None when the provider did not report a charge
    )
```

- Give exactly one of `candidate` or `refusal`. Token counts and
  `charge_micros` are nonnegative integers or `None`.
- A reported `charge_micros` is authoritative. A reported `0` stays `0` and is
  never re-estimated from tokens. With tokens and no charge, Hillclimb estimates
  the charge from the route's price. With neither, the spend is unknown, and a
  metered route stops with `spend_unknown`; it is never counted as $0.
- Proposal usage is added to any usage the evaluation reports itself. If the
  evaluation's own charge is unknown, the slot's charge stays unknown.
- A refusal settles as a `rejected` attempt whose summary reads
  `Proposal refused: <reason>`. It is not a disqualified candidate and does not
  count as an evaluation.

Inside a `CallbackTarget` `evaluate` function, raise
`hc.CallbackCandidateRejected("reason")` when the evaluation ran and declined
this candidate, for example on a compile error. The attempt settles as
`rejected` and the incumbent is kept. Any other `ValueError`, `TypeError` or
`RuntimeError` settles as `failed`, an evaluation failure rather than a
candidate outcome.

---

## Launch and reconnect through a local gateway

Use a JSON or TOML `RunRequest` for a workspace target registered with your
local gateway. Keep a private `gateway.json` from the gateway operator with
`gateway_url` (a loopback origin), `api_token` (the scoped bearer),
`fixture_sha256` (the verified digest of the registered fixture), and
`run_store` (the local directory that holds run artifacts). Use those exact
settings for launch and replay. Keep the token out of receipts and logs.

Save this as `launch.py`. Run `python launch.py request.json first saved.json`
from the directory containing `gateway.json`. Use a unique key for each new run.

```python
import json
from pathlib import Path
import sys

import hillclimb as hc

request_path, key, receipt_path = sys.argv[1:]
settings = json.loads(Path("gateway.json").read_text())
gateway = {name: settings[name] for name in ("gateway_url", "api_token", "fixture_sha256")}
request = hc.load_run_request(request_path)
admission = hc.launch_local(request, idempotency_key=key, **gateway)
replayed = hc.launch_local(request, idempotency_key=key, **gateway)
assert replayed == admission
Path(receipt_path).write_text(json.dumps({
    "run_id": admission.run_id,
    "run_uuid": str(admission.run_uuid),
    "request_sha256": admission.request_digest_sha256,
    "key": key,
}))
```

Use the same request and key to reconcile an uncertain admission. Wait for the
run to settle, then save the next example as `inspect_run.py` and run
`python inspect_run.py saved.json` in a fresh process. Use the UUID to attach
and the public run ID to locate and cite the artifact. The reported reason is
an outcome of the attempt. The research log records the rejection reason while
the event stream carries the attempt IDs. Cite a line only when the reason
identifies one event and one log row. Compare settled scores only when the runs
share the same objective and direction.

```python
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import hillclimb as hc

saved = json.loads(Path(sys.argv[1]).read_text())
settings = json.loads(Path("gateway.json").read_text())
run_dir = Path(settings["run_store"]) / saved["run_id"]
campaign = hc.Campaign.attach(saved["run_uuid"], directory=run_dir)
print(json.dumps(campaign.status()))
log = (run_dir / "research_log.jsonl").read_bytes()
rejections = [item.envelope for item in campaign.events()
              if item.envelope.get("eval_status") == "rejected"]
reason_counts = Counter(event["rejection_reason"] for event in rejections)
for event in rejections:
    reason = event["rejection_reason"]
    matches = [number for number, line in enumerate(log.splitlines(), start=1)
               if json.loads(line).get("meta", {}).get("rejection_reason") == reason]
    result = {key: event[key] for key in
              ("attempt_id", "candidate_id", "settlement_id", "rejection_reason")}
    if len(matches) == 1 and reason_counts[reason] == 1:
        result.update(ref=f'{saved["run_id"]}/research_log.jsonl#L{matches[0]}',
                      sha256=sha256(log).hexdigest())
    else:
        result["citation_status"] = "ambiguous" if matches else "missing"
    print(json.dumps(result))
```

To adapt, save this as `adapt.py`. Run `python adapt.py request.json 42 adapted.json`
with the winning request and a new seed. Keep `adapted.json` alongside the
original request so relative paths still resolve.

```python
from dataclasses import replace
import json
from pathlib import Path
import sys

import hillclimb as hc

request_path, seed, output_path = sys.argv[1:]
request = hc.load_run_request(request_path)
adapted = replace(request, random_seed=int(seed))
Path(output_path).write_text(json.dumps(hc.run_request_to_dict(adapted)))
```

Run `python launch.py adapted.json adapted-1 adapted-receipt.json` with a fresh
key and reconnect with the new receipt.

---

## 3. One-Call Convenience Wrapper & Compatibility Adapters

For quick scripts, `hc.optimize(seed=..., evaluate=..., train=..., val=..., cost_usd_max="1.00", posture="balanced")` compiles into a `RunRequest` under the hood and uses live execution. For deterministic local tests, pass Python evaluation and proposer callbacks; Hillclimb serves the callbacks locally and runs the real optimizer through the daemon. Zero-import DSPy and `gepa-ai` adapters remain available under `hillclimb.compat.dspy` and `hillclimb.compat.gepa_ai`. (The `gepa-ai` adapter runs native GEPA; `gepa-ai` as a Hillclimb algorithm is not shipped in 0.3.1.)

## 4. Release status, experimental opt-in and providers (0.3.1)

GEPA is the supported default. AR-single (`autoresearch`) and AR-swarm
(`autoresearch-swarms`) are experimental. They run on the pinned Temper machine,
and there is no efficacy or uplift claim.

- `hc.optimize(..., algo="autoresearch", experimental=True)` opts in for the
  one-call wrapper.
- For `hc.plan`, set the opt-in on the request with
  `hc.RunRequest(..., experimental=True)`. For a declarative request passed to
  `hc.start`, use the request field or pass `hc.start(request, experimental=True)`.
- Without the opt-in, AR is refused with `experimental_opt_in_required`.
- `algo="mipro"` and other unshipped algorithms are refused with
  `algorithm_not_shipped`. AR wave topologies are refused with
  `topology_not_temper_backed`.
- Proposer and role routes must use an approved provider: ChatGPT via the
  Codex subscription, Synth, Gemini via the `agy` subscription
  (`gemini-subscription`, any `gemini-*` model that `agy models` lists), Morph or Reflection. Others,
  including Gemini API keys (`gemini`, `google`) and Vertex AI, are refused
  with `provider_not_approved`. In release builds `hc.plan` applies the same
  check to `RoutingConstraints`: a constraint that allows only unapproved
  providers is refused with `provider_not_approved`. `hc.plan` also checks
  `execution_override.model_pool` against the approved list.


## Synth Containers v0.5 direct rollout API

The Python SDK and the Rust `hillclimb_targets::ContainerTarget` expose
`submit_rollout_v2`, `read_rollout_v2`, and `rollout_events_v2`. Calling these methods selects
the v2 rollout protocol. The target’s `/program` version describes its optimizer program.
A prepared-policy optimization campaign still requires publication, preparation and readback
of its actual policy revision.

```python
from hillclimb.sdk import ContainerTarget

target = ContainerTarget(base_url)
receipt = target.submit_rollout_v2(request)
rollout_id = receipt["rollout_id"]
page = target.rollout_events_v2(rollout_id, after=0, limit=100)
while page["cursor"]["has_more"]:
    process_events(page["events"])
    page = target.rollout_events_v2(rollout_id, after=page["cursor"]["next"], limit=100)
process_events(page["events"])
```

`reward_info.outcome_reward` can be zero or null. The reward block can be absent while a
rollout is in progress. The response must include `status`, `success_status`, and
`trace_correlation_id`. A missing `success_status` raises
`ContainerRolloutError(code="invalid_or_missing_success_status")` in Python and
`TargetError::Protocol` with the same detail in Rust. The event reader preserves the
producer’s cursor and checks the rollout identity and sequence progression before returning
each page. After consuming a page, persist its cursor before resuming a disconnected reader.

The shared v2 vectors in `protocols/fixtures/containers-v2/wire.json` match the
`synth-containers` 0.5.0 candidate wheel with SHA-256
`4180084e800b06f9bf5024e1451abdab3f7655c48e539d0f2e52f327647cc99a`
from producer commit `de9c671798cc8209ff98f454d33ce22ea5a8c5b8`.

Responses from `synth-containers serve` 0.5.0 (wheel `cedd1574…`, tested on
December 7, 2026) omit `success_status` and `trace_correlation_id` and are
refused. GEPA against `synth-containers serve` 0.5.0 is not supported in 0.3.1;
the fix belongs in Synth Containers. The qualified container target for GEPA is
the `hillclimb init container` starter, which speaks `next_rollout_update.v1`.
Admission refuses targets without that capability with
`target_capability_missing`.

## HarborTarget (local Harbor tasks)

`HarborTarget(workspace=..., tasks={task_id: {"agent_image": ..., "verifier_image": ..., "split": "train"}})`
runs each rollout as an agent container followed by an isolated verifier container
(`--network none`). The optional `split` key (`train`, `val`, or `test`) assigns the task to a
split when `optimize` gets no explicit `train`/`val` IDs. The SDK consumes `split`; it is not
sent to the daemon.

Each rollout's agent inference goes through a Hillclimb metering proxy. The agent receives its
base URL and a scoped bearer token, and the proxy's per-request ceiling equals the rollout ceiling
(`min($0.025, cap / max(4, 2 * rollout_parallelism))`). If you pass an explicit `rollout_proxy`
whose `request_ceiling_micros` is above that ceiling, the launch is refused before the daemon
starts, with `harbor_proxy_ceiling_exceeds_rollout`.

Agent images must meet two requirements:

- **Make at least one request through the metering proxy.** If a rollout's agent returns without
  any request through its proxy, Hillclimb cannot prove that it spent nothing. The run then fails
  with `provider-backed effect returned without a request through its metering proxy`.
- **On the ChatGPT subscription route, call `/v1/chat/completions`.** The proxy converts these
  requests to the Responses API and settles them at a known subscription price of $0. A direct
  `/v1/responses` call has no wire cost, so it is held in doubt (`wire cost unavailable`).

A verifier that runs and exits non-zero is a known outcome, not a candidate score. The rollout
settles as a typed no-measurement (`trace.no_measurement.code = "harbor_verifier_failed"`) and
is charged only the agent usage that the proxy metered. Optimizers skip it. If a verifier keeps
crashing, the infra bound stops the run with `infra_unavailable: ...; last: harbor_verifier_failed`.
