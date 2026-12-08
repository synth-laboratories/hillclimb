"""Project scaffolding templates (`hillclimb init`) and agent skill installer (`hillclimb skill install`)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Mapping

from .logs import PreflightError

__all__ = [
    "InitResult",
    "SKILL_MARKDOWN",
    "SkillInstallResult",
    "TEMPLATE_NAMES",
    "TemplateKind",
    "init_project",
    "install_skill",
]


class TemplateKind(StrEnum):
    """Supported starter templates for `hillclimb init`."""

    PYTHON = "python"
    DSPY = "dspy"
    GEPA_AI = "gepa-ai"
    CONTAINER = "container"
    HARBOR = "harbor"


TEMPLATE_NAMES: tuple[str, ...] = tuple(item.value for item in TemplateKind)


@dataclass(frozen=True, slots=True)
class InitResult:
    """Receipt returned by `init_project`."""

    template: TemplateKind
    directory: Path
    files: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "template": self.template.value,
            "directory": str(self.directory),
            "files": list(self.files),
        }


@dataclass(frozen=True, slots=True)
class SkillInstallResult:
    """Receipt returned by `install_skill`."""

    directory: Path
    skill_path: Path
    bytes_written: int

    def to_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "skill_path": str(self.skill_path),
            "bytes_written": self.bytes_written,
        }


# Starters run as generated: the proposer is the ChatGPT subscription (Codex sign-in) on the
# planner catalog's cheapest fast OpenAI model, read from the catalog, not hard-coded. The
# `chatgpt/` model prefix selects the provider; an explicit `provider = "chatgpt"` would
# become a constraints.routing filter that no catalog entry satisfies.
def _starter_proposer_model() -> str:
    from .request.planner_model_catalog import DEFAULT_MODEL_CATALOG

    fast = [c for c in DEFAULT_MODEL_CATALOG if c.provider == "openai" and c.tier == "fast"]
    return min(fast, key=lambda c: c.relative_cost).model_id.split("/", 1)[1]


_PYTHON_TOML = """schema_version = "hillclimb.optimizer.v1"
algorithm = "gepa"
seed = 1
minibatch = 4

[proposer]
model = "chatgpt/{proposer_model}"

[proposer.guidelines]
format = "structured_markdown"
max_chars = 4000
rules = [
  "Keep instructions deterministic and directly actionable.",
  "Preserve the required output format.",
]

[scoring]
mode = "verifier"

[scoring.verifier]
kind = "python_callback"
weight = 1.0

[stop]
cap_usd = 5.0
plateau_seconds_max = 600
"""

_PYTHON_STARTER = '''"""Minimal Python Hillclimb optimization starter (native proxy metering)."""

from __future__ import annotations


def evaluate(policy: dict[str, str], row: dict[str, str]) -> tuple[float, str]:
    """Score one candidate policy against one training or validation example."""
    instructions = policy.get("stage2_system", "")
    expected = row["expected"]
    prediction = row["expected"] if expected.lower() in instructions.lower() else ""
    score = 1.0 if prediction == expected else 0.0
    feedback = "matched expected answer" if score == 1.0 else f"missed expected={expected!r}"
    return score, feedback


def dataset() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    train = [{"id": f"train-{i}", "expected": "approve"} for i in range(4)]
    val = [{"id": f"val-{i}", "expected": "approve"} for i in range(4)]
    return train, val


def main() -> None:
    import hillclimb

    train, val = dataset()
    result = hillclimb.optimize(
        seed={"stage2_system": "Return a concise decision."},
        evaluate=evaluate,
        train=train,
        val=val,
        config="optimizer.toml",
    )
    print("Champion:", result)


if __name__ == "__main__":
    main()
'''

_DSPY_TOML = """schema_version = "hillclimb.optimizer.v1"
algorithm = "gepa"
seed = 1
minibatch = 4

[proposer]
model = "chatgpt/{proposer_model}"

[proposer.guidelines]
rules = [
  "Keep signature instructions clear and grounded in the training feedback.",
]

[policy.write_mask]
mutable_levers = ["predictor"]

[stop]
cap_usd = 5.0
plateau_seconds_max = 600
"""

_DSPY_STARTER = '''"""Minimal DSPy-compatible Hillclimb starter (native metering, zero external proxy)."""

from __future__ import annotations

from dataclasses import dataclass

from hillclimb.compat.dspy import GEPA


@dataclass
class ClassifierSignature:
    instructions: str


class ClassifierModule:
    """Drop-in student module whose `signature.instructions` is optimized by Hillclimb."""

    def __init__(self, instructions: str) -> None:
        self.signature = ClassifierSignature(instructions=instructions)

    def __call__(self, text: str) -> str:
        instr = self.signature.instructions.lower()
        return "yes" if "priority" in instr and "urgent" in text.lower() else "no"


def metric(example: dict[str, str], prediction: str) -> float:
    return 1.0 if prediction == example["label"] else 0.0


def main() -> None:
    trainset = [
        {"id": "t0", "text": "Urgent outage report", "label": "yes"},
        {"id": "t1", "text": "Routine weekly update", "label": "no"},
    ]
    valset = [
        {"id": "v0", "text": "Urgent escalation", "label": "yes"},
        {"id": "v1", "text": "General announcement", "label": "no"},
    ]
    optimizer = GEPA(metric=metric, config="optimizer.toml")
    compiled = optimizer.compile(
        ClassifierModule("Classify incoming messages."),
        trainset=trainset,
        valset=valset,
    )
    print("Compiled instructions:", compiled.signature.instructions)


if __name__ == "__main__":
    main()
'''

_GEPA_AI_TOML = """schema_version = "hillclimb.optimizer.v1"
algorithm = "gepa"
seed = 1
minibatch = 4

[proposer]
model = "chatgpt/{proposer_model}"

[proposer.guidelines]
rules = [
  "Address concrete failures surfaced by the minibatch evaluator.",
]

[policy.write_mask]
mutable_levers = ["system_prompt"]

[stop]
cap_usd = 5.0
plateau_seconds_max = 600
"""

_GEPA_AI_STARTER = '''"""Minimal gepa-ai-compatible Hillclimb starter (native proxy metering)."""

from __future__ import annotations

from hillclimb.compat.gepa_ai import optimize


def evaluate(candidate: dict[str, str], row: dict[str, str]) -> tuple[float, str]:
    prompt = candidate["system_prompt"]
    score = 1.0 if row["keyword"] in prompt.lower() else 0.0
    return score, f"expected keyword {row['keyword']!r} in system_prompt"


def main() -> None:
    result = optimize(
        seed_candidate={"system_prompt": "Answer accurately and concisely."},
        trainset=[{"id": "t0", "keyword": "concise"}, {"id": "t1", "keyword": "verified"}],
        valset=[{"id": "v0", "keyword": "verified"}],
        evaluator=evaluate,
        config="optimizer.toml",
    )
    print("Best candidate:", result.best_candidate)


if __name__ == "__main__":
    main()
'''

_CONTAINER_TOML = """algorithm_id = "gepa"
cap_micros = 5_000_000
effect_ceiling_micros = 100_000
cache_mode = "off"

[search]
seed = 1
seed_policy = "sha256:a248fff3d9d2ed63eb2bf09cdc4d38be60a3b816b49c3e6c1fee856adbf338c4"
iterations = 8
minibatch = 2
train = ["train-0", "train-1"]
validation = ["val-0", "val-1"]
final_test = ["test-0"]

[search.options]
mode = "adaptive"
reflector = "direct_reflector"
prompt_lever = "stage2_system"
prompt_levers = ["stage2_system"]
minibatch_early_stop = false

[runtime.container]
target_metadata_sha256 = "e80cd51ac0e14b2ab3f2d62312920e6a8c89e53d79ebae7614a3b9ceb6cb2c48"

[runtime.container.seed_policy]
model_route = "default"

[runtime.container.seed_policy.prompts]
stage2_system = "Classify the input accurately and concisely."

[runtime.container.seed_policy.harness]

[runtime.container.seed_policy.environment]

[runtime.container.write_mask]
prompts = true
prompt_fields = ["stage2_system"]
harness = false
environment = false
model_route = false
weights = false

[runtime.container.target]
base_url = "http://127.0.0.1:8090"
timeout_seconds = 30
namespace = "starter"
harness = "prompt_program"
provider = "default"

[runtime.container.target.tasks.train-0]
row_id = "train-0"

[runtime.container.target.tasks.train-1]
row_id = "train-1"

[runtime.container.target.tasks.val-0]
row_id = "val-0"

[runtime.container.target.tasks.val-1]
row_id = "val-1"

[runtime.container.target.tasks.test-0]
row_id = "test-0"

[runtime.container.rollout]
ceiling_micros = 25_000
tokens_max = 8192

[runtime.container.rollout.queue]
slots = 4
requests_per_minute = 300
tokens_per_minute = 2_000_000
proposer_slots = 1
proposer_requests_per_minute = 30
proposer_tokens_per_minute = 500_000

[runtime.container.role]
# The daemon requires a bare 64-hex artifact hash: sha256("starter-container-role-v1").
runtime_revision = "ef58521da9f75daaf29bfefc6724746d5ff061a1148ad06fc33ab831c238fe88"
workspace_manifest_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

[runtime.container.role.agent]
kind = "direct_reflector"
endpoint = "http://127.0.0.1:8091/v1/chat/completions"
model = "default"
timeout_seconds = 30
output_tokens_max = 2048

[runtime.container.role.proxy]
upstream_origin = "http://127.0.0.1:8091"
request_ceiling_micros = 100_000
request_tokens_max = 8192
timeout_seconds = 30

[runtime.container.role.proxy.queue]
slots = 4
requests_per_minute = 300
tokens_per_minute = 2_000_000
proposer_slots = 1
proposer_requests_per_minute = 30
proposer_tokens_per_minute = 500_000
"""

_CONTAINER_STARTER = '''"""Minimal Containers-protocol HTTP target for `hillclimb run --config optimizer.toml`."""

from __future__ import annotations

import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from uuid import uuid4

METADATA = {
    "runtime": {"runtime_id": "hillclimb-starter-container"},
    "policy_revision": {
        "schema_version": "synth.policy-revision.v1",
        "profiles": ["next_rollout_update.v1"],
        "adapters": {"prompt_program": ["config", "prompt_fields"]},
    },
}

_REVISIONS: dict[str, dict[str, str]] = {}
_PREPARED: set[str] = set()
_ROLLOUTS: dict[str, dict[str, object]] = {}


def _sha256(value: object) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TargetHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._send(200, {"status": "ok"})
            return
        if self.path == "/metadata":
            self._send(200, METADATA)
            return
        if self.path.startswith("/rollouts/"):
            parts = self.path.strip("/").split("/")
            rollout_id = parts[1] if len(parts) >= 2 else ""
            item = _ROLLOUTS.get(rollout_id)
            if item is None:
                self._send(404, {"error": "unknown rollout"})
                return
            if len(parts) == 2:
                self._send(
                    200,
                    {
                        "rollout_id": rollout_id,
                        "policy_revision_id": item["policy_revision_id"],
                        "status": "completed",
                    },
                )
                return
            if len(parts) == 3 and parts[2] == "reward":
                self._send(
                    200,
                    {
                        "rollout_id": rollout_id,
                        "reward": item["reward"],
                        "cost_micros": item["cost_micros"],
                        "tokens": item["tokens"],
                    },
                )
                return
            if len(parts) == 3 and parts[2] == "trace":
                self._send(
                    200,
                    {
                        "schema_version": "synth.trace.v5",
                        "rollout_id": rollout_id,
                        "closed": True,
                        "events": [
                            {
                                "event_type": "task.scored",
                                "payload": {
                                    "task_id": item["task_id"],
                                    "reward": item["reward"],
                                    "feedback": item["feedback"],
                                },
                            }
                        ],
                    },
                )
                return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/policy-revisions":
            components = payload.get("components") or {}
            prompt_fields = {
                str(k): str(v) for k, v in (components.get("prompt_fields") or {}).items()
            }
            revision_id = "polrev_" + _sha256(payload)
            _REVISIONS[revision_id] = prompt_fields
            self._send(200, {"policy_revision_id": revision_id})
            return
        if self.path.startswith("/policy-revisions/") and self.path.endswith("/prepare"):
            revision_id = self.path.strip("/").split("/")[1]
            if revision_id not in _REVISIONS:
                self._send(409, {"error": "unknown policy revision"})
                return
            _PREPARED.add(revision_id)
            self._send(
                200,
                {
                    "policy_revision_id": revision_id,
                    "state": "ready",
                    "actual_binding": {"policy_revision_id": revision_id},
                },
            )
            return
        if self.path == "/rollout":
            revision_id = str(payload.get("policy_revision_id", ""))
            task_id = str(payload.get("task_id", ""))
            if revision_id not in _PREPARED:
                self._send(409, {"error": "policy revision not prepared"})
                return
            prompt = _REVISIONS[revision_id].get("stage2_system", "")
            score = 1.0 if "accurate" in prompt.lower() else 0.25
            rollout_id = str(uuid4())
            _ROLLOUTS[rollout_id] = {
                "rollout_id": rollout_id,
                "policy_revision_id": revision_id,
                "task_id": task_id,
                "reward": score,
                "feedback": "accurate keyword present" if score == 1.0 else "missing accurate keyword",
                "cost_micros": 0,
                "tokens": 0,
            }
            self._send(200, {"rollout_id": rollout_id, "policy_revision_id": revision_id})
            return
        self._send(404, {"error": "not found"})

    def _send(self, code: int, body: dict[str, object]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8090), TargetHandler).serve_forever()
'''

_HARBOR_TOML = """algorithm_id = "gepa"
cap_micros = 5_000_000
effect_ceiling_micros = 100_000
cache_mode = "off"

[search]
seed = 1
seed_policy = "sha256:9446e24a25b48d98af6f9b9374e3cda86052ddf41ceb8958f7fab7b826b90372"
iterations = 4
minibatch = 2
train = ["task-train-0", "task-train-1"]
validation = ["task-val-0"]
final_test = ["task-test-0"]

[search.options]
mode = "adaptive"
reflector = "direct_reflector"
prompt_lever = "stage2_system"
prompt_levers = ["stage2_system"]
minibatch_early_stop = false

[runtime.harbor.seed_policy]
model_route = "default"

[runtime.harbor.seed_policy.prompts]
stage2_system = "Complete the workspace task and write the verified result to /workspace/output.txt."

[runtime.harbor.seed_policy.harness]

[runtime.harbor.seed_policy.environment]

[runtime.harbor.write_mask]
prompts = true
prompt_fields = ["stage2_system"]
harness = false
environment = false
model_route = false
weights = false

[runtime.harbor.target]
workspace = "."
timeout_seconds = 120

[runtime.harbor.target.tasks.task-train-0]
agent_image = "hillclimb-agent:latest"
verifier_image = "hillclimb-verifier:latest"

[runtime.harbor.target.tasks.task-train-1]
agent_image = "hillclimb-agent:latest"
verifier_image = "hillclimb-verifier:latest"

[runtime.harbor.target.tasks.task-val-0]
agent_image = "hillclimb-agent:latest"
verifier_image = "hillclimb-verifier:latest"

[runtime.harbor.target.tasks.task-test-0]
agent_image = "hillclimb-agent:latest"
verifier_image = "hillclimb-verifier:latest"

[runtime.harbor.rollout]
ceiling_micros = 25_000
tokens_max = 8192

[runtime.harbor.rollout.queue]
slots = 4
requests_per_minute = 300
tokens_per_minute = 2_000_000
proposer_slots = 1
proposer_requests_per_minute = 30
proposer_tokens_per_minute = 500_000

[runtime.harbor.rollout_proxy]
agent_relay_host = "host.docker.internal"

[runtime.harbor.rollout_proxy.proxy]
upstream_origin = "http://127.0.0.1:8091"
request_ceiling_micros = 100_000
request_tokens_max = 8192
timeout_seconds = 30

[runtime.harbor.rollout_proxy.proxy.queue]
slots = 4
requests_per_minute = 300
tokens_per_minute = 2_000_000
proposer_slots = 1
proposer_requests_per_minute = 30
proposer_tokens_per_minute = 500_000

[runtime.harbor.role]
# The daemon requires a bare 64-hex artifact hash: sha256("starter-harbor-role-v1").
runtime_revision = "e8101d2299980a896f03bc87dd99101dc752bf59fe5aec09036c921e2b12bb59"
workspace_manifest_sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

[runtime.harbor.role.agent]
kind = "direct_reflector"
endpoint = "http://127.0.0.1:8091/v1/chat/completions"
model = "default"
timeout_seconds = 30
output_tokens_max = 2048

[runtime.harbor.role.proxy]
upstream_origin = "http://127.0.0.1:8091"
request_ceiling_micros = 100_000
request_tokens_max = 8192
timeout_seconds = 30

[runtime.harbor.role.proxy.queue]
slots = 4
requests_per_minute = 300
tokens_per_minute = 2_000_000
proposer_slots = 1
proposer_requests_per_minute = 30
proposer_tokens_per_minute = 500_000
"""

_HARBOR_TASK_SPEC = """[task]
name = "sample-harbor-task"
timeout_seconds = 60

[verifier]
command = ["sh", "-c", "test -s /workspace/output.txt"]
network = "none"
"""

_TEMPLATES: Mapping[TemplateKind, Mapping[str, str]] = {
    TemplateKind.PYTHON: {
        "optimizer.toml": _PYTHON_TOML.replace("{proposer_model}", _starter_proposer_model()),
        "optimize.py": _PYTHON_STARTER,
    },
    TemplateKind.DSPY: {
        "optimizer.toml": _DSPY_TOML.replace("{proposer_model}", _starter_proposer_model()),
        "optimize.py": _DSPY_STARTER,
    },
    TemplateKind.GEPA_AI: {
        "optimizer.toml": _GEPA_AI_TOML.replace("{proposer_model}", _starter_proposer_model()),
        "optimize.py": _GEPA_AI_STARTER,
    },
    TemplateKind.CONTAINER: {
        "optimizer.toml": _CONTAINER_TOML,
        "target_server.py": _CONTAINER_STARTER,
    },
    TemplateKind.HARBOR: {
        "optimizer.toml": _HARBOR_TOML,
        "harbor_task.toml": _HARBOR_TASK_SPEC,
    },
}


SKILL_MARKDOWN = """---
name: hillclimb
description: Operate Hillclimb optimization campaigns via the agent-first CLI and MCP server.
---

# Hillclimb Agent Skill

Use `hillclimb` CLI commands or `hillclimb mcp` tools to launch, inspect, steer, fork, and verify optimization runs safely.

## Quick CLI Reference

- Authenticate to Synth Cloud and verify identity:
  `hillclimb login`
  `hillclimb whoami`
- Discover runtime capabilities, algorithms, and providers:
  `hillclimb capabilities --json`
  `hillclimb algorithms --json`
  `hillclimb providers --json`
- Scaffold a starter project (`python`, `dspy`, `gepa-ai`, `container`, `harbor`):
  `hillclimb init python --dir .`
- Validate (`--dry-run` → `hc.plan`) or launch a campaign detached and stream events:
  `hillclimb run benchmarks/autoresearch/requests/classic_agy_inspired.toml --dry-run --json`
  `hillclimb run --config optimizer.toml --detach --json`
  `hillclimb logs -f <run_id> --json`
- Inspect status, reply/steer, pause, resume, or fork a checkpoint slice:
  `hillclimb status <run_id> --json`
  `hillclimb pause <run_id> --op-id <uuid>`
  `hillclimb reply <run_id> "Focus on edge-case parse accuracy" --op-id <uuid>`
  `hillclimb resume <run_id> --live --op-id <uuid>`
  `hillclimb fork <run_id> --destination /abs/path/to/child --proposal`

## Semantic Exit Codes

- `0`: Campaign completed cleanly (or inspect command succeeded)
- `2`: Budget or request cap reached (`paused` on cap / `cap_reached`)
- `3`: Outcome `in_doubt` (pending price confirmation or effect reconciliation)
- `4`: Preflight or configuration error

## MCP Server (`hillclimb mcp`)

Run `hillclimb mcp` over stdio JSON-RPC 2.0 (or `--url http://127.0.0.1:<port>` for an HTTP daemon). `tools/list` exposes 15 bounded tools (`12` `run_*` operator tools + `3` `session_*` TUI attach tools):

- **12 Operator `run_*` tools:**
  - `run_capabilities`
  - `run_launch`
  - `run_get`
  - `run_list`
  - `run_wait`
  - `run_control` (`pause` | `resume` | `cancel` | `update_limits` | `update_labels` | `steer_proposer` | `inject_candidate` | `algo_command`)
  - `run_fork` (`at_seq`, `intervention`, `destination`)
  - `run_messages`
  - `run_events` (`after_seq`, `cursor`, `limit`)
  - `run_failures` (`policy_id`, `limit`; search splits only, `final_test` stays sealed)
  - `run_result`
  - `run_output_read`
- **3 Opt-in TUI `session_*` tools:**
  - `session_list`
  - `session_read_transcript`
  - `session_submit_prompt`
- **Subscribable resources & push events:**
  - Subscribe to `hillclimb://runs/{run_id}/status` and `hillclimb://runs/{run_id}/events` for `notifications/resources/updated`.
  - Read live append-only research logs via `hillclimb://runs/{run_id}/research-log` (Markdown tree) and `hillclimb://runs/{run_id}/research-log.jsonl` (raw JSONL).
  - Read agent skills directly over MCP via `hillclimb://skills/{research-log|hillclimb|autoresearch|autoresearch-swarms}` or invoke `prompts/get` (`hillclimb_research_log_skill`, `hillclimb_operator_skill`).
  - Supply `_meta.progressToken` to receive `notifications/progress` on generation/rollout milestones.
  - Listen for `notifications/message` on `frontier_accepted`, `budget_warning`, `in_doubt`, and `completed`.
"""


def init_project(
    template: str,
    dest_dir: Path,
    *,
    overwrite: bool = False,
) -> InitResult:
    """Scaffold a starter Hillclimb project and `optimizer.toml` in `dest_dir`."""
    try:
        kind = TemplateKind(template)
    except ValueError as error:
        supported = ", ".join(TEMPLATE_NAMES)
        raise PreflightError(
            f"Unknown init template {template!r}; expected one of: {supported}"
        ) from error

    target_dir = Path(dest_dir).expanduser().resolve()
    files = _TEMPLATES[kind]
    assert files, "template file map must not be empty"

    if not overwrite:
        existing = [name for name in files if (target_dir / name).exists()]
        if existing:
            joined = ", ".join(existing)
            raise PreflightError(
                f"Refusing to overwrite existing files in {target_dir}: {joined} (pass --force)"
            )

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for filename, content in files.items():
        file_path = target_dir / filename
        file_path.write_text(content, encoding="utf-8")
        written.append(str(file_path))

    return InitResult(template=kind, directory=target_dir, files=tuple(written))


def install_skill(
    target_dir: Path,
    *,
    overwrite: bool = False,
) -> SkillInstallResult:
    """Install `SKILL.md` for coding agents into `target_dir`."""
    directory = Path(target_dir).expanduser().resolve()
    skill_path = directory / "SKILL.md"
    if skill_path.exists() and not overwrite:
        raise PreflightError(
            f"Skill file already exists at {skill_path} (pass --force to replace)"
        )
    directory.mkdir(parents=True, exist_ok=True)
    encoded = SKILL_MARKDOWN.encode("utf-8")
    skill_path.write_bytes(encoded)
    assert skill_path.is_file(), "SKILL.md must exist after install_skill"
    return SkillInstallResult(
        directory=directory,
        skill_path=skill_path,
        bytes_written=len(encoded),
    )
