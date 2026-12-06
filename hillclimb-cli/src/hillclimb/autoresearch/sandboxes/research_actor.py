"""Standalone research inbox client copied into each isolated actor workspace."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

TOOLS = {
    "research_read": ("Read this attempt's task, research progress, inbox and command receipts.", []),
    "research_send": ("Send to run, role:<role>, lane:<lane>, or an attempt ID. Optionally reply to a message.", ["text"]),
    "research_ack": ("Record that you read a message, or attach evidence of what you did.", ["message_id"]),
    "research_task_create": ("Create a research task with explicit completion criteria.", ["task_id", "objective_id", "title", "criteria"]),
    "research_block": ("Record why the claimed research task is blocked.", ["evidence"]),
    "research_claim": ("Claim an available task.", ["task_id"]),
    "research_propose": ("Propose a public sub-objective. Supply an achievement with optional prerequisite and by_step, reach_step for survival, or a diagnostic formula.",
                         ["objective_id", "title"]),
    "research_complete": ("Complete a qualitative task using evidence. Scored targets are completed by the evaluator.", ["evidence"]),
    "research_register_experiment": (
        ("Register a hypothesis before evaluation. Select the returned experiment ID when starting a trial. "
         "Pass derived_from to cite an inherited finding and expected_revision to revise a plan."),
        ["experiment_id", "title", "hypothesis", "decision_rule"],
    ),
    "research_finding": ("Interpret a completed trial by trial_id. For older runs, cite an evidence path.", ["text"]),
}
_FIELDS = {
    "text": "string", "recipient": "string", "reply_to": "string", "message_id": "string",
    "evidence": "string", "task_id": "string", "objective_id": "string", "title": "string",
    "criteria": "string", "parent_id": "string", "achievement": "string", "prerequisite": "string", "formula": "string",
    "experiment_id": "string", "trial_id": "string", "hypothesis": "string", "decision_rule": "string",
    "baseline_policy": "string", "baseline_trial_id": "string", "baseline_value": "number", "expected_revision": "integer",
    "verdict": "string", "disposition": "string",
    "unit": "string", "target": "number", "by_step": "integer", "reach_step": "integer",
}
_FIELD_DESCRIPTIONS = {
    "baseline_trial_id": "Scored public trial ID. The board uses its policy digest, suite, and measured baseline.",
    "baseline_policy": "Optional SHA-256 digest of the policy bytes. A baseline trial ID already supplies this digest.",
    "baseline_value": "Optional baseline in the selected objective's units. A baseline trial ID supplies the measured value.",
}
_PARAMS = {
    "research_read": (), "research_send": ("text", "recipient", "reply_to"),
    "research_ack": ("message_id", "evidence"), "research_claim": ("task_id",),
    "research_task_create": ("task_id", "objective_id", "title", "criteria"), "research_block": ("evidence",),
    "research_propose": ("objective_id", "title", "parent_id", "achievement", "prerequisite", "formula", "unit", "target", "by_step", "reach_step"),
    "research_complete": ("evidence",),
    "research_register_experiment": ("experiment_id", "title", "objective_id", "hypothesis", "decision_rule",
                                     "baseline_policy", "baseline_trial_id", "baseline_value", "expected_revision", "derived_from"),
    "research_finding": ("text", "evidence", "trial_id", "verdict", "disposition"),
}
_FINDING_REFERENCE = {
    "type": "object",
    "properties": {"run_id": {"type": "string"}, "finding_id": {"type": "string"}},
    "required": ["run_id", "finding_id"],
    "additionalProperties": False,
}


def _read_shutdown(root: Path) -> dict[str, str] | None:
    path = root.parent / "wall-drain"
    try:
        request, message = path.read_text(encoding="utf-8").strip().split("\n", maxsplit=1)
        if not request.isdecimal():
            return None
        (root.parent / "wall-drain-read").write_text(request + "\n", encoding="utf-8")
        return {"message": message, "requested_at_ms": request}
    except (OSError, ValueError):
        return None


def call(root: Path, name: str, args: dict) -> dict:
    if name not in TOOLS:
        raise ValueError("Unknown research tool")
    if name == "research_read":
        state = json.loads((root / "inbox.json").read_text(encoding="utf-8"))
        for message in state.get("messages", []):
            if state["attempt_id"] not in message["read"] and message["sender"] != state["attempt_id"]:
                call(root, "research_ack", {"message_id": message["id"]})
        if shutdown := _read_shutdown(root):
            state["shutdown"] = shutdown
        return state

    action = name.removeprefix("research_")
    if action == "ack":
        action = "act" if args.get("evidence") else "read"
    queued = enqueue(root, action, args)
    return wait_receipt(root, queued["request_id"]) if action == "register_experiment" else queued


def enqueue(root: Path, action: str, args: dict) -> dict:
    request_id = uuid4().hex
    body = json.dumps({"id": request_id, "action": action, "arguments": args}, allow_nan=False)
    if len(body.encode()) > 16384:
        raise ValueError("Research command is too large")
    target = root / "outbox" / f"{request_id}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(body, encoding="utf-8")
    os.replace(temporary, target)
    return {"request_id": request_id, "state": "queued", "receipt": "Read research_read after the runtime processes it"}


def wait_receipt(root: Path, request_id: str) -> dict:
    deadline = time.monotonic() + 16
    while time.monotonic() < deadline:
        try:
            state = json.loads((root / "inbox.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        receipt = state.get("receipts", {}).get(request_id)
        if receipt is not None:
            if receipt.get("state") == "rejected":
                raise ValueError(receipt.get("reason", "Research command rejected"))
            return receipt
        time.sleep(0.2)
    raise ValueError("Timed out waiting for the committed research receipt")


def serve(root: Path) -> None:
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            if "id" not in req:
                continue
            method = req.get("method")
            params = req.get("params") or {}
            if method == "initialize":
                result = {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}}, "serverInfo": {"name": "hillclimb-research", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": [
                    {"name": name, "description": description, "inputSchema": {
                        "type": "object", "required": required,
                        "properties": {
                            key: _FINDING_REFERENCE if key == "derived_from" else {
                                "type": _FIELDS[key],
                                **({"description": _FIELD_DESCRIPTIONS[key]} if key in _FIELD_DESCRIPTIONS else {}),
                            }
                            for key in _PARAMS[name]
                        },
                    }}
                    for name, (description, required) in TOOLS.items()
                ]}
            elif method == "tools/call":
                result = {"content": [{"type": "text", "text": json.dumps(call(root, params["name"], params.get("arguments") or {}))}]}
            elif method == "ping":
                result = {}
            else:
                print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": "Unknown method"}}), flush=True)
                continue
            print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32602, "message": str(error)}}), flush=True)


def main() -> None:
    root = Path(__file__).parent
    args = sys.argv[1:]
    if args == ["--mcp"]:
        serve(root)
    elif args and args[0] == "trial_start":
        _, checkpoint, policy, suite = args
        pins = {"policy": hashlib.sha256(Path(policy).read_bytes()).hexdigest(),
                "suite": hashlib.sha256(Path(suite).read_bytes()).hexdigest()}
        if parent := os.environ.get("HILLCLIMB_PARENT_TRIAL"):
            pins["parent_trial_id"] = parent
        if experiment := os.environ.get("HILLCLIMB_EXPERIMENT_ID"):
            pins["experiment_id"] = experiment
        queued = enqueue(root, "trial_start", {
            "checkpoint": checkpoint, "exploratory": os.environ.get("HILLCLIMB_EXPLORATORY") == "1", **pins,
        })
        print(wait_receipt(root, queued["request_id"])["id"])
    elif args and args[0] == "trial_finish":
        _, checkpoint, status = args
        queued = enqueue(root, "trial_finish", {"checkpoint": checkpoint, "status": status})
        receipt = wait_receipt(root, queued["request_id"])
        if status == "scored" and receipt.get("status") != "scored":
            raise ValueError(receipt.get("detail") or "Trial score was not archived")
    elif args and args[0] == "notice":
        state = json.loads((root / "inbox.json").read_text(encoding="utf-8"))
        for note in state.get("messages", []):
            if state["attempt_id"] not in note["read"] and note["sender"] != state["attempt_id"]:
                print(f"Research inbox · {note['sender']}: {note['text']}", file=sys.stderr)
                call(root, "research_ack", {"message_id": note["id"]})
    elif args:
        print(json.dumps(call(root, "research_" + args[0], json.loads(args[1]) if len(args) > 1 else {})))
    else:
        print("Tools: " + ", ".join(TOOLS))


if __name__ == "__main__":
    main()
