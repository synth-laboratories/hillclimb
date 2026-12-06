"""Run-scoped authority for AR work, messages, and public research evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from .evaluation_progress import EvaluationProgress, merge_evaluation_progress

RESEARCH_EVENT = "run.research"
SCHEMA = "hillclimb.research.v1"
BOARD_NAME = "research.sqlite"
MAX_HISTORY = 128
ACHIEVEMENTS = frozenset({
    "collect_wood", "place_table", "eat_cow", "collect_sapling", "collect_drink",
    "make_wood_pickaxe", "make_wood_sword", "collect_stone", "defeat_zombie",
    "eat_plant", "defeat_skeleton", "make_stone_pickaxe", "make_stone_sword",
    "wake_up", "place_furnace", "collect_coal", "collect_iron", "collect_diamond",
    "make_iron_pickaxe", "make_iron_sword", "place_plant", "place_stone",
})

_DEFAULTS = (
    ("table", "Crafting-table reach", "place_table", None, 0.70),
    ("coal", "Coal reach", "collect_coal", None, 0.45),
    ("diamond", "Diamond reach", "collect_diamond", None, 0.15),
    ("diamond-conversion", "Iron-pickaxe to diamond", "collect_diamond", "make_iron_pickaxe", 0.35),
)


def _text(value: object, limit: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or "\x00" in value:
        raise ValueError(f"Expected non-empty text of at most {limit} characters")
    return value.strip()


def _id(value: object) -> str:
    key = _text(value, 96)
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", key) is None:
        raise ValueError("Invalid research identity")
    return key


def _digest(value: object) -> str:
    value = value.removeprefix("sha256:") if isinstance(value, str) else ""
    if re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError("Expected a SHA-256 digest")
    return value


def finding_reference(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"run_id", "finding_id"}:
        raise ValueError("Finding reference requires a run_id and finding_id")
    return {key: _id(value[key]) for key in ("run_id", "finding_id")}


def finding_reference_key(reference: dict[str, str]) -> str:
    key = f"{reference['run_id']}/{reference['finding_id']}"
    return hashlib.sha256(key.encode()).hexdigest()


def _finish_attempt_trials(state: dict[str, Any], attempt: str, *, timed_out: bool = False) -> None:
    for trial in state.get("trials", {}).values():
        if trial["attempt_id"] == attempt and trial["status"] == "running":
            trial.update(status="timed_out" if timed_out else "interrupted", finished_at=time.time())
    for plan in state.get("experiments", {}).values():
        if plan["attempt_id"] == attempt:
            plan["closed"] = True


def _default_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA, "revision": 0, "closed": False, "roles": {},
        "objectives": {}, "tasks": {}, "attempts": {}, "messages": {},
        "findings": [], "measurements": [], "evaluations": {}, "milestones": {}, "candidates": {},
        "experiments": {}, "trials": {}, "handoffs": {},
    }


def snapshot_view(state: dict[str, Any], *, operator_view: bool = False) -> dict[str, Any]:
    """Project run activity, with recent message content reserved for the operator."""
    return {
        **{key: state[key] for key in (
            "schema_version", "revision", "closed", "objectives", "tasks", "measurements", "evaluations", "milestones",
        )},
        "findings": state["findings"][-32:],
        "attempts": list(state["attempts"].values())[-32:],
        "candidates": list(state.get("candidates", {}).values())[-32:],
        "experiments": state.get("experiments", {}),
        "trials": state.get("trials", {}),
        "handoffs": list(state.get("handoffs", {}).values()),
        **({"coordination": [
            {"id": m["id"], "sender": m["sender"], "recipient": m["recipient"], "text": m["text"]}
            for m in state["messages"].values()
        ][-8:]} if operator_view else {}),
        "message_counts": {
            "stored": len(state["messages"]),
            "read": sum(len(m["read"]) for m in state["messages"].values()),
            "acted": sum(len(m["acted"]) for m in state["messages"].values()),
        },
    }


def _formula(achievement: str, prerequisite: str | None, by_step: int | None = None) -> str:
    numerator = f"episodes unlocking {achievement}"
    if by_step is not None:
        numerator += f" by step {by_step}"
    if prerequisite is not None:
        return f"{numerator} among eligible episodes / episodes unlocking {prerequisite}"
    return f"{numerator} / evaluated episodes"


def _public_episodes(report: dict[str, Any]) -> tuple[list[dict[str, Any]], list[set[str]]] | None:
    episodes = report.get("per_episode")
    if not isinstance(episodes, list) or len(episodes) != 100 or report.get("episodes") != 100:
        return None
    unlocks = [
        set(row["achievement_unlocks"]) for row in episodes
        if isinstance(row, dict) and isinstance(row.get("achievement_unlocks"), list)
        and all(isinstance(unlock, str) for unlock in row["achievement_unlocks"])
    ]
    return (episodes, unlocks) if len(unlocks) == len(episodes) else None


def _measure_objective(
    objective: dict[str, Any], episodes: list[dict[str, Any]], unlocks: list[set[str]],
) -> dict[str, int | float | None] | None:
    achievement, prerequisite = objective.get("achievement"), objective.get("prerequisite")
    if (reach_step := objective.get("reach_step")) is not None:
        steps = [episode.get("steps") for episode in episodes]
        if any(type(step) is not int or step < 0 for step in steps):
            return None
        numerator = sum(step >= reach_step for step in steps)
        denominator = len(episodes)
    elif achievement is not None:
        eligible = [i for i, row in enumerate(unlocks) if prerequisite is None or prerequisite in row]
        if (by_step := objective.get("by_step")) is None:
            numerator = sum(achievement in unlocks[i] for i in eligible)
        else:
            first_unlocks = [episode.get("first_unlock_steps") for episode in episodes]
            if any(not isinstance(timing, dict) for timing in first_unlocks):
                return None
            numerator = sum(
                type(step := first_unlocks[i].get(achievement)) is int and 1 <= step <= by_step
                for i in eligible
            )
        denominator = len(eligible)
    else:
        return None
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None}


class ResearchBoard:
    def __init__(self, run_dir: Path) -> None:
        self.path = run_dir.resolve() / BOARD_NAME

    def _diagnostic_baseline(self, trial: dict[str, Any], objective: dict[str, Any]) -> dict[str, Any] | None:
        path = self.path.parent / trial["evidence"]
        try:
            if not path.resolve().is_relative_to(self.path.parent):
                return None
            with path.open("rb") as stream:
                data = stream.read(262145)
            if len(data) > 262144 or hashlib.sha256(data).hexdigest() != trial["evidence_sha256"]:
                return None
            report = json.loads(data)
        except (OSError, ValueError):
            return None
        if isinstance(report, dict) and (parsed := _public_episodes(report)) is not None:
            return _measure_objective(objective, *parsed)
        return None

    def _mutate(
        self,
        action: str,
        change: Callable[[dict[str, Any]], dict[str, Any] | None],
        *,
        operation: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS board (id INTEGER PRIMARY KEY, state TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS journal (seq INTEGER PRIMARY KEY, action TEXT NOT NULL, detail TEXT NOT NULL)"
            )
            conn.execute("CREATE TABLE IF NOT EXISTS operations (id TEXT PRIMARY KEY, reply TEXT NOT NULL)")
            row = conn.execute("SELECT state FROM board WHERE id = 1").fetchone()
            state = json.loads(row[0]) if row else _default_state()
            if operation is not None:
                prior = conn.execute("SELECT reply FROM operations WHERE id = ?", (operation,)).fetchone()
                if prior:
                    return state, json.loads(prior[0])
            result = change(state)
            if result is None:
                return state, {}
            state["revision"] += 1
            conn.execute("INSERT OR REPLACE INTO board VALUES (1, ?)", (json.dumps(state),))
            conn.execute("INSERT INTO journal VALUES (?, ?, ?)", (state["revision"], action, json.dumps(result)))
            if operation is not None:
                conn.execute("INSERT INTO operations VALUES (?, ?)", (operation, json.dumps(result)))
            return state, result

    def state(self) -> dict[str, Any]:
        if not self.path.is_file():
            return _default_state()
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'board'").fetchone()
            row = conn.execute("SELECT state FROM board WHERE id = 1").fetchone() if table else None
        return json.loads(row[0]) if row else _default_state()

    def changes(self, after: int, through: int) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as conn:
            rows = conn.execute(
                "SELECT seq, action, detail FROM journal WHERE seq > ? AND seq <= ? ORDER BY seq",
                (after, through),
            ).fetchall()
        return [{"sequence": seq, "type": action, "data": json.loads(detail)} for seq, action, detail in rows]

    def initialize(self, *, primary: str, craftax: bool, roles: dict[str, list[str]]) -> None:
        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            if "primary" in state["objectives"]:
                return None
            state["roles"] = roles
            state["objectives"]["primary"] = {
                "id": "primary", "title": primary, "parent_id": None,
                "state": "active", "split": "verification", "role": "selection",
            }
            if craftax:
                for key, title, achievement, prerequisite, target in _DEFAULTS:
                    state["objectives"][key] = {
                        "id": key, "parent_id": "primary", "title": title,
                        "achievement": achievement, "prerequisite": prerequisite, "target": target,
                        "formula": _formula(achievement, prerequisite), "unit": "ratio",
                        "split": "public", "role": "diagnostic", "state": "active",
                    }
                    state["tasks"][key] = {
                        "id": key, "objective_id": key, "title": f"Improve {title.lower()}",
                        "state": "open", "evidence": [],
                    }
            return {"craftax": craftax}

        self._mutate("research.initialized", change)

    def publish(self, message_id: str, text: str, *, recipient: str = "run", sender: str = "operator") -> None:
        message_id, text, recipient = _id(message_id), _text(text, 8192), _id(recipient)

        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            if state["closed"] or message_id in state["messages"]:
                return None
            state["messages"][message_id] = {
                "id": message_id, "text": text, "sender": sender, "recipient": recipient,
                "read": [], "acted": {},
            }
            return {"message_id": message_id}

        self._mutate("message.stored", change)

    def adopt_handoff(self, handoff: dict[str, Any]) -> dict[str, Any]:
        """Register a validated handoff after its files are available on the host."""
        reference = finding_reference(handoff.get("source"))
        key = finding_reference_key(reference)

        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            if state["closed"]:
                raise ValueError("Cannot adopt findings after the target run closes")
            transfers = state.setdefault("handoffs", {})
            if key in transfers:
                return None
            transfers[key] = {**handoff, "id": key, "trial_ids": []}
            return transfers[key]

        state, _ = self._mutate("finding.adopted", change)
        return state["handoffs"][key]

    def admit(
        self, attempt: str, role: str, seconds: float, starting_policy: str, *, lane: str | None = None
    ) -> None:
        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            if state["closed"] or attempt in state["attempts"]:
                return None
            now = time.time()
            tasks = state["tasks"]
            for task in tasks.values():
                if task["state"] == "active" and task.get("lease_until", 0) <= now:
                    task.update(state="open", actor=None, lease_until=None)
            task = next((t for t in tasks.values() if t["state"] == "open"), None)
            if task is None and tasks:
                active = [t for t in tasks.values() if t["state"] == "active" and "variant_of" not in t]
                if active:
                    base = min(active, key=lambda t: sum(v.get("variant_of") == t["id"] for v in tasks.values()))
                    task_id = f"variant:{attempt}"
                    task = tasks[task_id] = {
                        "id": task_id, "objective_id": base["objective_id"], "title": base["title"],
                        "variant_of": base["id"], "evidence": [],
                    }
            state["attempts"][attempt] = {
                "id": attempt, "role": role, "state": "active", "task_id": task["id"] if task else None,
                "starting_policy": starting_policy, "lane": lane, "deadline": now + max(1, seconds),
            }
            if task is not None:
                task.update(state="active", actor=attempt, lease_until=now + max(1, seconds))
            return {"attempt_id": attempt, "task_id": task["id"] if task else None}

        self._mutate("experiment.started", change)

    def settle(self, attempt: str, *, timed_out: bool = False) -> None:
        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            record = state["attempts"].get(attempt)
            if record is None or record["state"] != "active":
                return None
            record["state"] = "settled"
            _finish_attempt_trials(state, attempt, timed_out=timed_out)
            for task in state["tasks"].values():
                if task.get("actor") == attempt and task["state"] == "active":
                    task.update(state="open", actor=None, lease_until=None)
            return {"attempt_id": attempt}

        self._mutate("experiment.settled", change)

    @staticmethod
    def _visible(message: dict[str, Any], attempt: str, actor: dict[str, Any]) -> bool:
        recipients = {"run", attempt, f"role:{actor['role']}"}
        if lane := actor.get("lane"):
            recipients.add(f"lane:{lane}")
        return message["recipient"] in recipients or message["sender"] == attempt

    def inbox(self, attempt: str) -> dict[str, Any]:
        state = self.state()
        actor = state["attempts"].get(attempt, {})
        role = actor.get("role")
        grants = state["roles"].get(role, state["roles"].get("*", []))
        view = snapshot_view(state)
        if role is None or "read" not in grants:
            view["handoffs"] = []
        return {
            **view,
            "attempt_id": attempt,
            "messages": [
                message for message in state["messages"].values()
                if role is not None and "read" in grants and self._visible(message, attempt, actor)
            ][-100:],
        }

    def actor_action(self, attempt: str, request_id: str, action: str, args: dict[str, Any]) -> dict[str, Any]:
        request_id = _id(request_id)

        def change(state: dict[str, Any]) -> dict[str, Any]:
            actor = state["attempts"].get(attempt)
            if state["closed"] or not actor or actor["state"] != "active":
                raise ValueError("Research attempt is inactive")
            role = actor["role"]
            if action not in state["roles"].get(role, state["roles"].get("*", [])):
                raise ValueError("Research action is unavailable for this topology role")
            if action == "send":
                recipient = _id(args.get("recipient", "run"))
                recipients = {"run", "operator", *state["attempts"]}
                recipients.update(f"role:{entry['role']}" for entry in state["attempts"].values())
                recipients.update(f"lane:{entry['lane']}" for entry in state["attempts"].values() if entry.get("lane"))
                if recipient not in recipients:
                    raise ValueError("Unknown message recipient")
                key = f"{attempt}:{request_id}"
                reply = args.get("reply_to")
                if reply is not None:
                    parent_message = state["messages"].get(_id(reply))
                    if parent_message is None or not self._visible(parent_message, attempt, actor):
                        raise ValueError("Reply target is unavailable")
                state["messages"][key] = {
                    "id": key, "sender": attempt, "recipient": recipient, "read": [], "acted": {},
                    "text": _text(args.get("text"), 8192), "reply_to": reply,
                }
                return {"message_id": key}
            if action in {"read", "act"}:
                key = _id(args.get("message_id"))
                message = state["messages"].get(key)
                if message is None or not self._visible(message, attempt, actor):
                    raise ValueError("Message is unavailable")
                if attempt not in message["read"]:
                    message["read"].append(attempt)
                if action == "act":
                    message["acted"][attempt] = _text(args.get("evidence"), 400)
                return {"message_id": key, "attempt_id": attempt}
            if action == "propose":
                key = _id(args.get("objective_id"))
                parent = _id(args.get("parent_id", "primary"))
                if len(state["objectives"]) >= 128:
                    raise ValueError("This run already has 128 research objectives")
                if key in state["objectives"] or parent not in state["objectives"]:
                    raise ValueError("Objective identity is already present or parent is unknown")
                achievement, prerequisite = args.get("achievement"), args.get("prerequisite")
                by_step = args.get("by_step")
                reach_step = args.get("reach_step")
                if reach_step is not None:
                    if type(reach_step) is not int or not 1 <= reach_step <= 1200:
                        raise ValueError("Survival horizon must be between 1 and 1200 steps")
                    if any(value is not None for value in (achievement, prerequisite, by_step)):
                        raise ValueError("Specify either a survival horizon or an achievement metric")
                if by_step is not None and (type(by_step) is not int or not 1 <= by_step <= 1200):
                    raise ValueError("Unlock horizon must be between 1 and 1200 steps")
                target = args.get("target")
                supported = (
                    any(o.get("achievement") for o in state["objectives"].values())
                    and (
                        reach_step is not None
                        or (isinstance(achievement, str) and achievement in ACHIEVEMENTS
                            and (prerequisite is None or isinstance(prerequisite, str) and prerequisite in ACHIEVEMENTS))
                    )
                )
                if target is not None and (type(target) not in (float, int) or not math.isfinite(target) or not 0 <= target <= 1):
                    raise ValueError("Target must be a finite ratio")
                if not supported:
                    formula = _text(args.get("formula"), 400)
                elif reach_step is not None:
                    formula = f"episodes reaching step {reach_step} / evaluated episodes"
                else:
                    formula = _formula(achievement, prerequisite, by_step)
                state["objectives"][key] = {
                    "id": key, "parent_id": parent, "title": _text(args.get("title"), 120),
                    "split": "public", "unit": "ratio" if supported else _text(args.get("unit", "observation"), 35),
                    "formula": formula,
                    "achievement": achievement if supported else None, "prerequisite": prerequisite if supported else None,
                    "reach_step": reach_step if supported else None,
                    "role": "diagnostic", "target": target, "by_step": by_step if supported else None,
                    "state": "active" if supported else "proposed",
                    "proposed_by": attempt,
                }
                if supported:
                    state["tasks"][key] = {
                        "id": key, "objective_id": key, "title": state["objectives"][key]["title"],
                        "state": "open", "evidence": [],
                    }
                return {"objective_id": key, "state": state["objectives"][key]["state"]}
            if action == "task_create":
                key, oid = _id(args.get("task_id")), _id(args.get("objective_id"))
                if key in state["tasks"] or oid not in state["objectives"] or len(state["tasks"]) >= 256:
                    raise ValueError("Task already exists, objective is unknown, or the task limit is reached")
                state["tasks"][key] = {
                    "id": key, "objective_id": oid, "title": _text(args.get("title"), 120),
                    "criteria": _text(args.get("criteria"), 600), "state": "open", "evidence": [],
                }
                return {"task_id": key}
            if action == "claim":
                key = _id(args.get("task_id"))
                task = state["tasks"].get(key)
                now = time.time()
                if task is None or (
                    task["state"] != "open" and not (
                        task["state"] == "active" and (task.get("actor") == attempt or task["lease_until"] <= now)
                    )
                ) or actor["deadline"] <= now:
                    raise ValueError("Task is unavailable")
                previous = state["tasks"].get(actor["task_id"])
                if previous is not None and previous is not task and previous["state"] == "active" and previous.get("actor") == attempt:
                    previous.update(state="open", actor=None, lease_until=None)
                task.update(state="active", actor=attempt, lease_until=actor["deadline"])
                actor["task_id"] = key
                return {"task_id": key, "attempt_id": attempt}
            if action in {"complete", "block"}:
                task = state["tasks"].get(actor["task_id"])
                if task is None or task["state"] != "active" or task.get("actor") != attempt:
                    raise ValueError("This actor does not own an active task")
                objective = state["objectives"][task["objective_id"]]
                if action == "complete" and objective.get("state") != "proposed" and objective.get("target") is not None:
                    raise ValueError("A measured target requires an evaluator result")
                task.update(state="done" if action == "complete" else "blocked",
                            evidence=[_text(args.get("evidence"), 400)], lease_until=None)
                return {"task_id": task["id"], "attempt_id": attempt}
            if action == "register_experiment":
                experiment_id = _id(args.get("experiment_id"))
                objective_id = _id(args.get("objective_id", "primary"))
                if objective_id not in state["objectives"]:
                    raise ValueError("Unknown experiment objective")
                experiments = state.setdefault("experiments", {})
                plan = experiments.get(experiment_id)
                if plan is not None and plan["attempt_id"] != attempt:
                    raise ValueError("Experiment belongs to another attempt")
                revision = 1 if plan is None else len(plan["revisions"]) + 1
                if revision > 1 and args.get("expected_revision") != revision - 1:
                    raise ValueError("Experiment revision changed. Read it before revising.")
                trials = state.get("trials", {})
                baseline_id = _id(args["baseline_trial_id"]) if args.get("baseline_trial_id") is not None else None
                baseline_trial = trials.get(baseline_id)
                if baseline_id is not None and (baseline_trial is None or baseline_trial["status"] != "scored"):
                    raise ValueError("An experiment baseline must reference a scored public trial")
                policy = args.get("baseline_policy") or actor["starting_policy"]
                if baseline_trial is not None:
                    policy = baseline_trial["policy_sha256"]
                    if args.get("baseline_policy") and _digest(args["baseline_policy"]) != policy:
                        raise ValueError("Baseline policy does not match the referenced trial")
                spec = {
                    "revision": revision, "registered_at": time.time(),
                    "task_id": actor["task_id"], "objective_id": objective_id,
                    "title": _text(args.get("title"), 120), "hypothesis": _text(args.get("hypothesis"), 800),
                    "baseline_policy_sha256": _digest(policy),
                    "decision_rule": _text(args.get("decision_rule"), 400),
                }
                if args.get("derived_from") is not None:
                    source = finding_reference(args["derived_from"])
                    if ("read" not in state["roles"].get(role, state["roles"].get("*", []))
                            or finding_reference_key(source) not in state.get("handoffs", {})):
                        raise ValueError("Finding handoff is unavailable to this attempt")
                    spec["derived_from"] = source
                if baseline_trial is not None:
                    spec.update(baseline_trial_id=baseline_id, baseline_suite_sha256=baseline_trial["suite_sha256"])
                    if objective_id == "primary":
                        spec["baseline_value"] = baseline_trial["score"]
                    elif (metric := self._diagnostic_baseline(baseline_trial, state["objectives"][objective_id])) is not None:
                        spec["baseline_value"] = metric["value"]
                        spec["baseline_measurement"] = metric
                elif (baseline := args.get("baseline_value")) is not None:
                    if type(baseline) not in (int, float) or not math.isfinite(baseline):
                        raise ValueError("Baseline value must be a finite number")
                    spec["baseline_value"] = baseline
                if plan is None:
                    plan = experiments[experiment_id] = {"id": experiment_id, "attempt_id": attempt, "closed": False, "revisions": []}
                plan["revisions"].append(spec)
                return {"experiment_id": experiment_id, "revision": revision}
            if action == "finding":
                trial_id = _id(args["trial_id"]) if args.get("trial_id") is not None else None
                trial = state.get("trials", {}).get(trial_id)
                if trial_id is not None and (trial is None or trial["attempt_id"] != attempt or trial["status"] == "running"):
                    raise ValueError("A finding must reference your completed trial")
                verdict = args.get("verdict", "inconclusive")
                disposition = args.get("disposition", "undecided")
                if verdict not in ("supported", "refuted", "inconclusive") or disposition not in ("kept", "reverted", "undecided"):
                    raise ValueError("Unknown hypothesis verdict or policy decision")
                asset = trial.get("evidence") if trial is not None else _text(args.get("evidence"), 400)
                finding = {
                    "id": f"{attempt}:{request_id}", "actor": attempt, "task_id": actor["task_id"],
                    "text": _text(args.get("text"), 1200), "evidence": asset, "status": "worker_reported",
                }
                if trial is not None:
                    finding.update(trial_id=trial_id, verdict=verdict, disposition=disposition)
                    trial.setdefault("finding_ids", []).append(finding["id"])
                state["findings"].append(finding)
                return {"finding_id": finding["id"], "trial_id": trial_id}
            raise ValueError("Unknown research action")

        event = {"register_experiment": "experiment.registered", "finding": "finding.recorded"}.get(action, f"actor.{action}")
        _, result = self._mutate(event, change, operation=f"{attempt}:{request_id}")
        return result

    def start_trial(
        self, attempt: str, checkpoint: str, *, policy: str, suite: str, parent_trial_id: str | None = None,
        exploratory: bool = False, experiment_id: str | None = None,
    ) -> dict[str, Any]:
        if re.fullmatch(r"[0-9]{3,8}", checkpoint) is None:
            raise ValueError("Invalid public evaluation checkpoint")
        trial_id = f"{_id(attempt)}:{checkpoint}"
        policy, suite = _digest(policy), _digest(suite)
        if experiment_id is not None:
            experiment_id = _id(experiment_id)
            if exploratory:
                raise ValueError("An exploratory trial cannot select an experiment")

        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            trials = state.setdefault("trials", {})
            prior = trials.get(trial_id)
            if prior is not None:
                if ((prior["policy_sha256"], prior["suite_sha256"]) != (policy, suite)
                        or (experiment_id is not None and prior["experiment_id"] != experiment_id)):
                    raise ValueError("Trial inputs are already pinned")
                return None
            actor = state["attempts"].get(attempt)
            if state["closed"] or actor is None or actor["state"] != "active":
                raise ValueError("Research attempt is inactive")
            parent = trials.get(parent_trial_id)
            if parent_trial_id is not None and (parent is None or parent["status"] == "running"):
                raise ValueError("Unknown or unfinished parent trial")
            experiment = state.get("experiments", {}).get(experiment_id) if experiment_id is not None else None
            if experiment_id is not None and (experiment is None or experiment["attempt_id"] != attempt):
                raise ValueError("Trial must select an experiment registered by this attempt")
            plan_revision = experiment["revisions"][-1] if experiment else {}
            if plan_revision.get("baseline_suite_sha256", suite) != suite:
                raise ValueError("Public suite differs from the pinned baseline trial")
            trials[trial_id] = {
                "id": trial_id, "attempt_id": attempt, "task_id": actor["task_id"], "checkpoint": checkpoint,
                "experiment_id": experiment["id"] if experiment else None,
                "plan_revision": len(experiment["revisions"]) if experiment else None,
                "parent_trial_id": parent_trial_id, "policy_sha256": policy, "suite_sha256": suite,
                "evaluation_id": f"public-{attempt}-{checkpoint}", "status": "running", "started_at": time.time(),
            }
            if experiment_id is not None:
                trials[trial_id]["explicit_experiment"] = True
            if source := plan_revision.get("derived_from"):
                trials[trial_id]["derived_from"] = source
                state["handoffs"][finding_reference_key(source)]["trial_ids"].append(trial_id)
            return trials[trial_id]

        state, _ = self._mutate("trial.started", change)
        return state["trials"][trial_id]

    def settle_trial(
        self, attempt: str, checkpoint: str, *, status: str, evidence: str | None = None,
        evidence_sha256: str | None = None, score: float | None = None, episodes: int | None = None,
        detail: str | None = None, replay: dict[str, Any] | None = None, report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trial_id = f"{attempt}:{checkpoint}"
        if status not in ("scored", "build_failed", "failed", "timed_out", "interrupted"):
            raise ValueError("Invalid public evaluation outcome")
        if status == "scored" and (
            type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1 or episodes != 100
            or evidence is None or evidence_sha256 is None
        ):
            raise ValueError("Scored trials need a pinned 100-episode public report")
        parsed = _public_episodes(report) if report is not None else None
        if replay is not None or report is not None:
            if (
                status != "scored" or replay is None or parsed is None
                or report is None or report.get("score") != score
                or replay.get("trial_id") != trial_id
                or replay.get("files", {}).get("summary.json") != {"path": evidence, "sha256": evidence_sha256}
            ):
                raise ValueError("Trial replay must match a scored public report")

        def change(state: dict[str, Any]) -> dict[str, Any]:
            trial = state.get("trials", {}).get(trial_id)
            if trial is None:
                raise ValueError("Trial was never started")
            if trial["status"] == "running":
                if replay is not None and (
                    replay["files"].get("policy.rs", {}).get("sha256") != trial["policy_sha256"]
                    or replay["files"].get("suite.json", {}).get("sha256") != trial["suite_sha256"]
                ):
                    raise ValueError("Trial replay input digests changed after starting")
                trial.update(status=status, finished_at=time.time(), score=score, episodes=episodes,
                             evidence=evidence, evidence_sha256=evidence_sha256, authority="actor_public_report",
                             detail=detail)
                if replay is not None and parsed is not None:
                    trial["replay"] = replay
                    self._record_public_measurement(
                        state, parsed, attempt=attempt, candidate=trial["policy_sha256"],
                        evaluation_id=trial["evaluation_id"], evidence=evidence, baseline=False,
                        evaluator_owned=False,
                    )
            return trial

        _, result = self._mutate("trial.settled", change, operation=f"trial-settled:{trial_id}")
        return result

    def record_trial_verification(self, attempt: str, checkpoint: str, candidate: str,
                                  *, state: str, score: float | None, reason: str | None) -> None:
        def change(board: dict[str, Any]) -> dict[str, Any] | None:
            trial = board.get("trials", {}).get(f"{attempt}:{checkpoint}")
            if trial is None or trial["policy_sha256"] != candidate or board["closed"]:
                return None
            previous = trial.get("verification", {})
            if previous.get("state") == "accepted":
                return None
            update = {"state": state, "score": score, "reason": reason}
            if update == previous:
                return None
            trial["verification"] = update
            return {"trial_id": trial["id"], **update}

        self._mutate("trial.verification", change)

    def record_candidate(self, attempt: str, candidate: str, checkpoint: str, evidence: str) -> None:
        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            key = f"{attempt}:{candidate}"
            candidates = state.setdefault("candidates", {})
            if state["closed"] or key in candidates:
                return None
            actor = state["attempts"].get(attempt)
            candidates[key] = {
                "attempt_id": attempt, "checkpoint": checkpoint, "policy_sha256": candidate,
                "task_id": actor.get("task_id") if actor else None, "evidence": evidence,
                "trial_id": f"{attempt}:{checkpoint}" if f"{attempt}:{checkpoint}" in state.get("trials", {}) else None,
            }
            return candidates[key]

        self._mutate("candidate.recorded", change)

    def evaluation_progress(self, progress: dict[str, Any]) -> None:
        key = _id(progress.get("evaluation_id"))

        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            prior = state["evaluations"].get(key)
            if prior is not None and prior.get("phase") in {"settled", "failed", "timed_out"}:
                return None
            incoming = EvaluationProgress.parse(progress)
            if incoming is None:
                return None
            merged = merge_evaluation_progress(EvaluationProgress.parse(prior), incoming).to_payload()
            if prior == merged:
                return None
            state["evaluations"][key] = merged
            return {"evaluation_id": key}

        self._mutate("evaluation.progress", change)

    @staticmethod
    def _record_public_measurement(
        state: dict[str, Any], parsed: tuple[list[dict[str, Any]], list[set[str]]], *,
        attempt: str, candidate: str, evaluation_id: str, evidence: str,
        baseline: bool, evaluator_owned: bool,
    ) -> dict[str, Any] | None:
        if state["closed"]:
            return None
        points = []
        record = state.get("candidates", {}).get(f"{attempt}:{candidate}") or state["attempts"].get(attempt) or {}
        task_id = record.get("task_id")
        trial = next((
            trial for trial in reversed(tuple(state.get("trials", {}).values()))
            if trial["attempt_id"] == attempt and trial["policy_sha256"] == candidate
            and (evaluator_owned or trial["evaluation_id"] == evaluation_id)
        ), None)
        if trial is not None:
            if not evaluator_owned and trial.get("replay") and evidence != trial["evidence"]:
                return None
            task_id = trial["task_id"]
        for key, objective in state["objectives"].items():
            metric = _measure_objective(objective, *parsed)
            if metric is None:
                continue
            point = {
                "objective_id": key, "evaluation_id": evaluation_id, "attempt_id": attempt, "task_id": task_id,
                "policy_sha256": candidate, "evidence": evidence, "split": "public", "baseline": baseline,
                "trial_id": trial["id"] if trial else None,
                **metric,
                "authority": "evaluator" if evaluator_owned else "actor_public_report",
            }
            points.append(point)
            if trial is not None:
                previous = trial.setdefault("metrics", {}).get(key)
                if previous is None or evaluator_owned or previous["authority"] != "evaluator":
                    trial["metrics"][key] = {k: point[k] for k in ("numerator", "denominator", "value", "authority")}
            target = objective.get("target")
            value = metric["value"]
            if evaluator_owned and not baseline and target is not None and value is not None and value >= target:
                if objective["state"] != "completed":
                    objective["state"] = "completed"
                    state["milestones"][key] = point
                task = state["tasks"].get(key)
                if task is not None and task["state"] != "done":
                    task.update(state="done", evidence=[evidence], lease_until=None)
                task = state["tasks"].get(task_id)
                if task is not None and task.get("variant_of") == key and task["state"] != "done":
                    task.update(state="done", evidence=[evidence], lease_until=None)
        if not points:
            return None
        measurements = [point for point in state["measurements"] if point["evaluation_id"] != evaluation_id] + points
        # Frequent actor checkpoints must preserve evaluator history for every chart.
        authority = points[0]["authority"]
        discard = max(0, sum(p["authority"] == authority for p in measurements) - MAX_HISTORY)
        retained = []
        for point in measurements:
            if discard and point["authority"] == authority:
                discard -= 1
            else:
                retained.append(point)
        state["measurements"] = retained
        return {"evaluation_id": evaluation_id, "measurements": len(points)}

    def measure_public(
        self, *, attempt: str, candidate: str, evaluation_id: str, evidence: str,
        report: dict[str, Any], baseline: bool = False, evaluator_owned: bool = True,
    ) -> None:
        parsed = _public_episodes(report)
        if parsed is None:
            return

        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            return self._record_public_measurement(
                state, parsed, attempt=attempt, candidate=candidate, evaluation_id=evaluation_id,
                evidence=evidence, baseline=baseline, evaluator_owned=evaluator_owned,
            )

        self._mutate("metric.measured", change, operation=f"evaluation:{evaluation_id}")

    def close(self) -> None:
        def change(state: dict[str, Any]) -> dict[str, Any] | None:
            if state["closed"]:
                return None
            for attempt in state["attempts"].values():
                if attempt["state"] == "active":
                    attempt["state"] = "interrupted"
                _finish_attempt_trials(state, attempt["id"])
            for task in state["tasks"].values():
                if task["state"] == "active":
                    task.update(state="open", actor=None, lease_until=None)
            state["closed"] = True
            return {"completed_objectives": list(state["milestones"])}

        self._mutate("research.closed", change)
