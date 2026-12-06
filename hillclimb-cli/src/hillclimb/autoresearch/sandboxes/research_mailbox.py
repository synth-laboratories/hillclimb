"""Transport the run's typed research commands across the actor sandbox boundary."""

from __future__ import annotations

import base64
import json
import re
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from ...research_work import ResearchBoard
from ...trial_artifacts import (
    REPLAY_FILES,
    archive_trial_replay,
    read_replay_file,
    validate_trial_replay,
)

_READ_OUTBOX = """
import json, os, re, stat, sys
from pathlib import Path
outbox = Path(sys.argv[1])
if outbox.is_symlink():
    sys.exit(0)
command = {}
for path in sorted(outbox.glob('*.json'))[:16]:
    if not re.fullmatch('[a-f0-9]{32}', path.stem):
        continue
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                continue
            data = file.read(16385)
            if len(data) <= 16384:
                command[path.stem] = json.loads(data)
    except (OSError, ValueError):
        continue
print(json.dumps(command))
"""


_READ_TRIAL_REPLAY = """
import base64, hashlib, json, os, stat, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
trial = root / "attempts" / sys.argv[2]
if not trial.resolve().is_relative_to(root):
    sys.exit(1)

def checked_open(source):
    return os.fdopen(os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")

def encoded_file(source):
    with checked_open(source) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            sys.exit(1)
        data = file.read(262145)
        if not data or len(data) > 262144:
            sys.exit(1)
        return base64.b64encode(data).decode("ascii")

def digest(source):
    sha = hashlib.sha256()
    total = 0
    with checked_open(source) as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 67108864:
            sys.exit(1)
        for data in iter(lambda: file.read(131072), b""):
            total += len(data)
            if total > 67108864:
                sys.exit(1)
            sha.update(data)
        if total != info.st_size:
            sys.exit(1)
    return sha.hexdigest()

runner = trial / "runner"
if not runner.exists():
    runner = Path("/tmp/runner_bin")
print(json.dumps({
    "files": {name: encoded_file(trial / name) for name in ("policy.rs", "suite.json", "summary.json")},
    "runner": {
        "binary_sha256": digest(runner),
        "build_script_sha256": digest(Path("/opt/build_runner.sh")),
    },
}))
"""


def role_permissions(options: dict[str, Any]) -> dict[str, list[str]]:
    allowed = {"send", "read", "act", "claim", "propose", "finding", "complete", "task_create", "block", "register_experiment"}
    roles = options.get("research_permissions")
    if roles is None:
        return {"*": sorted(allowed), "verifier": [], "seed": []}
    if not isinstance(roles, dict) or any(
        not isinstance(role, str) or not isinstance(actions, list)
        or any(not isinstance(item, str) or item not in allowed for item in actions)
        for role, actions in roles.items()
    ):
        raise ValueError("Invalid topology research_permissions")
    return roles


@dataclass(frozen=True, slots=True)
class ResearchHooks:
    board: ResearchBoard
    changed: Callable[[], None]
    starting_policy: str = ""
    role: str = "worker"
    lane: str | None = None


class ResearchMailbox:
    def __init__(
        self, board: ResearchBoard, attempt: str, directory: str,
        execute: Callable[[str], tuple[int, str, str]], write: Callable[[str, bytes], None],
        changed: Callable[[], None], *, trial_workspace: str | None = None,
    ) -> None:
        self.board = board
        self.attempt = attempt
        self.directory = directory
        self.client = f"{directory}/research_actor.py"
        self.trial_workspace = trial_workspace
        self.execute, self.write, self.changed = execute, write, changed
        self.replies: dict[str, dict[str, Any]] = {}
        self.installed_handoff_assets: set[str] = set()
        self.last_sync = 0.0
        self.last_snapshot = b""

    def prepare(self) -> None:
        rc, _, _ = self.execute(f"mkdir -p {shlex.quote(self.directory + '/outbox')}")
        if rc:
            raise RuntimeError("Could not prepare the AR research inbox")
        self.write(self.client, Path(__file__).with_name("research_actor.py").read_bytes())
        self.poll(force=True)
        if self.trial_workspace is not None:
            self.write(f"{self.trial_workspace}/.hillclimb-research-client", (self.client + "\n").encode())

    def timer_notice(self) -> str:
        return f"python3 {shlex.quote(self.client)} notice || true\n"

    def instruction(self) -> str:
        tool = f"python3 {self.client}"
        trial_guidance = (
            "For a planned trial, call research_register_experiment, then run "
            "HILLCLIMB_EXPERIMENT_ID=<experiment_id> ./run_public_eval.sh to select the exact plan. "
            "The script records results and prints a trial ID. Use a scored trial ID as baseline_trial_id "
            "for comparisons on the same public suite. Cite the new trial ID with research_finding and give a "
            "hypothesis verdict (supported/refuted/inconclusive) and a policy decision (kept/reverted/undecided). "
            "For an inherited finding, locate it in research_read.handoffs and use its source reference as derived_from. "
            "Its exact baseline and candidate files are available at the reported sandbox_path locations. "
        ) if self.trial_workspace is not None else ""
        return (
            "\n\nResearch workflow: read research_read (or run " + tool + " read) before choosing your first experiment "
            "and periodically while working. Your task is assigned in that view. Use research_send to share hypotheses "
            "and findings, research_propose to register public diagnostics, research_claim for the next available task, "
            "and research_finding to record what you learned with checkpoint/report evidence. "
            + trial_guidance + "Shell tools use the same names without the research_ prefix and accept one JSON object argument. "
            "For example: " + tool + " finding '{\"text\":\"...\",\"evidence\":\"attempts/001/summary.json\"}'. "
            "Use research_ack with evidence to record action on operator guidance. "
            "Use research_complete with evidence for a qualitative task. Only scored evaluations can complete a measured objective. Keep improving the main objective within the limits."
        )

    def _public_trial(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        checkpoint = args.get("checkpoint")
        if self.trial_workspace is None or not isinstance(checkpoint, str) or not re.fullmatch(r"[0-9]{3,8}", checkpoint):
            raise ValueError("Invalid public trial checkpoint")
        if action == "trial_start":
            return self.board.start_trial(self.attempt, checkpoint, policy=args["policy"], suite=args["suite"],
                                          parent_trial_id=args.get("parent_trial_id"),
                                          exploratory=args.get("exploratory") is True,
                                          experiment_id=args.get("experiment_id"))
        status = args["status"]
        if status != "scored":
            return self.board.settle_trial(self.attempt, checkpoint, status=status)

        trial_id = f"{self.attempt}:{checkpoint}"
        trial = self.board.state().get("trials", {}).get(trial_id)
        if trial is None:
            raise ValueError("Trial was never started")
        if trial["status"] != "running":
            return trial
        root = shlex.quote(self.trial_workspace)
        run_dir = self.board.path.parent
        manifest_path = run_dir / "public-trials" / self.attempt / checkpoint / "replay.json"
        try:
            if manifest_path.is_file():
                with manifest_path.open("rb") as stream:
                    manifest = json.loads(stream.read(262145))
                files = {name: read_replay_file(run_dir, manifest["files"][name]) for name in REPLAY_FILES}
                runner = manifest["runner"]
            else:
                code, raw, _ = self.execute(f"python3 -c {shlex.quote(_READ_TRIAL_REPLAY)} {root} {checkpoint}")
                if code or not raw or len(raw) > 1_060_000:
                    raise ValueError("Public trial files or runner are unavailable")
                bundle = json.loads(raw)
                files = {name: base64.b64decode(bundle["files"][name], validate=True) for name in REPLAY_FILES}
                runner = bundle["runner"]
            report = validate_trial_replay(trial, files, runner)
            replay = archive_trial_replay(run_dir, trial, files, runner)
        except (KeyError, TypeError, ValueError) as error:
            return self.board.settle_trial(self.attempt, checkpoint, status="failed", detail=str(error))
        evidence = replay["files"]["summary.json"]
        return self.board.settle_trial(
            self.attempt, checkpoint, status=status, evidence=evidence["path"], evidence_sha256=evidence["sha256"],
            score=report["score"], episodes=report["episodes"], replay=replay, report=report,
        )

    def _install_handoff_files(self, inbox: dict[str, Any]) -> None:
        for handoff in inbox["handoffs"]:
            for trial in handoff["trials"].values():
                for asset in trial["files"].values():
                    relative = asset.pop("path")
                    destination = f"{self.directory}/{relative}"
                    if relative not in self.installed_handoff_assets:
                        source = self.board.path.parent / relative
                        with source.open("rb") as handle:
                            data = handle.read(262145)
                        if sha256(data).hexdigest() != asset["sha256"]:
                            raise RuntimeError("Finding handoff file differs from its pinned digest")
                        directory = shlex.quote(str(Path(destination).parent))
                        rc, _, _ = self.execute(f"mkdir -p {directory}")
                        if rc:
                            raise RuntimeError("Could not prepare the research handoff directory")
                        self.write(destination, data)
                        self.installed_handoff_assets.add(relative)
                    asset["sandbox_path"] = destination

    def poll(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_sync < 2:
            return
        self.last_sync = now
        queue = shlex.quote(self.directory + "/outbox")
        rc, stdout, _ = self.execute(f"python3 -c {shlex.quote(_READ_OUTBOX)} {queue}")
        if rc or len(stdout) > 300000:
            return
        try:
            commands = json.loads(stdout)
        except ValueError:
            return
        for key, command in commands.items():
            if not re.fullmatch(r"[a-f0-9]{32}", key) or key in self.replies:
                continue
            try:
                action = command["action"]
                args = command["arguments"]
                if not isinstance(action, str) or not isinstance(args, dict):
                    raise ValueError("Invalid command")
                if action in ("trial_start", "trial_finish"):
                    reply = self._public_trial(action, args)
                else:
                    reply = self.board.actor_action(self.attempt, key, action, args)
                self.replies[key] = {**reply, "state": "applied"}
            except (KeyError, TypeError, ValueError) as error:
                self.replies[key] = {"state": "rejected", "reason": str(error)}
        inbox = self.board.inbox(self.attempt)
        self._install_handoff_files(inbox)
        inbox["receipts"] = dict(list(self.replies.items())[-64:])
        raw = json.dumps(inbox).encode()
        if self.last_snapshot != raw:
            # Publish the reply before removing its outbox record.
            path = self.directory + "/inbox.json"
            self.write(path + ".next", raw)
            rc, _, _ = self.execute(f"mv -f {shlex.quote(path + '.next')} {shlex.quote(path)}")
            if rc:
                return
            self.last_snapshot = raw
        acknowledged = [shlex.quote(f"{self.directory}/outbox/{k}.json") for k in commands if k in self.replies]
        if acknowledged:
            self.execute("rm -f -- " + " ".join(acknowledged))
        self.changed()
