"""Persist completed Craftax public attempts before the actor sandbox goes away."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from pathlib import Path
import shlex
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from typing import Callable

from ...candidate_handoff import CandidateHandoff

_LOGGER = logging.getLogger(__name__)

# Runs inside the sandbox. Archive the policy compiled by the public evaluator,
# never the actor's mutable submission. Read only bounded, regular attempt files.
_SCAN = """
import base64, json, os, re, stat, sys
from pathlib import Path

def read(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 262144:
            raise ValueError('invalid attempt file')
        data = stream.read(262145)
        if len(data) > 262144:
            raise ValueError('attempt file too large')
        return data

root = Path(sys.argv[1])
best = float(sys.argv[2])
winner = None
if root.is_symlink():
    sys.exit(0)
for attempt in sorted(root.iterdir()):
    if not re.fullmatch(r'[0-9]{1,8}', attempt.name) or attempt.is_symlink():
        continue
    try:
        report = read(attempt / 'summary.json')
        doc = json.loads(report)
        score, count = doc.get('score'), doc.get('episodes')
        if (doc.get('schema') != 'cybernetics-rs.craftax-classic-rust-policy.summary.v1'
            or type(score) not in (int, float) or not 0 <= score <= 1 or score <= best
            or type(count) is not int or count < 1
            or not isinstance(doc.get('per_episode'), list) or len(doc['per_episode']) != count):
            continue
        policy = read(attempt / 'policy.rs')
        if policy:
            best = score
            winner = (attempt.name, score, count, policy, report)
    except (OSError, ValueError, AttributeError):
        continue
if winner is not None:
    attempt, score, count, policy, report = winner
    print(json.dumps([attempt, score, count, base64.b64encode(policy).decode(), base64.b64encode(report).decode()]))
"""


class CraftaxCheckpoint:
    def __init__(self, *, archive: Path, slot_tag: str, attempts_path: str,
                 exec_fn: Callable[[str], tuple[int, str, str]],
                 on_saved: Callable[[CandidateHandoff], None]) -> None:
        self.archive = archive
        self.slot_tag = slot_tag
        self.attempts_path = attempts_path
        self.exec_fn = exec_fn
        self.on_saved = on_saved
        self.best: CandidateHandoff | None = None
        self.policy: bytes | None = None

    def capture(self, *, exec_fn: Callable[[str], tuple[int, str, str]] | None = None) -> None:
        if self.best is not None and self.best.public_score >= 1:
            return
        threshold = self.best.public_score if self.best else -1.0
        command = f"python3 -c {shlex.quote(_SCAN)} {shlex.quote(self.attempts_path)} {threshold}"
        try:
            rc, stdout, _ = (exec_fn or self.exec_fn)(command)
            if rc or not stdout.strip() or len(stdout) > 710_000:
                return
            attempt, score, count, policy64, report64 = json.loads(stdout)
            policy = base64.b64decode(policy64, validate=True)
            report = base64.b64decode(report64, validate=True)
            policy.decode("utf-8")
            if not policy or len(policy) > 262144 or len(report) > 262144:
                return
            digest = hashlib.sha256(policy).hexdigest()
            checkpoint = CandidateHandoff.parse({
                "slot_tag": self.slot_tag, "attempt": attempt, "policy_sha256": digest,
                "public_score": score, "public_episodes": count, "state": "saved",
            })
            if checkpoint is None or checkpoint.public_score <= threshold:
                return
            document = json.loads(report)
            if (not isinstance(document, dict)
                or document.get("schema") != "cybernetics-rs.craftax-classic-rust-policy.summary.v1"
                or document.get("score") != score or document.get("episodes") != count):
                return
            self.archive.mkdir(parents=True, exist_ok=True)
            target = self.archive / f"{attempt}-{digest}"
            if not target.exists():
                with TemporaryDirectory(dir=self.archive) as scratch:
                    staged = Path(scratch) / "checkpoint"
                    staged.mkdir()
                    (staged / "policy.rs").write_bytes(policy)
                    (staged / "summary.json").write_bytes(report)
                    (staged / "checkpoint.json").write_text(json.dumps(checkpoint.to_payload()), encoding="utf-8")
                    staged.rename(target)
        except (OSError, SubprocessError, TypeError, ValueError):
            _LOGGER.warning("Could not save Craftax checkpoint for %s", self.slot_tag, exc_info=True)
            return
        self.best, self.policy = checkpoint, policy
        self.on_saved(checkpoint)
