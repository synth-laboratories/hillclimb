"""Capability-scoped inner Agent Slot MCP server (`hillclimb mcp --agent-slot <token>`)."""

from __future__ import annotations

import importlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional, TextIO

from ..request.errors import RequestRefusalError
from ..request.skills import PathSecurityError, SkillBundle
from .agent_slot_schemas import (
    build_agent_slot_tool_schemas,
    execute_slot_temper_box_tool,
)
from .capabilities import _SUPPORTED_PROTOCOL_VERSIONS, MCP_PROTOCOL_VERSION, package_version
from .failures import _SEARCH_SPLITS, _inspect_ledger_failures
from .index_host import INDEX_TOOL_NAMES, CoreIndexTransport, IndexHost, IndexToolError, IndexTransport
from .index_ledger import INDEX_LEDGER_FILENAME, IndexLedger
from .session import _JsonRpcError
from .slot_board import SlotBoardStore, decode_slot_token, resolve_research_board_path

__all__ = [
    "AgentSlotMcpServer",
    "build_slot_manifest",
    "serve_agent_slot_stdio",
]

_SKILL_URI_RE = re.compile(
    r"^swarm://skills/(topology|caller)/([A-Za-z0-9._-]+)/(SKILL\.md|files/(.+))$"
)
_CONTENDER_ROLES = frozenset({"synthesizer", "coordinator"})


_CANONICAL_TEMPER_BOXES_DB_NAME = "temper_boxes.db"
_LEGACY_TEMPER_BOXES_DB_NAME = "temper_boxes.sqlite"


def _select_canonical_or_legacy_temper_db(canonical: Path) -> Path:
    resolved = canonical.expanduser().resolve()
    if resolved.is_file():
        return resolved
    legacy = (resolved.parent / _LEGACY_TEMPER_BOXES_DB_NAME).resolve()
    if legacy.is_file():
        return legacy
    return resolved


def _resolve_authority_temper_db_path() -> Optional[Path]:
    authority = sys.modules.get("hillclimb.temper.authority")
    if authority is None:
        try:
            authority = importlib.import_module("hillclimb.temper.authority")
        except ImportError:
            return None
    resolver = getattr(authority, "resolve_temper_boxes_db_path", None)
    if callable(resolver):
        return Path(resolver()).expanduser().resolve()
    return None


def _resolve_temper_boxes_db_path(manifest: Mapping[str, Any], run_dir: Optional[Path]) -> Path:
    manifest_db = manifest.get("temper_boxes_db")
    if isinstance(manifest_db, str) and manifest_db.strip():
        return Path(manifest_db).expanduser().resolve()
    env_db = os.environ.get("HILLCLIMB_TEMPER_BOXES_DB", "").strip()
    if env_db:
        return Path(env_db).expanduser().resolve()
    env_home = os.environ.get("HILLCLIMB_HOME", "").strip()
    if env_home:
        authority_path = _resolve_authority_temper_db_path()
        canonical = authority_path if authority_path is not None else (Path(env_home).expanduser().resolve() / _CANONICAL_TEMPER_BOXES_DB_NAME)
        return _select_canonical_or_legacy_temper_db(canonical)
    if run_dir is not None:
        return _select_canonical_or_legacy_temper_db(run_dir / _CANONICAL_TEMPER_BOXES_DB_NAME)
    authority_path = _resolve_authority_temper_db_path()
    canonical = authority_path if authority_path is not None else (Path.home() / ".hillclimb" / _CANONICAL_TEMPER_BOXES_DB_NAME)
    return _select_canonical_or_legacy_temper_db(canonical)


def _open_temper_box_store(db_path: Path) -> Any:
    mod = sys.modules.get("hillclimb.swarms_server.temper_boxes_store")
    if mod is None:
        mod = importlib.import_module("hillclimb.swarms_server.temper_boxes_store")
    return mod.TemperBoxStore(db_path)


def build_slot_manifest(
    *,
    context_bundle: Any,
    run_dir: Path,
    objectives: Mapping[str, Any],
    constraints: Mapping[str, Any],
    preferences: Mapping[str, Any],
    questions_max: int = 0,
    champion: Optional[Mapping[str, Any]] = None,
    contenders: Sequence[Mapping[str, Any]] = (),
    workspace_root: Optional[Path] = None,
    temper_boxes_db: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Build a self-contained JSON manifest for `<run_dir>/slots/<slot_tag>.json`."""
    base = dict(context_bundle.to_manifest_dict())
    base.update(
        {
            "run_dir": str(run_dir.resolve()),
            "workspace_root": str((workspace_root or run_dir).resolve()),
            "objectives": dict(objectives),
            "constraints": dict(constraints),
            "preferences": dict(preferences),
            "questions_max": int(questions_max),
            "champion": dict(champion or {}),
            "contenders": [dict(c) for c in contenders],
            "skills": [b.to_dict(include_content=True) for b in context_bundle.visible_skills],
        }
    )
    if temper_boxes_db is not None:
        base["temper_boxes_db"] = str(Path(temper_boxes_db).expanduser().resolve())
    return base


class AgentSlotMcpServer:
    """Zero-trust slot-scoped MCP server projecting `swarm://*`, `prompts/*`, and `swarm_*`."""

    def __init__(
        self,
        *,
        slot_token: Optional[str] = None,
        manifest: Optional[Mapping[str, Any]] = None,
        secret: Optional[bytes] = None,
        train_evaluator: Optional[Callable[[Mapping[str, str]], Mapping[str, Any]]] = None,
        on_pause_question: Optional[Callable[[Mapping[str, Any]], None]] = None,
        index_transport: Optional[IndexTransport] = None,
        out: TextIO = sys.stdout,
    ) -> None:
        if manifest is None:
            if not slot_token:
                raise ValueError("AgentSlotMcpServer requires either slot_token or manifest")
            claims = decode_slot_token(slot_token, secret=secret)
            manifest_path = Path(claims.manifest_path).resolve()
            if not manifest_path.is_file() or manifest_path.is_symlink():
                raise ValueError(f"Agent slot manifest missing or unsafe: {manifest_path}")
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, Mapping):
                raise ValueError("Agent slot manifest must be a JSON object")
            if str(loaded.get("slot_tag")) != claims.slot_tag or str(loaded.get("role")) != claims.role:
                raise ValueError("Agent slot token claims do not match persisted slot manifest")
            manifest = loaded

        self._manifest: dict[str, Any] = dict(manifest)
        self._run_id = str(self._manifest["run_id"])
        self._slot_tag = str(self._manifest["slot_tag"])
        self._role = str(self._manifest["role"]).strip().lower().lstrip("@")
        self._run_dir = Path(str(self._manifest["run_dir"])).resolve()
        self._workspace_root = Path(str(self._manifest.get("workspace_root") or self._run_dir)).resolve()
        self._started_mono = time.monotonic()
        self._out = out
        self._write_lock = threading.Lock()
        self._closed = False
        self._train_evaluator = train_evaluator
        self._on_pause_question = on_pause_question

        self._skills: dict[str, SkillBundle] = {}
        for item in self._manifest.get("skills") or ():
            if isinstance(item, Mapping):
                bundle = SkillBundle.from_wire(item, expected_namespace=None)
                if bundle.matches_role(self._role):
                    self._skills[bundle.skill_id] = bundle

        self._board = SlotBoardStore(resolve_research_board_path(self._run_dir))
        self._temper_boxes_db_path = _resolve_temper_boxes_db_path(self._manifest, self._run_dir)
        self._temper_boxes: Any = None
        self._index_transport = index_transport
        self._index_host: Optional[IndexHost] = None

    @property
    def board(self) -> SlotBoardStore:
        return self._board

    def _get_temper_box_store(self) -> Any:
        if self._temper_boxes is None:
            self._temper_boxes = _open_temper_box_store(self._temper_boxes_db_path)
        return self._temper_boxes

    def _index(self) -> IndexHost:
        if self._index_host is None:
            self._index_host = IndexHost(
                run_id=self._run_id,
                slot_tag=self._slot_tag,
                role=self._role,
                allow_index_search=bool(self._manifest.get("allow_index_search")),
                deep_cap_usd_micros=int(self._manifest.get("index_deep_max_charge_usd_micros") or 0),
                slot_budget_usd_micros=int(self._manifest.get("cost_budget_usd_micros") or 0),
                ledger=IndexLedger(self._run_dir / INDEX_LEDGER_FILENAME),
                transport=self._index_transport or CoreIndexTransport(),
            )
        return self._index_host

    def close(self) -> None:
        with self._write_lock:
            self._closed = True
        self._board.close()
        if self._index_host is not None:
            self._index_host.close()
        if self._temper_boxes is not None:
            self._temper_boxes.close()
            self._temper_boxes = None

    def _questions_remaining(self) -> int:
        mode = str(self._manifest.get("question_mode") or "autonomous")
        if mode == "autonomous":
            return 0
        q_max = int(self._manifest.get("questions_max") or 0)
        return max(0, q_max - self._board.count_questions())

    def _budget_snapshot(self) -> dict[str, Any]:
        wall_max = int(self._manifest.get("wall_seconds_max") or 60)
        elapsed = max(0.0, time.monotonic() - self._started_mono)
        rem_wall = max(0.0, float(wall_max) - elapsed)
        eval_max = self._manifest.get("eval_calls_max")
        eval_used = self._board.get_eval_calls(self._slot_tag)
        eval_rem = (max(0, int(eval_max) - eval_used) if type(eval_max) is int else None)
        pressure = "wrap_up" if rem_wall <= max(15.0, 0.15 * wall_max) else "normal"
        return {
            "slot_tag": self._slot_tag,
            "role": self._role,
            "cost_budget_usd_micros": int(self._manifest.get("cost_budget_usd_micros") or 0),
            "wall_seconds_max": wall_max,
            "wall_seconds_remaining": round(rem_wall, 2),
            "eval_calls_used": eval_used,
            "eval_calls_remaining": eval_rem,
            "wrap_up_pressure": pressure,
        }

    def _read_skill_entry(self, skill_id: str, rel_path: str = "SKILL.md") -> dict[str, Any]:
        bundle = self._skills.get(skill_id)
        if bundle is None:
            raise _JsonRpcError(
                -32602,
                f"skill_not_authorized_or_missing: {skill_id!r} is not granted to role {self._role!r}",
            )
        allow_scripts = bool(self._manifest.get("allow_skill_scripts"))
        try:
            text = bundle.read_file(rel_path or "SKILL.md", allow_scripts=allow_scripts)
        except RequestRefusalError as exc:
            raise _JsonRpcError(-32602, f"{exc.code}: {exc}") from exc
        except (PathSecurityError, KeyError) as exc:
            raise _JsonRpcError(-32602, str(exc)) from exc
        norm = (rel_path or "SKILL.md").strip().lstrip("/")
        self._board.record_skill_read(slot_tag=self._slot_tag, skill_id=skill_id, rel_path=norm)
        return {
            "skill_id": bundle.skill_id,
            "namespace": bundle.namespace.value,
            "name": bundle.name,
            "path": norm,
            "digest_sha256": bundle.digest_sha256,
            "text": text,
            "available_files": [
                f.rel_path for f in bundle.files if not f.is_script or allow_scripts
            ],
        }

    def _list_prompts(self) -> list[dict[str, Any]]:
        return [
            {
                "name": bundle.prompt_name,
                "description": bundle.description,
                "arguments": [],
            }
            for bundle in sorted(self._skills.values(), key=lambda b: b.skill_id)
        ]

    def _get_prompt(self, name: str) -> dict[str, Any]:
        parts = name.strip().split(":", 2)
        if len(parts) != 3 or parts[0] != "skill":
            raise _JsonRpcError(-32602, f"Unknown prompt {name!r}; expected 'skill:<namespace>:<name>'")
        skill_id = f"{parts[1]}/{parts[2]}"
        doc = self._read_skill_entry(skill_id, "SKILL.md")
        extras = [p for p in doc["available_files"] if p != "SKILL.md"]
        manifest_tail = ""
        if extras:
            manifest_tail = "\n\n## Bundled Skill Files\n" + "\n".join(
                f"- `swarm://skills/{skill_id}/files/{p}`" for p in extras
            )
        return {
            "description": self._skills[skill_id].description,
            "messages": [
                {
                    "role": "user",
                    "content": {"type": "text", "text": doc["text"] + manifest_tail},
                }
            ],
        }

    def _list_resources(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = [
            {"uri": "swarm://skills/catalog", "name": "Visible skill catalog", "mimeType": "application/json"},
            {"uri": "swarm://contract/objectives", "name": "Run objectives contract", "mimeType": "application/json"},
            {"uri": "swarm://contract/constraints", "name": "Candidate & sandbox constraints", "mimeType": "application/json"},
            {"uri": "swarm://run/budget", "name": "Live slot budget & wall time", "mimeType": "application/json"},
            {"uri": "swarm://run/index_spend", "name": "Run Index spend line (Core receipts)", "mimeType": "application/json"},
            {"uri": "swarm://run/preferences", "name": "Search posture & guidance", "mimeType": "application/json"},
            {"uri": "swarm://run/messages", "name": "Operator steering messages", "mimeType": "application/json"},
            {"uri": "swarm://lineage/champion", "name": "Current champion policy", "mimeType": "application/json"},
            {"uri": "swarm://board/hypotheses", "name": "Swarm hypotheses board", "mimeType": "application/json"},
            {"uri": "swarm://board/findings", "name": "Verified swarm findings", "mimeType": "application/json"},
            {"uri": "swarm://board/dead-ends", "name": "Recorded dead ends", "mimeType": "application/json"},
            {"uri": "swarm://board/claims", "name": "Active hypothesis claims", "mimeType": "application/json"},
        ]
        if self._role in _CONTENDER_ROLES:
            items.append(
                {
                    "uri": "swarm://lineage/contenders",
                    "name": "Top contender branches (@synthesizer)",
                    "mimeType": "application/json",
                }
            )
        for bundle in sorted(self._skills.values(), key=lambda b: b.skill_id):
            items.append(
                {
                    "uri": f"swarm://skills/{bundle.skill_id}/SKILL.md",
                    "name": f"Skill {bundle.skill_id}",
                    "mimeType": "text/markdown",
                }
            )
        return items

    def _read_resource(self, uri: str) -> dict[str, Any]:
        clean = uri.strip()
        if "heldout" in clean.lower() or "final_test" in clean.lower():
            raise _JsonRpcError(-32602, "split_fence_violation: heldout/final_test resources are sealed")

        skill_match = _SKILL_URI_RE.fullmatch(clean)
        if skill_match is not None:
            ns, name, tail, rel_file = skill_match.groups()
            rel = "SKILL.md" if tail == "SKILL.md" else str(rel_file)
            doc = self._read_skill_entry(f"{ns}/{name}", rel)
            mime = "text/markdown" if rel.endswith(".md") else "text/plain"
            return {"contents": [{"uri": clean, "mimeType": mime, "text": doc["text"]}]}

        allow_scripts = bool(self._manifest.get("allow_skill_scripts"))
        payload: Any
        if clean == "swarm://skills/catalog":
            payload = {
                "role": self._role,
                "skills": [
                    {
                        "skill_id": b.skill_id,
                        "namespace": b.namespace.value,
                        "name": b.name,
                        "description": b.description,
                        "digest_sha256": b.digest_sha256,
                        "files": [f.rel_path for f in b.files if not f.is_script or allow_scripts],
                    }
                    for b in sorted(self._skills.values(), key=lambda item: item.skill_id)
                ],
            }
        elif clean == "swarm://contract/objectives":
            obj = dict(self._manifest.get("objectives") or {})
            obj.pop("heldout", None)
            payload = obj
        elif clean == "swarm://contract/constraints":
            payload = {
                "mutable_levers": list(self._manifest.get("mutable_levers") or ()),
                "allow_harness": bool(self._manifest.get("allow_harness")),
                "frozen_paths": list(self._manifest.get("frozen_paths") or ()),
                **(dict(self._manifest.get("constraints") or {})),
            }
        elif clean == "swarm://run/index_spend":
            payload = self._index().spend_line()
        elif clean == "swarm://run/budget":
            payload = self._budget_snapshot()
        elif clean == "swarm://run/preferences":
            payload = dict(self._manifest.get("preferences") or {})
        elif clean == "swarm://run/messages":
            msg_path = self._run_dir / "messages.jsonl"
            msgs: list[dict[str, Any]] = []
            if msg_path.is_file() and not msg_path.is_symlink():
                for line in msg_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        parsed = json.loads(line)
                        if isinstance(parsed, Mapping):
                            msgs.append(dict(parsed))
            payload = {"messages": msgs}
        elif clean == "swarm://lineage/champion":
            champ = dict(self._manifest.get("champion") or {})
            champ.pop("heldout_score", None)
            payload = champ
        elif clean == "swarm://lineage/contenders":
            if self._role not in _CONTENDER_ROLES:
                raise _JsonRpcError(
                    -32602,
                    f"role_not_authorized: swarm://lineage/contenders requires role in {sorted(_CONTENDER_ROLES)}, got {self._role!r}",
                )
            contenders = []
            for item in self._manifest.get("contenders") or ():
                if isinstance(item, Mapping):
                    copy_c = dict(item)
                    copy_c.pop("heldout_score", None)
                    contenders.append(copy_c)
            payload = {"contenders": contenders}
        elif clean.startswith("swarm://board/"):
            channel = clean.removeprefix("swarm://board/")
            payload = {"channel": channel, "items": self._board.list_channel(channel)}
        else:
            raise _JsonRpcError(-32602, f"Unsupported swarm resource URI: {clean!r}")

        return {
            "contents": [
                {
                    "uri": clean,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            ]
        }

    def _tool_definitions(self) -> list[dict[str, Any]]:
        return build_agent_slot_tool_schemas(
            allow_context_files=bool(self._manifest.get("allow_context_files")),
            allow_context_search=bool(self._manifest.get("allow_context_search")),
            questions_remaining=self._questions_remaining(),
            allow_index_search=bool(self._manifest.get("allow_index_search")),
            index_deep_cap_usd_micros=int(self._manifest.get("index_deep_max_charge_usd_micros") or 0),
        )

    def _validate_candidate_map(self, raw_cand: object) -> tuple[bool, list[str], dict[str, str]]:
        if not isinstance(raw_cand, Mapping) or not raw_cand:
            raise ValueError("candidate must be a non-empty lever->text object")
        cand = {str(k): str(v) for k, v in raw_cand.items()}
        violations: list[str] = []
        allowed = tuple(str(x) for x in (self._manifest.get("mutable_levers") or ()))
        frozen = set(str(x) for x in (self._manifest.get("frozen_paths") or ()))
        allow_harness = bool(self._manifest.get("allow_harness"))
        for lever_id in cand:
            if lever_id in frozen:
                violations.append(f"frozen_path:{lever_id}")
            elif allowed and lever_id not in allowed and not allow_harness:
                violations.append(f"write_mask_disallowed:{lever_id}")
        constraints = self._manifest.get("constraints")
        fmt = constraints.get("format") if isinstance(constraints, Mapping) else None
        if isinstance(fmt, Mapping):
            chars_max = fmt.get("characters_max")
            placeholders = fmt.get("required_placeholders") or ()
            for lever_id, text in cand.items():
                if type(chars_max) is int and len(text) > chars_max:
                    violations.append(f"characters_max:{lever_id}:{len(text)}>{chars_max}")
                for ph in placeholders:
                    if str(ph) not in text:
                        violations.append(f"missing_placeholder:{lever_id}:{ph}")
        return (len(violations) == 0), violations, cand

    def _resolve_granted_context_file(self, rel_str: str) -> Path:
        if not bool(self._manifest.get("allow_context_files")):
            raise _JsonRpcError(-32602, "capability_not_granted: context.files is empty")
        granted = [str(p) for p in (self._manifest.get("context_files") or ())]
        if rel_str not in granted:
            raise _JsonRpcError(-32602, f"context_file_not_granted: {rel_str!r}")
        if "heldout" in rel_str.lower() or "final_test" in rel_str.lower():
            raise PathSecurityError(f"Split-fence refusal on context file {rel_str!r}")
        candidate = (self._workspace_root / rel_str).resolve()
        if not candidate.is_relative_to(self._workspace_root) or candidate.is_symlink():
            raise PathSecurityError(f"Unsafe or symlinked context path {rel_str!r}")
        if not candidate.is_file():
            raise ValueError(f"Granted context file not found: {rel_str!r}")
        return candidate

    def _call_tool(self, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        if name in INDEX_TOOL_NAMES:
            return self._index().call(name, arguments)
        if name == "swarm_check_candidate":
            ok, violations, _ = self._validate_candidate_map(arguments.get("candidate"))
            return {"valid": ok, "violations": violations}

        if name == "swarm_evaluate_train":
            ok, violations, cand = self._validate_candidate_map(arguments.get("candidate"))
            if not ok:
                return {"accepted": False, "split": "train", "violations": violations, "score": None}
            eval_max = self._manifest.get("eval_calls_max")
            used = self._board.increment_eval_calls(
                self._slot_tag,
                eval_calls_max=int(eval_max) if type(eval_max) is int else None,
            )
            if self._train_evaluator is not None:
                res = dict(self._train_evaluator(cand))
                res.pop("heldout_score", None)
                res.pop("final_test_score", None)
                res["split"] = "train"
                res["eval_calls_used"] = used
                return res
            return {
                "accepted": True,
                "split": "train",
                "eval_calls_used": used,
                "score": float((self._manifest.get("champion") or {}).get("train_score") or 0.0),
            }

        if name == "swarm_skill_read":
            skill_id = arguments.get("skill_id")
            if not isinstance(skill_id, str) or not skill_id.strip():
                raise ValueError("skill_id must be a non-empty string")
            rel_path = str(arguments.get("path") or "SKILL.md")
            return self._read_skill_entry(skill_id.strip(), rel_path)

        if name == "swarm_context_list":
            if not bool(self._manifest.get("allow_context_files")):
                raise _JsonRpcError(-32602, "capability_not_granted: swarm_context_list disabled")
            return {"files": list(self._manifest.get("context_files") or ())}

        if name == "swarm_context_read":
            if not bool(self._manifest.get("allow_context_files")):
                raise _JsonRpcError(-32602, "capability_not_granted: swarm_context_read disabled")
            path_arg = arguments.get("path")
            if not isinstance(path_arg, str) or not path_arg.strip():
                raise ValueError("path must be a non-empty string")
            resolved = self._resolve_granted_context_file(path_arg.strip())
            max_b = int(self._manifest.get("context_bytes_max") or 262_144)
            raw = resolved.read_bytes()
            return {
                "path": path_arg.strip(),
                "truncated": len(raw) > max_b,
                "text": raw[:max_b].decode("utf-8", errors="replace"),
            }

        if name == "swarm_context_search":
            if not (
                bool(self._manifest.get("allow_context_files"))
                and bool(self._manifest.get("allow_context_search"))
            ):
                raise _JsonRpcError(-32602, "capability_not_granted: swarm_context_search disabled")
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string")
            needle = query.strip().lower()
            matches: list[dict[str, Any]] = []
            for rel in self._manifest.get("context_files") or ():
                resolved = self._resolve_granted_context_file(str(rel))
                for lineno, line in enumerate(
                    resolved.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
                ):
                    if needle in line.lower():
                        matches.append({"path": str(rel), "line": lineno, "snippet": line[:240]})
                        if len(matches) >= 25:
                            return {"query": query, "matches": matches}
            return {"query": query, "matches": matches}

        if name == "swarm_inspect_failures":
            limit = int(arguments.get("limit") or 10)
            policy_id = arguments.get("policy_id")
            pol_str = str(policy_id) if isinstance(policy_id, str) and policy_id.strip() else None
            failures: list[dict[str, Any]] = []
            if (self._run_dir / "ledger.sqlite").is_file():
                failures = _inspect_ledger_failures(self._run_dir, policy_id=pol_str, limit=limit)
            elif (self._run_dir / "events.jsonl").is_file():
                for line in (self._run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    ev = json.loads(line)
                    if not isinstance(ev, Mapping) or ev.get("split") in ("heldout", "final_test"):
                        continue
                    if any(tok in str(ev.get("kind") or "") for tok in ("fail", "reject", "disqualif", "error")):
                        failures.append(dict(ev))
            return {
                "splits": sorted(_SEARCH_SPLITS),
                "failures": failures[:limit],
                "count": min(len(failures), limit),
            }

        if name == "swarm_claim_work":
            return self._board.claim_work(
                claim_key=str(arguments.get("claim_key") or ""),
                slot_tag=self._slot_tag,
                role=self._role,
                hypothesis=str(arguments.get("hypothesis") or ""),
            )

        if name == "swarm_post_finding":
            return self._board.post_entry(
                channel="findings",
                slot_tag=self._slot_tag,
                role=self._role,
                title=str(arguments.get("title") or ""),
                body=str(arguments.get("body") or ""),
                evidence=str(arguments["evidence"]) if isinstance(arguments.get("evidence"), str) else None,
            )

        if name == "swarm_record_dead_end":
            return self._board.post_entry(
                channel="dead-ends",
                slot_tag=self._slot_tag,
                role=self._role,
                title=str(arguments.get("title") or ""),
                body=str(arguments.get("reason") or ""),
                evidence=None,
            )

        if name == "swarm_list_temper_box_templates":
            return execute_slot_temper_box_tool(
                store=None, run_id=self._run_id, slot_tag=self._slot_tag, name=name, arguments=arguments
            )

        if name in {"swarm_list_temper_boxes", "swarm_create_temper_box", "swarm_update_temper_box"}:
            return execute_slot_temper_box_tool(
                store=self._get_temper_box_store(),
                run_id=self._run_id,
                slot_tag=self._slot_tag,
                name=name,
                arguments=arguments,
            )

        if name == "swarm_ask_question":
            q_mode = str(self._manifest.get("question_mode") or "autonomous")
            if q_mode == "autonomous":
                raise _JsonRpcError(
                    -32602, "capability_not_granted: swarm_ask_question is disabled in autonomous mode"
                )
            q_max = int(self._manifest.get("questions_max") or 0)
            if q_max <= 0:
                raise _JsonRpcError(-32602, "capability_not_granted: questions_max is 0")
            question = arguments.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("question must be a non-empty string")
            pause_run = q_mode == "pause_on_question"
            recorded = self._board.record_question(
                slot_tag=self._slot_tag,
                role=self._role,
                question=question,
                context=str(arguments["context"]) if isinstance(arguments.get("context"), str) else None,
                questions_max=q_max,
                pause_on_question=pause_run,
            )
            if pause_run and not recorded["deduplicated"]:
                pause_doc = {
                    "run_id": self._run_id,
                    "slot_tag": self._slot_tag,
                    "state": "paused",
                    "pause": {"cause": "awaiting_user_input", "question_id": recorded["question_id"]},
                    "sandboxes_released": True,
                }
                (self._run_dir / "pause_state.json").write_text(
                    json.dumps(pause_doc, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                if self._on_pause_question is not None:
                    self._on_pause_question(pause_doc)
                recorded["run_paused"] = True
                recorded["sandboxes_released"] = True
            else:
                recorded["run_paused"] = False
            return recorded

        if name == "swarm_list_algorithms":
            from ..launcher import ALGORITHMS

            opt_filter = str(arguments.get("optimizer_type") or "all").strip().lower()
            if opt_filter not in {"all", "specialty", "autoresearch"}:
                raise _JsonRpcError(-32602, f"Unsupported optimizer_type: {opt_filter!r}")
            items = [
                dict(entry)
                for entry in ALGORITHMS
                if opt_filter == "all" or entry.get("optimizer_type") == opt_filter
            ]
            return {"count": len(items), "optimizer_type": opt_filter, "algorithms": items}

        raise _JsonRpcError(-32602, f"Unknown slot tool: {name}")

    def _dispatch(self, method: str, params: Mapping[str, object]) -> dict[str, Any]:
        if method == "initialize":
            client_ver = params.get("protocolVersion")
            negotiated = (
                str(client_ver)
                if isinstance(client_ver, str) and client_ver in _SUPPORTED_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return {
                "protocolVersion": negotiated,
                "capabilities": {
                    "prompts": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "tools": {"listChanged": False},
                },
                "serverInfo": {"name": "hillclimb-agent-slot-mcp", "version": package_version()},
            }
        if method == "ping":
            return {}
        if method == "prompts/list":
            return {"prompts": self._list_prompts()}
        if method == "prompts/get":
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise _JsonRpcError(-32602, "prompts/get requires string name")
            return self._get_prompt(name)
        if method == "resources/list":
            return {"resources": self._list_resources()}
        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                raise _JsonRpcError(-32602, "resources/read requires string uri")
            return self._read_resource(uri)
        if method == "tools/list":
            return {"tools": self._tool_definitions()}
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise _JsonRpcError(-32602, "tools/call requires string name")
            raw_args = params.get("arguments")
            if raw_args is None:
                args: Mapping[str, object] = {}
            elif isinstance(raw_args, Mapping):
                args = raw_args
            else:
                raise _JsonRpcError(-32602, "tools/call arguments must be an object")
            try:
                payload = self._call_tool(name, args)
            except _JsonRpcError:
                raise
            except IndexToolError as exc:
                err = exc.to_payload()
                return {"content": [{"type": "text", "text": json.dumps(err)}], "structuredContent": err, "isError": True}
            except (PathSecurityError, RequestRefusalError, ValueError, OSError, sqlite3.Error) as exc:
                return {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                }
            return {
                "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                "structuredContent": payload,
                "isError": False,
            }
        raise _JsonRpcError(-32601, f"Method not found: {method}")

    def handle_message(self, message: object) -> Optional[dict[str, object]]:
        if not isinstance(message, Mapping):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        has_id = "id" in message
        req_id = message.get("id")
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return None if not has_id else {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request"}}
        raw_params = message.get("params")
        if raw_params is None:
            params: Mapping[str, object] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            return None if not has_id else {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        if not has_id:
            return None
        try:
            result = self._dispatch(str(message["method"]), params)
        except _JsonRpcError as err:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": err.code, "message": err.message},
            }
        except (PathSecurityError, RequestRefusalError, ValueError, OSError, sqlite3.Error) as err:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(err)}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def serve(self, *, inp: TextIO = sys.stdin) -> None:
        try:
            while True:
                line = inp.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    decoded = json.loads(stripped)
                except ValueError as err:
                    self._emit({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {err}"}})
                    continue
                resp = self.handle_message(decoded)
                if resp is not None:
                    self._emit(resp)
        finally:
            self.close()

    def _emit(self, payload: Mapping[str, object]) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._write_lock:
            if not self._closed:
                self._out.write(encoded + "\n")
                self._out.flush()


def serve_agent_slot_stdio(
    slot_token: str,
    *,
    inp: TextIO = sys.stdin,
    out: TextIO = sys.stdout,
) -> None:
    """Entrypoint for `hillclimb mcp --agent-slot <token>`."""
    server = AgentSlotMcpServer(slot_token=slot_token, out=out)
    server.serve(inp=inp)
