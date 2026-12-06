"""Isolated AR-SINGLE controller-patch benchmark harness and verifier (Gaps 4 & 9)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .comparison import (
    ArmExecutionReceipt,
    ComparisonRecordV1,
    PilotCalibrationReport,
    apply_setup_cost_rule,
    calibrate_baseline_pilot,
    evaluate_paired_comparison,
)
from .controller_target import (
    ControllerTargetSpec,
    PatchScopeViolation,
    ValidatedPatchReceipt,
    apply_controller_patch_cleanly,
    canonical_file_map_patch_bytes,
    compute_tree_sha256,
    sha256_bytes,
    sha256_file,
)
from .harness_workloads import (
    BASELINE_CRAFTAX_SEED_POLICY,
    CaseEvalTelemetry,
    DeterministicCraftaxHarnessScorer,
    PolicyCaseScorer,
    build_default_ar_single_workload,
    score_case_group,
)
from .manifests import (
    ObjectiveDirection,
    SourceManifestV1,
    WorkloadManifestV1,
    verify_hydrated_source_bundle,
)
from .proposers import policy_sha

__all__ = [
    "BASELINE_CRAFTAX_SEED_POLICY",
    "CaseEvalTelemetry",
    "DeterministicCraftaxHarnessScorer",
    "PolicyCaseScorer",
    "build_default_ar_single_workload",
    "run_arm_in_isolation",
    "run_controller_benchmark",
]


def _run_subprocess_json(cmd: list[str], *, env: dict[str, str], cwd: Path, timeout: int) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    payload: dict[str, Any] = {}
    stdout = proc.stdout.strip()
    if stdout:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = {"raw_stdout": stdout[-1000:]}
    if proc.stderr.strip():
        payload.setdefault("stderr", proc.stderr.strip()[-1000:])
    return proc.returncode, payload


def _isolated_env(staged_src: Path) -> dict[str, str]:
    """Minimal child environment excluding workspace secrets and parent source paths."""
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "AR_STAGED_SRC": str(staged_src),
    }


def _persist_arm_receipt(arm_root: Path, receipt: ArmExecutionReceipt) -> ArmExecutionReceipt:
    (arm_root / "arm_receipt.json").write_text(
        json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def _make_failed_arm(
    *,
    arm_root: Path,
    arm_role: str,
    patch_sha256: str,
    base_tree_sha256: str,
    resulting_tree_sha256: str | None,
    build_status: str,
    terminal_status: str,
    stop_reason: str,
    setup_cost_usd: float | None,
    error_detail: str,
    summary_path: str | None = None,
    replay_passed: bool | None = None,
    replay_report_path: str | None = None,
    loaded_runtime_sha256: str | None = None,
    loaded_schedule_sha256: str | None = None,
    scheduler_policy_name: str | None = None,
    execution_verified: bool = False,
    eval_cost_usd: float | None = 0.0,
    total_cost_usd: float | None = None,
    cost_measured: bool | None = None,
    total_wall_seconds: float = 0.0,
    evaluations_used: int = 0,
    tokens_used: int = 0,
) -> ArmExecutionReceipt:
    eff_cost_measured = (setup_cost_usd is not None and eval_cost_usd is not None) if cost_measured is None else cost_measured
    return _persist_arm_receipt(
        arm_root,
        ArmExecutionReceipt(
            arm_role=arm_role,
            patch_sha256=patch_sha256,
            base_tree_sha256=base_tree_sha256,
            resulting_tree_sha256=resulting_tree_sha256,
            build_status=build_status,
            loaded_runtime_sha256=loaded_runtime_sha256,
            loaded_schedule_sha256=loaded_schedule_sha256,
            scheduler_policy_name=scheduler_policy_name,
            execution_verified=execution_verified,
            terminal_status=terminal_status,
            stop_reason=stop_reason,
            champion_policy_id=None,
            baseline_seed_public_score=None,
            baseline_seed_heldout_score=None,
            public_screening_score=None,
            sealed_heldout_score=None,
            selection_case_scores={},
            heldout_case_scores={},
            case_coverage=0.0,
            time_to_first_promotion_seconds=None,
            cost_to_first_promotion_usd=None,
            eval_cost_usd=eval_cost_usd if eff_cost_measured else None,
            setup_cost_usd=setup_cost_usd,
            total_cost_usd=total_cost_usd,
            cost_measured=eff_cost_measured,
            total_wall_seconds=total_wall_seconds,
            evaluations_used=evaluations_used,
            tokens_used=tokens_used,
            replay_passed=replay_passed,
            error_detail=error_detail,
            replay_report_path=replay_report_path,
            summary_path=summary_path,
        ),
    )


def run_arm_in_isolation(
    *,
    arm_role: str,
    clean_source_dir: Path,
    arm_dir: Path,
    target: ControllerTargetSpec,
    workload: WorkloadManifestV1,
    scorer: PolicyCaseScorer,
    seed_map: Mapping[str, str],
    patch_text: str | None = None,
    file_map: Mapping[str, str] | None = None,
    setup_cost_usd: float | None = 0.05,
    steps_bound: int = 8,
    min_actor_seconds: int = 30,
    use_virtual_clock: bool = True,
    require_replay_pass: bool = True,
) -> ArmExecutionReceipt:
    """Validate, stage, build, replay-check, and execute one controller arm in an isolated child process."""
    arm_root = arm_dir.resolve()
    if arm_root.exists():
        shutil.rmtree(arm_root)
    arm_root.mkdir(parents=True, exist_ok=True)
    staged_tree = arm_root / "staged_tree"
    runtime_out = arm_root / "runtime_out"
    child_cwd = arm_root / "isolated_cwd"
    runtime_out.mkdir(parents=True, exist_ok=True)
    child_cwd.mkdir(parents=True, exist_ok=True)

    # 1. Pre-build Gate: validate patch scope strictly BEFORE copying or executing anything.
    raw_patch_sha = (
        sha256_bytes(patch_text.encode("utf-8"))
        if patch_text is not None
        else sha256_bytes(canonical_file_map_patch_bytes(file_map or {}))
    )
    base_tree_sha = sha256_bytes(b"")
    try:
        base_tree_sha = compute_tree_sha256(clean_source_dir.resolve())
        patch_receipt: ValidatedPatchReceipt = apply_controller_patch_cleanly(
            clean_source_dir=clean_source_dir,
            dest_dir=staged_tree,
            target=target,
            patch_text=patch_text,
            file_map={} if (patch_text is None and file_map is None) else file_map,
            allow_empty=(arm_role == "baseline"),
            expected_base_tree_sha256=base_tree_sha,
        )
    except PatchScopeViolation as exc:
        return _make_failed_arm(
            arm_root=arm_root,
            arm_role=arm_role,
            patch_sha256=exc.patch_sha256 or raw_patch_sha,
            base_tree_sha256=base_tree_sha,
            resulting_tree_sha256=None,
            build_status="patch_rejected",
            terminal_status="patch_rejected",
            stop_reason=exc.code,
            setup_cost_usd=setup_cost_usd,
            error_detail=str(exc),
        )

    (arm_root / "patch_receipt.json").write_text(
        json.dumps(patch_receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staged_src = staged_tree / "hillclimb-cli" / "src"
    expected_runtime_sha = sha256_file(staged_src / "hillclimb" / "autoresearch" / "runtime.py")
    expected_schedule_sha = sha256_file(staged_src / "hillclimb" / "autoresearch" / "verification_schedule.py")
    worker_script = Path(__file__).with_name("controller_rpc_worker.py").resolve()
    env = _isolated_env(staged_src)

    # 2. Isolated Compile & Import Check: distinguish syntax/import errors from weak scores.
    comp_rc, comp_doc = _run_subprocess_json(
        [
            sys.executable,
            "-B",
            str(worker_script),
            "--mode",
            "compile",
            "--staged-src",
            str(staged_src),
            "--output-dir",
            str(runtime_out),
        ],
        env=env,
        cwd=child_cwd,
        timeout=30,
    )
    if comp_rc != 0 or not comp_doc.get("ok"):
        return _make_failed_arm(
            arm_root=arm_root,
            arm_role=arm_role,
            patch_sha256=patch_receipt.patch_sha256,
            base_tree_sha256=patch_receipt.base_tree_sha256,
            resulting_tree_sha256=patch_receipt.resulting_tree_sha256,
            build_status="build_failed",
            terminal_status="build_failed",
            stop_reason="compile_or_import_failed",
            setup_cost_usd=setup_cost_usd,
            error_detail=str(comp_doc.get("error") or comp_doc.get("stderr") or f"rc={comp_rc}"),
        )

    # 3. Deterministic 8-Scenario Replay Check on the staged scheduler.
    rep_rc, rep_doc = _run_subprocess_json(
        [
            sys.executable,
            "-B",
            str(worker_script),
            "--mode",
            "replay",
            "--staged-src",
            str(staged_src),
            "--output-dir",
            str(arm_root),
        ],
        env=env,
        cwd=child_cwd,
        timeout=60,
    )
    replay_path = arm_root / "replay_report.json"
    replay_path.write_text(json.dumps(rep_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    replay_passed = bool(rep_rc == 0 and rep_doc.get("passed"))
    if require_replay_pass and not replay_passed:
        inapp = rep_doc.get("inapplicable_scenarios", [])
        failed_s = rep_doc.get("failed_scenarios", [])
        return _make_failed_arm(
            arm_root=arm_root,
            arm_role=arm_role,
            patch_sha256=patch_receipt.patch_sha256,
            base_tree_sha256=patch_receipt.base_tree_sha256,
            resulting_tree_sha256=patch_receipt.resulting_tree_sha256,
            build_status="built",
            terminal_status="failed",
            stop_reason="replay_invariant_failed",
            setup_cost_usd=setup_cost_usd,
            error_detail=f"replay failed: failed={failed_s}, inapplicable={inapp}",
            replay_passed=False,
            replay_report_path=str(replay_path),
            loaded_runtime_sha256=comp_doc.get("runtime_sha256"),
            loaded_schedule_sha256=comp_doc.get("verification_schedule_sha256"),
            scheduler_policy_name=comp_doc.get("scheduler_policy_name"),
        )

    # 4. Isolated Controller Execution with verifier-owned RPC callbacks & budgets.
    init_payload = {
        "task_id": workload.task_id,
        "suite": workload.suite,
        "objective_direction": workload.scorer.objective_direction.value,
        "levers": [item.relative_path for item in workload.editable_inputs],
        "seed_map": dict(seed_map),
        "use_virtual_clock": use_virtual_clock,
        "clock_start": 10_000.0,
        "enforce_verification_reserve": True,
        "base_reserve_seconds": workload.deadlines.verification_reserve_seconds,
        "min_actor_seconds": min_actor_seconds,
        "promotion_epsilon": workload.comparison_rules.promotion_epsilon,
        "fail_on_invalid_baseline": True,
        "request": {
            "models": [workload.model_settings.model],
            "effort": workload.model_settings.effort,
            "steps": steps_bound,
            "agent_timeout_sec": workload.deadlines.agent_timeout_seconds,
            "max_wall_seconds": workload.deadlines.wall_time_seconds_max,
            "max_cost_usd": workload.spend_limits.max_cost_usd,
            "max_tokens": workload.spend_limits.max_tokens,
            "plateau_seconds": workload.deadlines.plateau_seconds_max,
        },
    }

    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(worker_script),
            "--mode",
            "benchmark",
            "--staged-src",
            str(staged_src),
            "--output-dir",
            str(runtime_out),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(child_cwd),
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None

    clock_start = 10_000.0
    virtual_now = clock_start
    real_start = time.monotonic()
    hard_deadline = real_start + float(workload.deadlines.verifier_timeout_seconds)
    evaluations_used = 0
    tokens_used = 0
    eval_cost_acc: float | None = 0.0
    cost_measured = True
    seen_candidates: dict[str, dict[str, str]] = {}
    first_promo_sec: float | None = None
    first_promo_cost: float | None = None
    seed_public_score: float | None = None
    best_public_seen: float | None = None
    imported_meta: dict[str, Any] = {}
    final_msg: dict[str, Any] = {}
    verifier_abort_status: str | None = None
    verifier_abort_reason: str | None = None

    try:
        proc.stdin.write((json.dumps(init_payload) + "\n").encode("utf-8"))
        proc.stdin.flush()

        while True:
            if time.monotonic() > hard_deadline:
                verifier_abort_status = "timed_out"
                verifier_abort_reason = "verifier_real_timeout_exceeded"
                break
            line_bytes = proc.stdout.readline()
            if not line_bytes:
                break
            msg = json.loads(line_bytes.decode("utf-8"))
            if msg.get("imported"):
                imported_meta = msg
                continue
            if "done" in msg:
                final_msg = msg
                break
            if "failure" in msg:
                verifier_abort_status = "failed"
                verifier_abort_reason = str(msg["failure"])
                break

            call_name = msg.get("call")
            payload = dict(msg.get("payload", {}))
            if call_name == "propose":
                proposal = scorer.proposal_for_step(
                    step=int(payload["step"]),
                    slot_tag=str(payload["slot_tag"]),
                    base_candidate=payload["base_candidate"],
                    model_settings=workload.model_settings,
                )
                resp: dict[str, Any] = {"value": proposal, "clock_seconds": virtual_now}
            elif call_name == "evaluate_slot":
                cand_map = {str(k): str(v) for k, v in dict(payload["candidate_map"]).items()}
                step = int(payload["step"])
                slot_tag = str(payload["slot_tag"])
                tel = scorer.step_telemetry(step=step, slot_tag=slot_tag, candidate_map=cand_map)
                projected_elapsed = (
                    (virtual_now - clock_start) + tel.eval_wall_seconds + tel.verification_seconds
                )

                if (
                    workload.spend_limits.max_evaluations is not None
                    and evaluations_used >= workload.spend_limits.max_evaluations
                ):
                    verifier_abort_status = "failed"
                    verifier_abort_reason = "verifier_max_evaluations_exceeded"
                elif (
                    workload.spend_limits.max_tokens is not None
                    and tokens_used + tel.input_tokens + tel.output_tokens > workload.spend_limits.max_tokens
                ):
                    verifier_abort_status = "failed"
                    verifier_abort_reason = "verifier_max_tokens_exceeded"
                elif projected_elapsed > workload.deadlines.wall_time_seconds_max + 1e-9:
                    verifier_abort_status = "timed_out"
                    verifier_abort_reason = "verifier_wall_deadline_exceeded"
                    virtual_now = clock_start + projected_elapsed

                if verifier_abort_status is not None:
                    proc.stdin.write(
                        (
                            json.dumps({"error": verifier_abort_reason, "clock_seconds": virtual_now})
                            + "\n"
                        ).encode("utf-8")
                    )
                    proc.stdin.flush()
                    break

                virtual_now = clock_start + projected_elapsed
                evaluations_used += 1
                tokens_used += tel.input_tokens + tel.output_tokens
                if tel.llm_cost_usd is None or tel.compute_cost_usd is None:
                    cost_measured = False
                    eval_cost_acc = None
                elif cost_measured and eval_cost_acc is not None:
                    eval_cost_acc = round(
                        eval_cost_acc + float(tel.llm_cost_usd) + float(tel.compute_cost_usd), 6
                    )

                if tel.status == "ok":
                    score_val, _, _ = score_case_group(
                        scorer,
                        cand_map,
                        workload.case_groups.selection,
                        workload.scorer.aggregation,
                    )
                    cand_sha = policy_sha(cand_map)
                    if score_val is not None:
                        seen_candidates[cand_sha] = cand_map
                        if step == 0 and seed_public_score is None:
                            seed_public_score = score_val
                            best_public_seen = score_val
                        elif step > 0 and best_public_seen is not None:
                            eps = workload.comparison_rules.promotion_epsilon
                            better = (
                                score_val < best_public_seen - eps
                                if workload.scorer.objective_direction is ObjectiveDirection.MINIMIZE
                                else score_val > best_public_seen + eps
                            )
                            if better:
                                best_public_seen = score_val
                                if first_promo_sec is None:
                                    first_promo_sec = round(virtual_now - clock_start, 6)
                                    comp_c, comp_ok = apply_setup_cost_rule(
                                        eval_cost_usd=eval_cost_acc,
                                        setup_cost_usd=setup_cost_usd,
                                        rule=workload.spend_limits.setup_cost_accounting,
                                    )
                                    first_promo_cost = comp_c if comp_ok else None
                    eff_status = "failed" if score_val is None else "ok"
                else:
                    score_val = None
                    cand_sha = policy_sha(cand_map)
                    eff_status = tel.status

                resp = {
                    "clock_seconds": virtual_now,
                    "value": {
                        "status": eff_status,
                        "score": score_val,
                        "raw_score": (score_val * 100.0 if score_val is not None else None),
                        "passed": (eff_status == "ok" and score_val is not None),
                        "wall_seconds": tel.eval_wall_seconds + tel.verification_seconds,
                        "verification_seconds": tel.verification_seconds,
                        "input_tokens": tel.input_tokens,
                        "output_tokens": tel.output_tokens,
                        "llm_cost_usd": tel.llm_cost_usd,
                        "compute_cost_usd": tel.compute_cost_usd,
                        "artifact_sha256": cand_sha,
                        "diagnostics": list(tel.diagnostics),
                        "metadata": {"verification_seconds": tel.verification_seconds},
                    },
                }
            else:
                verifier_abort_status = "failed"
                verifier_abort_reason = f"unauthorized_rpc_call:{call_name}"
                break

            proc.stdin.write((json.dumps(resp) + "\n").encode("utf-8"))
            proc.stdin.flush()
    finally:
        try:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=3)
        stderr_tail = (proc.stderr.read().decode("utf-8", "replace") if proc.stderr else "")[-800:]

    # 5. Independently verify executed revision provenance and candidate lineage.
    prov = final_msg.get("controller_provenance", {}) if final_msg else {}
    loaded_rt_sha = prov.get("runtime_sha256") or imported_meta.get("runtime_sha256")
    loaded_vs_sha = prov.get("verification_schedule_sha256") or imported_meta.get("verification_schedule_sha256")
    sched_name = prov.get("scheduler_policy_name") or imported_meta.get("scheduler_policy_name")
    execution_verified = bool(
        loaded_rt_sha == expected_runtime_sha and loaded_vs_sha == expected_schedule_sha
    )

    comp_total_cost, comp_cost_ok = apply_setup_cost_rule(
        eval_cost_usd=eval_cost_acc,
        setup_cost_usd=setup_cost_usd,
        rule=workload.spend_limits.setup_cost_accounting,
    )
    if verifier_abort_status is not None or not final_msg or not execution_verified:
        fail_status = verifier_abort_status or (
            "failed" if final_msg.get("status") != "cancelled" else "cancelled"
        )
        fail_reason = verifier_abort_reason or (
            "execution_provenance_mismatch" if not execution_verified else f"stderr={stderr_tail}"
        )
        return _make_failed_arm(
            arm_root=arm_root,
            arm_role=arm_role,
            patch_sha256=patch_receipt.patch_sha256,
            base_tree_sha256=patch_receipt.base_tree_sha256,
            resulting_tree_sha256=patch_receipt.resulting_tree_sha256,
            build_status="built",
            terminal_status=fail_status,
            stop_reason=fail_reason,
            setup_cost_usd=setup_cost_usd,
            error_detail=fail_reason,
            summary_path=final_msg.get("summary_path"),
            replay_passed=replay_passed,
            replay_report_path=str(replay_path),
            loaded_runtime_sha256=loaded_rt_sha,
            loaded_schedule_sha256=loaded_vs_sha,
            scheduler_policy_name=sched_name,
            execution_verified=execution_verified,
            eval_cost_usd=eval_cost_acc if cost_measured else None,
            total_cost_usd=comp_total_cost if cost_measured and comp_cost_ok else None,
            cost_measured=(cost_measured and comp_cost_ok),
            total_wall_seconds=round(virtual_now - clock_start, 6),
            evaluations_used=evaluations_used,
            tokens_used=tokens_used,
        )

    champ_map = {str(k): str(v) for k, v in dict(final_msg.get("champion_map", {})).items()}
    champ_id = str(final_msg.get("champion_policy_id") or "")
    child_status = str(final_msg.get("status", "failed"))
    child_stop_reason = str(final_msg.get("stop_reason", "unknown"))

    if child_status == "completed" and (policy_sha(champ_map) != champ_id or champ_id not in seen_candidates):
        return _make_failed_arm(
            arm_root=arm_root,
            arm_role=arm_role,
            patch_sha256=patch_receipt.patch_sha256,
            base_tree_sha256=patch_receipt.base_tree_sha256,
            resulting_tree_sha256=patch_receipt.resulting_tree_sha256,
            build_status="built",
            terminal_status="failed",
            stop_reason="forged_champion_lineage",
            setup_cost_usd=setup_cost_usd,
            error_detail="returned champion_policy_id was not evaluated under verifier RPC",
            summary_path=final_msg.get("summary_path"),
            replay_passed=replay_passed,
            replay_report_path=str(replay_path),
            loaded_runtime_sha256=loaded_rt_sha,
            loaded_schedule_sha256=loaded_vs_sha,
            scheduler_policy_name=sched_name,
        )

    # 6. Verifier independently scores seed and champion on selection + SEALED heldout splits.
    seed_hold_score, _, _ = score_case_group(
        scorer, seed_map, workload.case_groups.heldout, workload.scorer.aggregation
    )
    if child_status == "completed":
        pub_score, sel_cov, sel_cases = score_case_group(
            scorer, champ_map, workload.case_groups.selection, workload.scorer.aggregation
        )
        hold_score, hold_cov, hold_cases = score_case_group(
            scorer, champ_map, workload.case_groups.heldout, workload.scorer.aggregation
        )
        case_coverage = round(min(sel_cov, hold_cov), 6)
    else:
        pub_score, hold_score, sel_cases, hold_cases, case_coverage = None, None, {}, {}, 0.0

    return _persist_arm_receipt(
        arm_root,
        ArmExecutionReceipt(
            arm_role=arm_role,
            patch_sha256=patch_receipt.patch_sha256,
            base_tree_sha256=patch_receipt.base_tree_sha256,
            resulting_tree_sha256=patch_receipt.resulting_tree_sha256,
            build_status="built",
            loaded_runtime_sha256=loaded_rt_sha,
            loaded_schedule_sha256=loaded_vs_sha,
            scheduler_policy_name=sched_name,
            execution_verified=execution_verified,
            terminal_status=child_status,
            stop_reason=child_stop_reason,
            champion_policy_id=champ_id or None,
            baseline_seed_public_score=seed_public_score,
            baseline_seed_heldout_score=seed_hold_score,
            public_screening_score=pub_score,
            sealed_heldout_score=hold_score,
            selection_case_scores=sel_cases,
            heldout_case_scores=hold_cases,
            case_coverage=case_coverage,
            time_to_first_promotion_seconds=first_promo_sec,
            cost_to_first_promotion_usd=first_promo_cost,
            eval_cost_usd=eval_cost_acc if cost_measured else None,
            setup_cost_usd=setup_cost_usd,
            total_cost_usd=comp_total_cost if cost_measured and comp_cost_ok else None,
            cost_measured=(cost_measured and comp_cost_ok),
            total_wall_seconds=round(virtual_now - clock_start, 6),
            evaluations_used=evaluations_used,
            tokens_used=tokens_used,
            replay_passed=replay_passed,
            replay_report_path=str(replay_path),
            iteration_history_path=str(runtime_out / "iteration_history.jsonl"),
            summary_path=final_msg.get("summary_path"),
        ),
    )


def run_controller_benchmark(
    *,
    clean_source_dir: Path,
    source_manifest: SourceManifestV1,
    workload_manifest: WorkloadManifestV1,
    output_dir: Path,
    candidate_patch_text: str | None = None,
    candidate_file_map: Mapping[str, str] | None = None,
    scorer: PolicyCaseScorer | None = None,
    comparison_id: str = "",
    setup_cost_usd: float | None = 0.05,
    steps_bound: int = 8,
    use_virtual_clock: bool = True,
    verify_bundle: bool = True,
    shared_setup_amortization_runs: int = 1,
) -> ComparisonRecordV1:
    """Run paired baseline vs candidate AR-SINGLE comparison from clean source and retain full evidence."""
    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    verified_src = (
        verify_hydrated_source_bundle(clean_source_dir, source_manifest)
        if verify_bundle
        else clean_source_dir.resolve()
    )
    active_scorer: PolicyCaseScorer = scorer if scorer is not None else DeterministicCraftaxHarnessScorer()
    seed_map = {workload_manifest.baseline_policy.relative_path: BASELINE_CRAFTAX_SEED_POLICY}

    source_manifest.save(out / "source_manifest.json")
    workload_manifest.save(out / "workload_manifest.json")
    if candidate_patch_text is not None:
        (out / "candidate_patch.diff").write_text(candidate_patch_text, encoding="utf-8")
    elif candidate_file_map is not None:
        (out / "candidate_patch_map.json").write_text(
            json.dumps(dict(candidate_file_map), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    pilot_scores: list[float] = []
    for _ in range(workload_manifest.comparison_rules.pilot_repeat_count):
        s_val, _, _ = score_case_group(
            active_scorer,
            seed_map,
            workload_manifest.case_groups.selection,
            workload_manifest.scorer.aggregation,
        )
        if s_val is not None:
            pilot_scores.append(s_val)
    pilot_report: PilotCalibrationReport | None = (
        calibrate_baseline_pilot(pilot_scores) if pilot_scores else None
    )

    baseline_arm = run_arm_in_isolation(
        arm_role="baseline",
        clean_source_dir=verified_src,
        arm_dir=out / "baseline_arm",
        target=source_manifest.target,
        workload=workload_manifest,
        scorer=active_scorer,
        seed_map=seed_map,
        setup_cost_usd=setup_cost_usd,
        steps_bound=steps_bound,
        use_virtual_clock=use_virtual_clock,
    )
    candidate_arm = run_arm_in_isolation(
        arm_role="candidate",
        clean_source_dir=verified_src,
        arm_dir=out / "candidate_arm",
        target=source_manifest.target,
        workload=workload_manifest,
        scorer=active_scorer,
        seed_map=seed_map,
        patch_text=candidate_patch_text,
        file_map=candidate_file_map,
        setup_cost_usd=setup_cost_usd,
        steps_bound=steps_bound,
        use_virtual_clock=use_virtual_clock,
    )

    links = {
        "comparison_record": str(out / "comparison_record.json"),
        "outer_swarm_summary": str(out / "outer_swarm_summary.json"),
        "source_manifest": str(out / "source_manifest.json"),
        "workload_manifest": str(out / "workload_manifest.json"),
        "baseline_arm_receipt": str(out / "baseline_arm" / "arm_receipt.json"),
        "candidate_arm_receipt": str(out / "candidate_arm" / "arm_receipt.json"),
    }
    record = evaluate_paired_comparison(
        comparison_id=comparison_id,
        source_manifest=source_manifest,
        workload_manifest=workload_manifest,
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        pilot_calibration=pilot_report,
        evidence_links=links,
        shared_setup_amortization_runs=shared_setup_amortization_runs,
    )
    record.save(out / "comparison_record.json")
    (out / "outer_swarm_summary.json").write_text(
        json.dumps(record.to_outer_swarm_summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record
