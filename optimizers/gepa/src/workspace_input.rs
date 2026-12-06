//! Doc 34 Phase 3a integration: build a [`WorkspaceSnapshot`] from controller state and inject
//! its summary into non-strict proposer inputs (`GepaOptions.workspace_summary`).
//!
//! Only training-split evidence enters as rows; validation enters as frontier structure (means
//! and rows led); held-out rows have no representation.

use hillclimb_opt_shared::fix_break::RowDelta;
use serde_json::{json, Value};

use crate::{
    summary::render_summary,
    workspace::{
        build_workspace, ArchiveMember, CandidateRecord, FrontierArchive, GenerationOutcome,
        OutcomeKind, RunStats, TrainingScore, TrainingTrace, WorkspaceSnapshot, WorkspaceVersion,
        DEFAULT_SUMMARY_CAP_BYTES,
    },
    Decision, Generation, GepaController, Reflector,
};

impl GepaController {
    pub(crate) fn workspace_snapshot(&self, generation: &Generation) -> WorkspaceSnapshot {
        let lever_of = |lever: &str| {
            if lever.is_empty() {
                self.options.prompt_lever.clone()
            } else {
                lever.to_owned()
            }
        };
        let mut candidates = vec![CandidateRecord {
            id: self.config.seed_policy.clone(),
            parent: None,
            merge_partner: None,
            generation: 0,
            lever: String::new(),
            interventions: Vec::new(),
        }];
        let mut history = Vec::with_capacity(self.history.len());
        for (idx, item) in self.history.iter().enumerate() {
            let step = (idx + 1) as u64;
            if item.decision == Decision::FrontierAccepted {
                if let Some(child) = &item.child {
                    candidates.push(CandidateRecord {
                        id: child.clone(),
                        parent: Some(item.parent.clone()),
                        merge_partner: item.merge_partner.clone(),
                        generation: step,
                        lever: lever_of(&item.lever),
                        interventions: Vec::new(),
                    });
                }
            }
            let outcome = match item.decision {
                Decision::FrontierAccepted => OutcomeKind::Accepted,
                Decision::PerfectParent | Decision::BudgetDeferred => OutcomeKind::Skipped,
                _ => OutcomeKind::Rejected,
            };
            let reason = serde_json::to_value(item.decision)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_default();
            history.push(GenerationOutcome {
                generation: step,
                parent: item.parent.clone(),
                candidate: item.child.clone(),
                lever: lever_of(&item.lever),
                outcome,
                reason,
                fixes: item.deltas.iter().filter(|&&d| d == RowDelta::Fix).count(),
                breaks: item.deltas.iter().filter(|&&d| d == RowDelta::Break).count(),
            });
        }

        // Training rows only: `from_trial` refuses every other split.
        let feedback = |trace: &Value| {
            trace
                .get("feedback")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let training_traces = generation
            .evidence
            .iter()
            .filter_map(|record| TrainingTrace::from_trial(record, &feedback(&record.trace)).ok())
            .collect();
        let training_scores = generation
            .evidence
            .iter()
            .filter_map(|record| TrainingScore::from_trial(record).ok())
            .collect();

        let points = self.frontier.points();
        let rows = self.config.validation.len();
        let members = points
            .iter()
            .map(|point| {
                let rows_led = (0..point.scores.len())
                    .filter(|&row| {
                        let best = points
                            .iter()
                            .filter_map(|other| other.scores.get(row).copied())
                            .fold(f64::NEG_INFINITY, f64::max);
                        point.scores[row] >= best
                    })
                    .count();
                ArchiveMember {
                    candidate: point.policy.clone(),
                    mean: point.score_sum() / (rows.max(1) as f64),
                    rows_led,
                }
            })
            .collect();

        WorkspaceSnapshot {
            run: RunStats {
                generation: self.history.len() as u64,
                budget_used: self.search_rollouts as f64,
                budget_limit: self.options.max_search_rollouts.map(|limit| limit as f64),
                budget_unit: "rollouts".to_owned(),
            },
            candidates,
            training_traces,
            training_scores,
            archive: FrontierArchive {
                validation_rows: rows,
                members,
            },
            history,
            findings: self.finding_entries(),
        }
    }

    /// Adds `workspace_summary`, `workspace_digest` and `workspace_summary_cap` to a proposer
    /// input when the option is on (never in strict mode, which `validate_config` refuses).
    pub(crate) fn inject_workspace_summary(
        &self,
        generation: &Generation,
        input: &mut Value,
    ) -> Result<(), String> {
        if !self.options.workspace_summary || self.strict() {
            return Ok(());
        }
        let snapshot = self.workspace_snapshot(generation);
        let cap = DEFAULT_SUMMARY_CAP_BYTES;
        let version = build_workspace(&snapshot, cap).map_err(|e| e.to_string())?;
        input["workspace_summary"] = json!(render_summary(&snapshot, cap));
        input["workspace_digest"] = json!(version.digest);
        input["workspace_summary_cap"] = json!(cap);
        // Hosted proposers also get the mountable file map; the direct reflector never does,
        // because it would send the bytes as prompt text.
        if input.get("reflector") == Some(&json!(Reflector::RoleAgent)) {
            input[WORKSPACE_INPUT_KEY] = workspace_file_map(&version);
        }
        Ok(())
    }

    /// Adds the workspace file map to a trace-analyst input when the analyst's backend is
    /// hosted (`roles.analyst`, else the proposer's backend). Never in strict mode.
    pub(crate) fn inject_analyst_workspace(
        &self,
        generation: Option<&Generation>,
        input: &mut Value,
    ) -> Result<(), String> {
        let Some(generation) = generation else {
            return Ok(());
        };
        if self.strict() {
            return Ok(());
        }
        let roles = self.options.resolved_roles().map_err(|e| e.to_string())?;
        let analyst = roles.analyst.as_ref().unwrap_or(&roles.proposer);
        let snapshot = self.workspace_snapshot(generation);
        if analyst.legacy_reflector() != Reflector::RoleAgent {
            // A direct analyst has no mount: it gets the training-only summary as prompt
            // text, capped at the summary cap (its evidence is already training-only).
            input["workspace_summary"] =
                json!(render_summary(&snapshot, DEFAULT_SUMMARY_CAP_BYTES));
            input["workspace_summary_cap"] = json!(DEFAULT_SUMMARY_CAP_BYTES);
            return Ok(());
        }
        let version =
            build_workspace(&snapshot, DEFAULT_SUMMARY_CAP_BYTES).map_err(|e| e.to_string())?;
        input[WORKSPACE_INPUT_KEY] = workspace_file_map(&version);
        Ok(())
    }
}

/// Key of the mountable workspace in a role-turn input (`hillclimb-agents`
/// `runtime::hosted_mount::WORKSPACE_INPUT_KEY`; GEPA does not depend on that crate).
pub const WORKSPACE_INPUT_KEY: &str = "workspace";

/// `{"digest", "files"}`: the serde form of `hillclimb_agents::workspace_mount::WorkspaceFileMap`.
#[must_use]
pub fn workspace_file_map(version: &WorkspaceVersion) -> Value {
    json!({"digest": version.digest, "files": version.files})
}
