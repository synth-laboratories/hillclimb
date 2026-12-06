//! GEPA proposer guidance, reflective role specs, candidate summaries, and proposal validation.

use hillclimb_contracts::{InterventionSpec, Role, RoleTurnSpec};
use hillclimb_opt_shared::{fix_break::RowDelta, pareto::ValidationPoint};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{roles::GepaRole, Decision, Generation, GepaController, Proposal};

const DEFAULT_GUIDANCE_TOML: &str = include_str!("../guidance.toml");

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoleGuidance {
    pub summary: String,
    pub guidelines: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProposerGuidance {
    pub schema_version: String,
    pub reflective_proposer: RoleGuidance,
    pub system_aware_merger: RoleGuidance,
}

impl ProposerGuidance {
    /// Parses the embedded `guidance.toml`, returning any parse error explicitly.
    pub fn try_default() -> Result<Self, String> {
        parse_guidance_toml(DEFAULT_GUIDANCE_TOML)
    }
}

impl Default for ProposerGuidance {
    fn default() -> Self {
        match Self::try_default() {
            Ok(parsed) => parsed,
            Err(err) => {
                debug_assert!(false, "embedded GEPA guidance.toml failed to parse: {err}");
                Self {
                    schema_version: format!("invalid-embedded-guidance: {err}"),
                    reflective_proposer: RoleGuidance::default(),
                    system_aware_merger: RoleGuidance::default(),
                }
            }
        }
    }
}

/// Parses the embedded or operator-supplied `guidance.toml` subset (`schema_version`,
/// `[reflective_proposer]`, `[system_aware_merger]`, `summary`, and `guidelines` string arrays).
pub fn parse_guidance_toml(raw: &str) -> Result<ProposerGuidance, String> {
    let mut guidance = ProposerGuidance {
        schema_version: "hillclimb.gepa.guidance.v1".to_owned(),
        reflective_proposer: RoleGuidance::default(),
        system_aware_merger: RoleGuidance::default(),
    };
    let mut section = "";
    let lines: Vec<&str> = raw.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let line = lines[idx].trim();
        idx += 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = &line[1..line.len() - 1];
            if section != "reflective_proposer" && section != "system_aware_merger" {
                return Err(format!("unknown guidance.toml section [{section}]"));
            }
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            return Err(format!("invalid guidance.toml assignment: {line}"));
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        match (section, key) {
            ("", "schema_version") => {
                guidance.schema_version = parse_toml_basic_string(val)?;
            }
            ("reflective_proposer", "summary") => {
                guidance.reflective_proposer.summary = parse_toml_basic_string(val)?;
            }
            ("system_aware_merger", "summary") => {
                guidance.system_aware_merger.summary = parse_toml_basic_string(val)?;
            }
            ("reflective_proposer" | "system_aware_merger", "guidelines") => {
                let mut combined = val.to_owned();
                while !combined.trim_end().ends_with(']') && idx < lines.len() {
                    let next = lines[idx].trim();
                    idx += 1;
                    if !next.starts_with('#') {
                        combined.push(' ');
                        combined.push_str(next);
                    }
                }
                let items = parse_toml_string_array(&combined)?;
                if section == "reflective_proposer" {
                    guidance.reflective_proposer.guidelines = items;
                } else {
                    guidance.system_aware_merger.guidelines = items;
                }
            }
            _ => {
                return Err(format!(
                    "unsupported guidance.toml key {key:?} in section [{section}]"
                ));
            }
        }
    }
    Ok(guidance)
}

fn parse_toml_basic_string(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.len() < 2 || !trimmed.starts_with('"') || !trimmed.ends_with('"') {
        return Err(format!("expected quoted string literal, got {trimmed}"));
    }
    let mut out = String::with_capacity(trimmed.len() - 2);
    let mut chars = trimmed[1..trimmed.len() - 1].chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => return Err("unterminated escape sequence in guidance.toml".to_owned()),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn parse_toml_string_array(raw: &str) -> Result<Vec<String>, String> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Err("expected `[ ... ]` string array in guidance.toml".to_owned());
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in inner.chars() {
        if in_quotes {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_quotes = false;
            }
        } else if ch == '"' {
            in_quotes = true;
            current.push(ch);
        } else if ch == ',' {
            let token = current.trim();
            if !token.is_empty() {
                items.push(parse_toml_basic_string(token)?);
            }
            current.clear();
        } else if !ch.is_whitespace() {
            return Err(format!("unexpected token `{ch}` in guidance.toml array"));
        }
    }
    if in_quotes {
        return Err("unterminated string literal in guidance.toml array".to_owned());
    }
    let tail = current.trim();
    if !tail.is_empty() {
        items.push(parse_toml_basic_string(tail)?);
    }
    Ok(items)
}

impl GepaController {
    pub(crate) fn role_spec(&self) -> Result<RoleTurnSpec, String> {
        let generation = self.generation()?;
        let active_lever = if generation.lever.is_empty() {
            &self.options.prompt_lever
        } else {
            &generation.lever
        };
        let candidate_summary = self.build_candidate_summary(generation, active_lever);
        let role_summary = if generation.merge_partner.is_some() {
            &self.options.guidance.system_aware_merger.summary
        } else {
            &self.options.guidance.reflective_proposer.summary
        };
        let task_text = if role_summary.trim().is_empty() {
            "Improve the specified lever using Inputs, Generated Outputs, and Feedback in the training evidence. Return the intervention JSON without surrounding prose."
        } else {
            role_summary.as_str()
        };
        let selected_levers: Vec<String> = if generation.selected_levers.is_empty() {
            vec![active_lever.to_owned()]
        } else {
            generation.selected_levers.clone()
        };
        let contract = match &self.options.source_file {
            Some(path) => json!({"kind":"source_edit","patch":{
                "parent":generation.parent, "path":path,
                "before":"<unique exact source text>", "after":"<replacement text>"
            }}),
            None if selected_levers.len() > 1 => {
                let mut patch_fields = serde_json::Map::new();
                for lever in &selected_levers {
                    patch_fields.insert(
                        lever.clone(),
                        Value::String("<complete replacement instruction>".to_owned()),
                    );
                }
                json!({"kind":"prompt_patch","patch":patch_fields})
            }
            None => {
                json!({"kind":"prompt_patch","patch":{active_lever:"<complete replacement instruction>"}})
            }
        };
        let roles = self.options.resolved_roles()?;
        let role_config = roles
            .role(if generation.merge_partner.is_some() {
                GepaRole::Merger
            } else {
                GepaRole::Proposer
            })
            .ok_or("GEPA role configuration missing")?
            .clone();
        let mut input = json!({
            "reflector": role_config.legacy_reflector(),
            "generation": self.history.len(),
            "proposals_completed": self.proposals_completed,
            "prompt_lever": active_lever,
            "prompt_levers": self.options.levers(),
            "harness_levers": self.options.harness_levers,
            "merge_partner": generation.merge_partner,
            "candidate_summary": candidate_summary,
            "proposer_guidance": self.options.guidance,
            "output_contract": contract,
            "task": task_text,
        });
        // Explicit roles, and every non-strict run, add `role_config`: with it the runtime
        // retries a malformed reply and settles `ProposalFailed` instead of going in doubt
        // (ALFWorld dedupe s1, 12-01). Strict inputs keep the legacy shape and cache identity.
        if self.options.roles.is_some() || !self.strict() {
            input["selected_levers"] = json!(selected_levers);
            input["component_selector"] = json!(self.options.component_selector);
            input["merge_ancestor"] = json!(generation.merge_ancestor);
            input["stagnation_escape"] = json!(generation.stagnation_escape);
            input["role_config"] = serde_json::to_value(&role_config).map_err(|e| e.to_string())?;
        }
        self.inject_workspace_summary(generation, &mut input)?;
        self.inject_reflection_evidence(&mut input);
        // Version 1 advertises the harness patch `validate_proposal` already accepts. The
        // primary contract is unchanged so consumers keyed on its `kind` keep working.
        if self.phase1_rules()
            && self.options.source_file.is_none()
            && !self.options.harness_levers.is_empty()
        {
            let patch: serde_json::Map<String, Value> = self
                .options
                .harness_levers
                .iter()
                .map(|lever| (lever.clone(), json!("<complete replacement content>")))
                .collect();
            input["alternative_output_contracts"] =
                json!([{"kind": "harness_patch", "patch": patch}]);
        }
        Ok(RoleTurnSpec {
            role: if generation.merge_partner.is_some() {
                Role::SystemAwareMerger
            } else {
                Role::ReflectiveProposer
            },
            policy_id: generation.parent.clone(),
            evidence: generation.evidence.clone(),
            input,
        })
    }

    fn build_candidate_summary(&self, generation: &Generation, active_lever: &str) -> Value {
        let points = self.frontier.points();
        let parent_point = points
            .iter()
            .find(|point| point.policy == generation.parent);
        let val_rows = self.config.validation.len();
        let val_sum = parent_point.map(ValidationPoint::score_sum);
        let val_mean = val_sum.map(|sum| sum / (val_rows.max(1) as f64));
        let mb_total = generation.parent_scores.len();
        let mb_sum: f64 = generation.parent_scores.iter().sum();
        let mb_pass = generation
            .parent_scores
            .iter()
            .filter(|&&score| score >= 1.0)
            .count();
        let mb_fail = mb_total.saturating_sub(mb_pass);

        let mut lineage = Vec::new();
        let mut cursor = generation.parent.as_str();
        for _ in 0..self.history.len() {
            let Some((idx, step)) = self.history.iter().enumerate().rev().find(|(_, item)| {
                item.child.as_deref() == Some(cursor) && item.decision == Decision::FrontierAccepted
            }) else {
                break;
            };
            let fixes = step.deltas.iter().filter(|&&d| d == RowDelta::Fix).count();
            let breaks = step
                .deltas
                .iter()
                .filter(|&&d| d == RowDelta::Break)
                .count();
            lineage.push(json!({
                "generation": idx + 1,
                "parent": step.parent,
                "child": cursor,
                "lever": if step.lever.is_empty() { &self.options.prompt_lever } else { &step.lever },
                "merge_partner": step.merge_partner,
                "minibatch_fixes": fixes,
                "minibatch_breaks": breaks,
            }));
            cursor = step.parent.as_str();
        }
        lineage.reverse();

        let prior_attempts: Vec<Value> = self
            .history
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                item.parent == generation.parent && item.decision != Decision::PerfectParent
            })
            .map(|(idx, item)| {
                let fixes = item.deltas.iter().filter(|&&d| d == RowDelta::Fix).count();
                let breaks = item
                    .deltas
                    .iter()
                    .filter(|&&d| d == RowDelta::Break)
                    .count();
                json!({
                    "generation": idx + 1,
                    "lever": if item.lever.is_empty() { &self.options.prompt_lever } else { &item.lever },
                    "decision": item.decision,
                    "minibatch_fixes": fixes,
                    "minibatch_breaks": breaks,
                })
            })
            .collect();

        let merge_comparison = generation.merge_partner.as_ref().and_then(|partner_id| {
            let partner_pt = points.iter().find(|pt| &pt.policy == partner_id)?;
            let parent_pt = parent_point?;
            let partner_wins = partner_pt
                .scores
                .iter()
                .zip(&parent_pt.scores)
                .filter(|(p, a)| p > a)
                .count();
            let parent_wins = partner_pt
                .scores
                .iter()
                .zip(&parent_pt.scores)
                .filter(|(p, a)| a > p)
                .count();
            let tied = val_rows.saturating_sub(partner_wins + parent_wins);
            Some(json!({
                "partner_policy_id": partner_id,
                "partner_val_score_sum": partner_pt.score_sum(),
                "partner_val_mean": partner_pt.score_sum() / (val_rows.max(1) as f64),
                "partner_better_val_rows": partner_wins,
                "parent_better_val_rows": parent_wins,
                "tied_val_rows": tied,
            }))
        });

        json!({
            "policy_id": generation.parent,
            "is_seed": generation.parent == self.config.seed_policy,
            "active_lever": active_lever,
            "lineage_depth": lineage.len(),
            "lineage": lineage,
            "validation": {
                "score_sum": val_sum,
                "rows": val_rows,
                "mean": val_mean,
                "frontier_size": points.len(),
            },
            "minibatch": {
                "rows": mb_total,
                "score_sum": mb_sum,
                "mean": if mb_total > 0 { mb_sum / (mb_total as f64) } else { 0.0 },
                "pass_count": mb_pass,
                "fail_count": mb_fail,
            },
            "prior_attempts_from_candidate": prior_attempts,
            "merge_comparison": merge_comparison,
        })
    }

    pub(crate) fn validate_proposal(&self, output: Value) -> Result<InterventionSpec, String> {
        let active_lever = self
            .generation
            .as_ref()
            .map(|gen| gen.lever.as_str())
            .filter(|lever| !lever.is_empty())
            .unwrap_or(&self.options.prompt_lever);
        let permitted_levers = self.options.levers();
        let allow_multi_lever = !self.strict() && permitted_levers.len() > 1;
        let output = if self.strict() {
            output
        } else {
            stringify_structured_patch_values(output)
        };
        match serde_json::from_value(output)
            .map_err(|error| format!("invalid GEPA intervention proposal: {error}"))?
        {
            Proposal::SourceEdit(edit) => {
                if self.options.source_file.as_deref() != Some(edit.path.as_str())
                    || edit.parent != self.generation()?.parent
                    || edit.before.is_empty()
                    || edit.before == edit.after
                {
                    return Err(
                        "source edit does not match the reviewed parent and writable file".into(),
                    );
                }
                Ok(InterventionSpec::SourceEdit(edit))
            }
            _ if self.options.source_file.is_some() => {
                Err("source review requires a parent-bound source edit".into())
            }
            Proposal::PromptPatch(patch) => {
                if allow_multi_lever {
                    if patch.is_empty()
                        || patch.iter().any(|(key, value)| {
                            !permitted_levers.iter().any(|allowed| allowed == key)
                                || value.trim().is_empty()
                        })
                    {
                        return Err(format!(
                            "GEPA multi-lever prompt proposal must patch a non-empty subset of {:?}",
                            permitted_levers
                        ));
                    }
                } else if patch.len() != 1
                    || patch
                        .get(active_lever)
                        .is_none_or(|value| value.trim().is_empty())
                {
                    return Err(format!(
                        "GEPA prompt proposal must replace exactly {:?}",
                        active_lever
                    ));
                }
                Ok(InterventionSpec::PromptPatch(patch))
            }
            Proposal::HarnessPatch(patch) => {
                if self.strict()
                    || patch.is_empty()
                    || patch.iter().any(|(key, value)| {
                        !self.options.harness_levers.contains(key) || value.trim().is_empty()
                    })
                {
                    return Err("GEPA harness proposal exceeds the configured write set".to_owned());
                }
                Ok(InterventionSpec::HarnessPatch(patch))
            }
        }
    }
}

/// Non-strict proposal leniency: when a component's current value is JSON text (for example
/// HealthBench signatures), proposers often return the replacement as a JSON object or array
/// instead of a string. For `prompt_patch` / `harness_patch` proposals, store such a value as
/// its compact JSON string so it deserializes into the `String` patch map. Other shapes and
/// scalar values are left untouched, so malformed proposals still fail validation.
pub(crate) fn stringify_structured_patch_values(mut output: Value) -> Value {
    let is_patch_kind = matches!(
        output.get("kind").and_then(Value::as_str),
        Some("prompt_patch" | "harness_patch")
    );
    if !is_patch_kind {
        return output;
    }
    if let Some(patch) = output.get_mut("patch").and_then(Value::as_object_mut) {
        for value in patch.values_mut() {
            if value.is_object() || value.is_array() {
                *value = Value::String(value.to_string());
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_component_values_become_compact_json_strings() -> Result<(), serde_json::Error> {
        let output = json!({"kind": "prompt_patch", "patch": {
            "signature_a": {"instructions": "Be precise.", "fields": ["q", "a"]},
            "signature_b": [{"role": "system", "content": "x"}],
        }});
        let normalized = stringify_structured_patch_values(output);
        let patch: Proposal = serde_json::from_value(normalized.clone())?;
        let Proposal::PromptPatch(map) = patch else {
            panic!("expected prompt patch")
        };
        assert_eq!(
            map["signature_a"],
            r#"{"fields":["q","a"],"instructions":"Be precise."}"#
        );
        assert_eq!(map["signature_b"], r#"[{"content":"x","role":"system"}]"#);
        // Plain strings and non-patch proposals are untouched.
        let plain = json!({"kind": "harness_patch", "patch": {"h.py": "text"}});
        assert_eq!(stringify_structured_patch_values(plain.clone()), plain);
        let edit = json!({"kind": "source_edit", "patch": {"path": {"x": 1}}});
        assert_eq!(stringify_structured_patch_values(edit.clone()), edit);
        // Without normalization the same proposal is rejected (strict behaviour).
        let raw = json!({"kind": "prompt_patch", "patch": {"a": {"x": 1}}});
        assert!(serde_json::from_value::<Proposal>(raw).is_err());
        Ok(())
    }

    #[test]
    fn embedded_guidance_toml_parses_cleanly() -> Result<(), String> {
        let parsed = ProposerGuidance::try_default()?;
        assert_eq!(parsed.schema_version, "hillclimb.gepa.guidance.v1");
        assert!(!parsed.reflective_proposer.summary.trim().is_empty());
        assert!(!parsed.reflective_proposer.guidelines.is_empty());
        assert!(!parsed.system_aware_merger.summary.trim().is_empty());
        assert!(!parsed.system_aware_merger.guidelines.is_empty());
        assert_eq!(parsed, ProposerGuidance::default());
        Ok(())
    }
}
