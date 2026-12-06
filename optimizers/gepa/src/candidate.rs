//! Candidates as policy id plus `InterventionSpec` lineage (doc 34, Phase 4; doc 05).
//!
//! There is no parallel candidate type: [`CandidateLineage`] is a view of a policy id and the
//! ordered interventions that produced it from the seed. This module provides:
//! - component extraction ([`components`]): patch-map keys, `SourceEdit` paths, the model route;
//! - weight-update rejection ([`CandidateError::WeightUpdate`]) for `Sft`, `Fbc`, `Opsd`, `Rlvr`;
//! - content-hash duplicate detection ([`content_hash`], [`DuplicateRegistry`]);
//! - code crossover ([`compose`]) for disjoint components, returning
//!   [`Crossover::Overlap`] when the LLM merger is needed;
//! - the merge evaluation rows ([`merge_eval_rows`]): the union of the parents' failing rows;
//! - component selection ([`ComponentSelection`]) with a per-component score ledger
//!   ([`ComponentLedger`]).
//!
//! Integration points (serial step, not wired yet):
//! - `EffectIntent::Materialize` handling rejects weight updates via [`components`] before the
//!   engine sees them; the controller registers every proposal in a [`DuplicateRegistry`]
//!   (persisted in controller state) and drops a duplicate before evaluation.
//! - `frontier.rs::merge_partner` / the merger: call [`compose`] on the parents' lineages. On
//!   [`Crossover::Compose`], materialize `apply` onto `base` with no role turn, rebinding each
//!   `SourceEdit.parent` to the intermediate policy id as each step materializes. On
//!   [`Crossover::Overlap`], send the overlapping components to the LLM merger.
//! - Merge minibatch: evaluate the merged child on [`merge_eval_rows`] of the parents.
//! - `GepaOptions` gains `component_selection` (default `round_robin`, today's lever rotation);
//!   the reflection step picks its lever through [`ComponentLedger::choose`] and records each
//!   accepted child with [`ComponentLedger::record_change`].

use std::collections::{BTreeMap, BTreeSet};

use hillclimb_contracts::{InterventionKind, InterventionSpec};
use serde::{Deserialize, Serialize};

use crate::selectors::{weighted_draw, BoundedRng, CandidateId};

/// One editable component of a candidate.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "name")]
pub enum Component {
    Prompt(String),
    Harness(String),
    Source(String),
    EnvProjection(String),
    ModelRoute,
}

/// A policy id and the interventions that produced it from the seed, oldest first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateLineage {
    pub policy: CandidateId,
    #[serde(default)]
    pub lineage: Vec<InterventionSpec>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "error")]
pub enum CandidateError {
    /// GEPA only takes instantaneous interventions (Decision 10).
    WeightUpdate { kind: InterventionKind },
    /// Same content as an already registered candidate.
    Duplicate { hash: String, existing: CandidateId },
    /// A crossover needs at least two parents.
    TooFewParents { count: usize },
}

/// Components a single intervention touches. Rejects weight updates.
pub fn components(spec: &InterventionSpec) -> Result<BTreeSet<Component>, CandidateError> {
    let keys = |map: &BTreeMap<String, String>, make: fn(String) -> Component| {
        map.keys().cloned().map(make).collect::<BTreeSet<_>>()
    };
    match spec {
        InterventionSpec::PromptPatch(map) => Ok(keys(map, Component::Prompt)),
        InterventionSpec::HarnessPatch(map) => Ok(keys(map, Component::Harness)),
        InterventionSpec::EnvProjectionPatch(map) => Ok(keys(map, Component::EnvProjection)),
        InterventionSpec::SourceEdit(edit) => Ok([Component::Source(edit.path.clone())].into()),
        InterventionSpec::ModelRoutePatch(_) => Ok([Component::ModelRoute].into()),
        InterventionSpec::Sft(_)
        | InterventionSpec::Fbc(_)
        | InterventionSpec::Opsd(_)
        | InterventionSpec::Rlvr(_) => Err(CandidateError::WeightUpdate { kind: spec.into() }),
    }
}

/// Components touched by a run of interventions.
pub fn lineage_components(specs: &[InterventionSpec]) -> Result<BTreeSet<Component>, CandidateError> {
    let mut touched = BTreeSet::new();
    for spec in specs {
        touched.extend(components(spec)?);
    }
    Ok(touched)
}

/// The content a lineage resolves to: last write wins for patch keys and the model route;
/// source edits accumulate in order as `(before, after)` pairs (their `parent` binding is
/// excluded so the same content reached by different paths hashes equal).
fn effective_content(specs: &[InterventionSpec]) -> Result<BTreeMap<String, Vec<String>>, CandidateError> {
    fn key(component: &Component) -> String {
        serde_json::to_string(component).unwrap_or_default()
    }
    let mut content: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for spec in specs {
        let patches: Vec<(Component, &String)> = match spec {
            InterventionSpec::PromptPatch(map) => {
                map.iter().map(|(k, v)| (Component::Prompt(k.clone()), v)).collect()
            }
            InterventionSpec::HarnessPatch(map) => {
                map.iter().map(|(k, v)| (Component::Harness(k.clone()), v)).collect()
            }
            InterventionSpec::EnvProjectionPatch(map) => {
                map.iter().map(|(k, v)| (Component::EnvProjection(k.clone()), v)).collect()
            }
            InterventionSpec::ModelRoutePatch(route) => vec![(Component::ModelRoute, route)],
            InterventionSpec::SourceEdit(edit) => {
                let entry = content.entry(key(&Component::Source(edit.path.clone()))).or_default();
                entry.push(edit.before.clone());
                entry.push(edit.after.clone());
                Vec::new()
            }
            InterventionSpec::Sft(_)
            | InterventionSpec::Fbc(_)
            | InterventionSpec::Opsd(_)
            | InterventionSpec::Rlvr(_) => return Err(CandidateError::WeightUpdate { kind: spec.into() }),
        };
        for (component, value) in patches {
            content.insert(key(&component), vec![value.clone()]);
        }
    }
    Ok(content)
}

/// FNV-1a 64-bit, twice with distinct offsets, rendered as 32 hex digits.
fn fnv128_hex(bytes: &[u8]) -> String {
    let fnv = |offset: u64| {
        bytes.iter().fold(offset, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3))
    };
    format!("{:016x}{:016x}", fnv(0xcbf2_9ce4_8422_2325), fnv(0x6c62_272e_07bb_0142))
}

/// Content hash of a lineage's effective content. Rejects weight updates.
pub fn content_hash(specs: &[InterventionSpec]) -> Result<String, CandidateError> {
    let content = effective_content(specs)?;
    let canonical = serde_json::to_string(&content).unwrap_or_default();
    Ok(fnv128_hex(canonical.as_bytes()))
}

/// Hashes of every registered candidate, for rejection before evaluation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DuplicateRegistry {
    #[serde(default)]
    by_hash: BTreeMap<String, CandidateId>,
}

impl DuplicateRegistry {
    /// Register a candidate; returns its hash, or `Duplicate` if the content is already known.
    pub fn admit(&mut self, candidate: &CandidateLineage) -> Result<String, CandidateError> {
        let hash = content_hash(&candidate.lineage)?;
        if let Some(existing) = self.by_hash.get(&hash) {
            return Err(CandidateError::Duplicate { hash, existing: existing.clone() });
        }
        self.by_hash.insert(hash.clone(), candidate.policy.clone());
        Ok(hash)
    }
}

/// Result of code crossover.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "crossover")]
pub enum Crossover {
    /// Disjoint components: materialize `apply` on `base` with no LLM call. `lineage` is the
    /// merged child's full lineage; `sources` maps each changed component to the parent it
    /// came from.
    Compose {
        base: CandidateId,
        apply: Vec<InterventionSpec>,
        lineage: Vec<InterventionSpec>,
        sources: BTreeMap<String, CandidateId>,
    },
    /// The parents changed these components since their common ancestor: the LLM merger decides.
    Overlap { components: BTreeSet<Component> },
}

fn common_prefix(left: &[InterventionSpec], right: &[InterventionSpec]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// Compose two or more parents' lineages per component. The first parent is the base; each
/// further parent contributes the interventions it made since its common ancestor with the
/// accumulated child. Any component changed on both sides since that ancestor is an overlap.
pub fn compose(parents: &[CandidateLineage]) -> Result<Crossover, CandidateError> {
    let [base, rest @ ..] = parents else {
        return Err(CandidateError::TooFewParents { count: 0 });
    };
    if rest.is_empty() {
        return Err(CandidateError::TooFewParents { count: 1 });
    }
    let mut lineage = base.lineage.clone();
    let mut apply = Vec::new();
    let mut sources = BTreeMap::new();
    let label = |component: &Component| serde_json::to_string(component).unwrap_or_default();
    let ancestor = rest
        .iter()
        .map(|parent| common_prefix(&base.lineage, &parent.lineage))
        .min()
        .unwrap_or(0);
    for component in lineage_components(&base.lineage[ancestor..])? {
        sources.insert(label(&component), base.policy.clone());
    }
    for parent in rest {
        let shared = common_prefix(&lineage, &parent.lineage);
        let ours = lineage_components(&lineage[shared..])?;
        let theirs_specs = &parent.lineage[shared..];
        let theirs = lineage_components(theirs_specs)?;
        let overlap: BTreeSet<Component> = ours.intersection(&theirs).cloned().collect();
        if !overlap.is_empty() {
            return Ok(Crossover::Overlap { components: overlap });
        }
        for component in &theirs {
            sources.insert(label(component), parent.policy.clone());
        }
        lineage.extend_from_slice(theirs_specs);
        apply.extend_from_slice(theirs_specs);
    }
    Ok(Crossover::Compose { base: base.policy.clone(), apply, lineage, sources })
}

/// Rows a merge is scored on: every row any parent failed (score below 1.0) on its minibatch,
/// in sorted order.
#[must_use]
pub fn merge_eval_rows(parent_minibatches: &[&BTreeMap<String, f64>]) -> Vec<String> {
    parent_minibatches
        .iter()
        .flat_map(|scores| scores.iter().filter(|(_, &score)| score < 1.0).map(|(row, _)| row.clone()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// How the reflection step picks the component to change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentSelection {
    /// Today's lever rotation.
    #[default]
    RoundRobin,
    /// Weighted toward components whose last change moved rows the parent now fails.
    LossWeighted,
    /// The proposer agent names the component.
    AgentChosen,
}

/// What happened the last time a component changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentRecord {
    pub component: Component,
    pub changed_by: CandidateId,
    /// Rows whose score moved, with the child's score minus the parent's.
    pub row_deltas: BTreeMap<String, f64>,
    pub changes: u32,
}

/// Per-component score ledger: which rows changed when each component last changed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ComponentLedger {
    #[serde(default)]
    records: Vec<ComponentRecord>,
}

impl ComponentLedger {
    #[must_use]
    pub fn get(&self, component: &Component) -> Option<&ComponentRecord> {
        self.records.iter().find(|record| &record.component == component)
    }

    /// Record a child that changed `touched` relative to its parent, on shared rows.
    pub fn record_change(
        &mut self,
        child: &CandidateId,
        touched: &BTreeSet<Component>,
        parent_scores: &BTreeMap<String, f64>,
        child_scores: &BTreeMap<String, f64>,
    ) {
        let row_deltas: BTreeMap<String, f64> = child_scores
            .iter()
            .filter_map(|(row, &after)| {
                let before = *parent_scores.get(row)?;
                (after != before).then(|| (row.clone(), after - before))
            })
            .collect();
        for component in touched {
            let changes = self.get(component).map_or(0, |record| record.changes) + 1;
            self.records.retain(|record| &record.component != component);
            self.records.push(ComponentRecord {
                component: component.clone(),
                changed_by: child.clone(),
                row_deltas: row_deltas.clone(),
                changes,
            });
        }
    }

    /// Pick the next component from `available` (non-empty, in a stable order).
    /// - `round_robin`: `available[cursor % len]`.
    /// - `loss_weighted`: weight `1 + |failing ∩ rows the component last moved|`, one draw.
    /// - `agent_chosen`: `agent_pick`, which must be in `available`.
    pub fn choose(
        &self,
        selection: ComponentSelection,
        available: &[Component],
        cursor: usize,
        failing_rows: &BTreeSet<String>,
        agent_pick: Option<&Component>,
        rng: &mut impl BoundedRng,
    ) -> Result<Component, String> {
        if available.is_empty() {
            return Err("GEPA has no component to select".to_owned());
        }
        match selection {
            ComponentSelection::RoundRobin => Ok(available[cursor % available.len()].clone()),
            ComponentSelection::LossWeighted => {
                let weights: Vec<(Component, usize)> = available
                    .iter()
                    .map(|component| {
                        let moved = self.get(component).map_or(0, |record| {
                            record.row_deltas.keys().filter(|row| failing_rows.contains(*row)).count()
                        });
                        (component.clone(), 1 + moved)
                    })
                    .collect();
                weighted_draw(&weights, rng)
            }
            ComponentSelection::AgentChosen => agent_pick
                .filter(|pick| available.contains(pick))
                .cloned()
                .ok_or_else(|| "agent_chosen component selection needs a listed component".to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hillclimb_contracts::SourceEdit;
    use serde_json::json;

    fn prompt(pairs: &[(&str, &str)]) -> InterventionSpec {
        InterventionSpec::PromptPatch(pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect())
    }

    fn edit(parent: &str, path: &str, before: &str, after: &str) -> InterventionSpec {
        InterventionSpec::SourceEdit(SourceEdit {
            parent: parent.to_owned(),
            path: path.to_owned(),
            before: before.to_owned(),
            after: after.to_owned(),
        })
    }

    fn lineage(policy: &str, specs: Vec<InterventionSpec>) -> CandidateLineage {
        CandidateLineage { policy: policy.to_owned(), lineage: specs }
    }

    #[test]
    fn disjoint_crossover_composes_without_an_llm_call() -> Result<(), CandidateError> {
        let shared = prompt(&[("system", "v1")]);
        let a = lineage("a", vec![shared.clone(), prompt(&[("system", "v2")])]);
        let b = lineage("b", vec![shared.clone(), edit("p1", "harness.py", "x = 1", "x = 2")]);
        let c = lineage("c", vec![InterventionSpec::ModelRoutePatch("small".into())]);
        let Crossover::Compose { base, apply, lineage, sources } = compose(&[a.clone(), b.clone(), c])? else {
            panic!("disjoint parents must compose");
        };
        assert_eq!(base, "a");
        assert_eq!(apply.len(), 2);
        assert_eq!(lineage.len(), 4);
        assert_eq!(sources.get(r#"{"kind":"prompt","name":"system"}"#).map(String::as_str), Some("a"));
        assert_eq!(sources.get(r#"{"kind":"source","name":"harness.py"}"#).map(String::as_str), Some("b"));
        assert_eq!(sources.get(r#"{"kind":"model_route"}"#).map(String::as_str), Some("c"));
        assert_eq!(
            lineage_components(&lineage)?,
            [
                Component::Prompt("system".into()),
                Component::Source("harness.py".into()),
                Component::ModelRoute
            ]
            .into()
        );
        assert!(matches!(compose(&[a]), Err(CandidateError::TooFewParents { count: 1 })));
        Ok(())
    }

    #[test]
    fn overlapping_components_need_the_llm_merger() -> Result<(), CandidateError> {
        let shared = prompt(&[("system", "v1")]);
        let a = lineage("a", vec![shared.clone(), prompt(&[("system", "v2"), ("user", "u")])]);
        let b = lineage("b", vec![shared, prompt(&[("system", "v3")]), edit("p", "h.py", "1", "2")]);
        assert_eq!(
            compose(&[a, b])?,
            Crossover::Overlap { components: [Component::Prompt("system".into())].into() }
        );
        Ok(())
    }

    #[test]
    fn weight_updates_are_rejected_with_a_typed_error() {
        for (spec, kind) in [
            (InterventionSpec::Sft(json!({})), InterventionKind::Sft),
            (InterventionSpec::Fbc(json!({})), InterventionKind::Fbc),
            (InterventionSpec::Opsd(json!({})), InterventionKind::Opsd),
            (InterventionSpec::Rlvr(json!({})), InterventionKind::Rlvr),
        ] {
            assert_eq!(components(&spec), Err(CandidateError::WeightUpdate { kind }));
            let mut registry = DuplicateRegistry::default();
            let candidate = lineage("w", vec![prompt(&[("system", "v")]), spec]);
            assert_eq!(registry.admit(&candidate), Err(CandidateError::WeightUpdate { kind }));
        }
    }

    #[test]
    fn duplicate_content_is_rejected_before_evaluation() -> Result<(), CandidateError> {
        let mut registry = DuplicateRegistry::default();
        let first = lineage("a", vec![prompt(&[("system", "v1")]), prompt(&[("system", "v2")])]);
        let hash = registry.admit(&first)?;
        // Different path, same effective content.
        let same = lineage("b", vec![prompt(&[("system", "v2")])]);
        assert_eq!(registry.admit(&same), Err(CandidateError::Duplicate { hash, existing: "a".into() }));
        // Same edit bound to a different parent id is still the same content.
        registry.admit(&lineage("c", vec![edit("p1", "h.py", "1", "2")]))?;
        assert!(matches!(
            registry.admit(&lineage("d", vec![edit("p2", "h.py", "1", "2")])),
            Err(CandidateError::Duplicate { .. })
        ));
        registry.admit(&lineage("e", vec![prompt(&[("system", "v3")])]))?;
        Ok(())
    }

    #[test]
    fn merge_rows_are_the_union_of_parent_failures() {
        let a: BTreeMap<String, f64> = [("r1".into(), 1.0), ("r2".into(), 0.0), ("r3".into(), 0.5)].into();
        let b: BTreeMap<String, f64> = [("r2".into(), 0.0), ("r4".into(), 0.0), ("r1".into(), 1.0)].into();
        assert_eq!(merge_eval_rows(&[&a, &b]), vec!["r2", "r3", "r4"]);
    }

    #[test]
    fn component_selection_modes_and_ledger() -> Result<(), String> {
        let system = Component::Prompt("system".into());
        let source = Component::Source("h.py".into());
        let available = vec![system.clone(), source.clone()];
        let mut ledger = ComponentLedger::default();
        let parent: BTreeMap<String, f64> = [("r1".into(), 0.0), ("r2".into(), 1.0), ("r3".into(), 0.0)].into();
        let child: BTreeMap<String, f64> = [("r1".into(), 1.0), ("r2".into(), 0.0), ("r3".into(), 0.0)].into();
        ledger.record_change(&"c1".to_owned(), &[source.clone()].into(), &parent, &child);
        let record = ledger.get(&source).ok_or("ledger records the change")?;
        assert_eq!(record.row_deltas, [("r1".into(), 1.0), ("r2".into(), -1.0)].into());
        assert_eq!(record.changes, 1);

        struct Fixed(usize);
        impl BoundedRng for Fixed {
            fn below(&mut self, bound: usize) -> Result<usize, String> {
                Ok(self.0 % bound)
            }
        }
        let none = BTreeSet::new();
        assert_eq!(ledger.choose(ComponentSelection::RoundRobin, &available, 3, &none, None, &mut Fixed(0))?, source);
        // Failing r2: source weight 2, system weight 1 → tickets [system, source, source].
        let failing: BTreeSet<String> = ["r2".into()].into();
        let pick = |n| ledger.choose(ComponentSelection::LossWeighted, &available, 0, &failing, None, &mut Fixed(n));
        assert_eq!(pick(0)?, system);
        assert_eq!(pick(1)?, source);
        assert_eq!(pick(2)?, source);
        let agent = ComponentSelection::AgentChosen;
        assert_eq!(ledger.choose(agent, &available, 0, &none, Some(&system), &mut Fixed(0))?, system);
        assert!(ledger.choose(agent, &available, 0, &none, None, &mut Fixed(0)).is_err());
        Ok(())
    }
}
