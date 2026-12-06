//! Non-strict `reflection_evidence` option: how much per-row evidence the proposer sees.
//!
//! `auto` (default) means `full` outside strict mode and `compact` under strict parity: the
//! 12-01 A/B (benchmarks/gepa_superset_ab/results/rich-20261201T2258Z) closed most of the
//! ALFWorld gap to gepa-ai with no regression elsewhere. `compact` keeps the legacy proposer
//! input byte-for-byte. `full` adds the marker
//! `"reflection_evidence": "full"` to the proposer input; the DirectReflector sheet renderer
//! (`hillclimb-agents/src/sheet_full.rs`) then shows every minibatch row with its inputs,
//! full generated output and feedback (multi-kilobyte caps, newlines kept), the complete
//! companion components, and says a full rewrite of the component is welcome. The output
//! contract (`prompt_patch`) is unchanged. Strict parity rejects `full`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::GepaController;

/// Proposer input key carrying the evidence mode (present only for `full`).
pub const INPUT_KEY: &str = "reflection_evidence";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflectionEvidence {
    /// `full` in non-strict mode, `compact` under strict parity.
    #[default]
    Auto,
    /// Legacy sheet: capped, newline-flattened per-row evidence.
    Compact,
    /// gepa-ai-like: every row, generous caps, full component, rewrite welcome.
    Full,
}

impl ReflectionEvidence {
    #[must_use]
    pub fn is_full(self) -> bool {
        self == Self::Full
    }

    /// Whether the proposer gets full evidence in the given mode.
    #[must_use]
    pub fn effective_full(self, strict: bool) -> bool {
        !strict && matches!(self, Self::Full | Self::Auto)
    }
}

/// Adds the marker to `input` when full evidence applies (never under strict parity, so
/// strict inputs and their cache identity are unchanged).
pub(crate) fn inject(mode: ReflectionEvidence, strict: bool, input: &mut Value) {
    if mode.effective_full(strict) {
        input[INPUT_KEY] = json!("full");
    }
}

impl GepaController {
    pub(crate) fn inject_reflection_evidence(&self, input: &mut Value) {
        inject(self.options.reflection_evidence, self.strict(), input);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_is_default_full_outside_strict_compact_under_strict() {
        assert_eq!(ReflectionEvidence::default(), ReflectionEvidence::Auto);
        let mut auto = json!({"task": "t"});
        inject(ReflectionEvidence::Auto, false, &mut auto);
        assert_eq!(auto[INPUT_KEY], "full");
        let mut strict = json!({"task": "t"});
        inject(ReflectionEvidence::Auto, true, &mut strict);
        assert!(strict.get(INPUT_KEY).is_none());
    }

    #[test]
    fn compact_leaves_input_untouched() {
        let mut input = json!({"task": "t"});
        let before = input.to_string();
        inject(ReflectionEvidence::Compact, false, &mut input);
        assert_eq!(input.to_string(), before);
        inject(ReflectionEvidence::Full, true, &mut input);
        assert_eq!(input.to_string(), before, "strict never injects");
        inject(ReflectionEvidence::Full, false, &mut input);
        assert_eq!(input[INPUT_KEY], "full");
    }

    #[test]
    fn serde_names_are_snake_case() {
        assert_eq!(
            serde_json::to_value(ReflectionEvidence::Full).ok(),
            Some(json!("full"))
        );
        assert_eq!(
            serde_json::from_value::<ReflectionEvidence>(json!("compact")).ok(),
            Some(ReflectionEvidence::Compact)
        );
    }

    #[test]
    fn options_default_omits_field_and_strict_rejects_full() {
        let defaults = serde_json::to_value(crate::GepaOptions::default()).unwrap_or_default();
        assert!(defaults.get(INPUT_KEY).is_none(), "default options serialize unchanged");
        let full: crate::GepaOptions =
            serde_json::from_value(json!({"reflection_evidence": "full"})).unwrap_or_default();
        assert_eq!(full.reflection_evidence, ReflectionEvidence::Full);
    }
}
