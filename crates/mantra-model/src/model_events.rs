//! Model-triggered events (issue #194): rules the model declares that emit breakpoints, finite
//! batches of future doses and named state resets at times the model computes.
//!
//! A rule is part of the model, never of the data. It names a trigger, and a finite ordered list of
//! events each at a delay after that trigger:
//!
//! - **`state_start`**: the subject's state start;
//! - **`record`**: an occurrence of a supplied record (a dose, marker, reset, infusion boundary),
//!   selected and sided exactly as a #303 anchored clock selects one;
//! - **`event`**: a previous generated event of another rule (`rule`, `ordinal`), under a declared
//!   causal order and finite termination (a rule may only name an earlier rule).
//!
//! A generated event is a separate origin from a supplied record: it is never given a source row,
//! and the supplied event document is never changed. Its place among every other event is the total
//! order `(time, priority, rule position, ordinal)`; a tie with a supplied record, or between two
//! rules at one priority, is refused by name rather than ordered by accident (`docs/model-events.md`).

use mantra_types::{SemanticId, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::clocks::{AnchorSelect, AnchorSide, ResetCompartments, TimeAnchor};

/// One declared rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventRule {
    pub id: SemanticId,
    pub trigger: ModelEventTrigger,
    /// The events one firing emits, in declared order (a ordinal is the position in this list).
    pub events: Vec<ModelEventSpec>,
    /// Breaks a tie between rules at one time: the smaller applies first. Two rules at one time and
    /// one priority are refused for the subject.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    /// When the rule fires. Omitted means once per matching trigger occurrence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifecycle: Option<RuleLifecycle>,
}

/// How often a rule fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RuleLifecycle {
    /// At the first matching occurrence only.
    Once,
    /// At every matching occurrence of a `record` trigger (the default for `select: each`).
    PerAnchor,
}

/// What starts a rule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelEventTrigger {
    StateStart,
    Record {
        anchor: TimeAnchor,
        select: RecordSelect,
        side: AnchorSide,
    },
    /// Event `ordinal` of an earlier rule.
    Event {
        rule: SemanticId,
        ordinal: u32,
    },
}

/// Which occurrences of a record anchor trigger a rule: the first, the `index`th (from 1), or each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum RecordSelect {
    Named(RecordSelectName),
    Index { index: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecordSelectName {
    First,
    Each,
}

impl RecordSelect {
    /// The #303 selector that finds a fixed occurrence, or `None` for `each`.
    pub fn as_anchor_select(self) -> Option<AnchorSelect> {
        match self {
            Self::Named(RecordSelectName::First) => {
                Some(AnchorSelect::Named(crate::clocks::AnchorSelectName::First))
            }
            Self::Named(RecordSelectName::Each) => None,
            Self::Index { index } => Some(AnchorSelect::Index { index }),
        }
    }
}

/// One emitted event: a delay after the trigger and what happens there.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelEventSpec {
    pub delay: DelaySource,
    pub unit: Unit,
    pub action: ModelEventAction,
    /// How many copies at `delay`, `2 * delay` ... when the batch is a regular series
    /// (`repeat` times, the spacing `interval` after the first). Expanded at compile time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat: Option<RepeatSpec>,
}

/// A regular series: `count` events, the `k`th at `delay + k * interval` (`k` from 0).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RepeatSpec {
    pub count: u32,
    pub interval: DelaySource,
}

/// A delay: a literal in the spec's unit, or an individual parameter in that unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum DelaySource {
    Literal { value: f64 },
    Individual { id: SemanticId },
}

/// A value an emitted dose or reset reads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventValueSource {
    Literal { value: f64 },
    Individual { id: SemanticId },
}

/// What an emitted event does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelEventAction {
    /// An instantaneous dose into the model's declared dose compartment.
    Dose {
        administration: mantra_types::DoseAdministration,
        amount: EventValueSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bioavailability: Option<EventValueSource>,
    },
    /// Returns compartments to their declared starting amounts.
    Reset { compartments: ResetCompartments },
    /// A stop of the solver where the model's piecewise dynamics are reevaluated, with no dose, no
    /// reset and no likelihood row.
    Breakpoint,
}

impl ModelEventAction {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Dose { .. } => "dose",
            Self::Reset { .. } => "reset",
            Self::Breakpoint => "breakpoint",
        }
    }
}
