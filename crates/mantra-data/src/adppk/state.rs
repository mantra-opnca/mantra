//! The state-resolution table: one total function from what a row says to what its record is.
//!
//! [`resolve`] reads typed facts alone, so the whole table can be listed
//! (`examples/adppk_state_table.rs`) and held to an independent statement of the rules
//! (`validation/adppk_binding`). A row that no rule admits has a named refusal, never a state.

use super::rules::AdppkRule;
use super::AdppkEventClass;
use serde::Serialize;

/// The value column of a row, read under the declared tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueFact {
    /// A declared missing token.
    Missing,
    /// A number within the row's limits, or with none to compare it with.
    Number,
    /// A number below the row's lower limit or above its upper one.
    NumberOutsideLimits,
    /// A number declared to stand for no measurement on this row.
    Placeholder,
}

/// The missing-value flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MissingFlagFact {
    Observed,
    Missing,
}

/// The quantification flags, each side's columns already found to agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantificationFact {
    None,
    Below,
    Above,
    Both,
}

/// The limit on the raised flag's side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitFact {
    Valid,
    Absent,
    /// Not a positive finite number.
    Invalid,
}

/// The exclusion flag beside its reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionFact {
    None,
    Flagged,
    FlagWithoutReason,
    ReasonWithoutFlag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RowFacts {
    pub event: AdppkEventClass,
    pub value: ValueFact,
    pub missing_flag: MissingFlagFact,
    pub quantification: QuantificationFact,
    pub limit: LimitFact,
    pub exclusion: ExclusionFact,
}

/// What a raised quantification flag may do, on one side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FlagPolicy {
    Refuse,
    Censor,
    /// Censor, also where the missing-value flag is raised.
    CensorOverMissingFlag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StatePolicy {
    pub below: FlagPolicy,
    pub above: FlagPolicy,
    pub exclude_quantification_overlap: bool,
}

/// The record a rule gives a row.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ResolvedState {
    Dose,
    /// A reset of every compartment (issue #495).
    Reset,
    /// A reset and then a dose, two records from one row (issue #495).
    ResetThenDose,
    Observation,
    MissingObservation,
    LeftCensoredObservation,
    RightCensoredObservation,
    ExcludedObservation,
}

/// The rule that decides a row. [`AdppkRule::state`] is its record, `None` for a refusal.
pub fn resolve(facts: RowFacts, policy: StatePolicy) -> AdppkRule {
    match facts.event {
        AdppkEventClass::Dose => resolve_dose(facts, AdppkRule::DoseRecord),
        AdppkEventClass::Reset => resolve_dose(facts, AdppkRule::ResetRecord),
        AdppkEventClass::ResetThenDose => resolve_dose(facts, AdppkRule::ResetThenDoseRecord),
        AdppkEventClass::Observation => resolve_observation(facts, policy),
    }
}

/// A dose is a dose whatever its missing-value flag says; what only an observation can carry is
/// refused on it. A reset row and a reset-then-dose row (issue #495) are read the same way, each
/// to its own record.
fn resolve_dose(facts: RowFacts, record: AdppkRule) -> AdppkRule {
    if facts.exclusion != ExclusionFact::None {
        return AdppkRule::ExcludedDose;
    }
    if facts.quantification != QuantificationFact::None {
        return AdppkRule::QuantificationFlagOnDose;
    }
    match facts.value {
        ValueFact::Missing | ValueFact::Placeholder => record,
        ValueFact::Number | ValueFact::NumberOutsideLimits => AdppkRule::ValueOnDose,
    }
}

fn resolve_observation(facts: RowFacts, policy: StatePolicy) -> AdppkRule {
    match facts.exclusion {
        ExclusionFact::FlagWithoutReason => return AdppkRule::ExclusionWithoutReason,
        ExclusionFact::ReasonWithoutFlag => return AdppkRule::ReasonWithoutExclusion,
        ExclusionFact::None | ExclusionFact::Flagged => {}
    }
    let marked_observed_without_value =
        facts.value == ValueFact::Missing && facts.missing_flag == MissingFlagFact::Observed;
    let excluded = facts.exclusion == ExclusionFact::Flagged;
    let (side, censored) = match facts.quantification {
        QuantificationFact::Both => return AdppkRule::BothQuantificationFlags,
        QuantificationFact::None => return resolve_unflagged(facts, excluded),
        QuantificationFact::Below => (policy.below, AdppkRule::BelowLimitCensored),
        QuantificationFact::Above => (policy.above, AdppkRule::AboveLimitCensored),
    };
    if excluded {
        return if !policy.exclude_quantification_overlap {
            AdppkRule::ExclusionOverlapsQuantification
        } else if marked_observed_without_value {
            AdppkRule::ObservedWithoutValue
        } else {
            AdppkRule::ExcludedOverQuantification
        };
    }
    if side == FlagPolicy::Refuse {
        return AdppkRule::NoCensoringRule;
    }
    match facts.limit {
        LimitFact::Absent => return AdppkRule::LimitAbsent,
        LimitFact::Invalid => return AdppkRule::LimitInvalid,
        LimitFact::Valid => {}
    }
    match (facts.value, facts.missing_flag) {
        (ValueFact::Number | ValueFact::NumberOutsideLimits, _) => {
            AdppkRule::NumberBesideQuantificationFlag
        }
        (ValueFact::Missing, MissingFlagFact::Observed) => AdppkRule::ObservedWithoutValue,
        (ValueFact::Placeholder, MissingFlagFact::Observed) => censored,
        (ValueFact::Missing | ValueFact::Placeholder, MissingFlagFact::Missing) => {
            if side == FlagPolicy::CensorOverMissingFlag {
                match censored {
                    AdppkRule::BelowLimitCensored => AdppkRule::BelowLimitCensoredOverMissing,
                    _ => AdppkRule::AboveLimitCensoredOverMissing,
                }
            } else {
                AdppkRule::MissingFlagBesideQuantificationFlag
            }
        }
    }
}

/// An observation row with no quantification flag. A placeholder is declared for a flagged row, so
/// here it is the number it spells.
fn resolve_unflagged(facts: RowFacts, excluded: bool) -> AdppkRule {
    match (facts.value, facts.missing_flag, excluded) {
        (ValueFact::Missing, MissingFlagFact::Observed, _) => AdppkRule::ObservedWithoutValue,
        (_, _, true) => AdppkRule::ExcludedRecord,
        (ValueFact::Missing, MissingFlagFact::Missing, false) => AdppkRule::MissingRecord,
        (_, MissingFlagFact::Missing, false) => AdppkRule::MissingWithValue,
        (ValueFact::NumberOutsideLimits, MissingFlagFact::Observed, false) => {
            AdppkRule::UnflaggedOutsideLimits
        }
        (ValueFact::Number | ValueFact::Placeholder, MissingFlagFact::Observed, false) => {
            AdppkRule::ObservedRecord
        }
    }
}

pub const EVENTS: [AdppkEventClass; 4] = [
    AdppkEventClass::Observation,
    AdppkEventClass::Dose,
    AdppkEventClass::Reset,
    AdppkEventClass::ResetThenDose,
];
pub const VALUES: [ValueFact; 4] = [
    ValueFact::Missing,
    ValueFact::Number,
    ValueFact::NumberOutsideLimits,
    ValueFact::Placeholder,
];
pub const MISSING_FLAGS: [MissingFlagFact; 2] =
    [MissingFlagFact::Observed, MissingFlagFact::Missing];
pub const QUANTIFICATIONS: [QuantificationFact; 4] = [
    QuantificationFact::None,
    QuantificationFact::Below,
    QuantificationFact::Above,
    QuantificationFact::Both,
];
pub const LIMITS: [LimitFact; 3] = [LimitFact::Valid, LimitFact::Absent, LimitFact::Invalid];
pub const EXCLUSIONS: [ExclusionFact; 4] = [
    ExclusionFact::None,
    ExclusionFact::Flagged,
    ExclusionFact::FlagWithoutReason,
    ExclusionFact::ReasonWithoutFlag,
];
pub const FLAG_POLICIES: [FlagPolicy; 3] = [
    FlagPolicy::Refuse,
    FlagPolicy::Censor,
    FlagPolicy::CensorOverMissingFlag,
];

/// Every combination of facts, in the order of the arrays above.
pub fn all_facts() -> impl Iterator<Item = RowFacts> {
    EVENTS.into_iter().flat_map(|event| {
        VALUES.into_iter().flat_map(move |value| {
            MISSING_FLAGS.into_iter().flat_map(move |missing_flag| {
                QUANTIFICATIONS.into_iter().flat_map(move |quantification| {
                    LIMITS.into_iter().flat_map(move |limit| {
                        EXCLUSIONS.into_iter().map(move |exclusion| RowFacts {
                            event,
                            value,
                            missing_flag,
                            quantification,
                            limit,
                            exclusion,
                        })
                    })
                })
            })
        })
    })
}

/// Every policy a request can declare.
pub fn all_policies() -> impl Iterator<Item = StatePolicy> {
    FLAG_POLICIES.into_iter().flat_map(|below| {
        FLAG_POLICIES.into_iter().flat_map(move |above| {
            [false, true]
                .into_iter()
                .map(move |exclude_quantification_overlap| StatePolicy {
                    below,
                    above,
                    exclude_quantification_overlap,
                })
        })
    })
}
