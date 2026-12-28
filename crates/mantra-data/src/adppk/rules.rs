//! Every rule the importer decides by, each with its record or refusal, the guide section it
//! reads and one sentence. The report, the documentation and the validation study name rules by
//! [`AdppkRule::id`].

use super::state::ResolvedState;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A rule of the import. Section numbers are the CDISC guide's (ADaM popPK IG v1.0, 2023-10-06);
/// the rules are MANTRA's own reading of it.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AdppkRule {
    DoseRecord,
    ResetRecord,
    ResetThenDoseRecord,
    ObservedRecord,
    MissingRecord,
    BelowLimitCensored,
    BelowLimitCensoredOverMissing,
    AboveLimitCensored,
    AboveLimitCensoredOverMissing,
    ExcludedRecord,
    ExcludedOverQuantification,
    ExcludedDose,
    QuantificationFlagOnDose,
    ValueOnDose,
    ExclusionWithoutReason,
    ReasonWithoutExclusion,
    BothQuantificationFlags,
    ExclusionOverlapsQuantification,
    NoCensoringRule,
    LimitAbsent,
    LimitInvalid,
    NumberBesideQuantificationFlag,
    ObservedWithoutValue,
    MissingFlagBesideQuantificationFlag,
    MissingWithValue,
    UnflaggedOutsideLimits,
    EventCodeUnmapped,
    AnalyteUnmapped,
    SeveralAnalytesUndeclared,
    RouteUnmapped,
    FlagCodeUnmapped,
    PairedFlagsDisagree,
    BlankUndeclared,
    TextNotANumber,
    SentinelUndeclared,
    ValueCopyDisagrees,
    CodePairNotOneToOne,
    SubjectBlank,
    SubjectSpelledTwoWays,
    SubjectCollision,
    TimeMissing,
    PartialDate,
    IntervalCollection,
    DoseFieldOnObservation,
    DoseFieldOnReset,
    DoseAmountMissing,
    DoseAmountNotPositive,
    RateCodeUnsupported,
    InfusionWithoutDuration,
    DurationWithoutInfusion,
    InfusionFieldsDisagree,
    UnitUnmapped,
    StructuralColumnActive,
    RecordSequenceInvalid,
    OrderAmbiguous,
    RequestInvalid,
    SourceChanged,
    SourceMalformed,
    ColumnAbsent,
    ColumnUndeclared,
    BindingRefused,
}

/// Every rule, in the order the documentation lists them.
pub const RULES: [AdppkRule; 61] = [
    AdppkRule::DoseRecord,
    AdppkRule::ResetRecord,
    AdppkRule::ResetThenDoseRecord,
    AdppkRule::ObservedRecord,
    AdppkRule::MissingRecord,
    AdppkRule::BelowLimitCensored,
    AdppkRule::BelowLimitCensoredOverMissing,
    AdppkRule::AboveLimitCensored,
    AdppkRule::AboveLimitCensoredOverMissing,
    AdppkRule::ExcludedRecord,
    AdppkRule::ExcludedOverQuantification,
    AdppkRule::ExcludedDose,
    AdppkRule::QuantificationFlagOnDose,
    AdppkRule::ValueOnDose,
    AdppkRule::ExclusionWithoutReason,
    AdppkRule::ReasonWithoutExclusion,
    AdppkRule::BothQuantificationFlags,
    AdppkRule::ExclusionOverlapsQuantification,
    AdppkRule::NoCensoringRule,
    AdppkRule::LimitAbsent,
    AdppkRule::LimitInvalid,
    AdppkRule::NumberBesideQuantificationFlag,
    AdppkRule::ObservedWithoutValue,
    AdppkRule::MissingFlagBesideQuantificationFlag,
    AdppkRule::MissingWithValue,
    AdppkRule::UnflaggedOutsideLimits,
    AdppkRule::EventCodeUnmapped,
    AdppkRule::AnalyteUnmapped,
    AdppkRule::SeveralAnalytesUndeclared,
    AdppkRule::RouteUnmapped,
    AdppkRule::FlagCodeUnmapped,
    AdppkRule::PairedFlagsDisagree,
    AdppkRule::BlankUndeclared,
    AdppkRule::TextNotANumber,
    AdppkRule::SentinelUndeclared,
    AdppkRule::ValueCopyDisagrees,
    AdppkRule::CodePairNotOneToOne,
    AdppkRule::SubjectBlank,
    AdppkRule::SubjectSpelledTwoWays,
    AdppkRule::SubjectCollision,
    AdppkRule::TimeMissing,
    AdppkRule::PartialDate,
    AdppkRule::IntervalCollection,
    AdppkRule::DoseFieldOnObservation,
    AdppkRule::DoseFieldOnReset,
    AdppkRule::DoseAmountMissing,
    AdppkRule::DoseAmountNotPositive,
    AdppkRule::RateCodeUnsupported,
    AdppkRule::InfusionWithoutDuration,
    AdppkRule::DurationWithoutInfusion,
    AdppkRule::InfusionFieldsDisagree,
    AdppkRule::UnitUnmapped,
    AdppkRule::StructuralColumnActive,
    AdppkRule::RecordSequenceInvalid,
    AdppkRule::OrderAmbiguous,
    AdppkRule::RequestInvalid,
    AdppkRule::SourceChanged,
    AdppkRule::SourceMalformed,
    AdppkRule::ColumnAbsent,
    AdppkRule::ColumnUndeclared,
    AdppkRule::BindingRefused,
];

impl AdppkRule {
    /// The rule's name in a report.
    pub fn id(self) -> &'static str {
        match self {
            Self::DoseRecord => "dose_record",
            Self::ResetRecord => "reset_record",
            Self::ResetThenDoseRecord => "reset_then_dose_record",
            Self::ObservedRecord => "observed_record",
            Self::MissingRecord => "missing_record",
            Self::BelowLimitCensored => "below_limit_censored",
            Self::BelowLimitCensoredOverMissing => "below_limit_censored_over_missing",
            Self::AboveLimitCensored => "above_limit_censored",
            Self::AboveLimitCensoredOverMissing => "above_limit_censored_over_missing",
            Self::ExcludedRecord => "excluded_record",
            Self::ExcludedOverQuantification => "excluded_over_quantification",
            Self::ExcludedDose => "excluded_dose",
            Self::QuantificationFlagOnDose => "quantification_flag_on_dose",
            Self::ValueOnDose => "value_on_dose",
            Self::ExclusionWithoutReason => "exclusion_without_reason",
            Self::ReasonWithoutExclusion => "reason_without_exclusion",
            Self::BothQuantificationFlags => "both_quantification_flags",
            Self::ExclusionOverlapsQuantification => "exclusion_overlaps_quantification",
            Self::NoCensoringRule => "no_censoring_rule",
            Self::LimitAbsent => "limit_absent",
            Self::LimitInvalid => "limit_invalid",
            Self::NumberBesideQuantificationFlag => "number_beside_quantification_flag",
            Self::ObservedWithoutValue => "observed_without_value",
            Self::MissingFlagBesideQuantificationFlag => "missing_flag_beside_quantification_flag",
            Self::MissingWithValue => "missing_with_value",
            Self::UnflaggedOutsideLimits => "unflagged_outside_limits",
            Self::EventCodeUnmapped => "event_code_unmapped",
            Self::AnalyteUnmapped => "analyte_unmapped",
            Self::SeveralAnalytesUndeclared => "several_analytes_undeclared",
            Self::RouteUnmapped => "route_unmapped",
            Self::FlagCodeUnmapped => "flag_code_unmapped",
            Self::PairedFlagsDisagree => "paired_flags_disagree",
            Self::BlankUndeclared => "blank_undeclared",
            Self::TextNotANumber => "text_not_a_number",
            Self::SentinelUndeclared => "sentinel_undeclared",
            Self::ValueCopyDisagrees => "value_copy_disagrees",
            Self::CodePairNotOneToOne => "code_pair_not_one_to_one",
            Self::SubjectBlank => "subject_blank",
            Self::SubjectSpelledTwoWays => "subject_spelled_two_ways",
            Self::SubjectCollision => "subject_collision",
            Self::TimeMissing => "time_missing",
            Self::PartialDate => "partial_date",
            Self::IntervalCollection => "interval_collection",
            Self::DoseFieldOnObservation => "dose_field_on_observation",
            Self::DoseFieldOnReset => "dose_field_on_reset",
            Self::DoseAmountMissing => "dose_amount_missing",
            Self::DoseAmountNotPositive => "dose_amount_not_positive",
            Self::RateCodeUnsupported => "rate_code_unsupported",
            Self::InfusionWithoutDuration => "infusion_without_duration",
            Self::DurationWithoutInfusion => "duration_without_infusion",
            Self::InfusionFieldsDisagree => "infusion_fields_disagree",
            Self::UnitUnmapped => "unit_unmapped",
            Self::StructuralColumnActive => "structural_column_active",
            Self::RecordSequenceInvalid => "record_sequence_invalid",
            Self::OrderAmbiguous => "order_ambiguous",
            Self::RequestInvalid => "request_invalid",
            Self::SourceChanged => "source_changed",
            Self::SourceMalformed => "source_malformed",
            Self::ColumnAbsent => "column_absent",
            Self::ColumnUndeclared => "column_undeclared",
            Self::BindingRefused => "binding_refused",
        }
    }

    /// The record the rule gives a row; `None` for a refusal.
    pub fn state(self) -> Option<ResolvedState> {
        match self {
            Self::DoseRecord => Some(ResolvedState::Dose),
            Self::ResetRecord => Some(ResolvedState::Reset),
            Self::ResetThenDoseRecord => Some(ResolvedState::ResetThenDose),
            Self::ObservedRecord => Some(ResolvedState::Observation),
            Self::MissingRecord => Some(ResolvedState::MissingObservation),
            Self::BelowLimitCensored => Some(ResolvedState::LeftCensoredObservation),
            Self::BelowLimitCensoredOverMissing => Some(ResolvedState::LeftCensoredObservation),
            Self::AboveLimitCensored => Some(ResolvedState::RightCensoredObservation),
            Self::AboveLimitCensoredOverMissing => Some(ResolvedState::RightCensoredObservation),
            Self::ExcludedRecord => Some(ResolvedState::ExcludedObservation),
            Self::ExcludedOverQuantification => Some(ResolvedState::ExcludedObservation),
            Self::ExcludedDose
            | Self::QuantificationFlagOnDose
            | Self::ValueOnDose
            | Self::ExclusionWithoutReason
            | Self::ReasonWithoutExclusion
            | Self::BothQuantificationFlags
            | Self::ExclusionOverlapsQuantification
            | Self::NoCensoringRule
            | Self::LimitAbsent
            | Self::LimitInvalid
            | Self::NumberBesideQuantificationFlag
            | Self::ObservedWithoutValue
            | Self::MissingFlagBesideQuantificationFlag
            | Self::MissingWithValue
            | Self::UnflaggedOutsideLimits
            | Self::EventCodeUnmapped
            | Self::AnalyteUnmapped
            | Self::SeveralAnalytesUndeclared
            | Self::RouteUnmapped
            | Self::FlagCodeUnmapped
            | Self::PairedFlagsDisagree
            | Self::BlankUndeclared
            | Self::TextNotANumber
            | Self::SentinelUndeclared
            | Self::ValueCopyDisagrees
            | Self::CodePairNotOneToOne
            | Self::SubjectBlank
            | Self::SubjectSpelledTwoWays
            | Self::SubjectCollision
            | Self::TimeMissing
            | Self::PartialDate
            | Self::IntervalCollection
            | Self::DoseFieldOnObservation
            | Self::DoseFieldOnReset
            | Self::DoseAmountMissing
            | Self::DoseAmountNotPositive
            | Self::RateCodeUnsupported
            | Self::InfusionWithoutDuration
            | Self::DurationWithoutInfusion
            | Self::InfusionFieldsDisagree
            | Self::UnitUnmapped
            | Self::StructuralColumnActive
            | Self::RecordSequenceInvalid
            | Self::OrderAmbiguous
            | Self::RequestInvalid
            | Self::SourceChanged
            | Self::SourceMalformed
            | Self::ColumnAbsent
            | Self::ColumnUndeclared
            | Self::BindingRefused => None,
        }
    }

    /// The guide section the rule reads, empty for a rule about the request or the file.
    pub fn guide(self) -> &'static str {
        match self {
            Self::DoseRecord => "§3.2 EVID, MDV",
            Self::ResetRecord => "§3.2 EVID",
            Self::ResetThenDoseRecord => "§3.2 EVID, AMT",
            Self::ObservedRecord => "§3.2 DV, MDV",
            Self::MissingRecord => "§3.2 MDV",
            Self::BelowLimitCensored => "§3.2 BLQFL, ALLOQ",
            Self::BelowLimitCensoredOverMissing => "§3.2 BLQFL, ALLOQ; Appendix A",
            Self::AboveLimitCensored => "§3.2 ALQFL, AULOQ",
            Self::AboveLimitCensoredOverMissing => "§3.2 ALQFL, AULOQ",
            Self::ExcludedRecord => "§3.2 EXCLF, EXCLFCOM",
            Self::ExcludedOverQuantification => "§3.2 EXCLF; §3.4",
            Self::ExcludedDose => "§3.2 EXCLF, EVID",
            Self::QuantificationFlagOnDose => "§3.2 BLQFL, ALQFL",
            Self::ValueOnDose => "§3.2 DV",
            Self::ExclusionWithoutReason => "§3.2 EXCLFCOM",
            Self::ReasonWithoutExclusion => "§3.2 EXCLF, EXCLFCOM",
            Self::BothQuantificationFlags => "§3.2 BLQFL, ALQFL",
            Self::ExclusionOverlapsQuantification => "§3.2 EXCLF, BLQFL, ALQFL",
            Self::NoCensoringRule => "§3.2 BLQFL, ALQFL",
            Self::LimitAbsent => "§3.2 ALLOQ, AULOQ",
            Self::LimitInvalid => "§3.2 ALLOQ, AULOQ",
            Self::NumberBesideQuantificationFlag => "§3.2 DV, BLQFL, ALQFL",
            Self::ObservedWithoutValue => "§3.2 MDV",
            Self::MissingFlagBesideQuantificationFlag => "§3.2 MDV, BLQFL; Appendix A",
            Self::MissingWithValue => "§3.2 MDV, DV",
            Self::UnflaggedOutsideLimits => "§3.2 BLQFL, ALQFL",
            Self::EventCodeUnmapped => "§3.2 EVID",
            Self::AnalyteUnmapped => "§3.2 DVID, DVIDN",
            Self::SeveralAnalytesUndeclared => "§3.2 DVID",
            Self::RouteUnmapped => "§3.2 ROUTE, CMT",
            Self::FlagCodeUnmapped => "§3.2 MDV, BLQFL, ALQFL, EXCLF",
            Self::PairedFlagsDisagree => "§3.2",
            Self::BlankUndeclared => "§5",
            Self::TextNotANumber => "§3.2 DV, USTRESC; §4",
            Self::SentinelUndeclared => "§4",
            Self::ValueCopyDisagrees => "§3.2 DV, AVAL",
            Self::CodePairNotOneToOne => "§3.2",
            Self::SubjectBlank => "§3.2 STUDYID, USUBJID",
            Self::SubjectSpelledTwoWays => "§3.2 USUBJID",
            Self::SubjectCollision => "§3.2 STUDYID, USUBJID",
            Self::TimeMissing => "§3.2 AFRLT; §5",
            Self::PartialDate => "§3.2 UDTC; §5",
            Self::IntervalCollection => "§3.2 AENDTM",
            Self::DoseFieldOnObservation => "§3.2 AMT",
            Self::DoseFieldOnReset => "§3.2 EVID, AMT",
            Self::DoseAmountMissing => "§3.2 AMT",
            Self::DoseAmountNotPositive => "§3.2 AMT",
            Self::RateCodeUnsupported => "§3.2 RATE",
            Self::InfusionWithoutDuration => "§3.2 DOSEDUR, RATE",
            Self::DurationWithoutInfusion => "§3.2 DOSEDUR, RATE",
            Self::InfusionFieldsDisagree => "§3.2 RATE; §5",
            Self::UnitUnmapped => "§3.2 AVALU, RLTU",
            Self::StructuralColumnActive => "§3.2 SS",
            Self::RecordSequenceInvalid => "§3.2 RECSEQ",
            Self::OrderAmbiguous => "§3.2 EVID",
            Self::RequestInvalid => "",
            Self::SourceChanged => "",
            Self::SourceMalformed => "",
            Self::ColumnAbsent => "§3.2",
            Self::ColumnUndeclared => "§3.2",
            Self::BindingRefused => "",
        }
    }

    /// What the rule finds, in one clause.
    pub fn describe(self) -> &'static str {
        match self {
            Self::DoseRecord => "a dose row, whatever its missing-value flag",
            Self::ResetRecord => "a reset row (EVID 3), whatever its missing-value flag: every compartment set back, to what `resets.to` declares",
            Self::ResetThenDoseRecord => "a reset-then-dose row (EVID 4), whatever its missing-value flag: a reset and then the row's dose, two records",
            Self::ObservedRecord => "a number, observed, with no quantification or exclusion flag",
            Self::MissingRecord => "no value, marked missing, with no quantification or exclusion flag",
            Self::BelowLimitCensored => "flagged below a valid lower limit, under a declared censoring rule",
            Self::BelowLimitCensoredOverMissing => "flagged below a valid lower limit and also marked missing, under a censoring rule that declares it",
            Self::AboveLimitCensored => "flagged above a valid upper limit, under a declared censoring rule",
            Self::AboveLimitCensoredOverMissing => "flagged above a valid upper limit and also marked missing, under a censoring rule that declares it",
            Self::ExcludedRecord => "flagged excluded with a reason",
            Self::ExcludedOverQuantification => "excluded with a reason and also flagged below or above a limit, where exclusion is declared to decide",
            Self::ExcludedDose => "a dose or reset row carries an exclusion flag or reason: dropping a dose changes the exposure, and no dose or reset disposition is defined",
            Self::QuantificationFlagOnDose => "a dose or reset row is flagged below or above a limit",
            Self::ValueOnDose => "a dose or reset row carries an observed value: a dose and an observation are two rows",
            Self::ExclusionWithoutReason => "the exclusion flag is raised and the reason is blank",
            Self::ReasonWithoutExclusion => "an exclusion reason is given and the flag is not raised",
            Self::BothQuantificationFlags => "flagged both below and above a limit",
            Self::ExclusionOverlapsQuantification => "excluded and also flagged below or above a limit, with no declared resolution",
            Self::NoCensoringRule => "a quantification flag is raised and the request declares no censoring rule for that side",
            Self::LimitAbsent => "the limit a flagged row is censored at is missing",
            Self::LimitInvalid => "the limit a flagged row is censored at is not a positive finite number",
            Self::NumberBesideQuantificationFlag => "a flagged row carries a number that no declared placeholder explains",
            Self::ObservedWithoutValue => "marked observed with no value",
            Self::MissingFlagBesideQuantificationFlag => "flagged below or above a limit and marked missing, and the censoring rule does not declare that coding: it is not a missing observation",
            Self::MissingWithValue => "marked missing beside a number",
            Self::UnflaggedOutsideLimits => "a number outside its own limits with the flag not raised",
            Self::EventCodeUnmapped => "an event code the request does not map; EVID 2 and other events have no reading",
            Self::AnalyteUnmapped => "an observation row's analyte code the request does not map",
            Self::SeveralAnalytesUndeclared => "several analytes on observation rows and no declared analyte mapping",
            Self::RouteUnmapped => "a dose row's route code the request does not map",
            Self::FlagCodeUnmapped => "a flag code that is neither raised nor lowered",
            Self::PairedFlagsDisagree => "a character flag and its numeric partner say different things",
            Self::BlankUndeclared => "a blank cell, and the request does not list the blank as a missing token",
            Self::TextNotANumber => "text where a number is read, and not a declared missing token",
            Self::SentinelUndeclared => "a number that is a missing-value code or an impossible value unless the request declares it",
            Self::ValueCopyDisagrees => "the two copies of the observed value differ",
            Self::CodePairNotOneToOne => "a character variable and its numeric partner do not map one to one",
            Self::SubjectBlank => "a row with no study or subject identifier",
            Self::SubjectSpelledTwoWays => "two identifiers that differ only in surrounding spaces, which binding would merge",
            Self::SubjectCollision => "one bound subject from two studies or two identifiers, not declared to be one person",
            Self::TimeMissing => "a row with no event time; none is imputed",
            Self::PartialDate => "a partial date or time; none is completed",
            Self::IntervalCollection => "an observation collected over an interval",
            Self::DoseFieldOnObservation => "a nonzero dose field on an observation row that is not declared an annotation",
            Self::DoseFieldOnReset => "a dose field on a reset row: a reset that also doses is a reset-then-dose row (EVID 4)",
            Self::DoseAmountMissing => "a dose row with no amount",
            Self::DoseAmountNotPositive => "a dose amount that is not positive",
            Self::RateCodeUnsupported => "a negative rate, which other software reads as a code for a modeled rate or duration",
            Self::InfusionWithoutDuration => "an infusion route with neither a rate nor a duration",
            Self::DurationWithoutInfusion => "a rate or duration on a route given at once",
            Self::InfusionFieldsDisagree => "amount, rate and duration that do not agree within the declared tolerance",
            Self::UnitUnmapped => "a unit code with no declared conversion for its quantity",
            Self::StructuralColumnActive => "a structural column declared inactive holds another code",
            Self::RecordSequenceInvalid => "a record sequence that is not a whole number, or is used twice, where it orders ties",
            Self::OrderAmbiguous => "records of one subject at one time that the declared order does not separate",
            Self::RequestInvalid => "the request contradicts itself or leaves out what the import needs",
            Self::SourceChanged => "the source is not the file the request names",
            Self::SourceMalformed => "the source is not a rectangular CSV with one name per column",
            Self::ColumnAbsent => "a column the request names is not in the source",
            Self::ColumnUndeclared => "a column that changes what records mean is in the source and the request gives it no role",
            Self::BindingRefused => "the generic binding refused the resolved rows",
        }
    }
}

/// A change the importer makes to a row's cells before binding. Each is counted.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AdppkNormalization {
    /// A declared missing token became a blank cell.
    MissingTokenBlanked,
    /// A missing-value flag beside a quantification flag was lowered: the record is censored.
    MissingFlagLowered,
    /// A declared placeholder number of a flagged or dose row was dropped.
    PlaceholderDropped,
    /// A dose field repeated on an observation row was dropped.
    DoseAnnotationDropped,
    /// `intravenous` became a bolus or an infusion by whether the row states a rate or duration.
    IntravenousResolved,
    /// A declared inactive code of a structural column was dropped.
    InactiveCodeDropped,
    /// A dose row's nominal time was left out, as declared.
    NominalTimeLeftOut,
    /// The study and subject identifiers were joined.
    SubjectKeyJoined,
    /// An explicit order was written from the declared sequence.
    OrderWritten,
}
