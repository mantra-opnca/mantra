//! The import request (`mantra.adppk-import/v1alpha1`): every reading the importer makes of an
//! ADPPK table, declared. Nothing is read from a variable's name alone, and nothing the request
//! leaves out is guessed.

use super::state::{FlagPolicy, StatePolicy};
use crate::{
    BooleanStateMapping, CalendarBinding, CovariateColumnBinding, DoseTagColumnBinding,
    MeasurementColumnBinding, MultiplicativeUnitConversion, RecordValueColumnBinding,
    ResetDeclaration, SeriesColumnBinding, StateStartRule, TimelineOrigin,
    UnitDefinitionsReference,
};
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A declared reading of one CSV table laid out after CDISC ADPPK, expanded once into an ordinary
/// data-binding profile and a normalization plan (`docs/adppk-import.md`, issue #428).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdppkImportRequest {
    /// Always `mantra.adppk-import/v1alpha1`: the layout of this document.
    pub schema_version: String,
    /// A nonempty name for the request, carried into the resolved binding profile's id.
    pub id: String,
    /// The revision of MANTRA's own reading of the guide (the state table, the column registry,
    /// the refusals); 1 is the only one. It is not a version of the CDISC standard.
    pub profile_revision: u32,
    /// The CDISC document the source says it follows.
    pub source_standard: SourceStandard,
    /// The dataset and the metadata its units and codes were read from.
    pub source: SourceDescription,
    /// Cell texts that mean "no value" in a value, limit, dose, time or reason column (`""` and
    /// `"."` for a table exported from SAS). A blank that is not listed is refused.
    pub missing_tokens: Vec<String>,
    /// Who each row belongs to.
    pub identity: IdentityDeclaration,
    /// The event time and its origin.
    pub time: TimeDeclaration,
    /// Where each subject's state begins. Required in effect where a record is before the first
    /// dose: a record before the state start is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_start: Option<StateStartRule>,
    /// The event class of each row.
    pub events: EventDeclaration,
    /// What the source's reset rows meant (issue #495): NONMEM's `EVID = 3` sets every amount to
    /// `zero`, rxode2's and MANTRA's own reset set every compartment to its `declared_initial`
    /// amount. Required with a `reset` or `reset_then_dose` event class, refused without one, and
    /// written into the bound document, where a model with a declared initial amount refuses
    /// `zero` by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets: Option<ResetDeclaration>,
    /// How records at one time are ordered.
    pub event_order: EventOrder,
    /// The analyte column and the model endpoint each analyte is. Absent, the source must hold
    /// one analyte and the bound records name no endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analytes: Option<AnalyteDeclaration>,
    /// The observed value, its flags and limits, and the rules that resolve its state.
    pub observations: ObservationDeclaration,
    /// The dose fields and routes.
    pub dosing: DosingDeclaration,
    /// The unit of every quantity, with where it was stated.
    pub units: AdppkUnits,
    /// Per-subject values, each declared as the generic binding declares it.
    #[serde(default)]
    pub covariates: AdppkCovariates,
    /// Further character/numeric code pairs to hold to one-to-one; the pairs the guide names and
    /// this importer reads are held without being listed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub code_pairs: Vec<CodePair>,
    /// Structural columns the source carries but does not use (`SS`, `RESET`): every cell must
    /// hold a declared inactive code, and the column is then normalized away and counted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inactive_columns: Vec<InactiveColumn>,
    /// Columns kept in the import report beside each row, and read by nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained_columns: Vec<RetainedColumn>,
    /// Columns that say a value was imputed, listed in the report row by row.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imputation_flags: Vec<ImputationFlag>,
    /// The unit definitions the conversions are checked against, by digest (issue #240).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<UnitDefinitionsReference>,
}

/// The CDISC document the source declares it follows. Conformance to it is not evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceStandard {
    /// `ADPPK`, the only structure read.
    pub name: String,
    /// `1.0`, the only implementation guide version read.
    pub implementation_guide: String,
}

/// The source dataset and the metadata documents the request was written from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceDescription {
    /// The dataset's name (`ADPPK`, `ADPPKPOOL`), as the report prints it.
    pub dataset: String,
    /// The SHA-256 of the CSV the request was written for. Where given, another file is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// The documents that say what a CSV cannot: labels, units, code lists. At least one.
    pub metadata: Vec<MetadataReference>,
}

/// One metadata document, named so a unit can say it was read there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetadataReference {
    /// The name a unit's `reference` gives.
    pub id: String,
    /// What the document is (a dataset specification, a define file) and its version.
    pub description: String,
    /// Its SHA-256, where it is a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentityDeclaration {
    /// The study identifier column (`STUDYID`).
    pub study: String,
    /// The unique subject identifier column (`USUBJID`).
    pub subject: String,
    /// The numeric subject identifier column (`USUBJIDN`), held to one-to-one with `subject` as
    /// text and never read as a floating-point number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_numeric: Option<String>,
    /// The record sequence column (`RECSEQ`), carried in the report as provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_sequence: Option<String>,
    /// Which identity a bound record's subject is.
    pub key: SubjectKey,
}

/// The identity of a bound subject.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "rule", rename_all = "snake_case", deny_unknown_fields)]
pub enum SubjectKey {
    /// The subject identifier alone. One identifier under two studies is a collision and is
    /// refused, unless it is declared to be one person.
    Subject {
        /// The identifiers that are one person in several studies, whose rows are one subject.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        shared_across_studies: Vec<String>,
    },
    /// The study identifier, the separator and the subject identifier, for sources whose subject
    /// identifiers repeat between studies.
    StudyAndSubject {
        /// Nonempty text between the two. Two pairs that join to one text are refused.
        separator: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case", deny_unknown_fields)]
pub enum TimeDeclaration {
    /// A numeric elapsed time from first exposure (`AFRLT`). A time since the previous dose
    /// (`APRLT`, `NPRLT`) is refused by name: it is not cumulative.
    Elapsed {
        /// The elapsed-time column.
        column: String,
        /// What time zero is (`first_exposure`), written into the bound document's timeline.
        origin: TimelineOrigin,
        /// The nominal time in the same frame (`NFRLT`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nominal: Option<NominalTime>,
    },
    /// A complete local timestamp (`ADTM` as text), made elapsed time from each subject's origin
    /// reading by the generic calendar binding.
    Timestamp {
        /// The timestamp column. A partial date is refused, never completed.
        column: String,
        /// The format, zone, fold rule and origin column.
        calendar: CalendarBinding,
        /// What the origin reading is.
        origin: TimelineOrigin,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NominalTime {
    /// The nominal elapsed-time column, in the event time's unit and frame.
    pub column: String,
    /// The rows it is bound on. A dose row with additional doses cannot carry one: the
    /// additional doses' nominal times are not stated.
    pub rows: NominalTimeRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NominalTimeRows {
    All,
    Observations,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventDeclaration {
    /// The event identifier column (`EVID`).
    pub column: String,
    /// Source code to event class. A code that is not listed is refused.
    pub codes: BTreeMap<String, AdppkEventClass>,
}

/// The event classes this revision reads. `EVID = 2` and every other event have none.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AdppkEventClass {
    Observation,
    Dose,
    /// A reset of every compartment (`EVID = 3`, issue #495): no value and no dose field.
    Reset,
    /// A reset and then a dose from one row (`EVID = 4`, issue #495): the row's dose fields are
    /// read as a dose row's, and the bound row gives two records, the reset ordered first.
    ResetThenDose,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventOrder {
    /// No order is stated: a dose and an observation of one subject at one time are refused.
    None,
    /// An integer column of the source, lower first.
    Column { column: String },
    /// One declared sequence of event kinds, the same at every time. The bound order is
    /// `10000 p + 100 e + k`: `p` the kind's place in the sequence, `e` the analyte's place in
    /// `analytes.sequence` (0 without one, and for a dose), `k` the place among ties.
    Sequence {
        /// Every kind the source holds, first to last.
        sequence: Vec<OrderedKind>,
        /// What two records of one kind (and analyte) at one time are.
        ties: TieRule,
    },
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum OrderedKind {
    Observation,
    /// A dose with no rate or duration.
    Dose,
    /// A dose given over a duration.
    Infusion,
    /// A reset, or a reset followed by a dose (issue #495); the dose takes the order right after
    /// its reset's.
    Reset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TieRule {
    /// They are ambiguous and refused.
    Refuse,
    /// They are kept, in the order of the record sequence column.
    RecordSequence,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnalyteDeclaration {
    /// The analyte column (`DVID`, `PARAMCD`), read on observation rows only.
    pub column: String,
    /// Source code to model endpoint. A code that is not listed is refused on an observation row.
    pub endpoints: BTreeMap<String, SemanticId>,
    /// The endpoints in the order their simultaneous records take under a declared event
    /// sequence. Required there when several endpoints are mapped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sequence: Vec<SemanticId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObservationDeclaration {
    /// The column the observed value is read from (`DV` or `AVAL`).
    pub value: String,
    /// The other of `DV` and `AVAL`, required where the source holds both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy: Option<ValueCopy>,
    /// Whether a value below zero is a measurement. A sentinel such as `-99` is otherwise
    /// refused until it is declared a missing token.
    pub negative_values: NegativeValues,
    /// Texts of the value column that carry no value on a dose row (`0`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_row_placeholders: Vec<String>,
    /// The missing-value flag column (`MDV`); `true_values` mark a missing value.
    pub missing_flag: FlagColumn,
    /// The below-limit flags and limit (`BLQFL`, `BLQFN`, `ALLOQ`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub below_limit: Option<QuantificationRule>,
    /// The above-limit flags and limit (`ALQFL`, `ALQFN`, `AULOQ`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub above_limit: Option<QuantificationRule>,
    /// The exclusion flag and reason (`EXCLF`, `EXCLFCOM`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclusion: Option<ExclusionRule>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NegativeValues {
    Refuse,
    Measured,
}

/// The second copy of the observed value and what counts as equal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValueCopy {
    /// The column held to the value column on every row.
    pub column: String,
    /// The largest relative difference still equal; `0` for the same number.
    pub relative_tolerance: f64,
}

/// One flag column and its codes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlagColumn {
    pub column: String,
    /// The codes that raise and lower the flag. A code that is neither is refused.
    pub codes: BooleanStateMapping,
}

/// How a quantification flag is read. Only a declared rule makes a flagged record censored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuantificationRule {
    /// The flag's columns, the character one and its numeric partner. They must agree on every row.
    pub flags: Vec<FlagColumn>,
    /// The limit column of that side.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<String>,
    /// What a raised flag does.
    pub on_flag: OnQuantificationFlag,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum OnQuantificationFlag {
    /// A raised flag is refused.
    Refuse,
    /// The record is censored at its limit, on the flag's side. The value is never replaced.
    Censor {
        /// Whether the missing-value flag may be raised too, as in the guide's Appendix A
        /// example. The record is then censored, not missing, and the normalization is counted.
        missing_flag: RaisedMissingFlag,
        /// What the source writes in the value column of a flagged row. Absent, a number
        /// beside the flag is refused.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        placeholder: Option<ValuePlaceholder>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RaisedMissingFlag {
    Refuse,
    Accept,
}

/// What stands for "not quantified" in the value column of a flagged row; it is dropped, never
/// scored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ValuePlaceholder {
    /// These cell texts.
    Tokens { tokens: Vec<String> },
    /// The row's own limit.
    Limit,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExclusionRule {
    pub flag: FlagColumn,
    /// The reason column (`EXCLFCOM`), filled exactly where the flag is raised.
    pub reason: String,
    /// What a record that is both excluded and flagged below or above a limit is.
    pub quantification_overlap: ExclusionOverlap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionOverlap {
    Refuse,
    /// It is excluded; its flags and limit stay in the report.
    Exclude,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DosingDeclaration {
    /// The amount received (`AMT`). A nominal, daily or weight-normalized dose (`DOSEA`, `DOSEP`,
    /// `DOSETDD`) is refused by name.
    pub amount: String,
    /// What a dose field filled on an observation row is. The guide says `AMT` is populated on
    /// dosing records only, and its Appendix A example repeats it on every record.
    pub on_observation_rows: DoseFieldsOnObservationRows,
    /// Where the length of an infusion is read. Required where the source has `RATE` or `DOSEDUR`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infusion: Option<InfusionDeclaration>,
    /// The route of each dose.
    pub route: RouteDeclaration,
    /// Additional doses (`ADDL`, `II`), bound as explicit doses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional: Option<AdditionalDoses>,
    /// Steady-state dose rows (`SS`, `II`; issue #495). Absent, an `SS` column is one of
    /// `inactive_columns` and a steady-state code is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<SteadyStateDoses>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoseFieldsOnObservationRows {
    /// A nonzero dose field on an observation row is refused.
    Refuse,
    /// It repeats a dose given on its own row. It is dropped from the bound row and counted, and
    /// is never a dose. An amount no dose row of the subject gives is refused.
    Annotation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case", deny_unknown_fields)]
pub enum InfusionDeclaration {
    /// The duration column (`DOSEDUR`), with the rate as an optional check.
    Duration {
        column: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check: Option<ValueCopy>,
    },
    /// The rate column (`RATE`), with the duration as an optional check.
    Rate {
        column: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        check: Option<ValueCopy>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "from", rename_all = "snake_case", deny_unknown_fields)]
pub enum RouteDeclaration {
    /// A code column (`ROUTE`, `ROUTEN`, `CMT`), read on dose rows.
    Column {
        column: String,
        /// Source code to route. A code that is not listed is refused on a dose row.
        codes: BTreeMap<String, AdppkRoute>,
    },
    /// Every dose has this route.
    Every { route: AdppkRoute },
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum AdppkRoute {
    /// Intravenous, at once. A rate or duration beside it is refused.
    IntravenousBolus,
    /// Intravenous, over a duration the row must state.
    IntravenousInfusion,
    /// Intravenous: an infusion where the row states a rate or duration, else a bolus.
    Intravenous,
    /// Into an absorption site, at once.
    Extravascular,
    /// Into an absorption site over a duration the row must state.
    ExtravascularInfusion,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdditionalDoses {
    /// The number of further doses (`ADDL`).
    pub count: String,
    /// The interval between them (`II`), in the event time's unit.
    pub interval: String,
}

/// How the steady-state column is read, as the generic binding reads one
/// ([`crate::dataset_codes::SteadyStateBinding`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateDoses {
    /// The steady-state code (`SS`).
    pub column: String,
    /// The interval of the regimen (`II`), in the event time's unit; `additional.interval` where
    /// both are declared.
    pub interval: String,
    /// Source code to its reading. A code that is not listed is refused on a dose row.
    pub codes: std::collections::BTreeMap<String, crate::dataset_codes::SteadyStateCode>,
    /// See [`crate::dataset_codes::SteadyStateBinding::history`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history: Option<mantra_types::steady_state::SteadyStateHistory>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdppkUnits {
    /// The unit of the elapsed times, the infusion duration and the dosing interval.
    pub time: UnitDeclaration,
    /// The unit of the amount received.
    pub amount: UnitDeclaration,
    /// The unit of the infusion rate, required where a rate is read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<UnitDeclaration>,
    /// The unit of the observed value and the limits.
    pub observation: ObservationUnits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitDeclaration {
    pub conversion: MultiplicativeUnitConversion,
    pub stated: UnitStatement,
}

/// Where a unit was stated. A CSV carries no labels, so a unit is read from a column of the source
/// or from a named metadata document, never assumed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case", deny_unknown_fields)]
pub enum UnitStatement {
    /// A unit column (`RLTU`). Every row the quantity is read on must carry one of `codes`.
    Column {
        column: String,
        /// The texts that spell `conversion.source_unit`.
        codes: Vec<String>,
    },
    /// A document of `source.metadata`, by id.
    Metadata { reference: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "by", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationUnits {
    /// One unit for every observation, from a metadata document.
    Metadata {
        reference: String,
        conversion: MultiplicativeUnitConversion,
    },
    /// One unit per endpoint, from a metadata document.
    Endpoint {
        reference: String,
        conversions: BTreeMap<SemanticId, MultiplicativeUnitConversion>,
    },
    /// The unit column (`AVALU`), a conversion per code.
    Column {
        column: String,
        conversions: BTreeMap<String, MultiplicativeUnitConversion>,
    },
}

/// The generic binding's own column declarations. Their cells are passed through as written, so
/// missing codes are declared on each.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdppkCovariates {
    /// One value per subject (`WTBL`, `SEX`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invariant: Vec<CovariateColumnBinding>,
    /// Values that change over a subject's record (`WT`, `OCC`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<SeriesColumnBinding>,
    /// Covariates measured with error.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measured: Vec<MeasurementColumnBinding>,
    /// Attributes of a dose (`FORM`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dose_tags: Vec<DoseTagColumnBinding>,
    /// Numbers an observation carries beside its value.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_values: Vec<RecordValueColumnBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CodePair {
    pub character: String,
    pub numeric: String,
    /// Where one code has one partner.
    pub scope: PairScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PairScope {
    Dataset,
    Study,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InactiveColumn {
    pub column: String,
    /// The codes that mean the column does nothing on its row (`0`, `.`, blank).
    pub inactive_codes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RetainedColumn {
    pub column: String,
    /// What a partial ISO 8601 date in the column does. Absent, it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_dates: Option<PartialDates>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PartialDates {
    Refuse,
    /// It is kept as text, and no time is made from it.
    Retain,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImputationFlag {
    pub column: String,
    /// The source column whose value the flag is about.
    pub applies_to: String,
    /// The codes that say imputed and not imputed.
    pub codes: BooleanStateMapping,
}

impl AdppkImportRequest {
    /// The state table's policy, as the request declares it.
    pub fn state_policy(&self) -> StatePolicy {
        let flag = |rule: &Option<QuantificationRule>| match rule.as_ref().map(|r| &r.on_flag) {
            None | Some(OnQuantificationFlag::Refuse) => FlagPolicy::Refuse,
            Some(OnQuantificationFlag::Censor {
                missing_flag: RaisedMissingFlag::Refuse,
                ..
            }) => FlagPolicy::Censor,
            Some(OnQuantificationFlag::Censor {
                missing_flag: RaisedMissingFlag::Accept,
                ..
            }) => FlagPolicy::CensorOverMissingFlag,
        };
        StatePolicy {
            below: flag(&self.observations.below_limit),
            above: flag(&self.observations.above_limit),
            exclude_quantification_overlap: self
                .observations
                .exclusion
                .as_ref()
                .is_some_and(|rule| rule.quantification_overlap == ExclusionOverlap::Exclude),
        }
    }
}
