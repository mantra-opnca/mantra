//! The import report (`mantra.adppk-import-report/v1alpha1`): what every source row and column
//! became, linked by digest to the resolved profile, the normalized table, the binding report and
//! the bound events. A failed import has one too, with every refusal and no events.

use super::request::{MetadataReference, SourceStandard};
use super::rules::{AdppkNormalization, AdppkRule};
use super::state::ResolvedState;
use crate::{BindingReportStatus, DataBindingProfile};
use mantra_types::SemanticId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The account of one import, from source rows and columns to bound records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AdppkImportReport {
    pub schema_version: String,
    pub status: BindingReportStatus,
    /// The request's id.
    pub request: String,
    /// MANTRA's reading of the guide, never a version of the standard.
    pub profile_revision: u32,
    pub source_standard: Option<SourceStandard>,
    pub assessment: Assessment,
    pub digests: ImportDigests,
    pub source: SourceSummary,
    /// Every refusal found, empty for a successful import.
    pub refusals: Vec<Refusal>,
    /// The ordinary profile and the normalization the request expanded to. Absent where the
    /// request itself was refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved: Option<ResolvedImport>,
    /// Departures from the guide that change no record.
    pub observations: Vec<GuideObservation>,
    /// What each source column was used for, in source order.
    pub columns: Vec<ColumnDisposition>,
    /// The code pairs found one to one.
    pub code_pairs: Vec<CodePairAudit>,
    pub subjects: Vec<SubjectAudit>,
    /// Every source row, in order, whether or not the import succeeded.
    pub rows: Vec<RowAudit>,
    /// Every bound record, in the event document's order.
    pub records: Vec<RecordOrigin>,
    pub reconciliation: Reconciliation,
}

/// Three separate questions. A successful import answers the first two and never the third.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    /// Whether the source satisfies what this profile revision reads.
    pub supported_profile: CheckOutcome,
    /// Whether the resolved rows bound to a canonical event document.
    pub semantic_binding: CheckOutcome,
    /// Always `not_evaluated`: no ADaM conformance rule is run.
    pub adam_conformance: CheckOutcome,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckOutcome {
    Passed,
    Failed,
    /// An earlier failure left nothing to check.
    NotReached,
    NotEvaluated,
}

/// SHA-256 digests. `canonical` ones are of the value's canonical JSON (RFC 8785).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportDigests {
    /// The source file's bytes.
    pub source: String,
    /// The request, canonical; of its bytes where it could not be read.
    pub request: String,
    /// The resolved binding profile, canonical: the binding report's `profile_hash`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_profile: Option<String>,
    /// The normalization plan, canonical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization_plan: Option<String>,
    /// The normalized table's bytes: the binding report's `source_hash`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_table: Option<String>,
    /// The binding report, canonical.
    pub binding_report: String,
    /// The bound event document, canonical, source rows included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub events: Option<String>,
    /// The bound events' semantic fingerprint, as the binding report gives it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic_event_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_definitions: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceSummary {
    pub dataset: String,
    pub metadata: Vec<MetadataReference>,
    pub rows: usize,
    pub columns: usize,
}

/// One reason the source was not imported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    pub rule: AdppkRule,
    /// The source data row, from zero, as every binding report counts; absent for a refusal of the
    /// request or the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row: Option<usize>,
    /// The row's own sequence identifier, where one is declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_sequence: Option<String>,
    /// The source cells the rule read, by column.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cells: BTreeMap<String, String>,
    pub message: String,
    /// The guide section behind the rule, where there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedImport {
    /// The ordinary data-binding profile; `mantra bind-data` on the normalized table with it
    /// gives the same events.
    pub profile: DataBindingProfile,
    pub normalization: NormalizationPlan,
}

/// The deterministic step before binding. It is a function of the request alone, and row `k` of
/// the normalized table is row `k` of the source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalizationPlan {
    /// Always `same_row`: no row is added, dropped, moved or merged.
    pub row_map: RowMap,
    /// The normalized table's columns, in order.
    pub columns: Vec<NormalizedColumn>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowMap {
    SameRow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalizedColumn {
    pub name: String,
    /// The source columns its cells are made from.
    pub from: Vec<String>,
    pub how: String,
}

/// Something the guide says of these columns that the source does not hold, reported and not
/// refused because no record depends on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuideObservation {
    pub check: String,
    pub guide: String,
    /// How many rows or subjects depart from it.
    pub departures: usize,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ColumnDisposition {
    pub column: String,
    pub disposition: Disposition,
    /// What the request reads the column as.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub roles: Vec<String>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Disposition {
    /// Its cells reach the normalized table or decide a cell of it.
    Bound,
    /// Compared with another column, and carried no further.
    Checked,
    /// Every cell held a declared inactive code.
    Inactive,
    /// Declared provenance: kept in this report, read by nothing.
    Retained,
    /// Named by nothing. It stays in the source file alone.
    Unbound,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CodePairAudit {
    pub character: String,
    pub numeric: String,
    /// The study the mapping holds in, for a pair declared by study.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study: Option<String>,
    /// Character code to numeric code, over the rows where both are filled.
    pub mapping: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectAudit {
    /// The bound subject.
    pub subject: String,
    pub studies: Vec<String>,
    pub source_identifiers: Vec<String>,
    /// The numeric identifiers as written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub numeric_identifiers: Vec<String>,
    pub rows: usize,
}

/// One source row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RowAudit {
    pub row: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_sequence: Option<String>,
    pub study: String,
    pub source_subject: String,
    /// The bound subject.
    pub subject: String,
    /// The rule that decided the row; absent where the row was refused before the state table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<AdppkRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ResolvedState>,
    /// The analyte as the source writes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyte: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    /// The cells that decided the state, exactly as written: event code, value, flags, limits,
    /// exclusion and unit.
    pub source_cells: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normalizations: Vec<AdppkNormalization>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclusion_reason: Option<String>,
    /// Columns whose value on this row a declared flag says was imputed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imputed: Vec<String>,
    /// The declared retained columns' cells, as written.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub retained: BTreeMap<String, String>,
    /// The bound records this row gave, its additional doses and declared values included.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub canonical_indices: Vec<usize>,
}

/// Where one bound record came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecordOrigin {
    pub canonical_index: usize,
    /// The source row, also for an additional dose, whose own record has a row past the last.
    pub row: usize,
    /// The record's state, as the binding report counts it.
    pub state: String,
    pub origin: Origin,
    /// `1..=ADDL` for an additional dose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additional_dose: Option<usize>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The row's own dose or observation.
    Row,
    /// A further dose the row's additional-dose count states.
    AdditionalDose,
    /// A covariate value, series event or covariate measurement read from the row.
    DeclaredValue,
    /// The subject's state start or calendar origin, placed on the row.
    SubjectFrame,
}

/// The counts that must agree. An import whose counts do not is refused.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Reconciliation {
    pub source_rows: usize,
    /// Rows by resolved state, with `refused` for the rest.
    pub rows_by_state: BTreeMap<String, usize>,
    /// Rows by the rule that decided them.
    pub rows_by_rule: BTreeMap<String, usize>,
    pub canonical_records: usize,
    pub records_by_origin: BTreeMap<String, usize>,
    pub normalizations: BTreeMap<String, usize>,
    /// Every source row gave exactly one record of its own, and every record names one row.
    pub complete: bool,
}
