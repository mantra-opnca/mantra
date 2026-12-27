//! `mantra.mmf-assessment/v1alpha1`: the evidence supplied against a pinned plan, what people
//! assert about it, and the result `mantra mmf check` writes into it. The author writes everything
//! but `result`; one a document already carries is replaced by a fresh reading, never trusted.

use crate::plan::EvidenceClass;
use crate::request::{
    date, nonempty, party, plain_id, sha256_hex, unique, DataRole, Party, UseScope,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MMF_ASSESSMENT_SCHEMA: &str = "mantra.mmf-assessment/v1alpha1";

/// Where a piece of evidence is. A relative path is read beside the assessment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvidenceSource {
    /// A run bundle, verified before it is read.
    RunBundle { path: String },
    /// An attempt of the project given with `--project`, by its id. A ref is refused: a name can
    /// move, and a record pins what it read.
    ProjectAttempt { attempt_id: String },
    /// A JSON report outside a bundle.
    Document { path: String },
    /// An external reference with no payload here. It is listed, and it meets nothing.
    Reference {
        citation: String,
        supplied_by: Party,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SuppliedEvidence {
    /// The planned evidence it answers.
    pub evidence: String,
    pub source: EvidenceSource,
}

/// The canonical event document of a data view the request pins, where no supplied run holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SuppliedDataset {
    pub data: String,
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    Script,
    DataDictionary,
    SourceData,
    Protocol,
    Figure,
    Reference,
    Other,
}

impl FileRole {
    pub fn words(self) -> &'static str {
        match self {
            Self::Script => "script",
            Self::DataDictionary => "data dictionary",
            Self::SourceData => "source data",
            Self::Protocol => "protocol",
            Self::Figure => "figure or table",
            Self::Reference => "reference",
            Self::Other => "other",
        }
    }
}

/// A file that travels with the packet and decides no criterion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportingFile {
    pub id: String,
    pub path: String,
    pub role: FileRole,
    pub description: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Met,
    NotMet,
    Indeterminate,
}

/// A person's statement. It is shown as theirs and is never inferred from an artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HumanAssertion {
    pub id: String,
    pub by: Party,
    pub date: String,
    pub text: String,
    /// The criterion it speaks to, where it speaks to one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion: Option<String>,
    /// The person's decision of a `human_judgement` criterion; refused for any other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<Verdict>,
}

/// Another use somebody would make of the model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateUse {
    pub id: String,
    pub statement: String,
    pub scope: UseScope,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WithheldItem {
    /// Every file of a piece of evidence.
    Evidence {
        id: String,
    },
    /// A dataset, wherever its exact bytes appear in the packet.
    Data {
        id: String,
    },
    SupportingFile {
        id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Withholding {
    pub item: WithheldItem,
    pub reason: String,
}

/// A signature on exact claims: `claims_sha256` is the digest the signer read in the result. One
/// over other claims is reported as stale and signs nothing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SignOff {
    pub by: Party,
    pub date: String,
    pub statement: String,
    pub claims_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinnedFile {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "MANTRA Model Master File assessment")]
pub struct MmfAssessment {
    /// Always `mantra.mmf-assessment/v1alpha1`.
    pub schema_version: String,
    pub assessment_id: String,
    /// `YYYY-MM-DD`, declared. The packet prints this date and reads no clock.
    pub assessed_on: String,
    /// The SHA-256 of the evidence plan's bytes.
    pub plan_sha256: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<SuppliedEvidence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub datasets: Vec<SuppliedDataset>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supporting_files: Vec<SupportingFile>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assertions: Vec<HumanAssertion>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidate_uses: Vec<CandidateUse>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub withheld: Vec<Withholding>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sign_offs: Vec<SignOff>,
    /// The plan a revised plan supersedes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_plan: Option<PinnedFile>,
    /// An earlier completed assessment, to name the claims that no longer stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<PinnedFile>,
    /// Written by `mantra mmf check` and `build`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<AssessmentResult>,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Met,
    NotMet,
    /// Evidence is there and does not decide.
    Indeterminate,
    /// The planned evidence is not there.
    NotRun,
}

impl Outcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Met => "met",
            Self::NotMet => "not_met",
            Self::Indeterminate => "indeterminate",
            Self::NotRun => "not_run",
        }
    }
}

/// Something an artifact says, or does not say, that a criterion must reckon with.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum FindingCode {
    EvidenceNotSupplied,
    ReferenceWithoutPayload,
    PayloadUnavailable,
    WrongEvidenceClass,
    OtherModel,
    OtherDataCut,
    OtherObjective,
    OtherEngineVersion,
    UpstreamNotInLedger,
    MeasureUnavailable,
    NoHumanAssertion,
    RunFailed,
    RunPartial,
    FitNotConverged,
    FailedSubjects,
    RecordsExcluded,
    ModeSearchStoppedShort,
    ConditionalHessianFlagged,
    BoundaryDiagnostic,
    UncertaintyUnqualified,
    UncertaintyUnavailable,
    FailedSimulationTasks,
    UndefinedCheckCells,
    TooFewUnits,
    ProvenanceNotRecorded,
    MadeBeforePlan,
    SeenBeforeRevision,
}

impl FindingCode {
    pub fn name(self) -> &'static str {
        match self {
            Self::EvidenceNotSupplied => "evidence_not_supplied",
            Self::ReferenceWithoutPayload => "reference_without_payload",
            Self::PayloadUnavailable => "payload_unavailable",
            Self::WrongEvidenceClass => "wrong_evidence_class",
            Self::OtherModel => "other_model",
            Self::OtherDataCut => "other_data_cut",
            Self::OtherObjective => "other_objective",
            Self::OtherEngineVersion => "other_engine_version",
            Self::UpstreamNotInLedger => "upstream_not_in_ledger",
            Self::MeasureUnavailable => "measure_unavailable",
            Self::NoHumanAssertion => "no_human_assertion",
            Self::RunFailed => "run_failed",
            Self::RunPartial => "run_partial",
            Self::FitNotConverged => "fit_not_converged",
            Self::FailedSubjects => "failed_subjects",
            Self::RecordsExcluded => "records_excluded",
            Self::ModeSearchStoppedShort => "mode_search_stopped_short",
            Self::ConditionalHessianFlagged => "conditional_hessian_flagged",
            Self::BoundaryDiagnostic => "boundary_diagnostic",
            Self::UncertaintyUnqualified => "uncertainty_unqualified",
            Self::UncertaintyUnavailable => "uncertainty_unavailable",
            Self::FailedSimulationTasks => "failed_simulation_tasks",
            Self::UndefinedCheckCells => "undefined_check_cells",
            Self::TooFewUnits => "too_few_units",
            Self::ProvenanceNotRecorded => "provenance_not_recorded",
            Self::MadeBeforePlan => "made_before_plan",
            Self::SeenBeforeRevision => "seen_before_revision",
        }
    }

    /// Whether a plan may accept it in advance. What says that the evidence is absent, or is about
    /// something else, never can be.
    pub fn acceptable(self) -> bool {
        match self {
            Self::EvidenceNotSupplied
            | Self::ReferenceWithoutPayload
            | Self::PayloadUnavailable
            | Self::WrongEvidenceClass
            | Self::OtherModel
            | Self::OtherDataCut
            | Self::OtherObjective
            | Self::OtherEngineVersion
            | Self::UpstreamNotInLedger
            | Self::MeasureUnavailable
            | Self::NoHumanAssertion
            | Self::RunFailed
            | Self::TooFewUnits => false,
            Self::RunPartial
            | Self::FitNotConverged
            | Self::FailedSubjects
            | Self::RecordsExcluded
            | Self::ModeSearchStoppedShort
            | Self::ConditionalHessianFlagged
            | Self::BoundaryDiagnostic
            | Self::UncertaintyUnqualified
            | Self::UncertaintyUnavailable
            | Self::FailedSimulationTasks
            | Self::UndefinedCheckCells
            | Self::ProvenanceNotRecorded
            | Self::MadeBeforePlan
            | Self::SeenBeforeRevision => true,
        }
    }
}

/// A count with what it is out of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CountOf {
    pub name: String,
    pub count: u64,
    pub of: u64,
}

/// A fitted parameter on its natural scale. The standard error is the fit's own report's, and is
/// worth what that report's qualification says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub parameter: String,
    pub value: f64,
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rse_percent: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    pub code: FindingCode,
    pub message: String,
}

/// A pinned item an artifact was made from: the hash the artifact records, and the id the request
/// pins it under, absent where the request pins no such thing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub recorded: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_as: Option<String>,
}

/// What one supplied artifact says of itself, read from its bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LedgerEntry {
    pub evidence: String,
    pub planned_class: EvidenceClass,
    /// Absent where nothing was supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<EvidenceSource>,
    /// The digest of the bundle's manifest or of the document: what the claim is pinned to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// What it is: a run of a command, or a document by its schema.
    pub artifact: String,
    /// A run's own id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub command: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// Operating system, architecture and toolchain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub platform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<Binding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Binding>,
    /// The objective by its declared name, with its quadrature, prior or penalty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_mode: Option<String>,
    /// Ledger evidence this artifact was computed from, found by digest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub made_from: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub counts: Vec<CountOf>,
    /// A fit's population parameters, as its result states them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub estimates: Vec<Estimate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<Finding>,
}

/// A pinned data view as its event document describes it. Record states are never merged.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataRecord {
    pub data: String,
    pub role: DataRole,
    pub sha256: String,
    /// False where no supplied file holds the document; the fields below are then absent.
    pub read: bool,
    /// The compiled records' fingerprint, which a predictive check names its events by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subjects: Option<u64>,
    /// Records by state: `dose`, `observed`, `censored`, `missing`, `excluded` and the rest.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub records: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support: Option<UseScope>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Observed {
    pub description: String,
    pub value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// How many units the value is over, where it is over any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriterionFinding {
    pub code: FindingCode,
    pub message: String,
    /// The plan's reason for accepting it; absent, it stops the criterion from being met.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_because: Option<String>,
}

/// What a claim rests on, by digest. A later assessment compares these.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Basis {
    pub criterion: String,
    pub engine_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    /// Absent for software verification, which is about no model, data or use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<ProductBasis>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProductBasis {
    pub models: String,
    pub data: String,
    pub objective: String,
    pub context_of_use: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriterionResult {
    pub criterion: String,
    pub class: EvidenceClass,
    pub evidence: String,
    pub outcome: Outcome,
    /// The rule as it was applied, in words.
    pub rule: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<Observed>,
    /// Why the outcome is what it is.
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<CriterionFinding>,
    /// The assertion that decided it, for a rule a person decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_by_assertion: Option<String>,
    pub basis: Basis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    Within,
    Outside,
    /// One side does not say, or says it in another unit.
    Undetermined,
}

impl Fit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Within => "within",
            Self::Outside => "outside",
            Self::Undetermined => "undetermined",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DimensionResult {
    pub dimension: String,
    pub fit: Fit,
    pub message: String,
}

/// Whether the packet speaks to a candidate use at all. Never that the use is validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UseStanding {
    /// Every dimension is within the declared context; the criteria's outcomes are what it has.
    WithinDeclaredContext,
    /// The packet does not support this use, whatever its criteria's outcomes.
    UnsupportedOutsideContext,
    Undetermined,
}

impl UseStanding {
    pub fn words(self) -> &'static str {
        match self {
            Self::WithinDeclaredContext => "within the declared context",
            Self::UnsupportedOutsideContext => "unsupported: outside the declared context",
            Self::Undetermined => "undetermined: a dimension is not declared",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ApplicabilityResult {
    pub candidate_use: String,
    pub standing: UseStanding,
    pub dimensions: Vec<DimensionResult>,
    pub message: String,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ChangedInput {
    CriterionRemoved,
    Criterion,
    ModelRevision,
    DataCut,
    Objective,
    EngineVersion,
    ContextOfUse,
    Evidence,
}

impl ChangedInput {
    pub fn words(self) -> &'static str {
        match self {
            Self::CriterionRemoved => "criterion removed",
            Self::Criterion => "criterion or threshold",
            Self::ModelRevision => "model revision",
            Self::DataCut => "data cut",
            Self::Objective => "objective",
            Self::EngineVersion => "engine version",
            Self::ContextOfUse => "context of use",
            Self::Evidence => "evidence",
        }
    }
}

/// A claim of the previous assessment that no longer stands, and what moved under it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InvalidatedClaim {
    pub criterion: String,
    pub previous_outcome: Outcome,
    pub changed: Vec<ChangedInput>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgainstPrevious {
    pub assessment_sha256: String,
    pub invalidated: Vec<InvalidatedClaim>,
    /// Claims whose every input is the same.
    pub unchanged: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SignOffStatus {
    pub by: String,
    /// Whether it signs these claims. False, it signed others and does not count.
    pub current: bool,
}

/// Something the packet leaves open.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Gap {
    pub about: String,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutcomeCounts {
    pub criteria: u64,
    pub met: u64,
    pub not_met: u64,
    pub indeterminate: u64,
    pub not_run: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssessmentResult {
    /// The engine version that read the evidence.
    pub assessed_with: String,
    pub request_sha256: String,
    pub plan_sha256: String,
    /// The digest of the claims, the ledger, the data and the applicability: what a sign-off signs.
    pub claims_sha256: String,
    pub counts: OutcomeCounts,
    pub criteria: Vec<CriterionResult>,
    pub ledger: Vec<LedgerEntry>,
    pub data: Vec<DataRecord>,
    /// The declared context against what the data held.
    pub context_support: Vec<DimensionResult>,
    pub applicability: Vec<ApplicabilityResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub against_previous: Option<AgainstPrevious>,
    pub sign_offs: Vec<SignOffStatus>,
    pub gaps: Vec<Gap>,
}

impl OutcomeCounts {
    pub(crate) fn add(&mut self, outcome: Outcome) {
        self.criteria += 1;
        match outcome {
            Outcome::Met => self.met += 1,
            Outcome::NotMet => self.not_met += 1,
            Outcome::Indeterminate => self.indeterminate += 1,
            Outcome::NotRun => self.not_run += 1,
        }
    }
}

impl MmfAssessment {
    /// The assessment's own checks, with no plan and no evidence.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MMF_ASSESSMENT_SCHEMA {
            return Err(format!(
                "schema version `{}` is not {MMF_ASSESSMENT_SCHEMA}",
                self.schema_version
            ));
        }
        plain_id("the assessment id", &self.assessment_id)?;
        date("assessed_on", &self.assessed_on)?;
        sha256_hex("plan_sha256", &self.plan_sha256)?;
        unique(
            "evidence",
            self.evidence.iter().map(|e| e.evidence.as_str()),
        )?;
        for supplied in &self.evidence {
            if let EvidenceSource::Reference {
                citation,
                supplied_by,
            } = &supplied.source
            {
                nonempty("a reference's citation", citation)?;
                party("a reference's supplier", supplied_by)?;
            }
        }
        unique("dataset", self.datasets.iter().map(|d| d.data.as_str()))?;
        unique(
            "supporting file",
            self.supporting_files.iter().map(|f| f.id.as_str()),
        )?;
        for file in &self.supporting_files {
            plain_id("supporting file", &file.id)?;
            nonempty("a supporting file's description", &file.description)?;
        }
        unique("assertion", self.assertions.iter().map(|a| a.id.as_str()))?;
        for assertion in &self.assertions {
            plain_id("assertion", &assertion.id)?;
            party("an assertion's author", &assertion.by)?;
            date("an assertion's date", &assertion.date)?;
            nonempty("an assertion's text", &assertion.text)?;
            if assertion.verdict.is_some() && assertion.criterion.is_none() {
                return Err(format!(
                    "assertion `{}` gives a verdict on no criterion",
                    assertion.id
                ));
            }
        }
        unique(
            "candidate use",
            self.candidate_uses.iter().map(|u| u.id.as_str()),
        )?;
        for candidate in &self.candidate_uses {
            plain_id("candidate use", &candidate.id)?;
            nonempty("a candidate use's statement", &candidate.statement)?;
            candidate
                .scope
                .validate(&format!("candidate use `{}`", candidate.id))?;
        }
        let mut items = BTreeSet::new();
        for withholding in &self.withheld {
            nonempty("a withholding's reason", &withholding.reason)?;
            if !items.insert(format!("{:?}", withholding.item)) {
                return Err("an item is withheld twice".into());
            }
        }
        for sign_off in &self.sign_offs {
            party("a sign-off's author", &sign_off.by)?;
            date("a sign-off's date", &sign_off.date)?;
            nonempty("a sign-off's statement", &sign_off.statement)?;
            sha256_hex("a sign-off's claims_sha256", &sign_off.claims_sha256)?;
        }
        for file in self.superseded_plan.iter().chain(&self.previous) {
            sha256_hex(&format!("`{}`", file.path), &file.sha256)?;
        }
        Ok(())
    }
}
