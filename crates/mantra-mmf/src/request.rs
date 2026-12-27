//! `mantra.mmf-request/v1alpha1`: what the packet is about. The question, the context of use and
//! the exact model, data, objective and engine under assessment, as the holder declares them.

use mantra_types::DoseAdministration;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MMF_REQUEST_SCHEMA: &str = "mantra.mmf-request/v1alpha1";

/// The modeling approach a packet covers. Only `population_pk_nlme` is built; the others are named
/// so that a request for one is refused by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    PopulationPkNlme,
    /// Not built: the QSP context-of-use report moved to issue #328 from #329.
    QspContextOfUse,
    /// Not built.
    PhysiologicallyBasedPk,
    /// Not built.
    ComputationalFluidDynamics,
    /// Not built: a claim about a whole modeling platform.
    ModelingPlatform,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Self::PopulationPkNlme => "population_pk_nlme",
            Self::QspContextOfUse => "qsp_context_of_use",
            Self::PhysiologicallyBasedPk => "physiologically_based_pk",
            Self::ComputationalFluidDynamics => "computational_fluid_dynamics",
            Self::ModelingPlatform => "modeling_platform",
        }
    }

    pub fn supported(self) -> bool {
        match self {
            Self::PopulationPkNlme => true,
            Self::QspContextOfUse
            | Self::PhysiologicallyBasedPk
            | Self::ComputationalFluidDynamics
            | Self::ModelingPlatform => false,
        }
    }
}

/// What the file would describe. A framework or a method is not any fitted model, and a claim
/// about one says nothing of a product until that product is assessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MmfType {
    ProductModel,
    Framework,
    Method,
}

impl MmfType {
    pub fn words(self) -> &'static str {
        match self {
            Self::ProductModel => "product model",
            Self::Framework => "reusable framework",
            Self::Method => "reusable method",
        }
    }
}

/// A person or organization, as supplied. Never inferred.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Party {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// A closed interval in a stated unit. Units are compared as written and never converted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CovariateRange {
    /// The covariate's id in the event document.
    pub covariate: String,
    pub range: Interval,
}

/// The dimensions a use is compared on. A dimension left out is not declared, which is reported as
/// a gap and never read as unlimited.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UseScope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub formulations: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routes: Vec<DoseAdministration>,
    /// The amounts of single administrations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_amount: Option<Interval>,
    /// Endpoint ids of the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub endpoints: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub covariates: Vec<CovariateRange>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextOfUse {
    pub id: String,
    pub statement: String,
    pub scope: UseScope,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Low,
    Medium,
    High,
}

impl Level {
    pub fn word(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// A judgement the holder makes and explains. It is recorded, never computed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rating {
    pub level: Level,
    pub rationale: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// The revision the packet is about.
    Assessed,
    /// Another structure, start or assumption fitted to see how much the answer moves.
    SensitivityAlternative,
    /// The model simulated data were drawn from, for a recovery study.
    SimulationTruth,
}

/// A model revision by its canonical scientific hash (`mantra inspect-model`, a bundle's
/// `model.semantic_hash`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinnedModel {
    pub id: String,
    pub role: ModelRole,
    pub semantic_hash: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DataRole {
    /// The data the model was developed on.
    Development,
    /// Data no development step read.
    ExternalValidation,
    /// Data drawn from a declared model.
    Simulated,
}

impl DataRole {
    pub fn word(self) -> &'static str {
        match self {
            Self::Development => "development",
            Self::ExternalValidation => "external validation",
            Self::Simulated => "simulated",
        }
    }
}

/// A data view by the SHA-256 of its canonical event document's bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PinnedData {
    pub id: String,
    pub role: DataRole,
    pub sha256: String,
    /// Where the data came from, as the holder states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// What is under assessment. Evidence made under another model, data cut, objective or engine
/// version is not evidence about this subject.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssessedSubject {
    pub models: Vec<PinnedModel>,
    pub data: Vec<PinnedData>,
    /// The objective by the name a fit reports it under, such as `LaplaceContinuous`.
    pub objective: String,
    pub engine_version: String,
}

/// Regulatory feedback, an authorization or another holder-controlled document, as supplied and
/// attributed. MANTRA never writes one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CitedMaterial {
    pub id: String,
    pub citation: String,
    pub supplied_by: Party,
    pub date: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// The steps that stay with the holder and the regulatory team.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum HolderOperation {
    LetterOfIntent,
    DmfNumber,
    LetterOfAuthorization,
    ConfidentialityChoices,
    ModulePlacement,
    FileFormats,
    EctdAssemblyAndValidation,
    Submission,
}

impl HolderOperation {
    pub const ALL: [Self; 8] = [
        Self::LetterOfIntent,
        Self::DmfNumber,
        Self::LetterOfAuthorization,
        Self::ConfidentialityChoices,
        Self::ModulePlacement,
        Self::FileFormats,
        Self::EctdAssemblyAndValidation,
        Self::Submission,
    ];

    pub fn words(self) -> &'static str {
        match self {
            Self::LetterOfIntent => "letter of intent",
            Self::DmfNumber => "DMF number",
            Self::LetterOfAuthorization => "letter of authorization",
            Self::ConfidentialityChoices => "confidentiality choices",
            Self::ModulePlacement => "eCTD module placement",
            Self::FileFormats => "submission file formats",
            Self::EctdAssemblyAndValidation => "eCTD assembly and validation",
            Self::Submission => "submission",
        }
    }
}

/// What the holder says of one of those steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HolderStatement {
    pub operation: HolderOperation,
    pub statement: String,
    pub supplied_by: Party,
    pub date: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "MANTRA Model Master File request")]
pub struct MmfRequest {
    /// Always `mantra.mmf-request/v1alpha1`.
    pub schema_version: String,
    pub request_id: String,
    pub title: String,
    pub profile: Profile,
    pub mmf_type: MmfType,
    /// The holder, as supplied. Left out, it is listed as unresolved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holder: Option<Party>,
    /// The question of interest.
    pub question: String,
    pub intended_decision: String,
    pub scientific_rationale: String,
    pub context_of_use: ContextOfUse,
    /// How much the model's answer weighs in the decision.
    pub model_influence: Rating,
    /// What follows from a wrong decision.
    pub decision_consequence: Rating,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limitations: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusions: Vec<String>,
    pub subject: AssessedSubject,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cited_material: Vec<CitedMaterial>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub holder_statements: Vec<HolderStatement>,
}

pub(crate) fn nonempty(what: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{what} is empty"));
    }
    Ok(())
}

/// An id used as a directory name in the export and as an anchor in the report.
pub(crate) fn plain_id(what: &str, id: &str) -> Result<(), String> {
    let plain = !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    if plain {
        Ok(())
    } else {
        Err(format!(
            "{what} `{id}` is not made of ASCII letters, digits, `-` and `_`"
        ))
    }
}

pub(crate) fn unique<'a>(what: &str, ids: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(format!("{what} `{id}` is declared twice"));
        }
    }
    Ok(())
}

pub(crate) fn sha256_hex(what: &str, hex: &str) -> Result<(), String> {
    mantra_project::Digest::sha256(hex, 0)
        .validate()
        .map_err(|why| format!("{what}: {why}"))
}

/// A calendar date, `YYYY-MM-DD`, which sorts as text.
pub(crate) fn date(what: &str, value: &str) -> Result<(), String> {
    let bytes = value.as_bytes();
    let digits = |range: std::ops::Range<usize>| {
        bytes
            .get(range)
            .filter(|part| part.iter().all(u8::is_ascii_digit))
            .and_then(|part| std::str::from_utf8(part).ok())
            .and_then(|part| part.parse::<u32>().ok())
    };
    let days = |year: u32, month: u32| match month {
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        _ => 31,
    };
    let valid = bytes.len() == 10
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && matches!((digits(0..4), digits(5..7), digits(8..10)),
            (Some(year), Some(month), Some(day))
                if (1..=12).contains(&month) && (1..=days(year, month)).contains(&day));
    if valid {
        Ok(())
    } else {
        Err(format!("{what} `{value}` is not a YYYY-MM-DD date"))
    }
}

pub(crate) fn party(what: &str, party: &Party) -> Result<(), String> {
    nonempty(&format!("{what}'s name"), &party.name)
}

impl Interval {
    pub(crate) fn validate(&self, what: &str) -> Result<(), String> {
        nonempty(&format!("{what}'s unit"), &self.unit)?;
        if !(self.lower.is_finite() && self.upper.is_finite() && self.lower <= self.upper) {
            return Err(format!(
                "{what} is not a finite interval: {} to {}",
                self.lower, self.upper
            ));
        }
        Ok(())
    }
}

impl UseScope {
    pub(crate) fn validate(&self, what: &str) -> Result<(), String> {
        for (field, value) in [("population", &self.population), ("product", &self.product)] {
            if let Some(value) = value {
                nonempty(&format!("{what}'s {field}"), value)?;
            }
        }
        if let Some(dose) = &self.dose_amount {
            dose.validate(&format!("{what}'s dose amount"))?;
        }
        unique(
            &format!("{what}'s covariate"),
            self.covariates.iter().map(|c| c.covariate.as_str()),
        )?;
        for covariate in &self.covariates {
            covariate
                .range
                .validate(&format!("{what}'s range of `{}`", covariate.covariate))?;
        }
        Ok(())
    }
}

impl MmfRequest {
    /// The request's own checks. An unsupported profile is refused by its name.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != MMF_REQUEST_SCHEMA {
            return Err(format!(
                "schema version `{}` is not {MMF_REQUEST_SCHEMA}",
                self.schema_version
            ));
        }
        if !self.profile.supported() {
            return Err(format!(
                "profile `{}` is not built; the one supported profile is `{}`",
                self.profile.name(),
                Profile::PopulationPkNlme.name()
            ));
        }
        plain_id("the request id", &self.request_id)?;
        for (what, value) in [
            ("title", &self.title),
            ("question", &self.question),
            ("intended_decision", &self.intended_decision),
            ("scientific_rationale", &self.scientific_rationale),
            ("context_of_use.statement", &self.context_of_use.statement),
            ("model_influence.rationale", &self.model_influence.rationale),
            (
                "decision_consequence.rationale",
                &self.decision_consequence.rationale,
            ),
            ("subject.objective", &self.subject.objective),
            ("subject.engine_version", &self.subject.engine_version),
        ] {
            nonempty(what, value)?;
        }
        if let Some(holder) = &self.holder {
            party("the holder", holder)?;
        }
        plain_id("the context of use", &self.context_of_use.id)?;
        self.context_of_use.scope.validate("the context of use")?;
        let subject = &self.subject;
        unique("model", subject.models.iter().map(|m| m.id.as_str()))?;
        unique(
            "model hash",
            subject.models.iter().map(|m| m.semantic_hash.as_str()),
        )?;
        unique("data", subject.data.iter().map(|d| d.id.as_str()))?;
        // One dataset under two roles would let development data stand as external validation.
        unique(
            "data digest",
            subject.data.iter().map(|d| d.sha256.as_str()),
        )?;
        for model in &subject.models {
            plain_id("model", &model.id)?;
            sha256_hex(&format!("model `{}`", model.id), &model.semantic_hash)?;
        }
        for data in &subject.data {
            plain_id("data", &data.id)?;
            sha256_hex(&format!("data `{}`", data.id), &data.sha256)?;
        }
        let assessed = subject
            .models
            .iter()
            .filter(|m| m.role == ModelRole::Assessed)
            .count();
        match self.mmf_type {
            MmfType::ProductModel => {
                if assessed != 1 {
                    return Err(format!(
                        "a product model names exactly one model with role `assessed`, not {assessed}"
                    ));
                }
                if !subject.data.iter().any(|d| d.role == DataRole::Development) {
                    return Err("a product model names its development data".into());
                }
            }
            MmfType::Framework | MmfType::Method => {
                if assessed > 1 {
                    return Err("at most one model has the role `assessed`".into());
                }
            }
        }
        unique(
            "cited material",
            self.cited_material.iter().map(|m| m.id.as_str()),
        )?;
        for cited in &self.cited_material {
            nonempty(&format!("the citation of `{}`", cited.id), &cited.citation)?;
            party("a cited material's supplier", &cited.supplied_by)?;
            date("a cited material's date", &cited.date)?;
        }
        let mut stated = BTreeSet::new();
        for statement in &self.holder_statements {
            if !stated.insert(statement.operation) {
                return Err(format!(
                    "the {} is stated twice",
                    statement.operation.words()
                ));
            }
            nonempty("a holder statement", &statement.statement)?;
            party("a holder statement's supplier", &statement.supplied_by)?;
            date("a holder statement's date", &statement.date)?;
        }
        Ok(())
    }
}
