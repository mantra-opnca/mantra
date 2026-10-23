//! The certificate of a comparison between mantra's design information and an external design tool
//! (PopED, PFIM; issue #49). A certificate is written by the comparison study
//! (`validation/scripts/design_comparison_evidence.py`), never by mantra's own search: it states
//! what was compared and how the two parameterizations were matched, so a difference can be
//! localized rather than tuned away. The type exists so the certificate has a generated schema and a
//! checked shape.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DESIGN_COMPARISON_CERTIFICATE_SCHEMA: &str =
    "mantra.design-comparison-certificate/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignComparisonCertificate {
    pub schema_version: String,
    /// The comparison case (model, residual error, IIV structure).
    pub case: String,
    pub tool: ComparisonTool,
    pub model: ModelTranslation,
    /// The common point, coordinate by coordinate, in both parameterizations.
    pub point: Vec<ParameterCorrespondence>,
    /// `d tool parameter / d mantra coordinate` at the point (rows: the tool's parameters in its
    /// order; columns: mantra's operator coordinates in its order). The tool's FIM is compared with
    /// `J^-T G J^-1`, mantra's information `G` carried into the tool's parameterization.
    pub jacobian: ComparisonJacobian,
    /// The information each side computes, by name: never "the FIM".
    pub information: Vec<InformationCorrespondence>,
    pub design: ComparedDesign,
    /// The stages in their order: the FIM at a fixed design, the criterion, its gradient in the
    /// sampling times where the tool exposes one, the optimized designs.
    pub stages: Vec<ComparisonStage>,
    /// Why the tool was not run on this case, when a construct could not be translated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonTool {
    pub name: String,
    pub version: String,
    pub r_version: String,
    /// The adapter script and its SHA-256.
    pub adapter: String,
    pub adapter_sha256: String,
    /// The command line the study ran.
    pub invocation: Vec<String>,
    /// Every setting of the tool that shapes a number (derivative switches and steps, solver
    /// tolerances, objective type, optimizer).
    pub settings: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelTranslation {
    /// The mantra model package and its semantic hash.
    pub source: String,
    pub source_semantic_hash: String,
    /// The SHA-256 of the translation the adapter read (written from the package and request).
    pub translation_sha256: String,
    /// Every construct of the source and how the tool received it.
    pub constructs: Vec<ConstructTranslation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TranslationStatus {
    /// Received as it is.
    Supported,
    /// Received in another, equivalent form, stated in `detail`.
    Transformed,
    /// Not receivable by the tool: the case is refused, never approximated.
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConstructTranslation {
    pub construct: String,
    pub status: TranslationStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterCorrespondence {
    pub mantra_coordinate: String,
    pub mantra_value: f64,
    pub tool_parameter: String,
    pub tool_value: f64,
    /// How the tool's parameter is a function of mantra's coordinates.
    pub map: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonJacobian {
    pub tool_parameters: Vec<String>,
    pub mantra_coordinates: Vec<String>,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationCorrespondence {
    /// mantra's operator and variant (for example `first_order_fisher_rao_full`).
    pub mantra: String,
    /// The tool's FIM type (for example PopED `iFIMCalculationType = 0`, PFIM `population`).
    pub tool: String,
    /// What the two compute, and any difference of convention between them.
    pub statement: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparedDesign {
    pub group_size: usize,
    pub horizon: [f64; 2],
    pub dose: f64,
    pub baseline_times: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StageKind {
    Fim,
    Criterion,
    Gradient,
    Optimum,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparisonStage {
    pub stage: StageKind,
    /// Which information correspondence the stage reads (an index into `information`).
    pub information: usize,
    /// What is compared, in words.
    pub quantity: String,
    pub times: Vec<f64>,
    pub mantra: Vec<f64>,
    pub tool: Vec<f64>,
    /// The comparison's measure of difference (stated in `measure`), against its tolerance.
    pub difference: f64,
    pub measure: String,
    pub tolerance: f64,
    pub agrees: bool,
    /// Where a difference lives: the entry, parameter or design that carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localization: Option<String>,
}
