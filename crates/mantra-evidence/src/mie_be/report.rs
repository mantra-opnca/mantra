//! `mantra.mie-bioequivalence-report/v1alpha1` (issue #237).

use mantra_fit::EnsembleProvenance;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::mie_be::decision::{MetricDecision, OverallDecision};
use crate::mie_be::kernel::DrawResult;
use crate::mie_be::request::MieBeRequest;
use crate::mie_be::roles::RoleValidation;

pub const MIE_BE_REPORT_SCHEMA: &str = "mantra.mie-bioequivalence-report/v1alpha1";

/// The fixed statement every report carries.
pub const NON_CLAIMS: &str = "model-integrated evidence of bioequivalence under the declared \
model, estimand, uncertainty provider and assumptions; the metrics are model-derived from the \
residual-free trajectory, not observed-sample or NCA estimates; the interval is an empirical \
percentile interval across parameter draws, not an exact confidence region and not a posterior \
credible interval; no automatic regulatory determination and no NONMEM/FOCEI or PsN equivalence \
is claimed";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MieBeReport {
    pub schema_version: String,
    pub non_claims: String,
    pub inputs: InputProvenance,
    pub request: MieBeRequest,
    /// Caller-declared provenance, recorded and not verified.
    pub prespecification_note: String,
    pub roles: RoleValidation,
    pub fit_gate: FitGate,
    /// The uncertainty provider's own record, carried and never read by the decision.
    pub uncertainty: EnsembleProvenance,
    pub estimand: Estimand,
    /// The models the draws are of: one prespecified model, weight one (the boundary a future
    /// model-averaged analysis, issue #322, extends).
    pub models: Vec<ModelIdentity>,
    pub draws: Vec<DrawResult>,
    pub metrics: Vec<MetricDecision>,
    pub decision: OverallDecision,
    pub denominators: Denominators,
    pub streams: StreamProvenance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InputProvenance {
    pub source_model_hash: String,
    pub fitted_model_hash: String,
    /// The observed study's canonical fingerprint.
    pub study_fingerprint: String,
    /// The counterfactual template's.
    pub scenario_fingerprint: String,
    pub engine_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitGate {
    pub met: bool,
    pub latent_structure: String,
    pub objective: String,
    pub converged: bool,
    pub boundary_diagnostics: Vec<String>,
    /// Laplace blocks the fit's conditional-Hessian audit flagged.
    pub flagged_blocks: Vec<String>,
    /// How each random-effect level is treated: estimated in the fit, drawn per virtual subject
    /// or held at zero by the estimand, and residual error off.
    pub random_effect_disposition: Vec<String>,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Estimand {
    /// `typical` (one subject at zero effects: a typical-subject ratio, never a population GMR)
    /// or `population`.
    pub target: String,
    pub virtual_subjects: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iov_pairing: Option<String>,
    pub order_of_operations: String,
    pub counterfactuals: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentity {
    pub model_id: String,
    pub model_hash: String,
    pub weight: f64,
    pub selection: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_pool: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    /// Draws: the ensemble's members, those with a plan, those without.
    pub draws_requested: usize,
    pub draws_with_plan: usize,
    pub draws_without_plan: usize,
    /// Virtual-subject pairs over every draw and metric.
    pub pairs_requested: usize,
    pub pairs_successful: usize,
    pub pairs_failed: usize,
    /// Metrics with a verdict of each kind.
    pub metrics_passed: usize,
    pub metrics_failed: usize,
    pub metrics_indeterminate: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamProvenance {
    pub run: String,
    pub seed: u64,
    pub keys: String,
    pub threads: Option<usize>,
    pub numerical_mode: String,
}
