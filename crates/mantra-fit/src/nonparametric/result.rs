//! What an NPAG stage reports (issue #304, `docs/nonparametric.md`): `StagePayload::
//! SupportDistribution`, written as the `mantra.support-distribution/v1alpha1` artifact.

use mantra_engine::support_likelihood::SupportBox;
use mantra_model::ScientificModel;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::grid::{FailedPoint, GridCycle, GridStop};
use super::interior_point::InteriorPointStop;
use super::policy::SupportDistributionPolicy;

/// The artifact's schema version.
pub const SUPPORT_DISTRIBUTION_SCHEMA: &str = "mantra.support-distribution/v1alpha1";

/// One support point: its stable id, its random-effect vector and its weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WeightedSupportPoint {
    pub id: usize,
    pub eta: Vec<f64>,
    pub weight: f64,
}

/// The fixed-grid certificate on the reported support: the interior point's own stop and
/// residuals, and the largest directional derivative toward a support point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridCertificate {
    pub stop: InteriorPointStop,
    pub iterations: usize,
    pub mu: f64,
    pub complementarity_residual: f64,
    pub dual_residual: f64,
    pub duality_gap: f64,
    /// `max_k D_k` on the support: how far, at most, the log-likelihood is below its maximum over
    /// mixtures of these points. Says nothing off the grid.
    pub largest_directional_derivative: f64,
}

/// Probes of the directional derivative off the support, at scrambled Sobol' points of the box:
/// a lower bound on its supremum, never a certificate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OffGridProbes {
    pub points: usize,
    /// Probes whose evaluation failed for some subject, left out.
    pub failed: usize,
    pub largest_directional_derivative: Option<f64>,
    /// Where it was largest.
    pub at: Option<Vec<f64>>,
}

/// One round of the shared parameters: the grid search at their values, then the EM step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SharedRound {
    pub round: usize,
    /// The search's log-likelihood, stop and cycles.
    pub log_likelihood: f64,
    pub grid_stop: GridStop,
    pub cycles: usize,
    /// The EM step: the surrogate before and after (`Q` at fixed support and posterior weights),
    /// and the log-likelihood at the same support and weights after it. None where nothing moves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_before: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surrogate_after: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_likelihood_after_step: Option<f64>,
}

/// How the shared parameters stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SharedStop {
    /// There is no shared parameter to move, or the request holds them.
    Held,
    /// An EM step gained less than the tolerance; the last search ran at its values.
    Settled,
    RoundBudget,
}

/// A subject's posterior weights over the support, `P(k | y_i) = p_k Psi_ik / (Psi p)_i`, every
/// point with a positive weight, by id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectPosterior {
    pub subject: String,
    /// `ln (Psi p)_i`.
    pub log_density: f64,
    pub points: Vec<usize>,
    pub weights: Vec<f64>,
}

/// The support's moments, labelled as summaries: a discrete distribution has no Omega.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportMoments {
    pub note: String,
    pub effects: Vec<String>,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
}

/// One bootstrap replicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapReplicate {
    pub replicate: usize,
    /// The resampled subjects' log-likelihood, or the failure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_likelihood: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support_points: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// The bootstrap's replicates, failed ones counted and kept.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapReport {
    pub replicates: Vec<BootstrapReplicate>,
    pub failed: usize,
}

/// An NPAG stage's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportDistributionResult {
    pub schema_version: String,
    pub objective_name: String,
    pub optimizer: String,
    pub rules: SupportDistributionPolicy,
    /// The package at the shared parameters the last search ran at. Its Omega is the package's,
    /// not read and not estimated.
    pub model: ScientificModel,
    pub effects: Vec<String>,
    #[serde(rename = "box")]
    pub region: SupportBox,
    /// `sum_i ln sum_k p_k Psi_ik` at the reported support, weights and shared parameters.
    pub log_likelihood: f64,
    pub support: Vec<WeightedSupportPoint>,
    pub certificate: GridCertificate,
    pub probes: OffGridProbes,
    /// The last search's cycles.
    pub cycles: Vec<GridCycle>,
    pub grid_stop: GridStop,
    pub shared_stop: SharedStop,
    pub shared_rounds: Vec<SharedRound>,
    /// The shared parameters the EM step moved, and the fixed effects held as the support's
    /// reference (each a random effect's mu-reference).
    pub shared_parameters: Vec<String>,
    pub held_as_reference: Vec<String>,
    pub failed_points: Vec<FailedPoint>,
    /// Support points evaluated over every search.
    pub evaluated_points: usize,
    pub subjects: Vec<SubjectPosterior>,
    pub moments: SupportMoments,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapReport>,
    pub total_subjects: usize,
    pub boundary_diagnostics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
    /// What the request held, where it held random effects at zero (issue #494): the support has
    /// a zero for each. Every other hold is in the shared parameters above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    /// That the stage ran on the model without those effects: `model`, `box`, the support and
    /// the moments are in the package's own form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_zero_form: Option<String>,
    /// How a plan's occasion effects were integrated (issue #494): they are no coordinate of the
    /// support, and their covariance in `model` is a shared parameter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_integral: Option<super::occasions::OccasionIntegralReport>,
}

impl SupportDistributionResult {
    /// Whether every stop the stage has was its own convergence: the last search on two floors of
    /// `eps` within tolerance, its interior point within tolerance, and the shared parameters
    /// settled or held. A budget stop anywhere is not.
    pub fn completed(&self) -> bool {
        self.grid_stop == GridStop::ConvergedGrid
            && self.certificate.stop == InteriorPointStop::Converged
            && self.shared_stop != SharedStop::RoundBudget
    }
}
