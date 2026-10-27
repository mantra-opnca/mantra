//! What a first-order recovery fit reports (issue #305). It has no conditional modes, no Laplace
//! diagnostics and no uncertainty: it is an initializer's result, never a final estimate.

use mantra_information::FirstOrderEvaluation;
use mantra_model::ScientificModel;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::objective::{FisherRaoStepControl, FisherRaoTrustRegionPolicy};
use crate::metric_spectrum::{MetricOutcome, MetricSpectrum};

/// Why a first-order recovery episode ended. Only the first two can be convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FirstOrderStop {
    /// The natural-gradient norm `sqrt(g' G^-1 g)` met `FitConfig::gradient_tolerance`.
    GeometricGradient,
    /// An accepted step's predicted and actual reductions were both within the objective's
    /// declared resolution (`1e-12 max(1, |L|)`): converged only where the natural-gradient norm
    /// was within `gradient_tolerance * plateau_gradient_multiplier`.
    ObjectiveResolution,
    /// The trust radius fell below `fisher_rao.radius_min`.
    RadiusExhausted,
    /// The metric gave no direction that decreases the model (no factorization under the
    /// declared ridge schedule, no admissible step, a line search that accepted nothing).
    NoAdmissibleDirection,
    /// The iteration or evaluation budget ran out.
    BudgetExhausted { budget: FirstOrderBudget },
    /// The starting point could not be evaluated.
    EvaluationFailure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FirstOrderBudget {
    Iterations,
    Evaluations,
}

impl FirstOrderStop {
    pub fn name(&self) -> &'static str {
        match self {
            Self::GeometricGradient => "geometric_gradient",
            Self::ObjectiveResolution => "objective_resolution",
            Self::RadiusExhausted => "radius_exhausted",
            Self::NoAdmissibleDirection => "no_admissible_direction",
            Self::BudgetExhausted {
                budget: FirstOrderBudget::Iterations,
            } => "iteration_budget_exhausted",
            Self::BudgetExhausted {
                budget: FirstOrderBudget::Evaluations,
            } => "evaluation_budget_exhausted",
            Self::EvaluationFailure => "evaluation_failure",
        }
    }
}

/// Why a trial was not taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FisherRaoRefusal {
    /// The model's predicted reduction was not a finite number.
    NonFinitePredictedReduction,
    /// The model predicted no reduction.
    NonPositivePredictedReduction,
    /// The trial's prior covariance was at the fit's covariance pivot floor.
    CovariancePivotFloor,
    /// The trial's coordinates are not a model (a chart retraction failed).
    RetractionFailed,
    /// A subject of the trial could not be evaluated (its failures are in the detail).
    IncompleteEvaluation,
    /// The trial's objective was not finite.
    NonFiniteTrialObjective,
    /// The ratio of actual to predicted reduction was at or below the acceptance ratio.
    PoorAgreement,
    /// A line-search trial did not meet the Armijo condition.
    InsufficientDecrease,
}

/// What the step's metric is at one iteration, before and after any repair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FisherRaoMetricRecord {
    /// The unmodified Fisher information's outcome in chart units (`metric_spectrum`).
    pub unmodified_outcome: MetricOutcome,
    pub numerical_rank: usize,
    pub dimension: usize,
    pub smallest_eigenvalue: f64,
    pub condition_number: Option<f64>,
    /// The relative chart-unit ridge the applied metric carries; zero where it factored as it is.
    pub relative_ridge: f64,
    /// Covariance coordinates the Fisher information did not inform, given the information their
    /// effects would carry if observed, `(N/2) tr(S S)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub random_effect_information_coordinates: Vec<String>,
}

/// One iteration of the recovery episode: one proposed step, accepted or not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FisherRaoIteration {
    pub iteration: usize,
    /// The objective at the point the step was proposed from.
    pub objective: f64,
    /// `sqrt(g' G^-1 g)` in the applied metric.
    pub natural_gradient_norm: f64,
    pub metric: FisherRaoMetricRecord,
    /// The trust radius the step was proposed under (trust-region control only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    /// The step's length in the applied metric's norm.
    pub step_norm: f64,
    /// The fraction of the full step taken: `min(1, radius / |p|_G)`, or the line search's
    /// accepted step length.
    pub step_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_reduction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_reduction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<FisherRaoRefusal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_detail: Option<String>,
    /// Objective evaluations this iteration made (each a value, exact score and Fisher).
    pub evaluations: usize,
}

/// A first-order recovery fit. `converged` is the episode's own stopping rule; it says nothing of
/// any later stage's objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderFitResult {
    pub optimizer: String,
    /// What the step's metric is.
    pub metric: String,
    pub step_control: FisherRaoStepControl,
    pub rules: FisherRaoTrustRegionPolicy,
    /// The last accepted point.
    #[schemars(with = "serde_json::Value")]
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub stop: FirstOrderStop,
    /// The last accepted point was a complete, finite evaluation: a seed a later stage may start
    /// from under an explicit continuation policy, converged or not.
    pub finite_accepted_point: bool,
    pub iterations: Vec<FisherRaoIteration>,
    /// The evaluation at the last accepted point (declaration, layout, counts, subjects).
    pub evaluation: FirstOrderEvaluation,
    /// The unmodified Fisher information at the last accepted point, before any ridge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_spectrum: Option<MetricSpectrum>,
    pub boundary_diagnostics: Vec<String>,
    /// Trials refused at the covariance pivot floor.
    pub covariance_pivot_refusals: usize,
    /// Every objective evaluation of the episode.
    pub evaluations: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<mantra_model::held::HeldParameterRequest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<mantra_types::ExecutionProvenance>,
}
