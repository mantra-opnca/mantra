//! The parameter uncertainty of a first-order law fit (issue #222).
//!
//! A `FirstOrderGaussianContinuous` or `FirstOrderConditionalGaussianContinuous` fit is a final
//! estimate under its own objective's name, and its covariance is the inverse of that same law's
//! expected (Fisher) information at the fitted point: the information the evaluation already
//! computed from the one differentiated law, not a Laplace operator and not the step's metric
//! (which lifts an uninformed covariance coordinate to the random-effect information so that a
//! step exists; a covariance there would be that lift's, so the report never reads it).
//!
//! The information is factored first with no ridge and reported before any (issue #106, the
//! shared `metric_spectrum`): only a metric of full numerical rank gives a qualified report, and
//! any other takes the uncertainty pipeline's ridge schedule
//! (`MetricRegularizationPolicy::default`) and says so. Natural-scale standard errors are the delta
//! method through the chart the Laplace reports use (`geometric_uncertainty::parameter_point_at_of`),
//! summarized by the shared `build_parameter_summaries` and `covariance_summary`. That chart covers
//! every coordinate of the law: on an occasion- or period-level plan, Pi's and Rho's free cells
//! after Omega's, as the law's layout puts them, and every Pi and Rho cell as a natural entry
//! (issue #319).

use mantra_information::{FirstOrderEvaluation, FirstOrderParameterLayout};
use mantra_model::ExecutableModelPlan;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::chart_units::ChartUnit;
use crate::geometric_uncertainty::ParameterPoint;
use crate::geometric_uncertainty::{
    coordinates_of, natural_parameter_descriptors_of, parameter_point_at_of,
};
use crate::metric_spectrum::MetricSpectrum;
use crate::uncertainty::{
    build_parameter_summaries, covariance_summary, delta_covariance, inverse_metric, MatrixSummary,
    MetricRegularizationPolicy, ParameterSummary,
};

/// The uncertainty a first-order law fit reports at its fitted point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FirstOrderUncertainty {
    /// The objective whose information this is.
    pub objective_name: String,
    /// What the covariance is the inverse of.
    pub metric: String,
    /// The information before any ridge (issue #106).
    pub metric_spectrum: MetricSpectrum,
    /// The relative chart-unit ridge the covariance was read through; zero where the information
    /// had full numerical rank.
    pub effective_relative_ridge: f64,
    /// The fit converged, every subject was evaluated and the information had full rank with no
    /// ridge.
    pub qualified: bool,
    pub fitted_point: ParameterPoint,
    pub parameter_summaries: Vec<ParameterSummary>,
    pub coordinate_matrix_summary: MatrixSummary,
    pub natural_matrix_summary: MatrixSummary,
    /// Under a population prior (issue #202): the inverse of the law's Fisher information plus
    /// the prior's exact Hessian, which then qualifies the report; the covariance above is the
    /// law's alone at the posterior mode. Absent without a prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_local: Option<crate::population_prior::PosteriorLocalReport>,
}

const COVARIANCE_METHOD: &str =
    "inverse of the named law's expected (Fisher) information at the fitted point";

/// The uncertainty of a fit at `plan` whose last evaluation is `evaluation`. `None` where the
/// evaluation was incomplete (no information exists); an `Err` is a chart that does not match.
pub(crate) fn first_order_uncertainty(
    plan: &ExecutableModelPlan,
    evaluation: &FirstOrderEvaluation,
    layout: &FirstOrderParameterLayout,
    units: &[ChartUnit],
    converged: bool,
    population_prior: Option<&crate::population_prior::PopulationPriorRecord>,
) -> Result<Option<FirstOrderUncertainty>> {
    let Some(fisher) = evaluation
        .fisher
        .as_ref()
        .filter(|_| evaluation.is_complete())
    else {
        return Ok(None);
    };
    let coordinates = coordinates_of(plan)?;
    if coordinates.len() != layout.parameters.len() {
        return Err(MantraError::Validation(format!(
            "first-order uncertainty: {} chart coordinates for a {}-coordinate law",
            coordinates.len(),
            layout.parameters.len()
        )));
    }
    let objective_name = evaluation.declaration.objective_name.clone();
    let metric = format!(
        "expected (Fisher) information of the {objective_name} law ({} variant)",
        evaluation.declaration.model_fisher_variant.name()
    );
    let schedule = MetricRegularizationPolicy::default();
    let regularized = crate::metric_spectrum::regularize(
        &metric,
        layout.parameters.clone(),
        fisher.values.clone(),
        units,
        None,
        schedule.initial_relative_ridge,
        schedule.multiplier,
        schedule.maximum_attempts,
    )?;
    let coordinate_covariance = inverse_metric(&regularized.metric)?;
    let fitted_point = parameter_point_at_of(plan, &coordinates)?;
    let parameters = natural_parameter_descriptors_of(plan)?;
    let natural_covariance =
        delta_covariance(&fitted_point.natural_jacobian, &coordinate_covariance);
    let parameter_summaries = build_parameter_summaries(
        &parameters,
        &fitted_point,
        &[],
        &[],
        &(0..coordinates.len())
            .map(|i| coordinate_covariance[i][i])
            .collect::<Vec<_>>(),
        &(0..parameters.len())
            .map(|i| natural_covariance[i][i])
            .collect::<Vec<_>>(),
    );
    let natural_names: Vec<String> = parameters
        .iter()
        .map(|descriptor| descriptor.parameter.clone())
        .collect();
    let mut posterior_local = match population_prior {
        Some(record) => {
            let point = crate::read_coordinates(plan)?;
            Some(crate::population_prior::posterior::posterior_local(
                crate::population_prior::posterior::PosteriorInputs {
                    record,
                    plan,
                    layout: point.layout(),
                    order: crate::population_prior::VectorOrder::Theta,
                    likelihood: &fisher.values,
                    units,
                    coordinates: &coordinates,
                    coordinate_names: layout.parameters.clone(),
                    natural_names: natural_names.clone(),
                    natural_jacobian: &fitted_point.natural_jacobian,
                    regularization: &schedule,
                    conditional_held: &[],
                    subjects: evaluation.total_subjects,
                },
            )?)
        }
        None => None,
    };
    if let Some(share) = posterior_local
        .as_mut()
        .and_then(|posterior| posterior.information_share.as_mut())
    {
        share.likelihood_metric = COVARIANCE_METHOD.into();
    }
    let qualified = converged
        && match &posterior_local {
            Some(posterior) => posterior.qualified(),
            None => regularized.spectrum.outcome.qualifies(),
        };
    Ok(Some(FirstOrderUncertainty {
        objective_name,
        metric,
        effective_relative_ridge: regularized.ridge,
        qualified,
        coordinate_matrix_summary: covariance_summary(
            layout.parameters.clone(),
            COVARIANCE_METHOD,
            coordinate_covariance,
        ),
        natural_matrix_summary: covariance_summary(
            natural_names,
            format!("delta method of the {COVARIANCE_METHOD}"),
            natural_covariance,
        ),
        metric_spectrum: regularized.spectrum,
        fitted_point,
        parameter_summaries,
        posterior_local,
    }))
}
