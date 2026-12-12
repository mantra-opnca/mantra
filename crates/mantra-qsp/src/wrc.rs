//! `WeightedResidualCost` (issue #329, `docs/qsp.md`): `C(p) = 0.5 sum w (T(y) - T(h(p)))^2` over a
//! protocol's calibration records, with declared weights and `T` the identity or the logarithm. It
//! is never a log likelihood: it has no normalization and reads no residual parameter.
//!
//! Each experiment replicate is simulated with its forward sensitivities in the plan's chart
//! coordinates (`simulate_subject_with_sensitivities`, after its covariates are bound), which give
//! the cost, its gradient `-J'Wr` and the Gauss-Newton matrix `J'WJ`, summed over subjects through
//! the execution layer's reducer. The fit is a trust region in the chart coordinates
//! (`rtr_core`), its metric and Hessian model the Gauss-Newton matrix. What is reported beyond the
//! estimate follows the request's `variance_meaning`, from `J'WJ` factored with no ridge.

use crate::compile::{Compiled, Origin};
use crate::measurements::{MeasuredRecord, QspMeasurements};
use crate::protocol::Split;
use crate::request::{QspCalibrationRequest, ResidualTransform, VarianceMeaning};
use mantra_data::SegmentedPopulation;
use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_fit::metric_spectrum::{spectrum_without_ridge, MetricSpectrum};
use mantra_fit::rtr_core::{
    minimize_on_manifold, ManifoldObjective, ObjectiveEvaluation, RtrCoreConfig, RtrCoreIteration,
    RtrCoreReason,
};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The cost's formula, as the result states it.
pub const WEIGHTED_RESIDUAL_COST_FORMULA: &str =
    "C(p) = 0.5 * sum over calibration experiments e, their replicates and their observed records \
     i of w_ei * (T(y_ei) - T(h_ei(p)))^2, T the declared transform; no normalization, no residual \
     parameter";

/// The operator the uncertainty is read from.
pub const GAUSS_NEWTON_OPERATOR: &str = "weighted_residual_gauss_newton";

/// The optimizer a `WeightedResidualCost` fit runs.
pub const WRC_OPTIMIZER: &str = "rtr";

/// One scored record: an observed calibration record with its weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredRecord {
    pub observation: f64,
    pub weight: f64,
}

/// What `WeightedResidualCost` reports beyond the estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WrcFit {
    pub transform: ResidualTransform,
    pub variance_meaning: VarianceMeaning,
    /// The observed calibration records the cost sums, `n`.
    pub records_scored: usize,
    /// The chart coordinates estimated, `p`, by their labels.
    pub estimated_coordinates: Vec<String>,
    /// The package's residual parameters: the cost does not read them, so they stay at the
    /// package's values and are not estimates.
    pub residual_parameters_not_read: Vec<String>,
    pub converged: bool,
    pub reason: RtrCoreReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The metric gradient norm `sqrt(g' G^-1 g)` at the estimate.
    pub gradient_norm: f64,
    pub iterations: Vec<RtrCoreIteration>,
    /// `J'WJ` at the estimate, factored with no ridge; absent where no fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_spectrum: Option<MetricSpectrum>,
    pub uncertainty: WrcUncertainty,
}

/// The uncertainty the declared meaning of the weights supports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WrcUncertainty {
    /// `scale * (J'WJ)^-1` in the chart coordinates: `scale` is one for known inverse variances
    /// and `s^2 = 2C/(n-p)` for relative weights. Qualified: `J'WJ` has full numerical rank and
    /// was inverted with no ridge.
    Covariance {
        scale: f64,
        chart_covariance: Vec<Vec<f64>>,
        parameters: Vec<WrcParameterUncertainty>,
    },
    /// The weights carry no variance meaning (`uninterpreted`): estimates only.
    NotApplicable { reason: String },
    /// The meaning supports a covariance, but it is not given: the reason names why.
    Unavailable { reason: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WrcParameterUncertainty {
    pub parameter: String,
    pub coordinate: String,
    pub chart_estimate: f64,
    pub chart_standard_deviation: f64,
    pub natural_estimate: f64,
    /// By the delta method through the chart: `|dp/dz| * sd(z)`.
    pub natural_standard_deviation: f64,
}

/// One replicate's cost terms and derivatives at a point.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectCost {
    pub cost: f64,
    /// Each endpoint's terms, by the plan's endpoint index.
    pub endpoint_costs: BTreeMap<usize, f64>,
    pub records: usize,
    pub gradient: Vec<f64>,
    pub gauss_newton: Vec<Vec<f64>>,
}

/// The cost over a population at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationCost {
    pub cost: f64,
    pub gradient: Vec<f64>,
    pub gauss_newton: Vec<Vec<f64>>,
    pub records: usize,
}

/// The cost of a compiled protocol: its plan, its calibration replicates and their scored
/// records by source row.
pub struct WeightedResidualCost<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub population: &'a SegmentedPopulation,
    /// For each subject of `population`, its scored records by `source_row`.
    pub records: Vec<BTreeMap<usize, ScoredRecord>>,
    pub transform: ResidualTransform,
    pub policy: &'a RuntimePolicy,
}

impl<'a> WeightedResidualCost<'a> {
    /// The scored records: every observed record of a calibration experiment, with its row's
    /// weight or the request's rule for its experiment and endpoint. Missing and excluded records
    /// are carried and never scored; a censored one was refused when the protocol compiled.
    pub fn new(
        compiled: &Compiled,
        plan: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        measurements: &QspMeasurements,
        request: &QspCalibrationRequest,
        transform: ResidualTransform,
        policy: &'a RuntimePolicy,
    ) -> Result<Self> {
        let mut by_subject: BTreeMap<&str, BTreeMap<usize, ScoredRecord>> = BTreeMap::new();
        for row in &compiled.report.source_rows {
            let Origin::Measurement { index } = row.origin else {
                continue;
            };
            let measured = &measurements.rows[index];
            let Some((experiment, _)) = compiled.experiment_of(&row.subject) else {
                continue;
            };
            if experiment.split != Split::Calibration {
                continue;
            }
            let observation = match &measured.record {
                MeasuredRecord::Observation { value } => *value,
                MeasuredRecord::MissingObservation | MeasuredRecord::ExcludedObservation { .. } => {
                    continue
                }
                MeasuredRecord::CensoredObservation { .. } => {
                    return Err(MantraError::Unsupported(format!(
                        "measurement row {index} is censored: a residual cost has no term for it"
                    )))
                }
            };
            let weight = measured
                .weight
                .or_else(|| request.rule_weight(&measured.experiment, &measured.endpoint))
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "measurement row {index} (experiment {}, endpoint {}) has no weight",
                        measured.experiment, measured.endpoint
                    ))
                })?;
            by_subject.entry(row.subject.as_str()).or_default().insert(
                row.source_row,
                ScoredRecord {
                    observation,
                    weight,
                },
            );
        }
        let records = population
            .subjects
            .iter()
            .map(|s| by_subject.remove(s.subject.0.as_str()).unwrap_or_default())
            .collect();
        Ok(Self {
            plan,
            population,
            records,
            transform,
            policy,
        })
    }

    pub fn records_scored(&self) -> usize {
        self.records.iter().map(BTreeMap::len).sum()
    }

    /// Each replicate's terms at the chart coordinates `z` of the plan's estimated parameters,
    /// in subject order, every failure kept with its subject.
    pub fn subject_costs(&self, z: &[f64]) -> Result<Vec<Result<SubjectCost>>> {
        let plan = self.plan.with_fixed_coordinates(z)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::map(Axis::Subject, &indices, |&k| self.subject_cost(&plan, k))
        })
    }

    fn subject_cost(&self, plan: &ExecutableModelPlan, k: usize) -> Result<SubjectCost> {
        let subject = &self.population.subjects[k];
        let records = &self.records[k];
        let p = plan.fixed_parameter_ids.len();
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
        let plan = bound.as_ref().unwrap_or(plan);
        let sensitivities = mantra_engine::simulate_subject_with_sensitivities(
            plan,
            subject,
            &[],
            self.policy.generic_ode_solver,
        )?;
        let mut out = SubjectCost {
            cost: 0.0,
            endpoint_costs: BTreeMap::new(),
            records: 0,
            gradient: vec![0.0; p],
            gauss_newton: vec![vec![0.0; p]; p],
        };
        for sensitivity in &sensitivities {
            let prediction = &sensitivity.prediction;
            let Some(record) = records.get(&prediction.source_row) else {
                continue;
            };
            let h = prediction.prediction;
            let (transformed, slope) = match self.transform {
                ResidualTransform::Identity => (h, 1.0),
                ResidualTransform::Log => {
                    if !h.is_finite() || h <= 0.0 {
                        return Err(MantraError::Numerical(format!(
                            "subject {}'s prediction at time {} is {h}, which has no logarithm: \
                             a log residual needs a positive prediction",
                            subject.subject.0, prediction.time
                        )));
                    }
                    (mantra_types::math::ln(h), 1.0 / h)
                }
            };
            let observed = match self.transform {
                ResidualTransform::Identity => record.observation,
                ResidualTransform::Log => mantra_types::math::ln(record.observation),
            };
            let residual = observed - transformed;
            if !residual.is_finite() {
                return Err(MantraError::Numerical(format!(
                    "subject {}'s prediction at time {} is not finite ({h})",
                    subject.subject.0, prediction.time
                )));
            }
            let term = 0.5 * record.weight * residual * residual;
            out.cost += term;
            *out.endpoint_costs.entry(prediction.endpoint).or_insert(0.0) += term;
            out.records += 1;
            // d residual / d z = -slope * dh/dz.
            let jacobian: Vec<f64> = sensitivity
                .fixed_log_derivatives
                .iter()
                .map(|d| slope * d)
                .collect();
            for i in 0..p {
                out.gradient[i] -= record.weight * residual * jacobian[i];
                for j in 0..p {
                    out.gauss_newton[i][j] += record.weight * jacobian[i] * jacobian[j];
                }
            }
        }
        if out.records != records.len() {
            return Err(MantraError::Numerical(format!(
                "subject {} has {} scored records, and its simulation predicted {} of them",
                subject.subject.0,
                records.len(),
                out.records
            )));
        }
        Ok(out)
    }

    /// The population's cost at `z`, summed in subject order through the policy's reducer; the
    /// first failure in subject order fails it, so a sum over fewer experiments is never formed.
    pub fn evaluate(&self, z: &[f64]) -> Result<PopulationCost> {
        let p = z.len();
        let order = self.policy.execution.reduction();
        let mut cost = Accumulator::scalar(order);
        let mut gradient = Accumulator::vector(order, p);
        let mut gauss_newton = Accumulator::matrix(order, p, p);
        let mut records = 0;
        for subject in self.subject_costs(z)? {
            let subject = subject?;
            cost.add(&subject.cost);
            gradient.add_slice(&subject.gradient);
            gauss_newton.add_rows(&subject.gauss_newton);
            records += subject.records;
        }
        Ok(PopulationCost {
            cost: cost.finish(),
            gradient: gradient.finish(),
            gauss_newton: gauss_newton.finish(),
            records,
        })
    }
}

/// The trust region's view of the cost: natural coordinates are the chart coordinates.
struct Objective<'a, 'b> {
    cost: &'b WeightedResidualCost<'a>,
}

impl ManifoldObjective for Objective<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.cost.evaluate(natural) {
            Ok(at) => ObjectiveEvaluation {
                value: Some(at.cost),
                feasible: true,
                gradient: at.gradient,
                hessian: Some(at.gauss_newton.clone()),
                metric: Some(at.gauss_newton),
                note: None,
            },
            // Refuse the trial (failure policy `refuse_trial`): never a partial sum.
            Err(error) => ObjectiveEvaluation {
                value: None,
                feasible: false,
                gradient: Vec::new(),
                hessian: None,
                metric: None,
                note: Some(error.to_string()),
            },
        })
    }
}

/// The fitted chart coordinates and the trust region's record.
pub struct WrcOptimum {
    pub coordinates: Vec<f64>,
    pub converged: bool,
    pub reason: RtrCoreReason,
    pub detail: Option<String>,
    pub gradient_norm: f64,
    pub iterations: Vec<RtrCoreIteration>,
}

/// Minimizes the cost from the plan's own coordinates.
pub fn minimize(
    cost: &WeightedResidualCost<'_>,
    max_iterations: Option<usize>,
) -> Result<WrcOptimum> {
    let start = cost.plan.fixed_coordinates();
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let point = ProductPoint::from_coordinates(&manifold, &start)?;
    let mut config = RtrCoreConfig::default();
    if let Some(max_iterations) = max_iterations {
        config.max_iterations = max_iterations;
    }
    let result = minimize_on_manifold(&manifold, &mut Objective { cost }, &point, &config)?;
    Ok(WrcOptimum {
        coordinates: result.natural,
        converged: result.converged,
        reason: result.reason,
        detail: result.detail,
        gradient_norm: result.gradient_norm,
        iterations: result.iterations,
    })
}

/// The uncertainty `meaning` supports at the estimate, from `J'WJ` factored with no ridge.
pub fn uncertainty(
    plan: &ExecutableModelPlan,
    at: &PopulationCost,
    meaning: VarianceMeaning,
) -> Result<(MetricSpectrum, WrcUncertainty)> {
    let labels = plan.fixed_coordinate_labels();
    let units = mantra_fit::chart_units::fixed_chart_units(plan);
    let spectrum = spectrum_without_ridge(
        GAUSS_NEWTON_OPERATOR,
        labels.clone(),
        &at.gauss_newton,
        &units,
    )?;
    let n = at.records;
    let p = labels.len();
    let scale = match meaning {
        VarianceMeaning::Uninterpreted => {
            return Ok((
                spectrum,
                WrcUncertainty::NotApplicable {
                    reason: "the weights are declared uninterpreted, so the cost's curvature has \
                             no variance meaning: estimates only"
                        .into(),
                },
            ))
        }
        VarianceMeaning::KnownInverseVariance => 1.0,
        VarianceMeaning::Relative if n > p => 2.0 * at.cost / (n - p) as f64,
        VarianceMeaning::Relative => {
            return Ok((
                spectrum,
                WrcUncertainty::Unavailable {
                    reason: format!(
                        "relative weights need more scored records than estimated coordinates \
                         to estimate their scale (n = {n}, p = {p})"
                    ),
                },
            ))
        }
    };
    if !spectrum.outcome.qualifies() {
        return Ok((
            spectrum.clone(),
            WrcUncertainty::Unavailable {
                reason: format!(
                    "{GAUSS_NEWTON_OPERATOR} is {:?} with no ridge (numerical rank {} of {p}): no \
                     covariance is read from a ridge",
                    spectrum.outcome, spectrum.numerical_rank
                ),
            },
        ));
    }
    let factor = mantra_model::cholesky(&at.gauss_newton)?;
    let inverse = mantra_engine::prior_whitening::inverse_from_cholesky(&factor)?;
    let chart_covariance: Vec<Vec<f64>> = inverse
        .iter()
        .map(|row| row.iter().map(|v| scale * v).collect())
        .collect();
    let coordinates = plan.fixed_coordinates();
    let parameters = plan
        .fixed_parameter_ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let parameter = plan
                .model
                .parameters
                .iter()
                .find(|q| q.id == *id)
                .expect("compiled parameter");
            let chart_sd = chart_covariance[i][i].sqrt();
            let (slope, ..) = parameter.domain.coordinate_derivatives(parameter.value);
            WrcParameterUncertainty {
                parameter: id.0.clone(),
                coordinate: labels[i].clone(),
                chart_estimate: coordinates[i],
                chart_standard_deviation: chart_sd,
                natural_estimate: parameter.value,
                natural_standard_deviation: slope.abs() * chart_sd,
            }
        })
        .collect();
    Ok((
        spectrum,
        WrcUncertainty::Covariance {
            scale,
            chart_covariance,
            parameters,
        },
    ))
}
