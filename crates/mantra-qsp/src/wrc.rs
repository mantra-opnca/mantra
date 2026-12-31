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
use mantra_fit::chart_units::ChartUnit;
use mantra_fit::deterministic_calibration::WEIGHTED_RESIDUAL_COST_NAME;
use mantra_fit::global_search::{
    polish_representatives, search_with_local, select_polished, Evaluation, FailureReason,
    GlobalSearchReport, GlobalSearchRequest, LocalSolve, LocalSolver, Outcome as CandidateOutcome,
    PolishSummary, SearchAlgorithm, SearchChart, SearchObjective, SearchOptions, SearchSpace, Work,
};
use mantra_fit::metric_spectrum::{spectrum_without_ridge, MetricSpectrum};
use mantra_fit::objective_line_search::{
    is_line_search_optimizer, minimize_by_line_search, ObjectiveLineSearchStop,
};
use mantra_fit::rtr_core::{
    minimize_on_manifold_with, CoreStep, ManifoldObjective, ObjectiveEvaluation, RtrCoreConfig,
    RtrCoreIteration, RtrCoreReason,
};
use mantra_fit::OptimizerKind;
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::chart_coordinate::ChartCoordinate;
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
    /// Why the optimizer of the reported fit stopped; absent for an unpolished search, whose
    /// convergence is its declared stop test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<WrcStopReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The metric gradient norm `sqrt(g' G^-1 g)` at the estimate; absent where no trust-region
    /// iteration computed one (a zero-iteration evaluation, an unpolished search's best
    /// candidate, a search whose every polish failed). Never a NaN, which JSON cannot carry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_norm: Option<f64>,
    /// The request's declared stop test (`predicted_decrease_tolerance`, in cost units) the trust
    /// region ran under; absent, it ran under its own gradient test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_decrease_tolerance: Option<f64>,
    /// The trust region's iterations, where `rtr` fitted it.
    pub iterations: Vec<RtrCoreIteration>,
    /// A line-search optimizer's iterations, where one fitted it (issue #329).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub line_search_iterations: Vec<WrcLineSearchIteration>,
    /// The population search and its polish, where the request declared one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<Box<WrcSearch>>,
    /// `J'WJ` at the estimate, factored with no ridge; absent where no fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_spectrum: Option<MetricSpectrum>,
    /// Each estimated coordinate a conventional trust region's declared box holds at one of its
    /// sides (`estimate_at_declared_bound`, issue #413); the uncertainty is then unavailable.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_bounds: Vec<String>,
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
        let plan = self.plan.with_free_fixed_coordinates(z)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::map(Axis::Subject, &indices, |&k| self.subject_cost(&plan, k))
        })
    }

    fn subject_cost(&self, plan: &ExecutableModelPlan, k: usize) -> Result<SubjectCost> {
        let mut one = self.subject_costs_by(plan, k, 1, &|_| 0)?;
        Ok(one.remove(0))
    }

    /// Replicate `k`'s cost with its records split into `groups`, `group_of` naming each scored
    /// record's by its source row: one solve, each group's terms summed apart in record order.
    fn subject_costs_by(
        &self,
        plan: &ExecutableModelPlan,
        k: usize,
        groups: usize,
        group_of: &dyn Fn(usize) -> usize,
    ) -> Result<Vec<SubjectCost>> {
        let subject = &self.population.subjects[k];
        let records = &self.records[k];
        let p = plan.fixed_parameter_ids.len();
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
        let plan = bound.as_ref().unwrap_or(plan);
        let sensitivities = mantra_engine::kernel_program::simulate_subject_with_sensitivities(
            plan,
            subject,
            &[],
            self.policy.generic_ode_solver,
        )?;
        let mut by_group = vec![
            SubjectCost {
                cost: 0.0,
                endpoint_costs: BTreeMap::new(),
                records: 0,
                gradient: vec![0.0; p],
                gauss_newton: vec![vec![0.0; p]; p],
            };
            groups
        ];
        for sensitivity in &sensitivities {
            let prediction = &sensitivity.prediction;
            let Some(record) = records.get(&prediction.source_row) else {
                continue;
            };
            let out = &mut by_group[group_of(prediction.source_row)];
            let (residual, slope) = self.residual(&subject.subject.0, prediction, record)?;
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
        let predicted = by_group.iter().map(|g| g.records).sum();
        self.check_predicted(&subject.subject.0, records.len(), predicted)?;
        Ok(by_group)
    }

    /// The population's cost at `z` split into `groups` that partition the scored records
    /// (`group_of`, by source row): each group summed as [`Self::evaluate`] sums the whole, from one
    /// solve per replicate. The first failure in subject order fails every group.
    pub fn evaluate_groups(
        &self,
        z: &[f64],
        groups: usize,
        group_of: &(dyn Fn(usize) -> usize + Sync),
    ) -> Result<Vec<PopulationCost>> {
        let plan = self.plan.with_free_fixed_coordinates(z)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        let subjects: Vec<Vec<SubjectCost>> = mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::try_map(Axis::Subject, &indices, |&k| {
                self.subject_costs_by(&plan, k, groups, group_of)
            })
        })??;
        Ok((0..groups)
            .map(|g| {
                let of_group: Vec<SubjectCost> = subjects.iter().map(|s| s[g].clone()).collect();
                self.sum(z.len(), &of_group)
            })
            .collect())
    }

    /// The transformed residual `T(y) - T(h)` of one scored record and `dT/dh` at `h`: the one
    /// place a record's term is formed, for the value and for its derivatives.
    fn residual(
        &self,
        subject: &str,
        prediction: &mantra_engine::Prediction,
        record: &ScoredRecord,
    ) -> Result<(f64, f64)> {
        let h = prediction.prediction;
        let (transformed, slope) = match self.transform {
            ResidualTransform::Identity => (h, 1.0),
            ResidualTransform::Log => {
                if !h.is_finite() || h <= 0.0 {
                    return Err(MantraError::Numerical(format!(
                        "subject {subject}'s prediction at time {} is {h}, which has no \
                         logarithm: a log residual needs a positive prediction",
                        prediction.time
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
                "subject {subject}'s prediction at time {} is not finite ({h})",
                prediction.time
            )));
        }
        Ok((residual, slope))
    }

    fn check_predicted(&self, subject: &str, scored: usize, predicted: usize) -> Result<()> {
        if predicted != scored {
            return Err(MantraError::Numerical(format!(
                "subject {subject} has {scored} scored records, and its simulation predicted \
                 {predicted} of them"
            )));
        }
        Ok(())
    }

    /// Each replicate's cost at `z` from a value-only solve, in subject order, every failure kept
    /// with its subject: what a population search scores, which reads no derivative. It agrees
    /// with [`Self::subject_costs`]'s value to the solver's tolerance, not bit for bit, since a
    /// solve that carries sensitivities controls its steps on them too.
    pub fn subject_values(&self, z: &[f64]) -> Result<Vec<Result<f64>>> {
        let plan = self.plan.with_free_fixed_coordinates(z)?;
        let indices: Vec<usize> = (0..self.population.subjects.len()).collect();
        mantra_exec::scope(self.policy.num_threads, || {
            mantra_exec::map(Axis::Subject, &indices, |&k| self.subject_value(&plan, k))
        })
    }

    /// [`Self::subject_values`] at each of `points`, every replicate of every point one item of a
    /// batch at the installed back end (issue #480). An error is the back end's refusal of the
    /// model; a point's own is its entry.
    fn subject_values_together(
        &self,
        points: &[Vec<f64>],
    ) -> Result<Vec<Result<Vec<Result<f64>>>>> {
        mantra_exec::scope(self.policy.num_threads, || {
            crate::points::over_points(
                &self.policy.generic_ode_solver,
                &self.population.subjects,
                points.len(),
                crate::points::SOLVES_AT_ONCE,
                |at| self.plan.with_free_fixed_coordinates(&points[at]),
                |plan, k| self.bound_value(plan, k),
                |_, point| point.map(|(_, values)| values),
            )
        })?
    }

    fn subject_value(&self, plan: &ExecutableModelPlan, k: usize) -> Result<f64> {
        let subject = &self.population.subjects[k];
        let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
        self.bound_value(bound.as_ref().unwrap_or(plan), k)
    }

    /// Replicate `k`'s cost under a plan with its covariates bound.
    fn bound_value(&self, plan: &ExecutableModelPlan, k: usize) -> Result<f64> {
        let subject = &self.population.subjects[k];
        let records = &self.records[k];
        let predictions =
            mantra_engine::simulate_subject(plan, subject, &[], self.policy.generic_ode_solver)?;
        let (mut cost, mut scored) = (0.0, 0);
        for prediction in &predictions {
            let Some(record) = records.get(&prediction.source_row) else {
                continue;
            };
            let (residual, _) = self.residual(&subject.subject.0, prediction, record)?;
            cost += 0.5 * record.weight * residual * residual;
            scored += 1;
        }
        self.check_predicted(&subject.subject.0, records.len(), scored)?;
        Ok(cost)
    }

    /// The population's cost alone at `z`, from the value-only solve ([`Self::subject_values`]),
    /// summed as [`Self::evaluate`] sums it; the first failure in subject order fails it.
    pub fn value(&self, z: &[f64]) -> Result<f64> {
        let values = self
            .subject_values(z)?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let mut total = Accumulator::scalar(self.policy.execution.reduction());
        for value in &values {
            total.add(value);
        }
        Ok(total.finish())
    }

    /// The population's cost at `z`, summed in subject order through the policy's reducer; the
    /// first failure in subject order fails it, so a sum over fewer experiments is never formed.
    pub fn evaluate(&self, z: &[f64]) -> Result<PopulationCost> {
        let subjects = self
            .subject_costs(z)?
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        Ok(self.sum(z.len(), &subjects))
    }

    /// The replicates' terms summed in subject order through the policy's reducer.
    fn sum(&self, p: usize, subjects: &[SubjectCost]) -> PopulationCost {
        let order = self.policy.execution.reduction();
        let mut cost = Accumulator::scalar(order);
        let mut gradient = Accumulator::vector(order, p);
        let mut gauss_newton = Accumulator::matrix(order, p, p);
        let mut records = 0;
        for subject in subjects {
            cost.add(&subject.cost);
            gradient.add_slice(&subject.gradient);
            gauss_newton.add_rows(&subject.gauss_newton);
            records += subject.records;
        }
        PopulationCost {
            cost: cost.finish(),
            gradient: gradient.finish(),
            gauss_newton: gauss_newton.finish(),
            records,
        }
    }
}

/// The trust region's view of the cost: natural coordinates are the chart coordinates.
struct Objective<'a, 'b> {
    cost: &'b WeightedResidualCost<'a>,
}

impl ManifoldObjective for Objective<'_, '_> {
    fn evaluate(&mut self, natural: &[f64]) -> Result<ObjectiveEvaluation> {
        Ok(match self.cost.evaluate(natural) {
            // The trust region's norm is `J'WJ` under the fitters' own ridge in chart units
            // (`regularize_fixed_effect_metric`): along a direction the data do not see `J'WJ`
            // vanishes, and a step of one unit of it is unbounded in the chart (on the Fujita
            // benchmark, a first trial 1e14 log units out). The model's curvature stays `J'WJ`.
            Ok(at) => ObjectiveEvaluation {
                value: Some(at.cost),
                feasible: true,
                gradient: at.gradient,
                metric: Some(mantra_fit::chart_units::regularize_fixed_effect_metric(
                    at.gauss_newton.clone(),
                    self.cost.plan,
                    mantra_fit::FitConfig::default().metric_ridge,
                    "weighted residual cost's Gauss-Newton matrix",
                )?),
                hessian: Some(at.gauss_newton),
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

    /// A trial is decided on the value-only solve; only an accepted one is solved again with
    /// sensitivities, for the gradient and `J'WJ` the next step reads.
    fn trial_value(&mut self, natural: &[f64]) -> Option<Result<f64>> {
        Some(self.cost.value(natural))
    }
}

/// The fitted chart coordinates and the trust region's record.
pub struct WrcOptimum {
    pub coordinates: Vec<f64>,
    pub converged: bool,
    pub reason: Option<WrcStopReason>,
    pub detail: Option<String>,
    pub gradient_norm: Option<f64>,
    pub iterations: Vec<RtrCoreIteration>,
    pub line_search_iterations: Vec<WrcLineSearchIteration>,
}

impl WrcOptimum {
    /// The iterations its optimizer ran, whichever it was.
    pub fn iteration_count(&self) -> usize {
        self.iterations.len() + self.line_search_iterations.len()
    }
}

/// Why the cost's optimizer stopped: `rtr`'s reasons, and a line search's (issue #329).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WrcStopReason {
    /// The gradient test, or the declared predicted-decrease test, held.
    GradientTolerance,
    ObjectivePlateau,
    /// `rtr`: the radius collapsed with no accepted step.
    RadiusCollapsed,
    MaxIterations,
    NotDifferentiable,
    InfeasibleStart,
    /// A line search accepted no step the cost could tell from its own error.
    NoiseFloor,
    /// A line search accepted no step, with the gradient outside the plateau bound.
    NoStep,
    /// A line search accepted a point whose derivatives could not be computed, and ended at the
    /// point before it.
    StoppedAtAcceptedPoint,
}

impl From<RtrCoreReason> for WrcStopReason {
    fn from(reason: RtrCoreReason) -> Self {
        match reason {
            RtrCoreReason::GradientTolerance => Self::GradientTolerance,
            RtrCoreReason::ObjectivePlateau => Self::ObjectivePlateau,
            RtrCoreReason::RadiusCollapsed => Self::RadiusCollapsed,
            RtrCoreReason::MaxIterations => Self::MaxIterations,
            RtrCoreReason::NotDifferentiable => Self::NotDifferentiable,
            RtrCoreReason::InfeasibleStart => Self::InfeasibleStart,
        }
    }
}

impl From<ObjectiveLineSearchStop> for WrcStopReason {
    fn from(stop: ObjectiveLineSearchStop) -> Self {
        match stop {
            ObjectiveLineSearchStop::GradientTolerance => Self::GradientTolerance,
            ObjectiveLineSearchStop::ObjectivePlateau => Self::ObjectivePlateau,
            ObjectiveLineSearchStop::NoiseFloor => Self::NoiseFloor,
            ObjectiveLineSearchStop::NoStep => Self::NoStep,
            ObjectiveLineSearchStop::StoppedAtAcceptedPoint => Self::StoppedAtAcceptedPoint,
            ObjectiveLineSearchStop::MaxIterations => Self::MaxIterations,
        }
    }
}

/// One iteration of a line-search optimizer on the cost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WrcLineSearchIteration {
    pub iteration: usize,
    /// The cost at the iteration's start.
    pub value: f64,
    /// The gradient norm the optimizer's own test reads (Euclidean in the chart; under the
    /// metric for `rbfgs`).
    pub gradient_norm: f64,
    /// The accepted step length along the direction; zero where none was accepted.
    pub step: f64,
    /// Why no step was accepted, where a trial could not be evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection: Option<String>,
}

/// Whether the cost can be fitted by `optimizer`: its own trust region, `rtr`, or one of the
/// catalog's line-search optimizers run on it (issue #329).
pub fn fits_residual_cost(optimizer: OptimizerKind) -> bool {
    optimizer == OptimizerKind::Rtr || is_line_search_optimizer(optimizer)
}

/// What stops the cost's trust region: the request's iteration budget and its optional
/// predicted-decrease test.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WrcStopping {
    pub max_iterations: Option<usize>,
    /// Converged where `g' G^-1 g / 2` is below it (`QspCalibrationRequest::
    /// predicted_decrease_tolerance`).
    pub predicted_decrease_tolerance: Option<f64>,
}

impl WrcStopping {
    /// The trust region's configuration: `g' G^-1 g / 2 < t` is its own test on the metric
    /// gradient norm at `sqrt(2 t)`.
    fn config(&self) -> RtrCoreConfig {
        let mut config = RtrCoreConfig::default();
        if let Some(max_iterations) = self.max_iterations {
            config.max_iterations = max_iterations;
        }
        if let Some(tolerance) = self.predicted_decrease_tolerance {
            config.gradient_tolerance = (2.0 * tolerance).sqrt();
        }
        config
    }
}

/// Minimizes the cost from the chart coordinates `start` by `optimizer`: its own trust region,
/// `rtr`, or a catalog line-search optimizer under the same budget and the same declared stop test
/// (`g' G^-1 g / 2 < t` under the cost's metric), its trials decided on the same value-only solve.
pub fn minimize(
    cost: &WeightedResidualCost<'_>,
    start: &[f64],
    stopping: &WrcStopping,
    optimizer: OptimizerKind,
    conventional: Option<&mantra_fit::StepGeometry>,
) -> Result<WrcOptimum> {
    if optimizer != OptimizerKind::Rtr {
        if !is_line_search_optimizer(optimizer) {
            return Err(refuse_optimizer(optimizer));
        }
        if conventional.is_some() {
            return Err(MantraError::Validation(format!(
                "trust_region_step = conventional has no effect under {}: only rtr takes a \
                 trust-region step it can replace (issue #413)",
                optimizer.spec().name
            )));
        }
        let defaults = RtrCoreConfig::default();
        let config = mantra_fit::FitConfig {
            max_iterations: stopping.max_iterations.unwrap_or(defaults.max_iterations),
            gradient_tolerance: defaults.gradient_tolerance,
            ..mantra_fit::FitConfig::default()
        };
        let result = minimize_by_line_search(
            &mut Objective { cost },
            start,
            optimizer,
            &config,
            stopping.predicted_decrease_tolerance,
        )?;
        return Ok(WrcOptimum {
            coordinates: result.natural,
            converged: result.converged,
            reason: Some(result.stop.into()),
            detail: None,
            gradient_norm: Some(result.metric_gradient_norm).filter(|norm| norm.is_finite()),
            iterations: Vec::new(),
            line_search_iterations: result
                .iterations
                .into_iter()
                .map(|entry| WrcLineSearchIteration {
                    iteration: entry.iteration,
                    value: entry.objective,
                    gradient_norm: entry.gradient_norm,
                    step: entry.step,
                    rejection: entry.rejection_detail,
                })
                .collect(),
        });
    }
    let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
        dimension: start.len(),
    }]);
    let point = ProductPoint::from_coordinates(&manifold, start)?;
    let config = stopping.config();
    let core_step = match conventional {
        Some(geometry) => CoreStep::Conventional(geometry),
        None => CoreStep::Riemannian,
    };
    let result = minimize_on_manifold_with(
        &manifold,
        &mut Objective { cost },
        &point,
        &config,
        core_step,
    )?;
    Ok(WrcOptimum {
        coordinates: result.natural,
        converged: result.converged,
        reason: Some(result.reason.into()),
        detail: result.detail,
        gradient_norm: Some(result.gradient_norm).filter(|norm| norm.is_finite()),
        iterations: result.iterations,
        line_search_iterations: Vec::new(),
    })
}

/// The refusal of an optimizer the cost cannot be fitted by.
pub fn refuse_optimizer(optimizer: OptimizerKind) -> MantraError {
    MantraError::Unsupported(format!(
        "{WEIGHTED_RESIDUAL_COST_NAME} is fitted by its own trust region, `{WRC_OPTIMIZER}`, or by          a catalog line-search optimizer (euclidean, fisher, natural-gradient, bfgs, lbfgs,          rbfgs), not `{}`",
        optimizer.spec().name
    ))
}

/// The conventional trust region's box and units over the cost's chart (issue #413), read at the
/// package's values, or `None` for `rtr`'s own step.
pub fn conventional_geometry(
    cost: &WeightedResidualCost<'_>,
    step: &mantra_fit::TrustRegionStep,
) -> Result<Option<mantra_fit::StepGeometry>> {
    match step {
        mantra_fit::TrustRegionStep::Riemannian => Ok(None),
        mantra_fit::TrustRegionStep::Conventional(request) => {
            let chart = CostChart { plan: cost.plan };
            mantra_fit::resolve_geometry(&chart, cost.plan, request).map(Some)
        }
    }
}

/// The cost's chart, which a population search resolves its box against: the plan's estimated
/// chart coordinates only, the residual parameters it does not read left out.
struct CostChart<'a> {
    plan: &'a ExecutableModelPlan,
}

impl SearchChart for CostChart<'_> {
    fn chart_coordinates(&self) -> Result<Vec<ChartCoordinate>> {
        Ok(self
            .plan
            .chart_coordinates(&[mantra_model::chart_coordinate::ChartBlock::Fixed]))
    }
    fn coordinates(&self) -> Result<Vec<f64>> {
        Ok(self.plan.fixed_coordinates())
    }
    fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        self.plan.with_free_fixed_coordinates(coordinates)
    }
    fn chart_units(&self, plan: &ExecutableModelPlan) -> Result<Vec<ChartUnit>> {
        Ok(mantra_fit::chart_units::fixed_chart_units(plan))
    }
}

/// A candidate's score: the cost at the point, cold, or a failed candidate with its reason. A
/// failed replicate fails the candidate, which is never given a value.
/// A local fit of the cost from a point of an eSS search: [`minimize`] from that point, its end
/// read back in the search's coordinates and its cost evaluated there.
struct CostLocalSolver<'a, 'b> {
    cost: &'b WeightedResidualCost<'a>,
    space: &'b SearchSpace,
    stopping: WrcStopping,
    optimizer: OptimizerKind,
    conventional: Option<&'b mantra_fit::StepGeometry>,
}

impl LocalSolver for CostLocalSolver<'_, '_> {
    fn solve(&self, start: &[f64]) -> LocalSolve {
        let fitted = minimize(
            self.cost,
            &self.space.full(start),
            &self.stopping,
            self.optimizer,
            self.conventional,
        )
        .and_then(|optimum| {
            self.cost
                .evaluate(&optimum.coordinates)
                .map(|at| (optimum, at))
        });
        match fitted {
            Ok((optimum, at)) => LocalSolve {
                point: Some(
                    self.space
                        .plan_index
                        .iter()
                        .map(|&i| optimum.coordinates[i])
                        .collect(),
                ),
                objective: Some(at.cost),
                converged: optimum.converged,
                iterations: optimum.iteration_count(),
                failure: None,
            },
            Err(error) => LocalSolve {
                point: None,
                objective: None,
                converged: false,
                iterations: 0,
                failure: Some(error.to_string()),
            },
        }
    }

    fn name(&self) -> String {
        self.optimizer.spec().name.to_string()
    }
}

struct CostSearch<'a, 'b> {
    cost: &'b WeightedResidualCost<'a>,
    space: &'b SearchSpace,
}

impl CostSearch<'_, '_> {
    /// A candidate's evaluation from its replicates' costs.
    fn scored(&self, values: Result<Vec<Result<f64>>>) -> Evaluation {
        let failed = |reason: FailureReason, detail: String| CandidateOutcome::Failed {
            reason,
            detail,
            unconverged_blocks: Vec::new(),
        };
        let subjects = self.cost.population.subjects.len() as u64;
        let outcome = match values {
            Err(error) => failed(FailureReason::EvaluationError, error.to_string()),
            Ok(costs) => {
                let mut scored = Vec::with_capacity(costs.len());
                let mut failure = None;
                for (outcome, subject) in costs.into_iter().zip(&self.cost.population.subjects) {
                    match outcome {
                        Ok(cost) => scored.push(cost),
                        Err(error) => {
                            failure = Some(format!("{}: {error}", subject.subject.0));
                            break;
                        }
                    }
                }
                match failure {
                    Some(detail) => failed(FailureReason::SubjectFailure, detail),
                    None => {
                        let mut total = Accumulator::scalar(self.cost.policy.execution.reduction());
                        for cost in &scored {
                            total.add(cost);
                        }
                        let value = total.finish();
                        if value.is_finite() {
                            CandidateOutcome::Finite { value }
                        } else {
                            failed(FailureReason::NonfiniteValue, format!("{value}"))
                        }
                    }
                }
            }
        };
        Evaluation {
            outcome,
            work: Work {
                evaluated: true,
                subject_evaluations: subjects,
                mode_iterations: 0,
            },
        }
    }
}

impl SearchObjective for CostSearch<'_, '_> {
    /// A score reads no derivative: the value-only solve (`subject_values`).
    fn evaluate(&self, point: &[f64]) -> Evaluation {
        self.scored(self.cost.subject_values(&self.space.full(point)))
    }

    fn evaluates_together(&self) -> bool {
        mantra_engine::ode_batch::is_installed()
    }

    fn evaluate_together(&self, points: &[Vec<f64>]) -> Result<Vec<Evaluation>> {
        let full: Vec<Vec<f64>> = points.iter().map(|point| self.space.full(point)).collect();
        let values = self.cost.subject_values_together(&full)?;
        Ok(values.into_iter().map(|v| self.scored(v)).collect())
    }

    fn name(&self) -> String {
        WEIGHTED_RESIDUAL_COST_NAME.into()
    }
}

/// A population search of the cost and its polish by the cost's own trust region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WrcSearch {
    /// The search's report: every candidate, failed ones in its denominators with their reasons.
    #[schemars(with = "serde_json::Value")]
    pub report: GlobalSearchReport,
    /// One local fit per polished start, best-scored first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polish: Vec<WrcPolishFit>,
    /// The polish fit reported, by its index in `polish`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported: Option<usize>,
    /// Converged polish fits elsewhere whose cost agrees with the reported one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alternative_optima: Vec<usize>,
    /// Converged polish fits that reached the reported optimum again.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub same_optimum: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WrcPolishFit {
    /// The candidate it started from, by its id in the search's archive.
    pub candidate: u64,
    /// The start's score.
    pub start_cost: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converged: Option<bool>,
    /// Why its optimizer stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<WrcStopReason>,
    /// Its metric gradient norm `sqrt(g' G^-1 g)` where it stopped; half its square is the
    /// decrease a further full step predicts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_norm: Option<f64>,
    /// The iterations its optimizer ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// The fitted point in the searched coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
}

/// Runs the declared search on the cost and polishes from its best-scored starts (or basin
/// representatives) with the cost's own trust region; a failed start is never polished. Without a
/// polish the search's best candidate is the result, converged only on a declared stop test.
pub fn search(
    cost: &WeightedResidualCost<'_>,
    request: &GlobalSearchRequest,
    stopping: &WrcStopping,
    conventional: Option<&mantra_fit::StepGeometry>,
) -> Result<(WrcOptimum, WrcSearch)> {
    request.validate()?;
    if let Some(polish) = &request.polish {
        if !fits_residual_cost(polish.optimizer) {
            return Err(refuse_optimizer(polish.optimizer));
        }
    }
    let chart = CostChart { plan: cost.plan };
    let space = SearchSpace::resolve(&chart, cost.plan, request, 0.0)?;
    // eSS's local fits (issue #418, experimental) are the cost's own fits from a point of the
    // search, under the local spec's optimizer and iteration budget and the request's stop test.
    let local = match &request.algorithm {
        SearchAlgorithm::Ess(spec) => match &spec.local {
            Some(local) => {
                if !fits_residual_cost(local.optimizer) {
                    return Err(refuse_optimizer(local.optimizer));
                }
                Some(CostLocalSolver {
                    cost,
                    space: &space,
                    stopping: WrcStopping {
                        max_iterations: Some(local.max_iterations),
                        predicted_decrease_tolerance: stopping.predicted_decrease_tolerance,
                    },
                    optimizer: local.optimizer,
                    conventional,
                })
            }
            None => None,
        },
        _ => None,
    };
    let outcome = search_with_local(
        &CostSearch {
            cost,
            space: &space,
        },
        &space,
        request,
        SearchOptions {
            threads: cost.policy.num_threads,
            record_steps: false,
        },
        local.as_ref().map(|solver| solver as &dyn LocalSolver),
    )?;
    let report = outcome.report;
    let Some(polish) = &request.polish else {
        let coordinates = space.full(&report.best.point);
        return Ok((
            WrcOptimum {
                coordinates,
                converged: outcome.converged,
                reason: None,
                detail: Some(format!(
                    "the search's best candidate, unpolished; it stopped on {}",
                    report.stop.label()
                )),
                gradient_norm: None,
                iterations: Vec::new(),
                line_search_iterations: Vec::new(),
            },
            WrcSearch {
                report,
                polish: Vec::new(),
                reported: None,
                alternative_optima: Vec::new(),
                same_optimum: Vec::new(),
            },
        ));
    };
    let representatives = polish_representatives(request, &report, polish);
    // The polishes are independent fits, each from its own start, so they run side by side on
    // the policy's threads, each fit's experiments on its worker's share of them: a fit's value
    // depends on neither, and the results come back in representative order.
    let polished = mantra_exec::map_outer(
        Axis::Candidate,
        cost.policy.num_threads,
        representatives.len(),
        |k| {
            minimize(
                cost,
                &space.full(&representatives[k].point),
                stopping,
                polish.optimizer,
                conventional,
            )
            .and_then(|optimum| cost.evaluate(&optimum.coordinates).map(|at| (optimum, at)))
        },
    )?;
    let mut optima = Vec::new();
    let mut fits = Vec::new();
    for (representative, fitted) in representatives.iter().zip(polished) {
        match fitted {
            Ok((optimum, at)) => {
                fits.push(WrcPolishFit {
                    candidate: representative.id,
                    start_cost: representative.value,
                    converged: Some(optimum.converged),
                    reason: optimum.reason,
                    gradient_norm: optimum.gradient_norm,
                    iterations: Some(optimum.iteration_count()),
                    cost: Some(at.cost),
                    point: Some(
                        space
                            .plan_index
                            .iter()
                            .map(|&i| optimum.coordinates[i])
                            .collect(),
                    ),
                    failure: None,
                });
                optima.push(Some(optimum));
            }
            Err(error) => {
                fits.push(WrcPolishFit {
                    candidate: representative.id,
                    start_cost: representative.value,
                    converged: None,
                    reason: None,
                    gradient_norm: None,
                    iterations: None,
                    cost: None,
                    point: None,
                    failure: Some(error.to_string()),
                });
                optima.push(None);
            }
        }
    }
    let summaries: Vec<PolishSummary<'_>> = fits
        .iter()
        .map(|fit| PolishSummary {
            fit: fit.converged.zip(fit.cost),
            point: fit.point.as_deref(),
        })
        .collect();
    let selection = select_polished(&summaries, request, polish, &space);
    let optimum = match selection.reported {
        Some(k) => optima[k].take().expect("a reported polish fit returned"),
        None => WrcOptimum {
            coordinates: space.full(&report.best.point),
            converged: false,
            reason: None,
            detail: Some(format!(
                "every one of the {} polish fits failed, so the search's best candidate is \
                 reported, unconverged",
                fits.len()
            )),
            gradient_norm: None,
            iterations: Vec::new(),
            line_search_iterations: Vec::new(),
        },
    };
    Ok((
        optimum,
        WrcSearch {
            report,
            polish: fits,
            reported: selection.reported,
            alternative_optima: selection.alternative_optima,
            same_optimum: selection.same_optimum,
        },
    ))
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
