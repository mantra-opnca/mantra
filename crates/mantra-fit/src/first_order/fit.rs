//! The first-order Fisher-Rao recovery step (issue #305): the natural-gradient step of the
//! `FirstOrderGaussianContinuous` objective in the metric of that objective's own full Fisher
//! information, scaled into a trust region of the same metric's norm.
//!
//! At an accepted point `q` with score `g` and applied metric `G` (the unmodified Fisher, or the
//! relative chart-unit repair below), the proposal is `p = -G^-1 g` and the step
//! `s = min(1, radius / |p|_G) p`, the minimizer of `m(s) = g's + s'Gs/2` in the ball
//! `|s|_G <= radius` (the model and the ball share one positive metric, so no general trust-region
//! solver is needed). `pred = -m(s)`, `ared = L(q) - L(R_q(s))` and `rho = ared / pred`, with
//! `R_q` the chart's own retraction (`chart::apply_coordinates`). A trial is eligible only with
//! `pred` positive and finite, its covariance above the pivot floor, and a complete finite
//! evaluation; the radius moves by the declared rules (`FisherRaoTrustRegionPolicy`).
//!
//! The metric is factored unmodified first, in chart units, and reported. Where it does not
//! factor with full rank it takes the repo's relative chart-unit ridge schedule
//! (`metric_spectrum::regularize`), never an absolute raw-unit ridge; a real-domain coordinate it
//! carries exactly no information on is refused by name; a covariance coordinate it does not
//! inform takes the random-effect information `(N/2) tr(S S)` its effects would carry if
//! observed, counted and named. Every trial is evaluated in full (value, exact score, Fisher) from
//! the one differentiated law, so an accepted trial's derivatives are the next iteration's.

use mantra_data::SegmentedPopulation;
use mantra_information::first_order_gaussian::GaussianLaw;
use mantra_information::linearization::LinearizationPoint;
use mantra_information::{
    FirstOrderBlock, FirstOrderEvaluation, FirstOrderInformationVariant, FirstOrderParameterLayout,
    FirstOrderWant,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result};

use super::objective::{
    validate_population_objective, FisherRaoStepControl, FisherRaoTrustRegionPolicy,
};
use super::result::{
    FirstOrderBudget, FirstOrderConditionalMode, FirstOrderFitResult, FirstOrderStop,
    FisherRaoIteration, FisherRaoMetricRecord, FisherRaoRefusal,
};
use crate::chart::{
    apply_coordinates, canonicalize_fixed_coordinates, covariance_pivot_refusal, read_coordinates,
    PIVOT_FLOOR_REFUSAL,
};
use crate::chart_units::{fixed_chart_units, frem_chart_units, omega_chart_units, ChartUnit};
use crate::coordinates::{JointCoordinates, ParameterBlockKind};
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::metric_assembly::RidgeSchedule;
use crate::{FitConfig, OptimizerKind};

const ENTRY_POINT: &str = "fit_first_order_gaussian";
const METRIC: &str = "first-order Fisher information";

/// The checked map between the first-order objective's coordinates
/// (`[free fixed; free residual; omega_log_cholesky]`) and the fitter's chart
/// (`JointCoordinates`), on one plan structure. Built only where the two name the same
/// coordinates in the same blocks, so a vector of one is never read as the other.
pub(crate) struct FirstOrderChartMap {
    template: JointCoordinates,
}

impl FirstOrderChartMap {
    pub(crate) fn new(
        plan: &ExecutableModelPlan,
        layout: &FirstOrderParameterLayout,
    ) -> Result<Self> {
        let template = read_coordinates(plan)?;
        for (kind, name) in [
            (ParameterBlockKind::GroupSigma { tier: 0 }, "Sigma_group"),
            (ParameterBlockKind::MixtureWeights, "mixture weight"),
        ] {
            if !template.block(kind).is_empty() {
                return Err(MantraError::Unsupported(format!(
                    "{ENTRY_POINT}: the first-order objective has no {name} coordinates, and this \
                     plan has some (issue #305)"
                )));
            }
        }
        let theta = template.layout();
        for (block, kind, labels) in [
            (
                FirstOrderBlock::Fixed,
                ParameterBlockKind::Fixed,
                plan.free_fixed_coordinate_labels(),
            ),
            (
                FirstOrderBlock::Residual,
                ParameterBlockKind::Residual,
                plan.free_residual_coordinate_labels(),
            ),
            (
                FirstOrderBlock::Omega,
                ParameterBlockKind::Omega,
                plan.omega_free_coordinate_entries()
                    .into_iter()
                    .map(|(a, b)| format!("omega_log_cholesky_{a}_{b}"))
                    .collect(),
            ),
            (
                FirstOrderBlock::Frem,
                ParameterBlockKind::Frem,
                plan.frem_coordinate_labels(),
            ),
        ] {
            let span = layout.span(block);
            if span.is_empty() && theta.theta_range(kind).is_empty() && labels.is_empty() {
                continue;
            }
            if theta.theta_range(kind) != span || layout.parameters[span.clone()] != labels[..] {
                return Err(MantraError::Validation(format!(
                    "{ENTRY_POINT}: the first-order layout's {block:?} block {:?} ({:?}) is not \
                     the chart's {:?} ({:?})",
                    span,
                    &layout.parameters[span.clone()],
                    theta.theta_range(kind),
                    labels
                )));
            }
        }
        // The occasion and period tiers (issue #315), after Omega's in both.
        for (block, kind) in [
            (FirstOrderBlock::Pi, ParameterBlockKind::Pi),
            (FirstOrderBlock::Rho, ParameterBlockKind::Rho),
        ] {
            let (chart, law) = (theta.theta_range(kind), layout.span(block));
            if !(chart.is_empty() && law.is_empty()) && chart != law {
                return Err(MantraError::Validation(format!(
                    "{ENTRY_POINT}: the first-order layout's {block:?} block {:?} is not the \
                     chart's {:?}",
                    layout.span(block),
                    theta.theta_range(kind)
                )));
            }
        }
        if theta.theta_dimension() != layout.parameters.len() {
            return Err(MantraError::Validation(format!(
                "{ENTRY_POINT}: {} first-order coordinates for a {}-coordinate chart",
                layout.parameters.len(),
                theta.theta_dimension()
            )));
        }
        Ok(Self { template })
    }

    /// The plan's coordinates in the first-order objective's order.
    pub(crate) fn theta_of(&self, plan: &ExecutableModelPlan) -> Result<Vec<f64>> {
        Ok(read_coordinates(plan)?.to_theta_order_vec())
    }

    /// The plan at `theta`, through the chart's retraction (fixed coordinates canonicalized).
    pub(crate) fn plan_at(
        &self,
        plan: &ExecutableModelPlan,
        theta: &[f64],
    ) -> Result<(ExecutableModelPlan, Vec<f64>)> {
        let mut coordinates = self.template.with_theta_order_vec(theta);
        canonicalize_fixed_coordinates(plan, coordinates.fixed_mut());
        crate::chart::canonicalize_residual_coordinates(
            plan,
            coordinates.block_mut(crate::ParameterBlockKind::Residual),
        );
        let canonical = coordinates.to_theta_order_vec();
        Ok((apply_coordinates(plan, &coordinates)?, canonical))
    }
}

/// The units of the first-order coordinates, in their order.
fn theta_units(plan: &ExecutableModelPlan, layout: &FirstOrderParameterLayout) -> Vec<ChartUnit> {
    let mut units = fixed_chart_units(plan);
    units.extend(vec![
        ChartUnit::ONE;
        layout.span(FirstOrderBlock::Residual).len()
    ]);
    units.extend(omega_chart_units(plan));
    units.extend(frem_chart_units(plan));
    // An occasion-level plan's Pi and Rho (issue #315), in units of their own variances.
    if !layout.span(FirstOrderBlock::Pi).is_empty() {
        units.extend(crate::chart_units::tier_chart_units(
            &plan.free_pi_matrix(),
            plan.pi_free_coordinate_entries(),
        ));
    }
    if !layout.span(FirstOrderBlock::Rho).is_empty() {
        units.extend(crate::chart_units::tier_chart_units(
            &plan.free_rho_matrix(),
            plan.rho_free_coordinate_entries(),
        ));
    }
    units
}

/// One evaluated point of the episode: the law's evaluation and, under a population prior
/// (issue #202), the objective the episode minimizes, its score and its metric: the law's plus
/// the prior's value, gradient and positive semidefinite metric.
struct Point {
    plan: ExecutableModelPlan,
    theta: Vec<f64>,
    evaluation: FirstOrderEvaluation,
    /// The prior's value, gradient and metric at `theta`; `None` without a prior.
    prior: Option<(f64, Vec<f64>, Vec<Vec<f64>>)>,
    score: Vec<f64>,
    fisher: Vec<Vec<f64>>,
}

impl Point {
    fn new(
        plan: ExecutableModelPlan,
        theta: Vec<f64>,
        evaluation: FirstOrderEvaluation,
        prior: Option<&crate::population_prior::BoundPopulationPrior>,
    ) -> Result<Self> {
        let mut score = evaluation.score.clone().unwrap_or_default();
        let mut fisher = evaluation
            .fisher
            .as_ref()
            .map(|f| f.values.clone())
            .unwrap_or_default();
        let prior = match prior {
            Some(prior) if !score.is_empty() => {
                let term = prior.term(&theta)?;
                let mut metric = vec![vec![0.0; theta.len()]; theta.len()];
                prior.add_metric(&theta, &mut metric)?;
                for (value, add) in score.iter_mut().zip(&term.gradient) {
                    *value += add;
                }
                for (row, add_row) in fisher.iter_mut().zip(&metric) {
                    for (value, add) in row.iter_mut().zip(add_row) {
                        *value += add;
                    }
                }
                Some((term.value, term.gradient, metric))
            }
            _ => None,
        };
        Ok(Self {
            plan,
            theta,
            evaluation,
            prior,
            score,
            fisher,
        })
    }

    /// The law's own value.
    fn likelihood(&self) -> f64 {
        self.evaluation
            .value
            .expect("a point is a complete evaluation")
    }

    fn value(&self) -> f64 {
        match &self.prior {
            Some((prior, _, _)) => self.likelihood() + prior,
            None => self.likelihood(),
        }
    }

    fn score(&self) -> &[f64] {
        &self.score
    }

    fn fisher(&self) -> &[Vec<f64>] {
        &self.fisher
    }

    /// The law's own Fisher information, without the prior's metric.
    fn law_fisher(&self) -> &[Vec<f64>] {
        &self
            .evaluation
            .fisher
            .as_ref()
            .expect("a full evaluation")
            .values
    }
}

/// Why a trial produced no point.
struct TrialRefusal {
    refusal: FisherRaoRefusal,
    detail: String,
}

/// The applied metric at a point, or why there is none.
struct AppliedMetric {
    metric: mantra_manifolds::MetricTensor,
    record: FisherRaoMetricRecord,
}

struct Episode<'a> {
    base: &'a ExecutableModelPlan,
    /// The plan the caller named and the single-level form `base` is of it, for a group-level plan
    /// (issue #494); coordinates and results are named by the first.
    grouped: Option<(&'a ExecutableModelPlan, &'a OccasionReplicas)>,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a FitConfig,
    rules: FisherRaoTrustRegionPolicy,
    law: GaussianLaw,
    variant: FirstOrderInformationVariant,
    map: FirstOrderChartMap,
    layout: FirstOrderParameterLayout,
    floor: f64,
    evaluations: usize,
    pivot_refusals: usize,
    /// The fit's population prior (issue #202), in the law's theta order.
    prior: Option<crate::population_prior::BoundPopulationPrior>,
}

impl Episode<'_> {
    fn evaluate(&mut self, plan: &ExecutableModelPlan) -> Result<FirstOrderEvaluation> {
        self.evaluations += 1;
        mantra_information::first_order_gaussian::gaussian_law_evaluation(
            plan,
            self.population,
            self.law,
            self.variant,
            FirstOrderWant::ValueScoreFisher,
            self.policy,
        )
    }

    fn trial(&mut self, theta: &[f64]) -> std::result::Result<Point, TrialRefusal> {
        let (plan, theta) = self
            .map
            .plan_at(self.base, theta)
            .map_err(|error| TrialRefusal {
                refusal: FisherRaoRefusal::RetractionFailed,
                detail: error.to_string(),
            })?;
        match covariance_pivot_refusal(&plan, self.floor) {
            Ok(None) => {}
            Ok(Some(detail)) => {
                self.pivot_refusals += 1;
                return Err(TrialRefusal {
                    refusal: FisherRaoRefusal::CovariancePivotFloor,
                    detail,
                });
            }
            Err(error) => {
                return Err(TrialRefusal {
                    refusal: FisherRaoRefusal::RetractionFailed,
                    detail: error.to_string(),
                })
            }
        }
        let evaluation = self.evaluate(&plan).map_err(|error| TrialRefusal {
            refusal: FisherRaoRefusal::IncompleteEvaluation,
            detail: error.to_string(),
        })?;
        if !evaluation.is_complete() {
            let detail = evaluation
                .failures
                .iter()
                .map(|f| format!("{}: {}", f.subject.0, f.message))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(TrialRefusal {
                refusal: FisherRaoRefusal::IncompleteEvaluation,
                detail,
            });
        }
        let point = Point::new(plan, theta, evaluation, self.prior.as_ref()).map_err(|error| {
            TrialRefusal {
                refusal: FisherRaoRefusal::IncompleteEvaluation,
                detail: error.to_string(),
            }
        })?;
        if !point.value().is_finite() {
            return Err(TrialRefusal {
                refusal: FisherRaoRefusal::NonFiniteTrialObjective,
                detail: format!("objective {}", point.value()),
            });
        }
        Ok(point)
    }

    /// The applied metric at `point` (see the module doc).
    fn metric(&self, point: &Point) -> Result<AppliedMetric> {
        let units = theta_units(&point.plan, &self.layout);
        let mut values = point.fisher().to_vec();
        crate::chart_units::require_informed_own_entries(
            &values,
            &units,
            &self.layout.parameters,
            METRIC,
        )?;
        let omega = self.layout.span(FirstOrderBlock::Omega);
        let mut replaced = Vec::new();
        if !omega.is_empty() {
            let block: Vec<Vec<f64>> = values[omega.clone()]
                .iter()
                .map(|row| row[omega.clone()].to_vec())
                .collect();
            let uninformed =
                crate::metric_blocks::uninformed_coordinates(&block, &units[omega.clone()]);
            if !uninformed.is_empty() {
                let lifted = crate::metric_blocks::covariance_random_effect_information(
                    point.plan.free_omega_lower()?,
                    self.population.subjects.len(),
                );
                for c in uninformed {
                    values[omega.start + c][omega.start + c] = lifted[c];
                    replaced.push(self.layout.parameters[omega.start + c].clone());
                }
            }
        }
        let schedule = RidgeSchedule::fit_metric(self.config.metric_ridge);
        let regularized = crate::metric_spectrum::regularize(
            METRIC,
            self.layout.parameters.clone(),
            values,
            &units,
            None,
            schedule.initial,
            schedule.multiplier,
            schedule.attempts,
        )?;
        let spectrum = &regularized.spectrum;
        Ok(AppliedMetric {
            metric: regularized.metric,
            record: FisherRaoMetricRecord {
                unmodified_outcome: spectrum.outcome,
                numerical_rank: spectrum.numerical_rank,
                dimension: spectrum.directions.len(),
                smallest_eigenvalue: spectrum.weakest().eigenvalue,
                condition_number: spectrum.condition_number,
                relative_ridge: regularized.ridge,
                random_effect_information_coordinates: replaced,
            },
        })
    }

    fn budget_left(&self) -> bool {
        self.evaluations < self.rules.max_evaluations
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        sum += x * y;
    }
    sum
}

fn quadratic(matrix: &[Vec<f64>], a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (i, row) in matrix.iter().enumerate() {
        sum += a[i] * dot(row, b);
    }
    sum
}

/// The objective's declared resolution at `value`.
fn resolution(value: f64) -> f64 {
    1e-12 * value.abs().max(1.0)
}

/// Fits `initial`'s fixed effects, residual parameters and Omega to the
/// `FirstOrderGaussianContinuous` objective by the first-order Fisher-Rao recovery step (see the
/// module doc). `config.population_objective` must declare that objective. A start that cannot
/// be evaluated is a result with stop `evaluation_failure`, never a silent drop; a plan the
/// objective is not defined on is refused by name.
pub fn fit_first_order_gaussian(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<FirstOrderFitResult> {
    validate_population_objective(OptimizerKind::FullFisherRaoTrustRegion, config)?;
    // The law at `eta = 0` has the records' joint covariance under process noise and a FREM plan's
    // covariates (issue #494); the others linearize records that are independent given eta, and a
    // joint block's covariate rows are no part of them.
    let at_zero = config
        .population_objective
        .first_order_law()
        .is_some_and(|(law, _)| law == GaussianLaw::Linearized(LinearizationPoint::Zero));
    if !at_zero {
        let name = config.population_objective.name(config);
        mantra_engine::sde_kalman::refuse(initial, &name)?;
        mantra_engine::reject_frem_covariate_density(initial, &name)?;
    }
    crate::population_prior::require_read_by(config, ENTRY_POINT)?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::FullFisherRaoTrustRegion,
        initial,
        config,
        ENTRY_POINT,
    )?;
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    // The first-order law at zero linearizes every occasion's kappa too (issue #315); the
    // conditional and prior-moment laws are single-level.
    let structure = mantra_engine::latent_structure(initial, ENTRY_POINT)?;
    if !OptimizerKind::FullFisherRaoTrustRegion
        .spec()
        .latent_structures
        .contains(&structure)
    {
        crate::catalog::validate_plan_structure(initial, ENTRY_POINT)?;
    }
    crate::first_order::validate_population_objective_for(
        OptimizerKind::FullFisherRaoTrustRegion,
        config,
        structure,
    )?;
    mantra_engine::reject_non_subject_residual_effect_bindings(initial, ENTRY_POINT)?;
    let (law, variant) = config
        .population_objective
        .first_order_law()
        .expect("checked by validate_population_objective");
    // Issue #494: the independent units of a group-level plan are its groups, so its law is that of
    // the single-level form whose subjects they are, over the plan's own coordinates.
    if initial.group_chain.is_empty() {
        return fit_law(None, initial, population, policy, config, law, variant);
    }
    let form =
        OccasionReplicas::of(initial, population, policy, ENTRY_POINT)?.ok_or_else(|| {
            MantraError::Validation(format!(
                "{ENTRY_POINT}: a group-level plan has no unit form"
            ))
        })?;
    mantra_engine::prepared::region(&form.population.subjects, policy.num_threads, || {
        fit_law(
            Some((initial, &form)),
            &form.plan,
            &form.population,
            policy,
            config,
            law,
            variant,
        )
    })?
}

fn fit_law(
    grouped: Option<(&ExecutableModelPlan, &OccasionReplicas)>,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
    law: GaussianLaw,
    variant: FirstOrderInformationVariant,
) -> Result<FirstOrderFitResult> {
    let rules = config.fisher_rao.clone().unwrap_or_default();
    let floor = config.covariance_pivot_floor()?;
    let mut layout = mantra_information::first_order_gaussian_layout(initial)?;
    let map = FirstOrderChartMap::new(initial, &layout)?;
    let named = grouped.map_or(initial, |(named, _)| named);
    if grouped.is_some() {
        let labels = crate::geometric_uncertainty::coordinate_labels_of(named)?;
        if labels.len() != layout.parameters.len() {
            return Err(MantraError::Validation(format!(
                "{ENTRY_POINT}: a group-level plan of {} coordinates has a unit form of {}",
                labels.len(),
                layout.parameters.len()
            )));
        }
        layout.parameters = labels;
    }
    let prior = crate::population_prior::bound_for(
        config,
        named,
        &crate::geometric_uncertainty::layout_of(named)?,
        crate::population_prior::VectorOrder::Theta,
    )?;
    let mut episode = Episode {
        base: initial,
        grouped,
        population,
        policy,
        config,
        rules,
        law,
        variant,
        layout,
        map,
        floor,
        evaluations: 0,
        pivot_refusals: 0,
        prior,
    };
    let start = episode.map.theta_of(initial)?;
    let (plan, theta) = episode.map.plan_at(initial, &start)?;
    let evaluation = episode.evaluate(&plan)?;
    if !evaluation.is_complete() || !evaluation.value.is_some_and(f64::is_finite) {
        let objective = evaluation.value.unwrap_or(f64::NAN);
        let mut diagnostics = vec![format!(
            "the FirstOrderGaussianContinuous objective could not be evaluated at the start: {} \
             of {} subjects failed",
            evaluation.failures.len(),
            evaluation.total_subjects
        )];
        diagnostics.extend(
            evaluation
                .failures
                .iter()
                .map(|f| format!("{}: {}", f.subject.0, f.message)),
        );
        return finish(
            &episode,
            plan,
            evaluation,
            objective,
            false,
            FirstOrderStop::EvaluationFailure,
            false,
            Vec::new(),
            None,
            diagnostics,
        );
    }
    let point = Point::new(plan, theta, evaluation, episode.prior.as_ref())?;
    run(episode, point)
}

#[allow(clippy::too_many_lines)]
fn run(mut episode: Episode<'_>, mut point: Point) -> Result<FirstOrderFitResult> {
    let config = episode.config;
    let rules = episode.rules.clone();
    let mut radius = rules.initial_radius;
    let mut trace = Vec::new();
    let mut inverse_hessian: Option<Vec<Vec<f64>>> = None;
    let dimension = point.theta.len();
    let mut stop = FirstOrderStop::BudgetExhausted {
        budget: FirstOrderBudget::Iterations,
    };
    let mut converged = false;
    for iteration in 0..config.max_iterations {
        if !episode.budget_left() {
            stop = FirstOrderStop::BudgetExhausted {
                budget: FirstOrderBudget::Evaluations,
            };
            break;
        }
        let objective = point.value();
        let score = point.score().to_vec();
        let applied = match episode.metric(&point) {
            Ok(applied) => applied,
            Err(error) if iteration == 0 => return Err(error),
            Err(error) => {
                trace.push(FisherRaoIteration {
                    iteration,
                    objective,
                    natural_gradient_norm: f64::NAN,
                    metric: FisherRaoMetricRecord {
                        unmodified_outcome: crate::MetricOutcome::RegularizedIndefinite,
                        numerical_rank: 0,
                        dimension,
                        smallest_eigenvalue: f64::NAN,
                        condition_number: None,
                        relative_ridge: f64::NAN,
                        random_effect_information_coordinates: Vec::new(),
                    },
                    radius: None,
                    step_norm: 0.0,
                    step_fraction: 0.0,
                    predicted_reduction: None,
                    actual_reduction: None,
                    ratio: None,
                    accepted: false,
                    refusal: None,
                    refusal_detail: Some(crate::result::rejection_detail(&error)),
                    evaluations: 0,
                });
                stop = FirstOrderStop::NoAdmissibleDirection;
                break;
            }
        };
        let natural = applied.metric.inverse_action(&score)?;
        let natural_norm = dot(&score, &natural).max(0.0).sqrt();
        if natural_norm < config.gradient_tolerance {
            converged = true;
            stop = FirstOrderStop::GeometricGradient;
            break;
        }
        let g_metric = applied.metric.values();
        let before = episode.evaluations;
        let mut record = FisherRaoIteration {
            iteration,
            objective,
            natural_gradient_norm: natural_norm,
            metric: applied.record.clone(),
            radius: None,
            step_norm: 0.0,
            step_fraction: 0.0,
            predicted_reduction: None,
            actual_reduction: None,
            ratio: None,
            accepted: false,
            refusal: None,
            refusal_detail: None,
            evaluations: 0,
        };
        match rules.step_control {
            FisherRaoStepControl::TrustRegion => {
                let fraction = (radius / natural_norm).min(1.0);
                let step: Vec<f64> = natural.iter().map(|p| -fraction * p).collect();
                let predicted = -(dot(&score, &step) + 0.5 * quadratic(g_metric, &step, &step));
                record.radius = Some(radius);
                record.step_fraction = fraction;
                record.step_norm = quadratic(g_metric, &step, &step).max(0.0).sqrt();
                record.predicted_reduction = Some(predicted);
                let mut accepted_point = None;
                if !predicted.is_finite() {
                    record.refusal = Some(FisherRaoRefusal::NonFinitePredictedReduction);
                } else if predicted <= 0.0 {
                    record.refusal = Some(FisherRaoRefusal::NonPositivePredictedReduction);
                } else {
                    let theta: Vec<f64> =
                        point.theta.iter().zip(&step).map(|(x, s)| x + s).collect();
                    match episode.trial(&theta) {
                        Ok(trial) => {
                            let actual = objective - trial.value();
                            let ratio = actual / predicted;
                            record.actual_reduction = Some(actual);
                            record.ratio = Some(ratio);
                            if ratio > rules.acceptance_ratio {
                                record.accepted = true;
                                accepted_point = Some((trial, actual, predicted));
                            } else {
                                record.refusal = Some(FisherRaoRefusal::PoorAgreement);
                            }
                        }
                        Err(refused) => {
                            record.refusal = Some(refused.refusal);
                            record.refusal_detail =
                                Some(crate::result::rejection_detail_text(&refused.detail));
                        }
                    }
                }
                // The declared radius rules.
                radius = match record.ratio {
                    Some(r) if r < rules.shrink_below => radius * rules.shrink_factor,
                    Some(r) if r > rules.grow_above && fraction < 1.0 => {
                        (radius * rules.grow_factor).min(rules.radius_max)
                    }
                    Some(_) => radius,
                    None => radius * rules.shrink_factor,
                };
                record.evaluations = episode.evaluations - before;
                trace.push(record);
                if let Some((trial, actual, predicted)) = accepted_point {
                    point = trial;
                    let tolerance = resolution(objective);
                    if actual.abs() <= tolerance && predicted.abs() <= tolerance {
                        converged = natural_norm
                            < config.gradient_tolerance * config.plateau_gradient_multiplier;
                        stop = FirstOrderStop::ObjectiveResolution;
                        break;
                    }
                }
                if radius < rules.radius_min {
                    stop = FirstOrderStop::RadiusExhausted;
                    break;
                }
            }
            FisherRaoStepControl::LineSearch | FisherRaoStepControl::ChartQuasiNewton => {
                let direction: Vec<f64> = match rules.step_control {
                    FisherRaoStepControl::LineSearch => natural.iter().map(|p| -p).collect(),
                    _ => {
                        let h = inverse_hessian.get_or_insert_with(|| identity(dimension));
                        h.iter().map(|row| -dot(row, &score)).collect()
                    }
                };
                let slope = dot(&score, &direction);
                let search =
                    crate::line_search::LineSearchPolicy::DESCENT.declared(&config.stopping);
                record.predicted_reduction = Some(-slope);
                let mut alpha = 1.0;
                let mut accepted_point = None;
                if !(slope.is_finite() && slope < 0.0) {
                    record.refusal = Some(if slope.is_finite() {
                        FisherRaoRefusal::NonPositivePredictedReduction
                    } else {
                        FisherRaoRefusal::NonFinitePredictedReduction
                    });
                } else {
                    for _ in 0..search.max_trials {
                        if !episode.budget_left() {
                            break;
                        }
                        let theta: Vec<f64> = point
                            .theta
                            .iter()
                            .zip(&direction)
                            .map(|(x, d)| x + alpha * d)
                            .collect();
                        match episode.trial(&theta) {
                            Ok(trial) => {
                                let actual = objective - trial.value();
                                if trial.value()
                                    <= objective + search.sufficient_decrease * alpha * slope
                                {
                                    record.actual_reduction = Some(actual);
                                    accepted_point = Some(trial);
                                    break;
                                }
                                record.refusal = Some(FisherRaoRefusal::InsufficientDecrease);
                            }
                            Err(refused) => {
                                record.refusal = Some(refused.refusal);
                                record.refusal_detail =
                                    Some(crate::result::rejection_detail_text(&refused.detail));
                            }
                        }
                        alpha *= search.backtrack;
                    }
                }
                record.evaluations = episode.evaluations - before;
                match accepted_point {
                    Some(trial) => {
                        let step: Vec<f64> = direction.iter().map(|d| alpha * d).collect();
                        record.accepted = true;
                        record.refusal = None;
                        record.refusal_detail = None;
                        record.step_fraction = alpha;
                        record.step_norm = quadratic(g_metric, &step, &step).max(0.0).sqrt();
                        if let Some(h) = inverse_hessian.as_mut() {
                            let gradient_change: Vec<f64> = trial
                                .score()
                                .iter()
                                .zip(&score)
                                .map(|(a, b)| a - b)
                                .collect();
                            bfgs_inverse_update(h, &step, &gradient_change);
                        }
                        let actual = record.actual_reduction.unwrap_or(0.0);
                        trace.push(record);
                        point = trial;
                        let tolerance = resolution(objective);
                        if actual.abs() <= tolerance && (alpha * slope).abs() <= tolerance {
                            converged = natural_norm
                                < config.gradient_tolerance * config.plateau_gradient_multiplier;
                            stop = FirstOrderStop::ObjectiveResolution;
                            break;
                        }
                    }
                    None => {
                        trace.push(record);
                        stop = FirstOrderStop::NoAdmissibleDirection;
                        break;
                    }
                }
            }
        }
    }
    let objective = point.value();
    let mut diagnostics = Vec::new();
    diagnostics.extend(crate::finalize::covariance_boundary_diagnostics(
        &point.plan,
    )?);
    if episode.pivot_refusals > 0 {
        diagnostics.push(format!(
            "{} trial points proposed a prior covariance that {PIVOT_FLOOR_REFUSAL} and were \
             refused (covariance_pivot_floor = {:e}); unless the episode converged, its point is at \
             that bound and not at a stationary point of the objective (issue #278)",
            episode.pivot_refusals, episode.floor
        ));
    }
    let spectrum = crate::metric_spectrum::spectrum_without_ridge(
        METRIC,
        episode.layout.parameters.clone(),
        point.fisher(),
        &theta_units(&point.plan, &episode.layout),
    )
    .ok();
    // A variance or residual scale whose coordinate the Fisher information does not inform, in
    // chart units, is collapsed: its value is not estimated by this objective.
    // Read from the law's own information: what the data identify, not what a prior holds.
    let units = theta_units(&point.plan, &episode.layout);
    let fisher = point.law_fisher().to_vec();
    for c in crate::metric_blocks::uninformed_coordinates(&fisher, &units) {
        let name = &episode.layout.parameters[c];
        if !episode.layout.span(FirstOrderBlock::Fixed).contains(&c) {
            diagnostics.push(format!(
                "the first-order Fisher information does not inform `{name}` in chart units at the \
                 last accepted point: a variance or residual scale has collapsed there, and its \
                 value is not estimated by this objective"
            ));
        }
    }
    if !converged {
        diagnostics.push(format!(
            "the first-order recovery episode stopped without converging ({}); its point is a \
             seed for a later stage only under an explicit continuation policy (issue #305)",
            stop.name()
        ));
    }
    let plan = point.plan;
    finish(
        &episode,
        plan,
        point.evaluation,
        objective,
        converged,
        stop,
        true,
        trace,
        spectrum,
        diagnostics,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish(
    episode: &Episode<'_>,
    plan: ExecutableModelPlan,
    mut evaluation: FirstOrderEvaluation,
    objective: f64,
    converged: bool,
    stop: FirstOrderStop,
    finite_accepted_point: bool,
    iterations: Vec<FisherRaoIteration>,
    metric_spectrum: Option<crate::MetricSpectrum>,
    boundary_diagnostics: Vec<String>,
) -> Result<FirstOrderFitResult> {
    let rules = episode.rules.clone();
    let mut boundary_diagnostics = boundary_diagnostics;
    let units = theta_units(&plan, &episode.layout);
    // A group-level plan is reported as itself, at the point its form reached.
    let reported = match episode.grouped {
        None => Ok(plan.clone()),
        Some((named, form)) => {
            evaluation
                .layout
                .parameters
                .clone_from(&episode.layout.parameters);
            if let Some(fisher) = &mut evaluation.fisher {
                fisher.parameters.clone_from(&episode.layout.parameters);
            }
            form.restored(&plan.model)
                .and_then(|model| named.with_model_values(model))
        }
    }?;
    // The episode's MAP target (issue #202): the law's value plus the prior, with its parts.
    let population_prior = match (&episode.prior, evaluation.value) {
        (Some(prior), Some(likelihood)) if finite_accepted_point => episode
            .map
            .theta_of(&plan)
            .and_then(|theta| prior.record(&theta, episode.law.objective_name(), likelihood))
            .map(Box::new)
            .map_err(|error| {
                boundary_diagnostics.push(format!(
                    "the population prior's record could not be formed at the fitted point: \
                     {error}"
                ))
            })
            .ok(),
        _ => None,
    };
    let uncertainty = match super::uncertainty::first_order_uncertainty(
        &reported,
        &evaluation,
        &episode.layout,
        &units,
        converged,
        population_prior.as_deref(),
    ) {
        Ok(uncertainty) => uncertainty,
        Err(error) => {
            boundary_diagnostics.push(format!(
                "the first-order law's uncertainty could not be computed at the fitted point: \
                 {error}"
            ));
            None
        }
    };
    let (conditional_modes, conditional_hessian_audit) =
        conditional_report(episode, &plan, &mut boundary_diagnostics);
    Ok(FirstOrderFitResult {
        // A Gaussian law of each subject's records jointly: its covariance couples records across
        // endpoints, so the law has no endpoint terms (issue #225).
        objective_decomposition: Some(Box::new(
            crate::objective_trace::FitObjectiveDecomposition::unavailable(
                episode.law.objective_name(),
                mantra_engine::objective_decomposition::UnavailableReason::JointGaussianLaw,
                "the law's covariance couples each subject's records across endpoints",
            ),
        )),
        optimizer: OptimizerKind::FullFisherRaoTrustRegion.name().into(),
        metric: format!(
            "{} ({} variant) of the {} law, unmodified where it factors with full rank, else \
             under the relative chart-unit ridge schedule; step control {}{}",
            METRIC,
            episode.variant.name(),
            episode.law.objective_name(),
            rules.step_control.name(),
            if episode.prior.is_some() {
                crate::population_prior::METRIC_NOTE
            } else {
                ""
            }
        ),
        step_control: rules.step_control,
        rules,
        held: (episode.grouped)
            .map_or(episode.base, |(named, _)| named)
            .held_parameter_request(),
        model: reported.model.clone(),
        objective,
        converged,
        stop,
        finite_accepted_point,
        iterations,
        evaluation,
        metric_spectrum,
        boundary_diagnostics,
        covariance_pivot_refusals: episode.pivot_refusals,
        evaluations: episode.evaluations,
        execution: (!episode.policy.execution.is_default())
            .then(|| episode.policy.execution.provenance()),
        uncertainty,
        uncertainty_not_requested: None,
        conditional_modes,
        conditional_hessian_audit,
        population_prior,
        single_level_form: episode.grouped.map(|(_, form)| form.note()),
    })
}

/// The conditional modes of a conditional law fit at its fitted point and their audit (issue
/// #271), from one `LaplaceContinuous`-search evaluation there (the search the law linearizes at;
/// its Laplace value is not read). Empty for the law at `eta = 0`, which has no modes.
fn conditional_report(
    episode: &Episode<'_>,
    plan: &ExecutableModelPlan,
    boundary_diagnostics: &mut Vec<String>,
) -> (
    Vec<FirstOrderConditionalMode>,
    Option<crate::ConditionalHessianAudit>,
) {
    if episode.law != GaussianLaw::Linearized(LinearizationPoint::ConditionalMode) {
        return (Vec::new(), None);
    }
    let policy = RuntimePolicy {
        capture_subject_failures: true,
        ..episode.policy.clone()
    };
    let evaluation = match mantra_engine::evaluate_population(plan, episode.population, &policy) {
        Ok(evaluation) => evaluation,
        Err(error) => {
            boundary_diagnostics.push(format!(
                "the conditional modes could not be evaluated at the fitted point: {error}"
            ));
            return (Vec::new(), None);
        }
    };
    let modes = evaluation
        .subjects
        .iter()
        .map(|subject| FirstOrderConditionalMode {
            subject: subject.subject.clone(),
            eta: subject.eta.clone(),
            converged: subject.converged,
        })
        .collect();
    let objective = episode.law.objective_name();
    let threshold = match episode.config.conditional_hessian_flag_below() {
        Ok(threshold) => threshold,
        Err(error) => {
            boundary_diagnostics.push(error.to_string());
            return (modes, None);
        }
    };
    let audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
                plan,
                episode.population,
                &policy,
                &evaluation,
            ),
            &crate::conditional_hessian_audit::AuditContext::single_level(
                plan,
                &policy,
                mantra_model::MarginalApproximation::LaplaceContinuous,
                objective,
                evaluation.failures.len(),
            ),
            threshold,
        ),
        boundary_diagnostics,
    );
    (modes, audit)
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// The BFGS update of an inverse Hessian approximation, skipped where the curvature condition
/// `s'y > 0` fails.
fn bfgs_inverse_update(h: &mut [Vec<f64>], s: &[f64], y: &[f64]) {
    let sy = dot(s, y);
    if !(sy.is_finite() && sy > 1e-12 * dot(s, s).sqrt() * dot(y, y).sqrt()) {
        return;
    }
    let n = s.len();
    let rho = 1.0 / sy;
    let hy: Vec<f64> = h.iter().map(|row| dot(row, y)).collect();
    let yhy = dot(y, &hy);
    for i in 0..n {
        for j in 0..n {
            h[i][j] += (1.0 + rho * yhy) * rho * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
        }
    }
}
