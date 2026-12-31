//! The line-search optimizers on occasion- and group-level plans (issue #314).
//!
//! A structured fitter's problem (`occasion_fit::OccasionProblem`,
//! `trust_region::LatentClosureProblem`) already evaluates a candidate against the exact
//! `LaplaceContinuous` objective of its joint latent effects, adopts it with its derivatives and
//! metric, and rolls back a refresh that fails. The trust-region loop (`trust_region.rs`) drives it
//! for `rtr`; this module drives the same problem with a direction and an Armijo backtracking
//! search, as the single-level optimizers do (`descent.rs`, `bfgs.rs`, `rbfgs.rs`), sharing their
//! search (`line_search::armijo_search`) and their quasi-Newton state (`bfgs::QuasiNewton`,
//! `rbfgs::RiemannianBfgs`). Every acceptance is the exact objective's, so a direction changes the
//! path to the optimum, never the optimum.
//!
//! Directions, by optimizer:
//! - `euclidean`: the chart gradient, scaled to at most unit length;
//! - `fisher`: the expected-information metric's natural gradient `G^-1 g`;
//! - `natural-gradient`: the metric's fixed-effect block for the fixed effects, and the diagonal of
//!   the fit's model Hessian (the exact conditional-term curvature plus the secant estimate of the
//!   log-determinant's) for every covariance and residual coordinate, the structured counterpart of
//!   the single-level optimizer's diagonal observed-curvature blocks;
//! - `bfgs`, `lbfgs`: Powell-damped quasi-Newton in the chart, whose first direction is the
//!   gradient scaled to at most unit length (issue #331, `bfgs::QuasiNewton`);
//! - `rbfgs`: Riemannian BFGS under the expected-information metric.
//!
//! The stops are the single-level line search's: the gradient test (the Euclidean chart norm, the
//! Riemannian one for `rbfgs`), the plateau test, a search that accepted nothing (at the objective's
//! resolution or not), the opt-in stop on a nearly singular conditional Hessian, the budget, and a
//! point whose derivatives could not be computed after it was accepted, where the problem stays at
//! the point it had and the fit ends there.

use crate::chart_units::ChartUnit;
use crate::episode::EpisodeStop;
use crate::line_search::{armijo_search, LineSearchPolicy, LineSearchTarget};
use crate::trust_region::{TrustRegionOutcome, TrustRegionProblem};
use crate::{FitConfig, FitIteration, IterationRejectionReason, OptimizerKind, PlateauObjective};
use mantra_engine::solve_cholesky;
use mantra_model::cholesky;
use mantra_types::{MantraError, Result};

/// What the structured line search reads from a problem beyond the trust-region contract.
pub(crate) trait StructuredLineSearchProblem: TrustRegionProblem {
    /// The predicted decrease below which the objective cannot tell a step from its own
    /// evaluation error (`generic_ode` solver error, issue #254; zero on every other kernel).
    fn line_search_noise_floor(&self) -> f64;
    /// How many leading coordinates of the point are fixed effects.
    fn fixed_effect_count(&self) -> usize;
    /// Each coordinate's chart unit at the current point (issue #278).
    fn chart_units(&self) -> Result<Vec<ChartUnit>>;
    /// What a report calls coordinate `index` of the point.
    fn coordinate_name(&self, index: usize) -> String {
        format!("chart coordinate {index}")
    }
    /// What each coordinate of the point moves, in the point's order; refused by a problem that
    /// does not step a plan's chart.
    fn chart_coordinates(&self) -> Result<Vec<mantra_model::chart_coordinate::ChartCoordinate>> {
        Err(no_plan_chart())
    }
    /// Whether a stop test the problem's caller declared holds at the current point: converged,
    /// recorded as the gradient test (a caller's objective's predicted-decrease test, issue
    /// #329). No structured fitter declares one.
    fn meets_declared_stop(&self) -> Result<bool> {
        Ok(false)
    }
}

/// Why a problem has no [`StructuredLineSearchProblem::chart_coordinates`].
pub(crate) fn no_plan_chart() -> MantraError {
    MantraError::Unsupported(
        "this fit steps coordinates that are not a plan's chart, so no request can name one".into(),
    )
}

/// The optimizers the structured line search runs.
pub(crate) fn is_structured_line_search(optimizer: OptimizerKind) -> bool {
    matches!(
        optimizer,
        OptimizerKind::Euclidean
            | OptimizerKind::Fisher
            | OptimizerKind::NaturalGradient
            | OptimizerKind::Bfgs
            | OptimizerKind::Lbfgs
            | OptimizerKind::Rbfgs
    )
}

/// Whether `optimizer` reads the problem's expected-information metric.
pub(crate) fn needs_expected_metric(optimizer: OptimizerKind) -> bool {
    matches!(
        optimizer,
        OptimizerKind::Fisher | OptimizerKind::NaturalGradient | OptimizerKind::Rbfgs
    )
}

/// The search over a structured problem: a trial is the problem's candidate, accepted on the
/// objective decrease the problem measures.
struct Target<'p, P> {
    problem: &'p mut P,
    /// Why the last trial that could not be evaluated failed, for the trace.
    last_error: Option<String>,
}

impl<P: StructuredLineSearchProblem> LineSearchTarget for Target<'_, P> {
    type Point = Vec<f64>;
    type Trial = P::Candidate;

    fn objective(&self) -> f64 {
        self.problem.objective()
    }
    fn noise_floor(&self) -> f64 {
        self.problem.line_search_noise_floor()
    }
    fn evaluate(&mut self, point: &Vec<f64>, _trial: usize) -> Option<P::Candidate> {
        match self.problem.evaluate(point.clone()) {
            Ok(candidate) => Some(candidate),
            Err(error) => {
                self.last_error = Some(crate::rejection_detail(&error));
                None
            }
        }
    }
    fn trial_objective(&self, trial: &P::Candidate) -> f64 {
        match self.problem.actual_reduction(trial) {
            Some(reduction) => self.problem.objective() - reduction,
            None => f64::NAN,
        }
    }
    fn accepts(&self, trial: &P::Candidate, threshold: f64) -> bool {
        let objective = self.trial_objective(trial);
        objective.is_finite() && objective <= threshold
    }
}

/// The direction state an optimizer carries between iterations.
enum Direction {
    Euclidean,
    Fisher,
    NaturalGradient,
    QuasiNewton(crate::bfgs::QuasiNewton),
    Riemannian(crate::rbfgs::RiemannianBfgs),
}

impl Direction {
    fn of(optimizer: OptimizerKind, dimension: usize) -> Result<Self> {
        Ok(match optimizer {
            OptimizerKind::Euclidean => Self::Euclidean,
            OptimizerKind::Fisher => Self::Fisher,
            OptimizerKind::NaturalGradient => Self::NaturalGradient,
            OptimizerKind::Bfgs => {
                Self::QuasiNewton(crate::bfgs::QuasiNewton::new(dimension, None))
            }
            OptimizerKind::Lbfgs => {
                Self::QuasiNewton(crate::bfgs::QuasiNewton::new(dimension, Some(10)))
            }
            OptimizerKind::Rbfgs => Self::Riemannian(crate::rbfgs::RiemannianBfgs::new(dimension)),
            other => {
                return Err(MantraError::Validation(format!(
                    "{} is not a line-search optimizer",
                    other.name()
                )))
            }
        })
    }
}

/// The Riemannian gradient `G^-1 g` at the problem's point and its norm under `G`.
fn riemannian_gradient(problem: &impl TrustRegionProblem) -> Result<(Vec<f64>, f64)> {
    let grad_riemann = solve_cholesky(problem.metric_factor(), problem.gradient())?;
    let norm =
        crate::rbfgs::riemannian_inner_product(problem.metric(), &grad_riemann, &grad_riemann)
            .abs()
            .sqrt();
    Ok((grad_riemann, norm))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The natural-gradient move `-M^-1 g` with `M` the metric's fixed-effect block and the model
/// Hessian's diagonal elsewhere (see the module doc).
fn natural_gradient_move<P: StructuredLineSearchProblem>(
    problem: &P,
    config: &FitConfig,
) -> Result<Vec<f64>> {
    let gradient = problem.gradient();
    let dimension = gradient.len();
    let fixed = problem.fixed_effect_count();
    let units = problem.chart_units()?;
    if units.len() != dimension {
        return Err(MantraError::Validation(format!(
            "the natural-gradient direction over {dimension} coordinates was given {} chart units",
            units.len()
        )));
    }
    let metric = problem.metric();
    let fixed_block: Vec<Vec<f64>> = metric[..fixed]
        .iter()
        .map(|row| row[..fixed].to_vec())
        .collect();
    let mut direction = if fixed == 0 {
        Vec::new()
    } else {
        let lower = cholesky(&fixed_block).map_err(|_| {
            MantraError::Numerical("the metric's fixed-effect block is not SPD".into())
        })?;
        solve_cholesky(&lower, &gradient[..fixed])?
    };
    let hessian = problem.hessian();
    let mut curvature = Vec::with_capacity(dimension - fixed);
    let mut unit = vec![0.0; dimension];
    for index in fixed..dimension {
        unit[index] = 1.0;
        curvature.push(hessian.apply(&unit)?[index]);
        unit[index] = 0.0;
    }
    direction.extend(crate::descent::diagonal_direction(
        &gradient[fixed..],
        &curvature,
        config.metric_ridge,
        &units[fixed..],
    ));
    Ok(direction.iter().map(|value| -value).collect())
}

/// Runs `optimizer` on `problem` from its current point to convergence, the end of the budget or a
/// stop (see the module doc). The problem must carry the expected-information metric where
/// [`needs_expected_metric`] says the optimizer reads it.
pub(crate) fn run_structured_line_search<P: StructuredLineSearchProblem>(
    problem: &mut P,
    config: &FitConfig,
    optimizer: OptimizerKind,
) -> Result<TrustRegionOutcome> {
    let dimension = problem.point().len();
    let mut direction_state = Direction::of(optimizer, dimension)?;
    let line_search = match direction_state {
        Direction::QuasiNewton(_) => LineSearchPolicy::QUASI_NEWTON,
        Direction::Euclidean
        | Direction::Fisher
        | Direction::NaturalGradient
        | Direction::Riemannian(_) => LineSearchPolicy::DESCENT,
    }
    .declared(&config.stopping);
    let riemannian = matches!(direction_state, Direction::Riemannian(_));
    let outcome =
        |converged: bool, stopped_at_noise_floor: bool, stop: EpisodeStop| TrustRegionOutcome {
            converged,
            stopped_at_noise_floor,
            stop,
        };

    for iteration in 0..config.max_iterations {
        crate::run_context::attempt_started();
        let gradient = problem.gradient().to_vec();
        let (grad_riemann, norm) = if riemannian {
            let (grad_riemann, norm) = riemannian_gradient(problem)?;
            (Some(grad_riemann), norm)
        } else {
            (None, dot(&gradient, &gradient).sqrt())
        };
        let objective_before = problem.objective();
        if norm < config.gradient_tolerance {
            problem.record(FitIteration {
                iteration,
                objective: objective_before,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            return Ok(outcome(true, false, EpisodeStop::Gradient));
        }
        if problem.meets_declared_stop()? {
            problem.record(FitIteration {
                iteration,
                objective: objective_before,
                gradient_norm: norm,
                step: 0.0,
                ..Default::default()
            });
            return Ok(outcome(true, false, EpisodeStop::Gradient));
        }
        if let Some(detail) =
            crate::conditional_hessian_audit::stop_detail(config, || problem.block_curvatures())
        {
            problem.record(crate::conditional_hessian_audit::stop_entry(
                iteration,
                objective_before,
                norm,
                None,
                detail,
            ));
            return Ok(outcome(false, false, EpisodeStop::ConditionalHessianStop));
        }

        let (p_k, g_dot_p) = match &mut direction_state {
            Direction::QuasiNewton(state) => state.direction(&gradient),
            Direction::Riemannian(state) => {
                state.direction(&gradient, grad_riemann.as_deref().unwrap_or_default())
            }
            Direction::Euclidean => {
                let scale = norm.max(1.0);
                let p: Vec<f64> = gradient.iter().map(|g| -g / scale).collect();
                let g_dot_p = dot(&gradient, &p);
                (p, g_dot_p)
            }
            Direction::Fisher | Direction::NaturalGradient => {
                let p = if matches!(direction_state, Direction::Fisher) {
                    solve_cholesky(problem.metric_factor(), &gradient)?
                        .into_iter()
                        .map(|value| -value)
                        .collect()
                } else {
                    natural_gradient_move(problem, config)?
                };
                let g_dot_p = dot(&gradient, &p);
                if g_dot_p >= 0.0 {
                    // The metric is positive definite, so this is the safety net `descent.rs`
                    // keeps, not a steady-state path.
                    let fallback: Vec<f64> = gradient.iter().map(|g| -g).collect();
                    let fallback_dot = dot(&gradient, &fallback);
                    (fallback, fallback_dot)
                } else {
                    (p, g_dot_p)
                }
            }
        };

        let x_k = problem.point().to_vec();
        let metric_before =
            riemannian.then(|| (problem.metric().to_vec(), problem.metric_factor().to_vec()));
        let mut target = Target {
            problem: &mut *problem,
            last_error: None,
        };
        let search = armijo_search(
            &mut target,
            &line_search,
            config.initial_step,
            g_dot_p,
            |alpha| (crate::bfgs::axpy_add(&x_k, &p_k, alpha), ()),
        );
        let last_error = target.last_error;

        let Some(step) = search.accepted else {
            problem.record(FitIteration {
                iteration,
                objective: objective_before,
                gradient_norm: norm,
                step: 0.0,
                rejection_reason: last_error
                    .is_some()
                    .then_some(IterationRejectionReason::CandidateEvaluationError),
                rejection_detail: last_error,
                ..Default::default()
            });
            if search.stopped_without_step(config, norm) {
                return Ok(outcome(true, true, EpisodeStop::NoiseFloor));
            }
            return Ok(outcome(false, false, EpisodeStop::NoStep));
        };

        let alpha = step.alpha;
        if let Err(error) = problem.commit(step.trial, iteration) {
            // The point was accepted but its derivatives or metric could not be computed there
            // (issue #270): the problem is back at the point it had, and the fit ends at it.
            problem.record(FitIteration {
                iteration,
                objective: objective_before,
                gradient_norm: norm,
                step: 0.0,
                rejection_reason: Some(IterationRejectionReason::CandidateDerivativeError),
                rejection_detail: Some(crate::rejection_detail(&error)),
                ..Default::default()
            });
            return Ok(outcome(false, false, EpisodeStop::StoppedAtAcceptedPoint));
        }
        problem.record(FitIteration {
            iteration,
            objective: objective_before,
            gradient_norm: norm,
            step: alpha,
            ..Default::default()
        });

        let objective_bound = match config
            .stopping
            .plateau_objective
            .resolve(PlateauObjective::Relative)
        {
            PlateauObjective::Absolute => config.objective_tolerance,
            _ => config.objective_tolerance * (1.0 + objective_before.abs()),
        };
        let decrease = objective_before - problem.objective();
        if decrease <= objective_bound
            && norm < config.gradient_tolerance * config.plateau_gradient_multiplier
        {
            return Ok(outcome(true, false, EpisodeStop::Plateau));
        }

        match &mut direction_state {
            Direction::QuasiNewton(state) => {
                let s_k: Vec<f64> = problem
                    .point()
                    .iter()
                    .zip(&x_k)
                    .map(|(n, x)| n - x)
                    .collect();
                let y_k: Vec<f64> = problem
                    .gradient()
                    .iter()
                    .zip(&gradient)
                    .map(|(n, g)| n - g)
                    .collect();
                state.update(s_k, y_k);
            }
            Direction::Riemannian(state) => {
                let (_, lower_k) = metric_before.expect("held for rbfgs");
                let step_k: Vec<f64> = p_k.iter().map(|p| alpha * p).collect();
                let (next_grad_riemann, _) = riemannian_gradient(problem)?;
                if state
                    .update(
                        &lower_k,
                        problem.metric(),
                        problem.metric_factor(),
                        &step_k,
                        grad_riemann.as_deref().unwrap_or_default(),
                        &next_grad_riemann,
                    )
                    .is_err()
                {
                    // A transport that cannot be formed restarts the operator; the step stays.
                    *state = crate::rbfgs::RiemannianBfgs::new(dimension);
                }
            }
            Direction::Euclidean | Direction::Fisher | Direction::NaturalGradient => {}
        }
    }
    Ok(outcome(false, false, EpisodeStop::Budget))
}

/// How a structured fit moves from its start point (issue #314): `rtr`'s trust region, a
/// line-search optimizer, or no step at all, the result reported where a population search left
/// its best candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StructuredDriver {
    TrustRegion,
    LineSearch(OptimizerKind),
    /// The group LASSO's proximal Newton iteration (issue #494, `group_lasso/structured.rs`).
    Penalized,
    /// The population search `optimizer` ranked its candidates and ended `converged` or not by
    /// its own declared stop; the fit reports at its best point and takes no step.
    AtPoint {
        optimizer: OptimizerKind,
        converged: bool,
    },
    /// The plan has no estimated coordinate (issue #382): the fit is one evaluation at its start,
    /// converged at iteration 0, whatever `optimizer` was requested.
    NoCoordinate {
        optimizer: OptimizerKind,
    },
}

impl StructuredDriver {
    /// The driver of `optimizer`'s fit on a `structure` plan; refused by name where the catalog
    /// does not list `structure` for `optimizer` (`OptimizerSpec::latent_structures`), or where
    /// `optimizer` does not step a structured fit itself (a population search reaches the
    /// at-point report through `global_search`, never through this).
    pub(crate) fn of(
        optimizer: OptimizerKind,
        structure: mantra_engine::LatentStructure,
        entry_point: &str,
    ) -> Result<Self> {
        if !optimizer.spec().latent_structures.contains(&structure) {
            return Err(structure_refusal(optimizer, structure));
        }
        if optimizer == OptimizerKind::Rtr {
            Ok(Self::TrustRegion)
        } else if is_structured_line_search(optimizer) {
            Ok(Self::LineSearch(optimizer))
        } else if optimizer.is_penalized() {
            Ok(Self::Penalized)
        } else {
            Err(MantraError::Unsupported(format!(
                "{entry_point} steps with rtr or a line-search optimizer (euclidean, fisher, \
                 natural-gradient, bfgs, lbfgs, rbfgs); {} is not one (issue #314)",
                optimizer.name()
            )))
        }
    }

    pub(crate) fn optimizer(self) -> OptimizerKind {
        match self {
            Self::TrustRegion => OptimizerKind::Rtr,
            Self::Penalized => OptimizerKind::GroupLasso,
            Self::LineSearch(optimizer)
            | Self::AtPoint { optimizer, .. }
            | Self::NoCoordinate { optimizer } => optimizer,
        }
    }

    /// Whether the problem must carry the expected-information metric for this driver, given
    /// whether the structure's trust region steps in one.
    pub(crate) fn needs_expected_metric(self, trust_region_metric: bool) -> bool {
        match self {
            Self::TrustRegion => trust_region_metric,
            Self::LineSearch(optimizer) => needs_expected_metric(optimizer),
            Self::Penalized | Self::AtPoint { .. } | Self::NoCoordinate { .. } => false,
        }
    }

    /// What the fit's recorded path steps.
    pub(crate) fn trace_kind(self) -> crate::objective_trace::TraceKind {
        match self {
            Self::Penalized => crate::objective_trace::TraceKind::PenalizedProximal,
            Self::TrustRegion
            | Self::LineSearch(_)
            | Self::AtPoint { .. }
            | Self::NoCoordinate { .. } => crate::objective_trace::TraceKind::OptimizerIterations,
        }
    }

    /// The family `FitConfig::validate_for` checks the configuration against.
    pub(crate) fn family(self) -> crate::OptimizerFamily {
        self.optimizer().spec().family
    }

    /// The noise-floor diagnostic's search, where the fit stopped at the objective's resolution.
    pub(crate) fn resolution_stop(self) -> crate::acceptance::ResolutionStop {
        match self {
            Self::TrustRegion => crate::acceptance::ResolutionStop::TrustRegion,
            _ => crate::acceptance::ResolutionStop::LineSearch,
        }
    }

    /// What the result's `metric` says of how a non-`rtr` driver stepped; `None` for `rtr`,
    /// whose wording each fitter keeps.
    pub(crate) fn method(self, metric: &str) -> Option<String> {
        let direction = match self {
            Self::TrustRegion => return None,
            Self::NoCoordinate { .. } => {
                return Some(
                    "none: no coordinate is estimated (every parameter is held), so the result is \
                     one evaluation of the objective at the package's values, converged at \
                     iteration 0 with no step taken (issue #382)"
                        .into(),
                )
            }
            Self::Penalized => {
                return Some(
                    "none (proximal Newton on the exact conditional-term \
                     implicit-function-theorem curvature plus a symmetric-rank-one secant \
                     estimate of the Laplace log-determinant curvature, backtracking on the \
                     penalized value); objective: lasso(LaplaceContinuous)"
                        .into(),
                )
            }
            Self::AtPoint { .. } => {
                return Some(
                    "none (population search): the result is reported at the search's best \
                     candidate, with no local step"
                        .into(),
                )
            }
            Self::LineSearch(OptimizerKind::Euclidean) => {
                "Euclidean steepest descent in the chart (no metric)".to_string()
            }
            Self::LineSearch(OptimizerKind::Fisher) => {
                format!("Fisher scoring: the natural gradient in the {metric}")
            }
            Self::LineSearch(OptimizerKind::NaturalGradient) => format!(
                "natural gradient: the {metric}'s fixed-effect block, and the diagonal of the \
                 model Hessian (exact conditional-term implicit-function-theorem curvature plus a \
                 symmetric-rank-one secant estimate of the Laplace log-determinant curvature) for \
                 every covariance and residual coordinate"
            ),
            Self::LineSearch(OptimizerKind::Bfgs) => {
                "Euclidean quasi-Newton (Powell-damped dense BFGS in the chart)".to_string()
            }
            Self::LineSearch(OptimizerKind::Lbfgs) => {
                "Euclidean quasi-Newton (Powell-damped limited-memory L-BFGS, m=10, in the chart)"
                    .to_string()
            }
            Self::LineSearch(OptimizerKind::Rbfgs) => {
                format!("Riemannian BFGS with isometric vector transport under the {metric}")
            }
            Self::LineSearch(other) => other.name().to_string(),
        };
        Some(format!(
            "{direction}; Armijo backtracking line search; objective: LaplaceContinuous"
        ))
    }
}

/// Runs `driver` on `problem` under `config`.
pub(crate) fn drive<P: StructuredLineSearchProblem>(
    problem: &mut P,
    driver: StructuredDriver,
    config: &FitConfig,
) -> Result<TrustRegionOutcome> {
    match driver {
        StructuredDriver::TrustRegion => crate::trust_region::run_trust_region(problem, config),
        StructuredDriver::LineSearch(optimizer) => {
            run_structured_line_search(problem, config, optimizer)
        }
        StructuredDriver::Penalized => {
            unreachable!("drive_with_two_starts runs a penalized fit's own iteration")
        }
        StructuredDriver::NoCoordinate { .. } => Ok(TrustRegionOutcome {
            converged: true,
            stopped_at_noise_floor: false,
            stop: EpisodeStop::Gradient,
        }),
        StructuredDriver::AtPoint { converged, .. } => Ok(TrustRegionOutcome {
            converged,
            stopped_at_noise_floor: false,
            stop: EpisodeStop::Budget,
        }),
    }
}

/// [`drive`] followed by the fit's closing two-start comparison, resuming from lower modes it
/// finds with the budget left (issue #400, `structured_two_start.rs`).
pub(crate) fn drive_with_two_starts<
    P: StructuredLineSearchProblem + crate::structured_two_start::StructuredTwoStart,
>(
    problem: &mut P,
    driver: StructuredDriver,
    config: &FitConfig,
) -> Result<(
    TrustRegionOutcome,
    crate::structured_two_start::StructuredClosing,
)> {
    let steps = matches!(
        driver,
        StructuredDriver::TrustRegion
            | StructuredDriver::LineSearch(_)
            | StructuredDriver::Penalized
    );
    let mut penalized = match driver {
        StructuredDriver::Penalized => Some(crate::group_lasso::structured::PenalizedRun::of(
            problem, config,
        )?),
        _ => None,
    };
    let budget = penalized
        .as_ref()
        .map_or(config.max_iterations, |run| run.budget());
    let start = problem.point().to_vec();
    let mut reopenings = match driver {
        StructuredDriver::Penalized => crate::collapsed_variance::Reopenings::of_a_penalized_fit(),
        StructuredDriver::TrustRegion
        | StructuredDriver::LineSearch(_)
        | StructuredDriver::AtPoint { .. }
        | StructuredDriver::NoCoordinate { .. } => {
            crate::collapsed_variance::Reopenings::of_a_line_search()
        }
    };
    let episode = |problem: &mut P, budget: usize| {
        if budget == config.max_iterations {
            drive(problem, driver, config)
        } else {
            let resumed = FitConfig {
                max_iterations: budget,
                ..config.clone()
            };
            drive(problem, driver, &resumed)
        }
    };
    let (mut outcome, mut closing) = crate::structured_two_start::run_with_two_starts(
        problem,
        budget,
        steps,
        |problem, budget| match driver {
            // Issue #494: a line search's gradient test also passes at a variance it carried to
            // zero that the objective does not want there.
            StructuredDriver::LineSearch(_) => crate::collapsed_variance::run_reopening(
                problem,
                &start,
                budget,
                &mut reopenings,
                episode,
            ),
            StructuredDriver::Penalized => {
                let run = penalized.as_mut().expect("a penalized driver has its run");
                crate::collapsed_variance::run_reopening(
                    problem,
                    &start,
                    budget,
                    &mut reopenings,
                    |problem, budget| run.episode(problem, budget),
                )
            }
            StructuredDriver::TrustRegion
            | StructuredDriver::AtPoint { .. }
            | StructuredDriver::NoCoordinate { .. } => episode(problem, budget),
        },
    )?;
    closing.penalized = penalized.map(|run| run.finish(problem, &mut outcome));
    closing.collapsed_variances = reopenings.lines();
    Ok((outcome, closing))
}

/// Why `optimizer` does not fit a `structure` plan, by name, with what was measured (issue #314,
/// `validation/structured_optimizers`).
pub(crate) fn structure_refusal(
    optimizer: OptimizerKind,
    structure: mantra_engine::LatentStructure,
) -> MantraError {
    let fits: Vec<&str> = optimizer
        .spec()
        .latent_structures
        .iter()
        .map(|s| s.name())
        .collect();
    let why = match (optimizer, structure) {
        (OptimizerKind::JointSimultaneous, _) => {
            "its joint step carries every subject's random effects as a state of the fit, which \
             a structured plan would extend to every occasion's and group's: not built, since \
             the mode searches it would replace are 12% of an occasion fit's iteration at \
             K = 181 (issue #193)"
        }
        _ => {
            "its objective takes subjects as independent, each with one vector of effects under \
             one covariance block"
        }
    };
    let others: Vec<&str> = OptimizerKind::ALL
        .iter()
        .filter(|kind| {
            kind.fits_marginal_objective() && kind.spec().latent_structures.contains(&structure)
        })
        .map(|kind| kind.name())
        .collect();
    MantraError::Unsupported(format!(
        "{} fits {} plans only; this plan is {}: {why}. The optimizers that fit it: {} (issue \
         #314)",
        optimizer.name(),
        fits.join(" and "),
        structure.name(),
        others.join(", ")
    ))
}
