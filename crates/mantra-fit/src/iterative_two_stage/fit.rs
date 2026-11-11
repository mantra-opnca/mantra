//! The iterative two-stage loop (issue #307): one episode over the shared run context, each
//! iteration a complete `LaplaceContinuous` evaluation read as each subject's Gaussian, the
//! shared M-step, and the next evaluation at the candidate.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::{EventKind, SegmentedPopulation};
use mantra_engine::{solve_cholesky_forward_substitution, PopulationEvaluation};
use mantra_information::block_evaluations::{of_population_evaluation, BlockEvaluations};
use mantra_manifolds::{ManifoldFactor, ProductManifold, ProductPoint};
use mantra_model::{
    ExecutableModelPlan, LikelihoodFamily, ResidualError, RuntimePolicy, SemanticId,
};
use mantra_types::{MantraError, Result, SubjectId};

use super::result::{
    IterativeTwoStageFitResult, IterativeTwoStageIteration, IterativeTwoStageLatentSeed,
    IterativeTwoStageStop,
};
use super::{FailedSubjectPolicy, IterativeTwoStagePolicy, ITERATIVE_TWO_STAGE_OBJECTIVE};
use crate::chart_units::{laplace_closure_chart_units, ChartUnit};
use crate::episode::{EpisodeDriver, EpisodeEnd, EpisodeStop};
use crate::expectation_maximization::{
    ConditionalSurrogate, LatentPoint, MuDesign, SubjectLatentSet, SubjectUpdateFailure,
    SufficientStatistics, SurrogateCoordinate, SurrogatePoint,
    CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};
use crate::rtr_core::{minimize_on_manifold, RtrCoreConfig};
use crate::run_context::FitRunContext;
use crate::{read_coordinates, FitConfig, OptimizerKind};

const ENTRY_POINT: &str = "fit_iterative_two_stage";
const WHAT: &str = "the iterative two-stage stage (issue #307)";

/// Refuses, by name, every plan and population the first release has no M-step for.
fn refuse_unsupported(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> Result<()> {
    mantra_engine::reject_population_mixture_for_fitting(plan, WHAT)?;
    mantra_engine::reject_occasion_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_group_level_random_effects(plan, WHAT)?;
    mantra_engine::reject_iov_lumped(plan, WHAT)?;
    mantra_engine::reject_frem_covariate_density(plan, WHAT)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(plan, WHAT)?;
    mantra_engine::reject_free_omega_sigma_reads(plan, WHAT)?;
    if plan.uses_observed_lag() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: an observed-lag likelihood has no derived M-step"
        )));
    }
    if plan.chart_scale.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a plan on a scaled chart has no derived M-step"
        )));
    }
    if plan.omega_held.iter().any(|group| group.zero) {
        return Err(MantraError::Unsupported(format!(
            "{WHAT}: a held-zero random effect has no whitened conditional mode to read"
        )));
    }
    for endpoint in 0..plan.endpoint_count() {
        if let ResidualError::Custom(custom) = plan.endpoint_residual(endpoint) {
            let refused = match custom.family {
                LikelihoodFamily::Poisson
                | LikelihoodFamily::NegativeBinomial
                | LikelihoodFamily::BernoulliLogit
                | LikelihoodFamily::ExponentialTte
                | LikelihoodFamily::MixedLikelihood
                | LikelihoodFamily::ObservedLagLikelihood
                | LikelihoodFamily::HiddenMarkovLikelihood => true,
                LikelihoodFamily::Distribution(family) => family.is_discrete(),
                LikelihoodFamily::UserDefined => false,
            };
            if refused {
                return Err(MantraError::Unsupported(format!(
                    "{WHAT}: endpoint {} has a {} likelihood; the first release covers continuous \
                     likelihoods only",
                    plan.model.endpoints[endpoint].id.0,
                    custom.family.name()
                )));
            }
        }
    }
    for subject in &population.subjects {
        for record in &subject.events {
            let censored = match &record.event {
                EventKind::CensoredObservation { .. } => true,
                EventKind::AggregateObservation { lloq, uloq, .. } => {
                    lloq.is_some() || uloq.is_some()
                }
                _ => false,
            };
            if censored {
                return Err(MantraError::Unsupported(format!(
                    "{WHAT}: subject {} has a censored record (source row {}); a censored \
                     contribution has no derived M-step",
                    subject.subject.0, record.source_row
                )));
            }
        }
    }
    Ok(())
}

/// A subject's last good Gaussian, basis-free, for `carry_previous`.
#[derive(Debug, Clone)]
struct CarriedGaussian {
    iteration: usize,
    eta: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

/// The subjects' sets, the failed subjects and the carried ones.
type LatentSets = (
    Vec<SubjectLatentSet>,
    Vec<SubjectUpdateFailure>,
    Vec<(SubjectId, usize)>,
);

struct Driver<'a> {
    run: FitRunContext<'a>,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    config: &'a FitConfig,
    rules: IterativeTwoStagePolicy,
    floor: f64,
    design: MuDesign,
    trace: Vec<IterativeTwoStageIteration>,
    carried: BTreeMap<SubjectId, CarriedGaussian>,
    blocks: BlockEvaluations,
    /// Whether `blocks` holds the run's current evaluation.
    current_recorded: bool,
    laplace_evaluations: usize,
    surrogate_evaluations: usize,
    stop: IterativeTwoStageStop,
    resolved_streak: usize,
}

fn congruence(factor: &[Vec<f64>], middle: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = factor.len();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = (0..n)
                .flat_map(|a| (0..n).map(move |b| (a, b)))
                .map(|(a, b)| factor[i][a] * middle[a][b] * factor[j][b])
                .sum();
        }
    }
    out
}

/// `L^-1 C L^-T` by triangular solves.
fn whitened(lower: &[Vec<f64>], covariance: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = lower.len();
    // Columns of L^-1 C, then rows of L^-1 (L^-1 C)^T.
    let mut left = vec![vec![0.0; n]; n];
    for j in 0..n {
        let column: Vec<f64> = (0..n).map(|i| covariance[i][j]).collect();
        let solved = solve_cholesky_forward_substitution(lower, &column)?;
        for i in 0..n {
            left[i][j] = solved[i];
        }
    }
    // Row i of L^-1 C L^-T is L^-1 applied to row i of L^-1 C.
    left.iter()
        .map(|row| solve_cholesky_forward_substitution(lower, row))
        .collect()
}

fn failure_of(subject: &SubjectId, evaluation: &PopulationEvaluation) -> SubjectUpdateFailure {
    match evaluation.failures.iter().find(|f| f.subject == *subject) {
        Some(failure) => SubjectUpdateFailure {
            subject: subject.clone(),
            stage: format!("{:?}", failure.stage).to_lowercase(),
            message: failure.message.clone(),
        },
        None => SubjectUpdateFailure {
            subject: subject.clone(),
            stage: "conditional_covariance".into(),
            message: "the evaluation kept no whitened mode or conditional covariance".into(),
        },
    }
}

/// The largest change from `from` to `to`, coordinate by coordinate in chart units; a coordinate
/// with no unit of its own (a `real` fixed effect) relative to its own size.
fn chart_change(from: &ExecutableModelPlan, to: &ExecutableModelPlan) -> Result<f64> {
    let a = read_coordinates(from)?.to_theta_order_vec();
    let b = read_coordinates(to)?.to_theta_order_vec();
    let units = laplace_closure_chart_units(from)?;
    let mut largest = 0.0f64;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let delta = (y - x).abs();
        let change = match units.get(i).copied().unwrap_or(ChartUnit::ONE) {
            ChartUnit::Scale { squared } => delta / squared.sqrt(),
            ChartUnit::OwnEntry => {
                let size = x.abs().max(y.abs());
                if size > 0.0 {
                    delta / size
                } else {
                    0.0
                }
            }
        };
        largest = largest.max(change);
    }
    Ok(largest)
}

impl Driver<'_> {
    fn record_current(&mut self) {
        if !self.current_recorded {
            self.blocks
                .record(of_population_evaluation(&self.run.evaluation));
            self.current_recorded = true;
        }
    }

    /// The subjects' sets at the current point, in the population's order, with the failed ones
    /// named; `carry_previous` fills them where it can.
    fn latent_sets(&mut self, iteration: usize, lower: &[Vec<f64>]) -> Result<LatentSets> {
        let evaluation = &self.run.evaluation;
        let by_subject: BTreeMap<&SubjectId, &mantra_engine::SubjectEvaluation> = evaluation
            .subjects
            .iter()
            .map(|s| (&s.subject, s))
            .collect();
        let mut sets = Vec::with_capacity(self.population.subjects.len());
        let mut failed = Vec::new();
        let mut carried = Vec::new();
        for subject in &self.population.subjects {
            let id = &subject.subject;
            let found = by_subject.get(id).and_then(|s| {
                Some((
                    s.eta_whitened.clone()?,
                    s.conditional_covariance_whitened.clone()?,
                    s.eta.clone(),
                ))
            });
            match found {
                Some((z, covariance, eta)) => {
                    self.carried.insert(
                        id.clone(),
                        CarriedGaussian {
                            iteration,
                            eta,
                            covariance: congruence(lower, &covariance),
                        },
                    );
                    sets.push(SubjectLatentSet::Points {
                        subject: id.clone(),
                        points: vec![LatentPoint {
                            z,
                            weight: 1.0,
                            covariance: Some(covariance),
                        }],
                    });
                }
                None => {
                    let failure = failure_of(id, evaluation);
                    match (self.rules.failed_subject, self.carried.get(id)) {
                        (FailedSubjectPolicy::CarryPrevious, Some(previous)) => {
                            carried.push((id.clone(), previous.iteration));
                            sets.push(SubjectLatentSet::Points {
                                subject: id.clone(),
                                points: vec![LatentPoint {
                                    z: solve_cholesky_forward_substitution(lower, &previous.eta)?,
                                    weight: 1.0,
                                    covariance: Some(whitened(lower, &previous.covariance)?),
                                }],
                            });
                        }
                        _ => {
                            failed.push(failure.clone());
                            sets.push(SubjectLatentSet::Failed(failure));
                        }
                    }
                }
            }
        }
        Ok((sets, failed, carried))
    }

    /// The surrogate's coordinates: every free fixed effect the closed form did not move, every
    /// free residual parameter.
    fn surrogate_coordinates(
        plan: &ExecutableModelPlan,
        moved: &[(SemanticId, f64)],
    ) -> Vec<SurrogateCoordinate> {
        let p = plan.fixed_parameter_ids.len();
        let mut coordinates = Vec::new();
        for (position, id) in plan.free_fixed_parameter_ids().into_iter().enumerate() {
            if moved.iter().any(|(m, _)| *m == id) {
                continue;
            }
            let joint = plan
                .fixed_parameter_ids
                .iter()
                .position(|f| *f == id)
                .expect("a free fixed effect is a fixed effect");
            coordinates.push(SurrogateCoordinate {
                id,
                residual: false,
                free_position: position,
                joint,
            });
        }
        let residual_ids = plan.residual_parameter_ids();
        for (position, index) in plan.free_residual_indices().into_iter().enumerate() {
            coordinates.push(SurrogateCoordinate {
                id: residual_ids[index].clone(),
                residual: true,
                free_position: position,
                joint: p + index,
            });
        }
        coordinates
    }

    /// One iteration from the run's current point. `Some(stop)` ends the episode.
    #[allow(clippy::too_many_lines)]
    fn iterate(&mut self, iteration: usize) -> Result<Option<IterativeTwoStageStop>> {
        self.record_current();
        let model = self.run.model.clone();
        let lower = model.omega_lower()?.to_vec();
        let laplace_objective = self.run.objective;
        let mut record = IterativeTwoStageIteration {
            iteration,
            laplace_objective,
            failed_subjects: Vec::new(),
            carried_subjects: Vec::new(),
            population_moves: Vec::new(),
            surrogate_before: None,
            surrogate_after: None,
            surrogate_iterations: 0,
            surrogate_stop: None,
            chart_change: None,
            candidate_laplace_objective: None,
            accepted: false,
            refusal: None,
        };
        let (sets, failed, carried) = self.latent_sets(iteration, &lower)?;
        record.carried_subjects = carried;
        if !failed.is_empty() {
            record.refusal = Some(format!(
                "{} of {} subjects have no Gaussian at this iterate ({})",
                failed.len(),
                self.population.subjects.len(),
                FailedSubjectPolicy::name(self.rules.failed_subject)
            ));
            record.failed_subjects = failed;
            self.trace.push(record);
            return Ok(Some(IterativeTwoStageStop::FailedSubjectUpdate));
        }
        let order = self.policy.execution.reduction();
        let closed =
            match SufficientStatistics::accumulate(&sets, &lower, order).and_then(|stats| {
                crate::expectation_maximization::m_step::closed_form_m_step_with_prior(
                    &model,
                    &stats,
                    &self.design,
                    order,
                    self.run.prior.as_ref().map(|prior| &prior.bound),
                )
            }) {
                Ok(closed) => closed,
                Err(error) => {
                    record.refusal = Some(crate::result::rejection_detail(&error));
                    self.trace.push(record);
                    return Ok(Some(IterativeTwoStageStop::MStepFailed));
                }
            };
        record.population_moves = closed.moves.clone();

        // The surrogate's points: the E-step's Gaussians, shifted with the closed form's means.
        let points: Vec<Vec<SurrogatePoint>> = sets
            .iter()
            .zip(&closed.shift)
            .map(|(set, shift)| match set {
                SubjectLatentSet::Points { points, .. } => points
                    .iter()
                    .map(|point| {
                        let shifted: Vec<f64> =
                            point.z.iter().zip(shift).map(|(z, d)| z - d).collect();
                        let q = lower.len();
                        let eta: Vec<f64> = (0..q)
                            .map(|i| (0..=i).map(|k| lower[i][k] * shifted[k]).sum())
                            .collect();
                        SurrogatePoint {
                            eta,
                            weight: point.weight,
                            covariance: point.covariance.as_ref().map(|c| congruence(&lower, c)),
                        }
                    })
                    .collect(),
                SubjectLatentSet::Failed(_) => Vec::new(),
            })
            .collect();
        let base = match crate::expectation_maximization::m_step::with_fixed_values(
            &model,
            &closed.values,
        ) {
            Ok(base) => base,
            Err(error) => {
                record.refusal = Some(crate::result::rejection_detail(&error));
                self.trace.push(record);
                return Ok(Some(IterativeTwoStageStop::MStepFailed));
            }
        };
        let coordinates = Self::surrogate_coordinates(&base, &closed.values);
        let maximized = if coordinates.is_empty() {
            base
        } else {
            let mut surrogate =
                ConditionalSurrogate::new(base, self.population, self.policy, points, coordinates)?
                    .with_population_prior(self.run.prior.as_ref().map(|prior| &prior.bound));
            let start = surrogate.start();
            let manifold = ProductManifold::new(vec![ManifoldFactor::Real {
                dimension: start.len(),
            }]);
            let point = ProductPoint::from_coordinates(&manifold, &start)?;
            let core = RtrCoreConfig {
                max_iterations: self.rules.conditional_maximization_steps,
                gradient_tolerance: self.config.gradient_tolerance,
                ..RtrCoreConfig::default()
            };
            let outcome = minimize_on_manifold(&manifold, &mut surrogate, &point, &core)?;
            self.surrogate_evaluations += surrogate.evaluations;
            record.surrogate_before = Some(
                outcome
                    .iterations
                    .first()
                    .map_or(outcome.value, |first| first.value),
            );
            record.surrogate_after = Some(outcome.value);
            record.surrogate_iterations = outcome.iterations.len();
            record.surrogate_stop = Some(format!("{:?}", outcome.reason));
            if outcome.reason == crate::rtr_core::RtrCoreReason::InfeasibleStart {
                record.refusal = outcome.detail.clone();
                self.trace.push(record);
                return Ok(Some(IterativeTwoStageStop::MStepFailed));
            }
            match surrogate.plan_at(&outcome.natural) {
                Ok(plan) => plan,
                Err(error) => {
                    record.refusal = Some(crate::result::rejection_detail(&error));
                    self.trace.push(record);
                    return Ok(Some(IterativeTwoStageStop::MStepFailed));
                }
            }
        };
        let candidate = match maximized.with_free_omega_factor(&closed.free_factor) {
            Ok(candidate) => candidate,
            Err(error) => {
                record.refusal = Some(crate::result::rejection_detail(&error));
                self.trace.push(record);
                return Ok(Some(IterativeTwoStageStop::MStepFailed));
            }
        };
        if let Some(detail) = crate::chart::covariance_pivot_refusal(&candidate, self.floor)? {
            record.refusal = Some(detail);
            self.trace.push(record);
            return Ok(Some(IterativeTwoStageStop::CovariancePivotFloor));
        }
        let change = chart_change(&model, &candidate)?;
        record.chart_change = Some(change);
        self.laplace_evaluations += 1;
        let trial = match self.run.try_plan(candidate, None) {
            Ok(trial) => trial,
            Err(error) => {
                record.refusal = Some(crate::result::rejection_detail(&error));
                self.trace.push(record);
                return Ok(Some(IterativeTwoStageStop::FailedEvaluation));
            }
        };
        record.candidate_laplace_objective = Some(trial.objective);
        let (current, candidate_value) = self.run.common_subject_objectives(&trial);
        let resolution =
            mantra_engine::population_objective_noise_floor(&self.run.model, self.policy, current)
                .max(1e-12 * current.abs().max(1.0));
        let rise = candidate_value - current;
        if rise > resolution {
            record.refusal = Some(format!(
                "the LaplaceContinuous value rose by {rise:.3e} over the subjects both iterates \
                 evaluated, more than its resolution {resolution:.3e}"
            ));
            self.blocks
                .record(of_population_evaluation(&trial.evaluation));
            self.trace.push(record);
            return Ok(Some(IterativeTwoStageStop::LaplaceIncrease));
        }
        record.accepted = true;
        self.run.adopt(trial);
        self.run.decompositions.label_last(record.iteration);
        self.current_recorded = false;
        self.trace.push(record);
        if change < self.rules.fixed_point_tolerance {
            return Ok(Some(IterativeTwoStageStop::FixedPoint));
        }
        if rise.abs() <= resolution {
            self.resolved_streak += 1;
            if self.resolved_streak >= 2 {
                return Ok(Some(IterativeTwoStageStop::LaplaceResolved));
            }
        } else {
            self.resolved_streak = 0;
        }
        Ok(None)
    }
}

impl<'a> EpisodeDriver<'a> for Driver<'a> {
    fn run(&self) -> &FitRunContext<'a> {
        &self.run
    }

    fn run_mut(&mut self) -> &mut FitRunContext<'a> {
        &mut self.run
    }

    fn episode(&mut self, budget: usize) -> Result<EpisodeEnd> {
        for iteration in 0..budget {
            if let Some(stop) = self.iterate(iteration)? {
                self.stop = stop;
                return Ok(EpisodeEnd::new(stop.converged(), None, episode_stop(stop)));
            }
        }
        self.stop = IterativeTwoStageStop::Budget;
        Ok(EpisodeEnd::new(false, None, EpisodeStop::Budget))
    }
}

fn episode_stop(stop: IterativeTwoStageStop) -> EpisodeStop {
    match stop {
        IterativeTwoStageStop::FixedPoint => EpisodeStop::FixedPoint,
        IterativeTwoStageStop::LaplaceResolved => EpisodeStop::NoiseFloor,
        IterativeTwoStageStop::Budget => EpisodeStop::Budget,
        IterativeTwoStageStop::LaplaceIncrease
        | IterativeTwoStageStop::FailedSubjectUpdate
        | IterativeTwoStageStop::FailedEvaluation
        | IterativeTwoStageStop::CovariancePivotFloor
        | IterativeTwoStageStop::MStepFailed => EpisodeStop::StoppedAtAcceptedPoint,
    }
}

/// Runs the iterative two-stage stage from `initial` (see the module doc). `config` must declare
/// the `IterativeTwoStageGaussian` objective; the iteration budget is `config.max_iterations`. A
/// plan or population the first release has no M-step for is refused by name.
pub fn fit_iterative_two_stage(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<IterativeTwoStageFitResult> {
    crate::population_prior::require_read_by(config, "fit_iterative_two_stage")?;
    crate::model_events_support::check_model_events_fit_on(
        OptimizerKind::IterativeTwoStage,
        initial,
        config,
        "fit_iterative_two_stage",
    )?;
    // The policy's thread count and the population's prepared streams, as every fitter runs in.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(initial, population, policy, config)
    })?
}

fn fit_in_region(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &FitConfig,
) -> Result<IterativeTwoStageFitResult> {
    crate::first_order::validate_population_objective(OptimizerKind::IterativeTwoStage, config)?;
    policy.generic_ode_solver.tolerances.validate()?;
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    let initial = bound.as_ref();
    crate::catalog::validate_plan_structure(initial, ENTRY_POINT)?;
    refuse_unsupported(initial, population)?;
    let rules = config.iterative_two_stage.clone().unwrap_or_default();
    rules.validate()?;
    let floor = config.covariance_pivot_floor()?;
    // The stage's own copy of the policy: each evaluation keeps its subjects' whitened
    // covariances and names every failed subject rather than failing as a whole.
    let mut stage_policy = policy.clone();
    stage_policy.retain_conditional_covariance = true;
    stage_policy.capture_subject_failures = true;
    stage_policy.retry_captured_subjects = true;
    // Which covariate terms join the regression is decided once, on the plan bound to the
    // population's declarations.
    let design = MuDesign::new(
        initial,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    );
    let run = FitRunContext::start(initial, population, &stage_policy, config)?;
    let mut driver = Driver {
        run,
        population,
        policy: &stage_policy,
        config,
        rules,
        floor,
        design,
        trace: Vec::new(),
        carried: BTreeMap::new(),
        blocks: BlockEvaluations::default(),
        current_recorded: false,
        laplace_evaluations: 1,
        surrogate_evaluations: 0,
        stop: IterativeTwoStageStop::Budget,
        resolved_streak: 0,
    };
    let end = driver.episode(config.max_iterations)?;
    finish(driver, end)
}

fn finish(mut driver: Driver<'_>, end: EpisodeEnd) -> Result<IterativeTwoStageFitResult> {
    driver.record_current();
    let model = driver.run.model.clone();
    let evaluation = driver.run.evaluation.clone();
    let policy = driver.policy;
    let config = driver.config;
    let population = driver.population;
    let mut failures = Vec::new();
    let mut seed_subjects = Vec::new();
    for subject in &population.subjects {
        match evaluation
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
            .and_then(|s| s.eta_whitened.clone())
        {
            Some(z) => seed_subjects.push((subject.subject.clone(), z)),
            None => failures.push(failure_of(&subject.subject, &evaluation)),
        }
    }
    let objective = driver.run.objective;
    let finite_accepted_point = objective.is_finite() && failures.is_empty();
    // The stage's MAP target (issue #202): LaplaceContinuous plus the prior, with its parts.
    let population_prior = match &driver.run.prior {
        Some(prior) => Some(Box::new(prior.resolved.record(
            &evaluation.objective_name,
            driver.run.likelihood_objective(),
            &prior.resolved.factor_values_at_plan(&model)?,
        ))),
        None => None,
    };
    let mut boundary_diagnostics = Vec::new();
    if driver.stop == IterativeTwoStageStop::LaplaceIncrease {
        boundary_diagnostics.push(
            "the iterative two-stage stage stopped where its next iterate raised the \
             LaplaceContinuous value beyond its resolution; an approximate E-step does not make \
             EM monotone, and the last accepted iterate is reported"
                .into(),
        );
    }
    let conditional_hessian_audit = crate::conditional_hessian_audit::attach(
        crate::conditional_hessian_audit::audit_blocks(
            &mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
                &model,
                population,
                policy,
                &evaluation,
            ),
            &crate::conditional_hessian_audit::AuditContext::single_level(
                &model,
                policy,
                config.marginal_approximation,
                &evaluation.objective_name,
                evaluation.failures.len(),
            ),
            config.conditional_hessian_flag_below()?,
        ),
        &mut boundary_diagnostics,
    );
    let block_evaluations = crate::block_evaluations::report(
        &driver.blocks,
        crate::conditional_hessian_audit::BlockKind::Subject,
        population.subjects.len(),
        &of_population_evaluation(&evaluation),
        &mut boundary_diagnostics,
    );
    let latent_seed = finite_accepted_point.then(|| IterativeTwoStageLatentSeed {
        effects: model.eta_ids.iter().map(|id| id.0.clone()).collect(),
        covariance_factor: model
            .omega_lower()
            .map(<[Vec<f64>]>::to_vec)
            .unwrap_or_default(),
        subjects: seed_subjects,
    });
    let _ = end;
    // The stage reports its last iterate's own evaluation: that is its final point.
    let decompositions = std::mem::take(&mut driver.run.decompositions);
    let objective_decomposition = Some(Box::new(
        decompositions.finish(
            &evaluation.objective_name,
            crate::objective_trace::TraceKind::ExpectationMaximization,
            crate::objective_trace::single_level_point(
                &evaluation,
                population_prior
                    .as_ref()
                    .map(|record| record.components.population_prior),
                true,
            ),
        ),
    ));
    Ok(IterativeTwoStageFitResult {
        objective_decomposition,
        objective_name: ITERATIVE_TWO_STAGE_OBJECTIVE.into(),
        evaluator: evaluation.objective_name.clone(),
        surrogate: CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE.into(),
        optimizer: OptimizerKind::IterativeTwoStage.name().into(),
        metric: "none: a moment update of Omega, a GLS of the mu-referenced population \
                 parameters, and the surrogate's exact Hessian in its trust region"
            .into(),
        rules: driver.rules.clone(),
        model: model.model.clone(),
        objective,
        converged: driver.stop.converged(),
        stop: driver.stop,
        finite_accepted_point,
        total_subjects: population.subjects.len(),
        failures,
        iterations: driver.trace,
        mu_reference: model.mu_reference.clone(),
        regressed_coefficients: driver
            .design
            .regressed
            .iter()
            .map(|c| c.0.clone())
            .collect(),
        unregressed_coefficients: driver
            .design
            .not_regressed
            .iter()
            .map(|(c, why)| (c.0.clone(), why.clone()))
            .collect(),
        conditional_hessian_audit,
        block_evaluations,
        boundary_diagnostics,
        laplace_evaluations: driver.laplace_evaluations,
        surrogate_evaluations: driver.surrogate_evaluations,
        latent_seed,
        held: model.held_parameter_request(),
        execution: (!policy.execution.is_default()).then(|| policy.execution.provenance()),
        population_prior,
    })
}
