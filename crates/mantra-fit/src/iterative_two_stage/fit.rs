//! The iterative two-stage loop (issue #307): one episode over the shared run context, each
//! iteration a complete `LaplaceContinuous` evaluation read as each subject's Gaussian, the
//! shared M-step, and the next evaluation at the candidate.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::{solve_cholesky_forward_substitution, PopulationEvaluation};
use mantra_information::block_evaluations::{of_population_evaluation, BlockEvaluations};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{Result, SubjectId};

use super::result::{
    IterativeTwoStageFitResult, IterativeTwoStageIteration, IterativeTwoStageLatentSeed,
    IterativeTwoStageStop,
};
use super::{FailedSubjectPolicy, IterativeTwoStagePolicy, ITERATIVE_TWO_STAGE_OBJECTIVE};
use crate::episode::{EpisodeDriver, EpisodeEnd, EpisodeStop};
use crate::expectation_maximization::classes;
use crate::expectation_maximization::occasion_replicas::OccasionReplicas;
use crate::expectation_maximization::{
    LatentPoint, MuDesign, SubjectLatentSet, SubjectUpdateFailure, SurrogatePoint,
    CONDITIONAL_GAUSSIAN_MOMENT_SURROGATE,
};
use crate::held_zero_form::HeldAtZero;
use crate::run_context::FitRunContext;
use crate::{FitConfig, OptimizerKind};

const ENTRY_POINT: &str = "fit_iterative_two_stage";
const WHAT: &str = "the iterative two-stage stage (issue #307)";

/// A subject's last good Gaussian, basis-free, for `carry_previous`: one per class on a mixture.
#[derive(Debug, Clone)]
struct CarriedGaussian {
    iteration: usize,
    weight: f64,
    class: Option<usize>,
    eta: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

/// The subjects' sets, the mixture class of each of their points, the failed subjects and the carried ones.
type LatentSets = (
    Vec<SubjectLatentSet>,
    Vec<Vec<Option<usize>>>,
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
    carried: BTreeMap<SubjectId, Vec<CarriedGaussian>>,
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

/// A subject's Gaussians in `found`: at its mode, or on a mixture one at each class's mode with
/// the class's Laplace posterior probability as its weight. Each comes with its class and its
/// latent vector; none where a mode or covariance was not kept.
#[allow(clippy::type_complexity)]
fn gaussians(
    plan: &ExecutableModelPlan,
    found: &mantra_engine::SubjectEvaluation,
) -> Option<Vec<(Option<usize>, LatentPoint, Vec<f64>)>> {
    let gaussian = |s: &mantra_engine::SubjectEvaluation, class, weight| {
        let point = LatentPoint {
            z: s.eta_whitened.clone()?,
            weight,
            covariance: Some(s.conditional_covariance_whitened.clone()?),
        };
        Some((class, point, s.eta.clone()))
    };
    match &found.mixture {
        None => Some(vec![gaussian(found, None, 1.0)?]),
        Some(mixture) => mixture
            .classes
            .iter()
            .map(|class| {
                let k = classes::class_position(plan, &class.class)?;
                gaussian(&class.evaluation, Some(k), class.posterior_probability)
            })
            .collect(),
    }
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
        let mut of_class = Vec::with_capacity(self.population.subjects.len());
        let mut failed = Vec::new();
        let mut carried = Vec::new();
        for subject in &self.population.subjects {
            let id = &subject.subject;
            let found = by_subject
                .get(id)
                .and_then(|s| gaussians(&self.run.model, s));
            match found {
                Some(gaussians) => {
                    self.carried.insert(
                        id.clone(),
                        gaussians
                            .iter()
                            .map(|(class, point, eta)| CarriedGaussian {
                                iteration,
                                weight: point.weight,
                                class: *class,
                                eta: eta.clone(),
                                covariance: congruence(
                                    lower,
                                    point.covariance.as_ref().expect("a Gaussian has one"),
                                ),
                            })
                            .collect(),
                    );
                    of_class.push(gaussians.iter().map(|(class, _, _)| *class).collect());
                    sets.push(SubjectLatentSet::Points {
                        subject: id.clone(),
                        points: gaussians.into_iter().map(|(_, point, _)| point).collect(),
                    });
                }
                None => {
                    let failure = failure_of(id, evaluation);
                    match (self.rules.failed_subject, self.carried.get(id)) {
                        (FailedSubjectPolicy::CarryPrevious, Some(previous)) => {
                            carried.push((id.clone(), previous[0].iteration));
                            of_class.push(previous.iter().map(|g| g.class).collect());
                            sets.push(SubjectLatentSet::Points {
                                subject: id.clone(),
                                points: previous
                                    .iter()
                                    .map(|g| {
                                        Ok(LatentPoint {
                                            z: solve_cholesky_forward_substitution(lower, &g.eta)?,
                                            weight: g.weight,
                                            covariance: Some(whitened(lower, &g.covariance)?),
                                        })
                                    })
                                    .collect::<Result<_>>()?,
                            });
                        }
                        _ => {
                            failed.push(failure.clone());
                            of_class.push(Vec::new());
                            sets.push(SubjectLatentSet::Failed(failure));
                        }
                    }
                }
            }
        }
        Ok((sets, of_class, failed, carried))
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
        let (sets, of_class, failed, carried) = self.latent_sets(iteration, &lower)?;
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
        let mut closed = match crate::expectation_maximization::frem::statistics(
            &model,
            self.population,
            &sets,
            classes::point_classes(&model, &of_class).as_ref(),
            &lower,
            order,
        )
        .and_then(|stats| {
            crate::expectation_maximization::m_step::closed_form_m_step_with_prior(
                &model,
                &stats,
                &self.design,
                order,
                self.run.prior.as_ref().map(|prior| &prior.bound),
                None,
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
            .zip(&of_class)
            .enumerate()
            .map(|(i, (set, of_class))| match set {
                SubjectLatentSet::Points { points, .. } => points
                    .iter()
                    .zip(of_class)
                    .map(|(point, class)| {
                        let shift = closed.shift_of(i, *class);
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
                            class: *class,
                            predictions: None,
                        }
                    })
                    .collect(),
                SubjectLatentSet::Failed(_) => Vec::new(),
            })
            .collect();
        if let Err(error) = crate::expectation_maximization::frem::move_thresholds(
            &mut closed,
            self.population,
            || points.clone(),
            order,
            self.rules.conditional_maximization_steps,
            self.config.gradient_tolerance,
        ) {
            record.refusal = Some(crate::result::rejection_detail(&error));
            self.trace.push(record);
            return Ok(Some(IterativeTwoStageStop::MStepFailed));
        }
        let maximized = match crate::expectation_maximization::surrogate::conditional_maximization(
            closed.base.clone(),
            self.population,
            self.policy,
            points,
            &closed.values,
            closed.omega_moments.as_ref(),
            self.run.prior.as_ref().map(|prior| &prior.bound),
            self.rules.conditional_maximization_steps,
            self.config.gradient_tolerance,
        )? {
            Ok(found) => {
                self.surrogate_evaluations += found.evaluations;
                record.surrogate_before = found.before;
                record.surrogate_after = found.after;
                record.surrogate_iterations = found.iterations;
                record.surrogate_stop = found.stop;
                found.plan
            }
            Err(detail) => {
                // The trust region ran no iteration: the trace says where it stood.
                record.surrogate_stop = Some("InfeasibleStart".into());
                record.refusal = Some(detail);
                self.trace.push(record);
                return Ok(Some(IterativeTwoStageStop::MStepFailed));
            }
        };
        // Each subject's Laplace posterior probability of each class, its points' weights.
        let mut probabilities = Vec::with_capacity(sets.len());
        for (set, of_class) in sets.iter().zip(&of_class) {
            let mut subject = vec![0.0; classes::log_weights(&model).len()];
            if let SubjectLatentSet::Points { points, .. } = set {
                for (point, class) in points.iter().zip(of_class) {
                    if let Some(class) = class {
                        subject[*class] += point.weight;
                    }
                }
            }
            probabilities.push(subject);
        }
        let candidate = match closed.with_covariance(&maximized).and_then(|candidate| {
            classes::with_weights(
                candidate,
                &classes::mean_probabilities(&probabilities, order),
                self.population.subjects.len(),
                self.run.prior.as_ref().map(|prior| &prior.bound),
            )
        }) {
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
        let change = crate::chart::chart_change(&model, &candidate)?;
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
/// plan or population the shared M-step is not derived for is refused by name.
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
    let bound = crate::dispatch::bind_for_fit(initial, population)?;
    // Issue #494: a plan with effects held at zero runs without them.
    if let Some(held) = HeldAtZero::of_stage(&bound, config, WHAT)? {
        let result = fit_iterative_two_stage(held.plan(), population, policy, &held.config)?;
        return held.iterative_two_stage(result);
    }
    // Issue #308: a plan with occasion effects runs in its single-level form.
    if let Some(form) = OccasionReplicas::of(&bound, population, policy, WHAT)? {
        let threads = policy.num_threads;
        let mut result =
            mantra_engine::prepared::region(&form.population.subjects, threads, || {
                fit_in_region(Some(&bound), &form.plan, &form.population, policy, config)
            })??;
        result.model = form.restored(&result.model)?;
        result.single_level_form = Some(form.note());
        return Ok(result);
    }
    // The policy's thread count and the population's prepared streams, as every fitter runs in.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        fit_in_region(None, initial, population, policy, config)
    })?
}

fn fit_in_region(
    named: Option<&ExecutableModelPlan>,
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
    crate::expectation_maximization::refuse_unsupported(initial, population, WHAT)?;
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
    let design = MuDesign::of_plan(
        initial,
        population
            .subjects
            .iter()
            .map(mantra_engine::covariates::resolve_subject_covariates)
            .collect(),
    )?;
    let run = FitRunContext::start_of(
        named.unwrap_or(initial),
        initial,
        population,
        &stage_policy,
        config,
    )?;
    crate::expectation_maximization::frem::refuse_unsupported_prior(
        initial,
        run.prior.as_ref().map(|prior| &prior.bound),
        "the iterative two-stage stage (issue #307)",
    )?;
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
    let modes = classes::whitened_modes(&evaluation, population);
    for (subject, mode) in population.subjects.iter().zip(modes) {
        match mode {
            Some(z) => seed_subjects.push((subject.subject.clone(), z)),
            None => failures.push(failure_of(&subject.subject, &evaluation)),
        }
    }
    let objective = driver.run.objective;
    let finite_accepted_point = objective.is_finite() && failures.is_empty();
    let (population_prior, objective_decomposition) =
        driver.run.expectation_maximization_close()?;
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
    // A mixture has one mode per class, and a seed holds one per subject.
    let seeded = finite_accepted_point && model.population_mixture.is_none();
    let latent_seed = seeded.then(|| IterativeTwoStageLatentSeed {
        effects: model.eta_ids.iter().map(|id| id.0.clone()).collect(),
        covariance_factor: model
            .omega_lower()
            .map(<[Vec<f64>]>::to_vec)
            .unwrap_or_default(),
        subjects: seed_subjects,
    });
    let _ = end;
    Ok(IterativeTwoStageFitResult {
        single_level_form: None,
        held_zero_form: None,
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
