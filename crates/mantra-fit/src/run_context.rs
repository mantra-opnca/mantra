//! The state and bookkeeping every population fit loop carries (issue #231): the current model, the
//! active population and permanent exclusions, the conditional-mode caches, the current evaluation
//! and the trace. An optimizer owns its direction, step rule and stopping rule; it does not own a
//! second copy of how a trial is evaluated, how a failed subject stays in the denominator or how a
//! trace entry gets its evaluation counts.

use crate::population_prior::{BoundPopulationPrior, ResolvedPopulationPrior, VectorOrder};
use crate::{
    apply_coordinates, clear_closure_cache, finalize_result, full_gradient_with_sensitivities,
    is_step_acceptable_armijo, record_sensitivity, with_noise_floor_stop, FitConfig, FitIteration,
    FitResult, JointCoordinates,
};
use mantra_data::SegmentedPopulation;
use mantra_engine::objective_decomposition::SharedTermKind;
use mantra_engine::{
    evaluate_population_with_predicted_seed, MixtureModeCache, PopulationEvaluation,
    SubjectFailure, SubjectModeCache,
};
use mantra_exec::reduce::sum;
use mantra_model::{EtaPredictorMode, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// An expectation-maximization stage's prior record and objective decomposition at its close.
pub(crate) type ExpectationMaximizationClose = (
    Option<Box<crate::population_prior::PopulationPriorRecord>>,
    Option<Box<crate::objective_trace::FitObjectiveDecomposition>>,
);

/// The point the closing evaluation's lower modes give ([`FitRunContext::lower_modes`]).
pub(crate) struct LowerModes {
    pub(crate) trial: Trial,
    /// The blocks whose prior-mean search the closing evaluation kept, in subject order.
    pub(crate) subjects: Vec<String>,
    /// The objective the run held before.
    pub(crate) from: f64,
}

/// A candidate point that evaluated to a finite-or-not objective.
pub(crate) struct Trial {
    pub(crate) model: ExecutableModelPlan,
    pub(crate) evaluation: PopulationEvaluation,
    /// The objective the fit minimizes: the likelihood, plus the population prior when the fit
    /// declares one (issue #202).
    pub(crate) objective: f64,
    /// The term the fit's objective adds to the likelihood at `model`: `-log pi` (issue #202) or
    /// the survival to entry (issue #401), never both; `0` without either.
    pub(crate) population_prior: f64,
    /// Under a population mixture, each class's modes in `evaluation` where the trial is not the
    /// warm evaluation of the point (issue #400: a two-start merge), which [`FitRunContext::adopt`]
    /// records as the classes' warm starts. `None` leaves the class caches as the derivatives at
    /// the adopted point record them.
    pub(crate) mixture_seeds: Option<MixtureModeCache>,
}

/// The accepted point [`FitRunContext::adopt`] replaced, for [`FitRunContext::restore`].
pub(crate) struct PreviousPoint {
    model: ExecutableModelPlan,
    evaluation: PopulationEvaluation,
    objective: f64,
    population_prior: f64,
    cache: SubjectModeCache,
    mixture_cache: MixtureModeCache,
    permanently_excluded: BTreeMap<SubjectId, SubjectFailure>,
}

/// A fit's declared population prior (issue #202): resolved against the start plan once, and
/// bound to the chart order the run steps in.
pub(crate) struct RunPopulationPrior {
    pub(crate) resolved: Arc<ResolvedPopulationPrior>,
    pub(crate) bound: BoundPopulationPrior,
}

impl RunPopulationPrior {
    /// The fit's prior, when it declares one. `initial` is the package's own plan: a stage that
    /// runs a structured plan in its single-level form (issue #494) resolves the prior's effects
    /// and blocks on the package, whose chart coordinates are the form's, in the form's order.
    pub(crate) fn of(config: &FitConfig, initial: &ExecutableModelPlan) -> Result<Option<Self>> {
        let Some(document) = &config.population_prior else {
            return Ok(None);
        };
        let resolved = Arc::new(ResolvedPopulationPrior::resolve(document, initial)?);
        let layout = crate::geometric_uncertainty::layout_of(initial)?;
        let bound = BoundPopulationPrior::bind(Arc::clone(&resolved), &layout, VectorOrder::Chart)?;
        Ok(Some(Self { resolved, bound }))
    }

    /// `-log pi` at a plan.
    pub(crate) fn value_at(&self, model: &ExecutableModelPlan) -> Result<f64> {
        self.bound.value(&crate::read_coordinates(model)?.to_vec())
    }

    /// Each factor's `-log pi` at a plan.
    pub(crate) fn factor_values_at(&self, model: &ExecutableModelPlan) -> Result<Vec<f64>> {
        self.bound
            .factor_values(&crate::read_coordinates(model)?.to_vec())
    }
}

pub(crate) struct FitRunContext<'a> {
    pub(crate) population: &'a SegmentedPopulation,
    pub(crate) policy: &'a RuntimePolicy,
    pub(crate) config: &'a FitConfig,
    /// The last accepted model.
    pub(crate) model: ExecutableModelPlan,
    /// The population trials are evaluated on: everything, or everything but the permanently
    /// excluded subjects when captured failures are not retried. The caller's own population
    /// until a subject is excluded, so that nothing is copied per accepted step and the streams
    /// a run prepares for its subjects are found at their addresses (issue #17).
    pub(crate) active_population: Cow<'a, SegmentedPopulation>,
    pub(crate) cache: SubjectModeCache,
    pub(crate) mixture_cache: MixtureModeCache,
    pub(crate) permanently_excluded: BTreeMap<SubjectId, SubjectFailure>,
    /// The evaluation of `model`, and its objective (the likelihood plus any population prior).
    pub(crate) evaluation: PopulationEvaluation,
    pub(crate) objective: f64,
    /// The objective's added term at `model` ([`Trial::population_prior`]).
    pub(crate) population_prior: f64,
    /// The fit's declared population prior.
    pub(crate) prior: Option<RunPopulationPrior>,
    /// The survival to entry an `origin_population` fit divides by (issue #401); never beside a
    /// prior.
    pub(crate) selection: Option<crate::entry_selection::RunEntrySelection>,
    trace: Vec<FitIteration>,
    /// Why a line-search fit ended at a point it had accepted, when it did
    /// ([`Self::stop_at_accepted_point`]).
    stopped_at_accepted_point: Option<String>,
    /// The point before the step [`Self::stop_at_accepted_point`] kept, until the kept point's
    /// closing evaluation is in ([`Self::lower_modes`]).
    before_kept_step: Option<PreviousPoint>,
    /// Why that step was not kept after all: its point's closing evaluation failed too.
    kept_step_dropped: Option<String>,
    /// The number the current episode's first iteration has in the trace (issue #286): zero for
    /// the first episode, so a fit of one episode numbers its iterations as it always did.
    iteration_offset: usize,
    /// Whether the current episode continues the run from a point the saddle audit moved to,
    /// rather than from the fit's start point (issue #286).
    resumed: bool,
    /// The objective decomposed at the start and at every point the run adopted (issue #225).
    pub(crate) decompositions: crate::objective_trace::AcceptedDecompositions,
    /// The closing evaluation of the current point, when an episode fitter has run it before
    /// finishing ([`Self::lower_modes`]); any new point discards it.
    closing: Option<crate::finalize::ClosingEvaluation<'a>>,
    /// What the run reads at a point after its gradient (issue #425): the gradient alone unless
    /// the fitter reads the closure's curvature there too ([`Self::reads_curvature_beside_gradient`]).
    gradient_use: crate::derivatives::GradientUse,
}

/// Refuses a population too small to estimate Omega. Omega's log-Cholesky block has
/// `eta_dimension * (eta_dimension + 1) / 2` free coordinates; with fewer subjects than that,
/// population covariance estimation is not well-posed (the objective has an unbounded ascent
/// direction shrinking some Cholesky diagonal to zero) and fails downstream with an opaque
/// numerical error instead of this explicit one. A proper inverse-Wishart on every Omega
/// coordinate (issue #202) makes the posterior well-posed whatever the subject count. Every
/// single-level fit checks it before its first evaluation, and so does a request's preview
/// (`mantra job submit --dry-run`, issue #189), in the same words. A request that declares
/// [`FitConfig::allow_fewer_subjects_than_omega_coordinates`] (issue #502) is not refused; its
/// result carries [`fewer_subjects_diagnostic`].
pub fn validate_population_size(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> Result<()> {
    validate_size_of(initial, initial, population, config)
}

/// [`validate_population_size`] of `initial`, the single-level form of the package's plan `named`.
fn validate_size_of(
    named: &ExecutableModelPlan,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> Result<()> {
    let omega_dimension = initial.omega_coordinate_dimension();
    let prior = RunPopulationPrior::of(config, named)?;
    let omega_held_by_prior = prior
        .as_ref()
        .is_some_and(|prior| prior.resolved.covers_omega_properly(omega_dimension));
    let refuses = !omega_held_by_prior && !config.allow_fewer_subjects_than_omega_coordinates;
    // Issue #494: where a subject is a group, each level's covariance is held against that level's
    // own draws.
    if let Some(form) = mantra_engine::subject_unit::of(initial) {
        let short = (form.levels().iter()).find(|level| level.draws < level.coordinates);
        return match short.filter(|_| refuses) {
            None => Ok(()),
            Some(level) => Err(MantraError::Validation(format!(
                "the {} level's covariance has {} free log-Cholesky coordinates and the \
                 population only {} draws of its effects; its estimation is not well-posed with \
                 fewer draws than free parameters (declare \
                 `allow_fewer_subjects_than_omega_coordinates`, \
                 `--allow-fewer-subjects-than-omega-coordinates`, to fit it all the same)",
                level.level, level.coordinates, level.draws
            ))),
        };
    }
    if population.subjects.len() < omega_dimension && refuses {
        return Err(MantraError::Validation(format!(
            "Omega has {omega_dimension} free log-Cholesky coordinates (eta dimension {}) but the \
             population has only {} subjects; population Omega/residual estimation is not \
             well-posed with fewer subjects than Omega has free parameters (declare \
             `allow_fewer_subjects_than_omega_coordinates`, \
             `--allow-fewer-subjects-than-omega-coordinates`, to fit it all the same)",
            initial.eta_dimension(),
            population.subjects.len()
        )));
    }
    Ok(())
}

/// What a fit that ran under [`FitConfig::allow_fewer_subjects_than_omega_coordinates`] says of
/// the point it reports (issue #502), or `None` where the population is large enough or a proper
/// prior holds Omega: the refusal [`validate_population_size`] would have made, as a finding.
pub(crate) fn fewer_subjects_diagnostic(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    config: &FitConfig,
) -> Result<Option<String>> {
    if !config.allow_fewer_subjects_than_omega_coordinates {
        return Ok(None);
    }
    let undeclared = FitConfig {
        allow_fewer_subjects_than_omega_coordinates: false,
        ..config.clone()
    };
    if validate_population_size(model, population, &undeclared).is_ok() {
        return Ok(None);
    }
    // Where a subject is a group, the counts are of the level that is short (issue #494).
    let form = mantra_engine::subject_unit::of(model);
    let short = form
        .as_ref()
        .and_then(|form| (form.levels().iter()).find(|level| level.draws < level.coordinates));
    let counts = match short {
        Some(level) => format!(
            "{} draws of the {} level's effects and {} free log-Cholesky coordinates of their \
             covariance",
            level.draws, level.level, level.coordinates
        ),
        None => format!(
            "{} subjects and {} free Omega log-Cholesky coordinates (eta dimension {})",
            population.subjects.len(),
            model.omega_coordinate_dimension(),
            model.eta_dimension()
        ),
    };
    Ok(Some(format!(
        "fewer_subjects_than_omega_coordinates: the fit was declared to run with {counts}; the \
         data do not determine such a covariance, so the point is where the search stopped and \
         its uncertainty is not qualified"
    )))
}

/// Whether a request moves no parameter: the importance-sampling evaluation, and a trained
/// encoder read with no iterations. Such a request has a value for any number of subjects, so
/// [`validate_population_size`] is not asked of it, by its stage or by a request's preview.
pub(crate) fn moves_no_parameter(optimizer: crate::OptimizerKind, config: &FitConfig) -> bool {
    let reads_an_encoder = config
        .variational
        .as_ref()
        .is_some_and(|rules| rules.iterations == 0);
    optimizer == crate::OptimizerKind::ImportanceSampling
        || (optimizer == crate::OptimizerKind::Variational && reads_an_encoder)
}

/// Whether [`validate_population_size`] is asked of this request, by its stage and by its preview
/// alike. Beside the requests that move no parameter it is not asked of a SAEM stage that
/// evaluates no marginal objective, nor of a variational run whose Omega is diagonal: neither
/// steps on an objective that falls without bound as a variance goes to zero, and a diagonal
/// Omega's variances are each estimated from every subject (issue #448's 62 variances over eight
/// subjects). A variational run with a free covariance is still asked.
pub fn asks_population_size(
    optimizer: crate::OptimizerKind,
    config: &FitConfig,
    initial: &ExecutableModelPlan,
) -> bool {
    use crate::OptimizerKind;
    let sampled_only = optimizer == OptimizerKind::Saem
        && config
            .saem
            .as_ref()
            .is_some_and(|rules| !rules.marginal_evaluation);
    let diagonal_bound = optimizer == OptimizerKind::Variational
        && initial.omega_coordinate_dimension() == initial.omega_free_dimension();
    !(moves_no_parameter(optimizer, config) || sampled_only || diagonal_bound)
}

impl<'a> FitRunContext<'a> {
    /// Clears the per-fit caches and evaluation counters, checks that Omega is estimable from this population, and
    /// evaluates the initial model.
    pub(crate) fn start(
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a FitConfig,
    ) -> Result<Self> {
        Self::start_of(initial, initial, population, policy, config)
    }

    /// [`Self::start`] on `initial`, the single-level form of the package's plan `named` (or that
    /// plan itself), which a population prior is resolved on.
    pub(crate) fn start_of(
        named: &ExecutableModelPlan,
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a FitConfig,
    ) -> Result<Self> {
        validate_size_of(named, initial, population, config)?;
        Self::begin(named, initial, population, policy, config, true)
    }

    /// [`Self::start`] for a stage that moves no parameter: any number of subjects has a value at
    /// the point given, so a held-out sample smaller than Omega's coordinates is scored.
    pub(crate) fn start_evaluation(
        named: &ExecutableModelPlan,
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a FitConfig,
    ) -> Result<Self> {
        Self::begin(named, initial, population, policy, config, false)
    }

    fn begin(
        named: &ExecutableModelPlan,
        initial: &ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        config: &'a FitConfig,
        estimates_omega: bool,
    ) -> Result<Self> {
        // The evaluation counters are per thread and outlive a fit: without this a fitter called
        // directly reports the previous fit's closing evaluations in its first trace entry.
        mantra_engine::eval_counts::reset();
        clear_closure_cache();
        let mut cache = SubjectModeCache::new();
        let mixture_cache = MixtureModeCache::new();
        // A stage hand-over's modes (issue #307): where each subject's first search begins.
        if let Some(start) = &config.latent_start {
            for (subject, eta) in &start.modes {
                cache.record(subject.clone(), eta.clone());
            }
        }

        let omega_dimension = initial.omega_coordinate_dimension();
        let prior = RunPopulationPrior::of(config, named)?;
        let selection = crate::entry_selection::RunEntrySelection::of(config);
        let omega_held_by_prior = prior
            .as_ref()
            .is_some_and(|prior| prior.resolved.covers_omega_properly(omega_dimension));

        let mut permanently_excluded = BTreeMap::new();
        let active_population = active_population(population, policy, &permanently_excluded);
        let evaluation = mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
            initial,
            &active_population,
            policy,
            config.marginal_approximation,
            Some(&cache),
            None,
            Some(&mixture_cache),
        )?;
        let population_prior = match (&prior, &selection) {
            (Some(prior), _) => prior.value_at(initial)?,
            (None, Some(selection)) => selection.value_beside(&evaluation, initial, policy)?,
            (None, None) => 0.0,
        };
        let adds_a_term = prior.is_some() || selection.is_some();
        let objective = with_added(evaluation.objective_value()?, adds_a_term, population_prior);
        record_failures(policy, &evaluation, &mut permanently_excluded);
        // Issue #502: a declared fit keeps going on any subject that evaluated.
        let declared_few =
            config.allow_fewer_subjects_than_omega_coordinates && evaluation.evaluated_subjects > 0;
        if estimates_omega
            && evaluation.evaluated_subjects < omega_dimension
            && !omega_held_by_prior
            && !declared_few
        {
            return Err(MantraError::Numerical(format!(
                "only {} subjects successfully evaluated, but Omega estimation requires at least {omega_dimension} subjects",
                evaluation.evaluated_subjects
            )));
        }

        let decompositions = crate::objective_trace::AcceptedDecompositions::new(
            crate::objective_trace::single_level_point(
                &evaluation,
                added_term(&prior, &selection, population_prior),
                true,
            ),
        );
        Ok(Self {
            decompositions,
            population,
            policy,
            config,
            model: initial.clone(),
            active_population,
            cache,
            mixture_cache,
            permanently_excluded,
            evaluation,
            objective,
            population_prior,
            prior,
            selection,
            trace: Vec::new(),
            stopped_at_accepted_point: None,
            before_kept_step: None,
            kept_step_dropped: None,
            iteration_offset: 0,
            resumed: false,
            closing: None,
            gradient_use: crate::derivatives::GradientUse::Alone,
        })
    }

    /// Declares that the fitter reads the closure's curvature at each point it takes a gradient
    /// at (natural gradient's diagonal curvature), so the gradient comes from the closure that
    /// also gives it, once (issue #425).
    pub(crate) fn reads_curvature_beside_gradient(&mut self) {
        self.gradient_use = crate::derivatives::GradientUse::BesideCurvature;
    }

    /// The joint gradient at the accepted point `coordinates` of the current model.
    ///
    /// Issue #138: when the eta predictor is on, each subject's `d(eta_hat)/d(theta)` comes out of
    /// the same closure evaluation (no second solve) and is recorded as the accepted base the next
    /// line-search trials predict from.
    pub(crate) fn gradient(&mut self, coordinates: &JointCoordinates) -> Result<JointCoordinates> {
        let gradient = gradient_recording_sensitivities(
            &self.model,
            &self.active_population,
            self.policy,
            self.config.marginal_approximation,
            coordinates,
            &mut self.cache,
            &mut self.mixture_cache,
            self.gradient_use,
        )?;
        self.with_added_gradient(&self.model, coordinates, gradient)
    }

    /// `gradient` plus the gradient of the objective's added term at `coordinates`, a point of
    /// `model`, when there is one.
    fn with_added_gradient(
        &self,
        model: &ExecutableModelPlan,
        coordinates: &JointCoordinates,
        gradient: JointCoordinates,
    ) -> Result<JointCoordinates> {
        if let Some(selection) = &self.selection {
            let added = selection.gradient(model, coordinates, self.policy)?;
            let mut values = gradient.to_vec();
            for (value, add) in values.iter_mut().zip(added.to_vec()) {
                *value += add;
            }
            return Ok(gradient.with_vec(&values));
        }
        let Some(prior) = &self.prior else {
            return Ok(gradient);
        };
        let mut values = gradient.to_vec();
        prior
            .bound
            .add_gradient(&coordinates.to_vec(), &mut values)?;
        Ok(gradient.with_vec(&values))
    }

    /// The likelihood part of the current objective.
    pub(crate) fn likelihood_objective(&self) -> f64 {
        self.objective - self.population_prior
    }

    /// An expectation-maximization stage's close at its last iterate (issue #345): the MAP
    /// record of its declared population prior (issue #202), and its path of accepted points
    /// closed by the iterate's own evaluation, which is the stage's final point.
    pub(crate) fn expectation_maximization_close(
        &mut self,
    ) -> Result<ExpectationMaximizationClose> {
        let population_prior = match &self.prior {
            Some(prior) => Some(Box::new(prior.resolved.record(
                &self.evaluation.objective_name,
                self.likelihood_objective(),
                &prior.factor_values_at(&self.model)?,
            ))),
            None => None,
        };
        let decomposition = std::mem::take(&mut self.decompositions).finish(
            &self.evaluation.objective_name,
            crate::objective_trace::TraceKind::ExpectationMaximization,
            crate::objective_trace::single_level_point(
                &self.evaluation,
                population_prior.as_ref().map(|record| {
                    (
                        SharedTermKind::PopulationPrior,
                        record.components.population_prior,
                    )
                }),
                true,
            ),
        );
        Ok((population_prior, Some(Box::new(decomposition))))
    }

    /// Makes a trial the current point without the bookkeeping of [`Self::adopt`]: its model,
    /// evaluation, objective and prior value.
    pub(crate) fn set_point(&mut self, trial: Trial) {
        self.model = trial.model;
        self.objective = trial.objective;
        self.evaluation = trial.evaluation;
        self.population_prior = trial.population_prior;
        self.record_point();
    }

    /// Records the current point as one the run accepted (issue #225).
    fn record_point(&mut self) {
        crate::ode_solver::point_accepted(&self.model, self.population);
        self.closing = None;
        let added = added_term(&self.prior, &self.selection, self.population_prior);
        self.decompositions
            .accept(crate::objective_trace::single_level_point(
                &self.evaluation,
                added,
                false,
            ));
    }

    /// [`Self::gradient`] at a model that has been accepted but not yet adopted as current.
    pub(crate) fn gradient_at(
        &mut self,
        model: &ExecutableModelPlan,
        coordinates: &JointCoordinates,
    ) -> Result<JointCoordinates> {
        let gradient = gradient_recording_sensitivities(
            model,
            &self.active_population,
            self.policy,
            self.config.marginal_approximation,
            coordinates,
            &mut self.cache,
            &mut self.mixture_cache,
            self.gradient_use,
        )?;
        self.with_added_gradient(model, coordinates, gradient)
    }

    /// Evaluates the candidate at `coordinates`, seeding each subject's mode search from the
    /// accepted point. `None` when the candidate cannot be built or evaluated — the search treats
    /// that as an unresolved trial, never as a step.
    ///
    /// `AcceptedStep` only predicts the first (undamped) trial of an outer iteration — the one most
    /// likely to move the mode appreciably; backtracked trials fall back to the plain last-accepted
    /// seed (issue #118). `AcceptedStepAndLineSearch` predicts every trial from the same accepted
    /// base, never from a rejected trial.
    pub(crate) fn evaluate_trial(
        &self,
        coordinates: &JointCoordinates,
        trial: usize,
    ) -> Option<Trial> {
        let predict_this_trial = match self.policy.eta_predictor {
            EtaPredictorMode::AcceptedStepAndLineSearch => true,
            EtaPredictorMode::AcceptedStep => trial == 0,
            EtaPredictorMode::Off => false,
        };
        let target_theta = predict_this_trial.then(|| coordinates.to_theta_order_vec());
        self.try_trial(coordinates, target_theta.as_deref()).ok()
    }

    /// Builds and evaluates the candidate at `coordinates`, seeding each subject's mode search
    /// from the accepted point (and from `target_theta` through the recorded sensitivities when a
    /// predictor target is given). The error says why a candidate could not be scored.
    pub(crate) fn try_trial(
        &self,
        coordinates: &JointCoordinates,
        target_theta: Option<&[f64]>,
    ) -> Result<Trial> {
        let model = apply_coordinates(&self.model, coordinates)?;
        self.try_plan(model, target_theta)
    }

    /// [`Self::try_trial`] at a candidate plan that is already built (issue #307: the plan an EM
    /// M-step wrote), with the same pivot-floor refusal, warm modes and evaluation.
    pub(crate) fn try_plan(
        &self,
        model: ExecutableModelPlan,
        target_theta: Option<&[f64]>,
    ) -> Result<Trial> {
        crate::chart::require_covariance_pivots_above_floor(
            &model,
            self.config.covariance_pivot_floor()?,
        )?;
        mantra_engine::eval_counts::bump_trial();
        // Issue #252: a multi-node approximation evaluates the adaptive grid (a mixture class by
        // class, from its own warm start); the default is the historical path, mixture cache
        // included.
        let evaluation = if crate::adaptive_closure::NonLaplace::of(
            self.config.marginal_approximation,
        )
        .is_some()
        {
            mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
                &model,
                &self.active_population,
                self.policy,
                self.config.marginal_approximation,
                Some(&self.cache),
                target_theta,
                Some(&self.mixture_cache),
            )?
        } else if mantra_engine::ode_batch::is_installed()
            && mantra_engine::check_populations_together(&model, self.policy).is_ok()
        {
            // The same evaluation, its mode searches a pass at a time at the installed back end
            // (issue #480).
            mantra_engine::evaluate_population_together_with_predicted_seed(
                &model,
                &self.active_population,
                self.policy,
                Some(&self.cache),
                target_theta,
            )?
        } else {
            evaluate_population_with_predicted_seed(
                &model,
                &self.active_population,
                self.policy,
                Some(&self.cache),
                target_theta,
                Some(&self.mixture_cache),
            )?
        };
        let population_prior = match &self.selection {
            Some(selection) => selection.value_beside(&evaluation, &model, self.policy)?,
            None => self.prior_at(&model)?,
        };
        let objective = self.with_added(evaluation.objective_value()?, population_prior);
        Ok(Trial {
            model,
            evaluation,
            objective,
            population_prior,
            mixture_seeds: None,
        })
    }

    /// The objective with its added term of value `value` ([`Trial::population_prior`]).
    fn with_added(&self, likelihood: f64, value: f64) -> f64 {
        with_added(likelihood, self.adds_a_term(), value)
    }

    /// Whether the objective is the likelihood plus another term.
    fn adds_a_term(&self) -> bool {
        self.prior.is_some() || self.selection.is_some()
    }

    /// `-log pi` at `model`; `0` without a prior.
    pub(crate) fn prior_at(&self, model: &ExecutableModelPlan) -> Result<f64> {
        match &self.prior {
            Some(prior) => prior.value_at(model),
            None => Ok(0.0),
        }
    }

    /// The current point evaluated again with every conditional-mode search started afresh, as the
    /// first evaluation of a fit is, rather than from the modes the point was reached with (issue
    /// #34). Two such evaluations agree to the conditional-mode tolerance, which is what the
    /// trust region's stop at the objective's resolution measures with it.
    ///
    /// Returns the trial to adopt and the objective of the evaluation with every search started
    /// afresh. Where the plan compares two starts (issue #392), the trial keeps each subject at
    /// the fresh mode unless its current one is resolvably lower; otherwise it is the fresh
    /// evaluation itself.
    pub(crate) fn cold_trial(&self) -> Result<(Trial, f64)> {
        mantra_engine::eval_counts::bump_trial();
        let cold = crate::two_start::evaluate(
            &self.model,
            &self.active_population,
            self.policy,
            self.config,
            None,
            None,
        )?;
        if self.selection.is_some() {
            crate::entry_selection::require_every_subject(&cold, "the scored records")?;
        }
        let fresh_objective = self.with_added(cold.objective_value()?, self.population_prior);
        let (evaluation, mixture_seeds) = if crate::two_start::compares_two_starts(&self.model) {
            let merged = crate::two_start::merge_two_starts(
                &self.model,
                &self.active_population,
                self.policy,
                self.config,
                self.evaluation.clone(),
                cold,
                crate::conditional_hessian_audit::ModeStart::PriorMean,
            )?;
            (merged.evaluation, merged.mixture_seeds)
        } else {
            (cold, None)
        };
        let objective = self.with_added(evaluation.objective_value()?, self.population_prior);
        Ok((
            Trial {
                model: self.model.clone(),
                evaluation,
                objective,
                population_prior: self.population_prior,
                mixture_seeds,
            },
            fresh_objective,
        ))
    }

    /// Makes an accepted trial the current point: its model, evaluation and objective, its modes
    /// as the next warm start, and its failed subjects in the report. Returns the point it
    /// replaced, which [`Self::restore`] puts back if the derivatives the optimizer needs at the
    /// new point cannot be computed (issue #270).
    pub(crate) fn adopt(&mut self, trial: Trial) -> PreviousPoint {
        let previous = PreviousPoint {
            model: std::mem::replace(&mut self.model, trial.model),
            evaluation: std::mem::replace(&mut self.evaluation, trial.evaluation),
            objective: std::mem::replace(&mut self.objective, trial.objective),
            population_prior: std::mem::replace(&mut self.population_prior, trial.population_prior),
            cache: self.cache.clone(),
            mixture_cache: self.mixture_cache.clone(),
            permanently_excluded: self.permanently_excluded.clone(),
        };
        self.cache.record_from_population(&self.evaluation);
        if let Some(seeds) = trial.mixture_seeds {
            self.mixture_cache = seeds;
        }
        self.record_current_failures_and_refresh_population();
        self.record_point();
        previous
    }

    /// Undoes [`Self::adopt`]: the run is at the point it had, with the caches and exclusions it
    /// had there, so the next trial is evaluated exactly as if the adopted one had been rejected.
    pub(crate) fn restore(&mut self, previous: PreviousPoint) {
        self.closing = None;
        self.decompositions.revert();
        self.model = previous.model;
        self.evaluation = previous.evaluation;
        self.objective = previous.objective;
        self.population_prior = previous.population_prior;
        self.cache = previous.cache;
        self.mixture_cache = previous.mixture_cache;
        self.permanently_excluded = previous.permanently_excluded;
        self.active_population =
            active_population(self.population, self.policy, &self.permanently_excluded);
    }

    /// Whether `trial` meets the Armijo threshold against the current evaluation, compared on the
    /// subjects both evaluated when either has failures.
    pub(crate) fn accepts(&self, trial: &Trial, threshold: f64) -> bool {
        is_step_acceptable_armijo(
            &self.evaluation,
            &trial.evaluation,
            (self.objective, self.population_prior),
            (trial.objective, trial.population_prior),
            threshold,
            self.policy.execution.reduction(),
        )
    }

    /// The current and the candidate objective over the subjects the current evaluation holds, so a
    /// subject that dropped out of the candidate is not read as an improvement. Each includes its
    /// point's added term: a population prior belongs to no subject (issue #202), and a survival to
    /// entry is only ever beside an evaluation of every subject (issue #401).
    pub(crate) fn common_subject_objectives(&self, trial: &Trial) -> (f64, f64) {
        let (current, candidate) = self.common_subject_likelihoods(&trial.evaluation);
        if !self.adds_a_term() {
            return (current, candidate);
        }
        (
            current + self.population_prior,
            candidate + trial.population_prior,
        )
    }

    fn common_subject_likelihoods(&self, candidate: &PopulationEvaluation) -> (f64, f64) {
        let order = self.policy.execution.reduction();
        let current = sum(
            order,
            self.evaluation.subjects.iter().map(|s| s.laplace_nll),
        );
        let current_set: BTreeSet<_> = self
            .evaluation
            .subjects
            .iter()
            .map(|s| &s.subject)
            .collect();
        let candidate = sum(
            order,
            candidate
                .subjects
                .iter()
                .filter(|s| current_set.contains(&s.subject))
                .map(|s| s.laplace_nll),
        );
        (current, candidate)
    }

    /// The objective decrease a candidate achieves over the subjects the current evaluation holds,
    /// or `None` when one of them did not evaluate in the candidate: a subject dropping out is not
    /// an improvement, and the step is rejected.
    pub(crate) fn reduction_on_surviving_subjects(&self, trial: &Trial) -> Option<f64> {
        let reduction = self.likelihood_reduction_on_surviving_subjects(&trial.evaluation)?;
        if !self.adds_a_term() {
            return Some(reduction);
        }
        Some(reduction + (self.population_prior - trial.population_prior))
    }

    fn likelihood_reduction_on_surviving_subjects(
        &self,
        candidate: &PopulationEvaluation,
    ) -> Option<f64> {
        let current_set: BTreeSet<_> = self
            .evaluation
            .subjects
            .iter()
            .map(|s| &s.subject)
            .collect();
        let candidate_map: BTreeMap<_, _> = candidate
            .subjects
            .iter()
            .map(|s| (&s.subject, s.laplace_nll))
            .collect();
        if !current_set.iter().all(|s| candidate_map.contains_key(s)) {
            return None;
        }
        let order = self.policy.execution.reduction();
        let current = sum(
            order,
            self.evaluation.subjects.iter().map(|s| s.laplace_nll),
        );
        let candidate = sum(
            order,
            current_set.iter().map(|s| *candidate_map.get(s).unwrap()),
        );
        Some(current - candidate)
    }

    /// Keeps the subjects that failed in an accepted evaluation in the report, and drops them from
    /// the population later trials run on when captured failures are not retried.
    pub(crate) fn record_failures_and_refresh_population(
        &mut self,
        accepted: &PopulationEvaluation,
    ) {
        record_failures(self.policy, accepted, &mut self.permanently_excluded);
        self.active_population =
            active_population(self.population, self.policy, &self.permanently_excluded);
    }

    /// [`Self::record_failures_and_refresh_population`] for the evaluation already adopted as
    /// current.
    pub(crate) fn record_current_failures_and_refresh_population(&mut self) {
        record_failures(
            self.policy,
            &self.evaluation,
            &mut self.permanently_excluded,
        );
        self.active_population =
            active_population(self.population, self.policy, &self.permanently_excluded);
    }

    /// Ends a line-search fit at a point it has accepted, when the gradient, metric or transport
    /// it would continue from cannot be computed there (issue #270). The step was a decrease the
    /// search accepted, so it is kept: `accepted` is its trial when the run has not adopted it
    /// yet. The fit is not converged, and its report says why.
    ///
    /// The step is kept only while its point can be evaluated again. The trial's value came from
    /// mode searches started at the point before; started at their own ends, as the derivatives
    /// and the closing evaluation start them, they can end where a block has no Laplace term
    /// (issue #502: eight subjects and 36 covariance coordinates, the objective falling along a
    /// conditional Hessian going singular). The closing evaluation then fails as the derivatives
    /// did, and the fit ends at the point before the step ([`Self::lower_modes`]), which had
    /// both, where it was once lost whole.
    pub(crate) fn stop_at_accepted_point(&mut self, accepted: Option<Trial>, error: &MantraError) {
        if let Some(trial) = accepted {
            self.before_kept_step = Some(PreviousPoint {
                model: std::mem::replace(&mut self.model, trial.model),
                evaluation: std::mem::replace(&mut self.evaluation, trial.evaluation),
                objective: std::mem::replace(&mut self.objective, trial.objective),
                population_prior: std::mem::replace(
                    &mut self.population_prior,
                    trial.population_prior,
                ),
                // The starts and exclusions as the step left them: a start is only a start.
                cache: self.cache.clone(),
                mixture_cache: self.mixture_cache.clone(),
                permanently_excluded: self.permanently_excluded.clone(),
            });
            self.record_point();
        }
        self.stopped_at_accepted_point = Some(crate::rejection_detail(error));
    }

    /// The closing evaluation of the current point ([`crate::finalize::closing_evaluation`]).
    fn closing_evaluation(&self) -> Result<crate::finalize::ClosingEvaluation<'a>> {
        #[cfg(test)]
        crate::trust_region::refresh_fault::check_closing()?;
        crate::finalize::closing_evaluation(
            &self.model,
            self.population,
            self.policy,
            self.config,
            &self.permanently_excluded,
            Some(&self.cache),
            Some(&self.mixture_cache),
        )
    }

    /// Appends a trace entry, numbered in the run (an episode counts its own iterations from
    /// zero) and stamped with the evaluations spent since the previous one.
    pub(crate) fn push(&mut self, entry: FitIteration) {
        let entry = FitIteration {
            iteration: entry.iteration + self.iteration_offset,
            ..entry
        };
        self.decompositions.label(&entry);
        self.trace.push(stamped(entry));
    }

    /// The number of iterations the run has recorded, over every episode.
    pub(crate) fn iterations_recorded(&self) -> usize {
        self.trace.len()
    }

    /// Starts an episode that continues the run from a point the saddle audit moved to (issue
    /// #286): its iterations are numbered after the ones recorded, and the derivatives at its
    /// first point are those of a point the run accepted, so a failure to compute them ends the
    /// fit there instead of failing it ([`Self::is_resumed`]).
    pub(crate) fn resume_episode(&mut self) {
        self.iteration_offset = self.trace.len();
        self.resumed = true;
    }

    /// Whether the current episode continues the run from a point the saddle audit adopted.
    pub(crate) fn is_resumed(&self) -> bool {
        self.resumed
    }

    /// The number the current episode's iteration `local` has in the trace.
    pub(crate) fn run_iteration(&self, local: usize) -> usize {
        local + self.iteration_offset
    }

    /// The closing evaluation of the current point (issue #392), kept for [`Self::finish`], and
    /// the point at the lower modes it found when they lower the objective resolvably: the same
    /// parameters with each such subject at its prior-mean mode, as a trial to adopt and resume
    /// from (issue #385). `None` where the closing evaluation keeps the point's objective.
    pub(crate) fn lower_modes(&mut self) -> Result<Option<LowerModes>> {
        let closing = match (self.closing_evaluation(), self.before_kept_step.take()) {
            (Ok(closing), _) => closing,
            // The point of a step kept without its derivatives cannot be evaluated again either:
            // the fit ends at the point before it.
            (Err(error), Some(previous)) => {
                self.restore(previous);
                self.kept_step_dropped = Some(crate::rejection_detail(&error));
                self.closing_evaluation()?
            }
            (Err(error), None) => return Err(error),
        };
        let lower = match &closing.not_converged {
            None => None,
            Some(_) => {
                let evaluation = closing.evaluation.clone();
                let objective =
                    self.with_added(evaluation.objective_value()?, self.population_prior);
                let subjects = crate::two_start::switched_blocks(&closing.start_dependent_modes);
                Some(LowerModes {
                    trial: Trial {
                        model: self.model.clone(),
                        evaluation,
                        objective,
                        population_prior: self.population_prior,
                        mixture_seeds: closing.mixture_seeds.clone(),
                    },
                    subjects,
                    from: self.objective,
                })
            }
        };
        self.closing = Some(closing);
        Ok(lower)
    }

    /// The Laplace blocks of the accepted point with their prior-whitened curvature (issue #271).
    pub(crate) fn block_curvatures(
        &self,
    ) -> Vec<mantra_engine::prior_whitened_curvature::BlockCurvature> {
        mantra_engine::prior_whitened_curvature::single_level_block_curvatures(
            &self.model,
            &self.active_population,
            self.policy,
            &self.evaluation,
        )
    }

    /// The opt-in stop on a nearly singular block (issue #271), for a line-search loop: `true`
    /// when the accepted point has one, with the reason already in the trace.
    pub(crate) fn stops_on_a_nearly_singular_block(
        &mut self,
        iteration: usize,
        gradient_norm: f64,
    ) -> bool {
        let Some(detail) =
            crate::conditional_hessian_audit::stop_detail(self.config, || self.block_curvatures())
        else {
            return false;
        };
        self.push(crate::conditional_hessian_audit::stop_entry(
            iteration,
            self.objective,
            gradient_norm,
            None,
            detail,
        ));
        true
    }

    #[cfg(test)]
    pub(crate) fn trace(&self) -> &[FitIteration] {
        &self.trace
    }

    /// The accepted point as the tests of a failed commit compare it: model, evaluation, caches
    /// and exclusions.
    #[cfg(test)]
    pub(crate) fn accepted_point(&self) -> String {
        format!(
            "{:?}",
            (
                &self.model.model,
                &self.evaluation,
                self.objective,
                &self.cache,
                &self.mixture_cache,
                &self.permanently_excluded,
                self.active_population.subjects.len(),
            )
        )
    }

    pub(crate) fn finish(
        self,
        method: (&str, &str),
        converged: bool,
        resolution_stop: Option<crate::acceptance::ResolutionStop>,
    ) -> Result<FitResult> {
        let stopped = self.stopped_at_accepted_point;
        let dropped = self.kept_step_dropped;
        let decompositions = self.decompositions;
        let mut result = with_noise_floor_stop(
            finalize_result(
                method,
                self.model,
                self.population,
                self.policy,
                self.config,
                converged,
                self.trace,
                &self.permanently_excluded,
                Some(&self.cache),
                Some(&self.mixture_cache),
                self.prior.as_ref().map(|prior| &prior.resolved),
                self.closing,
            )?,
            resolution_stop,
        )?;
        crate::objective_trace::close(
            decompositions,
            &mut result,
            crate::objective_trace::TraceKind::OptimizerIterations,
        );
        match (stopped, dropped) {
            (Some(detail), None) => result.boundary_diagnostics.push(format!(
                "the fit stopped at the last point it accepted: the derivatives the optimizer \
                 continues from could not be computed there ({detail}); it is not converged"
            )),
            (Some(detail), Some(closing)) => result.boundary_diagnostics.push(format!(
                "the fit stopped at the point before the last step it accepted: at that step's \
                 point the derivatives the optimizer continues from could not be computed \
                 ({detail}) and neither could its closing evaluation ({closing}), so the step \
                 is not kept; it is not converged"
            )),
            (None, _) => {}
        }
        Ok(result)
    }
}

/// A trace entry carrying the evaluations spent on this thread since the previous entry. The one
/// place a fit loop reads the evaluation counters, and so the one place a finalized iteration is
/// reported to a progress observer (issue #76), with the values the trace stores.
pub(crate) fn stamped(entry: FitIteration) -> FitIteration {
    let entry = FitIteration {
        evaluations: mantra_engine::eval_counts::take_delta(),
        ..entry
    };
    mantra_exec::progress::iteration(
        mantra_exec::progress::Loop::Fit,
        &mantra_exec::progress::IterationSnapshot {
            iteration: entry.iteration,
            objective: entry.objective,
            gradient_norm: entry.gradient_norm,
            step: entry.step,
            trust_region_radius: entry.trust_region_radius,
            rejection: entry
                .rejection_reason
                .map(crate::IterationRejectionReason::name),
            rejection_detail: entry.rejection_detail.as_deref(),
        },
    );
    crate::ode_solver::iteration_completed(&entry);
    entry
}

/// Reports to a progress observer that an attempted outer iteration is about to start (issue #86).
/// The counterpart of [`stamped`], which reports its end; an observer that timestamps both times
/// the attempt itself, apart from the setup before the first. Nothing reads it back.
pub(crate) fn attempt_started() {
    mantra_exec::progress::attempt_started(mantra_exec::progress::Loop::Fit);
}

/// The iterations of a stage whose iterates have no objective to report, of `total` declared, as
/// a progress observer counts them; tick it once per finished iteration.
pub(crate) fn stage_iterations(total: usize) -> mantra_exec::progress::Counter {
    mantra_exec::progress::counter(mantra_exec::progress::Unit::StageIteration, Some(total))
}

/// The objective a fit minimizes: the likelihood, plus the added term when there is one. Without
/// one the likelihood itself, bit for bit.
fn with_added(likelihood: f64, adds_a_term: bool, value: f64) -> f64 {
    if adds_a_term {
        likelihood + value
    } else {
        likelihood
    }
}

/// The added term of value `value` under its name, for the objective's decomposition.
fn added_term(
    prior: &Option<RunPopulationPrior>,
    selection: &Option<crate::entry_selection::RunEntrySelection>,
    value: f64,
) -> Option<crate::objective_trace::AddedTerm> {
    if prior.is_some() {
        Some((SharedTermKind::PopulationPrior, value))
    } else {
        selection
            .as_ref()
            .map(|_| (SharedTermKind::SurvivalToEntry, value))
    }
}

fn record_failures(
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
    permanently_excluded: &mut BTreeMap<SubjectId, SubjectFailure>,
) {
    if !policy.retry_captured_subjects {
        for failure in &evaluation.failures {
            permanently_excluded.insert(failure.subject.clone(), failure.clone());
        }
    }
}

fn active_population<'a>(
    population: &'a SegmentedPopulation,
    policy: &RuntimePolicy,
    permanently_excluded: &BTreeMap<SubjectId, SubjectFailure>,
) -> Cow<'a, SegmentedPopulation> {
    if !policy.capture_subject_failures
        || policy.retry_captured_subjects
        || permanently_excluded.is_empty()
    {
        Cow::Borrowed(population)
    } else {
        Cow::Owned(population.filter_subjects(|s| !permanently_excluded.contains_key(&s.subject)))
    }
}

#[allow(clippy::too_many_arguments)]
fn gradient_recording_sensitivities(
    model: &ExecutableModelPlan,
    active_population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    approximation: MarginalApproximation,
    coordinates: &JointCoordinates,
    cache: &mut SubjectModeCache,
    mixture_cache: &mut MixtureModeCache,
    use_: crate::derivatives::GradientUse,
) -> Result<JointCoordinates> {
    let gradient = if policy.eta_predictor != EtaPredictorMode::Off {
        let (gradient, sensitivities) = full_gradient_with_sensitivities(
            model,
            active_population,
            policy,
            approximation,
            coordinates,
            Some(cache),
            Some(mixture_cache),
        )?;
        record_sensitivity(
            sensitivities,
            coordinates.to_theta_order_vec(),
            coordinates.weights().len(),
            cache,
            mixture_cache,
        );
        gradient
    } else {
        crate::derivatives::full_gradient_for(
            model,
            active_population,
            policy,
            approximation,
            coordinates,
            Some(cache),
            Some(mixture_cache),
            use_,
        )?
    };
    #[cfg(test)]
    crate::trust_region::refresh_fault::check(
        crate::trust_region::refresh_fault::Stage::Derivatives,
    )?;
    Ok(gradient)
}
