//! One subject's conditional-mode search from one start and the Laplace term at its mode, as a
//! machine whose passes its caller runs (issue #480).
//!
//! [`evaluate_subject_from_one_start`] runs one subject's passes as it asks for them.
//! [`evaluate_subjects_together`] runs many subjects', under many plans, a pass of each at a time,
//! so that the solves of a round can go to a back end together ([`crate::ode_batch`]). Everything a
//! search decides and everything it reports is written once, for both.

use std::borrow::Cow;
use std::sync::Mutex;

use super::*;
use crate::ode_batch::{self, OdeBatchOrder};

/// A subject's search, set up: its plan and the bases it runs in.
struct SubjectSearch<'a> {
    /// The plan as given, before a subject is bound to it (issue #434, [`warm_start_converged`]).
    unbound: &'a ExecutableModelPlan,
    bound: Cow<'a, ExecutableModelPlan>,
    subject: &'a SubjectEvents,
    policy: &'a RuntimePolicy,
    laplace_basis: EtaSearchBasis,
    search_basis: EtaSearchBasis,
    shrinks: bool,
    identified_dimensions: Option<usize>,
    clamped_etas: Vec<String>,
    covariate_density_nll: Option<f64>,
}

/// Where a search ended.
struct SearchEnd {
    w: Vec<f64>,
    iterations: usize,
    converged: bool,
    stopped_at_noise_floor: bool,
    last_gradient_norm: Option<f64>,
    /// The observation term the search read at `w`, where it converged on one.
    last_eval: Option<SubjectModeCarrier>,
}

impl SearchEnd {
    fn of_nothing() -> Self {
        Self {
            w: Vec::new(),
            iterations: 0,
            converged: true,
            stopped_at_noise_floor: false,
            last_gradient_norm: None,
            last_eval: None,
        }
    }
}

fn classified(error: MantraError) -> (MantraError, SubjectErrorKind) {
    let kind = classify_subject_error(&error);
    (error, kind)
}

impl From<DampedNewtonSearchOutcome> for SearchEnd {
    fn from(outcome: DampedNewtonSearchOutcome) -> Self {
        Self {
            w: outcome.point,
            iterations: outcome.iterations,
            converged: outcome.converged,
            stopped_at_noise_floor: outcome.stopped_at_noise_floor,
            last_gradient_norm: outcome.gradient_norm,
            last_eval: outcome.last_eval.filter(|_| outcome.converged),
        }
    }
}

impl<'a> SubjectSearch<'a> {
    fn new(
        model: &'a ExecutableModelPlan,
        subject: &'a SubjectEvents,
        policy: &'a RuntimePolicy,
        seed: Option<&[f64]>,
    ) -> std::result::Result<Self, SubjectFailure> {
        if let Err(err) = reject_occasion_level_random_effects(model, "evaluate_subject_detailed") {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::Predictions,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            });
        }
        if let Err(err) = reject_group_level_random_effects(model, "evaluate_subject_detailed") {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::Predictions,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            });
        }
        if let Err(err) =
            reject_non_subject_residual_effect_bindings(model, "evaluate_subject_detailed")
        {
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::Predictions,
                error_kind: classify_subject_error(&err),
                message: err.to_string(),
                partial_state: None,
            });
        }
        let unbound = model;
        // Bind this subject's declared covariate and categorical covariate values, if the model reads
        // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
        // same `model` reference) for every model that reads neither. Re-validates a rare id
        // collision, but declaration existence/missingness are already checked once per run at
        // `mantra_engine::covariates::validate_plan_against_declarations`/`validate_plan_categorical_covariates`.
        let bound = match covariates::bind_subject_covariates(model, subject) {
            Ok(Some(plan)) => Cow::Owned(plan),
            Ok(None) => Cow::Borrowed(model),
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::Predictions,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: None,
                })
            }
        };
        let model: &ExecutableModelPlan = &bound;
        let q = model.eta_dimension();
        let cold = vec![0.0; q];
        let held_zero = model.held_zero_omega_indices();
        let free: Vec<usize> = (0..q).filter(|k| !held_zero.contains(k)).collect();
        let held: Vec<usize> = held_zero.iter().copied().collect();
        if model.frem().is_some()
            && policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore
        {
            let error = MantraError::Unsupported(
                "a FREM plan needs unidentifiable_eta_policy 'ignore': the identifiability screen \
             reads the response data alone, while a FREM subject's covariates inform its random \
             effects through the joint block (issue #212)"
                    .into(),
            );
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::IdentifiabilityCheck,
                error_kind: classify_subject_error(&error),
                message: error.to_string(),
                partial_state: None,
            });
        }
        let covariate_density_nll = match model.frem_covariate_density_nll() {
            Ok(value) => value,
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::Predictions,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: None,
                })
            }
        };

        let (identified, unidentifiable) =
            if policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore {
                let data_info = match subject_data_fisher_information(
                    model,
                    subject,
                    &cold,
                    policy.generic_ode_solver,
                ) {
                    Ok(info) => info,
                    Err(err) => {
                        return Err(SubjectFailure {
                            subject: subject.subject.clone(),
                            stage: EvaluationStage::IdentifiabilityCheck,
                            error_kind: classify_subject_error(&err),
                            message: err.to_string(),
                            partial_state: None,
                        });
                    }
                };
                let mut id = Vec::new();
                let mut unid = Vec::new();
                for (k, row) in data_info.iter().enumerate().take(q) {
                    if row[k] >= policy.identifiability_threshold {
                        id.push(k);
                    } else {
                        unid.push(k);
                    }
                }
                (id, unid)
            } else {
                ((0..q).collect(), Vec::new())
            };

        if !unidentifiable.is_empty()
            && policy.unidentifiable_eta_policy == UnidentifiableEtaPolicy::StrictError
        {
            let clamped_etas: Vec<String> = unidentifiable
                .iter()
                .map(|&k| model.eta_ids[k].0.clone())
                .collect();
            return Err(SubjectFailure {
                subject: subject.subject.clone(),
                stage: EvaluationStage::IdentifiabilityCheck,
                error_kind: SubjectErrorKind::UnidentifiableRandomEffect,
                message: format!(
                    "subject {} has unidentifiable random effects along coordinates: {:?}",
                    subject.subject.0, clamped_etas
                ),
                partial_state: Some(SubjectPartialState {
                    iteration: 0,
                    eta: cold,
                    gradient_norm: None,
                }),
            });
        }

        // The search runs, and the Laplace term is read, in the basis where the eta prior is the
        // identity (issue #280, [`EtaSearchBasis`]). The Laplace term is always over every free eta;
        // `ShrinkToPriorMean` searches the identified ones only and lifts the rest to their
        // conditional prior mean.
        let shrinks = policy.unidentifiable_eta_policy
            == UnidentifiableEtaPolicy::ShrinkToPriorMean
            && !unidentifiable.is_empty();
        let basis_failure = |err: MantraError| SubjectFailure {
            subject: subject.subject.clone(),
            stage: EvaluationStage::ConditionalModeSearch,
            error_kind: classify_subject_error(&err),
            message: err.to_string(),
            partial_state: None,
        };
        let laplace_basis = EtaSearchBasis::new(model, free, held).map_err(basis_failure)?;
        // Identifiability screening and the ShrinkToPriorMean subspace search always run from a cold
        // start, regardless of `seed` (AGENTS.md: which etas are "identified" must be a fixed,
        // reproducible property of the subject's data, not a function of optimizer history). Only
        // the full-dimension search is warm-startable.
        let (search_basis, identified_dimensions, clamped_etas) = if shrinks {
            let dimensions = identified.len();
            let basis = EtaSearchBasis::new(model, identified, unidentifiable)
                .map_err(basis_failure)?
                .for_search();
            let clamped_etas = basis.projection.clamped_names.clone();
            (basis, Some(dimensions), clamped_etas)
        } else {
            let basis = match seed {
                Some(seed) => {
                    debug_assert_eq!(
                        seed.len(),
                        q,
                        "eta warm-start seed dimension must match the subject's eta dimension"
                    );
                    if seed.len() == q {
                        laplace_basis
                            .clone()
                            .for_search()
                            .started_at(seed)
                            .map_err(basis_failure)?
                    } else {
                        laplace_basis.clone().for_search()
                    }
                }
                None => laplace_basis.clone().for_search(),
            };
            (
                basis,
                (policy.unidentifiable_eta_policy != UnidentifiableEtaPolicy::Ignore).then_some(q),
                Vec::new(),
            )
        };
        Ok(Self {
            unbound,
            bound,
            subject,
            policy,
            laplace_basis,
            search_basis,
            shrinks,
            identified_dimensions,
            clamped_etas,
            covariate_density_nll,
        })
    }

    fn failure(
        &self,
        error: &MantraError,
        error_kind: SubjectErrorKind,
        iterations: usize,
        point: &[f64],
        gradient_norm: Option<f64>,
    ) -> SubjectFailure {
        SubjectFailure {
            subject: self.subject.subject.clone(),
            stage: EvaluationStage::ConditionalModeSearch,
            error_kind,
            message: error.to_string(),
            partial_state: Some(SubjectPartialState {
                iteration: iterations,
                eta: self.search_basis.eta(point),
                gradient_norm,
            }),
        }
    }

    fn damped_newton_failure(&self, failure: &DampedNewtonSearchFailure) -> SubjectFailure {
        self.failure(
            &failure.error,
            failure.error_kind,
            failure.iterations,
            &failure.point,
            failure.gradient_norm,
        )
    }

    /// What a damped Newton search takes from a pass at `w`: its gradient and curvature.
    fn read(&self, w: &[f64], carrier: Result<SubjectModeCarrier>) -> GradientCurvatureResult {
        let carrier = carrier.map_err(classified)?;
        Ok((
            self.search_basis.gradient(w, &carrier.gradient),
            self.search_basis.curvature(w, &carrier.hessian),
            Some(carrier),
        ))
    }

    /// The search and the term, each pass run when the search asks for it.
    fn alone(&self) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
        let Self {
            subject,
            policy,
            search_basis,
            ..
        } = self;
        let (subject, policy) = (*subject, *policy);
        let model: &ExecutableModelPlan = &self.bound;
        let start = search_basis.start_coordinates();
        // Issue #425: the search's passes run in the subject's programs, built once for the
        // search, where the plan and subject have them; each is the per-subject function's bits.
        let subject_value = std::cell::RefCell::new(kernel_program::SubjectValue::new(
            model,
            subject,
            policy.generic_ode_solver,
        ));
        let mode_sensitivities =
            std::cell::RefCell::new(kernel_program::SubjectModeSensitivities::new(
                model,
                subject,
                policy.generic_ode_solver,
            ));
        let objective = |w: &[f64]| {
            subject_value
                .borrow_mut()
                .observation_nll(&search_basis.eta(w))
                .map(|value| search_basis.objective(w, value))
        };
        let end = if search_basis.dimension() == 0 {
            // Nothing is searched: every eta is held at zero or lifted from nothing.
            SearchEnd::of_nothing()
        } else if policy.eta_optimizer == EtaOptimizerMode::TrustRegion {
            let gradient_hessian = |w: &[f64]| {
                let carrier = observation_nll_gradient_hessian_through(
                    &mut mode_sensitivities.borrow_mut(),
                    model,
                    subject,
                    &search_basis.eta(w),
                    policy.generic_ode_solver,
                )?;
                Ok((
                    search_basis.objective(w, carrier.conditional_nll),
                    search_basis.gradient(w, &carrier.gradient),
                    search_basis.curvature(w, &carrier.hessian),
                ))
            };
            let outcome = trust_region_eta_search(
                objective,
                conditional_objective_rounding_floor,
                gradient_hessian,
                &start,
                geometric::mode_tolerance(model, policy),
                policy.eta_max_iterations,
                &|gradient| search_basis.gradient_norm(gradient),
            )
            .map_err(|failure| {
                self.failure(
                    &failure.error,
                    classify_subject_error(&failure.error),
                    failure.iterations,
                    &failure.point,
                    failure.gradient_norm,
                )
            })?;
            SearchEnd {
                w: outcome.point,
                iterations: outcome.iterations,
                converged: outcome.converged,
                stopped_at_noise_floor: outcome.stopped_at_noise_floor,
                last_gradient_norm: outcome.gradient_norm,
                last_eval: None,
            }
        } else {
            let gradient_curvature = |w: &[f64]| -> GradientCurvatureResult {
                let eta = search_basis.eta(w);
                match policy.eta_optimizer {
                    EtaOptimizerMode::DampedNewton => self.read(
                        w,
                        observation_nll_gradient_hessian_through(
                            &mut mode_sensitivities.borrow_mut(),
                            model,
                            subject,
                            &eta,
                            policy.generic_ode_solver,
                        ),
                    ),
                    EtaOptimizerMode::FisherScoring => {
                        let solver = policy.generic_ode_solver;
                        let (_, gradient) = observation_nll_gradient(model, subject, &eta, solver)
                            .map_err(classified)?;
                        let information =
                            subject_data_fisher_information(model, subject, &eta, solver)
                                .map_err(classified)?;
                        Ok((
                            search_basis.gradient(w, &gradient),
                            search_basis.curvature(w, &information),
                            None,
                        ))
                    }
                    EtaOptimizerMode::TrustRegion => unreachable!("handled above"),
                }
            };
            damped_newton_eta_search(
                objective,
                |value| conditional_objective_resolution(model, policy, value),
                gradient_curvature,
                &start,
                geometric::mode_tolerance(model, policy),
                policy.eta_max_iterations,
                SearchNorms {
                    gradient: &|gradient| search_basis.gradient_norm(gradient),
                    step: &|step| search_basis.step_norm(step),
                },
            )
            .map_err(|failure| self.damped_newton_failure(&failure))?
            .into()
        };

        let observation = match &end.last_eval {
            Some(_) => None,
            None => Some(observation_nll_gradient_hessian_through(
                &mut mode_sensitivities.borrow_mut(),
                model,
                subject,
                &search_basis.eta(&end.w),
                policy.generic_ode_solver,
            )),
        };
        self.finish(end, observation)
    }

    /// The Laplace term where the search ended. `observation` is the pass there, which the search's
    /// own last evaluation stands for where it has one.
    fn finish(
        &self,
        mut end: SearchEnd,
        observation: Option<Result<SubjectModeCarrier>>,
    ) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
        let Self {
            unbound,
            subject,
            policy,
            laplace_basis,
            search_basis,
            ..
        } = self;
        let shrinks = self.shrinks;
        let model: &ExecutableModelPlan = &self.bound;
        let observation = end.last_eval.take().map(Ok).or(observation);
        let observation = observation.expect("the pass at the mode");
        let SearchEnd {
            w,
            iterations,
            converged,
            stopped_at_noise_floor,
            last_gradient_norm,
            ..
        } = end;
        let eta = search_basis.eta(&w);
        // The observation term at the mode: the search's own last evaluation where it converged on
        // one, recomputed otherwise.
        let observation = match observation {
            Ok(res) => res,
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::FinalHessian,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: Some(SubjectPartialState {
                        iteration: iterations,
                        eta,
                        gradient_norm: last_gradient_norm,
                    }),
                });
            }
        };

        // The Laplace term over every free eta, in that prior's own whitened basis `eta = L z`:
        // `ln|H| = ln|I + L^T A L| - ln|Omega|`.
        let z = if shrinks {
            match laplace_basis.coordinates(&eta) {
                Ok(z) => z,
                Err(err) => {
                    return Err(SubjectFailure {
                        subject: subject.subject.clone(),
                        stage: EvaluationStage::FinalHessian,
                        error_kind: classify_subject_error(&err),
                        message: err.to_string(),
                        partial_state: Some(SubjectPartialState {
                            iteration: iterations,
                            eta,
                            gradient_norm: last_gradient_norm,
                        }),
                    });
                }
            }
        } else {
            search_basis.whitening.whitened(&w)
        };
        // The conditional objective's gradient with respect to the free etas, at the reported mode.
        let gradient_norm =
            laplace_basis.gradient_norm(&laplace_basis.gradient(&z, &observation.gradient));
        let lower = match cholesky(&laplace_basis.curvature(&z, &observation.hessian)) {
            Ok(l) => l,
            Err(err) => {
                return Err(SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::LaplaceLogDeterminant,
                    error_kind: SubjectErrorKind::NonPositiveDefiniteHessian,
                    message: err.to_string(),
                    partial_state: Some(SubjectPartialState {
                        iteration: iterations,
                        eta,
                        gradient_norm: Some(gradient_norm),
                    }),
                });
            }
        };
        let logdet = logdet_from_cholesky(&lower) - laplace_basis.whitening.prior_log_determinant();
        let free_q = laplace_basis.dimension();
        let conditional_nll = laplace_basis.objective(&z, observation.conditional_nll);
        let laplace = conditional_nll + 0.5 * logdet - 0.5 * free_q as f64 * math::ln(2.0 * PI);
        let objective_decomposition =
            {
                use objective_decomposition::{SharedPart, SharedTermKind, TermLevel};
                let (quadratic, constant, covariates) = laplace_basis.objective_terms(&z);
                let mut shared = vec![SharedPart::new(
                    SharedTermKind::RandomEffectPrior,
                    TermLevel::Subject,
                    quadratic + constant,
                    quadratic.abs() + constant.abs(),
                )
                .dimension(free_q)];
                if let Some(covariates) = covariates {
                    shared.push(SharedPart::new(
                        SharedTermKind::FremCovariateTerm,
                        TermLevel::Subject,
                        covariates,
                        covariates.abs(),
                    ));
                }
                shared.push(SharedPart::laplace_correction(
                    TermLevel::Subject,
                    logdet,
                    free_q,
                ));
                let counts = objective_decomposition::endpoint_record_counts(model, subject)
                    .map_err(|err| SubjectFailure {
                        subject: subject.subject.clone(),
                        stage: EvaluationStage::Predictions,
                        error_kind: classify_subject_error(&err),
                        message: err.to_string(),
                        partial_state: None,
                    })?;
                objective_decomposition::unit_decomposition(
                    model,
                    &counts,
                    &observation.endpoints,
                    shared,
                    conditional_nll,
                    laplace,
                )
            };
        let eta_whitened = (!shrinks && z.len() == eta.len()).then(|| z.clone());
        let conditional_covariance_whitened = match &eta_whitened {
            Some(_) if policy.retain_conditional_covariance => Some(
                prior_whitening::inverse_from_cholesky(&lower).map_err(|err| SubjectFailure {
                    subject: subject.subject.clone(),
                    stage: EvaluationStage::LaplaceLogDeterminant,
                    error_kind: classify_subject_error(&err),
                    message: err.to_string(),
                    partial_state: None,
                })?,
            ),
            _ => None,
        };
        // The observation gradient at the mode the search converged on by its gradient test, for a
        // later search from this mode under the same parameter values (issue #434).
        let mode_observation_gradient = if converged
            && !stopped_at_noise_floor
            && !shrinks
            && policy.eta_optimizer == EtaOptimizerMode::DampedNewton
        {
            unbound
                .value_identity()
                .map(|plan| ModeObservationGradient::new(plan, &eta, observation.gradient.clone()))
        } else {
            None
        };

        Ok(SubjectEvaluation {
            quadrature: None,
            expected_curvature_log_determinant: None,
            eta_whitened,
            conditional_covariance_whitened,
            mode_observation_gradient: ModeRecord(mode_observation_gradient),
            subject: subject.subject.clone(),
            eta,
            conditional_nll,
            laplace_nll: laplace,
            hessian_log_determinant: logdet,
            iterations,
            converged,
            stopped_at_noise_floor,
            gradient_norm,
            predictions: observation.predictions,
            identified_dimensions: self.identified_dimensions,
            clamped_etas: self.clamped_etas.clone(),
            mixture: None,
            covariate_density_nll: self.covariate_density_nll,
            objective_decomposition: Some(Box::new(objective_decomposition)),
        })
    }
}

/// A subject's conditional-mode search from one start: `seed`, or the prior mean.
pub(super) fn evaluate_subject_from_one_start(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
) -> std::result::Result<SubjectEvaluation, SubjectFailure> {
    SubjectSearch::new(model, subject, policy, seed)?.alone()
}

/// One subject under one plan, and where its search starts (the prior mean under `None`).
pub(super) struct Item<'a> {
    pub plan: &'a ExecutableModelPlan,
    pub subject: &'a SubjectEvents,
    pub seed: Option<Vec<f64>>,
}

/// Where an item of a batch stands.
enum Stage {
    Searching(Box<DampedNewtonSearch>),
    /// Ended without having read the observation term where it ended.
    AtMode(Box<SearchEnd>),
    Ended(Box<std::result::Result<SubjectEvaluation, SubjectFailure>>),
}

impl Stage {
    fn ended(result: std::result::Result<SubjectEvaluation, SubjectFailure>) -> Self {
        Self::Ended(Box::new(result))
    }

    /// The pass the item needs next and the coordinates it needs it at.
    fn need(&self) -> Option<(ModePass, &[f64])> {
        match self {
            Self::Searching(search) => search.need().map(|pass| (pass, search.at())),
            Self::AtMode(end) => Some((ModePass::Curvature, &end.w)),
            Self::Ended(_) => None,
        }
    }
}

/// What a round's pass gave.
enum Pass {
    Objective(Result<f64>),
    Curvature(Result<SubjectModeCarrier>),
}

impl SubjectSearch<'_> {
    fn start(&self) -> Stage {
        if self.search_basis.dimension() == 0 {
            return self.after(SearchEnd::of_nothing());
        }
        self.going_on(DampedNewtonSearch::new(
            self.search_basis.start_coordinates(),
            geometric::mode_tolerance(&self.bound, self.policy),
            self.policy.eta_max_iterations,
        ))
    }

    fn after(&self, end: SearchEnd) -> Stage {
        match end.last_eval {
            Some(_) => Stage::ended(self.finish(end, None)),
            None => Stage::AtMode(Box::new(end)),
        }
    }

    fn going_on(&self, search: DampedNewtonSearch) -> Stage {
        match search.need() {
            Some(_) => Stage::Searching(Box::new(search)),
            None => self.after(search.finish().into()),
        }
    }

    /// The item after the pass it needed.
    fn take(&self, stage: Stage, pass: Pass) -> Stage {
        let basis = &self.search_basis;
        let norms = SearchNorms {
            gradient: &|gradient| basis.gradient_norm(gradient),
            step: &|step| basis.step_norm(step),
        };
        let mut search = match stage {
            Stage::Searching(search) => *search,
            Stage::AtMode(end) => {
                let Pass::Curvature(read) = pass else {
                    unreachable!("the term at the mode needs its curvature");
                };
                return Stage::ended(self.finish(*end, Some(read)));
            }
            Stage::Ended(_) => unreachable!("an ended item needs no pass"),
        };
        let taken = match pass {
            Pass::Objective(value) => {
                let value = value.map(|value| basis.objective(search.at(), value));
                let floor =
                    |value| conditional_objective_resolution(&self.bound, self.policy, value);
                search.take_objective(value, floor, norms)
            }
            Pass::Curvature(read) => {
                let read = self.read(search.at(), read);
                search.take_curvature(read, norms)
            }
        };
        match taken {
            Ok(()) => self.going_on(search),
            Err(failure) => Stage::ended(Err(self.damped_newton_failure(&failure))),
        }
    }
}

/// Refuses by name a plan or policy whose mode searches [`evaluate_subjects_together`] does not run
/// a pass at a time, or whose passes the installed back end has no form of.
pub(super) fn check_together(model: &ExecutableModelPlan, policy: &RuntimePolicy) -> Result<()> {
    let refused = |why: &str| {
        Err(MantraError::Unsupported(format!(
            "many subjects' mode searches are not taken together here: {why}"
        )))
    };
    if policy.eta_optimizer != EtaOptimizerMode::DampedNewton {
        return refused("the search is not the damped Newton one");
    }
    if model.population_mixture.is_some() {
        return refused("the plan is a population mixture, whose classes are searched one by one");
    }
    if hidden_markov::has_chains(model) {
        return refused("a hidden chain's subjects are searched from several starts");
    }
    let solver = &policy.generic_ode_solver;
    ode_batch::check(model, solver)?;
    ode_batch::check_of_order(model, solver, OdeBatchOrder::over_eta(model))
}

/// Every item's evaluation, in order: [`evaluate_subject_from_one_start`]'s bits, the passes of a
/// round run together ([`ode_batch::batched`]). The plans are one model's at several parameter
/// points; the caller has asked [`check_together`]. `Err` only where no item was run.
pub(super) fn evaluate_subjects_together(
    items: &[Item<'_>],
    policy: &RuntimePolicy,
) -> Result<Vec<std::result::Result<SubjectEvaluation, SubjectFailure>>> {
    let axis = mantra_exec::Axis::Point;
    let solver = policy.generic_ode_solver;
    let searches = mantra_exec::map(axis, items, |item| {
        SubjectSearch::new(item.plan, item.subject, policy, item.seed.as_deref())
    });
    let stages = mantra_exec::map(axis, &searches, |search| {
        Mutex::new(Some(match search {
            Ok(search) => search.start(),
            Err(failure) => Stage::ended(Err(failure.clone())),
        }))
    });
    let search = |at: usize| searches[at].as_ref().expect("a search that was set up");
    let mut running: Vec<usize> = (0..items.len()).collect();
    loop {
        let mut rounds: [Vec<(usize, Vec<f64>)>; 2] = [Vec::new(), Vec::new()];
        running.retain(|&at| {
            let stage = stages[at].lock().expect("a stage");
            let Some((pass, w)) = stage.as_ref().expect("a stage between rounds").need() else {
                return false;
            };
            let of = usize::from(pass == ModePass::Curvature);
            rounds[of].push((at, search(at).search_basis.eta(w)));
            true
        });
        if running.is_empty() {
            break;
        }
        let [objectives, curvatures] = rounds;
        let subjects = |round: &[(usize, Vec<f64>)]| -> Vec<_> {
            let of = round.iter().map(|(at, _)| search(*at));
            of.map(|search| (search.bound.as_ref(), search.subject))
                .collect()
        };
        let mut passes = Vec::with_capacity(running.len());
        if !objectives.is_empty() {
            let subjects = subjects(&objectives);
            let places: Vec<usize> = (0..subjects.len()).collect();
            let found = ode_batch::batched(axis, &solver, &subjects, &places, |at| {
                let (plan, subject) = subjects[at];
                observation_nll_at_eta(plan, subject, &objectives[at].1, solver)
            })?;
            let found = found.into_iter().map(Pass::Objective);
            passes.extend(objectives.iter().map(|(at, _)| *at).zip(found));
        }
        if !curvatures.is_empty() {
            let subjects = subjects(&curvatures);
            let places: Vec<usize> = (0..subjects.len()).collect();
            let order = OdeBatchOrder::over_eta(subjects[0].0);
            let found =
                ode_batch::batched_of_order(axis, &solver, order, &subjects, &places, |at| {
                    let (plan, subject) = subjects[at];
                    observation_nll_gradient_hessian_internal(
                        plan,
                        subject,
                        &curvatures[at].1,
                        solver,
                    )
                })?;
            let found = found.into_iter().map(Pass::Curvature);
            passes.extend(curvatures.iter().map(|(at, _)| *at).zip(found));
        }
        let passes: Vec<_> = passes
            .into_iter()
            .map(|(at, pass)| (at, Mutex::new(Some(pass))))
            .collect();
        mantra_exec::map(axis, &passes, |(at, pass)| {
            let pass = pass
                .lock()
                .expect("a pass")
                .take()
                .expect("one item a pass");
            let mut held = stages[*at].lock().expect("a stage");
            let stage = held.take().expect("a stage between rounds");
            *held = Some(search(*at).take(stage, pass));
        });
    }
    let ended = stages.into_iter().zip(items).map(|(stage, item)| {
        let stage = stage.into_inner().expect("a stage");
        let Some(Stage::Ended(result)) = stage else {
            unreachable!("every item ended");
        };
        reported(
            item.plan,
            item.subject,
            policy,
            item.seed.as_deref(),
            *result,
        )
    });
    Ok(ended.collect())
}
