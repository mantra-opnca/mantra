//! Experimental occasion-aware trust-region Newton fitter (issue #52 Stage 4; the fitting
//! substrate for issue #21's comparison of nested profiling against a joint-consistent step).
//!
//! **Not part of the production optimizer surface.** Unreachable from
//! [`crate::fit_with_optimizer`]/`OptimizerKind`, the CLI, or `RuntimePolicy` — the same status as
//! [`crate::intrinsic_hessian::fit_rtr_intrinsic_experimental`]. It exists so
//! `crates/mantra-fit/examples/joint_fisher_step_spike.rs` and this module's own tests can fit a
//! model with an occasion-level random-effect block at all, and so the four inner treatments of
//! [`OccasionInnerTreatment`] can be compared on one otherwise-identical outer loop.
//!
//! **Method, declared.** A Euclidean trust-region Newton method (identity metric) on the product
//! chart `[fixed_log; omega_log_cholesky; pi_log_cholesky; residual_log]`, accepting every step
//! against the exact `LaplaceContinuous` population objective under the exact `joint_laplace`
//! latent treatment (`mantra_engine::occasion_population::evaluate_population_occasion_aware`).
//! Its quadratic model uses the exact conditional-term implicit-function-theorem Hessian and the
//! conditional-term envelope gradient from
//! `mantra_information::population_occasion_laplace_nll_closure`, plus the Laplace log-determinant
//! gradient by the declared [`LogdetGradientCandidate`]; the log-determinant's *curvature* is
//! excluded from the model (Research Question A of `validation/iov_fitting/README.md`). Because
//! acceptance uses the exact objective, the model's approximations affect the path, never the
//! estimand. `fit_rtr`'s Steihaug-Toint solver, curvature-disagreement fallback, and radius rule
//! are reused unchanged; only the metric (`G = I`, since no expected-information block exists for
//! `Pi` yet) and the per-subject latent treatment differ.

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_population::{
    evaluate_population_occasion_aware_with_cache, OccasionPopulationEvaluation,
    OccasionPopulationSettings, OccasionPopulationTreatment, OccasionSubjectModeCache,
};
use mantra_information::{
    population_occasion_laplace_nll_closure, LogdetGradientCandidate, OccasionClosureSettings,
    OccasionPopulationClosure,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::rtr::{
    cauchy_point_fallback, curvature_disagreement_ratio, steihaug_toint_tcg,
    update_trust_region_radius, DenseHessianAction, CURVATURE_DISAGREEMENT_CEILING,
};
use crate::{
    apply_coordinates, covariance_boundary_diagnostics, read_coordinates, FitConfig, FitIteration,
    IterationRejectionReason, JointCoordinates,
};

/// How each subject's `[eta; kappa]` mode search is treated inside the outer loop — issue #21's
/// arms, on one outer loop.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OccasionInnerTreatment {
    /// Every mode search starts from zero (nested profiling as every Stage 2 evaluation ran it).
    ColdStart,
    /// Every mode search starts from the subject's last accepted mode.
    WarmStart,
    /// Warm start, and each trial's seed is the first-order implicit-function-theorem prediction
    /// `x_hat + d(x_hat)/d(theta) · delta_theta` from the last accepted point: the latent row of
    /// the joint Newton step, used as a seed.
    WarmStartWithPredictor,
    /// The joint (`theta`, `x`) Newton step with the inner search capped at
    /// `max_inner_iterations` when the closure is evaluated: the population gradient carries the
    /// arrow correction `-Q_thetax H_xx^-1 g_x` for the unconverged latent residual, and the seed is
    /// the predicted latent row. Acceptance still re-converges every mode against the exact
    /// objective (the marginal objective is only defined at converged modes), so this is a
    /// simultaneous *direction*, not a simultaneous estimator.
    InexactInner { max_inner_iterations: usize },
}

impl OccasionInnerTreatment {
    fn label(self) -> String {
        match self {
            Self::ColdStart => "cold_start".into(),
            Self::WarmStart => "warm_start".into(),
            Self::WarmStartWithPredictor => "warm_start_with_predictor".into(),
            Self::InexactInner {
                max_inner_iterations,
            } => format!("inexact_inner_{max_inner_iterations}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccasionFitConfig {
    pub fit: FitConfig,
    pub inner: OccasionInnerTreatment,
    pub logdet_gradient: LogdetGradientCandidate,
}

/// Work counters an outer-loop comparison reads (issue #21's cost metrics).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct OccasionFitCounters {
    /// Population objective evaluations (each one mode search per subject).
    pub objective_evaluations: usize,
    /// Gradient/Hessian closure evaluations (each one mode search per subject plus, under the
    /// finite-difference log-determinant candidate, `2 theta_dim` warm re-solves per subject).
    pub closure_evaluations: usize,
    /// Newton iterations summed over every mode search the fit ran, objective and closure alike.
    pub inner_newton_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccasionFitResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    pub objective: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    pub boundary_diagnostics: Vec<String>,
    pub counters: OccasionFitCounters,
    /// Subjects whose mode search had not converged at the final point.
    pub non_converged_subjects: usize,
    pub total_subjects: usize,
    /// The full occasion-aware population evaluation at the final accepted point (issue #52 Stage
    /// 4) — computed as part of the fit's own objective/gradient loop, so surfacing it here is
    /// free; a caller wanting per-subject kappa modes, provenance, or carry-over diagnostics no
    /// longer has to re-run `evaluate_population_occasion_aware` separately.
    pub occasion_population_evaluation:
        mantra_engine::occasion_population::OccasionPopulationEvaluation,
    /// Kappa shrinkage/EBE diagnostics at the fitted point (issue #52 Stage 4), computed under
    /// [`mantra_engine::OccasionDiagnosticsRequest::default`]. `None` only if that computation
    /// itself errors — a diagnostics failure never fails the fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<mantra_engine::PopulationDiagnostics>,
}

/// `[fixed; omega; pi; residual]` (this crate's chart) index of theta-order coordinate `t`.
fn chart_to_theta(i: usize, p: usize, o: usize, k: usize, r: usize) -> usize {
    if i < p {
        i
    } else if i < p + o + k {
        p + r + (i - p)
    } else {
        p + (i - p - o - k)
    }
}

struct Derivatives {
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
    /// Per subject: accepted mode and `d(x_hat)/d(theta)` in theta order.
    sensitivities: Vec<(SubjectId, Vec<f64>, Vec<Vec<f64>>)>,
}

fn settings_for(policy: &RuntimePolicy) -> OccasionPopulationSettings {
    OccasionPopulationSettings {
        treatment: OccasionPopulationTreatment::JointLaplace,
        tolerance: policy.eta_tolerance,
        max_iterations: policy.eta_max_iterations,
        generic_ode_solver: policy.generic_ode_solver,
        population_carry_over_budget: None,
    }
}

fn objective_at(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
    counters: &mut OccasionFitCounters,
) -> Result<(f64, OccasionPopulationEvaluation)> {
    let evaluation = evaluate_population_occasion_aware_with_cache(
        model,
        population,
        &settings_for(policy),
        cache,
    )?;
    counters.objective_evaluations += 1;
    counters.inner_newton_iterations += evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            mantra_engine::occasion_population::OccasionSubjectOutcome::Evaluated(s) => {
                Some(s.iterations)
            }
            _ => None,
        })
        .sum::<usize>();
    let objective = evaluation.objective.ok_or_else(|| {
        MantraError::Numerical(format!(
            "{} of {} subjects failed evaluation at this point",
            evaluation.failed_subjects, evaluation.total_subjects
        ))
    })?;
    Ok((objective, evaluation))
}

#[allow(clippy::too_many_arguments)]
fn derivatives_at(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    closure_policy: &RuntimePolicy,
    closure_settings: &OccasionClosureSettings,
    inner: OccasionInnerTreatment,
    coordinates: &JointCoordinates,
    cache: Option<&OccasionSubjectModeCache>,
    counters: &mut OccasionFitCounters,
) -> Result<(Derivatives, OccasionPopulationClosure)> {
    let closure = population_occasion_laplace_nll_closure(
        model,
        population,
        closure_policy,
        closure_settings,
        cache,
    )?;
    counters.closure_evaluations += 1;
    counters.inner_newton_iterations +=
        closure.subjects.iter().map(|s| s.iterations).sum::<usize>();
    let (p, o, k, r) = coordinates.block_lengths();
    let d = p + o + k + r;
    let mut theta_gradient = closure.gradient.gradient.values.clone();
    if matches!(inner, OccasionInnerTreatment::InexactInner { .. }) {
        for subject in &closure.subjects {
            for (total, value) in theta_gradient
                .iter_mut()
                .zip(&subject.inexact_inner_correction)
            {
                *total += value;
            }
        }
    }
    let theta_hessian = &closure.conditional_hessian.information.values;
    let mut gradient = vec![0.0; d];
    let mut hessian = vec![vec![0.0; d]; d];
    for i in 0..d {
        let ti = chart_to_theta(i, p, o, k, r);
        gradient[i] = theta_gradient[ti];
        for j in 0..d {
            hessian[i][j] = theta_hessian[ti][chart_to_theta(j, p, o, k, r)];
        }
    }
    let sensitivities = closure
        .subjects
        .iter()
        .map(|s| {
            (
                s.subject.clone(),
                s.mode.clone(),
                s.latent_theta_sensitivity.clone(),
            )
        })
        .collect();
    Ok((
        Derivatives {
            gradient,
            hessian,
            sensitivities,
        },
        closure,
    ))
}

/// The predicted seeds for a trial at `candidate` from the last accepted point `base`.
fn predicted_cache(
    derivatives: &Derivatives,
    base: &JointCoordinates,
    candidate: &JointCoordinates,
    cache: &OccasionSubjectModeCache,
) -> OccasionSubjectModeCache {
    let delta: Vec<f64> = candidate
        .to_theta_order_vec()
        .iter()
        .zip(base.to_theta_order_vec())
        .map(|(c, b)| c - b)
        .collect();
    let mut predicted = cache.clone();
    for (subject, mode, sensitivity) in &derivatives.sensitivities {
        let seed: Vec<f64> = mode
            .iter()
            .zip(sensitivity)
            .map(|(x, row)| x + row.iter().zip(&delta).map(|(s, d)| s * d).sum::<f64>())
            .collect();
        if seed.iter().all(|v| v.is_finite()) {
            predicted.record(subject.clone(), seed);
        }
    }
    predicted
}

/// Fits a model with an occasion-level random-effect block (see the module doc).
pub fn fit_trust_region_occasion_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &OccasionFitConfig,
) -> Result<OccasionFitResult> {
    if initial.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "fit_trust_region_occasion_experimental needs an occasion-level random-effect block; \
             use fit_with_optimizer for an eta-only model"
                .into(),
        ));
    }
    let fit = &config.fit;
    let use_cache = !matches!(config.inner, OccasionInnerTreatment::ColdStart);
    let closure_policy = match config.inner {
        OccasionInnerTreatment::InexactInner {
            max_inner_iterations,
        } => RuntimePolicy {
            eta_max_iterations: max_inner_iterations,
            ..policy.clone()
        },
        _ => policy.clone(),
    };
    let closure_settings = OccasionClosureSettings {
        logdet_gradient: config.logdet_gradient,
    };
    let mut counters = OccasionFitCounters::default();
    let mut cache = OccasionSubjectModeCache::new();
    let cache_ref = |cache: &OccasionSubjectModeCache| -> Option<OccasionSubjectModeCache> {
        use_cache.then(|| cache.clone())
    };

    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut x_k = coordinates.to_vec();
    let d = x_k.len();

    let (mut current_obj, mut current_eval) =
        objective_at(&model, population, policy, None, &mut counters)?;
    if use_cache {
        cache.record_from_evaluation(&current_eval);
    }
    let seeds = cache_ref(&cache);
    let (mut derivatives, closure) = derivatives_at(
        &model,
        population,
        &closure_policy,
        &closure_settings,
        config.inner,
        &coordinates,
        seeds.as_ref(),
        &mut counters,
    )?;
    if use_cache && !matches!(config.inner, OccasionInnerTreatment::InexactInner { .. }) {
        closure.record_modes(&mut cache);
    }
    let mut grad_norm = derivatives
        .gradient
        .iter()
        .map(|g| g * g)
        .sum::<f64>()
        .sqrt();

    let identity: Vec<Vec<f64>> = (0..d)
        .map(|i| (0..d).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let mut delta = fit.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;
    let mut trace = Vec::with_capacity(fit.max_iterations);
    let mut converged = grad_norm < fit.gradient_tolerance;

    for iteration in 0..fit.max_iterations {
        if converged {
            trace.push(FitIteration {
                iteration,
                objective: current_obj,
                gradient_norm: grad_norm,
                step: 0.0,
                trust_region_radius: Some(delta),
                rejection_reason: Some(IterationRejectionReason::AlreadyConverged),
                used_curvature_fallback: None,
            });
            break;
        }
        let radius_this_iteration = delta;
        let cg_tol = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;
        let action = DenseHessianAction {
            h_euc: &derivatives.hessian,
        };
        let grad_norm_sq = grad_norm * grad_norm;
        let chi = curvature_disagreement_ratio(&derivatives.gradient, grad_norm_sq, &action)?;
        let used_curvature_fallback = chi >= CURVATURE_DISAGREEMENT_CEILING;
        let (eta, hit_boundary) = if used_curvature_fallback {
            cauchy_point_fallback(
                &derivatives.gradient,
                grad_norm_sq,
                chi * grad_norm_sq,
                delta,
            )
        } else {
            steihaug_toint_tcg(
                &identity,
                &identity,
                &derivatives.gradient,
                &action,
                delta,
                cg_tol,
            )?
        };
        let step_norm = eta.iter().map(|e| e * e).sum::<f64>().sqrt();
        let h_eta = action.apply(&eta)?;
        let g_dot_eta: f64 = derivatives
            .gradient
            .iter()
            .zip(&eta)
            .map(|(g, e)| g * e)
            .sum();
        let eta_h_eta: f64 = eta.iter().zip(&h_eta).map(|(e, h)| e * h).sum();
        let pred_reduction = -g_dot_eta - 0.5 * eta_h_eta;

        let candidate_x: Vec<f64> = x_k.iter().zip(&eta).map(|(x, e)| x + e).collect();
        let candidate_coords = coordinates.with_vec(&candidate_x);
        let trial_cache = match config.inner {
            OccasionInnerTreatment::ColdStart => None,
            OccasionInnerTreatment::WarmStart => Some(cache.clone()),
            OccasionInnerTreatment::WarmStartWithPredictor
            | OccasionInnerTreatment::InexactInner { .. } => Some(predicted_cache(
                &derivatives,
                &coordinates,
                &candidate_coords,
                &cache,
            )),
        };
        let trial = apply_coordinates(&model, &candidate_coords).and_then(|candidate_model| {
            let (objective, evaluation) = objective_at(
                &candidate_model,
                population,
                policy,
                trial_cache.as_ref(),
                &mut counters,
            )?;
            Ok((candidate_model, objective, evaluation))
        });

        let mut step_accepted = false;
        let mut actual_reduction = 0.0;
        let mut rho: Option<f64> = None;
        let mut rejection_reason = None;
        match trial {
            Ok((candidate_model, candidate_obj, candidate_eval)) => {
                actual_reduction = current_obj - candidate_obj;
                let computed_rho = if pred_reduction.abs() > 1e-14 {
                    actual_reduction / pred_reduction
                } else if actual_reduction > 0.0 {
                    1.0
                } else {
                    0.0
                };
                rho = Some(computed_rho);
                if computed_rho > 1e-4 {
                    step_accepted = true;
                    model = candidate_model;
                    coordinates = candidate_coords;
                    x_k = candidate_x;
                    current_obj = candidate_obj;
                    current_eval = candidate_eval;
                    if use_cache {
                        cache.record_from_evaluation(&current_eval);
                    }
                    let seeds = cache_ref(&cache);
                    let (next, closure) = derivatives_at(
                        &model,
                        population,
                        &closure_policy,
                        &closure_settings,
                        config.inner,
                        &coordinates,
                        seeds.as_ref(),
                        &mut counters,
                    )?;
                    if use_cache
                        && !matches!(config.inner, OccasionInnerTreatment::InexactInner { .. })
                    {
                        closure.record_modes(&mut cache);
                    }
                    derivatives = next;
                    grad_norm = derivatives
                        .gradient
                        .iter()
                        .map(|g| g * g)
                        .sum::<f64>()
                        .sqrt();
                } else {
                    rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                }
            }
            Err(_) => {
                rejection_reason = Some(IterationRejectionReason::CandidateEvaluationError);
            }
        }

        let radius_update = update_trust_region_radius(
            delta,
            delta_before_stall,
            resets_since_last_accept,
            rho,
            hit_boundary,
            step_norm,
            step_accepted,
            delta_min,
            delta_max,
        );
        delta = radius_update.delta;
        resets_since_last_accept = radius_update.resets_since_last_accept;
        if step_accepted {
            delta_before_stall = delta;
        }
        if radius_update.collapsed {
            rejection_reason = Some(IterationRejectionReason::TrustRegionCollapsed);
        }
        trace.push(FitIteration {
            iteration,
            objective: current_obj,
            gradient_norm: grad_norm,
            step: if step_accepted { step_norm } else { 0.0 },
            trust_region_radius: Some(radius_this_iteration),
            rejection_reason: if step_accepted {
                None
            } else {
                rejection_reason
            },
            used_curvature_fallback: Some(used_curvature_fallback),
        });
        if grad_norm < fit.gradient_tolerance {
            converged = true;
            break;
        }
        if step_accepted
            && actual_reduction.abs() <= fit.objective_tolerance * (1.0 + current_obj.abs())
            && grad_norm < fit.gradient_tolerance * fit.plateau_gradient_multiplier
        {
            converged = true;
            break;
        }
        if radius_update.collapsed {
            break;
        }
    }

    let mut boundary_diagnostics = Vec::new();
    if current_eval.non_converged_subjects > 0 {
        boundary_diagnostics.push(format!(
            "{} of {} subjects' [eta; kappa] mode did not converge at the fitted point",
            current_eval.non_converged_subjects, current_eval.total_subjects
        ));
    }
    boundary_diagnostics.extend(covariance_boundary_diagnostics(&model)?);
    let logdet = match config.logdet_gradient {
        LogdetGradientCandidate::Excluded => "excluded".to_string(),
        LogdetGradientCandidate::CentralFiniteDifference { step } => {
            format!("central finite difference (step {step:e}) with re-solved modes")
        }
    };
    let model_id = model.model.id.0.clone();
    let diagnostics = mantra_engine::compute_population_diagnostics_for_occasion_block(
        &model,
        population,
        &model_id,
        &current_eval,
        &mantra_engine::OccasionDiagnosticsRequest::default(),
        policy.generic_ode_solver,
    )
    .ok();
    Ok(OccasionFitResult {
        optimizer: format!(
            "trust_region_occasion_experimental[{}]",
            config.inner.label()
        ),
        metric: format!(
            "euclidean trust region (identity metric) on log-fixed x log-Cholesky-Omega x \
             log-Cholesky-Pi x log-residual; objective: LaplaceContinuous under exact joint_laplace \
             over [eta; kappa]; model Hessian: exact conditional-term implicit-function-theorem \
             curvature (Laplace log-determinant curvature excluded); log-determinant gradient: \
             {logdet}; inner treatment: {}",
            config.inner.label()
        ),
        model: model.model.clone(),
        objective: current_obj,
        converged,
        iterations: trace,
        boundary_diagnostics,
        counters,
        non_converged_subjects: current_eval.non_converged_subjects,
        total_subjects: current_eval.total_subjects,
        occasion_population_evaluation: current_eval,
        diagnostics,
    })
}

impl JointCoordinates {
    /// `(p, o, k, r)`: the fixed, Omega, Pi, and residual block lengths.
    pub(crate) fn block_lengths(&self) -> (usize, usize, usize, usize) {
        (
            self.fixed.len(),
            self.omega.len(),
            self.pi.len(),
            self.residual.len(),
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
    use mantra_engine::occasion_execution::simulate_subject_occasion_aware;
    use mantra_engine::occasions::build_subject_schedule;
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use serde_json::json;

    /// One-compartment IV bolus, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, additive error, every-dose
    /// independent occasions — the smallest model with every population block (fixed, Omega, Pi,
    /// residual) live.
    pub(crate) fn iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-fit-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}
                        ]}}
                    ]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [],
            "capability_requirements": [],
            "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    pub(crate) const TRUTH: (f64, f64, f64, f64, f64) = (4.0, 20.0, 0.09, 0.04, 0.2);
    pub(crate) const START: (f64, f64, f64, f64, f64) = (3.0, 24.0, 0.04, 0.01, 0.4);

    /// `n` subjects, two IV occasions each (doses at 0 and 24 h, three samples per occasion),
    /// observations simulated at the truth from deterministic latent draws plus a fixed noise
    /// pattern — no RNG, so the cohort is reproducible by construction.
    pub(crate) fn synthetic_cohort(truth: &ExecutableModelPlan, n: usize) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            (0.10, -0.20),
            (-0.15, 0.25),
            (0.05, 0.05),
            (-0.25, 0.10),
            (0.20, -0.05),
            (-0.10, -0.15),
            (0.30, 0.15),
            (0.00, -0.30),
            (-0.05, 0.20),
            (0.15, 0.00),
        ];
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4];
        let sigma = TRUTH.4;
        let rule = &truth.occasion_block.as_ref().unwrap().rule;
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let design: [(f64, Option<f64>); 8] = [
                (0.0, Some(100.0)),
                (1.0, None),
                (3.0, None),
                (8.0, None),
                (24.0, Some(100.0)),
                (25.0, None),
                (27.0, None),
                (32.0, None),
            ];
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
                        // A unified dose record: the occasion rule triggers on these, before
                        // lowering to `BolusDose`.
                        Some(amount) => EventKind::Dose {
                            administration: mantra_data::DoseAdministration::Iv,
                            amount: Some(amount),
                            rate: None,
                            duration: None,
                            lag: None,
                            bioavailability: None,
                            tags: Default::default(),
                        },
                        None => EventKind::Observation { value: 0.0 },
                    },
                })
                .collect();
            let subject_events = SubjectEvents {
                subject: subject.clone(),
                events: template.clone(),
            };
            let schedule = build_subject_schedule(rule, &subject_events).unwrap();
            assert_eq!(schedule.group_count(), 2);
            let latent = vec![
                etas[i % etas.len()],
                kappas[i % kappas.len()].0,
                kappas[i % kappas.len()].1,
            ];
            let predictions = simulate_subject_occasion_aware(
                truth,
                &subject_events,
                &schedule,
                &latent,
                GenericOdeSolverPolicy::default(),
            )
            .unwrap();
            let mut predicted = predictions.iter();
            for record in template {
                let event = match record.event {
                    EventKind::Observation { .. } => {
                        let prediction = predicted.next().unwrap().prediction;
                        let value = prediction + sigma * noise[noise_index % noise.len()];
                        noise_index += 1;
                        EventKind::Observation { value }
                    }
                    other => other,
                };
                records.push(EventRecord { event, ..record });
            }
        }
        compile_events(&records).unwrap()
    }

    pub(crate) fn fit_config(inner: OccasionInnerTreatment) -> OccasionFitConfig {
        OccasionFitConfig {
            fit: FitConfig {
                max_iterations: 40,
                gradient_tolerance: 1e-4,
                ..FitConfig::default()
            },
            inner,
            logdet_gradient: LogdetGradientCandidate::CentralFiniteDifference { step: 1e-4 },
        }
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-7,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn parameter(model: &ScientificModel, id: &str) -> f64 {
        model
            .parameters
            .iter()
            .find(|p| p.id.0 == id)
            .unwrap()
            .value
    }

    /// Every inner treatment is a different path to the same objective: all four converge, agree
    /// on the optimum, and the warm-started ones do less inner Newton work than the cold start.
    #[test]
    fn inner_treatments_agree_on_the_optimum_and_warm_starts_cut_inner_work() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let policy = policy();
        let variants = [
            OccasionInnerTreatment::ColdStart,
            OccasionInnerTreatment::WarmStart,
            OccasionInnerTreatment::WarmStartWithPredictor,
            OccasionInnerTreatment::InexactInner {
                max_inner_iterations: 1,
            },
        ];
        let results: Vec<OccasionFitResult> = variants
            .iter()
            .map(|&inner| {
                fit_trust_region_occasion_experimental(
                    &start,
                    &population,
                    &policy,
                    &fit_config(inner),
                )
                .unwrap()
            })
            .collect();
        for result in &results {
            assert!(
                result.converged,
                "{}: {:?}",
                result.optimizer,
                result.iterations.last()
            );
            let mut last = f64::INFINITY;
            for iteration in &result.iterations {
                assert!(
                    iteration.objective <= last + 1e-9,
                    "{}: objective rose",
                    result.optimizer
                );
                last = iteration.objective;
            }
            assert_eq!(
                result.non_converged_subjects, 0,
                "{}: a subject's mode search did not converge at the fitted point",
                result.optimizer
            );
            eprintln!(
                "{}: objective {:.6}, outer iterations {}, objective evaluations {}, closure \
                 evaluations {}, inner Newton iterations {}",
                result.optimizer,
                result.objective,
                result.iterations.len(),
                result.counters.objective_evaluations,
                result.counters.closure_evaluations,
                result.counters.inner_newton_iterations
            );
        }
        let cold = &results[0];
        for other in &results[1..] {
            assert!(
                (other.objective - cold.objective).abs() < 1e-3,
                "{}: {} vs {}",
                other.optimizer,
                other.objective,
                cold.objective
            );
            for id in ["CL", "V", "SIGMA_ADD"] {
                let a = parameter(&other.model, id);
                let b = parameter(&cold.model, id);
                assert!(
                    (a - b).abs() < 1e-3 * b.abs(),
                    "{}: {id} {a} vs {b}",
                    other.optimizer
                );
            }
            assert!(
                other.counters.inner_newton_iterations < cold.counters.inner_newton_iterations,
                "{}: {} inner iterations vs cold {}",
                other.optimizer,
                other.counters.inner_newton_iterations,
                cold.counters.inner_newton_iterations
            );
        }
    }

    /// From a start perturbed on every block, every block moves toward the truth it was simulated
    /// from — the occasion-level covariance included.
    #[test]
    fn moves_every_block_toward_truth() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let start = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let result = fit_trust_region_occasion_experimental(
            &start,
            &population,
            &policy(),
            &fit_config(OccasionInnerTreatment::WarmStart),
        )
        .unwrap();
        assert!(result.converged);
        let fitted = load_model_package(
            &serde_json::to_vec(&json!({
                "schema_version": "mantra.model-package/v1alpha5",
                "scientific_model": result.model,
                "data_bindings": [],
                "capability_requirements": [],
                "extensions": {}
            }))
            .unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let closer =
            |fitted: f64, start: f64, truth: f64| (fitted - truth).abs() < (start - truth).abs();
        assert!(closer(parameter(&result.model, "CL"), START.0, TRUTH.0));
        assert!(closer(parameter(&result.model, "V"), START.1, TRUTH.1));
        assert!(
            closer(fitted.omega[0][0], START.2, TRUTH.2),
            "omega {}",
            fitted.omega[0][0]
        );
        let pi = fitted.occasion_block.as_ref().unwrap().pi[0][0];
        assert!(closer(pi, START.3, TRUTH.3), "pi {pi}");
        assert!(closer(
            parameter(&result.model, "SIGMA_ADD"),
            START.4,
            TRUTH.4
        ));
        assert!(result.metric.contains("log-Cholesky-Pi"));
        assert!(result.metric.contains("log-determinant curvature excluded"));
    }

    #[test]
    fn rejects_an_eta_only_model() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = SegmentedPopulation {
            total_records: 0,
            subjects: Vec::new(),
            declarations: Default::default(),
        };
        let error = fit_trust_region_occasion_experimental(
            &model,
            &population,
            &policy(),
            &fit_config(OccasionInnerTreatment::WarmStart),
        )
        .unwrap_err();
        assert!(
            matches!(error, MantraError::Validation(message) if message.contains("occasion-level"))
        );
    }
}
