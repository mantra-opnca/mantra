//! Occasion-aware population closure over `theta = [fixed_log; residual_log; omega_log_cholesky;
//! pi_log_cholesky; rho_log_cholesky]` (issue #52 Stage 4, designed under issue #21; the
//! `rho_log_cholesky` tier added by issue #81 Stage 2a phase 4): the exact gradient and
//! curvature of the `LaplaceContinuous` population objective under the exact `joint_laplace`
//! latent treatment, where each subject's latent vector is `x_i = [eta_i; kappa_i,0; ...;
//! kappa_i,K_i-1; period_kappa_i,0; ...; period_kappa_i,M_i-1]` and the population manifold gains
//! the occasion-level covariance `Pi` and — when a period-level block is present — the
//! period-level covariance `Rho`.
//!
//! **What is exact and what is declared.** For every subject the conditional-mode term
//! `Q_i(x_hat_i(theta), theta)` is differentiated exactly: its gradient by the envelope theorem
//! (`x_hat_i` is stationary), its Hessian by the implicit function theorem
//! `d(x_hat)/d(theta) = -H_xx^-1 Q_xtheta` composed with the joint carrier
//! [`mantra_engine::occasion_execution::conditional_nll_occasion_aware_joint_gradient_hessian_and_period`]
//! — the two-level Schur complement of the arrow matrix `[[H_thth, H_thx],[H_xth, diag_i(H_xx,i)]]`
//! that issue #21 asked for, applied one subject at a time so the `N (q + K r + M s)` latent block
//! is never assembled. The Laplace `0.5 log det H_xx,i` term's gradient is supplied by a
//! **declared candidate** ([`LogdetGradientCandidate`]) rather than the eta-only path's exact
//! dense third/fourth-order tensors: at a latent width of `q + K r` (184 on the K = 181 cohort)
//! those tensors are infeasible, and which scalable form to build is Research Question A of
//! `validation/iov_fitting/README.md`. The Hessian this module reports is the conditional term's
//! only; every value states this in its `random_effect_treatment`.
//!
//! **Sparsity.** `Omega` enters only the eta prior, `Pi` only the kappa prior, and `Rho` only the
//! period-kappa prior, so their partial cross blocks with fixed/residual parameters are exactly
//! zero — the same shortcut `population_conditional_nll_closure` uses for `Omega` — and every
//! cross block arises through `d(x_hat)/d(theta)`. The `Pi`/`Rho` blocks are each the sum over
//! occasion/period groups of the per-group prior's `Omega`-style closed forms, chained through
//! their own log-Cholesky charts.
//!
//! **Latent treatment.** Only `joint_laplace` (with the exact, theta-independent structural
//! trimming) is a stationary point of a scalar objective; the composed policy's screening and
//! carry-over switches make the population objective piecewise in `theta`. Callers wanting the
//! composed policy's cost get a named rejection from the fit layer, never a silently piecewise
//! gradient. The `LogdetGradientCandidate::OccasionBlockDirectionalContraction` candidate has no
//! period-tier awareness at all and rejects a period-block model explicitly (issue #81 Stage 2a
//! phase 4 scoped it out; only the two finite-difference candidates support Rho).

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::{
    conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse,
    evaluate_subject_occasion_aware_laplace_detailed_and_period,
    occasion_aware_joint_observation_term_and_period, occasion_aware_whitened_hessian_logdet,
};
use mantra_engine::occasion_population::OccasionSubjectModeCache;
use mantra_engine::occasions::{
    build_subject_schedules_with_period, SubjectOccasionSchedule, SubjectPeriodSchedule,
};
use mantra_engine::{eta_prior_omega_natural_derivatives, eta_prior_omega_natural_hessian};
use mantra_manifolds::CovarianceChart;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::latent_elimination::{eliminate_latent, BlockRegularization, LatentPriorChart};
use crate::perturbed_plans::{
    half_logdet_central_differences, LogdetDifferences, PerturbedLogdet, PerturbedPlans,
};
use crate::population_conditional_nll_closure::{
    theta_parameter_names, OmegaPrecomputedDerivatives, PopulationGradientDecomposition,
    PopulationGradientKind, PopulationGradientVector, SubjectGradientContribution,
};
use crate::{
    add_matrix, factorization_status, zero_matrix, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

/// How the gradient of each subject's `0.5 log det H_xx,i` Laplace term is obtained (issue #52
/// Stage 4, Research Question A). Every variant is named in the resulting gradient's
/// `random_effect_treatment`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogdetGradientCandidate {
    /// Leave the term out: the gradient is that of the profiled conditional objective only
    /// (`Σ_i Q_i(x_hat_i(theta), theta)`), exact for what it declares.
    Excluded,
    /// Central finite difference of `log det H_xx,i(x_hat_i(theta), theta)` along each theta
    /// coordinate, re-solving the subject's mode at every perturbed point from the unperturbed
    /// mode: `2 theta_dim` warm-started mode solves per subject, no derivative order above two.
    ///
    /// **Noise-limited (issue #257).** Each re-solve stops at `policy.eta_tolerance`, and unlike
    /// the objective, `log det H_xx` is first-order sensitive to the mode, so the mode error is
    /// divided by `step`: 5e-3 on `warfarin_iov`'s KA variance at the defaults. Kept as the
    /// comparison arm; [`Self::LinearizedModeCentralFiniteDifference`] is the default.
    CentralFiniteDifference { step: f64 },
    /// Central finite difference of `log det H_xx,i` along the *total* direction
    /// `(e_c, d x_hat/d theta_c)` of each theta coordinate, with the latent point moved along the
    /// implicit-function-theorem sensitivity the closure already computed and **no mode re-solve**
    /// (issue #257). That is the exact total derivative of `log det H_xx(x_hat(theta), theta)` up
    /// to the O(step^2) truncation of a central difference, so the conditional-mode tolerance
    /// enters only as a fixed bias of the base point rather than divided by `step`. One latent
    /// Hessian per perturbed point instead of a warm-started Newton solve. The default.
    LinearizedModeCentralFiniteDifference { step: f64 },
    /// Issue #52 Stage 4 Gate A round 2, **not the default and not validated as a wholesale
    /// replacement for `CentralFiniteDifference`** (see
    /// `validation/occasion_logdet_backend_spike/README.md`'s round 2 before using this in
    /// production). Fixed/residual theta coordinates use
    /// `conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse`, an
    /// **approximation** that drops third-order carry-over sensitivity across an occasion switch
    /// (see that function's doc comment) but stays near-linear in the occasion count `K` instead
    /// of `CentralFiniteDifference`'s per-coordinate re-solve cost, which scales with the full
    /// latent width `q + K*r` regardless of which theta coordinate is perturbed. Omega/Pi
    /// coordinates fall back to the same central-finite-difference re-solve
    /// `CentralFiniteDifference` uses (`fallback_step`): the data term's own directional
    /// derivative along a pure-Omega/Pi direction is exactly zero (the data term never depends on
    /// Omega/Pi), so the fast contraction has nothing to contribute there, and these columns don't
    /// scale with `K` in the first place.
    OccasionBlockDirectionalContraction { fallback_step: f64 },
    /// The exact gradient and Hessian of `0.5 log det H_xx` (issue #293), from the third- and
    /// fourth-order derivatives of the observation term at the subject's global width, in the
    /// basis that moves with Omega's and Pi's charts (`occasion_exact_closure`): no finite
    /// difference, and the subject closures carry `logdet_hessian`. Its cost grows as the fourth
    /// power of the latent width, so it is for few occasions; a subject past the closure's byte
    /// limit, a period block and the plans the basis does not cover are refused by name.
    Exact,
}

/// Settings of one occasion-aware closure evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OccasionClosureSettings {
    pub logdet_gradient: LogdetGradientCandidate,
}

impl Default for OccasionClosureSettings {
    fn default() -> Self {
        Self {
            logdet_gradient: LogdetGradientCandidate::LinearizedModeCentralFiniteDifference {
                step: 1e-4,
            },
        }
    }
}

/// One subject's occasion-aware closure at its `joint_laplace` mode.
#[derive(Debug, Clone)]
pub struct SubjectOccasionLaplaceClosure {
    pub subject: SubjectId,
    /// `[eta; kappa_group_0; ...]`, the accepted conditional mode.
    pub mode: Vec<f64>,
    pub group_count: usize,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    /// Exact gradient of `Q_i(x_hat_i(theta), theta)` (envelope theorem), theta order.
    pub conditional_gradient: Vec<f64>,
    /// Exact Hessian of `Q_i(x_hat_i(theta), theta)` (implicit function theorem), theta order.
    pub conditional_hessian: Vec<Vec<f64>>,
    /// Gradient of `0.5 log det H_xx,i` by the declared candidate; zeros under `Excluded`.
    pub logdet_gradient: Vec<f64>,
    /// The exact Hessian of `0.5 log det H_xx,i`, theta order, under the `Exact` candidate
    /// (issue #293); `None` under every other, whose curvature for this term the fitter estimates.
    pub logdet_hessian: Option<Vec<Vec<f64>>>,
    /// `d(x_hat)/d(theta)`, `n_x x theta_dim`.
    pub latent_theta_sensitivity: Vec<Vec<f64>>,
    /// `|d(conditional_nll)/d(latent)|` at the reported mode: zero to the search tolerance when
    /// `converged`, the genuine residual of an inexact (iteration-capped) inner search otherwise.
    pub latent_gradient_norm: f64,
    /// `-Q_thetax H_xx^-1 g_x`, theta order: the term the joint `(theta, x)` Newton step adds to
    /// the population gradient when the inner search is *not* converged (issue #21's
    /// "simultaneous" step, eliminated through the arrow structure). Exactly zero at a converged
    /// mode; the fit layer adds it only under an inexact-inner treatment.
    pub inexact_inner_correction: Vec<f64>,
    /// What this subject's closure says of how its terms were reached (issue #276): zero where
    /// its log-determinant re-solves converged and its elimination factored the Hessian as it
    /// stands.
    pub regularization: BlockRegularization,
    pub converged: bool,
    pub iterations: usize,
}

impl SubjectOccasionLaplaceClosure {
    /// `conditional_gradient + logdet_gradient`: this subject's contribution to the population
    /// `laplace_nll` gradient under the declared candidate.
    /// `conditional_hessian + logdet_hessian`: this subject's exact `laplace_nll` Hessian, where
    /// the `Exact` candidate gave the log-determinant's (issue #293); `None` otherwise.
    pub fn laplace_hessian(&self) -> Option<Vec<Vec<f64>>> {
        let logdet = self.logdet_hessian.as_ref()?;
        Some(
            self.conditional_hessian
                .iter()
                .zip(logdet)
                .map(|(row, add)| row.iter().zip(add).map(|(a, b)| a + b).collect())
                .collect(),
        )
    }

    pub fn laplace_gradient(&self) -> Vec<f64> {
        self.conditional_gradient
            .iter()
            .zip(&self.logdet_gradient)
            .map(|(a, b)| a + b)
            .collect()
    }
}

/// The population closure: `Σ_i` of the subject closures, with declared-treatment metadata.
#[derive(Debug, Clone)]
pub struct OccasionPopulationClosure {
    /// `Σ_i laplace_nll_i` over evaluated subjects (the `LaplaceContinuous` objective under
    /// `joint_laplace`); `None` when any subject failed, matching
    /// `evaluate_population_occasion_aware`'s convention.
    pub objective: Option<f64>,
    /// The full `laplace_nll` gradient: exact conditional term plus the declared log-det candidate.
    pub gradient: PopulationGradientDecomposition,
    /// The conditional term's exact curvature only (see the module doc). Subject-level numbers:
    /// this closure is what a fit calls per iteration and is never a report, so it enumerates no
    /// per-record entries (issue #17).
    pub conditional_hessian: crate::SubjectLevelInformation,
    /// `sum_i` of the subjects' exact `0.5 log det H_xx,i` Hessians, theta order, under the
    /// `Exact` candidate (issue #293); `None` under every other.
    pub logdet_hessian: Option<Vec<Vec<f64>>>,
    pub unconverged_subjects: Vec<SubjectId>,
    pub damped_subjects: Vec<SubjectId>,
    pub subjects: Vec<SubjectOccasionLaplaceClosure>,
}

impl OccasionPopulationClosure {
    /// Records every subject's accepted mode into `cache`, for the next evaluation's warm start.
    pub fn record_modes(&self, cache: &mut OccasionSubjectModeCache) {
        for subject in &self.subjects {
            cache.record(subject.subject.clone(), subject.mode.clone());
        }
    }
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky]` at
/// the plan's current parameters.
pub fn occasion_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    let mut theta = model.fixed_log_coordinates();
    theta.extend(model.free_residual_log_coordinates());
    // Issues #98/#186: the free (non-replica) Omega sub-matrix only — see `read_coordinates` in
    // `mantra-fit` for the eta-only analogue of this same reduction.
    if model.omega_free_dimension() > 0 {
        theta.extend(model.free_omega_chart_point()?.coordinates()?);
    }
    if model.occasion_block.is_some() && model.pi_free_dimension() > 0 {
        theta.extend(model.free_pi_chart_point()?.coordinates()?);
    }
    if model.period_block.is_some() && model.rho_free_dimension() > 0 {
        theta.extend(model.free_rho_chart_point()?.coordinates()?);
    }
    Ok(theta)
}

/// The plan at `theta` (see [`occasion_theta_coordinates`]), through the same chart mutators a
/// fit applies.
pub fn occasion_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    // The free coordinates throughout (issue #325): a held parameter, or the held group of Pi or
    // Rho, is no coordinate of the plan's theta.
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let m_pi = model.pi_coordinate_dimension();
    let m_rho = model.rho_coordinate_dimension();
    if theta.len() != p + s + m + m_pi + m_rho {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {}",
            theta.len(),
            p + s + m + m_pi + m_rho
        )));
    }
    model.reject_structured_omega("occasion_population_closure")?;
    let mut candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_free_residual_log_coordinates(&theta[p..p + s])?
        .with_free_omega_coordinates(&theta[p + s..p + s + m])?;
    if m_pi > 0 {
        candidate = candidate.with_free_pi_coordinates(&theta[p + s + m..p + s + m + m_pi])?;
    }
    if m_rho > 0 {
        candidate = candidate.with_free_rho_coordinates(&theta[p + s + m + m_pi..])?;
    }
    Ok(candidate)
}

/// Adds one SPD prior block's chart-chained gradient, latent cross block, and Hessian for the
/// term `0.5 xᵀ Σ⁻¹ x + 0.5 log det Σ` — `x` occupying latent `slots` — into the theta block
/// starting at `offset`. Exactly the `Omega` chain rule of
/// `subject_implicit_function_theorem_closure_with_precomputed_cached`, factored so the `Pi`
/// block can apply it once per occasion group.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn add_spd_prior_block(
    x: &[f64],
    sigma: &[Vec<f64>],
    precomputed: &OmegaPrecomputedDerivatives,
    offset: usize,
    slots: &[usize],
    gradient: &mut [f64],
    cross: &mut [Vec<f64>],
    hessian: &mut [Vec<f64>],
) -> Result<()> {
    let (natural_gradient, natural_cross) = eta_prior_omega_natural_derivatives(x, sigma)?;
    let natural_hessian = eta_prior_omega_natural_hessian(x, sigma)?;
    let jacobian = &precomputed.omega_jacobian;
    let second = &precomputed.omega_second;
    let rows = precomputed.omega_rows;
    let m = precomputed.m;
    for c in 0..m {
        let mut g = 0.0;
        for row in 0..rows {
            g += natural_gradient[row] * jacobian[row][c];
        }
        gradient[offset + c] += g;
        for (local, &slot) in slots.iter().enumerate() {
            let mut value = 0.0;
            for row in 0..rows {
                value += natural_cross[row][local] * jacobian[row][c];
            }
            cross[offset + c][slot] += value;
        }
        for e in 0..m {
            let mut value = 0.0;
            for row_a in 0..rows {
                for row_b in 0..rows {
                    value +=
                        natural_hessian[row_a][row_b] * jacobian[row_a][c] * jacobian[row_b][e];
                }
                value += natural_gradient[row_a] * second[row_a][c][e];
            }
            hessian[offset + c][offset + e] += value;
        }
    }
    Ok(())
}

/// One subject's closure (see the module doc). `seed` warm-starts the mode search.
/// `rho_precomputed` is `None` when the model has no period-level block (issue #81 Stage 2a
/// phase 4), mirroring how `pi_precomputed` degenerates when there is no occasion block.
#[allow(clippy::too_many_arguments)]
pub fn subject_occasion_laplace_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    policy: &RuntimePolicy,
    settings: &OccasionClosureSettings,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    pi_precomputed: &OmegaPrecomputedDerivatives,
    rho_precomputed: Option<&OmegaPrecomputedDerivatives>,
    seed: Option<&[f64]>,
) -> Result<SubjectOccasionLaplaceClosure> {
    subject_occasion_laplace_closure_sharing(
        model,
        subject,
        schedule,
        period_schedule,
        policy,
        settings,
        omega_precomputed,
        pi_precomputed,
        rho_precomputed,
        seed,
        &theta_perturbations(model, settings),
    )
}

/// The plans at `theta` plus and minus the step that `settings`' log-determinant difference
/// evaluates. They are the same for every subject, so a population evaluation shares one.
fn theta_perturbations<'a>(
    model: &'a ExecutableModelPlan,
    settings: &OccasionClosureSettings,
) -> PerturbedPlans<'a> {
    let step = match settings.logdet_gradient {
        // Never asked for a plan.
        LogdetGradientCandidate::Excluded | LogdetGradientCandidate::Exact => 0.0,
        LogdetGradientCandidate::CentralFiniteDifference { step }
        | LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step } => step,
        LogdetGradientCandidate::OccasionBlockDirectionalContraction { fallback_step } => {
            fallback_step
        }
    };
    PerturbedPlans::new(
        step,
        move || occasion_theta_coordinates(model),
        move |point| occasion_model_at_theta(model, point),
    )
}

/// [`subject_occasion_laplace_closure`] on perturbed plans shared with the other subjects of the
/// evaluation (`theta_plans`, from [`theta_perturbations`] of the same `model` and `settings`).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn subject_occasion_laplace_closure_sharing(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    period_schedule: Option<&SubjectPeriodSchedule>,
    policy: &RuntimePolicy,
    settings: &OccasionClosureSettings,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    pi_precomputed: &OmegaPrecomputedDerivatives,
    rho_precomputed: Option<&OmegaPrecomputedDerivatives>,
    seed: Option<&[f64]>,
    theta_plans: &PerturbedPlans<'_>,
) -> Result<SubjectOccasionLaplaceClosure> {
    // Issue #199: occasion-aware fitting is explicitly out of scope for this closure extension
    // — unlike the eta-only closure (`population_conditional_nll_closure.rs`), this function's
    // own `p`/`s`/`theta_dim` have not been made free-coordinate-aware, so a held-nonzero
    // parameter reaching here (now that `OmegaPrecomputedDerivatives::for_omega` itself accepts
    // held-nonzero) would silently misalign rather than error. `fit_trust_region_occasion`
    // already rejects any held model before reaching this function; this guard is defense in depth
    // for any other caller.
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "subject_occasion_laplace_closure needs an occasion-level block".into(),
        ));
    }
    if settings.logdet_gradient == LogdetGradientCandidate::Exact {
        if period_schedule.is_some() {
            return Err(MantraError::Unsupported(
                "the exact occasion closure does not cover a period-level block (issue #293)"
                    .into(),
            ));
        }
        return crate::occasion_exact_closure::subject_occasion_exact_laplace_closure(
            model, subject, schedule, policy, true, seed,
        );
    }
    let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        period_schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = detailed.result.mode.clone();
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let q = model.eta_dimension();
    let k = schedule.group_count();
    let period_group_count = period_schedule.map_or(0, SubjectPeriodSchedule::group_count);
    let n_x = mode.len();
    let m = omega_precomputed.m;
    let m_pi = pi_precomputed.m;
    let m_rho = rho_precomputed.map_or(0, |precomputed| precomputed.m);
    let theta_dim = p + s + m + m_pi + m_rho;

    // The latent vector is eliminated in the basis where its prior is the identity (issue #280,
    // `latent_elimination`): the observation term's joint derivative at the mode, the prior's
    // blocks in the order the engine whitened the latent vector by, and the whitened mode the
    // search itself ended at.
    let (_, observation_gradient, observation_hessian) =
        occasion_aware_joint_observation_term_and_period(
            model,
            subject,
            schedule,
            period_schedule,
            &mode,
            policy.generic_ode_solver,
        )?;
    // The engine's tensor holds every residual parameter between the fixed effects and the latent
    // vector; a held one is no coordinate (issue #325).
    let (observation_gradient, observation_hessian) =
        crate::population_conditional_nll_closure::restrict_to_free_residuals(
            model,
            p,
            observation_gradient,
            observation_hessian,
        );
    let whitening = &detailed.whitening;
    let mut charts = Vec::with_capacity(1 + k + period_group_count);
    if q > 0 {
        charts.push(LatentPriorChart {
            precomputed: omega_precomputed,
            theta_offset: p + s,
        });
    }
    charts.extend((0..k).map(|_| LatentPriorChart {
        precomputed: pi_precomputed,
        theta_offset: p + s + m,
    }));
    if period_group_count > 0 {
        let rho_precomputed = rho_precomputed.ok_or_else(|| {
            MantraError::Validation(
                "subject_occasion_laplace_closure has period groups but no rho_precomputed".into(),
            )
        })?;
        charts.extend((0..period_group_count).map(|_| LatentPriorChart {
            precomputed: rho_precomputed,
            theta_offset: p + s + m + m_pi,
        }));
    }
    let elimination = eliminate_latent(
        p + s,
        theta_dim,
        &observation_gradient,
        &observation_hessian,
        whitening,
        &detailed.whitened_mode,
        &charts,
    )?;
    let latent_theta_sensitivity = &elimination.latent_theta_sensitivity;
    let latent_gradient_norm = whitening.latent_gradient_norm(&detailed.whitened_gradient);
    let inexact_inner_correction =
        elimination.inexact_inner_correction(&detailed.whitened_gradient)?;

    // The finite differences below are of `0.5 ln|W|`, the log-determinant of the latent Hessian
    // in the basis where the prior is the identity; `0.5 ln|H| = 0.5 ln|W| - 0.5 ln|Sigma|`, and
    // the prior's part is subtracted in closed form afterwards (`LatentElimination::
    // half_prior_logdet_gradient`).
    //
    // The log-determinant at a perturbed plan with the mode re-solved there, warm-started from
    // the base mode.
    let resolved_logdet = |perturbed: &ExecutableModelPlan| -> Result<PerturbedLogdet> {
        let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
            perturbed,
            subject,
            schedule,
            period_schedule,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            policy.generic_ode_solver,
            Some(&mode),
        )?;
        Ok(PerturbedLogdet {
            value: detailed.whitened_hessian_log_determinant,
            converged: detailed.result.converged,
        })
    };
    let (mut logdet_gradient, logdet_differences) = match settings.logdet_gradient {
        LogdetGradientCandidate::Excluded => (vec![0.0; theta_dim], LogdetDifferences::default()),
        LogdetGradientCandidate::Exact => {
            unreachable!("the exact candidate returns through the exact closure above")
        }
        LogdetGradientCandidate::CentralFiniteDifference { step } => {
            let mut logdet_gradient = vec![0.0; theta_dim];
            let differences = half_logdet_central_differences(
                theta_plans,
                step,
                0..theta_dim,
                &mut logdet_gradient,
                |perturbed, _, _| resolved_logdet(perturbed),
            )?;
            (logdet_gradient, differences)
        }
        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step } => {
            let mut logdet_gradient = vec![0.0; theta_dim];
            // Total derivative along (e_c, S_c): the perturbed model's latent point is the base
            // mode moved along the IFT sensitivity, never re-solved.
            let differences = half_logdet_central_differences(
                theta_plans,
                step,
                0..theta_dim,
                &mut logdet_gradient,
                |perturbed, c, sign| {
                    let latent: Vec<f64> = (0..n_x)
                        .map(|kx| mode[kx] + sign * step * latent_theta_sensitivity[kx][c])
                        .collect();
                    occasion_aware_whitened_hessian_logdet(
                        perturbed,
                        subject,
                        schedule,
                        period_schedule,
                        &latent,
                        policy.generic_ode_solver,
                    )
                    // No mode is solved for here: the latent point is given.
                    .map(|value| PerturbedLogdet {
                        value,
                        converged: true,
                    })
                },
            )?;
            (logdet_gradient, differences)
        }
        LogdetGradientCandidate::OccasionBlockDirectionalContraction { fallback_step } => {
            let mut logdet_gradient = vec![0.0; theta_dim];
            // Fixed/residual coordinates: the fast, occasion-block-approximate contraction whose
            // cost is meant to stay near-linear in K instead of scaling with the full latent
            // width q + K*r the way CentralFiniteDifference's re-solves do.
            for c in 0..(p + s) {
                let mut fixed_residual_direction = vec![0.0; p + s];
                fixed_residual_direction[c] = 1.0;
                let latent_direction: Vec<f64> =
                    (0..n_x).map(|kx| latent_theta_sensitivity[kx][c]).collect();
                let d_w = conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse(
                    model,
                    subject,
                    schedule,
                    &mode,
                    &fixed_residual_direction,
                    &latent_direction,
                )?;
                // 0.5 * d(logdet H_xx)/d(theta_c) = 0.5 * tr(H_xx^-1 * D_w[H_xx]), taken in the
                // whitened basis the latent Hessian is factored in.
                logdet_gradient[c] = 0.5 * elimination.inverse_trace(whitening, &d_w)?;
            }
            // Omega/Pi coordinates: the data term doesn't depend on Omega/Pi at all, so the fast
            // contraction (a data-term-only primitive) has nothing to contribute here; these
            // columns don't scale with K, so a plain re-solve is not the cost problem this
            // candidate targets.
            let differences = if p + s < theta_dim {
                half_logdet_central_differences(
                    theta_plans,
                    fallback_step,
                    (p + s)..theta_dim,
                    &mut logdet_gradient,
                    |perturbed, _, _| resolved_logdet(perturbed),
                )?
            } else {
                LogdetDifferences::default()
            };
            (logdet_gradient, differences)
        }
    };
    if settings.logdet_gradient != LogdetGradientCandidate::Excluded {
        elimination.half_logdet_gradient(&mut logdet_gradient);
    }

    let regularization = BlockRegularization::new(&elimination, logdet_differences);
    Ok(SubjectOccasionLaplaceClosure {
        subject: subject.subject.clone(),
        mode,
        group_count: k,
        conditional_nll: detailed.result.conditional_nll,
        laplace_nll: detailed.result.laplace_nll,
        conditional_gradient: elimination.gradient,
        conditional_hessian: elimination.hessian,
        logdet_gradient,
        logdet_hessian: None,
        latent_theta_sensitivity: elimination.latent_theta_sensitivity,
        latent_gradient_norm,
        inexact_inner_correction,
        regularization,
        converged: detailed.result.converged,
        iterations: detailed.result.iterations,
    })
}

/// The population closure (see the module doc): subjects evaluated in parallel, summed serially
/// in population order for bitwise thread-count invariance; a subject's hard error aborts the call
/// unless `policy.capture_subject_failures` is set, in which case it is reported in
/// `conditional_hessian.failed_subjects` and the objective is `None`.
pub fn population_occasion_laplace_nll_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    settings: &OccasionClosureSettings,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionPopulationClosure> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "population_occasion_laplace_nll_closure needs an occasion-level block".into(),
        )
    })?;
    // Issue #81 axis 3 phase 8: the finite-difference logdet-gradient candidates (the default
    // LinearizedModeCentralFiniteDifference, issue #257, and the re-solving CentralFiniteDifference)
    // route through the occasion-aware evaluation and joint gradient/Hessian passes, extended in
    // phase 8b to resolve a residual-effect binding correctly (the default is checked against
    // finite differences of the objective with one below). OccasionBlockDirectionalContraction
    // (Gate A round 2, not the default and not CLI-reachable) still routes through
    // conditional_nll_occasion_aware_directional_third_order_contraction_block_sparse, which was
    // not extended -- reject that specific combination explicitly rather than silently computing
    // against the unresolved base residual scale.
    if matches!(
        settings.logdet_gradient,
        LogdetGradientCandidate::OccasionBlockDirectionalContraction { .. }
    ) && !model.residual_effect_bindings.is_empty()
    {
        return Err(MantraError::Unsupported(
            "population_occasion_laplace_nll_closure's OccasionBlockDirectionalContraction logdet \
gradient candidate does not support a residual-effect binding yet (issue #81 axis 3 phase 8); use \
the default LinearizedModeCentralFiniteDifference candidate instead"
                .into(),
        ));
    }
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let _ = block;
    let pi_precomputed = OmegaPrecomputedDerivatives::for_pi(model)?;
    // Issue #81 Stage 2a phase 4: `None` for a model with no period-level block, mirroring
    // `pi_precomputed`'s own degeneration when there is no occasion block.
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|_| OmegaPrecomputedDerivatives::for_rho(model))
        .transpose()?;

    let theta_plans = theta_perturbations(model, settings);
    let evaluate_one = |subject: &SubjectEvents| -> Result<SubjectOccasionLaplaceClosure> {
        let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
        subject_occasion_laplace_closure_sharing(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            policy,
            settings,
            &omega_precomputed,
            &pi_precomputed,
            rho_precomputed.as_ref(),
            cache.and_then(|cache| cache.seed_for(&subject.subject)),
            &theta_plans,
        )
    };
    let evaluate_all = || -> Vec<(SubjectId, Result<SubjectOccasionLaplaceClosure>)> {
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| (subject.subject.clone(), evaluate_one(subject)),
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    assemble_occasion_population_closure(
        model, population, &names, theta_dim, settings, policy, results,
    )
}

/// Shared post-dispatch assembly for [`population_occasion_laplace_nll_closure`] and its batched
/// sibling [`population_occasion_laplace_nll_closure_batched`] (issue #229): identical to that
/// function's own body, factored out so a batched multi-population dispatch cannot silently
/// diverge from the single-population path.
#[allow(clippy::too_many_arguments)]
fn assemble_occasion_population_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    names: &[String],
    theta_dim: usize,
    settings: &OccasionClosureSettings,
    policy: &RuntimePolicy,
    results: Vec<(SubjectId, Result<SubjectOccasionLaplaceClosure>)>,
) -> Result<OccasionPopulationClosure> {
    let (accepted, failed_subjects) = crate::subject_axis::settle(
        results,
        policy,
        "occasion-aware population closure",
        population.subjects.len(),
        // The call stops at its first failing subject: say which one it was.
        |subject, error| mantra_engine::occasion_execution::in_block("subject", &subject.0, error),
    )?;
    let subjects: Vec<SubjectOccasionLaplaceClosure> =
        accepted.into_iter().map(|(_, closure)| closure).collect();

    let mut objective = 0.0;
    let mut gradient_values = vec![0.0; theta_dim];
    let mut hessian_values = zero_matrix(theta_dim);
    let mut gradient_subjects = Vec::with_capacity(subjects.len());
    let mut hessian_subjects = Vec::with_capacity(subjects.len());
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    let mut logdet_hessian = (settings.logdet_gradient == LogdetGradientCandidate::Exact)
        .then(|| zero_matrix(theta_dim));
    for closure in &subjects {
        objective += closure.laplace_nll;
        if let (Some(total), Some(subject)) = (&mut logdet_hessian, &closure.logdet_hessian) {
            add_matrix(total, subject);
        }
        let laplace_gradient = closure.laplace_gradient();
        for (total, value) in gradient_values.iter_mut().zip(&laplace_gradient) {
            *total += value;
        }
        add_matrix(&mut hessian_values, &closure.conditional_hessian);
        if !closure.converged {
            unconverged_subjects.push(closure.subject.clone());
        }
        if closure.regularization.latent_hessian_damping > 0.0 {
            damped_subjects.push(closure.subject.clone());
        }
        gradient_subjects.push(SubjectGradientContribution {
            subject: closure.subject.clone(),
            values: laplace_gradient,
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: closure.subject.clone(),
            values: closure.conditional_hessian.clone(),
            damping: closure.regularization.latent_hessian_damping,
        });
    }

    let logdet_treatment = match settings.logdet_gradient {
        LogdetGradientCandidate::Excluded => "the Laplace log-determinant term is EXCLUDED from \
            this gradient (declared candidate: excluded)"
            .to_string(),
        LogdetGradientCandidate::CentralFiniteDifference { step } => format!(
            "the Laplace log-determinant term's gradient is a central finite difference (step {step:e}) \
             of log det H_xx along each theta coordinate with the mode re-solved at every perturbed \
             point (declared candidate: central_finite_difference)"
        ),
        LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step } => format!(
            "the Laplace log-determinant term's gradient is a central finite difference (step {step:e}) \
             of log det H_xx along the total direction (e_c, d x_hat / d theta_c) of each theta \
             coordinate, the latent point moved along the implicit-function-theorem sensitivity \
             with no mode re-solve (declared candidate: linearized_mode_central_finite_difference)"
        ),
        LogdetGradientCandidate::Exact => "the Laplace log-determinant term's gradient and \
            Hessian are exact, from the observation term's third- and fourth-order derivatives at \
            the subject's global width in the basis that moves with Omega's and Pi's charts \
            (declared candidate: exact)"
            .to_string(),
        LogdetGradientCandidate::OccasionBlockDirectionalContraction { fallback_step } => format!(
            "the Laplace log-determinant term's gradient uses an occasion-block-approximate \
             directional contraction for fixed/residual coordinates (drops third-order carry-over \
             sensitivity across an occasion switch -- not validated as a default, see \
             validation/occasion_logdet_backend_spike/README.md) and a central finite difference \
             (step {fallback_step:e}) for omega/pi coordinates (declared candidate: \
             occasion_block_directional_contraction)"
        ),
    };
    let random_effect_treatment_gradient = format!(
        "occasion-aware latent vector [eta; kappa_group_0; ...; period_kappa_group_0; ...] at its \
         exact joint_laplace conditional mode (structural trimming only, no screening or \
         carry-over truncation); the conditional_nll term is differentiated exactly via the \
         envelope theorem; {logdet_treatment}"
    );
    let random_effect_treatment_hessian = "occasion-aware latent vector [eta; kappa_group_0; ...; \
        period_kappa_group_0; ...] at its exact joint_laplace conditional mode; the \
        conditional_nll term is differentiated exactly via the implicit function theorem \
        (d(x_hat)/d(theta) solved from the latent block of the joint carrier); the Laplace \
        log-determinant term's curvature is EXCLUDED"
        .to_string();
    let chart = if model.period_block.is_some() {
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega); \
        log-cholesky (Pi); log-cholesky (Rho)"
            .to_string()
    } else {
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega); \
        log-cholesky (Pi)"
            .to_string()
    };
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationOccasionLaplaceNllGradient,
            parameters: names.to_vec(),
            chart: chart.clone(),
            expectation: "none - total derivative of the full laplace_nll objective at the \
                realized data and current theta, under the declared log-determinant candidate"
                .into(),
            random_effect_treatment: random_effect_treatment_gradient,
            observation_model: crate::observation_model_label(model),
            censoring_treatment: censoring_treatment.clone(),
            missing_treatment: missing_treatment.clone(),
            values: gradient_values,
        },
        subjects: gradient_subjects,
    };
    let regularization = hessian_subjects
        .iter()
        .map(|s| s.damping)
        .fold(0.0_f64, f64::max);
    let conditional_hessian = crate::SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationConditionalNllObservedHessian,
            parameters: names.to_vec(),
            chart,
            expectation: "none - exact total derivative (observed curvature) of the \
                conditional-mode-only term at the realized data and current theta"
                .into(),
            random_effect_treatment: random_effect_treatment_hessian,
            observation_model: crate::observation_model_label(model),
            censoring_treatment,
            missing_treatment,
            regularization,
            factorization_status: factorization_status(&hessian_values),
            values: hessian_values,
        },
        subjects: hessian_subjects,
        failed_subjects: failed_subjects.clone(),
    };
    Ok(OccasionPopulationClosure {
        objective: failed_subjects.is_empty().then_some(objective),
        gradient,
        conditional_hessian,
        logdet_hessian,
        unconverged_subjects,
        damped_subjects,
        subjects,
    })
}

/// Same per-subject computation as [`population_occasion_laplace_nll_closure`], but over several
/// independent replicate populations in **one** rayon dispatch instead of one dispatch per
/// population (issue #229 -- see [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`](
/// crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_batched_cached)
/// for the general rationale). `cache` applies identically to every replicate; every existing
/// caller of this pattern (`monte_carlo_occasion_score_information`) already passes `None`.
pub fn population_occasion_laplace_nll_closure_batched(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    settings: &OccasionClosureSettings,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<Vec<Result<OccasionPopulationClosure>>> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "population_occasion_laplace_nll_closure_batched needs an occasion-level block".into(),
        )
    })?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let _ = block;
    let pi_precomputed = OmegaPrecomputedDerivatives::for_pi(model)?;
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|_| OmegaPrecomputedDerivatives::for_rho(model))
        .transpose()?;

    let theta_plans = theta_perturbations(model, settings);
    let evaluate_one = |subject: &SubjectEvents| -> Result<SubjectOccasionLaplaceClosure> {
        let (schedule, period_schedule) = build_subject_schedules_with_period(model, subject)?;
        subject_occasion_laplace_closure_sharing(
            model,
            subject,
            &schedule,
            period_schedule.as_ref(),
            policy,
            settings,
            &omega_precomputed,
            &pi_precomputed,
            rho_precomputed.as_ref(),
            cache.and_then(|cache| cache.seed_for(&subject.subject)),
            &theta_plans,
        )
    };

    // Population-major, subject-minor: the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (p_idx, population) in populations.iter().enumerate() {
        for s_idx in 0..population.subjects.len() {
            work.push((p_idx, s_idx));
        }
    }
    let evaluate_all = || -> Vec<(usize, SubjectId, Result<SubjectOccasionLaplaceClosure>)> {
        mantra_exec::map(mantra_exec::Axis::Subject, &work, |&(p_idx, s_idx)| {
            let subject = &populations[p_idx].subjects[s_idx];
            (p_idx, subject.subject.clone(), evaluate_one(subject))
        })
    };
    let results = mantra_engine::prepared::region_over(
        populations
            .iter()
            .map(|population| population.subjects.as_slice()),
        policy.num_threads,
        evaluate_all,
    )?;

    let mut per_population: Vec<Vec<(SubjectId, Result<SubjectOccasionLaplaceClosure>)>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, subject_id, result) in results {
        per_population[p_idx].push((subject_id, result));
    }

    Ok(per_population
        .into_iter()
        .zip(populations)
        .map(|(results, population)| {
            assemble_occasion_population_closure(
                model, population, &names, theta_dim, settings, policy, results,
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_engine::occasion_population::{
        evaluate_population_occasion_aware, OccasionPopulationSettings, OccasionPopulationTreatment,
    };
    use mantra_model::load_model_package;
    use mantra_types::math;

    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov.events.json"
        ))
        .unwrap()
        .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    /// `fixture()`'s model, with a genuinely-wired (not synthetic no-op) period-level block
    /// nested inside the existing occasion block: `CL_i` gains an additive `KAPPA_PERIOD` term,
    /// wired the same way `occasion_information.rs`'s own `period_iov_plan` wires its `KAPPA_
    /// PERIOD` (issue #81 Stage 2a phase 4). Reuses `fixture()`'s own events unmodified — the
    /// gradient/Hessian FD checks below only need `objective(theta)` to be a deterministic
    /// function of `theta` and the recorded data, not that the data was generated under this
    /// exact period-wired model.
    fn period_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let (base_model, population) = fixture();
        let mut value = serde_json::to_value(&base_model.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP",
                "effects": ["KAPPA_PERIOD"],
                "covariance": [[0.05]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let cl_inner = value["individual_parameters"][0]["expression"]["args"][1]["arg"].clone();
        value["individual_parameters"][0]["expression"]["args"][1]["arg"] = serde_json::json!({
            "op": "add",
            "args": [cl_inner, {"op": "random_effect", "id": "KAPPA_PERIOD"}]
        });
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let plan = model.compile().unwrap();
        (plan, population)
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-9,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn population_objective(model: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
        let policy = policy();
        evaluate_population_occasion_aware(
            model,
            population,
            &OccasionPopulationSettings {
                treatment: OccasionPopulationTreatment::JointLaplace,
                tolerance: policy.eta_tolerance,
                max_iterations: policy.eta_max_iterations,
                generic_ode_solver: policy.generic_ode_solver,
                population_carry_over_budget: None,
            },
        )
        .unwrap()
        .objective
        .unwrap()
    }

    /// Issue #280: the Laplace objective and its gradient as a prior covariance goes singular
    /// along a direction that is not a coordinate axis. The last Cholesky pivot of Omega, then of
    /// Pi, is taken from `1e-1` down to `1e-6`; at each, every subject's mode search converges and
    /// the closure's gradient is a central difference of the objective.
    ///
    /// With the mode search in the latent basis this failed twice over. From an Omega pivot of
    /// `1e-4` on, the gradient could not be resolved below the search tolerance and the damping a
    /// non-convex start needed was the size of `Omega^-1`'s entries, so the objective was off by
    /// nats (the difference below was 5.6 where it is 1e-7). And at this tolerance a cold search
    /// could run out its iteration budget at any Omega, the first row included: its merit refused
    /// a last step whose decrease the objective cannot resolve (`MODE_SEARCH_MERIT`).
    #[test]
    fn objective_and_gradient_agree_as_a_prior_covariance_goes_singular() {
        let (model, population) = fixture();
        let policy = policy();
        let base_theta = occasion_theta_coordinates(&model).unwrap();
        let names = theta_parameter_names(&model);
        let last = |prefix: &str| {
            names
                .iter()
                .rposition(|name| name.starts_with(prefix))
                .unwrap()
        };
        let step = 1e-4;
        for coordinate in [last("omega_log_cholesky"), last("pi_log_cholesky")] {
            for exponent in 1..=6 {
                let pivot = 10f64.powi(-exponent);
                let mut theta = base_theta.clone();
                theta[coordinate] = math::ln(pivot);
                let closure = population_occasion_laplace_nll_closure(
                    &occasion_model_at_theta(&model, &theta).unwrap(),
                    &population,
                    &policy,
                    &OccasionClosureSettings::default(),
                    None,
                )
                .unwrap();
                assert!(
                    closure.unconverged_subjects.is_empty() && closure.damped_subjects.is_empty(),
                    "{} at {pivot:e}: unconverged {:?}, damped {:?}",
                    names[coordinate],
                    closure.unconverged_subjects,
                    closure.damped_subjects
                );
                for c in 0..theta.len() {
                    let objective_at = |shift: f64| {
                        let mut point = theta.clone();
                        point[c] += shift;
                        population_objective(
                            &occasion_model_at_theta(&model, &point).unwrap(),
                            &population,
                        )
                    };
                    let fd = (objective_at(step) - objective_at(-step)) / (2.0 * step);
                    let exact = closure.gradient.gradient.values[c];
                    assert!(
                        (exact - fd).abs() < 2e-5 * exact.abs().max(1.0),
                        "{} at {pivot:e}: gradient[{}] {exact} vs fd {fd}",
                        names[coordinate],
                        names[c]
                    );
                }
            }
        }
    }

    #[test]
    fn theta_names_append_the_pi_block_after_omega() {
        let (model, _) = fixture();
        let names = theta_parameter_names(&model);
        let p = model.fixed_parameter_ids.len();
        let s = model.residual_parameter_count();
        assert_eq!(names.len(), p + s + 6 + 1);
        assert_eq!(names[p + s], "omega_log_cholesky_0_0");
        assert_eq!(names.last().unwrap(), "pi_log_cholesky_0_0");
        assert_eq!(
            occasion_theta_coordinates(&model).unwrap().len(),
            names.len()
        );
        // No period block: no rho names at all.
        assert!(names.iter().all(|name| !name.starts_with("rho_")));
        // An eta-only plan has no Pi or Rho names at all.
        let eta_only = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        assert!(theta_parameter_names(&eta_only)
            .iter()
            .all(|name| !name.starts_with("pi_") && !name.starts_with("rho_")));
        // A period-block plan appends rho_log_cholesky after pi_log_cholesky.
        let (period_model, _) = period_fixture();
        let period_names = theta_parameter_names(&period_model);
        assert_eq!(period_names.len(), names.len() + 1);
        assert_eq!(period_names.last().unwrap(), "rho_log_cholesky_0_0");
        assert_eq!(
            occasion_theta_coordinates(&period_model).unwrap().len(),
            period_names.len()
        );
    }

    /// The closure's objective is the evaluator's, and its full gradient (exact conditional term
    /// plus the finite-difference log-determinant candidate) matches an independent central
    /// difference of the population objective itself along every theta coordinate, including the
    /// Pi block.
    #[test]
    fn gradient_matches_finite_differences_of_the_population_objective() {
        let (model, population) = fixture();
        let policy = policy();
        let closure = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &policy,
            &OccasionClosureSettings::default(),
            None,
        )
        .unwrap();
        assert!(closure.unconverged_subjects.is_empty());
        let objective = population_objective(&model, &population);
        assert!(
            (closure.objective.unwrap() - objective).abs() < 1e-9,
            "{:?} vs {objective}",
            closure.objective
        );
        let theta = occasion_theta_coordinates(&model).unwrap();
        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let fd = (population_objective(
                &occasion_model_at_theta(&model, &plus).unwrap(),
                &population,
            ) - population_objective(
                &occasion_model_at_theta(&model, &minus).unwrap(),
                &population,
            )) / (2.0 * step);
            let exact = closure.gradient.gradient.values[c];
            assert!(
                (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                "{}: {exact} vs fd {fd}",
                closure.gradient.gradient.parameters[c]
            );
        }
        // The log-determinant candidate contributes something non-trivial on at least one
        // coordinate, or the test would pass with the term silently dropped.
        assert!(closure
            .subjects
            .iter()
            .any(|s| s.logdet_gradient.iter().any(|g| g.abs() > 1e-4)));
    }

    /// `fixture()`'s model with `SIGMA_ADD` bound to the occasion-level `KAPPA_CL` (issue #81 axis
    /// 3 phase 8c): confirms `population_occasion_laplace_nll_closure`'s default
    /// log-determinant candidates need no code changes of their own to support an
    /// Occasion-level residual-effect binding, since it routes entirely through phase 8b's two
    /// extended carriers — mirroring phase 4a's identical finding for the eta-only closure.
    fn residual_bound_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let (base_model, population) = fixture();
        let mut value = serde_json::to_value(&base_model.model).unwrap();
        value["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_ADD", "scale": "SIGMA_ADD", "effect": "KAPPA_CL"
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let plan = model.compile().unwrap();
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Occasion
        );
        (plan, population)
    }

    #[test]
    fn gradient_matches_finite_differences_of_the_population_objective_with_a_residual_effect_binding(
    ) {
        let (model, population) = residual_bound_fixture();
        let policy = policy();
        let closure = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &policy,
            &OccasionClosureSettings::default(),
            None,
        )
        .unwrap();
        assert!(closure.unconverged_subjects.is_empty());
        let objective = population_objective(&model, &population);
        assert!(
            (closure.objective.unwrap() - objective).abs() < 1e-9,
            "{:?} vs {objective}",
            closure.objective
        );
        let theta = occasion_theta_coordinates(&model).unwrap();
        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let fd = (population_objective(
                &occasion_model_at_theta(&model, &plus).unwrap(),
                &population,
            ) - population_objective(
                &occasion_model_at_theta(&model, &minus).unwrap(),
                &population,
            )) / (2.0 * step);
            let exact = closure.gradient.gradient.values[c];
            assert!(
                (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                "{}: {exact} vs fd {fd}",
                closure.gradient.gradient.parameters[c]
            );
        }
    }

    /// The `OccasionBlockDirectionalContraction` logdet candidate is not extended for a residual-
    /// effect binding (issue #81 axis 3 phase 8c) and must reject the combination explicitly.
    #[test]
    fn occasion_block_directional_contraction_rejects_a_residual_effect_binding() {
        let (model, population) = residual_bound_fixture();
        let policy = policy();
        let settings = OccasionClosureSettings {
            logdet_gradient: LogdetGradientCandidate::OccasionBlockDirectionalContraction {
                fallback_step: 1e-4,
            },
        };
        let error =
            population_occasion_laplace_nll_closure(&model, &population, &policy, &settings, None)
                .unwrap_err();
        assert!(
            matches!(&error, MantraError::Unsupported(m) if m.contains("issue #81")),
            "{error}"
        );
    }

    /// The conditional-term Hessian (implicit function theorem) is the derivative of the exact
    /// conditional-term gradient (envelope theorem): checked by central differences of the
    /// `Excluded`-candidate closure, whose gradient is exactly that term.
    #[test]
    fn conditional_hessian_matches_finite_differences_of_the_conditional_gradient() {
        let (model, population) = fixture();
        let policy = policy();
        let settings = OccasionClosureSettings {
            logdet_gradient: LogdetGradientCandidate::Excluded,
        };
        let closure =
            population_occasion_laplace_nll_closure(&model, &population, &policy, &settings, None)
                .unwrap();
        assert!(closure
            .subjects
            .iter()
            .all(|s| s.logdet_gradient.iter().all(|g| *g == 0.0)));
        let theta = occasion_theta_coordinates(&model).unwrap();
        let hessian = &closure.conditional_hessian.information.values;
        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let gradient_at = |point: &[f64]| {
                population_occasion_laplace_nll_closure(
                    &occasion_model_at_theta(&model, point).unwrap(),
                    &population,
                    &policy,
                    &settings,
                    None,
                )
                .unwrap()
                .gradient
                .gradient
                .values
            };
            let (g_plus, g_minus) = (gradient_at(&plus), gradient_at(&minus));
            for e in 0..theta.len() {
                let fd = (g_plus[e] - g_minus[e]) / (2.0 * step);
                assert!(
                    (hessian[c][e] - fd).abs() < 1e-3 * hessian[c][e].abs().max(1.0),
                    "hessian[{c}][{e}] {} vs fd {fd}",
                    hessian[c][e]
                );
            }
        }
        assert_eq!(
            closure.conditional_hessian.information.kind,
            InformationKind::PopulationConditionalNllObservedHessian
        );
        assert!(closure
            .conditional_hessian
            .information
            .random_effect_treatment
            .contains("EXCLUDED"));
    }

    #[test]
    fn closure_is_bitwise_identical_across_thread_counts_and_warm_starts_reproduce_it() {
        let (model, population) = fixture();
        let settings = OccasionClosureSettings::default();
        let one = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(1),
                ..policy()
            },
            &settings,
            None,
        )
        .unwrap();
        let three = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(3),
                ..policy()
            },
            &settings,
            None,
        )
        .unwrap();
        assert_eq!(
            one.objective.unwrap().to_bits(),
            three.objective.unwrap().to_bits()
        );
        assert_eq!(one.gradient.gradient.values, three.gradient.gradient.values);
        assert_eq!(
            one.conditional_hessian.information.values,
            three.conditional_hessian.information.values
        );

        let mut cache = OccasionSubjectModeCache::new();
        one.record_modes(&mut cache);
        assert_eq!(cache.len(), population.subjects.len());
        let warm = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &policy(),
            &settings,
            Some(&cache),
        )
        .unwrap();
        for subject in &warm.subjects {
            assert_eq!(subject.iterations, 1, "{}", subject.subject.0);
        }
        assert!((warm.objective.unwrap() - one.objective.unwrap()).abs() < 1e-9);
        for (a, b) in warm
            .gradient
            .gradient
            .values
            .iter()
            .zip(&one.gradient.gradient.values)
        {
            assert!((a - b).abs() < 1e-6 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    /// Issue #81 Stage 2a phase 4: the closure's gradient over the full theta (now including the
    /// `rho_log_cholesky` block) matches a central finite difference of the closure's own
    /// objective at every coordinate, on a genuinely-wired period-block model — the positive-path
    /// replacement for the rejection this test used to lock in. This checks self-consistency
    /// (gradient vs. FD of the same closure), the same pattern
    /// `conditional_hessian_matches_finite_differences_of_the_conditional_gradient` already uses
    /// for the Hessian; a cross-check against an independently-evaluated population objective
    /// (`evaluate_population_occasion_aware`, `fixture()`'s own
    /// `gradient_matches_finite_differences_of_the_population_objective` test) becomes available
    /// once phase 4-vi lifts that evaluator's own period-block rejection.
    #[test]
    fn gradient_matches_finite_differences_of_the_population_objective_with_a_period_block() {
        let (model, population) = period_fixture();
        let policy = policy();
        let settings = OccasionClosureSettings::default();
        let closure =
            population_occasion_laplace_nll_closure(&model, &population, &policy, &settings, None)
                .unwrap();
        assert!(closure.unconverged_subjects.is_empty());
        assert!(closure
            .gradient
            .gradient
            .parameters
            .iter()
            .any(|name| name.starts_with("rho_log_cholesky")));
        let theta = occasion_theta_coordinates(&model).unwrap();
        let objective_at = |point: &[f64]| -> f64 {
            population_occasion_laplace_nll_closure(
                &occasion_model_at_theta(&model, point).unwrap(),
                &population,
                &policy,
                &settings,
                None,
            )
            .unwrap()
            .objective
            .unwrap()
        };
        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
            let exact = closure.gradient.gradient.values[c];
            assert!(
                (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                "{}: {exact} vs fd {fd}",
                closure.gradient.gradient.parameters[c]
            );
        }
    }

    /// `period_fixture()` with two effects on each of the occasion and period levels, both reaching
    /// `CL_i` and `V_i`, and a covariance between them to hold (issue #325).
    fn two_effect_period_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let (base, population) = period_fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        let blocks = value["random_effects"].as_array_mut().unwrap();
        for block in blocks.iter_mut() {
            match block["id"].as_str().unwrap() {
                "IOV" => {
                    block["effects"] = serde_json::json!(["KAPPA_CL", "KAPPA_V"]);
                    block["covariance"] = serde_json::json!([[0.04, 0.012], [0.012, 0.03]]);
                }
                "IOP" => {
                    block["effects"] = serde_json::json!(["KAPPA_PERIOD", "KAPPA_PERIOD_V"]);
                    block["covariance"] = serde_json::json!([[0.05, 0.01], [0.01, 0.04]]);
                }
                _ => {}
            }
        }
        let v_inner = value["individual_parameters"][1]["expression"]["args"][1]["arg"].clone();
        value["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "add", "args": [
                    v_inner,
                    {"op": "random_effect", "id": "KAPPA_V"},
                    {"op": "random_effect", "id": "KAPPA_PERIOD_V"}]}}]
        });
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        (model.compile().unwrap(), population)
    }

    /// Issue #325: the closure's gradient over the free theta of a plan holding one interior Pi
    /// cell, one Rho cell or a Pi correlation, against central differences of the closure's own
    /// objective. The cell's factor entry is a function of the chart's other coordinates, and the
    /// occasion and period priors are chained through that dependence.
    #[test]
    fn gradient_matches_finite_differences_with_a_pi_or_rho_cell_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = two_effect_period_fixture();
        let cases = [
            (
                "a Pi cell",
                HeldTarget::CovarianceCell {
                    block: id("IOV"),
                    effects: [id("KAPPA_CL"), id("KAPPA_V")],
                },
            ),
            (
                "a Rho cell",
                HeldTarget::CovarianceCell {
                    block: id("IOP"),
                    effects: [id("KAPPA_PERIOD"), id("KAPPA_PERIOD_V")],
                },
            ),
            (
                "a Pi correlation",
                HeldTarget::CorrelationCell {
                    block: id("IOV"),
                    effects: [id("KAPPA_CL"), id("KAPPA_V")],
                },
            ),
        ];
        let free_dimension = occasion_theta_coordinates(&base).unwrap().len();
        for (label, target) in cases {
            let request = HeldParameterRequest::new(vec![target]);
            let model = base
                .with_held_parameters(&resolve_held_parameters(&base.model, &request).unwrap())
                .unwrap();
            let policy = policy();
            let settings = OccasionClosureSettings::default();
            let closure = population_occasion_laplace_nll_closure(
                &model,
                &population,
                &policy,
                &settings,
                None,
            )
            .unwrap();
            let theta = occasion_theta_coordinates(&model).unwrap();
            // Only the cell's own coordinate is gone.
            assert_eq!(theta.len(), free_dimension - 1, "{label}");
            assert_eq!(
                closure.gradient.gradient.values.len(),
                theta.len(),
                "{label}"
            );
            let objective_at = |point: &[f64]| -> f64 {
                population_occasion_laplace_nll_closure(
                    &occasion_model_at_theta(&model, point).unwrap(),
                    &population,
                    &policy,
                    &settings,
                    None,
                )
                .unwrap_or_else(|error| panic!("{label}: {error}"))
                .objective
                .unwrap()
            };
            let step = 1e-4;
            for c in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[c] += step;
                minus[c] -= step;
                let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
                let exact = closure.gradient.gradient.values[c];
                assert!(
                    (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                    "{label}: {}: {exact} vs fd {fd}",
                    closure.gradient.gradient.parameters[c]
                );
            }
        }
    }

    fn logdet_gradients(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
        eta_tolerance: f64,
        candidate: LogdetGradientCandidate,
    ) -> Vec<Vec<f64>> {
        let policy = RuntimePolicy {
            eta_tolerance,
            ..policy()
        };
        population_occasion_laplace_nll_closure(
            model,
            population,
            &policy,
            &OccasionClosureSettings {
                logdet_gradient: candidate,
            },
            None,
        )
        .unwrap()
        .subjects
        .into_iter()
        .map(|subject| subject.logdet_gradient)
        .collect()
    }

    fn max_gap(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0.0, f64::max)
    }

    /// Issue #257: the re-solved-mode finite difference divides the conditional-mode error by the
    /// step, the linearized-mode difference does not. At a loose mode tolerance (1e-4) the linearized
    /// candidate still reproduces the tight-tolerance re-solved reference, and its own gradient
    /// barely moves when the tolerance is tightened -- where the re-solved candidate's does.
    fn assert_linearized_mode_logdet_gradient_is_tolerance_insensitive(
        model: &ExecutableModelPlan,
        population: &SegmentedPopulation,
    ) {
        let resolve = LogdetGradientCandidate::CentralFiniteDifference { step: 1e-4 };
        let linearized =
            LogdetGradientCandidate::LinearizedModeCentralFiniteDifference { step: 1e-4 };
        let loose = 1e-4;
        let reference = logdet_gradients(model, population, 1e-13, resolve);
        let resolve_loose = logdet_gradients(model, population, loose, resolve);
        let linearized_loose = logdet_gradients(model, population, loose, linearized);
        let linearized_tight = logdet_gradients(model, population, 1e-13, linearized);
        let resolve_noise = max_gap(&resolve_loose, &reference);
        let linearized_error = max_gap(&linearized_loose, &reference);
        let linearized_drift = max_gap(&linearized_loose, &linearized_tight);
        eprintln!(
            "resolve noise {resolve_noise:e}, linearized error {linearized_error:e}, linearized drift {linearized_drift:e}"
        );
        assert!(
            linearized_error < 1e-4,
            "linearized candidate at a loose tolerance is {linearized_error:e} from the tight reference"
        );
        assert!(
            linearized_drift < 1e-4,
            "linearized candidate moved {linearized_drift:e} with the mode tolerance"
        );
        // The control: the defect this candidate removes must be visible on the same data, or the
        // assertions above would pass for any gradient.
        assert!(
            resolve_noise > 100.0 * linearized_error,
            "re-solved noise {resolve_noise:e} is not separated from linearized error {linearized_error:e}"
        );
    }

    #[test]
    fn linearized_mode_logdet_gradient_is_insensitive_to_the_mode_tolerance() {
        let (model, population) = fixture();
        assert_linearized_mode_logdet_gradient_is_tolerance_insensitive(&model, &population);
    }

    #[test]
    fn linearized_mode_logdet_gradient_is_insensitive_to_the_mode_tolerance_with_a_period_block() {
        let (model, population) = period_fixture();
        assert_linearized_mode_logdet_gradient_is_tolerance_insensitive(&model, &population);
    }

    /// Issue #81 Stage 2a phase 4: `OccasionBlockDirectionalContraction` has no period-tier
    /// awareness (unlike the default `CentralFiniteDifference`) and rejects a period-block model
    /// explicitly rather than silently dropping the period effect's contribution.
    #[test]
    fn occasion_block_directional_contraction_rejects_a_period_block_model() {
        let (model, population) = period_fixture();
        let settings = OccasionClosureSettings {
            logdet_gradient: LogdetGradientCandidate::OccasionBlockDirectionalContraction {
                fallback_step: 1e-4,
            },
        };
        let error = population_occasion_laplace_nll_closure(
            &model,
            &population,
            &policy(),
            &settings,
            None,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("period-level random-effect block"),
            "{error}"
        );
    }

    /// Issue #229: `population_occasion_laplace_nll_closure_batched` dispatches several
    /// populations' subject evaluations in one rayon call instead of one call per population.
    /// Locks in the property the fix depends on: the batched call over N populations reproduces
    /// exactly what calling the single-population function N times, in order, gives -- at
    /// `num_threads: None`, `Some(1)`, and `Some(4)`.
    #[test]
    fn batched_matches_sequential_calls_across_thread_counts() {
        let (model, population) = fixture();
        let settings = OccasionClosureSettings::default();
        let populations = vec![population.clone(), population.clone(), population];

        for num_threads in [None, Some(1), Some(4)] {
            let policy = RuntimePolicy {
                num_threads,
                ..policy()
            };
            let sequential: Vec<f64> = populations
                .iter()
                .map(|population| {
                    population_occasion_laplace_nll_closure(
                        &model, population, &policy, &settings, None,
                    )
                    .unwrap()
                    .gradient
                    .gradient
                    .values
                })
                .collect::<Vec<_>>()
                .concat();
            let batched: Vec<f64> = population_occasion_laplace_nll_closure_batched(
                &model,
                &populations,
                &policy,
                &settings,
                None,
            )
            .unwrap()
            .into_iter()
            .flat_map(|result| result.unwrap().gradient.gradient.values)
            .collect();
            assert_eq!(sequential, batched, "num_threads = {num_threads:?}");
        }
    }
}
