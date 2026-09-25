//! Expected-information blocks for occasion-aware (IOV) models (issue #52 Stage 4, Gate B): a
//! `Pi` (occasion-level covariance) block that has no eta-only analogue, plus occasion-aware
//! versions of the fixed/Omega/residual blocks the eta-only path already has under
//! [`crate::expected_fim_eta_zero`]/[`crate::expected_information_omega_log_cholesky_cached`]/
//! [`crate::expected_information_residual_log_positive_cached`]. Those functions call
//! `simulate_subject_with_sensitivities`, which reads each subject's raw event stream directly
//! and cannot see an occasion schedule — occasion-tagged dose/trigger events are only ever
//! lowered inside `mantra_engine::occasion_execution` — so they cannot be reused unchanged for a
//! model with an occasion-level random-effect block; this module is a new, occasion-aware sibling
//! to that whole block, not an extension of it.
//!
//! **Nesting, not independence.** `Pi`'s random effect is nested within `Omega`'s: records inside
//! one occasion share both `eta` and that occasion's own `kappa_g`; records in a different
//! occasion of the same subject share only `eta`. One linearization
//! ([`subject_linearization_at_occasion_conditional_mode`]) at each subject's own joint `(eta,
//! kappa)` conditional mode gives the *full* latent-width Jacobian `J = d(predictions)/d([eta;
//! kappa_0; ...; kappa_{K-1}])`, with carry-over cross-sensitivities (a later occasion's records
//! depending on an earlier occasion's `kappa` through carried-over state) included automatically
//! — the occasion-aware second-order pass embeds every group's local dual into the shared
//! full-width dual from the start (`occasion_execution`'s own module doc), so no group-by-group
//! reassembly is needed here. The marginal covariance is then `V = J * Sigma_latent * J^T + R`,
//! `Sigma_latent = blockdiag(Omega, Pi, Pi, ..., Pi)` (`K` copies of the *same* `Pi`, one per
//! occasion group) — `dV/dpi_e` sums `Pi`'s own sandwich over every group's kappa columns of `J`,
//! and `dV/domega_e` is the ordinary single-block Omega derivative over `J`'s eta columns. This
//! strictly generalizes the eta-only Omega block (recovers it exactly at `K = 0`).
//!
//! **The Omega x Pi cross-information block.** Unlike Omega-vs-residual (`R` only ever enters `V`
//! diagonally, and `variance_component_information_contribution`'s own sandwich construction is
//! agnostic to why any given cross term is small or large — it is not asserted zero by
//! construction here either), Omega and Pi both enter `V` additively through the *same* kind of
//! quadratic-form sandwich, so their cross-information `0.5 tr(V^-1 dV/domega V^-1 dV/dpi)` is not
//! presumed zero. [`occasion_expected_information_blocks_cached`] computes every pairwise cross
//! block in the same pass as the diagonal blocks (one combined `variance_component_information_
//! contribution` call over `[omega; pi; residual]` derivatives), so the cross terms are always
//! available to a caller that wants them; `crate::occasion_fit`'s own metric assembly stays
//! block-diagonal by construction (see its own doc comment for the measured justification).
//!
//! **The fixed block's evaluation point.** Mirrors `expected_fim_eta_zero`: a population-typical,
//! subject-independent point (`latent = 0`, i.e. `eta = 0` and every `kappa_g = 0`) rather than
//! each subject's own conditional mode — the same reasoning `expected_fim_eta_zero`'s own doc
//! comment gives for the eta-only path, extended to include the occasion-level latent block.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::occasion_execution::{
    evaluate_subject_occasion_aware_laplace_detailed,
    simulate_subject_occasion_aware_with_joint_sensitivities, JointOccasionSensitivity,
};
use mantra_engine::occasion_population::OccasionSubjectModeCache;
use mantra_engine::occasions::{build_subject_schedule, SubjectOccasionSchedule};
use mantra_engine::PredictionRecordState;
use mantra_manifolds::SpdPoint;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, ObservedLag, Result, SemanticId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::{add_matrix, fisher_weight, variance_component_information_contribution, zero_matrix};

/// Issue #81 Stage 2a phase 4 (not yet landed) generalizes this module's declared `Sigma_latent =
/// blockdiag(Omega, Pi, ..., Pi)` structure to a third, period-level `Rho` tier; until then, a
/// period-block model reaching an expected-information entry point here is an explicit error, not
/// a Pi-only approximation that silently drops the period-level random effect (`AGENTS.md`: never
/// call a quantity "the FIM" when its random-effect treatment is not declared).
fn reject_period_block(model: &ExecutableModelPlan, context: &str) -> Result<()> {
    if model.period_block.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{context} does not yet extend the declared occasion-level Sigma_latent = \
blockdiag(Omega, Pi, ..., Pi) structure to a period-level Rho block (issue #81 Stage 2a phase 4); \
occasion-aware expected information for a model with a period-level random-effect block is not \
yet supported"
        )));
    }
    Ok(())
}

/// One subject's occasion-aware linearization at its joint `(eta, kappa)` conditional mode: the
/// occasion-aware analogue of `crate::SubjectLinearization` (private to `lib.rs`), widened to the
/// full latent vector.
struct OccasionSubjectLinearization {
    included_predictions: Vec<f64>,
    /// Endpoint index of each included record (issue #46).
    included_endpoints: Vec<usize>,
    /// Each included record's observed lag (issue #82, stage 6).
    included_lags: Vec<Option<ObservedLag>>,
    /// Each included record's declared summary statistics (issue #206).
    included_summaries: Vec<Option<BTreeMap<SemanticId, f64>>>,
    /// `records x (q + r*K)`, `[eta; kappa_group_0; ...]` order.
    latent_jacobian: Vec<Vec<f64>>,
    /// `V = J * Sigma_latent * J^T + R`.
    covariance: Vec<Vec<f64>>,
    group_count: usize,
}

#[allow(clippy::needless_range_loop)]
fn occasion_linearization_from_sensitivities(
    model: &ExecutableModelPlan,
    sensitivities: &[JointOccasionSensitivity],
    group_count: usize,
) -> Result<OccasionSubjectLinearization> {
    model.require_expected_information("the occasion-level linearization")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let included: Vec<&JointOccasionSensitivity> = sensitivities
        .iter()
        .filter(|s| {
            matches!(
                s.prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            )
        })
        .collect();
    let included_predictions: Vec<f64> = included.iter().map(|s| s.prediction.prediction).collect();
    let included_endpoints: Vec<usize> = included.iter().map(|s| s.prediction.endpoint).collect();
    let included_lags: Vec<Option<ObservedLag>> =
        included.iter().map(|s| s.prediction.lag).collect();
    let included_summaries: Vec<Option<BTreeMap<SemanticId, f64>>> = included
        .iter()
        .map(|s| s.prediction.summary.clone())
        .collect();
    let latent_jacobian: Vec<Vec<f64>> =
        included.iter().map(|s| s.latent_gradient.clone()).collect();
    let pi = model.occasion_block.as_ref().map(|block| &block.pi);
    let m = included.len();
    let mut covariance = vec![vec![0.0; m]; m];
    for row in 0..m {
        for col in 0..m {
            let mut value = 0.0;
            for k in 0..q {
                for l in 0..q {
                    value += latent_jacobian[row][k] * model.omega[k][l] * latent_jacobian[col][l];
                }
            }
            if let Some(pi) = pi {
                for g in 0..group_count {
                    let base = q + g * r;
                    for k in 0..r {
                        for l in 0..r {
                            value += latent_jacobian[row][base + k]
                                * pi[k][l]
                                * latent_jacobian[col][base + l];
                        }
                    }
                }
            }
            if row == col {
                value += 1.0
                    / fisher_weight(
                        model.endpoint_residual(included_endpoints[row]),
                        included_predictions[row],
                        included_lags[row],
                        included_summaries[row].as_ref(),
                    );
            }
            covariance[row][col] = value;
        }
    }
    Ok(OccasionSubjectLinearization {
        included_predictions,
        included_endpoints,
        included_lags,
        included_summaries,
        latent_jacobian,
        covariance,
        group_count,
    })
}

/// `subject_linearization`, at the subject's own joint `(eta, kappa)` conditional mode, widened to
/// the occasion-aware latent vector.
fn subject_linearization_at_occasion_conditional_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionSubjectLinearization> {
    let seed = cache.and_then(|c| c.seed_for(&subject.subject));
    let detailed = evaluate_subject_occasion_aware_laplace_detailed(
        model,
        subject,
        schedule,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities(
        model,
        subject,
        schedule,
        &detailed.result.mode,
        policy.generic_ode_solver,
    )?;
    occasion_linearization_from_sensitivities(model, &sensitivities, schedule.group_count())
}

fn sub_matrix(
    values: &[Vec<f64>],
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
) -> Vec<Vec<f64>> {
    (row_start..row_end)
        .map(|row| (col_start..col_end).map(|col| values[row][col]).collect())
        .collect()
}

/// Adds one subject's Gauss-Newton contraction `sum weight * d(prediction)/d(fixed_a) *
/// d(prediction)/d(fixed_b)` over its observed/censored records into `values`.
#[allow(clippy::needless_range_loop)]
fn accumulate_fixed_information(
    model: &ExecutableModelPlan,
    sensitivities: &[JointOccasionSensitivity],
    values: &mut [Vec<f64>],
) {
    let p = model.fixed_parameter_ids.len();
    for sensitivity in sensitivities {
        if !matches!(
            sensitivity.prediction.record_state,
            PredictionRecordState::Observed
                | PredictionRecordState::Censored
                | PredictionRecordState::Aggregate
        ) {
            continue;
        }
        let weight = fisher_weight(
            model.endpoint_residual(sensitivity.prediction.endpoint),
            sensitivity.prediction.prediction,
            sensitivity.prediction.lag,
            sensitivity.prediction.summary.as_ref(),
        );
        for a in 0..p {
            for b in 0..p {
                values[a][b] +=
                    weight * sensitivity.fixed_log_gradient[a] * sensitivity.fixed_log_gradient[b];
            }
        }
    }
}

/// The fixed-effect block at `latent = 0` (see the module doc): the standard Gauss-Newton
/// contraction `sum weight * d(prediction)/d(fixed_a) * d(prediction)/d(fixed_b)`, the occasion-
/// aware analogue of `weighted_jacobian_decomposition`'s own accumulation for
/// `expected_fim_eta_zero`.
fn occasion_fixed_information_at_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<Vec<Vec<f64>>> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "occasion_fixed_information_at_zero needs an occasion-level random-effect block".into(),
        )
    })?;
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let mut values = vec![vec![0.0; p]; p];
    for subject in &population.subjects {
        let schedule = build_subject_schedule(&block.rule, subject)?;
        let latent_zero = vec![0.0; q + r * schedule.group_count()];
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities(
            model,
            subject,
            &schedule,
            &latent_zero,
            RuntimePolicy::default().generic_ode_solver,
        )?;
        accumulate_fixed_information(model, &sensitivities, &mut values);
    }
    Ok(values)
}

/// The fixed-effect Gauss-Newton block at each subject's own joint `(eta, kappa)` conditional mode
/// instead of `latent = 0` (issue #191): the occasion-aware analogue of
/// `crate::conditional_gauss_newton_at_modes_decomposition`, and the fallback
/// `FitConfig::fixed_effect_metric = Auto` (issue #190) switches to when
/// [`occasion_expected_information_blocks_cached`]'s `latent = 0` block is numerically
/// rank-deficient. `latent = 0` is structurally blind to a fixed parameter acting only through a
/// random-effect distribution — a `random_effect_transforms` shape parameter on a kappa has an
/// exactly-zero row there for every transform with `T(0) = 0`, and one exactly collinear with the
/// typical value for `shash` — whereas at a conditional mode `d(prediction)/d(shape)` is nonzero
/// because `T(z_hat) != z_hat`.
///
/// Each subject's mode is re-solved (warm-started from `cache`), exactly as the Omega/Pi blocks of
/// [`occasion_expected_information_blocks_cached`] already do; it is a Gauss-Newton curvature that
/// ignores the mode's implicit dependence on the fixed parameters and the Laplace log-determinant.
pub fn occasion_fixed_information_at_conditional_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<Vec<Vec<f64>>> {
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "occasion_fixed_information_at_conditional_modes needs an occasion-level \
             random-effect block"
                .into(),
        )
    })?;
    reject_period_block(model, "occasion_fixed_information_at_conditional_modes")?;
    let p = model.fixed_parameter_ids.len();
    let mut values = vec![vec![0.0; p]; p];
    for subject in &population.subjects {
        let schedule = build_subject_schedule(&block.rule, subject)?;
        let seed = cache.and_then(|c| c.seed_for(&subject.subject));
        let detailed = evaluate_subject_occasion_aware_laplace_detailed(
            model,
            subject,
            &schedule,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            policy.generic_ode_solver,
            seed,
        )?;
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities(
            model,
            subject,
            &schedule,
            &detailed.result.mode,
            policy.generic_ode_solver,
        )?;
        accumulate_fixed_information(model, &sensitivities, &mut values);
    }
    Ok(values)
}

/// Every expected-information block an occasion-aware fitter's metric needs, plus every pairwise
/// cross block between the sandwich-derived ones (Omega, Pi, residual) — see the module doc for
/// why the Omega x Pi cross term is not presumed zero and is always computed rather than
/// approximated away silently.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccasionExpectedInformationBlocks {
    pub fixed: Vec<Vec<f64>>,
    pub omega: Vec<Vec<f64>>,
    pub pi: Vec<Vec<f64>>,
    pub residual: Vec<Vec<f64>>,
    pub omega_pi_cross: Vec<Vec<f64>>,
    pub omega_residual_cross: Vec<Vec<f64>>,
    pub pi_residual_cross: Vec<Vec<f64>>,
    /// The largest Cholesky damping any subject's linearized covariance needed (`0.0` when every
    /// subject's `V` was exactly positive definite).
    pub regularization: f64,
}

/// Computes every block in [`OccasionExpectedInformationBlocks`], warm-starting each subject's
/// joint `(eta, kappa)` mode search from `cache` when given. `step` is the finite-difference step
/// the residual-error block's derivative uses (mirrors
/// `expected_information_residual_log_positive_cached`'s own `step` parameter).
#[allow(clippy::needless_range_loop)]
pub fn occasion_expected_information_blocks_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
    cache: Option<&OccasionSubjectModeCache>,
) -> Result<OccasionExpectedInformationBlocks> {
    model.require_expected_information("occasion expected information")?;
    let block = model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "occasion_expected_information_blocks_cached needs an occasion-level random-effect \
             block"
                .into(),
        )
    })?;
    reject_period_block(model, "occasion_expected_information_blocks_cached")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    // Issues #98/#186: as in `expected_information_omega_log_cholesky_decomposition_cached`, the
    // Omega chart is built on the free (non-replica) sub-matrix so a "same"-tied coordinate never
    // gets its own free information coordinate; each free-dimension derivative slice is expanded
    // back to the full q×q shape before entering the sandwich formula below.
    let free_q = model.omega_free_dimension();
    let m_omega = model.omega_coordinate_dimension();
    let m_pi = r * (r + 1) / 2;
    let residual_coordinates = model.residual_log_coordinates();
    let residual_dim = residual_coordinates.len();
    let dimension = m_omega + m_pi + residual_dim;

    let omega_point = SpdPoint::new(model.free_omega_matrix())?;
    let (_, omega_natural_jacobian) =
        omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
    let mut omega_derivatives_natural = Vec::with_capacity(m_omega);
    for a in 0..m_omega {
        let mut derivative = vec![vec![0.0; free_q]; free_q];
        let mut row = 0;
        for i in 0..free_q {
            for j in 0..=i {
                derivative[i][j] = omega_natural_jacobian[row][a];
                derivative[j][i] = omega_natural_jacobian[row][a];
                row += 1;
            }
        }
        omega_derivatives_natural.push(model.expand_omega_derivative_like(&derivative));
    }

    let pi_point = SpdPoint::new(block.pi.clone())?;
    let (_, pi_natural_jacobian) = pi_point.natural_lower_triangle_and_coordinate_jacobian()?;
    let mut pi_derivatives_natural = Vec::with_capacity(m_pi);
    for a in 0..m_pi {
        let mut derivative = vec![vec![0.0; r]; r];
        let mut row = 0;
        for i in 0..r {
            for j in 0..=i {
                derivative[i][j] = pi_natural_jacobian[row][a];
                derivative[j][i] = pi_natural_jacobian[row][a];
                row += 1;
            }
        }
        pi_derivatives_natural.push(derivative);
    }

    let mut values = zero_matrix(dimension);
    let mut regularization = 0.0_f64;
    for subject in &population.subjects {
        let schedule = build_subject_schedule(&block.rule, subject)?;
        let linearization = subject_linearization_at_occasion_conditional_mode(
            model, subject, &schedule, policy, cache,
        )?;
        let group_count = linearization.group_count;
        let m = linearization.included_predictions.len();
        let mut derivatives = Vec::with_capacity(dimension);
        for domega in &omega_derivatives_natural {
            let mut derivative = vec![vec![0.0; m]; m];
            for row in 0..m {
                for col in 0..m {
                    let mut value = 0.0;
                    for k in 0..q {
                        for l in 0..q {
                            value += linearization.latent_jacobian[row][k]
                                * domega[k][l]
                                * linearization.latent_jacobian[col][l];
                        }
                    }
                    derivative[row][col] = value;
                }
            }
            derivatives.push(derivative);
        }
        for dpi in &pi_derivatives_natural {
            let mut derivative = vec![vec![0.0; m]; m];
            for row in 0..m {
                for col in 0..m {
                    let mut value = 0.0;
                    for g in 0..group_count {
                        let base = q + g * r;
                        for k in 0..r {
                            for l in 0..r {
                                value += linearization.latent_jacobian[row][base + k]
                                    * dpi[k][l]
                                    * linearization.latent_jacobian[col][base + l];
                            }
                        }
                    }
                    derivative[row][col] = value;
                }
            }
            derivatives.push(derivative);
        }
        for b in 0..residual_dim {
            let mut plus = residual_coordinates.clone();
            let mut minus = residual_coordinates.clone();
            plus[b] += step;
            minus[b] -= step;
            let model_plus = model.with_residual_log_coordinates(&plus)?;
            let model_minus = model.with_residual_log_coordinates(&minus)?;
            let mut derivative = vec![vec![0.0; m]; m];
            for (row, &prediction) in linearization.included_predictions.iter().enumerate() {
                let endpoint = linearization.included_endpoints[row];
                let lag = linearization.included_lags[row];
                let summary = linearization.included_summaries[row].as_ref();
                let r_plus = 1.0
                    / fisher_weight(
                        model_plus.endpoint_residual(endpoint),
                        prediction,
                        lag,
                        summary,
                    );
                let r_minus = 1.0
                    / fisher_weight(
                        model_minus.endpoint_residual(endpoint),
                        prediction,
                        lag,
                        summary,
                    );
                derivative[row][row] = (r_plus - r_minus) / (2.0 * step);
            }
            derivatives.push(derivative);
        }
        let (subject_values, damping) =
            variance_component_information_contribution(&linearization.covariance, &derivatives)?;
        add_matrix(&mut values, &subject_values);
        regularization = regularization.max(damping);
    }

    let fixed = occasion_fixed_information_at_zero(model, population)?;
    let omega = sub_matrix(&values, 0, m_omega, 0, m_omega);
    let pi = sub_matrix(&values, m_omega, m_omega + m_pi, m_omega, m_omega + m_pi);
    let residual = sub_matrix(
        &values,
        m_omega + m_pi,
        dimension,
        m_omega + m_pi,
        dimension,
    );
    let omega_pi_cross = sub_matrix(&values, 0, m_omega, m_omega, m_omega + m_pi);
    let omega_residual_cross = sub_matrix(&values, 0, m_omega, m_omega + m_pi, dimension);
    let pi_residual_cross = sub_matrix(&values, m_omega, m_omega + m_pi, m_omega + m_pi, dimension);

    Ok(OccasionExpectedInformationBlocks {
        fixed,
        omega,
        pi,
        residual,
        omega_pi_cross,
        omega_residual_cross,
        pi_residual_cross,
        regularization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        expected_fim_eta_zero, expected_information_omega_log_cholesky_cached,
        expected_information_residual_log_positive_cached,
    };
    use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
    use mantra_model::{load_model_package, GenericOdeSolverPolicy};
    use mantra_types::SubjectId;
    use serde_json::json;

    /// One-compartment IV bolus, `CL_i = CL exp(ETA_CL + KAPPA_CL)`, additive error — the smallest
    /// model with every occasion-aware population block (fixed, Omega, Pi, residual) live.
    /// Mirrors `mantra_fit::occasion_fit::tests::iov_plan`.
    fn iov_plan(
        cl: f64,
        v: f64,
        omega_variance: f64,
        pi_variance: f64,
        sigma_add: f64,
    ) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-information-test",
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

    /// `eta_only_plan`'s `CL_i` has no `KAPPA_CL` term at all — the direct eta-only sibling of
    /// `iov_plan`, same `CL`/`V`/`omega_variance`/`sigma_add`.
    fn eta_only_plan(cl: f64, v: f64, omega_variance: f64, sigma_add: f64) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "occasion-information-eta-only-test",
                "parameters": [
                    {"id": "CL", "value": cl, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": v, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": sigma_add, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[omega_variance]]}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}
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

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-9,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    /// `n` subjects, each with `occasions[i % occasions.len()]` IV occasions (a dose then three
    /// samples per occasion, 24h apart), a deterministic eta/kappa/noise pattern (no RNG) —
    /// mirrors `mantra_fit::occasion_fit::tests::synthetic_cohort`, generalized to a variable
    /// occasion count per subject.
    fn synthetic_cohort(
        truth: &ExecutableModelPlan,
        n: usize,
        occasions: &[usize],
    ) -> SegmentedPopulation {
        let etas = [
            -0.30, -0.15, -0.05, 0.05, 0.10, 0.20, 0.30, -0.20, 0.15, -0.10,
        ];
        let kappas = [
            0.10, -0.20, 0.05, -0.15, 0.25, -0.05, 0.20, -0.10, 0.15, -0.25,
        ];
        let noise = [-0.6, 0.3, 0.5, -0.3, 0.2, 0.1, -0.4, -0.2];
        let sigma = truth
            .residual_parameter_values()
            .into_iter()
            .find(|(id, _)| id == "SIGMA_ADD")
            .map(|(_, value)| value)
            .unwrap();
        let rule = &truth.occasion_block.as_ref().unwrap().rule;
        let mut records = Vec::new();
        let mut noise_index = 0;
        for i in 0..n {
            let subject = SubjectId(format!("subject-{i:02}"));
            let k = occasions[i % occasions.len()];
            let mut design: Vec<(f64, Option<f64>)> = Vec::new();
            for occasion in 0..k {
                let base = occasion as f64 * 24.0;
                design.push((base, Some(100.0)));
                design.push((base + 1.0, None));
                design.push((base + 3.0, None));
                design.push((base + 8.0, None));
            }
            let template: Vec<EventRecord> = design
                .iter()
                .enumerate()
                .map(|(row, &(time, amount))| EventRecord {
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: records.len() + row,
                    event: match amount {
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
            assert_eq!(schedule.group_count(), k);
            let mut latent = vec![etas[i % etas.len()]];
            for occasion in 0..k {
                latent.push(kappas[(i + occasion) % kappas.len()]);
            }
            let predictions = mantra_engine::occasion_execution::simulate_subject_occasion_aware(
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
                records.push(EventRecord {
                    endpoint: None,
                    event,
                    ..record
                });
            }
        }
        compile_events(&records).unwrap()
    }

    /// Independent-oracle check: as Pi's true variance shrinks toward zero, the occasion-aware
    /// fixed/Omega/residual blocks must converge to what the already-validated eta-only path
    /// (`expected_fim_eta_zero`/`expected_information_omega_log_cholesky_cached`/
    /// `expected_information_residual_log_positive_cached`) computes on the same cohort simulated
    /// from an eta-only model with the same CL/V/omega/sigma — catches an implementation that
    /// leaks Pi's own sandwich term into a block that should not depend on it.
    #[test]
    fn fixed_omega_residual_blocks_match_the_eta_only_oracle_when_pi_variance_is_negligible() {
        let occasion_truth = iov_plan(4.0, 20.0, 0.09, 1e-10, 0.2);
        let population = synthetic_cohort(&occasion_truth, 8, &[2]);
        let policy = policy();
        let blocks = occasion_expected_information_blocks_cached(
            &occasion_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();

        let eta_only_truth = eta_only_plan(4.0, 20.0, 0.09, 0.2);
        let oracle_fixed = expected_fim_eta_zero(
            &eta_only_truth,
            &population,
            1e-4,
            policy.generic_ode_solver,
        )
        .unwrap();
        let oracle_omega = expected_information_omega_log_cholesky_cached(
            &eta_only_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        let oracle_residual = expected_information_residual_log_positive_cached(
            &eta_only_truth,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();

        for (row, oracle_row) in blocks.fixed.iter().zip(&oracle_fixed.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-3 * oracle_value.abs().max(1.0),
                    "fixed block: {value} vs oracle {oracle_value}"
                );
            }
        }
        for (row, oracle_row) in blocks.omega.iter().zip(&oracle_omega.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-2 * oracle_value.abs().max(1.0),
                    "omega block: {value} vs oracle {oracle_value}"
                );
            }
        }
        for (row, oracle_row) in blocks.residual.iter().zip(&oracle_residual.values) {
            for (value, oracle_value) in row.iter().zip(oracle_row) {
                assert!(
                    (value - oracle_value).abs() < 1e-2 * oracle_value.abs().max(1.0),
                    "residual block: {value} vs oracle {oracle_value}"
                );
            }
        }
    }

    /// Holding subject count fixed, more occasions per subject means more information about Pi —
    /// catches a reduction that pools over subjects but forgets to sum over each subject's own
    /// occasion groups.
    #[test]
    fn pi_information_scales_with_occasion_count() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let policy = policy();
        let few = synthetic_cohort(&truth, 6, &[2]);
        let many = synthetic_cohort(&truth, 6, &[6]);
        let blocks_few =
            occasion_expected_information_blocks_cached(&truth, &few, &policy, 1e-4, None).unwrap();
        let blocks_many =
            occasion_expected_information_blocks_cached(&truth, &many, &policy, 1e-4, None)
                .unwrap();
        assert!(
            blocks_many.pi[0][0] > blocks_few.pi[0][0],
            "K=6 pi info {} should exceed K=2 pi info {}",
            blocks_many.pi[0][0],
            blocks_few.pi[0][0]
        );
    }

    /// Subjects with different occasion counts in the same population do not crash and produce
    /// finite, positive blocks — catches an implementation that assumes a fixed `K`.
    #[test]
    fn varying_occasion_counts_per_subject_does_not_crash() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&truth, 8, &[2, 3, 6]);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        assert!(blocks.pi[0][0].is_finite() && blocks.pi[0][0] > 0.0);
        assert!(blocks.omega[0][0].is_finite() && blocks.omega[0][0] > 0.0);
        assert!(blocks.residual[0][0].is_finite() && blocks.residual[0][0] > 0.0);
        assert!(blocks.fixed[0][0].is_finite() && blocks.fixed[0][0] > 0.0);
    }

    /// The measured Omega x Pi cross-information block, relative to the diagonal blocks it sits
    /// beside — the evidence `mantra_fit::occasion_fit::assemble_occasion_metric`'s own doc
    /// comment cites for staying block-diagonal. Reported, not asserted in a specific direction:
    /// a future change to this cohort's design is free to move the number, but the magnitude
    /// should stay visible here rather than silently assumed negligible.
    #[test]
    fn omega_pi_cross_information_relative_magnitude() {
        let truth = iov_plan(4.0, 20.0, 0.09, 0.04, 0.2);
        let population = synthetic_cohort(&truth, 12, &[2, 4]);
        let policy = policy();
        let blocks =
            occasion_expected_information_blocks_cached(&truth, &population, &policy, 1e-4, None)
                .unwrap();
        let cross = blocks.omega_pi_cross[0][0].abs();
        let scale = (blocks.omega[0][0] * blocks.pi[0][0]).sqrt();
        let relative = cross / scale;
        eprintln!(
            "omega x pi cross information: {cross:.6} (omega {:.6}, pi {:.6}), relative to sqrt(omega*pi): {relative:.4}",
            blocks.omega[0][0], blocks.pi[0][0]
        );
        assert!(relative.is_finite());
    }

    /// `iov_plan`'s model, with a synthetic period-level block (`KAPPA_PERIOD`, unreferenced by
    /// any expression) nested inside the occasion block (issue #81 Stage 2a).
    fn with_period_block(plan: &ExecutableModelPlan) -> ExecutableModelPlan {
        let mut value = serde_json::to_value(&plan.model).unwrap();
        value["random_effects"].as_array_mut().unwrap().push(json!({
            "id": "IOP_SYNTHETIC",
            "effects": ["KAPPA_PERIOD_SYNTHETIC"],
            "covariance": [[0.01]],
            "level": {"period": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }}
        }));
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        model.compile().unwrap()
    }

    /// Issue #81 Stage 2a: a period-block model is an explicit `Unsupported` error at both
    /// expected-information entry points, not a Pi-only approximation that silently drops the
    /// period-level random effect (Sigma_latent's Rho tier lands in phase 4).
    #[test]
    fn expected_information_entry_points_reject_a_period_block_model() {
        let plan = with_period_block(&iov_plan(4.0, 20.0, 0.09, 0.04, 0.2));
        let population = mantra_data::SegmentedPopulation {
            subjects: Vec::new(),
            total_records: 0,
            declarations: Default::default(),
        };
        let policy = policy();
        let error =
            occasion_fixed_information_at_conditional_modes(&plan, &population, &policy, None)
                .unwrap_err();
        assert!(
            error.to_string().contains("period-level Rho block"),
            "{error}"
        );
        let error =
            occasion_expected_information_blocks_cached(&plan, &population, &policy, 1e-4, None)
                .unwrap_err();
        assert!(
            error.to_string().contains("period-level Rho block"),
            "{error}"
        );
    }
}
