//! The exact occasion Laplace closure (issue #293, milestone M1).
//!
//! A subject's occasion-level Laplace term is
//!
//! ```text
//! f(theta, B(c) w) + 0.5 w'w + 0.5 ln det W,    W = d^2/dw^2 [f(theta, B(c) w) + 0.5 w'w],
//! ```
//!
//! with `x = [eta; kappa_0; ...; kappa_{K-1}] = B(c) w` in the basis that moves with Omega's and
//! Pi's charts ([`MovingBasis::for_occasion`]): every Pi copy is written by Pi's one set of chart
//! coordinates, and the prior has no parameter left in it. This closure differentiates that term
//! exactly, through the mode `w_hat(theta)`: the conditional term by the envelope and
//! implicit-function theorems, and `0.5 ln det W` from the third- and fourth-order derivatives of
//! the observation term ([`mantra_engine::occasion_higher_order`]), by the same formulas the
//! single-level Laplace closure uses ([`logdet_derivatives`]). It replaces, where it is asked for,
//! the finite difference of the log-determinant along the mode's sensitivity
//! ([`LogdetGradientCandidate::LinearizedModeCentralFiniteDifference`]) and the secant curvature
//! the occasion fitter takes for it.
//!
//! The derivative is taken at the subject's global width (`DerivativeScope::Full`), so it carries
//! the state a group passes to the next exactly at every order; its cost grows as the fourth power
//! of the latent width and it is meant for few occasions (a segmented subject has at most
//! `Kmax + 1`). It is refused by name on a period block, a group tier, a held, structured or related
//! Pi, a FREM plan, residual effects bound below the subject level and a hidden Markov endpoint
//! ([`mantra_engine::occasion_higher_order`]), and where a subject's pass would exceed
//! [`FULL_CLOSURE_SUBJECT_BYTES_LIMIT`].
//!
//! [`LogdetGradientCandidate::LinearizedModeCentralFiniteDifference`]:
//!     crate::occasion_population_closure::LogdetGradientCandidate

use mantra_data::SubjectEvents;
use mantra_engine::occasion_execution::evaluate_subject_occasion_aware_laplace_detailed_and_period;
use mantra_engine::occasion_higher_order::occasion_aware_joint_higher_order_observation;
use mantra_engine::occasions::SubjectOccasionSchedule;
use mantra_engine::solve_cholesky;
use mantra_model::{ExecutableModelPlan, GradingPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result};

use crate::latent_elimination::BlockRegularization;
use crate::moving_basis::MovingBasis;
use crate::occasion_population_closure::SubjectOccasionLaplaceClosure;
use crate::population_conditional_nll_closure::{
    add_half_logdet_hessian, logdet_derivatives, JetLayout, FULL_CLOSURE_SUBJECT_BYTES_LIMIT,
};

/// The exact closure of one subject at its occasion mode under `schedule`, warm-started from
/// `seed`: the ordinary closure's fields with `logdet_gradient` exact, and with `with_hessian`
/// (the fourth-order pass; the third-order one otherwise) `logdet_hessian` too, so that
/// [`SubjectOccasionLaplaceClosure::laplace_hessian`] is the exact Hessian of `laplace_nll`. Theta is the occasion closures' `[fixed_log; free residual_log;
/// omega_log_cholesky; pi_log_cholesky]` ([`crate::occasion_population_closure::
/// occasion_theta_coordinates`]).
#[allow(clippy::needless_range_loop)]
pub fn subject_occasion_exact_laplace_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    schedule: &SubjectOccasionSchedule,
    policy: &RuntimePolicy,
    with_hessian: bool,
    seed: Option<&[f64]>,
) -> Result<SubjectOccasionLaplaceClosure> {
    const ENTRY: &str = "the exact occasion closure (issue #293)";
    model.reject_held_zero_omega(ENTRY)?;
    model.reject_held_zero_pi(ENTRY)?;
    let detailed = evaluate_subject_occasion_aware_laplace_detailed_and_period(
        model,
        subject,
        schedule,
        None,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = detailed.result.mode.clone();
    let groups = schedule.group_count();
    let basis = MovingBasis::for_occasion(model, groups)?;
    let w_hat = basis.latent_mode(&detailed.whitened_mode)?;
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let chart = basis.coordinates();
    let (order, grading) = if with_hessian {
        (4, GradingPolicy::Hessian)
    } else {
        (3, GradingPolicy::Gradient)
    };
    reject_oversized(theta_count, mode.len(), order, grading)?;
    let observation = occasion_aware_joint_higher_order_observation(
        model,
        subject,
        schedule,
        &mode,
        order,
        grading,
        policy.generic_ode_solver,
    )?;
    let higher = basis.compose(&observation, theta_count, &w_hat, grading, None)?;
    let layout = JetLayout::moving_basis(model, chart);
    let theta_dim = layout.positions.len();
    let n = w_hat.len();
    let latent = |k: usize| layout.latent_offset + k;

    // W, the conditional Hessian over w: the observation term's, plus the prior's identity.
    let mut w_matrix = vec![vec![0.0; n]; n];
    for k in 0..n {
        for l in 0..n {
            w_matrix[k][l] = higher.d2.get(latent(k), latent(l)) + if k == l { 1.0 } else { 0.0 };
        }
    }
    // The matrix's own factor: a block with none at its mode has no Laplace term (issue #276).
    let h_lower = mantra_model::cholesky(&w_matrix).map_err(|error| {
        MantraError::Validation(format!(
            "{ENTRY}: subject {} has no Laplace term at its occasion mode: the conditional \
             Hessian has no Cholesky factor ({error})",
            subject.subject.0
        ))
    })?;
    let mut h_inverse = vec![vec![0.0; n]; n];
    for a in 0..n {
        let mut unit = vec![0.0; n];
        unit[a] = 1.0;
        for (row, value) in solve_cholesky(&h_lower, &unit)?.into_iter().enumerate() {
            h_inverse[row][a] = value;
        }
    }
    // d w_hat / d theta = -W^-1 d^2 f / dw dtheta.
    let mut sensitivity = vec![vec![0.0; theta_dim]; n];
    for c in 0..theta_dim {
        let rhs: Vec<f64> = (0..n)
            .map(|k| -higher.d2.get(latent(k), layout.positions[c]))
            .collect();
        for (k, value) in solve_cholesky(&h_lower, &rhs)?.into_iter().enumerate() {
            sensitivity[k][c] = value;
        }
    }
    // The conditional term: its gradient by the envelope theorem, its Hessian through the mode.
    let conditional_gradient: Vec<f64> = layout
        .positions
        .iter()
        .map(|&position| higher.d1[position])
        .collect();
    let mut conditional_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..theta_dim {
            let through: f64 = (0..n)
                .map(|k| higher.d2.get(layout.positions[a], latent(k)) * sensitivity[k][b])
                .sum();
            conditional_hessian[a][b] =
                higher.d2.get(layout.positions[a], layout.positions[b]) + through;
        }
    }
    for a in 0..theta_dim {
        for b in (a + 1)..theta_dim {
            let averaged = 0.5 * (conditional_hessian[a][b] + conditional_hessian[b][a]);
            conditional_hessian[a][b] = averaged;
            conditional_hessian[b][a] = averaged;
        }
    }
    let logdet = logdet_derivatives(
        &layout,
        &higher,
        &w_hat,
        &sensitivity,
        &h_lower,
        &h_inverse,
        with_hessian,
    )?;
    let mut logdet_gradient: Vec<f64> = logdet.gradient.iter().map(|value| 0.5 * value).collect();
    // The split the occasion closures report: `0.5 ln det W = 0.5 ln det H + 0.5 ln|Sigma|`, and
    // the prior's normalizer belongs to the conditional term there. `ln|Sigma|` is linear in the
    // chart on this basis (no `same` replica; Pi's copies each add twice its logged diagonals),
    // so the move changes no Hessian.
    let chart_offset = theta_dim - chart;
    let mut conditional_gradient = conditional_gradient;
    for (a, &slope) in basis.log_determinant_gradient().iter().enumerate() {
        conditional_gradient[chart_offset + a] += 0.5 * slope;
        logdet_gradient[chart_offset + a] -= 0.5 * slope;
    }
    // The mode's sensitivity in the latent basis, `x = B(c) w`, beside the chart's own columns.
    let latent_theta_sensitivity = basis.eta_sensitivity(&w_hat, &sensitivity, chart_offset);
    let latent_gradient_norm = detailed
        .whitening
        .latent_gradient_norm(&detailed.whitened_gradient);
    // `-Q_theta,w W^-1 g_w`: zero at a converged mode, the joint step's term otherwise.
    let whitened_adjoint = solve_cholesky(&h_lower, &detailed.whitened_gradient)?;
    let inexact_inner_correction: Vec<f64> = layout
        .positions
        .iter()
        .map(|&position| {
            -(0..n)
                .map(|k| higher.d2.get(position, latent(k)) * whitened_adjoint[k])
                .sum::<f64>()
        })
        .collect();
    Ok(SubjectOccasionLaplaceClosure {
        subject: subject.subject.clone(),
        mode,
        group_count: groups,
        conditional_nll: detailed.result.conditional_nll,
        laplace_nll: detailed.result.laplace_nll,
        conditional_gradient,
        conditional_hessian,
        logdet_gradient,
        logdet_hessian: logdet.hessian.as_ref().map(|logdet_hessian| {
            let mut half = vec![vec![0.0; theta_dim]; theta_dim];
            add_half_logdet_hessian(&mut half, logdet_hessian);
            half
        }),
        latent_theta_sensitivity,
        latent_gradient_norm,
        inexact_inner_correction,
        regularization: BlockRegularization::default(),
        converged: detailed.result.converged,
        iterations: detailed.result.iterations,
    })
}

/// Refuses by name a subject pass of more than [`FULL_CLOSURE_SUBJECT_BYTES_LIMIT`], estimated as
/// the single-level closure estimates its own: carriers of `[fixed; latent]`, one per fixed
/// effect and 64 for the kernel's and the likelihood's.
fn reject_oversized(theta: usize, latent: usize, order: u8, grading: GradingPolicy) -> Result<()> {
    let entries = grading.carrier_entries(theta + latent, order, theta) as u64;
    let bytes = entries * 8 * (theta as u64 + 64);
    if bytes > FULL_CLOSURE_SUBJECT_BYTES_LIMIT {
        return Err(MantraError::Validation(format!(
            "the exact occasion closure would hold about {:.1} GiB per subject (order-{order} \
             carriers of {entries} entries over {} coordinates), above its limit of {} MiB \
             (FULL_CLOSURE_SUBJECT_BYTES_LIMIT): too many occasions for the exact closure",
            bytes as f64 / (1u64 << 30) as f64,
            theta + latent,
            FULL_CLOSURE_SUBJECT_BYTES_LIMIT >> 20,
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasion_population_closure::{occasion_model_at_theta, occasion_theta_coordinates};
    use crate::{
        subject_occasion_laplace_closure, OccasionClosureSettings, OmegaPrecomputedDerivatives,
    };
    use mantra_data::SegmentedPopulation;
    use mantra_engine::occasions::build_subject_schedule;
    use mantra_model::load_model_package;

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
        (
            model,
            mantra_data::compile_event_document(&document).unwrap(),
        )
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-10,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn laplace_nll(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        schedule: &SubjectOccasionSchedule,
    ) -> f64 {
        let policy = policy();
        evaluate_subject_occasion_aware_laplace_detailed_and_period(
            model,
            subject,
            schedule,
            None,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            policy.generic_ode_solver,
            None,
        )
        .unwrap()
        .result
        .laplace_nll
    }

    /// The exact closure's gradient is the central difference of each subject's Laplace value
    /// along every theta coordinate (Omega's and Pi's included), its Hessian the central
    /// difference of that gradient, and its log-determinant gradient the existing linearized-mode
    /// finite difference's to that difference's own truncation.
    #[test]
    fn the_exact_occasion_closure_matches_differences_of_the_laplace_value_and_its_gradient() {
        let (model, population) = fixture();
        let policy = policy();
        let theta = occasion_theta_coordinates(&model).unwrap();
        let rule = &model
            .occasion_block
            .as_ref()
            .unwrap()
            .observed_rule("test")
            .unwrap();
        let step = 1e-4;
        for subject in population.subjects.iter().take(3) {
            let schedule = build_subject_schedule(rule, subject).unwrap();
            let exact = subject_occasion_exact_laplace_closure(
                &model, subject, &schedule, &policy, true, None,
            )
            .unwrap();
            let gradient = exact.laplace_gradient();
            assert_eq!(gradient.len(), theta.len());
            let at = |shift: &[f64]| occasion_model_at_theta(&model, shift).unwrap();
            for c in 0..theta.len() {
                let mut plus = theta.clone();
                plus[c] += step;
                let mut minus = theta.clone();
                minus[c] -= step;
                let fd = (laplace_nll(&at(&plus), subject, &schedule)
                    - laplace_nll(&at(&minus), subject, &schedule))
                    / (2.0 * step);
                assert!(
                    (gradient[c] - fd).abs() < 1e-6 * gradient[c].abs().max(1.0),
                    "{:?}: gradient[{c}] {} vs fd {fd}",
                    subject.subject,
                    gradient[c]
                );
                let gradient_at = |point: &[f64]| {
                    subject_occasion_exact_laplace_closure(
                        &at(point),
                        subject,
                        &schedule,
                        &policy,
                        false,
                        None,
                    )
                    .unwrap()
                    .laplace_gradient()
                };
                let (up, down) = (gradient_at(&plus), gradient_at(&minus));
                let hessian = exact.laplace_hessian().unwrap();
                for a in 0..theta.len() {
                    let fd = (up[a] - down[a]) / (2.0 * step);
                    assert!(
                        (hessian[a][c] - fd).abs() < 1e-5 * hessian[a][c].abs().max(1.0),
                        "{:?}: hessian[{a}][{c}] {} vs fd {fd}",
                        subject.subject,
                        hessian[a][c]
                    );
                }
            }
            let finite = subject_occasion_laplace_closure(
                &model,
                subject,
                &schedule,
                None,
                &policy,
                &OccasionClosureSettings::default(),
                &OmegaPrecomputedDerivatives::for_omega(&model).unwrap(),
                &OmegaPrecomputedDerivatives::for_pi(&model).unwrap(),
                None,
                None,
            )
            .unwrap();
            for c in 0..theta.len() {
                let (a, b) = (exact.logdet_gradient[c], finite.logdet_gradient[c]);
                assert!(
                    (a - b).abs() < 1e-6 * a.abs().max(1.0),
                    "{:?}: logdet_gradient[{c}] exact {a} vs linearized-mode difference {b}",
                    subject.subject
                );
            }
        }
    }
}
