//! Issue #21's genuinely simultaneous step: one damped Newton step over the *joint* space
//! `(theta, eta_1..eta_N)`, solved through the arrow structure (each subject's `eta_i` couples
//! only to itself and to `theta`), and **scored without re-converging `eta`** — the trial point
//! `(theta + delta_theta, eta + delta_eta)` is accepted or rejected on the merit function evaluated
//! there, and the accepted `eta` is carried into the next step as it is. The merit function is the
//! experimental variable ([`SimultaneousMerit`]).
//!
//! **Not part of the production optimizer surface**: unreachable from
//! [`crate::fit_with_optimizer`]/`OptimizerKind`, the CLI, or `RuntimePolicy`, the same status as
//! [`crate::intrinsic_hessian::fit_rtr_intrinsic_experimental`]. `theta` is the eta-only chart
//! `[fixed_log; residual_log; omega_log_cholesky]`; occasion-level blocks are rejected.
//!
//! **Why this is different from every existing optimizer.** `fit_rtr` (and every other
//! `OptimizerKind`) re-converges every subject's conditional mode before it scores a candidate:
//! the objective it accepts against is the marginal `LaplaceContinuous`, which is only defined at
//! converged modes. Its Hessian is the Schur complement of the very arrow matrix this module
//! solves — so the *direction* was never the question (issue #21's path (a) is delivered); what a
//! simultaneous method changes is that `eta` becomes a state variable of the outer iteration and
//! the mode search disappears. That forces the merit question, because the marginal objective
//! cannot be evaluated at an unconverged `eta`:
//!
//! - [`SimultaneousMerit::JointPenalized`]: `J(theta, eta) = Σ_i Q_i(eta_i; theta)`, the joint
//!   conditional-mode objective (data term plus eta prior, `½ log det Omega` included). Cheap
//!   (second order only) and a genuine objective of the joint iteration — but its minimizer over
//!   `(theta, eta)` is the joint MAP, whose variance components are the textbook-biased ones
//!   (issue #21 Q1). Labeled `joint_penalized_map`; never `LaplaceContinuous`.
//! - [`SimultaneousMerit::LaplaceAtCurrentEta`]: `L~(theta, eta) = Σ_i [Q_i(eta_i; theta) +
//!   ½ log det H_etaeta,i(eta_i, theta)] − N q/2 · log 2π`, the Laplace expression evaluated at
//!   whatever `eta` the iteration carries. It equals `LaplaceContinuous` exactly when `eta` sits at
//!   the conditional modes, and its gradient (through third-order joint derivatives,
//!   `subject_half_logdet_and_gradient_at`) is exact; but its joint stationary point is *not* at
//!   the conditional modes (the log-determinant term pulls `eta_i` off the mode of `Q_i`), so its
//!   fixed point is a distinct, declared estimator. How far its `theta` lands from RTR's marginal
//!   optimum is the measurement (`validation/joint_simultaneous_step/README.md`).
//!
//! Under both merits the quadratic model's curvature is `J`'s exact joint Hessian (the arrow
//! matrix; the log-determinant's curvature is excluded, declared in `metric`), damped by a
//! Levenberg–Marquardt `lambda·I` adapted from the actual/predicted reduction ratio. Every
//! per-subject factorization is `q x q`; the `N q` latent block is never assembled.

#![allow(clippy::type_complexity, clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population, solve_cholesky};
use mantra_information::{
    subject_half_logdet_and_gradient_at, subject_joint_blocks_at, OmegaPrecomputedDerivatives,
    SubjectJointBlocks,
};
use mantra_model::{cholesky, ExecutableModelPlan, RuntimePolicy, ScientificModel};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{
    apply_coordinates, covariance_boundary_diagnostics, read_coordinates, FitConfig, FitIteration,
    IterationRejectionReason, JointCoordinates,
};

/// The merit function a simultaneous step is scored on — issue #21's experimental variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SimultaneousMerit {
    /// `Σ_i Q_i(eta_i; theta)`: the joint penalized objective (joint MAP over `(theta, eta)`).
    JointPenalized,
    /// `Σ_i [Q_i(eta_i; theta) + ½ log det H_etaeta,i(eta_i, theta)] − N q/2 · log 2π`: the
    /// Laplace expression at the carried `eta`.
    LaplaceAtCurrentEta,
}

impl SimultaneousMerit {
    fn label(self) -> &'static str {
        match self {
            Self::JointPenalized => "joint_penalized_map",
            Self::LaplaceAtCurrentEta => "laplace_at_current_eta",
        }
    }
}

/// Where the carried `eta` starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EtaInitialization {
    /// Every subject at zero — no mode search anywhere in the method.
    Zero,
    /// Each subject at its conditional mode at the initial `theta` (one population evaluation,
    /// the only mode search the method ever runs).
    ConditionalModes,
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSimultaneousConfig {
    pub fit: FitConfig,
    pub merit: SimultaneousMerit,
    pub eta_initialization: EtaInitialization,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct JointSimultaneousCounters {
    /// Joint derivative evaluations (one per trial; each is one second-order pass per subject,
    /// plus one third-order pass per subject under `LaplaceAtCurrentEta`).
    pub trial_evaluations: usize,
    /// Conditional-mode searches run by the method itself: `N` for `ConditionalModes`
    /// initialization, otherwise 0. The post-hoc re-convergence for reporting is not counted.
    pub mode_searches: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointSimultaneousResult {
    pub optimizer: String,
    pub metric: String,
    pub model: ScientificModel,
    /// The merit's value at the final `(theta, eta)`.
    pub merit_value: f64,
    /// `LaplaceContinuous` at the final `theta` with every mode re-converged (post hoc, for
    /// comparison with a marginal fit; not what the method optimized).
    pub marginal_objective_at_reconverged_modes: f64,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    /// The Levenberg–Marquardt damping at each recorded iteration.
    pub dampings: Vec<f64>,
    /// `max_i |d(merit)/d(eta_i)|` at each recorded iteration: the carried eta's own residual.
    pub eta_gradient_norms: Vec<f64>,
    /// `max_i |eta_i − eta_hat_i(theta)|` at the final point, the re-converged modes as reference.
    pub final_eta_distance_to_modes: f64,
    pub etas: Vec<(SubjectId, Vec<f64>)>,
    pub boundary_diagnostics: Vec<String>,
    pub counters: JointSimultaneousCounters,
}

/// A trial point's evaluation: the merit and its joint gradient, and `J`'s curvature blocks.
struct Evaluation {
    merit: f64,
    theta_gradient: Vec<f64>,
    blocks: Vec<SubjectJointBlocks>,
    /// Per subject, `d(merit)/d(eta_i)` (differs from `blocks[i].eta_gradient` under the Laplace
    /// merit).
    eta_gradients: Vec<Vec<f64>>,
    /// Largest per-subject Cholesky damping the Laplace merit's log-determinant needed.
    logdet_damping: f64,
}

fn theta_order_to_coordinates(base: &JointCoordinates, theta: &[f64]) -> JointCoordinates {
    let (p, o, k, r) = base.block_lengths();
    debug_assert_eq!(k, 0);
    let mut chart = Vec::with_capacity(p + o + r);
    chart.extend_from_slice(&theta[..p]);
    chart.extend_from_slice(&theta[p + r..p + r + o]);
    chart.extend_from_slice(&theta[p..p + r]);
    base.with_vec(&chart)
}

fn evaluate(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    merit: SimultaneousMerit,
    etas: &[Vec<f64>],
) -> Result<Evaluation> {
    let precomputed = OmegaPrecomputedDerivatives::new(&model.omega)?;
    let q = model.eta_dimension() as f64;
    let per_subject: Vec<Result<(SubjectJointBlocks, f64, Vec<f64>, Vec<f64>, f64)>> = population
        .subjects
        .par_iter()
        .zip(etas.par_iter())
        .map(|(subject, eta)| {
            let blocks = subject_joint_blocks_at(
                model,
                subject,
                eta,
                &precomputed,
                policy.generic_ode_solver,
            )?;
            match merit {
                SimultaneousMerit::JointPenalized => {
                    let eta_gradient = blocks.eta_gradient.clone();
                    let theta_dim = blocks.theta_gradient.len();
                    Ok((blocks, 0.0, vec![0.0; theta_dim], eta_gradient, 0.0))
                }
                SimultaneousMerit::LaplaceAtCurrentEta => {
                    let (value, theta_gradient, eta_gradient, damping) =
                        subject_half_logdet_and_gradient_at(
                            model,
                            subject,
                            eta,
                            &blocks.eta_hessian,
                            &precomputed,
                            policy.generic_ode_solver,
                        )?;
                    let total_eta_gradient: Vec<f64> = blocks
                        .eta_gradient
                        .iter()
                        .zip(&eta_gradient)
                        .map(|(a, b)| a + b)
                        .collect();
                    Ok((
                        blocks,
                        value - 0.5 * q * (2.0 * std::f64::consts::PI).ln(),
                        theta_gradient,
                        total_eta_gradient,
                        damping,
                    ))
                }
            }
        })
        .collect();
    let mut merit_value = 0.0;
    let mut theta_gradient: Option<Vec<f64>> = None;
    let mut blocks = Vec::with_capacity(population.subjects.len());
    let mut eta_gradients = Vec::with_capacity(population.subjects.len());
    let mut logdet_damping = 0.0_f64;
    for entry in per_subject {
        let (subject_blocks, logdet_value, logdet_theta_gradient, eta_gradient, damping) = entry?;
        merit_value += subject_blocks.conditional_nll + logdet_value;
        let total =
            theta_gradient.get_or_insert_with(|| vec![0.0; subject_blocks.theta_gradient.len()]);
        for ((t, a), b) in total
            .iter_mut()
            .zip(&subject_blocks.theta_gradient)
            .zip(&logdet_theta_gradient)
        {
            *t += a + b;
        }
        logdet_damping = logdet_damping.max(damping);
        blocks.push(subject_blocks);
        eta_gradients.push(eta_gradient);
    }
    Ok(Evaluation {
        merit: merit_value,
        theta_gradient: theta_gradient.unwrap_or_default(),
        blocks,
        eta_gradients,
        logdet_damping,
    })
}

/// The damped joint Newton step through the arrow structure: `(H + lambda I) delta = -g` with
/// `H` = `J`'s exact joint Hessian. Returns `None` when a damped block is not positive definite
/// (the caller raises `lambda`). Also returns the predicted reduction of the *undamped* quadratic
/// model.
fn arrow_step(
    evaluation: &Evaluation,
    lambda: f64,
) -> Result<Option<(Vec<f64>, Vec<Vec<f64>>, f64)>> {
    let theta_dim = evaluation.theta_gradient.len();
    let n = evaluation.blocks.len();
    // Per-subject damped eta factors, and their contributions to the Schur complement / RHS.
    let mut schur = vec![vec![0.0; theta_dim]; theta_dim];
    let mut rhs: Vec<f64> = evaluation.theta_gradient.iter().map(|g| -g).collect();
    let mut eta_lowers = Vec::with_capacity(n);
    for (blocks, eta_gradient) in evaluation.blocks.iter().zip(&evaluation.eta_gradients) {
        let q = eta_gradient.len();
        let mut damped = blocks.eta_hessian.clone();
        for k in 0..q {
            damped[k][k] += lambda;
        }
        let Ok(lower) = cholesky(&damped) else {
            return Ok(None);
        };
        // H_ee^-1 g_e and H_ee^-1 cross_c for every theta coordinate.
        let h_inv_g = solve_cholesky(&lower, eta_gradient)?;
        for c in 0..theta_dim {
            let h_inv_cross_c = solve_cholesky(&lower, &blocks.cross[c])?;
            rhs[c] += blocks.cross[c]
                .iter()
                .zip(&h_inv_g)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            for e in 0..theta_dim {
                schur[c][e] += blocks.theta_hessian[c][e]
                    - blocks.cross[e]
                        .iter()
                        .zip(&h_inv_cross_c)
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
            }
        }
        eta_lowers.push(lower);
    }
    for c in 0..theta_dim {
        schur[c][c] += lambda;
    }
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (schur[c][e] + schur[e][c]);
            schur[c][e] = averaged;
            schur[e][c] = averaged;
        }
    }
    let Ok(schur_lower) = cholesky(&schur) else {
        return Ok(None);
    };
    let delta_theta = solve_cholesky(&schur_lower, &rhs)?;
    let mut delta_etas = Vec::with_capacity(n);
    for ((blocks, eta_gradient), lower) in evaluation
        .blocks
        .iter()
        .zip(&evaluation.eta_gradients)
        .zip(&eta_lowers)
    {
        let q = eta_gradient.len();
        let mut rhs_eta = vec![0.0; q];
        for k in 0..q {
            let cross_delta: f64 = (0..theta_dim)
                .map(|c| blocks.cross[c][k] * delta_theta[c])
                .sum();
            rhs_eta[k] = -(eta_gradient[k] + cross_delta);
        }
        delta_etas.push(solve_cholesky(lower, &rhs_eta)?);
    }
    // Predicted reduction of the undamped model: -g·delta - ½ delta·H·delta.
    let mut g_dot = evaluation
        .theta_gradient
        .iter()
        .zip(&delta_theta)
        .map(|(g, d)| g * d)
        .sum::<f64>();
    let mut h_form = 0.0;
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            h_form += delta_theta[c]
                * delta_theta[e]
                * evaluation
                    .blocks
                    .iter()
                    .map(|b| b.theta_hessian[c][e])
                    .sum::<f64>();
        }
    }
    for ((blocks, eta_gradient), delta_eta) in evaluation
        .blocks
        .iter()
        .zip(&evaluation.eta_gradients)
        .zip(&delta_etas)
    {
        let q = eta_gradient.len();
        g_dot += eta_gradient
            .iter()
            .zip(delta_eta)
            .map(|(g, d)| g * d)
            .sum::<f64>();
        for k in 0..q {
            for l in 0..q {
                h_form += delta_eta[k] * delta_eta[l] * blocks.eta_hessian[k][l];
            }
            for c in 0..theta_dim {
                h_form += 2.0 * delta_theta[c] * blocks.cross[c][k] * delta_eta[k];
            }
        }
    }
    Ok(Some((delta_theta, delta_etas, -g_dot - 0.5 * h_form)))
}

fn joint_gradient_norm(evaluation: &Evaluation) -> (f64, f64) {
    let theta: f64 = evaluation.theta_gradient.iter().map(|g| g * g).sum();
    let mut eta_max: f64 = 0.0;
    let mut eta_total = 0.0;
    for gradient in &evaluation.eta_gradients {
        let norm_sq: f64 = gradient.iter().map(|g| g * g).sum();
        eta_total += norm_sq;
        eta_max = eta_max.max(norm_sq.sqrt());
    }
    ((theta + eta_total).sqrt(), eta_max)
}

/// Fits an eta-only model by the simultaneous joint step (see the module doc).
pub fn fit_joint_simultaneous_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &JointSimultaneousConfig,
) -> Result<JointSimultaneousResult> {
    mantra_engine::reject_occasion_level_random_effects(
        initial,
        "fit_joint_simultaneous_experimental",
    )?;
    if population.subjects.is_empty() {
        return Err(MantraError::Validation(
            "the population has no subjects".into(),
        ));
    }
    let fit = &config.fit;
    let q = initial.eta_dimension();
    let mut counters = JointSimultaneousCounters::default();
    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut theta = coordinates.to_theta_order_vec();
    let mut etas: Vec<Vec<f64>> = match config.eta_initialization {
        EtaInitialization::Zero => vec![vec![0.0; q]; population.subjects.len()],
        EtaInitialization::ConditionalModes => {
            let evaluation = evaluate_population(&model, population, policy)?;
            counters.mode_searches += population.subjects.len();
            population
                .subjects
                .iter()
                .map(|subject| {
                    evaluation
                        .subjects
                        .iter()
                        .find(|s| s.subject == subject.subject)
                        .map(|s| s.eta.clone())
                        .unwrap_or_else(|| vec![0.0; q])
                })
                .collect()
        }
    };

    let mut current = evaluate(&model, population, policy, config.merit, &etas)?;
    counters.trial_evaluations += 1;
    let (mut grad_norm, mut eta_grad_max) = joint_gradient_norm(&current);
    let mut lambda = 1e-3_f64;
    let mut trace = Vec::with_capacity(fit.max_iterations);
    let mut dampings = Vec::with_capacity(fit.max_iterations);
    let mut eta_gradient_norms = Vec::with_capacity(fit.max_iterations);
    let mut converged = grad_norm < fit.gradient_tolerance;

    for iteration in 0..fit.max_iterations {
        if converged {
            trace.push(FitIteration {
                iteration,
                objective: current.merit,
                gradient_norm: grad_norm,
                step: 0.0,
                trust_region_radius: None,
                rejection_reason: Some(IterationRejectionReason::AlreadyConverged),
                used_curvature_fallback: None,
            });
            dampings.push(lambda);
            eta_gradient_norms.push(eta_grad_max);
            break;
        }
        // Raise the damping until every damped block factors.
        let step = loop {
            match arrow_step(&current, lambda)? {
                Some(step) => break step,
                None => {
                    lambda *= 10.0;
                    if lambda > 1e12 {
                        return Err(MantraError::Numerical(
                            "the damped joint Hessian is not positive definite at any damping up to 1e12".into(),
                        ));
                    }
                }
            }
        };
        let (delta_theta, delta_etas, predicted) = step;
        let step_norm = (delta_theta.iter().map(|d| d * d).sum::<f64>()
            + delta_etas.iter().flatten().map(|d| d * d).sum::<f64>())
        .sqrt();
        let candidate_theta: Vec<f64> =
            theta.iter().zip(&delta_theta).map(|(t, d)| t + d).collect();
        let candidate_etas: Vec<Vec<f64>> = etas
            .iter()
            .zip(&delta_etas)
            .map(|(eta, delta)| eta.iter().zip(delta).map(|(e, d)| e + d).collect())
            .collect();
        let candidate_coords = theta_order_to_coordinates(&coordinates, &candidate_theta);
        let trial = apply_coordinates(&model, &candidate_coords).and_then(|candidate_model| {
            let evaluation = evaluate(
                &candidate_model,
                population,
                policy,
                config.merit,
                &candidate_etas,
            )?;
            Ok((candidate_model, evaluation))
        });
        counters.trial_evaluations += 1;
        let mut accepted = false;
        let mut actual = 0.0;
        let mut rejection_reason = None;
        match trial {
            Ok((candidate_model, candidate)) if candidate.merit.is_finite() => {
                actual = current.merit - candidate.merit;
                let rho = if predicted.abs() > 1e-14 {
                    actual / predicted
                } else if actual > 0.0 {
                    1.0
                } else {
                    0.0
                };
                if rho > 1e-4 {
                    accepted = true;
                    model = candidate_model;
                    coordinates = candidate_coords;
                    theta = candidate_theta;
                    etas = candidate_etas;
                    current = candidate;
                    let norms = joint_gradient_norm(&current);
                    grad_norm = norms.0;
                    eta_grad_max = norms.1;
                    if rho > 0.75 {
                        lambda = (lambda / 3.0).max(1e-12);
                    }
                } else {
                    rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                    lambda = (lambda * 4.0).min(1e12);
                }
            }
            _ => {
                rejection_reason = Some(IterationRejectionReason::CandidateEvaluationError);
                lambda = (lambda * 4.0).min(1e12);
            }
        }
        trace.push(FitIteration {
            iteration,
            objective: current.merit,
            gradient_norm: grad_norm,
            step: if accepted { step_norm } else { 0.0 },
            trust_region_radius: None,
            rejection_reason: if accepted { None } else { rejection_reason },
            used_curvature_fallback: None,
        });
        dampings.push(lambda);
        eta_gradient_norms.push(eta_grad_max);
        if grad_norm < fit.gradient_tolerance {
            converged = true;
            break;
        }
        if accepted
            && actual.abs() <= fit.objective_tolerance * (1.0 + current.merit.abs())
            && grad_norm < fit.gradient_tolerance * fit.plateau_gradient_multiplier
        {
            converged = true;
            break;
        }
    }

    // Post hoc: where the marginal objective and the conditional modes are at the final theta.
    let reconverged = evaluate_population(&model, population, policy)?;
    let marginal_objective = reconverged.objective_value()?;
    let mut final_eta_distance_to_modes: f64 = 0.0;
    for (subject, eta) in population.subjects.iter().zip(&etas) {
        if let Some(mode) = reconverged
            .subjects
            .iter()
            .find(|s| s.subject == subject.subject)
        {
            let distance = eta
                .iter()
                .zip(&mode.eta)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            final_eta_distance_to_modes = final_eta_distance_to_modes.max(distance);
        }
    }
    let boundary_diagnostics = covariance_boundary_diagnostics(&model)?;
    let logdet_note = match config.merit {
        SimultaneousMerit::JointPenalized => "no log-determinant term: the merit is the joint penalized objective (joint MAP)".to_string(),
        SimultaneousMerit::LaplaceAtCurrentEta => format!(
            "Laplace log-determinant term evaluated at the carried eta, gradient exact via third-order joint derivatives, curvature excluded from the model (largest Cholesky damping {:.1e})",
            current.logdet_damping
        ),
    };
    Ok(JointSimultaneousResult {
        optimizer: format!("joint_simultaneous_experimental[{}]", config.merit.label()),
        metric: format!(
            "damped joint Newton (Levenberg-Marquardt) over (theta, eta_1..N) through the arrow structure, \
             merit {}: {}; eta initialized at {}; every trial scored WITHOUT re-converging eta",
            config.merit.label(),
            logdet_note,
            match config.eta_initialization {
                EtaInitialization::Zero => "zero",
                EtaInitialization::ConditionalModes => "the conditional modes at the initial theta",
            }
        ),
        model: model.model.clone(),
        merit_value: current.merit,
        marginal_objective_at_reconverged_modes: marginal_objective,
        converged,
        iterations: trace,
        dampings,
        eta_gradient_norms,
        final_eta_distance_to_modes,
        etas: population
            .subjects
            .iter()
            .zip(etas)
            .map(|(subject, eta)| (subject.subject.clone(), eta))
            .collect(),
        boundary_diagnostics,
        counters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_rtr;
    use mantra_data::{compile_events, load_event_document};
    use mantra_model::load_model_package;

    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = load_model_package(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(include_bytes!(
                "../../../validation/basic/fixtures/simple_population.events.json"
            ))
            .unwrap()
            .document
            .records,
        )
        .unwrap();
        (model, population)
    }

    fn config(merit: SimultaneousMerit) -> JointSimultaneousConfig {
        JointSimultaneousConfig {
            fit: FitConfig {
                max_iterations: 300,
                gradient_tolerance: 1e-4,
                ..FitConfig::default()
            },
            merit,
            eta_initialization: EtaInitialization::ConditionalModes,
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

    /// The Laplace-at-current-eta merit converges by joint steps alone (no mode search after the
    /// initialization) to a theta near RTR's marginal optimum; the gap and the carried eta's
    /// distance to the conditional modes are reported, not assumed zero.
    #[test]
    fn laplace_merit_converges_near_the_marginal_optimum_without_mode_searches() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        let rtr = fit_rtr(
            &initial,
            &population,
            &policy,
            &FitConfig {
                max_iterations: 80,
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(rtr.converged);
        let result = fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &policy,
            &config(SimultaneousMerit::LaplaceAtCurrentEta),
        )
        .unwrap();
        for (iteration, norm) in result
            .iterations
            .iter()
            .map(|i| i.gradient_norm)
            .enumerate()
        {
            if iteration % 10 == 0 {
                eprintln!(
                    "  iteration {iteration}: joint gradient norm {norm:.3e}, merit {:.6}",
                    result.iterations[iteration].objective
                );
            }
        }
        assert!(result.converged, "{:?}", result.iterations.last());
        assert_eq!(result.counters.mode_searches, population.subjects.len());
        let mut last = f64::INFINITY;
        for iteration in &result.iterations {
            assert!(iteration.objective <= last + 1e-9, "merit rose");
            last = iteration.objective;
        }
        eprintln!(
            "laplace-at-eta: merit {:.6}, marginal at re-converged modes {:.6}, rtr {:.6}, eta distance {:.3e}, trials {}",
            result.merit_value,
            result.marginal_objective_at_reconverged_modes,
            rtr.objective,
            result.final_eta_distance_to_modes,
            result.counters.trial_evaluations
        );
        assert!(
            result.marginal_objective_at_reconverged_modes - rtr.objective < 0.5,
            "{} vs rtr {}",
            result.marginal_objective_at_reconverged_modes,
            rtr.objective
        );
        for id in ["CL", "V", "Ka"] {
            let a = parameter(&result.model, id);
            let b = parameter(&rtr.model, id);
            assert!((a - b).abs() < 0.05 * b.abs(), "{id}: {a} vs rtr {b}");
        }
    }

    /// The joint penalized merit converges to the joint MAP, whose Omega sits below the marginal
    /// estimate on every diagonal — the bias issue #21 Q1 worried about, as a number.
    #[test]
    fn joint_penalized_merit_shrinks_omega_below_the_marginal_fit() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        let rtr = fit_rtr(
            &initial,
            &population,
            &policy,
            &FitConfig {
                max_iterations: 80,
                ..FitConfig::default()
            },
        )
        .unwrap();
        let result = fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &policy,
            &config(SimultaneousMerit::JointPenalized),
        )
        .unwrap();
        assert!(result.converged, "{:?}", result.iterations.last());
        let map_omega = &result.model.random_effects[0].covariance;
        let rtr_omega = &rtr.model.random_effects[0].covariance;
        for i in 0..map_omega.len() {
            assert!(
                map_omega[i][i] < rtr_omega[i][i],
                "Omega[{i}][{i}] joint MAP {} vs marginal {}",
                map_omega[i][i],
                rtr_omega[i][i]
            );
        }
        assert!(result.metric.contains("joint_penalized_map"));
    }

    #[test]
    fn zero_initialization_needs_no_mode_search() {
        let (initial, population) = fixture();
        let result = fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &JointSimultaneousConfig {
                eta_initialization: EtaInitialization::Zero,
                ..config(SimultaneousMerit::LaplaceAtCurrentEta)
            },
        )
        .unwrap();
        assert_eq!(result.counters.mode_searches, 0);
        assert!(result.converged, "{:?}", result.iterations.last());
    }
}
