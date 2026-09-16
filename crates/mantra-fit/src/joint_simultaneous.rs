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
//! The quadratic model's curvature is `J`'s exact joint Hessian (the arrow matrix) plus, under
//! the Laplace merit, whatever [`LogDetCurvature`] says about the log-determinant term: round 1
//! excluded it (the source of the linear convergence tail on the two hard fixtures); round 2
//! adds its exact fourth-order blocks (`subject_half_logdet_jet_at`). The model is damped by a
//! Levenberg–Marquardt `lambda·I` adapted from the actual/predicted reduction ratio. Every
//! per-subject factorization is `q x q`; the `N q` latent block is never assembled.

#![allow(clippy::type_complexity, clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population, solve_cholesky};
use mantra_information::{
    subject_half_logdet_and_gradient_at, subject_half_logdet_jet_at, subject_joint_blocks_at,
    OmegaPrecomputedDerivatives, SubjectJointBlocks,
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

/// How the Laplace merit's log-determinant term enters the quadratic model's curvature (its
/// gradient is always exact). A no-op under [`SimultaneousMerit::JointPenalized`], whose merit
/// has no log-determinant term.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogDetCurvature {
    /// Round 1's model: `J`'s exact joint Hessian only. Near the fixed point the Newton model is
    /// wrong by exactly the missing term, which shows as a linear convergence tail.
    Excluded,
    /// The exact partial Hessian of `½ log det H_etaeta,i` over `(theta, eta_i)` from one
    /// Hessian-graded fourth-order joint pass per subject per trial
    /// (`mantra_information::subject_half_logdet_jet_at`).
    Exact,
    /// A per-subject symmetric-rank-one (SR1) secant approximation of that same Hessian over
    /// `(theta, eta_i)`, built from differences of the exact log-determinant gradients between
    /// successive trial points (accepted or not), starting from zero — `J`'s Hessian stays exact
    /// and the only higher-order cost is `Excluded`'s third-order pass. Round 2, step 2.
    Secant,
}

impl LogDetCurvature {
    fn label(self) -> &'static str {
        match self {
            Self::Excluded => "excluded",
            Self::Exact => "exact",
            Self::Secant => "secant",
        }
    }
}

/// One subject's SR1 secant model of its log-determinant Hessian over `[theta; eta_i]`
/// (`(theta_dim + q)²`), and the update rule. Standard SR1 (Nocedal & Wright §6.2): with
/// `r = y − B s`, `B += r rᵀ / (rᵀ s)` unless `|rᵀ s| < 1e-8 ‖r‖ ‖s‖`, in which case the update
/// is skipped. Indefinite by construction where the true term is — which is why the joint step
/// damps or trust-regions the model rather than assuming it positive definite.
#[derive(Debug, Clone)]
struct SecantLogDetModel {
    matrix: Vec<Vec<f64>>,
}

impl SecantLogDetModel {
    fn zeros(dimension: usize) -> Self {
        Self {
            matrix: vec![vec![0.0; dimension]; dimension],
        }
    }

    /// Returns `true` when the update was applied.
    fn update(&mut self, s: &[f64], y: &[f64]) -> bool {
        let d = s.len();
        let r: Vec<f64> = (0..d)
            .map(|i| y[i] - (0..d).map(|j| self.matrix[i][j] * s[j]).sum::<f64>())
            .collect();
        let r_dot_s: f64 = r.iter().zip(s).map(|(a, b)| a * b).sum();
        let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        let s_norm = s.iter().map(|v| v * v).sum::<f64>().sqrt();
        if r_dot_s.abs() < 1e-8 * r_norm * s_norm || r_dot_s == 0.0 {
            return false;
        }
        for i in 0..d {
            for j in 0..d {
                self.matrix[i][j] += r[i] * r[j] / r_dot_s;
            }
        }
        true
    }

    /// Adds this model's `theta`-`theta`, `theta`-`eta`, and `eta`-`eta` blocks to `blocks`.
    fn add_to(&self, blocks: &mut ModelBlocks, theta_dim: usize) {
        let d = self.matrix.len();
        let q = d - theta_dim;
        for c in 0..theta_dim {
            for e in 0..theta_dim {
                blocks.theta_hessian[c][e] += self.matrix[c][e];
            }
            for k in 0..q {
                blocks.cross[c][k] += self.matrix[c][theta_dim + k];
            }
        }
        for k in 0..q {
            for l in 0..q {
                blocks.eta_hessian[k][l] += self.matrix[theta_dim + k][theta_dim + l];
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSimultaneousConfig {
    pub fit: FitConfig,
    pub merit: SimultaneousMerit,
    pub eta_initialization: EtaInitialization,
    pub logdet_curvature: LogDetCurvature,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct JointSimultaneousCounters {
    /// Joint derivative evaluations (one per trial; each is one second-order pass per subject,
    /// plus one third-order pass per subject under `LaplaceAtCurrentEta` with
    /// `LogDetCurvature::Excluded`, or one Hessian-graded fourth-order pass with `Exact`).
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

/// The quadratic model's curvature blocks for one subject: `J`'s exact blocks plus whatever
/// log-determinant curvature the configuration adds. What [`arrow_step`] factors.
struct ModelBlocks {
    theta_hessian: Vec<Vec<f64>>,
    cross: Vec<Vec<f64>>,
    eta_hessian: Vec<Vec<f64>>,
}

impl ModelBlocks {
    fn from_joint(blocks: &SubjectJointBlocks) -> Self {
        Self {
            theta_hessian: blocks.theta_hessian.clone(),
            cross: blocks.cross.clone(),
            eta_hessian: blocks.eta_hessian.clone(),
        }
    }

    fn add(&mut self, theta_hessian: &[Vec<f64>], cross: &[Vec<f64>], eta_hessian: &[Vec<f64>]) {
        for (row, add) in self.theta_hessian.iter_mut().zip(theta_hessian) {
            for (v, a) in row.iter_mut().zip(add) {
                *v += a;
            }
        }
        for (row, add) in self.cross.iter_mut().zip(cross) {
            for (v, a) in row.iter_mut().zip(add) {
                *v += a;
            }
        }
        for (row, add) in self.eta_hessian.iter_mut().zip(eta_hessian) {
            for (v, a) in row.iter_mut().zip(add) {
                *v += a;
            }
        }
    }
}

/// A trial point's evaluation: the merit, its exact joint gradient, and the model's curvature.
struct Evaluation {
    merit: f64,
    theta_gradient: Vec<f64>,
    /// Per subject, `d(merit)/d(eta_i)` (differs from `J`'s eta gradient under the Laplace
    /// merit).
    eta_gradients: Vec<Vec<f64>>,
    /// Per subject, the quadratic model's curvature blocks (`J`'s, plus the exact log-determinant
    /// blocks under `LogDetCurvature::Exact`; the secant model is added by the caller).
    model: Vec<ModelBlocks>,
    /// Per subject, the log-determinant term's own gradient over `[theta; eta_i]` (zeros under
    /// the joint penalized merit) — what the secant model differences.
    logdet_gradients: Vec<Vec<f64>>,
    /// Largest per-subject Cholesky damping the Laplace merit's log-determinant needed.
    logdet_damping: f64,
}

/// One subject's contribution to an [`Evaluation`].
struct SubjectEvaluation {
    merit: f64,
    theta_gradient: Vec<f64>,
    eta_gradient: Vec<f64>,
    model: ModelBlocks,
    logdet_gradient: Vec<f64>,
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
    logdet_curvature: LogDetCurvature,
    etas: &[Vec<f64>],
) -> Result<Evaluation> {
    let precomputed = OmegaPrecomputedDerivatives::new(&model.omega)?;
    let q = model.eta_dimension() as f64;
    let per_subject: Vec<Result<SubjectEvaluation>> = population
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
            let mut model_blocks = ModelBlocks::from_joint(&blocks);
            let theta_dim = blocks.theta_gradient.len();
            let (logdet_value, logdet_theta_gradient, logdet_eta_gradient, damping) = match merit {
                SimultaneousMerit::JointPenalized => {
                    (0.0, vec![0.0; theta_dim], vec![0.0; eta.len()], 0.0)
                }
                SimultaneousMerit::LaplaceAtCurrentEta => match logdet_curvature {
                    LogDetCurvature::Excluded | LogDetCurvature::Secant => {
                        subject_half_logdet_and_gradient_at(
                            model,
                            subject,
                            eta,
                            &blocks.eta_hessian,
                            &precomputed,
                            policy.generic_ode_solver,
                        )?
                    }
                    LogDetCurvature::Exact => {
                        let jet = subject_half_logdet_jet_at(
                            model,
                            subject,
                            eta,
                            &blocks.eta_hessian,
                            &precomputed,
                            policy.generic_ode_solver,
                        )?;
                        model_blocks.add(&jet.theta_hessian, &jet.cross, &jet.eta_hessian);
                        (jet.value, jet.theta_gradient, jet.eta_gradient, jet.damping)
                    }
                },
            };
            let merit_value = blocks.conditional_nll
                + match merit {
                    SimultaneousMerit::JointPenalized => 0.0,
                    SimultaneousMerit::LaplaceAtCurrentEta => {
                        logdet_value - 0.5 * q * (2.0 * std::f64::consts::PI).ln()
                    }
                };
            Ok(SubjectEvaluation {
                merit: merit_value,
                theta_gradient: blocks
                    .theta_gradient
                    .iter()
                    .zip(&logdet_theta_gradient)
                    .map(|(a, b)| a + b)
                    .collect(),
                eta_gradient: blocks
                    .eta_gradient
                    .iter()
                    .zip(&logdet_eta_gradient)
                    .map(|(a, b)| a + b)
                    .collect(),
                model: model_blocks,
                logdet_gradient: logdet_theta_gradient
                    .iter()
                    .chain(&logdet_eta_gradient)
                    .copied()
                    .collect(),
                logdet_damping: damping,
            })
        })
        .collect();
    let n = population.subjects.len();
    let mut merit_value = 0.0;
    let mut theta_gradient: Option<Vec<f64>> = None;
    let mut eta_gradients = Vec::with_capacity(n);
    let mut models = Vec::with_capacity(n);
    let mut logdet_gradients = Vec::with_capacity(n);
    let mut logdet_damping = 0.0_f64;
    for entry in per_subject {
        let subject = entry?;
        merit_value += subject.merit;
        let total = theta_gradient.get_or_insert_with(|| vec![0.0; subject.theta_gradient.len()]);
        for (t, a) in total.iter_mut().zip(&subject.theta_gradient) {
            *t += a;
        }
        logdet_damping = logdet_damping.max(subject.logdet_damping);
        eta_gradients.push(subject.eta_gradient);
        models.push(subject.model);
        logdet_gradients.push(subject.logdet_gradient);
    }
    Ok(Evaluation {
        merit: merit_value,
        theta_gradient: theta_gradient.unwrap_or_default(),
        eta_gradients,
        model: models,
        logdet_gradients,
        logdet_damping,
    })
}

/// The damped joint Newton step through the arrow structure: `(H + lambda I) delta = -g` with
/// `H` the model's arrow matrix ([`ModelBlocks`]). Returns `None` when a damped block is not positive definite
/// (the caller raises `lambda`). Also returns the predicted reduction of the *undamped* quadratic
/// model.
fn arrow_step(
    evaluation: &Evaluation,
    model: &[ModelBlocks],
    lambda: f64,
) -> Result<Option<(Vec<f64>, Vec<Vec<f64>>, f64)>> {
    let theta_dim = evaluation.theta_gradient.len();
    let n = model.len();
    // Per-subject damped eta factors, and their contributions to the Schur complement / RHS.
    let mut schur = vec![vec![0.0; theta_dim]; theta_dim];
    let mut rhs: Vec<f64> = evaluation.theta_gradient.iter().map(|g| -g).collect();
    let mut eta_lowers = Vec::with_capacity(n);
    for (blocks, eta_gradient) in model.iter().zip(&evaluation.eta_gradients) {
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
    for ((blocks, eta_gradient), lower) in
        model.iter().zip(&evaluation.eta_gradients).zip(&eta_lowers)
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
                * model.iter().map(|b| b.theta_hessian[c][e]).sum::<f64>();
        }
    }
    for ((blocks, eta_gradient), delta_eta) in
        model.iter().zip(&evaluation.eta_gradients).zip(&delta_etas)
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

    let mut current = evaluate(
        &model,
        population,
        policy,
        config.merit,
        config.logdet_curvature,
        &etas,
    )?;
    counters.trial_evaluations += 1;
    let (mut grad_norm, mut eta_grad_max) = joint_gradient_norm(&current);
    let theta_dim = theta.len();
    let mut secant: Option<Vec<SecantLogDetModel>> = match (config.merit, config.logdet_curvature) {
        (SimultaneousMerit::LaplaceAtCurrentEta, LogDetCurvature::Secant) => Some(
            (0..population.subjects.len())
                .map(|_| SecantLogDetModel::zeros(theta_dim + q))
                .collect(),
        ),
        _ => None,
    };
    let mut secant_updates = 0usize;
    let assemble_model = |evaluation: &Evaluation, secant: &Option<Vec<SecantLogDetModel>>| {
        let mut model: Vec<ModelBlocks> = evaluation
            .model
            .iter()
            .map(|b| ModelBlocks {
                theta_hessian: b.theta_hessian.clone(),
                cross: b.cross.clone(),
                eta_hessian: b.eta_hessian.clone(),
            })
            .collect();
        if let Some(secant) = secant {
            for (blocks, s) in model.iter_mut().zip(secant) {
                s.add_to(blocks, theta_dim);
            }
        }
        model
    };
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
        let curvature = assemble_model(&current, &secant);
        let step = loop {
            match arrow_step(&current, &curvature, lambda)? {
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
                config.logdet_curvature,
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
                // The secant model learns from every finite trial, accepted or not: the exact
                // log-determinant gradient at the trial point is already paid for.
                if let Some(secant) = secant.as_mut() {
                    for (i, s) in secant.iter_mut().enumerate() {
                        let step: Vec<f64> =
                            delta_theta.iter().chain(&delta_etas[i]).copied().collect();
                        let y: Vec<f64> = candidate.logdet_gradients[i]
                            .iter()
                            .zip(&current.logdet_gradients[i])
                            .map(|(a, b)| a - b)
                            .collect();
                        if s.update(&step, &y) {
                            secant_updates += 1;
                        }
                    }
                }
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
        SimultaneousMerit::LaplaceAtCurrentEta => match config.logdet_curvature {
            LogDetCurvature::Excluded => format!(
                "Laplace log-determinant term evaluated at the carried eta, gradient exact via third-order joint derivatives, curvature excluded from the model (largest Cholesky damping {:.1e})",
                current.logdet_damping
            ),
            LogDetCurvature::Exact => format!(
                "Laplace log-determinant term evaluated at the carried eta, gradient and curvature exact via fourth-order joint derivatives (largest Cholesky damping {:.1e})",
                current.logdet_damping
            ),
            LogDetCurvature::Secant => format!(
                "Laplace log-determinant term evaluated at the carried eta, gradient exact via third-order joint derivatives, curvature a per-subject SR1 secant model from gradient differences ({secant_updates} updates applied; largest Cholesky damping {:.1e})",
                current.logdet_damping
            ),
        },
    };
    let curvature_label = match config.merit {
        SimultaneousMerit::JointPenalized => String::new(),
        SimultaneousMerit::LaplaceAtCurrentEta => {
            format!("[logdet_curvature={}]", config.logdet_curvature.label())
        }
    };
    Ok(JointSimultaneousResult {
        optimizer: format!(
            "joint_simultaneous_experimental[{}]{curvature_label}",
            config.merit.label()
        ),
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
            logdet_curvature: LogDetCurvature::Excluded,
        }
    }

    /// `simple_initial` with the ETA_CL/ETA_V covariance set to correlation 0.999 — the study's
    /// `near_singular_omega` fixture, where round 1's curvature-free model needed 136 iterations.
    fn near_singular_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap();
        let covariance = &mut value["scientific_model"]["random_effects"][0]["covariance"];
        let var_cl = covariance[0][0].as_f64().unwrap();
        let var_v = covariance[1][1].as_f64().unwrap();
        let near_singular = 0.999 * (var_cl * var_v).sqrt();
        covariance[0][1] = serde_json::json!(near_singular);
        covariance[1][0] = serde_json::json!(near_singular);
        let model = load_model_package(&serde_json::to_vec(&value).unwrap())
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

    fn run_near_singular(curvature: LogDetCurvature) -> JointSimultaneousResult {
        let (initial, population) = near_singular_fixture();
        fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &JointSimultaneousConfig {
                logdet_curvature: curvature,
                ..config(SimultaneousMerit::LaplaceAtCurrentEta)
            },
        )
        .unwrap()
    }

    /// The tail test shared by the two curvature models: the same fixed point as the
    /// curvature-free run in well under half its iterations. A curvature that changes nothing
    /// fails the iteration bound.
    fn assert_removes_the_tail(with: &JointSimultaneousResult, excluded: &JointSimultaneousResult) {
        eprintln!(
            "excluded: {} iterations, merit {:.8}; {}: {} iterations, merit {:.8}",
            excluded.iterations.len(),
            excluded.merit_value,
            with.optimizer,
            with.iterations.len(),
            with.merit_value
        );
        assert!(excluded.converged, "{:?}", excluded.iterations.last());
        assert!(with.converged, "{:?}", with.iterations.last());
        assert!(
            (with.merit_value - excluded.merit_value).abs() < 1e-6,
            "different fixed points: {} vs {}",
            with.merit_value,
            excluded.merit_value
        );
        assert!(
            2 * with.iterations.len() < excluded.iterations.len(),
            "{} took {} iterations against {} without curvature",
            with.optimizer,
            with.iterations.len(),
            excluded.iterations.len()
        );
    }

    /// Issue #21 round 2, step 1: with the log-determinant's exact curvature in the model, the
    /// linear tail disappears.
    #[test]
    fn exact_logdet_curvature_removes_the_linear_tail_on_near_singular_omega() {
        let excluded = run_near_singular(LogDetCurvature::Excluded);
        let exact = run_near_singular(LogDetCurvature::Exact);
        assert_removes_the_tail(&exact, &excluded);
        assert!(exact.optimizer.ends_with("[logdet_curvature=exact]"));
    }

    /// Issue #21 round 2, step 2: the per-subject SR1 secant model of the same curvature also
    /// removes the tail, with only third-order derivatives.
    #[test]
    fn secant_logdet_curvature_shortens_the_tail_on_near_singular_omega() {
        let excluded = run_near_singular(LogDetCurvature::Excluded);
        let secant = run_near_singular(LogDetCurvature::Secant);
        assert_removes_the_tail(&secant, &excluded);
        assert!(secant.optimizer.ends_with("[logdet_curvature=secant]"));
        assert!(secant.metric.contains("SR1 secant"));
    }

    /// SR1 on a quadratic with a known symmetric (indefinite) Hessian recovers it exactly after
    /// `d` linearly independent steps; a mis-signed or mis-scaled update does not.
    #[test]
    fn sr1_update_recovers_an_indefinite_quadratic_hessian() {
        let h = [[4.0, 1.0, -2.0], [1.0, -3.0, 0.5], [-2.0, 0.5, 1.0]];
        let gradient = |x: &[f64]| -> Vec<f64> {
            (0..3)
                .map(|i| (0..3).map(|j| h[i][j] * x[j]).sum())
                .collect()
        };
        let mut model = SecantLogDetModel::zeros(3);
        let mut x = vec![0.3, -0.7, 1.1];
        for step in [[1.0, 0.0, 0.0], [0.2, 1.0, 0.0], [-0.4, 0.3, 1.0]] {
            let next: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let y: Vec<f64> = gradient(&next)
                .iter()
                .zip(gradient(&x))
                .map(|(a, b)| a - b)
                .collect();
            assert!(model.update(&step, &y));
            x = next;
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (model.matrix[i][j] - h[i][j]).abs() < 1e-10,
                    "B[{i}][{j}] = {} vs {}",
                    model.matrix[i][j],
                    h[i][j]
                );
            }
        }
        // A step already explained by the model leaves it unchanged (the residual is round-off),
        // and a residual orthogonal to the step is skipped rather than divided by zero.
        let step = [0.5, -0.5, 0.25];
        let y: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| h[i][j] * step[j]).sum())
            .collect();
        model.update(&step, &y);
        for i in 0..3 {
            for j in 0..3 {
                assert!((model.matrix[i][j] - h[i][j]).abs() < 1e-10);
            }
        }
        let mut fresh = SecantLogDetModel::zeros(3);
        assert!(!fresh.update(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]));
        assert!(fresh.matrix.iter().flatten().all(|v| *v == 0.0));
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
