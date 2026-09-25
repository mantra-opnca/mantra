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
//! adds its exact fourth-order blocks (`subject_half_logdet_jet_at`) or a per-subject SR1 secant
//! of them. The step is controlled by [`JointStepControl`]: round 1's Levenberg–Marquardt
//! `lambda·I` damping adapted from the actual/predicted reduction ratio, or (round 2, step 3) a
//! Steihaug–Toint trust region on the joint space — tCG against the arrow operator
//! ([`JointArrowOperator`], whose matvec is block products), preconditioned by the block-Jacobi
//! metric of that same arrow matrix (one `q x q` solve per subject), with `fit_rtr`'s radius
//! rule. Every per-subject factorization is `q x q`; the `N q` latent block is never assembled.

#![allow(clippy::type_complexity, clippy::needless_range_loop)]

use std::collections::BTreeMap;

use mantra_data::SegmentedPopulation;
use mantra_engine::{evaluate_population, solve_cholesky};
use mantra_information::{
    subject_half_logdet_and_gradient_at, subject_half_logdet_jet_at, subject_joint_blocks_at,
    OmegaPrecomputedDerivatives, SubjectJointBlocks,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{
    cholesky, cholesky_with_damping_floor, ExecutableModelPlan, RuntimePolicy, ScientificModel,
};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::rtr::{steihaug_toint_tcg_with, update_trust_region_radius};
use crate::{
    apply_coordinates, finalize_result, read_coordinates, FitConfig, FitIteration, FitResult,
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

/// How the joint step is controlled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointStepControl {
    /// Round 1: `(H + lambda I) delta = -g`, `lambda` raised ×4 on a rejected trial (and ×10
    /// until every damped block factors), lowered ÷3 on a well-predicted one.
    LevenbergMarquardt,
    /// Round 2, step 3: Steihaug–Toint truncated CG on the joint space against the arrow
    /// operator, in the block-Jacobi metric of the model's arrow matrix, with `fit_rtr`'s
    /// radius rule (`update_trust_region_radius`, radius floor 1e-12, ceiling 100, bounded
    /// resets before reporting a collapse). Negative curvature is followed to the boundary
    /// instead of being damped away.
    TrustRegion,
}

impl JointStepControl {
    fn label(self) -> &'static str {
        match self {
            Self::LevenbergMarquardt => "levenberg_marquardt",
            Self::TrustRegion => "trust_region",
        }
    }
}

/// The metric `JointStepControl::TrustRegion`'s Steihaug-Toint solve is preconditioned with. A
/// no-op under `JointStepControl::LevenbergMarquardt`, whose `arrow_step` already forms the exact
/// Schur complement unconditionally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustRegionMetric {
    /// Round 2, step 3's model, and the default: the summed `theta`-`theta` block and each
    /// subject's `eta`-`eta` block, factored completely independently — the `theta`-`eta`
    /// coupling (`cross`) is never read.
    BlockJacobi,
    /// Round 3's information-geometry candidate for Tier 2's convergence-budget gap (issue #21):
    /// the `theta`-`theta` block corrected to the block's Schur complement,
    /// `Σ_i (theta_hessian_i − cross_i · eta_hessian_i⁻¹ · cross_iᵀ)` — the same correction
    /// `arrow_step`'s `LevenbergMarquardt` path already computes exactly every iteration, applied
    /// here to the metric instead. Each subject's `eta`-`eta` block stays untouched (correcting it
    /// too would require a block-triangular/constraint preconditioner, which needs MINRES/GMRES,
    /// not Steihaug-Toint CG). Not automatically positive definite merely because both blocks it's
    /// built from are — floored the same way `BlockJacobi`'s blocks already are.
    ///
    /// **Measured, and it does not help**: on Tier 2's known-slow replicates (round 2's smoke
    /// run, seed 20260910, replicates 0/6/8), this needs equal or *more* outer iterations than
    /// `BlockJacobi` on every one tested, including both known-converged controls (replicates 5
    /// and 10: 26→42 and 25→27 iterations respectively), with no case reaching convergence where
    /// `BlockJacobi` did not. Floor damping is not uniformly worse (lower on some replicates,
    /// higher on others — both metrics already need extreme damping, 1e12-1e31, at this fixture's
    /// hardest points), so heavy-damping degradation alone does not explain it. The likely reason:
    /// this correction is exact only when `eta` sits at its conditional mode (that is what makes
    /// it a true Schur complement of the marginal curvature); `LaplaceAtCurrentEta`'s whole premise
    /// is that `eta` does *not* re-converge every trial, so the correction is formed off-mode,
    /// where it is not the marginal curvature and can inject a misleading direction rather than a
    /// helpful one — unlike `arrow_step`, which uses the identical formula only to solve for the
    /// exact step (never to precondition an iterative one), so a locally wrong curvature estimate
    /// there is corrected by the direct solve itself rather than compounding across tCG iterations.
    /// Kept reachable for comparison, not promoted to a default or a production candidate.
    SchurCorrected,
}

impl TrustRegionMetric {
    fn label(self) -> &'static str {
        match self {
            Self::BlockJacobi => "block_jacobi",
            Self::SchurCorrected => "schur_corrected",
        }
    }
}

/// Issue #21 round 5, a robustness measure (not a convergence fix — see
/// `validation/joint_simultaneous_step/README.md` §11): a single step can be *accepted* because the
/// aggregate `rho` looks fine while one subject's own `eta_i` overshoots into a near-flat curvature
/// direction, since nothing before this checked any individual subject's own step. Mirrors the
/// per-subject step cap and per-subject accept/reject rule `mantra-engine`'s own conditional-mode
/// search already uses (`trust_region_eta_search`/`damped_newton_eta_search`,
/// `crates/mantra-engine/src/lib.rs`) — the reason RTR itself never exhibits this failure. Measured
/// (§11) to reliably bound every subject's own eta gradient (no more runaway to non-physical values
/// on any replicate tested, vs. up to `~1e16` disabled) but to *not* reliably restore full
/// convergence on Tier 2's known joint-only failures — once a subject's own gradient is at the
/// ceiling, the fit is often stuck there rather than finding a corrective direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerSubjectSafeguard {
    /// Rounds 2-4 behavior, unchanged: no per-subject step cap, no per-subject acceptance check.
    Disabled,
    /// Round 5: caps each subject's own eta step to [`PER_SUBJECT_ETA_STEP_CAP`] (raw Euclidean
    /// norm) after the step is solved, and rejects an otherwise-accepted step if any subject's own
    /// eta gradient norm at the candidate exceeds [`ETA_GRADIENT_CEILING`] and is no smaller than
    /// it already was.
    Enabled,
}

impl PerSubjectSafeguard {
    fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Enabled => "enabled",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointSimultaneousConfig {
    pub fit: FitConfig,
    pub merit: SimultaneousMerit,
    pub eta_initialization: EtaInitialization,
    pub logdet_curvature: LogDetCurvature,
    pub step_control: JointStepControl,
    pub trust_region_metric: TrustRegionMetric,
    pub per_subject_safeguard: PerSubjectSafeguard,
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
    /// comparison with a marginal fit; not what the method optimized). Equal to `fit.objective`;
    /// kept as its own field for the study's existing report/plot scripts.
    pub marginal_objective_at_reconverged_modes: f64,
    /// The final `theta` re-evaluated as an ordinary [`FitResult`] (modes re-converged,
    /// `converged` here is the joint method's own flag, not this re-evaluation's): what
    /// `estimate_parameter_uncertainty` and every calibration-ladder harness function consume,
    /// so this method can be dropped into the ladder's replicate loop like any `OptimizerKind`
    /// (issue #21 round 2, step 4). Its own `optimizer`/`metric` describe the marginal
    /// re-evaluation, not the joint method that produced the point — read this struct's own
    /// `optimizer`/`metric` for that.
    pub fit: FitResult,
    pub converged: bool,
    pub iterations: Vec<FitIteration>,
    /// Per recorded iteration: the Levenberg–Marquardt damping under
    /// `JointStepControl::LevenbergMarquardt`, the trust-region radius (also in the trace's
    /// `trust_region_radius`) under `TrustRegion`.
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
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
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

/// A one-shot post-hoc safety clip on a subject's own eta step, independent of whatever
/// trust-region/damping machinery produced it. Reuses the bound `crates/mantra-engine`'s per-subject
/// Newton/trust-region eta search already uses for the same standard-normal-scale `eta` quantity
/// (`DAMPED_NEWTON_RADIUS_MAX`/`DELTA_MAX`, `crates/mantra-engine/src/lib.rs:3169-3170,3289-3291`).
/// Issue #21 round 4 found a single joint step can be accepted in aggregate while sending one
/// subject's `eta_i` into a near-flat curvature direction the shared trust-region metric doesn't
/// see; round 5 adds this cap under [`PerSubjectSafeguard::Enabled`]. Measured in the raw Euclidean
/// norm, not the metric's own norm: the runaway direction is exactly where that subject's own
/// metric block is small/ill-scaled, so a metric-weighted cap would inherit the same blindness that
/// let the bad step through in the first place.
const PER_SUBJECT_ETA_STEP_CAP: f64 = 100.0;

/// Per-subject acceptance backstop (issue #21 round 5, [`PerSubjectSafeguard::Enabled`]): a step
/// that leaves any subject's own eta gradient norm both above this floor *and* no smaller than it
/// already was is flagged as disagreement, regardless of the aggregate step — a ratchet, not a hard
/// wall: once a subject's gradient is already above the floor, a step that reduces it (correcting
/// toward the mode) is always allowed, only further escalation is blocked, so the safeguard cannot
/// itself strand the fit at a point it has no legal move out of. Calibrated against Tier 2's own
/// known traces (`joint_simultaneous::tests`): every known-converged replicate's per-subject eta
/// gradient stays in ordinary double digits en route to its own conditional mode; every known
/// joint-only failure's diverges well past this, whether via a single 1-2-order-of-magnitude jump or
/// a slow geometric walk compounding over many accepted steps (both patterns measured directly).
const ETA_GRADIENT_CEILING: f64 = 200.0;

/// Rescales `eta`'s own slice down to [`PER_SUBJECT_ETA_STEP_CAP`] in place, preserving direction,
/// when it exceeds the cap. A no-op otherwise.
fn clip_subject_eta_step(eta: &mut [f64], cap: f64) {
    let norm = eta.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > cap {
        let scale = cap / norm;
        for v in eta.iter_mut() {
            *v *= scale;
        }
    }
}

/// The damped joint Newton step through the arrow structure: `(H + lambda I) delta = -g` with
/// `H` the model's arrow matrix ([`ModelBlocks`]). Returns `None` when a damped block is not positive definite
/// (the caller raises `lambda`). Also returns the predicted reduction of the *undamped* quadratic
/// model.
fn arrow_step(
    evaluation: &Evaluation,
    model: &[ModelBlocks],
    lambda: f64,
    per_subject_safeguard: PerSubjectSafeguard,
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
    if per_subject_safeguard == PerSubjectSafeguard::Enabled {
        for delta_eta in &mut delta_etas {
            clip_subject_eta_step(delta_eta, PER_SUBJECT_ETA_STEP_CAP);
        }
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

/// The model's arrow matrix over `[theta; eta_1; ...; eta_N]` as a matrix-free operator:
/// `y_theta = Σ_i (H_θθ,i v_theta + C_iᵀ v_ηi)`, `y_ηi = C_i v_theta + H_ηη,i v_ηi` — block
/// products only, nothing assembled beyond the per-subject blocks it already holds.
struct JointArrowOperator<'a> {
    theta_dim: usize,
    model: &'a [ModelBlocks],
}

impl JointArrowOperator<'_> {
    fn eta_dim(&self) -> usize {
        self.model.first().map_or(0, |b| b.eta_hessian.len())
    }
}

impl MatrixFreeOperator for JointArrowOperator<'_> {
    fn dimension(&self) -> usize {
        self.theta_dim + self.model.len() * self.eta_dim()
    }

    fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let (t, q) = (self.theta_dim, self.eta_dim());
        if vector.len() != self.dimension() {
            return Err(MantraError::Validation(format!(
                "joint arrow operator expects dimension {}, got {}",
                self.dimension(),
                vector.len()
            )));
        }
        let mut out = vec![0.0; vector.len()];
        let v_theta = &vector[..t];
        for (i, blocks) in self.model.iter().enumerate() {
            let v_eta = &vector[t + i * q..t + (i + 1) * q];
            for c in 0..t {
                let mut value = 0.0;
                for e in 0..t {
                    value += blocks.theta_hessian[c][e] * v_theta[e];
                }
                for k in 0..q {
                    value += blocks.cross[c][k] * v_eta[k];
                }
                out[c] += value;
            }
            for k in 0..q {
                let mut value = 0.0;
                for c in 0..t {
                    value += blocks.cross[c][k] * v_theta[c];
                }
                for l in 0..q {
                    value += blocks.eta_hessian[k][l] * v_eta[l];
                }
                out[t + i * q + k] = value;
            }
        }
        Ok(out)
    }
}

/// The metric of the model's arrow matrix used to precondition `steihaug_toint_tcg_with` — either
/// block-Jacobi or Schur-corrected per [`TrustRegionMetric`], both Cholesky-floored to positive
/// definiteness. `G = L Lᵀ` per block, so the inner product is `(Lᵀa)·(Lᵀb)` and never assembles
/// `G`.
struct BlockJacobiMetric {
    theta_lower: Vec<Vec<f64>>,
    eta_lowers: Vec<Vec<Vec<f64>>>,
    /// Largest diagonal damping any block needed to factor (`0.0` when all were positive
    /// definite as given).
    damping: f64,
}

fn transpose_apply(lower: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    let n = lower.len();
    (0..n)
        .map(|j| (j..n).map(|i| lower[i][j] * x[i]).sum())
        .collect()
}

impl BlockJacobiMetric {
    fn new(
        model: &[ModelBlocks],
        theta_dim: usize,
        metric_kind: TrustRegionMetric,
    ) -> Result<Self> {
        let mut damping = 0.0_f64;
        // Each subject's eta-eta block is needed first under `SchurCorrected`, to solve
        // `eta_hessian_i^-1 * cross_i` for the theta-theta correction below.
        let mut eta_lowers = Vec::with_capacity(model.len());
        for blocks in model {
            let q = blocks.eta_hessian.len();
            let mut symmetric = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..q {
                    symmetric[k][l] = 0.5 * (blocks.eta_hessian[k][l] + blocks.eta_hessian[l][k]);
                }
            }
            let mut block_damping = 0.0_f64;
            eta_lowers.push(cholesky_with_damping_floor(&symmetric, &mut block_damping)?);
            damping = damping.max(block_damping);
        }
        let mut theta_block = vec![vec![0.0; theta_dim]; theta_dim];
        for (blocks, eta_lower) in model.iter().zip(&eta_lowers) {
            for c in 0..theta_dim {
                for e in 0..theta_dim {
                    theta_block[c][e] +=
                        0.5 * (blocks.theta_hessian[c][e] + blocks.theta_hessian[e][c]);
                }
            }
            if metric_kind == TrustRegionMetric::SchurCorrected {
                // The Schur complement of this subject's arrow block:
                // `theta_hessian - cross * eta_hessian^-1 * crossᵀ`, mirroring `arrow_step`'s
                // exact correction (`crate::joint_simultaneous::arrow_step`) but applied to the
                // metric rather than the step itself.
                for c in 0..theta_dim {
                    let h_inv_cross_c = solve_cholesky(eta_lower, &blocks.cross[c])?;
                    for e in 0..theta_dim {
                        theta_block[c][e] -= blocks.cross[e]
                            .iter()
                            .zip(&h_inv_cross_c)
                            .map(|(a, b)| a * b)
                            .sum::<f64>();
                    }
                }
            }
        }
        let mut block_damping = 0.0_f64;
        let theta_lower = cholesky_with_damping_floor(&theta_block, &mut block_damping)?;
        damping = damping.max(block_damping);
        Ok(Self {
            theta_lower,
            eta_lowers,
            damping,
        })
    }

    fn theta_dim(&self) -> usize {
        self.theta_lower.len()
    }

    fn eta_dim(&self) -> usize {
        self.eta_lowers.first().map_or(0, |l| l.len())
    }

    fn inner(&self, a: &[f64], b: &[f64]) -> f64 {
        let (t, q) = (self.theta_dim(), self.eta_dim());
        let mut total = transpose_apply(&self.theta_lower, &a[..t])
            .iter()
            .zip(transpose_apply(&self.theta_lower, &b[..t]))
            .map(|(x, y)| x * y)
            .sum::<f64>();
        for (i, lower) in self.eta_lowers.iter().enumerate() {
            let range = t + i * q..t + (i + 1) * q;
            total += transpose_apply(lower, &a[range.clone()])
                .iter()
                .zip(transpose_apply(lower, &b[range]))
                .map(|(x, y)| x * y)
                .sum::<f64>();
        }
        total
    }

    fn precondition(&self, v: &[f64]) -> Result<Vec<f64>> {
        let (t, q) = (self.theta_dim(), self.eta_dim());
        let mut out = solve_cholesky(&self.theta_lower, &v[..t])?;
        for (i, lower) in self.eta_lowers.iter().enumerate() {
            out.extend(solve_cholesky(lower, &v[t + i * q..t + (i + 1) * q])?);
        }
        Ok(out)
    }
}

/// One trust-region step on the joint space: tCG against the arrow operator in `metric_kind`'s
/// metric. Returns `(delta_theta, delta_etas, predicted reduction, hit_boundary, metric step
/// norm, metric damping)`.
fn trust_region_step(
    evaluation: &Evaluation,
    model: &[ModelBlocks],
    delta: f64,
    metric_kind: TrustRegionMetric,
    per_subject_safeguard: PerSubjectSafeguard,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, f64, bool, f64, f64)> {
    let theta_dim = evaluation.theta_gradient.len();
    let q = evaluation.eta_gradients.first().map_or(0, |g| g.len());
    let operator = JointArrowOperator { theta_dim, model };
    let metric = BlockJacobiMetric::new(model, theta_dim, metric_kind)?;
    let gradient: Vec<f64> = evaluation
        .theta_gradient
        .iter()
        .chain(evaluation.eta_gradients.iter().flatten())
        .copied()
        .collect();
    let grad_riemann = metric.precondition(&gradient)?;
    let grad_norm = metric.inner(&grad_riemann, &grad_riemann).abs().sqrt();
    // `fit_rtr`'s inexactness rule: superlinear forcing, relative to the metric gradient norm.
    let cg_tolerance = (grad_norm.sqrt() * 0.1).min(0.1) * grad_norm;
    let (mut step, hit_boundary) = steihaug_toint_tcg_with(
        &|a, b| metric.inner(a, b),
        &|v| metric.precondition(v),
        &gradient,
        &operator,
        delta,
        cg_tolerance,
    )?;
    if per_subject_safeguard == PerSubjectSafeguard::Enabled {
        for i in 0..model.len() {
            let range = theta_dim + i * q..theta_dim + (i + 1) * q;
            clip_subject_eta_step(&mut step[range], PER_SUBJECT_ETA_STEP_CAP);
        }
    }
    let h_step = operator.apply(&step)?;
    let g_dot: f64 = gradient.iter().zip(&step).map(|(g, d)| g * d).sum();
    let h_form: f64 = step.iter().zip(&h_step).map(|(d, h)| d * h).sum();
    let step_norm = metric.inner(&step, &step).abs().sqrt();
    let delta_theta = step[..theta_dim].to_vec();
    let delta_etas: Vec<Vec<f64>> = (0..model.len())
        .map(|i| step[theta_dim + i * q..theta_dim + (i + 1) * q].to_vec())
        .collect();
    Ok((
        delta_theta,
        delta_etas,
        -g_dot - 0.5 * h_form,
        hit_boundary,
        step_norm,
        metric.damping,
    ))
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
    mantra_engine::reject_population_mixture_for_fitting(
        initial,
        "fit_joint_simultaneous_experimental",
    )?;
    // Issue #210: this optimizer's own theta assembly (`subject_joint_blocks_at`,
    // `subject_half_logdet_and_gradient_at`/`subject_half_logdet_jet_at`) is now fully
    // free-coordinate-aware, closing out the #199 follow-up for `JointSimultaneous`. A held-zero
    // Omega group stays out of scope for population-level fitting generally (not a
    // `JointSimultaneous`-specific limitation) — the deterministic-boundary engine support is
    // one-compartment-kernel-only (`mantra_engine::held_zero_eta`); every optimizer shares this
    // same boundary via `OmegaPrecomputedDerivatives::for_omega`'s own central rejection, and this
    // explicit check just fails fast with a clean, named error instead of three calls deep.
    // Occasion-level (Pi) holds never reach this function at all —
    // `reject_occasion_level_random_effects` above already rejects any occasion-level
    // random-effect block outright.
    initial.reject_held_zero_omega("fit_joint_simultaneous_experimental")?;
    crate::validate_fixed_effect_metric("fit_joint_simultaneous_experimental", &config.fit)?;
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
    let mut delta = fit.initial_step.max(1.0);
    let delta_max = 100.0;
    let delta_min = 1e-12;
    let mut delta_before_stall = delta;
    let mut resets_since_last_accept = 0usize;
    let mut metric_damping_max = 0.0_f64;
    let mut trace = Vec::with_capacity(fit.max_iterations);
    let mut dampings = Vec::with_capacity(fit.max_iterations);
    let mut eta_gradient_norms = Vec::with_capacity(fit.max_iterations);
    let mut converged = grad_norm < fit.gradient_tolerance;
    let control_value = |lambda: f64, delta: f64| match config.step_control {
        JointStepControl::LevenbergMarquardt => lambda,
        JointStepControl::TrustRegion => delta,
    };

    for iteration in 0..fit.max_iterations {
        if converged {
            trace.push(FitIteration {
                iteration,
                objective: current.merit,
                gradient_norm: grad_norm,
                step: 0.0,
                trust_region_radius: match config.step_control {
                    JointStepControl::LevenbergMarquardt => None,
                    JointStepControl::TrustRegion => Some(delta),
                },
                rejection_reason: Some(IterationRejectionReason::AlreadyConverged),
                used_curvature_fallback: None,
                rejection_detail: None,
            });
            dampings.push(control_value(lambda, delta));
            eta_gradient_norms.push(eta_grad_max);
            break;
        }
        let curvature = assemble_model(&current, &secant);
        let radius_this_iteration = delta;
        let (delta_theta, delta_etas, predicted, hit_boundary, metric_step_norm) = match config
            .step_control
        {
            JointStepControl::LevenbergMarquardt => {
                // Raise the damping until every damped block factors.
                let step = loop {
                    match arrow_step(&current, &curvature, lambda, config.per_subject_safeguard)? {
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
                (step.0, step.1, step.2, false, 0.0)
            }
            JointStepControl::TrustRegion => {
                let (delta_theta, delta_etas, predicted, hit_boundary, step_norm, damping) =
                    trust_region_step(
                        &current,
                        &curvature,
                        delta,
                        config.trust_region_metric,
                        config.per_subject_safeguard,
                    )?;
                metric_damping_max = metric_damping_max.max(damping);
                (delta_theta, delta_etas, predicted, hit_boundary, step_norm)
            }
        };
        let step_norm = (delta_theta.iter().map(|d| d * d).sum::<f64>()
            + delta_etas.iter().flatten().map(|d| d * d).sum::<f64>())
        .sqrt();
        let mut candidate_theta: Vec<f64> =
            theta.iter().zip(&delta_theta).map(|(t, d)| t + d).collect();
        crate::canonicalize_fixed_coordinates(&model, &mut candidate_theta);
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
        let mut rho: Option<f64> = None;
        let mut rejection_reason = None;
        let mut rejection_detail: Option<String> = None;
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
                // Issue #21 round 4's mechanism: a step can improve the population's summed merit
                // while one subject's own `eta` overshoots into a near-flat curvature direction —
                // and *because* that direction is near-flat, the subject's own merit barely moves
                // (that is what "near-flat" means), so a merit-regression check can't see it
                // (measured directly: it caught the mechanism on only 2/5 known joint-only
                // failures). A single-step relative-growth check doesn't reliably work either: on
                // some replicates the divergence is a single 1-2-order-of-magnitude jump, but on
                // others it's a slow geometric walk where each individual accepted step only grows
                // a subject's own eta gradient by a modest 1.5-5x (nearly identical, small aggregate
                // improvement each time), compounding over dozens of iterations into the same
                // astronomical values without any single step exceeding a relative-growth
                // threshold (measured directly on replicates 6/23/90). What both patterns share is
                // the absolute destination: no subject's own eta gradient norm on this fixture's
                // known-converged replicates ever needs to exceed ordinary double digits en route to
                // its own conditional mode. Flag a candidate that leaves any subject's own eta
                // gradient above a flat ceiling, regardless of how it got there.
                let subject_disagreement = config.per_subject_safeguard
                    == PerSubjectSafeguard::Enabled
                    && current
                        .eta_gradients
                        .iter()
                        .zip(&candidate.eta_gradients)
                        .any(|(c, d)| {
                            let current_norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
                            let candidate_norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                            candidate_norm > current_norm.max(ETA_GRADIENT_CEILING)
                        });
                let ratio = if predicted.abs() > 1e-14 {
                    actual / predicted
                } else if actual > 0.0 {
                    1.0
                } else {
                    0.0
                };
                if subject_disagreement {
                    // Leave `rho` at `None`: a step judged unsafe at the per-subject level must not
                    // be allowed to grow the trust-region radius, even if the aggregate ratio was
                    // large (mirrors `fit_rtr`'s `SubjectEvaluationDropout` treatment).
                    rejection_reason = Some(IterationRejectionReason::SubjectStepDisagreement);
                    lambda = (lambda * 4.0).min(1e12);
                } else {
                    rho = Some(ratio);
                    if ratio > 1e-4 {
                        accepted = true;
                        model = candidate_model;
                        coordinates = candidate_coords;
                        theta = candidate_theta;
                        etas = candidate_etas;
                        current = candidate;
                        let norms = joint_gradient_norm(&current);
                        grad_norm = norms.0;
                        eta_grad_max = norms.1;
                        if ratio > 0.75 {
                            lambda = (lambda / 3.0).max(1e-12);
                        }
                    } else {
                        rejection_reason = Some(IterationRejectionReason::PoorModelAgreement);
                        lambda = (lambda * 4.0).min(1e12);
                    }
                }
            }
            other => {
                rejection_detail = Some(match other {
                    Err(error) => crate::rejection_detail(&error),
                    Ok(_) => "the candidate's merit is not finite".to_string(),
                });
                rejection_reason = Some(IterationRejectionReason::CandidateEvaluationError);
                lambda = (lambda * 4.0).min(1e12);
            }
        }
        let mut collapsed = false;
        if config.step_control == JointStepControl::TrustRegion {
            let radius_update = update_trust_region_radius(
                delta,
                delta_before_stall,
                resets_since_last_accept,
                rho,
                hit_boundary,
                metric_step_norm,
                accepted,
                delta_min,
                delta_max,
            );
            delta = radius_update.delta;
            resets_since_last_accept = radius_update.resets_since_last_accept;
            if accepted {
                delta_before_stall = delta;
            }
            if radius_update.collapsed {
                rejection_reason = Some(IterationRejectionReason::TrustRegionCollapsed);
                collapsed = true;
            }
        }
        trace.push(FitIteration {
            iteration,
            objective: current.merit,
            gradient_norm: grad_norm,
            step: if accepted { step_norm } else { 0.0 },
            trust_region_radius: match config.step_control {
                JointStepControl::LevenbergMarquardt => None,
                JointStepControl::TrustRegion => Some(radius_this_iteration),
            },
            rejection_reason: if accepted { None } else { rejection_reason },
            used_curvature_fallback: None,
            rejection_detail: if accepted { None } else { rejection_detail },
        });
        dampings.push(control_value(lambda, delta));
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
        if collapsed {
            break;
        }
    }

    // Post hoc: where the marginal objective and the conditional modes are at the final theta,
    // as an ordinary `FitResult` (`finalize_result` re-converges every mode itself).
    let empty_exclusions: BTreeMap<mantra_types::SubjectId, mantra_engine::SubjectFailure> =
        BTreeMap::new();
    let marginal_fit = finalize_result(
        ("joint_simultaneous_marginal_reevaluation", "LaplaceContinuous at the joint method's final theta, every conditional mode re-converged (issue #21 round 2, step 4)"),
        model.clone(),
        population,
        policy,
        fit,
        converged,
        // The joint method's own outer-iteration trace, so `fit.iterations.len()` reflects the
        // simultaneous step's iteration count (not RTR's, which never ran) -- this is what makes
        // the calibration-ladder harness's `"iterations"` field meaningful for this arm.
        trace.clone(),
        &empty_exclusions,
        None,
        None,
    )?;
    let marginal_objective = marginal_fit.objective;
    let mut final_eta_distance_to_modes: f64 = 0.0;
    for (subject, eta) in population.subjects.iter().zip(&etas) {
        if let Some(mode) = marginal_fit
            .population_evaluation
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
    let boundary_diagnostics = marginal_fit.boundary_diagnostics.clone();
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
    let control_note = match config.step_control {
        JointStepControl::LevenbergMarquardt => {
            "damped joint Newton (Levenberg-Marquardt) over (theta, eta_1..N) through the arrow structure".to_string()
        }
        JointStepControl::TrustRegion => format!(
            "Steihaug-Toint trust region over (theta, eta_1..N): tCG against the arrow operator in its {} metric (largest metric block damping {metric_damping_max:.1e}), fit_rtr's radius rule",
            config.trust_region_metric.label()
        ),
    };
    let mut step_control_label = match config.step_control {
        JointStepControl::LevenbergMarquardt => config.step_control.label().to_string(),
        JointStepControl::TrustRegion => format!(
            "{}[trust_region_metric={}]",
            config.step_control.label(),
            config.trust_region_metric.label()
        ),
    };
    if config.per_subject_safeguard == PerSubjectSafeguard::Enabled {
        step_control_label.push_str(&format!(
            "[per_subject_safeguard={}]",
            config.per_subject_safeguard.label()
        ));
    }
    Ok(JointSimultaneousResult {
        optimizer: format!(
            "joint_simultaneous_experimental[{}]{curvature_label}[{step_control_label}]",
            config.merit.label(),
        ),
        metric: format!(
            "{control_note}, merit {}: {}; eta initialized at {}; every trial scored WITHOUT re-converging eta",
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
        fit: marginal_fit,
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
            step_control: JointStepControl::LevenbergMarquardt,
            trust_region_metric: TrustRegionMetric::BlockJacobi,
            per_subject_safeguard: PerSubjectSafeguard::Disabled,
        }
    }

    /// Issue #21 round 2, step 3. (a) The arrow operator and the block-Jacobi preconditioner
    /// against a dense assembly of the same blocks, at the initial point (where `J`'s arrow
    /// matrix is *not* positive definite in `theta` — the metric's floor has to act). (b) At the
    /// converged point, where it is, the trust-region step with an unconstraining radius is the
    /// exact Newton step the damped arrow solve returns as `lambda → 0`. A wrong operator or
    /// preconditioner fails one or both.
    #[test]
    fn trust_region_step_equals_the_undamped_newton_step_when_unconstrained() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        let fitted = fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &policy,
            &JointSimultaneousConfig {
                logdet_curvature: LogDetCurvature::Secant,
                ..config(SimultaneousMerit::LaplaceAtCurrentEta)
            },
        )
        .unwrap();
        assert!(fitted.converged);
        let fitted_plan = apply_coordinates(
            &initial,
            &theta_order_to_coordinates(
                &read_coordinates(&initial).unwrap(),
                &read_coordinates(
                    &load_model_package(
                        &serde_json::to_vec(&serde_json::json!({
                            "schema_version": "mantra.model-package/v1alpha5",
                            "scientific_model": fitted.model,
                            "data_bindings": [], "capability_requirements": [], "extensions": {}
                        }))
                        .unwrap(),
                    )
                    .unwrap()
                    .package
                    .compile()
                    .unwrap(),
                )
                .unwrap()
                .to_theta_order_vec(),
            ),
        )
        .unwrap();
        let fitted_etas: Vec<Vec<f64>> = fitted.etas.iter().map(|(_, eta)| eta.clone()).collect();
        let initial_etas: Vec<Vec<f64>> = {
            let evaluation = evaluate_population(&initial, &population, &policy).unwrap();
            population
                .subjects
                .iter()
                .map(|subject| {
                    evaluation
                        .subjects
                        .iter()
                        .find(|s| s.subject == subject.subject)
                        .unwrap()
                        .eta
                        .clone()
                })
                .collect()
        };
        let theta_dim = read_coordinates(&initial)
            .unwrap()
            .to_theta_order_vec()
            .len();
        let q = initial.eta_dimension();
        let n = population.subjects.len();
        let dim = theta_dim + n * q;

        // (a) Dense cross-check at the initial point.
        let at_start = evaluate(
            &initial,
            &population,
            &policy,
            SimultaneousMerit::LaplaceAtCurrentEta,
            LogDetCurvature::Excluded,
            &initial_etas,
        )
        .unwrap();
        let mut dense = vec![vec![0.0; dim]; dim];
        for (i, blocks) in at_start.model.iter().enumerate() {
            for c in 0..theta_dim {
                for e in 0..theta_dim {
                    dense[c][e] += blocks.theta_hessian[c][e];
                }
                for k in 0..q {
                    dense[c][theta_dim + i * q + k] = blocks.cross[c][k];
                    dense[theta_dim + i * q + k][c] = blocks.cross[c][k];
                }
            }
            for k in 0..q {
                for l in 0..q {
                    dense[theta_dim + i * q + k][theta_dim + i * q + l] = blocks.eta_hessian[k][l];
                }
            }
        }
        let operator = JointArrowOperator {
            theta_dim,
            model: &at_start.model,
        };
        assert_eq!(operator.dimension(), dim);
        let v: Vec<f64> = (0..dim).map(|i| 0.3 - 0.07 * i as f64).collect();
        let got = operator.apply(&v).unwrap();
        for i in 0..dim {
            let want: f64 = (0..dim).map(|j| dense[i][j] * v[j]).sum();
            assert!(
                (got[i] - want).abs() < 1e-9 * want.abs().max(1.0),
                "row {i}: {} vs {want}",
                got[i]
            );
        }
        let metric =
            BlockJacobiMetric::new(&at_start.model, theta_dim, TrustRegionMetric::BlockJacobi)
                .unwrap();
        // `G` is block-diagonal, so `<a, G^-1 b>_G = a·b` for every `a`, `b`: precondition and
        // inner are inverses of each other.
        let w: Vec<f64> = (0..dim).map(|i| ((i * 3) as f64).sin()).collect();
        let g_inv_w = metric.precondition(&w).unwrap();
        let recovered = metric.inner(&v, &g_inv_w);
        let direct: f64 = v.iter().zip(&w).map(|(a, b)| a * b).sum();
        assert!((recovered - direct).abs() < 1e-9 * direct.abs().max(1.0));
        assert!(
            metric.damping > 0.0,
            "the initial theta block should need the floor"
        );

        // (b) Newton-step equality at the converged point.
        let at_end = evaluate(
            &fitted_plan,
            &population,
            &policy,
            SimultaneousMerit::LaplaceAtCurrentEta,
            LogDetCurvature::Excluded,
            &fitted_etas,
        )
        .unwrap();
        let (lm_theta, lm_etas, lm_predicted) =
            arrow_step(&at_end, &at_end.model, 1e-12, PerSubjectSafeguard::Disabled)
                .unwrap()
                .expect("J's arrow matrix is positive definite at the fitted point");
        // tCG to machine tolerance (the production forcing rule truncates relative to the
        // gradient norm, which is what makes the trust-region step cheap, not what is tested).
        let operator = JointArrowOperator {
            theta_dim,
            model: &at_end.model,
        };
        let metric =
            BlockJacobiMetric::new(&at_end.model, theta_dim, TrustRegionMetric::BlockJacobi)
                .unwrap();
        assert_eq!(metric.damping, 0.0);
        let gradient: Vec<f64> = at_end
            .theta_gradient
            .iter()
            .chain(at_end.eta_gradients.iter().flatten())
            .copied()
            .collect();
        let (step, hit_boundary) = steihaug_toint_tcg_with(
            &|a, b| metric.inner(a, b),
            &|v| metric.precondition(v),
            &gradient,
            &operator,
            1e6,
            1e-14,
        )
        .unwrap();
        assert!(!hit_boundary);
        let newton: Vec<f64> = lm_theta
            .iter()
            .chain(lm_etas.iter().flatten())
            .copied()
            .collect();
        let scale = newton.iter().map(|d| d * d).sum::<f64>().sqrt();
        for (i, (a, b)) in newton.iter().zip(&step).enumerate() {
            assert!(
                (a - b).abs() < 1e-6 * scale,
                "step[{i}]: newton {a} vs tcg {b}"
            );
        }
        let h_step = operator.apply(&step).unwrap();
        let predicted = -gradient.iter().zip(&step).map(|(g, d)| g * d).sum::<f64>()
            - 0.5 * step.iter().zip(&h_step).map(|(d, h)| d * h).sum::<f64>();
        assert!((lm_predicted - predicted).abs() < 1e-6 * lm_predicted.abs().max(1e-300));
        // And the production step at a large radius is at least the same direction.
        let (tr_theta, _, _, hit, _, _) = trust_region_step(
            &at_end,
            &at_end.model,
            1e6,
            TrustRegionMetric::BlockJacobi,
            PerSubjectSafeguard::Disabled,
        )
        .unwrap();
        assert!(!hit);
        let dot: f64 = tr_theta.iter().zip(&lm_theta).map(|(a, b)| a * b).sum();
        assert!(dot > 0.0);
    }

    /// The trust-region control reaches the same fixed point as the Levenberg–Marquardt control
    /// under the secant curvature, with a monotone merit trace and the radius recorded.
    #[test]
    fn trust_region_control_converges_to_the_same_fixed_point_as_lm() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        let run = |step_control| {
            fit_joint_simultaneous_experimental(
                &initial,
                &population,
                &policy,
                &JointSimultaneousConfig {
                    logdet_curvature: LogDetCurvature::Secant,
                    step_control,
                    ..config(SimultaneousMerit::LaplaceAtCurrentEta)
                },
            )
            .unwrap()
        };
        let lm = run(JointStepControl::LevenbergMarquardt);
        let tr = run(JointStepControl::TrustRegion);
        eprintln!(
            "lm: {} iterations, merit {:.8}; trust region: {} iterations, merit {:.8}",
            lm.iterations.len(),
            lm.merit_value,
            tr.iterations.len(),
            tr.merit_value
        );
        assert!(lm.converged && tr.converged);
        assert!((lm.merit_value - tr.merit_value).abs() < 1e-6);
        let mut last = f64::INFINITY;
        for iteration in &tr.iterations {
            assert!(iteration.objective <= last + 1e-9, "merit rose");
            assert!(iteration.trust_region_radius.is_some());
            last = iteration.objective;
        }
        assert!(tr
            .optimizer
            .ends_with("[trust_region[trust_region_metric=block_jacobi]]"));
        assert!(tr.metric.starts_with("Steihaug-Toint trust region"));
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
        assert!(exact.optimizer.contains("[logdet_curvature=exact]"));
    }

    /// Issue #21 round 2, step 2: the per-subject SR1 secant model of the same curvature also
    /// removes the tail, with only third-order derivatives.
    #[test]
    fn secant_logdet_curvature_shortens_the_tail_on_near_singular_omega() {
        let excluded = run_near_singular(LogDetCurvature::Excluded);
        let secant = run_near_singular(LogDetCurvature::Secant);
        assert_removes_the_tail(&secant, &excluded);
        assert!(secant.optimizer.contains("[logdet_curvature=secant]"));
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

    /// Issue #210: a held **structural** parameter (Ka) under `LogDetCurvature::Exact` — the only
    /// production path that exercises `subject_half_logdet_jet_at`'s `theta_hessian`/`cross`
    /// free-coordinate remap (production config fixes `Secant`, which never reaches the jet). Ka
    /// must stay byte-identical to its declared value, and the free parameters must converge close
    /// to an independently-obtained RTR held fit of the identical held declaration on the same
    /// model/data — the same cross-optimizer agreement check
    /// `laplace_merit_converges_near_the_marginal_optimum_without_mode_searches` already uses for
    /// the unheld case. A wrong `free_positions`/`is_omega` remap would either panic on a
    /// dimension mismatch or converge to a different fixed point; neither happens here.
    #[test]
    fn held_structural_parameter_converges_near_rtr_under_exact_logdet_curvature() {
        let (initial, population) = fixture();
        let ka_id = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "Ka")
            .unwrap()
            .id
            .clone();
        let held_ka_value = initial
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "Ka")
            .unwrap()
            .value;
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::Parameter { id: ka_id },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
        let held_initial = initial.with_held_parameters(&held).unwrap();
        let policy = RuntimePolicy::default();

        let rtr = fit_rtr(
            &held_initial,
            &population,
            &policy,
            &FitConfig {
                max_iterations: 80,
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(rtr.converged);
        assert_eq!(parameter(&rtr.model, "Ka"), held_ka_value);

        let result = fit_joint_simultaneous_experimental(
            &held_initial,
            &population,
            &policy,
            &JointSimultaneousConfig {
                logdet_curvature: LogDetCurvature::Exact,
                ..config(SimultaneousMerit::LaplaceAtCurrentEta)
            },
        )
        .unwrap();
        assert!(result.converged, "{:?}", result.iterations.last());
        assert_eq!(
            parameter(&result.model, "Ka"),
            held_ka_value,
            "held Ka must stay byte-identical through the joint step"
        );
        for id in ["CL", "V"] {
            let a = parameter(&result.model, id);
            let b = parameter(&rtr.model, id);
            assert!((a - b).abs() < 0.05 * b.abs(), "{id}: {a} vs rtr {b}");
        }
    }

    /// Issue #210: a held **nonzero Omega group** (ETA_KA's own variance) under
    /// `LogDetCurvature::Exact` — the Omega branch of `subject_half_logdet_jet_at`'s `is_omega`
    /// predicate and `theta_hessian`'s `co_a - free_len`/`co_b - free_len` indexing is a separate
    /// code path from the fixed/residual branch the structural-hold test above exercises; a bug in
    /// one would not be caught by a test of only the other.
    #[test]
    fn held_nonzero_omega_group_converges_near_rtr_under_exact_logdet_curvature() {
        let (initial, population) = fixture();
        let block_id = initial.model.random_effects[0].id.clone();
        let eta_ka_id = initial.model.random_effects[0].effects[2].clone();
        assert_eq!(eta_ka_id.0, "ETA_KA");
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::RandomEffectGroup {
                block: block_id,
                effects: vec![eta_ka_id],
            },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&initial.model, &request).unwrap();
        let held_initial = initial.with_held_parameters(&held).unwrap();
        let held_variance = held_initial.model.random_effects[0].covariance[2][2];
        let policy = RuntimePolicy::default();

        let rtr = fit_rtr(
            &held_initial,
            &population,
            &policy,
            &FitConfig {
                max_iterations: 80,
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(rtr.converged);
        assert_eq!(rtr.model.random_effects[0].covariance[2][2], held_variance);

        let result = fit_joint_simultaneous_experimental(
            &held_initial,
            &population,
            &policy,
            &JointSimultaneousConfig {
                logdet_curvature: LogDetCurvature::Exact,
                ..config(SimultaneousMerit::LaplaceAtCurrentEta)
            },
        )
        .unwrap();
        assert!(result.converged, "{:?}", result.iterations.last());
        assert_eq!(
            result.model.random_effects[0].covariance[2][2], held_variance,
            "held ETA_KA variance must stay byte-identical through the joint step"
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

    /// Issue #21 round 3 (information-geometry-first Tier 2 investigation): `BlockJacobiMetric`
    /// never reads the theta-eta coupling block `cross`, even though Tier 2
    /// (`tier2_1cmt_oral_sparse`) has a real correlated `Omega`. `TrustRegionMetric::SchurCorrected`
    /// corrects the theta-theta block to the arrow matrix's Schur complement instead — the same
    /// correction `arrow_step`'s `LevenbergMarquardt` path already computes exactly every
    /// iteration. This test reproduces round 2's exact smoke-scale ChaCha8 stream (seed 20260910,
    /// `run_id = "calibration-ladder-tier2"`) and compares both metrics on the known-slow
    /// replicates (0, 6, 8 — did not confirm convergence within 250 iterations at smoke scale) and
    /// known-converged controls (5, 10), diagnostically (`--nocapture`) rather than asserting a
    /// specific iteration count — a preconditioner change should only affect *speed*, so the one
    /// hard invariant checked is that both metrics reach the same fixed point whenever both
    /// converge.
    #[test]
    fn schur_corrected_trust_region_metric_on_tier2_known_slow_replicates() {
        use std::collections::BTreeSet;

        use mantra_data::EventKind;
        use mantra_engine::{simulate_population_stochastic, SimulationConfig};
        use mantra_model::RuntimePolicy;

        let truth_pkg = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_truth.model.json"
        ))
        .unwrap()
        .package;
        let truth_plan = truth_pkg.compile().unwrap();
        let initial_plan = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(include_bytes!(
                "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse.events.json"
            ))
            .unwrap()
            .document
            .records,
        )
        .unwrap();

        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let run_id = "calibration-ladder-tier2".to_string();
        let sim_config = SimulationConfig {
            seed: 20260910,
            replicates: 20,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: Some(run_id.clone()),
            capture_failures: true,
            generic_ode_solver: policy.generic_ode_solver,
        };
        let report =
            simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)
                .unwrap();

        let replicate_population = |replicate: usize| {
            let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
            let mut simulated_subjects: BTreeSet<String> = BTreeSet::new();
            for record in &report.records {
                if record.replicate != replicate {
                    continue;
                }
                simulated_subjects.insert(record.subject.0.clone());
                if let Some(value) = record.simulated_observation {
                    values.insert((record.subject.0.clone(), record.source_row), value);
                }
            }
            let mut replicate_population = population.clone();
            replicate_population
                .subjects
                .retain(|subject| simulated_subjects.contains(&subject.subject.0));
            for subject in &mut replicate_population.subjects {
                for event in &mut subject.events {
                    if let EventKind::Observation { value } = &mut event.event {
                        if let Some(&simulated) =
                            values.get(&(subject.subject.0.clone(), event.source_row))
                        {
                            *value = simulated;
                        }
                    }
                }
            }
            replicate_population
        };

        let fit_config = FitConfig {
            max_iterations: 250,
            initial_step: 1.0,
            objective_tolerance: 1e-9,
            ..FitConfig::default()
        };
        let run = |replicate: usize, trust_region_metric: TrustRegionMetric| {
            fit_joint_simultaneous_experimental(
                &initial_plan,
                &replicate_population(replicate),
                &policy,
                &JointSimultaneousConfig {
                    fit: fit_config.clone(),
                    merit: SimultaneousMerit::LaplaceAtCurrentEta,
                    eta_initialization: EtaInitialization::ConditionalModes,
                    logdet_curvature: LogDetCurvature::Secant,
                    step_control: JointStepControl::TrustRegion,
                    trust_region_metric,
                    per_subject_safeguard: PerSubjectSafeguard::Disabled,
                },
            )
        };

        for replicate in [0usize, 6, 8, 5, 10] {
            let block_jacobi = run(replicate, TrustRegionMetric::BlockJacobi);
            let schur_corrected = run(replicate, TrustRegionMetric::SchurCorrected);
            match (&block_jacobi, &schur_corrected) {
                (Ok(bj), Ok(sc)) => {
                    eprintln!(
                        "replicate {replicate}: block_jacobi {} it. (converged {}) merit {:.6}; schur_corrected {} it. (converged {}) merit {:.6}",
                        bj.iterations.len(), bj.converged, bj.merit_value,
                        sc.iterations.len(), sc.converged, sc.merit_value,
                    );
                    eprintln!("  block_jacobi metric: {}", bj.metric);
                    eprintln!("  schur_corrected metric: {}", sc.metric);
                    if bj.converged && sc.converged {
                        assert!(
                            (bj.merit_value - sc.merit_value).abs() < 1e-4,
                            "replicate {replicate}: fixed point changed under SchurCorrected \
                             (block_jacobi {} vs schur_corrected {})",
                            bj.merit_value,
                            sc.merit_value,
                        );
                    }
                }
                _ => eprintln!(
                    "replicate {replicate}: block_jacobi {block_jacobi:?} schur_corrected {schur_corrected:?}"
                ),
            }
        }
    }

    /// Issue #21 round 4: does Tier 2's joint-specific failure set (converges under RTR, fails
    /// under the joint step — 69/72 of the joint method's 72/500 full-scale Tier 2 failures) show
    /// the carried eta staying measurably off its conditional mode while the trust-region's
    /// model-agreement check keeps failing? `eta_gradient_norms` is a free per-iteration proxy for
    /// mode distance (the profile likelihood's eta-gradient is exactly zero at the mode), and
    /// `iterations` already records each outer step's rejection reason — no algorithm change
    /// needed to look. Diagnostic-only: the outcome is not known a priori, so this asserts nothing
    /// beyond "it ran," and its result is written up in the README either way.
    #[test]
    fn joint_specific_tier2_failures_show_whether_eta_stays_off_mode_through_rejected_steps() {
        use std::collections::BTreeSet;

        use mantra_data::EventKind;
        use mantra_engine::{simulate_population_stochastic, SimulationConfig};
        use mantra_model::RuntimePolicy;

        let truth_pkg = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_truth.model.json"
        ))
        .unwrap()
        .package;
        let truth_plan = truth_pkg.compile().unwrap();
        let initial_plan = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(include_bytes!(
                "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse.events.json"
            ))
            .unwrap()
            .document
            .records,
        )
        .unwrap();

        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let run_id = "calibration-ladder-tier2".to_string();
        let sim_config = SimulationConfig {
            seed: 20260910,
            replicates: 500,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: Some(run_id.clone()),
            capture_failures: true,
            generic_ode_solver: policy.generic_ode_solver,
        };
        let report =
            simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)
                .unwrap();

        let replicate_population = |replicate: usize| {
            let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
            let mut simulated_subjects: BTreeSet<String> = BTreeSet::new();
            for record in &report.records {
                if record.replicate != replicate {
                    continue;
                }
                simulated_subjects.insert(record.subject.0.clone());
                if let Some(value) = record.simulated_observation {
                    values.insert((record.subject.0.clone(), record.source_row), value);
                }
            }
            let mut replicate_population = population.clone();
            replicate_population
                .subjects
                .retain(|subject| simulated_subjects.contains(&subject.subject.0));
            for subject in &mut replicate_population.subjects {
                for event in &mut subject.events {
                    if let EventKind::Observation { value } = &mut event.event {
                        if let Some(&simulated) =
                            values.get(&(subject.subject.0.clone(), event.source_row))
                        {
                            *value = simulated;
                        }
                    }
                }
            }
            replicate_population
        };

        let fit_config = FitConfig {
            max_iterations: 250,
            initial_step: 1.0,
            objective_tolerance: 1e-9,
            ..FitConfig::default()
        };
        let run = |replicate: usize| {
            fit_joint_simultaneous_experimental(
                &initial_plan,
                &replicate_population(replicate),
                &policy,
                &JointSimultaneousConfig {
                    fit: fit_config.clone(),
                    merit: SimultaneousMerit::LaplaceAtCurrentEta,
                    eta_initialization: EtaInitialization::ConditionalModes,
                    logdet_curvature: LogDetCurvature::Secant,
                    step_control: JointStepControl::TrustRegion,
                    trust_region_metric: TrustRegionMetric::BlockJacobi,
                    per_subject_safeguard: PerSubjectSafeguard::Disabled,
                },
            )
        };

        // Joint-only failures (converge under RTR, fail under the joint step; full-scale seed
        // 20260910 report), known-converged controls, and one RTR-shared failure (101) as a
        // contrast case: if the mechanism is joint-specific, 101 should look different from the
        // joint-only failures, since both optimizers already struggle with it for some other
        // reason.
        for replicate in [0usize, 6, 23, 40, 90, 101, 5, 10] {
            match run(replicate) {
                Ok(result) => {
                    eprintln!(
                        "replicate {replicate}: {} it. converged {} merit {:.6}",
                        result.iterations.len(),
                        result.converged,
                        result.merit_value,
                    );
                    eprintln!(
                        "  eta_gradient_norms: {:?}",
                        result
                            .eta_gradient_norms
                            .iter()
                            .map(|g| format!("{g:.4}"))
                            .collect::<Vec<_>>()
                    );
                    for it in &result.iterations {
                        eprintln!(
                            "    it {}: objective {:.6} radius {:?} rejection {:?}",
                            it.iteration, it.objective, it.trust_region_radius, it.rejection_reason,
                        );
                    }
                }
                Err(err) => eprintln!("replicate {replicate}: error {err:?}"),
            }
        }
    }

    #[test]
    fn clip_subject_eta_step_rescales_to_the_cap_and_preserves_direction() {
        let mut oversized = vec![300.0, 400.0]; // norm 500
        clip_subject_eta_step(&mut oversized, 100.0);
        let norm = oversized.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 100.0).abs() < 1e-9);
        assert!((oversized[0] / oversized[1] - 300.0 / 400.0).abs() < 1e-9);

        let mut small = vec![1.0, 2.0];
        let before = small.clone();
        clip_subject_eta_step(&mut small, 100.0);
        assert_eq!(small, before);
    }

    /// Issue #21 round 5: does [`PerSubjectSafeguard::Enabled`] actually prevent the round 4
    /// runaway on the replicate where it was traced exactly (replicate 0, iteration 11: aggregate
    /// 104.49 -> 103.26, `eta_gradient_norms` 95.1 -> 1443.6)? Checked via the new
    /// `SubjectStepDisagreement` rejection reason showing up in the trace and the runaway no longer
    /// happening — no new instrumentation needed beyond what round 4 already exposed.
    #[test]
    fn per_subject_safeguard_prevents_tier2_replicate_0_runaway() {
        use std::collections::BTreeSet;

        use mantra_data::EventKind;
        use mantra_engine::{simulate_population_stochastic, SimulationConfig};
        use mantra_model::RuntimePolicy;

        let truth_pkg = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_truth.model.json"
        ))
        .unwrap()
        .package;
        let truth_plan = truth_pkg.compile().unwrap();
        let initial_plan = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(include_bytes!(
                "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse.events.json"
            ))
            .unwrap()
            .document
            .records,
        )
        .unwrap();

        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let run_id = "calibration-ladder-tier2".to_string();
        let sim_config = SimulationConfig {
            seed: 20260910,
            replicates: 500,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: Some(run_id.clone()),
            capture_failures: true,
            generic_ode_solver: policy.generic_ode_solver,
        };
        let report =
            simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)
                .unwrap();

        let replicate_population = |replicate: usize| {
            let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
            let mut simulated_subjects: BTreeSet<String> = BTreeSet::new();
            for record in &report.records {
                if record.replicate != replicate {
                    continue;
                }
                simulated_subjects.insert(record.subject.0.clone());
                if let Some(value) = record.simulated_observation {
                    values.insert((record.subject.0.clone(), record.source_row), value);
                }
            }
            let mut replicate_population = population.clone();
            replicate_population
                .subjects
                .retain(|subject| simulated_subjects.contains(&subject.subject.0));
            for subject in &mut replicate_population.subjects {
                for event in &mut subject.events {
                    if let EventKind::Observation { value } = &mut event.event {
                        if let Some(&simulated) =
                            values.get(&(subject.subject.0.clone(), event.source_row))
                        {
                            *value = simulated;
                        }
                    }
                }
            }
            replicate_population
        };

        let fit_config = FitConfig {
            max_iterations: 250,
            initial_step: 1.0,
            objective_tolerance: 1e-9,
            ..FitConfig::default()
        };
        let run = |replicate: usize, per_subject_safeguard: PerSubjectSafeguard| {
            fit_joint_simultaneous_experimental(
                &initial_plan,
                &replicate_population(replicate),
                &policy,
                &JointSimultaneousConfig {
                    fit: fit_config.clone(),
                    merit: SimultaneousMerit::LaplaceAtCurrentEta,
                    eta_initialization: EtaInitialization::ConditionalModes,
                    logdet_curvature: LogDetCurvature::Secant,
                    step_control: JointStepControl::TrustRegion,
                    trust_region_metric: TrustRegionMetric::BlockJacobi,
                    per_subject_safeguard,
                },
            )
        };

        let disabled = run(0, PerSubjectSafeguard::Disabled).unwrap();
        assert!(
            !disabled.converged,
            "baseline regression: replicate 0 should still fail under Disabled"
        );
        assert!(
            disabled
                .iterations
                .iter()
                .any(|it| it.rejection_reason == Some(IterationRejectionReason::TrustRegionCollapsed)),
            "baseline regression: replicate 0 should still end in TrustRegionCollapsed under Disabled"
        );
        assert!(
            disabled.eta_gradient_norms.iter().cloned().fold(0.0, f64::max) > 1000.0,
            "baseline regression: replicate 0's eta_gradient_norms should still explode under Disabled"
        );

        let enabled = run(0, PerSubjectSafeguard::Enabled).unwrap();
        eprintln!(
            "enabled run: {} it. converged {} merit {:.6}",
            enabled.iterations.len(),
            enabled.converged,
            enabled.merit_value,
        );
        for it in &enabled.iterations {
            eprintln!(
                "    it {}: objective {:.6} radius {:?} rejection {:?}",
                it.iteration, it.objective, it.trust_region_radius, it.rejection_reason,
            );
        }
        eprintln!(
            "  eta_gradient_norms: {:?}",
            enabled
                .eta_gradient_norms
                .iter()
                .map(|g| format!("{g:.4}"))
                .collect::<Vec<_>>()
        );
        assert!(
            enabled
                .eta_gradient_norms
                .iter()
                .cloned()
                .fold(0.0, f64::max)
                <= ETA_GRADIENT_CEILING + 1e-6,
            "the per-subject safeguard should keep replicate 0's eta gradient under its ceiling"
        );
        assert!(
            !enabled
                .iterations
                .iter()
                .any(|it| it.rejection_reason
                    == Some(IterationRejectionReason::TrustRegionCollapsed)),
            "the per-subject safeguard should prevent replicate 0 from collapsing"
        );
    }

    /// Issue #21 round 5: across every known joint-only Tier 2 failure (round 4: converge under
    /// RTR, fail under the joint step), does the safeguard reliably bound every subject's own eta
    /// gradient (the safety property it is designed for), and does it leave already-converged
    /// replicates alone (same fixed point, within round 3's `1e-4` tolerance)? Measured directly:
    /// it does NOT reliably recover full convergence (see the per-replicate `eprintln!`s below) —
    /// on most of these replicates the fit still cannot proceed once a subject's gradient reaches
    /// the ceiling, so it still ends in `TrustRegionCollapsed`, just with a bounded, sane final
    /// state instead of an astronomical one. That is a real robustness property (no more runaway
    /// to non-physical values), not a complete fix for Tier 2's convergence gap.
    #[test]
    fn per_subject_safeguard_bounds_joint_only_tier2_failures_without_regressing_controls() {
        use std::collections::BTreeSet;

        use mantra_data::EventKind;
        use mantra_engine::{simulate_population_stochastic, SimulationConfig};
        use mantra_model::RuntimePolicy;

        let truth_pkg = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_truth.model.json"
        ))
        .unwrap()
        .package;
        let truth_plan = truth_pkg.compile().unwrap();
        let initial_plan = load_model_package(include_bytes!(
            "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(include_bytes!(
                "../../../validation/calibration_ladder/fixtures/tier2_1cmt_oral_sparse.events.json"
            ))
            .unwrap()
            .document
            .records,
        )
        .unwrap();

        let policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let run_id = "calibration-ladder-tier2".to_string();
        let sim_config = SimulationConfig {
            seed: 20260910,
            replicates: 500,
            with_random_effects: true,
            with_residual_noise: true,
            run_id: Some(run_id.clone()),
            capture_failures: true,
            generic_ode_solver: policy.generic_ode_solver,
        };
        let report =
            simulate_population_stochastic(&truth_plan, &population, &sim_config, &policy, &run_id)
                .unwrap();

        let replicate_population = |replicate: usize| {
            let mut values: BTreeMap<(String, usize), f64> = BTreeMap::new();
            let mut simulated_subjects: BTreeSet<String> = BTreeSet::new();
            for record in &report.records {
                if record.replicate != replicate {
                    continue;
                }
                simulated_subjects.insert(record.subject.0.clone());
                if let Some(value) = record.simulated_observation {
                    values.insert((record.subject.0.clone(), record.source_row), value);
                }
            }
            let mut replicate_population = population.clone();
            replicate_population
                .subjects
                .retain(|subject| simulated_subjects.contains(&subject.subject.0));
            for subject in &mut replicate_population.subjects {
                for event in &mut subject.events {
                    if let EventKind::Observation { value } = &mut event.event {
                        if let Some(&simulated) =
                            values.get(&(subject.subject.0.clone(), event.source_row))
                        {
                            *value = simulated;
                        }
                    }
                }
            }
            replicate_population
        };

        let fit_config = FitConfig {
            max_iterations: 250,
            initial_step: 1.0,
            objective_tolerance: 1e-9,
            ..FitConfig::default()
        };
        let run = |replicate: usize, per_subject_safeguard: PerSubjectSafeguard| {
            fit_joint_simultaneous_experimental(
                &initial_plan,
                &replicate_population(replicate),
                &policy,
                &JointSimultaneousConfig {
                    fit: fit_config.clone(),
                    merit: SimultaneousMerit::LaplaceAtCurrentEta,
                    eta_initialization: EtaInitialization::ConditionalModes,
                    logdet_curvature: LogDetCurvature::Secant,
                    step_control: JointStepControl::TrustRegion,
                    trust_region_metric: TrustRegionMetric::BlockJacobi,
                    per_subject_safeguard,
                },
            )
        };

        for replicate in [0usize, 6, 23, 40, 90] {
            let result = run(replicate, PerSubjectSafeguard::Enabled).unwrap();
            let max_eta_grad = result
                .eta_gradient_norms
                .iter()
                .cloned()
                .fold(0.0, f64::max);
            eprintln!(
                "replicate {replicate}: {} it. converged {} merit {:.6} max_eta_grad {:.3} collapsed {}",
                result.iterations.len(),
                result.converged,
                result.merit_value,
                max_eta_grad,
                result
                    .iterations
                    .iter()
                    .any(|it| it.rejection_reason
                        == Some(IterationRejectionReason::TrustRegionCollapsed)),
            );
            // The safety property the safeguard actually guarantees: no subject's own eta gradient
            // can exceed its ceiling, regardless of whether the fit ultimately converges. This is
            // the property to hold to a hard assertion; full convergence is diagnostic only (see
            // this test's own doc comment).
            assert!(
                max_eta_grad <= ETA_GRADIENT_CEILING + 1e-6,
                "replicate {replicate} should never show an eta gradient above the safeguard's ceiling"
            );
        }

        // 101 is the RTR-shared failure (round 4: a different/rarer phenomenon) -- diagnostic only.
        if let Ok(result) = run(101, PerSubjectSafeguard::Enabled) {
            eprintln!(
                "replicate 101 (RTR-shared, diagnostic only): {} it. converged {} merit {:.6}",
                result.iterations.len(),
                result.converged,
                result.merit_value,
            );
        }

        for replicate in [5usize, 10] {
            let disabled = run(replicate, PerSubjectSafeguard::Disabled).unwrap();
            let enabled = run(replicate, PerSubjectSafeguard::Enabled).unwrap();
            assert!(
                disabled.converged && enabled.converged,
                "replicate {replicate} must keep converging"
            );
            assert!(
                (disabled.merit_value - enabled.merit_value).abs() < 1e-4,
                "replicate {replicate}: fixed point changed under the per-subject safeguard \
                 (disabled {} vs enabled {})",
                disabled.merit_value,
                enabled.merit_value,
            );
        }
    }
}
