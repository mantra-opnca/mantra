//! Issue #21's genuinely simultaneous step: one damped Newton step over the *joint* space
//! `(theta, eta_1..eta_N)`, solved through the arrow structure (each subject's `eta_i` couples
//! only to itself and to `theta`), and **scored without re-converging `eta`** — the trial point
//! `(theta + delta_theta, eta + delta_eta)` is accepted or rejected on the merit function evaluated
//! there, and the accepted `eta` is carried into the next step as it is. The merit function is the
//! experimental variable ([`SimultaneousMerit`]).
//!
//! **Opt-in, never the default**: `OptimizerKind::JointSimultaneous` (`--optimizer
//! joint-simultaneous`) runs [`fit_joint_simultaneous_experimental`] with one fixed set of
//! choices (`dispatch.rs`); the other merits, curvature models and controls are reachable from
//! that function only. `theta` is the eta-only chart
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
//!
//! **The coordinates of the state and of the step (issues #280 and #282).** A subject's random
//! effects can be carried in either of the two classical parameterizations of a hierarchical
//! model, and which is a declared request, [`LatentCoordinates`] on the fit configuration.
//!
//! *Centered* (the default, and the path every earlier release took): the state is `eta` itself.
//! The step's linear system is assembled and solved with each subject's random effects in the
//! basis `eta_i = L z_i` where the eta prior `Omega = L L^T` is the identity at the current
//! `theta`, `L` held where it is while the step is solved, and `dz` comes back as
//! `d(eta) = L dz` (`mantra_information::subject_whitened_joint_blocks_at`). Nothing in the
//! system is formed through `Omega^-1`. It is the better-conditioned Newton problem where each
//! subject's data inform its random effects. But with `eta` the other variable the objective's
//! partial derivatives in the Omega coordinates are of order the inverse of a collapsing pivot,
//! and its second ones of order the inverse square; they cancel only when the random effects are
//! eliminated, which this method does not do. At an optimum on the boundary of the
//! positive-definite cone the trust region's block-Jacobi metric, which does not see the cross
//! blocks, stalls.
//!
//! *Non-centered*: the state is `w_i` with `eta_i = B(c) w_i`, where `c` are Omega's
//! log-Cholesky coordinates and `B(c) B(c)^T = Omega(c)` at every `c`: the basis that moves with
//! Omega's chart (`mantra-information`'s `moving_basis`). In `(theta, w)` the joint objective is
//! `f(theta, B(c) w) + 0.5 w'w` for the observation term `f` and the Laplace term is
//! `0.5 ln|I + B^T A B|`: the prior has no parameter, Omega enters through the point the
//! observation term is evaluated at, and every block is of the order of entries of `B`, entries
//! of `w` and the observation term's derivatives, at any pivot
//! (`subject_moving_joint_blocks_at`, `subject_moving_half_logdet_and_gradient_at`,
//! `subject_moving_half_logdet_jet_at`). It follows a fit to a singular covariance, and is the
//! worse-conditioned problem where the data are informative: up to about three times the
//! iterations there (`validation/joint_simultaneous_step/README.md`, §3c).
//!
//! A FREM plan (issue #494) is always carried non-centered, whatever the request's default says,
//! and its result names that: a subject's covariate term is a function of `w` and of the FREM
//! coordinates alone, where in `eta` it would be a function of the response covariance too. A
//! cell of its cell table a subject cannot be in is not evaluated: its responsibility is zero, and
//! its state, which nothing reads, is given a unit curvature and no gradient.
//!
//! [`LatentBasis`] holds what differs between the two, each mixture class in its own basis:
//! what a unit of the step's coordinates is in the state and in `eta`.
//!
//! **What the fit stops on.** In either parameterization, the gradient of the merit over
//! `(theta, w)`: the theta gradient at fixed `w` and each subject's gradient with respect to its
//! `w`, its random-effect vector in prior standard deviations. Under the centered state it is
//! computed from the same blocks by the chain rule through `eta = B(c) w`. It is bounded at a
//! singular Omega, where the gradient with respect to `eta` at fixed `eta` is not while a pivot
//! is a variable of the step: a step that moves a pivot leaves the carried `eta` off a valley of
//! curvature `1/pivot^2`, and a fit that had in every other respect arrived never met a test in
//! those units. The outer `gradient_tolerance` therefore reads the latent part in prior standard
//! deviations; a mode search's `eta_tolerance` is a different quantity and is as it was. Two
//! things stay lengths in `eta`, which is what they were calibrated in: Levenberg-Marquardt's
//! damping, `lambda I` on a subject's `eta` in whatever coordinates its block is held, and the
//! per-subject safeguard's step cap and gradient ceiling. Along a loose prior direction the step
//! is solved in rescaled coordinates (`PriorWhitening::for_search`'s rule: the eta scale itself
//! where a prior standard deviation is above one, since whitening alone inflates the curvature
//! there).

#![allow(clippy::type_complexity, clippy::needless_range_loop)]
use mantra_types::math;

use crate::{LatentCoordinates, OptimizerKind};
use std::collections::BTreeMap;
use std::sync::Arc;

use mantra_data::SegmentedPopulation;
use mantra_engine::prior_whitened_curvature::PriorBlock;
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::{bind_mixture_class, evaluate_population, solve_cholesky};
use mantra_information::{
    mask_theta_rows, mask_theta_square, mask_theta_vector, mixture_class_omega_override_segment,
    subject_half_logdet_and_gradient_at, subject_half_logdet_jet_at,
    subject_moving_half_logdet_and_gradient_at, subject_moving_half_logdet_jet_at,
    subject_moving_joint_blocks_at, subject_whitened_joint_blocks_at, MovingBasis,
    OmegaPrecomputedDerivatives, SubjectJointBlocks,
};
use mantra_manifolds::MatrixFreeOperator;
use mantra_model::{
    cholesky, cholesky_with_damping_floor, cholesky_with_damping_floor_in_units, diagonal_unit,
    ExecutableModelPlan, MixtureWeights, RuntimePolicy, ScientificModel,
};
use mantra_types::{MantraError, Result, SubjectId};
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

/// One subject's SR1 secant model of its log-determinant Hessian over `[theta; state_i]`, the
/// coordinates the subject's random effects are carried in (`eta_i` or `w_i`, which do not change
/// meaning between two trial points), and the update rule. Standard SR1 (Nocedal & Wright §6.2): with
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

    /// Returns `true` when the update was applied. `s` and `y` are over `[theta; state_i]`, the
    /// coordinates the model is held in. The skip test compares `r . s` with the lengths of `r`
    /// and `s`, which depend on the coordinates where `r . s` does not: they are measured with
    /// the latent slots in the step's coordinates, where the prior is the identity
    /// (`scaled_step` is `s` there, `[d theta; du]`, and `basis` maps `r`'s latent slots), so
    /// that a tight prior direction does not inflate `|r| |s|` and have a good pair skipped.
    fn update(&mut self, s: &[f64], y: &[f64], scaled_step: &[f64], basis: &ClassBasis) -> bool {
        let d = s.len();
        let theta_dim = d - basis.state_dimension();
        let r: Vec<f64> = (0..d)
            .map(|i| y[i] - (0..d).map(|j| self.matrix[i][j] * s[j]).sum::<f64>())
            .collect();
        let r_dot_s: f64 = r.iter().zip(s).map(|(a, b)| a * b).sum();
        let r_norm = r[..theta_dim]
            .iter()
            .chain(&basis.to_step_covector(&r[theta_dim..]))
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let s_norm = scaled_step.iter().map(|v| v * v).sum::<f64>().sqrt();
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

    /// Adds this model's `theta`-`theta`, `theta`-latent and latent-latent blocks to `blocks`,
    /// whose latent slots are in the step's coordinates: the model is held over
    /// `[theta; state_i]`, and its latent slots are contracted with `d(state)/d(u)` here.
    fn add_to(&self, blocks: &mut ModelBlocks, theta_dim: usize, basis: &ClassBasis) {
        let d = self.matrix.len();
        let q = d - theta_dim;
        for c in 0..theta_dim {
            for e in 0..theta_dim {
                blocks.theta_hessian[c][e] += self.matrix[c][e];
            }
            for (k, value) in basis
                .to_step_covector(&self.matrix[c][theta_dim..])
                .into_iter()
                .enumerate()
            {
                blocks.cross[c][k] += value;
            }
        }
        let eta_block: Vec<Vec<f64>> = (0..q)
            .map(|k| self.matrix[theta_dim + k][theta_dim..].to_vec())
            .collect();
        for (row, add) in blocks
            .eta_hessian
            .iter_mut()
            .zip(basis.to_step_curvature(&eta_block))
        {
            for (value, a) in row.iter_mut().zip(add) {
                *value += a;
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
    /// run, seed 20260910, replicates 0/6/8) and the known-converged controls (5 and 10), the
    /// outer iterations and fixed points of both metrics are in
    /// `validation/joint_simultaneous_step/reports/schur_metric_tier2.json`, written by
    /// `schur_corrected_trust_region_metric_on_tier2_known_slow_replicates` and read in that
    /// study's README, section 9. The likely reason:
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
    /// initialization, otherwise 0 (under captured failures a `Zero` start searches too, to find
    /// the subjects to leave out, issue #490). The post-hoc re-convergence for reporting is not counted.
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
    /// Each entry's `gradient_norm` is the one the fit stops on (issue #282): the merit's
    /// gradient over `(theta, w)`, `eta = B(theta) w`, in either [`LatentCoordinates`].
    pub iterations: Vec<FitIteration>,
    /// Per recorded iteration: the Levenberg–Marquardt damping under
    /// `JointStepControl::LevenbergMarquardt`, the trust-region radius (also in the trace's
    /// `trust_region_radius`) under `TrustRegion`.
    pub dampings: Vec<f64>,
    /// `max_i |d(merit)/d(eta_i)|` at each recorded iteration: the carried eta's own residual,
    /// in the random effects' units. It is what [`PerSubjectSafeguard`]'s ceiling reads and not
    /// what the fit stops on: at a collapsing Omega pivot it is the `(theta, w)` gradient over
    /// that pivot, and stays of order one at a point the fit has converged to.
    pub eta_gradient_norms: Vec<f64>,
    /// `max_i |eta_i − eta_hat_i(theta)|` at the final point, the re-converged modes as reference.
    pub final_eta_distance_to_modes: f64,
    pub etas: Vec<(SubjectId, Vec<f64>)>,
    pub boundary_diagnostics: Vec<String>,
    pub counters: JointSimultaneousCounters,
}

/// The quadratic model's curvature blocks for one subject: `J`'s exact blocks plus whatever
/// log-determinant curvature the configuration adds. What [`arrow_step`] factors.
#[derive(Clone)]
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

    /// Adds the exact log-determinant curvature, whose latent slots are with respect to the
    /// state (`eta` or `w`), to blocks whose latent slots are in the step's coordinates.
    fn add_logdet_jet(&mut self, jet: &mantra_information::SubjectLogDetJet, basis: &ClassBasis) {
        let cross: Vec<Vec<f64>> = jet
            .cross
            .iter()
            .map(|row| basis.to_step_covector(row))
            .collect();
        self.add(
            &jet.theta_hessian,
            &cross,
            &basis.to_step_curvature(&jet.eta_hessian),
        );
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

/// One `population_mixture` class's own contribution to a subject's combined arrow block (issue
/// #175): carried alongside the already-combined [`SubjectEvaluation::model`] so `assemble_model`
/// can re-run the responsibility-weighted (Louis'-identity-shaped) combination with the running
/// per-class secant model's own correction added to `raw_blocks` first when
/// [`LogDetCurvature::Secant`] is in effect. The secant curvature must be added to each class's
/// own reduced `[theta; eta_k]` Hessian *before* combining across classes — the combination's
/// cross-class terms are a genuine function of each class's own full curvature and gradient, so
/// re-deriving them downstream of an already-combined Hessian is not equivalent. See
/// `combine_mixture_classes`'s own doc comment for the exact formulas.
#[derive(Clone)]
struct MixtureClassState {
    /// `w_k`: the current natural (pre-simplex-chart) class weight, for `Fixed` or `Fit`
    /// weights alike — `combine_mixture_classes_with_weight_block` reads it to build `Fit`'s own
    /// weight-simplex hub block (issue #175).
    weight: f64,
    /// `P_ik = w_k exp(-f_ik) / sum_l w_l exp(-f_il)`, the posterior class responsibility at the
    /// point this state was evaluated at (not necessarily a conditional mode).
    responsibility: f64,
    /// `d(f_ik)/d(theta)`: `blocks_ik`'s own `theta_gradient`, plus the log-determinant term's
    /// theta gradient under [`SimultaneousMerit::LaplaceAtCurrentEta`]. `theta_dim`.
    theta_gradient: Vec<f64>,
    /// `d(f_ik)/d(eta_ik)`, `q` (this class's own per-subject random-effect dimension).
    eta_gradient: Vec<f64>,
    /// This class's own `[theta; eta_ik]` Hessian: `blocks_ik`'s own (from `subject_whitened_joint_blocks_at`
    /// on the class-bound plan), plus the log-determinant Hessian under
    /// [`LogDetCurvature::Exact`]. `Excluded`/`Secant` leave the log-determinant term out here —
    /// `Secant`'s own approximation is added by `assemble_model` from the per-subject-per-class
    /// secant model, mirroring the non-mixture path's own `Excluded`-then-`assemble_model`-adds-
    /// secant shape.
    raw_blocks: ModelBlocks,
    /// Whether the subject can be in this class (issue #494): always, except in a cell of a FREM
    /// plan's cell table its observed categories exclude. Such a cell has no term, and every
    /// block here is zero.
    admissible: bool,
}

impl MixtureClassState {
    fn inadmissible(weight: f64, theta_dim: usize, q: usize) -> Self {
        Self {
            weight,
            responsibility: 0.0,
            theta_gradient: vec![0.0; theta_dim],
            eta_gradient: vec![0.0; q],
            raw_blocks: ModelBlocks {
                theta_hessian: vec![vec![0.0; theta_dim]; theta_dim],
                cross: vec![vec![0.0; q]; theta_dim],
                eta_hessian: vec![vec![0.0; q]; q],
            },
            admissible: false,
        }
    }
}

/// A trial point's evaluation: the merit, its exact joint gradient, and the model's curvature.
/// Every latent slot of `eta_gradients` and `model` is in the coordinates the step is solved in
/// (`basis`).
struct Evaluation {
    merit: f64,
    /// `d(merit)/d(theta)` at a fixed state (at fixed `eta` under the centered state).
    theta_gradient: Vec<f64>,
    /// Per subject, `d(merit)/d(u_i)` in the step's coordinates (differs from `J`'s gradient
    /// under the Laplace merit). For a `population_mixture` plan a subject's latent vector is
    /// the concatenation of every class's own, class after class.
    eta_gradients: Vec<Vec<f64>>,
    /// Per subject, the quadratic model's curvature blocks (`J`'s, plus the exact log-determinant
    /// blocks under `LogDetCurvature::Exact`; the secant model is added by the caller). For a
    /// `population_mixture` plan, this is already the responsibility-weighted combination across
    /// classes (`combine_mixture_classes`) — `mixture_classes` below carries what's needed to
    /// redo that combination with secant corrections.
    model: Vec<ModelBlocks>,
    /// Per subject, the log-determinant term's own gradient over `[theta; state_i]` (zeros under
    /// the joint penalized merit) — what the secant model differences, in the coordinates the
    /// state is carried in, which do not change meaning between two trial points. For a
    /// `population_mixture` plan, the concatenation of every class's own (each class's own
    /// secant model differences its own slice, never the marginal/combined one).
    logdet_gradients: Vec<Vec<f64>>,
    /// Largest per-subject Cholesky damping the Laplace merit's log-determinant needed.
    logdet_damping: f64,
    /// `Some` only for a `population_mixture` plan: each subject's own per-class state, in
    /// declared class order — `None` for an ordinary single-class plan.
    mixture_classes: Option<Vec<Vec<MixtureClassState>>>,
    /// The coordinates the latent slots above are in.
    basis: LatentBasis,
    /// The norm of the merit's gradient over `(theta, w)`: what the fit stops on, in either
    /// parameterization ([`ClassBasis::stop_terms`]).
    stop_gradient_norm: f64,
    /// The theta part of that gradient at fixed `w`, and the latent part's squared norm: what
    /// the population prior's gradient is added to (issue #202).
    stop_theta: Vec<f64>,
    stop_latent: f64,
    /// The largest subject's gradient with respect to its `eta` itself: what the per-subject
    /// safeguard's ceiling is in and `eta_gradient_norms` records.
    eta_gradient_max: f64,
}

/// The merit's gradient over `[theta; u_1; ..; u_N]`: what a joint step is solved from, with
/// the model's curvature blocks in the same coordinates.
#[derive(Clone, Copy)]
struct JointGradient<'a> {
    theta: &'a [f64],
    etas: &'a [Vec<f64>],
}

impl Evaluation {
    fn gradient(&self) -> JointGradient<'_> {
        JointGradient {
            theta: &self.theta_gradient,
            etas: &self.eta_gradients,
        }
    }

    /// Subject `i`'s `d(merit)/d(state_i)`: its gradient in the coordinates its random effects
    /// are carried in (`eta_i` under the centered state, `w_i` under the non-centered one).
    #[cfg(test)]
    fn state_gradient(&self, i: usize) -> Vec<f64> {
        self.basis.state_covector(&self.eta_gradients[i])
    }
}

/// `L x = b` for a lower-triangular `L`.
fn solve_lower(lower: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; rhs.len()];
    for i in 0..rhs.len() {
        let head: f64 = (0..i).map(|k| lower[i][k] * x[k]).sum();
        x[i] = (rhs[i] - head) / lower[i][i];
    }
    x
}

fn times(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(vector).map(|(a, b)| a * b).sum())
        .collect()
}

fn transpose_times(matrix: &[Vec<f64>], vector: &[f64]) -> Vec<f64> {
    let columns = matrix.first().map_or(0, Vec::len);
    (0..columns)
        .map(|j| matrix.iter().zip(vector).map(|(row, v)| row[j] * v).sum())
        .collect()
}

/// What a unit of one class's step coordinates is in its state.
#[derive(Clone)]
enum StepMap {
    /// The state is `eta`: the step is solved in the search's whitened coordinates,
    /// `eta = L C u` (`PriorWhitening::for_search`, issue #280).
    Centered(PriorWhitening),
    /// The state is `w`, `eta = B w`: the step is solved in `w = C u`, with `C` the diagonal
    /// `1 / |B e_j|` where that column of `B` is longer than one (a loose prior direction, held
    /// at the eta scale) and one otherwise.
    NonCentered { scale: Vec<f64> },
}

/// One class's coordinates at a point: what the state is ([`LatentCoordinates`]), and what a unit
/// of the step's coordinates `u` is in the state and in `eta`.
#[derive(Clone)]
struct ClassBasis {
    step: StepMap,
    /// The plan's square factor `L` of the class's covariance.
    lower: Vec<Vec<f64>>,
    /// `B`, with `eta = B w` (`moving`'s; `L` itself for a plan without a `same` replica).
    factor: Vec<Vec<f64>>,
    /// The basis that moves with the class's covariance chart: `w` from `z = L^-1 eta`, and
    /// `d(B(c) w)/d(c)`.
    moving: Arc<MovingBasis>,
    /// Whether the class's covariance is the plan's own, whose coordinates are the last of
    /// `theta`; not so for a mixture class that declares its own (issue #260).
    shares_chart: bool,
}

impl ClassBasis {
    fn of(
        precomputed: &OmegaPrecomputedDerivatives,
        coordinates: LatentCoordinates,
        shares_chart: bool,
    ) -> Result<Self> {
        let moving = Arc::clone(precomputed.moving_basis()?);
        let lower = precomputed.whitening()?.lower.clone();
        let factor = moving.factor().to_vec();
        let step = match coordinates {
            LatentCoordinates::Centered if lower.is_empty() => {
                StepMap::Centered(PriorWhitening::new(Vec::new(), 0)?)
            }
            LatentCoordinates::Centered => {
                StepMap::Centered(PriorWhitening::single(lower.clone())?.for_search())
            }
            LatentCoordinates::NonCentered => StepMap::NonCentered {
                scale: (0..factor.first().map_or(0, Vec::len))
                    .map(|j| {
                        let column = factor.iter().map(|row| row[j] * row[j]).sum::<f64>().sqrt();
                        if column > 1.0 {
                            1.0 / column
                        } else {
                            1.0
                        }
                    })
                    .collect(),
            },
        };
        Ok(Self {
            step,
            lower,
            factor,
            moving,
            shares_chart,
        })
    }

    fn centered(&self) -> bool {
        matches!(self.step, StepMap::Centered(_))
    }

    /// `C`: what the blocks `mantra-information` returns, in the coordinates where the class's
    /// prior is the identity, are rescaled by for the step.
    fn scale(&self) -> &[f64] {
        match &self.step {
            StepMap::Centered(whitening) => whitening.scale(),
            StepMap::NonCentered { scale } => scale,
        }
    }

    /// The number of coordinates the class's step is solved in.
    fn step_dimension(&self) -> usize {
        self.scale().len()
    }

    /// The number of coordinates the class's random effects are carried in.
    fn state_dimension(&self) -> usize {
        match &self.step {
            StepMap::Centered(_) => self.lower.len(),
            StepMap::NonCentered { scale } => scale.len(),
        }
    }

    /// The class's random effects from its state: the state itself, or `B w`.
    fn eta(&self, state: &[f64]) -> Vec<f64> {
        match &self.step {
            StepMap::Centered(_) => state.to_vec(),
            StepMap::NonCentered { .. } => times(&self.factor, state),
        }
    }

    /// A step in the step's coordinates as one of the state.
    fn state_step(&self, step: &[f64]) -> Vec<f64> {
        match &self.step {
            StepMap::Centered(whitening) => whitening.latent(step),
            StepMap::NonCentered { scale } => step.iter().zip(scale).map(|(d, c)| d * c).collect(),
        }
    }

    /// A gradient with respect to the state as one with respect to the step's coordinates.
    fn to_step_covector(&self, covector: &[f64]) -> Vec<f64> {
        match &self.step {
            StepMap::Centered(whitening) => whitening.covector(covector),
            StepMap::NonCentered { scale } => {
                covector.iter().zip(scale).map(|(g, c)| g * c).collect()
            }
        }
    }

    /// A Hessian block with respect to the state as one with respect to the step's coordinates.
    fn to_step_curvature(&self, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
        match &self.step {
            StepMap::Centered(whitening) => whitening.curvature(matrix),
            StepMap::NonCentered { scale } => matrix
                .iter()
                .zip(scale)
                .map(|(row, c_row)| row.iter().zip(scale).map(|(v, c)| c_row * v * c).collect())
                .collect(),
        }
    }

    /// A gradient in the step's coordinates as one with respect to the state.
    fn state_covector(&self, gradient: &[f64]) -> Vec<f64> {
        match &self.step {
            StepMap::Centered(whitening) => whitening.latent_covector(gradient),
            StepMap::NonCentered { scale } => {
                gradient.iter().zip(scale).map(|(g, c)| g / c).collect()
            }
        }
    }

    /// A gradient in the step's coordinates as one with respect to `eta` itself: the state's
    /// under the centered state, and under the non-centered one `Omega^-1 B g_w`, the solution
    /// of `B^T x = g_w` in the range of `B`.
    fn eta_covector(&self, gradient: &[f64]) -> Result<Vec<f64>> {
        let in_state = self.state_covector(gradient);
        if self.centered() {
            Ok(in_state)
        } else {
            solve_cholesky(&self.lower, &times(&self.factor, &in_state))
        }
    }

    /// What the class adds to the gradient the fit stops on, the merit's over `(theta, w)`: the
    /// correction of the theta gradient to one at fixed `w` (over `theta`'s first `theta_dim`
    /// coordinates), and the squared norm of the gradient with respect to `w`.
    ///
    /// Under the non-centered state the theta gradient is already at fixed `w` and the latent
    /// one is with respect to `w`. Under the centered one both come from the chain rule through
    /// `eta = B(c) w` at the carried `eta`: with `g` the gradient with respect to `eta`, the
    /// latent gradient is `B^T g` and an Omega coordinate `c_a` gains `g . (dB/dc_a) w`. Those
    /// two terms of the theta gradient are each of order the inverse of a collapsing pivot and
    /// cancel to the size of the gradient along the valley, which is what the sum keeps.
    fn stop_terms(
        &self,
        state: &[f64],
        gradient: &[f64],
        theta_dim: usize,
    ) -> Result<(Vec<f64>, f64)> {
        let mut correction = vec![0.0; theta_dim];
        let in_state = self.state_covector(gradient);
        let latent = if self.centered() {
            if self.shares_chart {
                let w = self.moving.latent_mode(&solve_lower(&self.lower, state))?;
                let chart = theta_dim - self.moving.coordinates();
                let no_sensitivity = vec![vec![0.0; theta_dim]; w.len()];
                for (row, g) in self
                    .moving
                    .eta_sensitivity(&w, &no_sensitivity, chart)
                    .iter()
                    .zip(&in_state)
                {
                    for (c, moved) in row.iter().enumerate().skip(chart) {
                        correction[c] += g * moved;
                    }
                }
            }
            transpose_times(&self.factor, &in_state)
        } else {
            in_state
        };
        Ok((correction, latent.iter().map(|v| v * v).sum()))
    }
}

/// The coordinates each subject's random effects are carried and stepped in (issues #280 and
/// #282), one block per mixture class (one for a plan without a mixture), each class's own
/// covariance. See the module documentation. A subject's whole state, and its whole step, is the
/// concatenation of its classes'.
#[derive(Clone)]
struct LatentBasis {
    classes: Vec<ClassBasis>,
    /// Under the centered state, the search's whitened coordinates over a subject's whole `eta`.
    subject: Option<PriorWhitening>,
    /// `(d eta/du)^T (d eta/du)` over a subject's whole step: what `lambda I` on `eta` is in the
    /// step's coordinates.
    eta_metric: Vec<Vec<f64>>,
}

impl LatentBasis {
    fn new(classes: Vec<ClassBasis>) -> Result<Self> {
        let dimension: usize = classes.iter().map(ClassBasis::step_dimension).sum();
        if classes.iter().all(ClassBasis::centered) {
            if dimension == 0 {
                return Ok(Self {
                    classes,
                    subject: Some(PriorWhitening::new(Vec::new(), 0)?),
                    eta_metric: Vec::new(),
                });
            }
            let mut offset = 0;
            let blocks = classes
                .iter()
                .map(|class| {
                    let block = PriorBlock {
                        offset,
                        covariance_lower: class.lower.clone(),
                    };
                    offset += class.lower.len();
                    block
                })
                .collect();
            let subject = PriorWhitening::new(blocks, dimension)?.for_search();
            let identity: Vec<Vec<f64>> = (0..dimension)
                .map(|i| {
                    (0..dimension)
                        .map(|j| f64::from(u8::from(i == j)))
                        .collect()
                })
                .collect();
            return Ok(Self {
                eta_metric: subject.curvature(&identity),
                subject: Some(subject),
                classes,
            });
        }
        let mut eta_metric = vec![vec![0.0; dimension]; dimension];
        let mut offset = 0;
        for class in &classes {
            let scale = class.scale();
            for a in 0..scale.len() {
                for b in 0..scale.len() {
                    eta_metric[offset + a][offset + b] = scale[a]
                        * scale[b]
                        * class.factor.iter().map(|row| row[a] * row[b]).sum::<f64>();
                }
            }
            offset += scale.len();
        }
        Ok(Self {
            classes,
            subject: None,
            eta_metric,
        })
    }

    fn ranges(&self, dimension: impl Fn(&ClassBasis) -> usize) -> Vec<std::ops::Range<usize>> {
        let mut offset = 0;
        self.classes
            .iter()
            .map(|class| {
                let range = offset..offset + dimension(class);
                offset = range.end;
                range
            })
            .collect()
    }

    /// Each class's slice of a subject's whole step.
    fn step_ranges(&self) -> Vec<std::ops::Range<usize>> {
        self.ranges(ClassBasis::step_dimension)
    }

    /// Each class's slice of a subject's whole state.
    fn state_ranges(&self) -> Vec<std::ops::Range<usize>> {
        self.ranges(ClassBasis::state_dimension)
    }

    /// The number of coordinates of one subject's state, over every class.
    fn state_dimension(&self) -> usize {
        self.classes.iter().map(ClassBasis::state_dimension).sum()
    }

    /// Class `class`'s joint blocks as `mantra-information` returns them (latent slots with
    /// respect to `z` or to `w`, the coordinates where the class's prior is the identity) in the
    /// step's coordinates: a gradient slot times `C`, a Hessian slot times `C` on each side.
    fn class_blocks(&self, class: usize, mut blocks: SubjectJointBlocks) -> SubjectJointBlocks {
        let scale = self.classes[class].scale();
        for (value, c) in blocks.eta_gradient.iter_mut().zip(scale) {
            *value *= c;
        }
        for row in &mut blocks.cross {
            for (value, c) in row.iter_mut().zip(scale) {
                *value *= c;
            }
        }
        for (row, c_row) in blocks.eta_hessian.iter_mut().zip(scale) {
            for (value, c) in row.iter_mut().zip(scale) {
                *value *= c_row * c;
            }
        }
        blocks
    }

    /// A subject's step in its state's coordinates from its step in the step's.
    fn state_step(&self, step: &[f64]) -> Vec<f64> {
        match &self.subject {
            Some(subject) => subject.latent(step),
            None => self
                .classes
                .iter()
                .zip(self.step_ranges())
                .flat_map(|(class, range)| class.state_step(&step[range]))
                .collect(),
        }
    }

    /// A subject's step in `eta` from its step in the step's coordinates.
    fn eta_step(&self, step: &[f64]) -> Vec<f64> {
        match &self.subject {
            Some(subject) => subject.latent(step),
            None => self.eta(&self.state_step(step)),
        }
    }

    /// The length in `eta` of a subject's step in the step's coordinates.
    fn eta_step_norm(&self, step: &[f64]) -> f64 {
        match &self.subject {
            Some(subject) => subject.latent_step_norm(step),
            None => self
                .eta_step(step)
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt(),
        }
    }

    /// A subject's random effects from its state, class after class.
    fn eta(&self, state: &[f64]) -> Vec<f64> {
        self.classes
            .iter()
            .zip(self.state_ranges())
            .flat_map(|(class, range)| class.eta(&state[range]))
            .collect()
    }

    /// A subject's gradient with respect to its state from the one in the step's coordinates.
    #[cfg(test)]
    fn state_covector(&self, gradient: &[f64]) -> Vec<f64> {
        self.classes
            .iter()
            .zip(self.step_ranges())
            .flat_map(|(class, range)| class.state_covector(&gradient[range]))
            .collect()
    }

    /// A subject's gradient with respect to its state as one in the step's coordinates.
    #[cfg(test)]
    fn to_step_covector(&self, covector: &[f64]) -> Vec<f64> {
        self.classes
            .iter()
            .zip(self.state_ranges())
            .flat_map(|(class, range)| class.to_step_covector(&covector[range]))
            .collect()
    }

    /// The norm of a subject's gradient with respect to its `eta` itself. Infinite where a
    /// class's covariance cannot be solved with, which the safeguard reads as past any ceiling.
    fn eta_gradient_norm(&self, gradient: &[f64]) -> f64 {
        if let Some(subject) = &self.subject {
            return subject.latent_gradient_norm(gradient);
        }
        let mut total = 0.0;
        for (class, range) in self.classes.iter().zip(self.step_ranges()) {
            match class.eta_covector(&gradient[range]) {
                Ok(in_eta) => total += in_eta.iter().map(|v| v * v).sum::<f64>(),
                Err(_) => return f64::INFINITY,
            }
        }
        total.sqrt()
    }

    /// What a subject adds to the gradient the fit stops on ([`ClassBasis::stop_terms`]), over
    /// every class.
    fn stop_terms(
        &self,
        state: &[f64],
        gradient: &[f64],
        theta_dim: usize,
    ) -> Result<(Vec<f64>, f64)> {
        let mut correction = vec![0.0; theta_dim];
        let mut latent = 0.0;
        for ((class, state_range), step_range) in self
            .classes
            .iter()
            .zip(self.state_ranges())
            .zip(self.step_ranges())
        {
            let (class_correction, class_latent) =
                class.stop_terms(&state[state_range], &gradient[step_range], theta_dim)?;
            for (total, value) in correction.iter_mut().zip(class_correction) {
                *total += value;
            }
            latent += class_latent;
        }
        Ok((correction, latent))
    }
}

/// One subject's contribution to an [`Evaluation`].
struct SubjectEvaluation {
    merit: f64,
    theta_gradient: Vec<f64>,
    eta_gradient: Vec<f64>,
    model: ModelBlocks,
    logdet_gradient: Vec<f64>,
    logdet_damping: f64,
    mixture_classes: Option<Vec<MixtureClassState>>,
    /// The subject's [`LatentBasis::stop_terms`] and its gradient norm with respect to `eta`.
    stop_correction: Vec<f64>,
    stop_latent: f64,
    eta_gradient_norm: f64,
}

fn theta_order_to_coordinates(base: &JointCoordinates, theta: &[f64]) -> JointCoordinates {
    base.with_theta_order_vec(theta)
}

/// The Laplace term or the prior's normalizing term one class's merit adds to its joint blocks.
struct ClassMeritTerm {
    /// What the term adds to the class's joint objective as the blocks carry it.
    value: f64,
    /// Its gradient over `theta`.
    theta_gradient: Vec<f64>,
    /// Its gradient in the step's coordinates.
    step_gradient: Vec<f64>,
    /// The Laplace term's gradient over `[theta; state]`, which the secant model differences
    /// (zeros under the joint penalized merit).
    logdet_gradient: Vec<f64>,
    damping: f64,
}

/// One class's joint blocks at a subject's carried state, in the step's coordinates, with what
/// the merit adds to them: the blocks, the model's curvature (`J`'s, plus the exact
/// log-determinant blocks under `LogDetCurvature::Exact`), and the merit's own term. The class's
/// merit is `blocks.conditional_nll + term.value`.
///
/// Under the centered state the blocks are `subject_whitened_joint_blocks_at`'s (the joint
/// conditional objective, the prior's normalizing term included) and the Laplace term is
/// `0.5 ln|A + Omega^-1| - 0.5 q ln 2 pi`. Under the non-centered one they are
/// `subject_moving_joint_blocks_at`'s (`f + 0.5 w'w`, without that normalizing term) and the
/// Laplace term is `0.5 ln|I + B^T A B|`, which is the same sum; the joint penalized merit, which
/// has the normalizing term and no Laplace one, adds `0.5 ln|Omega(c)| + 0.5 q ln 2 pi` there.
#[allow(clippy::too_many_arguments)]
fn class_evaluation(
    model: &ExecutableModelPlan,
    subject: &mantra_data::SubjectEvents,
    state: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    basis: &LatentBasis,
    class: usize,
    merit: SimultaneousMerit,
    logdet_curvature: LogDetCurvature,
    solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(SubjectJointBlocks, ModelBlocks, ClassMeritTerm)> {
    // The blocks read the subject's own covariates, as every per-subject caller binds them; on
    // the population plan a covariate read was unresolved and every fit reading one failed.
    let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
    let model = bound.as_ref().unwrap_or(model);
    let class_basis = &basis.classes[class];
    let centered = class_basis.centered();
    let blocks = basis.class_blocks(
        class,
        if centered {
            subject_whitened_joint_blocks_at(model, subject, state, precomputed, solver)?
        } else {
            subject_moving_joint_blocks_at(model, subject, state, precomputed, solver)?
        },
    );
    let mut model_blocks = ModelBlocks::from_joint(&blocks);
    let theta_dim = blocks.theta_gradient.len();
    let normalizer = 0.5 * model.eta_dimension() as f64 * math::ln(2.0 * std::f64::consts::PI);
    let term = match merit {
        SimultaneousMerit::JointPenalized if centered => ClassMeritTerm {
            value: 0.0,
            theta_gradient: vec![0.0; theta_dim],
            step_gradient: vec![0.0; class_basis.step_dimension()],
            logdet_gradient: vec![0.0; theta_dim + state.len()],
            damping: 0.0,
        },
        SimultaneousMerit::JointPenalized => {
            // The eta prior's normalizing term, a function of the Omega coordinates alone (the
            // last of `theta`).
            let (half_log_determinant, gradient, hessian) =
                precomputed.half_prior_log_determinant()?;
            let offset = theta_dim - gradient.len();
            let mut theta_gradient = vec![0.0; theta_dim];
            theta_gradient[offset..].copy_from_slice(&gradient);
            for (a, row) in hessian.iter().enumerate() {
                for (b, value) in row.iter().enumerate() {
                    model_blocks.theta_hessian[offset + a][offset + b] += value;
                }
            }
            ClassMeritTerm {
                value: half_log_determinant + normalizer,
                theta_gradient,
                step_gradient: vec![0.0; class_basis.step_dimension()],
                logdet_gradient: vec![0.0; theta_dim + state.len()],
                damping: 0.0,
            }
        }
        SimultaneousMerit::LaplaceAtCurrentEta => {
            let (value, theta_gradient, state_gradient, damping) = match logdet_curvature {
                LogDetCurvature::Excluded | LogDetCurvature::Secant => {
                    if centered {
                        subject_half_logdet_and_gradient_at(
                            model,
                            subject,
                            state,
                            precomputed,
                            solver,
                        )?
                    } else {
                        subject_moving_half_logdet_and_gradient_at(
                            model,
                            subject,
                            state,
                            precomputed,
                            solver,
                        )?
                    }
                }
                LogDetCurvature::Exact => {
                    let jet = if centered {
                        subject_half_logdet_jet_at(model, subject, state, precomputed, solver)?
                    } else {
                        subject_moving_half_logdet_jet_at(
                            model,
                            subject,
                            state,
                            precomputed,
                            solver,
                        )?
                    };
                    model_blocks.add_logdet_jet(&jet, class_basis);
                    (jet.value, jet.theta_gradient, jet.eta_gradient, jet.damping)
                }
            };
            ClassMeritTerm {
                value: if centered { value - normalizer } else { value },
                step_gradient: class_basis.to_step_covector(&state_gradient),
                logdet_gradient: theta_gradient
                    .iter()
                    .chain(&state_gradient)
                    .copied()
                    .collect(),
                theta_gradient,
                damping,
            }
        }
    };
    Ok((blocks, model_blocks, term))
}

/// Every class of `model` (one for a plan without a mixture) at its current `theta`: its bound
/// plan, its Omega derivatives, and the coordinates its random effects are carried in.
fn latent_basis(
    model: &ExecutableModelPlan,
    coordinates: LatentCoordinates,
) -> Result<(
    Vec<ExecutableModelPlan>,
    Vec<OmegaPrecomputedDerivatives>,
    LatentBasis,
)> {
    let (class_models, shares_chart): (Vec<ExecutableModelPlan>, Vec<bool>) =
        match &model.population_mixture {
            None => (vec![model.clone()], vec![true]),
            Some(mixture) => (
                mixture
                    .classes
                    .iter()
                    .map(|class| bind_mixture_class(model, class))
                    .collect::<Result<_>>()?,
                mixture
                    .classes
                    .iter()
                    .map(|class| mixture_class_omega_override_segment(model, class).is_none())
                    .collect(),
            ),
        };
    let precomputed: Vec<OmegaPrecomputedDerivatives> = class_models
        .iter()
        .map(OmegaPrecomputedDerivatives::for_omega)
        .collect::<Result<_>>()?;
    let basis = LatentBasis::new(
        precomputed
            .iter()
            .zip(&shares_chart)
            .map(|(class, shares)| ClassBasis::of(class, coordinates, *shares))
            .collect::<Result<_>>()?,
    )?;
    Ok((class_models, precomputed, basis))
}

/// `result` with the subject named in its error (issue #490). An error that ends a fit, or that
/// refuses a trial, says whose records it is out of; its kind is kept.
fn naming_subject<T>(subject: &SubjectId, result: Result<T>) -> Result<T> {
    let named = |message: String| format!("subject {}: {message}", subject.0);
    result.map_err(|error| match error {
        MantraError::Validation(message) => MantraError::Validation(named(message)),
        MantraError::Unsupported(message) => MantraError::Unsupported(named(message)),
        MantraError::Numerical(message) => MantraError::Numerical(named(message)),
        MantraError::OdeSolverFailure { kind, message } => MantraError::OdeSolverFailure {
            kind,
            message: named(message),
        },
        other @ (MantraError::Serialization(_) | MantraError::Io(_)) => other,
    })
}

/// Sums the subjects' contributions into an [`Evaluation`]. `model_theta_dim` is the number of
/// `theta`'s coordinates before a fitted mixture's weights, which the stop test's correction is
/// over.
fn assemble_evaluation(
    per_subject: Vec<Result<SubjectEvaluation>>,
    basis: LatentBasis,
    mixture: bool,
) -> Result<Evaluation> {
    let n = per_subject.len();
    let mut merit_value = 0.0;
    let mut theta_gradient: Option<Vec<f64>> = None;
    let mut stop_correction: Option<Vec<f64>> = None;
    let mut stop_latent = 0.0;
    let mut eta_gradient_max = 0.0_f64;
    let mut eta_gradients = Vec::with_capacity(n);
    let mut models = Vec::with_capacity(n);
    let mut logdet_gradients = Vec::with_capacity(n);
    let mut logdet_damping = 0.0_f64;
    let mut mixture_classes = Vec::with_capacity(n);
    for entry in per_subject {
        let subject = entry?;
        merit_value += subject.merit;
        let total = theta_gradient.get_or_insert_with(|| vec![0.0; subject.theta_gradient.len()]);
        for (t, a) in total.iter_mut().zip(&subject.theta_gradient) {
            *t += a;
        }
        let correction =
            stop_correction.get_or_insert_with(|| vec![0.0; subject.stop_correction.len()]);
        for (t, a) in correction.iter_mut().zip(&subject.stop_correction) {
            *t += a;
        }
        stop_latent += subject.stop_latent;
        eta_gradient_max = eta_gradient_max.max(subject.eta_gradient_norm);
        logdet_damping = logdet_damping.max(subject.logdet_damping);
        eta_gradients.push(subject.eta_gradient);
        models.push(subject.model);
        logdet_gradients.push(subject.logdet_gradient);
        if mixture {
            mixture_classes.push(subject.mixture_classes.ok_or_else(|| {
                MantraError::Numerical(
                    "evaluate_mixture: subject unexpectedly not mixture-typed".into(),
                )
            })?);
        }
    }
    let theta_gradient = theta_gradient.unwrap_or_default();
    // The theta gradient at fixed `w`: the correction is over the model's own coordinates, a
    // fitted mixture's weights after them are as they are.
    let mut at_fixed_latent = theta_gradient.clone();
    for (value, correction) in at_fixed_latent
        .iter_mut()
        .zip(stop_correction.unwrap_or_default())
    {
        *value += correction;
    }
    let stop_gradient_norm =
        (at_fixed_latent.iter().map(|g| g * g).sum::<f64>() + stop_latent).sqrt();
    Ok(Evaluation {
        merit: merit_value,
        theta_gradient,
        eta_gradients,
        model: models,
        logdet_gradients,
        logdet_damping,
        mixture_classes: mixture.then_some(mixture_classes),
        basis,
        stop_gradient_norm,
        stop_theta: at_fixed_latent,
        stop_latent,
        eta_gradient_max,
    })
}

/// Dispatches to [`evaluate_mixture`] for a `population_mixture` plan (issue #175), or the
/// ordinary single-class evaluation below otherwise. `states` are the subjects' carried random
/// effects in `coordinates`.
fn evaluate(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    merit: SimultaneousMerit,
    logdet_curvature: LogDetCurvature,
    coordinates: LatentCoordinates,
    states: &[Vec<f64>],
) -> Result<Evaluation> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        evaluate_in_region(
            model,
            population,
            policy,
            merit,
            logdet_curvature,
            coordinates,
            states,
        )
    })?
}

/// [`evaluate`], inside the region it opened.
fn evaluate_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    merit: SimultaneousMerit,
    logdet_curvature: LogDetCurvature,
    coordinates: LatentCoordinates,
    states: &[Vec<f64>],
) -> Result<Evaluation> {
    if model.population_mixture.is_some() {
        return evaluate_mixture(
            model,
            population,
            policy,
            merit,
            logdet_curvature,
            coordinates,
            states,
        );
    }
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let basis = LatentBasis::new(vec![ClassBasis::of(&precomputed, coordinates, true)?])?;
    let per_subject: Vec<Result<SubjectEvaluation>> = mantra_exec::map_indexed(
        mantra_exec::Axis::Subject,
        population.subjects.len().min(states.len()),
        |index| {
            let state = &states[index];
            let (blocks, model_blocks, term) = naming_subject(
                &population.subjects[index].subject,
                class_evaluation(
                    model,
                    &population.subjects[index],
                    state,
                    &precomputed,
                    &basis,
                    0,
                    merit,
                    logdet_curvature,
                    policy.generic_ode_solver,
                ),
            )?;
            let theta_gradient: Vec<f64> = blocks
                .theta_gradient
                .iter()
                .zip(&term.theta_gradient)
                .map(|(a, b)| a + b)
                .collect();
            let eta_gradient: Vec<f64> = blocks
                .eta_gradient
                .iter()
                .zip(&term.step_gradient)
                .map(|(a, b)| a + b)
                .collect();
            let (stop_correction, stop_latent) =
                basis.stop_terms(state, &eta_gradient, theta_gradient.len())?;
            Ok(SubjectEvaluation {
                merit: blocks.conditional_nll + term.value,
                eta_gradient_norm: basis.eta_gradient_norm(&eta_gradient),
                theta_gradient,
                eta_gradient,
                model: model_blocks,
                logdet_gradient: term.logdet_gradient,
                logdet_damping: term.damping,
                mixture_classes: None,
                stop_correction,
                stop_latent,
            })
        },
    );
    assemble_evaluation(per_subject, basis, false)
}

/// Combines each class's own [`MixtureClassState`] into one subject's dense responsibility-
/// weighted arrow block (issue #175) — the second derivative of `-logsumexp_k(ln w_k - f_ik)`,
/// applied to each class's own *unprofiled* `[theta; eta_ik]` quadratic model (`raw_blocks`)
/// rather than `mixture_information.rs`'s profiled, mode-converged one (that module's Louis'-
/// identity combination assumes `eta` sits at a converged mode and drops it as a live
/// coordinate — this does not). Derived directly by differentiating `M = -logsumexp_k(a_k)`,
/// `a_k = ln(w_k) - f_k(theta, eta_k)`, twice: with `G_k` each class's own full gradient embedded
/// in `z = [theta; eta_i1; ...; eta_iK]` (nonzero only in its own `theta`/`eta_k` slots) and
/// `Ḡ = sum_k P_k G_k` (`M`'s own joint gradient, `P_k` the softmax responsibility),
///
/// `dM/dz = sum_k P_k G_k`,
/// `d²M/dz² = sum_k P_k H_k_full − sum_k P_k (G_k − Ḡ)(G_k − Ḡ)ᵀ`,
///
/// where `H_k_full` is class `k`'s own Hessian embedded the same way (block-diagonal in class:
/// class `k`'s quadratic model never touches class `l`'s `eta`). Expanding per block (theta shared
/// across all classes, `q` each class's own per-subject random-effect dimension):
///
/// - `theta`-`theta`: `sum_k P_k*H_tt_k − sum_k P_k*(g_k^theta−ḡ)(g_k^theta−ḡ)ᵀ`, `ḡ = sum_k P_k*g_k^theta`.
/// - `theta`-`eta_k` (class `k`'s own slice): `P_k*H_te_k − P_k*(g_k^theta−ḡ)⊗g_k^eta`.
/// - `eta_k`-`eta_k` (diagonal): `P_k*H_ee_k − P_k*(1−P_k)*g_k^eta⊗g_k^eta`.
/// - `eta_k`-`eta_l`, `k != l`: `+P_k*P_l*g_k^eta⊗g_l^eta` — pure responsibility-outer-product
///   coupling (the only source of dense cross-class structure here, since `H_k_full` itself never
///   couples two classes); no counterpart in `mixture_information.rs`, which never carries more
///   than one class's contribution as a live coordinate at once.
///
/// Verified against finite differences of the merit directly at a genuinely off-mode `eta`
/// (`joint_simultaneous::tests::combine_mixture_classes_matches_finite_differences_off_mode`) —
/// the correctness gate for this derivation, since the entire point of a joint method is to
/// evaluate away from the conditional modes.
fn combine_mixture_classes(classes: &[MixtureClassState]) -> ModelBlocks {
    let theta_dim = classes[0].theta_gradient.len();
    let q = classes[0].eta_gradient.len();
    let total_eta_dim = classes.len() * q;

    let mut theta_bar = vec![0.0; theta_dim];
    for class in classes {
        for (t, g) in theta_bar.iter_mut().zip(&class.theta_gradient) {
            *t += class.responsibility * g;
        }
    }

    let mut theta_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    let mut cross = vec![vec![0.0; total_eta_dim]; theta_dim];
    let mut eta_hessian = vec![vec![0.0; total_eta_dim]; total_eta_dim];

    for (k, class) in classes.iter().enumerate() {
        if !class.admissible {
            // Nothing reads this state: a unit curvature keeps the block solvable and, with a
            // zero gradient, its step zero.
            for m in 0..q {
                eta_hessian[k * q + m][k * q + m] = 1.0;
            }
            continue;
        }
        let p = class.responsibility;
        let theta_dev: Vec<f64> = class
            .theta_gradient
            .iter()
            .zip(&theta_bar)
            .map(|(g, bar)| g - bar)
            .collect();
        for c in 0..theta_dim {
            for e in 0..theta_dim {
                theta_hessian[c][e] +=
                    p * class.raw_blocks.theta_hessian[c][e] - p * theta_dev[c] * theta_dev[e];
            }
        }
        for c in 0..theta_dim {
            for m in 0..q {
                cross[c][k * q + m] +=
                    p * class.raw_blocks.cross[c][m] - p * theta_dev[c] * class.eta_gradient[m];
            }
        }
        for m in 0..q {
            for n in 0..q {
                eta_hessian[k * q + m][k * q + n] += p * class.raw_blocks.eta_hessian[m][n]
                    - p * (1.0 - p) * class.eta_gradient[m] * class.eta_gradient[n];
            }
        }
        for (l, other) in classes.iter().enumerate() {
            if l == k {
                continue;
            }
            let coupling = p * other.responsibility;
            for m in 0..q {
                for n in 0..q {
                    eta_hessian[k * q + m][l * q + n] +=
                        coupling * class.eta_gradient[m] * other.eta_gradient[n];
                }
            }
        }
    }

    ModelBlocks {
        theta_hessian,
        cross,
        eta_hessian,
    }
}

/// The `MixtureWeights::Fit` additive-log-ratio simplex chart's Jacobian/Hessian tensor at one
/// natural weight point (issue #175's `JointSimultaneous` weight-block extension) — a
/// population-level quantity, built once per evaluation (never per subject), mirroring
/// `mixture_information.rs`'s own "one jacobian applies to every subject" comment.
struct SimplexChart {
    /// `dw_k/d(phi_a)`, `K x (K-1)`.
    jacobian: Vec<Vec<f64>>,
    /// `d²w_k/d(phi_a)d(phi_b)`, `K x (K-1) x (K-1)`.
    second_derivatives: Vec<Vec<Vec<f64>>>,
}

impl SimplexChart {
    fn new(weights: &[f64]) -> Result<Self> {
        let simplex = mantra_manifolds::ProbabilitySimplexPoint::new(weights.to_vec())?;
        Ok(Self {
            jacobian: simplex.coordinate_jacobian()?,
            second_derivatives: simplex.second_coordinate_derivatives()?,
        })
    }
}

/// Extends [`combine_mixture_classes`]'s output with `MixtureWeights::Fit`'s weight-simplex hub
/// block (issue #175), for one subject. Returns `(augmented ModelBlocks, gradient tail)` — the
/// tail is appended to the subject's own `theta_gradient` by the caller. `chart = None`
/// reproduces `combine_mixture_classes`'s output verbatim with an empty tail (`Fixed` weights or
/// no mixture), so every existing non-weight-fitting call site is unaffected bit for bit.
///
/// `combine_mixture_classes`'s own theta-theta/theta-eta/eta-eta blocks have no weight
/// dependence (`w_k` never appears in that function), so they are reused verbatim. Only new
/// terms are added, and only when `chart.is_some()`:
///
/// `M = -logsumexp_k(ln w_k - f_k(theta, eta_k))`, `P_k` the softmax responsibility. In *natural*
/// (unconstrained, pre-chart) `w_k` coordinates, by the same quotient-rule derivation
/// `mixture_information.rs`'s own doc comment already uses for the profiled (mode-converged)
/// path:
///
/// - `d(M)/d(w_k) = -P_k/w_k`
/// - `d²(M)/d(w_k)d(w_l) = (P_k/w_k)*(P_l/w_l)`
/// - `d²(M)/d(w_k)d(theta_c) = (P_k/w_k)*(g_k^theta[c] - g_bar^theta[c])`, `g_bar = sum_k P_k g_k^theta`
///
/// — identical in form to the profiled path (the weight derivative never touches `f_k` itself,
/// so this part of the derivation doesn't care whether `f_k` is a profiled marginal NLL or, as
/// here, an unprofiled per-class joint objective). The fourth term is genuinely new — it has no
/// counterpart in `mixture_information.rs`, which profiles `eta` out before this point (a
/// previous session's doc comment claimed the weight block "doesn't involve eta"; this term is
/// the counterexample, confirmed by finite differences on a hand-built toy example before this
/// was written and again by the committed oracle below):
///
/// - `d²(M)/d(w_k)d(eta_j) = dP_j/dw_k * g_j^eta`, where
///   `dP_j/dw_k = delta_{jk}*(P_j/w_j) - P_j*P_k/w_k` (standard softmax-derivative identity).
///
/// Each natural quantity is chained through `chart`'s `jacobian`/`second_derivatives` exactly
/// like `mixture_information.rs`'s own `phi_gradient`/`phi_hessian`/`phi_theta_cross`
/// construction (ordinary multivariable chain rule; `phi_hessian` needs the second-derivative
/// correction because the natural-to-chart map is nonlinear, `phi_theta_cross`/`phi_eta_cross`
/// don't, since `theta`/`eta` don't themselves route through the chart) — verified end to end
/// against finite differences in
/// [`tests::combine_mixture_classes_with_weight_block_matches_finite_differences`]. The embedded
/// `ModelBlocks` places the `K-1`-dimensional weight block after `theta`: `theta_hessian` grows
/// to `(theta_dim + K - 1)²`, `cross` gains `K - 1` new rows (`phi_eta_cross`); `eta_hessian` is
/// untouched (weight never enters an eta-eta second derivative).
fn combine_mixture_classes_with_weight_block(
    classes: &[MixtureClassState],
    chart: Option<&SimplexChart>,
) -> (ModelBlocks, Vec<f64>) {
    let base = combine_mixture_classes(classes);
    let Some(chart) = chart else {
        return (base, Vec::new());
    };
    let theta_dim = base.theta_hessian.len();
    let q = classes[0].eta_gradient.len();
    let num_classes = classes.len();
    let free_dim = num_classes - 1;

    let mut theta_bar = vec![0.0; theta_dim];
    for class in classes {
        for (t, g) in theta_bar.iter_mut().zip(&class.theta_gradient) {
            *t += class.responsibility * g;
        }
    }

    let mut weight_gradient_natural = vec![0.0; num_classes];
    let mut weight_hessian_natural = vec![vec![0.0; num_classes]; num_classes];
    let mut weight_theta_cross_natural = vec![vec![0.0; theta_dim]; num_classes];
    for (k, class_k) in classes.iter().enumerate() {
        weight_gradient_natural[k] = -class_k.responsibility / class_k.weight;
        for (l, class_l) in classes.iter().enumerate() {
            weight_hessian_natural[k][l] = (class_k.responsibility / class_k.weight)
                * (class_l.responsibility / class_l.weight);
        }
        for c in 0..theta_dim {
            weight_theta_cross_natural[k][c] = (class_k.responsibility / class_k.weight)
                * (class_k.theta_gradient[c] - theta_bar[c]);
        }
    }

    // `d²M/d(w_k)d(eta_j)`, `K x (K*q)` — see this function's own doc comment.
    let mut weight_eta_cross_natural = vec![vec![0.0; num_classes * q]; num_classes];
    for (k, class_k) in classes.iter().enumerate() {
        for (j, class_j) in classes.iter().enumerate() {
            let coefficient = if j == k {
                (class_k.responsibility / class_k.weight) * (1.0 - class_k.responsibility)
            } else {
                -(class_j.responsibility * class_k.responsibility) / class_k.weight
            };
            for m in 0..q {
                weight_eta_cross_natural[k][j * q + m] = coefficient * class_j.eta_gradient[m];
            }
        }
    }

    // Chain through the ALR chart (mirrors `mixture_information.rs`'s own construction).
    let mut phi_gradient = vec![0.0; free_dim];
    for k in 0..num_classes {
        for a in 0..free_dim {
            phi_gradient[a] += weight_gradient_natural[k] * chart.jacobian[k][a];
        }
    }
    let mut phi_hessian = vec![vec![0.0; free_dim]; free_dim];
    for a in 0..free_dim {
        for b in 0..free_dim {
            let mut value = 0.0;
            for k in 0..num_classes {
                for l in 0..num_classes {
                    value +=
                        weight_hessian_natural[k][l] * chart.jacobian[k][a] * chart.jacobian[l][b];
                }
                value += weight_gradient_natural[k] * chart.second_derivatives[k][a][b];
            }
            phi_hessian[a][b] = value;
        }
    }
    let mut phi_theta_cross = vec![vec![0.0; theta_dim]; free_dim];
    for a in 0..free_dim {
        for c in 0..theta_dim {
            let mut value = 0.0;
            for k in 0..num_classes {
                value += weight_theta_cross_natural[k][c] * chart.jacobian[k][a];
            }
            phi_theta_cross[a][c] = value;
        }
    }
    let eta_dim = num_classes * q;
    let mut phi_eta_cross = vec![vec![0.0; eta_dim]; free_dim];
    for a in 0..free_dim {
        for idx in 0..eta_dim {
            let mut value = 0.0;
            for k in 0..num_classes {
                value += weight_eta_cross_natural[k][idx] * chart.jacobian[k][a];
            }
            phi_eta_cross[a][idx] = value;
        }
    }

    // Embed into a `(theta_dim + free_dim)`-sized ModelBlocks.
    let hub_dim = theta_dim + free_dim;
    let mut theta_hessian = vec![vec![0.0; hub_dim]; hub_dim];
    for (c, row) in base.theta_hessian.iter().enumerate() {
        theta_hessian[c][..theta_dim].copy_from_slice(row);
    }
    for a in 0..free_dim {
        for c in 0..theta_dim {
            theta_hessian[theta_dim + a][c] = phi_theta_cross[a][c];
            theta_hessian[c][theta_dim + a] = phi_theta_cross[a][c];
        }
        for b in 0..free_dim {
            theta_hessian[theta_dim + a][theta_dim + b] = phi_hessian[a][b];
        }
    }
    let cross: Vec<Vec<f64>> = base.cross.into_iter().chain(phi_eta_cross).collect();

    (
        ModelBlocks {
            theta_hessian,
            cross,
            eta_hessian: base.eta_hessian,
        },
        phi_gradient,
    )
}

/// The `population_mixture` analogue of [`evaluate`] (issue #175): each subject's state is the
/// concatenation of every class's own, and the merit is `sum_i -logsumexp_k(ln w_k - f_ik)` in
/// place of the single-class `sum_i f_i`. Each class, once bound via `bind_mixture_class`, is an
/// ordinary non-mixture plan whose own joint blocks and merit term ([`class_evaluation`]) are
/// exactly what the non-mixture path uses, in that class's own coordinates.
/// `combine_mixture_classes` does the only genuinely new part: the responsibility-weighted
/// combination across classes.
///
/// `MixtureWeights::Fit` (issue #175) adds its own weight-simplex hub block via
/// [`combine_mixture_classes_with_weight_block`] — built once per call (`chart` below), not per
/// subject, since it depends only on the population-level weight values.
fn evaluate_mixture(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    merit: SimultaneousMerit,
    logdet_curvature: LogDetCurvature,
    coordinates: LatentCoordinates,
    states: &[Vec<f64>],
) -> Result<Evaluation> {
    let mixture = model.population_mixture.as_ref().ok_or_else(|| {
        MantraError::Numerical("evaluate_mixture called without a population_mixture".into())
    })?;
    let weights = mixture.weights.values().to_vec();
    let chart = if matches!(mixture.weights, MixtureWeights::Fit { .. }) {
        Some(SimplexChart::new(&weights)?)
    } else {
        None
    };
    let (class_models, precomputed, basis) = latent_basis(model, coordinates)?;
    let state_ranges = basis.state_ranges();
    let model_theta_dim = read_coordinates(model)?.to_theta_order_vec().len()
        - chart.as_ref().map_or(0, |_| weights.len() - 1);

    let per_subject: Vec<Result<SubjectEvaluation>> = mantra_exec::map_indexed(
        mantra_exec::Axis::Subject,
        population.subjects.len().min(states.len()),
        |index| {
            let (subject, state) = (&population.subjects[index], &states[index]);
            let mut classes = Vec::with_capacity(class_models.len());
            let mut theta_dim = 0usize;
            let mut logdet_damping_max = 0.0_f64;
            let admissible = naming_subject(
                &subject.subject,
                mantra_engine::frem::admissible_classes(model, subject),
            )?;
            for (k, (class_model, precomputed)) in class_models.iter().zip(&precomputed).enumerate()
            {
                if !admissible.contains(&k) {
                    let q = basis.classes[k].step_dimension();
                    classes.push((
                        f64::INFINITY,
                        MixtureClassState::inadmissible(weights[k], model_theta_dim, q),
                        vec![0.0; model_theta_dim + state_ranges[k].len()],
                    ));
                    theta_dim = model_theta_dim;
                    continue;
                }
                let (mut blocks, mut raw_blocks, mut term) = naming_subject(
                    &subject.subject,
                    class_evaluation(
                        class_model,
                        subject,
                        &state[state_ranges[k].clone()],
                        precomputed,
                        &basis,
                        k,
                        merit,
                        logdet_curvature,
                        policy.generic_ode_solver,
                    ),
                )?;
                theta_dim = blocks.theta_gradient.len();
                // Issue #260: a class with its own covariance override never sees the plan's base
                // Omega, but `class_model`'s blocks are differentiated with respect to the
                // override matrix's coordinates. Drop those derivatives, of the joint blocks and
                // of the merit's own term, so the shared Omega slots carry only the classes that
                // depend on it.
                if let Some(segment) =
                    mixture_class_omega_override_segment(model, &mixture.classes[k])
                {
                    mask_theta_vector(&mut blocks.theta_gradient, &segment);
                    mask_theta_square(&mut raw_blocks.theta_hessian, &segment);
                    mask_theta_rows(&mut raw_blocks.cross, &segment);
                    mask_theta_vector(&mut term.theta_gradient, &segment);
                    mask_theta_vector(&mut term.logdet_gradient[..theta_dim], &segment);
                }
                logdet_damping_max = logdet_damping_max.max(term.damping);
                classes.push((
                    blocks.conditional_nll + term.value,
                    MixtureClassState {
                        weight: weights[k],
                        // Filled in below once every class's `f_k` is known.
                        responsibility: 0.0,
                        theta_gradient: blocks
                            .theta_gradient
                            .iter()
                            .zip(&term.theta_gradient)
                            .map(|(a, b)| a + b)
                            .collect(),
                        eta_gradient: blocks
                            .eta_gradient
                            .iter()
                            .zip(&term.step_gradient)
                            .map(|(a, b)| a + b)
                            .collect(),
                        raw_blocks,
                        admissible: true,
                    },
                    term.logdet_gradient,
                ));
            }
            // Numerically stable `-logsumexp_k(ln w_k - f_k)` and its softmax responsibilities.
            let log_weighted: Vec<f64> = classes
                .iter()
                .map(|(f_k, class, _)| math::ln(class.weight) - f_k)
                .collect();
            let m = log_weighted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
            let merit_value = -(m + math::ln(sum_exp));
            let mut theta_gradient = vec![0.0; theta_dim];
            let mut eta_gradient = Vec::new();
            let mut logdet_gradient = Vec::new();
            let mut mixture_classes = Vec::with_capacity(class_models.len());
            for ((_, mut class, class_logdet_gradient), a_k) in
                classes.into_iter().zip(&log_weighted)
            {
                let responsibility = math::exp(a_k - m) / sum_exp;
                class.responsibility = responsibility;
                for (t, g) in theta_gradient.iter_mut().zip(&class.theta_gradient) {
                    *t += responsibility * g;
                }
                eta_gradient.extend(class.eta_gradient.iter().map(|g| responsibility * g));
                logdet_gradient.extend(class_logdet_gradient);
                mixture_classes.push(class);
            }
            let (stop_correction, stop_latent) =
                basis.stop_terms(state, &eta_gradient, theta_dim)?;
            let (model_blocks, weight_gradient_tail) =
                combine_mixture_classes_with_weight_block(&mixture_classes, chart.as_ref());
            theta_gradient.extend(weight_gradient_tail);
            Ok(SubjectEvaluation {
                merit: merit_value,
                eta_gradient_norm: basis.eta_gradient_norm(&eta_gradient),
                theta_gradient,
                eta_gradient,
                model: model_blocks,
                logdet_gradient,
                logdet_damping: logdet_damping_max,
                mixture_classes: Some(mixture_classes),
                stop_correction,
                stop_latent,
            })
        },
    );
    assemble_evaluation(per_subject, basis, true)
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

/// Rescales a subject's own step, in the step's coordinates, down to `cap` in place, preserving
/// direction, when its length in the eta coordinates exceeds the cap. A no-op otherwise.
fn clip_subject_eta_step(step: &mut [f64], cap: f64, basis: &LatentBasis) {
    let norm = basis.eta_step_norm(step);
    if norm > cap {
        let scale = cap / norm;
        for v in step.iter_mut() {
            *v *= scale;
        }
    }
}

/// The damped joint Newton step through the arrow structure: `(H + lambda M) delta = -g` over
/// `[theta; u_1; ..; u_N]` with `H` the model's arrow matrix ([`ModelBlocks`]) in the step's
/// coordinates and `M` the identity on `theta` and [`LatentBasis::eta_metric`] on a subject's
/// block, which is `lambda I` on its `eta`. Returns `None` when a damped block is not positive
/// definite (the caller raises `lambda`). Also returns the predicted reduction of the *undamped*
/// quadratic model. The steps are in the step's coordinates too.
fn arrow_step(
    gradient: JointGradient<'_>,
    model: &[ModelBlocks],
    lambda: f64,
    per_subject_safeguard: PerSubjectSafeguard,
    basis: &LatentBasis,
) -> Result<Option<(Vec<f64>, Vec<Vec<f64>>, f64)>> {
    let theta_dim = gradient.theta.len();
    let n = model.len();
    // Per-subject damped eta factors, and their contributions to the Schur complement / RHS.
    let mut schur = vec![vec![0.0; theta_dim]; theta_dim];
    let mut rhs: Vec<f64> = gradient.theta.iter().map(|g| -g).collect();
    let mut eta_lowers = Vec::with_capacity(n);
    for (blocks, eta_gradient) in model.iter().zip(gradient.etas) {
        // `lambda I` on this subject's eta, in the basis the block is held in.
        let mut damped = blocks.eta_hessian.clone();
        for (row, metric_row) in damped.iter_mut().zip(&basis.eta_metric) {
            for (value, metric) in row.iter_mut().zip(metric_row) {
                *value += lambda * metric;
            }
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
    for ((blocks, eta_gradient), lower) in model.iter().zip(gradient.etas).zip(&eta_lowers) {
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
            clip_subject_eta_step(delta_eta, PER_SUBJECT_ETA_STEP_CAP, basis);
        }
    }
    // Predicted reduction of the undamped model: -g·delta - ½ delta·H·delta.
    let mut g_dot = gradient
        .theta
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
    for ((blocks, eta_gradient), delta_eta) in model.iter().zip(gradient.etas).zip(&delta_etas) {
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
        // The theta block is in chart units (the eta blocks are whitened, so their unit is one):
        // its damping margin is a fraction of its own largest entry (issue #278).
        let theta_lower = cholesky_with_damping_floor_in_units(
            &theta_block,
            &mut block_damping,
            diagonal_unit(&theta_block),
        )?;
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
/// metric, the latent slots of the system and of the returned steps in the step's coordinates
/// (`basis` measures a subject's step in `eta` for the safeguard's cap). Returns
/// `(delta_theta, delta_etas, predicted reduction, hit_boundary, metric step norm, metric
/// damping)`.
fn trust_region_step(
    joint_gradient: JointGradient<'_>,
    model: &[ModelBlocks],
    delta: f64,
    metric_kind: TrustRegionMetric,
    per_subject_safeguard: PerSubjectSafeguard,
    basis: &LatentBasis,
) -> Result<(Vec<f64>, Vec<Vec<f64>>, f64, bool, f64, f64)> {
    let theta_dim = joint_gradient.theta.len();
    let q = joint_gradient.etas.first().map_or(0, |g| g.len());
    let operator = JointArrowOperator { theta_dim, model };
    let metric = BlockJacobiMetric::new(model, theta_dim, metric_kind)?;
    let gradient: Vec<f64> = joint_gradient
        .theta
        .iter()
        .chain(joint_gradient.etas.iter().flatten())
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
            clip_subject_eta_step(&mut step[range], PER_SUBJECT_ETA_STEP_CAP, basis);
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

/// The norm of the merit's gradient over `[theta; w_1; ..; w_N]`, which the fit converges on
/// and reports in either parameterization (issue #282: the theta gradient at fixed `w` and each
/// subject's gradient with respect to its `w`, bounded where Omega goes singular), and the
/// largest subject's gradient with respect to its `eta` itself, which the per-subject safeguard's
/// ceiling is in and `eta_gradient_norms` records.
/// Adds the fit's population prior (issue #202) to an evaluation at `theta` (the theta-order
/// vector, a fitted mixture's weights after it): the merit, the theta gradient at fixed state,
/// the stop gradient, and the theta hub block of the model's curvature, once (on the first
/// subject's block, which every arrow solve, operator and block-Jacobi metric sums over).
fn add_population_prior(
    evaluation: &mut Evaluation,
    prior: &crate::population_prior::BoundPopulationPrior,
    theta: &[f64],
) -> Result<()> {
    let term = prior.term(theta)?;
    evaluation.merit += term.value;
    for (value, add) in evaluation.theta_gradient.iter_mut().zip(&term.gradient) {
        *value += add;
    }
    for (value, add) in evaluation.stop_theta.iter_mut().zip(&term.gradient) {
        *value += add;
    }
    evaluation.stop_gradient_norm =
        (evaluation.stop_theta.iter().map(|g| g * g).sum::<f64>() + evaluation.stop_latent).sqrt();
    if let Some(first) = evaluation.model.first_mut() {
        let hub = first.theta_hessian.len();
        for (i, row) in first.theta_hessian.iter_mut().enumerate().take(hub) {
            for (j, value) in row.iter_mut().enumerate().take(hub) {
                *value += term.hessian[i][j];
            }
        }
    }
    Ok(())
}

fn joint_gradient_norm(evaluation: &Evaluation) -> (f64, f64) {
    (evaluation.stop_gradient_norm, evaluation.eta_gradient_max)
}

/// Adds `failures` to `excluded`, a subject's first failure kept.
fn exclude_failures(
    failures: &[mantra_engine::SubjectFailure],
    excluded: &mut BTreeMap<SubjectId, mantra_engine::SubjectFailure>,
) {
    for failure in failures {
        excluded
            .entry(failure.subject.clone())
            .or_insert_with(|| failure.clone());
    }
}

/// `population` without the `excluded` subjects, or `None` where there are none.
fn without(
    population: &SegmentedPopulation,
    excluded: &BTreeMap<SubjectId, mantra_engine::SubjectFailure>,
) -> Option<SegmentedPopulation> {
    (!excluded.is_empty())
        .then(|| population.filter_subjects(|s| !excluded.contains_key(&s.subject)))
}

/// `subject (reason)` of each excluded subject.
/// The subjects of `population` that can be in class `class` of `model`, or `None` where that is
/// all of them.
fn with_class(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    class: usize,
) -> Result<Option<SegmentedPopulation>> {
    if model.frem().is_none_or(|block| block.categories.is_none()) {
        return Ok(None);
    }
    let mut members = population.clone();
    let mut kept = Vec::with_capacity(members.subjects.len());
    for subject in members.subjects {
        if mantra_engine::frem::admissible_classes(model, &subject)?.contains(&class) {
            kept.push(subject);
        }
    }
    members.subjects = kept;
    Ok(Some(members))
}

fn failure_list(excluded: &BTreeMap<SubjectId, mantra_engine::SubjectFailure>) -> String {
    excluded
        .values()
        .map(|failure| format!("{} ({})", failure.subject.0, failure.message))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Fits an eta-only model by the simultaneous joint step (see the module doc). Supports
/// `population_mixture` fitting (issue #175) under both `MixtureWeights::Fixed` and `Fit` — the
/// latter's weight-simplex hub block is `combine_mixture_classes_with_weight_block`'s own doc
/// comment.
pub fn fit_joint_simultaneous_experimental(
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &JointSimultaneousConfig,
) -> Result<JointSimultaneousResult> {
    fit_named(initial, initial, population, policy, config)
}

/// Fits `initial`, `named` itself or the single-level form a structured plan runs in (issue #494,
/// `joint_structured.rs`): the population prior is `named`'s, on coordinates the two share one for
/// one, and the closing evaluation of a form reports the likelihood alone, its structure's own
/// fitter reporting the fit.
pub(crate) fn fit_named(
    named: &ExecutableModelPlan,
    initial: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &JointSimultaneousConfig,
) -> Result<JointSimultaneousResult> {
    // Per-thread counters outlive a fit; start this one's trace from zero.
    mantra_engine::eval_counts::reset();
    // So do the collectors `finalize_result` reads at the end (issue #276): without this the
    // result named the unconverged, damped and failed subjects of the fit before it.
    crate::clear_closure_cache();
    // An occasion- or group-level plan reaches this function in its single-level form
    // (`joint_structured.rs`, issue #494); as itself it is refused here.
    // Issue #81 axis 3 phase 6: `subject_whitened_joint_blocks_at` (the per-subject/per-class joint
    // `[theta; eta]` block this optimizer's Newton step is built from) calls
    // `conditional_nll_joint_gradient_hessian` directly — the same phase-4a-verified engine
    // closure every other optimizer's Subject-level residual-effect-binding support rests on, with
    // no separate residual-binding machinery of its own, for the mixture and non-mixture cases
    // alike (a `population_mixture` plan calls this once per class, each an ordinary non-mixture
    // plan from this closure's own point of view). The mixture-weight block's own gradient/Hessian
    // are composed mechanically from each class's already-correct per-class quantities, so no new
    // cross term is expected there either — verified below with an FD-oracle test on a fixture
    // declaring both a fitted mixture and a residual-effect binding, per this project's rule that
    // such a claim must be checked, not assumed by analogy with #175's own d^2/d(w)d(eta) finding.
    crate::catalog::validate_plan_structure(
        initial,
        OptimizerKind::JointSimultaneous.spec().entry_point,
    )?;
    // Issue #210: this optimizer's own theta assembly (`subject_whitened_joint_blocks_at`,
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
    crate::validate_fixed_effect_metric(
        OptimizerKind::JointSimultaneous.spec().entry_point,
        &config.fit,
    )?;
    config.fit.validate_for(
        OptimizerKind::JointSimultaneous.spec().family,
        OptimizerKind::JointSimultaneous.spec().entry_point,
    )?;
    config.fit.conditional_hessian_flag_below()?;
    crate::marginal_approximation::reject_for_entry_point(
        config.fit.marginal_approximation,
        OptimizerKind::JointSimultaneous.spec().entry_point,
    )?;
    crate::saddle_audit::reject_for_entry_point(
        &config.fit,
        OptimizerKind::JointSimultaneous.spec().entry_point,
    )?;
    if population.subjects.is_empty() {
        return Err(MantraError::Validation(
            "the population has no subjects".into(),
        ));
    }
    let fit = &config.fit;
    let latent_coordinates = if initial.frem().is_some() {
        LatentCoordinates::NonCentered
    } else {
        fit.latent_coordinates
    };
    let mut counters = JointSimultaneousCounters::default();
    let mut model = initial.clone();
    let mut coordinates = read_coordinates(&model)?;
    let mut theta = coordinates.to_theta_order_vec();
    // The carried state: each subject's random effects in `latent_coordinates`, class after
    // class. A conditional mode is taken as it is under the centered state, and under the
    // non-centered one in the coordinates its search left it in where its evaluation carries
    // them, never as `L^-1 eta` (issue #278).
    //
    // Under captured failures (issue #490) a subject whose evaluation fails here, in any class,
    // has no state to carry, so it is left out of the whole fit. The joint step moves every
    // subject's state with the parameters: one absent from the start cannot join at a later
    // point, which is where this optimizer differs from the ones that retry a captured subject.
    let mut excluded: BTreeMap<SubjectId, mantra_engine::SubjectFailure> = BTreeMap::new();
    let all_subjects = population;
    let fitted_subjects;
    let mut population = population;
    let mut states: Vec<Vec<f64>> = {
        let (class_models, precomputed, basis) = latent_basis(&model, latent_coordinates)?;
        match config.eta_initialization {
            EtaInitialization::Zero => {
                // No search is run for these states, so what fails is asked for by itself, and
                // only where a failure is to be captured.
                if policy.capture_subject_failures {
                    for (k, class_model) in class_models.iter().enumerate() {
                        let members = with_class(&model, population, k)?;
                        let members = members.as_ref().unwrap_or(population);
                        if members.subjects.is_empty() {
                            continue;
                        }
                        let evaluation = evaluate_population(class_model, members, policy)?;
                        counters.mode_searches += members.subjects.len();
                        exclude_failures(&evaluation.failures, &mut excluded);
                    }
                }
                fitted_subjects = without(population, &excluded);
                if let Some(fitted) = &fitted_subjects {
                    population = fitted;
                }
                vec![vec![0.0; basis.state_dimension()]; population.subjects.len()]
            }
            // Issue #175: each class's own slice starts at *that class's own* conditional mode
            // (one population evaluation per class, on the class-bound plan) — a single blended
            // mode across classes has no meaning here, since each class is its own
            // conditional-mode search on its own bound plan.
            EtaInitialization::ConditionalModes => {
                let mut per_class: Vec<BTreeMap<SubjectId, Vec<f64>>> =
                    Vec::with_capacity(class_models.len());
                for (k, (class_model, precomputed)) in
                    class_models.iter().zip(&precomputed).enumerate()
                {
                    // Only the subjects that can be in the class (issue #494).
                    let members = with_class(&model, population, k)?;
                    let members = members.as_ref().unwrap_or(population);
                    if members.subjects.is_empty() {
                        per_class.push(BTreeMap::new());
                        continue;
                    }
                    let evaluation = evaluate_population(class_model, members, policy)?;
                    counters.mode_searches += members.subjects.len();
                    exclude_failures(&evaluation.failures, &mut excluded);
                    per_class.push(
                        evaluation
                            .subjects
                            .iter()
                            .map(|s| {
                                let state = match latent_coordinates {
                                    LatentCoordinates::Centered => s.eta.clone(),
                                    LatentCoordinates::NonCentered => precomputed
                                        .latent_coordinates(&s.eta, s.eta_whitened.as_deref())?,
                                };
                                Ok((s.subject.clone(), state))
                            })
                            .collect::<Result<_>>()?,
                    );
                }
                fitted_subjects = without(population, &excluded);
                if let Some(fitted) = &fitted_subjects {
                    population = fitted;
                }
                population
                    .subjects
                    .iter()
                    .map(|subject| {
                        per_class
                            .iter()
                            .zip(&basis.classes)
                            .flat_map(|(modes, class)| {
                                modes
                                    .get(&subject.subject)
                                    .cloned()
                                    .unwrap_or_else(|| vec![0.0; class.state_dimension()])
                            })
                            .collect()
                    })
                    .collect()
            }
        }
    };

    // The fit's population prior (issue #202), bound to the theta order the joint step is in.
    let population_prior = match &fit.population_prior {
        Some(document) => {
            let resolved = std::sync::Arc::new(
                crate::population_prior::ResolvedPopulationPrior::resolve(document, named)?,
            );
            let bound = crate::population_prior::BoundPopulationPrior::bind(
                std::sync::Arc::clone(&resolved),
                &crate::geometric_uncertainty::layout_of(named)?,
                crate::population_prior::VectorOrder::Theta,
            )?;
            Some((resolved, bound))
        }
        None => None,
    };
    if !excluded.is_empty() {
        // The rule every other fitter starts by (`FitRunContext::start`).
        let omega_dimension = initial.omega_coordinate_dimension();
        let held_by_prior = population_prior
            .as_ref()
            .is_some_and(|(resolved, _)| resolved.covers_omega_properly(omega_dimension));
        let evaluated = population.subjects.len();
        let declared = config.fit.allow_fewer_subjects_than_omega_coordinates;
        if evaluated == 0 || (evaluated < omega_dimension && !held_by_prior && !declared) {
            return Err(MantraError::Numerical(format!(
                "only {evaluated} subjects successfully evaluated, but Omega estimation requires \
                 at least {omega_dimension} subjects; failed: {}",
                failure_list(&excluded)
            )));
        }
    }
    let mut current = evaluate(
        &model,
        population,
        policy,
        config.merit,
        config.logdet_curvature,
        latent_coordinates,
        &states,
    )?;
    if let Some((_, prior)) = &population_prior {
        add_population_prior(&mut current, prior, &theta)?;
    }
    counters.trial_evaluations += 1;
    let (mut grad_norm, mut eta_grad_max) = joint_gradient_norm(&current);
    // Issue #175: `theta.len()` (via `coordinates.to_theta_order_vec()`) includes the trailing
    // `MixtureWeights::Fit` weight-simplex block when one is present; `theta_dim` here stays
    // MODEL-only (fixed+residual+omega) — what the secant model's own `[theta; eta_k]` block and
    // every `SecantLogDetModel::add_to` call site need, since the log-determinant term never
    // depends on the mixture weight. Everything arrow-related (`arrow_step`/`trust_region_step`/
    // `JointArrowOperator`/`BlockJacobiMetric`) derives its own working dimension from
    // `evaluation.theta_gradient.len()`/`blocks.theta_hessian.len()` instead, which is correctly
    // hub-sized (`theta_dim + weight_len`) via `combine_mixture_classes_with_weight_block`.
    let weight_len = coordinates.weights().len();
    let theta_dim = theta.len() - weight_len;
    // Issue #175: for a `population_mixture` plan, one `SecantLogDetModel` per subject *per
    // class* (`theta_dim` plus that class's state dimension each), not one per subject over the
    // whole state — the secant model approximates the logdet term's own curvature, and that term
    // is exactly block-diagonal in class (`f_k`'s logdet piece is a function of `(theta,
    // state_k)` only, never another class's), so a single joint secant would introduce spurious
    // cross-class curvature a generic SR1 update has no reason to keep at zero. One class for a
    // non-mixture plan, so this is a strict generalization of the one-model-per-subject shape.
    let (state_ranges, step_ranges) = (current.basis.state_ranges(), current.basis.step_ranges());
    let mut secant: Option<Vec<Vec<SecantLogDetModel>>> =
        match (config.merit, config.logdet_curvature) {
            (SimultaneousMerit::LaplaceAtCurrentEta, LogDetCurvature::Secant) => Some(
                (0..population.subjects.len())
                    .map(|_| {
                        state_ranges
                            .iter()
                            .map(|range| SecantLogDetModel::zeros(theta_dim + range.len()))
                            .collect()
                    })
                    .collect(),
            ),
            _ => None,
        };
    let mut secant_updates = 0usize;
    // Issue #175: whether `MixtureWeights::Fit`'s weight-simplex hub block is present at all —
    // `weight_len` is `0` for `Fixed` weights or a non-mixture plan.
    let fit_weights = weight_len > 0;
    let assemble_model = |evaluation: &Evaluation,
                          secant: &Option<Vec<Vec<SecantLogDetModel>>>|
     -> Result<Vec<ModelBlocks>> {
        match &evaluation.mixture_classes {
            None => Ok(evaluation
                .model
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    let mut blocks = b.clone();
                    if let Some(secant) = secant {
                        secant[i][0].add_to(&mut blocks, theta_dim, &evaluation.basis.classes[0]);
                    }
                    blocks
                })
                .collect()),
            // Issue #175: the secant curvature must be added to each class's own raw
            // `[theta; eta_k]` block *before* the responsibility-weighted combination — the
            // combination's cross-class terms are a genuine function of each class's own full
            // curvature, so redoing it from `evaluation.model[i]` (already combined, without
            // secant) would not be equivalent. Without a running secant model yet (`Excluded`/
            // `Exact`, or the very first iteration under `Secant`), `evaluation.model[i]` is
            // already exactly right and is reused rather than recomputed.
            Some(per_subject_classes) => {
                // The weight-simplex chart is a population-level quantity (built once here, not
                // per subject) — every subject's own `MixtureClassState.weight` agrees, so the
                // first subject's classes suffice to read it.
                let chart = if fit_weights {
                    let weights: Vec<f64> =
                        per_subject_classes[0].iter().map(|c| c.weight).collect();
                    Some(SimplexChart::new(&weights)?)
                } else {
                    None
                };
                per_subject_classes
                    .iter()
                    .zip(&evaluation.model)
                    .enumerate()
                    .map(|(i, (classes, combined))| -> Result<ModelBlocks> {
                        match secant {
                            None => Ok(combined.clone()),
                            Some(secant) => {
                                let corrected: Vec<MixtureClassState> = classes
                                    .iter()
                                    .enumerate()
                                    .map(|(k, class)| {
                                        let mut class = class.clone();
                                        secant[i][k].add_to(
                                            &mut class.raw_blocks,
                                            theta_dim,
                                            &evaluation.basis.classes[k],
                                        );
                                        class
                                    })
                                    .collect();
                                Ok(combine_mixture_classes_with_weight_block(
                                    &corrected,
                                    chart.as_ref(),
                                )
                                .0)
                            }
                        }
                    })
                    .collect()
            }
        }
    };
    let mut lambda = 1e-3_f64;
    let (delta_min, delta_max) = fit.stopping.radius_bounds();
    let mut delta = fit.stopping.starting_radius(fit.initial_step.max(1.0));
    let acceptance_ratio = fit.stopping.acceptance_ratio();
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
        crate::run_context::attempt_started();
        if converged {
            trace.push(crate::run_context::stamped(FitIteration {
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
                evaluations: Default::default(),
            }));
            dampings.push(control_value(lambda, delta));
            eta_gradient_norms.push(eta_grad_max);
            break;
        }
        // Issue #271, opt-in. The random effects of this fitter are variables of the step, not
        // conditional modes, so the blocks are read at the effects it currently holds: the
        // Hessians whose log-determinants its merit carries.
        if let Some(detail) = crate::conditional_hessian_audit::stop_detail(fit, || {
            let etas: Vec<Vec<f64>> = states
                .iter()
                .map(|state| current.basis.eta(state))
                .collect();
            mantra_engine::prior_whitened_curvature::single_level_block_curvatures_at(
                &model, population, policy, &etas,
            )
        }) {
            trace.push(crate::run_context::stamped(
                crate::conditional_hessian_audit::stop_entry(
                    iteration,
                    current.merit,
                    grad_norm,
                    match config.step_control {
                        JointStepControl::LevenbergMarquardt => None,
                        JointStepControl::TrustRegion => Some(delta),
                    },
                    detail,
                ),
            ));
            dampings.push(control_value(lambda, delta));
            eta_gradient_norms.push(eta_grad_max);
            break;
        }
        let curvature = assemble_model(&current, &secant)?;
        let radius_this_iteration = delta;
        // The step is solved over `[theta; u_1; ..; u_N]`, each subject's random effects in the
        // step's coordinates ([`LatentBasis`]); `scaled_steps` are the subjects' steps there and
        // `delta_states` the same steps in the coordinates the state is carried in.
        let (delta_theta, scaled_steps, predicted, hit_boundary, metric_step_norm) = match config
            .step_control
        {
            JointStepControl::LevenbergMarquardt => {
                // Raise the damping until every damped block factors.
                let step = loop {
                    match arrow_step(
                        current.gradient(),
                        &curvature,
                        lambda,
                        config.per_subject_safeguard,
                        &current.basis,
                    )? {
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
                        current.gradient(),
                        &curvature,
                        delta,
                        config.trust_region_metric,
                        config.per_subject_safeguard,
                        &current.basis,
                    )?;
                metric_damping_max = metric_damping_max.max(damping);
                (delta_theta, delta_etas, predicted, hit_boundary, step_norm)
            }
        };
        let delta_states: Vec<Vec<f64>> = scaled_steps
            .iter()
            .map(|step| current.basis.state_step(step))
            .collect();
        // Reported as a length in `(theta, eta)`, as the trace always has, at the factor the
        // step was solved with.
        let delta_etas: Vec<Vec<f64>> = scaled_steps
            .iter()
            .map(|step| current.basis.eta_step(step))
            .collect();
        let step_norm = (delta_theta.iter().map(|d| d * d).sum::<f64>()
            + delta_etas.iter().flatten().map(|d| d * d).sum::<f64>())
        .sqrt();
        let mut candidate_theta: Vec<f64> =
            theta.iter().zip(&delta_theta).map(|(t, d)| t + d).collect();
        crate::canonicalize_fixed_coordinates(&model, &mut candidate_theta);
        {
            // `theta` is `[fixed; residual; omega]`, the residual block after the free fixed one.
            let p = model.free_fixed_parameter_ids().len();
            let r = model.free_residual_parameter_ids().len();
            crate::chart::canonicalize_residual_coordinates(&model, &mut candidate_theta[p..p + r]);
        }
        let candidate_states: Vec<Vec<f64>> = states
            .iter()
            .zip(&delta_states)
            .map(|(state, delta)| state.iter().zip(delta).map(|(e, d)| e + d).collect())
            .collect();
        let candidate_coords = theta_order_to_coordinates(&coordinates, &candidate_theta);
        let trial = apply_coordinates(&model, &candidate_coords).and_then(|candidate_model| {
            crate::chart::require_covariance_pivots_above_floor(
                &candidate_model,
                config.fit.covariance_pivot_floor()?,
            )?;
            let mut evaluation = evaluate(
                &candidate_model,
                population,
                policy,
                config.merit,
                config.logdet_curvature,
                latent_coordinates,
                &candidate_states,
            )?;
            if let Some((_, prior)) = &population_prior {
                add_population_prior(&mut evaluation, prior, &candidate_theta)?;
            }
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
                // Issue #175: one secant update per subject *per class* — for a non-mixture plan
                // there is one class and the ranges below span the whole vectors.
                if let Some(secant) = secant.as_mut() {
                    for (i, subject_secants) in secant.iter_mut().enumerate() {
                        let mut logdet_offset = 0;
                        for (k, s) in subject_secants.iter_mut().enumerate() {
                            let logdet_range =
                                logdet_offset..logdet_offset + theta_dim + state_ranges[k].len();
                            logdet_offset = logdet_range.end;
                            // Issue #175: the log-determinant secant model's own
                            // `[theta; state_k]` block is MODEL-only — slice off `delta_theta`'s
                            // trailing `MixtureWeights::Fit` weight coordinates (a no-op when
                            // `weight_len == 0`), since the logdet term never depends on the
                            // mixture weight.
                            let step: Vec<f64> = delta_theta[..theta_dim]
                                .iter()
                                .chain(&delta_states[i][state_ranges[k].clone()])
                                .copied()
                                .collect();
                            let scaled_step: Vec<f64> = delta_theta[..theta_dim]
                                .iter()
                                .chain(&scaled_steps[i][step_ranges[k].clone()])
                                .copied()
                                .collect();
                            let y: Vec<f64> = candidate.logdet_gradients[i][logdet_range.clone()]
                                .iter()
                                .zip(&current.logdet_gradients[i][logdet_range])
                                .map(|(a, b)| a - b)
                                .collect();
                            if s.update(&step, &y, &scaled_step, &current.basis.classes[k]) {
                                secant_updates += 1;
                            }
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
                            let current_norm = current.basis.eta_gradient_norm(c);
                            let candidate_norm = candidate.basis.eta_gradient_norm(d);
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
                    if ratio > acceptance_ratio {
                        accepted = true;
                        model = candidate_model;
                        coordinates = candidate_coords;
                        theta = candidate_theta;
                        states = candidate_states;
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
        trace.push(crate::run_context::stamped(FitIteration {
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
            evaluations: Default::default(),
        }));
        dampings.push(control_value(lambda, delta));
        eta_gradient_norms.push(eta_grad_max);
        if grad_norm < fit.gradient_tolerance {
            converged = true;
            break;
        }
        let objective_bound = match fit
            .stopping
            .plateau_objective
            .resolve(crate::PlateauObjective::Relative)
        {
            crate::PlateauObjective::Absolute => fit.objective_tolerance,
            _ => fit.objective_tolerance * (1.0 + current.merit.abs()),
        };
        if accepted
            && actual.abs() <= objective_bound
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
    // Subjects left out at the start stay out here whatever the retry rule, so the objective
    // reported is over the subjects the estimates were fitted to (issue #490); they are in the
    // failure inventory and the denominator.
    let closing_policy = RuntimePolicy {
        retry_captured_subjects: policy.retry_captured_subjects && excluded.is_empty(),
        ..policy.clone()
    };
    let mut marginal_fit = finalize_result(
        ("joint_simultaneous_marginal_reevaluation", "LaplaceContinuous at the joint method's final theta, every conditional mode re-converged (issue #21 round 2, step 4)"),
        model.clone(),
        all_subjects,
        &closing_policy,
        fit,
        converged,
        // The joint method's own outer-iteration trace, so `fit.iterations.len()` reflects the
        // simultaneous step's iteration count (not RTR's, which never ran) -- this is what makes
        // the calibration-ladder harness's `"iterations"` field meaningful for this arm.
        trace.clone(),
        &excluded,
        None,
        None,
        population_prior
            .as_ref()
            .filter(|_| std::ptr::eq(named, initial))
            .map(|(resolved, _)| resolved),
        None,
    )?;
    let marginal_objective = marginal_fit.objective;
    // The carried random effects themselves, at the final point's factor.
    let etas: Vec<Vec<f64>> = states
        .iter()
        .map(|state| current.basis.eta(state))
        .collect();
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
    if !excluded.is_empty() {
        marginal_fit.boundary_diagnostics.push(format!(
            "{} subject(s) failed at the starting values and were left out of the whole fit, \
             which joint-simultaneous cannot undo at a later point: {}",
            excluded.len(),
            failure_list(&excluded)
        ));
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
    // Declared only where it is not the default, so a default fit's label is what it was.
    if !latent_coordinates.is_default() {
        step_control_label.push_str(&format!(
            "[latent_coordinates={}]",
            latent_coordinates.label()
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
#[path = "../../support/evidence_provenance.rs"]
mod evidence_provenance;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_rtr;
    use mantra_data::{compile_events, load_event_document};
    use mantra_model::load_model_package;

    /// Writes `report` to `<MANTRA_JOINT_STEP_REPORT_DIR>/<name>.json`, stamped with the revision
    /// it was computed at, when that variable is set (`just joint-step-diagnostics`). With it
    /// unset the heavy diagnostics below print, as they always did.
    fn write_joint_step_report(name: &str, mut report: serde_json::Value) {
        let Ok(directory) = std::env::var("MANTRA_JOINT_STEP_REPORT_DIR") else {
            return;
        };
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        super::evidence_provenance::stamp(&mut report, &root);
        std::fs::write(
            std::path::Path::new(&directory).join(format!("{name}.json")),
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
    }

    /// How one diagnostic fit ended: its length, whether it converged and where, the largest
    /// `max_i |d(merit)/d(eta_i)|` it carried, and whether (and on what) it was rejected at the
    /// last step. `trace` adds every iteration.
    fn run_report(result: &JointSimultaneousResult, trace: bool) -> serde_json::Value {
        let largest = |values: &[f64]| values.iter().cloned().fold(0.0, f64::max);
        let mut report = serde_json::json!({
            "outer_iterations": result.iterations.len(),
            "converged": result.converged,
            "merit_value": result.merit_value,
            "max_eta_gradient_norm": largest(&result.eta_gradient_norms),
            "collapsed": result.iterations.iter().any(|it| {
                it.rejection_reason == Some(IterationRejectionReason::TrustRegionCollapsed)
            }),
            "last_rejection": result
                .iterations
                .last()
                .and_then(|it| it.rejection_reason),
        });
        if trace {
            report["eta_gradient_norms"] = serde_json::json!(result.eta_gradient_norms);
            report["iterations"] = serde_json::to_value(&result.iterations).unwrap();
        }
        report
    }

    /// [`run_report`] of a fit that may have ended in an error, which is then the report.
    fn outcome_report<E: std::fmt::Debug>(
        outcome: &std::result::Result<JointSimultaneousResult, E>,
        trace: bool,
    ) -> serde_json::Value {
        match outcome {
            Ok(result) => run_report(result, trace),
            Err(error) => serde_json::json!({ "error": format!("{error:?}") }),
        }
    }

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

    /// The basis of one class with a diagonal covariance of the given prior standard deviations.
    fn class_basis(standard_deviations: &[f64], coordinates: LatentCoordinates) -> ClassBasis {
        let q = standard_deviations.len();
        if q == 0 {
            return ClassBasis {
                step: StepMap::Centered(PriorWhitening::new(Vec::new(), 0).unwrap()),
                lower: Vec::new(),
                factor: Vec::new(),
                moving: Arc::new(MovingBasis::of_factor(&[])),
                shares_chart: true,
            };
        }
        let omega: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| {
                        if i == j {
                            standard_deviations[i] * standard_deviations[i]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        ClassBasis::of(
            &OmegaPrecomputedDerivatives::new(&omega).unwrap(),
            coordinates,
            true,
        )
        .unwrap()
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
            LatentCoordinates::Centered,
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
        let w: Vec<f64> = (0..dim).map(|i| math::sin((i * 3) as f64)).collect();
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
            LatentCoordinates::Centered,
            &fitted_etas,
        )
        .unwrap();
        let (lm_theta, lm_etas, lm_predicted) = arrow_step(
            at_end.gradient(),
            &at_end.model,
            1e-12,
            PerSubjectSafeguard::Disabled,
            &at_end.basis,
        )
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
            at_end.gradient(),
            &at_end.model,
            1e6,
            TrustRegionMetric::BlockJacobi,
            PerSubjectSafeguard::Disabled,
            &at_end.basis,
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

    /// Run to the gradient tolerance itself: with the default objective tolerance both arms stop
    /// on the plateau rule (a small accepted step with the gradient under a hundred times the
    /// tolerance), which says where a fit gave up and not that two fits gave up at the same
    /// point. The curvature-free arm's linear tail is then run to its end.
    fn run_near_singular(curvature: LogDetCurvature) -> JointSimultaneousResult {
        let (initial, population) = near_singular_fixture();
        let base = config(SimultaneousMerit::LaplaceAtCurrentEta);
        fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &JointSimultaneousConfig {
                fit: FitConfig {
                    max_iterations: 3000,
                    objective_tolerance: 1e-14,
                    ..base.fit.clone()
                },
                logdet_curvature: curvature,
                ..base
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
        // No random-effect slot: every coordinate is a `theta`.
        let no_eta = class_basis(&[], LatentCoordinates::Centered);
        let mut model = SecantLogDetModel::zeros(3);
        let mut x = vec![0.3, -0.7, 1.1];
        for step in [[1.0, 0.0, 0.0], [0.2, 1.0, 0.0], [-0.4, 0.3, 1.0]] {
            let next: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let y: Vec<f64> = gradient(&next)
                .iter()
                .zip(gradient(&x))
                .map(|(a, b)| a - b)
                .collect();
            assert!(model.update(&step, &y, &step, &no_eta));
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
        model.update(&step, &y, &step, &no_eta);
        for i in 0..3 {
            for j in 0..3 {
                assert!((model.matrix[i][j] - h[i][j]).abs() < 1e-10);
            }
        }
        let mut fresh = SecantLogDetModel::zeros(3);
        let orthogonal = [1.0, 0.0, 0.0];
        assert!(!fresh.update(&orthogonal, &[0.0, 1.0, 0.0], &orthogonal, &no_eta));
        assert!(fresh.matrix.iter().flatten().all(|v| *v == 0.0));
    }

    /// Issue #280: the secant update's skip test measures `r` and `s` with the random-effect
    /// slot in the basis where the prior is the identity. One `theta` and one `eta` whose prior
    /// standard deviation is `1e-6`: a step of one prior standard deviation and a gradient change
    /// whose `r . s` is `1e-4`. In the eta coordinates `|r| |s|` is `1e6`, the pair falls under
    /// the `1e-8` threshold and is thrown away; in the whitened ones both have length `1.4` and
    /// it is used. The model is the same either way: SR1 does not depend on the coordinates.
    #[test]
    fn sr1_update_measures_its_skip_test_where_the_prior_is_the_identity() {
        let sd = 1e-6;
        let basis = class_basis(&[sd], LatentCoordinates::Centered);
        let step = [1.0, sd];
        let whitened_step = [1.0, 1.0];
        let y = [-1.0, 1.0001 / sd];
        let r_dot_s: f64 = step.iter().zip(&y).map(|(a, b)| a * b).sum();
        let eta_basis_lengths = y.iter().map(|v| v * v).sum::<f64>().sqrt()
            * step.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            r_dot_s.abs() < 1e-8 * eta_basis_lengths,
            "the pair must be one the eta-basis test would skip"
        );
        let mut model = SecantLogDetModel::zeros(2);
        assert!(model.update(&step, &y, &whitened_step, &basis));
        // The secant equation holds: `B s = y`.
        for i in 0..2 {
            let applied: f64 = (0..2).map(|j| model.matrix[i][j] * step[j]).sum();
            assert!((applied - y[i]).abs() <= 1e-9 * y[i].abs());
        }
        // Added to whitened blocks, its eta slots are contracted with the factor.
        let mut blocks = ModelBlocks {
            theta_hessian: vec![vec![0.0]],
            cross: vec![vec![0.0]],
            eta_hessian: vec![vec![0.0]],
        };
        model.add_to(&mut blocks, 1, &basis);
        assert_eq!(blocks.theta_hessian[0][0], model.matrix[0][0]);
        assert!(
            (blocks.cross[0][0] - model.matrix[0][1] * sd).abs()
                <= 1e-12 * blocks.cross[0][0].abs()
        );
        assert!(
            (blocks.eta_hessian[0][0] - model.matrix[1][1] * sd * sd).abs()
                <= 1e-12 * blocks.eta_hessian[0][0].abs()
        );
    }

    /// Wiring-level correctness gate for [`evaluate_mixture`] (issue #175), on a real PK model —
    /// `combine_mixture_classes_matches_finite_differences_off_mode` above validates the
    /// combination *formula* in isolation; this validates that `evaluate_mixture` feeds it the
    /// right per-class inputs (`bind_mixture_class`, `subject_whitened_joint_blocks_at`'s per-class
    /// `eta_k` slice, the logdet terms) by finite-differencing the whole population merit it
    /// returns, at a genuinely off-mode `eta` (every class's own conditional-nll gradient nonzero
    /// there) — the two tests together are the full correctness gate for this session's addition.
    #[test]
    fn evaluate_mixture_matches_finite_differences_of_the_population_merit() {
        for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            evaluate_mixture_matches_finite_differences_of_the_population_merit_in(coordinates);
        }
    }

    /// The body of the test above, in one parameterization: the carried vectors are the state
    /// (`eta` or `w`), perturbed as they are and along the step's coordinates.
    fn evaluate_mixture_matches_finite_differences_of_the_population_merit_in(
        latent: LatentCoordinates,
    ) {
        let model = crate::rtr::tests::mixture_recovery_fixture(
            crate::rtr::tests::MIXTURE_TRUTH_CL_SLOW,
            crate::rtr::tests::MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.4, 0.6],
            },
        );
        let population = crate::rtr::tests::mixture_truth_population();
        let policy = RuntimePolicy::default();
        let q = model.eta_dimension();
        let num_classes = model.population_mixture.as_ref().unwrap().classes.len();
        // Off-mode: every subject's every class gets the same small nonzero eta, deliberately not
        // at any conditional mode.
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|_| {
                (0..num_classes * q)
                    .map(|i| 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();

        let coordinates = read_coordinates(&model).unwrap();
        let theta0 = coordinates.to_theta_order_vec();
        let theta_dim = theta0.len();

        let merit_at = |theta: &[f64], etas: &[Vec<f64>]| -> f64 {
            let candidate = theta_order_to_coordinates(&coordinates, theta);
            let candidate_model = apply_coordinates(&model, &candidate).unwrap();
            evaluate(
                &candidate_model,
                &population,
                &policy,
                SimultaneousMerit::LaplaceAtCurrentEta,
                LogDetCurvature::Excluded,
                latent,
                etas,
            )
            .unwrap()
            .merit
        };

        let base = evaluate(
            &model,
            &population,
            &policy,
            SimultaneousMerit::LaplaceAtCurrentEta,
            LogDetCurvature::Excluded,
            latent,
            &etas,
        )
        .unwrap();
        assert!(base.mixture_classes.is_some());

        let h = 1e-4;
        for c in 0..theta_dim {
            let mut plus = theta0.clone();
            let mut minus = theta0.clone();
            plus[c] += h;
            minus[c] -= h;
            let fd = (merit_at(&plus, &etas) - merit_at(&minus, &etas)) / (2.0 * h);
            assert!(
                (base.theta_gradient[c] - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                "d(theta_{c}): analytic {} vs FD {}",
                base.theta_gradient[c],
                fd
            );
        }
        for i in 0..population.subjects.len().min(2) {
            for k in 0..(num_classes * q) {
                let mut plus = etas.clone();
                let mut minus = etas.clone();
                plus[i][k] += h;
                minus[i][k] -= h;
                let fd = (merit_at(&theta0, &plus) - merit_at(&theta0, &minus)) / (2.0 * h);
                let analytic = base.state_gradient(i)[k];
                assert!(
                    (analytic - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                    "subject {i}, d(eta_{k}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Issue #260: `evaluate_mixture`'s theta gradient on a plan whose FAST class declares its own
    /// covariance must match a finite difference of the whole population merit along every theta
    /// coordinate, the base-Omega coordinates included. The merit is evaluated through the same
    /// `bind_mixture_class` that re-applies the override, so before the fix the Omega entries
    /// carried the override matrix's derivatives instead. Checked for each log-determinant mode.
    #[test]
    fn evaluate_mixture_with_omega_override_matches_finite_differences_of_the_population_merit() {
        for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            evaluate_mixture_with_omega_override_matches_finite_differences_of_the_population_merit_in(coordinates);
        }
    }

    /// The body of the test above, in one parameterization: the carried vectors are the state
    /// (`eta` or `w`), perturbed as they are and along the step's coordinates.
    fn evaluate_mixture_with_omega_override_matches_finite_differences_of_the_population_merit_in(
        latent: LatentCoordinates,
    ) {
        let model = crate::rtr::tests::mixture_recovery_fixture_with_fast_override(
            crate::rtr::tests::MIXTURE_TRUTH_CL_SLOW,
            crate::rtr::tests::MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.4, 0.6],
            },
            Some(vec![
                vec![0.25, 0.02, 0.0],
                vec![0.02, 0.20, 0.0],
                vec![0.0, 0.0, 0.30],
            ]),
        );
        let population = crate::rtr::tests::mixture_truth_population();
        let policy = RuntimePolicy::default();
        let q = model.eta_dimension();
        let num_classes = model.population_mixture.as_ref().unwrap().classes.len();
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|_| {
                (0..num_classes * q)
                    .map(|i| 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();
        let coordinates = read_coordinates(&model).unwrap();
        let theta0 = coordinates.to_theta_order_vec();
        let omega_start = theta0.len() - model.omega_coordinate_dimension();

        for curvature in [LogDetCurvature::Excluded, LogDetCurvature::Exact] {
            let merit_at = |theta: &[f64]| -> f64 {
                let candidate = theta_order_to_coordinates(&coordinates, theta);
                let candidate_model = apply_coordinates(&model, &candidate).unwrap();
                evaluate(
                    &candidate_model,
                    &population,
                    &policy,
                    SimultaneousMerit::LaplaceAtCurrentEta,
                    curvature,
                    latent,
                    &etas,
                )
                .unwrap()
                .merit
            };
            let base = evaluate(
                &model,
                &population,
                &policy,
                SimultaneousMerit::LaplaceAtCurrentEta,
                curvature,
                latent,
                &etas,
            )
            .unwrap();
            let h = 1e-4;
            for c in 0..theta0.len() {
                let mut plus = theta0.clone();
                let mut minus = theta0.clone();
                plus[c] += h;
                minus[c] -= h;
                let fd = (merit_at(&plus) - merit_at(&minus)) / (2.0 * h);
                assert!(
                    (base.theta_gradient[c] - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                    "{curvature:?} d(theta_{c}) (omega starts at {omega_start}): analytic {} vs FD {fd}",
                    base.theta_gradient[c]
                );
            }
        }
    }

    /// Hessian-level companion to `evaluate_mixture_matches_finite_differences_of_the_population_merit`:
    /// that test only checks the gradient it returns; this checks a representative sample of
    /// [`Evaluation::model`]'s entries — including a *cross-class* `eta_ik`-`eta_il` (`k != l`)
    /// entry, the structurally novel piece `combine_mixture_classes`'s own doc comment identifies
    /// as having no counterpart in `mixture_information.rs` — against finite differences of the
    /// gradient itself, on the same real PK model and off-mode point.
    #[test]
    fn evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms() {
        for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms_in(coordinates);
        }
    }

    /// The body of the test above, in one parameterization: the carried vectors are the state
    /// (`eta` or `w`), perturbed as they are and along the step's coordinates.
    fn evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms_in(
        latent: LatentCoordinates,
    ) {
        let model = crate::rtr::tests::mixture_recovery_fixture(
            crate::rtr::tests::MIXTURE_TRUTH_CL_SLOW,
            crate::rtr::tests::MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.4, 0.6],
            },
        );
        // Issue #175 test bug found and fixed: `Evaluation::theta_gradient` is the
        // *population-summed* theta gradient, not subject 0's own — finite-differencing it while
        // perturbing only subject 0's `eta` while comparing against `subject0_block` (subject 0's
        // *own* arrow block) is an apples-to-oranges mismatch when other subjects are present
        // (they still respond to a `theta` perturbation). Filtering to one subject makes the
        // population sum and subject 0's own contribution identical.
        let population = crate::rtr::tests::mixture_truth_population()
            .filter_subjects(|s| s.subject.0 == "subject-00");
        assert_eq!(population.subjects.len(), 1, "exactly one subject isolated");
        let policy = RuntimePolicy::default();
        let q = model.eta_dimension();
        let num_classes = model.population_mixture.as_ref().unwrap().classes.len();
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|_| {
                (0..num_classes * q)
                    .map(|i| 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();

        let coordinates = read_coordinates(&model).unwrap();
        let theta0 = coordinates.to_theta_order_vec();

        // Subject 0's own full gradient `[theta; eta_i0]`, at any `(theta, eta_i0)`.
        let gradient_at = |theta: &[f64], eta0: &[f64]| -> Vec<f64> {
            let candidate = theta_order_to_coordinates(&coordinates, theta);
            let candidate_model = apply_coordinates(&model, &candidate).unwrap();
            let etas_trial = vec![eta0.to_vec()];
            let evaluation = evaluate(
                &candidate_model,
                &population,
                &policy,
                SimultaneousMerit::LaplaceAtCurrentEta,
                LogDetCurvature::Exact,
                latent,
                &etas_trial,
            )
            .unwrap();
            evaluation
                .theta_gradient
                .iter()
                .chain(&evaluation.state_gradient(0))
                .copied()
                .collect()
        };

        let base = evaluate(
            &model,
            &population,
            &policy,
            SimultaneousMerit::LaplaceAtCurrentEta,
            LogDetCurvature::Exact,
            latent,
            &etas,
        )
        .unwrap();
        let subject0_block = &base.model[0];
        let theta_dim = base.theta_gradient.len();
        let eta_dim = num_classes * q;
        let d = theta_dim + eta_dim;

        // The blocks are derivatives over `[theta; z]` with the base point's factor held: the
        // gradient with respect to eta at a perturbed point is contracted with that factor, and
        // a random-effect coordinate is perturbed along one of its columns.
        let in_base = |gradient: Vec<f64>| -> Vec<f64> {
            gradient[..theta_dim]
                .iter()
                .copied()
                .chain(base.basis.to_step_covector(&gradient[theta_dim..]))
                .collect()
        };
        let h = 1e-5;
        let grad_plus_minus = |c: usize| -> (Vec<f64>, Vec<f64>) {
            let mut theta_plus = theta0.clone();
            let mut theta_minus = theta0.clone();
            let mut eta_plus = etas[0].clone();
            let mut eta_minus = etas[0].clone();
            if c < theta_dim {
                theta_plus[c] += h;
                theta_minus[c] -= h;
            } else {
                let mut unit = vec![0.0; eta_dim];
                unit[c - theta_dim] = h;
                for (k, moved) in base.basis.state_step(&unit).into_iter().enumerate() {
                    eta_plus[k] += moved;
                    eta_minus[k] -= moved;
                }
            }
            (
                in_base(gradient_at(&theta_plus, &eta_plus)),
                in_base(gradient_at(&theta_minus, &eta_minus)),
            )
        };

        // A representative sample, not the full `d x d` matrix (each column costs 2 real
        // population evaluations): both theta-theta diagonal entries, one theta-eta_k cross entry
        // per class, every within-class eta diagonal entry, and — the structurally new piece —
        // every cross-class `eta_ik`-`eta_il` entry.
        let mut columns_to_check: Vec<usize> = (0..theta_dim).collect();
        columns_to_check.extend(theta_dim..d);
        for c in columns_to_check {
            let (g_plus, g_minus) = grad_plus_minus(c);
            for r in 0..d {
                let fd = (g_plus[r] - g_minus[r]) / (2.0 * h);
                let analytic = if r < theta_dim && c < theta_dim {
                    subject0_block.theta_hessian[r][c]
                } else if r < theta_dim {
                    subject0_block.cross[r][c - theta_dim]
                } else if c < theta_dim {
                    subject0_block.cross[c][r - theta_dim]
                } else {
                    subject0_block.eta_hessian[r - theta_dim][c - theta_dim]
                };
                assert!(
                    (analytic - fd).abs() < 1e-2 * (1.0 + fd.abs()),
                    "H[{r}][{c}] (theta_dim={theta_dim}, eta_dim={eta_dim}): analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Issue #81 axis 3 phase 6: the Cartesian combination of a fitted `population_mixture` with a
    /// Subject-level residual-effect binding (`SIGMA_PROP` bound to `ETA_CL`) on the *same*
    /// fixture/point `evaluate_mixture_model_hessian_matches_finite_differences_including_cross_class_terms`
    /// already checks — same structural-novelty rationale (cross-class `eta_ik`-`eta_il` entries),
    /// now also covering the residual log-coordinate's own row/column, including its cross term
    /// against every class's `eta_ik`. Passing here is exactly the "no missed cross term" claim
    /// this phase's guard-lift rests on for the mixture case; the plain (non-mixture) case is
    /// already covered by `residual_effect_binding_fit.rs`'s convergence test.
    #[test]
    fn evaluate_mixture_model_hessian_matches_finite_differences_with_a_residual_effect_binding() {
        for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            evaluate_mixture_model_hessian_matches_finite_differences_with_a_residual_effect_binding_in(coordinates);
        }
    }

    /// The body of the test above, in one parameterization: the carried vectors are the state
    /// (`eta` or `w`), perturbed as they are and along the step's coordinates.
    fn evaluate_mixture_model_hessian_matches_finite_differences_with_a_residual_effect_binding_in(
        latent: LatentCoordinates,
    ) {
        let mut model = crate::rtr::tests::mixture_recovery_fixture(
            crate::rtr::tests::MIXTURE_TRUTH_CL_SLOW,
            crate::rtr::tests::MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fixed {
                values: vec![0.4, 0.6],
            },
        )
        .model
        .clone();
        model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: mantra_types::SemanticId("ROG_SIGMA_PROP".into()),
                scale: mantra_types::SemanticId("SIGMA_PROP".into()),
                effect: mantra_types::SemanticId("ETA_CL".into()),
            });
        let model = model.compile().unwrap();

        let population = crate::rtr::tests::mixture_truth_population()
            .filter_subjects(|s| s.subject.0 == "subject-00");
        assert_eq!(population.subjects.len(), 1, "exactly one subject isolated");
        let policy = RuntimePolicy::default();
        let q = model.eta_dimension();
        let num_classes = model.population_mixture.as_ref().unwrap().classes.len();
        let etas: Vec<Vec<f64>> = (0..population.subjects.len())
            .map(|_| {
                (0..num_classes * q)
                    .map(|i| 0.05 * (i as f64 + 1.0))
                    .collect()
            })
            .collect();

        let coordinates = read_coordinates(&model).unwrap();
        let theta0 = coordinates.to_theta_order_vec();

        let gradient_at = |theta: &[f64], eta0: &[f64]| -> Vec<f64> {
            let candidate = theta_order_to_coordinates(&coordinates, theta);
            let candidate_model = apply_coordinates(&model, &candidate).unwrap();
            let etas_trial = vec![eta0.to_vec()];
            let evaluation = evaluate(
                &candidate_model,
                &population,
                &policy,
                SimultaneousMerit::LaplaceAtCurrentEta,
                LogDetCurvature::Exact,
                latent,
                &etas_trial,
            )
            .unwrap();
            evaluation
                .theta_gradient
                .iter()
                .chain(&evaluation.state_gradient(0))
                .copied()
                .collect()
        };

        let base = evaluate(
            &model,
            &population,
            &policy,
            SimultaneousMerit::LaplaceAtCurrentEta,
            LogDetCurvature::Exact,
            latent,
            &etas,
        )
        .unwrap();
        let subject0_block = &base.model[0];
        let theta_dim = base.theta_gradient.len();
        let eta_dim = num_classes * q;
        let d = theta_dim + eta_dim;

        // The blocks are derivatives over `[theta; z]` with the base point's factor held: the
        // gradient with respect to eta at a perturbed point is contracted with that factor, and
        // a random-effect coordinate is perturbed along one of its columns.
        let in_base = |gradient: Vec<f64>| -> Vec<f64> {
            gradient[..theta_dim]
                .iter()
                .copied()
                .chain(base.basis.to_step_covector(&gradient[theta_dim..]))
                .collect()
        };
        let h = 1e-5;
        let grad_plus_minus = |c: usize| -> (Vec<f64>, Vec<f64>) {
            let mut theta_plus = theta0.clone();
            let mut theta_minus = theta0.clone();
            let mut eta_plus = etas[0].clone();
            let mut eta_minus = etas[0].clone();
            if c < theta_dim {
                theta_plus[c] += h;
                theta_minus[c] -= h;
            } else {
                let mut unit = vec![0.0; eta_dim];
                unit[c - theta_dim] = h;
                for (k, moved) in base.basis.state_step(&unit).into_iter().enumerate() {
                    eta_plus[k] += moved;
                    eta_minus[k] -= moved;
                }
            }
            (
                in_base(gradient_at(&theta_plus, &eta_plus)),
                in_base(gradient_at(&theta_minus, &eta_minus)),
            )
        };

        for c in 0..d {
            let (g_plus, g_minus) = grad_plus_minus(c);
            for r in 0..d {
                let fd = (g_plus[r] - g_minus[r]) / (2.0 * h);
                let analytic = if r < theta_dim && c < theta_dim {
                    subject0_block.theta_hessian[r][c]
                } else if r < theta_dim {
                    subject0_block.cross[r][c - theta_dim]
                } else if c < theta_dim {
                    subject0_block.cross[c][r - theta_dim]
                } else {
                    subject0_block.eta_hessian[r - theta_dim][c - theta_dim]
                };
                assert!(
                    (analytic - fd).abs() < 1e-2 * (1.0 + fd.abs()),
                    "H[{r}][{c}] (theta_dim={theta_dim}, eta_dim={eta_dim}) with a residual-effect \
                     binding: analytic {analytic} vs FD {fd}"
                );
            }
        }
    }

    /// Pure math correctness gate for [`combine_mixture_classes`] (issue #175), independent of any
    /// PK model: each class `k`'s own `f_k(theta, eta_k)` is an arbitrary hand-picked quadratic
    /// form (so its own gradient/Hessian at any point is known exactly, in closed form — no
    /// approximation), and `M(z) = -logsumexp_k(ln w_k - f_k(z))` is evaluated directly from that
    /// same closed form. Checks `combine_mixture_classes`'s analytic gradient/Hessian (fed the
    /// classes' own exact `raw_blocks`/gradients/responsibilities at `z0`) against a central
    /// finite difference of `M` itself at `z0` — a genuinely off-mode point (every class's own
    /// gradient is nonzero there), since the entire point of a joint method is to evaluate away
    /// from the conditional modes, unlike `mixture_information.rs`'s Louis' identity, which only
    /// ever needs this at a converged mode.
    #[test]
    fn combine_mixture_classes_matches_finite_differences_off_mode() {
        let theta_dim = 2;
        let q = 1;
        let num_classes = 3;
        // Arbitrary, deliberately asymmetric per-class quadratic forms: `f_k(theta, eta_k) =
        // 0.5*(theta-c_k)'A_k(theta-c_k) + e_k'(theta-c_k)*(eta_k-d_k) + 0.5*b_k*(eta_k-d_k)^2`.
        struct Toy {
            a: [[f64; 2]; 2],
            e: [f64; 2],
            b: f64,
            c: [f64; 2],
            d: f64,
            weight: f64,
        }
        let toys = [
            Toy {
                a: [[3.0, 0.4], [0.4, 2.0]],
                e: [0.3, -0.2],
                b: 1.5,
                c: [0.5, -0.3],
                d: 0.2,
                weight: 0.5,
            },
            Toy {
                a: [[2.0, -0.1], [-0.1, 4.0]],
                e: [-0.4, 0.1],
                b: 2.0,
                c: [-0.2, 0.4],
                d: -0.3,
                weight: 0.3,
            },
            Toy {
                a: [[5.0, 0.2], [0.2, 1.0]],
                e: [0.1, 0.3],
                b: 0.8,
                c: [0.1, 0.1],
                d: 0.1,
                weight: 0.2,
            },
        ];
        assert_eq!(toys.len(), num_classes);
        assert!((toys.iter().map(|t| t.weight).sum::<f64>() - 1.0).abs() < 1e-12);

        // `f_k`'s value, `[theta;eta_k]` gradient, and (constant, since `f_k` is exactly
        // quadratic) Hessian, all in closed form.
        let f = |toy: &Toy, theta: &[f64], eta_k: f64| -> f64 {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            0.5 * (dt[0] * (toy.a[0][0] * dt[0] + toy.a[0][1] * dt[1])
                + dt[1] * (toy.a[1][0] * dt[0] + toy.a[1][1] * dt[1]))
                + (toy.e[0] * dt[0] + toy.e[1] * dt[1]) * de
                + 0.5 * toy.b * de * de
        };
        let f_theta_gradient = |toy: &Toy, theta: &[f64], eta_k: f64| -> Vec<f64> {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            vec![
                toy.a[0][0] * dt[0] + toy.a[0][1] * dt[1] + toy.e[0] * de,
                toy.a[1][0] * dt[0] + toy.a[1][1] * dt[1] + toy.e[1] * de,
            ]
        };
        let f_eta_gradient = |toy: &Toy, theta: &[f64], eta_k: f64| -> f64 {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            toy.e[0] * dt[0] + toy.e[1] * dt[1] + toy.b * de
        };

        // The off-mode evaluation point: `theta0` and each class's own `eta_k` all away from
        // every `c_k`/`d_k`, so every class's own gradient above is genuinely nonzero.
        let theta0 = [0.9, -0.6];
        let etas0 = [0.7, -0.5, 0.3];

        let merit_at = |theta: &[f64], etas: &[f64]| -> f64 {
            let log_weighted: Vec<f64> = toys
                .iter()
                .zip(etas)
                .map(|(toy, &eta_k)| math::ln(toy.weight) - f(toy, theta, eta_k))
                .collect();
            let m = log_weighted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
            -(m + math::ln(sum_exp))
        };

        // `combine_mixture_classes`'s own inputs at `z0`, built from the toy `f_k`'s exact
        // closed-form quantities (mirroring what `evaluate_mixture` would assemble from
        // `subject_whitened_joint_blocks_at` for a real model).
        let f_values: Vec<f64> = toys
            .iter()
            .zip(&etas0)
            .map(|(toy, &eta_k)| f(toy, &theta0, eta_k))
            .collect();
        let log_weighted: Vec<f64> = toys
            .iter()
            .zip(&f_values)
            .map(|(toy, f_k)| math::ln(toy.weight) - f_k)
            .collect();
        let m = log_weighted
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
        let classes: Vec<MixtureClassState> = toys
            .iter()
            .zip(&etas0)
            .zip(&log_weighted)
            .map(|((toy, &eta_k), a_k)| {
                let responsibility = math::exp(a_k - m) / sum_exp;
                MixtureClassState {
                    weight: toy.weight,
                    responsibility,
                    theta_gradient: f_theta_gradient(toy, &theta0, eta_k),
                    eta_gradient: vec![f_eta_gradient(toy, &theta0, eta_k)],
                    raw_blocks: ModelBlocks {
                        theta_hessian: vec![
                            vec![toy.a[0][0], toy.a[0][1]],
                            vec![toy.a[1][0], toy.a[1][1]],
                        ],
                        cross: vec![vec![toy.e[0]], vec![toy.e[1]]],
                        eta_hessian: vec![vec![toy.b]],
                    },
                    admissible: true,
                }
            })
            .collect();

        let combined = combine_mixture_classes(&classes);

        // Analytic gradient: `dM/d(theta) = sum_k P_k g_k^theta`, `dM/d(eta_k) = P_k g_k^eta`.
        let mut theta_gradient = vec![0.0; theta_dim];
        let mut eta_gradient = vec![0.0; num_classes * q];
        for (k, class) in classes.iter().enumerate() {
            for (t, g) in theta_gradient.iter_mut().zip(&class.theta_gradient) {
                *t += class.responsibility * g;
            }
            eta_gradient[k] = class.responsibility * class.eta_gradient[0];
        }

        // Central finite differences of `merit_at` at `z0 = [theta0; etas0]`.
        let h = 1e-5;
        let mut fd_theta_gradient = vec![0.0; theta_dim];
        for i in 0..theta_dim {
            let mut plus = theta0;
            let mut minus = theta0;
            plus[i] += h;
            minus[i] -= h;
            fd_theta_gradient[i] = (merit_at(&plus, &etas0) - merit_at(&minus, &etas0)) / (2.0 * h);
        }
        let mut fd_eta_gradient = vec![0.0; num_classes];
        for k in 0..num_classes {
            let mut plus = etas0;
            let mut minus = etas0;
            plus[k] += h;
            minus[k] -= h;
            fd_eta_gradient[k] = (merit_at(&theta0, &plus) - merit_at(&theta0, &minus)) / (2.0 * h);
        }
        for i in 0..theta_dim {
            assert!(
                (theta_gradient[i] - fd_theta_gradient[i]).abs() < 1e-6,
                "d(theta_{i}): analytic {} vs FD {}",
                theta_gradient[i],
                fd_theta_gradient[i]
            );
        }
        for k in 0..num_classes {
            assert!(
                (eta_gradient[k] - fd_eta_gradient[k]).abs() < 1e-6,
                "d(eta_{k}): analytic {} vs FD {}",
                eta_gradient[k],
                fd_eta_gradient[k]
            );
        }

        // Central finite differences of the *gradient* (theta then eta, concatenated) at `z0`,
        // for the full `(theta_dim + num_classes*q) x (theta_dim + num_classes*q)` Hessian.
        let grad_at = |theta: &[f64; 2], etas: &[f64; 3]| -> Vec<f64> {
            let log_weighted: Vec<f64> = toys
                .iter()
                .zip(etas)
                .map(|(toy, &eta_k)| math::ln(toy.weight) - f(toy, theta, eta_k))
                .collect();
            let m = log_weighted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
            let responsibilities: Vec<f64> = log_weighted
                .iter()
                .map(|a| math::exp(a - m) / sum_exp)
                .collect();
            let mut g = vec![0.0; theta_dim + num_classes];
            for (k, (toy, &eta_k)) in toys.iter().zip(etas).enumerate() {
                let p = responsibilities[k];
                for (t, v) in g[..theta_dim]
                    .iter_mut()
                    .zip(f_theta_gradient(toy, theta, eta_k))
                {
                    *t += p * v;
                }
                g[theta_dim + k] = p * f_eta_gradient(toy, theta, eta_k);
            }
            g
        };
        let d = theta_dim + num_classes * q;
        let mut fd_hessian = vec![vec![0.0; d]; d];
        for j in 0..d {
            let mut theta_plus = theta0;
            let mut etas_plus = etas0;
            let mut theta_minus = theta0;
            let mut etas_minus = etas0;
            if j < theta_dim {
                theta_plus[j] += h;
                theta_minus[j] -= h;
            } else {
                etas_plus[j - theta_dim] += h;
                etas_minus[j - theta_dim] -= h;
            }
            let g_plus = grad_at(&theta_plus, &etas_plus);
            let g_minus = grad_at(&theta_minus, &etas_minus);
            for i in 0..d {
                fd_hessian[i][j] = (g_plus[i] - g_minus[i]) / (2.0 * h);
            }
        }
        let mut analytic_hessian = vec![vec![0.0; d]; d];
        for i in 0..theta_dim {
            for j in 0..theta_dim {
                analytic_hessian[i][j] = combined.theta_hessian[i][j];
            }
            for j in 0..num_classes {
                analytic_hessian[i][theta_dim + j] = combined.cross[i][j];
                analytic_hessian[theta_dim + j][i] = combined.cross[i][j];
            }
        }
        for i in 0..num_classes {
            for j in 0..num_classes {
                analytic_hessian[theta_dim + i][theta_dim + j] = combined.eta_hessian[i][j];
            }
        }
        for i in 0..d {
            for j in 0..d {
                assert!(
                    (analytic_hessian[i][j] - fd_hessian[i][j]).abs() < 1e-4,
                    "H[{i}][{j}]: analytic {} vs FD {}",
                    analytic_hessian[i][j],
                    fd_hessian[i][j]
                );
            }
        }
    }

    /// Pure math correctness gate for [`combine_mixture_classes_with_weight_block`] (issue #175,
    /// `MixtureWeights::Fit`'s weight-simplex hub block) — the weight-aware analogue of
    /// [`combine_mixture_classes_matches_finite_differences_off_mode`], reusing the same
    /// off-mode toy-quadratic-class fixture (every class's own gradient nonzero, so every cross
    /// term this checks is genuinely exercised) but additionally treating the natural class
    /// weights as free coordinates through the additive-log-ratio chart, exactly as
    /// `JointSimultaneous`'s own outer Newton iteration does. Checks the *full* chain in one
    /// shot — natural weight-derivative formulas, chart chaining, and hub embedding together —
    /// against central finite differences of `M(theta, etas, w(phi))` taken directly over
    /// `[theta; eta_1..eta_K; phi_1..phi_{K-1}]`, including the new `d²/d(w)d(eta)` block this
    /// function's own doc comment derives (previously believed not to exist).
    #[test]
    fn combine_mixture_classes_with_weight_block_matches_finite_differences_off_mode() {
        let theta_dim = 2;
        let q = 1;
        let num_classes = 3;
        struct Toy {
            a: [[f64; 2]; 2],
            e: [f64; 2],
            b: f64,
            c: [f64; 2],
            d: f64,
        }
        let toys = [
            Toy {
                a: [[3.0, 0.4], [0.4, 2.0]],
                e: [0.3, -0.2],
                b: 1.5,
                c: [0.5, -0.3],
                d: 0.2,
            },
            Toy {
                a: [[2.0, -0.1], [-0.1, 4.0]],
                e: [-0.4, 0.1],
                b: 2.0,
                c: [-0.2, 0.4],
                d: -0.3,
            },
            Toy {
                a: [[5.0, 0.2], [0.2, 1.0]],
                e: [0.1, 0.3],
                b: 0.8,
                c: [0.1, 0.1],
                d: 0.1,
            },
        ];
        assert_eq!(toys.len(), num_classes);
        let weights0 = [0.5_f64, 0.3, 0.2];
        assert!((weights0.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let f = |toy: &Toy, theta: &[f64], eta_k: f64| -> f64 {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            0.5 * (dt[0] * (toy.a[0][0] * dt[0] + toy.a[0][1] * dt[1])
                + dt[1] * (toy.a[1][0] * dt[0] + toy.a[1][1] * dt[1]))
                + (toy.e[0] * dt[0] + toy.e[1] * dt[1]) * de
                + 0.5 * toy.b * de * de
        };
        let f_theta_gradient = |toy: &Toy, theta: &[f64], eta_k: f64| -> Vec<f64> {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            vec![
                toy.a[0][0] * dt[0] + toy.a[0][1] * dt[1] + toy.e[0] * de,
                toy.a[1][0] * dt[0] + toy.a[1][1] * dt[1] + toy.e[1] * de,
            ]
        };
        let f_eta_gradient = |toy: &Toy, theta: &[f64], eta_k: f64| -> f64 {
            let dt = [theta[0] - toy.c[0], theta[1] - toy.c[1]];
            let de = eta_k - toy.d;
            toy.e[0] * dt[0] + toy.e[1] * dt[1] + toy.b * de
        };

        let theta0 = [0.9_f64, -0.6];
        let etas0 = [0.7_f64, -0.5, 0.3];

        // `M(theta, etas, weights)` directly from the toy closed forms, weights taken as free
        // (not necessarily normalized-by-construction — `w(phi)` always renormalizes them, but
        // the natural-space quotient-rule derivation this checks holds for any positive weights).
        let merit_natural = |theta: &[f64], etas: &[f64], weights: &[f64]| -> f64 {
            let log_weighted: Vec<f64> = toys
                .iter()
                .zip(etas)
                .zip(weights)
                .map(|((toy, &eta_k), w)| math::ln(*w) - f(toy, theta, eta_k))
                .collect();
            let m = log_weighted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
            -(m + math::ln(sum_exp))
        };
        let w_from_phi = |phi: &[f64]| -> Vec<f64> {
            mantra_manifolds::ProbabilitySimplexPoint::from_coordinates(num_classes, phi)
                .unwrap()
                .probabilities
        };
        let merit_phi = |theta: &[f64], etas: &[f64], phi: &[f64]| -> f64 {
            merit_natural(theta, etas, &w_from_phi(phi))
        };
        let phi0 = mantra_manifolds::ProbabilitySimplexPoint::new(weights0.to_vec())
            .unwrap()
            .coordinates()
            .unwrap();
        let free_dim = num_classes - 1;
        assert_eq!(phi0.len(), free_dim);

        // `combine_mixture_classes_with_weight_block`'s own inputs at `[theta0; etas0; weights0]`.
        let f_values: Vec<f64> = toys
            .iter()
            .zip(&etas0)
            .map(|(toy, &eta_k)| f(toy, &theta0, eta_k))
            .collect();
        let log_weighted: Vec<f64> = toys
            .iter()
            .zip(&f_values)
            .zip(&weights0)
            .map(|((_toy, f_k), w)| math::ln(*w) - f_k)
            .collect();
        let m = log_weighted
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
        let classes: Vec<MixtureClassState> = toys
            .iter()
            .zip(&etas0)
            .zip(&log_weighted)
            .zip(&weights0)
            .map(|(((toy, &eta_k), a_k), &weight)| {
                let responsibility = math::exp(a_k - m) / sum_exp;
                MixtureClassState {
                    weight,
                    responsibility,
                    theta_gradient: f_theta_gradient(toy, &theta0, eta_k),
                    eta_gradient: vec![f_eta_gradient(toy, &theta0, eta_k)],
                    raw_blocks: ModelBlocks {
                        theta_hessian: vec![
                            vec![toy.a[0][0], toy.a[0][1]],
                            vec![toy.a[1][0], toy.a[1][1]],
                        ],
                        cross: vec![vec![toy.e[0]], vec![toy.e[1]]],
                        eta_hessian: vec![vec![toy.b]],
                    },
                    admissible: true,
                }
            })
            .collect();

        let chart = SimplexChart::new(&weights0).unwrap();
        let (hub, phi_gradient) = combine_mixture_classes_with_weight_block(&classes, Some(&chart));
        assert_eq!(hub.theta_hessian.len(), theta_dim + free_dim);
        assert_eq!(phi_gradient.len(), free_dim);

        // theta/eta gradient (unaffected by the weight block, same formula as the non-weight
        // test) for the combined `d = theta_dim + num_classes*q + free_dim` gradient vector.
        let mut theta_gradient = vec![0.0; theta_dim];
        let mut eta_gradient = vec![0.0; num_classes * q];
        for (k, class) in classes.iter().enumerate() {
            for (t, g) in theta_gradient.iter_mut().zip(&class.theta_gradient) {
                *t += class.responsibility * g;
            }
            eta_gradient[k] = class.responsibility * class.eta_gradient[0];
        }
        let analytic_gradient: Vec<f64> = theta_gradient
            .iter()
            .chain(&eta_gradient)
            .chain(&phi_gradient)
            .copied()
            .collect();

        let d = theta_dim + num_classes * q + free_dim;
        let h = 1e-5;
        let grad_at = |theta: &[f64], etas: &[f64], phi: &[f64]| -> Vec<f64> {
            let weights = w_from_phi(phi);
            let log_weighted: Vec<f64> = toys
                .iter()
                .zip(etas)
                .zip(&weights)
                .map(|((toy, &eta_k), w)| math::ln(*w) - f(toy, theta, eta_k))
                .collect();
            let m = log_weighted
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let sum_exp: f64 = log_weighted.iter().map(|a| math::exp(a - m)).sum();
            let responsibilities: Vec<f64> = log_weighted
                .iter()
                .map(|a| math::exp(a - m) / sum_exp)
                .collect();
            let mut g = vec![0.0; d];
            for (k, (toy, &eta_k)) in toys.iter().zip(etas).enumerate() {
                let p = responsibilities[k];
                for (t, v) in g[..theta_dim]
                    .iter_mut()
                    .zip(f_theta_gradient(toy, theta, eta_k))
                {
                    *t += p * v;
                }
                g[theta_dim + k] = p * f_eta_gradient(toy, theta, eta_k);
            }
            // `d(merit)/d(phi_a)` at this exact `(theta, etas, phi)` point, via a nested central
            // difference (no closed form is used here — reusing the analytic `dM/d(w_k)`/chart
            // chaining under test would make this circular for the phi-phi block).
            for a in 0..free_dim {
                let mut phi_plus = phi.to_vec();
                let mut phi_minus = phi.to_vec();
                phi_plus[a] += h;
                phi_minus[a] -= h;
                g[theta_dim + num_classes * q + a] = (merit_phi(theta, etas, &phi_plus)
                    - merit_phi(theta, etas, &phi_minus))
                    / (2.0 * h);
            }
            g
        };

        let mut fd_gradient = vec![0.0; d];
        for j in 0..d {
            let mut theta_plus = theta0;
            let mut etas_plus = etas0;
            let mut phi_plus = phi0.clone();
            let mut theta_minus = theta0;
            let mut etas_minus = etas0;
            let mut phi_minus = phi0.clone();
            if j < theta_dim {
                theta_plus[j] += h;
                theta_minus[j] -= h;
            } else if j < theta_dim + num_classes * q {
                etas_plus[j - theta_dim] += h;
                etas_minus[j - theta_dim] -= h;
            } else {
                phi_plus[j - theta_dim - num_classes * q] += h;
                phi_minus[j - theta_dim - num_classes * q] -= h;
            }
            fd_gradient[j] = (merit_phi(&theta_plus, &etas_plus, &phi_plus)
                - merit_phi(&theta_minus, &etas_minus, &phi_minus))
                / (2.0 * h);
        }
        for i in 0..d {
            assert!(
                (analytic_gradient[i] - fd_gradient[i]).abs() < 1e-6,
                "gradient[{i}]: analytic {} vs FD {}",
                analytic_gradient[i],
                fd_gradient[i]
            );
        }

        let mut fd_hessian = vec![vec![0.0; d]; d];
        for j in 0..d {
            let mut theta_plus = theta0;
            let mut etas_plus = etas0;
            let mut phi_plus = phi0.clone();
            let mut theta_minus = theta0;
            let mut etas_minus = etas0;
            let mut phi_minus = phi0.clone();
            if j < theta_dim {
                theta_plus[j] += h;
                theta_minus[j] -= h;
            } else if j < theta_dim + num_classes * q {
                etas_plus[j - theta_dim] += h;
                etas_minus[j - theta_dim] -= h;
            } else {
                phi_plus[j - theta_dim - num_classes * q] += h;
                phi_minus[j - theta_dim - num_classes * q] -= h;
            }
            let g_plus = grad_at(&theta_plus, &etas_plus, &phi_plus);
            let g_minus = grad_at(&theta_minus, &etas_minus, &phi_minus);
            for i in 0..d {
                fd_hessian[i][j] = (g_plus[i] - g_minus[i]) / (2.0 * h);
            }
        }

        // Assemble the analytic `d x d` Hessian from `hub` (theta/phi hub, indices
        // `[0..theta_dim)` and `[theta_dim + num_classes*q .. d)`) and `hub.eta_hessian`
        // (indices `[theta_dim .. theta_dim + num_classes*q)`), mapping `hub`'s own internal
        // `[theta; phi]` layout (`theta_hessian`/`cross` sized `(theta_dim+free_dim)`) into this
        // test's `[theta; eta; phi]` layout.
        let eta_dim = num_classes * q;
        let mut analytic_hessian = vec![vec![0.0; d]; d];
        for i in 0..theta_dim {
            for j in 0..theta_dim {
                analytic_hessian[i][j] = hub.theta_hessian[i][j];
            }
            for k in 0..eta_dim {
                analytic_hessian[i][theta_dim + k] = hub.cross[i][k];
                analytic_hessian[theta_dim + k][i] = hub.cross[i][k];
            }
            for a in 0..free_dim {
                analytic_hessian[i][theta_dim + eta_dim + a] = hub.theta_hessian[i][theta_dim + a];
                analytic_hessian[theta_dim + eta_dim + a][i] = hub.theta_hessian[i][theta_dim + a];
            }
        }
        for k in 0..eta_dim {
            for l in 0..eta_dim {
                analytic_hessian[theta_dim + k][theta_dim + l] = hub.eta_hessian[k][l];
            }
            // The new `d²/d(w)d(eta)` block, chained through the chart: `hub.cross`'s rows
            // `theta_dim..theta_dim+free_dim` are the `phi` rows.
            for a in 0..free_dim {
                let value = hub.cross[theta_dim + a][k];
                analytic_hessian[theta_dim + eta_dim + a][theta_dim + k] = value;
                analytic_hessian[theta_dim + k][theta_dim + eta_dim + a] = value;
            }
        }
        for a in 0..free_dim {
            for b in 0..free_dim {
                analytic_hessian[theta_dim + eta_dim + a][theta_dim + eta_dim + b] =
                    hub.theta_hessian[theta_dim + a][theta_dim + b];
            }
        }

        for i in 0..d {
            for j in 0..d {
                assert!(
                    (analytic_hessian[i][j] - fd_hessian[i][j]).abs()
                        < 1e-4 * (1.0 + fd_hessian[i][j].abs()),
                    "H[{i}][{j}]: analytic {} vs FD {}",
                    analytic_hessian[i][j],
                    fd_hessian[i][j]
                );
            }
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
    #[ignore = "heavy: run with just check-heavy"]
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
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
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

        let mut rows = Vec::new();
        for replicate in [0usize, 6, 8, 5, 10] {
            let block_jacobi = run(replicate, TrustRegionMetric::BlockJacobi);
            let schur_corrected = run(replicate, TrustRegionMetric::SchurCorrected);
            rows.push(serde_json::json!({
                "replicate": replicate,
                "block_jacobi": outcome_report(&block_jacobi, false),
                "schur_corrected": outcome_report(&schur_corrected, false),
            }));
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
        write_joint_step_report(
            "schur_metric_tier2",
            serde_json::json!({
                "issue": 21,
                "seed": 20260910,
                "replicates_simulated": 20,
                "max_iterations": 250,
                "known_slow": [0, 6, 8],
                "known_converged": [5, 10],
                "rows": rows,
            }),
        );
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
    #[ignore = "heavy: run with just check-heavy"]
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
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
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
        let mut rows = Vec::new();
        for replicate in [0usize, 6, 23, 40, 90, 101, 5, 10] {
            let outcome = run(replicate);
            rows.push(serde_json::json!({
                "replicate": replicate,
                "role": match replicate {
                    101 => "rtr_shared_failure",
                    5 | 10 => "known_converged_control",
                    _ => "joint_only_failure",
                },
                "run": outcome_report(&outcome, true),
            }));
            match outcome {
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
        write_joint_step_report(
            "eta_runaway_traces",
            serde_json::json!({
                "issue": 21,
                "seed": 20260910,
                "replicates_simulated": 500,
                "max_iterations": 250,
                "configuration": "block-jacobi trust region, secant log-determinant curvature, conditional-mode eta start, per-subject safeguard disabled",
                "rows": rows,
            }),
        );
    }

    #[test]
    fn clip_subject_eta_step_rescales_to_the_cap_and_preserves_direction() {
        for coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            let identity = LatentBasis::new(vec![class_basis(&[1.0, 1.0], coordinates)]).unwrap();
            let mut oversized = vec![300.0, 400.0]; // norm 500
            clip_subject_eta_step(&mut oversized, 100.0, &identity);
            let norm = oversized.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 100.0).abs() < 1e-9);
            assert!((oversized[0] / oversized[1] - 300.0 / 400.0).abs() < 1e-9);

            let mut small = vec![1.0, 2.0];
            let before = small.clone();
            clip_subject_eta_step(&mut small, 100.0, &identity);
            assert_eq!(small, before);

            // The cap is a length in eta, whatever coordinates the step is held in. A prior
            // standard deviation of 10 is a loose direction, held at the eta scale: a step of
            // 300 there is 300 long in eta and is cut to 100. One of 0.1 is a tight direction,
            // held where the prior is the identity: a step of 300 prior standard deviations is
            // 30 long in eta and is left alone.
            let basis = LatentBasis::new(vec![class_basis(&[10.0, 0.1], coordinates)]).unwrap();
            let mut long_in_eta = vec![300.0, 0.0];
            clip_subject_eta_step(&mut long_in_eta, 100.0, &basis);
            assert!((basis.eta_step_norm(&long_in_eta) - 100.0).abs() < 1e-9);
            assert!((long_in_eta[0] - 100.0).abs() < 1e-9);
            let mut short_in_eta = vec![0.0, 300.0];
            clip_subject_eta_step(&mut short_in_eta, 100.0, &basis);
            assert_eq!(short_in_eta, vec![0.0, 300.0]);
        }
    }

    /// Issue #21 round 5: does [`PerSubjectSafeguard::Enabled`] actually prevent the round 4
    /// runaway on the replicate where it was traced exactly (replicate 0, iteration 11: aggregate
    /// 104.49 -> 103.26, `eta_gradient_norms` 95.1 -> 1443.6)? Checked by the runaway happening
    /// without the safeguard and every subject's eta gradient staying under the ceiling with it.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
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
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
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
        // How the runaway ends is not held: it used to collapse the trust region near merit 103
        // with a subject's eta gradient at 1.4e3, and since the trust-region step is solved in
        // the basis where the eta prior is the identity (issue #280) it keeps finding accepted
        // steps at a radius near 1e-11 and runs out its budget near merit 74 with that gradient
        // at 1e15. Either way it is the runaway the safeguard exists for.
        assert!(
            disabled.eta_gradient_norms.iter().cloned().fold(0.0, f64::max) > 1000.0,
            "baseline regression: replicate 0's eta_gradient_norms should still explode under Disabled"
        );

        let enabled = run(0, PerSubjectSafeguard::Enabled).unwrap();
        write_joint_step_report(
            "per_subject_safeguard_replicate_0",
            serde_json::json!({
                "issue": 21,
                "seed": 20260910,
                "replicates_simulated": 500,
                "max_iterations": 250,
                "eta_gradient_ceiling": ETA_GRADIENT_CEILING,
                "replicate": 0,
                "disabled": run_report(&disabled, true),
                "enabled": run_report(&enabled, true),
            }),
        );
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
        // Whether the bounded fit then collapses its trust region is not held: on this replicate
        // it used to run out its budget near merit 104.2 without collapsing, and with the step
        // solved in the whitened basis (issue #280) it collapses near merit 92.3 after 81
        // iterations, as the other joint-only failures always did
        // (`per_subject_safeguard_bounds_joint_only_tier2_failures_without_regressing_controls`).
        // What the safeguard promises is the bound above, and that the fit says it did not
        // converge.
        assert!(
            !enabled.converged,
            "replicate 0 converging under the safeguard would be news: update this test and the \
             calibration-ladder write-up"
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
    #[ignore = "heavy: run with just check-heavy"]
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
            frem_experiment: None,
            follow_up_ends_at: None,
            grid_rows: Default::default(),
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

        let mut rows = Vec::new();
        for replicate in [0usize, 6, 23, 40, 90] {
            let result = run(replicate, PerSubjectSafeguard::Enabled).unwrap();
            rows.push(serde_json::json!({
                "replicate": replicate,
                "role": "joint_only_failure",
                "safeguard": "enabled",
                "run": run_report(&result, false),
            }));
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
        let shared = run(101, PerSubjectSafeguard::Enabled);
        rows.push(serde_json::json!({
            "replicate": 101,
            "role": "rtr_shared_failure",
            "safeguard": "enabled",
            "run": outcome_report(&shared, false),
        }));
        if let Ok(result) = shared {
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
            for (safeguard, result) in [("disabled", &disabled), ("enabled", &enabled)] {
                rows.push(serde_json::json!({
                    "replicate": replicate,
                    "role": "known_converged_control",
                    "safeguard": safeguard,
                    "run": run_report(result, false),
                }));
            }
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
        write_joint_step_report(
            "per_subject_safeguard_tier2",
            serde_json::json!({
                "issue": 21,
                "seed": 20260910,
                "replicates_simulated": 500,
                "max_iterations": 250,
                "eta_gradient_ceiling": ETA_GRADIENT_CEILING,
                "rows": rows,
            }),
        );
    }

    /// Issue #282: the gradient the fit stops on is the merit's over `(theta, w)`, and it is the
    /// same number whichever state the fit carries. At one off-mode point, taken as `w` under the
    /// non-centered state and as `eta = B w` under the centered one, the merit is the same and so
    /// is the stop gradient's norm, for every merit and curvature setting, with one class, with
    /// a mixture, and with a `same` replica in Omega. Under the centered state that norm comes from the chain rule through
    /// `eta = B(c) w` ([`ClassBasis::stop_terms`]); leaving out the theta correction, or taking
    /// the latent part with respect to `eta`, gives the norm over `(theta, eta)`, which the last
    /// assertion shows is a different number here.
    #[test]
    fn the_stop_gradient_is_the_same_whichever_state_the_fit_carries() {
        let policy = RuntimePolicy::default();
        let (single, single_population) = fixture();
        let mixture = crate::rtr::tests::mixture_recovery_fixture(
            crate::rtr::tests::MIXTURE_TRUTH_CL_SLOW,
            crate::rtr::tests::MIXTURE_TRUTH_CL_FAST,
            mantra_model::MixtureWeights::Fit {
                initial: vec![0.4, 0.6],
            },
        );
        let mixture_population = crate::rtr::tests::mixture_truth_population();
        let (replica, replica_population) = same_replica_fixture();
        for (name, model, population) in [
            ("one class", &single, &single_population),
            ("mixture", &mixture, &mixture_population),
            ("a same replica", &replica, &replica_population),
        ] {
            // An off-mode point at which every subject's latent block is still positive
            // definite: each class's conditional modes, moved by a few hundredths.
            let (class_models, precomputed, _) =
                latent_basis(model, LatentCoordinates::NonCentered).unwrap();
            let mut etas = vec![Vec::new(); population.subjects.len()];
            let mut latents = vec![Vec::new(); population.subjects.len()];
            for (class_model, class) in class_models.iter().zip(&precomputed) {
                let modes = evaluate_population(class_model, population, &policy).unwrap();
                for (i, subject) in population.subjects.iter().enumerate() {
                    let mode = modes
                        .subjects
                        .iter()
                        .find(|s| s.subject == subject.subject)
                        .unwrap();
                    let eta: Vec<f64> = mode
                        .eta
                        .iter()
                        .enumerate()
                        .map(|(k, e)| e + if k % 2 == 0 { 0.05 } else { -0.04 })
                        .collect();
                    latents[i].extend(class.latent_coordinates(&eta, None).unwrap());
                    etas[i].extend(eta);
                }
            }
            for (merit, curvature) in [
                (
                    SimultaneousMerit::LaplaceAtCurrentEta,
                    LogDetCurvature::Excluded,
                ),
                (
                    SimultaneousMerit::LaplaceAtCurrentEta,
                    LogDetCurvature::Exact,
                ),
                (SimultaneousMerit::JointPenalized, LogDetCurvature::Excluded),
            ] {
                let at = |coordinates, states: &[Vec<f64>]| {
                    evaluate(
                        model,
                        population,
                        &policy,
                        merit,
                        curvature,
                        coordinates,
                        states,
                    )
                    .unwrap()
                };
                let centered = at(LatentCoordinates::Centered, &etas);
                let moving = at(LatentCoordinates::NonCentered, &latents);
                assert!(
                    (centered.merit - moving.merit).abs() <= 1e-10 * moving.merit.abs().max(1.0),
                    "{name}, {merit:?}: merit {} centered, {} non-centered",
                    centered.merit,
                    moving.merit
                );
                // Where a subject's latent block is not positive definite its log-determinant is
                // a damped matrix's, which is not the function either gradient differentiates.
                assert_eq!(
                    (centered.logdet_damping, moving.logdet_damping),
                    (0.0, 0.0),
                    "{name}, {merit:?}: the point must be one where no block is damped"
                );
                assert!(
                    (centered.stop_gradient_norm - moving.stop_gradient_norm).abs()
                        <= 1e-8 * moving.stop_gradient_norm,
                    "{name}, {merit:?}, {curvature:?}: stop gradient {} centered, {} non-centered",
                    centered.stop_gradient_norm,
                    moving.stop_gradient_norm
                );
                // The same test with respect to `eta` is another number at this point: apart by
                // five orders more than the agreement asserted above, so that agreement is not
                // one a norm over `(theta, eta)` would also show.
                let over_eta = (centered.theta_gradient.iter().map(|g| g * g).sum::<f64>()
                    + centered
                        .eta_gradients
                        .iter()
                        .map(|g| centered.basis.eta_gradient_norm(g).powi(2))
                        .sum::<f64>())
                .sqrt();
                assert!(
                    (over_eta - centered.stop_gradient_norm).abs()
                        > 1e-3 * centered.stop_gradient_norm,
                    "{name}, {merit:?}: the gradient over (theta, eta), {over_eta}, should differ \
                     from the one over (theta, w), {}",
                    centered.stop_gradient_norm
                );
            }
        }
    }

    /// Issue #282: carried as `w`, the random effects reach the fixed point they reach carried
    /// as `eta`. Same merit to the stopping rule's resolution, the same estimates, and the same
    /// random effects reported, under either step control.
    #[test]
    fn the_non_centered_state_reaches_the_centered_fixed_point() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        for step_control in [
            JointStepControl::LevenbergMarquardt,
            JointStepControl::TrustRegion,
        ] {
            let run = |latent_coordinates| {
                let base = config(SimultaneousMerit::LaplaceAtCurrentEta);
                fit_joint_simultaneous_experimental(
                    &initial,
                    &population,
                    &policy,
                    &JointSimultaneousConfig {
                        fit: FitConfig {
                            max_iterations: 2000,
                            objective_tolerance: 1e-14,
                            latent_coordinates,
                            ..base.fit.clone()
                        },
                        logdet_curvature: LogDetCurvature::Secant,
                        step_control,
                        ..base
                    },
                )
                .unwrap()
            };
            let centered = run(LatentCoordinates::Centered);
            let non_centered = run(LatentCoordinates::NonCentered);
            assert!(
                centered.converged && non_centered.converged,
                "{step_control:?}"
            );
            assert!(
                (centered.merit_value - non_centered.merit_value).abs() < 1e-6,
                "{step_control:?}: merit {} centered, {} non-centered",
                centered.merit_value,
                non_centered.merit_value
            );
            for (a, b) in centered
                .model
                .parameters
                .iter()
                .zip(&non_centered.model.parameters)
            {
                assert!(
                    (a.value - b.value).abs() <= 1e-3 * a.value.abs(),
                    "{step_control:?}: {} is {} centered, {} non-centered",
                    a.id.0,
                    a.value,
                    b.value
                );
            }
            for ((subject, a), (_, b)) in centered.etas.iter().zip(&non_centered.etas) {
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() < 1e-3,
                        "{step_control:?}: {} carries {x} centered, {y} non-centered",
                        subject.0
                    );
                }
            }
            assert!(non_centered
                .optimizer
                .contains("[latent_coordinates=non-centered]"));
            assert!(!centered.optimizer.contains("latent_coordinates"));
        }
    }

    /// A request for the non-centered state is read by the joint step and by nothing else; a
    /// fitter that carries no random effects as a state refuses it by name.
    #[test]
    fn latent_coordinates_are_refused_where_no_state_carries_the_random_effects() {
        let (initial, population) = fixture();
        let policy = RuntimePolicy::default();
        let request = FitConfig {
            latent_coordinates: LatentCoordinates::NonCentered,
            ..FitConfig::default()
        };
        for optimizer in [
            OptimizerKind::Rtr,
            OptimizerKind::Bfgs,
            OptimizerKind::Fisher,
        ] {
            let error =
                crate::fit_with_optimizer(optimizer, &initial, &population, &policy, &request)
                    .unwrap_err()
                    .to_string();
            assert!(
                error.contains("latent_coordinates = non-centered has no effect"),
                "{optimizer:?}: {error}"
            );
        }
        let error = fit_rtr(&initial, &population, &policy, &request)
            .unwrap_err()
            .to_string();
        assert!(error.contains("latent_coordinates"), "{error}");
        crate::fit_with_optimizer(
            OptimizerKind::JointSimultaneous,
            &initial,
            &population,
            &policy,
            &FitConfig {
                max_iterations: 3,
                ..request
            },
        )
        .unwrap();
    }

    /// A plan whose Omega has a `same` replica: one chart coordinate writes several cells of
    /// `B` (the replica's rows are its source's, in columns of its own).
    fn same_replica_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let model = load_model_package(
            &std::fs::read(root.join("one_compartment_oral_iov_same.model.json")).unwrap(),
        )
        .unwrap()
        .package
        .compile()
        .unwrap();
        let population = compile_events(
            &load_event_document(
                &std::fs::read(root.join("one_compartment_oral_iov_lumped.events.json")).unwrap(),
            )
            .unwrap()
            .document
            .records,
        )
        .unwrap();
        (model, population)
    }

    /// With a `same` replica a chart coordinate moves `B w` in more than one block, so the
    /// derivative of `eta = B(c) w` in that coordinate is not the single-cell one of a free
    /// covariance. The merit's gradient against central differences of the merit, in either
    /// state: the theta gradient at the fixed state and each subject's gradient with respect to
    /// its state.
    #[test]
    fn evaluate_matches_finite_differences_with_a_same_replica_in_either_state() {
        let (model, population) = same_replica_fixture();
        let policy = RuntimePolicy::default();
        let coordinates = read_coordinates(&model).unwrap();
        let theta0 = coordinates.to_theta_order_vec();
        let modes = evaluate_population(&model, &population, &policy).unwrap();
        for latent in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            let (_, precomputed, basis) = latent_basis(&model, latent).unwrap();
            assert!(
                precomputed[0].moving_basis().unwrap().has_replicas(),
                "the fixture must have a replica"
            );
            // Off-mode, a few hundredths from each subject's conditional mode.
            let states: Vec<Vec<f64>> = population
                .subjects
                .iter()
                .map(|subject| {
                    let mode = modes
                        .subjects
                        .iter()
                        .find(|s| s.subject == subject.subject)
                        .unwrap();
                    let state = match latent {
                        LatentCoordinates::Centered => mode.eta.clone(),
                        LatentCoordinates::NonCentered => precomputed[0]
                            .latent_coordinates(&mode.eta, mode.eta_whitened.as_deref())
                            .unwrap(),
                    };
                    state
                        .iter()
                        .enumerate()
                        .map(|(k, v)| v + if k % 2 == 0 { 0.03 } else { -0.02 })
                        .collect()
                })
                .collect();
            assert_eq!(states[0].len(), basis.state_dimension());
            for merit in [
                SimultaneousMerit::LaplaceAtCurrentEta,
                SimultaneousMerit::JointPenalized,
            ] {
                let at = |theta: &[f64], states: &[Vec<f64>]| {
                    let plan =
                        apply_coordinates(&model, &theta_order_to_coordinates(&coordinates, theta))
                            .unwrap();
                    evaluate(
                        &plan,
                        &population,
                        &policy,
                        merit,
                        LogDetCurvature::Excluded,
                        latent,
                        states,
                    )
                    .unwrap()
                };
                let base = at(&theta0, &states);
                assert_eq!(base.logdet_damping, 0.0, "{latent:?}, {merit:?}");
                let scale = base
                    .theta_gradient
                    .iter()
                    .fold(1.0_f64, |m, g| m.max(g.abs()));
                let h = 1e-6;
                for c in 0..theta0.len() {
                    let mut plus = theta0.clone();
                    let mut minus = theta0.clone();
                    plus[c] += h;
                    minus[c] -= h;
                    let fd = (at(&plus, &states).merit - at(&minus, &states).merit) / (2.0 * h);
                    assert!(
                        (fd - base.theta_gradient[c]).abs() < 1e-5 * scale,
                        "{latent:?}, {merit:?}, theta {c}: finite difference {fd}, analytic {}",
                        base.theta_gradient[c]
                    );
                }
                for i in [0, population.subjects.len() - 1] {
                    let analytic = base.state_gradient(i);
                    for k in 0..states[i].len() {
                        let mut plus = states.clone();
                        let mut minus = states.clone();
                        plus[i][k] += h;
                        minus[i][k] -= h;
                        let fd = (at(&theta0, &plus).merit - at(&theta0, &minus).merit) / (2.0 * h);
                        assert!(
                            (fd - analytic[k]).abs() < 1e-5 * scale,
                            "{latent:?}, {merit:?}, subject {i} state {k}: finite difference {fd}, \
                             analytic {}",
                            analytic[k]
                        );
                    }
                }
            }
        }
    }

    fn tier4() -> (ExecutableModelPlan, SegmentedPopulation) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let read = |name: &str| {
            std::fs::read(
                root.join("validation/optimizer_scaling/fixtures")
                    .join(name),
            )
            .unwrap()
        };
        (
            load_model_package(&read("tier4_2cmt_mammillary_initial.model.json"))
                .unwrap()
                .package
                .compile()
                .unwrap(),
            compile_events(
                &load_event_document(&read("tier4_2cmt_mammillary.events.json"))
                    .unwrap()
                    .document
                    .records,
            )
            .unwrap(),
        )
    }

    /// Tier 4 to the gradient tolerance itself (the objective tolerance at `1e-14`, so the
    /// plateau rule cannot end the fit): a run that reports convergence met the tolerance on the
    /// gradient over `(theta, w)`.
    fn run_tier4(
        curvature: LogDetCurvature,
        step_control: JointStepControl,
        latent_coordinates: LatentCoordinates,
    ) -> JointSimultaneousResult {
        let (initial, population) = tier4();
        let base = config(SimultaneousMerit::LaplaceAtCurrentEta);
        fit_joint_simultaneous_experimental(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &JointSimultaneousConfig {
                // The gradient test alone: an objective tolerance of 1e-14 does not keep the
                // plateau rule from ending a fit whose accepted step changes the objective by
                // exactly zero; the plateau's gradient multiple at one does.
                fit: FitConfig {
                    max_iterations: 200,
                    objective_tolerance: 1e-14,
                    plateau_gradient_multiplier: 1.0,
                    latent_coordinates,
                    ..base.fit.clone()
                },
                logdet_curvature: curvature,
                step_control,
                ..base
            },
        )
        .unwrap()
    }

    fn tier4_rtr_objective() -> f64 {
        let (initial, population) = tier4();
        let rtr = fit_rtr(
            &initial,
            &population,
            &RuntimePolicy::default(),
            &FitConfig {
                max_iterations: 200,
                ..FitConfig::default()
            },
        )
        .unwrap();
        assert!(rtr.converged);
        rtr.objective
    }

    /// Issue #282, on `validation/optimizer_scaling`'s Tier 4, whose optimum has a singular
    /// Omega. Under Levenberg-Marquardt with a model of the log-determinant's curvature, the
    /// step meets its gradient tolerance in either state, at one point: the Laplace-at-eta
    /// merit's own, between 1e-4 and 2e-4 nats above the default optimizer's objective. The
    /// gradient with respect to `eta` is still well above the tolerance there (at least ten
    /// times it; between about 7e-3 and order one, the size of a gradient along a collapsing
    /// pivot, which moves with the last bits of the fit's arithmetic, issue #296). On that
    /// gradient the centered step never met a tolerance on this fixture: each step that moves
    /// the collapsing pivot leaves the carried `eta` off a valley of curvature `1/pivot^2`
    /// (200 iterations, 119 trials rejected, damping at its ceiling).
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn the_step_meets_its_gradient_tolerance_at_an_optimum_on_the_boundary_of_the_cone() {
        let reference = tier4_rtr_objective();
        let tolerance = config(SimultaneousMerit::LaplaceAtCurrentEta)
            .fit
            .gradient_tolerance;
        for latent_coordinates in [LatentCoordinates::Centered, LatentCoordinates::NonCentered] {
            for curvature in [LogDetCurvature::Exact, LogDetCurvature::Secant] {
                let fitted = run_tier4(
                    curvature,
                    JointStepControl::LevenbergMarquardt,
                    latent_coordinates,
                );
                let named = format!("{latent_coordinates:?}, {curvature:?}");
                assert!(
                    fitted.converged && fitted.iterations.len() < 100,
                    "{named}: {} iterations, last {:?}",
                    fitted.iterations.len(),
                    fitted.iterations.last()
                );
                assert!(
                    fitted.iterations.last().unwrap().gradient_norm < tolerance,
                    "{named}: stopped on something other than the gradient"
                );
                let gap = fitted.marginal_objective_at_reconverged_modes - reference;
                assert!(
                    (1e-4..2e-4).contains(&gap),
                    "{named}: {gap} nats from the default optimizer"
                );
                assert!(
                    *fitted.eta_gradient_norms.last().unwrap() > 10.0 * tolerance,
                    "{named}: the gradient with respect to eta is {}",
                    fitted.eta_gradient_norms.last().unwrap()
                );
            }
        }
    }

    /// Issue #282, same fixture: under the trust region from the conditional modes, the control
    /// `OptimizerKind::JointSimultaneous` ships, both states meet the gradient tolerance at the
    /// same point, and the non-centered one in fewer iterations: carried as `w` the effects move
    /// with Omega and no block grows as the pivot collapses, where the centered step's
    /// block-Jacobi metric does not see the cross blocks that carry the descent direction.
    ///
    /// When the issue closed, the centered step did not meet the tolerance here at all (200
    /// iterations at a gradient of 1.46, `4.5e-3` nats short). That stall rested on the last
    /// bits of the old mammillary kernel: since its arrowhead decomposition (issue #50) the
    /// centered step reaches the optimum, in 146 iterations in the joint-step study against the
    /// non-centered 78, and is no longer asserted to stall.
    #[test]
    #[ignore = "heavy: run with just check-heavy"]
    fn the_non_centered_trust_region_meets_the_gradient_tolerance_at_a_singular_omega_in_fewer_iterations(
    ) {
        let reference = tier4_rtr_objective();
        let run = |coordinates| {
            run_tier4(
                LogDetCurvature::Secant,
                JointStepControl::TrustRegion,
                coordinates,
            )
        };
        let centered = run(LatentCoordinates::Centered);
        let non_centered = run(LatentCoordinates::NonCentered);
        let tolerance = 1e-4;
        for (named, fitted) in [("centered", &centered), ("non-centered", &non_centered)] {
            assert!(
                fitted.converged && fitted.iterations.last().unwrap().gradient_norm < tolerance,
                "{named}: {} iterations, last {:?}",
                fitted.iterations.len(),
                fitted.iterations.last()
            );
            let gap = fitted.marginal_objective_at_reconverged_modes - reference;
            assert!(
                (1e-4..2e-4).contains(&gap),
                "{named}: {gap} nats from the default optimizer"
            );
        }
        assert!(
            non_centered.iterations.len() < 100
                && 3 * non_centered.iterations.len() < 2 * centered.iterations.len(),
            "non-centered {} iterations against centered {}",
            non_centered.iterations.len(),
            centered.iterations.len()
        );
    }
}
