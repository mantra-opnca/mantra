//! Population-level fixed/Omega/residual gradient and curvature closure for the
//! `conditional_nll`-only part of the Laplace population objective (issue #25, Phase 1).
//!
//! Deliberately **not** wired into `PopulationObservedHessian`/`SubjectScoreOuterProduct`
//! (this crate) or `mantra-fit`'s `block_gradient`/`block_diagonal_curvature`: those all target
//! the *full* `laplace_nll = conditional_nll + 0.5*logdet(H_i)`, and this module only closes the
//! `conditional_nll` term exactly. The Laplace log-determinant's `theta`-sensitivity needs
//! genuine third-order derivatives of the per-subject conditional objective (differentiating
//! `H_i` along the implicit `eta_hat(theta)` path) — a materially larger piece of machinery,
//! deliberately left as a follow-up rather than half-wired into production. See
//! `docs`/the issue for the full derivation; in short, for `theta = [fixed_log; residual_log;
//! omega_log_cholesky]`:
//!
//! - **Gradient** (envelope theorem): since `grad_eta Q_i = 0` at `eta_hat`,
//!   `d(conditional_nll)/d(theta) = partial(Q_i)/partial(theta)` evaluated at `eta_hat` — exact,
//!   with no `d(eta_hat)/d(theta)` term at all.
//! - **Curvature**: `d(conditional_nll)/d(theta_a)/d(theta_b) = partial²(Q_i)/partial(theta_a)
//!   partial(theta_b) + sum_k partial²(Q_i)/partial(theta_a)partial(eta_k) *
//!   d(eta_hat_k)/d(theta_b)`, needing `d(eta_hat)/d(theta)` (via the implicit function theorem,
//!   from the joint second-order Hessian) but no third derivatives.
//!
//! Composes, rather than re-derives:
//! - `mantra_engine::conditional_nll_joint_gradient_hessian` for the fixed/residual/eta blocks
//!   (structural AD plus closed-form residual-parameter derivatives),
//! - `mantra_engine::eta_prior_omega_natural_derivatives`/`eta_prior_omega_natural_hessian` for
//!   the eta-prior's dependence on Omega's natural-scale entries,
//! - `mantra_manifolds::SpdPoint`'s log-Cholesky chart Jacobian and its second-derivative
//!   extension to chain the Omega block through to log-Cholesky coordinates exactly.
//!
//! The elimination of `eta` — the implicit-function-theorem solve here, and every trace and solve
//! of the Laplace closures built on it — is done in the basis of the random effects where `Omega`
//! is the identity at the current point (issue #280, `whitened_eta`): the same formulas, given the
//! joint derivatives with their eta slots contracted with `Omega`'s Cholesky factor and the
//! whitened chart derivatives, so that no `Omega^-1` is formed. In the eta basis they lost the
//! Omega-coordinate gradient as `1 / lambda_min^2` when `Omega` went singular.
use mantra_types::math;

use std::sync::{Arc, OnceLock};

use mantra_exec::reduce::Accumulator;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_engine::{
    conditional_nll_joint_higher_order_derivatives, conditional_nll_joint_third_order_derivatives,
    eta_prior_omega_natural_derivatives, eta_prior_omega_natural_hessian, evaluate_subject_seeded,
    solve_cholesky, SubjectModeCache,
};
use mantra_manifolds::{CovarianceChart, SpdPoint};
use mantra_model::{
    cholesky, ExecutableModelPlan, GradingPolicy, HigherOrderDual, LogDetHessianModel,
    RuntimePolicy,
};
use mantra_types::{MantraError, Result, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::moving_basis::MovingBasis;
use crate::omega_cell_fold::OmegaCellFold;
use crate::subject_axis::{AtJointPass, JointPass};
use crate::third_order_jet_memo::{shared_third_order_jet, ThirdOrderJetMemo};
use crate::{
    factorization_status, InformationDecomposition, InformationKind, InformationMatrix,
    SubjectInformationContribution,
};

/// Builds the "all subjects failed" error for a population-level closure, from each failed
/// subject's own real error (issue #143: the previous version of every one of this module's
/// all-failed branches discarded every per-subject `Err`'s message via `.flatten()`, leaving only
/// this generic wrapper with no way to diagnose the actual numerical cause). Subjects sharing an
/// identical message are grouped, since a systematic failure (e.g. every subject hitting the same
/// ODE stiffness at an initial point) would otherwise repeat the same line once per subject.
pub(crate) fn all_subjects_failed_error(
    stage: &str,
    total: usize,
    failures: Vec<(SubjectId, MantraError)>,
) -> MantraError {
    let mut by_message: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for (id, error) in failures {
        by_message.entry(error.to_string()).or_default().push(id.0);
    }
    let detail = by_message
        .into_iter()
        .map(|(message, ids)| format!("{} subject(s) ({}): {message}", ids.len(), ids.join(", ")))
        .collect::<Vec<_>>()
        .join("; ");
    MantraError::Numerical(format!(
        "all {total} subjects in the population failed numerical evaluation during {stage}: {detail}"
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PopulationGradientKind {
    PopulationConditionalNllGradientViaImplicitFunctionTheorem,
    /// Exact **full** `laplace_nll` gradient (`conditional_nll` plus the log-determinant term)
    /// via the implicit function theorem (issue #27).
    PopulationLaplaceNllGradientViaImplicitFunctionTheorem,
    /// Exact full `laplace_nll` gradient obtained with the conditional-mode adjoint equation.
    PopulationLaplaceNllGradientViaImplicitAdjoint,
    /// The occasion-aware (`[eta; kappa]`, `joint_laplace`) population `laplace_nll` gradient
    /// (issue #52 Stage 4): the conditional term exactly via the envelope theorem, the
    /// log-determinant term by the candidate its `random_effect_treatment` declares
    /// (`crate::occasion_population_closure`).
    PopulationOccasionLaplaceNllGradient,
    /// Exact class-marginalized `laplace_nll` gradient for a `population_mixture`-bearing plan
    /// (issue #175): each class's own exact implicit-function-theorem gradient combined via the
    /// posterior-weighted finite-mixture score identity (`crate::mixture_information`).
    PopulationMixtureLaplaceNllGradient,
    /// Exact class-marginalized `laplace_nll` gradient for a `population_mixture`-bearing plan
    /// via the conditional-mode adjoint equation (issue #175): each class's own exact
    /// `ImplicitAdjoint` gradient combined via the same posterior-weighted identity as
    /// [`Self::PopulationMixtureLaplaceNllGradient`], gradient only — this backend never forms a
    /// Hessian (`crate::mixture_information`).
    PopulationMixtureLaplaceNllGradientViaImplicitAdjoint,
    /// Exact gradient of the adaptive Gauss-Hermite population objective (issue #252): the same
    /// finite-`n` tensor-grid approximation the value path evaluates, differentiated through the
    /// conditional mode, the Hessian scale and every node's own derivatives
    /// (`crate::agq_closure`). Never reported as a Laplace gradient.
    PopulationAgqNllGradient,
    /// Exact gradient of the `LaplaceExpectedCurvatureContinuous` population objective (issue
    /// #222, `crate::expected_curvature_closure`). Never reported as a Laplace gradient.
    PopulationExpectedCurvatureNllGradient,
    /// The exact gradient of the class-marginalized adaptive Gauss-Hermite objective of a
    /// `population_mixture` plan: `-logsumexp_k(ln w_k - AGQ_ik)` differentiated through each
    /// class's own node map (issue #252). Never the Laplace mixture gradient.
    PopulationMixtureAgqNllGradient,
}

/// The vector-shaped analogue of `InformationMatrix`: same declared-treatment metadata
/// convention (AGENTS.md invariant 1 applies to gradients exactly as it does to information
/// matrices — a quantity's expectation/chart/random-effect treatment must always be stated), but
/// `values` is a vector, not a matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientVector {
    pub kind: PopulationGradientKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectGradientContribution {
    pub subject: SubjectId,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationGradientDecomposition {
    pub gradient: PopulationGradientVector,
    pub subjects: Vec<SubjectGradientContribution>,
}

/// The engine's `[fixed; residual; latent]` joint gradient and Hessian restricted to the free
/// residual parameters (issue #325): the rows and columns of a held residual parameter are dropped,
/// and nothing else moves. With none held it is the identity.
pub(crate) fn restrict_to_free_residuals(
    model: &ExecutableModelPlan,
    fixed: usize,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let all = model.residual_parameter_count();
    let free = model.free_residual_indices();
    if free.len() == all {
        return (gradient, hessian);
    }
    let keep: Vec<usize> = (0..fixed)
        .chain(free.iter().map(|&index| fixed + index))
        .chain(fixed + all..gradient.len())
        .collect();
    let gradient = keep.iter().map(|&i| gradient[i]).collect();
    let hessian = keep
        .iter()
        .map(|&i| keep.iter().map(|&j| hessian[i][j]).collect())
        .collect();
    (gradient, hessian)
}

/// Names every `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky;
/// rho_log_cholesky]` coordinate from the compiled plan's own semantic ids (fixed/residual, each
/// labeled by its own domain chart via `ParameterDomain::coordinate_label`) and the Omega/Pi/Rho
/// charts' row-major `(a,b)` convention (`SpdPoint::coordinates`), mirroring `parameter_names`'s
/// "never assume fixed CL/V/Ka-style names" discipline. The `pi_log_cholesky_*`/`rho_log_
/// cholesky_*` blocks (issue #52 Stage 4; issue #81 Stage 2a phase 4) are each empty for a plan
/// without an occasion/period block respectively, so the eta-only closures — which reject occasion
/// blocks outright — never see either. The `omega_log_cholesky_*` block is sized by
/// `omega_free_dimension()`, not `eta_dimension()`, so a replica contributes no coordinate of its
/// own (issues #98/#186) — this count must match `OmegaPrecomputedDerivatives::for_omega`'s own
/// `m` exactly, since callers size `theta_dim` from this function independently of `for_omega`.
pub fn theta_parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    // Issue #199: a held-nonzero structural/residual parameter has no fitting coordinate — name
    // only the free ones. `joint_blocks_from`'s own theta assembly (via
    // `free_theta_prefix_positions`) selects the identical set, in the identical order, from the
    // raw joint AD tensors, so this list and that function's `theta_gradient`/`theta_hessian`
    // output always agree on both length and position.
    let mut names = model.free_fixed_coordinate_labels();
    names.extend(model.free_residual_coordinate_labels());
    for (a, b) in model.omega_free_coordinate_entries() {
        names.push(format!("omega_log_cholesky_{a}_{b}"));
    }
    // A FREM plan's covariate block (issue #212), after Omega: the moving basis carries these
    // as chart coordinates, so the closures' theta order puts them here.
    names.extend(model.frem_coordinate_labels());
    // Pi's and Rho's free sub-blocks (issue #325): a held group is no coordinate, and with none held
    // the free dimension is the whole.
    for (a, b) in model.pi_free_coordinate_entries() {
        names.push(format!("pi_log_cholesky_{a}_{b}"));
    }
    for (a, b) in model.rho_free_coordinate_entries() {
        names.push(format!("rho_log_cholesky_{a}_{b}"));
    }
    // Issue #81 axis 1 phase 4b-ii-C: `sigma_group_log_cholesky_*`, empty for a plan without a
    // group-level block (`group_dimension() == 0`), the same "empty when absent" convention
    // `pi`/`rho` established — every eta-only/occasion-only closure, which never sees a
    // group-bearing plan, is unaffected bit for bit.
    if model.group_chain.len() == 1 {
        // The tier's free sub-block (issue #325): a held group or cell is no coordinate.
        for (a, b) in model.group_free_coordinate_entries(0) {
            names.push(format!("sigma_group_log_cholesky_{a}_{b}"));
        }
    } else {
        let t = model.group_dimension();
        for a in 0..t {
            for b in 0..=a {
                names.push(format!("sigma_group_log_cholesky_{a}_{b}"));
            }
        }
    }
    names
}

/// One subject's implicit-function-theorem closure: `d(eta_hat)/d(theta)`, and the exact
/// gradient/Hessian of this subject's own `conditional_nll` term with respect to
/// `theta = [fixed_log; residual_log; omega_log_cholesky]`.
pub struct SubjectImplicitFunctionTheoremClosure {
    pub eta_hat: Vec<f64>,
    /// `d(eta_hat)/d(theta)`, `q x theta_dim` (`eta_ids` order, then `theta_parameter_names` order).
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// `evaluate_subject_seeded`'s own convergence flag for `eta_hat`'s conditional-mode search.
    /// `false` means the envelope/implicit-function-theorem assumption this closure's gradient and
    /// Hessian both rely on (`grad_eta Q = 0` at `eta_hat`) does not exactly hold here — callers
    /// must check this rather than trusting the closure unconditionally (issue #154).
    pub converged: bool,
    /// Damping added to the joint `eta`-`eta` Hessian block before its Cholesky factorization,
    /// `0.0` if none was needed. This block is mathematically guaranteed positive definite at a
    /// genuine conditional-mode minimum, but the higher-order joint AD/ODE sensitivity computation
    /// that produces it can lose that property to floating-point error at an extreme/near-
    /// degenerate mode (issue #143); a nonzero value here means `whitened.h_lower` (and everything
    /// derived from it, including `eta_theta_sensitivity`) is a regularized approximation, not the
    /// exact factor — callers must check this rather than trusting it unconditionally, the same
    /// way `converged` already must be checked (issue #154). The block and its damping are in the
    /// basis where `Omega` is the identity.
    pub eta_hessian_damping: f64,
    /// The mode in the eta basis where `Omega` is the identity (issue #280): what `gradient`,
    /// `hessian` and `eta_theta_sensitivity` were computed from, and what the closures built on
    /// this one (the Laplace closure, the adaptive Gauss-Hermite grid) contract over the eta
    /// index.
    pub whitened: WhitenedMode,
}

/// A conditional mode in the whitened eta basis `eta = L z` (issue #280, `whitened_eta`).
#[derive(Debug, Clone)]
pub struct WhitenedMode {
    /// `L^-1 eta_hat`.
    pub z: Vec<f64>,
    /// `L^-1 d(eta_hat)/d(theta)`, `q x theta_dim`.
    pub sensitivity: Vec<Vec<f64>>,
    /// Cholesky factor of the whitened conditional Hessian `I + L^T A L`.
    pub h_lower: Vec<Vec<f64>>,
    /// The subject's joint `(theta, z)` derivative blocks at the mode
    /// ([`whitened_joint_blocks_from`]), retained so a consumer that needs the mode's own blocks
    /// (the adaptive Gauss-Hermite grid's centre node, issue #252) does not evaluate them a second
    /// time.
    pub blocks: SubjectJointBlocks,
}

/// [`SubjectJointBlocks`] at `eta = L z` in the basis where `Omega = L L^T` is the identity
/// (issue #280), from the observation term's joint derivative there: `eta_gradient`, `cross` and
/// `eta_hessian` are with respect to `z`, the prior is `0.5 z'z`, and the Omega rows chain the
/// prior through the whitened chart derivatives, so no `Omega^-1` is formed. `conditional_nll` is
/// the observation NLL plus `0.5 z'z`: it leaves out the prior's normalizing constant
/// `0.5 ln|Omega| + 0.5 q ln 2 pi`, which does not depend on `z`.
pub(crate) fn whitened_joint_blocks_from(
    model: &ExecutableModelPlan,
    z: &[f64],
    whitening: &OmegaWhitening,
    observation: mantra_engine::lane_passes::JointGradientHessian,
) -> Result<SubjectJointBlocks> {
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    joint_blocks_from(
        model,
        z,
        &whitening.derivatives,
        whitened_joint_with_prior(theta_count, &whitening.lower, z, observation),
    )
}

/// [`whitened_joint_blocks_from`] at `z`, from one second-order pass of the observation term at
/// `eta = L z`. `model` reads no free `omega` cell (a caller that folds them passes the folded
/// plan).
pub(crate) fn whitened_joint_blocks_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    z: &[f64],
    whitening: &OmegaWhitening,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectJointBlocks> {
    let eta = crate::whitened_eta::unwhiten_vector(&whitening.lower, z);
    whitened_joint_blocks_from(
        model,
        z,
        whitening,
        mantra_engine::observation_nll_joint_gradient_hessian(
            model,
            subject,
            &eta,
            generic_ode_solver,
        )?,
    )
}

/// The first-order part of [`whitened_joint_blocks_at`], from the observation term's first-order
/// joint pass.
pub(crate) fn whitened_joint_gradient_blocks_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    z: &[f64],
    whitening: &OmegaWhitening,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectJointGradientBlocks> {
    let eta = crate::whitened_eta::unwhiten_vector(&whitening.lower, z);
    whitened_joint_gradient_blocks_from(
        model,
        z,
        whitening,
        mantra_engine::observation_nll_joint_gradient(model, subject, &eta, generic_ode_solver)?,
    )
}

/// [`whitened_joint_gradient_blocks_at`] from the observation term and its joint gradient at
/// `eta = L z`, however that pass was taken (one subject's quadrature nodes in lanes, issue #362).
pub(crate) fn whitened_joint_gradient_blocks_from(
    model: &ExecutableModelPlan,
    z: &[f64],
    whitening: &OmegaWhitening,
    (observation_nll, joint_gradient): (f64, Vec<f64>),
) -> Result<SubjectJointGradientBlocks> {
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let q = z.len();
    let precomputed = &whitening.derivatives;
    let (omega_gradient, _) = eta_prior_omega_natural_derivatives(z, &precomputed.omega)?;
    let mut theta_gradient = vec![0.0; free_len + precomputed.m];
    for (out, &full) in free_positions.iter().enumerate() {
        theta_gradient[out] = joint_gradient[full];
    }
    for c in 0..precomputed.m {
        theta_gradient[free_len + c] = (0..precomputed.omega_rows)
            .map(|row| omega_gradient[row] * precomputed.omega_jacobian[row][c])
            .sum();
    }
    let mut eta_gradient = crate::whitened_eta::whiten_covector(
        &whitening.lower,
        &joint_gradient[p_full + r_full..p_full + r_full + q],
    );
    for (g, value) in eta_gradient.iter_mut().zip(z) {
        *g += value;
    }
    Ok(SubjectJointGradientBlocks {
        conditional_nll: observation_nll + 0.5 * z.iter().map(|v| v * v).sum::<f64>(),
        theta_gradient,
        eta_gradient,
    })
}

/// The observation term's joint second-order derivative over `[fixed; residual; eta]` in the
/// whitened basis, with the prior added there: `0.5 z'z` on the value, `L^T g + z` on the eta
/// gradient, the theta-eta block times `L`, and `L^T A L + I` on the eta-eta block. What
/// `mantra_engine::add_eta_prior_to_joint` returns, in the basis where `Omega` is the identity,
/// without the prior's normalizing constant.
#[allow(clippy::needless_range_loop)]
fn whitened_joint_with_prior(
    theta_count: usize,
    lower: &[Vec<f64>],
    z: &[f64],
    (value, mut gradient, mut hessian): (f64, Vec<f64>, Vec<Vec<f64>>),
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let value = value + 0.5 * z.iter().map(|v| v * v).sum::<f64>();
    let q = z.len();
    let eta = theta_count..theta_count + q;
    let eta_gradient = crate::whitened_eta::whiten_covector(lower, &gradient[eta.clone()]);
    for (k, value) in eta_gradient.into_iter().enumerate() {
        gradient[theta_count + k] = value + z[k];
    }
    for row in 0..theta_count {
        let contracted = crate::whitened_eta::whiten_covector(lower, &hessian[row][eta.clone()]);
        for (k, value) in contracted.into_iter().enumerate() {
            hessian[row][theta_count + k] = value;
            hessian[theta_count + k][row] = value;
        }
    }
    // L^T A L: columns first (A L), then rows.
    let mut right = vec![vec![0.0; q]; q];
    for (i, row) in right.iter_mut().enumerate() {
        *row = crate::whitened_eta::whiten_covector(lower, &hessian[theta_count + i][eta.clone()]);
    }
    for k in 0..q {
        let column: Vec<f64> = (0..q).map(|i| right[i][k]).collect();
        let contracted = crate::whitened_eta::whiten_covector(lower, &column);
        for (l, value) in contracted.into_iter().enumerate() {
            hessian[theta_count + l][theta_count + k] = value;
        }
    }
    for k in 0..q {
        for l in (k + 1)..q {
            let average = 0.5
                * (hessian[theta_count + k][theta_count + l]
                    + hessian[theta_count + l][theta_count + k]);
            hessian[theta_count + k][theta_count + l] = average;
            hessian[theta_count + l][theta_count + k] = average;
        }
        hessian[theta_count + k][theta_count + k] += 1.0;
    }
    (value, gradient, hessian)
}

/// Subject-independent Omega chart and matrix-inverse derivatives, hoisted out of the
/// per-subject evaluation loop (Issue #83).
#[derive(Debug, Clone)]
pub struct OmegaPrecomputedDerivatives {
    pub omega: Vec<Vec<f64>>,
    pub omega_inverse: Vec<Vec<f64>>,
    /// `d(Omega^-1)/d(theta_c)` for each log-Cholesky coordinate c in 0..m (symmetric q x q matrix).
    /// Subject-independent; `Arc`-shared so per-subject consumers (e.g.
    /// `SubjectLaplaceHessianVectorOperator`) can retain a reference without deep-cloning it.
    pub d1_omega_inv: Arc<Vec<Vec<Vec<f64>>>>,
    /// [`Self::d2_omega_inv`], once read.
    d2_omega_inv: OnceLock<Arc<Vec<Vec<Vec<Vec<f64>>>>>>,
    /// `SpdPoint` chart Jacobian: `J[row][c] = d(Omega[a][b])/d(theta_c)`.
    pub omega_jacobian: Vec<Vec<f64>>,
    /// `SpdPoint` chart Hessian: `S[row][c][e] = d²(Omega[a][b])/d(theta_c)/d(theta_e)`.
    pub omega_second: Vec<Vec<Vec<f64>>>,
    pub omega_rows: usize,
    pub m: usize,
    /// The same derivatives in the eta basis where this `omega` is the identity (issue #280);
    /// `None` only on the whitened set itself.
    pub whitening: Option<Arc<OmegaWhitening>>,
    /// The basis `eta = B(c) w` that moves with this chart (issue #278, `moving_basis`), which
    /// the single-level Laplace closures eliminate the random effects in; `None` only on the
    /// whitened set itself.
    pub basis: Option<Arc<MovingBasis>>,
}

/// The eta basis `eta = L z` in which `Omega = L L^T` is the identity at the current point, with
/// the chart derivatives of `Omega~(theta) = L^-1 Omega(theta) L^-T` there (issue #280, see
/// `whitened_eta`). `derivatives.omega` and `derivatives.omega_inverse` are the identity, and its
/// `d1_omega_inv[c]` is `-L^-1 (dOmega/dtheta_c) L^-T`: of order one whatever `Omega`'s smallest
/// eigenvalue is, where the eta basis's `-Omega^-1 (dOmega/dtheta_c) Omega^-1` grows as its
/// inverse square.
#[derive(Debug, Clone)]
pub struct OmegaWhitening {
    /// The Cholesky factor `L` of `Omega`.
    pub lower: Vec<Vec<f64>>,
    pub derivatives: OmegaPrecomputedDerivatives,
}

/// The symmetric `q x q` matrix whose lower triangle, row-major, is `value(row)`.
#[allow(clippy::needless_range_loop)]
fn symmetric_from_lower_rows(q: usize, value: impl Fn(usize) -> f64) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; q]; q];
    let mut row = 0;
    for i in 0..q {
        for j in 0..=i {
            let entry = value(row);
            matrix[i][j] = entry;
            matrix[j][i] = entry;
            row += 1;
        }
    }
    matrix
}

fn matrix_multiply(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let k_dim = b.len();
    let m_dim = if k_dim > 0 { b[0].len() } else { 0 };
    let mut out = vec![vec![0.0; m_dim]; n];
    for i in 0..n {
        for k in 0..k_dim {
            let aik = a[i][k];
            if aik != 0.0 {
                for j in 0..m_dim {
                    out[i][j] += aik * b[k][j];
                }
            }
        }
    }
    out
}

impl OmegaPrecomputedDerivatives {
    /// The Omega-specific entry point every exact-closure caller should use (as opposed to
    /// [`Self::new`], which stays a generic any-matrix chart builder also used for Pi). Builds the
    /// log-Cholesky chart on `model.free_omega_matrix()` (the reduced principal submatrix restricted
    /// to non-replica etas) and expands each Jacobian column and Hessian slice back to the full
    /// `eta_dimension()` shape via `model.expand_omega_like(...)` before flattening into
    /// `omega_jacobian`/`omega_second`'s natural-lower-triangle row layout (issues #98/#186). This
    /// expansion is a fixed, value-independent 0/1/copy selection map (a replica's cell is an exact
    /// copy of its source's; every cross-block cell is exactly zero), so it commutes exactly with
    /// differentiation — the same map already used for natural values and for the fitting
    /// coordinate round-trip. On a model with no `omega_replicas`, `free_omega_matrix()` and
    /// `expand_omega_like` are both provable no-ops, so this is unconditional: no separate
    /// replicated/unreplicated branch.
    pub fn for_omega(model: &ExecutableModelPlan) -> Result<Self> {
        // Issue #199: a held-*nonzero* Omega group is fully supported here — `free_omega_matrix`/
        // `expand_omega_derivative_like` already exclude it from the chart and zero-fill its
        // Jacobian/Hessian contribution, exactly as a replica already does for its own reason. A
        // held-*zero* group is different: it makes `cholesky(&model.omega)` below fail outright
        // (this constructor still inverts the literal full matrix, not a held-zero-reduced
        // submatrix — only the per-subject conditional-mode search in mantra-engine supports that
        // boundary case), so it stays rejected explicitly.
        model.reject_held_zero_omega(
            "the exact Laplace closure's Omega chart derivatives (OmegaPrecomputedDerivatives)",
        )?;
        // The factors the plan carries (issue #278): those Omega was declared by where it was,
        // and those of the matrices otherwise.
        // On the chart of Omega's declared structure (issue #34): its coordinates, and so the
        // columns of every derivative below, are the free ones only.
        let free_point = (model.omega_free_dimension() > 0)
            .then(|| model.free_omega_chart_point())
            .transpose()?;
        // A FREM plan's covariate-block coordinates (issue #212) are chart coordinates of the
        // moving basis that write no cell of `B`: the taught closures add the covariate term over
        // them, and `m` stays Omega's own count.
        Self::new_with_free_chart(
            &model.omega,
            model.omega_lower()?,
            free_point,
            MovingBasis::for_omega(model)?
                .with_extra_coordinates(model.frem_coordinate_dimension()),
            |free| model.expand_omega_derivative_like(free),
        )
    }

    /// Pi's chart derivatives (issue #325): [`Self::new`] on the whole block where nothing in it is
    /// held, and where a group is, the chart of Pi's free sub-block with each natural row read over
    /// the whole matrix (a held cell's derivative exactly zero), as [`Self::for_omega`] reads
    /// Omega's. A held-zero group has no factor and is refused.
    pub fn for_pi(model: &ExecutableModelPlan) -> Result<Self> {
        let block = model
            .occasion_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no occasion-level block".into()))?;
        // Always on the factor the plan carries, never a re-factoring of its matrix: a latent
        // elimination compares this chart's factor with the one the latent vector is whitened by,
        // and a block of two effects or more moved on its chart has a declared factor that is not
        // the Cholesky factor of its product to the bit.
        model.reject_held_zero_pi("the occasion closure's Pi chart derivatives")?;
        Self::new_with_free_chart(
            &block.pi,
            model.pi_lower()?,
            (model.pi_free_dimension() > 0)
                .then(|| model.free_pi_chart_point())
                .transpose()?,
            MovingBasis::of_factor(model.pi_lower()?),
            |free| model.expand_pi_derivative_like(free),
        )
    }

    /// Rho's chart derivatives, as [`Self::for_pi`] reads Pi's.
    pub fn for_rho(model: &ExecutableModelPlan) -> Result<Self> {
        let block = model
            .period_block
            .as_ref()
            .ok_or_else(|| MantraError::Validation("plan has no period-level block".into()))?;
        model.reject_held_zero_rho("the occasion closure's Rho chart derivatives")?;
        Self::new_with_free_chart(
            &block.rho,
            model.rho_lower()?,
            (model.rho_free_dimension() > 0)
                .then(|| model.free_rho_chart_point())
                .transpose()?,
            MovingBasis::of_factor(model.rho_lower()?),
            |free| model.expand_rho_derivative_like(free),
        )
    }

    /// Group tier `tier`'s `Sigma_group` chart derivatives, as [`Self::for_pi`] reads Pi's (issue
    /// #325): always on the factor the plan carries for the tier, with a held group or cell
    /// dropping its coordinates and a held-zero group refused.
    pub fn for_group(model: &ExecutableModelPlan, tier: usize) -> Result<Self> {
        let compiled = model.group_chain.get(tier).ok_or_else(|| {
            MantraError::Validation(format!(
                "the plan has no group tier {tier} (a chain of {})",
                model.group_chain.len()
            ))
        })?;
        model.reject_held_zero_group("the group closure's Sigma_group chart derivatives")?;
        let lower = model.sigma_group_lower(tier)?;
        Self::new_with_free_chart(
            &compiled.sigma_group,
            lower,
            (model.group_free_dimension(tier) > 0)
                .then(|| model.free_group_chart_point(tier))
                .transpose()?,
            MovingBasis::of_factor(lower),
            |free| model.expand_group_derivative_like(tier, free),
        )
    }

    /// The number of chart coordinates the moving basis carries: Omega's `m`, and on a FREM plan
    /// the covariate block's coordinates after them (issue #212).
    pub fn chart_dimension(&self) -> usize {
        self.basis
            .as_ref()
            .map_or(self.m, |basis| basis.coordinates())
    }

    pub fn new(omega: &[Vec<f64>]) -> Result<Self> {
        let free_point = SpdPoint::new(omega.to_vec())?;
        let lower = cholesky(omega)?;
        let basis = MovingBasis::of_factor(&lower);
        Self::new_with_free_chart(omega, &lower, Some(free_point), basis, |free| free.to_vec())
    }

    #[allow(clippy::needless_range_loop)]
    fn new_with_free_chart(
        omega: &[Vec<f64>],
        omega_lower: &[Vec<f64>],
        free_point: Option<SpdPoint>,
        basis: MovingBasis,
        expand: impl Fn(&[Vec<f64>]) -> Vec<Vec<f64>>,
    ) -> Result<Self> {
        let q = omega.len();
        // No free point: every effect of the block is held (issue #325), a block with no
        // coordinate, whose derivatives have no columns.
        let free_dim = free_point.as_ref().map_or(0, |point| point.matrix().len());
        let (free_jacobian, free_second) = match &free_point {
            Some(point) => (
                point.natural_lower_triangle_and_coordinate_jacobian()?.1,
                point
                    .natural_lower_triangle_second_coordinate_derivatives()?
                    .1,
            ),
            None => (Vec::new(), Vec::new()),
        };
        let m = free_jacobian.first().map_or(0, |row| row.len());
        let omega_rows = q * (q + 1) / 2;

        // Expand each chart coordinate's Jacobian column from the reduced free_dim x free_dim
        // shape to the full q x q shape (a replica's entry becomes an exact copy of its source's),
        // then flatten the expansion's lower triangle into this column of the full Jacobian.
        let mut omega_jacobian = vec![vec![0.0; m]; omega_rows];
        for c in 0..m {
            let mut column_matrix = vec![vec![0.0; free_dim]; free_dim];
            let mut row = 0;
            for i in 0..free_dim {
                for j in 0..=i {
                    let val = free_jacobian[row][c];
                    column_matrix[i][j] = val;
                    column_matrix[j][i] = val;
                    row += 1;
                }
            }
            let expanded = expand(&column_matrix);
            let mut out_row = 0;
            for i in 0..q {
                for j in 0..=i {
                    omega_jacobian[out_row][c] = expanded[i][j];
                    out_row += 1;
                }
            }
        }

        // Same reshape-expand-flatten for each (c, e) coordinate pair of the chart's second
        // derivatives.
        let mut omega_second = vec![vec![vec![0.0; m]; m]; omega_rows];
        for c in 0..m {
            for e in 0..m {
                let mut slice_matrix = vec![vec![0.0; free_dim]; free_dim];
                let mut row = 0;
                for i in 0..free_dim {
                    for j in 0..=i {
                        let val = free_second[row][c][e];
                        slice_matrix[i][j] = val;
                        slice_matrix[j][i] = val;
                        row += 1;
                    }
                }
                let expanded = expand(&slice_matrix);
                let mut out_row = 0;
                for i in 0..q {
                    for j in 0..=i {
                        omega_second[out_row][c][e] = expanded[i][j];
                        out_row += 1;
                    }
                }
            }
        }

        let natural = Self::from_chart_derivatives(
            omega,
            omega_lower,
            omega_jacobian,
            omega_second,
            omega_rows,
            m,
        )?;

        // The same chart derivatives in the basis where `omega` is the identity (issue #280).
        let lower = omega_lower.to_vec();
        let mut whitened_jacobian = vec![vec![0.0; m]; omega_rows];
        let mut whitened_second = vec![vec![vec![0.0; m]; m]; omega_rows];
        let write_lower_rows = |matrix: &[Vec<f64>], mut put: Box<dyn FnMut(usize, f64) + '_>| {
            let mut row = 0;
            for i in 0..q {
                for j in 0..=i {
                    put(row, matrix[i][j]);
                    row += 1;
                }
            }
        };
        for c in 0..m {
            let j_c = symmetric_from_lower_rows(q, |row| natural.omega_jacobian[row][c]);
            let s_c = crate::whitened_eta::whiten_covariance_derivative(&lower, &j_c)?;
            write_lower_rows(
                &s_c,
                Box::new(|row, value| whitened_jacobian[row][c] = value),
            );
            for e in 0..=c {
                if (0..omega_rows).all(|row| natural.omega_second[row][c][e] == 0.0) {
                    continue;
                }
                let k_ce = symmetric_from_lower_rows(q, |row| natural.omega_second[row][c][e]);
                let whitened = crate::whitened_eta::whiten_covariance_derivative(&lower, &k_ce)?;
                write_lower_rows(
                    &whitened,
                    Box::new(|row, value| {
                        whitened_second[row][c][e] = value;
                        whitened_second[row][e][c] = value;
                    }),
                );
            }
        }
        let identity: Vec<Vec<f64>> = (0..q)
            .map(|i| (0..q).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        let derivatives = Self::from_chart_derivatives(
            &identity,
            &identity,
            whitened_jacobian,
            whitened_second,
            omega_rows,
            m,
        )?;
        Ok(Self {
            whitening: Some(Arc::new(OmegaWhitening { lower, derivatives })),
            basis: Some(Arc::new(basis)),
            ..natural
        })
    }

    /// The basis that moves with this chart (issue #278, `moving_basis`).
    pub fn moving_basis(&self) -> Result<&Arc<MovingBasis>> {
        self.basis.as_ref().ok_or_else(|| {
            MantraError::Validation(
                "these Omega derivatives are already in the whitened eta basis".into(),
            )
        })
    }

    /// The coordinates `w` of a random-effect vector in the basis that moves with this chart
    /// (`eta = B w`), from the vector and, where a search left them, its whitened coordinates
    /// `z = L^-1 eta` (`SubjectEvaluation::eta_whitened`): a latent vector alone cannot hold a
    /// coordinate along a collapsed pivot (issue #278).
    pub fn latent_coordinates(
        &self,
        eta: &[f64],
        eta_whitened: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        let z = crate::whitened_eta::whitened_mode(&self.whitening()?.lower, eta, eta_whitened)?;
        self.moving_basis()?.latent_mode(&z)
    }

    /// `0.5 ln|Omega(c)|` with its gradient and Hessian in the chart coordinates `c`: the part of
    /// the eta prior's normalizing term that depends on Omega, which the joint blocks in the
    /// moving basis leave out ([`subject_moving_joint_blocks_at`]) and a joint penalized objective
    /// needs.
    ///
    /// Without a `same` replica `ln|Omega|` is twice the sum of the logged diagonals of the
    /// factor: the gradient is constant and the Hessian zero, at any pivot. With one, the
    /// replica's block is `N N^T` for rows `N` of the free factor, and the Hessian is
    /// `0.5 (tr(Omega^-1 d2Omega) - tr(Omega^-1 dOmega Omega^-1 dOmega))` from the chart
    /// derivatives in the basis where Omega is the identity, which is a difference of terms of
    /// order the inverse square of a collapsed pivot (issue #280).
    #[allow(clippy::needless_range_loop)]
    pub fn half_prior_log_determinant(&self) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let whitening = self.whitening()?;
        let basis = self.moving_basis()?;
        let q = whitening.lower.len();
        let m = self.m;
        let value: f64 = (0..q).map(|i| math::ln(whitening.lower[i][i])).sum();
        let gradient: Vec<f64> = basis
            .log_determinant_gradient()
            .iter()
            .map(|g| 0.5 * g)
            .collect();
        let mut hessian = vec![vec![0.0; m]; m];
        if basis.has_replicas() {
            let whitened = &whitening.derivatives;
            let first: Vec<Vec<Vec<f64>>> = (0..m)
                .map(|a| symmetric_from_lower_rows(q, |row| whitened.omega_jacobian[row][a]))
                .collect();
            for a in 0..m {
                for b in 0..=a {
                    let second =
                        symmetric_from_lower_rows(q, |row| whitened.omega_second[row][a][b]);
                    let mut trace = 0.0;
                    for i in 0..q {
                        trace += second[i][i];
                        for j in 0..q {
                            trace -= first[a][i][j] * first[b][j][i];
                        }
                    }
                    hessian[a][b] = 0.5 * trace;
                    hessian[b][a] = 0.5 * trace;
                }
            }
        }
        Ok((value, gradient, hessian))
    }

    /// The eta basis in which this `omega` is the identity, and the chart derivatives there.
    pub fn whitening(&self) -> Result<&OmegaWhitening> {
        self.whitening.as_deref().ok_or_else(|| {
            MantraError::Validation(
                "these Omega derivatives are already in the whitened eta basis".into(),
            )
        })
    }

    /// `Omega^-1` and its first and second chart derivatives from `omega`, its lower Cholesky
    /// factor, and the chart's Jacobian and second derivative of it.
    #[allow(clippy::needless_range_loop)]
    fn from_chart_derivatives(
        omega: &[Vec<f64>],
        lower: &[Vec<f64>],
        omega_jacobian: Vec<Vec<f64>>,
        omega_second: Vec<Vec<Vec<f64>>>,
        omega_rows: usize,
        m: usize,
    ) -> Result<Self> {
        let q = omega.len();
        let mut omega_inverse = vec![vec![0.0; q]; q];
        for a in 0..q {
            let mut basis = vec![0.0; q];
            basis[a] = 1.0;
            let column = solve_cholesky(lower, &basis)?;
            for (row, value) in column.into_iter().enumerate() {
                omega_inverse[row][a] = value;
            }
        }

        // 1. D1: d(Omega^-1)/d(theta_c) = -Omega^-1 * J_c * Omega^-1
        let mut d1_omega_inv = Vec::with_capacity(m);
        for c in 0..m {
            let mut j_c = vec![vec![0.0; q]; q];
            let mut row_idx = 0;
            for a in 0..q {
                for b in 0..=a {
                    let val = omega_jacobian[row_idx][c];
                    j_c[a][b] = val;
                    j_c[b][a] = val;
                    row_idx += 1;
                }
            }
            let t1 = matrix_multiply(&j_c, &omega_inverse);
            let mut m_c = matrix_multiply(&omega_inverse, &t1);
            for i in 0..q {
                for j in 0..q {
                    m_c[i][j] = -m_c[i][j];
                }
            }
            for i in 0..q {
                for j in (i + 1)..q {
                    let avg = 0.5 * (m_c[i][j] + m_c[j][i]);
                    m_c[i][j] = avg;
                    m_c[j][i] = avg;
                }
            }
            d1_omega_inv.push(m_c);
        }

        Ok(Self {
            omega: omega.to_vec(),
            omega_inverse,
            d1_omega_inv: Arc::new(d1_omega_inv),
            d2_omega_inv: OnceLock::new(),
            omega_jacobian,
            omega_second,
            omega_rows,
            m,
            whitening: None,
            basis: None,
        })
    }

    /// `d²(Omega^-1)/d(theta_a)/d(theta_b)` for each coordinate pair `(a, b)` in `0..m` (a
    /// symmetric `q x q` matrix), formed on first read (issue #434: the moving-basis closures
    /// never read it, and it is most of the set's construction). Subject-independent;
    /// `Arc`-shared for the same reason as [`Self::d1_omega_inv`].
    pub fn d2_omega_inv(&self) -> &Arc<Vec<Vec<Vec<Vec<f64>>>>> {
        self.d2_omega_inv.get_or_init(|| {
            Arc::new(second_omega_inverse_derivatives(
                &self.omega,
                &self.omega_inverse,
                &self.d1_omega_inv,
                &self.omega_second,
                self.m,
            ))
        })
    }
}

/// [`OmegaPrecomputedDerivatives::d2_omega_inv`]: `-Omega^-1 K_ab Omega^-1 + M_a Omega M_b +
/// M_b Omega M_a` with `M_c` the first derivatives and `K_ab` the chart's second derivative of
/// `Omega`.
#[allow(clippy::needless_range_loop)]
fn second_omega_inverse_derivatives(
    omega: &[Vec<f64>],
    omega_inverse: &[Vec<f64>],
    d1_omega_inv: &[Vec<Vec<f64>>],
    omega_second: &[Vec<Vec<f64>>],
    m: usize,
) -> Vec<Vec<Vec<Vec<f64>>>> {
    let q = omega.len();
    let mut w = Vec::with_capacity(m);
    for a in 0..m {
        w.push(matrix_multiply(&d1_omega_inv[a], omega));
    }

    let mut d2_omega_inv = vec![vec![vec![vec![0.0; q]; q]; m]; m];
    for a in 0..m {
        for b in 0..=a {
            let mut k_ab = vec![vec![0.0; q]; q];
            let mut row_idx = 0;
            let mut is_nonzero = false;
            for i in 0..q {
                for j in 0..=i {
                    let val = omega_second[row_idx][a][b];
                    if val != 0.0 {
                        is_nonzero = true;
                    }
                    k_ab[i][j] = val;
                    k_ab[j][i] = val;
                    row_idx += 1;
                }
            }
            let term1 = if is_nonzero {
                let t_k = matrix_multiply(&k_ab, omega_inverse);
                let mut neg_inv_k_inv = matrix_multiply(omega_inverse, &t_k);
                for i in 0..q {
                    for j in 0..q {
                        neg_inv_k_inv[i][j] = -neg_inv_k_inv[i][j];
                    }
                }
                neg_inv_k_inv
            } else {
                vec![vec![0.0; q]; q]
            };
            let term2 = matrix_multiply(&w[a], &d1_omega_inv[b]);
            let mut val = vec![vec![0.0; q]; q];
            for i in 0..q {
                for j in 0..q {
                    val[i][j] = term1[i][j] + term2[i][j] + term2[j][i];
                }
            }
            for i in 0..q {
                for j in (i + 1)..q {
                    let avg = 0.5 * (val[i][j] + val[j][i]);
                    val[i][j] = avg;
                    val[j][i] = avg;
                }
            }
            d2_omega_inv[a][b] = val.clone();
            if a != b {
                d2_omega_inv[b][a] = val;
            }
        }
    }
    d2_omega_inv
}

/// Where a closure finds its coordinates in the joint derivative it is handed.
///
/// With the random effects held in the plan's factor (`eta = L z`, issue #280) the derivative is
/// over `[fixed; residual; z]`, a closure's own coordinates are the free fixed and residual ones,
/// and the Omega coordinates after them are differentiated through the prior
/// ([`OmegaPrecomputedDerivatives`]). In the basis that moves with the chart (issue #278,
/// `moving_basis`) the derivative is over `[fixed; residual; c; w]` and the Omega coordinates are
/// read from it like the others.
pub(crate) struct JetLayout {
    /// The position of each of the closure's coordinates the derivative carries, in order.
    pub positions: Vec<usize>,
    /// The position of the first latent coordinate.
    pub latent_offset: usize,
}

impl JetLayout {
    /// `[fixed; residual; z]`: the Omega coordinates are not in the derivative.
    pub(crate) fn fixed_basis(model: &ExecutableModelPlan) -> Self {
        Self {
            positions: free_theta_prefix_positions(model),
            latent_offset: model.fixed_parameter_ids.len() + model.residual_parameter_count(),
        }
    }

    /// `[fixed; residual; c; w]` with `chart` Omega coordinates `c`.
    pub(crate) fn moving_basis(model: &ExecutableModelPlan, chart: usize) -> Self {
        let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
        let mut positions = free_theta_prefix_positions(model);
        positions.extend(theta_count..theta_count + chart);
        Self {
            positions,
            latent_offset: theta_count + chart,
        }
    }
}

/// [`SubjectJointBlocks`] in the basis `eta = B(c) w` that moves with Omega's chart (issue #278,
/// `moving_basis`), from the observation term's joint second-order derivative over `[fixed;
/// residual; eta]` at `eta = B w`: `eta_gradient`, `cross` and `eta_hessian` are with respect to
/// `w`, the prior is `0.5 w'w` and nothing else, and an Omega row is the observation term's own
/// derivative through `B(c) w`. `conditional_nll` is the observation NLL plus `0.5 w'w`, and
/// `joint_hessian` is over `[fixed; residual; c; w]`.
///
/// The split differs from [`whitened_joint_blocks_from`]'s by the prior's normalizing term
/// `0.5 ln|Omega(c)|`, which these blocks leave out of the Omega rows as well as of the value:
/// with it the conditional Hessian's log-determinant is `ln|A + Omega^-1|`, without it
/// `ln|I + B^T A B|`, and the Laplace term is the same sum.
pub(crate) fn moving_joint_blocks_from(
    model: &ExecutableModelPlan,
    basis: &MovingBasis,
    w: &[f64],
    observation: mantra_engine::lane_passes::JointGradientHessian,
) -> Result<SubjectJointBlocks> {
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let layout = JetLayout::moving_basis(model, basis.coordinates());
    let (mut value, mut gradient, mut joint_hessian) =
        basis.compose_second_order(theta_count, w, observation)?;
    if let Some(block) = model.frem() {
        // A FREM subject's covariate term (issue #212), second order, over the same layout.
        let n = gradient.len();
        let like = HigherOrderDual::constant_through_order_graded(
            0.0,
            n,
            2,
            theta_count + basis.coordinates(),
            GradingPolicy::Gradient,
        );
        let term = crate::frem_term::covariate_term_in_layout(
            model,
            &like,
            theta_count,
            basis.coordinates() - block.coordinate_dimension(),
            w,
            GradingPolicy::Gradient,
            None,
        )?;
        value += term.value;
        for (g, t) in gradient.iter_mut().zip(&term.d1) {
            *g += t;
        }
        for (i, row) in joint_hessian.iter_mut().enumerate() {
            for (h, t) in row.iter_mut().zip(term.d2[i].iter()) {
                *h += t;
            }
        }
    }
    let latent = w.len();
    let at = |j: usize| layout.latent_offset + j;
    for (j, value) in w.iter().enumerate() {
        gradient[at(j)] += value;
        joint_hessian[at(j)][at(j)] += 1.0;
    }
    let positions = &layout.positions;
    Ok(SubjectJointBlocks {
        conditional_nll: value + 0.5 * w.iter().map(|v| v * v).sum::<f64>(),
        theta_gradient: positions.iter().map(|&c| gradient[c]).collect(),
        eta_gradient: (0..latent).map(|j| gradient[at(j)]).collect(),
        theta_hessian: positions
            .iter()
            .map(|&c| positions.iter().map(|&e| joint_hessian[c][e]).collect())
            .collect(),
        cross: positions
            .iter()
            .map(|&c| (0..latent).map(|j| joint_hessian[c][at(j)]).collect())
            .collect(),
        eta_hessian: (0..latent)
            .map(|i| (0..latent).map(|j| joint_hessian[at(i)][at(j)]).collect())
            .collect(),
        joint_hessian,
    })
}

/// Computes `SubjectImplicitFunctionTheoremClosure` for one subject using precomputed Omega derivatives.
pub fn subject_implicit_function_theorem_closure_with_precomputed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    subject_implicit_function_theorem_closure_with_precomputed_cached(
        model,
        subject,
        policy,
        precomputed,
        None,
    )
}

/// One subject's joint `(theta, eta)` derivative blocks at an *arbitrary* `eta` (not necessarily
/// the conditional mode), before any elimination — the arrow-matrix row/column band issue #21's
/// simultaneous step solves directly, and exactly what the implicit-function-theorem closures
/// eliminate at `eta_hat`. `theta` is `[fixed_log; residual_log; omega_log_cholesky]`.
///
/// Every quantity is the joint conditional-mode objective's (data term plus eta prior). The Omega
/// block chains the eta prior's natural-scale closed forms through the log-Cholesky chart; its
/// partial cross blocks with fixed/residual parameters are exactly zero (Omega only enters through
/// the prior), so `theta_hessian`'s fixed/residual–Omega blocks are zero by construction.
#[derive(Debug, Clone)]
pub struct SubjectJointBlocks {
    pub conditional_nll: f64,
    /// `dQ/d(theta)`, `theta_dim`.
    pub theta_gradient: Vec<f64>,
    /// `dQ/d(eta)`, `q` — zero (to the search tolerance) at the conditional mode only.
    pub eta_gradient: Vec<f64>,
    /// `d²Q/d(theta)²` (partials at fixed `eta`), `theta_dim x theta_dim`.
    pub theta_hessian: Vec<Vec<f64>>,
    /// `cross[c][k] = d²Q/d(theta_c)/d(eta_k)`, `theta_dim x q`.
    pub cross: Vec<Vec<f64>>,
    /// `d²Q/d(eta)²`, `q x q` (data term plus `Omega^-1`).
    pub eta_hessian: Vec<Vec<f64>>,
    /// The raw `[fixed_log; residual_log; eta]` joint Hessian the fixed/residual/eta blocks were
    /// read from (`conditional_nll_joint_gradient_hessian`'s).
    pub joint_hessian: Vec<Vec<f64>>,
}

/// Positions into the *full* `[fixed_log; residual_log]` prefix of the raw joint AD tensors
/// (`joint_gradient`/`joint_hessian` from `conditional_nll_joint_gradient_hessian` and its
/// higher-order siblings) that survive into the closure's own reduced theta-space output, in that
/// output's own order — free fixed positions (in `fixed_parameter_ids` order) first, then free
/// residual positions (in `residual_parameter_ids()` order) — issue #199. mantra-engine's AD has
/// no concept of "held": it always differentiates every declared fixed/residual coordinate, so a
/// held one is still present in `joint_gradient`/`joint_hessian` at its original full-space
/// position; this selects which of those positions this closure keeps. Matches
/// `theta_parameter_names`'s own free-label order exactly, so a `theta_gradient`/`theta_hessian`
/// entry and its name always agree.
pub(crate) fn free_theta_prefix_positions(model: &ExecutableModelPlan) -> Vec<usize> {
    let p_full = model.fixed_parameter_ids.len();
    let mut positions = model.free_fixed_indices();
    positions.extend(
        model
            .free_residual_indices()
            .into_iter()
            .map(|i| p_full + i),
    );
    positions
}

/// Computes [`SubjectJointBlocks`] at a carried `eta` (issue #21's simultaneous optimizer calls
/// it at whatever `eta` it currently holds), with the random-effect index in the basis where
/// `Omega = L L^T` is the identity at the current point (issue #280): `eta_gradient`, `cross` and
/// `eta_hessian` are with respect to `z = L^-1 eta`, the eta block is `I + L^T A L` for the
/// observation term's own `A`, and the Omega rows chain the prior through the whitened chart
/// derivatives (`OmegaWhitening`), so no `Omega^-1` or derivative of it is formed.
///
/// It is the joint conditional objective `Q(theta, eta)` differentiated in other eta
/// coordinates, with `L` held where it is: `conditional_nll`, `theta_gradient` and
/// `theta_hessian` do not depend on the basis, `eta_gradient` is `L^T dQ/d(eta)`, a `cross` row
/// is `d^2Q/d(theta_c) d(eta)` times `L`, and `eta_hessian` is `L^T (A + Omega^-1) L`. Assembled
/// in the eta coordinates themselves, the Omega rows are differences of terms that grow as the
/// inverse square of Omega's smallest eigenvalue, and lose it as Omega goes singular; there is
/// no eta-basis sibling of this function for that reason. `joint_hessian` is the raw joint
/// Hessian in the same whitened layout.
///
/// A plan that reads free `omega` cells (issue #97, stage 3) is differentiated with each cell
/// promoted to a fixed coordinate and folded onto the covariance chart (`omega_cell_fold`); the
/// returned `joint_hessian` is then the raw one in the promoted-cell layout
/// `[fixed; cells; residual; eta]`, not the plan's own.
pub fn subject_whitened_joint_blocks_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectJointBlocks> {
    let whitening = precomputed.whitening()?;
    let z = crate::whitened_eta::whiten_vector(&whitening.lower, eta)?;
    // The prior's normalizing constant, which the whitened blocks leave out:
    // `0.5 ln|Omega| + 0.5 q ln 2 pi`.
    let prior_constant = whitening
        .lower
        .iter()
        .enumerate()
        .map(|(i, row)| math::ln(row[i]))
        .sum::<f64>()
        + 0.5 * eta.len() as f64 * math::ln(2.0 * std::f64::consts::PI);
    let blocks_of = |plan: &ExecutableModelPlan| -> Result<SubjectJointBlocks> {
        let mut blocks = whitened_joint_blocks_from(
            plan,
            &z,
            whitening,
            mantra_engine::observation_nll_joint_gradient_hessian(
                plan,
                subject,
                eta,
                generic_ode_solver,
            )?,
        )?;
        blocks.conditional_nll += prior_constant;
        Ok(blocks)
    };
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return blocks_of(model);
    };
    let inner = blocks_of(&fold.plan)?;
    Ok(SubjectJointBlocks {
        conditional_nll: inner.conditional_nll,
        theta_hessian: fold.fold_hessian(&inner.theta_gradient, &inner.theta_hessian)?,
        theta_gradient: fold.fold_vector(&inner.theta_gradient)?,
        cross: fold.fold_leading_axis(&inner.cross)?,
        eta_gradient: inner.eta_gradient,
        eta_hessian: inner.eta_hessian,
        joint_hessian: inner.joint_hessian,
    })
}

/// The first-order part of [`SubjectJointBlocks`]: the conditional objective and its `theta` and
/// `eta` gradients, without the second-order blocks.
pub struct SubjectJointGradientBlocks {
    pub conditional_nll: f64,
    /// `dQ/d(theta)`, `theta_dim`, in the layout of [`SubjectJointBlocks::theta_gradient`].
    pub theta_gradient: Vec<f64>,
    /// `dQ/d(eta)`, `q`.
    pub eta_gradient: Vec<f64>,
}

/// [`SubjectJointBlocks`] of a plan with no free `omega` cell read, from a joint second-order
/// derivative over `[fixed; residual; eta]` that already carries the eta prior, and the Omega
/// chart derivatives `precomputed` in the same eta basis: the whitened set with a derivative
/// whose eta slots are in `z` ([`whitened_joint_blocks_from`]).
pub(crate) fn joint_blocks_from(
    model: &ExecutableModelPlan,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    (conditional_nll, joint_gradient, joint_hessian): mantra_engine::lane_passes::JointGradientHessian,
) -> Result<SubjectJointBlocks> {
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let q = eta.len();

    let omega_jacobian = &precomputed.omega_jacobian;
    let omega_second = &precomputed.omega_second;
    let omega_rows = precomputed.omega_rows;
    let m = precomputed.m;

    // The prior's own `Omega` is the derivative set's: the model's in the eta basis (the same
    // matrix), the identity in the whitened one (issue #280).
    let (omega_gradient, omega_eta_cross) =
        eta_prior_omega_natural_derivatives(eta, &precomputed.omega)?;
    let omega_hessian = eta_prior_omega_natural_hessian(eta, &precomputed.omega)?;

    let theta_dim = free_len + m;
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = vec![vec![0.0; theta_dim]; theta_dim];
    // `cross[c][k] = d^2(nll)/d(theta_c)/d(eta_k)`, needed both for the implicit function
    // theorem (`d(eta_hat)/d(theta) = -H_i^-1 * cross`) and the Hessian chain rule.
    let mut cross = vec![vec![0.0; q]; theta_dim];

    for (out_i, &full_i) in free_positions.iter().enumerate() {
        gradient[out_i] = joint_gradient[full_i];
        for (out_j, &full_j) in free_positions.iter().enumerate() {
            hessian[out_i][out_j] = joint_hessian[full_i][full_j];
        }
        for k in 0..q {
            cross[out_i][k] = joint_hessian[full_i][p_full + r_full + k];
        }
    }
    for c in 0..m {
        let mut g = 0.0;
        for row in 0..omega_rows {
            g += omega_gradient[row] * omega_jacobian[row][c];
        }
        gradient[free_len + c] = g;
        for k in 0..q {
            let mut value = 0.0;
            for row in 0..omega_rows {
                value += omega_eta_cross[row][k] * omega_jacobian[row][c];
            }
            cross[free_len + c][k] = value;
        }
        for e in 0..m {
            let mut value = 0.0;
            for row_a in 0..omega_rows {
                for row_b in 0..omega_rows {
                    value += omega_hessian[row_a][row_b]
                        * omega_jacobian[row_a][c]
                        * omega_jacobian[row_b][e];
                }
                value += omega_gradient[row_a] * omega_second[row_a][c][e];
            }
            hessian[free_len + c][free_len + e] = value;
        }
    }
    // Fixed/residual <-> Omega cross blocks are exactly zero: Omega only enters `Q_i` through the
    // eta prior, which doesn't touch fixed effects or residual parameters at all.

    let eta_eta: Vec<Vec<f64>> = (0..q)
        .map(|i| joint_hessian[p_full + r_full + i][p_full + r_full..p_full + r_full + q].to_vec())
        .collect();
    let eta_gradient = joint_gradient[p_full + r_full..p_full + r_full + q].to_vec();
    Ok(SubjectJointBlocks {
        conditional_nll,
        theta_gradient: gradient,
        eta_gradient,
        theta_hessian: hessian,
        cross,
        eta_hessian: eta_eta,
        joint_hessian,
    })
}

/// `H_i^-1` and the first derivatives of `H_i = d²Q_i/d(eta)²` with respect to every joint
/// coordinate at an arbitrary `(theta, eta)`, read from a joint jet of order ≥ 3 — the shared
/// substrate of the Laplace log-determinant's value/gradient
/// ([`subject_half_logdet_and_gradient_at`]) and its curvature ([`subject_half_logdet_jet_at`]).
///
/// Everything indexed by the two eta slots of `H_i` is held in the basis `eta = L z` where
/// `Omega = L L^T` is the identity (issue #280): `H_i` there is `W = I + L^T A L` for the
/// observation term's eta Hessian `A`, a derivative of `H_i` is `L^T (dA) L` or the whitened
/// chart derivative of `Omega^-1`, and `tr(H^-1 dH) = tr(W^-1 L^T dH L)`. Only those two slots
/// move: the coordinate a derivative is taken with respect to, `eta` included, is unchanged.
struct LogDetFirstOrder {
    /// `½ log det H_i`: `½ (log det W - log det Omega)`, from `W`'s damped-if-needed Cholesky
    /// factor.
    value: f64,
    /// `W^-1`.
    h_inverse: Vec<Vec<f64>>,
    /// `L^T (dH_i/d(theta_c)) L`, `free_len + m` matrices of `q x q` (free fixed/residual
    /// positions in `free_theta_prefix_positions` order, then free Omega coordinates from the
    /// closed form) — issue #210.
    dh_dtheta: Vec<Vec<Vec<f64>>>,
    /// `L^T (dH_i/d(eta_a)) L`, `q` matrices of `q x q`.
    dh_deta: Vec<Vec<Vec<f64>>>,
    /// The whitening `L`, for the second derivatives the jet contracts the same way.
    whitening: PriorWhitening,
    damping: f64,
}

/// Issue #210: `model` locates the eta block inside the raw joint AD tensors (`mantra-engine`'s
/// AD always differentiates every *declared* fixed/residual coordinate — held or not — so
/// `eta_pos` must stay full-indexed) and selects which raw fixed/residual positions survive into
/// `dh_dtheta`, via `free_theta_prefix_positions`, exactly like `joint_blocks_from`.
///
/// `higher` is the observation term's own jet (it carries no eta prior), so its second-order
/// eta block is `A`.
#[allow(clippy::needless_range_loop)]
fn logdet_first_order(
    model: &ExecutableModelPlan,
    higher: &HigherOrderDual,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<LogDetFirstOrder> {
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let q = model.eta_dimension();
    let m = precomputed.m;
    let eta_pos = |k: usize| p_full + r_full + k;
    let whitened = precomputed.whitening()?;
    let whitening = PriorWhitening::single(whitened.lower.clone())?;
    let matrix_of = |entry: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
        (0..q)
            .map(|k| (0..q).map(|l| entry(k, l)).collect())
            .collect()
    };
    let mut whitened_hessian =
        whitening.curvature(&matrix_of(&|k, l| higher.d2[eta_pos(k)][eta_pos(l)]));
    for (i, row) in whitened_hessian.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    let mut damping = 0.0_f64;
    let lower = mantra_model::cholesky_with_damping_floor(&whitened_hessian, &mut damping)?;
    let value: f64 = (0..q).map(|i| math::ln(lower[i][i])).sum::<f64>()
        - 0.5 * whitening.prior_log_determinant();
    let mut h_inverse = vec![vec![0.0; q]; q];
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(&lower, &basis)?;
        for (row, v) in column.into_iter().enumerate() {
            h_inverse[row][a] = v;
        }
    }
    let mut dh_dtheta = Vec::with_capacity(free_positions.len() + m);
    for &full_c in &free_positions {
        dh_dtheta.push(whitening.curvature(&matrix_of(&|k, l| {
            higher.d3[[eta_pos(k), eta_pos(l), full_c]]
        })));
    }
    for co in 0..m {
        dh_dtheta.push(whitened.derivatives.d1_omega_inv[co].clone());
    }
    let dh_deta: Vec<Vec<Vec<f64>>> = (0..q)
        .map(|a| {
            whitening.curvature(&matrix_of(&|k, l| {
                higher.d3[[eta_pos(k), eta_pos(l), eta_pos(a)]]
            }))
        })
        .collect();
    Ok(LogDetFirstOrder {
        value,
        h_inverse,
        dh_dtheta,
        dh_deta,
        whitening,
        damping,
    })
}

/// `½ tr(A B)` for `q x q` matrices.
fn half_trace_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let q = a.len();
    let mut total = 0.0;
    for k in 0..q {
        for l in 0..q {
            total += a[k][l] * b[l][k];
        }
    }
    0.5 * total
}

/// `0.5 log det H_etaeta,i(eta, theta)` and its exact gradient with respect to `theta` and `eta`
/// at an *arbitrary* `eta` (issue #21's "Laplace at the current eta" merit): the Laplace
/// log-determinant term evaluated away from the conditional mode, differentiated through the
/// third-order joint derivatives at that point and Omega^-1's chart derivatives. Returns
/// `(value, d/d(theta), d/d(eta), damping)`, `theta` in `[fixed_log; residual_log;
/// omega_log_cholesky]`; `damping` is what the Cholesky factor of `H` needed to stay positive
/// definite (`0.0` when it was), in the basis where `Omega` is the identity, which is where `H`
/// is factored (issue #280): the value is `0.5 (log det(I + L^T A L) - log det Omega)` and no
/// `Omega^-1` is formed.
pub fn subject_half_logdet_and_gradient_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<f64>, f64)> {
    // Issue #97, stage 3: promote free `omega` cell reads to fixed coordinates and fold the theta
    // gradient onto the covariance chart; the eta gradient is unchanged.
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return half_logdet_and_gradient_without_omega_reads(
            model,
            subject,
            eta,
            precomputed,
            generic_ode_solver,
        );
    };
    let (value, theta_gradient, eta_gradient, damping) =
        half_logdet_and_gradient_without_omega_reads(
            &fold.plan,
            subject,
            eta,
            precomputed,
            generic_ode_solver,
        )?;
    Ok((
        value,
        fold.fold_vector(&theta_gradient)?,
        eta_gradient,
        damping,
    ))
}

fn half_logdet_and_gradient_without_omega_reads(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<f64>, f64)> {
    let higher = conditional_nll_joint_third_order_derivatives(
        model,
        subject,
        eta,
        GradingPolicy::HessianVector,
        generic_ode_solver,
    )?;
    let first = logdet_first_order(model, &higher, precomputed)?;
    let theta_gradient: Vec<f64> = first
        .dh_dtheta
        .iter()
        .map(|dh| half_trace_product(&first.h_inverse, dh))
        .collect();
    let eta_gradient: Vec<f64> = first
        .dh_deta
        .iter()
        .map(|dh| half_trace_product(&first.h_inverse, dh))
        .collect();
    Ok((first.value, theta_gradient, eta_gradient, first.damping))
}

/// The Laplace log-determinant term `L_i = ½ log det H_etaeta,i(eta, theta)` at an *arbitrary*
/// `eta` with its exact gradient **and** its exact Hessian blocks over the joint `(theta, eta)`
/// coordinate — the curvature issue #21's simultaneous step (round 2) adds to its Laplace-merit
/// model. Partial derivatives at the carried `eta`: no implicit `eta_hat(theta)` path, unlike
/// [`subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`]'s total
/// derivative along the modes.
#[derive(Debug, Clone)]
pub struct SubjectLogDetJet {
    pub value: f64,
    /// `dL/d(theta)`, `theta_dim`.
    pub theta_gradient: Vec<f64>,
    /// `dL/d(eta)`, `q`.
    pub eta_gradient: Vec<f64>,
    /// `d²L/d(theta)²`, `theta_dim x theta_dim`.
    pub theta_hessian: Vec<Vec<f64>>,
    /// `cross[c][a] = d²L/d(theta_c)/d(eta_a)`, `theta_dim x q`.
    pub cross: Vec<Vec<f64>>,
    /// `d²L/d(eta)²`, `q x q`.
    pub eta_hessian: Vec<Vec<f64>>,
    /// The Cholesky damping `H_etaeta,i` needed (`0.0` when positive definite).
    pub damping: f64,
}

/// Computes [`SubjectLogDetJet`] at `eta` from one Hessian-graded fourth-order joint pass
/// (`GradingPolicy::Hessian`, the same jet the dense RTR closure consumes). With
/// `X_x = H^-1 dH/dx`,
///
/// `d²L/dx dy = ½ [ tr(H^-1 d²H/dx dy) − tr(X_x X_y) ]`,
///
/// where `d²H/dx dy` is `d4[[eta_k, eta_l, x, y]]` for fixed/residual/eta coordinates,
/// `d²Omega^-1/d(omega_a) d(omega_b)` for two Omega-chart coordinates, and exactly zero for every
/// Omega × (fixed, residual, eta) pair (Omega only enters `H` through the constant `Omega^-1`).
pub fn subject_half_logdet_jet_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectLogDetJet> {
    // Issue #97, stage 3: see `subject_half_logdet_and_gradient_at`. The theta-theta block also
    // gains the cell functions' own curvature, weighted by the promoted-cell gradient.
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return half_logdet_jet_without_omega_reads(
            model,
            subject,
            eta,
            precomputed,
            generic_ode_solver,
        );
    };
    let inner = half_logdet_jet_without_omega_reads(
        &fold.plan,
        subject,
        eta,
        precomputed,
        generic_ode_solver,
    )?;
    Ok(SubjectLogDetJet {
        value: inner.value,
        theta_hessian: fold.fold_hessian(&inner.theta_gradient, &inner.theta_hessian)?,
        theta_gradient: fold.fold_vector(&inner.theta_gradient)?,
        cross: fold.fold_leading_axis(&inner.cross)?,
        eta_gradient: inner.eta_gradient,
        eta_hessian: inner.eta_hessian,
        damping: inner.damping,
    })
}

#[allow(clippy::needless_range_loop)]
fn half_logdet_jet_without_omega_reads(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectLogDetJet> {
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let q = eta.len();
    let m = precomputed.m;
    let theta_dim = free_len + m;
    let eta_pos = |k: usize| p_full + r_full + k;
    let is_omega = |c: usize| c >= free_len;
    let higher = conditional_nll_joint_higher_order_derivatives(
        model,
        subject,
        eta,
        GradingPolicy::Hessian,
        generic_ode_solver,
    )?;
    let first = logdet_first_order(model, &higher, precomputed)?;
    let h_inverse = &first.h_inverse;
    let multiply = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<Vec<f64>> {
        (0..q)
            .map(|k| {
                (0..q)
                    .map(|l| (0..q).map(|mm| a[k][mm] * b[mm][l]).sum())
                    .collect()
            })
            .collect()
    };
    // X_c = H^-1 dH/d(theta_c), Y_a = H^-1 dH/d(eta_a).
    let x: Vec<Vec<Vec<f64>>> = first
        .dh_dtheta
        .iter()
        .map(|dh| multiply(h_inverse, dh))
        .collect();
    let y: Vec<Vec<Vec<f64>>> = first
        .dh_deta
        .iter()
        .map(|dh| multiply(h_inverse, dh))
        .collect();
    let theta_gradient: Vec<f64> = first
        .dh_dtheta
        .iter()
        .map(|dh| half_trace_product(h_inverse, dh))
        .collect();
    let eta_gradient: Vec<f64> = first
        .dh_deta
        .iter()
        .map(|dh| half_trace_product(h_inverse, dh))
        .collect();
    // ½ tr(H^-1 D) for a second-derivative matrix D given entrywise in the eta basis, taken as
    // ½ tr(W^-1 L^T D L).
    let half_trace_with = |entry: &dyn Fn(usize, usize) -> f64| -> f64 {
        let matrix: Vec<Vec<f64>> = (0..q)
            .map(|k| (0..q).map(|l| entry(k, l)).collect())
            .collect();
        half_trace_product(h_inverse, &first.whitening.curvature(&matrix))
    };
    let whitened_omega = &precomputed.whitening()?.derivatives;

    let mut theta_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..=a {
            let direct = if !is_omega(a) && !is_omega(b) {
                half_trace_with(&|k, l| {
                    higher.d4[[eta_pos(k), eta_pos(l), free_positions[a], free_positions[b]]]
                })
            } else if is_omega(a) && is_omega(b) {
                let (co_a, co_b) = (a - free_len, b - free_len);
                half_trace_product(h_inverse, &whitened_omega.d2_omega_inv()[co_a][co_b])
            } else {
                0.0
            };
            let value = direct - half_trace_product(&x[a], &x[b]);
            theta_hessian[a][b] = value;
            theta_hessian[b][a] = value;
        }
    }
    let mut cross = vec![vec![0.0; q]; theta_dim];
    for c in 0..theta_dim {
        for a in 0..q {
            let direct = if !is_omega(c) {
                half_trace_with(&|k, l| {
                    higher.d4[[eta_pos(k), eta_pos(l), free_positions[c], eta_pos(a)]]
                })
            } else {
                0.0
            };
            cross[c][a] = direct - half_trace_product(&x[c], &y[a]);
        }
    }
    let mut eta_hessian_out = vec![vec![0.0; q]; q];
    for a in 0..q {
        for b in 0..=a {
            let direct = half_trace_with(&|k, l| {
                higher.d4[[eta_pos(k), eta_pos(l), eta_pos(a), eta_pos(b)]]
            });
            let value = direct - half_trace_product(&y[a], &y[b]);
            eta_hessian_out[a][b] = value;
            eta_hessian_out[b][a] = value;
        }
    }
    Ok(SubjectLogDetJet {
        value: first.value,
        theta_gradient,
        eta_gradient,
        theta_hessian,
        cross,
        eta_hessian: eta_hessian_out,
        damping: first.damping,
    })
}

/// [`SubjectJointBlocks`] at a carried latent vector `w`, in the basis `eta = B(c) w` that moves
/// with Omega's chart (issues #278 and #282): the joint objective is
/// `J(theta, c, w) = f(theta, B(c) w) + 0.5 w'w` for the observation term `f`, `eta_gradient`,
/// `cross` and `eta_hessian` are with respect to `w`, and an Omega row is the observation term's
/// own derivative through `B(c) w`. `theta` is `[fixed_log; residual_log; omega_log_cholesky]`.
///
/// [`subject_whitened_joint_blocks_at`] differentiates the same objective with the factor held
/// where it is and `eta` the other variable. Its partial derivatives in the Omega coordinates are
/// then of order the inverse of a collapsing pivot and its second ones of order the inverse
/// square, which only cancel when the random effects are eliminated; a joint step is solved from
/// the blocks as they are. Here every block is of the order of entries of `B`, entries of `w` and
/// the observation term's derivatives, at any pivot, and a point with `w` at its stationary value
/// stays there to first order when a pivot moves.
///
/// `conditional_nll` is `f + 0.5 w'w`: without the prior's normalizing term
/// `0.5 ln|Omega(c)| + 0.5 q ln 2 pi` ([`OmegaPrecomputedDerivatives::half_prior_log_determinant`]),
/// which the Laplace expression does not have (`0.5 ln|A + Omega^-1| + 0.5 ln|Omega|` is
/// `0.5 ln|I + B^T A B|`, [`subject_moving_half_logdet_and_gradient_at`]). `joint_hessian` is over
/// `[fixed; residual; c; w]`.
pub fn subject_moving_joint_blocks_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    w: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectJointBlocks> {
    let basis = precomputed.moving_basis()?;
    let eta = basis.eta(w);
    let blocks_of = |plan: &ExecutableModelPlan| -> Result<SubjectJointBlocks> {
        moving_joint_blocks_from(
            plan,
            basis,
            w,
            mantra_engine::observation_nll_joint_gradient_hessian(
                plan,
                subject,
                &eta,
                generic_ode_solver,
            )?,
        )
    };
    // Issue #97, stage 3: a free `omega` cell read is a fixed coordinate of the plan the
    // derivative is taken on, folded onto the covariance chart.
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return blocks_of(model);
    };
    let inner = blocks_of(&fold.plan)?;
    Ok(SubjectJointBlocks {
        conditional_nll: inner.conditional_nll,
        theta_hessian: fold.fold_hessian(&inner.theta_gradient, &inner.theta_hessian)?,
        theta_gradient: fold.fold_vector(&inner.theta_gradient)?,
        cross: fold.fold_leading_axis(&inner.cross)?,
        eta_gradient: inner.eta_gradient,
        eta_hessian: inner.eta_hessian,
        joint_hessian: inner.joint_hessian,
    })
}

/// The first order of [`SubjectJointBlocks`] in the moving basis: the joint objective
/// `J(theta, c, w) = f(theta, B(c) w) + 0.5 w'w` and its gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct SubjectJointGradient {
    /// `f + 0.5 w'w`, without the prior's normalizing term (as
    /// [`SubjectJointBlocks::conditional_nll`]).
    pub conditional_nll: f64,
    /// Over the free fixed, free residual and Omega chart coordinates: the closures' theta order,
    /// [`SubjectJointBlocks::theta_gradient`]'s.
    pub theta_gradient: Vec<f64>,
    /// Over `w`: `B^T df/d(eta) + w`.
    pub latent_gradient: Vec<f64>,
}

/// [`subject_moving_joint_blocks_at`]'s value and gradient from one first-order engine pass
/// (issue #304): a posterior sampler moves the non-centred state `(theta, c, w)` along this
/// gradient at every leapfrog step and never reads a second derivative. The basis is given, not
/// the chart's precomputed derivatives, since nothing here reads Omega's Jacobian.
///
/// A plan that reads a free `omega` cell is refused by the engine pass (no fold is taken here),
/// and a FREM plan by name: its covariate term is not part of this objective.
pub fn subject_moving_joint_gradient_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    w: &[f64],
    basis: &MovingBasis,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectJointGradient> {
    let held = MovingGradientSeat::new(model, subject, w, basis)?;
    let (value, gradient) = mantra_engine::observation_nll_joint_gradient(
        held.plan(model),
        subject,
        &held.eta,
        generic_ode_solver,
    )?;
    held.compose(model, w, basis, value, &gradient)
}

/// What one subject keeps between calls of [`subject_moving_joint_gradient_in_program`]: its
/// kernel program (`mantra_engine::kernel_program`, issue #425), made at the first call.
///
/// A subject's program holds its lowered columns and record rows, which are read from the
/// plan's structure and the subject's records and from no parameter value, so one serves every
/// point of a plan whose structure does not change: a sampler's states. It is not carried to
/// another plan structure or another subject.
#[derive(Debug, Clone, Default)]
pub struct SubjectGradientProgram(Option<Option<mantra_engine::kernel_program::SubjectProgram>>);

impl SubjectGradientProgram {
    /// Whether the subject's passes run in a program; `None` before the first call.
    pub fn in_program(&self) -> Option<bool> {
        self.0.as_ref().map(Option::is_some)
    }
}

/// [`subject_moving_joint_gradient_at`], bit for bit and error for error, with the engine pass
/// run through the subject's kernel program where the plan and the subject have one. `held` is
/// this subject's, under this plan's structure, from one call to the next.
pub fn subject_moving_joint_gradient_in_program(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    w: &[f64],
    basis: &MovingBasis,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
    held: &mut SubjectGradientProgram,
) -> Result<SubjectJointGradient> {
    use mantra_engine::kernel_program::FirstOrderProgram;
    let seat = MovingGradientSeat::new(model, subject, w, basis)?;
    let plan = seat.plan(model);
    let program = FirstOrderProgram::new(plan, seat.eta.len(), generic_ode_solver).ok();
    let subject_program = program.as_ref().and_then(|program| {
        held.0
            .get_or_insert_with(|| program.subject(subject).ok())
            .as_mut()
            .map(|subject_program| (program, subject_program))
    });
    let (value, gradient) = match subject_program {
        Some((program, subject_program)) => {
            program
                .observation_nll_joint_gradient(subject_program, subject, &seat.eta)
                .result?
        }
        None => mantra_engine::observation_nll_joint_gradient(
            plan,
            subject,
            &seat.eta,
            generic_ode_solver,
        )?,
    };
    seat.compose(model, w, basis, value, &gradient)
}

/// [`subject_moving_joint_gradient_at`] for every subject of `subjects` at its own latent vector
/// (`ws[i]` for `subjects[i]`), bit for bit, the engine passes that can share a lane pass of
/// `lanes` lanes run in one (issue #362, `mantra_engine::lane_passes::observation_nll_joint_gradients`),
/// with how many engine passes were offered to lanes and how many a lane pass computed. A
/// posterior sampler's leapfrog step asks for this.
///
/// Each subject's result is the per-subject function's, its error included: the binding of its
/// covariates and its refusals come before its engine pass, which comes before the composition,
/// as there. A lane pass reads the lowered columns of `subjects`, so it is used only inside a
/// region over them (`mantra_engine::prepared::region`); elsewhere every pass is per subject.
pub fn subjects_moving_joint_gradients_at(
    model: &ExecutableModelPlan,
    subjects: &[SubjectEvents],
    ws: &[&[f64]],
    basis: &MovingBasis,
    lanes: usize,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> (Vec<Result<SubjectJointGradient>>, usize, usize) {
    let indices: Vec<usize> = (0..subjects.len()).collect();
    let held = mantra_exec::map(mantra_exec::Axis::Subject, &indices, |&i| {
        MovingGradientSeat::new(model, &subjects[i], ws[i], basis)
    });
    let reached: Vec<(usize, &MovingGradientSeat)> = held
        .iter()
        .enumerate()
        .filter_map(|(i, held)| Some((i, held.as_ref().ok()?)))
        .collect();
    let passes: Vec<mantra_engine::lane_passes::SubjectPass<'_>> = reached
        .iter()
        .map(|&(i, held)| mantra_engine::lane_passes::SubjectPass {
            model: held.plan(model),
            subject: &subjects[i],
            eta: &held.eta,
        })
        .collect();
    let batch = mantra_engine::lane_passes::observation_nll_joint_gradients(
        subjects,
        &passes,
        lanes,
        generic_ode_solver,
    );
    let (offered, in_lanes) = (passes.len(), batch.in_lanes);
    let observed: Vec<(usize, &MovingGradientSeat, Result<(f64, Vec<f64>)>)> = reached
        .into_iter()
        .zip(batch.results)
        .map(|((i, held), result)| (i, held, result))
        .collect();
    let composed = mantra_exec::map(
        mantra_exec::Axis::Subject,
        &observed,
        |(i, held, result)| match result {
            Ok((value, gradient)) => held.compose(model, ws[*i], basis, *value, gradient),
            Err(error) => Err(error.clone()),
        },
    );
    let mut composed = composed.into_iter();
    let results = held
        .into_iter()
        .map(|held| match held {
            Ok(_) => composed.next().expect("one composition per pass"),
            Err(error) => Err(error),
        })
        .collect();
    (results, offered, in_lanes)
}

/// What [`subject_moving_joint_gradient_at`] holds before its engine pass: the subject's plan with
/// its covariates bound (`None` where the plan reads none) and `eta = B(c) w`.
struct MovingGradientSeat {
    bound: Option<ExecutableModelPlan>,
    eta: Vec<f64>,
}

impl MovingGradientSeat {
    /// The seat of `subject` at `w`, or the refusal the per-subject function makes before its
    /// engine pass.
    fn new(
        model: &ExecutableModelPlan,
        subject: &SubjectEvents,
        w: &[f64],
        basis: &MovingBasis,
    ) -> Result<Self> {
        if model.frem().is_some() {
            return Err(MantraError::Validation(
                "the moving-basis joint gradient has no FREM covariate term (issue #212); a FREM \
                 plan is refused here"
                    .into(),
            ));
        }
        // The subject's covariates are bound here, as every other reader of a subject's
        // observation term binds them (issue #341: this path did not, and a covariate model's
        // gradient failed on its first covariate leaf); a no-op, with no clone, for a plan that
        // reads none.
        let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
        Ok(Self {
            bound,
            eta: basis.eta(w),
        })
    }

    /// The plan the subject's engine pass runs on.
    fn plan<'a>(&'a self, model: &'a ExecutableModelPlan) -> &'a ExecutableModelPlan {
        self.bound.as_ref().unwrap_or(model)
    }

    /// The subject's value and gradient from its engine pass's observation term and joint
    /// gradient.
    fn compose(
        &self,
        model: &ExecutableModelPlan,
        w: &[f64],
        basis: &MovingBasis,
        value: f64,
        gradient: &[f64],
    ) -> Result<SubjectJointGradient> {
        compose_moving_gradient(self.plan(model), w, basis, value, gradient)
    }
}

/// The moving-basis joint objective's value and gradient from `model`'s observation term at
/// `eta = B(c) w`: its value and its gradient over `[fixed; residual; eta]`, whichever pass
/// computed them. `model` has the subject's covariates bound.
pub(crate) fn compose_moving_gradient(
    model: &ExecutableModelPlan,
    w: &[f64],
    basis: &MovingBasis,
    value: f64,
    gradient: &[f64],
) -> Result<SubjectJointGradient> {
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let composed = basis.compose_gradient(theta_count, w, gradient)?;
    let layout = JetLayout::moving_basis(model, basis.coordinates());
    Ok(SubjectJointGradient {
        conditional_nll: value + 0.5 * w.iter().map(|v| v * v).sum::<f64>(),
        theta_gradient: layout.positions.iter().map(|&c| composed[c]).collect(),
        latent_gradient: w
            .iter()
            .enumerate()
            .map(|(j, value)| composed[layout.latent_offset + j] + value)
            .collect(),
    })
}

/// The observation term's joint derivative over `[fixed; residual; c; w]` at `eta = B(c) w`, and
/// the latent block `W = I + d2f/dw2` of the conditional objective there with its inverse.
struct MovingLogDet {
    higher: HigherOrderDual,
    layout: JetLayout,
    /// `0.5 ln|W|`, from `W`'s damped-if-needed Cholesky factor.
    value: f64,
    w_inverse: Vec<Vec<f64>>,
    damping: f64,
}

impl MovingLogDet {
    /// `higher` is the engine's joint derivative of the observation term over `[fixed; residual;
    /// eta]` at `eta = B w`, of the order and grading `policy` names.
    #[allow(clippy::needless_range_loop)]
    fn new(
        model: &ExecutableModelPlan,
        basis: &MovingBasis,
        w: &[f64],
        higher: &HigherOrderDual,
        policy: GradingPolicy,
    ) -> Result<Self> {
        let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
        let higher = basis.compose(higher, theta_count, w, policy, None)?;
        let layout = JetLayout::moving_basis(model, basis.coordinates());
        let k = w.len();
        let at = |j: usize| layout.latent_offset + j;
        let mut block = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..k {
                block[i][j] = higher.d2[at(i)][at(j)];
            }
            block[i][i] += 1.0;
        }
        let mut damping = 0.0_f64;
        let lower = mantra_model::cholesky_with_damping_floor(&block, &mut damping)?;
        let value: f64 = (0..k).map(|i| math::ln(lower[i][i])).sum();
        let mut w_inverse = vec![vec![0.0; k]; k];
        for a in 0..k {
            let mut unit = vec![0.0; k];
            unit[a] = 1.0;
            for (row, v) in solve_cholesky(&lower, &unit)?.into_iter().enumerate() {
                w_inverse[row][a] = v;
            }
        }
        Ok(Self {
            higher,
            layout,
            value,
            w_inverse,
            damping,
        })
    }

    fn latent(&self) -> usize {
        self.w_inverse.len()
    }

    /// The positions in the derivative of every coordinate the log-determinant is differentiated
    /// in: the closure's theta coordinates, then the latent ones.
    fn coordinates(&self) -> Vec<usize> {
        self.layout
            .positions
            .iter()
            .copied()
            .chain((0..self.latent()).map(|j| self.layout.latent_offset + j))
            .collect()
    }

    /// `dW/dx` for the coordinate at `position`.
    fn block_derivative(&self, position: usize) -> Vec<Vec<f64>> {
        let k = self.latent();
        let at = |j: usize| self.layout.latent_offset + j;
        (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| self.higher.d3[[at(i), at(j), position]])
                    .collect()
            })
            .collect()
    }

    /// `0.5 tr(W^-1 dW/dx)` over [`Self::coordinates`].
    fn gradient(&self) -> Vec<f64> {
        self.coordinates()
            .into_iter()
            .map(|position| half_trace_product(&self.w_inverse, &self.block_derivative(position)))
            .collect()
    }
}

/// `0.5 ln|I + B^T A B|` at a carried latent vector `w`, for the observation term's eta Hessian
/// `A` at `eta = B(c) w`, with its exact gradient with respect to `theta` and to `w` (issue
/// #282): the Laplace term of [`subject_moving_joint_blocks_at`]'s objective, differentiated in
/// the same coordinates. It is [`subject_half_logdet_and_gradient_at`]'s value plus
/// `0.5 ln|Omega|`, and an Omega coordinate is one more coordinate of the observation term's
/// third-order derivative through `B(c) w`: there is no chart derivative of `Omega^-1` in it.
///
/// Returns `(value, d/d(theta), d/d(w), damping)`; `damping` is what the Cholesky factor of the
/// latent block needed to stay positive definite (`0.0` when it was).
pub fn subject_moving_half_logdet_and_gradient_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    w: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<f64>, f64)> {
    let basis = precomputed.moving_basis()?;
    let eta = basis.eta(w);
    let of = |plan: &ExecutableModelPlan| -> Result<(f64, Vec<f64>, Vec<f64>, f64)> {
        let higher = conditional_nll_joint_third_order_derivatives(
            plan,
            subject,
            &eta,
            GradingPolicy::Gradient,
            generic_ode_solver,
        )?;
        let logdet = MovingLogDet::new(plan, basis, w, &higher, GradingPolicy::Gradient)?;
        let mut gradient = logdet.gradient();
        let latent_gradient = gradient.split_off(logdet.layout.positions.len());
        Ok((logdet.value, gradient, latent_gradient, logdet.damping))
    };
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return of(model);
    };
    let (value, theta_gradient, latent_gradient, damping) = of(&fold.plan)?;
    Ok((
        value,
        fold.fold_vector(&theta_gradient)?,
        latent_gradient,
        damping,
    ))
}

/// [`subject_moving_half_logdet_and_gradient_at`] with the exact Hessian blocks of the term over
/// `(theta, w)` as well, from one Hessian-graded fourth-order pass (issue #282): with
/// `X_x = W^-1 dW/dx`,
///
/// `d2/dx dy = 0.5 [ tr(W^-1 d2W/dx dy) - tr(X_x X_y) ]`
///
/// for any two of the coordinates, an Omega one included. The `eta_*` fields of the result are
/// with respect to `w`.
#[allow(clippy::needless_range_loop)]
pub fn subject_moving_half_logdet_jet_at(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    w: &[f64],
    precomputed: &OmegaPrecomputedDerivatives,
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<SubjectLogDetJet> {
    let basis = precomputed.moving_basis()?;
    let eta = basis.eta(w);
    let of = |plan: &ExecutableModelPlan| -> Result<SubjectLogDetJet> {
        let higher = conditional_nll_joint_higher_order_derivatives(
            plan,
            subject,
            &eta,
            GradingPolicy::Hessian,
            generic_ode_solver,
        )?;
        let logdet = MovingLogDet::new(plan, basis, w, &higher, GradingPolicy::Hessian)?;
        let coordinates = logdet.coordinates();
        let theta_dim = logdet.layout.positions.len();
        let k = logdet.latent();
        let at = |j: usize| logdet.layout.latent_offset + j;
        let gradient = logdet.gradient();
        // X_x = W^-1 dW/dx.
        let x: Vec<Vec<Vec<f64>>> = coordinates
            .iter()
            .map(|&position| {
                let derivative = logdet.block_derivative(position);
                (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| {
                                (0..k)
                                    .map(|l| logdet.w_inverse[i][l] * derivative[l][j])
                                    .sum()
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let n = coordinates.len();
        let mut hessian = vec![vec![0.0; n]; n];
        for a in 0..n {
            for b in 0..=a {
                let second: Vec<Vec<f64>> = (0..k)
                    .map(|i| {
                        (0..k)
                            .map(|j| {
                                logdet.higher.d4[[at(i), at(j), coordinates[a], coordinates[b]]]
                            })
                            .collect()
                    })
                    .collect();
                let value = half_trace_product(&logdet.w_inverse, &second)
                    - half_trace_product(&x[a], &x[b]);
                hessian[a][b] = value;
                hessian[b][a] = value;
            }
        }
        Ok(SubjectLogDetJet {
            value: logdet.value,
            theta_gradient: gradient[..theta_dim].to_vec(),
            eta_gradient: gradient[theta_dim..].to_vec(),
            theta_hessian: (0..theta_dim)
                .map(|a| hessian[a][..theta_dim].to_vec())
                .collect(),
            cross: (0..theta_dim)
                .map(|a| hessian[a][theta_dim..].to_vec())
                .collect(),
            eta_hessian: (theta_dim..n)
                .map(|a| hessian[a][theta_dim..].to_vec())
                .collect(),
            damping: logdet.damping,
        })
    };
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return of(model);
    };
    let inner = of(&fold.plan)?;
    Ok(SubjectLogDetJet {
        value: inner.value,
        theta_hessian: fold.fold_hessian(&inner.theta_gradient, &inner.theta_hessian)?,
        theta_gradient: fold.fold_vector(&inner.theta_gradient)?,
        cross: fold.fold_leading_axis(&inner.cross)?,
        eta_gradient: inner.eta_gradient,
        eta_hessian: inner.eta_hessian,
        damping: inner.damping,
    })
}

/// Same as [`subject_implicit_function_theorem_closure_with_precomputed`], but warm-starts (and,
/// on an exact-coordinate re-solve, effectively no-ops the Newton search) the subject's
/// conditional-mode search from `cache`'s last accepted `eta_hat` for this subject, instead of
/// this closure re-solving the mode cold. `cache` is read-only here; callers own updating it.
pub fn subject_implicit_function_theorem_closure_with_precomputed_cached(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    conditional_closure_in(model, subject, policy, precomputed, cache, false, None)
        .map(|(closure, _)| closure)
}

/// The subject's conditional mode and its sensitivity `d eta_hat / d theta`, eliminated in the
/// basis that moves with Omega's chart (issue #278), for a reader that needs the mode and how it
/// moves and nothing of the Laplace term (the first-order conditional law, issue #222).
pub(crate) fn subject_mode_and_sensitivity_moving(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    conditional_closure_in(model, subject, policy, precomputed, None, true, None)
        .map(|(closure, _)| closure)
}

/// [`subject_implicit_function_theorem_closure_with_precomputed_cached`], with the random effects
/// eliminated in the plan's factor (`eta = L z`, issue #280: what that function returns, and what
/// the adaptive Gauss-Hermite closure builds its grid on) or, with `moving`, in the basis that
/// moves with Omega's chart (issue #278, `moving_basis`: what the Laplace closure builds on).
///
/// In the moving basis `whitened` holds the mode `w`, its sensitivity and the factor of
/// `I + B^T A B` there, and `gradient` and `hessian` are those of the profiled `f + 0.5 w'w`: the
/// conditional objective without the prior's normalizing term `0.5 ln|Omega|`, which the Laplace
/// term does not have (`moving_joint_blocks_from`). `eta_hat` and `eta_theta_sensitivity` are the
/// same in either.
///
/// With `joint` and a factored joint pass in the policy (issue #434), the second-order part of
/// the observation term at the mode is read from the joint pass of that order and grading,
/// taken there instead of a second-order pass of its own and returned beside the closure for
/// the caller that would take it next: the factored pass's derivatives are the direct pass's to
/// rounding, its value the direct pass's bits.
#[allow(clippy::needless_range_loop)]
fn conditional_closure_in(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    moving: bool,
    joint: Option<(u8, GradingPolicy)>,
) -> Result<(
    SubjectImplicitFunctionTheoremClosure,
    Option<HigherOrderDual>,
)> {
    // Issue #97, stage 3: the conditional-nll-only closure is not folded; the Laplace closures
    // that build on it hand it a plan whose omega reads are already fixed coordinates.
    reject_omega_cell_reads(
        model,
        "subject_implicit_function_theorem_closure_with_precomputed_cached",
    )?;
    // Bind this subject's declared covariate and categorical covariate values, if the model reads
    // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
    // same `model` reference) for every model that reads neither. `precomputed` (Omega
    // derivatives) is unaffected by binding, so doing so here is safe regardless of how it was
    // built.
    let bound;
    let model =
        if let Some(plan) = mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            bound = plan;
            &bound
        } else {
            model
        };
    // Issue #256: inside `rtr`'s verified-mode scope the mode is already converged for this model, so re-running the search would
    // spend a second-order solve to find that out. A `population_mixture` plan's per-class models never take this path.
    let verified = cache
        .filter(|_| model.population_mixture.is_none())
        .and_then(|c| c.verified_mode(&subject.subject));
    // The mode with its coordinates in the basis where Omega is the identity, as the search
    // left them (issue #278).
    let (eta_hat, z_hat, converged) = match verified {
        Some(eta) => (
            eta.to_vec(),
            cache
                .and_then(|c| c.verified_mode_whitened(&subject.subject))
                .map(<[f64]>::to_vec),
            true,
        ),
        None => {
            let seed = cache.and_then(|c| c.seed_for(&subject.subject));
            // Issue #434: a search from a mode its own search converged at under these
            // parameter values stops at its first test; that test is read from what the earlier
            // search read there, and the search runs only where it fails.
            let answered = seed.zip(cache).and_then(|(seed, c)| {
                c.mode_gradient_for(&subject.subject)
                    .and_then(|at| mantra_engine::warm_start_converged(model, policy, seed, at))
            });
            match answered {
                Some((eta, z)) => (eta, z, true),
                None => {
                    let evaluation = evaluate_subject_seeded(model, subject, policy, seed)?;
                    (
                        evaluation.eta,
                        evaluation.eta_whitened,
                        evaluation.converged,
                    )
                }
            }
        }
    };
    let q = eta_hat.len();

    // One second-order pass of the observation term at the mode. The prior is added to it in
    // the basis where `Omega` is the identity, which is where this closure eliminates eta (issue
    // #280): the eta-basis blocks hold `Omega^-1` and its derivatives, and solving against them
    // loses the result as `Omega` goes singular.
    let (observation, higher) = match joint.filter(|_| !policy.execution.joint_pass.is_direct()) {
        Some((max_order, grading)) => {
            let higher = mantra_engine::conditional_nll_joint_derivatives_realized(
                model,
                subject,
                &eta_hat,
                max_order,
                grading,
                policy.generic_ode_solver,
                policy.execution.joint_pass,
            )?;
            (second_order_part(&higher), Some(higher))
        }
        None => (
            mantra_engine::observation_nll_joint_gradient_hessian(
                model,
                subject,
                &eta_hat,
                policy.generic_ode_solver,
            )?,
            None,
        ),
    };
    if model.frem().is_some() && !moving {
        return Err(MantraError::Unsupported(
            "a FREM plan's covariate term is differentiated in the moving basis only; the \
             closure that holds the factor does not support FREM (issue #212)"
                .into(),
        ));
    }
    let whitening = precomputed.whitening()?;
    let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta_hat, z_hat.as_deref())?;
    let basis = if moving {
        Some(precomputed.moving_basis()?)
    } else {
        None
    };
    let (z, blocks) = match basis {
        Some(basis) => {
            let w = basis.latent_mode(&z)?;
            let blocks = moving_joint_blocks_from(model, basis, &w, observation)?;
            (w, blocks)
        }
        None => {
            let blocks = whitened_joint_blocks_from(model, &z, whitening, observation)?;
            (z, blocks)
        }
    };
    let latent = z.len();
    let (gradient, hessian, cross, whitened_eta_eta) = (
        blocks.theta_gradient.clone(),
        &blocks.theta_hessian,
        &blocks.cross,
        &blocks.eta_hessian,
    );
    let theta_dim = gradient.len();
    // One-shot damping (issue #143): this Cholesky runs once per closure evaluation at an
    // already-fixed `eta_hat`, not across iterations of a search, so there is no persistent
    // damping state to carry forward the way `damped_newton_direction` does — start at 0.0 every
    // call and let `cholesky_with_damping_floor` fall back only if the exact block (which is
    // mathematically guaranteed PD at a genuine conditional-mode minimum) loses that property to
    // floating-point error.
    let mut eta_hessian_damping = 0.0_f64;
    let whitened_lower =
        mantra_model::cholesky_with_damping_floor(whitened_eta_eta, &mut eta_hessian_damping)?;
    let mut whitened_sensitivity = vec![vec![0.0; theta_dim]; latent];
    let mut eta_theta_sensitivity = vec![vec![0.0; theta_dim]; q];
    for c in 0..theta_dim {
        let solved: Vec<f64> = solve_cholesky(&whitened_lower, &cross[c])?
            .into_iter()
            .map(|value| -value)
            .collect();
        if basis.is_none() {
            let in_eta_basis = crate::whitened_eta::unwhiten_vector(&whitening.lower, &solved);
            for k in 0..q {
                eta_theta_sensitivity[k][c] = in_eta_basis[k];
            }
        }
        for k in 0..latent {
            whitened_sensitivity[k][c] = solved[k];
        }
    }
    if let Some(basis) = basis {
        // `eta_hat = B(c) w(theta)`: an Omega coordinate moves the mode through `B` as well.
        eta_theta_sensitivity =
            basis.eta_sensitivity(&z, &whitened_sensitivity, theta_dim - basis.coordinates());
    }

    let mut total_hessian = vec![vec![0.0; theta_dim]; theta_dim];
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            let mut value = hessian[c][e];
            for k in 0..latent {
                value += cross[c][k] * whitened_sensitivity[k][e];
            }
            total_hessian[c][e] = value;
        }
    }
    // Symmetrize: the true composite Hessian is symmetric by Clairaut's theorem, but the chain
    // rule as assembled isn't manifestly symmetric in (c, e); this guards against floating-point
    // asymmetry without changing the exact-math answer.
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[c][e] + total_hessian[e][c]);
            total_hessian[c][e] = averaged;
            total_hessian[e][c] = averaged;
        }
    }

    Ok((
        SubjectImplicitFunctionTheoremClosure {
            eta_hat,
            eta_theta_sensitivity,
            gradient,
            hessian: total_hessian,
            converged,
            eta_hessian_damping,
            whitened: WhitenedMode {
                z,
                sensitivity: whitened_sensitivity,
                h_lower: whitened_lower,
                blocks,
            },
        },
        higher,
    ))
}

/// The value, gradient and dense Hessian of a joint derivative (issue #434): the second-order
/// pass's result read from a pass of higher order, whose Hessian is whole under every grading
/// the Laplace closure takes (`Gradient`, `Hessian`).
fn second_order_part(higher: &HigherOrderDual) -> mantra_engine::lane_passes::JointGradientHessian {
    let n = higher.d1.len();
    debug_assert!(
        (0..n).all(|i| (i..n).all(|j| higher.d2.retains(i, j))),
        "the Laplace closure's joint pass keeps its Hessian whole"
    );
    let hessian = (0..n)
        .map(|i| (0..n).map(|j| higher.d2.get(i, j)).collect())
        .collect();
    (higher.value, higher.d1.clone(), hessian)
}

/// Computes `SubjectImplicitFunctionTheoremClosure` for one subject. See the module doc for the
/// exact math; in short: assembles the joint `theta-theta` Hessian and `theta-eta` cross block
/// (fixed/residual directly from `conditional_nll_joint_gradient_hessian`; Omega via the eta-prior
/// closed forms chained through `SpdPoint`'s chart Jacobian and its second-derivative extension),
/// solves the implicit function theorem against the eta-eta block (`H_i`, bit-identical to
/// `conditional_nll_gradient_hessian`'s), and applies the envelope theorem (gradient) / chain rule
/// (Hessian) to get the exact total-derivative closure.
pub fn subject_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectImplicitFunctionTheoremClosure> {
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    subject_implicit_function_theorem_closure_with_precomputed(model, subject, policy, &precomputed)
}

/// Exact `d(eta_hat)/d(theta)` for one subject (implicit function theorem), for direct validation
/// or use without also paying for the gradient/Hessian assembly.
pub fn subject_implicit_eta_theta_sensitivity(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let closure = subject_implicit_function_theorem_closure(model, subject, policy)?;
    Ok((closure.eta_hat, closure.eta_theta_sensitivity))
}

/// One subject's exact `laplace_nll = conditional_nll(eta_hat(theta)) +
/// 0.5*logdet(H_i(eta_hat(theta)))` gradient/Hessian in `theta = [fixed_log; residual_log;
/// omega_log_cholesky]` — issue #27's extension of `subject_implicit_function_theorem_closure`
/// (`conditional_nll`-only) to the full Laplace objective, adding the log-determinant term's
/// exact `theta`-sensitivity.
///
/// `d(logdet H_i)/d(theta_c) = tr(H_i^-1 * dH_i/d(theta_c))`, where `dH_i/d(theta_c) =
/// partial(H_i)/partial(theta_c) + sum_k partial(H_i)/partial(eta_k) * d(eta_hat_k)/d(theta_c)`.
/// Both partial derivatives are third-order derivatives of the per-subject conditional objective
/// `Q_i` for `theta_c` in `[fixed_log; residual_log]`
/// (`conditional_nll_joint_higher_order_derivatives`'s third-order tensor), and a closed-form
/// `Omega^-1` matrix-calculus derivative (`omega_inverse_natural_derivatives`, chained through
/// `SpdPoint`'s chart Jacobian) for `theta_c` in `omega_log_cholesky` — the eta-prior term never
/// depends on fixed/residual parameters (so its contribution to those legs is exactly zero), and
/// the data term never depends on Omega (so its contribution to the Omega leg is exactly zero).
///
/// The curvature needs `d²(eta_hat)/d(theta_a)/d(theta_b)` (not needed by
/// `subject_implicit_function_theorem_closure`, which only needs the first-order sensitivity via
/// the envelope theorem), obtained by differentiating the implicit-function-theorem identity once
/// more — this needs only third-order `Q_i` pieces (or the closed-form Omega pieces) for every
/// `theta`-pair, reusing the *same* Cholesky factorization of `H_i`.
///
/// The curvature's *direct* (non-implicit) second `theta`-derivative of `H_i` is a genuine
/// fourth-order `Q_i` derivative when both directions are `[fixed_log; residual_log]`
/// (`conditional_nll_joint_higher_order_derivatives`'s fourth-order tensor), a closed-form second
/// `Omega^-1` matrix-calculus derivative when both directions are Omega
/// (`omega_inverse_natural_second_derivatives`, chained through `SpdPoint`'s *second*-order chart
/// derivative), and exactly zero when the two directions are of different kinds (a fixed/residual
/// direction and an Omega direction) — the data term never depends on Omega and the eta-prior term
/// never depends on fixed/residual parameters, so any derivative mixing the two kinds vanishes.
pub struct SubjectLaplaceImplicitFunctionTheoremClosure {
    pub eta_hat: Vec<f64>,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    /// `d(eta_hat)/d(theta)`, `q x theta_dim` (`[fixed_log; residual_log; omega_log_cholesky]`
    /// order), carried through from the inner `SubjectImplicitFunctionTheoremClosure` for issue
    /// #138's IFT predictor-corrector warm start. Internal-only (this struct has no
    /// `Serialize`/`JsonSchema` derive): never surfaced in a run bundle or report schema.
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    /// Carried through from the inner `SubjectImplicitFunctionTheoremClosure`; see its own doc
    /// (issue #154).
    pub converged: bool,
    /// Carried through from the inner `SubjectImplicitFunctionTheoremClosure`; see its own doc
    /// (issue #143).
    pub eta_hessian_damping: f64,
}

/// Exact subject-level gradient-only adjoint result. `stop_gradient` holds the mode fixed during
/// outer differentiation; `ebe_sensitivity_correction` is the omitted term, so their elementwise
/// sum is `gradient`. The STOP quantity is exposed for diagnostics only and is not an estimator
/// backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectLaplaceAdjointGradient {
    pub subject: SubjectId,
    pub eta_hat: Vec<f64>,
    pub gradient: Vec<f64>,
    pub stop_gradient: Vec<f64>,
    pub ebe_sensitivity_correction: Vec<f64>,
    pub adjoint: Vec<f64>,
    pub adjoint_solve_relative_residual: f64,
    /// `evaluate_subject_seeded`'s own convergence flag for `eta_hat`'s conditional-mode search;
    /// see [`SubjectImplicitFunctionTheoremClosure::converged`]'s doc (issue #154).
    pub converged: bool,
    /// See [`SubjectImplicitFunctionTheoremClosure::eta_hessian_damping`]'s doc (issue #143) —
    /// this is the analogous damping applied to this backend's own joint `eta`-`eta` block `h`.
    pub eta_hessian_damping: f64,
}

/// Population aggregation of exact subject adjoint gradients, retaining the diagnostic STOP
/// decomposition and the largest subject linear-solve residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationLaplaceAdjointGradient {
    pub total_subjects: usize,
    pub evaluated_subjects: usize,
    /// Subjects whose adjoint gradient evaluation returned a hard error. Distinct from
    /// [`Self::unconverged_subjects`]: this is failure accounting only, unrelated to a soft
    /// non-convergence in an otherwise-successful evaluation (issue #154).
    pub failed_subjects: Vec<SubjectId>,
    pub gradient: PopulationGradientDecomposition,
    pub stop_values: Vec<f64>,
    pub ebe_sensitivity_correction: Vec<f64>,
    pub max_adjoint_solve_relative_residual: f64,
    /// Subjects whose conditional-mode search did not converge (`!subjects[i].converged`) even
    /// though the evaluation itself succeeded — the envelope/implicit-function-theorem assumption
    /// this gradient relies on may not exactly hold for these subjects (issue #154).
    pub unconverged_subjects: Vec<SubjectId>,
    /// Subjects whose joint `eta`-`eta` Hessian block `h` needed damping to stay positive
    /// definite (`subjects[i].eta_hessian_damping > 0.0`); orthogonal to
    /// [`Self::unconverged_subjects`] (issue #143).
    pub damped_subjects: Vec<SubjectId>,
    pub subjects: Vec<SubjectLaplaceAdjointGradient>,
}

pub fn subject_laplace_implicit_adjoint_gradient_with_precomputed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<SubjectLaplaceAdjointGradient> {
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached(
        model,
        subject,
        policy,
        precomputed,
        None,
    )
}

/// Same as [`subject_laplace_implicit_adjoint_gradient_with_precomputed`], but warm-starts the
/// subject's conditional-mode search from `cache`. See
/// [`subject_implicit_function_theorem_closure_with_precomputed_cached`].
pub fn subject_laplace_implicit_adjoint_gradient_with_precomputed_cached(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
) -> Result<SubjectLaplaceAdjointGradient> {
    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached_shared(
        model,
        subject,
        policy,
        precomputed,
        cache,
        None,
    )
}

/// [`subject_laplace_implicit_adjoint_gradient_with_precomputed_cached`] taking its third-order
/// jet from `jets` when the Hessian-vector operator built at the same point already solved it
/// (issue #254; see [`ThirdOrderJetMemo`] for the scope contract). `None` is exactly the unshared
/// call.
pub(crate) fn subject_laplace_implicit_adjoint_gradient_with_precomputed_cached_shared(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    jets: Option<&ThirdOrderJetMemo>,
) -> Result<SubjectLaplaceAdjointGradient> {
    subject_adjoint_gradient_graded(
        model,
        subject,
        policy,
        precomputed,
        cache,
        jets,
        // With no random effect the gradient reads first derivatives alone, and a theta-by-theta
        // block per scalar took gigabytes at 84 parameters (issue #476). A jet shared through
        // `jets` keeps the block: the Hessian-vector operator reads it.
        if model.eta_dimension() == 0 && jets.is_none() && policy.execution.joint_pass.is_direct() {
            GradingPolicy::ThetaLinear
        } else {
            GradingPolicy::Gradient
        },
    )
}

/// The subject's implicit-adjoint gradient with its third-order jet under `grading`: `Gradient`
/// (the forward-jet realization) or `ThetaLinear` (issue #103's network forward realization,
/// which drops the theta-by-theta block no output reads).
fn subject_adjoint_gradient_graded(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    jets: Option<&ThirdOrderJetMemo>,
    grading: GradingPolicy,
) -> Result<SubjectLaplaceAdjointGradient> {
    // Issue #97, stage 3: see `subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`.
    // Every theta-shaped field is linear in the derivative vector over `theta'`, so each folds like
    // a gradient.
    let Some(fold) = OmegaCellFold::new(model, precomputed)? else {
        return adjoint_gradient_without_omega_reads(
            model,
            subject,
            policy,
            precomputed,
            cache,
            jets,
            None,
            grading,
        )
        .map(|(gradient, _)| gradient);
    };
    let (inner, _) = adjoint_gradient_without_omega_reads(
        &fold.plan,
        subject,
        policy,
        precomputed,
        cache,
        jets,
        None,
        grading,
    )?;
    Ok(SubjectLaplaceAdjointGradient {
        gradient: fold.fold_vector(&inner.gradient)?,
        stop_gradient: fold.fold_vector(&inner.stop_gradient)?,
        ebe_sensitivity_correction: fold.fold_vector(&inner.ebe_sensitivity_correction)?,
        ..inner
    })
}

/// What the `network_reverse` realization (issue #103) needs beside a reduced plan's adjoint
/// gradient: the original plan (its declarations and current weight values) and the reduction.
pub(crate) struct NetworkWeightContext<'a> {
    pub original: &'a ExecutableModelPlan,
    pub reduction: &'a mantra_model::networks::NetworkReduction,
}

/// One subject's gradient in the original plan's free network weights (issue #103), split as the
/// adjoint gradient is: with the mode held fixed, and the mode's own correction.
pub(crate) struct SubjectWeightGradient {
    pub stop: Vec<f64>,
    pub correction: Vec<f64>,
}

/// The weight block of the frozen functional `F = f + 1/2 <A, d2_eta f> - mu' d_eta f` (issue
/// #103, `docs/neural-networks.md`): at each call, the eta-jet of `g_k = df/dy_k` (read from the
/// reduced plan's jet at the output's `delta`) times the eta-jet of `dy_k/dw` (the network's
/// forward-over-reverse sweep on the input coordinates' eta-jets), by the Leibniz rule, contracted
/// with `(1, -mu, 1/2 A)` in the eta basis.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn network_weight_gradient(
    context: &NetworkWeightContext<'_>,
    bound: &ExecutableModelPlan,
    raw: &HigherOrderDual,
    eta_hat: &[f64],
    eta_offset: usize,
    mu: &[f64],
    a_bar: &[Vec<f64>],
) -> Result<SubjectWeightGradient> {
    let width = context.original.fixed_parameter_ids.len();
    let q = eta_hat.len();
    let mut stop = vec![0.0; width];
    let mut correction = vec![0.0; width];
    let values: std::collections::BTreeMap<&mantra_types::SemanticId, f64> = context
        .original
        .model
        .parameters
        .iter()
        .map(|p| (&p.id, p.value))
        .collect();
    let slot_value = |slot: &mantra_model::networks::WeightSlot| match slot {
        mantra_model::networks::WeightSlot::Parameter(id) => values[id],
        mantra_model::networks::WeightSlot::Constant(value) => *value,
    };
    let eta = |a: usize| eta_offset + a;
    for call in &context.reduction.calls {
        let declaration = &context.original.model.networks[call.network];
        let coordinates = bound.individual_eta_jets(&call.coordinates, eta_hat)?;
        let (_, derivatives) =
            mantra_model::networks::output_slot_derivatives(declaration, slot_value, &coordinates)?;
        for (k, &delta) in call.deltas.iter().enumerate() {
            let g = raw.d1[delta];
            let g1: Vec<f64> = (0..q).map(|a| raw.d2[delta][eta(a)]).collect();
            let g2: Vec<Vec<f64>> = (0..q)
                .map(|a| (0..q).map(|b| raw.d3[[delta, eta(a), eta(b)]]).collect())
                .collect();
            for (slot, u) in derivatives[k].iter().enumerate() {
                let Some(e) = call.slots[slot] else {
                    continue;
                };
                let (u0, u1, u2) = (u.value, &u.gradient, &u.hessian);
                let mut value = g * u0;
                let mut first = 0.0;
                for a in 0..q {
                    first += mu[a] * (g1[a] * u0 + g * u1[a]);
                    for b in 0..q {
                        let second = g2[a][b] * u0 + g1[a] * u1[b] + g1[b] * u1[a] + g * u2[a][b];
                        value += 0.5 * a_bar[a][b] * second;
                    }
                }
                stop[e] += value;
                correction[e] -= first;
            }
        }
    }
    Ok(SubjectWeightGradient { stop, correction })
}

/// [`adjoint_gradient_in_scope`], under `ThetaLinear` with every literal and zero of the pass's
/// three carriers built theta-linear (`mantra_model::with_theta_linear_literals`): the structural
/// carrier `[fixed; eta]`, the likelihood's `[fixed; residual; eta]`, and the moving basis's
/// `[fixed; residual; c; w]`.
#[allow(clippy::too_many_arguments)]
fn adjoint_gradient_without_omega_reads(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    jets: Option<&ThirdOrderJetMemo>,
    network: Option<&NetworkWeightContext<'_>>,
    grading: GradingPolicy,
) -> Result<(SubjectLaplaceAdjointGradient, Option<SubjectWeightGradient>)> {
    let run = || {
        adjoint_gradient_in_scope(
            model,
            subject,
            policy,
            precomputed,
            cache,
            jets,
            network,
            grading,
        )
    };
    if grading != GradingPolicy::ThetaLinear {
        return run();
    }
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let q = model.eta_dimension();
    let m = precomputed.chart_dimension();
    let k = precomputed.moving_basis()?.latent_dimension();
    mantra_model::with_theta_linear_literals(
        &[(p + q, p), (p + r + q, p + r), (p + r + m + k, p + r + m)],
        run,
    )
}

/// The conditional mode an adjoint gradient is taken at: `eta`, its whitened coordinates where the
/// search left them, and whether the search converged. `model` holds the subject's covariates
/// bound.
#[allow(clippy::type_complexity)]
pub(crate) fn adjoint_mode(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<(Vec<f64>, Option<Vec<f64>>, bool)> {
    let seed = cache.and_then(|c| c.seed_for(&subject.subject));
    // Issue #434: as in `conditional_closure_in`, a search from a mode its own search converged
    // at under these parameter values is answered from what that search read there.
    let answered = seed.zip(cache).and_then(|(seed, c)| {
        c.mode_gradient_for(&subject.subject)
            .and_then(|at| mantra_engine::warm_start_converged(model, policy, seed, at))
    });
    Ok(match answered {
        Some((eta, z)) => (eta, z, true),
        None => {
            let evaluation = evaluate_subject_seeded(model, subject, policy, seed)?;
            (
                evaluation.eta,
                evaluation.eta_whitened,
                evaluation.converged,
            )
        }
    })
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn adjoint_gradient_in_scope(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    jets: Option<&ThirdOrderJetMemo>,
    network: Option<&NetworkWeightContext<'_>>,
    grading: GradingPolicy,
) -> Result<(SubjectLaplaceAdjointGradient, Option<SubjectWeightGradient>)> {
    // Issue #199: a held-zero Omega group makes `cholesky(&model.omega)` below fail outright —
    // reject explicitly rather than let it crash (defense in depth: every caller reaching this
    // function today builds `precomputed` via `for_omega`, which already rejects held-zero, but
    // this matches the "reject at every independent entry point" discipline used throughout).
    // Held-nonzero fixed/residual/Omega is fully supported.
    model.reject_held_zero_omega(
        "subject_laplace_implicit_adjoint_gradient_with_precomputed_cached",
    )?;
    // Bind this subject's declared covariate and categorical covariate values, if the model reads
    // either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op (no clone,
    // same `model` reference) for every model that reads neither.
    let bound;
    let model =
        if let Some(plan) = mantra_engine::covariates::bind_subject_covariates(model, subject)? {
            bound = plan;
            &bound
        } else {
            model
        };
    let (eta_hat, z_hat, converged) = adjoint_mode(model, subject, policy, cache)?;
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let q = eta_hat.len();
    let theta_dim = free_len + precomputed.chart_dimension();
    let factored = !policy.execution.joint_pass.is_direct();

    // Issue #434: under the factored joint pass the adjoint's contractions are taken in the
    // individual values (`factored_adjoint`), and the joint third-order derivative is never
    // formed. A FREM plan's covariate term and a network's weights read the composed jet.
    if factored && network.is_none() && grading == GradingPolicy::Gradient && model.frem().is_none()
    {
        let joint = mantra_engine::conditional_nll_joint_factors(
            model,
            subject,
            &eta_hat,
            3,
            grading,
            policy.generic_ode_solver,
        )?;
        let whitening = precomputed.whitening()?;
        let basis = precomputed.moving_basis()?;
        let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta_hat, z_hat.as_deref())?;
        let w = basis.latent_mode(&z)?;
        let adjoint = crate::factored_adjoint::factored_adjoint_gradient(
            &joint,
            p_full + r_full,
            &free_positions,
            basis,
            &w,
        )?;
        if adjoint.stop_gradient.len() != theta_dim {
            return Err(MantraError::Validation(format!(
                "the factored adjoint gradient has {} coordinates where the plan has {theta_dim}",
                adjoint.stop_gradient.len()
            )));
        }
        let gradient = adjoint
            .stop_gradient
            .iter()
            .zip(&adjoint.ebe_sensitivity_correction)
            .map(|(stop, correction)| stop + correction)
            .collect();
        return Ok((
            SubjectLaplaceAdjointGradient {
                subject: subject.subject.clone(),
                eta_hat,
                gradient,
                stop_gradient: adjoint.stop_gradient,
                ebe_sensitivity_correction: adjoint.ebe_sensitivity_correction,
                adjoint: adjoint.mu,
                adjoint_solve_relative_residual: adjoint.adjoint_solve_relative_residual,
                converged,
                eta_hessian_damping: adjoint.eta_hessian_damping,
            },
            None,
        ));
    }

    let raw = shared_third_order_jet(
        jets,
        &subject.subject,
        &eta_hat,
        p_full + r_full + q,
        || {
            if factored {
                mantra_engine::conditional_nll_joint_derivatives_realized(
                    model,
                    subject,
                    &eta_hat,
                    3,
                    grading,
                    policy.generic_ode_solver,
                    policy.execution.joint_pass,
                )
            } else {
                conditional_nll_joint_third_order_derivatives(
                    model,
                    subject,
                    &eta_hat,
                    grading,
                    policy.generic_ode_solver,
                )
            }
        },
    )?;
    let higher = &raw;
    // Issue #278: from here on the random effects are in the basis `eta = B(c) w` that moves with
    // Omega's chart (`moving_basis`), and `higher` is the observation term's joint derivative over
    // `[fixed; residual; c; w]`: an Omega coordinate is read from it like any other, and the
    // prior adds `w` to the latent gradient and the identity to the latent block. The jet may be
    // shared with the Hessian-vector operator built at this point; the composition is a copy.
    let whitening = precomputed.whitening()?;
    let basis = precomputed.moving_basis()?;
    let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta_hat, z_hat.as_deref())?;
    let w = basis.latent_mode(&z)?;
    let higher = crate::frem_term::with_covariate_term(
        model,
        basis.compose(higher, p_full + r_full, &w, grading, None)?,
        p_full + r_full,
        basis.coordinates(),
        &w,
        grading,
        None,
    )?;
    let layout = JetLayout::moving_basis(model, basis.coordinates());
    let positions = &layout.positions;
    debug_assert_eq!(positions.len(), theta_dim);
    let q = w.len();
    let eta_pos = |k: usize| layout.latent_offset + k;
    let mut joint_gradient = higher.d1.clone();
    for (k, value) in w.iter().enumerate() {
        joint_gradient[eta_pos(k)] += value;
    }
    let mut joint_hessian = higher.d2.clone();
    for k in 0..q {
        joint_hessian[eta_pos(k)][eta_pos(k)] += 1.0;
    }
    let h: Vec<Vec<f64>> = (0..q)
        .map(|i| joint_hessian[eta_pos(i)][eta_pos(0)..eta_pos(0) + q].to_vec())
        .collect();
    // One-shot damping (issue #143); see the identical rationale on the plain IFT closure's own
    // `eta_eta` Cholesky above.
    let mut eta_hessian_damping = 0.0_f64;
    let h_lower = mantra_model::cholesky_with_damping_floor(&h, &mut eta_hessian_damping)?;
    let mut h_inverse = vec![vec![0.0; q]; q];
    for col in 0..q {
        let mut unit = vec![0.0; q];
        unit[col] = 1.0;
        let solved = solve_cholesky(&h_lower, &unit)?;
        for row in 0..q {
            h_inverse[row][col] = solved[row];
        }
    }

    let q_theta_gradient: Vec<f64> = positions.iter().map(|&c| joint_gradient[c]).collect();
    let q_eta_theta: Vec<Vec<f64>> = positions
        .iter()
        .map(|&c| (0..q).map(|k| joint_hessian.get(c, eta_pos(k))).collect())
        .collect();

    // `tr(H^-1 dH/dx)` for the coordinate at `position` of the derivative.
    let trace_derivative = |position: usize| {
        let mut trace = 0.0;
        for k in 0..q {
            for l in 0..q {
                trace += h_inverse[k][l] * higher.d3[[eta_pos(k), eta_pos(l), position]];
            }
        }
        trace
    };

    let mut stop_gradient = q_theta_gradient;
    for c in 0..theta_dim {
        stop_gradient[c] += 0.5 * trace_derivative(positions[c]);
    }
    let mut phi_eta = vec![0.0; q];
    for a in 0..q {
        phi_eta[a] = 0.5 * trace_derivative(eta_pos(a));
    }
    let whitened_adjoint = solve_cholesky(&h_lower, &phi_eta)?;
    let adjoint = &whitened_adjoint;
    let mut residual_sq = 0.0;
    let mut rhs_sq = 0.0;
    for i in 0..q {
        let lhs: f64 = (0..q).map(|j| h[i][j] * adjoint[j]).sum();
        residual_sq += (lhs - phi_eta[i]).powi(2);
        rhs_sq += phi_eta[i].powi(2);
    }
    let adjoint_solve_relative_residual = residual_sq.sqrt() / rhs_sq.sqrt().max(1.0);
    let ebe_sensitivity_correction: Vec<f64> = (0..theta_dim)
        .map(|c| -(0..q).map(|k| adjoint[k] * q_eta_theta[c][k]).sum::<f64>())
        .collect();
    let gradient = stop_gradient
        .iter()
        .zip(&ebe_sensitivity_correction)
        .map(|(stop, correction)| stop + correction)
        .collect();
    // `B lambda` for the latent adjoint `lambda = W^-1 phi`: the vector the mode's own
    // sensitivity is contracted with, in the eta basis.
    let mu = basis.eta(&whitened_adjoint);
    let weights = match network {
        None => None,
        Some(context) => {
            // `A = B H^-1 B'` in the eta basis, formed from factors (issue #280).
            let factor = basis.factor();
            let rows = factor.len();
            let a_bar: Vec<Vec<f64>> = (0..rows)
                .map(|i| {
                    (0..rows)
                        .map(|j| {
                            let mut sum = 0.0;
                            for k in 0..q {
                                for l in 0..q {
                                    sum += factor[i][k] * h_inverse[k][l] * factor[j][l];
                                }
                            }
                            sum
                        })
                        .collect()
                })
                .collect();
            Some(network_weight_gradient(
                context,
                model,
                &raw,
                &eta_hat,
                p_full + r_full,
                &mu,
                &a_bar,
            )?)
        }
    };

    Ok((
        SubjectLaplaceAdjointGradient {
            subject: subject.subject.clone(),
            eta_hat,
            gradient,
            stop_gradient,
            ebe_sensitivity_correction,
            adjoint: mu,
            adjoint_solve_relative_residual,
            converged,
            eta_hessian_damping,
        },
        weights,
    ))
}

pub fn subject_laplace_implicit_adjoint_gradient(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectLaplaceAdjointGradient> {
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    subject_laplace_implicit_adjoint_gradient_with_precomputed(model, subject, policy, &precomputed)
}

pub fn subject_laplace_implicit_function_theorem_closure_with_precomputed(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
        model,
        subject,
        policy,
        precomputed,
        None,
    )
}

/// Same as [`subject_laplace_implicit_function_theorem_closure_with_precomputed`], but warm-starts
/// the subject's conditional-mode search from `cache`. See
/// [`subject_implicit_function_theorem_closure_with_precomputed_cached`].
pub fn subject_laplace_implicit_function_theorem_closure_with_precomputed_cached(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    let pass = laplace_joint_pass(model, policy);
    crate::subject_axis::refuse_uncovered_joint_pass(model, policy)?;
    let mut held = laplace_at_mode(model, subject, policy, precomputed, cache, Some(pass))?;
    let higher = match held.take_joint_derivative() {
        Some(higher) => higher,
        None => mantra_engine::conditional_nll_joint_derivatives_realized(
            held.plan(),
            subject,
            held.eta(),
            pass.max_order,
            pass.grading,
            policy.generic_ode_solver,
            policy.execution.joint_pass,
        )?,
    };
    laplace_closure_at_mode(&held, policy, precomputed, &higher)
}

/// One subject of the Laplace closure with its conditional mode found: everything the closure
/// computes before the joint higher-order derivative of the conditional objective at that mode.
///
/// The closure is [`laplace_at_mode`], that derivative, then [`laplace_closure_at_mode`]. It is
/// written in those parts so that a population can take every subject's derivative together
/// (`subject_axis::map_subjects_around_joint_passes`).
pub(crate) struct LaplaceAtMode<'a> {
    model: &'a ExecutableModelPlan,
    /// Issue #97, stage 3: an `omega` leaf read makes the prediction a function of the
    /// covariance. The closure takes Omega to enter only through the eta prior, so each read cell
    /// is differentiated as an ordinary fixed coordinate and the result is folded onto the
    /// covariance chart (see `omega_cell_fold`).
    fold: Option<OmegaCellFold>,
    /// The plan with this subject's declared covariate and categorical covariate values bound, if
    /// the model reads either (issue #60, Stage 1; issue #187 Stage 3; issue #219).
    bound: Option<ExecutableModelPlan>,
    /// The conditional closure in the basis that moves with Omega's chart (issue #278).
    base: SubjectImplicitFunctionTheoremClosure,
    /// The inverse of the conditional Hessian there, `I + B^T A B`.
    h_inverse: Vec<Vec<f64>>,
    /// The joint derivative at the mode, where the factored pass took it already for `base`'s
    /// second-order part (issue #434); the closure takes it from here instead of again.
    higher: Option<HigherOrderDual>,
}

impl LaplaceAtMode<'_> {
    /// The conditional closure at the mode, in the basis that moves with Omega's chart.
    pub(crate) fn base(&self) -> &SubjectImplicitFunctionTheoremClosure {
        &self.base
    }

    /// Whether the plan reads a free Omega cell (issue #97), which the closure folds.
    pub(crate) fn reads_omega_cells(&self) -> bool {
        self.fold.is_some()
    }
}

impl AtJointPass for LaplaceAtMode<'_> {
    fn plan(&self) -> &ExecutableModelPlan {
        self.bound
            .as_ref()
            .or(self.fold.as_ref().map(|fold| &fold.plan))
            .unwrap_or(self.model)
    }

    fn eta(&self) -> &[f64] {
        &self.base.eta_hat
    }

    fn take_joint_derivative(&mut self) -> Option<HigherOrderDual> {
        self.higher.take()
    }
}

/// The derivative the Laplace closure takes at a subject's mode.
///
/// Issue #256 gate A: `rtr`'s adaptive phase asks for the Hessian without `0.5 d2 log|H_i|`. Its
/// gradient is unchanged and reads only `d3` slots with at most one theta index, so the narrow
/// Gradient-graded third-order jet is enough and the `d4` jet and `d2_eta_hat` (theta-degree 2
/// slots) are not built.
pub(crate) fn laplace_joint_pass<'a>(
    model: &'a ExecutableModelPlan,
    policy: &RuntimePolicy,
) -> JointPass<'a> {
    if policy.logdet_hessian == LogDetHessianModel::Exact {
        JointPass {
            model,
            max_order: 4,
            grading: GradingPolicy::Hessian,
            literals: &[],
        }
    } else {
        JointPass {
            model,
            max_order: 3,
            grading: GradingPolicy::Gradient,
            literals: &[],
        }
    }
}

/// The most a subject's joint pass under the full implicit-function-theorem closure may be
/// estimated to hold at once (issue #103): 512 MiB. A fixed number, never read from the machine
/// or the thread count, so whether a closure runs is the same everywhere.
pub const FULL_CLOSURE_SUBJECT_BYTES_LIMIT: u64 = 512 * 1024 * 1024;

/// How many `n x n` blocks of carriers a fourth-order solve of `n` states is taken to hold. An order
/// of magnitude, not a bound: on the one network measured (33 states, 72 coordinates, one thread)
/// the step held 4 to 5 GiB where this gives 1.1.
const SOLVER_CARRIER_BLOCKS: u64 = 24;

/// Refuses by name a closure whose subject pass would hold more than
/// [`FULL_CLOSURE_SUBJECT_BYTES_LIMIT`], estimated as carriers of the structural shape
/// (`[fixed; eta]`, `shapes[0]`): one per fixed effect (each is seeded as a carrier), one per
/// individual definition the plan evaluates (the definitions a network is lowered into among
/// them), and 64 for the kernel's and the likelihood's own. Measured on one subject and one
/// thread for covariate networks of 49 to 229 weights, the peak was 0.7 to 1.4 times this
/// estimate. A `generic_ode` adds one carrier per tape operation and the solver's matrices, `n x n`
/// blocks of carriers, taken as [`SOLVER_CARRIER_BLOCKS`] of them (issue #476). The carrier grows with the square of the fixed effects at fourth order and there is
/// one per fixed effect, so a network of a few hundred weights asked for tens of gigabytes across
/// a fit's threads before this refusal; a fit keeps its estimates and names the refusal as its
/// uncertainty's (issue #323), and the scalable gradients (`network_reverse`,
/// `network_forward`) never take this closure.
fn reject_oversized_closure(
    model: &ExecutableModelPlan,
    shapes: &[(usize, usize)],
    pass: crate::subject_axis::JointPass<'_>,
) -> Result<()> {
    let Some(&(dimension, theta)) = shapes.first() else {
        return Ok(());
    };
    let entries = pass
        .grading
        .carrier_entries(dimension, pass.max_order, theta) as u64;
    let definitions = model.model.individual_parameters.len() as u64;
    let solve = model.ode_tape_size().map_or(0, |(states, operations)| {
        operations as u64 + SOLVER_CARRIER_BLOCKS * (states * states) as u64
    });
    let carriers = theta as u64 + definitions + 64 + solve;
    let bytes = entries * 8 * carriers;
    if bytes > FULL_CLOSURE_SUBJECT_BYTES_LIMIT {
        let way_out = if model.has_network_weights() {
            "a network's weights are fitted with the scalable gradients (docs/neural-networks.md), \
             whose observed-information uncertainty this closure would give is not available at \
             this size"
        } else {
            "an implicit-adjoint gradient fits a model of this size, and its observed-information \
             uncertainty is not available"
        };
        return Err(MantraError::Validation(format!(
            "the full implicit-function-theorem closure would hold about {:.1} GiB per subject \
             ({carriers} order-{} carriers of {entries} entries over {dimension} coordinates: one \
             per fixed effect, one per each of {definitions} individual definitions, 64, and \
             {solve} for the solver), \
             above its limit of {} MiB (FULL_CLOSURE_SUBJECT_BYTES_LIMIT); {way_out}",
            bytes as f64 / (1u64 << 30) as f64,
            pass.max_order,
            FULL_CLOSURE_SUBJECT_BYTES_LIMIT >> 20,
        )));
    }
    Ok(())
}

/// The carriers a subject's Laplace closure builds at its mode, as `(dimension, theta_count)`
/// shapes for [`mantra_model::with_graded_literals`] (issue #103): the structural `[fixed; eta]`,
/// the likelihood's `[fixed; residual; eta]` and the moving basis's `[fixed; residual; c; w]`, on
/// the plan the joint pass runs on (Omega cells unfolded where the model reads them).
pub(crate) fn laplace_literal_shapes(
    model: &ExecutableModelPlan,
    precomputed: &OmegaPrecomputedDerivatives,
) -> Result<Vec<(usize, usize)>> {
    let fold = OmegaCellFold::new(model, precomputed)?;
    let plan = fold.as_ref().map_or(model, |fold| &fold.plan);
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    let q = plan.eta_dimension();
    let m = precomputed.chart_dimension();
    let k = precomputed.moving_basis()?.latent_dimension();
    Ok(vec![
        (p + q, p),
        (p + r + q, p + r),
        (p + r + m + k, p + r + m),
    ])
}

pub(crate) fn laplace_at_mode<'a>(
    model: &'a ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    cache: Option<&SubjectModeCache>,
    joint: Option<JointPass<'_>>,
) -> Result<LaplaceAtMode<'a>> {
    let fold = OmegaCellFold::new(model, precomputed)?;
    let unfolded = fold.as_ref().map_or(model, |fold| &fold.plan);
    // Issue #199: defense in depth, matching the adjoint gradient's identical guard — every
    // caller reaching this function today builds `precomputed` via `for_omega`, which already
    // rejects held-zero Omega, but the joint higher-order derivative taken at the mode has no way
    // to know that on its own.
    unfolded.reject_held_zero_omega(
        "subject_laplace_implicit_function_theorem_closure_with_precomputed_cached",
    )?;
    // Binding is a provable no-op (no clone, the same plan) for every model that reads no
    // covariate. `fixed_parameter_ids`/`residual_parameter_ids()`/Omega precomputation are all
    // unaffected by binding (it only sets `resolved_covariates`/rewrites
    // `individual_parameter_definitions`), so binding here is safe regardless of how deep this
    // closure's own call tree goes.
    let bound = mantra_engine::covariates::bind_subject_covariates(unfolded, subject)?;
    let (base, higher) = conditional_closure_in(
        bound.as_ref().unwrap_or(unfolded),
        subject,
        policy,
        precomputed,
        cache,
        true,
        joint.map(|pass| (pass.max_order, pass.grading)),
    )?;
    let q = base.whitened.h_lower.len();
    let mut h_inverse = vec![vec![0.0; q]; q];
    for a in 0..q {
        let mut basis = vec![0.0; q];
        basis[a] = 1.0;
        let column = solve_cholesky(&base.whitened.h_lower, &basis)?;
        for (row, value) in column.into_iter().enumerate() {
            h_inverse[row][a] = value;
        }
    }
    Ok(LaplaceAtMode {
        model,
        fold,
        bound,
        base,
        h_inverse,
        higher,
    })
}

/// The Laplace closure of a subject from [`laplace_at_mode`] and `higher`, the joint derivative
/// [`laplace_joint_pass`] names of the conditional objective at that mode.
pub(crate) fn laplace_closure_at_mode(
    held: &LaplaceAtMode<'_>,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    higher: &HigherOrderDual,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    let inner = laplace_closure_without_omega_reads(held, policy, precomputed, higher)?;
    let Some(fold) = &held.fold else {
        return Ok(inner);
    };
    Ok(SubjectLaplaceImplicitFunctionTheoremClosure {
        eta_hat: inner.eta_hat,
        hessian: fold.fold_hessian(&inner.gradient, &inner.hessian)?,
        gradient: fold.fold_vector(&inner.gradient)?,
        eta_theta_sensitivity: fold.fold_rows(&inner.eta_theta_sensitivity)?,
        converged: inner.converged,
        eta_hessian_damping: inner.eta_hessian_damping,
    })
}

#[allow(clippy::needless_range_loop)]
fn laplace_closure_without_omega_reads(
    held: &LaplaceAtMode<'_>,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    higher: &HigherOrderDual,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    let model = held.plan();
    let base = &held.base;
    let h_inverse = &held.h_inverse;
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let exact_logdet_hessian = policy.logdet_hessian == LogDetHessianModel::Exact;
    // Issue #278: the random effects are eliminated in the basis `eta = B(c) w` that moves with
    // Omega's chart (`moving_basis`). `higher` becomes the joint derivative of the observation
    // term over `[fixed; residual; c; w]`, in which an Omega coordinate is read like a fixed or
    // residual one and the prior, `0.5 w'w`, has no parameter. The mode, its sensitivity and the
    // conditional Hessian's factor and inverse are `base`'s, in that basis; the theta-indexed
    // results are the same numbers in any, and the mode and its sensitivity are returned in the
    // eta basis.
    let basis = precomputed.moving_basis()?;
    let eta_hat = &base.whitened.z;
    let grading = if exact_logdet_hessian {
        GradingPolicy::Hessian
    } else {
        GradingPolicy::Gradient
    };
    let higher = &crate::frem_term::with_covariate_term(
        model,
        basis.compose(higher, theta_count, eta_hat, grading, None)?,
        theta_count,
        basis.coordinates(),
        eta_hat,
        grading,
        None,
    )?;
    let layout = JetLayout::moving_basis(model, basis.coordinates());
    let sensitivity = &base.whitened.sensitivity;
    // Issue #199: `layout.positions[c]` maps an *output* theta position `c` (this closure's own,
    // already-reduced coordinate — matching `base`'s own theta_dim exactly) back to its position
    // in `higher`: the free fixed and residual coordinates at their full-space positions, then
    // every Omega coordinate.
    let theta_dim = layout.positions.len();
    let h_lower = &base.whitened.h_lower;

    let logdet = logdet_derivatives(
        &layout,
        higher,
        eta_hat,
        sensitivity,
        h_lower,
        h_inverse,
        exact_logdet_hessian,
    )?;
    let gradient: Vec<f64> = base
        .gradient
        .iter()
        .zip(&logdet.gradient)
        .map(|(g, lg)| g + 0.5 * lg)
        .collect();

    let mut total_hessian = base.hessian.clone();
    if let Some(logdet_hessian) = &logdet.hessian {
        add_half_logdet_hessian(&mut total_hessian, logdet_hessian);
    }
    // Symmetrize: the true composite Hessian is symmetric by Clairaut's theorem, but the chain
    // rule as assembled isn't manifestly symmetric in (a, b); this guards against floating-point
    // asymmetry without changing the exact-math answer (same convention
    // `subject_implicit_function_theorem_closure` uses for its own `conditional_nll`-only term).
    for a in 0..theta_dim {
        for b in (a + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[a][b] + total_hessian[b][a]);
            total_hessian[a][b] = averaged;
            total_hessian[b][a] = averaged;
        }
    }

    Ok(SubjectLaplaceImplicitFunctionTheoremClosure {
        eta_hat: base.eta_hat.clone(),
        gradient,
        hessian: total_hessian,
        converged: base.converged,
        eta_theta_sensitivity: base.eta_theta_sensitivity.clone(),
        eta_hessian_damping: base.eta_hessian_damping,
    })
}

/// The derivatives of `log det H` of a Laplace block over `theta`, total through the implicit
/// mode `eta_hat(theta)`: `gradient[c] = tr(H^-1 dH/d theta_c)`, and where `exact_hessian` is
/// asked, the lower triangle (`b <= a`) of its Hessian, `tr(H^-1 d2H) - tr(X_b X_a)`. `higher`
/// is the block's joint derivative laid out as `layout` says, through order 4 for the Hessian
/// and 3 otherwise; `sensitivity` is `d eta_hat / d theta` and `h_lower`/`h_inverse` the
/// factor and inverse of `H` at the mode. Shared by the single-level Laplace closure and the
/// exact occasion closure (issue #293), whose latent block is `[eta; kappa_0; ...]`.
pub(crate) struct LogdetDerivatives {
    pub gradient: Vec<f64>,
    pub hessian: Option<Vec<Vec<f64>>>,
}

#[allow(clippy::needless_range_loop)]
pub(crate) fn logdet_derivatives(
    layout: &JetLayout,
    higher: &HigherOrderDual,
    eta_hat: &[f64],
    sensitivity: &[Vec<f64>],
    h_lower: &[Vec<f64>],
    h_inverse: &[Vec<f64>],
    exact_hessian: bool,
) -> Result<LogdetDerivatives> {
    let free_positions = &layout.positions;
    let q = eta_hat.len();
    let theta_dim = free_positions.len();
    let eta_pos = |k: usize| layout.latent_offset + k;
    // `d3` over the latent block, read once rather than once per `theta_c` (issue #434): every
    // read ranks its index, and the reads are the same for every `c`.
    let latent_third: Vec<Vec<Vec<f64>>> = (0..q)
        .map(|k| {
            (0..=k)
                .map(|l| {
                    (0..q)
                        .map(|mm| higher.d3[[eta_pos(k), eta_pos(l), eta_pos(mm)]])
                        .collect()
                })
                .collect()
        })
        .collect();
    // `dH_i/d(theta_c)`, a `q x q` matrix per `theta_c`.
    let mut d_h_dtheta: Vec<Vec<Vec<f64>>> = Vec::with_capacity(theta_dim);
    for c in 0..theta_dim {
        let mut matrix = vec![vec![0.0; q]; q];
        for k in 0..q {
            for l in 0..=k {
                let direct = higher.d3[[eta_pos(k), eta_pos(l), free_positions[c]]];
                let chain: f64 = (0..q)
                    .map(|mm| latent_third[k][l][mm] * sensitivity[mm][c])
                    .sum();
                let val = direct + chain;
                matrix[k][l] = val;
                matrix[l][k] = val;
            }
        }
        d_h_dtheta.push(matrix);
    }

    // `d(logdet H_i)/d(theta_c) = tr(H_i^-1 * dH_i/d(theta_c))`.
    let mut logdet_gradient = vec![0.0; theta_dim];
    for c in 0..theta_dim {
        let mut trace = 0.0;
        for k in 0..q {
            for l in 0..q {
                trace += h_inverse[k][l] * d_h_dtheta[c][k][l];
            }
        }
        logdet_gradient[c] = trace;
    }
    let mut hessian = None;
    if exact_hessian {
        let mut logdet_hessian = vec![vec![0.0; theta_dim]; theta_dim];
        let second = mode_second_order(layout, None, higher, eta_hat, sensitivity, h_lower)?;

        // Precompute X_c := H_i^-1 * dH_i/d(theta_c) once for each c in 0..theta_dim
        // rather than solving 2 * theta_dim^2 times inside the nested loop.
        let mut x = Vec::with_capacity(theta_dim);
        for c in 0..theta_dim {
            let mut x_c = vec![vec![0.0; q]; q];
            for col in 0..q {
                let rhs: Vec<f64> = (0..q).map(|row| d_h_dtheta[c][row][col]).collect();
                let solved = solve_cholesky(h_lower, &rhs)?;
                for (row, value) in solved.into_iter().enumerate() {
                    x_c[row][col] = value;
                }
            }
            x.push(x_c);
        }

        // `d²(H_i)/d(theta_a)/d(theta_b)` (total, through the implicit `eta_hat(theta)` path).
        for a in 0..theta_dim {
            for b in 0..=a {
                let d2_g = &second.d2_h[a][b];
                let mut trace_xbxa = 0.0;
                for k in 0..q {
                    for l in 0..q {
                        trace_xbxa += x[b][k][l] * x[a][l][k];
                    }
                }
                let mut trace_h_inv_d2g = 0.0;
                for k in 0..q {
                    for l in 0..q {
                        trace_h_inv_d2g += h_inverse[k][l] * d2_g[k][l];
                    }
                }
                logdet_hessian[a][b] = -trace_xbxa + trace_h_inv_d2g;
            }
        }
        hessian = Some(logdet_hessian);
    }
    Ok(LogdetDerivatives {
        gradient: logdet_gradient,
        hessian,
    })
}

/// Adds `0.5` of a log-determinant Hessian's lower triangle (from [`logdet_derivatives`]) to
/// `total`, each off-diagonal entry to both of its cells.
pub(crate) fn add_half_logdet_hessian(total: &mut [Vec<f64>], logdet_hessian: &[Vec<f64>]) {
    for a in 0..logdet_hessian.len() {
        for b in 0..=a {
            let logdet_hessian_ab = logdet_hessian[a][b];
            total[a][b] += 0.5 * logdet_hessian_ab;
            if a != b {
                total[b][a] += 0.5 * logdet_hessian_ab;
            }
        }
    }
}

/// Second-order mode quantities shared by every exact observed-curvature closure built on the
/// single-level conditional objective (the `LaplaceContinuous` Hessian and the adaptive
/// Gauss-Hermite Hessian, issue #252): the mode's second derivative `d2_eta_hat[a][b]` (a
/// `q`-vector) and the total second derivative of the conditional Hessian
/// `d2_h[a][b] = d^2 H / d theta_a d theta_b` (a `q x q` matrix, through the implicit
/// `eta_hat(theta)` path), both symmetric in `(a, b)`. Needs the Hessian-graded fourth-order jet
/// at the mode and the first-order mode sensitivity `sensitivity` (`q x theta_dim`).
pub(crate) struct ModeSecondOrder {
    pub d2_eta_hat: Vec<Vec<Vec<f64>>>,
    pub d2_h: Vec<Vec<Vec<Vec<f64>>>>,
}

#[allow(clippy::needless_range_loop)]
pub(crate) fn mode_second_order(
    layout: &JetLayout,
    omega: Option<&OmegaPrecomputedDerivatives>,
    higher: &HigherOrderDual,
    eta_hat: &[f64],
    sensitivity: &[Vec<f64>],
    h_lower: &[Vec<f64>],
) -> Result<ModeSecondOrder> {
    // `layout.positions` are the coordinates `higher` carries. `omega`, when given, is the
    // derivative set of the Omega coordinates after them, differentiated through the prior in
    // the basis `higher`'s latent slots are in (the adaptive Gauss-Hermite closure, issue #280);
    // without it every coordinate is `higher`'s own (the Laplace closure, issue #278).
    let free_positions = &layout.positions;
    let free_len = free_positions.len();
    let q = eta_hat.len();
    let theta_dim = free_len + omega.map_or(0, |omega| omega.m);
    let eta_pos = |k: usize| layout.latent_offset + k;
    let is_omega = |c: usize| c >= free_len;
    let d2_omega_inv = |co_a: usize, co_b: usize, k: usize, l: usize| {
        omega.map_or(0.0, |omega| omega.d2_omega_inv()[co_a][co_b][k][l])
    };
    // The slots of `higher` the loops below read once for every pair of coordinates, read from
    // the packed tensors once: its all-latent blocks, and its blocks with one of its own
    // coordinates. The values and the order they are summed in are unchanged.
    let latent3: Vec<f64> = (0..q * q * q)
        .map(|at| higher.d3[[eta_pos(at / (q * q)), eta_pos(at / q % q), eta_pos(at % q)]])
        .collect();
    let latent3 = |k: usize, m: usize, n: usize| latent3[(k * q + m) * q + n];
    let fourth = higher.max_order >= 4;
    let latent4: Vec<f64> = if fourth {
        (0..q * q * q * q)
            .map(|at| {
                higher.d4[[
                    eta_pos(at / (q * q * q)),
                    eta_pos(at / (q * q) % q),
                    eta_pos(at / q % q),
                    eta_pos(at % q),
                ]]
            })
            .collect()
    } else {
        Vec::new()
    };
    let latent4 = |k: usize, l: usize, m: usize, n: usize| latent4[((k * q + l) * q + m) * q + n];
    let own4: Vec<f64> = if fourth {
        (0..free_len * q * q * q)
            .map(|at| {
                higher.d4[[
                    eta_pos(at / (q * q) % q),
                    eta_pos(at / q % q),
                    free_positions[at / (q * q * q)],
                    eta_pos(at % q),
                ]]
            })
            .collect()
    } else {
        Vec::new()
    };
    let own4 = |c: usize, k: usize, l: usize, n: usize| own4[((c * q + k) * q + l) * q + n];

    let d2_eta_hat = mode_second_derivative(layout, omega, higher, eta_hat, sensitivity, h_lower)?;

    // `d²(H_i)/d(theta_a)/d(theta_b)` (total, through the implicit `eta_hat(theta)` path).
    let mut d2_h = vec![vec![vec![vec![0.0; q]; q]; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..=a {
            let mut d2_g = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..q {
                    let direct2 = if !is_omega(a) && !is_omega(b) {
                        higher.d4[[eta_pos(k), eta_pos(l), free_positions[a], free_positions[b]]]
                    } else if is_omega(a) && is_omega(b) {
                        let co_a = a - free_len;
                        let co_b = b - free_len;
                        d2_omega_inv(co_a, co_b, k, l)
                    } else {
                        0.0
                    };
                    let term2: f64 = if !is_omega(a) {
                        (0..q)
                            .map(|nn| own4(a, k, l, nn) * sensitivity[nn][b])
                            .sum()
                    } else {
                        0.0
                    };
                    let term3: f64 = if !is_omega(b) {
                        (0..q)
                            .map(|mm| own4(b, k, l, mm) * sensitivity[mm][a])
                            .sum()
                    } else {
                        0.0
                    };
                    let term4: f64 = (0..q)
                        .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                        .map(|(mm, nn)| {
                            latent4(k, l, mm, nn) * sensitivity[mm][a] * sensitivity[nn][b]
                        })
                        .sum();
                    let term5: f64 = (0..q)
                        .map(|mm| latent3(k, l, mm) * d2_eta_hat[a][b][mm])
                        .sum();
                    d2_g[k][l] = direct2 + term2 + term3 + term4 + term5;
                }
            }
            if a != b {
                d2_h[b][a] = d2_g.clone();
            }
            d2_h[a][b] = d2_g;
        }
    }
    Ok(ModeSecondOrder { d2_eta_hat, d2_h })
}

/// The mode's second derivative `d2_eta_hat[a][b]` (a `q`-vector per pair, symmetric in `(a, b)`):
/// the implicit-function-theorem identity differentiated once more. It reads only the third-order
/// slots of `higher`, so a closure whose curvature term needs no fourth-order jet (the
/// expected-curvature Laplace closure, issue #222) shares it with [`mode_second_order`].
#[allow(clippy::needless_range_loop)]
pub(crate) fn mode_second_derivative(
    layout: &JetLayout,
    omega: Option<&OmegaPrecomputedDerivatives>,
    higher: &HigherOrderDual,
    eta_hat: &[f64],
    sensitivity: &[Vec<f64>],
    h_lower: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let free_positions = &layout.positions;
    let free_len = free_positions.len();
    let q = eta_hat.len();
    let theta_dim = free_len + omega.map_or(0, |omega| omega.m);
    let eta_pos = |k: usize| layout.latent_offset + k;
    let is_omega = |c: usize| c >= free_len;
    let d1_omega_inv =
        |co: usize, k: usize, l: usize| omega.map_or(0.0, |omega| omega.d1_omega_inv[co][k][l]);
    let d2_omega_inv = |co_a: usize, co_b: usize, k: usize, l: usize| {
        omega.map_or(0.0, |omega| omega.d2_omega_inv()[co_a][co_b][k][l])
    };
    let latent3: Vec<f64> = (0..q * q * q)
        .map(|at| higher.d3[[eta_pos(at / (q * q)), eta_pos(at / q % q), eta_pos(at % q)]])
        .collect();
    let latent3 = |k: usize, m: usize, n: usize| latent3[(k * q + m) * q + n];
    let own3: Vec<f64> = (0..free_len * q * q)
        .map(|at| {
            higher.d3[[
                eta_pos(at / q % q),
                eta_pos(at % q),
                free_positions[at / (q * q)],
            ]]
        })
        .collect();
    let own3 = |c: usize, k: usize, n: usize| own3[(c * q + k) * q + n];
    // `d²(eta_hat)/d(theta_a)/d(theta_b)`, solved by differentiating the implicit-function-theorem
    // identity once more (see `subject_laplace_implicit_function_theorem_closure_with_precomputed_cached`'s
    // own doc comment for the term-by-term derivation).
    let mut d2_eta_hat: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; q]; theta_dim]; theta_dim];
    for a in 0..theta_dim {
        for b in 0..=a {
            let mut rhs = vec![0.0; q];
            for k in 0..q {
                // T1: direct 1-eta + 2-theta term.
                let t1 = if !is_omega(a) && !is_omega(b) {
                    higher.d3[[eta_pos(k), free_positions[a], free_positions[b]]]
                } else if is_omega(a) && is_omega(b) {
                    let co_a = a - free_len;
                    let co_b = b - free_len;
                    let mut value = 0.0;
                    for l in 0..q {
                        value += d2_omega_inv(co_a, co_b, k, l) * eta_hat[l];
                    }
                    value
                } else {
                    0.0
                };
                // T2: 2-eta + theta_a term, contracted over n with S[n][b].
                let t2: f64 = (0..q)
                    .map(|nn| {
                        let raw = if !is_omega(a) {
                            own3(a, k, nn)
                        } else {
                            let co_a = a - free_len;
                            d1_omega_inv(co_a, k, nn)
                        };
                        raw * sensitivity[nn][b]
                    })
                    .sum();
                // T3: 2-eta + theta_b term, contracted over m with S[m][a].
                let t3: f64 = (0..q)
                    .map(|mm| {
                        let raw = if !is_omega(b) {
                            own3(b, k, mm)
                        } else {
                            let co_b = b - free_len;
                            d1_omega_inv(co_b, k, mm)
                        };
                        raw * sensitivity[mm][a]
                    })
                    .sum();
                // T4: 3-eta term (always data-only: the eta-prior's 3rd eta-derivative is zero).
                let t4: f64 = (0..q)
                    .flat_map(|mm| (0..q).map(move |nn| (mm, nn)))
                    .map(|(mm, nn)| latent3(k, mm, nn) * sensitivity[mm][a] * sensitivity[nn][b])
                    .sum();
                rhs[k] = t1 + t2 + t3 + t4;
            }
            let solved = solve_cholesky(h_lower, &rhs)?;
            for (k, value) in solved.into_iter().enumerate() {
                d2_eta_hat[a][b][k] = -value;
            }
            if a != b {
                d2_eta_hat[b][a] = d2_eta_hat[a][b].clone();
            }
        }
    }

    Ok(d2_eta_hat)
}

pub fn subject_laplace_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<SubjectLaplaceImplicitFunctionTheoremClosure> {
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    subject_laplace_implicit_function_theorem_closure_with_precomputed(
        model,
        subject,
        policy,
        &precomputed,
    )
}

/// Exact population-level gradient and curvature of the `conditional_nll`-only term of the
/// Laplace objective, summed additively across subjects (same separability `PopulationObservedHessian`
/// relies on). See the module doc for what's deliberately excluded (the Laplace log-determinant
/// term) and why.
/// What a record's entry says in the report of a closure: these operators attribute nothing below
/// the subject.
const CLOSURE_RECORD_TREATMENT: &str = "implicit-function-theorem closure stops at subject granularity; record-level attribution is not defined for a profiled objective's gradient/Hessian";

pub fn population_conditional_nll_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let order = policy.execution.reduction();
    let mut gradient_sum = Accumulator::vector(order, theta_dim);
    let mut hessian_sum = Accumulator::matrix(order, theta_dim, theta_dim);
    let mut gradient_subjects = Vec::with_capacity(population.subjects.len());
    let mut hessian_subjects = Vec::with_capacity(population.subjects.len());

    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;

    let (subject_closures, failed_subjects) = crate::subject_axis::map_subjects(
        population,
        policy,
        "implicit-function-theorem closure",
        |subject| {
            subject_implicit_function_theorem_closure_with_precomputed(
                model,
                subject,
                policy,
                &omega_precomputed,
            )
        },
    )?;

    for (subject, closure) in &subject_closures {
        gradient_sum.add(&closure.gradient);
        hessian_sum.add(&closure.hessian);
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject.subject.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: closure.hessian.clone(),
            damping: closure.eta_hessian_damping,
        });
    }
    let (gradient_values, hessian_values) = (gradient_sum.finish(), hessian_sum.finish());

    let random_effect_treatment_gradient = "conditional mode differentiated exactly via the \
        envelope theorem (eta_hat's own first-order stationarity removes any explicit \
        d(eta_hat)/d(theta) term from this quantity); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let random_effect_treatment_hessian = "conditional mode differentiated exactly via the \
        implicit function theorem (d(eta_hat)/d(theta), solved from the same exact per-subject \
        Hessian conditional_nll_gradient_hessian produces); excludes the Laplace log-determinant \
        sensitivity term, which requires third-order derivatives of the conditional objective and \
        is deferred to a follow-up"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind:
                PopulationGradientKind::PopulationConditionalNllGradientViaImplicitFunctionTheorem,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total derivative of the conditional-mode-only term at the \
                realized data and current theta"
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
    let hessian = crate::SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationConditionalNllObservedHessian,
            parameters: names,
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
        failed_subjects,
    }
    .with_record_entries(population, CLOSURE_RECORD_TREATMENT);
    Ok((gradient, hessian))
}

/// Exact population-level gradient and curvature of the **full** `laplace_nll` objective
/// (`conditional_nll` plus the `0.5*logdet(H_i)` term), summed additively across subjects — the
/// issue #27 completion of `population_conditional_nll_implicit_function_theorem_closure`, and
/// the exact closed-form replacement for `mantra-fit`'s `block_gradient`/`block_diagonal_curvature`
/// and this crate's `PopulationObservedHessian`/`SubjectScoreOuterProduct`, which previously
/// finite-differenced the full objective (see `subject_laplace_implicit_function_theorem_closure`
/// for the per-subject math).
pub fn population_laplace_nll_implicit_function_theorem_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    population_laplace_nll_implicit_function_theorem_closure_cached(model, population, policy, None)
}

/// Same as [`population_laplace_nll_implicit_function_theorem_closure`], but warm-starts (and,
/// on an exact-coordinate re-solve, effectively skips) each subject's conditional-mode search
/// from `cache`. `cache` is read-only here; callers own updating it from the result.
pub fn population_laplace_nll_implicit_function_theorem_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<(PopulationGradientDecomposition, InformationDecomposition)> {
    let (gradient, hessian, _sensitivities, _unconverged_subjects, _damped_subjects) =
        population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
            model, population, policy, cache,
        )?;
    Ok((gradient, hessian))
}

/// Same as [`population_laplace_nll_implicit_function_theorem_closure_cached`], but also returns
/// the subjects whose conditional-mode search did not converge
/// (`SubjectLaplaceImplicitFunctionTheoremClosure::converged == false`) even though the evaluation
/// itself succeeded — the envelope/implicit-function-theorem assumption this gradient/Hessian
/// relies on may not exactly hold for these subjects — and the subjects whose joint `eta`-`eta`
/// Hessian needed damping to stay positive definite (issue #143; orthogonal to the convergence
/// flag). `mantra-fit`'s optimizer entry points are the intended caller, so they can surface both
/// in `FitResult` instead of trusting them silently (issue #154).
pub fn population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<(
    PopulationGradientDecomposition,
    InformationDecomposition,
    Vec<SubjectId>,
    Vec<SubjectId>,
)> {
    let (gradient, hessian, _sensitivities, unconverged_subjects, damped_subjects) =
        population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
            model, population, policy, cache,
        )?;
    Ok((gradient, hessian, unconverged_subjects, damped_subjects))
}

/// The plan shapes the single-level Laplace closure's quantities are defined on, refused by name
/// for `entry`: a population mixture, occasion- or group-level random effects, and a residual
/// effect bound at anything but the subject. Every consumer of the closure's exact observed
/// information and its scores outside an optimizer (the Laplace expected information, the score
/// tests) checks this one list.
pub(crate) fn require_single_level_laplace_closure(
    model: &ExecutableModelPlan,
    entry: &str,
) -> Result<()> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(model, entry)?;
    mantra_engine::reject_occasion_level_random_effects(model, entry)?;
    mantra_engine::reject_group_level_random_effects(model, entry)?;
    mantra_engine::reject_non_subject_residual_effect_bindings(model, entry)?;
    Ok(())
}

/// What [`population_laplace_nll_implicit_function_theorem_closure_subject_level_cached`]
/// returns: the gradient, the Hessian with its per-subject contributions, each subject's
/// `d(eta_hat)/d(theta)`, the subjects whose mode search did not converge and the subjects whose
/// `eta`-`eta` Hessian was damped.
pub type LaplaceClosureSubjectLevel = (
    PopulationGradientDecomposition,
    crate::SubjectLevelInformation,
    SubjectSensitivityMap,
    Vec<SubjectId>,
    Vec<SubjectId>,
);

/// Per-subject `d(eta_hat)/d(theta)` sensitivity (`q x theta_dim`, `[fixed_log; residual_log;
/// omega_log_cholesky]` column order), as returned by
/// [`population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`] for
/// issue #138's IFT predictor-corrector.
pub type SubjectSensitivityMap = std::collections::BTreeMap<SubjectId, Vec<Vec<f64>>>;

/// Same as [`population_laplace_nll_implicit_function_theorem_closure_cached`], but also returns
/// each subject's `d(eta_hat)/d(theta)` sensitivity (issue #138's IFT predictor-corrector warm
/// start) — collected from the *same* per-subject closure evaluations the gradient/Hessian
/// aggregation already performs below, not a second pass. `mantra-fit`'s predictor plumbing is
/// the only intended caller; the sensitivity map is internal-only (not part of any serialized
/// `PopulationGradientDecomposition`/`InformationDecomposition` report schema). The final two
/// `Vec<SubjectId>` elements are subjects whose conditional-mode search did not converge, and
/// subjects whose joint `eta`-`eta` Hessian needed damping to stay positive definite (issue #143)
/// — orthogonal facts, either or both may be nonempty for the same subject.
pub fn population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<(
    PopulationGradientDecomposition,
    InformationDecomposition,
    SubjectSensitivityMap,
    Vec<SubjectId>,
    Vec<SubjectId>,
)> {
    let (gradient, hessian, sensitivities, unconverged_subjects, damped_subjects) =
        population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
            model, population, policy, cache,
        )?;
    Ok((
        gradient,
        hessian.with_record_entries(population, CLOSURE_RECORD_TREATMENT),
        sensitivities,
        unconverged_subjects,
        damped_subjects,
    ))
}

/// The numbers of
/// [`population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached`] without
/// the per-record entries of its report (issue #17): what an optimizer calls once per iteration.
/// The report is this with [`crate::SubjectLevelInformation::with_record_entries`].
pub fn population_laplace_nll_implicit_function_theorem_closure_subject_level_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<LaplaceClosureSubjectLevel> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "population_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached",
    )?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();

    let order = policy.execution.reduction();
    let mut gradient_sum = Accumulator::vector(order, theta_dim);
    let mut hessian_sum = Accumulator::matrix(order, theta_dim, theta_dim);
    let mut gradient_subjects = Vec::with_capacity(population.subjects.len());
    let mut hessian_subjects = Vec::with_capacity(population.subjects.len());

    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let literals = laplace_literal_shapes(model, &omega_precomputed)?;
    reject_oversized_closure(model, &literals, laplace_joint_pass(model, policy))?;

    let (subject_closures, failed_subjects) =
        crate::subject_axis::map_subjects_around_joint_passes(
            population,
            policy,
            "implicit-function-theorem closure",
            crate::subject_axis::JointPass {
                literals: &literals,
                ..laplace_joint_pass(model, policy)
            },
            |subject| {
                laplace_at_mode(
                    model,
                    subject,
                    policy,
                    &omega_precomputed,
                    cache,
                    Some(laplace_joint_pass(model, policy)),
                )
            },
            |subject,
             held,
             higher|
             -> Result<(SubjectId, SubjectLaplaceImplicitFunctionTheoremClosure)> {
                let closure = laplace_closure_at_mode(held, policy, &omega_precomputed, &higher)?;
                Ok((subject.subject.clone(), closure))
            },
        )?;

    let mut sensitivities = std::collections::BTreeMap::new();
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    for (_, (subject, closure)) in subject_closures {
        gradient_sum.add(&closure.gradient);
        hessian_sum.add(&closure.hessian);
        if !closure.converged {
            unconverged_subjects.push(subject.clone());
        }
        if closure.eta_hessian_damping > 0.0 {
            damped_subjects.push(subject.clone());
        }
        gradient_subjects.push(SubjectGradientContribution {
            subject: subject.clone(),
            values: closure.gradient.clone(),
        });
        hessian_subjects.push(SubjectInformationContribution {
            subject: subject.clone(),
            values: closure.hessian.clone(),
            damping: closure.eta_hessian_damping,
        });
        sensitivities.insert(subject, closure.eta_theta_sensitivity);
    }
    let (gradient_values, hessian_values) = (gradient_sum.finish(), hessian_sum.finish());

    let random_effect_treatment_gradient = "conditional mode differentiated exactly: the \
        conditional_nll term via the envelope theorem, and the Laplace log-determinant term's \
        exact theta-sensitivity via third-order derivatives of the conditional objective composed \
        with the implicit-function-theorem eta_hat sensitivity (issue #27) - no finite \
        differencing anywhere in this quantity"
        .to_string();
    let random_effect_treatment_hessian = "conditional mode differentiated exactly: the \
        conditional_nll term via the implicit function theorem, and the Laplace log-determinant \
        term's exact curvature via third/fourth-order derivatives of the conditional objective \
        (closed-form for any Omega-direction pair, via Omega^-1's own exact matrix-calculus \
        derivative) composed with first- and second-order implicit eta_hat sensitivities (issue \
        #27) - no finite differencing anywhere in this quantity"
        .to_string();
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood; not separately decomposed by record for this operator"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood; not separately decomposed by record for this operator"
            .to_string();

    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationLaplaceNllGradientViaImplicitFunctionTheorem,
            parameters: names.clone(),
            chart: chart.clone(),
            expectation: "none - exact total derivative of the full laplace_nll objective at the \
                realized data and current theta"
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
    let hessian = crate::SubjectLevelInformation {
        information: InformationMatrix {
            kind: InformationKind::PopulationLaplaceNllObservedHessian,
            parameters: names,
            chart,
            expectation: "none - exact total derivative (observed curvature) of the full \
                laplace_nll objective at the realized data and current theta"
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
        failed_subjects,
    };
    Ok((
        gradient,
        hessian,
        sensitivities,
        unconverged_subjects,
        damped_subjects,
    ))
}

/// Exact population `LaplaceContinuous` gradient using one conditional-mode adjoint solve per
/// subject. Unlike the full closure this function intentionally computes no population Hessian.
pub fn population_laplace_nll_implicit_adjoint_gradient(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<PopulationLaplaceAdjointGradient> {
    population_laplace_nll_implicit_adjoint_gradient_cached(model, population, policy, None)
}

/// Same as [`population_laplace_nll_implicit_adjoint_gradient`], but warm-starts each subject's
/// conditional-mode search from `cache`. `cache` is read-only here; callers own updating it.
pub fn population_laplace_nll_implicit_adjoint_gradient_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationLaplaceAdjointGradient> {
    population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        model, population, policy, cache, None,
    )
}

/// [`population_laplace_nll_implicit_adjoint_gradient_cached`] sharing each subject's third-order
/// jet with the Hessian-vector operator built at the same point (issue #254). `jets` must be
/// scoped to this one `model`; see [`ThirdOrderJetMemo`].
pub fn population_laplace_nll_implicit_adjoint_gradient_cached_shared(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
    jets: Option<&ThirdOrderJetMemo>,
) -> Result<PopulationLaplaceAdjointGradient> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "population_laplace_nll_implicit_adjoint_gradient_cached",
    )?;
    crate::subject_axis::refuse_uncovered_joint_pass(model, policy)?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let evaluate_all = || {
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let subject_id = subject.subject.clone();
                let result =
                    subject_laplace_implicit_adjoint_gradient_with_precomputed_cached_shared(
                        model,
                        subject,
                        policy,
                        &precomputed,
                        cache,
                        jets,
                    );
                (subject_id, result)
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    assemble_population_laplace_adjoint_gradient(
        model, population, &names, theta_dim, policy, results,
    )
}

/// The implicit-adjoint `LaplaceContinuous` gradient's network forward realization (issue #103,
/// `docs/neural-networks.md`): the forward-jet adjoint with every subject's jet under
/// [`GradingPolicy::ThetaLinear`], which stores no slot with two theta-typed indices, so a
/// carrier over `p` weights holds `O(p)` entries per scalar, not `O(p^2)`, and each network call
/// in a `generic_ode` right-hand side evaluated in one step (`network_fusion`). The realization
/// for a network the [`network reduction`] cannot take (one reading the state or time inside a
/// `generic_ode` right-hand side). Its higher-order pass runs on the jet stepper
/// (`GenericOdeSolverMethod::Rodas4Jet`) whatever `policy` names there: it is the forward-jet
/// adjoint's gradient on that stepper to rounding.
///
/// [`network reduction`]: ExecutableModelPlan::network_reduction
pub fn population_laplace_nll_implicit_adjoint_gradient_network_forward(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationLaplaceAdjointGradient> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "population_laplace_nll_implicit_adjoint_gradient_network_forward",
    )?;
    crate::subject_axis::refuse_uncovered_joint_pass(model, policy)?;
    // The higher-order pass runs on the jet stepper whatever the policy names (issue #103, owner
    // decision 2026-11-23): its Newton matrix is the physical state's width in jet arithmetic,
    // where the widened `bdf` system's Jacobian grows with the square of the weights (measured
    // slope 1.64 against 1.05 from 67 to 981 weights), and its step decisions read primal values
    // only, so the gradient is exact for its own steps. A declared `tsit45_jet` (issue #434) or
    // `vern7_jet` (issue #437) is another jet stepper whose steps read the primal alone, and is
    // kept.
    let jet_stepper;
    let policy = if matches!(
        policy.generic_ode_solver.higher_order,
        mantra_model::GenericOdeSolverMethod::Rodas4Jet
            | mantra_model::GenericOdeSolverMethod::Tsit45Jet
            | mantra_model::GenericOdeSolverMethod::Vern7Jet
    ) {
        policy
    } else {
        let mut adjusted = policy.clone();
        adjusted.generic_ode_solver.higher_order = mantra_model::GenericOdeSolverMethod::Rodas4Jet;
        jet_stepper = adjusted;
        &jet_stepper
    };
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let evaluate_all = || {
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let subject_id = subject.subject.clone();
                let result = subject_adjoint_gradient_graded(
                    model,
                    subject,
                    policy,
                    &precomputed,
                    cache,
                    None,
                    GradingPolicy::ThetaLinear,
                );
                (subject_id, result)
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    assemble_population_laplace_adjoint_gradient(
        model, population, &names, theta_dim, policy, results,
    )
}

/// The implicit-adjoint `LaplaceContinuous` gradient by the contracted adjoint (issue #455,
/// `docs/execution-contract.md`): one forward solve of each subject on its random effects'
/// second-order jets and one backward sweep, whatever the number of fixed effects. It agrees with
/// the forward realizations on the same jet stepper to rounding, not to the bit. A plan or
/// subject it does not cover is refused by name.
pub fn population_laplace_nll_implicit_adjoint_gradient_contracted(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<ContractedAdjointGradient> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "population_laplace_nll_implicit_adjoint_gradient_contracted",
    )?;
    model.reject_held_zero_omega("population_laplace_nll_implicit_adjoint_gradient_contracted")?;
    let prepared = mantra_engine::contracted_adjoint::ContractedAdjoint::new(
        model,
        policy.generic_ode_solver,
    )?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let theta_count = model.fixed_parameter_ids.len() + model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    // A subject's mode: its plan with its covariates bound, the mode and whether its search
    // converged, and the mode in the moving basis' latent coordinates.
    type AtMode = (Option<ExecutableModelPlan>, Vec<f64>, bool, Vec<f64>);
    let mode = |subject: &SubjectEvents| -> Result<AtMode> {
        let bound = mantra_engine::covariates::bind_subject_covariates(model, subject)?;
        let of = bound.as_ref().unwrap_or(model);
        let (eta_hat, z_hat, converged) = adjoint_mode(of, subject, policy, cache)?;
        let whitening = precomputed.whitening()?;
        let basis = precomputed.moving_basis()?;
        let z = crate::whitened_eta::whitened_mode(&whitening.lower, &eta_hat, z_hat.as_deref())?;
        let w = basis.latent_mode(&z)?;
        Ok((bound, eta_hat, converged, w))
    };
    let assembled = |subject: &SubjectEvents,
                     eta_hat: Vec<f64>,
                     converged: bool,
                     parts: crate::contracted_adjoint::ContractedGradient|
     -> Result<(SubjectLaplaceAdjointGradient, _, _)> {
        let basis = precomputed.moving_basis()?;
        if parts.stop.len() != theta_dim {
            return Err(MantraError::Validation(format!(
                "the contracted adjoint gradient has {} coordinates where the plan has {theta_dim}",
                parts.stop.len()
            )));
        }
        let gradient = parts
            .stop
            .iter()
            .zip(&parts.correction)
            .map(|(stop, correction)| stop + correction)
            .collect();
        let gradient = SubjectLaplaceAdjointGradient {
            subject: subject.subject.clone(),
            eta_hat,
            gradient,
            stop_gradient: parts.stop,
            ebe_sensitivity_correction: parts.correction,
            adjoint: basis.eta(&parts.lambda),
            adjoint_solve_relative_residual: parts.adjoint_solve_relative_residual,
            converged,
            eta_hessian_damping: parts.eta_hessian_damping,
        };
        Ok((gradient, parts.direct, parts.work))
    };
    let one = |subject: &SubjectEvents| -> Result<(SubjectLaplaceAdjointGradient, _, _)> {
        let (bound, eta_hat, converged, w) = mode(subject)?;
        let parts = crate::contracted_adjoint::contracted_gradient(
            &prepared,
            bound.as_ref().unwrap_or(model),
            subject,
            &eta_hat,
            &w,
            theta_count,
            &free_positions,
            precomputed.moving_basis()?,
            policy,
            false,
        )?;
        assembled(subject, eta_hat, converged, parts)
    };
    // At an installed back end (issue #480) the subjects' passes are one batch: the modes on
    // this machine's threads, the two halves of every pass at the back end with the directions
    // formed between them, and each gradient assembled from its pass by the same code.
    let together = || -> Option<Result<Vec<Result<_>>>> {
        // A plan the back end has no pass for stays on the threads; a fit declared for the back
        // end was refused by name before it began.
        let solver = policy.generic_ode_solver;
        if !mantra_engine::ode_batch::is_installed()
            || mantra_engine::contracted_adjoint::batch::effects::check(model, solver).is_err()
        {
            return None;
        }
        let subjects = &population.subjects;
        let modes = mantra_exec::map(mantra_exec::Axis::Subject, subjects, mode);
        let basis = match precomputed.moving_basis() {
            Ok(basis) => basis,
            Err(error) => return Some(Err(error)),
        };
        let b = basis.factor();
        let asked: Vec<usize> = (0..subjects.len())
            .filter(|&at| modes[at].is_ok())
            .collect();
        let at_mode = |at: usize| modes[at].as_ref().expect("a subject with a mode");
        let assembly = |at: usize| crate::contracted_adjoint::Assembly::<f64> {
            basis,
            b,
            w: &at_mode(at).3,
            chart: &[],
            theta_count,
            free_positions: &free_positions,
            hold_weight: false,
            mode: false,
        };
        let items: Vec<_> = asked
            .iter()
            .map(|&at| {
                let (bound, eta, _, _) = at_mode(at);
                (
                    bound.as_ref().unwrap_or(model),
                    &subjects[at],
                    eta.as_slice(),
                )
            })
            .collect();
        let factored: Vec<std::sync::Mutex<Option<_>>> =
            asked.iter().map(|_| std::sync::Mutex::new(None)).collect();
        let directions = |item: usize, g: &[Vec<f64>]| {
            let mut damping = 0.0;
            let (directions, kept) = assembly(asked[item]).directions(g, &mut damping)?;
            *factored[item].lock().expect("an item's factor") = Some((kept, damping));
            Ok(directions)
        };
        let passes = mantra_engine::contracted_adjoint::batch::effects::passes(
            model,
            policy.generic_ode_solver,
            &items,
            &directions,
        )?;
        let passes = match passes {
            Ok(passes) => passes,
            Err(refusal) => return Some(Err(refusal)),
        };
        let mut found: Vec<Option<Result<_>>> = modes
            .iter()
            .map(|mode| mode.as_ref().err().cloned().map(Err))
            .collect();
        let finished = mantra_exec::map_indexed(mantra_exec::Axis::Subject, asked.len(), |item| {
            let at = asked[item];
            let pass = passes[item].clone()?;
            let kept = factored[item].lock().expect("an item's factor").take();
            let (kept, damping) = kept.ok_or_else(|| {
                MantraError::Numerical("the contracted adjoint took no Hessian".into())
            })?;
            let parts = assembly(at).finish(pass, kept, damping)?;
            let (_, eta, converged, _) = at_mode(at);
            assembled(&subjects[at], eta.clone(), *converged, parts)
        });
        for (&at, finished) in asked.iter().zip(finished) {
            found[at] = Some(finished);
        }
        Some(Ok(found
            .into_iter()
            .map(|found| found.expect("every subject has an outcome"))
            .collect()))
    };
    let results = mantra_engine::prepared::region(
        &population.subjects,
        policy.num_threads,
        || match together() {
            Some(found) => found,
            None => Ok(mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                one,
            )),
        },
    )??;
    let mut work = crate::contracted_adjoint::ContractedWork::default();
    let mut direct_terms = Vec::with_capacity(results.len());
    let results = population
        .subjects
        .iter()
        .zip(results)
        .map(|(subject, result)| {
            let result = result.map(|(gradient, direct, own)| {
                work.add(&own);
                direct_terms.push((subject.subject.clone(), direct));
                gradient
            });
            (subject.subject.clone(), result)
        })
        .collect();
    let gradient = assemble_population_laplace_adjoint_gradient(
        model, population, &names, theta_dim, policy, results,
    )?;
    Ok(ContractedAdjointGradient {
        gradient,
        direct_terms,
        work,
    })
}

/// [`population_laplace_nll_implicit_adjoint_gradient_contracted`]'s result.
#[derive(Debug, Clone)]
pub struct ContractedAdjointGradient {
    pub gradient: PopulationLaplaceAdjointGradient,
    /// Each evaluated subject's direct term, `dQ/dx` with the mode held: its `stop_gradient` less
    /// this is its log-determinant term.
    pub direct_terms: Vec<(SubjectId, Vec<f64>)>,
    /// Summed over the evaluated subjects.
    pub work: crate::contracted_adjoint::ContractedWork,
}

/// The implicit-adjoint `LaplaceContinuous` gradient realized for networks (issue #103,
/// `docs/neural-networks.md`): every subject's adjoint on the plan's [`network reduction`], whose
/// carrier holds each call output's perturbation instead of the weights, with the weight block
/// from the network's forward-over-reverse sweep. The same gradient as
/// [`population_laplace_nll_implicit_adjoint_gradient_cached_shared`], in the same coordinates, at
/// a cost linear in the weights; `Err` names why the plan has no reduction.
///
/// [`network reduction`]: ExecutableModelPlan::network_reduction
pub fn population_laplace_nll_implicit_adjoint_gradient_network_reverse(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<
    std::result::Result<PopulationLaplaceAdjointGradient, mantra_model::networks::NotReducible>,
> {
    let reduction = match model.network_reduction()? {
        Ok(reduction) => reduction,
        Err(why) => return Ok(Err(why)),
    };
    let reduced = &reduction.plan;
    crate::subject_axis::refuse_uncovered_joint_pass(reduced, policy)?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(reduced)?;
    let context = NetworkWeightContext {
        original: model,
        reduction: &reduction,
    };
    let reduced_fixed = reduced.fixed_parameter_ids.len();
    let remap = |reduced_values: &[f64], weights: &[f64]| -> Vec<f64> {
        let mut out: Vec<f64> = reduction
            .kept
            .iter()
            .enumerate()
            .map(|(i, kept)| kept.map_or(weights[i], |j| reduced_values[j]))
            .collect();
        out.extend_from_slice(&reduced_values[reduced_fixed..]);
        out
    };
    let evaluate_all = || {
        mantra_exec::map(
            mantra_exec::Axis::Subject,
            &population.subjects,
            |subject| {
                let subject_id = subject.subject.clone();
                let result = adjoint_gradient_without_omega_reads(
                    reduced,
                    subject,
                    policy,
                    &precomputed,
                    cache,
                    None,
                    Some(&context),
                    GradingPolicy::Gradient,
                )
                .and_then(|(gradient, weights)| {
                    let weights = weights.ok_or_else(|| {
                        MantraError::Numerical("network_reverse returned no weight block".into())
                    })?;
                    let stop_gradient = remap(&gradient.stop_gradient, &weights.stop);
                    let ebe_sensitivity_correction =
                        remap(&gradient.ebe_sensitivity_correction, &weights.correction);
                    let total = stop_gradient
                        .iter()
                        .zip(&ebe_sensitivity_correction)
                        .map(|(stop, correction)| stop + correction)
                        .collect();
                    debug_assert_eq!(stop_gradient.len(), theta_dim);
                    Ok(SubjectLaplaceAdjointGradient {
                        gradient: total,
                        stop_gradient,
                        ebe_sensitivity_correction,
                        ..gradient
                    })
                });
                (subject_id, result)
            },
        )
    };
    let results =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    assemble_population_laplace_adjoint_gradient(
        model, population, &names, theta_dim, policy, results,
    )
    .map(Ok)
}

/// Shared post-dispatch assembly for [`population_laplace_nll_implicit_adjoint_gradient_cached`]
/// and its batched sibling [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`]
/// (issue #229): identical to that function's own body, factored out so a batched multi-population
/// dispatch cannot silently diverge from the single-population path.
pub(crate) fn assemble_population_laplace_adjoint_gradient(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    names: &[String],
    theta_dim: usize,
    policy: &RuntimePolicy,
    results: Vec<(SubjectId, Result<SubjectLaplaceAdjointGradient>)>,
) -> Result<PopulationLaplaceAdjointGradient> {
    let (accepted, failed_subjects) = crate::subject_axis::settle(
        results,
        policy,
        "implicit-adjoint gradient evaluation",
        population.subjects.len(),
        |_, error| error,
    )?;
    let accepted: Vec<SubjectLaplaceAdjointGradient> =
        accepted.into_iter().map(|(_, value)| value).collect();

    let order = policy.execution.reduction();
    let mut values = Accumulator::vector(order, theta_dim);
    let mut stop_values = Accumulator::vector(order, theta_dim);
    let mut correction = Accumulator::vector(order, theta_dim);
    let mut contributions = Vec::with_capacity(accepted.len());
    let mut subjects = Vec::with_capacity(accepted.len());
    let mut unconverged_subjects = Vec::new();
    let mut damped_subjects = Vec::new();
    let mut max_residual = 0.0_f64;
    for result in accepted {
        values.add_slice(&result.gradient[..theta_dim]);
        stop_values.add_slice(&result.stop_gradient[..theta_dim]);
        correction.add_slice(&result.ebe_sensitivity_correction[..theta_dim]);
        max_residual = max_residual.max(result.adjoint_solve_relative_residual);
        if !result.converged {
            unconverged_subjects.push(result.subject.clone());
        }
        if result.eta_hessian_damping > 0.0 {
            damped_subjects.push(result.subject.clone());
        }
        contributions.push(SubjectGradientContribution {
            subject: result.subject.clone(),
            values: result.gradient.clone(),
        });
        subjects.push(result);
    }
    let (values, stop_values, correction) =
        (values.finish(), stop_values.finish(), correction.finish());
    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationLaplaceNllGradientViaImplicitAdjoint,
            parameters: names.to_vec(),
            chart: "parameter-domain charts (fixed effects); log-positive (residual parameters); log-cholesky (Omega)".into(),
            expectation: "none - exact total derivative of the full laplace_nll objective at the realized data and current theta".into(),
            random_effect_treatment: "conditional modes differentiated exactly through one adjoint solve per subject; Laplace log-determinant included; no d(eta_hat)/d(theta) matrix or population Hessian formed".into(),
            observation_model: crate::observation_model_label(model),
            censoring_treatment: "BLQ/M3 likelihood contribution included via the declared conditional likelihood; not separately decomposed by record for this profiled gradient".into(),
            missing_treatment: "missing and excluded observations contribute zero likelihood directly while dose events retain their downstream prediction effects".into(),
            values,
        },
        subjects: contributions,
    };
    Ok(PopulationLaplaceAdjointGradient {
        total_subjects: population.subjects.len(),
        evaluated_subjects: subjects.len(),
        failed_subjects,
        gradient,
        stop_values,
        ebe_sensitivity_correction: correction,
        max_adjoint_solve_relative_residual: max_residual,
        unconverged_subjects,
        damped_subjects,
        subjects,
    })
}

/// Same per-subject computation as [`population_laplace_nll_implicit_adjoint_gradient_cached`],
/// but over several independent replicate populations in **one** rayon dispatch instead of one
/// dispatch per population (issue #229: a caller looping over many replicates and calling the
/// single-population function once per replicate pays that many separate dispatch/join overheads
/// for what may be a small per-population subject count — the fixed cost of scheduling then
/// dominates over the actual work). `cache` applies identically to every replicate; every existing
/// caller of this pattern (`monte_carlo_score_information`) already passes `None`, since
/// independent Monte Carlo replicates share no warm-start state.
pub fn population_laplace_nll_implicit_adjoint_gradient_batched_cached(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    cache: Option<&SubjectModeCache>,
) -> Result<Vec<Result<PopulationLaplaceAdjointGradient>>> {
    mantra_engine::reject_population_mixture_for_laplace_derivatives(
        model,
        "population_laplace_nll_implicit_adjoint_gradient_batched_cached",
    )?;
    crate::subject_axis::refuse_uncovered_joint_pass(model, policy)?;
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;

    // Population-major, subject-minor: the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (p_idx, population) in populations.iter().enumerate() {
        for s_idx in 0..population.subjects.len() {
            work.push((p_idx, s_idx));
        }
    }
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Subject, &work, |&(p_idx, s_idx)| {
            let subject = &populations[p_idx].subjects[s_idx];
            let subject_id = subject.subject.clone();
            let result = subject_laplace_implicit_adjoint_gradient_with_precomputed_cached(
                model,
                subject,
                policy,
                &precomputed,
                cache,
            );
            (p_idx, subject_id, result)
        })
    };
    let results = mantra_engine::prepared::region_over(
        populations
            .iter()
            .map(|population| population.subjects.as_slice()),
        policy.num_threads,
        evaluate_all,
    )?;

    // Rayon's indexed `collect` preserves input order, so this is a plain partition by
    // population index, not a resort -- it reproduces exactly what calling the single-population
    // dispatch once per population, in population order, would give.
    let mut per_population: Vec<Vec<(SubjectId, Result<SubjectLaplaceAdjointGradient>)>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, subject_id, result) in results {
        per_population[p_idx].push((subject_id, result));
    }

    Ok(per_population
        .into_iter()
        .zip(populations)
        .map(|(results, population)| {
            assemble_population_laplace_adjoint_gradient(
                model, population, &names, theta_dim, policy, results,
            )
        })
        .collect())
}

/// Issue #154: `evaluate_subject_seeded`'s `converged` flag must not be silently discarded by
/// these closures — everything below forces genuine non-convergence via a `eta_max_iterations: 1`
/// policy (verified empirically to leave the mode search's gradient norm well above tolerance on
/// this fixture, not assumed) and checks it is flagged rather than trusted.
/// Rejects a plan with a free `omega` cell read at a derivative producer that does not fold it
/// (issue #97, stage 3): its gradient would silently omit `d(prediction)/d(omega)`.
pub(crate) fn reject_omega_cell_reads(
    model: &ExecutableModelPlan,
    entry_point: &str,
) -> Result<()> {
    if model.free_omega_cell_reads().is_empty() {
        return Ok(());
    }
    Err(mantra_types::MantraError::Unsupported(format!(
        "{entry_point} does not differentiate through an omega leaf (issue #97): the Laplace \
gradient/Hessian closures fold it; this entry point does not"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::compile_events;
    use mantra_model::{load_model_package, EtaOptimizerMode};

    /// Issue #476: a `generic_ode`'s equations and its solver's matrices count. Fails under the
    /// estimate that read the parameters alone, which let a 33-state network ask for tens of
    /// gigabytes.
    #[test]
    fn an_oversized_solve_is_refused_where_its_parameters_alone_would_pass() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/generic_ode_multi_route.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let policy = RuntimePolicy::default();
        let (states, operations) = model.ode_tape_size().unwrap();
        assert!(states > 0 && operations > 0);
        let definitions = model.model.individual_parameters.len();
        let alone = |p: usize| {
            let entries = GradingPolicy::Hessian.carrier_entries(p, 4, p);
            (entries * 8 * (p + definitions + 64)) as u64
        };
        // The widest carrier the parameters alone would let through.
        let p = (1..)
            .take_while(|&p| alone(p) <= FULL_CLOSURE_SUBJECT_BYTES_LIMIT)
            .last()
            .unwrap();
        let error =
            reject_oversized_closure(&model, &[(p, p)], laplace_joint_pass(&model, &policy))
                .unwrap_err()
                .to_string();
        assert!(error.contains("for the solver"), "{error}");
        assert!(!error.contains("network"), "{error}");
        reject_oversized_closure(&model, &[(12, 12)], laplace_joint_pass(&model, &policy)).unwrap();
    }

    /// Issue #103: the full closure is refused by name where a subject's pass would hold more than
    /// its fixed limit, and runs below it. The estimate is the structural carrier's exact size
    /// times the plan's individual definitions.
    #[test]
    fn an_oversized_full_closure_is_refused_by_name() {
        let model = load_model_package(include_bytes!(
            "../../../fixtures/neural_covariate.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let policy = RuntimePolicy::default();
        let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
        let shapes = laplace_literal_shapes(&model, &precomputed).unwrap();
        reject_oversized_closure(&model, &shapes, laplace_joint_pass(&model, &policy)).unwrap();
        // The same plan with the structural carrier of a network of about 400 weights.
        let (dimension, theta) = (403, 400);
        let entries = GradingPolicy::Hessian.carrier_entries(dimension, 4, theta) as u64;
        let definitions = theta as u64 + model.model.individual_parameters.len() as u64 + 64;
        let error = reject_oversized_closure(
            &model,
            &[(dimension, theta)],
            laplace_joint_pass(&model, &policy),
        )
        .unwrap_err()
        .to_string();
        assert!(entries * 8 * definitions > FULL_CLOSURE_SUBJECT_BYTES_LIMIT);
        assert!(
            error.contains("FULL_CLOSURE_SUBJECT_BYTES_LIMIT"),
            "{error}"
        );
        assert!(error.contains(&format!("{entries} entries")), "{error}");
        // The estimate is the size of the carrier the pass builds.
        let built = HigherOrderDual::<f64>::dimension_zeros_graded(
            dimension,
            4,
            GradingPolicy::Hessian.tensor3_grading(theta),
            GradingPolicy::Hessian.tensor4_grading(theta),
        );
        assert_eq!(
            entries as usize,
            1 + built.d1.len()
                + dimension * dimension
                + built.d3.packed_len()
                + built.d4.packed_len()
        );
    }

    /// Issue #103: building every literal of the closure's pass in its carriers' graded shape
    /// (`laplace_literal_shapes`) changes no number. A literal is otherwise dense and of full
    /// order, which at a few hundred network weights took more memory than the machine had. Held
    /// bit for bit on a network, a plain model, a model reading Omega cells and a FREM model, at
    /// the fourth-order (exact log-determinant) and third-order passes.
    #[test]
    fn graded_literals_leave_the_laplace_closure_bit_for_bit() {
        let cases: [(&[u8], &[u8]); 4] = [
            (
                include_bytes!("../../../fixtures/neural_covariate.model.json"),
                include_bytes!("../../../fixtures/neural_covariate.events.json"),
            ),
            (
                include_bytes!("../../../validation/basic/fixtures/simple_initial.model.json"),
                include_bytes!("../../../validation/basic/fixtures/simple_population.events.json"),
            ),
            (
                include_bytes!(
                    "../../../validation/linear_algebra/fixtures/marginal_initial.model.json"
                ),
                include_bytes!(
                    "../../../validation/linear_algebra/fixtures/population_seed1.events.json"
                ),
            ),
            (
                include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json"),
                include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json"),
            ),
        ];
        for (index, (model_bytes, events_bytes)) in cases.into_iter().enumerate() {
            let document = mantra_data::load_event_document(events_bytes)
                .unwrap()
                .document;
            let population = mantra_data::compile_event_document(&document).unwrap();
            let model = mantra_engine::frem::bind_frem_declarations(
                load_model_package(model_bytes)
                    .unwrap()
                    .package
                    .compile()
                    .unwrap(),
                &population.declarations,
            )
            .unwrap();
            let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
            let literals = laplace_literal_shapes(&model, &precomputed).unwrap();
            for logdet in [LogDetHessianModel::Exact, LogDetHessianModel::Excluded] {
                let policy = RuntimePolicy {
                    logdet_hessian: logdet,
                    ..RuntimePolicy::default()
                };
                for subject in population.subjects.iter().take(3) {
                    let closure = |literals: &[(usize, usize)]| {
                        crate::subject_axis::in_turn(
                            subject,
                            &policy,
                            crate::subject_axis::JointPass {
                                literals,
                                ..laplace_joint_pass(&model, &policy)
                            },
                            |subject| {
                                laplace_at_mode(
                                    &model,
                                    subject,
                                    &policy,
                                    &precomputed,
                                    None,
                                    Some(laplace_joint_pass(&model, &policy)),
                                )
                            },
                            |_, held, higher| {
                                laplace_closure_at_mode(held, &policy, &precomputed, &higher)
                            },
                        )
                        .unwrap()
                    };
                    let (graded, dense) = (closure(&literals), closure(&[]));
                    assert_eq!(graded.gradient, dense.gradient, "case {index} {logdet:?}");
                    assert_eq!(graded.hessian, dense.hessian, "case {index} {logdet:?}");
                    assert_eq!(
                        graded.eta_theta_sensitivity, dense.eta_theta_sensitivity,
                        "case {index} {logdet:?}"
                    );
                }
            }
        }
    }

    fn generic_ode_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json");
        let model = load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
        let document = mantra_data::load_event_document(events_bytes)
            .unwrap()
            .document;
        let population = compile_events(&document.records).unwrap();
        (model, population)
    }

    /// Same dynamics/dosing as [`generic_ode_fixture`], but with a second lognormal random
    /// effect on `V1` correlated with `ETA_CL` (correlation 0.4) — the only fixture in this
    /// module that combines a `generic_ode` (adaptive-solver) structural component with a
    /// nonzero eta_hessian[k][l], k != l cross-eta block (issue #21 round 2's coverage gap).
    fn generic_ode_correlated_etas_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model_bytes =
            include_bytes!("../../../fixtures/two_compartment_iv_bolus_correlated_etas.model.json");
        let model = load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_bytes = include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json");
        let document = mantra_data::load_event_document(events_bytes)
            .unwrap()
            .document;
        let population = compile_events(&document.records).unwrap();
        (model, population)
    }

    /// A one-compartment IV model whose `CL_i` reads `covariate("WT")` (issue #60, Stage 1),
    /// with a 3-subject population declaring a different weight per subject. Used to check the
    /// implicit-function-theorem closure and implicit-adjoint gradient paths agree with each
    /// other on a covariate-reading model — a wrong implementation that resolved the wrong
    /// subject's covariate (or none at all) for either path would make them disagree.
    fn covariate_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        use mantra_data::{
            CanonicalEventDocument, CovariateDeclaration, DeclaredValueType, EventKind,
            EventRecord, MissingnessDeclaration, SeriesValue,
        };
        use mantra_model::{
            AdministrationRoute, Expression, IndividualParameter, ObservationLikelihood,
            ParameterDomain, ParameterRole, PopulationParameter, PredictionSource,
            RandomEffectBlock, ScientificModel, SemanticId, StructuralComponent, Unit,
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M-covariate".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                level: Default::default(),
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL".into()), SemanticId("ETA_V".into())],
                covariance: vec![vec![0.09, 0.0], vec![0.0, 0.09]],
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Pow {
                                base: Box::new(Expression::Divide {
                                    numerator: Box::new(Expression::Covariate {
                                        id: SemanticId("WT".into()),
                                    }),
                                    denominator: Box::new(Expression::Constant { value: 70.0 }),
                                }),
                                exponent: Box::new(Expression::Constant { value: 0.75 }),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("V".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: SemanticId("ETA_V".into()),
                                }),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![mantra_model::Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        let plan = model.compile().unwrap();

        let mut records = Vec::new();
        let mut row = 0;
        for (subject, weight) in [("s1", 50.0), ("s2", 70.0), ("s3", 100.0)] {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(subject.into()),
                time: 0.0,
                order: Some(0),
                source_row: row,
                event: EventKind::Dose {
                    administration: mantra_data::DoseAdministration::Iv,
                    amount: Some(100.0),
                    rate: None,
                    duration: None,
                    lag: None,
                    bioavailability: None,
                    tags: std::collections::BTreeMap::new(),
                },
            });
            row += 1;
            for time in [0.5, 1.0, 2.0, 4.0] {
                records.push(EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId(subject.into()),
                    time,
                    order: None,
                    source_row: row,
                    event: EventKind::Observation {
                        value: 5.0 * math::exp(-0.2 * math::powf(weight / 70.0f64, 0.75) * time),
                    },
                });
                row += 1;
            }
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId(subject.into()),
                time: 0.0,
                order: None,
                source_row: row,
                event: EventKind::CovariateValue {
                    covariate: "WT".into(),
                    value: Some(SeriesValue::Number(weight)),
                    missing: None,
                },
            });
            row += 1;
        }
        let document = CanonicalEventDocument {
            record_values: Default::default(),
            unit_definitions: None,
            resets: None,
            model_infusions: Vec::new(),
            timeline: None,
            measured_covariates: Vec::new(),
            schema_version: mantra_data::EVENTS_SCHEMA.into(),
            units: None,
            series: Vec::new(),
            dose_tags: Vec::new(),
            summary_statistics: Vec::new(),
            covariates: vec![CovariateDeclaration {
                id: "WT".into(),
                value: DeclaredValueType::Numeric {
                    unit: "kg".into(),
                    lower: Some(1.0),
                    upper: Some(400.0),
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            records,
        };
        let population = mantra_data::compile_event_document(&document).unwrap();
        (plan, population)
    }

    #[test]
    fn population_laplace_ift_closure_and_adjoint_gradient_agree_on_a_covariate_reading_model() {
        let (model, population) = covariate_fixture();
        let policy = RuntimePolicy::default();
        let (closure_gradient, _hessian, unconverged, _damped) =
            population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
                &model,
                &population,
                &policy,
                None,
            )
            .unwrap();
        assert!(unconverged.is_empty());
        let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        assert_eq!(
            closure_gradient.gradient.values.len(),
            adjoint.gradient.gradient.values.len()
        );
        for (closure_value, adjoint_value) in closure_gradient
            .gradient
            .values
            .iter()
            .zip(&adjoint.gradient.gradient.values)
        {
            assert!(
                (closure_value - adjoint_value).abs() < 1e-6 * closure_value.abs().max(1.0),
                "closure={closure_value}, adjoint={adjoint_value}"
            );
        }
    }

    /// `EtaOptimizerMode::FisherScoring`, not `RuntimePolicy::default()`'s `DampedNewton`: this
    /// fixture's own conditional mode does not converge under `DampedNewton` even with a normal
    /// iteration budget (the same reason `laplace_hessian_vector.rs`'s own fixture helper picks
    /// `FisherScoring`) — using it here isolates "unconverged because the iteration budget was
    /// cut to 1" as the only variable between this baseline and [`unconverged_policy`].
    fn converged_policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_optimizer: EtaOptimizerMode::FisherScoring,
            ..RuntimePolicy::default()
        }
    }

    fn unconverged_policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_max_iterations: 1,
            ..converged_policy()
        }
    }

    /// Issue #256 gate A: `LogDetHessianModel::Excluded` drops exactly `0.5 d2 log|H_i|`. The gradient
    /// (which reads only the narrow Gradient-graded jet) is unchanged, and the Hessian is the profiled
    /// conditional-NLL Hessian the closure starts from, so it differs from the exact one by the
    /// log-determinant curvature and by nothing else.
    #[test]
    fn excluded_logdet_hessian_keeps_the_gradient_and_drops_exactly_the_logdet_curvature() {
        for (model, population) in [generic_ode_fixture(), generic_ode_correlated_etas_fixture()] {
            let exact = converged_policy();
            let cheap = RuntimePolicy {
                logdet_hessian: LogDetHessianModel::Excluded,
                ..converged_policy()
            };
            let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
            for subject in &population.subjects {
                let full = subject_laplace_implicit_function_theorem_closure_with_precomputed(
                    &model,
                    subject,
                    &exact,
                    &precomputed,
                )
                .unwrap();
                let excluded = subject_laplace_implicit_function_theorem_closure_with_precomputed(
                    &model,
                    subject,
                    &cheap,
                    &precomputed,
                )
                .unwrap();
                // The conditional closure the Laplace one builds on, in the basis that moves with
                // Omega's chart (issue #278): the profiled `f + 0.5 w'w`. The public conditional
                // closure eliminates in the plan's factor, and the two profiles agree only to the
                // mode's own tolerance (their second-order blocks differ by terms that carry the
                // latent gradient, zero at an exact mode).
                let (base, _) =
                    conditional_closure_in(&model, subject, &exact, &precomputed, None, true, None)
                        .unwrap();
                // The two jets have different widths, so the adaptive stepper's shared error norm picks different
                // steps and the gradients agree to the solver tolerance (rtol 1e-8), not bit for bit.
                for (a, b) in full.gradient.iter().zip(&excluded.gradient) {
                    assert!(
                        (a - b).abs() <= 1e-7 * a.abs().max(1.0),
                        "gradient changed: exact {a}, excluded {b}"
                    );
                }
                let mut largest_dropped = 0.0f64;
                for i in 0..base.hessian.len() {
                    for j in 0..base.hessian.len() {
                        let profiled = 0.5 * (base.hessian[i][j] + base.hessian[j][i]);
                        assert!(
                            (excluded.hessian[i][j] - profiled).abs()
                                <= 1e-10 * profiled.abs().max(1.0),
                            "excluded Hessian [{i}][{j}] is not the profiled Hessian: {} vs {profiled}",
                            excluded.hessian[i][j]
                        );
                        largest_dropped = largest_dropped
                            .max((full.hessian[i][j] - excluded.hessian[i][j]).abs());
                    }
                }
                assert!(
                    largest_dropped > 1e-6,
                    "the log-determinant curvature must be non-negligible here ({largest_dropped}) or this test cannot tell the models apart"
                );
            }
        }
    }

    /// Issue #256: inside a verified-mode scope the closure and the Omega and residual metrics take the converged modes as
    /// given. For a mode the trial evaluation converged, that must not change what they return; and the scope must
    /// really be consulted (a deliberately shifted mode changes the result), or the equality proves nothing.
    /// (The solves it saves are counted by `rtr_stage_solves_bench`; telemetry is process-wide, so a parallel test run
    /// cannot count them here.)
    ///
    /// The metrics are the same bit for bit. The closure is the same to rounding, and no longer to the bit
    /// (issue #278): a verified mode comes with the coordinates its search left it in, in the basis where Omega is the
    /// identity, while the search the scope saves starts again from the latent vector and whitens it, which is the
    /// same point to an ulp of the latent vector and not of each whitened coordinate. That difference is the reason
    /// the coordinates are carried (`SubjectEvaluation::eta_whitened`).
    #[test]
    fn verified_modes_change_nothing_in_the_closure_or_the_metrics_and_are_really_consulted() {
        use mantra_engine::{evaluate_population_with_cache, SubjectModeCache};
        for (model, population) in [generic_ode_fixture(), generic_ode_correlated_etas_fixture()] {
            let policy = converged_policy();
            let mut cache = SubjectModeCache::new();
            let evaluation =
                evaluate_population_with_cache(&model, &population, &policy, Some(&cache)).unwrap();
            assert!(
                evaluation.subjects.iter().all(|s| s.converged),
                "the fixture's modes must be converged for this comparison"
            );
            cache.record_from_population(&evaluation);
            let run = |cache: &SubjectModeCache| -> Vec<Vec<f64>> {
                let (gradient, hessian, _, _) =
                    population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
                        &model,
                        &population,
                        &policy,
                        Some(cache),
                    )
                    .unwrap();
                let omega = crate::expected_information_omega_log_cholesky_metric_cached(
                    &model,
                    &population,
                    &policy,
                    1e-6,
                    Some(cache),
                )
                .unwrap();
                let residual = crate::expected_information_residual_log_positive_metric_cached(
                    &model,
                    &population,
                    &policy,
                    1e-6,
                    Some(cache),
                )
                .unwrap();
                let flat = |m: &[Vec<f64>]| -> Vec<f64> { m.iter().flatten().copied().collect() };
                vec![
                    flat(std::slice::from_ref(&gradient.gradient.values)),
                    flat(&hessian.information.values),
                    flat(&omega.values),
                    flat(&residual.values),
                ]
            };
            let without = run(&cache);
            cache.set_verified_modes(&evaluation);
            let with = run(&cache);
            cache.clear_verified_modes();
            for (index, (name, (a, b))) in
                ["gradient", "Hessian", "Omega metric", "residual metric"]
                    .iter()
                    .zip(without.iter().zip(&with))
                    .enumerate()
            {
                if index >= 2 {
                    let bits = |values: &[f64]| -> Vec<u64> {
                        values.iter().map(|v| v.to_bits()).collect()
                    };
                    assert_eq!(bits(a), bits(b), "{name} bits changed");
                    continue;
                }
                let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 1e-11 * scale,
                        "{name} changed: {x} against {y} (scale {scale})"
                    );
                }
            }
            // Consulted: a mode shifted away from the converged one must change the result.
            let mut shifted = evaluation.clone();
            for subject in &mut shifted.subjects {
                subject.eta[0] += 1e-3;
            }
            cache.set_verified_modes(&shifted);
            let moved = run(&cache);
            cache.clear_verified_modes();
            assert_ne!(
                without[0], moved[0],
                "a shifted verified mode must change the closure gradient, so the scope is really read"
            );
            // Outside a scope nothing is verified.
            assert!(population
                .subjects
                .iter()
                .all(|s| cache.verified_mode(&s.subject).is_none()));
        }
    }

    #[test]
    fn subject_ift_closure_reports_converged_true_when_it_converges() {
        let (model, population) = generic_ode_fixture();
        let subject = &population.subjects[0];
        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let closure = subject_implicit_function_theorem_closure_with_precomputed(
            &model,
            subject,
            &converged_policy(),
            &precomputed,
        )
        .unwrap();
        assert!(closure.converged);
    }

    #[test]
    fn subject_ift_closure_flags_forced_nonconvergence() {
        let (model, population) = generic_ode_fixture();
        let subject = &population.subjects[0];
        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let closure = subject_implicit_function_theorem_closure_with_precomputed(
            &model,
            subject,
            &unconverged_policy(),
            &precomputed,
        )
        .unwrap();
        assert!(
            !closure.converged,
            "eta_max_iterations: 1 should leave the mode search unconverged on this fixture"
        );
    }

    #[test]
    fn subject_ift_closure_eta_hessian_damping_is_zero_when_well_conditioned() {
        // Control for issue #143's damped Cholesky fallback: a normal, well-conditioned subject
        // must not spuriously report damping.
        let (model, population) = generic_ode_fixture();
        let subject = &population.subjects[0];
        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let closure = subject_implicit_function_theorem_closure_with_precomputed(
            &model,
            subject,
            &converged_policy(),
            &precomputed,
        )
        .unwrap();
        assert_eq!(closure.eta_hessian_damping, 0.0);
    }

    #[test]
    fn all_subjects_failed_error_preserves_real_per_subject_messages() {
        // Issue #143: before this fix, every one of this module's all-failed branches discarded
        // every per-subject `Err`'s real message via `.into_iter().flatten()`, leaving only a
        // generic "all N subjects failed" wrapper with no diagnosable cause.
        let failures = vec![
            (
                SubjectId("s1".into()),
                MantraError::Numerical("boom-one".into()),
            ),
            (
                SubjectId("s2".into()),
                MantraError::Numerical("boom-two".into()),
            ),
        ];
        let error = all_subjects_failed_error("test stage", 2, failures).to_string();
        assert!(
            error.contains("boom-one"),
            "real message for s1 missing from: {error}"
        );
        assert!(
            error.contains("boom-two"),
            "real message for s2 missing from: {error}"
        );
        assert!(error.contains("s1") && error.contains("s2"));
        assert!(error.contains("test stage"));
    }

    #[test]
    fn all_subjects_failed_error_groups_identical_messages_across_subjects() {
        // A systematic failure (e.g. every subject hitting the same ODE stiffness at an initial
        // point) should report the shared cause once with a subject count, not repeat the
        // identical line once per subject.
        let failures = vec![
            (
                SubjectId("s1".into()),
                MantraError::Numerical("shared cause".into()),
            ),
            (
                SubjectId("s2".into()),
                MantraError::Numerical("shared cause".into()),
            ),
            (
                SubjectId("s3".into()),
                MantraError::Numerical("shared cause".into()),
            ),
        ];
        let error = all_subjects_failed_error("test stage", 3, failures).to_string();
        assert_eq!(
            error.matches("shared cause").count(),
            1,
            "identical messages should be grouped, not repeated: {error}"
        );
        assert!(error.contains("3 subject(s)"));
    }

    #[test]
    fn population_laplace_ift_closure_unconverged_subjects_empty_when_it_converges() {
        let (model, population) = generic_ode_fixture();
        let (_, _, unconverged_subjects, _damped_subjects) =
            population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
                &model,
                &population,
                &converged_policy(),
                None,
            )
            .unwrap();
        assert!(unconverged_subjects.is_empty());
    }

    #[test]
    fn population_laplace_ift_closure_reports_forced_unconverged_subject() {
        let (model, population) = generic_ode_fixture();
        let (_, _, unconverged_subjects, _damped_subjects) =
            population_laplace_nll_implicit_function_theorem_closure_cached_with_unconverged(
                &model,
                &population,
                &unconverged_policy(),
                None,
            )
            .unwrap();
        assert_eq!(
            unconverged_subjects,
            vec![population.subjects[0].subject.clone()]
        );
    }

    #[test]
    fn subject_laplace_adjoint_gradient_reports_converged_true_when_it_converges() {
        let (model, population) = generic_ode_fixture();
        let subject = &population.subjects[0];
        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let result = subject_laplace_implicit_adjoint_gradient_with_precomputed(
            &model,
            subject,
            &converged_policy(),
            &precomputed,
        )
        .unwrap();
        assert!(result.converged);
    }

    #[test]
    fn subject_laplace_adjoint_gradient_flags_forced_nonconvergence() {
        let (model, population) = generic_ode_fixture();
        let subject = &population.subjects[0];
        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let result = subject_laplace_implicit_adjoint_gradient_with_precomputed(
            &model,
            subject,
            &unconverged_policy(),
            &precomputed,
        )
        .unwrap();
        assert!(!result.converged);
    }

    #[test]
    fn population_laplace_adjoint_gradient_unconverged_subjects_empty_when_it_converges() {
        let (model, population) = generic_ode_fixture();
        let result = population_laplace_nll_implicit_adjoint_gradient(
            &model,
            &population,
            &converged_policy(),
        )
        .unwrap();
        assert!(result.unconverged_subjects.is_empty());
    }

    #[test]
    fn population_laplace_adjoint_gradient_reports_forced_unconverged_subject() {
        let (model, population) = generic_ode_fixture();
        let result = population_laplace_nll_implicit_adjoint_gradient(
            &model,
            &population,
            &unconverged_policy(),
        )
        .unwrap();
        assert_eq!(
            result.unconverged_subjects,
            vec![population.subjects[0].subject.clone()]
        );
    }

    /// Same adversarial fixture as `lib.rs`'s `population_closure_captures_subject_failures_when_enabled`
    /// (one hard-failing subject, `subject-2`, mixed with two valid subjects) — reused here to
    /// exercise `population_conditional_nll_implicit_function_theorem_closure`'s `failed_subjects`
    /// accounting directly (issue #157).
    fn adversarial_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model_bytes =
            include_bytes!("../../../validation/error-handling/fixtures/oral_lognormal.model.json");
        let package = load_model_package(model_bytes).unwrap().package;
        let plan = package.compile().unwrap();

        let events_bytes = include_bytes!(
            "../../../validation/error-handling/fixtures/mixed_population.events.json"
        );
        let event_doc: mantra_data::CanonicalEventDocument =
            serde_json::from_slice(events_bytes).unwrap();
        let population = compile_events(&event_doc.records).unwrap();
        (plan, population)
    }

    /// Every subject fails, each with its own message. The first in canonical order has thousands
    /// of records, so its failure arrives long after the others'; without capture the population
    /// call must still report that subject, at every thread count. A first-to-arrive collect
    /// reports one of the later subjects whenever more than one thread runs.
    #[test]
    fn an_uncaptured_failure_is_the_first_failing_subjects_at_every_thread_count() {
        let (model, _) = adversarial_fixture();
        let mut records = Vec::new();
        let mut push = |subject: &str, time: f64, kind: &str, field: &str, value: f64| {
            let row = records.len();
            records.push(format!(
                r#"{{"subject":"{subject}","time":{time},"order":{order},"source_row":{row},"kind":"{kind}","{field}":{value}}}"#,
                order = if kind == "observation" { 2 } else { 1 },
            ));
        };
        // A prediction of zero at the dose time is not a legal lognormal prediction.
        push("a-slow", 0.0, "extravascular_dose", "amount", 100.0);
        push("a-slow", 0.0, "observation", "value", 2.0);
        for sample in 1..=6000 {
            push("a-slow", 0.01 * sample as f64, "observation", "value", 2.0);
        }
        for fast in 0..16 {
            let subject = format!("b-fast-{fast:02}");
            push(&subject, 0.0, "extravascular_dose", "amount", 100.0);
            push(&subject, 0.0, "observation", "value", 2.0);
        }
        let document: mantra_data::CanonicalEventDocument = serde_json::from_str(&format!(
            r#"{{"schema_version":"mantra.events/v1alpha1","records":[{}]}}"#,
            records.join(",")
        ))
        .unwrap();
        let population = compile_events(&document.records).unwrap();
        assert_eq!(population.subjects[0].subject.0, "a-slow");

        let failure = |threads| {
            let policy = RuntimePolicy {
                num_threads: Some(threads),
                ..RuntimePolicy::default()
            };
            population_conditional_nll_implicit_function_theorem_closure(
                &model,
                &population,
                &policy,
            )
            .unwrap_err()
            .to_string()
        };
        let serial = failure(1);
        assert!(serial.contains("a-slow"), "{serial}");
        for threads in [2, 8] {
            for _ in 0..4 {
                assert_eq!(failure(threads), serial, "{threads} threads");
            }
        }
    }

    #[test]
    fn population_conditional_nll_closure_reports_forced_failed_subject() {
        let (model, population) = adversarial_fixture();
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let (_, hessian) = population_conditional_nll_implicit_function_theorem_closure(
            &model,
            &population,
            &capture_policy,
        )
        .unwrap();
        assert_eq!(
            hessian.failed_subjects,
            vec![SubjectId("subject-2".to_string())]
        );
    }

    #[test]
    fn population_conditional_nll_closure_failed_subjects_empty_on_a_normal_run() {
        let (model, _) = adversarial_fixture();
        let events_bytes = include_bytes!(
            "../../../validation/error-handling/fixtures/mixed_population.events.json"
        );
        let event_doc: mantra_data::CanonicalEventDocument =
            serde_json::from_slice(events_bytes).unwrap();
        let filtered: Vec<_> = event_doc
            .records
            .iter()
            .filter(|record| record.subject.0 != "subject-2")
            .cloned()
            .collect();
        let valid_only_population = compile_events(&filtered).unwrap();
        let capture_policy = RuntimePolicy {
            capture_subject_failures: true,
            ..RuntimePolicy::default()
        };
        let (_, hessian) = population_conditional_nll_implicit_function_theorem_closure(
            &model,
            &valid_only_population,
            &capture_policy,
        )
        .unwrap();
        assert!(hessian.failed_subjects.is_empty());
    }

    /// The log-determinant fixtures for the finite-difference oracles below: the closed-form
    /// `simple_initial` package (3 etas, diagonal Omega, combined residual), the `generic_ode`
    /// two-compartment fixture (1 eta — no cross-eta block exists here), and a second
    /// `generic_ode` two-compartment variant with 2 correlated etas (`ETA_CL`/`ETA_V1`,
    /// correlation 0.4) — the only fixture here that exercises `subject_half_logdet_jet_at`'s
    /// `eta_hessian[k][l]`, k != l cross-eta block together with an ODE-sensitivity structural
    /// component (issue #21 round 2's coverage gap: previously that block was only checked
    /// against a closed-form kernel). Each fixture is evaluated at an off-mode `eta` so nothing
    /// cancels the way it does at `eta_hat`.
    /// Each fixture carries the tolerance to which two *separately integrated* joint jets (the
    /// third-order and the fourth-order pass) agree on shared slots: exact for the closed-form
    /// kernel, the adaptive `generic_ode` solver's tolerance otherwise (the same convention as
    /// `laplace_hessian_vector.rs`'s `joint_fixtures`).
    fn logdet_fixtures() -> Vec<(
        &'static str,
        ExecutableModelPlan,
        mantra_data::SubjectEvents,
        Vec<f64>,
        RuntimePolicy,
        f64,
    )> {
        let mut out = Vec::new();
        let (model, population) = {
            let model = load_model_package(include_bytes!(
                "../../../validation/basic/fixtures/simple_initial.model.json"
            ))
            .unwrap()
            .package
            .compile()
            .unwrap();
            let document = mantra_data::load_event_document(include_bytes!(
                "../../../validation/basic/fixtures/simple_population.events.json"
            ))
            .unwrap()
            .document;
            (model, compile_events(&document.records).unwrap())
        };
        // Off the mode by a fixed offset per component, but near enough that `H_etaeta` stays
        // positive definite (the log-determinant's derivatives are only meaningful there).
        let off_mode = |model: &ExecutableModelPlan,
                        subject: &mantra_data::SubjectEvents,
                        policy: &RuntimePolicy|
         -> Vec<f64> {
            mantra_engine::evaluate_subject_seeded(model, subject, policy, None)
                .unwrap()
                .eta
                .iter()
                .enumerate()
                .map(|(k, e)| e + if k % 2 == 0 { 0.05 } else { -0.04 })
                .collect()
        };
        let policy = RuntimePolicy::default();
        let subject = population.subjects[1].clone();
        let eta = off_mode(&model, &subject, &policy);
        out.push(("simple_initial", model, subject, eta, policy, 1e-10));
        let (model, population) = generic_ode_fixture();
        let policy = converged_policy();
        let subject = population.subjects[0].clone();
        let eta = off_mode(&model, &subject, &policy);
        out.push((
            "two_compartment_iv_bolus",
            model,
            subject,
            eta,
            policy,
            1e-5,
        ));
        let (model, population) = generic_ode_correlated_etas_fixture();
        let policy = converged_policy();
        let subject = population.subjects[0].clone();
        let eta = off_mode(&model, &subject, &policy);
        out.push((
            "two_compartment_iv_bolus_correlated_etas",
            model,
            subject,
            eta,
            policy,
            // Empirically ~2x the single-eta fixture's noise floor (checked by hand via
            // central differences at several step sizes: non-monotonic in h, the signature of
            // adaptive-solver step-size noise rather than FD truncation) — consistent with the
            // doubled augmented sensitivity system that 2 etas (vs. 1) drives through the same
            // adaptive `generic_ode` integrator.
            5e-5,
        ));
        out
    }

    /// `subject_half_logdet_and_gradient_at`'s gradient against central differences of the
    /// value `½ log det H_etaeta` (the same function at the perturbed point) along
    /// every `theta` and `eta` coordinate. No such check existed before issue #21 round 2.
    #[test]
    fn half_logdet_gradient_matches_central_differences_of_the_value() {
        for (name, model, subject, eta, policy, fixture_tolerance) in logdet_fixtures() {
            // Central-difference-of-the-value noise for a `generic_ode` fixture's adaptive
            // solver never falls below ~1e-5 relative (the existing single-eta fixture's own
            // declared tolerance); a fixture's declared tolerance only ever widens this floor,
            // never tightens it, so the two closed-form-Omega fixtures are unaffected.
            let tolerance = fixture_tolerance.max(1e-5);
            let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
            let solver = policy.generic_ode_solver;
            let value_at = |model: &ExecutableModelPlan, eta: &[f64]| -> f64 {
                let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
                let (value, _, _, damping) =
                    subject_half_logdet_and_gradient_at(model, &subject, eta, &precomputed, solver)
                        .unwrap();
                assert_eq!(
                    damping, 0.0,
                    "{name}: H_etaeta must be positive definite at the test point"
                );
                value
            };
            let (_, theta_gradient, eta_gradient, _) =
                subject_half_logdet_and_gradient_at(&model, &subject, &eta, &precomputed, solver)
                    .unwrap();
            let theta0 = crate::test_support::joint_coordinates(&model);
            let h = 1e-4;
            for c in 0..theta0.len() {
                let mut plus = theta0.clone();
                plus[c] += h;
                let mut minus = theta0.clone();
                minus[c] -= h;
                let fd = (value_at(
                    &crate::test_support::model_at_joint_coordinates(&model, &plus),
                    &eta,
                ) - value_at(
                    &crate::test_support::model_at_joint_coordinates(&model, &minus),
                    &eta,
                )) / (2.0 * h);
                assert!(
                    (theta_gradient[c] - fd).abs() < tolerance * fd.abs().max(1.0),
                    "{name}: d(logdet)/d(theta_{c}) exact {} vs fd {fd}",
                    theta_gradient[c]
                );
            }
            for a in 0..eta.len() {
                let mut plus = eta.clone();
                plus[a] += h;
                let mut minus = eta.clone();
                minus[a] -= h;
                let fd = (value_at(&model, &plus) - value_at(&model, &minus)) / (2.0 * h);
                assert!(
                    (eta_gradient[a] - fd).abs() < tolerance * fd.abs().max(1.0),
                    "{name}: d(logdet)/d(eta_{a}) exact {} vs fd {fd}",
                    eta_gradient[a]
                );
            }
        }
    }

    /// Issue #210: with a held structural parameter (Ka), `subject_half_logdet_and_gradient_at`'s
    /// `theta_gradient` must (a) actually shrink to `free_len + m` — strictly shorter than the
    /// unheld `p_full + r_full + m` — rather than silently keeping the held coordinate's slot, and
    /// (b) its surviving entries must still match central differences of the log-determinant value
    /// along each *free* coordinate. A plausible wrong implementation that iterated
    /// `free_theta_prefix_positions` for the loop bound but still read `higher.d3` at the loop
    /// counter `c` (rather than `free_positions[c]`) would read the wrong raw tensor slot for every
    /// residual coordinate (whose raw position is offset by `p_full`, not `free_len`'s prefix) and
    /// fail the finite-difference check below, even though the length would look right.
    #[test]
    fn half_logdet_gradient_excludes_a_held_structural_parameter_and_still_matches_finite_differences(
    ) {
        let model = load_model_package(include_bytes!(
            "../../../validation/basic/fixtures/simple_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let document = mantra_data::load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap()
        .document;
        let population = compile_events(&document.records).unwrap();
        let ka_id = model
            .model
            .parameters
            .iter()
            .find(|p| p.id.0 == "Ka")
            .unwrap()
            .id
            .clone();
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::Parameter { id: ka_id },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&model.model, &request).unwrap();
        let model = model.with_held_parameters(&held).unwrap();

        let policy = RuntimePolicy::default();
        let solver = policy.generic_ode_solver;
        let subject = population.subjects[1].clone();
        let eta: Vec<f64> = mantra_engine::evaluate_subject_seeded(&model, &subject, &policy, None)
            .unwrap()
            .eta
            .iter()
            .enumerate()
            .map(|(k, e)| e + if k % 2 == 0 { 0.05 } else { -0.04 })
            .collect();

        let full_len =
            model.declared_fixed_parameter_ids().len() + model.residual_parameter_count();
        let free_len =
            model.free_fixed_parameter_ids().len() + model.free_residual_parameter_ids().len();
        assert!(free_len < full_len, "fixture must actually hold something");

        let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
        let m = precomputed.m;
        let (_, theta_gradient, _, damping) =
            subject_half_logdet_and_gradient_at(&model, &subject, &eta, &precomputed, solver)
                .unwrap();
        assert_eq!(
            damping, 0.0,
            "H_etaeta must be positive definite at the test point"
        );
        assert_eq!(
            theta_gradient.len(),
            free_len + m,
            "held Ka must be excluded from theta_gradient, not merely zeroed"
        );

        // Finite-difference cross-check along every free fixed/residual coordinate (Ka excluded by
        // construction). Fixed and residual charts are perturbed separately, offset in
        // `theta_gradient` exactly like `free_theta_prefix_positions`: free fixed positions first,
        // then free residual.
        let value_at = |model: &ExecutableModelPlan| -> f64 {
            let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
            let (value, _, _, damping) =
                subject_half_logdet_and_gradient_at(model, &subject, &eta, &precomputed, solver)
                    .unwrap();
            assert_eq!(damping, 0.0);
            value
        };
        let h = 1e-4;
        let free_fixed_len = model.free_fixed_parameter_ids().len();
        let free_fixed0 = model.free_fixed_coordinates();
        for c in 0..free_fixed_len {
            let mut plus = free_fixed0.clone();
            plus[c] += h;
            let mut minus = free_fixed0.clone();
            minus[c] -= h;
            let fd = (value_at(&model.with_free_fixed_coordinates(&plus).unwrap())
                - value_at(&model.with_free_fixed_coordinates(&minus).unwrap()))
                / (2.0 * h);
            assert!(
                (theta_gradient[c] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                "free fixed coordinate {c}: exact {} vs fd {fd}",
                theta_gradient[c]
            );
        }
        let free_residual0 = model.free_residual_log_coordinates();
        for c in 0..free_residual0.len() {
            let mut plus = free_residual0.clone();
            plus[c] += h;
            let mut minus = free_residual0.clone();
            minus[c] -= h;
            let fd = (value_at(&model.with_free_residual_log_coordinates(&plus).unwrap())
                - value_at(&model.with_free_residual_log_coordinates(&minus).unwrap()))
                / (2.0 * h);
            let out = free_fixed_len + c;
            assert!(
                (theta_gradient[out] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                "free residual coordinate {c}: exact {} vs fd {fd}",
                theta_gradient[out]
            );
        }
    }

    /// `subject_half_logdet_jet_at`'s three Hessian blocks against central differences of the
    /// exact gradient (`subject_half_logdet_and_gradient_at`) along every `theta` and `eta`
    /// coordinate, at an off-mode `eta`. Dropping the `−tr(X_x X_y)` term, the mixed
    /// `d4[[eta, eta, theta_c, eta_a]]` slot, or the Omega-Omega closed form all fail this; so
    /// does reading a slot `GradingPolicy::Hessian` does not retain (a panic in `Tensor4`).
    #[test]
    fn half_logdet_jet_blocks_match_central_differences_of_the_exact_gradient() {
        for (name, model, subject, eta, policy, jet_tolerance) in logdet_fixtures() {
            let solver = policy.generic_ode_solver;
            let gradient_at = |model: &ExecutableModelPlan, eta: &[f64]| -> (Vec<f64>, Vec<f64>) {
                let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
                let (_, theta_gradient, eta_gradient, _) =
                    subject_half_logdet_and_gradient_at(model, &subject, eta, &precomputed, solver)
                        .unwrap();
                (theta_gradient, eta_gradient)
            };
            let precomputed = OmegaPrecomputedDerivatives::new(&model.omega).unwrap();
            let jet =
                subject_half_logdet_jet_at(&model, &subject, &eta, &precomputed, solver).unwrap();
            let (theta_gradient, eta_gradient) = gradient_at(&model, &eta);
            for (c, (a, b)) in jet.theta_gradient.iter().zip(&theta_gradient).enumerate() {
                assert!((a - b).abs() < jet_tolerance * b.abs().max(1.0), "{name}: theta gradient {c} disagrees between the jet and the third-order helper: {a} vs {b}");
            }
            for (c, (a, b)) in jet.eta_gradient.iter().zip(&eta_gradient).enumerate() {
                assert!(
                    (a - b).abs() < jet_tolerance * b.abs().max(1.0),
                    "{name}: eta gradient {c} disagrees between the jet and the third-order helper: {a} vs {b}"
                );
            }
            let theta0 = crate::test_support::joint_coordinates(&model);
            let theta_dim = theta0.len();
            let q = eta.len();
            let h = 1e-4;
            let close = |exact: f64, fd: f64| (exact - fd).abs() < 2e-4 * fd.abs().max(1.0);
            // Columns of the theta-theta and theta-eta blocks: perturb theta_c.
            for c in 0..theta_dim {
                let mut plus = theta0.clone();
                plus[c] += h;
                let mut minus = theta0.clone();
                minus[c] -= h;
                let (gt_plus, ge_plus) = gradient_at(
                    &crate::test_support::model_at_joint_coordinates(&model, &plus),
                    &eta,
                );
                let (gt_minus, ge_minus) = gradient_at(
                    &crate::test_support::model_at_joint_coordinates(&model, &minus),
                    &eta,
                );
                for e in 0..theta_dim {
                    let fd = (gt_plus[e] - gt_minus[e]) / (2.0 * h);
                    assert!(
                        close(jet.theta_hessian[e][c], fd),
                        "{name}: theta_hessian[{e}][{c}] exact {} vs fd {fd}",
                        jet.theta_hessian[e][c]
                    );
                }
                for a in 0..q {
                    let fd = (ge_plus[a] - ge_minus[a]) / (2.0 * h);
                    assert!(
                        close(jet.cross[c][a], fd),
                        "{name}: cross[{c}][{a}] exact {} vs fd {fd}",
                        jet.cross[c][a]
                    );
                }
            }
            // Columns of the eta-eta block (and the cross block again, by symmetry): perturb eta_a.
            for a in 0..q {
                let mut plus = eta.clone();
                plus[a] += h;
                let mut minus = eta.clone();
                minus[a] -= h;
                let (gt_plus, ge_plus) = gradient_at(&model, &plus);
                let (gt_minus, ge_minus) = gradient_at(&model, &minus);
                for b in 0..q {
                    let fd = (ge_plus[b] - ge_minus[b]) / (2.0 * h);
                    assert!(
                        close(jet.eta_hessian[b][a], fd),
                        "{name}: eta_hessian[{b}][{a}] exact {} vs fd {fd}",
                        jet.eta_hessian[b][a]
                    );
                }
                for c in 0..theta_dim {
                    let fd = (gt_plus[c] - gt_minus[c]) / (2.0 * h);
                    assert!(
                        close(jet.cross[c][a], fd),
                        "{name}: cross[{c}][{a}] (via eta) exact {} vs fd {fd}",
                        jet.cross[c][a]
                    );
                }
            }
        }
    }

    /// Issues #98/#186: `OmegaPrecomputedDerivatives::for_omega` builds the log-Cholesky chart on
    /// the *reduced* (free-only) Omega submatrix and expands each Jacobian column/Hessian slice
    /// back to the full shape via `expand_omega_like`, rather than differentiating the full,
    /// unreduced matrix. This asserts exact, zero-tolerance structural properties chosen to catch
    /// specific plausible-wrong implementations, not just "doesn't panic": `m` must actually shrink
    /// to the free coordinate count (catches "forgot to reduce"); the replica's own diagonal row
    /// must exactly mirror its source's (catches "reduced `m` but zero-padded the replica instead
    /// of copying it"); and every cross row between source and replica must be exactly zero
    /// (catches "left a cross-term free").
    #[test]
    fn for_omega_builds_a_structurally_exact_chart_for_a_replicated_model() {
        use mantra_model::{
            AdministrationRoute, CovarianceReplicationGroup, Endpoint, Expression,
            IndividualParameter, ModelPackage, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            ScientificModel, SemanticId, StructuralComponent, Unit, MODEL_PACKAGE_SCHEMA,
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![SemanticId("ETA_CL_1".into()), SemanticId("ETA_CL_2".into())],
                covariance: vec![vec![0.02, 0.0], vec![0.0, 0.02]],
                level: Default::default(),
                same: vec![CovarianceReplicationGroup {
                    source: vec![SemanticId("ETA_CL_1".into())],
                    replicas: vec![vec![SemanticId("ETA_CL_2".into())]],
                }],
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL_1".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL_2".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
            interface: None,
        };
        let package = ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: model,
            data_bindings: Vec::new(),
            capability_requirements: Vec::new(),
            extensions: Default::default(),
        };
        let plan = package.compile().unwrap();
        assert!(
            !plan.omega_replicas.is_empty(),
            "control: model does declare replication"
        );
        assert_eq!(plan.omega_free_dimension(), 1);
        assert_eq!(plan.omega_coordinate_dimension(), 1);

        let precomputed = OmegaPrecomputedDerivatives::for_omega(&plan).unwrap();
        assert_eq!(
            precomputed.m,
            plan.omega_coordinate_dimension(),
            "chart coordinate count must shrink to the free dimension (1), not the full \
             eta_dimension()*(eta_dimension()+1)/2 (3)"
        );
        assert_eq!(
            precomputed.omega_rows, 3,
            "natural row count (q*(q+1)/2 for q=2) is unaffected by replication"
        );

        // Natural row order is (0,0), (1,0), (1,1) — source variance, cross, replica variance.
        let source_row = 0;
        let cross_row = 1;
        let replica_row = 2;
        for c in 0..precomputed.m {
            assert_eq!(
                precomputed.omega_jacobian[replica_row][c], precomputed.omega_jacobian[source_row][c],
                "replica's diagonal Jacobian column must exactly mirror its source's, coordinate {c}"
            );
            assert_eq!(
                precomputed.omega_jacobian[cross_row][c], 0.0,
                "source/replica cross-term Jacobian column must be exactly zero, coordinate {c}"
            );
            for e in 0..precomputed.m {
                assert_eq!(
                    precomputed.omega_second[replica_row][c][e],
                    precomputed.omega_second[source_row][c][e],
                    "replica's diagonal Hessian slice must exactly mirror its source's, ({c}, {e})"
                );
                assert_eq!(
                    precomputed.omega_second[cross_row][c][e], 0.0,
                    "source/replica cross-term Hessian slice must be exactly zero, ({c}, {e})"
                );
            }
        }
    }

    /// Issue #229: `population_laplace_nll_implicit_adjoint_gradient_batched_cached` dispatches
    /// several populations' subject evaluations in one rayon call instead of one call per
    /// population. Locks in the property the fix depends on: the batched call over N populations
    /// reproduces exactly what calling the single-population function N times, in order, gives --
    /// at `num_threads: None`, `Some(1)`, and `Some(4)`.
    #[test]
    fn batched_adjoint_gradient_matches_sequential_calls_across_thread_counts() {
        let (model, population) = generic_ode_fixture();
        let populations = vec![population.clone(), population.clone(), population];

        for num_threads in [None, Some(1), Some(4)] {
            let policy = RuntimePolicy {
                num_threads,
                ..RuntimePolicy::default()
            };
            let sequential: Vec<PopulationLaplaceAdjointGradient> = populations
                .iter()
                .map(|population| {
                    population_laplace_nll_implicit_adjoint_gradient_cached(
                        &model, population, &policy, None,
                    )
                    .unwrap()
                })
                .collect();
            let batched: Vec<PopulationLaplaceAdjointGradient> =
                population_laplace_nll_implicit_adjoint_gradient_batched_cached(
                    &model,
                    &populations,
                    &policy,
                    None,
                )
                .unwrap()
                .into_iter()
                .map(|result| result.unwrap())
                .collect();
            assert_eq!(sequential, batched, "num_threads = {num_threads:?}");
        }
    }

    /// Issue #81 axis 3 phase 4b: `subject_laplace_implicit_function_theorem_closure_with_
    /// precomputed`'s gradient/Hessian over `[fixed_log; residual_log]` now reflects a
    /// Subject-level residual-effect binding's contribution to the log-determinant's own
    /// `theta`-sensitivity (`conditional_nll_joint_higher_order_derivatives`'s phase-4b tensor
    /// fix), checked here against an *independent* finite-difference reconstruction of the exact
    /// Laplace value `conditional_nll(eta_hat(theta)) + 0.5*logdet(H(eta_hat(theta)))` —
    /// `evaluate_subject_seeded`'s own `laplace_nll`, re-solving the conditional mode from scratch
    /// at each perturbed `theta` rather than reusing anything internal to the closure under test.
    /// This is the check that would catch a hidden "residual has zero direct cross-dependence on
    /// the latent block" assumption anywhere in this module's own assembly (`d_h_dtheta`, `d2_eta_
    /// hat`, `total_hessian`), not just in the engine tensor `conditional_nll_joint_higher_order_
    /// derivatives` itself already unit-tests directly.
    #[test]
    fn subject_laplace_implicit_function_theorem_closure_matches_finite_differences_with_a_subject_level_binding(
    ) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA_PROP",
            "scale": "SIGMA_PROP",
            "effect": "ETA_CL"
        }]);
        let model = load_model_package(&serde_json::to_vec(&model_value).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
        let events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = compile_events(&document.records).unwrap();
        let subject = &population.subjects[0];
        let policy = converged_policy();

        let precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
        let closure = subject_laplace_implicit_function_theorem_closure_with_precomputed(
            &model,
            subject,
            &policy,
            &precomputed,
        )
        .unwrap();
        assert!(closure.converged);

        let p = model.fixed_parameter_ids.len();
        let r = model.residual_parameter_count();
        let x0 = {
            let mut v = model.fixed_log_coordinates();
            v.extend(model.residual_log_coordinates());
            v
        };
        let value_at = |x: &[f64]| -> f64 {
            let (fixed_log, residual_log) = x.split_at(p);
            debug_assert_eq!(residual_log.len(), r);
            let perturbed = model
                .with_fixed_log_coordinates(fixed_log)
                .unwrap()
                .with_residual_log_coordinates(residual_log)
                .unwrap();
            mantra_engine::evaluate_subject_seeded(&perturbed, subject, &policy, None)
                .unwrap()
                .laplace_nll
        };
        let h = 2e-4;
        let fd_gradient = |i: usize| -> f64 {
            let mut plus = x0.clone();
            plus[i] += h;
            let mut minus = x0.clone();
            minus[i] -= h;
            (value_at(&plus) - value_at(&minus)) / (2.0 * h)
        };
        let fd_hessian = |i: usize, j: usize| -> f64 {
            let hh = 4e-4;
            let mut pp = x0.clone();
            pp[i] += hh;
            pp[j] += hh;
            let mut pm = x0.clone();
            pm[i] += hh;
            pm[j] -= hh;
            let mut mp = x0.clone();
            mp[i] -= hh;
            mp[j] += hh;
            let mut mm = x0.clone();
            mm[i] -= hh;
            mm[j] -= hh;
            (value_at(&pp) - value_at(&pm) - value_at(&mp) + value_at(&mm)) / (4.0 * hh * hh)
        };

        for i in 0..(p + r) {
            let fd = fd_gradient(i);
            assert!(
                (closure.gradient[i] - fd).abs() < 5e-3 * fd.abs().max(1.0),
                "gradient[{i}]={} vs fd={fd}",
                closure.gradient[i]
            );
        }
        // The binding's own residual coordinate (`SIGMA_PROP`, index `p`) crossed with the fixed
        // `CL` coordinate (index 0) is exactly the kind of cross entry a hidden "zero direct
        // cross-dependence" shortcut would leave at (or near) zero.
        let binding_residual_index = p; // SIGMA_PROP is this endpoint's only residual parameter
        let fd_cross = fd_hessian(0, binding_residual_index);
        assert!(
            (closure.hessian[0][binding_residual_index] - fd_cross).abs()
                < 5e-2 * fd_cross.abs().max(1.0),
            "hessian[0][{binding_residual_index}]={} vs fd={fd_cross}",
            closure.hessian[0][binding_residual_index]
        );
        assert!(
            fd_cross.abs() > 1e-2,
            "cross entry is unexpectedly near zero: {fd_cross}"
        );
    }
}
