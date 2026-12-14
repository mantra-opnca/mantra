//! Exact gradient of the adaptive Gauss-Hermite population objective (issue #252).
//!
//! The objective (see `mantra_model::quadrature`) is, per subject,
//!
//! ```text
//! NLL = 1/2 ln|H| - q/2 ln(2 pi) - LSE_k g_k,      g_k = ln p_k + |x_k|^2 - Q(eta_k; theta)
//! eta_k = eta_hat(theta) + L(theta) z_k,           L L^T = Sigma = H(theta)^-1
//! ```
//!
//! The nodes move with `theta` through the conditional mode **and** through the Hessian scale, and
//! off-mode nodes have `Q_eta != 0`, so neither response may be dropped. For an outer direction
//! `c`, with `w = softmax(g)`,
//!
//! ```text
//! dNLL/dtheta_c = 1/2 tr(Sigma dH_c) + sum_k w_k [ Q_theta_c(eta_k) + Q_eta(eta_k) . d eta_k/d theta_c ]
//! d eta_k/d theta_c = S[:, c] + dL_c z_k,          S = d eta_hat / d theta = -H^-1 Q_eta_theta
//! dH_c   = Q_eta_eta_theta_c + sum_m Q_eta_eta_eta_m S[m][c]
//! dSigma = -Sigma dH Sigma,                        dL = L Phi(L^-1 dSigma L^-T)
//! ```
//!
//! `Phi` keeps the strict lower triangle and halves the diagonal. Every ingredient but the node
//! blocks is one the exact `LaplaceContinuous` closure already builds (`S` and `H` from the
//! implicit-function-theorem closure, `dH_c` from the third-order jet at the mode), so no new
//! derivative order is needed, and with one node (`z = 0`, `p = 1`, `Q_eta = 0` at the mode) the
//! formula is the Laplace closure's own envelope gradient.
//!
//! Nodes are streamed through an online log-sum-exp whose payload is the per-node total derivative
//! `D_c Q_k`, so no node state, jet or gradient is retained after it is folded in. Within a
//! subject, nodes are visited in fixed lexicographic order; subjects are reduced in canonical
//! (sorted) order, so the result is bitwise identical across thread counts.

// Dense `q x q` index algebra (Cholesky differentials, trace contractions) reads clearer indexed,
// matching the rest of this crate's closure code.
#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::prior_whitening::inverse_from_cholesky;
use mantra_engine::{reject_adaptive_quadrature_scope, SubjectModeCache};
use mantra_exec::reduce::Accumulator;
use mantra_model::{
    cholesky, inverse_of_lower, upper_triangular_factor, AgqRule, AgqSpec, ExecutableModelPlan,
    GradingPolicy, GridAnchor, GridFactor, HigherOrderDual, MarginalApproximationDeclaration,
    OnlineLogSumExp, PriorFlooredAnchor, QuadratureGrid, RuntimePolicy,
};
use mantra_types::{MantraError, Result, SubjectId};

use crate::omega_cell_fold::OmegaCellFold;
use crate::population_conditional_nll_closure::{
    free_theta_prefix_positions, mode_second_order,
    subject_implicit_function_theorem_closure_with_precomputed_cached, theta_parameter_names,
    whitened_joint_blocks_at, whitened_joint_blocks_from, whitened_joint_gradient_blocks_at,
    whitened_joint_gradient_blocks_from, JetLayout, OmegaPrecomputedDerivatives,
    PopulationGradientDecomposition, PopulationGradientKind, PopulationGradientVector,
    SubjectGradientContribution, SubjectImplicitFunctionTheoremClosure, SubjectJointBlocks,
    SubjectJointGradientBlocks, SubjectSensitivityMap,
};
use crate::{
    factorization_status, InformationKind, InformationMatrix, SubjectInformationContribution,
};

/// Which triangle a factor's own differential `A^-1 dA` lies in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Triangle {
    Lower,
    Upper,
}

/// The triangle of a symmetric matrix that a factor's differential keeps: its strict part in
/// `triangle` and half its diagonal. For a square root `A` of `Sigma` whose `A^-1 dA` is
/// triangular, `A^-1 dSigma A^-T = A^-1 dA + (A^-1 dA)^T`, so `dA = A Phi(A^-1 dSigma A^-T)`.
fn phi_of(triangle: Triangle, matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = matrix.len();
    let kept = match triangle {
        Triangle::Lower => std::cmp::Ordering::Greater,
        Triangle::Upper => std::cmp::Ordering::Less,
    };
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| match i.cmp(&j) {
                    std::cmp::Ordering::Equal => 0.5 * matrix[i][i],
                    side if side == kept => matrix[i][j],
                    _ => 0.0,
                })
                .collect()
        })
        .collect()
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, k, m) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    (0..n)
        .map(|i| {
            (0..m)
                .map(|j| (0..k).map(|l| a[i][l] * b[l][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, m) = (a.len(), a.first().map_or(0, Vec::len));
    (0..m).map(|j| (0..n).map(|i| a[i][j]).collect()).collect()
}

/// One subject's adaptive Gauss-Hermite marginal term, its exact `theta`-gradient and, on request,
/// its exact observed curvature.
pub struct SubjectAgqClosure {
    pub eta_hat: Vec<f64>,
    /// The subject's AGQ term `1/2 ln|H| - q/2 ln 2 pi - LSE_k g_k`.
    pub marginal_nll: f64,
    /// `d marginal_nll / d theta`, `[free fixed_log; free residual_log; omega_log_cholesky]`.
    pub gradient: Vec<f64>,
    /// `d^2 marginal_nll / d theta^2` (the exact realized-data observed curvature of this
    /// subject's AGQ term), when requested.
    pub hessian: Option<Vec<Vec<f64>>>,
    /// `d eta_hat / d theta`, `q x theta_dim`.
    pub eta_theta_sensitivity: Vec<Vec<f64>>,
    /// The conditional-mode search converged (the envelope assumption behind `S` holds).
    pub converged: bool,
    pub nodes: usize,
    /// The kernel passes at this subject's nodes that were offered to lane passes, and how many
    /// a lane pass computed (issue #17). Both are zero with no lanes asked for.
    pub node_passes_offered: usize,
    pub node_passes_in_lanes: usize,
}

/// `Sigma (dH_b Sigma dH_a + dH_a Sigma dH_b) Sigma - Sigma d2H_ab Sigma`: the second differential
/// of `Sigma = H^-1` in directions `a, b`.
fn inverse_second_differential(
    sigma: &[Vec<f64>],
    d_h_a: &[Vec<f64>],
    d_h_b: &[Vec<f64>],
    d2_h_ab: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let sa = mat_mul(sigma, d_h_a);
    let sb = mat_mul(sigma, d_h_b);
    let cross = mat_add(&mat_mul(&sb, &sa), &mat_mul(&sa, &sb));
    let direct = mat_mul(sigma, d2_h_ab);
    mat_mul(&mat_sub(&cross, &direct), sigma)
}

fn mat_add(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x + y).collect())
        .collect()
}

fn mat_sub(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x - y).collect())
        .collect()
}

/// The adaptive grid's node map `x_k = x_hat + A z_k` for one subject, with the exact first and
/// second theta-differentials of `A` that the gradient and Hessian carry through every node. `A`
/// depends on the conditional Hessian `H` only, so its differentials are built from `dH` and `d2H`
/// (the mode jets) and nothing else; the grid factor ([`GridFactor`]) is the one place that decides
/// how.
///
/// Both factors are a square root of `Sigma = H^-1` whose own differential `A^-1 dA` is
/// triangular, so both differentiate the same way: `dA = A Phi(A^-1 dSigma A^-T)` with
/// `dSigma = -Sigma dH Sigma`, and `d2A_ab = A Phi(A^-1 (d2Sigma_ab - dA_a dA_b^T - dA_b dA_a^T)
/// A^-T)`, `Phi` keeping the factor's triangle.
///
/// - `LowerCholeskyOfInverse`: `A = chol(H^-1)`, lower triangular.
/// - `InverseTransposeCholesky`: `A = L_H^-T`, the upper triangular square root of `H^-1`.
///
/// The map may be held in another basis of the random effects than eta, `eta = L x` with a lower
/// triangular `L` fixed at the current point (issue #280: the basis where the eta prior is the
/// identity). `H`, `dH` and `d2H` are then the conditional Hessian's in that basis and `A` is
/// `L^-1` times the eta-basis factor, so the nodes are the same nodes. For the lower factor that
/// is again the lower Cholesky factor of `H^-1` in the basis. For the transposed factor it is the
/// square root of `H^-1` that `L` makes upper triangular: no longer triangular itself, but
/// `A^-1 dA` still is, because the eta-basis factor's is and `L` is constant.
struct NodeMap {
    a: Vec<Vec<f64>>,
    a_inv: Vec<Vec<f64>>,
    sigma: Vec<Vec<f64>>,
    triangle: Triangle,
}

/// `dA/dtheta_c` for every coordinate.
struct NodeMapFirst {
    d_a: Vec<Vec<Vec<f64>>>,
}

impl NodeMap {
    /// `h_lower` is the Cholesky factor of `H` and `sigma` its inverse, both in the basis the map
    /// is held in; `basis` is that basis's `L` (`None` for eta itself).
    fn new(
        factor: GridFactor,
        h_lower: &[Vec<f64>],
        sigma: &[Vec<f64>],
        basis: Option<&[Vec<f64>]>,
        subject: &SubjectId,
    ) -> Result<Self> {
        match factor {
            GridFactor::LowerCholeskyOfInverse => {
                let a = cholesky(sigma).map_err(|error| {
                    MantraError::Numerical(format!(
                        "lower Cholesky factor of the inverse conditional Hessian of subject {}: {error}",
                        subject.0
                    ))
                })?;
                let a_inv = inverse_of_lower(&a);
                Ok(Self {
                    a,
                    a_inv,
                    sigma: sigma.to_vec(),
                    triangle: Triangle::Lower,
                })
            }
            GridFactor::InverseTransposeCholesky => {
                let failed = |error: MantraError| {
                    MantraError::Numerical(format!(
                        "upper triangular factor of the inverse conditional Hessian of subject {}: {error}",
                        subject.0
                    ))
                };
                let a = match basis {
                    None => upper_triangular_factor(sigma).map_err(failed)?,
                    Some(lower) => {
                        // The eta-basis `H^-1 = L Sigma L^T`, its upper factor, and that factor
                        // back in the basis, a column at a time.
                        let latent = mat_mul(&mat_mul(lower, sigma), &transpose(lower));
                        let q = latent.len();
                        let symmetric: Vec<Vec<f64>> = (0..q)
                            .map(|i| {
                                (0..q)
                                    .map(|j| 0.5 * (latent[i][j] + latent[j][i]))
                                    .collect()
                            })
                            .collect();
                        let upper = upper_triangular_factor(&symmetric).map_err(failed)?;
                        mat_mul(&inverse_of_lower(lower), &upper)
                    }
                };
                // `A A^T = H^-1`, so `A^-1 = A^T H`.
                let h = mat_mul(h_lower, &transpose(h_lower));
                let a_inv = mat_mul(&transpose(&a), &h);
                Ok(Self {
                    a,
                    a_inv,
                    sigma: sigma.to_vec(),
                    triangle: Triangle::Upper,
                })
            }
        }
    }

    fn matrix(&self) -> &[Vec<f64>] {
        &self.a
    }

    /// `A Phi(A^-1 M A^-T)` for a symmetric `M`.
    fn differential(&self, symmetric: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let inner = mat_mul(&mat_mul(&self.a_inv, symmetric), &transpose(&self.a_inv));
        mat_mul(&self.a, &phi_of(self.triangle, &inner))
    }

    fn first(&self, d_h: &[Vec<Vec<f64>>]) -> NodeMapFirst {
        NodeMapFirst {
            d_a: d_h
                .iter()
                .map(|dh| {
                    let d_sigma: Vec<Vec<f64>> = mat_mul(&mat_mul(&self.sigma, dh), &self.sigma)
                        .into_iter()
                        .map(|row| row.into_iter().map(|v| -v).collect())
                        .collect();
                    self.differential(&d_sigma)
                })
                .collect(),
        }
    }

    /// `d2A/dtheta_a dtheta_b`.
    fn second(
        &self,
        first: &NodeMapFirst,
        d_h: &[Vec<Vec<f64>>],
        a: usize,
        b: usize,
        d2_h_ab: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let d2_sigma = inverse_second_differential(&self.sigma, &d_h[a], &d_h[b], d2_h_ab);
        let outer = mat_add(
            &mat_mul(&first.d_a[a], &transpose(&first.d_a[b])),
            &mat_mul(&first.d_a[b], &transpose(&first.d_a[a])),
        );
        self.differential(&mat_sub(&d2_sigma, &outer))
    }
}

/// The subject closure at a planned grid. The mode, `S`, `H` and `h_lower` come from the exact
/// implicit-function-theorem closure the Laplace gradient uses; a damped (regularized) anchor
/// Hessian is refused, because damping would silently change the approximation.
///
/// With `with_hessian`, the exact curvature of the same finite-`n` objective is assembled too. The
/// node total second derivative `d^2 F_k / d theta_a d theta_b` of `F_k = Q(eta_k(theta), theta)` is
///
/// ```text
/// Q_ab + Q_a^eta . eta_k,b + Q_b^eta . eta_k,a + eta_k,a^T Q_eta_eta eta_k,b + Q_eta . eta_k,ab
/// eta_k,ab = d2eta_hat_ab + d2L_ab z_k
/// ```
///
/// needing only second-order blocks at the node, and `d2eta_hat`, `d2H` (hence `d2L`) at the mode
/// from the Hessian-graded fourth-order jet the exact Laplace Hessian already uses. The
/// log-sum-exp contributes `+ sum w d2F - Cov_w(dF)`.
///
/// A plan that reads a free `omega` cell (issue #97) is differentiated with each cell promoted to
/// a fixed coordinate and folded onto the covariance chart exactly as the Laplace closure does
/// (`omega_cell_fold`): the adaptive objective is a smooth scalar `G(theta')` of the promoted
/// coordinates, so the fold is a pure chain rule on its gradient, Hessian and mode sensitivity.
#[allow(clippy::too_many_arguments)]
pub fn subject_agq_closure_cached(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    precomputed: &OmegaPrecomputedDerivatives,
    grid: &QuadratureGrid,
    rule: &AgqRule,
    spec: AgqSpec,
    cache: Option<&SubjectModeCache>,
    with_hessian: bool,
) -> Result<SubjectAgqClosure> {
    let request = AgqRequest {
        precomputed,
        grid,
        rule,
        spec,
        with_hessian,
    };
    crate::subject_axis::in_turn(
        subject,
        policy,
        agq_joint_pass(model, with_hessian),
        |subject| agq_at_mode(model, subject, policy, request, cache),
        |subject, held, higher| agq_closure_at_mode(held, subject, policy, request, &higher),
    )
}

/// What an adaptive Gauss-Hermite closure is asked for: the grid, and whether its curvature.
#[derive(Clone, Copy)]
pub(crate) struct AgqRequest<'a> {
    pub precomputed: &'a OmegaPrecomputedDerivatives,
    pub grid: &'a QuadratureGrid,
    pub rule: &'a AgqRule,
    /// The grid factor and anchor; the node count is the grid's.
    pub spec: AgqSpec,
    pub with_hessian: bool,
}

/// One subject of the adaptive Gauss-Hermite closure with its conditional mode found: everything
/// the closure computes before the joint higher-order derivative of the conditional objective at
/// that mode.
///
/// The closure is [`agq_at_mode`], that derivative, then [`agq_closure_at_mode`], as the Laplace
/// closure is three parts (`LaplaceAtMode`), so that a population can take every subject's
/// derivative together (`subject_axis::joint_passes_in_lanes`).
pub(crate) struct AgqAtMode<'a> {
    model: &'a ExecutableModelPlan,
    /// An `omega` leaf read is differentiated as a fixed coordinate and folded back (issue #97).
    fold: Option<OmegaCellFold>,
    /// The plan with this subject's declared covariate values bound, if the model reads any.
    bound: Option<ExecutableModelPlan>,
    base: SubjectImplicitFunctionTheoremClosure,
}

impl crate::subject_axis::AtJointPass for AgqAtMode<'_> {
    fn plan(&self) -> &ExecutableModelPlan {
        self.bound
            .as_ref()
            .or(self.fold.as_ref().map(|fold| &fold.plan))
            .unwrap_or(self.model)
    }

    fn eta(&self) -> &[f64] {
        &self.base.eta_hat
    }
}

/// The derivative the adaptive Gauss-Hermite closure takes at a subject's mode: third order is
/// enough for the gradient; the Hessian needs the fourth-order jet (Hessian-graded, so slots with
/// more than two theta indices are never built).
pub(crate) fn agq_joint_pass(
    model: &ExecutableModelPlan,
    with_hessian: bool,
) -> crate::subject_axis::JointPass<'_> {
    if with_hessian {
        crate::subject_axis::JointPass {
            model,
            max_order: 4,
            grading: GradingPolicy::Hessian,
            literals: &[],
        }
    } else {
        crate::subject_axis::JointPass {
            model,
            max_order: 3,
            grading: GradingPolicy::Gradient,
            literals: &[],
        }
    }
}

/// The first part of a subject's adaptive Gauss-Hermite closure: its mode and the conditional
/// blocks there, on the plan the closure is taken under.
pub(crate) fn agq_at_mode<'a>(
    model: &'a ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    request: AgqRequest<'_>,
    cache: Option<&SubjectModeCache>,
) -> Result<AgqAtMode<'a>> {
    let fold = OmegaCellFold::new(model, request.precomputed)?;
    let inner = fold.as_ref().map_or(model, |fold| &fold.plan);
    if request.with_hessian && policy.logdet_hessian != mantra_model::LogDetHessianModel::Exact {
        return Err(MantraError::Unsupported(
            "the adaptive Gauss-Hermite observed Hessian is exact by definition; the adaptive \
             curvature phase of rtr (which drops the log-determinant's second derivative) has no \
             AGQ analogue (issue #252)"
                .into(),
        ));
    }
    let base = subject_implicit_function_theorem_closure_with_precomputed_cached(
        inner,
        subject,
        policy,
        request.precomputed,
        cache,
    )?;
    // The grid and the closure's derivatives are both built on the factor of the conditional
    // Hessian in the basis where `Omega` is the identity (issue #280); it may not have been
    // damped.
    let damping = base.eta_hessian_damping;
    if damping > 0.0 {
        return Err(MantraError::Numerical(format!(
            "AdaptiveGaussHermiteContinuous needs the exact undamped conditional Hessian, but \
             subject {} is not numerically positive definite without damping {} (a regularized \
             Hessian would define a different, separately named approximation)",
            subject.subject.0, damping
        )));
    }
    let bound = mantra_engine::covariates::bind_subject_covariates(inner, subject)?;
    Ok(AgqAtMode {
        model,
        fold,
        bound,
        base,
    })
}

/// The last part of a subject's adaptive Gauss-Hermite closure: the grid's nodes around the mode
/// `held` found, from `higher`, the joint derivative of the conditional objective there. An
/// `omega` leaf read is folded back onto the covariance chart, as the Laplace closure folds it:
/// the adaptive objective is a smooth scalar of the promoted coordinates, so the fold is a pure
/// chain rule on its gradient, Hessian and mode sensitivity.
pub(crate) fn agq_closure_at_mode(
    held: &AgqAtMode<'_>,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    request: AgqRequest<'_>,
    higher: &HigherOrderDual,
) -> Result<SubjectAgqClosure> {
    let inner = agq_closure_without_omega_reads(held, subject, policy, request, higher)?;
    let Some(fold) = &held.fold else {
        return Ok(inner);
    };
    let hessian = match &inner.hessian {
        Some(hessian) => Some(fold.fold_hessian(&inner.gradient, hessian)?),
        None => None,
    };
    Ok(SubjectAgqClosure {
        eta_hat: inner.eta_hat,
        marginal_nll: inner.marginal_nll,
        gradient: fold.fold_vector(&inner.gradient)?,
        hessian,
        eta_theta_sensitivity: fold.fold_rows(&inner.eta_theta_sensitivity)?,
        converged: inner.converged,
        nodes: inner.nodes,
        node_passes_offered: inner.node_passes_offered,
        node_passes_in_lanes: inner.node_passes_in_lanes,
    })
}

fn agq_closure_without_omega_reads(
    held: &AgqAtMode<'_>,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    request: AgqRequest<'_>,
    higher: &HigherOrderDual,
) -> Result<SubjectAgqClosure> {
    use crate::subject_axis::AtJointPass;
    let AgqRequest {
        precomputed,
        grid,
        rule,
        spec,
        with_hessian,
    } = request;
    let factor = spec.grid_factor;
    let (model, base) = (held.plan(), &held.base);
    let eta_hat = base.eta_hat.clone();
    let q = eta_hat.len();
    let p_full = model.fixed_parameter_ids.len();
    let r_full = model.residual_parameter_count();
    let free_positions = free_theta_prefix_positions(model);
    let free_len = free_positions.len();
    let theta_dim = free_len + precomputed.m;
    let eta_pos = |k: usize| p_full + r_full + k;
    // Everything over the random-effect index is in the basis `eta = L z` where `Omega = L L^T`
    // is the identity (issue #280): the mode `z_hat`, its sensitivity, the conditional Hessian
    // `W = I + L^T A L` and its derivatives, the grid's node map and every node's blocks. The
    // grid is the same grid (`NodeMap`), the objective and its theta derivatives are the same
    // numbers, and no `Omega^-1` is formed. In the eta basis `dH` held `Omega^-1 (dOmega)
    // Omega^-1` and the gradient in the Omega coordinates lost accuracy as the inverse square of
    // `Omega`'s smallest eigenvalue, as the Laplace closure's did.
    let whitening = precomputed.whitening()?;
    let higher = &crate::whitened_eta::whiten_jet(higher, p_full + r_full, &whitening.lower);
    let whitened_precomputed = &whitening.derivatives;
    let z_hat = &base.whitened.z;
    let sensitivity = &base.whitened.sensitivity;
    let h_lower = &base.whitened.h_lower;

    let d_h: Vec<Vec<Vec<f64>>> = (0..theta_dim)
        .map(|c| {
            let mut matrix = vec![vec![0.0; q]; q];
            for k in 0..q {
                for l in 0..=k {
                    let direct = if c < free_len {
                        higher.d3[[eta_pos(k), eta_pos(l), free_positions[c]]]
                    } else {
                        whitened_precomputed.d1_omega_inv[c - free_len][k][l]
                    };
                    let chain: f64 = (0..q)
                        .map(|m| {
                            higher.d3[[eta_pos(k), eta_pos(l), eta_pos(m)]] * sensitivity[m][c]
                        })
                        .sum();
                    matrix[k][l] = direct + chain;
                    matrix[l][k] = direct + chain;
                }
            }
            matrix
        })
        .collect();
    let second = if with_hessian {
        Some(mode_second_order(
            &JetLayout::fixed_basis(model),
            Some(whitened_precomputed),
            higher,
            z_hat,
            sensitivity,
            h_lower,
        )?)
    } else {
        None
    };

    // The grid's anchor (`GridAnchor`). Under `PriorFloored` with an eigenvalue of `W` below one,
    // the grid, its log-determinant and their differentials are those of `W_f`, through the floor's
    // exact Daleckii-Krein differentials (`PriorFlooredAnchor`); the mode, its sensitivity and the
    // mode's own second-order quantities stay `W`'s. Otherwise `W`, its factor and its
    // differentials are used as they are, bit for bit.
    let floored = match spec.anchor {
        GridAnchor::ConditionalHessian => None,
        GridAnchor::PriorFloored => {
            let w = mat_mul(h_lower, &transpose(h_lower));
            PriorFlooredAnchor::of(&w)?
        }
    };
    let floored_lower;
    let floored_d_h;
    let floored_d2_h;
    #[allow(clippy::type_complexity)]
    let (h_lower, d_h, d2_h): (&[Vec<f64>], &[Vec<Vec<f64>>], Option<&[Vec<Vec<Vec<f64>>>]>) =
        match &floored {
            None => (
                h_lower,
                &d_h,
                second.as_ref().map(|second| second.d2_h.as_slice()),
            ),
            Some(anchor) => {
                floored_lower = cholesky(anchor.matrix()).map_err(|error| {
                    MantraError::Numerical(format!(
                        "prior-floored anchor of the conditional Hessian of subject {}: {error}",
                        subject.subject.0
                    ))
                })?;
                floored_d_h = d_h.iter().map(|dh| anchor.first(dh)).collect::<Vec<_>>();
                floored_d2_h = second.as_ref().map(|second| {
                    let mut d2_h = vec![vec![Vec::new(); theta_dim]; theta_dim];
                    for a in 0..theta_dim {
                        for b in 0..=a {
                            let value = anchor.second(&d_h[a], &d_h[b], &second.d2_h[a][b]);
                            d2_h[b][a] = value.clone();
                            d2_h[a][b] = value;
                        }
                    }
                    d2_h
                });
                (
                    floored_lower.as_slice(),
                    floored_d_h.as_slice(),
                    floored_d2_h.as_deref(),
                )
            }
        };
    let sigma = inverse_from_cholesky(h_lower)?;
    let node_map = NodeMap::new(
        factor,
        h_lower,
        &sigma,
        Some(&whitening.lower),
        &subject.subject,
    )?;
    let l = node_map.matrix();
    let first = node_map.first(d_h);
    let d_l = &first.d_a;
    // `d2A[a][b]`, symmetric in `(a, b)`.
    let d2_l: Option<Vec<Vec<Vec<Vec<f64>>>>> = d2_h.map(|d2_h| {
        let mut out = vec![vec![Vec::new(); theta_dim]; theta_dim];
        for a in 0..theta_dim {
            for b in 0..=a {
                let value = node_map.second(&first, d_h, a, b, &d2_h[a][b]);
                out[b][a] = value.clone();
                out[a][b] = value;
            }
        }
        out
    });

    // `1/2 ln|W|`. With a node's value taken as the observation NLL plus `0.5 z'z`
    // (`whitened_joint_blocks_from`), the subject's term `1/2 ln|H| - q/2 ln 2 pi - LSE_k g_k` is
    // `1/2 ln|W| - LSE_k g_k`: `ln|H| = ln|W| - ln|Omega|`, and the prior's normalizing constant
    // `1/2 ln|Omega| + q/2 ln 2 pi` that every node's conditional objective carries takes the
    // rest. Neither `ln|Omega|` is formed.
    let half_logdet: f64 = (0..q).map(|i| math::ln(h_lower[i][i])).sum();
    let trace_of = |x: &[Vec<f64>], y: &[Vec<f64>]| -> f64 {
        let mut trace = 0.0;
        for k in 0..q {
            for m in 0..q {
                trace += x[k][m] * y[m][k];
            }
        }
        trace
    };
    let half_logdet_gradient: Vec<f64> = d_h.iter().map(|dh| 0.5 * trace_of(&sigma, dh)).collect();
    let half_logdet_hessian: Option<Vec<Vec<f64>>> = d2_h.map(|d2_h| {
        let sd: Vec<Vec<Vec<f64>>> = d_h.iter().map(|dh| mat_mul(&sigma, dh)).collect();
        (0..theta_dim)
            .map(|a| {
                (0..theta_dim)
                    .map(|b| 0.5 * (trace_of(&sigma, &d2_h[a][b]) - trace_of(&sd[a], &sd[b])))
                    .collect()
            })
            .collect()
    });

    // Payload per node: `[dF (P) | d2F (P x P) | dF dF^T (P x P)]`, folded by softmax weight.
    let tt = theta_dim * theta_dim;
    let payload_len = if with_hessian {
        theta_dim + 2 * tt
    } else {
        theta_dim
    };
    let mut lse = OnlineLogSumExp::new(payload_len);
    let mut nodes = 0usize;
    let mut payload = vec![0.0; payload_len];
    // With lanes asked for (issue #17), the passes at the nodes are taken a group at a time, the
    // nodes of a group in the lanes of one pass: the subject's records are the same in every
    // lane and each lane has its own random effects. A group is as many consecutive nodes as
    // there are lanes, so the nodes are still folded in their fixed order and no more than a
    // group's blocks are held at once. The second-order passes of a Hessian and the first-order
    // passes of a gradient alike (issue #362).
    let node_lanes = if model.free_omega_cell_reads().is_empty() {
        mantra_engine::lane_passes::requested(policy)?
    } else {
        1
    };
    let (mut node_passes_offered, mut node_passes_in_lanes) = (0usize, 0usize);
    let mut points = grid.points(std::sync::Arc::new(rule.clone()));
    loop {
        let group: Vec<_> = points.by_ref().take(node_lanes).collect();
        if group.is_empty() {
            break;
        }
        // The nodes in `z`, and where they are in eta for the kernel passes.
        let zs: Vec<Vec<f64>> = group
            .iter()
            .map(|point| {
                (0..q)
                    .map(|i| z_hat[i] + (0..q).map(|j| l[i][j] * point.z[j]).sum::<f64>())
                    .collect()
            })
            .collect();
        let etas: Vec<Vec<f64>> = zs
            .iter()
            .map(|z| crate::whitened_eta::unwhiten_vector(&whitening.lower, z))
            .collect();
        let mut taken: Vec<Option<Result<SubjectJointBlocks>>> =
            group.iter().map(|_| None).collect();
        let mut taken_gradient: Vec<Option<Result<SubjectJointGradientBlocks>>> =
            group.iter().map(|_| None).collect();
        if node_lanes > 1 && !with_hessian {
            let away: Vec<usize> = (0..group.len())
                .filter(|&at| group[at].x_norm_sq != 0.0)
                .collect();
            let away_etas: Vec<&[f64]> = away.iter().map(|&at| etas[at].as_slice()).collect();
            let (joints, in_lanes) = mantra_engine::lane_passes::observation_nll_joint_gradients_at(
                model,
                subject,
                &away_etas,
                node_lanes,
                policy.generic_ode_solver,
            );
            node_passes_offered += away.len();
            node_passes_in_lanes += in_lanes;
            for (&at, joint) in away.iter().zip(joints) {
                taken_gradient[at] = Some(joint.and_then(|joint| {
                    whitened_joint_gradient_blocks_from(model, &zs[at], whitening, joint)
                }));
            }
        }
        if node_lanes > 1 && with_hessian {
            // The centre of an odd grid is the mode, whose blocks the closure already holds.
            let away: Vec<usize> = (0..group.len())
                .filter(|&at| group[at].x_norm_sq != 0.0)
                .collect();
            let away_etas: Vec<&[f64]> = away.iter().map(|&at| etas[at].as_slice()).collect();
            let (joints, in_lanes) =
                mantra_engine::lane_passes::observation_nll_joint_gradient_hessians_at(
                    model,
                    subject,
                    &away_etas,
                    node_lanes,
                    policy.generic_ode_solver,
                );
            node_passes_offered += away.len();
            node_passes_in_lanes += in_lanes;
            for (&at, joint) in away.iter().zip(joints) {
                taken[at] = Some(joint.and_then(|joint| {
                    whitened_joint_blocks_from(model, &zs[at], whitening, joint)
                }));
            }
        }
        for (((point, z_k), taken), taken_gradient) in
            group.into_iter().zip(zs).zip(taken).zip(taken_gradient)
        {
            let centre = point.x_norm_sq == 0.0;
            let (conditional_nll, u, theta_gradient, full): (
                f64,
                Vec<f64>,
                Vec<f64>,
                Option<SubjectJointBlocks>,
            ) = if with_hessian {
                let blocks = if centre {
                    base.whitened.blocks.clone()
                } else if let Some(taken) = taken {
                    taken?
                } else {
                    whitened_joint_blocks_at(
                        model,
                        subject,
                        &z_k,
                        whitening,
                        policy.generic_ode_solver,
                    )?
                };
                (
                    blocks.conditional_nll,
                    blocks.eta_gradient.clone(),
                    blocks.theta_gradient.clone(),
                    Some(blocks),
                )
            } else if centre {
                let blocks = &base.whitened.blocks;
                (
                    blocks.conditional_nll,
                    blocks.eta_gradient.clone(),
                    blocks.theta_gradient.clone(),
                    None,
                )
            } else {
                let blocks = if let Some(taken) = taken_gradient {
                    taken?
                } else {
                    whitened_joint_gradient_blocks_at(
                        model,
                        subject,
                        &z_k,
                        whitening,
                        policy.generic_ode_solver,
                    )?
                };
                (
                    blocks.conditional_nll,
                    blocks.eta_gradient,
                    blocks.theta_gradient,
                    None,
                )
            };
            if !conditional_nll.is_finite() {
                return Err(MantraError::Numerical(format!(
                    "non-finite conditional objective at quadrature node {} {:?} of subject {}",
                    point.ordinal, point.index, subject.subject.0
                )));
            }
            // `moved[c][a] = d eta_k[a] / d theta_c = S[a][c] + (dL_c z_k)[a]`
            let moved: Vec<Vec<f64>> = (0..theta_dim)
                .map(|c| {
                    (0..q)
                        .map(|a| {
                            sensitivity[a][c]
                                + (0..q).map(|b| d_l[c][a][b] * point.z[b]).sum::<f64>()
                        })
                        .collect()
                })
                .collect();
            let d_f: Vec<f64> = (0..theta_dim)
                .map(|c| theta_gradient[c] + (0..q).map(|a| u[a] * moved[c][a]).sum::<f64>())
                .collect();
            payload[..theta_dim].copy_from_slice(&d_f);
            if let (Some(second), Some(d2_l), Some(blocks)) =
                (second.as_ref(), d2_l.as_ref(), full.as_ref())
            {
                // `h_moved[c] = Q_eta_eta eta_k,c`, reused across every `(a, b)`.
                let h_moved: Vec<Vec<f64>> = moved
                    .iter()
                    .map(|v| {
                        (0..q)
                            .map(|a| (0..q).map(|b| blocks.eta_hessian[a][b] * v[b]).sum())
                            .collect()
                    })
                    .collect();
                for a in 0..theta_dim {
                    for b in 0..theta_dim {
                        let mut value = blocks.theta_hessian[a][b];
                        for m in 0..q {
                            value +=
                                blocks.cross[a][m] * moved[b][m] + blocks.cross[b][m] * moved[a][m];
                            value += moved[a][m] * h_moved[b][m];
                            // Q_eta . eta_k,ab with eta_k,ab = d2eta_hat_ab + d2L_ab z_k
                            let second_move = second.d2_eta_hat[a][b][m]
                                + (0..q).map(|j| d2_l[a][b][m][j] * point.z[j]).sum::<f64>();
                            value += u[m] * second_move;
                        }
                        payload[theta_dim + a * theta_dim + b] = value;
                        payload[theta_dim + tt + a * theta_dim + b] = d_f[a] * d_f[b];
                    }
                }
            }
            lse.push(
                point.ln_weight + point.x_norm_sq - conditional_nll,
                &payload,
            );
            nodes += 1;
        }
    }
    let weighted = lse.weighted_mean();
    if weighted.iter().any(|v| !v.is_finite()) {
        return Err(MantraError::Numerical(format!(
            "the derivatives of subject {} are not finite at a quadrature node that carries weight",
            subject.subject.0
        )));
    }
    let gradient: Vec<f64> = (0..theta_dim)
        .map(|c| half_logdet_gradient[c] + weighted[c])
        .collect();
    let hessian = half_logdet_hessian.map(|half| {
        let mut out = vec![vec![0.0; theta_dim]; theta_dim];
        for a in 0..theta_dim {
            for b in 0..theta_dim {
                let mean_d2f = weighted[theta_dim + a * theta_dim + b];
                let mean_outer = weighted[theta_dim + tt + a * theta_dim + b];
                let covariance = mean_outer - weighted[a] * weighted[b];
                out[a][b] = half[a][b] + mean_d2f - covariance;
            }
        }
        // Symmetrize against rounding (the exact curvature is symmetric by Clairaut).
        for a in 0..theta_dim {
            for b in (a + 1)..theta_dim {
                let mean = 0.5 * (out[a][b] + out[b][a]);
                out[a][b] = mean;
                out[b][a] = mean;
            }
        }
        out
    });
    Ok(SubjectAgqClosure {
        eta_hat,
        marginal_nll: half_logdet - lse.log_sum_exp(),
        gradient,
        hessian,
        eta_theta_sensitivity: base.eta_theta_sensitivity.clone(),
        converged: base.converged,
        nodes,
        node_passes_offered,
        node_passes_in_lanes,
    })
}

/// What a record's entry says in the report of the adaptive Gauss-Hermite observed Hessian.
pub(crate) const RECORD_TREATMENT: &str = "the adaptive Gauss-Hermite closure stops at subject granularity; record-level attribution is not defined for a profiled, node-summed objective";

/// The population gradient (and, on request, observed curvature) of the adaptive Gauss-Hermite
/// objective, with the declaration of the approximation it differentiates and the subjects whose
/// mode did not converge or which failed.
pub struct PopulationAgqGradient {
    pub gradient: PopulationGradientDecomposition,
    /// The exact realized-data observed negative Hessian of the same finite-`n` objective, named
    /// `PopulationAgqNllObservedHessian { nodes_per_dimension, grid_factor }`; never reported as Laplace.
    pub hessian: Option<crate::SubjectLevelInformation>,
    /// The objective value this gradient differentiates (`sum_i marginal_nll_i`).
    pub objective: f64,
    pub declaration: MarginalApproximationDeclaration,
    pub sensitivities: SubjectSensitivityMap,
    pub unconverged_subjects: Vec<SubjectId>,
    pub failed_subjects: Vec<SubjectId>,
}

/// Exact gradient of the population objective `sum_i marginal_nll_i` under an
/// `nodes_per_dimension`-node adaptive Gauss-Hermite grid. `nodes_per_dimension = 1` reproduces the
/// `LaplaceContinuous` closure gradient exactly (callers route a one-node *request* to the Laplace
/// path; this function accepts it so the identity is testable).
pub fn population_agq_nll_gradient_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: impl Into<AgqSpec>,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationAgqGradient> {
    population_agq_nll_closure_cached(model, population, policy, spec.into(), cache, false)
}

/// [`population_agq_nll_gradient_cached`] plus the exact observed negative Hessian of the same
/// finite-`n` objective (differentiated through the adaptive node map to second order).
pub fn population_agq_nll_observed_hessian_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: impl Into<AgqSpec>,
    cache: Option<&SubjectModeCache>,
) -> Result<PopulationAgqGradient> {
    population_agq_nll_closure_cached(model, population, policy, spec.into(), cache, true)
}

fn population_agq_nll_closure_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    spec: AgqSpec,
    cache: Option<&SubjectModeCache>,
    with_hessian: bool,
) -> Result<PopulationAgqGradient> {
    const ENTRY: &str = "population_agq_nll_closure_cached";
    reject_adaptive_quadrature_scope(model, policy, ENTRY)?;
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{ENTRY}: a population_mixture plan is integrated inside each class and combined by \
             the finite-mixture identity; use population_mixture_agq_nll_closure_cached \
             (PopulationMixtureAgqNllObservedHessian), not the single-class closure (issue #252)"
        )));
    }
    let grid = QuadratureGrid::plan(
        spec.nodes_per_dimension,
        model.eta_dimension(),
        policy.max_quadrature_points_per_subject,
    )?;
    let rule = AgqRule::cached(spec.nodes_per_dimension)?;
    let mut declaration = MarginalApproximationDeclaration::for_grid(
        &grid,
        spec,
        policy.max_quadrature_points_per_subject,
    );
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;

    let mut ordered: Vec<&SubjectEvents> = population.subjects.iter().collect();
    ordered.sort_by(|a, b| a.subject.cmp(&b.subject));
    if ordered.is_empty() {
        return Err(MantraError::Validation(
            "population contains zero subjects".into(),
        ));
    }
    let run = || -> Vec<(SubjectId, Result<SubjectAgqClosure>)> {
        mantra_exec::map(mantra_exec::Axis::Subject, &ordered, |subject| {
            (
                subject.subject.clone(),
                subject_agq_closure_cached(
                    model,
                    subject,
                    policy,
                    &precomputed,
                    &grid,
                    &rule,
                    spec,
                    cache,
                    with_hessian,
                ),
            )
        })
    };
    // With lanes asked for (issue #17), the three parts of a subject's closure are arranged
    // around a batch of every subject's joint pass; the results are the same either way.
    let lanes = mantra_engine::lane_passes::requested(policy)?;
    let results = if lanes == 1 {
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, run)?
    } else {
        let subjects = &population.subjects;
        let mut order: Vec<usize> = (0..subjects.len()).collect();
        order.sort_by(|&a, &b| subjects[a].subject.cmp(&subjects[b].subject));
        let request = AgqRequest {
            precomputed: &precomputed,
            grid: &grid,
            rule: &rule,
            spec,
            with_hessian,
        };
        crate::subject_axis::joint_passes_in_lanes(
            subjects,
            &order,
            policy,
            lanes,
            agq_joint_pass(model, with_hessian),
            |subject| agq_at_mode(model, subject, policy, request, cache),
            |subject, held, higher| agq_closure_at_mode(held, subject, policy, request, &higher),
        )?
        .into_iter()
        .zip(&order)
        .map(|(result, &index)| (subjects[index].subject.clone(), result))
        .collect()
    };

    let total = results.len();
    let (successes, failed) = crate::subject_axis::settle(
        results,
        policy,
        "adaptive Gauss-Hermite closure",
        total,
        |id, error| {
            MantraError::Numerical(format!(
                "subject {} failed during the adaptive Gauss-Hermite closure: {error}",
                id.0
            ))
        },
    )?;
    declaration.failed_subjects = failed.iter().map(|id| id.0.clone()).collect();

    let order = policy.execution.reduction();
    let mut values = Accumulator::vector(order, theta_dim);
    let mut hessian_values = Accumulator::matrix(order, theta_dim, theta_dim);
    let mut objective = Accumulator::scalar(order);
    let mut subjects = Vec::with_capacity(successes.len());
    let mut hessian_subjects = Vec::new();
    let mut sensitivities = BTreeMap::new();
    let mut unconverged_subjects = Vec::new();
    // The node passes of the subjects that have a closure, beside the mode passes already
    // counted.
    let node_passes = successes
        .iter()
        .fold((0, 0), |(offered, in_lanes), (_, closure)| {
            (
                offered + closure.node_passes_offered,
                in_lanes + closure.node_passes_in_lanes,
            )
        });
    mantra_engine::eval_counts::bump_lane_passes(node_passes.0, node_passes.1);
    for (id, closure) in successes {
        values.add(&closure.gradient);
        objective.add(&closure.marginal_nll);
        if !closure.converged {
            unconverged_subjects.push(id.clone());
        }
        if let Some(hessian) = &closure.hessian {
            hessian_values.add(hessian);
            hessian_subjects.push(SubjectInformationContribution {
                subject: id.clone(),
                values: hessian.clone(),
                damping: 0.0,
            });
        }
        subjects.push(SubjectGradientContribution {
            subject: id.clone(),
            values: closure.gradient,
        });
        sensitivities.insert(id, closure.eta_theta_sensitivity);
    }
    let (values, hessian_values, objective) =
        (values.finish(), hessian_values.finish(), objective.finish());
    let chart =
        "log-positive (fixed effects, residual parameters); log-cholesky (Omega)".to_string();
    let treatment = format!(
        "AdaptiveGaussHermiteContinuous, {} nodes per dimension over {} random effect(s) \
         ({} nodes per subject), centred at the conditional mode and scaled by the exact \
         undamped conditional Hessian ({}); differentiates the same finite-n objective, including the \
         response of every node to the conditional mode and to the Hessian's Cholesky scale \
         (issue #252) - no finite differencing and no frozen nodes",
        declaration.nodes_per_dimension,
        declaration.random_effect_dimension,
        declaration.nodes_per_subject,
        spec.grid_factor.description()
    );
    let censoring_treatment = "BLQ/M3 likelihood contribution included via the declared \
        conditional likelihood at every node; not separately decomposed by record"
        .to_string();
    let missing_treatment =
        "excluded from the likelihood at every node; not separately decomposed by record"
            .to_string();
    let hessian = if with_hessian {
        let nodes = std::num::NonZeroUsize::new(declaration.nodes_per_dimension)
            .expect("a planned grid has at least one node per dimension");
        let status = factorization_status(&hessian_values);
        Some(crate::SubjectLevelInformation {
            information: InformationMatrix {
                kind: InformationKind::PopulationAgqNllObservedHessian {
                    nodes_per_dimension: nodes,
                    grid_factor: spec.grid_factor,
                    anchor: spec.anchor,
                },
                parameters: names.clone(),
                chart: chart.clone(),
                expectation: "none - exact total second derivative (observed curvature) of the \
                    adaptive Gauss-Hermite population objective at the realized data and current \
                    theta; not an expected information, score outer product or Riemannian metric"
                    .to_string(),
                random_effect_treatment: treatment.clone(),
                observation_model: crate::observation_model_label(model),
                censoring_treatment: censoring_treatment.clone(),
                missing_treatment: missing_treatment.clone(),
                regularization: 0.0,
                factorization_status: status,
                values: hessian_values,
            },
            subjects: hessian_subjects,
            failed_subjects: failed.clone(),
        })
    } else {
        None
    };
    let gradient = PopulationGradientDecomposition {
        gradient: PopulationGradientVector {
            kind: PopulationGradientKind::PopulationAgqNllGradient,
            parameters: names,
            chart,
            expectation: "none - exact total derivative of the adaptive Gauss-Hermite population \
                objective at the realized data and current theta"
                .to_string(),
            random_effect_treatment: treatment,
            observation_model: crate::observation_model_label(model),
            censoring_treatment,
            missing_treatment,
            values,
        },
        subjects,
    };
    Ok(PopulationAgqGradient {
        gradient,
        hessian,
        objective,
        declaration,
        sensitivities,
        unconverged_subjects,
        failed_subjects: failed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spd(seed: f64, q: usize) -> Vec<Vec<f64>> {
        // A well-conditioned SPD matrix with distinct off-diagonals.
        let base: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| math::sin((i as f64 + 1.0) * (j as f64 + 2.0) * seed) * 0.4)
                    .collect()
            })
            .collect();
        let mut m = mat_mul(&base, &transpose(&base));
        for (i, row) in m.iter_mut().enumerate() {
            row[i] += 1.0 + 0.3 * i as f64;
        }
        m
    }

    fn sym(seed: f64, q: usize) -> Vec<Vec<f64>> {
        let mut m: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| math::cos((i * 7 + j * 3) as f64 * seed))
                    .collect()
            })
            .collect();
        for i in 0..q {
            for j in 0..i {
                let v = 0.5 * (m[i][j] + m[j][i]);
                m[i][j] = v;
                m[j][i] = v;
            }
        }
        m
    }

    /// `A(H)` for a grid factor, from `H` alone: the function whose first and second differentials
    /// the node map claims to carry. With a `basis` `L`, `H` is the conditional Hessian in the
    /// basis `eta = L x` and the factor is `L^-1` times the eta-basis one of `L^-T H L^-1`.
    fn factor_of(factor: GridFactor, h: &[Vec<f64>], basis: Option<&[Vec<f64>]>) -> Vec<Vec<f64>> {
        let Some(lower) = basis else {
            let l_h = cholesky(h).unwrap();
            return match factor {
                GridFactor::LowerCholeskyOfInverse => {
                    cholesky(&inverse_from_cholesky(&l_h).unwrap()).unwrap()
                }
                GridFactor::InverseTransposeCholesky => {
                    mantra_model::inverse_transpose_of_lower(&l_h)
                }
            };
        };
        let lower_inv = inverse_of_lower(lower);
        let latent = mat_mul(&mat_mul(&transpose(&lower_inv), h), &lower_inv);
        let q = latent.len();
        let symmetric: Vec<Vec<f64>> = (0..q)
            .map(|i| {
                (0..q)
                    .map(|j| 0.5 * (latent[i][j] + latent[j][i]))
                    .collect()
            })
            .collect();
        mat_mul(&lower_inv, &factor_of(factor, &symmetric, None))
    }

    /// Both factors' first and second differentials against central finite differences of
    /// `A(H(s, t))` along `H = H0 + s Da + t Db + s t E`, so `d2H_ab = E` and `dH_a = Da`. A wrong
    /// `dA` (the transposed factor's sign, a missing term of its second differential) fails here
    /// before any objective is involved.
    #[test]
    fn node_map_differentials_match_finite_differences_for_both_factors() {
        let subject = SubjectId("s".into());
        for factor in [
            GridFactor::LowerCholeskyOfInverse,
            GridFactor::InverseTransposeCholesky,
        ] {
            for (q, in_basis) in [1usize, 2, 3, 4]
                .into_iter()
                .flat_map(|q| [(q, false), (q, true)])
            {
                // A lower triangular basis with a smaller last pivot (an eta prior's factor), not
                // so small that the reference below, which goes through the basis's inverse, is
                // itself lost.
                let basis_lower: Vec<Vec<f64>> = (0..q)
                    .map(|i| {
                        (0..q)
                            .map(|j| match i.cmp(&j) {
                                std::cmp::Ordering::Greater => 0.1 + 0.07 * (i + 2 * j) as f64,
                                std::cmp::Ordering::Equal if i + 1 == q && q > 1 => 0.05,
                                std::cmp::Ordering::Equal => 0.4 + 0.1 * i as f64,
                                std::cmp::Ordering::Less => 0.0,
                            })
                            .collect()
                    })
                    .collect();
                let basis = in_basis.then_some(basis_lower.as_slice());
                let h0 = spd(0.77, q);
                let (da, db, e) = (sym(1.3, q), sym(2.9, q), sym(0.6, q));
                let h_at = |s: f64, t: f64| -> Vec<Vec<f64>> {
                    (0..q)
                        .map(|i| {
                            (0..q)
                                .map(|j| h0[i][j] + s * da[i][j] + t * db[i][j] + s * t * e[i][j])
                                .collect()
                        })
                        .collect()
                };
                let l_h = cholesky(&h0).unwrap();
                let sigma = inverse_from_cholesky(&l_h).unwrap();
                let map = NodeMap::new(factor, &l_h, &sigma, basis, &subject).unwrap();
                let reference = factor_of(factor, &h0, basis);
                for i in 0..q {
                    for j in 0..q {
                        assert!(
                            (map.matrix()[i][j] - reference[i][j]).abs()
                                < 1e-9 * reference[i][j].abs().max(1.0)
                        );
                    }
                }
                let d_h = vec![da.clone(), db.clone()];
                let first = map.first(&d_h);
                let eps = 1e-6;
                for (c, direction) in [(0usize, (1.0, 0.0)), (1, (0.0, 1.0))] {
                    let plus =
                        factor_of(factor, &h_at(eps * direction.0, eps * direction.1), basis);
                    let minus =
                        factor_of(factor, &h_at(-eps * direction.0, -eps * direction.1), basis);
                    for i in 0..q {
                        for j in 0..q {
                            let fd = (plus[i][j] - minus[i][j]) / (2.0 * eps);
                            assert!(
                                (first.d_a[c][i][j] - fd).abs() < 1e-7 * fd.abs().max(1.0),
                                "{factor:?} q={q} basis {in_basis} dA[{c}][{i}][{j}]: {} vs {fd}",
                                first.d_a[c][i][j]
                            );
                        }
                    }
                }
                let analytic = map.second(&first, &d_h, 0, 1, &e);
                let eps = 1e-4;
                let (pp, pm, mp, mm) = (
                    factor_of(factor, &h_at(eps, eps), basis),
                    factor_of(factor, &h_at(eps, -eps), basis),
                    factor_of(factor, &h_at(-eps, eps), basis),
                    factor_of(factor, &h_at(-eps, -eps), basis),
                );
                for i in 0..q {
                    for j in 0..q {
                        let fd = (pp[i][j] - pm[i][j] - mp[i][j] + mm[i][j]) / (4.0 * eps * eps);
                        assert!(
                            (analytic[i][j] - fd).abs() < 1e-5 * fd.abs().max(1.0),
                            "{factor:?} q={q} basis {in_basis} d2A[{i}][{j}]: {} vs {fd}",
                            analytic[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inverse_differential_matches_central_finite_differences() {
        // dSigma = -Sigma dH Sigma for Sigma = H^-1.
        for q in [1usize, 2, 4] {
            let h = spd(0.41, q);
            let direction = sym(2.3, q);
            let sigma = inverse_from_cholesky(&cholesky(&h).unwrap()).unwrap();
            let analytic: Vec<Vec<f64>> = mat_mul(&mat_mul(&sigma, &direction), &sigma)
                .into_iter()
                .map(|row| row.into_iter().map(|v| -v).collect())
                .collect();
            let inverse_at = |step: f64| {
                let m: Vec<Vec<f64>> = (0..q)
                    .map(|i| (0..q).map(|j| h[i][j] + step * direction[i][j]).collect())
                    .collect();
                inverse_from_cholesky(&cholesky(&m).unwrap()).unwrap()
            };
            let step = 1e-6;
            let (plus, minus) = (inverse_at(step), inverse_at(-step));
            for i in 0..q {
                for j in 0..q {
                    let fd = (plus[i][j] - minus[i][j]) / (2.0 * step);
                    assert!((analytic[i][j] - fd).abs() < 1e-8 * fd.abs().max(1.0));
                }
            }
        }
    }
}
