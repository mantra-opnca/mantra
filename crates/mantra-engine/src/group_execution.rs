//! Cross-subject group-hub joint mode search (issue #81 axis 1 phase 4b-ii-B).
//!
//! A group-level random effect's own joint conditional-mode Hessian is a *cross-subject* mirror
//! image of `block_elimination::ArrowSchur::nested_with_period` (which nests *within* one
//! subject: one eta root, several occasion/period leaves that subject alone owns). Here, one
//! shared `kappa_g` is the root and each of the group's *member subjects* is a leaf: within one
//! group, a member subject's data likelihood depends only on its own `eta_i` and the group's
//! shared `kappa_g`, never on another member's `eta_j` (`conditional_nll_with_group_joint_gradient_
//! hessian`'s own cross-subject independence, issue #81 axis 1 phase 4b-ii-A). The group's joint
//! Hessian over `[kappa_g; eta_{i1}; ...; eta_{im}]` is therefore already arrow-shaped with
//! `kappa_g` (size `r`) as the root and each `eta_i` (size `q`) as a leaf — exactly
//! `ArrowSchur::uniform(r, q, m)`, reused unchanged from `block_elimination`. No new
//! Schur-elimination math is needed; only the assembly of each member's own
//! `[eta_i; group]`-block contribution into this shared structure, and the group-level prior
//! (`kappa_g`'s own `N(0, Sigma_group)` term), added exactly once here rather than once per
//! member — the same nuance `conditional_nll_with_group_joint_gradient_hessian`'s own doc comment
//! documents from the leaf side.
//!
//! Scope: a single, unparented group tier only (`group_membership::require_single_group_tier`).

use mantra_data::SubjectEvents;
use mantra_model::{cholesky, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::Result;

use crate::block_elimination::{arrow_posterior_variance, ArrowSchur};
use crate::occasion_execution::{
    laplace_nll_from, newton_mode_search, LineSearchMerit, ModeLinearAlgebra, NewtonModeOutcome,
    SearchTermination,
};
use crate::{
    conditional_nll_with_group_joint_gradient_hessian, logdet_from_cholesky, solve_cholesky,
    SubjectModeCarrier,
};

/// A converged (or iteration-capped) group joint mode search, mirroring
/// `block_elimination::BlockEliminationResult`'s shape for the group-hub case.
#[derive(Debug, Clone)]
pub struct GroupJointModeResult {
    /// `conditional_nll + 0.5*logdet(H) - 0.5*n*ln(2*pi)`, the group's own Laplace-approximated
    /// marginal NLL over its joint `[kappa_g; eta_1..eta_m]` latent block.
    pub laplace_nll: f64,
    /// The exact conditional NLL at the mode: every member's own data NLL plus its private `eta`
    /// prior (from `conditional_nll_with_group_joint_gradient_hessian`), plus `kappa_g`'s own
    /// `N(0, Sigma_group)` prior, added exactly once.
    pub conditional_nll: f64,
    /// `[kappa_g; eta_{i1}; ...; eta_{im}]` at convergence, index-aligned with `members`.
    pub mode: Vec<f64>,
    /// Posterior variance of the same coordinates, from the arrow Schur factorization
    /// (`arrow_posterior_variance`) — the diagonal of `H^-1` without ever assembling the dense
    /// `r + m*q` inverse.
    pub posterior_variance: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub termination: SearchTermination,
}

/// One member subject's own contribution to a group's joint carrier: its data NLL (already
/// including its own private `eta` prior) and the `[eta_i; group]` sub-block of its own joint
/// gradient/Hessian (`conditional_nll_with_group_joint_gradient_hessian`, sliced past the
/// `[fixed; residual]` prefix — this search holds `theta` fixed, exactly like
/// `block_elimination`'s own per-subject inner search holds fixed effects and variance components
/// fixed while searching `[eta; kappa]`).
fn member_local_block(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let offset = p + r;
    let (nll, gradient, hessian) = conditional_nll_with_group_joint_gradient_hessian(
        model,
        subject,
        eta,
        group,
        generic_ode_solver,
    )?;
    let n_local = gradient.len() - offset;
    let local_gradient = gradient[offset..].to_vec();
    let local_hessian: Vec<Vec<f64>> = hessian[offset..]
        .iter()
        .map(|row| row[offset..offset + n_local].to_vec())
        .collect();
    Ok((nll, local_gradient, local_hessian))
}

/// The group's own joint carrier at `point = [kappa_g; eta_1; ...; eta_m]` (`members.len() == m`
/// leaves, `r = model.group_dimension()`, `q = model.eta_dimension()`): sums every member's own
/// `[eta_i; group]` contribution (`member_local_block`) into the shared arrow layout, then adds
/// `kappa_g`'s own `N(0, Sigma_group)` prior exactly once — the group-level mirror of
/// `conditional_nll_with_group_joint_gradient_hessian`'s own subject-private eta-prior addition.
pub(crate) fn group_joint_carrier(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    let r = model.group_dimension();
    let q = model.eta_dimension();
    let m = members.len();
    let n = r + m * q;
    let group = &point[..r];
    let mut conditional_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut predictions = Vec::new();
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = r + member_index * q;
        let eta = &point[leaf_offset..leaf_offset + q];
        let (nll, local_gradient, local_hessian) =
            member_local_block(model, subject, eta, group, generic_ode_solver)?;
        conditional_nll += nll;
        // `local_*` is `[eta_i(q); group(r)]`-ordered (member_local_block's own slice order,
        // inherited from `conditional_nll_with_group_joint_gradient_hessian`'s own struct_index);
        // the group carrier's own order is `[kappa_g(r); eta_1..eta_m(q each)]`, so eta and group
        // swap places here.
        for a in 0..q {
            gradient[leaf_offset + a] += local_gradient[a];
            for b in 0..q {
                hessian[leaf_offset + a][leaf_offset + b] += local_hessian[a][b];
            }
            for c in 0..r {
                let cross = local_hessian[a][q + c];
                hessian[leaf_offset + a][c] += cross;
                hessian[c][leaf_offset + a] += cross;
            }
        }
        for c in 0..r {
            gradient[c] += local_gradient[q + c];
            for d in 0..r {
                hessian[c][d] += local_hessian[q + c][q + d];
            }
        }
        predictions.extend(crate::simulate_subject_with_group(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
        )?);
    }
    let sigma_group_lower = cholesky(&model.group_chain[0].sigma_group)?;
    let sigma_group_inv_kappa = solve_cholesky(&sigma_group_lower, group)?;
    let quad = group
        .iter()
        .zip(&sigma_group_inv_kappa)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let logdet = logdet_from_cholesky(&sigma_group_lower);
    let group_prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * r as f64 * (2.0 * std::f64::consts::PI).ln();
    conditional_nll += group_prior_nll;
    for (k, o) in sigma_group_inv_kappa.into_iter().enumerate() {
        gradient[k] += o;
    }
    for a in 0..r {
        let mut basis = vec![0.0; r];
        basis[a] = 1.0;
        let column = solve_cholesky(&sigma_group_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[b][a] += value;
        }
    }
    Ok(SubjectModeCarrier {
        conditional_nll,
        gradient,
        hessian,
        predictions,
    })
}

/// Public sibling of `group_joint_carrier` returning a plain tuple (mirroring
/// `conditional_nll_with_group_joint_gradient_hessian`'s own return shape) rather than the
/// crate-private `SubjectModeCarrier`, for callers and tests outside this crate.
pub fn group_joint_nll_gradient_hessian(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let carrier = group_joint_carrier(model, members, point, generic_ode_solver)?;
    Ok((carrier.conditional_nll, carrier.gradient, carrier.hessian))
}

/// Finds a group's own joint conditional mode over `[kappa_g; eta_1; ...; eta_m]` by plain Newton
/// iteration (`group_joint_carrier`'s gradient/Hessian is the exact gradient/Hessian of a genuine
/// scalar objective — unlike `block_elimination`'s washout-truncated estimating equation, a group
/// draw never switches mid-subject, so no truncation compromise is needed here), using
/// `ArrowSchur::uniform(r, q, m)` for the Newton step and `logdet` exactly as
/// `block_elimination`'s own `TruncatedHessian` direction does for its (differently-shaped) arrow.
pub fn group_joint_mode_search(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<GroupJointModeResult> {
    let r = model.group_dimension();
    let q = model.eta_dimension();
    let m = members.len();
    let n = r + m * q;
    let arrow = ArrowSchur::uniform(r, q, m);
    let outcome: NewtonModeOutcome = newton_mode_search(
        |point| group_joint_carrier(model, members, point, generic_ode_solver),
        vec![0.0; n],
        tolerance,
        max_iterations,
        &arrow,
        LineSearchMerit::ObjectiveValue,
        None,
    )?;
    let logdet = arrow.log_determinant(&outcome.carrier.hessian)?;
    let posterior_variance = arrow_posterior_variance(&outcome.carrier.hessian, &arrow)?;
    Ok(GroupJointModeResult {
        laplace_nll: laplace_nll_from(outcome.carrier.conditional_nll, logdet, n),
        conditional_nll: outcome.carrier.conditional_nll,
        mode: outcome.point,
        posterior_variance,
        iterations: outcome.iterations,
        converged: outcome.converged,
        gradient_norm: outcome.gradient_norm,
        termination: outcome.termination,
    })
}
