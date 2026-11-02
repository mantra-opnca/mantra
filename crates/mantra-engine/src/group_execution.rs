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
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::Result;

use crate::block_elimination::ArrowSchur;
use crate::occasion_execution::{
    laplace_nll_from, newton_mode_search, no_laplace_term, NewtonModeOutcome, SearchTermination,
    MODE_SEARCH_MERIT,
};
use crate::prior_whitened_curvature::PriorBlock;
use crate::prior_whitening::{LaplaceTerms, PriorWhitening};
use crate::{
    conditional_nll_with_group_joint_gradient_hessian, logdet_from_cholesky, solve_cholesky,
    SubjectModeCarrier,
};

/// Warm-start seeds for each group's own joint mode search (issue #81 axis 1 phase 4b-ii+): the
/// last accepted `[kappa_g; eta_1..eta_m]` mode per group label, the group-hub sibling of
/// `crate::occasion_population::OccasionSubjectModeCache`. A cold start (every trial re-solving
/// from `[0,...,0]`) is correct but expensive on a real nonlinear cohort — an outer trust-region
/// fitter re-evaluating nearby population parameters reuses the last accepted mode instead.
#[derive(Debug, Clone, Default)]
pub struct GroupModeCache {
    modes: BTreeMap<String, Vec<f64>>,
}

impl GroupModeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seed_for(&self, group_label: &str) -> Option<&[f64]> {
        self.modes.get(group_label).map(Vec::as_slice)
    }

    pub fn record(&mut self, group_label: String, mode: Vec<f64>) {
        self.modes.insert(group_label, mode);
    }

    pub fn len(&self) -> usize {
        self.modes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }
}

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
    /// Posterior variance of the same coordinates, from the arrow Schur factorization of the
    /// whitened Hessian — the diagonal of `H^-1` without ever assembling the dense `r + m*q`
    /// inverse.
    pub posterior_variance: Vec<f64>,
    /// `mode` in the basis where the block's priors are the identity (issue #280): `mode = L z`
    /// for this `z`, the point the search itself ended at.
    pub whitened_mode: Vec<f64>,
    /// `ln|W|` of the block's Hessian in that basis: the `ln|H|` inside `laplace_nll` plus the
    /// priors' `ln|Sigma|`. What a finite difference of the log-determinant term is taken of
    /// ([`crate::occasion_execution::occasion_aware_whitened_hessian_logdet`]).
    pub whitened_hessian_log_determinant: f64,
    /// The norm of the conditional objective's gradient with respect to the latent vector, the
    /// search's own convergence measure.
    pub gradient_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub termination: SearchTermination,
    /// `laplace_nll` decomposed (issue #225): the members' endpoint terms, the group prior once,
    /// the members' priors, and the group's one Laplace correction.
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

/// Full `[fixed_log; residual_log; kappa_g; eta_1; ...; eta_m]` joint gradient/Hessian for a
/// group at `x = point = [kappa_g; eta_1; ...; eta_m]` (`theta` held at whatever `model` already
/// embeds) — the group-level sibling of one subject's own
/// `conditional_nll_with_group_joint_gradient_hessian`, summing every member's own full joint
/// contribution and adding `kappa_g`'s shared `N(0, Sigma_group)` prior exactly once. This is the
/// population closure's own prerequisite (phase 4b-ii-C): it needs the `[fixed; residual]` rows
/// `group_joint_carrier`'s own mode-search-only sibling discards.
pub fn group_full_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_full_joint_terms(model, members, point, generic_ode_solver, true)
        .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// [`group_full_joint_gradient_hessian`]'s observation term: every member's own, with neither a
/// member's `N(0, Omega)` prior nor the group's `N(0, Sigma_group)`. The caller adds them in the
/// basis it works in (issue #280, [`crate::prior_whitening`]).
pub fn group_full_joint_observation_term(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_full_joint_terms(model, members, point, generic_ode_solver, false)
        .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// The prior of a group's latent vector `[kappa_g; eta_1; ..; eta_m]` as blocks: `Sigma_group`,
/// then `Omega` once per member.
pub fn group_prior_blocks(model: &ExecutableModelPlan, members: usize) -> Result<Vec<PriorBlock>> {
    let r = model.group_dimension();
    let q = model.eta_dimension();
    let mut blocks = Vec::with_capacity(1 + members);
    if r > 0 {
        blocks.push(PriorBlock {
            offset: 0,
            covariance_lower: model.sigma_group_lower(0)?.to_vec(),
        });
    }
    if q > 0 {
        let omega_lower = model.omega_lower()?.to_vec();
        for member in 0..members {
            blocks.push(PriorBlock {
                offset: r + member * q,
                covariance_lower: omega_lower.clone(),
            });
        }
    }
    Ok(blocks)
}

#[allow(clippy::type_complexity)]
fn group_full_joint_terms(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    with_priors: bool,
) -> Result<(
    f64,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<crate::objective_decomposition::EndpointTerms>,
)> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let group_r = model.group_dimension();
    let q = model.eta_dimension();
    let m = members.len();
    let theta_prefix = p + r;
    let n_x = group_r + m * q;
    let n = theta_prefix + n_x;
    let group = &point[..group_r];
    let mut conditional_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut member_endpoints = Vec::with_capacity(m);
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = group_r + member_index * q;
        let eta = &point[leaf_offset..leaf_offset + q];
        // `member_*` is `[fixed(p); residual(r); eta_i(q); group(group_r)]`-ordered (this
        // subject's own `conditional_nll_with_group_joint_gradient_hessian`'s struct_index); the
        // group's own order is `[fixed(p); residual(r); kappa_g(group_r); eta_1..eta_m(q each)]`,
        // so eta and group swap places past the shared `[fixed; residual]` prefix.
        let (member_nll, member_gradient, member_hessian) = if with_priors {
            member_endpoints.push(crate::objective_decomposition::EndpointTerms::unrecorded());
            conditional_nll_with_group_joint_gradient_hessian(
                model,
                subject,
                eta,
                group,
                generic_ode_solver,
            )?
        } else {
            let (nll, gradient, hessian, endpoints) =
                crate::observation_nll_with_group_joint_terms(
                    model,
                    subject,
                    eta,
                    group,
                    generic_ode_solver,
                )?;
            member_endpoints.push(endpoints);
            (nll, gradient, hessian)
        };
        conditional_nll += member_nll;
        for a in 0..theta_prefix {
            gradient[a] += member_gradient[a];
            for b in 0..theta_prefix {
                hessian[a][b] += member_hessian[a][b];
            }
            for c in 0..q {
                let cross = member_hessian[a][theta_prefix + c];
                hessian[a][theta_prefix + leaf_offset + c] += cross;
                hessian[theta_prefix + leaf_offset + c][a] += cross;
            }
            for c in 0..group_r {
                let cross = member_hessian[a][theta_prefix + q + c];
                hessian[a][theta_prefix + c] += cross;
                hessian[theta_prefix + c][a] += cross;
            }
        }
        for a in 0..q {
            gradient[theta_prefix + leaf_offset + a] += member_gradient[theta_prefix + a];
            for b in 0..q {
                hessian[theta_prefix + leaf_offset + a][theta_prefix + leaf_offset + b] +=
                    member_hessian[theta_prefix + a][theta_prefix + b];
            }
            for c in 0..group_r {
                let cross = member_hessian[theta_prefix + a][theta_prefix + q + c];
                hessian[theta_prefix + leaf_offset + a][theta_prefix + c] += cross;
                hessian[theta_prefix + c][theta_prefix + leaf_offset + a] += cross;
            }
        }
        for c in 0..group_r {
            gradient[theta_prefix + c] += member_gradient[theta_prefix + q + c];
            for d in 0..group_r {
                hessian[theta_prefix + c][theta_prefix + d] +=
                    member_hessian[theta_prefix + q + c][theta_prefix + q + d];
            }
        }
    }
    if !with_priors {
        return Ok((conditional_nll, gradient, hessian, member_endpoints));
    }
    let sigma_group_lower = model.sigma_group_lower(0)?;
    let sigma_group_inv_kappa = solve_cholesky(sigma_group_lower, group)?;
    let quad = group
        .iter()
        .zip(&sigma_group_inv_kappa)
        .map(|(a, b)| a * b)
        .sum::<f64>();
    let logdet = logdet_from_cholesky(sigma_group_lower);
    let group_prior_nll =
        0.5 * quad + 0.5 * logdet + 0.5 * group_r as f64 * math::ln(2.0 * std::f64::consts::PI);
    conditional_nll += group_prior_nll;
    for (k, o) in sigma_group_inv_kappa.into_iter().enumerate() {
        gradient[theta_prefix + k] += o;
    }
    for a in 0..group_r {
        let mut basis = vec![0.0; group_r];
        basis[a] = 1.0;
        let column = solve_cholesky(sigma_group_lower, &basis)?;
        for (b, value) in column.into_iter().enumerate() {
            hessian[theta_prefix + b][theta_prefix + a] += value;
        }
    }
    Ok((conditional_nll, gradient, hessian, member_endpoints))
}

/// The group's own joint carrier at `point = [kappa_g; eta_1; ...; eta_m]`, `theta` held fixed —
/// `group_full_joint_gradient_hessian`'s own `[kappa_g; eta_1..eta_m]`-only sub-block, the shape
/// `newton_mode_search`'s own inner mode search needs (mirrors `block_elimination`'s per-subject
/// inner search, which likewise holds fixed effects and variance components fixed while searching
/// `[eta; kappa]`).
pub(crate) fn group_joint_carrier(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_joint_carrier_terms(model, members, point, generic_ode_solver, true)
}

/// [`group_joint_carrier`]'s observation term, with no prior (issue #280): what the mode search
/// evaluates, adding the priors in the basis where they are the identity.
pub(crate) fn group_joint_observation_carrier(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_joint_carrier_terms(model, members, point, generic_ode_solver, false)
}

fn group_joint_carrier_terms(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    with_priors: bool,
) -> Result<SubjectModeCarrier> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let offset = p + r;
    let (conditional_nll, gradient, hessian, member_endpoints) =
        group_full_joint_terms(model, members, point, generic_ode_solver, with_priors)?;
    let endpoints = crate::objective_decomposition::EndpointTerms::of_members(
        model.endpoints.len(),
        member_endpoints,
    );
    let n_local = gradient.len() - offset;
    let local_gradient = gradient[offset..].to_vec();
    let local_hessian: Vec<Vec<f64>> = hessian[offset..]
        .iter()
        .map(|row| row[offset..offset + n_local].to_vec())
        .collect();
    let group_r = model.group_dimension();
    let q = model.eta_dimension();
    let group = &point[..group_r];
    let mut predictions = Vec::new();
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = group_r + member_index * q;
        let eta = &point[leaf_offset..leaf_offset + q];
        predictions.extend(crate::simulate_subject_with_group(
            model,
            subject,
            eta,
            group,
            generic_ode_solver,
        )?);
    }
    Ok(SubjectModeCarrier {
        conditional_nll,
        gradient: local_gradient,
        hessian: local_hessian,
        predictions,
        endpoints,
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
    seed: Option<&[f64]>,
) -> Result<GroupJointModeResult> {
    let r = model.group_dimension();
    let q = model.eta_dimension();
    let m = members.len();
    let n = r + m * q;
    // The search runs in the basis where the priors are the identity (issue #280): `Sigma_group`
    // and each member's `Omega` are blocks of the arrow's own root and leaves, so the whitened
    // Hessian keeps its shape.
    // (In the search's own coordinates, `PriorWhitening::for_search`: a diagonal rescaling.)
    let whitening = PriorWhitening::new(group_prior_blocks(model, m)?, n)?.for_search();
    let start = match seed {
        Some(seed) if seed.len() == n => whitening.warm_start(seed)?,
        _ => whitening.cold_start(),
    };
    let arrow = ArrowSchur::uniform(r, q, m);
    let outcome: NewtonModeOutcome = newton_mode_search(
        |z| {
            Ok(whitening.conditional_carrier(
                z,
                group_joint_observation_carrier(
                    model,
                    members,
                    &whitening.latent_from(&start, z),
                    generic_ode_solver,
                )?,
            ))
        },
        start.coordinates().to_vec(),
        tolerance,
        max_iterations,
        &arrow,
        MODE_SEARCH_MERIT,
        None,
        &|gradient| whitening.latent_gradient_norm(gradient),
    )?;
    // A search that stopped short can end where the block's Hessian is not positive
    // definite; it then has no Laplace term (issue #276).
    let LaplaceTerms {
        log_determinant: logdet,
        posterior_variance,
    } = whitening
        .laplace_terms(&arrow, &outcome.carrier.hessian)?
        .ok_or_else(|| no_laplace_term(outcome.termination, outcome.iterations))?;
    let laplace_nll = laplace_nll_from(outcome.carrier.conditional_nll, logdet, n);
    // `group_prior_blocks`' layout: `Sigma_group` at offset 0, then each member's `Omega`.
    let prior: Vec<_> = whitening
        .block_prior_nll(&outcome.point)
        .into_iter()
        .map(|block| {
            use crate::objective_decomposition::{BlockOwner, TermLevel};
            let owner = if block.offset < r {
                BlockOwner::Group { tier: 0 }
            } else {
                BlockOwner::Member {
                    member: (block.offset - r) / q.max(1),
                    level: TermLevel::Subject,
                }
            };
            (owner, block)
        })
        .collect();
    let objective_decomposition = crate::objective_decomposition::group_unit_decomposition(
        model,
        members,
        &outcome.carrier.endpoints,
        &prior,
        logdet,
        n,
        outcome.carrier.conditional_nll,
        laplace_nll,
    )?;
    Ok(GroupJointModeResult {
        objective_decomposition: Some(Box::new(objective_decomposition)),
        laplace_nll,
        conditional_nll: outcome.carrier.conditional_nll,
        mode: whitening.latent_from(&start, &outcome.point),
        whitened_mode: whitening.whitened(&outcome.point),
        whitened_hessian_log_determinant: logdet + whitening.prior_log_determinant(),
        posterior_variance,
        iterations: outcome.iterations,
        converged: outcome.converged,
        gradient_norm: outcome.gradient_norm,
        termination: outcome.termination,
    })
}
