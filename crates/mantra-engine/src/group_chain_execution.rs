//! Cross-subject group-hub joint mode search for a genuine multi-tier `group_chain` (issue #81
//! axis 1 item D1 production support), generalizing `group_execution.rs`'s single-tier arrow
//! (`ArrowSchur::uniform(r, q, m)`, one shared `kappa_g` hub, one leaf per member subject's own
//! `eta_i`) to a **wide hub**: one contiguous slot per *distinct instance* of every tier in the
//! chain reachable within one top-level unit (`group_membership::GroupChainUnit`), not one slot
//! per tier. A study with 4 sites needs 4 site-tier slots plus 1 study-tier slot, not 2.
//!
//! **Why no recursive (hub-of-hubs) Schur elimination is needed.** The naive mental model — a
//! site-level hub nested under a study-level hub, each its own `ArrowSchur` — would need genuinely
//! new elimination math `ArrowSchur` doesn't have. But `mantra_model::seed_joint_second_order`
//! already treats `group_chain`'s *entire* combined dimension (every tier's own
//! `group_effect_ids`, flattened) as one seeded block per subject
//! (`self.group_chain.iter().flat_map(|tier| tier.group_effect_ids.iter().cloned())`), so a
//! subject's true joint Hessian already couples its own `eta` directly to *every* ancestor tier's
//! own instance in its lineage, not only its immediate parent (the shared-argument chain rule: if
//! `kappa_study`, `kappa_site`, and `eta` all enter the same individual-parameter expression, their
//! pairwise second derivatives are generically all nonzero, not routed exclusively through the
//! intermediate tier). This means a subject's own leaf still couples only to a single **flat**
//! hub — it is simply wider, spanning every ancestor instance in its own lineage rather than one
//! shared scalar — and `ArrowSchur::contiguous` (already generalized for non-uniform leaves by
//! issue #81 axis 1 item C's own `group_occasion_execution.rs`) needs no further change.
//!
//! **Scope**: `group_membership::require_connected_group_tree` (a single tree rooted at exactly
//! one unparented tier; a forest of unrelated root tiers is a crossed, not nested, design and
//! rejected separately). Depth and branching within the tree are unrestricted, but only a single
//! linear chain up to 3 tiers has direct bias evidence (item D1/RQ6's own decision-gate sweep,
//! `validation/nested_random_effects/README.md`) — and that evidence is **unfavorable**: the
//! middle tier's own bias against the exact oracle does not shrink with more studies the way the
//! single-tier case's did. Every caller of this module should carry that caveat forward, not
//! present multi-tier fits as bias-free.
//!
//! A single, unparented tier degenerates to exactly `group_execution.rs`'s own shape (one unit,
//! one hub slot, hub_dimension == group_dimension()) — verified bit-for-bit against it in this
//! module's own tests.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::block_elimination::ArrowSchur;
use crate::group_membership::GroupChainUnit;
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

/// Warm-start seeds for each unit's own joint mode search, keyed by root label — the multi-tier
/// sibling of `group_execution::GroupModeCache`.
#[derive(Debug, Clone, Default)]
pub struct GroupChainModeCache {
    modes: BTreeMap<String, Vec<f64>>,
}

impl GroupChainModeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn seed_for(&self, root_label: &str) -> Option<&[f64]> {
        self.modes.get(root_label).map(Vec::as_slice)
    }

    pub fn record(&mut self, root_label: String, mode: Vec<f64>) {
        self.modes.insert(root_label, mode);
    }

    pub fn len(&self) -> usize {
        self.modes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }
}

/// A converged (or iteration-capped) unit joint mode search — the multi-tier sibling of
/// `group_execution::GroupJointModeResult`.
#[derive(Debug, Clone)]
pub struct GroupChainJointModeResult {
    pub laplace_nll: f64,
    pub conditional_nll: f64,
    /// `[hub (unit.hub_dimension); eta_1; ...; eta_m]` at convergence, `members` order.
    pub mode: Vec<f64>,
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
    /// `laplace_nll` decomposed (issue #225): the members' endpoint terms, each tier instance's
    /// prior once, the members' priors, and the unit's one Laplace correction.
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

/// Which `(tier_index, local_offset_within_tier)` a global group-coordinate `c` (`0 ..
/// model.group_dimension()`, `seed_joint_second_order`'s own flattened tier order) belongs to.
/// `pub`, not `pub(crate)`: `mantra_information::group_chain_information` needs this same mapping
/// to scatter a per-subject `group`-block sensitivity into a unit's wide hub, exactly as this
/// module's own assembly does.
pub fn group_coordinate_tier_and_local(model: &ExecutableModelPlan, c: usize) -> (usize, usize) {
    let mut running = 0;
    for (tier_index, tier) in model.group_chain.iter().enumerate() {
        let dim = tier.group_effect_ids.len();
        if c < running + dim {
            return (tier_index, c - running);
        }
        running += dim;
    }
    unreachable!("c must be < model.group_dimension()")
}

/// This subject's own `group_dimension()`-wide vector, gathered from the unit's wide hub at
/// `hub` — one slice per tier, taken from that tier's own instance this subject resolves to.
/// `pub` for the same cross-crate reuse reason as [`group_coordinate_tier_and_local`].
pub fn gather_subject_group_vector(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    path: &[String],
    hub: &[f64],
) -> Vec<f64> {
    let mut result = vec![0.0; model.group_dimension()];
    let mut running = 0;
    for (tier_index, tier) in model.group_chain.iter().enumerate() {
        let dim = tier.group_effect_ids.len();
        let offset = unit
            .offset(tier_index, &path[tier_index])
            .expect("every subject in a unit resolves only labels that unit's layout contains");
        result[running..running + dim].copy_from_slice(&hub[offset..offset + dim]);
        running += dim;
    }
    result
}

/// Full `[fixed_log; residual_log; hub; eta_1; ...; eta_m]` joint gradient/Hessian for one unit at
/// `x = point = [hub; eta_1; ...; eta_m]` (`theta` held at whatever `model` already embeds) — the
/// multi-tier sibling of `group_execution::group_full_joint_gradient_hessian`. Each member's own
/// exact joint Hessian (over its own full lineage) is computed once via
/// `conditional_nll_with_group_joint_gradient_hessian`, then scattered: its own `eta` block to its
/// private leaf, and each tier's own portion of its `group` block to that tier's own instance slot
/// in the shared hub (accumulated across every member sharing that instance). Each distinct
/// `(tier, instance)` pair's own `N(0, Sigma_tier)` prior is added exactly once, never once per
/// member.
pub fn group_chain_full_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_chain_full_joint_terms(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
        true,
    )
    .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// [`group_chain_full_joint_gradient_hessian`]'s observation term: every member's own, with
/// neither a member's `N(0, Omega)` prior nor any tier instance's `N(0, Sigma_tier)`. The caller
/// adds them in the basis it works in (issue #280, [`crate::prior_whitening`]).
pub fn group_chain_full_joint_observation_term(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_chain_full_joint_terms(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
        false,
    )
    .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// The prior of a unit's latent vector `[hub; eta_1; ..; eta_m]` as blocks: one `Sigma_tier` per
/// distinct `(tier, instance)` the unit reaches, at that instance's own hub offset, then `Omega`
/// once per member.
pub fn group_chain_prior_blocks(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    members: usize,
) -> Result<Vec<PriorBlock>> {
    let mut instances: Vec<(usize, usize)> = unit
        .offsets
        .iter()
        .map(|((tier, _), offset)| (*offset, *tier))
        .collect();
    instances.sort_unstable();
    let mut blocks = instances
        .into_iter()
        .map(|(offset, tier)| {
            if tier >= model.group_chain.len() {
                return Err(MantraError::Validation(format!(
                    "the plan has no group tier {tier}"
                )));
            }
            Ok(PriorBlock {
                offset,
                covariance_lower: model.sigma_group_lower(tier)?.to_vec(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let q = model.eta_dimension();
    if q > 0 {
        let omega_lower = model.omega_lower()?.to_vec();
        for member in 0..members {
            blocks.push(PriorBlock {
                offset: unit.hub_dimension + member * q,
                covariance_lower: omega_lower.clone(),
            });
        }
    }
    Ok(blocks)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn group_chain_full_joint_terms(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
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
    let hub_dim = unit.hub_dimension;
    let q = model.eta_dimension();
    let m = members.len();
    let theta_prefix = p + r;
    let n_x = hub_dim + m * q;
    let n = theta_prefix + n_x;
    let hub = &point[..hub_dim];
    let mut conditional_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut member_endpoints = Vec::with_capacity(m);
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = hub_dim + member_index * q;
        let eta = &point[leaf_offset..leaf_offset + q];
        let path = subject_paths.get(&subject.subject).ok_or_else(|| {
            MantraError::Validation(format!(
                "subject {} has no resolved group path for this unit",
                subject.subject.0
            ))
        })?;
        let group = gather_subject_group_vector(model, unit, path, hub);
        let (member_nll, member_gradient, member_hessian) = if with_priors {
            member_endpoints.push(crate::objective_decomposition::EndpointTerms::unrecorded());
            conditional_nll_with_group_joint_gradient_hessian(
                model,
                subject,
                eta,
                &group,
                generic_ode_solver,
            )?
        } else {
            let (nll, gradient, hessian, endpoints) =
                crate::observation_nll_with_group_joint_terms(
                    model,
                    subject,
                    eta,
                    &group,
                    generic_ode_solver,
                )?;
            member_endpoints.push(endpoints);
            (nll, gradient, hessian)
        };
        conditional_nll += member_nll;
        // Global hub index for this subject's own group-coordinate `c`.
        let hub_index = |c: usize| -> usize {
            let (tier_index, local) = group_coordinate_tier_and_local(model, c);
            unit.offset(tier_index, &path[tier_index])
                .expect("validated above via subject_paths lookup")
                + local
        };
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
                let global = hub_index(c);
                hessian[a][theta_prefix + global] += cross;
                hessian[theta_prefix + global][a] += cross;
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
                let global = hub_index(c);
                hessian[theta_prefix + leaf_offset + a][theta_prefix + global] += cross;
                hessian[theta_prefix + global][theta_prefix + leaf_offset + a] += cross;
            }
        }
        for c in 0..group_r {
            let global_c = hub_index(c);
            gradient[theta_prefix + global_c] += member_gradient[theta_prefix + q + c];
            for d in 0..group_r {
                let global_d = hub_index(d);
                hessian[theta_prefix + global_c][theta_prefix + global_d] +=
                    member_hessian[theta_prefix + q + c][theta_prefix + q + d];
            }
        }
    }
    if !with_priors {
        return Ok((conditional_nll, gradient, hessian, member_endpoints));
    }
    // Each distinct (tier, instance) pair's own N(0, Sigma_tier) prior, added exactly once.
    for (&(tier_index, ref _label), &offset) in &unit.offsets {
        let tier = &model.group_chain[tier_index];
        let dim = tier.group_effect_ids.len();
        let sigma_lower = model.sigma_group_lower(tier_index)?;
        let kappa = &hub[offset..offset + dim];
        let sigma_inv_kappa = solve_cholesky(sigma_lower, kappa)?;
        let quad = kappa
            .iter()
            .zip(&sigma_inv_kappa)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let logdet = logdet_from_cholesky(sigma_lower);
        let prior_nll =
            0.5 * quad + 0.5 * logdet + 0.5 * dim as f64 * math::ln(2.0 * std::f64::consts::PI);
        conditional_nll += prior_nll;
        for (k, o) in sigma_inv_kappa.into_iter().enumerate() {
            gradient[theta_prefix + offset + k] += o;
        }
        for a in 0..dim {
            let mut basis = vec![0.0; dim];
            basis[a] = 1.0;
            let column = solve_cholesky(sigma_lower, &basis)?;
            for (b, value) in column.into_iter().enumerate() {
                hessian[theta_prefix + offset + b][theta_prefix + offset + a] += value;
            }
        }
    }
    Ok((conditional_nll, gradient, hessian, member_endpoints))
}

/// The unit's own joint carrier at `point = [hub; eta_1; ...; eta_m]`, `theta` held fixed — the
/// multi-tier sibling of `group_execution::group_joint_carrier`.
pub(crate) fn group_chain_joint_carrier(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_chain_joint_carrier_terms(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
        true,
    )
}

/// [`group_chain_joint_carrier`]'s observation term, with no prior (issue #280).
pub(crate) fn group_chain_joint_observation_carrier(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_chain_joint_carrier_terms(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn group_chain_joint_carrier_terms(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    with_priors: bool,
) -> Result<SubjectModeCarrier> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_ids().len();
    let offset = p + r;
    let (conditional_nll, gradient, hessian, member_endpoints) = group_chain_full_joint_terms(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
        with_priors,
    )?;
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
    let hub_dim = unit.hub_dimension;
    let q = model.eta_dimension();
    let hub = &point[..hub_dim];
    let mut predictions = Vec::new();
    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = hub_dim + member_index * q;
        let eta = &point[leaf_offset..leaf_offset + q];
        let path = subject_paths
            .get(&subject.subject)
            .expect("validated by group_chain_full_joint_gradient_hessian above");
        let group = gather_subject_group_vector(model, unit, path, hub);
        predictions.extend(crate::simulate_subject_with_group(
            model,
            subject,
            eta,
            &group,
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

/// Public sibling of `group_chain_joint_carrier` returning a plain tuple, for callers and tests
/// outside this crate.
pub fn group_chain_joint_nll_gradient_hessian(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let carrier = group_chain_joint_carrier(
        model,
        unit,
        subject_paths,
        members,
        point,
        generic_ode_solver,
    )?;
    Ok((carrier.conditional_nll, carrier.gradient, carrier.hessian))
}

/// Finds a unit's own joint conditional mode over `[hub; eta_1; ...; eta_m]` by plain Newton
/// iteration, using `ArrowSchur::contiguous(unit.hub_dimension, vec![q; m])` for the Newton step
/// and `logdet` — the multi-tier sibling of `group_execution::group_joint_mode_search`.
#[allow(clippy::too_many_arguments)]
pub fn group_chain_joint_mode_search(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    seed: Option<&[f64]>,
) -> Result<GroupChainJointModeResult> {
    let hub_dim = unit.hub_dimension;
    let q = model.eta_dimension();
    let m = members.len();
    let n = hub_dim + m * q;
    // In the basis where the priors are the identity (issue #280); every tier instance's block
    // lies inside the arrow's dense hub and each member's `Omega` is a leaf.
    // (In the search's own coordinates, `PriorWhitening::for_search`: a diagonal rescaling.)
    let whitening = PriorWhitening::new(group_chain_prior_blocks(model, unit, m)?, n)?.for_search();
    let start = match seed {
        Some(seed) if seed.len() == n => whitening.warm_start(seed)?,
        _ => whitening.cold_start(),
    };
    let arrow = ArrowSchur::contiguous(hub_dim, vec![q; m]);
    let outcome: NewtonModeOutcome = newton_mode_search(
        |z| {
            Ok(whitening.conditional_carrier(
                z,
                group_chain_joint_observation_carrier(
                    model,
                    unit,
                    subject_paths,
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
    // `group_chain_prior_blocks`' layout: one `Sigma_tier` per (tier, instance) inside the hub,
    // then each member's `Omega`.
    let tier_at: BTreeMap<usize, usize> = unit
        .offsets
        .iter()
        .map(|((tier, _), offset)| (*offset, *tier))
        .collect();
    let prior: Vec<_> = whitening
        .block_prior_nll(&outcome.point)
        .into_iter()
        .map(|block| {
            use crate::objective_decomposition::{BlockOwner, TermLevel};
            let owner = if block.offset < hub_dim {
                BlockOwner::Group {
                    tier: tier_at[&block.offset],
                }
            } else {
                BlockOwner::Member {
                    member: (block.offset - hub_dim) / q.max(1),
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
    Ok(GroupChainJointModeResult {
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
