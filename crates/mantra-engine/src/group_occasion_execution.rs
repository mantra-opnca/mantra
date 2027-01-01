//! Cross-subject group-hub joint mode search combined with occasion/period-level random effects
//! (issue #81 axis 1 item C: group + occasion/period combination).
//!
//! Generalizes `group_execution.rs`'s own eta-only cross-subject arrow (root = shared `kappa_g`,
//! one leaf per member subject's own `eta_i`, all the same width `q`) to a leaf per member's own
//! *occasion/period-extended* latent block `[eta_i; kappa_i,1..K_i; period_i,1..M_i]`, of width
//! `q + r·K_i + s·M_i` — varying per member, since subjects naturally have different occasion/
//! period counts. `block_elimination::ArrowSchur::contiguous` already supports non-uniform leaf
//! widths with zero new elimination math (confirmed by direct reading, not assumed): each leaf is
//! Cholesky'd as one dense block regardless of internal structure, so `group_execution.rs`'s own
//! `ArrowSchur::uniform(r, q, m)` is simply the special case where every leaf happens to be the
//! same width. The genuinely new code here is the assembly (`group_occasion_full_joint_gradient_
//! hessian`), mirroring `group_execution.rs::group_full_joint_gradient_hessian`'s own reordering
//! ("member's own `[latent_i; group]` order swaps past the shared `[fixed; residual]` prefix into
//! the group-hub's own `[kappa_g; latent_1; ...; latent_m]` order") with `latent_i`'s width
//! generalized from a fixed `q` to a per-member `width_i`.
//!
//! Scope: one tree of group tiers of any depth (issue #512). The root of the arrow is the top-level
//! unit's hub (`group_membership::UnitHub`): the effects of every group of every tier its members
//! belong to, each once, with one prior each. A member is coupled to the groups of its own path. With
//! one tier the hub is that group's own effects, and every sum below is taken in the same order as
//! for one group, so a one-tier result has the same bits. `kappa_g` below is the hub.
use mantra_types::math;

use std::collections::BTreeMap;

use mantra_data::SubjectEvents;
#[cfg(test)]
use mantra_model::cholesky;
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::Result;

use crate::block_elimination::ArrowSchur;
use crate::group_membership::UnitHub;
use crate::latent_prior::LatentPrior;
use crate::occasion_execution::{
    conditional_nll_occasion_aware_with_group_joint_gradient_hessian, laplace_nll_from,
    newton_mode_search, no_laplace_term, simulate_subject_occasion_aware_with_period_and_group,
    NewtonModeOutcome, SearchTermination, MODE_SEARCH_MERIT,
};
use crate::occasions::{SubjectOccasionSchedule, SubjectPeriodSchedule};
use crate::prior_whitened_curvature::PriorBlock;
use crate::prior_whitening::{LaplaceTerms, PriorWhitening};
use crate::{logdet_from_cholesky, solve_cholesky, SubjectModeCarrier};

/// A member's own occasion/period schedule pair, precomputed once per member (mirroring
/// `mantra_engine::occasions::build_subject_schedules_with_period`'s own return shape) and reused
/// across every mode-search iteration, since building it from a subject's raw events is not
/// something the hot Newton loop should repeat.
pub type MemberSchedule = (SubjectOccasionSchedule, Option<SubjectPeriodSchedule>);

/// A member's own latent width `q + r·K_i + s·M_i` — [`mantra_engine::occasions::
/// subject_period_latent_width`]'s own formula, restated here since that function takes a
/// `fixed_dim` this call site never has.
pub(crate) fn member_latent_width(model: &ExecutableModelPlan, schedule: &MemberSchedule) -> usize {
    let (occasion_schedule, period_schedule) = schedule;
    model.eta_dimension()
        + model.kappa_dimension() * occasion_schedule.group_count()
        + model.period_dimension()
            * period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count)
}

/// Warm-start seeds for each group's own joint mode search, the occasion/period-aware sibling of
/// `group_execution::GroupModeCache`.
#[derive(Debug, Clone, Default)]
pub struct GroupOccasionModeCache {
    modes: BTreeMap<String, Vec<f64>>,
}

impl GroupOccasionModeCache {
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

/// A converged (or iteration-capped) group joint mode search, the occasion/period-aware sibling
/// of `group_execution::GroupJointModeResult`.
#[derive(Debug, Clone)]
pub struct GroupOccasionJointModeResult {
    /// `conditional_nll + 0.5*logdet(H) - 0.5*n*ln(2*pi)`, the group's own Laplace-approximated
    /// marginal NLL over its joint `[kappa_g; latent_1; ...; latent_m]` latent block.
    pub laplace_nll: f64,
    pub conditional_nll: f64,
    /// `[kappa_g; latent_1; ...; latent_m]` at convergence, index-aligned with `members`, each
    /// `latent_i` at its own member-specific width.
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
    /// `laplace_nll` decomposed (issue #225): the members' endpoint terms, the group prior once,
    /// the members' priors by level, and the group's one Laplace correction.
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

/// Full `[fixed_log; residual_log; kappa_g; latent_1; ...; latent_m]` joint gradient/Hessian for a
/// group at `x = point = [kappa_g; latent_1; ...; latent_m]` (`theta` held at whatever `model`
/// already embeds) — the group+occasion/period sibling of `group_execution::
/// group_full_joint_gradient_hessian`, summing every member's own full joint contribution
/// (via `conditional_nll_occasion_aware_with_group_joint_gradient_hessian`) and adding `kappa_g`'s
/// shared `N(0, Sigma_group)` prior exactly once.
pub fn group_occasion_full_joint_gradient_hessian(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_occasion_full_joint_terms(
        model,
        hub,
        members,
        schedules,
        point,
        generic_ode_solver,
        true,
    )
    .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// [`group_occasion_full_joint_gradient_hessian`]'s observation term: every member's own, with
/// neither a member's latent prior nor the group's `N(0, Sigma_group)`. The caller adds them in
/// the basis it works in (issue #280, [`crate::prior_whitening`]).
pub fn group_occasion_full_joint_observation_term(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    group_occasion_full_joint_terms(
        model,
        hub,
        members,
        schedules,
        point,
        generic_ode_solver,
        false,
    )
    .map(|(nll, gradient, hessian, _)| (nll, gradient, hessian))
}

/// The prior of a unit's latent vector `[hub; latent_1; ..; latent_m]` as blocks: the covariance of
/// each group of the hub, then each member's own `Omega`, `Pi` and `Rho` blocks at that member's
/// widths.
pub fn group_occasion_prior_blocks(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    schedules: &[MemberSchedule],
) -> Result<Vec<PriorBlock>> {
    let mut blocks = Vec::new();
    for &(offset, tier) in &hub.groups {
        blocks.push(PriorBlock {
            offset,
            covariance_lower: model.sigma_group_lower(tier)?.to_vec(),
        });
    }
    let mut offset = hub.dimension;
    for (occasion_schedule, period_schedule) in schedules {
        let member_prior = LatentPrior::new(
            model,
            occasion_schedule.group_count(),
            period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count),
        )?;
        blocks.extend(member_prior.whitening_blocks(offset));
        offset += member_prior.latent_dimension();
    }
    Ok(blocks)
}

#[allow(clippy::type_complexity)]
fn group_occasion_full_joint_terms(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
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
    let r = model.residual_parameter_count();
    let group_r = model.group_dimension();
    let theta_prefix = p + r;
    let widths: Vec<usize> = schedules
        .iter()
        .map(|schedule| member_latent_width(model, schedule))
        .collect();
    let mut offsets = Vec::with_capacity(widths.len());
    let mut acc = 0usize;
    for &width in &widths {
        offsets.push(acc);
        acc += width;
    }
    let n_x = hub.dimension + acc;
    let n = theta_prefix + n_x;
    let mut conditional_nll = 0.0;
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    let mut member_endpoints = Vec::with_capacity(members.len());
    for (member_index, subject) in members.iter().enumerate() {
        let width_i = widths[member_index];
        let leaf_offset = hub.dimension + offsets[member_index];
        let latent = &point[leaf_offset..leaf_offset + width_i];
        let group = &hub.effects_of(member_index, point);
        let places = hub.places(member_index);
        let (occasion_schedule, period_schedule) = &schedules[member_index];
        // `member_*` is `[fixed(p); residual(r); latent_i(width_i); group(group_r)]`-ordered
        // (this subject's own `conditional_nll_occasion_aware_with_group_joint_gradient_hessian`'s
        // struct_index); the group's own order is `[fixed(p); residual(r); kappa_g(group_r);
        // latent_1..latent_m]`, so `latent_i` and `group` swap places past the shared
        // `[fixed; residual]` prefix — the same reordering `group_full_joint_gradient_hessian`
        // documents from the leaf side, with `q` generalized to `width_i`.
        let (member_nll, member_gradient, member_hessian) = if with_priors {
            member_endpoints.push(crate::objective_decomposition::EndpointTerms::unrecorded());
            conditional_nll_occasion_aware_with_group_joint_gradient_hessian(
                model,
                subject,
                occasion_schedule,
                period_schedule.as_ref(),
                latent,
                group,
                generic_ode_solver,
            )?
        } else {
            let (nll, gradient, hessian, endpoints) =
                crate::occasion_execution::occasion_aware_with_group_joint_observation_terms(
                    model,
                    subject,
                    occasion_schedule,
                    period_schedule.as_ref(),
                    latent,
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
            for c in 0..width_i {
                let cross = member_hessian[a][theta_prefix + c];
                hessian[a][theta_prefix + leaf_offset + c] += cross;
                hessian[theta_prefix + leaf_offset + c][a] += cross;
            }
            for c in 0..group_r {
                let cross = member_hessian[a][theta_prefix + width_i + c];
                hessian[a][theta_prefix + places[c]] += cross;
                hessian[theta_prefix + places[c]][a] += cross;
            }
        }
        for a in 0..width_i {
            gradient[theta_prefix + leaf_offset + a] += member_gradient[theta_prefix + a];
            for b in 0..width_i {
                hessian[theta_prefix + leaf_offset + a][theta_prefix + leaf_offset + b] +=
                    member_hessian[theta_prefix + a][theta_prefix + b];
            }
            for c in 0..group_r {
                let cross = member_hessian[theta_prefix + a][theta_prefix + width_i + c];
                hessian[theta_prefix + leaf_offset + a][theta_prefix + places[c]] += cross;
                hessian[theta_prefix + places[c]][theta_prefix + leaf_offset + a] += cross;
            }
        }
        for c in 0..group_r {
            gradient[theta_prefix + places[c]] += member_gradient[theta_prefix + width_i + c];
            for d in 0..group_r {
                hessian[theta_prefix + places[c]][theta_prefix + places[d]] +=
                    member_hessian[theta_prefix + width_i + c][theta_prefix + width_i + d];
            }
        }
    }
    if !with_priors {
        return Ok((conditional_nll, gradient, hessian, member_endpoints));
    }
    // Each group of the hub has its own prior, added once whatever number of members share it.
    for &(offset, tier) in &hub.groups {
        let lower = model.sigma_group_lower(tier)?;
        let dimension = lower.len();
        let effects = &point[offset..offset + dimension];
        let precision_effects = solve_cholesky(lower, effects)?;
        let quad = effects
            .iter()
            .zip(&precision_effects)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        let logdet = logdet_from_cholesky(lower);
        conditional_nll += 0.5 * quad
            + 0.5 * logdet
            + 0.5 * dimension as f64 * math::ln(2.0 * std::f64::consts::PI);
        let start = theta_prefix + offset;
        for (k, value) in precision_effects.into_iter().enumerate() {
            gradient[start + k] += value;
        }
        for a in 0..dimension {
            let mut basis = vec![0.0; dimension];
            basis[a] = 1.0;
            let column = solve_cholesky(lower, &basis)?;
            for (b, value) in column.into_iter().enumerate() {
                hessian[start + b][start + a] += value;
            }
        }
    }
    Ok((conditional_nll, gradient, hessian, member_endpoints))
}

/// The group's own joint carrier at `point = [kappa_g; latent_1; ...; latent_m]`, `theta` held
/// fixed — the occasion/period-aware sibling of `group_execution::group_joint_carrier`.
pub(crate) fn group_occasion_joint_carrier(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_occasion_joint_carrier_terms(
        model,
        hub,
        members,
        schedules,
        point,
        generic_ode_solver,
        true,
    )
}

/// [`group_occasion_joint_carrier`]'s observation term, with no prior (issue #280).
pub(crate) fn group_occasion_joint_observation_carrier(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<SubjectModeCarrier> {
    group_occasion_joint_carrier_terms(
        model,
        hub,
        members,
        schedules,
        point,
        generic_ode_solver,
        false,
    )
}

fn group_occasion_joint_carrier_terms(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
    with_priors: bool,
) -> Result<SubjectModeCarrier> {
    let p = model.fixed_parameter_ids.len();
    let r = model.residual_parameter_count();
    let offset = p + r;
    let (conditional_nll, gradient, hessian, member_endpoints) = group_occasion_full_joint_terms(
        model,
        hub,
        members,
        schedules,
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
    let mut predictions = Vec::new();
    let mut acc = hub.dimension;
    for (member_index, subject) in members.iter().enumerate() {
        let width_i = member_latent_width(model, &schedules[member_index]);
        let latent = &point[acc..acc + width_i];
        let (occasion_schedule, period_schedule) = &schedules[member_index];
        predictions.extend(simulate_subject_occasion_aware_with_period_and_group(
            model,
            subject,
            occasion_schedule,
            period_schedule.as_ref(),
            latent,
            &hub.effects_of(member_index, point),
            generic_ode_solver,
        )?);
        acc += width_i;
    }
    Ok(SubjectModeCarrier {
        conditional_nll,
        gradient: local_gradient,
        hessian: local_hessian,
        predictions,
        endpoints,
    })
}

/// Public sibling of `group_occasion_joint_carrier` returning a plain tuple, mirroring
/// `group_execution::group_joint_nll_gradient_hessian`'s own shape, for callers and tests outside
/// this crate.
pub fn group_occasion_joint_nll_gradient_hessian(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    point: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    let carrier =
        group_occasion_joint_carrier(model, hub, members, schedules, point, generic_ode_solver)?;
    Ok((carrier.conditional_nll, carrier.gradient, carrier.hessian))
}

/// Finds a group's own joint conditional mode over `[kappa_g; latent_1; ...; latent_m]` by plain
/// Newton iteration (a group draw never switches mid-subject, so no truncation compromise is
/// needed here, exactly like `group_execution::group_joint_mode_search`'s own reasoning), using
/// `ArrowSchur::contiguous(group_r, widths)` — the non-uniform-leaf-width generalization of
/// `group_execution.rs`'s own `ArrowSchur::uniform(r, q, m)` — for the Newton step and `logdet`.
#[allow(clippy::too_many_arguments)]
pub fn group_occasion_joint_mode_search(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    tolerance: f64,
    max_iterations: usize,
    generic_ode_solver: GenericOdeSolverPolicy,
    seed: Option<&[f64]>,
) -> Result<GroupOccasionJointModeResult> {
    let group_r = hub.dimension;
    let widths: Vec<usize> = schedules
        .iter()
        .map(|schedule| member_latent_width(model, schedule))
        .collect();
    let n = group_r + widths.iter().sum::<usize>();
    // In the basis where the priors are the identity (issue #280); each member's own blocks lie
    // inside that member's leaf, so the whitened Hessian keeps the arrow shape.
    // (In the search's own coordinates, `PriorWhitening::for_search`: a diagonal rescaling.)
    let whitening =
        PriorWhitening::new(group_occasion_prior_blocks(model, hub, schedules)?, n)?.for_search();
    let start = match seed {
        Some(seed) if seed.len() == n => whitening.warm_start(seed)?,
        _ => whitening.cold_start(),
    };
    let arrow = ArrowSchur::contiguous(group_r, widths);
    let outcome: NewtonModeOutcome = newton_mode_search(
        |z| {
            Ok(whitening.conditional_carrier(
                z,
                group_occasion_joint_observation_carrier(
                    model,
                    hub,
                    members,
                    schedules,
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
    // `group_occasion_prior_blocks`' layout: each group of the hub, then each member's
    // `Omega`, `Pi` and `Rho` blocks inside that member's leaf.
    let q = model.eta_dimension();
    let kappa = model.kappa_dimension();
    let mut leaves = Vec::with_capacity(schedules.len());
    let mut leaf_start = group_r;
    for (schedule, width) in schedules.iter().zip(
        schedules
            .iter()
            .map(|schedule| member_latent_width(model, schedule)),
    ) {
        leaves.push((leaf_start, kappa * schedule.0.group_count()));
        leaf_start += width;
    }
    let prior: Vec<_> = whitening
        .block_prior_nll(&outcome.point)
        .into_iter()
        .map(|block| {
            use crate::objective_decomposition::{BlockOwner, TermLevel};
            if block.offset < group_r {
                let tier = hub.tier_at(block.offset);
                return (BlockOwner::Group { tier }, block);
            }
            let member = leaves
                .iter()
                .rposition(|(start, _)| *start <= block.offset)
                .expect("every member block lies in a leaf");
            let (start, occasion_width) = leaves[member];
            let local = block.offset - start;
            let level = if local < q {
                TermLevel::Subject
            } else if local < q + occasion_width {
                TermLevel::Occasion
            } else {
                TermLevel::Period
            };
            (BlockOwner::Member { member, level }, block)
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
    Ok(GroupOccasionJointModeResult {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasions::build_subject_schedules_with_period;
    use mantra_data::{DoseAdministration, EventKind, EventRecord};
    use mantra_types::SubjectId;

    /// One subject-level eta, one occasion-level kappa (`every_nth: 2`), and one group-level
    /// kappa on a declared `SITE` covariate — `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_GROUP)`.
    /// No `SITE` covariate declaration or event is needed: this test drives the per-subject
    /// evaluators directly with a caller-supplied group vector, never `group_membership::
    /// resolve_group_membership`, exactly like `occasion_execution.rs`'s own group+period fixture.
    fn group_occasion_plan() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-varying-width",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {
                         "trigger": {"kind": "dose", "every_nth": 2},
                         "sharing": {"mode": "independent"},
                         "before_first_boundary": "own_occasion"}}},
                    {"id": "IOG", "effects": ["KAPPA_GROUP"], "covariance": [[0.06]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_GROUP"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [{"kind": "one_compartment_linear", "id": "PK",
                    "administration": "iv_bolus", "clearance": "CL_i", "volume": "V_i"}],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        mantra_model::load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn dose(id: &str, row: usize, time: f64) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }
    }

    fn observe(id: &str, row: usize, time: f64, value: f64) -> EventRecord {
        EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        }
    }

    /// 4 doses, `every_nth: 2` boundary at dose 3 (row 4) — 2 occasion groups, so this member's
    /// own latent width is `q + r*K = 1 + 1*2 = 3`.
    fn member_a() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("a".into()),
            events: vec![
                dose("a", 0, 0.0),
                observe("a", 1, 1.0, 3.0),
                dose("a", 2, 12.0),
                observe("a", 3, 13.0, 2.5),
                dose("a", 4, 24.0),
                observe("a", 5, 25.0, 2.8),
                dose("a", 6, 36.0),
                observe("a", 7, 37.0, 2.3),
            ],
        }
    }

    /// 2 doses, no `every_nth: 2` boundary reached — 1 occasion group, so this member's own
    /// latent width is `q + r*K = 1 + 1*1 = 2`, *different* from `member_a`'s — the varying-leaf-
    /// width case this test exists to exercise.
    fn member_b() -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId("b".into()),
            events: vec![
                dose("b", 0, 0.0),
                observe("b", 1, 1.0, 3.2),
                dose("b", 2, 12.0),
                observe("b", 3, 13.0, 2.9),
            ],
        }
    }

    #[test]
    fn group_occasion_full_joint_gradient_hessian_matches_finite_differences_with_varying_leaf_widths(
    ) {
        let model = group_occasion_plan();
        let member_a = member_a();
        let member_b = member_b();
        let members: Vec<&SubjectEvents> = vec![&member_a, &member_b];
        let schedule_a = build_subject_schedules_with_period(&model, &member_a).unwrap();
        let schedule_b = build_subject_schedules_with_period(&model, &member_b).unwrap();
        assert_eq!(schedule_a.0.group_count(), 2);
        assert_eq!(schedule_b.0.group_count(), 1);
        let schedules = vec![schedule_a, schedule_b];
        let solver = mantra_model::GenericOdeSolverPolicy::default();

        // point = [group(1); latent_a(3); latent_b(2)], width 6.
        let point = vec![0.05, 0.10, -0.05, 0.03, -0.02, 0.04];
        let (nll, gradient, hessian) = group_occasion_full_joint_gradient_hessian(
            &model,
            &UnitHub::single_tier(&model, members.len()),
            &members,
            &schedules,
            &point,
            solver,
        )
        .unwrap();
        assert!(nll.is_finite());
        let theta_prefix = model.fixed_parameter_ids.len() + model.residual_parameter_count();
        assert_eq!(gradient.len(), theta_prefix + point.len());

        let step = 1e-6;
        let nll_at = |p: &[f64]| {
            group_occasion_full_joint_gradient_hessian(
                &model,
                &UnitHub::single_tier(&model, members.len()),
                &members,
                &schedules,
                p,
                solver,
            )
            .unwrap()
            .0
        };
        for i in 0..point.len() {
            let mut plus = point.clone();
            plus[i] += step;
            let mut minus = point.clone();
            minus[i] -= step;
            let fd = (nll_at(&plus) - nll_at(&minus)) / (2.0 * step);
            let analytic = gradient[theta_prefix + i];
            assert!(
                (analytic - fd).abs() < 1e-4 * fd.abs().max(1.0),
                "gradient[{}] (point coordinate {i}) = {analytic}, fd = {fd}",
                theta_prefix + i
            );
        }
        let gradient_at = |p: &[f64]| {
            group_occasion_full_joint_gradient_hessian(
                &model,
                &UnitHub::single_tier(&model, members.len()),
                &members,
                &schedules,
                p,
                solver,
            )
            .unwrap()
            .1
        };
        for i in 0..point.len() {
            let mut plus = point.clone();
            plus[i] += step;
            let mut minus = point.clone();
            minus[i] -= step;
            let gradient_plus = gradient_at(&plus);
            let gradient_minus = gradient_at(&minus);
            for j in 0..point.len() {
                let fd = (gradient_plus[theta_prefix + j] - gradient_minus[theta_prefix + j])
                    / (2.0 * step);
                let analytic = hessian[theta_prefix + i][theta_prefix + j];
                assert!(
                    (analytic - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "hessian[{}][{}] = {analytic}, fd = {fd}",
                    theta_prefix + i,
                    theta_prefix + j
                );
            }
        }
    }

    fn group_occasion_plan_with_residual_binding(effect: &str) -> ExecutableModelPlan {
        let mut model = group_occasion_plan().model.clone();
        model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: mantra_model::SemanticId("ROG_SIGMA".into()),
                scale: mantra_model::SemanticId("SIGMA_PROP".into()),
                effect: mantra_model::SemanticId(effect.into()),
            });
        model.compile().unwrap()
    }

    /// An independent, value-only reconstruction of the group+occasion joint NLL at `point`,
    /// built from primitives that never touch `conditional_nll_occasion_aware_with_group_joint_
    /// gradient_hessian`'s own inline chain-rule code: `simulate_subject_occasion_aware_with_
    /// period_and_group` for predictions (a plain simulator, no residual-effect-binding logic at
    /// all), `resolved_endpoint_residual_occasion_aware` (independently unit-tested at phase 8a)
    /// for the resolved scale, and the generic `observation_nll`/`LatentPrior` scoring primitives
    /// every other likelihood path shares. This is deliberately *not* a self-consistency check —
    /// a buggy joint carrier that silently ignores a binding is still internally self-consistent
    /// with its own (wrong) finite differences, since the bound coordinate still drives `pred`
    /// structurally; only comparing against a genuinely separate reconstruction of the *value* can
    /// catch a missing residual-scale chain-rule term, mirroring `group_level_joint_gradient_
    /// hessian.rs`'s own `nll_at`-via-`conditional_nll_with_group` cross-check one axis over.
    fn independent_group_occasion_nll(
        model: &ExecutableModelPlan,
        members: &[&SubjectEvents],
        schedules: &[MemberSchedule],
        point: &[f64],
    ) -> f64 {
        let group_dim = model.group_dimension();
        let group = &point[..group_dim];
        let widths: Vec<usize> = schedules
            .iter()
            .map(|schedule| member_latent_width(model, schedule))
            .collect();
        let mut offsets = Vec::with_capacity(widths.len());
        let mut acc = 0usize;
        for &width in &widths {
            offsets.push(acc);
            acc += width;
        }
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let q = model.eta_dimension();
        let kappa_dim = model.kappa_dimension();
        let mut total = 0.0;
        for (member_index, subject) in members.iter().enumerate() {
            let leaf_offset = group_dim + offsets[member_index];
            let latent = &point[leaf_offset..leaf_offset + widths[member_index]];
            let (occasion_schedule, period_schedule) = &schedules[member_index];
            let predictions = simulate_subject_occasion_aware_with_period_and_group(
                model,
                subject,
                occasion_schedule,
                period_schedule.as_ref(),
                latent,
                group,
                solver,
            )
            .unwrap();
            let position_of_source_row: std::collections::HashMap<usize, usize> = subject
                .events
                .iter()
                .enumerate()
                .map(|(position, event)| (event.source_row, position))
                .collect();
            let eta = &latent[..q];
            let period_offset = q + kappa_dim * occasion_schedule.group_count();
            let kappa_all = &latent[q..period_offset];
            let rho_all = &latent[period_offset..];
            for prediction in &predictions {
                let position = position_of_source_row[&prediction.source_row];
                let og = occasion_schedule.record_group[position];
                let pg = period_schedule
                    .as_ref()
                    .map(|ps| ps.record_period_group[position]);
                let residual = model
                    .resolved_endpoint_residual_occasion_aware(
                        prediction.endpoint,
                        eta,
                        group,
                        kappa_all,
                        og,
                        rho_all,
                        pg,
                    )
                    .unwrap();
                total +=
                    crate::observation_nll(std::slice::from_ref(prediction), &residual).unwrap();
            }
            let prior = crate::latent_prior::LatentPrior::new(
                model,
                occasion_schedule.group_count(),
                period_schedule
                    .as_ref()
                    .map_or(0, SubjectPeriodSchedule::group_count),
            )
            .unwrap();
            total += prior.nll(latent).unwrap();
        }
        let sigma_group_lower = cholesky(&model.group_chain[0].sigma_group).unwrap();
        let sigma_group_inv_group = solve_cholesky(&sigma_group_lower, group).unwrap();
        let quad: f64 = group
            .iter()
            .zip(&sigma_group_inv_group)
            .map(|(a, b)| a * b)
            .sum();
        let logdet = logdet_from_cholesky(&sigma_group_lower);
        total += 0.5 * quad
            + 0.5 * logdet
            + 0.5 * group_dim as f64 * math::ln(2.0 * std::f64::consts::PI);
        total
    }

    /// Issue #81 axis 3 phase 10: a residual-effect binding at each of `Subject`/`Occasion`/
    /// `Group` level through the group+occasion joint gradient/Hessian, checked against
    /// `independent_group_occasion_nll`'s separate reconstruction (not just self-FD — see that
    /// function's own doc comment for why self-FD alone cannot catch a missing binding term here).
    /// `Period` is not re-covered here: its own chain-rule branch is byte-for-byte the phase 8
    /// code this function reuses unchanged, already proven correct on the occasion/period-only
    /// sibling; the combination genuinely new here is `Group`'s, plus `Subject`/`Occasion`
    /// alongside a live group block (not previously exercised together).
    #[test]
    fn group_occasion_full_joint_gradient_hessian_matches_finite_differences_with_a_residual_effect_binding(
    ) {
        for effect in ["ETA_CL", "KAPPA_CL", "KAPPA_GROUP"] {
            let model = group_occasion_plan_with_residual_binding(effect);
            let member_a = member_a();
            let member_b = member_b();
            let members: Vec<&SubjectEvents> = vec![&member_a, &member_b];
            let schedules = vec![
                build_subject_schedules_with_period(&model, &member_a).unwrap(),
                build_subject_schedules_with_period(&model, &member_b).unwrap(),
            ];
            let solver = mantra_model::GenericOdeSolverPolicy::default();

            let point = vec![0.05, 0.10, -0.05, 0.03, -0.02, 0.04];
            let (nll, gradient, hessian) = group_occasion_full_joint_gradient_hessian(
                &model,
                &UnitHub::single_tier(&model, members.len()),
                &members,
                &schedules,
                &point,
                solver,
            )
            .unwrap_or_else(|error| panic!("effect {effect}: {error}"));
            assert!(nll.is_finite(), "effect {effect}");
            let theta_prefix = model.fixed_parameter_ids.len() + model.residual_parameter_count();
            assert_eq!(
                gradient.len(),
                theta_prefix + point.len(),
                "effect {effect}"
            );

            assert!(
                (nll - independent_group_occasion_nll(&model, &members, &schedules, &point)).abs()
                    < 1e-8,
                "effect {effect}: joint-carrier nll disagrees with the independent \
                 reconstruction"
            );

            let step = 1e-6;
            let nll_at =
                |p: &[f64]| independent_group_occasion_nll(&model, &members, &schedules, p);
            for i in 0..point.len() {
                let mut plus = point.clone();
                plus[i] += step;
                let mut minus = point.clone();
                minus[i] -= step;
                let fd = (nll_at(&plus) - nll_at(&minus)) / (2.0 * step);
                let analytic = gradient[theta_prefix + i];
                assert!(
                    (analytic - fd).abs() < 1e-4 * fd.abs().max(1.0),
                    "effect {effect}: gradient[{}] (point coordinate {i}) = {analytic}, fd = {fd} \
                     (independent reconstruction)",
                    theta_prefix + i
                );
            }
            // Second-order finite differences of the same independent reconstruction, not of the
            // joint carrier's own returned gradient array -- so this also cannot be fooled by a
            // self-consistent-but-wrong implementation.
            let step2 = 1e-3;
            for i in 0..point.len() {
                for j in 0..point.len() {
                    let mut pp = point.clone();
                    pp[i] += step2;
                    pp[j] += step2;
                    let mut pm = point.clone();
                    pm[i] += step2;
                    pm[j] -= step2;
                    let mut mp = point.clone();
                    mp[i] -= step2;
                    mp[j] += step2;
                    let mut mm = point.clone();
                    mm[i] -= step2;
                    mm[j] -= step2;
                    let fd = (nll_at(&pp) - nll_at(&pm) - nll_at(&mp) + nll_at(&mm))
                        / (4.0 * step2 * step2);
                    let analytic = hessian[theta_prefix + i][theta_prefix + j];
                    assert!(
                        (analytic - fd).abs() < 5e-2 * fd.abs().max(1.0),
                        "effect {effect}: hessian[{}][{}] = {analytic}, fd = {fd} (independent \
                         reconstruction)",
                        theta_prefix + i,
                        theta_prefix + j
                    );
                }
            }
        }
    }

    #[test]
    fn group_occasion_joint_mode_search_converges_with_varying_leaf_widths() {
        let model = group_occasion_plan();
        let member_a = member_a();
        let member_b = member_b();
        let members: Vec<&SubjectEvents> = vec![&member_a, &member_b];
        let schedules = vec![
            build_subject_schedules_with_period(&model, &member_a).unwrap(),
            build_subject_schedules_with_period(&model, &member_b).unwrap(),
        ];
        let solver = mantra_model::GenericOdeSolverPolicy::default();
        let result = group_occasion_joint_mode_search(
            &model,
            &UnitHub::single_tier(&model, members.len()),
            &members,
            &schedules,
            1e-8,
            500,
            solver,
            None,
        )
        .unwrap();
        assert!(
            result.converged,
            "mode search did not converge: {:?}",
            result.termination
        );
        assert!(
            result.gradient_norm < 1e-6,
            "gradient_norm = {}",
            result.gradient_norm
        );
        assert_eq!(result.mode.len(), 1 + 3 + 2);
        assert_eq!(result.posterior_variance.len(), 1 + 3 + 2);

        // Issue #225: the group prior once, each member's eta prior once, one Pi block per
        // member occasion group (two and one), one correction for the group, and each member's
        // own terms beside them.
        use crate::objective_decomposition::{SharedTermKind, TermLevel};
        let d = result.objective_decomposition.as_ref().unwrap();
        assert_eq!(d.objective_nll.to_bits(), result.laplace_nll.to_bits());
        assert!(d.reconciliation.as_ref().unwrap().within_tolerance, "{d:?}");
        let blocks = |level: TermLevel| {
            d.shared
                .iter()
                .find(|t| t.term == SharedTermKind::RandomEffectPrior && t.level == level)
                .map(|t| t.blocks)
        };
        assert_eq!(blocks(TermLevel::Group), Some(1));
        assert_eq!(blocks(TermLevel::Subject), Some(2));
        assert_eq!(blocks(TermLevel::Occasion), Some(3));
        assert_eq!(d.members.len(), 2);
        let occasion_blocks: Vec<usize> = d
            .members
            .iter()
            .map(|m| {
                m.shared
                    .iter()
                    .find(|t| t.level == TermLevel::Occasion)
                    .map_or(0, |t| t.blocks)
            })
            .collect();
        assert_eq!(occasion_blocks, [2, 1]);
        let prior_sum: f64 = d
            .shared
            .iter()
            .filter(|t| t.term == SharedTermKind::RandomEffectPrior)
            .map(|t| t.nll)
            .sum();
        let data: f64 = d.endpoints.iter().map(|e| e.data_nll).sum();
        assert!((data + prior_sum - result.conditional_nll).abs() < 1e-10);
    }
}
