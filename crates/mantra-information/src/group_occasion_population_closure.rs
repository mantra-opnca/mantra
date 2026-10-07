//! Group+occasion/period population closure (issue #81 axis 1 item C, phase C-iv): exact gradient
//! and curvature of the `LaplaceContinuous` population objective under the group-hub joint-Laplace
//! latent treatment, when the group hub's own members are themselves occasion/period-block
//! subjects. Combines `group_population_closure.rs`'s own group-hub summation (over *groups*, via
//! `mantra_engine::group_membership::resolve_group_membership`) with
//! `occasion_population_closure.rs`'s own per-subject Omega/Pi/Rho prior-block addition —
//! `mantra_engine::group_occasion_execution`'s varying-leaf-width arrow supplies each member's own
//! mode/gradient/Hessian, this module adds the theta-chart chain rule for every prior block that
//! feeds it (`Sigma_group` once per group, `Omega`/`Pi`/`Rho` once per member).
//!
//! **theta** = `[fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
//! sigma_group_log_cholesky]` — `population_conditional_nll_closure::theta_parameter_names`
//! already produces exactly this order for a plan carrying all of occasion/period/group, checking
//! each block's own dimension independently; no new naming function is needed.
//!
//! **Sparsity.** `Omega`/`Pi`/`Rho` enter only each member's own private prior (their cross
//! blocks with fixed/residual/`Sigma_group` are exactly zero, arising only through `d(mode)/
//! d(theta)`), `Sigma_group` only the shared `kappa_g` prior — the same shortcut
//! `add_spd_prior_block` already implements for every other axis, reused unchanged here for all
//! four blocks.
//!
//! **Logdet gradient.** Central-finite-difference candidate only, mirroring
//! `group_population_closure.rs`'s own scope decision (a group hub has no within-subject
//! switching structure for a fast contraction candidate to exploit) — this closure additionally
//! nests occasion/period *inside* that hub, compounding the same reasoning rather than
//! introducing a new one.
//!
//! **Scope.** A single, unparented group tier only
//! (`mantra_engine::group_membership::require_single_group_tier`). Any group's failure aborts the
//! whole call, mirroring `group_population_closure.rs`'s own "no partial-failure capture this
//! phase" choice.

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::{require_single_group_tier, resolve_group_membership};
use mantra_engine::group_occasion_execution::{
    group_occasion_full_joint_gradient_hessian, group_occasion_joint_mode_search,
    GroupOccasionModeCache, MemberSchedule,
};
use mantra_engine::occasion_execution::SearchTermination;
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::solve_cholesky;
use mantra_manifolds::SpdPoint;
use mantra_model::{cholesky_with_damping_floor, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::occasion_population_closure::add_spd_prior_block;
use crate::perturbed_plans::PerturbedPlans;
use crate::population_conditional_nll_closure::{
    theta_parameter_names, OmegaPrecomputedDerivatives,
};
use crate::zero_matrix;

/// `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
/// sigma_group_log_cholesky]`, the group+occasion/period analogue of both
/// `group_population_closure::group_theta_coordinates` and
/// `occasion_population_closure::occasion_theta_coordinates`.
pub fn group_occasion_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    require_single_group_tier(model, "group_occasion_theta_coordinates")?;
    let mut theta = model.fixed_log_coordinates();
    theta.extend(model.residual_log_coordinates());
    theta.extend(SpdPoint::new(model.free_omega_matrix())?.coordinates()?);
    if let Some(block) = model.occasion_block.as_ref() {
        theta.extend(SpdPoint::new(block.pi.clone())?.coordinates()?);
    }
    if let Some(block) = model.period_block.as_ref() {
        theta.extend(SpdPoint::new(block.rho.clone())?.coordinates()?);
    }
    theta.extend(SpdPoint::new(model.group_chain[0].sigma_group.clone())?.coordinates()?);
    Ok(theta)
}

/// The plan at `theta` (see [`group_occasion_theta_coordinates`]), through the same chart
/// mutators a fit applies.
pub fn group_occasion_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    require_single_group_tier(model, "group_occasion_model_at_theta")?;
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let r = model.kappa_dimension();
    let m_pi = r * (r + 1) / 2;
    let u = model.period_dimension();
    let m_rho = u * (u + 1) / 2;
    let t = model.group_dimension();
    let m_group = t * (t + 1) / 2;
    if theta.len() != p + s + m + m_pi + m_rho + m_group {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {}",
            theta.len(),
            p + s + m + m_pi + m_rho + m_group
        )));
    }
    let omega_free =
        SpdPoint::from_coordinates(model.omega_free_dimension(), &theta[p + s..p + s + m])?;
    let mut candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_residual_log_coordinates(&theta[p..p + s])?
        .with_omega(&model.expand_omega_like(&omega_free.matrix))?;
    if m_pi > 0 {
        let pi = SpdPoint::from_coordinates(r, &theta[p + s + m..p + s + m + m_pi])?;
        candidate = candidate.with_pi(&pi.matrix)?;
    }
    if m_rho > 0 {
        let rho =
            SpdPoint::from_coordinates(u, &theta[p + s + m + m_pi..p + s + m + m_pi + m_rho])?;
        candidate = candidate.with_rho(&rho.matrix)?;
    }
    let sigma_group = SpdPoint::from_coordinates(t, &theta[p + s + m + m_pi + m_rho..])?;
    candidate = candidate.with_sigma_group(&sigma_group.matrix)?;
    Ok(candidate)
}

/// One group's own closure: its joint conditional mode (over `[kappa_g; latent_1; ...;
/// latent_m]`, each member's own latent block at its own width), Laplace NLL, and the exact
/// gradient/Hessian of its own contribution to the population `theta` objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionLaplaceClosure {
    pub group_label: String,
    pub member_subjects: Vec<SubjectId>,
    pub mode: Vec<f64>,
    pub posterior_variance: Vec<f64>,
    pub conditional_nll: f64,
    pub laplace_nll: f64,
    pub conditional_gradient: Vec<f64>,
    pub conditional_hessian: Vec<Vec<f64>>,
    pub logdet_gradient: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub termination: SearchTermination,
    pub gradient_norm: f64,
}

fn member_latent_width(model: &ExecutableModelPlan, schedule: &MemberSchedule) -> usize {
    let (occasion_schedule, period_schedule) = schedule;
    model.eta_dimension()
        + model.kappa_dimension() * occasion_schedule.group_count()
        + model.period_dimension()
            * period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count)
}

/// The plans at `theta` plus and minus `logdet_step` that the log-determinant difference
/// evaluates. They are the same for every group, so a population evaluation shares one.
fn theta_perturbations(model: &ExecutableModelPlan, logdet_step: f64) -> PerturbedPlans<'_> {
    PerturbedPlans::new(
        logdet_step,
        move || group_occasion_theta_coordinates(model),
        move |point| group_occasion_model_at_theta(model, point),
    )
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn group_occasion_laplace_closure(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    group_label: &str,
    policy: &RuntimePolicy,
    logdet_step: f64,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    pi_precomputed: Option<&OmegaPrecomputedDerivatives>,
    rho_precomputed: Option<&OmegaPrecomputedDerivatives>,
    sigma_group_precomputed: &OmegaPrecomputedDerivatives,
    seed: Option<&[f64]>,
    theta_plans: &PerturbedPlans<'_>,
) -> Result<GroupOccasionLaplaceClosure> {
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_ids().len();
    let group_r = model.group_dimension();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let u = model.period_dimension();

    let widths: Vec<usize> = schedules
        .iter()
        .map(|schedule| member_latent_width(model, schedule))
        .collect();
    let n_x = group_r + widths.iter().sum::<usize>();
    let pi_m = pi_precomputed.map_or(0, |precomputed| precomputed.m);
    let rho_m = rho_precomputed.map_or(0, |precomputed| precomputed.m);
    let theta_dim = p + s + omega_precomputed.m + pi_m + rho_m + sigma_group_precomputed.m;

    let mode_result = group_occasion_joint_mode_search(
        model,
        members,
        schedules,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = mode_result.mode.clone();

    let (_, joint_gradient, joint_hessian) = group_occasion_full_joint_gradient_hessian(
        model,
        members,
        schedules,
        &mode,
        policy.generic_ode_solver,
    )?;

    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = zero_matrix(theta_dim);
    let mut cross = vec![vec![0.0; n_x]; theta_dim];
    for i in 0..(p + s) {
        gradient[i] = joint_gradient[i];
        for j in 0..(p + s) {
            hessian[i][j] = joint_hessian[i][j];
        }
        for kx in 0..n_x {
            cross[i][kx] = joint_hessian[i][p + s + kx];
        }
    }

    let group_slots: Vec<usize> = (0..group_r).collect();
    add_spd_prior_block(
        &mode[..group_r],
        &model.group_chain[0].sigma_group,
        sigma_group_precomputed,
        p + s + omega_precomputed.m + pi_m + rho_m,
        &group_slots,
        &mut gradient,
        &mut cross,
        &mut hessian,
    )?;

    let mut leaf_offset = group_r;
    for (member_index, schedule) in schedules.iter().enumerate() {
        let (occasion_schedule, period_schedule) = schedule;
        let width_i = widths[member_index];
        let eta_slots: Vec<usize> = (leaf_offset..leaf_offset + q).collect();
        add_spd_prior_block(
            &mode[leaf_offset..leaf_offset + q],
            &model.omega,
            omega_precomputed,
            p + s,
            &eta_slots,
            &mut gradient,
            &mut cross,
            &mut hessian,
        )?;
        if let Some(pi_precomputed) = pi_precomputed {
            let block = model.occasion_block.as_ref().ok_or_else(|| {
                MantraError::Validation(
                    "group_occasion_laplace_closure was given pi_precomputed but the model has \
no occasion-level block"
                        .into(),
                )
            })?;
            for occasion_group in 0..occasion_schedule.group_count() {
                let start = leaf_offset + q + occasion_group * r;
                let slots: Vec<usize> = (start..start + r).collect();
                add_spd_prior_block(
                    &mode[start..start + r],
                    &block.pi,
                    pi_precomputed,
                    p + s + omega_precomputed.m,
                    &slots,
                    &mut gradient,
                    &mut cross,
                    &mut hessian,
                )?;
            }
        }
        if let Some(rho_precomputed) = rho_precomputed {
            let period_block = model.period_block.as_ref().ok_or_else(|| {
                MantraError::Validation(
                    "group_occasion_laplace_closure was given rho_precomputed but the model has \
no period-level block"
                        .into(),
                )
            })?;
            let period_base = leaf_offset + q + r * occasion_schedule.group_count();
            let period_group_count = period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count);
            for period_group in 0..period_group_count {
                let start = period_base + period_group * u;
                let slots: Vec<usize> = (start..start + u).collect();
                add_spd_prior_block(
                    &mode[start..start + u],
                    &period_block.rho,
                    rho_precomputed,
                    p + s + omega_precomputed.m + pi_m,
                    &slots,
                    &mut gradient,
                    &mut cross,
                    &mut hessian,
                )?;
            }
        }
        leaf_offset += width_i;
    }

    let latent_hessian: Vec<Vec<f64>> = (0..n_x)
        .map(|i| joint_hessian[p + s + i][p + s..p + s + n_x].to_vec())
        .collect();
    let mut latent_hessian_damping = 0.0_f64;
    let latent_lower = cholesky_with_damping_floor(&latent_hessian, &mut latent_hessian_damping)?;
    let mut latent_theta_sensitivity = vec![vec![0.0; theta_dim]; n_x];
    for c in 0..theta_dim {
        let solved = solve_cholesky(&latent_lower, &cross[c])?;
        for (kx, value) in solved.into_iter().enumerate() {
            latent_theta_sensitivity[kx][c] = -value;
        }
    }
    let mut total_hessian = zero_matrix(theta_dim);
    for c in 0..theta_dim {
        for e in 0..theta_dim {
            let mut value = hessian[c][e];
            for kx in 0..n_x {
                value += cross[c][kx] * latent_theta_sensitivity[kx][e];
            }
            total_hessian[c][e] = value;
        }
    }
    for c in 0..theta_dim {
        for e in (c + 1)..theta_dim {
            let averaged = 0.5 * (total_hessian[c][e] + total_hessian[e][c]);
            total_hessian[c][e] = averaged;
            total_hessian[e][c] = averaged;
        }
    }

    theta_plans.coordinates()?;
    let mut logdet_gradient = vec![0.0; theta_dim];
    for c in 0..theta_dim {
        let raw_logdet = |perturbed: &ExecutableModelPlan| -> Result<f64> {
            let result = group_occasion_joint_mode_search(
                perturbed,
                members,
                schedules,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                Some(&mode),
            )?;
            Ok(2.0 * (result.laplace_nll - result.conditional_nll)
                + n_x as f64 * (2.0 * std::f64::consts::PI).ln())
        };
        // Each side's plan is asked for just before that side is evaluated.
        logdet_gradient[c] = 0.5
            * (raw_logdet(theta_plans.plus(c, logdet_step)?)?
                - raw_logdet(theta_plans.minus(c, logdet_step)?)?)
            / (2.0 * logdet_step);
    }

    Ok(GroupOccasionLaplaceClosure {
        group_label: group_label.to_string(),
        member_subjects: members.iter().map(|s| s.subject.clone()).collect(),
        mode,
        posterior_variance: mode_result.posterior_variance,
        conditional_nll: mode_result.conditional_nll,
        laplace_nll: mode_result.laplace_nll,
        conditional_gradient: gradient,
        conditional_hessian: total_hessian,
        logdet_gradient,
        converged: mode_result.converged,
        iterations: mode_result.iterations,
        termination: mode_result.termination,
        gradient_norm: mode_result.gradient_norm,
    })
}

/// The population closure (see the module doc): groups evaluated in parallel, summed serially in
/// group-label order for bitwise thread-count invariance. Any group's failure aborts the whole
/// call, mirroring `group_population_closure::population_group_laplace_nll_closure`'s own choice.
#[allow(clippy::needless_range_loop)]
pub fn population_group_occasion_laplace_nll_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupOccasionModeCache>,
) -> Result<GroupOccasionPopulationClosure> {
    require_single_group_tier(model, "population_group_occasion_laplace_nll_closure")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_occasion_laplace_nll_closure needs a group-level block".into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "population_group_occasion_laplace_nll_closure needs an occasion-level block".into(),
        ));
    }
    let membership = resolve_group_membership(model, population)?;
    let mut groups: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        groups
            .entry(path[0].clone())
            .or_default()
            .push(subject.clone());
    }
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let pi_precomputed = model
        .occasion_block
        .as_ref()
        .map(|block| OmegaPrecomputedDerivatives::new(&block.pi))
        .transpose()?;
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|block| OmegaPrecomputedDerivatives::new(&block.rho))
        .transpose()?;
    let sigma_group_precomputed =
        OmegaPrecomputedDerivatives::new(&model.group_chain[0].sigma_group)?;

    let ordered: Vec<(&String, &Vec<SubjectId>)> = groups.iter().collect();
    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(
            mantra_exec::Axis::Group,
            &ordered,
            |(label, subject_ids)| {
                let members: Vec<&SubjectEvents> = subject_ids
                    .iter()
                    .map(|id| {
                        *subjects_by_id.get(id).expect(
                            "resolve_group_membership only names subjects present in the population",
                        )
                    })
                    .collect();
                let schedules: Vec<MemberSchedule> = members
                    .iter()
                    .map(|subject| build_subject_schedules_with_period(model, subject))
                    .collect::<Result<Vec<_>>>()?;
                group_occasion_laplace_closure(
                    model,
                    &members,
                    &schedules,
                    label,
                    policy,
                    logdet_step,
                    &omega_precomputed,
                    pi_precomputed.as_ref(),
                    rho_precomputed.as_ref(),
                    &sigma_group_precomputed,
                    warm_start.and_then(|cache| cache.seed_for(label)),
                    &theta_plans,
                )
            },
        )
    };
    let group_closures = mantra_exec::scope(policy.num_threads, evaluate_all)?;
    // Re-derives today's exact fail-fast contract from the per-group `Result`s above -- kept as a
    // separate step so the batched sibling below can reduce each population's own group results
    // independently instead (issue #229).
    let group_closures: Vec<GroupOccasionLaplaceClosure> =
        group_closures.into_iter().collect::<Result<Vec<_>>>()?;

    Ok(assemble_group_occasion_population_closure(
        theta_dim,
        group_closures,
    ))
}

/// Shared post-dispatch assembly for [`population_group_occasion_laplace_nll_closure`] and its
/// batched sibling [`population_group_occasion_laplace_nll_closure_batched`] (issue #229):
/// identical to that function's own body, factored out so a batched multi-population dispatch
/// cannot silently diverge from the single-population path. Infallible: every group in
/// `group_closures` has already succeeded by the time this is called.
#[allow(clippy::needless_range_loop)]
fn assemble_group_occasion_population_closure(
    theta_dim: usize,
    group_closures: Vec<GroupOccasionLaplaceClosure>,
) -> GroupOccasionPopulationClosure {
    let mut objective = 0.0;
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = zero_matrix(theta_dim);
    for closure in &group_closures {
        objective += closure.laplace_nll;
        for c in 0..theta_dim {
            gradient[c] += closure.conditional_gradient[c] + closure.logdet_gradient[c];
            for e in 0..theta_dim {
                hessian[c][e] += closure.conditional_hessian[c][e];
            }
        }
    }

    GroupOccasionPopulationClosure {
        objective,
        gradient,
        hessian,
        group_closures,
    }
}

/// Same per-group computation as [`population_group_occasion_laplace_nll_closure`], but over
/// several independent replicate populations in **one** rayon dispatch instead of one dispatch per
/// population (issue #229 -- see
/// [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`](
/// crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_batched_cached)
/// for the general rationale), honoring `policy.num_threads` the same way that Shape-A sibling
/// does. `warm_start` applies identically to every replicate; every existing caller of this
/// pattern (`monte_carlo_group_occasion_score_information`) already passes `None`.
pub fn population_group_occasion_laplace_nll_closure_batched(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupOccasionModeCache>,
) -> Result<Vec<Result<GroupOccasionPopulationClosure>>> {
    require_single_group_tier(
        model,
        "population_group_occasion_laplace_nll_closure_batched",
    )?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_occasion_laplace_nll_closure_batched needs a group-level block"
                .into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "population_group_occasion_laplace_nll_closure_batched needs an occasion-level block"
                .into(),
        ));
    }
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let pi_precomputed = model
        .occasion_block
        .as_ref()
        .map(|block| OmegaPrecomputedDerivatives::new(&block.pi))
        .transpose()?;
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|block| OmegaPrecomputedDerivatives::new(&block.rho))
        .transpose()?;
    let sigma_group_precomputed =
        OmegaPrecomputedDerivatives::new(&model.group_chain[0].sigma_group)?;

    struct GroupWorkItem<'a> {
        p_idx: usize,
        label: &'a String,
        members: Vec<&'a SubjectEvents>,
    }
    let mut per_population_membership = Vec::with_capacity(populations.len());
    for population in populations {
        let membership = resolve_group_membership(model, population)?;
        let mut groups: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
        for (subject, path) in &membership.subject_group_path {
            groups
                .entry(path[0].clone())
                .or_default()
                .push(subject.clone());
        }
        let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|subject| (&subject.subject, subject))
            .collect();
        per_population_membership.push((groups, subjects_by_id));
    }
    // Population-major, group-order-minor (sorted label order, same as the single-population
    // path's `BTreeMap` iteration): the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
    let mut work: Vec<GroupWorkItem> = Vec::new();
    for (p_idx, (groups, subjects_by_id)) in per_population_membership.iter().enumerate() {
        for (label, subject_ids) in groups {
            let members: Vec<&SubjectEvents> = subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            work.push(GroupWorkItem {
                p_idx,
                label,
                members,
            });
        }
    }
    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Group, &work, |item| {
            let result = (|| {
                let schedules: Vec<MemberSchedule> = item
                    .members
                    .iter()
                    .map(|subject| build_subject_schedules_with_period(model, subject))
                    .collect::<Result<Vec<_>>>()?;
                group_occasion_laplace_closure(
                    model,
                    &item.members,
                    &schedules,
                    item.label,
                    policy,
                    logdet_step,
                    &omega_precomputed,
                    pi_precomputed.as_ref(),
                    rho_precomputed.as_ref(),
                    &sigma_group_precomputed,
                    warm_start.and_then(|cache| cache.seed_for(item.label)),
                    &theta_plans,
                )
            })();
            (item.p_idx, result)
        })
    };
    let group_closures = mantra_exec::scope(policy.num_threads, evaluate_all)?;

    let mut per_population: Vec<Vec<Result<GroupOccasionLaplaceClosure>>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, result) in group_closures {
        per_population[p_idx].push(result);
    }

    Ok(per_population
        .into_iter()
        .map(|results| {
            let group_closures = results.into_iter().collect::<Result<Vec<_>>>()?;
            Ok(assemble_group_occasion_population_closure(
                theta_dim,
                group_closures,
            ))
        })
        .collect())
}

/// The population-level reduction (see the module doc): `objective` is the sum of every group's
/// own Laplace NLL, `gradient`/`hessian` the sum of every group's own conditional gradient/Hessian
/// (plus each group's own logdet-gradient contribution folded into `gradient`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupOccasionPopulationClosure {
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub group_closures: Vec<GroupOccasionLaplaceClosure>,
}

impl GroupOccasionPopulationClosure {
    /// Records every group's accepted mode into `cache`, for the next evaluation's warm start
    /// (mirroring `group_population_closure::GroupPopulationClosure::record_modes`).
    pub fn record_modes(&self, cache: &mut GroupOccasionModeCache) {
        for closure in &self.group_closures {
            cache.record(closure.group_label.clone(), closure.mode.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration,
    };
    use mantra_model::RuntimePolicy;

    /// One subject-level eta, one occasion-level kappa (`every_nth: 2`), one group-level kappa on
    /// a declared `SITE` covariate — `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_GROUP)`.
    fn group_occasion_model() -> ExecutableModelPlan {
        let package = serde_json::json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-population-closure-test",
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

    fn subject(id: &str, site: &str, dv: [f64; 4]) -> SubjectEvents {
        let covariate = EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-1),
            source_row: 0,
            event: EventKind::CovariateValue {
                covariate: "SITE".into(),
                value: Some(mantra_data::SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let dose = |row: usize, time: f64| EventRecord {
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
        };
        let observe = |row: usize, time: f64, value: f64| EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        SubjectEvents {
            subject: SubjectId(id.into()),
            events: vec![
                covariate,
                dose(1, 0.0),
                observe(2, 1.0, dv[0]),
                dose(3, 12.0),
                observe(4, 13.0, dv[1]),
                dose(5, 24.0),
                observe(6, 25.0, dv[2]),
                dose(7, 36.0),
                observe(8, 37.0, dv[3]),
            ],
        }
    }

    /// Two groups ("A", "B") of one occasion-block subject each, deterministic (no RNG) DV
    /// values, each subject's 4 doses split into 2 occasion instances by `every_nth: 2`.
    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = group_occasion_model();
        let subjects = vec![
            subject("a1", "A", [2.4, 2.0, 1.8, 1.5]),
            subject("b1", "B", [3.3, 2.8, 2.5, 2.1]),
        ];
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical {
                        levels: vec!["A".into(), "B".into()],
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        };
        (model, population)
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-10,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    #[test]
    fn theta_names_match_group_occasion_theta_coordinates_length_and_order() {
        let (model, _) = fixture();
        let names = theta_parameter_names(&model);
        let p = model.fixed_parameter_ids.len();
        let s = model.residual_parameter_ids().len();
        // p + s + omega(1) + pi(1) + sigma_group(1), no rho (no period block).
        assert_eq!(names.len(), p + s + 3);
        assert_eq!(names[p + s], "omega_log_cholesky_0_0");
        assert_eq!(names[p + s + 1], "pi_log_cholesky_0_0");
        assert_eq!(names.last().unwrap(), "sigma_group_log_cholesky_0_0");
        assert_eq!(
            group_occasion_theta_coordinates(&model).unwrap().len(),
            names.len()
        );
    }

    #[test]
    fn gradient_matches_finite_differences_of_the_closures_own_objective() {
        let (model, population) = fixture();
        let policy = policy();
        let logdet_step = 1e-4;
        let closure = population_group_occasion_laplace_nll_closure(
            &model,
            &population,
            &policy,
            logdet_step,
            None,
        )
        .unwrap();
        assert_eq!(closure.group_closures.len(), 2);
        assert!(closure.group_closures.iter().all(|g| g.converged));

        let objective_at = |point: &[f64]| -> f64 {
            let perturbed = group_occasion_model_at_theta(&model, point).unwrap();
            population_group_occasion_laplace_nll_closure(
                &perturbed,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap()
            .objective
        };
        let theta = group_occasion_theta_coordinates(&model).unwrap();
        assert!((closure.objective - objective_at(&theta)).abs() < 1e-9);

        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
            let exact = closure.gradient[c];
            assert!(
                (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                "theta[{c}]: exact {exact} vs fd {fd}"
            );
        }
        // The log-determinant candidate contributes something non-trivial on at least one
        // coordinate, or the term would be silently dropped without this test noticing.
        assert!(closure
            .group_closures
            .iter()
            .any(|g| g.logdet_gradient.iter().any(|value| value.abs() > 1e-4)));
    }

    /// The conditional-term Hessian (implicit function theorem) is the derivative of the exact
    /// conditional-term gradient (envelope theorem) — checked directly, independent of the
    /// logdet candidate, mirroring `group_population_closure`'s own analogous test.
    #[test]
    fn conditional_hessian_matches_finite_differences_of_the_conditional_gradient() {
        let (model, population) = fixture();
        let policy = policy();
        let membership =
            mantra_engine::group_membership::resolve_group_membership(&model, &population).unwrap();
        let mut groups: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
        for (subject, path) in &membership.subject_group_path {
            groups
                .entry(path[0].clone())
                .or_default()
                .push(subject.clone());
        }
        let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|subject| (&subject.subject, subject))
            .collect();
        let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
        let pi_precomputed = model
            .occasion_block
            .as_ref()
            .map(|block| OmegaPrecomputedDerivatives::new(&block.pi))
            .transpose()
            .unwrap();
        let sigma_group_precomputed =
            OmegaPrecomputedDerivatives::new(&model.group_chain[0].sigma_group).unwrap();
        let (label, subject_ids) = groups.iter().next().unwrap();
        let members: Vec<&SubjectEvents> = subject_ids
            .iter()
            .map(|id| *subjects_by_id.get(id).unwrap())
            .collect();
        let schedules: Vec<MemberSchedule> = members
            .iter()
            .map(|subject| build_subject_schedules_with_period(&model, subject).unwrap())
            .collect();

        let conditional_gradient_at = |point: &[f64]| -> Vec<f64> {
            let perturbed = group_occasion_model_at_theta(&model, point).unwrap();
            let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(&perturbed).unwrap();
            let pi_precomputed = perturbed
                .occasion_block
                .as_ref()
                .map(|block| OmegaPrecomputedDerivatives::new(&block.pi))
                .transpose()
                .unwrap();
            let sigma_group_precomputed =
                OmegaPrecomputedDerivatives::new(&perturbed.group_chain[0].sigma_group).unwrap();
            let theta_plans = theta_perturbations(&perturbed, 1e-4);
            group_occasion_laplace_closure(
                &perturbed,
                &members,
                &schedules,
                label,
                &policy,
                1e-4,
                &omega_precomputed,
                pi_precomputed.as_ref(),
                None,
                &sigma_group_precomputed,
                None,
                &theta_plans,
            )
            .unwrap()
            .conditional_gradient
        };
        let theta = group_occasion_theta_coordinates(&model).unwrap();
        let closure = group_occasion_laplace_closure(
            &model,
            &members,
            &schedules,
            label,
            &policy,
            1e-4,
            &omega_precomputed,
            pi_precomputed.as_ref(),
            None,
            &sigma_group_precomputed,
            None,
            &theta_perturbations(&model, 1e-4),
        )
        .unwrap();
        let step = 1e-4;
        for c in 0..theta.len() {
            let mut plus = theta.clone();
            plus[c] += step;
            let mut minus = theta.clone();
            minus[c] -= step;
            let (g_plus, g_minus) = (
                conditional_gradient_at(&plus),
                conditional_gradient_at(&minus),
            );
            for e in 0..theta.len() {
                let fd = (g_plus[e] - g_minus[e]) / (2.0 * step);
                assert!(
                    (closure.conditional_hessian[c][e] - fd).abs()
                        < 1e-3 * closure.conditional_hessian[c][e].abs().max(1.0),
                    "hessian[{c}][{e}] = {} vs fd {fd}",
                    closure.conditional_hessian[c][e]
                );
            }
        }
    }

    #[test]
    fn closure_is_bitwise_identical_across_thread_counts() {
        let (model, population) = fixture();
        let one = population_group_occasion_laplace_nll_closure(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(1),
                ..policy()
            },
            1e-4,
            None,
        )
        .unwrap();
        let four = population_group_occasion_laplace_nll_closure(
            &model,
            &population,
            &RuntimePolicy {
                num_threads: Some(4),
                ..policy()
            },
            1e-4,
            None,
        )
        .unwrap();
        assert_eq!(one.objective, four.objective);
        assert_eq!(one.gradient, four.gradient);
        assert_eq!(one.hessian, four.hessian);
    }

    /// Issue #229: `population_group_occasion_laplace_nll_closure_batched` dispatches several
    /// populations' group evaluations in one rayon call instead of one call per population. Locks
    /// in the property the fix depends on: the batched call over N populations reproduces exactly
    /// what calling the single-population function N times, in order, gives.
    #[test]
    fn batched_matches_sequential_calls() {
        let (model, population) = fixture();
        let populations = vec![population.clone(), population.clone(), population];

        for num_threads in [None, Some(1), Some(4)] {
            let policy = RuntimePolicy {
                num_threads,
                ..policy()
            };
            let sequential: Vec<GroupOccasionPopulationClosure> = populations
                .iter()
                .map(|population| {
                    population_group_occasion_laplace_nll_closure(
                        &model, population, &policy, 1e-4, None,
                    )
                    .unwrap()
                })
                .collect();
            let batched: Vec<GroupOccasionPopulationClosure> =
                population_group_occasion_laplace_nll_closure_batched(
                    &model,
                    &populations,
                    &policy,
                    1e-4,
                    None,
                )
                .unwrap()
                .into_iter()
                .map(|result| result.unwrap())
                .collect();
            assert_eq!(sequential, batched, "num_threads = {num_threads:?}");
        }
    }
}
