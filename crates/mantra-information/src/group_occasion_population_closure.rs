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
//! sigma_group_log_cholesky per tier]` — `population_conditional_nll_closure::theta_parameter_names`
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
//! **Scope.** One tree of group tiers of any depth (issue #512,
//! `mantra_engine::group_membership::require_connected_group_tree`): the unit is the top-level
//! group, its hub holds every group of every tier below it, and each tier has one covariance block
//! in theta whatever number of its groups the hub holds. Any unit's failure aborts the whole call,
//! mirroring `group_population_closure.rs`'s own "no partial-failure capture this phase" choice.

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership, GroupChainUnit,
    GroupMembership, UnitHub,
};
use mantra_engine::group_occasion_execution::{
    group_occasion_full_joint_observation_term, group_occasion_joint_mode_search,
    group_occasion_prior_blocks, GroupOccasionModeCache, MemberSchedule,
};
use mantra_engine::occasion_execution::SearchTermination;
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::latent_elimination::{eliminate_latent, BlockRegularization, LatentPriorChart};
use crate::perturbed_plans::{half_logdet_central_differences, PerturbedLogdet, PerturbedPlans};
use crate::population_conditional_nll_closure::{
    theta_parameter_names, OmegaPrecomputedDerivatives,
};
use crate::zero_matrix;

/// `theta = [fixed_log; residual_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
/// sigma_group_log_cholesky per tier]`, the group+occasion/period analogue of both
/// `group_population_closure::group_theta_coordinates` and
/// `occasion_population_closure::occasion_theta_coordinates`.
pub fn group_occasion_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    require_connected_group_tree(model, "group_occasion_theta_coordinates")?;
    let mut theta = model.fixed_log_coordinates();
    // The free coordinates throughout (issue #325): a held parameter, or a block with every effect
    // held, adds none.
    theta.extend(model.free_residual_log_coordinates());
    if model.omega_free_dimension() > 0 {
        theta.extend(model.free_omega_chart_point()?.coordinates()?);
    }
    if model.occasion_block.is_some() && model.pi_free_dimension() > 0 {
        theta.extend(model.free_pi_chart_point()?.coordinates()?);
    }
    if model.period_block.is_some() && model.rho_free_dimension() > 0 {
        theta.extend(model.free_rho_chart_point()?.coordinates()?);
    }
    for tier in 0..model.group_chain.len() {
        if model.group_free_dimension(tier) > 0 {
            theta.extend(model.free_group_chart_point(tier)?.coordinates()?);
        }
    }
    Ok(theta)
}

/// The plan at `theta` (see [`group_occasion_theta_coordinates`]), through the same chart
/// mutators a fit applies.
pub fn group_occasion_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    require_connected_group_tree(model, "group_occasion_model_at_theta")?;
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let m_pi = model.pi_coordinate_dimension();
    let m_rho = model.rho_coordinate_dimension();
    let m_group: usize = (0..model.group_chain.len())
        .map(|tier| model.group_coordinate_dimension(tier))
        .sum();
    if theta.len() != p + s + m + m_pi + m_rho + m_group {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {}",
            theta.len(),
            p + s + m + m_pi + m_rho + m_group
        )));
    }
    model.reject_structured_omega("group_occasion_population_closure")?;
    let mut candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_free_residual_log_coordinates(&theta[p..p + s])?
        .with_free_omega_coordinates(&theta[p + s..p + s + m])?;
    if m_pi > 0 {
        candidate = candidate.with_free_pi_coordinates(&theta[p + s + m..p + s + m + m_pi])?;
    }
    if m_rho > 0 {
        candidate = candidate
            .with_free_rho_coordinates(&theta[p + s + m + m_pi..p + s + m + m_pi + m_rho])?;
    }
    let mut start = p + s + m + m_pi + m_rho;
    for tier in 0..model.group_chain.len() {
        let end = start + model.group_coordinate_dimension(tier);
        candidate = candidate.with_free_group_coordinates(tier, &theta[start..end])?;
        start = end;
    }
    Ok(candidate)
}

/// One top-level unit's own closure: its joint conditional mode (over `[hub; latent_1; ...;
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
    /// `laplace_nll` decomposed into the members' endpoint terms, the priors at the level each
    /// is added and the unit's Laplace correction (issue #225). Absent where it was not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<mantra_engine::objective_decomposition::SubjectObjectiveDecomposition>>,
    pub conditional_gradient: Vec<f64>,
    pub conditional_hessian: Vec<Vec<f64>>,
    pub logdet_gradient: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub termination: SearchTermination,
    pub gradient_norm: f64,
    /// What this block's closure says of how its terms were reached (issue #276): a shifted
    /// elimination factor, log-determinant re-solves that stopped short. Omitted where neither.
    #[serde(default, skip_serializing_if = "BlockRegularization::is_none")]
    pub regularization: BlockRegularization,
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
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    group_label: &str,
    policy: &RuntimePolicy,
    logdet_step: f64,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    pi_precomputed: Option<&OmegaPrecomputedDerivatives>,
    rho_precomputed: Option<&OmegaPrecomputedDerivatives>,
    sigma_group_precomputed: &[OmegaPrecomputedDerivatives],
    seed: Option<&[f64]>,
    theta_plans: &PerturbedPlans<'_>,
) -> Result<GroupOccasionLaplaceClosure> {
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let q = model.eta_dimension();

    let widths: Vec<usize> = schedules
        .iter()
        .map(|schedule| member_latent_width(model, schedule))
        .collect();
    let n_x = hub.dimension + widths.iter().sum::<usize>();
    let pi_m = pi_precomputed.map_or(0, |precomputed| precomputed.m);
    let rho_m = rho_precomputed.map_or(0, |precomputed| precomputed.m);
    // Where each tier's covariance coordinates start in theta.
    let mut theta_dim = p + s + omega_precomputed.m + pi_m + rho_m;
    let tier_offsets: Vec<usize> = sigma_group_precomputed
        .iter()
        .map(|precomputed| {
            let start = theta_dim;
            theta_dim += precomputed.m;
            start
        })
        .collect();

    let mode_result = group_occasion_joint_mode_search(
        model,
        hub,
        members,
        schedules,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = mode_result.mode.clone();

    // The latent vector is eliminated in the basis where its priors are the identity (issue
    // #280, `latent_elimination`), block by block in the order the search whitened it by:
    // the covariance of each group of the hub, then each member's `Omega`, its `Pi` once per occasion group and its `Rho`
    // once per period group.
    let (_, observation_gradient, observation_hessian) =
        group_occasion_full_joint_observation_term(
            model,
            hub,
            members,
            schedules,
            &mode,
            policy.generic_ode_solver,
        )?;
    // The engine's tensor holds every residual parameter; a held one is no coordinate (issue #325).
    let (observation_gradient, observation_hessian) =
        crate::population_conditional_nll_closure::restrict_to_free_residuals(
            model,
            p,
            observation_gradient,
            observation_hessian,
        );
    let whitening = PriorWhitening::new(group_occasion_prior_blocks(model, hub, schedules)?, n_x)?;
    let mut charts: Vec<LatentPriorChart<'_>> = hub
        .groups
        .iter()
        .map(|&(_, tier)| LatentPriorChart {
            precomputed: &sigma_group_precomputed[tier],
            theta_offset: tier_offsets[tier],
        })
        .collect();
    for (occasion_schedule, period_schedule) in schedules {
        if q > 0 {
            charts.push(LatentPriorChart {
                precomputed: omega_precomputed,
                theta_offset: p + s,
            });
        }
        let occasion_groups = occasion_schedule.group_count();
        if occasion_groups > 0 && model.occasion_block.is_some() {
            let pi_precomputed = pi_precomputed.ok_or_else(|| {
                MantraError::Validation(
                    "group_occasion_laplace_closure has occasion groups but no pi_precomputed"
                        .into(),
                )
            })?;
            charts.extend((0..occasion_groups).map(|_| LatentPriorChart {
                precomputed: pi_precomputed,
                theta_offset: p + s + omega_precomputed.m,
            }));
        }
        let period_groups = period_schedule
            .as_ref()
            .map_or(0, SubjectPeriodSchedule::group_count);
        if period_groups > 0 && model.period_block.is_some() {
            let rho_precomputed = rho_precomputed.ok_or_else(|| {
                MantraError::Validation(
                    "group_occasion_laplace_closure has period groups but no rho_precomputed"
                        .into(),
                )
            })?;
            charts.extend((0..period_groups).map(|_| LatentPriorChart {
                precomputed: rho_precomputed,
                theta_offset: p + s + omega_precomputed.m + pi_m,
            }));
        }
    }
    let elimination = eliminate_latent(
        p + s,
        theta_dim,
        &observation_gradient,
        &observation_hessian,
        &whitening,
        &mode_result.whitened_mode,
        &charts,
    )?;

    let mut logdet_gradient = vec![0.0; theta_dim];
    let logdet_differences = half_logdet_central_differences(
        theta_plans,
        logdet_step,
        0..theta_dim,
        &mut logdet_gradient,
        |perturbed, _, _| {
            let result = group_occasion_joint_mode_search(
                perturbed,
                hub,
                members,
                schedules,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                Some(&mode),
            )?;
            // `0.5 ln|W|` is what is differenced, the block's log-determinant in the basis
            // where its priors are the identity; the priors' own part of `0.5 ln|H|` is
            // subtracted in closed form below (`LatentElimination::half_prior_logdet_gradient`).
            Ok(PerturbedLogdet {
                value: result.whitened_hessian_log_determinant,
                converged: result.converged,
            })
        },
    )?;
    elimination.half_logdet_gradient(&mut logdet_gradient);
    let regularization = BlockRegularization::new(&elimination, logdet_differences);

    Ok(GroupOccasionLaplaceClosure {
        group_label: group_label.to_string(),
        member_subjects: members.iter().map(|s| s.subject.clone()).collect(),
        mode,
        posterior_variance: mode_result.posterior_variance,
        conditional_nll: mode_result.conditional_nll,
        laplace_nll: mode_result.laplace_nll,
        objective_decomposition: mode_result.objective_decomposition.clone(),
        conditional_gradient: elimination.gradient,
        conditional_hessian: elimination.hessian,
        logdet_gradient,
        converged: mode_result.converged,
        iterations: mode_result.iterations,
        termination: mode_result.termination,
        gradient_norm: mode_result.gradient_norm,
        regularization,
    })
}

/// The population's groups by subject, and its top-level units in label order.
fn top_level_units(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<(GroupMembership, Vec<GroupChainUnit>)> {
    let membership = resolve_group_membership(model, population)?;
    let mut units = group_chain_units(model, &membership);
    units.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    Ok((membership, units))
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
    require_connected_group_tree(model, "population_group_occasion_laplace_nll_closure")?;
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
    let (membership, ordered) = top_level_units(model, population)?;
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
        .map(|_| OmegaPrecomputedDerivatives::for_pi(model))
        .transpose()?;
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|_| OmegaPrecomputedDerivatives::for_rho(model))
        .transpose()?;
    let sigma_group_precomputed = (0..model.group_chain.len())
        .map(|tier| OmegaPrecomputedDerivatives::for_group(model, tier))
        .collect::<Result<Vec<_>>>()?;

    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Group, &ordered, |unit| {
            let label = &unit.root_label;
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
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
            let hub = UnitHub::of_unit(model, unit, &membership, &members)?;
            group_occasion_laplace_closure(
                model,
                &hub,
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
            // The call stops at its first failing group: say which one it was.
            .map_err(|error| mantra_engine::occasion_execution::in_block("group", label, error))
        })
    };
    let group_closures =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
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
    require_connected_group_tree(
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
        .map(|_| OmegaPrecomputedDerivatives::for_pi(model))
        .transpose()?;
    let rho_precomputed = model
        .period_block
        .as_ref()
        .map(|_| OmegaPrecomputedDerivatives::for_rho(model))
        .transpose()?;
    let sigma_group_precomputed = (0..model.group_chain.len())
        .map(|tier| OmegaPrecomputedDerivatives::for_group(model, tier))
        .collect::<Result<Vec<_>>>()?;

    struct GroupWorkItem<'a> {
        p_idx: usize,
        unit: &'a GroupChainUnit,
        membership: &'a GroupMembership,
        members: Vec<&'a SubjectEvents>,
    }
    let mut per_population_membership = Vec::with_capacity(populations.len());
    for population in populations {
        let (membership, units) = top_level_units(model, population)?;
        let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|subject| (&subject.subject, subject))
            .collect();
        per_population_membership.push((membership, units, subjects_by_id));
    }
    // Population-major, group-order-minor (sorted label order, same as the single-population
    // path's `BTreeMap` iteration): the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
    let mut work: Vec<GroupWorkItem> = Vec::new();
    for (p_idx, (membership, units, subjects_by_id)) in per_population_membership.iter().enumerate()
    {
        for unit in units {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            work.push(GroupWorkItem {
                p_idx,
                unit,
                membership,
                members,
            });
        }
    }
    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Group, &work, |item| {
            let label = &item.unit.root_label;
            let result = (|| {
                let schedules: Vec<MemberSchedule> = item
                    .members
                    .iter()
                    .map(|subject| build_subject_schedules_with_period(model, subject))
                    .collect::<Result<Vec<_>>>()?;
                let hub = UnitHub::of_unit(model, item.unit, item.membership, &item.members)?;
                group_occasion_laplace_closure(
                    model,
                    &hub,
                    &item.members,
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
                .map_err(|error| mantra_engine::occasion_execution::in_block("group", label, error))
            })();
            (item.p_idx, result)
        })
    };
    let group_closures = mantra_engine::prepared::region_over(
        populations
            .iter()
            .map(|population| population.subjects.as_slice()),
        policy.num_threads,
        evaluate_all,
    )?;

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
            record_values: Default::default(),
            nominal_time: None,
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
        };
        let observe = |row: usize, time: f64, value: f64| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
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
        let s = model.residual_parameter_count();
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

    /// Issue #325: the closure's gradient over the free theta of a plan holding a structural
    /// parameter, the first of two residual scales, the subject-level Omega group or the occasion
    /// level's Pi group (a block with every effect held has no coordinate), against central
    /// differences of the closure's own objective.
    #[test]
    fn gradient_matches_finite_differences_with_a_parameter_or_group_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "SIGMA_ADD", "value": 0.05, "unit": {"symbol": "mg/L"},
                "domain": "nonnegative", "role": "residual"
            }));
        value["endpoints"][0]["likelihood"] = serde_json::json!({
            "kind": "combined_normal", "sigma_add": "SIGMA_ADD", "sigma_prop": "SIGMA_PROP"
        });
        let two_residuals = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        for target in [
            HeldTarget::Parameter { id: id("V") },
            HeldTarget::Parameter {
                id: id("SIGMA_ADD"),
            },
            HeldTarget::RandomEffectGroup {
                block: id("IIV"),
                effects: vec![id("ETA_CL")],
            },
            HeldTarget::RandomEffectGroup {
                block: id("IOV"),
                effects: vec![id("KAPPA_CL")],
            },
        ] {
            let label = format!("{target:?}");
            let request = HeldParameterRequest::new(vec![target]);
            let model = two_residuals
                .with_held_parameters(
                    &resolve_held_parameters(&two_residuals.model, &request).unwrap(),
                )
                .unwrap();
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
            let theta = group_occasion_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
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
            let step = 1e-4;
            for c in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[c] += step;
                minus[c] -= step;
                let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
                let exact = closure.gradient[c];
                assert!(
                    (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                    "{label}: theta[{c}]: exact {exact} vs fd {fd}"
                );
            }
        }
    }

    /// Issue #325: a held interior covariance cell and a held correlation between two subject-level
    /// effects on the group+occasion closure, against central differences of the closure's own objective
    /// over the free theta: the moving basis' dependent entry, read through the held chart, must
    /// carry the chain term the dropped coordinate leaves behind.
    #[test]
    fn gradient_matches_finite_differences_with_a_cell_or_correlation_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["random_effects"][0]["effects"] = serde_json::json!(["ETA_CL", "ETA_V"]);
        value["random_effects"][0]["covariance"] = serde_json::json!([[0.09, 0.02], [0.02, 0.06]]);
        value["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]
        });
        let two_effects = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        for correlation in [false, true] {
            let (block, effects) = (id("IIV"), [id("ETA_CL"), id("ETA_V")]);
            let request = HeldParameterRequest::new(vec![if correlation {
                HeldTarget::CorrelationCell { block, effects }
            } else {
                HeldTarget::CovarianceCell { block, effects }
            }]);
            let label = if correlation { "correlation" } else { "cell" };
            let model = two_effects
                .with_held_parameters(
                    &resolve_held_parameters(&two_effects.model, &request).unwrap(),
                )
                .unwrap();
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
            let theta = group_occasion_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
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
            let step = 1e-4;
            for c in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[c] += step;
                minus[c] -= step;
                let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
                let exact = closure.gradient[c];
                assert!(
                    (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                    "{label}: theta[{c}]: exact {exact} vs fd {fd}"
                );
            }
        }
    }

    /// Issue #325: the group+occasion closure's gradient with an interior Pi cell, or a Pi
    /// correlation, held between two occasion-level effects, against central differences of the
    /// closure's own objective over the free theta.
    #[test]
    fn gradient_matches_finite_differences_with_a_pi_cell_or_correlation_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["random_effects"][1]["effects"] = serde_json::json!(["KAPPA_CL", "KAPPA_V"]);
        value["random_effects"][1]["covariance"] =
            serde_json::json!([[0.04, 0.012], [0.012, 0.03]]);
        value["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_V"}}]
        });
        let two_effects = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        let free_dimension = group_occasion_theta_coordinates(&two_effects)
            .unwrap()
            .len();
        for correlation in [false, true] {
            let (block, effects) = (id("IOV"), [id("KAPPA_CL"), id("KAPPA_V")]);
            let request = HeldParameterRequest::new(vec![if correlation {
                HeldTarget::CorrelationCell { block, effects }
            } else {
                HeldTarget::CovarianceCell { block, effects }
            }]);
            let label = if correlation { "correlation" } else { "cell" };
            let model = two_effects
                .with_held_parameters(
                    &resolve_held_parameters(&two_effects.model, &request).unwrap(),
                )
                .unwrap();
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
            let theta = group_occasion_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), free_dimension - 1, "{label}");
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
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
            let step = 1e-4;
            for c in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[c] += step;
                minus[c] -= step;
                let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
                let exact = closure.gradient[c];
                assert!(
                    (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                    "{label}: theta[{c}]: exact {exact} vs fd {fd}"
                );
            }
        }
    }

    /// Issue #325: the group+occasion closure's gradient with a cell of the group tier's own
    /// `Sigma_group` held, against central differences of the closure's objective over the free
    /// theta: the group tier's offset follows Omega's, Pi's and Rho's own free counts.
    #[test]
    fn gradient_matches_finite_differences_with_a_group_tier_cell_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        use mantra_model::SemanticId;
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["random_effects"][2]["effects"] = serde_json::json!(["KAPPA_GROUP", "KAPPA_GROUP_V"]);
        value["random_effects"][2]["covariance"] =
            serde_json::json!([[0.04, 0.012], [0.012, 0.05]]);
        value["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_GROUP_V"}}]
        });
        let two_effects = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        let free_dimension = group_occasion_theta_coordinates(&two_effects)
            .unwrap()
            .len();
        let request = HeldParameterRequest::new(vec![HeldTarget::CovarianceCell {
            block: id("IOG"),
            effects: [id("KAPPA_GROUP"), id("KAPPA_GROUP_V")],
        }]);
        let model = two_effects
            .with_held_parameters(&resolve_held_parameters(&two_effects.model, &request).unwrap())
            .unwrap();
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
        let theta = group_occasion_theta_coordinates(&model).unwrap();
        assert_eq!(theta.len(), free_dimension - 1);
        assert_eq!(theta.len(), theta_parameter_names(&model).len());
        assert_eq!(closure.gradient.len(), theta.len());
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
        let step = 1e-4;
        for c in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[c] += step;
            minus[c] -= step;
            let fd = (objective_at(&plus) - objective_at(&minus)) / (2.0 * step);
            let exact = closure.gradient[c];
            assert!(
                (exact - fd).abs() < 2e-4 * exact.abs().max(1.0),
                "theta[{c}]: exact {exact} vs fd {fd}"
            );
        }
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
        let sigma_group_precomputed = [OmegaPrecomputedDerivatives::for_group(&model, 0).unwrap()];
        let (label, subject_ids) = groups.iter().next().unwrap();
        let members: Vec<&SubjectEvents> = subject_ids
            .iter()
            .map(|id| *subjects_by_id.get(id).unwrap())
            .collect();
        let schedules: Vec<MemberSchedule> = members
            .iter()
            .map(|subject| build_subject_schedules_with_period(&model, subject).unwrap())
            .collect();
        let hub = UnitHub::single_tier(&model, members.len());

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
                [OmegaPrecomputedDerivatives::for_group(&perturbed, 0).unwrap()];
            let theta_plans = theta_perturbations(&perturbed, 1e-4);
            group_occasion_laplace_closure(
                &perturbed,
                &hub,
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
            &hub,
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
