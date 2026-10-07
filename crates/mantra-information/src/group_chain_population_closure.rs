//! Multi-tier group-hub population closure (issue #81 axis 1 item D1 production support),
//! generalizing `group_population_closure.rs`'s exact gradient/curvature of the
//! `LaplaceContinuous` population objective to a genuine `group_chain` tree of any depth/branching
//! (`group_membership::require_connected_group_tree`).
//!
//! **`theta` layout**: `[fixed_log; residual_log; omega_log_cholesky; sigma_tier_0_log_cholesky;
//! sigma_tier_1_log_cholesky; ...]` — one SPD block **per declared tier** (dimension
//! `group_chain[i].group_effect_ids.len()`), not one combined block spanning every tier's own
//! dimension. `Sigma_latent` for one top-level unit is `blockdiag(Sigma_tier_0 (once), ...,
//! Sigma_tier_k (once per distinct instance of tier k in this unit), Omega (once per member
//! subject))` — every distinct instance at a tier shares that *same* tier's hyperparameter, exactly
//! how every subject already shares the *same* `Omega`.
//!
//! **What is exact and what is declared**, mirroring `group_population_closure.rs`'s own framing
//! one mechanism over: for every top-level unit the conditional-mode term `Q_u(x_hat_u(theta),
//! theta)` (the unit's own joint hub-plus-member-eta conditional NLL, from
//! `mantra_engine::group_chain_execution`) is differentiated exactly via the envelope theorem
//! (gradient) and the implicit function theorem (Hessian); the Laplace `0.5 log det H_xx,u` term's
//! gradient uses the same central-finite-difference candidate `group_population_closure.rs` uses
//! (no fast contraction analogue — a group hub has no within-subject switching structure for one to
//! exploit).
//!
//! **Scope and caveat.** `group_membership::require_connected_group_tree`: a single tree rooted at
//! one unparented tier, any depth/branching. Only a single linear chain up to 3 tiers has direct
//! bias evidence, and that evidence is unfavorable (item D1/RQ6's decision-gate sweep,
//! `validation/nested_random_effects/README.md`): the middle tier's own bias against the exact
//! oracle does not shrink with more studies. Every caller surfacing this closure's fit results
//! should carry that caveat forward.

use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_chain_execution::{
    group_chain_full_joint_gradient_hessian, group_chain_joint_mode_search, GroupChainModeCache,
};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership, GroupChainUnit,
};
use mantra_engine::occasion_execution::SearchTermination;
use mantra_engine::solve_cholesky;
use mantra_manifolds::SpdPoint;
use mantra_model::{cholesky_with_damping_floor, ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::occasion_population_closure::add_spd_prior_block;
use crate::perturbed_plans::PerturbedPlans;
use crate::population_conditional_nll_closure::OmegaPrecomputedDerivatives;
use crate::zero_matrix;

/// `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_tier_0_log_cholesky; ...;
/// sigma_tier_{k-1}_log_cholesky]`, the multi-tier generalization of
/// `group_population_closure::group_theta_coordinates`.
pub fn group_chain_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    require_connected_group_tree(model, "group_chain_theta_coordinates")?;
    let mut theta = model.fixed_log_coordinates();
    theta.extend(model.residual_log_coordinates());
    theta.extend(SpdPoint::new(model.free_omega_matrix())?.coordinates()?);
    for tier in &model.group_chain {
        theta.extend(SpdPoint::new(tier.sigma_group.clone())?.coordinates()?);
    }
    Ok(theta)
}

/// Names matching [`group_chain_theta_coordinates`]'s own order — the multi-tier sibling of
/// `theta_parameter_names`'s (single-block) `sigma_group_log_cholesky_*` section, one
/// `sigma_tier{tier_index}_log_cholesky_*` block per declared tier instead.
pub fn group_chain_theta_parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    let mut names = model.free_fixed_coordinate_labels();
    names.extend(model.free_residual_coordinate_labels());
    let d = model.omega_free_dimension();
    for a in 0..d {
        for b in 0..=a {
            names.push(format!("omega_log_cholesky_{a}_{b}"));
        }
    }
    for (tier_index, tier) in model.group_chain.iter().enumerate() {
        let dim = tier.group_effect_ids.len();
        for a in 0..dim {
            for b in 0..=a {
                names.push(format!("sigma_tier{tier_index}_log_cholesky_{a}_{b}"));
            }
        }
    }
    names
}

/// The theta-offset (within [`group_chain_theta_coordinates`]'s own layout) of tier `tier_index`'s
/// own SPD block, and that block's own free-coordinate count.
fn tier_theta_offset_and_dim(
    model: &ExecutableModelPlan,
    tier_index: usize,
    omega_m: usize,
) -> (usize, usize) {
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_ids().len();
    let mut offset = p + s + omega_m;
    for tier in &model.group_chain[..tier_index] {
        let dim = tier.group_effect_ids.len();
        offset += dim * (dim + 1) / 2;
    }
    let dim = model.group_chain[tier_index].group_effect_ids.len();
    (offset, dim * (dim + 1) / 2)
}

/// The plan at `theta`, through the same chart mutators a fit applies — the multi-tier sibling of
/// `group_population_closure::group_model_at_theta`.
pub fn group_chain_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    require_connected_group_tree(model, "group_chain_model_at_theta")?;
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let expected: usize = group_chain_theta_parameter_names(model).len();
    if theta.len() != expected {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {expected}",
            theta.len()
        )));
    }
    let omega_free =
        SpdPoint::from_coordinates(model.omega_free_dimension(), &theta[p + s..p + s + m])?;
    let mut candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_residual_log_coordinates(&theta[p..p + s])?
        .with_omega(&model.expand_omega_like(&omega_free.matrix))?;
    let mut running = p + s + m;
    for (tier_index, tier) in model.group_chain.iter().enumerate() {
        let dim = tier.group_effect_ids.len();
        let block_len = dim * (dim + 1) / 2;
        let sigma = SpdPoint::from_coordinates(dim, &theta[running..running + block_len])?;
        candidate = candidate.with_sigma_group_tier(tier_index, &sigma.matrix)?;
        running += block_len;
    }
    Ok(candidate)
}

/// One top-level unit's own closure — the multi-tier sibling of
/// `group_population_closure::GroupLaplaceClosure`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainLaplaceClosure {
    pub root_label: String,
    pub member_subjects: Vec<SubjectId>,
    /// `[hub (unit.hub_dimension); eta_1; ...; eta_m]` at convergence.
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

/// The plans at `theta` plus and minus `logdet_step` that the log-determinant difference
/// evaluates. They are the same for every group, so a population evaluation shares one.
fn theta_perturbations(model: &ExecutableModelPlan, logdet_step: f64) -> PerturbedPlans<'_> {
    PerturbedPlans::new(
        logdet_step,
        move || group_chain_theta_coordinates(model),
        move |point| group_chain_model_at_theta(model, point),
    )
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn group_chain_laplace_closure(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    policy: &RuntimePolicy,
    logdet_step: f64,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    tier_precomputed: &[OmegaPrecomputedDerivatives],
    theta_dim: usize,
    seed: Option<&[f64]>,
    theta_plans: &PerturbedPlans<'_>,
) -> Result<GroupChainLaplaceClosure> {
    let p = model.fixed_parameter_ids.len();
    let s = model.residual_parameter_ids().len();
    let q = model.eta_dimension();
    let hub_dim = unit.hub_dimension;
    let m = members.len();
    let n_x = hub_dim + m * q;

    let mode_result = group_chain_joint_mode_search(
        model,
        unit,
        subject_paths,
        members,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = mode_result.mode.clone();

    let (_, joint_gradient, joint_hessian) = group_chain_full_joint_gradient_hessian(
        model,
        unit,
        subject_paths,
        members,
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
    let omega_offset = p + s;
    for member_index in 0..m {
        let start = hub_dim + member_index * q;
        let slots: Vec<usize> = (start..start + q).collect();
        add_spd_prior_block(
            &mode[start..start + q],
            &model.omega,
            omega_precomputed,
            omega_offset,
            &slots,
            &mut gradient,
            &mut cross,
            &mut hessian,
        )?;
    }
    for (&(tier_index, ref _label), &hub_offset) in &unit.offsets {
        let tier = &model.group_chain[tier_index];
        let dim = tier.group_effect_ids.len();
        let (tier_offset, _) = tier_theta_offset_and_dim(model, tier_index, omega_precomputed.m);
        let slots: Vec<usize> = (hub_offset..hub_offset + dim).collect();
        add_spd_prior_block(
            &mode[hub_offset..hub_offset + dim],
            &tier.sigma_group,
            &tier_precomputed[tier_index],
            tier_offset,
            &slots,
            &mut gradient,
            &mut cross,
            &mut hessian,
        )?;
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
            let result = group_chain_joint_mode_search(
                perturbed,
                unit,
                subject_paths,
                members,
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

    Ok(GroupChainLaplaceClosure {
        root_label: unit.root_label.clone(),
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

/// The population-level reduction — the multi-tier sibling of
/// `group_population_closure::GroupPopulationClosure`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupChainPopulationClosure {
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub unit_closures: Vec<GroupChainLaplaceClosure>,
}

impl GroupChainPopulationClosure {
    pub fn record_modes(&self, cache: &mut GroupChainModeCache) {
        for closure in &self.unit_closures {
            cache.record(closure.root_label.clone(), closure.mode.clone());
        }
    }
}

/// The multi-tier population closure: units evaluated in parallel, summed serially in root-label
/// order for bitwise thread-count invariance. Any unit's failure aborts the whole call, mirroring
/// `population_group_laplace_nll_closure`'s own "no partial-failure capture" scope.
#[allow(clippy::needless_range_loop)]
pub fn population_group_chain_laplace_nll_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupChainModeCache>,
) -> Result<GroupChainPopulationClosure> {
    require_connected_group_tree(model, "population_group_chain_laplace_nll_closure")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_chain_laplace_nll_closure needs a group-level block".into(),
        ));
    }
    let membership = resolve_group_membership(model, population)?;
    let units = group_chain_units(model, &membership);
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

    let names = group_chain_theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let tier_precomputed: Vec<OmegaPrecomputedDerivatives> = model
        .group_chain
        .iter()
        .map(|tier| OmegaPrecomputedDerivatives::new(&tier.sigma_group))
        .collect::<Result<_>>()?;

    let mut ordered = units;
    ordered.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Group, &ordered, |unit| {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            group_chain_laplace_closure(
                model,
                unit,
                &membership.subject_group_path,
                &members,
                policy,
                logdet_step,
                &omega_precomputed,
                &tier_precomputed,
                theta_dim,
                warm_start.and_then(|cache| cache.seed_for(&unit.root_label)),
                &theta_plans,
            )
        })
    };
    let unit_closures = mantra_exec::scope(policy.num_threads, evaluate_all)?;
    // Re-derives today's exact fail-fast contract from the per-unit `Result`s above -- kept as a
    // separate step so the batched sibling below can reduce each population's own unit results
    // independently instead (issue #229).
    let unit_closures: Vec<GroupChainLaplaceClosure> =
        unit_closures.into_iter().collect::<Result<Vec<_>>>()?;

    Ok(assemble_group_chain_population_closure(
        theta_dim,
        unit_closures,
    ))
}

/// Shared post-dispatch assembly for [`population_group_chain_laplace_nll_closure`] and its
/// batched sibling [`population_group_chain_laplace_nll_closure_batched`] (issue #229): identical
/// to that function's own body, factored out so a batched multi-population dispatch cannot
/// silently diverge from the single-population path. Infallible: every unit in `unit_closures` has
/// already succeeded by the time this is called.
#[allow(clippy::needless_range_loop)]
fn assemble_group_chain_population_closure(
    theta_dim: usize,
    unit_closures: Vec<GroupChainLaplaceClosure>,
) -> GroupChainPopulationClosure {
    let mut objective = 0.0;
    let mut gradient = vec![0.0; theta_dim];
    let mut hessian = zero_matrix(theta_dim);
    for closure in &unit_closures {
        objective += closure.laplace_nll;
        for c in 0..theta_dim {
            gradient[c] += closure.conditional_gradient[c] + closure.logdet_gradient[c];
            for e in 0..theta_dim {
                hessian[c][e] += closure.conditional_hessian[c][e];
            }
        }
    }

    GroupChainPopulationClosure {
        objective,
        gradient,
        hessian,
        unit_closures,
    }
}

/// Same per-unit computation as [`population_group_chain_laplace_nll_closure`], but over several
/// independent replicate populations in **one** rayon dispatch instead of one dispatch per
/// population (issue #229 -- see
/// [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`](
/// crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_batched_cached)
/// for the general rationale), honoring `policy.num_threads` the same way that Shape-A sibling
/// does. `warm_start` applies identically to every replicate; every existing caller of this
/// pattern (`monte_carlo_group_chain_score_information`) already passes `None`.
pub fn population_group_chain_laplace_nll_closure_batched(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupChainModeCache>,
) -> Result<Vec<Result<GroupChainPopulationClosure>>> {
    require_connected_group_tree(model, "population_group_chain_laplace_nll_closure_batched")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_chain_laplace_nll_closure_batched needs a group-level block".into(),
        ));
    }
    let names = group_chain_theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let tier_precomputed: Vec<OmegaPrecomputedDerivatives> = model
        .group_chain
        .iter()
        .map(|tier| OmegaPrecomputedDerivatives::new(&tier.sigma_group))
        .collect::<Result<_>>()?;

    struct UnitWorkItem<'a> {
        p_idx: usize,
        unit: &'a GroupChainUnit,
        subject_paths: &'a BTreeMap<SubjectId, Vec<String>>,
        members: Vec<&'a SubjectEvents>,
    }
    struct PopulationMembership {
        units: Vec<GroupChainUnit>,
        subject_paths: BTreeMap<SubjectId, Vec<String>>,
    }
    let mut per_population_membership = Vec::with_capacity(populations.len());
    for population in populations {
        let membership = resolve_group_membership(model, population)?;
        let mut units = group_chain_units(model, &membership);
        units.sort_by(|a, b| a.root_label.cmp(&b.root_label));
        per_population_membership.push(PopulationMembership {
            units,
            subject_paths: membership.subject_group_path,
        });
    }
    // Population-major, unit-order-minor (sorted `root_label` order, same as the
    // single-population path): the exact order a sequential loop calling the single-population
    // function once per population, in population order, would consume.
    let mut work: Vec<UnitWorkItem> = Vec::new();
    for (p_idx, population) in populations.iter().enumerate() {
        let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|subject| (&subject.subject, subject))
            .collect();
        for unit in &per_population_membership[p_idx].units {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            work.push(UnitWorkItem {
                p_idx,
                unit,
                subject_paths: &per_population_membership[p_idx].subject_paths,
                members,
            });
        }
    }
    // One set of perturbed plans for the whole evaluation: they do not depend on the group.
    let theta_plans = theta_perturbations(model, logdet_step);
    let evaluate_all = || {
        mantra_exec::map(mantra_exec::Axis::Group, &work, |item| {
            let result = group_chain_laplace_closure(
                model,
                item.unit,
                item.subject_paths,
                &item.members,
                policy,
                logdet_step,
                &omega_precomputed,
                &tier_precomputed,
                theta_dim,
                warm_start.and_then(|cache| cache.seed_for(&item.unit.root_label)),
                &theta_plans,
            );
            (item.p_idx, result)
        })
    };
    let unit_closures = mantra_exec::scope(policy.num_threads, evaluate_all)?;

    let mut per_population: Vec<Vec<Result<GroupChainLaplaceClosure>>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, result) in unit_closures {
        per_population[p_idx].push(result);
    }

    Ok(per_population
        .into_iter()
        .map(|results| {
            let unit_closures = results.into_iter().collect::<Result<Vec<_>>>()?;
            Ok(assemble_group_chain_population_closure(
                theta_dim,
                unit_closures,
            ))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration,
    };
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        RandomEffectLevel, ScientificModel, SemanticId, StructuralComponent, Unit,
    };

    fn two_tier_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            id: SemanticId("group-chain-population-closure-hessian-test".into()),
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
                    id: SemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: Some(SemanticId("STUDY".into())),
                    },
                    same: Vec::new(),
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_STUDY".into()),
                    effects: vec![SemanticId("KAPPA_STUDY".into())],
                    covariance: vec![vec![0.02]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("STUDY".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                },
            ],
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
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_STUDY".into()),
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
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
        };
        model
            .compile()
            .expect("a group-chain-bearing model compiles")
    }

    fn subject(id: &str, site: &str, study: &str, dv: [f64; 2]) -> SubjectEvents {
        let site_covariate = EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-2),
            source_row: 0,
            event: EventKind::CovariateValue {
                covariate: "SITE".into(),
                value: Some(mantra_data::SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let study_covariate = EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-1),
            source_row: 1,
            event: EventKind::CovariateValue {
                covariate: "STUDY".into(),
                value: Some(mantra_data::SeriesValue::Level(study.into())),
                missing: None,
            },
        };
        let dose = EventRecord {
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: None,
            source_row: 2,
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
        let observation_at = |time: f64, row: usize, value: f64| EventRecord {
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
                site_covariate,
                study_covariate,
                dose,
                observation_at(1.0, 3, dv[0]),
                observation_at(4.0, 4, dv[1]),
            ],
        }
    }

    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = two_tier_model();
        let subjects = vec![
            subject("a1", "S1", "T1", [2.4, 0.9]),
            subject("a2", "S1", "T1", [2.0, 0.7]),
            subject("b1", "S2", "T1", [3.3, 1.6]),
            subject("b2", "S2", "T1", [3.1, 1.5]),
        ];
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![
                    CovariateDeclaration {
                        id: "SITE".into(),
                        value: DeclaredValueType::Categorical {
                            levels: vec!["S1".into(), "S2".into()],
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                    CovariateDeclaration {
                        id: "STUDY".into(),
                        value: DeclaredValueType::Categorical {
                            levels: vec!["T1".into()],
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                ],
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

    /// [`fixture`]'s model with `SIGMA` bound to the *second-tier* `KAPPA_STUDY` (issue #81 axis 3
    /// phase 9b): exercises the multi-tier flat-offset case `resolved_endpoint_residual` already
    /// proved for `Group(1)` at the `mantra-model` level (phase 3), now through the full
    /// multi-tier population closure.
    fn residual_bound_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let (base_model, population) = fixture();
        let mut value = serde_json::to_value(&base_model.model).unwrap();
        value["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA", "scale": "SIGMA", "effect": "KAPPA_STUDY"
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let plan = model.compile().unwrap();
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(1)
        );
        (plan, population)
    }

    /// Issue #81 axis 3 phase 9b: confirms `population_group_chain_laplace_nll_closure` needs no
    /// code changes of its own for a Group-level residual-effect binding on a *multi-tier* chain,
    /// mirroring phase 9b's identical finding for the single-tier group closure.
    #[test]
    fn gradient_matches_finite_differences_of_the_closures_own_objective_with_a_residual_effect_binding(
    ) {
        let (model, population) = residual_bound_fixture();
        let policy = policy();
        let logdet_step = 1e-4;
        let closure = population_group_chain_laplace_nll_closure(
            &model,
            &population,
            &policy,
            logdet_step,
            None,
        )
        .unwrap();
        assert!(closure.unit_closures.iter().all(|u| u.converged));

        let objective_at = |point: &[f64]| -> f64 {
            let perturbed = group_chain_model_at_theta(&model, point).unwrap();
            population_group_chain_laplace_nll_closure(
                &perturbed,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap()
            .objective
        };
        let theta = group_chain_theta_coordinates(&model).unwrap();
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
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn conditional_hessian_matches_finite_differences_of_the_conditional_gradient() {
        let (model, population) = fixture();
        let policy = policy();
        let membership = resolve_group_membership(&model, &population).unwrap();
        let units = group_chain_units(&model, &membership);
        assert_eq!(units.len(), 1);
        let unit = &units[0];
        let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
            .subjects
            .iter()
            .map(|subject| (&subject.subject, subject))
            .collect();
        let members: Vec<&SubjectEvents> = unit
            .subject_ids
            .iter()
            .map(|id| *subjects_by_id.get(id).unwrap())
            .collect();
        let theta_dim = group_chain_theta_parameter_names(&model).len();

        let conditional_gradient_at = |point: &[f64]| -> Vec<f64> {
            let perturbed = group_chain_model_at_theta(&model, point).unwrap();
            let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(&perturbed).unwrap();
            let tier_precomputed: Vec<OmegaPrecomputedDerivatives> = perturbed
                .group_chain
                .iter()
                .map(|tier| OmegaPrecomputedDerivatives::new(&tier.sigma_group).unwrap())
                .collect();
            let theta_plans = theta_perturbations(&perturbed, 1e-4);
            group_chain_laplace_closure(
                &perturbed,
                unit,
                &membership.subject_group_path,
                &members,
                &policy,
                1e-4,
                &omega_precomputed,
                &tier_precomputed,
                theta_dim,
                None,
                &theta_plans,
            )
            .unwrap()
            .conditional_gradient
        };
        let theta = group_chain_theta_coordinates(&model).unwrap();
        let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(&model).unwrap();
        let tier_precomputed: Vec<OmegaPrecomputedDerivatives> = model
            .group_chain
            .iter()
            .map(|tier| OmegaPrecomputedDerivatives::new(&tier.sigma_group).unwrap())
            .collect();
        let closure = group_chain_laplace_closure(
            &model,
            unit,
            &membership.subject_group_path,
            &members,
            &policy,
            1e-4,
            &omega_precomputed,
            &tier_precomputed,
            theta_dim,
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

    /// Issue #229: `population_group_chain_laplace_nll_closure_batched` dispatches several
    /// populations' unit evaluations in one rayon call instead of one call per population. Locks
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
            let sequential: Vec<GroupChainPopulationClosure> = populations
                .iter()
                .map(|population| {
                    population_group_chain_laplace_nll_closure(
                        &model, population, &policy, 1e-4, None,
                    )
                    .unwrap()
                })
                .collect();
            let batched: Vec<GroupChainPopulationClosure> =
                population_group_chain_laplace_nll_closure_batched(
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

    /// Issue #230: the three group-family population closures previously dispatched their
    /// `par_iter` work straight to rayon's ambient global pool, never honoring
    /// `RuntimePolicy.num_threads`. Locks in that a caller-requested thread count now actually
    /// reaches the dispatch and still reproduces bitwise-identical results.
    #[test]
    fn closure_is_bitwise_identical_across_thread_counts() {
        let (model, population) = fixture();
        let one = population_group_chain_laplace_nll_closure(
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
        let four = population_group_chain_laplace_nll_closure(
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
}
