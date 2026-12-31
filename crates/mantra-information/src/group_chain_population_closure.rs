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

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_chain_execution::{
    group_chain_full_joint_observation_term, group_chain_joint_mode_search,
    group_chain_prior_blocks, GroupChainModeCache,
};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership, GroupChainUnit,
};
use mantra_engine::occasion_execution::SearchTermination;
use mantra_engine::prior_whitening::PriorWhitening;
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::latent_elimination::{eliminate_latent, BlockRegularization, LatentPriorChart};
use crate::perturbed_plans::{half_logdet_central_differences, PerturbedLogdet, PerturbedPlans};
use crate::population_conditional_nll_closure::OmegaPrecomputedDerivatives;
use crate::zero_matrix;

/// `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_tier_0_log_cholesky; ...;
/// sigma_tier_{k-1}_log_cholesky]`, the multi-tier generalization of
/// `group_population_closure::group_theta_coordinates`.
pub fn group_chain_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    require_connected_group_tree(model, "group_chain_theta_coordinates")?;
    let mut theta = model.fixed_log_coordinates();
    // The free coordinates (issue #325): a held parameter, or an Omega with every effect held, adds
    // none.
    theta.extend(model.free_residual_log_coordinates());
    if model.omega_free_dimension() > 0 {
        theta.extend(model.free_omega_chart_point()?.coordinates()?);
    }
    for tier_index in 0..model.group_chain.len() {
        if model.group_free_dimension(tier_index) > 0 {
            theta.extend(model.free_group_chart_point(tier_index)?.coordinates()?);
        }
    }
    Ok(theta)
}

/// Names matching [`group_chain_theta_coordinates`]'s own order — the multi-tier sibling of
/// `theta_parameter_names`'s (single-block) `sigma_group_log_cholesky_*` section, one
/// `sigma_tier{tier_index}_log_cholesky_*` block per declared tier instead.
pub fn group_chain_theta_parameter_names(model: &ExecutableModelPlan) -> Vec<String> {
    mantra_model::chart_coordinate::labels_of(&group_chain_theta_coordinate_targets(model))
}

/// The chart's coordinates in [`group_chain_theta_coordinates`]'s own order, each tier's block
/// labelled by its tier even where the chain has one.
pub fn group_chain_theta_coordinate_targets(
    model: &ExecutableModelPlan,
) -> Vec<mantra_model::chart_coordinate::ChartCoordinate> {
    use mantra_model::chart_coordinate::ChartBlock;
    let mut coordinates =
        model.chart_coordinates(&[ChartBlock::Fixed, ChartBlock::Residual, ChartBlock::Omega]);
    for tier_index in 0..model.group_chain.len() {
        // Each tier's free sub-block (issue #325): a held group or cell is no coordinate.
        let entries = model.group_free_coordinate_entries(tier_index);
        let tier = model.chart_coordinates(&[ChartBlock::GroupSigma { tier: tier_index }]);
        coordinates.extend(
            tier.into_iter()
                .zip(entries)
                .map(|(mut coordinate, (a, b))| {
                    coordinate.label = format!("sigma_tier{tier_index}_log_cholesky_{a}_{b}");
                    coordinate
                }),
        );
    }
    coordinates
}

/// The theta-offset (within [`group_chain_theta_coordinates`]'s own layout) of tier `tier_index`'s
/// own SPD block, and that block's own free-coordinate count.
fn tier_theta_offset_and_dim(
    model: &ExecutableModelPlan,
    tier_index: usize,
    omega_m: usize,
) -> (usize, usize) {
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let mut offset = p + s + omega_m;
    for earlier in 0..tier_index {
        offset += model.group_coordinate_dimension(earlier);
    }
    (offset, model.group_coordinate_dimension(tier_index))
}

/// The plan at `theta`, through the same chart mutators a fit applies — the multi-tier sibling of
/// `group_population_closure::group_model_at_theta`.
pub fn group_chain_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    require_connected_group_tree(model, "group_chain_model_at_theta")?;
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let expected: usize = group_chain_theta_parameter_names(model).len();
    if theta.len() != expected {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {expected}",
            theta.len()
        )));
    }
    model.reject_structured_omega("group_chain_population_closure")?;
    let mut candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_free_residual_log_coordinates(&theta[p..p + s])?
        .with_free_omega_coordinates(&theta[p + s..p + s + m])?;
    let mut running = p + s + m;
    for tier_index in 0..model.group_chain.len() {
        let block_len = model.group_coordinate_dimension(tier_index);
        candidate = candidate
            .with_free_group_coordinates(tier_index, &theta[running..running + block_len])?;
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
    let s = model.free_residual_parameter_ids().len();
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

    // The latent vector is eliminated in the basis where its priors are the identity (issue
    // #280, `latent_elimination`), block by block in the order the search whitened it by: each
    // tier instance at its hub offset, then `Omega` once per member.
    let (_, observation_gradient, observation_hessian) = group_chain_full_joint_observation_term(
        model,
        unit,
        subject_paths,
        members,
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
    let whitening = PriorWhitening::new(group_chain_prior_blocks(model, unit, m)?, n_x)?;
    let mut instances: Vec<(usize, usize)> = unit
        .offsets
        .iter()
        .map(|((tier, _), offset)| (*offset, *tier))
        .collect();
    instances.sort_unstable();
    let mut charts: Vec<LatentPriorChart<'_>> = instances
        .into_iter()
        .map(|(_, tier_index)| LatentPriorChart {
            precomputed: &tier_precomputed[tier_index],
            theta_offset: tier_theta_offset_and_dim(model, tier_index, omega_precomputed.m).0,
        })
        .collect();
    if q > 0 {
        charts.extend((0..m).map(|_| LatentPriorChart {
            precomputed: omega_precomputed,
            theta_offset: p + s,
        }));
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

    Ok(GroupChainLaplaceClosure {
        root_label: unit.root_label.clone(),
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
        .enumerate()
        .map(|(tier_index, _)| OmegaPrecomputedDerivatives::for_group(model, tier_index))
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
            // The call stops at its first failing unit: say which one it was.
            .map_err(|error| {
                mantra_engine::occasion_execution::in_block("unit", &unit.root_label, error)
            })
        })
    };
    let unit_closures =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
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
        .enumerate()
        .map(|(tier_index, _)| OmegaPrecomputedDerivatives::for_group(model, tier_index))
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
            )
            .map_err(|error| {
                mantra_engine::occasion_execution::in_block("unit", &item.unit.root_label, error)
            });
            (item.p_idx, result)
        })
    };
    let unit_closures = mantra_engine::prepared::region_over(
        populations
            .iter()
            .map(|population| population.subjects.as_slice()),
        policy.num_threads,
        evaluate_all,
    )?;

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
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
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
                    covariance_cholesky: None,
                    structure: None,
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
                    covariance_cholesky: None,
                    structure: None,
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
                    covariance_cholesky: None,
                    structure: None,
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
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        model
            .compile()
            .expect("a group-chain-bearing model compiles")
    }

    fn subject(id: &str, site: &str, study: &str, dv: [f64; 2]) -> SubjectEvents {
        let site_covariate = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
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
            record_values: Default::default(),
            nominal_time: None,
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
            record_values: Default::default(),
            nominal_time: None,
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

    /// Issue #325: the chain closure's gradient over the free theta of a plan holding a structural
    /// parameter, a residual scale (the first of two) or the subject-level Omega group, against
    /// central differences of the closure's own objective. A closure that kept the held residual's
    /// row in its observation tensor would read it as the free scale's, or as a latent row.
    #[test]
    fn gradient_matches_finite_differences_with_a_parameter_or_group_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["parameters"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "SIGMA_PROP", "value": 0.15, "unit": {"symbol": "1"},
                "domain": "nonnegative", "role": "residual"
            }));
        value["endpoints"][0]["likelihood"] = serde_json::json!({
            "kind": "combined_normal", "sigma_add": "SIGMA", "sigma_prop": "SIGMA_PROP"
        });
        let two_residuals = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        for target in [
            HeldTarget::Parameter { id: id("V") },
            HeldTarget::Parameter { id: id("SIGMA") },
            HeldTarget::RandomEffectGroup {
                block: id("IIV_CL"),
                effects: vec![id("ETA_CL")],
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
            let closure = population_group_chain_laplace_nll_closure(
                &model,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap();
            let theta = group_chain_theta_coordinates(&model).unwrap();
            assert_eq!(
                theta.len(),
                group_chain_theta_parameter_names(&model).len(),
                "{label}"
            );
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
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
    /// effects on the group-chain closure, against central differences of the closure's own objective
    /// over the free theta: the moving basis' dependent entry, read through the held chart, must
    /// carry the chain term the dropped coordinate leaves behind.
    #[test]
    fn gradient_matches_finite_differences_with_a_cell_or_correlation_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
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
            let (block, effects) = (id("IIV_CL"), [id("ETA_CL"), id("ETA_V")]);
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
            let closure = population_group_chain_laplace_nll_closure(
                &model,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap();
            let theta = group_chain_theta_coordinates(&model).unwrap();
            assert_eq!(
                theta.len(),
                group_chain_theta_parameter_names(&model).len(),
                "{label}"
            );
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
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

    /// Issue #325: a held cell on one tier and a held group on the other, against central differences
    /// of the closure's objective over the free theta: each tier's coordinates are its own free
    /// count, so the second tier's offset is read past the first's held cell, and a tier with every
    /// effect held has none.
    #[test]
    fn gradient_matches_finite_differences_with_a_cell_on_one_tier_and_a_group_on_another_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let mut value = serde_json::to_value(&base.model).unwrap();
        value["random_effects"][1]["effects"] = serde_json::json!(["KAPPA_SITE", "KAPPA_SITE_V"]);
        value["random_effects"][1]["covariance"] = serde_json::json!([[0.04, 0.01], [0.01, 0.06]]);
        value["individual_parameters"][1]["expression"] = serde_json::json!({
            "op": "multiply", "args": [
                {"op": "fixed", "id": "V"},
                {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE_V"}}]
        });
        let plan = serde_json::from_value::<mantra_model::ScientificModel>(value)
            .unwrap()
            .compile()
            .unwrap();
        let request = HeldParameterRequest::new(vec![
            HeldTarget::CovarianceCell {
                block: id("IOG_SITE"),
                effects: [id("KAPPA_SITE"), id("KAPPA_SITE_V")],
            },
            HeldTarget::RandomEffectGroup {
                block: id("IOG_STUDY"),
                effects: vec![id("KAPPA_STUDY")],
            },
        ]);
        let model = plan
            .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
            .unwrap();
        assert_eq!(model.group_coordinate_dimension(0), 2);
        assert_eq!(model.group_coordinate_dimension(1), 0);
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
        let theta = group_chain_theta_coordinates(&model).unwrap();
        assert_eq!(theta.len(), group_chain_theta_parameter_names(&model).len());
        assert_eq!(closure.gradient.len(), theta.len());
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
                .enumerate()
                .map(|(tier_index, _)| {
                    OmegaPrecomputedDerivatives::for_group(&perturbed, tier_index).unwrap()
                })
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
            .enumerate()
            .map(|(tier_index, _)| {
                OmegaPrecomputedDerivatives::for_group(&model, tier_index).unwrap()
            })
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
