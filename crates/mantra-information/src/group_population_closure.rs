//! Group-hub population closure (issue #81 axis 1 phase 4b-ii-C): exact gradient and curvature of
//! the `LaplaceContinuous` population objective under the group-hub joint-Laplace latent
//! treatment, over `theta = [fixed_log; residual_log; omega_log_cholesky;
//! sigma_group_log_cholesky]` — the group-level sibling of `occasion_population_closure.rs`,
//! summing over *groups* (via `mantra_engine::group_membership::resolve_group_membership`)
//! instead of subjects.
//!
//! **What is exact and what is declared**, mirroring `occasion_population_closure.rs`'s own
//! framing one mechanism over: for every group the conditional-mode term
//! `Q_g(x_hat_g(theta), theta)` (the group's own joint `[kappa_g; eta_1..eta_m]` conditional NLL,
//! summed over its member subjects plus `kappa_g`'s own prior) is differentiated exactly — its
//! gradient by the envelope theorem, its Hessian by the implicit function theorem
//! `d(x_hat_g)/d(theta) = -H_xx,g^-1 Q_xtheta,g`, composed with
//! `mantra_engine::group_execution::group_full_joint_gradient_hessian` (the group-level Schur
//! complement `[[H_thth, H_thx],[H_xth, H_xx,g]]`, applied one group at a time so the full
//! `p + s + Sigma_g(t + m_g q)` latent block is never assembled). The Laplace
//! `0.5 log det H_xx,g` term's gradient uses a central-finite-difference candidate only — unlike
//! occasion's own module, no fast contraction analogue is built this phase (issue #81 axis 1
//! phase 4b-ii+ scoped that out; a group hub has no within-subject switching structure for such a
//! contraction to exploit in the first place).
//!
//! **Sparsity.** `Omega` enters only each member's own private eta prior, `Sigma_group` only the
//! shared `kappa_g` prior, so their partial cross blocks with fixed/residual parameters are
//! exactly zero and every cross block arises through `d(x_hat_g)/d(theta)` — the same shortcut
//! `add_spd_prior_block` already implements for Omega/Pi/Rho, reused unchanged here for
//! `Sigma_group`.
//!
//! **Scope.** A single, unparented group tier only
//! (`mantra_engine::group_membership::require_single_group_tier`).

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_execution::{
    group_full_joint_observation_term, group_joint_mode_search, group_prior_blocks, GroupModeCache,
};
use mantra_engine::group_membership::{require_single_group_tier, resolve_group_membership};
use mantra_engine::occasion_execution::SearchTermination;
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

/// `theta = [fixed_log; residual_log; omega_log_cholesky; sigma_group_log_cholesky]`, the group-hub
/// analogue of `occasion_population_closure::occasion_theta_coordinates`.
pub fn group_theta_coordinates(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    require_single_group_tier(model, "group_theta_coordinates")?;
    let mut theta = model.fixed_log_coordinates();
    // The free coordinates (issue #325): a held parameter, or an Omega with every effect held, adds
    // none.
    theta.extend(model.free_residual_log_coordinates());
    if model.omega_free_dimension() > 0 {
        theta.extend(model.free_omega_chart_point()?.coordinates()?);
    }
    if model.group_free_dimension(0) > 0 {
        theta.extend(model.free_group_chart_point(0)?.coordinates()?);
    }
    Ok(theta)
}

/// The plan at `theta` (see [`group_theta_coordinates`]), through the same chart mutators a fit
/// applies — the group-hub analogue of `occasion_population_closure::occasion_model_at_theta`.
pub fn group_model_at_theta(
    model: &ExecutableModelPlan,
    theta: &[f64],
) -> Result<ExecutableModelPlan> {
    require_single_group_tier(model, "group_model_at_theta")?;
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let m = model.omega_coordinate_dimension();
    let m_group = model.group_coordinate_dimension(0);
    if theta.len() != p + s + m + m_group {
        return Err(MantraError::Validation(format!(
            "theta has {} coordinates; the plan needs {}",
            theta.len(),
            p + s + m + m_group
        )));
    }
    model.reject_structured_omega("group_population_closure")?;
    let candidate = model
        .with_fixed_log_coordinates(&theta[..p])?
        .with_free_residual_log_coordinates(&theta[p..p + s])?
        .with_free_omega_coordinates(&theta[p + s..p + s + m])?;
    candidate.with_free_group_coordinates(0, &theta[p + s + m..])
}

/// One group's own closure: its joint conditional mode, Laplace NLL, and the exact
/// gradient/Hessian of its own contribution to the population `theta` objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupLaplaceClosure {
    pub group_label: String,
    pub member_subjects: Vec<SubjectId>,
    /// `[kappa_g; eta_1; ...; eta_m]` at convergence.
    pub mode: Vec<f64>,
    /// Posterior variance of the same `[kappa_g; eta_1..eta_m]` coordinates, from the arrow Schur
    /// factorization (`mantra_engine::group_execution::GroupJointModeResult::posterior_variance`)
    /// — surfaced here rather than dropped, since it's already computed as part of the mode
    /// search (issue #81 axis 1 phase 4b-ii-F).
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
    /// `0.5 * d(logdet H_xx,g)/d(theta)`, from a central-finite-difference re-solve of the
    /// group's own mode at each perturbed `theta` coordinate, warm-started from the unperturbed
    /// mode.
    pub logdet_gradient: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    /// Why the group's own inner mode search stopped — distinguishes "genuinely stuck" from
    /// "already converged" the same way `converged` alone cannot (issue #81 axis 1 phase
    /// 4b-ii-F).
    pub termination: SearchTermination,
    /// The inner mode search's own gradient norm at its final point (over `[kappa_g;
    /// eta_1..eta_m]`), distinct from the outer population objective's gradient norm reported in
    /// `mantra_fit::FitIteration`.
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
        move || group_theta_coordinates(model),
        move |point| group_model_at_theta(model, point),
    )
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn group_laplace_closure(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    group_label: &str,
    policy: &RuntimePolicy,
    logdet_step: f64,
    omega_precomputed: &OmegaPrecomputedDerivatives,
    sigma_group_precomputed: &OmegaPrecomputedDerivatives,
    seed: Option<&[f64]>,
    theta_plans: &PerturbedPlans<'_>,
) -> Result<GroupLaplaceClosure> {
    let p = model.fixed_parameter_ids.len();
    let s = model.free_residual_parameter_ids().len();
    let q = model.eta_dimension();
    let t = model.group_dimension();
    let m = members.len();
    let n_x = t + m * q;
    let theta_dim = p + s + omega_precomputed.m + sigma_group_precomputed.m;

    let mode_result = group_joint_mode_search(
        model,
        members,
        policy.eta_tolerance,
        policy.eta_max_iterations,
        policy.generic_ode_solver,
        seed,
    )?;
    let mode = mode_result.mode.clone();

    // The latent vector is eliminated in the basis where its priors are the identity (issue
    // #280, `latent_elimination`), block by block in the order the search whitened it by.
    let (_, observation_gradient, observation_hessian) =
        group_full_joint_observation_term(model, members, &mode, policy.generic_ode_solver)?;
    // The engine's tensor holds every residual parameter; a held one is no coordinate (issue #325).
    let (observation_gradient, observation_hessian) =
        crate::population_conditional_nll_closure::restrict_to_free_residuals(
            model,
            p,
            observation_gradient,
            observation_hessian,
        );
    let whitening = PriorWhitening::new(group_prior_blocks(model, m)?, n_x)?;
    let mut charts = Vec::with_capacity(1 + m);
    if t > 0 {
        charts.push(LatentPriorChart {
            precomputed: sigma_group_precomputed,
            theta_offset: p + s + omega_precomputed.m,
        });
    }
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
            let result = group_joint_mode_search(
                perturbed,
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

    Ok(GroupLaplaceClosure {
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

/// The population closure (see the module doc): groups evaluated in parallel, summed serially in
/// group-label order for bitwise thread-count invariance. Any group's failure aborts the whole
/// call — no partial-failure capture this phase (issue #81 axis 1 phase 4b-ii+ scope), matching
/// this repo's "estimator failures stay in denominators/reports, never silently filtered out"
/// invariant by making the *whole* objective an explicit error rather than quietly omitting one
/// group's contribution.
#[allow(clippy::needless_range_loop)]
pub fn population_group_laplace_nll_closure(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupModeCache>,
) -> Result<GroupPopulationClosure> {
    require_single_group_tier(model, "population_group_laplace_nll_closure")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_laplace_nll_closure needs a group-level block".into(),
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
    let sigma_group_precomputed = OmegaPrecomputedDerivatives::for_group(model, 0)?;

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
                group_laplace_closure(
                    model,
                    &members,
                    label,
                    policy,
                    logdet_step,
                    &omega_precomputed,
                    &sigma_group_precomputed,
                    warm_start.and_then(|cache| cache.seed_for(label)),
                    &theta_plans,
                )
                // The call stops at its first failing group: say which one it was.
                .map_err(|error| mantra_engine::occasion_execution::in_block("group", label, error))
            },
        )
    };
    let group_closures =
        mantra_engine::prepared::region(&population.subjects, policy.num_threads, evaluate_all)?;
    // Re-derives today's exact fail-fast contract (first group's own error, others discarded) from
    // the per-group `Result`s above -- kept as a separate step so the batched sibling below can
    // reduce each population's own group results independently instead (issue #229).
    let group_closures: Vec<GroupLaplaceClosure> =
        group_closures.into_iter().collect::<Result<Vec<_>>>()?;

    Ok(assemble_group_population_closure(theta_dim, group_closures))
}

/// Shared post-dispatch assembly for [`population_group_laplace_nll_closure`] and its batched
/// sibling [`population_group_laplace_nll_closure_batched`] (issue #229): identical to that
/// function's own body, factored out so a batched multi-population dispatch cannot silently
/// diverge from the single-population path. Infallible: every group in `group_closures` has
/// already succeeded by the time this is called.
#[allow(clippy::needless_range_loop)]
fn assemble_group_population_closure(
    theta_dim: usize,
    group_closures: Vec<GroupLaplaceClosure>,
) -> GroupPopulationClosure {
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

    GroupPopulationClosure {
        objective,
        gradient,
        hessian,
        group_closures,
    }
}

/// Same per-group computation as [`population_group_laplace_nll_closure`], but over several
/// independent replicate populations in **one** rayon dispatch instead of one dispatch per
/// population (issue #229 -- see
/// [`population_laplace_nll_implicit_adjoint_gradient_batched_cached`](
/// crate::population_conditional_nll_closure::population_laplace_nll_implicit_adjoint_gradient_batched_cached)
/// for the general rationale), honoring `policy.num_threads` the same way that Shape-A sibling
/// does. `warm_start` applies identically to every replicate; every existing caller of this
/// pattern (`monte_carlo_group_score_information`) already passes `None`.
pub fn population_group_laplace_nll_closure_batched(
    model: &ExecutableModelPlan,
    populations: &[SegmentedPopulation],
    policy: &RuntimePolicy,
    logdet_step: f64,
    warm_start: Option<&GroupModeCache>,
) -> Result<Vec<Result<GroupPopulationClosure>>> {
    require_single_group_tier(model, "population_group_laplace_nll_closure_batched")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "population_group_laplace_nll_closure_batched needs a group-level block".into(),
        ));
    }
    let names = theta_parameter_names(model);
    let theta_dim = names.len();
    let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(model)?;
    let sigma_group_precomputed = OmegaPrecomputedDerivatives::for_group(model, 0)?;

    // Population-major, group-order-minor (sorted label order, same as the single-population
    // path's `BTreeMap` iteration): the exact order a sequential loop calling the
    // single-population function once per population, in population order, would consume.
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
            let result = group_laplace_closure(
                model,
                &item.members,
                item.label,
                policy,
                logdet_step,
                &omega_precomputed,
                &sigma_group_precomputed,
                warm_start.and_then(|cache| cache.seed_for(item.label)),
                &theta_plans,
            )
            .map_err(|error| {
                mantra_engine::occasion_execution::in_block("group", item.label, error)
            });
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

    let mut per_population: Vec<Vec<Result<GroupLaplaceClosure>>> =
        (0..populations.len()).map(|_| Vec::new()).collect();
    for (p_idx, result) in group_closures {
        per_population[p_idx].push(result);
    }

    Ok(per_population
        .into_iter()
        .map(|results| {
            let group_closures = results.into_iter().collect::<Result<Vec<_>>>()?;
            Ok(assemble_group_population_closure(theta_dim, group_closures))
        })
        .collect())
}

/// The population-level reduction (see the module doc): `objective` is the sum of every group's
/// own Laplace NLL, `gradient`/`hessian` the sum of every group's own conditional gradient/Hessian
/// (plus each group's own logdet-gradient contribution folded into `gradient`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupPopulationClosure {
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<Vec<f64>>,
    pub group_closures: Vec<GroupLaplaceClosure>,
}

impl GroupPopulationClosure {
    /// Records every group's accepted mode into `cache`, for the next evaluation's warm start
    /// (mirroring `occasion_population_closure::OccasionPopulationClosure::record_modes`).
    pub fn record_modes(&self, cache: &mut GroupModeCache) {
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
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        RandomEffectLevel, ScientificModel, SemanticId, StructuralComponent, Unit,
    };

    fn group_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("group-population-closure-test".into()),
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
        model.compile().expect("a group-bearing model compiles")
    }

    fn subject(id: &str, site: &str, dv: [f64; 2]) -> SubjectEvents {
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
        let dose = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: None,
            source_row: 1,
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
                covariate,
                dose,
                observation_at(1.0, 2, dv[0]),
                observation_at(4.0, 3, dv[1]),
            ],
        }
    }

    /// Two groups ("A", "B") of two subjects each, deterministic (no RNG) DV values.
    fn fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = group_model();
        let subjects = vec![
            subject("a1", "A", [2.4, 0.9]),
            subject("a2", "A", [2.0, 0.7]),
            subject("b1", "B", [3.3, 1.6]),
            subject("b2", "B", [3.1, 1.5]),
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
    fn theta_names_append_the_sigma_group_block_after_omega() {
        let (model, _) = fixture();
        let names = theta_parameter_names(&model);
        let p = model.fixed_parameter_ids.len();
        let s = model.residual_parameter_count();
        assert_eq!(names.len(), p + s + 1 + 1);
        assert_eq!(names[p + s], "omega_log_cholesky_0_0");
        assert_eq!(names.last().unwrap(), "sigma_group_log_cholesky_0_0");
        assert_eq!(group_theta_coordinates(&model).unwrap().len(), names.len());
    }

    /// [`fixture`]'s model with `SIGMA` bound to the group-level `KAPPA_SITE` (issue #81 axis 3
    /// phase 9b).
    fn residual_bound_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let (base_model, population) = fixture();
        let mut value = serde_json::to_value(&base_model.model).unwrap();
        value["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA", "scale": "SIGMA", "effect": "KAPPA_SITE"
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let plan = model.compile().unwrap();
        assert_eq!(
            plan.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(0)
        );
        (plan, population)
    }

    /// Issue #81 axis 3 phase 9b: confirms `population_group_laplace_nll_closure` needs no code
    /// changes of its own to support a Group-level residual-effect binding — it routes entirely
    /// through phase 9a's two extended engine functions, mirroring phase 8c's identical finding
    /// for the occasion closure.
    #[test]
    fn gradient_matches_finite_differences_of_the_closures_own_objective_with_a_residual_effect_binding(
    ) {
        let (model, population) = residual_bound_fixture();
        let policy = policy();
        let logdet_step = 1e-4;
        let closure =
            population_group_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
                .unwrap();
        assert!(closure.group_closures.iter().all(|g| g.converged));

        let objective_at = |point: &[f64]| -> f64 {
            let perturbed = group_model_at_theta(&model, point).unwrap();
            population_group_laplace_nll_closure(
                &perturbed,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap()
            .objective
        };
        let theta = group_theta_coordinates(&model).unwrap();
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

    /// Issue #325: the closure's gradient over the free theta of a plan holding a structural
    /// parameter, the residual scale, or the subject-level Omega group, against central
    /// differences of the closure's own objective at the plan's own free coordinates. A closure that
    /// kept the held residual's row in its observation tensor would read it as a latent row and
    /// shift every later coordinate.
    #[test]
    fn gradient_matches_finite_differences_with_a_parameter_or_group_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let id = |name: &str| SemanticId(name.into());
        for target in [
            HeldTarget::Parameter { id: id("V") },
            HeldTarget::Parameter { id: id("SIGMA") },
            HeldTarget::RandomEffectGroup {
                block: id("IIV_CL"),
                effects: vec![id("ETA_CL")],
            },
        ] {
            let label = format!("{target:?}");
            let (base, population) = fixture();
            let request = HeldParameterRequest::new(vec![target]);
            let model = base
                .with_held_parameters(&resolve_held_parameters(&base.model, &request).unwrap())
                .unwrap();
            let policy = policy();
            let logdet_step = 1e-4;
            let closure = population_group_laplace_nll_closure(
                &model,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap();
            let theta = group_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
            let objective_at = |point: &[f64]| -> f64 {
                let perturbed = group_model_at_theta(&model, point).unwrap();
                population_group_laplace_nll_closure(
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

    /// [`gradient_matches_finite_differences_with_a_parameter_or_group_held`] on a model with two
    /// residual scales, the first held: the engine's observation tensor holds both between the
    /// fixed effects and the latent vector, so a closure that took the first `s` residual rows
    /// instead of the free ones would read the held scale's row as the free one's.
    #[test]
    fn gradient_matches_finite_differences_with_the_first_of_two_residual_scales_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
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
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let plan = model.compile().unwrap();
        let request = HeldParameterRequest::new(vec![HeldTarget::Parameter {
            id: SemanticId("SIGMA".into()),
        }]);
        let model = plan
            .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
            .unwrap();
        let policy = policy();
        let logdet_step = 1e-4;
        let closure =
            population_group_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
                .unwrap();
        let theta = group_theta_coordinates(&model).unwrap();
        let objective_at = |point: &[f64]| -> f64 {
            let perturbed = group_model_at_theta(&model, point).unwrap();
            population_group_laplace_nll_closure(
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

    /// Issue #325: a held interior covariance cell and a held correlation between two subject-level
    /// effects on the group closure, against central differences of the closure's own objective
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
            let closure = population_group_laplace_nll_closure(
                &model,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap();
            let theta = group_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
            let objective_at = |point: &[f64]| -> f64 {
                let perturbed = group_model_at_theta(&model, point).unwrap();
                population_group_laplace_nll_closure(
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

    /// Issue #325: a held interior cell, a held correlation and a held group of the group tier's own
    /// `Sigma_group`, against central differences of the closure's objective over the free theta: the
    /// tier's latent prior chart drops the held coordinate, and its elimination carries the chain term
    /// the dropped coordinate leaves behind.
    #[test]
    fn gradient_matches_finite_differences_with_a_group_tier_cell_correlation_or_group_held() {
        use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
        let id = |name: &str| SemanticId(name.into());
        let (base, population) = fixture();
        let two_effect_tier = |cross: f64| {
            let mut value = serde_json::to_value(&base.model).unwrap();
            value["random_effects"][1]["effects"] =
                serde_json::json!(["KAPPA_SITE", "KAPPA_SITE_V"]);
            value["random_effects"][1]["covariance"] =
                serde_json::json!([[0.04, cross], [cross, 0.06]]);
            value["individual_parameters"][1]["expression"] = serde_json::json!({
                "op": "multiply", "args": [
                    {"op": "fixed", "id": "V"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "KAPPA_SITE_V"}}]
            });
            serde_json::from_value::<mantra_model::ScientificModel>(value)
                .unwrap()
                .compile()
                .unwrap()
        };
        let pair = [id("KAPPA_SITE"), id("KAPPA_SITE_V")];
        let cases = [
            (
                "cell",
                two_effect_tier(0.01),
                HeldTarget::CovarianceCell {
                    block: id("IOG_SITE"),
                    effects: pair.clone(),
                },
                2,
            ),
            (
                "correlation",
                two_effect_tier(0.01),
                HeldTarget::CorrelationCell {
                    block: id("IOG_SITE"),
                    effects: pair.clone(),
                },
                2,
            ),
            (
                "group",
                two_effect_tier(0.0),
                HeldTarget::RandomEffectGroup {
                    block: id("IOG_SITE"),
                    effects: vec![id("KAPPA_SITE_V")],
                },
                1,
            ),
        ];
        for (label, plan, target, tier_coordinates) in cases {
            let request = HeldParameterRequest::new(vec![target]);
            let model = plan
                .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
                .unwrap();
            assert_eq!(
                model.group_coordinate_dimension(0),
                tier_coordinates,
                "{label}"
            );
            let policy = policy();
            let logdet_step = 1e-4;
            let closure = population_group_laplace_nll_closure(
                &model,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap();
            let theta = group_theta_coordinates(&model).unwrap();
            assert_eq!(theta.len(), theta_parameter_names(&model).len(), "{label}");
            assert_eq!(closure.gradient.len(), theta.len(), "{label}");
            let objective_at = |point: &[f64]| -> f64 {
                let perturbed = group_model_at_theta(&model, point).unwrap();
                population_group_laplace_nll_closure(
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

    #[test]
    fn gradient_matches_finite_differences_of_the_closures_own_objective() {
        let (model, population) = fixture();
        let policy = policy();
        let logdet_step = 1e-4;
        let closure =
            population_group_laplace_nll_closure(&model, &population, &policy, logdet_step, None)
                .unwrap();
        assert_eq!(closure.group_closures.len(), 2);
        assert!(closure.group_closures.iter().all(|g| g.converged));

        let objective_at = |point: &[f64]| -> f64 {
            let perturbed = group_model_at_theta(&model, point).unwrap();
            population_group_laplace_nll_closure(
                &perturbed,
                &population,
                &policy,
                logdet_step,
                None,
            )
            .unwrap()
            .objective
        };
        assert!(
            (closure.objective - objective_at(&group_theta_coordinates(&model).unwrap())).abs()
                < 1e-9
        );

        let theta = group_theta_coordinates(&model).unwrap();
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
    /// conditional-term gradient (envelope theorem) -- checked directly, independent of the
    /// logdet candidate (which this test doesn't exercise, since `conditional_gradient` excludes
    /// it by construction).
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
        let sigma_group_precomputed = OmegaPrecomputedDerivatives::for_group(&model, 0).unwrap();
        let (label, subject_ids) = groups.iter().next().unwrap();
        let members: Vec<&SubjectEvents> = subject_ids
            .iter()
            .map(|id| *subjects_by_id.get(id).unwrap())
            .collect();

        // `OmegaPrecomputedDerivatives` is a chart derivative *at the current Omega/Sigma_group
        // value* -- it must be rebuilt fresh from the perturbed model, exactly like
        // `population_group_laplace_nll_closure` does internally, not reused from the
        // unperturbed `model` (which would silently evaluate the prior's chart Jacobian at the
        // wrong point whenever an omega/sigma_group theta coordinate is itself perturbed).
        let conditional_gradient_at = |point: &[f64]| -> Vec<f64> {
            let perturbed = group_model_at_theta(&model, point).unwrap();
            let omega_precomputed = OmegaPrecomputedDerivatives::for_omega(&perturbed).unwrap();
            let sigma_group_precomputed =
                OmegaPrecomputedDerivatives::for_group(&perturbed, 0).unwrap();
            let theta_plans = theta_perturbations(&perturbed, 1e-4);
            group_laplace_closure(
                &perturbed,
                &members,
                label,
                &policy,
                1e-4,
                &omega_precomputed,
                &sigma_group_precomputed,
                None,
                &theta_plans,
            )
            .unwrap()
            .conditional_gradient
        };
        let theta = group_theta_coordinates(&model).unwrap();
        let closure = group_laplace_closure(
            &model,
            &members,
            label,
            &policy,
            1e-4,
            &omega_precomputed,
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
        let one = population_group_laplace_nll_closure(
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
        let four = population_group_laplace_nll_closure(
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

    /// Issue #229: `population_group_laplace_nll_closure_batched` dispatches several populations'
    /// group evaluations in one rayon call instead of one call per population. Locks in the
    /// property the fix depends on: the batched call over N populations reproduces exactly what
    /// calling the single-population function N times, in order, gives.
    #[test]
    fn batched_matches_sequential_calls() {
        let (model, population) = fixture();
        let populations = vec![population.clone(), population.clone(), population];

        for num_threads in [None, Some(1), Some(4)] {
            let policy = RuntimePolicy {
                num_threads,
                ..policy()
            };
            let sequential: Vec<GroupPopulationClosure> = populations
                .iter()
                .map(|population| {
                    population_group_laplace_nll_closure(&model, population, &policy, 1e-4, None)
                        .unwrap()
                })
                .collect();
            let batched: Vec<GroupPopulationClosure> =
                population_group_laplace_nll_closure_batched(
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
