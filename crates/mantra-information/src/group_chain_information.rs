//! Expected-information for a genuine multi-tier `group_chain` (issue #81 axis 1 item D1),
//! generalizing `group_information.rs`'s single-tier sandwich to a wide hub spanning every
//! distinct tier instance in one top-level unit's subtree (`group_membership::GroupChainUnit`,
//! `group_chain_execution`'s own hub layout — see that module's doc for why no recursive Schur
//! elimination is needed here either).
//!
//! **`Sigma_latent` for one top-level unit**: `blockdiag(Sigma_tier_0 (once per distinct tier-0
//! instance in this unit), ..., Sigma_tier_k (once per distinct instance), Omega, ..., Omega (once
//! per member subject))`. Every instance of a given tier shares that tier's own hyperparameter
//! exactly the way `Omega` is already shared by every member — cross-information between two
//! *different* tiers (or a tier and `Omega`/residual) is not presumed zero, the same reasoning
//! `group_information.rs`'s own module doc gives for `Omega` x `Sigma_group`.
//!
//! **No named per-tier struct fields.** `group_information.rs`'s `GroupExpectedInformationBlocks`
//! has one named field per block plus one per pairwise cross term (3 fields, C(2,2)+2 crosses,
//! fixed at compile time for exactly one group tier); for an arbitrary tier count that combinatoric
//! naming doesn't scale, and its own downstream consumer (`assemble_group_metric_dense`) discards
//! the named split and reassembles one dense matrix anyway. This module returns the already-dense
//! sandwich directly (`variance_component_information`, in `[omega; sigma_tier_0; ...;
//! sigma_tier_k; residual]` order, matching `group_chain_theta_parameter_names`' own listing minus
//! its `[fixed; residual_log]` prefix) rather than re-deriving named sub-blocks.
//!
//! **Scope.** A single-tree `group_chain` of any depth/branching
//! (`group_membership::require_connected_group_tree`), no occasion/period block combined with a
//! group block (procedural, mirroring `group_information.rs`'s own re-check). Carries item
//! D1/RQ6's own decision-gate caveat (`validation/nested_random_effects/README.md`): a chain
//! deeper than one tier has no bias-free guarantee.

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_chain_execution::{
    gather_subject_group_vector, group_coordinate_tier_and_local,
};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership, GroupChainUnit,
};
use mantra_engine::{
    simulate_subject_with_joint_second_order_sensitivities_with_group, PredictionRecordState,
};
use mantra_model::{ExecutableModelPlan, RecordData, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, fisher_weight, variance_component_and_mean_information_contribution, zero_matrix,
};

fn require_group_chain_hub_scope(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(format!(
            "{entry_point} needs a group-level random-effect block; use the eta-only expected \
             information path for a plan with no group block"
        )));
    }
    require_connected_group_tree(model, entry_point)?;
    if model.occasion_block.is_some() || model.period_block.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a group-level random-effect block combined with an \
             occasion/period block"
        )));
    }
    model.require_expected_information(entry_point)?;
    Ok(())
}

struct GroupChainLinearization {
    included_predictions: Vec<f64>,
    included_endpoints: Vec<usize>,
    included_records: Vec<RecordData>,
    /// records x `(hub_dim + m*q)`, `[hub; eta_1; ...; eta_m]` order.
    latent_jacobian: Vec<Vec<f64>>,
    /// `records x p`: each included record's prediction derivative with respect to every fixed
    /// effect's chart coordinate (`fixed_parameter_ids` order) at the unit's joint mode, the
    /// linearized law's mean Jacobian (issue #330).
    fixed_jacobian: Vec<Vec<f64>>,
    covariance: Vec<Vec<f64>>,
    member_of_row: Vec<usize>,
    /// Each member's own resolved group vector (issue #81 axis 3 phase 9c) — see
    /// `group_chain_linearization_at_conditional_mode`'s own doc comment for why this cannot be
    /// re-derived from `hub` alone outside this function.
    member_group: Vec<Vec<f64>>,
}

#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
fn group_chain_linearization_at_conditional_mode(
    model: &ExecutableModelPlan,
    unit: &GroupChainUnit,
    subject_paths: &BTreeMap<SubjectId, Vec<String>>,
    members: &[&SubjectEvents],
    mode: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GroupChainLinearization> {
    let hub_dim = unit.hub_dimension;
    let group_dim = model.group_dimension();
    let q = model.eta_dimension();
    let hub = &mode[..hub_dim];

    let mut included_predictions = Vec::new();
    let mut included_endpoints = Vec::new();
    let mut included_records = Vec::new();
    let mut member_of_row = Vec::new();
    let mut hub_columns: Vec<Vec<f64>> = Vec::new();
    let mut eta_columns: Vec<Vec<f64>> = Vec::new();
    let mut fixed_jacobian: Vec<Vec<f64>> = Vec::new();
    // Issue #81 axis 3 phase 9c: each member's own resolved group vector, kept for the covariance
    // diagonal's residual-effect-binding resolution below — unlike the single-tier group hub,
    // different members of the *same* unit can resolve different leaf-tier values (only the
    // shared root tier is guaranteed common), so `group` cannot be read from `hub` alone there.
    let mut member_group: Vec<Vec<f64>> = Vec::with_capacity(members.len());

    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = hub_dim + member_index * q;
        let eta = &mode[leaf_offset..leaf_offset + q];
        let path = subject_paths
            .get(&subject.subject)
            .expect("every member subject resolves a group path for its own unit");
        let group = gather_subject_group_vector(model, unit, path, hub);
        member_group.push(group.clone());
        let sensitivities = simulate_subject_with_joint_second_order_sensitivities_with_group(
            model,
            subject,
            eta,
            &group,
            generic_ode_solver,
        )?;
        for sensitivity in &sensitivities {
            if !matches!(
                sensitivity.prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            ) {
                continue;
            }
            included_predictions.push(sensitivity.prediction.prediction);
            included_endpoints.push(sensitivity.prediction.endpoint);
            included_records.push(sensitivity.prediction.record_data());
            member_of_row.push(member_index);
            let p = model.fixed_parameter_ids.len();
            fixed_jacobian.push(sensitivity.gradient[..p].to_vec());
            let group_gradient = &sensitivity.gradient[p + q..p + q + group_dim];
            let mut hub_row = vec![0.0; hub_dim];
            for c in 0..group_dim {
                let (tier_index, local) = group_coordinate_tier_and_local(model, c);
                let offset = unit
                    .offset(tier_index, &path[tier_index])
                    .expect("validated above via subject_paths lookup");
                hub_row[offset + local] += group_gradient[c];
            }
            hub_columns.push(hub_row);
            eta_columns.push(sensitivity.gradient[p..p + q].to_vec());
        }
    }

    let n = included_predictions.len();
    let width = hub_dim + members.len() * q;
    let mut latent_jacobian = vec![vec![0.0; width]; n];
    for row in 0..n {
        latent_jacobian[row][..hub_dim].copy_from_slice(&hub_columns[row]);
        let base = hub_dim + member_of_row[row] * q;
        latent_jacobian[row][base..base + q].copy_from_slice(&eta_columns[row]);
    }

    let mut covariance = vec![vec![0.0; n]; n];
    for row in 0..n {
        for col in 0..n {
            let mut value = 0.0;
            for (&(tier_index, ref _label), &offset) in &unit.offsets {
                let tier = &model.group_chain[tier_index];
                let dim = tier.group_effect_ids.len();
                for k in 0..dim {
                    for l in 0..dim {
                        value += hub_columns[row][offset + k]
                            * tier.sigma_group[k][l]
                            * hub_columns[col][offset + l];
                    }
                }
            }
            if member_of_row[row] == member_of_row[col] {
                for k in 0..q {
                    for l in 0..q {
                        value += eta_columns[row][k] * model.omega[k][l] * eta_columns[col][l];
                    }
                }
            }
            if row == col {
                // Issue #81 axis 3 phase 9c: resolves a Subject- or Group-level residual-effect
                // binding at this record's own member's eta and that member's own resolved group
                // vector (a no-op when no binding is declared) — mirrors `group_information`'s
                // identical phase 9c fix one tier deeper.
                let member = member_of_row[row];
                let member_base = hub_dim + member * q;
                let resolved = model.resolved_endpoint_residual(
                    included_endpoints[row],
                    &mode[member_base..member_base + q],
                    &member_group[member],
                )?;
                value += 1.0
                    / fisher_weight(&resolved, included_predictions[row], &included_records[row])?;
            }
            covariance[row][col] = value;
        }
    }

    Ok(GroupChainLinearization {
        included_predictions,
        included_endpoints,
        included_records,
        latent_jacobian,
        fixed_jacobian,
        covariance,
        member_of_row,
        member_group,
    })
}

/// The fixed-effect block at a population-typical `eta = 0`/every hub coordinate `= 0` point —
/// the multi-tier sibling of `group_information::group_fixed_information_at_zero`.
pub fn group_chain_fixed_information_at_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    Ok(group_chain_fixed_information_at_zero_decomposition(
        model,
        population,
        policy,
        crate::RecordMatrices::Skip,
    )?
    .0)
}

/// [`group_chain_fixed_information_at_zero`], additionally capturing per-subject/per-record
/// attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-facing
/// sibling `information_decomposition`'s `FixedEffectExpectedFimAtLatentZero` dispatch needs.
pub(crate) fn group_chain_fixed_information_at_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_chain_hub_scope(model, "group_chain_fixed_information_at_zero")?;
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let group_dim = model.group_dimension();
    let zero_eta = vec![0.0; q];
    let zero_group = vec![0.0; group_dim];
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        // Bind this subject's declared covariates, if the model reads any (a no-clone no-op
        // otherwise): the occasion/group-aware sensitivity pass does not (issue #61).
        let bound_plan = crate::subject_bound_plan(model, subject)?;
        let model = &*bound_plan;
        let sensitivities = simulate_subject_with_joint_second_order_sensitivities_with_group(
            model,
            subject,
            &zero_eta,
            &zero_group,
            policy.generic_ode_solver,
        )?;
        let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
            .iter()
            .map(|s| (s.prediction.clone(), s.gradient[..p].to_vec()))
            .collect();
        let (subject_values, sub_records) = crate::fixed_effect_subject_record_decomposition(
            model,
            subject,
            p,
            &predictions,
            "fixed-effect Gauss-Newton block at latent = 0 (eta = every hub coordinate = 0); \
             sampling time retained, LLOQ ignored under uncensored continuous-outcome design \
             approximation",
            records,
        )?;
        add_matrix(&mut values, &subject_values);
        subject_contributions.push(crate::SubjectInformationContribution {
            subject: subject.subject.clone(),
            values: subject_values,
            damping: 0.0,
        });
        record_contributions.extend(sub_records);
    }
    Ok((values, subject_contributions, record_contributions))
}

/// The fixed-effect block by conditional Gauss-Newton at each top-level unit's own joint `[hub;
/// eta_1..eta_m]` conditional mode, rather than the population-typical `latent = 0` point
/// [`group_chain_fixed_information_at_zero`] uses — the multi-tier sibling of
/// `group_information::group_fixed_information_at_conditional_modes` (issue #81 axis 1 item B,
/// itself mirroring issues #190/#191).
///
/// Units are evaluated in parallel and summed serially in root-label order for bitwise
/// thread-count invariance, mirroring `group_chain_expected_information_blocks_cached`'s own
/// convention. A unit's own mode is re-solved here independently of any mode
/// `group_chain_expected_information_blocks_cached` computed in the same caller's `metric_at`
/// call — the single-tier module accepts the identical duplication for the same reason (each
/// builder warm starts, at best, from its own separate cache; no cross-call mode-sharing plumbing
/// exists at the metric-field layer for either sibling).
#[allow(clippy::needless_range_loop)]
pub fn group_chain_fixed_information_at_conditional_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_chain_execution::GroupChainModeCache>,
) -> Result<Vec<Vec<f64>>> {
    Ok(
        group_chain_fixed_information_at_conditional_modes_decomposition(
            model,
            population,
            policy,
            cache,
            crate::RecordMatrices::Skip,
        )?
        .0,
    )
}

/// [`group_chain_fixed_information_at_conditional_modes`], additionally capturing per-subject/
/// per-record attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-
/// facing sibling `information_decomposition`'s `FixedEffectConditionalGaussNewtonLatentModes`
/// dispatch needs, mirroring `group_information`'s own decomposition sibling one tier deeper.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub(crate) fn group_chain_fixed_information_at_conditional_modes_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_chain_execution::GroupChainModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_chain_fixed_information_at_conditional_modes_decomposition_in_region(
            model, population, policy, cache, records,
        )
    })?
}

/// [`group_chain_fixed_information_at_conditional_modes_decomposition`], inside the region it opened.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
fn group_chain_fixed_information_at_conditional_modes_decomposition_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_chain_execution::GroupChainModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_chain_hub_scope(model, "group_chain_fixed_information_at_conditional_modes")?;
    // Issue #81 axis 3 phase 9c: mirrors `group_fixed_information_at_conditional_modes`'s identical
    // guard one tier deeper — `fixed_effect_subject_record_decomposition` has no per-record latent
    // context to resolve a binding against, and this function evaluates at each unit's own nonzero
    // conditional mode.
    if !model.residual_effect_bindings.is_empty() {
        return Err(MantraError::Unsupported(
            "group_chain_fixed_information_at_conditional_modes does not take a \
residual-effect binding (issue #81 axis 3): at a nonzero mode the effect scales the record's \
variance, and this block weights each record at its prediction alone; use the default Auto/EtaZeroExpected \
fixed-effect metric instead"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();

    let membership = resolve_group_membership(model, population)?;
    let units = group_chain_units(model, &membership);
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

    let mut ordered = units;
    ordered.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    type MemberContribution = (
        SubjectId,
        Vec<Vec<f64>>,
        Vec<crate::RecordInformationContribution>,
    );
    let contributions: Vec<Vec<MemberContribution>> = mantra_exec::try_map(
        mantra_exec::Axis::Group,
        &ordered,
        |unit| -> Result<Vec<MemberContribution>> {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let mode = mantra_engine::group_chain_execution::group_chain_joint_mode_search(
                model,
                unit,
                &membership.subject_group_path,
                &members,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                cache.and_then(|c| c.seed_for(&unit.root_label)),
            )?
            .mode;
            let hub_dim = unit.hub_dimension;
            let mut member_results = Vec::with_capacity(members.len());
            for (member_index, subject) in members.iter().enumerate() {
                let leaf_offset = hub_dim + member_index * q;
                let eta = &mode[leaf_offset..leaf_offset + q];
                let path = membership
                    .subject_group_path
                    .get(&subject.subject)
                    .expect("every member subject resolves a group path for its own unit");
                let group = gather_subject_group_vector(model, unit, path, &mode[..hub_dim]);
                let sensitivities =
                    simulate_subject_with_joint_second_order_sensitivities_with_group(
                        model,
                        subject,
                        eta,
                        &group,
                        policy.generic_ode_solver,
                    )?;
                let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
                    .iter()
                    .map(|s| (s.prediction.clone(), s.gradient[..p].to_vec()))
                    .collect();
                let (subject_values, sub_records) =
                    crate::fixed_effect_subject_record_decomposition(
                        model,
                        subject,
                        p,
                        &predictions,
                        "fixed-effect Gauss-Newton block at this unit's own joint [hub; \
                         eta_1..eta_m] conditional mode; sampling time retained, LLOQ ignored \
                         under uncensored continuous-outcome design approximation",
                        records,
                    )?;
                member_results.push((subject.subject.clone(), subject_values, sub_records));
            }
            Ok(member_results)
        },
    )?;

    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for unit_results in contributions {
        for (subject_id, subject_values, sub_records) in unit_results {
            add_matrix(&mut values, &subject_values);
            subject_contributions.push(crate::SubjectInformationContribution {
                subject: subject_id,
                values: subject_values,
                damping: 0.0,
            });
            record_contributions.extend(sub_records);
        }
    }
    Ok((values, subject_contributions, record_contributions))
}

/// Every expected-information block a group-chain uncertainty metric needs (see the module doc for
/// why cross terms among the sandwich-derived coordinates are always computed, never presumed
/// zero, and why they aren't split into named per-tier fields).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupChainExpectedInformationBlocks {
    /// The fixed-effect block at latent = 0, `J^T R^-1 J` conditional on the random effects: the
    /// fit's metric reads it.
    pub fixed: Vec<Vec<f64>>,
    /// The fixed-effect information of the linearized marginal law at each top-level unit's joint
    /// conditional mode (issue #330): `dmu^T V^-1 dmu` with the `V` the variance components read,
    /// through the same factor; the reduced (block-diagonal) Fisher information. An effect
    /// relation's auxiliary has a zero row. The uncertainty report reads it.
    #[serde(default)]
    pub fixed_linearized_marginal: Vec<Vec<f64>>,
    /// Dense sandwich over `[omega_log_cholesky; sigma_tier_0_log_cholesky; ...;
    /// sigma_tier_{k-1}_log_cholesky; residual_log]` coordinates, in that order.
    pub variance_component_information: Vec<Vec<f64>>,
    /// The largest Cholesky damping any unit's linearized covariance needed (`0.0` when every
    /// unit's `V` was exactly positive definite).
    pub regularization: f64,
}

/// Computes [`GroupChainExpectedInformationBlocks`], one top-level unit at a time (evaluated in
/// parallel, summed serially in root-label order for bitwise thread-count invariance). `step` is
/// the finite-difference step the residual-error block's derivative uses.
#[allow(clippy::needless_range_loop)]
pub fn group_chain_expected_information_blocks_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupChainExpectedInformationBlocks> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_chain_expected_information_blocks_cached_in_region(model, population, policy, step)
    })?
}

/// [`group_chain_expected_information_blocks_cached`], inside the region it opened.
#[allow(clippy::needless_range_loop)]
fn group_chain_expected_information_blocks_cached_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupChainExpectedInformationBlocks> {
    require_group_chain_hub_scope(model, "group_chain_expected_information_blocks_cached")?;

    model.reject_structured_omega("group_chain_information")?;
    let free_q = model.omega_free_dimension();
    let m_omega = model.omega_coordinate_dimension();
    // The free residual coordinates (issue #325): a held scale is no coordinate of the information.
    let residual_coordinates = model.free_residual_log_coordinates();
    // Built once for the evaluation, on first use, not once per subject.
    let perturbed = crate::perturbed_plans::PerturbedPlans::new(
        step,
        || Ok(residual_coordinates.clone()),
        |at| model.with_free_residual_log_coordinates(at),
    );
    let residual_dim = residual_coordinates.len();
    let m_tiers: Vec<usize> = (0..model.group_chain.len())
        .map(|tier| model.group_coordinate_dimension(tier))
        .collect();
    let m_tiers_total: usize = m_tiers.iter().sum();
    let dimension = m_omega + m_tiers_total + residual_dim;

    // Every effect held (issue #325): no Omega coordinate, so no derivative slice.
    let mut omega_derivatives_natural = Vec::with_capacity(m_omega);
    if free_q > 0 {
        let omega_point = model.free_omega_chart_point()?;
        let (_, omega_natural_jacobian) =
            omega_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_omega {
            let mut derivative = vec![vec![0.0; free_q]; free_q];
            let mut row = 0;
            for i in 0..free_q {
                for j in 0..=i {
                    derivative[i][j] = omega_natural_jacobian[row][a];
                    derivative[j][i] = omega_natural_jacobian[row][a];
                    row += 1;
                }
            }
            omega_derivatives_natural.push(model.expand_omega_derivative_like(&derivative));
        }
    }

    // Per-tier natural-chart derivatives of that tier's own Sigma_tier, in group_chain order.
    let tier_derivatives_natural: Vec<Vec<Vec<Vec<f64>>>> = (0..model.group_chain.len())
        .map(|tier| crate::group_log_cholesky_natural_derivatives(model, tier))
        .collect::<Result<_>>()?;

    let membership = resolve_group_membership(model, population)?;
    let units = group_chain_units(model, &membership);
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

    let mut ordered = units;
    ordered.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    let p = model.fixed_parameter_ids.len();
    let auxiliaries =
        crate::effect_relation_auxiliary_positions(model, &(0..p).collect::<Vec<_>>());
    let contributions: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>, f64)> = mantra_exec::try_map(
        mantra_exec::Axis::Group,
        &ordered,
        |unit| -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, f64)> {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let mode = mantra_engine::group_chain_execution::group_chain_joint_mode_search(
                model,
                unit,
                &membership.subject_group_path,
                &members,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )?
            .mode;
            let linearization = group_chain_linearization_at_conditional_mode(
                model,
                unit,
                &membership.subject_group_path,
                &members,
                &mode,
                policy.generic_ode_solver,
            )?;
            let n = linearization.included_predictions.len();
            let q = model.eta_dimension();
            let hub_dim = unit.hub_dimension;
            let mut derivatives = Vec::with_capacity(dimension);
            for domega in &omega_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        if linearization.member_of_row[row] != linearization.member_of_row[col] {
                            continue;
                        }
                        let base = hub_dim + linearization.member_of_row[row] * q;
                        let mut value = 0.0;
                        for k in 0..q {
                            for l in 0..q {
                                value += linearization.latent_jacobian[row][base + k]
                                    * domega[k][l]
                                    * linearization.latent_jacobian[col][base + l];
                            }
                        }
                        derivative[row][col] = value;
                    }
                }
                derivatives.push(derivative);
            }
            for (tier_index, tier_derivatives) in tier_derivatives_natural.iter().enumerate() {
                let dim = model.group_chain[tier_index].group_effect_ids.len();
                let instance_offsets: Vec<usize> = unit
                    .offsets
                    .iter()
                    .filter(|((t, _), _)| *t == tier_index)
                    .map(|(_, &offset)| offset)
                    .collect();
                for dsigma in tier_derivatives {
                    let mut derivative = vec![vec![0.0; n]; n];
                    for row in 0..n {
                        for col in 0..n {
                            let mut value = 0.0;
                            for &offset in &instance_offsets {
                                for k in 0..dim {
                                    for l in 0..dim {
                                        value += linearization.latent_jacobian[row][offset + k]
                                            * dsigma[k][l]
                                            * linearization.latent_jacobian[col][offset + l];
                                    }
                                }
                            }
                            derivative[row][col] = value;
                        }
                    }
                    derivatives.push(derivative);
                }
            }
            derivatives.extend(crate::perturbed_plans::reciprocal_weight_derivatives(
                &perturbed,
                step,
                residual_dim,
                n,
                |plan, row| {
                    // Issue #81 axis 3 phase 9c: resolved at this record's own member eta and that
                    // member's own resolved group vector, mirroring the covariance diagonal's
                    // identical fix above.
                    let member = linearization.member_of_row[row];
                    let member_base = hub_dim + member * q;
                    fisher_weight(
                        plan.resolved_endpoint_residual(
                            linearization.included_endpoints[row],
                            &mode[member_base..member_base + q],
                            &linearization.member_group[member],
                        )?
                        .as_ref(),
                        linearization.included_predictions[row],
                        &linearization.included_records[row],
                    )
                },
            )?);
            let mut mean_jacobian = linearization.fixed_jacobian.clone();
            crate::zero_mean_jacobian_columns(&mut mean_jacobian, &auxiliaries);
            variance_component_and_mean_information_contribution(
                &linearization.covariance,
                &derivatives,
                &mean_jacobian,
                p,
            )
        },
    )?;

    let mut values = zero_matrix(dimension);
    let mut fixed_linearized_marginal = zero_matrix(p);
    let mut regularization = 0.0_f64;
    for (unit_values, unit_fixed, damping) in &contributions {
        add_matrix(&mut values, unit_values);
        add_matrix(&mut fixed_linearized_marginal, unit_fixed);
        regularization = regularization.max(*damping);
    }

    let fixed = group_chain_fixed_information_at_zero(model, population, policy)?;

    Ok(GroupChainExpectedInformationBlocks {
        fixed,
        fixed_linearized_marginal,
        variance_component_information: values,
        regularization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group_information::group_expected_information_blocks_cached;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration,
    };
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterDomain, ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
        RandomEffectLevel, ScientificModel, SemanticId as ModelSemanticId, StructuralComponent,
        Unit,
    };

    fn single_tier_model(sigma_group_variance: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: ModelSemanticId("group-chain-information-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: ModelSemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: ModelSemanticId("IIV_CL".into()),
                    effects: vec![ModelSemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: ModelSemanticId("IOG_SITE".into()),
                    effects: vec![ModelSemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![sigma_group_variance]],
                    level: RandomEffectLevel::Group {
                        covariate: ModelSemanticId("SITE".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: ModelSemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: ModelSemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: ModelSemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: ModelSemanticId("KAPPA_SITE".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: ModelSemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: ModelSemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: ModelSemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: ModelSemanticId("CL_i".into()),
                volume: ModelSemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: ModelSemanticId("DV".into()),
                component: ModelSemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: ModelSemanticId("SIGMA".into()),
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

    fn fixture(
        sigma_group_variance: f64,
        n_groups: usize,
    ) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = single_tier_model(sigma_group_variance);
        let mut subjects = Vec::new();
        let mut levels = Vec::new();
        for g in 0..n_groups {
            let site = format!("S{g}");
            levels.push(site.clone());
            for s in 0..2 {
                let jitter = 0.05 * (g as f64) + 0.02 * (s as f64);
                subjects.push(subject(
                    &format!("g{g}s{s}"),
                    &site,
                    [2.4 + jitter, 0.9 + jitter],
                ));
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical { levels },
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
    #[allow(clippy::needless_range_loop)]
    fn single_unparented_tier_matches_group_information_within_tolerance() {
        let (model, population) = fixture(0.04, 3);
        let policy = policy();
        let old =
            group_expected_information_blocks_cached(&model, &population, &policy, 1e-4).unwrap();
        let new =
            group_chain_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();

        for (row_a, row_b) in old.fixed.iter().zip(new.fixed.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!((a - b).abs() < 1e-9, "fixed: {a} vs {b}");
            }
        }
        // [omega; sigma_group; residual] order at depth 1 -- assemble old's own named blocks into
        // the same dense layout new returns directly.
        let m_omega = old.omega.len();
        let m_sigma = old.sigma_group.len();
        let m_residual = old.residual.len();
        let dim = m_omega + m_sigma + m_residual;
        assert_eq!(new.variance_component_information.len(), dim);
        let mut expected = vec![vec![0.0; dim]; dim];
        for i in 0..m_omega {
            for j in 0..m_omega {
                expected[i][j] = old.omega[i][j];
            }
        }
        for i in 0..m_sigma {
            for j in 0..m_sigma {
                expected[m_omega + i][m_omega + j] = old.sigma_group[i][j];
            }
        }
        for i in 0..m_residual {
            for j in 0..m_residual {
                expected[m_omega + m_sigma + i][m_omega + m_sigma + j] = old.residual[i][j];
            }
        }
        for i in 0..m_omega {
            for j in 0..m_sigma {
                expected[i][m_omega + j] = old.omega_sigma_group_cross[i][j];
                expected[m_omega + j][i] = old.omega_sigma_group_cross[i][j];
            }
        }
        for i in 0..m_omega {
            for j in 0..m_residual {
                expected[i][m_omega + m_sigma + j] = old.omega_residual_cross[i][j];
                expected[m_omega + m_sigma + j][i] = old.omega_residual_cross[i][j];
            }
        }
        for i in 0..m_sigma {
            for j in 0..m_residual {
                expected[m_omega + i][m_omega + m_sigma + j] = old.sigma_group_residual_cross[i][j];
                expected[m_omega + m_sigma + j][m_omega + i] = old.sigma_group_residual_cross[i][j];
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                assert!(
                    (new.variance_component_information[i][j] - expected[i][j]).abs() < 1e-6,
                    "[{i}][{j}]: {} vs {}",
                    new.variance_component_information[i][j],
                    expected[i][j]
                );
            }
        }
    }

    /// Issue #81 axis 3 phase 9c: [`single_unparented_tier_matches_group_information_within_
    /// tolerance`]'s identical cross-check, on a model with a Group-level residual-effect binding
    /// — proves `group_chain_expected_information_blocks_cached`'s newly-fixed residual resolution
    /// agrees with `group_information`'s own (already-verified) single-tier fix, not just that
    /// both compile.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn single_unparented_tier_matches_group_information_within_tolerance_with_a_residual_effect_binding(
    ) {
        let mut value = serde_json::to_value(&single_tier_model(0.04).model).unwrap();
        value["residual_effects"] = serde_json::json!([{
            "id": "ROG_SIGMA", "scale": "SIGMA", "effect": "KAPPA_SITE"
        }]);
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let model = model.compile().unwrap();
        assert_eq!(
            model.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(0)
        );
        let (_, population) = fixture(0.04, 3);
        let policy = policy();
        let old =
            group_expected_information_blocks_cached(&model, &population, &policy, 1e-4).unwrap();
        let new =
            group_chain_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();

        for (row_a, row_b) in old.fixed.iter().zip(new.fixed.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!((a - b).abs() < 1e-9, "fixed: {a} vs {b}");
            }
        }
        let m_omega = old.omega.len();
        let m_sigma = old.sigma_group.len();
        let m_residual = old.residual.len();
        let dim = m_omega + m_sigma + m_residual;
        assert_eq!(new.variance_component_information.len(), dim);
        let mut expected = vec![vec![0.0; dim]; dim];
        for i in 0..m_omega {
            for j in 0..m_omega {
                expected[i][j] = old.omega[i][j];
            }
        }
        for i in 0..m_sigma {
            for j in 0..m_sigma {
                expected[m_omega + i][m_omega + j] = old.sigma_group[i][j];
            }
        }
        for i in 0..m_residual {
            for j in 0..m_residual {
                expected[m_omega + m_sigma + i][m_omega + m_sigma + j] = old.residual[i][j];
            }
        }
        for i in 0..m_omega {
            for j in 0..m_sigma {
                expected[i][m_omega + j] = old.omega_sigma_group_cross[i][j];
                expected[m_omega + j][i] = old.omega_sigma_group_cross[i][j];
            }
        }
        for i in 0..m_omega {
            for j in 0..m_residual {
                expected[i][m_omega + m_sigma + j] = old.omega_residual_cross[i][j];
                expected[m_omega + m_sigma + j][i] = old.omega_residual_cross[i][j];
            }
        }
        for i in 0..m_sigma {
            for j in 0..m_residual {
                expected[m_omega + i][m_omega + m_sigma + j] = old.sigma_group_residual_cross[i][j];
                expected[m_omega + m_sigma + j][m_omega + i] = old.sigma_group_residual_cross[i][j];
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                assert!(
                    (new.variance_component_information[i][j] - expected[i][j]).abs() < 1e-6,
                    "[{i}][{j}]: {} vs {}",
                    new.variance_component_information[i][j],
                    expected[i][j]
                );
            }
        }
    }

    fn eta_only_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: ModelSemanticId("group-chain-information-eta-only-oracle".into()),
            parameters: vec![
                PopulationParameter {
                    id: ModelSemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: ModelSemanticId("IIV_CL".into()),
                effects: vec![ModelSemanticId("ETA_CL".into())],
                covariance: vec![vec![0.09]],
                level: RandomEffectLevel::Subject,
                same: Vec::new(),
                covariance_cholesky: None,
                structure: None,
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: ModelSemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: ModelSemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::RandomEffect {
                                    id: ModelSemanticId("ETA_CL".into()),
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: ModelSemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: ModelSemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: ModelSemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: ModelSemanticId("CL_i".into()),
                volume: ModelSemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: ModelSemanticId("DV".into()),
                component: ModelSemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: ModelSemanticId("SIGMA".into()),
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
        model.compile().expect("an eta-only model compiles")
    }

    fn two_tier_model(sigma_site_variance: f64, sigma_study_variance: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: ModelSemanticId("group-chain-information-two-tier-test".into()),
            parameters: vec![
                PopulationParameter {
                    id: ModelSemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: ModelSemanticId("SIGMA".into()),
                    value: 0.2,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Nonnegative,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![
                RandomEffectBlock {
                    id: ModelSemanticId("IIV_CL".into()),
                    effects: vec![ModelSemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: ModelSemanticId("IOG_SITE".into()),
                    effects: vec![ModelSemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![sigma_site_variance]],
                    level: RandomEffectLevel::Group {
                        covariate: ModelSemanticId("SITE".into()),
                        parent: Some(ModelSemanticId("STUDY".into())),
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: ModelSemanticId("IOG_STUDY".into()),
                    effects: vec![ModelSemanticId("KAPPA_STUDY".into())],
                    covariance: vec![vec![sigma_study_variance]],
                    level: RandomEffectLevel::Group {
                        covariate: ModelSemanticId("STUDY".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: ModelSemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: ModelSemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: ModelSemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: ModelSemanticId("KAPPA_SITE".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: ModelSemanticId("KAPPA_STUDY".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: ModelSemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: ModelSemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: ModelSemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: ModelSemanticId("CL_i".into()),
                volume: ModelSemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: ModelSemanticId("DV".into()),
                component: ModelSemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: ModelSemanticId("SIGMA".into()),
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
            .expect("a two-tier group-bearing model compiles")
    }

    fn two_tier_subject(id: &str, site: &str, study: &str, dv: [f64; 2]) -> SubjectEvents {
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

    /// As both tier variances shrink toward zero, the group-chain expected-information blocks'
    /// fixed and omega sub-blocks should converge to what the eta-only path computes on the same
    /// cohort -- the two-tier sibling of `group_information`'s own
    /// `fixed_omega_blocks_match_the_eta_only_oracle_when_sigma_group_variance_is_negligible`.
    /// Three subjects in two sites of one study (one top-level unit).
    fn two_tier_population() -> SegmentedPopulation {
        let subjects = vec![
            two_tier_subject("a1", "S1", "T1", [2.4, 0.9]),
            two_tier_subject("a2", "S1", "T1", [2.0, 0.7]),
            two_tier_subject("b1", "S2", "T1", [3.3, 1.6]),
        ];
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        SegmentedPopulation {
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
        }
    }

    #[test]
    fn fixed_omega_blocks_match_the_eta_only_oracle_when_both_tier_variances_are_negligible() {
        let model = two_tier_model(1e-9, 1e-9);
        let population = two_tier_population();
        let policy = policy();
        let blocks =
            group_chain_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();

        let oracle = eta_only_model();
        let eta_only_fixed =
            crate::expected_fim_eta_zero(&oracle, &population, 1e-4, policy.generic_ode_solver)
                .unwrap();
        for (row_a, row_b) in blocks.fixed.iter().zip(eta_only_fixed.values.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 1e-3 * b.abs().max(1.0),
                    "fixed block: {a} vs eta-only {b}"
                );
            }
        }

        let eta_only_omega = crate::expected_information_omega_log_cholesky_cached(
            &oracle,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        let m_omega = eta_only_omega.values.len();
        for i in 0..m_omega {
            for j in 0..m_omega {
                let a = blocks.variance_component_information[i][j];
                let b = eta_only_omega.values[i][j];
                assert!(
                    (a - b).abs() < 5e-2 * b.abs().max(1.0),
                    "omega block: {a} vs eta-only {b}"
                );
            }
        }
    }

    /// Issue #330: the fixed-effect block the uncertainty report reads carries the random effects'
    /// variance. `CL_i = CL exp(ETA_CL + KAPPA_SITE + KAPPA_STUDY)`, so on `CL`'s log chart the
    /// mean Jacobian `a` is the study effect's own column, and `V >= a sigma_study a^T` gives
    /// `a^T V^-1 a <= 1 / sigma_study` per top-level unit (one here); the bound reads no MANTRA
    /// code. The `latent = 0` block `J^T R^-1 J` the report used to read is above it.
    #[test]
    fn the_linearized_marginal_fixed_block_is_bounded_by_the_top_tier_variance() {
        let sigma_study = 0.04;
        let model = two_tier_model(0.04, sigma_study);
        let population = two_tier_population();
        let blocks =
            group_chain_expected_information_blocks_cached(&model, &population, &policy(), 1e-4)
                .unwrap();
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let bound = 1.0 / sigma_study;
        let marginal = blocks.fixed_linearized_marginal[cl][cl];
        assert!(
            marginal > 0.0 && marginal <= bound * (1.0 + 1e-9),
            "marginal {marginal} vs bound {bound}"
        );
        assert!(
            blocks.fixed[cl][cl] > bound,
            "control: the latent = 0 block {} must exceed the bound {bound}",
            blocks.fixed[cl][cl]
        );
    }

    /// Issue #81 axis 1 item B, ported to the multi-tier chain: the fixed-effect block by
    /// conditional Gauss-Newton at each unit's own joint mode should diverge from the `latent = 0`
    /// block once informative data pulls a genuine 2-tier unit's own mode away from zero — the
    /// multi-tier sibling of `group_information`'s own
    /// `fixed_information_at_conditional_modes_differs_from_at_zero_for_informative_data`, run at
    /// depth 2 to actually exercise the new multi-tier mode-search path rather than re-confirming
    /// the single-tier function.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_at_conditional_modes_differs_from_at_zero_for_a_two_tier_chain() {
        let model = two_tier_model(0.04, 0.04);
        let mut subjects = Vec::new();
        let mut site_levels = Vec::new();
        let mut study_levels = Vec::new();
        for t in 0..2 {
            let study = format!("T{t}");
            study_levels.push(study.clone());
            for s in 0..2 {
                let site = format!("S{t}_{s}");
                site_levels.push(site.clone());
                for i in 0..2 {
                    let jitter = 0.05 * (t as f64) + 0.03 * (s as f64) + 0.01 * (i as f64);
                    subjects.push(two_tier_subject(
                        &format!("t{t}s{s}i{i}"),
                        &site,
                        &study,
                        [2.4 + jitter, 0.9 + jitter],
                    ));
                }
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        let population = SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![
                    CovariateDeclaration {
                        id: "SITE".into(),
                        value: DeclaredValueType::Categorical {
                            levels: site_levels,
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                    CovariateDeclaration {
                        id: "STUDY".into(),
                        value: DeclaredValueType::Categorical {
                            levels: study_levels,
                        },
                        missingness: MissingnessDeclaration::Forbidden,
                    },
                ],
                ..EventDeclarations::default()
            },
        };
        let policy = policy();
        let at_zero =
            group_chain_fixed_information_at_zero(&model, &population, &RuntimePolicy::default())
                .unwrap();
        let at_modes =
            group_chain_fixed_information_at_conditional_modes(&model, &population, &policy, None)
                .unwrap();
        let p = model.fixed_parameter_ids.len();
        assert_eq!(at_zero.len(), p);
        assert_eq!(at_modes.len(), p);
        for i in 0..p {
            for j in 0..p {
                assert!(
                    (at_modes[i][j] - at_modes[j][i]).abs() < 1e-8,
                    "conditional-mode fixed block should be symmetric: [{i}][{j}]={} vs [{j}][{i}]={}",
                    at_modes[i][j],
                    at_modes[j][i]
                );
            }
        }
        let mut differs = false;
        for i in 0..p {
            for j in 0..p {
                if (at_modes[i][j] - at_zero[i][j]).abs() > 1e-6 {
                    differs = true;
                }
            }
        }
        assert!(
            differs,
            "conditional-mode fixed information should diverge from the latent=0 expected block \
             once data pulls a two-tier chain's own joint mode away from zero"
        );
    }

    /// Issue #81 axis 1 item C, phase C-xiv: the decomposition-capturing siblings must produce
    /// exactly the same total the pre-existing functions do, and the per-subject contributions
    /// must sum back to that total.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_decomposition_totals_match_the_existing_functions_bitwise() {
        let (model, population) = fixture(0.04, 4);
        let policy = policy();

        let at_zero =
            group_chain_fixed_information_at_zero(&model, &population, &RuntimePolicy::default())
                .unwrap();
        let (at_zero_decomposed, subjects, records) =
            group_chain_fixed_information_at_zero_decomposition(
                &model,
                &population,
                &RuntimePolicy::default(),
                crate::RecordMatrices::Report,
            )
            .unwrap();
        assert_eq!(at_zero, at_zero_decomposed);
        assert_eq!(subjects.len(), population.subjects.len());
        assert!(!records.is_empty());
        let p = at_zero.len();
        let mut summed = vec![vec![0.0; p]; p];
        for subject in &subjects {
            for i in 0..p {
                for j in 0..p {
                    summed[i][j] += subject.values[i][j];
                }
            }
        }
        assert_eq!(summed, at_zero);

        let at_modes =
            group_chain_fixed_information_at_conditional_modes(&model, &population, &policy, None)
                .unwrap();
        let (at_modes_decomposed, subjects_modes, records_modes) =
            group_chain_fixed_information_at_conditional_modes_decomposition(
                &model,
                &population,
                &policy,
                None,
                crate::RecordMatrices::Report,
            )
            .unwrap();
        assert_eq!(at_modes, at_modes_decomposed);
        assert_eq!(subjects_modes.len(), population.subjects.len());
        assert!(!records_modes.is_empty());
    }
}
