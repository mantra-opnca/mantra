//! Expected-information blocks for group-hub (issue #81 axis 1, phase 4b-ii-D) models: a
//! `Sigma_group` (group-level covariance) block that has no eta-only analogue, plus group-aware
//! versions of the fixed/Omega/residual blocks the eta-only path already has under
//! [`crate::expected_fim_eta_zero`]/[`crate::expected_information_omega_log_cholesky_cached`]/
//! [`crate::expected_information_residual_log_positive_cached`]. This is the group-hub sibling of
//! [`crate::occasion_information`], mirroring its sandwich-construction machinery
//! (`variance_component_information_contribution`/`fisher_weight`/`add_matrix`/`zero_matrix`,
//! reused unchanged), but the coupling is *cross-subject* rather than *within-subject*: a group's
//! `kappa_g` is shared by every member subject's own predictions, so the linearization unit is one
//! *group* (its whole joint `[kappa_g; eta_1; ...; eta_m]` conditional mode), not one subject —
//! exactly the block `mantra_engine::group_execution::group_joint_mode_search` already solves for.
//!
//! **`Sigma_latent` for one group**: `blockdiag(Sigma_group (r x r), Omega, Omega, ..., Omega)` —
//! one shared *outer* `Sigma_group` block (`kappa_g` occurs once per group, not once per member)
//! and `m` repeated `Omega` blocks (each member's own private eta prior, added once per member —
//! confirmed directly from `mantra_engine::group_execution::group_full_joint_gradient_hessian`'s
//! own construction). Unlike `Pi` (repeated once per occasion instance *within* one subject),
//! `Sigma_group` is a single hub shared by the *whole* group, so its own expected-information
//! sandwich is built from one dense sandwich spanning every member's records at once, never
//! summed member-by-member the way the `Omega` block is.
//!
//! **Cross-member coupling**: `V` restricted to member `k`'s records against member `j`'s records
//! (`k != j`) comes *only* from `Sigma_group` (`J_k,kappa * Sigma_group * J_j,kappa^T`) — `Omega`
//! and residual noise contribute nothing across members, since each member's own eta and residual
//! noise are private and independent.
//!
//! **Cross-information** (`Omega` x `Sigma_group`, `Omega` x residual, `Sigma_group` x residual)
//! is not presumed zero, for the same reason `Omega` x `Pi` isn't in `occasion_information.rs`:
//! both enter `V` additively through the same kind of quadratic-form sandwich, and `V^-1` is dense
//! even where a single derivative block (e.g. `dV/domega`) is block-diagonal by member.
//!
//! **The fixed block's evaluation point** mirrors `expected_fim_eta_zero`/
//! `occasion_fixed_information_at_zero`: a population-typical `eta_i = 0`/`kappa_g = 0` point.
//! Unlike every other block here, this point does not depend on group membership at all (it is
//! the same all-zero vector regardless of which subjects belong to which group), so it needs no
//! group-membership resolution — a plain per-subject loop, exactly like the eta-only path's own.
//!
//! **Scope.** A single, unparented group tier only
//! (`mantra_engine::group_membership::require_single_group_tier`), and no occasion/period block
//! combined with a group block (procedural, not compile-time-structural — re-checked here exactly
//! as `simulate_subject_with_joint_second_order_sensitivities_with_group` already does). This
//! module does *not* call the blanket `mantra_engine::reject_group_level_random_effects` — that
//! would reject the very capability being added here, exactly how `occasion_information.rs` never
//! calls the occasion blanket guard either.

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::{require_single_group_tier, resolve_group_membership};
use mantra_engine::{
    simulate_subject_with_joint_second_order_sensitivities_with_group, PredictionRecordState,
};
use mantra_model::{ExecutableModelPlan, RecordData, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, fisher_weight, variance_component_and_mean_information_contribution, zero_matrix,
};

fn require_group_hub_scope(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(format!(
            "{entry_point} needs a group-level random-effect block; use the eta-only expected \
             information path for a plan with no group block"
        )));
    }
    require_single_group_tier(model, entry_point)?;
    if model.occasion_block.is_some() || model.period_block.is_some() {
        return Err(MantraError::Unsupported(format!(
            "{entry_point} does not support a group-level random-effect block combined with an \
             occasion/period block"
        )));
    }
    model.require_expected_information(entry_point)?;
    Ok(())
}

/// One group's own linearization at its joint `[kappa_g; eta_1; ...; eta_m]` conditional mode —
/// the group-hub analogue of `occasion_information`'s (private) `OccasionSubjectLinearization`.
struct GroupLinearization {
    included_predictions: Vec<f64>,
    included_endpoints: Vec<usize>,
    included_records: Vec<RecordData>,
    /// records x `(r + m*q)`, `[kappa_g; eta_1; ...; eta_m]` order.
    latent_jacobian: Vec<Vec<f64>>,
    /// `records x p`: each included record's prediction derivative with respect to every fixed
    /// effect's chart coordinate (`fixed_parameter_ids` order) at the group's joint mode, the
    /// linearized law's mean Jacobian (issue #330).
    fixed_jacobian: Vec<Vec<f64>>,
    /// `V = J_group * Sigma_latent * J_group^T + R`.
    covariance: Vec<Vec<f64>>,
    /// Which member (0-indexed within the group) each included record belongs to — lets the
    /// `Omega` derivative sandwich restrict itself to one member's own block.
    member_of_row: Vec<usize>,
}

#[allow(clippy::needless_range_loop)]
fn group_linearization_at_conditional_mode(
    model: &ExecutableModelPlan,
    members: &[&SubjectEvents],
    mode: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GroupLinearization> {
    let r = model.group_dimension();
    let q = model.eta_dimension();
    let m = members.len();
    let group = &mode[..r];

    let mut included_predictions = Vec::new();
    let mut included_endpoints = Vec::new();
    let mut included_records = Vec::new();
    let mut member_of_row = Vec::new();
    let mut kappa_columns: Vec<Vec<f64>> = Vec::new();
    let mut eta_columns: Vec<Vec<f64>> = Vec::new();
    let mut fixed_jacobian: Vec<Vec<f64>> = Vec::new();

    for (member_index, subject) in members.iter().enumerate() {
        let leaf_offset = r + member_index * q;
        let eta = &mode[leaf_offset..leaf_offset + q];
        let sensitivities = simulate_subject_with_joint_second_order_sensitivities_with_group(
            model,
            subject,
            eta,
            group,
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
            kappa_columns.push(sensitivity.gradient[p + q..p + q + r].to_vec());
            eta_columns.push(sensitivity.gradient[p..p + q].to_vec());
        }
    }

    let n = included_predictions.len();
    let width = r + m * q;
    let mut latent_jacobian = vec![vec![0.0; width]; n];
    for row in 0..n {
        latent_jacobian[row][..r].copy_from_slice(&kappa_columns[row]);
        let base = r + member_of_row[row] * q;
        latent_jacobian[row][base..base + q].copy_from_slice(&eta_columns[row]);
    }

    let mut covariance = vec![vec![0.0; n]; n];
    for row in 0..n {
        for col in 0..n {
            let mut value = 0.0;
            for k in 0..r {
                for l in 0..r {
                    value += kappa_columns[row][k]
                        * model.group_chain[0].sigma_group[k][l]
                        * kappa_columns[col][l];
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
                // binding at this record's own member's eta and the group's shared kappa (a no-op
                // when no binding is declared) — mirrors `subject_linearization`'s phase 6 fix one
                // hub over. `group` is already the resolved group vector directly (no per-record
                // lookup needed, unlike occasion/period — a group value is constant for the whole
                // linearization unit).
                let member_base = r + member_of_row[row] * q;
                let resolved = model.resolved_endpoint_residual(
                    included_endpoints[row],
                    &mode[member_base..member_base + q],
                    group,
                )?;
                value += 1.0
                    / fisher_weight(&resolved, included_predictions[row], &included_records[row])?;
            }
            covariance[row][col] = value;
        }
    }

    Ok(GroupLinearization {
        included_predictions,
        included_endpoints,
        included_records,
        latent_jacobian,
        fixed_jacobian,
        covariance,
        member_of_row,
    })
}

/// The fixed-effect block at `latent = 0` (see the module doc): the standard Gauss-Newton
/// contraction, evaluated at a population-typical `eta = 0`/`kappa_g = 0` point. Needs no group
/// resolution — a plain per-subject loop, since this point doesn't depend on group membership.
pub fn group_fixed_information_at_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    Ok(group_fixed_information_at_zero_decomposition(
        model,
        population,
        policy,
        crate::RecordMatrices::Skip,
    )?
    .0)
}

/// [`group_fixed_information_at_zero`], additionally capturing per-subject/per-record attribution
/// (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-facing sibling
/// `information_decomposition`'s `FixedEffectExpectedFimAtLatentZero` dispatch needs. Record-level
/// attribution is well-defined here: `accumulate_fixed_information` is a pure per-record
/// Gauss-Newton sum, so capturing each subject's own contribution before folding it into the
/// population total is a mechanical extraction, not new math — true even though this quantity's
/// evaluation point (`latent = 0`) is shared by a whole group, since the `latent = 0` block itself
/// has no cross-subject coupling to begin with (the module doc's own point).
pub(crate) fn group_fixed_information_at_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_hub_scope(model, "group_fixed_information_at_zero")?;
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let r = model.group_dimension();
    let zero_eta = vec![0.0; q];
    let zero_group = vec![0.0; r];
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
            "fixed-effect Gauss-Newton block at latent = 0 (eta = kappa_g = 0); sampling time \
             retained, LLOQ ignored under uncensored continuous-outcome design approximation",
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

/// The fixed-effect block by conditional Gauss-Newton at each group's own joint `[kappa_g;
/// eta_1..eta_m]` conditional mode, rather than the population-typical `latent = 0` point
/// [`group_fixed_information_at_zero`] uses — the group-hub mirror of
/// `occasion_information::occasion_fixed_information_at_conditional_modes` (issues #190/#191):
/// wanted whenever the `latent = 0` block is numerically rank-deficient for some fixed-effect
/// coordinate (e.g. a `random_effect_transforms` shape parameter on a group-level kappa, whose row
/// is exactly zero at `kappa_g = 0`).
///
/// Groups are evaluated in parallel and summed serially in group-label order for bitwise
/// thread-count invariance, mirroring `group_expected_information_blocks_cached`'s own convention.
/// A group's own mode is re-solved here independently of any mode
/// `group_expected_information_blocks_cached` computed in the same caller's `metric_at` call —
/// `OccasionMetricField` accepts the identical duplication for the same reason (each builder warm
/// starts, at best, from its own separate cache; no cross-call mode-sharing plumbing exists at the
/// metric-field layer for either sibling).
#[allow(clippy::needless_range_loop)]
pub fn group_fixed_information_at_conditional_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_execution::GroupModeCache>,
) -> Result<Vec<Vec<f64>>> {
    Ok(group_fixed_information_at_conditional_modes_decomposition(
        model,
        population,
        policy,
        cache,
        crate::RecordMatrices::Skip,
    )?
    .0)
}

/// [`group_fixed_information_at_conditional_modes`], additionally capturing per-subject/
/// per-record attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-
/// facing sibling `information_decomposition`'s `FixedEffectConditionalGaussNewtonLatentModes`
/// dispatch needs. `accumulate_fixed_information`'s per-record Gauss-Newton sum stays additive
/// even though the evaluation point (each member's own slice of the group's joint mode) came from
/// a cross-subject joint mode search — the mode search only changes *where* the Jacobian is
/// evaluated, not the additivity of the resulting outer-product sum — so per-member attribution is
/// a mechanical extraction, not new math (see the crate's own `FixedEffectExpectedFimAtLatentZero`
/// doc for the general argument).
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub(crate) fn group_fixed_information_at_conditional_modes_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_execution::GroupModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_fixed_information_at_conditional_modes_decomposition_in_region(
            model, population, policy, cache, records,
        )
    })?
}

/// [`group_fixed_information_at_conditional_modes_decomposition`], inside the region it opened.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
fn group_fixed_information_at_conditional_modes_decomposition_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&mantra_engine::group_execution::GroupModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_hub_scope(model, "group_fixed_information_at_conditional_modes")?;
    // Issue #81 axis 3 phase 9c: `fixed_effect_subject_record_decomposition` (shared with the
    // occasion/group-occasion modules) reads the declared base residual scale — it has no
    // per-record latent context to resolve a binding against, unlike `group_linearization_at_
    // conditional_mode`'s phase 9c fix. Evaluated at each group's own nonzero conditional mode
    // (unlike `group_fixed_information_at_zero`, where a binding resolves to a no-op at
    // `latent = 0`), so a declared binding here would be silently scored against the wrong Fisher
    // weight. Reject explicitly, mirroring `occasion_fixed_information_at_conditional_modes`'s
    // identical phase 8d guard.
    if !model.residual_effect_bindings.is_empty() {
        return Err(MantraError::Unsupported(
            "group_fixed_information_at_conditional_modes does not take a \
residual-effect binding (issue #81 axis 3): at a nonzero mode the effect scales the record's \
variance, and this block weights each record at its prediction alone; use the default Auto/EtaZeroExpected fixed-effect metric \
instead"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();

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

    let ordered: Vec<(&String, &Vec<SubjectId>)> = groups.iter().collect();
    type MemberContribution = (
        SubjectId,
        Vec<Vec<f64>>,
        Vec<crate::RecordInformationContribution>,
    );
    let contributions: Vec<Vec<MemberContribution>> = mantra_exec::try_map(
        mantra_exec::Axis::Group,
        &ordered,
        |(label, subject_ids)| -> Result<Vec<MemberContribution>> {
            let members: Vec<&SubjectEvents> = subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let mode = mantra_engine::group_execution::group_joint_mode_search(
                model,
                &members,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                cache.and_then(|c| c.seed_for(label)),
            )?
            .mode;
            let r = model.group_dimension();
            let q = model.eta_dimension();
            let group = &mode[..r];
            let mut member_results = Vec::with_capacity(members.len());
            for (member_index, subject) in members.iter().enumerate() {
                let leaf_offset = r + member_index * q;
                let eta = &mode[leaf_offset..leaf_offset + q];
                let sensitivities =
                    simulate_subject_with_joint_second_order_sensitivities_with_group(
                        model,
                        subject,
                        eta,
                        group,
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
                        "fixed-effect Gauss-Newton block at this group's own joint [kappa_g; \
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
    for group_results in contributions {
        for (subject_id, subject_values, sub_records) in group_results {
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

/// Every expected-information block a group-hub uncertainty metric needs, plus every pairwise
/// cross block among the sandwich-derived ones (Omega, Sigma_group, residual) — see the module
/// doc for why cross terms among them are not presumed zero and are always computed rather than
/// approximated away silently.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupExpectedInformationBlocks {
    /// The fixed-effect block at latent = 0, `J^T R^-1 J` conditional on the random effects
    /// ([`group_fixed_information_at_zero`]): the fit's metric reads it.
    pub fixed: Vec<Vec<f64>>,
    /// The fixed-effect information of the linearized marginal law at each group's joint
    /// `[kappa_g; eta_1..eta_m]` conditional mode (issue #330): `dmu^T V^-1 dmu` with the `V` every
    /// variance block here reads, through the same factor; the reduced (block-diagonal) Fisher
    /// information (`crate::variance_component_and_mean_information_contribution`). An effect
    /// relation's auxiliary has a zero row. The uncertainty report reads it.
    #[serde(default)]
    pub fixed_linearized_marginal: Vec<Vec<f64>>,
    pub omega: Vec<Vec<f64>>,
    pub sigma_group: Vec<Vec<f64>>,
    pub residual: Vec<Vec<f64>>,
    pub omega_sigma_group_cross: Vec<Vec<f64>>,
    pub omega_residual_cross: Vec<Vec<f64>>,
    pub sigma_group_residual_cross: Vec<Vec<f64>>,
    /// The largest Cholesky damping any group's linearized covariance needed (`0.0` when every
    /// group's `V` was exactly positive definite).
    pub regularization: f64,
}

fn sub_matrix(
    values: &[Vec<f64>],
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
) -> Vec<Vec<f64>> {
    (row_start..row_end)
        .map(|row| (col_start..col_end).map(|col| values[row][col]).collect())
        .collect()
}

/// Computes every block in [`GroupExpectedInformationBlocks`], one group at a time (evaluated in
/// parallel, summed serially in group-label order for bitwise thread-count invariance, mirroring
/// `mantra_information::group_population_closure::population_group_laplace_nll_closure`). `step`
/// is the finite-difference step the residual-error block's derivative uses.
#[allow(clippy::needless_range_loop)]
pub fn group_expected_information_blocks_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupExpectedInformationBlocks> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_expected_information_blocks_cached_in_region(model, population, policy, step)
    })?
}

/// [`group_expected_information_blocks_cached`], inside the region it opened.
#[allow(clippy::needless_range_loop)]
fn group_expected_information_blocks_cached_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupExpectedInformationBlocks> {
    require_group_hub_scope(model, "group_expected_information_blocks_cached")?;
    let r = model.group_dimension();

    model.reject_structured_omega("group_information")?;
    let free_q = model.omega_free_dimension();
    let m_omega = model.omega_coordinate_dimension();
    let m_sigma_group = model.group_coordinate_dimension(0);
    // The free residual coordinates (issue #325): a held scale is no coordinate of the information.
    let residual_coordinates = model.free_residual_log_coordinates();
    // Built once for the evaluation, on first use, not once per subject.
    let perturbed = crate::perturbed_plans::PerturbedPlans::new(
        step,
        || Ok(residual_coordinates.clone()),
        |at| model.with_free_residual_log_coordinates(at),
    );
    let residual_dim = residual_coordinates.len();
    let dimension = m_omega + m_sigma_group + residual_dim;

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

    let sigma_group_derivatives_natural = crate::group_log_cholesky_natural_derivatives(model, 0)?;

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

    let p = model.fixed_parameter_ids.len();
    let auxiliaries =
        crate::effect_relation_auxiliary_positions(model, &(0..p).collect::<Vec<_>>());
    let ordered: Vec<(&String, &Vec<SubjectId>)> = groups.iter().collect();
    let contributions: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>, f64)> = mantra_exec::try_map(
        mantra_exec::Axis::Group,
        &ordered,
        |(_label, subject_ids)| -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, f64)> {
            let members: Vec<&SubjectEvents> = subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let mode = mantra_engine::group_execution::group_joint_mode_search(
                model,
                &members,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )?
            .mode;
            let linearization = group_linearization_at_conditional_mode(
                model,
                &members,
                &mode,
                policy.generic_ode_solver,
            )?;
            let n = linearization.included_predictions.len();
            let mut derivatives = Vec::with_capacity(dimension);
            for domega in &omega_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        if linearization.member_of_row[row] != linearization.member_of_row[col] {
                            continue;
                        }
                        let base = r + linearization.member_of_row[row] * model.eta_dimension();
                        let mut value = 0.0;
                        for k in 0..model.eta_dimension() {
                            for l in 0..model.eta_dimension() {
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
            for dsigma in &sigma_group_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        let mut value = 0.0;
                        for k in 0..r {
                            for l in 0..r {
                                value += linearization.latent_jacobian[row][k]
                                    * dsigma[k][l]
                                    * linearization.latent_jacobian[col][l];
                            }
                        }
                        derivative[row][col] = value;
                    }
                }
                derivatives.push(derivative);
            }
            derivatives.extend(crate::perturbed_plans::reciprocal_weight_derivatives(
                &perturbed,
                step,
                residual_dim,
                n,
                |plan, row| {
                    // Issue #81 axis 3 phase 9c: resolved at this record's own member eta and the
                    // group's shared kappa, mirroring the covariance diagonal's identical fix above.
                    let member_base = r + linearization.member_of_row[row] * model.eta_dimension();
                    let member_eta = &mode[member_base..member_base + model.eta_dimension()];
                    fisher_weight(
                        plan.resolved_endpoint_residual(
                            linearization.included_endpoints[row],
                            member_eta,
                            &mode[..r],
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
    for (group_values, group_fixed, damping) in &contributions {
        add_matrix(&mut values, group_values);
        add_matrix(&mut fixed_linearized_marginal, group_fixed);
        regularization = regularization.max(*damping);
    }

    let sigma_group_start = m_omega;
    let residual_start = m_omega + m_sigma_group;
    let fixed = group_fixed_information_at_zero(model, population, policy)?;
    let omega = sub_matrix(&values, 0, m_omega, 0, m_omega);
    let sigma_group = sub_matrix(
        &values,
        sigma_group_start,
        residual_start,
        sigma_group_start,
        residual_start,
    );
    let residual = sub_matrix(
        &values,
        residual_start,
        dimension,
        residual_start,
        dimension,
    );
    let omega_sigma_group_cross =
        sub_matrix(&values, 0, m_omega, sigma_group_start, residual_start);
    let omega_residual_cross = sub_matrix(&values, 0, m_omega, residual_start, dimension);
    let sigma_group_residual_cross = sub_matrix(
        &values,
        sigma_group_start,
        residual_start,
        residual_start,
        dimension,
    );

    Ok(GroupExpectedInformationBlocks {
        fixed,
        fixed_linearized_marginal,
        omega,
        sigma_group,
        residual,
        omega_sigma_group_cross,
        omega_residual_cross,
        sigma_group_residual_cross,
        regularization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        expected_fim_eta_zero, expected_information_fixed_linearized_marginal,
        expected_information_omega_log_cholesky_cached,
    };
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
    use mantra_types::SubjectId as TypesSubjectId;

    /// One fixed effect, one eta, one group tier, additive-normal residual — the smallest model
    /// with every group-hub population block (fixed, Omega, Sigma_group, residual) live. Mirrors
    /// `mantra_information::group_population_closure::tests::group_model`.
    fn group_model(sigma_group_variance: f64) -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: ModelSemanticId("group-information-test".into()),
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

    /// The eta-only sibling of `group_model` (no group-level random-effect block at all,
    /// `CL_i = CL * exp(ETA_CL)`), same `CL`/`V`/`Omega`/`sigma` — the independent oracle
    /// `fixed_omega_blocks_match_the_eta_only_oracle_when_sigma_group_variance_is_negligible`
    /// evaluates on the same (group-simulated) population.
    fn eta_only_model() -> ExecutableModelPlan {
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: ModelSemanticId("group-information-eta-only-oracle".into()),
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

    fn subject(id: &str, site: &str, dv: [f64; 2]) -> SubjectEvents {
        let covariate = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: TypesSubjectId(id.into()),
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
            subject: TypesSubjectId(id.into()),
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
            subject: TypesSubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        SubjectEvents {
            subject: TypesSubjectId(id.into()),
            events: vec![
                covariate,
                dose,
                observation_at(1.0, 2, dv[0]),
                observation_at(4.0, 3, dv[1]),
            ],
        }
    }

    /// `n_groups` groups of two subjects each, deterministic (no RNG) DV values slightly jittered
    /// by group/subject index so no two subjects are numerically identical.
    fn fixture(
        sigma_group_variance: f64,
        n_groups: usize,
    ) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = group_model(sigma_group_variance);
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

    /// [`group_model`] with `SIGMA` bound to `effect` (issue #81 axis 3 phase 9c): `"ETA_CL"`
    /// gives a `Subject`-level binding, `"KAPPA_SITE"` a `Group`-level one.
    fn group_model_with_residual_binding(
        sigma_group_variance: f64,
        effect: &str,
    ) -> ExecutableModelPlan {
        let mut model = group_model(sigma_group_variance).model.clone();
        model
            .residual_effects
            .push(mantra_model::ResidualEffectBinding {
                id: ModelSemanticId("ROG_SIGMA".into()),
                scale: ModelSemanticId("SIGMA".into()),
                effect: ModelSemanticId(effect.into()),
            });
        model.compile().unwrap()
    }

    /// Issue #81 axis 3 phase 9c: `group_linearization_at_conditional_mode`'s returned covariance
    /// diagonal must equal `resolved_endpoint_residual` applied at that record's own member's eta
    /// and the group's shared kappa — not the unbound base residual scale. Uses a real,
    /// multi-member group (mode search finds a genuinely nonzero conditional mode), not a
    /// hand-supplied point.
    #[test]
    fn group_linearization_resolves_a_group_level_residual_effect_binding() {
        let model = group_model_with_residual_binding(0.04, "KAPPA_SITE");
        assert_eq!(
            model.residual_effect_bindings[0].level,
            mantra_model::ResidualEffectLevel::Group(0)
        );
        let (_, population) = fixture(0.04, 1);
        let members: Vec<&SubjectEvents> = population.subjects.iter().collect();
        assert_eq!(members.len(), 2, "need a genuinely multi-member group");
        let policy = policy();
        let mode = mantra_engine::group_execution::group_joint_mode_search(
            &model,
            &members,
            policy.eta_tolerance,
            policy.eta_max_iterations,
            policy.generic_ode_solver,
            None,
        )
        .unwrap()
        .mode;
        let linearization = group_linearization_at_conditional_mode(
            &model,
            &members,
            &mode,
            policy.generic_ode_solver,
        )
        .unwrap();

        let r = model.group_dimension();
        let q = model.eta_dimension();
        let group = &mode[..r];
        for row in 0..linearization.included_predictions.len() {
            let member_base = r + linearization.member_of_row[row] * q;
            let member_eta = &mode[member_base..member_base + q];
            let expected = model
                .resolved_endpoint_residual(
                    linearization.included_endpoints[row],
                    member_eta,
                    group,
                )
                .unwrap();
            let expected_r = 1.0
                / fisher_weight(
                    &expected,
                    linearization.included_predictions[row],
                    &linearization.included_records[row],
                )
                .unwrap();
            // Isolate the residual contribution: re-derive the Omega/Sigma_group structural
            // sandwich directly from the same jacobian the linearization used.
            let mut structural_only = 0.0;
            for k in 0..r {
                for l in 0..r {
                    structural_only += linearization.latent_jacobian[row][k]
                        * model.group_chain[0].sigma_group[k][l]
                        * linearization.latent_jacobian[row][l];
                }
            }
            for k in 0..q {
                for l in 0..q {
                    structural_only += linearization.latent_jacobian[row][member_base + k]
                        * model.omega[k][l]
                        * linearization.latent_jacobian[row][member_base + l];
                }
            }
            assert!(
                (linearization.covariance[row][row] - (structural_only + expected_r)).abs() < 1e-9,
                "row {row}: covariance diagonal {} should equal the structural term \
{structural_only} plus the *resolved* residual variance {expected_r}",
                linearization.covariance[row][row]
            );
        }
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-10,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    /// As `sigma_group_variance` shrinks toward zero, the group-hub expected-information blocks
    /// should converge to what the eta-only path computes on the same cohort simulated from a
    /// group-free model with the same CL/V/Omega/sigma — the oracle-convergence check mirroring
    /// `occasion_information::tests::fixed_omega_residual_blocks_match_the_eta_only_oracle_when_pi_variance_is_negligible`.
    #[test]
    fn fixed_omega_blocks_match_the_eta_only_oracle_when_sigma_group_variance_is_negligible() {
        let (model, population) = fixture(1e-9, 3);
        let policy = policy();
        let blocks =
            group_expected_information_blocks_cached(&model, &population, &policy, 1e-4).unwrap();

        let oracle = eta_only_model();
        let eta_only_fixed =
            expected_fim_eta_zero(&oracle, &population, 1e-4, policy.generic_ode_solver).unwrap();
        for (row_a, row_b) in blocks.fixed.iter().zip(eta_only_fixed.values.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 1e-3 * b.abs().max(1.0),
                    "fixed block: {a} vs eta-only {b}"
                );
            }
        }

        let eta_only_omega = expected_information_omega_log_cholesky_cached(
            &oracle,
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        for (row_a, row_b) in blocks.omega.iter().zip(eta_only_omega.values.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 5e-2 * b.abs().max(1.0),
                    "omega block: {a} vs eta-only {b}"
                );
            }
        }

        // Issue #330: the linearized marginal fixed block reaches the single-level one, built by
        // its own subject loop over its own linearization.
        let eta_only_marginal =
            expected_information_fixed_linearized_marginal(&oracle, &population, &policy, None)
                .unwrap();
        for (row_a, row_b) in blocks
            .fixed_linearized_marginal
            .iter()
            .zip(eta_only_marginal.iter())
        {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 1e-2 * b.abs().max(1.0),
                    "linearized marginal fixed block: {a} vs eta-only {b}"
                );
            }
        }
    }

    /// Issue #330: the fixed-effect block the uncertainty report reads carries the random effects'
    /// variance. `CL_i = CL exp(ETA_CL + KAPPA_SITE)`, so on `CL`'s log chart the mean Jacobian is
    /// the effects' own column in every record: per group, with `A` the members' columns
    /// (disjoint rows) and `a = A 1`, `V >= A (sigma_g 1 1^T + omega I) A^T`, so
    /// `a^T V^-1 a <= 1^T C^-1 1 = 1 / (sigma_g + omega / m)`. That bound reads no MANTRA code.
    /// The `latent = 0` block `J^T R^-1 J` the report used to read is above it on the same cohort.
    #[test]
    fn the_linearized_marginal_fixed_block_is_bounded_by_the_random_effects_variance() {
        let sigma_group = 0.04;
        let omega = 0.09;
        let groups = 4;
        let (model, population) = fixture(sigma_group, groups);
        let blocks =
            group_expected_information_blocks_cached(&model, &population, &policy(), 1e-4).unwrap();
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let bound = groups as f64 / (sigma_group + omega / 2.0);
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

    /// More subjects per group increases Sigma_group information — the monotonicity check
    /// mirroring `occasion_information::tests::pi_information_scales_with_occasion_count`.
    #[test]
    fn sigma_group_information_scales_with_group_size() {
        let policy = policy();
        let small_model = group_model(0.04);
        let mut small_subjects = Vec::new();
        let mut large_subjects = Vec::new();
        for s in 0..2 {
            small_subjects.push(subject(&format!("a{s}"), "A", [2.4 + 0.02 * s as f64, 0.9]));
        }
        for s in 0..6 {
            large_subjects.push(subject(&format!("a{s}"), "A", [2.4 + 0.02 * s as f64, 0.9]));
        }
        let small_population = SegmentedPopulation {
            total_records: small_subjects.iter().map(|s| s.events.len()).sum(),
            subjects: small_subjects,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical {
                        levels: vec!["A".into()],
                    },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        };
        let large_population = SegmentedPopulation {
            total_records: large_subjects.iter().map(|s| s.events.len()).sum(),
            subjects: large_subjects,
            declarations: small_population.declarations.clone(),
        };
        let small_blocks = group_expected_information_blocks_cached(
            &small_model,
            &small_population,
            &policy,
            1e-4,
        )
        .unwrap();
        let large_blocks = group_expected_information_blocks_cached(
            &small_model,
            &large_population,
            &policy,
            1e-4,
        )
        .unwrap();
        assert!(
            large_blocks.sigma_group[0][0] > small_blocks.sigma_group[0][0],
            "6-subject group ({}) should carry more Sigma_group information than a 2-subject \
             group ({})",
            large_blocks.sigma_group[0][0],
            small_blocks.sigma_group[0][0]
        );
    }

    /// Reports (does not assert a sign for) the Omega x Sigma_group cross-information magnitude
    /// relative to `sqrt(omega * sigma_group)`, mirroring
    /// `occasion_information::tests::omega_pi_cross_information_relative_magnitude`.
    #[test]
    fn omega_sigma_group_cross_information_relative_magnitude() {
        let (model, population) = fixture(0.04, 4);
        let policy = policy();
        let blocks =
            group_expected_information_blocks_cached(&model, &population, &policy, 1e-4).unwrap();
        let scale = (blocks.omega[0][0] * blocks.sigma_group[0][0]).sqrt();
        let relative = blocks.omega_sigma_group_cross[0][0] / scale;
        assert!(
            relative.is_finite(),
            "cross term / scale should be finite: {relative}"
        );
        assert_eq!(
            blocks.omega_sigma_group_cross[0][0], blocks.omega_sigma_group_cross[0][0],
            "sanity: matrix entry is not NaN"
        );
        println!(
            "omega x sigma_group cross-information relative magnitude: {:.4}",
            relative
        );
    }

    /// Issue #81 axis 1 item B (mirroring
    /// `crate::tests::conditional_gauss_newton_differs_from_eta_zero_for_informative_data`): once
    /// data pulls a group's own joint `[kappa_g; eta_1..eta_m]` mode away from zero, the
    /// conditional-mode fixed block must diverge from the `latent = 0` block, and stay symmetric.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_at_conditional_modes_differs_from_at_zero_for_informative_data() {
        let (model, population) = fixture(0.04, 4);
        let policy = policy();
        let at_zero =
            group_fixed_information_at_zero(&model, &population, &RuntimePolicy::default())
                .unwrap();
        let at_modes =
            group_fixed_information_at_conditional_modes(&model, &population, &policy, None)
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
             once data pulls a group's own joint mode away from zero"
        );
    }

    /// Issue #81 axis 1 item C, phase C-xiv: the decomposition-capturing siblings must produce
    /// exactly the same total the pre-existing functions do, and the per-subject contributions
    /// (each member's own, even for the conditional-modes case where the evaluation point came
    /// from a cross-subject joint mode search) must sum back to that total.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_decomposition_totals_match_the_existing_functions_bitwise() {
        let (model, population) = fixture(0.04, 4);
        let policy = policy();

        let at_zero =
            group_fixed_information_at_zero(&model, &population, &RuntimePolicy::default())
                .unwrap();
        let (at_zero_decomposed, subjects, records) =
            group_fixed_information_at_zero_decomposition(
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
            group_fixed_information_at_conditional_modes(&model, &population, &policy, None)
                .unwrap();
        let (at_modes_decomposed, subjects_modes, records_modes) =
            group_fixed_information_at_conditional_modes_decomposition(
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
        let mut summed_modes = vec![vec![0.0; p]; p];
        for subject in &subjects_modes {
            for i in 0..p {
                for j in 0..p {
                    summed_modes[i][j] += subject.values[i][j];
                }
            }
        }
        assert_eq!(summed_modes, at_modes);
    }
}
