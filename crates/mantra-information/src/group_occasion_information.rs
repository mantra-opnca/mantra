//! Expected-information blocks for the group + occasion/period combination (issue #81 axis 1
//! item C, phase C-x): the group-hub sibling of [`crate::group_information`]
//! (`Sigma_group`, cross-subject) crossed with [`crate::occasion_information`] (`Omega`/`Pi`/
//! `Rho`, within-subject), rather than an extension of either alone. A group's own members are
//! themselves occasion/period-block subjects, so this module reuses
//! `mantra_engine::group_occasion_execution`'s varying-leaf-width joint mode search (`ArrowSchur::
//! contiguous`, one leaf per member at that member's own `q + r*K_i + s*M_i` width) as its
//! linearization point, mirroring how [`crate::group_occasion_population_closure`] reuses the same
//! machinery for the exact population-objective gradient/Hessian.
//!
//! **`Sigma_latent` for one group**: `blockdiag(Sigma_group (t x t), latent_1, ..., latent_m)`,
//! each member's own `latent_i = blockdiag(Omega, Pi, Pi, ..., Pi, Rho, ..., Rho)` (`K_i` copies of
//! `Pi`, `M_i` copies of `Rho`) — the *outer* hub is shared across the whole group exactly as in
//! `group_information.rs`; each member's own `Omega`/`Pi`/`Rho` sandwich is private to that member,
//! exactly as in `occasion_information.rs`. Concretely: the `Omega`/`Pi`/`Rho` derivative sandwich
//! is only ever formed between two records of the *same* member (gated on `member_of_row`, mirroring
//! `group_information.rs`'s own gating for `Omega`); the `Sigma_group` sandwich is formed over every
//! pair of records in the group regardless of member, using the shared `kappa_g` columns.
//!
//! **Cross-information** among all five components (`Omega`, `Pi`, `Rho`, `Sigma_group`, residual)
//! is not presumed zero, for the same reason neither `occasion_information.rs`'s `Omega`x`Pi`x`Rho`
//! cross terms nor `group_information.rs`'s `Omega`x`Sigma_group` cross term are: every one of them
//! enters `V` additively through the same kind of quadratic-form sandwich, and `V^-1` is dense even
//! where a single derivative block is block-diagonal by member. [`group_occasion_expected_information_blocks_cached`]
//! computes every pairwise cross block in the same pass as the diagonal blocks, extending
//! `occasion_information.rs`'s existing 4-component (`Omega`/`Pi`/`Rho`/residual), 6-cross-term
//! sandwich to 5 components and 10 cross terms — the same mechanical pattern applied once more, not
//! a new kind of math.
//!
//! **The fixed block's evaluation point** mirrors `group_information.rs`/`occasion_information.rs`:
//! a population-typical point (every `eta`/`kappa_occasion`/`kappa_period`/`kappa_group` at `0`),
//! independent of group membership, so [`group_occasion_fixed_information_at_zero`] needs no
//! membership resolution — a plain per-subject loop.
//!
//! **Group+occasion+period triple, exercised for real** (issue #81 axis 1 item C, phase C-xiv):
//! `crates/mantra-fit/tests/support/group_occasion_hub_recovery.rs`'s
//! `exact_group_occasion_period_reference` builds a genuine three-tier exact-linear scenario
//! (`Occasion` nested `Period` nested under `Group`) and cross-checks the production
//! `population_group_occasion_laplace_nll_closure` against an independent exact Gaussian marginal
//! — the `Rho` sandwich's member-offset indexing (the one genuinely new piece of code the Rho
//! branch adds) is no longer reasoned from isolated pieces alone, it is validated directly at
//! declared variance components (`crates/mantra-fit/tests/group_occasion_recovery.rs`'s
//! `joint_laplace_matches_the_exact_gaussian_marginal_on_a_model_linear_in_eta_kappa_occasion_kappa_period_and_kappa_group`).
//!
//! **Scope.** One tree of group tiers of any depth (issue #512,
//! `mantra_engine::group_membership::require_connected_group_tree`), and an occasion-level block
//! required (the inverse of `group_information.rs`'s own scope, which rejects one). This module
//! does *not* call the blanket `mantra_engine::reject_group_level_random_effects` or
//! `reject_occasion_level_random_effects` — that would reject the very capability being added here.

use mantra_manifolds::CovarianceChart;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::{
    group_chain_units, require_connected_group_tree, resolve_group_membership, UnitHub,
};
use mantra_engine::group_occasion_execution::{
    group_occasion_joint_mode_search, GroupOccasionModeCache, MemberSchedule,
};
use mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_joint_sensitivities_and_group;
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::PredictionRecordState;
use mantra_model::{ExecutableModelPlan, RecordData, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};
use serde::{Deserialize, Serialize};

use crate::{
    add_matrix, fisher_weight, variance_component_and_mean_information_contribution, zero_matrix,
};

fn require_group_occasion_hub_scope(model: &ExecutableModelPlan, entry_point: &str) -> Result<()> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(format!(
            "{entry_point} needs a group-level random-effect block; use \
             occasion_expected_information_blocks_cached for an occasion-only plan"
        )));
    }
    require_connected_group_tree(model, entry_point)?;
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(format!(
            "{entry_point} needs an occasion-level random-effect block; use \
             group_expected_information_blocks_cached for a group-only plan"
        )));
    }
    model.require_expected_information(entry_point)?;
    Ok(())
}

/// A member's own latent width `q + r*K_i + s*M_i` — restated from
/// `mantra_engine::group_occasion_execution`'s own private `member_latent_width` (and
/// `mantra_information::group_occasion_population_closure`'s own restatement of the same formula),
/// since neither is reachable from this crate module.
fn member_latent_width(model: &ExecutableModelPlan, schedule: &MemberSchedule) -> usize {
    let (occasion_schedule, period_schedule) = schedule;
    model.eta_dimension()
        + model.kappa_dimension() * occasion_schedule.group_count()
        + model.period_dimension()
            * period_schedule
                .as_ref()
                .map_or(0, SubjectPeriodSchedule::group_count)
}

/// One top-level unit's own linearization at its joint `[hub; latent_1; ...; latent_m]` conditional
/// mode, each member's own latent block at its own occasion/period-extended width — the
/// group+occasion/period analogue of `group_information::GroupLinearization`, widened by
/// `group_occasion_execution.rs`'s own varying-per-member leaf width.
struct GroupOccasionLinearization {
    included_predictions: Vec<f64>,
    included_endpoints: Vec<usize>,
    included_records: Vec<RecordData>,
    /// records x `(hub.dimension + sum(width_i))`, `[hub; latent_1; ...; latent_m]` order.
    latent_jacobian: Vec<Vec<f64>>,
    /// `records x p`: each included record's prediction derivative with respect to every fixed
    /// effect's chart coordinate (`fixed_parameter_ids` order) at the group's joint mode, the
    /// linearized law's mean Jacobian (issue #330).
    fixed_jacobian: Vec<Vec<f64>>,
    /// `V = J_group * Sigma_latent * J_group^T + R`.
    covariance: Vec<Vec<f64>>,
    /// Which member (0-indexed within the group) each included record belongs to.
    member_of_row: Vec<usize>,
    /// Each member's own offset within the members' block (i.e. *excluding* the leading
    /// hub's columns) and width, index-aligned with `member_of_row`'s values.
    member_offsets: Vec<usize>,
    /// Issue #81 axis 3 phase 10: each included record's own active occasion/period group, needed
    /// to resolve an `Occasion`/`Period`-level residual-effect binding at the right coordinate —
    /// mirrors `OccasionSubjectLinearization`'s identical phase 8d fields.
    included_occasion_groups: Vec<usize>,
    included_period_groups: Vec<Option<usize>>,
}

/// Resolves one included record's own endpoint residual (a Subject/Occasion/Period/Group-level
/// binding, or the plain declared scale when none is bound), at `mode`'s own segment for that
/// record's member — shared between [`group_occasion_linearization_at_conditional_mode`]'s own
/// covariance diagonal and [`group_occasion_expected_information_blocks_cached`]'s residual-log-
/// coordinate finite differences, so both read the identical resolution logic (issue #81 axis 3
/// phase 10). Takes raw member/endpoint/occasion/period arguments rather than a
/// [`GroupOccasionLinearization`] so the first call site can use it before that struct exists yet.
#[allow(clippy::too_many_arguments)]
fn resolved_group_occasion_residual<'m>(
    model: &'m ExecutableModelPlan,
    hub: &UnitHub,
    schedules: &[MemberSchedule],
    mode: &[f64],
    q: usize,
    r: usize,
    s: usize,
    member_index: usize,
    member_offset: usize,
    endpoint: usize,
    occasion_group: usize,
    period_group: Option<usize>,
) -> Result<std::borrow::Cow<'m, mantra_model::ResidualError>> {
    let base = hub.dimension + member_offset;
    let (occasion_schedule, period_schedule) = &schedules[member_index];
    let period_base_local = base + q + r * occasion_schedule.group_count();
    let period_group_count = period_schedule
        .as_ref()
        .map_or(0, SubjectPeriodSchedule::group_count);
    let member_end = period_base_local + s * period_group_count;
    model.resolved_endpoint_residual_occasion_aware(
        endpoint,
        &mode[base..base + q],
        &hub.effects_of(member_index, mode),
        &mode[base + q..period_base_local],
        occasion_group,
        &mode[period_base_local..member_end],
        period_group,
    )
}

#[allow(clippy::needless_range_loop)]
fn group_occasion_linearization_at_conditional_mode(
    model: &ExecutableModelPlan,
    hub: &UnitHub,
    members: &[&SubjectEvents],
    schedules: &[MemberSchedule],
    mode: &[f64],
    generic_ode_solver: mantra_model::GenericOdeSolverPolicy,
) -> Result<GroupOccasionLinearization> {
    let group_dim = hub.dimension;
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

    let mut included_predictions = Vec::new();
    let mut included_endpoints = Vec::new();
    let mut included_records = Vec::new();
    let mut included_occasion_groups = Vec::new();
    let mut included_period_groups = Vec::new();
    let mut member_of_row = Vec::new();
    let mut group_columns: Vec<Vec<f64>> = Vec::new();
    let mut latent_columns: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut fixed_jacobian: Vec<Vec<f64>> = Vec::new();

    for (member_index, subject) in members.iter().enumerate() {
        let width_i = widths[member_index];
        let leaf_offset = group_dim + offsets[member_index];
        let latent = &mode[leaf_offset..leaf_offset + width_i];
        let (occasion_schedule, period_schedule) = &schedules[member_index];
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
            model,
            subject,
            occasion_schedule,
            period_schedule.as_ref(),
            latent,
            &hub.effects_of(member_index, mode),
            generic_ode_solver,
        )?;
        // Issue #81 axis 3 phase 10: `record_group`/`record_period_group` are indexed by a
        // record's *position* in `subject.events`, not by its own `source_row` field value — see
        // the identical comment/fix in `occasion_information.rs`'s phase 8d linearization.
        let position_of_source_row: std::collections::HashMap<usize, usize> = subject
            .events
            .iter()
            .enumerate()
            .map(|(position, event)| (event.source_row, position))
            .collect();
        for sensitivity in &sensitivities {
            if !matches!(
                sensitivity.prediction.record_state,
                PredictionRecordState::Observed
                    | PredictionRecordState::Censored
                    | PredictionRecordState::Aggregate
            ) {
                continue;
            }
            let position = position_of_source_row[&sensitivity.prediction.source_row];
            included_predictions.push(sensitivity.prediction.prediction);
            included_endpoints.push(sensitivity.prediction.endpoint);
            included_records.push(sensitivity.prediction.record_data());
            included_occasion_groups.push(occasion_schedule.record_group[position]);
            included_period_groups.push(
                period_schedule
                    .as_ref()
                    .map(|ps| ps.record_period_group[position]),
            );
            member_of_row.push(member_index);
            group_columns.push(sensitivity.group_gradient.clone());
            fixed_jacobian.push(sensitivity.fixed_log_gradient.clone());
            latent_columns.push((member_index, sensitivity.latent_gradient.clone()));
        }
    }

    let n = included_predictions.len();
    let total_width = group_dim + acc;
    let mut latent_jacobian = vec![vec![0.0; total_width]; n];
    for row in 0..n {
        let (member_index, gradient) = &latent_columns[row];
        for (at, value) in hub.places(*member_index).iter().zip(&group_columns[row]) {
            latent_jacobian[row][*at] = *value;
        }
        let base = group_dim + offsets[*member_index];
        latent_jacobian[row][base..base + gradient.len()].copy_from_slice(gradient);
    }

    let occasion_pi = model.occasion_block.as_ref().map(|block| &block.pi);
    let period_rho = model.period_block.as_ref().map(|block| &block.rho);
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let mut covariance = vec![vec![0.0; n]; n];
    for row in 0..n {
        for col in 0..n {
            let mut value = 0.0;
            for &(offset, tier) in &hub.groups {
                let sigma = &model.group_chain[tier].sigma_group;
                for k in 0..sigma.len() {
                    for l in 0..sigma.len() {
                        value += latent_jacobian[row][offset + k]
                            * sigma[k][l]
                            * latent_jacobian[col][offset + l];
                    }
                }
            }
            if member_of_row[row] == member_of_row[col] {
                let member_index = member_of_row[row];
                let base = group_dim + offsets[member_index];
                for k in 0..q {
                    for l in 0..q {
                        value += latent_jacobian[row][base + k]
                            * model.omega[k][l]
                            * latent_jacobian[col][base + l];
                    }
                }
                if let Some(pi) = occasion_pi {
                    let (occasion_schedule, _) = &schedules[member_index];
                    for g in 0..occasion_schedule.group_count() {
                        let kbase = base + q + g * r;
                        for k in 0..r {
                            for l in 0..r {
                                value += latent_jacobian[row][kbase + k]
                                    * pi[k][l]
                                    * latent_jacobian[col][kbase + l];
                            }
                        }
                    }
                }
                if let Some(rho) = period_rho {
                    let (occasion_schedule, period_schedule) = &schedules[member_index];
                    let period_base_local = base + q + r * occasion_schedule.group_count();
                    let m = period_schedule
                        .as_ref()
                        .map_or(0, SubjectPeriodSchedule::group_count);
                    for g in 0..m {
                        let pbase = period_base_local + g * s;
                        for k in 0..s {
                            for l in 0..s {
                                value += latent_jacobian[row][pbase + k]
                                    * rho[k][l]
                                    * latent_jacobian[col][pbase + l];
                            }
                        }
                    }
                }
            }
            if row == col {
                // Issue #81 axis 3 phase 10: resolves a Subject-/Occasion-/Period-/Group-level
                // residual-effect binding at this record's own member/occasion/period/group point
                // (a no-op when no binding is declared) — mirrors `group_linearization_at_
                // conditional_mode`'s phase 9c fix and `occasion_linearization_from_sensitivities`'s
                // phase 8d fix, one axis further combined.
                let resolved = resolved_group_occasion_residual(
                    model,
                    hub,
                    schedules,
                    mode,
                    q,
                    r,
                    s,
                    member_of_row[row],
                    offsets[member_of_row[row]],
                    included_endpoints[row],
                    included_occasion_groups[row],
                    included_period_groups[row],
                )?;
                value += 1.0
                    / fisher_weight(&resolved, included_predictions[row], &included_records[row])?;
            }
            covariance[row][col] = value;
        }
    }

    Ok(GroupOccasionLinearization {
        included_predictions,
        included_endpoints,
        included_records,
        included_occasion_groups,
        included_period_groups,
        latent_jacobian,
        fixed_jacobian,
        covariance,
        member_of_row,
        member_offsets: offsets,
    })
}

/// The fixed-effect block at `latent = 0` (see the module doc): a population-typical point, needing
/// no group-membership resolution — a plain per-subject loop.
pub fn group_occasion_fixed_information_at_zero(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
) -> Result<Vec<Vec<f64>>> {
    Ok(group_occasion_fixed_information_at_zero_decomposition(
        model,
        population,
        policy,
        crate::RecordMatrices::Skip,
    )?
    .0)
}

/// [`group_occasion_fixed_information_at_zero`], additionally capturing per-subject/per-record
/// attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-facing
/// sibling `information_decomposition`'s `FixedEffectExpectedFimAtLatentZero` dispatch needs.
pub(crate) fn group_occasion_fixed_information_at_zero_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_occasion_hub_scope(model, "group_occasion_fixed_information_at_zero")?;
    let p = model.fixed_parameter_ids.len();
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();
    let group_dim = model.group_dimension();
    let zero_group = vec![0.0; group_dim];
    let mut values = zero_matrix(p);
    let mut subject_contributions = Vec::with_capacity(population.subjects.len());
    let mut record_contributions = Vec::with_capacity(population.total_records);
    for subject in &population.subjects {
        // Bind this subject's declared covariates, if the model reads any (a no-clone no-op
        // otherwise): the occasion/group-aware sensitivity pass does not (issue #61).
        let bound_plan = crate::subject_bound_plan(model, subject)?;
        let model = &*bound_plan;
        let (occasion_schedule, period_schedule) =
            build_subject_schedules_with_period(model, subject)?;
        let m = period_schedule
            .as_ref()
            .map_or(0, SubjectPeriodSchedule::group_count);
        let latent_zero = vec![0.0; q + r * occasion_schedule.group_count() + s * m];
        let sensitivities = simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
            model,
            subject,
            &occasion_schedule,
            period_schedule.as_ref(),
            &latent_zero,
            &zero_group,
            policy.generic_ode_solver,
        )?;
        let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
            .iter()
            .map(|s| (s.prediction.clone(), s.fixed_log_gradient.clone()))
            .collect();
        let (subject_values, sub_records) = crate::fixed_effect_subject_record_decomposition(
            model,
            subject,
            p,
            &predictions,
            "fixed-effect Gauss-Newton block at latent = 0 (every eta/kappa_occasion/\
             kappa_period/kappa_group at 0); sampling time retained, LLOQ ignored under \
             uncensored continuous-outcome design approximation",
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
/// latent_1..latent_m]` conditional mode, rather than the population-typical `latent = 0` point
/// [`group_occasion_fixed_information_at_zero`] uses — the group+occasion/period analogue of
/// `group_information::group_fixed_information_at_conditional_modes` (issues #190/#191).
///
/// Groups are evaluated in parallel and summed serially in group-label order for bitwise
/// thread-count invariance, mirroring [`group_occasion_expected_information_blocks_cached`]'s own
/// convention.
#[allow(clippy::needless_range_loop)]
pub fn group_occasion_fixed_information_at_conditional_modes(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&GroupOccasionModeCache>,
) -> Result<Vec<Vec<f64>>> {
    Ok(
        group_occasion_fixed_information_at_conditional_modes_decomposition(
            model,
            population,
            policy,
            cache,
            crate::RecordMatrices::Skip,
        )?
        .0,
    )
}

/// [`group_occasion_fixed_information_at_conditional_modes`], additionally capturing per-subject/
/// per-record attribution (issue #81 axis 1 item C, phase C-xiv) — the `InformationDecomposition`-
/// facing sibling `information_decomposition`'s `FixedEffectConditionalGaussNewtonLatentModes`
/// dispatch needs.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
pub(crate) fn group_occasion_fixed_information_at_conditional_modes_decomposition(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&GroupOccasionModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_occasion_fixed_information_at_conditional_modes_decomposition_in_region(
            model, population, policy, cache, records,
        )
    })?
}

/// [`group_occasion_fixed_information_at_conditional_modes_decomposition`], inside the region it opened.
#[allow(clippy::needless_range_loop, clippy::type_complexity)]
fn group_occasion_fixed_information_at_conditional_modes_decomposition_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    cache: Option<&GroupOccasionModeCache>,
    records: crate::RecordMatrices,
) -> Result<(
    Vec<Vec<f64>>,
    Vec<crate::SubjectInformationContribution>,
    Vec<crate::RecordInformationContribution>,
)> {
    require_group_occasion_hub_scope(
        model,
        "group_occasion_fixed_information_at_conditional_modes",
    )?;
    // Issue #81 axis 3 phase 10: `fixed_effect_subject_record_decomposition` (shared with the
    // occasion/group modules) reads the declared base residual scale — it has no per-record latent
    // context to resolve a binding against, unlike `group_occasion_linearization_at_conditional_
    // mode`'s phase 10 fix. Evaluated at each group's own nonzero conditional mode (unlike
    // `group_occasion_fixed_information_at_zero`, where a binding resolves to a no-op at
    // `latent = 0`), so a declared binding here would be silently scored against the wrong Fisher
    // weight. Reject explicitly, mirroring `group_fixed_information_at_conditional_modes`'s
    // identical phase 9c guard.
    if !model.residual_effect_bindings.is_empty() {
        return Err(MantraError::Unsupported(
            "group_occasion_fixed_information_at_conditional_modes does not take a \
residual-effect binding (issue #81 axis 3): at a nonzero mode the effect scales the record's \
variance, and this block weights each record at its prediction alone; use the default Auto/EtaZeroExpected \
fixed-effect metric instead"
                .into(),
        ));
    }
    let p = model.fixed_parameter_ids.len();

    let membership = resolve_group_membership(model, population)?;
    let mut ordered = group_chain_units(model, &membership);
    ordered.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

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
            let schedules: Vec<MemberSchedule> = members
                .iter()
                .map(|subject| build_subject_schedules_with_period(model, subject))
                .collect::<Result<Vec<_>>>()?;
            let hub = UnitHub::of_unit(model, unit, &membership, &members)?;
            let group_dim = hub.dimension;
            let mode = group_occasion_joint_mode_search(
                model,
                &hub,
                &members,
                &schedules,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                cache.and_then(|c| c.seed_for(&unit.root_label)),
            )?
            .mode;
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
            let mut member_results = Vec::with_capacity(members.len());
            for (member_index, subject) in members.iter().enumerate() {
                let width_i = widths[member_index];
                let leaf_offset = group_dim + offsets[member_index];
                let latent = &mode[leaf_offset..leaf_offset + width_i];
                let (occasion_schedule, period_schedule) = &schedules[member_index];
                let sensitivities =
                    simulate_subject_occasion_aware_with_joint_sensitivities_and_group(
                        model,
                        subject,
                        occasion_schedule,
                        period_schedule.as_ref(),
                        latent,
                        &hub.effects_of(member_index, &mode),
                        policy.generic_ode_solver,
                    )?;
                let predictions: Vec<(mantra_engine::Prediction, Vec<f64>)> = sensitivities
                    .iter()
                    .map(|s| (s.prediction.clone(), s.fixed_log_gradient.clone()))
                    .collect();
                let (subject_values, sub_records) =
                    crate::fixed_effect_subject_record_decomposition(
                        model,
                        subject,
                        p,
                        &predictions,
                        "fixed-effect Gauss-Newton block at this group's own joint [kappa_g; \
                         latent_1..latent_m] conditional mode; sampling time retained, LLOQ \
                         ignored under uncensored continuous-outcome design approximation",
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

/// Every expected-information block a group+occasion/period-aware uncertainty metric needs, plus
/// every pairwise cross block among the sandwich-derived ones (Omega, Pi, Rho, Sigma_group,
/// residual) — see the module doc for why cross terms among them are not presumed zero. Every
/// `rho*` field is an empty matrix (`m_rho == 0`) for a model with no period-level block —
/// additive and bit-for-bit-safe for a caller that ignores them, the same convention
/// `occasion_information::OccasionExpectedInformationBlocks` already uses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupOccasionExpectedInformationBlocks {
    /// The fixed-effect block at latent = 0, `J^T R^-1 J` conditional on the random effects: the
    /// fit's metric reads it.
    pub fixed: Vec<Vec<f64>>,
    /// The fixed-effect information of the linearized marginal law at each group's joint
    /// conditional mode (issue #330): `dmu^T V^-1 dmu` with the `V` every variance block here reads,
    /// through the same factor; the reduced (block-diagonal) Fisher information. An effect
    /// relation's auxiliary has a zero row. The uncertainty report reads it.
    #[serde(default)]
    pub fixed_linearized_marginal: Vec<Vec<f64>>,
    pub omega: Vec<Vec<f64>>,
    pub pi: Vec<Vec<f64>>,
    pub rho: Vec<Vec<f64>>,
    /// Every group tier's coordinates, in the plan's tier order, cross blocks between tiers
    /// included.
    pub sigma_group: Vec<Vec<f64>>,
    pub residual: Vec<Vec<f64>>,
    pub omega_pi_cross: Vec<Vec<f64>>,
    pub omega_rho_cross: Vec<Vec<f64>>,
    pub omega_sigma_group_cross: Vec<Vec<f64>>,
    pub omega_residual_cross: Vec<Vec<f64>>,
    pub pi_rho_cross: Vec<Vec<f64>>,
    pub pi_sigma_group_cross: Vec<Vec<f64>>,
    pub pi_residual_cross: Vec<Vec<f64>>,
    pub rho_sigma_group_cross: Vec<Vec<f64>>,
    pub rho_residual_cross: Vec<Vec<f64>>,
    pub sigma_group_residual_cross: Vec<Vec<f64>>,
    /// The largest Cholesky damping any group's linearized covariance needed (`0.0` when every
    /// group's `V` was exactly positive definite).
    pub regularization: f64,
}

/// Computes every block in [`GroupOccasionExpectedInformationBlocks`], one group at a time
/// (evaluated in parallel, summed serially in group-label order for bitwise thread-count
/// invariance, mirroring [`group_occasion_fixed_information_at_conditional_modes`] and
/// `crate::group_occasion_population_closure::population_group_occasion_laplace_nll_closure`).
/// `step` is the finite-difference step the residual-error block's derivative uses.
#[allow(clippy::needless_range_loop)]
pub fn group_occasion_expected_information_blocks_cached(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupOccasionExpectedInformationBlocks> {
    // One region for everything below, so a leaf axis mapped by a callee that takes no
    // policy runs on the requested threads and not on the ambient pool.
    mantra_engine::prepared::region(&population.subjects, policy.num_threads, || {
        group_occasion_expected_information_blocks_cached_in_region(model, population, policy, step)
    })?
}

/// [`group_occasion_expected_information_blocks_cached`], inside the region it opened.
#[allow(clippy::needless_range_loop)]
fn group_occasion_expected_information_blocks_cached_in_region(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    step: f64,
) -> Result<GroupOccasionExpectedInformationBlocks> {
    require_group_occasion_hub_scope(model, "group_occasion_expected_information_blocks_cached")?;
    let q = model.eta_dimension();
    let r = model.kappa_dimension();
    let s = model.period_dimension();

    model.reject_structured_omega("group_occasion_information")?;
    let free_q = model.omega_free_dimension();
    let m_omega = model.omega_coordinate_dimension();
    // The free coordinates (issue #325): a held parameter or Pi/Rho group is no coordinate of the
    // information, as a held Omega group is none; `r` and `s` stay the latent widths.
    let m_pi = model.pi_coordinate_dimension();
    let m_rho = model.rho_coordinate_dimension();
    // Every tier's coordinates, in the plan's tier order (issue #512).
    let m_sigma_group: usize = (0..model.group_chain.len())
        .map(|tier| model.group_coordinate_dimension(tier))
        .sum();
    let residual_coordinates = model.free_residual_log_coordinates();
    // Built once for the evaluation, on first use, not once per subject.
    let perturbed = crate::perturbed_plans::PerturbedPlans::new(
        step,
        || Ok(residual_coordinates.clone()),
        |at| model.with_free_residual_log_coordinates(at),
    );
    let residual_dim = residual_coordinates.len();
    let dimension = m_omega + m_pi + m_rho + m_sigma_group + residual_dim;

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

    model.occasion_block.as_ref().ok_or_else(|| {
        MantraError::Validation(
            "group_occasion_expected_information_blocks_cached needs an occasion-level \
             random-effect block"
                .into(),
        )
    })?;
    let free_r = model.pi_free_dimension();
    let mut pi_derivatives_natural = Vec::with_capacity(m_pi);
    if free_r > 0 {
        let pi_point = model.free_pi_chart_point()?;
        let (_, pi_natural_jacobian) = pi_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_pi {
            let mut derivative = vec![vec![0.0; free_r]; free_r];
            let mut row = 0;
            for i in 0..free_r {
                for j in 0..=i {
                    derivative[i][j] = pi_natural_jacobian[row][a];
                    derivative[j][i] = pi_natural_jacobian[row][a];
                    row += 1;
                }
            }
            pi_derivatives_natural.push(model.expand_pi_derivative_like(&derivative));
        }
    }

    // The Rho chart, an exact mirror of the Pi chart above one tier deeper. `m_rho == 0` (no
    // period block) leaves this empty, so every loop over it below is a no-op — see the module
    // doc's "known gap" note.
    let mut rho_derivatives_natural = Vec::with_capacity(m_rho);
    if model.period_block.is_some() && model.rho_free_dimension() > 0 {
        let rho_point = model.free_rho_chart_point()?;
        let free_s = model.rho_free_dimension();
        let (_, rho_natural_jacobian) =
            rho_point.natural_lower_triangle_and_coordinate_jacobian()?;
        for a in 0..m_rho {
            let mut derivative = vec![vec![0.0; free_s]; free_s];
            let mut row = 0;
            for i in 0..free_s {
                for j in 0..=i {
                    derivative[i][j] = rho_natural_jacobian[row][a];
                    derivative[j][i] = rho_natural_jacobian[row][a];
                    row += 1;
                }
            }
            rho_derivatives_natural.push(model.expand_rho_derivative_like(&derivative));
        }
    }

    let sigma_group_derivatives_natural = (0..model.group_chain.len())
        .map(|tier| {
            Ok(crate::group_log_cholesky_natural_derivatives(model, tier)?
                .into_iter()
                .map(move |derivative| (tier, derivative)))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

    let membership = resolve_group_membership(model, population)?;
    let mut ordered = group_chain_units(model, &membership);
    ordered.sort_by(|a, b| a.root_label.cmp(&b.root_label));
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();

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
            let schedules: Vec<MemberSchedule> = members
                .iter()
                .map(|subject| build_subject_schedules_with_period(model, subject))
                .collect::<Result<Vec<_>>>()?;
            let hub = UnitHub::of_unit(model, unit, &membership, &members)?;
            let group_dim = hub.dimension;
            let mode = group_occasion_joint_mode_search(
                model,
                &hub,
                &members,
                &schedules,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )?
            .mode;
            let linearization = group_occasion_linearization_at_conditional_mode(
                model,
                &hub,
                &members,
                &schedules,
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
                        let member_index = linearization.member_of_row[row];
                        let base = group_dim + linearization.member_offsets[member_index];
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
            for dpi in &pi_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        if linearization.member_of_row[row] != linearization.member_of_row[col] {
                            continue;
                        }
                        let member_index = linearization.member_of_row[row];
                        let base = group_dim + linearization.member_offsets[member_index];
                        let (occasion_schedule, _) = &schedules[member_index];
                        let mut value = 0.0;
                        for g in 0..occasion_schedule.group_count() {
                            let kbase = base + q + g * r;
                            for k in 0..r {
                                for l in 0..r {
                                    value += linearization.latent_jacobian[row][kbase + k]
                                        * dpi[k][l]
                                        * linearization.latent_jacobian[col][kbase + l];
                                }
                            }
                        }
                        derivative[row][col] = value;
                    }
                }
                derivatives.push(derivative);
            }
            for drho in &rho_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        if linearization.member_of_row[row] != linearization.member_of_row[col] {
                            continue;
                        }
                        let member_index = linearization.member_of_row[row];
                        let base = group_dim + linearization.member_offsets[member_index];
                        let (occasion_schedule, period_schedule) = &schedules[member_index];
                        let period_base_local = base + q + r * occasion_schedule.group_count();
                        let m = period_schedule
                            .as_ref()
                            .map_or(0, SubjectPeriodSchedule::group_count);
                        let mut value = 0.0;
                        for g in 0..m {
                            let pbase = period_base_local + g * s;
                            for k in 0..s {
                                for l in 0..s {
                                    value += linearization.latent_jacobian[row][pbase + k]
                                        * drho[k][l]
                                        * linearization.latent_jacobian[col][pbase + l];
                                }
                            }
                        }
                        derivative[row][col] = value;
                    }
                }
                derivatives.push(derivative);
            }
            for (tier, dsigma) in &sigma_group_derivatives_natural {
                let mut derivative = vec![vec![0.0; n]; n];
                for row in 0..n {
                    for col in 0..n {
                        let mut value = 0.0;
                        // Every group of the tier in this unit shares the tier's covariance.
                        for (offset, _) in hub.groups.iter().filter(|(_, at)| at == tier) {
                            for k in 0..dsigma.len() {
                                for l in 0..dsigma.len() {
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
            derivatives.extend(crate::perturbed_plans::reciprocal_weight_derivatives(
                &perturbed,
                step,
                residual_dim,
                n,
                |plan, row| {
                    // Issue #81 axis 3 phase 10: resolves the same binding as `group_occasion_
                    // linearization_at_conditional_mode`'s covariance diagonal, on each perturbed
                    // residual-log-coordinate plan in turn.
                    let member_index = linearization.member_of_row[row];
                    fisher_weight(
                        resolved_group_occasion_residual(
                            plan,
                            &hub,
                            &schedules,
                            &mode,
                            q,
                            r,
                            s,
                            member_index,
                            linearization.member_offsets[member_index],
                            linearization.included_endpoints[row],
                            linearization.included_occasion_groups[row],
                            linearization.included_period_groups[row],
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

    // `values`/`derivatives` layout is `[omega (m_omega); pi (m_pi); rho (m_rho); sigma_group
    // (m_sigma_group); residual (residual_dim)]` — the order the derivative loops above push in.
    let pi_start = m_omega;
    let rho_start = m_omega + m_pi;
    let sigma_group_start = rho_start + m_rho;
    let residual_start = sigma_group_start + m_sigma_group;
    let fixed = group_occasion_fixed_information_at_zero(model, population, policy)?;
    let omega = sub_matrix(&values, 0, m_omega, 0, m_omega);
    let pi = sub_matrix(&values, pi_start, rho_start, pi_start, rho_start);
    let rho = sub_matrix(
        &values,
        rho_start,
        sigma_group_start,
        rho_start,
        sigma_group_start,
    );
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
    let omega_pi_cross = sub_matrix(&values, 0, m_omega, pi_start, rho_start);
    let omega_rho_cross = sub_matrix(&values, 0, m_omega, rho_start, sigma_group_start);
    let omega_sigma_group_cross =
        sub_matrix(&values, 0, m_omega, sigma_group_start, residual_start);
    let omega_residual_cross = sub_matrix(&values, 0, m_omega, residual_start, dimension);
    let pi_rho_cross = sub_matrix(&values, pi_start, rho_start, rho_start, sigma_group_start);
    let pi_sigma_group_cross = sub_matrix(
        &values,
        pi_start,
        rho_start,
        sigma_group_start,
        residual_start,
    );
    let pi_residual_cross = sub_matrix(&values, pi_start, rho_start, residual_start, dimension);
    let rho_sigma_group_cross = sub_matrix(
        &values,
        rho_start,
        sigma_group_start,
        sigma_group_start,
        residual_start,
    );
    let rho_residual_cross = sub_matrix(
        &values,
        rho_start,
        sigma_group_start,
        residual_start,
        dimension,
    );
    let sigma_group_residual_cross = sub_matrix(
        &values,
        sigma_group_start,
        residual_start,
        residual_start,
        dimension,
    );

    Ok(GroupOccasionExpectedInformationBlocks {
        fixed,
        fixed_linearized_marginal,
        omega,
        pi,
        rho,
        sigma_group,
        residual,
        omega_pi_cross,
        omega_rho_cross,
        omega_sigma_group_cross,
        omega_residual_cross,
        pi_rho_cross,
        pi_sigma_group_cross,
        pi_residual_cross,
        rho_sigma_group_cross,
        rho_residual_cross,
        sigma_group_residual_cross,
        regularization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasion_expected_information_blocks_cached;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration, SeriesValue,
    };
    use mantra_model::load_model_package;
    use mantra_types::SemanticId;
    use mantra_types::SubjectId as TypesSubjectId;
    use serde_json::json;

    /// One subject-level eta, one occasion-level kappa (two occasions per subject, `trigger:
    /// dose` firing at every dose), one group-level kappa on a declared `SITE` covariate —
    /// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_SITE)`, additive-normal residual. The smallest
    /// model with every group+occasion population block (fixed, Omega, Pi, Sigma_group, residual)
    /// live and `K_i = 2` (exercising the "sum over this member's own occasion groups" loop, not
    /// just `K_i = 1`).
    fn group_occasion_plan(pi_variance: f64, sigma_group_variance: f64) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-information-test",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.2, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}},
                    {"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[sigma_group_variance]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_SITE"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// `group_occasion_plan`'s occasion-only sibling (no `IOG` block at all,
    /// `CL_i = CL * exp(ETA_CL + KAPPA_CL)`) — the independent oracle
    /// `fixed_omega_pi_blocks_converge_to_the_occasion_only_oracle_when_sigma_group_variance_is_negligible`
    /// evaluates on the same (group+occasion-simulated) population.
    fn occasion_only_plan(pi_variance: f64) -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-information-occasion-only-oracle",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.2, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[pi_variance]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "random_effect", "id": "ETA_CL"},
                            {"op": "random_effect", "id": "KAPPA_CL"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// One subject, `site`, two occasions of one dose + two observations each — `K_i = 2`.
    fn subject(id: &str, site: &str, dv: [f64; 4]) -> SubjectEvents {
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
                value: Some(SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let dose_at = |time: f64, row: usize| EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: TypesSubjectId(id.into()),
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
                dose_at(0.0, 1),
                observation_at(1.0, 2, dv[0]),
                observation_at(4.0, 3, dv[1]),
                dose_at(12.0, 4),
                observation_at(13.0, 5, dv[2]),
                observation_at(16.0, 6, dv[3]),
            ],
        }
    }

    /// `n_groups` groups of two subjects each, deterministic (no RNG) DV values slightly jittered
    /// by group/subject index so no two subjects are numerically identical.
    fn fixture(
        pi_variance: f64,
        sigma_group_variance: f64,
        n_groups: usize,
    ) -> (ExecutableModelPlan, SegmentedPopulation) {
        let model = group_occasion_plan(pi_variance, sigma_group_variance);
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
                    [2.4 + jitter, 0.9 + jitter, 2.2 + jitter, 0.8 + jitter],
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

    /// Issue #330: the fixed-effect block the uncertainty report reads carries the random effects'
    /// variance. `CL_i = CL exp(ETA_CL + KAPPA_CL + KAPPA_SITE)`, so on `CL`'s log chart the mean
    /// Jacobian `a` of a group is the site effect's own column, and `V >= a sigma_g a^T` gives
    /// `a^T V^-1 a <= 1 / sigma_g` per group; the bound reads no MANTRA code. The `latent = 0`
    /// block `J^T R^-1 J` the report used to read is above it.
    #[test]
    fn the_linearized_marginal_fixed_block_is_bounded_by_the_group_variance() {
        let sigma_group = 0.04;
        let groups = 3;
        let (model, population) = fixture(0.04, sigma_group, groups);
        let blocks =
            group_occasion_expected_information_blocks_cached(&model, &population, &policy(), 1e-4)
                .unwrap();
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let bound = groups as f64 / sigma_group;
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

    /// Block dimensions match each component's own coordinate dimension, and every `rho*` field
    /// is empty (`m_rho == 0`) for a model with no period-level block — the "always present,
    /// possibly zero-width" convention this module inherits from `occasion_information.rs`.
    #[test]
    fn block_dimensions_match_theta_and_rho_is_empty_with_no_period_block() {
        let (model, population) = fixture(0.04, 0.04, 3);
        let policy = policy();
        let blocks =
            group_occasion_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();
        let m_omega = model.omega_coordinate_dimension();
        assert_eq!(blocks.fixed.len(), model.fixed_parameter_ids.len());
        assert_eq!(blocks.omega.len(), m_omega);
        assert_eq!(blocks.pi.len(), 1);
        assert_eq!(blocks.rho.len(), 0);
        assert_eq!(blocks.sigma_group.len(), 1);
        assert_eq!(
            blocks.residual.len(),
            model.residual_log_coordinates().len()
        );
        assert_eq!(blocks.omega_rho_cross.len(), m_omega);
        assert_eq!(blocks.omega_rho_cross[0].len(), 0);
        assert_eq!(blocks.pi_rho_cross.len(), 1);
        assert_eq!(blocks.pi_rho_cross[0].len(), 0);
        assert_eq!(blocks.rho_sigma_group_cross.len(), 0);
        assert_eq!(blocks.rho_residual_cross.len(), 0);
        assert!(blocks.omega[0][0].is_finite() && blocks.omega[0][0] > 0.0);
        assert!(blocks.pi[0][0].is_finite() && blocks.pi[0][0] > 0.0);
        assert!(blocks.sigma_group[0][0].is_finite() && blocks.sigma_group[0][0] > 0.0);
    }

    /// Independent-oracle check: as `Sigma_group`'s true variance shrinks toward zero, the
    /// group+occasion fixed/Omega/Pi blocks must converge to what the already-validated
    /// occasion-only path (`occasion_expected_information_blocks_cached`) computes on the same
    /// cohort — catches an implementation that leaks `Sigma_group`'s own sandwich term into a
    /// block that should not depend on it, the group+occasion analogue of
    /// `group_information::tests::fixed_omega_blocks_match_the_eta_only_oracle_when_sigma_group_variance_is_negligible`.
    #[test]
    fn fixed_omega_pi_blocks_converge_to_the_occasion_only_oracle_when_sigma_group_variance_is_negligible(
    ) {
        let (model, population) = fixture(0.04, 1e-9, 3);
        let policy = policy();
        let blocks =
            group_occasion_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();

        let oracle = occasion_only_plan(0.04);
        let oracle_blocks =
            occasion_expected_information_blocks_cached(&oracle, &population, &policy, 1e-4, None)
                .unwrap();

        for (row_a, row_b) in blocks.fixed.iter().zip(oracle_blocks.fixed.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 1e-3 * b.abs().max(1.0),
                    "fixed block: {a} vs occasion-only oracle {b}"
                );
            }
        }
        for (row_a, row_b) in blocks.omega.iter().zip(oracle_blocks.omega.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 5e-2 * b.abs().max(1.0),
                    "omega block: {a} vs occasion-only oracle {b}"
                );
            }
        }
        for (row_a, row_b) in blocks.pi.iter().zip(oracle_blocks.pi.iter()) {
            for (a, b) in row_a.iter().zip(row_b.iter()) {
                assert!(
                    (a - b).abs() < 5e-2 * b.abs().max(1.0),
                    "pi block: {a} vs occasion-only oracle {b}"
                );
            }
        }
    }

    /// More subjects per group increases Sigma_group information — the group+occasion analogue of
    /// `group_information::tests::sigma_group_information_scales_with_group_size`.
    #[test]
    fn sigma_group_information_scales_with_group_size() {
        let policy = policy();
        let small_model = group_occasion_plan(0.04, 0.04);
        let mut small_subjects = Vec::new();
        let mut large_subjects = Vec::new();
        for s in 0..2 {
            small_subjects.push(subject(
                &format!("a{s}"),
                "A",
                [2.4 + 0.02 * s as f64, 0.9, 2.2, 0.8],
            ));
        }
        for s in 0..6 {
            large_subjects.push(subject(
                &format!("a{s}"),
                "A",
                [2.4 + 0.02 * s as f64, 0.9, 2.2, 0.8],
            ));
        }
        let declarations = EventDeclarations {
            covariates: vec![CovariateDeclaration {
                id: "SITE".into(),
                value: DeclaredValueType::Categorical {
                    levels: vec!["A".into()],
                },
                missingness: MissingnessDeclaration::Forbidden,
            }],
            ..EventDeclarations::default()
        };
        let small_population = SegmentedPopulation {
            total_records: small_subjects.iter().map(|s| s.events.len()).sum(),
            subjects: small_subjects,
            declarations: declarations.clone(),
        };
        let large_population = SegmentedPopulation {
            total_records: large_subjects.iter().map(|s| s.events.len()).sum(),
            subjects: large_subjects,
            declarations,
        };
        let small_blocks = group_occasion_expected_information_blocks_cached(
            &small_model,
            &small_population,
            &policy,
            1e-4,
        )
        .unwrap();
        let large_blocks = group_occasion_expected_information_blocks_cached(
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

    /// Reports (does not assert a sign for) the Omega x Sigma_group and Pi x Sigma_group
    /// cross-information magnitudes, mirroring
    /// `group_information::tests::omega_sigma_group_cross_information_relative_magnitude`.
    #[test]
    fn omega_and_pi_sigma_group_cross_information_are_finite() {
        let (model, population) = fixture(0.04, 0.04, 4);
        let policy = policy();
        let blocks =
            group_occasion_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();
        let omega_scale = (blocks.omega[0][0] * blocks.sigma_group[0][0]).sqrt();
        let omega_relative = blocks.omega_sigma_group_cross[0][0] / omega_scale;
        assert!(
            omega_relative.is_finite(),
            "omega x sigma_group cross / scale should be finite: {omega_relative}"
        );
        let pi_scale = (blocks.pi[0][0] * blocks.sigma_group[0][0]).sqrt();
        let pi_relative = blocks.pi_sigma_group_cross[0][0] / pi_scale;
        assert!(
            pi_relative.is_finite(),
            "pi x sigma_group cross / scale should be finite: {pi_relative}"
        );
        println!(
            "omega x sigma_group relative magnitude: {omega_relative:.4}; pi x sigma_group \
             relative magnitude: {pi_relative:.4}"
        );
    }

    /// Issue #81 axis 1 item C (mirroring
    /// `group_information::tests::fixed_information_at_conditional_modes_differs_from_at_zero_for_informative_data`):
    /// once data pulls a group's own joint mode away from zero, the conditional-mode fixed block
    /// must diverge from the `latent = 0` block, and stay symmetric.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_at_conditional_modes_differs_from_at_zero_for_informative_data() {
        let (model, population) = fixture(0.04, 0.04, 4);
        let policy = policy();
        let at_zero = group_occasion_fixed_information_at_zero(
            &model,
            &population,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let at_modes = group_occasion_fixed_information_at_conditional_modes(
            &model,
            &population,
            &policy,
            None,
        )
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
    /// must sum back to that total.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn fixed_information_decomposition_totals_match_the_existing_functions_bitwise() {
        let (model, population) = fixture(0.04, 0.04, 4);
        let policy = policy();

        let at_zero = group_occasion_fixed_information_at_zero(
            &model,
            &population,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let (at_zero_decomposed, subjects, records) =
            group_occasion_fixed_information_at_zero_decomposition(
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

        let at_modes = group_occasion_fixed_information_at_conditional_modes(
            &model,
            &population,
            &policy,
            None,
        )
        .unwrap();
        let (at_modes_decomposed, subjects_modes, records_modes) =
            group_occasion_fixed_information_at_conditional_modes_decomposition(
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

    /// Issue #81 axis 3 phase 10: `group_occasion_linearization_at_conditional_mode`'s covariance
    /// diagonal resolves a `Subject`/`Occasion`/`Group`-level residual-effect binding, isolating
    /// the residual contribution by re-deriving the Omega/Pi/Sigma_group structural sandwich
    /// independently (from `latent_jacobian` directly, not by re-running the linearization) and
    /// checking what remains against `resolved_group_occasion_residual` — mirrors
    /// `group_information.rs`'s identical phase 9c isolation test one axis further combined.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn group_occasion_linearization_resolves_a_residual_effect_binding() {
        for effect in ["ETA_CL", "KAPPA_CL", "KAPPA_SITE"] {
            let (mut model, population) = fixture(0.04, 0.04, 1);
            model
                .model
                .residual_effects
                .push(mantra_model::ResidualEffectBinding {
                    id: SemanticId("ROG_SIGMA".into()),
                    scale: SemanticId("SIGMA_ADD".into()),
                    effect: SemanticId(effect.into()),
                });
            let model = model.model.compile().unwrap();
            let members: Vec<&SubjectEvents> = population.subjects.iter().collect();
            assert_eq!(members.len(), 2, "need a genuinely multi-member group");
            let schedules: Vec<MemberSchedule> = members
                .iter()
                .map(|subject| build_subject_schedules_with_period(&model, subject).unwrap())
                .collect();
            let policy = policy();
            let hub = UnitHub::single_tier(&model, members.len());
            let mode = group_occasion_joint_mode_search(
                &model,
                &hub,
                &members,
                &schedules,
                policy.eta_tolerance,
                policy.eta_max_iterations,
                policy.generic_ode_solver,
                None,
            )
            .unwrap()
            .mode;
            let linearization = group_occasion_linearization_at_conditional_mode(
                &model,
                &hub,
                &members,
                &schedules,
                &mode,
                policy.generic_ode_solver,
            )
            .unwrap();

            let group_dim = model.group_dimension();
            let q = model.eta_dimension();
            let r = model.kappa_dimension();
            let s = model.period_dimension();
            let occasion_pi = model.occasion_block.as_ref().map(|block| &block.pi);
            let period_rho = model.period_block.as_ref().map(|block| &block.rho);

            for row in 0..linearization.included_predictions.len() {
                let member_index = linearization.member_of_row[row];
                let base = group_dim + linearization.member_offsets[member_index];
                let mut structural_only = 0.0;
                for k in 0..group_dim {
                    for l in 0..group_dim {
                        structural_only += linearization.latent_jacobian[row][k]
                            * model.group_chain[0].sigma_group[k][l]
                            * linearization.latent_jacobian[row][l];
                    }
                }
                for k in 0..q {
                    for l in 0..q {
                        structural_only += linearization.latent_jacobian[row][base + k]
                            * model.omega[k][l]
                            * linearization.latent_jacobian[row][base + l];
                    }
                }
                if let Some(pi) = occasion_pi {
                    let (occasion_schedule, _) = &schedules[member_index];
                    for g in 0..occasion_schedule.group_count() {
                        let kbase = base + q + g * r;
                        for k in 0..r {
                            for l in 0..r {
                                structural_only += linearization.latent_jacobian[row][kbase + k]
                                    * pi[k][l]
                                    * linearization.latent_jacobian[row][kbase + l];
                            }
                        }
                    }
                }
                if let Some(rho) = period_rho {
                    let (occasion_schedule, period_schedule) = &schedules[member_index];
                    let period_base_local = base + q + r * occasion_schedule.group_count();
                    let m = period_schedule
                        .as_ref()
                        .map_or(0, SubjectPeriodSchedule::group_count);
                    for g in 0..m {
                        let pbase = period_base_local + g * s;
                        for k in 0..s {
                            for l in 0..s {
                                structural_only += linearization.latent_jacobian[row][pbase + k]
                                    * rho[k][l]
                                    * linearization.latent_jacobian[row][pbase + l];
                            }
                        }
                    }
                }
                let expected = resolved_group_occasion_residual(
                    &model,
                    &hub,
                    &schedules,
                    &mode,
                    q,
                    r,
                    s,
                    member_index,
                    linearization.member_offsets[member_index],
                    linearization.included_endpoints[row],
                    linearization.included_occasion_groups[row],
                    linearization.included_period_groups[row],
                )
                .unwrap();
                let expected_r = 1.0
                    / fisher_weight(
                        &expected,
                        linearization.included_predictions[row],
                        &linearization.included_records[row],
                    )
                    .unwrap();
                let observed = linearization.covariance[row][row] - structural_only;
                assert!(
                    (observed - expected_r).abs() < 1e-9,
                    "effect {effect}, row {row}: residual contribution {observed} != expected \
                     {expected_r}"
                );
            }
        }
    }

    /// `group_occasion_plan` with a period block under the occasion block: occasions every second
    /// dose, periods at every dose, so `subject`'s two doses make one occasion and two periods —
    /// `CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD [+ KAPPA_SITE])`. With `site_variance`
    /// `None` the group block is absent: the occasion/period-only oracle on the same data.
    fn period_plan(site_variance: Option<f64>) -> ExecutableModelPlan {
        let mut random_effects = vec![
            json!({"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]}),
            json!({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                   "level": {"occasion": {"trigger": {"kind": "dose", "every_nth": 2},
                             "sharing": {"mode": "independent"},
                             "before_first_boundary": "own_occasion"}}}),
            json!({"id": "IOP", "effects": ["KAPPA_PERIOD"], "covariance": [[0.05]],
                   "level": {"period": {"trigger": {"kind": "dose"},
                             "sharing": {"mode": "independent"},
                             "before_first_boundary": "own_occasion"}}}),
        ];
        let mut exponent = vec![
            json!({"op": "random_effect", "id": "ETA_CL"}),
            json!({"op": "random_effect", "id": "KAPPA_CL"}),
            json!({"op": "random_effect", "id": "KAPPA_PERIOD"}),
        ];
        if let Some(variance) = site_variance {
            random_effects.push(json!({"id": "IOG", "effects": ["KAPPA_SITE"],
                "covariance": [[variance]], "level": {"group": {"covariate": "SITE"}}}));
            exponent.push(json!({"op": "random_effect", "id": "KAPPA_SITE"}));
        }
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-period-information-test",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.2, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": random_effects,
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": exponent}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    /// The group+occasion+period blocks against the occasion/period-only oracle on the same data
    /// as the group variance vanishes: Omega, Pi, Rho and the residual block, and their crosses
    /// with Rho, converge to what `occasion_expected_information_blocks_cached` computes without
    /// the group block. Catches a period loop that reads a member's period effects at the wrong
    /// offset (after its occasion effects) or forgets them in the marginal covariance.
    #[test]
    fn period_blocks_converge_to_the_occasion_only_oracle_when_sigma_group_variance_is_negligible()
    {
        let (_, population) = fixture(0.04, 0.04, 3);
        let model = period_plan(Some(1e-9));
        let oracle = period_plan(None);
        assert!(model.period_block.is_some() && oracle.period_block.is_some());
        let policy = policy();
        let blocks =
            group_occasion_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
                .unwrap();
        let oracle_blocks =
            occasion_expected_information_blocks_cached(&oracle, &population, &policy, 1e-4, None)
                .unwrap();
        assert_eq!(blocks.rho.len(), 1);
        assert!(blocks.rho[0][0] > 0.0);
        let close = |label: &str, a: f64, b: f64| {
            assert!(
                (a - b).abs() < 5e-2 * b.abs().max(1.0),
                "{label}: {a} vs occasion-only oracle {b}"
            );
        };
        close("omega", blocks.omega[0][0], oracle_blocks.omega[0][0]);
        close("pi", blocks.pi[0][0], oracle_blocks.pi[0][0]);
        close("rho", blocks.rho[0][0], oracle_blocks.rho[0][0]);
        close(
            "residual",
            blocks.residual[0][0],
            oracle_blocks.residual[0][0],
        );
        close(
            "omega x rho",
            blocks.omega_rho_cross[0][0],
            oracle_blocks.omega_rho_cross[0][0],
        );
        close(
            "pi x rho",
            blocks.pi_rho_cross[0][0],
            oracle_blocks.pi_rho_cross[0][0],
        );
        close(
            "rho x residual",
            blocks.rho_residual_cross[0][0],
            oracle_blocks.residual_rho_cross[0][0],
        );
        for (a, b) in blocks
            .fixed
            .iter()
            .flatten()
            .zip(oracle_blocks.fixed.iter().flatten())
        {
            close("fixed", *a, *b);
        }

        // The variance-component kind lays the same blocks out as `[omega; pi; rho; sigma_group;
        // residual]`.
        let decomposition = crate::information_decomposition(
            crate::InformationKind::VarianceComponentExpectedInformationLogCholesky,
            &model,
            &population,
            &policy,
            1e-4,
        )
        .unwrap();
        let v = &decomposition.information.values;
        assert_eq!(v.len(), 5);
        assert_eq!(v[2][2], blocks.rho[0][0]);
        assert_eq!(v[2][4], blocks.rho_residual_cross[0][0]);
        assert_eq!(v[3][3], blocks.sigma_group[0][0]);
        assert_eq!(v[2][3], blocks.rho_sigma_group_cross[0][0]);
        assert_eq!(v[3][2], blocks.rho_sigma_group_cross[0][0]);
        assert_eq!(
            decomposition.information.parameters[2],
            "rho_log_cholesky_0_0"
        );
    }

    /// Each half of the group+occasion pair missing is refused by name, pointing at the family
    /// that does cover the plan.
    #[test]
    fn the_group_occasion_blocks_refuse_a_plan_missing_either_level() {
        let (_, population) = fixture(0.04, 0.04, 2);
        let policy = policy();
        let occasion_only = occasion_only_plan(0.04);
        let error = group_occasion_expected_information_blocks_cached(
            &occasion_only,
            &population,
            &policy,
            1e-4,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("needs a group-level random-effect block")
                && error.contains("occasion_expected_information_blocks_cached"),
            "{error}"
        );
        let mut group_only = serde_json::to_value(&group_occasion_plan(0.04, 0.04).model).unwrap();
        group_only["random_effects"]
            .as_array_mut()
            .unwrap()
            .retain(|block| block["id"] != "IOV");
        let exponent =
            &mut group_only["individual_parameters"][0]["expression"]["args"][1]["arg"]["args"][0];
        *exponent = json!({"op": "random_effect", "id": "ETA_CL"});
        let group_only: mantra_model::ScientificModel = serde_json::from_value(group_only).unwrap();
        let group_only = group_only.compile().unwrap();
        assert!(group_only.occasion_block.is_none() && !group_only.group_chain.is_empty());
        let error = group_occasion_expected_information_blocks_cached(
            &group_only,
            &population,
            &policy,
            1e-4,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("needs an occasion-level random-effect block")
                && error.contains("group_expected_information_blocks_cached"),
            "{error}"
        );
    }
}
