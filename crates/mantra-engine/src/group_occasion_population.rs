//! Group-aware population evaluation for `mantra diagnostics` (issue #81 axis 1 item C, phase
//! C-xv): a thin composition layer over the group hub's own joint mode search
//! ([`crate::group_execution::group_joint_mode_search`]/
//! [`crate::group_occasion_execution::group_occasion_joint_mode_search`]).
//!
//! Unlike `mantra-information`'s population closures (`GroupPopulationClosure`/
//! `GroupOccasionPopulationClosure`), which additionally compute a fit-only `conditional_gradient`/
//! `hessian`/`logdet_gradient` via a per-theta-coordinate finite-difference re-solve of the
//! *entire* mode search, this module reads off only `mode`/`posterior_variance` — the ~3300x cost
//! multiplier phase C-xiv's own `GeometryFirst` diagnostic candidate already named and kept
//! strictly opt-in applies here too, so diagnostics must not pay it by construction, not by policy.
//!
//! [`crate::occasion_population::evaluate_population_occasion_aware_with_cache`]'s own group-
//! rejection guard is intentionally left untouched by this module: it is shared production
//! infrastructure ([`crate::occasion_fit`]/[`crate::geometric_uncertainty_occasion`] both call it
//! directly to fit/report uncertainty for an occasion-only model), and silently loosening it would
//! let a group-bearing model flow through the occasion-only fitter, which has no idea a group tier
//! exists. `mantra diagnostics`' own CLI dispatch calls this module's functions directly for a
//! group-bearing model instead, never `evaluate_population_occasion_aware`.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SubjectId};
use rayon::prelude::*;
use std::collections::BTreeMap;

use crate::group_execution::group_joint_mode_search;
use crate::group_membership::{require_single_group_tier, resolve_group_membership};
use crate::group_occasion_execution::{group_occasion_joint_mode_search, MemberSchedule};
use crate::occasions::build_subject_schedules_with_period;

#[derive(Debug, Clone, Copy)]
pub struct GroupOccasionPopulationSettings {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub generic_ode_solver: GenericOdeSolverPolicy,
}

/// One group's own joint mode-search result (group-only case): `mode`/`posterior_variance` are
/// `[kappa_g; eta_1; ...; eta_m]`, index-aligned with `members` (`crate::group_execution::
/// GroupJointModeResult`'s own contract), `members` in the same order.
pub struct GroupEvaluation {
    pub group_label: String,
    pub members: Vec<SubjectEvents>,
    pub mode: Vec<f64>,
    pub posterior_variance: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
}

pub struct GroupPopulationEvaluation {
    pub groups: Vec<GroupEvaluation>,
}

/// One group's own joint mode-search result (group+occasion/period case): `mode`/
/// `posterior_variance` are `[kappa_g; latent_1; ...; latent_m]`, each `latent_i` itself
/// `[eta; kappa_by_occasion_group; period_by_occasion_group]` at its own member-specific width
/// (`crate::group_occasion_execution::GroupOccasionJointModeResult`'s own contract; widths from
/// `crate::group_occasion_execution::member_latent_width`). `schedules` is index-aligned with
/// `members`.
pub struct GroupOccasionEvaluation {
    pub group_label: String,
    pub members: Vec<SubjectEvents>,
    pub schedules: Vec<MemberSchedule>,
    pub mode: Vec<f64>,
    pub posterior_variance: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
}

pub struct GroupOccasionPopulationEvaluation {
    pub groups: Vec<GroupOccasionEvaluation>,
}

fn group_membership_by_label(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Result<BTreeMap<String, Vec<SubjectId>>> {
    let membership = resolve_group_membership(model, population)?;
    let mut groups: BTreeMap<String, Vec<SubjectId>> = BTreeMap::new();
    for (subject, path) in &membership.subject_group_path {
        groups
            .entry(path[0].clone())
            .or_default()
            .push(subject.clone());
    }
    Ok(groups)
}

/// Evaluates a group-only model's population objective, cheaply, for diagnostics (issue #81 axis 1
/// item C, phase C-xv). Errs when the plan has no group-level block, or a chained/parented one
/// ([`require_single_group_tier`] — the same scope boundary every other item-C module uses); a
/// group's own mode-search failure aborts the whole call, mirroring
/// `mantra_information::population_group_laplace_nll_closure`'s own fail-fast choice.
pub fn evaluate_population_group_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
) -> Result<GroupPopulationEvaluation> {
    require_single_group_tier(model, "evaluate_population_group_aware")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "evaluate_population_group_aware needs a group-level block".into(),
        ));
    }
    let groups_by_label = group_membership_by_label(model, population)?;
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let ordered: Vec<(&String, &Vec<SubjectId>)> = groups_by_label.iter().collect();
    let groups: Vec<GroupEvaluation> = ordered
        .par_iter()
        .map(|(label, subject_ids)| -> Result<GroupEvaluation> {
            let members: Vec<&SubjectEvents> = subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let result = group_joint_mode_search(
                model,
                &members,
                settings.tolerance,
                settings.max_iterations,
                settings.generic_ode_solver,
                None,
            )?;
            Ok(GroupEvaluation {
                group_label: (*label).clone(),
                members: members.into_iter().cloned().collect(),
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                converged: result.converged,
                iterations: result.iterations,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GroupPopulationEvaluation { groups })
}

/// [`evaluate_population_group_aware`]'s group+occasion(+period) sibling. Errs when the plan has no
/// group-level block, no occasion-level block, or a chained/parented group tier.
pub fn evaluate_population_group_occasion_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
) -> Result<GroupOccasionPopulationEvaluation> {
    require_single_group_tier(model, "evaluate_population_group_occasion_aware")?;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "evaluate_population_group_occasion_aware needs a group-level block".into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "evaluate_population_group_occasion_aware needs an occasion-level block".into(),
        ));
    }
    let groups_by_label = group_membership_by_label(model, population)?;
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let ordered: Vec<(&String, &Vec<SubjectId>)> = groups_by_label.iter().collect();
    let groups: Vec<GroupOccasionEvaluation> = ordered
        .par_iter()
        .map(|(label, subject_ids)| -> Result<GroupOccasionEvaluation> {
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
            let result = group_occasion_joint_mode_search(
                model,
                &members,
                &schedules,
                settings.tolerance,
                settings.max_iterations,
                settings.generic_ode_solver,
                None,
            )?;
            Ok(GroupOccasionEvaluation {
                group_label: (*label).clone(),
                members: members.into_iter().cloned().collect(),
                schedules,
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                converged: result.converged,
                iterations: result.iterations,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GroupOccasionPopulationEvaluation { groups })
}
