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
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::group_execution::{group_joint_mode_search, GroupModeCache};
use crate::group_membership::{require_single_group_tier, resolve_group_membership};
use crate::group_occasion_execution::{
    group_occasion_joint_mode_search, GroupOccasionModeCache, MemberSchedule,
};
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
    /// The diagonal shift the factorization behind `posterior_variance` (and the group's Laplace
    /// term) needed, as the group's mode search reports it; `0.0` where the Hessian at `mode` has
    /// a factor (issue #276).
    pub hessian_damping: f64,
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
    /// The diagonal shift the factorization behind `posterior_variance` (and the group's Laplace
    /// term) needed, as the group's mode search reports it; `0.0` where the Hessian at `mode` has
    /// a factor (issue #276).
    pub hessian_damping: f64,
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
///
/// `warm_start`/`record_into` (issue #81 axis 1) mirror the cache parameters
/// `mantra_information::population_group_laplace_nll_closure` already accepts: each group's own
/// mode search is seeded from `warm_start` (when supplied and a matching label is present) instead
/// of always cold-starting, and, once every group's mode search has completed (the `par_iter` loop
/// below must finish first — [`GroupModeCache::record`] takes `&mut self`, so it cannot be called
/// from inside a parallel closure), every group's converged mode is written into `record_into`
/// when supplied. Both call sites in `mantra-cli` invoke this at most once per CLI run today, so
/// this is parity/future-proofing for a caller that evaluates the same population repeatedly (e.g.
/// `mantra-geometry`'s own probe-branch cache), not a live speedup yet.
pub fn evaluate_population_group_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
    warm_start: Option<&GroupModeCache>,
    record_into: Option<&mut GroupModeCache>,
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
    // Ordered `Vec<Result>` then a serial fold: rayon's parallel `Result` collect keeps whichever
    // worker's error lands first, which would make the reported failure scheduling-dependent.
    let outcomes: Vec<Result<GroupEvaluation>> = mantra_exec::map(
        mantra_exec::Axis::Group,
        &ordered,
        |(label, subject_ids)| -> Result<GroupEvaluation> {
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
                warm_start.and_then(|cache| cache.seed_for(label.as_str())),
            )?;
            Ok(GroupEvaluation {
                group_label: (*label).clone(),
                members: members.into_iter().cloned().collect(),
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                hessian_damping: result.hessian_damping,
                converged: result.converged,
                iterations: result.iterations,
            })
        },
    );
    let groups = outcomes.into_iter().collect::<Result<Vec<_>>>()?;
    if let Some(cache) = record_into {
        for group in &groups {
            cache.record(group.group_label.clone(), group.mode.clone());
        }
    }
    Ok(GroupPopulationEvaluation { groups })
}

/// [`evaluate_population_group_aware`]'s group+occasion(+period) sibling. Errs when the plan has no
/// group-level block, no occasion-level block, or a chained/parented group tier. `warm_start`/
/// `record_into` mirror [`evaluate_population_group_aware`]'s own (see its doc comment).
pub fn evaluate_population_group_occasion_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
    warm_start: Option<&GroupOccasionModeCache>,
    record_into: Option<&mut GroupOccasionModeCache>,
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
    // Ordered `Vec<Result>` then a serial fold: rayon's parallel `Result` collect keeps whichever
    // worker's error lands first, which would make the reported failure scheduling-dependent.
    let outcomes: Vec<Result<GroupOccasionEvaluation>> = mantra_exec::map(
        mantra_exec::Axis::Group,
        &ordered,
        |(label, subject_ids)| -> Result<GroupOccasionEvaluation> {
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
                warm_start.and_then(|cache| cache.seed_for(label.as_str())),
            )?;
            Ok(GroupOccasionEvaluation {
                group_label: (*label).clone(),
                members: members.into_iter().cloned().collect(),
                schedules,
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                hessian_damping: result.hessian_damping,
                converged: result.converged,
                iterations: result.iterations,
            })
        },
    );
    let groups = outcomes.into_iter().collect::<Result<Vec<_>>>()?;
    if let Some(cache) = record_into {
        for group in &groups {
            cache.record(group.group_label.clone(), group.mode.clone());
        }
    }
    Ok(GroupOccasionPopulationEvaluation { groups })
}

/// The conditional modes of a group-bearing population evaluation, in a serializable form (issue
/// #100: `mantra outputs` reads them for the `conditional_modes` context). Each group reports its
/// own group-level mode once and every member's subject-level latent vector
/// (`[eta]` for a group-only model, `[eta; kappa per occasion group; period kappa per period
/// group]` with an occasion block).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupModesEvaluation {
    pub groups: Vec<GroupModes>,
    /// Identity of the model and events this evaluation came from, stamped by the CLI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<crate::EvaluationSource>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupModes {
    pub group_label: String,
    /// The group-level mode, in group-chain effect order.
    pub group: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    pub subjects: Vec<GroupMemberModes>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupMemberModes {
    pub subject: SubjectId,
    pub latent: Vec<f64>,
}

fn split_group_mode(
    model: &ExecutableModelPlan,
    label: &str,
    mode: &[f64],
    members: &[SubjectEvents],
    widths: &[usize],
    converged: bool,
    iterations: usize,
) -> Result<GroupModes> {
    let gdim = model.group_dimension();
    if mode.len() != gdim + widths.iter().sum::<usize>() {
        return Err(MantraError::Validation(format!(
            "group `{label}`: mode width {} does not match the group and member widths",
            mode.len()
        )));
    }
    let mut offset = gdim;
    let mut subjects = Vec::with_capacity(members.len());
    for (member, width) in members.iter().zip(widths) {
        subjects.push(GroupMemberModes {
            subject: member.subject.clone(),
            latent: mode[offset..offset + width].to_vec(),
        });
        offset += width;
    }
    Ok(GroupModes {
        group_label: label.to_string(),
        group: mode[..gdim].to_vec(),
        converged,
        iterations,
        subjects,
    })
}

impl GroupPopulationEvaluation {
    /// The serializable modes of a group-only evaluation.
    pub fn modes(&self, model: &ExecutableModelPlan) -> Result<GroupModesEvaluation> {
        let q = model.eta_dimension();
        let groups = self
            .groups
            .iter()
            .map(|g| {
                let widths = vec![q; g.members.len()];
                split_group_mode(
                    model,
                    &g.group_label,
                    &g.mode,
                    &g.members,
                    &widths,
                    g.converged,
                    g.iterations,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(GroupModesEvaluation {
            groups,
            source: None,
        })
    }
}

impl GroupOccasionPopulationEvaluation {
    /// The serializable modes of a group + occasion/period evaluation.
    pub fn modes(&self, model: &ExecutableModelPlan) -> Result<GroupModesEvaluation> {
        let groups = self
            .groups
            .iter()
            .map(|g| {
                let widths: Vec<usize> = g
                    .schedules
                    .iter()
                    .map(|schedule| {
                        crate::group_occasion_execution::member_latent_width(model, schedule)
                    })
                    .collect();
                split_group_mode(
                    model,
                    &g.group_label,
                    &g.mode,
                    &g.members,
                    &widths,
                    g.converged,
                    g.iterations,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(GroupModesEvaluation {
            groups,
            source: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_model::ModelPackage;

    fn group_only_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
        let mut model_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap();
        model_value["scientific_model"]["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOG_SITE",
                "effects": ["KAPPA_SITE"],
                "covariance": [[0.01]],
                "level": {"group": {"covariate": "SITE"}}
            }));
        let package: ModelPackage = serde_json::from_value(model_value).unwrap();
        let model = package.compile().unwrap();

        let mut events_value: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap();
        events_value["covariates"] = serde_json::json!([{
            "id": "SITE", "value": {"type": "categorical", "levels": ["S1", "S2"]},
            "missingness": {"policy": "forbidden"}
        }]);
        let records = events_value["records"].as_array_mut().unwrap();
        records.push(serde_json::json!({
            "subject": "subject-1", "time": 0.0, "order": null, "source_row": 1000,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        records.push(serde_json::json!({
            "subject": "subject-2", "time": 0.0, "order": null, "source_row": 1001,
            "kind": "covariate_value", "covariate": "SITE", "value": "S1"
        }));
        let document =
            mantra_data::load_event_document(&serde_json::to_vec(&events_value).unwrap())
                .unwrap()
                .document;
        let population = mantra_data::compile_event_document(&document).unwrap();
        (model, population)
    }

    fn settings() -> GroupOccasionPopulationSettings {
        GroupOccasionPopulationSettings {
            tolerance: 1e-8,
            max_iterations: 500,
            generic_ode_solver: GenericOdeSolverPolicy::default(),
        }
    }

    /// Issue #81 axis 1: a supplied warm start must not change the converged mode — only whether
    /// the search starts from zero or from a prior estimate.
    #[test]
    fn warm_start_does_not_change_the_converged_mode() {
        let (model, population) = group_only_fixture();
        let cold =
            evaluate_population_group_aware(&model, &population, &settings(), None, None).unwrap();

        let mut cache = GroupModeCache::new();
        for group in &cold.groups {
            cache.record(group.group_label.clone(), group.mode.clone());
        }
        let warm =
            evaluate_population_group_aware(&model, &population, &settings(), Some(&cache), None)
                .unwrap();

        assert_eq!(cold.groups.len(), warm.groups.len());
        for (cold_group, warm_group) in cold.groups.iter().zip(&warm.groups) {
            assert_eq!(cold_group.group_label, warm_group.group_label);
            for (a, b) in cold_group.mode.iter().zip(&warm_group.mode) {
                assert!((a - b).abs() < 1e-6, "cold={a} warm={b}");
            }
        }
    }

    /// Issue #81 axis 1: `record_into` must end up populated with every group's own label and mode
    /// after a call, for a future repeated-invocation caller to seed its own next call from.
    #[test]
    fn record_into_is_populated_with_every_groups_mode() {
        let (model, population) = group_only_fixture();
        let mut cache = GroupModeCache::new();
        let evaluation = evaluate_population_group_aware(
            &model,
            &population,
            &settings(),
            None,
            Some(&mut cache),
        )
        .unwrap();

        assert_eq!(evaluation.groups.len(), 1, "both subjects share label S1");
        for group in &evaluation.groups {
            let seeded = cache.seed_for(&group.group_label).unwrap();
            assert_eq!(seeded, group.mode.as_slice());
        }
    }
}
