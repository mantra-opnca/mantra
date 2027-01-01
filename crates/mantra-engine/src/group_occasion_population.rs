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
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::group_chain_execution::group_chain_joint_mode_search;
use crate::group_execution::{group_joint_mode_search, GroupModeCache};
use crate::group_membership::{
    group_chain_root_tier, group_chain_units, require_connected_group_tree,
    require_single_group_tier, resolve_group_membership, GroupChainUnit, GroupMembership, UnitHub,
};
use crate::group_occasion_execution::{
    group_occasion_joint_mode_search, GroupOccasionModeCache, MemberSchedule,
};
use crate::occasions::build_subject_schedules_with_period;

#[derive(Debug, Clone, Copy)]
pub struct GroupOccasionPopulationSettings {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub generic_ode_solver: GenericOdeSolverPolicy,
    /// Keeps a group whose joint mode search fails as a counted failure (issue #512), where the
    /// default ends the evaluation at the first one.
    pub capture_failures: bool,
}

/// A group whose joint evaluation failed: no member of it has a mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupFailure {
    pub group_label: String,
    pub members: Vec<SubjectId>,
    pub message: String,
}

/// Splits per-group outcomes, in label order, into the evaluated groups and the captured
/// failures; without `capture`, the first failure is the error, whatever order the workers ran in.
fn settle<T>(
    groups: &[(&String, &Vec<SubjectId>)],
    outcomes: Vec<Result<T>>,
    capture: bool,
) -> Result<(Vec<T>, Vec<GroupFailure>)> {
    let mut evaluated = Vec::with_capacity(outcomes.len());
    let mut failures = Vec::new();
    for ((label, members), outcome) in groups.iter().zip(outcomes) {
        match outcome {
            Ok(group) => evaluated.push(group),
            Err(error) if capture => failures.push(GroupFailure {
                group_label: (*label).clone(),
                members: (*members).clone(),
                message: error.to_string(),
            }),
            Err(error) => return Err(error),
        }
    }
    if evaluated.is_empty() {
        if let Some(first) = failures.first() {
            return Err(MantraError::Numerical(format!(
                "every group's joint evaluation failed; the first is group {}: {}",
                first.group_label, first.message
            )));
        }
    }
    Ok((evaluated, failures))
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
    /// The group's term of the objective, the one the group fit sums (issue #225).
    pub laplace_nll: f64,
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

pub struct GroupPopulationEvaluation {
    pub groups: Vec<GroupEvaluation>,
    /// Empty unless the settings capture failures.
    pub failures: Vec<GroupFailure>,
}

/// One top-level unit's own joint mode-search result (group+occasion/period case): `mode`/
/// `posterior_variance` are `[hub; latent_1; ...; latent_m]`, the hub in the layout of `unit` (one
/// group tier: that group's own effects), each `latent_i` itself
/// `[eta; kappa_by_occasion_group; period_by_occasion_group]` at its own member-specific width
/// (`crate::group_occasion_execution::GroupOccasionJointModeResult`'s own contract; widths from
/// `crate::group_occasion_execution::member_latent_width`). `schedules` is index-aligned with
/// `members`.
pub struct GroupOccasionEvaluation {
    /// The label of the unit's root group.
    pub group_label: String,
    pub unit: GroupChainUnit,
    /// Where each member's group effects are in `mode`, index-aligned with `members`.
    pub hub: UnitHub,
    pub members: Vec<SubjectEvents>,
    pub schedules: Vec<MemberSchedule>,
    pub mode: Vec<f64>,
    pub posterior_variance: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    /// The group's term of the objective, the one the group fit sums (issue #225).
    pub laplace_nll: f64,
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

pub struct GroupOccasionPopulationEvaluation {
    pub groups: Vec<GroupOccasionEvaluation>,
    /// The groups each subject belongs to, one per tier.
    pub membership: GroupMembership,
    /// Empty unless the settings capture failures.
    pub failures: Vec<GroupFailure>,
}

/// One top-level unit of a plan with several group tiers: `mode`/`posterior_variance` are
/// `[hub; eta_1; ...; eta_m]` in the layout of `unit`, index-aligned with `members`.
pub struct GroupChainEvaluation {
    pub unit: GroupChainUnit,
    pub members: Vec<SubjectEvents>,
    pub mode: Vec<f64>,
    pub posterior_variance: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    /// The unit's term of the objective, the one the group-chain fit sums.
    pub laplace_nll: f64,
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

pub struct GroupChainPopulationEvaluation {
    pub units: Vec<GroupChainEvaluation>,
    /// The groups each subject belongs to, one per tier.
    pub membership: GroupMembership,
    /// Empty unless the settings capture failures.
    pub failures: Vec<GroupFailure>,
}

/// [`evaluate_population_group_aware`] of a plan with nested group tiers (issue #512): each
/// top-level unit's joint mode, by the search its fit makes ([`group_chain_joint_mode_search`]).
pub fn evaluate_population_group_chain_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
) -> Result<GroupChainPopulationEvaluation> {
    require_connected_group_tree(model, "evaluate_population_group_chain_aware")?;
    if model.group_chain.is_empty() || model.occasion_block.is_some() {
        return Err(MantraError::Unsupported(
            "evaluate_population_group_chain_aware reads a plan with group tiers and no occasion \
             effect; evaluate_population_group_occasion_aware reads one with both"
                .into(),
        ));
    }
    let membership = resolve_group_membership(model, population)?;
    let units = group_chain_units(model, &membership);
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let outcomes = mantra_exec::map(mantra_exec::Axis::Group, &units, |unit| {
        let members: Vec<&SubjectEvents> = unit
            .subject_ids
            .iter()
            .map(|id| subjects_by_id[id])
            .collect();
        let result = group_chain_joint_mode_search(
            model,
            unit,
            &membership.subject_group_path,
            &members,
            settings.tolerance,
            settings.max_iterations,
            settings.generic_ode_solver,
            None,
        )
        .map_err(|error| crate::occasion_execution::in_block("group", &unit.root_label, error))?;
        Ok(GroupChainEvaluation {
            unit: unit.clone(),
            members: members.into_iter().cloned().collect(),
            mode: result.mode,
            posterior_variance: result.posterior_variance,
            converged: result.converged,
            iterations: result.iterations,
            laplace_nll: result.laplace_nll,
            objective_decomposition: result.objective_decomposition,
        })
    });
    let named: Vec<(&String, &Vec<SubjectId>)> = units
        .iter()
        .map(|unit| (&unit.root_label, &unit.subject_ids))
        .collect();
    let (evaluated, failures) = settle(&named, outcomes, settings.capture_failures)?;
    Ok(GroupChainPopulationEvaluation {
        units: evaluated,
        membership,
        failures,
    })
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
/// group's own mode-search failure ends the call, as in
/// `mantra_information::population_group_laplace_nll_closure`, unless the settings capture it.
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
            )
            .map_err(|error| crate::occasion_execution::in_block("group", label, error))?;
            Ok(GroupEvaluation {
                group_label: (*label).clone(),
                members: members.into_iter().cloned().collect(),
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                converged: result.converged,
                iterations: result.iterations,
                laplace_nll: result.laplace_nll,
                objective_decomposition: result.objective_decomposition,
            })
        },
    );
    let (groups, failures) = settle(&ordered, outcomes, settings.capture_failures)?;
    if let Some(cache) = record_into {
        for group in &groups {
            cache.record(group.group_label.clone(), group.mode.clone());
        }
    }
    Ok(GroupPopulationEvaluation { groups, failures })
}

/// [`evaluate_population_group_aware`]'s group+occasion(+period) sibling. Errs when the plan has no
/// group-level block, no occasion-level block, or a forest of group tiers; any number of nested
/// tiers is one evaluation per top-level unit (issue #512). `warm_start`/`record_into` mirror [`evaluate_population_group_aware`]'s own (see its doc comment).
pub fn evaluate_population_group_occasion_aware(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    settings: &GroupOccasionPopulationSettings,
    warm_start: Option<&GroupOccasionModeCache>,
    record_into: Option<&mut GroupOccasionModeCache>,
) -> Result<GroupOccasionPopulationEvaluation> {
    require_connected_group_tree(model, "evaluate_population_group_occasion_aware")?;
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
    let membership = resolve_group_membership(model, population)?;
    let units = group_chain_units(model, &membership);
    let subjects_by_id: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let ordered: Vec<(&String, &Vec<SubjectId>)> = units
        .iter()
        .map(|unit| (&unit.root_label, &unit.subject_ids))
        .collect();
    // Ordered `Vec<Result>` then a serial fold: rayon's parallel `Result` collect keeps whichever
    // worker's error lands first, which would make the reported failure scheduling-dependent.
    let outcomes: Vec<Result<GroupOccasionEvaluation>> = mantra_exec::map(
        mantra_exec::Axis::Group,
        &units,
        |unit| -> Result<GroupOccasionEvaluation> {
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
            let result = group_occasion_joint_mode_search(
                model,
                &hub,
                &members,
                &schedules,
                settings.tolerance,
                settings.max_iterations,
                settings.generic_ode_solver,
                warm_start.and_then(|cache| cache.seed_for(label.as_str())),
            )
            .map_err(|error| crate::occasion_execution::in_block("group", label, error))?;
            Ok(GroupOccasionEvaluation {
                group_label: label.clone(),
                unit: unit.clone(),
                hub,
                members: members.into_iter().cloned().collect(),
                schedules,
                mode: result.mode,
                posterior_variance: result.posterior_variance,
                converged: result.converged,
                iterations: result.iterations,
                laplace_nll: result.laplace_nll,
                objective_decomposition: result.objective_decomposition,
            })
        },
    );
    let (groups, failures) = settle(&ordered, outcomes, settings.capture_failures)?;
    if let Some(cache) = record_into {
        for group in &groups {
            cache.record(group.group_label.clone(), group.mode.clone());
        }
    }
    Ok(GroupOccasionPopulationEvaluation {
        groups,
        membership,
        failures,
    })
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
    /// The population objective: the groups' terms summed in group-label order, as the group fit
    /// sums them (issue #225). Absent on an evaluation written before it was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    /// `objective` decomposed (issue #225).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::PopulationObjectiveDecomposition>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupModes {
    pub group_label: String,
    /// The group-level mode, in group-chain effect order. Where group tiers are nested, the
    /// outermost group's own effects; `nested_groups` holds the others.
    pub group: Vec<f64>,
    /// The groups inside this one, of every tier below the outermost (issue #512). Absent where
    /// the model has one group tier.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nested_groups: Vec<NestedGroupModes>,
    pub converged: bool,
    pub iterations: usize,
    pub subjects: Vec<GroupMemberModes>,
    /// The group's term of the objective (issue #225).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub laplace_nll: Option<f64>,
    /// `laplace_nll` decomposed, with each member's own endpoint terms and priors (issue #225).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_decomposition:
        Option<Box<crate::objective_decomposition::SubjectObjectiveDecomposition>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupMemberModes {
    pub subject: SubjectId,
    pub latent: Vec<f64>,
    /// The nested groups the subject belongs to, one of each tier below the outermost.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nested_groups: Vec<GroupInstance>,
}

/// One group, named by the covariate that defines its tier and its label there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupInstance {
    pub covariate: SemanticId,
    pub group_label: String,
}

/// The mode of one group inside another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NestedGroupModes {
    pub covariate: SemanticId,
    pub group_label: String,
    /// The group's effects, in its tier's own order.
    pub group: Vec<f64>,
}

impl GroupModes {
    /// A member's effects of every group tier, in the model's group-chain order.
    pub fn group_effects_of(
        &self,
        model: &ExecutableModelPlan,
        member: &GroupMemberModes,
    ) -> Result<Vec<f64>> {
        if model.group_chain.len() < 2 {
            return Ok(self.group.clone());
        }
        let root = group_chain_root_tier(model).ok_or_else(|| {
            MantraError::Validation("the model's group tiers have no outermost one".into())
        })?;
        let mut effects = Vec::with_capacity(model.group_dimension());
        for (index, tier) in model.group_chain.iter().enumerate() {
            let values = if index == root {
                Some(&self.group)
            } else {
                member
                    .nested_groups
                    .iter()
                    .find(|instance| instance.covariate == tier.covariate)
                    .and_then(|instance| {
                        self.nested_groups.iter().find(|nested| {
                            nested.covariate == instance.covariate
                                && nested.group_label == instance.group_label
                        })
                    })
                    .map(|nested| &nested.group)
            };
            let values = values.filter(|values| values.len() == tier.group_effect_ids.len());
            effects.extend_from_slice(values.ok_or_else(|| {
                MantraError::Validation(format!(
                    "the evaluation of group `{}` holds no mode of the `{}` effects of subject \
                     `{}`: it is not an evaluation of this model",
                    self.group_label, tier.covariate.0, member.subject.0
                ))
            })?);
        }
        Ok(effects)
    }
}

#[allow(clippy::too_many_arguments)]
fn split_group_mode(
    model: &ExecutableModelPlan,
    label: &str,
    mode: &[f64],
    members: &[SubjectEvents],
    widths: &[usize],
    converged: bool,
    iterations: usize,
    laplace_nll: f64,
    objective_decomposition: Option<
        Box<crate::objective_decomposition::SubjectObjectiveDecomposition>,
    >,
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
            nested_groups: Vec::new(),
        });
        offset += width;
    }
    Ok(GroupModes {
        group_label: label.to_string(),
        group: mode[..gdim].to_vec(),
        nested_groups: Vec::new(),
        converged,
        iterations,
        subjects,
        laplace_nll: Some(laplace_nll),
        objective_decomposition,
    })
}

/// The modes document of a group-level evaluation with its objective and decomposition, summed
/// over the groups in group-label order (the fit's own order).
fn modes_document(
    model: &ExecutableModelPlan,
    groups: Vec<GroupModes>,
) -> Result<GroupModesEvaluation> {
    let objective = groups
        .iter()
        .fold(0.0, |sum, g| sum + g.laplace_nll.unwrap_or(f64::NAN));
    let total_subjects = groups.iter().map(|g| g.subjects.len()).sum();
    let decomposition = crate::objective_decomposition::population_decomposition(
        model,
        mantra_model::LAPLACE_CONTINUOUS_NAME,
        groups.iter().map(|g| g.objective_decomposition.as_deref()),
        &[],
        Some(objective),
        mantra_types::ReductionOrder::OrderedLeftFold,
        total_subjects,
        0,
    )?;
    Ok(GroupModesEvaluation {
        groups,
        source: None,
        objective: Some(objective),
        objective_decomposition: Some(Box::new(decomposition)),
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
                    g.laplace_nll,
                    g.objective_decomposition.clone(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        modes_document(model, groups)
    }
}

/// The modes of one outermost group of a plan with nested tiers: each group inside it once, and the
/// groups each member is in. `widths` is each member's share of `mode` after the groups' effects.
fn split_unit_mode(
    model: &ExecutableModelPlan,
    membership: &GroupMembership,
    unit: &GroupChainUnit,
    mode: &[f64],
    members: &[SubjectEvents],
    widths: &[usize],
) -> Result<(Vec<f64>, Vec<NestedGroupModes>, Vec<GroupMemberModes>)> {
    let root = group_chain_root_tier(model).ok_or_else(|| {
        MantraError::Validation("the model's group tiers have no outermost one".into())
    })?;
    if mode.len() != unit.hub_dimension + widths.iter().sum::<usize>() {
        return Err(MantraError::Validation(format!(
            "group `{}`: mode width {} does not match its groups and members",
            unit.root_label,
            mode.len()
        )));
    }
    let mut group = Vec::new();
    let mut nested_groups = Vec::new();
    for ((tier, label), &offset) in &unit.offsets {
        let block = &model.group_chain[*tier];
        let values = mode[offset..offset + block.group_effect_ids.len()].to_vec();
        if *tier == root {
            group = values;
        } else {
            nested_groups.push(NestedGroupModes {
                covariate: block.covariate.clone(),
                group_label: label.clone(),
                group: values,
            });
        }
    }
    let mut offset = unit.hub_dimension;
    let mut subjects = Vec::with_capacity(members.len());
    for (member, width) in members.iter().zip(widths) {
        subjects.push(GroupMemberModes {
            subject: member.subject.clone(),
            latent: mode[offset..offset + width].to_vec(),
            nested_groups: membership.subject_group_path[&member.subject]
                .iter()
                .enumerate()
                .filter(|(tier, _)| *tier != root)
                .map(|(tier, label)| GroupInstance {
                    covariate: model.group_chain[tier].covariate.clone(),
                    group_label: label.clone(),
                })
                .collect(),
        });
        offset += width;
    }
    Ok((group, nested_groups, subjects))
}

impl GroupChainPopulationEvaluation {
    /// The serializable modes of an evaluation with nested group tiers: one entry for each
    /// outermost group, every group inside it once.
    pub fn modes(&self, model: &ExecutableModelPlan) -> Result<GroupModesEvaluation> {
        let groups = self
            .units
            .iter()
            .map(|unit| {
                let widths = vec![model.eta_dimension(); unit.members.len()];
                let (group, nested_groups, subjects) = split_unit_mode(
                    model,
                    &self.membership,
                    &unit.unit,
                    &unit.mode,
                    &unit.members,
                    &widths,
                )?;
                Ok(GroupModes {
                    group_label: unit.unit.root_label.clone(),
                    group,
                    nested_groups,
                    converged: unit.converged,
                    iterations: unit.iterations,
                    subjects,
                    laplace_nll: Some(unit.laplace_nll),
                    objective_decomposition: unit.objective_decomposition.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        modes_document(model, groups)
    }
}

impl GroupOccasionPopulationEvaluation {
    /// The serializable modes of a group + occasion/period evaluation, of one group tier or of
    /// nested ones.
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
                let (group, nested_groups, subjects) = split_unit_mode(
                    model,
                    &self.membership,
                    &g.unit,
                    &g.mode,
                    &g.members,
                    &widths,
                )?;
                Ok(GroupModes {
                    group_label: g.group_label.clone(),
                    group,
                    nested_groups,
                    converged: g.converged,
                    iterations: g.iterations,
                    subjects,
                    laplace_nll: Some(g.laplace_nll),
                    objective_decomposition: g.objective_decomposition.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        modes_document(model, groups)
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
            capture_failures: false,
        }
    }

    /// Issue #225: a group's term decomposes into its members' endpoint terms, the group prior
    /// once for the group (never once per member), each member's Omega prior and the group's one
    /// Laplace correction; the modes document carries the population's.
    #[test]
    fn a_group_term_names_its_group_prior_once_and_each_members_prior() {
        use crate::objective_decomposition::{SharedTermKind, TermLevel};
        let (model, population) = group_only_fixture();
        let evaluation =
            evaluate_population_group_aware(&model, &population, &settings(), None, None).unwrap();
        let group = &evaluation.groups[0];
        assert_eq!(group.members.len(), 2);
        let d = group.objective_decomposition.as_ref().unwrap();
        assert_eq!(d.objective_nll.to_bits(), group.laplace_nll.to_bits());
        assert!(d.reconciliation.as_ref().unwrap().within_tolerance, "{d:?}");
        let term = |level: TermLevel| {
            d.shared
                .iter()
                .find(|t| t.term == SharedTermKind::RandomEffectPrior && t.level == level)
                .unwrap()
        };
        let group_prior = term(TermLevel::Group);
        assert_eq!((group_prior.blocks, group_prior.tier), (1, Some(0)));
        let kappa = group.mode[0];
        let expected = 0.5 * kappa * kappa / 0.01
            + 0.5 * mantra_types::math::ln(2.0 * std::f64::consts::PI * 0.01);
        assert!(
            (group_prior.nll - expected).abs() < 1e-10,
            "{} vs {expected}",
            group_prior.nll
        );
        assert_eq!(term(TermLevel::Subject).blocks, 2);
        let correction: Vec<_> = d
            .shared
            .iter()
            .filter(|t| t.term == SharedTermKind::LaplaceCorrection)
            .collect();
        assert_eq!(correction.len(), 1);
        assert_eq!(correction[0].level, TermLevel::Unit);
        // Each member: its own records and its own prior; their sums are the unit's.
        assert_eq!(d.members.len(), 2);
        let member_data: f64 = d.members.iter().map(|m| m.endpoints[0].data_nll).sum();
        assert!((member_data - d.endpoints[0].data_nll).abs() < 1e-12 * (1.0 + member_data.abs()));
        let member_prior: f64 = d.members.iter().map(|m| m.shared[0].nll).sum();
        assert!((member_prior - term(TermLevel::Subject).nll).abs() < 1e-12);
        assert!(d
            .members
            .iter()
            .all(|m| m.shared.iter().all(|t| t.level != TermLevel::Group)));
        let records: usize = d
            .members
            .iter()
            .map(|m| m.endpoints[0].records.scored)
            .sum();
        assert_eq!(records, d.endpoints[0].records.scored);

        let modes = evaluation.modes(&model).unwrap();
        assert_eq!(
            modes.objective.unwrap().to_bits(),
            group.laplace_nll.to_bits()
        );
        let p = modes.objective_decomposition.as_ref().unwrap();
        assert_eq!(p.units_in_terms, 1);
        assert!(p.reconciliation.as_ref().unwrap().within_tolerance);
        let json = serde_json::to_value(&modes).unwrap();
        // Read as a group document, never as a population evaluation (`mantra outputs`).
        assert!(json.get("objective_name").is_none());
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
