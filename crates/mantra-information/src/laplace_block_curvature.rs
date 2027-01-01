//! The Laplace blocks of the group-level population closures, with their prior-whitened
//! curvature recomputed at the reported mode (issue #271).
//!
//! Each group fitter's closure reports a block's mode and its Laplace value, not the joint
//! Hessian. These functions rebuild each block's members exactly as the closure that produced
//! it does, and hand the audit the Hessian's spectrum against the block's own prior
//! (`mantra_engine::prior_whitened_curvature`). The layouts live in the engine, beside the
//! carriers; nothing here restates one.

use mantra_types::math;
use std::collections::BTreeMap;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_membership::{
    group_chain_units, resolve_group_membership, GroupChainUnit, UnitHub,
};
use mantra_engine::occasions::{build_subject_schedules_with_period, SubjectPeriodSchedule};
use mantra_engine::prior_whitened_curvature::{
    group_chain_mode_curvature, group_mode_curvature, group_occasion_mode_curvature,
    occasion_latent_labels, BlockCurvature, ModeCurvature,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use crate::{GroupChainLaplaceClosure, GroupLaplaceClosure, GroupOccasionLaplaceClosure};

/// `ln|H|` as it stands inside a block's reported Laplace value,
/// `laplace_nll = conditional_nll + 0.5 ln|H| - 0.5 n ln(2 pi)`.
fn reported_log_determinant(laplace_nll: f64, conditional_nll: f64, dimension: usize) -> f64 {
    2.0 * (laplace_nll - conditional_nll) + dimension as f64 * math::ln(2.0 * std::f64::consts::PI)
}

fn members<'a>(
    subjects: &BTreeMap<&SubjectId, &'a SubjectEvents>,
    ids: &[SubjectId],
) -> Result<Vec<&'a SubjectEvents>> {
    ids.iter()
        .map(|id| {
            subjects.get(id).copied().ok_or_else(|| {
                MantraError::Validation(format!("subject {} is not in the population", id.0))
            })
        })
        .collect()
}

fn block(
    label: &str,
    reported: f64,
    recomputed: Result<(Vec<String>, ModeCurvature)>,
) -> BlockCurvature {
    let (coordinate_labels, outcome) = match recomputed {
        Ok((labels, curvature)) => (labels, Ok(curvature)),
        Err(error) => (Vec::new(), Err(error.to_string())),
    };
    BlockCurvature {
        block: label.to_string(),
        class: None,
        reported_log_determinant: Some(reported),
        coordinate_labels,
        outcome,
    }
}

fn subject_index(population: &SegmentedPopulation) -> BTreeMap<&SubjectId, &SubjectEvents> {
    population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect()
}

fn member_effect_labels(model: &ExecutableModelPlan, subject: &SubjectId) -> Vec<String> {
    model
        .eta_ids
        .iter()
        .map(|id| format!("{} of {}", id.0, subject.0))
        .collect()
}

/// One block per group of `population_group_laplace_nll_closure`: `[kappa_g; eta_1; ..; eta_m]`.
pub fn group_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    closures: &[GroupLaplaceClosure],
) -> Vec<BlockCurvature> {
    let subjects = subject_index(population);
    mantra_exec::map(mantra_exec::Axis::Group, closures, |closure| {
        let recomputed = members(&subjects, &closure.member_subjects).and_then(|members| {
            let curvature =
                group_mode_curvature(model, &members, &closure.mode, policy.generic_ode_solver)?;
            let mut labels: Vec<String> = model
                .group_chain
                .iter()
                .flat_map(|tier| tier.group_effect_ids.iter().map(|id| id.0.clone()))
                .collect();
            for subject in &closure.member_subjects {
                labels.extend(member_effect_labels(model, subject));
            }
            Ok((labels, curvature))
        });
        block(
            &closure.group_label,
            reported_log_determinant(
                closure.laplace_nll,
                closure.conditional_nll,
                closure.mode.len(),
            ),
            recomputed,
        )
    })
}

/// One block per group of `population_group_occasion_laplace_nll_closure`:
/// `[kappa_g; latent_1; ..; latent_m]`, each member's latent block at its own width.
pub fn group_occasion_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    closures: &[GroupOccasionLaplaceClosure],
) -> Vec<BlockCurvature> {
    let subjects = subject_index(population);
    let layout = resolve_group_membership(model, population).map(|membership| {
        let units = group_chain_units(model, &membership);
        (membership, units)
    });
    mantra_exec::map(mantra_exec::Axis::Group, closures, |closure| {
        let recomputed = members(&subjects, &closure.member_subjects).and_then(|members| {
            let schedules = members
                .iter()
                .map(|subject| build_subject_schedules_with_period(model, subject))
                .collect::<Result<Vec<_>>>()?;
            let (membership, units) = layout
                .as_ref()
                .map_err(|error| MantraError::Validation(error.to_string()))?;
            let unit = units
                .iter()
                .find(|unit| unit.root_label == closure.group_label)
                .ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the population has no top-level group {}",
                        closure.group_label
                    ))
                })?;
            let hub = UnitHub::of_unit(model, unit, membership, &members)?;
            let curvature = group_occasion_mode_curvature(
                model,
                &hub,
                &members,
                &schedules,
                &closure.mode,
                policy.generic_ode_solver,
            )?;
            // One tier's effects are named by their ids alone, as they were before several could be.
            let mut labels: Vec<String> = if model.group_chain.len() == 1 {
                model.group_chain[0]
                    .group_effect_ids
                    .iter()
                    .map(|id| id.0.clone())
                    .collect()
            } else {
                hub_labels(model, unit)
            };
            for (subject, (occasions, periods)) in closure.member_subjects.iter().zip(&schedules) {
                labels.extend(occasion_latent_labels(
                    model,
                    occasions.group_count(),
                    periods
                        .as_ref()
                        .map_or(0, SubjectPeriodSchedule::group_count),
                    Some(&subject.0),
                ));
            }
            Ok((labels, curvature))
        });
        block(
            &closure.group_label,
            reported_log_determinant(
                closure.laplace_nll,
                closure.conditional_nll,
                closure.mode.len(),
            ),
            recomputed,
        )
    })
}

/// The effects of every group of `unit`, in the order its joint mode holds them.
fn hub_labels(model: &ExecutableModelPlan, unit: &GroupChainUnit) -> Vec<String> {
    let mut hub: Vec<(usize, usize, &String)> = unit
        .offsets
        .iter()
        .map(|((tier, label), offset)| (*offset, *tier, label))
        .collect();
    hub.sort_unstable();
    hub.into_iter()
        .flat_map(|(_, tier, label)| {
            let tier = &model.group_chain[tier];
            tier.group_effect_ids
                .iter()
                .map(move |id| format!("{}[{} = {label}]", id.0, tier.covariate.0))
        })
        .collect()
}

/// One block per top-level unit of `population_group_chain_laplace_nll_closure`:
/// `[hub; eta_1; ..; eta_m]`, the hub holding one slot per distinct `(tier, instance)`.
pub fn group_chain_block_curvatures(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    closures: &[GroupChainLaplaceClosure],
) -> Vec<BlockCurvature> {
    let subjects = subject_index(population);
    let layout = resolve_group_membership(model, population).map(|membership| {
        let units = group_chain_units(model, &membership);
        (membership, units)
    });
    mantra_exec::map(mantra_exec::Axis::Group, closures, |closure| {
        let recomputed = layout
            .as_ref()
            .map_err(|error| MantraError::Validation(error.to_string()))
            .and_then(|(membership, units)| {
                let unit = units
                    .iter()
                    .find(|unit| unit.root_label == closure.root_label)
                    .ok_or_else(|| {
                        MantraError::Validation(format!(
                            "the population has no group-chain unit {}",
                            closure.root_label
                        ))
                    })?;
                let members = members(&subjects, &unit.subject_ids)?;
                let curvature = group_chain_mode_curvature(
                    model,
                    unit,
                    &membership.subject_group_path,
                    &members,
                    &closure.mode,
                    policy.generic_ode_solver,
                )?;
                let mut labels = hub_labels(model, unit);
                for subject in &unit.subject_ids {
                    labels.extend(member_effect_labels(model, subject));
                }
                Ok((labels, curvature))
            });
        block(
            &closure.root_label,
            reported_log_determinant(
                closure.laplace_nll,
                closure.conditional_nll,
                closure.mode.len(),
            ),
            recomputed,
        )
    })
}
