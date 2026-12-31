//! The reports of plans with an occasion-, period- or group-level random effect: the sections every
//! report has, from each unit's joint conditional mode, and the shrinkage of the effects above and
//! below the subject.

use std::collections::BTreeMap;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, RuntimePolicy};
use mantra_types::{MantraError, Result, SubjectId};

use super::availability::Availability;
use super::joined::{settle, Beside, Joined, Request};
use super::single_level::DEFAULT_SEED;
use super::units::{Tiers, Unit};
use super::{
    DiagnosticsConfig, GroupTierShrinkage, PopulationDiagnostics, SubjectEvaluationFailure,
};
use crate::group_occasion_population::GroupFailure;
use crate::occasion_population::{OccasionPopulationEvaluation, OccasionSubjectOutcome};

/// The subjects of `groups` as failures of this report: a group's joint evaluation loses all of
/// its members together.
fn group_failures(groups: &[GroupFailure]) -> Vec<SubjectEvaluationFailure> {
    groups
        .iter()
        .flat_map(|group| {
            group
                .members
                .iter()
                .map(|subject| SubjectEvaluationFailure {
                    subject: subject.clone(),
                    group: Some(group.group_label.clone()),
                    stage: None,
                    reason: group.message.clone(),
                })
        })
        .collect()
}

/// The report of the evaluated `units`, by subject, with the shrinkage reports of the other tiers
/// in `beside`. `enable_shash` is the request document's; one in `config` takes its place.
fn report(
    model: &ExecutableModelPlan,
    model_hash: &str,
    units: &[Unit<'_>],
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
    enable_shash: Option<bool>,
    mut beside: Beside,
) -> Result<PopulationDiagnostics> {
    let config = DiagnosticsConfig {
        enable_shash: config.enable_shash.or(enable_shash),
        ..config.clone()
    };
    let available = Availability::of(model);
    available.check_request(model, &config)?;
    let request = Request {
        policy,
        config: &config,
        seed: config.npde_seed.unwrap_or(DEFAULT_SEED),
        available,
    };
    let evaluated: usize = units.iter().map(|unit| unit.members.len()).sum();
    beside.total_subjects = evaluated + beside.failures.len();
    let axis = if model.group_chain.is_empty() {
        mantra_exec::Axis::Subject
    } else {
        mantra_exec::Axis::Group
    };
    let outcomes = mantra_exec::map(axis, units, |unit| unit.sections(model, &request));
    let mut sections: Vec<_> = settle(
        outcomes,
        |index| {
            let unit = &units[index];
            (
                unit.group.map(str::to_string),
                unit.members.iter().map(|m| m.subject.clone()).collect(),
            )
        },
        policy,
        &mut beside.failures,
    )?
    .into_iter()
    .flatten()
    .collect();
    sections.sort_by(|left, right| left.diagnostic.subject.cmp(&right.diagnostic.subject));
    let run_shash = config.enable_shash.unwrap_or(sections.len() >= 10);
    Ok(Joined::of(model, sections, None, run_shash, &request)?
        .into_report(model, model_hash, &request, beside))
}

/// The report of a plan with an occasion-level block (issue #52 Stage 4, issue #512): the sections
/// [`super::compute_population_diagnostics`] gives an eta-only plan, linearized in each subject's
/// own and occasions' effects together, and the occasion effects' shrinkage in `kappa_shrinkage`.
#[allow(clippy::too_many_arguments)]
pub fn compute_population_diagnostics_for_occasion_block(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    occasion_evaluation: &OccasionPopulationEvaluation,
    request: &crate::occasion_diagnostics::OccasionDiagnosticsRequest,
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_occasion_block needs an occasion-level block \
             (issue #52); use compute_population_diagnostics for an eta-only model"
                .into(),
        ));
    }
    request.validate()?;

    let mut report =
        crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape(
            model,
            population,
            model_hash,
            occasion_evaluation,
            &request.candidates,
            policy.generic_ode_solver,
            config.enable_shash.or(request.enable_shash),
            None,
        )?;
    if !request.include_subject_detail {
        report.subjects.clear();
    }

    let population = crate::geometric::with_curve_knots(&model.model, population)?;
    let subjects: BTreeMap<&SubjectId, &SubjectEvents> = population
        .subjects
        .iter()
        .map(|subject| (&subject.subject, subject))
        .collect();
    let mut units = Vec::new();
    let mut failures = Vec::new();
    for outcome in &occasion_evaluation.subjects {
        match outcome {
            OccasionSubjectOutcome::Evaluated(evaluation) => {
                let subject = subjects.get(&evaluation.subject).copied().ok_or_else(|| {
                    MantraError::Validation(format!(
                        "the evaluation has subject {}, which the events do not",
                        evaluation.subject.0
                    ))
                })?;
                units.push(Unit {
                    group: None,
                    members: vec![subject],
                    schedules: vec![crate::occasions::build_subject_schedules_with_period(
                        model, subject,
                    )?],
                    mode: &evaluation.mode,
                    posterior_variance: &evaluation.posterior_variance,
                    tiers: None,
                });
            }
            OccasionSubjectOutcome::Failed(failure) => failures.push(SubjectEvaluationFailure {
                subject: failure.subject.clone(),
                group: None,
                stage: None,
                reason: failure.message.clone(),
            }),
        }
    }
    self::report(
        model,
        model_hash,
        &units,
        policy,
        config,
        request.enable_shash,
        Beside {
            failures,
            kappa_shrinkage: Some(report),
            ..Default::default()
        },
    )
}

/// The report of a plan with a group-level block and no occasion-level one (issue #81 axis 1,
/// issue #512): the sections of an eta-only plan, linearized in the effects of a group and of all
/// its members together, and the group effects' shrinkage in `kappa_group_shrinkage`.
pub fn compute_population_diagnostics_for_group_block(
    model: &ExecutableModelPlan,
    model_hash: &str,
    group_evaluation: &crate::group_occasion_population::GroupPopulationEvaluation,
    request: &crate::group_diagnostics::GroupDiagnosticsRequest,
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_block needs a group-level block (issue \
             #81 axis 1); use compute_population_diagnostics for an eta-only model"
                .into(),
        ));
    }
    request.validate()?;

    let group_dimension = model.group_dimension();
    let kappa_group_ids = &model.group_chain[0].group_effect_ids;
    let sigma_group = &model.group_chain[0].sigma_group;
    let compute_geometry_first = request
        .candidates
        .contains(&crate::group_diagnostics::GroupKappaShrinkageCandidate::GeometryFirst);

    let inputs: Result<Vec<_>> = group_evaluation
        .groups
        .iter()
        .map(|group| {
            let solver = policy.generic_ode_solver;
            let fisher_block: Box<dyn Fn() -> Result<Vec<Vec<f64>>>> = if compute_geometry_first {
                let members = group.members.clone();
                let mode = group.mode.clone();
                Box::new(move || {
                    let member_refs: Vec<&SubjectEvents> = members.iter().collect();
                    let (_, _, hessian) =
                        crate::group_execution::group_full_joint_gradient_hessian(
                            model,
                            &member_refs,
                            &mode,
                            solver,
                        )?;
                    let p = model.fixed_parameter_ids.len();
                    let r = model.residual_parameter_count();
                    let prefix = p + r;
                    Ok((0..group_dimension)
                        .map(|a| {
                            (0..group_dimension)
                                .map(|b| hessian[prefix + a][prefix + b])
                                .collect()
                        })
                        .collect())
                })
            } else {
                Box::new(|| {
                    Err(MantraError::Numerical(
                        "fisher_information_kappa_g_block called without GeometryFirst requested"
                            .into(),
                    ))
                })
            };
            Ok(crate::group_diagnostics::GroupModeInput {
                group_label: group.group_label.clone(),
                member_subjects: group.members.iter().map(|s| s.subject.clone()).collect(),
                informativeness: group_informativeness(group.members.iter()),
                kappa_group: group.mode[..group_dimension].to_vec(),
                kappa_group_posterior_variance: group.posterior_variance[..group_dimension]
                    .to_vec(),
                converged: group.converged,
                fisher_information_kappa_g_block: fisher_block,
            })
        })
        .collect();
    let mut report = crate::group_diagnostics::compute_group_population_diagnostics(
        model_hash,
        group_dimension,
        kappa_group_ids,
        sigma_group,
        inputs?,
        &request.candidates,
    )?;
    if !request.include_group_detail {
        report.groups.clear();
    }

    let units: Vec<Unit<'_>> = group_evaluation
        .groups
        .iter()
        .map(|group| Unit {
            group: Some(&group.group_label),
            members: group.members.iter().collect(),
            schedules: Vec::new(),
            mode: &group.mode,
            posterior_variance: &group.posterior_variance,
            tiers: None,
        })
        .collect();
    self::report(
        model,
        model_hash,
        &units,
        policy,
        config,
        None,
        Beside {
            failures: group_failures(&group_evaluation.failures),
            kappa_group_shrinkage: Some(report),
            ..Default::default()
        },
    )
}

/// The report of a plan with nested group tiers (issue #512): the sections of
/// [`compute_population_diagnostics_for_group_block`] from each top-level unit's joint mode, and one
/// group shrinkage report per tier in `group_tier_shrinkage`.
pub fn compute_population_diagnostics_for_group_chain(
    model: &ExecutableModelPlan,
    model_hash: &str,
    evaluation: &crate::group_occasion_population::GroupChainPopulationEvaluation,
    request: &crate::group_diagnostics::GroupDiagnosticsRequest,
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    request.validate()?;
    let paths = &evaluation.membership.subject_group_path;
    let mut group_tier_shrinkage = Vec::with_capacity(model.group_chain.len());
    for (tier, block) in model.group_chain.iter().enumerate() {
        let dimension = block.group_effect_ids.len();
        let mut inputs = Vec::new();
        for unit in &evaluation.units {
            for ((at, label), start) in &unit.unit.offsets {
                if *at != tier {
                    continue;
                }
                let members = || {
                    unit.members
                        .iter()
                        .filter(|member| paths[&member.subject][tier] == *label)
                };
                let places = *start..*start + dimension;
                let block_places = places.clone();
                inputs.push(crate::group_diagnostics::GroupModeInput {
                    group_label: label.clone(),
                    member_subjects: members().map(|member| member.subject.clone()).collect(),
                    informativeness: group_informativeness(members()),
                    kappa_group: unit.mode[places.clone()].to_vec(),
                    kappa_group_posterior_variance: unit.posterior_variance[places].to_vec(),
                    converged: unit.converged,
                    fisher_information_kappa_g_block: Box::new(move || {
                        let members: Vec<&SubjectEvents> = unit.members.iter().collect();
                        let (_, _, hessian) =
                            crate::group_chain_execution::group_chain_full_joint_gradient_hessian(
                                model,
                                &unit.unit,
                                paths,
                                &members,
                                &unit.mode,
                                policy.generic_ode_solver,
                            )?;
                        let prefix =
                            model.fixed_parameter_ids.len() + model.residual_parameter_count();
                        Ok(block_places
                            .clone()
                            .map(|a| {
                                block_places
                                    .clone()
                                    .map(|b| hessian[prefix + a][prefix + b])
                                    .collect()
                            })
                            .collect())
                    }),
                });
            }
        }
        let mut report = crate::group_diagnostics::compute_group_population_diagnostics(
            model_hash,
            dimension,
            &block.group_effect_ids,
            &block.sigma_group,
            inputs,
            &request.candidates,
        )?;
        if !request.include_group_detail {
            report.groups.clear();
        }
        group_tier_shrinkage.push(GroupTierShrinkage {
            covariate: block.covariate.clone(),
            shrinkage: report,
        });
    }
    let units: Vec<Unit<'_>> = evaluation
        .units
        .iter()
        .map(|unit| Unit {
            group: Some(&unit.unit.root_label),
            members: unit.members.iter().collect(),
            schedules: Vec::new(),
            mode: &unit.mode,
            posterior_variance: &unit.posterior_variance,
            tiers: Some(Tiers {
                layout: &unit.unit,
                membership: &evaluation.membership,
            }),
        })
        .collect();
    self::report(
        model,
        model_hash,
        &units,
        policy,
        config,
        None,
        Beside {
            failures: group_failures(&evaluation.failures),
            group_tier_shrinkage,
            ..Default::default()
        },
    )
}

/// The report of a plan with a group-level and an occasion-level block (issue #81 axis 1, issue
/// #512): the sections of an eta-only plan, linearized in the effects of a group, of all its members
/// and of their occasions together, and both other tiers' shrinkage. The occasion-tier report (`kappa_shrinkage`) is built by slicing each group member's own `[eta;
/// kappa_by_occasion(; period_by_occasion)]` sub-vector out of the group's joint mode/posterior
/// variance and feeding it through
/// [`crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape`] — the same
/// per-(subject, occasion-group) candidate logic an occasion-only model already uses, since that
/// function only ever reads `mode`/`posterior_variance`/`kappa_coordinate_provenance` off the
/// evaluation it is given, **except** for `KappaShrinkageCandidate::GeometryFirst`: when requested,
/// this function also supplies a group-aware Fisher-information override per member (sliced from
/// the group hub's own full joint Hessian, at the group's already-reported mode) rather than
/// letting the occasion-only path fall back to its own group-oblivious re-derivation — see
/// `compute_occasion_population_diagnostics_with_shape`'s own doc comment for the observed-vs-
/// expected caveat this override carries. The group-tier report (`kappa_group_shrinkage`) is
/// computed fresh by [`crate::group_diagnostics`].
pub fn compute_population_diagnostics_for_group_occasion_block(
    model: &ExecutableModelPlan,
    model_hash: &str,
    evaluation: &crate::group_occasion_population::GroupOccasionPopulationEvaluation,
    request: &crate::group_diagnostics::GroupOccasionDiagnosticsRequest,
    policy: &RuntimePolicy,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    let generic_ode_solver: GenericOdeSolverPolicy = policy.generic_ode_solver;
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_occasion_block needs a group-level block"
                .into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_occasion_block needs an occasion-level \
             block"
                .into(),
        ));
    }
    request.validate()?;

    let group_dimension = model.group_dimension();

    // ---- occasion tier: slice each member's own latent sub-vector, reuse the occasion-only path
    let mut ordered_members: Vec<(SubjectId, usize, usize)> = Vec::new(); // (subject, group_idx, member_idx)
    for (group_idx, group) in evaluation.groups.iter().enumerate() {
        for (member_idx, member) in group.members.iter().enumerate() {
            ordered_members.push((member.subject.clone(), group_idx, member_idx));
        }
    }
    ordered_members.sort_by(|left, right| left.0.cmp(&right.0));
    let mut occasion_subjects = Vec::with_capacity(ordered_members.len());
    for (subject, group_idx, member_idx) in &ordered_members {
        let group = &evaluation.groups[*group_idx];
        let widths: Vec<usize> = group
            .schedules
            .iter()
            .map(|schedule| crate::group_occasion_execution::member_latent_width(model, schedule))
            .collect();
        let offset: usize = group_dimension + widths[..*member_idx].iter().sum::<usize>();
        let width = widths[*member_idx];
        let mode = group.mode[offset..offset + width].to_vec();
        let posterior_variance = group.posterior_variance[offset..offset + width].to_vec();
        let (occasion_schedule, _) = &group.schedules[*member_idx];
        occasion_subjects.push(OccasionSubjectOutcome::Evaluated(Box::new(
            crate::occasion_population::OccasionSubjectEvaluation {
                subject: subject.clone(),
                group_count: occasion_schedule.group_count(),
                mode,
                posterior_variance,
                // The group hub's own joint Newton mode search screens/marginalizes nothing (see
                // `crate::group_diagnostics`'s own module doc comment) — every coordinate here was
                // freely searched, exactly like a plain `JointLaplace` occasion-only evaluation.
                kappa_coordinate_provenance: vec![
                    crate::occasion_execution::KappaCoordinateProvenance::Estimated;
                    width
                ],
                // Not read by `compute_occasion_population_diagnostics_with_shape` (it only
                // consults `mode`/`posterior_variance`/`kappa_coordinate_provenance` and
                // independently rebuilds each subject's own schedule) — placeholders, not
                // meaningful quantities for this composed report.
                conditional_nll: 0.0,
                laplace_nll: 0.0,
                hessian_log_determinant: None,
                iterations: 0,
                converged: group.converged,
                composed: None,
                objective_decomposition: None,
            },
        )));
    }
    let synthetic_evaluation = OccasionPopulationEvaluation {
        objective: None,
        total_subjects: occasion_subjects.len(),
        evaluated_subjects: occasion_subjects.len(),
        failed_subjects: 0,
        non_converged_subjects: 0,
        fallback_subjects: 0,
        estimated_carry_over_error_nats: 0.0,
        estimated_carry_over_error_nats_after_budget: 0.0,
        budget_reruns: 0,
        unestimated_block_subjects: 0,
        subjects: occasion_subjects,
        source: None,
        objective_decomposition: None,
    };
    let ordered_population = SegmentedPopulation {
        subjects: ordered_members
            .iter()
            .map(|(_, group_idx, member_idx)| {
                evaluation.groups[*group_idx].members[*member_idx].clone()
            })
            .collect(),
        total_records: 0,
        declarations: Default::default(),
    };
    // `KappaShrinkageCandidate::GeometryFirst` on the occasion tier of a group-bearing request
    // (issue #81 axis 1): the occasion-only path's own Fisher-information re-derivation
    // (`subject_occasion_aware_data_fisher_information`) is group-oblivious, so this tier is not
    // fed through it unmodified when `GeometryFirst` is requested. Instead, per group, the group
    // hub's own already-group-aware full joint Hessian
    // (`group_occasion_full_joint_gradient_hessian`, the same function the group tier's own
    // `GeometryFirst` closure below already re-evaluates) is computed once at the group's own
    // reported mode, and each member's own diagonal `[latent_i, latent_i]` block is sliced out at
    // its own offset — the same cumulative-width offsets `ordered_members`'s own loop above already
    // uses to slice `mode`/`posterior_variance` per member. This yields an **observed** Hessian
    // quantity (data-only, at the reported mode), not the Gauss-Newton **expected** Fisher
    // information the occasion-only kernel produces for a non-group-bearing request — see
    // `compute_occasion_population_diagnostics_with_shape`'s own doc comment for why these must
    // never be presented as numerically equivalent.
    let occasion_geometry_first_requested = request
        .occasion_candidates
        .contains(&crate::occasion_diagnostics::KappaShrinkageCandidate::GeometryFirst);
    let occasion_fisher_overrides: Option<std::collections::BTreeMap<SubjectId, Vec<Vec<f64>>>> =
        if occasion_geometry_first_requested {
            let theta_prefix = model.fixed_parameter_ids.len() + model.residual_parameter_count();
            let mut overrides = std::collections::BTreeMap::new();
            for group in &evaluation.groups {
                let member_refs: Vec<&SubjectEvents> = group.members.iter().collect();
                let (_, _, hessian) =
                    crate::group_occasion_execution::group_occasion_full_joint_gradient_hessian(
                        model,
                        &member_refs,
                        &group.schedules,
                        &group.mode,
                        generic_ode_solver,
                    )?;
                let widths: Vec<usize> = group
                    .schedules
                    .iter()
                    .map(|schedule| {
                        crate::group_occasion_execution::member_latent_width(model, schedule)
                    })
                    .collect();
                let mut member_offset = 0usize;
                for (member_idx, member) in group.members.iter().enumerate() {
                    let width = widths[member_idx];
                    let base = theta_prefix + group_dimension + member_offset;
                    let block = (0..width)
                        .map(|a| (0..width).map(|b| hessian[base + a][base + b]).collect())
                        .collect();
                    overrides.insert(member.subject.clone(), block);
                    member_offset += width;
                }
            }
            Some(overrides)
        } else {
            None
        };
    let mut occasion_report =
        crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape(
            model,
            &ordered_population,
            model_hash,
            &synthetic_evaluation,
            &request.occasion_candidates,
            generic_ode_solver,
            config.enable_shash.or(request.enable_shash),
            occasion_fisher_overrides.as_ref(),
        )?;
    if !request.include_subject_detail {
        occasion_report.subjects.clear();
    }

    // ---- group tier
    let kappa_group_ids = &model.group_chain[0].group_effect_ids;
    let sigma_group = &model.group_chain[0].sigma_group;
    let compute_geometry_first = request
        .group_candidates
        .contains(&crate::group_diagnostics::GroupKappaShrinkageCandidate::GeometryFirst);
    let group_inputs: Result<Vec<_>> = evaluation
        .groups
        .iter()
        .map(|group| {
            let solver = generic_ode_solver;
            let fisher_block: Box<dyn Fn() -> Result<Vec<Vec<f64>>>> = if compute_geometry_first {
                let members = group.members.clone();
                let schedules = group.schedules.clone();
                let mode = group.mode.clone();
                Box::new(move || {
                    let member_refs: Vec<&SubjectEvents> = members.iter().collect();
                    let (_, _, hessian) =
                        crate::group_occasion_execution::group_occasion_full_joint_gradient_hessian(
                            model,
                            &member_refs,
                            &schedules,
                            &mode,
                            solver,
                        )?;
                    let p = model.fixed_parameter_ids.len();
                    let r = model.residual_parameter_count();
                    let prefix = p + r;
                    Ok((0..group_dimension)
                        .map(|a| {
                            (0..group_dimension)
                                .map(|b| hessian[prefix + a][prefix + b])
                                .collect()
                        })
                        .collect())
                })
            } else {
                Box::new(|| {
                    Err(MantraError::Numerical(
                        "fisher_information_kappa_g_block called without GeometryFirst requested"
                            .into(),
                    ))
                })
            };
            Ok(crate::group_diagnostics::GroupModeInput {
                group_label: group.group_label.clone(),
                member_subjects: group.members.iter().map(|s| s.subject.clone()).collect(),
                informativeness: group_informativeness(group.members.iter()),
                kappa_group: group.mode[..group_dimension].to_vec(),
                kappa_group_posterior_variance: group.posterior_variance[..group_dimension]
                    .to_vec(),
                converged: group.converged,
                fisher_information_kappa_g_block: fisher_block,
            })
        })
        .collect();
    let mut group_report = crate::group_diagnostics::compute_group_population_diagnostics(
        model_hash,
        group_dimension,
        kappa_group_ids,
        sigma_group,
        group_inputs?,
        &request.group_candidates,
    )?;
    if !request.include_subject_detail {
        group_report.groups.clear();
    }

    let units: Vec<Unit<'_>> = evaluation
        .groups
        .iter()
        .map(|group| Unit {
            group: Some(&group.group_label),
            members: group.members.iter().collect(),
            schedules: group.schedules.clone(),
            mode: &group.mode,
            posterior_variance: &group.posterior_variance,
            tiers: None,
        })
        .collect();
    self::report(
        model,
        model_hash,
        &units,
        policy,
        config,
        request.enable_shash,
        Beside {
            failures: group_failures(&evaluation.failures),
            kappa_shrinkage: Some(occasion_report),
            kappa_group_shrinkage: Some(group_report),
            ..Default::default()
        },
    )
}

/// Whether any of `members` has an included (observed, censored or aggregate) record at all
/// ([`crate::group_diagnostics::GroupInformativeness`]'s own two-state contract — see that
/// module's doc comment for why the occasion tier's three-state key does not translate).
fn group_informativeness<'a>(
    mut members: impl Iterator<Item = &'a SubjectEvents>,
) -> crate::group_diagnostics::GroupInformativeness {
    let any_observed = members.any(|subject| {
        subject.events.iter().any(|record| {
            matches!(
                record.event,
                EventKind::Observation { .. }
                    | EventKind::CensoredObservation { .. }
                    | EventKind::AggregateObservation { .. }
            )
        })
    });
    if any_observed {
        crate::group_diagnostics::GroupInformativeness::DirectlyObserved
    } else {
        crate::group_diagnostics::GroupInformativeness::StructurallyNonInformative
    }
}
