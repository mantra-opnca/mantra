//! The reports of plans with an occasion-, period- or group-level random effect.

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::{MantraError, Result, SubjectId};

use super::residuals::refuse_subject_scored;
use super::{
    DiagnosticsProvenance, EpsilonShrinkage, EvaluationFailures, PopulationDiagnostics,
    SubjectEvaluationFailure, DIAGNOSTICS_REPORT_SCHEMA,
};
use crate::group_occasion_population::GroupFailure;

/// The subjects of `groups` as failures of this report: a group's joint evaluation loses all of
/// its members together.
fn group_failures(evaluated: usize, groups: &[GroupFailure]) -> Option<EvaluationFailures> {
    let subjects: Vec<_> = groups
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
        .collect();
    EvaluationFailures::of(evaluated + subjects.len(), subjects)
}

/// The failed subjects of an occasion-level evaluation.
fn occasion_failures(
    evaluation: &crate::occasion_population::OccasionPopulationEvaluation,
) -> Option<EvaluationFailures> {
    use crate::occasion_population::OccasionSubjectOutcome;
    let subjects = evaluation
        .subjects
        .iter()
        .filter_map(|outcome| match outcome {
            OccasionSubjectOutcome::Failed(failure) => Some(SubjectEvaluationFailure {
                subject: failure.subject.clone(),
                group: None,
                stage: None,
                reason: failure.message.clone(),
            }),
            OccasionSubjectOutcome::Evaluated(_) => None,
        })
        .collect();
    EvaluationFailures::of(evaluation.subjects.len(), subjects)
}

/// Computes occasion-level kappa shrinkage/EBE diagnostics for a model with an occasion-level
/// random-effect block (issue #52 Stage 4), embedded in the same [`PopulationDiagnostics`] report
/// shape [`compute_population_diagnostics`] returns for an eta-only model.
///
/// The eta-level sections (`eta_shrinkage`, `residuals`, `subjects`, `variability`,
/// `epsilon_shrinkage`) are left empty/placeholder here, never fabricated as real zeros —
/// `eta_level_diagnostics_computed: false` states this explicitly. Every occasion-block model also
/// carries exactly one subject-level block (`ExecutableModelPlan::compile()` requires it), so
/// building the real joint eta+kappa CWRES/leverage/NPDE formulas is possible in principle — the
/// sensitivity substrate exists
/// (`crate::occasion_execution::simulate_subject_occasion_aware_with_second_order_sensitivities`,
/// `crate::occasion_execution::conditional_nll_occasion_aware_joint_gradient_hessian`) — but
/// assembling the joint `V = J_eta Ω J_eta^T + J_kappa Π J_kappa^T + Σ` residual formula and an
/// NPDE simulator that also draws kappa is a new diagnostics algorithm, not schema/CLI wiring, and
/// stays out of scope here (the same judgment already applied to `fit_rtr`'s still-unwired
/// Π-metric).
pub fn compute_population_diagnostics_for_occasion_block(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    occasion_evaluation: &crate::occasion_population::OccasionPopulationEvaluation,
    request: &crate::occasion_diagnostics::OccasionDiagnosticsRequest,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<PopulationDiagnostics> {
    refuse_subject_scored(model, "compute_population_diagnostics_for_occasion_block")?;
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
            generic_ode_solver,
            request.enable_shash,
            None,
        )?;
    if !request.include_subject_detail {
        report.subjects.clear();
    }

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for an occasion-level model (issue #52 Stage 4); see \
                              eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition:
            "eta-level sections not computed for this occasion-block model; see kappa_shrinkage \
             and eta_level_diagnostics_computed (issue #52 Stage 4)"
                .into(),
        geometry_metric: "not computed for an occasion-level model (issue #52 Stage 4)".into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        // Not computed for an occasion-level model (see this function's doc comment) — `NaN`
        // rather than `0.0` so a consumer that ignores `eta_level_diagnostics_computed` cannot
        // mistake this for a measured "no shrinkage" result; `observation_count: 0` is the one
        // honestly true value here (no eta-level residual pass ran).
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        unavailable_variability: Vec::new(),
        unavailable_sections: Vec::new(),
        evaluation_failures: occasion_failures(occasion_evaluation),
        kappa_shrinkage: Some(report),
        // This function only ever runs on a model with no group-level block (the CLI's own
        // dispatch routes a group-bearing occasion model to
        // `compute_population_diagnostics_for_group_occasion_block` instead) — structurally
        // inapplicable here, not merely uncomputed.
        kappa_group_shrinkage: None,
        eta_level_diagnostics_computed: false,
        // `iov_lumped` and an occasion-level block are mutually exclusive on one compiled model
        // (issue #183 RQ-b); this path only ever runs on an occasion-block model.
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Computes group-level kappa shrinkage/EBE diagnostics for a model with a group-level random-
/// effect block and no occasion-level block (issue #81 axis 1 item C, phase C-xv), embedded in the
/// same [`PopulationDiagnostics`] report shape [`compute_population_diagnostics`] returns for an
/// eta-only model — mirroring [`compute_population_diagnostics_for_occasion_block`]'s own contract
/// one tier over: the eta-level sections are left empty/placeholder, never fabricated, with
/// `eta_level_diagnostics_computed: false` stating this explicitly.
pub fn compute_population_diagnostics_for_group_block(
    model: &ExecutableModelPlan,
    model_hash: &str,
    group_evaluation: &crate::group_occasion_population::GroupPopulationEvaluation,
    request: &crate::group_diagnostics::GroupDiagnosticsRequest,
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
            let solver = GenericOdeSolverPolicy::default();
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
                informativeness: group_informativeness(&group.members),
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

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for a group-level model (issue #81 axis 1 item C, \
                              phase C-xv); see eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition: "eta-level sections not computed for this group-block model; see \
             kappa_group_shrinkage and eta_level_diagnostics_computed (issue #81 axis 1 item C, \
             phase C-xv)"
            .into(),
        geometry_metric: "not computed for a group-level model (issue #81 axis 1 item C, phase \
                          C-xv)"
            .into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        unavailable_variability: Vec::new(),
        unavailable_sections: Vec::new(),
        evaluation_failures: group_failures(
            group_evaluation
                .groups
                .iter()
                .map(|g| g.members.len())
                .sum(),
            &group_evaluation.failures,
        ),
        kappa_shrinkage: None,
        kappa_group_shrinkage: Some(report),
        eta_level_diagnostics_computed: false,
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Computes both tiers' shrinkage/EBE diagnostics for a group+occasion(+period) model (issue #81
/// axis 1 item C, phase C-xv), embedded in the same [`PopulationDiagnostics`] report shape. The
/// occasion-tier report (`kappa_shrinkage`) is built by slicing each group member's own `[eta;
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
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<PopulationDiagnostics> {
    refuse_subject_scored(
        model,
        "compute_population_diagnostics_for_group_occasion_block",
    )?;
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
        occasion_subjects.push(
            crate::occasion_population::OccasionSubjectOutcome::Evaluated(Box::new(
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
            )),
        );
    }
    let synthetic_evaluation = crate::occasion_population::OccasionPopulationEvaluation {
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
            request.enable_shash,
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
                informativeness: group_informativeness(&group.members),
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

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for a group+occasion model (issue #81 axis 1 item C, \
                              phase C-xv); see eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition:
            "eta-level sections not computed for this group+occasion model; see kappa_shrinkage, \
             kappa_group_shrinkage, and eta_level_diagnostics_computed (issue #81 axis 1 item C, \
             phase C-xv)"
                .into(),
        geometry_metric: "not computed for a group+occasion model (issue #81 axis 1 item C, \
                          phase C-xv)"
            .into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        unavailable_variability: Vec::new(),
        unavailable_sections: Vec::new(),
        evaluation_failures: group_failures(
            evaluation.groups.iter().map(|g| g.members.len()).sum(),
            &evaluation.failures,
        ),
        kappa_shrinkage: Some(occasion_report),
        kappa_group_shrinkage: Some(group_report),
        eta_level_diagnostics_computed: false,
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Whether any of `members` has an included (observed or censored) record at all
/// ([`crate::group_diagnostics::GroupInformativeness`]'s own two-state contract — see that
/// module's doc comment for why the occasion tier's three-state key does not translate).
fn group_informativeness(
    members: &[SubjectEvents],
) -> crate::group_diagnostics::GroupInformativeness {
    let any_observed = members.iter().any(|subject| {
        subject
            .events
            .iter()
            .any(|record| matches!(record.event, mantra_data::EventKind::Observation { .. }))
    });
    if any_observed {
        crate::group_diagnostics::GroupInformativeness::DirectlyObserved
    } else {
        crate::group_diagnostics::GroupInformativeness::StructurallyNonInformative
    }
}
