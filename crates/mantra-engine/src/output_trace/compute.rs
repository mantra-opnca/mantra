//! Resolves an [`OutputTraceRequest`] against a compiled plan and evaluates it (issue #100).
//!
//! Every subject runs through its kernel once: each requested row becomes a runtime-only
//! `AnalysisProbe` placed in the subject's own event stream (record-relative for event rows, at
//! the boundary extremes for time rows), so state amounts and endpoint predictions come from the
//! same kernels as ordinary predictions. Quantities are then derived from those reads.
use mantra_types::math;

use super::report::*;
use super::request::*;
use crate::derived_metrics::probe::TrajectoryPoint;
use crate::derived_metrics::trajectory::LevelEffects;
use crate::group_occasion_population::GroupModesEvaluation;
use crate::occasion_population::OccasionPopulationEvaluation;
use crate::occasions::{SubjectOccasionSchedule, SubjectPeriodSchedule};
use crate::PopulationEvaluation;
use mantra_data::{
    canonical_hash, execution_order, scenario_fingerprint, AnalysisProbeSide, EventKind,
    EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_model::{DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::units::UnitSignature;
use mantra_types::{MantraError, Result, SemanticId, Unit};
use std::collections::{BTreeMap, BTreeSet};

/// Caller-supplied bindings that are not part of the request.
pub struct OutputTraceInputs<'a> {
    pub model_hash: String,
    pub event_fingerprint: String,
    pub solver: GenericOdeSolverPolicy,
    pub threads: usize,
    /// Required by the `conditional_modes` context and by subject/run quantities.
    pub evaluation: Option<EvaluationArtifact<'a>>,
}

/// The evaluation an evaluator-owned read is taken from: the plain population evaluation, the
/// occasion-aware one for a model with occasion-level effects, or the modes of a group-bearing
/// model.
#[derive(Clone, Copy)]
pub enum EvaluationData<'a> {
    Population(&'a PopulationEvaluation),
    Occasion(&'a OccasionPopulationEvaluation),
    Group(&'a GroupModesEvaluation),
}

impl<'a> From<&'a PopulationEvaluation> for EvaluationData<'a> {
    fn from(value: &'a PopulationEvaluation) -> Self {
        Self::Population(value)
    }
}

impl<'a> From<&'a OccasionPopulationEvaluation> for EvaluationData<'a> {
    fn from(value: &'a OccasionPopulationEvaluation) -> Self {
        Self::Occasion(value)
    }
}

impl<'a> From<&'a GroupModesEvaluation> for EvaluationData<'a> {
    fn from(value: &'a GroupModesEvaluation) -> Self {
        Self::Group(value)
    }
}

/// One subject's evaluator-owned values, read uniformly from any evaluation shape.
pub(crate) struct SubjectEntry<'a> {
    /// `[eta]` for a plain evaluation; `[eta; kappa...; period...]` with an occasion block.
    pub(crate) mode: &'a [f64],
    /// The modes of every group tier in group-chain order, for a group-bearing model.
    pub(crate) group: Option<Vec<f64>>,
    /// Objective terms an evaluation does not report are `None`, never recomputed.
    conditional_nll: Option<f64>,
    laplace_nll: Option<f64>,
    /// `None` for a group evaluation, or an occasion evaluation written before it was reported.
    hessian_log_determinant: Option<f64>,
    iterations: usize,
    pub(crate) converged: bool,
}

impl EvaluationData<'_> {
    pub(crate) fn subject(
        &self,
        plan: &ExecutableModelPlan,
        subject: &str,
    ) -> Result<Option<SubjectEntry<'_>>> {
        Ok(match self {
            Self::Population(evaluation) => evaluation
                .subjects
                .iter()
                .find(|s| s.subject.0 == subject)
                .map(|s| SubjectEntry {
                    mode: &s.eta,
                    group: None,
                    conditional_nll: Some(s.conditional_nll),
                    laplace_nll: Some(s.laplace_nll),
                    hessian_log_determinant: Some(s.hessian_log_determinant),
                    iterations: s.iterations,
                    converged: s.converged,
                }),
            Self::Occasion(evaluation) => {
                evaluation
                    .subjects
                    .iter()
                    .find_map(|outcome| match outcome {
                        crate::occasion_population::OccasionSubjectOutcome::Evaluated(e)
                            if e.subject.0 == subject =>
                        {
                            Some(SubjectEntry {
                                mode: &e.mode,
                                group: None,
                                conditional_nll: Some(e.conditional_nll),
                                laplace_nll: Some(e.laplace_nll),
                                hessian_log_determinant: e.hessian_log_determinant,
                                iterations: e.iterations,
                                converged: e.converged,
                            })
                        }
                        _ => None,
                    })
            }
            Self::Group(evaluation) => evaluation
                .groups
                .iter()
                .find_map(|g| {
                    let member = g.subjects.iter().find(|m| m.subject.0 == subject)?;
                    Some((g, member))
                })
                .map(|(g, m)| {
                    Ok::<_, MantraError>(SubjectEntry {
                        mode: &m.latent,
                        group: Some(g.group_effects_of(plan, m)?),
                        conditional_nll: None,
                        laplace_nll: None,
                        hessian_log_determinant: None,
                        iterations: g.iterations,
                        converged: g.converged,
                    })
                })
                .transpose()?,
        })
    }

    fn objective(&self) -> Option<f64> {
        match self {
            Self::Population(e) => e.objective,
            Self::Occasion(e) => e.objective,
            Self::Group(e) => e.objective,
        }
    }

    fn failed_subjects(&self) -> usize {
        match self {
            Self::Population(e) => e.failed_subjects,
            Self::Occasion(e) => e.failed_subjects,
            Self::Group(_) => 0,
        }
    }

    /// `0` converged, `1` unconverged, `2` partial success, `3` failed — the population status
    /// order, derived for an occasion or group evaluation from its own counts.
    fn status_code(&self) -> f64 {
        match self {
            Self::Population(e) => match e.status {
                crate::PopulationStatus::Converged => 0.0,
                crate::PopulationStatus::Unconverged => 1.0,
                crate::PopulationStatus::PartialSuccess => 2.0,
                crate::PopulationStatus::Failed => 3.0,
            },
            Self::Group(e) => {
                if e.groups.iter().all(|g| g.converged) {
                    0.0
                } else {
                    1.0
                }
            }
            Self::Occasion(e) => {
                if e.evaluated_subjects == 0 {
                    3.0
                } else if e.failed_subjects > 0 {
                    2.0
                } else if e.non_converged_subjects > 0 {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

pub struct EvaluationArtifact<'a> {
    pub evaluation: EvaluationData<'a>,
    pub model_hash: Option<String>,
    pub event_fingerprint: Option<String>,
}

type Ty = Option<UnitSignature>;

/// A request resolved against a plan: indices, units and the quantity evaluation order.
struct Resolved {
    /// Evaluation order over `row_quantities` (dependencies first).
    order: Vec<usize>,
    /// Unit symbol to print per quantity: the declared one, else the model's own.
    symbols: Vec<Option<String>>,
    /// Endpoint indices that must be probed.
    endpoints: Vec<usize>,
}

fn validation(message: impl Into<String>) -> MantraError {
    MantraError::Validation(message.into())
}

/// The level a declared random effect lives at, or `None` for an undeclared id.
fn effect_level(plan: &ExecutableModelPlan, id: &SemanticId) -> Option<LatentLevel> {
    if plan.eta_ids.contains(id) {
        Some(LatentLevel::Subject)
    } else if plan
        .occasion_block
        .as_ref()
        .is_some_and(|b| b.kappa_ids.contains(id))
    {
        Some(LatentLevel::Occasion)
    } else if plan
        .period_block
        .as_ref()
        .is_some_and(|b| b.kappa_ids.contains(id))
    {
        Some(LatentLevel::Period)
    } else if plan
        .group_chain
        .iter()
        .any(|tier| tier.group_effect_ids.contains(id))
    {
        Some(LatentLevel::Group)
    } else {
        None
    }
}

/// The latent structures a trace can execute: subject-level effects on every kernel, occasion and
/// period levels (with a group vector supplied alongside) on the kernels occasion-aware execution
/// implements, and `iov_lumped` etas on the same closed-form kernels. Everything else is an
/// explicit rejection rather than a partial read.
fn validate_structure(plan: &ExecutableModelPlan) -> Result<()> {
    crate::reject_unassigned_mixture_class(plan, "output traces")?;
    if plan.occasion_block.is_some() {
        crate::occasion_execution::require_value_kernel(plan)?;
    }
    if !plan.iov_lumped.is_empty()
        && !matches!(
            plan.kernel,
            crate::CompiledComponent::OneCompartmentLinear(_)
        )
        && !crate::occasion_kernel_loops::covers(plan)
    {
        return Err(MantraError::Unsupported(
            "output traces execute iov_lumped models on the one-compartment analytical, \
Michaelis-Menten, zero-order, mammillary and matrix-exponential kernels, the kernels lumped-eta \
execution implements"
                .into(),
        ));
    }
    Ok(())
}

pub fn compute_output_traces(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
) -> Result<OutputTraceReport> {
    let resolved = validate(plan, request, inputs)?;
    let mut rows = Vec::new();
    let mut subject_values = Vec::new();
    let mut failures = Vec::new();
    let mut requested = 0usize;
    let mut failed_rows = 0usize;
    let mut failed_subjects = 0usize;
    // Subjects are independent, so they run on the requested number of threads; the ordered
    // collect keeps rows, failures and counts in population order, hence identical for every
    // thread count.
    let per_subject = |subject: &SubjectEvents| {
        expand_schedule(subject, &request.schedule).map(|specs| {
            let outcome = evaluate_subject(plan, subject, &specs, request, &resolved, inputs);
            (specs, outcome)
        })
    };
    let evaluated: Vec<_> = if inputs.threads > 1 {
        mantra_exec::scope(Some(inputs.threads), || {
            mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                per_subject,
            )
        })?
    } else {
        population.subjects.iter().map(per_subject).collect()
    };
    for (subject, evaluated) in population.subjects.iter().zip(evaluated) {
        let (specs, outcome) = evaluated?;
        requested += specs.len();
        match outcome {
            Ok(values) => {
                for (spec, (row_values, identity)) in specs.iter().zip(values) {
                    failed_rows +=
                        usize::from(row_values.iter().any(|v| v.status == ValueStatus::Failed));
                    rows.push(spec.to_row(&subject.subject.0, row_values, identity));
                }
            }
            Err(error) => {
                failed_subjects += 1;
                failed_rows += specs.len();
                failures.push(OutputTraceFailure {
                    subject: subject.subject.0.clone(),
                    message: error.to_string(),
                });
                for spec in &specs {
                    let values = request
                        .row_quantities
                        .iter()
                        .map(|q| QuantityValue {
                            id: q.id.clone(),
                            status: ValueStatus::Failed,
                            value: None,
                            unit: q.unit.clone(),
                            reason: Some(error.to_string()),
                        })
                        .collect();
                    rows.push(spec.to_row(&subject.subject.0, values, RowIdentity::default()));
                }
            }
        }
        if !request.subject_quantities.is_empty() {
            subject_values.push(SubjectValues {
                subject: subject.subject.0.clone(),
                values: subject_quantity_values(plan, request, inputs, &subject.subject.0)?,
            });
        }
    }
    let run_values = run_quantity_values(request, inputs);
    Ok(OutputTraceReport {
        schema_version: OUTPUT_TRACE_REPORT_SCHEMA.into(),
        model_id: plan.model.id.clone(),
        model_hash: inputs.model_hash.clone(),
        event_fingerprint: inputs.event_fingerprint.clone(),
        scenario_fingerprint: scenario_fingerprint(population)?,
        request_hash: canonical_hash(request)?,
        request: request.clone(),
        provenance: OutputTraceProvenance {
            context: context_name(&request.context).into(),
            evaluation_model_hash: inputs
                .evaluation
                .as_ref()
                .and_then(|e| e.model_hash.clone()),
            evaluation_event_fingerprint: inputs
                .evaluation
                .as_ref()
                .and_then(|e| e.event_fingerprint.clone()),
            solver: inputs.solver,
            threads: inputs.threads,
            approximations: approximations(plan, request),
            fit: None,
        },
        rows,
        subject_values,
        run_values,
        requested_rows: requested,
        failed_rows,
        failed_subjects,
        failures,
    })
}

/// Exact first-order sensitivities of every endpoint's prediction at each row of the request's
/// schedule (issue #65). The request carries a context and a schedule only: quantities are
/// derived reads and have no sensitivity here, so naming one is an explicit error rather than a
/// silently ignored field. Models with occasion, group or `iov_lumped` effects are rejected by the
/// first-order kernels' own guards.
pub fn compute_output_trace_sensitivities(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
) -> Result<TraceSensitivityReport> {
    if !request.row_quantities.is_empty()
        || !request.subject_quantities.is_empty()
        || !request.run_quantities.is_empty()
    {
        return Err(validation(
            "a trace sensitivity request takes a context and a schedule only; quantities are not \
             differentiated",
        ));
    }
    validate(plan, request, inputs)?;
    let endpoint_ids: Vec<SemanticId> = plan.endpoints.iter().map(|e| e.id.clone()).collect();
    let per_subject = |subject: &SubjectEvents| {
        expand_schedule(subject, &request.schedule).map(|specs| {
            let outcome = sensitivity_rows(plan, subject, &specs, &endpoint_ids, request, inputs);
            (specs, outcome)
        })
    };
    let evaluated: Vec<_> = if inputs.threads > 1 {
        mantra_exec::scope(Some(inputs.threads), || {
            mantra_exec::map(
                mantra_exec::Axis::Subject,
                &population.subjects,
                per_subject,
            )
        })?
    } else {
        population.subjects.iter().map(per_subject).collect()
    };
    let (mut rows, mut failures) = (Vec::new(), Vec::new());
    let (mut requested, mut failed_rows, mut failed_subjects) = (0usize, 0usize, 0usize);
    for (subject, evaluated) in population.subjects.iter().zip(evaluated) {
        let (specs, outcome) = evaluated?;
        requested += specs.len() * endpoint_ids.len();
        match outcome {
            Ok(subject_rows) => {
                failed_rows += subject_rows
                    .iter()
                    .filter(|r| r.status != ValueStatus::Ok)
                    .count();
                rows.extend(subject_rows);
            }
            Err(error) => {
                failed_subjects += 1;
                failed_rows += specs.len() * endpoint_ids.len();
                failures.push(OutputTraceFailure {
                    subject: subject.subject.0.clone(),
                    message: error.to_string(),
                });
                for spec in &specs {
                    for endpoint in &endpoint_ids {
                        rows.push(sensitivity_row(
                            spec,
                            &subject.subject.0,
                            endpoint,
                            ValueStatus::Failed,
                            None,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            RowIdentity::default(),
                            Some(error.to_string()),
                        ));
                    }
                }
            }
        }
    }
    Ok(TraceSensitivityReport {
        schema_version: TRACE_SENSITIVITY_REPORT_SCHEMA.into(),
        model_id: plan.model.id.clone(),
        model_hash: inputs.model_hash.clone(),
        event_fingerprint: inputs.event_fingerprint.clone(),
        request_hash: canonical_hash(request)?,
        request: request.clone(),
        fixed_parameters: plan.fixed_parameter_ids.clone(),
        eta_ids: plan.eta_ids.clone(),
        rows,
        requested_rows: requested,
        failed_rows,
        failed_subjects,
        failures,
    })
}

#[allow(clippy::too_many_arguments)]
fn sensitivity_row(
    spec: &RowSpec,
    subject: &str,
    endpoint: &SemanticId,
    status: ValueStatus,
    value: Option<f64>,
    fixed_log_derivatives: Vec<f64>,
    eta_derivatives: Vec<f64>,
    latent_derivatives: Vec<LatentDerivative>,
    identity: RowIdentity,
    reason: Option<String>,
) -> TraceSensitivityRow {
    TraceSensitivityRow {
        subject: subject.into(),
        time: spec.time,
        origin: spec.origin,
        requested_row: spec.requested_row,
        side: spec.side,
        source_row: spec.source_row,
        order: spec.order,
        event_kind: spec.event_kind.clone(),
        endpoint: endpoint.clone(),
        status,
        value,
        fixed_log_derivatives,
        eta_derivatives,
        latent_derivatives,
        occasion_group: identity.occasion_group,
        occasion: identity.occasion,
        period_group: identity.period_group,
        reason,
    }
}

/// The non-subject latent coordinates of a sensitivity pass, in gradient order after the eta block:
/// every occasion group's kappas, every period group's kappas, then the subject's group effects.
fn latent_layout(
    plan: &ExecutableModelPlan,
    structure: &Structure,
) -> Vec<(LatentLevel, SemanticId, Option<usize>)> {
    let mut layout = Vec::new();
    if let Some(block) = &plan.occasion_block {
        for group in 0..structure.schedule.group_count() {
            for id in &block.kappa_ids {
                layout.push((LatentLevel::Occasion, id.clone(), Some(group)));
            }
        }
    }
    if let (Some(block), Some(schedule)) = (&plan.period_block, &structure.period_schedule) {
        for group in 0..schedule.group_count() {
            for id in &block.kappa_ids {
                layout.push((LatentLevel::Period, id.clone(), Some(group)));
            }
        }
    }
    for tier in &plan.group_chain {
        for id in &tier.group_effect_ids {
            layout.push((LatentLevel::Group, id.clone(), None));
        }
    }
    layout
}

fn latent_layout_group_only(
    plan: &ExecutableModelPlan,
) -> Vec<(LatentLevel, SemanticId, Option<usize>)> {
    plan.group_chain
        .iter()
        .flat_map(|tier| tier.group_effect_ids.iter())
        .map(|id| (LatentLevel::Group, id.clone(), None))
        .collect()
}

fn sensitivity_rows(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    specs: &[RowSpec],
    endpoint_ids: &[SemanticId],
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
) -> Result<Vec<TraceSensitivityRow>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    // The cell of a FREM model's categorical covariates is the recorded one (issue #512).
    let cell = crate::frem::recorded_cell(plan, subject)?;
    let plan = cell.as_ref();
    let supplied = supplied_for(plan, request, inputs, &subject.subject.0)?;
    let (stream, probe_ids, positions) = build_stream(subject, specs, endpoint_ids);
    // The structure that owns the model's latents answers every probe, as in `evaluate_subject`;
    // the gradient is `[fixed_log; eta; <layout>]`.
    let mut layout: Vec<(LatentLevel, SemanticId, Option<usize>)> = Vec::new();
    let mut structure: Option<Structure> = None;
    let mut lumped_schedule: Option<SubjectOccasionSchedule> = None;
    let points = if plan.occasion_block.is_some() {
        let bound_stream = crate::covariates::bind_subject_covariates(plan, &stream)?;
        let execution_plan = bound_stream.as_ref().unwrap_or(plan);
        let resolved_structure = structure_for(plan, &stream, &supplied)?;
        let points = crate::occasion_execution::evaluate_probes_occasion_aware_with_sensitivities(
            execution_plan,
            &stream,
            &resolved_structure.schedule,
            resolved_structure.period_schedule.as_ref(),
            &resolved_structure.latent,
            &resolved_structure.group,
            inputs.solver,
        )?;
        layout = latent_layout(plan, &resolved_structure);
        structure = Some(resolved_structure);
        points
    } else if !plan.group_chain.is_empty() {
        let group = group_vector_for(plan, &supplied)?;
        layout = latent_layout_group_only(plan);
        crate::evaluate_probes_with_group_sensitivities(
            plan,
            &stream,
            &supplied.eta,
            &group,
            inputs.solver,
        )?
    } else if !plan.iov_lumped.is_empty() {
        let bound_stream = crate::covariates::bind_subject_covariates(plan, &stream)?;
        let execution_plan = bound_stream.as_ref().unwrap_or(plan);
        lumped_schedule = Some(crate::iov_lumped::resolve_iov_lumped_schedule(
            &plan.iov_lumped[0],
            &stream,
        )?);
        crate::iov_lumped::evaluate_probes_iov_lumped_with_sensitivities(
            execution_plan,
            &stream,
            &supplied.eta,
        )?
    } else {
        crate::evaluate_probes_with_sensitivities(plan, &stream, &supplied.eta, inputs.solver)?
    };
    if points.len() != probe_ids.len() {
        return Err(MantraError::Numerical(format!(
            "output trace sensitivities returned {} reads for {} requested probes",
            points.len(),
            probe_ids.len()
        )));
    }
    let p = plan.fixed_parameter_ids.len();
    let q = plan.eta_ids.len();
    let width = p + q + layout.len();
    let mut by_id: BTreeMap<(usize, usize), TrajectoryPoint> =
        probe_ids.into_iter().zip(points).collect();
    let in_force = crate::occasions::positions_in_force(plan, &stream)?;
    let mut rows = Vec::with_capacity(specs.len() * endpoint_ids.len());
    for (row, spec) in specs.iter().enumerate() {
        let position = in_force[positions[&(row, 0)]];
        let identity = match (&structure, &lumped_schedule) {
            (Some(st), _) => RowIdentity {
                occasion_group: Some(st.schedule.record_group[position]),
                occasion: Some(st.schedule.record_occasion[position]),
                period_group: st
                    .period_schedule
                    .as_ref()
                    .map(|ps| ps.record_period_group[position]),
            },
            (None, Some(schedule)) => RowIdentity {
                occasion_group: Some(schedule.record_group[position]),
                occasion: Some(schedule.record_occasion[position]),
                period_group: None,
            },
            (None, None) => RowIdentity::default(),
        };
        for (ep, endpoint) in endpoint_ids.iter().enumerate() {
            let point = by_id.remove(&(row, ep)).ok_or_else(|| {
                MantraError::Numerical("a requested probe was not answered".into())
            })?;
            let finite = point.value.is_finite()
                && point.gradient.len() == width
                && point.gradient.iter().all(|g| g.is_finite());
            rows.push(if finite {
                let latent = layout
                    .iter()
                    .zip(&point.gradient[p + q..])
                    .map(|((level, effect, index), derivative)| LatentDerivative {
                        level: *level,
                        effect: effect.clone(),
                        index: *index,
                        derivative: *derivative,
                    })
                    .collect();
                sensitivity_row(
                    spec,
                    &subject.subject.0,
                    endpoint,
                    ValueStatus::Ok,
                    Some(point.value),
                    point.gradient[..p].to_vec(),
                    point.gradient[p..p + q].to_vec(),
                    latent,
                    identity,
                    None,
                )
            } else {
                sensitivity_row(
                    spec,
                    &subject.subject.0,
                    endpoint,
                    ValueStatus::NonFinite,
                    Some(point.value).filter(|v| v.is_finite()),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    identity,
                    Some(if point.gradient.len() == width {
                        "a prediction or sensitivity is not finite".into()
                    } else {
                        format!(
                            "the read carries {} derivative coordinates, expected {width}",
                            point.gradient.len()
                        )
                    }),
                )
            });
        }
    }
    Ok(rows)
}

/// Named approximations a report carries rather than hides. A closed-form kernel has no
/// continuously-varying-coefficient solution, so a smooth-imputed covariate is resampled at the
/// event times of the stream actually executed (ordinary execution: the subject's own events; a
/// trace: those plus every requested probe). `generic_ode` evaluates it continuously.
fn approximations(plan: &ExecutableModelPlan, request: &OutputTraceRequest) -> Vec<String> {
    let reads_kernel = request.row_quantities.iter().any(|q| {
        matches!(
            q.source,
            RowSource::State { .. }
                | RowSource::EndpointPrediction { .. }
                | RowSource::RecordLogLikelihood { .. }
        )
    });
    let closed_form = !matches!(plan.kernel, crate::CompiledComponent::GenericOde(_));
    if reads_kernel && closed_form && crate::covariates::has_smooth_series_covariate(plan) {
        vec!["smooth_covariate_resampled_at_executed_event_times".into()]
    } else {
        Vec::new()
    }
}

fn context_name(context: &TraceContext) -> &'static str {
    match context {
        TraceContext::TypicalForSubject => "typical_for_subject",
        TraceContext::ExplicitLatents { .. } => "explicit_latents",
        TraceContext::ConditionalModes { .. } => "conditional_modes",
    }
}

fn unit_ty(unit: &Unit) -> Result<Ty> {
    Ok(Some(unit.signature()?))
}

fn parse_declared(symbol: &str) -> Result<UnitSignature> {
    Unit::new(symbol)?.signature()
}

// ---------------------------------------------------------------- validation

fn validate(
    plan: &ExecutableModelPlan,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
) -> Result<Resolved> {
    if request.schema_version != OUTPUT_TRACE_REQUEST_SCHEMA {
        return Err(validation(format!(
            "unsupported output-trace request schema_version `{}`; expected `{OUTPUT_TRACE_REQUEST_SCHEMA}`",
            request.schema_version
        )));
    }
    validate_structure(plan)?;
    validate_schedule(&request.schedule, plan)?;
    match &request.context {
        TraceContext::TypicalForSubject => {}
        TraceContext::ExplicitLatents { subjects } => {
            for entry in subjects {
                for value in &entry.values {
                    match effect_level(plan, &value.effect) {
                        None => {
                            return Err(validation(format!(
                                "explicit latent names unknown random effect `{}`",
                                value.effect.0
                            )))
                        }
                        Some(level) if level != value.level => {
                            return Err(validation(format!(
                            "explicit latent `{}` is a {:?}-level effect but is supplied as {:?}",
                            value.effect.0, level, value.level
                        )))
                        }
                        Some(_) => {}
                    }
                    let indexed =
                        matches!(value.level, LatentLevel::Occasion | LatentLevel::Period);
                    if indexed != value.index.is_some() {
                        return Err(validation(format!(
                            "explicit latent `{}`: an index is required for occasion and period \
                             levels (the subject's occasion or period group) and forbidden otherwise",
                            value.effect.0
                        )));
                    }
                    if !value.value.is_finite() {
                        return Err(validation("explicit latent values must be finite"));
                    }
                }
            }
        }
        TraceContext::ConditionalModes { .. } => {
            if inputs.evaluation.is_none() {
                return Err(validation(
                    "context `conditional_modes` needs a population evaluation or fit result \
                     supplied beside the request",
                ));
            }
        }
    }
    if (!request.subject_quantities.is_empty() || !request.run_quantities.is_empty())
        && !matches!(request.context, TraceContext::ConditionalModes { .. })
    {
        return Err(validation(
            "subject and run quantities are evaluator-owned: they need context \
             `conditional_modes` and a compatible evaluation source; they are never recomputed",
        ));
    }
    if let Some(artifact) = &inputs.evaluation {
        if let Some(hash) = &artifact.model_hash {
            if *hash != inputs.model_hash {
                return Err(validation(
                    "the supplied evaluation was produced from a different model hash",
                ));
            }
        }
        if let Some(fingerprint) = &artifact.event_fingerprint {
            if *fingerprint != inputs.event_fingerprint {
                return Err(validation(
                    "the supplied evaluation was produced from a different event fingerprint",
                ));
            }
        }
    }

    let mut seen = BTreeSet::new();
    let ids = request
        .row_quantities
        .iter()
        .map(|q| &q.id)
        .chain(request.subject_quantities.iter().map(|q| &q.id))
        .chain(request.run_quantities.iter().map(|q| &q.id));
    for id in ids {
        if !seen.insert(id.clone()) {
            return Err(validation(format!("duplicate quantity id `{}`", id.0)));
        }
    }
    let has_event_rows = schedule_has_events(&request.schedule);
    let state_names = plan.kernel.state_read_names();
    let index_of: BTreeMap<&SemanticId, usize> = request
        .row_quantities
        .iter()
        .enumerate()
        .map(|(i, q)| (&q.id, i))
        .collect();
    let mut endpoints: BTreeSet<usize> = BTreeSet::from([0usize]);
    let mut units: Vec<Ty> = vec![None; request.row_quantities.len()];
    let mut source_units: Vec<Ty> = vec![None; request.row_quantities.len()];
    for (i, quantity) in request.row_quantities.iter().enumerate() {
        source_units[i] = match &quantity.source {
            RowSource::State { compartment } => {
                if !state_names.contains(&compartment.0) {
                    return Err(validation(format!(
                        "quantity `{}` reads state `{}`, which the component does not expose \
                         (readable: {})",
                        quantity.id.0,
                        compartment.0,
                        state_names.join(", ")
                    )));
                }
                None
            }
            RowSource::EndpointPrediction { endpoint } => {
                let index = plan.endpoint_index(Some(endpoint))?;
                endpoints.insert(index);
                match &plan.model.endpoints[index].unit {
                    Some(unit) => unit_ty(unit)?,
                    None => None,
                }
            }
            RowSource::PopulationParameter { parameter } => {
                match plan.model.parameters.iter().find(|p| p.id == *parameter) {
                    Some(p) => unit_ty(&p.unit)?,
                    None => {
                        return Err(validation(format!(
                            "quantity `{}` names unknown population parameter `{}`",
                            quantity.id.0, parameter.0
                        )))
                    }
                }
            }
            RowSource::RandomEffect { effect, level } => {
                match (effect_level(plan, effect), level) {
                    (None, _) => {
                        return Err(validation(format!(
                            "quantity `{}` names unknown random effect `{}`",
                            quantity.id.0, effect.0
                        )))
                    }
                    (Some(actual), Some(asked)) if actual != *asked => {
                        return Err(validation(format!(
                            "quantity `{}`: `{}` is a {:?}-level effect, not {:?}",
                            quantity.id.0, effect.0, actual, asked
                        )))
                    }
                    _ => {}
                }
                None
            }
            RowSource::IndividualParameter { parameter } => {
                match plan
                    .model
                    .individual_parameters
                    .iter()
                    .find(|p| p.id == *parameter)
                {
                    Some(p) => unit_ty(&p.unit)?,
                    None => {
                        return Err(validation(format!(
                            "quantity `{}` names unknown individual parameter `{}`",
                            quantity.id.0, parameter.0
                        )))
                    }
                }
            }
            RowSource::RecordLogLikelihood { endpoint } => {
                if !has_event_rows {
                    return Err(validation(format!(
                        "quantity `{}` (record_log_likelihood) needs at least one event schedule: \
                         it is defined only for a selected observation-class source record",
                        quantity.id.0
                    )));
                }
                let index = plan.endpoint_index(Some(endpoint))?;
                if crate::hidden_markov::is_subject_scored(plan.endpoint_residual(index)) {
                    return Err(validation(format!(
                        "quantity `{}` asks for a record log-likelihood on endpoint `{}`, whose \
                         {} is scored with its subject and has no term of one record alone",
                        quantity.id.0,
                        endpoint.0,
                        crate::hidden_markov::kind(plan.endpoint_residual(index))
                    )));
                }
                None
            }
            RowSource::Expression { .. } => None,
            RowSource::ComponentFlow { flow } => {
                super::derived::validate_flow(&plan.kernel, flow).map_err(|reason| {
                    validation(format!(
                        "quantity `{}` (component_flow): {reason}",
                        quantity.id.0
                    ))
                })?;
                None
            }
            RowSource::ResidualScale { endpoint, form } => {
                let index = plan.endpoint_index(Some(endpoint))?;
                match plan.endpoint_residual(index) {
                    mantra_model::ResidualError::Additive { .. }
                    | mantra_model::ResidualError::Proportional { .. }
                    | mantra_model::ResidualError::Combined { .. }
                    | mantra_model::ResidualError::Power { .. }
                    | mantra_model::ResidualError::CombinedSd { .. }
                    | mantra_model::ResidualError::LogNormal { .. } => {}
                    residual if crate::hidden_markov::is_subject_scored(residual) => {
                        return Err(validation(format!(
                            "quantity `{}` (residual_scale) on endpoint `{}`: a {} is scored with \
                             its subject and has no per-record residual scale",
                            quantity.id.0,
                            endpoint.0,
                            crate::hidden_markov::kind(residual)
                        )))
                    }
                    _ => {
                        return Err(validation(format!(
                            "quantity `{}` (residual_scale) on endpoint `{}`: only the built-in \
                             normal-family error models declare a per-record residual scale; a \
                             custom likelihood has none",
                            quantity.id.0, endpoint.0
                        )))
                    }
                }
                endpoints.insert(index);
                match &plan.model.endpoints[index].unit {
                    Some(unit) => {
                        let sig = unit_ty(unit)?;
                        match (form, sig) {
                            (ResidualScaleForm::Variance, Some(sig)) => {
                                Some(sig.mul(&sig).map_err(|e| validation(e.to_string()))?)
                            }
                            (_, sig) => sig,
                        }
                    }
                    None => None,
                }
            }
            RowSource::ResidualParameter { parameter, form } => {
                match plan.model.parameters.iter().find(|p| p.id == *parameter) {
                    Some(p) if p.role == mantra_model::ParameterRole::Residual => {
                        let sig = unit_ty(&p.unit)?;
                        match (form, sig) {
                            (mantra_model::SigmaForm::Variance, Some(sig)) => {
                                Some(sig.mul(&sig).map_err(|e| validation(e.to_string()))?)
                            }
                            (_, sig) => sig,
                        }
                    }
                    Some(_) => {
                        return Err(validation(format!(
                            "quantity `{}` (residual_parameter): `{}` is not a residual \
                             parameter; read a structural one with `population_parameter`",
                            quantity.id.0, parameter.0
                        )))
                    }
                    None => {
                        return Err(validation(format!(
                            "quantity `{}` names unknown residual parameter `{}`",
                            quantity.id.0, parameter.0
                        )))
                    }
                }
            }
            RowSource::CovarianceCell {
                block,
                row,
                col,
                form,
            } => {
                covariance_cell(plan, block, row, col, *form).map_err(|reason| {
                    validation(format!(
                        "quantity `{}` (covariance_cell): {reason}",
                        quantity.id.0
                    ))
                })?;
                None
            }
            RowSource::CumulativeIntegral { endpoint, from } => {
                if let Some(from) = from {
                    if !from.is_finite() {
                        return Err(validation(format!(
                            "quantity `{}`: `from` must be finite",
                            quantity.id.0
                        )));
                    }
                }
                plan.endpoint_index(Some(endpoint))?;
                None
            }
        };
        units[i] = source_units[i].clone();
    }

    // Topological order over expression dependencies, with cycle and unknown-id checks.
    let mut order = Vec::new();
    let mut state = vec![0u8; request.row_quantities.len()];
    fn visit(
        i: usize,
        request: &OutputTraceRequest,
        index_of: &BTreeMap<&SemanticId, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<()> {
        match state[i] {
            2 => return Ok(()),
            1 => {
                return Err(validation(format!(
                    "output expression cycle through quantity `{}`",
                    request.row_quantities[i].id.0
                )))
            }
            _ => {}
        }
        state[i] = 1;
        if let RowSource::Expression { expression } = &request.row_quantities[i].source {
            let mut refs = Vec::new();
            collect_refs(expression, &mut refs);
            for id in refs {
                let Some(&j) = index_of.get(&id) else {
                    return Err(validation(format!(
                        "expression `{}` references unknown quantity id `{}`",
                        request.row_quantities[i].id.0, id.0
                    )));
                };
                visit(j, request, index_of, state, order)?;
            }
        }
        state[i] = 2;
        order.push(i);
        Ok(())
    }
    for i in 0..request.row_quantities.len() {
        visit(i, request, &index_of, &mut state, &mut order)?;
    }
    // Unit inference in dependency order.
    for &i in &order {
        if let RowSource::Expression { expression } = &request.row_quantities[i].source {
            units[i] = infer_unit(expression, &units, &index_of)?;
        }
        if let Some(declared) = &request.row_quantities[i].unit {
            let declared_sig = parse_declared(declared)?;
            if let Some(actual) = &units[i] {
                let factor = actual.factor_to(&declared_sig).map_err(|_| {
                    validation(format!(
                        "quantity `{}` declares unit `{declared}`, which is not the dimension of \
                         its source",
                        request.row_quantities[i].id.0
                    ))
                })?;
                if (factor - 1.0).abs() > 1e-9 {
                    return Err(validation(format!(
                        "quantity `{}` declares unit `{declared}`, which differs from its source \
                         unit by factor {factor}; scale explicitly with a multiply expression",
                        request.row_quantities[i].id.0
                    )));
                }
            }
            units[i] = Some(declared_sig);
        }
    }
    let symbols = request
        .row_quantities
        .iter()
        .map(|q| {
            q.unit.clone().or_else(|| match &q.source {
                RowSource::EndpointPrediction { endpoint } => plan
                    .model
                    .endpoints
                    .iter()
                    .find(|e| e.id == *endpoint)
                    .and_then(|e| e.unit.as_ref().map(|u| u.symbol.clone())),
                RowSource::PopulationParameter { parameter } => plan
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *parameter)
                    .map(|p| p.unit.symbol.clone()),
                RowSource::IndividualParameter { parameter } => plan
                    .model
                    .individual_parameters
                    .iter()
                    .find(|p| p.id == *parameter)
                    .map(|p| p.unit.symbol.clone()),
                RowSource::ResidualParameter {
                    parameter,
                    form: mantra_model::SigmaForm::Scale,
                } => plan
                    .model
                    .parameters
                    .iter()
                    .find(|p| p.id == *parameter)
                    .map(|p| p.unit.symbol.clone()),
                RowSource::ResidualScale {
                    endpoint,
                    form: ResidualScaleForm::StandardDeviation,
                } => plan
                    .model
                    .endpoints
                    .iter()
                    .find(|e| e.id == *endpoint)
                    .and_then(|e| e.unit.as_ref().map(|u| u.symbol.clone())),
                _ => None,
            })
        })
        .collect();
    Ok(Resolved {
        order,
        symbols,
        endpoints: endpoints.into_iter().collect(),
    })
}

/// One cell of a declared random-effect block's covariance in `form`, or why it cannot be read.
fn covariance_cell(
    plan: &ExecutableModelPlan,
    block: &SemanticId,
    row: &SemanticId,
    col: &SemanticId,
    form: mantra_model::OmegaForm,
) -> std::result::Result<f64, String> {
    let declared = plan
        .model
        .random_effects
        .iter()
        .find(|b| b.id == *block)
        .ok_or_else(|| format!("unknown random-effect block `{}`", block.0))?;
    let position = |effect: &SemanticId| {
        declared
            .effects
            .iter()
            .position(|e| e == effect)
            .ok_or_else(|| {
                format!(
                    "`{}` is not an effect of block `{}` (effects: {})",
                    effect.0,
                    block.0,
                    declared
                        .effects
                        .iter()
                        .map(|e| e.0.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    };
    let (i, j) = (position(row)?, position(col)?);
    mantra_model::omega_cell_value(&declared.covariance, i, j, form).map_err(|e| e.to_string())
}

fn collect_refs(expression: &OutputExpression, out: &mut Vec<SemanticId>) {
    use OutputExpression::*;
    match expression {
        Constant { .. } | Time => {}
        Quantity { id } => out.push(id.clone()),
        Add { args }
        | Subtract { args }
        | Multiply { args }
        | Divide { args }
        | Negate { args }
        | Abs { args }
        | Sqrt { args }
        | Exp { args }
        | Log { args }
        | Min { args }
        | Max { args } => args.iter().for_each(|a| collect_refs(a, out)),
    }
}

fn arity(expression: &OutputExpression) -> Option<(usize, usize)> {
    use OutputExpression::*;
    match expression {
        Negate { .. } | Abs { .. } | Sqrt { .. } | Exp { .. } | Log { .. } => Some((1, 1)),
        Subtract { .. } | Divide { .. } => Some((2, 2)),
        Add { .. } | Multiply { .. } | Min { .. } | Max { .. } => Some((2, usize::MAX)),
        _ => None,
    }
}

fn args_of(expression: &OutputExpression) -> &[OutputExpression] {
    use OutputExpression::*;
    match expression {
        Add { args }
        | Subtract { args }
        | Multiply { args }
        | Divide { args }
        | Negate { args }
        | Abs { args }
        | Sqrt { args }
        | Exp { args }
        | Log { args }
        | Min { args }
        | Max { args } => args,
        _ => &[],
    }
}

fn infer_unit(
    expression: &OutputExpression,
    units: &[Ty],
    index_of: &BTreeMap<&SemanticId, usize>,
) -> Result<Ty> {
    use OutputExpression::*;
    if let Some((lo, hi)) = arity(expression) {
        let n = args_of(expression).len();
        if n < lo || n > hi {
            return Err(validation(format!(
                "output expression operator has {n} arguments; expected {lo}..={}",
                if hi == usize::MAX {
                    "n".into()
                } else {
                    hi.to_string()
                }
            )));
        }
    }
    match expression {
        Constant { unit, .. } => match unit {
            Some(symbol) => Ok(Some(parse_declared(symbol)?)),
            None => Ok(None),
        },
        Time => Ok(None),
        Quantity { id } => Ok(units[index_of[id]].clone()),
        Add { args } | Subtract { args } | Min { args } | Max { args } => {
            let mut result: Ty = None;
            for arg in args {
                let ty = infer_unit(arg, units, index_of)?;
                match (&result, &ty) {
                    (Some(a), Some(b)) if !a.is_commensurable(b) => {
                        return Err(validation(
                            "output expression combines incompatible units (add/subtract/min/max \
                             need commensurable operands)",
                        ))
                    }
                    (None, Some(_)) => result = ty,
                    _ => {}
                }
            }
            Ok(result)
        }
        Multiply { args } | Divide { args } => {
            let mut tys = Vec::new();
            for arg in args {
                tys.push(infer_unit(arg, units, index_of)?);
            }
            if tys.iter().any(Option::is_none) {
                return Ok(None);
            }
            let mut iter = tys.into_iter().map(Option::unwrap);
            let mut acc = iter.next().unwrap();
            let divide = matches!(expression, Divide { .. });
            for next in iter {
                acc = if divide {
                    acc.div(&next)
                } else {
                    acc.mul(&next)
                }
                .map_err(|e| validation(e.to_string()))?;
            }
            Ok(Some(acc))
        }
        Negate { args } | Abs { args } => infer_unit(&args[0], units, index_of),
        Sqrt { args } => match infer_unit(&args[0], units, index_of)? {
            Some(sig) => Ok(Some(sig.sqrt().map_err(|e| validation(e.to_string()))?)),
            None => Ok(None),
        },
        Exp { args } | Log { args } => {
            if let Some(sig) = infer_unit(&args[0], units, index_of)? {
                if !sig.is_dimensionless() {
                    return Err(validation(
                        "exp/log need a dimensionless argument in an output expression",
                    ));
                }
            }
            Ok(Some(UnitSignature::dimensionless()))
        }
    }
}

fn validate_schedule(schedule: &TraceSchedule, plan: &ExecutableModelPlan) -> Result<()> {
    match schedule {
        TraceSchedule::Events { selector, .. } => {
            for endpoint in &selector.endpoints {
                plan.endpoint_index(Some(endpoint))?;
            }
            Ok(())
        }
        TraceSchedule::Times { values, .. } => {
            if values.iter().any(|t| !t.is_finite()) {
                return Err(validation("schedule times must be finite"));
            }
            Ok(())
        }
        TraceSchedule::Grid {
            start, end, step, ..
        } => TraceSchedule::grid_times(*start, *end, *step)
            .map(|_| ())
            .map_err(validation),
        TraceSchedule::Union { schedules } => {
            if schedules.is_empty() {
                return Err(validation("a union schedule needs at least one member"));
            }
            schedules
                .iter()
                .try_for_each(|s| validate_schedule(s, plan))
        }
    }
}

fn schedule_has_events(schedule: &TraceSchedule) -> bool {
    match schedule {
        TraceSchedule::Events { .. } => true,
        TraceSchedule::Times { .. } | TraceSchedule::Grid { .. } => false,
        TraceSchedule::Union { schedules } => schedules.iter().any(schedule_has_events),
    }
}

// ------------------------------------------------------------ schedule rows

#[derive(Debug, Clone)]
struct RowSpec {
    requested_row: usize,
    origin: RowOrigin,
    time: f64,
    side: Side,
    /// Index of the anchoring record in the subject's sorted stream (event rows).
    anchor: Option<usize>,
    /// `(effective order, source row)` of the anchoring record in the subject's own numbering.
    key: Option<(i32, usize)>,
    source_row: Option<usize>,
    order: Option<i32>,
    event_kind: Option<String>,
    endpoint: Option<SemanticId>,
}

/// Which occasion/period draw is in force at a row; all `None` for a model without them.
#[derive(Debug, Clone, Copy, Default)]
struct RowIdentity {
    occasion_group: Option<usize>,
    occasion: Option<usize>,
    period_group: Option<usize>,
}

impl RowSpec {
    fn to_row(&self, subject: &str, values: Vec<QuantityValue>, identity: RowIdentity) -> TraceRow {
        TraceRow {
            occasion_group: identity.occasion_group,
            occasion: identity.occasion,
            period_group: identity.period_group,
            subject: subject.into(),
            time: self.time,
            origin: self.origin,
            requested_row: self.requested_row,
            side: self.side,
            source_row: self.source_row,
            order: self.order,
            event_kind: self.event_kind.clone(),
            endpoint: self.endpoint.clone(),
            values,
        }
    }
}

fn event_state_name(event: &EventKind) -> &'static str {
    match event {
        EventKind::Dose { .. } => "dose",
        EventKind::BolusDose { .. } => "bolus_dose",
        EventKind::ExtravascularDose { .. } => "extravascular_dose",
        EventKind::InfusionStart { .. } => "infusion_start",
        EventKind::InfusionStop { .. } => "infusion_stop",
        EventKind::Observation { .. } => "observed",
        EventKind::CensoredObservation { .. } => "censored",
        EventKind::AggregateObservation { .. } => "aggregate",
        EventKind::MissingObservation => "missing",
        EventKind::ExcludedObservation { .. } => "excluded",
        EventKind::SeriesEvent { .. } => "series_event",
        EventKind::CovariateValue { .. } | EventKind::CalendarOrigin { .. } => "covariate_value",
        EventKind::CovariateMeasurement { .. } => "covariate_measurement",
        EventKind::Reset { .. } => "reset",
        EventKind::StateStart { .. } => "state_start",
        EventKind::OccasionSwitch { .. } => "occasion_switch",
        EventKind::AnalysisProbe { .. } => "analysis_probe",
    }
}

fn class_matches(class: RecordClass, event: &EventKind) -> bool {
    match class {
        RecordClass::Dose => matches!(
            event,
            EventKind::Dose { .. }
                | EventKind::BolusDose { .. }
                | EventKind::ExtravascularDose { .. }
        ),
        RecordClass::InfusionStart => matches!(event, EventKind::InfusionStart { .. }),
        RecordClass::InfusionStop => matches!(event, EventKind::InfusionStop { .. }),
        RecordClass::Reset => matches!(event, EventKind::Reset { .. }),
        RecordClass::SeriesEvent => matches!(event, EventKind::SeriesEvent { .. }),
        RecordClass::CovariateValue => matches!(event, EventKind::CovariateValue { .. }),
        RecordClass::Observation => event.is_observation(),
        RecordClass::Observed => matches!(event, EventKind::Observation { .. }),
        RecordClass::Censored => matches!(event, EventKind::CensoredObservation { .. }),
        RecordClass::Aggregate => matches!(event, EventKind::AggregateObservation { .. }),
        RecordClass::Missing => matches!(event, EventKind::MissingObservation),
        RecordClass::Excluded => matches!(event, EventKind::ExcludedObservation { .. }),
    }
}

fn sorted_records(subject: &SubjectEvents) -> Vec<EventRecord> {
    let mut records: Vec<EventRecord> = subject
        .events
        .iter()
        .filter(|r| {
            !matches!(
                r.event,
                EventKind::OccasionSwitch { .. } | EventKind::AnalysisProbe { .. }
            ) && !crate::geometric::is_knot(r.source_row)
        })
        .cloned()
        .collect();
    records.sort_by(execution_order);
    records
}

fn expand_schedule(subject: &SubjectEvents, schedule: &TraceSchedule) -> Result<Vec<RowSpec>> {
    let records = sorted_records(subject);
    let mut specs = Vec::new();
    expand_into(&records, schedule, &mut specs);
    for (i, spec) in specs.iter_mut().enumerate() {
        spec.requested_row = i;
    }
    Ok(specs)
}

fn push_times(values: &[f64], side: Side, out: &mut Vec<RowSpec>) {
    for &time in values {
        out.push(RowSpec {
            requested_row: 0,
            origin: RowOrigin::Time,
            time,
            side,
            anchor: None,
            key: None,
            source_row: None,
            order: None,
            event_kind: None,
            endpoint: None,
        });
    }
}

fn expand_into(records: &[EventRecord], schedule: &TraceSchedule, out: &mut Vec<RowSpec>) {
    match schedule {
        TraceSchedule::Events {
            selector,
            record_side,
        } => {
            for (index, record) in records.iter().enumerate() {
                let class_ok = selector.record_classes.is_empty()
                    || selector
                        .record_classes
                        .iter()
                        .any(|c| class_matches(*c, &record.event));
                let series_ok = selector.series.is_empty()
                    || matches!(&record.event, EventKind::SeriesEvent { series, .. }
                        if selector.series.iter().any(|s| s.0 == *series));
                let endpoint_ok = selector.endpoints.is_empty()
                    || record
                        .endpoint
                        .as_ref()
                        .is_some_and(|e| selector.endpoints.contains(e));
                if class_ok && series_ok && endpoint_ok {
                    out.push(RowSpec {
                        requested_row: 0,
                        origin: RowOrigin::Event,
                        time: record.time,
                        side: *record_side,
                        anchor: Some(index),
                        key: Some((record.order.unwrap_or(0), record.source_row)),
                        source_row: Some(record.source_row),
                        order: record.order,
                        event_kind: Some(event_state_name(&record.event).into()),
                        endpoint: record.endpoint.clone(),
                    });
                }
            }
        }
        TraceSchedule::Times { values, event_side } => push_times(values, *event_side, out),
        TraceSchedule::Grid {
            start,
            end,
            step,
            event_side,
        } => push_times(
            // Validated before any subject is expanded.
            &TraceSchedule::grid_times(*start, *end, *step).unwrap_or_default(),
            *event_side,
            out,
        ),
        TraceSchedule::Union { schedules } => {
            for member in schedules {
                expand_into(records, member, out);
            }
        }
    }
}

// --------------------------------------------------------------- evaluation

fn probe_side(side: Side) -> AnalysisProbeSide {
    match side {
        Side::Before => AnalysisProbeSide::Before,
        Side::After => AnalysisProbeSide::After,
    }
}

/// The probe-bearing stream, the `(row, endpoint position)` identity of each probe in stream order,
/// and each probe's index in the stream.
type BuiltStream = (
    SubjectEvents,
    Vec<(usize, usize)>,
    BTreeMap<(usize, usize), usize>,
);

/// Builds the subject's stream with one probe per (row, endpoint) and returns the probe
/// identities in stream order.
fn build_stream(
    subject: &SubjectEvents,
    specs: &[RowSpec],
    endpoints: &[SemanticId],
) -> BuiltStream {
    let records = sorted_records(subject);
    // Internal source rows leave room for a before/after probe around every record.
    let mut events: Vec<EventRecord> = records
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let mut r = r.clone();
            r.order = Some(r.order.unwrap_or(0));
            r.source_row = 4 * k + 2;
            r
        })
        .collect();
    let time_base = 4 * records.len() + 4;
    let mut tags: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut counter = 0usize;
    for (row, spec) in specs.iter().enumerate() {
        for (ep, endpoint) in endpoints.iter().enumerate() {
            let (order, source_row) = match spec.anchor {
                Some(k) => (
                    records[k].order.unwrap_or(0),
                    match spec.side {
                        Side::Before => 4 * k + 1,
                        Side::After => 4 * k + 3,
                    },
                ),
                None => (
                    match spec.side {
                        Side::Before => i32::MIN,
                        Side::After => i32::MAX,
                    },
                    time_base + counter,
                ),
            };
            // Several probes on the same anchor share `source_row`; make each unique while
            // keeping it strictly between the neighbouring records' rows.
            let source_row = match spec.anchor {
                Some(_) => source_row,
                None => source_row,
            };
            let tag = events.len();
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                subject: subject.subject.clone(),
                time: spec.time,
                order: Some(order),
                source_row,
                endpoint: Some(endpoint.clone()),
                event: EventKind::AnalysisProbe {
                    side: probe_side(spec.side),
                },
            });
            tags.insert(tag, (row, ep));
            counter += 1;
        }
    }
    // Stable sort keeps multiple probes that share a (time, order, source_row) key in push
    // order, which is row-major; `tags` follows the pushed index.
    let mut indexed: Vec<(usize, EventRecord)> = events.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| execution_order(&a.1, &b.1));
    let mut probes = Vec::new();
    let mut positions = BTreeMap::new();
    let mut stream = Vec::with_capacity(indexed.len());
    for (original, record) in indexed {
        if let Some(&id) = tags.get(&original) {
            probes.push(id);
            positions.insert(id, stream.len());
        }
        stream.push(record);
    }
    (
        SubjectEvents {
            subject: subject.subject.clone(),
            events: stream,
        },
        probes,
        positions,
    )
}

/// The latent values a context supplies for one subject, before any schedule is known: the
/// subject-level vector, plus explicit occasion/period/group values when the context names them.
struct Supplied {
    eta: Vec<f64>,
    occasion: BTreeMap<(SemanticId, usize), f64>,
    period: BTreeMap<(SemanticId, usize), f64>,
    group: BTreeMap<SemanticId, f64>,
    /// Every latent is exactly zero (no value is looked up, none can be missing).
    typical: bool,
    /// A fitted occasion-aware mode `[eta; kappa of each occasion group; period kappa of each
    /// period group]`, taken whole from the supplied evaluation.
    mode: Option<Vec<f64>>,
    /// A fitted group-level mode, taken whole from the supplied evaluation.
    group_mode: Option<Vec<f64>>,
}

fn supplied_for(
    plan: &ExecutableModelPlan,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
    subject: &str,
) -> Result<Supplied> {
    let empty = |eta: Vec<f64>, typical: bool| Supplied {
        eta,
        occasion: BTreeMap::new(),
        period: BTreeMap::new(),
        group: BTreeMap::new(),
        typical,
        mode: None,
        group_mode: None,
    };
    match &request.context {
        TraceContext::TypicalForSubject => Ok(empty(vec![0.0; plan.eta_dimension()], true)),
        TraceContext::ExplicitLatents { subjects } => {
            let entry = subjects
                .iter()
                .find(|s| s.subject == subject)
                .ok_or_else(|| {
                    validation(format!(
                        "explicit_latents supplies no values for subject {subject}"
                    ))
                })?;
            let eta = plan
                .eta_ids
                .iter()
                .map(|id| {
                    entry
                        .values
                        .iter()
                        .find(|v| v.effect == *id && v.level == LatentLevel::Subject)
                        .map(|v| v.value)
                        .ok_or_else(|| {
                            validation(format!(
                                "explicit_latents for subject {subject} omits random effect `{}`",
                                id.0
                            ))
                        })
                })
                .collect::<Result<Vec<f64>>>()?;
            let mut supplied = empty(eta, false);
            for value in &entry.values {
                let key = (value.effect.clone(), value.index.unwrap_or(0));
                let duplicate = match value.level {
                    LatentLevel::Subject => false,
                    LatentLevel::Occasion => supplied.occasion.insert(key, value.value).is_some(),
                    LatentLevel::Period => supplied.period.insert(key, value.value).is_some(),
                    LatentLevel::Group => supplied
                        .group
                        .insert(value.effect.clone(), value.value)
                        .is_some(),
                };
                if duplicate {
                    return Err(validation(format!(
                        "explicit_latents for subject {subject} repeats `{}`",
                        value.effect.0
                    )));
                }
            }
            Ok(supplied)
        }
        TraceContext::ConditionalModes { .. } => {
            let artifact = inputs.evaluation.as_ref().expect("checked in validate");
            let entry = artifact.evaluation.subject(plan, subject)?.ok_or_else(|| {
                validation(format!(
                    "the supplied evaluation has no converged record for subject {subject}"
                ))
            })?;
            let occasion_level = plan.occasion_block.is_some();
            let group_level = !plan.group_chain.is_empty();
            match (&artifact.evaluation, occasion_level, group_level) {
                (EvaluationData::Population(_), false, false)
                | (EvaluationData::Occasion(_), true, false)
                | (EvaluationData::Group(_), _, true) => {}
                (EvaluationData::Population(_), _, _) => {
                    return Err(validation(
                        "this model has occasion- or group-level effects, whose conditional modes \
                         live in the evaluation `evaluate-population` writes for such a model; \
                         supply that one",
                    ))
                }
                (EvaluationData::Occasion(_), _, _) | (EvaluationData::Group(_), _, false) => {
                    return Err(validation(
                        "the supplied evaluation does not match this model's latent structure",
                    ))
                }
            }
            if group_level || occasion_level {
                let mut supplied = empty(
                    entry.mode[..plan.eta_dimension().min(entry.mode.len())].to_vec(),
                    false,
                );
                if occasion_level {
                    supplied.mode = Some(entry.mode.to_vec());
                } else if entry.mode.len() != plan.eta_dimension() {
                    return Err(validation(
                        "evaluation eta dimension differs from the model",
                    ));
                }
                supplied.group_mode = entry.group;
                return Ok(supplied);
            }
            if entry.mode.len() != plan.eta_dimension() {
                return Err(validation(
                    "evaluation eta dimension differs from the model",
                ));
            }
            Ok(empty(entry.mode.to_vec(), false))
        }
    }
}

/// The flat group vector (group-chain tier order) a context supplies: a fitted mode taken whole,
/// zeros when typical, else the explicit values — any value that is read and not supplied is an
/// error.
fn group_vector_for(plan: &ExecutableModelPlan, supplied: &Supplied) -> Result<Vec<f64>> {
    if let Some(mode) = &supplied.group_mode {
        if mode.len() != plan.group_dimension() {
            return Err(validation(
                "the supplied evaluation's group mode does not match the model's group dimension",
            ));
        }
        return Ok(mode.clone());
    }
    plan.group_chain
        .iter()
        .flat_map(|tier| tier.group_effect_ids.iter())
        .map(|id| {
            if supplied.typical {
                Ok(0.0)
            } else {
                supplied.group.get(id).copied().ok_or_else(|| {
                    validation(format!(
                        "the context supplies no value for group effect `{}`",
                        id.0
                    ))
                })
            }
        })
        .collect()
}

/// A subject's occasion/period/group latents resolved against its own schedules.
struct Structure {
    schedule: SubjectOccasionSchedule,
    period_schedule: Option<SubjectPeriodSchedule>,
    /// `[eta; kappa of every occasion group; period kappa of every period group]`.
    latent: Vec<f64>,
    group: Vec<f64>,
    kappa_by_group: Vec<Vec<f64>>,
    period_by_group: Vec<Vec<f64>>,
}

/// Builds the subject's schedules from the probe-bearing `stream` (so each probe is assigned to the
/// draw in force at its own position) and looks up every value the context must supply. A value
/// that is needed and not supplied is an error — never a silent zero.
fn structure_for(
    plan: &ExecutableModelPlan,
    stream: &SubjectEvents,
    supplied: &Supplied,
) -> Result<Structure> {
    let (schedule, period_schedule) =
        crate::occasions::build_subject_schedules_with_period(plan, stream)?;
    let occasion_ids = &plan
        .occasion_block
        .as_ref()
        .expect("checked by caller")
        .kappa_ids;
    let period_ids: &[SemanticId] = plan
        .period_block
        .as_ref()
        .map_or(&[][..], |b| &b.kappa_ids[..]);
    let pick = |map: &BTreeMap<(SemanticId, usize), f64>,
                id: &SemanticId,
                index: usize,
                what: &str|
     -> Result<f64> {
        if supplied.typical {
            return Ok(0.0);
        }
        map.get(&(id.clone(), index)).copied().ok_or_else(|| {
            validation(format!(
                "the context supplies no value for {what} `{}` of group {index}; an occasion, \
                 period or group value that is read is never silently zero",
                id.0
            ))
        })
    };
    if let Some(mode) = &supplied.mode {
        let q = plan.eta_dimension();
        let r = occasion_ids.len();
        let s = period_ids.len();
        let k = schedule.group_count();
        let m = period_schedule
            .as_ref()
            .map_or(0, SubjectPeriodSchedule::group_count);
        if mode.len() != q + r * k + s * m {
            return Err(validation(format!(
                "the supplied evaluation's mode has width {}, but this subject has {k} occasion \
                 group(s) and {m} period group(s), needing {} (q={q}, r={r}, s={s}); it was \
                 produced for different events or without the period block",
                mode.len(),
                q + r * k + s * m
            )));
        }
        let kappa_by_group = (0..k)
            .map(|g| mode[q + g * r..q + (g + 1) * r].to_vec())
            .collect();
        let base = q + r * k;
        let period_by_group = (0..m)
            .map(|g| mode[base + g * s..base + (g + 1) * s].to_vec())
            .collect();
        let group = group_vector_for(plan, supplied)?;
        return Ok(Structure {
            schedule,
            period_schedule,
            latent: mode.clone(),
            group,
            kappa_by_group,
            period_by_group,
        });
    }
    let kappa_by_group = (0..schedule.group_count())
        .map(|g| {
            occasion_ids
                .iter()
                .map(|id| pick(&supplied.occasion, id, g, "occasion effect"))
                .collect::<Result<Vec<f64>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let period_by_group = (0..period_schedule
        .as_ref()
        .map_or(0, SubjectPeriodSchedule::group_count))
        .map(|g| {
            period_ids
                .iter()
                .map(|id| pick(&supplied.period, id, g, "period effect"))
                .collect::<Result<Vec<f64>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let group = group_vector_for(plan, supplied)?;
    let mut latent = supplied.eta.clone();
    latent.extend(kappa_by_group.iter().flatten());
    latent.extend(period_by_group.iter().flatten());
    Ok(Structure {
        schedule,
        period_schedule,
        latent,
        group,
        kappa_by_group,
        period_by_group,
    })
}

struct Reads {
    /// Per (row, endpoint position) trajectory point.
    points: BTreeMap<(usize, usize), TrajectoryPoint>,
}

fn evaluate_subject(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    specs: &[RowSpec],
    request: &OutputTraceRequest,
    resolved: &Resolved,
    inputs: &OutputTraceInputs<'_>,
) -> Result<Vec<(Vec<QuantityValue>, RowIdentity)>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    // The cell of a FREM model's categorical covariates is the recorded one (issue #512).
    let cell = crate::frem::recorded_cell(plan, subject)?;
    let plan = cell.as_ref();
    let supplied = supplied_for(plan, request, inputs, &subject.subject.0)?;
    let eta = supplied.eta.clone();
    let endpoint_ids: Vec<SemanticId> = resolved
        .endpoints
        .iter()
        .map(|&i| plan.endpoints[i].id.clone())
        .collect();
    let (stream, probe_ids, positions) = build_stream(subject, specs, &endpoint_ids);
    // One pass per subject: the kernel that owns the model's latent structure answers every probe
    // (and, where one factorizes per record, yields the predictions a record likelihood needs).
    let mut structure: Option<Structure> = None;
    let mut lumped_schedule: Option<SubjectOccasionSchedule> = None;
    let mut pass_predictions: Option<Vec<crate::Prediction>> = None;
    let mut group_only: Option<Vec<f64>> = None;
    let points = if plan.occasion_block.is_none() && !plan.group_chain.is_empty() {
        let group = group_vector_for(plan, &supplied)?;
        let (points, predictions) =
            crate::evaluate_probes_with_group(plan, &stream, &eta, &group, inputs.solver)?;
        pass_predictions = Some(predictions);
        group_only = Some(group);
        points
    } else if plan.occasion_block.is_some() {
        let bound_stream = crate::covariates::bind_subject_covariates(plan, &stream)?;
        let execution_plan = bound_stream.as_ref().unwrap_or(plan);
        let resolved_structure = structure_for(plan, &stream, &supplied)?;
        let (points, predictions) = crate::occasion_execution::evaluate_probes_occasion_aware(
            execution_plan,
            &stream,
            &resolved_structure.schedule,
            resolved_structure.period_schedule.as_ref(),
            &resolved_structure.latent,
            &resolved_structure.group,
            inputs.solver,
        )?;
        pass_predictions = Some(predictions);
        structure = Some(resolved_structure);
        points
    } else if !plan.iov_lumped.is_empty() {
        let bound_stream = crate::covariates::bind_subject_covariates(plan, &stream)?;
        let execution_plan = bound_stream.as_ref().unwrap_or(plan);
        lumped_schedule = Some(crate::iov_lumped::resolve_iov_lumped_schedule(
            &plan.iov_lumped[0],
            &stream,
        )?);
        let (points, predictions) =
            crate::iov_lumped::evaluate_probes_iov_lumped(execution_plan, &stream, &eta)?;
        pass_predictions = Some(predictions);
        points
    } else {
        crate::evaluate_probes(plan, &stream, &eta, inputs.solver)?
    };
    if points.len() != probe_ids.len() {
        return Err(MantraError::Numerical(format!(
            "output trace returned {} reads for {} requested probes",
            points.len(),
            probe_ids.len()
        )));
    }
    let mut reads = Reads {
        points: BTreeMap::new(),
    };
    for (id, point) in probe_ids.into_iter().zip(points) {
        reads.points.insert(id, point);
    }
    // Individual parameters share the subject's bound covariates and eta.
    let bound = crate::covariates::bind_subject_covariates(plan, subject)?;
    let bound_plan = bound.as_ref().unwrap_or(plan);
    let fixed: BTreeMap<String, f64> = plan.fixed_parameter_values().into_iter().collect();
    let mut series_changes = Vec::new();
    for (id, series) in &plan.series_backed_covariates {
        let mut points =
            crate::covariates::resolve_subject_series_covariate(subject, &series.series)?;
        points.sort_by(|a, b| {
            a.time
                .total_cmp(&b.time)
                .then(a.order.unwrap_or(0).cmp(&b.order.unwrap_or(0)))
                .then(a.source_row.cmp(&b.source_row))
        });
        if matches!(
            series.imputation,
            mantra_model::SeriesImputation::StepBackward
        ) {
            points = crate::covariates::step_backward_breakpoints(&points);
        }
        series_changes.push((id.clone(), points));
    }
    // `has_covariate_occurred` markers and series-backed categorical equality leaves reach the
    // tape as 0/1 synthetic ids; the ordinary kernels read them from this same merged queue, so
    // the trace does too. Before an id's first occurrence nothing is in force and the bound
    // plan's own default stands (0.0 for a marker, unresolved for a categorical equality).
    let mut implicit: BTreeMap<SemanticId, Vec<crate::covariates::CovariateChangePoint>> =
        BTreeMap::new();
    for breakpoint in crate::covariates::merged_series_breakpoints(plan, subject)? {
        if plan.series_backed_covariates.contains_key(&breakpoint.id) {
            continue;
        }
        implicit
            .entry(breakpoint.id)
            .or_default()
            .push(crate::covariates::CovariateChangePoint {
                time: breakpoint.time,
                order: breakpoint.order,
                source_row: breakpoint.source_row,
                value: breakpoint.value,
            });
    }
    let implicit_changes: Vec<_> = implicit.into_iter().collect();
    let categorical_changes =
        crate::covariates::merged_categorical_series_breakpoints(plan, subject)?;
    // Smooth-imputed covariates are continuous in time, so the side of a boundary is moot: the
    // interpolator is read at the row's own time.
    let smooth = crate::covariates::resolve_subject_smooth_covariates(plan, subject)?;
    let needs_predictions = request
        .row_quantities
        .iter()
        .any(|q| matches!(q.source, RowSource::RecordLogLikelihood { .. }));
    let predictions = match pass_predictions {
        // The structured pass ran on the renumbered stream (source row `4k + 2` for sorted record
        // `k`); map each prediction back to its record's own source row.
        Some(mut predictions) if needs_predictions => {
            let records = sorted_records(subject);
            for prediction in &mut predictions {
                if let Some(record) = records.get(prediction.source_row.saturating_sub(2) / 4) {
                    prediction.source_row = record.source_row;
                }
            }
            predictions
        }
        _ if needs_predictions => {
            crate::simulate_subject_predictions(plan, subject, &eta, inputs.solver)?
        }
        _ => Vec::new(),
    };
    let compartments = plan.kernel.compartment_names();
    let state_names = plan.kernel.state_read_names();
    let levels = LevelEffects {
        occasion: structure.as_ref().map(|st| st.latent.clone()),
        group: structure
            .as_ref()
            .map(|st| &st.group)
            .or(group_only.as_ref())
            .cloned()
            .unwrap_or_default(),
    };
    let in_force = crate::occasions::positions_in_force(plan, &stream)?;
    // The anchored clocks the dynamics read, resolved on the records the pass above solved.
    let clocks = if plan.clocks.is_empty() {
        crate::clocks::SubjectClocks::default()
    } else {
        crate::clocks::SubjectClocks::resolve(plan, &stream)?
    };
    let mut out = Vec::with_capacity(specs.len());
    for (row, spec) in specs.iter().enumerate() {
        let mut values: Vec<Option<QuantityValue>> = vec![None; request.row_quantities.len()];
        // Which occasion/period draw is in force where this row reads, as the pass above read it.
        let position = in_force[positions[&(row, 0)]];
        let identity = match (&structure, &lumped_schedule) {
            (Some(st), _) => RowIdentity {
                occasion_group: Some(st.schedule.record_group[position]),
                occasion: Some(st.schedule.record_occasion[position]),
                period_group: st
                    .period_schedule
                    .as_ref()
                    .map(|ps| ps.record_period_group[position]),
            },
            (None, Some(schedule)) => RowIdentity {
                occasion_group: Some(schedule.record_group[position]),
                occasion: Some(schedule.record_occasion[position]),
                period_group: None,
            },
            (None, None) => RowIdentity::default(),
        };
        let active_group: Option<&Vec<f64>> = structure
            .as_ref()
            .map(|st| &st.group)
            .or(group_only.as_ref());
        // An `iov_lumped` eta acts only in its own occasion group: the row sees every other
        // group's eta as zero, exactly as execution does.
        let lumped_masked_indices = match (&lumped_schedule, identity.occasion_group) {
            (Some(_), Some(group)) => {
                crate::iov_lumped::masked_eta_indices_for_group(&plan.iov_lumped, group)
            }
            _ => Vec::new(),
        };
        let row_eta: Vec<f64> = {
            let mut row_eta = eta.clone();
            for &index in &lumped_masked_indices {
                row_eta[index] = 0.0;
            }
            row_eta
        };
        let row_plan = if categorical_changes.is_empty() {
            Ok(None)
        } else {
            bound_plan
                .with_categorical_covariates(&categorical_levels_at(&categorical_changes, spec))
                .map(Some)
        };
        let overlay = series_values_at(&series_changes, spec, false).and_then(|mut values| {
            values.extend(series_values_at(&implicit_changes, spec, true)?);
            for (id, interpolator) in &smooth {
                values.insert(id.clone(), interpolator.value_at(spec.time));
            }
            values.extend(clocks.at_probe(spec.time, probe_side(spec.side)));
            Ok(values)
        });
        let evaluate_at_row = |job: RowJob<'_>| -> std::result::Result<f64, (ValueStatus, String)> {
            // Evaluated at this row's own context: series-backed covariates at the value
            // in force at the row, and (event-scoped, issue #99) state amounts at the
            // row — never a value carried over from another row.
            let event_scoped = match job {
                RowJob::Individual(parameter) => {
                    bound_plan.event_scoped_parameters.contains(parameter)
                }
                RowJob::OdeNetRate(_) | RowJob::Expression(_) => true,
            };
            let point = &reads.points[&(row, 0)];
            let state = match (named_amounts(point, &compartments), event_scoped) {
                (Some(state), _) => Some(state),
                (None, false) => Some(BTreeMap::new()),
                (None, true) => None,
            };
            match state {
                None => Err((
                    ValueStatus::Unavailable,
                    "this row's value needs the component state, which this kernel's probe \
                     read does not expose"
                        .to_string(),
                )),
                Some(state) => match (&overlay, &row_plan) {
                    (Err(e), _) | (_, Err(e)) => Err((ValueStatus::Failed, e.to_string())),
                    (Ok(overlay), Ok(row_plan)) => {
                        let bound_plan = row_plan.as_ref().unwrap_or(bound_plan);
                        let masked;
                        let bound_plan = if lumped_masked_indices.is_empty() {
                            bound_plan
                        } else {
                            // Transform-masked-to-zero, as execution does (issue #110):
                            // an inactive group's transformed output is hard zero too.
                            masked = bound_plan
                                .with_transform_masked_definitions(&lumped_masked_indices);
                            &masked
                        };
                        let (mut fixed, mut random) = bound_plan.seed_fixed_and_random(&row_eta);
                        if structure.is_none() {
                            if let Some(group) = &group_only {
                                let dim = fixed.values().next().map_or(0, DualNumber::dimension);
                                let ids = plan
                                    .group_chain
                                    .iter()
                                    .flat_map(|t| t.group_effect_ids.iter());
                                for (id, v) in ids.zip(group) {
                                    random.insert(
                                        id.clone(),
                                        mantra_model::ForwardValue::constant(*v, dim),
                                    );
                                }
                            }
                        }
                        if let Some(st) = &structure {
                            let dim = fixed.values().next().map_or(0, DualNumber::dimension);
                            let cst = |v: f64| mantra_model::ForwardValue::constant(v, dim);
                            let group = st.schedule.record_group[position];
                            if let Some(block) = &plan.occasion_block {
                                for (id, v) in block.kappa_ids.iter().zip(&st.kappa_by_group[group])
                                {
                                    random.insert(id.clone(), cst(*v));
                                }
                            }
                            if let (Some(block), Some(ps)) =
                                (&plan.period_block, &st.period_schedule)
                            {
                                let period = ps.record_period_group[position];
                                for (id, v) in
                                    block.kappa_ids.iter().zip(&st.period_by_group[period])
                                {
                                    random.insert(id.clone(), cst(*v));
                                }
                            }
                            let ids = plan
                                .group_chain
                                .iter()
                                .flat_map(|t| t.group_effect_ids.iter());
                            for (id, v) in ids.zip(&st.group) {
                                random.insert(id.clone(), cst(*v));
                            }
                        }
                        let dimension = fixed.values().next().map_or(0, DualNumber::dimension);
                        let constant =
                            |value: f64| mantra_model::ForwardValue::constant(value, dimension);
                        for (id, value) in &bound_plan.binding.resolved_covariates {
                            fixed.insert(id.clone(), constant(*value));
                        }
                        for (id, value) in overlay {
                            fixed.insert(id.clone(), constant(*value));
                        }
                        // A rate is the limit from its side of the row's instant. A switch of the
                        // dynamics at that instant is found by a subtraction that rounds, so the
                        // time is read a few units in the last place to that side of it.
                        let time = mantra_model::time_leaf_synthetic_id();
                        if !matches!(job, RowJob::Individual(_)) && overlay.contains_key(&time) {
                            let size = spec.time.abs().max(subject.state_start().abs()).max(1.0);
                            let aside = 8.0 * f64::EPSILON * size;
                            let at = match spec.side {
                                Side::Before => spec.time - aside,
                                Side::After => spec.time + aside,
                            };
                            fixed.insert(time, constant(at));
                        }
                        let amounts: BTreeMap<SemanticId, mantra_model::ForwardValue> = state
                            .iter()
                            .map(|(name, amount)| (SemanticId(name.clone()), constant(*amount)))
                            .collect();
                        match job {
                            RowJob::Individual(parameter) => bound_plan
                                .evaluate_individual_with_state(
                                    parameter, &fixed, &random, &amounts,
                                )
                                .map(|v| DualNumber::value(&v))
                                .map_err(|e| (ValueStatus::Failed, e.to_string())),
                            RowJob::OdeNetRate(index) => {
                                let mut scratch = Vec::new();
                                bound_plan
                                    .ode_tape_forward(&fixed, &random, &amounts, &mut scratch)
                                    .and_then(|()| bound_plan.ode_tape_compartment(&scratch, index))
                                    .map(DualNumber::value)
                                    .map_err(|e| (ValueStatus::Failed, e.to_string()))
                            }
                            RowJob::Expression(expression) => bound_plan
                                .evaluate_expression_with_state(
                                    expression, &fixed, &random, &amounts,
                                )
                                .map(|v| DualNumber::value(&v))
                                .map_err(|e| (ValueStatus::Failed, e.to_string())),
                        }
                    }
                },
            }
        };
        for &i in &resolved.order {
            let quantity = &request.row_quantities[i];
            let unit = resolved.symbols[i].clone();
            let raw: std::result::Result<f64, (ValueStatus, String)> = match &quantity.source {
                RowSource::State { compartment } => {
                    match named_amounts(&reads.points[&(row, 0)], &compartments)
                        .and_then(|amounts| amounts.get(&compartment.0).copied())
                    {
                        Some(amount) => Ok(amount),
                        None => Err((
                            ValueStatus::Unavailable,
                            format!(
                                "state `{}` is not exposed by this kernel's probe read",
                                compartment.0
                            ),
                        )),
                    }
                }
                RowSource::EndpointPrediction { endpoint } => {
                    let ep = plan.endpoint_index(Some(endpoint))?;
                    let pos = resolved.endpoints.iter().position(|&e| e == ep).unwrap();
                    Ok(reads.points[&(row, pos)].value)
                }
                RowSource::PopulationParameter { parameter } => fixed
                    .get(&parameter.0)
                    .copied()
                    .or_else(|| {
                        plan.model
                            .parameters
                            .iter()
                            .find(|p| p.id == *parameter)
                            .map(|p| p.value)
                    })
                    .ok_or_else(|| {
                        (
                            ValueStatus::Unavailable,
                            format!("parameter `{}` has no value", parameter.0),
                        )
                    }),
                RowSource::RandomEffect { effect, .. } => {
                    let active = structure.as_ref().map(|st| {
                        let group = st.schedule.record_group[position];
                        let period = st
                            .period_schedule
                            .as_ref()
                            .map(|ps| ps.record_period_group[position]);
                        (st, group, period)
                    });
                    let in_ids = |ids: &[SemanticId]| ids.iter().position(|id| id == effect);
                    if let Some(p) = in_ids(&plan.eta_ids) {
                        Ok(row_eta[p])
                    } else if let (Some(p), Some((st, group, _))) = (
                        plan.occasion_block
                            .as_ref()
                            .and_then(|b| in_ids(&b.kappa_ids)),
                        active,
                    ) {
                        Ok(st.kappa_by_group[group][p])
                    } else if let (Some(p), Some((st, _, Some(period)))) = (
                        plan.period_block
                            .as_ref()
                            .and_then(|b| in_ids(&b.kappa_ids)),
                        active,
                    ) {
                        Ok(st.period_by_group[period][p])
                    } else if let Some(group) = active_group {
                        let slot = plan
                            .group_chain
                            .iter()
                            .flat_map(|tier| tier.group_effect_ids.iter())
                            .position(|id| id == effect);
                        slot.map(|p| group[p])
                            .ok_or_else(|| (ValueStatus::Unavailable, "unknown effect".into()))
                    } else {
                        Err((ValueStatus::Unavailable, "unknown effect".into()))
                    }
                }
                RowSource::IndividualParameter { parameter } => {
                    evaluate_at_row(RowJob::Individual(parameter))
                }
                RowSource::RecordLogLikelihood { endpoint } => {
                    record_log_likelihood(plan, &predictions, &eta, endpoint, spec)
                }
                RowSource::ComponentFlow { flow } => component_flow_at_row(
                    plan,
                    flow,
                    named_amounts(&reads.points[&(row, 0)], &compartments),
                    &evaluate_at_row,
                ),
                RowSource::ResidualScale { endpoint, form } => {
                    let ep = plan.endpoint_index(Some(endpoint))?;
                    let pos = resolved.endpoints.iter().position(|&e| e == ep).unwrap();
                    let prediction = reads.points[&(row, pos)].value;
                    let residual = match &structure {
                        Some(st) => {
                            let group = st.schedule.record_group[position];
                            let period = st
                                .period_schedule
                                .as_ref()
                                .map(|ps| ps.record_period_group[position]);
                            let rho: &[f64] = period.map_or(&[], |p| &st.period_by_group[p]);
                            plan.resolved_endpoint_residual_occasion_aware(
                                ep,
                                &row_eta,
                                &st.group,
                                &st.kappa_by_group[group],
                                group,
                                rho,
                                period,
                            )
                        }
                        None => plan.resolved_endpoint_residual(
                            ep,
                            &row_eta,
                            group_only.as_deref().unwrap_or(&[]),
                        ),
                    };
                    match residual {
                        Ok(residual) => {
                            let variance = residual.variance(prediction, None);
                            Ok(match form {
                                ResidualScaleForm::Variance => variance,
                                ResidualScaleForm::StandardDeviation => variance.sqrt(),
                            })
                        }
                        Err(e) => Err((ValueStatus::Failed, e.to_string())),
                    }
                }
                RowSource::ResidualParameter { parameter, form } => fixed
                    .get(&parameter.0)
                    .copied()
                    .or_else(|| {
                        plan.model
                            .parameters
                            .iter()
                            .find(|p| p.id == *parameter)
                            .map(|p| p.value)
                    })
                    .map(|v| match form {
                        mantra_model::SigmaForm::Scale => v,
                        mantra_model::SigmaForm::Variance => v * v,
                    })
                    .ok_or_else(|| {
                        (
                            ValueStatus::Unavailable,
                            format!("parameter `{}` has no value", parameter.0),
                        )
                    }),
                RowSource::CovarianceCell {
                    block,
                    row: cell_row,
                    col,
                    form,
                } => covariance_cell(plan, block, cell_row, col, *form)
                    .map_err(|reason| (ValueStatus::Failed, reason)),
                RowSource::CumulativeIntegral { endpoint, from } => cumulative_integral_at_row(
                    plan,
                    subject,
                    &eta,
                    &levels,
                    inputs.solver,
                    endpoint,
                    *from,
                    spec.time,
                ),
                RowSource::Expression { expression } => {
                    eval_expression(expression, &values, &request.row_quantities, spec.time)
                }
            };
            let _ = &state_names;
            values[i] = Some(match raw {
                Ok(v) if v.is_finite() => QuantityValue {
                    id: quantity.id.clone(),
                    status: ValueStatus::Ok,
                    value: Some(v),
                    unit,
                    reason: None,
                },
                Ok(_) => QuantityValue {
                    id: quantity.id.clone(),
                    status: ValueStatus::NonFinite,
                    value: None,
                    unit,
                    reason: Some("the value is not finite".into()),
                },
                Err((status, reason)) => QuantityValue {
                    id: quantity.id.clone(),
                    status,
                    value: None,
                    unit,
                    reason: Some(reason),
                },
            });
        }
        out.push((values.into_iter().map(Option::unwrap).collect(), identity));
    }
    Ok(out)
}

type RowEvaluator<'a> = dyn Fn(RowJob<'_>) -> std::result::Result<f64, (ValueStatus, String)> + 'a;

/// What the per-row evaluation context is asked for: an individual parameter, or the compiled
/// `generic_ode` derivative of one compartment, both at the row's state, covariates and latents.
#[derive(Clone, Copy)]
enum RowJob<'a> {
    Individual(&'a SemanticId),
    OdeNetRate(usize),
    /// A declared reaction's flux expression (issue #329).
    Expression(&'a mantra_model::Expression),
}

/// One component flux at a row. A `generic_ode` component answers its net internal rate, from its
/// compiled derivative tape, and its declared reactions' fluxes (issue #329); every other kernel's
/// flows come from its declared rate laws.
fn component_flow_at_row(
    plan: &ExecutableModelPlan,
    flow: &ComponentFlow,
    amounts: Option<BTreeMap<String, f64>>,
    evaluate_at_row: &RowEvaluator<'_>,
) -> std::result::Result<f64, (ValueStatus, String)> {
    if let (
        mantra_model::CompiledComponent::GenericOde(ode),
        ComponentFlow::NetInternalRate { compartment },
    ) = (&plan.kernel, flow)
    {
        let index = ode
            .compartments
            .iter()
            .position(|c| c == compartment)
            .ok_or_else(|| (ValueStatus::Failed, "unknown compartment".to_string()))?;
        return evaluate_at_row(RowJob::OdeNetRate(index));
    }
    if let ComponentFlow::Reaction { reaction } = flow {
        let flux = match &plan.kernel {
            mantra_model::CompiledComponent::GenericOde(ode) => ode
                .reactions
                .as_ref()
                .and_then(|r| r.index_of(&reaction.0).map(|j| &r.fluxes[j])),
            _ => None,
        }
        .ok_or_else(|| (ValueStatus::Failed, "unknown reaction".to_string()))?;
        return evaluate_at_row(RowJob::Expression(flux));
    }
    let amounts = amounts.ok_or_else(|| {
        (
            ValueStatus::Unavailable,
            "this kernel's probe read does not expose the component state".to_string(),
        )
    })?;
    let failure = std::cell::RefCell::new(None);
    let parameter = |id: &SemanticId| -> std::result::Result<f64, String> {
        evaluate_at_row(RowJob::Individual(id)).map_err(|(status, reason)| {
            *failure.borrow_mut() = Some(status);
            reason
        })
    };
    super::derived::separable_flow_value(&plan.kernel, flow, &amounts, &parameter)
        .map_err(|reason| (failure.borrow().unwrap_or(ValueStatus::Unavailable), reason))
}

/// `cumulative_integral` at one row: the shared #64 window integral from `from` (default: the
/// subject's first dose) to the row's time.
#[allow(clippy::too_many_arguments)]
fn cumulative_integral_at_row(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    levels: &LevelEffects,
    solver: GenericOdeSolverPolicy,
    endpoint: &SemanticId,
    from: Option<f64>,
    time: f64,
) -> std::result::Result<f64, (ValueStatus, String)> {
    let start = match from {
        Some(start) => start,
        None => sorted_records(subject)
            .iter()
            .find(|r| class_matches(RecordClass::Dose, &r.event))
            .map(|r| r.time)
            .ok_or_else(|| {
                (
                    ValueStatus::Unavailable,
                    "the subject has no dose to start the cumulative integral from; name `from`"
                        .to_string(),
                )
            })?,
    };
    if time < start {
        return Err((
            ValueStatus::Unavailable,
            format!("the row at t={time} precedes the integral's start t={start}"),
        ));
    }
    if time == start {
        return Ok(0.0);
    }
    let index = plan
        .endpoint_index(Some(endpoint))
        .map_err(|e| (ValueStatus::Failed, e.to_string()))?;
    let policy = mantra_model::RuntimePolicy {
        generic_ode_solver: solver,
        ..mantra_model::RuntimePolicy::default()
    };
    let scenario = crate::derived_metrics::trajectory::scenario_of(plan, subject);
    let result = crate::derived_metrics::endpoint_window_integral_at(
        plan, &scenario, eta, levels, &policy, endpoint, index, start, time,
    )
    .map_err(|e| (ValueStatus::Failed, e.to_string()))?;
    match result.value {
        Some(value) => Ok(value),
        None => Err((
            ValueStatus::Failed,
            format!("the integral metric reported status {:?}", result.status),
        )),
    }
}

/// Every readable amount of a probe read, by name: the kernel's own named amounts (disposition
/// compartments plus absorption stages) when it supplies them, else its compartment vector.
fn named_amounts(
    point: &TrajectoryPoint,
    compartments: &[String],
) -> Option<BTreeMap<String, f64>> {
    if let Some(amounts) = &point.amounts {
        return Some(amounts.clone());
    }
    point.state.as_ref().map(|state| {
        compartments
            .iter()
            .cloned()
            .zip(state.iter().copied())
            .collect()
    })
}

/// The value of each numeric series-backed covariate in force at a row: the latest breakpoint at
/// or before the row under the total event order (`execution_order`'s key), with the row placed
/// just before or just after its anchoring record (or the whole timestamp for a time row).
/// Whether a change point at `(time, order, source_row)` is in force at the row `spec`.
fn change_in_force(time: f64, order: Option<i32>, source_row: usize, spec: &RowSpec) -> bool {
    match spec.key {
        Some((anchor_order, anchor_row)) => {
            let key = (order.unwrap_or(0), source_row);
            let anchor = (anchor_order, anchor_row);
            match time.total_cmp(&spec.time) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Greater => false,
                std::cmp::Ordering::Equal => match spec.side {
                    Side::Before => key < anchor,
                    Side::After => key <= anchor,
                },
            }
        }
        None => match spec.side {
            Side::Before => time < spec.time,
            Side::After => time <= spec.time,
        },
    }
}

fn series_values_at(
    changes: &[(SemanticId, Vec<crate::covariates::CovariateChangePoint>)],
    spec: &RowSpec,
    lenient: bool,
) -> Result<BTreeMap<SemanticId, f64>> {
    let mut values = BTreeMap::new();
    for (id, points) in changes {
        let mut current: Option<f64> = None;
        for point in points {
            if change_in_force(point.time, point.order, point.source_row, spec) {
                current = Some(point.value);
            }
        }
        match (current, lenient) {
            (Some(value), _) => {
                values.insert(id.clone(), value);
            }
            (None, true) => {}
            (None, false) => {
                return Err(validation(format!(
                    "series-backed covariate `{}` has no value in force at t = {}",
                    id.0, spec.time
                )))
            }
        }
    }
    Ok(values)
}

/// The level of each series-backed categorical covariate in force at the row `spec`; an id with
/// no occurrence yet is left out, so its `categorical_select` stays unresolved and the requested
/// value fails visibly rather than taking an invented level.
fn categorical_levels_at(
    changes: &[crate::covariates::CategoricalCovariateBreakpoint],
    spec: &RowSpec,
) -> BTreeMap<SemanticId, String> {
    let mut levels = BTreeMap::new();
    for change in changes {
        if change_in_force(change.time, change.order, change.source_row, spec) {
            levels.insert(change.id.clone(), change.value.clone());
        }
    }
    levels
}

/// Log-likelihood of the row's source record alone, scored by the error model of the endpoint it
/// was observed on, at the row's latent context. Only an observation-class record that carries
/// data has one; excluded and missing records contribute no likelihood.
fn record_log_likelihood(
    plan: &ExecutableModelPlan,
    predictions: &[crate::Prediction],
    eta: &[f64],
    endpoint: &SemanticId,
    spec: &RowSpec,
) -> std::result::Result<f64, (ValueStatus, String)> {
    let unavailable = |reason: &str| (ValueStatus::Unavailable, reason.to_string());
    let Some(source_row) = spec.source_row else {
        return Err(unavailable(
            "a time row is not a source record, so it has no record log-likelihood",
        ));
    };
    // A source row can carry records on two endpoints (issue #212); the row's endpoint names it.
    let endpoint_index = plan.endpoint_index(Some(endpoint)).ok();
    let Some(prediction) = predictions
        .iter()
        .find(|p| p.source_row == source_row && Some(p.endpoint) == endpoint_index)
    else {
        return Err(unavailable(
            "the source record is not an observation-class record",
        ));
    };
    let index = plan
        .endpoint_index(Some(endpoint))
        .map_err(|e| (ValueStatus::Failed, e.to_string()))?;
    if prediction.endpoint != index {
        return Err(unavailable(
            "the source record was observed on a different endpoint",
        ));
    }
    if matches!(
        prediction.record_state,
        crate::PredictionRecordState::Excluded | crate::PredictionRecordState::Missing
    ) {
        return Err(unavailable(
            "an excluded or missing record contributes no likelihood",
        ));
    }
    let residual = plan
        .resolved_endpoint_residual(index, eta, &[])
        .map_err(|e| (ValueStatus::Failed, e.to_string()))?;
    crate::observation_nll(std::slice::from_ref(prediction), &residual)
        .map(|nll| -nll)
        .map_err(|e| (ValueStatus::Failed, e.to_string()))
}

fn eval_expression(
    expression: &OutputExpression,
    values: &[Option<QuantityValue>],
    quantities: &[RowQuantity],
    time: f64,
) -> std::result::Result<f64, (ValueStatus, String)> {
    use OutputExpression::*;
    let args = |args: &[OutputExpression]| -> std::result::Result<Vec<f64>, (ValueStatus, String)> {
        args.iter()
            .map(|a| eval_expression(a, values, quantities, time))
            .collect()
    };
    Ok(match expression {
        Constant { value, .. } => *value,
        Time => time,
        Quantity { id } => {
            let index = quantities.iter().position(|q| q.id == *id).unwrap();
            let value = values[index].as_ref().expect("dependency evaluated first");
            match (value.status, value.value) {
                (ValueStatus::Ok, Some(v)) => v,
                _ => {
                    return Err((
                        ValueStatus::Unavailable,
                        format!("depends on quantity `{}`, which has no value", id.0),
                    ))
                }
            }
        }
        Add { args: a } => args(a)?.into_iter().sum(),
        Multiply { args: a } => args(a)?.into_iter().product(),
        Subtract { args: a } => {
            let v = args(a)?;
            v[0] - v[1]
        }
        Divide { args: a } => {
            let v = args(a)?;
            v[0] / v[1]
        }
        Negate { args: a } => -args(a)?[0],
        Abs { args: a } => args(a)?[0].abs(),
        Sqrt { args: a } => args(a)?[0].sqrt(),
        Exp { args: a } => math::exp(args(a)?[0]),
        Log { args: a } => math::ln(args(a)?[0]),
        Min { args: a } => args(a)?.into_iter().fold(f64::INFINITY, f64::min),
        Max { args: a } => args(a)?.into_iter().fold(f64::NEG_INFINITY, f64::max),
    })
}

// ---------------------------------------------- evaluator-owned quantities

fn subject_quantity_values(
    plan: &ExecutableModelPlan,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
    subject: &str,
) -> Result<Vec<QuantityValue>> {
    let entry = match &inputs.evaluation {
        Some(artifact) => artifact.evaluation.subject(plan, subject)?,
        None => None,
    };
    Ok(request
        .subject_quantities
        .iter()
        .map(|q| match &entry {
            None => QuantityValue {
                id: q.id.clone(),
                status: ValueStatus::Failed,
                value: None,
                unit: None,
                reason: Some("the supplied evaluation has no record for this subject".into()),
            },
            Some(e) => {
                let unreported = |what: &str| QuantityValue {
                    id: q.id.clone(),
                    status: ValueStatus::Unavailable,
                    value: None,
                    unit: None,
                    reason: Some(format!(
                        "the supplied evaluation does not report {what}; it is never recomputed"
                    )),
                };
                let value =
                    match q.source {
                        SubjectSource::ConditionalNll => match e.conditional_nll {
                            Some(value) => value,
                            None => return unreported("the conditional NLL"),
                        },
                        SubjectSource::LaplaceNll => match e.laplace_nll {
                            Some(value) => value,
                            None => return unreported("the Laplace NLL"),
                        },
                        SubjectSource::HessianLogDeterminant => match e.hessian_log_determinant {
                            Some(value) => value,
                            None => return QuantityValue {
                                id: q.id.clone(),
                                status: ValueStatus::Unavailable,
                                value: None,
                                unit: None,
                                reason: Some(
                                    "this evaluation does not report the Hessian log-determinant"
                                        .into(),
                                ),
                            },
                        },
                        SubjectSource::ConvergenceStatus => f64::from(u8::from(e.converged)),
                        SubjectSource::IterationCount => e.iterations as f64,
                    };
                let finite = value.is_finite();
                QuantityValue {
                    id: q.id.clone(),
                    status: if finite {
                        ValueStatus::Ok
                    } else {
                        ValueStatus::NonFinite
                    },
                    value: finite.then_some(value),
                    unit: None,
                    reason: None,
                }
            }
        })
        .collect())
}

fn run_quantity_values(
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
) -> Vec<QuantityValue> {
    let Some(artifact) = &inputs.evaluation else {
        return Vec::new();
    };
    let evaluation = artifact.evaluation;
    request
        .run_quantities
        .iter()
        .map(|q| {
            let value = match q.source {
                RunSource::PopulationObjective => evaluation.objective().unwrap_or(f64::NAN),
                RunSource::PopulationStatus => evaluation.status_code(),
                RunSource::FailedSubjectCount => evaluation.failed_subjects() as f64,
            };
            QuantityValue {
                id: q.id.clone(),
                status: if value.is_finite() {
                    ValueStatus::Ok
                } else {
                    ValueStatus::NonFinite
                },
                value: value.is_finite().then_some(value),
                unit: None,
                reason: None,
            }
        })
        .collect()
}
