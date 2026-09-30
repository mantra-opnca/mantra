//! Resolves an [`OutputTraceRequest`] against a compiled plan and evaluates it (issue #100).
//!
//! Every subject runs through its kernel once: each requested row becomes a runtime-only
//! `AnalysisProbe` placed in the subject's own event stream (record-relative for event rows, at
//! the boundary extremes for time rows), so state amounts and endpoint predictions come from the
//! same kernels as ordinary predictions. Quantities are then derived from those reads.

use super::report::*;
use super::request::*;
use crate::derived_metrics::probe::TrajectoryPoint;
use crate::PopulationEvaluation;
use mantra_data::{
    canonical_hash, execution_order, scenario_fingerprint, AnalysisProbeSide, EventKind,
    EventRecord, SegmentedPopulation, SubjectEvents,
};
use mantra_model::{DualNumber, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::units::UnitSignature;
use mantra_types::{MantraError, Result, SemanticId, Unit};
use rayon::prelude::*;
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

pub struct EvaluationArtifact<'a> {
    pub evaluation: &'a PopulationEvaluation,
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
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(inputs.threads)
            .build()
            .map_err(|e| validation(format!("could not build the thread pool: {e}")))?;
        pool.install(|| population.subjects.par_iter().map(per_subject).collect())
    } else {
        population.subjects.iter().map(per_subject).collect()
    };
    for (subject, evaluated) in population.subjects.iter().zip(evaluated) {
        let (specs, outcome) = evaluated?;
        requested += specs.len();
        match outcome {
            Ok(values) => {
                for (spec, row_values) in specs.iter().zip(values) {
                    failed_rows +=
                        usize::from(row_values.iter().any(|v| v.status == ValueStatus::Failed));
                    rows.push(spec.to_row(&subject.subject.0, row_values));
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
                    rows.push(spec.to_row(&subject.subject.0, values));
                }
            }
        }
        if !request.subject_quantities.is_empty() {
            subject_values.push(SubjectValues {
                subject: subject.subject.0.clone(),
                values: subject_quantity_values(request, inputs, &subject.subject.0),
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
    crate::reject_occasion_level_random_effects(plan, "output traces")?;
    crate::reject_group_level_random_effects(plan, "output traces")?;
    if !plan.iov_lumped.is_empty() {
        return Err(MantraError::Unsupported(
            "output traces do not support iov_lumped models".into(),
        ));
    }
    validate_schedule(&request.schedule, plan)?;
    match &request.context {
        TraceContext::TypicalForSubject => {}
        TraceContext::ExplicitLatents { subjects } => {
            for entry in subjects {
                for value in &entry.values {
                    if value.level != LatentLevel::Subject {
                        return Err(MantraError::Unsupported(format!(
                            "explicit latent `{}` names a non-subject level; only subject-level \
                             latents are executable for output traces",
                            value.effect.0
                        )));
                    }
                    if !plan.eta_ids.contains(&value.effect) {
                        return Err(validation(format!(
                            "explicit latent names unknown random effect `{}`",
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
                if !plan.eta_ids.contains(effect) {
                    return Err(validation(format!(
                        "quantity `{}` names unknown random effect `{}`",
                        quantity.id.0, effect.0
                    )));
                }
                if matches!(level, Some(l) if *l != LatentLevel::Subject) {
                    return Err(MantraError::Unsupported(
                        "only subject-level random effects are executable for output traces".into(),
                    ));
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
                if crate::hidden_markov::is_hidden_markov(plan.endpoint_residual(index)) {
                    return Err(validation(format!(
                        "quantity `{}` asks for a record log-likelihood on endpoint `{}`, whose \
                         hidden-Markov likelihood is a subject-level forward-algorithm marginal \
                         with no record-local factorization",
                        quantity.id.0, endpoint.0
                    )));
                }
                None
            }
            RowSource::Expression { .. } => None,
        };
        units[i] = source_units[i];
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
        Quantity { id } => Ok(units[index_of[id]]),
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
        TraceSchedule::Times { .. } => false,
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

impl RowSpec {
    fn to_row(&self, subject: &str, values: Vec<QuantityValue>) -> TraceRow {
        TraceRow {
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
        EventKind::CovariateValue { .. } => "covariate_value",
        EventKind::Reset { .. } => "reset",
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
            )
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
        TraceSchedule::Times { values, event_side } => {
            for &time in values {
                out.push(RowSpec {
                    requested_row: 0,
                    origin: RowOrigin::Time,
                    time,
                    side: *event_side,
                    anchor: None,
                    key: None,
                    source_row: None,
                    order: None,
                    event_kind: None,
                    endpoint: None,
                });
            }
        }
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

/// Builds the subject's stream with one probe per (row, endpoint) and returns the probe
/// identities in stream order.
fn build_stream(
    subject: &SubjectEvents,
    specs: &[RowSpec],
    endpoints: &[SemanticId],
) -> (SubjectEvents, Vec<(usize, usize)>) {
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
    let mut stream = Vec::with_capacity(indexed.len());
    for (original, record) in indexed {
        if let Some(&id) = tags.get(&original) {
            probes.push(id);
        }
        stream.push(record);
    }
    (
        SubjectEvents {
            subject: subject.subject.clone(),
            events: stream,
        },
        probes,
    )
}

fn eta_for(
    plan: &ExecutableModelPlan,
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
    subject: &str,
) -> Result<Vec<f64>> {
    match &request.context {
        TraceContext::TypicalForSubject => Ok(vec![0.0; plan.eta_dimension()]),
        TraceContext::ExplicitLatents { subjects } => {
            let entry = subjects
                .iter()
                .find(|s| s.subject == subject)
                .ok_or_else(|| {
                    validation(format!(
                        "explicit_latents supplies no values for subject {subject}"
                    ))
                })?;
            plan.eta_ids
                .iter()
                .map(|id| {
                    entry
                        .values
                        .iter()
                        .find(|v| v.effect == *id)
                        .map(|v| v.value)
                        .ok_or_else(|| {
                            validation(format!(
                                "explicit_latents for subject {subject} omits random effect `{}`",
                                id.0
                            ))
                        })
                })
                .collect()
        }
        TraceContext::ConditionalModes { .. } => {
            let artifact = inputs.evaluation.as_ref().expect("checked in validate");
            let entry = artifact
                .evaluation
                .subjects
                .iter()
                .find(|s| s.subject.0 == subject)
                .ok_or_else(|| {
                    validation(format!(
                        "the supplied evaluation has no converged record for subject {subject}"
                    ))
                })?;
            if entry.eta.len() != plan.eta_dimension() {
                return Err(validation(
                    "evaluation eta dimension differs from the model",
                ));
            }
            Ok(entry.eta.clone())
        }
    }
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
) -> Result<Vec<Vec<QuantityValue>>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let eta = eta_for(plan, request, inputs, &subject.subject.0)?;
    let endpoint_ids: Vec<SemanticId> = resolved
        .endpoints
        .iter()
        .map(|&i| plan.endpoints[i].id.clone())
        .collect();
    let (stream, probe_ids) = build_stream(subject, specs, &endpoint_ids);
    let points = crate::evaluate_probes(plan, &stream, &eta, inputs.solver)?;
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
    let predictions = if needs_predictions {
        crate::simulate_subject_predictions(plan, subject, &eta, inputs.solver)?
    } else {
        Vec::new()
    };
    let compartments = plan.kernel.compartment_names();
    let state_names = plan.kernel.state_read_names();
    let mut out = Vec::with_capacity(specs.len());
    for (row, spec) in specs.iter().enumerate() {
        let mut values: Vec<Option<QuantityValue>> = vec![None; request.row_quantities.len()];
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
            Ok(values)
        });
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
                RowSource::RandomEffect { effect, .. } => plan
                    .eta_ids
                    .iter()
                    .position(|id| id == effect)
                    .map(|p| eta[p])
                    .ok_or_else(|| (ValueStatus::Unavailable, "unknown effect".into())),
                RowSource::IndividualParameter { parameter } => {
                    // Evaluated at this row's own context: series-backed covariates at the value
                    // in force at the row, and (event-scoped, issue #99) state amounts at the
                    // row — never a value carried over from another row.
                    let event_scoped = bound_plan.event_scoped_parameters.contains(parameter);
                    let point = &reads.points[&(row, 0)];
                    let state = match (named_amounts(point, &compartments), event_scoped) {
                        (Some(state), _) => Some(state),
                        (None, false) => Some(BTreeMap::new()),
                        (None, true) => None,
                    };
                    match state {
                        None => Err((
                            ValueStatus::Unavailable,
                            format!(
                                "event-scoped parameter `{}` needs a state this kernel's probe \
                                 read does not expose",
                                parameter.0
                            ),
                        )),
                        Some(state) => match (&overlay, &row_plan) {
                            (Err(e), _) | (_, Err(e)) => Err((ValueStatus::Failed, e.to_string())),
                            (Ok(overlay), Ok(row_plan)) => {
                                let bound_plan = row_plan.as_ref().unwrap_or(bound_plan);
                                let (mut fixed, random) = bound_plan.seed_fixed_and_random(&eta);
                                let dimension =
                                    fixed.values().next().map_or(0, DualNumber::dimension);
                                let constant = |value: f64| {
                                    mantra_model::ForwardValue::constant(value, dimension)
                                };
                                for (id, value) in &bound_plan.resolved_covariates {
                                    fixed.insert(id.clone(), constant(*value));
                                }
                                for (id, value) in overlay {
                                    fixed.insert(id.clone(), constant(*value));
                                }
                                let amounts: BTreeMap<SemanticId, mantra_model::ForwardValue> =
                                    state
                                        .iter()
                                        .map(|(name, amount)| {
                                            (SemanticId(name.clone()), constant(*amount))
                                        })
                                        .collect();
                                bound_plan
                                    .evaluate_individual_with_state(
                                        parameter, &fixed, &random, &amounts,
                                    )
                                    .map(|v| DualNumber::value(&v))
                                    .map_err(|e| (ValueStatus::Failed, e.to_string()))
                            }
                        },
                    }
                }
                RowSource::RecordLogLikelihood { endpoint } => {
                    record_log_likelihood(plan, &predictions, &eta, endpoint, spec)
                }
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
        out.push(values.into_iter().map(Option::unwrap).collect());
    }
    Ok(out)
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
    let Some(prediction) = predictions.iter().find(|p| p.source_row == source_row) else {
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
        Exp { args: a } => args(a)?[0].exp(),
        Log { args: a } => args(a)?[0].ln(),
        Min { args: a } => args(a)?.into_iter().fold(f64::INFINITY, f64::min),
        Max { args: a } => args(a)?.into_iter().fold(f64::NEG_INFINITY, f64::max),
    })
}

// ---------------------------------------------- evaluator-owned quantities

fn subject_quantity_values(
    request: &OutputTraceRequest,
    inputs: &OutputTraceInputs<'_>,
    subject: &str,
) -> Vec<QuantityValue> {
    let entry = inputs.evaluation.as_ref().and_then(|a| {
        a.evaluation
            .subjects
            .iter()
            .find(|s| s.subject.0 == subject)
    });
    request
        .subject_quantities
        .iter()
        .map(|q| match entry {
            None => QuantityValue {
                id: q.id.clone(),
                status: ValueStatus::Failed,
                value: None,
                unit: None,
                reason: Some("the supplied evaluation has no record for this subject".into()),
            },
            Some(e) => {
                let value = match q.source {
                    SubjectSource::ConditionalNll => e.conditional_nll,
                    SubjectSource::LaplaceNll => e.laplace_nll,
                    SubjectSource::HessianLogDeterminant => e.hessian_log_determinant,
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
        .collect()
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
                RunSource::PopulationObjective => evaluation.objective.unwrap_or(f64::NAN),
                RunSource::PopulationStatus => match evaluation.status {
                    crate::PopulationStatus::Converged => 0.0,
                    crate::PopulationStatus::Unconverged => 1.0,
                    crate::PopulationStatus::PartialSuccess => 2.0,
                    crate::PopulationStatus::Failed => 3.0,
                },
                RunSource::FailedSubjectCount => evaluation.failed_subjects as f64,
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
