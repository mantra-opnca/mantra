//! The sampling adapters (`mantra.effect-sample-request/v1alpha1`): typed samples of a fitted
//! teacher's effect function, obtained from the model's own evaluators.
//!
//! Two targets share this module and nothing else is target-specific. A **continuous** slot (a
//! covariate effect) is evaluated once per subject at the subject's covariates, or at declared
//! design points. An **event-scoped** slot (a dose value, #99) is evaluated by the engine at each
//! selected event from the state before the event is applied, with its drivers read at the same
//! instant. An event-scoped target evaluated after its own event is the circular definition the
//! grammar excludes, and is refused by name.

use crate::samples::{
    canonical_digest, CrossFitting, EffectSamples, EventSide, FailedUnit, FoldFit,
    InputDeclaration, InputKind, InputProvenance, InputValue, LatentTreatment, Output, RowContext,
    RowState, SampleRow, SlotScope, Target, Teacher, SAMPLES_SCHEMA,
};
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::covariates::{
    bind_subject_covariates, resolve_subject_categorical_covariates, resolve_subject_covariates,
};
use mantra_engine::output_trace::{
    compute_output_traces, EvaluationArtifact, EvaluationSourceKind, EventSelector,
    OutputTraceInputs, OutputTraceRequest, RecordClass, RowQuantity, RowSource, Side, TraceContext,
    TraceSchedule, ValueStatus, OUTPUT_TRACE_REQUEST_SCHEMA,
};
use mantra_fit::FitResult;
use mantra_model::{ExecutableModelPlan, Expression, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const SAMPLE_REQUEST_SCHEMA: &str = "mantra.effect-sample-request/v1alpha1";
/// The stream the cross-fitting folds are dealt on.
pub const CROSS_FITTING_STREAM: &str = "effect_discovery.cross_fitting";

/// Where the teacher is evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContextSpec {
    /// Once per subject, at the subject's baseline covariates.
    SubjectBaseline,
    /// At declared points: one value per numeric input, in declaration order. Not observed.
    DesignPoints { points: Vec<Vec<f64>> },
    /// At each record of the named classes, on the declared side of the record.
    Events {
        record_classes: Vec<RecordClass>,
        side: EventSide,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CrossFittingRequest {
    pub folds: usize,
    pub seed: u64,
    /// What becomes of a fold whose teacher fit did not meet its convergence test.
    pub unconverged: UnconvergedTeacher,
}

/// A flexible teacher often stops short of its optimizer's test (a network's fits do, issue
/// #103). Its function is still an estimate; whether it is read is declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UnconvergedTeacher {
    /// The fold has no teacher and its rows say so.
    Refuse,
    /// The fold's teacher is read as it stopped; the samples record that it did not converge.
    Accept,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleRequest {
    pub schema_version: String,
    pub target: Target,
    pub inputs: Vec<InputDeclaration>,
    pub contexts: Vec<ContextSpec>,
    pub latent: LatentTreatment,
    /// What the teacher is, in the caller's words.
    pub teacher_kind: String,
    /// Each subject's rows are taken from the teacher fitted without that subject's fold. The
    /// fold fits are ordinary fits of the same model on the training subjects, supplied beside
    /// the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cross_fitting: Option<CrossFittingRequest>,
}

fn invalid(message: String) -> MantraError {
    MantraError::Validation(message)
}

impl SampleRequest {
    /// The request against the teacher's model: every refusal names what it found.
    pub fn validate(&self, package: &ModelPackage) -> Result<()> {
        if self.schema_version != SAMPLE_REQUEST_SCHEMA {
            return Err(invalid(format!(
                "the sample request declares schema {:?}, not {SAMPLE_REQUEST_SCHEMA:?}",
                self.schema_version
            )));
        }
        let individual = |id: &str| {
            package
                .scientific_model
                .individual_parameters
                .iter()
                .find(|p| p.id.0 == id)
        };
        if individual(&self.target.individual_parameter).is_none() {
            return Err(invalid(format!(
                "the target {:?} is not an individual parameter of the model",
                self.target.individual_parameter
            )));
        }
        if self.inputs.is_empty() || self.contexts.is_empty() {
            return Err(invalid(
                "a sample request needs at least one input and one context".into(),
            ));
        }
        let events_only = self
            .contexts
            .iter()
            .all(|c| matches!(c, ContextSpec::Events { .. }));
        let no_events = !self
            .contexts
            .iter()
            .any(|c| matches!(c, ContextSpec::Events { .. }));
        match self.target.scope {
            SlotScope::EventScoped if !events_only => {
                return Err(invalid(format!(
                    "the target {:?} is event-scoped and has a value only at events",
                    self.target.individual_parameter
                )))
            }
            SlotScope::Continuous if !no_events && !events_only => {
                return Err(invalid(
                    "a request mixes event contexts with subject or design contexts".into(),
                ))
            }
            _ => {}
        }
        for context in &self.contexts {
            match context {
                ContextSpec::Events {
                    side,
                    record_classes,
                } => {
                    if record_classes.is_empty() {
                        return Err(invalid(
                            "an events context names no record class; it has no default".into(),
                        ));
                    }
                    if self.target.scope == SlotScope::EventScoped && *side == EventSide::After {
                        return Err(invalid(format!(
                            "circular_evaluation_context: the target {:?} applies to the event it is evaluated at, so an input read after that event is applied would be defined by the value it defines",
                            self.target.individual_parameter
                        )));
                    }
                }
                ContextSpec::DesignPoints { points } => {
                    if self.latent != LatentTreatment::Typical {
                        return Err(invalid(
                            "a design point is no subject and has no conditional mode".into(),
                        ));
                    }
                    for (index, point) in points.iter().enumerate() {
                        if point.len() != self.inputs.len() || point.iter().any(|v| !v.is_finite())
                        {
                            return Err(invalid(format!(
                                "design point {index} needs one finite value per declared input"
                            )));
                        }
                    }
                }
                ContextSpec::SubjectBaseline => {}
            }
        }
        for input in &self.inputs {
            match &input.provenance {
                InputProvenance::BaselineCovariate { .. } => {}
                InputProvenance::SeriesCovariate {
                    covariate,
                    read_through,
                } => {
                    let reads = individual(read_through).map(|p| &p.expression);
                    let exact =
                        matches!(reads, Some(Expression::Covariate { id }) if id.0 == *covariate);
                    if !exact {
                        return Err(invalid(format!(
                            "input {:?} reads series covariate {covariate:?} through {read_through:?}, which must be an individual parameter whose expression is exactly that covariate",
                            input.id
                        )));
                    }
                    if !events_only {
                        return Err(invalid(format!(
                            "input {:?} is time-varying and has a value only at an event context",
                            input.id
                        )));
                    }
                }
                InputProvenance::PreEventState {
                    individual_parameter,
                } => {
                    if individual(individual_parameter).is_none() {
                        return Err(invalid(format!(
                            "input {:?} names {individual_parameter:?}, which is not an individual parameter of the model",
                            input.id
                        )));
                    }
                    if !events_only {
                        return Err(invalid(format!(
                            "input {:?} is state-derived and has a value only at an event context",
                            input.id
                        )));
                    }
                }
                InputProvenance::Prediction { .. } => {
                    return Err(invalid(format!(
                        "input {:?} is a prediction; no adapter samples one",
                        input.id
                    )))
                }
            }
            if matches!(input.domain, InputKind::Categorical { .. })
                && !matches!(input.provenance, InputProvenance::BaselineCovariate { .. })
            {
                return Err(invalid(format!(
                    "categorical input {:?} must be a baseline covariate",
                    input.id
                )));
            }
            if matches!(input.domain, InputKind::Categorical { .. })
                && self
                    .contexts
                    .iter()
                    .any(|c| matches!(c, ContextSpec::DesignPoints { .. }))
            {
                return Err(invalid(format!(
                    "design points are numeric and input {:?} is categorical",
                    input.id
                )));
            }
        }
        if let Some(cross) = &self.cross_fitting {
            if cross.folds < 2 {
                return Err(invalid("cross-fitting needs at least two folds".into()));
            }
            if self.latent != LatentTreatment::Typical {
                return Err(invalid(
                    "a cross-fitted teacher is evaluated at held-out subjects, which its fit has no conditional mode for; declare latent: typical".into(),
                ));
            }
        }
        Ok(())
    }
}

/// What a sampling run reads.
pub struct SampleInputs<'a> {
    /// The teacher's model as it was fitted from.
    pub package: &'a ModelPackage,
    /// The teacher's fit on every subject.
    pub fit: &'a FitResult,
    pub population: &'a SegmentedPopulation,
    /// `mantra_data::semantic_fingerprint` of the event document.
    pub event_fingerprint: &'a str,
    pub policy: &'a RuntimePolicy,
    /// One per cross-fitting fold, in fold order; none where the fold's fit is not available.
    pub fold_fits: &'a [Option<&'a FitResult>],
    pub threads: Option<usize>,
}

/// One row before its teacher value is put on the chart.
struct Draft {
    unit: String,
    context: RowContext,
    inputs: Vec<InputValue>,
    /// The target's natural value, or why it has none.
    output: std::result::Result<f64, String>,
}

/// The subjects' cross-fitting folds: sorted, shuffled by a draw keyed by the seed and the
/// events' fingerprint, dealt round robin.
pub fn fold_assignment(
    population: &SegmentedPopulation,
    folds: usize,
    seed: u64,
    event_fingerprint: &str,
) -> BTreeMap<String, usize> {
    let subjects: Vec<String> = population
        .subjects
        .iter()
        .map(|s| s.subject.0.clone())
        .collect();
    mantra_engine::rng::leave_subjects_out_folds(
        &subjects,
        folds,
        seed,
        event_fingerprint,
        CROSS_FITTING_STREAM,
    )
}

fn baseline_input(input: &InputDeclaration, subject: &SubjectEvents) -> InputValue {
    let InputProvenance::BaselineCovariate { covariate } = &input.provenance else {
        unreachable!("a baseline input")
    };
    let id = SemanticId(covariate.clone());
    let missing = || InputValue::State {
        state: RowState::MissingInput,
        reason: format!("subject {} has no value of {covariate}", subject.subject.0),
    };
    match &input.domain {
        InputKind::Numeric { .. } => resolve_subject_covariates(subject)
            .get(&id)
            .map_or_else(missing, |&value| InputValue::Value { value }),
        InputKind::Categorical { .. } => resolve_subject_categorical_covariates(subject)
            .get(&id)
            .map_or_else(missing, |level| InputValue::Level {
                level: level.clone(),
            }),
    }
}

/// A subject's baseline value of every declared input, in declaration order, each against its
/// declared bounds. Every input must be a baseline covariate.
pub fn baseline_inputs(
    inputs: &[InputDeclaration],
    subject: &SubjectEvents,
) -> Result<Vec<InputValue>> {
    inputs
        .iter()
        .map(|input| match input.provenance {
            InputProvenance::BaselineCovariate { .. } => {
                Ok(bounded(input, baseline_input(input, subject)))
            }
            _ => Err(invalid(format!(
                "input {:?} is not a baseline covariate; a subject has one value of a baseline covariate alone",
                input.id
            ))),
        })
        .collect()
}

/// A numeric value against its declared bounds: outside them it is a state, never a number.
fn bounded(input: &InputDeclaration, value: InputValue) -> InputValue {
    let (InputKind::Numeric { lower, upper }, InputValue::Value { value: v }) =
        (&input.domain, &value)
    else {
        return value;
    };
    if !v.is_finite() || lower.is_some_and(|l| *v < l) || upper.is_some_and(|u| *v > u) {
        return InputValue::State {
            state: RowState::OutOfBounds,
            reason: format!("{} = {v} lies outside its declared bounds", input.id),
        };
    }
    value
}

/// The teacher `plan` evaluated at every context of the request. `modes` supplies each subject's
/// conditional mode where the request asks for it.
fn evaluate(
    plan: &ExecutableModelPlan,
    modes: &FitResult,
    inputs: &SampleInputs,
    request: &SampleRequest,
    model_hash: &str,
) -> Result<(Vec<Draft>, Vec<FailedUnit>)> {
    let target = &request.target.individual_parameter;
    let mut drafts = Vec::new();
    let mut failed = Vec::new();
    for context in &request.contexts {
        match context {
            ContextSpec::SubjectBaseline => {
                for subject in &inputs.population.subjects {
                    let eta = match request.latent {
                        LatentTreatment::Typical => Ok(vec![0.0; plan.eta_ids.len()]),
                        LatentTreatment::ConditionalModes => modes
                            .population_evaluation
                            .subjects
                            .iter()
                            .find(|s| s.subject == subject.subject)
                            .map(|s| s.eta.clone())
                            .ok_or_else(|| "the fit has no conditional mode".to_string()),
                    };
                    let output = eta.and_then(|eta| {
                        let bound = bind_subject_covariates(plan, subject)
                            .map_err(|e| e.to_string())?;
                        let values = bound
                            .as_ref()
                            .unwrap_or(plan)
                            .evaluate_all_individual_parameters(&eta)
                            .map_err(|e| e.to_string())?;
                        values
                            .into_iter()
                            .find(|(id, _)| id == target)
                            .map(|(_, value)| value)
                            .ok_or_else(|| {
                                format!("{target} has no subject-level value (it is evaluated at events)")
                            })
                    });
                    drafts.push(Draft {
                        unit: subject.subject.0.clone(),
                        context: RowContext::SubjectBaseline,
                        inputs: request
                            .inputs
                            .iter()
                            .map(|input| bounded(input, baseline_input(input, subject)))
                            .collect(),
                        output,
                    });
                }
            }
            ContextSpec::DesignPoints { points } => {
                for (index, point) in points.iter().enumerate() {
                    let covariates: BTreeMap<SemanticId, f64> = request
                        .inputs
                        .iter()
                        .zip(point)
                        .map(|(input, &value)| {
                            let InputProvenance::BaselineCovariate { covariate } =
                                &input.provenance
                            else {
                                unreachable!("validated: design inputs are baseline covariates")
                            };
                            (SemanticId(covariate.clone()), value)
                        })
                        .collect();
                    let bound = plan.with_covariates(&covariates)?;
                    let values = bound
                        .evaluate_all_individual_parameters(&vec![0.0; plan.eta_ids.len()])
                        .map_err(|e| {
                            invalid(format!(
                                "design point {index}: {e}; a design point binds the declared inputs alone"
                            ))
                        })?;
                    let output = values
                        .into_iter()
                        .find(|(id, _)| id == target)
                        .map(|(_, value)| value)
                        .ok_or_else(|| format!("{target} has no subject-level value"));
                    drafts.push(Draft {
                        unit: format!("design:{index}"),
                        context: RowContext::DesignPoint { index },
                        inputs: request
                            .inputs
                            .iter()
                            .zip(point)
                            .map(|(input, &value)| bounded(input, InputValue::Value { value }))
                            .collect(),
                        output,
                    });
                }
            }
            ContextSpec::Events {
                record_classes,
                side,
            } => {
                // The target and every input the engine reads through an individual parameter.
                let read_through = |input: &InputDeclaration| match &input.provenance {
                    InputProvenance::SeriesCovariate { read_through, .. } => {
                        Some(read_through.clone())
                    }
                    InputProvenance::PreEventState {
                        individual_parameter,
                    } => Some(individual_parameter.clone()),
                    _ => None,
                };
                let mut ids: Vec<String> = vec![target.clone()];
                for id in request.inputs.iter().filter_map(read_through) {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                let trace = OutputTraceRequest {
                    schema_version: OUTPUT_TRACE_REQUEST_SCHEMA.into(),
                    context: match request.latent {
                        LatentTreatment::Typical => TraceContext::TypicalForSubject,
                        LatentTreatment::ConditionalModes => TraceContext::ConditionalModes {
                            source: EvaluationSourceKind::FitResult,
                        },
                    },
                    schedule: TraceSchedule::Events {
                        selector: EventSelector {
                            record_classes: record_classes.clone(),
                            ..EventSelector::default()
                        },
                        record_side: match side {
                            EventSide::Before => Side::Before,
                            EventSide::After => Side::After,
                        },
                    },
                    row_quantities: ids
                        .iter()
                        .map(|id| RowQuantity {
                            id: SemanticId(id.clone()),
                            source: RowSource::IndividualParameter {
                                parameter: SemanticId(id.clone()),
                            },
                            unit: None,
                        })
                        .collect(),
                    subject_quantities: Vec::new(),
                    run_quantities: Vec::new(),
                };
                let report = compute_output_traces(
                    plan,
                    inputs.population,
                    &trace,
                    &OutputTraceInputs {
                        model_hash: model_hash.to_string(),
                        event_fingerprint: inputs.event_fingerprint.to_string(),
                        solver: inputs.policy.generic_ode_solver,
                        threads: inputs.threads.unwrap_or(1),
                        evaluation: (request.latent == LatentTreatment::ConditionalModes).then(
                            || EvaluationArtifact {
                                evaluation: (&modes.population_evaluation).into(),
                                model_hash: None,
                                event_fingerprint: None,
                            },
                        ),
                    },
                )?;
                failed.extend(report.failures.iter().map(|f| FailedUnit {
                    unit: f.subject.clone(),
                    reason: f.message.clone(),
                }));
                for row in &report.rows {
                    let subject = inputs
                        .population
                        .subjects
                        .iter()
                        .find(|s| s.subject.0 == row.subject)
                        .expect("a traced subject is in the population");
                    let read = |id: &str| -> std::result::Result<f64, String> {
                        let value = row
                            .values
                            .iter()
                            .find(|v| v.id.0 == id)
                            .ok_or_else(|| format!("{id} was not traced"))?;
                        match (value.status, value.value) {
                            (ValueStatus::Ok, Some(v)) => Ok(v),
                            _ => Err(value
                                .reason
                                .clone()
                                .unwrap_or_else(|| format!("{id} has no value at this row"))),
                        }
                    };
                    drafts.push(Draft {
                        unit: row.subject.clone(),
                        context: RowContext::Event {
                            record: row.source_row.unwrap_or(row.requested_row),
                            time: row.time,
                            side: *side,
                        },
                        inputs: request
                            .inputs
                            .iter()
                            .map(|input| {
                                let value = match read_through(input) {
                                    None => baseline_input(input, subject),
                                    Some(id) => match read(&id) {
                                        Ok(value) => InputValue::Value { value },
                                        Err(reason) => InputValue::State {
                                            state: RowState::UnavailableContext,
                                            reason,
                                        },
                                    },
                                };
                                bounded(input, value)
                            })
                            .collect(),
                        output: read(target),
                    });
                }
            }
        }
    }
    Ok((drafts, failed))
}

/// The plan of `package` at a fit's estimates, and the fitted package's hash.
fn fitted_plan(
    package: &ModelPackage,
    fit: &FitResult,
    population: &SegmentedPopulation,
) -> Result<(ExecutableModelPlan, String)> {
    let mut fitted = package.clone();
    fitted.scientific_model = fit.model.clone();
    let hash = fitted.semantic_hash()?;
    let plan = mantra_fit::uncertainty::compile_with_held(&fitted, fit.held.as_ref(), population)?;
    Ok((plan, hash))
}

fn on_chart(target: &Target, output: std::result::Result<f64, String>) -> Output {
    match output {
        Ok(value) => match target.chart.coordinate(value) {
            Some(value) => Output::Value { value },
            None => Output::State {
                state: RowState::OutOfBounds,
                reason: format!("the teacher's value {value} lies outside the target's chart"),
            },
        },
        Err(reason) => Output::State {
            state: RowState::UnavailableContext,
            reason,
        },
    }
}

/// Typed samples of the teacher under `request`.
pub fn sample(inputs: &SampleInputs, request: &SampleRequest) -> Result<EffectSamples> {
    request.validate(inputs.package)?;
    let (plan, model_hash) = fitted_plan(inputs.package, inputs.fit, inputs.population)?;
    let (drafts, failed_units) = evaluate(&plan, inputs.fit, inputs, request, &model_hash)?;
    let mut rows: Vec<SampleRow> = drafts
        .into_iter()
        .map(|draft| SampleRow {
            unit: draft.unit,
            context: draft.context,
            inputs: draft.inputs,
            output: on_chart(&request.target, draft.output),
            weight: None,
            fold: None,
            teacher_sd: None,
        })
        .collect();

    let mut cross_fitting = None;
    if let Some(cross) = &request.cross_fitting {
        if inputs.fold_fits.len() != cross.folds {
            return Err(invalid(format!(
                "the request declares {} cross-fitting folds and {} fold fits were supplied",
                cross.folds,
                inputs.fold_fits.len()
            )));
        }
        let assignment = fold_assignment(
            inputs.population,
            cross.folds,
            cross.seed,
            inputs.event_fingerprint,
        );
        let mut fits = Vec::new();
        // Each usable fold teacher's chart value at every row, in row order.
        let mut teachers: Vec<Option<Vec<Output>>> = Vec::new();
        for (fold, fit) in inputs.fold_fits.iter().enumerate() {
            let training: BTreeSet<&String> = assignment
                .iter()
                .filter(|(_, f)| **f != fold)
                .map(|(s, _)| s)
                .collect();
            let mut record = FoldFit {
                fold,
                training_subjects: training.len(),
                converged: false,
                objective: None,
                failure: None,
            };
            let outputs = match fit {
                None => {
                    record.failure = Some("no fit was supplied for the fold".into());
                    None
                }
                Some(fit) => {
                    let fitted_on: BTreeSet<&String> = fit
                        .population_evaluation
                        .subjects
                        .iter()
                        .map(|s| &s.subject.0)
                        .collect();
                    if fitted_on != training {
                        return Err(invalid(format!(
                            "the fit supplied for fold {fold} was not made on the fold's {} training subjects",
                            training.len()
                        )));
                    }
                    record.converged = fit.converged;
                    record.objective = Some(fit.objective);
                    if !fit.converged && cross.unconverged == UnconvergedTeacher::Refuse {
                        record.failure = Some("the fold's teacher fit did not converge".into());
                        None
                    } else {
                        let (fold_plan, fold_hash) =
                            fitted_plan(inputs.package, fit, inputs.population)?;
                        let (drafts, _) = evaluate(&fold_plan, fit, inputs, request, &fold_hash)?;
                        if drafts.len() != rows.len() {
                            return Err(invalid(format!(
                                "fold {fold}'s teacher gave {} rows for the full teacher's {}",
                                drafts.len(),
                                rows.len()
                            )));
                        }
                        Some(
                            drafts
                                .into_iter()
                                .map(|d| on_chart(&request.target, d.output))
                                .collect(),
                        )
                    }
                }
            };
            fits.push(record);
            teachers.push(outputs);
        }
        for (index, row) in rows.iter_mut().enumerate() {
            let values: Vec<f64> = teachers
                .iter()
                .flatten()
                .filter_map(|outputs| match outputs[index] {
                    Output::Value { value } => Some(value),
                    Output::State { .. } => None,
                })
                .collect();
            // The delete-a-fold jackknife standard error of the teacher at the row.
            if values.len() >= 2 {
                let k = values.len() as f64;
                let mean = values.iter().sum::<f64>() / k;
                let variance =
                    (k - 1.0) / k * values.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
                row.teacher_sd = Some(variance.sqrt());
            }
            // A design point is no subject: it keeps the full teacher's value.
            let Some(&fold) = assignment.get(&row.unit) else {
                continue;
            };
            row.fold = Some(fold);
            row.output = match &teachers[fold] {
                Some(outputs) => outputs[index].clone(),
                None => Output::State {
                    state: RowState::UnavailableContext,
                    reason: fits[fold]
                        .failure
                        .clone()
                        .unwrap_or_else(|| "the fold has no teacher".into()),
                },
            };
        }
        cross_fitting = Some(CrossFitting {
            folds: cross.folds,
            seed: cross.seed,
            fits,
        });
    }

    let samples = EffectSamples {
        schema_version: SAMPLES_SCHEMA.into(),
        target: request.target.clone(),
        inputs: request.inputs.clone(),
        resampling_unit: "subject".into(),
        teacher: Teacher {
            kind: request.teacher_kind.clone(),
            model_hash,
            fit_digest: canonical_digest(inputs.fit),
            events_digest: inputs.event_fingerprint.to_string(),
            latent: request.latent,
            cross_fitting,
        },
        rows,
        failed_units,
    };
    samples.validate()?;
    Ok(samples)
}
