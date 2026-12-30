//! The compile path (issue #329, `docs/qsp.md` "The compile path"): a model package, a protocol,
//! its measurements and a calibration request become exactly what the existing machinery reads,
//! an ordinary event document with one subject per experiment and replicate, loaded through the
//! ordinary event loader so every event refusal applies unchanged.

use crate::measurements::{MeasuredRecord, MeasurementRow, QspMeasurements};
use crate::protocol::{
    Action, EquilibrationMethod, Experiment, InitialStatePolicy, QspProtocol, Split,
};
use crate::request::{ObjectiveDeclaration, QspCalibrationRequest, ResidualTransform};
use mantra_data::{CanonicalEventDocument, SegmentedPopulation, SeriesValue};
use mantra_model::held::HeldTarget;
use mantra_model::{ExecutableModelPlan, ModelPackage};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const COMPILATION_SCHEMA: &str = "mantra.qsp-compilation/v1alpha1";

/// The subject id of an experiment's replicate.
pub fn subject_id(experiment: &str, replicate: &str) -> String {
    format!("{experiment}#{replicate}")
}

/// What the compile path wrote and why: every subject, every record's origin, the conditions
/// and the digests. With the compiled events it is everything needed to rebuild the protocol's
/// actions and the measurements (no loss).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompilationReport {
    pub schema_version: String,
    pub protocol: String,
    pub digests: CompilationDigests,
    /// The covariates the model reads, each set by every condition.
    pub covariates_read: Vec<String>,
    /// The population parameters the request holds at the package's values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<String>,
    pub conditions: Vec<CompiledCondition>,
    pub experiments: Vec<CompiledExperiment>,
    /// Where each compiled record came from, by its `source_row`.
    pub source_rows: Vec<SourceRow>,
    /// Measurement data the request's objective does not read, named rather than refused
    /// (issue #329): absent where it reads all of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub not_read: Option<NotRead>,
}

/// What the measurements carry and the declared objective does not read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotRead {
    /// The objective that does not read them.
    pub objective: String,
    /// How many measurement rows carry their own `weight`, which only `WeightedResidualCost`
    /// reads.
    pub row_weights: usize,
    /// The declared record values no term of the objective reads: under
    /// `DeterministicMechanisticLikelihood` those no likelihood of the model reads, under
    /// `WeightedResidualCost` every one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub record_values: Vec<String>,
}

/// The measurement data `request`'s objective does not read, if any.
fn not_read(
    plan: &ExecutableModelPlan,
    measurements: Option<&QspMeasurements>,
    request: Option<&QspCalibrationRequest>,
) -> Option<NotRead> {
    let (measurements, request) = (measurements?, request?);
    let reads_likelihood = matches!(
        request.objective,
        ObjectiveDeclaration::DeterministicMechanisticLikelihood
    );
    let row_weights = if reads_likelihood {
        measurements
            .rows
            .iter()
            .filter(|row| row.weight.is_some())
            .count()
    } else {
        0
    };
    let read = plan.record_value_ids();
    let record_values: Vec<String> = measurements
        .record_values
        .iter()
        .filter(|declared| !(reads_likelihood && read.contains(&SemanticId(declared.id.clone()))))
        .map(|declared| declared.id.clone())
        .collect();
    (row_weights > 0 || !record_values.is_empty()).then(|| NotRead {
        objective: request.objective.name().into(),
        row_weights,
        record_values,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompilationDigests {
    /// The model package's semantic hash.
    pub model_semantic_hash: String,
    /// SHA-256 of the protocol's canonical JSON (its typed value re-serialized).
    pub protocol: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurements: Option<String>,
    /// SHA-256 of the calibration request's canonical JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
    /// The compiled event document's semantic fingerprint.
    pub events_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompiledCondition {
    pub id: String,
    pub values: BTreeMap<String, SeriesValue>,
    /// Each covariate's declared unit, for the numeric ones.
    pub units: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompiledExperiment {
    pub id: String,
    pub condition: String,
    pub split: Split,
    pub subjects: Vec<CompiledSubject>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompiledSubject {
    pub subject: String,
    pub replicate: String,
    pub interventions: usize,
    /// Measured records by state: `observed`, `censored`, `missing`, `excluded`.
    pub records: BTreeMap<String, usize>,
}

/// One compiled record's origin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SourceRow {
    pub source_row: usize,
    pub subject: String,
    pub origin: Origin,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Origin {
    /// The experiment's condition's value of a covariate.
    ConditionValue { covariate: String },
    /// The experiment's intervention at this index of its `interventions`.
    Intervention { index: usize },
    /// The measurement row at this index of the measurements' `rows`.
    Measurement { index: usize },
    /// The state start of an equilibrated experiment's run, `duration` before the experiment's
    /// own state start (issue #329, slice 3).
    EquilibrationStart,
}

/// The compiled inputs.
#[derive(Debug, Clone)]
pub struct Compiled {
    pub plan: ExecutableModelPlan,
    pub events: CanonicalEventDocument,
    /// Every experiment's replicates, in subject-id order.
    pub population: SegmentedPopulation,
    pub report: CompilationReport,
}

impl Compiled {
    /// The subjects of the experiments of one split.
    pub fn split(&self, split: Split) -> SegmentedPopulation {
        let subjects: BTreeSet<&str> = self
            .report
            .experiments
            .iter()
            .filter(|e| e.split == split)
            .flat_map(|e| e.subjects.iter().map(|s| s.subject.as_str()))
            .collect();
        let kept: Vec<_> = self
            .population
            .subjects
            .iter()
            .filter(|s| subjects.contains(s.subject.0.as_str()))
            .cloned()
            .collect();
        SegmentedPopulation {
            total_records: kept.iter().map(|s| s.events.len()).sum(),
            subjects: kept,
            declarations: self.population.declarations.clone(),
        }
    }

    /// The experiment and replicate a subject id names.
    pub fn experiment_of(&self, subject: &str) -> Option<(&CompiledExperiment, &CompiledSubject)> {
        self.report.experiments.iter().find_map(|e| {
            e.subjects
                .iter()
                .find(|s| s.subject == subject)
                .map(|s| (e, s))
        })
    }
}

/// SHA-256 (lowercase hex) of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn digest_of<T: Serialize>(value: &T) -> Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|e| MantraError::Serialization(e.to_string()))?;
    Ok(sha256_hex(&bytes))
}

/// Compiles the inputs. `measurements` and `request` are optional: a protocol alone compiles to
/// its experiments with no measured record, which is what `mantra qsp simulate` reads.
pub fn compile(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: Option<&QspMeasurements>,
    request: Option<&QspCalibrationRequest>,
) -> Result<Compiled> {
    protocol.validate()?;
    if let Some(measurements) = measurements {
        measurements.validate(protocol)?;
    }
    if let Some(request) = request {
        request.validate()?;
    }
    if !package.scientific_model.random_effects.is_empty() {
        return Err(MantraError::Validation(format!(
            "the model declares {} random-effect block(s); a QSP calibration fits a deterministic \
             mechanistic model with no random effect (`\"random_effects\": []`, docs/qsp.md)",
            package.scientific_model.random_effects.len()
        )));
    }
    let mut plan = package.compile()?;
    if let Some(held) = request.and_then(|r| r.held.as_ref()) {
        let resolved =
            mantra_model::held::resolve_held_parameters(&package.scientific_model, held)?;
        plan = plan.with_held_parameters(&resolved)?;
    }
    check_covariates(&plan, protocol)?;
    check_assignments(&plan, protocol)?;
    let endpoints: BTreeSet<&str> = plan
        .model
        .endpoints
        .iter()
        .map(|e| e.id.0.as_str())
        .collect();
    for experiment in &protocol.experiments {
        for output in &experiment.outputs {
            if !endpoints.contains(output.endpoint.as_str()) {
                return Err(unknown_endpoint(
                    &output.endpoint,
                    &format!("experiment {}'s outputs", experiment.id),
                    &endpoints,
                ));
            }
        }
    }
    let rows: &[MeasurementRow] = measurements.map_or(&[], |m| m.rows.as_slice());
    for (index, row) in rows.iter().enumerate() {
        if !endpoints.contains(row.endpoint.as_str()) {
            return Err(unknown_endpoint(
                &row.endpoint,
                &format!("measurement row {index}"),
                &endpoints,
            ));
        }
    }
    if let Some(request) = request {
        check_residual_cost(protocol, rows, request)?;
    }

    check_equilibrations(&plan, protocol, rows)?;
    let (records, report_experiments, source_rows) = build_records(protocol, rows)?;
    let events = CanonicalEventDocument {
        record_values: measurements.map_or_else(Vec::new, |m| m.record_values.clone()),
        schema_version: mantra_data::EVENTS_SCHEMA.into(),
        units: Some(protocol.units.clone()),
        series: Vec::new(),
        dose_tags: Vec::new(),
        summary_statistics: Vec::new(),
        covariates: protocol.covariates.clone(),
        measured_covariates: Vec::new(),
        timeline: protocol
            .experiments
            .iter()
            .any(|e| equilibration_start(e).is_some_and(|start| start < 0.0))
            .then(|| mantra_data::Timeline {
                origin: mantra_data::TimelineOrigin {
                    name: "protocol_time_zero".into(),
                    description: Some(
                        "the protocol's time zero; an equilibrated experiment's run starts \
                         before it"
                            .into(),
                    ),
                },
            }),
        unit_definitions: None,
        resets: None,
        model_infusions: Vec::new(),
        records: Vec::new(),
    };
    // Through the ordinary loader: every record's own validation and every event refusal.
    let mut document =
        serde_json::to_value(&events).map_err(|e| MantraError::Serialization(e.to_string()))?;
    document["records"] = Value::Array(records);
    let bytes =
        serde_json::to_vec(&document).map_err(|e| MantraError::Serialization(e.to_string()))?;
    let events = mantra_data::load_event_document(&bytes)?.document;
    let population = mantra_data::compile_event_document(&events)?;
    mantra_engine::covariates::validate_plan_against_declarations(&plan, &population.declarations)?;
    mantra_engine::unit_boundary::validate_events_against_plan(&plan, &events)?;

    let conditions = protocol
        .conditions
        .iter()
        .map(|condition| CompiledCondition {
            id: condition.id.clone(),
            values: condition.values.clone(),
            units: protocol
                .covariates
                .iter()
                .filter_map(|c| match &c.value {
                    mantra_data::DeclaredValueType::Numeric { unit, .. } => {
                        Some((c.id.clone(), unit.clone()))
                    }
                    _ => None,
                })
                .collect(),
        })
        .collect();
    let report = CompilationReport {
        schema_version: COMPILATION_SCHEMA.into(),
        protocol: protocol.id.clone(),
        digests: CompilationDigests {
            model_semantic_hash: package.semantic_hash()?,
            protocol: digest_of(protocol)?,
            measurements: measurements.map(digest_of).transpose()?,
            request: request.map(digest_of).transpose()?,
            events_fingerprint: mantra_data::semantic_fingerprint(&events)?,
        },
        covariates_read: covariates_read(&plan).into_iter().collect(),
        held: request
            .and_then(|r| r.held.as_ref())
            .map(|held| {
                held.held
                    .iter()
                    .map(|target| match target {
                        // A plan with no random effect has no block a group or cell target
                        // could name, so resolution refuses those before this point; named by
                        // block all the same.
                        HeldTarget::Parameter { id } => id.0.clone(),
                        HeldTarget::RandomEffectGroup { block, .. }
                        | HeldTarget::CovarianceCell { block, .. }
                        | HeldTarget::CorrelationCell { block, .. } => block.0.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default(),
        conditions,
        experiments: report_experiments,
        source_rows,
        not_read: not_read(&plan, measurements, request),
    };
    Ok(Compiled {
        plan,
        events,
        population,
        report,
    })
}

fn covariates_read(plan: &ExecutableModelPlan) -> BTreeSet<String> {
    plan.covariate_ids()
        .into_iter()
        .chain(plan.categorical_covariate_ids())
        .map(|SemanticId(id)| id)
        .collect()
}

/// Every covariate the model reads is set by the protocol's conditions, and every covariate a
/// condition sets is read: a condition value the model never reads would change nothing while
/// the protocol says it does.
fn check_covariates(plan: &ExecutableModelPlan, protocol: &QspProtocol) -> Result<()> {
    let read = covariates_read(plan);
    let declared: BTreeSet<String> = protocol.covariates.iter().map(|c| c.id.clone()).collect();
    if let Some(missing) = read.difference(&declared).next() {
        return Err(MantraError::Validation(format!(
            "the model reads covariate {missing}, which no condition of protocol {} sets",
            protocol.id
        )));
    }
    if let Some(unread) = declared.difference(&read).next() {
        return Err(MantraError::Validation(format!(
            "protocol {}'s conditions set covariate {unread}, which the model never reads: a \
             condition value would change nothing",
            protocol.id
        )));
    }
    Ok(())
}

/// Every state assignment an intervention or an equilibration names is one the model declares
/// (issue #329, slice 3):
/// a static mismatch between the protocol and the model, refused before anything runs.
fn check_assignments(plan: &ExecutableModelPlan, protocol: &QspProtocol) -> Result<()> {
    for experiment in &protocol.experiments {
        let equilibration = match &experiment.initial_state {
            InitialStatePolicy::Equilibrated(e) => e.assignment.as_deref(),
            InitialStatePolicy::Declared => None,
        };
        let resets = experiment
            .interventions
            .iter()
            .filter_map(|intervention| match &intervention.action {
                Action::Reset {
                    assignment: Some(id),
                    ..
                } => Some(("resets to", id.as_str())),
                _ => None,
            });
        for (what, id) in equilibration
            .map(|id| ("equilibrates from", id))
            .into_iter()
            .chain(resets)
        {
            if plan.assignment(id).is_err() {
                return Err(MantraError::Validation(format!(
                    "experiment {} {what} state assignment {id:?}, which the model does not \
                     declare (declared: {})",
                    experiment.id,
                    plan.assignments
                        .iter()
                        .map(|assignment| assignment.id.0.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }
    }
    Ok(())
}

fn unknown_endpoint(endpoint: &str, at: &str, endpoints: &BTreeSet<&str>) -> MantraError {
    MantraError::Validation(format!(
        "{at} names endpoint {endpoint}, which the model does not declare (it declares {})",
        endpoints.iter().copied().collect::<Vec<_>>().join(", ")
    ))
}

/// What a `WeightedResidualCost` request needs of the calibration records: a residual for every
/// scored one and exactly one weight for it.
fn check_residual_cost(
    protocol: &QspProtocol,
    rows: &[MeasurementRow],
    request: &QspCalibrationRequest,
) -> Result<()> {
    let ObjectiveDeclaration::WeightedResidualCost {
        transform, weights, ..
    } = &request.objective
    else {
        return Ok(());
    };
    for rule in weights {
        if let Some(experiment) = &rule.experiment {
            if protocol.experiment(experiment).is_none() {
                return Err(MantraError::Validation(format!(
                    "a weight names experiment {experiment}, which the protocol does not declare"
                )));
            }
        }
    }
    for (index, row) in rows.iter().enumerate() {
        let experiment = protocol
            .experiment(&row.experiment)
            .expect("validated against the protocol");
        if experiment.split != Split::Calibration {
            continue;
        }
        match &row.record {
            MeasuredRecord::CensoredObservation { .. } => {
                return Err(MantraError::Unsupported(format!(
                    "measurement row {index} (experiment {}, endpoint {}) is censored, and a \
                     residual cost has no term for a censored record; fit \
                     DeterministicMechanisticLikelihood, which scores it by its tail \
                     probability (docs/qsp.md)",
                    row.experiment, row.endpoint
                )));
            }
            MeasuredRecord::Observation { value } => {
                if *transform == ResidualTransform::Log && *value <= 0.0 {
                    return Err(MantraError::Validation(format!(
                        "measurement row {index} (experiment {}, endpoint {}) is {value}, which \
                         has no logarithm: a log residual needs a positive observation",
                        row.experiment, row.endpoint
                    )));
                }
                if row.weight.is_none()
                    && request
                        .rule_weight(&row.experiment, &row.endpoint)
                        .is_none()
                {
                    return Err(MantraError::Validation(format!(
                        "measurement row {index} (experiment {}, endpoint {}) has no weight: \
                         declare one for the endpoint in the request or on the row",
                        row.experiment, row.endpoint
                    )));
                }
            }
            MeasuredRecord::MissingObservation | MeasuredRecord::ExcludedObservation { .. } => {}
        }
    }
    Ok(())
}

type Built = (Vec<Value>, Vec<CompiledExperiment>, Vec<SourceRow>);

/// The compiled records, in canonical order: experiments in protocol order, replicates in label
/// order, and within a subject its condition's values, its interventions and its measurements in
/// their files' order. `source_row` numbers them in that order.
fn build_records(protocol: &QspProtocol, rows: &[MeasurementRow]) -> Result<Built> {
    let mut records = Vec::new();
    let mut experiments = Vec::new();
    let mut source_rows = Vec::new();
    for experiment in &protocol.experiments {
        let mut replicates: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (index, row) in rows.iter().enumerate() {
            if row.experiment == experiment.id {
                replicates.entry(row.replicate()).or_default().push(index);
            }
        }
        if replicates.is_empty() {
            replicates.insert(crate::measurements::DEFAULT_REPLICATE, Vec::new());
        }
        let condition = protocol
            .condition(&experiment.condition)
            .expect("validated against the protocol");
        let mut subjects = Vec::new();
        for (replicate, indices) in replicates {
            let subject = subject_id(&experiment.id, replicate);
            // An equilibrated experiment's state begins where its run does (issue #329, slice 3).
            let start = equilibration_start(experiment).unwrap_or_else(|| state_start(experiment));
            let mut push = |record: Value, origin: Origin| {
                let row = records.len();
                let mut record = record;
                record["subject"] = json!(subject);
                record["source_row"] = json!(row);
                records.push(record);
                source_rows.push(SourceRow {
                    source_row: row,
                    subject: subject.clone(),
                    origin,
                });
            };
            for (covariate, value) in &condition.values {
                push(
                    json!({
                        "kind": "covariate_value",
                        "time": start,
                        "covariate": covariate,
                        "value": value,
                    }),
                    Origin::ConditionValue {
                        covariate: covariate.clone(),
                    },
                );
            }
            let equilibrated = equilibration_start(experiment);
            // A root equilibration is declared on the state start record itself.
            let root = root_equilibration(experiment, protocol)?;
            if root.is_some()
                && !experiment
                    .interventions
                    .iter()
                    .any(|i| matches!(i.action, Action::StateStart))
            {
                push(
                    json!({"kind": "state_start", "time": 0.0, "equilibrate": root}),
                    Origin::EquilibrationStart,
                );
            }
            if let Some(run_start) = equilibrated {
                if !experiment
                    .interventions
                    .iter()
                    .any(|i| matches!(i.action, Action::StateStart))
                {
                    push(
                        json!({"kind": "state_start", "time": run_start}),
                        Origin::EquilibrationStart,
                    );
                }
            }
            for (index, intervention) in experiment.interventions.iter().enumerate() {
                let mut record = action_fields(&intervention.action)?;
                // The experiment's own state start moves to its run's start.
                let time = match (&intervention.action, equilibrated) {
                    (Action::StateStart, Some(run_start)) => run_start,
                    _ => intervention.time,
                };
                record.insert("time".into(), json!(time));
                if let (Action::StateStart, Some(root)) = (&intervention.action, &root) {
                    record.insert("equilibrate".into(), root.clone());
                }
                if let Some(order) = intervention.order {
                    record.insert("order".into(), json!(order));
                }
                push(Value::Object(record), Origin::Intervention { index });
            }
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            for &index in &indices {
                let row = &rows[index];
                *counts.entry(row.record.state().into()).or_insert(0) += 1;
                let mut record = to_object(&row.record)?;
                record.insert("time".into(), json!(row.time));
                record.insert("endpoint".into(), json!(row.endpoint));
                if let Some(order) = row.order {
                    record.insert("order".into(), json!(order));
                }
                if !row.record_values.is_empty() {
                    record.insert("record_values".into(), json!(row.record_values));
                }
                push(Value::Object(record), Origin::Measurement { index });
            }
            subjects.push(CompiledSubject {
                subject: subject.clone(),
                replicate: replicate.to_owned(),
                interventions: experiment.interventions.len(),
                records: counts,
            });
        }
        experiments.push(CompiledExperiment {
            id: experiment.id.clone(),
            condition: experiment.condition.clone(),
            split: experiment.split,
            subjects,
        });
    }
    Ok((records, experiments, source_rows))
}

/// The `equilibrate` block of a root equilibration's state start (`newton` or `auto`), with a
/// pre-condition's covariate values, or `None` for any other initial state.
fn root_equilibration(experiment: &Experiment, protocol: &QspProtocol) -> Result<Option<Value>> {
    let InitialStatePolicy::Equilibrated(e) = &experiment.initial_state else {
        return Ok(None);
    };
    let method = match e.method {
        EquilibrationMethod::Integrate => return Ok(None),
        EquilibrationMethod::Newton => "newton",
        EquilibrationMethod::Auto => "auto",
    };
    let mut covariates = Map::new();
    if let Some(pre) = &e.pre_condition {
        let condition = protocol
            .condition(pre)
            .expect("a pre-condition is validated against the protocol");
        for (covariate, value) in &condition.values {
            match value {
                mantra_data::SeriesValue::Number(number) => {
                    covariates.insert(covariate.clone(), json!(number));
                }
                mantra_data::SeriesValue::Level(level) => {
                    return Err(MantraError::Unsupported(format!(
                        "experiment {}'s pre-condition {pre} sets covariate {covariate} to the \
                         level {level:?}: a root equilibration takes numeric covariate values \
                         only (issue #329)",
                        experiment.id
                    )))
                }
            }
        }
    }
    let mut block = json!({
        "method": method,
        "residual_tolerance": e.residual_tolerance,
        "absolute_floor": e.absolute_floor,
        "max_iterations": e.max_iterations,
    });
    if !covariates.is_empty() {
        block["covariates"] = Value::Object(covariates);
    }
    if let Some(assignment) = &e.assignment {
        block["assignment"] = json!(assignment);
    }
    Ok(Some(block))
}

/// Where an equilibrated experiment's run begins: its declared duration before its state start.
pub(crate) fn equilibration_start(experiment: &Experiment) -> Option<f64> {
    match &experiment.initial_state {
        InitialStatePolicy::Equilibrated(e) => e
            .run_duration()
            .map(|duration| state_start(experiment) - duration),
        InitialStatePolicy::Declared => None,
    }
}

/// What an equilibration needs before it is compiled: dynamics that do not read the event time
/// (a non-autonomous system has no equilibrium to reach), or, for a root, only switch on it (the
/// root is where they settle once every switch has passed, issue #479; an `integrate` run ends
/// at the start's own time, before it), and no measurement inside the run.
fn check_equilibrations(
    plan: &ExecutableModelPlan,
    protocol: &QspProtocol,
    rows: &[MeasurementRow],
) -> Result<()> {
    let equilibrated: Vec<&Experiment> = protocol
        .experiments
        .iter()
        .filter(|e| matches!(e.initial_state, InitialStatePolicy::Equilibrated(_)))
        .collect();
    if equilibrated.is_empty() {
        return Ok(());
    }
    if let mantra_model::CompiledComponent::GenericOde(ode) = &plan.kernel {
        if (!ode.clock_switches.is_empty() || ode.derivatives.iter().any(reads_time))
            && (equilibrated
                .iter()
                .any(|e| equilibration_start(e).is_some())
                || !plan.dynamics_only_switch_in_time())
        {
            return Err(MantraError::Unsupported(format!(
                "experiment {} is equilibrated, but the model's dynamics read the event time; a \
                 system whose dynamics change with time has no equilibrium to run to, unless they \
                 only switch at an instant and a root method is declared (issue #329)",
                equilibrated[0].id
            )));
        }
    }
    for experiment in equilibrated
        .into_iter()
        .filter(|e| equilibration_start(e).is_some())
    {
        let start = state_start(experiment);
        if let Some(row) = rows
            .iter()
            .find(|r| r.experiment == experiment.id && r.time < start)
        {
            return Err(MantraError::Validation(format!(
                "experiment {} has a measurement of {} at time {}, before its state start {start}: \
                 it would lie inside its equilibration run",
                experiment.id, row.endpoint, row.time
            )));
        }
    }
    Ok(())
}

fn reads_time(expression: &mantra_model::Expression) -> bool {
    fn walk(value: &Value) -> bool {
        match value {
            Value::Object(map) => {
                matches!(
                    map.get("op").and_then(Value::as_str),
                    Some(
                        "time"
                            | "time_since"
                            | "time_until"
                            | "nominal_time"
                            | "regimen_cycle_time"
                            | "phase"
                            | "calendar"
                    )
                ) || map.values().any(walk)
            }
            Value::Array(items) => items.iter().any(walk),
            _ => false,
        }
    }
    serde_json::to_value(expression).is_ok_and(|v| walk(&v))
}

/// Where an experiment's state begins: its `state_start` intervention, or zero.
fn state_start(experiment: &Experiment) -> f64 {
    experiment
        .interventions
        .iter()
        .find(|i| matches!(i.action, Action::StateStart))
        .map_or(0.0, |i| i.time)
}

/// A tagged record's fields: every type passed here serializes to an object.
fn to_object<T: Serialize>(value: &T) -> Result<Map<String, Value>> {
    let value =
        serde_json::to_value(value).map_err(|e| MantraError::Serialization(e.to_string()))?;
    Ok(value.as_object().cloned().unwrap_or_default())
}

fn action_fields(action: &Action) -> Result<Map<String, Value>> {
    to_object(action)
}
