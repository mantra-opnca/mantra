//! Virtual trials (issue #342, slice 2): a protocol's arms over the typical subject or a
//! population ledger's accepted candidates, each subject an ordinary event document simulated by
//! `mantra_engine::simulate_subject`, each exposure metric by the engine's derived metrics, and
//! each exposure ratio paired per subject. A perpetrator arm simulates the perpetrator's own
//! compiled package first and hands its unbound liver concentration to the victim as the
//! interaction covariate's series. Every requested subject stays in the denominators; a failure
//! is recorded with its reason, never dropped.

use crate::compile::{compile, Compiled};
use crate::compound::PbpkCompound;
use crate::model::{Analyte, Matrix, Observation, PbpkModel, ResidualError};
use crate::protocol::{Arm, ExposureKind, ExposureMetric, PbpkProtocol, Regimen};
use crate::refuse;
use crate::system::{OrganKind, PbpkSystem};
use crate::{digest_of, sha256_hex};
use mantra_data::{
    compile_event_document, CanonicalEventDocument, SegmentedPopulation, SubjectEvents,
};
use mantra_engine::covariates::bind_series_backed_covariates;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, MetricStatus, DERIVED_METRIC_REQUEST_SCHEMA,
};
use mantra_engine::{simulate_subject, PredictionRecordState};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_qsp::cohort::Ledger;
use mantra_types::math;
use mantra_types::quantile::{quantile, QuantileType};
use mantra_types::Result;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const TRIAL_REPORT_SCHEMA: &str = "mantra.pbpk-trial-report/v1alpha1";
/// The subject id of the model's own values.
pub const TYPICAL_SUBJECT: &str = "typical";
/// The perpetrator model's internal observation of its unbound liver concentration.
const PERPETRATOR_OBSERVATION: &str = "liver_unbound";

/// What a trial reads.
#[derive(Clone, Copy)]
pub struct TrialInputs<'a> {
    pub system: &'a PbpkSystem,
    pub model: &'a PbpkModel,
    pub compounds: &'a [PbpkCompound],
    pub compiled: &'a Compiled,
    pub protocol: &'a PbpkProtocol,
    /// A population ledger: its accepted candidates are the subjects; absent, the typical subject.
    pub ledger: Option<&'a Ledger>,
    pub policy: &'a RuntimePolicy,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrialReport {
    pub schema_version: String,
    pub protocol: String,
    pub model_semantic_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<PopulationSource>,
    pub threads: usize,
    pub subjects: Vec<SubjectRecord>,
    pub arms: Vec<ArmResult>,
    /// Every sampled prediction: the trajectories at the protocol's times.
    pub samples: Vec<SampleRow>,
    pub metrics: Vec<MetricRow>,
    pub metric_summaries: Vec<MetricSummary>,
    pub ratios: Vec<RatioRow>,
    pub ratio_summaries: Vec<RatioSummary>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationSource {
    pub ledger_sha256: String,
    pub accepted: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectRecord {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate: Option<usize>,
    /// The parameters that differ from the compiled values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parameters: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArmResult {
    pub id: String,
    pub subjects_requested: usize,
    pub subjects_simulated: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<SubjectFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perpetrator: Option<PerpetratorResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectFailure {
    pub subject: String,
    pub stage: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PerpetratorResult {
    pub compound: String,
    pub model_semantic_hash: String,
    pub covariate: String,
    pub series_step: f64,
    pub series_points: usize,
    /// The typical subject's series, for plots.
    pub typical_series: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleRow {
    pub arm: String,
    pub subject: String,
    pub observation: String,
    pub time: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricRow {
    pub arm: String,
    pub subject: String,
    pub metric: String,
    pub observation: String,
    pub kind: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricSummary {
    pub arm: String,
    pub metric: String,
    pub requested: usize,
    pub evaluated: usize,
    #[serde(flatten)]
    pub distribution: Distribution,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RatioRow {
    pub ratio: String,
    pub subject: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RatioSummary {
    pub ratio: String,
    pub metric: String,
    pub arm: String,
    pub reference: String,
    pub requested: usize,
    pub evaluated: usize,
    #[serde(flatten)]
    pub distribution: Distribution,
}

/// A distribution over subjects: absent where no value was evaluated or one is not positive.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometric_mean: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p05: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<f64>,
}

impl Distribution {
    fn of(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let geometric_mean = values.iter().all(|v| *v > 0.0).then(|| {
            math::exp(values.iter().map(|v| math::ln(*v)).sum::<f64>() / values.len() as f64)
        });
        let q = |p: f64| quantile(values, p, QuantileType::Type7).0;
        Self {
            geometric_mean,
            median: q(0.5),
            p05: q(0.05),
            p95: q(0.95),
            minimum: values.iter().copied().reduce(f64::min),
            maximum: values.iter().copied().reduce(f64::max),
        }
    }
}

/// A subject: its id and the plan it runs under.
struct Subject {
    record: SubjectRecord,
    plan: ExecutableModelPlan,
    package: ModelPackage,
}

/// The subjects of a trial: the typical subject, or each accepted candidate of the ledger.
fn subjects(inputs: &TrialInputs<'_>) -> Result<Vec<Subject>> {
    match inputs.ledger {
        None => Ok(vec![Subject {
            record: SubjectRecord {
                id: TYPICAL_SUBJECT.into(),
                candidate: None,
                parameters: BTreeMap::new(),
            },
            plan: inputs.compiled.plan.clone(),
            package: inputs.compiled.package.clone(),
        }]),
        Some(ledger) => {
            if ledger.header.model_semantic_hash != inputs.compiled.package.semantic_hash()? {
                return Err(refuse(format!(
                    "the ledger was drawn for model `{}`, not the compiled `{}`",
                    ledger.header.model_semantic_hash,
                    inputs.compiled.package.semantic_hash()?
                )));
            }
            let mut out = Vec::new();
            for (candidate, point) in crate::population::accepted_points(ledger) {
                let package = package_at(&inputs.compiled.package, &point)?;
                let plan = package.compile()?;
                out.push(Subject {
                    record: SubjectRecord {
                        id: format!("vp_{candidate}"),
                        candidate: Some(candidate),
                        parameters: point,
                    },
                    plan,
                    package,
                });
            }
            Ok(out)
        }
    }
}

/// `package` with its population parameters at `point`; a parameter the package does not hold is
/// refused by name.
pub fn package_at(package: &ModelPackage, point: &BTreeMap<String, f64>) -> Result<ModelPackage> {
    let mut package = package.clone();
    for (id, value) in point {
        let parameter = package
            .scientific_model
            .parameters
            .iter_mut()
            .find(|p| &p.id.0 == id)
            .ok_or_else(|| refuse(format!("the package has no population parameter `{id}`")))?;
        parameter.value = *value;
    }
    Ok(package)
}

/// The shared physiology of a point: the parameters a perpetrator package also declares.
fn shared_point(point: &BTreeMap<String, f64>, package: &ModelPackage) -> BTreeMap<String, f64> {
    point
        .iter()
        .filter(|(id, _)| {
            package
                .scientific_model
                .parameters
                .iter()
                .any(|p| &&p.id.0 == id)
        })
        .map(|(id, v)| (id.clone(), *v))
        .collect()
}

/// The perpetrator's own model: the same system and template, every tissue perfusion-limited,
/// one internal observation of its unbound liver concentration.
fn perpetrator_model(inputs: &TrialInputs<'_>, compound: &str) -> Result<(PbpkModel, Compiled)> {
    let perpetrator = inputs
        .compounds
        .iter()
        .find(|c| c.id == compound)
        .ok_or_else(|| {
            refuse(format!(
                "perpetrator `{compound}` is not among the compounds given"
            ))
        })?;
    let liver = inputs
        .system
        .organ_of_kind(OrganKind::Liver)
        .ok_or_else(|| refuse("a perpetrator arm needs a liver in the system"))?;
    let model = PbpkModel {
        schema_version: inputs.model.schema_version.clone(),
        id: format!("{}_perpetrator_{}", inputs.model.id, compound),
        description: Some(format!(
            "the perpetrator `{compound}` on system `{}`, derived from model `{}` for its unbound \
             liver concentration",
            inputs.system.id, inputs.model.id
        )),
        system: inputs.model.system.clone(),
        compound: compound.to_string(),
        units: inputs.model.units.clone(),
        template: inputs.model.template.clone(),
        tissues: BTreeMap::new(),
        dosing: crate::model::Dosing {
            intravenous: true,
            extravascular: perpetrator.absorption.is_some(),
        },
        observations: vec![Observation {
            id: PERPETRATOR_OBSERVATION.into(),
            analyte: Analyte::Parent,
            matrix: Matrix::TissueUnbound {
                organ: liver.id.clone(),
            },
            error: ResidualError::Proportional { sigma_prop: 0.1 },
        }],
        allometry: inputs.model.allometry.clone(),
        interaction: None,
    };
    let compiled = compile(inputs.system, &model, std::slice::from_ref(perpetrator))?;
    Ok((model, compiled))
}

/// A record's explicit order at its time: series events first, then doses, then observations,
/// each unique (the event compiler refuses two records of one order at one time).
fn order(class: i32, source_row: usize) -> i32 {
    class * 100_000 + source_row as i32
}

/// Declares the timeline and a state start where any record is before time zero (issue #303):
/// the victim's first dose is time zero, and a perpetrator dosed before it starts the state.
fn declare_timeline(
    document: &mut serde_json::Value,
    records: &mut Vec<serde_json::Value>,
    subject: &str,
) {
    let earliest = records
        .iter()
        .filter_map(|r| r["time"].as_f64())
        .fold(f64::INFINITY, f64::min);
    if earliest < 0.0 {
        document["timeline"] = serde_json::json!({
            "origin": {
                "name": "protocol_time_zero",
                "description": "the protocol's time zero (the model compound's first dose at 0); a perpetrator may be dosed before it",
            }
        });
        records.push(serde_json::json!({
            "subject": subject,
            "time": earliest,
            "source_row": records.len(),
            "kind": "state_start",
        }));
    }
}

fn dose_records(
    records: &mut Vec<serde_json::Value>,
    subject: &str,
    regimens: &[Regimen],
    source_row: &mut usize,
) {
    for regimen in regimens {
        for time in regimen.times() {
            let mut record = serde_json::json!({
                "subject": subject,
                "time": time,
                "order": order(1, *source_row),
                "source_row": *source_row,
                "kind": "dose",
                "administration": regimen.administration,
                "amount": regimen.amount,
            });
            if let Some(d) = regimen.duration {
                record["duration"] = serde_json::json!(d);
            }
            records.push(record);
            *source_row += 1;
        }
    }
}

/// The event document of one subject in an arm: its doses, a missing observation at each
/// sampling time (or `times` of `observation` alone), and the interaction covariate's series
/// where the model declares one.
fn arm_document(
    inputs: &TrialInputs<'_>,
    arm: &Arm,
    subject: &str,
    series: Option<&[(f64, f64)]>,
    override_sampling: Option<(&str, &[f64])>,
) -> Result<CanonicalEventDocument> {
    let model = inputs.model;
    let mut records = Vec::new();
    let mut source_row = 0usize;
    dose_records(&mut records, subject, &arm.regimens, &mut source_row);
    let sampling: Vec<(String, Vec<f64>)> = match override_sampling {
        Some((observation, times)) => vec![(observation.to_string(), times.to_vec())],
        None => arm
            .sampling
            .iter()
            .map(|s| (s.observation.clone(), s.times.clone()))
            .collect(),
    };
    for (observation, times) in &sampling {
        for time in times {
            records.push(serde_json::json!({
                "subject": subject,
                "time": time,
                "order": order(2, source_row),
                "source_row": source_row,
                "endpoint": observation,
                "kind": "missing_observation",
            }));
            source_row += 1;
        }
    }
    let mut document = serde_json::json!({
        "schema_version": mantra_data::EVENTS_SCHEMA,
        "units": {
            "time": model.units.time,
            "amount": model.units.amount,
            "concentration": model.units.concentration(),
        },
    });
    if let Some(interaction) = &model.interaction {
        let covariate = &interaction.concentration_covariate;
        document["series"] = serde_json::json!([{
            "id": covariate,
            "value": {"type": "numeric", "unit": model.units.concentration(), "lower": 0.0},
            "missingness": {"policy": "forbidden"},
        }]);
        let points: Vec<(f64, f64)> = match series {
            Some(points) => points.to_vec(),
            None => {
                // No perpetrator in this arm: the covariate is zero from the start.
                let start = records
                    .iter()
                    .filter_map(|r| r["time"].as_f64())
                    .fold(0.0f64, f64::min);
                vec![(start, 0.0)]
            }
        };
        for (time, value) in points {
            records.push(serde_json::json!({
                "subject": subject,
                "time": time,
                "order": order(0, source_row),
                "source_row": source_row,
                "kind": "series_event",
                "series": covariate,
                "value": value,
            }));
            source_row += 1;
        }
    }
    declare_timeline(&mut document, &mut records, subject);
    document["records"] = serde_json::Value::Array(records);
    serde_json::from_value(document).map_err(|e| {
        refuse(format!(
            "trial: the arm's event document does not read: {e}"
        ))
    })
}

/// The perpetrator's unbound liver concentration on the arm's grid for one subject.
fn perpetrator_series(
    inputs: &TrialInputs<'_>,
    arm: &Arm,
    perpetrator: &(PbpkModel, Compiled),
    subject: &SubjectRecord,
) -> Result<Vec<(f64, f64)>> {
    let regimen = arm.perpetrator.as_ref().expect("a perpetrator arm");
    let (model, compiled) = perpetrator;
    let shared = shared_point(&subject.parameters, &compiled.package);
    let plan = if shared.is_empty() {
        compiled.plan.clone()
    } else {
        package_at(&compiled.package, &shared)?.compile()?
    };
    let horizon = inputs.protocol.horizon(arm);
    let start = regimen
        .regimens
        .iter()
        .map(|r| r.start)
        .chain(arm.regimens.iter().map(|r| r.start))
        .fold(0.0f64, f64::min);
    let n = ((horizon - start) / regimen.series_step).ceil() as usize;
    let times: Vec<f64> = (0..=n)
        .map(|i| start + i as f64 * regimen.series_step)
        .filter(|t| *t <= horizon + 1e-12)
        .collect();
    let mut records = Vec::new();
    let mut source_row = 0usize;
    dose_records(
        &mut records,
        &subject.id,
        &regimen.regimens,
        &mut source_row,
    );
    for time in &times {
        records.push(serde_json::json!({
            "subject": subject.id,
            "time": time,
            "order": order(2, source_row),
            "source_row": source_row,
            "endpoint": PERPETRATOR_OBSERVATION,
            "kind": "missing_observation",
        }));
        source_row += 1;
    }
    let mut document = serde_json::json!({
        "schema_version": mantra_data::EVENTS_SCHEMA,
        "units": {
            "time": model.units.time,
            "amount": model.units.amount,
            "concentration": model.units.concentration(),
        },
    });
    declare_timeline(&mut document, &mut records, &subject.id);
    document["records"] = serde_json::Value::Array(records);
    let document: CanonicalEventDocument = serde_json::from_value(document).map_err(|e| {
        refuse(format!(
            "trial: the perpetrator's event document does not read: {e}"
        ))
    })?;
    let population = compile_event_document(&document)?;
    let events = &population.subjects[0];
    let predictions = simulate_subject(&plan, events, &[], inputs.policy.generic_ode_solver)?;
    let mut series: Vec<(f64, f64)> = predictions
        .iter()
        .filter(|p| p.record_state == PredictionRecordState::Missing)
        .map(|p| (p.time, p.prediction))
        .collect();
    series.sort_by(|a, b| a.0.total_cmp(&b.0));
    if series.iter().any(|(_, v)| !v.is_finite() || *v < 0.0) {
        return Err(refuse(format!(
            "trial: the perpetrator's unbound liver concentration is not a non-negative finite \
             number everywhere on the grid of arm `{}`",
            arm.id
        )));
    }
    Ok(series)
}

/// The typical subject's event population of an arm (no perpetrator series): what the audits
/// read.
pub fn typical_population(
    inputs: &TrialInputs<'_>,
    arm: &Arm,
    override_sampling: Option<(&str, &[f64])>,
) -> Result<SegmentedPopulation> {
    let document = arm_document(inputs, arm, TYPICAL_SUBJECT, None, override_sampling)?;
    compile_event_document(&document)
}

/// The typical subject's predictions of `observation` at `times` in `arm`.
pub fn typical_predictions(
    inputs: &TrialInputs<'_>,
    arm: &Arm,
    observation: &str,
    times: &[f64],
) -> Result<Vec<Option<f64>>> {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    if sorted.len() != times.len() {
        return Err(refuse("typical predictions: the times are not distinct"));
    }
    let perpetrator = match &arm.perpetrator {
        Some(p) => Some(perpetrator_model(inputs, &p.compound)?),
        None => None,
    };
    let subject = SubjectRecord {
        id: TYPICAL_SUBJECT.into(),
        candidate: None,
        parameters: BTreeMap::new(),
    };
    let series = match &perpetrator {
        Some(p) => Some(perpetrator_series(inputs, arm, p, &subject)?),
        None => None,
    };
    let document = arm_document(
        inputs,
        arm,
        TYPICAL_SUBJECT,
        series.as_deref(),
        Some((observation, &sorted)),
    )?;
    let population = compile_event_document(&document)?;
    let plan =
        bind_series_backed_covariates(inputs.compiled.plan.clone(), &population.declarations)?;
    let predictions = simulate_subject(
        &plan,
        &population.subjects[0],
        &[],
        inputs.policy.generic_ode_solver,
    )?;
    Ok(times
        .iter()
        .map(|t| {
            predictions
                .iter()
                .find(|p| p.time == *t && p.record_state == PredictionRecordState::Missing)
                .map(|p| p.prediction)
                .filter(|v| v.is_finite())
        })
        .collect())
}

fn metric_request(metric: &ExposureMetric) -> Result<DerivedMetricRequest> {
    let kind = match metric.kind {
        ExposureKind::Auc => serde_json::json!({"id": metric.id, "kind": "integral"}),
        ExposureKind::Cmax => serde_json::json!({"id": metric.id, "kind": "maximum"}),
        ExposureKind::Tmax => {
            serde_json::json!({"id": metric.id, "kind": "time_of_maximum", "tie": "first"})
        }
        ExposureKind::ValueAtEnd => serde_json::json!({
            "id": metric.id, "kind": "value_at_time", "time": metric.window.end, "event_side": "before"
        }),
    };
    serde_json::from_value(serde_json::json!({
        "schema_version": DERIVED_METRIC_REQUEST_SCHEMA,
        "target": {"endpoint": metric.observation},
        "trajectory": {
            "kind": "continuous_prediction",
            "window": {"start": metric.window.start, "end": metric.window.end},
            "event_side": "after",
            "end_event_side": "before",
        },
        "metrics": [kind],
    }))
    .map_err(|e| {
        refuse(format!(
            "trial: the derived-metric request for `{}` does not read: {e}",
            metric.id
        ))
    })
}

/// One subject's results in one arm.
struct SubjectArmResult {
    samples: Vec<SampleRow>,
    metrics: Vec<MetricRow>,
    failure: Option<SubjectFailure>,
}

fn simulate_subject_in_arm(
    inputs: &TrialInputs<'_>,
    arm: &Arm,
    subject: &Subject,
    perpetrator: Option<&(PbpkModel, Compiled)>,
    requests: &[(ExposureMetric, DerivedMetricRequest)],
) -> SubjectArmResult {
    let mut out = SubjectArmResult {
        samples: Vec::new(),
        metrics: Vec::new(),
        failure: None,
    };
    let fail = |stage: &str, reason: String| SubjectFailure {
        subject: subject.record.id.clone(),
        stage: stage.into(),
        reason,
    };
    let series = match perpetrator {
        Some(p) => match perpetrator_series(inputs, arm, p, &subject.record) {
            Ok(s) => Some(s),
            Err(e) => {
                out.failure = Some(fail("perpetrator", e.to_string()));
                return out;
            }
        },
        None => None,
    };
    let document = match arm_document(inputs, arm, &subject.record.id, series.as_deref(), None) {
        Ok(d) => d,
        Err(e) => {
            out.failure = Some(fail("events", e.to_string()));
            return out;
        }
    };
    let population = match compile_event_document(&document) {
        Ok(p) => p,
        Err(e) => {
            out.failure = Some(fail("events", e.to_string()));
            return out;
        }
    };
    let plan = match bind_series_backed_covariates(subject.plan.clone(), &population.declarations) {
        Ok(p) => p,
        Err(e) => {
            out.failure = Some(fail("covariates", e.to_string()));
            return out;
        }
    };
    let events: &SubjectEvents = &population.subjects[0];
    let predictions = match simulate_subject(&plan, events, &[], inputs.policy.generic_ode_solver) {
        Ok(p) => p,
        Err(e) => {
            out.failure = Some(fail("solve", e.to_string()));
            return out;
        }
    };
    for p in predictions
        .iter()
        .filter(|p| p.record_state == PredictionRecordState::Missing)
    {
        let observation = plan.model.endpoints[p.endpoint].id.0.clone();
        out.samples.push(SampleRow {
            arm: arm.id.clone(),
            subject: subject.record.id.clone(),
            observation,
            time: p.time,
            value: p.prediction.is_finite().then_some(p.prediction),
        });
    }
    let model_hash = match subject.package.semantic_hash() {
        Ok(h) => h,
        Err(e) => {
            out.failure = Some(fail("hash", e.to_string()));
            return out;
        }
    };
    for (metric, request) in requests {
        let row = |status: String, value: Option<f64>| MetricRow {
            arm: arm.id.clone(),
            subject: subject.record.id.clone(),
            metric: metric.id.clone(),
            observation: metric.observation.clone(),
            kind: metric.kind.name().into(),
            status,
            value,
        };
        match compute_derived_metrics(&plan, &population, request, inputs.policy, &model_hash) {
            Ok(report) => {
                let result = report
                    .results
                    .iter()
                    .find(|r| r.subject.0 == subject.record.id)
                    .and_then(|r| r.metrics.iter().find(|m| m.id == metric.id));
                match result {
                    Some(m) => {
                        let value = match metric.kind {
                            ExposureKind::Tmax => m.time,
                            _ => m.value,
                        };
                        let status = serde_json::to_value(m.status)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_else(|| format!("{:?}", m.status));
                        let value = if m.status == MetricStatus::Ok {
                            value
                        } else {
                            None
                        };
                        out.metrics.push(row(status, value));
                    }
                    None => out.metrics.push(row("missing".into(), None)),
                }
            }
            Err(e) => out.metrics.push(row(format!("failed: {e}"), None)),
        }
    }
    out
}

/// Runs the trial.
pub fn run(inputs: &TrialInputs<'_>) -> Result<TrialReport> {
    inputs.protocol.validate_against(inputs.model)?;
    let subjects = subjects(inputs)?;
    let requests: Vec<(ExposureMetric, DerivedMetricRequest)> = inputs
        .protocol
        .exposure_metrics
        .iter()
        .map(|m| metric_request(m).map(|r| (m.clone(), r)))
        .collect::<Result<_>>()?;
    let threads = inputs.policy.num_threads;
    let mut arms = Vec::new();
    let mut samples = Vec::new();
    let mut metrics = Vec::new();
    for arm in &inputs.protocol.arms {
        let perpetrator = match &arm.perpetrator {
            Some(p) => Some(perpetrator_model(inputs, &p.compound)?),
            None => None,
        };
        let arm_requests: Vec<(ExposureMetric, DerivedMetricRequest)> = requests
            .iter()
            .filter(|(m, _)| arm.sampling.iter().any(|s| s.observation == m.observation))
            .cloned()
            .collect();
        let results = mantra_exec::scope(threads, || {
            mantra_exec::map(mantra_exec::Axis::Subject, &subjects, |subject| {
                simulate_subject_in_arm(inputs, arm, subject, perpetrator.as_ref(), &arm_requests)
            })
        })?;
        let mut failures = Vec::new();
        let mut simulated = 0usize;
        for result in results {
            match result.failure {
                Some(f) => failures.push(f),
                None => simulated += 1,
            }
            samples.extend(result.samples);
            metrics.extend(result.metrics);
        }
        let perpetrator_result = match (&arm.perpetrator, &perpetrator) {
            (Some(regimen), Some(p)) => {
                let typical = SubjectRecord {
                    id: TYPICAL_SUBJECT.into(),
                    candidate: None,
                    parameters: BTreeMap::new(),
                };
                let series = perpetrator_series(inputs, arm, p, &typical)?;
                Some(PerpetratorResult {
                    compound: regimen.compound.clone(),
                    model_semantic_hash: p.1.package.semantic_hash()?,
                    covariate: inputs
                        .model
                        .interaction
                        .as_ref()
                        .map(|i| i.concentration_covariate.clone())
                        .unwrap_or_default(),
                    series_step: regimen.series_step,
                    series_points: series.len(),
                    typical_series: series,
                })
            }
            _ => None,
        };
        arms.push(ArmResult {
            id: arm.id.clone(),
            subjects_requested: subjects.len(),
            subjects_simulated: simulated,
            failures,
            perpetrator: perpetrator_result,
        });
    }
    // Summaries and ratios.
    let mut metric_summaries = Vec::new();
    for arm in &inputs.protocol.arms {
        for (metric, _) in &requests {
            if !arm
                .sampling
                .iter()
                .any(|s| s.observation == metric.observation)
            {
                continue;
            }
            let values: Vec<f64> = metrics
                .iter()
                .filter(|m| m.arm == arm.id && m.metric == metric.id)
                .filter_map(|m| m.value)
                .collect();
            metric_summaries.push(MetricSummary {
                arm: arm.id.clone(),
                metric: metric.id.clone(),
                requested: subjects.len(),
                evaluated: values.len(),
                distribution: Distribution::of(&values),
            });
        }
    }
    let mut ratios = Vec::new();
    let mut ratio_summaries = Vec::new();
    for ratio in &inputs.protocol.exposure_ratios {
        let mut values = Vec::new();
        for subject in &subjects {
            let find = |arm: &str| {
                metrics.iter().find(|m| {
                    m.arm == arm && m.metric == ratio.metric && m.subject == subject.record.id
                })
            };
            let (num, den) = (find(&ratio.arm), find(&ratio.reference));
            let (status, value) = match (num.and_then(|m| m.value), den.and_then(|m| m.value)) {
                (Some(n), Some(d)) if d != 0.0 && (n / d).is_finite() => {
                    ("ok".to_string(), Some(n / d))
                }
                (Some(_), Some(_)) => ("reference_zero".to_string(), None),
                (None, _) => (
                    format!(
                        "arm_{}",
                        num.map(|m| m.status.as_str()).unwrap_or("missing")
                    ),
                    None,
                ),
                (_, None) => (
                    format!(
                        "reference_{}",
                        den.map(|m| m.status.as_str()).unwrap_or("missing")
                    ),
                    None,
                ),
            };
            if let Some(v) = value {
                values.push(v);
            }
            ratios.push(RatioRow {
                ratio: ratio.id.clone(),
                subject: subject.record.id.clone(),
                status,
                value,
            });
        }
        ratio_summaries.push(RatioSummary {
            ratio: ratio.id.clone(),
            metric: ratio.metric.clone(),
            arm: ratio.arm.clone(),
            reference: ratio.reference.clone(),
            requested: subjects.len(),
            evaluated: values.len(),
            distribution: Distribution::of(&values),
        });
    }
    Ok(TrialReport {
        schema_version: TRIAL_REPORT_SCHEMA.into(),
        protocol: inputs.protocol.id.clone(),
        model_semantic_hash: inputs.compiled.package.semantic_hash()?,
        population: inputs.ledger.map(|l| PopulationSource {
            ledger_sha256: l.sha256.clone(),
            accepted: subjects.len(),
        }),
        threads: threads.unwrap_or(1),
        subjects: subjects.into_iter().map(|s| s.record).collect(),
        arms,
        samples,
        metrics,
        metric_summaries,
        ratios,
        ratio_summaries,
    })
}

/// The digest of a report's results apart from the thread count: equal across thread counts.
pub fn result_digest(report: &TrialReport) -> Result<String> {
    let mut value = serde_json::to_value(report).map_err(|e| refuse(e.to_string()))?;
    value["threads"] = serde_json::Value::Null;
    let bytes = serde_json_canonicalizer::to_vec(&value).map_err(|e| refuse(e.to_string()))?;
    Ok(sha256_hex(&bytes))
}

/// The digest of the whole report.
pub fn report_digest(report: &TrialReport) -> Result<String> {
    digest_of(report)
}
