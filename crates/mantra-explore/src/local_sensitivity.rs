//! Local parametric sensitivity of a model endpoint (issue #65): per-parameter curves over time
//! for a longitudinal endpoint and per-parameter bars for point metrics (#64 derived metrics).
//!
//! A sensitivity is only meaningful with its definition stated, so the request carries three
//! required choices that are never defaulted: the **definition** (`absolute`, `relative` or
//! `scaled` by declared parameter spreads), the **chart** (each parameter's own model chart, whose
//! label the report names, or the natural scale) and the **realisation** (the trace context:
//! typical, explicit individual latents, or a fitted conditional mode).
//!
//! Longitudinal curves are *exact*: the endpoint prediction at each requested time (event times or
//! not, as in output traces) with its first-order forward derivative from the same kernels the
//! likelihood derivatives use. Metric sensitivities are central finite differences of the derived
//! metric in the model chart, with a step-doubling error estimate, because a metric of a trajectory
//! has no parameter gradient in the engine; the report says which source each number has.
//! A failed evaluation or an undefined quantity is a typed row/entry and stays in the denominators.

use crate::report::Lineage;
use crate::request::AnchorSpec;
use mantra_data::SegmentedPopulation;
use mantra_engine::derived_metrics::{
    compute_derived_metrics, DerivedMetricRequest, PopulationSpec,
};
use mantra_engine::output_trace::{
    compute_output_trace_sensitivities, OutputTraceInputs, OutputTraceRequest, RowOrigin, Side,
    ValueStatus,
};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const SENSITIVITY_REQUEST_SCHEMA: &str = "mantra.local-sensitivity-request/v1alpha1";
pub const SENSITIVITY_REPORT_SCHEMA: &str = "mantra.local-sensitivity-report/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensitivityRequest {
    pub schema_version: String,
    pub anchor: AnchorSpec,
    pub target: SensitivityTarget,
    /// Declared population parameters to report, in report order. Absent: every declared
    /// population parameter in the model's own order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Vec<String>>,
    pub definition: SensitivityDefinition,
    pub chart: SensitivityChart,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SensitivityTarget {
    /// Endpoint predictions along an output-trace schedule (`events`, `times` or their union).
    /// The trace request's context is the realisation; it carries no quantities.
    Trajectory { trace: OutputTraceRequest },
    /// #64 derived metrics of every subject under the typical realisation (the request's
    /// `population` must be `typical`). Sensitivities are central differences in the model chart
    /// with step `finite_difference_step` (a coordinate step, required, never defaulted).
    DerivedMetrics {
        request: Box<DerivedMetricRequest>,
        finite_difference_step: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SensitivityDefinition {
    /// `d y / d c`, in output units per chart unit.
    Absolute,
    /// `(d y / d c) / y`: the fractional change of `y` per chart unit. On the log chart this is the
    /// elasticity `d ln y / d ln theta` (percent change in `y` per percent change in `theta`).
    /// Undefined (a typed entry, not zero) where `y = 0`.
    Relative,
    /// `(d y / d c) * s`, the change in `y` across a caller-declared spread `s` of the parameter,
    /// expressed in chart units (an SD or a range the caller states: it is never inferred). Every
    /// reported parameter needs one; a random effect takes the entry for its own id.
    Scaled { scales: BTreeMap<String, f64> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SensitivityChart {
    /// The coordinate each parameter's domain declares (`log_CL` for a positive parameter,
    /// the identity for a real one, `logit_` for a bounded one, ...); labelled in the report.
    ModelChart,
    /// The parameter's natural value (`d y / d theta`).
    Natural,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SensitivitySource {
    /// First-order forward derivative through the kernel (dual numbers / forward sensitivities).
    ExactForward,
    /// Central finite difference in the model chart; `error_estimate` is the step-doubling gap.
    CentralFiniteDifference,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensitivityReport {
    pub schema_version: String,
    pub lineage: Lineage,
    pub anchor_kind: String,
    /// The objective the anchor estimate was fitted under, when the anchor is a fit result that
    /// declares a non-default one (issue #252). These sensitivities do not depend on it: they
    /// differentiate the structural prediction at the anchor's values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_objective: Option<String>,
    pub definition: SensitivityDefinition,
    pub chart: SensitivityChart,
    /// One sentence stating exactly what every number is.
    pub statement: String,
    pub source: SensitivitySource,
    /// Reported parameters, and the label of the chart coordinate each is differentiated in.
    pub parameters: Vec<String>,
    pub coordinate_labels: Vec<String>,
    pub natural_values: Vec<f64>,
    /// Subject-level random effects, in the order of `random_effect_sensitivities` (trajectory only).
    pub random_effects: Vec<String>,
    pub trajectory_rows: Vec<TrajectorySensitivityRow>,
    pub metric_rows: Vec<MetricSensitivityRow>,
    pub denominators: SensitivityDenominators,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensitivityDenominators {
    pub requested: usize,
    pub ok: usize,
    /// Rows whose value or derivative could not be produced (typed, kept).
    pub failed: usize,
    /// Individual (row, parameter) entries left undefined by the definition (zero value for a
    /// relative sensitivity, a vanishing chart Jacobian, a missing scale), counted among `ok` rows.
    pub undefined_entries: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrajectorySensitivityRow {
    pub subject: String,
    pub endpoint: String,
    pub time: f64,
    pub origin: RowOrigin,
    pub side: Side,
    pub status: ValueStatus,
    /// The residual-free endpoint prediction `y` the sensitivities are of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// One entry per reported parameter (`None` where undefined), then per random effect below.
    pub sensitivities: Vec<Option<f64>>,
    pub random_effect_sensitivities: Vec<Option<f64>>,
    /// Occasion, period and group effects of this subject, one self-describing entry each, taken
    /// in the model's own coordinate (no chart) and the request's definition. A coordinate other
    /// than the one in force at the row is non-zero only through carried-over state.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latent_sensitivities: Vec<LatentSensitivity>,
    /// The occasion group, occasion and period group in force at the row, where the model has them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion_group: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occasion: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub period_group: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LatentSensitivity {
    pub level: mantra_engine::output_trace::LatentLevel,
    pub effect: String,
    /// The occasion or period group the effect belongs to; absent for a group-level effect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    /// `None` where the definition leaves it undefined (counted in `undefined_entries`).
    pub sensitivity: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricSensitivityRow {
    pub subject: String,
    pub metric: String,
    /// `value` or `time` of the derived metric.
    pub quantity: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    pub sensitivities: Vec<Option<f64>>,
    /// Per parameter: `|D(h) - D(2h)| / 3`, the leading truncation error of the central difference,
    /// in the same definition and chart as `sensitivities`.
    pub error_estimate: Vec<Option<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl SensitivityRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SENSITIVITY_REQUEST_SCHEMA {
            return Err(format!(
                "unsupported local-sensitivity request schema_version `{}`; expected `{SENSITIVITY_REQUEST_SCHEMA}`",
                self.schema_version
            ));
        }
        if let Some(names) = &self.parameters {
            if names.is_empty() {
                return Err("`parameters`, when given, must name at least one parameter".into());
            }
        }
        if let SensitivityDefinition::Scaled { scales } = &self.definition {
            if let Some((id, _)) = scales.iter().find(|(_, s)| !(s.is_finite() && **s > 0.0)) {
                return Err(format!("scale for `{id}` must be finite and positive"));
            }
        }
        match &self.target {
            SensitivityTarget::Trajectory { trace } => {
                if !trace.row_quantities.is_empty()
                    || !trace.subject_quantities.is_empty()
                    || !trace.run_quantities.is_empty()
                {
                    return Err("a trajectory target takes the trace's context and schedule only; quantities are not differentiated".into());
                }
            }
            SensitivityTarget::DerivedMetrics {
                request,
                finite_difference_step,
            } => {
                if !matches!(request.population, PopulationSpec::Typical) {
                    return Err("derived-metric sensitivities are defined for `population: typical` only (one deterministic realisation); individual and stochastic layers are rejected, not approximated".into());
                }
                if let Some(metric) = request
                    .metrics
                    .iter()
                    .find(|m| !crate::request::smooth_scalar(&m.kind))
                {
                    return Err(format!(
                        "metric {} is not a real-valued metric (an indicator, count, event time, \
                         series or episode list): a parameter sensitivity reads a value or a time",
                        metric.id
                    ));
                }
                if !(finite_difference_step.is_finite() && *finite_difference_step > 0.0) {
                    return Err("`finite_difference_step` must be finite and positive".into());
                }
            }
        }
        Ok(())
    }
}

/// The natural-scale derivative of the chart coordinate map `d theta / d c` of each parameter.
fn chart_jacobians(plan: &ExecutableModelPlan) -> Vec<f64> {
    plan.fixed_parameter_ids
        .iter()
        .map(|id| {
            let parameter = plan
                .model
                .parameters
                .iter()
                .find(|p| p.id == *id)
                .expect("compiled fixed parameter");
            parameter.domain.coordinate_derivatives(parameter.value).0
        })
        .collect()
}

struct Resolved {
    /// Index into `plan.fixed_parameter_ids` of each reported parameter.
    indices: Vec<usize>,
    names: Vec<String>,
}

fn resolve_parameters(
    plan: &ExecutableModelPlan,
    request: &SensitivityRequest,
) -> Result<Resolved, String> {
    let all: Vec<String> = plan
        .fixed_parameter_ids
        .iter()
        .map(|i| i.0.clone())
        .collect();
    let names = request.parameters.clone().unwrap_or_else(|| all.clone());
    let mut indices = Vec::new();
    for name in &names {
        let index = all
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("`{name}` is not a declared population parameter"))?;
        if indices.contains(&index) {
            return Err(format!("parameter `{name}` is listed twice"));
        }
        indices.push(index);
    }
    if let SensitivityDefinition::Scaled { scales } = &request.definition {
        for name in &names {
            if !scales.contains_key(name) {
                return Err(format!(
                    "definition `scaled` needs a declared scale for parameter `{name}`"
                ));
            }
        }
    }
    Ok(Resolved { indices, names })
}

/// Applies the chart and definition to one model-chart derivative `d y / d c_j`. `None` carries the
/// reason an entry is undefined; it is counted, never replaced by zero.
fn convert(
    native: f64,
    y: f64,
    jacobian: Option<f64>,
    scale: Option<f64>,
    chart: SensitivityChart,
    definition: &SensitivityDefinition,
) -> Result<f64, &'static str> {
    let in_chart = match (chart, jacobian) {
        (SensitivityChart::ModelChart, _) | (_, None) => native,
        (SensitivityChart::Natural, Some(j)) => {
            if !(j.is_finite() && j != 0.0) {
                return Err("the chart map has a vanishing derivative at this value (natural-scale derivative undefined)");
            }
            native / j
        }
    };
    let value = match definition {
        SensitivityDefinition::Absolute => in_chart,
        SensitivityDefinition::Relative => {
            if y == 0.0 {
                return Err("relative sensitivity is undefined where the value is zero");
            }
            in_chart / y
        }
        SensitivityDefinition::Scaled { .. } => match scale {
            Some(s) => in_chart * s,
            None => return Err("no scale declared for this quantity"),
        },
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err("the sensitivity is not finite")
    }
}

fn statement(request: &SensitivityRequest, plan: &ExecutableModelPlan) -> String {
    let chart = match request.chart {
        SensitivityChart::ModelChart => {
            "each parameter's model chart coordinate (log for a positive parameter)".to_string()
        }
        SensitivityChart::Natural => "the parameter's natural value".to_string(),
    };
    let definition = match &request.definition {
        SensitivityDefinition::Absolute => "absolute (d y / d c)".to_string(),
        SensitivityDefinition::Relative => "relative ((d y / d c) / y)".to_string(),
        SensitivityDefinition::Scaled { .. } => {
            "scaled (d y / d c times a declared spread)".to_string()
        }
    };
    let what = match &request.target {
        SensitivityTarget::Trajectory { trace } => {
            let context = match trace.context {
                mantra_engine::output_trace::TraceContext::TypicalForSubject => {
                    "typical (every random effect zero)"
                }
                mantra_engine::output_trace::TraceContext::ExplicitLatents { .. } => {
                    "the caller's explicit individual latent values"
                }
                mantra_engine::output_trace::TraceContext::ConditionalModes { .. } => {
                    "the supplied conditional modes"
                }
            };
            format!("the residual-free endpoint prediction at the requested times, realisation {context}, exact first-order forward derivative")
        }
        SensitivityTarget::DerivedMetrics { .. } => {
            "the #64 derived metric under the typical realisation, central finite difference"
                .to_string()
        }
    };
    let _ = plan;
    format!("Sensitivity of {what}; definition {definition}; chart {chart}.")
}

pub fn run_sensitivity(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &SensitivityRequest,
    policy: &RuntimePolicy,
    lineage: Lineage,
    anchor_kind: &str,
) -> Result<SensitivityReport, String> {
    request.validate()?;
    let resolved = resolve_parameters(plan, request)?;
    let jacobians = chart_jacobians(plan);
    let labels_all = plan.fixed_coordinate_labels();
    let coordinate_labels: Vec<String> = resolved
        .indices
        .iter()
        .map(|&i| match request.chart {
            SensitivityChart::ModelChart => labels_all[i].clone(),
            SensitivityChart::Natural => plan.fixed_parameter_ids[i].0.clone(),
        })
        .collect();
    let values = plan.fixed_parameter_values();
    let natural_values: Vec<f64> = resolved.indices.iter().map(|&i| values[i].1).collect();
    let scale_of = |name: &str| match &request.definition {
        SensitivityDefinition::Scaled { scales } => scales.get(name).copied(),
        _ => None,
    };
    let mut report = SensitivityReport {
        schema_version: SENSITIVITY_REPORT_SCHEMA.into(),
        statement: statement(request, plan),
        source: match request.target {
            SensitivityTarget::Trajectory { .. } => SensitivitySource::ExactForward,
            SensitivityTarget::DerivedMetrics { .. } => SensitivitySource::CentralFiniteDifference,
        },
        lineage: lineage.clone(),
        anchor_kind: anchor_kind.into(),
        anchor_objective: None,
        definition: request.definition.clone(),
        chart: request.chart,
        parameters: resolved.names.clone(),
        coordinate_labels,
        natural_values,
        random_effects: Vec::new(),
        trajectory_rows: Vec::new(),
        metric_rows: Vec::new(),
        denominators: SensitivityDenominators {
            requested: 0,
            ok: 0,
            failed: 0,
            undefined_entries: 0,
        },
    };
    let mut undefined = 0usize;
    match &request.target {
        SensitivityTarget::Trajectory { trace } => {
            let inputs = OutputTraceInputs {
                model_hash: lineage.model_sha256.clone(),
                event_fingerprint: lineage.events_sha256.clone(),
                solver: policy.generic_ode_solver,
                threads: policy.num_threads.unwrap_or(1).max(1),
                evaluation: None,
            };
            let trace_report = compute_output_trace_sensitivities(plan, population, trace, &inputs)
                .map_err(|e| e.to_string())?;
            report.random_effects = trace_report.eta_ids.iter().map(|i| i.0.clone()).collect();
            report.denominators.requested = trace_report.requested_rows;
            for row in trace_report.rows {
                let ok = row.status == ValueStatus::Ok;
                let y = row.value.unwrap_or(f64::NAN);
                let mut entries = Vec::new();
                let mut random = Vec::new();
                let mut latent = Vec::new();
                if ok {
                    for (&i, name) in resolved.indices.iter().zip(&resolved.names) {
                        let entry = convert(
                            row.fixed_log_derivatives[i],
                            y,
                            Some(jacobians[i]),
                            scale_of(name),
                            request.chart,
                            &request.definition,
                        );
                        undefined += usize::from(entry.is_err());
                        entries.push(entry.ok());
                    }
                    for (k, id) in trace_report.eta_ids.iter().enumerate() {
                        // A random effect has no chart: it is differentiated as the model's own
                        // coordinate, whatever the chart choice for population parameters.
                        let entry = convert(
                            row.eta_derivatives[k],
                            y,
                            None,
                            scale_of(&id.0),
                            SensitivityChart::ModelChart,
                            &request.definition,
                        );
                        undefined += usize::from(entry.is_err());
                        random.push(entry.ok());
                    }
                    for entry in &row.latent_derivatives {
                        let converted = convert(
                            entry.derivative,
                            y,
                            None,
                            scale_of(&entry.effect.0),
                            SensitivityChart::ModelChart,
                            &request.definition,
                        );
                        undefined += usize::from(converted.is_err());
                        latent.push(LatentSensitivity {
                            level: entry.level,
                            effect: entry.effect.0.clone(),
                            index: entry.index,
                            sensitivity: converted.ok(),
                        });
                    }
                    report.denominators.ok += 1;
                } else {
                    report.denominators.failed += 1;
                }
                report.trajectory_rows.push(TrajectorySensitivityRow {
                    subject: row.subject,
                    endpoint: row.endpoint.0,
                    time: row.time,
                    origin: row.origin,
                    side: row.side,
                    status: row.status,
                    value: row.value,
                    sensitivities: entries,
                    random_effect_sensitivities: random,
                    latent_sensitivities: latent,
                    occasion_group: row.occasion_group,
                    occasion: row.occasion,
                    period_group: row.period_group,
                    reason: row.reason,
                });
            }
        }
        SensitivityTarget::DerivedMetrics {
            request: metrics,
            finite_difference_step,
        } => {
            metric_sensitivities(
                plan,
                population,
                metrics,
                *finite_difference_step,
                policy,
                &lineage.model_sha256,
                request,
                &resolved,
                &jacobians,
                &mut report,
                &mut undefined,
            )?;
        }
    }
    report.denominators.undefined_entries = undefined;
    Ok(report)
}

/// One evaluation of every (subject, metric, quantity) of the request at `plan`.
type MetricTable = BTreeMap<(String, String, &'static str), Result<f64, String>>;

fn metric_table(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    request: &DerivedMetricRequest,
    policy: &RuntimePolicy,
    model_hash: &str,
) -> Result<MetricTable, String> {
    let report = compute_derived_metrics(plan, population, request, policy, model_hash)
        .map_err(|e| e.to_string())?;
    let mut table = MetricTable::new();
    for subject in &population.subjects {
        for metric in &request.metrics {
            for quantity in ["value", "time"] {
                table.insert(
                    (subject.subject.0.clone(), metric.id.clone(), quantity),
                    Err("the subject has no result for this metric".into()),
                );
            }
        }
    }
    for failure in &report.failures {
        let reason = format!("realisation failed: {failure:?}");
        for metric in &request.metrics {
            for quantity in ["value", "time"] {
                if let Some(slot) =
                    table.get_mut(&(failure.subject.0.clone(), metric.id.clone(), quantity))
                {
                    *slot = Err(reason.clone());
                }
            }
        }
    }
    for result in &report.results {
        for metric in &result.metrics {
            let status = serde_json::to_value(metric.status)
                .map_err(|e| e.to_string())?
                .as_str()
                .unwrap_or("unknown")
                .to_string();
            for (quantity, value) in [("value", metric.value), ("time", metric.time)] {
                if let Some(slot) =
                    table.get_mut(&(result.subject.0.clone(), metric.id.clone(), quantity))
                {
                    *slot = match (status.as_str(), value) {
                        ("ok", Some(v)) if v.is_finite() => Ok(v),
                        ("ok", _) => Err(format!("the metric reports no {quantity}")),
                        (s, _) => Err(format!("derived metric status {s}")),
                    };
                }
            }
        }
    }
    Ok(table)
}

#[allow(clippy::too_many_arguments)]
fn metric_sensitivities(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    metrics: &DerivedMetricRequest,
    step: f64,
    policy: &RuntimePolicy,
    model_hash: &str,
    request: &SensitivityRequest,
    resolved: &Resolved,
    jacobians: &[f64],
    report: &mut SensitivityReport,
    undefined: &mut usize,
) -> Result<(), String> {
    let base = metric_table(plan, population, metrics, policy, model_hash)?;
    let coordinates = plan.fixed_log_coordinates();
    // central[(h multiplier)][parameter position] tables
    let mut central: Vec<[Option<(MetricTable, MetricTable)>; 2]> = Vec::new();
    for &index in &resolved.indices {
        let mut pair: [Option<(MetricTable, MetricTable)>; 2] = [None, None];
        for (slot, multiplier) in [1.0, 2.0].into_iter().enumerate() {
            let evaluate = |sign: f64| -> Result<MetricTable, String> {
                let mut shifted = coordinates.clone();
                shifted[index] += sign * multiplier * step;
                let candidate = plan
                    .with_fixed_log_coordinates(&shifted)
                    .map_err(|e| e.to_string())?;
                metric_table(&candidate, population, metrics, policy, model_hash)
            };
            pair[slot] = Some((evaluate(1.0)?, evaluate(-1.0)?));
        }
        central.push(pair);
    }
    for ((subject, metric, quantity), base_value) in &base {
        report.denominators.requested += 1;
        let key = (subject.clone(), metric.clone(), *quantity);
        // A `time` quantity exists only for time-valued metrics: where the base evaluation has none
        // (or failed, which the `value` row already reports) it is not a requested row.
        if *quantity == "time" && base_value.is_err() {
            report.denominators.requested -= 1;
            continue;
        }
        let y = match base_value {
            Ok(y) => *y,
            Err(reason) => {
                report.denominators.failed += 1;
                report.metric_rows.push(MetricSensitivityRow {
                    subject: subject.clone(),
                    metric: metric.clone(),
                    quantity: (*quantity).into(),
                    status: "failed".into(),
                    value: None,
                    sensitivities: Vec::new(),
                    error_estimate: Vec::new(),
                    reason: Some(reason.clone()),
                });
                continue;
            }
        };
        let (mut entries, mut errors) = (Vec::new(), Vec::new());
        let mut failure: Option<String> = None;
        for (position, &index) in resolved.indices.iter().enumerate() {
            let pair = &central[position];
            let get = |slot: usize, plus: bool| -> Result<f64, String> {
                let (p, m) = pair[slot].as_ref().expect("evaluated");
                let table = if plus { p } else { m };
                table
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| Err("missing".into()))
            };
            let diff = |slot: usize, multiplier: f64| -> Result<f64, String> {
                Ok((get(slot, true)? - get(slot, false)?) / (2.0 * multiplier * step))
            };
            match (diff(0, 1.0), diff(1, 2.0)) {
                (Ok(d1), Ok(d2)) => {
                    let name = &resolved.names[position];
                    let scale = match &request.definition {
                        SensitivityDefinition::Scaled { scales } => scales.get(name).copied(),
                        _ => None,
                    };
                    let jacobian = Some(jacobians[index]);
                    let primary =
                        convert(d1, y, jacobian, scale, request.chart, &request.definition);
                    let doubled =
                        convert(d2, y, jacobian, scale, request.chart, &request.definition);
                    *undefined += usize::from(primary.is_err());
                    errors.push(match (&primary, &doubled) {
                        (Ok(a), Ok(b)) => Some((a - b).abs() / 3.0),
                        _ => None,
                    });
                    entries.push(primary.ok());
                }
                (a, b) => {
                    failure = Some(format!(
                        "a perturbed evaluation of `{}` failed: {}",
                        resolved.names[position],
                        a.err().or(b.err()).unwrap_or_default()
                    ));
                    break;
                }
            }
        }
        match failure {
            Some(reason) => {
                report.denominators.failed += 1;
                report.metric_rows.push(MetricSensitivityRow {
                    subject: subject.clone(),
                    metric: metric.clone(),
                    quantity: (*quantity).into(),
                    status: "failed".into(),
                    value: Some(y),
                    sensitivities: Vec::new(),
                    error_estimate: Vec::new(),
                    reason: Some(reason),
                });
            }
            None => {
                report.denominators.ok += 1;
                report.metric_rows.push(MetricSensitivityRow {
                    subject: subject.clone(),
                    metric: metric.clone(),
                    quantity: (*quantity).into(),
                    status: "ok".into(),
                    value: Some(y),
                    sensitivities: entries,
                    error_estimate: errors,
                    reason: None,
                });
            }
        }
    }
    Ok(())
}
