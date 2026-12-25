//! `mantra qsp cohort` (issue #329, slice 4; `docs/qsp-vpop.md`): candidate virtual patients
//! drawn from a declared measure over mechanistic axes, each simulated under the protocol and
//! held to declared plausibility rules. Every candidate is a row of the ledger with its status,
//! whatever it is; none is dropped.

use crate::compile::sha256_hex;
use crate::points::SOLVES_AT_ONCE;
use crate::protocol::QspProtocol;
use crate::request::InputDigests;
use crate::vp::{VpEvaluator, VpOutput, VpSimulation};
use mantra_model::{Expression, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const COHORT_REQUEST_SCHEMA: &str = "mantra.qsp-cohort-request/v1alpha1";
pub const COHORT_REPORT_SCHEMA: &str = "mantra.qsp-cohort-report/v1alpha1";
pub const COHORT_LEDGER_SCHEMA: &str = "mantra.qsp-cohort-ledger/v1alpha1";
/// The schema of a ledger row (`LedgerRow`), one per candidate after the header line.
pub const COHORT_LEDGER_ROW_SCHEMA: &str = "mantra.qsp-cohort-ledger-row/v1alpha1";
/// The keyed stream a candidate's point is drawn from.
const CANDIDATE_PURPOSE: &str = "qsp_cohort_candidate";

/// The cohort request: axes with their measure, constraints, plausibility rules, the number of
/// candidates and the seed. Nothing is defaulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CohortRequest {
    pub schema_version: String,
    /// The SHA-256 of the model and protocol files the request was written for, checked when
    /// given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digests: Option<InputDigests>,
    pub axes: Vec<CohortAxis>,
    /// Joint constraints on the axes' values: a candidate outside one is `impossible_bounds`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<ParameterConstraint>,
    /// Plausibility rules on the protocol's declared outputs.
    pub rules: Vec<PlausibilityRule>,
    pub candidates: usize,
    pub seed: u64,
}

/// One mechanistic axis: a population parameter, its unit, its bounds and the measure candidates
/// are drawn from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CohortAxis {
    pub parameter: String,
    /// The parameter's declared unit symbol, which must be the package's.
    pub unit: String,
    /// The axis's bounds, in natural units. Under `uniform` they are the box sampled; under
    /// `log_normal` a draw outside them is `impossible_bounds`.
    pub lower: f64,
    pub upper: f64,
    pub measure: AxisMeasure,
}

/// The measure an axis is drawn from, independently of the others.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AxisMeasure {
    /// Uniform on `[lower, upper]` in the declared chart: `natural` (the value) or `log` (its
    /// logarithm, both bounds positive).
    Uniform { chart: SamplingChart },
    /// Log-normal with the declared median and standard deviation of the logarithm.
    LogNormal { median: f64, sd_log: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SamplingChart {
    Natural,
    Log,
}

/// A constraint on a function of the axes' values: an expression of the model's grammar reading
/// population parameters (`fixed` leaves) and constants only, held within `[lower, upper]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterConstraint {
    pub id: String,
    pub expression: Expression,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

/// A plausibility rule: what is read from an experiment's endpoint at declared output times, and
/// the bounds it must lie within (at least one).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlausibilityRule {
    pub id: String,
    pub experiment: String,
    pub endpoint: String,
    pub read: RuleRead,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<f64>,
}

/// What a rule reads; every time must be one of the experiment's declared output times.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RuleRead {
    /// The endpoint at one time.
    At { time: f64 },
    /// The largest of the endpoint's values at the listed times (never the continuous maximum).
    MaximumOver { times: Vec<f64> },
    /// The smallest of the endpoint's values at the listed times.
    MinimumOver { times: Vec<f64> },
}

impl RuleRead {
    fn times(&self) -> Vec<f64> {
        match self {
            Self::At { time } => vec![*time],
            Self::MaximumOver { times } | Self::MinimumOver { times } => times.clone(),
        }
    }
}

/// A candidate's status in the ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CandidateStatus {
    /// Simulated and within every rule.
    Accepted,
    /// Outside an axis's bounds or a constraint; never simulated.
    ImpossibleBounds { violated: Vec<String> },
    /// An experiment could not be simulated.
    SolverFailed { experiment: String, reason: String },
    /// A declared output is not a finite number.
    OutputFailed {
        experiment: String,
        endpoint: String,
        time: f64,
    },
    /// An equilibrated start did not pass its residual test.
    EquilibriumFailed { experiment: String, reason: String },
    /// Simulated and outside the named rules.
    Implausible { rules: Vec<String> },
    /// Never simulated: a surrogate predicted a rule refused (`mantra qsp surrogate-cohort`,
    /// `surrogate.rs`). Never accepted, whatever the truth.
    SurrogateScreened { rules: Vec<PredictedMargin> },
}

/// A surrogate's prediction of a rule's margin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PredictedMargin {
    pub id: String,
    pub mean: f64,
    pub sd: f64,
}

impl CandidateStatus {
    pub fn key(&self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::ImpossibleBounds { .. } => "impossible_bounds",
            Self::SolverFailed { .. } => "solver_failed",
            Self::OutputFailed { .. } => "output_failed",
            Self::EquilibriumFailed { .. } => "equilibrium_failed",
            Self::Implausible { .. } => "implausible",
            Self::SurrogateScreened { .. } => "surrogate_screened",
        }
    }
}

/// One rule's reading for a simulated candidate: the value and its margin, the distance to the
/// nearer bound (negative outside).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleReading {
    pub id: String,
    pub value: f64,
    pub margin: f64,
}

/// The ledger's first line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LedgerHeader {
    pub schema_version: String,
    /// The SHA-256 of the request's canonical JSON.
    pub request_digest: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    /// The axes' parameters, in the order of every row's `point`.
    pub axes: Vec<String>,
    pub candidates: usize,
}

/// One candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LedgerRow {
    pub candidate: usize,
    /// The axes' values, in natural units, in the header's order.
    pub point: Vec<f64>,
    pub status: CandidateStatus,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<RuleReading>,
    /// Every declared output of the protocol, for a simulated candidate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<VpOutput>,
}

/// The cohort report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CohortReport {
    pub schema_version: String,
    pub request_digest: String,
    pub model_semantic_hash: String,
    pub protocol_digest: String,
    pub candidates: usize,
    /// Candidates by status key, every status present with its count.
    pub counts: BTreeMap<String, usize>,
    /// For each rule, how many simulated candidates it held and refused.
    pub rules: Vec<RuleCount>,
    /// The ledger's rows and the SHA-256 of its bytes.
    pub ledger_rows: usize,
    pub ledger_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleCount {
    pub id: String,
    pub held: usize,
    pub refused: usize,
}

/// A cohort run: the report and the ledger's bytes (NDJSON).
pub struct CohortRun {
    pub report: CohortReport,
    pub ledger: Vec<u8>,
}

impl CohortRequest {
    pub fn validate(&self, protocol: &QspProtocol) -> Result<()> {
        if self.schema_version != COHORT_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "cohort request schema `{}` is not {COHORT_REQUEST_SCHEMA}",
                self.schema_version
            )));
        }
        if self.axes.is_empty() {
            return Err(MantraError::Validation(
                "a cohort request declares at least one axis".into(),
            ));
        }
        if self.candidates == 0 {
            return Err(MantraError::Validation(
                "a cohort request draws at least one candidate".into(),
            ));
        }
        let mut seen = BTreeSet::new();
        for axis in &self.axes {
            if !seen.insert(axis.parameter.as_str()) {
                return Err(MantraError::Validation(format!(
                    "axis `{}` is declared twice",
                    axis.parameter
                )));
            }
            validate_axis(axis)?;
        }
        let mut ids = BTreeSet::new();
        for constraint in &self.constraints {
            if !ids.insert(constraint.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "constraint id `{}` is used twice",
                    constraint.id
                )));
            }
            check_bounds(&constraint.id, constraint.lower, constraint.upper)?;
        }
        let mut ids = BTreeSet::new();
        for rule in &self.rules {
            if !ids.insert(rule.id.as_str()) {
                return Err(MantraError::Validation(format!(
                    "rule id `{}` is used twice",
                    rule.id
                )));
            }
            check_bounds(&rule.id, rule.lower, rule.upper)?;
            let times = rule.read.times();
            if times.is_empty() {
                return Err(MantraError::Validation(format!(
                    "rule `{}` reads no time",
                    rule.id
                )));
            }
            check_declared_output(protocol, &rule.id, &rule.experiment, &rule.endpoint, &times)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_axis(axis: &CohortAxis) -> Result<()> {
    let name = &axis.parameter;
    if !(axis.lower.is_finite() && axis.upper.is_finite() && axis.lower < axis.upper) {
        return Err(MantraError::Validation(format!(
            "axis `{name}` needs finite bounds with lower below upper"
        )));
    }
    match &axis.measure {
        AxisMeasure::Uniform {
            chart: SamplingChart::Log,
        } if axis.lower <= 0.0 => Err(MantraError::Validation(format!(
            "axis `{name}` is uniform on the log chart, so its lower bound must be positive"
        ))),
        AxisMeasure::LogNormal { median, sd_log }
            if !(median.is_finite() && *median > 0.0 && sd_log.is_finite() && *sd_log > 0.0) =>
        {
            Err(MantraError::Validation(format!(
                "axis `{name}`'s log-normal measure needs a positive finite median and sd_log"
            )))
        }
        _ => Ok(()),
    }
}

fn check_bounds(id: &str, lower: Option<f64>, upper: Option<f64>) -> Result<()> {
    match (lower, upper) {
        (None, None) => Err(MantraError::Validation(format!(
            "`{id}` declares neither bound"
        ))),
        (Some(l), Some(u)) if l >= u || l.is_nan() || u.is_nan() => Err(MantraError::Validation(
            format!("`{id}`'s lower bound is not below its upper bound"),
        )),
        (l, u) if l.is_some_and(|v| !v.is_finite()) || u.is_some_and(|v| !v.is_finite()) => Err(
            MantraError::Validation(format!("`{id}`'s bounds must be finite")),
        ),
        _ => Ok(()),
    }
}

/// Refuses a read of an output the protocol does not declare.
pub(crate) fn check_declared_output(
    protocol: &QspProtocol,
    id: &str,
    experiment: &str,
    endpoint: &str,
    times: &[f64],
) -> Result<()> {
    let Some(declared) = protocol.experiments.iter().find(|e| e.id == experiment) else {
        return Err(MantraError::Validation(format!(
            "`{id}` reads experiment `{experiment}`, which the protocol does not declare"
        )));
    };
    let Some(output) = declared.outputs.iter().find(|o| o.endpoint == endpoint) else {
        return Err(MantraError::Validation(format!(
            "`{id}` reads endpoint `{endpoint}` of experiment `{experiment}`, which declares no \
             such output"
        )));
    };
    for time in times {
        if !output.times.iter().any(|t| t.to_bits() == time.to_bits()) {
            return Err(MantraError::Validation(format!(
                "`{id}` reads `{endpoint}` of `{experiment}` at {time}, which is not one of its \
                 declared output times"
            )));
        }
    }
    Ok(())
}

/// The value `reading` gives from a candidate's outputs.
fn read_rule(rule: &PlausibilityRule, outputs: &[VpOutput]) -> f64 {
    let output = outputs
        .iter()
        .find(|o| o.experiment == rule.experiment && o.endpoint == rule.endpoint)
        .expect("a validated rule reads a declared output");
    let mut values = rule
        .read
        .times()
        .into_iter()
        .map(|t| output.at(t).expect("a declared time"));
    match rule.read {
        RuleRead::At { .. } => values.next_back().expect("one time"),
        RuleRead::MaximumOver { .. } => values.fold(f64::NEG_INFINITY, f64::max),
        RuleRead::MinimumOver { .. } => values.fold(f64::INFINITY, f64::min),
    }
}

fn margin(value: f64, lower: Option<f64>, upper: Option<f64>) -> f64 {
    let below = lower.map_or(f64::INFINITY, |l| value - l);
    let above = upper.map_or(f64::INFINITY, |u| u - value);
    below.min(above)
}

/// Draws candidate `index`'s point on its own keyed stream: one stream per candidate, the axes
/// drawn in declared order.
pub(crate) fn draw_point(axes: &[CohortAxis], seed: u64, index: usize) -> Vec<f64> {
    let mut rng = mantra_engine::rng::KeyedRng::new(seed, None, index, "", CANDIDATE_PURPOSE);
    draw_from(axes, &mut rng)
}

/// A point of the axes' measures, the axes drawn in declared order from `rng`.
pub(crate) fn draw_from(axes: &[CohortAxis], rng: &mut mantra_engine::rng::KeyedRng) -> Vec<f64> {
    axes.iter()
        .map(|axis| match &axis.measure {
            AxisMeasure::Uniform { chart } => {
                let u = rng.sample_uniform();
                match chart {
                    SamplingChart::Natural => axis.lower + u * (axis.upper - axis.lower),
                    SamplingChart::Log => {
                        let (a, b) = (
                            mantra_types::math::ln(axis.lower),
                            mantra_types::math::ln(axis.upper),
                        );
                        mantra_types::math::exp(a + u * (b - a))
                    }
                }
            }
            AxisMeasure::LogNormal { median, sd_log } => mantra_types::math::exp(
                mantra_types::math::ln(*median) + sd_log * rng.sample_standard_normal(),
            ),
        })
        .collect()
}

/// The axes and constraints a point violates.
pub(crate) fn violations(
    axes: &[CohortAxis],
    constraints: &[ParameterConstraint],
    plan: &mantra_model::ExecutableModelPlan,
    point: &[f64],
) -> Vec<String> {
    let mut violated: Vec<String> = axes
        .iter()
        .zip(point)
        .filter(|(axis, value)| !(axis.lower..=axis.upper).contains(*value))
        .map(|(axis, _)| axis.parameter.clone())
        .collect();
    if !constraints.is_empty() {
        let values = parameter_values(axes, plan, point);
        for constraint in constraints {
            let ok = constraint_value(plan, constraint, &values).is_ok_and(|v| {
                constraint.lower.is_none_or(|l| v >= l) && constraint.upper.is_none_or(|u| v <= u)
            });
            if !ok {
                violated.push(constraint.id.clone());
            }
        }
    }
    violated
}

fn parameter_values(
    axes: &[CohortAxis],
    plan: &mantra_model::ExecutableModelPlan,
    point: &[f64],
) -> BTreeMap<SemanticId, f64> {
    let mut values: BTreeMap<SemanticId, f64> = plan
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();
    for (axis, value) in axes.iter().zip(point) {
        values.insert(SemanticId(axis.parameter.clone()), *value);
    }
    values
}

fn constraint_value(
    plan: &mantra_model::ExecutableModelPlan,
    constraint: &ParameterConstraint,
    values: &BTreeMap<SemanticId, f64>,
) -> Result<f64> {
    use mantra_model::{DualNumber, ForwardValue};
    let fixed: BTreeMap<SemanticId, ForwardValue> = values
        .iter()
        .map(|(id, v)| (id.clone(), ForwardValue::constant(*v, 0)))
        .collect();
    let value = plan
        .evaluate_expression_with_state(
            &constraint.expression,
            &fixed,
            &BTreeMap::new(),
            &BTreeMap::new(),
        )?
        .value();
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MantraError::Validation(format!(
            "constraint `{}` is not finite",
            constraint.id
        )))
    }
}

/// Runs the cohort: every candidate drawn, checked, simulated where possible and held to the
/// rules, candidates on `Axis::Candidate` under the policy's threads. The ledger's bytes do not
/// depend on the thread count.
pub fn run(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &CohortRequest,
    policy: &RuntimePolicy,
) -> Result<CohortRun> {
    run_in_batches(package, protocol, request, policy, SOLVES_AT_ONCE)
}

/// [`run`] with a batch of an installed back end holding at most `solves_at_once` solves, or one
/// candidate's where it has more. The bytes do not depend on it.
pub fn run_in_batches(
    package: &ModelPackage,
    protocol: &QspProtocol,
    request: &CohortRequest,
    policy: &RuntimePolicy,
    solves_at_once: usize,
) -> Result<CohortRun> {
    let mut split = mantra_exec::split::Lap::start();
    policy.validate()?;
    request.validate(protocol)?;
    let axes: Vec<String> = request.axes.iter().map(|a| a.parameter.clone()).collect();
    let evaluator = VpEvaluator::new(package, protocol, &axes, policy.generic_ode_solver)?;
    check_units(&request.axes, &evaluator)?;
    let plan = package.compile()?;
    check_constraints(&request.axes, &request.constraints, &plan, &evaluator)?;
    let request_digest = sha256_hex(&json(request)?);
    split.end("cohort: checks and compilation");
    // A row is written where it was made, so that no more than its line outlives its candidate.
    let lines = candidates(
        request,
        &evaluator,
        policy,
        0..request.candidates,
        solves_at_once,
        |index| drawn(request, &plan, index),
        |row| {
            let held: Vec<bool> = row.rules.iter().map(|r| r.margin >= 0.0).collect();
            (row.status.key(), held, json(&row))
        },
    )?;
    split.end("cohort: candidates");
    let header = LedgerHeader {
        schema_version: COHORT_LEDGER_SCHEMA.into(),
        request_digest: request_digest.clone(),
        model_semantic_hash: evaluator.model_semantic_hash().into(),
        protocol_digest: evaluator.protocol_digest().into(),
        axes,
        candidates: request.candidates,
    };
    let mut ledger = json(&header)?;
    ledger.push(b'\n');
    let mut counts: BTreeMap<String, usize> = [
        "accepted",
        "impossible_bounds",
        "solver_failed",
        "output_failed",
        "equilibrium_failed",
        "implausible",
    ]
    .iter()
    .map(|k| (k.to_string(), 0))
    .collect();
    let mut rule_counts: Vec<RuleCount> = request
        .rules
        .iter()
        .map(|r| RuleCount {
            id: r.id.clone(),
            held: 0,
            refused: 0,
        })
        .collect();
    let ledger_rows = lines.len();
    let size = |line: &Result<Vec<u8>>| line.as_ref().map_or(0, |line| line.len() + 1);
    ledger.reserve(lines.iter().map(|(_, _, line)| size(line)).sum());
    for (status, held, line) in lines {
        *counts.entry(status.into()).or_default() += 1;
        for (count, held) in rule_counts.iter_mut().zip(held) {
            if held {
                count.held += 1;
            } else {
                count.refused += 1;
            }
        }
        ledger.extend(line?);
        ledger.push(b'\n');
    }
    split.end("cohort: ledger");
    let report = CohortReport {
        schema_version: COHORT_REPORT_SCHEMA.into(),
        request_digest,
        model_semantic_hash: header.model_semantic_hash,
        protocol_digest: header.protocol_digest,
        candidates: request.candidates,
        counts,
        rules: rule_counts,
        ledger_rows,
        ledger_sha256: sha256_hex(&ledger),
    };
    split.end("cohort: report and digest");
    Ok(CohortRun { report, ledger })
}

pub(crate) fn json<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| MantraError::Serialization(e.to_string()))
}

/// Refuses a constraint that reads anything but the parameters: each is evaluated once at the
/// package's values.
pub(crate) fn check_constraints(
    axes: &[CohortAxis],
    constraints: &[ParameterConstraint],
    plan: &mantra_model::ExecutableModelPlan,
    evaluator: &VpEvaluator,
) -> Result<()> {
    let at_package = parameter_values(axes, plan, &evaluator.package_values());
    for constraint in constraints {
        constraint_value(plan, constraint, &at_package).map_err(|error| {
            MantraError::Validation(format!(
                "constraint `{}` cannot be evaluated from the parameters alone: {error}",
                constraint.id
            ))
        })?;
    }
    Ok(())
}

/// Refuses an axis whose declared unit is not its parameter's.
pub(crate) fn check_units(axes: &[CohortAxis], evaluator: &VpEvaluator) -> Result<()> {
    for (axis, unit) in axes.iter().zip(evaluator.units()) {
        if unit.as_deref() != Some(axis.unit.as_str()) {
            return Err(MantraError::Validation(format!(
                "axis `{}` declares unit `{}`, and the package's parameter is in `{}`",
                axis.parameter,
                axis.unit,
                unit.as_deref().unwrap_or("no unit")
            )));
        }
    }
    Ok(())
}

/// `finish` of the row of each candidate in `range`, in order: each on a thread of its own, or in
/// batches at an installed back end. `draw` is a candidate's point, or its row where it is not
/// simulated. The bytes are the same.
pub(crate) fn candidates<R: Send>(
    request: &CohortRequest,
    evaluator: &VpEvaluator,
    policy: &RuntimePolicy,
    range: std::ops::Range<usize>,
    solves_at_once: usize,
    draw: impl Fn(usize) -> std::result::Result<Vec<f64>, Box<LedgerRow>> + Sync + Send,
    finish: impl Fn(LedgerRow) -> R + Sync + Send,
) -> Result<Vec<R>> {
    use mantra_exec::Axis;
    if !mantra_engine::ode_batch::is_installed() {
        return mantra_exec::map_outer(Axis::Candidate, policy.num_threads, range.len(), |k| {
            let index = range.start + k;
            finish(match draw(index) {
                Ok(point) => {
                    let simulation = evaluator.simulate(&point);
                    row_of(request, index, point, simulation)
                }
                Err(row) => *row,
            })
        });
    }
    mantra_exec::scope(policy.num_threads, || {
        let mut split = mantra_exec::split::Lap::start();
        // Every candidate is drawn before any is simulated, so that a batch holds only solves.
        let drawn = mantra_exec::map_indexed(Axis::Candidate, range.len(), |k| {
            draw(range.start + k).map_err(|row| finish(*row))
        });
        let mut points = Vec::new();
        let mut of_point = Vec::new();
        let mut rows: Vec<Option<R>> = Vec::with_capacity(drawn.len());
        for (k, drawn) in drawn.into_iter().enumerate() {
            rows.push(match drawn {
                Ok(point) => {
                    points.push(point);
                    of_point.push(k);
                    None
                }
                Err(row) => Some(row),
            });
        }
        split.end("candidates: draws");
        let simulated = evaluator.simulate_batch(&points, solves_at_once, |at, simulation| {
            let index = range.start + of_point[at];
            finish(row_of(request, index, points[at].clone(), simulation))
        })?;
        split.end("candidates: simulations");
        for (k, row) in of_point.iter().zip(simulated) {
            rows[*k] = Some(row);
        }
        Ok(rows
            .into_iter()
            .map(|row| row.expect("drawn or simulated"))
            .collect())
    })?
}

/// Candidate `index`'s point, or its row where the point breaks a declared constraint.
pub(crate) fn drawn(
    request: &CohortRequest,
    plan: &mantra_model::ExecutableModelPlan,
    index: usize,
) -> std::result::Result<Vec<f64>, Box<LedgerRow>> {
    let point = draw_point(&request.axes, request.seed, index);
    let violated = violations(&request.axes, &request.constraints, plan, &point);
    if violated.is_empty() {
        return Ok(point);
    }
    Err(Box::new(LedgerRow {
        candidate: index,
        point,
        status: CandidateStatus::ImpossibleBounds { violated },
        rules: Vec::new(),
        outputs: Vec::new(),
    }))
}

fn row_of(
    request: &CohortRequest,
    index: usize,
    point: Vec<f64>,
    simulation: VpSimulation,
) -> LedgerRow {
    let outputs = match simulation {
        VpSimulation::Simulated { outputs } => outputs,
        failed => {
            return LedgerRow {
                candidate: index,
                point,
                status: failed_status(failed),
                rules: Vec::new(),
                outputs: Vec::new(),
            }
        }
    };
    let rules: Vec<RuleReading> = request
        .rules
        .iter()
        .map(|rule| {
            let value = read_rule(rule, &outputs);
            RuleReading {
                id: rule.id.clone(),
                value,
                margin: margin(value, rule.lower, rule.upper),
            }
        })
        .collect();
    let refused: Vec<String> = rules
        .iter()
        .filter(|r| r.margin < 0.0)
        .map(|r| r.id.clone())
        .collect();
    LedgerRow {
        candidate: index,
        point,
        status: if refused.is_empty() {
            CandidateStatus::Accepted
        } else {
            CandidateStatus::Implausible { rules: refused }
        },
        rules,
        outputs,
    }
}

pub(crate) fn failed_status(simulation: VpSimulation) -> CandidateStatus {
    match simulation {
        VpSimulation::Simulated { .. } => unreachable!("a failed simulation"),
        VpSimulation::SolverFailed { experiment, reason } => {
            CandidateStatus::SolverFailed { experiment, reason }
        }
        VpSimulation::OutputFailed {
            experiment,
            endpoint,
            time,
        } => CandidateStatus::OutputFailed {
            experiment,
            endpoint,
            time,
        },
        VpSimulation::EquilibriumFailed { experiment, reason } => {
            CandidateStatus::EquilibriumFailed { experiment, reason }
        }
    }
}

/// A ledger read back: its header and rows, checked against the digest it is named by.
pub struct Ledger {
    pub header: LedgerHeader,
    pub rows: Vec<LedgerRow>,
    pub sha256: String,
}

/// Reads a ledger's bytes; `expected` is the digest a request names it by.
pub fn read_ledger(bytes: &[u8], expected: Option<&str>) -> Result<Ledger> {
    let sha256 = sha256_hex(bytes);
    if let Some(expected) = expected {
        if expected != sha256 {
            return Err(MantraError::Validation(format!(
                "the ledger's SHA-256 is {sha256}, not the {expected} the request names"
            )));
        }
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|e| MantraError::Validation(format!("the ledger is not UTF-8: {e}")))?;
    let mut lines = text.lines();
    let header: LedgerHeader = serde_json::from_str(
        lines
            .next()
            .ok_or_else(|| MantraError::Validation("the ledger is empty".into()))?,
    )
    .map_err(|e| MantraError::Serialization(format!("the ledger's header: {e}")))?;
    if header.schema_version != COHORT_LEDGER_SCHEMA {
        return Err(MantraError::Validation(format!(
            "ledger schema `{}` is not {COHORT_LEDGER_SCHEMA}",
            header.schema_version
        )));
    }
    let rows: Vec<LedgerRow> = lines
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| MantraError::Serialization(format!("a ledger row: {e}")))?;
    if rows.len() != header.candidates {
        return Err(MantraError::Validation(format!(
            "the ledger holds {} rows for the {} candidates its header names",
            rows.len(),
            header.candidates
        )));
    }
    Ok(Ledger {
        header,
        rows,
        sha256,
    })
}
