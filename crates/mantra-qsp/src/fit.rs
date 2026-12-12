//! `mantra qsp fit` under `DeterministicMechanisticLikelihood` (issue #329, `docs/qsp.md` "The
//! result"): the existing fit of the compiled pair, unchanged, wrapped in a result that names the
//! objective, its formula and unit, and a ledger of every experiment and endpoint.
//!
//! The fit runs with subject failures uncaptured, so a trial at which an experiment fails is
//! refused and an objective over fewer experiments than the protocol's is never formed. The ledger
//! is read with them captured, at one point only (the start, or the point the fit reports), so it
//! can name every experiment that fails there; a total is given only where none did.

use crate::compile::{compile, CompilationReport, Compiled};
use crate::measurements::{QspMeasurements, DEFAULT_REPLICATE};
use crate::protocol::{QspProtocol, Split};
use crate::request::{ObjectiveDeclaration, QspCalibrationRequest};
use mantra_data::SegmentedPopulation;
use mantra_engine::objective_decomposition::Reconciliation;
use mantra_engine::{PopulationEvaluation, PopulationStatus};
use mantra_fit::deterministic_calibration::{
    DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME, QSP_FIT_RESULT_SCHEMA, WEIGHTED_RESIDUAL_COST_NAME,
};
use mantra_fit::uncertainty::ParameterUncertaintyRequest;
use mantra_fit::{FitConfig, FitResult, OptimizerKind};
use mantra_model::{ExecutableModelPlan, ModelPackage, RuntimePolicy};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The likelihood objective's formula, as the result states it.
pub const DETERMINISTIC_MECHANISTIC_LIKELIHOOD_FORMULA: &str =
    "L(p) = sum over calibration experiments e, their replicates and their scored records i of \
     -log p(y_ei | h_ei(p)) under endpoint i's declared residual law, fully normalized; the model \
     deterministic given p";

/// How the objective is reduced: replicate subjects, summed in subject order, each the sum of its
/// records' terms.
pub const REDUCTION_UNIT: &str = "experiment x replicate, then record";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QspFitResult {
    pub schema_version: String,
    pub header: Header,
    pub outcome: Outcome,
    /// The compiled inputs: digests, conditions, every subject and every record's origin.
    pub compilation: CompilationReport,
    /// Every population parameter at the point reported, the held ones named.
    pub estimates: Vec<Estimate>,
    /// The objective at the point reported, as a negative log-likelihood. Absent where any
    /// calibration experiment failed there: a sum over fewer experiments is never reported as
    /// the objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_nll: Option<f64>,
    /// Every calibration experiment that failed at the point reported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<ExperimentFailure>,
    pub ledger: Ledger,
    /// The wrapped fit of the compiled pair, labelled as the engine labels it
    /// (`FixedEffectsLikelihood`); absent where no fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub fit: Option<Box<FitResult>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// `DeterministicMechanisticLikelihood`: the name every reader refuses a QSP result by.
    pub objective_name: String,
    pub formula: String,
    pub reduction_unit: String,
    /// The name the engine evaluates the compiled pair under. The two are one law: the same
    /// value, bit for bit, with experiments as the unit.
    pub evaluated_as: String,
    pub optimizer: String,
    pub protocol: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The fit ran; `fit.converged` says whether it converged.
    Fitted,
    /// A calibration experiment failed at the start, so no fit ran. The ledger is the start's.
    StartNotEvaluable,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    pub parameter: String,
    pub value: f64,
    pub unit: String,
    /// Held at the package's value by the request.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub held: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentFailure {
    pub experiment: String,
    pub subject: String,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LedgerPoint {
    Start,
    Reported,
}

/// The objective by experiment and endpoint (issue #225): each row the endpoint's records' terms
/// summed over the experiment's replicates, never apportioned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Ledger {
    pub point: LedgerPoint,
    pub rows: Vec<LedgerRow>,
    /// The rows against `total_nll`, within the declared rounding bound of the two summation
    /// orders; absent with the total.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconciliation: Option<Reconciliation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LedgerRow {
    pub experiment: String,
    pub split: Split,
    pub endpoint: String,
    pub replicates: usize,
    /// Measured records by state: `observed`, `censored`, `missing`, `excluded`.
    pub records: BTreeMap<String, usize>,
    pub status: RowStatus,
    /// The endpoint's records' negative log-likelihood, summed over the experiment's replicates;
    /// only on an evaluated row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nll: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RowStatus {
    Evaluated,
    /// A replicate of the experiment failed: no term is given for any of its endpoints.
    Failed {
        reason: String,
    },
    /// A validation-split experiment: never part of the objective.
    ValidationNotInObjective,
}

/// Fits the calibration split under the request's objective.
pub fn fit(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    policy: &RuntimePolicy,
) -> Result<QspFitResult> {
    if let ObjectiveDeclaration::WeightedResidualCost { .. } = request.objective {
        return Err(MantraError::Unsupported(format!(
            "{WEIGHTED_RESIDUAL_COST_NAME} is not fitted by this path; declare \
             {DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME}"
        )));
    }
    refuse_captured_failures(policy)?;
    let optimizer: OptimizerKind = request.optimizer.parse()?;
    let compiled = compile(package, protocol, Some(measurements), Some(request))?;
    let calibration = compiled.split(Split::Calibration);
    if calibration.subjects.is_empty() {
        return Err(MantraError::Validation(format!(
            "protocol {} has no calibration experiment with a measurement to fit",
            protocol.id
        )));
    }
    let header = Header {
        objective_name: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME.into(),
        formula: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_FORMULA.into(),
        reduction_unit: REDUCTION_UNIT.into(),
        evaluated_as: mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME.into(),
        optimizer: optimizer.name().into(),
        protocol: protocol.id.clone(),
    };

    let start = ledger_at(
        &compiled,
        &compiled.plan,
        &calibration,
        measurements,
        policy,
        LedgerPoint::Start,
    )?;
    if !start.failures.is_empty() {
        return Ok(QspFitResult {
            schema_version: QSP_FIT_RESULT_SCHEMA.into(),
            header,
            outcome: Outcome::StartNotEvaluable,
            estimates: estimates(&compiled.plan, &compiled.report),
            compilation: compiled.report,
            total_nll: None,
            failures: start.failures,
            ledger: start.ledger,
            fit: None,
        });
    }

    let mut config = FitConfig::default();
    if let Some(max_iterations) = request.max_iterations {
        config.max_iterations = max_iterations;
    }
    config.global_search = request.global_search.clone().map(Box::new);
    let mut fitted =
        mantra_fit::fit_with_optimizer(optimizer, &compiled.plan, &calibration, policy, &config)?;
    stamp(&mut fitted, package, &compiled, &calibration)?;
    mantra_fit::uncertainty::record_parameter_uncertainty(
        package,
        &mut fitted,
        &calibration,
        policy,
        &ParameterUncertaintyRequest::default(),
    );
    let (_, _, reported_plan) =
        mantra_fit::uncertainty::compile_fitted_plan(package, &fitted, &calibration)?;
    let reported = ledger_at(
        &compiled,
        &reported_plan,
        &calibration,
        measurements,
        policy,
        LedgerPoint::Reported,
    )?;
    Ok(QspFitResult {
        schema_version: QSP_FIT_RESULT_SCHEMA.into(),
        header,
        outcome: Outcome::Fitted,
        estimates: estimates(&reported_plan, &compiled.report),
        compilation: compiled.report,
        total_nll: reported.total,
        failures: reported.failures,
        ledger: reported.ledger,
        fit: Some(Box::new(fitted)),
    })
}

/// Captured failures make a population evaluation the sum over the subjects that succeeded,
/// which the refuse-trial policy never forms.
fn refuse_captured_failures(policy: &RuntimePolicy) -> Result<()> {
    if policy.capture_subject_failures {
        return Err(MantraError::Validation(
            "a QSP calibration refuses a trial at which an experiment fails (failure policy \
             refuse_trial); --capture-failures would fit the sum over the experiments that \
             succeeded, so it is refused"
                .into(),
        ));
    }
    Ok(())
}

/// The endpoint fingerprints and source a fit's decomposition is compared by (issue #225), as
/// `mantra fit` stamps them.
fn stamp(
    fitted: &mut FitResult,
    package: &ModelPackage,
    compiled: &Compiled,
    calibration: &SegmentedPopulation,
) -> Result<()> {
    let source = mantra_engine::EvaluationSource {
        model_hash: package.semantic_hash()?,
        event_fingerprint: compiled.report.digests.events_fingerprint.clone(),
    };
    let fingerprints =
        mantra_engine::objective_decomposition::endpoint_fingerprints(&compiled.plan, calibration)?;
    if let Some(d) = fitted.objective_decomposition.as_deref_mut() {
        d.stamp(source, &fingerprints);
    }
    if let Some(d) = fitted
        .population_evaluation
        .objective_decomposition
        .as_deref_mut()
    {
        d.stamp_fingerprints(&fingerprints);
    }
    Ok(())
}

fn estimates(plan: &ExecutableModelPlan, report: &CompilationReport) -> Vec<Estimate> {
    let held: BTreeSet<&str> = report.held.iter().map(String::as_str).collect();
    plan.model
        .parameters
        .iter()
        .map(|p| Estimate {
            parameter: p.id.0.clone(),
            value: p.value,
            unit: p.unit.symbol.clone(),
            held: held.contains(p.id.0.as_str()),
        })
        .collect()
}

struct LedgerReading {
    ledger: Ledger,
    total: Option<f64>,
    failures: Vec<ExperimentFailure>,
}

/// Evaluates the calibration split at `plan` with every failure captured and regroups the
/// evaluation's own endpoint terms by experiment. No record is scored a second time.
fn ledger_at(
    compiled: &Compiled,
    plan: &ExecutableModelPlan,
    calibration: &SegmentedPopulation,
    measurements: &QspMeasurements,
    policy: &RuntimePolicy,
    point: LedgerPoint,
) -> Result<LedgerReading> {
    let capturing = RuntimePolicy {
        capture_subject_failures: true,
        ..policy.clone()
    };
    let evaluation = mantra_engine::evaluate_population(plan, calibration, &capturing)?;
    Ok(regroup(compiled, &evaluation, measurements, point))
}

fn regroup(
    compiled: &Compiled,
    evaluation: &PopulationEvaluation,
    measurements: &QspMeasurements,
    point: LedgerPoint,
) -> LedgerReading {
    let experiment_of = |subject: &str| {
        compiled
            .experiment_of(subject)
            .map(|(e, _)| e.id.clone())
            .unwrap_or_else(|| subject.to_string())
    };
    let failures: Vec<ExperimentFailure> = evaluation
        .failures
        .iter()
        .map(|f| ExperimentFailure {
            experiment: experiment_of(&f.subject.0),
            subject: f.subject.0.clone(),
            reason: f.message.clone(),
        })
        .collect();
    let failed: BTreeMap<&str, &str> = failures
        .iter()
        .map(|f| (f.experiment.as_str(), f.reason.as_str()))
        .collect();

    // Each endpoint's term by experiment, from the evaluation's own decomposition, with the
    // additions and magnitudes behind them for the reconciliation bound.
    let mut terms: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut additions = 0usize;
    let mut magnitude = 0.0f64;
    for subject in &evaluation.subjects {
        let experiment = experiment_of(&subject.subject.0);
        if let Some(decomposition) = subject.objective_decomposition.as_deref() {
            if let Some(r) = &decomposition.reconciliation {
                additions += r.additions;
                magnitude += r.magnitude;
            }
            for endpoint in &decomposition.endpoints {
                *terms
                    .entry((experiment.clone(), endpoint.endpoint.0.clone()))
                    .or_insert(0.0) += endpoint.data_nll;
                additions += 1;
            }
        }
    }

    // Record counts and replicates from the measurements, so a failed or validation row is
    // counted as an evaluated one is.
    let mut records: BTreeMap<(String, String), BTreeMap<String, usize>> = BTreeMap::new();
    let mut replicates: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for row in &measurements.rows {
        *records
            .entry((row.experiment.clone(), row.endpoint.clone()))
            .or_default()
            .entry(row.record.state().into())
            .or_insert(0) += 1;
        replicates
            .entry(row.experiment.clone())
            .or_default()
            .insert(
                row.replicate
                    .clone()
                    .unwrap_or_else(|| DEFAULT_REPLICATE.into()),
            );
    }

    let mut rows = Vec::new();
    for experiment in &compiled.report.experiments {
        for ((e, endpoint), counts) in records.iter().filter(|((e, _), _)| *e == experiment.id) {
            let (status, nll) = match experiment.split {
                Split::Validation => (RowStatus::ValidationNotInObjective, None),
                Split::Calibration => match failed.get(experiment.id.as_str()) {
                    Some(reason) => (
                        RowStatus::Failed {
                            reason: (*reason).to_string(),
                        },
                        None,
                    ),
                    None => (
                        RowStatus::Evaluated,
                        terms.get(&(e.clone(), endpoint.clone())).copied(),
                    ),
                },
            };
            rows.push(LedgerRow {
                experiment: experiment.id.clone(),
                split: experiment.split,
                endpoint: endpoint.clone(),
                replicates: replicates.get(e).map_or(0, BTreeSet::len),
                records: counts.clone(),
                status,
                nll,
            });
        }
    }

    let total = match evaluation.status {
        PopulationStatus::Converged | PopulationStatus::Unconverged if failures.is_empty() => {
            evaluation.objective
        }
        PopulationStatus::Converged
        | PopulationStatus::Unconverged
        | PopulationStatus::PartialSuccess
        | PopulationStatus::Failed => None,
    };
    let reconciliation = total.map(|total| {
        let sum: f64 = rows.iter().filter_map(|r| r.nll).sum();
        Reconciliation::of(total, sum, additions, magnitude)
    });
    LedgerReading {
        ledger: Ledger {
            point,
            rows,
            reconciliation,
        },
        total,
        failures,
    }
}
