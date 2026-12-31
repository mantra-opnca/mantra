//! `mantra qsp fit` (issue #329, `docs/qsp.md` "The result"): a result that names the declared
//! objective, its formula, scale and unit, and a ledger of every experiment and endpoint.
//!
//! Under `DeterministicMechanisticLikelihood` it is the existing fit of the compiled pair,
//! unchanged. Under `WeightedResidualCost` it is the cost's own trust region (`crate::wrc`).
//! Either way a trial at which an experiment fails is refused, so an objective over fewer
//! experiments than the protocol's is never formed. The ledger is read with every failure kept,
//! at one point only (the start, or the point the fit reports), so it can name every experiment
//! that fails there; a total is given only where none did.

use crate::compile::{compile, CompilationReport, Compiled};
use crate::measurements::{QspMeasurements, DEFAULT_REPLICATE};
use crate::protocol::{QspProtocol, Split};
use crate::request::{ObjectiveDeclaration, QspCalibrationRequest};
use crate::wrc::{WeightedResidualCost, WrcFit, WrcUncertainty};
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
    /// The objective at the point reported, on the header's `scale`. Absent where any
    /// calibration experiment failed there: a sum over fewer experiments is never reported as
    /// the objective.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    /// Every calibration experiment that failed at the point reported.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<ExperimentFailure>,
    pub ledger: Ledger,
    /// The wrapped fit of the compiled pair, labelled as the engine labels it
    /// (`FixedEffectsLikelihood`); absent where no fit ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub fit: Option<Box<FitResult>>,
    /// The `WeightedResidualCost` fit: its trust region, its metric and the uncertainty its
    /// weights' declared meaning supports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wrc: Option<Box<WrcFit>>,
    /// Each equilibrated experiment's residual test at the point reported (issue #329, slice 3);
    /// one that fails is reported here and on stderr, never dropped.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub equilibria: Vec<crate::equilibrium::EquilibriumCertificate>,
}

/// The equilibrium certificates at `plan`'s values.
pub(crate) fn equilibria_at(
    compiled: &Compiled,
    plan: &mantra_model::ExecutableModelPlan,
    protocol: &QspProtocol,
    policy: &RuntimePolicy,
) -> Result<Vec<crate::equilibrium::EquilibriumCertificate>> {
    let at = Compiled {
        plan: plan.clone(),
        ..compiled.clone()
    };
    crate::equilibrium::certificates(
        &at,
        protocol,
        policy.generic_ode_solver,
        policy.num_threads.unwrap_or(1),
    )
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Header {
    /// The declared objective: the name every reader refuses a QSP result by.
    pub objective_name: String,
    pub formula: String,
    pub scale: ObjectiveScale,
    pub reduction_unit: String,
    /// The name the engine evaluates the compiled pair under: the same value, bit for bit, with
    /// experiments as the unit. Absent for the residual cost, which the engine does not evaluate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluated_as: Option<String>,
    pub optimizer: String,
    pub protocol: String,
}

/// What the total and every ledger value are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveScale {
    /// A negative log-likelihood, every term normalized.
    NegativeLogLikelihood,
    /// A weighted residual cost: no normalization, never a log likelihood.
    WeightedResidualCost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The fit ran; `fit.converged` or `wrc.converged` says whether it converged.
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
    /// Not read by the objective (a residual parameter under the residual cost): left at the
    /// package's value, never an estimate.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub not_read: bool,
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
    /// The rows against `total`, within the declared rounding bound of the two summation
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
    /// The endpoint's records' terms on the header's scale, summed over the experiment's
    /// replicates; only on an evaluated row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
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

/// Fits the calibration split under the request's objective, with its parameter uncertainty.
pub fn fit(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    policy: &RuntimePolicy,
) -> Result<QspFitResult> {
    fit_reporting(package, protocol, measurements, request, policy, true)
}

/// [`fit`], its parameter uncertainty left out unless `uncertainty`. The likelihood's is a second
/// derivative in every pair of estimated parameters, which on a network with many of them costs far
/// more than the fit. The residual cost's is read from the metric its steps form, so there is
/// nothing to leave out and the choice is refused.
pub fn fit_reporting(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    policy: &RuntimePolicy,
    uncertainty: bool,
) -> Result<QspFitResult> {
    refuse_captured_failures(policy)?;
    if !uncertainty
        && matches!(
            request.objective,
            ObjectiveDeclaration::WeightedResidualCost { .. }
        )
    {
        return Err(MantraError::Validation(format!(
            "{WEIGHTED_RESIDUAL_COST_NAME} reads its covariance from the metric its own steps form: \
             there is no uncertainty step to leave out (`--no-uncertainty`)"
        )));
    }
    if matches!(
        request.objective,
        ObjectiveDeclaration::WeightedResidualCost { .. }
    ) && !policy.execution.ode_gradient.is_forward()
    {
        // The cost's steps read the residual Jacobian `J` (its gradient `J'Wr` and its
        // Gauss-Newton `J'WJ`), which only forward sensitivities give.
        return Err(MantraError::Validation(format!(
            "{WEIGHTED_RESIDUAL_COST_NAME} reads its residuals' Jacobian, which neither \
             adjoint gradient forms (`--ode-gradient`); the checkpointed adjoint (issue #329) \
             differentiates {DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME} under bfgs or lbfgs"
        )));
    }
    let compiled = compile(package, protocol, Some(measurements), Some(request))?;
    let calibration = compiled.split(Split::Calibration);
    if calibration.subjects.is_empty() {
        return Err(MantraError::Validation(format!(
            "protocol {} has no calibration experiment with a measurement to fit",
            protocol.id
        )));
    }
    if mantra_engine::ode_batch::is_installed() {
        // Issue #480: only a search of the cost scores many points without a derivative.
        let batched = matches!(
            request.objective,
            ObjectiveDeclaration::WeightedResidualCost { .. }
        ) && request.global_search.is_some();
        if !batched {
            return Err(MantraError::Unsupported(format!(
                "a back end scores the candidates of a population search under \
                 {WEIGHTED_RESIDUAL_COST_NAME}; this request has none (a local fit reads \
                 derivatives, and {DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME}'s search scores by \
                 the population evaluation)"
            )));
        }
        mantra_engine::ode_batch::check(&compiled.plan, &policy.generic_ode_solver)?;
    }
    match &request.objective {
        ObjectiveDeclaration::DeterministicMechanisticLikelihood => fit_likelihood(
            package,
            protocol,
            measurements,
            request,
            policy,
            compiled,
            &calibration,
            uncertainty,
        ),
        ObjectiveDeclaration::WeightedResidualCost {
            transform,
            variance_meaning,
            ..
        } => fit_residual_cost(
            protocol,
            measurements,
            request,
            policy,
            compiled,
            &calibration,
            *transform,
            *variance_meaning,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_likelihood(
    package: &ModelPackage,
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    policy: &RuntimePolicy,
    compiled: Compiled,
    calibration: &SegmentedPopulation,
    uncertainty: bool,
) -> Result<QspFitResult> {
    let optimizer: OptimizerKind = request.optimizer.parse()?;
    let header = Header {
        objective_name: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_NAME.into(),
        formula: DETERMINISTIC_MECHANISTIC_LIKELIHOOD_FORMULA.into(),
        scale: ObjectiveScale::NegativeLogLikelihood,
        reduction_unit: REDUCTION_UNIT.into(),
        evaluated_as: Some(mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME.into()),
        // As the cost's header names it (issue #413).
        optimizer: if request.trust_region_step.is_default() {
            optimizer.name().into()
        } else {
            format!(
                "{}[trust_region={}]",
                optimizer.name(),
                request.trust_region_step.label()
            )
        },
        protocol: protocol.id.clone(),
    };

    let start = ledger_at(
        &compiled,
        &compiled.plan,
        calibration,
        measurements,
        policy,
        LedgerPoint::Start,
    )?;
    if !start.failures.is_empty() {
        return Ok(not_evaluable(header, &compiled, start, &[]));
    }

    let mut config = FitConfig::default();
    if let Some(max_iterations) = request.max_iterations {
        config.max_iterations = max_iterations;
    }
    config.global_search = request.global_search.clone().map(Box::new);
    config.trust_region_step = request.trust_region_step.clone();
    mantra_exec::progress::stage(if config.global_search.is_some() {
        "search"
    } else {
        "fit"
    });
    let mut fitted =
        mantra_fit::fit_with_optimizer(optimizer, &compiled.plan, calibration, policy, &config)?;
    mantra_exec::progress::stage(if uncertainty {
        "uncertainty and ledger"
    } else {
        "ledger"
    });
    stamp(&mut fitted, package, &compiled, calibration)?;
    if uncertainty {
        mantra_fit::uncertainty::record_parameter_uncertainty(
            package,
            &mut fitted,
            calibration,
            policy,
            &ParameterUncertaintyRequest::default(),
        );
    }
    let (_, _, reported_plan) =
        mantra_fit::uncertainty::compile_fitted_plan(package, &fitted, calibration)?;
    let reported = ledger_at(
        &compiled,
        &reported_plan,
        calibration,
        measurements,
        policy,
        LedgerPoint::Reported,
    )?;
    let equilibria = equilibria_at(&compiled, &reported_plan, protocol, policy)?;
    Ok(QspFitResult {
        schema_version: QSP_FIT_RESULT_SCHEMA.into(),
        equilibria,
        header,
        outcome: Outcome::Fitted,
        estimates: estimates(&reported_plan, &compiled.report, &[]),
        compilation: compiled.report,
        total: reported.total,
        failures: reported.failures,
        ledger: reported.ledger,
        fit: Some(Box::new(fitted)),
        wrc: None,
    })
}

fn not_evaluable(
    header: Header,
    compiled: &Compiled,
    start: LedgerReading,
    not_read: &[String],
) -> QspFitResult {
    QspFitResult {
        schema_version: QSP_FIT_RESULT_SCHEMA.into(),
        header,
        outcome: Outcome::StartNotEvaluable,
        estimates: estimates(&compiled.plan, &compiled.report, not_read),
        compilation: compiled.report.clone(),
        total: None,
        failures: start.failures,
        ledger: start.ledger,
        fit: None,
        wrc: None,
        equilibria: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_residual_cost(
    protocol: &QspProtocol,
    measurements: &QspMeasurements,
    request: &QspCalibrationRequest,
    policy: &RuntimePolicy,
    compiled: Compiled,
    calibration: &SegmentedPopulation,
    transform: crate::request::ResidualTransform,
    variance_meaning: crate::request::VarianceMeaning,
) -> Result<QspFitResult> {
    // Without a search the request names the cost's optimizer: its own trust region, `rtr`, or
    // a catalog line-search optimizer (issue #329). With one it names the search, whose polish
    // names the local optimizer.
    let local: OptimizerKind = match &request.global_search {
        None => {
            let named: OptimizerKind = request.optimizer.parse()?;
            if !crate::wrc::fits_residual_cost(named) {
                return Err(crate::wrc::refuse_optimizer(named));
            }
            named
        }
        Some(_) => OptimizerKind::Rtr,
    };
    let expected = request
        .global_search
        .as_ref()
        .map_or(local.spec().name, |search| {
            search.algorithm.optimizer().spec().name
        });
    if request.optimizer != expected {
        return Err(MantraError::Unsupported(format!(
            "{WEIGHTED_RESIDUAL_COST_NAME} under a population search names the search as its \
             optimizer (here `{expected}`), its polish naming the local optimizer, not `{}`",
            request.optimizer
        )));
    }
    let header = Header {
        objective_name: WEIGHTED_RESIDUAL_COST_NAME.into(),
        formula: crate::wrc::WEIGHTED_RESIDUAL_COST_FORMULA.into(),
        scale: ObjectiveScale::WeightedResidualCost,
        reduction_unit: REDUCTION_UNIT.into(),
        evaluated_as: None,
        // The trust region its `rtr` steps take, declared only where it is not the default, so a
        // default fit's header is what it was (issue #413).
        optimizer: if request.trust_region_step.is_default() {
            expected.into()
        } else {
            format!(
                "{expected}[trust_region={}]",
                request.trust_region_step.label()
            )
        },
        protocol: protocol.id.clone(),
    };
    let not_read: Vec<String> = compiled
        .plan
        .residual_parameter_ids()
        .into_iter()
        .map(|id| id.0)
        .collect();
    let cost = WeightedResidualCost::new(
        &compiled,
        &compiled.plan,
        calibration,
        measurements,
        request,
        transform,
        policy,
    )?;
    let start_point = compiled.plan.fixed_coordinates();
    let start = cost_ledger(
        &compiled,
        &cost,
        &start_point,
        measurements,
        LedgerPoint::Start,
    )?;
    if !start.failures.is_empty() {
        return Ok(not_evaluable(header, &compiled, start, &not_read));
    }

    let stopping = crate::wrc::WrcStopping {
        max_iterations: request.max_iterations,
        predicted_decrease_tolerance: request.predicted_decrease_tolerance,
    };
    let geometry = crate::wrc::conventional_geometry(&cost, &request.trust_region_step)?;
    // Live status (issue #417): the cost's trust-region iterations report as a calibration's,
    // and each stage is named; nothing here reaches the result.
    let (optimum, search) = mantra_exec::progress::named_loop(
        mantra_exec::progress::Loop::CalibrationFit,
        || -> Result<_> {
            Ok(match &request.global_search {
                None => {
                    mantra_exec::progress::stage("local fit");
                    (
                        crate::wrc::minimize(
                            &cost,
                            &start_point,
                            &stopping,
                            local,
                            geometry.as_ref(),
                        )?,
                        None,
                    )
                }
                Some(search_request) => {
                    mantra_exec::progress::stage("search");
                    let (optimum, search) =
                        crate::wrc::search(&cost, search_request, &stopping, geometry.as_ref())?;
                    (optimum, Some(Box::new(search)))
                }
            })
        },
    )?;
    mantra_exec::progress::stage("ledger and uncertainty");
    let reported_plan = compiled
        .plan
        .with_free_fixed_coordinates(&optimum.coordinates)?;
    let reported = cost_ledger(
        &compiled,
        &cost,
        &optimum.coordinates,
        measurements,
        LedgerPoint::Reported,
    )?;
    // Issue #413: a coordinate the declared box holds at a side has no covariance the cost's
    // curvature there describes.
    let declared_bounds = match &geometry {
        Some(geometry) => mantra_fit::declared_bound_diagnostics(
            &compiled
                .plan
                .chart_coordinates(&[mantra_model::ChartBlock::Fixed])
                .iter()
                .map(|coordinate| coordinate.describe())
                .collect::<Vec<_>>(),
            &optimum.coordinates,
            geometry,
        )?,
        None => Vec::new(),
    };
    let (metric_spectrum, uncertainty) = if reported.failures.is_empty() {
        let at = cost.evaluate(&optimum.coordinates)?;
        let (spectrum, uncertainty) =
            crate::wrc::uncertainty(&reported_plan, &at, variance_meaning)?;
        let uncertainty = match uncertainty {
            WrcUncertainty::Covariance { .. } if !declared_bounds.is_empty() => {
                WrcUncertainty::Unavailable {
                    reason: format!(
                        "estimate_at_declared_bound: {} estimated coordinate(s) at a side of \
                         the conventional trust region's declared box (issue #413)",
                        declared_bounds.len()
                    ),
                }
            }
            other => other,
        };
        (Some(spectrum), uncertainty)
    } else {
        (
            None,
            WrcUncertainty::Unavailable {
                reason: "a calibration experiment failed at the reported point".into(),
            },
        )
    };
    let wrc = WrcFit {
        transform,
        variance_meaning,
        records_scored: cost.records_scored(),
        estimated_coordinates: compiled.plan.fixed_coordinate_labels(),
        residual_parameters_not_read: not_read.clone(),
        converged: optimum.converged,
        reason: optimum.reason,
        detail: optimum.detail,
        gradient_norm: optimum.gradient_norm,
        predicted_decrease_tolerance: request.predicted_decrease_tolerance,
        iterations: optimum.iterations,
        line_search_iterations: optimum.line_search_iterations,
        search,
        metric_spectrum,
        declared_bounds,
        uncertainty,
    };
    let equilibria = equilibria_at(&compiled, &reported_plan, protocol, policy)?;
    Ok(QspFitResult {
        schema_version: QSP_FIT_RESULT_SCHEMA.into(),
        equilibria,
        header,
        outcome: Outcome::Fitted,
        estimates: estimates(&reported_plan, &compiled.report, &not_read),
        compilation: compiled.report.clone(),
        total: reported.total,
        failures: reported.failures,
        ledger: reported.ledger,
        fit: None,
        wrc: Some(Box::new(wrc)),
    })
}

/// Captured failures make a population evaluation the sum over the subjects that succeeded,
/// which the refuse-trial policy never forms.
pub(crate) fn refuse_captured_failures(policy: &RuntimePolicy) -> Result<()> {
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

fn estimates(
    plan: &ExecutableModelPlan,
    report: &CompilationReport,
    not_read: &[String],
) -> Vec<Estimate> {
    let held: BTreeSet<&str> = report.held.iter().map(String::as_str).collect();
    plan.model
        .parameters
        .iter()
        .map(|p| Estimate {
            parameter: p.id.0.clone(),
            value: p.value,
            unit: p.unit.symbol.clone(),
            held: held.contains(p.id.0.as_str()),
            not_read: not_read.contains(&p.id.0),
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

/// What a ledger is built from: the failures, each experiment and endpoint's summed terms, the
/// total where there is one, and the additions and magnitudes behind the terms.
struct Gathered {
    failures: Vec<ExperimentFailure>,
    terms: BTreeMap<(String, String), f64>,
    total: Option<f64>,
    additions: usize,
    magnitude: f64,
}

fn experiment_of(compiled: &Compiled, subject: &str) -> String {
    compiled
        .experiment_of(subject)
        .map(|(e, _)| e.id.clone())
        .unwrap_or_else(|| subject.to_string())
}

fn regroup(
    compiled: &Compiled,
    evaluation: &PopulationEvaluation,
    measurements: &QspMeasurements,
    point: LedgerPoint,
) -> LedgerReading {
    let failures: Vec<ExperimentFailure> = evaluation
        .failures
        .iter()
        .map(|f| ExperimentFailure {
            experiment: experiment_of(compiled, &f.subject.0),
            subject: f.subject.0.clone(),
            reason: f.message.clone(),
        })
        .collect();
    // Each endpoint's term by experiment, from the evaluation's own decomposition, with the
    // additions and magnitudes behind them for the reconciliation bound.
    let mut terms: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut additions = 0usize;
    let mut magnitude = 0.0f64;
    for subject in &evaluation.subjects {
        let experiment = experiment_of(compiled, &subject.subject.0);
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
    let total = match evaluation.status {
        PopulationStatus::Converged | PopulationStatus::Unconverged if failures.is_empty() => {
            evaluation.objective
        }
        PopulationStatus::Converged
        | PopulationStatus::Unconverged
        | PopulationStatus::PartialSuccess
        | PopulationStatus::Failed => None,
    };
    build_ledger(
        compiled,
        measurements,
        point,
        Gathered {
            failures,
            terms,
            total,
            additions,
            magnitude,
        },
    )
}

/// The residual cost's ledger at chart coordinates `z`: every replicate's terms, every failure
/// kept with its replicate, and a total (summed in subject order through the policy's reducer)
/// only where none failed.
fn cost_ledger(
    compiled: &Compiled,
    cost: &WeightedResidualCost<'_>,
    z: &[f64],
    measurements: &QspMeasurements,
    point: LedgerPoint,
) -> Result<LedgerReading> {
    let endpoints: Vec<String> = cost
        .plan
        .model
        .endpoints
        .iter()
        .map(|e| e.id.0.clone())
        .collect();
    let mut failures = Vec::new();
    let mut terms: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut total = mantra_exec::reduce::Accumulator::scalar(cost.policy.execution.reduction());
    let mut additions = 0usize;
    let mut magnitude = 0.0f64;
    for (subject, outcome) in cost.population.subjects.iter().zip(cost.subject_costs(z)?) {
        let experiment = experiment_of(compiled, &subject.subject.0);
        match outcome {
            Ok(subject_cost) => {
                total.add(&subject_cost.cost);
                additions += 2 * subject_cost.records + 1;
                magnitude += subject_cost.cost;
                for (endpoint, value) in subject_cost.endpoint_costs {
                    *terms
                        .entry((experiment.clone(), endpoints[endpoint].clone()))
                        .or_insert(0.0) += value;
                }
            }
            Err(error) => failures.push(ExperimentFailure {
                experiment,
                subject: subject.subject.0.clone(),
                reason: error.to_string(),
            }),
        }
    }
    let total = failures.is_empty().then(|| total.finish());
    Ok(build_ledger(
        compiled,
        measurements,
        point,
        Gathered {
            failures,
            terms,
            total,
            additions,
            magnitude,
        },
    ))
}

fn build_ledger(
    compiled: &Compiled,
    measurements: &QspMeasurements,
    point: LedgerPoint,
    gathered: Gathered,
) -> LedgerReading {
    let Gathered {
        failures,
        terms,
        total,
        additions,
        magnitude,
    } = gathered;
    let failed: BTreeMap<&str, &str> = failures
        .iter()
        .map(|f| (f.experiment.as_str(), f.reason.as_str()))
        .collect();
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
            let (status, value) = match experiment.split {
                Split::Validation => (RowStatus::ValidationNotInObjective, None),
                Split::Calibration => match failed.get(experiment.id.as_str()) {
                    Some(reason) => (
                        RowStatus::Failed {
                            reason: (*reason).to_string(),
                        },
                        None,
                    ),
                    // An endpoint with no scored record contributes nothing.
                    None => (
                        RowStatus::Evaluated,
                        Some(
                            terms
                                .get(&(e.clone(), endpoint.clone()))
                                .copied()
                                .unwrap_or(0.0),
                        ),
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
                value,
            });
        }
    }

    let reconciliation = total.map(|total| {
        let sum: f64 = rows.iter().filter_map(|r| r.value).sum();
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
