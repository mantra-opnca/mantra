//! History-conditioned prediction (issue #212, Stage 2): a subject's trajectory and response
//! predictions given its records up to a cutoff, with their uncertainty.
//!
//! A **prospective** prediction uses only what was known at the cutoff: every observation-class
//! record after it (a covariate measurement or a response) becomes an excluded record, kept in the
//! stream so its prediction is reported, and never read; doses and the other model actions after
//! the cutoff are kept, as the regimen the prediction is made under. A **retrospective** prediction
//! (smoothing) reads every record. Either way the method is named `laplace_posterior`: at each
//! parameter set, the subject's random effects (response effects and trajectory effects alike) are
//! drawn from the Laplace approximation of their posterior, `N(mode, H^-1)` at the conditional
//! mode, and each draw is propagated through the model's own solve; that is exact only where the
//! model is linear-Gaussian in the random effects. With a fit's uncertainty draws, replicate `r`
//! takes the `r mod n`-th successful draw's parameters, so the spread is the random effects'
//! posterior and the parameters' uncertainty together; without them it is the random effects'
//! alone, at the fitted point, and the report says which. Failed draws and replicates stay in the
//! denominators. A requested time outside a trajectory's declared observation window is not
//! predicted on its endpoint (the trajectory is declared only there), and the report counts it.

use std::collections::{BTreeMap, BTreeSet};

use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_engine::{eta_posterior_covariance, evaluate_subject, simulate_subject_predictions};
use mantra_engine::{KeyedRng, Prediction};
use mantra_fit::geometric_uncertainty::{ExperimentalMetricKind, PopulationMetricField};
use mantra_fit::ParameterUncertaintyReport;
use mantra_model::clocks::{ClockLeaf, TimeAnchor};
use mantra_model::{ExecutableModelPlan, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const FREM_PREDICTION_REQUEST_SCHEMA: &str = "mantra.frem-prediction-request/v1alpha1";
pub const FREM_PREDICTION_REPORT_SCHEMA: &str = "mantra.frem-prediction-report/v1alpha1";

/// Which records a prediction is conditioned on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FremPredictionMode {
    /// Only the records at or before the cutoff: what was known then.
    Prospective,
    /// Every record: the subject's whole history smooths every time.
    Retrospective,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(title = "mantra FREM prediction request")]
pub struct FremPredictionRequest {
    /// Always `mantra.frem-prediction-request/v1alpha1`.
    pub schema_version: String,
    pub mode: FremPredictionMode,
    /// The last time whose records a prospective prediction reads, in the events' time unit;
    /// required for a prospective prediction, and not read by a retrospective one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<f64>,
    /// Times to predict at beyond the subject's own records, on every endpoint.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub times: Vec<f64>,
    /// The subjects to predict; every subject when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subjects: Vec<String>,
    pub replicates: usize,
    pub seed: u64,
    #[serde(default = "default_quantiles")]
    pub quantile_probabilities: Vec<f64>,
}

fn default_quantiles() -> Vec<f64> {
    vec![0.05, 0.5, 0.95]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FremPredictedPoint {
    pub time: f64,
    /// The endpoint predicted.
    pub endpoint: SemanticId,
    /// The measured covariate, where the endpoint is a trajectory's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub covariate: Option<SemanticId>,
    /// The record's source row; absent for a requested time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_row: Option<usize>,
    /// The record's state as read (`observed`, `censored`, `missing`, `excluded`, ...),
    /// `excluded_after_cutoff` for a record a prospective prediction kept and did not read, or
    /// `requested` for a requested time.
    pub kind: String,
    /// The prediction at the fitted parameters and the conditional mode.
    pub at_mode: f64,
    /// Over the successful replicates; absent with none (with fewer than two, the standard
    /// deviation).
    pub mean: Option<f64>,
    pub standard_deviation: Option<f64>,
    /// At the request's probabilities; empty with no successful replicate.
    pub quantiles: Vec<f64>,
    pub replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FremSubjectPrediction {
    pub subject: String,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Observed, censored and aggregate records the prediction read.
    pub records_read: usize,
    /// Observation-class records after the cutoff, kept and not read (prospective only).
    pub records_after_cutoff: usize,
    /// Requested (time, endpoint) pairs outside a trajectory's observation window, not predicted.
    pub requested_outside_window: usize,
    /// The conditional mode of the random effects at the fitted parameters, in the plan's order.
    /// With categorical covariates (issue #302), the mode within the most probable cell
    /// (`mode_cell`), the effects within that cell.
    pub mode: Vec<f64>,
    /// The cell `mode` is in, where the model has categorical covariates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_cell: Option<String>,
    /// Each cell the subject's records allow and its posterior probability at the fitted
    /// parameters (issue #302); a replicate draws its cell from these before its random effects.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cells: BTreeMap<String, f64>,
    /// The Laplace posterior covariance there, `H^-1`.
    pub posterior_covariance: Vec<Vec<f64>>,
    pub predictions: Vec<FremPredictedPoint>,
    /// Replicates whose parameter set had no posterior for this subject or whose solve failed;
    /// they are in every point's denominator `replicates + failed_replicates`.
    pub failed_replicates: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(title = "mantra FREM prediction report")]
pub struct FremPredictionReport {
    /// Always `mantra.frem-prediction-report/v1alpha1`.
    pub schema_version: String,
    pub model_hash: String,
    pub method: String,
    pub method_description: String,
    pub mode: FremPredictionMode,
    pub mode_description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cutoff: Option<f64>,
    pub random_effects: Vec<SemanticId>,
    /// What the spread is: the random effects' posterior alone, or with parameter draws.
    pub parameter_uncertainty: String,
    pub parameter_draws_used: usize,
    pub parameter_draws_failed: usize,
    pub replicates: usize,
    pub seed: u64,
    pub quantile_probabilities: Vec<f64>,
    pub subjects: Vec<FremSubjectPrediction>,
}

const METHOD: &str = "laplace_posterior";
const METHOD_DESCRIPTION: &str = "each replicate draws the subject's random effects from N(mode, \
H^-1), the Laplace approximation of their posterior at the conditional mode under its parameter \
set, and propagates them through the model's own solve, without residual noise; exact only where \
the model is linear-Gaussian in the random effects";

/// The subject as a prediction reads it, with each observation-class record's kind keyed by
/// (source row, endpoint index): records after the cutoff excluded (prospective), and a missing
/// record at each requested time on every endpoint, ordered last at its time.
struct Conditioned {
    subject: SubjectEvents,
    kinds: BTreeMap<(usize, usize), String>,
    requested_from: usize,
    read: usize,
    after: usize,
    outside_window: usize,
}

/// The marker series a clock of the plan is anchored on, directly or as a phase's clock, or an
/// event process of an endpoint reads (its entry, risk gaps, origin and assessments, issue #401).
fn clock_marker_series(plan: &ExecutableModelPlan) -> BTreeSet<&str> {
    fn visit<'a>(leaf: &'a ClockLeaf, out: &mut BTreeSet<&'a str>) {
        match leaf {
            ClockLeaf::Anchored { clock, .. } => {
                if let TimeAnchor::Marker { series } = &clock.anchor {
                    out.insert(series);
                }
            }
            ClockLeaf::Phase { inner, .. } => visit(inner, out),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for clock in &plan.clocks {
        visit(&clock.leaf, &mut out);
    }
    for event in plan
        .endpoints
        .iter()
        .filter_map(|e| e.time_to_event.as_ref())
    {
        out.extend(event.marker_series());
    }
    out
}

/// Issue #303: a prospective prediction keeps the actions after its cutoff as the regimen it is
/// made under, but a marker may be an outcome (an onset, a diagnosis) that was not known at the
/// cutoff. A clock anchored on a marker series with an occurrence after the cutoff would read it,
/// so the prediction is refused by name rather than conditioned on it.
fn refuse_markers_after_cutoff(
    subject: &SubjectEvents,
    plan: &ExecutableModelPlan,
    cutoff: f64,
) -> Result<()> {
    let markers = clock_marker_series(plan);
    if markers.is_empty() {
        return Ok(());
    }
    for record in &subject.events {
        if let EventKind::SeriesEvent { series, .. } = &record.event {
            if record.time > cutoff && markers.contains(series.as_str()) {
                return Err(MantraError::Validation(format!(
                    "a prospective prediction for subject {} at cutoff {cutoff} would read the \
marker `{series}` at event time {}: a clock or an event process of the model reads that series, and an \
occurrence after the cutoff was not known at it; remove that occurrence from the events or \
predict retrospectively (issue #303)",
                    subject.subject.0, record.time
                )));
            }
        }
    }
    Ok(())
}

fn conditioned(
    subject: &SubjectEvents,
    plan: &ExecutableModelPlan,
    request: &FremPredictionRequest,
) -> Result<Conditioned> {
    let cutoff = match request.mode {
        FremPredictionMode::Prospective => request.cutoff,
        FremPredictionMode::Retrospective => None,
    };
    if let Some(cutoff) = cutoff {
        refuse_markers_after_cutoff(subject, plan, cutoff)?;
    }
    let mut events = Vec::with_capacity(subject.events.len());
    let mut kinds = BTreeMap::new();
    let (mut read, mut after) = (0, 0);
    for record in &subject.events {
        let mut record = record.clone();
        if record.event.is_observation() {
            let endpoint = plan.endpoint_index(record.endpoint.as_ref())?;
            let kind = match cutoff {
                Some(cutoff) if record.time > cutoff => {
                    after += 1;
                    let value = match record.event {
                        EventKind::Observation { value } => Some(value),
                        _ => None,
                    };
                    record.event = EventKind::ExcludedObservation {
                        value,
                        reason: format!("after the prediction cutoff {cutoff}"),
                    };
                    "excluded_after_cutoff".to_owned()
                }
                _ => {
                    if matches!(
                        record.event,
                        EventKind::Observation { .. }
                            | EventKind::CensoredObservation { .. }
                            | EventKind::AggregateObservation { .. }
                    ) {
                        read += 1;
                    }
                    mantra_data::event_state(&record.event).to_owned()
                }
            };
            kinds.insert((record.source_row, endpoint), kind);
        }
        events.push(record);
    }
    let requested_from = subject
        .events
        .iter()
        .map(|record| record.source_row + 1)
        .max()
        .unwrap_or(0);
    let mut row = requested_from;
    let mut outside_window = 0;
    for &time in &request.times {
        for (index, endpoint) in plan.endpoints.iter().enumerate() {
            // A trajectory's endpoint is named by its covariate, as a measurement names it.
            let trajectory = plan
                .frem_trajectories()
                .iter()
                .find(|trajectory| trajectory.endpoint == index);
            if let Some(trajectory) = trajectory {
                if time < trajectory.window.start || time > trajectory.window.end {
                    outside_window += 1;
                    continue;
                }
            }
            events.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                subject: subject.subject.clone(),
                time,
                order: Some(i32::MAX),
                source_row: row,
                endpoint: Some(
                    trajectory
                        .map(|trajectory| trajectory.covariate.clone())
                        .unwrap_or_else(|| endpoint.id.clone()),
                ),
                event: EventKind::MissingObservation,
            });
            kinds.insert((row, index), "requested".to_owned());
            row += 1;
        }
    }
    events.sort_by(mantra_data::execution_order);
    Ok(Conditioned {
        subject: SubjectEvents {
            subject: subject.subject.clone(),
            events,
        },
        kinds,
        requested_from,
        read,
        after,
        outside_window,
    })
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    mantra_types::quantile::quantile_sorted(sorted, p, mantra_types::quantile::QuantileType::Type7)
        .expect("a non-empty sample and a probability in [0, 1]")
}

/// One subject's mode and posterior covariance under one parameter set.
fn posterior(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    // The subject's own covariates (a baseline FREM covariate's density, a covariate the model
    // reads), bound as a population evaluation binds them.
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let plan = bound.as_ref().unwrap_or(plan);
    let evaluation = evaluate_subject(plan, subject, policy)?;
    let covariance =
        eta_posterior_covariance(plan, subject, &evaluation.eta, policy.generic_ode_solver)?;
    Ok((evaluation.eta, covariance))
}

/// A conditional mode and the lower factor of its posterior covariance.
type Posterior = (Vec<f64>, Vec<Vec<f64>>);

/// One cell's posterior (issue #302): the plan bound to it, its posterior probability, and its
/// mode and covariance. A plan without categorical covariates is one cell of probability one.
struct CellPosterior {
    plan: ExecutableModelPlan,
    label: Option<String>,
    probability: f64,
    mode: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

fn cell_posteriors(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
) -> Result<Vec<CellPosterior>> {
    let (Some(categories), Some(mixture)) = (
        plan.frem().and_then(|block| block.categories.as_ref()),
        plan.population_mixture.as_ref(),
    ) else {
        let (mode, covariance) = posterior(plan, subject, policy)?;
        return Ok(vec![CellPosterior {
            plan: plan.clone(),
            label: None,
            probability: 1.0,
            mode,
            covariance,
        }]);
    };
    let bound = mantra_engine::covariates::bind_subject_covariates(plan, subject)?;
    let evaluation = evaluate_subject(bound.as_ref().unwrap_or(plan), subject, policy)?;
    let detail = evaluation.mixture.ok_or_else(|| {
        MantraError::Numerical("a cell table's evaluation carries no cell detail".into())
    })?;
    detail
        .classes
        .iter()
        .map(|class| {
            let index = mixture
                .classes
                .iter()
                .position(|declared| declared.id == class.class)
                .expect("an evaluated cell is declared");
            let cell = mantra_engine::bind_mixture_class(plan, &mixture.classes[index])?;
            let (mode, covariance) = posterior(&cell, subject, policy)?;
            Ok(CellPosterior {
                plan: cell,
                label: Some(categories.cell_label(index)),
                probability: class.posterior_probability,
                mode,
                covariance,
            })
        })
        .collect()
}

fn factor(covariance: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    mantra_model::cholesky(covariance).map_err(|_| {
        MantraError::Numerical(
            "the Laplace posterior covariance has no Cholesky factor at the conditional mode"
                .into(),
        )
    })
}

fn validate(request: &FremPredictionRequest) -> Result<()> {
    if request.schema_version != FREM_PREDICTION_REQUEST_SCHEMA {
        return Err(MantraError::Validation(format!(
            "a FREM prediction request is {FREM_PREDICTION_REQUEST_SCHEMA}, not {}",
            request.schema_version
        )));
    }
    match (request.mode, request.cutoff) {
        (FremPredictionMode::Prospective, None) => {
            return Err(MantraError::Validation(
                "a prospective FREM prediction needs a cutoff: the last time whose records it \
                 reads"
                    .into(),
            ))
        }
        (FremPredictionMode::Retrospective, Some(_)) => {
            return Err(MantraError::Validation(
                "a retrospective FREM prediction reads every record, so it takes no cutoff; \
                 use `prospective` to condition on the records up to one"
                    .into(),
            ))
        }
        (_, Some(cutoff)) if !cutoff.is_finite() => {
            return Err(MantraError::Validation("the cutoff must be finite".into()))
        }
        _ => {}
    }
    if request.replicates == 0 {
        return Err(MantraError::Validation(
            "a FREM prediction needs at least one replicate".into(),
        ));
    }
    if request.times.iter().any(|t| !t.is_finite()) {
        return Err(MantraError::Validation(
            "requested prediction times must be finite".into(),
        ));
    }
    if request
        .quantile_probabilities
        .iter()
        .any(|p| !(0.0..=1.0).contains(p))
    {
        return Err(MantraError::Validation(
            "quantile probabilities lie in [0, 1]".into(),
        ));
    }
    Ok(())
}

/// The prediction report of a fitted FREM plan, already bound to `population`'s declarations
/// (see the module documentation). `uncertainty`'s draws, where given, are over the coordinates
/// of the plan's observed-Laplace-Hessian field, and are refused otherwise.
pub fn predict(
    plan: &ExecutableModelPlan,
    model_hash: &str,
    population: &SegmentedPopulation,
    uncertainty: Option<&ParameterUncertaintyReport>,
    request: &FremPredictionRequest,
    policy: &RuntimePolicy,
) -> Result<FremPredictionReport> {
    validate(request)?;
    if let Some(report) = uncertainty {
        report.refuse_conditional_on_network_weights("a FREM prediction")?;
    }
    if plan.frem().is_none() && plan.frem_trajectories().is_empty() {
        return Err(MantraError::Validation(
            "the model has no `frem` section: a FREM prediction conditions on modelled covariates"
                .into(),
        ));
    }
    if let Some(missing) = request
        .subjects
        .iter()
        .find(|name| !population.subjects.iter().any(|s| &s.subject.0 == *name))
    {
        return Err(MantraError::Validation(format!(
            "subject {missing} is not in the events"
        )));
    }
    // The parameter sets the replicates take in turn: the successful uncertainty draws, or none
    // (the fitted point).
    let mut parameter_sets: Vec<ExecutableModelPlan> = Vec::new();
    let mut draws_failed = 0;
    if let Some(report) = uncertainty.filter(|report| !report.draws.is_empty()) {
        let field = PopulationMetricField::new(
            plan,
            population,
            policy,
            ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-5,
            0.0,
        )?;
        let names = field.parameter_names()?;
        if names != report.coordinate_matrix_summary.parameters {
            return Err(MantraError::Validation(format!(
                "the uncertainty report's coordinates ({}) are not the model's ({}): it was made \
                 for another model or chart",
                report.coordinate_matrix_summary.parameters.join(", "),
                names.join(", ")
            )));
        }
        for draw in &report.draws {
            match draw
                .coordinates
                .as_ref()
                .filter(|_| draw.status == Status::Ok)
                .map(|coordinates| field.apply_coordinates(coordinates))
            {
                Some(Ok(drawn)) => parameter_sets.push(drawn),
                _ => draws_failed += 1,
            }
        }
        if parameter_sets.is_empty() {
            return Err(MantraError::Validation(
                "the uncertainty report has no successful draw to predict from".into(),
            ));
        }
    }
    predict_from_sets(
        plan,
        model_hash,
        population,
        &parameter_sets,
        draws_failed,
        request,
        policy,
    )
}

/// [`predict`] with the parameter sets the replicates take in turn given (empty: the fitted
/// point), `draws_failed` of them already lost.
fn predict_from_sets(
    plan: &ExecutableModelPlan,
    model_hash: &str,
    population: &SegmentedPopulation,
    parameter_sets: &[ExecutableModelPlan],
    draws_failed: usize,
    request: &FremPredictionRequest,
    policy: &RuntimePolicy,
) -> Result<FremPredictionReport> {
    let subjects = population
        .subjects
        .iter()
        .filter(|s| request.subjects.is_empty() || request.subjects.contains(&s.subject.0))
        .map(|subject| predict_subject(plan, parameter_sets, subject, request, policy))
        .collect::<Result<Vec<_>>>()?;
    Ok(FremPredictionReport {
        schema_version: FREM_PREDICTION_REPORT_SCHEMA.into(),
        model_hash: model_hash.into(),
        method: METHOD.into(),
        method_description: METHOD_DESCRIPTION.into(),
        mode: request.mode,
        mode_description: match (request.mode, request.cutoff) {
            (FremPredictionMode::Prospective, Some(cutoff)) => format!(
                "prospective: conditioned on the records at or before time {cutoff}; every \
                 later observation-class record is kept, excluded and predicted, and every \
                 model action is kept"
            ),
            _ => "retrospective: conditioned on every record (smoothing)".into(),
        },
        cutoff: request.cutoff,
        random_effects: plan.eta_ids.clone(),
        parameter_uncertainty: if parameter_sets.is_empty() {
            "the random effects' Laplace posterior at the fitted point only: no parameter \
             uncertainty"
                .into()
        } else {
            "the random effects' Laplace posterior at each successful uncertainty draw in turn: \
             posterior and parameter uncertainty together"
                .into()
        },
        parameter_draws_used: parameter_sets.len(),
        parameter_draws_failed: draws_failed,
        replicates: request.replicates,
        seed: request.seed,
        quantile_probabilities: request.quantile_probabilities.clone(),
        subjects,
    })
}

fn summarize(
    plan: &ExecutableModelPlan,
    conditioned: &Conditioned,
    point: &Prediction,
    column: &mut [f64],
    probabilities: &[f64],
) -> FremPredictedPoint {
    column.sort_by(f64::total_cmp);
    let n = column.len();
    let mean = (n > 0).then(|| column.iter().sum::<f64>() / n as f64);
    let standard_deviation = mean
        .filter(|_| n > 1)
        .map(|m| (column.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt());
    let requested = point.source_row >= conditioned.requested_from;
    FremPredictedPoint {
        time: point.time,
        endpoint: plan.endpoints[point.endpoint].id.clone(),
        covariate: plan
            .frem_trajectories()
            .iter()
            .find(|trajectory| trajectory.endpoint == point.endpoint)
            .map(|trajectory| trajectory.covariate.clone()),
        source_row: (!requested).then_some(point.source_row),
        kind: conditioned
            .kinds
            .get(&(point.source_row, point.endpoint))
            .cloned()
            .unwrap_or_else(|| "record".into()),
        at_mode: point.prediction,
        mean,
        standard_deviation,
        quantiles: if n == 0 {
            Vec::new()
        } else {
            probabilities.iter().map(|&p| quantile(column, p)).collect()
        },
        replicates: n,
    }
}

fn predict_subject(
    plan: &ExecutableModelPlan,
    parameter_sets: &[ExecutableModelPlan],
    subject: &SubjectEvents,
    request: &FremPredictionRequest,
    policy: &RuntimePolicy,
) -> Result<FremSubjectPrediction> {
    let conditioned = conditioned(subject, plan, request)?;
    let failed = |error: MantraError| FremSubjectPrediction {
        subject: subject.subject.0.clone(),
        status: Status::Failed,
        error: Some(error.to_string()),
        records_read: conditioned.read,
        records_after_cutoff: conditioned.after,
        requested_outside_window: conditioned.outside_window,
        mode: Vec::new(),
        mode_cell: None,
        cells: BTreeMap::new(),
        posterior_covariance: Vec::new(),
        predictions: Vec::new(),
        failed_replicates: request.replicates,
    };
    let events = &conditioned.subject;
    let cells = match cell_posteriors(plan, events, policy) {
        Ok(found) => found,
        Err(error) => return Ok(failed(error)),
    };
    // The most probable cell's mode (the only one without categorical covariates).
    let map = cells.iter().enumerate().fold(0, |best, (index, cell)| {
        if cell.probability > cells[best].probability {
            index
        } else {
            best
        }
    });
    let (mode, covariance) = (cells[map].mode.clone(), cells[map].covariance.clone());
    let at_mode = match simulate_subject_predictions(
        &cells[map].plan,
        events,
        &mode,
        policy.generic_ode_solver,
    ) {
        Ok(predictions) => predictions,
        Err(error) => return Ok(failed(error)),
    };
    // Each parameter set's mode and posterior factor, found once per subject.
    let sets: Vec<&ExecutableModelPlan> = if parameter_sets.is_empty() {
        vec![plan]
    } else {
        parameter_sets.iter().collect()
    };
    // Each set's cells, each with its probability, plan, mode and posterior factor.
    let factored =
        |cells: Vec<CellPosterior>| -> Option<Vec<(f64, ExecutableModelPlan, Posterior)>> {
            cells
                .into_iter()
                .map(|cell| {
                    factor(&cell.covariance)
                        .ok()
                        .map(|f| (cell.probability, cell.plan, (cell.mode, f)))
                })
                .collect()
        };
    let cell_summary: BTreeMap<String, f64> = cells
        .iter()
        .filter_map(|cell| Some((cell.label.clone()?, cell.probability)))
        .collect();
    let mode_cell = cells[map].label.clone();
    let set_posteriors: Vec<Option<Vec<(f64, ExecutableModelPlan, Posterior)>>> =
        if parameter_sets.is_empty() {
            vec![factored(cells)]
        } else {
            sets.iter()
                .map(|set| {
                    cell_posteriors(set, events, policy)
                        .ok()
                        .and_then(&factored)
                })
                .collect()
        };
    let q = mode.len();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); at_mode.len()];
    let mut failed_replicates = 0;
    for replicate in 0..request.replicates {
        let index = replicate % sets.len();
        let Some(set_cells) = &set_posteriors[index] else {
            failed_replicates += 1;
            continue;
        };
        // The replicate's cell, drawn from the posterior where there is more than one.
        let chosen = if set_cells.len() == 1 {
            0
        } else {
            let mut cell_rng = KeyedRng::new(
                request.seed,
                None,
                replicate,
                &subject.subject.0,
                "frem_cell",
            );
            let u = cell_rng.sample_uniform();
            let mut cumulative = 0.0;
            let mut chosen = set_cells.len() - 1;
            for (position, (probability, _, _)) in set_cells.iter().enumerate() {
                cumulative += probability;
                if u < cumulative {
                    chosen = position;
                    break;
                }
            }
            chosen
        };
        let (_, cell_plan, (center, lower)) = &set_cells[chosen];
        let mut rng = KeyedRng::new(
            request.seed,
            None,
            replicate,
            &subject.subject.0,
            "frem_posterior",
        );
        let xi = rng.sample_standard_normal_vector(q);
        let eta: Vec<f64> = (0..q)
            .map(|i| center[i] + (0..=i).map(|j| lower[i][j] * xi[j]).sum::<f64>())
            .collect();
        match simulate_subject_predictions(cell_plan, events, &eta, policy.generic_ode_solver) {
            Ok(predictions) if predictions.len() == at_mode.len() => {
                for (column, prediction) in columns.iter_mut().zip(&predictions) {
                    column.push(prediction.prediction);
                }
            }
            _ => failed_replicates += 1,
        }
    }
    let predictions = at_mode
        .iter()
        .zip(columns.iter_mut())
        .map(|(point, column)| {
            summarize(
                plan,
                &conditioned,
                point,
                column,
                &request.quantile_probabilities,
            )
        })
        .collect();
    Ok(FremSubjectPrediction {
        subject: subject.subject.0.clone(),
        status: Status::Ok,
        error: None,
        records_read: conditioned.read,
        records_after_cutoff: conditioned.after,
        requested_outside_window: conditioned.outside_window,
        mode,
        mode_cell,
        cells: cell_summary,
        posterior_covariance: covariance,
        predictions,
        failed_replicates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_event_document, load_event_document};
    use mantra_reference::frem_trajectory::{
        reference_trajectory_prediction, ReferenceTrajectoryModel, ReferenceTrajectorySubject,
    };

    const MODEL: &[u8] = include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json"
    );
    const EVENTS: &[u8] = include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/linear_trajectory.events.json"
    );

    #[test]
    fn a_delayed_entry_s_marker_is_one_a_prospective_prediction_may_not_read_ahead() {
        let package = mantra_model::load_model_package(include_bytes!(
            "../../../validation/tte_processes/fixtures/entrant.model.json"
        ))
        .unwrap()
        .package;
        let plan = package.compile().unwrap();
        assert!(clock_marker_series(&plan).contains("ENTRY"));
        let events = load_event_document(include_bytes!(
            "../../../validation/tte_processes/fixtures/entrant.events.json"
        ))
        .unwrap()
        .document;
        let population = population_from(&events);
        let subject = &population.subjects[0];
        let entry = subject
            .events
            .iter()
            .find(|r| matches!(r.event, EventKind::SeriesEvent { .. }))
            .unwrap()
            .time;
        refuse_markers_after_cutoff(subject, &plan, entry).unwrap();
        let error = refuse_markers_after_cutoff(subject, &plan, 0.5 * entry)
            .unwrap_err()
            .to_string();
        assert!(error.contains("marker `ENTRY`"), "{error}");
    }

    fn oracle_model() -> ReferenceTrajectoryModel {
        ReferenceTrajectoryModel {
            intercept: 3.2,
            slope: 0.05,
            response_mean: 1.0,
            coupling: 0.4,
            omega: [
                [0.09, 0.03, 0.002],
                [0.03, 0.16, -0.004],
                [0.002, -0.004, 0.0009],
            ],
            measurement_variance: 0.01,
            residual_variance: 0.04,
        }
    }

    fn population_from(document: &mantra_data::CanonicalEventDocument) -> SegmentedPopulation {
        compile_event_document(document).unwrap()
    }

    fn document() -> mantra_data::CanonicalEventDocument {
        load_event_document(EVENTS).unwrap().document
    }

    fn plan(population: &SegmentedPopulation) -> ExecutableModelPlan {
        let package = mantra_model::load_model_package(MODEL).unwrap().package;
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            package.compile().unwrap(),
            &population.declarations,
        )
        .unwrap();
        mantra_engine::frem::bind_frem_declarations(plan, &population.declarations).unwrap()
    }

    fn request(mode: FremPredictionMode, cutoff: Option<f64>) -> FremPredictionRequest {
        FremPredictionRequest {
            schema_version: FREM_PREDICTION_REQUEST_SCHEMA.into(),
            mode,
            cutoff,
            times: vec![2.0, 9.0, 150.0],
            subjects: Vec::new(),
            replicates: 4000,
            seed: 7,
            quantile_probabilities: vec![0.5],
        }
    }

    /// Issue #302: a subject with a missing category is predicted as a mixture over its cells,
    /// each replicate's cell drawn from their posterior, and one with an observed category under
    /// its own cell alone.
    #[test]
    fn a_missing_category_is_predicted_over_its_cells_posterior() {
        let model = include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem_categorical.model.json"
        );
        let events = include_bytes!(
            "../../../fixtures/frem/one_compartment_oral_frem_categorical.events.json"
        );
        let population =
            compile_event_document(&load_event_document(events).unwrap().document).unwrap();
        let plan = mantra_engine::covariates::bind_series_backed_covariates(
            mantra_model::load_model_package(model)
                .unwrap()
                .package
                .compile()
                .unwrap(),
            &population.declarations,
        )
        .unwrap();
        let mut request = request(FremPredictionMode::Retrospective, None);
        request.times = vec![4.0];
        request.replicates = 200;
        let report = predict(
            &plan,
            "hash",
            &population,
            None,
            &request,
            &RuntimePolicy::default(),
        )
        .unwrap();
        let subject = |name: &str| report.subjects.iter().find(|s| s.subject == name).unwrap();
        let observed = subject("S01");
        assert_eq!(observed.cells.len(), 1);
        assert_eq!(observed.mode_cell.as_deref(), Some("RACE=W"));
        let missing = subject("S03");
        assert_eq!(missing.status, Status::Ok);
        assert_eq!(missing.cells.len(), 3);
        assert!((missing.cells.values().sum::<f64>() - 1.0).abs() < 1e-12);
        let most_probable = missing
            .cells
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(missing.mode_cell.as_deref(), Some(most_probable.as_str()));
        assert_eq!(missing.failed_replicates, 0);
        // Another run is the same bits.
        let again = predict(
            &plan,
            "hash",
            &population,
            None,
            &request,
            &RuntimePolicy::default(),
        )
        .unwrap();
        assert_eq!(report, again);
    }

    type Records = (Vec<(f64, Option<f64>)>, Vec<(f64, Option<f64>)>);

    /// The subject's records from the event document, up to `cutoff` where one is given.
    fn records(
        document: &mantra_data::CanonicalEventDocument,
        subject: &str,
        cutoff: Option<f64>,
    ) -> Records {
        let mut measurements = Vec::new();
        let mut responses = Vec::new();
        for record in document.records.iter().filter(|r| r.subject.0 == subject) {
            if cutoff.is_some_and(|cutoff| record.time > cutoff) {
                continue;
            }
            match &record.event {
                EventKind::CovariateMeasurement { value, .. } => {
                    measurements.push((record.time, *value))
                }
                EventKind::Observation { value } => responses.push((record.time, Some(*value))),
                _ => responses.push((record.time, None)),
            }
        }
        (measurements, responses)
    }

    fn report(
        document: &mantra_data::CanonicalEventDocument,
        request: &FremPredictionRequest,
    ) -> FremPredictionReport {
        let population = population_from(document);
        predict(
            &plan(&population),
            "hash",
            &population,
            None,
            request,
            &RuntimePolicy::default(),
        )
        .unwrap()
    }

    /// Every requested point against the oracle's posterior predictive mean and variance, from
    /// the subject's records up to `cutoff`: the mean exactly (the model is linear in the random
    /// effects, so the prediction at the mode is the posterior mean), the variance to Monte Carlo
    /// error over 4000 replicates.
    fn check_against_oracle(mode: FremPredictionMode, cutoff: Option<f64>) {
        let document = document();
        let report = report(&document, &request(mode, cutoff));
        let mut checked = 0;
        for subject in &report.subjects {
            assert_eq!(subject.status, Status::Ok, "{:?}", subject.error);
            assert_eq!(subject.failed_replicates, 0);
            let (measurements, responses) = records(&document, &subject.subject, cutoff);
            let oracle_subject = ReferenceTrajectorySubject {
                measurements: &measurements,
                responses: &responses,
            };
            for point in subject.predictions.iter().filter(|p| p.kind == "requested") {
                let oracle =
                    reference_trajectory_prediction(&oracle_subject, &oracle_model(), point.time);
                let (mean, variance) = if point.covariate.is_some() {
                    (oracle.trajectory_mean, oracle.trajectory_variance)
                } else {
                    (oracle.response_mean, oracle.response_variance)
                };
                assert!(
                    (point.at_mode - mean).abs() < 1e-8,
                    "{} {} at {}: {} {mean}",
                    subject.subject,
                    point.endpoint.0,
                    point.time,
                    point.at_mode
                );
                let sd = point.standard_deviation.unwrap();
                assert!(
                    (sd * sd / variance - 1.0).abs() < 0.1,
                    "{} {} at {}: variance {} {variance}",
                    subject.subject,
                    point.endpoint.0,
                    point.time,
                    sd * sd
                );
                checked += 1;
            }
            // Time 150 lies outside the trajectory's window [0, 100], so only Y is predicted
            // there.
            assert_eq!(subject.requested_outside_window, 1);
        }
        assert_eq!(checked, report.subjects.len() * 5);
    }

    #[test]
    fn a_retrospective_prediction_is_the_oracle_posterior_predictive() {
        check_against_oracle(FremPredictionMode::Retrospective, None);
    }

    #[test]
    fn a_prospective_prediction_is_the_oracle_s_from_the_records_up_to_the_cutoff() {
        check_against_oracle(FremPredictionMode::Prospective, Some(4.0));
    }

    /// The records after the cutoff with their values moved: every measurement and response
    /// value after it multiplied by 1.3.
    fn with_later_values_moved(cutoff: f64) -> mantra_data::CanonicalEventDocument {
        let mut document = document();
        for record in &mut document.records {
            if record.time <= cutoff {
                continue;
            }
            match &mut record.event {
                EventKind::CovariateMeasurement {
                    value: Some(value), ..
                }
                | EventKind::Observation { value } => *value *= 1.3,
                _ => {}
            }
        }
        document
    }

    #[test]
    fn a_prospective_prediction_never_reads_a_record_after_its_cutoff() {
        let request = request(FremPredictionMode::Prospective, Some(4.0));
        let original = serde_json::to_string(&report(&document(), &request)).unwrap();
        let moved =
            serde_json::to_string(&report(&with_later_values_moved(4.0), &request)).unwrap();
        assert_eq!(original, moved);
        let report = report(&document(), &request);
        assert!(report.subjects.iter().any(|s| s.records_after_cutoff > 0));
        assert!(report
            .subjects
            .iter()
            .flat_map(|s| &s.predictions)
            .any(|p| p.kind == "excluded_after_cutoff"));
        // The same change moves a retrospective prediction: the test can fail.
        let retrospective = self::request(FremPredictionMode::Retrospective, None);
        assert_ne!(
            serde_json::to_string(&self::report(&document(), &retrospective)).unwrap(),
            serde_json::to_string(&self::report(&with_later_values_moved(4.0), &retrospective))
                .unwrap()
        );
    }

    #[test]
    fn parameter_sets_are_taken_in_turn_and_a_set_at_the_fitted_point_changes_only_rounding() {
        let document = document();
        let population = population_from(&document);
        let plan = plan(&population);
        let policy = RuntimePolicy::default();
        let mut request = request(FremPredictionMode::Prospective, Some(4.0));
        request.replicates = 50;
        let alone =
            predict_from_sets(&plan, "hash", &population, &[], 0, &request, &policy).unwrap();
        let field = PopulationMetricField::new(
            &plan,
            &population,
            &policy,
            ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-5,
            0.0,
        )
        .unwrap();
        let point = field.coordinates().unwrap();
        let at_point = field.apply_coordinates(&point).unwrap();
        let same = predict_from_sets(
            &plan,
            "hash",
            &population,
            std::slice::from_ref(&at_point),
            0,
            &request,
            &policy,
        )
        .unwrap();
        // The chart's round trip (`exp(ln x)`) moves the parameters' last bits, nothing else.
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(1.0);
        for (a, b) in alone.subjects.iter().zip(&same.subjects) {
            assert_eq!(a.predictions.len(), b.predictions.len());
            for (p, q) in a.predictions.iter().zip(&b.predictions) {
                assert!(close(p.at_mode, q.at_mode));
                assert!(close(p.mean.unwrap(), q.mean.unwrap()));
                assert!(close(
                    p.standard_deviation.unwrap(),
                    q.standard_deviation.unwrap()
                ));
            }
        }
        // A second set with a larger trajectory intercept, taken by every other replicate. Each
        // set's posterior is its own: where a subject's measurements anchor the trajectory, its
        // mode absorbs most of the shift; s4, with no records, keeps the prior and moves by half
        // the shift (about 0.48). The prediction at the mode is the fitted point's throughout.
        let names = field.parameter_names().unwrap();
        let a0 = names.iter().position(|n| n == "log_A0").unwrap();
        let mut shifted = point.clone();
        shifted[a0] += mantra_types::math::ln(1.3);
        let sets = [at_point, field.apply_coordinates(&shifted).unwrap()];
        let mixed =
            predict_from_sets(&plan, "hash", &population, &sets, 1, &request, &policy).unwrap();
        assert_eq!(mixed.parameter_draws_used, 2);
        assert_eq!(mixed.parameter_draws_failed, 1);
        let mut moved = BTreeMap::new();
        for (a, b) in alone.subjects.iter().zip(&mixed.subjects) {
            for (p, q) in a.predictions.iter().zip(&b.predictions) {
                assert!(close(p.at_mode, q.at_mode));
                if p.covariate.is_some() && p.kind == "requested" && p.time == 9.0 {
                    moved.insert(a.subject.clone(), q.mean.unwrap() - p.mean.unwrap());
                }
            }
        }
        assert!((moved["s4"] - 0.48).abs() < 0.05, "{moved:?}");
        assert!(moved["s1"].abs() < 0.5 * moved["s4"], "{moved:?}");
    }

    /// Before any response, a baseline FREM subject's posterior is the conditional of its
    /// response effects given its recorded covariates, exactly: mode `B_S (z_S - mu_S)` and
    /// covariance `V_S`, `S` the covariates it records, from the oracle's sweep of the joint block.
    #[test]
    fn before_any_response_a_baseline_frem_posterior_is_the_covariates_conditional() {
        const BASELINE: &[u8] =
            include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.model.json");
        const BASELINE_EVENTS: &[u8] =
            include_bytes!("../../../fixtures/frem/one_compartment_oral_frem.events.json");
        let document = load_event_document(BASELINE_EVENTS).unwrap().document;
        let population = compile_event_document(&document).unwrap();
        let package = mantra_model::load_model_package(BASELINE).unwrap().package;
        let plan = mantra_engine::frem::bind_frem_declarations(
            mantra_engine::covariates::bind_series_backed_covariates(
                package.compile().unwrap(),
                &population.declarations,
            )
            .unwrap(),
            &population.declarations,
        )
        .unwrap();
        let joint: Vec<Vec<f64>> = {
            let model: serde_json::Value = serde_json::from_slice(BASELINE).unwrap();
            serde_json::from_value(
                model["scientific_model"]["random_effects"][0]["covariance"].clone(),
            )
            .unwrap()
        };
        let mut request = request(FremPredictionMode::Prospective, Some(0.25));
        request.times.clear();
        request.replicates = 1;
        let report = predict(
            &plan,
            "hash",
            &population,
            None,
            &request,
            &RuntimePolicy::default(),
        )
        .unwrap();
        // WT is log with reference 70 and mean 0.02; AGE identity with reference 40, mean 2.
        let coordinate = |name: &str, value: f64| match name {
            "WT" => (0, mantra_types::math::ln(value / 70.0) - 0.02),
            _ => (1, value - 40.0 - 2.0),
        };
        let mut checked = 0;
        for subject in &report.subjects {
            assert_eq!(subject.status, Status::Ok, "{:?}", subject.error);
            assert_eq!(subject.records_read, 0);
            let mut observed: Vec<(usize, f64)> = document
                .records
                .iter()
                .filter(|r| r.subject.0 == subject.subject)
                .filter_map(|r| match &r.event {
                    EventKind::CovariateValue {
                        covariate,
                        value: Some(mantra_data::SeriesValue::Number(value)),
                        ..
                    } => Some(coordinate(covariate, *value)),
                    _ => None,
                })
                .collect();
            observed.sort_by_key(|(k, _)| *k);
            let indices: Vec<usize> = observed.iter().map(|(k, _)| *k).collect();
            let (b, v) =
                mantra_reference::frem::reference_frem_conditional_moments(&joint, 3, &indices);
            for r in 0..3 {
                let mean: f64 = (0..indices.len()).map(|j| b[r][j] * observed[j].1).sum();
                assert!(
                    (subject.mode[r] - mean).abs() < 1e-8,
                    "{} mode {r}: {} {mean}",
                    subject.subject,
                    subject.mode[r]
                );
                for (c, expected) in v[r].iter().enumerate() {
                    assert!(
                        (subject.posterior_covariance[r][c] - expected).abs() < 1e-10,
                        "{} covariance {r}{c}",
                        subject.subject
                    );
                }
            }
            checked += 1;
        }
        assert!(checked > 0);
    }

    #[test]
    fn a_request_is_refused_where_it_does_not_say_what_it_conditions_on() {
        let document = document();
        let population = population_from(&document);
        let plan = plan(&population);
        let refuse = |request: FremPredictionRequest, message: &str| {
            let error = predict(
                &plan,
                "hash",
                &population,
                None,
                &request,
                &RuntimePolicy::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(message), "{error}");
        };
        refuse(
            request(FremPredictionMode::Prospective, None),
            "needs a cutoff",
        );
        refuse(
            request(FremPredictionMode::Retrospective, Some(1.0)),
            "takes no cutoff",
        );
        let mut unknown = request(FremPredictionMode::Retrospective, None);
        unknown.subjects = vec!["nobody".into()];
        refuse(unknown, "subject nobody is not in the events");
        let mut none = request(FremPredictionMode::Retrospective, None);
        none.replicates = 0;
        refuse(none, "at least one replicate");
    }

    /// Issue #303: a clock anchored on a marker reads its occurrences, so a prospective
    /// prediction refuses one after its cutoff by name. One before the cutoff, or a
    /// retrospective prediction, is not refused.
    #[test]
    fn a_prospective_prediction_refuses_a_clock_marker_after_its_cutoff() {
        let mut model: serde_json::Value = serde_json::from_slice(MODEL).unwrap();
        let onset = serde_json::json!({"op": "time_since",
            "anchor": {"kind": "marker", "series": "ONSET"},
            "select": "last", "side": "after", "unit": {"symbol": "h"}});
        model["scientific_model"]["components"][0]["derivatives"][1] = serde_json::json!({
            "op": "select", "cmp": "ge",
            "lhs": {"op": "has_time_anchor", "clock": onset},
            "rhs": {"op": "constant", "value": 1.0},
            "then": {"op": "constant", "value": 0.0},
            "otherwise": {"op": "constant", "value": 0.0}});
        let package = mantra_model::load_model_package(&serde_json::to_vec(&model).unwrap())
            .unwrap()
            .package;
        let at = |time: f64| {
            let mut events: serde_json::Value = serde_json::from_slice(EVENTS).unwrap();
            events["series"] = serde_json::json!([{"id": "ONSET", "value": {"type": "marker"},
                "missingness": {"policy": "forbidden"}}]);
            events["records"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                "subject": "s1", "time": time, "source_row": 100,
                "kind": "series_event", "series": "ONSET"}));
            let document = load_event_document(&serde_json::to_vec(&events).unwrap())
                .unwrap()
                .document;
            let population = population_from(&document);
            let plan = mantra_engine::frem::bind_frem_declarations(
                mantra_engine::covariates::bind_series_backed_covariates(
                    package.compile().unwrap(),
                    &population.declarations,
                )
                .unwrap(),
                &population.declarations,
            )
            .unwrap();
            (population, plan)
        };
        let prospective = request(FremPredictionMode::Prospective, Some(4.0));
        let (population, plan) = at(6.3);
        let subject = &population.subjects[0];
        let message = match conditioned(subject, &plan, &prospective) {
            Ok(_) => panic!("a marker after the cutoff was read"),
            Err(error) => error.to_string(),
        };
        assert!(
            message
                .contains("subject s1 at cutoff 4 would read the marker `ONSET` at event time 6.3"),
            "{message}"
        );
        let retrospective = request(FremPredictionMode::Retrospective, None);
        assert!(conditioned(subject, &plan, &retrospective).is_ok());
        let (population, plan) = at(3.7);
        assert!(conditioned(&population.subjects[0], &plan, &prospective).is_ok());
    }
}
