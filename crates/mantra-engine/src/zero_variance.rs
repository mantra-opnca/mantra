//! Records whose residual variance is zero (issue #312).
//!
//! A proportional or power error at a zero prediction (a sample before the first dose, or inside
//! an absorption lag) says the record cannot vary: its likelihood is a point mass, and there is no
//! Gaussian density to score it with. Every consumer refuses such a record by name, through the
//! one predicate [`ResidualError::scorable_variance`]; none reads a floored variance. The refusal
//! names the subject, the source rows and the remedies. The declared way to leave such records out
//! of an analysis is [`exclude_zero_variance_records`] (`--exclude-zero-variance-records`), which
//! decides the set once, at the analysis's starting point, and turns each into an `excluded`
//! record with a named reason.

use std::borrow::Cow;

use mantra_data::{EventKind, SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, ResidualError};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    GenericOdeSolverPolicy, Prediction, PredictionRecordState, SubjectErrorKind, SubjectFailure,
};
use mantra_model::RuntimePolicy;

/// The code every zero-variance refusal's message starts with; the subject-failure classifier
/// reads it to file the failure as [`crate::SubjectErrorKind::ZeroResidualVariance`].
pub const ZERO_RESIDUAL_VARIANCE: &str = "zero_residual_variance";

/// The reason an excluded record carries when the declared exclusion removed it.
pub const ZERO_RESIDUAL_VARIANCE_EXCLUSION_REASON: &str = "zero_residual_variance";

const REMEDIES: &str = "use a combined (additive plus proportional) error model, declare the \
records censored if they are below a limit of quantification, or exclude them explicitly \
(`--exclude-zero-variance-records`, which excludes the records whose variance is zero at the \
analysis's starting point)";

/// Whether `residual` has a per-record variance a Gaussian likelihood scores with, and so whether
/// [`require_positive_variance`] applies to it. A log-normal record is tested on its prediction's
/// sign by its own callers; a custom likelihood scores its own expression.
fn has_gaussian_variance(residual: &ResidualError) -> bool {
    matches!(
        residual,
        ResidualError::Additive { .. }
            | ResidualError::Proportional { .. }
            | ResidualError::Combined { .. }
            | ResidualError::Power { .. }
            | ResidualError::CombinedSd { .. }
    )
}

fn kind_name(residual: &ResidualError) -> &'static str {
    match residual {
        ResidualError::Additive { .. } => "additive_normal",
        ResidualError::Proportional { .. } => "proportional_normal",
        ResidualError::Combined { .. } => "combined_normal",
        ResidualError::Power { .. } => "power_normal",
        ResidualError::CombinedSd { .. } => "combined_sd_normal",
        ResidualError::LogNormal { .. } => "log_normal",
        ResidualError::Custom(_) => "custom",
    }
}

/// Whether `prediction` is a record a likelihood scores (observed, censored or aggregate).
fn is_scored(prediction: &Prediction) -> bool {
    matches!(
        prediction.record_state,
        PredictionRecordState::Observed
            | PredictionRecordState::Censored
            | PredictionRecordState::Aggregate
    )
}

/// One record whose residual variance is zero where it was evaluated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ZeroVarianceRecord {
    pub subject: String,
    pub source_row: usize,
    /// Index into the plan's endpoints; omitted for the first.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub endpoint: usize,
    pub time: f64,
    pub prediction: f64,
    /// The residual variance there (zero, below the floor, or not finite), as a string so a
    /// non-finite value serializes.
    pub variance: String,
    /// The residual kind of the record's endpoint.
    pub residual: String,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn record_of(prediction: &Prediction, residual: &ResidualError) -> ZeroVarianceRecord {
    ZeroVarianceRecord {
        subject: prediction.subject.0.clone(),
        source_row: prediction.source_row,
        endpoint: prediction.endpoint,
        time: prediction.time,
        prediction: prediction.prediction,
        variance: format!(
            "{}",
            residual.variance(prediction.prediction, prediction.lag)
        ),
        residual: kind_name(residual).to_string(),
    }
}

/// The refusal for `records` (all of one subject's that were found), naming the subject, every
/// source row, the residual kind and the remedies.
pub fn zero_variance_refusal(records: &[ZeroVarianceRecord]) -> MantraError {
    let subject = records.first().map_or("?", |r| r.subject.as_str());
    let rows = records
        .iter()
        .map(|r| {
            format!(
                "row {} (time {}, prediction {}, {} variance {})",
                r.source_row, r.time, r.prediction, r.residual, r.variance
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    // An overflowed variance has no density either, and is not zero.
    let what = if records.iter().all(|r| r.variance == "inf") {
        "not finite"
    } else {
        "zero"
    };
    MantraError::Numerical(format!(
        "{ZERO_RESIDUAL_VARIANCE}: subject {subject} has {} record(s) whose residual variance is \
{what}, so they have no likelihood to score: {rows}. To analyse these data, {REMEDIES} (issue #312)",
        records.len()
    ))
}

/// Refuses a scored record whose residual variance is zero, by name. Called from
/// `require_scorable_record`, the gate every per-record scoring path passes.
pub(crate) fn require_positive_variance(
    prediction: &Prediction,
    residual: &ResidualError,
) -> Result<()> {
    if !is_scored(prediction) || !has_gaussian_variance(residual) {
        return Ok(());
    }
    if residual
        .scorable_variance(prediction.prediction, prediction.lag)
        .is_some()
    {
        return Ok(());
    }
    Err(zero_variance_refusal(&[record_of(prediction, residual)]))
}

/// `variance` if a record can be scored with it, or the refusal. The per-record scoring primitives
/// own check, behind [`require_positive_variance`]: a record reaches them through that gate, so
/// this is reached only by a direct caller, and refuses rather than floor.
pub(crate) fn positive_variance(variance: f64, context: &str) -> Result<f64> {
    // Only a variance that is not positive is refused here; a NaN comes from a failed prediction,
    // which the scoring paths report as such.
    if variance > 0.0 || variance.is_nan() {
        Ok(variance)
    } else {
        Err(MantraError::Numerical(format!(
            "{ZERO_RESIDUAL_VARIANCE}: {context} was asked to score a record whose residual \
variance is {variance}, which has no likelihood (issue #312)"
        )))
    }
}

/// Every scored record of `predictions` whose variance under its endpoint's residual (`residual_of`
/// resolves it, so a residual-effect binding is honoured) is zero.
pub fn zero_variance_records<'r>(
    predictions: &[Prediction],
    mut residual_of: impl FnMut(&Prediction) -> Result<Cow<'r, ResidualError>>,
) -> Result<Vec<ZeroVarianceRecord>> {
    let mut found = Vec::new();
    for prediction in predictions {
        if !is_scored(prediction) {
            continue;
        }
        let residual = residual_of(prediction)?;
        if has_gaussian_variance(&residual)
            && residual
                .scorable_variance(prediction.prediction, prediction.lag)
                .is_none()
        {
            found.push(record_of(prediction, &residual));
        }
    }
    Ok(found)
}

/// Refuses `predictions` by name if any scored record's variance is zero, listing every such row.
/// The subject-level sibling of [`require_positive_variance`], for the value paths that hold the
/// whole subject.
pub(crate) fn require_positive_variances<'r>(
    predictions: &[Prediction],
    residual_of: impl FnMut(&Prediction) -> Result<Cow<'r, ResidualError>>,
) -> Result<()> {
    let found = zero_variance_records(predictions, residual_of)?;
    if found.is_empty() {
        Ok(())
    } else {
        Err(zero_variance_refusal(&found))
    }
}

/// What the declared exclusion did: the point it decided the set at and the records it excluded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ZeroVarianceExclusion {
    /// Where the set was decided: the population parameters given (the analysis's starting
    /// point) with every random effect at zero.
    pub decided_at: String,
    /// The excluded records, in subject and source-row order. Each is now an `excluded` record
    /// with the reason `zero_residual_variance`.
    pub excluded: Vec<ZeroVarianceRecord>,
    /// The analysed population's records by state after the exclusion: `observed`, `censored`,
    /// `aggregate`, `missing` and `excluded` (which counts records excluded in the data as well
    /// as these), each kept distinct.
    pub record_states: std::collections::BTreeMap<String, usize>,
}

/// The population's observation-like records by state, each kept distinct.
fn record_states(population: &SegmentedPopulation) -> std::collections::BTreeMap<String, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for state in ["observed", "censored", "aggregate", "missing", "excluded"] {
        counts.insert(state.to_string(), 0);
    }
    for event in population.subjects.iter().flat_map(|s| &s.events) {
        if let Some(count) = counts.get_mut(mantra_data::event_state(&event.event)) {
            *count += 1;
        }
    }
    counts
}

/// The declared exclusion (issue #312, `--exclude-zero-variance-records`): predicts every subject
/// at `plan`'s population parameters with every random effect at zero, and turns each observed
/// record whose residual variance is zero there into an `excluded` record with the reason
/// `zero_residual_variance`. The set is decided once, here, and does not move with the
/// parameters: a record that reaches zero variance later in the analysis is still refused by
/// name. A censored or aggregate record at zero variance is not an observed value to exclude, and
/// is refused.
pub fn exclude_zero_variance_records(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    solver: GenericOdeSolverPolicy,
) -> Result<(SegmentedPopulation, ZeroVarianceExclusion)> {
    let eta = vec![0.0; plan.eta_dimension()];
    let group = vec![0.0; plan.group_dimension()];
    let mut excluded = Vec::new();
    let mut subjects: Vec<SubjectEvents> = Vec::with_capacity(population.subjects.len());
    for subject in &population.subjects {
        let predictions = predictions_at_zero_effects(plan, subject, &eta, &group, solver)?;
        let found = zero_variance_records(&predictions, |p| {
            plan.resolved_endpoint_residual(p.endpoint, &eta, &group)
        })?;
        let refused: Vec<_> = found
            .iter()
            .filter(|record| {
                predictions.iter().any(|p| {
                    p.source_row == record.source_row
                        && p.endpoint == record.endpoint
                        && p.record_state != PredictionRecordState::Observed
                })
            })
            .cloned()
            .collect();
        if !refused.is_empty() {
            return Err(MantraError::Unsupported(format!(
                "{}; the declared exclusion removes observed records only, and these are \
censored or aggregate",
                zero_variance_refusal(&refused)
            )));
        }
        subjects.push(exclude_records(subject, &found, plan)?);
        excluded.extend(found);
    }
    let mut population = population.clone();
    population.subjects = subjects;
    let record_states = record_states(&population);
    Ok((
        population,
        ZeroVarianceExclusion {
            decided_at: "the analysis's starting population parameters, every random effect at \
zero"
                .to_string(),
            excluded,
            record_states,
        },
    ))
}

/// One subject's predictions with every random effect at zero, at every level the plan declares:
/// subject, occasion and period (through the subject's schedules) and group.
fn predictions_at_zero_effects(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    group: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<Vec<Prediction>> {
    if plan.occasion_block.is_some() {
        let (schedule, period) =
            crate::occasions::build_subject_schedules_with_period(plan, subject)?;
        let r = plan
            .occasion_block
            .as_ref()
            .map_or(0, |block| block.kappa_ids.len());
        let s = plan
            .period_block
            .as_ref()
            .map_or(0, |block| block.kappa_ids.len());
        let m = period.as_ref().map_or(0, |p| p.group_count());
        let latent = vec![0.0; eta.len() + r * schedule.group_count() + s * m];
        return crate::occasion_execution::simulate_subject_occasion_aware_with_period_and_group(
            plan,
            subject,
            &schedule,
            period.as_ref(),
            &latent,
            group,
            solver,
        );
    }
    if !plan.group_chain.is_empty() {
        return crate::simulate_subject_with_group(plan, subject, eta, group, solver);
    }
    crate::simulate_subject_predictions(plan, subject, eta, solver)
}

/// `subject` with each of `records` turned into an `excluded` record with the reason
/// `zero_residual_variance`. A record that is not an observation of the subject is an error.
fn exclude_records(
    subject: &SubjectEvents,
    records: &[ZeroVarianceRecord],
    plan: &ExecutableModelPlan,
) -> Result<SubjectEvents> {
    let mut subject = subject.clone();
    for record in records {
        let event = subject
            .events
            .iter_mut()
            .find(|event| crate::is_record_at(plan, event, record.source_row, record.endpoint))
            .ok_or_else(|| {
                MantraError::Validation(format!(
                    "{ZERO_RESIDUAL_VARIANCE}: subject {} has no record at source row {} to \
exclude",
                    record.subject, record.source_row
                ))
            })?;
        let EventKind::Observation { value } = event.event else {
            return Err(MantraError::Validation(format!(
                "{ZERO_RESIDUAL_VARIANCE}: subject {} source row {} is not an observation, so it \
cannot be excluded as one",
                record.subject, record.source_row
            )));
        };
        event.event = EventKind::ExcludedObservation {
            value: Some(value),
            reason: ZERO_RESIDUAL_VARIANCE_EXCLUSION_REASON.to_string(),
        };
    }
    Ok(subject)
}

/// Applies a recorded exclusion (issue #312) to `population`, record by record, as a reader of a
/// result applies the set that result was computed on. A record the exclusion names that is not
/// an observation of `population` is an error: the data are not the ones the set was decided on.
pub fn apply_recorded_exclusion(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    exclusion: &ZeroVarianceExclusion,
) -> Result<SegmentedPopulation> {
    let mut population = population.clone();
    for subject in &mut population.subjects {
        let records: Vec<ZeroVarianceRecord> = exclusion
            .excluded
            .iter()
            .filter(|record| record.subject == subject.subject.0)
            .cloned()
            .collect();
        if !records.is_empty() {
            *subject = exclude_records(subject, &records, plan)?;
        }
    }
    let named = exclusion
        .excluded
        .iter()
        .filter(|record| {
            !population
                .subjects
                .iter()
                .any(|s| s.subject.0 == record.subject)
        })
        .count();
    if named > 0 {
        return Err(MantraError::Validation(format!(
            "{ZERO_RESIDUAL_VARIANCE}: the recorded exclusion names {named} record(s) of subjects \
these data do not have"
        )));
    }
    Ok(population)
}

/// How far from its prediction, in the record's own standard deviations, an observation must lie
/// for a zero-variance refusal to be read as a density of zero (issue #304, gate GB). There the
/// record's log density is below `-(5e15 - 400)`, whatever the standard deviation.
pub const ZERO_DENSITY_RESIDUAL: f64 = 1e8;

/// The record's residual standard deviation, formed without squaring, so that it is positive
/// where only the square underflowed to zero. Only the Gaussian kinds have one.
fn standard_deviation(residual: &ResidualError, prediction: f64) -> Option<f64> {
    let sd = match residual {
        ResidualError::Additive { sigma_add } => sigma_add.abs(),
        ResidualError::Proportional { sigma_prop } => (sigma_prop * prediction).abs(),
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => mantra_types::math::hypot(*sigma_add, sigma_prop * prediction),
        ResidualError::Power { sigma_prop, power } => {
            (sigma_prop * mantra_types::math::powf(prediction.abs(), *power)).abs()
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => (sigma_add + sigma_prop * prediction.abs()).abs(),
        _ => return None,
    };
    sd.is_finite().then_some(sd)
}

/// Whether `error`, met evaluating `subject`'s observation term at `eta`, is a density of zero
/// rather than a failure (issue #304, gate GB; the posterior samplers' rule, never the refusal's
/// elsewhere). It is where the error is a zero-variance refusal and every record refused is an
/// observed value at a finite prediction, at least [`ZERO_DENSITY_RESIDUAL`] of its own standard
/// deviations from it (any distance where the standard deviation is zero). Such a record's model is
/// a point mass at its prediction, or a Gaussian narrower than it, that the observation lies
/// outside: its density at `eta` is zero to every digit. That covers a proportional or power error
/// far in the tail, where a prediction near `1e-200` squares the standard deviation to zero or the
/// prediction itself rounds to zero, and a sample at a zero prediction (before the first dose,
/// inside a lag) at the parameters where it falls there. A sampler's chain still cannot start where
/// a density is zero. A refusal of a censored or aggregate record, or of an observation within that
/// distance of its prediction (an observation of 0 at a zero prediction), stays a failure. Run only
/// on the failure path.
pub fn is_zero_density(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
    error: &MantraError,
) -> bool {
    if !error.to_string().contains(ZERO_RESIDUAL_VARIANCE) {
        return false;
    }
    if let Some(form) = crate::subject_unit::of(plan) {
        return crate::subject_unit::is_zero_density(form, plan, subject, eta, solver);
    }
    let Ok(predictions) = crate::simulate_subject_predictions(plan, subject, eta, solver) else {
        return false;
    };
    let mut found = false;
    for prediction in predictions.iter().filter(|p| is_scored(p)) {
        let Ok(residual) = plan.resolved_endpoint_residual(prediction.endpoint, eta, &[]) else {
            return false;
        };
        if !has_gaussian_variance(&residual)
            || residual
                .scorable_variance(prediction.prediction, prediction.lag)
                .is_some()
        {
            continue;
        }
        found = true;
        let mu = prediction.prediction;
        let zero_density = prediction.record_state == PredictionRecordState::Observed
            && mu.is_finite()
            && match (prediction.observation, standard_deviation(&residual, mu)) {
                (Some(y), Some(sd)) => y.is_finite() && (y - mu).abs() > ZERO_DENSITY_RESIDUAL * sd,
                _ => false,
            };
        if !zero_density {
            return false;
        }
    }
    found
}

/// [`crate::observation_nll_at_eta`], with a density of zero ([`is_zero_density`]) returned as an
/// infinite negative log density instead of the refusal. The posterior samplers' evaluation
/// (issue #304, gate GB).
pub fn observation_nll_at_eta_or_zero_density(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
) -> Result<f64> {
    let found = crate::observation_nll_at_eta(plan, subject, eta, solver);
    or_zero_density(plan, subject, eta, solver, found)
}

/// `found`, the observation term of `subject` at `eta`, with a zero density read as the infinite
/// term it is.
pub(crate) fn or_zero_density(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    solver: GenericOdeSolverPolicy,
    found: Result<f64>,
) -> Result<f64> {
    match found {
        Err(error) if is_zero_density(plan, subject, eta, solver, &error) => Ok(f64::INFINITY),
        other => other,
    }
}

/// A subject's zero-variance failure, restated to name every record of the subject whose
/// variance is zero where the search stopped (its partial state, else its seed, else the prior
/// mean), not only the first record a scoring loop met. Any other failure is returned as it is.
/// Run only on the failure path, so an evaluation that succeeds pays nothing for it.
pub(crate) fn name_every_row(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    policy: &RuntimePolicy,
    seed: Option<&[f64]>,
    mut failure: SubjectFailure,
) -> SubjectFailure {
    if failure.error_kind != SubjectErrorKind::ZeroResidualVariance {
        return failure;
    }
    let eta: Vec<f64> = failure
        .partial_state
        .as_ref()
        .map(|state| state.eta.clone())
        .filter(|eta| eta.len() == plan.eta_dimension())
        .or_else(|| seed.map(<[f64]>::to_vec))
        .unwrap_or_else(|| vec![0.0; plan.eta_dimension()]);
    let Ok(predictions) =
        crate::simulate_subject_predictions(plan, subject, &eta, policy.generic_ode_solver)
    else {
        return failure;
    };
    if let Ok(found) = zero_variance_records(&predictions, |p| {
        plan.resolved_endpoint_residual(p.endpoint, &eta, &[])
    }) {
        if !found.is_empty() {
            failure.message = zero_variance_refusal(&found).to_string();
        }
    }
    failure
}
