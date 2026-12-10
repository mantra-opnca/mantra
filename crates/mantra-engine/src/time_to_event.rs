//! Trajectory-driven time-to-event endpoints (issue #387).
//!
//! A `time_to_event` endpoint's prediction is its hazard `h(t)`, and compilation adds the
//! cumulative hazard `H(t) = ∫ h` as a state of the `generic_ode` component
//! (`mantra_model::CompiledTimeToEvent`). A subject has one such record per endpoint, placed at its
//! event time (an observation whose value is that time) or at its censoring time (right-censored,
//! its `uloq` that time), and it is scored there by the state-reading `custom` likelihood the
//! endpoint compiles to: `H - ln h` for an event, `H` for a censoring. Nothing here differentiates.
//!
//! Simulation draws the event time before the subject is predicted: `U` on the subject's keyed
//! stream `time_to_event/<endpoint>`, then one value-only solve to the end of follow-up whose
//! watcher finds the first instant `H(t) = -ln U` on the integrator's dense output (Illinois
//! regula falsi between the step's ends, `H` nondecreasing). The record is moved there as an event,
//! or to the end of follow-up as a right-censored record when `H` stays below the target. The
//! subject is then predicted and its other records drawn as any other, so the hazard and the
//! cumulative hazard at the placed record are the ordinary solve's.

use crate::rng::KeyedRng;
use crate::simulate::SimulationConfig;
use mantra_data::{EventKind, EventRecord, SubjectEvents};
use mantra_model::{CompiledTimeToEvent, ExecutableModelPlan};
use mantra_types::{CensoringDirection, MantraError, Result};

/// Whether `plan` has a `time_to_event` endpoint.
pub(crate) fn has_time_to_event(plan: &ExecutableModelPlan) -> bool {
    plan.endpoints
        .iter()
        .any(|endpoint| endpoint.time_to_event.is_some())
}

/// Refuses a `time_to_event` plan on a simulator that does not place event times: `what` names it.
pub(crate) fn refuse(plan: &ExecutableModelPlan, what: &str) -> Result<()> {
    if has_time_to_event(plan) {
        return Err(MantraError::Unsupported(format!(
            "{what}: a time_to_event endpoint's event times are drawn on single-level plans only \
             (issue #387)"
        )));
    }
    Ok(())
}

/// Two record times that name one instant: the same number, or the same to rounding.
fn same_time(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

/// Whether `record` is an observation or censored record of endpoint `index`.
fn is_scored_record_of(plan: &ExecutableModelPlan, record: &EventRecord, index: usize) -> bool {
    matches!(
        record.event,
        EventKind::Observation { .. } | EventKind::CensoredObservation { .. }
    ) && plan
        .endpoint_index(record.endpoint.as_ref())
        .is_ok_and(|endpoint| endpoint == index)
}

/// Refuses a subject a `time_to_event` endpoint cannot score: two event or censored records of one
/// endpoint (repeated events, which `H` from the state start does not express), and a reset, which
/// would clear the cumulative hazard. A no-op for every other plan.
pub(crate) fn check_subject(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<()> {
    if !has_time_to_event(plan) {
        return Ok(());
    }
    if let Some(reset) = subject
        .events
        .iter()
        .find(|record| matches!(record.event, EventKind::Reset { .. }))
    {
        return Err(MantraError::Unsupported(format!(
            "subject {} source row {}: a reset clears the cumulative hazard a time_to_event \
             endpoint integrates from the state start (issue #387)",
            subject.subject.0, reset.source_row
        )));
    }
    for (index, endpoint) in plan.endpoints.iter().enumerate() {
        if endpoint.time_to_event.is_none() {
            continue;
        }
        let mut rows = subject
            .events
            .iter()
            .filter(|record| is_scored_record_of(plan, record, index))
            .map(|record| record.source_row);
        if let (Some(first), Some(second)) = (rows.next(), rows.next()) {
            return Err(MantraError::Unsupported(format!(
                "subject {} has two time_to_event records of endpoint {} (source rows {first} and \
                 {second}): one event or censoring per subject; repeated events are not expressed \
                 (issue #387)",
                subject.subject.0, endpoint.id.0
            )));
        }
    }
    Ok(())
}

/// Refuses a record a `time_to_event` endpoint cannot score: an event whose value is not its own
/// time, and any censoring but a right censoring at the record's own time.
pub(crate) fn check_record(prediction: &crate::Prediction) -> Result<()> {
    let at = |what: String| {
        Err(MantraError::Unsupported(format!(
            "subject {} source row {}: {what} (a time_to_event record sits at its event or \
             censoring time, issue #387)",
            prediction.subject.0, prediction.source_row
        )))
    };
    match prediction.record_state {
        crate::PredictionRecordState::Observed => match prediction.observation {
            Some(value) if same_time(value, prediction.time) => Ok(()),
            Some(value) => at(format!(
                "an event's value {value} is not its time {}",
                prediction.time
            )),
            None => at("an event record has no value".into()),
        },
        crate::PredictionRecordState::Censored => {
            match (prediction.censoring().direction(), prediction.uloq) {
                (Some(CensoringDirection::Right), Some(uloq))
                    if same_time(uloq, prediction.time) =>
                {
                    Ok(())
                }
                (Some(CensoringDirection::Right), _) => at(format!(
                    "a right censoring's limit is not its time {}",
                    prediction.time
                )),
                (direction, _) => at(format!(
                    "a {}-censored record has no time-to-event treatment; only a right \
                     censoring does",
                    direction.map_or("left", CensoringDirection::as_str)
                )),
            }
        }
        crate::PredictionRecordState::Aggregate => {
            at("an aggregate record is no event time".into())
        }
        crate::PredictionRecordState::Missing | crate::PredictionRecordState::Excluded => Ok(()),
    }
}

/// Where the subject's follow-up ends for the template `record` of a `time_to_event` endpoint: a
/// right-censored record's own time, otherwise the subject's value of the declared covariate.
fn end_of_follow_up(
    compiled: &CompiledTimeToEvent,
    endpoint: &str,
    subject: &SubjectEvents,
    record: &EventRecord,
) -> Result<f64> {
    if let EventKind::CensoredObservation { .. } = record.event {
        return Ok(record.time);
    }
    let Some(covariate) = &compiled.end_of_follow_up else {
        return Err(MantraError::Unsupported(format!(
            "subject {} source row {}: an event record of time_to_event endpoint {endpoint} gives \
             no end of follow-up to censor a simulated event time at; declare the likelihood's \
             `end_of_follow_up` covariate (issue #387)",
            subject.subject.0, record.source_row
        )));
    };
    let values = crate::covariates::resolve_subject_covariates(subject);
    let value = values.get(covariate).copied().ok_or_else(|| {
        MantraError::Validation(format!(
            "subject {} has no value of covariate {}, the end of follow-up of time_to_event \
             endpoint {endpoint} (issue #387)",
            subject.subject.0, covariate.0
        ))
    })?;
    if !(value.is_finite() && value > subject.state_start()) {
        return Err(MantraError::Validation(format!(
            "subject {}: end of follow-up {value} (covariate {}) is not after the state start {}",
            subject.subject.0,
            covariate.0,
            subject.state_start()
        )));
    }
    Ok(value)
}

/// Finds the first instant the cumulative hazard reaches `target`, at or before `horizon`, on a
/// value-only solve's dense output, and stops the solve there.
struct Crossing {
    index: usize,
    target: f64,
    horizon: f64,
    found: Option<f64>,
    negative: Option<f64>,
}

impl Crossing {
    const STOP: &'static str = "the event time was located (issue #387)";
}

impl crate::model_events_detect::DenseStep for Crossing {
    fn begin(&mut self, _time: f64, _state: &[f64]) {}

    fn step(
        &mut self,
        start: f64,
        end: f64,
        at: &mut dyn FnMut(f64) -> Result<Vec<f64>>,
    ) -> Result<()> {
        if self.found.is_some() || start >= self.horizon {
            return Ok(());
        }
        let end = end.min(self.horizon);
        let index = self.index;
        let mut excess = |t: f64| -> Result<f64> { Ok(at(t)?[index]) };
        let h_start = excess(start)?;
        let h_end = excess(end)?;
        // `H` integrates a hazard: it never falls. A fall beyond the solve's rounding is a
        // negative hazard, which is no hazard at all.
        if h_end < h_start - 1e-9 * h_start.abs().max(1.0) {
            self.negative = Some(start);
            return Err(MantraError::Numerical(Self::STOP.into()));
        }
        if h_end < self.target {
            return Ok(());
        }
        let target = self.target;
        let mut f = |t: f64| -> Result<f64> { Ok(excess(t)? - target) };
        let time = if h_start >= target {
            start
        } else {
            crate::model_events_detect::illinois(
                &mut f,
                start,
                h_start - target,
                end,
                h_end - target,
            )?
        };
        self.found = Some(time);
        Err(MantraError::Numerical(Self::STOP.into()))
    }
}

/// The subject with each `time_to_event` record placed at a drawn event time, or at the end of
/// follow-up as a right-censored record (see the module documentation); `None` for a plan with no
/// such endpoint or a simulation without residual noise, which draws no event.
pub(crate) fn place_event_times(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    eta: &[f64],
) -> Result<Option<SubjectEvents>> {
    if !has_time_to_event(plan) || !config.with_residual_noise {
        return Ok(None);
    }
    check_subject(plan, subject)?;
    let bound;
    let model = match crate::covariates::bind_subject_covariates(plan, subject)? {
        Some(plan) => {
            bound = plan;
            &bound
        }
        None => plan,
    };
    let solver = mantra_model::GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        ..config.generic_ode_solver
    };
    let (fixed, random) = crate::ode::seed_fixed_and_random(model, eta);
    let mut placed = subject.clone();
    for (index, endpoint) in plan.endpoints.iter().enumerate() {
        let Some(compiled) = &endpoint.time_to_event else {
            continue;
        };
        let Some(position) = placed
            .events
            .iter()
            .position(|record| is_scored_record_of(plan, record, index))
        else {
            continue;
        };
        let template = placed.events[position].clone();
        let horizon = end_of_follow_up(compiled, &endpoint.id.0, subject, &template)?;
        let mut rng = KeyedRng::new(
            config.seed,
            config.run_id.as_deref(),
            replicate,
            &subject.subject.0,
            &format!("time_to_event/{}", endpoint.id.0),
        );
        let u = rng.sample_uniform().clamp(1e-300, 1.0 - 1e-16);
        // The solve reaches the end of follow-up: the template record is held there.
        let mut solving = placed.clone();
        solving.events[position].time = horizon;
        solving.events[position].event = EventKind::MissingObservation;
        sort_by_time(&mut solving);
        let mut watch = Crossing {
            index: compiled.cumulative_index,
            target: -mantra_types::math::ln(u),
            horizon,
            found: None,
            negative: None,
        };
        let solved = crate::ode::simulate_subject_ode_forward_integrating_watched(
            model, &solving, &fixed, &random, solver, &mut watch,
        );
        if let Some(start) = watch.negative {
            return Err(MantraError::Numerical(format!(
                "subject {}: the hazard of time_to_event endpoint {} is negative after time {start}, \
                 so its cumulative hazard falls (issue #387)",
                subject.subject.0, endpoint.id.0
            )));
        }
        match (watch.found, solved) {
            (Some(_), _) | (None, Ok(_)) => {}
            (None, Err(error)) => return Err(error),
        }
        let record = &mut placed.events[position];
        match watch.found {
            Some(time) => {
                record.time = time;
                record.event = EventKind::Observation { value: time };
            }
            None => {
                record.time = horizon;
                record.event = EventKind::CensoredObservation {
                    direction: CensoringDirection::Right,
                    lloq: None,
                    uloq: Some(horizon),
                };
            }
        }
        record.nominal_time = None;
        sort_by_time(&mut placed);
    }
    Ok(Some(placed))
}

/// Puts a subject's records back in time order after a record moved (a stable sort: records at
/// one time keep their order).
fn sort_by_time(subject: &mut SubjectEvents) {
    subject.events.sort_by(|a, b| a.time.total_cmp(&b.time));
}
