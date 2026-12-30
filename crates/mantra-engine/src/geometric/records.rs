//! A `geometric_distance` endpoint's records (issue #501): the curve's knots as records of the
//! subject, the scoring of a subject's records against the curve they give, and their draws.
//!
//! The curve is predicted by the pass that predicts the records, so its knots are *missing*
//! observation records of the endpoint: every kernel and every derivative order predicts them as
//! it predicts any record, and no likelihood, residual or denominator reads one. They are added
//! where events meet a model ([`with_curve_knots`]) and carry source rows of their own
//! ([`is_knot`]), so no report lists them.

use std::borrow::Cow;
use std::collections::BTreeMap;

use mantra_data::{EventKind, EventRecord, SegmentedPopulation, SubjectEvents};
use mantra_model::geometric_distance::CompiledGeometricDistance;
use mantra_model::{
    CensoringLimits, CompiledCustomLikelihood, DualNumber, ExecutableModelPlan,
    ObservationLikelihood, RuntimePolicy, ScientificModel,
};
use mantra_types::{MantraError, Result, SemanticId};

use super::{
    knot_times, refuse_unresolved, CarriedCurve, Curve, GeometricScales, Law, LawPanels, KNOTS,
};
use crate::hidden_markov::{Entry, Obs, Visit, VisitRows};
use crate::{Prediction, PredictionRecordState};

/// The first source row of a knot: above any row a file has.
const FIRST_ROW: usize = usize::MAX / 4 + 1;

/// Whether `source_row` is a curve's knot and not a record of the data.
pub fn is_knot(source_row: usize) -> bool {
    source_row >= FIRST_ROW
}

/// The gradient a conditional-mode search of a `geometric_distance` plan stops at.
const MODE_TOLERANCE: f64 = 1e-8;

/// The gradient a subject's conditional-mode search stops at: the runtime policy's, and no more than
/// [`MODE_TOLERANCE`] under a distance law. The Laplace term's log-determinant moves with the mode by
/// the law's third derivatives, which are large where the nearest point runs fast along the curve: at
/// the policy's `1e-5` a population's objective was off by up to `4e-7`, and a line search ended
/// there with a gradient of `1e-3` to `1e-2`.
pub(crate) fn mode_tolerance(model: &ExecutableModelPlan, policy: &RuntimePolicy) -> f64 {
    let of_the_law = model.model.endpoints.iter().any(|e| {
        matches!(
            e.likelihood,
            ObservationLikelihood::GeometricDistance { .. }
        )
    });
    if of_the_law {
        policy.eta_tolerance.min(MODE_TOLERANCE)
    } else {
        policy.eta_tolerance
    }
}

/// An endpoint and the interval its curve is wanted on.
#[derive(Debug, Clone, Copy)]
pub struct KnotInterval<'a> {
    pub endpoint: &'a SemanticId,
    pub start: f64,
    pub end: f64,
}

/// [`with_knots_on`] of every `geometric_distance` endpoint of `model` on its declared interval;
/// the population itself where the model has none, or where the knots are already there.
pub fn with_curve_knots<'a>(
    model: &ScientificModel,
    population: &'a SegmentedPopulation,
) -> Result<Cow<'a, SegmentedPopulation>> {
    let laws: Vec<KnotInterval<'_>> = model
        .endpoints
        .iter()
        .filter_map(|endpoint| match &endpoint.likelihood {
            ObservationLikelihood::GeometricDistance { interval, .. } => Some(KnotInterval {
                endpoint: &endpoint.id,
                start: interval.start,
                end: interval.end,
            }),
            _ => None,
        })
        .collect();
    let present = || {
        population
            .subjects
            .iter()
            .any(|subject| subject.events.iter().any(|r| is_knot(r.source_row)))
    };
    if laws.is_empty() || present() {
        return Ok(Cow::Borrowed(population));
    }
    with_knots_on(population, model.endpoints.len() > 1, &laws).map(Cow::Owned)
}

/// `population` with the knots of each interval's curve, one set per subject with a scored record
/// of its endpoint (`several`: the model has other endpoints, so a record that names none is
/// refused elsewhere). A record or an event the law has no meaning beside is refused.
pub fn with_knots_on(
    population: &SegmentedPopulation,
    several: bool,
    laws: &[KnotInterval<'_>],
) -> Result<SegmentedPopulation> {
    let mut out = population.clone();
    let mut row = FIRST_ROW;
    for subject in &mut out.subjects {
        for &KnotInterval {
            endpoint: id,
            start,
            end,
        } in laws
        {
            let of_endpoint =
                |record: &EventRecord| record.endpoint.as_ref().map_or(!several, |e| e == id);
            if !check_subject(subject, id, start, end, &of_endpoint)? {
                continue;
            }
            for time in knot_times(start, end) {
                let at = subject.events.partition_point(|record| record.time <= time);
                subject.events.insert(
                    at,
                    EventRecord {
                        record_values: BTreeMap::new(),
                        nominal_time: None,
                        subject: subject.subject.clone(),
                        time,
                        order: None,
                        source_row: row,
                        endpoint: Some(id.clone()),
                        event: EventKind::MissingObservation,
                    },
                );
                row += 1;
            }
        }
    }
    out.total_records += row - FIRST_ROW;
    Ok(out)
}

/// Whether `subject` has a scored record of the endpoint, or why its events have no such law.
fn check_subject(
    subject: &SubjectEvents,
    endpoint: &SemanticId,
    start: f64,
    end: f64,
    of_endpoint: &dyn Fn(&EventRecord) -> bool,
) -> Result<bool> {
    let refuse = |row: usize, why: String| {
        Err(MantraError::Unsupported(format!(
            "endpoint {}, subject {}, source row {row}: {why} (geometric_distance, issue #501)",
            endpoint.0, subject.subject.0
        )))
    };
    let mut scored = false;
    let mut first_at_start = None;
    for record in subject.events.iter().filter(|record| of_endpoint(record)) {
        match &record.event {
            EventKind::Observation { .. } => {
                if !(start..=end).contains(&record.time) {
                    return refuse(
                        record.source_row,
                        format!(
                            "the record at {} is outside the curve's interval [{start}, {end}]",
                            record.time
                        ),
                    );
                }
                scored = true;
                if record.time == start {
                    first_at_start.get_or_insert(record.source_row);
                }
            }
            EventKind::CensoredObservation { .. } => {
                return refuse(
                    record.source_row,
                    "a censored record has no distance to the curve; the law of a value known \
only to lie beyond a limit is not built"
                        .into(),
                )
            }
            EventKind::AggregateObservation { .. } => {
                return refuse(
                    record.source_row,
                    "an aggregate record summarizes a sample and is no one point beside the curve"
                        .into(),
                )
            }
            _ => {}
        }
    }
    if !scored {
        return Ok(false);
    }
    if subject.state_start() > start {
        return refuse(
            subject.events.first().map_or(0, |record| record.source_row),
            format!(
                "the subject's state begins at {}, after the curve's interval starts at {start}",
                subject.state_start()
            ),
        );
    }
    let mut past_first = false;
    for record in &subject.events {
        past_first |= Some(record.source_row) == first_at_start;
        for (what, time) in changes(record) {
            if time > start && time <= end {
                return refuse(
                    record.source_row,
                    format!(
                        "{what} at {time} is inside the curve's interval ({start}, {end}], where \
the curve would not be one smooth function of time; declare an interval between the events"
                    ),
                );
            }
            if time == start && past_first {
                return refuse(
                    record.source_row,
                    format!(
                        "{what} at {time} follows a record at the same time; that record is on \
the curve before it, and the interval starts after it"
                    ),
                );
            }
        }
    }
    Ok(true)
}

/// The times a record changes the subject's law of motion, and what does.
fn changes(record: &EventRecord) -> Vec<(&'static str, f64)> {
    let time = record.time;
    match &record.event {
        EventKind::Dose {
            amount,
            rate,
            duration,
            lag,
            ..
        } => {
            let begins = time + lag.unwrap_or(0.0);
            let length = duration.or(match (amount, rate) {
                (Some(amount), Some(rate)) if *rate > 0.0 => Some(amount / rate),
                _ => None,
            });
            let mut out = vec![("a dose", begins)];
            out.extend(length.map(|length| ("the end of an infusion", begins + length)));
            out
        }
        EventKind::BolusDose { .. } | EventKind::ExtravascularDose { .. } => {
            vec![("a dose", time)]
        }
        EventKind::InfusionStart { .. } => vec![("the start of an infusion", time)],
        EventKind::InfusionStop { .. } => vec![("the end of an infusion", time)],
        EventKind::Reset { .. } => vec![("a reset", time)],
        EventKind::OccasionSwitch { .. } => vec![("an occasion's start", time)],
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::CovariateMeasurement { .. }
        | EventKind::StateStart { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::AnalysisProbe { .. }
        | EventKind::Observation { .. }
        | EventKind::CensoredObservation { .. }
        | EventKind::AggregateObservation { .. }
        | EventKind::MissingObservation
        | EventKind::ExcludedObservation { .. } => Vec::new(),
    }
}

/// The endpoint's one visit: the curve's knots in time order, then the scored records. Empty for a
/// subject with none, which scores zero.
pub(crate) fn visit(
    law: &CompiledGeometricDistance,
    label: &str,
    predictions: &[&Prediction],
) -> Result<Vec<VisitRows>> {
    let entry = |position: usize, value: Option<f64>| Entry {
        member: 0,
        position,
        obs: Obs {
            value,
            limits: CensoringLimits::NONE,
            time: predictions[position].time,
        },
    };
    let mut records = Vec::new();
    for (position, prediction) in predictions.iter().enumerate() {
        match prediction.record_state {
            PredictionRecordState::Missing | PredictionRecordState::Excluded => {}
            PredictionRecordState::Observed => records.push(entry(
                position,
                Some(prediction.observation.ok_or_else(|| {
                    MantraError::Validation(
                        "an observed record carries no observation value".into(),
                    )
                })?),
            )),
            PredictionRecordState::Censored | PredictionRecordState::Aggregate => {
                return Err(MantraError::Unsupported(format!(
                    "endpoint {label}, source row {}: geometric_distance scores a reported value \
of one observation, not a censored or an aggregate record (issue #501)",
                    prediction.source_row
                )))
            }
        }
    }
    if records.is_empty() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<Entry> = predictions
        .iter()
        .enumerate()
        .filter(|(_, prediction)| is_knot(prediction.source_row))
        .map(|(position, _)| entry(position, None))
        .collect();
    let times = knot_times(law.start, law.end);
    if entries.len() != KNOTS || entries.iter().zip(&times).any(|(e, t)| e.obs.time != *t) {
        return Err(MantraError::Validation(format!(
            "endpoint {label}: geometric_distance reads the predicted curve, and the events carry \
{} of its {KNOTS} knots; add them with `geometric::with_curve_knots` before the evaluation (issue \
#501)",
            entries.len()
        )));
    }
    entries.extend(records);
    Ok(vec![VisitRows {
        time: law.start,
        entries,
    }])
}

/// The curve through a visit's knots, refused where they do not resolve it.
fn curve(law: &CompiledGeometricDistance, values: Vec<f64>, s: f64) -> Result<Curve> {
    let curve = Curve::new(law.start, law.end, values)?;
    refuse_unresolved(&curve, scales(law), s)?;
    Ok(curve)
}

fn scales(law: &CompiledGeometricDistance) -> GeometricScales {
    GeometricScales {
        time: law.time_scale,
        response: law.response_scale,
    }
}

/// `-ln` of the visit's records' joint density given the curve: the sum of their laws.
pub(crate) fn visit_nll<D: DualNumber>(
    law: &CompiledGeometricDistance,
    custom: &CompiledCustomLikelihood,
    visits: &[Visit<D>],
    parameters: &BTreeMap<SemanticId, D>,
    dimension: usize,
) -> Result<D> {
    let s = parameters.get(&custom.parameter_ids[0]).ok_or_else(|| {
        MantraError::Validation("geometric_distance: the dispersion has no value".into())
    })?;
    let mut total = D::constant(0.0, dimension);
    for visit in visits {
        let (knots, records) = visit.entries.split_at(KNOTS);
        let knots: Vec<D> = knots.iter().map(|(_, _, dual)| dual.clone()).collect();
        let curve = curve(
            law,
            knots.iter().map(DualNumber::value).collect(),
            s.value(),
        )?;
        let carried = CarriedCurve {
            curve: &curve,
            knots: &knots,
            dimension,
        };
        for (_, obs, _) in records {
            let at = Law {
                curve: &curve,
                scales: scales(law),
                time: obs.time,
                dispersion: s.value(),
            };
            let y = obs.value.expect("a visit holds observed records");
            total = total.add_owned(&carried.record_nll(&at, y, s)?);
        }
    }
    Ok(total)
}

/// Draws a subject's records from their law around its predicted curve.
pub(crate) struct Sampler {
    curve: Curve,
    scales: GeometricScales,
    dispersion: f64,
}

impl Sampler {
    /// The sampler of an endpoint's records among `predictions`; `None` where none is scored.
    pub(crate) fn new(
        unit: &crate::hidden_markov::Unit<'_>,
        predictions: &[&Prediction],
    ) -> Result<Option<Self>> {
        let law = unit.geometric.expect("a geometric_distance unit");
        let Some(visit) = unit.visits(predictions)?.pop() else {
            return Ok(None);
        };
        let dispersion = unit.tables.parameter_values[0];
        let values = visit.entries[..KNOTS]
            .iter()
            .map(|entry| predictions[entry.position].prediction)
            .collect();
        Ok(Some(Self {
            curve: curve(law, values, dispersion)?,
            scales: scales(law),
            dispersion,
        }))
    }

    /// The response at `time` whose probability below it is `u`.
    pub(crate) fn draw(&self, time: f64, u: f64) -> Result<f64> {
        let law = Law {
            curve: &self.curve,
            scales: self.scales,
            time,
            dispersion: self.dispersion,
        };
        let panels: LawPanels = law.panels()?;
        law.quantile(&panels, u)
    }
}
