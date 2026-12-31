//! Time-to-event endpoints: hazards along the solve (issue #387) and event processes (issue #401).
//!
//! A `time_to_event` endpoint's prediction is its hazard `h(t)`, and compilation adds the hazard
//! accumulated at risk as a state of the `generic_ode` component
//! (`mantra_model::time_to_event`, whose table is the score of each record). This module says what
//! the *data* contribute: when a subject is at risk ([`risk_windows`], which gate that state as a
//! clock's definedness), which events a hazard's own clock reads ([`event_instants`]), and which
//! records an endpoint can score ([`check_subject`], [`check_record`]). Nothing here
//! differentiates.
//!
//! # Simulation
//!
//! One simulator draws every process before the subject is predicted. The accumulated hazard is a
//! unit-rate Poisson process's clock, so the events are the instants it reaches the running sum of
//! standard exponentials, each found on a value-only solve's dense output (Illinois regula falsi;
//! the accumulated hazard never falls). A recurrent process is solved again after each event, with
//! that event in the subject's history, so its next hazard is the one conditional on the past.
//! The first draw is `-ln U` on the subject's stream `time_to_event/<endpoint>`; recurrence `j`
//! draws on `.../recurrence/<j>` and a cause on `.../cause`. Reaching the end of follow-up is a
//! right censoring; reaching the work limit is a named failure and never one.
//!
//! The subject is then predicted at the placed records and its other records drawn as any other.

use std::collections::BTreeMap;

use crate::rng::KeyedRng;
use crate::simulate::SimulationConfig;
use mantra_data::{EventKind, EventRecord, RecordValue, SegmentedPopulation, SubjectEvents};
use mantra_model::clocks::{AnchorSelect, AnchorSelectName, RiskWindow};
use mantra_model::time_to_event::{CompiledTimeToEvent, EventProcess};
use mantra_model::ExecutableModelPlan;
use mantra_types::{CensoringDirection, MantraError, Result, SemanticId};

/// The most events one endpoint of one subject may be drawn before its simulation fails by name:
/// each is a solve of the subject.
pub const MAX_RECURRENCES: usize = 10_000;

/// The marker that carries the analysis' declared entry law on each subject (issue #401). It is
/// runtime-only: no authored document may name a series so. A reader that was not taught an entry
/// law meets a subject without one and refuses it, so none is ever assumed.
const ENTRY_LAW_PREFIX: &str = "__entry_law::";

/// Whose law a delayed-entry endpoint's subjects follow (issue #401).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum EntryLaw {
    /// The random effects' law is that of the subjects who entered: the likelihood is each
    /// subject's conditional on its effects and on survival to entry.
    EntrantPopulation,
    /// The random effects' law is that of the population the subjects came from, of whom only
    /// those event-free at entry are seen: the likelihood is divided by the marginal probability
    /// of that.
    OriginPopulation,
}

impl EntryLaw {
    pub const ALL: [Self; 2] = [Self::EntrantPopulation, Self::OriginPopulation];

    pub fn name(self) -> &'static str {
        match self {
            Self::EntrantPopulation => "entrant_population",
            Self::OriginPopulation => "origin_population",
        }
    }
}

/// How one subject's risk is counted, as its entry-law marker says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntryTreatment {
    /// Risk starts at entry.
    FromEntry,
    /// Risk starts at the state start: the numerator and the denominator of an origin-population
    /// likelihood, whose ratio is the law given survival to entry.
    FromStateStart,
}

impl EntryTreatment {
    fn marker(self) -> String {
        format!(
            "{ENTRY_LAW_PREFIX}{}",
            match self {
                Self::FromEntry => "from_entry",
                Self::FromStateStart => "from_state_start",
            }
        )
    }

    fn of(subject: &SubjectEvents) -> Option<Self> {
        subject
            .events
            .iter()
            .find_map(|record| match &record.event {
                EventKind::SeriesEvent { series, .. } => [Self::FromEntry, Self::FromStateStart]
                    .into_iter()
                    .find(|treatment| *series == treatment.marker()),
                _ => None,
            })
    }

    /// `subject` marked with this treatment, in place of any it carried.
    pub(crate) fn mark(self, subject: &SubjectEvents) -> SubjectEvents {
        let mut marked = subject.clone();
        marked.events.retain(|record| {
            !matches!(&record.event, EventKind::SeriesEvent { series, .. }
                if series.starts_with(ENTRY_LAW_PREFIX))
        });
        let Some(first) = marked.events.first() else {
            return marked;
        };
        let mut record = first.clone();
        record.endpoint = None;
        record.nominal_time = None;
        record.record_values = BTreeMap::new();
        record.time = subject.state_start();
        record.event = EventKind::SeriesEvent {
            series: self.marker(),
            value: None,
            missing: None,
        };
        // After the state start's own record, which stays first.
        let position = usize::from(matches!(first.event, EventKind::StateStart { .. }));
        marked.events.insert(position, record);
        marked
    }
}

/// Whether `plan` has a `time_to_event` endpoint.
pub fn has_time_to_event(plan: &ExecutableModelPlan) -> bool {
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

/// The populations an entry law scores (issue #401).
#[derive(Debug, Clone)]
pub struct EntryLawPopulations {
    /// The subjects, each marked with how its risk is counted.
    pub scored: SegmentedPopulation,
    /// Under [`EntryLaw::OriginPopulation`], each subject's survival to entry: its history with
    /// one record per entered endpoint, right-censored at entry, and nothing else observed. Its
    /// marginal likelihood is what the scored population's is divided by.
    pub normalizer: Option<SegmentedPopulation>,
}

/// Whether an endpoint of `plan` declares a delayed entry.
pub fn has_entry(plan: &ExecutableModelPlan) -> bool {
    plan.endpoints.iter().any(|endpoint| {
        endpoint
            .time_to_event
            .as_ref()
            .is_some_and(|compiled| compiled.entry.is_some())
    })
}

/// Whether an entry law was already declared for `population` ([`declare_entry_law`]).
pub fn entry_law_is_declared(population: &SegmentedPopulation) -> bool {
    population
        .subjects
        .iter()
        .all(|subject| EntryTreatment::of(subject).is_some())
}

/// `population` under the declared entry law, for a plan with a delayed entry; `None` for a plan
/// without one. An undeclared law and a law declared for a plan with no entry are refused.
pub fn declare_entry_law(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    law: Option<EntryLaw>,
) -> Result<Option<EntryLawPopulations>> {
    let law =
        match (has_entry(plan), law) {
            (false, None) => return Ok(None),
            (false, Some(law)) => {
                return Err(MantraError::Validation(format!(
                "entry law {} is declared, but no time_to_event endpoint of the model declares an \
                 `entry` (issue #401)",
                law.name()
            )))
            }
            (true, None) => return Err(MantraError::Validation(
                "the model's subjects enter at risk after the state start; declare whose random \
                 effects they have: `entrant_population` (the subjects who entered) or \
                 `origin_population` (the population they survived from) (issue #401)"
                    .into(),
            )),
            (true, Some(law)) => law,
        };
    if law == EntryLaw::EntrantPopulation {
        return Ok(Some(EntryLawPopulations {
            scored: marked(population, EntryTreatment::FromEntry),
            normalizer: None,
        }));
    }
    if let Some(endpoint) = plan.endpoints.iter().find(|endpoint| {
        endpoint
            .time_to_event
            .as_ref()
            .is_some_and(|compiled| compiled.entry.is_some() && compiled.is_recurrent())
    }) {
        return Err(MantraError::Unsupported(format!(
            "entry law origin_population conditions on no event before entry, which recurrent \
             endpoint {} does not say of its subjects; declare entrant_population (issue #401)",
            endpoint.id.0
        )));
    }
    let scored = marked(population, EntryTreatment::FromStateStart);
    let mut normalizer = scored.clone();
    for subject in &mut normalizer.subjects {
        *subject = survival_to_entry(plan, subject)?;
    }
    normalizer.total_records = normalizer.subjects.iter().map(|s| s.events.len()).sum();
    Ok(Some(EntryLawPopulations {
        scored,
        normalizer: Some(normalizer),
    }))
}

/// The entry law `population` was declared under, where `plan` has a delayed entry.
pub fn declared_entry_law(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
) -> Option<EntryLaw> {
    if !has_entry(plan) {
        return None;
    }
    population
        .subjects
        .iter()
        .find_map(EntryTreatment::of)
        .map(|treatment| match treatment {
            EntryTreatment::FromEntry => EntryLaw::EntrantPopulation,
            EntryTreatment::FromStateStart => EntryLaw::OriginPopulation,
        })
}

/// The subjects of a population scored under [`EntryLaw::OriginPopulation`] with their risk
/// counted from entry; any other population as it is.
pub fn as_entrants<'a>(
    plan: &ExecutableModelPlan,
    population: &'a SegmentedPopulation,
) -> std::borrow::Cow<'a, SegmentedPopulation> {
    let from_origin = has_entry(plan)
        && population
            .subjects
            .iter()
            .any(|subject| EntryTreatment::of(subject) == Some(EntryTreatment::FromStateStart));
    if from_origin {
        std::borrow::Cow::Owned(marked(population, EntryTreatment::FromEntry))
    } else {
        std::borrow::Cow::Borrowed(population)
    }
}

fn marked(population: &SegmentedPopulation, treatment: EntryTreatment) -> SegmentedPopulation {
    let mut marked = population.clone();
    for subject in &mut marked.subjects {
        *subject = treatment.mark(subject);
    }
    marked
}

/// `subject` observed only as event-free at its entry into each entered endpoint's risk set.
fn survival_to_entry(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> Result<SubjectEvents> {
    let mut at_entry = Vec::new();
    for (index, endpoint) in plan.endpoints.iter().enumerate() {
        let Some(series) = endpoint
            .time_to_event
            .as_ref()
            .and_then(|compiled| compiled.entry.as_ref())
        else {
            continue;
        };
        // Its survival to entry is conditioned on whether or not its event was recorded, and with
        // no record there is nothing in the scored part for that term to divide.
        let Some(record) = scored(plan, subject, index).next() else {
            return Err(refuse_subject(
                subject,
                &endpoint.id.0,
                "it has no scored record, so an origin_population law cannot condition on its \
                 survival to entry",
            ));
        };
        let entry = one_occurrence(subject, &endpoint.id.0, series, "entry")?;
        at_entry.push(EventRecord {
            time: entry,
            event: right_censored(entry),
            nominal_time: None,
            record_values: BTreeMap::new(),
            ..record.clone()
        });
    }
    let mut survived = subject.clone();
    survived
        .events
        .retain(|record| !record.event.is_observation());
    survived.events.extend(at_entry);
    sort_by_time(&mut survived);
    Ok(survived)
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

/// Whether `record` is part of the history a declared event process's hazard or risk set reads.
pub(crate) fn is_history(plan: &ExecutableModelPlan, record: &EventRecord) -> bool {
    plan.endpoints.iter().enumerate().any(|(index, endpoint)| {
        endpoint.time_to_event.is_some() && is_scored_record_of(plan, record, index)
    })
}

/// The occurrences of marker series `series` in `subject`, in time order.
fn occurrences(subject: &SubjectEvents, series: &str) -> Vec<f64> {
    let mut times: Vec<f64> = subject
        .events
        .iter()
        .filter(|record| {
            matches!(&record.event, EventKind::SeriesEvent { series: id, .. } if id == series)
        })
        .map(|record| record.time)
        .collect();
    times.sort_by(f64::total_cmp);
    times
}

fn refuse_subject(
    subject: &SubjectEvents,
    endpoint: &str,
    what: impl std::fmt::Display,
) -> MantraError {
    MantraError::Validation(format!(
        "subject {}, time_to_event endpoint {endpoint}: {what} (issue #401)",
        subject.subject.0
    ))
}

/// The one occurrence of `series`, which `role` names, in `subject`.
fn one_occurrence(
    subject: &SubjectEvents,
    endpoint: &str,
    series: &str,
    role: &str,
) -> Result<f64> {
    match occurrences(subject, series).as_slice() {
        [time] => Ok(*time),
        found => Err(refuse_subject(
            subject,
            endpoint,
            format!(
                "its {role} is the one occurrence of marker series `{series}`, of which the \
                 subject has {}",
                found.len()
            ),
        )),
    }
}

/// The scored records of endpoint `index`, in canonical order.
fn scored<'a>(
    plan: &'a ExecutableModelPlan,
    subject: &'a SubjectEvents,
    index: usize,
) -> impl Iterator<Item = &'a EventRecord> {
    subject
        .events
        .iter()
        .filter(move |record| is_scored_record_of(plan, record, index))
}

/// The bounds `(l, u]` an assessed record says its event fell in: `None` for `l` where the event
/// was already there at the first assessment.
fn assessed_bounds(record: &EventRecord) -> Option<(Option<f64>, f64)> {
    match record.event {
        EventKind::CensoredObservation {
            direction: CensoringDirection::Interval,
            lloq: Some(lower),
            uloq: Some(upper),
        } => Some((Some(lower), upper)),
        EventKind::CensoredObservation {
            direction: CensoringDirection::Left,
            lloq: Some(upper),
            ..
        } => Some((None, upper)),
        _ => None,
    }
}

/// When a subject is at risk: spans `[start, end)` in time order, the last one open-ended unless
/// something closes it.
type Spans = Vec<(f64, f64)>;

/// `spans` within `[from, to)`.
fn within(spans: &Spans, from: f64, to: f64) -> Spans {
    spans
        .iter()
        .map(|&(start, end)| (start.max(from), end.min(to)))
        .filter(|(start, end)| start < end)
        .collect()
}

/// When `subject` is at risk of endpoint `index`'s event: from entry (or the state start), outside
/// the declared gaps.
fn at_risk(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
    compiled: &CompiledTimeToEvent,
) -> Result<Spans> {
    let endpoint = plan.endpoints[index].id.0.as_str();
    let mut start = subject.state_start();
    if let Some(series) = &compiled.entry {
        let entry = one_occurrence(subject, endpoint, series, "entry")?;
        if entry < start {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!("its entry at {entry} is before the state start {start}"),
            ));
        }
        match EntryTreatment::of(subject) {
            Some(EntryTreatment::FromEntry) => start = entry,
            Some(EntryTreatment::FromStateStart) => {}
            None => {
                return Err(MantraError::Unsupported(format!(
                    "subject {}, time_to_event endpoint {endpoint}: its subjects enter at risk \
                     after the state start, and this analysis declares no entry law; declare \
                     `entrant_population` (the random effects are those of the subjects who \
                     entered) or `origin_population` (those of the population they survived \
                     from) where the command takes `--entry-law` (issue #401)",
                    subject.subject.0
                )))
            }
        }
    }
    let Some(gaps) = &compiled.risk_gaps else {
        return Ok(vec![(start, f64::INFINITY)]);
    };
    let suspends = occurrences(subject, &gaps.suspend);
    let resumes = occurrences(subject, &gaps.resume);
    let mut spans = Vec::new();
    let mut from = start;
    // Where risk last resumed, before or after entry: gaps wholly before entry are read too.
    let mut resumed = f64::NEG_INFINITY;
    let mut returning = resumes.iter().copied();
    for (position, &suspend) in suspends.iter().enumerate() {
        if suspend < resumed {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "`{}` at {suspend} suspends a risk that is already suspended",
                    gaps.suspend
                ),
            ));
        }
        if suspend > from {
            spans.push((from, suspend));
        }
        match returning.next() {
            Some(resume) if resume > suspend => {
                resumed = resume;
                from = resume.max(start);
            }
            Some(resume) => {
                return Err(refuse_subject(
                    subject,
                    endpoint,
                    format!(
                        "`{}` at {resume} resumes a risk `{}` has not suspended",
                        gaps.resume, gaps.suspend
                    ),
                ))
            }
            None if position + 1 == suspends.len() => return Ok(spans),
            None => {
                return Err(refuse_subject(
                    subject,
                    endpoint,
                    format!(
                        "`{}` suspends a risk that is already suspended",
                        gaps.suspend
                    ),
                ))
            }
        }
    }
    if let Some(extra) = returning.next() {
        return Err(refuse_subject(
            subject,
            endpoint,
            format!(
                "`{}` at {extra} resumes a risk `{}` has not suspended",
                gaps.resume, gaps.suspend
            ),
        ));
    }
    spans.push((from, f64::INFINITY));
    Ok(spans)
}

/// The spans that open endpoint `id`'s gate `window` for `subject`: the internal `at_risk` clock
/// of `mantra_model::time_to_event`.
pub(crate) fn risk_windows(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    id: &SemanticId,
    window: RiskWindow,
) -> Result<Spans> {
    let index = plan.endpoint_index(Some(id))?;
    let Some(compiled) = &plan.endpoints[index].time_to_event else {
        return Err(MantraError::Validation(format!(
            "a risk window names endpoint {}, which is no time_to_event endpoint (issue #401)",
            id.0
        )));
    };
    // A subject with no record of the endpoint and no entry is never at risk of its event.
    if compiled.entry.as_ref().is_some_and(|series| {
        occurrences(subject, series).is_empty() && scored(plan, subject, index).next().is_none()
    }) {
        return Ok(Vec::new());
    }
    let spans = at_risk(plan, subject, index, compiled)?;
    let first = spans.first().map_or(subject.state_start(), |span| span.0);
    let bounds = scored(plan, subject, index).find_map(assessed_bounds);
    Ok(match (window, bounds) {
        (RiskWindow::Survived, None) => spans,
        (RiskWindow::Survived, Some((lower, _))) => within(&spans, first, lower.unwrap_or(first)),
        (RiskWindow::Assessed, None) => Vec::new(),
        (RiskWindow::Assessed, Some((lower, upper))) => {
            within(&spans, lower.unwrap_or(first), upper)
        }
    })
}

/// The instants an `event` anchor of endpoint `id` selects among: the subject's observed events
/// and, where the last one is asked for, the origin of its first gap.
pub(crate) fn event_instants(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    id: &SemanticId,
    selection: AnchorSelect,
) -> Result<Vec<(f64, Option<usize>)>> {
    let index = plan.endpoint_index(Some(id))?;
    let mut instants = Vec::new();
    if selection == AnchorSelect::Named(AnchorSelectName::Last) {
        let origin = match plan.endpoints[index]
            .time_to_event
            .as_ref()
            .map(|c| &c.process)
        {
            Some(EventProcess::Recurrent {
                origin: Some(series),
                ..
            }) if scored(plan, subject, index).next().is_some() => {
                one_occurrence(subject, &id.0, series, "last event before entry")?
            }
            _ => subject.state_start(),
        };
        instants.push((origin, None));
    }
    instants.extend(
        scored(plan, subject, index)
            .filter(|record| matches!(record.event, EventKind::Observation { .. }))
            .map(|record| (record.time, Some(record.source_row))),
    );
    Ok(instants)
}

/// Refuses an event document that does not declare a series an endpoint's risk set reads: an
/// undeclared name would otherwise read as a subject with no gap and no assessment.
pub(crate) fn check_declarations(
    plan: &ExecutableModelPlan,
    document: &mantra_data::CanonicalEventDocument,
) -> Result<()> {
    if let Some(series) = document
        .series
        .iter()
        .find(|one| one.id.starts_with(ENTRY_LAW_PREFIX))
    {
        return Err(MantraError::Validation(format!(
            "series `{}` takes a name MANTRA keeps for a declared entry law; an entry law is an \
             analysis request, never data (issue #401)",
            series.id
        )));
    }
    for endpoint in &plan.endpoints {
        let Some(compiled) = &endpoint.time_to_event else {
            continue;
        };
        let gaps = compiled.risk_gaps.iter();
        let origin = match &compiled.process {
            EventProcess::Recurrent { origin, .. } => origin.as_ref(),
            EventProcess::Single => None,
        };
        for series in compiled
            .entry
            .iter()
            .chain(&compiled.assessments)
            .chain(origin)
            .chain(gaps.flat_map(|gaps| [&gaps.suspend, &gaps.resume]))
        {
            let declared = document.series.iter().find(|one| one.id == *series);
            if !declared
                .is_some_and(|one| matches!(one.value, mantra_data::DeclaredValueType::Marker))
            {
                return Err(MantraError::Validation(format!(
                    "time_to_event endpoint {} reads marker series `{series}`, which the event \
                     document does not declare as a marker (issue #401)",
                    endpoint.id.0
                )));
            }
        }
        if let Some(causes) = &compiled.causes {
            if !document
                .record_values
                .iter()
                .any(|value| value.id == causes.record_value.0)
            {
                return Err(MantraError::Validation(format!(
                    "time_to_event endpoint {} reads its events' causes from record value {}, \
                     which the event document does not declare (issue #401)",
                    endpoint.id.0, causes.record_value.0
                )));
            }
        }
    }
    Ok(())
}

/// The cause a record of endpoint `index` names, if its endpoint has competing causes.
fn cause_code(plan: &ExecutableModelPlan, index: usize, record: &EventRecord) -> Option<f64> {
    plan.competing_causes(index)
        .and_then(|causes| record.record_values.get(&causes.record_value.0))
        .and_then(RecordValue::number)
}

/// The output port a record of an endpoint with competing causes reads: its cause's hazard, or the
/// total where it names none.
pub(crate) fn cause_output(
    plan: &ExecutableModelPlan,
    index: usize,
    record: &EventRecord,
) -> Result<Option<usize>> {
    let Some(causes) = plan.competing_causes(index) else {
        return Ok(None);
    };
    causes
        .output_of(
            cause_code(plan, index, record),
            format_args!(
                "the record at source row {} (time {})",
                record.source_row, record.time
            ),
        )
        .map(Some)
}

/// `template` as the record of the simulated `record` of a `time_to_event` endpoint: its time, its
/// source row and, for an endpoint with competing causes, the cause the simulation drew. The event
/// itself is the caller's to write.
pub fn as_simulated(
    plan: &ExecutableModelPlan,
    template: &EventRecord,
    record: &crate::simulate::SimulatedRecord,
) -> Result<EventRecord> {
    let index = plan.endpoint_index(record.endpoint.as_ref())?;
    let mut drawn = template.clone();
    drawn.time = record.time;
    drawn.source_row = record.source_row;
    if let Some(causes) = plan.competing_causes(index) {
        let code = record
            .cause
            .as_ref()
            .and_then(|id| causes.causes.iter().find(|cause| cause.id == *id))
            .map(|cause| RecordValue::Number(cause.code as f64));
        match code {
            Some(code) => drawn
                .record_values
                .insert(causes.record_value.0.clone(), code),
            None => drawn.record_values.remove(&causes.record_value.0),
        };
    }
    Ok(drawn)
}

/// One subject's observed history of a `time_to_event` endpoint (issue #401), as an estimator of
/// its events reads it: when the subject was under observation, and what was seen.
#[derive(Debug, Clone, PartialEq)]
pub struct EventHistory {
    /// The spans `(start, end]` the subject was seen at risk in, in time order: from its entry
    /// under either entry law, outside its gaps, to the end of its follow-up.
    pub at_risk: Vec<(f64, f64)>,
    /// Each event seen exactly, in time order, with its cause where the endpoint declares causes.
    pub events: Vec<(f64, Option<SemanticId>)>,
    /// The `(lower, upper]` an assessed event fell in; the state start where it was there at the
    /// first assessment.
    pub assessed: Option<(f64, f64)>,
    /// The time follow-up ended: the terminal event's, or the closing record's.
    pub last: f64,
}

/// `subject`'s history of endpoint `index`; `None` for a subject with no scored record of it.
pub fn event_history(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
) -> Result<Option<EventHistory>> {
    let endpoint = &plan.endpoints[index];
    let Some(compiled) = &endpoint.time_to_event else {
        return Err(MantraError::Validation(format!(
            "endpoint {} is no time_to_event endpoint (issue #401)",
            endpoint.id.0
        )));
    };
    let records: Vec<&EventRecord> = scored(plan, subject, index).collect();
    let Some(closing) = records.last() else {
        return Ok(None);
    };
    // Whoever the random effects belong to, a subject is seen only from its entry.
    let seen = EntryTreatment::FromEntry.mark(subject);
    let spans = at_risk(plan, &seen, index, compiled)?;
    let assessed = records.iter().find_map(|record| assessed_bounds(record));
    let last = assessed.map_or(closing.time, |(_, upper)| upper);
    Ok(Some(EventHistory {
        at_risk: within(&spans, f64::NEG_INFINITY, last),
        events: records
            .iter()
            .filter(|record| matches!(record.event, EventKind::Observation { .. }))
            .map(|record| (record.time, cause_of(plan, index, record)))
            .collect(),
        assessed: assessed.map(|(lower, upper)| (lower.unwrap_or(subject.state_start()), upper)),
        last,
    }))
}

/// `subject` with its records of endpoint `index` replaced by the `drawn` ones of one simulated
/// replicate; `None` where the replicate has none of them, its simulation having failed.
pub fn with_simulated_events(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
    drawn: &[&crate::simulate::SimulatedRecord],
) -> Result<Option<SubjectEvents>> {
    let Some(template) = scored(plan, subject, index).next().cloned() else {
        return Ok(None);
    };
    let mut replicate = subject.clone();
    replicate
        .events
        .retain(|record| !is_scored_record_of(plan, record, index));
    let mut found = false;
    for record in drawn {
        if record.grid || plan.endpoint_index(record.endpoint.as_ref())? != index {
            continue;
        }
        let event = match (record.record_state, record.simulated_observation) {
            (crate::PredictionRecordState::Observed, Some(value)) => {
                EventKind::Observation { value }
            }
            (crate::PredictionRecordState::Censored, _) => EventKind::CensoredObservation {
                direction: record.censoring().direction().ok_or_else(|| {
                    refuse_subject(
                        subject,
                        &plan.endpoints[index].id.0,
                        "a simulated censored record carries no limit",
                    )
                })?,
                lloq: record.lloq,
                uloq: record.uloq,
            },
            _ => continue,
        };
        let mut placed = as_simulated(plan, &template, record)?;
        placed.event = event;
        replicate.events.push(placed);
        found = true;
    }
    sort_by_time(&mut replicate);
    Ok(found.then_some(replicate))
}

/// The recurrent endpoint `record` is a scored record of: its template records say who is
/// followed, and a simulation gives as many as it draws.
pub fn recurrent_endpoint_of(plan: &ExecutableModelPlan, record: &EventRecord) -> Option<usize> {
    (0..plan.endpoints.len()).find(|&index| {
        plan.endpoints[index]
            .time_to_event
            .as_ref()
            .is_some_and(CompiledTimeToEvent::is_recurrent)
            && is_scored_record_of(plan, record, index)
    })
}

/// The id of the cause a record names, for reports.
pub(crate) fn cause_of(
    plan: &ExecutableModelPlan,
    index: usize,
    record: &EventRecord,
) -> Option<SemanticId> {
    let code = cause_code(plan, index, record)?;
    plan.competing_causes(index)?
        .causes
        .iter()
        .find(|cause| cause.code as f64 == code)
        .map(|cause| cause.id.clone())
}

/// Refuses a subject a `time_to_event` endpoint cannot score, by name. A no-op for every other
/// plan.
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
        let Some(compiled) = &endpoint.time_to_event else {
            continue;
        };
        let records: Vec<&EventRecord> = scored(plan, subject, index).collect();
        if compiled.is_recurrent() {
            check_recurrent(plan, subject, index, &records)?;
        } else if let [first, second, ..] = records.as_slice() {
            return Err(MantraError::Unsupported(format!(
                "subject {} has two time_to_event records of endpoint {} (source rows {} and \
                 {}): one event or censoring per subject; repeated events are not expressed by \
                 a `single` process, only by a likelihood whose `process` is `recurrent` (issues \
                 #387, #401)",
                subject.subject.0, endpoint.id.0, first.source_row, second.source_row
            )));
        }
        if records.is_empty() {
            continue;
        }
        check_risk(plan, subject, index, compiled, &records)?;
        for record in records {
            let observed = matches!(record.event, EventKind::Observation { .. });
            let named = cause_code(plan, index, record).is_some();
            if compiled.causes.is_some() && observed != named {
                return Err(refuse_subject(
                    subject,
                    &endpoint.id.0,
                    if observed {
                        format!(
                            "the event at source row {} names no cause; an event of unknown cause \
                             is not scored",
                            record.source_row
                        )
                    } else {
                        format!(
                            "the censored record at source row {} names a cause, which only an \
                             event has",
                            record.source_row
                        )
                    },
                ));
            }
        }
    }
    Ok(())
}

/// A recurrent endpoint's records: strictly ordered exact events, then the one right-censored
/// record that ends follow-up, whose score is the whole of the hazard accumulated at risk.
fn check_recurrent(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
    records: &[&EventRecord],
) -> Result<()> {
    let endpoint = plan.endpoints[index].id.0.as_str();
    let excluded = subject.events.iter().find(|record| {
        matches!(record.event, EventKind::ExcludedObservation { .. })
            && plan
                .endpoint_index(record.endpoint.as_ref())
                .is_ok_and(|of| of == index)
    });
    if let (Some(record), false) = (excluded, records.is_empty()) {
        return Err(refuse_subject(
            subject,
            endpoint,
            format!(
                "the record at source row {} is excluded; a recurrent process's hazard is \
                 conditional on every event, so one cannot be left out",
                record.source_row
            ),
        ));
    }
    let Some((closing, events)) = records.split_last() else {
        return Ok(());
    };
    let is_end = |record: &EventRecord| {
        matches!(
            record.event,
            EventKind::CensoredObservation {
                direction: CensoringDirection::Right,
                ..
            }
        )
    };
    if !is_end(closing) || events.iter().any(|record| is_end(record)) {
        return Err(refuse_subject(
            subject,
            endpoint,
            "a recurrent process has exactly one right-censored record, its last, at the end of \
             follow-up: without it the time after the last event would not be counted",
        ));
    }
    for pair in events.windows(2) {
        if pair[1].time <= pair[0].time {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "two events at one time {} (source rows {} and {}): exact recurrent events \
                     are ordered",
                    pair[1].time, pair[0].source_row, pair[1].source_row
                ),
            ));
        }
    }
    Ok(())
}

/// A scored record sits inside the declared risk set, and an assessed one between two assessments
/// of it.
fn check_risk(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
    compiled: &CompiledTimeToEvent,
    records: &[&EventRecord],
) -> Result<()> {
    let endpoint = plan.endpoints[index].id.0.as_str();
    let start = subject.state_start();
    let entry = match &compiled.entry {
        Some(series) => one_occurrence(subject, endpoint, series, "entry")?,
        None => start,
    };
    let spans = at_risk(plan, subject, index, compiled)?;
    if let EventProcess::Recurrent {
        origin: Some(series),
        ..
    } = &compiled.process
    {
        let origin = one_occurrence(subject, endpoint, series, "last event before entry")?;
        if origin > entry {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!("its last event before entry, at {origin}, is after its entry at {entry}"),
            ));
        }
    }
    for record in records {
        // The denominator of an origin-population law is censored at entry itself.
        let at_entry = EntryTreatment::of(subject) == Some(EntryTreatment::FromStateStart)
            && !matches!(record.event, EventKind::Observation { .. });
        if compiled.entry.is_some() && (record.time < entry || (record.time == entry && !at_entry))
        {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "the record at source row {} (time {}) is not after its entry at {entry}",
                    record.source_row, record.time
                ),
            ));
        }
        // An event ends a span it is in: a span holds its end and not its start.
        let covered = |time: f64| spans.iter().any(|&(from, to)| from < time && time <= to);
        if matches!(record.event, EventKind::Observation { .. })
            && compiled.risk_gaps.is_some()
            && !covered(record.time)
        {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "the event at source row {} (time {}) is inside a declared risk gap",
                    record.source_row, record.time
                ),
            ));
        }
        let Some((lower, upper)) = assessed_bounds(record) else {
            continue;
        };
        let Some(series) = &compiled.assessments else {
            continue; // `check_record` refuses the censoring by name.
        };
        let visits = occurrences(subject, series);
        let visited = |time: f64| visits.iter().any(|&visit| same_time(visit, time));
        if !visited(upper) || lower.is_some_and(|l| !visited(l) && !same_time(l, entry)) {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "the record at source row {} bounds its event by {} and {upper}, which are \
                     not both assessments of series `{series}`",
                    record.source_row,
                    lower.map_or("entry".to_string(), |l| l.to_string())
                ),
            ));
        }
        // A simulation reads the assessments up to the declared end alone, so a later one would be
        // scored under one design and simulated under another, or under none.
        let declared = compiled.end_of_follow_up.as_ref().and_then(|covariate| {
            crate::covariates::resolve_subject_covariates(subject)
                .get(covariate)
                .copied()
        });
        if let Some(end) = declared.filter(|end| upper > *end) {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "the record at source row {} finds its event at an assessment at {upper}, \
                     after the declared end of follow-up {end}",
                    record.source_row
                ),
            ));
        }
        let from = lower.unwrap_or(entry);
        if from >= upper || from < entry || within(&spans, from, upper).is_empty() {
            return Err(refuse_subject(
                subject,
                endpoint,
                format!(
                    "the record at source row {} places its event in ({from}, {upper}], where the \
                     subject is never at risk",
                    record.source_row
                ),
            ));
        }
    }
    Ok(())
}

/// Refuses a record a `time_to_event` endpoint cannot score: an event whose value is not its own
/// time, and any censoring but a right censoring at the record's own time or, where the endpoint
/// declares its assessments, a left or interval censoring at the assessment that found the event.
pub(crate) fn check_record(prediction: &crate::Prediction, assessed: bool) -> Result<()> {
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
            let direction = prediction.censoring().direction();
            let found = match direction {
                Some(CensoringDirection::Left) => prediction.lloq,
                _ => prediction.uloq,
            };
            match direction {
                Some(CensoringDirection::Left | CensoringDirection::Interval) if !assessed => {
                    at(format!(
                        "a {}-censored record has no time-to-event treatment without the \
                         endpoint's `assessments`, the series the event was looked for at; only a \
                         right censoring does",
                        direction.map_or("left", CensoringDirection::as_str)
                    ))
                }
                Some(_) if found.is_some_and(|t| same_time(t, prediction.time)) => Ok(()),
                Some(direction) => at(format!(
                    "a {} censoring's limit is not its time {}",
                    direction.as_str(),
                    prediction.time
                )),
                None => at("a censored record has no limit".into()),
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
    if let EventKind::CensoredObservation {
        direction: CensoringDirection::Right,
        ..
    } = record.event
    {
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

/// What a subject's design lets a `time_to_event` endpoint observe, whatever its records happened
/// to show (issue #57): the same reading a simulation draws from, so an expectation over the
/// design's outcomes and its simulation are of one law.
#[derive(Debug, Clone)]
pub struct EventDesign {
    /// The subject without the endpoint's scored records.
    history: SubjectEvents,
    /// The spans `[start, end)` the subject is at risk in, up to the end of follow-up.
    pub at_risk: Vec<(f64, f64)>,
    /// The assessments up to the end of follow-up, where the event is only found at one.
    pub assessments: Option<Vec<f64>>,
    blank: EventRecord,
}

impl EventDesign {
    /// The subject's other record times: where a hazard along the solve may break.
    pub fn record_times(&self) -> impl Iterator<Item = f64> + '_ {
        self.history.events.iter().map(|record| record.time)
    }

    /// The subject with one missing record of the endpoint at each of `times`, which a solve
    /// reads the hazard and its accumulation at, and the source row of the first; the others
    /// follow it. `cause` names the competing cause whose hazard they read.
    pub fn reading_at(
        &self,
        times: &[f64],
        cause: Option<(&SemanticId, i64)>,
    ) -> (SubjectEvents, usize) {
        let first = 1 + self
            .history
            .events
            .iter()
            .map(|record| record.source_row)
            .max()
            .unwrap_or(0);
        let mut reading = self.history.clone();
        reading
            .events
            .extend(times.iter().enumerate().map(|(index, &time)| {
                EventRecord {
                    time,
                    event: EventKind::MissingObservation,
                    source_row: first + index,
                    record_values: cause
                        .map(|(value, code)| (value.0.clone(), RecordValue::Number(code as f64)))
                        .into_iter()
                        .collect(),
                    ..self.blank.clone()
                }
            }));
        sort_by_time(&mut reading);
        (reading, first)
    }
}

/// The design of endpoint `index` for `subject`; `None` where the endpoint is no `time_to_event`
/// one or the subject has no record of it. Under the origin population's law it refuses: the
/// subjects seen are then a selected sample, and no expectation at a random effect is theirs.
pub fn event_design(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    index: usize,
) -> Result<Option<EventDesign>> {
    let Some(compiled) = &plan.endpoints[index].time_to_event else {
        return Ok(None);
    };
    let Some(template) = scored(plan, subject, index).last().cloned() else {
        return Ok(None);
    };
    check_subject(plan, subject)?;
    let endpoint = plan.endpoints[index].id.0.as_str();
    if EntryTreatment::of(subject) == Some(EntryTreatment::FromStateStart) {
        return Err(MantraError::Unsupported(format!(
            "subject {}, time_to_event endpoint {endpoint}: a design's expected outcomes are read \
             under entry law entrant_population only; under origin_population the subjects seen \
             are selected by their random effects (issue #57)",
            subject.subject.0
        )));
    }
    let horizon = end_of_follow_up(compiled, endpoint, subject, &template)?;
    let at_risk = at_risk(plan, subject, index, compiled)?;
    let start = at_risk.first().map_or(horizon, |span| span.0);
    let assessments = compiled.assessments.as_ref().map(|series| {
        occurrences(subject, series)
            .into_iter()
            .filter(|visit| *visit > start && *visit <= horizon)
            .collect()
    });
    let mut history = subject.clone();
    history
        .events
        .retain(|record| !is_scored_record_of(plan, record, index));
    Ok(Some(EventDesign {
        at_risk: within(&at_risk, f64::NEG_INFINITY, horizon),
        history,
        assessments,
        blank: EventRecord {
            nominal_time: None,
            record_values: BTreeMap::new(),
            ..template
        },
    }))
}

/// Finds the first instant the cumulative hazard reaches `target`, at or before `horizon`, on a
/// value-only solve's dense output, and stops the solve there.
struct Crossing {
    index: usize,
    target: f64,
    /// The last event already placed: the next is after it.
    after: f64,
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
        if self.found.is_some() || start >= self.horizon || end <= self.after {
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

/// The most subjects drawn from the origin population for one who survives to entry. A subject
/// this many draws did not give fails by name: it is never dropped, and never entered anyway.
pub const MAX_ORIGIN_DRAWS: usize = 10_000;

/// The random stream `name` of the `draw`-th subject drawn from the origin population for one
/// seat of the design; the first is the stream every other simulation draws on.
pub(crate) fn origin_stream(name: &str, draw: usize) -> std::borrow::Cow<'_, str> {
    match draw {
        0 => name.into(),
        _ => format!("{name}/origin_draw/{draw}").into(),
    }
}

/// What `draw` gives for the first subject it draws who enters: `None` is one whose event came
/// before its entry, which only a subject under [`EntryLaw::OriginPopulation`] can be.
pub(crate) fn first_to_enter<T>(
    subject: &SubjectEvents,
    mut draw: impl FnMut(usize) -> Result<Option<T>>,
) -> Result<T> {
    for index in 0..MAX_ORIGIN_DRAWS {
        if let Some(entered) = draw(index)? {
            return Ok(entered);
        }
    }
    Err(MantraError::Numerical(format!(
        "subject {}: none of {MAX_ORIGIN_DRAWS} subjects drawn from the origin population was \
         event-free at its entry; survival to entry is too rare to simulate under entry law \
         origin_population (issue #401)",
        subject.subject.0
    )))
}

/// A subject's design once its event times are drawn.
pub(crate) enum PlacedEvents {
    /// The plan draws no event time: the design as it is.
    AsDesigned,
    Placed(SubjectEvents),
    /// Its event came before its entry, so it was never seen.
    NeverEntered,
}

/// Whether a simulation of `subject` redraws it from the origin population until it enters.
pub(crate) fn enters_from_origin(plan: &ExecutableModelPlan, subject: &SubjectEvents) -> bool {
    has_time_to_event(plan)
        && has_entry(plan)
        && EntryTreatment::of(subject) == Some(EntryTreatment::FromStateStart)
}

/// The subject with each `time_to_event` endpoint's records replaced by drawn ones (see the module
/// documentation); as designed for a plan with no such endpoint or a simulation without residual
/// noise, which draws no event.
pub(crate) fn place_event_times(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    replicate: usize,
    config: &SimulationConfig,
    eta: &[f64],
    draw: usize,
) -> Result<PlacedEvents> {
    if !has_time_to_event(plan) {
        return Ok(PlacedEvents::AsDesigned);
    }
    let from_origin = enters_from_origin(plan, subject);
    if !config.with_residual_noise {
        if from_origin && config.with_random_effects {
            return Err(MantraError::Unsupported(format!(
                "subject {}: under entry law origin_population the random effects of those who \
                 entered are drawn with their event times, which a simulation without residual \
                 noise does not draw (issue #401)",
                subject.subject.0
            )));
        }
        return Ok(PlacedEvents::AsDesigned);
    }
    check_subject(plan, subject)?;
    let mut simulator = ProcessSimulator {
        plan,
        replicate,
        config,
        eta,
        draw,
        from_origin,
        next_row: subject
            .events
            .iter()
            .map(|record| record.source_row)
            .chain(config.grid_rows.iter().copied())
            .max()
            .map_or(0, |row| row + 1),
    };
    let mut placed = subject.clone();
    for (index, endpoint) in plan.endpoints.iter().enumerate() {
        let Some(compiled) = &endpoint.time_to_event else {
            continue;
        };
        if scored(plan, &placed, index).next().is_some()
            && !simulator.place(&mut placed, index, compiled)?
        {
            return Ok(PlacedEvents::NeverEntered);
        }
    }
    if let Some(terminal) = &config.follow_up_ends_at {
        end_follow_up_at(plan, &mut placed, terminal)?;
    }
    Ok(PlacedEvents::Placed(placed))
}

/// Excludes, with its reason, every record of another endpoint after `terminal`'s event: a subject
/// is not observed after a terminal event, and the design's record stays in every count.
fn end_follow_up_at(
    plan: &ExecutableModelPlan,
    subject: &mut SubjectEvents,
    terminal: &SemanticId,
) -> Result<()> {
    let index = plan.endpoint_index(Some(terminal))?;
    if !plan.endpoints[index]
        .time_to_event
        .as_ref()
        .is_some_and(|compiled| !compiled.is_recurrent())
    {
        return Err(MantraError::Validation(format!(
            "follow-up ends at the event of endpoint {}, which is not a time_to_event endpoint of \
             one terminal event (issue #401)",
            terminal.0
        )));
    }
    // An assessed event is known to have happened at the assessment that found it.
    let Some(end) = scored(plan, subject, index)
        .find(|record| {
            matches!(record.event, EventKind::Observation { .. })
                || assessed_bounds(record).is_some()
        })
        .map(|record| record.time)
    else {
        return Ok(());
    };
    for record in &mut subject.events {
        if record.time > end && record.event.is_observation() {
            record.event = EventKind::ExcludedObservation {
                value: None,
                reason: format!("after the terminal event of endpoint {}", terminal.0),
            };
        }
    }
    Ok(())
}

/// Draws one subject's event processes.
struct ProcessSimulator<'a> {
    plan: &'a ExecutableModelPlan,
    replicate: usize,
    config: &'a SimulationConfig,
    eta: &'a [f64],
    /// Which subject of the origin population this is ([`first_to_enter`]).
    draw: usize,
    /// Whether an event before entry means the subject was never seen.
    from_origin: bool,
    /// The source row the next generated event takes.
    next_row: usize,
}

impl ProcessSimulator<'_> {
    fn rng(&self, subject: &SubjectEvents, endpoint: &str, part: &str) -> KeyedRng {
        KeyedRng::new(
            self.config.seed,
            self.config.run_id.as_deref(),
            self.replicate,
            &subject.subject.0,
            &origin_stream(&format!("time_to_event/{endpoint}{part}"), self.draw),
        )
    }

    fn solver(&self) -> mantra_model::GenericOdeSolverPolicy {
        mantra_model::GenericOdeSolverPolicy {
            backend: mantra_model::GenericOdeBackendChoice::Integrator,
            ..self.config.generic_ode_solver
        }
    }

    /// Replaces the scored records of endpoint `index` in `placed` by drawn ones; false where the
    /// subject's event came before the entry it was to be seen from.
    fn place(
        &mut self,
        placed: &mut SubjectEvents,
        index: usize,
        compiled: &CompiledTimeToEvent,
    ) -> Result<bool> {
        let endpoint = self.plan.endpoints[index].id.0.as_str();
        let template = scored(self.plan, placed, index)
            .last()
            .cloned()
            .ok_or_else(|| refuse_subject(placed, endpoint, "it has no record to draw"))?;
        let horizon = end_of_follow_up(compiled, endpoint, placed, &template)?;
        // The history the process is drawn on: every other record, this endpoint's drawn events
        // and one missing record the solve reaches the end of follow-up at.
        let mut history = placed.clone();
        history
            .events
            .retain(|record| !is_scored_record_of(self.plan, record, index));
        let blank = EventRecord {
            nominal_time: None,
            record_values: BTreeMap::new(),
            ..template.clone()
        };
        let end = |event: EventKind| EventRecord {
            time: horizon,
            event,
            ..blank.clone()
        };

        let mut events: Vec<EventRecord> = Vec::new();
        let mut target = 0.0;
        loop {
            let part = match events.len() {
                0 => String::new(),
                drawn => format!("/recurrence/{drawn}"),
            };
            let u = self
                .rng(placed, endpoint, &part)
                .sample_uniform()
                .clamp(1e-300, 1.0 - 1e-16);
            target += -mantra_types::math::ln(u);
            let mut solving = history.clone();
            if !events.is_empty() {
                // The events so far, closed where the solve ends.
                solving.events.extend(events.iter().cloned());
                solving.events.push(end(right_censored(horizon)));
            } else {
                solving.events.push(end(EventKind::MissingObservation));
            }
            sort_by_time(&mut solving);
            let after = events.last().map_or(f64::NEG_INFINITY, |event| event.time);
            let Some(time) = self.crossing(&solving, index, compiled, target, after, horizon)?
            else {
                break;
            };
            if !compiled.is_recurrent() {
                if let Some(series) = compiled.entry.as_ref().filter(|_| self.from_origin) {
                    if time <= one_occurrence(placed, endpoint, series, "entry")? {
                        return Ok(false);
                    }
                }
                events.push(self.terminal_event(&history, index, time, &blank)?);
                break;
            }
            if events.len() == MAX_RECURRENCES {
                return Err(MantraError::Numerical(format!(
                    "subject {}: recurrent endpoint {endpoint} drew more than {MAX_RECURRENCES} \
                     events before its end of follow-up {horizon}; the simulation stops here and \
                     does not call it a censoring (issue #401)",
                    placed.subject.0
                )));
            }
            events.push(EventRecord {
                time,
                event: EventKind::Observation { value: time },
                source_row: self.next_row,
                ..blank.clone()
            });
            self.next_row += 1;
        }

        let drawn = if let Some(series) = &compiled.assessments {
            let visits = occurrences(placed, series);
            vec![assessed(
                placed, endpoint, &blank, &events, &visits, horizon,
            )?]
        } else if compiled.is_recurrent() || events.is_empty() {
            events.push(end(right_censored(horizon)));
            events
        } else {
            events
        };
        placed
            .events
            .retain(|record| !is_scored_record_of(self.plan, record, index));
        placed.events.extend(drawn);
        sort_by_time(placed);
        Ok(true)
    }

    /// The instant the accumulated hazard reaches `target`, on one value-only solve of `solving`.
    fn crossing(
        &self,
        solving: &SubjectEvents,
        index: usize,
        compiled: &CompiledTimeToEvent,
        target: f64,
        after: f64,
        horizon: f64,
    ) -> Result<Option<f64>> {
        let bound;
        let model = match crate::covariates::bind_subject_covariates(self.plan, solving)? {
            Some(plan) => {
                bound = plan;
                &bound
            }
            None => self.plan,
        };
        let (fixed, random) = crate::ode::seed_fixed_and_random(model, self.eta);
        let mut watch = Crossing {
            index: compiled.cumulative_index,
            target,
            after,
            horizon,
            found: None,
            negative: None,
        };
        let solved = crate::ode::simulate_subject_ode_forward_integrating_watched(
            model,
            solving,
            &fixed,
            &random,
            self.solver(),
            &mut watch,
        );
        if let Some(start) = watch.negative {
            return Err(MantraError::Numerical(format!(
                "subject {}: the hazard of time_to_event endpoint {} is negative after time {start}, \
                 so its cumulative hazard falls (issue #387)",
                solving.subject.0, self.plan.endpoints[index].id.0
            )));
        }
        match (watch.found, solved) {
            // Two draws closer than the solve resolves still make two events, in order.
            (Some(time), _) if time <= after => Ok(Some(after.next_up())),
            (Some(time), _) => Ok(Some(time)),
            (None, Ok(_)) => Ok(None),
            (None, Err(error)) => Err(error),
        }
    }

    /// The event at `time`, with its cause drawn in proportion to the causes' hazards at that
    /// instant where the endpoint has any.
    fn terminal_event(
        &self,
        history: &SubjectEvents,
        index: usize,
        time: f64,
        blank: &EventRecord,
    ) -> Result<EventRecord> {
        let mut event = EventRecord {
            time,
            event: EventKind::Observation { value: time },
            ..blank.clone()
        };
        let Some(causes) = self.plan.competing_causes(index) else {
            return Ok(event);
        };
        let endpoint = self.plan.endpoints[index].id.0.as_str();
        let first = self.next_row;
        let mut reading = history.clone();
        for (position, cause) in causes.causes.iter().enumerate() {
            reading.events.push(EventRecord {
                time,
                event: EventKind::MissingObservation,
                source_row: first + position,
                record_values: BTreeMap::from([(
                    causes.record_value.0.clone(),
                    RecordValue::Number(cause.code as f64),
                )]),
                ..blank.clone()
            });
        }
        sort_by_time(&mut reading);
        let predictions =
            crate::simulate_subject_predictions(self.plan, &reading, self.eta, self.solver())?;
        let hazards: Vec<f64> = (0..causes.causes.len())
            .map(|position| {
                predictions
                    .iter()
                    .find(|p| p.source_row == first + position)
                    .map(|p| p.prediction)
                    .filter(|hazard| hazard.is_finite() && *hazard >= 0.0)
                    .ok_or_else(|| {
                        MantraError::Numerical(format!(
                            "subject {}: cause {} of endpoint {endpoint} has no nonnegative \
                             hazard at its event time {time} (issue #401)",
                            history.subject.0, causes.causes[position].id.0
                        ))
                    })
            })
            .collect::<Result<_>>()?;
        let total: f64 = hazards.iter().sum();
        if total <= 0.0 {
            return Err(MantraError::Numerical(format!(
                "subject {}: every cause's hazard of endpoint {endpoint} is zero at its event \
                 time {time} (issue #401)",
                history.subject.0
            )));
        }
        let draw = self.rng(history, endpoint, "/cause").sample_uniform() * total;
        let mut cumulative = 0.0;
        let chosen = hazards
            .iter()
            .position(|hazard| {
                cumulative += hazard;
                draw < cumulative
            })
            // The rounding of the sum: the last cause that can happen at all.
            .or_else(|| hazards.iter().rposition(|hazard| *hazard > 0.0))
            .unwrap_or(0);
        event.record_values.insert(
            causes.record_value.0.clone(),
            RecordValue::Number(causes.causes[chosen].code as f64),
        );
        Ok(event)
    }
}

fn right_censored(time: f64) -> EventKind {
    EventKind::CensoredObservation {
        direction: CensoringDirection::Right,
        lloq: None,
        uloq: Some(time),
    }
}

/// What the assessments `visits` up to `horizon` show of the drawn event: the two that bound it,
/// or, where none found it, that the subject was event-free at the last.
fn assessed(
    subject: &SubjectEvents,
    endpoint: &str,
    blank: &EventRecord,
    events: &[EventRecord],
    visits: &[f64],
    horizon: f64,
) -> Result<EventRecord> {
    let seen: Vec<f64> = visits
        .iter()
        .copied()
        .filter(|visit| *visit <= horizon)
        .collect();
    let event = events.first().map(|event| event.time);
    let found = event.and_then(|event| seen.iter().position(|visit| *visit >= event));
    let (time, event) = match found {
        Some(0) => (
            seen[0],
            EventKind::CensoredObservation {
                direction: CensoringDirection::Left,
                lloq: Some(seen[0]),
                uloq: None,
            },
        ),
        Some(position) => (
            seen[position],
            EventKind::CensoredObservation {
                direction: CensoringDirection::Interval,
                lloq: Some(seen[position - 1]),
                uloq: Some(seen[position]),
            },
        ),
        None => {
            let last = seen.last().copied().ok_or_else(|| {
                refuse_subject(
                    subject,
                    endpoint,
                    format!("it is never assessed by its end of follow-up {horizon}"),
                )
            })?;
            (last, right_censored(last))
        }
    };
    Ok(EventRecord {
        time,
        event,
        ..blank.clone()
    })
}

/// Puts a subject's records back in time order after a record moved (a stable sort: records at
/// one time keep their order).
fn sort_by_time(subject: &mut SubjectEvents) {
    subject.events.sort_by(|a, b| a.time.total_cmp(&b.time));
}
