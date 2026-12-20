//! A population's lowered streams as flat columns, and the shapes its subjects share (issue #17).
//!
//! A kernel that runs several subjects in lanes, or on a device, reads columns: one array per
//! field, every subject's records end to end, and an offset per subject. [`StreamColumns`] is
//! that view of the statically lowered streams a [`PreparedPopulation`] holds. It carries what a
//! closed-form kernel's step and a likelihood branch on and compute with: when, what kind of
//! record, for which endpoint, and the record's numbers. A field that is not a number (a reset's
//! compartments, an exclusion's reason, an aggregate's summary statistics) is not a column; a
//! reader that needs one reads the record the row came from.
//!
//! Subjects can share a lane only as far as their streams agree, at three levels
//! ([`ShapeLevel`]). [`StreamColumns::buckets`] groups the subjects at each.

use std::collections::BTreeMap;

use mantra_data::{CensoringDirection, DoseAdministration, EventKind, SubjectEvents};
use mantra_types::{Result, SemanticId};

use super::PreparedPopulation;

/// What a lowered record is, as far as control flow goes. The censoring direction is part of it:
/// each direction is a different branch of the likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RecordKind {
    Dose,
    SeriesEvent,
    CovariateValue,
    Reset,
    /// A subject's declared state start (issue #303).
    StateStart,
    BolusDose,
    ExtravascularDose,
    InfusionStart,
    InfusionStop,
    OccasionSwitch,
    AnalysisProbe,
    Observation,
    CensoredLeft,
    CensoredRight,
    CensoredInterval,
    AggregateObservation,
    MissingObservation,
    ExcludedObservation,
    /// The start and stop of a constant-rate extravascular input, which a kernel routes to a
    /// depot and not to the compartment an intravenous infusion enters.
    ExtravascularInfusionStart,
    ExtravascularInfusionStop,
    /// A covariate measurement a document carries (issue #212); a compiled population holds its
    /// lowered observation instead, so a stream never contains one.
    CovariateMeasurement,
}

impl RecordKind {
    pub fn of(event: &EventKind) -> Self {
        match event {
            EventKind::Dose { .. } => Self::Dose,
            EventKind::SeriesEvent { .. } => Self::SeriesEvent,
            EventKind::CovariateValue { .. } | EventKind::CalendarOrigin { .. } => {
                Self::CovariateValue
            }
            EventKind::Reset { .. } => Self::Reset,
            EventKind::StateStart { .. } => Self::StateStart,
            EventKind::BolusDose { .. } => Self::BolusDose,
            EventKind::ExtravascularDose { .. } => Self::ExtravascularDose,
            EventKind::InfusionStart { administration, .. } => match administration {
                DoseAdministration::Iv => Self::InfusionStart,
                DoseAdministration::Extravascular => Self::ExtravascularInfusionStart,
            },
            EventKind::InfusionStop { administration, .. } => match administration {
                DoseAdministration::Iv => Self::InfusionStop,
                DoseAdministration::Extravascular => Self::ExtravascularInfusionStop,
            },
            EventKind::OccasionSwitch { .. } => Self::OccasionSwitch,
            EventKind::AnalysisProbe { .. } => Self::AnalysisProbe,
            EventKind::Observation { .. } => Self::Observation,
            EventKind::CensoredObservation { direction, .. } => match direction {
                CensoringDirection::Left => Self::CensoredLeft,
                CensoringDirection::Right => Self::CensoredRight,
                CensoringDirection::Interval => Self::CensoredInterval,
            },
            EventKind::AggregateObservation { .. } => Self::AggregateObservation,
            EventKind::MissingObservation => Self::MissingObservation,
            EventKind::ExcludedObservation { .. } => Self::ExcludedObservation,
            EventKind::CovariateMeasurement { .. } => Self::CovariateMeasurement,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Dose => "dose",
            Self::SeriesEvent => "series_event",
            Self::CovariateValue => "covariate_value",
            Self::Reset => "reset",
            Self::StateStart => "state_start",
            Self::BolusDose => "bolus_dose",
            Self::ExtravascularDose => "extravascular_dose",
            Self::InfusionStart => "infusion_start",
            Self::InfusionStop => "infusion_stop",
            Self::OccasionSwitch => "occasion_switch",
            Self::AnalysisProbe => "analysis_probe",
            Self::Observation => "observation",
            Self::CensoredLeft => "censored_left",
            Self::CensoredRight => "censored_right",
            Self::CensoredInterval => "censored_interval",
            Self::AggregateObservation => "aggregate_observation",
            Self::MissingObservation => "missing_observation",
            Self::ExcludedObservation => "excluded_observation",
            Self::ExtravascularInfusionStart => "extravascular_infusion_start",
            Self::ExtravascularInfusionStop => "extravascular_infusion_stop",
            Self::CovariateMeasurement => "covariate_measurement",
        }
    }
}

/// The numbers of one record: its amount, rate or observed value, and its censoring limits. A
/// number the record does not have is NaN.
fn numbers(event: &EventKind) -> (f64, f64, f64) {
    let or_nan = |value: &Option<f64>| value.unwrap_or(f64::NAN);
    match event {
        EventKind::BolusDose { amount } | EventKind::ExtravascularDose { amount } => {
            (*amount, f64::NAN, f64::NAN)
        }
        EventKind::InfusionStart { rate, .. } | EventKind::InfusionStop { rate, .. } => {
            (*rate, f64::NAN, f64::NAN)
        }
        EventKind::Observation { value } => (*value, f64::NAN, f64::NAN),
        EventKind::CensoredObservation { lloq, uloq, .. } => (f64::NAN, or_nan(lloq), or_nan(uloq)),
        EventKind::AggregateObservation {
            value, lloq, uloq, ..
        } => (or_nan(value), or_nan(lloq), or_nan(uloq)),
        EventKind::ExcludedObservation { value, .. }
        | EventKind::CovariateMeasurement { value, .. } => (or_nan(value), f64::NAN, f64::NAN),
        EventKind::Dose { amount, .. } => (or_nan(amount), f64::NAN, f64::NAN),
        EventKind::SeriesEvent { .. }
        | EventKind::CovariateValue { .. }
        | EventKind::CalendarOrigin { .. }
        | EventKind::Reset { .. }
        | EventKind::StateStart { .. }
        | EventKind::OccasionSwitch { .. }
        | EventKind::AnalysisProbe { .. }
        | EventKind::MissingObservation => (f64::NAN, f64::NAN, f64::NAN),
    }
}

/// How far two subjects' streams must agree to sit in one bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeLevel {
    /// The same time, kind and endpoint at every record: lanes share one time grid.
    Exact,
    /// The same kind and endpoint at every record: lanes share control flow over the records
    /// and carry their own times.
    Topology,
    /// The same number of records: lanes share the trip count and carry everything else.
    Length,
}

/// The lowered streams of a population, one array per field. Record `r` of subject `s` is row
/// `offsets[s] + r`, in the stream's own record order.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamColumns {
    /// One more entry than subjects: the rows of subject `s` are `offsets[s]..offsets[s + 1]`.
    pub offsets: Vec<u32>,
    pub time: Vec<f64>,
    /// The record's declared order at its time, zero for none.
    pub order: Vec<i32>,
    pub source_row: Vec<u32>,
    pub kind: Vec<RecordKind>,
    /// One more than the record's index in `endpoints`; zero for a record that names none.
    pub endpoint: Vec<u32>,
    /// The endpoints the population's records name, in order of first appearance.
    pub endpoints: Vec<SemanticId>,
    /// The amount of a dose, the rate of an infusion boundary, the value of an observation.
    pub value: Vec<f64>,
    /// The lower and upper censoring limits of a censored or aggregate record.
    pub lloq: Vec<f64>,
    pub uloq: Vec<f64>,
    /// For the rows of each subject, the stream index of the record a scheduler steps to first,
    /// second, and so on.
    pub step_order: Vec<u32>,
}

impl StreamColumns {
    /// The columns of one subject's lowered stream, which its caller already holds: nothing is
    /// lowered here, so a pass inside a region that prepared the subject's stream reads that one.
    pub(crate) fn of_stream(stream: &super::ExecutionStream<'_>) -> Self {
        Self::of(std::iter::once((&**stream, stream.order())))
    }

    /// The columns of `streams`, one lowered stream per subject in population order.
    pub(super) fn of<'a>(streams: impl Iterator<Item = (&'a SubjectEvents, &'a [u32])>) -> Self {
        let mut columns = Self {
            offsets: vec![0],
            time: Vec::new(),
            order: Vec::new(),
            source_row: Vec::new(),
            kind: Vec::new(),
            endpoint: Vec::new(),
            endpoints: Vec::new(),
            value: Vec::new(),
            lloq: Vec::new(),
            uloq: Vec::new(),
            step_order: Vec::new(),
        };
        for (stream, step_order) in streams {
            for record in &stream.events {
                let endpoint = match &record.endpoint {
                    None => 0,
                    Some(id) => {
                        let index = columns
                            .endpoints
                            .iter()
                            .position(|known| known == id)
                            .unwrap_or_else(|| {
                                columns.endpoints.push(id.clone());
                                columns.endpoints.len() - 1
                            });
                        index as u32 + 1
                    }
                };
                let (value, lloq, uloq) = numbers(&record.event);
                columns.time.push(record.time);
                columns.order.push(record.order.unwrap_or(0));
                columns.source_row.push(record.source_row as u32);
                columns.kind.push(RecordKind::of(&record.event));
                columns.endpoint.push(endpoint);
                columns.value.push(value);
                columns.lloq.push(lloq);
                columns.uloq.push(uloq);
            }
            columns.step_order.extend_from_slice(step_order);
            columns.offsets.push(columns.time.len() as u32);
        }
        columns
    }

    pub fn subjects(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The rows of subject `subject`.
    pub fn rows(&self, subject: usize) -> std::ops::Range<usize> {
        self.offsets[subject] as usize..self.offsets[subject + 1] as usize
    }

    /// The subjects grouped by the shape of their streams at `level`: each bucket holds the
    /// indices of subjects that agree, in population order, and the buckets are in order of
    /// their first subject.
    pub fn buckets(&self, level: ShapeLevel) -> Vec<Vec<u32>> {
        let mut index_of: BTreeMap<Vec<u64>, usize> = BTreeMap::new();
        let mut buckets: Vec<Vec<u32>> = Vec::new();
        for subject in 0..self.subjects() {
            let rows = self.rows(subject);
            let mut key = vec![rows.len() as u64];
            if level != ShapeLevel::Length {
                for row in rows {
                    key.push(u64::from(self.endpoint[row]) << 8 | self.kind[row] as u64);
                    if level == ShapeLevel::Exact {
                        key.push(self.time[row].to_bits());
                    }
                }
            }
            let bucket = *index_of.entry(key).or_insert_with(|| {
                buckets.push(Vec::new());
                buckets.len() - 1
            });
            buckets[bucket].push(subject as u32);
        }
        buckets
    }
}

impl PreparedPopulation<'_> {
    /// The statically lowered streams of every subject as flat columns, building the streams
    /// this population does not hold yet. The first subject whose records cannot be lowered is
    /// the error.
    pub fn lowered_columns(&self) -> Result<StreamColumns> {
        let streams = self.enter(|| {
            self.subjects()
                .iter()
                .map(crate::dose_events::lowered_events)
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(StreamColumns::of(
            streams.iter().map(|stream| (&**stream, stream.order())),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dose_events::{reference_schedule, EventScheduler, Slot};
    use crate::prepared::ExecutionStream;
    use mantra_data::{DoseAdministration, EventRecord, SegmentedPopulation};
    use mantra_model::ForwardValue;
    use mantra_types::SubjectId;

    fn population(events: &[u8]) -> SegmentedPopulation {
        mantra_data::compile_event_document(
            &mantra_data::load_event_document(events).unwrap().document,
        )
        .unwrap()
    }

    /// Populations whose lowered streams hold, between them, finite doses lowered to infusion
    /// boundaries, censored and aggregate records, resets, and records that name an endpoint.
    fn populations() -> Vec<(&'static str, SegmentedPopulation)> {
        macro_rules! case {
            ($path:literal) => {
                (
                    $path,
                    population(include_bytes!(concat!("../../../../", $path))),
                )
            };
        }
        vec![
            case!("validation/basic/fixtures/simple_population.events.json"),
            case!("fixtures/mammillary_two_compartment.events.json"),
            case!("fixtures/mammillary_three_compartment.events.json"),
            case!("fixtures/one_compartment_iv_initial_state.events.json"),
            case!("validation/multi_endpoint/fixtures/parent_metabolite_two_endpoint.population.events.json"),
            case!("validation/mbma/fixtures/biomarker_meta_analysis.events.json"),
        ]
    }

    /// The same number, or both NaN.
    fn same(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
    }

    /// Issue #17: the columns are the lowered streams. Row by row they hold each record's time,
    /// declared order, source row, kind, endpoint and numbers, read here from the record by a
    /// match of this test's own; and each subject's step order is the order in which a scheduler
    /// that pushes every record through a heap steps through the stream.
    #[test]
    fn the_columns_hold_every_lowered_record_field_for_field() {
        let model = mantra_model::load_model_package(include_bytes!(
            "../../../../fixtures/one_compartment_oral.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let mut kinds = std::collections::BTreeSet::new();
        let mut named_endpoints = 0;
        for (name, population) in populations() {
            let columns = PreparedPopulation::new(&population.subjects)
                .lowered_columns()
                .unwrap();
            assert_eq!(columns.subjects(), population.subjects.len(), "{name}");
            for (index, subject) in population.subjects.iter().enumerate() {
                let lowered = mantra_data::lower_doses_for_execution(subject).unwrap();
                let rows = columns.rows(index);
                assert_eq!(rows.len(), lowered.events.len(), "{name}, subject {index}");
                for (row, record) in rows.clone().zip(&lowered.events) {
                    let at = format!("{name}, subject {index}, row {row}");
                    assert_eq!(columns.time[row].to_bits(), record.time.to_bits(), "{at}");
                    assert_eq!(columns.order[row], record.order.unwrap_or(0), "{at}");
                    assert_eq!(columns.source_row[row] as usize, record.source_row, "{at}");
                    assert_eq!(columns.kind[row], RecordKind::of(&record.event), "{at}");
                    let endpoint = columns.endpoint[row]
                        .checked_sub(1)
                        .map(|endpoint| &columns.endpoints[endpoint as usize]);
                    assert_eq!(endpoint, record.endpoint.as_ref(), "{at}");
                    named_endpoints += usize::from(endpoint.is_some());
                    let nan = f64::NAN;
                    let (value, lloq, uloq) = match &record.event {
                        EventKind::BolusDose { amount } => (*amount, nan, nan),
                        EventKind::ExtravascularDose { amount } => (*amount, nan, nan),
                        EventKind::InfusionStart { rate, .. } => (*rate, nan, nan),
                        EventKind::InfusionStop { rate, .. } => (*rate, nan, nan),
                        EventKind::Observation { value } => (*value, nan, nan),
                        EventKind::CensoredObservation { lloq, uloq, .. } => {
                            (nan, lloq.unwrap_or(nan), uloq.unwrap_or(nan))
                        }
                        EventKind::AggregateObservation {
                            value, lloq, uloq, ..
                        } => (
                            value.unwrap_or(nan),
                            lloq.unwrap_or(nan),
                            uloq.unwrap_or(nan),
                        ),
                        EventKind::ExcludedObservation { value, .. } => {
                            (value.unwrap_or(nan), nan, nan)
                        }
                        _ => (nan, nan, nan),
                    };
                    assert!(same(columns.value[row], value), "{at}");
                    assert!(same(columns.lloq[row], lloq), "{at}");
                    assert!(same(columns.uloq[row], uloq), "{at}");
                    kinds.insert(columns.kind[row]);
                }
                // The step order against the scheduler that sorts nothing: every record through
                // a heap.
                let stream = ExecutionStream::of(&lowered);
                let heap_order: Vec<usize> = reference_schedule::with(|| {
                    let mut scheduler = EventScheduler::<ForwardValue>::for_groups(&model, &stream);
                    std::iter::from_fn(|| scheduler.pop())
                        .map(|step| match step.slot {
                            Slot::Record(record) | Slot::Deferred(record) => stream
                                .events
                                .iter()
                                .position(|candidate| std::ptr::eq(candidate, record))
                                .unwrap(),
                            Slot::Action(_) => unreachable!("nothing is queued without a loop"),
                        })
                        .collect()
                });
                let step_order: Vec<usize> = columns.step_order[rows]
                    .iter()
                    .map(|index| *index as usize)
                    .collect();
                assert_eq!(step_order, heap_order, "{name}, subject {index}");
            }
        }
        // Control: the cases reach the kinds whose numbers sit in different fields, and records
        // that name an endpoint, so no column was compared only where it is NaN or zero.
        for kind in [
            RecordKind::BolusDose,
            RecordKind::InfusionStart,
            RecordKind::InfusionStop,
            RecordKind::Observation,
            RecordKind::CensoredLeft,
            RecordKind::AggregateObservation,
            RecordKind::Reset,
        ] {
            assert!(
                kinds.contains(&kind),
                "no case holds a {} record",
                kind.name()
            );
        }
        assert!(named_endpoints > 0);
    }

    fn subject(id: &str, records: &[(f64, EventKind)]) -> SubjectEvents {
        SubjectEvents {
            subject: SubjectId(id.into()),
            events: records
                .iter()
                .enumerate()
                .map(|(row, (time, event))| EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: SubjectId(id.into()),
                    time: *time,
                    order: None,
                    source_row: row,
                    event: event.clone(),
                })
                .collect(),
        }
    }

    /// Subjects share a bucket exactly as far as their streams agree. Five subjects built so that
    /// each level separates a different pair: two with the same records at the same times, a
    /// third with the same kinds at other times, a fourth of the same length with another kind,
    /// and a fifth that is longer.
    #[test]
    fn buckets_group_subjects_by_what_their_streams_share() {
        let bolus = EventKind::BolusDose { amount: 100.0 };
        let observe = |value| EventKind::Observation { value };
        let start = EventKind::InfusionStart {
            rate: 5.0,
            administration: DoseAdministration::Iv,
        };
        let subjects = vec![
            subject(
                "a",
                &[
                    (0.0, bolus.clone()),
                    (1.0, observe(1.0)),
                    (2.0, observe(2.0)),
                ],
            ),
            // Other amounts and values, the same times and kinds: data, not shape.
            subject(
                "b",
                &[
                    (0.0, EventKind::BolusDose { amount: 7.0 }),
                    (1.0, observe(9.0)),
                    (2.0, observe(8.0)),
                ],
            ),
            subject(
                "c",
                &[
                    (0.0, bolus.clone()),
                    (1.5, observe(1.0)),
                    (2.0, observe(2.0)),
                ],
            ),
            subject(
                "d",
                &[(0.0, start), (1.0, observe(1.0)), (2.0, observe(2.0))],
            ),
            subject(
                "e",
                &[
                    (0.0, bolus),
                    (1.0, observe(1.0)),
                    (2.0, observe(2.0)),
                    (3.0, observe(3.0)),
                ],
            ),
        ];
        let columns = PreparedPopulation::new(&subjects)
            .lowered_columns()
            .unwrap();
        assert_eq!(
            columns.buckets(ShapeLevel::Exact),
            [vec![0, 1], vec![2], vec![3], vec![4]]
        );
        assert_eq!(
            columns.buckets(ShapeLevel::Topology),
            [vec![0, 1, 2], vec![3], vec![4]]
        );
        assert_eq!(
            columns.buckets(ShapeLevel::Length),
            [vec![0, 1, 2, 3], vec![4]]
        );
    }

    /// On real populations each level refines the next, and every subject is in one bucket.
    #[test]
    fn each_shape_level_refines_the_next() {
        for (name, population) in populations() {
            let columns = PreparedPopulation::new(&population.subjects)
                .lowered_columns()
                .unwrap();
            let bucket_of = |level| {
                let mut of = vec![usize::MAX; columns.subjects()];
                for (bucket, members) in columns.buckets(level).iter().enumerate() {
                    for member in members {
                        assert_eq!(of[*member as usize], usize::MAX, "{name}: in two buckets");
                        of[*member as usize] = bucket;
                    }
                }
                assert!(of.iter().all(|bucket| *bucket != usize::MAX), "{name}");
                of
            };
            let (exact, topology, length) = (
                bucket_of(ShapeLevel::Exact),
                bucket_of(ShapeLevel::Topology),
                bucket_of(ShapeLevel::Length),
            );
            for left in 0..columns.subjects() {
                for right in 0..left {
                    if exact[left] == exact[right] {
                        assert_eq!(topology[left], topology[right], "{name}");
                    }
                    if topology[left] == topology[right] {
                        assert_eq!(length[left], length[right], "{name}");
                    }
                    assert_eq!(
                        length[left] == length[right],
                        columns.rows(left).len() == columns.rows(right).len(),
                        "{name}"
                    );
                }
            }
        }
    }
}
