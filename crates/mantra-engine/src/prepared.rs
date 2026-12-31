//! A population prepared once per run (issue #17).
//!
//! A kernel pass starts by turning its subject's records into the stream it executes: unified
//! doses lowered to boundary actions (or kept whole for a model that resolves them at execution),
//! declared-value records dropped, and the records put in step order. None of that depends on a
//! parameter, and a fit runs thousands of passes over each subject, so every pass repeated it.
//!
//! [`PreparedPopulation`] keeps a subject's streams from the first pass that builds them. A
//! driver makes one for the population it is about to evaluate many times and runs its work
//! inside [`PreparedPopulation::enter`]; the execution layer carries it to every worker
//! (`mantra_exec::with_context`), and the three functions through which every kernel obtains its
//! stream (`dose_events::events_for_execution` and its two siblings) ask it first.
//!
//! **How a pass finds its subject's streams.** By the subject's address. A `PreparedPopulation`
//! borrows the subjects it was made for, so while one exists nothing can move, change or free
//! them, and a `&SubjectEvents` whose address is one of theirs is that subject. A subject that
//! is not one of them (a clone carrying analysis probes, a truncated copy) is at another address
//! and builds its stream for the pass, as before.
//!
//! **It is a cache.** A stream read from it is the stream the pass would have built: the same
//! function builds both. `a_prepared_population_changes_no_result` runs every kind of pass with
//! and without one.

use mantra_data::SubjectEvents;
use mantra_types::Result;
use std::sync::{Arc, OnceLock};

mod columns;

pub use columns::{RecordKind, ShapeLevel, StreamColumns};

/// What is kept of one of a subject's execution streams: its records' step order, and the
/// records themselves only where they are not the subject's own.
#[derive(Debug)]
struct Kept {
    /// `None` where the subject's records are the stream as they stand: nothing to lower, nothing
    /// to drop, already in order. A stream is then read from the subject and no copy is held.
    records: Option<SubjectEvents>,
    /// Indices into the stream's records in the order a scheduler steps through them.
    order: Vec<u32>,
}

impl Kept {
    /// `built` (see [`stream`]) with its step order.
    fn new(subject: &SubjectEvents, built: Option<SubjectEvents>) -> Self {
        let order = crate::dose_events::record_step_order(built.as_ref().unwrap_or(subject));
        Self {
            records: built,
            order,
        }
    }
}

/// A subject's execution stream with its records' step order: what [`stream`] returns for one
/// pass. It reads the subject's own records where those are the stream, and the kept copy
/// otherwise.
#[derive(Debug)]
pub(crate) struct ExecutionStream<'a> {
    subject: &'a SubjectEvents,
    kept: Arc<Kept>,
}

impl<'a> ExecutionStream<'a> {
    /// `events` as a stream of its own: records that are already what a scheduler steps through.
    #[cfg(test)]
    pub(crate) fn of(events: &'a SubjectEvents) -> Self {
        Self {
            subject: events,
            kept: Arc::new(Kept::new(events, None)),
        }
    }

    pub(crate) fn order(&self) -> &[u32] {
        &self.kept.order
    }

    /// The subject's own canonical records, which the stream was built from: what a clock is
    /// resolved against (issue #303), never a lowered copy.
    pub(crate) fn source(&self) -> &'a SubjectEvents {
        self.subject
    }

    /// Whether the stream is the subject's own records, with no copy held.
    #[cfg(test)]
    pub(crate) fn is_the_subjects_records(&self) -> bool {
        self.kept.records.is_none()
    }
}

impl std::ops::Deref for ExecutionStream<'_> {
    type Target = SubjectEvents;

    fn deref(&self) -> &SubjectEvents {
        self.kept.records.as_ref().unwrap_or(self.subject)
    }
}

/// Which of a subject's execution streams: one per way a kernel asks for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamKind {
    /// Every unified dose lowered to its boundary actions.
    Lowered,
    /// Unified doses kept whole, for a model that resolves them at execution.
    Nominal,
    /// An absorption history: doses whole, declared-value records dropped.
    AbsorptionHistory,
    /// An absorption history whose intravenous doses are lowered to state actions.
    AbsorptionHistoryIvLowered,
}

const STREAM_KINDS: usize = 4;

/// The streams of the subjects of one borrowed population, each built by the first pass that
/// asks for it.
#[derive(Debug)]
struct Streams {
    /// Address of the first subject, the distance between two, and how many there are.
    first: usize,
    stride: usize,
    built: Vec<[OnceLock<Arc<Kept>>; STREAM_KINDS]>,
    /// The lowered streams as columns, built by the first lane pass that asks; `None` inside
    /// when a subject's records cannot be lowered.
    columns: OnceLock<Option<Arc<StreamColumns>>>,
}

impl Streams {
    fn of(subjects: &[SubjectEvents]) -> Self {
        Self {
            first: subjects.as_ptr() as usize,
            stride: std::mem::size_of::<SubjectEvents>(),
            built: subjects.iter().map(|_| Default::default()).collect(),
            columns: OnceLock::new(),
        }
    }

    /// The index of `subject` among the prepared subjects, if its address is one of theirs.
    fn index_of(&self, subject: &SubjectEvents) -> Option<usize> {
        let offset = (std::ptr::from_ref(subject) as usize).checked_sub(self.first)?;
        (offset % self.stride == 0 && offset / self.stride < self.built.len())
            .then_some(offset / self.stride)
    }
}

/// A population whose per-subject execution streams are built once and kept: see the module
/// documentation. Results do not depend on whether one is in force.
#[derive(Debug)]
pub struct PreparedPopulation<'a> {
    /// Held so that the subjects cannot move, change or be freed while their addresses are keys.
    subjects: &'a [SubjectEvents],
    streams: Arc<Streams>,
}

/// Subjects held with their streams for as long as their owner lives: a unit's members (issue
/// #494), which are in no population a region was opened over.
#[derive(Debug)]
pub(crate) struct OwnedPopulation {
    /// Never changed or moved, so the addresses the streams are kept by stay these subjects'.
    subjects: Box<[SubjectEvents]>,
    streams: Arc<Streams>,
}

impl OwnedPopulation {
    pub(crate) fn new(subjects: Vec<SubjectEvents>) -> Self {
        let subjects = subjects.into_boxed_slice();
        let streams = Arc::new(Streams::of(&subjects));
        Self { subjects, streams }
    }

    pub(crate) fn subjects(&self) -> &[SubjectEvents] {
        &self.subjects
    }

    /// Runs `work` with these subjects' streams available, as [`PreparedPopulation::enter`] does.
    pub(crate) fn enter<R>(&self, work: impl FnOnce() -> R) -> R {
        mantra_exec::with_context(Arc::clone(&self.streams), work)
    }
}

impl<'a> PreparedPopulation<'a> {
    pub fn new(subjects: &'a [SubjectEvents]) -> Self {
        Self {
            subjects,
            streams: Arc::new(Streams::of(subjects)),
        }
    }

    /// The subjects this was made for.
    pub fn subjects(&self) -> &'a [SubjectEvents] {
        self.subjects
    }

    /// Runs `work` with this population's streams available to every kernel pass `work` runs
    /// over one of its subjects, on this thread and on the workers of any region it opens.
    pub fn enter<R>(&self, work: impl FnOnce() -> R) -> R {
        mantra_exec::with_context(Arc::clone(&self.streams), work)
    }

    /// How many streams have been built so far: at most one per subject and kind.
    pub fn streams_built(&self) -> usize {
        self.kept().count()
    }

    /// How many of the streams built so far hold a copy of their subject's records. The others
    /// are their subject's own records and hold a step order only.
    pub fn streams_copied(&self) -> usize {
        self.kept().filter(|kept| kept.records.is_some()).count()
    }

    fn kept(&self) -> impl Iterator<Item = &Arc<Kept>> {
        self.streams
            .built
            .iter()
            .flatten()
            .filter_map(OnceLock::get)
    }
}

/// The streams in force that hold `subject`, with its index among them: the innermost prepared
/// population whose subjects include it.
fn streams_of(subject: &SubjectEvents) -> Option<(Arc<Streams>, usize)> {
    mantra_exec::find_context(|streams: &Arc<Streams>| {
        streams
            .index_of(subject)
            .map(|index| (Arc::clone(streams), index))
    })
}

/// Whether prepared streams are in force for all of `subjects`.
fn in_force(subjects: &[SubjectEvents]) -> bool {
    subjects
        .first()
        .zip(subjects.last())
        .is_none_or(|(first, last)| {
            streams_of(first).is_some_and(|(streams, _)| streams.index_of(last).is_some())
        })
}

/// The lowered columns of the prepared population in force whose subjects are exactly `subjects`,
/// built by the first call and kept as long as its streams. `None` when no such population is in
/// force, or when a subject's records cannot be lowered: a lane pass then has nothing to read,
/// and the scalar pass reports that subject's error.
pub(crate) fn columns_in_force(subjects: &[SubjectEvents]) -> Option<Arc<StreamColumns>> {
    let (streams, first) = streams_of(subjects.first()?)?;
    if first != 0 || streams.built.len() != subjects.len() {
        return None;
    }
    streams
        .columns
        .get_or_init(|| {
            let lowered = subjects
                .iter()
                .map(crate::dose_events::lowered_events)
                .collect::<Result<Vec<_>>>()
                .ok()?;
            Some(Arc::new(StreamColumns::of(
                lowered.iter().map(|stream| (&**stream, stream.order())),
            )))
        })
        .clone()
}

/// The lowered columns of the prepared population in force that holds `subject`, with its index
/// among them, where a population-level lane pass of this region has already built them
/// ([`columns_in_force`]). A pass inside one subject's task reads them here: it has the subject
/// and not the population.
pub(crate) fn columns_of(subject: &SubjectEvents) -> Option<(Arc<StreamColumns>, usize)> {
    let (streams, index) = streams_of(subject)?;
    Some((streams.columns.get()?.clone()?, index))
}

/// Runs `work` as a parallel region of `threads` threads (see `mantra_exec::scope`) over
/// `subjects`, with their prepared streams in force: those of an enclosing region over the same
/// subjects when there is one, else streams made for this region and dropped with it.
///
/// Every population-level operation opens its region here, so the outermost one (a fit, a
/// closure called on its own, one evaluation) is what a subject's streams live as long as.
pub fn region<R: Send>(
    subjects: &[SubjectEvents],
    threads: Option<usize>,
    work: impl FnOnce() -> R + Send,
) -> Result<R> {
    region_over([subjects], threads, work)
}

/// [`region`] over several populations at once, for an operation that evaluates a batch of them
/// in one region: each population not already in force gets streams for the region.
pub fn region_over<'a, R: Send>(
    populations: impl IntoIterator<Item = &'a [SubjectEvents]>,
    threads: Option<usize>,
    work: impl FnOnce() -> R + Send,
) -> Result<R> {
    let prepared: Vec<PreparedPopulation<'a>> = populations
        .into_iter()
        .filter(|subjects| !in_force(subjects))
        .map(PreparedPopulation::new)
        .collect();
    enter_all(&prepared, || mantra_exec::scope(threads, work))
}

fn enter_all<R>(prepared: &[PreparedPopulation<'_>], work: impl FnOnce() -> R) -> R {
    match prepared.split_first() {
        None => work(),
        Some((first, rest)) => first.enter(|| enter_all(rest, work)),
    }
}

/// `subject`'s stream of `kind`: the prepared one when a prepared population in force holds
/// `subject`, else `build`'s, wrapped the same way. `build` returns the stream's records, or
/// `None` where `subject`'s own records are the stream, which is then read from `subject` with no
/// copy made or kept. A failed build is returned and not kept, so the next pass fails with the
/// same error.
pub(crate) fn stream<'a>(
    subject: &'a SubjectEvents,
    kind: StreamKind,
    build: impl FnOnce() -> Result<Option<SubjectEvents>>,
) -> Result<ExecutionStream<'a>> {
    let build = || {
        #[cfg(test)]
        builds::record();
        // A covariate measurement is lowered to its covariate's observation when its document is
        // compiled (issue #212); one that reaches a kernel was never lowered, and executing it as
        // anything would drop or misread it.
        if let Some(record) = subject.events.iter().find(|record| {
            matches!(
                record.event,
                mantra_data::EventKind::CovariateMeasurement { .. }
            )
        }) {
            return Err(mantra_types::MantraError::Validation(format!(
                "subject {} source row {}: a covariate_measurement record reached execution \
unlowered; compile its event document (mantra_data::compile_event_document), which lowers it to \
an observation of its covariate",
                subject.subject.0, record.source_row
            )));
        }
        // A unit's record list is its own record and then its members' (issue #494): no kernel runs
        // it as one subject.
        if let (Some(first), Some(last)) = (subject.events.first(), subject.events.last()) {
            if first.subject != last.subject {
                return Err(mantra_types::MantraError::Unsupported(format!(
                    "{} has the records of several subjects ({} and {} among them), which are \
scored one by one, and this pass runs the records of one",
                    subject.subject.0, first.subject.0, last.subject.0
                )));
            }
        }
        Ok(Arc::new(Kept::new(subject, build()?)))
    };
    let kept = match streams_of(subject) {
        Some((streams, index)) => {
            let slot = &streams.built[index][kind as usize];
            match slot.get() {
                Some(kept) => Arc::clone(kept),
                // Two passes over one subject may build at once; both built the same stream.
                None => Arc::clone(slot.get_or_init({
                    let kept = build()?;
                    || kept
                })),
            }
        }
        None => build()?,
    };
    Ok(ExecutionStream { subject, kept })
}

/// How many streams the calling thread has built, for the tests of this module. The engine's
/// lowering counter is process-wide and other tests running beside these raise it.
#[cfg(test)]
mod builds {
    use std::cell::Cell;

    thread_local! {
        static BUILT: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn record() {
        BUILT.with(|built| built.set(built.get() + 1));
    }

    /// The streams `work` built on this thread.
    pub(super) fn during<R>(work: impl FnOnce() -> R) -> (R, usize) {
        let before = BUILT.with(Cell::get);
        let out = work();
        (out, BUILT.with(Cell::get) - before)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::step_test_support::pass_bits;
    use mantra_data::SegmentedPopulation;
    use mantra_model::ExecutableModelPlan;

    fn fixture(model: &[u8], events: &[u8]) -> (ExecutableModelPlan, SegmentedPopulation) {
        let plan = mantra_model::load_model_package(model)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let population = mantra_data::compile_event_document(
            &mantra_data::load_event_document(events).unwrap().document,
        )
        .unwrap();
        let plan = crate::covariates::bind_series_backed_covariates(plan, &population.declarations)
            .unwrap();
        (plan, population)
    }

    macro_rules! case {
        ($model:literal, $events:literal) => {
            (
                $model,
                fixture(
                    include_bytes!(concat!("../../../", $model)),
                    include_bytes!(concat!("../../../", $events)),
                ),
            )
        };
    }

    /// One population per kind of stream a kernel asks for: lowered doses, doses resolved at
    /// execution, an absorption history, and one with intravenous doses lowered beside it.
    fn cases() -> Vec<(&'static str, (ExecutableModelPlan, SegmentedPopulation))> {
        vec![
            case!(
                "validation/basic/fixtures/simple_initial.model.json",
                "validation/basic/fixtures/simple_population.events.json"
            ),
            case!(
                "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.model.json",
                "validation/state_dependent_dosing/fixtures/iv_state_dependent_dose.events.json"
            ),
            case!(
                "fixtures/mammillary_k0ka_linked.model.json",
                "fixtures/mammillary_k0ka.events.json"
            ),
            case!(
                "fixtures/mammillary_multi_route_absorption.model.json",
                "fixtures/mammillary_multi_route.events.json"
            ),
        ]
    }

    /// Every pass over every subject, each subject under its own covariates.
    fn all_passes(
        plan: &ExecutableModelPlan,
        subjects: &[SubjectEvents],
    ) -> Vec<Vec<(String, Vec<u64>)>> {
        subjects
            .iter()
            .map(|subject| {
                let bound = crate::covariates::bind_subject_covariates(plan, subject).unwrap();
                let plan = bound.as_ref().unwrap_or(plan);
                let eta: Vec<f64> = (0..plan.eta_dimension())
                    .map(|i| 0.07 * (i as f64 + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                pass_bits(plan, subject, &eta)
            })
            .collect()
    }

    /// Issue #17: a prepared population is a cache. Every pass over every subject returns the
    /// same bits with one in force as without, on a first round that builds the streams and on a
    /// second that reads them; and with one in force a subject's stream is built once where each
    /// pass built its own.
    #[test]
    fn a_prepared_population_changes_no_result() {
        let mut kinds_met = std::collections::BTreeSet::new();
        for (name, (plan, population)) in cases() {
            let subjects = &population.subjects;
            let (unprepared, built_per_pass) = builds::during(|| all_passes(&plan, subjects));
            let prepared = PreparedPopulation::new(subjects);
            let ((first, second), built_once) = builds::during(|| {
                prepared.enter(|| (all_passes(&plan, subjects), all_passes(&plan, subjects)))
            });
            assert_eq!(
                first, unprepared,
                "{name}: the round that builds the streams"
            );
            assert_eq!(second, unprepared, "{name}: the round that reads them");
            // One build per subject and kind, however many passes read it. Control: without a
            // prepared population one round built many times that.
            assert_eq!(built_once, prepared.streams_built(), "{name}");
            assert!(prepared.streams_built() >= subjects.len(), "{name}");
            assert!(
                built_per_pass > 5 * built_once,
                "{name}: {built_per_pass} builds per round unprepared, {built_once} prepared"
            );
            for (index, slots) in prepared.streams.built.iter().enumerate() {
                for (kind, slot) in slots.iter().enumerate() {
                    if slot.get().is_some() {
                        kinds_met.insert(kind);
                    }
                }
                assert!(
                    slots.iter().any(|slot| slot.get().is_some()),
                    "{name}: subject {index}"
                );
            }
        }
        // Every kind of stream a kernel asks for was built and read back by some case.
        assert_eq!(kinds_met.len(), STREAM_KINDS);
    }

    /// Issue #17: a subject whose records are already the stream a kernel asks for (nothing to
    /// lower, nothing to drop, in order) is read where it stands. Prepared, it keeps a step order
    /// and no copy of its records, and every pass returns the bits it returns from a copy.
    #[test]
    fn records_that_are_already_the_stream_are_read_from_the_subject() {
        let mut cases = cases();

        // A lowered stream. An event document's doses are unified records, which have to be
        // lowered, so the subjects that are their own lowered stream are those a caller holds as
        // boundary actions in order: here, each subject's lowered stream as a subject.
        let (name, (plan, population)) = cases.remove(0);
        let unified = &population.subjects;
        let from_copies = all_passes(&plan, unified);
        let lowered: Vec<SubjectEvents> = unified
            .iter()
            .map(|subject| mantra_data::lower_doses_for_execution(subject).unwrap())
            .collect();
        let prepared = PreparedPopulation::new(&lowered);
        prepared.enter(|| {
            assert_eq!(all_passes(&plan, &lowered), from_copies, "{name}: building");
            assert_eq!(all_passes(&plan, &lowered), from_copies, "{name}: reading");
            for subject in &lowered {
                let stream = crate::dose_events::lowered_events(subject).unwrap();
                assert!(std::ptr::eq(&*stream, subject), "{name}");
                assert!(stream.is_the_subjects_records(), "{name}");
            }
        });
        assert_eq!(prepared.streams_built(), lowered.len(), "{name}");
        assert_eq!(prepared.streams_copied(), 0, "{name}");
        // A pass with no prepared population reads the subject too.
        let stream = crate::dose_events::lowered_events(&lowered[0]).unwrap();
        assert!(std::ptr::eq(&*stream, &lowered[0]), "{name}");

        // Control: the same records out of order are not their stream. Each subject keeps a copy
        // in order, and its passes are the ordered subject's.
        let mut reversed = lowered.clone();
        for subject in &mut reversed {
            subject.events.reverse();
        }
        let prepared = PreparedPopulation::new(&reversed);
        prepared.enter(|| {
            assert_eq!(
                all_passes(&plan, &reversed),
                from_copies,
                "{name}: building"
            );
            assert_eq!(all_passes(&plan, &reversed), from_copies, "{name}: reading");
            let stream = crate::dose_events::lowered_events(&reversed[0]).unwrap();
            assert!(!std::ptr::eq(&*stream, &reversed[0]), "{name}");
            assert_eq!(stream.events, lowered[0].events, "{name}");
        });
        assert_eq!(prepared.streams_copied(), reversed.len(), "{name}");

        // Control: and the unified doses those records were lowered from keep their copies.
        let prepared = PreparedPopulation::new(unified);
        prepared.enter(|| all_passes(&plan, unified));
        assert_eq!(prepared.streams_built(), unified.len(), "{name}");
        assert_eq!(prepared.streams_copied(), unified.len(), "{name}");

        // The streams that keep a dose whole. A model that resolves doses at execution, and a
        // kernel that reads an absorption history, step through the document's own records, so a
        // subject with no declared-value record is that stream as it stands; its lowered stream
        // is still a copy.
        let (name, (plan, population)) = cases.remove(0);
        in_place(name, &plan, &population.subjects, &|subject| {
            crate::dose_events::events_for_execution(&plan, subject).unwrap()
        });
        let (name, (plan, population)) = cases.remove(0);
        in_place(name, &plan, &population.subjects, &|subject| {
            crate::dose_events::absorption_history_events(&plan, subject, false).unwrap()
        });
    }

    /// Holds a prepared population of unified doses to keeping no copy for the stream `whole`
    /// asks for, to keeping one for a lowered stream, and to the passes of an unprepared one.
    fn in_place(
        name: &str,
        plan: &ExecutableModelPlan,
        subjects: &[SubjectEvents],
        whole: &dyn for<'s> Fn(&'s SubjectEvents) -> ExecutionStream<'s>,
    ) {
        let unprepared = all_passes(plan, subjects);
        let prepared = PreparedPopulation::new(subjects);
        prepared.enter(|| {
            assert_eq!(all_passes(plan, subjects), unprepared, "{name}: building");
            assert_eq!(all_passes(plan, subjects), unprepared, "{name}: reading");
            let copied = prepared.streams_copied();
            for subject in subjects {
                let stream = whole(subject);
                assert!(std::ptr::eq(&*stream, subject), "{name}");
                assert!(stream.is_the_subjects_records(), "{name}");
            }
            assert_eq!(prepared.streams_copied(), copied, "{name}");
            for subject in subjects {
                let lowered = crate::dose_events::lowered_events(subject).unwrap();
                assert!(!lowered.is_the_subjects_records(), "{name}");
            }
        });

        // Control: a subject with a record the stream leaves out is not its stream. Its copy is
        // the subject's records without that one, and its passes are those of the subject
        // without it.
        let mut marked = subjects[0].clone();
        let last = marked.events.last().unwrap().clone();
        marked.events.push(mantra_data::EventRecord {
            source_row: last.source_row + 1,
            endpoint: None,
            event: mantra_data::EventKind::SeriesEvent {
                series: "a series no rule reads".into(),
                value: None,
                missing: None,
            },
            ..last
        });
        let stream = whole(&marked);
        assert!(!stream.is_the_subjects_records(), "{name}");
        assert_eq!(stream.events, subjects[0].events, "{name}");
        assert_eq!(
            all_passes(plan, std::slice::from_ref(&marked)),
            unprepared[..1],
            "{name}"
        );
    }

    /// A stream is found by its subject's address, never by its identifier. A copy of a prepared
    /// subject with a record removed has the subject's identifier and another address: a pass
    /// over it executes the copy's records, not the stream kept for the original.
    #[test]
    fn a_copy_of_a_prepared_subject_is_not_served_the_originals_stream() {
        let (_, (plan, population)) = cases().remove(0);
        let subjects = &population.subjects;
        let prepared = PreparedPopulation::new(subjects);
        prepared.enter(|| {
            let original = all_passes(&plan, &subjects[..1]);
            let mut shortened = subjects[0].clone();
            let dropped = shortened
                .events
                .iter()
                .rposition(|record| {
                    matches!(record.event, mantra_data::EventKind::Observation { .. })
                })
                .unwrap();
            shortened.events.remove(dropped);
            assert_eq!(shortened.subject, subjects[0].subject);
            let copy = all_passes(&plan, std::slice::from_ref(&shortened));
            // One observation fewer in every pass: the copy's own stream was executed.
            let predictions = |passes: &[Vec<(String, Vec<u64>)>]| {
                passes[0]
                    .iter()
                    .find(|(label, _)| label == "value")
                    .unwrap()
                    .1
                    .len()
            };
            assert_eq!(predictions(&copy) + 1, predictions(&original));
            // And the original, read again after the copy, is unchanged.
            assert_eq!(all_passes(&plan, &subjects[..1]), original);
        });
    }

    /// A region over a population inside a prepared population of the same subjects reads that
    /// population's streams, on every worker: they are built there, once per subject, and the
    /// region makes none of its own.
    #[test]
    fn a_region_reads_the_streams_already_in_force_on_every_worker() {
        let (name, (plan, population)) = cases().remove(0);
        let subjects = &population.subjects;
        let alone = all_passes(&plan, subjects);
        let round = |subjects: &[SubjectEvents]| {
            region(subjects, Some(4), || {
                mantra_exec::map(mantra_exec::Axis::Subject, subjects, |subject| {
                    all_passes(&plan, std::slice::from_ref(subject)).remove(0)
                })
            })
            .unwrap()
        };
        let outer = PreparedPopulation::new(subjects);
        let (first, second) = outer.enter(|| (round(subjects), round(subjects)));
        assert_eq!(first, alone, "{name}");
        assert_eq!(second, alone, "{name}");
        assert_eq!(
            outer.streams_built(),
            subjects.len(),
            "{name}: one stream per subject"
        );
        // Control: regions over a copy of the population do not find these streams (the copy's
        // subjects are at other addresses) and make their own, leaving this population's unbuilt.
        let copy = subjects.to_vec();
        let apart = PreparedPopulation::new(subjects);
        let over_the_copy = apart.enter(|| round(&copy));
        assert_eq!(over_the_copy, alone, "{name}");
        assert_eq!(apart.streams_built(), 0, "{name}");
    }
}
