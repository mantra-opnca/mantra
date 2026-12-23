//! Live progress of long work (issue #76): what a library reports at its semantic commit points,
//! for a frontend that renders it.
//!
//! An [`Observer`] is a task context (see the crate documentation): a caller installs one with
//! [`observe`], and the commit points below it read it with [`iteration`] and [`counter`]. Nothing
//! a run computes reads it back, so a result, a seed, a trace and a failure count are the same
//! with an observer, without one, and at every thread count. A library caller that installs none
//! pays one thread-local lookup per commit point, made outside any loop over subjects or records.
//!
//! An observer sees *outer* progress only:
//!
//! * an optimizer's finalized iteration, with the values its trace stores, under the loop its
//!   caller names ([`named_loop`], issue #417);
//! * a population search's generations, the stop of each run and each polish fit
//!   ([`SearchEvent`], issue #417), and a named stage of a long library call ([`stage`]);
//! * the tasks of an outer axis ([`map_outer`](crate::map_outer) counts them itself), and of the
//!   few serial or flattened loops that are the long part of a command (Monte Carlo replicates,
//!   uncertainty draws, simulated subjects).
//!
//! A task of an outer axis runs nested: what it reports is dropped, so the replicate fits of a
//! design search say how many replicates are done, not a stream of interleaved iterations.
//!
//! An observer's methods are called from worker threads. They must not block, lock a stream or
//! format text there: an implementation records the latest value and lets its own thread render it.

use crate::{find_any_context, with_context, Axis};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// What a progress count counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unit {
    /// A task of an outer axis, or of a serial loop over the same thing (a Monte Carlo replicate,
    /// an uncertainty draw).
    Axis(Axis),
    /// One subject of one replicate of a stochastic simulation.
    SimulatedSubject,
    /// One subject of one parameter draw of a derived-metric computation.
    MetricSubject,
    /// A stage of an importance-sampling schedule.
    SirIteration,
    /// A screening candidate whose evaluation recorded a failure (issue #50); its attempts and
    /// completions are the candidate axis's own count.
    FailedCandidate,
    /// An iteration of a stage whose iterates have no objective of the fit's to report (SAEM,
    /// importance-sampling EM, the variational stage).
    StageIteration,
}

impl Unit {
    /// Every unit, in a fixed order an observer can index a table by ([`Unit::index`]).
    pub const ALL: [Unit; 16] = [
        Unit::Axis(Axis::Subject),
        Unit::Axis(Axis::Group),
        Unit::Axis(Axis::Occasion),
        Unit::Axis(Axis::Node),
        Unit::Axis(Axis::Class),
        Unit::Axis(Axis::Replicate),
        Unit::Axis(Axis::Draw),
        Unit::Axis(Axis::Candidate),
        Unit::Axis(Axis::Point),
        Unit::Axis(Axis::Record),
        Unit::Axis(Axis::Chain),
        Unit::SimulatedSubject,
        Unit::MetricSubject,
        Unit::SirIteration,
        Unit::FailedCandidate,
        Unit::StageIteration,
    ];

    pub const fn index(self) -> usize {
        match self {
            Unit::Axis(axis) => axis.index(),
            Unit::SimulatedSubject => 11,
            Unit::MetricSubject => 12,
            Unit::SirIteration => 13,
            Unit::FailedCandidate => 14,
            Unit::StageIteration => 15,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Unit::Axis(axis) => axis.name(),
            Unit::SimulatedSubject => "simulated_subject",
            Unit::MetricSubject => "metric_subject",
            Unit::SirIteration => "sir_iteration",
            Unit::FailedCandidate => "failed_candidate",
            Unit::StageIteration => "stage_iteration",
        }
    }
}

/// Which loop an [`IterationSnapshot`] is an iteration of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loop {
    /// An outer iteration of a population fit.
    Fit,
    /// An iteration of a design or decision search on a manifold.
    DesignSearch,
    /// An iteration of a calibration fit of a deterministic model (issue #417: `mantra qsp fit`).
    CalibrationFit,
    /// An iteration of a nuisance model's fit (issue #417: `mantra causal-er`).
    NuisanceFit,
}

impl Loop {
    pub const fn name(self) -> &'static str {
        match self {
            Loop::Fit => "outer_iteration",
            Loop::DesignSearch => "design_iteration",
            Loop::CalibrationFit => "calibration_iteration",
            Loop::NuisanceFit => "nuisance_iteration",
        }
    }
}

/// The loop a shared optimizer core reports its iterations as, named by its caller.
struct NamedLoop(Loop);

/// Runs `work` with the iterations a shared core reports (`mantra-fit`'s `rtr_core`) named `kind`
/// (issue #417): a calibration fit says it is one, not a design search.
pub fn named_loop<R>(kind: Loop, work: impl FnOnce() -> R) -> R {
    with_context(Arc::new(NamedLoop(kind)), work)
}

/// The loop the calling task's caller named, or `default`.
pub fn loop_named_or(default: Loop) -> Loop {
    crate::context::<NamedLoop>().map_or(default, |named| named.0)
}

/// A milestone of a population search (issue #417). Rare beside the candidates it summarizes: a
/// generation, a run's end, a polish fit's start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SearchEvent<'a> {
    /// A generation of a run: its restart (0 for the first run), its index within the run, its
    /// best finite value and the search's best so far (`NAN` where there is none), and how many
    /// of its candidates were finite and how many failed.
    Generation {
        restart: usize,
        generation: usize,
        best: f64,
        best_ever: f64,
        finite: usize,
        failed: usize,
    },
    /// A run of the search stopped, on the stop test the search report names.
    RunStopped { restart: usize, reason: &'a str },
    /// The polish fit of representative `index` (from 0) of `of` starts.
    Polish { index: usize, of: usize },
}

/// One finalized iteration, as its trace stores it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IterationSnapshot<'a> {
    pub iteration: usize,
    pub objective: f64,
    pub gradient_norm: f64,
    pub step: f64,
    pub trust_region_radius: Option<f64>,
    /// Why no step was accepted, by the trace's own name for the reason; `None` when one was.
    pub rejection: Option<&'static str>,
    /// The trace's (already truncated) detail of a rejected candidate.
    pub rejection_detail: Option<&'a str>,
}

/// Receives the progress of the work it is installed for. See the module documentation for the
/// rules an implementation keeps.
pub trait Observer: Send + Sync {
    /// An iteration of `kind` was finalized.
    fn iteration(&self, kind: Loop, snapshot: &IterationSnapshot<'_>);
    /// `completed` tasks of `unit` are done, of `total` when the total is known.
    fn advance(&self, unit: Unit, completed: usize, total: Option<usize>);
    /// An attempt of an iteration of `kind` is about to start (issue #86). Called at the top of
    /// each attempted iteration of a fit loop, so an observer that timestamps it separates the
    /// setup before the first attempt from the attempts themselves. The default does nothing, and
    /// a loop's result never depends on it.
    fn attempt_started(&self, _kind: Loop) {}

    /// A population search's milestone (issue #417). The default ignores it.
    fn search(&self, _event: &SearchEvent<'_>) {}

    /// A library call names the stage of its work it starts (issue #417: a calibration's
    /// objective, search, polishes, re-check and uncertainty). The default ignores it.
    fn stage(&self, _name: &'static str) {}
}

struct Installed(Arc<dyn Observer>);

/// Marks the work of one task of an outer axis, whose own progress is not reported.
struct Nested;

/// Runs `work` with `observer` receiving its progress.
pub fn observe<R>(observer: Arc<dyn Observer>, work: impl FnOnce() -> R) -> R {
    with_context(Arc::new(Installed(observer)), work)
}

/// The observer the calling task reports to: the innermost one installed, unless a task of an
/// outer axis started inside it.
fn observer() -> Option<Arc<dyn Observer>> {
    find_any_context(|value| {
        if value.is::<Nested>() {
            Some(None)
        } else {
            value
                .downcast_ref::<Installed>()
                .map(|installed| Some(Arc::clone(&installed.0)))
        }
    })
    .flatten()
}

/// Reports a finalized iteration of `kind` to the observer of the calling task, if any.
pub fn iteration(kind: Loop, snapshot: &IterationSnapshot<'_>) {
    if let Some(observer) = observer() {
        observer.iteration(kind, snapshot);
    }
}

/// Reports that an attempted iteration of `kind` is about to start to the observer of the calling
/// task, if any (issue #86).
pub fn attempt_started(kind: Loop) {
    if let Some(observer) = observer() {
        observer.attempt_started(kind);
    }
}

/// Reports a population search's milestone to the observer of the calling task, if any.
pub fn search(event: &SearchEvent<'_>) {
    if let Some(observer) = observer() {
        observer.search(event);
    }
}

/// Reports that the calling task's library work starts the stage `name`, if an observer listens.
pub fn stage(name: &'static str) {
    if let Some(observer) = observer() {
        observer.stage(name);
    }
}

/// A count of completed tasks of one unit, shared by the threads that run them. Look it up once,
/// before the loop; [`Counter::tick`] is then one atomic add when an observer is installed and
/// nothing when none is.
pub struct Counter {
    observer: Option<Arc<dyn Observer>>,
    unit: Unit,
    total: Option<usize>,
    done: AtomicUsize,
}

impl Counter {
    /// True when an observer receives this count.
    pub fn is_observed(&self) -> bool {
        self.observer.is_some()
    }

    /// One more task is done.
    pub fn tick(&self) {
        if let Some(observer) = &self.observer {
            let completed = self.done.fetch_add(1, Ordering::Relaxed) + 1;
            observer.advance(self.unit, completed, self.total);
        }
    }
}

/// A [`Counter`] of `unit` tasks, `total` of them when known, reporting to the observer of the
/// calling task. Reports that none are done yet.
pub fn counter(unit: Unit, total: Option<usize>) -> Counter {
    let observer = observer();
    if let Some(observer) = &observer {
        observer.advance(unit, 0, total);
    }
    Counter {
        observer,
        unit,
        total,
        done: AtomicUsize::new(0),
    }
}

/// Runs one task of an outer axis, or of a serial loop that counts its tasks itself: what `work`
/// reports is dropped.
pub fn nested<R>(work: impl FnOnce() -> R) -> R {
    with_context(Arc::new(Nested), work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Recorder {
        iterations: Mutex<Vec<usize>>,
        advances: Mutex<Vec<(Unit, usize, Option<usize>)>>,
    }

    impl Observer for Recorder {
        fn iteration(&self, _: Loop, snapshot: &IterationSnapshot<'_>) {
            self.iterations.lock().unwrap().push(snapshot.iteration);
        }
        fn advance(&self, unit: Unit, completed: usize, total: Option<usize>) {
            self.advances.lock().unwrap().push((unit, completed, total));
        }
    }

    fn snapshot(iteration: usize) -> IterationSnapshot<'static> {
        IterationSnapshot {
            iteration,
            objective: 1.0,
            gradient_norm: 0.5,
            step: 0.1,
            trust_region_radius: None,
            rejection: None,
            rejection_detail: None,
        }
    }

    /// An observer that overrides nothing but the two required methods: the attempt start is a
    /// default no-op for it (issue #86).
    #[test]
    fn an_attempt_start_reaches_an_observer_that_asks_for_it_and_no_other() {
        #[derive(Default)]
        struct Timed(Mutex<usize>);
        impl Observer for Timed {
            fn iteration(&self, _: Loop, _: &IterationSnapshot<'_>) {}
            fn advance(&self, _: Unit, _: usize, _: Option<usize>) {}
            fn attempt_started(&self, kind: Loop) {
                assert_eq!(kind, Loop::Fit);
                *self.0.lock().unwrap() += 1;
            }
        }
        attempt_started(Loop::Fit); // no observer: nothing happens
        let timed = Arc::new(Timed::default());
        observe(timed.clone(), || {
            attempt_started(Loop::Fit);
            attempt_started(Loop::Fit);
        });
        assert_eq!(*timed.0.lock().unwrap(), 2);
        // The default does nothing and is not a report of an iteration.
        let recorder = Arc::new(Recorder::default());
        observe(recorder.clone(), || attempt_started(Loop::Fit));
        assert!(recorder.iterations.lock().unwrap().is_empty());
        // An outer axis's tasks do not report attempts either.
        let nested = Arc::new(Timed::default());
        observe(nested.clone(), || {
            nested_work();
        });
        assert_eq!(*nested.0.lock().unwrap(), 0);
    }

    fn nested_work() {
        crate::progress::nested(|| attempt_started(Loop::Fit));
    }

    #[test]
    fn a_named_loop_reaches_the_core_it_calls_and_the_default_stays_outside() {
        assert_eq!(super::loop_named_or(Loop::DesignSearch), Loop::DesignSearch);
        let inside = super::named_loop(Loop::CalibrationFit, || {
            // A task of an outer axis started inside the call is named too.
            crate::map_outer(Axis::Candidate, Some(2), 3, |_| {
                super::loop_named_or(Loop::DesignSearch)
            })
            .unwrap()
        });
        assert_eq!(inside, vec![Loop::CalibrationFit; 3]);
        assert_eq!(super::loop_named_or(Loop::DesignSearch), Loop::DesignSearch);
        assert_eq!(Loop::CalibrationFit.name(), "calibration_iteration");
        assert_eq!(Loop::NuisanceFit.name(), "nuisance_iteration");
    }

    #[test]
    fn nothing_is_reported_without_an_observer() {
        iteration(Loop::Fit, &snapshot(0));
        let count = counter(Unit::Axis(Axis::Replicate), Some(3));
        assert!(!count.is_observed());
        count.tick();
    }

    #[test]
    fn an_outer_axis_counts_its_tasks_and_silences_what_they_report() {
        let recorder = Arc::new(Recorder::default());
        let values = observe(recorder.clone(), || {
            iteration(Loop::Fit, &snapshot(7));
            crate::map_outer(Axis::Replicate, Some(3), 5, |index| {
                // A replicate fit's iteration: nested, so dropped.
                iteration(Loop::Fit, &snapshot(100 + index));
                index * 2
            })
            .unwrap()
        });
        assert_eq!(values, vec![0, 2, 4, 6, 8]);
        assert_eq!(*recorder.iterations.lock().unwrap(), vec![7]);
        let advances = recorder.advances.lock().unwrap();
        // The opening zero, then one tick per task; the completed counts are 1..=5 in some order.
        assert_eq!(advances[0], (Unit::Axis(Axis::Replicate), 0, Some(5)));
        let mut completed: Vec<usize> = advances[1..].iter().map(|a| a.1).collect();
        completed.sort_unstable();
        assert_eq!(completed, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn an_observer_installed_inside_a_task_is_heard() {
        let outer = Arc::new(Recorder::default());
        let inner = Arc::new(Recorder::default());
        observe(outer.clone(), || {
            crate::map_outer(Axis::Replicate, Some(1), 1, |_| {
                observe(inner.clone(), || iteration(Loop::Fit, &snapshot(3)))
            })
            .unwrap()
        });
        assert!(outer.iterations.lock().unwrap().is_empty());
        assert_eq!(*inner.iterations.lock().unwrap(), vec![3]);
    }
}
