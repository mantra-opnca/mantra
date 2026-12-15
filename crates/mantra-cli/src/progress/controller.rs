//! What status a run emits and when (issue #76): the rate limiter, the coalescer and the phase
//! rules, as a pure function of the messages it is given and the time they arrive. It formats no
//! text and owns no stream; the reporter thread drives it and renders what it returns.

use super::event::{EventKind, Level, Metrics, ProgressEvent, SearchState, Status};
use super::options::Verbosity;
use std::collections::BTreeMap;
use std::time::Duration;

/// At `normal`, the warning summary shows this many distinct messages; at `verbose`, this many.
const NORMAL_REPRESENTATIVES: usize = 1;
const VERBOSE_REPRESENTATIVES: usize = 5;

/// A run's lifecycle, said by the command code: bounded by the command's phase graph, never by
/// the size of its data.
#[derive(Debug, Clone, PartialEq)]
pub enum Lifecycle {
    PhaseStarted {
        name: String,
        information_kind: Option<String>,
        settings: BTreeMap<String, String>,
    },
    PhaseCompleted {
        name: String,
    },
    Warning(String),
    Artifact(String),
    Finished(Outcome),
}

/// How the run ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Completed,
    /// The result was written and records these captured failures.
    Partial(BTreeMap<String, u64>),
    Failed(String),
}

/// The latest coalescible state, as the producers left it.
#[derive(Debug, Clone, PartialEq)]
pub enum Snapshot {
    Iteration {
        unit: &'static str,
        iteration: usize,
        metrics: Metrics,
        rejection: Option<&'static str>,
        rejection_detail: Option<String>,
    },
    Progress {
        unit: &'static str,
        completed: usize,
        total: Option<usize>,
    },
    /// A population search's latest generation (issue #417).
    Generation(SearchState),
}

struct OpenPhase {
    name: String,
    /// Not yet emitted: a phase that ends inside its first interval with nothing to say is not.
    pending: Option<ProgressEvent>,
    started_at: Duration,
    warned: bool,
}

pub struct Controller {
    command: String,
    verbosity: Verbosity,
    interval: Duration,
    /// Under `quiet`, a structured stream still receives the `run_failed` event.
    failure_in_quiet: bool,
    sequence: u64,
    last_snapshot_at: Duration,
    phase: Option<OpenPhase>,
    warnings: BTreeMap<String, u64>,
    finished: bool,
}

impl Controller {
    pub fn new(
        command: &str,
        verbosity: Verbosity,
        interval: Duration,
        failure_in_quiet: bool,
    ) -> Self {
        Self {
            command: command.to_string(),
            verbosity,
            interval,
            failure_in_quiet,
            sequence: 0,
            last_snapshot_at: Duration::ZERO,
            phase: None,
            warnings: BTreeMap::new(),
            finished: false,
        }
    }

    fn shows(&self, level: Level) -> bool {
        match self.verbosity {
            Verbosity::Quiet => level == Level::Quiet,
            Verbosity::Normal => level <= Level::Normal,
            Verbosity::Verbose => true,
        }
    }

    fn event(&self, kind: EventKind, level: Level, status: Status) -> ProgressEvent {
        let mut event = ProgressEvent::new(kind, level, status, &self.command);
        event.phase = self.phase.as_ref().map(|phase| phase.name.clone());
        event
    }

    /// Numbers and times `event`, when the verbosity shows it.
    fn emit(&mut self, mut event: ProgressEvent, now: Duration, out: &mut Vec<ProgressEvent>) {
        if !self.shows(event.level) {
            return;
        }
        event.sequence = self.sequence;
        event.elapsed_ms = now.as_millis() as u64;
        self.sequence += 1;
        out.push(event);
    }

    /// The run started, at the controller's time zero.
    pub fn start(
        &mut self,
        started_unix_ms: u64,
        settings: BTreeMap<String, String>,
    ) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        let mut event = self.event(EventKind::RunStarted, Level::Normal, Status::Running);
        event.started_unix_ms = Some(started_unix_ms);
        if self.verbosity == Verbosity::Verbose && !settings.is_empty() {
            event.settings = Some(settings);
        }
        self.emit(event, Duration::ZERO, &mut out);
        out
    }

    fn flush_pending_phase(&mut self, now: Duration, out: &mut Vec<ProgressEvent>) {
        if let Some(pending) = self.phase.as_mut().and_then(|phase| phase.pending.take()) {
            self.emit(pending, now, out);
        }
    }

    fn complete_phase(&mut self, now: Duration, out: &mut Vec<ProgressEvent>) {
        let Some(phase) = self.phase.as_ref() else {
            return;
        };
        let quiet_and_quick = phase.pending.is_some() && !phase.warned;
        let started_at = phase.started_at;
        if !quiet_and_quick {
            self.flush_pending_phase(now, out);
            let mut event = self.event(EventKind::PhaseCompleted, Level::Normal, Status::Running);
            event.message = Some(format_seconds(now.saturating_sub(started_at)));
            self.emit(event, now, out);
        }
        self.phase = None;
    }

    /// A lifecycle message arrived: emitted at once, never delayed by the interval.
    pub fn lifecycle(&mut self, now: Duration, message: Lifecycle) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        match message {
            Lifecycle::PhaseStarted {
                name,
                information_kind,
                settings,
            } => {
                self.complete_phase(now, &mut out);
                let mut event = ProgressEvent::new(
                    EventKind::PhaseStarted,
                    Level::Normal,
                    Status::Running,
                    &self.command,
                );
                event.phase = Some(name.clone());
                event.information_kind = information_kind;
                if self.verbosity == Verbosity::Verbose && !settings.is_empty() {
                    event.settings = Some(settings);
                }
                let verbose = self.verbosity == Verbosity::Verbose;
                self.phase = Some(OpenPhase {
                    name,
                    pending: (!verbose).then(|| event.clone()),
                    started_at: now,
                    warned: false,
                });
                if verbose {
                    self.emit(event, now, &mut out);
                }
            }
            Lifecycle::PhaseCompleted { name } => {
                if self.phase.as_ref().is_some_and(|phase| phase.name == name) {
                    self.complete_phase(now, &mut out);
                }
            }
            Lifecycle::Warning(message) => {
                if let Some(phase) = self.phase.as_mut() {
                    phase.warned = true;
                }
                *self.warnings.entry(message).or_insert(0) += 1;
            }
            Lifecycle::Artifact(path) => {
                let mut event =
                    self.event(EventKind::ArtifactWritten, Level::Verbose, Status::Running);
                event.path = Some(path);
                self.emit(event, now, &mut out);
            }
            Lifecycle::Finished(outcome) => {
                self.complete_phase(now, &mut out);
                if !self.warnings.is_empty() {
                    let shown = if self.verbosity == Verbosity::Verbose {
                        VERBOSE_REPRESENTATIVES
                    } else {
                        NORMAL_REPRESENTATIVES
                    };
                    let total: u64 = self.warnings.values().sum();
                    let distinct = self.warnings.len() as u64;
                    let mut event =
                        self.event(EventKind::WarningSummary, Level::Normal, Status::Running);
                    event.counts = Some(BTreeMap::from([
                        ("warnings".to_string(), total),
                        ("distinct".to_string(), distinct),
                        (
                            "suppressed".to_string(),
                            distinct.saturating_sub(shown as u64),
                        ),
                    ]));
                    event.representatives =
                        Some(self.warnings.keys().take(shown).cloned().collect());
                    self.emit(event, now, &mut out);
                }
                let event = match outcome {
                    Outcome::Completed => {
                        self.event(EventKind::RunCompleted, Level::Normal, Status::Completed)
                    }
                    Outcome::Partial(counts) => {
                        let mut event =
                            self.event(EventKind::RunPartial, Level::Normal, Status::Partial);
                        event.counts = Some(counts);
                        event
                    }
                    Outcome::Failed(message) => {
                        let level = if self.failure_in_quiet {
                            Level::Quiet
                        } else {
                            Level::Normal
                        };
                        let mut event = self.event(EventKind::RunFailed, level, Status::Failed);
                        event.message = Some(message);
                        event
                    }
                };
                self.emit(event, now, &mut out);
                self.finished = true;
            }
        }
        out
    }

    /// True when a periodic snapshot may be emitted now.
    pub fn snapshot_due(&self, now: Duration) -> bool {
        !self.finished
            && self.shows(Level::Normal)
            && now.saturating_sub(self.last_snapshot_at) >= self.interval
    }

    /// The interval passed: a pending phase that has run for an interval is announced.
    pub fn tick(&mut self, now: Duration) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        if self.phase.as_ref().is_some_and(|phase| {
            phase.pending.is_some() && now.saturating_sub(phase.started_at) >= self.interval
        }) {
            self.flush_pending_phase(now, &mut out);
        }
        out
    }

    /// The latest snapshot, which replaced `coalesced` earlier updates. Call only when
    /// [`Controller::snapshot_due`].
    pub fn snapshot(
        &mut self,
        now: Duration,
        snapshot: Snapshot,
        coalesced: u64,
    ) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        self.flush_pending_phase(now, &mut out);
        let event = match snapshot {
            Snapshot::Iteration {
                unit,
                iteration,
                metrics,
                rejection,
                rejection_detail,
            } => {
                let mut event = self.event(EventKind::FitIteration, Level::Normal, Status::Running);
                event.unit = Some(unit.to_string());
                event.completed = Some(iteration as u64);
                event.metrics = Some(metrics);
                if self.verbosity == Verbosity::Verbose {
                    event.rejection = rejection.map(str::to_string);
                    event.message = rejection_detail;
                }
                event
            }
            Snapshot::Progress {
                unit,
                completed,
                total,
            } => {
                let mut event = self.event(EventKind::Progress, Level::Normal, Status::Running);
                event.unit = Some(unit.to_string());
                event.completed = Some(completed as u64);
                event.total = total.map(|total| total as u64);
                event
            }
            Snapshot::Generation(search) => {
                let mut event =
                    self.event(EventKind::SearchGeneration, Level::Normal, Status::Running);
                event.search = Some(search);
                event
            }
        };
        let mut event = event;
        event.coalesced = (coalesced > 0).then_some(coalesced);
        self.emit(event, now, &mut out);
        self.last_snapshot_at = now;
        out
    }
}

impl Controller {
    /// A population search's run stop or polish, or a library stage (issue #417): emitted at
    /// once, inside the open phase.
    pub fn milestone(&mut self, now: Duration, milestone: Milestone) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.flush_pending_phase(now, &mut out);
        let event = match milestone {
            Milestone::RunStopped { restart, reason } => {
                let mut event =
                    self.event(EventKind::SearchStopped, Level::Normal, Status::Running);
                event.search = Some(SearchState {
                    restart: Some(restart),
                    ..SearchState::default()
                });
                event.message = Some(reason);
                event
            }
            Milestone::Polish { index, of } => {
                let mut event =
                    self.event(EventKind::PolishStarted, Level::Normal, Status::Running);
                event.search = Some(SearchState {
                    polish: Some(index + 1),
                    polishes: Some(of),
                    ..SearchState::default()
                });
                event
            }
            Milestone::Stage(name) => {
                let mut event = self.event(EventKind::StageStarted, Level::Normal, Status::Running);
                event.stage = Some(name.to_string());
                event
            }
        };
        self.emit(event, now, &mut out);
        out
    }
}

/// A rare event a producer sends the reporter (issue #417).
#[derive(Debug, Clone, PartialEq)]
pub enum Milestone {
    RunStopped { restart: u64, reason: String },
    Polish { index: u64, of: u64 },
    Stage(&'static str),
}

/// `0.4s`, `12.3s`, `4m 05s`.
pub fn format_seconds(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs_f64();
    if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else {
        let whole = elapsed.as_secs();
        format!("{}m {:02}s", whole / 60, whole % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERVAL: Duration = Duration::from_secs(2);

    fn at(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn progress(completed: usize) -> Snapshot {
        Snapshot::Progress {
            unit: "replicate",
            completed,
            total: Some(10),
        }
    }

    fn phase(name: &str) -> Lifecycle {
        Lifecycle::PhaseStarted {
            name: name.into(),
            information_kind: None,
            settings: BTreeMap::new(),
        }
    }

    fn kinds(events: &[ProgressEvent]) -> Vec<EventKind> {
        events.iter().map(|event| event.event).collect()
    }

    /// Drives a controller the way the reporter does, with a fake clock: `updates[i]` is the time
    /// of a producer update; the reporter wakes every 100 ms.
    fn drive(controller: &mut Controller, updates: &[u64], until: u64) -> Vec<ProgressEvent> {
        let mut out = Vec::new();
        let mut pending: Option<(usize, u64)> = None;
        let mut index = 0;
        for now in (0..=until).step_by(100) {
            while index < updates.len() && updates[index] <= now {
                pending = Some((index + 1, pending.map_or(0, |(_, replaced)| replaced + 1)));
                index += 1;
            }
            out.extend(controller.tick(at(now)));
            if controller.snapshot_due(at(now)) {
                if let Some((completed, replaced)) = pending.take() {
                    out.extend(controller.snapshot(at(now), progress(completed), replaced));
                }
            }
        }
        out
    }

    #[test]
    fn snapshots_are_coalesced_to_one_per_interval() {
        let mut controller = Controller::new("fit", Verbosity::Normal, INTERVAL, false);
        // Fifty updates in the first 4.9 s.
        let updates: Vec<u64> = (0..50).map(|i| i * 98).collect();
        let events = drive(&mut controller, &updates, 5000);
        let times: Vec<u64> = events.iter().map(|event| event.elapsed_ms).collect();
        assert_eq!(times, vec![2000, 4000], "one snapshot per 2 s interval");
        let coalesced: u64 = events.iter().map(|e| e.coalesced.unwrap_or(0)).sum();
        // Every update is either emitted or counted as coalesced.
        let emitted_through = events.last().unwrap().completed.unwrap();
        assert_eq!(coalesced + events.len() as u64, emitted_through);
        // Sequence numbers are consecutive: a coalesced update takes none.
        let sequences: Vec<u64> = events.iter().map(|event| event.sequence).collect();
        assert_eq!(sequences, vec![0, 1]);
    }

    #[test]
    fn nothing_new_emits_nothing() {
        let mut controller = Controller::new("fit", Verbosity::Normal, INTERVAL, false);
        assert!(drive(&mut controller, &[], 10_000).is_empty());
    }

    #[test]
    fn lifecycle_events_are_not_delayed_and_a_quick_quiet_phase_is_not_said() {
        let mut controller = Controller::new("fit", Verbosity::Normal, INTERVAL, false);
        let mut events = controller.start(0, BTreeMap::new());
        events.extend(controller.lifecycle(at(10), phase("load")));
        events.extend(controller.lifecycle(
            at(50),
            Lifecycle::PhaseCompleted {
                name: "load".into(),
            },
        ));
        events.extend(controller.lifecycle(at(60), phase("fit")));
        events.extend(controller.tick(at(2100)));
        events.extend(controller.lifecycle(at(2500), Lifecycle::Finished(Outcome::Completed)));
        assert_eq!(
            kinds(&events),
            vec![
                EventKind::RunStarted,
                EventKind::PhaseStarted,
                EventKind::PhaseCompleted,
                EventKind::RunCompleted
            ]
        );
        assert_eq!(events[1].phase.as_deref(), Some("fit"));
        assert_eq!(events[3].elapsed_ms, 2500);
        // A quick phase that warned is said.
        let mut controller = Controller::new("fit", Verbosity::Normal, INTERVAL, false);
        controller.lifecycle(at(0), phase("compile"));
        controller.lifecycle(at(1), Lifecycle::Warning("a notice".into()));
        let events = controller.lifecycle(
            at(2),
            Lifecycle::PhaseCompleted {
                name: "compile".into(),
            },
        );
        assert_eq!(
            kinds(&events),
            vec![EventKind::PhaseStarted, EventKind::PhaseCompleted]
        );
    }

    #[test]
    fn warnings_are_counted_with_bounded_representatives() {
        for (verbosity, shown) in [(Verbosity::Normal, 1), (Verbosity::Verbose, 5)] {
            let mut controller = Controller::new("sir", verbosity, INTERVAL, false);
            for index in 0..40 {
                controller.lifecycle(at(1), Lifecycle::Warning(format!("class {}", index % 8)));
            }
            let events = controller.lifecycle(at(2), Lifecycle::Finished(Outcome::Completed));
            let summary = &events[0];
            assert_eq!(summary.event, EventKind::WarningSummary);
            let counts = summary.counts.as_ref().unwrap();
            assert_eq!(counts["warnings"], 40);
            assert_eq!(counts["distinct"], 8);
            assert_eq!(counts["suppressed"], 8 - shown as u64);
            assert_eq!(summary.representatives.as_ref().unwrap().len(), shown);
        }
    }

    #[test]
    fn quiet_says_nothing_but_a_structured_failure() {
        for failure_in_quiet in [false, true] {
            let mut controller =
                Controller::new("fit", Verbosity::Quiet, INTERVAL, failure_in_quiet);
            let mut events = controller.start(0, BTreeMap::new());
            events.extend(controller.lifecycle(at(0), phase("fit")));
            events.extend(controller.lifecycle(at(1), Lifecycle::Warning("w".into())));
            assert!(!controller.snapshot_due(at(10_000)));
            events.extend(controller.lifecycle(
                at(3000),
                Lifecycle::Finished(Outcome::Failed("boom".into())),
            ));
            let expected = if failure_in_quiet {
                vec![EventKind::RunFailed]
            } else {
                vec![]
            };
            assert_eq!(kinds(&events), expected);
        }
    }

    #[test]
    fn a_partial_run_names_its_failure_counts_and_nothing_follows_the_end() {
        let mut controller = Controller::new("simulate", Verbosity::Normal, INTERVAL, false);
        let counts = BTreeMap::from([("failed_simulation_tasks".to_string(), 3)]);
        let events =
            controller.lifecycle(at(5), Lifecycle::Finished(Outcome::Partial(counts.clone())));
        assert_eq!(events[0].status, Status::Partial);
        assert_eq!(events[0].counts.as_ref(), Some(&counts));
        assert!(controller.lifecycle(at(6), phase("late")).is_empty());
        assert!(!controller.snapshot_due(at(100_000)));
    }

    #[test]
    fn verbose_adds_settings_artifacts_and_rejections() {
        let mut controller = Controller::new("fit", Verbosity::Verbose, INTERVAL, false);
        let settings = BTreeMap::from([("optimizer".to_string(), "rtr".to_string())]);
        let started = controller.start(0, settings.clone());
        assert_eq!(started[0].settings.as_ref(), Some(&settings));
        let events = controller.lifecycle(at(1), phase("fit"));
        assert_eq!(
            kinds(&events),
            vec![EventKind::PhaseStarted],
            "verbose says a phase at once"
        );
        let events = controller.snapshot(
            at(2000),
            Snapshot::Iteration {
                unit: "outer_iteration",
                iteration: 4,
                metrics: Metrics {
                    objective: Some(128.44),
                    ..Metrics::default()
                },
                rejection: Some("poor-model-agreement"),
                rejection_detail: Some("rho 0.0".into()),
            },
            1,
        );
        assert_eq!(events[0].rejection.as_deref(), Some("poor-model-agreement"));
        assert_eq!(events[0].coalesced, Some(1));
        let artifact = controller.lifecycle(at(3000), Lifecycle::Artifact("out.json".into()));
        assert_eq!(artifact[0].path.as_deref(), Some("out.json"));
        // At `normal` neither appears.
        let mut normal = Controller::new("fit", Verbosity::Normal, INTERVAL, false);
        assert!(normal
            .start(0, settings)
            .iter()
            .all(|event| event.settings.is_none()));
        assert!(normal
            .lifecycle(at(1), Lifecycle::Artifact("out.json".into()))
            .is_empty());
    }
}
