//! The reporter of one invocation (issue #76): the producer-side state library code writes
//! through [`mantra_exec::progress::Observer`], and the one thread that turns it into lines.
//!
//! Producers never block, lock a stream or format text: a count is a few atomic stores, an
//! iteration replaces the latest one under a `try_lock` (a contended update is coalesced), and a
//! lifecycle message is a `try_send` into a small bounded queue. Memory is O(1) in subjects,
//! records, iterations, candidates and replicates. Only the reporter thread writes, and the first
//! failed write turns status off for the rest of the run without touching its result.
//!
//! The same thread keeps the run's status snapshot (issue #417, `snapshot.rs`) where the run keeps
//! one, whether status is shown or not: a run with no status and no snapshot starts no thread.

use super::controller::{Controller, Lifecycle, Milestone, Outcome, Snapshot};
use super::event::{Metrics, SearchState};
use super::options::{ProgressFormat, Verbosity};
use super::render::{self, Line, Style};
use super::resolve::{Resolved, Sink};
use super::snapshot::{self, SnapshotWriter};
use crate::bundle::RunBundleStatus;
use mantra_api::exec::progress::{IterationSnapshot, Loop, Observer, SearchEvent, Unit};
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Lifecycle messages a stalled sink lets queue before more are dropped.
const LIFECYCLE_QUEUE: usize = 256;
/// Search milestones and stages queued between two wake-ups before more are dropped.
const MILESTONE_QUEUE: usize = 64;
/// How often the reporter thread wakes when nothing arrives.
const POLL: Duration = Duration::from_millis(50);
/// How long the end of a run waits for the reporter to write its last lines.
const FINISH_WAIT: Duration = Duration::from_secs(2);
const UNKNOWN_TOTAL: usize = usize::MAX;

struct UnitSlot {
    completed: AtomicUsize,
    total: AtomicUsize,
    stamp: AtomicU64,
}

struct IterationState {
    unit: &'static str,
    iteration: usize,
    metrics: Metrics,
    rejection: Option<&'static str>,
    rejection_detail: Option<String>,
}

/// What producers write: the latest value of each count and of the iteration.
pub struct Shared {
    verbose: bool,
    /// Every producer update, emitted or coalesced.
    updates: AtomicU64,
    units: [UnitSlot; Unit::ALL.len()],
    iteration: Mutex<Option<IterationState>>,
    iteration_stamp: AtomicU64,
    /// A population search's latest generation (issue #417), coalesced like an iteration.
    generation: Mutex<Option<SearchState>>,
    generation_stamp: AtomicU64,
    /// Rare producer events: a search run's stop, a polish, a stage.
    milestones: SyncSender<Milestone>,
}

impl Shared {
    fn new(verbose: bool, milestones: SyncSender<Milestone>) -> Self {
        Self {
            verbose,
            updates: AtomicU64::new(0),
            units: std::array::from_fn(|_| UnitSlot {
                completed: AtomicUsize::new(0),
                total: AtomicUsize::new(UNKNOWN_TOTAL),
                stamp: AtomicU64::new(0),
            }),
            iteration: Mutex::new(None),
            iteration_stamp: AtomicU64::new(0),
            generation: Mutex::new(None),
            generation_stamp: AtomicU64::new(0),
            milestones,
        }
    }

    /// The most recent update since `taken`, and how many it replaced.
    fn take(&self, taken: &mut u64) -> Option<(Snapshot, u64)> {
        let updates = self.updates.load(Ordering::Acquire);
        if updates == *taken {
            return None;
        }
        let coalesced = updates - *taken - 1;
        let previous = *taken;
        *taken = updates;
        let (index, unit_stamp) = self
            .units
            .iter()
            .enumerate()
            .map(|(index, slot)| (index, slot.stamp.load(Ordering::Acquire)))
            .max_by_key(|&(_, stamp)| stamp)?;
        let iteration_stamp = self.iteration_stamp.load(Ordering::Acquire);
        let generation_stamp = self.generation_stamp.load(Ordering::Acquire);
        // A generation not yet shown wins over the candidate counts that followed it (issue
        // #417): it is rare, and says more than the next generation's first candidates.
        if generation_stamp > previous {
            if let Ok(slot) = self.generation.lock() {
                if let Some(state) = slot.as_ref() {
                    return Some((Snapshot::Generation(state.clone()), coalesced));
                }
            }
        }
        if iteration_stamp > unit_stamp {
            if let Ok(slot) = self.iteration.lock() {
                if let Some(state) = slot.as_ref() {
                    return Some((
                        Snapshot::Iteration {
                            unit: state.unit,
                            iteration: state.iteration,
                            metrics: state.metrics.clone(),
                            rejection: state.rejection,
                            rejection_detail: state.rejection_detail.clone(),
                        },
                        coalesced,
                    ));
                }
            }
        }
        if unit_stamp == 0 {
            return None;
        }
        let slot = &self.units[index];
        let total = slot.total.load(Ordering::Relaxed);
        Some((
            Snapshot::Progress {
                unit: Unit::ALL[index].name(),
                completed: slot.completed.load(Ordering::Relaxed),
                total: (total != UNKNOWN_TOTAL).then_some(total),
            },
            coalesced,
        ))
    }
}

impl Observer for Shared {
    fn iteration(&self, kind: Loop, snapshot: &IterationSnapshot<'_>) {
        let stamp = self.updates.fetch_add(1, Ordering::AcqRel) + 1;
        // Contended: the reporter is reading the previous one, and this update is coalesced.
        if let Ok(mut slot) = self.iteration.try_lock() {
            *slot = Some(IterationState {
                unit: kind.name(),
                iteration: snapshot.iteration,
                metrics: Metrics {
                    objective: Metrics::finite(snapshot.objective),
                    gradient_norm: Metrics::finite(snapshot.gradient_norm),
                    step: Metrics::finite(snapshot.step),
                    trust_region_radius: snapshot.trust_region_radius.and_then(Metrics::finite),
                },
                rejection: snapshot.rejection,
                rejection_detail: if self.verbose {
                    snapshot.rejection_detail.map(str::to_string)
                } else {
                    None
                },
            });
            self.iteration_stamp.store(stamp, Ordering::Release);
        }
    }

    fn advance(&self, unit: Unit, completed: usize, total: Option<usize>) {
        let slot = &self.units[unit.index()];
        // Tasks finish out of order; a fresh count starts from zero.
        if completed == 0 {
            slot.completed.store(0, Ordering::Relaxed);
        } else {
            slot.completed.fetch_max(completed, Ordering::Relaxed);
        }
        slot.total
            .store(total.unwrap_or(UNKNOWN_TOTAL), Ordering::Relaxed);
        let stamp = self.updates.fetch_add(1, Ordering::AcqRel) + 1;
        slot.stamp.fetch_max(stamp, Ordering::AcqRel);
    }

    fn search(&self, event: &SearchEvent<'_>) {
        match *event {
            SearchEvent::Generation {
                restart,
                generation,
                best,
                best_ever,
                finite,
                failed,
            } => {
                let stamp = self.updates.fetch_add(1, Ordering::AcqRel) + 1;
                // Contended: the reporter is reading the previous one, and this one is coalesced.
                if let Ok(mut slot) = self.generation.try_lock() {
                    *slot = Some(SearchState {
                        restart: Some(restart as u64),
                        generation: Some(generation as u64),
                        best: Metrics::finite(best),
                        best_ever: Metrics::finite(best_ever),
                        finite: Some(finite as u64),
                        failed: Some(failed as u64),
                        ..SearchState::default()
                    });
                    self.generation_stamp.store(stamp, Ordering::Release);
                }
            }
            SearchEvent::RunStopped { restart, reason } => {
                let _ = self.milestones.try_send(Milestone::RunStopped {
                    restart: restart as u64,
                    reason: reason.to_string(),
                });
            }
            SearchEvent::Polish { index, of } => {
                let _ = self.milestones.try_send(Milestone::Polish {
                    index: index as u64,
                    of: of as u64,
                });
            }
        }
    }

    fn stage(&self, name: &'static str) {
        let _ = self.milestones.try_send(Milestone::Stage(name));
    }
}

/// Where lines go.
pub enum Writer {
    Stdout,
    Stderr,
    Stream(Box<dyn Write + Send>),
    Host(SyncSender<String>),
}

/// The sink and what a terminal shows of it, shared by the reporter thread and by the frontend
/// guard that clears a redrawn line before a warning or a result is printed.
pub struct Output {
    writer: Writer,
    format: ProgressFormat,
    style: Style,
    in_place: bool,
    line_open: bool,
    disabled: bool,
}

impl Output {
    fn write_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match &mut self.writer {
            Writer::Stdout => {
                let mut out = std::io::stdout().lock();
                out.write_all(bytes)?;
                out.flush()
            }
            Writer::Stderr => {
                let mut out = std::io::stderr().lock();
                out.write_all(bytes)?;
                out.flush()
            }
            Writer::Stream(stream) => {
                stream.write_all(bytes)?;
                stream.flush()
            }
            Writer::Host(_) => unreachable!("a host receives whole lines"),
        }
    }

    fn fail(&mut self, error: &dyn std::fmt::Display) {
        self.disabled = true;
        // One best-effort note, on a stream that is not the one that failed.
        if !matches!(self.writer, Writer::Stderr | Writer::Host(_)) {
            let _ = writeln!(
                std::io::stderr(),
                "warning: progress output stopped: {error}"
            );
        }
    }

    fn line(&mut self, line: Line) {
        if self.disabled {
            return;
        }
        if let Writer::Host(sender) = &self.writer {
            match sender.try_send(line.text) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => self.disabled = true,
            }
            return;
        }
        let mut bytes = String::new();
        if self.in_place {
            bytes.push_str("\r\x1b[K");
            bytes.push_str(&line.text);
            if !line.transient {
                bytes.push('\n');
            }
            self.line_open = line.transient;
        } else {
            bytes.push_str(&line.text);
            bytes.push('\n');
        }
        if let Err(error) = self.write_bytes(bytes.as_bytes()) {
            self.fail(&error);
        }
    }

    /// Erases a redrawn line, so what is printed next starts at column one.
    pub fn clear_line(&mut self) {
        if self.line_open && !self.disabled {
            self.line_open = false;
            if let Err(error) = self.write_bytes(b"\r\x1b[K") {
                self.fail(&error);
            }
        }
    }

    fn render(&mut self, event: &super::event::ProgressEvent) {
        let line = match self.format {
            ProgressFormat::Jsonl => Line {
                text: render::jsonl(event),
                transient: false,
            },
            ProgressFormat::Human => render::human(event, self.style),
        };
        self.line(line);
    }
}

enum Message {
    Lifecycle(Lifecycle),
    /// Handled like any other wake-up, then acknowledged once its lines are written.
    #[cfg(test)]
    Settle(SyncSender<()>),
}

/// The time since the run started, as the reporter thread reads it.
type Clock = Arc<dyn Fn() -> Duration + Send + Sync>;

struct Running {
    sender: SyncSender<Message>,
    shared: Arc<Shared>,
    output: Arc<Mutex<Output>>,
    /// `None` when only the snapshot is kept.
    sink: Option<Sink>,
    finished: Receiver<()>,
    /// What the thread keeps, and its queue, for `finish` to take over (issue #436).
    work: Arc<Mutex<Work>>,
    receiver: Arc<Mutex<Receiver<Message>>>,
}

/// What the reporter thread keeps between wake-ups. Everything that decides a line is here,
/// behind one lock, so the lines keep one sequence whichever side writes them: the thread, or
/// [`Reporter::finish`] where the thread has not written the run's end in time (issue #436).
struct Work {
    controller: Controller,
    keeper: Option<SnapshotWriter>,
    milestones: Receiver<Milestone>,
    shared: Arc<Shared>,
    output: Arc<Mutex<Output>>,
    clock: Clock,
    started_unix_ms: u64,
    taken: u64,
    /// `run_started` was written.
    begun: bool,
    /// A `Finished` message was handled.
    ended: bool,
    /// The run's last wake-up was handled; nothing is written after it.
    done: bool,
}

impl Work {
    fn write(&self, events: Vec<super::event::ProgressEvent>) {
        if events.is_empty() {
            return;
        }
        if let Ok(mut output) = self.output.lock() {
            for event in &events {
                output.render(event);
            }
        }
    }

    /// `run_started` and the snapshot's first write, once, whichever side gets here first.
    fn begin(&mut self) {
        if self.begun {
            return;
        }
        self.begun = true;
        let events = self.controller.start(self.started_unix_ms, BTreeMap::new());
        self.write(events);
        if let Some(keeper) = self.keeper.as_mut() {
            keeper.start(self.started_unix_ms);
            keeper.write(Duration::ZERO, true);
        }
    }

    /// One wake-up on `message`. Returns whether the queue is closed: the run's last wake-up,
    /// after which nothing more is written.
    fn wake(&mut self, message: std::result::Result<Message, RecvTimeoutError>) -> bool {
        self.begin();
        let now = (self.clock)();
        let mut events = Vec::new();
        #[cfg(test)]
        let mut settled = None;
        let mut ended = false;
        let arrived: Vec<Milestone> = self.milestones.try_iter().collect();
        if !arrived.is_empty() {
            // What the producer reported before the milestone is shown before it: a run's last
            // generation before its stop.
            if let Some((snapshot, coalesced)) = self.shared.take(&mut self.taken) {
                events.extend(self.controller.snapshot(now, snapshot, coalesced));
            }
            if let Some(keeper) = self.keeper.as_mut() {
                keeper.flush(now, |cursor| self.shared.take(cursor));
            }
        }
        for milestone in arrived {
            if let Some(keeper) = self.keeper.as_mut() {
                keeper.milestone(now, milestone.clone());
            }
            events.extend(self.controller.milestone(now, milestone));
        }
        let stop = match message {
            Ok(Message::Lifecycle(lifecycle)) => {
                ended = matches!(lifecycle, Lifecycle::Finished(_));
                if let Some(keeper) = self.keeper.as_mut() {
                    keeper.lifecycle(now, lifecycle.clone());
                }
                events.extend(self.controller.lifecycle(now, lifecycle));
                false
            }
            #[cfg(test)]
            Ok(Message::Settle(acknowledge)) => {
                settled = Some(acknowledge);
                false
            }
            Err(RecvTimeoutError::Timeout) => false,
            Err(RecvTimeoutError::Disconnected) => true,
        };
        self.ended |= ended;
        if !stop {
            events.extend(self.controller.tick(now));
            if self.controller.snapshot_due(now) {
                if let Some((snapshot, coalesced)) = self.shared.take(&mut self.taken) {
                    events.extend(self.controller.snapshot(now, snapshot, coalesced));
                }
            }
            if let Some(keeper) = self.keeper.as_mut() {
                keeper.tick(now, |cursor| self.shared.take(cursor));
            }
        }
        self.write(events);
        if let Some(keeper) = self.keeper.as_mut() {
            let dump = snapshot::dump_requested();
            keeper.write(now, dump || ended || stop);
            if dump {
                dump_to_terminal(&self.output, &keeper.snapshot(now));
            }
        }
        #[cfg(test)]
        if let Some(acknowledge) = settled {
            let _ = acknowledge.send(());
        }
        if stop {
            if let Ok(mut output) = self.output.lock() {
                output.clear_line();
            }
            self.done = true;
        }
        stop
    }
}

/// How long [`Reporter::finish`] waits for the thread to let go of the queue before it takes the
/// run over (issue #436); a thread that holds it longer is writing to a stalled sink.
const TAKE_OVER_WAIT: Duration = Duration::from_millis(250);

/// The end of a run whose thread has not written it within [`FINISH_WAIT`] (issue #436): under
/// load the thread may not have been scheduled since it started. What is queued is handled here,
/// by the thread's own wake-up, so the lines still end in the run's outcome; a job's state reads
/// a zero exit whose feed does not end in a completed run as a failure. The thread, when it next
/// runs, finds the run done and writes nothing. A thread in the middle of a wake-up (a stalled
/// sink) keeps the run, and this returns after [`TAKE_OVER_WAIT`].
fn take_over(work: &Mutex<Work>, receiver: &Mutex<Receiver<Message>>) {
    let deadline = Instant::now() + TAKE_OVER_WAIT;
    let receiver = loop {
        match receiver.try_lock() {
            Ok(receiver) => break receiver,
            Err(std::sync::TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return,
        }
    };
    let Ok(mut work) = work.try_lock() else {
        return;
    };
    while !work.done {
        let message = receiver
            .try_recv()
            .map_err(|_| RecvTimeoutError::Disconnected);
        work.wake(message);
    }
}

#[cfg(test)]
type Gate = Arc<(Mutex<bool>, std::sync::Condvar)>;

#[cfg(test)]
thread_local! {
    /// A gate the next reporter started on this thread waits at after `run_started`: a reporter
    /// thread the scheduler does not run (issue #436).
    static HOLD_NEXT: std::cell::RefCell<Option<Gate>> = const { std::cell::RefCell::new(None) };
}

/// Where a run keeps its status snapshot (issue #417), and how often it rewrites it.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTarget {
    pub dir: std::path::PathBuf,
    pub interval: Duration,
}

/// The status reporter of one invocation; inert when status is off.
pub struct Reporter {
    running: Mutex<Option<Running>>,
    failures: Mutex<BTreeMap<String, u64>>,
    /// The least complete status among the run bundles written (issue #464).
    bundle: Mutex<Option<RunBundleStatus>>,
    on: bool,
}

impl Reporter {
    pub fn off() -> Self {
        Self {
            running: Mutex::new(None),
            failures: Mutex::new(BTreeMap::new()),
            bundle: Mutex::new(None),
            on: false,
        }
    }

    /// Opens the sink (a progress file is created here, before any work) and starts the thread,
    /// which also keeps the run's snapshot where `snapshot` names one. With neither, no thread
    /// starts.
    pub fn start(
        resolved: Option<Resolved>,
        command: &str,
        host: Option<SyncSender<String>>,
        snapshot: Option<SnapshotTarget>,
    ) -> std::io::Result<Self> {
        let Some(resolved) = resolved else {
            return Ok(match snapshot {
                Some(target) => Self::snapshot_only(command, target),
                None => Self::off(),
            });
        };
        let writer = match &resolved.sink {
            Sink::Stdout => Writer::Stdout,
            Sink::Stderr => Writer::Stderr,
            Sink::File(path) => {
                Writer::Stream(Box::new(std::fs::File::create(path).map_err(|error| {
                    std::io::Error::new(
                        error.kind(),
                        format!("create progress file {}: {error}", path.display()),
                    )
                })?))
            }
            Sink::Host => Writer::Host(host.expect("a host sink is resolved only with a host")),
        };
        Ok(Self::with_writer_and_snapshot(
            resolved, command, writer, snapshot,
        ))
    }

    /// [`Reporter::start`] on a given writer.
    pub fn with_writer(resolved: Resolved, command: &str, writer: Writer) -> Self {
        Self::with_writer_and_snapshot(resolved, command, writer, None)
    }

    fn with_writer_and_snapshot(
        resolved: Resolved,
        command: &str,
        writer: Writer,
        snapshot: Option<SnapshotTarget>,
    ) -> Self {
        let started = Instant::now();
        Self::with_clock(
            Some(resolved),
            command,
            writer,
            snapshot,
            Arc::new(move || started.elapsed()),
        )
    }

    /// A run with no status shown that keeps its snapshot.
    fn snapshot_only(command: &str, target: SnapshotTarget) -> Self {
        let started = Instant::now();
        Self::with_clock(
            None,
            command,
            Writer::Stderr,
            Some(target),
            Arc::new(move || started.elapsed()),
        )
    }

    /// [`Reporter::with_writer`] reading the time from `clock`; with `resolved` `None` the status
    /// lines are off and only the snapshot is kept.
    fn with_clock(
        resolved: Option<Resolved>,
        command: &str,
        writer: Writer,
        target: Option<SnapshotTarget>,
        clock: Clock,
    ) -> Self {
        let shows = resolved.is_some();
        let resolved = resolved.unwrap_or(Resolved {
            sink: Sink::Stderr,
            format: ProgressFormat::Human,
            verbosity: Verbosity::Quiet,
            interval: target
                .as_ref()
                .map_or(super::options::DEFAULT_INTERVAL, |t| t.interval),
            in_place: false,
            color: false,
            columns: None,
        });
        let verbose = resolved.verbosity == Verbosity::Verbose;
        let (milestone_sender, milestones) = mpsc::sync_channel(MILESTONE_QUEUE);
        let shared = Arc::new(Shared::new(verbose, milestone_sender));
        let output = Arc::new(Mutex::new(Output {
            writer,
            format: resolved.format,
            style: Style {
                color: resolved.color,
                columns: resolved.columns,
            },
            in_place: resolved.in_place,
            line_open: false,
            disabled: !shows,
        }));
        let (sender, receiver) = mpsc::sync_channel(LIFECYCLE_QUEUE);
        let (finished_sender, finished) = mpsc::sync_channel(1);
        let controller = Controller::new(
            command,
            resolved.verbosity,
            resolved.interval,
            // Status off: the controller is quiet and emits nothing, `run_failed` included.
            shows && resolved.format == ProgressFormat::Jsonl,
        );
        let started_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_millis() as u64);
        let keeper = target.and_then(|target| {
            SnapshotWriter::create(&target.dir, command, target.interval, started_unix_ms)
        });
        // Other runs' snapshots are pruned once, at the thread's first idle moment and outside
        // every lock, so it never stands between a run's messages and its lines (issue #436).
        let mut prune = keeper.as_ref().and_then(SnapshotWriter::prune_target);
        let work = Arc::new(Mutex::new(Work {
            controller,
            keeper,
            milestones,
            shared: Arc::clone(&shared),
            output: Arc::clone(&output),
            clock,
            started_unix_ms,
            taken: 0,
            begun: false,
            ended: false,
            done: false,
        }));
        let receiver = Arc::new(Mutex::new(receiver));
        let thread_work = Arc::clone(&work);
        let thread_receiver = Arc::clone(&receiver);
        #[cfg(test)]
        let hold = HOLD_NEXT.with(|next| next.borrow_mut().take());
        let spawned = std::thread::Builder::new()
            .name("mantra-progress".into())
            .spawn(move || {
                if let Ok(mut work) = thread_work.lock() {
                    work.begin();
                }
                #[cfg(test)]
                if let Some(hold) = hold {
                    let (released, wake) = &*hold;
                    let mut released = released.lock().unwrap();
                    while !*released {
                        released = wake.wait(released).unwrap();
                    }
                }
                loop {
                    // A message is taken off the queue only under the receiver's lock and handled
                    // before that lock is let go, so `finish` taking the run over never loses one.
                    let (stop, idle) = {
                        let Ok(receiver) = thread_receiver.lock() else {
                            return;
                        };
                        let message = receiver.recv_timeout(POLL);
                        let idle = matches!(message, Err(RecvTimeoutError::Timeout));
                        let Ok(mut work) = thread_work.lock() else {
                            return;
                        };
                        let stop = work.done || work.wake(message);
                        (stop, idle && !work.ended)
                    };
                    if stop {
                        let _ = finished_sender.send(());
                        return;
                    }
                    if idle {
                        if let Some((dir, own)) = prune.take() {
                            snapshot::prune(&dir, &own);
                        }
                    }
                }
            });
        if spawned.is_err() {
            // No thread, no status: the run itself is unaffected.
            return Self::off();
        }
        Self {
            running: Mutex::new(Some(Running {
                sender,
                shared,
                output,
                sink: shows.then_some(resolved.sink),
                finished,
                work,
                receiver,
            })),
            failures: Mutex::new(BTreeMap::new()),
            bundle: Mutex::new(None),
            on: shows,
        }
    }

    /// Whether status is shown.
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Whether the reporter thread runs: status is shown, a snapshot is kept, or both.
    pub fn is_running(&self) -> bool {
        self.running.lock().is_ok_and(|running| running.is_some())
    }

    /// What library code reports to, when status is on.
    pub fn observer(&self) -> Option<Arc<dyn Observer>> {
        let running = self.running.lock().ok()?;
        running
            .as_ref()
            .map(|running| Arc::clone(&running.shared) as Arc<dyn Observer>)
    }

    fn send(&self, lifecycle: Lifecycle) {
        if let Ok(running) = self.running.lock() {
            if let Some(running) = running.as_ref() {
                // A full queue means a stalled sink: the message is dropped, the run goes on.
                let _ = running.sender.try_send(Message::Lifecycle(lifecycle));
            }
        }
    }

    /// Starts phase `name`; the returned guard completes it.
    pub fn phase(&self, name: &str) -> Phase<'_> {
        self.phase_with(name, None, BTreeMap::new())
    }

    /// [`Reporter::phase`] with the declared information operator it computes and the execution
    /// choices `verbose` shows.
    pub fn phase_with(
        &self,
        name: &str,
        information_kind: Option<&str>,
        settings: BTreeMap<String, String>,
    ) -> Phase<'_> {
        self.send(Lifecycle::PhaseStarted {
            name: name.to_string(),
            information_kind: information_kind.map(str::to_string),
            settings,
        });
        Phase {
            reporter: self,
            name: name.to_string(),
        }
    }

    pub fn artifact(&self, path: &std::path::Path) {
        self.send(Lifecycle::Artifact(path.display().to_string()));
    }

    pub fn warning(&self, message: &str) {
        self.send(Lifecycle::Warning(message.to_string()));
    }

    /// Records captured failures the result carries, so the run ends as partial.
    pub fn failures(&self, kind: &str, count: usize) {
        if count > 0 {
            if let Ok(mut failures) = self.failures.lock() {
                *failures.entry(kind.to_string()).or_insert(0) += count as u64;
            }
        }
    }

    /// Records the status of a run bundle just written.
    pub fn bundle(&self, status: RunBundleStatus) {
        let rank = |status| match status {
            RunBundleStatus::Success => 0,
            RunBundleStatus::Partial => 1,
            RunBundleStatus::Failed => 2,
        };
        if let Ok(mut kept) = self.bundle.lock() {
            if kept.is_none_or(|kept| rank(status) > rank(kept)) {
                *kept = Some(status);
            }
        }
    }

    /// What a run that finished without error says of its result (issue #464).
    pub fn completion(&self) -> crate::outcome::Completion {
        crate::outcome::Completion {
            failures: self.failures.lock().map(|f| f.clone()).unwrap_or_default(),
            bundle: self.bundle.lock().map(|b| *b).unwrap_or_default(),
        }
    }

    /// The outcome of a run that finished without error.
    pub fn completed_outcome(&self) -> Outcome {
        match self.failures.lock() {
            Ok(failures) if !failures.is_empty() => Outcome::Partial(failures.clone()),
            _ => Outcome::Completed,
        }
    }

    /// Ends the run: the last events are written, and a redrawn line is closed, before this
    /// returns or, with a stalled sink, after at most [`FINISH_WAIT`] and [`TAKE_OVER_WAIT`].
    pub fn finish(&self, outcome: Outcome) {
        let Some(running) = self.running.lock().ok().and_then(|mut slot| slot.take()) else {
            return;
        };
        let _ = running
            .sender
            .try_send(Message::Lifecycle(Lifecycle::Finished(outcome)));
        let Running {
            sender,
            finished,
            work,
            receiver,
            ..
        } = running;
        // The thread drains the queue, then sees the channel closed.
        drop(sender);
        if finished.recv_timeout(FINISH_WAIT).is_err() {
            take_over(&work, &receiver);
        }
    }

    /// Called before a warning or a result is printed: a redrawn status line is erased first. A
    /// result printed on the stream status was resolved to is a broken invariant of the resolver.
    pub fn before_print(&self, stdout: bool) {
        let Ok(running) = self.running.lock() else {
            return;
        };
        let Some(running) = running.as_ref() else {
            return;
        };
        assert!(
            !(stdout && running.sink == Some(Sink::Stdout)),
            "internal error: a command printed its result on stdout, which carries its status"
        );
        let output = Arc::clone(&running.output);
        if let Ok(mut output) = output.lock() {
            output.clear_line();
        };
    }
}

impl Drop for Reporter {
    fn drop(&mut self) {
        // A run that never said how it ended (a panic) still closes its stream.
        self.finish(Outcome::Failed("the run did not finish".into()));
    }
}

/// A dump asked for by signal (issue #417), shown on stderr when stderr is a terminal: a redrawn
/// status line there is erased first.
fn dump_to_terminal(output: &Arc<Mutex<Output>>, snapshot: &snapshot::StatusSnapshot) {
    use std::io::IsTerminal;
    if !std::io::stderr().is_terminal() {
        return;
    }
    let style = Style {
        color: false,
        columns: None,
    };
    let mut text = format!(
        "status of pid {} (mantra {}):\n",
        snapshot.pid, snapshot.command
    );
    for event in &snapshot.events {
        text.push_str("  ");
        text.push_str(&render::human(event, style).text);
        text.push('\n');
    }
    if let Ok(mut output) = output.lock() {
        output.clear_line();
    }
    let _ = std::io::stderr().lock().write_all(text.as_bytes());
}

/// An open phase: completed when dropped.
pub struct Phase<'a> {
    reporter: &'a Reporter,
    name: String,
}

impl Drop for Phase<'_> {
    fn drop(&mut self) {
        self.reporter.send(Lifecycle::PhaseCompleted {
            name: std::mem::take(&mut self.name),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::event::{EventKind, ProgressEvent};
    use std::sync::Condvar;

    fn resolved(format: ProgressFormat, verbosity: Verbosity, interval: Duration) -> Resolved {
        Resolved {
            sink: Sink::File("test".into()),
            format,
            verbosity,
            interval,
            in_place: false,
            color: false,
            columns: None,
        }
    }

    /// A writer that collects what it is given.
    #[derive(Clone, Default)]
    struct Collect(Arc<Mutex<Vec<u8>>>);

    impl Write for Collect {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A writer that never returns until released: a terminal paused or a pipe nobody drains.
    #[derive(Clone, Default)]
    struct Stall(Arc<(Mutex<bool>, Condvar)>);

    impl Write for Stall {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let (released, wake) = &*self.0;
            let mut released = released.lock().unwrap();
            while !*released {
                released = wake.wait(released).unwrap();
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct Closed;

    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A clock the test moves by hand, so what the reporter writes depends on the test alone.
    #[derive(Clone, Default)]
    struct ManualClock(Arc<AtomicU64>);

    impl ManualClock {
        fn advance(&self, by: Duration) {
            self.0.fetch_add(by.as_nanos() as u64, Ordering::SeqCst);
        }

        fn clock(&self) -> Clock {
            let nanos = Arc::clone(&self.0);
            Arc::new(move || Duration::from_nanos(nanos.load(Ordering::SeqCst)))
        }
    }

    /// Returns once the reporter thread has handled everything sent before, at the clock's time.
    fn settle(reporter: &Reporter) {
        let (acknowledge, settled) = mpsc::sync_channel(1);
        let sender = reporter
            .running
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .sender
            .clone();
        sender.send(Message::Settle(acknowledge)).unwrap();
        settled.recv().unwrap();
    }

    fn snapshot(iteration: usize) -> IterationSnapshot<'static> {
        IterationSnapshot {
            iteration,
            objective: f64::NAN,
            gradient_norm: 0.5,
            step: f64::INFINITY,
            trust_region_radius: None,
            rejection: None,
            rejection_detail: Some("not kept below verbose"),
        }
    }

    #[test]
    fn a_run_writes_jsonl_lines_that_parse_and_end_with_its_outcome() {
        let collect = Collect::default();
        let time = ManualClock::default();
        let reporter = Reporter::with_clock(
            Some(resolved(
                ProgressFormat::Jsonl,
                Verbosity::Normal,
                Duration::from_millis(250),
            )),
            "fit",
            Writer::Stream(Box::new(collect.clone())),
            None,
            time.clock(),
        );
        let observer = reporter.observer().unwrap();
        {
            let _phase = reporter.phase("fit");
            settle(&reporter);
            for iteration in 0..20 {
                observer.iteration(Loop::Fit, &snapshot(iteration));
                time.advance(Duration::from_millis(20));
                settle(&reporter);
            }
        }
        reporter.failures("failed_subjects", 2);
        reporter.finish(reporter.completed_outcome());
        let text = String::from_utf8(collect.0.lock().unwrap().clone()).unwrap();
        let events: Vec<ProgressEvent> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events.first().unwrap().event, EventKind::RunStarted);
        assert_eq!(events.last().unwrap().event, EventKind::RunPartial);
        let iterations: Vec<&ProgressEvent> = events
            .iter()
            .filter(|event| event.event == EventKind::FitIteration)
            .collect();
        assert!(!iterations.is_empty(), "{text}");
        for event in &iterations {
            let metrics = event.metrics.as_ref().unwrap();
            // Non-finite values are omitted, never written as strings.
            assert_eq!(metrics.objective, None);
            assert_eq!(metrics.step, None);
            assert_eq!(metrics.gradient_norm, Some(0.5));
            assert_eq!(event.message, None);
        }
        // 20 updates over 400 ms at a 250 ms interval: coalesced into the one line due at 260 ms.
        assert_eq!(iterations.len(), 1, "{text}");
        assert_eq!(iterations[0].completed, Some(12));
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.sequence, index as u64);
        }
        assert!(!text.contains("NaN") && !text.contains("inf"));
    }

    #[test]
    fn a_stalled_sink_never_blocks_or_grows_the_producers() {
        let stall = Stall::default();
        let reporter = Reporter::with_writer(
            resolved(
                ProgressFormat::Human,
                Verbosity::Verbose,
                Duration::from_millis(250),
            ),
            "simulate",
            Writer::Stream(Box::new(stall.clone())),
        );
        let observer = reporter.observer().unwrap();
        let started = Instant::now();
        std::thread::scope(|threads| {
            for _ in 0..4 {
                let observer = Arc::clone(&observer);
                threads.spawn(move || {
                    for completed in 1..=250_000 {
                        observer.advance(Unit::SimulatedSubject, completed, Some(250_000));
                        if completed % 1000 == 0 {
                            observer.iteration(Loop::Fit, &snapshot(completed));
                        }
                    }
                });
            }
            // The main thread's lifecycle messages are dropped once the queue is full.
            for index in 0..10_000 {
                reporter.warning(&format!("warning {index}"));
            }
        });
        // A million updates did not wait on the stalled writer.
        assert!(started.elapsed() < Duration::from_secs(20));
        assert_eq!(observer_updates(&reporter), 1_001_000);
        // Ending the run waits a bounded time, then returns.
        let finishing = Instant::now();
        reporter.finish(Outcome::Completed);
        assert!(finishing.elapsed() < FINISH_WAIT + Duration::from_secs(1));
        let (released, wake) = &*stall.0;
        *released.lock().unwrap() = true;
        wake.notify_all();
    }

    fn observer_updates(reporter: &Reporter) -> u64 {
        reporter
            .running
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .shared
            .updates
            .load(Ordering::Relaxed)
    }

    #[test]
    fn a_closed_sink_turns_status_off_without_a_panic() {
        let reporter = Reporter::with_writer(
            resolved(
                ProgressFormat::Jsonl,
                Verbosity::Verbose,
                Duration::from_millis(250),
            ),
            "fit",
            Writer::Stream(Box::new(Closed)),
        );
        let observer = reporter.observer().unwrap();
        for iteration in 0..10 {
            observer.iteration(Loop::Fit, &snapshot(iteration));
        }
        let _phase = reporter.phase("fit");
        drop(_phase);
        reporter.before_print(true);
        reporter.finish(Outcome::Completed);
        let reporter = Reporter::with_writer(
            resolved(
                ProgressFormat::Jsonl,
                Verbosity::Normal,
                Duration::from_millis(250),
            ),
            "fit",
            Writer::Host({
                let (sender, receiver) = mpsc::sync_channel(1);
                drop(receiver);
                sender
            }),
        );
        reporter.finish(Outcome::Completed);
    }

    fn jsonl_events(collect: &Collect) -> Vec<ProgressEvent> {
        String::from_utf8(collect.0.lock().unwrap().clone())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// Issue #436: a job whose reporter thread wrote `run_started` and was then not scheduled
    /// again before its process ended was recorded as failed, its feed ending at `run_started`.
    #[test]
    fn a_run_ends_in_its_outcome_when_the_thread_is_never_scheduled_again() {
        let gate: Gate = Arc::default();
        HOLD_NEXT.with(|next| *next.borrow_mut() = Some(Arc::clone(&gate)));
        let collect = Collect::default();
        let reporter = Reporter::with_writer(
            resolved(
                ProgressFormat::Jsonl,
                Verbosity::Verbose,
                Duration::from_millis(250),
            ),
            "explore",
            Writer::Stream(Box::new(collect.clone())),
        );
        {
            let _phase = reporter.phase("explore");
            reporter.warning("a warning before the end");
        }
        let finishing = Instant::now();
        reporter.finish(Outcome::Completed);
        assert!(finishing.elapsed() < FINISH_WAIT + Duration::from_secs(1));
        let events = jsonl_events(&collect);
        let kinds: Vec<EventKind> = events.iter().map(|event| event.event).collect();
        assert_eq!(kinds.first(), Some(&EventKind::RunStarted), "{kinds:?}");
        assert_eq!(kinds.last(), Some(&EventKind::RunCompleted), "{kinds:?}");
        assert!(kinds.contains(&EventKind::PhaseStarted), "{kinds:?}");
        assert!(kinds.contains(&EventKind::PhaseCompleted), "{kinds:?}");
        for (index, event) in events.iter().enumerate() {
            assert_eq!(event.sequence, index as u64, "{kinds:?}");
        }
        // Let the thread go: it finds the run done and writes nothing more.
        let (released, wake) = &*gate;
        *released.lock().unwrap() = true;
        wake.notify_all();
        std::thread::sleep(POLL * 4);
        assert_eq!(jsonl_events(&collect), events);
    }

    /// Issue #436: other runs' snapshots are still pruned, once the thread is idle, and the run's
    /// own is kept.
    #[test]
    fn other_runs_ended_snapshots_are_pruned_when_the_thread_is_idle() {
        let dir = std::env::temp_dir().join(format!(
            "mantra-reporter-prune-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ended = snapshot::StatusSnapshot {
            schema_version: snapshot::STATUS_SNAPSHOT_SCHEMA.to_string(),
            pid: 1,
            hostname: mantra_api::jobs::state::local_hostname(),
            command: "fit".into(),
            started_unix_ms: 0,
            elapsed_ms: 0,
            writes: 1,
            events: Vec::new(),
            ended: true,
        };
        let old = dir.join("1.json");
        std::fs::write(&old, serde_json::to_vec(&ended).unwrap()).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_modified(SystemTime::now() - snapshot::ENDED_KEPT - Duration::from_secs(60))
            .unwrap();
        let reporter = Reporter::snapshot_only(
            "fit",
            SnapshotTarget {
                dir: dir.clone(),
                interval: Duration::from_millis(250),
            },
        );
        let deadline = Instant::now() + Duration::from_secs(20);
        while old.exists() && Instant::now() < deadline {
            std::thread::sleep(POLL);
        }
        assert!(!old.exists(), "an ended snapshot from long ago is pruned");
        reporter.finish(Outcome::Completed);
        let own = snapshot::snapshot_path(&dir, std::process::id());
        assert!(snapshot::read(&own).unwrap().ended);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_redrawn_line_is_erased_before_anything_else_is_printed() {
        let collect = Collect::default();
        let mut resolved = resolved(
            ProgressFormat::Human,
            Verbosity::Normal,
            Duration::from_millis(250),
        );
        resolved.in_place = true;
        resolved.sink = Sink::Stderr;
        let time = ManualClock::default();
        let reporter = Reporter::with_clock(
            Some(resolved),
            "fit",
            Writer::Stream(Box::new(collect.clone())),
            None,
            time.clock(),
        );
        let observer = reporter.observer().unwrap();
        observer.advance(Unit::Axis(mantra_api::exec::Axis::Replicate), 1, Some(4));
        time.advance(Duration::from_millis(400));
        settle(&reporter);
        reporter.before_print(true);
        reporter.finish(Outcome::Completed);
        let text = String::from_utf8(collect.0.lock().unwrap().clone()).unwrap();
        // The snapshot was drawn in place and erased before the print; the end is a whole line.
        assert!(
            text.contains("\r\x1b[K..... fit 1/4 replicate (25%)\r\x1b[K"),
            "{text:?}"
        );
        assert!(text.ends_with('\n'), "{text:?}");
    }
}
