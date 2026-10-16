//! The execution layer: every thread pool in the workspace is entered through this crate
//! (issue #17, stage 1).
//!
//! A thread count is runtime policy. It never reaches the model package, never changes a result,
//! and is decided once, by the outermost region that asks for one:
//!
//! * [`scope`] runs a parallel region under a requested thread count. A region entered from inside
//!   another region inherits the enclosing pool instead of building its own, so a fit that asks
//!   for eight threads and evaluates the population ten thousand times builds one pool, not ten
//!   thousand, and never runs more threads than the outermost request.
//! * [`map_outer`] runs an *outer axis*: tasks that are each a parallel computation of their own
//!   (replicate fits, importance-sampling draws, exploration points, decision candidates).
//! * [`map`], [`map_indexed`] and [`try_map`] run a *leaf axis* inside the current region: tasks
//!   that do not open parallel work of their own (one subject's likelihood, one group's closure).
//!   Results come back in index order, and [`try_map`] returns the error of the lowest failing
//!   index, so neither a value nor a reported failure depends on how the tasks were scheduled.
//!
//! No other crate in the workspace depends on rayon. A parallel loop that is not one of these
//! calls does not compile, which is what keeps the rules below true by construction.
//!
//! # Why an outer axis is not a parallel iterator
//!
//! A rayon worker that waits, on another pool's `install` or on a join whose other half was
//! stolen, does not block: it executes whatever else its own pool has queued. When the queue holds
//! the other tasks of an outer axis, the next task starts on top of the waiting one's stack, and
//! the one after on top of that. Four hundred replicate fits on two threads nested 124 fits deep
//! and overflowed the worker stack (`mantra design-sampling`, found in stage 0). The invariant
//! [`map_outer`] holds is therefore structural: **the wait of one outer task can never run another
//! outer task**, because each worker is a plain thread that owns a private pool, and the only job
//! that pool is ever handed from outside is that worker's own loop.
//!
//! # Task context
//!
//! [`with_context`] installs a value for the work a caller runs, and [`context`] reads it back
//! from anywhere in that work: on the calling thread, and on whichever worker a region, a leaf
//! axis or an outer axis started inside it hands a task to. It is how something built once per
//! run (a prepared population) reaches a kernel loop many calls below without a parameter on
//! every function between. A context is only ever a cache or an observer: a value read through
//! it must not change a result, which a caller shows by running with and without it.
//!
//! # What does not change
//!
//! Nothing here lets a result depend on a thread count. Callers map in parallel into an
//! index-ordered vector and sum it through a [`reduce::Accumulator`] in the order the runtime
//! policy declares: a serial left fold by default, a fixed pairwise tree in the relaxed mode.
//! Either is a function of the terms and their order alone, so a result is the same bits at
//! every thread count; the map functions only decide which threads run the map.

pub mod backend;
pub mod progress;
pub mod reduce;

use mantra_types::{MantraError, ReductionOrder, Result};
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Stack reserved for each worker of a pool built here.
///
/// The adjoint gradient and the Laplace objective are deep call chains that overflow rayon's
/// default 2 MiB worker stack in debug builds. The reservation is virtual: a page is committed
/// only when it is touched.
pub const WORKER_STACK_BYTES: usize = 64 << 20;

/// What one index of a parallel region ranges over.
///
/// Naming the axis is how a region states what it parallelizes; the name appears in the worker
/// thread names of an outer axis, so a backtrace says which axis a thread belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Subject,
    Group,
    Occasion,
    /// A quadrature node.
    Node,
    /// A mixture class.
    Class,
    /// A simulated replicate of a study.
    Replicate,
    /// A parameter draw (importance sampling, uncertainty propagation).
    Draw,
    /// A candidate of a decision or design search.
    Candidate,
    /// A point of a surface exploration.
    Point,
    Record,
}

impl Axis {
    pub const ALL: [Axis; 10] = [
        Axis::Subject,
        Axis::Group,
        Axis::Occasion,
        Axis::Node,
        Axis::Class,
        Axis::Replicate,
        Axis::Draw,
        Axis::Candidate,
        Axis::Point,
        Axis::Record,
    ];

    const fn index(self) -> usize {
        self as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            Axis::Subject => "subject",
            Axis::Group => "group",
            Axis::Occasion => "occasion",
            Axis::Node => "node",
            Axis::Class => "class",
            Axis::Replicate => "replicate",
            Axis::Draw => "draw",
            Axis::Candidate => "candidate",
            Axis::Point => "point",
            Axis::Record => "record",
        }
    }
}

/// The axes one index of a region ranges over: a single axis, or a [`product`] of several
/// flattened row-major into one index (replicate x subject, subject x node).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Axes(&'static [Axis]);

impl Axes {
    pub fn axes(self) -> &'static [Axis] {
        self.0
    }
}

/// A flattened product of axes, outermost first.
pub const fn product(axes: &'static [Axis]) -> Axes {
    Axes(axes)
}

impl From<Axis> for Axes {
    fn from(axis: Axis) -> Self {
        Axes(std::slice::from_ref(&Axis::ALL[axis.index()]))
    }
}

thread_local! {
    /// Set on every worker of a pool built here.
    static MANAGED: Cell<bool> = const { Cell::new(false) };
    /// How many leaf tasks are on this thread's stack.
    static LEAF_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// How many regions entered with no thread request are on this thread's stack.
    static AMBIENT_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// The pool this thread last entered from outside, kept so the next region it enters at the
    /// same width costs a hand-off instead of a build. One slot: a caller alternating between
    /// widths rebuilds, which bounds the idle threads a long-lived caller can hold to one pool.
    static ENTERED: RefCell<Option<(usize, Arc<rayon::ThreadPool>)>> = const { RefCell::new(None) };
}

static COUNTING: AtomicBool = AtomicBool::new(false);
static POOL_BUILDS: AtomicU64 = AtomicU64::new(0);
static REGIONS_ENTERED: AtomicU64 = AtomicU64::new(0);
static REGIONS_INHERITED: AtomicU64 = AtomicU64::new(0);
static REGIONS_AMBIENT: AtomicU64 = AtomicU64::new(0);
static REQUESTS_NOT_HONOURED: AtomicU64 = AtomicU64::new(0);
static OUTER_MAPS: AtomicU64 = AtomicU64::new(0);
static OUTER_WORKERS: AtomicU64 = AtomicU64::new(0);
static LEAF_MAPS: AtomicU64 = AtomicU64::new(0);
static LEAF_MAPS_OUTSIDE_REGIONS: AtomicU64 = AtomicU64::new(0);
static REGIONS_INSIDE_LEAF_TASKS: AtomicU64 = AtomicU64::new(0);
static REDUCTIONS_LEFT_FOLD: AtomicU64 = AtomicU64::new(0);
static REDUCTIONS_PAIRWISE_TREE: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static LEAF_TASKS: [AtomicU64; Axis::ALL.len()] = [ZERO; Axis::ALL.len()];

const COUNTERS: [&AtomicU64; 12] = [
    &REDUCTIONS_LEFT_FOLD,
    &REDUCTIONS_PAIRWISE_TREE,
    &LEAF_MAPS,
    &LEAF_MAPS_OUTSIDE_REGIONS,
    &REGIONS_INSIDE_LEAF_TASKS,
    &POOL_BUILDS,
    &REGIONS_ENTERED,
    &REGIONS_INHERITED,
    &REGIONS_AMBIENT,
    &REQUESTS_NOT_HONOURED,
    &OUTER_MAPS,
    &OUTER_WORKERS,
];

/// What the execution layer did since the last [`reset_counters`], while counting was on.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionCounters {
    /// Thread pools built.
    pub pool_builds: u64,
    /// Regions that crossed from a caller's thread into a pool.
    pub regions_entered: u64,
    /// Regions that ran in the pool of the region enclosing them.
    pub regions_inherited: u64,
    /// Regions with no thread request and no enclosing region: they ran on the ambient pool.
    pub regions_ambient: u64,
    /// Regions that asked for a thread count while running on a pool this crate did not build.
    /// They ran there, so the request was not honoured; nothing in the workspace should cause one.
    pub requests_not_honoured: u64,
    /// Outer axes run by [`map_outer`].
    pub outer_maps: u64,
    /// Workers those outer axes ran on, summed.
    pub outer_workers: u64,
    /// Leaf axes run by [`map`], [`map_indexed`] and [`try_map`].
    pub leaf_maps: u64,
    /// Leaf axes mapped by a thread that was in no pool and in no region: they ran on the ambient
    /// pool whatever thread count the work above them was given. An entry point that maps a leaf
    /// axis without opening a region, or being called inside one, shows up here.
    pub leaf_maps_outside_regions: u64,
    /// Tasks those leaf axes ran, per axis, in [`Axis::ALL`] order. A product of axes counts its
    /// tasks once under each of its axes.
    pub leaf_tasks: [u64; Axis::ALL.len()],
    /// Regions, leaf axes and outer axes opened from inside a leaf task. A leaf task is meant to
    /// open none: one that does is an outer task run as a leaf, whose thread then waits with its
    /// siblings queued behind it. Counted rather than refused, so the rule is measured.
    pub regions_inside_leaf_tasks: u64,
    /// Sums opened through [`reduce::Accumulator`] as an ordered left fold.
    pub reductions_left_fold: u64,
    /// Sums opened through [`reduce::Accumulator`] as a pairwise tree. A run in the relaxed mode
    /// that opens a left fold has a reduction that did not read the policy.
    pub reductions_pairwise_tree: u64,
}

impl ExecutionCounters {
    pub fn leaf_tasks_on(&self, axis: Axis) -> u64 {
        self.leaf_tasks[axis.index()]
    }
}

/// Turns counting on or off. Off by default; the counters are process-global.
pub fn set_counting(on: bool) {
    COUNTING.store(on, Ordering::Relaxed);
}

pub fn reset_counters() {
    for counter in COUNTERS.into_iter().chain(&LEAF_TASKS) {
        counter.store(0, Ordering::Relaxed);
    }
}

pub fn counters() -> ExecutionCounters {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    ExecutionCounters {
        pool_builds: load(&POOL_BUILDS),
        regions_entered: load(&REGIONS_ENTERED),
        regions_inherited: load(&REGIONS_INHERITED),
        regions_ambient: load(&REGIONS_AMBIENT),
        requests_not_honoured: load(&REQUESTS_NOT_HONOURED),
        outer_maps: load(&OUTER_MAPS),
        outer_workers: load(&OUTER_WORKERS),
        leaf_maps: load(&LEAF_MAPS),
        leaf_maps_outside_regions: load(&LEAF_MAPS_OUTSIDE_REGIONS),
        leaf_tasks: std::array::from_fn(|axis| load(&LEAF_TASKS[axis])),
        regions_inside_leaf_tasks: load(&REGIONS_INSIDE_LEAF_TASKS),
        reductions_left_fold: load(&REDUCTIONS_LEFT_FOLD),
        reductions_pairwise_tree: load(&REDUCTIONS_PAIRWISE_TREE),
    }
}

fn count_reduction(order: ReductionOrder) {
    count(
        match order {
            ReductionOrder::OrderedLeftFold => &REDUCTIONS_LEFT_FOLD,
            ReductionOrder::PairwiseTree => &REDUCTIONS_PAIRWISE_TREE,
        },
        1,
    );
}

fn count(counter: &AtomicU64, by: u64) {
    if COUNTING.load(Ordering::Relaxed) {
        counter.fetch_add(by, Ordering::Relaxed);
    }
}

/// One installed context value and the ones installed around it.
struct ContextNode {
    value: Arc<dyn std::any::Any + Send + Sync>,
    outer: Option<Arc<ContextNode>>,
}

/// The contexts in force for the task a thread is running, innermost first.
type ContextChain = Option<Arc<ContextNode>>;

thread_local! {
    static CONTEXT: RefCell<ContextChain> = const { RefCell::new(None) };
}

/// Puts a context chain in force on the calling thread until dropped, then restores the one it
/// replaced (on unwind too).
struct ContextInForce {
    replaced: ContextChain,
}

impl ContextInForce {
    fn enter(chain: ContextChain) -> Self {
        Self {
            replaced: CONTEXT.with(|context| context.replace(chain)),
        }
    }
}

impl Drop for ContextInForce {
    fn drop(&mut self) {
        CONTEXT.with(|context| *context.borrow_mut() = self.replaced.take());
    }
}

/// The chain in force on the calling thread, for a task about to run on another one.
fn context_chain() -> ContextChain {
    CONTEXT.with(|context| context.borrow().clone())
}

/// Runs `work` with `value` installed as task context: [`context`] returns it on this thread
/// and on every worker that runs a task of a region, leaf axis or outer axis `work` starts. A
/// context already installed stays readable under its own type, and one of the same type is
/// shadowed until `work` returns.
pub fn with_context<T: Send + Sync + 'static, R>(value: Arc<T>, work: impl FnOnce() -> R) -> R {
    let _in_force = ContextInForce::enter(Some(Arc::new(ContextNode {
        value,
        outer: context_chain(),
    })));
    work()
}

/// The innermost context of type `T` installed for the task the calling thread is running.
pub fn context<T: Send + Sync + 'static>() -> Option<Arc<T>> {
    find_context(|value: &Arc<T>| Some(Arc::clone(value)))
}

/// What `find` makes of the first context of type `T` it accepts, innermost first: a context of
/// the same type installed further out stays reachable when the inner ones decline.
pub fn find_context<T: Send + Sync + 'static, R>(
    mut find: impl FnMut(&Arc<T>) -> Option<R>,
) -> Option<R> {
    let mut node = CONTEXT.with(|context| context.borrow().clone());
    while let Some(current) = node {
        if let Ok(value) = Arc::clone(&current.value).downcast::<T>() {
            if let Some(found) = find(&value) {
                return Some(found);
            }
        }
        node = current.outer.clone();
    }
    None
}

/// What `find` makes of the first context of any type it accepts, innermost first: for a reader
/// that decides by whichever of several types is installed nearest.
fn find_any_context<R>(
    mut find: impl FnMut(&(dyn std::any::Any + Send + Sync)) -> Option<R>,
) -> Option<R> {
    let mut node = CONTEXT.with(|context| context.borrow().clone());
    while let Some(current) = node {
        if let Some(found) = find(current.value.as_ref()) {
            return Some(found);
        }
        node = current.outer.clone();
    }
    None
}

/// Marks the calling thread as running a leaf task until dropped.
struct LeafTask;

impl LeafTask {
    fn enter() -> Self {
        LEAF_DEPTH.with(|depth| depth.set(depth.get() + 1));
        LeafTask
    }
}

impl Drop for LeafTask {
    fn drop(&mut self) {
        LEAF_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

/// Counts a region, leaf axis or outer axis that a leaf task is opening.
fn count_if_inside_leaf_task() {
    if COUNTING.load(Ordering::Relaxed) && LEAF_DEPTH.with(Cell::get) > 0 {
        REGIONS_INSIDE_LEAF_TASKS.fetch_add(1, Ordering::Relaxed);
    }
}

fn on_pool_thread() -> bool {
    rayon::current_thread_index().is_some()
}

/// True on a worker of a pool this crate built, which is where a region inherits its threads.
pub fn in_region() -> bool {
    MANAGED.with(Cell::get)
}

fn build_pool(threads: usize, name: &'static str) -> Result<rayon::ThreadPool> {
    count(&POOL_BUILDS, 1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(WORKER_STACK_BYTES)
        .thread_name(move |index| format!("mantra-{name}-{index}"))
        .start_handler(|_| MANAGED.with(|managed| managed.set(true)))
        .build()
        .map_err(|e| MantraError::Numerical(format!("failed to initialize thread pool: {e}")))
}

/// The pool the calling thread enters for a region of `threads` threads.
fn entered_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    ENTERED.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some((width, pool)) = slot.as_ref() {
            if *width == threads {
                return Ok(Arc::clone(pool));
            }
        }
        let pool = Arc::new(build_pool(threads, "region")?);
        *slot = Some((threads, Arc::clone(&pool)));
        Ok(pool)
    })
}

/// Runs `work` as a parallel region of `threads` threads and returns what it returns.
///
/// * Called on a pool thread, `work` runs in place and its parallel iterators use that pool: the
///   region inherits the enclosing one, whatever `threads` asks for.
/// * Otherwise `None` runs `work` in place on the ambient pool, and `Some(n)` runs it inside a
///   pool of `n` threads (`0` is the machine default) that the calling thread keeps for its next
///   region of the same width.
///
/// The only error is a pool that could not be built.
pub fn scope<R: Send>(threads: Option<usize>, work: impl FnOnce() -> R + Send) -> Result<R> {
    count_if_inside_leaf_task();
    if on_pool_thread() {
        if in_region() {
            count(&REGIONS_INHERITED, 1);
        } else if threads.is_some() {
            count(&REQUESTS_NOT_HONOURED, 1);
        } else {
            count(&REGIONS_AMBIENT, 1);
        }
        return Ok(work());
    }
    let Some(threads) = threads else {
        count(&REGIONS_AMBIENT, 1);
        let _ambient = AmbientRegion::enter();
        return Ok(work());
    };
    let pool = entered_pool(threads)?;
    count(&REGIONS_ENTERED, 1);
    let chain = context_chain();
    Ok(pool.install(move || {
        let _context = ContextInForce::enter(chain);
        work()
    }))
}

/// How many threads [`map_outer`] may use: the enclosing pool's when called inside one, else the
/// request, else the ambient pool's.
fn thread_budget(threads: Option<usize>) -> usize {
    match threads {
        Some(requested) if requested > 0 && !on_pool_thread() => requested,
        _ => rayon::current_num_threads(),
    }
    .max(1)
}

/// `task(0), .., task(count - 1)` over an outer axis, results in index order.
///
/// The thread budget (see [`scope`]: the enclosing pool's width, else `threads`, else the ambient
/// width) is split between `min(budget, count)` workers. Each worker is a plain thread that owns a
/// private pool holding its share and claims indices one at a time, so a task's own regions
/// inherit that private pool and no pool is built per task. See the crate documentation for why
/// the workers are not tasks of one shared pool.
///
/// The value of each task must not depend on which worker ran it or on what ran before; the
/// order of results is the index order regardless. A panicking task panics the caller.
pub fn map_outer<R: Send>(
    axis: Axis,
    threads: Option<usize>,
    count: usize,
    task: impl Fn(usize) -> R + Sync,
) -> Result<Vec<R>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    count_if_inside_leaf_task();
    // Progress (issue #76): the axis's tasks are counted, and what each reports is dropped.
    let progress = progress::counter(progress::Unit::Axis(axis), Some(count));
    let observed = progress.is_observed();
    let task = |index: usize| {
        if !observed {
            return task(index);
        }
        let value = progress::nested(|| task(index));
        progress.tick();
        value
    };
    let budget = thread_budget(threads);
    let workers = budget.min(count);
    self::count(&OUTER_MAPS, 1);
    self::count(&OUTER_WORKERS, workers as u64);
    if workers == 1 {
        // One worker is the caller's own region: nothing can be queued beside the loop.
        let in_order = || (0..count).map(&task).collect::<Vec<R>>();
        return if on_pool_thread() {
            Ok(in_order())
        } else {
            scope(Some(budget), in_order)
        };
    }
    // The budget's remainder goes to the first workers, so no thread of it idles.
    let pools = (0..workers)
        .map(|worker| {
            build_pool(
                budget / workers + usize::from(worker < budget % workers),
                axis.name(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..count).map(|_| None).collect();
    let chain = context_chain();
    std::thread::scope(|threads| {
        let handles: Vec<_> = pools
            .iter()
            .map(|pool| {
                let (next, task, chain) = (&next, &task, chain.clone());
                threads.spawn(move || {
                    pool.install(|| {
                        let _context = ContextInForce::enter(chain);
                        let mut done = Vec::new();
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            if index >= count {
                                break done;
                            }
                            done.push((index, task(index)));
                        }
                    })
                })
            })
            .collect();
        for handle in handles {
            match handle.join() {
                Ok(done) => {
                    for (index, value) in done {
                        slots[index] = Some(value);
                    }
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    });
    Ok(slots
        .into_iter()
        .map(|slot| slot.expect("every index of an outer axis is claimed by exactly one worker"))
        .collect())
}

/// A region entered with no thread request on a thread that belongs to no pool: its leaf axes
/// run on the ambient pool because the caller said so.
struct AmbientRegion;

impl AmbientRegion {
    fn enter() -> Self {
        AMBIENT_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for AmbientRegion {
    fn drop(&mut self) {
        AMBIENT_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

fn count_leaf(axes: Axes, tasks: usize) {
    count_if_inside_leaf_task();
    if COUNTING.load(Ordering::Relaxed) {
        // A leaf axis mapped by a thread that is in no pool and in no region runs on the ambient
        // pool whatever thread count its caller was asked for: some entry point above it forgot
        // to open a region.
        if !on_pool_thread() && AMBIENT_DEPTH.with(Cell::get) == 0 {
            LEAF_MAPS_OUTSIDE_REGIONS.fetch_add(1, Ordering::Relaxed);
        }
        LEAF_MAPS.fetch_add(1, Ordering::Relaxed);
        for axis in axes.0 {
            LEAF_TASKS[axis.index()].fetch_add(tasks as u64, Ordering::Relaxed);
        }
    }
}

/// `task` of every item, in the order of `items`, on the threads of the current region.
///
/// A leaf axis: `task` may not depend on which thread runs it or on what ran before. For tasks
/// that open parallel regions of their own, use [`map_outer`].
pub fn map<T: Sync, R: Send>(
    axes: impl Into<Axes>,
    items: &[T],
    task: impl Fn(&T) -> R + Sync + Send,
) -> Vec<R> {
    count_leaf(axes.into(), items.len());
    let chain = context_chain();
    items
        .par_iter()
        .map(|item| {
            let _leaf = LeafTask::enter();
            let _context = ContextInForce::enter(chain.clone());
            task(item)
        })
        .collect()
}

/// [`map`] over `0..count`.
pub fn map_indexed<R: Send>(
    axes: impl Into<Axes>,
    count: usize,
    task: impl Fn(usize) -> R + Sync + Send,
) -> Vec<R> {
    count_leaf(axes.into(), count);
    let chain = context_chain();
    (0..count)
        .into_par_iter()
        .map(|index| {
            let _leaf = LeafTask::enter();
            let _context = ContextInForce::enter(chain.clone());
            task(index)
        })
        .collect()
}

/// [`map`] for a fallible task: every value in order, or the error of the lowest failing index.
///
/// Which error a failed region reports is thereby a property of the inputs, not of the schedule.
/// A task above an index already known to have failed is skipped; every task below the lowest
/// failing index runs to completion, so that index and its error are the same on every run.
pub fn try_map<T: Sync, R: Send, E: Send>(
    axes: impl Into<Axes>,
    items: &[T],
    task: impl Fn(&T) -> std::result::Result<R, E> + Sync + Send,
) -> std::result::Result<Vec<R>, E> {
    count_leaf(axes.into(), items.len());
    let lowest_failure = AtomicUsize::new(usize::MAX);
    let chain = context_chain();
    let outcomes: Vec<Option<std::result::Result<R, E>>> = items
        .par_iter()
        .enumerate()
        .map(|(index, item)| {
            if index > lowest_failure.load(Ordering::Relaxed) {
                return None;
            }
            let _leaf = LeafTask::enter();
            let _context = ContextInForce::enter(chain.clone());
            let outcome = task(item);
            if outcome.is_err() {
                lowest_failure.fetch_min(index, Ordering::Relaxed);
            }
            Some(outcome)
        })
        .collect();
    let mut values = Vec::with_capacity(outcomes.len());
    for outcome in outcomes {
        match outcome {
            Some(Ok(value)) => values.push(value),
            Some(Err(error)) => return Err(error),
            // Skipped means a lower index had failed, and the scan returns at that index first.
            None => unreachable!("a task is skipped only above an index that failed"),
        }
    }
    Ok(values)
}

/// [`map_outer`] over the items of a slice.
pub fn map_outer_items<T: Sync, R: Send>(
    axis: Axis,
    threads: Option<usize>,
    items: &[T],
    task: impl Fn(&T) -> R + Sync,
) -> Result<Vec<R>> {
    map_outer(axis, threads, items.len(), |index| task(&items[index]))
}

/// The width of the pool the caller is running in: the current region's, else the ambient one's.
pub fn current_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    /// How long a test waits for work it expects to run at the same time before it fails.
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);

    /// A meeting of `parties` tasks: each waits until all of them have arrived, so they are known
    /// to have run at once, on as many threads, whatever the machine's load or core count.
    struct Rendezvous {
        arrived: std::sync::Mutex<usize>,
        all_here: std::sync::Condvar,
        parties: usize,
    }

    impl Rendezvous {
        fn new(parties: usize) -> Self {
            Self {
                arrived: std::sync::Mutex::new(0),
                all_here: std::sync::Condvar::new(),
                parties,
            }
        }

        fn meet(&self) {
            let mut arrived = self.arrived.lock().unwrap();
            *arrived += 1;
            self.all_here.notify_all();
            let (arrived, waited) = self
                .all_here
                .wait_timeout_while(arrived, PATIENCE, |arrived| *arrived < self.parties)
                .unwrap();
            assert!(
                !waited.timed_out(),
                "{} of {} tasks met: the others never ran beside them",
                *arrived,
                self.parties
            );
        }
    }

    /// One outer task: like a replicate fit, it enters a region of its own and then fans out, so
    /// its thread waits. Records how many outer tasks were on this thread's stack while it ran,
    /// itself included.
    fn waits_on_nested_work(deepest: &AtomicUsize, region: impl FnOnce(&(dyn Fn() + Sync))) {
        let depth = DEPTH.with(|d| {
            d.set(d.get() + 1);
            d.get()
        });
        deepest.fetch_max(depth, Ordering::Relaxed);
        region(&|| {
            (0..4usize)
                .into_par_iter()
                .for_each(|_| std::thread::sleep(std::time::Duration::from_millis(1)))
        });
        DEPTH.with(|d| d.set(d.get() - 1));
    }

    #[test]
    fn an_outer_axis_returns_results_in_index_order() {
        for threads in [None, Some(1), Some(3), Some(8)] {
            let squares = map_outer(Axis::Replicate, threads, 50, |index| index * index).unwrap();
            assert_eq!(squares, (0..50).map(|i| i * i).collect::<Vec<_>>());
        }
        assert_eq!(
            map_outer(Axis::Replicate, Some(4), 0, |index| index).unwrap(),
            Vec::<usize>::new()
        );
        assert_eq!(
            map_outer(Axis::Replicate, Some(8), 2, |index| index).unwrap(),
            vec![0, 1]
        );
    }

    /// The whole budget is used and never exceeded: fewer tasks than threads share the threads
    /// out, remainder included, and more tasks than threads get one thread each.
    #[test]
    fn an_outer_axis_splits_its_thread_budget_between_its_workers() {
        let mut widths =
            map_outer(Axis::Draw, Some(7), 3, |_| rayon::current_num_threads()).unwrap();
        widths.sort_unstable();
        // Three workers of widths 3, 2 and 2; which task lands on which is not fixed.
        assert!(widths.iter().all(|width| *width == 2 || *width == 3));
        assert_eq!(
            map_outer(Axis::Draw, Some(4), 16, |_| rayon::current_num_threads()).unwrap(),
            vec![1; 16]
        );
        assert_eq!(
            map_outer(Axis::Draw, Some(6), 1, |_| rayon::current_num_threads()).unwrap(),
            vec![6]
        );
    }

    /// The defect this layer exists to exclude. A task that waits on nested work must not have
    /// another task of the same axis started on top of it. The control runs the same workload as
    /// tasks of one shared pool and does nest, which is what overflowed the stack at 400
    /// replicates.
    #[test]
    fn the_wait_of_an_outer_task_never_runs_another_outer_task() {
        for inner in [None, Some(1), Some(2)] {
            let deepest = AtomicUsize::new(0);
            map_outer(Axis::Replicate, Some(2), 64, |_| {
                waits_on_nested_work(&deepest, |work| scope(inner, work).unwrap())
            })
            .unwrap();
            assert_eq!(
                deepest.load(Ordering::Relaxed),
                1,
                "inner request {inner:?}"
            );
        }
        // Fewer tasks than threads: each worker's pool is several threads wide, so the task's
        // thread does wait on halves its pool-mates stole, and still finds no other task to run.
        let deepest = AtomicUsize::new(0);
        map_outer(Axis::Replicate, Some(8), 3, |_| {
            for _ in 0..16 {
                waits_on_nested_work(&deepest, |work| scope(Some(8), work).unwrap())
            }
        })
        .unwrap();
        assert_eq!(deepest.load(Ordering::Relaxed), 1);

        let control = AtomicUsize::new(0);
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                (0..64usize).into_par_iter().for_each(|_| {
                    waits_on_nested_work(&control, |work| {
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(1)
                            .build()
                            .unwrap()
                            .install(work)
                    })
                })
            });
        assert!(
            control.load(Ordering::Relaxed) > 1,
            "the shared-pool control no longer nests tasks; this test no longer shows the defect"
        );
    }

    /// The outermost request is a ceiling on the work running at once, however many threads the
    /// regions nested inside it ask for. The control gives every task the pool it asks for, which
    /// is what each call site used to do, and runs past the ceiling.
    #[test]
    fn nested_regions_never_run_more_work_at_once_than_the_outermost_request() {
        /// A leaf: counts the leaves running beside it, and meets the others of `meeting` when it
        /// is one of them.
        fn leaf(running: &AtomicUsize, peak: &AtomicUsize, meeting: Option<&Rendezvous>) {
            peak.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            if let Some(meeting) = meeting {
                meeting.meet();
            }
            running.fetch_sub(1, Ordering::SeqCst);
        }
        // The first leaf of each of three outer tasks meets the other two: three leaves run at
        // once, which is the ceiling, and nothing may run beside them.
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let ceiling = Rendezvous::new(3);
        map_outer(Axis::Replicate, Some(3), 12, |outer| {
            scope(Some(8), || {
                (0..8usize).into_par_iter().for_each(|inner| {
                    leaf(
                        &running,
                        &peak,
                        (outer < 3 && inner == 0).then_some(&ceiling),
                    )
                })
            })
            .unwrap()
        })
        .unwrap();
        assert_eq!(peak.load(Ordering::SeqCst), 3, "peak concurrent leaves");

        // The control: four leaves of one task meet, which only a pool wider than the request
        // allows.
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let past_the_ceiling = Rendezvous::new(4);
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        pool(3).install(|| {
            (0..12usize).into_par_iter().for_each(|outer| {
                pool(8).install(|| {
                    (0..8usize).into_par_iter().for_each(|inner| {
                        let meets = outer == 0 && inner % 2 == 0;
                        leaf(&running, &peak, meets.then_some(&past_the_ceiling))
                    })
                })
            })
        });
        assert!(
            peak.load(Ordering::SeqCst) > 3,
            "the pool-per-call control no longer exceeds the request"
        );
    }

    /// A region inside a region runs on the enclosing pool at the enclosing width, whatever it
    /// asks for, and builds nothing.
    #[test]
    fn a_nested_region_inherits_the_enclosing_pool() {
        let (outer, inner, same_thread) = scope(Some(3), || {
            let here = std::thread::current().id();
            let (inner, there) = scope(Some(11), || {
                (rayon::current_num_threads(), std::thread::current().id())
            })
            .unwrap();
            (rayon::current_num_threads(), inner, here == there)
        })
        .unwrap();
        assert_eq!((outer, inner), (3, 3));
        assert!(same_thread, "an inherited region runs in place");

        let nested_outer = scope(Some(2), || {
            map_outer(Axis::Candidate, Some(9), 12, |_| {
                rayon::current_num_threads()
            })
            .unwrap()
        })
        .unwrap();
        assert_eq!(
            nested_outer,
            vec![1; 12],
            "an outer axis inherits the enclosing width"
        );
    }

    /// A calling thread keeps the pool it entered: repeated regions of one width run on the same
    /// workers, and a different width replaces them.
    #[test]
    fn a_caller_reuses_the_pool_it_entered() {
        let workers = |threads| {
            scope(Some(threads), || {
                let mut ids: Vec<_> = rayon::broadcast(|_| std::thread::current().id());
                ids.sort_by_key(|id| format!("{id:?}"));
                ids
            })
            .unwrap()
        };
        let first = workers(2);
        assert_eq!(first.len(), 2);
        assert_eq!(workers(2), first);
        let wider = workers(3);
        assert_eq!(wider.len(), 3);
        assert!(wider.iter().all(|id| !first.contains(id)));
    }

    #[test]
    fn no_request_outside_a_region_runs_in_place_on_the_ambient_pool() {
        let here = std::thread::current().id();
        assert_eq!(scope(None, || std::thread::current().id()).unwrap(), here);
        assert!(!in_region());
        assert!(scope(Some(1), in_region).unwrap());
    }

    #[test]
    fn a_leaf_axis_returns_results_in_index_order_at_every_width() {
        let items: Vec<u64> = (0..1000).collect();
        let expected: Vec<u64> = items.iter().map(|x| x * x).collect();
        for threads in [None, Some(1), Some(5)] {
            let (mapped, indexed, tried) = scope(threads, || {
                (
                    map(Axis::Subject, &items, |x| x * x),
                    map_indexed(Axis::Subject, items.len(), |i| (i * i) as u64),
                    try_map(Axis::Subject, &items, |x| Ok::<_, ()>(x * x)),
                )
            })
            .unwrap();
            assert_eq!(mapped, expected);
            assert_eq!(indexed, expected);
            assert_eq!(tried, Ok(expected.clone()));
        }
        assert_eq!(map(Axis::Subject, &[] as &[u64], |x| *x), Vec::<u64>::new());
    }

    /// The workload: the first item fails only after an item of the upper half has failed, and
    /// every item of the upper half fails at once. The error that belongs to the inputs is the
    /// first item's.
    fn fails(index: &usize, upper_failed: &AtomicBool) -> std::result::Result<usize, usize> {
        if *index == 0 {
            let waiting = std::time::Instant::now();
            while !upper_failed.load(Ordering::SeqCst) {
                assert!(waiting.elapsed() < PATIENCE, "no upper item ever ran");
                std::thread::yield_now();
            }
            // A collect records an error after the task that returned it, on that task's thread,
            // and nothing a task can observe marks the record: this margin is what lets the
            // control's upper error be recorded first. It only affects the control.
            std::thread::sleep(std::time::Duration::from_millis(20));
            Err(0)
        } else if *index >= 32 {
            upper_failed.store(true, Ordering::SeqCst);
            Err(*index)
        } else {
            Ok(*index)
        }
    }

    /// `try_map` reports the lowest failing index however the tasks interleave. The control is the
    /// collect it replaces, which keeps whichever error arrived first: here a fast failure from
    /// the upper half, on any schedule that runs the halves on different threads.
    #[test]
    fn a_failed_leaf_axis_reports_its_lowest_failing_index() {
        let items: Vec<usize> = (0..64).collect();
        for _ in 0..8 {
            let upper_failed = AtomicBool::new(false);
            let reported = scope(Some(4), || {
                try_map(Axis::Subject, &items, |index| fails(index, &upper_failed))
            })
            .unwrap();
            assert_eq!(reported, Err(0));
        }
        let upper_failed = AtomicBool::new(false);
        let control = scope(Some(4), || {
            items
                .par_iter()
                .map(|index| fails(index, &upper_failed))
                .collect::<std::result::Result<Vec<usize>, usize>>()
        })
        .unwrap();
        assert!(
            matches!(control, Err(index) if index >= 32),
            "the first-to-arrive control reported {control:?}; this test no longer shows the defect"
        );
    }

    /// Every index below the lowest failure runs; none of them is skipped on the way to it.
    #[test]
    fn tasks_below_the_lowest_failure_all_run() {
        let ran: Vec<AtomicBool> = (0..200).map(|_| AtomicBool::new(false)).collect();
        let items: Vec<usize> = (0..200).collect();
        let reported = scope(Some(4), || {
            try_map(Axis::Subject, &items, |index| {
                ran[*index].store(true, Ordering::Relaxed);
                if *index >= 150 {
                    Err(*index)
                } else {
                    Ok(())
                }
            })
        })
        .unwrap();
        assert_eq!(reported, Err(150));
        assert!(ran[..=150].iter().all(|flag| flag.load(Ordering::Relaxed)));
    }

    /// A leaf task that opens a region, a leaf axis or an outer axis is counted, once per opening;
    /// regions opened beside a leaf axis are not. No other test in this binary opens anything
    /// from inside a leaf task, so the count is this test's alone.
    #[test]
    fn regions_opened_inside_leaf_tasks_are_counted() {
        set_counting(true);
        let before = counters().regions_inside_leaf_tasks;
        scope(Some(2), || {
            map_indexed(Axis::Subject, 8, |_| scope(Some(2), || ()).unwrap());
            map_indexed(Axis::Subject, 8, |_| map(Axis::Node, &[1, 2, 3], |x| *x));
            map_indexed(Axis::Subject, 8, |_| {
                map_outer(Axis::Draw, None, 2, |index| index).unwrap()
            });
        })
        .unwrap();
        let nested = counters().regions_inside_leaf_tasks - before;
        scope(Some(2), || {
            scope(Some(2), || map(Axis::Subject, &[1, 2, 3], |x| *x))
        })
        .unwrap()
        .unwrap();
        let beside = counters().regions_inside_leaf_tasks - before - nested;
        set_counting(false);
        assert_eq!((nested, beside), (24, 0));
    }

    #[test]
    fn a_product_of_axes_counts_its_tasks_under_each_axis() {
        const NODES: Axes = product(&[Axis::Subject, Axis::Node]);
        assert_eq!(NODES.axes(), &[Axis::Subject, Axis::Node]);
        assert_eq!(Axes::from(Axis::Draw).axes(), &[Axis::Draw]);
        for axis in Axis::ALL {
            assert_eq!(Axes::from(axis).axes(), &[axis]);
        }
    }

    #[test]
    #[should_panic(expected = "task 3 failed")]
    fn a_panicking_outer_task_panics_the_caller() {
        let _ = map_outer(Axis::Draw, Some(2), 8, |index| {
            assert!(index != 3, "task 3 failed");
        });
    }

    /// What a task saw: the context value, and which thread it ran on. A task that is one of
    /// `meeting` waits for the others first, so the tasks are known to span several threads.
    fn seen(meeting: Option<&Rendezvous>) -> (Option<u32>, std::thread::ThreadId) {
        if let Some(meeting) = meeting {
            meeting.meet();
        }
        (
            context::<u32>().map(|value| *value),
            std::thread::current().id(),
        )
    }

    fn threads_of(seen: &[(Option<u32>, std::thread::ThreadId)]) -> usize {
        seen.iter()
            .map(|(_, thread)| *thread)
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    /// A context installed around a region reaches every task of the leaf axes inside it, on
    /// whichever worker runs the task, and no task once the installing call has returned.
    #[test]
    fn a_context_reaches_every_task_of_a_region_and_none_after_it() {
        let items: Vec<usize> = (0..64).collect();
        // The first task of each half waits for the other: a thread blocked in one cannot run the
        // other, so the halves run on two workers.
        let halves = || Rendezvous::new(2);
        fn meets(index: usize, meeting: &Rendezvous) -> Option<&Rendezvous> {
            (index == 0 || index == 32).then_some(meeting)
        }
        let inside = with_context(Arc::new(7u32), || {
            assert_eq!(context::<u32>().as_deref(), Some(&7));
            scope(Some(4), || {
                let (first, second, third) = (halves(), halves(), halves());
                let mapped = map(Axis::Subject, &items, |&index| seen(meets(index, &first)));
                let indexed = map_indexed(Axis::Subject, items.len(), |index| {
                    seen(meets(index, &second))
                });
                let tried: std::result::Result<Vec<_>, ()> =
                    try_map(Axis::Subject, &items, |&index| {
                        Ok(seen(meets(index, &third)))
                    });
                (
                    context::<u32>().map(|v| *v),
                    mapped,
                    indexed,
                    tried.unwrap(),
                )
            })
            .unwrap()
        });
        let (in_region, mapped, indexed, tried) = inside;
        assert_eq!(in_region, Some(7), "the region's own thread");
        for (axis, seen) in [
            ("map", &mapped),
            ("map_indexed", &indexed),
            ("try_map", &tried),
        ] {
            assert!(seen.iter().all(|(value, _)| *value == Some(7)), "{axis}");
            // Control: the tasks did run on several workers, none of which is the thread that
            // installed the context, so a context kept in a thread-local alone would be absent.
            assert!(threads_of(seen) > 1, "{axis} ran on one thread");
            assert!(
                seen.iter()
                    .all(|(_, thread)| *thread != std::thread::current().id()),
                "{axis}"
            );
        }
        // The same pool, entered again without a context: no worker kept the value.
        assert_eq!(context::<u32>(), None);
        let fourth = halves();
        let after = scope(Some(4), || {
            map(Axis::Subject, &items, |&index| seen(meets(index, &fourth)))
        })
        .unwrap();
        assert!(after.iter().all(|(value, _)| value.is_none()));
        assert!(threads_of(&after) > 1);
    }

    /// The same for an outer axis, whose workers are plain threads with private pools, and for a
    /// leaf axis a task of it opens.
    #[test]
    fn a_context_reaches_the_tasks_of_an_outer_axis_and_what_they_open() {
        let items: Vec<usize> = (0..16).collect();
        // Outer tasks 0 and 1 meet: a worker blocked in one claims nothing more.
        let first_two = Rendezvous::new(2);
        let seen_by_tasks = with_context(Arc::new(11u32), || {
            map_outer(Axis::Replicate, Some(4), 8, |index| {
                let own = seen((index < 2).then_some(&first_two));
                let leaf = scope(None, || map(Axis::Subject, &items, |_| seen(None))).unwrap();
                (own, leaf)
            })
            .unwrap()
        });
        let own: Vec<_> = seen_by_tasks.iter().map(|(own, _)| *own).collect();
        assert!(own.iter().all(|(value, _)| *value == Some(11)));
        assert!(threads_of(&own) > 1, "the outer tasks ran on one worker");
        for (_, leaf) in &seen_by_tasks {
            assert!(leaf.iter().all(|(value, _)| *value == Some(11)));
        }
        assert_eq!(context::<u32>(), None);
    }

    /// Contexts nest: an inner one shadows an outer one of its type until its work returns, one
    /// of another type leaves it readable, and a panic inside restores what was in force.
    #[test]
    fn contexts_nest_by_type_and_are_restored() {
        assert_eq!(context::<u32>(), None);
        with_context(Arc::new(1u32), || {
            with_context(Arc::new("outer"), || {
                assert_eq!(context::<u32>().as_deref(), Some(&1));
                assert_eq!(context::<&str>().as_deref(), Some(&"outer"));
                with_context(Arc::new(2u32), || {
                    assert_eq!(context::<u32>().as_deref(), Some(&2));
                    assert_eq!(context::<&str>().as_deref(), Some(&"outer"));
                });
                assert_eq!(context::<u32>().as_deref(), Some(&1));
                let unwound =
                    std::panic::catch_unwind(|| with_context(Arc::new(3u32), || panic!("inside")));
                assert!(unwound.is_err());
                assert_eq!(context::<u32>().as_deref(), Some(&1));
            });
            assert_eq!(context::<&str>(), None);
        });
        assert_eq!(context::<u32>(), None);
    }

    /// A search sees every context of a type, innermost first, until one is taken: an outer
    /// context stays reachable under an inner one of its type.
    #[test]
    fn a_search_reaches_an_outer_context_of_the_same_type() {
        with_context(Arc::new(1u32), || {
            with_context(Arc::new(2u32), || {
                let mut seen = Vec::new();
                let found = find_context(|value: &Arc<u32>| {
                    seen.push(**value);
                    (**value == 1).then_some("the outer one")
                });
                assert_eq!(found, Some("the outer one"));
                assert_eq!(seen, [2, 1]);
                assert_eq!(find_context(|_: &Arc<u32>| None::<()>), None);
                assert_eq!(context::<u32>().as_deref(), Some(&2));
            });
        });
    }
}
