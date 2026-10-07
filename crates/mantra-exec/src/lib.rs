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
//! # What does not change
//!
//! Nothing here reorders a reduction. Callers map in parallel into an index-ordered vector and
//! fold it serially, so a result is the same bits at every thread count; this crate only decides
//! which threads run the map.

use mantra_types::{MantraError, Result};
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

thread_local! {
    /// Set on every worker of a pool built here.
    static MANAGED: Cell<bool> = const { Cell::new(false) };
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

const COUNTERS: [&AtomicU64; 7] = [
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
}

/// Turns counting on or off. Off by default; the counters are process-global.
pub fn set_counting(on: bool) {
    COUNTING.store(on, Ordering::Relaxed);
}

pub fn reset_counters() {
    for counter in COUNTERS {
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
    }
}

fn count(counter: &AtomicU64, by: u64) {
    if COUNTING.load(Ordering::Relaxed) {
        counter.fetch_add(by, Ordering::Relaxed);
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
        return Ok(work());
    };
    let pool = entered_pool(threads)?;
    count(&REGIONS_ENTERED, 1);
    Ok(pool.install(work))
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
    std::thread::scope(|threads| {
        let handles: Vec<_> = pools
            .iter()
            .map(|pool| {
                let (next, task) = (&next, &task);
                threads.spawn(move || {
                    pool.install(|| {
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

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    thread_local! {
        static DEPTH: Cell<usize> = const { Cell::new(0) };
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
        fn leaf(running: &AtomicUsize, peak: &AtomicUsize) {
            peak.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            running.fetch_sub(1, Ordering::SeqCst);
        }
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        map_outer(Axis::Replicate, Some(3), 12, |_| {
            scope(Some(8), || {
                (0..8usize)
                    .into_par_iter()
                    .for_each(|_| leaf(&running, &peak))
            })
            .unwrap()
        })
        .unwrap();
        let peak = peak.load(Ordering::SeqCst);
        assert!((2..=3).contains(&peak), "peak concurrent leaves {peak}");

        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        pool(3).install(|| {
            (0..12usize).into_par_iter().for_each(|_| {
                pool(8).install(|| {
                    (0..8usize)
                        .into_par_iter()
                        .for_each(|_| leaf(&running, &peak))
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
    #[should_panic(expected = "task 3 failed")]
    fn a_panicking_outer_task_panics_the_caller() {
        let _ = map_outer(Axis::Draw, Some(2), 8, |index| {
            assert!(index != 3, "task 3 failed");
        });
    }
}
