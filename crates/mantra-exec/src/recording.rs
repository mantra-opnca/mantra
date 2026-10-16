//! Counting what one run did (issue #174).
//!
//! A [`Recording`] is installed around the work it counts, as task context: it reaches the calling
//! thread and every worker a region, leaf axis or outer axis started inside that work hands a task
//! to, and nothing else. Two runs recorded at once on different threads, or a run recorded beside
//! work nobody records, therefore count only their own work, which a process-global switch and
//! process-global counters could not promise: a test that switched them on read whatever every
//! other test in its binary was doing at the time.
//!
//! The execution layer's own counts are kept here ([`Recording::counters`]); a crate above it
//! keeps its counts in an *extension* it gives the recording ([`Recording::with_extension`]) and
//! finds again through [`each_active`]. With no recording installed anywhere in the process, a
//! count is one relaxed load. Recordings nest: a count goes to every recording in force for the
//! task, so recording a part of a run never takes counts away from a recording of the whole.

use crate::{for_each_context, with_context, Axis, ExecutionCounters};
use std::any::Any;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Recordings being run right now, in the whole process.
static INSTALLED: AtomicUsize = AtomicUsize::new(0);

/// The execution layer's counts of one recording.
#[derive(Default)]
pub(crate) struct Cells {
    pub(crate) pool_builds: AtomicU64,
    pub(crate) regions_entered: AtomicU64,
    pub(crate) regions_inherited: AtomicU64,
    pub(crate) regions_ambient: AtomicU64,
    pub(crate) requests_not_honoured: AtomicU64,
    pub(crate) outer_maps: AtomicU64,
    pub(crate) outer_workers: AtomicU64,
    pub(crate) leaf_maps: AtomicU64,
    pub(crate) leaf_maps_outside_regions: AtomicU64,
    pub(crate) leaf_tasks: [AtomicU64; Axis::ALL.len()],
    pub(crate) regions_inside_leaf_tasks: AtomicU64,
    pub(crate) reductions_left_fold: AtomicU64,
    pub(crate) reductions_pairwise_tree: AtomicU64,
}

/// The counts of the work run inside it; see the module documentation.
pub struct Recording {
    pub(crate) cells: Cells,
    extension: Option<Arc<dyn Any + Send + Sync>>,
}

/// Decrements [`INSTALLED`] when a run ends, on unwind too.
struct Uninstall;

impl Drop for Uninstall {
    fn drop(&mut self) {
        INSTALLED.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Recording {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            cells: Cells::default(),
            extension: None,
        })
    }

    /// A recording that also carries `extension`, the counts of a crate above this one.
    pub fn with_extension(extension: Arc<dyn Any + Send + Sync>) -> Arc<Self> {
        Arc::new(Self {
            cells: Cells::default(),
            extension: Some(extension),
        })
    }

    /// Runs `work` with this recording counting it. A recording may be run several times; its
    /// counts add up. Run inside itself, it counts the inner work once.
    pub fn run<R>(self: &Arc<Self>, work: impl FnOnce() -> R) -> R {
        let mut already = false;
        each_active(|active| already |= std::ptr::eq(active, Arc::as_ptr(self)));
        if already {
            return work();
        }
        INSTALLED.fetch_add(1, Ordering::Relaxed);
        let _uninstall = Uninstall;
        with_context(Arc::clone(self), work)
    }

    /// What the execution layer did inside this recording's runs so far.
    pub fn counters(&self) -> ExecutionCounters {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let cells = &self.cells;
        ExecutionCounters {
            pool_builds: load(&cells.pool_builds),
            regions_entered: load(&cells.regions_entered),
            regions_inherited: load(&cells.regions_inherited),
            regions_ambient: load(&cells.regions_ambient),
            requests_not_honoured: load(&cells.requests_not_honoured),
            outer_maps: load(&cells.outer_maps),
            outer_workers: load(&cells.outer_workers),
            leaf_maps: load(&cells.leaf_maps),
            leaf_maps_outside_regions: load(&cells.leaf_maps_outside_regions),
            leaf_tasks: std::array::from_fn(|axis| load(&cells.leaf_tasks[axis])),
            regions_inside_leaf_tasks: load(&cells.regions_inside_leaf_tasks),
            reductions_left_fold: load(&cells.reductions_left_fold),
            reductions_pairwise_tree: load(&cells.reductions_pairwise_tree),
        }
    }

    /// The extension this recording was made with, if it is a `T`.
    pub fn extension<T: Any>(&self) -> Option<&T> {
        self.extension.as_deref()?.downcast_ref()
    }
}

/// Calls `f` with every recording counting the calling task's work, innermost first.
pub fn each_active(mut f: impl FnMut(&Recording)) {
    if INSTALLED.load(Ordering::Relaxed) == 0 {
        return;
    }
    for_each_context::<Recording>(|recording| f(recording));
}

/// Whether any recording counts the calling task's work: for a count whose inputs cost something
/// to gather.
pub fn is_recorded() -> bool {
    let mut recorded = false;
    each_active(|_| recorded = true);
    recorded
}

/// Adds `by` to the cell `cell` picks, in every recording counting the calling task.
pub(crate) fn count(cell: impl Fn(&Cells) -> &AtomicU64, by: u64) {
    each_active(|recording| {
        cell(&recording.cells).fetch_add(by, Ordering::Relaxed);
    });
}
