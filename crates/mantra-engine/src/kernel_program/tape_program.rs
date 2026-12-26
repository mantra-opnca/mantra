//! A `generic_ode` tape run as its recorded program inside a solve (issue #425, research).
//!
//! The solver's right-hand-side closures walk the tape once per call. Work run inside a
//! [`TapePrograms`] ([`TapePrograms::run`]) records the tape at the first point a closure meets
//! ([`ExecutableModelPlan::ode_tape_record`]), has the back end make the recording runnable, and
//! from then on runs it: bit for bit the walk wherever the program's guards hold, and the walk
//! itself wherever one does not, so a result does not depend on which of the two ran. A
//! recording is the branch of the tape one point took; a point on another branch is recorded
//! too, up to [`MAX_VARIANTS`] per tape, width and order. One closure records at a time for a
//! tape, width and order; one that meets a new branch meanwhile walks that evaluation and looks
//! again at its next, so threads that start together never make copies of one branch, which would
//! take the places of the others. The first-order solves' closures
//! (`FirstOrderFixed`) and the second-order ones' (`SecondOrderFixed`, the eta-only pass of the
//! conditional-mode search and the joint pass up to its fixed width) take programs.
//!
//! A [`TapePrograms`] is task context, as a recording of the execution layer is: it reaches the
//! calling thread and every worker its work fans out to, and nothing else. The `mantra` binary
//! runs every command in one; outside one (a library user, the R package) every closure walks
//! the tape as it always has. The third- and fourth-order closures take theirs from
//! [`super::higher_order_tapes`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};

use mantra_model::{ExecutableModelPlan, TapeIdentity};

use super::compiled::{ProgramBackend, RunnableProgram};
use crate::rodas4_static::{EliminationPrograms, Rows};

/// The most branches of one tape, at one width, that are made runnable.
pub const MAX_VARIANTS: usize = 8;
/// The most recordings of one tape, at one width, that may be refused before no more are tried.
const MAX_REFUSALS: usize = 16;
/// The widest carrier [`ExecutableModelPlan::ode_tape_record`] and its second-order sibling record.
pub(crate) const MAX_WIDTH: usize = 12;
/// The widest second-order carrier a solve walks on the stack, and so the widest recorded.
const MAX_SECOND_ORDER_WIDTH: usize = 8;

/// How many [`TapePrograms`] are running work right now, in the whole process: with none, a
/// closure asks for no context.
static IN_FORCE: AtomicUsize = AtomicUsize::new(0);

/// The runnable branches of one tape at one width, shared by every closure that runs it.
#[derive(Default)]
struct Shared {
    variants: Mutex<Vec<Arc<dyn RunnableProgram>>>,
    /// Held by the one closure that is recording a branch, from its last look at `variants` until
    /// the branch is among them. Only ever tried, never waited for: a compilation may itself need
    /// the workers that would wait.
    recording: Mutex<()>,
    refusals: AtomicUsize,
}

/// A back end and the tape programs it has made: the solves run inside [`Self::run`] take
/// their tapes from it.
pub struct TapePrograms {
    backend: Arc<dyn ProgramBackend>,
    tapes: Mutex<HashMap<(TapeIdentity, usize, u8), Arc<Shared>>>,
    /// The fixed-order eliminations (issue #483), by the pattern each is a function of.
    eliminations: Mutex<HashMap<Rows, Arc<EliminationPrograms>>>,
    programs: AtomicU64,
    in_program: AtomicU64,
    walked: AtomicU64,
    second_order_in_program: AtomicU64,
}

/// What a [`TapePrograms`] has done. Counts of work, never part of a result: which calls ran in
/// a program depends on the order in which threads met each branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TapeProgramStatistics {
    /// Branches made runnable.
    pub programs: u64,
    /// Tape evaluations a program answered.
    pub in_program: u64,
    /// Tape evaluations of a closure holding a program that the walk answered.
    pub walked: u64,
    /// Of the evaluations a program answered, those on the second-order carrier.
    pub second_order_in_program: u64,
}

/// Decrements [`IN_FORCE`] when a run ends, on unwind too.
struct Leave;

impl Drop for Leave {
    fn drop(&mut self) {
        IN_FORCE.fetch_sub(1, Ordering::Relaxed);
    }
}

impl TapePrograms {
    pub fn new(backend: Arc<dyn ProgramBackend>) -> Arc<Self> {
        Arc::new(Self {
            backend,
            tapes: Mutex::default(),
            eliminations: Mutex::default(),
            programs: AtomicU64::new(0),
            in_program: AtomicU64::new(0),
            walked: AtomicU64::new(0),
            second_order_in_program: AtomicU64::new(0),
        })
    }

    /// Runs `work` with its `generic_ode` solves taking their tapes from these programs. It may
    /// be run several times, and from several threads at once; the programs are kept between.
    pub fn run<R>(self: &Arc<Self>, work: impl FnOnce() -> R) -> R {
        IN_FORCE.fetch_add(1, Ordering::Relaxed);
        let _leave = Leave;
        mantra_exec::with_context(Arc::clone(self), work)
    }

    /// See [`TapeProgramStatistics`]. A closure reports when its solve ends.
    pub fn statistics(&self) -> TapeProgramStatistics {
        TapeProgramStatistics {
            programs: self.programs.load(Ordering::Relaxed),
            in_program: self.in_program.load(Ordering::Relaxed),
            walked: self.walked.load(Ordering::Relaxed),
            second_order_in_program: self.second_order_in_program.load(Ordering::Relaxed),
        }
    }
}

/// The programs of the fixed-order elimination over `rows` and the back end that makes them, for
/// work run in a [`TapePrograms`].
pub(crate) fn elimination_programs(
    rows: &Rows,
) -> Option<(Arc<EliminationPrograms>, Arc<dyn ProgramBackend>)> {
    if IN_FORCE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let programs = mantra_exec::context::<TapePrograms>()?;
    let mut kept = programs
        .eliminations
        .lock()
        .expect("the elimination programs");
    let of = match kept.get(rows) {
        Some(of) => of.clone(),
        None => kept.entry(rows.clone()).or_default().clone(),
    };
    drop(kept);
    Some((of, programs.backend.clone()))
}

/// One closure's hold on its tape's programs.
pub(crate) struct TapeProgram {
    programs: Arc<TapePrograms>,
    shared: Arc<Shared>,
    /// The branches this closure knows, the one that last held first.
    variants: Vec<Arc<dyn RunnableProgram>>,
    /// How many fixed, random and state leaves the tape reads.
    counts: [usize; 3],
    width: usize,
    /// The carrier's order: 1, the first-order fixed carrier, or 2, the second-order one.
    order: u8,
    /// Every leaf's value and derivatives, in the tape's leaf order.
    pub(crate) inputs: Vec<f64>,
    /// Each compartment's derivative, value then derivatives, after a [`Self::run`] that held.
    pub(crate) outputs: Vec<f64>,
    /// The slot of each compartment's derivative, and the tape's slot count.
    pub(crate) output_slots: Vec<usize>,
    pub(crate) slots: usize,
    in_program: u64,
    walked: u64,
}

impl TapeProgram {
    /// `None` outside a [`TapePrograms`], for any plan but a `generic_ode` one, for a width the
    /// recording does not reach, and for a tape with a `sin`, `cos` or `tan`: the heap carrier
    /// these closures walk may round that pair differently from the carrier recorded
    /// ([`ExecutableModelPlan::ode_tape_has_trigonometry`]).
    pub(crate) fn for_plan(plan: &ExecutableModelPlan, width: usize) -> Option<Self> {
        Self::at_order(plan, width, 1)
    }

    /// [`Self::for_plan`] for a closure over the second-order fixed carrier, a leaf then its
    /// value, its derivatives and its second derivatives (both triangles, row by row).
    pub(crate) fn second_order(plan: &ExecutableModelPlan, width: usize) -> Option<Self> {
        Self::at_order(plan, width, 2)
    }

    fn at_order(plan: &ExecutableModelPlan, width: usize, order: u8) -> Option<Self> {
        if IN_FORCE.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let programs = mantra_exec::context::<TapePrograms>()?;
        let widest = if order == 2 {
            MAX_SECOND_ORDER_WIDTH
        } else {
            MAX_WIDTH
        };
        if width > widest || plan.ode_tape_has_trigonometry() {
            return None;
        }
        let identity = plan.ode_tape_identity()?;
        let (fixed, random, state) = plan.ode_tape_leaf_ids()?;
        let output_slots = plan.ode_tape_output_slots()?.to_vec();
        let shared = programs
            .tapes
            .lock()
            .expect("the tape programs")
            .entry((identity, width, order))
            .or_default()
            .clone();
        let variants = shared.variants.lock().expect("a tape's programs").clone();
        Some(Self {
            programs,
            shared,
            variants,
            counts: [fixed.len(), random.len(), state.len()],
            width,
            order,
            inputs: Vec::new(),
            outputs: vec![0.0; output_slots.len() * entries(width, order)],
            output_slots,
            slots: identity.slots(),
            in_program: 0,
            walked: 0,
        })
    }

    /// The derivative coordinates of every leaf and output, fixed when the closure was built.
    /// A tape that reads no state leaf has the same width as one that reads several.
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// The tape at `inputs` into `outputs`, or `false` where no program answers and the caller
    /// walks the tape.
    pub(crate) fn run(&mut self, plan: &ExecutableModelPlan) -> bool {
        let entries = entries(self.width, self.order);
        if self.inputs.len() != self.counts.iter().sum::<usize>() * entries {
            self.walked += 1;
            return false;
        }
        if self.run_from(0) {
            return true;
        }
        if self.run_fresh() {
            return true;
        }
        let shared = Arc::clone(&self.shared);
        let _recorder = match shared.recording.try_lock() {
            Ok(recorder) => recorder,
            // A back end that panicked left nothing half made: the lock guards no data.
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                self.walked += 1;
                return false;
            }
        };
        // What the recorder before this one made, between the look above and the lock.
        if self.run_fresh() {
            return true;
        }
        // `variants` holds every shared branch now, and no other closure can add one.
        if self.variants.len() >= MAX_VARIANTS
            || shared.refusals.load(Ordering::Relaxed) >= MAX_REFUSALS
        {
            self.walked += 1;
            return false;
        }
        let (fixed, rest) = self.inputs.split_at(self.counts[0] * entries);
        let (random, state) = rest.split_at(self.counts[1] * entries);
        let recorded = if self.order == 2 {
            plan.ode_tape_record_second_order(self.width, fixed, random, state)
        } else {
            plan.ode_tape_record(self.width, fixed, random, state)
        };
        let made = recorded.ok().and_then(|(program, returned)| {
            let runnable = self.programs.backend.compile(&program).ok()?;
            Some((Arc::<dyn RunnableProgram>::from(runnable), returned))
        });
        let Some((runnable, returned)) = made else {
            // The walk's own error at this point, or a program the back end refuses.
            shared.refusals.fetch_add(1, Ordering::Relaxed);
            self.walked += 1;
            return false;
        };
        self.programs.programs.fetch_add(1, Ordering::Relaxed);
        shared
            .variants
            .lock()
            .expect("a tape's programs")
            .push(runnable.clone());
        self.variants.insert(0, runnable);
        // The recorded evaluation's own values: the walk's, at this point.
        self.outputs.copy_from_slice(&returned);
        self.in_program += 1;
        true
    }

    /// Takes the branches other closures have made since this one last looked, and runs those.
    fn run_fresh(&mut self) -> bool {
        let known = self.variants.len();
        {
            let shared = self.shared.variants.lock().expect("a tape's programs");
            if shared.len() > known {
                let fresh: Vec<_> = shared
                    .iter()
                    .filter(|variant| !self.variants.iter().any(|own| Arc::ptr_eq(own, variant)))
                    .cloned()
                    .collect();
                self.variants.extend(fresh);
            }
        }
        self.run_from(known)
    }

    /// Runs the known branches from `first` on, and moves the one that holds to the front.
    fn run_from(&mut self, first: usize) -> bool {
        for at in first..self.variants.len() {
            if self.variants[at].run(&self.inputs, &mut self.outputs) {
                self.variants[..=at].rotate_right(1);
                self.in_program += 1;
                return true;
            }
        }
        false
    }
}

/// How many numbers a leaf or an output is at `width` and `order`.
fn entries(width: usize, order: u8) -> usize {
    if order == 2 {
        1 + width + width * width
    } else {
        width + 1
    }
}

impl Drop for TapeProgram {
    fn drop(&mut self) {
        let programs = &self.programs;
        programs
            .in_program
            .fetch_add(self.in_program, Ordering::Relaxed);
        programs.walked.fetch_add(self.walked, Ordering::Relaxed);
        if self.order == 2 {
            programs
                .second_order_in_program
                .fetch_add(self.in_program, Ordering::Relaxed);
        }
    }
}
