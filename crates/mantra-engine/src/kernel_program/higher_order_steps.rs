//! Higher-order kernel steps run as compiled programs (issue #425): the one-compartment and the
//! mammillary (spectral) steps.
//!
//! A Laplace closure's joint pass carries every quantity on the third- or fourth-order carrier
//! (`HigherOrderDual`), whose arithmetic is a loop over a table of slot pairs. The same step
//! recorded on that carrier (`kernel_steps`' own step over [`HigherOrderDual`] of recorded
//! numbers, [`HigherOrderStep::record`]) is one straight line of `f64` operations, and
//! compiled to machine code it runs 1.6x to 5x faster than the carrier's own arithmetic at widths
//! 9 to 5 on the one-compartment step, holding its bits. The program grows with the fourth
//! power of the width, so it is compiled only by a back end that makes code (the interpreter is
//! slower than the carrier) and only below [`MAX_OPERATIONS`].
//!
//! **Nothing waits for a recording or a compilation.** A step whose arm no program holds hands a
//! copy of its inputs to one compiling thread, which records the step there, compiles it and
//! publishes the program; that step, and every step of the arm until the program is ready, is
//! the engine's own. One arm of a shape is in flight at a time. A ready program runs a step only where all its guards hold, and
//! then gives the engine's bits, so which steps ran compiled depends on timing and no result
//! does.
//!
//! **A process installs a back end once** ([`install`]): the `mantra` binary, which links the
//! optional code generator. A library user, the R package and every test that installs none run
//! the engine's step alone.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mantra_model::lanes::recorded::{record, Recorded, RecordingRefusal, ScalarProgram};
use mantra_model::lanes::{JetAlgebra, LaneScalar};
use mantra_model::{HigherOrderDual, HigherOrderShape};

use super::compiled::{ProgramBackend, RunnableProgram};
use crate::kernel_steps::one_compartment::OneCompartmentRates;
use crate::kernel_steps::{mammillary, one_compartment, Elapsed};

/// Which step, and how many carriers of each part it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HigherOrderKernel {
    /// `v`, `k` and, with a depot, `ka` and `ka - k`; then the central amount, the depot amount
    /// and the infusion rate. Returns the central and depot amounts.
    OneCompartment { depot: bool },
    /// The eigenvalues (one per compartment), the projectors (mode, row, column), the
    /// compartments' amounts, the depots' amounts, the infusion rate, the depots' rate
    /// constants and their constant input rates. Returns the compartments' and the depots'
    /// amounts.
    Mammillary { compartments: usize, depots: usize },
}

/// A step of one kernel over carriers of given shapes: the key of its programs. A program's
/// inputs are the interval, then each carrier's entries as
/// [`HigherOrderDual::push_entries`] gives them, in the kernel's order.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HigherOrderStep {
    kernel: HigherOrderKernel,
    shapes: Vec<HigherOrderShape>,
}

impl HigherOrderStep {
    fn inputs(&self) -> usize {
        1 + self
            .shapes
            .iter()
            .map(HigherOrderShape::entries)
            .sum::<usize>()
    }

    /// Records the step at `at`: the program of the arm those inputs take, and the shapes of the
    /// carriers it returns, which its outputs are laid out by.
    #[allow(clippy::type_complexity)]
    fn record(
        &self,
        at: &[f64],
    ) -> Result<(ScalarProgram, Vec<HigherOrderShape>), RecordingRefusal> {
        assert_eq!(at.len(), self.inputs(), "the step's inputs");
        let returned = std::cell::RefCell::new(Vec::new());
        let (program, _) = record(at, |numbers| {
            let mut first = 1;
            let carriers = self
                .shapes
                .iter()
                .map(|shape| {
                    let carrier =
                        HigherOrderDual::<Recorded>::from_entries(shape, &numbers[first..]);
                    first += shape.entries();
                    carrier
                })
                .collect();
            let out = step(self.kernel, numbers[0], carriers);
            *returned.borrow_mut() = out.iter().map(HigherOrderDual::shape).collect();
            let mut entries = Vec::new();
            for carrier in &out {
                carrier.push_entries(&mut entries);
            }
            entries
        })?;
        Ok((program, returned.into_inner()))
    }
}

/// The engine's step over a kernel's carriers, in the order [`HigherOrderKernel`] gives: the
/// carriers it returns.
fn step<S>(
    kernel: HigherOrderKernel,
    interval: S,
    carriers: Vec<HigherOrderDual<S>>,
) -> Vec<HigherOrderDual<S>>
where
    S: LaneScalar,
    HigherOrderDual<S>: JetAlgebra<Scalar = S>,
{
    let elapsed = Elapsed::Fixed(interval);
    let mut carriers = carriers.into_iter();
    let mut next = |count: usize| carriers.by_ref().take(count).collect::<Vec<_>>();
    match kernel {
        HigherOrderKernel::OneCompartment { depot } => {
            let mut rates = next(if depot { 4 } else { 2 }).into_iter();
            let (v, k) = (rates.next().unwrap(), rates.next().unwrap());
            let absorption = rates.next().zip(rates.next());
            let rates = OneCompartmentRates::from_parts(v, k, absorption);
            let mut amounts = next(3);
            let infusion_rate = amounts.pop().unwrap();
            let (central, gut) = amounts.split_at_mut(1);
            one_compartment::advance(
                &mut central[0],
                &mut gut[0],
                &infusion_rate,
                &elapsed,
                &rates,
            );
            amounts
        }
        HigherOrderKernel::Mammillary {
            compartments,
            depots,
        } => {
            let eigenvalues = next(compartments);
            let mut flat = next(compartments * compartments * compartments).into_iter();
            let projectors: Vec<Vec<Vec<_>>> = (0..compartments)
                .map(|_| {
                    (0..compartments)
                        .map(|_| flat.by_ref().take(compartments).collect())
                        .collect()
                })
                .collect();
            let mut amounts = next(compartments);
            let mut depot_amounts = next(depots);
            let infusion_rate = next(1).pop().unwrap();
            let depot_rates = next(depots);
            let depot_forcing_rate = next(depots);
            let depot_rates: Vec<&_> = depot_rates.iter().collect();
            mammillary::advance(
                &mut amounts,
                &mut depot_amounts,
                &mammillary::Inputs {
                    infusion_rate: &infusion_rate,
                    depot_rates: &depot_rates,
                    depot_forcing_rate: &depot_forcing_rate,
                },
                &mammillary::Modes {
                    eigenvalues: &eigenvalues,
                    projectors: &projectors,
                },
                &elapsed,
            );
            amounts.extend(depot_amounts);
            amounts
        }
    }
}

/// The largest program compiled: a bound on the code generator's memory and time. A step of a
/// wider carrier stays the engine's. At width 9 (order four, Hessian-graded) the oral step is
/// about 96,000 operations and compiles in about 1.2 s.
pub const MAX_OPERATIONS: usize = 1 << 18;
/// The most arms of one step shape that are compiled.
pub const MAX_PATHS: usize = 8;

/// One arm: the recording it was made from, and its program.
struct Path {
    recorded: ScalarProgram,
    /// The shapes of the carriers the arm returns, and each one's entry count.
    returns: Vec<(HigherOrderShape, usize)>,
    /// How many numbers the arm writes.
    outputs: usize,
    program: Box<dyn RunnableProgram>,
}

#[derive(Default)]
struct Table {
    paths: HashMap<HigherOrderStep, Vec<Arc<Path>>>,
    /// Shapes closed to programs, with why: a recording refused, too large, or a program the
    /// back end refused.
    closed: HashMap<HigherOrderStep, &'static str>,
    /// Shapes with an arm handed to the compiling thread and not yet done.
    pending: HashSet<HigherOrderStep>,
}

struct Installed {
    backend: Arc<dyn ProgramBackend>,
    table: Mutex<Table>,
    queue: Mutex<Sender<(HigherOrderStep, Vec<f64>)>>,
}

static INSTALLED: OnceLock<Installed> = OnceLock::new();
static IN_FORCE: AtomicBool = AtomicBool::new(false);

static COMPILED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static COMPILE_NANOSECONDS: AtomicU64 = AtomicU64::new(0);
static COMPILED_STEPS: AtomicU64 = AtomicU64::new(0);
static ENGINE_STEPS: AtomicU64 = AtomicU64::new(0);
static CLOSED_STEPS: AtomicU64 = AtomicU64::new(0);

/// Installs `backend` for every higher-order step of this process from now on. Only the first
/// call installs; a later one changes nothing and returns `false`.
pub fn install(backend: Arc<dyn ProgramBackend>) -> bool {
    let (sender, receiver) = channel::<(HigherOrderStep, Vec<f64>)>();
    let installed = Installed {
        backend,
        table: Mutex::new(Table::default()),
        queue: Mutex::new(sender),
    };
    if INSTALLED.set(installed).is_err() {
        return false;
    }
    // One compiling thread, which ends with the process.
    std::thread::Builder::new()
        .name("mantra-step-compiler".into())
        .spawn(move || {
            let installed = INSTALLED.get().expect("installed above");
            for (step, inputs) in receiver {
                let begun = Instant::now();
                learn(installed, &step, &inputs);
                COMPILE_NANOSECONDS.fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
                installed
                    .table
                    .lock()
                    .expect("no holder of the step table panics")
                    .pending
                    .remove(&step);
            }
        })
        .expect("the compiling thread starts");
    IN_FORCE.store(true, Ordering::Release);
    true
}

/// The installed back end's name, if one is installed.
pub fn installed_backend() -> Option<&'static str> {
    INSTALLED.get().map(|installed| installed.backend.name())
}

/// What the higher-order steps of this process have done. Counts of work, never part of a
/// result.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HigherOrderStepStatistics {
    /// Arms compiled.
    pub compiled: u64,
    /// Arms the back end refused.
    pub refused: u64,
    /// Seconds the compiling thread spent.
    pub compile_seconds: f64,
    /// Steps a program ran.
    pub compiled_steps: u64,
    /// Steps of a carrier a program could run that the engine's step ran: an arm not compiled
    /// yet, refused, too large or past [`MAX_PATHS`].
    pub engine_steps: u64,
    /// Of those, steps of a shape closed to programs: [`closed_shapes`] says why.
    pub closed_steps: u64,
}

pub fn statistics() -> HigherOrderStepStatistics {
    HigherOrderStepStatistics {
        compiled: COMPILED.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
        compile_seconds: COMPILE_NANOSECONDS.load(Ordering::Relaxed) as f64 * 1.0e-9,
        compiled_steps: COMPILED_STEPS.load(Ordering::Relaxed),
        engine_steps: ENGINE_STEPS.load(Ordering::Relaxed),
        closed_steps: CLOSED_STEPS.load(Ordering::Relaxed),
    }
}

/// Whether a back end is installed: with none, a step asks nothing more.
#[inline]
pub(crate) fn in_force() -> bool {
    IN_FORCE.load(Ordering::Acquire)
}

/// Bumped whenever the shared table gains a path or closes a shape: a thread's cache of it is
/// current while its generation is this one.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// A thread's view of the shared table, and the buffers its steps reuse.
#[derive(Default)]
struct Local {
    generation: u64,
    paths: HashMap<HigherOrderStep, Option<Vec<Arc<Path>>>>,
    /// The last step's key and what the table held for it: consecutive steps of a pass mostly
    /// share their shapes, and are matched against it without hashing.
    last: Option<(HigherOrderStep, Option<Vec<Arc<Path>>>)>,
    /// Shapes this thread has handed an arm of to the compiling thread since the table last
    /// changed: it asks no more until it does.
    requested: HashSet<HigherOrderStep>,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::default());
}

/// Steps `kernel`'s carriers over `interval` by a compiled program, where one holds the arm:
/// the carriers the step returns, the engine's bits. `None` where the engine's step must take
/// it; the arm is then handed to the compiling thread.
pub(crate) fn advance(
    kernel: HigherOrderKernel,
    interval: f64,
    carriers: &[&HigherOrderDual],
) -> Option<Vec<HigherOrderDual>> {
    let installed = INSTALLED.get()?;
    // An interval that is zero, negative or not a number: the engine's step, which returns at
    // once on a zero and reports the others.
    if interval.is_nan() || interval <= 0.0 {
        return None;
    }
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        let local = &mut *local;
        let generation = GENERATION.load(Ordering::Acquire);
        if local.generation != generation {
            local.paths.clear();
            local.requested.clear();
            local.last = None;
            local.generation = generation;
        }
        let same_as_last = local.last.as_ref().is_some_and(|(step, _)| {
            step.kernel == kernel
                && step.shapes.len() == carriers.len()
                && step
                    .shapes
                    .iter()
                    .zip(carriers)
                    .all(|(shape, carrier)| *shape == carrier.shape())
        });
        if !same_as_last {
            let step = HigherOrderStep {
                kernel,
                shapes: carriers.iter().map(|carrier| carrier.shape()).collect(),
            };
            if !local.paths.contains_key(&step) {
                let table = installed
                    .table
                    .lock()
                    .expect("no holder of the step table panics");
                let held = (!table.closed.contains_key(&step))
                    .then(|| table.paths.get(&step).cloned().unwrap_or_default());
                drop(table);
                local.paths.insert(step.clone(), held);
            }
            let held = local.paths[&step].clone();
            local.last = Some((step, held));
        }
        let (step, held) = local.last.as_ref().expect("set above");
        let Some(paths) = held else {
            ENGINE_STEPS.fetch_add(1, Ordering::Relaxed);
            CLOSED_STEPS.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let inputs = &mut local.inputs;
        inputs.clear();
        inputs.push(interval);
        for carrier in carriers {
            carrier.push_entries(inputs);
        }
        for path in paths.iter() {
            local.outputs.resize(path.outputs, 0.0);
            if path.program.run(inputs, &mut local.outputs) {
                let mut first = 0;
                let out = path
                    .returns
                    .iter()
                    .map(|(shape, entries)| {
                        let carrier = HigherOrderDual::from_entries(shape, &local.outputs[first..]);
                        first += entries;
                        carrier
                    })
                    .collect();
                COMPILED_STEPS.fetch_add(1, Ordering::Relaxed);
                return Some(out);
            }
        }
        ENGINE_STEPS.fetch_add(1, Ordering::Relaxed);
        if paths.len() < MAX_PATHS && !local.requested.contains(&step) {
            local.requested.insert(step.clone());
            let mut table = installed
                .table
                .lock()
                .expect("no holder of the step table panics");
            if table.pending.insert(step.clone()) {
                drop(table);
                let _ = installed
                    .queue
                    .lock()
                    .expect("no holder of the compile queue panics")
                    .send((step.clone(), inputs.clone()));
            }
        }
        None
    })
}

/// On the compiling thread: records the arm `inputs` take, compiles it and publishes it, unless
/// it is held already, the shape is full, or the step cannot be made a program (which closes
/// the shape).
fn learn(installed: &Installed, step: &HigherOrderStep, inputs: &[f64]) {
    let (recorded, returns) = match step.record(inputs) {
        Ok(recorded) => recorded,
        Err(_) => {
            close(installed, step, "the step could not be recorded");
            return;
        }
    };
    if recorded.ops.len() > MAX_OPERATIONS {
        close(
            installed,
            step,
            "the step's program is larger than MAX_OPERATIONS",
        );
        return;
    }
    {
        let table = installed
            .table
            .lock()
            .expect("no holder of the step table panics");
        let held = table.paths.get(step).map(Vec::as_slice).unwrap_or_default();
        if held.iter().any(|path| path.recorded == recorded) || held.len() >= MAX_PATHS {
            return;
        }
    }
    // A back end that panics on a program refuses it.
    let program = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        installed.backend.compile(&recorded).ok()
    }))
    .ok()
    .flatten();
    let Some(program) = program else {
        REFUSED.fetch_add(1, Ordering::Relaxed);
        close(installed, step, "the back end refused the step's program");
        return;
    };
    COMPILED.fetch_add(1, Ordering::Relaxed);
    let mut table = installed
        .table
        .lock()
        .expect("no holder of the step table panics");
    let returns: Vec<(HigherOrderShape, usize)> = returns
        .into_iter()
        .map(|shape| (shape, shape.entries()))
        .collect();
    table
        .paths
        .entry(step.clone())
        .or_default()
        .push(Arc::new(Path {
            recorded,
            outputs: returns.iter().map(|(_, entries)| entries).sum(),
            returns,
            program,
        }));
    GENERATION.fetch_add(1, Ordering::Release);
}

fn close(installed: &Installed, step: &HigherOrderStep, reason: &'static str) {
    installed
        .table
        .lock()
        .expect("no holder of the step table panics")
        .closed
        .insert(step.clone(), reason);
    GENERATION.fetch_add(1, Ordering::Release);
}

/// Each step shape closed to programs, with why: for reports and tests.
pub fn closed_shapes() -> Vec<String> {
    let Some(installed) = INSTALLED.get() else {
        return Vec::new();
    };
    let table = installed
        .table
        .lock()
        .expect("no holder of the step table panics");
    let mut closed: Vec<String> = table
        .closed
        .iter()
        .map(|(step, reason)| format!("{step:?}: {reason}"))
        .collect();
    closed.sort();
    closed
}

/// Waits until every arm handed to the compiling thread so far is done. For tests and studies
/// that must see the programs run; a fit never waits.
pub fn wait_for_queued() {
    let Some(installed) = INSTALLED.get() else {
        return;
    };
    while !installed
        .table
        .lock()
        .expect("no holder of the step table panics")
        .pending
        .is_empty()
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
