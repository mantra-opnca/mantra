//! Higher-order one-compartment steps run as compiled programs (issue #425).
//!
//! A Laplace closure's joint pass carries every quantity on the third- or fourth-order carrier
//! (`HigherOrderDual`), whose arithmetic is a loop over a table of slot pairs. The same step
//! recorded on that carrier ([`HigherOrderStep`]) is one straight line of `f64` operations, and
//! compiled to machine code it runs 1.6x to 5x faster than the carrier's own arithmetic at widths
//! 9 to 5 (`validation/kernel_program/`), holding its bits. The program grows with the fourth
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

use mantra_model::lanes::recorded::ScalarProgram;
use mantra_model::HigherOrderDual;

use super::compiled::{ProgramBackend, RunnableProgram};
use super::step_program::HigherOrderStep;

/// The largest program compiled: a bound on the code generator's memory and time. A step of a
/// wider carrier stays the engine's. At width 9 (order four, Hessian-graded) the oral step is
/// about 96,000 operations and compiles in about 1.2 s.
pub const MAX_OPERATIONS: usize = 1 << 18;
/// The most arms of one step shape that are compiled.
pub const MAX_PATHS: usize = 8;

/// One arm: the recording it was made from, and its program.
struct Path {
    recorded: ScalarProgram,
    /// The shapes of the central and depot amounts the arm returns.
    returns: [mantra_model::HigherOrderShape; 2],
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
static MIXED_SHAPES: AtomicU64 = AtomicU64::new(0);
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
                learn(installed, step, &inputs);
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
    /// yet, refused, too large, past [`MAX_PATHS`], or carriers of different shapes.
    pub engine_steps: u64,
    /// Of those, steps whose rates had different shapes, which no program is recorded for.
    pub mixed_shapes: u64,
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
        mixed_shapes: MIXED_SHAPES.load(Ordering::Relaxed),
        closed_steps: CLOSED_STEPS.load(Ordering::Relaxed),
    }
}

/// Whether a back end is installed: with none, a step asks nothing more.
#[inline]
pub(crate) fn in_force() -> bool {
    IN_FORCE.load(Ordering::Acquire)
}

/// A one-compartment step's rates on the higher-order carrier, as the engine formed them: `v`,
/// `k` and, with a depot, `ka` and `ka - k`.
#[derive(Clone, Copy)]
pub(crate) struct OneCompartmentRateCarriers<'a> {
    pub(crate) v: &'a HigherOrderDual,
    pub(crate) k: &'a HigherOrderDual,
    pub(crate) absorption: Option<(&'a HigherOrderDual, &'a HigherOrderDual)>,
}

/// Bumped whenever the shared table gains a path or closes a shape: a thread's cache of it is
/// current while its generation is this one.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// A thread's view of the shared table, and the buffers its steps reuse.
#[derive(Default)]
struct Local {
    generation: u64,
    paths: HashMap<HigherOrderStep, Option<Vec<Arc<Path>>>>,
    /// Shapes this thread has handed an arm of to the compiling thread since the table last
    /// changed: it asks no more until it does.
    requested: HashSet<HigherOrderStep>,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
}

thread_local! {
    static LOCAL: RefCell<Local> = RefCell::new(Local::default());
}

/// Steps the one-compartment amounts over `interval` under `rates` by a compiled program, where
/// one holds the arm: `true` with `central` and `gut` written, the engine's bits. `false` where
/// the engine's step must take it; the arm is then queued for compiling.
pub(crate) fn advance(
    central: &mut HigherOrderDual,
    gut: &mut HigherOrderDual,
    infusion_rate: &HigherOrderDual,
    interval: f64,
    rates: OneCompartmentRateCarriers<'_>,
) -> bool {
    let Some(installed) = INSTALLED.get() else {
        return false;
    };
    // An interval that is zero, negative or not a number: the engine's step, which returns at
    // once on a zero and reports the others.
    if interval.is_nan() || interval <= 0.0 {
        return false;
    }
    let absorption = rates.absorption;
    let shape = rates.v.shape();
    let same = [rates.k.shape()]
        .into_iter()
        .chain(
            absorption
                .iter()
                .flat_map(|(ka, ka_minus_k)| [ka.shape(), ka_minus_k.shape()]),
        )
        .all(|other| other == shape);
    if !same {
        ENGINE_STEPS.fetch_add(1, Ordering::Relaxed);
        MIXED_SHAPES.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let step = HigherOrderStep::new(
        shape,
        [central.shape(), gut.shape(), infusion_rate.shape()],
        absorption.is_some(),
    );
    LOCAL.with(|local| {
        let mut local = local.borrow_mut();
        let local = &mut *local;
        let generation = GENERATION.load(Ordering::Acquire);
        if local.generation != generation {
            local.paths.clear();
            local.requested.clear();
            local.generation = generation;
        }
        let paths = local.paths.entry(step).or_insert_with(|| {
            let table = installed
                .table
                .lock()
                .expect("no holder of the step table panics");
            (!table.closed.contains_key(&step))
                .then(|| table.paths.get(&step).cloned().unwrap_or_default())
        });
        let Some(paths) = paths else {
            ENGINE_STEPS.fetch_add(1, Ordering::Relaxed);
            CLOSED_STEPS.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let inputs = &mut local.inputs;
        inputs.clear();
        rates.v.push_entries(inputs);
        rates.k.push_entries(inputs);
        if let Some((ka, ka_minus_k)) = absorption {
            ka.push_entries(inputs);
            ka_minus_k.push_entries(inputs);
        }
        inputs.push(interval);
        central.push_entries(inputs);
        gut.push_entries(inputs);
        infusion_rate.push_entries(inputs);
        for path in paths.iter() {
            let [central_shape, gut_shape] = path.returns;
            let entries = central_shape.entries();
            local.outputs.resize(entries + gut_shape.entries(), 0.0);
            if path.program.run(inputs, &mut local.outputs) {
                *central = HigherOrderDual::from_entries(&central_shape, &local.outputs);
                *gut = HigherOrderDual::from_entries(&gut_shape, &local.outputs[entries..]);
                COMPILED_STEPS.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        ENGINE_STEPS.fetch_add(1, Ordering::Relaxed);
        if paths.len() < MAX_PATHS && local.requested.insert(step) {
            let mut table = installed
                .table
                .lock()
                .expect("no holder of the step table panics");
            if table.pending.insert(step) {
                drop(table);
                let _ = installed
                    .queue
                    .lock()
                    .expect("no holder of the compile queue panics")
                    .send((step, inputs.clone()));
            }
        }
        false
    })
}

/// On the compiling thread: records the arm `inputs` take, compiles it and publishes it, unless
/// it is held already, the shape is full, or the step cannot be made a program (which closes
/// the shape).
fn learn(installed: &Installed, step: HigherOrderStep, inputs: &[f64]) {
    let (recorded, returns) = match step.record(inputs) {
        Ok((recorded, _, returns)) => (recorded, returns),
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
        let held = table
            .paths
            .get(&step)
            .map(Vec::as_slice)
            .unwrap_or_default();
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
    table.paths.entry(step).or_default().push(Arc::new(Path {
        recorded,
        returns,
        program,
    }));
    GENERATION.fetch_add(1, Ordering::Release);
}

fn close(installed: &Installed, step: HigherOrderStep, reason: &'static str) {
    installed
        .table
        .lock()
        .expect("no holder of the step table panics")
        .closed
        .insert(step, reason);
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
