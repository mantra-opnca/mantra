//! A `generic_ode` tape run as compiled code inside a third- or fourth-order solve (issue #425).
//!
//! The Laplace closure's joint pass integrates every state on the third- or fourth-order carrier
//! (`HigherOrderDual`), and its right-hand side walks the tape once per call, each operation a
//! loop over a table of slot pairs. The same walk recorded over recorded numbers
//! ([`ExecutableModelPlan::ode_tape_record_higher_order`]) is one straight line of `f64`
//! operations, compiled here as [`super::higher_order_steps`] compiles a kernel's step: on one
//! compiling thread, never waited for, keyed by the tape, the shapes of its leaves and the
//! thread's literal shapes ([`mantra_model::literal_shapes`]), and run only where every guard of
//! the recorded branch holds, when it gives the walk's bits. Which calls a program answered
//! depends on timing and no result does.
//!
//! **A process installs a back end once** ([`install`]): the `mantra` binary. A library user,
//! the R package and every test that installs none walk the tape alone. A tape with a
//! trigonometric function (whose pair the walk may take from one fused call) is never made a
//! program, and neither is a solve whose leaves vary in time; both are counted by name
//! ([`declined`]).
//!
//! **Network calls.** A network's weights are theta-typed coordinates, so one formula per entry
//! would grow with their square. A tape with network calls is recorded over representative
//! coordinates and compiled as loops over the others ([`mantra_model::lanes::looped`],
//! [`ExecutableModelPlan::ode_tape_record_looped`]). On theta-linear third-order carriers the
//! walk evaluates a call in one fused step and on every other it walks the call's operations; the
//! program records the one this solve takes ([`mantra_model::TapeWalk`]), and the key tells the
//! two apart.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mantra_model::lanes::looped::LoopedProgram;
use mantra_model::lanes::recorded::{RecordingRefusal, ScalarProgram};
use mantra_model::{
    literal_shapes, ExecutableModelPlan, FusedPattern, HigherOrderDual, HigherOrderShape,
    LiteralShapes, TapeIdentity,
};
use mantra_types::SemanticId;

use super::compiled::{ProgramBackend, RunnableProgram};
use super::higher_order_steps::{MAX_OPERATIONS, MAX_PATHS};

/// A tape over leaves of given shapes, under given literal shapes, on one walk of its network
/// calls: the key of its programs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TapeKey {
    tape: TapeIdentity,
    /// The weights a fused step reads and the coordinates each moves along; `None` where every
    /// call is walked operation by operation. A solve on other carriers is another key.
    fused: Option<Arc<FusedPattern>>,
    shapes: Vec<HigherOrderShape>,
    literals: LiteralShapes,
}

/// What [`HigherOrderTape::run_entries`] answers: each compartment's derivative entries, one
/// after another, and the shape and entry count of each.
pub(crate) type EntriesAnswer<'a> = (&'a [f64], &'a [(HigherOrderShape, usize)]);

/// What was recorded of a branch: a straight line, or loops over the theta-typed coordinates
/// (`mantra_model::lanes::looped`) for a tape with network calls.
#[derive(PartialEq)]
enum Recording {
    Straight(ScalarProgram),
    Looped(LoopedProgram),
}

impl Recording {
    /// The operations a compilation pays for.
    fn operations(&self) -> usize {
        match self {
            Self::Straight(program) => program.ops.len(),
            Self::Looped(program) => program.operations(),
        }
    }

    fn compile(&self, backend: &dyn ProgramBackend) -> Result<Box<dyn RunnableProgram>, String> {
        match self {
            Self::Straight(program) => backend.compile(program),
            Self::Looped(program) => backend.compile_loops(program),
        }
    }
}

/// One branch: the recording it was made from, and its program.
struct Path {
    recorded: Recording,
    /// The shapes of the compartments' derivatives, and each one's entry count.
    returns: Vec<(HigherOrderShape, usize)>,
    outputs: usize,
    program: Box<dyn RunnableProgram>,
    /// Seconds spent recording and compiling.
    seconds: (f64, f64),
}

#[derive(Default)]
struct Table {
    paths: HashMap<TapeKey, Vec<Arc<Path>>>,
    closed: HashMap<TapeKey, String>,
    /// Solves that never asked for a program, by why.
    declined: BTreeMap<&'static str, u64>,
    pending: HashSet<TapeKey>,
}

/// A branch to learn: its key, the plan whose tape it is, and the inputs it took.
type Request = (TapeKey, Arc<ExecutableModelPlan>, Vec<f64>);

struct Installed {
    backend: Arc<dyn ProgramBackend>,
    table: Mutex<Table>,
    queue: Mutex<Sender<Request>>,
}

static INSTALLED: OnceLock<Installed> = OnceLock::new();
static IN_FORCE: AtomicBool = AtomicBool::new(false);
/// Bumped whenever the table gains a path or closes a key.
static GENERATION: AtomicU64 = AtomicU64::new(0);

static COMPILED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static COMPILE_NANOSECONDS: AtomicU64 = AtomicU64::new(0);
static IN_PROGRAM: AtomicU64 = AtomicU64::new(0);
static WALKED: AtomicU64 = AtomicU64::new(0);
static CLOSED_WALKS: AtomicU64 = AtomicU64::new(0);
/// The cap a caller set ([`set_max_operations`]); 0 for the constants.
static MAX_OPERATIONS_SET: AtomicUsize = AtomicUsize::new(0);

/// The largest looped program compiled where no other cap is set: about 40,000 weights of a
/// network evaluated by its fused step. Its operations are cut into functions of bounded size, so
/// compilation costs time in proportion to them (about 5 s per million), on the compiling thread.
pub const MAX_LOOPED_OPERATIONS: usize = 1 << 22;

/// Replaces the caps [`MAX_OPERATIONS`] and [`MAX_LOOPED_OPERATIONS`] by one of the caller's
/// (`MANTRA_KERNEL_JIT_MAX_OPERATIONS` for the `mantra` binary): the way past them for a tape a
/// reason of [`closed_keys`] names as too large.
pub fn set_max_operations(most: usize) {
    MAX_OPERATIONS_SET.store(most, Ordering::Relaxed);
}

/// Installs `backend` for every higher-order tape of this process from now on. Only the first
/// call installs; a later one changes nothing and returns `false`.
pub fn install(backend: Arc<dyn ProgramBackend>) -> bool {
    let (sender, receiver) = channel::<Request>();
    let installed = Installed {
        backend,
        table: Mutex::new(Table::default()),
        queue: Mutex::new(sender),
    };
    if INSTALLED.set(installed).is_err() {
        return false;
    }
    // One compiling thread, which ends with the process. It runs no part of a result: a program
    // it publishes is run only where it gives the engine's bits.
    mantra_exec::background::spawn_service("mantra-tape-compiler", move || {
        let installed = INSTALLED.get().expect("installed above");
        for (key, plan, inputs) in receiver {
            let begun = Instant::now();
            learn(installed, &key, &plan, &inputs);
            COMPILE_NANOSECONDS.fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
            installed
                .table
                .lock()
                .expect("no holder of the tape table panics")
                .pending
                .remove(&key);
        }
    });
    IN_FORCE.store(true, Ordering::Release);
    true
}

/// Holds every solve begun from now on to the walk (`true`), or lets them run programs again:
/// for a study that times the two in turn in one process. Changes nothing with no back end
/// installed, and no result ever.
pub fn walk_only(only: bool) {
    if INSTALLED.get().is_some() {
        IN_FORCE.store(!only, Ordering::Release);
    }
}

/// What the higher-order tapes of this process have done. Counts of work, never part of a
/// result.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HigherOrderTapeStatistics {
    /// Branches compiled.
    pub compiled: u64,
    /// Branches the back end refused.
    pub refused: u64,
    /// Seconds the compiling thread spent recording and compiling.
    pub compile_seconds: f64,
    /// Right-hand-side calls a program answered.
    pub in_program: u64,
    /// Calls of a closure that could hold a program that the walk answered: a branch not
    /// compiled yet, refused, too large or past [`MAX_PATHS`].
    pub walked: u64,
    /// Of those, calls under a key closed to programs: [`closed_keys`] says why.
    pub closed: u64,
}

pub fn statistics() -> HigherOrderTapeStatistics {
    HigherOrderTapeStatistics {
        compiled: COMPILED.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
        compile_seconds: COMPILE_NANOSECONDS.load(Ordering::Relaxed) as f64 * 1.0e-9,
        in_program: IN_PROGRAM.load(Ordering::Relaxed),
        walked: WALKED.load(Ordering::Relaxed),
        closed: CLOSED_WALKS.load(Ordering::Relaxed),
    }
}

/// Each key closed to programs, with why: for reports and tests.
pub fn closed_keys() -> Vec<String> {
    let Some(installed) = INSTALLED.get() else {
        return Vec::new();
    };
    let table = installed
        .table
        .lock()
        .expect("no holder of the tape table panics");
    let mut closed: Vec<String> = table
        .closed
        .iter()
        .map(|(key, reason)| {
            format!(
                "{:?} over {} leaves of shape {:?}: {reason}",
                key.tape,
                key.shapes.len(),
                key.shapes.first()
            )
        })
        .collect();
    closed.sort();
    closed
}

/// Solves that never asked for a program, by why: for reports and tests.
pub fn declined() -> Vec<(&'static str, u64)> {
    INSTALLED.get().map_or_else(Vec::new, |installed| {
        let table = installed
            .table
            .lock()
            .expect("no holder of the tape table panics");
        table.declined.iter().map(|(&why, &n)| (why, n)).collect()
    })
}

/// Counts a solve that asks for no program because of `why`.
pub(crate) fn decline(why: &'static str) {
    if let Some(installed) = INSTALLED.get().filter(|_| IN_FORCE.load(Ordering::Acquire)) {
        *installed
            .table
            .lock()
            .expect("no holder of the tape table panics")
            .declined
            .entry(why)
            .or_default() += 1;
    }
}

/// One block of a looped program ([`mantra_model::lanes::looped::Block`]). Its iterations read
/// nothing another writes, so they may run at once; its blocks run in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeldBlock {
    pub iterations: usize,
    /// Whether it is the next part of the block before it: the iterations are the same ones.
    pub continues: bool,
    /// Operations of one iteration, and of those the calls of a function and the divisions.
    pub operations: usize,
    pub calls: usize,
    pub divisions: usize,
    /// Numbers one iteration loads and stores.
    pub loads: usize,
    pub stores: usize,
}

/// One compiled branch, for reports and studies.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldProgram {
    /// The slots of the tape it is of.
    pub slots: usize,
    /// The order of the derivatives it carries.
    pub order: u8,
    /// Whether it holds a network call's fused step.
    pub fused: bool,
    /// Whether its theta-typed coordinates are in loops.
    pub looped: bool,
    /// The operations it was compiled from, and those one run performs.
    pub operations: usize,
    pub operations_run: usize,
    pub inputs: usize,
    pub outputs: usize,
    /// Empty for a program with no loops.
    pub blocks: Vec<HeldBlock>,
    /// Seconds spent recording and compiling it.
    pub record_seconds: f64,
    pub compile_seconds: f64,
}

/// Every branch compiled so far.
pub fn held_programs() -> Vec<HeldProgram> {
    let Some(installed) = INSTALLED.get() else {
        return Vec::new();
    };
    let table = installed
        .table
        .lock()
        .expect("no holder of the tape table panics");
    let mut held: Vec<HeldProgram> = table
        .paths
        .iter()
        .flat_map(|(key, paths)| {
            paths.iter().map(|path| HeldProgram {
                slots: key.tape.slots(),
                order: path.returns.first().map_or(0, |(shape, _)| shape.max_order),
                fused: key.fused.is_some(),
                looped: matches!(path.recorded, Recording::Looped(_)),
                operations: path.recorded.operations(),
                operations_run: match &path.recorded {
                    Recording::Straight(program) => program.ops.len(),
                    Recording::Looped(program) => program.operations_run(),
                },
                inputs: match &path.recorded {
                    Recording::Straight(program) => program.inputs,
                    Recording::Looped(program) => program.inputs,
                },
                outputs: path.outputs,
                blocks: match &path.recorded {
                    Recording::Straight(_) => Vec::new(),
                    Recording::Looped(program) => program
                        .blocks
                        .iter()
                        .map(|block| {
                            let (calls, divisions) = block.calls_and_divisions();
                            HeldBlock {
                                iterations: block.iterations,
                                continues: block.continues,
                                operations: block.program.ops.len(),
                                calls,
                                divisions,
                                loads: block.loads.len(),
                                stores: block.stores.len(),
                            }
                        })
                        .collect(),
                },
                record_seconds: path.seconds.0,
                compile_seconds: path.seconds.1,
            })
        })
        .collect();
    held.sort_by_key(|held| (held.order, held.fused, held.slots, held.operations));
    held
}

/// Waits until every branch handed to the compiling thread so far is done. For tests and
/// studies; a solve never waits.
pub fn wait_for_queued() {
    let Some(installed) = INSTALLED.get() else {
        return;
    };
    while !installed
        .table
        .lock()
        .expect("no holder of the tape table panics")
        .pending
        .is_empty()
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// One right-hand side's hold on its tape's programs: built once per solve, from the leaves
/// that do not change within it.
pub(crate) struct HigherOrderTape {
    installed: &'static Installed,
    state_ids: Vec<SemanticId>,
    /// The key, once a call has seen the states' shapes.
    key: Option<TapeKey>,
    /// The walk this solve takes of the tape's network calls.
    fused: Option<Arc<FusedPattern>>,
    /// The fused weights' numbers, the tail of every input.
    numbers: Vec<f64>,
    /// The shapes of the fixed leaves the walk reads and of the random leaves; their entries are
    /// the head of every input.
    head_shapes: Vec<HigherOrderShape>,
    head: usize,
    inputs: Vec<f64>,
    outputs: Vec<f64>,
    /// The derivatives the last program that held wrote, one per compartment.
    carriers: Vec<HigherOrderDual>,
    /// The table's generation `paths` was read at.
    generation: u64,
    paths: Option<Vec<Arc<Path>>>,
    /// Whether this closure has handed a branch of its key over since `paths` was read.
    requested: bool,
    /// The state leaves' shapes of the call being answered, kept across calls.
    state_shapes: Vec<HigherOrderShape>,
    /// The path that answered the last [`Self::run_entries`].
    last: Option<Arc<Path>>,
}

impl HigherOrderTape {
    /// `None` with no back end installed, for a tape with a trigonometric function, and where a leaf the tape reads is not among `fixed` and `random`.
    pub(crate) fn for_plan(
        plan: &ExecutableModelPlan,
        fixed: &BTreeMap<SemanticId, HigherOrderDual>,
        random: &BTreeMap<SemanticId, HigherOrderDual>,
    ) -> Option<Self> {
        if !IN_FORCE.load(Ordering::Acquire) {
            return None;
        }
        let installed = INSTALLED.get()?;
        if plan.ode_tape_has_trigonometry() {
            decline("the tape has a trigonometric function");
            return None;
        }
        let (fixed_ids, random_ids, state_ids) = plan.ode_tape_leaf_ids()?;
        let fixed: Vec<_> = fixed_ids
            .iter()
            .map(|id| fixed.get(id))
            .collect::<Option<_>>()?;
        let random: Vec<_> = random_ids
            .iter()
            .map(|id| random.get(id))
            .collect::<Option<_>>()?;
        let Some(walk) = plan.ode_tape_walk(&fixed) else {
            decline("the component has algebraic variables");
            return None;
        };
        let mut head_shapes = Vec::new();
        let mut inputs = Vec::new();
        let read = fixed.iter().zip(&walk.reads).filter(|(_, read)| **read);
        for leaf in read.map(|(leaf, _)| *leaf).chain(random) {
            head_shapes.push(leaf.shape());
            leaf.push_entries(&mut inputs);
        }
        Some(Self {
            installed,
            state_ids: state_ids.to_vec(),
            key: None,
            head: inputs.len(),
            fused: walk.pattern.map(Arc::new),
            numbers: walk.numbers,
            head_shapes,
            inputs,
            outputs: Vec::new(),
            carriers: Vec::new(),
            generation: u64::MAX,
            paths: None,
            requested: false,
            state_shapes: Vec::new(),
            last: None,
        })
    }

    /// Each compartment's derivative at `state`, by a program that holds; `None` where the walk
    /// must answer (and the branch is then handed to the compiling thread).
    pub(crate) fn run(
        &mut self,
        plan: &ExecutableModelPlan,
        state: &BTreeMap<SemanticId, HigherOrderDual>,
    ) -> Option<&[HigherOrderDual]> {
        self.inputs.truncate(self.head);
        for id in &self.state_ids {
            state.get(id)?.push_entries(&mut self.inputs);
        }
        self.inputs.extend_from_slice(&self.numbers);
        let mut shapes = std::mem::take(&mut self.state_shapes);
        shapes.clear();
        for id in &self.state_ids {
            match state.get(id) {
                Some(leaf) => shapes.push(leaf.shape()),
                None => {
                    self.state_shapes = shapes;
                    return None;
                }
            }
        }
        let path = self.run_inputs(plan, &shapes);
        self.state_shapes = shapes;
        let path = path?;
        let fits = self.carriers.len() == path.returns.len()
            && self
                .carriers
                .iter()
                .zip(&path.returns)
                .all(|(carrier, (shape, _))| carrier.shape() == *shape);
        let mut first = 0;
        if fits {
            for (carrier, (_, entries)) in self.carriers.iter_mut().zip(&path.returns) {
                carrier.set_entries(&self.outputs[first..]);
                first += entries;
            }
        } else {
            self.carriers = path
                .returns
                .iter()
                .map(|(shape, entries)| {
                    let carrier = HigherOrderDual::from_entries(shape, &self.outputs[first..]);
                    first += entries;
                    carrier
                })
                .collect();
        }
        Some(&self.carriers)
    }

    /// [`Self::run`] at a state given as entries (issue #437): every state leaf of shape `shape`,
    /// their entries `state` in the tape's state-leaf order. Each compartment's derivative entries,
    /// one after another, with the shape and entry count of each, by a program that holds; `None`
    /// where the walk must answer, as [`Self::run`].
    pub(crate) fn run_entries(
        &mut self,
        plan: &ExecutableModelPlan,
        state: &[f64],
        shape: HigherOrderShape,
    ) -> Option<EntriesAnswer<'_>> {
        self.inputs.truncate(self.head);
        self.inputs.extend_from_slice(state);
        self.inputs.extend_from_slice(&self.numbers);
        let mut shapes = std::mem::take(&mut self.state_shapes);
        shapes.clear();
        shapes.resize(self.state_ids.len(), shape);
        let path = self.run_inputs(plan, &shapes);
        self.state_shapes = shapes;
        let path = path?;
        // The path is held by the table as long as the process; the clone keeps the borrow of
        // `self.outputs` apart from it.
        self.last = Some(path);
        let path = self.last.as_ref().expect("set above");
        Some((&self.outputs, &path.returns))
    }

    /// The tape at `self.inputs`, whose state leaves have `state_shapes`, by a program that holds:
    /// the path that answered, its outputs in `self.outputs`.
    fn run_inputs(
        &mut self,
        plan: &ExecutableModelPlan,
        state_shapes: &[HigherOrderShape],
    ) -> Option<Arc<Path>> {
        let key_holds = self
            .key
            .as_ref()
            .is_some_and(|key| key.shapes[self.head_shapes.len()..] == *state_shapes);
        if !key_holds {
            let mut shapes = self.head_shapes.clone();
            shapes.extend_from_slice(state_shapes);
            self.key = Some(TapeKey {
                tape: plan.ode_tape_identity()?,
                fused: self.fused.clone(),
                shapes,
                literals: literal_shapes(),
            });
            self.generation = u64::MAX;
        }
        let key = self.key.as_ref().expect("set above");
        let generation = GENERATION.load(Ordering::Acquire);
        if self.generation != generation {
            let table = self
                .installed
                .table
                .lock()
                .expect("no holder of the tape table panics");
            self.paths = (!table.closed.contains_key(key))
                .then(|| table.paths.get(key).cloned().unwrap_or_default());
            drop(table);
            self.generation = generation;
            self.requested = false;
        }
        let Some(paths) = self.paths.as_ref() else {
            WALKED.fetch_add(1, Ordering::Relaxed);
            CLOSED_WALKS.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        for path in paths {
            self.outputs.resize(path.outputs, 0.0);
            if !path.program.run(&self.inputs, &mut self.outputs) {
                continue;
            }
            IN_PROGRAM.fetch_add(1, Ordering::Relaxed);
            return Some(path.clone());
        }
        WALKED.fetch_add(1, Ordering::Relaxed);
        if paths.len() < MAX_PATHS && !self.requested {
            self.requested = true;
            let mut table = self
                .installed
                .table
                .lock()
                .expect("no holder of the tape table panics");
            if table.pending.insert(key.clone()) {
                drop(table);
                let _ = self
                    .installed
                    .queue
                    .lock()
                    .expect("no holder of the compile queue panics")
                    .send((key.clone(), Arc::new(plan.clone()), self.inputs.clone()));
            }
        }
        None
    }
}

/// On the compiling thread: records the branch `inputs` take under the key's literal shapes,
/// compiles it and publishes it, unless it is held already, the key is full, or the tape cannot
/// be made a program (which closes the key).
fn learn(installed: &Installed, key: &TapeKey, plan: &ExecutableModelPlan, inputs: &[f64]) {
    let begun = Instant::now();
    let recorded = record(key, plan, inputs);
    let record_seconds = begun.elapsed().as_secs_f64();
    let (recorded, returns) = match recorded {
        Ok(recorded) => recorded,
        Err(reason) => {
            close(
                installed,
                key,
                format!("the tape could not be recorded: {reason}"),
            );
            return;
        }
    };
    let most = match (MAX_OPERATIONS_SET.load(Ordering::Relaxed), &recorded) {
        (0, Recording::Straight(_)) => MAX_OPERATIONS,
        (0, Recording::Looped(_)) => MAX_LOOPED_OPERATIONS,
        (most, _) => most,
    };
    if recorded.operations() > most {
        close(
            installed,
            key,
            format!(
                "the tape's program of {} operations is larger than the {most} compiled \
                 (MANTRA_KERNEL_JIT_MAX_OPERATIONS sets another cap)",
                recorded.operations()
            ),
        );
        return;
    }
    {
        let table = installed
            .table
            .lock()
            .expect("no holder of the tape table panics");
        let held = table.paths.get(key).map(Vec::as_slice).unwrap_or_default();
        if held.iter().any(|path| path.recorded == recorded) || held.len() >= MAX_PATHS {
            return;
        }
    }
    let begun = Instant::now();
    // A back end that panics on a program refuses it.
    let program = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        recorded.compile(installed.backend.as_ref())
    }))
    .unwrap_or_else(|_| Err("it panicked".into()));
    let program = match program {
        Ok(program) => program,
        Err(reason) => {
            REFUSED.fetch_add(1, Ordering::Relaxed);
            close(
                installed,
                key,
                format!("the back end refused the tape's program: {reason}"),
            );
            return;
        }
    };
    let compile_seconds = begun.elapsed().as_secs_f64();
    COMPILED.fetch_add(1, Ordering::Relaxed);
    let returns: Vec<(HigherOrderShape, usize)> = returns
        .into_iter()
        .map(|shape| (shape, shape.entries()))
        .collect();
    let mut table = installed
        .table
        .lock()
        .expect("no holder of the tape table panics");
    table
        .paths
        .entry(key.clone())
        .or_default()
        .push(Arc::new(Path {
            recorded,
            outputs: returns.iter().map(|(_, entries)| entries).sum(),
            returns,
            program,
            seconds: (record_seconds, compile_seconds),
        }));
    GENERATION.fetch_add(1, Ordering::Release);
}

/// The branch `inputs` take of the key's walk, with the shapes of the compartments' derivatives.
fn record(
    key: &TapeKey,
    plan: &ExecutableModelPlan,
    inputs: &[f64],
) -> Result<(Recording, Vec<HigherOrderShape>), RecordingRefusal> {
    if plan.ode_tape_has_network_calls() {
        return plan
            .ode_tape_record_looped(&key.literals, key.fused.as_deref(), &key.shapes, inputs)
            .map(|(program, returns)| (Recording::Looped(program), returns));
    }
    key.literals
        .install(|| plan.ode_tape_record_higher_order(&key.shapes, inputs))
        .map(|(program, returns)| (Recording::Straight(program), returns))
}

fn close(installed: &Installed, key: &TapeKey, reason: String) {
    installed
        .table
        .lock()
        .expect("no holder of the tape table panics")
        .closed
        .insert(key.clone(), reason);
    GENERATION.fetch_add(1, Ordering::Release);
}
