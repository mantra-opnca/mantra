//! Kernel steps run as recorded programs (issue #425).
//!
//! A [`ProgramBackend`] turns a [`ScalarProgram`] into something that runs it: the interpreter
//! here ([`Interpreter`]), or machine code from the optional `mantra-kernel-jit` crate, which
//! this crate does not depend on. [`CompiledSteps`] holds, for one back end, the step programs
//! met so far; a kernel program given one runs each one-compartment step through them.
//!
//! **A step is run by a program or by the engine's step, and gives the same bits either way.**
//! A recorded program is one arm of the step, guarded. A step whose numbers take an arm no
//! program holds yet is taken by the engine's own step, and then recorded at those numbers,
//! staged ([`super::staging`]) and handed to the back end, so the next step on that arm runs
//! compiled. Which steps ran compiled therefore depends on what other subjects and threads met
//! first; no result does. A back end that refuses a program, and an arm past
//! [`MAX_PATHS`], leave that arm to the engine's step.
//!
//! The decay factors of a step, which read only the rates and the interval, are the staged
//! program's early half and are formed once per interval, as the engine's step reads them from
//! its previous step where the interval recurs.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use mantra_model::lanes::looped::{LoopedProgram, LoopedScratch};
use mantra_model::lanes::recorded::{ScalarProgram, ScalarScratch};
use mantra_model::lanes::JetAlgebra;
use mantra_model::{FirstOrderFixed, FlatCarrier, SecondOrderFixed};

use super::staging::stage;
use super::step_program::{OneCompartmentStep, StepOrder};
use crate::kernel_steps::one_compartment::OneCompartmentLanes;
use crate::kernel_steps::{Elapsed, LaneKernel};
use crate::prepared::RecordKind;

/// A program ready to run.
pub trait RunnableProgram: Send + Sync {
    /// The program at `inputs`: `true` with `outputs` written where every guard held, `false`
    /// where one failed. Bit for bit [`ScalarProgram::evaluate`].
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool;
}

/// What makes a recorded program runnable.
pub trait ProgramBackend: Send + Sync {
    /// The back end's name, for reports.
    fn name(&self) -> &'static str;
    /// `program`, runnable, or why not. A refusal leaves the steps of that arm to the engine.
    fn compile(
        &self,
        program: &ScalarProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String>;

    /// [`Self::compile`] of a program with loops ([`LoopedProgram::evaluate`]'s bits). A back end
    /// that writes no loops refuses.
    fn compile_loops(
        &self,
        _program: &LoopedProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        Err(format!("the {} back end writes no loops", self.name()))
    }
}

/// The back end that interprets: [`ScalarProgram::evaluate`]. It holds the driver and the
/// staging to the engine's bits with no code generator, and is what a compiled back end is
/// measured against.
pub struct Interpreter;

struct Interpreted(ScalarProgram);

thread_local! {
    static SCRATCH: RefCell<ScalarScratch> = RefCell::new(ScalarScratch::default());
}

impl RunnableProgram for Interpreted {
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        SCRATCH.with(|scratch| self.0.evaluate(inputs, outputs, &mut scratch.borrow_mut()))
    }
}

struct InterpretedLoops(LoopedProgram);

thread_local! {
    static LOOPED_SCRATCH: RefCell<LoopedScratch> = RefCell::new(LoopedScratch::default());
}

impl RunnableProgram for InterpretedLoops {
    fn run(&self, inputs: &[f64], outputs: &mut [f64]) -> bool {
        LOOPED_SCRATCH.with(|scratch| self.0.evaluate(inputs, outputs, &mut scratch.borrow_mut()))
    }
}

impl ProgramBackend for Interpreter {
    fn name(&self) -> &'static str {
        "interpreter"
    }

    fn compile(
        &self,
        program: &ScalarProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        Ok(Box::new(Interpreted(program.clone())))
    }

    fn compile_loops(
        &self,
        program: &LoopedProgram,
    ) -> std::result::Result<Box<dyn RunnableProgram>, String> {
        Ok(Box::new(InterpretedLoops(program.clone())))
    }
}

/// The most arms of one step shape that are compiled. The one-compartment step has fewer.
pub const MAX_PATHS: usize = 8;

/// One arm of a step, staged and runnable.
struct Path {
    /// The recording it was made from: two recordings of one arm are one path.
    recorded: ScalarProgram,
    early: Box<dyn RunnableProgram>,
    late: Box<dyn RunnableProgram>,
    carried: usize,
}

/// What a [`CompiledSteps`] has done. Counts of work, never part of a result: which steps ran
/// compiled depends on the order in which threads met each arm.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StepStatistics {
    /// Arms compiled.
    pub paths: u64,
    /// Arms the back end refused.
    pub refused: u64,
    /// Seconds spent recording, staging and compiling.
    pub compile_seconds: f64,
    /// Steps a program ran.
    pub compiled_steps: u64,
    /// Steps the engine's step ran: an arm not yet compiled, refused, or past [`MAX_PATHS`].
    pub engine_steps: u64,
    /// Steps that read their decay factors from the step before.
    pub factors_reused: u64,
}

/// The step programs of one back end, shared by every subject and thread that steps under it.
pub struct CompiledSteps<'b> {
    backend: &'b dyn ProgramBackend,
    /// A step is recorded over every arm, as one program with no guard.
    every_arm: bool,
    paths: Mutex<HashMap<OneCompartmentStep, Vec<Arc<Path>>>>,
    compiled: AtomicU64,
    refused: AtomicU64,
    compile_nanoseconds: AtomicU64,
    compiled_steps: AtomicU64,
    engine_steps: AtomicU64,
    factors_reused: AtomicU64,
}

impl<'b> CompiledSteps<'b> {
    /// No step compiled yet.
    pub fn new(backend: &'b dyn ProgramBackend) -> Self {
        Self::recording(backend, false)
    }

    /// No step compiled yet, and each shape's step to be recorded over every arm
    /// (`OneCompartmentStep::record_all_arms`): one program per shape, which computes both
    /// sides of each of the step's decisions and selects, and which no step leaves. The form a
    /// back end needs that cannot hand a step back to the engine part way through a batch.
    pub fn every_arm(backend: &'b dyn ProgramBackend) -> Self {
        Self::recording(backend, true)
    }

    fn recording(backend: &'b dyn ProgramBackend, every_arm: bool) -> Self {
        Self {
            backend,
            every_arm,
            paths: Mutex::new(HashMap::new()),
            compiled: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            compile_nanoseconds: AtomicU64::new(0),
            compiled_steps: AtomicU64::new(0),
            engine_steps: AtomicU64::new(0),
            factors_reused: AtomicU64::new(0),
        }
    }

    /// The back end's name.
    pub fn backend(&self) -> &'static str {
        self.backend.name()
    }

    /// What has been compiled and run so far.
    pub fn statistics(&self) -> StepStatistics {
        StepStatistics {
            paths: self.compiled.load(Ordering::Relaxed),
            refused: self.refused.load(Ordering::Relaxed),
            compile_seconds: self.compile_nanoseconds.load(Ordering::Relaxed) as f64 * 1.0e-9,
            compiled_steps: self.compiled_steps.load(Ordering::Relaxed),
            engine_steps: self.engine_steps.load(Ordering::Relaxed),
            factors_reused: self.factors_reused.load(Ordering::Relaxed),
        }
    }

    fn known(&self, shape: OneCompartmentStep) -> Vec<Arc<Path>> {
        self.paths
            .lock()
            .expect("no holder of the step table panics")
            .get(&shape)
            .cloned()
            .unwrap_or_default()
    }

    /// The arm `inputs` take, compiled: the path already held for it, or a new one. `None`
    /// where the step cannot be recorded there, the back end refuses it, or the shape is full.
    fn learn(&self, shape: OneCompartmentStep, inputs: &[f64]) -> Option<Arc<Path>> {
        let begun = Instant::now();
        let (recorded, _) = if self.every_arm {
            shape.record_all_arms(inputs)
        } else {
            shape.record(inputs)
        }
        .ok()?;
        {
            let table = self
                .paths
                .lock()
                .expect("no holder of the step table panics");
            let held = table.get(&shape).map(Vec::as_slice).unwrap_or_default();
            if let Some(path) = held.iter().find(|path| path.recorded == recorded) {
                return Some(Arc::clone(path));
            }
            if held.len() >= MAX_PATHS {
                return None;
            }
        }
        // Compiled outside the lock: a second thread on the same arm compiles it too, and one
        // of the two is kept.
        let staged = stage(&recorded, |input| input < shape.interval_inputs());
        let compiled = self
            .backend
            .compile(&staged.early)
            .and_then(|early| Ok((early, self.backend.compile(&staged.late)?)));
        let Ok((early, late)) = compiled else {
            self.refused.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let path = Arc::new(Path {
            carried: staged.carried(),
            recorded,
            early,
            late,
        });
        let mut table = self
            .paths
            .lock()
            .expect("no holder of the step table panics");
        let held = table.entry(shape).or_default();
        if let Some(path) = held.iter().find(|held| held.recorded == path.recorded) {
            return Some(Arc::clone(path));
        }
        if held.len() >= MAX_PATHS {
            return None;
        }
        held.push(Arc::clone(&path));
        self.compiled.fetch_add(1, Ordering::Relaxed);
        self.compile_nanoseconds
            .fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Some(path)
    }
}

/// A fixed carrier a step program is recorded on.
pub(crate) trait StepCarrier: JetAlgebra<Scalar = f64> + FlatCarrier<f64> {
    const ORDER: StepOrder;
}

impl<const N: usize> StepCarrier for FirstOrderFixed<N> {
    const ORDER: StepOrder = StepOrder::First(N);
}

impl<const N: usize> StepCarrier for SecondOrderFixed<N> {
    const ORDER: StepOrder = StepOrder::Second(N);
}

/// What a path's early program made of the last interval it was run at.
enum Factors {
    /// Not run yet under these rates.
    None,
    /// The early program held at the interval of these bits, and `carried` is what it returned.
    Held(u64),
    /// A guard of the early program failed at the interval of these bits: the interval is not
    /// on this arm.
    Stopped(u64),
}

/// A path as one pass uses it: the programs, and the factors of the last interval.
struct PathInUse {
    path: Arc<Path>,
    factors: Factors,
    carried: Vec<f64>,
}

impl PathInUse {
    fn new(path: Arc<Path>) -> Self {
        Self {
            carried: vec![0.0; path.carried],
            factors: Factors::None,
            path,
        }
    }
}

/// What a pass holds to run its steps compiled.
struct Compiled<'a> {
    steps: &'a CompiledSteps<'a>,
    shape: OneCompartmentStep,
    /// The arms known, the one that ran the last step first: consecutive steps mostly share
    /// their arm.
    paths: Vec<PathInUse>,
    /// The step's inputs (rates, interval, amounts), then what the early program carried.
    inputs: Vec<f64>,
    outputs: Vec<f64>,
    compiled_steps: u64,
    engine_steps: u64,
    factors_reused: u64,
}

impl Drop for Compiled<'_> {
    fn drop(&mut self) {
        let steps = self.steps;
        steps
            .compiled_steps
            .fetch_add(self.compiled_steps, Ordering::Relaxed);
        steps
            .engine_steps
            .fetch_add(self.engine_steps, Ordering::Relaxed);
        steps
            .factors_reused
            .fetch_add(self.factors_reused, Ordering::Relaxed);
    }
}

/// The one-compartment lane kernel at one lane, its steps run by programs where one holds the
/// step's arm. Doses and read-outs are the lane kernel's own.
pub(crate) struct CompiledOneCompartment<'a, C: StepCarrier> {
    inner: OneCompartmentLanes<'a, C>,
    compiled: Option<Compiled<'a>>,
}

impl<C: StepCarrier> Clone for CompiledOneCompartment<'_, C> {
    /// The copy a lane pass keeps at rest takes doses and is read, and is never stepped: it
    /// carries the amounts and no programs.
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            compiled: None,
        }
    }
}

impl<'a, C: StepCarrier> CompiledOneCompartment<'a, C> {
    /// `inner` with its steps run through `steps`, or through the engine's step alone where
    /// the carrier's width has no step programs.
    pub(crate) fn new(inner: OneCompartmentLanes<'a, C>, steps: &'a CompiledSteps<'a>) -> Self {
        let rates = inner.rates;
        let compiled = OneCompartmentStep::new(C::ORDER, rates.ka.is_some()).map(|shape| {
            let mut inputs = Vec::with_capacity(shape.inputs() + 8 * shape.entries());
            rates.v.push_entries(&mut inputs);
            rates.k.push_entries(&mut inputs);
            if let (Some(ka), Some(ka_minus_k)) = (&rates.ka, rates.ka_minus_k()) {
                ka.push_entries(&mut inputs);
                ka_minus_k.push_entries(&mut inputs);
            }
            Compiled {
                steps,
                shape,
                paths: steps.known(shape).into_iter().map(PathInUse::new).collect(),
                inputs,
                outputs: vec![0.0; shape.outputs()],
                compiled_steps: 0,
                engine_steps: 0,
                factors_reused: 0,
            }
        });
        Self { inner, compiled }
    }
}

impl<C: StepCarrier> LaneKernel<C> for CompiledOneCompartment<'_, C> {
    fn executes(&self, kind: RecordKind) -> bool {
        self.inner.executes(kind)
    }

    fn advance(&mut self, elapsed: &Elapsed<C>) -> bool {
        let (Some(compiled), Elapsed::Fixed(interval)) = (self.compiled.as_mut(), elapsed) else {
            return self.inner.advance(elapsed);
        };
        // An interval that is zero, negative or not a number: the engine's step, which returns
        // at once on a zero and whose pass reports the others.
        if interval.is_nan() || *interval <= 0.0 {
            return self.inner.advance(elapsed);
        }
        let shape = compiled.shape;
        let amounts = &mut self.inner.amounts;
        compiled.inputs.truncate(shape.rate_inputs());
        compiled.inputs.push(*interval);
        amounts.central.push_entries(&mut compiled.inputs);
        amounts.gut.push_entries(&mut compiled.inputs);
        amounts.infusion_rate.push_entries(&mut compiled.inputs);
        let whole = compiled.inputs.len();
        let bits = interval.to_bits();
        for index in 0..compiled.paths.len() {
            let in_use = &mut compiled.paths[index];
            // The early program reads the rates, which a pass holds, and the interval: at the
            // bits of the interval it last ran at, it gives what it gave.
            match in_use.factors {
                Factors::Held(at) if at == bits => compiled.factors_reused += 1,
                Factors::Stopped(at) if at == bits => continue,
                _ => {
                    if !in_use.path.early.run(&compiled.inputs, &mut in_use.carried) {
                        in_use.factors = Factors::Stopped(bits);
                        continue;
                    }
                    in_use.factors = Factors::Held(bits);
                }
            }
            compiled.inputs.extend_from_slice(&in_use.carried);
            let held = in_use
                .path
                .late
                .run(&compiled.inputs, &mut compiled.outputs);
            compiled.inputs.truncate(whole);
            if held {
                let entries = shape.entries();
                amounts.central = C::from_entries(&compiled.outputs);
                amounts.gut = C::from_entries(&compiled.outputs[entries..]);
                compiled.compiled_steps += 1;
                if index > 0 {
                    compiled.paths.swap(0, index);
                }
                return false;
            }
        }
        // No program holds this arm: the engine's step takes it, and the arm is compiled for
        // the steps after it.
        compiled.engine_steps += 1;
        if compiled.paths.len() < MAX_PATHS {
            if let Some(path) = compiled.steps.learn(shape, &compiled.inputs) {
                if !compiled
                    .paths
                    .iter()
                    .any(|held| Arc::ptr_eq(&held.path, &path))
                {
                    compiled.paths.push(PathInUse::new(path));
                }
            }
        }
        self.inner.advance(elapsed)
    }

    fn dose(&mut self, kind: RecordKind, lanes: bool, number: f64) -> bool {
        self.inner.dose(kind, lanes, number)
    }

    fn read_out(&self, endpoint: &[u32]) -> C {
        self.inner.read_out(endpoint)
    }
}
