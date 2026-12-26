//! A step attempt of `rodas4_static_bdf` as one recorded source (issue #483): the right-hand side
//! and the Jacobian's differences at the step's start ([`linearise`]), then the elimination with
//! its pivot tests, the six stages and the error estimate ([`attempt`]).
//!
//! Two programs, because a rejected step is tried again from the same state: the second alone runs
//! again. Each is recorded over the tape walked in place, so a decision of the tape is guarded at
//! each evaluation by itself; it is compacted, and staged by what a solve holds fixed (the
//! parameters, the inflows and the tolerances), whose operations then run once a solve.
//!
//! The drive's own form (`rodas4_jet_stages` over [`super::FixedOrder`]) is the reference: a
//! program gives its bits wherever the guards hold, and that form runs wherever one does not. So
//! no result depends on which ran, nor on which thread recorded first.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};

use mantra_model::lanes::recorded::{record, Recorded};
use mantra_model::lanes::{LaneMask, LaneScalar};
use mantra_model::ExecutableModelPlan;

use super::Elimination;
use crate::kernel_program::compiled::{ProgramBackend, RunnableProgram};
use crate::kernel_program::staging::{compact, stage};
use crate::kernel_program::tape_program::MAX_VARIANTS;
use crate::rodas4::{FD_RELATIVE_STEP, FD_STEP_FLOOR, RODAS4, STAGES};

/// The most recordings of one part that may be refused before no more are tried.
const MAX_REFUSALS: usize = 16;

/// The right-hand side at `y`, then the Jacobian's entries row by row: the operations of
/// `build_sparse_jet_fd_jacobian`. `None` where an evaluation is not finite.
fn linearise<L: LaneScalar>(
    of: &Elimination,
    mut rhs: impl FnMut(&[L]) -> Option<Vec<L>>,
    y: &[L],
) -> Option<Vec<L>> {
    let finite = |f: &[L]| {
        let mut all = L::Mask::splat(true);
        for value in f {
            all = all.and(value.is_finite());
        }
        all.all()
    };
    let floor = L::splat(FD_STEP_FLOOR);
    let steps: Vec<L> = y
        .iter()
        .map(|&base| {
            let size = base.abs();
            L::splat(FD_RELATIVE_STEP) * L::select(size.less_than(floor), floor, size)
        })
        .collect();
    let f0 = rhs(y)?;
    if !finite(&f0) {
        return None;
    }
    let pattern = &of.jacobian;
    let mut groups = Vec::with_capacity(pattern.groups.len());
    let mut group_of = vec![0; y.len()];
    for (group, columns) in pattern.groups.iter().enumerate() {
        let mut moved = y.to_vec();
        for &column in columns {
            group_of[column] = group;
            moved[column] = y[column] + steps[column];
        }
        let f1 = rhs(&moved)?;
        if !finite(&f1) {
            return None;
        }
        groups.push(f1);
    }
    let mut out = f0.clone();
    for (row, columns) in pattern.rows.iter().enumerate() {
        for &column in columns {
            let difference = groups[group_of[column]][row] - f0[row];
            out.push(difference * (L::splat(1.0) / steps[column]));
        }
    }
    Some(out)
}

/// What one attempt reads beside the right-hand side.
struct Start<'a, L> {
    y: &'a [L],
    f0: &'a [L],
    jacobian: &'a [L],
    dt: L,
    rtol: L,
    atol: &'a [L],
}

/// The new state, the six stages and the error norm: the operations of `rodas4_jet_stages`.
/// `None` where a pivot is refused.
fn attempt<L: LaneScalar>(
    of: &Elimination,
    mut rhs: impl FnMut(&[L]) -> Option<Vec<L>>,
    at: &Start<'_, L>,
) -> Option<Vec<L>> {
    let shift = L::splat(1.0) / (L::splat(RODAS4.gamma) * at.dt);
    let mut factors = Vec::new();
    of.factor(at.jacobian, shift, &mut factors).ok()?;
    let mut room = Vec::new();
    let mut stages: Vec<Vec<L>> = Vec::with_capacity(STAGES);
    let mut point = at.y.to_vec();
    for stage in 0..STAGES {
        point = at.y.to_vec();
        for (k, &weight) in stages.iter().zip(&RODAS4.a[stage]) {
            if weight != 0.0 {
                for (u, &k) in point.iter_mut().zip(k) {
                    *u += k * L::splat(weight);
                }
            }
        }
        let mut r = if stage == 0 {
            at.f0.to_vec()
        } else {
            rhs(&point)?
        };
        for (k, &weight) in stages.iter().zip(&RODAS4.c[stage]) {
            if weight != 0.0 {
                let scale = L::splat(weight) / at.dt;
                for (r, &k) in r.iter_mut().zip(k) {
                    *r += k * scale;
                }
            }
        }
        of.solve(&factors, &mut r, &mut room);
        stages.push(r);
    }
    let mut new = point;
    for (y, &k) in new.iter_mut().zip(&stages[STAGES - 1]) {
        *y += k;
    }
    let mut sum = L::splat(0.0);
    for (i, &y) in at.y.iter().enumerate() {
        // `f64::max`, whose first argument is a number here.
        let (before, after) = (y.abs(), new[i].abs());
        let size = L::select(before.less_than(after), after, before);
        let e = stages[STAGES - 1][i] / (at.atol[i] + at.rtol * size);
        sum += e * e;
    }
    let norm = (sum / L::splat(at.y.len() as f64)).sqrt();
    new.extend(stages.into_iter().flatten());
    new.push(norm);
    Some(new)
}

/// A part on one path of its decisions, runnable: what a solve holds fixed, and the rest.
struct Arm {
    early: Box<dyn RunnableProgram>,
    late: Box<dyn RunnableProgram>,
    carried: usize,
}

/// The arms of one part, shared by every solve that runs it. The lock is only ever tried, as
/// `tape_program`'s is: a compilation may need the workers that would wait.
#[derive(Default)]
struct Arms {
    made: Mutex<Vec<Arc<Arm>>>,
    recording: Mutex<()>,
    refusals: AtomicUsize,
}

/// The two parts of one right-hand side's step.
#[derive(Default)]
pub(super) struct StepPrograms {
    parts: [Arms; 2],
}

const LINEARISE: usize = 0;
const ATTEMPT: usize = 1;

/// An arm at one solve's parameters, and what its early program made of them.
struct Held {
    arm: Arc<Arm>,
    numbers: Vec<f64>,
}

/// One solve's hold on the programs of its step.
pub(super) struct WholeStep<'p> {
    plan: &'p ExecutableModelPlan,
    programs: Arc<StepPrograms>,
    backend: Arc<dyn ProgramBackend>,
    /// The compartment of each state leaf; empty where they are the compartments in order.
    state_compartment: Vec<usize>,
    /// How many fixed leaves come before the random ones.
    fixed: usize,
    leaves: usize,
    states: usize,
    /// The leaves, the inflows, `rtol` and `atol`, which a solve holds; then the state, the
    /// right-hand side there, the Jacobian's entries and the step. An arm's carried numbers follow.
    inputs: Vec<f64>,
    held: usize,
    all: usize,
    arms: [Vec<Held>; 2],
    /// How many of the shared arms were looked at.
    seen: [usize; 2],
    outputs: [Vec<f64>; 2],
}

/// What a solve holds fixed.
pub(super) struct Fixed<'a> {
    pub(super) fixed: &'a [f64],
    pub(super) random: &'a [f64],
    pub(super) state_compartment: &'a [usize],
    pub(super) rates: &'a [f64],
    pub(super) rtol: f64,
    pub(super) atol: &'a [f64],
}

impl<'p> WholeStep<'p> {
    pub(super) fn new(
        plan: &'p ExecutableModelPlan,
        programs: Arc<StepPrograms>,
        backend: Arc<dyn ProgramBackend>,
        entries: usize,
        of: &Fixed<'_>,
    ) -> Self {
        let states = of.atol.len();
        let mut inputs = [of.fixed, of.random, of.rates].concat();
        inputs.resize(of.fixed.len() + of.random.len() + states, 0.0);
        inputs.push(of.rtol);
        inputs.extend(of.atol);
        let held = inputs.len();
        let all = held + 2 * states + entries + 1;
        inputs.resize(all, 0.0);
        Self {
            plan,
            programs,
            backend,
            state_compartment: of.state_compartment.to_vec(),
            fixed: of.fixed.len(),
            leaves: of.fixed.len() + of.random.len(),
            states,
            inputs,
            held,
            all,
            arms: Default::default(),
            seen: [0; 2],
            outputs: [
                vec![0.0; states + entries],
                vec![0.0; states * (1 + STAGES) + 1],
            ],
        }
    }

    /// The right-hand side at `y` and the Jacobian's entries, or `None` where no program answers.
    pub(super) fn linearise(
        &mut self,
        of: &Elimination,
        y: impl Iterator<Item = f64>,
    ) -> Option<(&[f64], &[f64])> {
        self.put(0, y);
        if !self.answer(LINEARISE, of) {
            return None;
        }
        Some(self.outputs[LINEARISE].split_at(self.states))
    }

    /// The new state, the stages one after another and the error norm of a step of `dt` from `y`,
    /// or `None` where no program answers.
    pub(super) fn attempt(
        &mut self,
        of: &Elimination,
        y: impl Iterator<Item = f64>,
        f0: impl Iterator<Item = f64>,
        jacobian: &[f64],
        dt: f64,
    ) -> Option<(&[f64], &[f64], f64)> {
        self.put(0, y);
        self.put(self.states, f0);
        self.put(2 * self.states, jacobian.iter().copied());
        self.inputs[self.all - 1] = dt;
        if !self.answer(ATTEMPT, of) {
            return None;
        }
        let (new, rest) = self.outputs[ATTEMPT].split_at(self.states);
        let (norm, stages) = rest.split_last().expect("the norm");
        Some((new, stages, *norm))
    }

    fn put(&mut self, at: usize, values: impl Iterator<Item = f64>) {
        for (input, value) in self.inputs[self.held + at..self.all].iter_mut().zip(values) {
            *input = value;
        }
    }

    fn answer(&mut self, part: usize, of: &Elimination) -> bool {
        if self.run(part, 0) || self.run_fresh(part) {
            return true;
        }
        let programs = Arc::clone(&self.programs);
        let shared = &programs.parts[part];
        let _recorder = match shared.recording.try_lock() {
            Ok(recorder) => recorder,
            // A back end that panicked left nothing half made: the lock guards no data.
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        // What the recorder before this one made.
        if self.run_fresh(part) {
            return true;
        }
        if self.seen[part] >= MAX_VARIANTS
            || shared.refusals.load(Ordering::Relaxed) >= MAX_REFUSALS
        {
            return false;
        }
        match self.record(part, of) {
            Ok(Some(arm)) => {
                shared
                    .made
                    .lock()
                    .expect("a step's arms")
                    .push(Arc::new(arm));
                self.run_fresh(part)
            }
            // A refused pivot or a number that is not finite: the reference names it.
            Ok(None) => false,
            Err(()) => {
                shared.refusals.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Takes the arms made since the last look, and runs those.
    fn run_fresh(&mut self, part: usize) -> bool {
        let fresh: Vec<Arc<Arm>> = {
            let made = self.programs.parts[part].made.lock();
            made.expect("a step's arms")[self.seen[part]..].to_vec()
        };
        self.seen[part] += fresh.len();
        let known = self.arms[part].len();
        self.inputs.truncate(self.all);
        for arm in fresh {
            let mut numbers = vec![0.0; arm.carried];
            // One whose early guards fail holds nowhere in this solve.
            if arm.early.run(&self.inputs, &mut numbers) {
                self.arms[part].push(Held { arm, numbers });
            }
        }
        self.run(part, known)
    }

    /// Runs the known arms from `first` on, and moves the one that holds to the front.
    fn run(&mut self, part: usize, first: usize) -> bool {
        for at in first..self.arms[part].len() {
            let Held { arm, numbers } = &self.arms[part][at];
            self.inputs.truncate(self.all);
            self.inputs.extend_from_slice(numbers);
            if arm.late.run(&self.inputs, &mut self.outputs[part]) {
                self.arms[part][..=at].rotate_right(1);
                return true;
            }
        }
        false
    }

    /// The arm the inputs in hand take; `None` where the step has no answer there, `Err` where the
    /// recorder or the back end refuses.
    fn record(&self, part: usize, of: &Elimination) -> Result<Option<Arm>, ()> {
        let (program, returned) = record(&self.inputs[..self.all], |inputs: &[Recorded]| {
            self.source(part, of, inputs).unwrap_or_default()
        })
        .map_err(drop)?;
        if returned.is_empty() {
            return Ok(None);
        }
        let staged = stage(&compact(&program), |input| input < self.held);
        let made = |program| self.backend.compile(program).map_err(drop);
        Ok(Some(Arm {
            carried: staged.carried(),
            early: made(&staged.early)?,
            late: made(&staged.late)?,
        }))
    }

    fn source(&self, part: usize, of: &Elimination, inputs: &[Recorded]) -> Option<Vec<Recorded>> {
        let n = self.states;
        let (held, moving) = inputs.split_at(self.held);
        let (leaves, held) = held.split_at(self.leaves);
        let (fixed, random) = leaves.split_at(self.fixed);
        let (rates, tolerances) = held.split_at(n);
        let none = Recorded::splat(0.0);
        let rhs = |y: &[Recorded]| {
            let state: Vec<Recorded> = if self.state_compartment.is_empty() {
                y.to_vec()
            } else {
                self.state_compartment.iter().map(|&at| y[at]).collect()
            };
            let mut out = self.plan.ode_tape_walk_recorded(fixed, random, &state)?;
            for (out, &rate) in out.iter_mut().zip(rates) {
                // The drive adds no inflow of zero, which would lose a derivative's `-0.0`.
                *out = Recorded::select(rate.equals(none), *out, *out + rate);
            }
            Some(out)
        };
        let (y, rest) = moving.split_at(n);
        if part == LINEARISE {
            return linearise(of, rhs, y);
        }
        let (f0, rest) = rest.split_at(n);
        let (dt, jacobian) = rest.split_last()?;
        let at = Start {
            y,
            f0,
            jacobian,
            dt: *dt,
            rtol: tolerances[0],
            atol: &tolerances[1..],
        };
        attempt(of, rhs, &at)
    }
}
