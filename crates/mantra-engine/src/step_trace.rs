//! The step attempts of the repository's own Rosenbrock steppers, as a measurement can see them
//! (issue #17, stage 5).
//!
//! Two things, both per thread and both off unless a caller turns them on:
//!
//! - [`traced`] collects one [`RunTrace`] per `drive_rodas4_run` / `drive_rodas4_jet_run` call made
//!   inside it: the times the run wrote out and how many step attempts it had made when each was
//!   covered. That is what says how many attempts a lane would make between two records, and so
//!   how much of a lane pass would be spent waiting on its slowest lane.
//! - [`under_shared_error`] hands every step attempt's error norm to a caller's function and steps
//!   on what it returns. With one thread per lane and a function that waits for every lane's norm
//!   and returns their combination, the lanes take one shared step sequence: the stacked system a
//!   lockstep batch would integrate, on the production stage code.
//!
//! Neither changes a result when it is off: the error norm passes through untouched and nothing is
//! collected.

use std::cell::{Cell, RefCell};

use crate::telemetry::SolveOrder;

/// One `drive_rodas4_run` or `drive_rodas4_jet_run` call.
#[derive(Debug, Clone, PartialEq)]
pub struct RunTrace {
    pub order: SolveOrder,
    pub base_time: f64,
    /// The times the run wrote out, ascending.
    pub targets: Vec<f64>,
    /// Step attempts (accepted and rejected) the run had made when each target was covered.
    pub attempts_at_target: Vec<u64>,
    pub accepted: u64,
    pub rejected: u64,
}

type SharedError = Box<dyn FnMut(f64) -> f64>;

/// One accepted step of a diffsol-driven `generic_ode` solve (issue #34): the absolute time it
/// reached and the length of the step that reached it (that time less the previous accepted
/// time, or less the restart point after a rollback), never the solver's proposal for the next.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdeStep {
    pub time: f64,
    pub step: f64,
}

thread_local! {
    static ODE_STEPS: RefCell<Option<Vec<OdeStep>>> = const { RefCell::new(None) };
    static RUNS: RefCell<Option<Vec<RunTrace>>> = const { RefCell::new(None) };
    static SHARED: RefCell<Option<SharedError>> = const { RefCell::new(None) };
    static SHARING: Cell<bool> = const { Cell::new(false) };
}

/// Runs `run` and returns it with every accepted step of every diffsol-driven `generic_ode` solve
/// it made on this thread, in order (issue #34: how the step size of one coupled solve answers to
/// each of the systems it holds). Off unless a caller turns it on; it records, never steers.
pub fn traced_ode_steps<R>(run: impl FnOnce() -> R) -> (R, Vec<OdeStep>) {
    let outer = ODE_STEPS.with(|steps| steps.borrow_mut().replace(Vec::new()));
    let result = run();
    let collected = ODE_STEPS.with(|steps| std::mem::replace(&mut *steps.borrow_mut(), outer));
    (result, collected.unwrap_or_default())
}

/// Records one accepted step where [`traced_ode_steps`] is collecting.
pub(crate) fn record_ode_step(time: f64, step: f64) {
    ODE_STEPS.with(|steps| {
        if let Some(steps) = steps.borrow_mut().as_mut() {
            steps.push(OdeStep { time, step });
        }
    });
}

/// Runs `run` and returns it with every stepper run it made on this thread, in order.
pub fn traced<R>(run: impl FnOnce() -> R) -> (R, Vec<RunTrace>) {
    let outer = RUNS.with(|runs| runs.borrow_mut().replace(Vec::new()));
    let result = run();
    let collected = RUNS.with(|runs| std::mem::replace(&mut *runs.borrow_mut(), outer));
    (result, collected.unwrap_or_default())
}

/// Runs `run` with every step attempt on this thread stepping on `shared(own error norm)`.
pub fn under_shared_error<R>(
    shared: impl FnMut(f64) -> f64 + 'static,
    run: impl FnOnce() -> R,
) -> R {
    let outer = SHARED.with(|slot| slot.borrow_mut().replace(Box::new(shared)));
    let was = SHARING.replace(true);
    let result = run();
    SHARING.set(was);
    SHARED.with(|slot| *slot.borrow_mut() = outer);
    result
}

/// Whether a shared error norm is in force on this thread ([`under_shared_error`]).
pub(crate) fn is_sharing_error() -> bool {
    SHARING.get()
}

pub(crate) fn is_tracing() -> bool {
    RUNS.with(|runs| runs.borrow().is_some())
}

/// The error norm a step attempt steps on: its own, unless a caller shares it.
pub(crate) fn error_norm(own: f64) -> f64 {
    if !SHARING.get() {
        return own;
    }
    SHARED.with(|slot| match slot.borrow_mut().as_mut() {
        Some(shared) => shared(own),
        None => own,
    })
}

pub(crate) fn record(run: RunTrace) {
    RUNS.with(|runs| {
        if let Some(collected) = runs.borrow_mut().as_mut() {
            collected.push(run);
        }
    });
}

/// One `generic_ode` state a stepper reached or wrote out: its absolute time and each
/// compartment's amount (the primal of every derivative carrier), in compartment order.
#[derive(Debug, Clone, PartialEq)]
pub struct WatchedState {
    pub time: f64,
    pub amounts: Vec<f64>,
}

/// What the `generic_ode` steppers on this thread reached and evaluated inside a
/// [`watched_states`] call (issue #14). Accepted steps, written-out states and rejected trials
/// are kept apart, because a positivity question is a different question of each: an accepted
/// state is the trajectory, a written-out state is what a prediction reads (interpolated where
/// a target falls inside a step), and a rejected trial or a right-hand-side evaluation point is
/// work the stepper threw away.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StateWatch {
    /// Every accepted step, as it ended. A first-order diffsol solve steps inside diffsol's own
    /// `solve_dense_sensitivities`, which shows no step; its states are in `outputs` and in the
    /// evaluation-point minima only.
    pub accepted: Vec<WatchedState>,
    /// Every state written out to a target time.
    pub outputs: Vec<WatchedState>,
    /// Right-hand-side (and Jacobian) tape evaluations, and how many of them failed: a value
    /// outside a function's domain, which the closures hand the stepper as NaN.
    pub tape_evaluations: u64,
    pub domain_errors: u64,
    /// Of `domain_errors`, those at a point with a negative amount: the stepper's trial had left
    /// the nonnegative orthant. The rest were at an admissible point, where the right-hand side
    /// itself is undefined (an empty compartment under `pow` or `log`), which no stepper changes.
    pub domain_errors_at_negative: u64,
    /// The smallest amount each compartment held at any tape evaluation point: stage, Newton
    /// iterate or Jacobian point. Empty until the first evaluation.
    pub min_evaluated: Vec<f64>,
    /// The Rosenbrock steppers' rejected attempts and the smallest amount each compartment held
    /// at the end of one (a NaN where the attempt left the domain is not a minimum and is not
    /// kept). diffsol's steppers show no rejected attempt.
    pub rejected_trials: u64,
    pub min_rejected: Vec<f64>,
}

impl StateWatch {
    fn evaluated(&mut self, amounts: impl Iterator<Item = f64>, failed: bool) {
        let amounts: Vec<f64> = amounts.collect();
        self.tape_evaluations += 1;
        if failed {
            self.domain_errors += 1;
            if amounts.iter().any(|&amount| amount < 0.0) {
                self.domain_errors_at_negative += 1;
            }
        }
        fold_min(&mut self.min_evaluated, amounts.into_iter());
    }
}

fn fold_min(into: &mut Vec<f64>, amounts: impl Iterator<Item = f64>) {
    for (i, amount) in amounts.enumerate() {
        if i == into.len() {
            into.push(f64::INFINITY);
        }
        if amount < into[i] {
            into[i] = amount;
        }
    }
}

struct Watching {
    compartments: usize,
    watch: StateWatch,
}

thread_local! {
    static WATCH: RefCell<Option<Watching>> = const { RefCell::new(None) };
    static WATCHING: Cell<bool> = const { Cell::new(false) };
}

/// Runs `run` and returns it with what every `generic_ode` stepper it ran on this thread reached
/// and evaluated (issue #14). `compartments` is the model's compartment count: an augmented
/// stepper state holds one chunk per compartment with the amount first (every derivative order's
/// layout), so an amount is read at `i * len / compartments`. Off unless a caller turns it on; it
/// records, never steers.
pub fn watched_states<R>(compartments: usize, run: impl FnOnce() -> R) -> (R, StateWatch) {
    let outer = WATCH.with(|slot| {
        slot.borrow_mut().replace(Watching {
            compartments,
            watch: StateWatch::default(),
        })
    });
    let was = WATCHING.replace(true);
    let result = run();
    WATCHING.set(was);
    let collected = WATCH.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), outer));
    (result, collected.map(|w| w.watch).unwrap_or_default())
}

pub(crate) fn is_watching() -> bool {
    WATCHING.get()
}

fn with_watch(f: impl FnOnce(&mut Watching)) {
    if !WATCHING.get() {
        return;
    }
    WATCH.with(|slot| {
        if let Some(watching) = slot.borrow_mut().as_mut() {
            f(watching);
        }
    });
}

/// The amounts in an augmented stepper state `y` of length `len` (see [`watched_states`]).
fn amounts_of(compartments: usize, len: usize, at: impl Fn(usize) -> f64) -> Vec<f64> {
    if compartments == 0 || !len.is_multiple_of(compartments) {
        return Vec::new();
    }
    let stride = len / compartments;
    (0..compartments).map(|i| at(i * stride)).collect()
}

/// Records an accepted step that ended at absolute `time` in augmented state `y` (`len` entries
/// read through `at`).
pub(crate) fn record_accepted_state(time: f64, len: usize, at: impl Fn(usize) -> f64) {
    with_watch(|w| {
        let amounts = amounts_of(w.compartments, len, at);
        w.watch.accepted.push(WatchedState { time, amounts });
    });
}

/// Records a state written out to absolute target `time`.
pub(crate) fn record_output_state(time: f64, len: usize, at: impl Fn(usize) -> f64) {
    with_watch(|w| {
        let amounts = amounts_of(w.compartments, len, at);
        w.watch.outputs.push(WatchedState { time, amounts });
    });
}

/// Records a rejected Rosenbrock attempt that ended in augmented state `y`.
pub(crate) fn record_rejected_trial(len: usize, at: impl Fn(usize) -> f64) {
    with_watch(|w| {
        w.watch.rejected_trials += 1;
        let amounts = amounts_of(w.compartments, len, at);
        fold_min(&mut w.watch.min_rejected, amounts.into_iter());
    });
}

/// Records one tape evaluation at `amounts` (physical, compartment order) and whether it failed.
pub(crate) fn record_tape_evaluation(amounts: impl Iterator<Item = f64>, failed: bool) {
    with_watch(|w| w.watch.evaluated(amounts, failed));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(accepted: u64) -> RunTrace {
        RunTrace {
            order: SolveOrder::Value,
            base_time: 0.0,
            targets: vec![1.0],
            attempts_at_target: vec![accepted],
            accepted,
            rejected: 0,
        }
    }

    #[test]
    fn a_trace_holds_the_runs_made_inside_it_and_no_others() {
        record(run(1));
        let ((), outer) = traced(|| {
            record(run(2));
            let ((), inner) = traced(|| record(run(3)));
            assert_eq!(inner, vec![run(3)]);
            record(run(4));
        });
        assert_eq!(outer, vec![run(2), run(4)]);
        assert!(!is_tracing());
    }

    #[test]
    fn an_error_norm_is_its_own_unless_it_is_shared() {
        assert_eq!(error_norm(0.25), 0.25);
        // An inner sharing gives way to the outer one when it returns, and the outer to none.
        let seen = under_shared_error(
            |own| own * 4.0,
            || {
                [
                    error_norm(0.25),
                    under_shared_error(|own| own + 1.0, || error_norm(0.25)),
                    error_norm(0.25),
                ]
            },
        );
        assert_eq!(seen, [1.0, 1.25, 1.0]);
        assert_eq!(error_norm(0.25), 0.25);
    }
}
