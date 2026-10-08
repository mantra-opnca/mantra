//! Thread-local evaluation counters for optimizer reporting (issue #42).
//!
//! Counting is bookkeeping only: nothing here feeds back into a numerical decision. The counters
//! are per calling thread, so a fit (which runs its own control flow on one thread and only fans
//! out *inside* a population evaluation) reads exactly its own calls, deterministically and
//! independent of the rayon thread count.

use serde::{Deserialize, Serialize};
use std::cell::Cell;

/// Evaluation counts since the previous [`take_delta`] on this thread (or since [`reset`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCounts {
    /// Population-level Laplace objective evaluations: every call to
    /// `evaluate_population_with_predicted_seed` (the initial evaluation, trials, and any
    /// finite-difference objective perturbation that goes through it). Expected-information
    /// assembly evaluates through the information kernels instead and is counted under `metric`,
    /// not here.
    #[serde(default)]
    pub objective: u64,
    /// Subset of `objective` that were candidate/trial evaluations of a line search or
    /// trust-region step.
    #[serde(default)]
    pub trial: u64,
    /// Analytical Laplace gradient (or gradient+Hessian) evaluations.
    #[serde(default)]
    pub gradient: u64,
    /// Search-metric / expected-information assemblies.
    #[serde(default)]
    pub metric: u64,
    /// Per-subject kernel passes an operation offered to lane passes because the runtime policy
    /// asked for lanes (issue #17). Zero, and not written, where no lanes were asked for.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub passes_offered_to_lanes: u64,
    /// Subset of `passes_offered_to_lanes` a lane pass computed; the rest had no lane form and
    /// were taken per subject.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub passes_in_lanes: u64,
}

fn is_zero(count: &u64) -> bool {
    *count == 0
}

impl EvalCounts {
    pub fn is_zero(&self) -> bool {
        *self == Self::default()
    }
}

thread_local! {
    static COUNTS: Cell<EvalCounts> = const {
        Cell::new(EvalCounts {
            objective: 0,
            trial: 0,
            gradient: 0,
            metric: 0,
            passes_offered_to_lanes: 0,
            passes_in_lanes: 0,
        })
    };
}

fn bump(f: impl FnOnce(&mut EvalCounts)) {
    COUNTS.with(|c| {
        let mut v = c.get();
        f(&mut v);
        c.set(v);
    });
}

pub fn bump_objective() {
    bump(|c| c.objective += 1);
}
pub fn bump_trial() {
    bump(|c| c.trial += 1);
}
pub fn bump_gradient() {
    bump(|c| c.gradient += 1);
}
pub fn bump_metric() {
    bump(|c| c.metric += 1);
}
/// `offered` kernel passes were offered to lane passes, which computed `in_lanes` of them.
pub fn bump_lane_passes(offered: usize, in_lanes: usize) {
    bump(|c| {
        c.passes_offered_to_lanes += offered as u64;
        c.passes_in_lanes += in_lanes as u64;
    });
}

/// Counts accumulated on this thread since the last call; resets them.
pub fn take_delta() -> EvalCounts {
    COUNTS.with(|c| c.replace(EvalCounts::default()))
}

/// Discards counts accumulated on this thread (called at fit entry).
pub fn reset() {
    let _ = take_delta();
}
