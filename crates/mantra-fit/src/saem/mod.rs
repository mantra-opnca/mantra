//! The SAEM reference stage (issue #54, `docs/saem.md`): stochastic-approximation EM whose E-step
//! is a set of Metropolis-Hastings chains on each subject's conditional distribution
//! (`mantra_engine::conditional_sampler`) and whose M-step is the shared one
//! (`crate::expectation_maximization`), unchanged. It is an opt-in reference pathway: never the
//! production estimator, never called exact, and its result is a stage result, an initializer or
//! a comparator for a marginal-integral stage. No compatibility with another tool's SAEM is
//! claimed.

mod annealing;
mod fit;
mod result;

pub use fit::fit_saem;
pub use result::{
    SaemChainSummary, SaemFitResult, SaemIteration, SaemPhase, SaemStationarity, SaemStop,
};

use mantra_engine::conditional_sampler::SweepSettings;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The stage's name, as a result and a stage header report it.
pub const SAEM_OBJECTIVE: &str = "StochasticApproximationEm";

/// The declared rules of the stage. Its two phase lengths are its whole iteration budget:
/// `FitConfig::max_iterations` is not read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemPolicy {
    /// The master seed of every chain's streams.
    pub seed: u64,
    /// Chains per subject; each contributes its state after the iteration's sweeps with weight
    /// `1 / chains`.
    pub chains: usize,
    /// Sweeps of every chain per iteration.
    pub sweeps_per_iteration: usize,
    /// Sweeps every chain takes at the start's parameters before the first iteration's own, whose
    /// states no M-step reads: without them the first M-step reads chains one iteration from
    /// their common start. None by default; nlmixr2 runs its first iteration's kernels 20 times,
    /// which is 19 here.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub initial_sweeps: usize,
    /// Proposals of the prior-independence kernel per sweep.
    pub prior_independence_proposals: usize,
    /// Proposals of the full-vector random walk per sweep.
    pub random_walk_proposals: usize,
    /// Passes of the coordinate-wise random walk per sweep.
    pub coordinate_walk_passes: usize,
    /// The acceptance rate the random-walk scales adapt toward.
    pub acceptance_target: f64,
    /// The first iterations, in which the random-walk scales adapt; they are frozen after.
    pub adaptation_iterations: usize,
    /// Iterations with step size one: each M-step reads its own iteration's states alone.
    pub burn_in_iterations: usize,
    /// Iterations of the averaging phase, with step size `k^-step_exponent` at its `k`-th.
    pub accumulation_iterations: usize,
    /// The step-size exponent, in `(0.5, 1]`. The default, 0.7, is not the textbook `1`: where EM
    /// itself converges slowly (the burn-in's iterates then wander about the estimate with a lag-1
    /// autocorrelation near 0.9), a step of `1/k` removes the offset the burn-in ended at only as
    /// `k^-(1 - rate)`, and a slower-decaying step removes it geometrically at a small cost in
    /// noise (`validation/saem/README.md`, "Schedules").
    pub step_exponent: f64,
    /// The most recent iterations whose states the surrogate averages over. The default keeps the
    /// whole averaging phase, which is the stochastic-approximation average exactly; a smaller
    /// number bounds the cost of each M-step (one second-order pass per retained state per
    /// surrogate evaluation) at the price of a noise floor: the surrogate's parameters are then a
    /// moving average over that many iterations, the weight dropped at the cap is reported, and
    /// the rest renormalized. Where only residual parameters are left to the surrogate, a retained
    /// state is held as its predictions and costs no solve.
    pub retained_iterations: usize,
    /// Trust-region iterations of the surrogate's conditional maximization per M-step.
    pub conditional_maximization_steps: usize,
    /// Whether the averaging phase accumulates the complete-data score and information for the
    /// stage's stationarity test (one second-order pass per chain state per iteration).
    pub stationarity_test: bool,
    /// The test's bound on the Newton decrement of the averaged score in the averaged
    /// information, in units of the negative log-likelihood.
    pub stationarity_tolerance: f64,
    /// Whether the stage evaluates the marginal objective at its start, whose conditional modes
    /// start the chains, and at its last iterate, which it reports. Off, every chain starts at the
    /// prior mean and the stage reports no objective: for a plan with more effects than the
    /// evaluator can afford or than its population can support (issue #448), to be scored by an
    /// `importance-sampling` stage.
    #[serde(default = "on", skip_serializing_if = "is_on")]
    pub marginal_evaluation: bool,
    /// Simulated annealing of the random effects' variances in the burn-in; none by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annealing: Option<SaemAnnealing>,
}

/// Simulated annealing of the variances, as nlmixr2's SAEM runs it on a diagonal Omega: while it
/// lasts, an M-step may not take a variance below `factor` times its present value, so the chains
/// keep exploring widely while the population parameters settle. Residual parameters are free. A block's correlations are the
/// M-step's own; its rows are scaled to the raised variances. A held cell is refused.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaemAnnealing {
    /// The first iterations it acts in, within the burn-in: an averaging phase that still
    /// annealed would average iterates of another recursion.
    pub iterations: usize,
    /// The least share of its value a variance keeps from one iterate to the next, strictly
    /// between 0 and 1. nlmixr2 takes 0.95, over the first three quarters of its burn-in.
    pub factor: f64,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_zero(count: &usize) -> bool {
    *count == 0
}

fn on() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_on(value: &bool) -> bool {
    *value
}

impl Default for SaemPolicy {
    fn default() -> Self {
        let sweep = SweepSettings::default();
        Self {
            seed: 20_260_054,
            chains: 2,
            sweeps_per_iteration: 1,
            initial_sweeps: 0,
            prior_independence_proposals: sweep.prior_independence,
            random_walk_proposals: sweep.random_walk,
            coordinate_walk_passes: sweep.coordinate_walk,
            acceptance_target: sweep.acceptance_target,
            adaptation_iterations: 50,
            burn_in_iterations: 100,
            accumulation_iterations: 200,
            step_exponent: 0.7,
            retained_iterations: 200,
            conditional_maximization_steps: 3,
            stationarity_test: true,
            stationarity_tolerance: 1e-2,
            marginal_evaluation: true,
            annealing: None,
        }
    }
}

impl SaemPolicy {
    /// The sweep these rules declare, adapting or not.
    pub(crate) fn sweep(&self, adapt: bool) -> SweepSettings {
        SweepSettings {
            prior_independence: self.prior_independence_proposals,
            random_walk: self.random_walk_proposals,
            coordinate_walk: self.coordinate_walk_passes,
            acceptance_target: self.acceptance_target,
            adapt,
            zero_variance_is_zero_density: false,
        }
    }

    pub(crate) fn iterations(&self) -> usize {
        self.burn_in_iterations + self.accumulation_iterations
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        if self.chains == 0 {
            return refuse("saem.chains must be at least one".into());
        }
        if self.sweeps_per_iteration == 0 {
            return refuse("saem.sweeps_per_iteration must be at least one".into());
        }
        self.sweep(false).validate()?;
        if self.iterations() == 0 {
            return refuse(
                "saem: burn_in_iterations and accumulation_iterations are both zero; the stage \
                 would run no iteration"
                    .into(),
            );
        }
        if self.adaptation_iterations > self.iterations() {
            return refuse(format!(
                "saem.adaptation_iterations ({}) exceeds the schedule's {} iterations",
                self.adaptation_iterations,
                self.iterations()
            ));
        }
        if !(self.step_exponent > 0.5 && self.step_exponent <= 1.0) {
            return refuse(format!(
                "saem.step_exponent must lie in (0.5, 1], got {}: the step sizes must sum to \
                 infinity and their squares to a finite number",
                self.step_exponent
            ));
        }
        if let Some(annealing) = &self.annealing {
            if annealing.iterations == 0 || annealing.iterations > self.burn_in_iterations {
                return refuse(format!(
                    "saem.annealing.iterations must lie between 1 and the {} burn-in iterations, \
                     got {}",
                    self.burn_in_iterations, annealing.iterations
                ));
            }
            if !(annealing.factor > 0.0 && annealing.factor < 1.0) {
                return refuse(format!(
                    "saem.annealing.factor must lie strictly between 0 and 1, got {}",
                    annealing.factor
                ));
            }
        }
        if self.retained_iterations == 0 {
            return refuse("saem.retained_iterations must be at least one".into());
        }
        if self.conditional_maximization_steps == 0 {
            return refuse("saem.conditional_maximization_steps must be at least one".into());
        }
        if !(self.stationarity_tolerance.is_finite() && self.stationarity_tolerance > 0.0) {
            return refuse(format!(
                "saem.stationarity_tolerance must be a positive finite number, got {}",
                self.stationarity_tolerance
            ));
        }
        Ok(())
    }
}
