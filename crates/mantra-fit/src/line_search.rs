//! The one backtracking Armijo search the line-search optimizers share (issue #231). What differs
//! between them is stated as a [`LineSearchPolicy`], not as a second copy of the loop.

use crate::run_context::{FitRunContext, Trial};
use crate::{JointCoordinates, NoiseFloorStop};

/// The parts of the search an optimizer chooses.
pub(crate) struct LineSearchPolicy {
    /// Trials before the search gives up (the first is the undamped step).
    pub(crate) max_trials: usize,
    /// Armijo sufficient-decrease constant `c1`.
    pub(crate) sufficient_decrease: f64,
    /// Factor the step is multiplied by after a rejected trial.
    pub(crate) backtrack: f64,
    /// Whether a trial evaluation is counted in the trace's evaluation counts.
    pub(crate) count_trials: bool,
}

impl LineSearchPolicy {
    /// Natural gradient, Fisher scoring and the Euclidean comparator.
    pub(crate) const DESCENT: Self = Self {
        max_trials: 20,
        sufficient_decrease: 1e-4,
        backtrack: 0.5,
        count_trials: true,
    };
    /// BFGS and L-BFGS.
    pub(crate) const QUASI_NEWTON: Self = Self {
        max_trials: 25,
        ..Self::DESCENT
    };
    /// R-BFGS, which has never counted its trial evaluations.
    pub(crate) const RIEMANNIAN_QUASI_NEWTON: Self = Self {
        count_trials: false,
        ..Self::QUASI_NEWTON
    };
}

/// The accepted candidate: its evaluation, its coordinates, and whatever else the optimizer built
/// alongside them.
pub(crate) struct AcceptedStep<P> {
    pub(crate) trial: Trial,
    pub(crate) coordinates: JointCoordinates,
    pub(crate) point: P,
    pub(crate) alpha: f64,
}

pub(crate) struct LineSearchOutcome<P> {
    pub(crate) accepted: Option<AcceptedStep<P>>,
    /// Issue #254: the search stopped because the decrease Armijo predicts fell below what the
    /// objective can resolve; see [`NoiseFloorStop`].
    pub(crate) at_noise_floor: bool,
}

impl<P> LineSearchOutcome<P> {
    /// The step length the trace reports: the accepted one, or zero.
    pub(crate) fn step(&self) -> f64 {
        self.accepted.as_ref().map_or(0.0, |step| step.alpha)
    }
}

/// Backtracks from `initial_step` until a candidate meets the Armijo condition against the
/// current evaluation. `candidate_at(alpha)` is the optimizer's own trial point for a step
/// length; `g_dot_p` is the directional derivative of the objective along the move it makes.
pub(crate) fn armijo_backtrack<P>(
    run: &FitRunContext,
    policy: &LineSearchPolicy,
    initial_step: f64,
    g_dot_p: f64,
    mut candidate_at: impl FnMut(f64) -> (JointCoordinates, P),
) -> LineSearchOutcome<P> {
    let mut alpha = initial_step;
    let mut accepted = None;
    let mut noise_stop = NoiseFloorStop::new(&run.model, run.policy, run.objective);

    for trial in 0..policy.max_trials {
        if noise_stop.unresolvable(trial, alpha, g_dot_p) {
            break;
        }
        let (coordinates, point) = candidate_at(alpha);
        match run.evaluate_trial(&coordinates, trial, policy.count_trials) {
            Some(candidate) => {
                noise_stop.observe(candidate.objective);
                let threshold = run.objective + policy.sufficient_decrease * alpha * g_dot_p;
                if run.accepts(&candidate, threshold) {
                    accepted = Some(AcceptedStep {
                        trial: candidate,
                        coordinates,
                        point,
                        alpha,
                    });
                    break;
                }
            }
            None => noise_stop.failed(),
        }
        alpha *= policy.backtrack;
    }

    LineSearchOutcome {
        at_noise_floor: accepted.is_none() && noise_stop.engaged(),
        accepted,
    }
}
