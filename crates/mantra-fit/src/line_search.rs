//! The one backtracking Armijo search the line-search optimizers share (issue #231). What differs
//! between them is stated as a [`LineSearchPolicy`], not as a second copy of the loop.

use crate::run_context::{FitRunContext, Trial};
use crate::{JointCoordinates, NoiseFloorStop, StoppingPolicy};

/// The parts of the search an optimizer chooses.
#[derive(Clone, Copy)]
pub(crate) struct LineSearchPolicy {
    /// Trials before the search gives up (the first is the undamped step).
    pub(crate) max_trials: usize,
    /// Armijo sufficient-decrease constant `c1`.
    pub(crate) sufficient_decrease: f64,
    /// Factor the step is multiplied by after a rejected trial.
    pub(crate) backtrack: f64,
}

impl LineSearchPolicy {
    /// Natural gradient, Fisher scoring and the Euclidean comparator.
    pub(crate) const DESCENT: Self = Self {
        max_trials: 20,
        sufficient_decrease: crate::stopping_policy::DEFAULT_ARMIJO_C1,
        backtrack: 0.5,
    };
    /// BFGS and L-BFGS.
    pub(crate) const QUASI_NEWTON: Self = Self {
        max_trials: 25,
        ..Self::DESCENT
    };
}

impl LineSearchPolicy {
    /// This optimizer's own policy with the caller's declared Armijo rules laid over it
    /// (issue #263); an unset rule stays the optimizer's.
    pub(crate) fn declared(self, stopping: &StoppingPolicy) -> Self {
        Self {
            max_trials: stopping.armijo_max_trials.unwrap_or(self.max_trials),
            sufficient_decrease: stopping.armijo_c1.unwrap_or(self.sufficient_decrease),
            backtrack: stopping.armijo_backtrack.unwrap_or(self.backtrack),
        }
    }
}

/// What a backtracking search runs against (issue #314): the current objective, what the
/// objective cannot resolve there, how a trial point is evaluated and when a trial is a step. A
/// single-level fit's run is one; a structured fit's problem is another.
pub(crate) trait LineSearchTarget {
    /// The point a trial is evaluated at.
    type Point;
    /// A trial point that evaluated.
    type Trial;

    fn objective(&self) -> f64;
    /// The predicted decrease below which the objective cannot tell a step from its own error.
    fn noise_floor(&self) -> f64;
    /// Evaluates the trial at `point`, the `trial`-th of the search. `None` when it cannot be
    /// built or evaluated: an unresolved trial, never a step.
    fn evaluate(&mut self, point: &Self::Point, trial: usize) -> Option<Self::Trial>;
    fn trial_objective(&self, trial: &Self::Trial) -> f64;
    /// Whether `trial` meets the Armijo `threshold` against the current point.
    fn accepts(&self, trial: &Self::Trial, threshold: f64) -> bool;
}

impl LineSearchTarget for &FitRunContext<'_> {
    type Point = JointCoordinates;
    type Trial = Trial;

    fn objective(&self) -> f64 {
        self.objective
    }
    fn noise_floor(&self) -> f64 {
        mantra_engine::population_objective_noise_floor(
            &self.model,
            self.policy,
            self.likelihood_objective(),
        )
    }
    fn evaluate(&mut self, point: &JointCoordinates, trial: usize) -> Option<Trial> {
        self.evaluate_trial(point, trial)
    }
    fn trial_objective(&self, trial: &Trial) -> f64 {
        trial.objective
    }
    fn accepts(&self, trial: &Trial, threshold: f64) -> bool {
        FitRunContext::accepts(self, trial, threshold)
    }
}

/// The accepted candidate: its evaluation, its coordinates, and whatever else the optimizer built
/// alongside them.
pub(crate) struct AcceptedStep<P, T = Trial, C = JointCoordinates> {
    pub(crate) trial: T,
    pub(crate) coordinates: C,
    pub(crate) point: P,
    pub(crate) alpha: f64,
}

pub(crate) struct LineSearchOutcome<P, T = Trial, C = JointCoordinates> {
    pub(crate) accepted: Option<AcceptedStep<P, T, C>>,
    /// Issue #254: the search stopped because the decrease Armijo predicts fell below what the
    /// objective can resolve; see [`NoiseFloorStop`].
    pub(crate) at_noise_floor: bool,
    /// Every trial was a resolved evaluation (a finite objective, no error), so a search that
    /// accepted nothing failed on the objective's own terms rather than on an evaluation failure.
    pub(crate) all_resolved: bool,
}

impl<P, T, C> LineSearchOutcome<P, T, C> {
    /// Issue #268: whether a search that took no step ends the fit. The plateau test an accepted
    /// step must pass is `diff <= objective_bound && norm < gradient_tolerance *
    /// plateau_gradient_multiplier`; a search that accepted nothing moved the objective by zero,
    /// so only the gradient bound can still fail. Without it the verdict hangs on whether
    /// Armijo happens to accept a step the objective cannot resolve (conditional-mode tolerance
    /// biases the objective along a step by ~1e-8, above the decrease a small gradient predicts).
    /// A search whose trials errored or went non-finite keeps its explicit non-convergence.
    pub(crate) fn stopped_without_step(&self, config: &crate::FitConfig, norm: f64) -> bool {
        self.accepted.is_none()
            && (self.at_noise_floor
                || (self.all_resolved
                    && norm < config.gradient_tolerance * config.plateau_gradient_multiplier))
    }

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
    candidate_at: impl FnMut(f64) -> (JointCoordinates, P),
) -> LineSearchOutcome<P> {
    armijo_search(&mut &*run, policy, initial_step, g_dot_p, candidate_at)
}

/// [`armijo_backtrack`] against any [`LineSearchTarget`].
pub(crate) fn armijo_search<S: LineSearchTarget, P>(
    target: &mut S,
    policy: &LineSearchPolicy,
    initial_step: f64,
    g_dot_p: f64,
    mut candidate_at: impl FnMut(f64) -> (S::Point, P),
) -> LineSearchOutcome<P, S::Trial, S::Point> {
    let mut alpha = initial_step;
    let mut accepted = None;
    let mut noise_stop = NoiseFloorStop::with_floor(target.noise_floor());

    for trial in 0..policy.max_trials {
        if noise_stop.unresolvable(trial, alpha, g_dot_p) {
            break;
        }
        let (coordinates, point) = candidate_at(alpha);
        match target.evaluate(&coordinates, trial) {
            Some(candidate) => {
                noise_stop.observe(target.trial_objective(&candidate));
                let threshold = target.objective() + policy.sufficient_decrease * alpha * g_dot_p;
                if target.accepts(&candidate, threshold) {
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
        all_resolved: noise_stop.all_resolved(),
        accepted,
    }
}
