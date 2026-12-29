//! When a line-search trial is a step: the Armijo test on the subjects both evaluations hold,
//! and the stop at the objective's numerical resolution.

use crate::*;
use mantra_engine::PopulationEvaluation;
use mantra_exec::reduce::sum;
use mantra_types::{ReductionOrder, Result};

/// Decides when an outer backtracking line search has stopped being able to tell a step from
/// solver error (issue #254). `generic_ode` objectives carry error of order `rtol`, so once the
/// decrease Armijo predicts, `-alpha * g.p`, is below `population_objective_noise_floor` the
/// halvings that remain cannot change the verdict, and the 20-25 whole-population evaluations
/// they cost are pure waste (outer `lbfgs` on `mm_oral_ode` spent them and still reported
/// `converged=no`). The floor is exactly `0.0` off `generic_ode`, so every other kernel's search
/// is untouched.
///
/// Engaged only when every trial before it was a resolved evaluation (a finite objective that
/// merely failed Armijo): a trial that errored is a different failure and keeps its explicit
/// non-convergence.
pub(crate) struct NoiseFloorStop {
    pub(crate) floor: f64,
    resolved: bool,
    engaged: bool,
}

impl NoiseFloorStop {
    #[cfg(test)]
    pub(crate) fn new(
        model: &mantra_model::ExecutableModelPlan,
        policy: &mantra_model::RuntimePolicy,
        objective: f64,
    ) -> Self {
        Self::with_floor(mantra_engine::population_objective_noise_floor(
            model, policy, objective,
        ))
    }

    /// The stop for a search whose target states its own floor (issue #314: a structured fit).
    pub(crate) fn with_floor(floor: f64) -> Self {
        Self {
            floor,
            resolved: true,
            engaged: false,
        }
    }

    /// Whether the search should stop before evaluating trial `trial` at step `alpha`. The first
    /// trial is always evaluated: a step the objective accepts is taken whatever its size.
    pub(crate) fn unresolvable(&mut self, trial: usize, alpha: f64, g_dot_p: f64) -> bool {
        if trial > 0 && self.resolved && -alpha * g_dot_p < self.floor {
            self.engaged = true;
        }
        self.engaged
    }

    /// Records a trial that evaluated to `objective`; a non-finite one is unresolved.
    pub(crate) fn observe(&mut self, objective: f64) {
        if !objective.is_finite() {
            self.resolved = false;
        }
    }

    /// Records a trial whose model or evaluation errored.
    pub(crate) fn failed(&mut self) {
        self.resolved = false;
    }

    pub(crate) fn engaged(&self) -> bool {
        self.engaged
    }

    /// Whether every trial so far was a resolved evaluation (finite, no error).
    pub(crate) fn all_resolved(&self) -> bool {
        self.resolved
    }
}

/// Which search ended a fit at the objective's resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolutionStop {
    /// The outer line search accepted no step (issues #254 and #268).
    LineSearch,
    /// The trust region refused every trial it could not tell apart from the objective's error,
    /// after evaluating the current point afresh (issue #34).
    TrustRegion,
}

/// The boundary diagnostic that says why a fit stopped at the objective's resolution is reported
/// as converged with its gradient norm above `gradient_tolerance`.
pub(crate) fn resolution_stop_diagnostic(stop: ResolutionStop) -> String {
    let found = match stop {
        ResolutionStop::LineSearch => {
            "the outer line search found no step the objective could resolve"
        }
        ResolutionStop::TrustRegion => {
            "the trust region found no step the objective could resolve, with the current point \
             evaluated again from fresh conditional-mode searches"
        }
    };
    // The first reason tests no gradient (`NoiseFloorStop`), so the gradient bound is not claimed.
    format!(
        "{found}: either the decrease the gradient predicts is below the generic_ode solver's \
         error in the objective, whatever the gradient norm (a tighter solver tolerance resolves \
         it), or the gradient norm is under the plateau bound an accepted step is held to; the fit \
         is reported as converged although the gradient norm is above gradient_tolerance"
    )
}

/// Stamps a finished result with the stop at the objective's resolution, adding the explicit
/// boundary diagnostic that says why `converged` is `true` with the gradient still above
/// `gradient_tolerance`.
pub(crate) fn with_noise_floor_stop(
    mut result: FitResult,
    stop: Option<ResolutionStop>,
) -> Result<FitResult> {
    if let Some(stop) = stop {
        result.stopped_at_noise_floor = true;
        result
            .boundary_diagnostics
            .push(resolution_stop_diagnostic(stop));
    }
    Ok(result)
}

pub(crate) fn is_step_acceptable_armijo(
    current_eval: &PopulationEvaluation,
    candidate_eval: &PopulationEvaluation,
    (current_obj, current_prior): (f64, f64),
    (candidate_obj, candidate_prior): (f64, f64),
    arm_threshold: f64,
    order: ReductionOrder,
) -> bool {
    if !candidate_obj.is_finite() {
        return false;
    }

    if current_eval.failures.is_empty() && candidate_eval.failures.is_empty() {
        return candidate_obj <= arm_threshold;
    }

    let current_set: std::collections::BTreeSet<_> =
        current_eval.subjects.iter().map(|s| &s.subject).collect();
    let cand_map: std::collections::BTreeMap<_, _> = candidate_eval
        .subjects
        .iter()
        .map(|s| (&s.subject, s.laplace_nll))
        .collect();

    for curr_subj in &current_set {
        if !cand_map.contains_key(curr_subj) {
            return false;
        }
    }

    // The same order the objective itself is summed in, over the subjects both evaluated.
    // The population prior (issue #202) belongs to no subject: it is added to both sides once
    // (zero without a prior).
    let curr_common_obj =
        sum(order, current_eval.subjects.iter().map(|s| s.laplace_nll)) + current_prior;
    let cand_common_obj =
        sum(order, current_set.iter().map(|s| *cand_map.get(s).unwrap())) + candidate_prior;
    let reduction_target = arm_threshold - current_obj;

    cand_common_obj <= curr_common_obj + reduction_target
}
