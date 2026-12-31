//! The two-start closing evaluation and the resumption from lower modes for the structured
//! fitters (issue #400): what issues #392 and #385 do for a single-level fit, over a structured
//! fitter's own blocks (a subject with its occasions, a group, a chain unit, one segmentation of a
//! subject).
//!
//! At the end of each run of its optimizer the point is evaluated again with every block's mode
//! search started at the prior mean, each block's two searches are compared by their joint
//! objectives ([`crate::two_start::compare_block`]), and the point is re-evaluated with each
//! block at the mode it keeps. Where that lowers the objective resolvably, the fitter adopts the
//! kept modes at the same parameters and resumes its optimizer with the budget left, at most
//! [`crate::episode::LOWER_MODE_RESUMES`] times; with none left it reports the point at the kept
//! modes, not converged, with the blocks named. Where every block's searches agree nothing is
//! adopted, so the fit is byte-identical.

use mantra_information::block_evaluations::BlockKind;
use mantra_types::Result;

use crate::conditional_hessian_audit::{ModeStart, StartDependentMode};
use crate::episode::{EpisodeStop, LowerModeResume, LOWER_MODE_RESUMES};
use crate::trust_region::{TrustRegionOutcome, TrustRegionProblem};
use crate::two_start::BlockSearch;

/// One block's conditional-mode search, owned.
#[derive(Debug, Clone)]
pub(crate) struct UnitSearch {
    pub label: String,
    pub class: Option<String>,
    pub joint_objective: f64,
    pub term: f64,
    pub converged: bool,
}

impl UnitSearch {
    pub(crate) fn search(&self) -> BlockSearch<'_> {
        BlockSearch {
            label: &self.label,
            class: self.class.as_deref(),
            joint_objective: self.joint_objective,
            term: self.term,
            converged: self.converged,
        }
    }
}

/// [`crate::two_start::compare_blocks`] over owned searches.
pub(crate) fn compare(warm: &[UnitSearch], cold: &[UnitSearch]) -> Vec<StartDependentMode> {
    let warm: Vec<_> = warm.iter().map(UnitSearch::search).collect();
    let cold: Vec<_> = cold.iter().map(UnitSearch::search).collect();
    crate::two_start::compare_blocks(&warm, &cold)
}

/// The blocks whose prior-mean mode `modes` keeps, by `(label, class)`.
pub(crate) fn kept_from_prior_mean(
    modes: &[StartDependentMode],
) -> std::collections::BTreeSet<(String, Option<String>)> {
    kept_from(modes, ModeStart::PriorMean)
}

/// The blocks whose warm-started mode `modes` keeps, by `(label, class)`: the ones a fresh
/// re-evaluation of the point (issue #408) does not take its fresh mode for.
pub(crate) fn kept_from_warm_start(
    modes: &[StartDependentMode],
) -> std::collections::BTreeSet<(String, Option<String>)> {
    kept_from(modes, ModeStart::WarmStart)
}

fn kept_from(
    modes: &[StartDependentMode],
    start: ModeStart,
) -> std::collections::BTreeSet<(String, Option<String>)> {
    modes
        .iter()
        .filter(|mode| mode.kept == start)
        .map(|mode| (mode.block.clone(), mode.class.clone()))
        .collect()
}

/// What a structured fitter's closing comparison found at its current point.
pub(crate) struct ClosingComparison<C> {
    /// Every block whose two searches disagree, in the fitter's block order.
    pub modes: Vec<StartDependentMode>,
    /// The current point evaluated with each block at the mode it keeps, and its objective;
    /// `None` where no block keeps its prior-mean mode, or the evaluation failed.
    pub kept: Option<(C, f64)>,
}

impl<C> ClosingComparison<C> {
    pub(crate) fn unchanged(modes: Vec<StartDependentMode>) -> Self {
        Self { modes, kept: None }
    }
}

/// What a structured fitter supplies to compare its blocks' two starts and resume.
pub(crate) trait StructuredTwoStart: TrustRegionProblem {
    /// What a block is.
    fn block_kind(&self) -> BlockKind;
    /// The current point's closing comparison: an evaluation with every search from the prior
    /// mean, compared block by block with the current one. A prior-mean evaluation that fails as
    /// a whole leaves the current point, with nothing named.
    fn closing_comparison(&mut self) -> Result<ClosingComparison<Self::Candidate>>;
    /// Iterations the problem has recorded.
    fn iterations_recorded(&self) -> usize;
    /// Numbers the problem's next trace entries after `offset`: a resumed run continues the
    /// trace.
    fn set_iteration_offset(&mut self, offset: usize);
    /// The next point the problem adopts is the kept modes, not a step (issue #225).
    fn next_is_lower_modes(&mut self);
    /// Test seam: every block's warm start moved to `value` in each latent coordinate, and the
    /// current point evaluated again from there.
    #[cfg(test)]
    fn rewarm_for_test(&mut self, value: f64) -> Result<()>;
    /// Test seam: the fitted model's id.
    #[cfg(test)]
    fn model_id_for_test(&self) -> String;
}

/// Test seam: makes the next closing comparison of a fit of the model with a given id start from
/// warm modes at a declared value in every latent coordinate, once, as a fit that had followed a
/// far branch would. Keyed by the model, since a fit runs on its region's threads.
#[cfg(test)]
pub(crate) mod stale_warm_start {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    static ARMED: Mutex<BTreeMap<String, f64>> = Mutex::new(BTreeMap::new());

    pub(crate) fn arm(model_id: &str, value: f64) {
        ARMED.lock().unwrap().insert(model_id.to_string(), value);
    }

    pub(crate) fn take(model_id: &str) -> Option<f64> {
        ARMED.lock().unwrap().remove(model_id)
    }
}

/// What the closing comparison and the resumptions found, for the fitter's report.
#[derive(Default)]
pub(crate) struct StructuredClosing {
    pub modes: Vec<StartDependentMode>,
    pub resumes: Vec<LowerModeResume>,
    /// The line saying the fit is not converged, where its kept modes lowered the objective with
    /// no resumption left.
    pub not_converged: Option<String>,
    /// What a line search found of the variances it carried to zero (issue #494,
    /// `collapsed_variance.rs`); empty where it carried none, or the objective wants them there.
    pub collapsed_variances: Vec<String>,
    /// A penalized fit's record at the reported point (issue #494).
    pub penalized: Option<crate::group_lasso::structured::Penalized>,
}

impl StructuredClosing {
    /// The boundary lines this closing adds: each resumption and the not-converged line.
    pub(crate) fn boundary_lines(&self) -> impl Iterator<Item = String> {
        crate::episode::lower_mode_resume_diagnostic(&self.resumes)
            .into_iter()
            .chain(self.not_converged.clone())
            .chain(self.collapsed_variances.clone())
    }
}

/// Runs `episode` on `problem` with `budget` iterations, then its closing comparison, resuming
/// from lower modes as the module documentation says. `steps` is whether the optimizer moves the
/// point at all (a fit with no estimated coordinate does not, and is never resumed). An episode
/// that ended because the fit's support changed has no closing comparison: the caller starts the
/// next one.
pub(crate) fn run_with_two_starts<P: StructuredTwoStart>(
    problem: &mut P,
    budget: usize,
    steps: bool,
    mut episode: impl FnMut(&mut P, usize) -> Result<TrustRegionOutcome>,
) -> Result<(TrustRegionOutcome, StructuredClosing)> {
    let start = problem.iterations_recorded();
    let mut outcome = episode(problem, budget)?;
    let mut closing = StructuredClosing::default();
    loop {
        if outcome.stop == EpisodeStop::SupportChanged {
            return Ok((outcome, closing));
        }
        #[cfg(test)]
        if let Some(value) = stale_warm_start::take(&problem.model_id_for_test()) {
            problem.rewarm_for_test(value)?;
        }
        let comparison = problem.closing_comparison()?;
        closing.modes = comparison.modes;
        let Some((kept, kept_objective)) = comparison.kept else {
            return Ok((outcome, closing));
        };
        let warm = problem.objective();
        let lowers = kept_objective < warm - mantra_engine::joint_objective_gap(warm);
        let recorded = problem.iterations_recorded();
        let left = budget.saturating_sub(recorded - start);
        let blocks = crate::two_start::switched_blocks(&closing.modes);
        problem.next_is_lower_modes();
        // The reported point keeps each block's lower mode, as a single-level fit's does.
        if problem.commit(kept, recorded).is_err() {
            closing.not_converged =
                lowers.then(|| lower_modes_line(warm, kept_objective, &closing.modes, problem));
            return Ok((outcome, closing));
        }
        if !lowers {
            return Ok((outcome, closing));
        }
        if !steps || left == 0 || closing.resumes.len() == LOWER_MODE_RESUMES {
            outcome.converged = false;
            closing.not_converged = Some(lower_modes_line(
                warm,
                kept_objective,
                &closing.modes,
                problem,
            ));
            return Ok((outcome, closing));
        }
        closing.resumes.push(LowerModeResume {
            subjects: blocks,
            noun: problem.block_kind().noun(1),
            from: warm,
            to: kept_objective,
            first_iteration: recorded,
        });
        problem.set_iteration_offset(recorded);
        outcome = episode(problem, left)?;
    }
}

fn lower_modes_line<P: StructuredTwoStart>(
    warm: f64,
    kept: f64,
    modes: &[StartDependentMode],
    problem: &P,
) -> String {
    crate::two_start::lower_modes_reason(warm, kept, modes, problem.block_kind())
        .unwrap_or_default()
}
