//! A fit's watch over the explicit `generic_ode` stepper it chose for itself (issue #476).
//!
//! A fit that was left to choose its solver runs on one explicit pair at every derivative order.
//! Such a pair on a model that turned stiff is held by stability to a crawl, and a fit must not
//! change solver between two solves, so the fit has to end and start again on the implicit one.
//! The watch is how the drives say so: installed as task context for the fit
//! ([`ExplicitWatch::run`]), it makes every explicit drive judge its own pace as the explicit
//! attempt of a `GenericOdeSolverMethod::Auto` solve does, and a drive that fails in the solver
//! gives the stepper up for the whole fit. From then on every explicit drive fails at its start, so
//! that the fit comes to its end quickly; whoever installed the watch throws its result away. With
//! no watch installed a drive does what it always did.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use mantra_types::{MantraError, OdeSolverFailureKind, Result};

/// Whether the explicit stepper of the work it watches was given up.
#[derive(Debug, Default)]
pub struct ExplicitWatch {
    given_up: AtomicBool,
}

impl ExplicitWatch {
    /// Runs `work` under a new watch, on this thread and every worker it fans out to, and returns
    /// the watch beside its value.
    pub fn run<R>(work: impl FnOnce(&Arc<Self>) -> R) -> (R, bool) {
        let watch = Arc::new(Self::default());
        let value = mantra_exec::with_context(Arc::clone(&watch), || work(&watch));
        let given_up = watch.given_up();
        (value, given_up)
    }

    pub fn give_up(&self) {
        self.given_up.store(true, Ordering::Relaxed);
    }

    pub fn given_up(&self) -> bool {
        self.given_up.load(Ordering::Relaxed)
    }
}

/// One explicit drive under the watch in force, if any.
pub(crate) struct WatchedDrive {
    watch: Option<Arc<ExplicitWatch>>,
    budget: usize,
}

impl WatchedDrive {
    /// The start of a drive with `budget` steps: refused where the watch already gave the stepper
    /// up.
    pub(crate) fn begin(budget: usize) -> Result<Self> {
        let watch = mantra_exec::context::<ExplicitWatch>();
        if watch.as_ref().is_some_and(|watch| watch.given_up()) {
            return Err(MantraError::OdeSolverFailure {
                kind: OdeSolverFailureKind::StepBudgetExceeded,
                message: "the fit gave up the explicit stepper it had chosen: a solve met \
                          stiffness, and the fit starts again on the declared solver"
                    .into(),
            });
        }
        Ok(Self { watch, budget })
    }

    /// The look at the pace a watched drive takes every [`crate::ode::AUTO_PACE_WINDOW`] steps,
    /// after its `taken`-th step left it `covered` of the way to `horizon`; `from` is how far it
    /// had come at the last look.
    pub(crate) fn look(
        &self,
        from: &mut f64,
        taken: u64,
        covered: f64,
        horizon: f64,
    ) -> Result<()> {
        if self.watch.is_none()
            || !crate::ode::pace_falls_short(taken as usize, self.budget, from, covered, horizon)
        {
            return Ok(());
        }
        Err(MantraError::OdeSolverFailure {
            kind: OdeSolverFailureKind::StepBudgetExceeded,
            message: format!(
                "explicit solve given up after {taken} steps: reaching the target time inside the \
                 {}-step budget would take more than {} times its recent pace",
                self.budget,
                crate::ode::AUTO_PACE_SHORTFALL
            ),
        })
    }

    /// The end of a drive: a failure in the solver gives the stepper up.
    pub(crate) fn end<T>(&self, result: &Result<T>) {
        if let (Some(watch), Err(MantraError::OdeSolverFailure { .. })) = (&self.watch, result) {
            watch.give_up();
        }
    }
}

/// [`WatchedDrive::end`] for a solve whose steps a batch back end took (`crate::ode_batch`).
pub(crate) fn observe<T>(result: &Result<T>) {
    if let Err(MantraError::OdeSolverFailure { .. }) = result {
        if let Some(watch) = mantra_exec::context::<ExplicitWatch>() {
            watch.give_up();
        }
    }
}
