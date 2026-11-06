//! The attempt timer: a progress observer that stamps the start and the end of each attempted
//! outer iteration the production fit driver reports (issue #86).
//!
//! The fit loops call [`mantra_exec::progress::attempt_started`] at the top of every attempt and
//! report the finalized attempt through `iteration`. The time between the two is the attempt:
//! its conditional-mode searches, derivatives, metric assembly, trial evaluations, rejected
//! trials and step decision. Whatever happens before the first attempt is the setup, and
//! whatever happens after the last is the finish; neither is an attempt.

use mantra_exec::progress::{IterationSnapshot, Loop, Observer, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::Instant;

/// The trace's own name for an attempt that accepted a step.
pub const ACCEPTED: &str = "accepted";

/// One measured attempted outer iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AttemptRecord {
    /// Position among the attempts of the arm, from 0; the trace's own `iteration` index.
    pub attempt: usize,
    /// Wall-clock seconds of this attempt alone.
    pub seconds: f64,
    /// `accepted`, or the trace's name for why no step was accepted.
    pub status: String,
    pub objective: f64,
    pub gradient_norm: f64,
    pub step: f64,
    /// True where the warm-up policy leaves this attempt out of the summary; the raw time stays.
    #[serde(default)]
    pub excluded_from_summary: bool,
}

/// What one arm's observer saw.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Observed {
    /// Seconds from the arm's start to the first attempt's start: binding, the initial
    /// evaluation and the initial derivatives. `None` when no attempt ever started.
    pub setup_seconds: Option<f64>,
    pub attempts: Vec<AttemptRecord>,
    /// A zero-work entry the loop records to say it was already converged: not an attempt.
    pub trailing_converged_entries: usize,
    /// Reports that arrived with no attempt start before them: not timed, never guessed.
    pub untimed_reports: usize,
    /// Seconds from the last report to the end of the fit (the finish), once closed.
    pub finish_seconds: Option<f64>,
    pub total_seconds: Option<f64>,
}

struct State {
    arm_start: Instant,
    mark: Option<Instant>,
    last_event: Instant,
    observed: Observed,
}

/// Times the attempts of one fit.
pub struct AttemptTimer {
    gradient_tolerance: f64,
    state: Mutex<State>,
}

impl AttemptTimer {
    /// A timer whose arm starts now. `gradient_tolerance` is the fit's own, used only to
    /// recognize the trailing converged entry of the line-search loops.
    pub fn start(gradient_tolerance: f64) -> Self {
        let now = Instant::now();
        Self {
            gradient_tolerance,
            state: Mutex::new(State {
                arm_start: now,
                mark: None,
                last_event: now,
                observed: Observed::default(),
            }),
        }
    }

    /// Closes the arm at the end of the fit and returns what was observed.
    pub fn finish(&self) -> Observed {
        let now = Instant::now();
        let mut state = self
            .state
            .lock()
            .expect("the attempt timer is not poisoned");
        state.observed.finish_seconds = Some(now.duration_since(state.last_event).as_secs_f64());
        state.observed.total_seconds = Some(now.duration_since(state.arm_start).as_secs_f64());
        state.observed.clone()
    }
}

impl Observer for AttemptTimer {
    fn attempt_started(&self, kind: Loop) {
        if kind != Loop::Fit {
            return;
        }
        let now = Instant::now();
        let mut state = self
            .state
            .lock()
            .expect("the attempt timer is not poisoned");
        if state.observed.setup_seconds.is_none() {
            state.observed.setup_seconds = Some(now.duration_since(state.arm_start).as_secs_f64());
        }
        state.mark = Some(now);
    }

    fn iteration(&self, kind: Loop, snapshot: &IterationSnapshot<'_>) {
        if kind != Loop::Fit {
            return;
        }
        let now = Instant::now();
        let mut state = self
            .state
            .lock()
            .expect("the attempt timer is not poisoned");
        let mark = state.mark.take();
        state.last_event = now;
        let trailing_converged = snapshot.rejection == Some("already-converged")
            || (snapshot.rejection.is_none()
                && snapshot.step == 0.0
                && snapshot.gradient_norm < self.gradient_tolerance);
        if trailing_converged {
            state.observed.trailing_converged_entries += 1;
            return;
        }
        let Some(mark) = mark else {
            state.observed.untimed_reports += 1;
            return;
        };
        let record = AttemptRecord {
            attempt: snapshot.iteration,
            seconds: now.duration_since(mark).as_secs_f64(),
            status: snapshot.rejection.unwrap_or(ACCEPTED).to_string(),
            objective: snapshot.objective,
            gradient_norm: snapshot.gradient_norm,
            step: snapshot.step,
            excluded_from_summary: false,
        };
        state.observed.attempts.push(record);
    }

    fn advance(&self, _unit: Unit, _completed: usize, _total: Option<usize>) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn snapshot(
        iteration: usize,
        step: f64,
        rejection: Option<&'static str>,
    ) -> IterationSnapshot<'static> {
        IterationSnapshot {
            iteration,
            objective: 1.0,
            gradient_norm: 0.5,
            step,
            trust_region_radius: None,
            rejection,
            rejection_detail: None,
        }
    }

    #[test]
    fn setup_and_the_gaps_between_attempts_are_not_attempt_time() {
        let timer = AttemptTimer::start(1e-6);
        std::thread::sleep(Duration::from_millis(60)); // setup: initial evaluation
        timer.attempt_started(Loop::Fit);
        std::thread::sleep(Duration::from_millis(20));
        timer.iteration(Loop::Fit, &snapshot(0, 1.0, None));
        std::thread::sleep(Duration::from_millis(60)); // between attempts: not an attempt
        timer.attempt_started(Loop::Fit);
        std::thread::sleep(Duration::from_millis(20));
        timer.iteration(Loop::Fit, &snapshot(1, 0.0, Some("poor-model-agreement")));
        std::thread::sleep(Duration::from_millis(30)); // the finish
        let observed = timer.finish();
        assert!(observed.setup_seconds.unwrap() >= 0.06);
        assert_eq!(observed.attempts.len(), 2);
        for attempt in &observed.attempts {
            assert!(
                attempt.seconds >= 0.02 && attempt.seconds < 0.055,
                "{}",
                attempt.seconds
            );
        }
        assert_eq!(observed.attempts[0].status, ACCEPTED);
        assert_eq!(observed.attempts[1].status, "poor-model-agreement");
        assert!(observed.finish_seconds.unwrap() >= 0.03);
        assert!(observed.total_seconds.unwrap() >= 0.19);
    }

    #[test]
    fn trailing_converged_entries_and_unmarked_reports_are_not_attempts() {
        let timer = AttemptTimer::start(1e-3);
        timer.attempt_started(Loop::Fit);
        timer.iteration(Loop::Fit, &snapshot(0, 0.0, Some("already-converged")));
        // A line-search loop's trailing entry: no reason, no step, a gradient under the tolerance.
        timer.attempt_started(Loop::Fit);
        let mut converged = snapshot(1, 0.0, None);
        converged.gradient_norm = 1e-9;
        timer.iteration(Loop::Fit, &converged);
        // A report with no attempt start before it is counted, never timed.
        timer.iteration(Loop::Fit, &snapshot(2, 1.0, None));
        // Another loop's reports are not this fit's.
        timer.attempt_started(Loop::DesignSearch);
        timer.iteration(Loop::DesignSearch, &snapshot(3, 1.0, None));
        let observed = timer.finish();
        assert!(observed.attempts.is_empty());
        assert_eq!(observed.trailing_converged_entries, 2);
        assert_eq!(observed.untimed_reports, 1);
    }
}
