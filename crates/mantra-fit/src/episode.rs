//! A population fit as a sequence of optimizer episodes over one run (issue #286).
//!
//! A fitter opens its [`FitRunContext`], runs its loop as an episode from the run's current point
//! and finishes the run once. An episode starts with fresh optimizer state (no quasi-Newton
//! history, a fresh trust-region radius) and continues the run's iteration numbering, budget,
//! warm modes, exclusions and diagnostics. With no saddle audit requested a fit is one episode
//! over the whole iteration budget, exactly as before; the audit (`crate::saddle_audit`) may run
//! another after it moves the point.

use crate::acceptance::ResolutionStop;
use crate::run_context::FitRunContext;
use mantra_types::Result;
use serde::{Deserialize, Serialize};

/// Why an optimizer episode ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeStop {
    /// The gradient norm met `gradient_tolerance` (at the episode's start or after a step).
    Gradient,
    /// An accepted step no longer moved the objective, with the gradient inside the plateau bound.
    Plateau,
    /// No step could be told apart from the objective's own error (a line search that accepted
    /// nothing, a trust region at the objective's resolution or a resolved radius collapse).
    NoiseFloor,
    /// The opt-in stop on a nearly singular conditional Hessian (issue #271).
    ConditionalHessianStop,
    /// The iteration budget ran out.
    Budget,
    /// The derivatives the optimizer continues from could not be computed at a point it accepted
    /// (issue #270).
    StoppedAtAcceptedPoint,
    /// The trust region collapsed with an unresolved trial since its last step.
    RadiusCollapsed,
    /// A line search accepted no step and the gradient is outside the plateau bound.
    NoStep,
    /// An EM iterate stopped moving: its largest change in chart units met the declared
    /// fixed-point tolerance (issue #307).
    FixedPoint,
    /// The problem's free coordinates changed at an accepted point: the segmented fit's count law
    /// reached a face of its simplex, and the fit continues in the chart of the face (issue #293).
    SupportChanged,
}

impl EpisodeStop {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gradient => "gradient",
            Self::Plateau => "plateau",
            Self::NoiseFloor => "noise_floor",
            Self::ConditionalHessianStop => "conditional_hessian_stop",
            Self::Budget => "budget",
            Self::StoppedAtAcceptedPoint => "stopped_at_accepted_point",
            Self::RadiusCollapsed => "radius_collapsed",
            Self::NoStep => "no_step",
            Self::FixedPoint => "fixed_point",
            Self::SupportChanged => "support_changed",
        }
    }
}

/// How one episode ended.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EpisodeEnd {
    pub(crate) converged: bool,
    pub(crate) resolution_stop: Option<ResolutionStop>,
    pub(crate) stop: EpisodeStop,
}

impl EpisodeEnd {
    pub(crate) fn new(
        converged: bool,
        resolution_stop: Option<ResolutionStop>,
        stop: EpisodeStop,
    ) -> Self {
        Self {
            converged,
            resolution_stop,
            stop,
        }
    }
}

/// A fitter as the saddle audit drives it: its run, and its loop as an episode.
pub(crate) trait EpisodeDriver<'a> {
    fn run(&self) -> &FitRunContext<'a>;
    fn run_mut(&mut self) -> &mut FitRunContext<'a>;
    /// Runs the optimizer from the run's current point, with fresh optimizer state, for at most
    /// `budget` iterations.
    fn episode(&mut self, budget: usize) -> Result<EpisodeEnd>;
    /// Brings whatever the driver holds about the current point up to date after the audit
    /// adopted a new point into the run. An error leaves the driver as it was; the audit then
    /// restores the run's previous point.
    fn adopted(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A line-search fitter: the run and the loop that continues it.
pub(crate) struct LineSearchDriver<'a, F> {
    pub(crate) run: FitRunContext<'a>,
    pub(crate) episode: F,
}

impl<'a, F> EpisodeDriver<'a> for LineSearchDriver<'a, F>
where
    F: FnMut(&mut FitRunContext<'a>, usize) -> Result<EpisodeEnd>,
{
    fn run(&self) -> &FitRunContext<'a> {
        &self.run
    }
    fn run_mut(&mut self) -> &mut FitRunContext<'a> {
        &mut self.run
    }
    fn episode(&mut self, budget: usize) -> Result<EpisodeEnd> {
        (self.episode)(&mut self.run, budget)
    }
}
