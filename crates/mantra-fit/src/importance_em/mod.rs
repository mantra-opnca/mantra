//! Importance-sampling EM (issue #304, `docs/extended-inference.md` section 4): Monte Carlo EM
//! whose E-step is an importance sample of each subject's conditional distribution
//! (`mantra_engine::importance_sampling`) and whose M-step is the shared one
//! (`crate::expectation_maximization`), unchanged.
//!
//! Each iterate draws every subject's sample from a declared proposal on a stream keyed by the
//! iterate, turns the draws with a positive weight into weighted latent points, and takes the
//! shared M-step from them. The step is accepted only where the change in the EM surrogate it
//! makes is shown positive by the ascent rule of Caffo, Jank and Jones (2005); otherwise the
//! sample grows by appending draws on the same stream and the M-step is taken again. The stage
//! stops as `stationary` where the upper bound on that change falls below a declared tolerance,
//! and its one reported objective is the evaluation-only importance estimate at its last iterate,
//! on a stream of its own. The surrogate, the per-iterate changes and the final objective are
//! three different numbers, and the result keeps them apart.
//!
//! It is an opt-in stage, never the production estimator and never authoritative in a pipeline.
//! The method references (NONMEM's `IMP` and `IMPMAP`) say what the proposal policies are; no
//! compatibility with any tool is claimed.

mod fit;
mod result;

pub use fit::fit_importance_em;
pub use result::{
    ImportanceEmAscent, ImportanceEmFitResult, ImportanceEmIteration, ImportanceEmStop,
};

use mantra_engine::importance_sampling::{ImportanceProposal, ImportanceSettings};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::importance::ImportanceSamplingPolicy;
use crate::iterative_two_stage::FailedSubjectPolicy;

/// The stage's name, as a result and a stage header report it.
pub const IMPORTANCE_EM_OBJECTIVE: &str = "ImportanceSamplingEm";

/// Where each iterate's proposals come from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProposalPolicy {
    /// Every iterate: each subject's conditional mode and the inverse of its conditional Hessian,
    /// from a production Laplace evaluation at the iterate (as NONMEM's `IMPMAP` re-centres each
    /// iteration; the curvature here is the Laplace term's own exact factor).
    ModeCurvature,
    /// The previous iterate's weighted mean and covariance of each subject's draws, moved with
    /// the M-step's means and re-expressed in the new factor (as NONMEM's `IMP`). A subject whose
    /// draws' effective sample size fell below the floor, or whose weighted covariance has no
    /// Cholesky factor, is refreshed from its mode, counted and named.
    MomentAdaptation {
        refresh_below_effective_sample_size: f64,
    },
    /// `moment_adaptation`, with every subject refreshed from its mode every
    /// `mode_refresh_every` iterates.
    Hybrid {
        mode_refresh_every: usize,
        refresh_below_effective_sample_size: f64,
    },
}

impl ProposalPolicy {
    pub fn name(&self) -> &'static str {
        match self {
            Self::ModeCurvature => "mode_curvature",
            Self::MomentAdaptation { .. } => "moment_adaptation",
            Self::Hybrid { .. } => "hybrid",
        }
    }

    /// Whether every subject's proposal is placed by its mode at iterate `iteration`.
    pub(crate) fn refreshes_every_subject(&self, iteration: usize) -> bool {
        match *self {
            Self::ModeCurvature => true,
            Self::MomentAdaptation { .. } => iteration == 0,
            Self::Hybrid {
                mode_refresh_every, ..
            } => iteration.is_multiple_of(mode_refresh_every),
        }
    }

    pub(crate) fn refresh_floor(&self) -> f64 {
        match *self {
            Self::ModeCurvature => f64::INFINITY,
            Self::MomentAdaptation {
                refresh_below_effective_sample_size,
            }
            | Self::Hybrid {
                refresh_below_effective_sample_size,
                ..
            } => refresh_below_effective_sample_size,
        }
    }
}

/// The ascent rule of Caffo, Jank and Jones (2005), sections 2.1 to 2.3.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AscentRule {
    /// The step is accepted when `dQ - z_alpha ASE > 0` (their expression 12).
    pub alpha: f64,
    /// The type-2 error rate the next iterate's starting sample is sized for (their equation 15).
    pub beta: f64,
    /// The stage is stationary when `dQ + z_gamma ASE < tolerance` (their expression 13).
    pub gamma: f64,
    /// In nats of the population's sum.
    pub tolerance: f64,
    /// An unresolved step appends `m / growth_divisor` draws per subject (their `k`).
    pub growth_divisor: usize,
    /// The largest sample per subject; a step that would need more stops the stage as
    /// `draw_budget`.
    pub maximum_draws: usize,
}

impl Default for AscentRule {
    fn default() -> Self {
        Self {
            alpha: 0.25,
            beta: 0.25,
            gamma: 0.05,
            // Issue #304's gate GA: at 1e-2 the stage stopped with 0.03 to 0.05 standard errors of
            // Monte Carlo error that nlmixr2's longer runs did not keep
            // (`validation/importance_em/README.md` section 6).
            tolerance: 1e-3,
            growth_divisor: 3,
            maximum_draws: 6000,
        }
    }
}

/// The derivatives the M-step's conditional maximization reads (issue #177). Both descend the same
/// surrogate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ConditionalMaximizationMethod {
    #[default]
    TrustRegion,
    FirstOrder,
}

impl ConditionalMaximizationMethod {
    fn is_default(&self) -> bool {
        *self == Self::TrustRegion
    }
}

/// The declared rules of the stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportanceEmPolicy {
    /// The master seed of every E-step stream.
    pub seed: u64,
    /// Draws per subject at the first iterate.
    pub draws: usize,
    pub proposal: ImportanceProposal,
    /// A multiplier on the proposal's scale.
    pub proposal_scale: f64,
    pub proposal_policy: ProposalPolicy,
    /// Accepted iterates at most; the stage stops as `budget` after them.
    pub iterations: usize,
    pub ascent: AscentRule,
    /// Trust-region iterations of the surrogate's conditional maximization per M-step.
    pub conditional_maximization_steps: usize,
    /// How those steps are taken: `trust_region` in the surrogate's exact Hessian, or
    /// `first_order` by limited-memory BFGS on its gradient, whose cost does not grow with the
    /// square of a network's weights (issue #177).
    #[serde(
        default,
        skip_serializing_if = "ConditionalMaximizationMethod::is_default"
    )]
    pub conditional_maximization: ConditionalMaximizationMethod,
    /// What the M-step does with a subject whose draws have no weight.
    pub failed_subject: FailedSubjectPolicy,
    /// The evaluation at the last iterate that is the stage's reported objective: the
    /// `importance-sampling` stage's rules, on its own streams.
    pub final_evaluation: ImportanceSamplingPolicy,
}

impl Default for ImportanceEmPolicy {
    fn default() -> Self {
        Self {
            seed: 20_261_304,
            draws: 300,
            proposal: ImportanceProposal::StudentT {
                degrees_of_freedom: 4.0,
            },
            proposal_scale: 1.0,
            // Issue #304's gate GA: as accurate as re-centring every iterate on both fixtures of the
            // recovery study, at a quarter of its Laplace evaluations, and re-centred often enough
            // that a moment-adapted proposal cannot drift for long
            // (`validation/importance_em/README.md` section 5).
            proposal_policy: ProposalPolicy::Hybrid {
                mode_refresh_every: 5,
                refresh_below_effective_sample_size: 50.0,
            },
            iterations: 50,
            ascent: AscentRule::default(),
            conditional_maximization_steps: 3,
            conditional_maximization: ConditionalMaximizationMethod::TrustRegion,
            failed_subject: FailedSubjectPolicy::RefuseIteration,
            final_evaluation: ImportanceSamplingPolicy::default(),
        }
    }
}

impl ImportanceEmPolicy {
    pub(crate) fn settings(&self, draws: usize) -> ImportanceSettings {
        ImportanceSettings {
            draws,
            proposal: self.proposal,
            proposal_scale: self.proposal_scale,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let refuse = |message: String| Err(MantraError::Validation(message));
        self.settings(self.draws).validate()?;
        if self.iterations == 0 {
            return refuse("importance_em.iterations must be at least one".into());
        }
        if self.conditional_maximization_steps == 0 {
            return refuse(
                "importance_em.conditional_maximization_steps must be at least one".into(),
            );
        }
        let rule = &self.ascent;
        for (name, value) in [
            ("alpha", rule.alpha),
            ("beta", rule.beta),
            ("gamma", rule.gamma),
        ] {
            if !(value > 0.0 && value < 0.5) {
                return refuse(format!(
                    "importance_em.ascent.{name} must lie in (0, 0.5), got {value}"
                ));
            }
        }
        if !(rule.tolerance.is_finite() && rule.tolerance > 0.0) {
            return refuse(format!(
                "importance_em.ascent.tolerance must be a positive finite number, got {}",
                rule.tolerance
            ));
        }
        if rule.growth_divisor == 0 {
            return refuse("importance_em.ascent.growth_divisor must be at least one".into());
        }
        if rule.maximum_draws < self.draws {
            return refuse(format!(
                "importance_em.ascent.maximum_draws ({}) is below the starting draws ({})",
                rule.maximum_draws, self.draws
            ));
        }
        match self.proposal_policy {
            ProposalPolicy::ModeCurvature => {}
            ProposalPolicy::MomentAdaptation {
                refresh_below_effective_sample_size: floor,
            }
            | ProposalPolicy::Hybrid {
                refresh_below_effective_sample_size: floor,
                ..
            } => {
                if !(floor.is_finite() && floor >= 1.0) {
                    return refuse(format!(
                        "importance_em.proposal_policy.refresh_below_effective_sample_size must be \
                         at least one, got {floor}"
                    ));
                }
            }
        }
        if let ProposalPolicy::Hybrid {
            mode_refresh_every: 0,
            ..
        } = self.proposal_policy
        {
            return refuse(
                "importance_em.proposal_policy.mode_refresh_every must be at least one".into(),
            );
        }
        self.final_evaluation.validate()
    }
}
