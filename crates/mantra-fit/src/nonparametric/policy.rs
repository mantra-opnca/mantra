//! The declared rules of an NPAG stage (issue #304, `docs/nonparametric.md`):
//! `FitConfig::support_distribution`, `mantra fit --support-request`.

use mantra_engine::support_likelihood::SupportBox;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::grid::GridSettings;
use super::interior_point::InteriorPointSettings;

/// The stage's name, as a result and a stage header report it: the population likelihood under a
/// discrete mixing distribution of the random effects, every subject's integral a finite sum.
pub const DISCRETE_MIXING_OBJECTIVE: &str = "DiscreteMixingContinuous";

/// How the shared parameters (the residual parameters and every free fixed effect no random effect
/// is mu-referenced to) move: rounds of an exact EM step at fixed support, each followed by a
/// grid search at the new values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SharedParameterRules {
    /// Whether they move at all; held, the stage is one grid search at the package's values.
    pub update: bool,
    /// The rounds allowed before the named budget stop.
    pub max_rounds: usize,
    /// The surrogate's trust-region steps per EM step.
    pub steps: usize,
    /// The surrogate's gradient tolerance.
    pub gradient_tolerance: f64,
    /// The log-likelihood gain of an EM step at fixed support under which the shared parameters
    /// have settled, in nats.
    pub tolerance: f64,
}

impl Default for SharedParameterRules {
    fn default() -> Self {
        Self {
            update: true,
            max_rounds: 20,
            steps: 20,
            gradient_tolerance: 1e-6,
            tolerance: 1e-4,
        }
    }
}

/// What a subject bootstrap re-solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapMode {
    /// The weights on the stage's support, from the cached likelihoods' resampled rows.
    FixedSupport,
    /// The whole search on each resampled population, at the stage's shared parameters.
    Adaptive,
}

/// A declared subject bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapRules {
    pub replicates: usize,
    pub seed: u64,
    pub mode: BootstrapMode,
}

/// The declared rules of an NPAG stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SupportDistributionPolicy {
    /// The box of random-effect coordinates the support lives in, one interval per effect in the
    /// plan's order. Required: the package's Omega is not read.
    #[serde(rename = "box")]
    pub region: SupportBox,
    /// The initial grid's size: a prefix of an Owen-scrambled Sobol' sequence.
    #[serde(default = "default_initial_points")]
    pub initial_points: usize,
    /// The Sobol' scramble's seed.
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub grid: GridSettings,
    #[serde(default)]
    pub interior_point: InteriorPointSettings,
    #[serde(default)]
    pub shared: SharedParameterRules,
    /// The most subjects the stage takes: each interior-point iteration factors an `N x N` matrix.
    #[serde(default = "default_max_subjects")]
    pub max_subjects: usize,
    /// Scrambled Sobol' points in the box, off the support, at which the directional derivative is
    /// probed after the search: a lower bound on its supremum, never a certificate.
    #[serde(default = "default_probes")]
    pub probes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapRules>,
    /// The Gauss-Hermite nodes per effect of the integral over a plan's occasion effects (issue
    /// #494). Read only where the plan has some.
    #[serde(
        default = "default_occasion_nodes",
        skip_serializing_if = "is_default_occasion_nodes"
    )]
    pub occasion_nodes_per_effect: usize,
}

/// The nodes per occasion effect where a request declares none.
pub const DEFAULT_OCCASION_NODES_PER_EFFECT: usize = 5;

fn default_occasion_nodes() -> usize {
    DEFAULT_OCCASION_NODES_PER_EFFECT
}

fn is_default_occasion_nodes(nodes: &usize) -> bool {
    *nodes == DEFAULT_OCCASION_NODES_PER_EFFECT
}

fn default_initial_points() -> usize {
    2048
}

fn default_seed() -> u64 {
    20_261_304
}

fn default_max_subjects() -> usize {
    2000
}

fn default_probes() -> usize {
    256
}

impl SupportDistributionPolicy {
    pub fn validate(&self, dimension: usize, subjects: usize) -> Result<()> {
        self.region.validate(dimension)?;
        self.grid.validate()?;
        self.interior_point.validate()?;
        if self.initial_points == 0 {
            return Err(MantraError::Validation(
                "npag: initial_points must be positive".into(),
            ));
        }
        if subjects > self.max_subjects {
            return Err(MantraError::Unsupported(format!(
                "npag: {subjects} subjects, above the declared limit of {} (each interior-point \
                 iteration factors an N x N matrix; raise `max_subjects` to accept the cost)",
                self.max_subjects
            )));
        }
        if self.occasion_nodes_per_effect == 0 {
            return Err(MantraError::Validation(
                "npag: occasion_nodes_per_effect must be positive".into(),
            ));
        }
        let shared = &self.shared;
        if shared.update
            && (shared.max_rounds == 0
                || shared.steps == 0
                || !(shared.tolerance > 0.0 && shared.tolerance.is_finite())
                || !(shared.gradient_tolerance > 0.0 && shared.gradient_tolerance.is_finite()))
        {
            return Err(MantraError::Validation(
                "npag: shared parameter rules need positive max_rounds, steps, tolerance and \
                 gradient_tolerance"
                    .into(),
            ));
        }
        if let Some(bootstrap) = &self.bootstrap {
            if bootstrap.replicates == 0 {
                return Err(MantraError::Validation(
                    "npag: a bootstrap needs at least one replicate".into(),
                ));
            }
        }
        Ok(())
    }
}
