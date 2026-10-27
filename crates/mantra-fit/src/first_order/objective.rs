//! Which population objective a fit optimizes, and the declared rules of the first-order
//! Fisher-Rao recovery step (issue #305).

use mantra_information::FirstOrderInformationVariant;
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{FitConfig, OptimizerKind};

/// The population objective a fit optimizes: an analysis request, never model grammar. The
/// default is the subject-marginal integral `FitConfig::marginal_approximation` approximates
/// (`LaplaceContinuous` or adaptive Gauss-Hermite), every release before issue #305, and it
/// serializes to nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PopulationObjective {
    /// The marginal integral of each subject, approximated as `marginal_approximation` declares.
    #[default]
    MarginalIntegral,
    /// The first-order Gaussian marginal law of each subject's observations, linearized in the
    /// random effects at zero (`mantra_information::first_order_gaussian`). A named approximation:
    /// not `LaplaceContinuous`, not a lower-order Laplace term, not FOCE/FOCEI. Only
    /// [`OptimizerKind::FullFisherRaoTrustRegion`] optimizes it.
    FirstOrderGaussianContinuous {
        /// The Fisher information the step's metric is: `full` (the default) or the experimental
        /// `block_diagonal` comparator, which never replaces it silently.
        #[serde(default, skip_serializing_if = "is_full")]
        information: FirstOrderInformationVariant,
    },
}

fn is_full(variant: &FirstOrderInformationVariant) -> bool {
    *variant == FirstOrderInformationVariant::Full
}

impl PopulationObjective {
    pub fn is_default(&self) -> bool {
        *self == Self::MarginalIntegral
    }

    /// The first-order objective's information variant, `None` for the marginal integral.
    pub fn first_order(&self) -> Option<FirstOrderInformationVariant> {
        match *self {
            Self::FirstOrderGaussianContinuous { information } => Some(information),
            Self::MarginalIntegral => None,
        }
    }

    /// The objective's name as a result reports it; the marginal integral's is its
    /// approximation's.
    pub fn name(&self, config: &FitConfig) -> String {
        match self {
            Self::MarginalIntegral => config.marginal_approximation.objective_name().to_string(),
            Self::FirstOrderGaussianContinuous { .. } => {
                mantra_information::FIRST_ORDER_GAUSSIAN_OBJECTIVE.into()
            }
        }
    }
}

/// How the first-order fitter globalizes its natural-gradient direction. The trust region is the
/// recovery step; the other two are experimental comparators of issue #305's ablation and never
/// replace it silently.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FisherRaoStepControl {
    /// The natural-gradient step scaled into a trust region of the metric's own norm.
    #[default]
    TrustRegion,
    /// The natural-gradient direction under the shared Armijo backtracking rules
    /// (`StoppingPolicy::armijo_*`, the descent optimizers' defaults).
    LineSearch,
    /// A BFGS direction in the chart's raw coordinates under the same backtracking rules: no
    /// Fisher scaling at all (the metric is still factored and reported).
    ChartQuasiNewton,
}

impl FisherRaoStepControl {
    pub fn name(self) -> &'static str {
        match self {
            Self::TrustRegion => "trust_region",
            Self::LineSearch => "line_search",
            Self::ChartQuasiNewton => "chart_quasi_newton",
        }
    }
}

/// The declared rules of the first-order recovery step. Every number is stated here and in the
/// result; none is a universal cutoff. The `provisional_v0` preset is the historical trust-region
/// rule of the marginal fitters (shrink by a quarter under a ratio of a quarter, double over three
/// quarters at the boundary), not yet calibrated for this objective: issue #305's pilot calibrates
/// it and its preregistration freezes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FisherRaoTrustRegionPolicy {
    /// The name of the rules, `provisional_v0` unless declared otherwise.
    pub preset: String,
    /// Whether these rules were calibrated for this objective. `provisional_v0` was not.
    pub calibrated: bool,
    #[serde(default)]
    pub step_control: FisherRaoStepControl,
    /// The first radius, in the metric's own norm `|s|_G` (an information distance).
    pub initial_radius: f64,
    /// A trial is accepted when its ratio of actual to predicted reduction exceeds this.
    pub acceptance_ratio: f64,
    /// Under this ratio (or on a refused trial) the radius is multiplied by `shrink_factor`.
    pub shrink_below: f64,
    pub shrink_factor: f64,
    /// Over this ratio, with the step at the boundary, the radius is multiplied by `grow_factor`.
    pub grow_above: f64,
    pub grow_factor: f64,
    pub radius_min: f64,
    pub radius_max: f64,
    /// Evaluations of the objective (start and trials) before the episode stops.
    pub max_evaluations: usize,
}

impl Default for FisherRaoTrustRegionPolicy {
    fn default() -> Self {
        Self {
            preset: "provisional_v0".into(),
            calibrated: false,
            step_control: FisherRaoStepControl::TrustRegion,
            initial_radius: 1.0,
            acceptance_ratio: crate::stopping_policy::DEFAULT_ACCEPTANCE_RATIO,
            shrink_below: 0.25,
            shrink_factor: 0.25,
            grow_above: 0.75,
            grow_factor: 2.0,
            radius_min: 1e-10,
            radius_max: 1e4,
            max_evaluations: 500,
        }
    }
}

impl FisherRaoTrustRegionPolicy {
    pub(crate) fn validate(&self) -> Result<()> {
        let positive = [
            ("initial_radius", self.initial_radius),
            ("shrink_factor", self.shrink_factor),
            ("grow_factor", self.grow_factor),
            ("radius_min", self.radius_min),
            ("radius_max", self.radius_max),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(MantraError::Validation(format!(
                    "fisher_rao.{name} must be a positive finite number, got {value}"
                )));
            }
        }
        if !(self.shrink_factor < 1.0 && self.grow_factor > 1.0) {
            return Err(MantraError::Validation(
                "fisher_rao.shrink_factor must be below one and grow_factor above one".into(),
            ));
        }
        if !(self.acceptance_ratio.is_finite()
            && self.acceptance_ratio >= 0.0
            && self.acceptance_ratio <= self.shrink_below
            && self.shrink_below < self.grow_above)
        {
            return Err(MantraError::Validation(format!(
                "fisher_rao thresholds must satisfy 0 <= acceptance_ratio ({}) <= shrink_below ({}) \
                 < grow_above ({})",
                self.acceptance_ratio, self.shrink_below, self.grow_above
            )));
        }
        if !(self.radius_min <= self.initial_radius && self.initial_radius <= self.radius_max) {
            return Err(MantraError::Validation(
                "fisher_rao radii must satisfy radius_min <= initial_radius <= radius_max".into(),
            ));
        }
        if self.max_evaluations == 0 {
            return Err(MantraError::Validation(
                "fisher_rao.max_evaluations must be at least one".into(),
            ));
        }
        Ok(())
    }
}

/// Refuses, by name, an optimizer and objective that do not belong together, and every request
/// the first-order fitter would ignore. Called by every marginal fitter's dispatcher and by the
/// first-order fitter.
pub(crate) fn validate_population_objective(
    optimizer: OptimizerKind,
    config: &FitConfig,
) -> Result<()> {
    let first_order = config.population_objective.first_order().is_some();
    let fits_first_order =
        optimizer.spec().objective == crate::ObjectiveSupport::FirstOrderGaussian;
    if first_order && !fits_first_order {
        return Err(MantraError::Validation(format!(
            "{} optimizes the subject-marginal integral; the FirstOrderGaussianContinuous \
             objective is optimized only by full-fisher-rao-trust-region (issue #305)",
            optimizer.name()
        )));
    }
    if fits_first_order && !first_order {
        return Err(MantraError::Validation(format!(
            "{} optimizes the FirstOrderGaussianContinuous objective; declare it \
             (FitConfig::population_objective; `--population-objective \
             first-order-gaussian-continuous`) (issue #305)",
            optimizer.name()
        )));
    }
    if !first_order {
        if config.fisher_rao.is_some() {
            return Err(MantraError::Validation(
                "fisher_rao rules are read only by the first-order recovery step \
                 (full-fisher-rao-trust-region, issue #305)"
                    .into(),
            ));
        }
        return Ok(());
    }
    let mut ignored = Vec::new();
    if !config.marginal_approximation.is_default() {
        ignored.push("marginal_approximation");
    }
    if config.global_search.is_some() {
        ignored.push("global_search");
    }
    if !config.saddle_audit.is_default() {
        ignored.push("saddle_audit");
    }
    if !config.latent_coordinates.is_default() {
        ignored.push("latent_coordinates");
    }
    if !config.fixed_effect_metric.is_default() {
        ignored.push("fixed_effect_metric");
    }
    if config.conditional_hessian_flag_below.is_some()
        || config.stopping.conditional_hessian_stop_below.is_some()
    {
        ignored.push("conditional-Hessian audit (the objective has no Laplace blocks)");
    }
    if !ignored.is_empty() {
        return Err(MantraError::Validation(format!(
            "the FirstOrderGaussianContinuous objective has no conditional-mode search and no \
             marginal approximation, so {} would have no effect (issue #305)",
            ignored.join(", ")
        )));
    }
    if let Some(rules) = &config.fisher_rao {
        rules.validate()?;
    }
    Ok(())
}
