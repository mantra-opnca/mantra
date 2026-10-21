//! How a fit decides it is done and which steps it accepts, as a declared per-call policy
//! (issue #263).
//!
//! Every field is "historical" by default: the fitter keeps its own rule, so an
//! unspecified policy runs every fitter's defaults and serializes to nothing. A field
//! that is set replaces exactly one rule, in the one place that reads it. A knob an optimizer does
//! not read is an error ([`StoppingPolicy::validate_for`]), never silently ignored.
//!
//! Where a new rule goes: a field here, its resolution in the accessor beside it, the fitter that
//! reads it, [`StoppingPolicy::validate_for`] for the families that cannot honor it, a CLI flag
//! in `StoppingArgs`, and a test that fails when the field is ignored
//! (`docs/extending-optimizers.md`, "Stopping and acceptance policy").

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::catalog::OptimizerFamily;

/// Trust-region step acceptance: a step is taken when the actual-to-predicted reduction ratio
/// exceeds this (every trust-region fitter, and `rtr_core`).
pub const DEFAULT_ACCEPTANCE_RATIO: f64 = 1e-4;
/// Smallest trust-region radius before a stall is reported.
pub const DEFAULT_RADIUS_MIN: f64 = 1e-12;
/// Largest trust-region radius.
pub const DEFAULT_RADIUS_MAX: f64 = 100.0;
/// A trust-region plateau also requires the accepted step to be shorter than this.
pub const DEFAULT_PLATEAU_STEP_GATE: f64 = 1e-5;
/// Armijo sufficient decrease: a line-search step is taken when it delivers at least this
/// fraction of the decrease its gradient predicts, `f(x + a p) <= f(x) + c1 a g.p`.
///
/// It was the textbook `1e-4` until issue #278. That is the test which is meant to refuse a step
/// that is too long, and at `1e-4` it refuses almost none: from a badly misspecified start
/// (`validation/random_effect_transforms`' `heavy_tail_t_dist` fixture) the full natural-gradient
/// step multiplied a variance by `e^44` and delivered `0.03%` of the predicted decrease, which
/// passed, and `Rbfgs` and `Fisher` were stranded at an Omega of `7.6e17` where the information
/// matrix is numerically singular. One percent refuses that step by a factor of 33. `0.1` is too
/// strict for the quasi-Newton optimizers, which then refuse steps they need
/// (`validation/random_effect_transforms/metric_degeneracy/README.md`, section 6).
pub const DEFAULT_ARMIJO_C1: f64 = 1e-2;

/// The form of the objective-change test of a plateau stop. The comparator (strict or not), the
/// sign convention and the norm the gradient bound is measured in stay each family's own; this
/// chooses only whether the change is compared to `objective_tolerance` as it is (`Absolute`) or
/// scaled by `1 + |objective|` (`Relative`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum PlateauObjective {
    /// The fitter's own rule: absolute for the trust-region fitters, relative for the descent
    /// family, BFGS/L-BFGS, R-BFGS and the joint simultaneous step.
    #[default]
    Historical,
    Absolute,
    Relative,
}

impl PlateauObjective {
    /// This choice, with `Historical` read as the fitter's own form.
    pub(crate) fn resolve(self, historical: PlateauObjective) -> PlateauObjective {
        match self {
            Self::Historical => historical,
            declared => declared,
        }
    }

    fn is_historical(&self) -> bool {
        *self == Self::Historical
    }
}

impl std::str::FromStr for PlateauObjective {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "historical" => Ok(Self::Historical),
            "absolute" => Ok(Self::Absolute),
            "relative" => Ok(Self::Relative),
            _ => Err(MantraError::Validation(format!(
                "unknown plateau objective form '{s}'; expected one of 'historical', 'absolute', \
                 'relative'"
            ))),
        }
    }
}

/// The step-length condition of a trust-region plateau stop.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum PlateauStepGate {
    /// `step_norm < DEFAULT_PLATEAU_STEP_GATE`.
    #[default]
    Historical,
    /// No step condition: an accepted step that no longer moves the objective inside the
    /// gradient bound is a plateau however long it was.
    Disabled,
    /// `step_norm < bound`.
    Below(f64),
}

impl PlateauStepGate {
    /// The bound the step must be under, or `None` for no condition.
    pub(crate) fn bound(self) -> Option<f64> {
        match self {
            Self::Historical => Some(DEFAULT_PLATEAU_STEP_GATE),
            Self::Disabled => None,
            Self::Below(bound) => Some(bound),
        }
    }

    fn is_historical(&self) -> bool {
        *self == Self::Historical
    }
}

impl std::str::FromStr for PlateauStepGate {
    type Err = MantraError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "historical" => Ok(Self::Historical),
            "none" | "disabled" => Ok(Self::Disabled),
            number => number.parse::<f64>().map(Self::Below).map_err(|_| {
                MantraError::Validation(format!(
                    "unknown plateau step gate '{s}'; expected 'historical', 'none' or a number"
                ))
            }),
        }
    }
}

/// The declared stopping and step-acceptance rules of a fit (issue #263). The thresholds they
/// are compared with (`gradient_tolerance`, `objective_tolerance`, `plateau_gradient_multiplier`,
/// `initial_step`) stay on [`crate::FitConfig`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StoppingPolicy {
    /// Plateau stop's objective-change test, for every optimizer.
    #[serde(default, skip_serializing_if = "PlateauObjective::is_historical")]
    pub plateau_objective: PlateauObjective,
    /// Plateau stop's step-length condition (trust-region fitters only).
    #[serde(default, skip_serializing_if = "PlateauStepGate::is_historical")]
    pub plateau_step_gate: PlateauStepGate,
    /// Trust-region acceptance: a step is taken when `rho` exceeds this (trust-region and joint
    /// simultaneous fitters). Default [`DEFAULT_ACCEPTANCE_RATIO`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance_ratio: Option<f64>,
    /// Smallest trust-region radius (trust-region and joint fitters). Default
    /// [`DEFAULT_RADIUS_MIN`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_min: Option<f64>,
    /// Largest trust-region radius (trust-region and joint fitters). Default
    /// [`DEFAULT_RADIUS_MAX`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius_max: Option<f64>,
    /// Armijo sufficient-decrease constant `c1` (line-search optimizers only). Default
    /// [`DEFAULT_ARMIJO_C1`]; `1e-4` is the value every line-search optimizer ran before issue
    /// #278.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub armijo_c1: Option<f64>,
    /// Factor a rejected line-search step is multiplied by (line-search optimizers only).
    /// Default is the optimizer's own, `0.5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub armijo_backtrack: Option<f64>,
    /// Trials before a line search gives up (line-search optimizers only). Default is the
    /// optimizer's own: 20 for the descent family, 25 for BFGS, L-BFGS and R-BFGS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub armijo_max_trials: Option<usize>,
    /// Ends the fit, not converged, at the first point where a Laplace block's conditional
    /// Hessian has a prior-whitened eigenvalue under this (issue #271; every fitter). Off by
    /// default. The fit's audit reports such a block whether or not the fit stops on it; stopping
    /// saves the iterations a fit would spend following it and changes no estimate for the better
    /// (`validation/laplace_curvature/README.md`). It costs one exact Hessian per block per
    /// iteration. Must be finite and not negative.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_hessian_stop_below: Option<f64>,
}

impl StoppingPolicy {
    /// Whether every rule is the fitter's own (the policy that serializes to nothing).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// What a result records: nothing for the default policy.
    pub(crate) fn recorded(&self) -> Option<Self> {
        (!self.is_default()).then(|| self.clone())
    }

    /// The radius a fit starts at: the historical `max(initial_step, 1)`, held under a declared
    /// `radius_max` (an undeclared maximum never clamps it, so a default fit is unchanged).
    pub(crate) fn starting_radius(&self, historical: f64) -> f64 {
        match self.radius_max {
            Some(max) => historical.min(max),
            None => historical,
        }
    }

    pub(crate) fn acceptance_ratio(&self) -> f64 {
        self.acceptance_ratio.unwrap_or(DEFAULT_ACCEPTANCE_RATIO)
    }

    /// `(radius_min, radius_max)`.
    pub(crate) fn radius_bounds(&self) -> (f64, f64) {
        (
            self.radius_min.unwrap_or(DEFAULT_RADIUS_MIN),
            self.radius_max.unwrap_or(DEFAULT_RADIUS_MAX),
        )
    }

    /// Rejects a knob the optimizer family never reads, and a value no rule can use, with an
    /// error naming the knob — a declared rule is never silently dropped.
    pub fn validate_for(&self, family: OptimizerFamily, entry_point: &str) -> Result<()> {
        let unread = |knob: &str, reason: &str| {
            Err(MantraError::Validation(format!(
                "stopping policy {knob} has no effect under {entry_point}: {reason} (issue #263)"
            )))
        };
        let line_search = family == OptimizerFamily::LineSearch;
        if !line_search {
            for (knob, set) in [
                ("armijo_c1", self.armijo_c1.is_some()),
                ("armijo_backtrack", self.armijo_backtrack.is_some()),
                ("armijo_max_trials", self.armijo_max_trials.is_some()),
            ] {
                if set {
                    return unread(knob, "it runs no Armijo line search");
                }
            }
        } else {
            for (knob, set) in [
                ("acceptance_ratio", self.acceptance_ratio.is_some()),
                ("radius_min", self.radius_min.is_some()),
                ("radius_max", self.radius_max.is_some()),
            ] {
                if set {
                    return unread(knob, "it has no trust region");
                }
            }
        }
        if family != OptimizerFamily::TrustRegion && !self.plateau_step_gate.is_historical() {
            return unread(
                "plateau_step_gate",
                "only the trust-region fitters stop on a step-length condition",
            );
        }
        self.validate_values()
    }

    fn validate_values(&self) -> Result<()> {
        let invalid = |what: &str| {
            Err(MantraError::Validation(format!(
                "stopping policy {what} (issue #263)"
            )))
        };
        if let Some(c1) = self.armijo_c1 {
            if !(c1 > 0.0 && c1 < 1.0) {
                return invalid(&format!("armijo_c1 = {c1} must be in (0, 1)"));
            }
        }
        if let Some(factor) = self.armijo_backtrack {
            if !(factor > 0.0 && factor < 1.0) {
                return invalid(&format!("armijo_backtrack = {factor} must be in (0, 1)"));
            }
        }
        if self.armijo_max_trials == Some(0) {
            return invalid("armijo_max_trials must be at least 1");
        }
        if let Some(threshold) = self.conditional_hessian_stop_below {
            if !threshold.is_finite() || threshold < 0.0 {
                return invalid(&format!(
                    "conditional_hessian_stop_below = {threshold} must be finite and not negative"
                ));
            }
        }
        if let Some(ratio) = self.acceptance_ratio {
            // Above 0.25 a step the radius rule would shrink on could still be taken; the rule
            // pairs acceptance below the shrink threshold.
            if !(0.0..0.25).contains(&ratio) {
                return invalid(&format!(
                    "acceptance_ratio = {ratio} must be in [0, 0.25), below the radius shrink \
                     threshold"
                ));
            }
        }
        let (radius_min, radius_max) = self.radius_bounds();
        if !(radius_min.is_finite() && radius_max.is_finite() && 0.0 < radius_min) {
            return invalid("radius_min and radius_max must be finite and radius_min positive");
        }
        if radius_min >= radius_max {
            return invalid(&format!(
                "radius_min = {radius_min} must be below radius_max = {radius_max}"
            ));
        }
        if let PlateauStepGate::Below(bound) = self.plateau_step_gate {
            if !(bound.is_finite() && bound >= 0.0) {
                return invalid(&format!(
                    "plateau_step_gate = {bound} must be finite and non-negative"
                ));
            }
        }
        Ok(())
    }

    /// One line for `FitResult::boundary_diagnostics`-style reports: every non-default rule.
    pub fn description(&self) -> String {
        let mut parts = Vec::new();
        if !self.plateau_objective.is_historical() {
            parts.push(format!("plateau_objective={:?}", self.plateau_objective));
        }
        if !self.plateau_step_gate.is_historical() {
            parts.push(format!("plateau_step_gate={:?}", self.plateau_step_gate));
        }
        for (name, value) in [
            ("acceptance_ratio", self.acceptance_ratio),
            ("radius_min", self.radius_min),
            ("radius_max", self.radius_max),
            ("armijo_c1", self.armijo_c1),
            ("armijo_backtrack", self.armijo_backtrack),
        ] {
            if let Some(value) = value {
                parts.push(format!("{name}={value}"));
            }
        }
        if let Some(trials) = self.armijo_max_trials {
            parts.push(format!("armijo_max_trials={trials}"));
        }
        parts.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_serializes_to_nothing_and_round_trips() {
        let policy = StoppingPolicy::default();
        assert!(policy.is_default());
        assert_eq!(serde_json::to_string(&policy).unwrap(), "{}");
        let set = StoppingPolicy {
            plateau_step_gate: PlateauStepGate::Below(1e-9),
            armijo_max_trials: Some(3),
            ..Default::default()
        };
        let json = serde_json::to_string(&set).unwrap();
        assert_eq!(serde_json::from_str::<StoppingPolicy>(&json).unwrap(), set);
        assert!(serde_json::from_str::<StoppingPolicy>(r#"{"nope":1}"#).is_err());
    }

    #[test]
    fn a_knob_the_family_never_reads_is_an_error() {
        let armijo = StoppingPolicy {
            armijo_c1: Some(0.1),
            ..Default::default()
        };
        assert!(armijo
            .validate_for(OptimizerFamily::LineSearch, "fit_bfgs")
            .is_ok());
        for family in [
            OptimizerFamily::TrustRegion,
            OptimizerFamily::JointTrustRegion,
        ] {
            let error = armijo
                .validate_for(family, "fit_rtr")
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("armijo_c1") && error.contains("#263"),
                "{error}"
            );
        }
        let radius = StoppingPolicy {
            radius_max: Some(10.0),
            ..Default::default()
        };
        assert!(radius
            .validate_for(OptimizerFamily::LineSearch, "fit_bfgs")
            .is_err());
        assert!(radius
            .validate_for(OptimizerFamily::JointTrustRegion, "joint")
            .is_ok());
        let gate = StoppingPolicy {
            plateau_step_gate: PlateauStepGate::Disabled,
            ..Default::default()
        };
        assert!(gate
            .validate_for(OptimizerFamily::TrustRegion, "fit_rtr")
            .is_ok());
        for family in [
            OptimizerFamily::LineSearch,
            OptimizerFamily::JointTrustRegion,
        ] {
            assert!(gate.validate_for(family, "x").is_err());
        }
    }

    #[test]
    fn out_of_range_values_are_errors() {
        let family = OptimizerFamily::TrustRegion;
        for policy in [
            StoppingPolicy {
                acceptance_ratio: Some(0.5),
                ..Default::default()
            },
            StoppingPolicy {
                radius_min: Some(0.0),
                ..Default::default()
            },
            StoppingPolicy {
                radius_min: Some(200.0),
                ..Default::default()
            },
            StoppingPolicy {
                plateau_step_gate: PlateauStepGate::Below(-1.0),
                ..Default::default()
            },
        ] {
            assert!(
                policy.validate_for(family, "fit_rtr").is_err(),
                "{policy:?}"
            );
        }
        for policy in [
            StoppingPolicy {
                armijo_c1: Some(1.0),
                ..Default::default()
            },
            StoppingPolicy {
                armijo_backtrack: Some(0.0),
                ..Default::default()
            },
            StoppingPolicy {
                armijo_max_trials: Some(0),
                ..Default::default()
            },
        ] {
            assert!(
                policy
                    .validate_for(OptimizerFamily::LineSearch, "fit_bfgs")
                    .is_err(),
                "{policy:?}"
            );
        }
    }

    #[test]
    fn step_gate_and_form_parse() {
        assert_eq!(
            "none".parse::<PlateauStepGate>().unwrap(),
            PlateauStepGate::Disabled
        );
        assert_eq!(
            "1e-9".parse::<PlateauStepGate>().unwrap(),
            PlateauStepGate::Below(1e-9)
        );
        assert!("fast".parse::<PlateauStepGate>().is_err());
        assert_eq!(
            "relative".parse::<PlateauObjective>().unwrap(),
            PlateauObjective::Relative
        );
        assert!("rel".parse::<PlateauObjective>().is_err());
    }
}
