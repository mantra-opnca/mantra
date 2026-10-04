//! The `mantra.identifiability-request/v1alpha1` contract (issue #61): a detachable analysis
//! artifact naming *which information operator* is examined, *at which evaluation points*, and
//! *with which thresholds*. It is separate from the model, the event document and `RuntimePolicy`:
//! no scientific choice here is read from a runtime policy, and nothing is defaulted silently
//! except the documented threshold terms.

use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const IDENTIFIABILITY_REQUEST_SCHEMA: &str = "mantra.identifiability-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentifiabilityRequest {
    pub schema_version: String,
    /// `pre_fit_design` examines the model and event design before any fit (the primary use);
    /// `post_fit` anchors at a fitted point and needs the CLI's `--fit-report`.
    pub mode: AssessmentMode,
    /// The named information operator. Never defaulted: a matrix called "the FIM" without its
    /// expectation, chart and random-effect treatment is not a result.
    pub operator: OperatorSpec,
    #[serde(default)]
    pub thresholds: ThresholdSpec,
    /// Where the operator is evaluated. Empty means the anchor point only.
    #[serde(default)]
    pub evaluation_points: Vec<EvaluationPointSpec>,
    /// How a censored record is treated by an operator that cannot score its tail. The default
    /// refuses: a censored design record is never silently scored as an exact observation.
    #[serde(default)]
    pub censoring: CensoringTreatment,
    /// Loadings with squared magnitude below this are omitted from the per-direction display
    /// (the complete subspace basis and membership are always reported).
    #[serde(default = "default_loading_display_threshold")]
    pub loading_display_threshold: f64,
    /// Optional time windows for the record-contribution rollup, `[start, end)` in event time.
    #[serde(default)]
    pub time_windows: Vec<TimeWindow>,
}

fn default_loading_display_threshold() -> f64 {
    0.05
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AssessmentMode {
    PreFitDesign,
    PostFit,
}

/// The operator is named, not inferred. Each kind maps to exactly one `InformationKind` (or the
/// Monte Carlo evaluator) and the report echoes that operator's own metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OperatorSpec {
    /// Fixed-effect expected FIM at the zero random effect of an eta-only plan
    /// (`IndividualExpectedFimAtEtaZero`).
    EtaZeroExpectedFim,
    /// Fixed-effect expected FIM at the zero latent vector of an occasion/group-aware plan
    /// (`FixedEffectExpectedFimAtLatentZero`).
    LatentZeroExpectedFim,
    /// Stochastic confirmation (`MonteCarloExpectedFim`): the expected score outer product over
    /// `samples` simulated replicates of the design. `samples` must be at least the number of
    /// fixed-effect coordinates, since the estimate has rank at most `samples`. A direction is
    /// classified only when its eigenvalue `+/- interval_half_width_se` standard errors (the
    /// first-order delta-method standard error of that eigenvalue) lies wholly on one side of
    /// every cutoff; otherwise it is `indeterminate`.
    MonteCarloExpectedFim {
        samples: usize,
        seed: u64,
        interval_half_width_se: f64,
    },
    /// Omega expected information in the log-Cholesky chart, a separately named block.
    OmegaExpectedInformation,
    /// Residual-parameter expected information in the log-positive chart, a separately named block.
    ResidualExpectedInformation,
    /// Post-fit: the exact full Laplace observed Hessian (`PopulationLaplaceNllObservedHessian`),
    /// restricted to the fixed-effect block.
    LaplaceObservedHessian,
    /// Post-fit: the conditional Gauss-Newton matrix at the per-subject conditional modes.
    ConditionalGaussNewton,
    /// Post-fit: the subject score outer product (`SubjectScoreOuterProduct`).
    ScoreOuterProduct,
}

/// A threshold is resolved as `max(absolute, relative * lambda_max)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Threshold {
    pub absolute: f64,
    pub relative: f64,
}

/// Direction cutoffs, `lambda <= null` is null, `null < lambda <= weak` is weak, above is informed.
/// The defaults are calibration choices (see `validation/identifiability_design`), not scientific
/// constants, and the resolved absolute cutoffs are always echoed in the report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ThresholdSpec {
    pub null: Threshold,
    pub weak: Threshold,
}

impl Default for ThresholdSpec {
    fn default() -> Self {
        Self {
            null: Threshold {
                absolute: 0.0,
                relative: 1e-10,
            },
            weak: Threshold {
                absolute: 0.0,
                relative: 1e-4,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvaluationPointSpec {
    /// The package's own values (the fitted values in `post_fit` mode).
    Anchor,
    /// The anchor with the listed chart coordinates replaced. Every override names a coordinate of
    /// the model's own free fixed-effect chart; nothing else is changed.
    Explicit {
        label: String,
        coordinates: Vec<CoordinateValue>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateValue {
    /// A chart-coordinate label such as `log_CL`, in the report's `coordinate_labels` order.
    pub coordinate: String,
    /// The value in that chart coordinate, not the natural scale.
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CensoringTreatment {
    /// A design that contains censored records is `indeterminate` for an operator that scores
    /// them as exact observations.
    #[default]
    Reject,
    /// Opt in to the operator's stated design approximation: censored records contribute their
    /// observed-record information and the report says so.
    TreatAsObservedDesignApproximation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeWindow {
    pub label: String,
    pub start: f64,
    pub end: f64,
}

impl IdentifiabilityRequest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != IDENTIFIABILITY_REQUEST_SCHEMA {
            return Err(MantraError::Validation(format!(
                "identifiability request schema_version must be {IDENTIFIABILITY_REQUEST_SCHEMA}, got {}",
                self.schema_version
            )));
        }
        for (name, threshold) in [
            ("null", &self.thresholds.null),
            ("weak", &self.thresholds.weak),
        ] {
            for (term, value) in [
                ("absolute", threshold.absolute),
                ("relative", threshold.relative),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(MantraError::Validation(format!(
                        "thresholds.{name}.{term} must be finite and non-negative"
                    )));
                }
            }
        }
        if self.thresholds.weak.absolute < self.thresholds.null.absolute
            || self.thresholds.weak.relative < self.thresholds.null.relative
        {
            return Err(MantraError::Validation(
                "the weak threshold must be at least the null threshold in both terms".into(),
            ));
        }
        if !self.loading_display_threshold.is_finite()
            || !(0.0..1.0).contains(&self.loading_display_threshold)
        {
            return Err(MantraError::Validation(
                "loading_display_threshold must lie in [0, 1)".into(),
            ));
        }
        for window in &self.time_windows {
            if !window.start.is_finite() || !window.end.is_finite() || window.end <= window.start {
                return Err(MantraError::Validation(format!(
                    "time window {} must have finite start < end",
                    window.label
                )));
            }
        }
        if let OperatorSpec::MonteCarloExpectedFim {
            samples,
            interval_half_width_se,
            ..
        } = &self.operator
        {
            if *samples < 2 {
                return Err(MantraError::Validation(
                    "monte_carlo_expected_fim needs at least two samples to have a standard error"
                        .into(),
                ));
            }
            if !interval_half_width_se.is_finite() || *interval_half_width_se < 0.0 {
                return Err(MantraError::Validation(
                    "interval_half_width_se must be finite and non-negative".into(),
                ));
            }
        }
        let mut labels = std::collections::BTreeSet::new();
        for point in &self.evaluation_points {
            if let EvaluationPointSpec::Explicit {
                label, coordinates, ..
            } = point
            {
                if !labels.insert(label.clone()) {
                    return Err(MantraError::Validation(format!(
                        "evaluation point label {label} is repeated"
                    )));
                }
                let mut seen = std::collections::BTreeSet::new();
                for coordinate in coordinates {
                    if !coordinate.value.is_finite() {
                        return Err(MantraError::Validation(format!(
                            "evaluation point {label} coordinate {} is not finite",
                            coordinate.coordinate
                        )));
                    }
                    if !seen.insert(coordinate.coordinate.clone()) {
                        return Err(MantraError::Validation(format!(
                            "evaluation point {label} overrides {} twice",
                            coordinate.coordinate
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}
