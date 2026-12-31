//! The `mantra.identifiability-request/v1alpha1` contract (issue #61): a detachable analysis
//! artifact naming *which information operator* is examined, *at which evaluation points*, and
//! *with which thresholds*. It is separate from the model, the event document and `RuntimePolicy`:
//! no scientific choice here is read from a runtime policy, and nothing is defaulted silently
//! except the documented threshold terms.

use mantra_model::chart_coordinate::{CoordinateTarget, ScaledValue};
use mantra_model::{ApproximationKind, MarginalApproximation};
use mantra_types::{MantraError, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const IDENTIFIABILITY_REQUEST_SCHEMA: &str = "mantra.identifiability-request/v1alpha2";
/// The version whose coordinates were labels. Its requests that name none are read as they are,
/// and one that does is refused with the typed form to write.
pub const IDENTIFIABILITY_REQUEST_SCHEMA_V1ALPHA1: &str = "mantra.identifiability-request/v1alpha1";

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
    /// How null/weak subspaces are compared across evaluation points.
    #[serde(default)]
    pub robustness: RobustnessSpec,
    /// A fixed-effect coordinate counts as deficient when at least this much of its axis lies in
    /// the null or weak subspace (squared membership); a random effect acting on a deficient
    /// fixed effect is flagged as having an unidentified variance.
    #[serde(default = "default_entanglement_threshold")]
    pub deficient_membership_threshold: f64,
    /// Post-fit options; ignored unless `mode` is `post_fit`.
    #[serde(default)]
    pub post_fit: PostFitSpec,
    /// The bounded search for separated, observationally equivalent parameter points. Absent means
    /// the probe is not run, and the report says so: a local rank result alone cannot exclude it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity_probe: Option<AmbiguityProbeSpec>,
    /// The marginal objective of a post-fit assessment of an adaptive Gauss-Hermite fit (issue
    /// #252). Absent is `LaplaceContinuous`. The `adaptive_gauss_hermite_observed_hessian`
    /// operator needs it (and `laplace_observed_hessian` rejects it), and the post-fit directional
    /// probes score this objective, so an assessment of one objective cannot be mistaken for
    /// another's. It is meaningful only in `post_fit` mode.
    #[serde(default, skip_serializing_if = "MarginalApproximation::is_default")]
    pub marginal_approximation: MarginalApproximation,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

fn default_entanglement_threshold() -> f64 {
    0.5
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
    /// Fixed-effect expected information over each subject's event times at the zero random
    /// effect, of a model with a `time_to_event` endpoint
    /// (`EventTimeExpectedInformationAtEtaZero`, issue #57). Whether a record shows its event or
    /// a censoring does not enter it, so an event time's censored record is no approximation.
    EventTimeExpectedInformation,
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
    /// The Laplace expected score information over every free coordinate (issue #216):
    /// `sum_s (1/R) sum_r s s^T`, `s` the exact `laplace_nll` score of each of `virtual_subjects`
    /// virtual subjects simulated per template subject under `seed`, over the fixed effects, the
    /// residual parameters and Omega's log-Cholesky coordinates together. A null that mixes a
    /// variance component with a residual parameter or a fixed effect, which the separate
    /// fixed-effect, Omega and residual blocks cannot show, is seen here before a fit. Scaled to
    /// unit diagonal before it is classified, so its eigenvalues are efficiencies in `[0, n]`
    /// whatever the coordinates' units, and a coordinate with no information at all is a null.
    /// A direction is classified only when its eigenvalue `+/- interval_half_width_se` standard
    /// errors lies on one side of every cutoff. A virtual subject whose conditional Hessian's
    /// smallest prior-whitened eigenvalue is below `conditional_hessian_flag_below` (default `0`:
    /// none) fails, as one whose evaluation failed does, and makes the point indeterminate.
    LaplaceExpectedScoreInformation {
        virtual_subjects: usize,
        seed: u64,
        interval_half_width_se: f64,
        #[serde(default, skip_serializing_if = "is_zero")]
        conditional_hessian_flag_below: f64,
    },
    /// Omega expected information in the log-Cholesky chart, a separately named block.
    OmegaExpectedInformation,
    /// Residual-parameter expected information in the log-positive chart, a separately named block.
    ResidualExpectedInformation,
    /// Post-fit: the exact full Laplace observed Hessian (`PopulationLaplaceNllObservedHessian`)
    /// of the population objective with respect to every free coordinate (fixed effects, residual
    /// and covariance parameters), or its fixed-effect principal block. The block is *not* the
    /// marginal (Schur-complement) information for the fixed effects: it treats the other
    /// coordinates as known, and the report says so.
    LaplaceObservedHessian { block: HessianBlock },
    /// Post-fit: the exact observed Hessian of the `AdaptiveGaussHermiteContinuous` objective the
    /// request's `marginal_approximation` declares (`PopulationAgqNllObservedHessian`), with the
    /// same block choices and the same caveat as `laplace_observed_hessian`.
    AdaptiveGaussHermiteObservedHessian { block: HessianBlock },
    /// Post-fit: the conditional Gauss-Newton matrix at the per-subject conditional modes.
    ConditionalGaussNewton,
    /// Post-fit: the subject score outer product (`SubjectScoreOuterProduct`).
    ScoreOuterProduct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HessianBlock {
    /// Every free coordinate of the objective, each named by its own chart.
    FullTheta,
    /// The principal submatrix on the fixed-effect coordinates.
    FixedEffectBlock,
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
    /// The anchor with the listed parameters replaced. Every override names an estimated fixed
    /// effect by its id and states the scale of its value; nothing else is changed.
    Explicit {
        label: String,
        coordinates: Vec<CoordinateValue>,
    },
    /// A scrambled-Sobol' ensemble inside a chart box around the anchor (seeded, reproducible and
    /// independent of the thread count). Does not add the anchor itself.
    SobolEnsemble(EnsembleSpec),
}

/// A seeded ensemble of evaluation points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EnsembleSpec {
    /// Points beyond the anchor.
    pub count: usize,
    pub seed: u64,
    /// Half-width of the box around the anchor, in chart coordinates (a log-chart radius of `r`
    /// is a multiplicative factor of `e^r`). The chart is the model's own declared domain chart,
    /// so every ensemble point is inside the declared parameter domains by construction.
    pub chart_radius: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateValue {
    /// The estimated parameter.
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    /// Its value, on the scale it states.
    pub value: ScaledValue,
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

/// Post-fit analysis options (issue #61, stage 3). The thresholds are declared choices, never
/// scientific constants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PostFitSpec {
    /// A fixed-effect coordinate counts as having run to a boundary when its natural-scale value
    /// moved by at least this factor (either direction) from the package's starting value on a
    /// log-like chart, or sits within `bounded_margin` of a finite bound of a bounded domain.
    pub boundary_ratio_factor: f64,
    /// Fraction of a bounded interval's width counted as "at the bound".
    pub bounded_margin: f64,
    /// A boundary run is flagged only when the displacement's squared fraction inside the
    /// null/weak subspace reaches this value: bound contact alone is not proof.
    pub displacement_alignment_threshold: f64,
    /// Objective along the leading null/weak directions of the fixed-effect block, at the fitted
    /// values of every other parameter. Absent means no directional probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directional_probe: Option<DirectionalProbeSpec>,
}

impl Default for PostFitSpec {
    fn default() -> Self {
        Self {
            boundary_ratio_factor: 100.0,
            bounded_margin: 0.01,
            displacement_alignment_threshold: 0.5,
            directional_probe: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProbeSpec {
    /// How many of the weakest (null first) directions to probe.
    pub directions: usize,
    /// Signed chart steps along each unit direction.
    pub steps: Vec<f64>,
}

/// A subspace is *persistent* when its dimension is the same at every assessed point and every
/// point's subspace lies within `angle_tolerance` radians (largest principal angle) of the
/// anchor's. The tolerance is a declared choice, not a constant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RobustnessSpec {
    pub angle_tolerance: f64,
}

impl Default for RobustnessSpec {
    fn default() -> Self {
        Self {
            angle_tolerance: 0.2,
        }
    }
}

/// Bounded search for `phi' != phi_0` whose observable predictions at the supplied design are
/// within `discrepancy_tolerance` residual standard deviations (RMS, at the reference prediction)
/// of the reference's.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmbiguityProbeSpec {
    /// Sobol' starts inside the box `anchor +/- chart_radius` that are not within
    /// `min_separation` of the anchor.
    pub starts: usize,
    pub seed: u64,
    pub chart_radius: f64,
    /// Largest accepted RMS standardized prediction discrepancy for an alternative.
    pub discrepancy_tolerance: f64,
    /// Smallest max-norm chart distance from the anchor for a point to count as separated.
    pub min_separation: f64,
    /// Candidates closer than this (max-norm, chart) are one cluster.
    pub cluster_radius: f64,
    /// A segment from the anchor to a candidate whose discrepancy never exceeds this ratio times
    /// `discrepancy_tolerance` is connected (a continuous null valley, not a discrete alternative).
    pub barrier_ratio: f64,
    #[serde(default = "default_probe_iterations")]
    pub max_iterations: usize,
    /// Dense verification points per subject between the first and last observation.
    #[serde(default = "default_verification_points")]
    pub verification_points: usize,
    /// The inner minimizer each start runs. `bfgs` (the default) is the quasi-Newton minimizer of
    /// `D^2`; `levenberg_marquardt` is damped Gauss-Newton on the standardized residual vector,
    /// the natural solver for a sum of squared discrepancies. Neither is a guarantee of reaching
    /// every alternative: the report counts what each start did.
    #[serde(default)]
    pub inner_solver: ProbeSolver,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProbeSolver {
    #[default]
    Bfgs,
    LevenbergMarquardt,
}

fn default_probe_iterations() -> usize {
    200
}

fn default_verification_points() -> usize {
    40
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimeWindow {
    pub label: String,
    pub start: f64,
    pub end: f64,
}

impl IdentifiabilityRequest {
    /// The operator and the declared objective must name the same surface (issue #252): an error
    /// naming both, never a relabelled operator.
    fn validate_objective_pairing(&self) -> Result<()> {
        let kind = self.marginal_approximation.kind();
        let declared = match kind {
            ApproximationKind::AdaptiveGaussHermite(_) | ApproximationKind::Laplace => {
                kind.declared_objective_name()
            }
            ApproximationKind::ExpectedCurvature => {
                return Err(MantraError::Validation(
                    "identifiability does not read LaplaceExpectedCurvatureContinuous: its \
                     operators are validated for the Laplace and adaptive Gauss-Hermite \
                     objectives only (issue #222)"
                        .into(),
                ));
            }
        };
        let nodes = kind.adaptive_grid();
        match (&self.operator, nodes) {
            (OperatorSpec::AdaptiveGaussHermiteObservedHessian { .. }, None) => {
                return Err(MantraError::Validation(format!(
                    "the adaptive_gauss_hermite_observed_hessian operator needs \
                     marginal_approximation = adaptive_gauss_hermite_continuous with more than \
                     one node per dimension (the request declares {declared}; one node resolves \
                     to LaplaceContinuous)"
                )))
            }
            (OperatorSpec::LaplaceObservedHessian { .. }, Some(_)) => {
                return Err(MantraError::Validation(format!(
                    "the laplace_observed_hessian operator is the Laplace Hessian, but the \
                     request's marginal_approximation is {declared}: use \
                     adaptive_gauss_hermite_observed_hessian"
                )))
            }
            (OperatorSpec::ScoreOuterProduct, Some(_)) => {
                return Err(MantraError::Validation(format!(
                    "the score_outer_product operator sums the subjects' LaplaceContinuous scores; \
                     it has no adaptive Gauss-Hermite counterpart, and the request's \
                     marginal_approximation is {declared}"
                )))
            }
            _ => {}
        }
        if nodes.is_some() && self.mode != AssessmentMode::PostFit {
            return Err(MantraError::Validation(format!(
                "marginal_approximation {declared} is the objective of a fitted point: it belongs \
                 to mode post_fit (a pre-fit design assessment evaluates no marginal objective)"
            )));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if ![
            IDENTIFIABILITY_REQUEST_SCHEMA,
            IDENTIFIABILITY_REQUEST_SCHEMA_V1ALPHA1,
        ]
        .contains(&self.schema_version.as_str())
        {
            return Err(MantraError::Validation(format!(
                "identifiability request schema_version must be {IDENTIFIABILITY_REQUEST_SCHEMA}, got {}",
                self.schema_version
            )));
        }
        self.validate_objective_pairing()?;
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
        if let OperatorSpec::LaplaceExpectedScoreInformation {
            virtual_subjects,
            interval_half_width_se,
            conditional_hessian_flag_below,
            ..
        } = &self.operator
        {
            if *virtual_subjects < 2 {
                return Err(MantraError::Validation(
                    "laplace_expected_score_information needs at least two virtual subjects per \
                     template subject to have a standard error"
                        .into(),
                ));
            }
            if !interval_half_width_se.is_finite() || *interval_half_width_se < 0.0 {
                return Err(MantraError::Validation(
                    "interval_half_width_se must be finite and non-negative".into(),
                ));
            }
            if !conditional_hessian_flag_below.is_finite() || *conditional_hessian_flag_below < 0.0
            {
                return Err(MantraError::Validation(
                    "conditional_hessian_flag_below must be finite and non-negative".into(),
                ));
            }
        }
        if !self.robustness.angle_tolerance.is_finite()
            || !(0.0..=std::f64::consts::FRAC_PI_2).contains(&self.robustness.angle_tolerance)
        {
            return Err(MantraError::Validation(
                "robustness.angle_tolerance must lie in [0, pi/2]".into(),
            ));
        }
        if let Some(probe) = &self.ambiguity_probe {
            probe.validate()?;
        }
        if !self.deficient_membership_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.deficient_membership_threshold)
        {
            return Err(MantraError::Validation(
                "deficient_membership_threshold must lie in [0, 1]".into(),
            ));
        }
        let post = &self.post_fit;
        if !post.boundary_ratio_factor.is_finite() || post.boundary_ratio_factor <= 1.0 {
            return Err(MantraError::Validation(
                "post_fit.boundary_ratio_factor must be finite and greater than 1".into(),
            ));
        }
        for (name, value) in [
            ("bounded_margin", post.bounded_margin),
            (
                "displacement_alignment_threshold",
                post.displacement_alignment_threshold,
            ),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(MantraError::Validation(format!(
                    "post_fit.{name} must lie in [0, 1]"
                )));
            }
        }
        if let Some(probe) = &post.directional_probe {
            if probe.directions == 0
                || probe.steps.is_empty()
                || probe.steps.iter().any(|s| !s.is_finite() || *s == 0.0)
            {
                return Err(MantraError::Validation(
                    "post_fit.directional_probe needs directions >= 1 and finite non-zero steps"
                        .into(),
                ));
            }
        }
        let mut labels = std::collections::BTreeSet::new();
        for point in &self.evaluation_points {
            if let EvaluationPointSpec::SobolEnsemble(ensemble) = point {
                if ensemble.count == 0
                    || !ensemble.chart_radius.is_finite()
                    || ensemble.chart_radius <= 0.0
                {
                    return Err(MantraError::Validation(
                        "an ensemble needs count >= 1 and a positive finite chart_radius".into(),
                    ));
                }
            }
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
                    if !coordinate.value.number().is_finite() {
                        return Err(MantraError::Validation(format!(
                            "evaluation point {label}: the value of {} is not finite",
                            coordinate.target
                        )));
                    }
                    if !seen.insert(&coordinate.target) {
                        return Err(MantraError::Validation(format!(
                            "evaluation point {label} overrides {} twice",
                            coordinate.target
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl AmbiguityProbeSpec {
    fn validate(&self) -> Result<()> {
        let positive = [
            ("chart_radius", self.chart_radius),
            ("discrepancy_tolerance", self.discrepancy_tolerance),
            ("min_separation", self.min_separation),
            ("cluster_radius", self.cluster_radius),
            ("barrier_ratio", self.barrier_ratio),
        ];
        for (name, value) in positive {
            if !value.is_finite() || value <= 0.0 {
                return Err(MantraError::Validation(format!(
                    "ambiguity_probe.{name} must be finite and positive"
                )));
            }
        }
        if self.min_separation >= self.chart_radius {
            return Err(MantraError::Validation(
                "ambiguity_probe.min_separation must be smaller than chart_radius".into(),
            ));
        }
        if self.starts == 0 || self.max_iterations == 0 || self.verification_points == 0 {
            return Err(MantraError::Validation(
                "ambiguity_probe needs starts, max_iterations and verification_points >= 1".into(),
            ));
        }
        Ok(())
    }
}
