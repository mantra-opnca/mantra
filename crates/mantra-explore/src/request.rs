//! The `mantra.surface-exploration-request/v1alpha2` contract (issue #65): a detachable analysis
//! artifact naming *which surface* is scanned, over *which coordinates*, with *which treatment of
//! every other coordinate*. It changes neither the model hash nor the fitted-data objective.

pub use mantra_model::chart_coordinate::{
    ChartCoordinate, CoordinateRange, CoordinateTarget, ScaledValue, ScaledValues,
};
use mantra_model::{ApproximationKind, MarginalApproximation};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SURFACE_EXPLORATION_REQUEST_SCHEMA: &str = "mantra.surface-exploration-request/v1alpha2";
/// The version that named coordinates by label: read, and its labels refused where they are
/// resolved, with the typed form to write.
pub const SURFACE_EXPLORATION_REQUEST_SCHEMA_V1ALPHA1: &str =
    "mantra.surface-exploration-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExplorationRequest {
    pub schema_version: String,
    /// Where the reference point comes from. The CLI binds `fit_report` to `--fit-report`.
    pub anchor: AnchorSpec,
    /// One axis (slice/profile) or two (grid/surface); stage 1 supports one or two.
    pub axes: Vec<AxisSpec>,
    pub nuisance_treatment: NuisanceTreatment,
    /// Each evaluand is a distinct, named surface; never collapsed to a generic `value`.
    pub evaluands: Vec<EvaluandSpec>,
    pub design: DesignSpec,
    #[serde(default)]
    pub summaries: Vec<SummarySpec>,
    /// The marginal objective the negative-log-likelihood evaluand scores (issue #252). Absent is
    /// `LaplaceContinuous`. An adaptive Gauss-Hermite request pairs with the
    /// `adaptive_gauss_hermite_observed_nll` evaluand and the
    /// `observed_adaptive_gauss_hermite_hessian` metric, never the Laplace-named ones, and the
    /// choice is part of the request (so of its hash): an exploration of one objective cannot be
    /// mistaken for another's.
    #[serde(default, skip_serializing_if = "MarginalApproximation::is_default")]
    pub marginal_approximation: MarginalApproximation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AnchorSpec {
    /// The parameter values the model package itself declares.
    Model,
    /// The fitted point of a `mantra fit` result (`FitResult.model`), supplied out of band.
    FitReport,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AxisSpec {
    /// The declared parameter or random effect the scanned coordinate moves.
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    /// The scanned box, on the scale it states, both sides given. Required by every design except `fisher_radial`, whose extent is a set of
    /// Fisher-norm radii rather than a box (and which rejects a range).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<CoordinateRange>,
}

/// A tensor grid's frame coordinate (issue #361): a model chart coordinate that is not an axis,
/// held at each declared value in turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameSpec {
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    /// Distinct finite values on one stated scale, in the order the frames are drawn.
    pub values: ScaledValues,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NuisanceTreatment {
    /// Every unscanned coordinate stays at the anchor.
    HeldAtAnchor,
    /// Scanned coordinates are fixed; the rest are re-optimized against the same objective,
    /// with conditional modes re-solved for every candidate.
    Profiled {
        #[serde(default)]
        profile: ProfilePolicy,
    },
    /// Scanned coordinates vary; every other chart coordinate is held at a caller-stated point
    /// instead of the anchor (e.g. a previous profile's optimum). Every non-scanned coordinate
    /// must be listed exactly once: nothing is filled in from the anchor silently.
    MaterializedPoint { values: Vec<NuisanceValue> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NuisanceValue {
    /// A coordinate of the model that is not a scanned axis.
    #[serde(alias = "coordinate")]
    pub target: CoordinateTarget,
    /// Its value, on the scale it states.
    pub value: ScaledValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfilePolicy {
    /// Warm-start a point from its grid neighbor's optimum (performance only; final values must
    /// be order-invariant within `gradient_tolerance`). `false` restarts every point at the anchor.
    #[serde(default = "default_true")]
    pub warm_start: bool,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Max-norm of the nuisance chart gradient accepted as converged.
    #[serde(default = "default_gradient_tolerance")]
    pub gradient_tolerance: f64,
    #[serde(default = "default_fd_step")]
    pub finite_difference_step: f64,
    /// Opt-in box bounds on nuisance chart coordinates. Empty by default: nothing is bounded
    /// silently. A profile optimum that sits on a bound is `profile_at_bound`, never converged
    /// (#247), because the bound, not the data, then decides the value.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bounds: Vec<ChartBound>,
    /// Opt-in extra starts, each run to its own optimum in addition to the primary start (the
    /// neighbor warm start, or the anchor). A start overrides the listed nuisance coordinates on
    /// top of the anchor; unlisted coordinates start at the anchor. Every start's status and
    /// value is kept on the point; the reported optimum is the lowest value among converged
    /// starts, and starts that converge to different values are flagged, never reconciled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_starts: Vec<ProfileStart>,
    /// Absolute difference in objective at which two converged starts count as different optima.
    #[serde(default = "default_start_agreement")]
    pub start_agreement_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileStart {
    pub label: String,
    pub values: Vec<NuisanceValue>,
}

fn default_start_agreement() -> f64 {
    1e-6
}

#[derive(Debug, Clone, PartialEq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChartBound {
    /// A coordinate of the model that is not a scanned axis.
    pub target: CoordinateTarget,
    /// Its sides, on the scale it states; a `null` side is open.
    pub range: CoordinateRange,
}

/// [`ChartBound`] as a document writes it, with the chart sides of the first version.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WrittenBound {
    #[serde(alias = "coordinate")]
    target: CoordinateTarget,
    #[serde(default)]
    range: Option<CoordinateRange>,
    #[serde(default)]
    min: Option<f64>,
    #[serde(default)]
    max: Option<f64>,
}

impl<'de> Deserialize<'de> for ChartBound {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let written = WrittenBound::deserialize(deserializer)?;
        Ok(Self {
            target: written.target,
            range: written
                .range
                .unwrap_or(CoordinateRange::Chart([written.min, written.max])),
        })
    }
}

fn default_true() -> bool {
    true
}
fn default_max_iterations() -> usize {
    200
}
fn default_gradient_tolerance() -> f64 {
    1e-5
}
fn default_fd_step() -> f64 {
    1e-5
}

impl Default for ProfilePolicy {
    fn default() -> Self {
        Self {
            warm_start: true,
            max_iterations: default_max_iterations(),
            gradient_tolerance: default_gradient_tolerance(),
            finite_difference_step: default_fd_step(),
            bounds: Vec::new(),
            extra_starts: Vec::new(),
            start_agreement_tolerance: default_start_agreement(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluandSpec {
    pub id: String,
    pub kind: EvaluandKind,
    /// `metric_log_determinant` / `metric_min_eigenvalue` only: which declared full-dimension
    /// metric (in the model's chart coordinates) the functional is taken of. Required for those
    /// kinds, rejected for the others: a functional of "the" information is never defaulted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<RadialMetric>,
    /// `derived_metric` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derived_metric: Option<DerivedMetricEvaluand>,
    /// `supplied_objective` only: the caller's objective, by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supplied: Option<SuppliedObjective>,
}

/// A caller's own objective (issue #329), named as the caller reports it, and whether a drop in
/// it is a drop in a negative log likelihood. Only then is a Wilks set read from its profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SuppliedObjective {
    pub name: String,
    pub likelihood_scale: bool,
}

impl EvaluandSpec {
    /// The observed-data `LaplaceContinuous` negative log likelihood evaluand.
    pub fn laplace_nll(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: EvaluandKind::LaplaceContinuousObservedNll,
            metric: None,
            derived_metric: None,
            supplied: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvaluandKind {
    /// Observed-data `LaplaceContinuous` population negative log likelihood, conditional modes
    /// re-solved per point under the runtime policy.
    LaplaceContinuousObservedNll,
    /// Observed-data `AdaptiveGaussHermiteContinuous` population negative log likelihood
    /// (`marginal_approximation` names the node count), conditional modes re-solved per point.
    AdaptiveGaussHermiteObservedNll,
    /// `log det` of the declared metric matrix at the point (a D-optimality functional). Not
    /// invariant to reparameterization: the model's chart is stated in the report. A metric that
    /// is not positive definite at a point is an `evaluation_failed` row, not a clamped value.
    MetricLogDeterminant,
    /// Smallest eigenvalue of the declared metric matrix at the point (an E-optimality
    /// functional); negative values are legitimate and mean the metric is indefinite there.
    MetricMinEigenvalue,
    /// A #64 derived metric of one subject under the typical (eta = 0, no noise) realisation of
    /// the candidate chart point.
    DerivedMetric,
    /// A caller's own objective, named in `supplied` (issue #329): scored by the closure the
    /// caller's [`crate::SurfaceContext`] holds, so it runs only through
    /// [`crate::explore_surface`]; `mantra explore` builds no surface for it and refuses it.
    /// Profiling minimizes it; a Wilks set is read from it only on a likelihood scale. It has no
    /// gradient or metric here, so the summaries and designs that read one refuse it.
    SuppliedObjective,
    /// A caller's own scalar quantity, named in `supplied` (issue #329: a QSP protocol output),
    /// scored by the closure the caller's [`crate::SurfaceContext`] holds, through
    /// [`crate::explore_surface`] only. It is not an objective: never minimized, so never
    /// profiled, and on no likelihood scale (`likelihood_scale` is false). It has no gradient or
    /// metric here.
    SuppliedQuantity,
}

impl EvaluandKind {
    pub fn is_nll(self) -> bool {
        matches!(
            self,
            Self::LaplaceContinuousObservedNll | Self::AdaptiveGaussHermiteObservedNll
        )
    }

    /// An objective a profile minimizes: a negative log likelihood, or a supplied objective.
    pub fn is_minimized(self) -> bool {
        self.is_nll() || self == Self::SuppliedObjective
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DerivedMetricEvaluand {
    /// A #64 request. Only `population: typical` is accepted: one deterministic realisation per
    /// subject, so the surface is a function of the parameters and nothing random.
    pub request: mantra_engine::derived_metrics::DerivedMetricRequest,
    /// Id of one of the request's metrics.
    pub metric: String,
    /// The subject whose realisation is read (its dosing schedule and covariates matter).
    pub subject: String,
    #[serde(default)]
    pub quantity: DerivedQuantity,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DerivedQuantity {
    /// The metric's `value` (e.g. an AUC, a Cmax).
    #[default]
    Value,
    /// The metric's `time` (e.g. a Tmax, a first crossing).
    Time,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DesignSpec {
    /// Endpoint-inclusive tensor grid in chart coordinates.
    TensorGrid {
        points_per_axis: usize,
        #[serde(default = "default_max_candidates")]
        max_candidates: usize,
        /// The grid repeated over one more coordinate held at each of declared values (issue
        /// #361): a frame axis, slowest in the point order, never a scanned axis of the surface.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        frame: Option<FrameSpec>,
    },
    /// Owen-scrambled Sobol' points over the axes' chart box: `2^log2_points` points per
    /// replicate (a power of two, so the net property holds), `replicates` independent scrambles
    /// keyed by `seed`. Nothing is skipped or thinned.
    ScrambledSobol {
        log2_points: u32,
        #[serde(default = "default_replicates")]
        replicates: usize,
        seed: u64,
        #[serde(default = "default_max_candidates")]
        max_candidates: usize,
    },
    /// Saltelli pick-freeze design for Sobol' variance-based indices: per replicate, an `A` and a
    /// `B` matrix of `2^log2_points` independent-scramble Sobol' points and one `AB_i` matrix per
    /// axis (`A` with column `i` taken from `B`), `2^log2_points * (axes + 2)` points in all.
    /// The axes are independent and uniform on their chart box; correlated or non-uniform
    /// input measures are not representable here and are therefore never silently assumed.
    SaltelliSobol {
        log2_points: u32,
        #[serde(default = "default_replicates")]
        replicates: usize,
        seed: u64,
        #[serde(default = "default_max_candidates")]
        max_candidates: usize,
    },
    /// Morris elementary effects (Morris 1991; Campolongo et al. 2007 and 2011): `trajectories`
    /// one-at-a-time paths over the axes' chart box taken as the unit box, each moving every
    /// factor (an axis, or a declared group of axes) once. The measure is independent and uniform
    /// on the box: a correlated or weighted input measure is not representable here and is never
    /// assumed. `trajectories * (factors + 1)` points.
    Morris {
        scheme: MorrisScheme,
        trajectories: usize,
        seed: u64,
        /// Groups of axes moved together (Campolongo et al. 2007), a partition of the axes; absent,
        /// each axis is its own factor. A group's effect has a size and no sign: it reports
        /// `mu_star` only. The trajectory scheme only.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        groups: Vec<MorrisGroup>,
        #[serde(default = "default_max_candidates")]
        max_candidates: usize,
    },
    /// Fisher-radial audit: rays from the anchor, in directions of unit Fisher norm, sampled at
    /// each radius `r` (a Fisher-norm distance) in both senses. The quantity read from the
    /// surface is `q(r, v) = 2 (f(x(r)) - f(x0)) / r^2`, which is 1 where the metric is the
    /// surface's own curvature. The axes name the coordinate subspace (no ranges); the metric is
    /// the declared expected-block-product metric of the model at the anchor, restricted to the
    /// axes (`held_at_anchor`: its sub-block; `profiled`: its Schur complement).
    FisherRadial {
        /// Strictly increasing positive Fisher-norm radii.
        radii: Vec<f64>,
        directions: RadialDirections,
        curve: RadialCurve,
        /// Which declared metric the radii are measured in. Defaults to the optimizer metric.
        #[serde(default)]
        metric: RadialMetric,
    },
}

/// How a Morris design steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MorrisScheme {
    /// Morris's trajectory on a `levels`-level grid of the unit box: each step moves one factor
    /// by `jump / (levels - 1)` from the point before it (`levels / 2` for an even `levels` is
    /// Morris's own choice; nothing is defaulted).
    Trajectory { levels: usize, jump: usize },
    /// Radial: a base point and an auxiliary point, the halves of one scrambled Sobol' point;
    /// each step moves one axis from the base to the auxiliary value, and its effect is read
    /// against the base.
    Radial,
}

/// A declared group of axes a Morris trajectory moves together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MorrisGroup {
    pub id: String,
    /// The axes in it, each by its axis's `target`.
    pub axes: Vec<CoordinateTarget>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RadialMetric {
    /// `ExpectedBlockProduct`: the eta=0 expected fixed-effect information times the observed
    /// Laplace random-effect block (the metric the fitters precondition with).
    #[default]
    ExpectedBlockProduct,
    /// The exact observed Hessian of the `LaplaceContinuous` objective (implicit function
    /// theorem). It is the surface's own curvature, so `q -> 1` as `r -> 0` at a stationary
    /// anchor: an independent check of the audit itself on a real model.
    ObservedLaplaceHessian,
    /// The exact observed Hessian of the `AdaptiveGaussHermiteContinuous` objective the request
    /// declares: the curvature of the same finite-`n` surface the evaluand scores.
    ObservedAdaptiveGaussHermiteHessian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RadialDirections {
    /// One ray pair per axis: `+-e_i / sqrt(G_ii)`.
    CoordinateAxes,
    /// One ray pair per eigenvector `u_k` of the restricted metric: `+-u_k / sqrt(lambda_k)`.
    MetricEigenvectors,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RadialCurve {
    /// Straight line in the model's chart coordinates (the chart retraction).
    ChartRay,
    /// Straight in natural scale for `log_positive` axes (`theta(r) = theta0 (1 + r v_nat)`),
    /// chart-straight for the rest: the reparameterization ablation. A ray that leaves the
    /// positive domain is a typed failure at that radius -- a boundary found by the curve.
    NaturalRay,
    /// Geodesic of the varying metric, integrated by RK4 with Christoffel symbols from central
    /// differences of the metric. Needs `held_at_anchor`; the radius is the arc length.
    Geodesic {
        steps_per_interval: usize,
        metric_step: f64,
    },
}

fn default_replicates() -> usize {
    1
}

fn default_max_candidates() -> usize {
    10_000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SummarySpec {
    /// Likelihood-ratio confidence set from a profile, calibrated by a named chi-square (Wilks)
    /// approximation with `df = number of axes`. Crossings are read along a tensor grid; a Sobol' design reports set membership only.
    ProfileConfidenceSet { evaluand: String, level: f64 },
    /// First-order and total Sobol' indices (Saltelli 2010 first order, Jansen total) of the
    /// evaluand over the independent uniform chart box, plus indices of the failure indicator.
    /// Requires a `saltelli_sobol` design.
    SobolIndices {
        evaluand: String,
        /// Opt-in percentile bootstrap of the indices (rows resampled within each replicate).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bootstrap: Option<BootstrapSpec>,
    },
    /// Gradient-activity matrix `C = E[grad f grad f^T]` over the axes, its eigenpairs and the
    /// DGSM upper bounds on the total indices. Gradients are the exact implicit-adjoint chart
    /// gradient of the observed `LaplaceContinuous` objective. Requires a `scrambled_sobol`
    /// design and `held_at_anchor` nuisance treatment.
    GradientActivity { evaluand: String },
    /// Reads `q(r, v)`, its even/odd parts, the +- asymmetry and the first failing radius off a
    /// `fisher_radial` design.
    FisherRadialAudit { evaluand: String },
    /// Plotting-ready binned projections of the evaluated points onto each axis and each axis pair:
    /// per-cell point, failure and evaluated counts with the minimum and mean objective. Any
    /// box design (grid, Sobol', Saltelli); a radial design has no box.
    Projections { evaluand: String, bins: usize },
    /// Keeps the exact chart gradient of the objective at every point of a tensor grid (issue
    /// #363), restricted to the scanned axes, for drawing over the grid's own surface: the same
    /// gradient `gradient_activity` reads, with no statistic formed from it. Requires a
    /// `tensor_grid` design; the one summary a frame axis takes. A point whose gradient fails
    /// keeps its row and its reason.
    GridDifferential { evaluand: String },
    /// Morris elementary effects of the evaluand per factor: `mu`, `mu_star` (the mean absolute
    /// effect) and `sigma`, in units of each axis's chart range, over the effects whose points
    /// evaluated, failures counted. Requires a `morris` design.
    MorrisElementaryEffects {
        evaluand: String,
        /// Opt-in percentile bootstrap over the trajectories.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bootstrap: Option<BootstrapSpec>,
    },
}

impl SummarySpec {
    pub fn evaluand(&self) -> &str {
        match self {
            Self::ProfileConfidenceSet { evaluand, .. }
            | Self::SobolIndices { evaluand, .. }
            | Self::GradientActivity { evaluand }
            | Self::FisherRadialAudit { evaluand }
            | Self::Projections { evaluand, .. }
            | Self::GridDifferential { evaluand }
            | Self::MorrisElementaryEffects { evaluand, .. } => evaluand,
        }
    }
}

/// Surface exploration scores the Laplace and adaptive Gauss-Hermite objectives only.
pub(crate) const EXPECTED_CURVATURE_REFUSAL: &str =
    "surface exploration does not score LaplaceExpectedCurvatureContinuous: its evaluands and \
     metrics are validated for the Laplace and adaptive Gauss-Hermite objectives only (issue #222)";

impl ExplorationRequest {
    /// The Laplace-named and adaptive-named evaluands and metrics each belong to exactly one
    /// declared objective; a mismatch is an error naming both, never a relabelled surface (issue
    /// #252). The expected-block-product metric and derived metrics do not read the marginal
    /// objective and pair with either.
    fn validate_objective_pairing(&self, evaluand: &EvaluandSpec) -> Result<(), String> {
        let approximation = self.marginal_approximation.resolve();
        let nodes = match approximation.kind() {
            ApproximationKind::Laplace => None,
            ApproximationKind::AdaptiveGaussHermite(spec) => Some(spec),
            ApproximationKind::ExpectedCurvature => {
                return Err(EXPECTED_CURVATURE_REFUSAL.into());
            }
        };
        let declared = approximation.kind().declared_objective_name();
        let design_metric = match &self.design {
            DesignSpec::FisherRadial { metric, .. } => Some(*metric),
            _ => None,
        };
        for (what, metric) in [
            ("the evaluand's metric", evaluand.metric),
            ("the fisher_radial design's metric", design_metric),
        ] {
            match (metric, nodes) {
                (Some(RadialMetric::ObservedLaplaceHessian), Some(_)) => {
                    return Err(format!(
                        "{what} is observed_laplace_hessian, but the request's \
                         marginal_approximation is {declared}: use \
                         observed_adaptive_gauss_hermite_hessian for the curvature of that surface"
                    ))
                }
                (Some(RadialMetric::ObservedAdaptiveGaussHermiteHessian), None) => {
                    return Err(format!(
                        "{what} is observed_adaptive_gauss_hermite_hessian, which needs \
                         marginal_approximation = adaptive_gauss_hermite_continuous with more \
                         than one node per dimension (the request declares {declared})"
                    ))
                }
                _ => {}
            }
        }
        match (evaluand.kind, nodes) {
            (EvaluandKind::LaplaceContinuousObservedNll, Some(_)) => Err(format!(
                "the laplace_continuous_observed_nll evaluand scores LaplaceContinuous, but the \
                 request's marginal_approximation is {declared}: use \
                 adaptive_gauss_hermite_observed_nll"
            )),
            (EvaluandKind::AdaptiveGaussHermiteObservedNll, None) => Err(format!(
                "the adaptive_gauss_hermite_observed_nll evaluand needs marginal_approximation = \
                 adaptive_gauss_hermite_continuous with more than one node per dimension (the \
                 request declares {declared}; one node resolves to LaplaceContinuous)"
            )),
            _ => Ok(()),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if ![
            SURFACE_EXPLORATION_REQUEST_SCHEMA,
            SURFACE_EXPLORATION_REQUEST_SCHEMA_V1ALPHA1,
        ]
        .contains(&self.schema_version.as_str())
        {
            return Err(format!(
                "unsupported schema_version {:?}; expected {SURFACE_EXPLORATION_REQUEST_SCHEMA}",
                self.schema_version
            ));
        }
        let radial = matches!(self.design, DesignSpec::FisherRadial { .. });
        let sobol = matches!(
            self.design,
            DesignSpec::ScrambledSobol { .. }
                | DesignSpec::SaltelliSobol { .. }
                | DesignSpec::Morris { .. }
        );
        let max_axes = if matches!(
            self.design,
            DesignSpec::SaltelliSobol { .. }
                | DesignSpec::Morris {
                    scheme: MorrisScheme::Radial,
                    ..
                }
        ) {
            // A and B are the two halves of one 2d-dimensional sequence.
            mantra_engine::sobol::MAX_DIMENSIONS / 2
        } else if sobol || radial {
            mantra_engine::sobol::MAX_DIMENSIONS
        } else {
            2
        };
        if self.axes.is_empty() || self.axes.len() > max_axes {
            return Err(format!(
                "this design supports 1..={max_axes} axes, got {}",
                self.axes.len()
            ));
        }
        for (i, a) in self.axes.iter().enumerate() {
            if self.axes[..i].iter().any(|b| b.target == a.target) {
                return Err("axes must name distinct coordinates".into());
            }
        }
        for axis in &self.axes {
            let range = match (&axis.range, radial) {
                (None, true) => continue,
                (Some(_), true) => {
                    return Err(format!(
                        "axis {}: a fisher_radial design takes radii, not an axis range",
                        axis.target
                    ))
                }
                (None, false) => return Err(format!("axis {}: a range is required", axis.target)),
                (Some(r), false) => r,
            };
            let bounded = |side: Option<f64>| side.filter(|side| side.is_finite());
            match range.declared().map(bounded) {
                [Some(min), Some(max)] if min < max => {}
                _ => {
                    return Err(format!(
                        "axis {}: range must be finite with min < max",
                        axis.target
                    ))
                }
            }
        }
        if self.evaluands.len() != 1 {
            return Err(format!(
                "exactly one evaluand per request is supported (got {}); run one request per evaluand",
                self.evaluands.len()
            ));
        }
        let evaluand = &self.evaluands[0];
        match evaluand.kind {
            EvaluandKind::SuppliedQuantity => {
                let Some(supplied) = &evaluand.supplied else {
                    return Err("a supplied_quantity evaluand needs `supplied`, naming it".into());
                };
                if supplied.likelihood_scale {
                    return Err(format!(
                        "the supplied quantity {} is not an objective and is on no likelihood \
                         scale: declare `likelihood_scale: false`",
                        supplied.name
                    ));
                }
                if evaluand.metric.is_some() || evaluand.derived_metric.is_some() {
                    return Err(
                        "a supplied_quantity evaluand takes no `metric` or `derived_metric`".into(),
                    );
                }
            }
            EvaluandKind::SuppliedObjective => {
                if evaluand.supplied.is_none() {
                    return Err("a supplied_objective evaluand needs `supplied`, naming it".into());
                }
                if evaluand.metric.is_some() || evaluand.derived_metric.is_some() {
                    return Err(
                        "a supplied_objective evaluand takes no `metric` or `derived_metric`"
                            .into(),
                    );
                }
            }
            EvaluandKind::LaplaceContinuousObservedNll
            | EvaluandKind::AdaptiveGaussHermiteObservedNll => {
                if evaluand.metric.is_some() || evaluand.derived_metric.is_some() {
                    return Err(
                        "an observed negative log likelihood evaluand takes no `metric` or `derived_metric`"
                            .into(),
                    );
                }
            }
            EvaluandKind::MetricLogDeterminant | EvaluandKind::MetricMinEigenvalue => {
                if evaluand.metric.is_none() || evaluand.derived_metric.is_some() {
                    return Err(
                        "metric_log_determinant/metric_min_eigenvalue need `metric` (and no `derived_metric`)"
                            .into(),
                    );
                }
            }
            EvaluandKind::DerivedMetric => {
                let Some(d) = &evaluand.derived_metric else {
                    return Err("derived_metric evaluand needs `derived_metric`".into());
                };
                if evaluand.metric.is_some() {
                    return Err("derived_metric takes no `metric` (use `derived_metric`)".into());
                }
                if !matches!(
                    d.request.population,
                    mantra_engine::derived_metrics::PopulationSpec::Typical
                ) {
                    return Err(
                        "a derived_metric evaluand needs population = typical: a surface over random draws is not a function of the parameters"
                            .into(),
                    );
                }
                let Some(metric) = d.request.metrics.iter().find(|m| m.id == d.metric) else {
                    return Err(format!(
                        "derived_metric names metric {:?}, which is not in its request",
                        d.metric
                    ));
                };
                if !smooth_scalar(&metric.kind) {
                    return Err(format!(
                        "derived_metric {:?} is not a real-valued metric (an indicator, count, \
                         event time, series or episode list has no surface of values)",
                        d.metric
                    ));
                }
            }
        }
        if !matches!(
            evaluand.kind,
            EvaluandKind::SuppliedObjective | EvaluandKind::SuppliedQuantity
        ) && evaluand.supplied.is_some()
        {
            return Err(
                "`supplied` is for a supplied_objective or supplied_quantity evaluand only".into(),
            );
        }
        self.validate_objective_pairing(evaluand)?;
        if let Some(supplied) = &evaluand.supplied {
            // The caller's objective has no gradient or metric here, and is on a likelihood
            // scale only where the caller says so.
            if matches!(self.design, DesignSpec::FisherRadial { .. }) {
                return Err(format!(
                    "fisher_radial audits a negative log likelihood with its metric; the supplied \
                     objective {} has none here",
                    supplied.name
                ));
            }
            for summary in &self.summaries {
                match summary {
                    SummarySpec::GradientActivity { .. }
                    | SummarySpec::FisherRadialAudit { .. }
                    | SummarySpec::GridDifferential { .. } => {
                        return Err(format!(
                            "gradient_activity, grid_differential and fisher_radial_audit read a \
                             gradient or metric, which the supplied objective {} has none of here",
                            supplied.name
                        ))
                    }
                    SummarySpec::ProfileConfidenceSet { .. } if !supplied.likelihood_scale => {
                        return Err(format!(
                            "a profile_confidence_set calibrates a drop in a negative log \
                             likelihood by Wilks' chi-square, and {} is not on a likelihood scale",
                            supplied.name
                        ))
                    }
                    SummarySpec::ProfileConfidenceSet { .. }
                    | SummarySpec::SobolIndices { .. }
                    | SummarySpec::MorrisElementaryEffects { .. }
                    | SummarySpec::Projections { .. } => {}
                }
            }
        }
        if !evaluand.kind.is_minimized() {
            // Everything below is defined by the negative log likelihood: profiling minimizes it,
            // Wilks sets calibrate its drop, the adjoint gradient and the radial audit are its own.
            if matches!(self.nuisance_treatment, NuisanceTreatment::Profiled { .. }) {
                return Err(
                    "profiled nuisance treatment minimizes the negative log likelihood; use held_at_anchor or materialized_point for this evaluand"
                        .into(),
                );
            }
            if matches!(self.design, DesignSpec::FisherRadial { .. }) {
                return Err("fisher_radial audits the negative log likelihood surface".into());
            }
            for summary in &self.summaries {
                if matches!(
                    summary,
                    SummarySpec::ProfileConfidenceSet { .. }
                        | SummarySpec::GradientActivity { .. }
                        | SummarySpec::FisherRadialAudit { .. }
                        | SummarySpec::GridDifferential { .. }
                ) {
                    return Err(
                        "profile_confidence_set, gradient_activity, grid_differential and fisher_radial_audit are defined for the negative log likelihood evaluand only"
                            .into(),
                    );
                }
            }
        }
        match self.design {
            DesignSpec::TensorGrid {
                points_per_axis,
                max_candidates,
                ref frame,
            } => {
                if points_per_axis < 2 {
                    return Err("points_per_axis must be at least 2".into());
                }
                let frames = frame.as_ref().map_or(1, |f| f.values.numbers().len());
                let total = points_per_axis
                    .checked_pow(self.axes.len() as u32)
                    .and_then(|n| n.checked_mul(frames));
                if total.is_none_or(|n| n > max_candidates) {
                    let by = match frame {
                        Some(_) => format!(" x {frames} frames"),
                        None => String::new(),
                    };
                    return Err(format!(
                        "tensor grid of {points_per_axis}^{} points{by} exceeds max_candidates = {max_candidates}",
                        self.axes.len()
                    ));
                }
                if let Some(frame) = frame {
                    let values = frame.values.numbers();
                    if values.is_empty() {
                        return Err("a frame coordinate declares at least one value".into());
                    }
                    if values.iter().any(|v| !v.is_finite()) {
                        return Err("a frame coordinate's values are finite".into());
                    }
                    let mut seen: Vec<u64> = values.iter().map(|v| v.to_bits()).collect();
                    seen.sort_unstable();
                    seen.dedup();
                    if seen.len() != values.len() {
                        return Err(
                            "a frame coordinate's values are distinct: a frame is never ambiguous"
                                .into(),
                        );
                    }
                    if self.axes.iter().any(|a| a.target == frame.target) {
                        return Err(format!(
                            "the frame coordinate {} is a scanned axis; a frame steps another coordinate",
                            frame.target
                        ));
                    }
                    if self
                        .summaries
                        .iter()
                        .any(|s| !matches!(s, SummarySpec::GridDifferential { .. }))
                    {
                        return Err(
                            "a frame axis repeats the grid for drawing; its summaries are not defined over frames: request none, or grid_differential".into(),
                        );
                    }
                }
            }
            DesignSpec::SaltelliSobol {
                log2_points,
                replicates,
                max_candidates,
                ..
            } => {
                if !(1..=24).contains(&log2_points) || replicates == 0 {
                    return Err(
                        "saltelli_sobol needs 1 <= log2_points <= 24 and replicates >= 1".into(),
                    );
                }
                let total = (1usize << log2_points)
                    .checked_mul(self.axes.len() + 2)
                    .and_then(|n| n.checked_mul(replicates));
                if total.is_none_or(|n| n > max_candidates) {
                    return Err(format!(
                        "2^{log2_points} x ({} + 2) x {replicates} Saltelli points exceed max_candidates = {max_candidates}",
                        self.axes.len()
                    ));
                }
            }
            DesignSpec::FisherRadial {
                ref radii, curve, ..
            } => {
                if radii.is_empty()
                    || radii.iter().any(|r| !(r.is_finite() && *r > 0.0))
                    || radii.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(
                        "fisher_radial radii must be non-empty, positive, finite and strictly increasing"
                            .into(),
                    );
                }
                if matches!(
                    self.nuisance_treatment,
                    NuisanceTreatment::MaterializedPoint { .. }
                ) {
                    return Err(
                        "fisher_radial is anchored at the model/fit point and does not support materialized_point; use held_at_anchor or profiled"
                            .into(),
                    );
                }
                if let RadialCurve::Geodesic {
                    steps_per_interval,
                    metric_step,
                } = curve
                {
                    if steps_per_interval == 0 || !(metric_step.is_finite() && metric_step > 0.0) {
                        return Err(
                            "geodesic needs steps_per_interval >= 1 and a positive metric_step"
                                .into(),
                        );
                    }
                    if !matches!(self.nuisance_treatment, NuisanceTreatment::HeldAtAnchor) {
                        return Err(
                            "a geodesic of the restricted metric needs held_at_anchor: the profiled metric along a path is not computed"
                                .into(),
                        );
                    }
                }
            }
            DesignSpec::Morris {
                scheme,
                trajectories,
                ref groups,
                max_candidates,
                ..
            } => {
                if trajectories < 2 {
                    return Err("a morris design needs at least two trajectories".into());
                }
                if let MorrisScheme::Trajectory { levels, jump } = scheme {
                    if levels < 2 || jump == 0 || jump >= levels {
                        return Err(
                            "a morris trajectory needs levels >= 2 and 1 <= jump <= levels - 1"
                                .into(),
                        );
                    }
                }
                if !groups.is_empty() {
                    if scheme == MorrisScheme::Radial {
                        return Err(
                            "morris groups are defined for the trajectory scheme (Campolongo et \
                             al. 2007); the radial scheme moves one axis at a time"
                                .into(),
                        );
                    }
                    let mut seen: Vec<&CoordinateTarget> = Vec::new();
                    let mut ids: Vec<&str> = Vec::new();
                    for group in groups {
                        if group.axes.is_empty() || ids.contains(&group.id.as_str()) {
                            return Err(format!(
                                "morris group {:?} is empty or its id is used twice",
                                group.id
                            ));
                        }
                        ids.push(&group.id);
                        for axis in &group.axes {
                            if !self.axes.iter().any(|a| &a.target == axis) {
                                return Err(format!(
                                    "morris group {:?} names {axis}, which is not an axis",
                                    group.id
                                ));
                            }
                            if seen.contains(&axis) {
                                return Err(format!("axis {axis} is in two morris groups"));
                            }
                            seen.push(axis);
                        }
                    }
                    if seen.len() != self.axes.len() {
                        return Err(
                            "morris groups are a partition of the axes: every axis is in one"
                                .into(),
                        );
                    }
                }
                let factors = if groups.is_empty() {
                    self.axes.len()
                } else {
                    groups.len()
                };
                if trajectories
                    .checked_mul(factors + 1)
                    .is_none_or(|n| n > max_candidates)
                {
                    return Err(format!(
                        "{trajectories} morris trajectories of {} points exceed max_candidates = \
                         {max_candidates}",
                        factors + 1
                    ));
                }
            }
            DesignSpec::ScrambledSobol {
                log2_points,
                replicates,
                max_candidates,
                ..
            } => {
                if !(1..=24).contains(&log2_points) || replicates == 0 {
                    return Err(
                        "scrambled_sobol needs 1 <= log2_points <= 24 and replicates >= 1".into(),
                    );
                }
                let total = (1usize << log2_points).checked_mul(replicates);
                if total.is_none_or(|n| n > max_candidates) {
                    return Err(format!(
                        "2^{log2_points} x {replicates} Sobol' points exceed max_candidates = {max_candidates}"
                    ));
                }
            }
        }
        for summary in &self.summaries {
            let evaluand = summary.evaluand();
            if !self.evaluands.iter().any(|e| e.id == evaluand) {
                return Err(format!("summary names unknown evaluand {evaluand:?}"));
            }
            match summary {
                SummarySpec::ProfileConfidenceSet { level, .. } => {
                    if !(*level > 0.0 && *level < 1.0) {
                        return Err("confidence level must lie in (0, 1)".into());
                    }
                    if radial {
                        return Err(
                            "profile_confidence_set needs a box design (tensor_grid for crossings, or a Sobol' design for set membership), not fisher_radial"
                                .into(),
                        );
                    }
                    if !matches!(self.nuisance_treatment, NuisanceTreatment::Profiled { .. }) {
                        return Err(
                            "profile_confidence_set requires nuisance_treatment = profiled; a held-at-anchor slice is not a profile"
                                .into(),
                        );
                    }
                }
                SummarySpec::MorrisElementaryEffects { bootstrap, .. } => {
                    if !matches!(self.design, DesignSpec::Morris { .. }) {
                        return Err("morris_elementary_effects requires a morris design".into());
                    }
                    if let Some(b) = bootstrap {
                        if !(100..=100_000).contains(&b.resamples)
                            || !(b.level > 0.0 && b.level < 1.0)
                        {
                            return Err(
                                "bootstrap needs 100 <= resamples <= 100000 and a level in (0, 1)"
                                    .into(),
                            );
                        }
                    }
                }
                SummarySpec::SobolIndices { bootstrap, .. } => {
                    if !matches!(self.design, DesignSpec::SaltelliSobol { .. }) {
                        return Err("sobol_indices requires a saltelli_sobol design".into());
                    }
                    if let Some(b) = bootstrap {
                        if !(100..=100_000).contains(&b.resamples)
                            || !(b.level > 0.0 && b.level < 1.0)
                        {
                            return Err(
                                "bootstrap needs 100 <= resamples <= 100000 and a level in (0, 1)"
                                    .into(),
                            );
                        }
                    }
                }
                SummarySpec::Projections { bins, .. } => {
                    if radial {
                        return Err("projections need a box design, not fisher_radial".into());
                    }
                    if !(1..=200).contains(bins) {
                        return Err("projections need 1 <= bins <= 200".into());
                    }
                }
                SummarySpec::FisherRadialAudit { .. } => {
                    if !radial {
                        return Err("fisher_radial_audit requires a fisher_radial design".into());
                    }
                }
                SummarySpec::GridDifferential { .. } => {
                    if !matches!(self.design, DesignSpec::TensorGrid { .. }) {
                        return Err("grid_differential requires a tensor_grid design".into());
                    }
                }
                SummarySpec::GradientActivity { .. } => {
                    if !matches!(self.design, DesignSpec::ScrambledSobol { .. }) {
                        return Err("gradient_activity requires a scrambled_sobol design".into());
                    }
                    // `profiled` is allowed: at a converged nuisance optimum the envelope theorem
                    // makes the axis components of the full chart gradient the gradient of the
                    // profile; points that did not converge are excluded and counted.
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapSpec {
    pub resamples: usize,
    pub seed: u64,
    #[serde(default = "default_bootstrap_level")]
    pub level: f64,
}

fn default_bootstrap_level() -> f64 {
    0.95
}

/// Whether a derived metric reports one real number (a value or a time) per realisation (issue
/// #255): the only metrics a surface or a parameter sensitivity reads.
pub(crate) fn smooth_scalar(kind: &mantra_engine::derived_metrics::MetricKind) -> bool {
    use mantra_engine::derived_metrics::OutputKind;
    matches!(
        kind.output_kind(),
        OutputKind::Scalar | OutputKind::Time | OutputKind::Fraction
    )
}
