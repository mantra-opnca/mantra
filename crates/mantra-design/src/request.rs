//! The `mantra.decision-request/v1alpha1` request contract (issue #66): decision variables and
//! how they bind into event fields, the criteria a candidate is scored against, and the search
//! strategy. A decision request is a detachable analysis artifact — it never edits the scientific
//! model (its hash is unchanged) and a decision is never a model parameter.
use mantra_types::math;

use mantra_engine::derived_metrics::{
    MetricKind, MetricTarget, NumericsPolicy, PeriodicRegimen, PopulationSpec, TrajectorySpec,
};
use mantra_types::SubjectId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DECISION_REQUEST_SCHEMA: &str = "mantra.decision-request/v1alpha1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    pub schema_version: String,
    pub decisions: Vec<DecisionVariable>,
    pub criteria: Vec<Criterion>,
    /// How the per-subject realisations that criteria reduce are produced (#64's population
    /// layer). One choice for the whole request: every criterion of a candidate reads the same
    /// declared subjects and draws.
    #[serde(default)]
    pub population: PopulationSpec,
    /// Issue #452: a prevalence-weighted virtual population as the population layer, named by the
    /// digests of the cohort ledger and the VPop report (`mantra qsp cohort`, `mantra qsp vpop`).
    /// Each realisation is one virtual patient under one subject of the scenario, and every
    /// criterion is reduced by the VPs' weights. `population` stays `typical`: a VP is a point
    /// over the population parameters, never a random-effect draw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_population: Option<crate::virtual_population::VirtualPopulationSource>,
    #[serde(default)]
    pub numerics: NumericsPolicy,
    #[serde(default)]
    pub parameter_treatment: ParameterTreatment,
    #[serde(default)]
    pub combination: Combination,
    pub strategy: Strategy,
    /// Differentiability policy for `decision_sensitivities` and the gradient optimizer.
    #[serde(default)]
    pub sensitivity: SensitivitySpec,
    /// How the criteria are aggregated over the epistemic worlds of `parameter_treatment`
    /// (parameter draws or structural scenarios). Ignored by `conditional_point_estimate`.
    #[serde(default)]
    pub robustness: RobustnessSpec,
}

/// Aggregation over parameter draws or structural scenarios (issue #66 stage 5). The
/// aleatory population variability (`population`) and the epistemic worlds are separate axes: each
/// world is evaluated over the same declared subjects and keyed variability draws (common random
/// numbers across worlds and across candidates), the criterion is reduced within the world, and the
/// per-world values are aggregated here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RobustnessSpec {
    /// `worst_case_over_draws` only: with a fraction `f` in (0, 1] the aggregate is the mean of the
    /// worst `ceil(f n)` draws (CVaR); absent it is the single worst draw (minimax).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_fraction: Option<f64>,
    /// `scenario_set` only: the declared weight of each supplied scenario model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenarios: Vec<ScenarioWeight>,
    #[serde(default)]
    pub scenario_rule: ScenarioRule,
    /// After the main strategy, re-run it separately in every world and report the distribution of
    /// the selected decisions, their regret and constraint failures (draw-and-reoptimize).
    #[serde(default)]
    pub reoptimize_per_world: bool,
    /// Also report the implicit-function (delta) covariance of the fitted-point optimum under the
    /// parameter draws' covariance, when the optimum is an isolated interior one (positive-definite
    /// decision Hessian, no active bound or constraint, one converged optimum among the starts).
    /// Otherwise the report carries the reasons it was refused, never a fabricated matrix.
    #[serde(default)]
    pub decision_covariance: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScenarioWeight {
    pub id: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioRule {
    /// The weighted mean of the per-scenario criterion values.
    #[default]
    WeightedMean,
    /// The worst scenario (minimax).
    Minimax,
}

/// How a gradient in the decision coordinates is certified (issue #66 stage 3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SensitivitySpec {
    /// A gradient is valid only in a neighbourhood whose event order is unchanged. Two events
    /// closer than `margin * (1 + |t|)`, at least one of which a decision moves, disable the
    /// gradient of that subject's scenario (a near-collision), instead of reporting a derivative
    /// across a topology change.
    #[serde(default = "default_event_order_margin")]
    pub event_order_margin: f64,
}

impl Default for SensitivitySpec {
    fn default() -> Self {
        Self {
            event_order_margin: default_event_order_margin(),
        }
    }
}

fn default_event_order_margin() -> f64 {
    1e-6
}

/// Which epistemic treatment of the fitted parameters the criteria use. Only the conditional
/// point estimate is implemented; the others are an explicit `Unsupported` rather than a silent
/// fallback (issue #66, stage 5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParameterTreatment {
    #[default]
    ConditionalPointEstimate,
    ExpectedOverParameterDraws,
    WorstCaseOverDraws,
    ScenarioSet,
}

/// One chosen quantity applied to an event scenario. Not a model parameter and not a random
/// effect: it is *chosen*, not inferred.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DecisionVariable {
    pub id: String,
    pub kind: DecisionKind,
    pub selector: DoseSelector,
    pub domain: DecisionDomain,
    pub unit: String,
    /// When present the variable is a deployable `ordered_bands` policy: one value of the domain
    /// per covariate band, instead of one shared value. The band of a subject is the number of
    /// cutpoints that are `<=` its covariate value (band `k` is `[cutpoint[k-1], cutpoint[k])`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<OrderedBands>,
    /// When present the variable is a deployable covariate policy whose two coefficients are the
    /// decision coordinates and whose value at each matched record is a typed function of that
    /// record's subject's declared covariate. Exclusive with `bands`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<DecisionPolicy>,
}

/// A typed covariate policy over two decision coefficients (a safe arithmetic subset, never a
/// callback). The chain rule from coefficients to the resolved event value is explicit:
/// `linear`: `a + b (x - ref)`, gradient `(1, x - ref)`; `power`: `c (x / ref)^e`, gradient
/// `((x/ref)^e, c (x/ref)^e ln(x/ref))`. `x` is the subject's declared, time-invariant covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionPolicy {
    Linear { covariate: String, reference: f64 },
    Power { covariate: String, reference: f64 },
}

impl DecisionPolicy {
    pub fn covariate(&self) -> &str {
        match self {
            Self::Linear { covariate, .. } | Self::Power { covariate, .. } => covariate,
        }
    }

    pub fn coefficient_names(&self) -> [&'static str; 2] {
        match self {
            Self::Linear { .. } => ["intercept", "slope"],
            Self::Power { .. } => ["coefficient", "exponent"],
        }
    }

    /// The policy's value and its gradient in the two coefficients at covariate value `x`.
    pub fn value_and_gradient(&self, coefficients: &[f64], x: f64) -> (f64, [f64; 2]) {
        match self {
            Self::Linear { reference, .. } => {
                let dx = x - reference;
                (coefficients[0] + coefficients[1] * dx, [1.0, dx])
            }
            Self::Power { reference, .. } => {
                let ratio = x / reference;
                let power = math::powf(ratio, coefficients[1]);
                (
                    coefficients[0] * power,
                    [power, coefficients[0] * power * math::ln(ratio)],
                )
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    /// The `amount` of each matched dose record.
    EventAmount,
    /// The `time` of each matched dose record.
    EventTime,
    /// The `lag` of each matched dose record.
    EventLag,
    /// The dosing interval: the k-th matched dose of a subject (in execution order) is placed at
    /// `time_0 + k * interval`, `time_0` being the subject's first matched dose.
    DoseInterval,
    /// The `rate` of each matched dose record. A record carrying amount and duration drops its
    /// amount (`rate x duration` implied); one carrying amount alone keeps it and derives the
    /// duration `amount / rate`.
    InfusionRate,
    /// The `duration` of each matched dose record. The amount is kept and the rate derived
    /// (`amount / duration`); a record carrying only a rate keeps that rate.
    InfusionDuration,
}

/// Stable selection semantics — dose tags, subject ids — never an array position. A selector
/// that matches nothing is an error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DoseSelector {
    /// Every dose record of every subject; must be asked for explicitly.
    AllDoses,
    /// Every dose record carrying `tag = level`.
    DoseTag { tag: String, level: String },
    /// Every dose record of the listed subjects.
    Subjects { subjects: Vec<SubjectId> },
    /// Cycle action `index` of the periodic regimen every metric of the request declares
    /// (`MetricRef::regimen`). A regimen replaces the scenario's dosing and is shared by every
    /// subject, so a decision bound here is one value for the whole population: no `bands`, no
    /// `policy`. The kinds it accepts are the ones that name a field of a cycle action:
    /// `event_amount`, `event_time` (the action's offset in the cycle), `event_lag`,
    /// `infusion_rate` and `infusion_duration`.
    RegimenAction { index: usize },
    /// The period of the regimen every metric of the request declares. Accepts `dose_interval`
    /// only; every cycle's actions move with it.
    RegimenPeriod,
}

impl DoseSelector {
    /// Whether this selector names a regimen field instead of dose records.
    pub fn is_regimen(&self) -> bool {
        matches!(
            self,
            DoseSelector::RegimenAction { .. } | DoseSelector::RegimenPeriod
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionDomain {
    /// An explicit set of admissible values (tablet strengths, intervals, ...). A discrete
    /// choice is never relaxed to a continuous value and rounded.
    Discrete { values: Vec<f64> },
    /// A continuous interval: evaluated by `decision_sensitivities` and searched by `optimize`;
    /// rejected by the exact-enumeration strategies, which need a finite set.
    Continuous {
        lower: f64,
        upper: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial: Option<f64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedBands {
    /// A declared numeric, time-invariant covariate.
    pub covariate: String,
    /// Strictly increasing, finite.
    pub cutpoints: Vec<f64>,
}

impl OrderedBands {
    pub fn band_count(&self) -> usize {
        self.cutpoints.len() + 1
    }

    pub fn band_of(&self, value: f64) -> usize {
        self.cutpoints.iter().filter(|cut| **cut <= value).count()
    }
}

/// Which realisations a criterion reduces over.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Scope {
    #[default]
    All,
    Subjects {
        subjects: Vec<SubjectId>,
    },
    /// The subjects a banded decision assigns to band `index`.
    Band {
        decision: String,
        index: usize,
    },
    /// The subjects with at least one dose record carrying `tag = level`.
    DoseTag {
        tag: String,
        level: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Ranked by the declared combination rule.
    Objective,
    /// Must hold for a candidate to be feasible.
    HardConstraint,
    /// Adds `penalty_weight * violation / scale` to the objective; never silently discarded.
    SoftConstraint,
    /// Evaluated and reported for every candidate — value, denominators — but never ranks,
    /// penalises or excludes one. For marginal rates reported beside a joint attainment, say.
    Report,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Minimize,
    Maximize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Relation {
    #[serde(rename = ">=")]
    GreaterEqual,
    #[serde(rename = "<=")]
    LessEqual,
}

impl Relation {
    pub fn holds(self, value: f64, bound: f64) -> bool {
        match self {
            Self::GreaterEqual => value >= bound,
            Self::LessEqual => value <= bound,
        }
    }

    /// Non-negative violation (0 when satisfied).
    pub fn violation(self, value: f64, bound: f64) -> f64 {
        match self {
            Self::GreaterEqual => (bound - value).max(0.0),
            Self::LessEqual => (value - bound).max(0.0),
        }
    }

    /// Signed margin: positive when satisfied.
    pub fn margin(self, value: f64, bound: f64) -> f64 {
        match self {
            Self::GreaterEqual => value - bound,
            Self::LessEqual => bound - value,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    pub id: String,
    pub role: Role,
    #[serde(default)]
    pub scope: Scope,
    pub statistic: Statistic,
    /// Objectives only. Defaults to `minimize` for `target_loss`; required for the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<Direction>,
    /// Constraints only: the constraint is `statistic <relation> bound`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<Relation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
    /// Weighted combination (objectives) or soft-constraint penalty weight. Recorded either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// Scale that makes heterogeneous criteria commensurable in a weighted combination or a soft
    /// penalty; recorded, never inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// Lexicographic combination: lower numbers rank first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<u32>,
    /// Lexicographic combination: values within this tolerance of the best tie, so the next
    /// priority decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tie_tolerance: Option<f64>,
}

/// A metric definition: the primitive #64 metric plus the endpoint/trajectory it is read from.
/// Each criterion carries its own, so criteria may use different endpoints and windows; criteria
/// sharing an identical trajectory share one #64 evaluation of the same candidate scenario.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MetricRef {
    /// An endpoint, or a composite item score (issue #422): a decision then reduces the score's
    /// realisations, `E[L(T)]` over drawn assessments under `observed_outcome` and never
    /// `L(E[T])`, which a `sampled_prediction` of the expected score is, named as such.
    pub target: MetricTarget,
    pub trajectory: TrajectorySpec,
    /// Issue #255: the derived series the metric's request declares (a change from a baseline, a
    /// running average, ...); a condition metric names one inside its condition.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub series: Vec<mantra_engine::derived_metrics::SeriesSpec>,
    /// Issue #255: the declared series an issue #64 metric reduces instead of the endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_series: Option<String>,
    pub metric: MetricKind,
    /// Repeated-dosing steady-state cycle (#64 stage 3). It *replaces* the scenario's dosing, so a
    /// decision cannot bind to dose records of a scenario that carries none; it binds to the
    /// regimen itself through the `regimen_action` and `regimen_period` selectors, and every
    /// metric of a request with such a decision must declare a regimen (one shared cycle shape).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regimen: Option<PeriodicRegimen>,
}

/// The per-realisation error of a metric against a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// `m - target`.
    Absolute,
    /// `(m - target) / target`.
    Relative,
    /// `ln(m / target)`; needs `m > 0`.
    LogRatio,
}

/// Population reduction of the per-realisation errors. Applied to *each* realisation's error
/// before summarising: `E[loss(metric_i)]`, never `loss(metric(mean curve))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorReduction {
    /// `sqrt(mean(error^2))`.
    Rmse,
    /// `mean(error^2)`.
    MeanSquaredError,
    /// `mean(|error|)`.
    MeanAbsoluteError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Summary {
    Mean,
    Median,
    Minimum,
    Maximum,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Condition {
    pub metric: MetricRef,
    pub relation: Relation,
    pub value: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

/// The scalar a criterion reduces its scope's realisations to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Statistic {
    TargetLoss {
        metric: MetricRef,
        error: ErrorKind,
        target: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        reduction: ErrorReduction,
    },
    MetricSummary {
        metric: MetricRef,
        summary: Summary,
    },
    /// The fraction of scope realisations for which *every* condition holds — evaluated per
    /// realisation before the fraction is taken, so a joint attainment (several conditions) is
    /// not inferable from the marginal rates (one condition each). A failed or non-evaluable
    /// realisation stays in the denominator as not attaining.
    Attainment {
        conditions: Vec<Condition>,
    },
    /// Issue #255: the fraction of scope realisations whose indicator metric (a responder
    /// condition) holds. A failed, non-ok or unknown realisation stays in the denominator as not
    /// holding, as for `attainment`. Piecewise constant in a decision: searched by enumeration or
    /// scan, never optimized; `metric_summary` of a `probability_of_condition` is the smooth
    /// responder probability.
    IndicatorRate {
        metric: MetricRef,
    },
    /// Issue #255: the mean of a count (or an episode list's count) over scope realisations.
    ExpectedCount {
        metric: MetricRef,
    },
    /// Issue #255: the fraction of scope realisations with a count of zero.
    ZeroEventProbability {
        metric: MetricRef,
    },
    /// Issue #255: the type-7 `probability` quantile of a count.
    CountQuantile {
        metric: MetricRef,
        probability: f64,
    },
    /// Issue #255: `P[T <= time]` (time since the metric's origin) of an event-time metric over
    /// scope realisations. A right-censored observation counts as no event by `time` only when
    /// follow-up reached it; one that does not decide it makes the criterion not evaluable, never
    /// dropped.
    EventProbability {
        metric: MetricRef,
        time: f64,
    },
    /// Issue #255: the mean of `min(T, horizon)` of an event-time metric, a non-event
    /// contributing its follow-up: never the mean of event times after dropping non-events.
    RestrictedMeanEventTime {
        metric: MetricRef,
    },
}

impl Statistic {
    /// Every metric the statistic reads.
    pub fn metrics(&self) -> Vec<&MetricRef> {
        match self {
            Self::TargetLoss { metric, .. }
            | Self::MetricSummary { metric, .. }
            | Self::IndicatorRate { metric }
            | Self::ExpectedCount { metric }
            | Self::ZeroEventProbability { metric }
            | Self::CountQuantile { metric, .. }
            | Self::EventProbability { metric, .. }
            | Self::RestrictedMeanEventTime { metric } => vec![metric],
            Self::Attainment { conditions } => conditions.iter().map(|c| &c.metric).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Combination {
    /// Exactly one objective, subject to every hard constraint (soft penalties are added to it).
    #[default]
    ConstrainedObjective,
    /// `sum(weight_i * cost_i / scale_i)` over objectives, plus soft penalties.
    Weighted,
    /// Objectives ranked by `priority`, ties within `tie_tolerance`.
    Lexicographic,
    /// No scalar weight: the non-dominated set over the declared objectives among the feasible
    /// candidates (issue #66 stage 6). Every objective's direction is honoured; soft constraints,
    /// which would need an arbitrary allocation of their penalty, are rejected. Searched by
    /// `enumerate` or `scan`.
    Pareto,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Strategy {
    /// Exact enumeration of every discrete assignment.
    Enumerate {
        /// Guard on the size of the Cartesian product; exceeding it is an error, not a
        /// truncation.
        #[serde(default = "default_max_candidates")]
        max_candidates: usize,
        /// Evaluate every value of one banded decision on every subject once and select each
        /// band's value independently. Valid only for an additive per-subject loss; anything
        /// else is rejected with the reason.
        #[serde(default)]
        separable: bool,
        /// Write the candidates' grid into the report (`DecisionReport::grid`, issue #361): one
        /// axis per decision slot with its values, the candidates in row-major order, the last
        /// axis fastest, so a reader draws a criterion over the decisions without rebuilding the
        /// product. Refused with `separable`, whose candidates are per-band tables.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        declare_grid: bool,
    },
    /// Exact dynamic programming over contiguous covariate bands for one banded decision (not
    /// the published fixed-band method): chooses the cutpoints and the per-band values.
    OrderedBandDp(BandDpSpec),
    /// Geometry-aware Riemannian trust-region optimization of continuous decisions (issue #66
    /// stage 4), in the chart of a product manifold built from the declared domains. Every
    /// decision must be continuous; a certified gradient is required at every iterate.
    Optimize(OptimizeSpec),
    /// A structured tensor-grid scan of the continuous box through the same candidate evaluator
    /// (the comparator an optimizer result is checked against; issue #65's surface is larger).
    Scan(ScanSpec),
    /// A nondominated archive of regimens under a `pareto` combination (issue #350): each discrete
    /// assignment an outer branch, the continuous decisions traversed inside it by declared
    /// constrained solves of the certified gradients. An approximation of the front, never a
    /// certificate; a criterion with no gradient (a quantile, an attained share) is named, never
    /// smoothed.
    ParetoOptimize(ParetoOptimizeSpec),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParetoOptimizeSpec {
    pub algorithm: ParetoAlgorithm,
    /// Start points (decision id -> coordinates); empty starts from each decision's `initial`, or
    /// the midpoint of its domain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<crate::report::Assignment>,
    /// Trust-region iterations of one solve at fixed multipliers.
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_multiplier_updates")]
    pub max_multiplier_updates: usize,
    /// The largest scaled constraint excess, complementarity and stationarity residual of a solve
    /// reported as converged.
    #[serde(default = "default_pareto_tolerance")]
    pub tolerance: f64,
    /// How far inside its bound, as a share of the bound (or of the criterion's `scale`), a hard
    /// constraint is held during a solve, so that a solution satisfies the bound itself exactly.
    #[serde(default = "default_pareto_tolerance")]
    pub constraint_margin: f64,
    /// Guards the number of discrete assignments.
    #[serde(default = "default_max_branches")]
    pub max_branches: usize,
    #[serde(default)]
    pub archive: ArchiveSpec,
    /// Score every archive member again on fresh population draws.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<FreshDrawSpec>,
    /// Choose one member of the archive, reported apart from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<ArchiveSelection>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ParetoAlgorithm {
    /// Minimize one objective under caps on every other, the caps equally spaced from each
    /// objective's best value among the single-objective optima (left out) to its worst.
    EpsilonConstraint {
        primary_objective: String,
        #[serde(default = "default_caps_per_objective")]
        caps_per_objective: usize,
        /// Guards the number of cap combinations of one branch.
        #[serde(default = "default_maximum_subproblems")]
        maximum_subproblems: usize,
        /// Starts tried in each subproblem, the best at its caps of the declared starts and the
        /// single-objective optima.
        #[serde(default = "default_starts_per_subproblem")]
        starts_per_subproblem: usize,
    },
}

/// What counts as dominated and as repeated in an archive.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArchiveSpec {
    /// As a share of each objective's range over the feasible candidates: a member dominates
    /// another when it is worse by no more than this anywhere, better by more than it somewhere,
    /// and better in the sum of the scaled objectives.
    #[serde(default = "default_dominance_tolerance")]
    pub dominance_tolerance: f64,
    /// As a share of each decision's box: candidates this close in every coordinate are one.
    #[serde(default = "default_pareto_tolerance")]
    pub deduplication_tolerance: f64,
}

impl Default for ArchiveSpec {
    fn default() -> Self {
        Self {
            dominance_tolerance: default_dominance_tolerance(),
            deduplication_tolerance: default_pareto_tolerance(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FreshDrawSpec {
    /// One independent population per seed; the search's own seed is refused.
    pub seeds: Vec<u64>,
    /// Variability draws of each; absent takes the search's number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draws: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArchiveSelection {
    /// The lowest weighted sum of the objectives, each scaled over the archive.
    Weights {
        weights: std::collections::BTreeMap<String, f64>,
    },
    /// The best on the primary objective among the members exactly no worse than a declared
    /// reference regimen on every objective.
    NoWorseThanReference {
        reference: crate::report::Assignment,
    },
}

fn default_multiplier_updates() -> usize {
    30
}

fn default_pareto_tolerance() -> f64 {
    1e-6
}

fn default_dominance_tolerance() -> f64 {
    1e-6
}

fn default_caps_per_objective() -> usize {
    8
}

fn default_maximum_subproblems() -> usize {
    256
}

fn default_starts_per_subproblem() -> usize {
    2
}

/// The decision-space metric of the trust region. Named by construction: none of these is "the
/// FIM" — a decision is chosen, not estimated, so there is no likelihood information here.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DesignMetric {
    /// `G = I` in the chart coordinates (log/logit of the natural domain): the explicit comparator.
    EuclideanChart,
    /// `G(z) = E[J_m^T W J_m] + ridge`, `m` the scaled target metrics of the objective and soft
    /// criteria (one row per realisation, expectation over the declared population), `W = 1/scale^2`,
    /// pulled back to the chart.
    TargetJacobianPullback {
        #[serde(default = "default_ridge")]
        ridge: f64,
    },
    /// The positive-semidefinite Gauss-Newton curvature of the declared least-squares target loss,
    /// `sum_i c_i (1/(n F)) sum_r J_e J_e^T`, pulled back to the chart.
    ObjectiveGaussNewton {
        #[serde(default = "default_ridge")]
        ridge: f64,
    },
}

impl Default for DesignMetric {
    fn default() -> Self {
        Self::TargetJacobianPullback {
            ridge: default_ridge(),
        }
    }
}

fn default_ridge() -> f64 {
    1e-8
}

/// The Hessian model of the trust-region subproblem.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HessianModel {
    /// The Gauss-Newton curvature of the objective criteria (a named approximation; a criterion
    /// with no Gauss-Newton form contributes the metric instead).
    #[default]
    GaussNewton,
    /// Central differences of the exact gradient along each coordinate (exact Newton, `2 d` extra
    /// evaluations per iterate).
    FiniteDifferenceOfGradient,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptimizeSpec {
    #[serde(default)]
    pub metric: DesignMetric,
    #[serde(default)]
    pub hessian: HessianModel,
    /// Start points (decision id -> coordinates). Empty starts once from each decision's
    /// `initial`, or the midpoint of its domain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub starts: Vec<crate::report::Assignment>,
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_gradient_tolerance")]
    pub gradient_tolerance: f64,
    /// Also scan the box and report whether the optimum is at least as good as every scan point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_scan: Option<ScanSpec>,
    /// Mixed decisions: the discrete decisions are enumerated as outer branches, the continuous
    /// ones are optimized inside each; this guards the number of branches.
    #[serde(default = "default_max_branches")]
    pub max_branches: usize,
    /// Fit the cutpoints of a banded decision too: every subset of the candidate cutpoints is an
    /// outer branch and the band values are optimized inside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_cutpoints: Option<CutpointSearch>,
}

fn default_max_branches() -> usize {
    1000
}

/// An outer search over the cutpoints of a banded decision whose band values are continuous.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CutpointSearch {
    pub decision: String,
    /// Covariate values a band may start at; empty means every distinct value but the smallest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cutpoint_candidates: Vec<f64>,
    #[serde(default = "default_min_group_size")]
    pub min_group_size: usize,
}

impl Default for OptimizeSpec {
    fn default() -> Self {
        Self {
            metric: DesignMetric::default(),
            hessian: HessianModel::default(),
            starts: Vec::new(),
            max_iterations: default_max_iterations(),
            gradient_tolerance: default_gradient_tolerance(),
            verify_scan: None,
            max_branches: default_max_branches(),
            fit_cutpoints: None,
        }
    }
}

fn default_max_iterations() -> usize {
    100
}

fn default_gradient_tolerance() -> f64 {
    1e-8
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScanSpec {
    /// Tensor grid: nodes per coordinate axis, endpoints included (at least 2). Exactly one of
    /// `points_per_axis` and `scrambled_sobol` is given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points_per_axis: Option<usize>,
    /// Owen-scrambled Sobol' points over the continuous box, from the generator and indexed
    /// point scheduler shared with issue #65's `mantra-explore`: `2^log2_points` points per
    /// discrete assignment, evaluated in parallel and collected by stable index, so the report
    /// does not depend on the thread count. At most 20 continuous coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scrambled_sobol: Option<SobolScanSpec>,
    #[serde(default = "default_max_candidates")]
    pub max_candidates: usize,
    /// Write the grid the candidates span into the report (`DecisionReport::grid`, issue #372):
    /// the discrete decisions' slots, then the continuous ones at their nodes, row-major with the
    /// last axis fastest, so a reader draws a criterion over them without rebuilding the product.
    /// A tensor grid only: refused with `scrambled_sobol`, whose points are not a grid.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub declare_grid: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SobolScanSpec {
    pub log2_points: u32,
    pub seed: u64,
}

fn default_max_candidates() -> usize {
    100_000
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BandDpSpec {
    /// The banded decision whose cutpoints are chosen; its `bands.cutpoints` are ignored except
    /// for the number of bands (`cutpoints.len() + 1`, an upper bound if `allow_fewer_bands`).
    pub decision: String,
    /// Minimum subjects per band.
    #[serde(default = "default_min_group_size")]
    pub min_group_size: usize,
    /// Require non-decreasing values across ascending bands.
    #[serde(default)]
    pub monotone_nondecreasing: bool,
    #[serde(default)]
    pub allow_fewer_bands: bool,
    /// Covariate values a band may start at (a cutpoint is one of them). Empty means every
    /// distinct covariate value except the smallest. A coarse grid keeps the O(K U^2 D) DP small
    /// for large populations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cutpoint_candidates: Vec<f64>,
    /// Applies when the criteria are not an additive per-subject loss (so segment costs would be
    /// invalid): brute-force search over cutpoint subsets x values with the full candidate
    /// evaluator, allowed up to this many candidates. Absent means such a request is rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_max_candidates: Option<usize>,
}

fn default_min_group_size() -> usize {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_power_policy_is_the_coefficient_times_the_ratio_to_the_exponent_with_its_exact_gradient() {
        let policy = DecisionPolicy::Power {
            covariate: "WT".into(),
            reference: 70.0,
        };
        assert_eq!(policy.coefficient_names(), ["coefficient", "exponent"]);
        assert_eq!(policy.covariate(), "WT");
        // 50 * (35 / 70)^0.75 = 50 * 2^-0.75 at a weight of 35 kg.
        let (value, gradient) = policy.value_and_gradient(&[50.0, 0.75], 35.0);
        let power = math::powf(0.5_f64, 0.75);
        assert!((value - 50.0 * power).abs() < 1e-14);
        // d/dc = (x/ref)^e and d/de = c (x/ref)^e ln(x/ref).
        assert!((gradient[0] - power).abs() < 1e-15);
        assert!((gradient[1] - 50.0 * power * math::ln(0.5_f64)).abs() < 1e-13);
        // Against a central difference of the value itself.
        let h = 1e-6;
        let at = |c: f64, e: f64| policy.value_and_gradient(&[c, e], 35.0).0;
        assert!((gradient[0] - (at(50.0 + h, 0.75) - at(50.0 - h, 0.75)) / (2.0 * h)).abs() < 1e-8);
        assert!((gradient[1] - (at(50.0, 0.75 + h) - at(50.0, 0.75 - h)) / (2.0 * h)).abs() < 1e-6);
        // At the reference weight the exponent has no effect on the value or on the coefficient's
        // derivative, and the exponent's own derivative is zero (ln 1).
        let (value, gradient) = policy.value_and_gradient(&[50.0, 3.0], 70.0);
        assert_eq!((value, gradient), (50.0, [1.0, 0.0]));
    }

    #[test]
    fn a_linear_policy_is_an_intercept_plus_a_slope_per_unit_from_the_reference() {
        let policy = DecisionPolicy::Linear {
            covariate: "AGE".into(),
            reference: 30.0,
        };
        assert_eq!(policy.coefficient_names(), ["intercept", "slope"]);
        assert_eq!(policy.covariate(), "AGE");
        let (value, gradient) = policy.value_and_gradient(&[100.0, 2.5], 34.0);
        assert_eq!(value, 110.0);
        assert_eq!(gradient, [1.0, 4.0]);
    }

    #[test]
    fn a_relation_is_a_margin_a_violation_and_a_test_in_the_direction_it_names() {
        // value 7 against a bound of 5.
        assert!(Relation::GreaterEqual.holds(7.0, 5.0));
        assert!(!Relation::LessEqual.holds(7.0, 5.0));
        assert_eq!(Relation::GreaterEqual.margin(7.0, 5.0), 2.0);
        assert_eq!(Relation::LessEqual.margin(7.0, 5.0), -2.0);
        assert_eq!(Relation::GreaterEqual.violation(7.0, 5.0), 0.0);
        assert_eq!(Relation::LessEqual.violation(7.0, 5.0), 2.0);
        // value 3 against a bound of 5.
        assert_eq!(Relation::GreaterEqual.violation(3.0, 5.0), 2.0);
        assert_eq!(Relation::LessEqual.violation(3.0, 5.0), 0.0);
        assert_eq!(Relation::GreaterEqual.margin(3.0, 5.0), -2.0);
        // Equality satisfies both.
        assert!(Relation::GreaterEqual.holds(5.0, 5.0) && Relation::LessEqual.holds(5.0, 5.0));
    }

    #[test]
    fn a_band_is_the_number_of_cutpoints_at_or_below_the_value() {
        let bands = OrderedBands {
            covariate: "WT".into(),
            cutpoints: vec![10.0, 30.0, 55.0],
        };
        assert_eq!(bands.band_count(), 4);
        for (value, band) in [
            (9.99, 0),
            (10.0, 1),
            (29.9, 1),
            (30.0, 2),
            (55.0, 3),
            (900.0, 3),
        ] {
            assert_eq!(bands.band_of(value), band, "{value}");
        }
    }

    #[test]
    fn only_the_regimen_selectors_name_a_regimen_field() {
        assert!(DoseSelector::RegimenPeriod.is_regimen());
        assert!(DoseSelector::RegimenAction { index: 3 }.is_regimen());
        assert!(!DoseSelector::AllDoses.is_regimen());
        assert!(!DoseSelector::Subjects {
            subjects: vec![SubjectId("a".into())]
        }
        .is_regimen());
        assert!(!DoseSelector::DoseTag {
            tag: "T".into(),
            level: "L".into()
        }
        .is_regimen());
    }

    #[test]
    fn optimizer_defaults_are_the_documented_ones() {
        let spec = OptimizeSpec::default();
        assert_eq!(spec.max_iterations, 100);
        assert_eq!(spec.gradient_tolerance, 1e-8);
        assert_eq!(spec.max_branches, 1000);
        assert!(
            spec.starts.is_empty() && spec.verify_scan.is_none() && spec.fit_cutpoints.is_none()
        );
        assert_eq!(spec.hessian, HessianModel::GaussNewton);
        assert_eq!(
            spec.metric,
            DesignMetric::TargetJacobianPullback { ridge: 1e-8 }
        );
        // The same defaults are what an empty JSON object resolves to.
        let parsed: OptimizeSpec = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed, spec);
        let scan: ScanSpec = serde_json::from_str(r#"{"points_per_axis": 3}"#).unwrap();
        assert_eq!(scan.max_candidates, 100_000);
        let band: BandDpSpec = serde_json::from_str(r#"{"decision": "dose"}"#).unwrap();
        assert_eq!(band.min_group_size, 1);
        let cuts: CutpointSearch = serde_json::from_str(r#"{"decision": "dose"}"#).unwrap();
        assert_eq!(cuts.min_group_size, 1);
        assert!(cuts.cutpoint_candidates.is_empty());
    }
}
