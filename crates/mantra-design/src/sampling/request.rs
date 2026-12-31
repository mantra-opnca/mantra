//! The `mantra.experimental-design-request/v1alpha3` contract (issues #45, #49).
//!
//! An experimental-design request is a detachable analysis artifact, distinct from a #66 decision
//! request: a decision picks an intervention against exposure targets, a design picks *when to
//! observe and how many subjects to give each elementary design* against a declared information
//! criterion. Neither is ever a model parameter, so the scientific model's hash is unchanged by this
//! request, and the design applies to a canonical event template.
//!
//! Every quantity the criterion reads is declared here: the information operator and every
//! treatment it encodes, the chart, the parameters of interest and how nuisance parameters are
//! handled, the criterion with its weights or contrast and singularity policy, the worlds a
//! Bayesian or robust criterion aggregates over, the design space with its constraints, budgets and
//! discrete choices, and the search policy with its tolerances. Nothing is defaulted silently: every
//! default is echoed, resolved, in the report.

use std::collections::BTreeMap;

use mantra_information::{FirstOrderInformationVariant, LaplaceDraws};
use mantra_model::CoordinateTarget;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const EXPERIMENTAL_DESIGN_REQUEST_SCHEMA: &str = "mantra.experimental-design-request/v1alpha3";
/// The version whose coordinates were labels. Its requests that name none are read as they are,
/// and one that does is refused with the typed form to write.
pub const EXPERIMENTAL_DESIGN_REQUEST_SCHEMA_V1ALPHA2: &str =
    "mantra.experimental-design-request/v1alpha2";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentalDesignRequest {
    pub schema_version: String,
    /// The fully declared information operator the criterion reads.
    pub information: InformationSpec,
    /// The chart the criterion is stated in and the parameters it is about.
    #[serde(default)]
    pub parameters: ParameterSpec,
    #[serde(default)]
    pub criterion: CriterionSpec,
    #[serde(default)]
    pub singularity: SingularityPolicy,
    /// Groups, samples, windows, spacing, allocation and budget.
    pub design: DesignSpaceSpec,
    /// Local, Bayesian or robust: the worlds the criterion is evaluated in and how they combine.
    #[serde(default)]
    pub uncertainty: UncertaintySpec,
    #[serde(default)]
    pub search: SearchSpec,
    /// Independent references (an analytical optimum, a PopED or PFIM result), each compared with
    /// the value MANTRA computes at the same design.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<ReferenceSpec>,
    /// Simulation-estimation of the baseline, the selected (relaxed and exact) and the reference
    /// designs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub simulation_estimation: Option<SimulationEstimationSpec>,
    /// The population prior the study's analysis will read (issue #383,
    /// `docs/population-priors.md`). Declared, the criterion reads the approximate posterior
    /// precision `Q = I_L + P_A` (the operator's likelihood information plus the prior's exact
    /// curvature at each world's point, both in the operator's coordinates, before any nuisance
    /// is eliminated) and is named so, never expected likelihood information; every
    /// simulation-estimation fit is then a MAP estimate under it, with `posterior_local`'s
    /// standard errors. Absent, nothing changes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_prior: Option<Box<mantra_fit::population_prior::PopulationPriorDocument>>,
}

// ---------------------------------------------------------------------------------------------
// Information
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InformationSpec {
    /// The operator the criterion reads.
    pub operator: OperatorSpec,
    /// Further operators evaluated at the baseline, selected and reference designs for comparison;
    /// they never steer the search.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparators: Vec<OperatorSpec>,
    /// The parameter point the information is evaluated at, declared by the request. It must equal
    /// the point the model package compiles to (every coordinate of the operator, by natural value);
    /// a disagreement is an explicit error, never a silent override of either side. A Bayesian or
    /// robust criterion's worlds are declared relative to it.
    pub local_point: LocalPoint,
    /// How the information's derivative in the design's times is computed. Absent: exact where the
    /// operator has an exact time derivative (`first_order_fisher_rao`,
    /// `individual_expected_fim_at_eta_zero`), a central difference for `laplace_expected` (whose
    /// exact time derivative would need fourth-order jets through the conditional mode). The
    /// resolved choice is in the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_derivative: Option<TimeDerivativeSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum OperatorSpec {
    /// The expected information of the Laplace objective a fit minimizes, by Monte Carlo over
    /// virtual subjects with record-keyed draws, common to every candidate design.
    LaplaceExpected {
        #[serde(default)]
        form: LaplaceFormSpec,
        draws: LaplaceDraws,
        /// Independent draws the selected design is re-evaluated on (the sample-average criterion's
        /// optimism is the difference). Absent: no fresh-draw re-evaluation, said in the report.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fresh_draws: Option<LaplaceDraws>,
        /// A draw whose prior-whitened conditional Hessian has its smallest eigenvalue below this
        /// is a failed draw, and its candidate not evaluable (issue #271's audit and default, 0.3):
        /// its mode is near a fold, where one draw's score can dominate the sample average and a
        /// search would steer the design there. `0` audits nothing.
        #[serde(default = "default_conditional_hessian_flag_below")]
        conditional_hessian_flag_below: f64,
    },
    /// `laplace_expected` of the *reported* records (issue #51): a sample with a declared `lloq` is
    /// reported as its value at or above the limit and as the event below it otherwise, drawn with
    /// the value at every candidate design, and each virtual subject's joint reported history is
    /// scored. At least one sample must declare a limit. The same operator with every value
    /// reported is evaluated beside it at the baseline, selected and reference designs.
    LaplaceExpectedUnderDeclaredLimits {
        #[serde(default)]
        form: LaplaceFormSpec,
        draws: LaplaceDraws,
        /// As `laplace_expected`'s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fresh_draws: Option<LaplaceDraws>,
        /// As `laplace_expected`'s.
        #[serde(default = "default_conditional_hessian_flag_below")]
        conditional_hessian_flag_below: f64,
    },
    /// `laplace_expected_under_declared_limits` with each virtual subject's marginal likelihood by
    /// adaptive Gauss-Hermite quadrature. Where a design leaves subjects whose late records are all
    /// below the limit the Laplace score has a mean, its outer product overstates the information,
    /// and a search is drawn to such designs (`reporting_limits` says how far); this operator costs
    /// `nodes_per_dimension` to the power of the random effects' count for each virtual subject.
    AdaptiveGaussHermiteExpectedUnderDeclaredLimits {
        /// Quadrature nodes for each random effect, at least 2.
        nodes_per_dimension: usize,
        #[serde(default)]
        form: LaplaceFormSpec,
        draws: LaplaceDraws,
        /// As `laplace_expected`'s.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fresh_draws: Option<LaplaceDraws>,
        /// As `laplace_expected`'s.
        #[serde(default = "default_conditional_hessian_flag_below")]
        conditional_hessian_flag_below: f64,
    },
    /// The Fisher-Rao information of each subject's first-order Gaussian marginal law.
    FirstOrderFisherRao {
        variant: FirstOrderInformationVariant,
    },
    /// The individual expected FIM at `eta = 0` over the free fixed effects (issue #45): a
    /// conditional design approximation that does not marginalize the random effects.
    IndividualExpectedFimAtEtaZero {
        /// The operator's finite-difference step for sensitivities it does not get exactly.
        step: f64,
    },
}

/// Which form of the Laplace expected information the criterion reads. All three are reported at
/// the baseline, the selected and the reference designs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LaplaceFormSpec {
    /// `E[s s^T]`.
    #[default]
    ScoreOuterProduct,
    /// `E[H]`.
    ExpectedObservedHessian,
    /// The criterion reads the inverse of the sandwich covariance `E[H]^-1 E[s s^T] E[H]^-1`, the
    /// asymptotic covariance of the Laplace estimator under the model.
    Sandwich,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "method", deny_unknown_fields)]
pub enum TimeDerivativeSpec {
    /// The exact chain rule: the observed quantity's time derivative from the system's right-hand
    /// side on the state's jets, and forward-mode differentiation of the information formula.
    Exact,
    /// Central differences of the information over materialized documents, the step a fraction of
    /// the horizon (shrunk near close times). A named approximation, with a step study reported.
    CentralDifference { step_fraction: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalPoint {
    /// Every quantity the operator's information is about, in any order: a parameter's own value,
    /// a random effect's variance, or the covariance of two effects.
    pub coordinates: Vec<LocalCoordinate>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LocalCoordinate {
    /// A parameter, the variance of a random effect, or the covariance of two.
    #[serde(alias = "label")]
    pub target: CoordinateTarget,
    pub natural_value: f64,
}

// ---------------------------------------------------------------------------------------------
// Parameters and criterion
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterSpec {
    /// The chart the criterion is evaluated in.
    #[serde(default)]
    pub chart: CriterionChart,
    /// Which parameters the criterion is about and how the rest are handled.
    #[serde(default)]
    pub treatment: ParameterTreatment,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CriterionChart {
    /// The operator's own coordinates (log fixed effects and residual scales, log-Cholesky Omega).
    #[default]
    Operator,
    /// The natural parameters: fixed effects and residual parameters on their own scale, Omega by
    /// its covariance cells `Omega[a][b]`, `a >= b`. The information is transformed by the exact
    /// chart Jacobian, `G_natural = J^-T G J^-1`; an A-criterion's weight and a c-criterion's
    /// contrast are declared in this chart.
    Natural,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "treatment", deny_unknown_fields)]
pub enum ParameterTreatment {
    /// The full information over every coordinate.
    #[default]
    Full,
    /// The principal submatrix of the parameters of interest: information about them *with the
    /// others known*. A different scientific question from the Schur complement.
    PrincipalBlock { interest: Vec<CoordinateTarget> },
    /// The Schur complement `G_II - G_IN G_NN^-1 G_NI`: information about the parameters of
    /// interest with the nuisance parameters unknown. Its D-criterion is Ds-optimality.
    SchurComplement { interest: Vec<CoordinateTarget> },
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum CriterionSpec {
    /// `Phi = log det G`, maximized.
    #[default]
    D,
    /// `Phi = -tr(W G^-1)`, maximized. `W` is declared positive semidefinite in the criterion chart.
    A { weight: LabelledMatrix },
    /// `Phi = -c^T G^-1 c`, maximized.
    C { contrast: ContrastSpec },
    /// `Phi = sum_k lambda_k ln Eff_k`: named, normalized base criteria with declared nonnegative
    /// weights. Every component's value and efficiency is reported.
    Compound { components: Vec<CompoundComponent> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LabelledMatrix {
    /// What each row and column is about: coordinates of the criterion chart, in any order.
    #[serde(alias = "labels")]
    pub targets: Vec<CoordinateTarget>,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "source", deny_unknown_fields)]
pub enum ContrastSpec {
    /// An explicit contrast in the criterion chart.
    Explicit {
        #[serde(alias = "labels")]
        targets: Vec<CoordinateTarget>,
        values: Vec<f64>,
    },
    /// The gradient, in the criterion chart, of a named scalar estimand at the local point.
    Estimand { estimand: EstimandSpec },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum EstimandSpec {
    /// A fixed effect itself (or its log, in the operator chart): `c` is the unit vector.
    Parameter {
        #[serde(alias = "label")]
        target: CoordinateTarget,
    },
    /// A typical-subject derived metric (#64): the named metric of a derived-metric request,
    /// evaluated on one template subject's scenario at zero random effects. Its gradient in the
    /// fixed effects is a central difference in each fixed-effect chart coordinate at `step` (a
    /// named approximation: the derived-metric sensitivities are exact in decision coordinates
    /// only); it does not depend on the residual or Omega coordinates, whose entries are zero.
    DerivedMetric {
        request: Box<mantra_engine::derived_metrics::DerivedMetricRequest>,
        /// The request's metric id (its value, or its time for a time-valued metric).
        metric: String,
        /// The template subject whose scenario the metric is read on.
        subject: String,
        /// The metric's unit, echoed.
        unit: String,
        #[serde(default = "default_estimand_step")]
        step: f64,
    },
}

fn default_estimand_step() -> f64 {
    1e-4
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompoundComponent {
    pub id: String,
    pub criterion: BaseCriterionSpec,
    /// A nonnegative weight; the weights need not sum to one (the report says what they sum to).
    pub weight: f64,
    /// What the component's efficiency is relative to.
    pub reference: ComponentReference,
    /// The component's own parameter treatment (default: the request's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub treatment: Option<ParameterTreatment>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum BaseCriterionSpec {
    D,
    A { weight: LabelledMatrix },
    C { contrast: ContrastSpec },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum ComponentReference {
    /// The baseline design.
    Baseline,
    /// The component's own optimum, found by the same search on that component alone and stored
    /// with its trace.
    OwnOptimum,
    /// A declared reference value of the base criterion, with where it came from.
    Declared { value: f64, source: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "policy", deny_unknown_fields)]
pub enum SingularityPolicy {
    /// A design whose (reduced) information is not positive definite, or whose reciprocal condition
    /// number is below the floor, is *not evaluable*: counted and reported, never `-inf`.
    NonEvaluable {
        #[serde(default = "default_condition_floor")]
        reciprocal_condition_floor: f64,
    },
    /// `G + ridge I` before the criterion: a named regularization echoed on every value.
    Ridge { ridge: f64 },
    /// The pseudo-determinant (product of the eigenvalues above `rank_tolerance * lambda_max`) and,
    /// for A and c, the Moore-Penrose inverse on the same eigenvalues; the rank is reported. A
    /// c-contrast outside the range of `G` is not estimable and the design not evaluable.
    PseudoInverse { rank_tolerance: f64 },
}

fn default_conditional_hessian_flag_below() -> f64 {
    mantra_fit::PRIOR_WHITENED_EIGENVALUE_FLAG_BELOW
}

fn default_condition_floor() -> f64 {
    1e-12
}

impl Default for SingularityPolicy {
    fn default() -> Self {
        Self::NonEvaluable {
            reciprocal_condition_floor: default_condition_floor(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Design space
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignSpaceSpec {
    /// Every movable sample lives in the open interval `(start, end)`.
    pub horizon: Horizon,
    pub groups: Vec<GroupSpec>,
    /// The strict minimum spacing between consecutive samples of one endpoint of one subject
    /// (movable or fixed), in time units; a group may override it.
    #[serde(default)]
    pub min_spacing: f64,
    /// Relaxed and exact subject allocation across groups. Absent: each group's size is fixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocation: Option<AllocationSpec>,
    /// A cost budget over samples and subjects: `sum_g n_g (subject_cost_g + sum of its included
    /// samples' costs) <= total`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<BudgetSpec>,
    /// A clinical sampling grid: when declared, the exact design's times are grid points, searched
    /// as a discrete decision around the continuous optimum and re-evaluated, never rounded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid: Option<GridSpec>,
    /// Explicit order of a movable sample that lands exactly on another record's time, keyed by the
    /// sample id. Without one, a coincidence is rejected (simultaneous records are ordered states).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tie_orders: BTreeMap<String, i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Horizon {
    #[serde(default)]
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupSpec {
    pub id: String,
    /// The template subjects that share this group's elementary design. A group's information per
    /// subject is the mean over them; its total is that mean times the group's size.
    pub subjects: Vec<String>,
    /// The group's size `n_g` when the allocation is not optimized (default: its template
    /// subjects' count).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
    /// The elementary design's samples. Each subject's ordinary observations must be exactly these
    /// samples (same endpoint and time, in time order per endpoint); every other observation-like
    /// record is a distinct state and is refused, never moved or dropped.
    pub samples: Vec<SampleSpec>,
    /// Overrides the design's `min_spacing` for this group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_spacing: Option<f64>,
    /// Limits on the number of included samples per subject (optional samples make it vary).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_count: Option<CountLimits>,
    /// The cost of one subject in this group, before its samples' costs.
    #[serde(default)]
    pub subject_cost: f64,
    /// The smallest size an allocation may give this group.
    #[serde(default)]
    pub min_size: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleSpec {
    /// The sample's identity: a declared observation opportunity, the same for every subject of the
    /// group, reported with each subject's source-row lineage.
    pub id: String,
    /// The endpoint it observes; required for a multi-endpoint model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// The template's (baseline) time of this sample.
    pub time: f64,
    #[serde(default)]
    pub role: SampleRole,
    /// Open feasibility windows; empty is the horizon. More than one is a disjoint union, a discrete
    /// choice searched as outer branches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windows: Vec<[f64; 2]>,
    #[serde(default)]
    pub cost: f64,
    /// The assay's lower limit of quantification at this sample (issue #51): fixed, never searched,
    /// and read only by the two operators under declared limits; any other search operator refuses
    /// a design that declares one, because it would give every record a reported value's
    /// information.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<SampleLimit>,
}

/// A sample's lower limit of quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleLimit {
    pub value: f64,
    /// The unit of the endpoint's observations, which a limit is never converted to.
    pub unit: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleRole {
    /// Moves; always taken.
    #[default]
    Movable,
    /// Stays at its time; always taken.
    Fixed,
    /// Moves and may be left out (a discrete decision, never inferred from a missing value); the
    /// baseline takes it.
    Optional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CountLimits {
    #[serde(default)]
    pub min: usize,
    pub max: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AllocationSpec {
    /// `N`: subjects across all groups.
    pub total_subjects: usize,
    #[serde(default)]
    pub rounding: RoundingPolicy,
    /// Integer search after rounding.
    #[serde(default)]
    pub integer_search: IntegerSearchSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RoundingPolicy {
    /// Pukelsheim and Rieder's efficient rounding: `ceil((N - m/2) w_g)` then unit adjustments
    /// toward the largest `n_g / w_g` (removal) or smallest `(n_g - 1) / w_g` (addition).
    #[default]
    EfficientRounding,
    /// `floor(N w_g)` then the largest remainders.
    LargestRemainder,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntegerSearchSpec {
    /// Move one subject between groups while that improves the criterion.
    #[serde(default = "default_true")]
    pub exchange: bool,
    /// Enumerate every feasible integer allocation when there are at most this many (a comparator).
    #[serde(default = "default_exhaustive_limit")]
    pub exhaustive_limit: usize,
}

fn default_true() -> bool {
    true
}

fn default_exhaustive_limit() -> usize {
    2000
}

impl Default for IntegerSearchSpec {
    fn default() -> Self {
        Self {
            exchange: true,
            exhaustive_limit: default_exhaustive_limit(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BudgetSpec {
    pub total: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GridSpec {
    /// The admissible clinical times, ascending.
    pub times: Vec<f64>,
    /// Grid points on each side of a sample's continuous time that the discrete search considers.
    #[serde(default = "default_grid_neighbours")]
    pub neighbours: usize,
}

fn default_grid_neighbours() -> usize {
    1
}

// ---------------------------------------------------------------------------------------------
// Uncertainty
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum UncertaintySpec {
    /// The criterion at the local point.
    #[default]
    Local,
    /// The weighted mean of the base criterion over the worlds, `E_pi[Phi(xi, Theta)]`.
    Bayesian {
        worlds: WorldSource,
        #[serde(default)]
        formulation: BayesianFormulation,
    },
    /// Protection against the worst worlds.
    Robust {
        worlds: WorldSource,
        rule: RobustRule,
        /// The smooth surrogate the search climbs (a search device: the reported criterion is the
        /// exact rule). Each rule has its own: `soft_minimum` for minimax efficiency and
        /// `smoothed_tail` for CVaR, both at temperature 0.01 when not declared.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        surrogate: Option<RobustSurrogate>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BayesianFormulation {
    /// `E_pi[Phi]`.
    #[default]
    ExpectedUtility,
    /// `Phi(E_pi[G])`: the criterion of the averaged information, a distinct formulation, named.
    CriterionOfExpectedInformation,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "rule", deny_unknown_fields)]
pub enum RobustRule {
    /// `max_xi min_s Eff_s(xi)`, each world's efficiency relative to its own reference optimum.
    MinimaxEfficiency { references: RobustReferences },
    /// The weighted mean of the worst `alpha` share of the worlds' base criterion (Rockafellar and
    /// Uryasev, with a fractional boundary weight).
    Cvar { alpha: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum RobustReferences {
    /// Each world's own optimum, found by the same search and stored with its trace.
    Computed,
    /// Declared per world: the base criterion's reference value and where it came from.
    Declared {
        values: BTreeMap<String, f64>,
        source: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum RobustSurrogate {
    /// Minimax efficiency: `-tau ln sum_s exp(-x_s / tau)` over the worlds' efficiencies `x_s` (the
    /// worlds are not weighed), at most `tau ln S` below the minimum.
    SoftMinimum { temperature: f64 },
    /// CVaR: the Rockafellar-Uryasev representation `max_eta eta - (1/alpha) sum_s w_s (eta - x_s)_+`
    /// with the hinge replaced by `tau ln(1 + exp(./tau))`, at most `tau ln 2 / alpha` below the CVaR.
    SmoothedTail { temperature: f64 },
}

/// The temperature of a surrogate the request does not declare.
pub const DEFAULT_SURROGATE_TEMPERATURE: f64 = 0.01;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "source", deny_unknown_fields)]
pub enum WorldSource {
    /// Named parameter scenarios with weights.
    Scenarios { scenarios: Vec<WorldScenario> },
    /// A tensor Gauss-Hermite rule on a declared independent normal prior over chart coordinates,
    /// centred on the local point.
    Quadrature {
        coordinates: Vec<QuadratureCoordinate>,
        nodes_per_dimension: usize,
    },
    /// A versioned weighted draw set (for example the draws of a #24 parameter-uncertainty
    /// report), each draw a scenario.
    DrawSet {
        version: String,
        provenance: String,
        draws: Vec<WorldScenario>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorldScenario {
    pub id: String,
    pub weight: f64,
    /// Natural values of fixed-effect and residual parameters, by parameter id; every parameter not
    /// named keeps the local point's value.
    #[serde(default)]
    pub parameters: BTreeMap<String, f64>,
    /// A full replacement Omega (natural covariance), when the scenario changes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<Vec<Vec<f64>>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QuadratureCoordinate {
    /// A fixed-effect or residual parameter id; the prior is normal on its chart coordinate (the log
    /// of a positive parameter), centred on the local point.
    pub parameter: String,
    /// The prior standard deviation on the chart coordinate.
    pub sd: f64,
}

// ---------------------------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    #[serde(default)]
    pub mode: SearchMode,
    /// Starts per branch: the baseline, equal spacing, then keyed random starts.
    pub starts: usize,
    pub seed: u64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    /// Standard deviation of the random starts' chart coordinates.
    pub start_spread: f64,
    /// The trust region's Hessian model.
    #[serde(default)]
    pub hessian_model: HessianModel,
    #[serde(default)]
    pub comparators: ComparatorSpec,
    /// Outer discrete branches (optional samples, disjoint windows).
    #[serde(default)]
    pub branches: BranchPolicy,
}

impl Default for SearchSpec {
    fn default() -> Self {
        Self {
            mode: SearchMode::Optimize,
            starts: 8,
            seed: 20260929,
            max_iterations: 100,
            gradient_tolerance: 1e-6,
            start_spread: 1.0,
            hessian_model: HessianModel::default(),
            comparators: ComparatorSpec::default(),
            branches: BranchPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum SearchMode {
    #[default]
    Optimize,
    /// Evaluate the named designs (and the baseline) only: the fixed-design comparisons.
    EvaluateOnly { designs: Vec<NamedDesign> },
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum HessianModel {
    /// Central differences of the criterion's gradient in time (exact or not, as the time
    /// derivative is) at `step_fraction` of the horizon.
    #[default]
    GradientDifference,
    /// The Hessian of the same criterion on the first-order Fisher-Rao information of the declared
    /// variant (a model of the curvature only; the steps are accepted on the declared criterion).
    FirstOrderCriterion {
        variant: FirstOrderInformationVariant,
    },
    /// The identity (steepest descent in the chart).
    Identity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparatorSpec {
    /// Exhaustive search over every ordered selection of this many equally spaced interior times of
    /// each segment (0: none). Run when the selection count is at most `grid_limit`.
    pub grid_points: usize,
    pub grid_limit: usize,
    /// A Euclidean search in the natural times (projected nothing: infeasible trials are refused),
    /// from the same starts.
    pub euclidean: bool,
    /// Keep every candidate the grid comparator met, with its criterion or the reason it has
    /// none, over the searched times as axes (`GridComparison::grid`, issue #372), so a reader can
    /// draw the criterion over two searched times. Changes nothing else.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retain_grid: bool,
    /// Keep the grid at each of these doses as well (issue #429), so a reader can draw the
    /// criterion over dose and a searched time. Needs `retain_grid`. Each dose sets every dose
    /// record of the groups' template subjects to that amount and reruns the design at it; the
    /// selected design, the references and every other result stay those of the template's own
    /// doses. A design input, never a decision: no policy, interval or model parameter moves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose_axis: Option<DoseAxisSpec>,
}

impl Default for ComparatorSpec {
    fn default() -> Self {
        Self {
            grid_points: 30,
            grid_limit: 20_000,
            euclidean: false,
            retain_grid: false,
            dose_axis: None,
        }
    }
}

/// The doses a kept grid is evaluated at (issue #429).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DoseAxisSpec {
    /// The amounts, each finite and positive, strictly increasing.
    pub amounts: Vec<f64>,
    /// Their unit: the template's amount unit exactly, never converted.
    pub unit: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BranchPolicy {
    /// Enumerate every branch when there are at most this many; beyond, a greedy exchange over
    /// optional samples from the all-included branch.
    pub max_branches: usize,
}

impl Default for BranchPolicy {
    fn default() -> Self {
        Self { max_branches: 64 }
    }
}

/// A complete design: every group's sample times (an optional sample left out is absent) and,
/// where the allocation is part of the design, its size.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedDesign {
    pub id: String,
    pub groups: Vec<GroupDesign>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupDesign {
    pub group: String,
    /// Times of the included samples, by sample id.
    pub times: BTreeMap<String, f64>,
    /// The group's size; absent keeps the request's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<usize>,
}

// ---------------------------------------------------------------------------------------------
// References and simulation-estimation
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    /// A closed-form or independently derived optimum (own derivatives, own optimizer).
    Analytical,
    Poped,
    Pfim,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReferenceSpec {
    pub kind: ReferenceKind,
    /// Where the reference came from (script, package version and invocation, derivation note).
    pub source: String,
    pub design: NamedDesign,
    /// The reference's own criterion value, when it reports one in this request's convention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationEstimationSpec {
    pub replicates: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Fits start from the truth times this factor on every fixed effect and residual scale
    /// (`1.0` would start at the truth, which flatters the optimizer).
    pub start_multiplier: f64,
    pub max_iterations: usize,
    /// Confidence level of the Wald intervals whose coverage is reported.
    pub level: f64,
    /// Which parameters the recovery is reported for: the fixed effects (default) or every
    /// population coordinate.
    #[serde(default)]
    pub parameters: RecoveryParameters,
    /// The parameters the replicates are simulated under, where they differ from the local point
    /// the design was computed at (a misspecified design point). The fits still start from the
    /// local point; recovery is measured against this truth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth: Option<SimulationTruth>,
    /// Execution error in the sampling times: each observation is taken at its design time plus a
    /// keyed uniform draw in `[-half_width, half_width]`, and the fit is given the realized times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<TimingPerturbation>,
    /// The generating distribution (issue #383): each replicate's truth is drawn from this proper
    /// population prior on its own keyed stream (the coordinates it covers; every other one is the
    /// truth's), and recovery is measured against that replicate's own truth. It is not the
    /// analysis prior, which the request declares apart (`analysis_prior`); declaring the same
    /// document for both is the declaration that they are equal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generating_prior: Option<Box<mantra_fit::population_prior::PopulationPriorDocument>>,
    /// A posterior decision taken on every replicate (issue #383): needs the analysis prior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<PosteriorDecisionSpec>,
    /// A fixed-design posterior study (issue #383): each replicate's posterior under the analysis
    /// prior sampled by `posterior_sampler` under these rules, its seed derived per replicate from
    /// `seed`. A declared decision then reads the qualified sample's draws, not the local Gaussian.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_sampling: Option<mantra_fit::PosteriorSamplingPolicy>,
    /// The sampler of a posterior study, required with `posterior_sampling` and never defaulted:
    /// `nuts` or `metropolis-gibbs` (`docs/posterior-sampling.md`). Each reads only its own
    /// settings in the rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub posterior_sampler: Option<PosteriorSampler>,
}

/// A posterior study's sampler: one of the two samplers of `BayesianJointContinuous`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum PosteriorSampler {
    #[serde(rename = "nuts")]
    Nuts,
    #[serde(rename = "metropolis-gibbs")]
    MetropolisGibbs,
}

impl PosteriorSampler {
    pub fn optimizer(self) -> mantra_fit::OptimizerKind {
        match self {
            Self::Nuts => mantra_fit::OptimizerKind::Nuts,
            Self::MetropolisGibbs => mantra_fit::OptimizerKind::MetropolisGibbs,
        }
    }

    /// The catalog's name, `nuts` or `metropolis-gibbs`.
    pub fn name(self) -> &'static str {
        self.optimizer().name()
    }
}

/// A posterior decision on every replicate of a simulation-estimation study (issue #383,
/// `docs/experimental-design.md` "Under an analysis prior"): act where the approximate posterior
/// probability that the target departs from `null_value` by more than `margin` exceeds
/// `probability`. The posterior read is the local Gaussian at the replicate's MAP with
/// `posterior_local`'s covariance of the fixed effects, drawn on keyed streams; it is named so
/// and is never a sampled posterior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PosteriorDecisionSpec {
    pub id: String,
    pub target: DecisionTargetSpec,
    /// `h0`, on the target's own scale.
    pub null_value: f64,
    /// `Delta >= 0`: a departure no larger is no reason to act.
    pub margin: f64,
    /// `q` in `(0, 1)`.
    pub probability: f64,
    /// Draws of the local posterior per replicate, at least 100.
    pub draws: usize,
}

/// What a posterior decision is about: a function of the fixed effects only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub enum DecisionTargetSpec {
    /// One estimated structural parameter on the scale it is estimated on: the log of a positive
    /// parameter, a real coefficient itself.
    Coordinate {
        #[serde(alias = "label")]
        target: CoordinateTarget,
    },
    /// `ln(p(profile) / p(reference))` of an individual parameter at zero random effects, at two
    /// declared covariate profiles (each covariate the parameter reads, by id). A profile value
    /// outside the template subjects' range is reported as an extrapolation.
    ParameterContrast {
        parameter: String,
        profile: BTreeMap<String, f64>,
        reference: BTreeMap<String, f64>,
    },
    /// `ln(m(subject) / m(reference_subject))` of a typical-subject derived metric (an AUC or a
    /// Cmax under each subject's regimen) of two template subjects.
    MetricContrast {
        request: Box<mantra_engine::derived_metrics::DerivedMetricRequest>,
        metric: String,
        subject: String,
        reference_subject: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationTruth {
    /// What this truth is (for example "CL 30% above the design point").
    pub id: String,
    /// Natural values of fixed-effect and residual parameters, by parameter id.
    #[serde(default)]
    pub parameters: BTreeMap<String, f64>,
    /// A full replacement Omega (natural covariance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub omega: Option<Vec<Vec<f64>>>,
    /// A data-generating structure other than the analysis model's (issue #383: a maturation
    /// function the analysis declares wrongly, say): a package with the analysis model's
    /// parameters, random effects and endpoints, by id, role and domain, whose expressions or
    /// components differ. The replicates are simulated from it; every fit is still of the analysis
    /// model, and recovery is measured against the shared parameters' generating values, which
    /// under a misspecified structure are not the analysis model's pseudo-true values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<serde_json::Value>")]
    pub structure: Option<Box<mantra_model::ModelPackage>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimingPerturbation {
    /// Half the width of the uniform execution error, in the time unit. A realized time outside
    /// `(first dose, horizon end)` is reflected back inside.
    pub half_width: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryParameters {
    #[default]
    FixedEffects,
    All,
}
