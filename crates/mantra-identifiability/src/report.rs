//! The `mantra.identifiability-report/v1alpha1` contract (issue #61).
//!
//! A report states what a *named, local* information operator can say about the supplied design.
//! It never carries an unqualified "identifiable": the strongest positive state is
//! `locally_identified_at_tested_points`, and every result lists the operator, chart, evaluation
//! points, thresholds and approximations it depends on.

use std::collections::BTreeMap;

use mantra_information::InformationKind;
use mantra_types::{Diagnostic, Status};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::request::{AssessmentMode, ProbeSolver, ThresholdSpec};

pub const IDENTIFIABILITY_REPORT_SCHEMA: &str = "mantra.identifiability-report/v1alpha1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiabilityState {
    /// A resolved null subspace of the declared operator at a tested point.
    LocallyUnidentifiableUnderDesign,
    /// Above the null cutoff but below the weak cutoff, or classification unstable over points.
    WeaklyInformedUnderDesign,
    /// Full numerical rank at every tested point under this operator and chart. Not global
    /// uniqueness and not finite-sample precision.
    LocallyIdentifiedAtTestedPoints,
    /// A bounded search found materially separated, observationally equivalent parameter points.
    CandidateGlobalAmbiguity,
    /// Numerical failure, incomplete contributions, unsupported treatment or Monte Carlo
    /// uncertainty overlapping a threshold prevent a stronger claim.
    Indeterminate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DirectionClass {
    Null,
    Weak,
    Informed,
    /// The eigenvalue's uncertainty interval overlaps a classification boundary.
    Indeterminate,
}

/// Counts of the design the operator saw, kept with every state so nothing is merged or dropped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Lineage {
    pub model_hash: String,
    pub event_fingerprint: String,
    pub request_hash: String,
    /// The fitted package's hash, in `post_fit` mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted_model_hash: Option<String>,
    pub engine_version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointSupport {
    pub endpoint: String,
    /// `ExpectedInformationSupport` of the endpoint's likelihood, by name.
    pub expected_information_support: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StochasticDeclaration {
    pub samples: usize,
    pub seed: u64,
    /// How each eigenvalue's uncertainty is formed from the entry-wise Monte Carlo standard errors.
    pub uncertainty_rule: String,
}

/// The complete operator declaration, copied from the operator's own metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OperatorDeclaration {
    pub kind: InformationKind,
    pub parameters: Vec<String>,
    pub chart: String,
    pub expectation: String,
    pub random_effect_treatment: String,
    pub observation_model: String,
    pub censoring_treatment: String,
    pub missing_treatment: String,
    pub regularization: f64,
    pub factorization_status: String,
    pub endpoint_support: Vec<EndpointSupport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stochastic: Option<StochasticDeclaration>,
    /// Whether the operator is positive semi-definite by construction (observed Hessians are not).
    pub positive_semidefinite_by_construction: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NamedValue {
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterLoading {
    pub parameter: String,
    pub loading: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolvedThresholds {
    pub lambda_max: f64,
    pub null_cutoff: f64,
    pub weak_cutoff: f64,
    pub requested: ThresholdSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionAssessment {
    pub index: usize,
    pub eigenvalue: f64,
    /// Conservative Monte Carlo uncertainty of the eigenvalue; absent for an exact operator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    pub class: DirectionClass,
    /// Chart-coordinate loadings of the unit eigenvector whose squared magnitude reaches the
    /// request's display threshold. Eigenvector signs and orderings are not meaningful for
    /// repeated eigenvalues; the subspace basis is the stable object.
    pub loadings: Vec<ParameterLoading>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpectrumAssessment {
    pub eigenvalues: Vec<f64>,
    pub thresholds: ResolvedThresholds,
    /// Count of directions that are not null.
    pub numerical_rank: usize,
    pub entropy_effective_rank: f64,
    pub null_dimension: usize,
    pub weak_dimension: usize,
    pub informed_dimension: usize,
    pub indeterminate_dimension: usize,
    pub smallest_eigenvalue: f64,
    pub symmetry_error: f64,
    /// Smallest eigenvalue below which a positive semi-definite operator is called indefinite.
    pub psd_tolerance: f64,
    pub regularization: f64,
    /// Ratio of the largest to the smallest non-null eigenvalue (chart- and scale-dependent).
    pub resolved_condition_number: Option<f64>,
    pub directions: Vec<DirectionAssessment>,
}

/// One class's resolved subspace, as an orthonormal basis in the declared chart.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubspaceAssessment {
    pub class: DirectionClass,
    pub dimension: usize,
    /// Orthonormal basis vectors, in the operator's `parameters` order.
    pub basis: Vec<Vec<f64>>,
}

/// How much of one coordinate axis lies in each class's subspace, `||P_class e_i||^2`. The
/// fractions sum to one. A coordinate is only said to be isolated when its axis lies (numerically)
/// wholly inside the null subspace; a large loading in a mixed null direction is not that.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterMembership {
    pub parameter: String,
    pub null: f64,
    pub weak: f64,
    pub informed: f64,
    pub indeterminate: f64,
    /// `true` only when the coordinate axis is numerically wholly inside the null subspace.
    pub isolated_null_coordinate: bool,
}

/// A chart-linear combination, normalized so its leading coefficient is one (a reduced row echelon
/// row of a subspace basis). Diagnostic labelling only, never an automatic model edit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Combination {
    pub terms: Vec<ParameterLoading>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContributionRow {
    pub key: String,
    /// `trace(P_class * M_key)`: this key's information projected onto the class subspace.
    pub projected_information: f64,
    /// Share of the subspace's total projected information, absent when that total is negligible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    pub records: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubspaceContributions {
    pub class: DirectionClass,
    pub dimension: usize,
    /// `trace(P_class * G)` for the whole operator.
    pub total_projected_information: f64,
    pub by_endpoint: Vec<ContributionRow>,
    pub by_record_state: Vec<ContributionRow>,
    pub by_subject: Vec<ContributionRow>,
    pub by_time_window: Vec<ContributionRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PointAssessment {
    pub index: usize,
    pub source: String,
    pub coordinate_labels: Vec<String>,
    pub coordinates: Vec<f64>,
    pub natural_values: Vec<NamedValue>,
    pub status: Status,
    pub state: IdentifiabilityState,
    /// Why the point could not be classified, when it could not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<SpectrumAssessment>,
    #[serde(default)]
    pub subspaces: Vec<SubspaceAssessment>,
    #[serde(default)]
    pub membership: Vec<ParameterMembership>,
    /// Combinations the declared operator cannot inform (the null subspace, row-reduced).
    #[serde(default)]
    pub null_combinations: Vec<Combination>,
    /// Combinations the operator does inform (the orthogonal complement of the null subspace,
    /// row-reduced), clearly a diagnostic rather than a reparameterization.
    #[serde(default)]
    pub estimable_combinations: Vec<Combination>,
    /// Records of the design by state, so missing/excluded/censored records stay visible.
    #[serde(default)]
    pub record_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub contributions: Vec<SubspaceContributions>,
    /// Why no additive subject/record/endpoint decomposition is reported, when none is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contributions_unavailable: Option<String>,
    /// Max relative gap between the operator and the sum of its record contributions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decomposition_closure_error: Option<f64>,
    #[serde(default)]
    pub diagnostics: Vec<Diagnostic>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RobustnessVerdict {
    /// Same dimension at every assessed point and every subspace within the angle tolerance of
    /// the anchor's.
    Persistent,
    /// Present at some assessed points and absent at others: possibly a special-point artifact.
    PointSpecific,
    /// Present at every point but the subspace rotates beyond the angle tolerance, or its
    /// dimension changes between points that all have some.
    Unstable,
    /// Absent at every assessed point.
    Absent,
    /// Fewer than two points were assessed.
    NotAudited,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubspaceRobustness {
    pub class: DirectionClass,
    pub verdict: RobustnessVerdict,
    /// Subspace dimension at each assessed point, in `points` order.
    pub dimension_by_point: Vec<usize>,
    /// Largest principal angle (radians) between each point's subspace and the anchor's over the
    /// smaller of the two dimensions; absent where either subspace is empty.
    pub max_principal_angle_by_point: Vec<Option<f64>>,
    pub angle_tolerance: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RobustnessAssessment {
    /// Points compared (assessed, with a spectrum); the first is the anchor.
    pub points_compared: usize,
    pub subspaces: Vec<SubspaceRobustness>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CandidateKind {
    /// Verified alternative whose straight chart segment from the anchor leaves the equivalence
    /// region: a discrete, separated alternative (a flip-flop-like permutation).
    SeparatedAlternative,
    /// Equivalent, but the segment from the anchor stays inside the equivalence region: a
    /// continuous null valley (already a local rank deficiency), not a discrete alternative.
    ConnectedContinuum,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AlternativeCandidate {
    pub kind: CandidateKind,
    pub coordinate_labels: Vec<String>,
    pub coordinates: Vec<f64>,
    pub natural_values: Vec<NamedValue>,
    /// Max-norm chart distance from the anchor.
    pub separation: f64,
    /// RMS standardized prediction discrepancy at the design records.
    pub design_discrepancy: f64,
    /// Largest standardized discrepancy over the dense verification grid (independent of the
    /// search objective, which only sees design records).
    pub dense_max_discrepancy: f64,
    /// Largest RMS discrepancy along the straight chart segment from the anchor.
    pub segment_barrier: f64,
    pub starts_converging_here: usize,
    pub at_search_box_boundary: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AmbiguityProbeReport {
    pub reference: Vec<NamedValue>,
    pub starts_requested: usize,
    /// Starts rejected for being inside `min_separation` of the anchor (not run).
    pub starts_too_close: usize,
    pub starts_run: usize,
    pub converged_to_reference: usize,
    pub converged_elsewhere_not_equivalent: usize,
    /// Stopped away from the reference, outside the equivalence region, at a point whose
    /// gradient is below the stationarity threshold although the strict gradient tolerance was not
    /// met (a finite-difference noise floor): a local minimum of the discrepancy, not an
    /// alternative and not an iteration-limited stall.
    #[serde(default)]
    pub stationary_non_equivalent: usize,
    pub not_converged: usize,
    pub failed: usize,
    /// `not_converged` split by why the inner minimizer stopped (`max_iterations`,
    /// `line_search_failed`, `damping_exhausted`). Sums to `not_converged`.
    #[serde(default)]
    pub not_converged_by_reason: BTreeMap<String, usize>,
    /// The inner minimizer that ran every start.
    #[serde(default)]
    pub solver: ProbeSolver,
    /// One entry per drawn start, in Sobol' order: what it did, so recall can be audited start by
    /// start instead of read off the totals.
    #[serde(default)]
    pub starts: Vec<StartOutcome>,
    pub candidates: Vec<AlternativeCandidate>,
    pub discrepancy_tolerance: f64,
    pub interpretation: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StartOutcomeKind {
    /// Inside `min_separation` of the anchor; not run.
    TooClose,
    /// The objective errored at the start point.
    Failed,
    /// Stopped outside the equivalence region without meeting the gradient criterion.
    NotConverged,
    ConvergedToReference,
    /// Converged away from the reference to a point that is not observationally equivalent.
    ConvergedNonEquivalent,
    /// Stopped at a stationary point (small gradient) that is not observationally equivalent,
    /// without meeting the strict gradient tolerance.
    StationaryNonEquivalent,
    /// Reached an equivalent point away from the reference (an alternative-solution candidate).
    EquivalentAlternative,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartOutcome {
    /// Index into the scrambled Sobol' sequence the start was drawn from.
    pub sobol_index: u64,
    pub outcome: StartOutcomeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_reason: Option<String>,
    /// RMS standardized discrepancy at the point the minimizer stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_rms: Option<f64>,
    /// Max-norm of the (projected) gradient of the minimized sum of squares where it stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_gradient_max_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluations: Option<usize>,
}

/// The expected-design (eta-zero) result at one point, for comparison with the fitted-point
/// realized-data result. Disagreement is not an implementation error: they are different operators
/// at different points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DesignComparisonPoint {
    pub point: String,
    pub state: IdentifiabilityState,
    pub numerical_rank: Option<usize>,
    pub null_dimension: Option<usize>,
    pub weak_dimension: Option<usize>,
    pub null_combinations: Vec<Combination>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CoordinateDisplacement {
    pub coordinate: String,
    pub start_chart: f64,
    pub fitted_chart: f64,
    /// `fitted - start` in the model's own chart coordinate.
    pub chart_displacement: f64,
    pub start_natural: f64,
    pub fitted_natural: f64,
    /// Whether the estimate ran to a boundary of its domain by the request's declared rule.
    pub boundary_running: bool,
    /// The coordinate's component of the displacement's projection onto the null/weak subspace
    /// (the fixed-effect part of the deficient subspace of the fitted-point operator).
    pub deficient_component: f64,
    /// Set only when the coordinate ran to a boundary *and* the displacement's squared fraction in
    /// the deficient subspace reaches the declared threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FixedEffectMembership {
    pub parameter: String,
    /// Squared share of this coordinate's axis inside the null or weak subspace.
    pub deficient_membership: f64,
}

/// A random effect acting on a fixed effect that is itself null or weakly informed: the effect's
/// variance is then not identified on its own, because the population location it varies around
/// is not pinned down (issue #61, from the #249 ridge). A structural flag from the model's own
/// individual-parameter expressions, never inferred from names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RandomEffectFlag {
    pub random_effect: String,
    /// The fixed-effect coordinates this random effect acts on, with their deficient membership.
    pub fixed_effects: Vec<FixedEffectMembership>,
    /// The effect's own variance coordinate and its deficient membership, when the assessed
    /// operator includes covariance coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_coordinate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variance_deficient_membership: Option<f64>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProbePoint {
    pub step: f64,
    pub status: Status,
    /// Population objective minus its value at the fitted point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_change: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionalProbeReport {
    pub direction_index: usize,
    pub class: DirectionClass,
    pub eigenvalue: f64,
    /// The unit chart direction actually stepped along: the fixed-effect components of the
    /// operator's eigenvector, renormalized. Residual and covariance parameters stay at their
    /// fitted values (a slice, not a profile).
    pub fixed_effect_direction: Vec<ParameterLoading>,
    pub points: Vec<DirectionalProbePoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PostFitAssessment {
    pub expected_design_at_start: Option<DesignComparisonPoint>,
    pub expected_design_at_fitted: Option<DesignComparisonPoint>,
    pub comparison_note: String,
    pub displacement: Vec<CoordinateDisplacement>,
    /// Squared fraction of the fixed-effect displacement inside the fixed-effect projection of the
    /// fitted-point operator's null and weak subspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displacement_alignment: Option<f64>,
    /// Endpoint/record-state/subject attribution of the *expected* information at the fitted
    /// point, projected onto the fixed-effect part of the fitted operator's null and weak
    /// subspaces. The observed Hessian has no additive per-record decomposition of its own.
    pub endpoint_attribution: Vec<SubspaceContributions>,
    pub attribution_note: String,
    pub directional_probes: Vec<DirectionalProbeReport>,
    pub limitations: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denominators {
    pub points_requested: usize,
    pub points_assessed: usize,
    pub points_failed: usize,
    pub points_indeterminate: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IdentifiabilityReport {
    pub schema_version: String,
    pub mode: AssessmentMode,
    /// The most informative state across tested points; see `points` for each point's own state.
    pub state: IdentifiabilityState,
    pub status: Status,
    pub lineage: Lineage,
    pub operator: OperatorDeclaration,
    pub thresholds: ThresholdSpec,
    pub denominators: Denominators,
    pub points: Vec<PointAssessment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub robustness: Option<RobustnessAssessment>,
    /// Present in `post_fit` mode when the start point is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_fit: Option<PostFitAssessment>,
    /// Random effects whose fixed-effect parameters are null or weakly informed at the anchor.
    #[serde(default)]
    pub random_effect_flags: Vec<RandomEffectFlag>,
    /// Absent when the bounded alternative-solution probe was not requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity_probe: Option<AmbiguityProbeReport>,
    /// The pathway-overlap check of every FREM trajectory that declares both a structural and a
    /// covariance pathway (issue #216), at the anchor point, as a fit runs it before it starts
    /// (`mantra_information::pathway_overlap`); absent when the model has none. A null makes the
    /// report `locally_unidentifiable_under_design`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_overlap: Option<mantra_information::PathwayOverlapCheck>,
    #[serde(default)]
    pub diagnostics: Vec<Diagnostic>,
    /// Generated from the selected operator and the paths actually exercised.
    pub limitations: Vec<String>,
}
