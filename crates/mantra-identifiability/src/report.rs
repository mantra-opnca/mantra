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

use crate::request::{AssessmentMode, ThresholdSpec};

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
    #[serde(default)]
    pub diagnostics: Vec<Diagnostic>,
    /// Generated from the selected operator and the paths actually exercised.
    pub limitations: Vec<String>,
}
