//! Empirical Bayes Estimates (EBE), shrinkage, residual diagnostics, NPDE, and geometry-informed
//! diagnostics.
//!
//! Provides:
//! - Exact closed-form and FOCE/Laplace-linearized residuals: `PRED`, `IPRED`, `RES`, `IRES`, `WRES`,
//!   `IWRES`, `CWRES`.
//! - Simulation-based decorrelated `NPDE` (Normalized Prediction Distribution Errors) with
//!   reproducible keyed PRNG streams.
//! - Parameter-level and empirical-Bayes individual $\eta$-shrinkage and residual $\epsilon$-shrinkage.
//! - Geometry-informed diagnostics: individual information-weighted distance $d_{\text{info}}^2 = \hat{\eta}^T I(\hat{\eta}) \hat{\eta}$,
//!   Riemannian leverage / projection $h_{jj}$, and scale-invariant geodesic residuals.
//! - Full schema serialization (`mantra.diagnostics-report/v1alpha2`) and declared scientific provenance.
//!
//! A quantity the model does not define is named in the report's `unavailable_sections` (or, for
//! some records only, `unavailable_residuals`) with the reason and, where one exists, the command
//! that reports it (issue #512). It never takes the rest of the report with it, and it is never
//! written as a number that was not computed.
mod availability;
mod frem;
mod joined;
mod mixture;
mod normal_scores;
mod npde;
mod residuals;
mod scored_together;
mod sections;
mod shrinkage;
mod single_level;
mod structured;
#[cfg(test)]
mod tests;
mod units;
mod whitening;

use mantra_types::{SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::PredictionRecordState;

pub use frem::{FremConditionalPrior, FremDiagnostics, FremSubjectDiagnostic};
pub use mixture::{MixtureClassDiagnostics, MixtureDiagnostics};
pub use normal_scores::{refined_standard_normal_quantile, standard_normal_quantile};
pub use scored_together::{
    GeometricDistanceDiagnostics, HiddenChainDiagnostics, InnovationDiagnostics, SubjectInnovation,
};
pub use sections::{
    DiagnosticsSection, EvaluationFailures, SubjectEvaluationFailure, UnavailableSection,
};
pub use single_level::compute_population_diagnostics;
pub use structured::{
    compute_population_diagnostics_for_group_block, compute_population_diagnostics_for_group_chain,
    compute_population_diagnostics_for_group_occasion_block,
    compute_population_diagnostics_for_occasion_block,
};

pub const DIAGNOSTICS_REPORT_SCHEMA: &str = "mantra.diagnostics-report/v1alpha2";

/// Options controlling diagnostic computations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticsConfig {
    /// Number of Monte Carlo simulation replicates per subject for NPDE calculation (e.g. 500 or 1000).
    /// If 0, NPDE simulation is skipped.
    pub npde_replicates: usize,
    /// Base seed for deterministic NPDE simulation streams.
    pub npde_seed: Option<u64>,
    /// Optional toggle for SHASH latent manifold diagnostics (sample skewness, kurtosis, and Sinh-Arcsinh deformation).
    /// If `None`, automatically enabled when subject count >= 10.
    /// If `Some(true)`, forces execution even when N < 10 (opt-in).
    /// If `Some(false)`, disables execution even when N >= 10 (opt-out).
    pub enable_shash: Option<bool>,
}

impl Default for DiagnosticsConfig {
    fn default() -> Self {
        Self {
            npde_replicates: 0,
            npde_seed: Some(20260901),
            enable_shash: None,
        }
    }
}

/// Declares the statistical formulas, linearization points, NPDE simulation settings,
/// and geometric metric definitions behind a diagnostics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticsProvenance {
    pub cwres_linearization: String,
    pub npde_replicates: Option<usize>,
    pub npde_seed: Option<u64>,
    pub shrinkage_definition: String,
    pub geometry_metric: String,
    /// The definitions behind the generalized residuals (Pearson variance, deviance, geodesic/KL,
    /// randomized PIT); `None` where the report computes no residuals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_definitions: Option<String>,
}

/// A residual that could not be produced for some records, with the reason. Never a silent `None`
/// or a substituted number: the affected records carry `None` and are counted here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnavailableResidual {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    /// `dev_res`, `geodesic_residual`, `pit`, `variance` (an exact variance that fell back to the
    /// inverse Fisher weight), `cwres` (a subject whose `V = J Omega J^T + Sigma` is not positive
    /// definite to working precision) or `npde` (a simulated covariance that is not).
    pub residual: String,
    pub reason: String,
    pub affected_records: usize,
}

/// A residual record for a single observation or non-observation event row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResidualRecord {
    pub subject: SubjectId,
    pub time: f64,
    pub source_row: usize,
    /// The endpoint this record was observed on; populated only for multi-endpoint models
    /// (issue #46), so single-endpoint reports are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<SemanticId>,
    pub record_state: PredictionRecordState,
    pub observation: Option<f64>,
    pub pred: Option<f64>,
    pub ipred: Option<f64>,
    pub res: Option<f64>,
    pub ires: Option<f64>,
    pub wres: Option<f64>,
    pub iwres: Option<f64>,
    pub cwres: Option<f64>,
    /// The conditional population prediction (issue #439): the first-order linearization of the
    /// individual prediction about the conditional mode, read at `eta = 0`, `IPRED - J eta_hat`
    /// with `J = dE[Y]/d eta` at the mode, on the scale of `pred`/`ipred` (`E[Y]` of the
    /// endpoint's law). The quantity CWRES is centred on; never NONMEM's CPRED. Observed records
    /// only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpred: Option<f64>,
    /// A censored record's limits (issue #439): `lloq` alone below, `uloq` alone above, both for
    /// an interval, as the record declares them. Absent on every other state, so a report with
    /// no censored record is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lloq: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uloq: Option<f64>,
    pub pde: Option<f64>,
    pub npde: Option<f64>,
    pub geometric_leverage: Option<f64>,
    /// `sign(y - IPRED) sqrt(2 KL(p_y || p_IPRED))`, where `p_y` is the member of the endpoint's
    /// family whose mean is `y` (the point mass at `y` on the edge of a discrete support).
    pub geodesic_residual: Option<f64>,
    /// Deviance residual `sign(y - IPRED) sqrt(2 [ell(y | y) - ell(y | IPRED)])`, residual
    /// parameters held at their fitted values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dev_res: Option<f64>,
    /// Discrete endpoints only: the conditional probability-integral-transform interval
    /// `[F(y-), F(y)]` given the EBEs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pit_lower: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pit_upper: Option<f64>,
    /// Randomized PIT `u ~ U(F(y-), F(y))` and its normal score `Phi^{-1}(u)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpit_normal: Option<f64>,
}

/// Per-parameter $\eta$-shrinkage diagnostic for a random effect. A spread needs two evaluated
/// subjects and a mean one: with fewer, the number is `NaN` (`null` in JSON), never a shrinkage of
/// 100% that no data showed (issue #512).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EtaShrinkage {
    pub name: String,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_shrinkage_fraction: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_shrinkage_percent: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub var_shrinkage_fraction: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub var_shrinkage_percent: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub empirical_mean: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub empirical_sd: f64,
    pub population_sd: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub mean_individual_shrinkage_percent: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_skewness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_excess_kurtosis: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_epsilon: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_delta: Option<f64>,
    /// The fitted SHASH location and scale, where the SHASH fit ran (see
    /// `ShashEbeDiagnostic::shash_location`): with epsilon and delta, the fitted density.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_location: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_deviance: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_p_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_score_statistic: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_score_p_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_score_rejects_gaussian: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_decision_test: Option<crate::variability::ShashDecisionTest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_optimization_status: Option<crate::variability::ShashOptimizationStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_optimizer_iterations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_optimizer_evaluations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_epsilon_standard_error: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_delta_standard_error: Option<f64>,
    /// Retains a failed SHASH diagnostic in the report instead of silently dropping it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_failure: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shash_classification: Option<String>,
}

/// A number that is `NaN` where it was not computed, which JSON writes as `null`: read back as
/// `NaN`, so a report that says "not computed" round-trips (found under issue #50, where an
/// occasion-aware fit's diagnostics, which run no residual pass, could not be read back).
pub(crate) fn number_or_null_as_nan<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<f64, D::Error> {
    Option::<f64>::deserialize(deserializer).map(|value| value.unwrap_or(f64::NAN))
}

/// Population-level residual ($\epsilon$) shrinkage diagnostic. The three spreads are `NaN`
/// (`null` in JSON) where fewer than two weighted residuals exist to take a spread of.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EpsilonShrinkage {
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_shrinkage_fraction: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_shrinkage_percent: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_iwres: f64,
    pub sd_npde: Option<f64>,
    pub observation_count: usize,
    /// Per-endpoint IWRES spread and shrinkage; empty for single-endpoint models (issue #46). The
    /// pooled fields above mix endpoints with different error models, so multi-endpoint reports
    /// should be read through this breakdown.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_endpoint: Vec<EndpointEpsilonShrinkage>,
}

/// One endpoint's residual ($\epsilon$) shrinkage diagnostic (issue #46).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EndpointEpsilonShrinkage {
    pub endpoint: SemanticId,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_shrinkage_percent: f64,
    #[serde(deserialize_with = "number_or_null_as_nan")]
    #[schemars(with = "Option<f64>")]
    pub sd_iwres: f64,
    pub observation_count: usize,
}

/// A named individual parameter value for a subject.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectIndividualParameter {
    pub name: String,
    pub value: f64,
}

/// One declared random-effect transform's raw/transformed pair for one subject (issue #110).
/// `raw_z` duplicates `SubjectDiagnostic.eta[effect_index]` — `eta` already carries the raw,
/// still-Gaussian pre-transform latent unchanged by this feature (see
/// `mantra_model::ExecutableModelPlan::random_effect_transforms`'s own doc comment) — but is
/// repeated here so a reader doesn't have to cross-reference `effect_index` to interpret
/// `transformed_value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectTransformedEta {
    pub declaration: String,
    pub effect: String,
    pub raw_z: f64,
    pub transformed_value: f64,
}

/// Subject-level empirical Bayes estimates and geometry diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubjectDiagnostic {
    pub subject: SubjectId,
    pub eta: Vec<f64>,
    pub eta_standard_errors: Vec<f64>,
    pub individual_parameters: Vec<SubjectIndividualParameter>,
    pub individual_shrinkage_percent: Vec<f64>,
    /// `None` where no observed record informs the random effects, so there is no information to
    /// measure a distance in.
    pub information_distance: Option<f64>,
    pub mean_leverage: Option<f64>,
    /// One entry per declared `random_effect_transforms` declaration (issue #110). Empty for
    /// every model that doesn't declare one, including every pre-existing fixture — same
    /// zero-cost-when-unused precedent as `iov_lumped_groups` below.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transformed_etas: Vec<SubjectTransformedEta>,
}

/// The shrinkage of one group tier's effects, of a plan with several tiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupTierShrinkage {
    /// The covariate that names the tier's groups.
    pub covariate: SemanticId,
    pub shrinkage: crate::group_diagnostics::GroupPopulationDiagnostics,
}

/// Complete population diagnostics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PopulationDiagnostics {
    pub schema_version: String,
    pub model_id: String,
    pub model_hash: String,
    pub eta_shrinkage: Vec<EtaShrinkage>,
    pub epsilon_shrinkage: EpsilonShrinkage,
    pub subjects: Vec<SubjectDiagnostic>,
    pub residuals: Vec<ResidualRecord>,
    pub provenance: DiagnosticsProvenance,
    /// Residuals that could not be produced for some records, and why (issue #67).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable_residuals: Vec<UnavailableResidual>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variability: Vec<crate::variability::ParameterVariabilityDiagnostic>,
    /// Effects whose spread on a parameter's natural scale is not reported, and why (issue #508).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable_variability: Vec<crate::effect_variability::UnavailableParameterVariability>,
    /// Whole sections this model does not define, each with the reason and, where one exists, the
    /// command that reports the quantity (issue #512). Absent where every section was computed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unavailable_sections: Vec<UnavailableSection>,
    /// The subjects the evaluation or this report could not compute, in the denominator. Every
    /// other section is over the evaluated subjects. Absent where none failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_failures: Option<EvaluationFailures>,
    /// The hidden chains' decodings and forward pseudo-residuals, for a model with a
    /// `hidden_markov_likelihood` endpoint (issue #512).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_chains: Option<HiddenChainDiagnostics>,
    /// One entry per `geometric_distance` endpoint: distances and probability transforms.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometric_distance: Vec<GeometricDistanceDiagnostics>,
    /// The Kalman filter's one-step prediction errors, for a model with process noise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub innovations: Option<InnovationDiagnostics>,
    /// What each subject's covariates say of its random effects, for a baseline FREM model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frem: Option<FremDiagnostics>,
    /// The posterior class probabilities and each class's report, for a population mixture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mixture: Option<MixtureDiagnostics>,
    /// Occasion-level kappa shrinkage/EBE diagnostics (issue #52 Stage 4). `None` means the model
    /// has no occasion-level block at all — structurally inapplicable, not "computed and empty."
    /// `Some(report)` with an empty inner `report.kappa_shrinkage` means an occasion block exists
    /// but the request's candidate list was empty, a legal if unhelpful request
    /// (`crate::occasion_diagnostics::compute_occasion_population_diagnostics`'s own documented
    /// behavior). These two facts are never conflated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_shrinkage: Option<crate::occasion_diagnostics::OccasionPopulationDiagnostics>,
    /// Group-level kappa shrinkage/EBE diagnostics (issue #81 axis 1 item C, phase C-xv). `None`
    /// means the model has no group-level block at all — structurally inapplicable, the same
    /// contract `kappa_shrinkage` documents for the occasion tier. Populated alongside
    /// `kappa_shrinkage` (both `Some`) for a group+occasion model — the two tiers' shrinkage
    /// reports are independent sibling sections, not merged into one shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_group_shrinkage: Option<crate::group_diagnostics::GroupPopulationDiagnostics>,
    /// For a plan with nested group tiers (issue #512), the report `kappa_group_shrinkage` gives a
    /// plan with one, for each tier in the model's order; empty for every other plan.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group_tier_shrinkage: Vec<GroupTierShrinkage>,
    /// Whether the sections of the subject's own effects and of the records were computed. `true`
    /// in every report written since issue #512; `false` in an older one of an occasion-level model,
    /// whose `eta_shrinkage`, `residuals`, `subjects`, `variability` and `epsilon_shrinkage` are
    /// placeholders. A report without the field is an older one of a plan that has only
    /// subject-level effects, where they were always computed.
    #[serde(default = "default_true")]
    pub eta_level_diagnostics_computed: bool,
    /// Where a relation between effects (issue #98) holds a dependent effect latent: each
    /// subject's `eta` and the shrinkage table's standard deviations are the latent effect's (the
    /// shrinkage fractions are the declared effect's too), and the declared effect is `read_scale`
    /// times it. Absent for every model without one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub latent_effects: Vec<crate::LatentEffectScale>,
    /// Presentational-only grouping of `iov_lumped` (issue #183) group etas by declaration
    /// (issue #183 round 3, RQ-d light approach): each entry names one declaration's ordered
    /// group eta names, so a caller can present "occasion group 1/2/3 of CL_i" instead of N
    /// unrelated named etas. Empty for a model with no `iov_lumped` declarations. Every named eta
    /// already has its own ordinary entry in `eta_shrinkage`/`subjects[].etas` — this adds no new
    /// statistics or provenance concept: a never-realized group's eta simply shows high shrinkage
    /// toward its prior there, exactly like any other uninformed eta.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iov_lumped_groups: Vec<IovLumpedGroupDiagnostic>,
    /// The events the model's own rules generated at the modes `subjects` lists (issue #194).
    /// Written by `mantra diagnostics`; absent for a model without `model_events`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_events: Option<crate::model_events::ModelEventSummary>,
    /// The records a declared exclusion took out before the evaluation (issue #312). Written by
    /// `mantra diagnostics --exclude-zero-variance-records`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_variance_exclusion: Option<crate::zero_variance::ZeroVarianceExclusion>,
}

/// One `iov_lumped` declaration's group etas, in occasion-group order, for `PopulationDiagnostics
/// ::iov_lumped_groups` (issue #183 round 3). Purely a cross-reference into the ordinary
/// `eta_shrinkage`/per-subject eta entries this declaration's etas already appear in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IovLumpedGroupDiagnostic {
    pub declaration: String,
    pub parameter: String,
    pub rule: mantra_model::OccasionRule,
    pub max_groups: usize,
    /// `group_eta_names[g]` is the eta name active for occasion group `g` (0-indexed); look it up
    /// in `eta_shrinkage`/`subjects[].etas` by name for that group's own reported statistics.
    pub group_eta_names: Vec<String>,
}

fn default_true() -> bool {
    true
}
