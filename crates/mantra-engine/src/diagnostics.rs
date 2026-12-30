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
use mantra_types::math;

use super::{
    cholesky, normal_cdf, simulate_subject_predictions, simulate_subject_stochastic,
    solve_cholesky, solve_cholesky_forward_substitution, PopulationEvaluation,
    PredictionRecordState, PredictionSensitivity, SimulationConfig,
};
use crate::iov_lumped;
use crate::observation_law::{ObservationLaw, Support};
use crate::observation_moments::ObservationVariance;
use crate::rng::KeyedRng;
use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy, ResidualError, RuntimePolicy};
use mantra_types::{MantraError, Result, SemanticId, SubjectId};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const DIAGNOSTICS_REPORT_SCHEMA: &str = "mantra.diagnostics-report/v1alpha2";

/// Dispatches to the masked-eta sibling for a model with one or more `iov_lumped` declarations
/// (issue #183 RQ-d), otherwise the ordinary first-order-only `simulate_subject_with_
/// sensitivities` — the same dispatch idiom `mantra-information`'s own `subject_sensitivities`
/// uses for the `rtr`-gap fix, applied here so `compute_population_diagnostics`'s CWRES/IWRES
/// computation (the only remaining unmasked call in this function) also reaches an `iov_lumped`
/// model.
fn subject_sensitivities(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    eta: &[f64],
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<Vec<PredictionSensitivity>> {
    if model.iov_lumped.is_empty() {
        // Issue #425: through the subject's kernel program where it has one, bit for bit.
        crate::kernel_program::simulate_subject_with_sensitivities(
            model,
            subject,
            eta,
            generic_ode_solver,
        )
    } else {
        iov_lumped::simulate_subject_with_iov_lumped_sensitivities(model, subject, eta)
    }
}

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

/// Per-parameter $\eta$-shrinkage diagnostic for a random effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EtaShrinkage {
    pub name: String,
    pub sd_shrinkage_fraction: f64,
    pub sd_shrinkage_percent: f64,
    pub var_shrinkage_fraction: f64,
    pub var_shrinkage_percent: f64,
    pub empirical_mean: f64,
    pub empirical_sd: f64,
    pub population_sd: f64,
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
/// (`null` in JSON) where no residual pass ran (`observation_count: 0`).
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
    pub sd_shrinkage_percent: f64,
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
    pub information_distance: f64,
    pub mean_leverage: Option<f64>,
    /// One entry per declared `random_effect_transforms` declaration (issue #110). Empty for
    /// every model that doesn't declare one, including every pre-existing fixture — same
    /// zero-cost-when-unused precedent as `iov_lumped_groups` below.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transformed_etas: Vec<SubjectTransformedEta>,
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
    /// `false` only for an occasion-level model (issue #52 Stage 4):
    /// `eta_shrinkage`/`residuals`/`subjects`/`variability`/`epsilon_shrinkage` are not computed
    /// (empty/placeholder), never fabricated as real zeros. Defaults to `true` so every historical
    /// (pre-Stage-4) report — always eta-only — deserializes as "computed", matching what it
    /// always was.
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

/// The standard normal quantile to full double precision: Acklam's approximation
/// ([`standard_normal_quantile`]) and one Halley step on `Phi`, in the lower tail where
/// `Phi(x) - p` keeps its digits. The one full-precision normal quantile (issue #348: the chain
/// diagnostics' normal scores and a population prior's elicited interval).
pub fn refined_standard_normal_quantile(p: f64) -> f64 {
    if p > 0.5 {
        return -refined_standard_normal_quantile(1.0 - p);
    }
    let x = standard_normal_quantile(p);
    let phi = mantra_types::math::exp(mantra_model::special::ln_ndtr(x));
    let e = phi - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * mantra_types::math::exp(0.5 * x * x);
    x - u / (1.0 + 0.5 * x * u)
}

/// Computes inverse standard normal cumulative distribution function (Acklam's algorithm).
pub fn standard_normal_quantile(p: f64) -> f64 {
    let p_clamped = p.clamp(1e-15, 1.0 - 1e-15);

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];

    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];

    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];

    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p_clamped < P_LOW {
        let q = (-2.0 * math::ln(p_clamped)).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        num / den
    } else if p_clamped <= P_HIGH {
        let q = p_clamped - 0.5;
        let r = q * q;
        let num = ((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5];
        let den = (((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4];
        let num_full = num * q;
        let den_full = den * r + 1.0;
        num_full / den_full
    } else {
        let q = (-2.0 * math::ln(1.0 - p_clamped)).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    }
}

/// The Cholesky whitening `r -> L^{-1} r` of a covariance `V = L L^T`, factored on the correlation
/// scale: `V = S C S` with `S = diag(sqrt(V_ii))` and `C = L_c L_c^T`, so `L = S L_c` and
/// `L^{-1} r = L_c^{-1} (S^{-1} r)`. That is the vector the Cholesky factor of `V` itself gives;
/// factoring `C` makes it, and the positive-definiteness test, independent of the units of the
/// data.
///
/// Nothing is added to `V` (issue #277: CWRES used to add an absolute `1e-12` to every diagonal and
/// NPDE `1e-10`, which replaced the answer on small-scale data and turned a singular covariance
/// into a number). A covariance that is not positive definite to working precision is an error
/// for the caller to report as an unavailable residual. The test is on the pivots of `C`, each the
/// fraction of a record's variance not explained by the records before it: at or below
/// [`Self::MIN_PIVOT`] the pivot's own rounding error (about `1e-15`) leaves the whitened vector
/// fewer than about five correct digits, and a pivot that is zero in exact arithmetic can round
/// to either side of any smaller threshold.
struct CovarianceWhitening {
    standard_deviations: Vec<f64>,
    correlation_lower: Vec<Vec<f64>>,
}

impl CovarianceWhitening {
    /// A demand for digits on top of `mantra_model::cholesky`'s own test, which is the same
    /// quantity (a pivot as a fraction of its diagonal entry, here one) against
    /// `CHOLESKY_RELATIVE_PIVOT_FLOOR` (issue #278).
    const MIN_PIVOT: f64 = 1e-10;
    const _STRICTER_THAN_THE_FACTORIZATION: () =
        assert!(Self::MIN_PIVOT > mantra_model::CHOLESKY_RELATIVE_PIVOT_FLOOR);

    fn new(covariance: &[Vec<f64>], name: &str) -> Result<Self> {
        let n = covariance.len();
        let mut standard_deviations = Vec::with_capacity(n);
        for (i, row) in covariance.iter().enumerate() {
            let variance = row[i];
            if !variance.is_finite() || variance <= 0.0 {
                return Err(MantraError::Numerical(format!(
                    "{name} is not positive definite: variance {variance:e} at observation {i}"
                )));
            }
            standard_deviations.push(variance.sqrt());
        }
        let correlation: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            1.0
                        } else {
                            covariance[i][j] / (standard_deviations[i] * standard_deviations[j])
                        }
                    })
                    .collect()
            })
            .collect();
        let not_positive_definite = || {
            MantraError::Numerical(format!(
                "{name} is not positive definite to working precision"
            ))
        };
        let correlation_lower = cholesky(&correlation).map_err(|_| not_positive_definite())?;
        if (0..n).any(|i| correlation_lower[i][i].powi(2) <= Self::MIN_PIVOT) {
            return Err(not_positive_definite());
        }
        Ok(Self {
            standard_deviations,
            correlation_lower,
        })
    }

    fn whiten(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let scaled: Vec<f64> = vector
            .iter()
            .zip(&self.standard_deviations)
            .map(|(value, sd)| value / sd)
            .collect();
        solve_cholesky_forward_substitution(&self.correlation_lower, &scaled)
    }
}

/// Solves $V = L L^T$ where $V = J \Omega J^T + \Sigma$, and computes $\text{CWRES} = L^{-1} r$.
/// An error means `V` is not positive definite to working precision.
#[allow(clippy::needless_range_loop)]
fn compute_cwres_vector(
    y_observed: &[f64],
    ipred_observed: &[f64],
    sensitivities_observed: &[Vec<f64>],
    eta_hat: &[f64],
    omega: &[Vec<f64>],
    residual_variances: &[f64],
) -> Result<Vec<f64>> {
    let n = y_observed.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let q = eta_hat.len();

    // r = y - IPRED + J * eta_hat
    let mut r = vec![0.0; n];
    for i in 0..n {
        let mut j_eta = 0.0;
        for k in 0..q {
            j_eta += sensitivities_observed[i][k] * eta_hat[k];
        }
        r[i] = y_observed[i] - ipred_observed[i] + j_eta;
    }

    // V = J * Omega * J^T + Sigma
    let mut v = vec![vec![0.0; n]; n];
    // intermediate: JO = J * Omega (shape n x q)
    let mut jo = vec![vec![0.0; q]; n];
    for i in 0..n {
        for k in 0..q {
            let mut sum = 0.0;
            for l in 0..q {
                sum += sensitivities_observed[i][l] * omega[l][k];
            }
            jo[i][k] = sum;
        }
    }

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..q {
                sum += jo[i][k] * sensitivities_observed[j][k];
            }
            if i == j {
                sum += residual_variances[i];
            }
            v[i][j] = sum;
        }
    }

    // CWRES = L^{-1} r. Nothing is added to V: a V that cannot be factored is the caller's to
    // report, not a number.
    CovarianceWhitening::new(&v, "V = J Omega J^T + Sigma")?.whiten(&r)
}

/// Declared definitions of the generalized residuals (issue #67), carried in report provenance.
const RESIDUAL_DEFINITIONS: &str = "wres/iwres = (y - E[Y]) / sqrt(Var[Y]) with Var[Y] the exact variance of the endpoint's law (enumerated for discrete laws, integrated for continuous ones), not the inverse Fisher weight; \
dev_res = sign(y - IPRED) sqrt(2 [ell(y | y) - ell(y | IPRED)]) with ell(y | y) the log-likelihood of the member of the family whose mean is y (the point mass at y on the edge of a discrete support) and every residual parameter held at its fitted value; \
geodesic_residual = sign(y - IPRED) sqrt(2 KL(p_y || p_IPRED)) with p_y that same mean-matched member; \
for a Gaussian error kind both equal (y - IPRED) / sd (a log-normal one on the log scale); \
discrete endpoints: pit = [F(y-), F(y)] given the EBEs, rpit = u ~ U(F(y-), F(y)) (keyed by subject and source row), rpit_normal = Phi^{-1}(u); \
npde on a discrete endpoint uses randomized ranks (u ~ U over the ties) on the raw simulated values, with no cross-record Gaussian decorrelation";

/// Residuals that could not be produced, keyed by endpoint and residual name.
#[derive(Default)]
struct UnavailableNotes {
    entries: std::collections::BTreeMap<(usize, String), (String, usize)>,
    endpoints: Vec<Option<SemanticId>>,
}

impl UnavailableNotes {
    fn note(&mut self, endpoint: usize, residual: &str, reason: String) {
        self.entries
            .entry((endpoint, residual.to_string()))
            .and_modify(|(_, count)| *count += 1)
            .or_insert((reason, 1));
    }

    fn into_report(self) -> Vec<UnavailableResidual> {
        self.entries
            .into_iter()
            .map(
                |((endpoint, residual), (reason, affected_records))| UnavailableResidual {
                    endpoint: self.endpoints.get(endpoint).cloned().flatten(),
                    residual,
                    reason,
                    affected_records,
                },
            )
            .collect()
    }
}

/// Why a record at zero residual variance has no weighted residual (issue #312).
const ZERO_VARIANCE_NOTE: &str = "zero_residual_variance: the record's residual variance is zero \
at this prediction, so it has no weighted residual (issue #312)";

/// The variance of `Y | pred` for a record, from the one observation-moment reader
/// ([`crate::observation_moments::observation_moments`], issue #488). Library, mixed, lag and
/// user-defined likelihoods use the exact law's variance: the inverse Fisher weight is the variance
/// only where the prediction binds a location parameter (a gamma bound by its rate is not one). The
/// fallback is reported, not silent.
fn record_variance(
    residual: &ResidualError,
    pred: f64,
    record: &mantra_model::LikelihoodRecord<'_>,
    endpoint: usize,
    notes: &mut UnavailableNotes,
) -> f64 {
    match crate::observation_moments::observation_moments(residual, pred, record).variance {
        ObservationVariance::Exact(v) => v,
        ObservationVariance::Working { value, reason } => {
            notes.note(
                endpoint,
                "variance",
                format!("fell back to the inverse Fisher weight: {reason}"),
            );
            value
        }
    }
}

/// Why a likelihood scored with its subject has none of this report's residuals.
fn no_record_residual(kind: &str) -> &'static str {
    if kind.starts_with("geometric") {
        "IWRES, CWRES, NPDE and epsilon shrinkage divide a record's vertical residual by its \
         standard deviation, and this law measures a record by its shortest distance to the whole \
         curve; `mantra geometric-residuals` reports that distance and the probability transform"
    } else {
        "IWRES, CWRES, NPDE and epsilon shrinkage are defined per record, and a record's residual \
         under a latent chain depends on the smoothed state posterior, which `mantra decode` \
         reports (state probabilities, the Viterbi path and forward pseudo-residuals)"
    }
}

/// The generalized residuals of one observed record.
#[derive(Default)]
struct GeneralizedResiduals {
    dev_res: Option<f64>,
    geodesic: Option<f64>,
    pit: Option<(f64, f64, f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn generalized_residuals(
    residual: &ResidualError,
    ipred_raw: f64,
    ipred: f64,
    y: f64,
    record: &mantra_model::LikelihoodRecord<'_>,
    endpoint: usize,
    keyed: (u64, &SubjectId, usize),
    notes: &mut UnavailableNotes,
) -> GeneralizedResiduals {
    let mut out = GeneralizedResiduals::default();
    let sign = if y >= ipred { 1.0 } else { -1.0 };
    match residual {
        ResidualError::Custom(custom) => {
            if matches!(
                custom.family,
                mantra_model::LikelihoodFamily::HiddenMarkovLikelihood
                    | mantra_model::LikelihoodFamily::HiddenMarkovMember
                    | mantra_model::LikelihoodFamily::GeometricDistance
            ) || custom.aggregate.is_some()
            {
                return out;
            }
            let law = ObservationLaw::at_record(residual, ipred_raw, record);
            match law.unit_deviance(y) {
                Ok(d) => out.dev_res = Some(sign * d.sqrt()),
                Err(reason) => notes.note(endpoint, "dev_res", reason),
            }
            match law.twice_kl(y) {
                Ok(d) => out.geodesic = Some(sign * d.sqrt()),
                Err(reason) => notes.note(endpoint, "geodesic_residual", reason),
            }
            let support = law.support();
            if let Err(reason) = &support {
                notes.note(endpoint, "pit", reason.clone());
            }
            if support == Ok(Support::Discrete) {
                match law.pit_interval(y) {
                    Ok((lower, upper)) => {
                        let mut rng = KeyedRng::new(
                            keyed.0,
                            None,
                            0,
                            &keyed.1 .0,
                            &format!("pit:{}", keyed.2),
                        );
                        let u = lower + rng.sample_uniform() * (upper - lower);
                        out.pit = Some((lower, upper, u, standard_normal_quantile(u)));
                    }
                    Err(reason) => notes.note(endpoint, "pit", reason),
                }
            }
        }
        ResidualError::LogNormal { sigma_log } => {
            if y > 0.0 && ipred > 0.0 && *sigma_log > 0.0 {
                let z = (math::ln(y) - math::ln(ipred)) / sigma_log;
                out.dev_res = Some(z);
                out.geodesic = Some(z);
            } else {
                notes.note(
                    endpoint,
                    "dev_res",
                    "log-normal residual needs y > 0 and IPRED > 0".into(),
                );
            }
        }
        gaussian => {
            let sd = gaussian.variance_for_record(ipred_raw, record).sqrt();
            if sd > 0.0 {
                let z = (y - ipred) / sd;
                out.dev_res = Some(z);
                out.geodesic = Some(z);
            }
        }
    }
    out
}

/// Computes simulation-based NPDE per subject: one value per observed record, `None` where it could
/// not be produced, with the reason those records share.
#[allow(clippy::needless_range_loop)]
#[allow(clippy::too_many_arguments)]
fn compute_subject_npde(
    model: &ExecutableModelPlan,
    subject: &SubjectEvents,
    observed_indices: &[usize],
    observed_values: &[f64],
    discrete: &[bool],
    source_rows: &[usize],
    replicates: usize,
    base_seed: u64,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<(Vec<Option<f64>>, Option<String>)> {
    let n_obs = observed_indices.len();
    if n_obs == 0 || replicates == 0 {
        return Ok((Vec::new(), None));
    }

    let sim_config = SimulationConfig {
        follow_up_ends_at: None,
        grid_rows: Default::default(),
        seed: base_seed,
        replicates,
        with_random_effects: true,
        with_residual_noise: true,
        run_id: Some("npde".into()),
        capture_failures: false,
        generic_ode_solver,
    };

    // 1. Simulate K replicates for this subject
    let mut simulated_replicates = Vec::with_capacity(replicates);

    for rep in 0..replicates {
        let rep_sim = simulate_subject_stochastic(model, subject, rep, &sim_config)?;

        let mut sim_obs = Vec::with_capacity(n_obs);
        for &idx in observed_indices {
            if let Some(val) = rep_sim[idx].simulated_observation {
                sim_obs.push(val);
            } else {
                return Err(MantraError::Numerical(
                    "simulated replicate missing observation at observed index".into(),
                ));
            }
        }
        simulated_replicates.push(sim_obs);
    }

    // 2. Continuous rows are decorrelated jointly (Gaussian); discrete rows are not: a Gaussian
    // Cholesky transform of integer-valued data has no meaning and turns ties into spurious ranks.
    let continuous: Vec<usize> = (0..n_obs).filter(|&i| !discrete[i]).collect();
    let mut npdes: Vec<Option<f64>> = vec![None; n_obs];
    let mut unavailable = None;

    if !continuous.is_empty() {
        let m = continuous.len();
        let sims: Vec<Vec<f64>> = simulated_replicates
            .iter()
            .map(|sim| continuous.iter().map(|&i| sim[i]).collect())
            .collect();
        let obs: Vec<f64> = continuous.iter().map(|&i| observed_values[i]).collect();

        let mut mean_sim = vec![0.0; m];
        for sim in &sims {
            for (i, &val) in sim.iter().enumerate() {
                mean_sim[i] += val;
            }
        }
        for val in &mut mean_sim {
            *val /= replicates as f64;
        }

        let mut cov_sim = vec![vec![0.0; m]; m];
        for sim in &sims {
            for i in 0..m {
                let diff_i = sim[i] - mean_sim[i];
                for j in 0..m {
                    let diff_j = sim[j] - mean_sim[j];
                    cov_sim[i][j] += diff_i * diff_j;
                }
            }
        }
        let denom = if replicates > 1 {
            (replicates - 1) as f64
        } else {
            1.0
        };
        for row in &mut cov_sim {
            for value in row.iter_mut() {
                *value /= denom;
            }
        }

        // Decorrelate observed and simulated data via Cholesky L: V = L L^T => L^{-1} (y - mean).
        // Nothing is added to the simulated covariance: where it cannot be factored these records
        // have no NPDE. A sample covariance of K replicates has rank at most K - 1, so K must
        // exceed the number of observations; that is decided by the count, not left to whether a
        // pivot that is zero in exact arithmetic happens to round above the threshold.
        let whitening = if replicates <= m {
            Err(MantraError::Numerical(format!(
                "the simulated covariance of a subject's {m} continuous observations has rank at \
most {} from {replicates} replicates",
                replicates.saturating_sub(1)
            )))
        } else {
            CovarianceWhitening::new(
                &cov_sim,
                "the simulated covariance of a subject's continuous observations",
            )
        };
        match whitening {
            Ok(whitening) => {
                let y_diff: Vec<f64> = obs.iter().zip(&mean_sim).map(|(&y, &mu)| y - mu).collect();
                let y_star = whitening.whiten(&y_diff)?;

                let mut sim_stars = Vec::with_capacity(replicates);
                for sim in &sims {
                    let diff: Vec<f64> =
                        sim.iter().zip(&mean_sim).map(|(&v, &mu)| v - mu).collect();
                    sim_stars.push(whitening.whiten(&diff)?);
                }

                // Empirical percentile pde and npde = Phi^{-1}(pde). The whitened values are of
                // order one whatever the units of the data, so the tie tolerance is absolute.
                for (slot, &i) in continuous.iter().enumerate() {
                    let mut count_less = 0;
                    let mut count_equal = 0;
                    for star in &sim_stars {
                        if star[slot] < y_star[slot] {
                            count_less += 1;
                        } else if (star[slot] - y_star[slot]).abs() < 1e-12 {
                            count_equal += 1;
                        }
                    }
                    // Continuous continuity-corrected empirical quantile estimator
                    let pde = (count_less as f64 + 0.5 * count_equal as f64 + 0.5)
                        / (replicates as f64 + 1.0);
                    npdes[i] = Some(standard_normal_quantile(pde));
                }
            }
            Err(error) => {
                unavailable = Some(format!(
                    "{error}; NPDE needs more replicates than a subject has continuous observations"
                ));
            }
        }
    }

    // 3. Discrete rows: randomized ranks. With `less` simulated values below the observation and
    // `equal` ties, `pde = (less + U (equal + 1)) / (K + 1)` with `U ~ U(0, 1)` is exactly uniform
    // under the model (the observation is exchangeable with the K replicates), where mid-ranks are
    // not: a tied atom always maps to the same interior point.
    for i in (0..n_obs).filter(|&i| discrete[i]) {
        let y = observed_values[i];
        let mut less = 0usize;
        let mut equal = 0usize;
        for sim in &simulated_replicates {
            if (sim[i] - y).abs() < 1e-9 {
                equal += 1;
            } else if sim[i] < y {
                less += 1;
            }
        }
        let mut rng = KeyedRng::new(
            base_seed,
            None,
            0,
            &subject.subject.0,
            &format!("npde_tie:{}", source_rows[i]),
        );
        let pde =
            (less as f64 + rng.sample_uniform() * (equal as f64 + 1.0)) / (replicates as f64 + 1.0);
        npdes[i] = Some(standard_normal_quantile(pde));
    }

    Ok((npdes, unavailable))
}

/// Computes the complete population diagnostics from a fitted or evaluated model.
#[allow(clippy::needless_range_loop)]
pub fn compute_population_diagnostics(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    policy: &RuntimePolicy,
    evaluation: &PopulationEvaluation,
    config: &DiagnosticsConfig,
) -> Result<PopulationDiagnostics> {
    // Issue #22: these residuals read records as independent given the random effects; a plan
    // with process noise has its standardized innovations (`sde_kalman::innovations`) instead.
    crate::sde_kalman::refuse(
        model,
        "compute_population_diagnostics (residuals of records independent given eta; read \
         `sde_kalman::innovations` for the standardized innovations)",
    )?;
    if model.occasion_block.is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support an occasion-level model; use \
             compute_population_diagnostics_for_occasion_block (issue #52)"
                .into(),
        ));
    }
    // Issue #212: PRED, CWRES, NPDE and eta shrinkage are taken against the marginal prior
    // N(0, Omega); a FREM subject's prior is conditional on its observed covariates. A FREM
    // evaluation's own subjects carry the conditional modes and individual predictions.
    if model.frem().is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support a FREM model (issue #212): PRED, \
             CWRES, NPDE and shrinkage are defined against the marginal random-effect prior, \
             and a FREM subject's prior is conditional on its covariates; the conditional modes \
             and individual predictions are in the population evaluation"
                .into(),
        ));
    }
    // Issue #183 round 3 (RQ-d, light approach): every per-subject call below now reaches an
    // `iov_lumped` model correctly — `simulate_subject`/`conditional_nll_gradient_hessian` via
    // round 2's masked second-order dispatch, `ipred_sens` below via this round's `subject_
    // sensitivities` dispatch (the same fix that closed the `rtr` gap) — so standard eta-level
    // shrinkage/EBE/CWRES/NPDE math applies unchanged: `iov_lumped` group etas are ordinary
    // members of the eta vector, not a separate kappa/Pi-style latent block, so a never-realized
    // group's eta simply reports high shrinkage toward its prior rather than needing a dedicated
    // provenance/marginalization model the way occasion-level kappas do. `iov_lumped_groups`
    // below adds purely presentational grouping so a caller can tell which etas share one
    // declaration's occasion index, without any new statistics.
    if let Some(kind) = crate::hidden_markov::subject_scored(model) {
        return Err(MantraError::Unsupported(format!(
            "compute_population_diagnostics does not support a {kind}: {}",
            no_record_residual(kind)
        )));
    }
    // Issue #175: same reasoning as the hidden_markov_likelihood rejection above — IWRES/CWRES/
    // NPDE/epsilon-shrinkage assume one continuous eta per subject, but a `population_mixture`
    // subject's residual depends on which class it belongs to, which is itself only known up to a
    // posterior probability. `mantra classify` (issue #175's classification diagnostic) reports
    // per-subject class posteriors instead — the mixture analogue of `mantra decode`'s state
    // posteriors above.
    if model.population_mixture.is_some() {
        return Err(MantraError::Unsupported(
            "compute_population_diagnostics does not support a population_mixture model: IWRES, \
             CWRES, NPDE and epsilon shrinkage assume one continuous eta per subject; use the \
             per-subject mixture classification (posterior class probabilities) reported \
             alongside evaluate-population/simulate instead"
                .into(),
        ));
    }
    let q = model.eta_dimension();
    let omega = &model.omega;
    let mut ordered_subjects: Vec<_> = population.subjects.iter().collect();
    ordered_subjects.sort_by(|left, right| left.subject.cmp(&right.subject));

    if evaluation.is_failed() {
        return Err(MantraError::Validation(format!(
            "cannot compute population diagnostics on a failed population evaluation: {}",
            evaluation
                .population_failure
                .as_deref()
                .unwrap_or("unknown failure")
        )));
    }
    if !evaluation.failures.is_empty() {
        let failed_ids = evaluation
            .failures
            .iter()
            .map(|f| f.subject.0.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(MantraError::Validation(format!(
            "cannot compute population diagnostics when individual subject evaluations failed ({failed_ids}); filter the population or address subject errors before computing diagnostics"
        )));
    }

    if ordered_subjects.len() != evaluation.subjects.len() {
        return Err(MantraError::Validation(format!(
            "population subject count ({}) does not match evaluation subject count ({})",
            ordered_subjects.len(),
            evaluation.subjects.len()
        )));
    }

    let mut eval_map = std::collections::BTreeMap::new();
    for subj_eval in &evaluation.subjects {
        eval_map.insert(&subj_eval.subject, subj_eval);
    }

    let zero_eta = vec![0.0; q];
    // Issue #110: shape-parameter values for `model.random_effect_transforms` reporting, built
    // once rather than per subject.
    let fixed_values: std::collections::BTreeMap<mantra_types::SemanticId, f64> = model
        .model
        .parameters
        .iter()
        .map(|parameter| (parameter.id.clone(), parameter.value))
        .collect();
    let mut subject_diagnostics = Vec::with_capacity(ordered_subjects.len());
    let mut all_residuals = Vec::new();
    let mut all_iwres_observed = Vec::new();
    let mut iwres_by_endpoint: Vec<Vec<f64>> = vec![Vec::new(); model.endpoint_count()];
    let mut all_npde_observed = Vec::new();
    let mut subject_etas: Vec<Vec<f64>> = Vec::with_capacity(ordered_subjects.len());
    let mut subject_posterior_variances: Vec<Vec<f64>> = Vec::with_capacity(ordered_subjects.len());

    let base_seed = config.npde_seed.unwrap_or(20260901);
    let mut notes = UnavailableNotes {
        endpoints: (0..model.endpoint_count())
            .map(|e| (model.endpoint_count() > 1).then(|| model.endpoints[e].id.clone()))
            .collect(),
        ..UnavailableNotes::default()
    };

    for subject_events in &ordered_subjects {
        let subject_eval = eval_map.get(&subject_events.subject).ok_or_else(|| {
            MantraError::Validation(format!(
                "evaluation missing for subject {}",
                subject_events.subject.0
            ))
        })?;
        let eta_hat = &subject_eval.eta;
        subject_etas.push(eta_hat.clone());

        // Bind this subject's declared covariate and categorical covariate values, if the model
        // reads either (issue #60, Stage 1; issue #187 Stage 3; issue #219) — a provable no-op
        // (no clone, same `model` reference) for every model that reads neither.
        let bound;
        let model = if let Some(plan) =
            crate::covariates::bind_subject_covariates(model, subject_events)?
        {
            bound = plan;
            &bound
        } else {
            model
        };

        // Predictions at eta = 0 (PRED) and eta = eta_hat (IPRED with sensitivities).
        // `simulate_subject_predictions` (not the public `simulate_subject`) — issue #81 axis 3
        // phase 4a's own reasoning: a residual-effect binding only ever perturbs the downstream
        // residual scale, never the mean prediction computed here.
        let pred_sim = simulate_subject_predictions(
            model,
            subject_events,
            &zero_eta,
            policy.generic_ode_solver,
        )?;
        let ipred_sens =
            subject_sensitivities(model, subject_events, eta_hat, policy.generic_ode_solver)?;

        // Individual parameters evaluated at eta_hat. A series-backed covariate has no single
        // subject-constant value over a subject's timeline (issue #218) — this scalar report is a
        // t=0 snapshot, the same value every closed-form kernel dispatcher already seeds its own
        // first clearance/volume/ka evaluation from (`initial_series_covariate_state`).
        let indiv_bound;
        let indiv_model = if model.series_backed_covariates.is_empty()
            && model.series_backed_categorical_covariates.is_empty()
            && model.has_covariate_occurred_series.is_empty()
        {
            model
        } else {
            let (_, _, active_covariates) =
                crate::initial_series_covariate_state(model, subject_events)?;
            indiv_bound = model
                .with_covariates(&active_covariates.numeric)?
                .with_categorical_covariates(&active_covariates.categorical)?;
            &indiv_bound
        };
        let indiv_params = indiv_model.evaluate_all_individual_parameters(eta_hat)?;
        let individual_parameters: Vec<_> = indiv_params
            .into_iter()
            .map(|(name, value)| SubjectIndividualParameter { name, value })
            .collect();

        // The diagonal of the posterior covariance C_i = H_i^{-1}, from the conditional Hessian
        // in the basis where the eta prior is the identity.
        let posterior_variances = crate::eta_posterior_variances(
            model,
            subject_events,
            eta_hat,
            policy.generic_ode_solver,
        )?;
        let mut eta_se = vec![0.0; q];
        let mut indiv_shrinkage_pct = vec![0.0; q];
        let mut post_vars = vec![0.0; q];

        for k in 0..q {
            let var_k = posterior_variances[k];
            post_vars[k] = var_k;
            eta_se[k] = var_k.sqrt();
            let omega_k = omega[k][k];
            indiv_shrinkage_pct[k] = if omega_k > 0.0 {
                (1.0 - var_k / omega_k) * 100.0
            } else {
                0.0
            };
        }
        subject_posterior_variances.push(post_vars);

        // Identify observed rows and extract matrices for CWRES and NPDE
        let mut observed_indices = Vec::new();
        let mut y_obs = Vec::new();
        let mut ipred_obs = Vec::new();
        let mut j_obs = Vec::new();
        let mut var_obs = Vec::new();
        let mut discrete_obs = Vec::new();
        let mut source_rows_obs = Vec::new();

        for (idx, row) in ipred_sens.iter().enumerate() {
            if row.prediction.record_state == PredictionRecordState::Observed {
                if let Some(y) = row.prediction.observation {
                    observed_indices.push(idx);
                    y_obs.push(y);
                    let pred_raw = row.prediction.prediction;
                    // Resolved at `eta_hat` (issue #81 axis 3 phase 4a): a Subject-level
                    // residual-effect binding's scale depends on `eta_hat`, not just `pred_raw`,
                    // and IPRED/CWRES are evaluated at the individual (not population) mode. A
                    // borrow when the endpoint has no binding.
                    let residual =
                        model.resolved_endpoint_residual(row.prediction.endpoint, eta_hat, &[])?;
                    let record = row.prediction.likelihood_record();
                    let ipred_val = residual.expected_observation_for_record(pred_raw, &record);
                    ipred_obs.push(ipred_val);
                    let d_mu_d_pred =
                        residual.expected_observation_derivative_for_record(pred_raw, &record);
                    let eta_sens: Vec<f64> = row
                        .eta_derivatives
                        .iter()
                        .map(|&d| d * d_mu_d_pred)
                        .collect();
                    j_obs.push(eta_sens);
                    let v = record_variance(
                        &residual,
                        pred_raw,
                        &record,
                        row.prediction.endpoint,
                        &mut notes,
                    );
                    var_obs.push(v);
                    let discrete = matches!(&*residual, ResidualError::Custom(_))
                        && match ObservationLaw::at_record(&residual, pred_raw, &record).support() {
                            Ok(support) => support == Support::Discrete,
                            // An ambiguous support (issue #415) is named, never guessed.
                            Err(reason) => {
                                notes.note(row.prediction.endpoint, "npde", reason);
                                false
                            }
                        };
                    discrete_obs.push(discrete);
                    source_rows_obs.push(row.prediction.source_row);
                }
            }
        }

        // CPRED for observed rows (issue #439): `IPRED - J eta_hat`, the linearization CWRES is
        // centred on.
        let cpred_obs: Vec<f64> = ipred_obs
            .iter()
            .zip(&j_obs)
            .map(|(ipred, j)| ipred - j.iter().zip(eta_hat).map(|(a, b)| a * b).sum::<f64>())
            .collect();

        // Compute CWRES for observed rows. A V that cannot be factored leaves this subject's
        // records without a CWRES, counted and named in `unavailable_residuals`.
        let (cwres_obs, cwres_unavailable) =
            match compute_cwres_vector(&y_obs, &ipred_obs, &j_obs, eta_hat, omega, &var_obs) {
                Ok(values) => (values, None),
                Err(error) => (Vec::new(), Some(error.to_string())),
            };

        // Compute NPDE for observed rows if enabled
        let (npde_obs, npde_unavailable) = if config.npde_replicates > 0 {
            compute_subject_npde(
                model,
                subject_events,
                &observed_indices,
                &y_obs,
                &discrete_obs,
                &source_rows_obs,
                config.npde_replicates,
                base_seed,
                policy.generic_ode_solver,
            )?
        } else {
            (Vec::new(), None)
        };

        // Information metric I_i = J^T Sigma^{-1} J
        let mut info_matrix = vec![vec![0.0; q]; q];
        for i in 0..observed_indices.len() {
            let inv_v = 1.0 / var_obs[i];
            for k in 0..q {
                for l in 0..q {
                    info_matrix[k][l] += j_obs[i][k] * j_obs[i][l] * inv_v;
                }
            }
        }

        // Information distance: d_info^2 = eta^T I_i eta
        let mut d_info_sq = 0.0;
        for k in 0..q {
            for l in 0..q {
                d_info_sq += eta_hat[k] * info_matrix[k][l] * eta_hat[l];
            }
        }
        let information_distance = d_info_sq.max(0.0).sqrt();

        // Tangent leverage: h_{jj} = J_j (I_i + Omega^{-1})^{-1} J_j^T / v_j, taken in the basis
        // `eta = L z` where `Omega = L L^T` is the identity (issue #280): with `W = I + L^T I_i L`
        // it is `(L^T J_j)^T W^-1 (L^T J_j) / v_j`, and no `Omega^-1` is formed.
        let whitening =
            crate::prior_whitening::PriorWhitening::single(model.omega_lower()?.to_vec())?;
        let mut whitened_precision = whitening.curvature(&info_matrix);
        for (k, row) in whitened_precision.iter_mut().enumerate() {
            row[k] += 1.0;
        }
        let precision_lower = cholesky(&whitened_precision)?;

        let mut leverages = Vec::with_capacity(observed_indices.len());
        for i in 0..observed_indices.len() {
            let inv_v = 1.0 / var_obs[i];
            let tangent = whitening.covector(&j_obs[i]);
            let h_jj: f64 = tangent
                .iter()
                .zip(solve_cholesky(&precision_lower, &tangent)?)
                .map(|(a, b)| a * b)
                .sum();
            leverages.push((h_jj * inv_v).clamp(0.0, 1.0));
        }

        let mean_leverage = if !leverages.is_empty() {
            Some(leverages.iter().sum::<f64>() / (leverages.len() as f64))
        } else {
            None
        };

        let transformed_etas = model
            .random_effect_transforms
            .iter()
            .filter(|declaration| {
                declaration.level == mantra_model::RandomEffectTransformLevel::Subject
            })
            .map(|declaration| {
                let raw_z = eta_hat[declaration.effect_index];
                let transformed_value = mantra_model::evaluate_random_effect_transform_value(
                    &declaration.transform,
                    &fixed_values,
                    raw_z,
                )?;
                Ok(SubjectTransformedEta {
                    declaration: declaration.id.0.clone(),
                    effect: declaration.effect.0.clone(),
                    raw_z,
                    transformed_value,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        subject_diagnostics.push(SubjectDiagnostic {
            subject: subject_events.subject.clone(),
            eta: eta_hat.clone(),
            eta_standard_errors: eta_se,
            individual_parameters,
            transformed_etas,
            individual_shrinkage_percent: indiv_shrinkage_pct,
            information_distance,
            mean_leverage,
        });

        // Assemble residual records for all rows in this subject
        let mut obs_counter = 0;
        for (p_row, ip_row) in pred_sim.iter().zip(&ipred_sens) {
            let pred_raw = p_row.prediction;
            let ipred_raw = ip_row.prediction.prediction;
            // `residual` (at `eta = 0`, matching `pred_sim`/PRED) and `resolved_residual` (at
            // `eta_hat`, matching `ipred_sens`/IPRED) can differ for a Subject-level
            // residual-effect binding (issue #81 axis 3 phase 4a) — both are no-op clones of each
            // other when the endpoint has no binding, or when `eta_hat` is exactly zero.
            let residual = model.endpoint_residual(ip_row.prediction.endpoint);
            let resolved_residual =
                model.resolved_endpoint_residual(ip_row.prediction.endpoint, eta_hat, &[])?;
            let p_record = p_row.likelihood_record();
            let ip_record = ip_row.prediction.likelihood_record();
            let pred_val = residual.expected_observation_for_record(pred_raw, &p_record);
            let ipred_val =
                resolved_residual.expected_observation_for_record(ipred_raw, &ip_record);
            let state = ip_row.prediction.record_state;
            let obs = ip_row.prediction.observation;

            let cpred = (state == PredictionRecordState::Observed && obs.is_some())
                .then(|| cpred_obs.get(obs_counter).copied())
                .flatten();
            let (res, ires, wres, iwres, cwres, pde, npde, leverage, geodesic, general) =
                if state == PredictionRecordState::Observed && obs.is_some() {
                    let y = match obs {
                        Some(val) => val,
                        None => continue,
                    };
                    let res_val = y - pred_val;
                    let ires_val = y - ipred_val;
                    let endpoint = ip_row.prediction.endpoint;
                    let pred_sd =
                        record_variance(residual, pred_raw, &p_record, endpoint, &mut notes).sqrt();
                    let ipred_sd = record_variance(
                        &resolved_residual,
                        ipred_raw,
                        &ip_record,
                        endpoint,
                        &mut notes,
                    )
                    .sqrt();
                    // Issue #312: a record at zero residual variance has no weighted residual; it
                    // is reported unavailable by name, never scored as zero.
                    let wres_val = if pred_sd != 0.0 {
                        Some(res_val / pred_sd)
                    } else {
                        notes.note(endpoint, "wres", ZERO_VARIANCE_NOTE.to_string());
                        None
                    };
                    let iwres_val = if ipred_sd != 0.0 {
                        Some(ires_val / ipred_sd)
                    } else {
                        notes.note(endpoint, "iwres", ZERO_VARIANCE_NOTE.to_string());
                        None
                    };
                    if let Some(iwres_val) = iwres_val {
                        all_iwres_observed.push(iwres_val);
                        iwres_by_endpoint[ip_row.prediction.endpoint].push(iwres_val);
                    }

                    let cwres_val = cwres_obs.get(obs_counter).copied();
                    if let Some(reason) = &cwres_unavailable {
                        notes.note(endpoint, "cwres", reason.clone());
                    }
                    let npde_val = npde_obs.get(obs_counter).copied().flatten();
                    match (npde_val, &npde_unavailable) {
                        (Some(val), _) => all_npde_observed.push(val),
                        (None, Some(reason)) if !npde_obs.is_empty() => {
                            notes.note(endpoint, "npde", reason.clone());
                        }
                        _ => {}
                    }
                    let pde_val = npde_val.map(normal_cdf);
                    let lev_val = leverages.get(obs_counter).copied();

                    let general = generalized_residuals(
                        &resolved_residual,
                        ipred_raw,
                        ipred_val,
                        y,
                        &ip_record,
                        endpoint,
                        (
                            base_seed,
                            &subject_events.subject,
                            ip_row.prediction.source_row,
                        ),
                        &mut notes,
                    );
                    let geo_val = general.geodesic;

                    obs_counter += 1;
                    (
                        Some(res_val),
                        Some(ires_val),
                        wres_val,
                        iwres_val,
                        cwres_val,
                        pde_val,
                        npde_val,
                        lev_val,
                        geo_val,
                        general,
                    )
                } else {
                    (
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        GeneralizedResiduals::default(),
                    )
                };

            all_residuals.push(ResidualRecord {
                subject: subject_events.subject.clone(),
                time: ip_row.prediction.time,
                source_row: ip_row.prediction.source_row,
                endpoint: (model.endpoint_count() > 1)
                    .then(|| model.endpoints[ip_row.prediction.endpoint].id.clone()),
                record_state: state,
                observation: obs,
                pred: Some(pred_val),
                ipred: Some(ipred_val),
                res,
                ires,
                wres,
                iwres,
                cwres,
                cpred,
                lloq: (state == PredictionRecordState::Censored)
                    .then_some(ip_row.prediction.lloq)
                    .flatten(),
                uloq: (state == PredictionRecordState::Censored)
                    .then_some(ip_row.prediction.uloq)
                    .flatten(),
                pde,
                npde,
                geometric_leverage: leverage,
                geodesic_residual: geodesic,
                dev_res: general.dev_res,
                pit_lower: general.pit.map(|p| p.0),
                pit_upper: general.pit.map(|p| p.1),
                rpit: general.pit.map(|p| p.2),
                rpit_normal: general.pit.map(|p| p.3),
            });
        }
    }

    // Compute population-level eta-shrinkage and SHASH latent manifold diagnostics
    let n_sub = ordered_subjects.len() as f64;
    let should_run_shash = match config.enable_shash {
        Some(enabled) => enabled,
        None => ordered_subjects.len() >= 10,
    };
    let mut eta_shrinkage = Vec::with_capacity(q);
    for k in 0..q {
        let name = model.eta_ids[k].0.clone();
        let omega_k = omega[k][k];
        let pop_sd = omega_k.sqrt();

        let mean_ebe = subject_etas.iter().map(|e| e[k]).sum::<f64>() / n_sub;
        let var_ebe = if n_sub > 1.0 {
            subject_etas
                .iter()
                .map(|e| (e[k] - mean_ebe).powi(2))
                .sum::<f64>()
                / (n_sub - 1.0)
        } else {
            0.0
        };
        let sd_ebe = var_ebe.sqrt();

        let sd_shrink_frac = if pop_sd > 0.0 {
            1.0 - sd_ebe / pop_sd
        } else {
            0.0
        };
        let var_shrink_frac = if omega_k > 0.0 {
            1.0 - var_ebe / omega_k
        } else {
            0.0
        };

        let mean_indiv_shrink_pct = if omega_k > 0.0 {
            let mean_post_var = subject_posterior_variances
                .iter()
                .map(|pv| pv[k])
                .sum::<f64>()
                / n_sub;
            (1.0 - mean_post_var / omega_k) * 100.0
        } else {
            0.0
        };

        let ebe_k: Vec<f64> = subject_etas.iter().map(|e| e[k]).collect();
        let (shash, shash_failure) = if should_run_shash && ebe_k.len() >= 3 {
            match crate::variability::evaluate_shash_diagnostics(&name, &ebe_k) {
                Ok(shash) => (Some(shash), None),
                Err(error) => (None, Some(error.to_string())),
            }
        } else {
            (None, None)
        };

        eta_shrinkage.push(EtaShrinkage {
            name,
            sd_shrinkage_fraction: sd_shrink_frac,
            sd_shrinkage_percent: sd_shrink_frac * 100.0,
            var_shrinkage_fraction: var_shrink_frac,
            var_shrinkage_percent: var_shrink_frac * 100.0,
            empirical_mean: mean_ebe,
            empirical_sd: sd_ebe,
            population_sd: pop_sd,
            mean_individual_shrinkage_percent: mean_indiv_shrink_pct,
            sample_skewness: shash.as_ref().map(|value| value.sample_skewness),
            sample_excess_kurtosis: shash.as_ref().map(|value| value.sample_excess_kurtosis),
            shash_epsilon: shash.as_ref().map(|value| value.shash_epsilon),
            shash_delta: shash.as_ref().map(|value| value.shash_delta),
            shash_location: shash.as_ref().and_then(|value| value.shash_location),
            shash_scale: shash.as_ref().and_then(|value| value.shash_scale),
            shash_deviance: shash.as_ref().map(|value| value.deviance),
            shash_p_value: shash.as_ref().map(|value| value.p_value),
            shash_score_statistic: shash.as_ref().map(|value| value.score_statistic),
            shash_score_p_value: shash.as_ref().map(|value| value.score_p_value),
            shash_score_rejects_gaussian: shash.as_ref().map(|value| value.score_rejects_gaussian),
            shash_decision_test: shash.as_ref().map(|value| value.decision_test),
            shash_optimization_status: shash.as_ref().map(|value| value.optimization_status),
            shash_optimizer_iterations: shash.as_ref().map(|value| value.optimizer_iterations),
            shash_optimizer_evaluations: shash.as_ref().map(|value| value.optimizer_evaluations),
            shash_epsilon_standard_error: shash
                .as_ref()
                .and_then(|value| value.epsilon_standard_error),
            shash_delta_standard_error: shash.as_ref().and_then(|value| value.delta_standard_error),
            shash_failure,
            shash_classification: shash.map(|value| value.diagnostic_classification),
        });
    }

    // Compute population-level epsilon-shrinkage
    let n_obs_total = all_iwres_observed.len();
    let iwres_sd_and_shrinkage = |values: &[f64]| {
        if values.len() > 1 {
            let mean = values.iter().sum::<f64>() / (values.len() as f64);
            let variance = values.iter().map(|&w| (w - mean).powi(2)).sum::<f64>()
                / ((values.len() - 1) as f64);
            let sd = variance.sqrt();
            (sd, 1.0 - sd)
        } else {
            (1.0, 0.0)
        }
    };
    let (sd_iwres, sd_shrink_frac) = iwres_sd_and_shrinkage(&all_iwres_observed);
    let by_endpoint = if model.endpoint_count() > 1 {
        model
            .endpoints
            .iter()
            .zip(&iwres_by_endpoint)
            .map(|(endpoint, values)| {
                let (sd, fraction) = iwres_sd_and_shrinkage(values);
                EndpointEpsilonShrinkage {
                    endpoint: endpoint.id.clone(),
                    sd_shrinkage_percent: fraction * 100.0,
                    sd_iwres: sd,
                    observation_count: values.len(),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let sd_npde = if all_npde_observed.len() > 1 {
        let n_npde = all_npde_observed.len() as f64;
        let mean_npde = all_npde_observed.iter().sum::<f64>() / n_npde;
        let var_npde = all_npde_observed
            .iter()
            .map(|&w| (w - mean_npde).powi(2))
            .sum::<f64>()
            / (n_npde - 1.0);
        Some(var_npde.sqrt())
    } else {
        None
    };

    let epsilon_shrinkage = EpsilonShrinkage {
        sd_shrinkage_fraction: sd_shrink_frac,
        sd_shrinkage_percent: sd_shrink_frac * 100.0,
        sd_iwres,
        sd_npde,
        observation_count: n_obs_total,
        by_endpoint,
    };

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "FOCE/Laplace first-order Jacobian around empirical Bayes mode eta_hat"
            .into(),
        npde_replicates: if config.npde_replicates > 0 {
            Some(config.npde_replicates)
        } else {
            None
        },
        npde_seed: if config.npde_replicates > 0 {
            Some(base_seed)
        } else {
            None
        },
        shrinkage_definition:
            "sd_shrinkage = 1 - SD(EBE)/omega; var_shrinkage = 1 - Var(EBE)/omega^2; epsilon_shrinkage = 1 - SD(IWRES)"
                .into(),
        geometry_metric:
            "d_info^2 = eta_hat^T (J^T Sigma^{-1} J) eta_hat; leverage = diag(J (J^T Sigma^{-1} J + Omega^{-1})^{-1} J^T Sigma^{-1})"
                .into(),
        residual_definitions: Some(RESIDUAL_DEFINITIONS.into()),
    };

    let variability = extract_parameter_variabilities(model);

    let iov_lumped_groups = model
        .iov_lumped
        .iter()
        .map(|decl| IovLumpedGroupDiagnostic {
            declaration: decl.id.0.clone(),
            parameter: decl.parameter.0.clone(),
            rule: decl.rule.clone(),
            max_groups: decl.max_groups,
            group_eta_names: decl
                .eta_indices
                .iter()
                .map(|&index| model.eta_ids[index].0.clone())
                .collect(),
        })
        .collect();

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage,
        epsilon_shrinkage,
        subjects: subject_diagnostics,
        residuals: all_residuals,
        provenance,
        unavailable_residuals: notes.into_report(),
        variability,
        kappa_shrinkage: None,
        kappa_group_shrinkage: None,
        eta_level_diagnostics_computed: true,
        iov_lumped_groups,
        latent_effects: crate::latent_effect_scales(model),
    })
}

/// Computes occasion-level kappa shrinkage/EBE diagnostics for a model with an occasion-level
/// random-effect block (issue #52 Stage 4), embedded in the same [`PopulationDiagnostics`] report
/// shape [`compute_population_diagnostics`] returns for an eta-only model.
///
/// The eta-level sections (`eta_shrinkage`, `residuals`, `subjects`, `variability`,
/// `epsilon_shrinkage`) are left empty/placeholder here, never fabricated as real zeros —
/// `eta_level_diagnostics_computed: false` states this explicitly. Every occasion-block model also
/// carries exactly one subject-level block (`ExecutableModelPlan::compile()` requires it), so
/// building the real joint eta+kappa CWRES/leverage/NPDE formulas is possible in principle — the
/// sensitivity substrate exists
/// (`crate::occasion_execution::simulate_subject_occasion_aware_with_second_order_sensitivities`,
/// `crate::occasion_execution::conditional_nll_occasion_aware_joint_gradient_hessian`) — but
/// assembling the joint `V = J_eta Ω J_eta^T + J_kappa Π J_kappa^T + Σ` residual formula and an
/// NPDE simulator that also draws kappa is a new diagnostics algorithm, not schema/CLI wiring, and
/// stays out of scope here (the same judgment already applied to `fit_rtr`'s still-unwired
/// Π-metric).
pub fn compute_population_diagnostics_for_occasion_block(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    model_hash: &str,
    occasion_evaluation: &crate::occasion_population::OccasionPopulationEvaluation,
    request: &crate::occasion_diagnostics::OccasionDiagnosticsRequest,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<PopulationDiagnostics> {
    if let Some(kind) = crate::hidden_markov::subject_scored(model) {
        return Err(MantraError::Unsupported(format!(
            "compute_population_diagnostics_for_occasion_block does not support a {kind}: {}",
            no_record_residual(kind)
        )));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_occasion_block needs an occasion-level block \
             (issue #52); use compute_population_diagnostics for an eta-only model"
                .into(),
        ));
    }
    request.validate()?;

    let mut report =
        crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape(
            model,
            population,
            model_hash,
            occasion_evaluation,
            &request.candidates,
            generic_ode_solver,
            request.enable_shash,
            None,
        )?;
    if !request.include_subject_detail {
        report.subjects.clear();
    }

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for an occasion-level model (issue #52 Stage 4); see \
                              eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition:
            "eta-level sections not computed for this occasion-block model; see kappa_shrinkage \
             and eta_level_diagnostics_computed (issue #52 Stage 4)"
                .into(),
        geometry_metric: "not computed for an occasion-level model (issue #52 Stage 4)".into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        // Not computed for an occasion-level model (see this function's doc comment) — `NaN`
        // rather than `0.0` so a consumer that ignores `eta_level_diagnostics_computed` cannot
        // mistake this for a measured "no shrinkage" result; `observation_count: 0` is the one
        // honestly true value here (no eta-level residual pass ran).
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        kappa_shrinkage: Some(report),
        // This function only ever runs on a model with no group-level block (the CLI's own
        // dispatch routes a group-bearing occasion model to
        // `compute_population_diagnostics_for_group_occasion_block` instead) — structurally
        // inapplicable here, not merely uncomputed.
        kappa_group_shrinkage: None,
        eta_level_diagnostics_computed: false,
        // `iov_lumped` and an occasion-level block are mutually exclusive on one compiled model
        // (issue #183 RQ-b); this path only ever runs on an occasion-block model.
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Computes group-level kappa shrinkage/EBE diagnostics for a model with a group-level random-
/// effect block and no occasion-level block (issue #81 axis 1 item C, phase C-xv), embedded in the
/// same [`PopulationDiagnostics`] report shape [`compute_population_diagnostics`] returns for an
/// eta-only model — mirroring [`compute_population_diagnostics_for_occasion_block`]'s own contract
/// one tier over: the eta-level sections are left empty/placeholder, never fabricated, with
/// `eta_level_diagnostics_computed: false` stating this explicitly.
pub fn compute_population_diagnostics_for_group_block(
    model: &ExecutableModelPlan,
    model_hash: &str,
    group_evaluation: &crate::group_occasion_population::GroupPopulationEvaluation,
    request: &crate::group_diagnostics::GroupDiagnosticsRequest,
) -> Result<PopulationDiagnostics> {
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_block needs a group-level block (issue \
             #81 axis 1); use compute_population_diagnostics for an eta-only model"
                .into(),
        ));
    }
    request.validate()?;

    let group_dimension = model.group_dimension();
    let kappa_group_ids = &model.group_chain[0].group_effect_ids;
    let sigma_group = &model.group_chain[0].sigma_group;
    let compute_geometry_first = request
        .candidates
        .contains(&crate::group_diagnostics::GroupKappaShrinkageCandidate::GeometryFirst);

    let inputs: Result<Vec<_>> = group_evaluation
        .groups
        .iter()
        .map(|group| {
            let solver = GenericOdeSolverPolicy::default();
            let fisher_block: Box<dyn Fn() -> Result<Vec<Vec<f64>>>> = if compute_geometry_first {
                let members = group.members.clone();
                let mode = group.mode.clone();
                Box::new(move || {
                    let member_refs: Vec<&SubjectEvents> = members.iter().collect();
                    let (_, _, hessian) =
                        crate::group_execution::group_full_joint_gradient_hessian(
                            model,
                            &member_refs,
                            &mode,
                            solver,
                        )?;
                    let p = model.fixed_parameter_ids.len();
                    let r = model.residual_parameter_count();
                    let prefix = p + r;
                    Ok((0..group_dimension)
                        .map(|a| {
                            (0..group_dimension)
                                .map(|b| hessian[prefix + a][prefix + b])
                                .collect()
                        })
                        .collect())
                })
            } else {
                Box::new(|| {
                    Err(MantraError::Numerical(
                        "fisher_information_kappa_g_block called without GeometryFirst requested"
                            .into(),
                    ))
                })
            };
            Ok(crate::group_diagnostics::GroupModeInput {
                group_label: group.group_label.clone(),
                member_subjects: group.members.iter().map(|s| s.subject.clone()).collect(),
                informativeness: group_informativeness(&group.members),
                kappa_group: group.mode[..group_dimension].to_vec(),
                kappa_group_posterior_variance: group.posterior_variance[..group_dimension]
                    .to_vec(),
                converged: group.converged,
                fisher_information_kappa_g_block: fisher_block,
            })
        })
        .collect();
    let mut report = crate::group_diagnostics::compute_group_population_diagnostics(
        model_hash,
        group_dimension,
        kappa_group_ids,
        sigma_group,
        inputs?,
        &request.candidates,
    )?;
    if !request.include_group_detail {
        report.groups.clear();
    }

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for a group-level model (issue #81 axis 1 item C, \
                              phase C-xv); see eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition: "eta-level sections not computed for this group-block model; see \
             kappa_group_shrinkage and eta_level_diagnostics_computed (issue #81 axis 1 item C, \
             phase C-xv)"
            .into(),
        geometry_metric: "not computed for a group-level model (issue #81 axis 1 item C, phase \
                          C-xv)"
            .into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        kappa_shrinkage: None,
        kappa_group_shrinkage: Some(report),
        eta_level_diagnostics_computed: false,
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Computes both tiers' shrinkage/EBE diagnostics for a group+occasion(+period) model (issue #81
/// axis 1 item C, phase C-xv), embedded in the same [`PopulationDiagnostics`] report shape. The
/// occasion-tier report (`kappa_shrinkage`) is built by slicing each group member's own `[eta;
/// kappa_by_occasion(; period_by_occasion)]` sub-vector out of the group's joint mode/posterior
/// variance and feeding it through
/// [`crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape`] — the same
/// per-(subject, occasion-group) candidate logic an occasion-only model already uses, since that
/// function only ever reads `mode`/`posterior_variance`/`kappa_coordinate_provenance` off the
/// evaluation it is given, **except** for `KappaShrinkageCandidate::GeometryFirst`: when requested,
/// this function also supplies a group-aware Fisher-information override per member (sliced from
/// the group hub's own full joint Hessian, at the group's already-reported mode) rather than
/// letting the occasion-only path fall back to its own group-oblivious re-derivation — see
/// `compute_occasion_population_diagnostics_with_shape`'s own doc comment for the observed-vs-
/// expected caveat this override carries. The group-tier report (`kappa_group_shrinkage`) is
/// computed fresh by [`crate::group_diagnostics`].
pub fn compute_population_diagnostics_for_group_occasion_block(
    model: &ExecutableModelPlan,
    model_hash: &str,
    evaluation: &crate::group_occasion_population::GroupOccasionPopulationEvaluation,
    request: &crate::group_diagnostics::GroupOccasionDiagnosticsRequest,
    generic_ode_solver: GenericOdeSolverPolicy,
) -> Result<PopulationDiagnostics> {
    if let Some(kind) = crate::hidden_markov::subject_scored(model) {
        return Err(MantraError::Unsupported(format!(
            "compute_population_diagnostics_for_group_occasion_block does not support a {kind}: {}",
            no_record_residual(kind)
        )));
    }
    if model.group_chain.is_empty() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_occasion_block needs a group-level block"
                .into(),
        ));
    }
    if model.occasion_block.is_none() {
        return Err(MantraError::Validation(
            "compute_population_diagnostics_for_group_occasion_block needs an occasion-level \
             block"
                .into(),
        ));
    }
    request.validate()?;

    let group_dimension = model.group_dimension();

    // ---- occasion tier: slice each member's own latent sub-vector, reuse the occasion-only path
    let mut ordered_members: Vec<(SubjectId, usize, usize)> = Vec::new(); // (subject, group_idx, member_idx)
    for (group_idx, group) in evaluation.groups.iter().enumerate() {
        for (member_idx, member) in group.members.iter().enumerate() {
            ordered_members.push((member.subject.clone(), group_idx, member_idx));
        }
    }
    ordered_members.sort_by(|left, right| left.0.cmp(&right.0));
    let mut occasion_subjects = Vec::with_capacity(ordered_members.len());
    for (subject, group_idx, member_idx) in &ordered_members {
        let group = &evaluation.groups[*group_idx];
        let widths: Vec<usize> = group
            .schedules
            .iter()
            .map(|schedule| crate::group_occasion_execution::member_latent_width(model, schedule))
            .collect();
        let offset: usize = group_dimension + widths[..*member_idx].iter().sum::<usize>();
        let width = widths[*member_idx];
        let mode = group.mode[offset..offset + width].to_vec();
        let posterior_variance = group.posterior_variance[offset..offset + width].to_vec();
        let (occasion_schedule, _) = &group.schedules[*member_idx];
        occasion_subjects.push(
            crate::occasion_population::OccasionSubjectOutcome::Evaluated(Box::new(
                crate::occasion_population::OccasionSubjectEvaluation {
                    subject: subject.clone(),
                    group_count: occasion_schedule.group_count(),
                    mode,
                    posterior_variance,
                    // The group hub's own joint Newton mode search screens/marginalizes nothing (see
                    // `crate::group_diagnostics`'s own module doc comment) — every coordinate here was
                    // freely searched, exactly like a plain `JointLaplace` occasion-only evaluation.
                    kappa_coordinate_provenance: vec![
                    crate::occasion_execution::KappaCoordinateProvenance::Estimated;
                    width
                ],
                    // Not read by `compute_occasion_population_diagnostics_with_shape` (it only
                    // consults `mode`/`posterior_variance`/`kappa_coordinate_provenance` and
                    // independently rebuilds each subject's own schedule) — placeholders, not
                    // meaningful quantities for this composed report.
                    conditional_nll: 0.0,
                    laplace_nll: 0.0,
                    hessian_log_determinant: None,
                    iterations: 0,
                    converged: group.converged,
                    composed: None,
                    objective_decomposition: None,
                },
            )),
        );
    }
    let synthetic_evaluation = crate::occasion_population::OccasionPopulationEvaluation {
        objective: None,
        total_subjects: occasion_subjects.len(),
        evaluated_subjects: occasion_subjects.len(),
        failed_subjects: 0,
        non_converged_subjects: 0,
        fallback_subjects: 0,
        estimated_carry_over_error_nats: 0.0,
        estimated_carry_over_error_nats_after_budget: 0.0,
        budget_reruns: 0,
        unestimated_block_subjects: 0,
        subjects: occasion_subjects,
        source: None,
        objective_decomposition: None,
    };
    let ordered_population = SegmentedPopulation {
        subjects: ordered_members
            .iter()
            .map(|(_, group_idx, member_idx)| {
                evaluation.groups[*group_idx].members[*member_idx].clone()
            })
            .collect(),
        total_records: 0,
        declarations: Default::default(),
    };
    // `KappaShrinkageCandidate::GeometryFirst` on the occasion tier of a group-bearing request
    // (issue #81 axis 1): the occasion-only path's own Fisher-information re-derivation
    // (`subject_occasion_aware_data_fisher_information`) is group-oblivious, so this tier is not
    // fed through it unmodified when `GeometryFirst` is requested. Instead, per group, the group
    // hub's own already-group-aware full joint Hessian
    // (`group_occasion_full_joint_gradient_hessian`, the same function the group tier's own
    // `GeometryFirst` closure below already re-evaluates) is computed once at the group's own
    // reported mode, and each member's own diagonal `[latent_i, latent_i]` block is sliced out at
    // its own offset — the same cumulative-width offsets `ordered_members`'s own loop above already
    // uses to slice `mode`/`posterior_variance` per member. This yields an **observed** Hessian
    // quantity (data-only, at the reported mode), not the Gauss-Newton **expected** Fisher
    // information the occasion-only kernel produces for a non-group-bearing request — see
    // `compute_occasion_population_diagnostics_with_shape`'s own doc comment for why these must
    // never be presented as numerically equivalent.
    let occasion_geometry_first_requested = request
        .occasion_candidates
        .contains(&crate::occasion_diagnostics::KappaShrinkageCandidate::GeometryFirst);
    let occasion_fisher_overrides: Option<std::collections::BTreeMap<SubjectId, Vec<Vec<f64>>>> =
        if occasion_geometry_first_requested {
            let theta_prefix = model.fixed_parameter_ids.len() + model.residual_parameter_count();
            let mut overrides = std::collections::BTreeMap::new();
            for group in &evaluation.groups {
                let member_refs: Vec<&SubjectEvents> = group.members.iter().collect();
                let (_, _, hessian) =
                    crate::group_occasion_execution::group_occasion_full_joint_gradient_hessian(
                        model,
                        &member_refs,
                        &group.schedules,
                        &group.mode,
                        generic_ode_solver,
                    )?;
                let widths: Vec<usize> = group
                    .schedules
                    .iter()
                    .map(|schedule| {
                        crate::group_occasion_execution::member_latent_width(model, schedule)
                    })
                    .collect();
                let mut member_offset = 0usize;
                for (member_idx, member) in group.members.iter().enumerate() {
                    let width = widths[member_idx];
                    let base = theta_prefix + group_dimension + member_offset;
                    let block = (0..width)
                        .map(|a| (0..width).map(|b| hessian[base + a][base + b]).collect())
                        .collect();
                    overrides.insert(member.subject.clone(), block);
                    member_offset += width;
                }
            }
            Some(overrides)
        } else {
            None
        };
    let mut occasion_report =
        crate::occasion_diagnostics::compute_occasion_population_diagnostics_with_shape(
            model,
            &ordered_population,
            model_hash,
            &synthetic_evaluation,
            &request.occasion_candidates,
            generic_ode_solver,
            request.enable_shash,
            occasion_fisher_overrides.as_ref(),
        )?;
    if !request.include_subject_detail {
        occasion_report.subjects.clear();
    }

    // ---- group tier
    let kappa_group_ids = &model.group_chain[0].group_effect_ids;
    let sigma_group = &model.group_chain[0].sigma_group;
    let compute_geometry_first = request
        .group_candidates
        .contains(&crate::group_diagnostics::GroupKappaShrinkageCandidate::GeometryFirst);
    let group_inputs: Result<Vec<_>> = evaluation
        .groups
        .iter()
        .map(|group| {
            let solver = generic_ode_solver;
            let fisher_block: Box<dyn Fn() -> Result<Vec<Vec<f64>>>> = if compute_geometry_first {
                let members = group.members.clone();
                let schedules = group.schedules.clone();
                let mode = group.mode.clone();
                Box::new(move || {
                    let member_refs: Vec<&SubjectEvents> = members.iter().collect();
                    let (_, _, hessian) =
                        crate::group_occasion_execution::group_occasion_full_joint_gradient_hessian(
                            model,
                            &member_refs,
                            &schedules,
                            &mode,
                            solver,
                        )?;
                    let p = model.fixed_parameter_ids.len();
                    let r = model.residual_parameter_count();
                    let prefix = p + r;
                    Ok((0..group_dimension)
                        .map(|a| {
                            (0..group_dimension)
                                .map(|b| hessian[prefix + a][prefix + b])
                                .collect()
                        })
                        .collect())
                })
            } else {
                Box::new(|| {
                    Err(MantraError::Numerical(
                        "fisher_information_kappa_g_block called without GeometryFirst requested"
                            .into(),
                    ))
                })
            };
            Ok(crate::group_diagnostics::GroupModeInput {
                group_label: group.group_label.clone(),
                member_subjects: group.members.iter().map(|s| s.subject.clone()).collect(),
                informativeness: group_informativeness(&group.members),
                kappa_group: group.mode[..group_dimension].to_vec(),
                kappa_group_posterior_variance: group.posterior_variance[..group_dimension]
                    .to_vec(),
                converged: group.converged,
                fisher_information_kappa_g_block: fisher_block,
            })
        })
        .collect();
    let mut group_report = crate::group_diagnostics::compute_group_population_diagnostics(
        model_hash,
        group_dimension,
        kappa_group_ids,
        sigma_group,
        group_inputs?,
        &request.group_candidates,
    )?;
    if !request.include_subject_detail {
        group_report.groups.clear();
    }

    let provenance = DiagnosticsProvenance {
        cwres_linearization: "not computed for a group+occasion model (issue #81 axis 1 item C, \
                              phase C-xv); see eta_level_diagnostics_computed"
            .into(),
        npde_replicates: None,
        npde_seed: None,
        shrinkage_definition:
            "eta-level sections not computed for this group+occasion model; see kappa_shrinkage, \
             kappa_group_shrinkage, and eta_level_diagnostics_computed (issue #81 axis 1 item C, \
             phase C-xv)"
                .into(),
        geometry_metric: "not computed for a group+occasion model (issue #81 axis 1 item C, \
                          phase C-xv)"
            .into(),
        residual_definitions: None,
    };

    Ok(PopulationDiagnostics {
        schema_version: DIAGNOSTICS_REPORT_SCHEMA.into(),
        model_id: model.model.id.0.clone(),
        model_hash: model_hash.into(),
        eta_shrinkage: Vec::new(),
        epsilon_shrinkage: EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        },
        subjects: Vec::new(),
        residuals: Vec::new(),
        provenance,
        unavailable_residuals: Vec::new(),
        variability: Vec::new(),
        kappa_shrinkage: Some(occasion_report),
        kappa_group_shrinkage: Some(group_report),
        eta_level_diagnostics_computed: false,
        iov_lumped_groups: Vec::new(),
        latent_effects: Vec::new(),
    })
}

/// Whether any of `members` has an included (observed or censored) record at all
/// ([`crate::group_diagnostics::GroupInformativeness`]'s own two-state contract — see that
/// module's doc comment for why the occasion tier's three-state key does not translate).
fn group_informativeness(
    members: &[SubjectEvents],
) -> crate::group_diagnostics::GroupInformativeness {
    let any_observed = members.iter().any(|subject| {
        subject
            .events
            .iter()
            .any(|record| matches!(record.event, mantra_data::EventKind::Observation { .. }))
    });
    if any_observed {
        crate::group_diagnostics::GroupInformativeness::DirectlyObserved
    } else {
        crate::group_diagnostics::GroupInformativeness::StructurallyNonInformative
    }
}

#[allow(clippy::needless_range_loop)]
pub fn extract_parameter_variabilities(
    model: &mantra_model::ExecutableModelPlan,
) -> Vec<crate::variability::ParameterVariabilityDiagnostic> {
    let mut diagnostics = Vec::new();
    let q = model.eta_dimension();
    let omega = &model.omega;

    let param_map: std::collections::BTreeMap<String, &mantra_model::PopulationParameter> = model
        .model
        .parameters
        .iter()
        .map(|p| (p.id.0.clone(), p))
        .collect();

    // Every declared random-effect transform's shape-parameter values, looked up by fixed-id --
    // shared across every eta below rather than rebuilt per-eta, since
    // `evaluate_random_effect_transform_value` only reads the ids a given transform references.
    let fixed_values: std::collections::BTreeMap<mantra_types::SemanticId, f64> = model
        .model
        .parameters
        .iter()
        .map(|p| (p.id.clone(), p.value))
        .collect();

    for k in 0..q {
        let eta_id = &model.eta_ids[k].0;
        let omega_sd = omega[k][k].sqrt();

        // A `bounded_variability` declaration (issue #109) states the eta-to-parameter link
        // directly: the declared parameter's expression is a bare `fixed(population)` leaf, so the
        // expression scan below would find no eta in it.
        let mut matched_param = model
            .model
            .bounded_variability
            .iter()
            .find(|declaration| declaration.effects.iter().any(|e| &e.0 == eta_id))
            .and_then(|declaration| {
                let target = model
                    .model
                    .individual_parameters
                    .iter()
                    .find(|ip| ip.id == declaration.parameter)?;
                match &target.expression {
                    mantra_model::Expression::Fixed { id } => param_map.get(&id.0).copied(),
                    _ => None,
                }
            });
        for ip in &model.model.individual_parameters {
            if matched_param.is_some() {
                break;
            }
            let mut fixed_ids = Vec::new();
            let mut random_ids = Vec::new();
            collect_expression_ids(&ip.expression, &mut fixed_ids, &mut random_ids);
            if random_ids.iter().any(|r| &r.0 == eta_id) {
                for f in fixed_ids {
                    if let Some(&p) = param_map.get(&f.0) {
                        matched_param = Some(p);
                        break;
                    }
                }
            }
            if matched_param.is_some() {
                break;
            }
        }

        if matched_param.is_none() {
            let stripped = eta_id.strip_prefix("ETA_").unwrap_or(eta_id.as_str());
            if let Some(&p) = param_map.get(stripped) {
                matched_param = Some(p);
            }
        }

        let declared_transform = model
            .random_effect_transforms
            .iter()
            .find(|t| &t.effect.0 == eta_id)
            .map(|t| (&t.transform, &fixed_values));

        if let Some(param) = matched_param {
            if let Ok(diag) = crate::variability::compute_parameter_variability(
                &param.id.0,
                eta_id,
                &param.domain,
                param.value,
                omega_sd,
                32,
                declared_transform,
            ) {
                diagnostics.push(diag);
            }
        } else if let Ok(diag) = crate::variability::compute_parameter_variability(
            eta_id,
            eta_id,
            &mantra_model::ParameterDomain::Positive,
            1.0,
            omega_sd,
            32,
            declared_transform,
        ) {
            diagnostics.push(diag);
        }
    }
    diagnostics
}

fn collect_expression_ids(
    expr: &mantra_model::Expression,
    fixed: &mut Vec<mantra_types::SemanticId>,
    random: &mut Vec<mantra_types::SemanticId>,
) {
    use mantra_model::Expression::*;
    match expr {
        Fixed { id } => fixed.push(id.clone()),
        RandomEffect { id } => random.push(id.clone()),
        LinearAlgebra(la) => {
            for child in la.children() {
                collect_expression_ids(child, fixed, random);
            }
        }
        // A network's inputs, not its weights: a weight is no individual parameter's typical
        // value (issue #56).
        Network(call) => {
            for child in call.children() {
                collect_expression_ids(child, fixed, random);
            }
        }
        Add { args } | Multiply { args } | Logsumexp { args } => {
            for a in args {
                collect_expression_ids(a, fixed, random);
            }
        }
        Select {
            lhs,
            rhs,
            then,
            otherwise,
            ..
        } => {
            for child in [lhs, rhs, then, otherwise] {
                collect_expression_ids(child, fixed, random);
            }
        }
        Subtract { left, right }
        | Divide {
            numerator: left,
            denominator: right,
        }
        | Pow {
            base: left,
            exponent: right,
        }
        | Min { left, right }
        | Max { left, right }
        | Lbeta { left, right } => {
            collect_expression_ids(left, fixed, random);
            collect_expression_ids(right, fixed, random);
        }
        Exp { arg }
        | Log { arg }
        | Sin { arg }
        | Cos { arg }
        | Tan { arg }
        | Asin { arg }
        | Acos { arg }
        | Atan { arg }
        | Sinh { arg }
        | Cosh { arg }
        | Tanh { arg }
        | Asinh { arg }
        | Acosh { arg }
        | Atanh { arg }
        | Logit { arg }
        | Expit { arg }
        | Lgamma { arg }
        | Digamma { arg }
        | Log1p { arg }
        | Expm1 { arg }
        | Erf { arg }
        | LogNdtr { arg }
        | Sqrt { arg }
        | Abs { arg }
        | Negate { arg }
        | Softplus { arg }
        | Relu { arg } => {
            collect_expression_ids(arg, fixed, random);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn an_epsilon_shrinkage_that_was_not_computed_round_trips_through_json() {
        let not_computed = EpsilonShrinkage {
            sd_shrinkage_fraction: f64::NAN,
            sd_shrinkage_percent: f64::NAN,
            sd_iwres: f64::NAN,
            sd_npde: None,
            observation_count: 0,
            by_endpoint: Vec::new(),
        };
        let json = serde_json::to_string(&not_computed).unwrap();
        assert!(json.contains("\"sd_iwres\":null"), "{json}");
        let back: EpsilonShrinkage = serde_json::from_str(&json).unwrap();
        assert!(back.sd_shrinkage_fraction.is_nan() && back.sd_iwres.is_nan());
        assert_eq!(back.observation_count, 0);
        let computed: EpsilonShrinkage = serde_json::from_str(
            r#"{"sd_shrinkage_fraction": 0.1, "sd_shrinkage_percent": 10.0, "sd_iwres": 0.9,
                "sd_npde": null, "observation_count": 4}"#,
        )
        .unwrap();
        assert_eq!(computed.sd_iwres, 0.9);
    }
    use super::*;
    use crate::evaluate_population;
    use mantra_data::{compile_events, CanonicalEventDocument};
    use mantra_model::ModelPackage;

    #[test]
    fn standard_normal_quantile_matches_known_values() {
        assert!((standard_normal_quantile(0.5) - 0.0).abs() < 1e-10);
        assert!((standard_normal_quantile(0.8413447460685429) - 1.0).abs() < 1e-5);
        assert!((standard_normal_quantile(0.9772498680518208) - 2.0).abs() < 1e-5);
        assert!((standard_normal_quantile(0.15865525393145705) - (-1.0)).abs() < 1e-5);
        assert!((standard_normal_quantile(0.022750131948179195) - (-2.0)).abs() < 1e-5);
    }

    #[test]
    fn standard_normal_quantile_is_symmetric() {
        for p in [0.001, 0.01, 0.05, 0.1, 0.25, 0.4, 0.49] {
            let q_low = standard_normal_quantile(p);
            let q_high = standard_normal_quantile(1.0 - p);
            assert!(
                (q_low + q_high).abs() < 1e-9,
                "asymmetry at p={p}: {q_low} vs {q_high}"
            );
        }
    }

    #[test]
    fn cwres_matches_independent_reference_eigendecomposition_oracle() {
        let y = vec![1.2, 3.4, 2.8, 1.5];
        let ipred = vec![1.1, 3.2, 2.9, 1.6];
        let sensitivities = vec![
            vec![0.5, -0.2],
            vec![1.2, 0.3],
            vec![0.8, 0.7],
            vec![0.3, 0.9],
        ];
        let eta_hat = vec![0.15, -0.08];
        let omega = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
        let sigma_vars = vec![0.04, 0.09, 0.05, 0.03];

        let production_cwres =
            compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                .unwrap();

        let reference_cwres =
            mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
                &y,
                &ipred,
                &sensitivities,
                &eta_hat,
                &omega,
                &sigma_vars,
            )
            .unwrap();

        assert_eq!(production_cwres.len(), reference_cwres.len());
        // Both production (Cholesky) and reference (Jacobi Eigendecomposition) decorrelate V,
        // so their squared norm (Mahalanobis distance) r^T V^{-1} r matches exactly.
        let prod_norm_sq: f64 = production_cwres.iter().map(|w| w * w).sum();
        let ref_norm_sq: f64 = reference_cwres.iter().map(|w| w * w).sum();
        assert!(
            (prod_norm_sq - ref_norm_sq).abs() < 1e-8,
            "Mahalanobis norm mismatch: {prod_norm_sq} vs {ref_norm_sq}"
        );
    }

    /// Issue #277: CWRES used to add an absolute `1e-12` to every diagonal of `V`. In molar-scale
    /// units (observations of order 1e-9, variances of order 1e-18) that ridge was a million times
    /// `V`, and every CWRES came out near zero. CWRES is dimensionless, so rescaling the data must
    /// not change it; the reference oracle factors `V` by a different algorithm on the raw scale.
    #[test]
    fn cwres_does_not_depend_on_the_units_of_the_data() {
        let y = vec![1.2, 3.4, 2.8, 1.5];
        let ipred = vec![1.1, 3.2, 2.9, 1.6];
        let sensitivities = vec![
            vec![0.5, -0.2],
            vec![1.2, 0.3],
            vec![0.8, 0.7],
            vec![0.3, 0.9],
        ];
        let eta_hat = vec![0.15, -0.08];
        let omega = vec![vec![0.09, 0.02], vec![0.02, 0.16]];
        let sigma_vars = vec![0.04, 0.09, 0.05, 0.03];
        let unit_scale =
            compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                .unwrap();

        for unit in [1e-9, 1e6] {
            let scale = |values: &[f64]| values.iter().map(|x| x * unit).collect::<Vec<f64>>();
            let (y, ipred) = (scale(&y), scale(&ipred));
            let sensitivities: Vec<Vec<f64>> = sensitivities.iter().map(|row| scale(row)).collect();
            let sigma_vars: Vec<f64> = sigma_vars.iter().map(|v| v * unit * unit).collect();
            let rescaled =
                compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                    .unwrap();
            for (value, expected) in rescaled.iter().zip(&unit_scale) {
                assert!(
                    (value - expected).abs() < 1e-10,
                    "unit {unit:e}: CWRES {value} vs {expected}"
                );
            }
            let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
                &y,
                &ipred,
                &sensitivities,
                &eta_hat,
                &omega,
                &sigma_vars,
            )
            .unwrap();
            let production_norm: f64 = rescaled.iter().map(|w| w * w).sum();
            let reference_norm: f64 = reference.iter().map(|w| w * w).sum();
            assert!(
                (production_norm - reference_norm).abs() < 1e-9,
                "unit {unit:e}: Mahalanobis {production_norm} vs {reference_norm}"
            );
        }
    }

    /// A subject with a hundred observations: a 100x100 `V` for the production Cholesky and for
    /// the oracle's Jacobi eigendecomposition (issue #275: the oracle used to stop after 100
    /// rotations, which is wrong from about ten observations). Three random effects, a smooth
    /// sensitivity profile and a combined residual error, in two unit systems.
    #[test]
    fn cwres_of_a_hundred_observations_matches_the_reference_oracle() {
        let n = 100;
        let time = |i: usize| 0.25 * (i + 1) as f64;
        let ipred: Vec<f64> = (0..n)
            .map(|i| 8.0 * (math::exp(-0.11 * time(i)) - math::exp(-1.3 * time(i))))
            .collect();
        let sensitivities: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let t = time(i);
                vec![
                    -0.9 * t * math::exp(-0.11 * t),
                    -ipred[i],
                    6.0 * t * math::exp(-1.3 * t),
                ]
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                ipred[i] * (1.0 + 0.07 * math::sin(1.7 * i as f64))
                    + 0.03 * math::cos(0.9 * i as f64)
            })
            .collect();
        let eta_hat = vec![0.12, -0.2, 0.31];
        let omega = vec![
            vec![0.09, 0.02, 0.0],
            vec![0.02, 0.16, 0.01],
            vec![0.0, 0.01, 0.25],
        ];
        let sigma_vars: Vec<f64> = ipred
            .iter()
            .map(|f| 0.05_f64.powi(2) + (0.1 * f).powi(2))
            .collect();

        let mut by_unit = Vec::new();
        for unit in [1.0, 1e-9] {
            let scale = |values: &[f64]| values.iter().map(|x| x * unit).collect::<Vec<f64>>();
            let (y, ipred) = (scale(&y), scale(&ipred));
            let sensitivities: Vec<Vec<f64>> = sensitivities.iter().map(|row| scale(row)).collect();
            let sigma_vars: Vec<f64> = sigma_vars.iter().map(|v| v * unit * unit).collect();
            let production =
                compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
                    .unwrap();
            let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
                &y,
                &ipred,
                &sensitivities,
                &eta_hat,
                &omega,
                &sigma_vars,
            )
            .unwrap();
            assert_eq!(production.len(), n);
            let production_norm: f64 = production.iter().map(|w| w * w).sum();
            let reference_norm: f64 = reference.iter().map(|w| w * w).sum();
            assert!(
                (production_norm / reference_norm - 1.0).abs() < 1e-10,
                "unit {unit:e}: Mahalanobis {production_norm} vs {reference_norm}"
            );
            by_unit.push(production);
        }
        for (a, b) in by_unit[0].iter().zip(&by_unit[1]) {
            assert!((a - b).abs() < 1e-9, "CWRES {a} vs {b} after rescaling");
        }
    }

    /// Issue #277: a `V` that is not positive definite used to become a number on both sides (a
    /// ridge in production, a clamped eigenvalue in the oracle), so the two agreed by sharing the
    /// fudge. Here three observations share one random effect and the residual variance is
    /// negligible against it, so `V` has rank one to working precision.
    #[test]
    fn cwres_of_a_singular_v_is_an_error_in_production_and_in_the_oracle() {
        let y = vec![1.0, 2.1, 2.9];
        let ipred = vec![1.0, 2.0, 3.0];
        let sensitivities = vec![vec![1.0], vec![2.0], vec![3.0]];
        let eta_hat = vec![0.1];
        let omega = vec![vec![1.0]];
        let sigma_vars = vec![1e-20; 3];

        let error = compute_cwres_vector(&y, &ipred, &sensitivities, &eta_hat, &omega, &sigma_vars)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("V = J Omega J^T + Sigma is not positive definite to working precision"),
            "{error}"
        );
        let reference = mantra_reference::diagnostics::reference_cwres_via_eigendecomposition(
            &y,
            &ipred,
            &sensitivities,
            &eta_hat,
            &omega,
            &sigma_vars,
        )
        .unwrap_err();
        assert!(reference.contains("not positive definite"), "{reference}");

        let zero_variance = compute_cwres_vector(
            &y,
            &ipred,
            &[vec![0.0], vec![2.0], vec![3.0]],
            &eta_hat,
            &omega,
            &[0.0, 1.0, 1.0],
        )
        .unwrap_err();
        assert!(zero_variance
            .to_string()
            .contains("variance 0e0 at observation 0"));
    }

    /// Issue #277 at the report: with a residual error negligible against the between-subject
    /// variability, five observations driven by three random effects have a `V` of rank three, and
    /// two NPDE replicates cannot span five observations. Neither residual may be a number; both
    /// are `None` on every affected record and counted, with the reason, in the report.
    #[test]
    fn a_singular_covariance_makes_cwres_and_npde_unavailable_with_a_reason() {
        let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");
        let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
        let model = package.clone().compile().unwrap();
        let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
        let population = compile_events(&events.records).unwrap();
        let policy = RuntimePolicy::default();
        let eval = evaluate_population(&model, &population, &policy).unwrap();

        // The same model with both residual scales collapsed; the conditional modes are the ones
        // above, which is all the residual computation needs from the evaluation.
        let mut collapsed = package;
        for parameter in &mut collapsed.scientific_model.parameters {
            if parameter.id.0.starts_with("SIGMA") {
                parameter.value = 1e-9;
            }
        }
        let collapsed = collapsed.compile().unwrap();
        let config = DiagnosticsConfig {
            npde_replicates: 2,
            npde_seed: Some(20260901),
            enable_shash: None,
        };
        let diag = compute_population_diagnostics(
            &collapsed,
            &population,
            "test_model_hash",
            &policy,
            &eval,
            &config,
        )
        .unwrap();

        let observed: Vec<&ResidualRecord> = diag
            .residuals
            .iter()
            .filter(|r| {
                r.record_state == PredictionRecordState::Observed && r.observation.is_some()
            })
            .collect();
        assert_eq!(observed.len(), 10);
        for record in &observed {
            assert_eq!(record.cwres, None, "{record:?}");
            assert_eq!(record.npde, None, "{record:?}");
            assert_eq!(record.pde, None, "{record:?}");
            // The per-record residuals do not need the joint covariance and are still reported.
            assert!(record.iwres.is_some() && record.wres.is_some());
        }
        let unavailable = |name: &str| {
            diag.unavailable_residuals
                .iter()
                .find(|entry| entry.residual == name)
                .unwrap_or_else(|| panic!("no {name} entry in {:?}", diag.unavailable_residuals))
        };
        let cwres = unavailable("cwres");
        assert_eq!(cwres.affected_records, 10);
        assert!(
            cwres
                .reason
                .contains("V = J Omega J^T + Sigma is not positive definite to working precision"),
            "{}",
            cwres.reason
        );
        let npde = unavailable("npde");
        assert_eq!(npde.affected_records, 10);
        assert!(
            npde.reason.contains("has rank at most 1 from 2 replicates"),
            "{}",
            npde.reason
        );
    }

    /// Issue #218: `evaluate_all_individual_parameters` never read `series_backed_covariates`, so
    /// `compute_population_diagnostics` failed with "unresolved fixed parameter or covariate WT"
    /// on any model with a series-backed covariate — regardless of imputation kind. Fails under a
    /// reversion that drops the `initial_series_covariate_state` re-bind before that call.
    #[test]
    fn diagnostics_resolves_a_series_backed_covariates_individual_parameter() {
        let model_bytes = include_bytes!(
            "../../../validation/covariates_time_varying/fixtures/initial_covariate_step_backward.model.json"
        );
        let events_bytes = include_bytes!(
            "../../../validation/covariates_time_varying/fixtures/population_stage3.events.json"
        );

        let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
        let model = package.compile().unwrap();
        let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
        let population = mantra_data::compile_event_document(&events).unwrap();
        let model =
            crate::covariates::bind_series_backed_covariates(model, &population.declarations)
                .unwrap();
        assert!(!model.series_backed_covariates.is_empty());
        let policy = RuntimePolicy::default();

        let eval = evaluate_population(&model, &population, &policy).unwrap();
        let config = DiagnosticsConfig {
            npde_replicates: 50,
            npde_seed: Some(20260901),
            enable_shash: None,
        };

        let diag = compute_population_diagnostics(
            &model,
            &population,
            "test_model_hash",
            &policy,
            &eval,
            &config,
        )
        .unwrap();

        assert_eq!(diag.subjects.len(), population.subjects.len());
        for subject in &diag.subjects {
            let cl_i = subject
                .individual_parameters
                .iter()
                .find(|p| p.name == "CL_i")
                .expect("CL_i reported for every subject");
            assert!(cl_i.value.is_finite() && cl_i.value > 0.0);
        }
    }

    #[test]
    fn diagnostics_computes_all_metrics_on_oral_fixture() {
        let model_bytes = include_bytes!("../../../fixtures/one_compartment_oral.model.json");
        let events_bytes = include_bytes!("../../../fixtures/one_compartment_oral.events.json");

        let package: ModelPackage = serde_json::from_slice(model_bytes).unwrap();
        let model = package.compile().unwrap();
        let events: CanonicalEventDocument = serde_json::from_slice(events_bytes).unwrap();
        let population = compile_events(&events.records).unwrap();
        let policy = RuntimePolicy::default();

        let eval = evaluate_population(&model, &population, &policy).unwrap();
        let config = DiagnosticsConfig {
            npde_replicates: 50,
            npde_seed: Some(20260901),
            enable_shash: None,
        };

        let diag = compute_population_diagnostics(
            &model,
            &population,
            "test_model_hash",
            &policy,
            &eval,
            &config,
        )
        .unwrap();

        assert_eq!(diag.schema_version, DIAGNOSTICS_REPORT_SCHEMA);
        assert_eq!(diag.subjects.len(), population.subjects.len());
        assert!(!diag.residuals.is_empty());
        assert_eq!(diag.eta_shrinkage.len(), model.eta_dimension());
        assert_eq!(diag.variability.len(), model.eta_dimension());

        for eta_sh in &diag.eta_shrinkage {
            assert!((0.0..=100.0).contains(&eta_sh.sd_shrinkage_percent));
            assert!((0.0..=100.0).contains(&eta_sh.var_shrinkage_percent));
            assert!(eta_sh.population_sd > 0.0);
            // Automatic SHASH is not active because N=2 < 10
            assert!(eta_sh.sample_skewness.is_none());
            assert!(eta_sh.shash_epsilon.is_none());
        }

        for var in &diag.variability {
            assert!(var.intrinsic_riemannian_dispersion > 0.0);
            assert!(var.conventional_integration_cv_percent > 0.0);
            assert!(var.conventional_delta_cv_percent > 0.0);
        }

        assert!(diag.epsilon_shrinkage.observation_count > 0);
        assert!(diag.epsilon_shrinkage.sd_iwres > 0.0);

        for sub in &diag.subjects {
            assert_eq!(sub.eta.len(), model.eta_dimension());
            assert_eq!(sub.eta_standard_errors.len(), model.eta_dimension());
            assert!(sub.information_distance >= 0.0);
            if let Some(lev) = sub.mean_leverage {
                assert!((0.0..=1.0).contains(&lev));
            }
            assert!(!sub.individual_parameters.is_empty());
        }

        for res in &diag.residuals {
            if res.record_state == PredictionRecordState::Observed && res.observation.is_some() {
                assert!(res.pred.is_some());
                assert!(res.ipred.is_some());
                assert!(res.res.is_some());
                assert!(res.ires.is_some());
                assert!(res.wres.is_some());
                assert!(res.iwres.is_some());
                assert!(res.cwres.is_some());
                assert!(res.npde.is_some());
                assert!(res.pde.is_some());
                assert!(res.geometric_leverage.is_some());
            }
        }
    }

    /// One-compartment IV-bolus model with a `CL_IOV` `iov_lumped` declaration (issue #183 round
    /// 3, RQ-d): three occasion groups tied to `CL_i`, independent `ETA_V`, mirroring `mantra-
    /// engine`'s own `iov_lumped::tests::test_model`/`mantra-information`'s `iov_lumped_model`
    /// shape.
    fn iov_lumped_diagnostics_model() -> ExecutableModelPlan {
        use mantra_model::{
            AdministrationRoute, Endpoint, Expression, IndividualParameter, IovLumpedDeclaration,
            ObservationLikelihood, OccasionRule, OccasionSharing, OccasionTrigger, ParameterDomain,
            ParameterRole, PopulationParameter, PreBoundaryPolicy, PredictionSource,
            RandomEffectBlock, ScientificModel, SemanticId, StructuralComponent, Unit,
        };
        let fixed = |id: &str| Expression::Fixed {
            id: SemanticId(id.into()),
        };
        let random = |id: &str| Expression::RandomEffect {
            id: SemanticId(id.into()),
        };
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: vec![IovLumpedDeclaration {
                id: SemanticId("CL_IOV".into()),
                parameter: SemanticId("CL_i".into()),
                rule: OccasionRule {
                    trigger: OccasionTrigger::Dose {
                        every_nth: None,
                        administration_change: false,
                        tag_change: None,
                    },
                    sharing: OccasionSharing::Independent,
                    before_first_boundary: PreBoundaryPolicy::OwnOccasion,
                    missing_value: None,
                },
                max_groups: 3,
                group_etas: vec![
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
            }],
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("iov_lumped_diagnostics_test".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 5.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 50.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_ADD".into()),
                    value: 0.1,
                    unit: Unit::new("mg/L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Residual,
                },
            ],
            random_effects: vec![RandomEffectBlock {
                id: SemanticId("OMEGA".into()),
                effects: vec![
                    SemanticId("ETA_V".into()),
                    SemanticId("ETA_CL_OCC1".into()),
                    SemanticId("ETA_CL_OCC2".into()),
                    SemanticId("ETA_CL_OCC3".into()),
                ],
                covariance: vec![
                    vec![0.04, 0.00, 0.00, 0.00],
                    vec![0.00, 0.05, 0.00, 0.00],
                    vec![0.00, 0.00, 0.05, 0.00],
                    vec![0.00, 0.00, 0.00, 0.05],
                ],
                level: Default::default(),
                same: Vec::new(),
                covariance_cholesky: None,
                structure: Some(mantra_model::CovarianceStructure::BlockDiagonal {
                    blocks: ["ETA_V", "ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
                        .map(|id| vec![SemanticId(id.into())])
                        .to_vec(),
                }),
            }],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("CL"),
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        random("ETA_CL_OCC1"),
                                        random("ETA_CL_OCC2"),
                                        random("ETA_CL_OCC3"),
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            fixed("V"),
                            Expression::Exp {
                                arg: Box::new(random("ETA_V")),
                            },
                        ],
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                initial_state: Default::default(),
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA_ADD".into()),
                },
            }],
            interface: None,
        };
        model.compile().unwrap()
    }

    /// Ten subjects, each with only **two** dose-triggered occasions (never a third), so
    /// `ETA_CL_OCC3` is never realized by any subject in the population — the case this round's
    /// RQ-d light approach predicts should show *population*-level shrinkage near 100% (every
    /// subject's conditional mode for that eta collapses to the same uninformed value, the prior
    /// mean 0), unlike `ETA_CL_OCC1`/`ETA_CL_OCC2`, which real per-subject observation variation
    /// informs differently for each subject.
    fn iov_lumped_diagnostics_population() -> mantra_data::SegmentedPopulation {
        use mantra_data::{DoseAdministration, EventKind, EventRecord};
        use mantra_types::SubjectId;
        let mut records = Vec::new();
        let mut source_row = 0;
        for subject_index in 0..10 {
            let subject = SubjectId(format!("s{subject_index}"));
            let offset = 0.08 * (subject_index as f64 - 4.5);
            let dose = |time: f64, source_row: &mut usize| {
                let record = EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: *source_row,
                    event: EventKind::Dose {
                        administration: DoseAdministration::Iv,
                        amount: Some(100.0),
                        rate: None,
                        duration: None,
                        lag: None,
                        bioavailability: None,
                        tags: Default::default(),
                    },
                };
                *source_row += 1;
                record
            };
            let observation = |time: f64, value: f64, source_row: &mut usize| {
                let record = EventRecord {
                    record_values: Default::default(),
                    nominal_time: None,
                    endpoint: None,
                    subject: subject.clone(),
                    time,
                    order: None,
                    source_row: *source_row,
                    event: EventKind::Observation { value },
                };
                *source_row += 1;
                record
            };
            records.push(dose(0.0, &mut source_row));
            records.push(observation(5.0, 1.213 + offset, &mut source_row));
            records.push(dose(10.0, &mut source_row));
            records.push(observation(15.0, 0.736 - offset, &mut source_row));
        }
        compile_events(&records).unwrap()
    }

    /// Issue #183 round 3, RQ-d (light approach): `compute_population_diagnostics` now reaches an
    /// `iov_lumped` model instead of rejecting it outright, and its ordinary eta-shrinkage math —
    /// no new provenance/marginalization concept — correctly reports a never-realized occasion
    /// group's high population-level shrinkage, exactly as any other structurally-uninformed eta
    /// would. `iov_lumped_groups` cross-references which eta names belong to the one declaration.
    #[test]
    fn compute_population_diagnostics_reaches_an_iov_lumped_model_with_grouped_reporting() {
        let model = iov_lumped_diagnostics_model();
        let population = iov_lumped_diagnostics_population();
        let policy = RuntimePolicy::default();

        let eval = evaluate_population(&model, &population, &policy).unwrap();
        let config = DiagnosticsConfig::default();
        let diag = compute_population_diagnostics(
            &model,
            &population,
            "iov_lumped_diagnostics_hash",
            &policy,
            &eval,
            &config,
        )
        .unwrap();

        assert_eq!(diag.iov_lumped_groups.len(), 1);
        let group = &diag.iov_lumped_groups[0];
        assert_eq!(group.declaration, "CL_IOV");
        assert_eq!(group.parameter, "CL_i");
        assert_eq!(group.max_groups, 3);
        assert_eq!(
            group.group_eta_names,
            vec!["ETA_CL_OCC1", "ETA_CL_OCC2", "ETA_CL_OCC3"]
        );

        let shrinkage = |name: &str| {
            diag.eta_shrinkage
                .iter()
                .find(|s| s.name == name)
                .unwrap_or_else(|| panic!("no eta_shrinkage entry for {name}"))
        };
        let occ1 = shrinkage("ETA_CL_OCC1");
        let occ3 = shrinkage("ETA_CL_OCC3");
        assert!(
            occ3.var_shrinkage_percent > 90.0,
            "never-realized ETA_CL_OCC3 should show near-total population shrinkage, got {}",
            occ3.var_shrinkage_percent
        );
        assert!(
            occ3.empirical_mean.abs() < 1e-6,
            "never-realized ETA_CL_OCC3's EBEs should collapse exactly to the prior mean 0, got {}",
            occ3.empirical_mean
        );
        assert!(
            occ3.var_shrinkage_percent - occ1.var_shrinkage_percent > 20.0,
            "an occasion group real observations inform (OCC1) should shrink noticeably less than \
one no subject ever realizes (OCC3): OCC1={}, OCC3={}",
            occ1.var_shrinkage_percent,
            occ3.var_shrinkage_percent
        );

        for subject in &diag.subjects {
            assert_eq!(subject.eta.len(), model.eta_dimension());
        }
    }

    #[test]
    fn test_custom_and_convenience_likelihood_expected_observation_diagnostics() {
        use mantra_data::load_event_document;
        use mantra_model::load_model_package;

        let model_bytes = include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.model.json"
        );
        let model = load_model_package(model_bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();

        let events_bytes = include_bytes!(
            "../../../validation/custom_likelihood/fixtures/one_compartment_poisson.events.json"
        );
        let events = load_event_document(events_bytes).unwrap().document;
        let population = compile_events(&events.records).unwrap();
        let policy = RuntimePolicy::default();

        let eval = evaluate_population(&model, &population, &policy).unwrap();
        let config = DiagnosticsConfig::default();

        let diag = compute_population_diagnostics(
            &model,
            &population,
            "test_poisson_hash",
            &policy,
            &eval,
            &config,
        )
        .unwrap();

        assert_eq!(diag.residuals.len(), 6);
        for res in &diag.residuals {
            let obs = res.observation.expect("observation present");
            let pred = res.pred.expect("PRED present");
            let ipred = res.ipred.expect("IPRED present");

            // PRED and IPRED must be real continuous expected values, not integers
            assert!(pred > 0.0);
            assert!(ipred > 0.0);
            assert!(
                (pred - pred.round()).abs() > 1e-4,
                "PRED is a continuous expected count"
            );
            assert!(
                (ipred - ipred.round()).abs() > 1e-4,
                "IPRED is a continuous expected count"
            );

            // Residuals are exact differences against expected observations
            let expected_res = obs - pred;
            let expected_ires = obs - ipred;
            assert!((res.res.unwrap() - expected_res).abs() < 1e-12);
            assert!((res.ires.unwrap() - expected_ires).abs() < 1e-12);

            // Pearson weighted residuals match (obs - expected) / sqrt(variance)
            let pred_sd = model.primary_residual().variance(pred, None).sqrt();
            let ipred_sd = model.primary_residual().variance(ipred, None).sqrt();
            assert!((res.wres.unwrap() - expected_res / pred_sd).abs() < 1e-12);
            assert!((res.iwres.unwrap() - expected_ires / ipred_sd).abs() < 1e-12);
        }

        // Test Bernoulli Logit expected observation mechanics
        use mantra_model::{resolve_likelihood, ObservationLikelihood};
        use std::collections::BTreeMap;
        let bernoulli_spec = ObservationLikelihood::BernoulliLogit;
        let bernoulli_res = resolve_likelihood(&bernoulli_spec, &BTreeMap::new()).unwrap();
        let logit_val = 1.25_f64;
        let expected_p = 1.0 / (1.0 + math::exp(-logit_val));
        assert!((bernoulli_res.expected_observation(logit_val, None) - expected_p).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&bernoulli_res.expected_observation(logit_val, None)));

        // Derivative d(p)/d(logit) = p * (1 - p)
        let expected_deriv = expected_p * (1.0 - expected_p);
        assert!(
            (bernoulli_res.expected_observation_derivative(logit_val, None) - expected_deriv).abs()
                < 1e-12
        );
        assert!((bernoulli_res.variance(logit_val, None) - expected_deriv).abs() < 1e-12);
    }

    #[test]
    fn diagnostics_shash_threshold_and_flags() {
        let etas = [-1.2, -0.8, -0.4, 0.0, 0.3, 0.7, 1.1]; // N = 7
                                                           // Default (None): N = 7 < 10 => should not run
        let cfg_default = DiagnosticsConfig {
            npde_replicates: 0,
            npde_seed: None,
            enable_shash: None,
        };
        let should_run_default = cfg_default.enable_shash.unwrap_or(etas.len() >= 10);
        assert!(!should_run_default);

        // Opt-in (Some(true)): should run even though N = 7 < 10
        let cfg_opt_in = DiagnosticsConfig {
            npde_replicates: 0,
            npde_seed: None,
            enable_shash: Some(true),
        };
        let should_run_opt_in = cfg_opt_in.enable_shash.unwrap_or(etas.len() >= 10);
        assert!(should_run_opt_in);

        // Opt-out (Some(false)): should skip even if N = 15 >= 10
        let cfg_opt_out = DiagnosticsConfig {
            npde_replicates: 0,
            npde_seed: None,
            enable_shash: Some(false),
        };
        let should_run_opt_out = cfg_opt_out.enable_shash.unwrap_or(15 >= 10);
        assert!(!should_run_opt_out);
    }
}
