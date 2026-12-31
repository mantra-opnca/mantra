//! Experimental metric-field and uncertainty primitives for issue #39.
//!
//! This module is public only so the checked-in validation executable can exercise it. It is not
//! part of MANTRA's supported API surface and deliberately does not alter the simulation report.
use mantra_types::math;

use mantra_data::SegmentedPopulation;
use mantra_engine::{diagnostics::standard_normal_quantile, KeyedRng};
use mantra_exec::backend::{dispatch, BatchOperation, BatchRequest, Fallback, HostBackend};
use mantra_information::{
    expected_information_fixed_linearized_marginal, expected_information_omega_log_cholesky,
    expected_information_residual_log_positive,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor, SpdPoint,
};
use mantra_model::chart_coordinate::{ChartBlock, ChartCoordinate};
use mantra_model::MarginalApproximation;
use mantra_model::{ExecutableModelPlan, MixtureWeights, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, OdeGradientRealization, ReductionOrder, Result};
use serde::{Deserialize, Serialize};

use crate::metric_assembly::{add_relative_ridge, place_blocks};
use crate::uncertainty::empirical_quantile;

/// The parameter points whose plans a batch of population evaluations holds at once.
const POINTS_AT_ONCE: usize = 1 << 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentalMetricKind {
    ExpectedBlockProduct,
    ObservedLaplaceHessian,
    /// The realized-data observed Hessian of the adaptive Gauss-Hermite population objective
    /// (issue #252). Never the Laplace curvature: a field built for an AGQ fit reports this kind,
    /// and its provenance names the node count.
    ObservedAgqHessian,
    /// The realized-data observed Hessian of the `LaplaceExpectedCurvatureContinuous` population
    /// objective (issue #222). Never the Laplace curvature: a field built for such a fit reports
    /// this kind.
    ObservedExpectedCurvatureHessian,
    /// The observed information of the exact marginal likelihood by Louis' identity (issue #54,
    /// `mantra_information::louis`): a stochastic estimate over the declared chains, with the
    /// default kernels. Never a Laplace curvature, and never qualified: its spectrum is known to
    /// Monte Carlo error only.
    CompleteDataLouis {
        seed: u64,
        chains: usize,
        burn_in_sweeps: usize,
        draws: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NaturalParameterKind {
    FixedReal,
    FixedPositive,
    FixedBounded,
    /// A `greater_than` fixed effect on its shifted-log chart (issue #190).
    FixedGreaterThan,
    FixedLessThan,
    /// A `nonnegative` fixed effect on its square chart (issue #190).
    FixedNonnegative,
    ResidualScale,
    OmegaVariance,
    OmegaCovariance,
    /// A FREM covariate coordinate's mean (issue #212), on the identity chart.
    FremMean,
    /// A categorical FREM level's shift of a covariate coordinate's mean (issue #302), on the
    /// identity chart.
    FremLevelShift,
    /// An ordinal FREM covariate's threshold (issue #302): the first on the identity chart, each
    /// later one through the log of its gap from the one before.
    FremThreshold,
    /// A FREM covariate coordinate's variance, a cell of the joint block (issue #212).
    FremVariance,
    /// A FREM covariate coordinate's covariance with a response effect or another covariate
    /// coordinate, a cell of the joint block (issue #212).
    FremCovariance,
    /// A `population_mixture` class's mixing probability, under `MixtureWeights::Fit` (issue
    /// #175). On the additive-log-ratio simplex chart (`mantra_manifolds::ProbabilitySimplexPoint`).
    MixtureWeight,
    /// An occasion-level effect's variance, a diagonal cell of Pi (issue #319: a first-order law
    /// fit on an occasion-level plan reports it).
    PiVariance,
    /// An off-diagonal cell of Pi (issue #319).
    PiCovariance,
    /// A period-level effect's variance, a diagonal cell of Rho (issue #319).
    RhoVariance,
    /// An off-diagonal cell of Rho (issue #319).
    RhoCovariance,
    /// A variance of one tier of the group chain, in a stage that reports groups on the shared
    /// coordinate list (issue #494); a group fit's own report has its own kinds.
    GroupVariance,
    GroupCovariance,
}

/// Whether a natural parameter is independently estimated, or derived from another declared
/// parameter via covariance replication (issues #98/#186's "same" convenience). Always
/// serialized — never omitted, so a tied parameter's value/uncertainty is reported as an honest,
/// exact copy of its source's rather than silently hidden or fabricated as independent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ParameterDerivation {
    /// Independently estimated — every parameter before issues #98/#186, and every parameter of a
    /// model that declares no covariance replication.
    Independent,
    /// Not independently estimated: this natural-scale value and its reported uncertainty are an
    /// exact function of `source_parameter` via a declared `same` covariance replication.
    TiedTo { source_parameter: String },
    /// A covariance entry a `same` declaration forces to exactly zero (a replica's cross term with
    /// its own source, a sibling replica, or an unrelated effect), or a cross-group entry of a
    /// declared block-diagonal structure (issue #34) — never independently estimated,
    /// and not "tied" to a single other parameter's value either, since it is a structural
    /// constant rather than a copy.
    FixedZero,
    /// Held at `declared_value` by a `mantra_model::held::HeldParameterRequest` (issue #199) —
    /// an *analysis-time choice* not to estimate this parameter this run, distinct from
    /// `FixedZero`'s *model-declared* structural constant. Reports no standard deviation: a held
    /// parameter genuinely has unknown uncertainty (we simply didn't estimate it), and the delta
    /// method would otherwise compute an honest-looking but misleading exact `0.0` from its
    /// all-zero natural-Jacobian row (it depends on no free coordinate) — the issue's own explicit
    /// requirement is to report `None`, never a fabricated data-derived zero SE.
    HeldFixed { declared_value: f64 },
    /// The covariance cell whose *correlation* a `HeldParameterRequest` holds at
    /// `declared_correlation` (issue #325): the correlation is the analysis-time choice, not a
    /// number of the covariance, so the cell itself follows the two variances it is a multiple of
    /// and is estimated through them. Its natural-Jacobian row is the chain rule through the held
    /// chart, so its variance is the delta method's over the free coordinates, reported (unlike
    /// `HeldFixed`).
    HeldCorrelation { declared_correlation: f64 },
    /// The held-out reference class of a `population_mixture` `MixtureWeights::Fit` simplex
    /// (issue #175) — `ProbabilitySimplexPoint`'s own additive-log-ratio chart convention holds
    /// one class (the last) out of the `K - 1` free coordinates. Not `Independent` (it owns no
    /// coordinate of its own — the chart's `K - 1` coordinates already fully parameterize all `K`
    /// probabilities together), and not `TiedTo`/`FixedZero` either (its value is a genuine,
    /// nonlinear function of *every* other class's coordinate — `w_K = 1 - sum_k w_k`, not a copy
    /// or a structural constant). Its natural-Jacobian row is fully populated (depends on every
    /// simplex coordinate, via `ProbabilitySimplexPoint::coordinate_jacobian`'s own reference-row
    /// entries), so — unlike `HeldFixed` — its natural-scale variance is reported, not suppressed.
    MixtureWeightReference { mixture: String },
    /// The variance of an ordinal FREM covariate's latent coordinate (issue #302): its joint
    /// factor's diagonal is fixed at one, which identifies the thresholds' scale, so this cell is
    /// one plus the squared length of the rest of its factor row. It owns no coordinate, and its
    /// natural-Jacobian row is populated, so its variance is reported.
    LatentScale,
    /// The dependent of a declared parameter relation (issue #98) other than `same`: its value is
    /// `relation`'s function of `source_parameter` and `auxiliary_parameter`, which own the
    /// coordinates. It owns none; its natural-Jacobian row is the chain rule through the
    /// relation, so its variance is the delta method's over both, reported.
    Derived {
        relation: String,
        relation_kind: mantra_model::parameter_relations::RelationKind,
        source_parameter: String,
        auxiliary_parameter: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NaturalParameterDescriptor {
    pub parameter: String,
    pub coordinate_parameter: String,
    pub kind: NaturalParameterKind,
    pub chart: String,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
    pub percent_rse_meaningful: bool,
    pub derivation: ParameterDerivation,
    /// The endpoint that owns this residual coordinate (issue #46). Present only for the
    /// residual parameters of a multi-endpoint plan, where the bare parameter id does not say
    /// which endpoint's error model it scales.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParameterPoint {
    pub coordinates: Vec<f64>,
    pub natural_values: Vec<f64>,
    pub natural_jacobian: Vec<Vec<f64>>,
    pub log_abs_natural_jacobian_determinant: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EmpiricalParameterSummary {
    pub parameter: String,
    pub kind: NaturalParameterKind,
    pub chart: String,
    pub estimate_coordinate: f64,
    pub estimate_natural: f64,
    pub coordinate_standard_deviation: f64,
    pub natural_standard_deviation: f64,
    pub natural_quantile_025: f64,
    pub natural_median: f64,
    pub natural_quantile_975: f64,
    pub relative_standard_error_percent: Option<f64>,
    pub relative_standard_error_status: String,
    pub minimum_lower_boundary_distance: Option<f64>,
    pub minimum_upper_boundary_distance: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoxCoxTransform {
    /// `None` is the identity transform, matching PsN's treatment when lambda is close to one.
    pub lambda: Option<f64>,
    pub shift: f64,
}

impl BoxCoxTransform {
    pub fn forward(self, value: f64) -> Result<f64> {
        let Some(lambda) = self.lambda else {
            return Ok(value);
        };
        let shifted = value + self.shift;
        if !shifted.is_finite() || shifted <= 0.0 {
            return Err(MantraError::Validation(
                "Box-Cox input must be finite and positive after shifting".into(),
            ));
        }
        if lambda.abs() < 1e-5 {
            Ok(math::ln(shifted))
        } else {
            Ok((math::powf(shifted, lambda) - 1.0) / lambda)
        }
    }

    pub fn inverse(self, value: f64) -> Result<f64> {
        let Some(lambda) = self.lambda else {
            return Ok(value);
        };
        let shifted = if lambda.abs() < 1e-5 {
            math::exp(value)
        } else {
            let base = lambda * value + 1.0;
            if !base.is_finite() || base <= 0.0 {
                return Err(MantraError::Validation(
                    "Box-Cox inverse is outside its real-valued support".into(),
                ));
            }
            math::powf(base, 1.0 / lambda)
        };
        let result = shifted - self.shift;
        if !result.is_finite() {
            return Err(MantraError::Numerical(
                "Box-Cox inverse produced a non-finite value".into(),
            ));
        }
        Ok(result)
    }

    pub fn log_abs_forward_derivative(self, value: f64) -> Result<f64> {
        let Some(lambda) = self.lambda else {
            return Ok(0.0);
        };
        let shifted = value + self.shift;
        if !shifted.is_finite() || shifted <= 0.0 {
            return Err(MantraError::Validation(
                "Box-Cox derivative requires a positive shifted input".into(),
            ));
        }
        Ok((lambda - 1.0) * math::ln(shifted))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExperimentalMetricProvenance {
    pub kind: ExperimentalMetricKind,
    pub objective: String,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub block_treatment: String,
    pub ridge: f64,
}

pub struct PopulationMetricField<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: ExperimentalMetricKind,
    /// The marginal approximation of the fit this field is built around (issue #252): the
    /// objective `laplace_nll_at` evaluates and the curvature `ObservedAgqHessian` differentiates.
    approximation: MarginalApproximation,
    finite_difference_step: f64,
    ridge: f64,
    /// The declared limits the expected metric is read under (issue #51).
    limits: Option<&'a crate::observation_limits::LimitMetric>,
    /// Each subject's survival to entry, whose own field this one's objective, gradient and
    /// Hessian subtract (issue #401).
    survival_to_entry: Option<&'a SegmentedPopulation>,
}

/// Whether a weight of one of the plan's networks is a coordinate, and not held.
pub(crate) fn has_free_network_weights(model: &ExecutableModelPlan) -> bool {
    let free = model.free_fixed_parameter_ids();
    model
        .model
        .networks
        .iter()
        .flat_map(|network| network.parameters())
        .any(|weight| free.contains(&weight))
}

/// The chart of [`coordinates_of`], each coordinate by what it moves: fixed, residual, Omega,
/// FREM, occasion, period, group and mixture-weight blocks.
pub fn chart_coordinates_of(model: &ExecutableModelPlan) -> Vec<ChartCoordinate> {
    let mut blocks = vec![
        ChartBlock::Fixed,
        ChartBlock::Residual,
        ChartBlock::Omega,
        ChartBlock::Frem,
        ChartBlock::Pi,
        ChartBlock::Rho,
    ];
    blocks.extend((0..model.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
    blocks.push(ChartBlock::MixtureWeights);
    model.chart_coordinates(&blocks)
}

/// The layout whose theta order [`coordinates_of`] is: the single-tier one, with a block for every
/// tier of a group chain.
pub(crate) fn layout_of(
    model: &ExecutableModelPlan,
) -> Result<crate::coordinates::CoordinateLayout> {
    let layout = crate::read_coordinates(model)?.layout().clone();
    if model.group_chain.len() < 2 {
        return Ok(layout);
    }
    let deeper: Vec<usize> = (1..model.group_chain.len())
        .map(|tier| model.group_coordinate_dimension(tier))
        .collect();
    layout.with_deeper_tiers(&deeper)
}

/// [`PopulationMetricField::parameter_names`] of a plan alone: [`chart_coordinates_of`]'s labels.
pub fn coordinate_labels_of(model: &ExecutableModelPlan) -> Result<Vec<String>> {
    Ok(mantra_model::chart_coordinate::labels_of(
        &chart_coordinates_of(model),
    ))
}

/// [`PopulationMetricField::coordinates`] of a plan alone: the chart, not the metric (issue #222's
/// first-order fits report their uncertainty on it too): fixed effects, residual parameters,
/// Omega's free log-Cholesky entries, then FREM, occasion, period, group and mixture-weight blocks.
pub fn coordinates_of(model: &ExecutableModelPlan) -> Result<Vec<f64>> {
    let mut values = model.free_fixed_coordinates();
    values.extend(model.free_residual_log_coordinates());
    // Issues #98/#186/#199: the free (non-replica, non-held) sub-matrix only, matching
    // `apply_coordinates`'s own reduced dimension below.
    values.extend(model.free_omega_chart_point()?.coordinates()?);
    // A FREM plan's covariate block (issue #212), after Omega as in the closures' theta.
    values.extend(model.frem_coordinates());
    // The occasion and period tiers' free sub-blocks (issue #319), after FREM as in the closures'
    // theta and the first-order law's layout.
    if let Some(point) = crate::chart::pi_chart_point(model)? {
        values.extend(point.coordinates()?);
    }
    if let Some(point) = crate::chart::rho_chart_point(model)? {
        values.extend(point.coordinates()?);
    }
    // Every tier of a group chain, outermost first as the plan lists them (issue #494).
    for tier in 0..model.group_chain.len() {
        if model.group_free_dimension(tier) > 0 {
            values.extend(model.free_group_chart_point(tier)?.coordinates()?);
        }
    }
    if let Some(point) = crate::mixture_weight_chart_point(model)? {
        values.extend(point.coordinates()?);
    }
    Ok(values)
}

/// [`PopulationMetricField::apply_coordinates`] of a plan alone: the chart, not the metric (issue #222's
/// first-order fits report their uncertainty on it too).
pub fn apply_coordinates_of(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ExecutableModelPlan> {
    // Issue #199: free (non-held) fixed/residual counts, matching `coordinates()` above.
    let p = model.free_fixed_parameter_ids().len();
    let r = model.free_residual_parameter_ids().len();
    let omega_count = model.omega_coordinate_dimension();
    // A FREM plan's covariate block (issue #212).
    let frem_end = omega_count + model.frem_coordinate_dimension();
    // The occasion and period tiers' free sub-blocks (issue #319), after FREM; zero without them.
    let pi_count = model.pi_coordinate_dimension();
    let rho_count = model.rho_coordinate_dimension();
    let group_count = model.group_chain_coordinate_dimension();
    let o = frem_end + pi_count + rho_count + group_count;
    // Issue #175: `w` is 0 for every non-mixture/`MixtureWeights::Fixed` plan, matching
    // `coordinates()`'s own trailing block.
    let w = crate::mixture_weight_chart_point(model)?
        .map(|point| point.coordinate_dimension())
        .unwrap_or(0);
    if coordinates.len() != p + r + o + w {
        return Err(MantraError::Validation(format!(
            "population metric coordinate dimension mismatch: expected {}, got {}",
            p + r + o + w,
            coordinates.len()
        )));
    }
    // Fixed effects, residual parameters and Omega alone (every single-level plan without FREM or
    // mixture weights): one write, and no recompilation where values reach nothing else
    // (`ExecutableModelPlan::with_free_population_values`, issue #304).
    if frem_end == omega_count && pi_count == 0 && rho_count == 0 && group_count == 0 && w == 0 {
        let lower = model.free_omega_lower_at(&coordinates[p + r..p + r + omega_count])?;
        return model.with_free_population_values(
            &coordinates[..p],
            &coordinates[p..p + r],
            lower.as_deref(),
        );
    }
    let with_fixed = model.with_free_fixed_coordinates(&coordinates[..p])?;
    let with_residual = with_fixed.with_free_residual_log_coordinates(&coordinates[p..p + r])?;
    let with_omega =
        with_residual.with_free_omega_coordinates(&coordinates[p + r..p + r + omega_count])?;
    let with_omega = if frem_end == omega_count {
        with_omega
    } else {
        with_omega.with_frem_coordinates(&coordinates[p + r + omega_count..p + r + frem_end])?
    };
    let pi_start = p + r + frem_end;
    let with_omega = if pi_count == 0 {
        with_omega
    } else {
        with_omega.with_free_pi_coordinates(&coordinates[pi_start..pi_start + pi_count])?
    };
    let rho_start = pi_start + pi_count;
    let mut with_omega = if rho_count == 0 {
        with_omega
    } else {
        with_omega.with_free_rho_coordinates(&coordinates[rho_start..rho_start + rho_count])?
    };
    let mut group_start = rho_start + rho_count;
    for tier in 0..model.group_chain.len() {
        let count = model.group_coordinate_dimension(tier);
        if count > 0 {
            with_omega = with_omega.with_free_group_coordinates(
                tier,
                &coordinates[group_start..group_start + count],
            )?;
        }
        group_start += count;
    }
    if w == 0 {
        Ok(with_omega)
    } else {
        let num_classes = w + 1;
        let point = mantra_manifolds::ProbabilitySimplexPoint::from_coordinates(
            num_classes,
            &coordinates[p + r + o..],
        )
        .map_err(|error| {
            MantraError::Numerical(format!(
                "mixture weight simplex retraction failed at coordinates {:?}: {error}",
                &coordinates[p + r + o..]
            ))
        })?;
        with_omega.with_mixture_weights(point.probabilities)
    }
}

/// How each full `(i, j)` Omega cell of a plan is derived (issues #98/#186/#199/#209/#325), shared
/// by every report that lists Omega's natural cells. Held is checked first, mirroring
/// `expand_omega_like`'s own precedence (mantra-model/src/lib.rs) — `with_held_parameters`
/// guarantees held indices are disjoint from replicas, and held-group validation already requires
/// every held effect's cross-covariance to anything outside its own group to be exactly zero, so
/// the two rules never disagree. A cell touching a held index (its own variance, or its
/// covariance with another effect in the *same* held group) is `HeldFixed`; otherwise, a cell
/// inside the same replica sub-block mirrors its source's corresponding cell exactly (`TiedTo`);
/// any other cell touching a replica index is forced to exactly zero (`FixedZero`); everything
/// else (including a source cell itself) is `Independent`.
pub(crate) struct OmegaCellClassifier<'a> {
    model: &'a ExecutableModelPlan,
    held_indices: std::collections::BTreeSet<usize>,
}

impl<'a> OmegaCellClassifier<'a> {
    pub(crate) fn new(model: &'a ExecutableModelPlan) -> Self {
        let free: std::collections::BTreeSet<usize> =
            model.omega_free_indices().into_iter().collect();
        let replicated: std::collections::BTreeSet<usize> = model
            .omega_replicas
            .iter()
            .flat_map(|replica| replica.replica_indices.iter().copied())
            .collect();
        let held_indices = (0..model.eta_dimension())
            .filter(|index| !free.contains(index) && !replicated.contains(index))
            .collect();
        Self {
            model,
            held_indices,
        }
    }

    fn replica_position(&self, index: usize) -> Option<(usize, usize)> {
        self.model
            .omega_replicas
            .iter()
            .enumerate()
            .find_map(|(group, replica)| {
                replica
                    .replica_indices
                    .iter()
                    .position(|&r| r == index)
                    .map(|offset| (group, offset))
            })
    }

    fn natural_label(&self, a: usize, b: usize) -> String {
        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
        if hi == lo {
            format!("omega_variance[{}]", self.model.eta_ids[hi].0)
        } else {
            format!(
                "omega_covariance[{},{}]",
                self.model.eta_ids[hi].0, self.model.eta_ids[lo].0
            )
        }
    }

    pub(crate) fn derivation(&self, i: usize, j: usize) -> ParameterDerivation {
        let model = self.model;
        let structural_zero = model
            .omega_structure
            .as_ref()
            .is_some_and(|group_of| group_of[i] != group_of[j]);
        // Issue #209: a held interior cell is `HeldFixed` by itself, never its row: both
        // variances and every other cell of its rows are fit.
        let held_cell_kind = model
            .omega_held_cells
            .iter()
            .find(|cell| (cell.i, cell.j) == (i, j));
        let held_cell = held_cell_kind.is_some_and(|cell| !cell.correlation);
        if held_cell || self.held_indices.contains(&i) || self.held_indices.contains(&j) {
            ParameterDerivation::HeldFixed {
                declared_value: model.omega[i][j],
            }
        } else if let Some(cell) = held_cell_kind {
            // A held correlation (issue #325): the cell is estimated through its variances.
            ParameterDerivation::HeldCorrelation {
                declared_correlation: cell.value,
            }
        } else if structural_zero {
            // Issue #34: a cross-group cell of a declared block-diagonal structure.
            ParameterDerivation::FixedZero
        } else {
            match (self.replica_position(i), self.replica_position(j)) {
                (Some((gi, oi)), Some((gj, oj))) if gi == gj => {
                    let replica = &model.omega_replicas[gi];
                    let source_parameter =
                        self.natural_label(replica.source_indices[oi], replica.source_indices[oj]);
                    // A relation between effects (issue #98): the cell is its source's scaled.
                    match crate::relation_rows::effect_cell_relation(model, i, j) {
                        Some((relation, _, _)) => ParameterDerivation::Derived {
                            relation: relation.id.0.clone(),
                            relation_kind: relation.kind,
                            source_parameter,
                            auxiliary_parameter: relation
                                .auxiliary
                                .as_ref()
                                .map(|a| a.0.clone())
                                .unwrap_or_default(),
                        },
                        None => ParameterDerivation::TiedTo { source_parameter },
                    }
                }
                (None, None) => ParameterDerivation::Independent,
                _ => ParameterDerivation::FixedZero,
            }
        }
    }
}

/// [`PopulationMetricField::natural_parameter_descriptors`] of a plan alone: the chart, not the metric (issue #222's
/// first-order fits report their uncertainty on it too).
pub(crate) fn natural_parameter_descriptors_of(
    model: &ExecutableModelPlan,
) -> Result<Vec<NaturalParameterDescriptor>> {
    let mut descriptors = Vec::new();
    // Every declared structural parameter, a held one too (issue #320: it is not a coordinate).
    for id in &model.declared_fixed_parameter_ids() {
        let parameter = model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled fixed parameter");
        let (kind, chart, lower_bound, upper_bound, percent_rse_meaningful) = match parameter.domain
        {
            ParameterDomain::Real => (
                NaturalParameterKind::FixedReal,
                "identity_euclidean".into(),
                None,
                None,
                false,
            ),
            ParameterDomain::Positive => (
                NaturalParameterKind::FixedPositive,
                "log_positive".into(),
                Some(0.0),
                None,
                true,
            ),
            ParameterDomain::Bounded { lower, upper } => (
                NaturalParameterKind::FixedBounded,
                "scaled_logit_bounded".into(),
                Some(lower),
                Some(upper),
                false,
            ),
            // A shifted parameter is not on a ratio scale, so a percent RSE is not
            // meaningful for it (same reasoning as `Real`).
            ParameterDomain::GreaterThan { lower } => (
                NaturalParameterKind::FixedGreaterThan,
                "shifted_log_greater_than".into(),
                Some(lower),
                None,
                false,
            ),
            // Mirror of `GreaterThan`: not a ratio scale, so a percent RSE is not meaningful.
            ParameterDomain::LessThan { upper } => (
                NaturalParameterKind::FixedLessThan,
                "reflected_log_less_than".into(),
                None,
                Some(upper),
                false,
            ),
            // `p = 0` is a legitimate value here, so a percent RSE is not meaningful.
            ParameterDomain::Nonnegative => (
                NaturalParameterKind::FixedNonnegative,
                "square_nonnegative".into(),
                Some(0.0),
                None,
                false,
            ),
        };
        // Issue #199: a held structural parameter is neither independently estimated nor
        // tied to another parameter's value — it is pinned at its own declared value by an
        // analysis-time choice.
        let derivation = if model.held_fixed_parameter_ids.contains(id) {
            ParameterDerivation::HeldFixed {
                declared_value: parameter.value,
            }
        } else if let Some(derivation) = crate::relation_rows::dependent_derivation(model, id) {
            derivation
        } else {
            ParameterDerivation::Independent
        };
        descriptors.push(NaturalParameterDescriptor {
            parameter: id.0.clone(),
            coordinate_parameter: format!("coordinate_{}", id.0),
            kind,
            chart,
            lower_bound,
            upper_bound,
            percent_rse_meaningful,
            derivation,
            endpoint: None,
        });
    }
    for (residual_index, id) in model.residual_parameter_ids().into_iter().enumerate() {
        let parameter = model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == id)
            .expect("compiled residual parameter");
        let (chart, lower_bound, upper_bound) = match parameter.domain {
            // A residual relation's auxiliary (issue #98) is on its own domain's chart.
            ParameterDomain::Nonnegative if model.is_residual_relation_auxiliary(&id) => {
                ("square_nonnegative".into(), Some(0.0), None)
            }
            ParameterDomain::Positive | ParameterDomain::Nonnegative => {
                ("log_positive".into(), Some(0.0), None)
            }
            ParameterDomain::Bounded { lower, upper } => {
                ("scaled_logit_bounded".into(), Some(lower), Some(upper))
            }
            ParameterDomain::Real => ("identity_euclidean".into(), None, None),
            // Residual charts follow the declared domain (`residual_chart_derivatives`).
            ParameterDomain::GreaterThan { lower } => {
                ("shifted_log_greater_than".into(), Some(lower), None)
            }
            ParameterDomain::LessThan { upper } => {
                ("reflected_log_less_than".into(), None, Some(upper))
            }
        };
        let derivation = if model.held_residual_parameter_ids.contains(&id) {
            ParameterDerivation::HeldFixed {
                declared_value: parameter.value,
            }
        } else if let Some(derivation) = crate::relation_rows::dependent_derivation(model, &id) {
            derivation
        } else {
            ParameterDerivation::Independent
        };
        descriptors.push(NaturalParameterDescriptor {
            parameter: id.0.clone(),
            coordinate_parameter: format!("coordinate_{}", id.0),
            kind: NaturalParameterKind::ResidualScale,
            chart,
            lower_bound,
            upper_bound,
            percent_rse_meaningful: matches!(
                parameter.domain,
                ParameterDomain::Positive | ParameterDomain::Nonnegative
            ),
            derivation,
            // A residual relation's auxiliary (issue #98) and a shared hidden chain's own
            // parameter (issue #386) belong to no endpoint.
            endpoint: (model.endpoints.len() > 1)
                .then(|| {
                    model
                        .endpoints
                        .iter()
                        .find(|endpoint| endpoint.residual_range.contains(&residual_index))
                        .map(|endpoint| endpoint.id.0.clone())
                })
                .flatten(),
        });
    }
    let classifier = OmegaCellClassifier::new(model);
    for i in 0..model.eta_dimension() {
        for j in 0..=i {
            let (parameter, kind, meaningful) = if i == j {
                (
                    format!("omega_variance[{}]", model.eta_ids[i].0),
                    NaturalParameterKind::OmegaVariance,
                    true,
                )
            } else {
                (
                    format!(
                        "omega_covariance[{},{}]",
                        model.eta_ids[i].0, model.eta_ids[j].0
                    ),
                    NaturalParameterKind::OmegaCovariance,
                    false,
                )
            };
            let derivation = classifier.derivation(i, j);
            descriptors.push(NaturalParameterDescriptor {
                parameter,
                coordinate_parameter: format!("omega_log_cholesky_{i}_{j}"),
                kind,
                chart: "row_major_log_cholesky_to_omega_lower_triangle".into(),
                derivation,
                lower_bound: (i == j).then_some(0.0),
                upper_bound: None,
                percent_rse_meaningful: meaningful,
                endpoint: None,
            });
        }
    }
    // A FREM plan's covariate block (issue #212): each covariate's mean, then the covariate
    // rows of the joint block, row by row over its lower triangle.
    if let Some(block) = model.frem() {
        descriptors.extend(frem_natural_descriptors(model, block));
    }
    // The occasion and period tiers (issue #319), after FREM as their coordinates are.
    for tier in every_covariance_tier(model) {
        descriptors.extend(tier.descriptors());
    }
    // Issue #175: `MixtureWeights::Fit`'s simplex block. `ProbabilitySimplexPoint`'s own chart
    // convention holds the *last* class out as the reference (`K - 1` free coordinates) — the
    // first `K - 1` classes each own their own `mixture_weight_phi_<a>` coordinate
    // (`Independent`); the reference class does not (`MixtureWeightReference`), matching
    // `coordinate_index_of`'s construction in `uncertainty.rs` (a "not independent" derivation
    // owns no coordinate of its own, but a percent-RSE-meaningful, fully-populated natural-
    // Jacobian row all the same — see that variant's own doc comment).
    if let Some(mixture) = &model.population_mixture {
        if matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. }) {
            let k = mixture.classes.len();
            for (index, class) in mixture.classes.iter().enumerate() {
                let (derivation, coordinate_parameter) = if index + 1 == k {
                    (
                        ParameterDerivation::MixtureWeightReference {
                            mixture: mixture.id.0.clone(),
                        },
                        // Not an actual coordinate (this class owns none of its own — see the
                        // variant's own doc comment); a positional label only, matching how
                        // the Omega loop above labels non-`Independent` entries by natural
                        // position rather than a literal coordinate name.
                        format!("mixture_weight_reference_{index}"),
                    )
                } else {
                    (
                        ParameterDerivation::Independent,
                        format!("mixture_weight_phi_{index}"),
                    )
                };
                // A FREM cell table's weights are its cells' probabilities (issue #302).
                let parameter = match model.frem().and_then(|b| b.categories.as_ref()) {
                    Some(cells) => {
                        format!("frem_cell_probability[{}]", cells.cell_label(index))
                    }
                    None => format!("mixture_weight[{}]", class.id.0),
                };
                descriptors.push(NaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter,
                    kind: NaturalParameterKind::MixtureWeight,
                    chart: "additive_log_ratio_probability_simplex".into(),
                    derivation,
                    lower_bound: Some(0.0),
                    upper_bound: Some(1.0),
                    percent_rse_meaningful: true,
                    endpoint: None,
                });
            }
        }
    }
    Ok(descriptors)
}

/// The structural parameters' natural entries (every declared one, a held one too) and their rows
/// of the rectangular Jacobian, laid out as the structured reports lay them (issue #325): a held
/// parameter's row stays all zero, and each free one owns the next coordinate column. Returns the
/// number of free coordinates written.
pub(crate) fn place_fixed(
    candidate: &ExecutableModelPlan,
    natural_values: &mut Vec<f64>,
    jacobian: &mut [Vec<f64>],
    square_jacobian: &mut [Vec<f64>],
) -> usize {
    let mut next = 0;
    for (index, id) in crate::relation_rows::natural_fixed_ids(candidate)
        .iter()
        .enumerate()
    {
        let parameter = candidate
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled fixed parameter");
        natural_values.push(parameter.value);
        if !candidate.held_fixed_parameter_ids.contains(id) {
            let derivative = parameter.domain.coordinate_derivatives(parameter.value).0;
            jacobian[index][next] = derivative;
            square_jacobian[next][next] = derivative;
            next += 1;
        }
    }
    next
}

/// The residual parameters' natural entries and their rows, as [`place_fixed`] places the structural
/// ones: `coord_offset` is the first residual coordinate column, `natural_offset` the first residual
/// natural row.
pub(crate) fn place_residual(
    candidate: &ExecutableModelPlan,
    coord_offset: usize,
    natural_offset: usize,
    natural_values: &mut Vec<f64>,
    jacobian: &mut [Vec<f64>],
    square_jacobian: &mut [Vec<f64>],
) {
    let mut next = coord_offset;
    for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
        let parameter = candidate
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled residual parameter");
        natural_values.push(parameter.value);
        if !candidate.held_residual_parameter_ids.contains(id) {
            let derivative = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                _ => parameter.domain.coordinate_derivatives(parameter.value).0,
            };
            jacobian[natural_offset + offset][next] = derivative;
            square_jacobian[next][next] = derivative;
            next += 1;
        }
    }
}

/// One name per free coordinate of the structural and Omega blocks, the first two of every
/// structured report's layout (issue #325); the structure's own tiers follow, then
/// [`free_residual_names`].
pub(crate) fn free_fixed_and_omega_names(model: &ExecutableModelPlan) -> Vec<String> {
    let mut names: Vec<String> = model
        .free_fixed_parameter_ids()
        .iter()
        .map(|id| id.0.clone())
        .collect();
    let free_omega = model.omega_free_indices();
    for (a, b) in model.omega_free_coordinate_entries() {
        let (i, j) = (free_omega[a], free_omega[b]);
        names.push(if i == j {
            format!("omega_variance[{}]", model.eta_ids[i].0)
        } else {
            format!(
                "omega_covariance[{},{}]",
                model.eta_ids[i].0, model.eta_ids[j].0
            )
        });
    }
    names
}

/// The free residual coordinates' names.
pub(crate) fn free_residual_names(model: &ExecutableModelPlan) -> Vec<String> {
    model
        .free_residual_parameter_ids()
        .iter()
        .map(|id| id.0.clone())
        .collect()
}

/// The structural parameters' free coordinates a vector of natural values names (`natural_values`
/// is `natural_fixed_ids`' own entries, a held one's ignored).
pub(crate) fn fixed_coordinates_from_natural(
    model: &ExecutableModelPlan,
    natural_values: &[f64],
) -> Result<Vec<f64>> {
    crate::relation_rows::natural_fixed_ids(model)
        .iter()
        .zip(natural_values)
        .filter(|(id, _)| !model.held_fixed_parameter_ids.contains(id))
        .map(|(id, value)| {
            model
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled fixed parameter")
                .domain
                .to_coordinate(*value)
        })
        .collect()
}

/// Omega's free coordinates a vector of natural values names: `natural_values` is the lower
/// triangle of the full matrix. Only the free sub-block is read, so what a caller supplied for a
/// held, replicated or structurally zero cell (an independently perturbed draw, say) is corrected,
/// never fed through (issues #34/#98/#325).
#[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
pub(crate) fn omega_coordinates_from_natural(
    model: &ExecutableModelPlan,
    natural_values: &[f64],
) -> Result<Vec<f64>> {
    let q = model.eta_dimension();
    let mut omega = vec![vec![0.0; q]; q];
    let mut cursor = 0;
    for i in 0..q {
        for j in 0..=i {
            omega[i][j] = natural_values[cursor];
            omega[j][i] = natural_values[cursor];
            cursor += 1;
        }
    }
    let free = model.omega_free_indices();
    if free.is_empty() {
        return Ok(Vec::new());
    }
    let mut sub: Vec<Vec<f64>> = free
        .iter()
        .map(|&i| free.iter().map(|&j| omega[i][j]).collect())
        .collect();
    let pattern = mantra_manifolds::covariance_chart::free_omega_pattern(model)?;
    if let Some(pattern) = &pattern {
        for (i, row) in sub.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                if !pattern.contains(i, j) {
                    *value = 0.0;
                }
            }
        }
    }
    let point = SpdPoint::new(sub)?;
    let point = match pattern {
        Some(pattern) => point.with_pattern(pattern)?,
        None => point,
    };
    point.coordinates()
}

/// The free residual coordinates a vector of natural values names.
pub(crate) fn residual_coordinates_from_natural(
    model: &ExecutableModelPlan,
    natural_values: &[f64],
) -> Result<Vec<f64>> {
    let mut coordinates = Vec::new();
    for (id, value) in model
        .residual_parameter_ids()
        .iter()
        .zip(natural_values)
        .filter(|(id, _)| !model.held_residual_parameter_ids.contains(id))
    {
        let parameter = model
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled residual parameter");
        coordinates.push(match parameter.domain {
            ParameterDomain::Positive | ParameterDomain::Nonnegative => {
                if !value.is_finite() || *value <= 0.0 {
                    return Err(MantraError::Validation(format!(
                        "residual parameter {} must remain positive",
                        id.0
                    )));
                }
                math::ln(*value)
            }
            _ => parameter.domain.to_coordinate(*value)?,
        });
    }
    Ok(coordinates)
}

/// Appends Omega's natural cells (every lower cell of the full matrix, read off the recompiled
/// plan) to `natural_values` and writes their columns of the rectangular Jacobian and the free
/// entries' rows of the square one (issues #98/#186/#199/#209/#325).
#[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
pub(crate) fn place_omega(
    candidate: &ExecutableModelPlan,
    coord_offset: usize,
    natural_offset: usize,
    natural_values: &mut Vec<f64>,
    jacobian: &mut [Vec<f64>],
    square_jacobian: &mut [Vec<f64>],
) -> Result<()> {
    let full_q = candidate.eta_dimension();
    let free_dim = candidate.omega_free_dimension();
    let omega_coordinate_dim = candidate.omega_coordinate_dimension();
    // Full natural values are read directly off the recompiled matrix (already tie-consistent
    // by `resolve_covariance_replication`'s own invariant, rechecked on every recompile) —
    // never independently recomputed for a replica cell.
    for i in 0..full_q {
        for j in 0..=i {
            natural_values.push(candidate.omega[i][j]);
        }
    }
    let free_omega = candidate.free_omega_chart_point()?;
    let (_, free_natural_jacobian) = free_omega.natural_lower_triangle_and_coordinate_jacobian()?;
    // The square block's rows are the natural entries that own a coordinate: every free
    // lower entry, or under a declared block-diagonal structure the within-group ones only
    // (issue #34), whose natural row has the coordinate's own row-major position.
    for (k, (a, b)) in candidate
        .omega_free_coordinate_entries()
        .into_iter()
        .enumerate()
    {
        for (j, value) in free_natural_jacobian[a * (a + 1) / 2 + b]
            .iter()
            .enumerate()
        {
            square_jacobian[coord_offset + k][coord_offset + j] = *value;
        }
    }
    for c in 0..omega_coordinate_dim {
        // Reshape free coordinate c's column into a free_dim x free_dim matrix, expand it to
        // the full eta_dimension() shape (a replica's cell becomes an exact copy of its
        // source's — the same linear, value-independent map `expand_omega_like` uses for
        // natural values), then flatten the expansion's lower triangle into this column of the
        // full rectangular Jacobian.
        let mut column_matrix = vec![vec![0.0; free_dim]; free_dim];
        let mut row = 0;
        for i in 0..free_dim {
            for j in 0..=i {
                column_matrix[i][j] = free_natural_jacobian[row][c];
                column_matrix[j][i] = free_natural_jacobian[row][c];
                row += 1;
            }
        }
        let expanded = candidate.expand_omega_derivative_like(&column_matrix);
        let mut out_row = 0;
        for i in 0..full_q {
            for j in 0..=i {
                jacobian[natural_offset + out_row][coord_offset + c] = expanded[i][j];
                out_row += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
/// [`PopulationMetricField::parameter_point_at`] of a plan alone: the chart, not the metric (issue #222's
/// first-order fits report their uncertainty on it too).
pub(crate) fn parameter_point_at_of(
    model: &ExecutableModelPlan,
    coordinates: &[f64],
) -> Result<ParameterPoint> {
    let candidate = apply_coordinates_of(model, coordinates)?;
    // Issue #199: `natural_values`/`jacobian` still report *every* declared fixed/residual
    // parameter (held or not, matching `natural_parameter_descriptors()`'s own full listing),
    // so these full counts remain — but a held one has no coordinate column of its own
    // (`fixed_coord_of`/`residual_coord_of` are `None` there), so its `jacobian` row stays
    // all-zero (it depends on no free coordinate) rather than reading a `coordinates` index
    // that may not even exist. `free_p`/`free_r` are the coordinate-space (not natural-space)
    // offsets `square_jacobian`/`jacobian`'s columns use.
    // Every declared structural parameter is a natural entry, a held one too (issue #320).
    let declared_fixed = candidate.declared_fixed_parameter_ids();
    let p_full = declared_fixed.len();
    let r_full = candidate.residual_parameter_count();
    let free_fixed_positions = candidate.free_declared_fixed_indices();
    let free_residual_positions = candidate.free_residual_indices();
    let free_p = free_fixed_positions.len();
    let free_r = free_residual_positions.len();
    let mut fixed_coord_of = vec![None; p_full];
    for (coord, &full_index) in free_fixed_positions.iter().enumerate() {
        fixed_coord_of[full_index] = Some(coord);
    }
    let mut residual_coord_of = vec![None; r_full];
    for (coord, &full_index) in free_residual_positions.iter().enumerate() {
        residual_coord_of[full_index] = Some(coord);
    }
    // Issues #98/#186: with covariance replication, `natural_values`/`natural_jacobian` are
    // rectangular (`natural_count` >= `coordinates.len()`: every full Omega entry is reported,
    // but only the free ones have their own coordinate) — never omitted, matching
    // `natural_parameter_descriptors()`'s own full listing. `square_jacobian` is the separate,
    // always-square sub-block (fixed/residual diagonal plus the *reduced* free-Omega chart
    // Jacobian) that is actually locally invertible, and is what the well-posedness check
    // below applies to; "the" determinant of the full rectangular Jacobian is not a
    // meaningful single number once a coordinate has more than one dependent natural entry.
    let full_q = candidate.eta_dimension();
    let omega_coordinate_dim = candidate.omega_coordinate_dimension();
    let full_omega_natural_count = full_q * (full_q + 1) / 2;
    // Issue #175: `population_mixture`'s `MixtureWeights::Fit` simplex block — `k` natural
    // probabilities (every class, `Independent` or the reference), `k - 1` free coordinates,
    // appended after Omega on both sides (matching `coordinates()`'s own trailing order).
    let mixture_weight_count = candidate
        .population_mixture
        .as_ref()
        .filter(|mixture| matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. }))
        .map(|mixture| mixture.classes.len())
        .unwrap_or(0);
    // A FREM plan's covariate block (issue #212): its natural entries after Omega's, its
    // coordinates after Omega's.
    let frem_natural_count = candidate.frem().map_or(0, frem_natural_count);
    let frem_coordinate_dim = candidate.frem_coordinate_dimension();
    // The occasion and period tiers (issue #319): every cell a natural entry, the free ones'
    // coordinates after FREM's.
    let tiers = every_covariance_tier(&candidate);
    let tier_natural_count: usize = tiers.iter().map(CovarianceTier::natural_count).sum();
    let natural_count = p_full
        + r_full
        + full_omega_natural_count
        + frem_natural_count
        + tier_natural_count
        + mixture_weight_count;
    let omega_coord_offset = free_p + free_r;
    let omega_natural_offset = p_full + r_full;
    let mut natural_values = Vec::with_capacity(natural_count);
    let mut square_jacobian = vec![vec![0.0; coordinates.len()]; coordinates.len()];
    let mut jacobian = vec![vec![0.0; coordinates.len()]; natural_count];

    let mut fixed_rows = std::collections::BTreeMap::new();
    for (index, id) in declared_fixed.iter().enumerate() {
        let parameter = candidate
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled fixed parameter");
        natural_values.push(parameter.value);
        if let Some(coord_index) = fixed_coord_of[index] {
            let derivative = parameter.domain.coordinate_derivatives(parameter.value).0;
            square_jacobian[coord_index][coord_index] = derivative;
            jacobian[index][coord_index] = derivative;
        }
        fixed_rows.insert(id.clone(), jacobian[index].clone());
    }
    // A theta relation's dependent (issue #98) owns no coordinate; its row chains through its
    // relation to its source's and auxiliary's.
    if !candidate.parameter_relations.is_empty() {
        crate::relation_rows::fill_dependent_rows(&candidate, &mut fixed_rows, coordinates.len());
        for (index, id) in declared_fixed.iter().enumerate() {
            if candidate.is_relation_dependent(id) {
                jacobian[index] = fixed_rows[id].clone();
            }
        }
    }
    for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
        let parameter = candidate
            .model
            .parameters
            .iter()
            .find(|parameter| parameter.id == *id)
            .expect("compiled residual parameter");
        let natural_index = p_full + offset;
        natural_values.push(parameter.value);
        if let Some(coord_offset) = residual_coord_of[offset] {
            let coord_index = free_p + coord_offset;
            let derivative = if candidate.is_residual_relation_auxiliary(id) {
                parameter.domain.coordinate_derivatives(parameter.value).0
            } else {
                match parameter.domain {
                    ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                    _ => parameter.domain.coordinate_derivatives(parameter.value).0,
                }
            };
            square_jacobian[coord_index][coord_index] = derivative;
            jacobian[natural_index][coord_index] = derivative;
        }
    }
    // A residual relation's dependent (issue #98) owns no coordinate; its row chains through its
    // relation to its source's and auxiliary's.
    if !candidate.residual_fold().is_empty() {
        let residual_ids = candidate.residual_parameter_ids();
        let mut rows: std::collections::BTreeMap<_, _> = residual_ids
            .iter()
            .enumerate()
            .map(|(offset, id)| (id.clone(), jacobian[p_full + offset].clone()))
            .collect();
        crate::relation_rows::fill_dependent_rows_of(
            &candidate,
            mantra_model::parameter_relations::RelationTarget::Residual,
            &mut rows,
            coordinates.len(),
        );
        for (offset, id) in residual_ids.iter().enumerate() {
            if candidate.is_residual_relation_dependent(id) {
                jacobian[p_full + offset] = rows[id].clone();
            }
        }
    }

    place_omega(
        &candidate,
        omega_coord_offset,
        omega_natural_offset,
        &mut natural_values,
        &mut jacobian,
        &mut square_jacobian,
    )?;
    // A relation between effects (issue #98): a dependent cell is `s` times the latent cell the
    // plan holds, so its value and row scale by `s`, and its row gains the auxiliary's column.
    if candidate.parameter_relations.iter().any(|r| {
        matches!(
            r.target,
            mantra_model::parameter_relations::RelationTarget::Effects { .. }
        )
    }) {
        let mut out_row = 0;
        for i in 0..full_q {
            for j in 0..=i {
                if let Some((relation, scale, derivative)) =
                    crate::relation_rows::effect_cell_relation(&candidate, i, j)
                {
                    let row = omega_natural_offset + out_row;
                    let latent = candidate.omega[i][j];
                    natural_values[row] = scale * latent;
                    for value in jacobian[row].iter_mut() {
                        *value *= scale;
                    }
                    let auxiliary = relation.auxiliary.as_ref().expect("an effect relation");
                    if let Some(index) = declared_fixed.iter().position(|id| id == auxiliary) {
                        if let Some(coord) = fixed_coord_of[index] {
                            let parameter = candidate
                                .model
                                .parameters
                                .iter()
                                .find(|p| p.id == *auxiliary)
                                .expect("compiled auxiliary");
                            let chart = parameter.domain.coordinate_derivatives(parameter.value).0;
                            jacobian[row][coord] += latent * derivative * chart;
                        }
                    }
                }
                out_row += 1;
            }
        }
    }

    // Issue #175: `population_mixture`'s `MixtureWeights::Fit` simplex block. `natural_values`
    // gets all `k` class probabilities (matching `natural_parameter_descriptors()`'s own full
    // listing — `Independent` classes and the reference class alike). `jacobian` (rectangular,
    // `k x (k - 1)`) is `ProbabilitySimplexPoint::coordinate_jacobian()`'s full output, reused
    // exactly as `mixture_information.rs`'s own chain-rule chaining does — this row *includes*
    // the reference class (its own row genuinely depends on every phi coordinate, unlike a
    // held/tied entry's all-zero row). `square_jacobian`'s weight block only takes the first
    // `k - 1` rows (the non-reference classes): the standard softmax/ALR sub-Jacobian restricted
    // to non-reference coordinates, invertible whenever every probability is strictly positive
    // (`ProbabilitySimplexPoint::new`'s own validation) — the same "local free-coordinate
    // sub-block only" treatment the Omega block above gives its own free/full split.
    if let Some(block) = candidate.frem() {
        let frem = frem_natural_block(&candidate, block, omega_coord_offset, coordinates.len())?;
        let frem_coord_offset = omega_coord_offset + omega_coordinate_dim;
        let frem_natural_offset = omega_natural_offset + full_omega_natural_count;
        natural_values.extend(frem.values);
        for (row, values) in frem.jacobian.into_iter().enumerate() {
            jacobian[frem_natural_offset + row] = values;
        }
        for (k, row) in frem.owning_rows.iter().enumerate() {
            square_jacobian[frem_coord_offset + k].clone_from(&jacobian[frem_natural_offset + row]);
        }
    }
    let mut tier_coord_offset = omega_coord_offset + omega_coordinate_dim + frem_coordinate_dim;
    let mut tier_natural_offset =
        omega_natural_offset + full_omega_natural_count + frem_natural_count;
    for tier in &tiers {
        tier.place(
            tier_coord_offset,
            tier_natural_offset,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        )?;
        tier_coord_offset += tier.coordinate_count();
        tier_natural_offset += tier.natural_count();
    }
    let weight_coord_offset = tier_coord_offset;
    let weight_natural_offset = tier_natural_offset;
    if mixture_weight_count > 0 {
        let mixture = candidate
            .population_mixture
            .as_ref()
            .expect("mixture_weight_count > 0 implies a population_mixture block");
        let weights = mixture.weights.values().to_vec();
        let k = weights.len();
        natural_values.extend(weights.iter().copied());
        let simplex = mantra_manifolds::ProbabilitySimplexPoint::new(weights)?;
        let weight_jacobian = simplex.coordinate_jacobian()?;
        for row in 0..k {
            for col in 0..(k - 1) {
                jacobian[weight_natural_offset + row][weight_coord_offset + col] =
                    weight_jacobian[row][col];
            }
        }
        for row in 0..(k - 1) {
            for col in 0..(k - 1) {
                square_jacobian[weight_coord_offset + row][weight_coord_offset + col] =
                    weight_jacobian[row][col];
            }
        }
    }

    let determinant = determinant(&square_jacobian);
    if !determinant.is_finite() || determinant.abs() <= f64::MIN_POSITIVE {
        return Err(MantraError::Numerical(
            "coordinate-to-natural Jacobian is singular or non-finite".into(),
        ));
    }
    Ok(ParameterPoint {
        coordinates: coordinates.to_vec(),
        natural_values,
        natural_jacobian: jacobian,
        log_abs_natural_jacobian_determinant: math::ln(determinant.abs()),
    })
}

impl<'a> PopulationMetricField<'a> {
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        kind: ExperimentalMetricKind,
        finite_difference_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        Self::new_with_approximation(
            model,
            population,
            policy,
            MarginalApproximation::LaplaceContinuous,
            kind,
            finite_difference_step,
            ridge,
        )
    }

    /// [`Self::new`] for a fit whose objective is `approximation` (issue #252). A multi-node
    /// approximation turns the observed-Hessian request into `ObservedAgqHessian`, so a curvature
    /// of the adaptive objective is never reported under the Laplace name; the expected-information
    /// metric is unchanged (a declared metric, independent of the objective's resolution) and its
    /// provenance names the fit's objective. Scopes the adaptive grid does not integrate are
    /// explicit errors here.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_approximation(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        approximation: MarginalApproximation,
        kind: ExperimentalMetricKind,
        finite_difference_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        let approximation = approximation.resolve();
        if model.frem().is_some() && kind == ExperimentalMetricKind::ExpectedBlockProduct {
            return Err(MantraError::Unsupported(
                "the expected block-product information does not support a FREM model (issue \
                 #212): its blocks are of the response model without the covariate density; use \
                 the full observed Laplace Hessian"
                    .into(),
            ));
        }
        // The observed Hessian a field reads is its declared objective's.
        let kind = match approximation.kind() {
            mantra_model::ApproximationKind::Laplace => kind,
            mantra_model::ApproximationKind::AdaptiveGaussHermite(_) => {
                mantra_engine::reject_adaptive_quadrature_scope(
                    model,
                    policy,
                    "PopulationMetricField",
                )?;
                match kind {
                    ExperimentalMetricKind::ObservedLaplaceHessian => {
                        ExperimentalMetricKind::ObservedAgqHessian
                    }
                    other => other,
                }
            }
            mantra_model::ApproximationKind::ExpectedCurvature => {
                mantra_engine::expected_curvature::reject_expected_curvature_scope(
                    model,
                    policy,
                    "PopulationMetricField",
                )?;
                match kind {
                    ExperimentalMetricKind::ObservedLaplaceHessian => {
                        ExperimentalMetricKind::ObservedExpectedCurvatureHessian
                    }
                    other => other,
                }
            }
        };
        if !finite_difference_step.is_finite() || finite_difference_step <= 0.0 {
            return Err(MantraError::Validation(
                "metric finite-difference step must be finite and positive".into(),
            ));
        }
        if !ridge.is_finite() || ridge < 0.0 {
            return Err(MantraError::Validation(
                "metric ridge must be finite and nonnegative".into(),
            ));
        }
        Ok(Self {
            model,
            population,
            policy,
            kind,
            approximation,
            finite_difference_step,
            ridge,
            limits: None,
            survival_to_entry: None,
        })
    }

    pub(crate) fn with_limits(
        mut self,
        limits: Option<&'a crate::observation_limits::LimitMetric>,
    ) -> Self {
        self.limits = limits;
        self
    }

    /// This field for a survival-selected fit (issue #401), whose objective divides by each
    /// subject's marginal survival to entry. Only an observed Hessian is of that objective: an
    /// expected or complete-data information is of the scored records alone and is refused.
    pub(crate) fn with_survival_to_entry(
        mut self,
        survival_to_entry: Option<&'a SegmentedPopulation>,
    ) -> Result<Self> {
        if survival_to_entry.is_some()
            && matches!(
                self.kind,
                ExperimentalMetricKind::ExpectedBlockProduct
                    | ExperimentalMetricKind::CompleteDataLouis { .. }
            )
        {
            return Err(MantraError::Unsupported(format!(
                "the {} is of the scored records alone and would leave out the survival-to-entry \
                 term of a survival-selected fit; use the full observed Laplace Hessian (issue \
                 #401)",
                self.operator_label()
            )));
        }
        self.survival_to_entry = survival_to_entry;
        Ok(self)
    }

    /// The field of the survival to entry alone.
    fn survival_field(&self) -> Option<Self> {
        self.survival_to_entry.map(|population| Self {
            population,
            survival_to_entry: None,
            ..*self
        })
    }

    /// Coordinate order is fixed effects, residual parameters, Omega log-Cholesky entries, then —
    /// for a `population_mixture` plan with `MixtureWeights::Fit` — the simplex's additive-log-
    /// ratio chart coordinates (issue #175), matching the exact population closure's typed
    /// information report. Issue #199: a held fixed/residual parameter has no coordinate here at
    /// all, mirroring how a held (or `same`-replicated) Omega entry already has none.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        coordinates_of(self.model)
    }

    /// Coordinate labels in `coordinates()`'s own order — `[<fixed>; <residual>;
    /// omega_log_cholesky_<a>_<b>; mixture_weight_phi_<a>]`, fixed/residual labels named by each
    /// parameter's own domain chart (`ParameterDomain::coordinate_label`), at the *free*
    /// (non-replica) Omega dimension (issues #98/#186). Built directly from the model's static
    /// structure, not by evaluating any subject: naming this metric field's own coordinates
    /// doesn't depend on the Hessian/gradient backend `self.kind` selects, so there is no need to
    /// construct the exact `FullImplicitClosure`/`ImplicitAdjoint` Laplace closure
    /// (`OmegaPrecomputedDerivatives::for_omega`) just to fetch label strings — its own
    /// `theta_parameter_names` uses the identical `omega_free_dimension()` count and would agree,
    /// but evaluating it here would be pure overhead.
    pub fn parameter_names(&self) -> Result<Vec<String>> {
        coordinate_labels_of(self.model)
    }

    /// The chart's coordinates by what each moves, in [`Self::parameter_names`]' order.
    pub fn chart_coordinates(&self) -> Vec<ChartCoordinate> {
        chart_coordinates_of(self.model)
    }

    /// The metric this field declares, as an uncertainty report names it (issue #106).
    pub fn operator_label(&self) -> String {
        match self.kind {
            ExperimentalMetricKind::ObservedLaplaceHessian => "full observed Laplace Hessian",
            ExperimentalMetricKind::ObservedAgqHessian => {
                "full observed adaptive Gauss-Hermite Hessian"
            }
            ExperimentalMetricKind::ObservedExpectedCurvatureHessian => {
                "full observed LaplaceExpectedCurvatureContinuous Hessian"
            }
            ExperimentalMetricKind::ExpectedBlockProduct if self.limits.is_some() => {
                "expected information of the records reported under declared limits"
            }
            ExperimentalMetricKind::ExpectedBlockProduct => "expected block-product information",
            ExperimentalMetricKind::CompleteDataLouis { .. } => {
                "Louis information (complete-data identity over Metropolis-Hastings draws)"
            }
        }
        .into()
    }

    pub fn provenance(&self) -> Result<ExperimentalMetricProvenance> {
        Ok(match self.kind {
            ExperimentalMetricKind::ExpectedBlockProduct if self.limits.is_some() => {
                let limits = self.limits.expect("guarded");
                ExperimentalMetricProvenance {
                    kind: self.kind,
                    objective: self.expected_metric_objective_label(),
                    expectation: limits.expectation(),
                    chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                    random_effect_treatment: "marginalized by the Laplace approximation at each simulated subject's own conditional mode".into(),
                    block_treatment: "dense over every coordinate (cross-information included); a Monte Carlo estimate, its error reported".into(),
                    ridge: self.ridge,
                }
            }
            // Issue #175: `population_mixture` is always `uses_monte_carlo_information()` — no
            // closed-form expected information exists for a K-way class marginal in general — so
            // every block here is a `MonteCarloScore`-family estimator, not the linearized
            // marginal law's information the generic arm reads.
            ExperimentalMetricKind::ExpectedBlockProduct
                if self.model.population_mixture.is_some() =>
            {
                ExperimentalMetricProvenance {
                    kind: self.kind,
                    objective: self.expected_metric_objective_label(),
                    expectation: "blockwise Monte Carlo score-outer-product expected information (issue #175): fixed/Omega/residual via the simulated-replicate score outer product `monte_carlo_score_information` already uses for this plan's own fitting metric; mixture weight block (MixtureWeights::Fit only) via the observed-data BHHH/empirical-score estimator (mixture_weight_bhhh_metric) — no closed-form expected information exists for a K-way class marginal in general".into(),
                    chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky; mixture weight simplex additive-log-ratio".into(),
                    random_effect_treatment: "heterogeneous by declared block provider; no claim of a single exact marginal Fisher metric".into(),
                    block_treatment: "block diagonal across fixed, residual, Omega, and (if MixtureWeights::Fit) the mixture weight simplex; within-block dense".into(),
                    ridge: self.ridge,
                }
            }
            ExperimentalMetricKind::ExpectedBlockProduct
                if mantra_engine::sde_kalman::applies(self.model) =>
            {
                ExperimentalMetricProvenance {
                    kind: self.kind,
                    objective: self.expected_metric_objective_label(),
                    expectation: "blockwise exact expected information of the linearized marginal law of the Kalman innovation law (issue #22), under that law, no simulation: fixed effects dm^T V^-1 dm + 1/2 tr(V^-1 dS V^-1 dS), residual 1/2 tr(V^-1 dS V^-1 dS), Omega 1/2 tr(V^-1 J dOmega J^T V^-1 J dOmega J^T), all at each subject's conditional eta mode through one factor of V".into(),
                    chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                    random_effect_treatment: "marginalized by linearization at each subject's conditional eta mode (V = S + J Omega J^T, S the Kalman law's joint covariance of the records given the random effects, J = dm/deta); an expected information of that linearized law, not the Laplace objective's curvature".into(),
                    block_treatment: "reduced (block-diagonal) Fisher information: block diagonal across fixed, residual, and Omega, the fixed effects' reach into V through J not formed; within-block dense".into(),
                    ridge: self.ridge,
                }
            }
            ExperimentalMetricKind::ExpectedBlockProduct => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: self.expected_metric_objective_label(),
                expectation: format!(
                    "blockwise expected information of the linearized marginal law: {}; Omega and residual at conditional eta modes",
                    crate::geometric_uncertainty_group::LINEARIZED_MARGINAL_FIXED_BLOCK
                ),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "marginalized by linearization at each subject's conditional eta mode (V = J Omega J^T + R, R the working variance); an expected information of that linearized law, not the Laplace objective's curvature".into(),
                block_treatment: "reduced (block-diagonal) Fisher information: block diagonal across fixed, residual, and Omega, the fixed effects' reach into V not formed; within-block dense".into(),
                ridge: self.ridge,
            },
            ExperimentalMetricKind::ObservedAgqHessian => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: self.approximation_label(),
                expectation: "none: realized-data observed Hessian of the adaptive Gauss-Hermite objective".into(),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: format!(
                    "{}; conditional eta modes profiled per subject, every node differentiated through the conditional mode and the Hessian's Cholesky scale (issue #252)",
                    self.approximation_label()
                ),
                block_treatment: "full dense cross-block curvature".into(),
                ridge: self.ridge,
            },
            ExperimentalMetricKind::ObservedExpectedCurvatureHessian => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: self.approximation_label(),
                expectation: "none: realized-data observed Hessian of the expected-curvature Laplace objective".into(),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "conditional eta modes profiled per subject; the expected-information log-determinant differentiated through the conditional mode exactly (issue #222)".into(),
                block_treatment: "full dense cross-block curvature".into(),
                ridge: self.ridge,
            },
            ExperimentalMetricKind::CompleteDataLouis { seed, chains, burn_in_sweeps, draws } => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: "the exact marginal likelihood (no marginal approximation)".into(),
                expectation: format!(
                    "conditional on the realized records, over each subject's random effects given its records (Louis' identity): {draws} Metropolis-Hastings draws per chain, {chains} chains per subject, after {burn_in_sweeps} adapting sweeps, seed {seed}; an observed information, estimated stochastically"
                ),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "integrated exactly in expectation: no Laplace approximation; the latent variable is the individual parameter wherever the plan is mu-referenced".into(),
                block_treatment: "full dense cross-block information".into(),
                ridge: self.ridge,
            },
            ExperimentalMetricKind::ObservedLaplaceHessian => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: mantra_model::population_objective_name(
                    self.model.eta_dimension(),
                    mantra_model::LAPLACE_CONTINUOUS_NAME,
                ),
                expectation: "none: realized-data observed Hessian".into(),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "conditional eta modes profiled per subject; Laplace log-determinant included exactly".into(),
                block_treatment: "full dense cross-block curvature".into(),
                ridge: self.ridge,
            },
        })
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        apply_coordinates_of(self.model, coordinates)
    }

    pub fn metric_at(&self, coordinates: &[f64]) -> Result<MetricTensor> {
        let (mut values, units) = self.unregularized_metric_at(coordinates)?;
        apply_relative_ridge(&mut values, self.ridge, &units)?;
        MetricTensor::new(values)
    }

    /// [`Self::metric_values_at`] with the unit of each coordinate, the two things the ridge and
    /// the metric's spectrum are read from (issue #106).
    pub fn unregularized_metric_at(
        &self,
        coordinates: &[f64],
    ) -> Result<(Vec<Vec<f64>>, Vec<crate::chart_units::ChartUnit>)> {
        let values = self.metric_values_at(coordinates)?;
        // `[fixed; residual; omega; weights]`, as `coordinates()`.
        let units =
            crate::chart_units::laplace_closure_chart_units(&self.apply_coordinates(coordinates)?)?;
        Ok((values, units))
    }

    /// The gradient and Hessian of the objective an observed-Hessian field declares at
    /// `candidate`, its conditional modes solved under `policy`, in `coordinates()`'s order.
    fn observed_gradient_and_hessian(
        &self,
        candidate: &ExecutableModelPlan,
        policy: &RuntimePolicy,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let (mut gradient, mut hessian) = self.scored_gradient_and_hessian(candidate, policy)?;
        if let Some(survival) = self.survival_field() {
            let (g, h) = survival.scored_gradient_and_hessian(candidate, policy)?;
            let values = gradient.iter_mut().chain(hessian.iter_mut().flatten());
            for (value, at_entry) in values.zip(g.iter().chain(h.iter().flatten())) {
                *value -= at_entry;
            }
        }
        Ok((gradient, hessian))
    }

    /// [`Self::observed_gradient_and_hessian`] of this field's own records.
    fn scored_gradient_and_hessian(
        &self,
        candidate: &ExecutableModelPlan,
        policy: &RuntimePolicy,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        Ok(match self.kind {
            ExperimentalMetricKind::ObservedLaplaceHessian
            | ExperimentalMetricKind::ObservedAgqHessian
                if candidate.population_mixture.is_some() =>
            {
                // The class-marginalized observed Hessian of the objective this field declares:
                // the Laplace mixture's, or (issue #252) the class-marginalized adaptive one.
                let closure = match crate::adaptive_closure::mixture_grid(self.approximation)? {
                    Some(nodes) => mantra_information::population_mixture_agq_nll_closure_cached(
                        candidate,
                        self.population,
                        policy,
                        nodes,
                        None,
                    )?,
                    None => mantra_information::population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                        candidate,
                        self.population,
                        policy,
                        None,
                    )?,
                };
                let theta_dim = closure.hessian.information.values.len();
                let w = closure
                    .weight
                    .as_ref()
                    .map(|block| block.gradient.len())
                    .unwrap_or(0);
                let d = theta_dim + w;
                let mut dense = vec![vec![0.0; d]; d];
                for (row, source_row) in dense.iter_mut().zip(&closure.hessian.information.values) {
                    row[..theta_dim].copy_from_slice(source_row);
                }
                if let Some(weight) = &closure.weight {
                    for a in 0..w {
                        for b in 0..w {
                            dense[theta_dim + a][theta_dim + b] = weight.hessian[a][b];
                        }
                        for (c, value) in weight.theta_cross[a].iter().enumerate() {
                            dense[theta_dim + a][c] = *value;
                            dense[c][theta_dim + a] = *value;
                        }
                    }
                }
                let mut gradient = closure.gradient.gradient.values.clone();
                if let Some(weight) = &closure.weight {
                    gradient.extend_from_slice(&weight.gradient);
                }
                (gradient, dense)
            }
            ExperimentalMetricKind::ObservedAgqHessian => {
                let nodes = self.approximation.kind().adaptive_grid().ok_or_else(|| {
                    MantraError::Validation(
                        "ObservedAgqHessian needs a multi-node approximation".into(),
                    )
                })?;
                let closure = mantra_information::population_agq_nll_observed_hessian_cached(
                    candidate,
                    self.population,
                    policy,
                    nodes,
                    None,
                )?;
                let hessian = closure
                    .hessian
                    .ok_or_else(|| {
                        MantraError::Numerical(
                            "the adaptive Gauss-Hermite closure returned no Hessian".into(),
                        )
                    })?
                    .information
                    .values;
                (closure.gradient.gradient.values, hessian)
            }
            ExperimentalMetricKind::ObservedExpectedCurvatureHessian => {
                let closure = mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached(
                    candidate,
                    self.population,
                    policy,
                    None,
                    true,
                )?;
                let hessian = closure
                    .hessian
                    .ok_or_else(|| {
                        MantraError::Numerical(
                            "the expected-curvature Laplace closure returned no Hessian".into(),
                        )
                    })?
                    .information
                    .values;
                (closure.gradient.gradient.values, hessian)
            }
            ExperimentalMetricKind::ObservedLaplaceHessian
                if policy.execution.ode_gradient == OdeGradientRealization::ContractedAdjoint
                    && has_free_network_weights(candidate) =>
            {
                // The same Hessian by the declared realization (issue #455), whose cost does not
                // stop it at a network's weights. A report conditional on them reads the closure.
                let operator =
                    mantra_information::contracted_curvature::PopulationContractedCurvature::new(
                        candidate,
                        self.population,
                        policy,
                        None,
                    )?;
                let gradient = operator.gradient();
                if let Some(failure) = gradient.failed_subjects.first() {
                    return Err(MantraError::Numerical(format!(
                        "the contracted adjoint's observed Hessian: {} subject(s) failed, first {}",
                        gradient.failed_subjects.len(),
                        failure.0,
                    )));
                }
                (
                    gradient.gradient.gradient.values.clone(),
                    operator.matrix()?.0,
                )
            }
            ExperimentalMetricKind::ObservedLaplaceHessian => {
                let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
                    candidate,
                    self.population,
                    policy,
                )?;
                (gradient.gradient.values, hessian.information.values)
            }
            ExperimentalMetricKind::ExpectedBlockProduct => {
                return Err(MantraError::Validation(
                    "an expected information has no observed gradient and Hessian".into(),
                ))
            }
            ExperimentalMetricKind::CompleteDataLouis { .. } => {
                return Err(MantraError::Validation(
                    "a Louis information is a stochastic estimate with no exact gradient and \
                     Hessian to be measured against"
                        .into(),
                ))
            }
        })
    }

    /// What this field's metric at `coordinates` is measured against (issue #297): for an
    /// observed Hessian, the same operator with its modes solved
    /// [`crate::metric_spectrum::REFERENCE_ETA_TOLERANCE_FACTOR`] tighter, at the stationary point
    /// Newton steps reach from `coordinates`. An expected information has none.
    pub(crate) fn stationary_reference(
        &self,
        coordinates: &[f64],
        values: &[Vec<f64>],
        units: &[crate::chart_units::ChartUnit],
    ) -> Result<Option<crate::metric_spectrum::StationaryReference>> {
        if matches!(
            self.kind,
            ExperimentalMetricKind::ExpectedBlockProduct
                | ExperimentalMetricKind::CompleteDataLouis { .. }
        ) {
            return Ok(None);
        }
        let reference_eta_tolerance =
            self.policy.eta_tolerance * crate::metric_spectrum::REFERENCE_ETA_TOLERANCE_FACTOR;
        let polished = RuntimePolicy {
            eta_tolerance: reference_eta_tolerance,
            ..self.policy.clone()
        };
        let objective = |policy: &RuntimePolicy| -> Result<f64> {
            Ok(self
                .laplace_evaluation_under(coordinates, None, policy)?
                .objective)
        };
        let measured = (|| {
            let objective_evaluation_error =
                (objective(self.policy)? - objective(&polished)?).abs();
            crate::metric_spectrum::stationary_reference(
                |point| {
                    let candidate = self.apply_coordinates(point)?;
                    self.observed_gradient_and_hessian(&candidate, &polished)
                },
                coordinates,
                &crate::metric_spectrum::unit_scale(values, units),
                reference_eta_tolerance,
                objective_evaluation_error,
            )
        })();
        measured.map(Some).map_err(|error| {
            MantraError::Numerical(format!(
                "the {} could not be measured against its reference (modes solved to \
                 {reference_eta_tolerance:e}, at the stationary point): {error}",
                self.operator_label()
            ))
        })
    }

    /// The metric matrix at `coordinates` exactly as the declared kind produces it: no ridge and
    /// no positive-definiteness check, so an indefinite observed Hessian is returned as it is
    /// (`metric_at` rejects it). Used by surface exploration to report spectral functionals of
    /// a metric that may legitimately be indefinite away from the optimum.
    pub fn metric_values_at(&self, coordinates: &[f64]) -> Result<Vec<Vec<f64>>> {
        let candidate = self.apply_coordinates(coordinates)?;
        if let (Some(limits), ExperimentalMetricKind::ExpectedBlockProduct) =
            (self.limits, self.kind)
        {
            // The closure's own order, `[fixed; residual; omega]`, is this field's.
            let information = limits.information(&candidate, self.policy)?;
            crate::metric_blocks::record_monte_carlo_blocks(&information);
            return Ok(information.values);
        }
        let values = match self.kind {
            // Issue #175: for a `population_mixture` plan, dispatch to the class-marginalized
            // closure instead — the exact same already-FD-validated observed Hessian `Rtr`/`Bfgs`/
            // `Lbfgs`/`Rbfgs`/`NaturalGradient`/`Fisher` fitting already uses, including its weight
            // block (`.weight.hessian`/`.theta_cross`) when `MixtureWeights::Fit`. Assembled as a
            // *dense* `(theta_dim + w) x (theta_dim + w)` matrix, not block-diagonal: the closure
            // already gives the exact theta-weight cross curvature for free, unlike `Rbfgs`'s own
            // `assemble_metric`, which only has a block-diagonal weight metric (`mixture_weight_bhhh_metric`,
            // no cross terms) available to it.
            ExperimentalMetricKind::ObservedLaplaceHessian
            | ExperimentalMetricKind::ObservedAgqHessian
            | ExperimentalMetricKind::ObservedExpectedCurvatureHessian => {
                self.observed_gradient_and_hessian(&candidate, self.policy)?
                    .1
            }
            // Issue #175: for a `population_mixture` plan, the fixed/Omega/residual blocks route
            // through `crate::monte_carlo_metric` — the exact same Monte Carlo score-outer-product
            // estimator every profiled optimizer's own fitting metric already uses for a mixture
            // plan (`uses_monte_carlo_information()` is always true for one) — instead of the raw
            // `expected_fim_eta_zero`/`expected_information_residual_log_positive`/
            // `expected_information_omega_log_cholesky` functions below, which are not mixture-
            // aware and would reject via `reject_population_mixture_for_information`. The mixture
            // weight block (`MixtureWeights::Fit` only) is appended as a fourth diagonal block via
            // `crate::mixture_weight_bhhh_metric` (the same observed-data BHHH estimator `Rbfgs`'s
            // own `assemble_metric` already uses) — `coordinates()`/`parameter_names()` already
            // count this block, so omitting it here would be a dimension mismatch.
            ExperimentalMetricKind::CompleteDataLouis {
                seed,
                chains,
                burn_in_sweeps,
                draws,
            } => {
                // The latent variable the identity is taken over: the individual parameter
                // wherever the plan is mu-referenced.
                let design = crate::expectation_maximization::MuDesign::new(
                    &candidate,
                    self.population
                        .subjects
                        .iter()
                        .map(mantra_engine::covariates::resolve_subject_covariates)
                        .collect(),
                );
                let centering =
                    crate::expectation_maximization::latent_centering(&candidate, &design)?;
                mantra_information::louis::complete_data_louis_information(
                    &candidate,
                    self.population,
                    self.policy,
                    &centering,
                    &mantra_information::louis::LouisRequest {
                        seed,
                        chains,
                        burn_in_sweeps,
                        draws,
                        ..mantra_information::louis::LouisRequest::default()
                    },
                )?
                .information
                .values
            }
            ExperimentalMetricKind::ExpectedBlockProduct
                if candidate.population_mixture.is_some() =>
            {
                let blocks = crate::monte_carlo_metric(&candidate, self.population, self.policy)?;
                let mut blocks = vec![blocks.fixed, blocks.residual, blocks.omega];
                if candidate
                    .population_mixture
                    .as_ref()
                    .is_some_and(|mixture| matches!(mixture.weights, MixtureWeights::Fit { .. }))
                {
                    blocks.push(crate::mixture_weight_bhhh_metric_for(
                        &candidate,
                        self.population,
                        self.policy,
                        self.approximation,
                    )?);
                }
                place_blocks(&blocks)
            }
            // A plan with process noise (issue #22): the same three blocks of the linearized
            // marginal law, the Kalman law's record covariance `S` in place of `R`, the fixed
            // block carrying the random effects' variance (issue #330) and the diffusion's reach
            // into `S`. Exact, with no simulation.
            ExperimentalMetricKind::ExpectedBlockProduct
                if mantra_engine::sde_kalman::applies(&candidate) =>
            {
                let blocks = mantra_information::kalman_information::linearized_marginal_blocks(
                    &candidate,
                    self.population,
                    self.policy,
                    None,
                )?;
                let mut fixed = blocks.fixed;
                crate::relation_rows::add_effect_scale_information(
                    &candidate,
                    self.population.subjects.len(),
                    &mut fixed,
                );
                place_blocks(&[fixed, blocks.residual, blocks.omega])
            }
            ExperimentalMetricKind::ExpectedBlockProduct => {
                let mut fixed = expected_information_fixed_linearized_marginal(
                    &candidate,
                    self.population,
                    self.policy,
                    None,
                )?;
                crate::relation_rows::add_effect_scale_information(
                    &candidate,
                    self.population.subjects.len(),
                    &mut fixed,
                );
                let residual = expected_information_residual_log_positive(
                    &candidate,
                    self.population,
                    self.policy,
                    self.finite_difference_step,
                )?
                .values;
                let omega = expected_information_omega_log_cholesky(
                    &candidate,
                    self.population,
                    self.policy,
                    self.finite_difference_step,
                )?
                .values;
                place_blocks(&[fixed, residual, omega])
            }
        };
        Ok(values)
    }

    pub fn metric_jet(&self, derivative_step: f64) -> Result<MetricJet> {
        finite_difference_metric_jet(&self.coordinates()?, derivative_step, &|coordinates| {
            self.metric_at(coordinates)
        })
    }

    pub fn connection(&self, derivative_step: f64) -> Result<LeviCivitaConnection> {
        levi_civita_connection(&self.metric_jet(derivative_step)?)
    }

    /// The population objective at `coordinates` under this field's declared marginal
    /// approximation. The name is historical (every metric field implements it for the pipelines
    /// that draw and compare objective values): for an adaptive Gauss-Hermite fit it is the AGQ
    /// objective, never the Laplace one (issue #252).
    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        Ok(self.laplace_evaluation_at(coordinates)?.objective)
    }

    /// [`Self::laplace_nll_at`] with what it says of each subject's mode search: a subject
    /// whose search stopped short is in the value, and named (issue #283).
    pub fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        self.laplace_evaluation_from(coordinates, None)
    }

    /// [`Self::laplace_evaluation_at`] with each mode search started at its block's mode in
    /// `starts`; a block without one, and every block under `None`, starts cold.
    pub fn laplace_evaluation_from(
        &self,
        coordinates: &[f64],
        starts: Option<&crate::fitted_modes::FittedModes>,
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        self.laplace_evaluation_under(coordinates, starts, self.policy)
    }

    fn laplace_evaluation_under(
        &self,
        coordinates: &[f64],
        starts: Option<&crate::fitted_modes::FittedModes>,
        policy: &RuntimePolicy,
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        let candidate = self.apply_coordinates(coordinates)?;
        let evaluation = mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
            &candidate,
            self.population,
            policy,
            self.approximation,
            starts.map(|starts| &starts.subjects),
            None,
            starts.map(|starts| &starts.classes),
        )?;
        let mut scored = Self::objective_of(&evaluation)?;
        if let Some(population) = self.survival_to_entry {
            crate::entry_selection::require_every_subject(&evaluation, "the scored records")?;
            scored.objective += crate::entry_selection::added_value(
                &candidate,
                population,
                policy,
                self.approximation,
            )?;
        }
        Ok(scored)
    }

    fn objective_of(
        evaluation: &mantra_engine::PopulationEvaluation,
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        Ok(mantra_information::ObjectiveEvaluation {
            objective: evaluation.objective_value()?,
            blocks: mantra_information::block_evaluations::of_population_evaluation(evaluation),
        })
    }

    /// Refuses by name a field whose points [`Self::laplace_evaluations_from`] does not evaluate
    /// together, or whose solves the installed back end has no form of (issue #480).
    pub(crate) fn check_together(&self) -> Result<()> {
        if self.survival_to_entry.is_some() {
            return Err(MantraError::Unsupported(format!(
                "points of {} are not evaluated together (issue #401)",
                self.approximation_label()
            )));
        }
        if !matches!(
            self.approximation.kind(),
            mantra_model::ApproximationKind::Laplace
        ) {
            return Err(MantraError::Unsupported(format!(
                "points of {} are not evaluated together, only {}'s",
                self.approximation_label(),
                mantra_model::LAPLACE_CONTINUOUS_NAME
            )));
        }
        mantra_engine::check_populations_together(self.model, self.policy)
    }

    /// [`Self::laplace_evaluation_from`] of every point, in order and bit for bit, their mode
    /// searches run together ([`mantra_engine::evaluate_populations_together`]). `Err` where
    /// [`Self::check_together`] refuses; a point's failure is its own.
    pub(crate) fn laplace_evaluations_from(
        &self,
        points: &[Vec<f64>],
        starts: Option<&crate::fitted_modes::FittedModes>,
    ) -> Result<Vec<Result<mantra_information::ObjectiveEvaluation>>> {
        self.check_together()?;
        let modes = starts.map(|starts| &starts.subjects);
        let mut found = Vec::with_capacity(points.len());
        // A turn's plans are held at once.
        for turn in points.chunks(POINTS_AT_ONCE) {
            let plans = mantra_exec::map(mantra_exec::Axis::Point, turn, |point| {
                self.apply_coordinates(point)
            });
            let placed: Vec<_> = plans.iter().flatten().map(|plan| (plan, modes)).collect();
            let evaluations = mantra_engine::evaluate_populations_together(
                &placed,
                self.population,
                self.policy,
            )?;
            let mut evaluations = evaluations.into_iter();
            for plan in plans {
                found.push(plan.and_then(|_| {
                    let evaluation = evaluations.next().expect("one evaluation a plan")?;
                    Self::objective_of(&evaluation)
                }));
            }
        }
        Ok(found)
    }

    /// What one of this field's Laplace blocks is: a subject, whose mode search under a
    /// `population_mixture` is every class's.
    pub fn block_kind(&self) -> mantra_information::BlockKind {
        mantra_information::BlockKind::Subject
    }

    /// The marginal approximation this field's objective and observed curvature use.
    pub fn marginal_approximation(&self) -> MarginalApproximation {
        self.approximation
    }

    /// The name of the objective this field's values and observed curvature belong to.
    pub(crate) fn objective_label(&self) -> String {
        self.approximation_label()
    }

    fn approximation_label(&self) -> String {
        // Every approximation of a plan with no random effect is the likelihood itself (#389).
        if self.model.eta_dimension() == 0 {
            return mantra_model::FIXED_EFFECTS_LIKELIHOOD_NAME.to_string();
        }
        match self.approximation.kind() {
            mantra_model::ApproximationKind::AdaptiveGaussHermite(nodes) => format!(
                "{} ({}, {} nodes per subject)",
                mantra_model::ADAPTIVE_GAUSS_HERMITE_NAME,
                nodes.label(),
                nodes
                    .nodes_per_dimension
                    .pow(self.model.eta_dimension() as u32)
            ),
            mantra_model::ApproximationKind::ExpectedCurvature => {
                mantra_model::LAPLACE_EXPECTED_CURVATURE_NAME.to_string()
            }
            mantra_model::ApproximationKind::Laplace => {
                mantra_model::LAPLACE_CONTINUOUS_NAME.to_string()
            }
        }
    }

    fn expected_metric_objective_label(&self) -> String {
        format!(
            "none: optimization-style metric evaluated around a {} fit",
            self.approximation_label()
        )
    }

    pub fn natural_parameter_descriptors(&self) -> Result<Vec<NaturalParameterDescriptor>> {
        natural_parameter_descriptors_of(self.model)
    }

    pub fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        parameter_point_at_of(self.model, coordinates)
    }

    #[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
    pub fn coordinates_from_natural_values(&self, natural_values: &[f64]) -> Result<Vec<f64>> {
        // Every declared structural parameter, as `parameter_point_at` lists them (issue #320).
        let declared_fixed = self.model.declared_fixed_parameter_ids();
        let p = declared_fixed.len();
        let residual_ids = self.model.residual_parameter_ids();
        let r = residual_ids.len();
        // The FULL natural Omega entry count, matching `natural_parameter_descriptors()`'s own
        // listing (issues #98/#186: every natural entry is always reported, replicas included —
        // never omitted — so this input is always full-dimension, not the reduced free count).
        let q = self.model.eta_dimension();
        let o = q * (q + 1) / 2;
        // Issue #175: `population_mixture`'s `MixtureWeights::Fit` simplex block — `k` natural
        // probabilities appended after Omega, matching `parameter_point_at`'s own trailing order.
        let k = self
            .model
            .population_mixture
            .as_ref()
            .filter(|mixture| matches!(mixture.weights, mantra_model::MixtureWeights::Fit { .. }))
            .map(|mixture| mixture.classes.len())
            .unwrap_or(0);
        // A FREM plan's covariate block (issue #212) between Omega's and the weights.
        let f = self.model.frem().map_or(0, frem_natural_count);
        if natural_values.len() != p + r + o + f + k {
            return Err(MantraError::Validation(format!(
                "natural parameter dimension mismatch: expected {}, got {}",
                p + r + o + f + k,
                natural_values.len()
            )));
        }
        let mut coordinates = Vec::with_capacity(natural_values.len());
        // A held parameter or a relation's dependent (issue #98) is a natural entry with no
        // coordinate: only the free ones are solved for.
        let free = self.model.free_declared_fixed_indices();
        for (id, value) in free
            .iter()
            .map(|&index| (&declared_fixed[index], &natural_values[index]))
        {
            let parameter = self
                .model
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled fixed parameter");
            coordinates.push(parameter.domain.to_coordinate(*value)?);
        }
        // A held residual parameter or a residual relation's dependent (issue #98) is a natural
        // entry with no coordinate.
        let free_residual = self.model.free_residual_indices();
        for (id, value) in free_residual
            .iter()
            .map(|&index| (&residual_ids[index], &natural_values[p + index]))
        {
            if self.model.is_residual_relation_auxiliary(id) {
                let domain = self
                    .model
                    .model
                    .parameters
                    .iter()
                    .find(|parameter| parameter.id == *id)
                    .expect("compiled residual parameter")
                    .domain;
                coordinates.push(domain.to_coordinate(*value)?);
                continue;
            }
            let parameter = self
                .model
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled residual parameter");
            coordinates.push(match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => {
                    if !value.is_finite() || *value <= 0.0 {
                        return Err(MantraError::Validation(format!(
                            "residual parameter {} must remain positive",
                            id.0
                        )));
                    }
                    math::ln(*value)
                }
                _ => parameter.domain.to_coordinate(*value)?,
            });
        }
        let mut omega = vec![vec![0.0; q]; q];
        let mut cursor = p + r;
        for i in 0..q {
            for j in 0..=i {
                omega[i][j] = natural_values[cursor];
                omega[j][i] = natural_values[cursor];
                cursor += 1;
            }
        }
        // Issues #98/#186: self-heal rather than trust the caller. A replica's natural value is
        // never independently free (`resolve_covariance_replication`'s own invariant), so extract
        // only the free sub-block's supplied values and solve for coordinates from those — any
        // replica/cross-block entries the caller supplied (e.g. from an independently perturbed
        // uncertainty-simulation draw) are silently corrected rather than fed through as if valid.
        let free_indices = self.model.omega_free_indices();
        let mut free_omega: Vec<Vec<f64>> = free_indices
            .iter()
            .map(|&i| free_indices.iter().map(|&j| omega[i][j]).collect())
            .collect();
        // Issue #34: a declared structural zero is corrected the same way, never fed through.
        let pattern = mantra_manifolds::covariance_chart::free_omega_pattern(self.model)?;
        if let Some(pattern) = &pattern {
            for (i, row) in free_omega.iter_mut().enumerate() {
                for (j, value) in row.iter_mut().enumerate() {
                    if !pattern.contains(i, j) {
                        *value = 0.0;
                    }
                }
            }
        }
        let point = SpdPoint::new(free_omega)?;
        let point = match pattern {
            Some(pattern) => point.with_pattern(pattern)?,
            None => point,
        };
        coordinates.extend(point.coordinates()?);
        if let Some(block) = self.model.frem() {
            coordinates.extend(frem_coordinates_from_natural(
                block,
                &omega,
                &natural_values[p + r + o..p + r + o + f],
            )?);
        }
        if k > 0 {
            let weights = natural_values[p + r + o + f..p + r + o + f + k].to_vec();
            coordinates
                .extend(mantra_manifolds::ProbabilitySimplexPoint::new(weights)?.coordinates()?);
        }
        Ok(coordinates)
    }
}

/// Diagonally loads a metric's values by `ridge * max(|diagonal value|, one unit of information
/// in the coordinate's own chart unit)` in place (`chart_units`, issue #278; that unit is `1` for
/// a unit-free coordinate, which is what this was for every coordinate). Shared by every metric
/// field's `metric_at`.
pub(crate) fn apply_relative_ridge(
    values: &mut [Vec<f64>],
    ridge: f64,
    units: &[crate::chart_units::ChartUnit],
) -> Result<()> {
    let floors = crate::chart_units::metric_floors(units, values.len())?;
    add_relative_ridge(values, ridge, &floors);
    Ok(())
}

pub(crate) fn determinant(matrix: &[Vec<f64>]) -> f64 {
    let mut work = matrix.to_vec();
    let mut determinant = 1.0;
    for column in 0..work.len() {
        let pivot = (column..work.len())
            .max_by(|&a, &b| work[a][column].abs().total_cmp(&work[b][column].abs()));
        let Some(pivot) = pivot else {
            return 0.0;
        };
        if work[pivot][column] == 0.0 {
            return 0.0;
        }
        if pivot != column {
            work.swap(pivot, column);
            determinant = -determinant;
        }
        let diagonal = work[column][column];
        determinant *= diagonal;
        let pivot_tail = work[column][column + 1..].to_vec();
        for row in work.iter_mut().skip(column + 1) {
            let factor = row[column] / diagonal;
            for (value, pivot_value) in row.iter_mut().skip(column + 1).zip(&pivot_tail) {
                *value -= factor * pivot_value;
            }
        }
    }
    determinant
}

pub fn affine_draw(
    coordinates: &[f64],
    metric: &MetricTensor,
    standard_normal: &[f64],
    scale: f64,
) -> Result<Vec<f64>> {
    if !scale.is_finite() || scale <= 0.0 || coordinates.len() != metric.dimension() {
        return Err(MantraError::Validation(
            "invalid affine uncertainty draw configuration".into(),
        ));
    }
    let tangent = metric.whiten_standard_normal(standard_normal)?;
    Ok(coordinates
        .iter()
        .zip(tangent)
        .map(|(base, delta)| base + scale * delta)
        .collect())
}

/// Second-order coordinate approximation to `Exp_x(v)`:
/// `x^k + v^k - 1/2 Gamma^k_ij v^i v^j`.
pub fn connection_corrected_draw(
    coordinates: &[f64],
    metric: &MetricTensor,
    connection: &LeviCivitaConnection,
    standard_normal: &[f64],
    scale: f64,
) -> Result<Vec<f64>> {
    let tangent = metric.whiten_standard_normal(standard_normal)?;
    let n = coordinates.len();
    if n != tangent.len()
        || connection.coefficients.len() != n
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Err(MantraError::Validation(
            "connection-corrected uncertainty draw dimension mismatch".into(),
        ));
    }
    let velocity: Vec<f64> = tangent.into_iter().map(|value| scale * value).collect();
    let mut draw = coordinates.to_vec();
    for k in 0..n {
        let mut correction = 0.0;
        for i in 0..n {
            for j in 0..n {
                correction += connection.coefficients[k][i][j] * velocity[i] * velocity[j];
            }
        }
        draw[k] += velocity[k] - 0.5 * correction;
        if !draw[k].is_finite() {
            return Err(MantraError::Numerical(
                "connection-corrected draw produced non-finite coordinates".into(),
            ));
        }
    }
    Ok(draw)
}

pub fn standard_normal_draws(seed: u64, count: usize, dimension: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|replicate| {
            let mut rng = KeyedRng::new(
                seed,
                Some("geometric-uncertainty-v1"),
                replicate,
                "__population__",
                "tangent_standard_normal",
            );
            rng.sample_standard_normal_vector(dimension)
        })
        .collect()
}

fn pearson_correlation(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return None;
    }
    let x_mean = x.iter().sum::<f64>() / x.len() as f64;
    let y_mean = y.iter().sum::<f64>() / y.len() as f64;
    let mut numerator = 0.0;
    let mut x_sum = 0.0;
    let mut y_sum = 0.0;
    for (&x_value, &y_value) in x.iter().zip(y) {
        let x_delta = x_value - x_mean;
        let y_delta = y_value - y_mean;
        numerator += x_delta * y_delta;
        x_sum += x_delta * x_delta;
        y_sum += y_delta * y_delta;
    }
    let denominator = (x_sum * y_sum).sqrt();
    (denominator.is_finite() && denominator > 0.0).then_some(numerator / denominator)
}

pub fn fit_box_cox_transforms(
    samples: &[Vec<f64>],
    fitted_values: &[f64],
) -> Result<Vec<BoxCoxTransform>> {
    if samples.len() < 2
        || fitted_values.is_empty()
        || samples
            .iter()
            .any(|sample| sample.len() != fitted_values.len())
    {
        return Err(MantraError::Validation(
            "Box-Cox fitting requires at least two equal-dimension samples".into(),
        ));
    }
    let normal_scores: Vec<f64> = (0..samples.len())
        .map(|index| standard_normal_quantile((index as f64 + 0.5) / samples.len() as f64))
        .collect();
    let mut result = Vec::with_capacity(fitted_values.len());
    for column in 0..fitted_values.len() {
        let values: Vec<f64> = samples.iter().map(|sample| sample[column]).collect();
        let minimum = values
            .iter()
            .copied()
            .chain(std::iter::once(fitted_values[column]))
            .fold(f64::INFINITY, f64::min);
        let shift = (1e-5 - minimum).max(0.0);
        let mut best: Option<(f64, f64)> = None;
        // Match PsN's DIRECT search: resolution 0.2 over [-3, 3] → 31 grid points.
        // (resolutionlambda=0.2, absmaxlambda=3 in PsN's empirical_statistics)
        for grid_index in 0..=30 {
            let lambda = -3.0 + grid_index as f64 * 0.2;
            let transform = BoxCoxTransform {
                lambda: Some(lambda),
                shift,
            };
            let mut transformed = values
                .iter()
                .map(|&value| transform.forward(value))
                .collect::<Result<Vec<_>>>()?;
            transformed.sort_by(f64::total_cmp);
            if let Some(correlation) = pearson_correlation(&transformed, &normal_scores) {
                if best.is_none_or(|(best_correlation, _)| correlation > best_correlation) {
                    best = Some((correlation, lambda));
                }
            }
        }
        let Some((_, lambda)) = best else {
            result.push(BoxCoxTransform {
                lambda: None,
                shift: 0.0,
            });
            continue;
        };
        if (lambda - 1.0).abs() < 0.2 {
            result.push(BoxCoxTransform {
                lambda: None,
                shift: 0.0,
            });
        } else {
            result.push(BoxCoxTransform {
                lambda: Some(lambda),
                shift,
            });
        }
    }
    Ok(result)
}

pub fn apply_box_cox(values: &[f64], transforms: &[BoxCoxTransform]) -> Result<Vec<f64>> {
    if values.len() != transforms.len() {
        return Err(MantraError::Validation(
            "Box-Cox transform dimension mismatch".into(),
        ));
    }
    values
        .iter()
        .zip(transforms)
        .map(|(&value, &transform)| transform.forward(value))
        .collect()
}

pub fn invert_box_cox(values: &[f64], transforms: &[BoxCoxTransform]) -> Result<Vec<f64>> {
    if values.len() != transforms.len() {
        return Err(MantraError::Validation(
            "Box-Cox inverse dimension mismatch".into(),
        ));
    }
    values
        .iter()
        .zip(transforms)
        .map(|(&value, &transform)| transform.inverse(value))
        .collect()
}

pub fn box_cox_log_abs_jacobian(
    natural_values: &[f64],
    transforms: &[BoxCoxTransform],
) -> Result<f64> {
    if natural_values.len() != transforms.len() {
        return Err(MantraError::Validation(
            "Box-Cox Jacobian dimension mismatch".into(),
        ));
    }
    natural_values
        .iter()
        .zip(transforms)
        .map(|(&value, &transform)| transform.log_abs_forward_derivative(value))
        .sum()
}

fn empirical_standard_deviation(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / (values.len() - 1) as f64)
        .sqrt()
}

pub fn summarize_parameter_draws(
    descriptors: &[NaturalParameterDescriptor],
    fitted: &ParameterPoint,
    draws: &[ParameterPoint],
) -> Result<Vec<EmpiricalParameterSummary>> {
    if draws.is_empty()
        || descriptors.len() != fitted.coordinates.len()
        || draws.iter().any(|draw| {
            draw.coordinates.len() != descriptors.len()
                || draw.natural_values.len() != descriptors.len()
        })
    {
        return Err(MantraError::Validation(
            "parameter summaries require non-empty equal-dimension draws".into(),
        ));
    }
    let mut summaries = Vec::with_capacity(descriptors.len());
    for (index, descriptor) in descriptors.iter().enumerate() {
        let coordinate_values: Vec<f64> =
            draws.iter().map(|draw| draw.coordinates[index]).collect();
        let natural_values: Vec<f64> = draws
            .iter()
            .map(|draw| draw.natural_values[index])
            .collect();
        let natural_sd = empirical_standard_deviation(&natural_values);
        let rse = descriptor
            .percent_rse_meaningful
            .then(|| {
                let estimate = fitted.natural_values[index];
                (estimate != 0.0).then_some(100.0 * natural_sd / estimate.abs())
            })
            .flatten();
        summaries.push(EmpiricalParameterSummary {
            parameter: descriptor.parameter.clone(),
            kind: descriptor.kind,
            chart: descriptor.chart.clone(),
            estimate_coordinate: fitted.coordinates[index],
            estimate_natural: fitted.natural_values[index],
            coordinate_standard_deviation: empirical_standard_deviation(&coordinate_values),
            natural_standard_deviation: natural_sd,
            natural_quantile_025: empirical_quantile(&natural_values, 0.025),
            natural_median: empirical_quantile(&natural_values, 0.5),
            natural_quantile_975: empirical_quantile(&natural_values, 0.975),
            relative_standard_error_percent: rse,
            relative_standard_error_status: if rse.is_some() {
                "reported_for_natural_ratio_scale".into()
            } else {
                "omitted_for_non_ratio_or_coupled_quantity".into()
            },
            minimum_lower_boundary_distance: descriptor.lower_bound.map(|bound| {
                natural_values
                    .iter()
                    .map(|value| value - bound)
                    .fold(f64::INFINITY, f64::min)
            }),
            minimum_upper_boundary_distance: descriptor.upper_bound.map(|bound| {
                natural_values
                    .iter()
                    .map(|value| bound - value)
                    .fold(f64::INFINITY, f64::min)
            }),
        });
    }
    Ok(summaries)
}

/// The normalized importance weights of `log_weights` and their effective sample size.
///
/// This is the [`BatchOperation::ImportanceWeights`] operation of the execution contract (issue
/// #17, `docs/execution-contract.md`), run on the host backend as a left fold over the draws: the
/// one request the workspace makes through that boundary, and the operation issue #88 names
/// first. A draw whose weight is not finite is the caller's error here and never reaches it.
pub fn normalize_log_weights(log_weights: &[f64]) -> Result<(Vec<f64>, f64)> {
    if log_weights.is_empty() || log_weights.iter().any(|value| !value.is_finite()) {
        return Err(MantraError::Validation(
            "SIR log weights must be non-empty and finite".into(),
        ));
    }
    let outcome = dispatch(
        &HostBackend,
        &BatchRequest::new(
            BatchOperation::ImportanceWeights { log_weights },
            ReductionOrder::OrderedLeftFold,
        ),
        Fallback::Refuse,
    )?;
    let ess = outcome
        .effective_sample_size
        .expect("importance weights come with their effective sample size");
    Ok((outcome.values, ess))
}

pub fn deterministic_resample_indices(
    weights: &[f64],
    count: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    if weights.is_empty()
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err(MantraError::Validation(
            "SIR resampling weights must be finite, nonnegative, and normalized".into(),
        ));
    }
    let mut rng = KeyedRng::new(
        seed,
        Some("geometric-uncertainty-v1"),
        0,
        "__population__",
        "sir_resampling",
    );
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        let target = rng.sample_uniform();
        let mut cumulative = 0.0;
        let mut selected = weights.len() - 1;
        for (index, weight) in weights.iter().enumerate() {
            cumulative += weight;
            if target <= cumulative {
                selected = index;
                break;
            }
        }
        result.push(selected);
    }
    Ok(result)
}

pub fn deterministic_resample_without_replacement(
    weights: &[f64],
    count: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    if count > weights.len()
        || weights.is_empty()
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err(MantraError::Validation(
            "invalid SIR resampling-without-replacement configuration".into(),
        ));
    }
    let mut remaining = weights.to_vec();
    let mut total = remaining.iter().sum::<f64>();
    let mut rng = KeyedRng::new(
        seed,
        Some("geometric-uncertainty-v2"),
        0,
        "__population__",
        "sir_resampling_without_replacement",
    );
    let mut result = Vec::with_capacity(count);
    for _ in 0..count {
        if !total.is_finite() || total <= 0.0 {
            return Err(MantraError::Numerical(
                "SIR weights were exhausted before resampling completed".into(),
            ));
        }
        let target = rng.sample_uniform() * total;
        let mut cumulative = 0.0;
        let mut selected = None;
        for (index, weight) in remaining.iter().enumerate() {
            cumulative += *weight;
            if *weight > 0.0 && target <= cumulative {
                selected = Some(index);
                break;
            }
        }
        let selected = selected.unwrap_or_else(|| {
            remaining
                .iter()
                .rposition(|weight| *weight > 0.0)
                .expect("positive total implies a positive weight")
        });
        total -= remaining[selected];
        remaining[selected] = 0.0;
        result.push(selected);
    }
    Ok(result)
}

crate::uncertainty_pipeline::impl_descriptor_view!(NaturalParameterDescriptor);
crate::uncertainty_pipeline::impl_metric_field_adapter!(
    PopulationMetricField<'_>,
    NaturalParameterDescriptor,
    stationary_reference
);

/// The number of natural entries a FREM block reports (issue #212): each covariate's mean, each
/// categorical level's shift of a covariate coordinate (issue #302), then the lower triangle of
/// each covariate row of the joint block.
/// Which covariance a [`CovarianceTier`] is (issue #325): the occasion block's Pi, the period block's
/// Rho, or the `Sigma_group` of one group-level tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TierFamily {
    Pi,
    Rho,
    Group(usize),
}

/// One natural entry of a [`CovarianceTier`] as its report lists it, before a report chooses the
/// kind it names the entry by.
pub(crate) struct TierRow {
    pub(crate) parameter: String,
    pub(crate) coordinate_parameter: String,
    pub(crate) is_variance: bool,
    pub(crate) chart: String,
    pub(crate) derivation: ParameterDerivation,
    pub(crate) lower_bound: Option<f64>,
    pub(crate) percent_rse_meaningful: bool,
}

/// An occasion-, period- or group-level covariance tier of a plan's chart (issue #319): Pi, Rho or a
/// group tier's `Sigma_group`, whole
/// as natural entries, its free sub-block as log-Cholesky coordinates. `same` never reaches these
/// tiers, so a cell is either free or held (it touches a held index).
pub(crate) struct CovarianceTier<'a> {
    plan: &'a ExecutableModelPlan,
    family: TierFamily,
    /// `pi`, `rho`, `sigma_group` or `sigma_tier`: the natural label's prefix and the chart's name.
    name: &'static str,
    /// The coordinate label's prefix: `pi`, `rho`, `sigma_group`, or `sigma_tier{k}`.
    coordinate_prefix: String,
    ids: Vec<String>,
    matrix: Vec<Vec<f64>>,
    free: Vec<usize>,
    /// The held interior cells (issue #325), indices into the whole tier, as the plan carries them.
    cells: &'a [mantra_model::held::CompiledHeldCell],
    /// The free sub-block's chart point; `None` where every index is held.
    point: Option<SpdPoint>,
}

/// The plan's occasion tier, then its period tier, where it has them.
pub(crate) fn covariance_tiers(model: &ExecutableModelPlan) -> Vec<CovarianceTier<'_>> {
    let mut tiers = Vec::new();
    let free_point = |free: &[usize], point: Result<SpdPoint>| -> Option<SpdPoint> {
        if free.is_empty() {
            None
        } else {
            point.ok()
        }
    };
    if let Some(block) = &model.occasion_block {
        let free = model.pi_free_indices();
        tiers.push(CovarianceTier {
            plan: model,
            family: TierFamily::Pi,
            name: "pi",
            coordinate_prefix: "pi".into(),
            ids: block.kappa_ids.iter().map(|id| id.0.clone()).collect(),
            matrix: block.pi.clone(),
            cells: &model.pi_held_cells,
            point: free_point(&free, model.free_pi_chart_point()),
            free,
        });
    }
    if let Some(block) = &model.period_block {
        let free = model.rho_free_indices();
        tiers.push(CovarianceTier {
            plan: model,
            family: TierFamily::Rho,
            name: "rho",
            coordinate_prefix: "rho".into(),
            ids: block.kappa_ids.iter().map(|id| id.0.clone()).collect(),
            matrix: block.rho.clone(),
            cells: &model.rho_held_cells,
            point: free_point(&free, model.free_rho_chart_point()),
            free,
        });
    }
    tiers
}

/// [`covariance_tiers`], then every tier of the plan's group chain under the names its own report
/// gives it: the tiers of [`coordinates_of`], in its order.
fn every_covariance_tier(model: &ExecutableModelPlan) -> Vec<CovarianceTier<'_>> {
    let mut tiers = covariance_tiers(model);
    let single = model.group_chain.len() == 1;
    tiers.extend((0..model.group_chain.len()).map(|tier| {
        if single {
            group_covariance_tier(model, tier, "sigma_group", "sigma_group".into())
        } else {
            group_covariance_tier(model, tier, "sigma_tier", format!("sigma_tier{tier}"))
        }
    }));
    tiers
}

/// Group tier `tier`'s `Sigma_group` as a report tier (issue #325): `name` is the natural label's
/// prefix and chart name (`sigma_group` for a single tier, `sigma_tier` for a chain), and
/// `coordinate_prefix` the coordinate label's.
pub(crate) fn group_covariance_tier<'a>(
    model: &'a ExecutableModelPlan,
    tier: usize,
    name: &'static str,
    coordinate_prefix: String,
) -> CovarianceTier<'a> {
    let compiled = &model.group_chain[tier];
    let free = model.group_free_indices(tier);
    let point = if free.is_empty() {
        None
    } else {
        model.free_group_chart_point(tier).ok()
    };
    CovarianceTier {
        plan: model,
        family: TierFamily::Group(tier),
        name,
        coordinate_prefix,
        ids: compiled
            .group_effect_ids
            .iter()
            .map(|id| id.0.clone())
            .collect(),
        matrix: compiled.sigma_group.clone(),
        cells: model
            .group_held
            .get(&tier)
            .map_or(&[][..], |held| held.cells.as_slice()),
        point,
        free,
    }
}

impl CovarianceTier<'_> {
    /// Whether this is the occasion tier (Pi), as against the period tier (Rho).
    #[cfg(test)]
    pub(crate) fn is_occasion(&self) -> bool {
        self.family == TierFamily::Pi
    }

    pub(crate) fn natural_count(&self) -> usize {
        let n = self.ids.len();
        n * (n + 1) / 2
    }

    pub(crate) fn coordinate_count(&self) -> usize {
        match self.family {
            TierFamily::Pi => self.plan.pi_coordinate_dimension(),
            TierFamily::Rho => self.plan.rho_coordinate_dimension(),
            TierFamily::Group(tier) => self.plan.group_coordinate_dimension(tier),
        }
    }

    /// The lower entries of the free sub-block that own a coordinate (a held cell has none).
    fn coordinate_entries(&self) -> Vec<(usize, usize)> {
        match self.family {
            TierFamily::Pi => self.plan.pi_free_coordinate_entries(),
            TierFamily::Rho => self.plan.rho_free_coordinate_entries(),
            TierFamily::Group(tier) => self.plan.group_free_coordinate_entries(tier),
        }
    }

    /// One name per chart coordinate, in coordinate order: the free sub-block's entries that own
    /// one (issue #325: a held cell or group has none, and a row in the descriptors instead).
    pub(crate) fn coordinate_names(&self) -> Vec<String> {
        self.coordinate_entries()
            .into_iter()
            .map(|(a, b)| {
                let (i, j) = (self.free[a], self.free[b]);
                if i == j {
                    format!("{}_variance[{}]", self.name, self.ids[i])
                } else {
                    format!("{}_covariance[{},{}]", self.name, self.ids[i], self.ids[j])
                }
            })
            .collect()
    }

    /// The tier's free coordinates a vector of natural values names (its whole lower triangle,
    /// row-major): only the free sub-block is read, and a held cell is solved by the chart, so
    /// what a caller supplied there is corrected, never fed through (issue #325).
    #[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
    pub(crate) fn coordinates_from_natural(&self, natural_values: &[f64]) -> Result<Vec<f64>> {
        if self.free.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.ids.len();
        let mut matrix = vec![vec![0.0; n]; n];
        let mut cursor = 0;
        for i in 0..n {
            for j in 0..=i {
                matrix[i][j] = natural_values[cursor];
                matrix[j][i] = natural_values[cursor];
                cursor += 1;
            }
        }
        let sub: Vec<Vec<f64>> = self
            .free
            .iter()
            .map(|&i| self.free.iter().map(|&j| matrix[i][j]).collect())
            .collect();
        let pattern = match self.family {
            TierFamily::Pi => mantra_manifolds::covariance_chart::free_pi_pattern(self.plan)?,
            TierFamily::Rho => mantra_manifolds::covariance_chart::free_rho_pattern(self.plan)?,
            TierFamily::Group(tier) => {
                mantra_manifolds::covariance_chart::free_group_pattern(self.plan, tier)?
            }
        };
        let point = SpdPoint::new(sub)?;
        match pattern {
            Some(pattern) => point.with_pattern(pattern)?,
            None => point,
        }
        .coordinates()
    }

    /// The tier's natural entries, whole lower triangle row-major, each with what a report needs to
    /// name it: held entries tagged as Omega's are (issue #325).
    pub(crate) fn rows(&self) -> Vec<TierRow> {
        let mut rows = Vec::with_capacity(self.natural_count());
        for i in 0..self.ids.len() {
            for j in 0..=i {
                let parameter = if i == j {
                    format!("{}_variance[{}]", self.name, self.ids[i])
                } else {
                    format!("{}_covariance[{},{}]", self.name, self.ids[i], self.ids[j])
                };
                let held_cell = self.cells.iter().find(|cell| (cell.i, cell.j) == (i, j));
                let derivation = if let Some(cell) = held_cell {
                    // A held cell is `HeldFixed` by itself, never its row; a held correlation is
                    // estimated through the variances (issue #325).
                    if cell.correlation {
                        ParameterDerivation::HeldCorrelation {
                            declared_correlation: cell.value,
                        }
                    } else {
                        ParameterDerivation::HeldFixed {
                            declared_value: self.matrix[i][j],
                        }
                    }
                } else if self.free.contains(&i) && self.free.contains(&j) {
                    ParameterDerivation::Independent
                } else {
                    ParameterDerivation::HeldFixed {
                        declared_value: self.matrix[i][j],
                    }
                };
                rows.push(TierRow {
                    parameter,
                    coordinate_parameter: format!(
                        "{}_log_cholesky_{i}_{j}",
                        self.coordinate_prefix
                    ),
                    is_variance: i == j,
                    chart: format!("row_major_log_cholesky_to_{}_lower_triangle", self.name),
                    derivation,
                    lower_bound: (i == j).then_some(0.0),
                    percent_rse_meaningful: i == j,
                });
            }
        }
        rows
    }

    /// [`Self::rows`] as the single-level report's descriptors, whose kinds name the tier.
    pub(crate) fn descriptors(&self) -> Vec<NaturalParameterDescriptor> {
        let (variance, covariance) = match self.family {
            TierFamily::Pi => (
                NaturalParameterKind::PiVariance,
                NaturalParameterKind::PiCovariance,
            ),
            TierFamily::Rho => (
                NaturalParameterKind::RhoVariance,
                NaturalParameterKind::RhoCovariance,
            ),
            TierFamily::Group(_) => (
                NaturalParameterKind::GroupVariance,
                NaturalParameterKind::GroupCovariance,
            ),
        };
        self.rows()
            .into_iter()
            .map(|row| NaturalParameterDescriptor {
                parameter: row.parameter,
                coordinate_parameter: row.coordinate_parameter,
                kind: if row.is_variance {
                    variance
                } else {
                    covariance
                },
                chart: row.chart,
                derivation: row.derivation,
                lower_bound: row.lower_bound,
                upper_bound: None,
                percent_rse_meaningful: row.percent_rse_meaningful,
                endpoint: None,
            })
            .collect()
    }

    /// Appends the tier's natural values and writes its columns of the rectangular Jacobian and
    /// its free entries' rows of the square one, as Omega's block does.
    #[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
    pub(crate) fn place(
        &self,
        coord_offset: usize,
        natural_offset: usize,
        natural_values: &mut Vec<f64>,
        jacobian: &mut [Vec<f64>],
        square_jacobian: &mut [Vec<f64>],
    ) -> Result<()> {
        let n = self.ids.len();
        for i in 0..n {
            for j in 0..=i {
                natural_values.push(self.matrix[i][j]);
            }
        }
        let Some(point) = &self.point else {
            return Ok(());
        };
        let free_dim = self.free.len();
        let (_, free_jacobian) = point.natural_lower_triangle_and_coordinate_jacobian()?;
        // The square block's rows are the natural entries that own a coordinate, at the
        // coordinate's own place (a held cell has none, issue #325).
        for (k, (a, b)) in self.coordinate_entries().into_iter().enumerate() {
            for (c, value) in free_jacobian[a * (a + 1) / 2 + b].iter().enumerate() {
                square_jacobian[coord_offset + k][coord_offset + c] = *value;
            }
        }
        for c in 0..self.coordinate_count() {
            let mut column = vec![vec![0.0; free_dim]; free_dim];
            let mut row = 0;
            for i in 0..free_dim {
                for j in 0..=i {
                    column[i][j] = free_jacobian[row][c];
                    column[j][i] = free_jacobian[row][c];
                    row += 1;
                }
            }
            // A free-shaped matrix to the whole tier, held cells zero.
            let expanded = match self.family {
                TierFamily::Pi => self.plan.expand_pi_derivative_like(&column),
                TierFamily::Rho => self.plan.expand_rho_derivative_like(&column),
                TierFamily::Group(tier) => self.plan.expand_group_derivative_like(tier, &column),
            };
            let mut out_row = 0;
            for i in 0..n {
                for j in 0..=i {
                    jacobian[natural_offset + out_row][coord_offset + c] = expanded[i][j];
                    out_row += 1;
                }
            }
        }
        Ok(())
    }
}

fn frem_natural_count(block: &mantra_model::frem::CompiledFremBlock) -> usize {
    let q = block.response_dimension;
    let k = block.dimension();
    k + frem_coordinate_shifts(block).len()
        + frem_threshold_count(block)
        + (0..k).map(|row| q + row + 1).sum::<usize>()
}

/// Every ordinal covariate's thresholds (issue #302), held or not.
fn frem_threshold_count(block: &mantra_model::frem::CompiledFremBlock) -> usize {
    block
        .covariates
        .iter()
        .filter_map(|c| c.ordinal.as_ref())
        .map(|o| o.values.len())
        .sum()
}

/// A FREM block's covariate-coordinate shifts (issue #302), as indices into its cell table's
/// shifts.
fn frem_coordinate_shifts(block: &mantra_model::frem::CompiledFremBlock) -> Vec<usize> {
    block
        .categories
        .as_ref()
        .map_or_else(Vec::new, |categories| categories.coordinate_shifts())
}

/// The joint block's effect id at joint index `index`.
fn joint_effect_id(model: &ExecutableModelPlan, index: usize) -> String {
    let q = model.eta_dimension();
    if index < q {
        model.eta_ids[index].0.clone()
    } else {
        model.frem().expect("a FREM plan").covariates[index - q]
            .effect
            .0
            .clone()
    }
}

/// A FREM block's natural descriptors, in [`frem_natural_count`]'s order.
fn frem_natural_descriptors(
    model: &ExecutableModelPlan,
    block: &mantra_model::frem::CompiledFremBlock,
) -> Vec<NaturalParameterDescriptor> {
    let q = block.response_dimension;
    let mut descriptors = Vec::new();
    for (index, covariate) in block.covariates.iter().enumerate() {
        descriptors.push(NaturalParameterDescriptor {
            parameter: covariate.mean.0.clone(),
            coordinate_parameter: format!("frem_mean_{}", covariate.covariate.0),
            kind: NaturalParameterKind::FremMean,
            chart: "identity".into(),
            lower_bound: None,
            upper_bound: None,
            percent_rse_meaningful: false,
            derivation: if covariate.ordinal.is_some() {
                // A latent coordinate's mean is zero by the threshold model (issue #302).
                ParameterDerivation::FixedZero
            } else if block.held_means.contains(&index) {
                ParameterDerivation::HeldFixed {
                    declared_value: block.means[index],
                }
            } else {
                ParameterDerivation::Independent
            },
            endpoint: None,
        });
    }
    if let Some(categories) = &block.categories {
        for index in categories.coordinate_shifts() {
            let shift = &categories.shifts[index];
            descriptors.push(NaturalParameterDescriptor {
                parameter: shift.parameter.0.clone(),
                coordinate_parameter: format!("frem_shift_{}", shift.parameter.0),
                kind: NaturalParameterKind::FremLevelShift,
                chart: "identity".into(),
                lower_bound: None,
                upper_bound: None,
                percent_rse_meaningful: false,
                derivation: if categories.held_shifts.contains(&index) {
                    ParameterDerivation::HeldFixed {
                        declared_value: shift.value,
                    }
                } else {
                    ParameterDerivation::Independent
                },
                endpoint: None,
            });
        }
    }
    for (k, covariate) in block.covariates.iter().enumerate() {
        let Some(ordinal) = &covariate.ordinal else {
            continue;
        };
        for (t, (id, value)) in ordinal.thresholds.iter().zip(&ordinal.values).enumerate() {
            descriptors.push(NaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: if t == 0 {
                    format!("frem_threshold_{}_1", covariate.covariate.0)
                } else {
                    format!("frem_threshold_log_gap_{}_{}", covariate.covariate.0, t + 1)
                },
                kind: NaturalParameterKind::FremThreshold,
                chart: "first_threshold_then_log_gaps".into(),
                lower_bound: None,
                upper_bound: None,
                percent_rse_meaningful: false,
                derivation: if block.held_thresholds.contains(&k) {
                    ParameterDerivation::HeldFixed {
                        declared_value: *value,
                    }
                } else {
                    ParameterDerivation::Independent
                },
                endpoint: None,
            });
        }
    }
    for row in 0..block.dimension() {
        let i = q + row;
        for j in 0..=i {
            let (parameter, kind) = if i == j {
                (
                    format!("frem_variance[{}]", joint_effect_id(model, i)),
                    NaturalParameterKind::FremVariance,
                )
            } else {
                (
                    format!(
                        "frem_covariance[{},{}]",
                        joint_effect_id(model, i),
                        joint_effect_id(model, j)
                    ),
                    NaturalParameterKind::FremCovariance,
                )
            };
            descriptors.push(NaturalParameterDescriptor {
                parameter,
                coordinate_parameter: format!("frem_log_cholesky_{i}_{j}"),
                kind,
                chart: "row_major_log_cholesky_to_joint_covariance_lower_triangle".into(),
                lower_bound: (i == j).then_some(0.0),
                upper_bound: None,
                percent_rse_meaningful: i == j,
                derivation: if block.factor_entries.contains(&(i, j)) {
                    ParameterDerivation::Independent
                } else if i == j && block.is_ordinal(row) {
                    ParameterDerivation::LatentScale
                } else {
                    // A cross-group cell of the joint block's declared structure.
                    ParameterDerivation::FixedZero
                },
                endpoint: None,
            });
        }
    }
    descriptors
}

/// A FREM block's natural values and their Jacobian rows over the whole coordinate vector
/// (`columns` wide), and which of those rows own a FREM coordinate, in coordinate order.
struct FremNaturalBlock {
    values: Vec<f64>,
    jacobian: Vec<Vec<f64>>,
    owning_rows: Vec<usize>,
}

#[allow(clippy::needless_range_loop)] // the joint factor is indexed by row and column
/// The joint block's covariate cells are `Omega_ij = sum_c J_ic J_jc` for the joint factor `J`,
/// whose response block is Omega's factor: so a covariate cell moves with the Omega coordinates
/// too, through `J_jc` for a response effect `j`.
fn frem_natural_block(
    plan: &ExecutableModelPlan,
    block: &mantra_model::frem::CompiledFremBlock,
    omega_coord_offset: usize,
    columns: usize,
) -> Result<FremNaturalBlock> {
    let q = block.response_dimension;
    let k = block.dimension();
    let n = q + k;
    let lee = plan.omega_lower()?;
    let mut joint = vec![vec![0.0; n]; n];
    for i in 0..q {
        joint[i][..q].copy_from_slice(&lee[i][..q]);
    }
    for (row, values) in block.rows.iter().enumerate() {
        joint[q + row].clone_from(values);
    }
    let cell = |i: usize, j: usize| (0..n).map(|c| joint[i][c] * joint[j][c]).sum::<f64>();
    // Each coordinate as a cell of `J` and the rate it moves it at.
    let free = plan.omega_free_indices();
    let mut moves: Vec<(usize, usize, usize, f64)> = Vec::new();
    for (c, (a, b)) in plan.omega_free_coordinate_entries().into_iter().enumerate() {
        let (fa, fb) = (free[a], free[b]);
        let rate = if a == b { joint[fa][fb] } else { 1.0 };
        moves.push((omega_coord_offset + c, fa, fb, rate));
    }
    let frem_offset = omega_coord_offset + plan.omega_coordinate_dimension();
    let free_means = block.free_means();
    let free_shifts = block.free_shifts();
    let threshold_columns: usize = block
        .free_thresholds()
        .iter()
        .map(|&k| {
            block.covariates[k]
                .ordinal
                .as_ref()
                .expect("ordinal")
                .values
                .len()
        })
        .sum();
    for (position, &(i, j)) in block.factor_entries.iter().enumerate() {
        let rate = if i == j { joint[i][j] } else { 1.0 };
        moves.push((
            frem_offset + free_means.len() + free_shifts.len() + threshold_columns + position,
            i,
            j,
            rate,
        ));
    }
    let mut values = Vec::new();
    let mut jacobian = Vec::new();
    let mut owning_rows = Vec::new();
    for (index, mean) in block.means.iter().enumerate() {
        let mut row = vec![0.0; columns];
        if let Some(position) = free_means.iter().position(|&m| m == index) {
            row[frem_offset + position] = 1.0;
            owning_rows.push(values.len());
        }
        values.push(*mean);
        jacobian.push(row);
    }
    if let Some(categories) = &block.categories {
        for index in categories.coordinate_shifts() {
            let mut row = vec![0.0; columns];
            if let Some(position) = free_shifts.iter().position(|&s| s == index) {
                row[frem_offset + free_means.len() + position] = 1.0;
                owning_rows.push(values.len());
            }
            values.push(categories.shifts[index].value);
            jacobian.push(row);
        }
    }
    // Thresholds (issue #302): `tau_i = c_0 + sum_{a <= i} exp(c_a)`.
    let free_thresholds = block.free_thresholds();
    let mut column = frem_offset + free_means.len() + free_shifts.len();
    for (k, covariate) in block.covariates.iter().enumerate() {
        let Some(ordinal) = &covariate.ordinal else {
            continue;
        };
        let free = free_thresholds.contains(&k);
        for i in 0..ordinal.values.len() {
            let mut row = vec![0.0; columns];
            if free {
                row[column] = 1.0;
                for a in 1..=i {
                    row[column + a] = ordinal.values[a] - ordinal.values[a - 1];
                }
                owning_rows.push(values.len());
            }
            values.push(ordinal.values[i]);
            jacobian.push(row);
        }
        if free {
            column += ordinal.values.len();
        }
    }
    let mut entry_rows = vec![0usize; block.factor_entries.len()];
    for i in q..n {
        for j in 0..=i {
            let mut row = vec![0.0; columns];
            for &(column, mi, mc, rate) in &moves {
                // dJ = rate E(mi, mc): d(sum_c J_ic J_jc) = rate (d_{i,mi} J_j,mc + d_{j,mi} J_i,mc).
                let mut derivative = 0.0;
                if i == mi {
                    derivative += rate * joint[j][mc];
                }
                if j == mi {
                    derivative += rate * joint[i][mc];
                }
                row[column] += derivative;
            }
            if let Some(position) = block.factor_entries.iter().position(|&e| e == (i, j)) {
                entry_rows[position] = values.len();
            }
            values.push(cell(i, j));
            jacobian.push(row);
        }
    }
    owning_rows.extend(entry_rows);
    Ok(FremNaturalBlock {
        values,
        jacobian,
        owning_rows,
    })
}

#[allow(clippy::needless_range_loop)] // a symmetric matrix written from its lower triangle
/// A FREM block's chart coordinates from its natural entries and Omega's natural matrix: the
/// joint block's covariate rows from the factor of the joint matrix the two make.
fn frem_coordinates_from_natural(
    block: &mantra_model::frem::CompiledFremBlock,
    omega: &[Vec<f64>],
    natural: &[f64],
) -> Result<Vec<f64>> {
    let q = block.response_dimension;
    let k = block.dimension();
    let n = q + k;
    let mut joint = vec![vec![0.0; n]; n];
    for i in 0..q {
        joint[i][..q].copy_from_slice(&omega[i][..q]);
    }
    let shifts = frem_coordinate_shifts(block);
    let thresholds = frem_threshold_count(block);
    let mut cursor = k + shifts.len() + thresholds;
    for i in q..n {
        for j in 0..=i {
            // A structural zero is corrected, never fed through.
            let value = if block.factor_entries.contains(&(i, j)) {
                natural[cursor]
            } else {
                0.0
            };
            joint[i][j] = value;
            joint[j][i] = value;
            cursor += 1;
        }
    }
    // A latent row's diagonal is one whatever its natural variance (issue #302): its factor row
    // is solved from its covariances and the diagonal set, not taken from the variance.
    let lower = if block.covariates.iter().any(|c| c.ordinal.is_some()) {
        let mut lower = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let partial: f64 = (0..j).map(|c| lower[i][c] * lower[j][c]).sum();
                lower[i][j] = if i == j {
                    if i >= q && block.is_ordinal(i - q) {
                        1.0
                    } else {
                        let value = joint[i][i] - partial;
                        if value.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                            return Err(MantraError::Numerical(
                                "a natural FREM block is not positive definite".into(),
                            ));
                        }
                        value.sqrt()
                    }
                } else {
                    (joint[i][j] - partial) / lower[j][j]
                };
            }
        }
        lower
    } else {
        mantra_model::cholesky(&joint)?
    };
    let mut moved = block.clone();
    moved.means.copy_from_slice(&natural[..k]);
    let mut threshold_cursor = k + shifts.len();
    for covariate in moved.covariates.iter_mut() {
        if let Some(ordinal) = covariate.ordinal.as_mut() {
            let count = ordinal.values.len();
            ordinal.values = natural[threshold_cursor..threshold_cursor + count].to_vec();
            threshold_cursor += count;
        }
    }
    if let Some(categories) = moved.categories.as_mut() {
        for (position, &index) in shifts.iter().enumerate() {
            categories.shifts[index].value = natural[k + position];
        }
    }
    moved.rows = lower[q..].to_vec();
    Ok(moved.coordinates())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{compile_events, load_event_document};
    use mantra_model::load_model_package;

    #[test]
    fn constant_connection_correction_equals_affine_draw() {
        let metric = MetricTensor::new(vec![vec![2.0, 0.3], vec![0.3, 1.0]]).unwrap();
        let connection = LeviCivitaConnection {
            coefficients: vec![vec![vec![0.0; 2]; 2]; 2],
        };
        let affine = affine_draw(&[0.2, -0.1], &metric, &[0.5, -1.0], 1.0).unwrap();
        let corrected =
            connection_corrected_draw(&[0.2, -0.1], &metric, &connection, &[0.5, -1.0], 1.0)
                .unwrap();
        assert_eq!(affine, corrected);
    }

    #[test]
    fn quadratic_draw_has_exact_chi_square_radius() {
        let metric = MetricTensor::new(vec![vec![4.0, 1.0], vec![1.0, 3.0]]).unwrap();
        let base = [0.1, -0.3];
        let z = [0.7, -1.2];
        let draw = affine_draw(&base, &metric, &z, 1.0).unwrap();
        let delta: Vec<f64> = draw.iter().zip(base).map(|(x, b)| x - b).collect();
        let g_delta: Vec<f64> = metric
            .values()
            .iter()
            .map(|row| row.iter().zip(&delta).map(|(a, b)| a * b).sum())
            .collect();
        let d_ofv: f64 = delta.iter().zip(g_delta).map(|(a, b)| a * b).sum();
        let expected: f64 = z.iter().map(|value| value * value).sum();
        assert!((d_ofv - expected).abs() < 1e-12);
    }

    #[test]
    fn log_weight_normalization_is_stable_and_reports_ess() {
        let (weights, ess) = normalize_log_weights(&[-1000.0, -1000.0, -1002.0]).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(ess > 2.0 && ess < 3.0);
        let a = deterministic_resample_indices(&weights, 20, 42).unwrap();
        let b = deterministic_resample_indices(&weights, 20, 42).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn box_cox_round_trips_shifted_real_values_and_reports_jacobian() {
        for transform in [
            BoxCoxTransform {
                lambda: Some(0.0),
                shift: 2.5,
            },
            BoxCoxTransform {
                lambda: Some(0.5),
                shift: 2.5,
            },
            BoxCoxTransform {
                lambda: None,
                shift: 0.0,
            },
        ] {
            let value = -2.0;
            let transformed = transform.forward(value).unwrap();
            let recovered = transform.inverse(transformed).unwrap();
            assert!((recovered - value).abs() < 1e-12);
            assert!(transform
                .log_abs_forward_derivative(value)
                .unwrap()
                .is_finite());
        }
    }

    #[test]
    fn resampling_without_replacement_is_deterministic_and_unique() {
        let weights = [0.5, 0.3, 0.15, 0.05];
        let a = deterministic_resample_without_replacement(&weights, 3, 42).unwrap();
        let b = deterministic_resample_without_replacement(&weights, 3, 42).unwrap();
        assert_eq!(a, b);
        let mut unique = a.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), a.len());
    }

    /// Issue #190 RQ2: on a `box_cox`-declared model the eta=0 fixed block carries exactly zero
    /// information on `lambda`. `ExpectedBlockProduct`'s fixed block is the linearized marginal
    /// law's information at the conditional modes (issue #330), which gives `lambda` real
    /// curvature with no switch, and its provenance names that block on every model.
    #[test]
    fn expected_block_product_fixed_block_sees_a_transform_shape_parameter() {
        let model = load_model_package(include_bytes!(
            "../../../validation/random_effect_transforms/reports/shash_skew_only.declared_box_cox.perturbed_start.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let events = load_event_document(include_bytes!(
            "../../../validation/random_effect_transforms/fixtures/shash_skew_only.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let keep: std::collections::BTreeSet<_> = population
            .subjects
            .iter()
            .take(20)
            .map(|subject| subject.subject.clone())
            .collect();
        let population = population.filter_subjects(|subject| keep.contains(&subject.subject));
        let policy = RuntimePolicy::default();
        let field = PopulationMetricField::new(
            &model,
            &population,
            &policy,
            ExperimentalMetricKind::ExpectedBlockProduct,
            1e-4,
            1e-6,
        )
        .unwrap();
        assert!(field
            .provenance()
            .unwrap()
            .expectation
            .contains("linearized marginal law"));
        let lambda = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "ETA_CL_LAMBDA")
            .unwrap();
        let metric = field.metric_at(&field.coordinates().unwrap()).unwrap();
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        assert!(
            metric.values()[lambda][lambda] > 1e-3 * metric.values()[cl][cl],
            "lambda curvature {} vs CL {}",
            metric.values()[lambda][lambda],
            metric.values()[cl][cl]
        );

        let ordinary = load_model_package(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/positive_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let ordinary_events = load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap();
        let ordinary_population = compile_events(&ordinary_events.document.records).unwrap();
        let ordinary_field = PopulationMetricField::new(
            &ordinary,
            &ordinary_population,
            &policy,
            ExperimentalMetricKind::ExpectedBlockProduct,
            1e-4,
            1e-6,
        )
        .unwrap();
        assert!(ordinary_field
            .provenance()
            .unwrap()
            .expectation
            .starts_with("blockwise expected information of the linearized marginal law"));
    }

    /// Two subjects on the checked-in two-class oral fixture (same generative shape as
    /// `mantra_information::mixture_information`'s own private `mixture_population()` test
    /// helper — duplicated here since `src/` test modules across crates can't share `#[cfg(test)]`
    /// code) — enough to exercise a nondegenerate mixture closure evaluation.
    fn mixture_uncertainty_population() -> SegmentedPopulation {
        use mantra_data::{DoseAdministration, EventKind, EventRecord};
        use mantra_types::SubjectId;
        let mut records = vec![EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s1".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        }];
        for (i, (time, value)) in [
            (0.5, 3.0_f64),
            (1.0, 4.2),
            (2.0, 3.6),
            (4.0, 1.9),
            (8.0, 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s1".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId("s2".into()),
            time: 0.0,
            order: Some(0),
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Extravascular,
                amount: Some(150.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for (i, (time, value)) in [
            (0.5, 4.0_f64),
            (1.5, 5.5),
            (3.0, 4.0),
            (6.0, 1.6),
            (10.0, 0.4),
        ]
        .into_iter()
        .enumerate()
        {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: None,
                subject: SubjectId("s2".into()),
                time,
                order: None,
                source_row: i + 1,
                event: EventKind::Observation { value },
            });
        }
        compile_events(&records).unwrap()
    }

    /// Issue #175: `population_mixture`'s `MixtureWeights::Fit` simplex block, appended after
    /// Omega. Round-trips through `coordinates_from_natural_values`, and its full
    /// `natural_jacobian` (every row, including the held-out reference class's —
    /// `assert_natural_map_round_trips`'s own loop only covers `coordinates.len()` rows, one short
    /// of `natural_count` here) matches finite differences. Uses `ObservedLaplaceHessian` — the
    /// only kind that supports a mixture plan (`ExpectedBlockProduct` still rejects it).
    #[test]
    fn mixture_weight_natural_map_round_trips_and_full_jacobian_matches_differences() {
        let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
        ))
        .unwrap();
        document["scientific_model"]["population_mixture"]["weights"] =
            serde_json::json!({"kind": "fit", "initial": [0.35, 0.65]});
        let model = load_model_package(&serde_json::to_vec(&document).unwrap())
            .unwrap()
            .package
            .scientific_model
            .compile()
            .unwrap();

        let population = mixture_uncertainty_population();
        let policy = RuntimePolicy::default();
        let field = PopulationMetricField::new(
            &model,
            &population,
            &policy,
            ExperimentalMetricKind::ObservedLaplaceHessian,
            1e-4,
            1e-6,
        )
        .unwrap();

        let descriptors = field.natural_parameter_descriptors().unwrap();
        let weight_descriptors: Vec<_> = descriptors
            .iter()
            .filter(|d| d.kind == NaturalParameterKind::MixtureWeight)
            .collect();
        assert_eq!(weight_descriptors.len(), 2);
        assert_eq!(
            weight_descriptors[0].derivation,
            ParameterDerivation::Independent
        );
        assert!(matches!(
            weight_descriptors[1].derivation,
            ParameterDerivation::MixtureWeightReference { .. }
        ));

        let coordinates = field.coordinates().unwrap();
        let point = field.parameter_point_at(&coordinates).unwrap();
        let recovered = field
            .coordinates_from_natural_values(&point.natural_values)
            .unwrap();
        for (actual, expected) in recovered.iter().zip(&coordinates) {
            assert!((actual - expected).abs() < 1e-9);
        }

        let h = 1e-6;
        for column in 0..coordinates.len() {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[column] += h;
            minus[column] -= h;
            let plus_point = field.parameter_point_at(&plus).unwrap();
            let minus_point = field.parameter_point_at(&minus).unwrap();
            for row in 0..point.natural_values.len() {
                let finite_difference =
                    (plus_point.natural_values[row] - minus_point.natural_values[row]) / (2.0 * h);
                assert!(
                    (finite_difference - point.natural_jacobian[row][column]).abs() < 2e-6,
                    "Jacobian mismatch at ({row},{column}): fd={finite_difference}, analytic={}",
                    point.natural_jacobian[row][column]
                );
            }
        }
    }

    #[test]
    fn mixed_domain_natural_map_round_trips_and_jacobian_matches_differences() {
        let package = load_model_package(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json"
        ))
        .unwrap()
        .package;
        let descriptors = assert_natural_map_round_trips(&package.compile().unwrap());
        assert_eq!(descriptors[0].kind, NaturalParameterKind::FixedReal);
        assert_eq!(descriptors[2].kind, NaturalParameterKind::FixedBounded);
        assert!(!descriptors[0].percent_rse_meaningful);
        assert!(!descriptors[2].percent_rse_meaningful);

        // Issue #190: the same fixture with `V` on a shifted-log (greater_than) chart.
        let mut shifted = package;
        shifted.scientific_model.parameters[1].domain =
            mantra_model::ParameterDomain::GreaterThan { lower: 5.0 };
        let descriptors = assert_natural_map_round_trips(&shifted.compile().unwrap());
        assert_eq!(descriptors[1].kind, NaturalParameterKind::FixedGreaterThan);
        assert_eq!(descriptors[1].chart, "shifted_log_greater_than");
        assert_eq!(descriptors[1].lower_bound, Some(5.0));
        assert_eq!(descriptors[1].upper_bound, None);
        assert!(!descriptors[1].percent_rse_meaningful);

        // ... and on the square (structural nonnegative) chart.
        let mut squared = shifted;
        squared.scientific_model.parameters[1].domain = mantra_model::ParameterDomain::Nonnegative;
        let descriptors = assert_natural_map_round_trips(&squared.compile().unwrap());
        assert_eq!(descriptors[1].kind, NaturalParameterKind::FixedNonnegative);
        assert_eq!(descriptors[1].chart, "square_nonnegative");
        assert_eq!(descriptors[1].lower_bound, Some(0.0));
        assert!(!descriptors[1].percent_rse_meaningful);
    }

    fn assert_natural_map_round_trips(
        model: &ExecutableModelPlan,
    ) -> Vec<NaturalParameterDescriptor> {
        let events = load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let field = PopulationMetricField::new(
            model,
            &population,
            &policy,
            ExperimentalMetricKind::ExpectedBlockProduct,
            1e-4,
            1e-6,
        )
        .unwrap();
        let coordinates = field.coordinates().unwrap();
        let point = field.parameter_point_at(&coordinates).unwrap();
        let recovered = field
            .coordinates_from_natural_values(&point.natural_values)
            .unwrap();
        for (actual, expected) in recovered.iter().zip(&coordinates) {
            assert!((actual - expected).abs() < 1e-11);
        }
        let h = 1e-6;
        for column in 0..coordinates.len() {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[column] += h;
            minus[column] -= h;
            let plus = field.parameter_point_at(&plus).unwrap();
            let minus = field.parameter_point_at(&minus).unwrap();
            for row in 0..coordinates.len() {
                let finite_difference =
                    (plus.natural_values[row] - minus.natural_values[row]) / (2.0 * h);
                assert!(
                    (finite_difference - point.natural_jacobian[row][column]).abs() < 2e-7,
                    "Jacobian mismatch at ({row},{column})"
                );
            }
        }
        field.natural_parameter_descriptors().unwrap()
    }

    /// A 4-eta model (issues #98/#186): `ETA_V` is free, and `ETA_CL_OCC1`/`ETA_CL_OCC2`/
    /// `ETA_CL_OCC3` share one variance via `same`, matching `mantra-model`'s own
    /// `model_with_covariance_replication` test fixture shape.
    fn replicated_model() -> ExecutableModelPlan {
        use mantra_model::{
            AdministrationRoute, CovarianceReplicationGroup, Endpoint, Expression,
            IndividualParameter, ModelPackage, ObservationLikelihood, ParameterDomain,
            ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock,
            ScientificModel, SemanticId, StructuralComponent, Unit, MODEL_PACKAGE_SCHEMA,
        };
        fn fixed(id: &str) -> Expression {
            Expression::Fixed {
                id: SemanticId(id.into()),
            }
        }
        fn random(id: &str) -> Expression {
            Expression::RandomEffect {
                id: SemanticId(id.into()),
            }
        }
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms: Vec::new(),
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            covariates: Vec::new(),
            id: SemanticId("M".into()),
            parameters: vec![
                PopulationParameter {
                    id: SemanticId("CL".into()),
                    value: 4.0,
                    unit: Unit::new("L/h").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("V".into()),
                    value: 20.0,
                    unit: Unit::new("L").unwrap(),
                    domain: ParameterDomain::Positive,
                    role: ParameterRole::Structural,
                },
                PopulationParameter {
                    id: SemanticId("SIGMA_PROP".into()),
                    value: 0.1,
                    unit: Unit::new("1").unwrap(),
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
                    vec![0.00, 0.02, 0.00, 0.00],
                    vec![0.00, 0.00, 0.02, 0.00],
                    vec![0.00, 0.00, 0.00, 0.02],
                ],
                level: Default::default(),
                same: vec![CovarianceReplicationGroup {
                    source: vec![SemanticId("ETA_CL_OCC1".into())],
                    replicas: vec![
                        vec![SemanticId("ETA_CL_OCC2".into())],
                        vec![SemanticId("ETA_CL_OCC3".into())],
                    ],
                }],
                covariance_cholesky: None,
                structure: None,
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
                likelihood: ObservationLikelihood::ProportionalNormal {
                    sigma_prop: SemanticId("SIGMA_PROP".into()),
                },
            }],
            interface: None,
        };
        ModelPackage {
            schema_version: MODEL_PACKAGE_SCHEMA.into(),
            scientific_model: model,
            data_bindings: Vec::new(),
            capability_requirements: Vec::new(),
            extensions: Default::default(),
        }
        .compile()
        .unwrap()
    }

    #[test]
    fn covariance_replication_descriptors_tag_tied_and_fixed_zero_cells() {
        let model = replicated_model();
        let events = load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let field = PopulationMetricField::new(
            &model,
            &population,
            &policy,
            ExperimentalMetricKind::ExpectedBlockProduct,
            1e-4,
            1e-6,
        )
        .unwrap();
        let descriptors = field.natural_parameter_descriptors().unwrap();
        let by_name = |name: &str| {
            descriptors
                .iter()
                .find(|descriptor| descriptor.parameter == name)
                .unwrap_or_else(|| panic!("missing descriptor {name}"))
        };
        assert_eq!(
            by_name("omega_variance[ETA_CL_OCC1]").derivation,
            ParameterDerivation::Independent
        );
        assert_eq!(
            by_name("omega_variance[ETA_CL_OCC2]").derivation,
            ParameterDerivation::TiedTo {
                source_parameter: "omega_variance[ETA_CL_OCC1]".into()
            }
        );
        assert_eq!(
            by_name("omega_variance[ETA_CL_OCC3]").derivation,
            ParameterDerivation::TiedTo {
                source_parameter: "omega_variance[ETA_CL_OCC1]".into()
            }
        );
        assert_eq!(
            by_name("omega_covariance[ETA_CL_OCC2,ETA_V]").derivation,
            ParameterDerivation::FixedZero
        );
        assert_eq!(
            by_name("omega_covariance[ETA_CL_OCC2,ETA_CL_OCC1]").derivation,
            ParameterDerivation::FixedZero
        );
    }

    #[test]
    fn covariance_replication_reports_full_rectangular_jacobian_with_copied_replica_rows() {
        let model = replicated_model();
        let events = load_event_document(include_bytes!(
            "../../../validation/basic/fixtures/simple_population.events.json"
        ))
        .unwrap();
        let population = compile_events(&events.document.records).unwrap();
        let policy = RuntimePolicy::default();
        let field = PopulationMetricField::new(
            &model,
            &population,
            &policy,
            ExperimentalMetricKind::ExpectedBlockProduct,
            1e-4,
            1e-6,
        )
        .unwrap();
        let coordinates = field.coordinates().unwrap();
        // 2 fixed + 1 residual + 3 free omega coordinates (ETA_V, ETA_CL_OCC1 diag = 2 free etas
        // -> 2*3/2 = 3), not 4*5/2 = 10 for the full (wrong-implementation) eta dimension.
        assert_eq!(coordinates.len(), 2 + 1 + 3);
        let point = field.parameter_point_at(&coordinates).unwrap();
        // 2 fixed + 1 residual + 10 full omega natural entries — every entry reported, never
        // omitted, even though only 3 of the 10 have their own free coordinate.
        assert_eq!(point.natural_values.len(), 2 + 1 + 10);
        assert_eq!(point.natural_jacobian.len(), point.natural_values.len());
        for row in &point.natural_jacobian {
            assert_eq!(row.len(), coordinates.len());
        }
        let descriptors = field.natural_parameter_descriptors().unwrap();
        let row_of = |name: &str| {
            descriptors
                .iter()
                .position(|descriptor| descriptor.parameter == name)
                .unwrap_or_else(|| panic!("missing descriptor {name}"))
        };
        let source_row = &point.natural_jacobian[row_of("omega_variance[ETA_CL_OCC1]")];
        let replica_row = &point.natural_jacobian[row_of("omega_variance[ETA_CL_OCC2]")];
        assert_eq!(source_row, replica_row);
        let zero_row = &point.natural_jacobian[row_of("omega_covariance[ETA_CL_OCC2,ETA_V]")];
        assert!(zero_row.iter().all(|value| *value == 0.0));

        // Finite-difference cross-check against an independent re-evaluation at perturbed
        // coordinates (same method the mixed-domain test above uses) — every natural row,
        // including replica and fixed-zero rows, not just the free-coordinate diagonal.
        let h = 1e-6;
        for column in 0..coordinates.len() {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[column] += h;
            minus[column] -= h;
            let plus = field.parameter_point_at(&plus).unwrap();
            let minus = field.parameter_point_at(&minus).unwrap();
            for row in 0..point.natural_values.len() {
                let finite_difference =
                    (plus.natural_values[row] - minus.natural_values[row]) / (2.0 * h);
                assert!(
                    (finite_difference - point.natural_jacobian[row][column]).abs() < 2e-7,
                    "Jacobian mismatch at ({row},{column})"
                );
            }
        }

        let recovered = field
            .coordinates_from_natural_values(&point.natural_values)
            .unwrap();
        for (actual, expected) in recovered.iter().zip(&coordinates) {
            assert!((actual - expected).abs() < 1e-9);
        }
    }

    /// Issue #319: the plan-only chart covers the occasion and period tiers after FREM's place,
    /// as the first-order law's layout does. A correlated Pi with one held effect and a
    /// correlated Rho: the coordinates round-trip, the free cells are `Independent` in coordinate
    /// order and the held ones `HeldFixed`, and every natural row of the rectangular Jacobian
    /// matches central differences of the recompiled plan's own cells (a held row is zero).
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn occasion_and_period_tiers_are_in_the_plan_chart_and_their_jacobian_matches_differences() {
        let iov = load_model_package(include_bytes!(
            "../../../fixtures/one_compartment_oral_iov_formulation.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
        let mut value = serde_json::to_value(&iov.model).unwrap();
        let blocks = value["random_effects"].as_array_mut().unwrap();
        blocks[1]["effects"] = serde_json::json!(["KAPPA_CL", "KAPPA_A", "KAPPA_B"]);
        blocks[1]["covariance"] =
            serde_json::json!([[0.04, 0.01, 0.0], [0.01, 0.06, 0.0], [0.0, 0.0, 0.03]]);
        blocks.push(serde_json::json!({
            "id": "IOP",
            "effects": ["KAPPA_P1", "KAPPA_P2"],
            "covariance": [[0.05, 0.02], [0.02, 0.07]],
            "level": {"period": {
                "trigger": {"kind": "dose"},
                "sharing": {"mode": "independent"},
                "before_first_boundary": "own_occasion"
            }}
        }));
        let model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let request = mantra_model::held::HeldParameterRequest::new(vec![
            mantra_model::held::HeldTarget::RandomEffectGroup {
                block: mantra_types::SemanticId("IOV".into()),
                effects: vec![mantra_types::SemanticId("KAPPA_B".into())],
            },
        ]);
        let held = mantra_model::held::resolve_held_parameters(&model, &request).unwrap();
        let plan = model
            .compile()
            .unwrap()
            .with_held_parameters(&held)
            .unwrap();

        let coordinates = coordinates_of(&plan).unwrap();
        let base = plan.free_fixed_coordinates().len()
            + plan.free_residual_log_coordinates().len()
            + plan.omega_coordinate_dimension();
        // 3 free Pi cells (KAPPA_CL, KAPPA_A), then 3 Rho cells.
        assert_eq!(coordinates.len(), base + 3 + 3);
        let round_trip =
            coordinates_of(&apply_coordinates_of(&plan, &coordinates).unwrap()).unwrap();
        for (a, b) in round_trip.iter().zip(&coordinates) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }

        let descriptors = natural_parameter_descriptors_of(&plan).unwrap();
        let tier: Vec<&NaturalParameterDescriptor> = descriptors
            .iter()
            .filter(|d| d.parameter.starts_with("pi_") || d.parameter.starts_with("rho_"))
            .collect();
        let names: Vec<&str> = tier.iter().map(|d| d.parameter.as_str()).collect();
        assert_eq!(
            names,
            [
                "pi_variance[KAPPA_CL]",
                "pi_covariance[KAPPA_A,KAPPA_CL]",
                "pi_variance[KAPPA_A]",
                "pi_covariance[KAPPA_B,KAPPA_CL]",
                "pi_covariance[KAPPA_B,KAPPA_A]",
                "pi_variance[KAPPA_B]",
                "rho_variance[KAPPA_P1]",
                "rho_covariance[KAPPA_P2,KAPPA_P1]",
                "rho_variance[KAPPA_P2]",
            ]
        );
        let held_cells: Vec<&str> = tier
            .iter()
            .filter(|d| matches!(d.derivation, ParameterDerivation::HeldFixed { .. }))
            .map(|d| d.parameter.as_str())
            .collect();
        assert_eq!(
            held_cells,
            [
                "pi_covariance[KAPPA_B,KAPPA_CL]",
                "pi_covariance[KAPPA_B,KAPPA_A]",
                "pi_variance[KAPPA_B]"
            ]
        );
        assert_eq!(tier[2].kind, NaturalParameterKind::PiVariance);
        assert_eq!(tier[7].kind, NaturalParameterKind::RhoCovariance);
        assert_eq!(
            tier[6].chart,
            "row_major_log_cholesky_to_rho_lower_triangle"
        );

        let point = parameter_point_at_of(&plan, &coordinates).unwrap();
        assert_eq!(point.natural_values.len(), descriptors.len());
        let row_of = |name: &str| {
            descriptors
                .iter()
                .position(|d| d.parameter == name)
                .unwrap()
        };
        assert_eq!(
            point.natural_values[row_of("pi_covariance[KAPPA_A,KAPPA_CL]")],
            0.01
        );
        assert_eq!(point.natural_values[row_of("pi_variance[KAPPA_B]")], 0.03);
        assert_eq!(
            point.natural_values[row_of("rho_covariance[KAPPA_P2,KAPPA_P1]")],
            0.02
        );
        assert!(point.natural_jacobian[row_of("pi_variance[KAPPA_B]")]
            .iter()
            .all(|value| *value == 0.0));
        let h = 1e-6;
        for column in 0..coordinates.len() {
            let mut plus = coordinates.clone();
            let mut minus = coordinates.clone();
            plus[column] += h;
            minus[column] -= h;
            let plus = parameter_point_at_of(&plan, &plus).unwrap();
            let minus = parameter_point_at_of(&plan, &minus).unwrap();
            for row in 0..point.natural_values.len() {
                let finite_difference =
                    (plus.natural_values[row] - minus.natural_values[row]) / (2.0 * h);
                assert!(
                    (finite_difference - point.natural_jacobian[row][column]).abs() < 2e-7,
                    "Jacobian mismatch at {} column {column}: {finite_difference} vs {}",
                    descriptors[row].parameter,
                    point.natural_jacobian[row][column]
                );
            }
        }
    }
}
