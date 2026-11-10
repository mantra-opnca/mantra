//! Occasion-aware (issue #52 Stage 4) metric-field primitives, the sibling of
//! `geometric_uncertainty.rs` for a model with an occasion-level random-effect block.
//!
//! **Not an extension of [`crate::geometric_uncertainty::PopulationMetricField`].** Every prior
//! Stage 4 decision (`occasion_fit`, `mantra_information::occasion_information`,
//! `occasion_fit::assemble_occasion_metric`) built an independent occasion-aware sibling rather
//! than generalizing the eta-only path in place, and this module follows the same pattern: the
//! eta-only field's coordinate chart, natural-parameter kinds, and `ExperimentalMetricKind` stay
//! exactly as they are for every eta-only fit.
//!
//! **Chart.** `[fixed_log; omega_log_cholesky; pi_log_cholesky; residual_log]` —
//! `crate::JointCoordinates`'s own block order (`crate::read_coordinates`/`crate::apply_coordinates`,
//! also what `crate::occasion_fit`'s RTR permutation and Riemannian metric use) — deliberately
//! *not* the eta-only field's `[fixed_log; residual_log; omega_log_cholesky]` order.
//!
//! **Metric kind.** Only one is in scope this round: a blockwise expected-information assembly
//! built on `mantra_information::occasion_expected_information_blocks_cached`, dense (cross-
//! information included) among Omega, Pi, and residual. See
//! [`OccasionExperimentalMetricKind`]'s own doc comment for why an occasion-aware analog of the
//! eta-only path's `ObservedLaplaceHessian` kind is out of scope.

#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::SegmentedPopulation;
use mantra_engine::occasion_population::evaluate_population_occasion_aware;
use mantra_information::{
    occasion_expected_information_blocks_cached, occasion_fixed_information_at_conditional_modes,
    OccasionExpectedInformationBlocks,
};
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor, SpdPoint,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::chart_units::{chart_units_in, ChartBlock};
use crate::geometric_uncertainty::{
    apply_relative_ridge, determinant, OmegaCellClassifier, ParameterDerivation, ParameterPoint,
};

/// Simulated population replicates behind a Monte Carlo uncertainty metric (larger than the fit's own
/// preconditioner, since a covariance is read off it).
pub const MONTE_CARLO_UNCERTAINTY_SAMPLES: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionExperimentalMetricKind {
    /// A blockwise expected-information assembly reusing
    /// `mantra_information::occasion_expected_information_blocks_cached`, dense (cross-information
    /// included) among Omega, Pi, and residual — see `OccasionMetricField::metric_at`.
    ///
    /// An occasion-aware analog of the eta-only path's `ObservedLaplaceHessian` kind is out of
    /// scope this round: the occasion population closure's Hessian
    /// (`mantra_information::population_occasion_laplace_nll_closure`) deliberately excludes the
    /// Laplace log-determinant's curvature (Research Question A,
    /// `validation/occasion_logdet_backend_spike/README.md`, still open), so there is no dense
    /// observed-information primitive to build an occasion analog from without new AD
    /// infrastructure — a separate, larger piece of work, not attempted here.
    ExpectedBlockProductWithVarianceComponentCrossTerms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OccasionNaturalParameterKind {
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
    PiVariance,
    PiCovariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionNaturalParameterDescriptor {
    pub parameter: String,
    pub coordinate_parameter: String,
    pub kind: OccasionNaturalParameterKind,
    pub chart: String,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
    pub percent_rse_meaningful: bool,
    /// How a parameter relation's dependent (issue #98) is derived. Absent for every parameter
    /// that owns a coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<crate::geometric_uncertainty::ParameterDerivation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OccasionMetricProvenance {
    pub kind: OccasionExperimentalMetricKind,
    pub objective: String,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub block_treatment: String,
    pub ridge: f64,
}

pub struct OccasionMetricField<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: OccasionExperimentalMetricKind,
    finite_difference_step: f64,
    ridge: f64,
    /// Whether the fixed-effect block is conditional Gauss-Newton at each subject's joint mode
    /// rather than the `latent = 0` expected block (issues #190/#191), resolved once at the
    /// field's base point on first use and then held for every `metric_at` call so a
    /// finite-difference metric jet never mixes two sources. Conditional exactly when the base
    /// point's `latent = 0` block is numerically rank-deficient
    /// (`crate::fixed_effect_metric_is_degenerate`) — e.g. a `random_effect_transforms` shape
    /// parameter on an eta or a kappa, which that block carries no information on and whose
    /// variance would otherwise be reported at the inverse of the ridge. Lazy so constructing a
    /// field never evaluates the model.
    conditional_fixed_block: std::sync::OnceLock<bool>,
}

impl<'a> OccasionMetricField<'a> {
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        kind: OccasionExperimentalMetricKind,
        finite_difference_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        // A held parameter or group is no coordinate of the metric (issue #325): the chart,
        // the information blocks and the closures are over the free coordinates, and the natural
        // rows tag what is held (`natural_parameter_descriptors`). Residual relations stay
        // refused, as they are on every occasion fit.
        model.reject_residual_relations("OccasionMetricField::new")?;
        if model.occasion_block.is_none() {
            return Err(MantraError::Validation(
                "OccasionMetricField needs an occasion-level random-effect block; use \
                 PopulationMetricField for an eta-only model"
                    .into(),
            ));
        }
        if model.period_block.is_some() {
            // Issue #81 Stage 2a phase 4: `occasion_expected_information_blocks_cached` now
            // computes a real Rho block for a period-block model, but this module's own chart
            // (`[fixed_log; omega_log_cholesky; pi_log_cholesky; residual_log]`) and dense
            // assembly (`assemble_occasion_metric_dense`) have no Rho coordinate or Rho/`*_rho_
            // cross` term at all — reaching them with a period-block model would silently produce
            // a metric missing the period-level random effect's own uncertainty entirely, rather
            // than an explicit gap. Defense in depth alongside the still-unlanded fitting-path
            // support this metric field is meant to report uncertainty for.
            return Err(MantraError::Unsupported(
                "OccasionMetricField does not yet extend its chart or dense assembly to a \
                 period-level Rho block (issue #81 Stage 2a phase 4); uncertainty reporting for a \
                 model with a period-level random-effect block is not yet supported"
                    .into(),
            ));
        }
        if !model.omega_replicas.is_empty() {
            // Issues #98/#186: covariance replication is landed for the eta-only
            // `PopulationMetricField`/`ParameterUncertaintyReport` path, but this occasion-aware
            // sibling's coordinate/Jacobian bookkeeping below still assumes every Omega entry has
            // its own free coordinate — combining a subject-level `same` declaration with an
            // occasion-level block is unsupported until that is wired.
            return Err(MantraError::Unsupported(
                "covariance replication ('same', issues #98/#186) on the subject-level Omega \
                 block is not yet supported together with an occasion-level random-effect block"
                    .into(),
            ));
        }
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
        // Issue #81 axis 3 phase 8e: `occasion_expected_information_blocks_cached` now resolves a
        // Subject-/Occasion-level binding correctly (phase 8d); a `Period`-level binding can never
        // actually reach here (it would require a period block, already rejected above), and
        // `Group` still needs phase 9's own structure.
        mantra_engine::reject_group_residual_effect_bindings(model, "OccasionMetricField::new")?;
        Ok(Self {
            model,
            population,
            policy,
            kind,
            finite_difference_step,
            ridge,
            conditional_fixed_block: std::sync::OnceLock::new(),
        })
    }

    /// Whether the fixed-effect block is conditional Gauss-Newton (see the field's doc comment).
    pub fn fixed_block_is_conditional(&self) -> Result<bool> {
        if let Some(resolved) = self.conditional_fixed_block.get() {
            return Ok(*resolved);
        }
        if self.model.uses_monte_carlo_information() {
            // The Monte Carlo metric is one dense estimate with no separate fixed block to switch.
            return Ok(false);
        }
        let at_zero = occasion_expected_information_blocks_cached(
            self.model,
            self.population,
            self.policy,
            self.finite_difference_step,
            None,
        )?
        .fixed;
        let resolved = crate::fixed_effect_metric_is_degenerate(
            &at_zero,
            &crate::chart_units::fixed_chart_units(self.model),
        );
        Ok(*self.conditional_fixed_block.get_or_init(|| resolved))
    }

    /// `[fixed_log; omega_log_cholesky; pi_log_cholesky; residual_log]` (this module's doc).
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        Ok(crate::read_coordinates(self.model)?.to_vec())
    }

    /// One name per coordinate, in the same `[fixed; omega; pi; residual]` order as `coordinates()`:
    /// the free ones only (issue #325), so a held parameter, group or cell has none here and a row
    /// in `natural_parameter_descriptors()` instead.
    pub fn parameter_names(&self) -> Vec<String> {
        let model = self.model;
        let occasion = model
            .occasion_block
            .as_ref()
            .expect("occasion block validated in OccasionMetricField::new");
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
        let free_pi = model.pi_free_indices();
        for a in 0..free_pi.len() {
            for b in 0..=a {
                let (i, j) = (free_pi[a], free_pi[b]);
                names.push(if i == j {
                    format!("pi_variance[{}]", occasion.kappa_ids[i].0)
                } else {
                    format!(
                        "pi_covariance[{},{}]",
                        occasion.kappa_ids[i].0, occasion.kappa_ids[j].0
                    )
                });
            }
        }
        names.extend(
            model
                .free_residual_parameter_ids()
                .iter()
                .map(|id| id.0.clone()),
        );
        names
    }

    pub fn provenance(&self) -> Result<OccasionMetricProvenance> {
        if self.model.uses_monte_carlo_information() {
            return Ok(OccasionMetricProvenance {
                kind: self.kind,
                objective: "none: optimization-style metric evaluated around a LaplaceContinuous joint_laplace fit".into(),
                expectation: format!("Monte Carlo score outer product of the occasion-aware closure over {} simulated population replicates (fixed keyed seed): E[score score^T] estimated subject by subject; the likelihood has no usable per-record Fisher weight (a latent chain, or a family with no closed form)", MONTE_CARLO_UNCERTAINTY_SAMPLES),
                chart: "declared fixed-effect domain charts; residual on its declared chart; Omega log-Cholesky; Pi log-Cholesky".into(),
                random_effect_treatment: "marginalized by the joint_laplace closure at each simulated subject's own conditional mode".into(),
                block_treatment: "dense over every coordinate (cross-information included); a noisy estimate, not an exact information".into(),
                ridge: self.ridge,
            });
        }
        Ok(OccasionMetricProvenance {
            kind: self.kind,
            objective: "none: optimization-style metric evaluated around a LaplaceContinuous joint_laplace fit".into(),
            expectation: if self.fixed_block_is_conditional()? {
                "blockwise information: fixed effects by conditional Gauss-Newton at each subject's own joint (eta, kappa) conditional mode, because the latent=0 expected fixed block is numerically rank-deficient at the base point (issues #190/#191); Omega, Pi, and residual expected information at each subject's own joint (eta, kappa) conditional mode".into()
            } else {
                "blockwise expected information: fixed effects at latent=0 (eta=kappa=0); Omega, Pi, and residual at each subject's own joint (eta, kappa) conditional mode".into()
            },
            chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky; Pi log-Cholesky".into(),
            random_effect_treatment: "heterogeneous by declared block provider; no claim of a single exact marginal Fisher metric; Pi is nested within Omega (mantra_information::occasion_information's module doc)".into(),
            block_treatment: "block diagonal between fixed and {omega, pi, residual}; dense (omega x pi, omega x residual, pi x residual cross-information included) among omega, pi, and residual".into(),
            ridge: self.ridge,
        })
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        let base = crate::read_coordinates(self.model)?;
        let expected = base.to_vec().len();
        if coordinates.len() != expected {
            return Err(MantraError::Validation(format!(
                "occasion metric coordinate dimension mismatch: expected {expected}, got {}",
                coordinates.len()
            )));
        }
        crate::apply_coordinates(self.model, &base.with_vec(coordinates))
    }

    pub fn metric_at(&self, coordinates: &[f64]) -> Result<MetricTensor> {
        let (mut values, units) = self.unregularized_metric_at(coordinates)?;
        apply_relative_ridge(&mut values, self.ridge, &units)?;
        MetricTensor::new(values)
    }

    /// The metric at `coordinates` before the ridge, with the unit of each coordinate (issue
    /// #106).
    pub fn unregularized_metric_at(
        &self,
        coordinates: &[f64],
    ) -> Result<(Vec<Vec<f64>>, Vec<crate::chart_units::ChartUnit>)> {
        let candidate = self.apply_coordinates(coordinates)?;
        let units = chart_units_in(
            &candidate,
            &[
                ChartBlock::Fixed,
                ChartBlock::Omega,
                ChartBlock::Pi,
                ChartBlock::Residual,
            ],
        )?;
        if candidate.uses_monte_carlo_information() {
            return Ok((self.monte_carlo_metric_values(&candidate)?, units));
        }
        let mut blocks = occasion_expected_information_blocks_cached(
            &candidate,
            self.population,
            self.policy,
            self.finite_difference_step,
            None,
        )?;
        if self.fixed_block_is_conditional()? {
            blocks.fixed = occasion_fixed_information_at_conditional_modes(
                &candidate,
                self.population,
                self.policy,
                None,
            )?;
        }
        Ok((assemble_occasion_metric_dense(&blocks), units))
    }

    /// The dense Monte Carlo score information in `[fixed; omega; pi; residual]` order (the closure's
    /// own layout is `[fixed; residual; omega; pi]`).
    fn monte_carlo_metric_values(&self, candidate: &ExecutableModelPlan) -> Result<Vec<Vec<f64>>> {
        let information = mantra_information::monte_carlo_occasion_score_information(
            candidate,
            self.population,
            self.policy,
            MONTE_CARLO_UNCERTAINTY_SAMPLES,
            crate::MONTE_CARLO_METRIC_SEED,
        )?;
        crate::metric_blocks::record_monte_carlo_blocks(&information);
        // The closure's theta holds the free coordinates only (issue #325).
        let p = candidate.free_fixed_parameter_ids().len();
        let r = candidate.free_residual_parameter_ids().len();
        let dimension = information.values.len();
        // theta index of each output coordinate: fixed, then omega and pi (theta order after the
        // residual block), then residual.
        let mut order: Vec<usize> = (0..p).collect();
        order.extend(p + r..dimension);
        order.extend(p..p + r);
        Ok(order
            .iter()
            .map(|&a| order.iter().map(|&b| information.values[a][b]).collect())
            .collect())
    }

    pub fn metric_jet(&self, derivative_step: f64) -> Result<MetricJet> {
        finite_difference_metric_jet(&self.coordinates()?, derivative_step, &|coordinates| {
            self.metric_at(coordinates)
        })
    }

    pub fn connection(&self, derivative_step: f64) -> Result<LeviCivitaConnection> {
        levi_civita_connection(&self.metric_jet(derivative_step)?)
    }

    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        Ok(self.laplace_evaluation_at(coordinates)?.objective)
    }

    /// The objective at `coordinates` and what its evaluation says of each subject's block: a
    /// subject whose mode search stopped short is in the value, and named (issue #283).
    pub fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        let candidate = self.apply_coordinates(coordinates)?;
        let settings = crate::occasion_fit::settings_for(self.policy);
        // The evaluation takes no policy: the region is opened here so it runs on the requested
        // threads.
        let evaluation = mantra_exec::scope(self.policy.num_threads, || {
            evaluate_population_occasion_aware(&candidate, self.population, &settings)
        })??;
        let objective = evaluation.objective.ok_or_else(|| {
            MantraError::Numerical(format!(
                "{} of {} subjects failed evaluation at this point",
                evaluation.failed_subjects, evaluation.total_subjects
            ))
        })?;
        Ok(mantra_information::ObjectiveEvaluation {
            objective,
            blocks: mantra_information::block_evaluations::of_occasion_evaluation(&evaluation),
        })
    }

    /// What one of this field's Laplace blocks is.
    pub fn block_kind(&self) -> mantra_information::BlockKind {
        mantra_information::BlockKind::SubjectWithOccasions
    }

    pub fn natural_parameter_descriptors(&self) -> Result<Vec<OccasionNaturalParameterDescriptor>> {
        let mut descriptors = Vec::new();
        // Every declared structural parameter, a held one too (issue #325).
        for id in &crate::relation_rows::natural_fixed_ids(self.model) {
            let parameter = self
                .model
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled fixed parameter");
            let (kind, chart, lower_bound, upper_bound, percent_rse_meaningful) =
                match parameter.domain {
                    ParameterDomain::Real => (
                        OccasionNaturalParameterKind::FixedReal,
                        "identity_euclidean".into(),
                        None,
                        None,
                        false,
                    ),
                    ParameterDomain::Positive => (
                        OccasionNaturalParameterKind::FixedPositive,
                        "log_positive".into(),
                        Some(0.0),
                        None,
                        true,
                    ),
                    ParameterDomain::Bounded { lower, upper } => (
                        OccasionNaturalParameterKind::FixedBounded,
                        "scaled_logit_bounded".into(),
                        Some(lower),
                        Some(upper),
                        false,
                    ),
                    // A shifted parameter is not on a ratio scale, so a percent RSE is not
                    // meaningful for it (same reasoning as `Real`).
                    ParameterDomain::GreaterThan { lower } => (
                        OccasionNaturalParameterKind::FixedGreaterThan,
                        "shifted_log_greater_than".into(),
                        Some(lower),
                        None,
                        false,
                    ),
                    // Mirror of `GreaterThan`: not a ratio scale, so a percent RSE is not meaningful.
                    ParameterDomain::LessThan { upper } => (
                        OccasionNaturalParameterKind::FixedLessThan,
                        "reflected_log_less_than".into(),
                        None,
                        Some(upper),
                        false,
                    ),
                    // `p = 0` is a legitimate value here, so a percent RSE is not meaningful.
                    ParameterDomain::Nonnegative => (
                        OccasionNaturalParameterKind::FixedNonnegative,
                        "square_nonnegative".into(),
                        Some(0.0),
                        None,
                        false,
                    ),
                };
            descriptors.push(OccasionNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful,
                derivation: self.model.held_fixed_parameter_ids.contains(id).then_some(
                    ParameterDerivation::HeldFixed {
                        declared_value: parameter.value,
                    },
                ),
            });
        }
        let classifier = OmegaCellClassifier::new(self.model);
        for i in 0..self.model.eta_dimension() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("omega_variance[{}]", self.model.eta_ids[i].0),
                        OccasionNaturalParameterKind::OmegaVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "omega_covariance[{},{}]",
                            self.model.eta_ids[i].0, self.model.eta_ids[j].0
                        ),
                        OccasionNaturalParameterKind::OmegaCovariance,
                        false,
                    )
                };
                descriptors.push(OccasionNaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter: format!("omega_log_cholesky_{i}_{j}"),
                    kind,
                    chart: "row_major_log_cholesky_to_omega_lower_triangle".into(),
                    lower_bound: (i == j).then_some(0.0),
                    upper_bound: None,
                    percent_rse_meaningful: meaningful,
                    derivation: match classifier.derivation(i, j) {
                        ParameterDerivation::Independent => None,
                        held_or_tied => Some(held_or_tied),
                    },
                });
            }
        }
        // Pi's cells, held ones tagged as Omega's are (issue #325): the shared tier listing.
        for tier in crate::geometric_uncertainty::covariance_tiers(self.model)
            .into_iter()
            .filter(|tier| tier.is_occasion())
        {
            for descriptor in tier.descriptors() {
                descriptors.push(OccasionNaturalParameterDescriptor {
                    parameter: descriptor.parameter,
                    coordinate_parameter: descriptor.coordinate_parameter,
                    kind: match descriptor.kind {
                        crate::geometric_uncertainty::NaturalParameterKind::PiVariance => {
                            OccasionNaturalParameterKind::PiVariance
                        }
                        _ => OccasionNaturalParameterKind::PiCovariance,
                    },
                    chart: descriptor.chart,
                    lower_bound: descriptor.lower_bound,
                    upper_bound: descriptor.upper_bound,
                    percent_rse_meaningful: descriptor.percent_rse_meaningful,
                    derivation: match descriptor.derivation {
                        ParameterDerivation::Independent => None,
                        held => Some(held),
                    },
                });
            }
        }
        for id in self.model.residual_parameter_ids() {
            let parameter = self
                .model
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == id)
                .expect("compiled residual parameter");
            let (chart, lower_bound, upper_bound) = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => {
                    ("log_positive".into(), Some(0.0), None)
                }
                ParameterDomain::Bounded { lower, upper } => {
                    ("scaled_logit_bounded".into(), Some(lower), Some(upper))
                }
                ParameterDomain::Real => ("identity_euclidean".into(), None, None),
                // Rejected for residual parameters by `compile()`; kept exhaustive regardless.
                ParameterDomain::GreaterThan { lower } => {
                    ("shifted_log_greater_than".into(), Some(lower), None)
                }
                ParameterDomain::LessThan { upper } => {
                    ("reflected_log_less_than".into(), None, Some(upper))
                }
            };
            descriptors.push(OccasionNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind: OccasionNaturalParameterKind::ResidualScale,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful: matches!(
                    parameter.domain,
                    ParameterDomain::Positive | ParameterDomain::Nonnegative
                ),
                derivation: self
                    .model
                    .held_residual_parameter_ids
                    .contains(&id)
                    .then_some(ParameterDerivation::HeldFixed {
                        declared_value: parameter.value,
                    }),
            });
        }
        // A theta relation's dependents (issue #98) follow every coordinate's entry.
        for (
            id,
            domain_kind,
            chart,
            lower_bound,
            upper_bound,
            percent_rse_meaningful,
            derivation,
        ) in crate::relation_rows::dependent_descriptor_fields(self.model)
        {
            use crate::relation_rows::FixedDomainKind;
            let kind = match domain_kind {
                FixedDomainKind::Real => OccasionNaturalParameterKind::FixedReal,
                FixedDomainKind::Positive => OccasionNaturalParameterKind::FixedPositive,
                FixedDomainKind::Bounded => OccasionNaturalParameterKind::FixedBounded,
                FixedDomainKind::GreaterThan => OccasionNaturalParameterKind::FixedGreaterThan,
                FixedDomainKind::LessThan => OccasionNaturalParameterKind::FixedLessThan,
                FixedDomainKind::Nonnegative => OccasionNaturalParameterKind::FixedNonnegative,
            };
            descriptors.push(OccasionNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful,
                derivation: Some(derivation),
            });
        }
        Ok(descriptors)
    }

    /// The natural entries (every declared parameter and covariance cell, a held one too) and
    /// their Jacobian over the free coordinates: rectangular where something is held (issue
    /// #325), a held entry's row all zero, and the determinant that of the square block of the
    /// entries that own a coordinate.
    pub fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        let candidate = self.apply_coordinates(coordinates)?;
        candidate
            .occasion_block
            .as_ref()
            .expect("occasion block validated in OccasionMetricField::new");
        let natural_fixed = crate::relation_rows::natural_fixed_ids(&candidate);
        let p_full = natural_fixed.len();
        let r_full = candidate.residual_parameter_ids().len();
        let q = candidate.eta_dimension();
        let omega_natural = q * (q + 1) / 2;
        let omega_coordinates = candidate.omega_coordinate_dimension();
        let tiers: Vec<_> = crate::geometric_uncertainty::covariance_tiers(&candidate)
            .into_iter()
            .filter(|tier| tier.is_occasion())
            .collect();
        let pi_natural: usize = tiers.iter().map(|tier| tier.natural_count()).sum();
        let pi_coordinates: usize = tiers.iter().map(|tier| tier.coordinate_count()).sum();
        let free_fixed: Vec<bool> = natural_fixed
            .iter()
            .map(|id| !candidate.held_fixed_parameter_ids.contains(id))
            .collect();
        let free_residual: Vec<bool> = candidate
            .residual_parameter_ids()
            .iter()
            .map(|id| !candidate.held_residual_parameter_ids.contains(id))
            .collect();
        let free_p = free_fixed.iter().filter(|free| **free).count();
        let free_r = free_residual.iter().filter(|free| **free).count();
        let natural_count = p_full + omega_natural + pi_natural + r_full;
        let mut natural_values = Vec::with_capacity(natural_count);
        let mut jacobian = vec![vec![0.0; coordinates.len()]; natural_count];
        let mut square_jacobian = vec![vec![0.0; coordinates.len()]; coordinates.len()];

        let mut next = 0;
        for (index, id) in natural_fixed.iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled fixed parameter");
            natural_values.push(parameter.value);
            if free_fixed[index] {
                let derivative = parameter.domain.coordinate_derivatives(parameter.value).0;
                jacobian[index][next] = derivative;
                square_jacobian[next][next] = derivative;
                next += 1;
            }
        }

        crate::geometric_uncertainty::place_omega(
            &candidate,
            free_p,
            p_full,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        )?;
        let mut coordinate_offset = free_p + omega_coordinates;
        let mut natural_offset = p_full + omega_natural;
        for tier in &tiers {
            tier.place(
                coordinate_offset,
                natural_offset,
                &mut natural_values,
                &mut jacobian,
                &mut square_jacobian,
            )?;
            coordinate_offset += tier.coordinate_count();
            natural_offset += tier.natural_count();
        }
        debug_assert_eq!(
            coordinate_offset,
            free_p + omega_coordinates + pi_coordinates
        );

        let mut next = coordinate_offset;
        for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled residual parameter");
            natural_values.push(parameter.value);
            if free_residual[offset] {
                let derivative = match parameter.domain {
                    ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                    _ => parameter.domain.coordinate_derivatives(parameter.value).0,
                };
                jacobian[natural_offset + offset][next] = derivative;
                square_jacobian[next][next] = derivative;
                next += 1;
            }
        }
        debug_assert_eq!(next, coordinates.len());
        debug_assert_eq!(coordinate_offset + free_r, coordinates.len());

        let determinant = determinant(&square_jacobian);
        // The determinant is the square block's; a relation's dependents (issue #98) follow it.
        crate::relation_rows::append_dependents(&candidate, &mut natural_values, &mut jacobian);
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

    /// The coordinates a vector of natural entries (the layout of `parameter_point_at`) names: only
    /// the free ones are solved for (issue #325), and a held entry's value is the plan's own, so
    /// whatever a caller supplied there (an independently perturbed draw, say) is corrected rather
    /// than fed through, as it is for the single-level chart.
    pub fn coordinates_from_natural_values(&self, natural_values: &[f64]) -> Result<Vec<f64>> {
        let natural_fixed = crate::relation_rows::natural_fixed_ids(self.model);
        let p = natural_fixed.len();
        let q = self.model.eta_dimension();
        let o = q * (q + 1) / 2;
        let k_dim = self.model.kappa_dimension();
        let k = k_dim * (k_dim + 1) / 2;
        let residual_ids = self.model.residual_parameter_ids();
        let r = residual_ids.len();
        // A relation's dependents (issue #98) are trailing entries with no coordinate.
        let dependents = crate::relation_rows::dependent_ids(self.model).len();
        if natural_values.len() != p + o + k + r + dependents {
            return Err(MantraError::Validation(format!(
                "natural parameter dimension mismatch: expected {}, got {}",
                p + o + k + r + dependents,
                natural_values.len()
            )));
        }
        let mut coordinates = Vec::with_capacity(natural_values.len());
        for (id, value) in natural_fixed
            .iter()
            .zip(&natural_values[..p])
            .filter(|(id, _)| !self.model.held_fixed_parameter_ids.contains(id))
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
        let lower_triangle = |size: usize, at: usize| -> Vec<Vec<f64>> {
            let mut matrix = vec![vec![0.0; size]; size];
            let mut cursor = at;
            for i in 0..size {
                for j in 0..=i {
                    matrix[i][j] = natural_values[cursor];
                    matrix[j][i] = natural_values[cursor];
                    cursor += 1;
                }
            }
            matrix
        };
        // Omega's free sub-block on the chart of its structure and held cell, a structural zero
        // corrected as the single-level chart corrects it (issue #34).
        let omega = lower_triangle(q, p);
        let free_omega = self.model.omega_free_indices();
        if !free_omega.is_empty() {
            let mut sub: Vec<Vec<f64>> = free_omega
                .iter()
                .map(|&i| free_omega.iter().map(|&j| omega[i][j]).collect())
                .collect();
            let pattern = mantra_manifolds::covariance_chart::free_omega_pattern(self.model)?;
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
            coordinates.extend(point.coordinates()?);
        }
        let pi = lower_triangle(k_dim, p + o);
        let free_pi = self.model.pi_free_indices();
        if !free_pi.is_empty() {
            let sub: Vec<Vec<f64>> = free_pi
                .iter()
                .map(|&i| free_pi.iter().map(|&j| pi[i][j]).collect())
                .collect();
            coordinates.extend(SpdPoint::new(sub)?.coordinates()?);
        }
        for (id, value) in residual_ids
            .iter()
            .zip(&natural_values[p + o + k..p + o + k + r])
            .filter(|(id, _)| !self.model.held_residual_parameter_ids.contains(id))
        {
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
        Ok(coordinates)
    }
}

/// Places `blocks.{fixed,omega,pi,residual}` on the diagonal at the same offsets
/// `crate::occasion_fit::assemble_occasion_metric` uses, plus writes the `omega_pi_cross`,
/// `omega_residual_cross`, and `pi_residual_cross` blocks (and their transposes) into the
/// off-diagonal cells that function leaves at zero. `fixed` stays block-diagonal against every
/// other block — `occasion_expected_information_blocks_cached` never computes a fixed-cross term,
/// matching the eta-only `ExpectedBlockProduct` metric's own precedent.
///
/// This is the intentionally distinct, dense sibling of
/// `crate::occasion_fit::assemble_occasion_metric`: that function deliberately drops these same
/// cross blocks because its only consumer (the trust-region fitter) always accepts steps against
/// the exact objective, so an imperfect metric only costs iterations, never correctness. A
/// reported *uncertainty* covariance has no such downstream correction, and
/// `mantra_information::occasion_information::tests::omega_pi_cross_information_relative_magnitude`
/// measured the Omega x Pi cross term at ~11% of `sqrt(omega * pi)` on a representative synthetic
/// cohort — real, not negligible — so it (and the other two sandwich-derived cross terms) is
/// included here.
fn assemble_occasion_metric_dense(blocks: &OccasionExpectedInformationBlocks) -> Vec<Vec<f64>> {
    let p = blocks.fixed.len();
    let o = blocks.omega.len();
    let k = blocks.pi.len();
    let r = blocks.residual.len();
    let d = p + o + k + r;
    let mut values = vec![vec![0.0; d]; d];
    for i in 0..p {
        for j in 0..p {
            values[i][j] = blocks.fixed[i][j];
        }
    }
    for i in 0..o {
        for j in 0..o {
            values[p + i][p + j] = blocks.omega[i][j];
        }
    }
    for i in 0..k {
        for j in 0..k {
            values[p + o + i][p + o + j] = blocks.pi[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            values[p + o + k + i][p + o + k + j] = blocks.residual[i][j];
        }
    }
    for i in 0..o {
        for j in 0..k {
            let value = blocks.omega_pi_cross[i][j];
            values[p + i][p + o + j] = value;
            values[p + o + j][p + i] = value;
        }
    }
    for i in 0..o {
        for j in 0..r {
            let value = blocks.omega_residual_cross[i][j];
            values[p + i][p + o + k + j] = value;
            values[p + o + k + j][p + i] = value;
        }
    }
    for i in 0..k {
        for j in 0..r {
            let value = blocks.pi_residual_cross[i][j];
            values[p + o + i][p + o + k + j] = value;
            values[p + o + k + j][p + o + i] = value;
        }
    }
    values
}

crate::uncertainty_pipeline::impl_descriptor_view!(OccasionNaturalParameterDescriptor);
crate::uncertainty_pipeline::impl_metric_field_adapter!(
    OccasionMetricField<'_>,
    OccasionNaturalParameterDescriptor
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::occasion_fit::tests::{
        iov_plan, iov_plan_with_residual_binding, synthetic_cohort, START, TRUTH,
    };

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-7,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    fn field<'a>(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
    ) -> OccasionMetricField<'a> {
        OccasionMetricField::new(
            model,
            population,
            policy,
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-6,
        )
        .unwrap()
    }

    /// Distinguishes this metric from `occasion_fit::assemble_occasion_metric`'s own
    /// block-diagonal one: the omega x pi cross block matches
    /// `occasion_expected_information_blocks_cached`'s own (nonzero) value exactly, while fixed
    /// stays block-diagonal against everything else.
    #[test]
    fn metric_is_dense_across_omega_pi_residual_and_block_diagonal_against_fixed() {
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let field = field(&model, &population, &policy);
        let coordinates = field.coordinates().unwrap();
        let metric = field.metric_at(&coordinates).unwrap();
        let values = metric.values();
        // The blocks at the plan the field itself evaluates: the chart round trip moves `Pi` by
        // an ulp (0.04 to 0.04000000000000001), and the comparison below is exact.
        let blocks = occasion_expected_information_blocks_cached(
            &field.apply_coordinates(&coordinates).unwrap(),
            &population,
            &policy,
            1e-4,
            None,
        )
        .unwrap();
        let p = blocks.fixed.len();
        let o = blocks.omega.len();
        let k = blocks.pi.len();
        let d = p + o + k + blocks.residual.len();

        for i in 0..p {
            for j in p..d {
                assert_eq!(values[i][j], 0.0, "fixed x other at ({i},{j})");
                assert_eq!(values[j][i], 0.0, "other x fixed at ({j},{i})");
            }
        }
        for i in 0..o {
            for j in 0..k {
                assert_eq!(values[p + i][p + o + j], blocks.omega_pi_cross[i][j]);
                assert_eq!(values[p + o + j][p + i], blocks.omega_pi_cross[i][j]);
            }
        }
        assert!(
            blocks
                .omega_pi_cross
                .iter()
                .flatten()
                .any(|value| value.abs() > 1e-9),
            "expected a nonzero omega x pi cross block on this cohort"
        );
    }

    /// Issue #81 Stage 2a phase 4: `occasion_expected_information_blocks_cached` now computes a
    /// real Rho block for a period-block model, but this module's own chart has no Rho coordinate
    /// at all — `OccasionMetricField::new` must reject a period-block model explicitly rather than
    /// silently building a metric that omits the period-level random effect's own uncertainty.
    #[test]
    fn new_rejects_a_period_block_model() {
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let mut value = serde_json::to_value(&model.model).unwrap();
        value["random_effects"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "id": "IOP_SYNTHETIC",
                "effects": ["KAPPA_PERIOD_SYNTHETIC"],
                "covariance": [[0.01]],
                "level": {"period": {
                    "trigger": {"kind": "dose"},
                    "sharing": {"mode": "independent"},
                    "before_first_boundary": "own_occasion"
                }}
            }));
        let synthetic_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let period_model = synthetic_model.compile().unwrap();
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let error = OccasionMetricField::new(
            &period_model,
            &population,
            &policy,
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-6,
        )
        .err()
        .unwrap();
        assert!(
            error.to_string().contains("period-level Rho block"),
            "{error}"
        );
    }

    /// Issue #81 axis 3 phase 5: before this guard, a declared residual-effect binding (even a
    /// Subject-level one) passed through this uncertainty metric field silently unapplied rather
    /// than erroring, since no engine-level closure/information-module support exists for it here
    /// yet.
    #[test]
    fn new_supports_a_subject_level_residual_effect_binding() {
        let model = iov_plan_with_residual_binding(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let field = OccasionMetricField::new(
            &model,
            &population,
            &policy,
            OccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-6,
        )
        .expect("a Subject-level residual-effect binding should be supported (issue #81 phase 8e)");
        let coordinates = field.coordinates().unwrap();
        let metric = field.metric_at(&coordinates).unwrap();
        for row in metric.values() {
            for value in row {
                assert!(value.is_finite());
            }
        }
    }

    #[test]
    fn natural_map_round_trips_and_jacobian_matches_differences() {
        let model = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&model, 8);
        let policy = policy();
        let field = field(&model, &population, &policy);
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
    }

    /// Issue #191: a kappa transform's shape parameter has an exactly-zero row in the `latent = 0`
    /// fixed block; the ridge would then report its variance at the inverse of the ridge. The field
    /// must switch to conditional Gauss-Newton there (and say so), and only there.
    #[test]
    fn a_blind_kappa_transform_shape_gets_an_informed_metric_row_and_the_provenance_says_so() {
        let truth = iov_plan(TRUTH.0, TRUTH.1, TRUTH.2, TRUTH.3, TRUTH.4);
        let population = synthetic_cohort(&truth, 8);
        let policy = policy();
        let declared = crate::occasion_fit::tests::box_cox_on_kappa(START);
        let lambda = declared
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "KAPPA_LAMBDA")
            .unwrap();
        let blind = field(&declared, &population, &policy);
        assert!(blind.fixed_block_is_conditional().unwrap());
        assert!(blind
            .provenance()
            .unwrap()
            .expectation
            .contains("conditional Gauss-Newton"));
        let coordinates = blind.coordinates().unwrap();
        let metric = blind.metric_at(&coordinates).unwrap();
        // Ridge-only is exactly `1e-6 * max(|0|, 1)`; an informed row is hundreds of times larger.
        assert!(
            metric.values()[lambda][lambda] > 1e-4,
            "{}",
            metric.values()[lambda][lambda]
        );
        // An ordinary model keeps the latent=0 block and its historical provenance text.
        let plain = iov_plan(START.0, START.1, START.2, START.3, START.4);
        let ordinary = field(&plain, &population, &policy);
        assert!(!ordinary.fixed_block_is_conditional().unwrap());
        assert!(ordinary
            .provenance()
            .unwrap()
            .expectation
            .contains("fixed effects at latent=0"));
    }
}
