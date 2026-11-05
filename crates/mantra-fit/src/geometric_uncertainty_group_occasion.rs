//! Group + occasion/period (issue #81 axis 1 item C, phase C-x) metric-field primitives: the
//! group-hub sibling of `geometric_uncertainty_group.rs`, crossed with `geometric_uncertainty_
//! occasion.rs`, for a model whose group hub's own members are themselves occasion/period-block
//! subjects.
//!
//! **Not an extension of either sibling** — a fresh combination, the same precedent every prior
//! axis-1/Stage-4 module follows (see `geometric_uncertainty_group.rs`'s own doc comment for why).
//!
//! **Chart.** `[fixed_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
//! sigma_group_log_cholesky; residual_log]` — already exactly what the general
//! `crate::JointCoordinates`/`crate::read_coordinates` flattening produces for a group+occasion(
//! +period) plan, so no new coordinate plumbing is needed here at all (the same "reuse the general
//! flattening" precedent `GroupMetricField`/`OccasionMetricField` each already rely on).
//!
//! **Metric kind.** Only one is in scope: a blockwise expected-information assembly built on
//! `mantra_information::group_occasion_expected_information_blocks_cached`, dense (cross-
//! information included) among Omega, Pi, Rho, Sigma_group, and residual.
//!
//! **Monte Carlo score path** (issue #81 axis 1 item A, ported here in phase C-xiv): a model whose
//! likelihood needs one (`ExecutableModelPlan::uses_monte_carlo_information`) dispatches to
//! `mantra_information::monte_carlo_group_occasion_score_information` instead of the closed-form
//! dense assembly above, mirroring `GroupMetricField`/`OccasionMetricField`'s own item-A wiring.
//!
//! **Conditional-mode fixed-effect fallback** (issue #81 axis 1 items A/B, mirroring both
//! siblings' issues #190/#191 handling): the fixed block is the `latent = 0` expected block unless
//! that block is numerically rank-deficient (`crate::fixed_effect_metric_is_degenerate`), in which
//! case it switches to conditional Gauss-Newton at each group's own joint `[kappa_g; latent_1;
//! ...; latent_m]` conditional mode
//! (`mantra_information::group_occasion_fixed_information_at_conditional_modes`).

#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::SegmentedPopulation;
use mantra_information::{
    group_occasion_expected_information_blocks_cached,
    group_occasion_fixed_information_at_conditional_modes, GroupOccasionExpectedInformationBlocks,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::chart_units::{chart_units_in, ChartBlock};
use crate::geometric_uncertainty::{apply_relative_ridge, determinant, ParameterPoint};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupOccasionExperimentalMetricKind {
    /// A blockwise expected-information assembly reusing
    /// `mantra_information::group_occasion_expected_information_blocks_cached`, dense
    /// (cross-information included) among Omega, Pi, Rho, Sigma_group, and residual — see
    /// `GroupOccasionMetricField::metric_at`.
    ExpectedBlockProductWithVarianceComponentCrossTerms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupOccasionNaturalParameterKind {
    FixedReal,
    FixedPositive,
    FixedBounded,
    FixedGreaterThan,
    FixedLessThan,
    FixedNonnegative,
    ResidualScale,
    OmegaVariance,
    OmegaCovariance,
    PiVariance,
    PiCovariance,
    RhoVariance,
    RhoCovariance,
    SigmaGroupVariance,
    SigmaGroupCovariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupOccasionNaturalParameterDescriptor {
    pub parameter: String,
    pub coordinate_parameter: String,
    pub kind: GroupOccasionNaturalParameterKind,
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
pub struct GroupOccasionMetricProvenance {
    pub kind: GroupOccasionExperimentalMetricKind,
    pub objective: String,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub block_treatment: String,
    pub ridge: f64,
}

pub struct GroupOccasionMetricField<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: GroupOccasionExperimentalMetricKind,
    finite_difference_step: f64,
    /// The population closure's own logdet-gradient finite-difference step — only its
    /// `laplace_nll_at` consumer needs this.
    logdet_step: f64,
    ridge: f64,
    /// Whether the fixed-effect block is conditional Gauss-Newton at each group's own joint mode
    /// rather than the `latent = 0` expected block (issue #81 axis 1 items A/B), resolved once at
    /// the field's base point on first use and held for every `metric_at` call.
    conditional_fixed_block: std::sync::OnceLock<bool>,
}

impl<'a> GroupOccasionMetricField<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        kind: GroupOccasionExperimentalMetricKind,
        finite_difference_step: f64,
        logdet_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        // Its residual block is every residual parameter's, which a relation between residual
        // parameters' dependent (issue #98) is not.
        model.reject_any_held("GroupOccasionMetricField::new")?;
        if model.group_chain.is_empty() {
            return Err(MantraError::Validation(
                "GroupOccasionMetricField needs a group-level random-effect block; use \
                 OccasionMetricField for an occasion-only model"
                    .into(),
            ));
        }
        if model.group_chain.len() != 1 || model.group_chain[0].parent.is_some() {
            return Err(MantraError::Unsupported(
                "GroupOccasionMetricField supports only a single, unparented group-level \
                 random-effect block (issue #81 axis 1 scope)"
                    .into(),
            ));
        }
        if model.occasion_block.is_none() {
            return Err(MantraError::Validation(
                "GroupOccasionMetricField needs an occasion-level random-effect block; use \
                 GroupMetricField for a group-only model"
                    .into(),
            ));
        }
        if !model.omega_replicas.is_empty() {
            // Issues #98/#186: mirrors `GroupMetricField::new`/`OccasionMetricField::new`'s
            // identical check — this combination's coordinate/Jacobian bookkeeping still assumes
            // every Omega entry has its own free coordinate.
            return Err(MantraError::Unsupported(
                "covariance replication ('same', issues #98/#186) on the subject-level Omega \
                 block is not yet supported together with a group-level random-effect block"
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
        // Issue #81 axis 3 phase 10: no guard needed any more, mirroring `GroupMetricField::new`'s
        // identical phase 9e change — `group_occasion_expected_information_blocks_cached` resolves
        // a Subject/Occasion/Period/Group-level residual-effect binding correctly (phase 10); the
        // conditional-mode fixed-effect fallback stays protected by `group_occasion_fixed_
        // information_at_conditional_modes`'s own explicit phase 10 guard.
        Ok(Self {
            model,
            population,
            policy,
            kind,
            finite_difference_step,
            logdet_step,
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
        let at_zero = group_occasion_expected_information_blocks_cached(
            self.model,
            self.population,
            self.policy,
            self.finite_difference_step,
        )?
        .fixed;
        let resolved = crate::fixed_effect_metric_is_degenerate(
            &at_zero,
            &crate::chart_units::fixed_chart_units(self.model),
        );
        Ok(*self.conditional_fixed_block.get_or_init(|| resolved))
    }

    /// `[fixed_log; omega_log_cholesky; pi_log_cholesky; rho_log_cholesky?;
    /// sigma_group_log_cholesky; residual_log]` (this module's doc) — already exactly
    /// `crate::read_coordinates`'s general flattening for a group+occasion(+period) plan.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        Ok(crate::read_coordinates(self.model)?.to_vec())
    }

    /// In the same `[fixed; omega; pi; rho; sigma_group; residual]` order as `coordinates()`/
    /// `natural_parameter_descriptors()`.
    pub fn parameter_names(&self) -> Vec<String> {
        let occasion = self
            .model
            .occasion_block
            .as_ref()
            .expect("occasion block validated in GroupOccasionMetricField::new");
        let group = &self.model.group_chain[0];
        let mut names: Vec<String> = self
            .model
            .fixed_parameter_ids
            .iter()
            .map(|id| id.0.clone())
            .collect();
        for i in 0..self.model.eta_dimension() {
            for j in 0..=i {
                names.push(if i == j {
                    format!("omega_variance[{}]", self.model.eta_ids[i].0)
                } else {
                    format!(
                        "omega_covariance[{},{}]",
                        self.model.eta_ids[i].0, self.model.eta_ids[j].0
                    )
                });
            }
        }
        for i in 0..occasion.kappa_ids.len() {
            for j in 0..=i {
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
        if let Some(period) = &self.model.period_block {
            for i in 0..period.kappa_ids.len() {
                for j in 0..=i {
                    names.push(if i == j {
                        format!("rho_variance[{}]", period.kappa_ids[i].0)
                    } else {
                        format!(
                            "rho_covariance[{},{}]",
                            period.kappa_ids[i].0, period.kappa_ids[j].0
                        )
                    });
                }
            }
        }
        for i in 0..group.group_effect_ids.len() {
            for j in 0..=i {
                names.push(if i == j {
                    format!("sigma_group_variance[{}]", group.group_effect_ids[i].0)
                } else {
                    format!(
                        "sigma_group_covariance[{},{}]",
                        group.group_effect_ids[i].0, group.group_effect_ids[j].0
                    )
                });
            }
        }
        names.extend(
            self.model
                .residual_parameter_ids()
                .iter()
                .map(|id| id.0.clone()),
        );
        names
    }

    pub fn provenance(&self) -> Result<GroupOccasionMetricProvenance> {
        if self.model.uses_monte_carlo_information() {
            return Ok(GroupOccasionMetricProvenance {
                kind: self.kind,
                objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                            group+occasion joint-Laplace fit"
                    .into(),
                expectation: format!(
                    "Monte Carlo score outer product of the group+occasion closure over {} \
                     simulated population replicates (fixed keyed seed): E[score score^T] \
                     estimated group by group (not subject by subject); the likelihood has no \
                     usable per-record Fisher weight (a latent chain, or a family with no closed \
                     form)",
                    crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES
                ),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega/Pi/Rho/\
                        Sigma_group log-Cholesky"
                    .into(),
                random_effect_treatment: "marginalized by the group+occasion closure at each \
                                          simulated group's own joint [kappa_g; latent_1..\
                                          latent_m] conditional mode"
                    .into(),
                block_treatment: "dense over every coordinate (cross-information included); a \
                                   noisy estimate, not an exact information"
                    .into(),
                ridge: self.ridge,
            });
        }
        Ok(GroupOccasionMetricProvenance {
            kind: self.kind,
            objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                        group+occasion joint-Laplace fit"
                .into(),
            expectation: if self.fixed_block_is_conditional()? {
                "blockwise information: fixed effects by conditional Gauss-Newton at each \
                 group's own joint [kappa_g; latent_1..latent_m] conditional mode, because the \
                 latent=0 expected fixed block is numerically rank-deficient at the base point \
                 (mirroring issues #190/#191); Omega/Pi/Rho at each group's own joint \
                 conditional mode, block-diagonal by member; Sigma_group at each group's own \
                 joint conditional mode, dense across every member pair; residual at each \
                 group's own joint conditional mode"
                    .into()
            } else {
                "blockwise expected information: fixed effects at latent=0 (every eta/\
                 kappa_occasion/kappa_period/kappa_group at 0); Omega/Pi/Rho at each group's own \
                 joint conditional mode, block-diagonal by member; Sigma_group at each group's \
                 own joint conditional mode, dense across every member pair; residual at each \
                 group's own joint conditional mode"
                    .into()
            },
            chart: "declared fixed-effect domain charts; residual log-positive; Omega/Pi/Rho/\
                    Sigma_group log-Cholesky"
                .into(),
            random_effect_treatment: "heterogeneous by declared block provider; no claim of a \
                                      single exact marginal Fisher metric; Sigma_group is a \
                                      single hub shared by the whole group, Pi/Rho are private \
                                      to each member (mantra_information::group_occasion_\
                                      information's module doc)"
                .into(),
            block_treatment: "block diagonal between fixed and {omega, pi, rho, sigma_group, \
                               residual}; dense (every pairwise cross term among omega, pi, rho, \
                               sigma_group, and residual included) among those five"
                .into(),
            ridge: self.ridge,
        })
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        let base = crate::read_coordinates(self.model)?;
        let expected = base.to_vec().len();
        if coordinates.len() != expected {
            return Err(MantraError::Validation(format!(
                "group+occasion metric coordinate dimension mismatch: expected {expected}, got \
                 {}",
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
                ChartBlock::Rho,
                ChartBlock::GroupSigma { tier: 0 },
                ChartBlock::Residual,
            ],
        )?;
        if candidate.uses_monte_carlo_information() {
            return Ok((
                self.monte_carlo_group_occasion_metric_values(&candidate)?,
                units,
            ));
        }
        let mut blocks = group_occasion_expected_information_blocks_cached(
            &candidate,
            self.population,
            self.policy,
            self.finite_difference_step,
        )?;
        if self.fixed_block_is_conditional()? {
            blocks.fixed = group_occasion_fixed_information_at_conditional_modes(
                &candidate,
                self.population,
                self.policy,
                None,
            )?;
        }
        Ok((assemble_group_occasion_metric_dense(&blocks), units))
    }

    /// The dense Monte Carlo score information reordered from
    /// `group_occasion_theta_coordinates`'s own layout (`[fixed; residual; omega; pi; rho?;
    /// sigma_group]`) into this field's `[fixed; omega; pi; rho?; sigma_group; residual]` order —
    /// the same reorder `GroupMetricField::monte_carlo_group_metric_values` already applies for the
    /// group-only sibling.
    fn monte_carlo_group_occasion_metric_values(
        &self,
        candidate: &ExecutableModelPlan,
    ) -> Result<Vec<Vec<f64>>> {
        let information = mantra_information::monte_carlo_group_occasion_score_information(
            candidate,
            self.population,
            self.policy,
            crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES,
            crate::MONTE_CARLO_METRIC_SEED,
        )?;
        crate::metric_blocks::record_monte_carlo_blocks(&information);
        let p = candidate.fixed_parameter_ids.len();
        let r = candidate.residual_parameter_ids().len();
        let dimension = information.values.len();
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

    /// Mirrors `GroupMetricField::laplace_nll_at`'s own doc comment: there is no lighter
    /// group+occasion population objective evaluator yet, so this calls the full
    /// `population_group_occasion_laplace_nll_closure` and discards the gradient/Hessian.
    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        Ok(self.laplace_evaluation_at(coordinates)?.objective)
    }

    /// The objective at `coordinates` and what it says of each group's block: its mode search
    /// alone, which is all of the closure that enters the value (issue #283).
    pub fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        let candidate = self.apply_coordinates(coordinates)?;
        let closure = mantra_information::population_group_occasion_laplace_nll_closure(
            &candidate,
            self.population,
            self.policy,
            self.logdet_step,
            None,
        )?;
        Ok(mantra_information::ObjectiveEvaluation {
            objective: closure.objective,
            blocks: closure.objective_block_evaluations(),
        })
    }

    /// What one of this field's Laplace blocks is.
    pub fn block_kind(&self) -> mantra_information::BlockKind {
        mantra_information::BlockKind::GroupWithOccasions
    }

    pub fn natural_parameter_descriptors(
        &self,
    ) -> Result<Vec<GroupOccasionNaturalParameterDescriptor>> {
        let occasion = self
            .model
            .occasion_block
            .as_ref()
            .expect("occasion block validated in GroupOccasionMetricField::new");
        let group = &self.model.group_chain[0];
        let mut descriptors = Vec::new();
        for id in &self.model.fixed_parameter_ids {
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
                        GroupOccasionNaturalParameterKind::FixedReal,
                        "identity_euclidean".into(),
                        None,
                        None,
                        false,
                    ),
                    ParameterDomain::Positive => (
                        GroupOccasionNaturalParameterKind::FixedPositive,
                        "log_positive".into(),
                        Some(0.0),
                        None,
                        true,
                    ),
                    ParameterDomain::Bounded { lower, upper } => (
                        GroupOccasionNaturalParameterKind::FixedBounded,
                        "scaled_logit_bounded".into(),
                        Some(lower),
                        Some(upper),
                        false,
                    ),
                    ParameterDomain::GreaterThan { lower } => (
                        GroupOccasionNaturalParameterKind::FixedGreaterThan,
                        "shifted_log_greater_than".into(),
                        Some(lower),
                        None,
                        false,
                    ),
                    // Mirror of `GreaterThan`: not a ratio scale, so a percent RSE is not meaningful.
                    ParameterDomain::LessThan { upper } => (
                        GroupOccasionNaturalParameterKind::FixedLessThan,
                        "reflected_log_less_than".into(),
                        None,
                        Some(upper),
                        false,
                    ),
                    ParameterDomain::Nonnegative => (
                        GroupOccasionNaturalParameterKind::FixedNonnegative,
                        "square_nonnegative".into(),
                        Some(0.0),
                        None,
                        false,
                    ),
                };
            descriptors.push(GroupOccasionNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful,
                derivation: None,
            });
        }
        for i in 0..self.model.eta_dimension() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("omega_variance[{}]", self.model.eta_ids[i].0),
                        GroupOccasionNaturalParameterKind::OmegaVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "omega_covariance[{},{}]",
                            self.model.eta_ids[i].0, self.model.eta_ids[j].0
                        ),
                        GroupOccasionNaturalParameterKind::OmegaCovariance,
                        false,
                    )
                };
                descriptors.push(GroupOccasionNaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter: format!("omega_log_cholesky_{i}_{j}"),
                    kind,
                    chart: "row_major_log_cholesky_to_omega_lower_triangle".into(),
                    lower_bound: (i == j).then_some(0.0),
                    upper_bound: None,
                    percent_rse_meaningful: meaningful,
                    derivation: None,
                });
            }
        }
        for i in 0..occasion.kappa_ids.len() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("pi_variance[{}]", occasion.kappa_ids[i].0),
                        GroupOccasionNaturalParameterKind::PiVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "pi_covariance[{},{}]",
                            occasion.kappa_ids[i].0, occasion.kappa_ids[j].0
                        ),
                        GroupOccasionNaturalParameterKind::PiCovariance,
                        false,
                    )
                };
                descriptors.push(GroupOccasionNaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter: format!("pi_log_cholesky_{i}_{j}"),
                    kind,
                    chart: "row_major_log_cholesky_to_pi_lower_triangle".into(),
                    lower_bound: (i == j).then_some(0.0),
                    upper_bound: None,
                    percent_rse_meaningful: meaningful,
                    derivation: None,
                });
            }
        }
        if let Some(period) = &self.model.period_block {
            for i in 0..period.kappa_ids.len() {
                for j in 0..=i {
                    let (parameter, kind, meaningful) = if i == j {
                        (
                            format!("rho_variance[{}]", period.kappa_ids[i].0),
                            GroupOccasionNaturalParameterKind::RhoVariance,
                            true,
                        )
                    } else {
                        (
                            format!(
                                "rho_covariance[{},{}]",
                                period.kappa_ids[i].0, period.kappa_ids[j].0
                            ),
                            GroupOccasionNaturalParameterKind::RhoCovariance,
                            false,
                        )
                    };
                    descriptors.push(GroupOccasionNaturalParameterDescriptor {
                        parameter,
                        coordinate_parameter: format!("rho_log_cholesky_{i}_{j}"),
                        kind,
                        chart: "row_major_log_cholesky_to_rho_lower_triangle".into(),
                        lower_bound: (i == j).then_some(0.0),
                        upper_bound: None,
                        percent_rse_meaningful: meaningful,
                        derivation: None,
                    });
                }
            }
        }
        for i in 0..group.group_effect_ids.len() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("sigma_group_variance[{}]", group.group_effect_ids[i].0),
                        GroupOccasionNaturalParameterKind::SigmaGroupVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "sigma_group_covariance[{},{}]",
                            group.group_effect_ids[i].0, group.group_effect_ids[j].0
                        ),
                        GroupOccasionNaturalParameterKind::SigmaGroupCovariance,
                        false,
                    )
                };
                descriptors.push(GroupOccasionNaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter: format!("sigma_group_log_cholesky_{i}_{j}"),
                    kind,
                    chart: "row_major_log_cholesky_to_sigma_group_lower_triangle".into(),
                    lower_bound: (i == j).then_some(0.0),
                    upper_bound: None,
                    percent_rse_meaningful: meaningful,
                    derivation: None,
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
                ParameterDomain::GreaterThan { lower } => {
                    ("shifted_log_greater_than".into(), Some(lower), None)
                }
                ParameterDomain::LessThan { upper } => {
                    ("reflected_log_less_than".into(), None, Some(upper))
                }
            };
            descriptors.push(GroupOccasionNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind: GroupOccasionNaturalParameterKind::ResidualScale,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful: matches!(
                    parameter.domain,
                    ParameterDomain::Positive | ParameterDomain::Nonnegative
                ),
                derivation: None,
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
                FixedDomainKind::Real => GroupOccasionNaturalParameterKind::FixedReal,
                FixedDomainKind::Positive => GroupOccasionNaturalParameterKind::FixedPositive,
                FixedDomainKind::Bounded => GroupOccasionNaturalParameterKind::FixedBounded,
                FixedDomainKind::GreaterThan => GroupOccasionNaturalParameterKind::FixedGreaterThan,
                FixedDomainKind::LessThan => GroupOccasionNaturalParameterKind::FixedLessThan,
                FixedDomainKind::Nonnegative => GroupOccasionNaturalParameterKind::FixedNonnegative,
            };
            descriptors.push(GroupOccasionNaturalParameterDescriptor {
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

    pub fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        let candidate = self.apply_coordinates(coordinates)?;
        let p = candidate.fixed_parameter_ids.len();
        let o = candidate.omega_coordinate_dimension();
        let k_dim = candidate.kappa_dimension();
        let k = k_dim * (k_dim + 1) / 2;
        let u_dim = candidate.period_dimension();
        let u = u_dim * (u_dim + 1) / 2;
        let t_dim = candidate.group_dimension();
        let t = t_dim * (t_dim + 1) / 2;
        let mut natural_values = Vec::with_capacity(coordinates.len());
        let mut jacobian = vec![vec![0.0; coordinates.len()]; coordinates.len()];

        for (index, id) in candidate.fixed_parameter_ids.iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled fixed parameter");
            natural_values.push(parameter.value);
            jacobian[index][index] = parameter.domain.coordinate_derivatives(parameter.value).0;
        }

        let omega = candidate.omega_chart_point()?;
        let (omega_values, omega_jacobian) =
            omega.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(omega_values);
        for (i, row) in omega_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + i][p + j] = *value;
            }
        }

        candidate
            .occasion_block
            .as_ref()
            .expect("occasion block validated in GroupOccasionMetricField::new");
        let pi = candidate.pi_chart_point()?;
        let (pi_values, pi_jacobian) = pi.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(pi_values);
        for (i, row) in pi_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + o + i][p + o + j] = *value;
            }
        }

        if candidate.period_block.is_some() {
            let rho = candidate.rho_chart_point()?;
            let (rho_values, rho_jacobian) =
                rho.natural_lower_triangle_and_coordinate_jacobian()?;
            natural_values.extend(rho_values);
            for (i, row) in rho_jacobian.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    jacobian[p + o + k + i][p + o + k + j] = *value;
                }
            }
        }

        let sigma_group = candidate.sigma_group_chart_point(0)?;
        let (sigma_group_values, sigma_group_jacobian) =
            sigma_group.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(sigma_group_values);
        for (i, row) in sigma_group_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + o + k + u + i][p + o + k + u + j] = *value;
            }
        }

        for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled residual parameter");
            let index = p + o + k + u + t + offset;
            natural_values.push(parameter.value);
            jacobian[index][index] = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                _ => parameter.domain.coordinate_derivatives(parameter.value).0,
            };
        }

        let determinant = determinant(&jacobian);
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
}

/// The expected-information metric a group- and occasion-level fit steps in (issue #314), before
/// any ridge or prior, in the fit's `[fixed; omega; pi; rho; sigma_group; residual]` order: this
/// field's dense assembly, with the fixed-effect block under `config.fixed_effect_metric` and its
/// conditional modes seeded from the fit's accepted ones. A plan with no per-record Fisher weight
/// takes the field's Monte Carlo score information.
pub(crate) fn group_occasion_fit_metric_values(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &crate::FitConfig,
    cache: Option<&mantra_engine::group_occasion_execution::GroupOccasionModeCache>,
) -> Result<Vec<Vec<f64>>> {
    if model.uses_monte_carlo_information() {
        if !config.fixed_effect_metric.is_default() {
            return Err(MantraError::Validation(format!(
                "fixed_effect_metric = {:?} does not apply to a plan whose likelihood has no \
                 usable per-record Fisher weight: its metric is the Monte Carlo score outer \
                 product",
                config.fixed_effect_metric
            )));
        }
        let field = GroupOccasionMetricField::new(
            model,
            population,
            policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            config.finite_difference_step,
            crate::any_fit::DEFAULT_LOGDET_STEP,
            0.0,
        )?;
        return Ok(field.unregularized_metric_at(&field.coordinates()?)?.0);
    }
    let mut blocks = group_occasion_expected_information_blocks_cached(
        model,
        population,
        policy,
        config.finite_difference_step,
    )?;
    if crate::metric_blocks::fixed_block_is_conditional(
        config.fixed_effect_metric,
        &blocks.fixed,
        model,
    ) {
        blocks.fixed = group_occasion_fixed_information_at_conditional_modes(
            model, population, policy, cache,
        )?;
    }
    let (p, o, k, u, t) = (
        blocks.fixed.len(),
        blocks.omega.len(),
        blocks.pi.len(),
        blocks.rho.len(),
        blocks.sigma_group.len(),
    );
    let mut values = assemble_group_occasion_metric_dense(&blocks);
    // A variance the expected information does not inform takes the information its effects
    // would carry if observed (issue #278), as in the occasion fitter's metric.
    let units = chart_units_in(
        model,
        &[
            ChartBlock::Fixed,
            ChartBlock::Omega,
            ChartBlock::Pi,
            ChartBlock::Rho,
            ChartBlock::GroupSigma { tier: 0 },
            ChartBlock::Residual,
        ],
    )?;
    use crate::metric_blocks::{lift_uninformed_in_block, occasion_and_period_counts};
    lift_uninformed_in_block(&mut values, p..p + o, &units, || {
        crate::random_effect_information_diagonal(model, population.subjects.len())
    })?;
    lift_uninformed_in_block(&mut values, p + o..p + o + k, &units, || {
        Ok(crate::covariance_random_effect_information(
            model.free_pi_lower()?,
            occasion_and_period_counts(model, population)?.0,
        ))
    })?;
    lift_uninformed_in_block(&mut values, p + o + k..p + o + k + u, &units, || {
        Ok(crate::covariance_random_effect_information(
            model.free_rho_lower()?,
            occasion_and_period_counts(model, population)?.1,
        ))
    })?;
    let sigma = p + o + k + u;
    lift_uninformed_in_block(&mut values, sigma..sigma + t, &units, || {
        Ok(crate::covariance_random_effect_information(
            &crate::metric_blocks::group_tier_lower(model, 0)?,
            crate::metric_blocks::group_tier_counts(model, population)?[0],
        ))
    })?;
    Ok(values)
}

/// Places `blocks.{fixed,omega,pi,rho,sigma_group,residual}` on the diagonal in that order, plus
/// writes every pairwise cross block (and its transpose) among `{omega, pi, rho, sigma_group,
/// residual}` into the off-diagonal cells that would otherwise be left at zero — `fixed` stays
/// block-diagonal against every other block, matching every prior axis's `ExpectedBlockProduct`
/// metric's own precedent (`group_occasion_expected_information_blocks_cached` never computes a
/// fixed-cross term).
fn assemble_group_occasion_metric_dense(
    blocks: &GroupOccasionExpectedInformationBlocks,
) -> Vec<Vec<f64>> {
    let p = blocks.fixed.len();
    let o = blocks.omega.len();
    let k = blocks.pi.len();
    let u = blocks.rho.len();
    let t = blocks.sigma_group.len();
    let r = blocks.residual.len();
    let d = p + o + k + u + t + r;
    let mut values = vec![vec![0.0; d]; d];
    let omega_start = p;
    let pi_start = omega_start + o;
    let rho_start = pi_start + k;
    let sigma_group_start = rho_start + u;
    let residual_start = sigma_group_start + t;

    for i in 0..p {
        for j in 0..p {
            values[i][j] = blocks.fixed[i][j];
        }
    }
    for i in 0..o {
        for j in 0..o {
            values[omega_start + i][omega_start + j] = blocks.omega[i][j];
        }
    }
    for i in 0..k {
        for j in 0..k {
            values[pi_start + i][pi_start + j] = blocks.pi[i][j];
        }
    }
    for i in 0..u {
        for j in 0..u {
            values[rho_start + i][rho_start + j] = blocks.rho[i][j];
        }
    }
    for i in 0..t {
        for j in 0..t {
            values[sigma_group_start + i][sigma_group_start + j] = blocks.sigma_group[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            values[residual_start + i][residual_start + j] = blocks.residual[i][j];
        }
    }

    let mut set_cross =
        |row_start: usize, rows: usize, col_start: usize, cols: usize, block: &[Vec<f64>]| {
            for i in 0..rows {
                for j in 0..cols {
                    let value = block[i][j];
                    values[row_start + i][col_start + j] = value;
                    values[col_start + j][row_start + i] = value;
                }
            }
        };
    set_cross(omega_start, o, pi_start, k, &blocks.omega_pi_cross);
    set_cross(omega_start, o, rho_start, u, &blocks.omega_rho_cross);
    set_cross(
        omega_start,
        o,
        sigma_group_start,
        t,
        &blocks.omega_sigma_group_cross,
    );
    set_cross(
        omega_start,
        o,
        residual_start,
        r,
        &blocks.omega_residual_cross,
    );
    set_cross(pi_start, k, rho_start, u, &blocks.pi_rho_cross);
    set_cross(
        pi_start,
        k,
        sigma_group_start,
        t,
        &blocks.pi_sigma_group_cross,
    );
    set_cross(pi_start, k, residual_start, r, &blocks.pi_residual_cross);
    set_cross(
        rho_start,
        u,
        sigma_group_start,
        t,
        &blocks.rho_sigma_group_cross,
    );
    set_cross(rho_start, u, residual_start, r, &blocks.rho_residual_cross);
    set_cross(
        sigma_group_start,
        t,
        residual_start,
        r,
        &blocks.sigma_group_residual_cross,
    );

    values
}

crate::uncertainty_pipeline::impl_descriptor_view!(GroupOccasionNaturalParameterDescriptor);
crate::uncertainty_pipeline::impl_metric_field_adapter!(
    GroupOccasionMetricField<'_>,
    GroupOccasionNaturalParameterDescriptor
);

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration, SeriesValue, SubjectEvents,
    };
    use mantra_model::load_model_package;
    use mantra_types::SubjectId;
    use serde_json::json;

    fn group_occasion_plan() -> ExecutableModelPlan {
        let package = json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "group-occasion-metric-field-test",
                "parameters": [
                    {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                    {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                    {"id": "SIGMA_ADD", "value": 0.2, "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"}
                ],
                "random_effects": [
                    {"id": "IIV", "effects": ["ETA_CL"], "covariance": [[0.09]]},
                    {"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                               "before_first_boundary": "own_occasion"}}},
                    {"id": "IOG", "effects": ["KAPPA_SITE"], "covariance": [[0.04]],
                     "level": {"group": {"covariate": "SITE"}}}
                ],
                "individual_parameters": [
                    {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                        {"op": "fixed", "id": "CL"},
                        {"op": "exp", "arg": {"op": "add", "args": [
                            {"op": "add", "args": [
                                {"op": "random_effect", "id": "ETA_CL"},
                                {"op": "random_effect", "id": "KAPPA_CL"}]},
                            {"op": "random_effect", "id": "KAPPA_SITE"}]}}]}},
                    {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}}
                ],
                "components": [
                    {"kind": "one_compartment_linear", "id": "PK", "administration": "iv_bolus",
                     "clearance": "CL_i", "volume": "V_i"}
                ],
                "endpoints": [
                    {"id": "DV", "component": "PK", "prediction": "central_concentration",
                     "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}
                ]
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        });
        load_model_package(&serde_json::to_vec(&package).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    }

    fn subject(id: &str, site: &str, dv: [f64; 4]) -> SubjectEvents {
        let covariate = EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-1),
            source_row: 0,
            event: EventKind::CovariateValue {
                covariate: "SITE".into(),
                value: Some(SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let dose_at = |time: f64, row: usize| EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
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
        let observation_at = |time: f64, row: usize, value: f64| EventRecord {
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        SubjectEvents {
            subject: SubjectId(id.into()),
            events: vec![
                covariate,
                dose_at(0.0, 1),
                observation_at(1.0, 2, dv[0]),
                observation_at(4.0, 3, dv[1]),
                dose_at(12.0, 4),
                observation_at(13.0, 5, dv[2]),
                observation_at(16.0, 6, dv[3]),
            ],
        }
    }

    fn fixture() -> SegmentedPopulation {
        let mut subjects = Vec::new();
        let mut levels = Vec::new();
        for g in 0..4 {
            let site = format!("S{g}");
            levels.push(site.clone());
            for s in 0..2 {
                let jitter = 0.05 * (g as f64) + 0.02 * (s as f64);
                subjects.push(subject(
                    &format!("g{g}s{s}"),
                    &site,
                    [2.4 + jitter, 0.9 + jitter, 2.2 + jitter, 0.8 + jitter],
                ));
            }
        }
        let total_records = subjects.iter().map(|s| s.events.len()).sum();
        SegmentedPopulation {
            subjects,
            total_records,
            declarations: EventDeclarations {
                covariates: vec![CovariateDeclaration {
                    id: "SITE".into(),
                    value: DeclaredValueType::Categorical { levels },
                    missingness: MissingnessDeclaration::Forbidden,
                }],
                ..EventDeclarations::default()
            },
        }
    }

    fn policy() -> RuntimePolicy {
        RuntimePolicy {
            eta_tolerance: 1e-10,
            eta_max_iterations: 200,
            ..RuntimePolicy::default()
        }
    }

    /// Issue #81 axis 3 phase 10: a Subject-level residual-effect binding is now supported end to
    /// end (phase 5 only proved it was rejected rather than silently unapplied; phase 10 built the
    /// real support).
    #[test]
    fn new_supports_a_subject_level_residual_effect_binding() {
        let model = group_occasion_plan();
        let mut value = serde_json::to_value(&model.model).unwrap();
        value["residual_effects"] = json!([
            {"id": "ROG_SIGMA_ADD", "scale": "SIGMA_ADD", "effect": "ETA_CL"}
        ]);
        let synthetic_model: mantra_model::ScientificModel = serde_json::from_value(value).unwrap();
        let bound_model = synthetic_model.compile().unwrap();
        let population = fixture();
        let policy = policy();
        let field = GroupOccasionMetricField::new(
            &bound_model,
            &population,
            &policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .expect("a Subject-level residual-effect binding should be supported (issue #81 phase 10)");
        let coordinates = field.coordinates().unwrap();
        let metric = field.metric_at(&coordinates).unwrap();
        for row in metric.values() {
            for value in row {
                assert!(value.is_finite());
            }
        }
    }

    /// The metric is symmetric, finite, and well-conditioned (a positive-definite `MetricTensor`
    /// is returned at all) at the model's own base point — the group+occasion smoke test C-x's
    /// own plan calls for before layering uncertainty estimation on top in C-xi.
    #[test]
    fn metric_at_base_point_is_symmetric_and_positive_definite() {
        let model = group_occasion_plan();
        let population = fixture();
        let policy = policy();
        let field = GroupOccasionMetricField::new(
            &model,
            &population,
            &policy,
            GroupOccasionExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap();
        let coordinates = field.coordinates().unwrap();
        let names = field.parameter_names();
        assert_eq!(names.len(), coordinates.len());
        let metric = field.metric_at(&coordinates).unwrap();
        let values = metric.values();
        let d = values.len();
        assert_eq!(d, coordinates.len());
        for i in 0..d {
            for j in 0..d {
                assert!(
                    (values[i][j] - values[j][i]).abs() < 1e-8,
                    "metric should be symmetric: [{i}][{j}]={} vs [{j}][{i}]={}",
                    values[i][j],
                    values[j][i]
                );
                assert!(values[i][j].is_finite());
            }
        }
        // `MetricTensor::new` itself already asserts positive definiteness (Cholesky-backed) —
        // reaching this point without an error is the check.
    }
}
