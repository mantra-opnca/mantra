//! Multi-tier group-hub (issue #81 axis 1 item D1) metric-field primitives, the sibling of
//! `geometric_uncertainty_group.rs` for a `group_chain` forming a single tree of any
//! depth/branching, built on `mantra_information::group_chain_expected_information_blocks_cached`.
//!
//! **Chart.** `[fixed_log; omega_log_cholesky; sigma_tier_0_log_cholesky; ...;
//! sigma_tier_{k-1}_log_cholesky; residual_log]` — matches
//! `group_chain_expected_information_blocks_cached`'s own `variance_component_information` layout
//! (`[omega; sigma_tiers; residual]`) with `fixed` prepended, so no separate chart-reordering
//! function is needed the way `group_fit.rs`'s `chart_to_theta` is for the closure's own
//! `[fixed; residual; omega; sigma_tiers]` order — this module simply never uses that order.
//!
//! **Items A/B and `ConnectionAware`, ported from the single-tier module.** Mirroring
//! `GroupMetricField` exactly: the fixed-effect block switches to conditional Gauss-Newton at each
//! unit's own joint mode (`mantra_information::group_chain_fixed_information_at_conditional_modes`)
//! whenever the `latent = 0` block is rank-deficient (item B); a likelihood with no usable
//! per-record Fisher weight is scored via `mantra_information::monte_carlo_group_chain_score_information`
//! instead (item A); and `metric_jet`/`connection` support a Riemannian-connection-corrected
//! (`ConnectionAware`) uncertainty draw, built purely by finite-differencing `metric_at` the same
//! way every other metric field in this crate does — no analytic curvature/third-derivative code
//! needed.
//!
//! **Carries item D1/RQ6's own decision-gate caveat** (`validation/nested_random_effects/
//! README.md`): a chain deeper than one tier has no bias-free guarantee.

#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_chain_execution::group_chain_joint_mode_search;
use mantra_engine::group_membership::{group_chain_units, resolve_group_membership};
use mantra_information::{
    group_chain_expected_information_blocks_cached, GroupChainExpectedInformationBlocks,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::MetricTensor;
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::chart_units::{chart_units_in, ChartBlock};
use crate::geometric_uncertainty::{
    apply_relative_ridge, determinant, OmegaCellClassifier, ParameterDerivation, ParameterPoint,
};
use crate::{CoordinateLayout, ParameterBlockKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupChainExperimentalMetricKind {
    /// A blockwise expected-information assembly reusing
    /// `mantra_information::group_chain_expected_information_blocks_cached`, dense
    /// (cross-information included) among Omega, every `Sigma_tier`, and residual.
    ExpectedBlockProductWithVarianceComponentCrossTerms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupChainNaturalParameterKind {
    FixedReal,
    FixedPositive,
    FixedBounded,
    FixedGreaterThan,
    FixedLessThan,
    FixedNonnegative,
    ResidualScale,
    OmegaVariance,
    OmegaCovariance,
    SigmaTierVariance,
    SigmaTierCovariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupChainNaturalParameterDescriptor {
    pub parameter: String,
    pub coordinate_parameter: String,
    pub kind: GroupChainNaturalParameterKind,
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
pub struct GroupChainMetricProvenance {
    pub kind: GroupChainExperimentalMetricKind,
    pub objective: String,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub block_treatment: String,
    pub ridge: f64,
}

pub struct GroupChainMetricField<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: GroupChainExperimentalMetricKind,
    finite_difference_step: f64,
    /// No longer read by this struct: `laplace_nll_at` switched to a lighter mode-search-sum
    /// evaluator that needs no logdet *gradient* (issue #81 axis 1, profiled cost finding —
    /// mirrors `GroupMetricField`'s own identical change one tier deeper). Kept because it still
    /// threads through the public, schema-exposed
    /// `GroupChainParameterUncertaintyRequest.logdet_finite_difference_step` — removing it here
    /// would cascade into an unrelated, larger public-API/schema change.
    #[allow(dead_code)]
    logdet_step: f64,
    ridge: f64,
    /// Whether the fixed-effect block is conditional Gauss-Newton at each unit's own joint mode
    /// rather than the `latent = 0` expected block (issue #81 axis 1 item B, mirroring
    /// `GroupMetricField`'s field of the same name), resolved once at the field's base point on
    /// first use and held for every `metric_at` call.
    conditional_fixed_block: std::sync::OnceLock<bool>,
}

impl<'a> GroupChainMetricField<'a> {
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        kind: GroupChainExperimentalMetricKind,
        finite_difference_step: f64,
        logdet_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        // A held parameter or group is no coordinate of the metric (issue #325): the chart, the
        // information blocks and the closures are over the free coordinates, and the natural rows
        // tag what is held. Residual relations stay refused.
        model.reject_residual_relations("GroupChainMetricField::new")?;
        if model.group_chain.is_empty() {
            return Err(MantraError::Validation(
                "GroupChainMetricField needs a group-level random-effect block; use \
                 PopulationMetricField for an eta-only model"
                    .into(),
            ));
        }
        mantra_engine::group_membership::require_connected_group_tree(
            model,
            "GroupChainMetricField",
        )?;
        if model.occasion_block.is_some() || model.period_block.is_some() {
            return Err(MantraError::Unsupported(
                "GroupChainMetricField does not support a group-level random-effect block \
                 combined with an occasion/period block"
                    .into(),
            ));
        }
        if !model.omega_replicas.is_empty() {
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
        // Issue #81 axis 3 phase 9e: no guard needed any more, mirroring `GroupMetricField::new`'s
        // identical phase 9e change — `group_chain_expected_information_blocks_cached` resolves a
        // Subject- or Group-level residual-effect binding correctly (phase 9c); the conditional-
        // mode fixed-effect fallback stays protected by `group_chain_fixed_information_at_
        // conditional_modes`'s own explicit guard.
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

    /// Whether the fixed-effect block is conditional Gauss-Newton (see the field's doc comment),
    /// mirroring `GroupMetricField::fixed_block_is_conditional` verbatim.
    pub fn fixed_block_is_conditional(&self) -> Result<bool> {
        if let Some(resolved) = self.conditional_fixed_block.get() {
            return Ok(*resolved);
        }
        if self.model.uses_monte_carlo_information() {
            // The Monte Carlo metric is one dense estimate with no separate fixed block to switch.
            return Ok(false);
        }
        let at_zero = group_chain_expected_information_blocks_cached(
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

    /// `[fixed_log; omega_log_cholesky; sigma_tier_0_log_cholesky; ...; residual_log]` (this
    /// module's own doc) — deliberately not `crate::read_coordinates`'s general flattening, which
    /// has no per-tier-count-generic `sigma_group` slot.
    /// The chart units of [`Self::coordinates`] at `plan`: `[fixed; omega; one block per tier;
    /// residual]` (issue #278).
    fn chart_units(
        &self,
        plan: &ExecutableModelPlan,
    ) -> Result<Vec<crate::chart_units::ChartUnit>> {
        let mut blocks = vec![ChartBlock::Fixed, ChartBlock::Omega];
        blocks.extend((0..plan.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
        blocks.push(ChartBlock::Residual);
        chart_units_in(plan, &blocks)
    }

    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let mut coordinates = self.model.fixed_log_coordinates();
        if self.model.omega_free_dimension() > 0 {
            coordinates.extend(self.model.free_omega_chart_point()?.coordinates()?);
        }
        for tier_index in 0..self.model.group_chain.len() {
            coordinates.extend(
                self.model
                    .sigma_group_chart_point(tier_index)?
                    .coordinates()?,
            );
        }
        coordinates.extend(self.model.free_residual_log_coordinates());
        Ok(coordinates)
    }

    /// The block layout of [`Self::coordinates`]: one covariance block per tier of the chain,
    /// residual last. Theta order is `group_chain_theta_coordinates`'s, residual second.
    fn layout(&self) -> Result<CoordinateLayout> {
        group_chain_layout(self.model)
    }

    pub fn parameter_names(&self) -> Vec<String> {
        let mut names = crate::geometric_uncertainty::free_fixed_and_omega_names(self.model);
        for tier in &self.model.group_chain {
            for i in 0..tier.group_effect_ids.len() {
                for j in 0..=i {
                    names.push(if i == j {
                        format!("sigma_tier_variance[{}]", tier.group_effect_ids[i].0)
                    } else {
                        format!(
                            "sigma_tier_covariance[{},{}]",
                            tier.group_effect_ids[i].0, tier.group_effect_ids[j].0
                        )
                    });
                }
            }
        }
        names.extend(crate::geometric_uncertainty::free_residual_names(
            self.model,
        ));
        names
    }

    pub fn provenance(&self) -> Result<GroupChainMetricProvenance> {
        if self.model.uses_monte_carlo_information() {
            return Ok(GroupChainMetricProvenance {
                kind: self.kind,
                objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                            group-chain joint-Laplace fit"
                    .into(),
                expectation: format!(
                    "Monte Carlo score outer product of the group-chain closure over {} simulated \
                     population replicates (fixed keyed seed): E[score score^T] estimated \
                     top-level unit by top-level unit (not subject by subject); the likelihood \
                     has no usable per-record Fisher weight (a latent chain, or a family with no \
                     closed form)",
                    crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES
                ),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega \
                        log-Cholesky; one Sigma_tier log-Cholesky block per declared tier"
                    .into(),
                random_effect_treatment: "marginalized by the group-chain Laplace closure at each \
                                          simulated unit's own joint conditional mode"
                    .into(),
                block_treatment: "dense over every coordinate (cross-information included); a \
                                   noisy estimate, not an exact information"
                    .into(),
                ridge: self.ridge,
            });
        }
        let fixed_block = if self.fixed_block_is_conditional()? {
            "blockwise information: fixed effects by conditional Gauss-Newton at each unit's own \
             joint conditional mode, because the latent=0 expected fixed block is numerically \
             rank-deficient at the base point (mirroring issues #190/#191)"
        } else {
            "blockwise expected information: fixed effects at latent=0 (eta = every hub \
             coordinate = 0)"
        };
        Ok(GroupChainMetricProvenance {
            kind: self.kind,
            objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                        group-chain joint-Laplace fit"
                .into(),
            expectation: format!(
                "{fixed_block}; Omega at each unit's own joint conditional mode, block-diagonal \
                 by member; each Sigma_tier at each unit's own joint conditional mode, dense \
                 across every instance of that tier; residual at each unit's own joint \
                 conditional mode"
            ),
            chart: "declared fixed-effect domain charts; residual log-positive; Omega \
                    log-Cholesky; one Sigma_tier log-Cholesky block per declared tier"
                .into(),
            random_effect_treatment: "heterogeneous by declared block provider; no claim of a \
                                      single exact marginal Fisher metric; each Sigma_tier is \
                                      shared by every instance of that tier within one unit, \
                                      unlike Omega's own per-member repetition \
                                      (mantra_information::group_chain_information's module doc)"
                .into(),
            block_treatment: "block diagonal between fixed and {omega, sigma_tiers, residual}; \
                               dense (every pairwise cross term among omega, every sigma_tier, \
                               and residual included) otherwise"
                .into(),
            ridge: self.ridge,
        })
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        let expected = self.layout()?.dimension();
        if coordinates.len() != expected {
            return Err(MantraError::Validation(format!(
                "group-chain metric coordinate dimension mismatch: expected {expected}, got {}",
                coordinates.len()
            )));
        }
        let layout = self.layout()?;
        let block = |kind| &coordinates[layout.range(kind)];
        let mut candidate = self
            .model
            .with_fixed_log_coordinates(block(ParameterBlockKind::Fixed))?
            .with_free_omega_coordinates(block(ParameterBlockKind::Omega))?;
        for tier_index in 0..self.model.group_chain.len() {
            candidate = candidate.with_sigma_group_coordinates(
                tier_index,
                block(ParameterBlockKind::GroupSigma { tier: tier_index }),
            )?;
        }
        candidate.with_free_residual_log_coordinates(block(ParameterBlockKind::Residual))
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
        let units = self.chart_units(&candidate)?;
        if candidate.uses_monte_carlo_information() {
            return Ok((
                self.monte_carlo_group_chain_metric_values(&candidate)?,
                units,
            ));
        }
        let mut blocks = group_chain_expected_information_blocks_cached(
            &candidate,
            self.population,
            self.policy,
            self.finite_difference_step,
        )?;
        if self.fixed_block_is_conditional()? {
            blocks.fixed = mantra_information::group_chain_fixed_information_at_conditional_modes(
                &candidate,
                self.population,
                self.policy,
                None,
            )?;
        }
        Ok((assemble_group_chain_metric_dense(&blocks), units))
    }

    /// The dense Monte Carlo score information in `[fixed; omega; sigma_tiers; residual]` order
    /// (the closure's own layout is `[fixed; residual; omega; sigma_tiers]`,
    /// `group_chain_theta_coordinates`'s order), mirroring
    /// `GroupMetricField::monte_carlo_group_metric_values`.
    fn monte_carlo_group_chain_metric_values(
        &self,
        candidate: &ExecutableModelPlan,
    ) -> Result<Vec<Vec<f64>>> {
        let information = mantra_information::monte_carlo_group_chain_score_information(
            candidate,
            self.population,
            self.policy,
            crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES,
            crate::MONTE_CARLO_METRIC_SEED,
        )?;
        crate::metric_blocks::record_monte_carlo_blocks(&information);
        // The closure's theta holds the free coordinates only (issue #325).
        let p = candidate.fixed_parameter_ids.len();
        let r = candidate.free_residual_parameter_ids().len();
        let dimension = information.values.len();
        // theta index of each output coordinate: fixed, then omega and every sigma_tier (theta
        // order after the residual block), then residual.
        let mut order: Vec<usize> = (0..p).collect();
        order.extend(p + r..dimension);
        order.extend(p..p + r);
        Ok(order
            .iter()
            .map(|&a| order.iter().map(|&b| information.values[a][b]).collect())
            .collect())
    }

    pub fn metric_jet(&self, derivative_step: f64) -> Result<mantra_manifolds::MetricJet> {
        mantra_manifolds::finite_difference_metric_jet(
            &self.coordinates()?,
            derivative_step,
            &|coordinates| self.metric_at(coordinates),
        )
    }

    pub fn connection(
        &self,
        derivative_step: f64,
    ) -> Result<mantra_manifolds::LeviCivitaConnection> {
        mantra_manifolds::levi_civita_connection(&self.metric_jet(derivative_step)?)
    }

    /// A lighter, objective-only evaluator (issue #81 axis 1, profiled with `just
    /// group-metric-profile`: `GroupMetricField::laplace_nll_at`'s own identical fix confirmed a
    /// real 2.7x speedup — 680s/call to 253.9s/call — on the real MBMA trial-nested single-tier
    /// fixture, so the same fix applies here one tier deeper. On this module's own real 2-tier
    /// production fixture, 4 studies x 3 sites x 4 subjects, this evaluator costs 1.9s/call —
    /// fully practical at any real draw budget), mirroring `GroupMetricField::laplace_nll_at`'s
    /// own shape one tier deeper: each unit's own `group_chain_joint_mode_search` already returns
    /// `laplace_nll` as part of converging the Newton mode search itself — no separate
    /// finite-difference logdet-gradient re-solve is needed to read off the logdet value already
    /// sitting in the converged Hessian's own Cholesky factor.
    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        Ok(self.laplace_evaluation_at(coordinates)?.objective)
    }

    /// What one of this field's Laplace blocks is.
    pub fn block_kind(&self) -> mantra_information::BlockKind {
        mantra_information::BlockKind::GroupChainUnit
    }

    /// [`Self::laplace_nll_at`] with what it says of each unit's mode search: a unit whose
    /// search stopped short is in the value, and named (issue #283).
    pub fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        let candidate = self.apply_coordinates(coordinates)?;
        let membership = resolve_group_membership(&candidate, self.population)?;
        let units = group_chain_units(&candidate, &membership);
        let subjects_by_id: std::collections::BTreeMap<&mantra_types::SubjectId, &SubjectEvents> =
            self.population
                .subjects
                .iter()
                .map(|subject| (&subject.subject, subject))
                .collect();
        let mut total = 0.0;
        let mut blocks = Vec::with_capacity(units.len());
        for unit in &units {
            let members: Vec<&SubjectEvents> = unit
                .subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let result = group_chain_joint_mode_search(
                &candidate,
                unit,
                &membership.subject_group_path,
                &members,
                self.policy.eta_tolerance,
                self.policy.eta_max_iterations,
                self.policy.generic_ode_solver,
                None,
            )?;
            total += result.laplace_nll;
            blocks.push(mantra_information::BlockEvaluation::of_search(
                &unit.root_label,
                result.converged,
            ));
        }
        Ok(mantra_information::ObjectiveEvaluation {
            objective: total,
            blocks,
        })
    }

    pub fn natural_parameter_descriptors(
        &self,
    ) -> Result<Vec<GroupChainNaturalParameterDescriptor>> {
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
                        GroupChainNaturalParameterKind::FixedReal,
                        "identity_euclidean".to_string(),
                        None,
                        None,
                        false,
                    ),
                    ParameterDomain::Positive => (
                        GroupChainNaturalParameterKind::FixedPositive,
                        "log_positive".to_string(),
                        Some(0.0),
                        None,
                        true,
                    ),
                    // `p = 0` is a legitimate value here, so a percent RSE is not meaningful; the
                    // chart is the domain's own square chart, as in the sibling fields.
                    ParameterDomain::Nonnegative => (
                        GroupChainNaturalParameterKind::FixedNonnegative,
                        "square_nonnegative".to_string(),
                        Some(0.0),
                        None,
                        false,
                    ),
                    ParameterDomain::Bounded { lower, upper } => (
                        GroupChainNaturalParameterKind::FixedBounded,
                        "scaled_logit_bounded".to_string(),
                        Some(lower),
                        Some(upper),
                        false,
                    ),
                    // A shifted parameter is not on a ratio scale, so a percent RSE is not
                    // meaningful for it (as in the sibling fields).
                    ParameterDomain::GreaterThan { lower } => (
                        GroupChainNaturalParameterKind::FixedGreaterThan,
                        "shifted_log_greater_than".to_string(),
                        Some(lower),
                        None,
                        false,
                    ),
                    // Mirror of `GreaterThan`: not a ratio scale, so a percent RSE is not meaningful.
                    ParameterDomain::LessThan { upper } => (
                        GroupChainNaturalParameterKind::FixedLessThan,
                        "reflected_log_less_than".into(),
                        None,
                        Some(upper),
                        false,
                    ),
                };
            descriptors.push(GroupChainNaturalParameterDescriptor {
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
                        GroupChainNaturalParameterKind::OmegaVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "omega_covariance[{},{}]",
                            self.model.eta_ids[i].0, self.model.eta_ids[j].0
                        ),
                        GroupChainNaturalParameterKind::OmegaCovariance,
                        false,
                    )
                };
                descriptors.push(GroupChainNaturalParameterDescriptor {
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
        for (tier_index, tier) in self.model.group_chain.iter().enumerate() {
            for i in 0..tier.group_effect_ids.len() {
                for j in 0..=i {
                    let (parameter, kind, meaningful) = if i == j {
                        (
                            format!("sigma_tier_variance[{}]", tier.group_effect_ids[i].0),
                            GroupChainNaturalParameterKind::SigmaTierVariance,
                            true,
                        )
                    } else {
                        (
                            format!(
                                "sigma_tier_covariance[{},{}]",
                                tier.group_effect_ids[i].0, tier.group_effect_ids[j].0
                            ),
                            GroupChainNaturalParameterKind::SigmaTierCovariance,
                            false,
                        )
                    };
                    descriptors.push(GroupChainNaturalParameterDescriptor {
                        parameter,
                        coordinate_parameter: format!(
                            "sigma_tier{tier_index}_log_cholesky_{i}_{j}"
                        ),
                        kind,
                        chart: "row_major_log_cholesky_to_sigma_tier_lower_triangle".into(),
                        lower_bound: (i == j).then_some(0.0),
                        upper_bound: None,
                        percent_rse_meaningful: meaningful,
                        derivation: None,
                    });
                }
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
            descriptors.push(GroupChainNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind: GroupChainNaturalParameterKind::ResidualScale,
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
                FixedDomainKind::Real => GroupChainNaturalParameterKind::FixedReal,
                FixedDomainKind::Positive => GroupChainNaturalParameterKind::FixedPositive,
                FixedDomainKind::Bounded => GroupChainNaturalParameterKind::FixedBounded,
                FixedDomainKind::GreaterThan => GroupChainNaturalParameterKind::FixedGreaterThan,
                FixedDomainKind::LessThan => GroupChainNaturalParameterKind::FixedLessThan,
                FixedDomainKind::Nonnegative => GroupChainNaturalParameterKind::FixedNonnegative,
            };
            descriptors.push(GroupChainNaturalParameterDescriptor {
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
        let p_full = crate::relation_rows::natural_fixed_ids(&candidate).len();
        let r_full = candidate.residual_parameter_ids().len();
        let q = candidate.eta_dimension();
        let omega_natural = q * (q + 1) / 2;
        let omega_coordinates = candidate.omega_coordinate_dimension();
        let tier_dims: Vec<usize> = candidate
            .group_chain
            .iter()
            .map(|tier| tier.group_effect_ids.len())
            .collect();
        let tiers_total: usize = tier_dims.iter().map(|d| d * (d + 1) / 2).sum();
        let natural_count = p_full + omega_natural + tiers_total + r_full;
        let mut natural_values = Vec::with_capacity(natural_count);
        let mut jacobian = vec![vec![0.0; coordinates.len()]; natural_count];
        let mut square_jacobian = vec![vec![0.0; coordinates.len()]; coordinates.len()];

        let free_p = crate::geometric_uncertainty::place_fixed(
            &candidate,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        );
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
        for (tier_index, &dim) in tier_dims.iter().enumerate() {
            let sigma = candidate.sigma_group_chart_point(tier_index)?;
            let (sigma_values, sigma_jacobian) =
                sigma.natural_lower_triangle_and_coordinate_jacobian()?;
            natural_values.extend(sigma_values);
            for (i, row) in sigma_jacobian.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    jacobian[natural_offset + i][coordinate_offset + j] = *value;
                    square_jacobian[coordinate_offset + i][coordinate_offset + j] = *value;
                }
            }
            coordinate_offset += dim * (dim + 1) / 2;
            natural_offset += dim * (dim + 1) / 2;
        }
        crate::geometric_uncertainty::place_residual(
            &candidate,
            coordinate_offset,
            natural_offset,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        );
        debug_assert_eq!(tiers_total, natural_offset - p_full - omega_natural);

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
}

/// The expected-information metric a group-chain fit steps in (issue #314), before any ridge or
/// prior, in the fit's own `group_chain_theta_coordinates` order `[fixed; residual; omega;
/// sigma_tier_0; ...]`: this field's dense assembly (`[fixed; omega; sigma tiers; residual]`)
/// reordered, with the fixed-effect block under `config.fixed_effect_metric` and its conditional
/// modes seeded from the fit's accepted ones. A plan with no per-record Fisher weight takes the
/// field's Monte Carlo score information.
pub(crate) fn group_chain_fit_metric_values(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &crate::FitConfig,
    cache: Option<&mantra_engine::group_chain_execution::GroupChainModeCache>,
) -> Result<Vec<Vec<f64>>> {
    let field_order = if model.uses_monte_carlo_information() {
        if !config.fixed_effect_metric.is_default() {
            return Err(MantraError::Validation(format!(
                "fixed_effect_metric = {:?} does not apply to a plan whose likelihood has no \
                 usable per-record Fisher weight: its metric is the Monte Carlo score outer \
                 product",
                config.fixed_effect_metric
            )));
        }
        let field = GroupChainMetricField::new(
            model,
            population,
            policy,
            GroupChainExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            config.finite_difference_step,
            crate::any_fit::DEFAULT_LOGDET_STEP,
            0.0,
        )?;
        field.unregularized_metric_at(&field.coordinates()?)?.0
    } else {
        let mut blocks = group_chain_expected_information_blocks_cached(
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
            blocks.fixed = mantra_information::group_chain_fixed_information_at_conditional_modes(
                model, population, policy, cache,
            )?;
        }
        let mut values = assemble_group_chain_metric_dense(&blocks);
        // A variance the expected information does not inform takes the information its
        // effects would carry if observed (issue #278), as in the occasion fitter's metric.
        let mut chart = vec![ChartBlock::Fixed, ChartBlock::Omega];
        chart.extend((0..model.group_chain.len()).map(|tier| ChartBlock::GroupSigma { tier }));
        chart.push(ChartBlock::Residual);
        let units = chart_units_in(model, &chart)?;
        let p = blocks.fixed.len();
        let o = model.omega_coordinate_dimension();
        crate::metric_blocks::lift_uninformed_in_block(&mut values, p..p + o, &units, || {
            crate::random_effect_information_diagonal(model, population.subjects.len())
        })?;
        let mut start = p + o;
        for tier in 0..model.group_chain.len() {
            let width =
                crate::chart_units::covariance_chart_units(&model.group_chain[tier].sigma_group)
                    .len();
            crate::metric_blocks::lift_uninformed_in_block(
                &mut values,
                start..start + width,
                &units,
                || {
                    Ok(crate::covariance_random_effect_information(
                        &crate::metric_blocks::group_tier_lower(model, tier)?,
                        crate::metric_blocks::group_tier_counts(model, population)?[tier],
                    ))
                },
            )?;
            start += width;
        }
        values
    };
    // Field order `[fixed; omega; sigma tiers; residual]` to theta order
    // `[fixed; residual; omega; sigma tiers]`: theta index `order[k]` is field index `k`'s
    // source, read row and column alike.
    let p = model.fixed_parameter_ids.len();
    let r = model.free_residual_log_coordinates().len();
    let dimension = field_order.len();
    let mut order: Vec<usize> = (0..p).collect();
    order.extend(dimension - r..dimension);
    order.extend(p..dimension - r);
    Ok(order
        .iter()
        .map(|&a| order.iter().map(|&b| field_order[a][b]).collect())
        .collect())
}

fn assemble_group_chain_metric_dense(
    blocks: &GroupChainExpectedInformationBlocks,
) -> Vec<Vec<f64>> {
    let p = blocks.fixed.len();
    let v = blocks.variance_component_information.len();
    let d = p + v;
    let mut values = vec![vec![0.0; d]; d];
    for i in 0..p {
        for j in 0..p {
            values[i][j] = blocks.fixed[i][j];
        }
    }
    for i in 0..v {
        for j in 0..v {
            values[p + i][p + j] = blocks.variance_component_information[i][j];
        }
    }
    values
}

crate::uncertainty_pipeline::impl_descriptor_view!(GroupChainNaturalParameterDescriptor);
crate::uncertainty_pipeline::impl_metric_field_adapter!(
    GroupChainMetricField<'_>,
    GroupChainNaturalParameterDescriptor
);

/// The block layout of [`Self::coordinates`]: one covariance block per tier of the chain,
/// residual last. Theta order is `group_chain_theta_coordinates`'s, residual second.
pub(crate) fn group_chain_layout(model: &ExecutableModelPlan) -> Result<CoordinateLayout> {
    let mut chart = vec![
        (ParameterBlockKind::Fixed, model.fixed_parameter_ids.len()),
        (
            ParameterBlockKind::Omega,
            model.omega_coordinate_dimension(),
        ),
    ];
    for (tier_index, tier) in model.group_chain.iter().enumerate() {
        let dimension = tier.group_effect_ids.len();
        chart.push((
            ParameterBlockKind::GroupSigma { tier: tier_index },
            dimension * (dimension + 1) / 2,
        ));
    }
    chart.push((
        ParameterBlockKind::Residual,
        model.free_residual_parameter_ids().len(),
    ));
    let mut theta = vec![
        ParameterBlockKind::Fixed,
        ParameterBlockKind::Residual,
        ParameterBlockKind::Omega,
    ];
    theta.extend((0..model.group_chain.len()).map(|tier| ParameterBlockKind::GroupSigma { tier }));
    CoordinateLayout::new(&chart, &theta)
}
