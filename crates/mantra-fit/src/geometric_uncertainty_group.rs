//! Group-hub (issue #81 axis 1, phase 4b-ii-D-iii) metric-field primitives, the sibling of
//! `geometric_uncertainty_occasion.rs` for a model with a single, unparented group-level
//! random-effect block.
//!
//! **Not an extension of [`crate::geometric_uncertainty::PopulationMetricField`]** or of
//! [`crate::geometric_uncertainty_occasion::OccasionMetricField`] — a fresh sibling, the same
//! precedent every prior Stage 4/axis-1 module follows.
//!
//! **Chart.** `[fixed_log; omega_log_cholesky; sigma_group_log_cholesky; residual_log]` — already
//! exactly what the general `JointCoordinates`/`crate::read_coordinates` flattening produces for a
//! group-only plan (`pi`/`rho`/`weights` are empty with no occasion/period/mixture block), so no
//! new coordinate plumbing is needed here at all.
//!
//! **Metric kind.** Only one is in scope: a blockwise expected-information assembly built on
//! `mantra_information::group_expected_information_blocks_cached`, dense (cross-information
//! included) among Omega, Sigma_group, and residual — see
//! [`GroupExperimentalMetricKind`]'s own doc comment.
//!
//! **Fixed-effect block** (issue #330): the fixed-effect information of the linearized marginal
//! law at each group's own joint `[kappa_g; eta_1..eta_m]` conditional mode,
//! `GroupExpectedInformationBlocks::fixed_linearized_marginal` (`dmu^T V^-1 dmu`, the `V` the
//! Omega, Sigma_group and residual blocks read). It carries the random effects' variance: the
//! `latent = 0` block `J^T R^-1 J` it replaced was conditional on them and reported a fixed effect
//! sharing a random effect's direction many times too precise (`CL`'s ratio in
//! `validation/group_uncertainty`). It is evaluated at the modes, so a row the `latent = 0` point
//! is blind to (a transform shape on a kappa) is informed without a switch. The fit's own metric
//! (`group_fit_metric_values`) keeps `FixedEffectMetric`'s `latent = 0`/conditional block.
//!
//! **Monte Carlo score path** (issue #81 axis 1 item A): a model whose likelihood has no usable
//! per-record Fisher weight (a `hidden_markov_likelihood`) routes to
//! `mantra_information::monte_carlo_group_score_information` instead of
//! `group_expected_information_blocks_cached`, scored group by group (not subject by subject) —
//! see `GroupMetricField::metric_at`.

#![allow(clippy::needless_range_loop)]
use mantra_types::math;

use mantra_data::{SegmentedPopulation, SubjectEvents};
use mantra_engine::group_execution::group_joint_mode_search;
use mantra_engine::group_membership::resolve_group_membership;
use mantra_information::{
    group_expected_information_blocks_cached, group_fixed_information_at_conditional_modes,
    GroupExpectedInformationBlocks,
};

/// The fixed-effect wording of every structured uncertainty field's provenance (issue #330).
pub(crate) const LINEARIZED_MARGINAL_FIXED_BLOCK: &str =
    "fixed effects by the linearized marginal law's information dmu^T V^-1 dmu at each unit's own \
     joint conditional mode (dmu = df/dtheta there; V the variance blocks' own covariance), so \
     the random effects' variance is carried";
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::chart_units::{chart_units_in, ChartBlock};
use crate::geometric_uncertainty::{
    apply_relative_ridge, determinant, OmegaCellClassifier, ParameterDerivation, ParameterPoint,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupExperimentalMetricKind {
    /// A blockwise expected-information assembly reusing
    /// `mantra_information::group_expected_information_blocks_cached`, dense (cross-information
    /// included) among Omega, Sigma_group, and residual — see `GroupMetricField::metric_at`.
    ExpectedBlockProductWithVarianceComponentCrossTerms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GroupNaturalParameterKind {
    FixedReal,
    FixedPositive,
    FixedBounded,
    FixedGreaterThan,
    FixedLessThan,
    FixedNonnegative,
    ResidualScale,
    OmegaVariance,
    OmegaCovariance,
    SigmaGroupVariance,
    SigmaGroupCovariance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GroupNaturalParameterDescriptor {
    pub parameter: String,
    pub coordinate_parameter: String,
    pub kind: GroupNaturalParameterKind,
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
pub struct GroupMetricProvenance {
    pub kind: GroupExperimentalMetricKind,
    pub objective: String,
    pub expectation: String,
    pub chart: String,
    pub random_effect_treatment: String,
    pub block_treatment: String,
    pub ridge: f64,
}

pub struct GroupMetricField<'a> {
    model: &'a ExecutableModelPlan,
    population: &'a SegmentedPopulation,
    policy: &'a RuntimePolicy,
    kind: GroupExperimentalMetricKind,
    finite_difference_step: f64,
    /// The population closure's own logdet-gradient finite-difference step. No longer read by
    /// this struct: `laplace_nll_at` used to be its only consumer, until it switched to a lighter
    /// mode-search-sum evaluator that doesn't need a logdet *gradient* at all (issue #81 axis 1,
    /// profiled cost finding). Kept (not removed) because it still threads through the public,
    /// schema-exposed `GroupParameterUncertaintyRequest.logdet_finite_difference_step` — removing
    /// it here would cascade into an unrelated, larger public-API/schema change this fix doesn't
    /// need to make.
    #[allow(dead_code)]
    logdet_step: f64,
    ridge: f64,
    /// The declared limits the metric is read under (issue #51).
    limits: Option<&'a crate::observation_limits::LimitMetric>,
}

impl<'a> GroupMetricField<'a> {
    /// The plan the field is read at.
    pub fn model(&self) -> &ExecutableModelPlan {
        self.model
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
        kind: GroupExperimentalMetricKind,
        finite_difference_step: f64,
        logdet_step: f64,
        ridge: f64,
    ) -> Result<Self> {
        // A held parameter or group is no coordinate of the metric (issue #325): the chart, the
        // information blocks and the closures are over the free coordinates, and the natural rows
        // tag what is held. Residual relations stay refused.
        model.reject_residual_relations("GroupMetricField::new")?;
        if model.group_chain.is_empty() {
            return Err(MantraError::Validation(
                "GroupMetricField needs a group-level random-effect block; use \
                 PopulationMetricField for an eta-only model"
                    .into(),
            ));
        }
        if model.group_chain.len() != 1 || model.group_chain[0].parent.is_some() {
            return Err(MantraError::Unsupported(
                "GroupMetricField supports only a single, unparented group-level random-effect \
                 block (issue #81 axis 1 phase 4b-ii+ scope)"
                    .into(),
            ));
        }
        if model.occasion_block.is_some() || model.period_block.is_some() {
            // Defense in depth, mirroring `OccasionMetricField::new`'s own re-check of a
            // period-block model even though other guards exist elsewhere: no downstream chart
            // or dense assembly here has an occasion/period coordinate at all.
            return Err(MantraError::Unsupported(
                "GroupMetricField does not support a group-level random-effect block combined \
                 with an occasion/period block"
                    .into(),
            ));
        }
        if !model.omega_replicas.is_empty() {
            // Issues #98/#186: covariance replication is landed for the eta-only
            // `PopulationMetricField`/`ParameterUncertaintyReport` path, but this group-hub
            // sibling's coordinate/Jacobian bookkeeping below still assumes every Omega entry has
            // its own free coordinate — combining a subject-level `same` declaration with a
            // group-level block is unsupported until that is wired, mirroring
            // `OccasionMetricField::new`'s identical check.
            return Err(MantraError::Unsupported(
                "covariance replication ('same', issues #98/#186) on the subject-level Omega \
                 block has no uncertainty report beside a group-level random-effect block: its rows \
                 map one coordinate to each Omega entry, and a replica shares its source's"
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
        // Issue #81 axis 3 phase 9e: no guard needed any more. `group_expected_information_blocks_
        // cached` resolves a Subject- or Group-level residual-effect binding correctly (phase 9c)
        // — the only two levels a group-only model could ever declare; the conditional-mode fixed-
        // effect fallback stays protected by `group_fixed_information_at_conditional_modes`'s own
        // explicit guard.
        Ok(Self {
            model,
            population,
            policy,
            kind,
            finite_difference_step,
            logdet_step,
            ridge,
            limits: None,
        })
    }

    pub(crate) fn with_limits(
        mut self,
        limits: Option<&'a crate::observation_limits::LimitMetric>,
    ) -> Self {
        self.limits = limits;
        self
    }

    /// `[fixed_log; omega_log_cholesky; sigma_group_log_cholesky; residual_log]` (this module's
    /// doc) — already exactly `crate::read_coordinates`'s general flattening for a group-only
    /// plan.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        Ok(crate::read_coordinates(self.model)?.to_vec())
    }

    /// In the same `[fixed; omega; sigma_group; residual]` order as `coordinates()`/
    /// `natural_parameter_descriptors()`.
    pub fn parameter_names(&self) -> Vec<String> {
        let mut names = crate::geometric_uncertainty::free_fixed_and_omega_names(self.model);
        names.extend(self.sigma_group_tier().coordinate_names());
        names.extend(crate::geometric_uncertainty::free_residual_names(
            self.model,
        ));
        names
    }

    pub fn provenance(&self) -> Result<GroupMetricProvenance> {
        if self.limits.is_some() || self.model.uses_monte_carlo_information() {
            return Ok(GroupMetricProvenance {
                kind: self.kind,
                objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                            group-hub joint-Laplace fit"
                    .into(),
                expectation: match self.limits {
                    Some(limits) => limits.expectation(),
                    None => format!(
                    "Monte Carlo score outer product of the group-hub closure over {} simulated \
                     population replicates (fixed keyed seed): E[score score^T] estimated group \
                     by group (not subject by subject); the likelihood has no usable per-record \
                     Fisher weight (a latent chain, or a family with no closed form)",
                    crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES
                ),
                },
                chart: "declared fixed-effect domain charts; residual log-positive; Omega \
                        log-Cholesky; Sigma_group log-Cholesky"
                    .into(),
                random_effect_treatment: "marginalized by the group-hub Laplace closure at each \
                                          simulated group's own joint [kappa_g; eta_1..eta_m] \
                                          conditional mode"
                    .into(),
                block_treatment: "dense over every coordinate (cross-information included); a \
                                   noisy estimate, not an exact information"
                    .into(),
                ridge: self.ridge,
            });
        }
        Ok(GroupMetricProvenance {
            kind: self.kind,
            objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                        group-hub joint-Laplace fit"
                .into(),
            expectation: format!(
                "blockwise expected information of the linearized marginal law: \
                 {LINEARIZED_MARGINAL_FIXED_BLOCK}; Omega at each group's own joint \
                 [kappa_g; eta_1..eta_m] conditional mode, block-diagonal by member; Sigma_group \
                 at each group's own joint conditional mode, dense across every member pair; \
                 residual at each group's own joint conditional mode"
            ),
            chart: "declared fixed-effect domain charts; residual log-positive; Omega \
                    log-Cholesky; Sigma_group log-Cholesky"
                .into(),
            random_effect_treatment: "marginalized by linearization at each group's own joint \
                                      conditional mode (V = J Sigma_latent J^T + R, R the \
                                      working variance); an expected information of that \
                                      linearized law, not the Laplace objective's curvature; \
                                      Sigma_group is a single hub shared by the whole group, \
                                      unlike Omega's own per-member repetition \
                                      (mantra_information::group_information's module doc)"
                .into(),
            block_treatment: "reduced (block-diagonal) Fisher information: block diagonal \
                               between fixed and {omega, sigma_group, residual}, the fixed \
                               effects' reach into V not formed; dense (omega x sigma_group, \
                               omega x residual, sigma_group x residual cross-information \
                               included) among omega, sigma_group, and residual"
                .into(),
            ridge: self.ridge,
        })
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        let base = crate::read_coordinates(self.model)?;
        let expected = base.to_vec().len();
        if coordinates.len() != expected {
            return Err(MantraError::Validation(format!(
                "group metric coordinate dimension mismatch: expected {expected}, got {}",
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
                ChartBlock::GroupSigma { tier: 0 },
                ChartBlock::Residual,
            ],
        )?;
        if self.limits.is_some() || candidate.uses_monte_carlo_information() {
            return Ok((self.monte_carlo_group_metric_values(&candidate)?, units));
        }
        let mut blocks = group_expected_information_blocks_cached(
            &candidate,
            self.population,
            self.policy,
            self.finite_difference_step,
        )?;
        blocks.fixed = std::mem::take(&mut blocks.fixed_linearized_marginal);
        Ok((assemble_group_metric_dense(&blocks), units))
    }

    /// The dense Monte Carlo score information in `[fixed; omega; sigma_group; residual]` order
    /// (the closure's own layout is `[fixed; residual; omega; sigma_group]`,
    /// `group_theta_coordinates`'s order).
    fn monte_carlo_group_metric_values(
        &self,
        candidate: &ExecutableModelPlan,
    ) -> Result<Vec<Vec<f64>>> {
        let information = match self.limits {
            Some(limits) => limits.information(candidate, self.policy)?,
            None => mantra_information::monte_carlo_group_score_information(
                candidate,
                self.population,
                self.policy,
                crate::geometric_uncertainty_occasion::MONTE_CARLO_UNCERTAINTY_SAMPLES,
                crate::MONTE_CARLO_METRIC_SEED,
            )?,
        };
        crate::metric_blocks::record_monte_carlo_blocks(&information);
        // The closure's theta holds the free coordinates only (issue #325).
        let p = candidate.fixed_parameter_ids.len();
        let r = candidate.free_residual_parameter_ids().len();
        let dimension = information.values.len();
        // theta index of each output coordinate: fixed, then omega and sigma_group (theta order
        // after the residual block), then residual.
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

    /// A lighter, objective-only evaluator (issue #81 axis 1, profiled with `just
    /// group-metric-profile`: the old `population_group_laplace_nll_closure`-based implementation
    /// cost ~680s/call on the real MBMA trial-nested fixture — prohibitive at any real
    /// `--uncertainty-draws` budget, confirming the deferred follow-up the module doc used to name
    /// was worth doing. This evaluator costs 253.9s/call on the same fixture (mean of 3 samples,
    /// min 252.9s, max 254.8s) — a real, confirmed 2.7x speedup, though the group-hub Newton mode
    /// search itself, not only the finite-difference logdet-gradient re-solve this skips, still
    /// dominates cost at this fixture's real scale (20 groups): even at the improved rate, 40
    /// draws costs ~169 minutes, 200 draws ~846 minutes. The smaller, more typical 2-tier
    /// `GroupChainMetricField` case (`crates/mantra-fit/examples/group_metric_profile.rs`'s own
    /// second fixture) costs 1.9s/call instead — fully practical at any real draw budget; this
    /// fixture's own unusually large scale, not this evaluator, is the remaining bottleneck),
    /// mirroring `OccasionMetricField::laplace_nll_at`'s own shape: each group's own
    /// `group_joint_mode_search` already returns `laplace_nll` (`conditional_nll +
    /// 0.5*logdet(H) - 0.5*n*ln(2*pi)`) as part of converging the Newton mode search itself — no
    /// separate finite-difference logdet-*gradient* re-solve is needed to read off the logdet
    /// *value* already sitting in the converged Hessian's own Cholesky factor. This skips exactly
    /// the cost `population_group_laplace_nll_closure`'s own module doc names as the expensive
    /// part (the central-finite-difference logdet-gradient candidate, `2 * theta_dim` extra
    /// re-solves per group) — a real cost saving, not new math: `laplace_nll` is summed here
    /// exactly as `population_group_laplace_nll_closure`'s own `objective` is, just without
    /// computing the theta-gradient this call doesn't need.
    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        Ok(self.laplace_evaluation_at(coordinates)?.objective)
    }

    /// What one of this field's Laplace blocks is.
    pub fn block_kind(&self) -> mantra_information::BlockKind {
        mantra_information::BlockKind::Group
    }

    /// [`Self::laplace_nll_at`] with what it says of each group's mode search: a group whose
    /// search stopped short is in the value, and named (issue #283).
    pub fn laplace_evaluation_at(
        &self,
        coordinates: &[f64],
    ) -> Result<mantra_information::ObjectiveEvaluation> {
        let candidate = self.apply_coordinates(coordinates)?;
        let membership = resolve_group_membership(&candidate, self.population)?;
        let mut groups: std::collections::BTreeMap<String, Vec<mantra_types::SubjectId>> =
            std::collections::BTreeMap::new();
        for (subject, path) in &membership.subject_group_path {
            groups
                .entry(path[0].clone())
                .or_default()
                .push(subject.clone());
        }
        let subjects_by_id: std::collections::BTreeMap<&mantra_types::SubjectId, &SubjectEvents> =
            self.population
                .subjects
                .iter()
                .map(|subject| (&subject.subject, subject))
                .collect();
        let mut total = 0.0;
        let mut blocks = Vec::with_capacity(groups.len());
        for (label, subject_ids) in &groups {
            let members: Vec<&SubjectEvents> = subject_ids
                .iter()
                .map(|id| {
                    *subjects_by_id.get(id).expect(
                        "resolve_group_membership only names subjects present in the population",
                    )
                })
                .collect();
            let result = group_joint_mode_search(
                &candidate,
                &members,
                self.policy.eta_tolerance,
                self.policy.eta_max_iterations,
                self.policy.generic_ode_solver,
                None,
            )?;
            total += result.laplace_nll;
            blocks.push(mantra_information::BlockEvaluation::of_search(
                label,
                result.converged,
            ));
        }
        Ok(mantra_information::ObjectiveEvaluation {
            objective: total,
            blocks,
        })
    }

    /// `Sigma_group` as a report tier (issue #325): its coordinate and natural entries, held ones
    /// tagged.
    fn sigma_group_tier(&self) -> crate::geometric_uncertainty::CovarianceTier<'_> {
        crate::geometric_uncertainty::group_covariance_tier(
            self.model,
            0,
            "sigma_group",
            "sigma_group".into(),
        )
    }

    pub fn natural_parameter_descriptors(&self) -> Result<Vec<GroupNaturalParameterDescriptor>> {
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
                        GroupNaturalParameterKind::FixedReal,
                        "identity_euclidean".into(),
                        None,
                        None,
                        false,
                    ),
                    ParameterDomain::Positive => (
                        GroupNaturalParameterKind::FixedPositive,
                        "log_positive".into(),
                        Some(0.0),
                        None,
                        true,
                    ),
                    ParameterDomain::Bounded { lower, upper } => (
                        GroupNaturalParameterKind::FixedBounded,
                        "scaled_logit_bounded".into(),
                        Some(lower),
                        Some(upper),
                        false,
                    ),
                    ParameterDomain::GreaterThan { lower } => (
                        GroupNaturalParameterKind::FixedGreaterThan,
                        "shifted_log_greater_than".into(),
                        Some(lower),
                        None,
                        false,
                    ),
                    // Mirror of `GreaterThan`: not a ratio scale, so a percent RSE is not meaningful.
                    ParameterDomain::LessThan { upper } => (
                        GroupNaturalParameterKind::FixedLessThan,
                        "reflected_log_less_than".into(),
                        None,
                        Some(upper),
                        false,
                    ),
                    ParameterDomain::Nonnegative => (
                        GroupNaturalParameterKind::FixedNonnegative,
                        "square_nonnegative".into(),
                        Some(0.0),
                        None,
                        false,
                    ),
                };
            descriptors.push(GroupNaturalParameterDescriptor {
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
                        GroupNaturalParameterKind::OmegaVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "omega_covariance[{},{}]",
                            self.model.eta_ids[i].0, self.model.eta_ids[j].0
                        ),
                        GroupNaturalParameterKind::OmegaCovariance,
                        false,
                    )
                };
                descriptors.push(GroupNaturalParameterDescriptor {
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
        // The tier's cells, held ones tagged as Omega's are (issue #325): the shared tier listing.
        for row in self.sigma_group_tier().rows() {
            descriptors.push(GroupNaturalParameterDescriptor {
                parameter: row.parameter,
                coordinate_parameter: row.coordinate_parameter,
                kind: if row.is_variance {
                    GroupNaturalParameterKind::SigmaGroupVariance
                } else {
                    GroupNaturalParameterKind::SigmaGroupCovariance
                },
                chart: row.chart,
                lower_bound: row.lower_bound,
                upper_bound: None,
                percent_rse_meaningful: row.percent_rse_meaningful,
                derivation: match row.derivation {
                    ParameterDerivation::Independent => None,
                    held => Some(held),
                },
            });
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
            descriptors.push(GroupNaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind: GroupNaturalParameterKind::ResidualScale,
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
                FixedDomainKind::Real => GroupNaturalParameterKind::FixedReal,
                FixedDomainKind::Positive => GroupNaturalParameterKind::FixedPositive,
                FixedDomainKind::Bounded => GroupNaturalParameterKind::FixedBounded,
                FixedDomainKind::GreaterThan => GroupNaturalParameterKind::FixedGreaterThan,
                FixedDomainKind::LessThan => GroupNaturalParameterKind::FixedLessThan,
                FixedDomainKind::Nonnegative => GroupNaturalParameterKind::FixedNonnegative,
            };
            descriptors.push(GroupNaturalParameterDescriptor {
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
        let r_full = candidate.residual_parameter_count();
        let q = candidate.eta_dimension();
        let omega_natural = q * (q + 1) / 2;
        let omega_coordinates = candidate.omega_coordinate_dimension();
        let t_dim = candidate.group_dimension();
        let t = t_dim * (t_dim + 1) / 2;
        let sigma_coordinates = candidate.group_coordinate_dimension(0);
        let natural_count = p_full + omega_natural + t + r_full;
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
        let sigma_coordinate = free_p + omega_coordinates;
        let sigma_natural = p_full + omega_natural;
        crate::geometric_uncertainty::group_covariance_tier(
            &candidate,
            0,
            "sigma_group",
            "sigma_group".into(),
        )
        .place(
            sigma_coordinate,
            sigma_natural,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        )?;
        crate::geometric_uncertainty::place_residual(
            &candidate,
            sigma_coordinate + sigma_coordinates,
            sigma_natural + t,
            &mut natural_values,
            &mut jacobian,
            &mut square_jacobian,
        );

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

/// The expected-information metric a group-level fit steps in (issue #314: `fisher`,
/// `natural-gradient`, `rbfgs`), before any ridge or prior, in the fit's
/// `[fixed; omega; sigma_group; residual]` order: this field's dense assembly, with the
/// fixed-effect block under `config.fixed_effect_metric` and its conditional modes seeded from the
/// fit's accepted ones. A plan with no per-record Fisher weight takes the field's Monte Carlo
/// score information.
pub(crate) fn group_fit_metric_values(
    model: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    config: &crate::FitConfig,
    cache: Option<&mantra_engine::group_execution::GroupModeCache>,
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
        let field = GroupMetricField::new(
            model,
            population,
            policy,
            GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            config.finite_difference_step,
            crate::any_fit::DEFAULT_LOGDET_STEP,
            0.0,
        )?;
        return Ok(field.unregularized_metric_at(&field.coordinates()?)?.0);
    }
    let mut blocks = group_expected_information_blocks_cached(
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
        blocks.fixed =
            group_fixed_information_at_conditional_modes(model, population, policy, cache)?;
    }
    let (p, o, t) = (
        blocks.fixed.len(),
        blocks.omega.len(),
        blocks.sigma_group.len(),
    );
    let mut values = assemble_group_metric_dense(&blocks);
    // A variance the expected information does not inform takes the information its effects
    // would carry if observed (issue #278), as in the occasion fitter's metric.
    let units = chart_units_in(
        model,
        &[
            ChartBlock::Fixed,
            ChartBlock::Omega,
            ChartBlock::GroupSigma { tier: 0 },
            ChartBlock::Residual,
        ],
    )?;
    crate::metric_blocks::lift_uninformed_in_block(&mut values, p..p + o, &units, || {
        crate::random_effect_information_diagonal(model, population.subjects.len())
    })?;
    crate::metric_blocks::lift_uninformed_in_block(&mut values, p + o..p + o + t, &units, || {
        crate::metric_blocks::group_random_effect_information(
            model,
            0,
            crate::metric_blocks::group_tier_counts(model, population)?[0],
        )
    })?;
    Ok(values)
}

fn assemble_group_metric_dense(blocks: &GroupExpectedInformationBlocks) -> Vec<Vec<f64>> {
    let p = blocks.fixed.len();
    let o = blocks.omega.len();
    let t = blocks.sigma_group.len();
    let r = blocks.residual.len();
    let d = p + o + t + r;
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
    for i in 0..t {
        for j in 0..t {
            values[p + o + i][p + o + j] = blocks.sigma_group[i][j];
        }
    }
    for i in 0..r {
        for j in 0..r {
            values[p + o + t + i][p + o + t + j] = blocks.residual[i][j];
        }
    }
    for i in 0..o {
        for j in 0..t {
            let value = blocks.omega_sigma_group_cross[i][j];
            values[p + i][p + o + j] = value;
            values[p + o + j][p + i] = value;
        }
    }
    for i in 0..o {
        for j in 0..r {
            let value = blocks.omega_residual_cross[i][j];
            values[p + i][p + o + t + j] = value;
            values[p + o + t + j][p + i] = value;
        }
    }
    for i in 0..t {
        for j in 0..r {
            let value = blocks.sigma_group_residual_cross[i][j];
            values[p + o + i][p + o + t + j] = value;
            values[p + o + t + j][p + o + i] = value;
        }
    }
    values
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use mantra_data::{
        CovariateDeclaration, DeclaredValueType, DoseAdministration, EventDeclarations, EventKind,
        EventRecord, MissingnessDeclaration,
    };
    use mantra_model::{
        AdministrationRoute, Endpoint, Expression, IndividualParameter, ObservationLikelihood,
        ParameterRole, PopulationParameter, PredictionSource, RandomEffectBlock, RandomEffectLevel,
        RandomEffectTransform, RandomEffectTransformDeclaration, ScientificModel, SemanticId,
        StructuralComponent, Unit,
    };
    use mantra_types::SubjectId;

    /// One fixed effect, one eta, one group tier, additive-normal residual, and (when
    /// `transform_shape` is set) a `box_cox` transform on the group-level kappa itself — mirrors
    /// `mantra_information::group_information::tests::group_model` plus
    /// `mantra_fit::occasion_fit::tests::box_cox_on_kappa`'s transform pattern, one random-effect
    /// level up.
    fn group_model(transform_shape: bool) -> ExecutableModelPlan {
        let mut parameters = vec![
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
                id: SemanticId("SIGMA".into()),
                value: 0.2,
                unit: Unit::new("mg/L").unwrap(),
                domain: ParameterDomain::Nonnegative,
                role: ParameterRole::Residual,
            },
        ];
        let mut random_effect_transforms = Vec::new();
        if transform_shape {
            parameters.push(PopulationParameter {
                id: SemanticId("KAPPA_LAMBDA".into()),
                value: 0.3,
                unit: Unit::new("1").unwrap(),
                domain: ParameterDomain::Real,
                role: ParameterRole::Structural,
            });
            // Issue #191's transform machinery only resolves a subject-level eta or an
            // occasion-level kappa (`ScientificModel::compile`'s `random_effect_transforms`
            // validation), not a group-level kappa — extending it there is a separate,
            // unattempted capability gap, not part of issue #81 axis 1 item B. This test anchors
            // the same `T(0) = 0` degeneracy on the subject-level `ETA_CL` instead: the group
            // fixed block still switches (or not) as one whole block, so this exercises the exact
            // fallback mechanism item B adds.
            random_effect_transforms.push(RandomEffectTransformDeclaration {
                id: SemanticId("ETA_CL_TRANSFORM".into()),
                effect: SemanticId("ETA_CL".into()),
                transform: RandomEffectTransform::BoxCox {
                    lambda: SemanticId("KAPPA_LAMBDA".into()),
                },
            });
        }
        let model = ScientificModel {
            unit_definitions: None,
            parameter_relations: Vec::new(),
            model_events: Vec::new(),
            model_event_registers: Vec::new(),
            hidden_markov_chains: Vec::new(),
            networks: Vec::new(),
            spatial_fields: Vec::new(),
            id: SemanticId("group-metric-field-test".into()),
            parameters,
            random_effects: vec![
                RandomEffectBlock {
                    id: SemanticId("IIV_CL".into()),
                    effects: vec![SemanticId("ETA_CL".into())],
                    covariance: vec![vec![0.09]],
                    level: RandomEffectLevel::Subject,
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
                RandomEffectBlock {
                    id: SemanticId("IOG_SITE".into()),
                    effects: vec![SemanticId("KAPPA_SITE".into())],
                    covariance: vec![vec![0.04]],
                    level: RandomEffectLevel::Group {
                        covariate: SemanticId("SITE".into()),
                        parent: None,
                    },
                    same: Vec::new(),
                    covariance_cholesky: None,
                    structure: None,
                },
            ],
            individual_parameters: vec![
                IndividualParameter {
                    id: SemanticId("CL_i".into()),
                    unit: Unit::new("L/h").unwrap(),
                    expression: Expression::Multiply {
                        args: vec![
                            Expression::Fixed {
                                id: SemanticId("CL".into()),
                            },
                            Expression::Exp {
                                arg: Box::new(Expression::Add {
                                    args: vec![
                                        Expression::RandomEffect {
                                            id: SemanticId("ETA_CL".into()),
                                        },
                                        Expression::RandomEffect {
                                            id: SemanticId("KAPPA_SITE".into()),
                                        },
                                    ],
                                }),
                            },
                        ],
                    },
                },
                IndividualParameter {
                    id: SemanticId("V_i".into()),
                    unit: Unit::new("L").unwrap(),
                    expression: Expression::Fixed {
                        id: SemanticId("V".into()),
                    },
                },
            ],
            components: vec![StructuralComponent::OneCompartmentLinear {
                id: SemanticId("PK".into()),
                administration: Some(AdministrationRoute::IvBolus),
                routes: None,
                clearance: SemanticId("CL_i".into()),
                volume: SemanticId("V_i".into()),
                absorption_rate: None,
                initial_state: std::collections::BTreeMap::new(),
            }],
            endpoints: vec![Endpoint {
                unit: None,
                id: SemanticId("DV".into()),
                component: SemanticId("PK".into()),
                prediction: PredictionSource::CentralConcentration,
                likelihood: ObservationLikelihood::AdditiveNormal {
                    sigma_add: SemanticId("SIGMA".into()),
                },
            }],
            covariates: Vec::new(),
            iov_lumped: Vec::new(),
            random_effect_transforms,
            residual_effects: Vec::new(),
            bounded_variability: Vec::new(),
            frem: None,
            processed_values: Vec::new(),
            dose_values: None,
            population_mixture: None,
            gauss_hermite_cohort: None,
            interface: None,
        };
        model.compile().expect("a group-bearing model compiles")
    }

    fn subject(id: &str, site: &str, dv: [f64; 2]) -> mantra_data::SubjectEvents {
        let covariate = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: Some(-1),
            source_row: 0,
            event: EventKind::CovariateValue {
                covariate: "SITE".into(),
                value: Some(mantra_data::SeriesValue::Level(site.into())),
                missing: None,
            },
        };
        let dose = EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time: 0.0,
            order: None,
            source_row: 1,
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
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(id.into()),
            time,
            order: None,
            source_row: row,
            event: EventKind::Observation { value },
        };
        mantra_data::SubjectEvents {
            subject: SubjectId(id.into()),
            events: vec![
                covariate,
                dose,
                observation_at(1.0, 2, dv[0]),
                observation_at(4.0, 3, dv[1]),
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
                    [2.4 + jitter, 0.9 + jitter],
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

    fn field<'a>(
        model: &'a ExecutableModelPlan,
        population: &'a SegmentedPopulation,
        policy: &'a RuntimePolicy,
    ) -> GroupMetricField<'a> {
        GroupMetricField::new(
            model,
            population,
            policy,
            GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .unwrap()
    }

    /// Issue #330: the uncertainty metric's fixed block carries the random effects' variance.
    /// `CL_i = CL exp(ETA_CL + KAPPA_SITE)` with `omega = 0.09`, `sigma_group = 0.04`, four sites
    /// of two subjects: `CL`'s log-chart information is at most `G / (sigma_group + omega / m)`
    /// (`group_information`'s bound test derives it), so its standard error is at least
    /// `sqrt((sigma_group + omega / m) / G)`, whatever the data. The `latent = 0` block the field
    /// read before, `J^T R^-1 J`, reported the issue's `CL` fifteen times too precise.
    ///
    /// Fails under: a field that reads `GroupExpectedInformationBlocks::fixed` for the report.
    #[test]
    fn the_uncertainty_metric_does_not_inform_a_fixed_effect_beyond_its_random_effects_variance() {
        let model = group_model(false);
        let population = fixture();
        let policy = policy();
        let field = field(&model, &population, &policy);
        let metric = field.metric_at(&field.coordinates().unwrap()).unwrap();
        let cl = model
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "CL")
            .unwrap();
        let bound = 4.0 / (0.04 + 0.09 / 2.0);
        assert!(
            metric.values()[cl][cl] <= bound * (1.0 + 1e-4),
            "CL information {} vs the random effects' bound {bound}",
            metric.values()[cl][cl]
        );
        let at_zero = group_expected_information_blocks_cached(&model, &population, &policy, 1e-4)
            .unwrap()
            .fixed;
        assert!(
            at_zero[cl][cl] > bound,
            "control: the latent = 0 block {} vs the bound {bound}",
            at_zero[cl][cl]
        );
    }

    /// Issue #81 axis 3 phase 9e: a Subject-level residual-effect binding is now supported end to
    /// end (phase 5 only proved it was rejected rather than silently unapplied; phase 9c built the
    /// real support).
    #[test]
    fn new_supports_a_subject_level_residual_effect_binding() {
        let model = group_model(false);
        let mut value = serde_json::to_value(&model.model).unwrap();
        value["residual_effects"] = serde_json::json!([
            {"id": "ROG_SIGMA", "scale": "SIGMA", "effect": "ETA_CL"}
        ]);
        let synthetic_model: ScientificModel = serde_json::from_value(value).unwrap();
        let bound_model = synthetic_model.compile().unwrap();
        let population = fixture();
        let policy = policy();
        let field = GroupMetricField::new(
            &bound_model,
            &population,
            &policy,
            GroupExperimentalMetricKind::ExpectedBlockProductWithVarianceComponentCrossTerms,
            1e-4,
            1e-4,
            1e-6,
        )
        .expect("a Subject-level residual-effect binding should be supported (issue #81 phase 9e)");
        let coordinates = field.coordinates().unwrap();
        let metric = field.metric_at(&coordinates).unwrap();
        for row in metric.values() {
            for value in row {
                assert!(value.is_finite());
            }
        }
    }

    /// Issue #81 axis 1 item B (mirroring `geometric_uncertainty_occasion`'s issue #191 test): at
    /// `latent = 0` (eta = kappa_g = 0) a `box_cox` shape parameter on the subject-level eta has
    /// an exactly-zero fixed block row (`T(0) = 0` for every `lambda`). The field's fixed block is
    /// the linearized marginal law's information at each group's own joint conditional mode
    /// (issue #330), where the same parameter is informed with no switch; its provenance names
    /// that block on every model.
    #[test]
    fn a_blind_group_kappa_transform_shape_gets_an_informed_metric_row_and_the_provenance_says_so()
    {
        let transformed = group_model(true);
        let population = fixture();
        let policy = policy();
        let lambda = transformed
            .fixed_parameter_ids
            .iter()
            .position(|id| id.0 == "KAPPA_LAMBDA")
            .unwrap();
        let blind = field(&transformed, &population, &policy);
        assert!(blind
            .provenance()
            .unwrap()
            .expectation
            .contains("linearized marginal law"));
        let coordinates = blind.coordinates().unwrap();
        let metric = blind.metric_at(&coordinates).unwrap();
        // Ridge-only is exactly `1e-6 * max(|0|, 1)`; an informed row is orders of magnitude larger.
        assert!(
            metric.values()[lambda][lambda] > 1e-4,
            "{}",
            metric.values()[lambda][lambda]
        );

        let plain = group_model(false);
        let ordinary = field(&plain, &population, &policy);
        assert!(ordinary
            .provenance()
            .unwrap()
            .expectation
            .contains("linearized marginal law"));
    }
}

crate::uncertainty_pipeline::impl_descriptor_view!(GroupNaturalParameterDescriptor);
crate::uncertainty_pipeline::impl_metric_field_adapter!(
    GroupMetricField<'_>,
    GroupNaturalParameterDescriptor
);
