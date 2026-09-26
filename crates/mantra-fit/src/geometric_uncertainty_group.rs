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
//! **No conditional-mode fixed-effect fallback this phase** (unlike `OccasionMetricField`'s
//! issues #190/#191 handling): the fixed block is always the `latent = 0` expected block. A
//! group-hub conditional-mode fallback needs the group's own joint mode rather than a lone
//! subject's, and is a deferred follow-up (see `validation/nested_random_effects/README.md`'s
//! stage table), not attempted here.
//!
//! **No Monte Carlo score path this phase**: a model needing one (e.g. `hidden_markov_likelihood`)
//! is already rejected at `group_expected_information_blocks_cached`'s own
//! `require_expected_information` call — no group-hub Monte Carlo score information function
//! exists yet (`crate::monte_carlo_occasion_score_information` has no group-hub sibling).

#![allow(clippy::needless_range_loop)]

use mantra_data::SegmentedPopulation;
use mantra_information::{
    group_expected_information_blocks_cached, GroupExpectedInformationBlocks,
};
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor, SpdPoint,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

use crate::geometric_uncertainty::{apply_relative_ridge, determinant, ParameterPoint};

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
    /// The population closure's own logdet-gradient finite-difference step — only its `laplace_nll_at`
    /// consumer needs this, since `metric_at` never reads the closure's gradient (see `laplace_nll_at`'s
    /// own doc comment on why the full closure is called for the objective alone).
    logdet_step: f64,
    ridge: f64,
}

impl<'a> GroupMetricField<'a> {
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
        Ok(Self {
            model,
            population,
            policy,
            kind,
            finite_difference_step,
            logdet_step,
            ridge,
        })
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

    pub fn provenance(&self) -> Result<GroupMetricProvenance> {
        Ok(GroupMetricProvenance {
            kind: self.kind,
            objective: "none: optimization-style metric evaluated around a LaplaceContinuous \
                        group-hub joint-Laplace fit"
                .into(),
            expectation: "blockwise expected information: fixed effects at latent=0 (eta=kappa_g \
                          =0); Omega at each group's own joint conditional mode, block-diagonal \
                          by member; Sigma_group at each group's own joint conditional mode, \
                          dense across every member pair; residual at each group's own joint \
                          conditional mode"
                .into(),
            chart: "declared fixed-effect domain charts; residual log-positive; Omega \
                    log-Cholesky; Sigma_group log-Cholesky"
                .into(),
            random_effect_treatment: "heterogeneous by declared block provider; no claim of a \
                                      single exact marginal Fisher metric; Sigma_group is a \
                                      single hub shared by the whole group, unlike Omega's own \
                                      per-member repetition (mantra_information::group_information's \
                                      module doc)"
                .into(),
            block_treatment: "block diagonal between fixed and {omega, sigma_group, residual}; \
                               dense (omega x sigma_group, omega x residual, sigma_group x \
                               residual cross-information included) among omega, sigma_group, \
                               and residual"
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
        let candidate = self.apply_coordinates(coordinates)?;
        let blocks = group_expected_information_blocks_cached(
            &candidate,
            self.population,
            self.policy,
            self.finite_difference_step,
        )?;
        let mut values = assemble_group_metric_dense(&blocks);
        apply_relative_ridge(&mut values, self.ridge);
        MetricTensor::new(values)
    }

    pub fn metric_jet(&self, derivative_step: f64) -> Result<MetricJet> {
        finite_difference_metric_jet(&self.coordinates()?, derivative_step, &|coordinates| {
            self.metric_at(coordinates)
        })
    }

    pub fn connection(&self, derivative_step: f64) -> Result<LeviCivitaConnection> {
        levi_civita_connection(&self.metric_jet(derivative_step)?)
    }

    /// Unlike `OccasionMetricField::laplace_nll_at` (which has a lightweight
    /// `evaluate_population_occasion_aware` objective-only evaluator to call), there is no
    /// lighter group-population objective evaluator yet, so this calls the full
    /// `population_group_laplace_nll_closure` and discards the gradient/Hessian — a known,
    /// documented cost (every dOFV draw pays a full closure evaluation), not a blocker; a lighter
    /// evaluator is a deferred follow-up if profiling shows it matters at production draw counts.
    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        let candidate = self.apply_coordinates(coordinates)?;
        let closure = mantra_information::population_group_laplace_nll_closure(
            &candidate,
            self.population,
            self.policy,
            self.logdet_step,
            None,
        )?;
        Ok(closure.objective)
    }

    pub fn natural_parameter_descriptors(&self) -> Result<Vec<GroupNaturalParameterDescriptor>> {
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
            });
        }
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
                });
            }
        }
        for i in 0..group.group_effect_ids.len() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("sigma_group_variance[{}]", group.group_effect_ids[i].0),
                        GroupNaturalParameterKind::SigmaGroupVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "sigma_group_covariance[{},{}]",
                            group.group_effect_ids[i].0, group.group_effect_ids[j].0
                        ),
                        GroupNaturalParameterKind::SigmaGroupCovariance,
                        false,
                    )
                };
                descriptors.push(GroupNaturalParameterDescriptor {
                    parameter,
                    coordinate_parameter: format!("sigma_group_log_cholesky_{i}_{j}"),
                    kind,
                    chart: "row_major_log_cholesky_to_sigma_group_lower_triangle".into(),
                    lower_bound: (i == j).then_some(0.0),
                    upper_bound: None,
                    percent_rse_meaningful: meaningful,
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
            });
        }
        Ok(descriptors)
    }

    pub fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        let candidate = self.apply_coordinates(coordinates)?;
        let p = candidate.fixed_parameter_ids.len();
        let o = candidate.omega_coordinate_dimension();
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

        let omega = SpdPoint::new(candidate.omega.clone())?;
        let (omega_values, omega_jacobian) =
            omega.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(omega_values);
        for (i, row) in omega_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + i][p + j] = *value;
            }
        }

        let sigma_group = SpdPoint::new(candidate.group_chain[0].sigma_group.clone())?;
        let (sigma_group_values, sigma_group_jacobian) =
            sigma_group.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(sigma_group_values);
        for (i, row) in sigma_group_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + o + i][p + o + j] = *value;
            }
        }

        for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled residual parameter");
            let index = p + o + t + offset;
            natural_values.push(parameter.value);
            jacobian[index][index] = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                _ => parameter.domain.coordinate_derivatives(parameter.value).0,
            };
        }

        let determinant = determinant(&jacobian);
        if !determinant.is_finite() || determinant.abs() <= f64::MIN_POSITIVE {
            return Err(MantraError::Numerical(
                "coordinate-to-natural Jacobian is singular or non-finite".into(),
            ));
        }
        Ok(ParameterPoint {
            coordinates: coordinates.to_vec(),
            natural_values,
            natural_jacobian: jacobian,
            log_abs_natural_jacobian_determinant: determinant.abs().ln(),
        })
    }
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
