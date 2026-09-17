//! Experimental metric-field and uncertainty primitives for issue #39.
//!
//! This module is public only so the checked-in validation executable can exercise it. It is not
//! part of MANTRA's supported API surface and deliberately does not alter the simulation report.

use mantra_data::SegmentedPopulation;
use mantra_engine::{diagnostics::standard_normal_quantile, evaluate_population, KeyedRng};
use mantra_information::{
    expected_fim_eta_zero, expected_information_omega_log_cholesky,
    expected_information_residual_log_positive,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_manifolds::{
    finite_difference_metric_jet, levi_civita_connection, LeviCivitaConnection, MetricJet,
    MetricTensor, SpdPoint,
};
use mantra_model::{ExecutableModelPlan, ParameterDomain, RuntimePolicy};
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentalMetricKind {
    ExpectedBlockProduct,
    ObservedLaplaceHessian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NaturalParameterKind {
    FixedReal,
    FixedPositive,
    FixedBounded,
    ResidualScale,
    OmegaVariance,
    OmegaCovariance,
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
            Ok(shifted.ln())
        } else {
            Ok((shifted.powf(lambda) - 1.0) / lambda)
        }
    }

    pub fn inverse(self, value: f64) -> Result<f64> {
        let Some(lambda) = self.lambda else {
            return Ok(value);
        };
        let shifted = if lambda.abs() < 1e-5 {
            value.exp()
        } else {
            let base = lambda * value + 1.0;
            if !base.is_finite() || base <= 0.0 {
                return Err(MantraError::Validation(
                    "Box-Cox inverse is outside its real-valued support".into(),
                ));
            }
            base.powf(1.0 / lambda)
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
        Ok((lambda - 1.0) * shifted.ln())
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
    finite_difference_step: f64,
    ridge: f64,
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
            ridge,
        })
    }

    /// Coordinate order is fixed effects, residual parameters, then Omega log-Cholesky entries,
    /// matching the exact population closure's typed information report.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let mut values = self.model.fixed_log_coordinates();
        values.extend(self.model.residual_log_coordinates());
        values.extend(SpdPoint::new(self.model.omega.clone())?.coordinates()?);
        Ok(values)
    }

    pub fn parameter_names(&self) -> Result<Vec<String>> {
        let (_, hessian) = population_laplace_nll_implicit_function_theorem_closure(
            self.model,
            self.population,
            self.policy,
        )?;
        Ok(hessian.information.parameters)
    }

    pub fn provenance(&self) -> ExperimentalMetricProvenance {
        match self.kind {
            ExperimentalMetricKind::ExpectedBlockProduct => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: "none: optimization-style metric evaluated around a LaplaceContinuous fit".into(),
                expectation: "blockwise expected information: fixed effects at eta=0; Omega and residual at conditional eta modes".into(),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "heterogeneous by declared block provider; no claim of a single exact marginal Fisher metric".into(),
                block_treatment: "block diagonal across fixed, residual, and Omega; within-block dense".into(),
                ridge: self.ridge,
            },
            ExperimentalMetricKind::ObservedLaplaceHessian => ExperimentalMetricProvenance {
                kind: self.kind,
                objective: "LaplaceContinuous".into(),
                expectation: "none: realized-data observed Hessian".into(),
                chart: "declared fixed-effect domain charts; residual log-positive; Omega log-Cholesky".into(),
                random_effect_treatment: "conditional eta modes profiled per subject; Laplace log-determinant included exactly".into(),
                block_treatment: "full dense cross-block curvature".into(),
                ridge: self.ridge,
            },
        }
    }

    pub fn apply_coordinates(&self, coordinates: &[f64]) -> Result<ExecutableModelPlan> {
        let p = self.model.fixed_log_coordinates().len();
        let r = self.model.residual_log_coordinates().len();
        let o = self.model.eta_dimension() * (self.model.eta_dimension() + 1) / 2;
        if coordinates.len() != p + r + o {
            return Err(MantraError::Validation(format!(
                "population metric coordinate dimension mismatch: expected {}, got {}",
                p + r + o,
                coordinates.len()
            )));
        }
        let with_fixed = self.model.with_fixed_log_coordinates(&coordinates[..p])?;
        let with_residual = with_fixed.with_residual_log_coordinates(&coordinates[p..p + r])?;
        let omega =
            SpdPoint::from_coordinates(self.model.eta_dimension(), &coordinates[p + r..p + r + o])?;
        with_residual.with_omega(&omega.matrix)
    }

    pub fn metric_at(&self, coordinates: &[f64]) -> Result<MetricTensor> {
        let candidate = self.apply_coordinates(coordinates)?;
        let mut values = match self.kind {
            ExperimentalMetricKind::ObservedLaplaceHessian => {
                population_laplace_nll_implicit_function_theorem_closure(
                    &candidate,
                    self.population,
                    self.policy,
                )?
                .1
                .information
                .values
            }
            ExperimentalMetricKind::ExpectedBlockProduct => {
                let fixed = expected_fim_eta_zero(
                    &candidate,
                    self.population,
                    self.finite_difference_step,
                    self.policy.generic_ode_solver,
                )?
                .values;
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
                block_diagonal(&[fixed, residual, omega])
            }
        };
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

    pub fn laplace_nll_at(&self, coordinates: &[f64]) -> Result<f64> {
        evaluate_population(
            &self.apply_coordinates(coordinates)?,
            self.population,
            self.policy,
        )?
        .objective_value()
    }

    pub fn natural_parameter_descriptors(&self) -> Result<Vec<NaturalParameterDescriptor>> {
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
                    ParameterDomain::Nonnegative => {
                        return Err(MantraError::Unsupported(format!(
                            "fixed parameter {} has no supported continuous chart",
                            id.0
                        )));
                    }
                };
            descriptors.push(NaturalParameterDescriptor {
                parameter: id.0.clone(),
                coordinate_parameter: format!("coordinate_{}", id.0),
                kind,
                chart,
                lower_bound,
                upper_bound,
                percent_rse_meaningful,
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
            });
        }
        for i in 0..self.model.eta_dimension() {
            for j in 0..=i {
                let (parameter, kind, meaningful) = if i == j {
                    (
                        format!("omega_variance[{}]", self.model.eta_ids[i].0),
                        NaturalParameterKind::OmegaVariance,
                        true,
                    )
                } else {
                    (
                        format!(
                            "omega_covariance[{},{}]",
                            self.model.eta_ids[i].0, self.model.eta_ids[j].0
                        ),
                        NaturalParameterKind::OmegaCovariance,
                        false,
                    )
                };
                descriptors.push(NaturalParameterDescriptor {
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
        Ok(descriptors)
    }

    pub fn parameter_point_at(&self, coordinates: &[f64]) -> Result<ParameterPoint> {
        let candidate = self.apply_coordinates(coordinates)?;
        let p = candidate.fixed_parameter_ids.len();
        let r = candidate.residual_parameter_ids().len();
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
        for (offset, id) in candidate.residual_parameter_ids().iter().enumerate() {
            let parameter = candidate
                .model
                .parameters
                .iter()
                .find(|parameter| parameter.id == *id)
                .expect("compiled residual parameter");
            let index = p + offset;
            natural_values.push(parameter.value);
            jacobian[index][index] = match parameter.domain {
                ParameterDomain::Positive | ParameterDomain::Nonnegative => parameter.value,
                _ => parameter.domain.coordinate_derivatives(parameter.value).0,
            };
        }
        let omega = SpdPoint::new(candidate.omega.clone())?;
        let (omega_values, omega_jacobian) =
            omega.natural_lower_triangle_and_coordinate_jacobian()?;
        natural_values.extend(omega_values);
        for (i, row) in omega_jacobian.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                jacobian[p + r + i][p + r + j] = *value;
            }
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

    #[allow(clippy::needless_range_loop)] // symmetric lower-triangle reconstruction needs two indices
    pub fn coordinates_from_natural_values(&self, natural_values: &[f64]) -> Result<Vec<f64>> {
        let p = self.model.fixed_parameter_ids.len();
        let residual_ids = self.model.residual_parameter_ids();
        let r = residual_ids.len();
        let o = self.model.eta_dimension() * (self.model.eta_dimension() + 1) / 2;
        if natural_values.len() != p + r + o {
            return Err(MantraError::Validation(format!(
                "natural parameter dimension mismatch: expected {}, got {}",
                p + r + o,
                natural_values.len()
            )));
        }
        let mut coordinates = Vec::with_capacity(natural_values.len());
        for (id, value) in self
            .model
            .fixed_parameter_ids
            .iter()
            .zip(&natural_values[..p])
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
        for (id, value) in residual_ids.iter().zip(&natural_values[p..p + r]) {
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
                    value.ln()
                }
                _ => parameter.domain.to_coordinate(*value)?,
            });
        }
        let mut omega = vec![vec![0.0; self.model.eta_dimension()]; self.model.eta_dimension()];
        let mut cursor = p + r;
        for i in 0..self.model.eta_dimension() {
            for j in 0..=i {
                omega[i][j] = natural_values[cursor];
                omega[j][i] = natural_values[cursor];
                cursor += 1;
            }
        }
        coordinates.extend(SpdPoint::new(omega)?.coordinates()?);
        Ok(coordinates)
    }
}

/// Diagonally loads a metric's values by `ridge * |diagonal value|.max(1.0)` in place — shared by
/// [`PopulationMetricField::metric_at`] and `OccasionMetricField::metric_at`
/// (`geometric_uncertainty_occasion.rs`), a pure extraction with no behavior change.
pub(crate) fn apply_relative_ridge(values: &mut [Vec<f64>], ridge: f64) {
    for (i, row) in values.iter_mut().enumerate() {
        row[i] += ridge * row[i].abs().max(1.0);
    }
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

fn block_diagonal(blocks: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let dimension: usize = blocks.iter().map(Vec::len).sum();
    let mut result = vec![vec![0.0; dimension]; dimension];
    let mut offset = 0;
    for block in blocks {
        for i in 0..block.len() {
            for j in 0..block.len() {
                result[offset + i][offset + j] = block[i][j];
            }
        }
        offset += block.len();
    }
    result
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

fn empirical_quantile(values: &[f64], probability: f64) -> f64 {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let position = probability * (ordered.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    ordered[lower] + (position - lower as f64) * (ordered[upper] - ordered[lower])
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

pub fn normalize_log_weights(log_weights: &[f64]) -> Result<(Vec<f64>, f64)> {
    if log_weights.is_empty() || log_weights.iter().any(|value| !value.is_finite()) {
        return Err(MantraError::Validation(
            "SIR log weights must be non-empty and finite".into(),
        ));
    }
    let maximum = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let shifted: Vec<f64> = log_weights
        .iter()
        .map(|value| (value - maximum).exp())
        .collect();
    let total: f64 = shifted.iter().sum();
    let normalized: Vec<f64> = shifted.iter().map(|value| value / total).collect();
    let ess = 1.0 / normalized.iter().map(|weight| weight * weight).sum::<f64>();
    Ok((normalized, ess))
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

    #[test]
    fn mixed_domain_natural_map_round_trips_and_jacobian_matches_differences() {
        let model = load_model_package(include_bytes!(
            "../../../validation/geometric_uncertainty/fixtures/mixed_domain_initial.model.json"
        ))
        .unwrap()
        .package
        .compile()
        .unwrap();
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
        let descriptors = field.natural_parameter_descriptors().unwrap();
        assert_eq!(descriptors[0].kind, NaturalParameterKind::FixedReal);
        assert_eq!(descriptors[2].kind, NaturalParameterKind::FixedBounded);
        assert!(!descriptors[0].percent_rse_meaningful);
        assert!(!descriptors[2].percent_rse_meaningful);
    }
}
