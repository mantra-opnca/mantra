//! Metric tensors, Levi-Civita connections, and coordinate geodesics.
//!
//! These are deliberately model-independent numerical primitives. A caller supplies a declared
//! position-dependent metric field; this module never decides whether that field is expected
//! Fisher information, observed curvature, a pullback, or a regularized approximation.

use mantra_model::cholesky;
use mantra_types::math;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq)]
pub struct MetricTensor {
    values: Vec<Vec<f64>>,
    lower: Vec<Vec<f64>>,
}

impl MetricTensor {
    pub fn new(values: Vec<Vec<f64>>) -> Result<Self> {
        let n = values.len();
        if n == 0 || values.iter().any(|row| row.len() != n) {
            return Err(MantraError::Validation(
                "metric tensor must be a non-empty square matrix".into(),
            ));
        }
        let tensor_scale = values
            .iter()
            .flatten()
            .filter(|value| value.is_finite())
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        for (i, row) in values.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                if !value.is_finite() {
                    return Err(MantraError::Validation(
                        "metric tensor entries must be finite".into(),
                    ));
                }
                // Relative to the largest entry of the whole tensor: a Hessian-vector-product
                // operator assembles every entry with rounding noise proportional to the tensor's
                // scale, so a near-zero entry pair differs by that noise, not by its own size.
                let scale = value.abs().max(values[j][i].abs()).max(tensor_scale);
                if (*value - values[j][i]).abs() > 1e-12 * scale {
                    return Err(MantraError::Validation(format!(
                        "metric tensor must be symmetric: entry ({i}, {j}) is {value} but \
({j}, {i}) is {}",
                        values[j][i]
                    )));
                }
            }
        }
        let lower = cholesky(&values)
            .map_err(|_| MantraError::Numerical("metric tensor is not positive definite".into()))?;
        Ok(Self { values, lower })
    }

    pub fn dimension(&self) -> usize {
        self.values.len()
    }

    pub fn values(&self) -> &[Vec<f64>] {
        &self.values
    }

    pub fn cholesky_lower(&self) -> &[Vec<f64>] {
        &self.lower
    }

    pub fn log_determinant(&self) -> f64 {
        2.0 * self
            .lower
            .iter()
            .enumerate()
            .map(|(i, row)| math::ln(row[i]))
            .sum::<f64>()
    }

    /// Solves `G x = rhs` using the stored Cholesky factorization.
    pub fn inverse_action(&self, rhs: &[f64]) -> Result<Vec<f64>> {
        let n = self.dimension();
        if rhs.len() != n {
            return Err(MantraError::Validation(
                "metric inverse-action dimension mismatch".into(),
            ));
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let prior = (0..i).map(|j| self.lower[i][j] * y[j]).sum::<f64>();
            y[i] = (rhs[i] - prior) / self.lower[i][i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let later = (i + 1..n).map(|j| self.lower[j][i] * x[j]).sum::<f64>();
            x[i] = (y[i] - later) / self.lower[i][i];
        }
        Ok(x)
    }

    /// Maps `z ~ N(0, I)` to a tangent vector with covariance `G^-1`.
    pub fn whiten_standard_normal(&self, z: &[f64]) -> Result<Vec<f64>> {
        let n = self.dimension();
        if z.len() != n {
            return Err(MantraError::Validation(
                "metric whitening dimension mismatch".into(),
            ));
        }
        let mut v = vec![0.0; n];
        for i in (0..n).rev() {
            let later = (i + 1..n).map(|j| self.lower[j][i] * v[j]).sum::<f64>();
            v[i] = (z[i] - later) / self.lower[i][i];
        }
        Ok(v)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MetricJet {
    pub metric: MetricTensor,
    /// `derivatives[a][i][j] = partial_a G_ij` in the declared coordinate chart.
    pub derivatives: Vec<Vec<Vec<f64>>>,
    pub coordinate_step: f64,
}

impl MetricJet {
    pub fn new(
        metric: MetricTensor,
        derivatives: Vec<Vec<Vec<f64>>>,
        coordinate_step: f64,
    ) -> Result<Self> {
        let n = metric.dimension();
        if !coordinate_step.is_finite() || coordinate_step <= 0.0 {
            return Err(MantraError::Validation(
                "metric-derivative coordinate step must be finite and positive".into(),
            ));
        }
        if derivatives.len() != n
            || derivatives
                .iter()
                .any(|matrix| matrix.len() != n || matrix.iter().any(|row| row.len() != n))
        {
            return Err(MantraError::Validation(
                "metric derivative tensor dimension mismatch".into(),
            ));
        }
        if derivatives
            .iter()
            .flatten()
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err(MantraError::Validation(
                "metric derivative entries must be finite".into(),
            ));
        }
        Ok(Self {
            metric,
            derivatives,
            coordinate_step,
        })
    }
}

pub fn finite_difference_metric_jet<F>(
    coordinates: &[f64],
    coordinate_step: f64,
    metric_at: &F,
) -> Result<MetricJet>
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    if !coordinate_step.is_finite() || coordinate_step <= 0.0 {
        return Err(MantraError::Validation(
            "metric-derivative coordinate step must be finite and positive".into(),
        ));
    }
    let metric = metric_at(coordinates)?;
    let n = coordinates.len();
    if metric.dimension() != n {
        return Err(MantraError::Validation(
            "metric field dimension does not match coordinates".into(),
        ));
    }
    let mut derivatives = vec![vec![vec![0.0; n]; n]; n];
    for a in 0..n {
        let scale = coordinates[a].abs().max(1.0);
        let h = coordinate_step * scale;
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[a] += h;
        minus[a] -= h;
        let gp = metric_at(&plus)?;
        let gm = metric_at(&minus)?;
        if gp.dimension() != n || gm.dimension() != n {
            return Err(MantraError::Validation(
                "metric field changed dimension under perturbation".into(),
            ));
        }
        for (i, row) in derivatives[a].iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = (gp.values()[i][j] - gm.values()[i][j]) / (2.0 * h);
            }
        }
    }
    MetricJet::new(metric, derivatives, coordinate_step)
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeviCivitaConnection {
    /// `coefficients[k][i][j] = Gamma^k_ij`.
    pub coefficients: Vec<Vec<Vec<f64>>>,
}

#[allow(clippy::needless_range_loop)]
pub fn levi_civita_connection(jet: &MetricJet) -> Result<LeviCivitaConnection> {
    let n = jet.metric.dimension();
    let mut coefficients = vec![vec![vec![0.0; n]; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut covector = vec![0.0; n];
            for l in 0..n {
                covector[l] = 0.5
                    * (jet.derivatives[i][l][j] + jet.derivatives[j][l][i]
                        - jet.derivatives[l][i][j]);
            }
            let raised = jet.metric.inverse_action(&covector)?;
            for k in 0..n {
                coefficients[k][i][j] = raised[k];
            }
        }
    }
    Ok(LeviCivitaConnection { coefficients })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeodesicConfig {
    pub integration_steps: usize,
    pub metric_derivative_step: f64,
}

impl Default for GeodesicConfig {
    fn default() -> Self {
        Self {
            integration_steps: 16,
            metric_derivative_step: 1e-4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeodesicResult {
    pub coordinates: Vec<f64>,
    pub velocity: Vec<f64>,
    pub integration_steps: usize,
    pub metric_derivative_step: f64,
}

pub(crate) fn geodesic_rhs<F>(state: &[f64], n: usize, step: f64, metric_at: &F) -> Result<Vec<f64>>
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    let x = &state[..n];
    let velocity = &state[n..];
    let connection = levi_civita_connection(&finite_difference_metric_jet(x, step, metric_at)?)?;
    let mut rhs = vec![0.0; 2 * n];
    rhs[..n].copy_from_slice(velocity);
    for k in 0..n {
        let mut acceleration = 0.0;
        for i in 0..n {
            for j in 0..n {
                acceleration -= connection.coefficients[k][i][j] * velocity[i] * velocity[j];
            }
        }
        rhs[n + k] = acceleration;
    }
    Ok(rhs)
}

pub(crate) fn add_scaled(state: &[f64], direction: &[f64], scale: f64) -> Vec<f64> {
    state
        .iter()
        .zip(direction)
        .map(|(value, delta)| value + scale * delta)
        .collect()
}

/// Integrates the coordinate geodesic equation to unit affine time using fixed-step RK4.
pub fn exponential_map<F>(
    coordinates: &[f64],
    tangent: &[f64],
    config: GeodesicConfig,
    metric_at: F,
) -> Result<GeodesicResult>
where
    F: Fn(&[f64]) -> Result<MetricTensor>,
{
    let n = coordinates.len();
    if n == 0 || tangent.len() != n {
        return Err(MantraError::Validation(
            "geodesic coordinate/tangent dimension mismatch".into(),
        ));
    }
    if config.integration_steps == 0
        || !config.metric_derivative_step.is_finite()
        || config.metric_derivative_step <= 0.0
        || coordinates.iter().chain(tangent).any(|x| !x.is_finite())
    {
        return Err(MantraError::Validation(
            "invalid geodesic integration configuration or state".into(),
        ));
    }
    let mut state = Vec::with_capacity(2 * n);
    state.extend_from_slice(coordinates);
    state.extend_from_slice(tangent);
    let dt = 1.0 / config.integration_steps as f64;
    for _ in 0..config.integration_steps {
        let k1 = geodesic_rhs(&state, n, config.metric_derivative_step, &metric_at)?;
        let k2 = geodesic_rhs(
            &add_scaled(&state, &k1, 0.5 * dt),
            n,
            config.metric_derivative_step,
            &metric_at,
        )?;
        let k3 = geodesic_rhs(
            &add_scaled(&state, &k2, 0.5 * dt),
            n,
            config.metric_derivative_step,
            &metric_at,
        )?;
        let k4 = geodesic_rhs(
            &add_scaled(&state, &k3, dt),
            n,
            config.metric_derivative_step,
            &metric_at,
        )?;
        for index in 0..state.len() {
            state[index] += dt * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]) / 6.0;
            if !state[index].is_finite() {
                return Err(MantraError::Numerical(
                    "geodesic integration produced a non-finite state".into(),
                ));
            }
        }
    }
    Ok(GeodesicResult {
        coordinates: state[..n].to_vec(),
        velocity: state[n..].to_vec(),
        integration_steps: config.integration_steps,
        metric_derivative_step: config.metric_derivative_step,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn symmetry_tolerance_follows_the_tensor_scale_not_the_entry_size() {
        // Rounding noise on a near-zero off-diagonal pair of a large-scale tensor is accepted ...
        let noisy = vec![
            vec![40.0, 3.4e-12, 0.0],
            vec![1.6e-12, 25.0, 0.0],
            vec![0.0, 0.0, 9.0],
        ];
        assert!(MetricTensor::new(noisy).is_ok());
        // ... a genuine asymmetry of the same tensor is not, and the error names the entries.
        let skewed = vec![
            vec![40.0, 1.0e-3, 0.0],
            vec![0.0, 25.0, 0.0],
            vec![0.0, 0.0, 9.0],
        ];
        let message = MetricTensor::new(skewed).unwrap_err().to_string();
        assert!(
            message.contains("must be symmetric: entry (0, 1)"),
            "{message}"
        );
    }
    use super::*;

    #[test]
    fn whitening_has_exact_mahalanobis_identity() {
        let metric = MetricTensor::new(vec![vec![4.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let z = vec![0.7, -1.2];
        let v = metric.whiten_standard_normal(&z).unwrap();
        let gv: Vec<f64> = metric
            .values()
            .iter()
            .map(|row| row.iter().zip(&v).map(|(a, b)| a * b).sum())
            .collect();
        let mahalanobis: f64 = v.iter().zip(gv).map(|(a, b)| a * b).sum();
        let radius: f64 = z.iter().map(|x| x * x).sum();
        assert!((mahalanobis - radius).abs() < 1e-12);
    }

    #[test]
    fn constant_metric_has_zero_connection_and_affine_geodesic() {
        let field = |_x: &[f64]| MetricTensor::new(vec![vec![2.0, 0.2], vec![0.2, 1.0]]);
        let x = vec![1.0, -2.0];
        let v = vec![0.3, 0.7];
        let jet = finite_difference_metric_jet(&x, 1e-4, &field).unwrap();
        let connection = levi_civita_connection(&jet).unwrap();
        assert!(connection
            .coefficients
            .iter()
            .flatten()
            .flatten()
            .all(|gamma| gamma.abs() < 1e-12));
        let result = exponential_map(&x, &v, GeodesicConfig::default(), field).unwrap();
        assert!((result.coordinates[0] - 1.3).abs() < 1e-12);
        assert!((result.coordinates[1] + 1.3).abs() < 1e-12);
    }

    #[test]
    fn one_dimensional_exponential_metric_matches_analytic_geodesic() {
        // g(x)=exp(2x), Gamma=1, and exp_x(v)=x+ln(1+v) for v>-1.
        let field = |x: &[f64]| MetricTensor::new(vec![vec![math::exp(2.0 * x[0])]]);
        let x = vec![0.2];
        let v = vec![0.4];
        let result = exponential_map(
            &x,
            &v,
            GeodesicConfig {
                integration_steps: 64,
                metric_derivative_step: 1e-5,
            },
            field,
        )
        .unwrap();
        let expected = x[0] + math::ln_1p(v[0]);
        assert!((result.coordinates[0] - expected).abs() < 2e-8);
    }

    #[test]
    fn connection_is_symmetric_in_lower_indices() {
        let field = |x: &[f64]| {
            MetricTensor::new(vec![
                vec![1.0 + math::exp(x[0]), 0.0],
                vec![0.0, 1.0 + math::exp(x[1])],
            ])
        };
        let jet = finite_difference_metric_jet(&[0.2, -0.3], 1e-5, &field).unwrap();
        let connection = levi_civita_connection(&jet).unwrap();
        for k in 0..2 {
            for i in 0..2 {
                for j in 0..2 {
                    assert!(
                        (connection.coefficients[k][i][j] - connection.coefficients[k][j][i]).abs()
                            < 1e-12
                    );
                }
            }
        }
        // Levi-Civita metric compatibility: partial_a g_ij = Gamma^k_ai g_kj + Gamma^k_aj g_ik.
        for a in 0..2 {
            for i in 0..2 {
                for j in 0..2 {
                    let reconstructed: f64 = (0..2)
                        .map(|k| {
                            connection.coefficients[k][a][i] * jet.metric.values()[k][j]
                                + connection.coefficients[k][a][j] * jet.metric.values()[i][k]
                        })
                        .sum();
                    assert!((jet.derivatives[a][i][j] - reconstructed).abs() < 1e-10);
                }
            }
        }
    }
}
