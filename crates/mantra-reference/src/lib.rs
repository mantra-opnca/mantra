//! Independent closed-form reference functions used only by validation.

pub fn one_compartment_iv_bolus(dose: f64, cl: f64, v: f64, time: f64) -> f64 {
    dose / v * (-cl / v * time).exp()
}

pub fn one_compartment_oral(dose: f64, cl: f64, v: f64, ka: f64, time: f64) -> f64 {
    let k = cl / v;
    if (ka - k).abs() < 1e-10 {
        dose / v * ka * time * (-k * time).exp()
    } else {
        dose / v * ka / (ka - k) * ((-k * time).exp() - (-ka * time).exp())
    }
}

/// Independent closed-form eigenvalues for a real symmetric 2x2 matrix.
pub fn symmetric_2x2_eigenvalues(a: f64, b: f64, d: f64) -> [f64; 2] {
    let center = 0.5 * (a + d);
    let radius = (0.25 * (a - d).powi(2) + b.powi(2)).sqrt();
    [center + radius, center - radius]
}

/// Independent finite-difference reference for the Jacobian from row-major log-Cholesky
/// coordinates to the row-major natural lower triangle of `Omega = L L^T`.
///
/// This intentionally reconstructs and multiplies `L` locally rather than sharing the
/// production transformation in `mantra-manifolds`.
pub fn finite_difference_log_cholesky_omega_jacobian(
    dimension: usize,
    coordinates: &[f64],
    step: f64,
) -> std::result::Result<Vec<Vec<f64>>, String> {
    let expected = dimension * (dimension + 1) / 2;
    if dimension == 0 || coordinates.len() != expected || !step.is_finite() || step <= 0.0 {
        return Err("invalid log-Cholesky finite-difference request".into());
    }
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err("log-Cholesky coordinates must be finite".into());
    }

    let mut jacobian = vec![vec![0.0; expected]; expected];
    for column in 0..expected {
        let mut plus = coordinates.to_vec();
        let mut minus = coordinates.to_vec();
        plus[column] += step;
        minus[column] -= step;
        let plus_values = reference_omega_lower_triangle(dimension, &plus);
        let minus_values = reference_omega_lower_triangle(dimension, &minus);
        for row in 0..expected {
            jacobian[row][column] = (plus_values[row] - minus_values[row]) / (2.0 * step);
        }
    }
    Ok(jacobian)
}

fn reference_omega_lower_triangle(dimension: usize, coordinates: &[f64]) -> Vec<f64> {
    let mut lower = vec![vec![0.0; dimension]; dimension];
    let mut cursor = 0;
    for (i, row) in lower.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate().take(i + 1) {
            *entry = if i == j {
                coordinates[cursor].exp()
            } else {
                coordinates[cursor]
            };
            cursor += 1;
        }
    }
    let mut result = Vec::with_capacity(coordinates.len());
    for i in 0..dimension {
        for j in 0..=i {
            result.push((0..=j).map(|k| lower[i][k] * lower[j][k]).sum());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oral_is_zero_at_zero() {
        assert_eq!(one_compartment_oral(100.0, 4.0, 20.0, 1.2, 0.0), 0.0);
    }

    #[test]
    fn symmetric_eigenvalues_match_diagonal_case() {
        assert_eq!(symmetric_2x2_eigenvalues(5.0, 0.0, 2.0), [5.0, 2.0]);
    }
}
