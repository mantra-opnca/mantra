//! Minimal product-manifold charts used by the first fitting slice.

use mantra_model::cholesky;
use mantra_types::{MantraError, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpdPoint {
    pub matrix: Vec<Vec<f64>>,
}

impl SpdPoint {
    pub fn new(matrix: Vec<Vec<f64>>) -> Result<Self> {
        cholesky(&matrix)?;
        Ok(Self { matrix })
    }

    /// Log-Cholesky coordinates: diagonal entries are logged; strict lower entries are direct.
    pub fn coordinates(&self) -> Result<Vec<f64>> {
        let lower = cholesky(&self.matrix)?;
        let mut coordinates = Vec::new();
        for (i, row) in lower.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i + 1) {
                coordinates.push(if i == j { value.ln() } else { *value });
            }
        }
        Ok(coordinates)
    }

    pub fn from_coordinates(dimension: usize, coordinates: &[f64]) -> Result<Self> {
        if coordinates.len() != dimension * (dimension + 1) / 2 {
            return Err(MantraError::Validation(
                "SPD coordinate dimension mismatch".into(),
            ));
        }
        let mut lower = vec![vec![0.0; dimension]; dimension];
        let mut cursor = 0;
        for (i, row) in lower.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate().take(i + 1) {
                *value = if i == j {
                    coordinates[cursor].exp()
                } else {
                    coordinates[cursor]
                };
                cursor += 1;
            }
        }
        let mut matrix = vec![vec![0.0; dimension]; dimension];
        for i in 0..dimension {
            for j in 0..dimension {
                matrix[i][j] = (0..dimension).map(|k| lower[i][k] * lower[j][k]).sum();
            }
        }
        Self::new(matrix)
    }

    /// Natural-scale lower triangle of the SPD matrix and its Jacobian with respect to the
    /// point's row-major log-Cholesky coordinates.
    ///
    /// Rows follow the lower triangle of `matrix` (`(0,0), (1,0), (1,1), ...`); columns follow
    /// [`Self::coordinates`] in the same order. For `Omega = L L^T`, a coordinate attached to
    /// `L[i,j]` has derivative multiplier `L[i,i]` when `i == j` (because that coordinate is
    /// logarithmic) and `1` otherwise.
    pub fn natural_lower_triangle_and_coordinate_jacobian(
        &self,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let dimension = self.matrix.len();
        let lower = cholesky(&self.matrix)?;
        let coordinate_count = dimension * (dimension + 1) / 2;
        let mut coordinate_entries = Vec::with_capacity(coordinate_count);
        for i in 0..dimension {
            for j in 0..=i {
                coordinate_entries.push((i, j));
            }
        }

        let mut values = Vec::with_capacity(coordinate_count);
        let mut jacobian = Vec::with_capacity(coordinate_count);
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                let mut row = vec![0.0; coordinate_count];
                for (column, &(i, j)) in coordinate_entries.iter().enumerate() {
                    let multiplier = if i == j { lower[i][i] } else { 1.0 };
                    let left = if a == i { lower[b][j] } else { 0.0 };
                    let right = if b == i { lower[a][j] } else { 0.0 };
                    row[column] = multiplier * (left + right);
                }
                jacobian.push(row);
            }
        }
        Ok((values, jacobian))
    }

    /// Second derivative of each natural-scale lower-triangle entry `Omega[a][b]` with respect to
    /// two log-Cholesky coordinates — extends `natural_lower_triangle_and_coordinate_jacobian`'s
    /// first derivative one order further. Needed to exactly chain-rule a *Hessian* (not just a
    /// gradient) through the log-Cholesky reparametrization: `H_theta = J^T H_natural J +
    /// sum_row (df/d(natural_row)) * (this row's coordinate Hessian)`, the standard second-order
    /// chain rule under a nonlinear change of coordinates. Used by issue #25's exact population-
    /// level Omega curvature.
    ///
    /// Returns `(values, hessians)`: `values` matches
    /// `natural_lower_triangle_and_coordinate_jacobian`'s row order (`(0,0), (1,0), (1,1), ...`);
    /// `hessians[row]` is the `coordinate_count x coordinate_count` matrix
    /// `d²(values[row])/d(theta_c)/d(theta_e)` in the same column order as
    /// [`Self::coordinates`].
    #[allow(clippy::type_complexity)]
    pub fn natural_lower_triangle_second_coordinate_derivatives(
        &self,
    ) -> Result<(Vec<f64>, Vec<Vec<Vec<f64>>>)> {
        let dimension = self.matrix.len();
        let lower = cholesky(&self.matrix)?;
        let mut coordinate_entries = Vec::new();
        for i in 0..dimension {
            for j in 0..=i {
                coordinate_entries.push((i, j));
            }
        }
        let coordinate_count = coordinate_entries.len();

        let mut values = Vec::with_capacity(coordinate_count);
        let mut hessians = Vec::with_capacity(coordinate_count);
        for a in 0..dimension {
            for b in 0..=a {
                values.push(self.matrix[a][b]);
                let mut hessian = vec![vec![0.0; coordinate_count]; coordinate_count];
                for (c, &(i, j)) in coordinate_entries.iter().enumerate() {
                    // d(Omega[a][b])/d(theta_ij), reused from the first-derivative formula.
                    let multiplier_ij = if i == j { lower[i][i] } else { 1.0 };
                    for (e, &(k, l)) in coordinate_entries.iter().enumerate() {
                        let multiplier_kl = if k == l { lower[k][k] } else { 1.0 };
                        // d(multiplier_ij)/d(theta_kl): nonzero only when theta_ij is a diagonal
                        // (logarithmic) coordinate and theta_kl is that exact same coordinate —
                        // d(L[i][i])/d(theta_ii) = L[i][i].
                        let d_multiplier_ij = if i == j && k == i && l == i {
                            lower[i][i]
                        } else {
                            0.0
                        };
                        // d(L[b][j])/d(theta_kl) (resp. d(L[a][j])/d(theta_kl)) is nonzero only
                        // when theta_kl is exactly that entry's own coordinate.
                        let d_l_bj = if b == k && j == l { multiplier_kl } else { 0.0 };
                        let d_l_aj = if a == k && j == l { multiplier_kl } else { 0.0 };
                        hessian[c][e] = d_multiplier_ij
                            * ((if a == i { lower[b][j] } else { 0.0 })
                                + (if b == i { lower[a][j] } else { 0.0 }))
                            + multiplier_ij
                                * ((if a == i { d_l_bj } else { 0.0 })
                                    + (if b == i { d_l_aj } else { 0.0 }));
                    }
                }
                hessians.push(hessian);
            }
        }
        Ok((values, hessians))
    }

    pub fn retract_coordinates(&self, tangent: &[f64], step: f64) -> Result<Self> {
        let current = self.coordinates()?;
        if current.len() != tangent.len() || !step.is_finite() {
            return Err(MantraError::Validation("invalid SPD tangent step".into()));
        }
        let updated: Vec<f64> = current
            .iter()
            .zip(tangent)
            .map(|(x, v)| x + step * v)
            .collect();
        Self::from_coordinates(self.matrix.len(), &updated)
    }
}

/// Eigenvalues of a symmetric matrix via the classical cyclic Jacobi eigenvalue algorithm.
/// Used only for small (random-effect-block-sized) matrices, where robustness and auditability
/// matter far more than the asymptotic cost of a full off-diagonal sweep.
#[allow(clippy::needless_range_loop)]
pub fn symmetric_eigenvalues(matrix: &[Vec<f64>]) -> Result<Vec<f64>> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(
            "matrix must be non-empty and square".into(),
        ));
    }
    for (i, row) in matrix.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            if !value.is_finite() || (*value - matrix[j][i]).abs() > 1e-9 * value.abs().max(1.0) {
                return Err(MantraError::Validation(
                    "matrix must be finite and symmetric".into(),
                ));
            }
        }
    }
    let mut a = matrix.to_vec();
    for _ in 0..100 {
        let mut off_diagonal = 0.0;
        let (mut p, mut q, mut largest) = (0usize, 1usize, 0.0);
        for i in 0..n {
            for j in (i + 1)..n {
                off_diagonal += a[i][j] * a[i][j];
                if a[i][j].abs() > largest {
                    largest = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if off_diagonal.sqrt() < 1e-12 * n as f64 {
            break;
        }
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = theta.signum() / (theta.abs() + (1.0 + theta * theta).sqrt());
        let t = if theta == 0.0 { 1.0 } else { t };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for k in 0..n {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[p][k] = a[k][p];
                a[k][q] = s * akp + c * akq;
                a[q][k] = a[k][q];
            }
        }
    }
    Ok((0..n).map(|i| a[i][i]).collect())
}

/// Jacobian of the log-positive chart (`parameter = exp(log_coordinate)`) for a vector of
/// independent positive scalars, e.g. fixed effects or residual-error parameters: since
/// `d(exp(theta))/d(theta) = exp(theta) = parameter`, the Jacobian is diagonal with each entry
/// equal to that parameter's own natural-scale value. Makes explicit, and gives a single reusable
/// definition for, an identity `differentiated_individual_values` (mantra-model) already bakes
/// into its dual-number seeding and `expected_information_residual_log_positive_decomposition`
/// (mantra-information) currently leaves implicit inside a finite-difference stencil.
pub fn log_positive_coordinate_jacobian(values: &[f64]) -> Vec<f64> {
    values.to_vec()
}

pub fn log_retract(point: &[f64], tangent: &[f64], step: f64) -> Result<Vec<f64>> {
    if point.len() != tangent.len() || point.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(MantraError::Validation(
            "invalid positive-manifold point or tangent".into(),
        ));
    }
    Ok(point
        .iter()
        .zip(tangent)
        .map(|(x, v)| x.ln().mul_add(1.0, step * v).exp())
        .collect())
}

/// Jacobian of the scaled-logit chart (`parameter = lower + (upper - lower) / (1 + exp(-theta))`)
/// for a vector of independent bounded scalars: diagonal entries are
/// `(parameter - lower) * (upper - parameter) / (upper - lower)`.
pub fn bounded_coordinate_jacobian(values: &[f64], bounds: &[(f64, f64)]) -> Result<Vec<f64>> {
    if values.len() != bounds.len() {
        return Err(MantraError::Validation(
            "bounded coordinate dimension mismatch".into(),
        ));
    }
    let mut jac = Vec::with_capacity(values.len());
    for (&val, &(lower, upper)) in values.iter().zip(bounds) {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err(MantraError::Validation(
                "invalid bounds for bounded coordinate".into(),
            ));
        }
        if val <= lower || val >= upper {
            return Err(MantraError::Validation(format!(
                "value {val} outside open bounds ({lower}, {upper})"
            )));
        }
        jac.push((val - lower) * (upper - val) / (upper - lower));
    }
    Ok(jac)
}

/// Retracts along a tangent vector in unconstrained coordinate space for bounded parameters.
pub fn bounded_retract(
    point: &[f64],
    bounds: &[(f64, f64)],
    tangent: &[f64],
    step: f64,
) -> Result<Vec<f64>> {
    if point.len() != bounds.len() || point.len() != tangent.len() || !step.is_finite() {
        return Err(MantraError::Validation(
            "invalid bounded point, bounds, or tangent".into(),
        ));
    }
    let mut updated = Vec::with_capacity(point.len());
    for ((&val, &(lower, upper)), &v) in point.iter().zip(bounds).zip(tangent) {
        if !lower.is_finite() || !upper.is_finite() || lower >= upper {
            return Err(MantraError::Validation("invalid bounds".into()));
        }
        if val <= lower || val >= upper {
            return Err(MantraError::Validation(format!(
                "point value {val} outside open bounds ({lower}, {upper})"
            )));
        }
        let coord = ((val - lower) / (upper - val)).ln();
        let next_coord = coord + step * v;
        let s = if next_coord >= 0.0 {
            1.0 / (1.0 + (-next_coord).exp())
        } else {
            let e = next_coord.exp();
            e / (1.0 + e)
        };
        let eps = f64::EPSILON * (upper - lower);
        let next_val = (lower + (upper - lower) * s).clamp(lower + eps, upper - eps);
        updated.push(next_val);
    }
    Ok(updated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_reference::finite_difference_log_cholesky_omega_jacobian;

    #[test]
    fn bounded_coordinate_jacobian_and_retraction_remain_strictly_interior() {
        let bounds = [(0.0, 1.0), (10.0, 50.0)];
        let point = [0.5, 20.0];
        let jac = bounded_coordinate_jacobian(&point, &bounds).unwrap();
        assert!((jac[0] - 0.25).abs() < 1e-12);
        assert!((jac[1] - 7.5).abs() < 1e-12);

        let tangent = [100.0, -100.0];
        let retracted = bounded_retract(&point, &bounds, &tangent, 10.0).unwrap();
        assert!(retracted[0] > 0.0 && retracted[0] < 1.0);
        assert!(retracted[1] > 10.0 && retracted[1] < 50.0);
    }
    #[test]
    fn spd_coordinate_round_trip_and_retraction_remain_positive() {
        let point = SpdPoint::new(vec![vec![0.2, 0.05], vec![0.05, 0.3]]).unwrap();
        let coordinates = point.coordinates().unwrap();
        let rebuilt = SpdPoint::from_coordinates(2, &coordinates).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((point.matrix[i][j] - rebuilt.matrix[i][j]).abs() < 1e-12);
            }
        }
        assert!(point.retract_coordinates(&[0.1, -0.2, 0.1], 10.0).is_ok());
    }

    #[test]
    fn log_cholesky_to_natural_omega_jacobian_matches_formula_and_independent_oracle() {
        // L = [[a, 0], [b, c]], so lower(Omega) = [a^2, ab, b^2 + c^2].
        let (a, b, c) = (0.4_f64, -0.12_f64, 0.7_f64);
        let coordinates = vec![a.ln(), b, c.ln()];
        let point = SpdPoint::from_coordinates(2, &coordinates).unwrap();
        let (values, jacobian) = point
            .natural_lower_triangle_and_coordinate_jacobian()
            .unwrap();
        assert_eq!(values.len(), 3);
        for (actual, expected) in values.iter().zip([a * a, a * b, b * b + c * c]) {
            assert!((actual - expected).abs() < 1e-13);
        }
        let expected = [
            [2.0 * a * a, 0.0, 0.0],
            [a * b, a, 0.0],
            [0.0, 2.0 * b, 2.0 * c * c],
        ];
        for (row, expected_row) in jacobian.iter().zip(expected) {
            for (actual, expected) in row.iter().zip(expected_row) {
                assert!((actual - expected).abs() < 1e-13);
            }
        }

        // This independently finite-differenced oracle exercises a dense 3x3 factor so a
        // plausible implementation that only transforms diagonal variances cannot pass.
        for dense_coordinates in [
            vec![0.2_f64.ln(), 0.07, 0.8_f64.ln(), -0.03, 0.11, 1.4_f64.ln()],
            vec![0.02_f64.ln(), -0.4, 2.0_f64.ln(), 0.15, -1.2, 5.0_f64.ln()],
        ] {
            let dense = SpdPoint::from_coordinates(3, &dense_coordinates).unwrap();
            let (_, production) = dense
                .natural_lower_triangle_and_coordinate_jacobian()
                .unwrap();
            let reference =
                finite_difference_log_cholesky_omega_jacobian(3, &dense_coordinates, 1e-6).unwrap();
            for (production_row, reference_row) in production.iter().zip(reference) {
                for (actual, expected) in production_row.iter().zip(reference_row) {
                    let tolerance = 2e-8 * expected.abs().max(1.0);
                    assert!(
                        (actual - expected).abs() < tolerance,
                        "{actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn natural_lower_triangle_second_coordinate_derivatives_is_symmetric_and_matches_finite_differences(
    ) {
        let dimension = 3;
        let coordinates = vec![0.2_f64.ln(), 0.07, 0.8_f64.ln(), -0.03, 0.11, 1.4_f64.ln()];
        let point = SpdPoint::from_coordinates(dimension, &coordinates).unwrap();
        let (values, hessians) = point
            .natural_lower_triangle_second_coordinate_derivatives()
            .unwrap();
        let mut rows = Vec::new();
        for a in 0..dimension {
            for b in 0..=a {
                rows.push((a, b));
            }
        }
        assert_eq!(rows.len(), values.len());
        let n = coordinates.len();

        let entry_value = |row: usize, coords: &[f64]| -> f64 {
            let (a, b) = rows[row];
            SpdPoint::from_coordinates(dimension, coords)
                .unwrap()
                .matrix[a][b]
        };

        for (row, hessian) in hessians.iter().enumerate() {
            // Symmetry (Clairaut) is a strong independent check on the derivation itself.
            for c in 0..n {
                for e in 0..n {
                    assert!(
                        (hessian[c][e] - hessian[e][c]).abs() < 1e-10,
                        "row {row}: hessian[{c}][{e}]={} != hessian[{e}][{c}]={}",
                        hessian[c][e],
                        hessian[e][c]
                    );
                }
            }
            for c in 0..n {
                let h = 1e-4;
                let mut plus = coordinates.clone();
                let mut minus = coordinates.clone();
                plus[c] += h;
                minus[c] -= h;
                let fd = (entry_value(row, &plus) - 2.0 * entry_value(row, &coordinates)
                    + entry_value(row, &minus))
                    / (h * h);
                assert!(
                    (hessian[c][c] - fd).abs() < 1e-3 * fd.abs().max(1.0),
                    "row {row} diag[{c}]: analytic={}, fd={fd}",
                    hessian[c][c]
                );
                for e in 0..c {
                    let he = 1e-4;
                    let mut pp = coordinates.clone();
                    let mut pm = coordinates.clone();
                    let mut mp = coordinates.clone();
                    let mut mm = coordinates.clone();
                    pp[c] += h;
                    pp[e] += he;
                    pm[c] += h;
                    pm[e] -= he;
                    mp[c] -= h;
                    mp[e] += he;
                    mm[c] -= h;
                    mm[e] -= he;
                    let fd_mixed =
                        (entry_value(row, &pp) - entry_value(row, &pm) - entry_value(row, &mp)
                            + entry_value(row, &mm))
                            / (4.0 * h * he);
                    assert!(
                        (hessian[c][e] - fd_mixed).abs() < 1e-3 * fd_mixed.abs().max(1.0),
                        "row {row} mixed[{c}][{e}]: analytic={}, fd={fd_mixed}",
                        hessian[c][e]
                    );
                }
            }
        }
    }

    #[test]
    fn log_positive_coordinate_jacobian_matches_finite_differences() {
        let values = vec![0.3_f64, 1.7, 0.05];
        let log_coordinates: Vec<f64> = values.iter().map(|v| v.ln()).collect();
        let jacobian = log_positive_coordinate_jacobian(&values);
        assert_eq!(jacobian, values);
        for i in 0..values.len() {
            let h = 1e-6;
            let mut plus = log_coordinates.clone();
            let mut minus = log_coordinates.clone();
            plus[i] += h;
            minus[i] -= h;
            let fd = (plus[i].exp() - minus[i].exp()) / (2.0 * h);
            assert!((jacobian[i] - fd).abs() < 1e-6, "index {i}");
        }
    }

    #[test]
    fn symmetric_eigenvalues_match_known_spectrum_and_diagonal_case() {
        let diagonal = vec![
            vec![2.0, 0.0, 0.0],
            vec![0.0, 5.0, 0.0],
            vec![0.0, 0.0, 9.0],
        ];
        let mut values = symmetric_eigenvalues(&diagonal).unwrap();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (value, expected) in values.iter().zip([2.0, 5.0, 9.0]) {
            assert!((value - expected).abs() < 1e-9);
        }

        // [[2,1],[1,2]] has eigenvalues 1 and 3.
        let coupled = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let mut values = symmetric_eigenvalues(&coupled).unwrap();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((values[0] - 1.0).abs() < 1e-9);
        assert!((values[1] - 3.0).abs() < 1e-9);

        assert!(symmetric_eigenvalues(&[vec![1.0, 2.0], vec![3.0, 4.0]]).is_err());
    }
}
