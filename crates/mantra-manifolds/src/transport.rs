//! Vector transport on Riemannian manifolds.
//!
//! A vector transport `\mathcal{T}_{x \to y}` maps a tangent vector `\eta \in T_x \mathcal{M}`
//! to a tangent vector in `T_y \mathcal{M}` along a retraction path, satisfying linearity and
//! direction consistency. This module provides:
//! 1. Coordinate-space transport (identity in flat chart coordinates).
//! 2. Isometric Riemannian vector transport `\mathcal{T}(v) = L_{next}^{-T} L_k^T v` for metric
//!    Cholesky factors `G = L L^T`, which preserves Riemannian inner products to machine precision.

use mantra_types::{MantraError, Result};

/// Transports a coordinate-space tangent vector from iterate `x` to `y = R_x(v)`.
///
/// In an unconstrained coordinate chart where the retraction is affine addition
/// `\xi_{next} = \xi_k + step \cdot v`, the coordinate velocity of the retraction curve
/// is constant, and parallel transport in flat coordinates is the identity map.
#[inline]
pub fn transport_coordinate_tangent(tangent: &[f64]) -> Vec<f64> {
    tangent.to_vec()
}

/// Transports a tangent vector isometrically between two Riemannian tangent spaces
/// endowed with metrics `G_x = L_x L_x^T` and `G_y = L_y L_y^T`.
///
/// Computes `\mathcal{T}_{x \to y}(v) = L_y^{-T} (L_x^T v)`, which satisfies:
/// `\langle \mathcal{T}(u), \mathcal{T}(v) \rangle_{G_y} = \langle u, v \rangle_{G_x}`
/// to floating-point precision.
pub fn isometric_vector_transport(
    lower_x: &[Vec<f64>],
    lower_y: &[Vec<f64>],
    tangent: &[f64],
) -> Result<Vec<f64>> {
    let d = tangent.len();
    if lower_x.len() != d || lower_y.len() != d {
        return Err(MantraError::Validation(format!(
            "metric Cholesky factor dimension mismatch: tangent={d}, L_x={}, L_y={}",
            lower_x.len(),
            lower_y.len()
        )));
    }

    // Step 1: compute w = L_x^T v (upper triangular matrix-vector multiply)
    let mut w = vec![0.0; d];
    for i in 0..d {
        w[i] = (i..d).map(|j| lower_x[j][i] * tangent[j]).sum::<f64>();
    }

    // Step 2: solve L_y^T \eta = w by back-substitution
    let mut transported = vec![0.0; d];
    for i in (0..d).rev() {
        let diag = lower_y[i][i];
        // A Cholesky factor's diagonal is positive; how small it may be relative to the metric is
        // `mantra_model::cholesky`'s test, made where the factor was (issue #278).
        if !(diag.is_finite() && diag > 0.0) {
            return Err(MantraError::Validation(format!(
                "metric Cholesky diagonal at {i} is not positive: {diag}"
            )));
        }
        let off_diag: f64 = (i + 1..d).map(|j| lower_y[j][i] * transported[j]).sum();
        transported[i] = (w[i] - off_diag) / diag;
    }

    Ok(transported)
}

/// Evaluates Riemannian inner product `\langle u, v \rangle_G = u^T L L^T v = (L^T u)^T (L^T v)`.
pub fn riemannian_inner_product(lower: &[Vec<f64>], u: &[f64], v: &[f64]) -> Result<f64> {
    let d = u.len();
    if lower.len() != d || v.len() != d {
        return Err(MantraError::Validation(
            "dimension mismatch in inner product".into(),
        ));
    }
    let mut lt_u = vec![0.0; d];
    let mut lt_v = vec![0.0; d];
    for i in 0..d {
        lt_u[i] = (i..d).map(|j| lower[j][i] * u[j]).sum::<f64>();
        lt_v[i] = (i..d).map(|j| lower[j][i] * v[j]).sum::<f64>();
    }
    Ok((0..d).map(|i| lt_u[i] * lt_v[i]).sum())
}
