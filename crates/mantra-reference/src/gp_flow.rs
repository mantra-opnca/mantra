//! Independent oracle for the shared-field variational study (issue #337): a finite-feature
//! Gaussian process written from its covariance, and the exact posterior and evidence of a linear
//! observation law with one global Gaussian field and Gaussian effects of each subject.
//!
//! Nothing here calls production. The process's covariance is `(k_s - k_0)' K^-1 (k_t - k_0)`
//! through this crate's Gauss-Jordan inverse, never through a feature vector, and the law's
//! moments come from the dense joint precision over every latent number and from the dense
//! covariance of every record, two routes that have to agree.
//!
//! ```text
//! y_i = o_i + Phi_i w + Z_i xi_i + e_i,   w ~ N(0, I),  xi_i ~ N(0, I),  e_i ~ N(0, s^2 I)
//! ```

#![allow(clippy::needless_range_loop)]

use crate::agq::{cholesky_lower, gauss_jordan_inverse};
use mantra_types::math;

type Matrix = Vec<Vec<f64>>;

/// The squared exponential and Matern 5/2 kernels of unit amplitude at distance `d` in length
/// scales, the second by its polynomial in `d`.
pub fn squared_exponential(d: f64) -> f64 {
    math::exp(-d * d / 2.0)
}

pub fn matern52(d: f64) -> f64 {
    let d = d.abs();
    (1.0 + 5f64.sqrt() * d + 5.0 * d * d / 3.0) * math::exp(-(5f64.sqrt()) * d)
}

/// The covariance between `s` and `t` of the finite-feature process, anchored at `s0` where given.
pub fn finite_feature_covariance(
    kernel: impl Fn(f64, f64) -> f64,
    inducing: &[f64],
    anchor: Option<f64>,
    s: f64,
    t: f64,
) -> f64 {
    let gram: Matrix = (inducing.iter())
        .map(|a| inducing.iter().map(|b| kernel(*a, *b)).collect())
        .collect();
    let inverse = gauss_jordan_inverse(&gram);
    let column = |at: f64| -> Vec<f64> {
        (inducing.iter())
            .map(|z| kernel(*z, at) - anchor.map_or(0.0, |s0| kernel(*z, s0)))
            .collect()
    };
    let (a, b) = (column(s), column(t));
    let mut out = 0.0;
    for i in 0..inducing.len() {
        for j in 0..inducing.len() {
            out += a[i] * inverse[i][j] * b[j];
        }
    }
    out
}

/// One subject of the linear law.
#[derive(Debug, Clone)]
pub struct FieldSubject {
    /// `y - o`.
    pub residual: Vec<f64>,
    /// `Phi_i`, a row per record.
    pub field: Matrix,
    /// `Z_i`, a row per record.
    pub effects: Matrix,
}

/// The exact joint posterior over `[w; xi_1; ...; xi_N]` and `-ln p(y)`.
#[derive(Debug, Clone)]
pub struct FieldPosteriorReference {
    pub mean: Vec<f64>,
    pub covariance: Matrix,
    pub precision: Matrix,
    pub negative_log_evidence: f64,
}

/// The lower factor of a positive definite matrix: a field's whitened coordinates are stated in
/// the kernel matrix's.
pub fn lower_factor(a: &Matrix) -> Matrix {
    cholesky_lower(a).expect("a positive definite matrix")
}

fn log_determinant(a: &Matrix) -> f64 {
    let lower = lower_factor(a);
    (0..a.len()).map(|i| 2.0 * math::ln(lower[i][i])).sum()
}

fn sub(a: &Matrix, rows: std::ops::Range<usize>) -> Matrix {
    a[rows.clone()]
        .iter()
        .map(|r| r[rows.clone()].to_vec())
        .collect()
}

/// Every record's row over the whole latent vector.
fn stacked(subjects: &[FieldSubject]) -> (Matrix, Vec<f64>) {
    let m = subjects[0].field[0].len();
    let q = subjects[0].effects[0].len();
    let width = m + q * subjects.len();
    let (mut rows, mut y) = (Vec::new(), Vec::new());
    for (i, s) in subjects.iter().enumerate() {
        for (j, value) in s.residual.iter().enumerate() {
            let mut row = vec![0.0; width];
            row[..m].copy_from_slice(&s.field[j]);
            row[m + i * q..m + (i + 1) * q].copy_from_slice(&s.effects[j]);
            rows.push(row);
            y.push(*value);
        }
    }
    (rows, y)
}

pub fn linear_field_posterior(subjects: &[FieldSubject], sigma2: f64) -> FieldPosteriorReference {
    let (rows, y) = stacked(subjects);
    let width = rows[0].len();
    let mut precision = vec![vec![0.0; width]; width];
    let mut right = vec![0.0; width];
    for (row, value) in rows.iter().zip(&y) {
        for a in 0..width {
            right[a] += row[a] * value / sigma2;
            for b in 0..width {
                precision[a][b] += row[a] * row[b] / sigma2;
            }
        }
    }
    for a in 0..width {
        precision[a][a] += 1.0;
    }
    let covariance = gauss_jordan_inverse(&precision);
    let mean = (0..width)
        .map(|a| (0..width).map(|b| covariance[a][b] * right[b]).sum())
        .collect();
    // The evidence from the records' own covariance.
    let n = y.len();
    let marginal: Matrix = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| {
                    let shared: f64 = rows[a].iter().zip(&rows[b]).map(|(u, v)| u * v).sum();
                    shared + if a == b { sigma2 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let inverse = gauss_jordan_inverse(&marginal);
    let mut quadratic = 0.0;
    for a in 0..n {
        for b in 0..n {
            quadratic += y[a] * inverse[a][b] * y[b];
        }
    }
    let negative_log_evidence = 0.5
        * (quadratic
            + log_determinant(&marginal)
            + n as f64 * math::ln(2.0 * std::f64::consts::PI));
    FieldPosteriorReference {
        mean,
        covariance,
        precision,
        negative_log_evidence,
    }
}

/// How far the best bound with the field and every subject's effects independent lies above
/// `-ln p(y)`: `KL(q || p)` at the block mean field, whose blocks have the precision's own diagonal
/// blocks.
pub fn mean_field_gap(posterior: &FieldPosteriorReference, m: usize, q: usize) -> f64 {
    let width = posterior.mean.len();
    let mut blocks = log_determinant(&sub(&posterior.precision, 0..m));
    let mut at = m;
    while at < width {
        blocks += log_determinant(&sub(&posterior.precision, at..at + q));
        at += q;
    }
    0.5 * (blocks - log_determinant(&posterior.precision))
}

/// The information the records hold of `[w; lambda]` for a linear law with nuisance rows
/// `lambda_i`: conditional on the effects (`J' J / s^2`), or once each subject's effects are
/// integrated out (`J' (s^2 I + Z Z')^-1 J`); then of `w` alone, `lambda` profiled by a dense
/// inverse of the nuisance block.
pub fn linear_correction_information(
    subjects: &[FieldSubject],
    nuisance: &[Matrix],
    sigma2: f64,
    integrated: bool,
) -> Matrix {
    let m = subjects[0].field[0].len();
    let p = nuisance[0][0].len();
    let mut total = vec![vec![0.0; m + p]; m + p];
    for (s, extra) in subjects.iter().zip(nuisance) {
        let n = s.residual.len();
        let v: Matrix = (0..n)
            .map(|a| {
                (0..n)
                    .map(|b| {
                        let shared: f64 = (s.effects[a].iter().zip(&s.effects[b]))
                            .map(|(u, v)| u * v)
                            .sum();
                        f64::from(integrated) * shared + if a == b { sigma2 } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let inverse = gauss_jordan_inverse(&v);
        let row = |j: usize, c: usize| {
            if c < m {
                s.field[j][c]
            } else {
                extra[j][c - m]
            }
        };
        for a in 0..m + p {
            for b in 0..m + p {
                for j in 0..n {
                    for l in 0..n {
                        total[a][b] += row(j, a) * inverse[j][l] * row(l, b);
                    }
                }
            }
        }
    }
    let block: Matrix = total[m..].iter().map(|r| r[m..].to_vec()).collect();
    let inverse = gauss_jordan_inverse(&block);
    (0..m)
        .map(|a| {
            (0..m)
                .map(|b| {
                    let mut out = total[a][b];
                    for c in 0..p {
                        for d in 0..p {
                            out -= total[a][m + c] * inverse[c][d] * total[m + d][b];
                        }
                    }
                    out
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One record, one field coefficient, one effect: every number by hand.
    #[test]
    fn one_record_is_the_closed_form() {
        let subject = FieldSubject {
            residual: vec![2.0],
            field: vec![vec![1.0]],
            effects: vec![vec![1.0]],
        };
        let found = linear_field_posterior(std::slice::from_ref(&subject), 1.0);
        // Var(y) = 3: each of w, xi and the error takes a third.
        assert!((found.mean[0] - 2.0 / 3.0).abs() < 1e-14);
        assert!((found.covariance[0][0] - 2.0 / 3.0).abs() < 1e-14);
        assert!((found.covariance[0][1] + 1.0 / 3.0).abs() < 1e-14);
        let expected = 0.5 * (4.0 / 3.0 + math::ln(3.0) + math::ln(2.0 * std::f64::consts::PI));
        assert!((found.negative_log_evidence - expected).abs() < 1e-14);
        // Precision [[2, 1], [1, 2]]: the gap is ln(4 / 3) / 2.
        assert!((mean_field_gap(&found, 1, 1) - 0.5 * math::ln(4.0 / 3.0)).abs() < 1e-14);
    }

    #[test]
    fn at_an_inducing_point_the_process_is_the_full_one() {
        let kernel = |s: f64, t: f64| 0.49 * matern52((s - t) / 1.3);
        let z = [0.0, 0.9, 2.1];
        let at = finite_feature_covariance(kernel, &z, None, 0.9, 2.1);
        assert!((at - kernel(0.9, 2.1)).abs() < 1e-14);
        assert_eq!(
            finite_feature_covariance(kernel, &z, Some(0.4), 0.4, 2.0),
            0.0
        );
    }
}
