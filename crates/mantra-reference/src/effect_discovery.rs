//! Independent oracle for the sparse-library proposal engine (issue #227). The production engine
//! solves centred, scaled normal equations by a Cholesky factor and takes its LASSO path from the
//! shared proximal Newton solver. This oracle shares no code with it: least squares is a
//! Householder QR of the weighted design with an explicit constant column, the thresholding
//! iteration's ridge is a set of augmented rows, and the LASSO is plain cyclic coordinate descent.
//! Only the definitions are shared:
//!
//! - a column's scale is its weighted standard deviation over the rows;
//! - a threshold or a penalty acts on the coefficients of the centred columns divided by their
//!   scales, the ridge on the diagonal of those columns' weighted second-moment matrix divided by
//!   the total weight;
//! - the LASSO minimizes `(1/2) sum w (y - z b)^2 / sum w + lambda sum |b|` in the same columns.

#![allow(clippy::needless_range_loop)]

/// `min ||A x - b||` by Householder reflections; none where a column has no pivot.
fn householder_least_squares(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let (m, n) = (a.len(), a.first().map_or(0, Vec::len));
    if m < n {
        return None;
    }
    let largest = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    for k in 0..n {
        let norm = (k..m).map(|i| a[i][k] * a[i][k]).sum::<f64>().sqrt();
        if norm <= 1e-12 * largest.max(f64::MIN_POSITIVE) {
            return None;
        }
        let alpha = if a[k][k] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (k..m).map(|i| a[i][k]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        for j in k..n {
            let dot: f64 = (k..m).map(|i| v[i - k] * a[i][j]).sum();
            for i in k..m {
                a[i][j] -= 2.0 * v[i - k] * dot / vv;
            }
        }
        let dot: f64 = (k..m).map(|i| v[i - k] * b[i]).sum();
        for i in k..m {
            b[i] -= 2.0 * v[i - k] * dot / vv;
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let tail: f64 = (k + 1..n).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - tail) / a[k][k];
    }
    Some(x)
}

/// Weighted least squares of `y` on a constant and `columns`: the constant, the coefficients and
/// the weighted residual sum of squares.
pub fn least_squares(
    columns: &[&[f64]],
    y: &[f64],
    weights: &[f64],
) -> Option<(f64, Vec<f64>, f64)> {
    let design: Vec<Vec<f64>> = (0..y.len())
        .map(|i| {
            let r = weights[i].sqrt();
            std::iter::once(r)
                .chain(columns.iter().map(|c| r * c[i]))
                .collect()
        })
        .collect();
    let rhs: Vec<f64> = (0..y.len()).map(|i| weights[i].sqrt() * y[i]).collect();
    let x = householder_least_squares(design, rhs)?;
    let rss = (0..y.len())
        .map(|i| {
            let fitted = x[0]
                + columns
                    .iter()
                    .zip(&x[1..])
                    .map(|(c, b)| b * c[i])
                    .sum::<f64>();
            weights[i] * (y[i] - fitted) * (y[i] - fitted)
        })
        .sum();
    Some((x[0], x[1..].to_vec(), rss))
}

/// Each column centred by its weighted mean and divided by its weighted standard deviation (or
/// left unscaled), with the scales.
fn standardized(columns: &[&[f64]], weights: &[f64], scaled: bool) -> (Vec<Vec<f64>>, Vec<f64>) {
    let total: f64 = weights.iter().sum();
    let mut out = Vec::new();
    let mut scales = Vec::new();
    for column in columns {
        let mean = column.iter().zip(weights).map(|(c, w)| c * w).sum::<f64>() / total;
        let variance = column
            .iter()
            .zip(weights)
            .map(|(c, w)| w * (c - mean) * (c - mean))
            .sum::<f64>()
            / total;
        let scale = if scaled { variance.sqrt() } else { 1.0 };
        out.push(column.iter().map(|c| (c - mean) / scale).collect());
        scales.push(scale);
    }
    (out, scales)
}

/// Sequentially thresholded least squares from every column: the support the iteration settles
/// on, or none where it has no solution or does not settle.
pub fn stlsq(
    columns: &[&[f64]],
    y: &[f64],
    weights: &[f64],
    scaled: bool,
    threshold: f64,
    ridge: f64,
    max_iterations: usize,
) -> Option<Vec<usize>> {
    let total: f64 = weights.iter().sum();
    let (z, _) = standardized(columns, weights, scaled);
    let y_mean = y.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total;
    let mut support: Vec<usize> = (0..columns.len()).collect();
    for _ in 0..max_iterations {
        if support.is_empty() {
            return Some(support);
        }
        // Rows sqrt(w / total) (z, y), then sqrt(ridge) e_a for each kept column.
        let mut design: Vec<Vec<f64>> = (0..y.len())
            .map(|i| {
                let r = (weights[i] / total).sqrt();
                support.iter().map(|&k| r * z[k][i]).collect()
            })
            .collect();
        let mut rhs: Vec<f64> = (0..y.len())
            .map(|i| (weights[i] / total).sqrt() * (y[i] - y_mean))
            .collect();
        for a in 0..support.len() {
            let mut row = vec![0.0; support.len()];
            row[a] = ridge.sqrt();
            design.push(row);
            rhs.push(0.0);
        }
        let b = householder_least_squares(design, rhs)?;
        let kept: Vec<usize> = support
            .iter()
            .zip(&b)
            .filter(|(_, b)| b.abs() >= threshold)
            .map(|(&k, _)| k)
            .collect();
        if kept == support {
            return Some(support);
        }
        support = kept;
    }
    None
}

/// The LASSO solution in the scaled, centred columns by cyclic coordinate descent.
pub fn lasso(
    columns: &[&[f64]],
    y: &[f64],
    weights: &[f64],
    scaled: bool,
    lambda: f64,
) -> Vec<f64> {
    let total: f64 = weights.iter().sum();
    let (z, _) = standardized(columns, weights, scaled);
    let y_mean = y.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total;
    let p = columns.len();
    let n = y.len();
    let mut b = vec![0.0; p];
    let mut residual: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    let curvature: Vec<f64> = (0..p)
        .map(|k| (0..n).map(|i| weights[i] * z[k][i] * z[k][i]).sum::<f64>() / total)
        .collect();
    for _ in 0..200_000 {
        let mut moved = 0.0_f64;
        for k in 0..p {
            let rho = (0..n)
                .map(|i| weights[i] * z[k][i] * (residual[i] + z[k][i] * b[k]))
                .sum::<f64>()
                / total;
            let next = rho.signum() * (rho.abs() - lambda).max(0.0) / curvature[k];
            if next != b[k] {
                for i in 0..n {
                    residual[i] += z[k][i] * (b[k] - next);
                }
                moved = moved.max((next - b[k]).abs());
                b[k] = next;
            }
        }
        if moved <= 1e-15 {
            break;
        }
    }
    b
}

/// The smallest penalty at which the LASSO solution is zero: the largest absolute weighted
/// moment of a scaled, centred column with the centred output.
pub fn lasso_largest_penalty(columns: &[&[f64]], y: &[f64], weights: &[f64], scaled: bool) -> f64 {
    let total: f64 = weights.iter().sum();
    let (z, _) = standardized(columns, weights, scaled);
    let y_mean = y.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>() / total;
    z.iter()
        .map(|column| {
            (0..y.len())
                .map(|i| weights[i] * column[i] * (y[i] - y_mean))
                .sum::<f64>()
                .abs()
                / total
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_squares_reproduces_an_exact_line_and_weights_move_an_inexact_one() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y: Vec<f64> = x.iter().map(|v| 2.0 - 3.0 * v).collect();
        let (a, b, rss) = least_squares(&[&x], &y, &[1.0; 4]).unwrap();
        assert!((a - 2.0).abs() < 1e-12 && (b[0] + 3.0).abs() < 1e-12 && rss < 1e-24);
        let bent = [0.0, 1.0, 2.0, 10.0];
        let (_, flat, _) = least_squares(&[&x], &bent, &[1.0; 4]).unwrap();
        let (_, down, _) = least_squares(&[&x], &bent, &[1.0, 1.0, 1.0, 1e-9]).unwrap();
        assert!((down[0] - 1.0).abs() < 1e-6 && flat[0] > 2.0);
    }

    #[test]
    fn lasso_is_zero_at_its_largest_penalty_and_soft_thresholds_one_column() {
        let x = [-1.0, 0.0, 1.0, 2.0];
        let y = [-2.0, 0.1, 2.0, 3.9];
        let w = [1.0; 4];
        let top = lasso_largest_penalty(&[&x], &y, &w, true);
        assert_eq!(lasso(&[&x], &y, &w, true, top), vec![0.0]);
        // One standardized column: b = sign(rho) (|rho| - lambda), rho the moment itself.
        let b = lasso(&[&x], &y, &w, true, 0.25 * top);
        assert!((b[0] - 0.75 * top).abs() < 1e-12);
    }
}
