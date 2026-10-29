//! Small dense helpers for a prior's own matrices (a factor has a handful of coordinates).

/// `(L L^T)^-1` from a lower Cholesky factor `L`: `L^-T L^-1`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn inverse_from_lower(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    let mut inverse_lower = vec![vec![0.0; n]; n];
    for column in 0..n {
        for row in column..n {
            let mut sum = if row == column { 1.0 } else { 0.0 };
            for k in column..row {
                sum -= lower[row][k] * inverse_lower[k][column];
            }
            inverse_lower[row][column] = sum / lower[row][row];
        }
    }
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            out[i][j] = (i.max(j)..n)
                .map(|k| inverse_lower[k][i] * inverse_lower[k][j])
                .sum();
        }
    }
    out
}
