//! Small dense helpers the assessment needs and the eigensolver in `mantra-geometry` does not
//! provide. The eigendecomposition itself is `mantra_geometry::symmetric_eigen`, not a copy.

/// Reduced row echelon form of `rows` (each of length `n`), pivoting left to right. Entries below
/// `tolerance` in magnitude are cleaned to zero. The leading coefficient of every returned row is
/// exactly one, so a null basis reads as a readable combination such as `log_CL + log_V`.
pub fn reduced_row_echelon(rows: &[Vec<f64>], n: usize, tolerance: f64) -> Vec<Vec<f64>> {
    let mut a: Vec<Vec<f64>> = rows.to_vec();
    let mut pivot_row = 0;
    for column in 0..n {
        if pivot_row >= a.len() {
            break;
        }
        let (best, magnitude) = (pivot_row..a.len()).map(|r| (r, a[r][column].abs())).fold(
            (pivot_row, 0.0_f64),
            |acc, cur| {
                if cur.1 > acc.1 {
                    cur
                } else {
                    acc
                }
            },
        );
        if magnitude <= tolerance {
            continue;
        }
        a.swap(pivot_row, best);
        let pivot = a[pivot_row][column];
        for value in a[pivot_row].iter_mut() {
            *value /= pivot;
        }
        let pivot_values = a[pivot_row].clone();
        for (r, row) in a.iter_mut().enumerate() {
            if r != pivot_row {
                let factor = row[column];
                if factor != 0.0 {
                    for (value, pivot_value) in row.iter_mut().zip(&pivot_values) {
                        *value -= factor * pivot_value;
                    }
                }
            }
        }
        pivot_row += 1;
    }
    a.truncate(pivot_row);
    for row in a.iter_mut() {
        for value in row.iter_mut() {
            if value.abs() < tolerance {
                *value = 0.0;
            }
        }
    }
    a
}

/// `trace(P M)` for `P = sum_k v_k v_k^T` over the supplied orthonormal vectors.
pub fn projected_trace(matrix: &[Vec<f64>], basis: &[&Vec<f64>]) -> f64 {
    basis
        .iter()
        .map(|vector| mantra_geometry::quadratic(matrix, vector))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rref_normalizes_a_scaled_null_vector() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let rows = vec![vec![s, s, 0.0]];
        let reduced = reduced_row_echelon(&rows, 3, 1e-8);
        assert_eq!(reduced, vec![vec![1.0, 1.0, 0.0]]);
    }

    #[test]
    fn rref_of_a_two_dimensional_span_is_unique_regardless_of_basis() {
        let a = vec![vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 1.0]];
        let rotated = vec![
            vec![0.6 * 1.0 + 0.8 * 0.0, 0.6 * 0.0 + 0.8 * 1.0, 1.4],
            vec![-0.8, 0.6, -0.2],
        ];
        let first = reduced_row_echelon(&a, 3, 1e-9);
        let second = reduced_row_echelon(&rotated, 3, 1e-9);
        for (x, y) in first.iter().flatten().zip(second.iter().flatten()) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn projected_trace_of_identity_is_the_dimension() {
        let identity = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let v = vec![1.0, 0.0];
        assert!((projected_trace(&identity, &[&v]) - 1.0).abs() < 1e-15);
    }
}
