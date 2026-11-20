//! The one production symmetric eigensolver (issue #275), owned here beside `cholesky` so that
//! every crate reads the same one (issue #348; `mantra-manifolds` re-exports it).
//!
//! `symmetric_eigen` (values and vectors, used by `mantra-geometry` and `mantra-identifiability`)
//! and `symmetric_eigenvalues` (values only, used by the boundary diagnostics and the geodesic
//! metric check) are two entry points to the same largest-pivot Jacobi iteration. Both iterate to
//! a stated stop test ([`StopTest`]) and return an explicit error if the rotation cap is reached;
//! neither ever returns the diagonal of an unconverged matrix.

use mantra_types::math;
use mantra_types::{MantraError, Result};

/// Eigendecomposition of a symmetrized information matrix (issue #61 reuses it from
/// `mantra-identifiability` rather than re-implementing the solver).
///
/// `values` are in descending order and `vectors[k]` is the unit eigenvector of `values[k]`.
/// `symmetry_error` is the max asymmetry relative to the matrix scale before symmetrizing.
#[derive(Debug)]
pub struct EigenSystem {
    pub values: Vec<f64>,
    pub vectors: Vec<Vec<f64>>,
    pub symmetry_error: f64,
}

/// Rotations allowed before the iteration is declared not converged. A largest-pivot Jacobi
/// iteration took between `0.05 n^2` and `3 n^2` rotations at every size and kind of matrix
/// measured (n = 10 to 200), so the budget grows with the matrix and leaves a margin of more than
/// thirty. The cost is the pivot search, a full scan per rotation, so time grows as `n^4`: about
/// 0.07 s at n = 100 and 1.5 s at n = 200.
fn rotation_cap(n: usize) -> usize {
    100 * n * n
}

/// When the iteration is finished: what the largest remaining off-diagonal entry is held against.
#[derive(Clone, Copy)]
enum StopTest {
    /// At most `1e-14 * max(floor, max |a_ij|)` of the input. Every eigenvalue is then within
    /// about that of exact, which is an absolute statement: an eigenvalue smaller than `1e-14` of
    /// the largest entry is not resolved.
    LargestEntry { floor: f64 },
    /// At most `1e-14` of the smallest diagonal magnitude at that rotation, which is no larger
    /// than `sqrt(|a_pp a_qq|)` for any pair. This is the test under which Jacobi rotations
    /// resolve the small eigenvalues of a graded positive-definite matrix (a covariance whose
    /// variances differ by many orders of magnitude) relative to themselves: about `1e-9` at a
    /// condition number of `1e16` and `1e-6` at `1e24`, where the test against the largest entry
    /// stops with entries far larger than the small diagonals still in place and is wrong by tens
    /// of percent. Beyond about `1e26` the smallest eigenvalue is not resolved by either. The
    /// test is also independent of the scale of the matrix, and a singular matrix still ends:
    /// its off-diagonal entries converge quadratically to exact zeros.
    SmallestDiagonal,
}

/// Largest-pivot Jacobi iteration on the symmetrized input.
///
/// Each rotation zeroes the largest off-diagonal entry, and the iteration ends when that entry
/// passes `stop`. Reaching `max_rotations` first is an error, never a result. The eigenvalues do
/// not depend on `with_vectors`: the accumulated rotations are not read back by the iteration.
#[allow(clippy::needless_range_loop)]
fn jacobi(
    matrix: &[Vec<f64>],
    stop: StopTest,
    with_vectors: bool,
    max_rotations: usize,
) -> Result<EigenSystem> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(MantraError::Validation(
            "information matrix must be non-empty and square".into(),
        ));
    }
    if matrix.iter().flatten().any(|value| !value.is_finite()) {
        return Err(MantraError::Numerical(
            "information matrix contains non-finite values".into(),
        ));
    }
    let scale = matrix
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(match stop {
            StopTest::LargestEntry { floor } => floor,
            StopTest::SmallestDiagonal => 0.0,
        });
    let mut symmetry_error = 0.0_f64;
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            symmetry_error = symmetry_error.max((matrix[i][j] - matrix[j][i]).abs());
            a[i][j] = 0.5 * (matrix[i][j] + matrix[j][i]);
        }
    }
    if scale > 0.0 {
        symmetry_error /= scale;
    }
    let mut vectors = if with_vectors {
        let mut identity = vec![vec![0.0; n]; n];
        for (i, row) in identity.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        identity
    } else {
        Vec::new()
    };
    let entry_convergence = 1e-14 * scale;
    let mut converged = n == 1;
    for _ in 0..max_rotations {
        let mut p = 0;
        let mut q = 0;
        let mut largest = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, value) in row.iter().enumerate().skip(i + 1) {
                if value.abs() > largest {
                    largest = value.abs();
                    p = i;
                    q = j;
                }
            }
        }
        let convergence = match stop {
            StopTest::LargestEntry { .. } => entry_convergence,
            StopTest::SmallestDiagonal => {
                1e-14 * (0..n).map(|k| a[k][k].abs()).fold(f64::INFINITY, f64::min)
            }
        };
        if largest <= convergence {
            converged = true;
            break;
        }
        let angle = 0.5 * math::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
        let (s, c) = math::sin_cos(angle);
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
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
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for row in &mut vectors {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = c * vkp - s * vkq;
            row[q] = s * vkp + c * vkq;
        }
    }
    if !converged {
        return Err(MantraError::Numerical(
            "symmetric eigenanalysis did not converge".into(),
        ));
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|column| {
            (
                a[column][column],
                vectors.iter().map(|row| row[column]).collect(),
            )
        })
        .collect();
    pairs.sort_by(|left, right| right.0.total_cmp(&left.0));
    for (_, vector) in &mut pairs {
        let pivot = vector
            .iter()
            .enumerate()
            .max_by(|left, right| {
                left.1
                    .abs()
                    .total_cmp(&right.1.abs())
                    .then_with(|| right.0.cmp(&left.0))
            })
            .map(|(index, _)| index)
            .unwrap_or(0);
        if vector.get(pivot).is_some_and(|value| *value < 0.0) {
            for value in vector {
                *value = -*value;
            }
        }
    }
    Ok(EigenSystem {
        values: pairs.iter().map(|pair| pair.0).collect(),
        vectors: if with_vectors {
            pairs.into_iter().map(|pair| pair.1).collect()
        } else {
            Vec::new()
        },
        symmetry_error,
    })
}

/// Jacobi eigensolver for a square, finite matrix; the input is symmetrized first.
///
/// Converged when the largest off-diagonal entry is at most `1e-14 * max(1, max |a_ij|)`; the
/// floor of one is the convention the spectrum's rank tolerance is stated against. Not converging
/// within `100 n^2` rotations is a `Numerical` error.
pub fn symmetric_eigen(matrix: &[Vec<f64>]) -> Result<EigenSystem> {
    jacobi(
        matrix,
        StopTest::LargestEntry { floor: 1.0 },
        true,
        rotation_cap(matrix.len()),
    )
}

/// Eigenvalues of a finite symmetric matrix, in descending order.
///
/// The same largest-pivot Jacobi iteration as [`symmetric_eigen`], without the eigenvectors and
/// stopped against the diagonal instead of the largest entry (largest off-diagonal entry at most
/// `1e-14` of the smallest diagonal magnitude): the result does not depend on the scale of the
/// matrix, and the smallest eigenvalue of a covariance whose variances differ by many orders of
/// magnitude is resolved relative to itself, which is what a boundary diagnostic reads. An
/// asymmetric or non-finite input is a `Validation` error; not converging within `100 n^2`
/// rotations is a `Numerical` error (issue #275: this used to stop after 100 rotations and return
/// the unconverged diagonal).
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
    Ok(jacobi(matrix, StopTest::SmallestDiagonal, false, rotation_cap(n))?.values)
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    /// `a_ij = min(i, j)` (1-based): dense, positive definite, with the closed-form spectrum
    /// `1 / (4 sin^2((2k - 1) pi / (4n + 2)))`, `k = 1..n`. Its condition number grows as `n^2`.
    fn min_matrix(n: usize) -> Vec<Vec<f64>> {
        (1..=n)
            .map(|i| (1..=n).map(|j| i.min(j) as f64).collect())
            .collect()
    }

    fn min_matrix_spectrum(n: usize) -> Vec<f64> {
        let mut values: Vec<f64> = (1..=n)
            .map(|k| {
                let angle = (2 * k - 1) as f64 * std::f64::consts::PI / (4 * n + 2) as f64;
                1.0 / (4.0 * math::sin(angle).powi(2))
            })
            .collect();
        values.sort_by(|a, b| b.total_cmp(a));
        values
    }

    /// The second-difference matrix `tridiag(-1, 2, -1)`, spectrum `2 - 2 cos(k pi / (n + 1))`.
    fn second_difference_matrix(n: usize) -> Vec<Vec<f64>> {
        let mut matrix = vec![vec![0.0; n]; n];
        for i in 0..n {
            matrix[i][i] = 2.0;
            if i + 1 < n {
                matrix[i][i + 1] = -1.0;
                matrix[i + 1][i] = -1.0;
            }
        }
        matrix
    }

    /// `H D H` with `H = I - 2 v v^T / (v^T v)`: a dense symmetric matrix whose spectrum is `d`.
    fn householder_similarity(d: &[f64]) -> Vec<Vec<f64>> {
        let n = d.len();
        let v: Vec<f64> = (0..n).map(|i| 1.0 + 0.37 * i as f64).collect();
        let vv: f64 = v.iter().map(|x| x * x).sum();
        let h = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * v[i] * v[j] / vv;
        let mut matrix = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let value: f64 = (0..n).map(|k| h(i, k) * d[k] * h(k, j)).sum();
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        matrix
    }

    /// Deterministic dense positive-definite matrix `G G^T / n + 0.05 I` from a fixed linear
    /// congruential stream, the construction the issue measured the defect on.
    fn pseudo_random_spd(n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let g: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| next()).collect()).collect();
        let mut matrix = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in i..n {
                let value: f64 = (0..n).map(|k| g[i][k] * g[j][k]).sum::<f64>() / n as f64
                    + if i == j { 0.05 } else { 0.0 };
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        matrix
    }

    fn nalgebra_spectrum(matrix: &[Vec<f64>]) -> Vec<f64> {
        let n = matrix.len();
        let dense = nalgebra::DMatrix::from_fn(n, n, |i, j| matrix[i][j]);
        let mut values: Vec<f64> = dense
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .copied()
            .collect();
        values.sort_by(|a, b| b.total_cmp(a));
        values
    }

    fn assert_spectrum(actual: &[f64], expected: &[f64], relative_to_largest: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length");
        let largest = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        for (k, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= relative_to_largest * largest,
                "{label}: eigenvalue {k} is {a:e}, expected {e:e}"
            );
        }
    }

    #[test]
    fn symmetric_eigenvalues_match_known_spectrum_and_diagonal_case() {
        let diagonal = vec![
            vec![2.0, 0.0, 0.0],
            vec![0.0, 5.0, 0.0],
            vec![0.0, 0.0, 9.0],
        ];
        assert_eq!(
            symmetric_eigenvalues(&diagonal).unwrap(),
            vec![9.0, 5.0, 2.0]
        );

        // [[2,1],[1,2]] has eigenvalues 1 and 3.
        let coupled = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let values = symmetric_eigenvalues(&coupled).unwrap();
        assert!((values[0] - 3.0).abs() < 1e-12);
        assert!((values[1] - 1.0).abs() < 1e-12);

        assert!(symmetric_eigenvalues(&[vec![1.0, 2.0], vec![3.0, 4.0]]).is_err());
        assert!(symmetric_eigenvalues(&[]).is_err());
        assert!(symmetric_eigenvalues(&[vec![f64::NAN]]).is_err());
        assert_eq!(
            symmetric_eigenvalues(&[vec![0.0, 0.0], vec![0.0, 0.0]]).unwrap(),
            vec![0.0, 0.0]
        );
    }

    /// Issue #275: under the old 100-rotation cap the smallest eigenvalue of this matrix was wrong
    /// by 10% at n = 12 and by more than 100% beyond n = 16.
    #[test]
    fn min_matrix_spectrum_matches_closed_form_beyond_the_old_rotation_cap() {
        for n in [12, 16, 24, 40] {
            let values = symmetric_eigenvalues(&min_matrix(n)).unwrap();
            let expected = min_matrix_spectrum(n);
            assert_spectrum(&values, &expected, 1e-13, &format!("min matrix n={n}"));
            // The smallest eigenvalue is the one a boundary diagnostic reads; hold it to relative
            // accuracy in itself, not only relative to the largest.
            let (smallest, exact) = (values[n - 1], expected[n - 1]);
            assert!(
                ((smallest - exact) / exact).abs() < 1e-10,
                "n={n}: smallest eigenvalue {smallest:e}, expected {exact:e}"
            );
        }
    }

    #[test]
    fn second_difference_spectrum_matches_cosine_formula() {
        for n in [12, 20, 32] {
            let values = symmetric_eigenvalues(&second_difference_matrix(n)).unwrap();
            let mut expected: Vec<f64> = (1..=n)
                .map(|k| 2.0 - 2.0 * math::cos(k as f64 * std::f64::consts::PI / (n + 1) as f64))
                .collect();
            expected.sort_by(|a, b| b.total_cmp(a));
            assert_spectrum(
                &values,
                &expected,
                1e-13,
                &format!("second difference n={n}"),
            );
        }
    }

    #[test]
    fn householder_similarity_recovers_a_prescribed_ill_conditioned_spectrum() {
        // Condition number 1e8: the range a "near-singular" covariance diagnostic has to resolve.
        let n = 14;
        let d: Vec<f64> = (0..n)
            .map(|k| math::powf(10f64, -8.0 * k as f64 / (n - 1) as f64))
            .collect();
        let values = symmetric_eigenvalues(&householder_similarity(&d)).unwrap();
        assert_spectrum(&values, &d, 1e-13, "householder");
        let ratio = values[0] / values[n - 1];
        assert!(
            (ratio / 1e8 - 1.0).abs() < 1e-4,
            "condition number {ratio:e}"
        );
    }

    #[test]
    fn size_sweep_matches_an_independent_tridiagonal_qr_solver() {
        for n in 2..=40 {
            let matrix = pseudo_random_spd(n, 20260275 + n as u64);
            let values = symmetric_eigenvalues(&matrix).unwrap();
            assert_spectrum(
                &values,
                &nalgebra_spectrum(&matrix),
                1e-12,
                &format!("sweep n={n}"),
            );
        }
    }

    #[test]
    fn small_scale_matrix_keeps_relative_accuracy() {
        // Every entry is below 1e-16, so an absolute stop test accepts the matrix as it stands and
        // returns its diagonal (1, 2, ..., n times the scale) as the spectrum.
        let n = 12;
        let scale = 2f64.powi(-60);
        let matrix: Vec<Vec<f64>> = min_matrix(n)
            .into_iter()
            .map(|row| row.into_iter().map(|x| x * scale).collect())
            .collect();
        let values = symmetric_eigenvalues(&matrix).unwrap();
        let expected: Vec<f64> = min_matrix_spectrum(n).iter().map(|x| x * scale).collect();
        assert_spectrum(&values, &expected, 1e-13, "small scale");
    }

    #[test]
    fn reaching_the_rotation_cap_is_an_error_not_a_result() {
        // The issue's defect as a statement: 100 rotations do not diagonalize a 12x12.
        let matrix = min_matrix(12);
        let error = jacobi(&matrix, StopTest::SmallestDiagonal, false, 100).unwrap_err();
        assert!(
            matches!(&error, MantraError::Numerical(message) if message.contains("did not converge")),
            "{error}"
        );
        assert!(jacobi(&matrix, StopTest::SmallestDiagonal, false, rotation_cap(12)).is_ok());
    }

    /// The defect of issue #275 appeared at about 10x10 because the rotation budget did not grow
    /// with the matrix. These hold the solver to sizes ten and twenty times that: the closed-form
    /// spectra at n = 100 and 200, and a budget of `5 n^2` rotations, a twentieth of the cap. A
    /// largest-pivot Jacobi iteration needs between two and three `n^2` rotations at every size
    /// measured (n = 10 to 200, eight matrix families), so a convergence rate that degraded with
    /// size would fail here long before it reached the cap.
    #[test]
    fn hundred_and_two_hundred_dimensional_spectra_converge_well_inside_the_cap() {
        for n in [100, 200] {
            let matrix = min_matrix(n);
            let expected = min_matrix_spectrum(n);
            let values = jacobi(&matrix, StopTest::SmallestDiagonal, false, 5 * n * n)
                .unwrap()
                .values;
            assert_spectrum(&values, &expected, 1e-13, &format!("min matrix n={n}"));
            let (smallest, exact) = (values[n - 1], expected[n - 1]);
            assert!(
                ((smallest - exact) / exact).abs() < 1e-9,
                "n={n}: smallest eigenvalue {smallest:e}, expected {exact:e}"
            );
        }
    }

    #[test]
    fn hundred_dimensional_matrices_of_every_kind_match_an_independent_solver() {
        let n = 100;
        let budget = 5 * n * n;
        let second_difference = second_difference_matrix(n);
        let mut cosine: Vec<f64> = (1..=n)
            .map(|k| 2.0 - 2.0 * math::cos(k as f64 * std::f64::consts::PI / (n + 1) as f64))
            .collect();
        cosine.sort_by(|a, b| b.total_cmp(a));
        assert_spectrum(
            &jacobi(
                &second_difference,
                StopTest::SmallestDiagonal,
                false,
                budget,
            )
            .unwrap()
            .values,
            &cosine,
            1e-13,
            "second difference n=100",
        );

        // Condition number 1e12, geometric spectrum.
        let ill_conditioned: Vec<f64> = (0..n)
            .map(|k| math::powf(10f64, -12.0 * k as f64 / (n - 1) as f64))
            .collect();
        assert_spectrum(
            &jacobi(
                &householder_similarity(&ill_conditioned),
                StopTest::SmallestDiagonal,
                false,
                budget,
            )
            .unwrap()
            .values,
            &ill_conditioned,
            1e-13,
            "condition 1e12 n=100",
        );

        // Two clusters of fifty equal eigenvalues: the degenerate case for any eigensolver.
        let clustered: Vec<f64> = (0..n).map(|k| if k < n / 2 { 1.0 } else { 1e-3 }).collect();
        assert_spectrum(
            &jacobi(
                &householder_similarity(&clustered),
                StopTest::SmallestDiagonal,
                false,
                budget,
            )
            .unwrap()
            .values,
            &clustered,
            1e-13,
            "two clusters n=100",
        );

        // Dense random positive-definite matrices at unit, very large and very small scale, and
        // an indefinite one, against nalgebra's tridiagonal QR.
        let spd = pseudo_random_spd(n, 20260275);
        for scale in [1.0, 1e12, 1e-150] {
            let scaled: Vec<Vec<f64>> = spd
                .iter()
                .map(|row| row.iter().map(|x| x * scale).collect())
                .collect();
            assert_spectrum(
                &jacobi(&scaled, StopTest::SmallestDiagonal, false, budget)
                    .unwrap()
                    .values,
                &nalgebra_spectrum(&scaled),
                1e-12,
                &format!("random SPD n=100, scale {scale:e}"),
            );
        }
        let indefinite: Vec<Vec<f64>> = spd
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, x)| if i == j { x - 0.6 } else { *x })
                    .collect()
            })
            .collect();
        let values = jacobi(&indefinite, StopTest::SmallestDiagonal, false, budget)
            .unwrap()
            .values;
        assert!(values[0] > 0.0 && values[n - 1] < 0.0);
        assert_spectrum(
            &values,
            &nalgebra_spectrum(&indefinite),
            1e-12,
            "indefinite n=100",
        );
    }

    #[test]
    fn hundred_dimensional_eigenvectors_are_orthonormal_and_satisfy_the_eigen_equation() {
        let n = 100;
        let matrix = pseudo_random_spd(n, 20260277);
        let system = symmetric_eigen(&matrix).unwrap();
        assert_spectrum(
            &symmetric_eigenvalues(&matrix).unwrap(),
            &system.values,
            1e-13,
            "entry points n=100",
        );
        let largest = system.values[0];
        for (k, (value, vector)) in system.values.iter().zip(&system.vectors).enumerate() {
            let residual: f64 = matrix
                .iter()
                .zip(vector)
                .map(|(row, component)| {
                    let product: f64 = row.iter().zip(vector).map(|(a, b)| a * b).sum();
                    (product - value * component).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            assert!(
                residual < 1e-12 * largest,
                "pair {k}: residual {residual:e}"
            );
            for (other_index, other) in system.vectors.iter().enumerate().skip(k) {
                let dot: f64 = vector.iter().zip(other).map(|(a, b)| a * b).sum();
                let expected = f64::from(u8::from(other_index == k));
                assert!(
                    (dot - expected).abs() < 1e-12,
                    "vectors {k} and {other_index}: inner product {dot:e}"
                );
            }
        }
    }

    #[test]
    fn values_do_not_depend_on_the_vectors_and_the_entry_points_agree() {
        for n in [3, 7, 13] {
            let matrix = min_matrix(n);
            // Accumulating the vectors does not feed back into the iteration: same bits.
            for stop in [
                StopTest::SmallestDiagonal,
                StopTest::LargestEntry { floor: 1.0 },
            ] {
                assert_eq!(
                    jacobi(&matrix, stop, true, rotation_cap(n)).unwrap().values,
                    jacobi(&matrix, stop, false, rotation_cap(n))
                        .unwrap()
                        .values
                );
            }
            // The two entry points stop on different tests and agree to rounding.
            let system = symmetric_eigen(&matrix).unwrap();
            assert_spectrum(
                &symmetric_eigenvalues(&matrix).unwrap(),
                &system.values,
                1e-14,
                &format!("entry points n={n}"),
            );
            assert_eq!(system.vectors.len(), n);
            for (value, vector) in system.values.iter().zip(&system.vectors) {
                let residual: f64 = matrix
                    .iter()
                    .zip(vector)
                    .map(|(row, component)| {
                        let product: f64 = row.iter().zip(vector).map(|(a, b)| a * b).sum();
                        (product - value * component).powi(2)
                    })
                    .sum();
                assert!(residual.sqrt() < 1e-11 * system.values[0], "n={n}");
            }
        }
    }

    /// `D B D` with `B` a fixed well-conditioned matrix and `D` a grading of the scales: a
    /// covariance whose standard deviations differ by `grade` from one coordinate to the next.
    /// With eigenvalues separated by `grade^2`, the smallest is `det / e2` to a relative
    /// `grade^2` (`e2` the sum of the principal 2x2 minors), and both are products that keep
    /// their relative accuracy however graded the matrix is.
    fn graded_3x3(grade: f64) -> (Vec<Vec<f64>>, f64) {
        let b = [[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]];
        let d = [1.0, grade, grade * grade];
        let matrix: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| d[i] * b[i][j] * d[j]).collect())
            .collect();
        let minor = |i: usize, j: usize| b[i][i] * b[j][j] - b[i][j] * b[j][i];
        let det_b = b[0][0] * minor(1, 2) - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
        let det = det_b * (d[0] * d[1] * d[2]).powi(2);
        let e2 = minor(0, 1) * (d[0] * d[1]).powi(2)
            + minor(0, 2) * (d[0] * d[2]).powi(2)
            + minor(1, 2) * (d[1] * d[2]).powi(2);
        (matrix, det / e2)
    }

    /// The smallest eigenvalue of a graded covariance, relative to itself. A stop test against
    /// the largest entry ends this iteration with entries many orders larger than the small
    /// diagonals still off the diagonal, and returns a smallest eigenvalue wrong by tens of
    /// percent from a condition number of about `1e16`; that is what the first version of this
    /// solver did, and what moved a committed diagnostic of an Omega of condition `8e24` from
    /// `4.179e-2` (exact) to `4.382e-2`.
    #[test]
    fn graded_covariance_keeps_the_relative_accuracy_of_its_smallest_eigenvalue() {
        for (grade, tolerance) in [(1e-2, 1e-12), (1e-4, 1e-9), (1e-6, 1e-5)] {
            let (matrix, smallest) = graded_3x3(grade);
            let values = symmetric_eigenvalues(&matrix).unwrap();
            let error = ((values[2] - smallest) / smallest).abs();
            // The reference itself is exact only to a relative `grade^2`.
            assert!(
                error < tolerance + 4.0 * grade * grade,
                "grade {grade:e} (condition about {:e}): smallest eigenvalue {:e}, expected \
{smallest:e}, relative error {error:e}",
                grade.powi(-4),
                values[2]
            );
            assert!(values[2] > 0.0);
        }
        // The control: the same matrix under the test against the largest entry.
        let (matrix, smallest) = graded_3x3(1e-6);
        let by_entry = jacobi(&matrix, StopTest::LargestEntry { floor: 0.0 }, false, 900)
            .unwrap()
            .values;
        assert!(
            ((by_entry[2] - smallest) / smallest).abs() > 1e-2,
            "the largest-entry stop test was expected to lose this eigenvalue"
        );
    }

    #[test]
    fn singular_and_structurally_awkward_matrices_still_converge() {
        // Rank one, 12x12: eleven exact zeros in the spectrum.
        let u: Vec<f64> = (0..12).map(|i| 0.3 + 0.17 * i as f64).collect();
        let rank_one: Vec<Vec<f64>> = u
            .iter()
            .map(|a| u.iter().map(|b| a * b).collect())
            .collect();
        let norm: f64 = u.iter().map(|x| x * x).sum();
        let values = symmetric_eigenvalues(&rank_one).unwrap();
        assert!((values[0] / norm - 1.0).abs() < 1e-13);
        assert!(values[1..].iter().all(|value| value.abs() < 1e-13 * norm));

        // Exactly singular, a zero diagonal, and one diagonal entry at the bottom of the range.
        assert_spectrum(
            &symmetric_eigenvalues(&[vec![1.0, 1.0], vec![1.0, 1.0]]).unwrap(),
            &[2.0, 0.0],
            1e-15,
            "singular 2x2",
        );
        assert_spectrum(
            &symmetric_eigenvalues(&[vec![0.0, 1.0], vec![1.0, 0.0]]).unwrap(),
            &[1.0, -1.0],
            1e-15,
            "zero diagonal",
        );
        let tiny_corner = vec![
            vec![3.2, 1.1, 0.4],
            vec![1.1, 0.9, 0.2],
            vec![0.4, 0.2, 1e-300],
        ];
        assert_spectrum(
            &symmetric_eigenvalues(&tiny_corner).unwrap(),
            &nalgebra_spectrum(&tiny_corner),
            1e-14,
            "one diagonal entry of 1e-300",
        );
    }
}
