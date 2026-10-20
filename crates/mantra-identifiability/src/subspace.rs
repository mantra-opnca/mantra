//! Principal angles between subspaces (issue #61, stage 2).
//!
//! With repeated or clustered eigenvalues an individual eigenvector is not unique, so robustness
//! across evaluation points is compared as *subspaces*: for orthonormal bases `A` and `B` the
//! cosines of the principal angles are the singular values of `A^T B`, obtained here as the
//! square roots of the eigenvalues of `(A^T B)^T (A^T B)` by the shared Jacobi solver.

use mantra_geometry::symmetric_eigen;
use mantra_types::math;
use mantra_types::Result;

/// Principal angles (radians, ascending) between the spans of two orthonormal families of vectors.
/// Returns `min(a.len(), b.len())` angles; an empty family has no angles.
pub fn principal_angles(a: &[Vec<f64>], b: &[Vec<f64>]) -> Result<Vec<f64>> {
    let k = a.len().min(b.len());
    if k == 0 {
        return Ok(Vec::new());
    }
    // M = A^T B in the family-index basis: M[i][j] = <a_i, b_j>.
    let m: Vec<Vec<f64>> = a
        .iter()
        .map(|u| {
            b.iter()
                .map(|v| u.iter().zip(v).map(|(x, y)| x * y).sum())
                .collect()
        })
        .collect();
    // Use the smaller Gram matrix: eigenvalues of M M^T (a x a) or M^T M (b x b) agree on the
    // nonzero part, and the smaller one has exactly `k` of them.
    let gram: Vec<Vec<f64>> = if a.len() <= b.len() {
        (0..a.len())
            .map(|i| {
                (0..a.len())
                    .map(|j| m[i].iter().zip(&m[j]).map(|(x, y)| x * y).sum())
                    .collect()
            })
            .collect()
    } else {
        (0..b.len())
            .map(|i| {
                (0..b.len())
                    .map(|j| m.iter().map(|row| row[i] * row[j]).sum())
                    .collect()
            })
            .collect()
    };
    let eigen = symmetric_eigen(&gram)?;
    // squared cosines descending -> angles ascending
    Ok(eigen
        .values
        .iter()
        .map(|c2| math::acos(c2.clamp(0.0, 1.0).sqrt()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_between_two_lines_is_the_known_rotation() {
        let phi = 0.3_f64;
        let a = vec![vec![1.0, 0.0, 0.0]];
        let b = vec![vec![math::cos(phi), math::sin(phi), 0.0]];
        let angles = principal_angles(&a, &b).unwrap();
        assert_eq!(angles.len(), 1);
        assert!((angles[0] - phi).abs() < 1e-7, "{angles:?}");
    }

    #[test]
    fn identical_subspaces_have_zero_angles_under_any_basis_rotation() {
        let a = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let t = 0.7_f64;
        let b = vec![
            vec![math::cos(t), math::sin(t), 0.0],
            vec![-math::sin(t), math::cos(t), 0.0],
        ];
        let angles = principal_angles(&a, &b).unwrap();
        assert_eq!(angles.len(), 2);
        assert!(angles.iter().all(|x| x.abs() < 1e-6), "{angles:?}");
    }

    #[test]
    fn orthogonal_subspaces_have_right_angles_and_dimension_mismatch_uses_the_smaller() {
        let a = vec![vec![1.0, 0.0, 0.0]];
        let b = vec![vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
        let angles = principal_angles(&a, &b).unwrap();
        assert_eq!(angles.len(), 1);
        assert!((angles[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-7);
    }

    #[test]
    fn plane_against_a_line_inside_it_has_zero_angle() {
        let plane = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let line = vec![vec![s, s, 0.0]];
        let angles = principal_angles(&plane, &line).unwrap();
        assert!(angles[0].abs() < 1e-6, "{angles:?}");
    }
}
