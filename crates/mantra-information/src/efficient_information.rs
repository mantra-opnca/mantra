//! The efficient information of a set of tested coordinates: the Schur complement
//! `I_tt - I_tn I_nn^-1 I_nt` of an information matrix against the remaining (nuisance)
//! coordinates, with the projection `B = I_tn I_nn^-1` that carries a score or a gradient across
//! the partition. The one dense copy the workspace uses: a design criterion's Schur-complement
//! treatment, the surface explorer's profiled metric and the score tests of [`crate::score_test`].
//!
//! The nuisance block is factored by `mantra_model::cholesky`, whose pivot test is relative to each
//! diagonal entry (issue #278), so the verdict does not depend on the units the matrix is written
//! in; a nuisance block that does not factor is a named `Numerical` error, never a ridge.

use mantra_engine::solve_cholesky;
use mantra_types::{MantraError, Result};

/// The partition of an information matrix and its Schur complement.
#[derive(Debug, Clone, PartialEq)]
pub struct EfficientInformation {
    /// Indices of the tested (interest) coordinates, in the order given.
    pub tested: Vec<usize>,
    /// Every other index, ascending.
    pub nuisance: Vec<usize>,
    /// `I_tt - I_tn I_nn^-1 I_nt`, symmetrized; `I_tt` when there is no nuisance coordinate.
    pub schur: Vec<Vec<f64>>,
    /// `B = I_tn I_nn^-1` (rows tested, columns nuisance); rows of length zero when there is no
    /// nuisance coordinate.
    pub projection: Vec<Vec<f64>>,
}

impl EfficientInformation {
    /// `x_t - B x_n` of a vector over every coordinate (an efficient score from a full score).
    pub fn project(&self, full: &[f64]) -> Vec<f64> {
        self.tested
            .iter()
            .zip(&self.projection)
            .map(|(&t, row)| {
                full[t]
                    - row
                        .iter()
                        .zip(&self.nuisance)
                        .map(|(b, &n)| b * full[n])
                        .sum::<f64>()
            })
            .collect()
    }
}

/// The efficient information of `tested` within the square matrix `full`, whose entries are read
/// symmetrized (`(a_ij + a_ji) / 2`).
pub fn efficient_information(full: &[Vec<f64>], tested: &[usize]) -> Result<EfficientInformation> {
    let dimension = full.len();
    if full.iter().any(|row| row.len() != dimension) {
        return Err(MantraError::Validation(
            "an efficient information needs a square matrix".into(),
        ));
    }
    if tested.is_empty() {
        return Err(MantraError::Validation(
            "an efficient information needs at least one tested coordinate".into(),
        ));
    }
    for (position, &index) in tested.iter().enumerate() {
        if index >= dimension {
            return Err(MantraError::Validation(format!(
                "tested coordinate {index} is outside the {dimension}x{dimension} matrix"
            )));
        }
        if tested[..position].contains(&index) {
            return Err(MantraError::Validation(format!(
                "tested coordinate {index} is repeated"
            )));
        }
    }
    let entry = |i: usize, j: usize| 0.5 * (full[i][j] + full[j][i]);
    let nuisance: Vec<usize> = (0..dimension).filter(|i| !tested.contains(i)).collect();
    let block = |rows: &[usize], columns: &[usize]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|&i| columns.iter().map(|&j| entry(i, j)).collect())
            .collect()
    };
    let mut schur = block(tested, tested);
    if nuisance.is_empty() {
        return Ok(EfficientInformation {
            projection: vec![Vec::new(); tested.len()],
            tested: tested.to_vec(),
            nuisance,
            schur,
        });
    }
    let factor = mantra_model::cholesky(&block(&nuisance, &nuisance)).map_err(|_| {
        MantraError::Numerical(
            "the nuisance block of the information is not numerically positive definite, so its \
             Schur complement is not defined"
                .into(),
        )
    })?;
    let cross = block(tested, &nuisance);
    let projection = cross
        .iter()
        .map(|row| solve_cholesky(&factor, row))
        .collect::<Result<Vec<_>>>()?;
    for (a, row_b) in projection.iter().enumerate() {
        for (c, row_cross) in cross.iter().enumerate() {
            let correction: f64 = row_b.iter().zip(row_cross).map(|(b, g)| b * g).sum();
            schur[a][c] -= correction;
        }
    }
    let unsymmetrized = schur.clone();
    for (a, row) in schur.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            *value = 0.5 * (unsymmetrized[a][c] + unsymmetrized[c][a]);
        }
    }
    Ok(EfficientInformation {
        tested: tested.to_vec(),
        nuisance,
        schur,
        projection,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Vec<Vec<f64>> {
        vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.2],
            vec![0.5, 0.2, 2.0],
        ]
    }

    #[test]
    fn the_schur_complement_inverts_to_the_tested_block_of_the_inverse() {
        // (A^-1)_tt = (A_tt - A_tn A_nn^-1 A_nt)^-1; for a 1x1 tested block, A^-1_00 = 1/S.
        let a = example();
        let s = efficient_information(&a, &[0]).unwrap();
        let det = 4.0 * (3.0 * 2.0 - 0.04) - 1.0 * (2.0 - 0.1) + 0.5 * (0.2 - 1.5);
        let inverse_00 = (3.0 * 2.0 - 0.04) / det;
        assert!((1.0 / s.schur[0][0] - inverse_00).abs() < 1e-14);
        assert_eq!(s.nuisance, vec![1, 2]);
    }

    #[test]
    fn the_verdict_and_value_scale_with_the_units() {
        // D A D has Schur complement D_t S D_t: a coordinate in units 2^20 apart changes nothing.
        let a = example();
        let d = [1.0, 2f64.powi(20), 2f64.powi(-20)];
        let scaled: Vec<Vec<f64>> = (0..3)
            .map(|i| (0..3).map(|j| d[i] * a[i][j] * d[j]).collect())
            .collect();
        let s = efficient_information(&a, &[0, 2]).unwrap();
        let t = efficient_information(&scaled, &[0, 2]).unwrap();
        for (i, &ti) in [0usize, 2].iter().enumerate() {
            for (j, &tj) in [0usize, 2].iter().enumerate() {
                let expected = d[ti] * s.schur[i][j] * d[tj];
                assert!((t.schur[i][j] / expected - 1.0).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn the_projection_removes_the_nuisance_direction_of_a_score() {
        // A score along the nuisance image `A[:, n] v` has a zero efficient part.
        let a = example();
        let s = efficient_information(&a, &[0]).unwrap();
        let v = [0.7, -1.3];
        let score: Vec<f64> = (0..3).map(|i| a[i][1] * v[0] + a[i][2] * v[1]).collect();
        assert!(s.project(&score)[0].abs() < 1e-14);
    }

    #[test]
    fn a_singular_nuisance_block_is_refused_by_name() {
        let a = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![0.0, 1.0, 1.0],
        ];
        let error = efficient_information(&a, &[0]).unwrap_err().to_string();
        assert!(error.contains("nuisance block"), "{error}");
        assert!(efficient_information(&a, &[0, 0]).is_err());
        assert!(efficient_information(&a, &[]).is_err());
    }
}
