//! The structure of a block-diagonal covariance on the log-Cholesky chart (issue #34).
//!
//! A covariance whose effects fall into groups with zero covariance between groups, under any
//! ordering of the effects, has a lower Cholesky factor that is exactly zero between groups too:
//! in `L_ij = (S_ij - sum_{k<j} L_ik L_jk) / L_jj` with `i` and `j` in different groups, `S_ij` is
//! zero and every product has one factor that is zero by induction (`k` is outside `i`'s group or
//! outside `j`'s), so `L_ij` is `0 / L_jj`, bit for bit. The product of the groups' log-Cholesky
//! charts is therefore the dense chart with the cross-group strict-lower coordinates held at zero,
//! and its derivatives are the dense ones restricted to the coordinates that are free. A
//! [`CholeskyPattern`] names those coordinates.

use mantra_types::{MantraError, Result};

/// The free entries of a lower Cholesky factor: every `(i, j)` with `j <= i` whose effects share a
/// group. Entries are in the dense chart's row-major order, `(0,0), (1,0), (1,1), ...`, so a
/// patterned coordinate vector is the dense one with the structural entries left out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CholeskyPattern {
    dimension: usize,
    group_of: Vec<usize>,
    entries: Vec<(usize, usize)>,
    dense_positions: Vec<usize>,
}

impl CholeskyPattern {
    /// Every lower entry free: the dense log-Cholesky chart.
    pub fn dense(dimension: usize) -> Self {
        Self::from_group_of(vec![0; dimension])
    }

    /// The pattern of a covariance whose effects fall into `groups`, a partition of
    /// `0..dimension`, with zero covariance between groups. A group need not be contiguous.
    pub fn block_diagonal(dimension: usize, groups: &[Vec<usize>]) -> Result<Self> {
        let mut group_of = vec![usize::MAX; dimension];
        for (group, members) in groups.iter().enumerate() {
            if members.is_empty() {
                return Err(MantraError::Validation(
                    "a block-diagonal covariance group cannot be empty".into(),
                ));
            }
            for &member in members {
                if member >= dimension {
                    return Err(MantraError::Validation(format!(
                        "block-diagonal covariance group names index {member}, outside a \
                         {dimension}-dimensional covariance"
                    )));
                }
                if group_of[member] != usize::MAX {
                    return Err(MantraError::Validation(format!(
                        "block-diagonal covariance groups name index {member} more than once"
                    )));
                }
                group_of[member] = group;
            }
        }
        if let Some(missing) = group_of.iter().position(|&group| group == usize::MAX) {
            return Err(MantraError::Validation(format!(
                "block-diagonal covariance groups do not cover index {missing}"
            )));
        }
        Ok(Self::from_group_of(group_of))
    }

    fn from_group_of(group_of: Vec<usize>) -> Self {
        let dimension = group_of.len();
        let mut entries = Vec::new();
        let mut dense_positions = Vec::new();
        let mut position = 0;
        for i in 0..dimension {
            for j in 0..=i {
                if group_of[i] == group_of[j] {
                    entries.push((i, j));
                    dense_positions.push(position);
                }
                position += 1;
            }
        }
        Self {
            dimension,
            group_of,
            entries,
            dense_positions,
        }
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// The number of free log-Cholesky coordinates.
    pub fn coordinate_count(&self) -> usize {
        self.entries.len()
    }

    /// The number of dense log-Cholesky coordinates, `n (n + 1) / 2`.
    pub fn dense_coordinate_count(&self) -> usize {
        self.dimension * (self.dimension + 1) / 2
    }

    /// Whether every lower entry is free.
    pub fn is_dense(&self) -> bool {
        self.entries.len() == self.dense_coordinate_count()
    }

    /// The free lower entries `(i, j)`, `j <= i`, in coordinate order.
    pub fn entries(&self) -> &[(usize, usize)] {
        &self.entries
    }

    /// Whether the covariance between effects `i` and `j` is free (either order).
    pub fn contains(&self, i: usize, j: usize) -> bool {
        self.group_of[i] == self.group_of[j]
    }

    /// The group of each effect, numbered in order of first appearance in the partition given.
    pub fn group_of(&self) -> &[usize] {
        &self.group_of
    }

    /// The entries of a dense row-major coordinate-indexed vector that are free.
    pub fn restrict<T: Clone>(&self, dense: &[T]) -> Result<Vec<T>> {
        if dense.len() != self.dense_coordinate_count() {
            return Err(MantraError::Validation(format!(
                "a dense log-Cholesky vector of length {} was restricted to a pattern of \
                 dimension {}",
                dense.len(),
                self.dimension
            )));
        }
        Ok(self
            .dense_positions
            .iter()
            .map(|&position| dense[position].clone())
            .collect())
    }

    /// The dense row-major vector with the free entries from `values` and zeros elsewhere.
    pub fn scatter(&self, values: &[f64]) -> Result<Vec<f64>> {
        if values.len() != self.coordinate_count() {
            return Err(MantraError::Validation(
                "patterned log-Cholesky coordinate count mismatch".into(),
            ));
        }
        let mut dense = vec![0.0; self.dense_coordinate_count()];
        for (&position, &value) in self.dense_positions.iter().zip(values) {
            dense[position] = value;
        }
        Ok(dense)
    }

    /// An error naming the first structural cell of `matrix` that is not exactly zero.
    pub fn check_structural_zeros(&self, matrix: &[Vec<f64>], what: &str) -> Result<()> {
        if matrix.len() != self.dimension {
            return Err(MantraError::Validation(format!(
                "a {}-dimensional {what} does not match a {}-dimensional covariance structure",
                matrix.len(),
                self.dimension
            )));
        }
        for (i, row) in matrix.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i) {
                if !self.contains(i, j) && *value != 0.0 {
                    return Err(MantraError::Validation(format!(
                        "{what} entry ({i}, {j}) is {value}, but the covariance structure \
                         declares it zero"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_groups_keep_their_own_entries_in_dense_order() {
        let pattern = CholeskyPattern::block_diagonal(4, &[vec![0, 2], vec![1, 3]]).unwrap();
        // A contiguous-range reading of the groups ({0,1},{2,3}) would free (1,0) and (3,2).
        assert_eq!(
            pattern.entries(),
            &[(0, 0), (1, 1), (2, 0), (2, 2), (3, 1), (3, 3)]
        );
        assert_eq!(pattern.coordinate_count(), 6);
        assert!(pattern.contains(2, 0) && pattern.contains(0, 2));
        assert!(!pattern.contains(1, 0) && !pattern.contains(3, 2));
        let dense: Vec<usize> = (0..10).collect();
        assert_eq!(pattern.restrict(&dense).unwrap(), vec![0, 2, 3, 5, 7, 9]);
        let scattered = pattern.scatter(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            scattered,
            vec![1.0, 0.0, 2.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0]
        );
    }

    #[test]
    fn a_partition_that_misses_repeats_or_overruns_is_refused() {
        assert!(CholeskyPattern::block_diagonal(3, &[vec![0], vec![1]]).is_err());
        assert!(CholeskyPattern::block_diagonal(3, &[vec![0, 1], vec![1, 2]]).is_err());
        assert!(CholeskyPattern::block_diagonal(3, &[vec![0, 1, 2], vec![3]]).is_err());
        assert!(CholeskyPattern::block_diagonal(3, &[vec![0, 1, 2], vec![]]).is_err());
        assert!(CholeskyPattern::block_diagonal(3, &[vec![2, 0, 1]])
            .unwrap()
            .is_dense());
    }

    #[test]
    fn dense_pattern_frees_every_lower_entry() {
        let pattern = CholeskyPattern::dense(3);
        assert!(pattern.is_dense());
        assert_eq!(pattern.coordinate_count(), 6);
        let dense = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(pattern.restrict(&dense).unwrap(), dense.to_vec());
    }
}
