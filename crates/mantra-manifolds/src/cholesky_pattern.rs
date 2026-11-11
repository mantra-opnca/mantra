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
//!
//! A pattern may also **hold a cell** (issue #209): one interior covariance `Omega_ij = c` held at
//! a declared value while the variances of its own row and column stay free. That is a slice of
//! the covariance cone, not a choice of coordinates to leave out, and its chart drops the one
//! coordinate of `L_ij` and solves it, `L_ij = (c - sum_{k<j} L_ik L_jk) / L_jj`. Every other
//! coordinate (logged diagonals, direct strict-lower entries) is free, so the chart is a bijection
//! onto every SPD matrix with `Omega_ij = c`: always positive definite, never a branch. Several
//! held cells are solved in row-major order, which reads only entries already known. The solved
//! entry's value and derivatives are [`crate::factor_jets`]'.

use mantra_types::{MantraError, Result};

/// The free entries of a lower Cholesky factor: every `(i, j)` with `j <= i` whose effects share a
/// group. Entries are in the dense chart's row-major order, `(0,0), (1,0), (1,1), ...`, so a
/// patterned coordinate vector is the dense one with the structural entries left out.
#[derive(Debug, Clone, PartialEq)]
pub struct CholeskyPattern {
    dimension: usize,
    group_of: Vec<usize>,
    entries: Vec<(usize, usize)>,
    dense_positions: Vec<usize>,
    held: Vec<HeldCell>,
}

/// What a held cell fixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldKind {
    /// `Omega[i][j] = value`: the covariance (issue #209).
    Covariance,
    /// `Omega[i][j] / sqrt(Omega[i][i] Omega[j][j]) = value`: the correlation (issue #325), a
    /// chart only where `j` is the first effect of the group (see [`CholeskyPattern::with_held_cells`]).
    Correlation,
}

/// One interior covariance cell held at a declared value (issue #209), or the correlation of one
/// (issue #325): `Omega[i][j] = value` for a covariance, `i > j`, in the covariance's own units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldCell {
    pub i: usize,
    pub j: usize,
    pub value: f64,
    pub kind: HeldKind,
}

impl HeldCell {
    /// The covariance `Omega[i][j] = value` held.
    pub fn covariance(i: usize, j: usize, value: f64) -> Self {
        Self {
            i,
            j,
            value,
            kind: HeldKind::Covariance,
        }
    }

    /// The correlation of effects `i` and `j` held at `value`.
    pub fn correlation(i: usize, j: usize, value: f64) -> Self {
        Self {
            i,
            j,
            value,
            kind: HeldKind::Correlation,
        }
    }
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
            held: Vec::new(),
        }
    }

    /// This pattern with `cells` held (issue #209). A cell is an interior one (`i > j`) between
    /// two effects of one group, named once; its coordinate leaves the free ones. A cell across a
    /// group boundary is a structural zero already and is refused, as is a value that is not a
    /// number.
    pub fn with_held_cells(mut self, cells: &[HeldCell]) -> Result<Self> {
        let mut cells = cells.to_vec();
        for cell in &mut cells {
            if cell.i < cell.j {
                std::mem::swap(&mut cell.i, &mut cell.j);
            }
            if cell.i == cell.j || cell.i >= self.dimension {
                return Err(MantraError::Validation(format!(
                    "held covariance cell ({}, {}) is not an interior cell of a {}-dimensional \
                     covariance",
                    cell.i, cell.j, self.dimension
                )));
            }
            if !cell.value.is_finite() {
                return Err(MantraError::Validation(format!(
                    "held covariance cell ({}, {}) is {}, which is not a number",
                    cell.i, cell.j, cell.value
                )));
            }
            if !self.contains(cell.i, cell.j) {
                return Err(MantraError::Validation(format!(
                    "held covariance cell ({}, {}) lies across a group of the declared structure, \
                     where the covariance is a structural zero",
                    cell.i, cell.j
                )));
            }
            if cell.kind == HeldKind::Correlation {
                // The correlation of rows `i` and `j` of the factor is the cosine of the angle
                // between them. With `j` the first column of the group it is `L_ij` over the length
                // of row `i`, a ratio the entry solves in closed form for every value of the other
                // coordinates; at any later column it is a quadratic in `L_ij` whose discriminant
                // is negative for some free coordinates, so no chart of these coordinates covers it
                // (it takes a permuted factor, which no consumer of this one reads).
                let first = (0..self.dimension)
                    .find(|&k| self.group_of[k] == self.group_of[cell.i])
                    .expect("the group of an effect has a first member");
                if cell.j != first {
                    return Err(MantraError::Validation(format!(
                        "a held correlation is a global chart only between an effect and the first \
                         effect of its group (effect {first}); effects {} and {} are not that pair: \
                         fixing the correlation at a later column makes the factor entry a root of \
                         a quadratic whose discriminant is negative for some free coordinates. \
                         Declare the effect first, or hold the covariance",
                        cell.i, cell.j
                    )));
                }
                if cell.value.is_nan() || cell.value.abs() >= 1.0 {
                    return Err(MantraError::Validation(format!(
                        "held correlation ({}, {}) is {}, which is not strictly between -1 and 1",
                        cell.i, cell.j, cell.value
                    )));
                }
            }
        }
        // A correlation's entry is read off the whole of its row, and a covariance cell reads the
        // entries to its left in its own row: held in one row, each would wait on the other. In
        // different rows the cells are solved in row order and each reads only what is set.
        if cells.iter().any(|corr| {
            corr.kind == HeldKind::Correlation
                && cells
                    .iter()
                    .any(|cell| cell.kind == HeldKind::Covariance && cell.i == corr.i)
        }) {
            return Err(MantraError::Validation(
                "a held correlation and a held covariance cell in one row of a covariance: the \
                 correlation's entry reads the whole of its row, which the cell solves in turn"
                    .into(),
            ));
        }
        cells.sort_by_key(|cell| (cell.i, cell.j));
        if cells
            .windows(2)
            .any(|w| (w[0].i, w[0].j) == (w[1].i, w[1].j))
        {
            return Err(MantraError::Validation(
                "a covariance cell is held more than once".into(),
            ));
        }
        let kept: Vec<usize> = (0..self.entries.len())
            .filter(|&c| {
                let (i, j) = self.entries[c];
                !cells.iter().any(|cell| (cell.i, cell.j) == (i, j))
            })
            .collect();
        self.dense_positions = kept.iter().map(|&c| self.dense_positions[c]).collect();
        self.entries = kept.iter().map(|&c| self.entries[c]).collect();
        self.held = cells;
        Ok(self)
    }

    /// The held cells, in row-major order (issue #209).
    pub fn held_cells(&self) -> &[HeldCell] {
        &self.held
    }

    /// Whether any cell is held.
    pub fn has_held_cells(&self) -> bool {
        !self.held.is_empty()
    }

    /// The held cell at `(i, j)` (either order), if it is held.
    pub fn held_cell(&self, i: usize, j: usize) -> Option<&HeldCell> {
        let (i, j) = if i >= j { (i, j) } else { (j, i) };
        self.held.iter().find(|cell| (cell.i, cell.j) == (i, j))
    }

    /// The factor entry the held cell `(i, j)` solves for. A covariance, given the entries of rows
    /// `i` and `j` before column `j` and the pivot `L_jj`: `(value - sum_{k<j} L_ik L_jk) / L_jj`. A
    /// correlation (`j` the group's first column), given the rest of row `i`:
    /// `t sqrt(sum_{l != j} L_il^2)` with `t = rho / sqrt(1 - rho^2)`.
    pub(crate) fn solve_held_entry(cell: &HeldCell, lower: &[Vec<f64>]) -> f64 {
        match cell.kind {
            HeldKind::Covariance => {
                let reach: f64 = (0..cell.j)
                    .map(|k| lower[cell.i][k] * lower[cell.j][k])
                    .sum();
                (cell.value - reach) / lower[cell.j][cell.j]
            }
            HeldKind::Correlation => {
                let rest: f64 = (0..=cell.i)
                    .filter(|&l| l != cell.j)
                    .map(|l| lower[cell.i][l] * lower[cell.i][l])
                    .sum();
                correlation_ratio(cell.value) * rest.sqrt()
            }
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

/// `rho / sqrt(1 - rho^2)`: the length of `L_ij` in rows of unit remainder.
pub(crate) fn correlation_ratio(rho: f64) -> f64 {
    rho / (1.0 - rho * rho).sqrt()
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
