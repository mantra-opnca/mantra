//! Row-major `n x n` matrix in one allocation (issue #253).
//!
//! `SecondOrderDual` carries a Hessian per value, and the second-order `generic_ode` solve creates
//! one per tape operation. As a `Vec<Vec<f64>>` that is `n + 1` allocations per value, which the
//! profile attributed 46% of the time inside second-order solves to (`validation/generic_ode_speed`).
//! `FlatSquare` stores the same entries in one `Vec<f64>`; `Index<usize>` returns the row as a
//! slice, so `matrix[i][j]` reads and writes exactly as it did on the nested vector.

use std::ops::{Index, IndexMut};

#[derive(Debug, Clone, PartialEq)]
pub struct FlatSquare {
    n: usize,
    data: Vec<f64>,
}

impl FlatSquare {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    /// Copies a square nested matrix. Panics if a row's length differs from the number of rows,
    /// which is a programming error, not a data condition.
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let n = rows.len();
        let mut data = Vec::with_capacity(n * n);
        for row in rows {
            assert_eq!(row.len(), n, "FlatSquare::from_rows needs a square matrix");
            data.extend_from_slice(row);
        }
        Self { n, data }
    }

    /// Wraps an already row-major buffer of `n * n` entries.
    pub fn from_flat(n: usize, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            n * n,
            "FlatSquare::from_flat needs n * n entries"
        );
        Self { n, data }
    }

    /// Number of rows (and columns).
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Overwrites this matrix with `other`'s entries when both are `n x n` for the same `n`,
    /// reusing this matrix's storage; returns `false` (leaving `self` untouched) otherwise.
    pub fn copy_from_same_shape(&mut self, other: &Self) -> bool {
        if self.n != other.n {
            return false;
        }
        self.data.copy_from_slice(&other.data);
        true
    }

    pub fn as_flat(&self) -> &[f64] {
        &self.data
    }

    pub fn as_flat_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Rows in order, each as a slice (empty for `n == 0`).
    pub fn iter(&self) -> Rows<'_> {
        Rows {
            matrix: self,
            next: 0,
        }
    }

    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        self.iter().map(<[f64]>::to_vec).collect()
    }
}

/// Row iterator of [`FlatSquare`].
pub struct Rows<'a> {
    matrix: &'a FlatSquare,
    next: usize,
}

impl<'a> Iterator for Rows<'a> {
    type Item = &'a [f64];

    fn next(&mut self) -> Option<&'a [f64]> {
        if self.next >= self.matrix.n {
            return None;
        }
        let n = self.matrix.n;
        let row = &self.matrix.data[self.next * n..(self.next + 1) * n];
        self.next += 1;
        Some(row)
    }
}

impl<'a> IntoIterator for &'a FlatSquare {
    type Item = &'a [f64];
    type IntoIter = Rows<'a>;

    fn into_iter(self) -> Rows<'a> {
        self.iter()
    }
}

/// Collects rows into a matrix; panics if the rows do not form a square, as `from_rows` does.
impl FromIterator<Vec<f64>> for FlatSquare {
    fn from_iter<I: IntoIterator<Item = Vec<f64>>>(rows: I) -> Self {
        let mut data = Vec::new();
        let mut n = 0;
        for row in rows {
            data.extend_from_slice(&row);
            n += 1;
        }
        assert_eq!(
            data.len(),
            n * n,
            "FlatSquare::from_iter needs a square matrix"
        );
        Self { n, data }
    }
}

impl Index<usize> for FlatSquare {
    type Output = [f64];

    fn index(&self, row: usize) -> &[f64] {
        assert!(
            row < self.n,
            "row {row} out of range for a {0}x{0} matrix",
            self.n
        );
        &self.data[row * self.n..(row + 1) * self.n]
    }
}

impl IndexMut<usize> for FlatSquare {
    fn index_mut(&mut self, row: usize) -> &mut [f64] {
        assert!(
            row < self.n,
            "row {row} out of range for a {0}x{0} matrix",
            self.n
        );
        &mut self.data[row * self.n..(row + 1) * self.n]
    }
}

impl From<Vec<Vec<f64>>> for FlatSquare {
    fn from(rows: Vec<Vec<f64>>) -> Self {
        Self::from_rows(&rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexes_and_round_trips_like_the_nested_matrix() {
        let nested = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        let mut flat = FlatSquare::from_rows(&nested);
        assert_eq!(flat.len(), 3);
        assert_eq!(flat[1][2], 6.0);
        flat[2][0] = -7.0;
        assert_eq!(
            flat.as_flat(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -7.0, 8.0, 9.0]
        );
        assert_eq!(flat.iter().nth(2).unwrap(), &[-7.0, 8.0, 9.0]);
        assert_eq!(flat.to_rows()[2], vec![-7.0, 8.0, 9.0]);
        assert_eq!(FlatSquare::zeros(2).to_rows(), vec![vec![0.0; 2]; 2]);
    }

    #[test]
    fn the_empty_matrix_has_no_rows() {
        let empty = FlatSquare::zeros(0);
        assert!(empty.is_empty());
        assert_eq!(empty.iter().count(), 0);
        assert!(empty.to_rows().is_empty());
    }

    #[test]
    #[should_panic(expected = "square")]
    fn a_ragged_matrix_is_rejected() {
        FlatSquare::from_rows(&[vec![1.0, 2.0], vec![3.0]]);
    }
}
