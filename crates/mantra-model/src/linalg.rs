//! Dense linear algebra generic over [`DualNumber`] (issue #68).
//!
//! Gauss-Jordan elimination written only with `add`/`subtract`/`multiply`/`divide`, so every
//! derivative order a carrier supports is exact without a hand-derived rule per function. Partial
//! pivoting selects the row of largest `|value()|`: a plain-value branch, not a subgradient choice
//! (which row is best conditioned does not change under an infinitesimal perturbation of a
//! well-posed system). No step skips an entry whose *value* is zero, because a zero-valued carrier
//! can still hold a nonzero derivative.

use crate::DualNumber;
use mantra_types::{MantraError, Result};

/// Largest supported dimension; the cost is `O(n^3)` carrier operations per evaluation.
pub const MAX_DIMENSION: usize = 16;

/// Relative pivot threshold: a pivot below `SINGULAR_TOLERANCE * max|A_ij|` is a singular system.
const SINGULAR_TOLERANCE: f64 = 1e-12;

fn scale_of<T: DualNumber>(a: &[T]) -> f64 {
    a.iter()
        .map(|entry| entry.value().abs())
        .fold(0.0, f64::max)
}

fn singular(function: &str) -> MantraError {
    MantraError::Numerical(format!(
        "{function}: the matrix is numerically singular, so the result and its derivatives are \
undefined"
    ))
}

/// Eliminates `[a | rhs]` (row-major `n x n` and `n x width`), returning the reduced right-hand
/// block and the signed product of the pivots (the determinant of `a`).
#[allow(clippy::needless_range_loop)]
fn eliminate<T: DualNumber>(
    function: &str,
    n: usize,
    a: &[T],
    rhs: Vec<Vec<T>>,
) -> Result<(Vec<Vec<T>>, T)> {
    debug_assert_eq!(a.len(), n * n);
    let width = n + rhs.first().map_or(0, Vec::len);
    let scale = scale_of(a);
    let mut aug: Vec<Vec<T>> = (0..n)
        .map(|i| {
            let mut row = a[i * n..(i + 1) * n].to_vec();
            row.extend(rhs[i].iter().cloned());
            row
        })
        .collect();
    let dimension = a[0].dimension();
    let mut determinant = T::constant(1.0, dimension);
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_magnitude = aug[col][col].value().abs();
        for row in col + 1..n {
            let magnitude = aug[row][col].value().abs();
            if magnitude > pivot_magnitude {
                pivot_magnitude = magnitude;
                pivot_row = row;
            }
        }
        if pivot_magnitude.is_nan()
            || pivot_magnitude <= SINGULAR_TOLERANCE * scale
            || pivot_magnitude < 1e-300
        {
            return Err(singular(function));
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
            determinant = determinant.scale(-1.0);
        }
        let pivot = aug[col][col].clone();
        determinant = determinant.multiply(&pivot);
        for entry in aug[col].iter_mut().take(width) {
            *entry = entry.divide(&pivot);
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col].clone();
            for c in 0..width {
                let subtrahend = factor.multiply(&aug[col][c]);
                aug[row][c] = aug[row][c].subtract(&subtrahend);
            }
        }
    }
    Ok((
        aug.into_iter().map(|row| row[n..width].to_vec()).collect(),
        determinant,
    ))
}

/// Solves `A X = B` for `X`, with `A` row-major `n x n` and `B` given as `n` rows.
pub fn solve_matrix<T: DualNumber>(
    function: &str,
    n: usize,
    a: &[T],
    rhs: Vec<Vec<T>>,
) -> Result<Vec<Vec<T>>> {
    Ok(eliminate(function, n, a, rhs)?.0)
}

/// Solves `A x = b`.
pub fn solve_vector<T: DualNumber>(function: &str, n: usize, a: &[T], b: &[T]) -> Result<Vec<T>> {
    let rhs = b.iter().map(|value| vec![value.clone()]).collect();
    Ok(solve_matrix(function, n, a, rhs)?
        .into_iter()
        .map(|mut row| row.remove(0))
        .collect())
}

/// `det(A)`; a numerically singular matrix is an explicit error, since elimination cannot carry
/// the derivative of a determinant through a vanishing pivot.
pub fn determinant<T: DualNumber>(n: usize, a: &[T]) -> Result<T> {
    Ok(eliminate("det", n, a, vec![Vec::new(); n])?.1)
}

/// Entry `(row, col)` of `A^-1`.
pub fn inverse_entry<T: DualNumber>(n: usize, a: &[T], row: usize, col: usize) -> Result<T> {
    let dimension = a[0].dimension();
    let rhs = (0..n)
        .map(|i| vec![T::constant(if i == col { 1.0 } else { 0.0 }, dimension)])
        .collect();
    let mut solution = solve_matrix("inverse_entry", n, a, rhs)?;
    Ok(solution.swap_remove(row).remove(0))
}

/// `x' A x`.
pub fn quadratic_form<T: DualNumber>(n: usize, a: &[T], x: &[T]) -> T {
    let dimension = a[0].dimension();
    let mut total = T::constant(0.0, dimension);
    for i in 0..n {
        for j in 0..n {
            total = total.add(&x[i].multiply(&a[i * n + j]).multiply(&x[j]));
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GradingPolicy, HigherOrderDual};

    /// One coordinate `x` seeded through order 4 at `x0`.
    fn coordinate(x0: f64) -> HigherOrderDual {
        HigherOrderDual::seeded_coordinate_through_order(
            x0,
            1,
            4,
            1,
            GradingPolicy::Dense,
            0,
            [1.0, 0.0, 0.0, 0.0],
            None,
        )
    }

    fn constant(value: f64) -> HigherOrderDual {
        HigherOrderDual::constant_through_order(value, 1, 4)
    }

    /// `A = [[x, 0.4, 0.1], [0.3, 2 + x^2, 0.2], [0.5, 0.1, 3 - x]]`, `b = (1, x, -1)`: every
    /// entry is nonlinear in `x`, so each derivative order of the solve and the inverse is nonzero.
    fn evaluate(x0: f64) -> (HigherOrderDual, HigherOrderDual, HigherOrderDual) {
        let x = coordinate(x0);
        let a = vec![
            x.clone(),
            constant(0.4),
            constant(0.1),
            constant(0.3),
            constant(2.0).add(&x.multiply(&x)),
            constant(0.2),
            constant(0.5),
            constant(0.1),
            constant(3.0).subtract(&x),
        ];
        let b = vec![constant(1.0), x.clone(), constant(-1.0)];
        let solved = solve_vector("solve", 3, &a, &b).unwrap().swap_remove(1);
        let inverse = inverse_entry(3, &a, 2, 0).unwrap();
        (solved, inverse, determinant(3, &a).unwrap())
    }

    /// Every derivative order up to 4 of the generic elimination equals the central difference of
    /// the next-lower order, which is an independent check on orders 3 and 4 (the model-level tests
    /// stop at order 2).
    #[test]
    fn derivatives_through_order_four_match_finite_differences_of_the_lower_order() {
        let (x0, h) = (0.8, 1e-4);
        let at = |x: f64| evaluate(x);
        let (plus, minus, base) = (at(x0 + h), at(x0 - h), at(x0));
        let pick = |t: &(HigherOrderDual, HigherOrderDual, HigherOrderDual), k: usize| match k {
            0 => t.0.clone(),
            1 => t.1.clone(),
            _ => t.2.clone(),
        };
        for k in 0..3 {
            let (p, m, b) = (pick(&plus, k), pick(&minus, k), pick(&base, k));
            let orders = [
                (p.value - m.value, b.d1[0]),
                (p.d1[0] - m.d1[0], b.d2[0][0]),
                (p.d2[0][0] - m.d2[0][0], b.d3[[0, 0, 0]]),
                (p.d3[[0, 0, 0]] - m.d3[[0, 0, 0]], b.d4[[0, 0, 0, 0]]),
            ];
            for (order, (difference, analytic)) in orders.iter().enumerate() {
                let numeric = difference / (2.0 * h);
                assert!(
                    (numeric - analytic).abs() < 1e-5 * analytic.abs().max(1.0),
                    "function {k}, order {}: finite difference {numeric} vs {analytic}",
                    order + 1
                );
            }
        }
    }
}
