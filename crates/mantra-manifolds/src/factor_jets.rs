//! The derivatives of a lower Cholesky factor's entries with respect to the free coordinates of a
//! chart that holds covariance cells (issue #209).
//!
//! On the dense or block-diagonal chart each free coordinate writes exactly one factor entry
//! (`exp` of it on the diagonal, itself elsewhere), so the derivative of an entry is a unit vector
//! times a rate, and the code that chains a derivative through the chart can hardcode that. A held
//! cell breaks it: the entry `L_ij` the cell solves for is a function of `L_jj` and of the earlier
//! entries of rows `i` and `j`, so it moves with several coordinates and its second derivatives are
//! not zero. One forward-mode pass through the row-major recurrence gives every entry's value,
//! gradient and Hessian, and every consumer (the natural Jacobian and Hessian of a covariance, the
//! moving basis, the factor-holding closures) reads those instead of inventing its own rule.
//!
//! A chart with no held cell never comes here: its code is untouched.

#![allow(clippy::needless_range_loop)]

use mantra_types::{math, MantraError, Result};

use crate::cholesky_pattern::correlation_ratio;
use crate::{CholeskyPattern, HeldKind};

/// Values and derivatives of every entry of `L` over the free coordinates of a pattern.
#[derive(Debug, Clone)]
pub struct FactorJets {
    /// `L[i][j]` (zero above the diagonal and at structural zeros).
    pub lower: Vec<Vec<f64>>,
    /// `first[i][j][c] = dL[i][j] / d theta_c`.
    pub first: Vec<Vec<Vec<f64>>>,
    /// `second[i][j][c][e] = d^2 L[i][j] / d theta_c d theta_e`; empty where the second order was
    /// not asked for.
    pub second: Vec<Vec<Vec<Vec<f64>>>>,
}

#[derive(Clone)]
struct Jet {
    value: f64,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
}

impl Jet {
    fn constant(count: usize, second: bool, value: f64) -> Self {
        Self {
            value,
            gradient: vec![0.0; count],
            hessian: if second {
                vec![vec![0.0; count]; count]
            } else {
                Vec::new()
            },
        }
    }

    fn coordinate(
        count: usize,
        second: bool,
        at: usize,
        value: f64,
        rate: f64,
        curve: f64,
    ) -> Self {
        let mut jet = Self::constant(count, second, value);
        jet.gradient[at] = rate;
        if second {
            jet.hessian[at][at] = curve;
        }
        jet
    }

    fn product(&self, other: &Self) -> Self {
        let count = self.gradient.len();
        let second = !self.hessian.is_empty();
        let mut out = Self::constant(count, second, self.value * other.value);
        for c in 0..count {
            out.gradient[c] = self.gradient[c] * other.value + self.value * other.gradient[c];
        }
        if second {
            for c in 0..count {
                for e in 0..count {
                    out.hessian[c][e] = self.hessian[c][e] * other.value
                        + self.gradient[c] * other.gradient[e]
                        + self.gradient[e] * other.gradient[c]
                        + self.value * other.hessian[c][e];
                }
            }
        }
        out
    }

    fn sum(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.value += other.value;
        for (a, b) in out.gradient.iter_mut().zip(&other.gradient) {
            *a += b;
        }
        for (row, other_row) in out.hessian.iter_mut().zip(&other.hessian) {
            for (a, b) in row.iter_mut().zip(other_row) {
                *a += b;
            }
        }
        out
    }

    /// `constant - self`.
    fn subtracted_from(&self, constant: f64) -> Self {
        let mut out = self.clone();
        out.value = constant - self.value;
        for a in &mut out.gradient {
            *a = -*a;
        }
        for row in &mut out.hessian {
            for a in row {
                *a = -*a;
            }
        }
        out
    }

    /// `sqrt(self)` (the value positive).
    fn square_root(&self) -> Self {
        let root = self.value.sqrt();
        let mut out = self.clone();
        out.value = root;
        for a in &mut out.gradient {
            *a /= 2.0 * root;
        }
        for (c, row) in out.hessian.iter_mut().enumerate() {
            for (e, a) in row.iter_mut().enumerate() {
                *a = self.hessian[c][e] / (2.0 * root)
                    - self.gradient[c] * self.gradient[e] / (4.0 * root * root * root);
            }
        }
        out
    }

    /// `self * factor`.
    fn scaled(&self, factor: f64) -> Self {
        let mut out = self.clone();
        out.value *= factor;
        for a in &mut out.gradient {
            *a *= factor;
        }
        for row in &mut out.hessian {
            for a in row {
                *a *= factor;
            }
        }
        out
    }

    fn reciprocal(&self) -> Self {
        let r = 1.0 / self.value;
        let mut out = self.clone();
        out.value = r;
        for (a, b) in out.gradient.iter_mut().zip(&self.gradient) {
            *a = -b * r * r;
        }
        for (c, row) in out.hessian.iter_mut().enumerate() {
            for (e, a) in row.iter_mut().enumerate() {
                *a = -self.hessian[c][e] * r * r
                    + 2.0 * self.gradient[c] * self.gradient[e] * r * r * r;
            }
        }
        out
    }
}

impl CholeskyPattern {
    /// The value of every factor entry at `coordinates` (the pattern's free ones), the held
    /// cells' entries solved in row-major order, as the point of the chart reads them.
    pub fn factor_values(&self, coordinates: &[f64]) -> Result<Vec<Vec<f64>>> {
        if coordinates.len() != self.coordinate_count() {
            return Err(MantraError::Validation(
                "patterned log-Cholesky coordinate count mismatch".into(),
            ));
        }
        let n = self.dimension();
        let mut lower = vec![vec![0.0; n]; n];
        for (&(i, j), &theta) in self.entries().iter().zip(coordinates) {
            lower[i][j] = if i == j { math::exp(theta) } else { theta };
        }
        for cell in self.held_cells() {
            lower[cell.i][cell.j] = Self::solve_held_entry(cell, &lower);
        }
        Ok(lower)
    }

    /// Every factor entry's value, gradient and (when `second`) Hessian over the free
    /// coordinates at `coordinates`.
    pub fn factor_jets(&self, coordinates: &[f64], second: bool) -> Result<FactorJets> {
        let count = self.coordinate_count();
        if coordinates.len() != count {
            return Err(MantraError::Validation(
                "patterned log-Cholesky coordinate count mismatch".into(),
            ));
        }
        let n = self.dimension();
        let mut jets: Vec<Vec<Jet>> = (0..n)
            .map(|_| (0..n).map(|_| Jet::constant(count, second, 0.0)).collect())
            .collect();
        for (at, (&(i, j), &theta)) in self.entries().iter().zip(coordinates).enumerate() {
            jets[i][j] = if i == j {
                let value = math::exp(theta);
                Jet::coordinate(count, second, at, value, value, value)
            } else {
                Jet::coordinate(count, second, at, theta, 1.0, 0.0)
            };
        }
        for cell in self.held_cells() {
            let (i, j) = (cell.i, cell.j);
            jets[i][j] = match cell.kind {
                HeldKind::Covariance => {
                    let mut reach = Jet::constant(count, second, 0.0);
                    for k in 0..j {
                        reach = reach.sum(&jets[i][k].product(&jets[j][k]));
                    }
                    reach
                        .subtracted_from(cell.value)
                        .product(&jets[j][j].reciprocal())
                }
                HeldKind::Correlation => {
                    let mut rest = Jet::constant(count, second, 0.0);
                    for l in (0..=i).filter(|&l| l != j) {
                        rest = rest.sum(&jets[i][l].product(&jets[i][l]));
                    }
                    rest.square_root().scaled(correlation_ratio(cell.value))
                }
            };
        }
        let mut out = FactorJets {
            lower: vec![vec![0.0; n]; n],
            first: vec![vec![Vec::new(); n]; n],
            second: if second {
                vec![vec![Vec::new(); n]; n]
            } else {
                Vec::new()
            },
        };
        for i in 0..n {
            for j in 0..n {
                let jet = std::mem::replace(&mut jets[i][j], Jet::constant(0, false, 0.0));
                out.lower[i][j] = jet.value;
                out.first[i][j] = jet.gradient;
                if second {
                    out.second[i][j] = jet.hessian;
                }
            }
        }
        Ok(out)
    }
}

impl FactorJets {
    /// The first derivative of the covariance entry `(a, b)`, `a >= b`, of `L L^T` over the
    /// coordinates, with `lower` the factor the values are read from.
    pub fn covariance_gradient(&self, lower: &[Vec<f64>], a: usize, b: usize) -> Vec<f64> {
        let count = self.first[0][0].len();
        let mut row = vec![0.0; count];
        for j in 0..=b {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot += self.first[a][j][c] * lower[b][j] + lower[a][j] * self.first[b][j][c];
            }
        }
        row
    }

    /// The second derivative of the covariance entry `(a, b)`, `a >= b`; needs the second order.
    pub fn covariance_hessian(&self, lower: &[Vec<f64>], a: usize, b: usize) -> Vec<Vec<f64>> {
        let count = self.first[0][0].len();
        let mut hessian = vec![vec![0.0; count]; count];
        for j in 0..=b {
            for (c, row) in hessian.iter_mut().enumerate() {
                for (e, slot) in row.iter_mut().enumerate() {
                    *slot += self.second[a][j][c][e] * lower[b][j]
                        + self.first[a][j][c] * self.first[b][j][e]
                        + self.first[a][j][e] * self.first[b][j][c]
                        + lower[a][j] * self.second[b][j][c][e];
                }
            }
        }
        hessian
    }
}
