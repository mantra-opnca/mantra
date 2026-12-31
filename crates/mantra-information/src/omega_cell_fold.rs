//! Folding derivatives taken with respect to `omega` cell coordinates back onto the covariance
//! chart (issue #97, stage 3).
//!
//! An expression that reads `omega[i, j]` makes the structural prediction a function of the
//! covariance, which the Laplace closures assume it is not (they take `Omega` to enter only through
//! the eta prior). [`ExecutableModelPlan::with_omega_cell_coordinates`] turns each such cell into an
//! ordinary fixed coordinate, so the unchanged closures return the exact partial gradient `g` and
//! Hessian `H` of the objective `G(fixed, cells, residual, omega)` in
//! `theta' = [fixed; cells; residual; omega]`. The objective the caller wants is
//! `F(theta) = G(fixed, c(omega), residual, omega)` with `c` the cell functions of the covariance,
//! so by the chain rule
//!
//! ```text
//! grad F   = T' g                                    (T = d theta' / d theta)
//! Hess F   = T' H T + sum_k g[cell k] * Hess c_k      (on the omega x omega block)
//! ```
//!
//! `T` is the identity except for the cell rows, which hold `dc_k/d(omega chart)`. Only first and
//! second derivatives of `c` are needed: the closures already carry the third and fourth order
//! data tensors in the cell coordinates, and the objective's Hessian is second order in `theta`.
use mantra_types::math;

use crate::population_conditional_nll_closure::OmegaPrecomputedDerivatives;
use mantra_model::{ExecutableModelPlan, OmegaCellRead, OmegaForm};
use mantra_types::{MantraError, Result};

/// A plan with its `omega` cell reads promoted to fixed coordinates, and the chart derivatives that
/// fold the resulting `theta'` derivatives back onto `theta`.
pub struct OmegaCellFold {
    /// The plan to differentiate: cell `k` is fixed coordinate `p + k`.
    pub plan: ExecutableModelPlan,
    /// Free fixed coordinates of the original plan (cells follow them in `theta'`).
    free_fixed: usize,
    cells: usize,
    residual: usize,
    omega: usize,
    /// `dc_k / d(omega chart c)`, `cells x omega`.
    jacobian: Vec<Vec<f64>>,
    /// `d²c_k / d(omega chart a) d(omega chart b)`, `cells x omega x omega`.
    hessian: Vec<Vec<Vec<f64>>>,
}

/// Row of the flattened lower triangle `OmegaPrecomputedDerivatives` uses.
fn triangle_row(i: usize, j: usize) -> usize {
    let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
    hi * (hi + 1) / 2 + lo
}

/// The cell's value function's first and second derivatives with respect to the covariance entries
/// it reads: `entries` are their lower-triangle rows, `gradient[e]` and `hessian[e][f]` the
/// derivatives with respect to entries `e` and `f`.
struct CellFunction {
    entries: Vec<usize>,
    gradient: Vec<f64>,
    hessian: Vec<Vec<f64>>,
}

fn cell_function(cell: &OmegaCellRead, omega: &[Vec<f64>]) -> Result<CellFunction> {
    let (i, j) = (cell.row, cell.col);
    match (cell.form, i == j) {
        (OmegaForm::Variance, _) => Ok(CellFunction {
            entries: vec![triangle_row(i, j)],
            gradient: vec![1.0],
            hessian: vec![vec![0.0]],
        }),
        (OmegaForm::Sd, true) => {
            let v = omega[i][i];
            if v <= 0.0 {
                return Err(MantraError::Validation(
                    "omega `sd` leaf needs a positive variance on its diagonal cell".into(),
                ));
            }
            Ok(CellFunction {
                entries: vec![triangle_row(i, i)],
                gradient: vec![0.5 / v.sqrt()],
                hessian: vec![vec![-0.25 * math::powf(v, -1.5)]],
            })
        }
        (OmegaForm::Sd, false) => {
            // correlation c / sqrt(a b), entries (a = Omega_ii, b = Omega_jj, c = Omega_ij).
            let (a, b, c) = (omega[i][i], omega[j][j], omega[i][j]);
            if a <= 0.0 || b <= 0.0 {
                return Err(MantraError::Validation(
                    "omega `sd` leaf needs positive variances on the diagonal cells it correlates"
                        .into(),
                ));
            }
            let (ra, rb) = (a.sqrt(), b.sqrt());
            let g_a = -0.5 * c / (a * ra * rb);
            let g_b = -0.5 * c / (b * rb * ra);
            let g_c = 1.0 / (ra * rb);
            let g_aa = 0.75 * c / (a * a * ra * rb);
            let g_bb = 0.75 * c / (b * b * rb * ra);
            let g_ab = 0.25 * c / (a * ra * b * rb);
            let g_ac = -0.5 / (a * ra * rb);
            let g_bc = -0.5 / (b * rb * ra);
            Ok(CellFunction {
                entries: vec![triangle_row(i, i), triangle_row(j, j), triangle_row(i, j)],
                gradient: vec![g_a, g_b, g_c],
                hessian: vec![
                    vec![g_aa, g_ab, g_ac],
                    vec![g_ab, g_bb, g_bc],
                    vec![g_ac, g_bc, 0.0],
                ],
            })
        }
    }
}

impl OmegaCellFold {
    #[allow(clippy::needless_range_loop)]
    /// `None` when the plan reads no free `omega` cell, which is every plan before issue #97.
    pub fn new(
        model: &ExecutableModelPlan,
        precomputed: &OmegaPrecomputedDerivatives,
    ) -> Result<Option<Self>> {
        let Some(coordinates) = model.with_omega_cell_coordinates() else {
            return Ok(None);
        };
        let m = precomputed.m;
        let mut jacobian = Vec::with_capacity(coordinates.cells.len());
        let mut hessian = Vec::with_capacity(coordinates.cells.len());
        for cell in &coordinates.cells {
            let function = cell_function(cell, &precomputed.omega)?;
            let mut jac = vec![0.0; m];
            let mut hess = vec![vec![0.0; m]; m];
            for (e, &row_e) in function.entries.iter().enumerate() {
                for c in 0..m {
                    jac[c] += function.gradient[e] * precomputed.omega_jacobian[row_e][c];
                }
                for a in 0..m {
                    for b in 0..m {
                        hess[a][b] += function.gradient[e] * precomputed.omega_second[row_e][a][b];
                    }
                }
                for (f, &row_f) in function.entries.iter().enumerate() {
                    for a in 0..m {
                        for b in 0..m {
                            hess[a][b] += function.hessian[e][f]
                                * precomputed.omega_jacobian[row_e][a]
                                * precomputed.omega_jacobian[row_f][b];
                        }
                    }
                }
            }
            jacobian.push(jac);
            hessian.push(hess);
        }
        Ok(Some(Self {
            free_fixed: model.free_fixed_indices().len(),
            cells: coordinates.cells.len(),
            residual: model.free_residual_indices().len(),
            omega: m,
            plan: coordinates.plan,
            jacobian,
            hessian,
        }))
    }

    /// Where an original `theta` index lands in `theta'`.
    fn augmented_index(&self, index: usize) -> usize {
        if index < self.free_fixed {
            index
        } else {
            index + self.cells
        }
    }

    fn original_len(&self) -> usize {
        self.free_fixed + self.residual + self.omega
    }

    fn check_len(&self, len: usize) -> Result<()> {
        if len < self.original_len() + self.cells {
            return Err(MantraError::Numerical(format!(
                "omega cell fold expected a derivative over at least {} coordinates, got {len}",
                self.original_len() + self.cells
            )));
        }
        Ok(())
    }

    /// `T' g`: a vector over `theta'` (any trailing coordinates past the omega block, e.g. Pi, are
    /// passed through) to one over `theta`.
    pub fn fold_vector(&self, augmented: &[f64]) -> Result<Vec<f64>> {
        self.check_len(augmented.len())?;
        let original_omega_start = self.free_fixed + self.residual;
        let mut out: Vec<f64> = (0..augmented.len() - self.cells)
            .map(|i| augmented[self.augmented_index(i)])
            .collect();
        for a in 0..self.omega {
            let mut extra = 0.0;
            for k in 0..self.cells {
                extra += augmented[self.free_fixed + k] * self.jacobian[k][a];
            }
            out[original_omega_start + a] += extra;
        }
        Ok(out)
    }

    /// Folds a matrix whose *leading* axis is `theta'` and whose other axis is unaffected (a
    /// `theta_dim x q` cross block): each column folds like a gradient.
    pub(crate) fn fold_leading_axis(&self, rows: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let width = rows.first().map_or(0, Vec::len);
        let mut out = Vec::new();
        let mut columns = Vec::with_capacity(width);
        for k in 0..width {
            let column: Vec<f64> = rows.iter().map(|row| row[k]).collect();
            columns.push(self.fold_vector(&column)?);
        }
        let height = columns.first().map_or(0, Vec::len);
        for i in 0..height {
            out.push(columns.iter().map(|column| column[i]).collect());
        }
        Ok(out)
    }

    /// `T w`: the tangent of `theta'` along a direction `w` over `theta` — `w` itself, with each
    /// cell's component `dc_k/d(omega) . w_omega` inserted after the free fixed block.
    pub(crate) fn tangent(&self, direction: &[f64]) -> Vec<f64> {
        let omega_start = self.free_fixed + self.residual;
        let mut out = Vec::with_capacity(direction.len() + self.cells);
        out.extend_from_slice(&direction[..self.free_fixed]);
        for k in 0..self.cells {
            let along: f64 = (0..self.omega)
                .map(|a| self.jacobian[k][a] * direction[omega_start + a])
                .sum();
            out.push(along);
        }
        out.extend_from_slice(&direction[self.free_fixed..]);
        out
    }

    /// `(sum_k g[cell k] Hess c_k) w_omega`, the part of a Hessian-vector product that the cell
    /// functions' own curvature adds on the omega block, given the `theta'` gradient's cell
    /// components `cell_gradient`.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn curvature_term(&self, cell_gradient: &[f64], direction: &[f64]) -> Vec<f64> {
        let omega_start = self.free_fixed + self.residual;
        let mut out = vec![0.0; direction.len()];
        for k in 0..self.cells {
            for a in 0..self.omega {
                for b in 0..self.omega {
                    out[omega_start + a] +=
                        cell_gradient[k] * self.hessian[k][a][b] * direction[omega_start + b];
                }
            }
        }
        out
    }

    /// Position of cell `k` in the `theta'` gradient.
    pub(crate) fn cell_gradient_index(&self, k: usize) -> usize {
        self.free_fixed + k
    }

    pub fn cell_count(&self) -> usize {
        self.cells
    }

    /// `dc_k / d(omega chart)`, a row per cell.
    pub(crate) fn cell_jacobian(&self) -> &[Vec<f64>] {
        &self.jacobian
    }

    /// Folds a `q x theta'` row-block (e.g. `d(eta_hat)/d(theta')`) onto `theta`: every row is a
    /// derivative vector over `theta'`, so each folds like a gradient.
    pub(crate) fn fold_rows(&self, rows: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        rows.iter().map(|row| self.fold_vector(row)).collect()
    }

    /// `T' H T + sum_k g[cell k] Hess c_k`, given the `theta'` gradient and Hessian.
    pub fn fold_hessian(&self, gradient: &[f64], hessian: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        self.check_len(gradient.len())?;
        // Fold columns then rows: each axis pulls back the same way a gradient does.
        let column_folded: Vec<Vec<f64>> = hessian
            .iter()
            .map(|row| self.fold_vector(row))
            .collect::<Result<_>>()?;
        let n_original = column_folded.first().map_or(0, Vec::len);
        let mut out = vec![vec![0.0; n_original]; n_original];
        for j in 0..n_original {
            let column: Vec<f64> = column_folded.iter().map(|row| row[j]).collect();
            let folded = self.fold_vector(&column)?;
            for (i, value) in folded.into_iter().enumerate() {
                out[i][j] = value;
            }
        }
        let omega_start = self.free_fixed + self.residual;
        for k in 0..self.cells {
            let weight = gradient[self.free_fixed + k];
            for a in 0..self.omega {
                for b in 0..self.omega {
                    out[omega_start + a][omega_start + b] += weight * self.hessian[k][a][b];
                }
            }
        }
        Ok(out)
    }
}
