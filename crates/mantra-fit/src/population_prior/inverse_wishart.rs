//! The inverse-Wishart factor of a population prior, evaluated in the fit's log-Cholesky chart
//! (`docs/population-priors.md` section 8).
//!
//! A unit's covariance is carried by its lower factor `L` (`c_ii = ln L_ii`, `c_ij = L_ij`
//! below the diagonal, row-major). With `P` the lower factor of the scale `Psi` and `X = L^-1 P`,
//!
//! ```text
//! -log p = (nu + q + 1) sum_i c_ii + 1/2 ||X||_F^2 + const
//! ```
//!
//! since `ln|Omega| = 2 sum_i c_ii` and `tr(Psi Omega^-1) = ||L^-1 P||_F^2`. No `Omega^-1` is
//! formed: `X` is one triangular solve. The density is on the unit's distinct covariance entries
//! (Lebesgue measure on `Omega`), evaluated at the chart's point with no Jacobian, as every
//! natural-measure factor is.

use mantra_manifolds::{CholeskyPattern, HeldCell};
use mantra_model::special::ln_gamma;
use mantra_types::{math, MantraError, Result};

/// A resolved inverse-Wishart on a `q x q` unit, in the plan's order of the unit's effects.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InverseWishartDensity {
    pub(crate) q: usize,
    pub(crate) nu: f64,
    /// The lower Cholesky factor of `Psi`.
    pub(crate) scale_lower: Vec<Vec<f64>>,
    /// The scale `Psi` itself.
    pub(crate) scale: Vec<Vec<f64>>,
    /// `-ln` of the normalizing constant: `-(nu/2) ln|Psi| + (nu q / 2) ln 2 + ln Gamma_q(nu/2)`.
    pub(crate) constant: f64,
    /// The covariance cells the request holds inside this unit (issue #325), in the unit's own
    /// indices. The density is the same function of the unit's factor; the held cell's entry is
    /// solved from the others (`mantra_manifolds::CholeskyPattern::with_held_cells`), so the
    /// chart's coordinates are the unit's, one fewer per cell, and the prior reads the slice the
    /// fit moves on, measured by the free coordinates (a chart-measure reading, as for every
    /// factor, with no Jacobian added).
    pub(crate) held: Vec<HeldCell>,
}

/// `ln Gamma_q(a)`, the multivariate gamma function.
pub(crate) fn ln_multivariate_gamma(q: usize, a: f64) -> f64 {
    let qf = q as f64;
    qf * (qf - 1.0) / 4.0 * math::ln(std::f64::consts::PI)
        + (1..=q)
            .map(|j| ln_gamma(a + (1.0 - j as f64) / 2.0))
            .sum::<f64>()
}

/// The `(i, j)` entry of the unit's factor each chart coordinate is, row-major.
pub(crate) fn lower_entries(q: usize) -> Vec<(usize, usize)> {
    (0..q).flat_map(|i| (0..=i).map(move |j| (i, j))).collect()
}

fn lower_from_coordinates(q: usize, coordinates: &[f64]) -> Vec<Vec<f64>> {
    let mut lower = vec![vec![0.0; q]; q];
    for (&(i, j), &c) in lower_entries(q).iter().zip(coordinates) {
        lower[i][j] = if i == j { math::exp(c) } else { c };
    }
    lower
}

/// `L^-1` of a lower-triangular `L` with a positive diagonal, by forward substitution.
#[allow(clippy::needless_range_loop)]
fn lower_inverse(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let q = lower.len();
    let mut inverse = vec![vec![0.0; q]; q];
    for column in 0..q {
        for row in column..q {
            let mut sum = if row == column { 1.0 } else { 0.0 };
            for k in column..row {
                sum -= lower[row][k] * inverse[k][column];
            }
            inverse[row][column] = sum / lower[row][row];
        }
    }
    inverse
}

fn product(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, m, p) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    let mut out = vec![vec![0.0; p]; n];
    for i in 0..n {
        for k in 0..m {
            let aik = a[i][k];
            if aik != 0.0 {
                for j in 0..p {
                    out[i][j] += aik * b[k][j];
                }
            }
        }
    }
    out
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.first().map_or(0, Vec::len);
    (0..n)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn frobenius(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.iter().zip(y).map(|(u, v)| u * v).sum::<f64>())
        .sum()
}

fn trace(a: &[Vec<f64>]) -> f64 {
    (0..a.len()).map(|i| a[i][i]).sum()
}

impl InverseWishartDensity {
    /// The density with `nu` degrees of freedom and scale `scale` (already in the plan's order).
    pub(crate) fn new(nu: f64, scale: Vec<Vec<f64>>) -> Result<Self> {
        let q = scale.len();
        if !(nu.is_finite() && nu > q as f64 - 1.0) {
            return Err(MantraError::Validation(format!(
                "population prior: an inverse-Wishart on a {q} x {q} unit is proper only for \
                 df > {}, got {nu}",
                q as f64 - 1.0
            )));
        }
        let scale_lower = mantra_model::cholesky(&scale).map_err(|error| {
            MantraError::Validation(format!(
                "population prior: the inverse-Wishart scale is not positive definite ({error})"
            ))
        })?;
        let ln_det: f64 = (0..q).map(|i| 2.0 * math::ln(scale_lower[i][i])).sum();
        let constant = -0.5 * nu * ln_det
            + 0.5 * nu * q as f64 * std::f64::consts::LN_2
            + ln_multivariate_gamma(q, 0.5 * nu);
        Ok(Self {
            q,
            nu,
            scale_lower,
            scale,
            constant,
            held: Vec::new(),
        })
    }

    /// The density on the slice that holds `cells` (unit indices, covariance values).
    pub(crate) fn with_held_cells(mut self, cells: Vec<HeldCell>) -> Self {
        self.held = cells;
        self
    }

    /// The factor's jets over the free coordinates `coordinates` of the held slice.
    fn held_jets(&self, coordinates: &[f64], second: bool) -> mantra_manifolds::FactorJets {
        CholeskyPattern::dense(self.q)
            .with_held_cells(&self.held)
            .and_then(|pattern| pattern.factor_jets(coordinates, second))
            .expect("a resolved unit's held cells are interior and its coordinates the pattern's")
    }

    /// The unit's lower entries that are chart coordinates: row-major, a held cell's left out.
    fn free_entries(&self) -> Vec<(usize, usize)> {
        lower_entries(self.q)
            .into_iter()
            .filter(|&(i, j)| !self.held.iter().any(|cell| (cell.i, cell.j) == (i, j)))
            .collect()
    }

    fn weight(&self) -> f64 {
        self.nu + self.q as f64 + 1.0
    }

    /// `-log p` at the chart coordinates of the unit's factor.
    pub(crate) fn value(&self, coordinates: &[f64]) -> f64 {
        let (lower, entries) = if self.held.is_empty() {
            (
                lower_from_coordinates(self.q, coordinates),
                lower_entries(self.q),
            )
        } else {
            (
                self.held_jets(coordinates, false).lower,
                self.free_entries(),
            )
        };
        let x = product(&lower_inverse(&lower), &self.scale_lower);
        let ln_diagonal: f64 = entries
            .iter()
            .zip(coordinates)
            .filter(|((i, j), _)| i == j)
            .map(|(_, c)| c)
            .sum();
        self.weight() * ln_diagonal + 0.5 * frobenius(&x, &x) + self.constant
    }

    /// `(-log p, gradient, Hessian)` in the chart coordinates.
    pub(crate) fn term(&self, coordinates: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        if !self.held.is_empty() {
            return self.held_term(coordinates);
        }
        let q = self.q;
        let entries = lower_entries(q);
        let lower = lower_from_coordinates(q, coordinates);
        let inverse = lower_inverse(&lower);
        let x = product(&inverse, &self.scale_lower);
        let w = product(&x, &transpose(&x));
        // d/dL of 1/2 ||X||^2 is -L^-T W.
        let gradient_lower = {
            let g = product(&transpose(&inverse), &w);
            g.into_iter()
                .map(|row| row.into_iter().map(|value| -value).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let jacobian: Vec<f64> = entries
            .iter()
            .map(|&(i, j)| if i == j { lower[i][i] } else { 1.0 })
            .collect();
        let gradient: Vec<f64> = entries
            .iter()
            .zip(&jacobian)
            .map(|(&(i, j), &dj)| {
                gradient_lower[i][j] * dj + if i == j { self.weight() } else { 0.0 }
            })
            .collect();
        // E_m = L^-1 dL_m, dL_m the unit matrix at (i, j) times the chart's dL/dc.
        let e: Vec<Vec<Vec<f64>>> = entries
            .iter()
            .zip(&jacobian)
            .map(|(&(i, j), &dj)| {
                let mut matrix = vec![vec![0.0; q]; q];
                for (row, values) in matrix.iter_mut().enumerate() {
                    values[j] = dj * inverse[row][i];
                }
                matrix
            })
            .collect();
        let ex: Vec<Vec<Vec<f64>>> = e.iter().map(|em| product(em, &x)).collect();
        let m = entries.len();
        let mut hessian = vec![vec![0.0; m]; m];
        for a in 0..m {
            for b in 0..=a {
                let mut value = frobenius(&ex[a], &ex[b])
                    + trace(&product(&product(&e[b], &e[a]), &w))
                    + trace(&product(&product(&e[a], &e[b]), &w));
                if a == b {
                    let (i, j) = entries[a];
                    if i == j {
                        // d2L_ii/dc_ii^2 = L_ii: the chart's own curvature.
                        value += gradient_lower[i][i] * lower[i][i];
                    }
                }
                hessian[a][b] = value;
                hessian[b][a] = value;
            }
        }
        (self.value(coordinates), gradient, hessian)
    }

    /// `(-log p, gradient, Hessian)` over the free coordinates of a unit that holds a cell: the
    /// same derivatives, with `dL/dc` and `d2L/dc dc'` the factor jets of the held chart instead of
    /// a unit matrix times a rate.
    fn held_term(&self, coordinates: &[f64]) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let q = self.q;
        let jets = self.held_jets(coordinates, true);
        let lower = &jets.lower;
        let inverse = lower_inverse(lower);
        let x = product(&inverse, &self.scale_lower);
        let w = product(&x, &transpose(&x));
        let gradient_lower: Vec<Vec<f64>> = product(&transpose(&inverse), &w)
            .into_iter()
            .map(|row| row.into_iter().map(|value| -value).collect())
            .collect();
        let m = coordinates.len();
        let first = |a: usize| -> Vec<Vec<f64>> {
            (0..q)
                .map(|i| (0..q).map(|j| jets.first[i][j][a]).collect())
                .collect()
        };
        let d: Vec<Vec<Vec<f64>>> = (0..m).map(first).collect();
        let e: Vec<Vec<Vec<f64>>> = d.iter().map(|da| product(&inverse, da)).collect();
        let ex: Vec<Vec<Vec<f64>>> = e.iter().map(|ea| product(ea, &x)).collect();
        let contract = |matrix: &[Vec<f64>]| frobenius(&gradient_lower, matrix);
        let mut gradient = vec![0.0; m];
        for a in 0..m {
            let log_det: f64 = (0..q).map(|i| d[a][i][i] / lower[i][i]).sum();
            gradient[a] = contract(&d[a]) + self.weight() * log_det;
        }
        let mut hessian = vec![vec![0.0; m]; m];
        for a in 0..m {
            for b in 0..=a {
                let second: Vec<Vec<f64>> = (0..q)
                    .map(|i| (0..q).map(|j| jets.second[i][j][a][b]).collect())
                    .collect();
                let log_det: f64 = (0..q)
                    .map(|i| {
                        second[i][i] / lower[i][i]
                            - d[a][i][i] * d[b][i][i] / (lower[i][i] * lower[i][i])
                    })
                    .sum();
                let value = frobenius(&ex[a], &ex[b])
                    + trace(&product(&product(&e[b], &e[a]), &w))
                    + trace(&product(&product(&e[a], &e[b]), &w))
                    + contract(&second)
                    + self.weight() * log_det;
                hessian[a][b] = value;
                hessian[b][a] = value;
            }
        }
        (self.value(coordinates), gradient, hessian)
    }

    /// The affine-invariant metric `((nu + q + 1)/2) tr(S_a S_b)`, `S = L^-1 dOmega L^-T`: the
    /// Hessian at the factor's own mode, positive definite at every point.
    pub(crate) fn metric(&self, coordinates: &[f64]) -> Vec<Vec<f64>> {
        let q = self.q;
        let held = !self.held.is_empty();
        let jets = held.then(|| self.held_jets(coordinates, false));
        let entries = if held {
            self.free_entries()
        } else {
            lower_entries(q)
        };
        let lower = match &jets {
            Some(jets) => jets.lower.clone(),
            None => lower_from_coordinates(q, coordinates),
        };
        let inverse = lower_inverse(&lower);
        let s: Vec<Vec<Vec<f64>>> = entries
            .iter()
            .enumerate()
            .map(|(a, &(i, j))| {
                let e = match &jets {
                    Some(jets) => {
                        let d: Vec<Vec<f64>> = (0..q)
                            .map(|r| (0..q).map(|c| jets.first[r][c][a]).collect())
                            .collect();
                        product(&inverse, &d)
                    }
                    None => {
                        let dj = if i == j { lower[i][i] } else { 1.0 };
                        let mut e = vec![vec![0.0; q]; q];
                        for (row, values) in e.iter_mut().enumerate() {
                            values[j] = dj * inverse[row][i];
                        }
                        e
                    }
                };
                let et = transpose(&e);
                e.iter()
                    .zip(&et)
                    .map(|(r, t)| r.iter().zip(t).map(|(u, v)| u + v).collect())
                    .collect()
            })
            .collect();
        let m = entries.len();
        let half = 0.5 * self.weight();
        let mut metric = vec![vec![0.0; m]; m];
        for a in 0..m {
            for b in 0..=a {
                let value = half * trace(&product(&s[a], &s[b]));
                metric[a][b] = value;
                metric[b][a] = value;
            }
        }
        metric
    }

    /// The prior's mode, mean (where it exists) and `E[Omega^-1]^-1`, in the plan's order.
    pub(crate) fn summaries(&self) -> InverseWishartSummaries {
        let q = self.q as f64;
        let scaled = |factor: f64| -> Vec<Vec<f64>> {
            self.scale
                .iter()
                .map(|row| row.iter().map(|value| value / factor).collect())
                .collect()
        };
        InverseWishartSummaries {
            mode: scaled(self.nu + q + 1.0),
            mean: (self.nu > q + 1.0).then(|| scaled(self.nu - q - 1.0)),
            inverse_mean_precision: scaled(self.nu),
        }
    }
}

/// What an inverse-Wishart's matrix means under each reading (`mantra prior check`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct InverseWishartSummaries {
    /// `Psi / (nu + q + 1)`.
    pub mode: Vec<Vec<f64>>,
    /// `Psi / (nu - q - 1)`; absent where `nu <= q + 1`, when the mean does not exist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<Vec<Vec<f64>>>,
    /// `E[Omega^-1]^-1 = Psi / nu`: what NONMEM's `$OMEGAP` is under its own arithmetic.
    pub inverse_mean_precision: Vec<Vec<f64>>,
}
