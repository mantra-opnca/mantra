//! Independent oracles for FREM association geometry and observed-data information (issue #213,
//! `validation/frem_geometry/`).
//!
//! Two different things are computed here and never confused:
//!
//! - **Association in the joint model.** For response effects `eta` and covariate coordinates
//!   `z_S`, the Gaussian mutual information `A(S) = I(eta; z_S) = 1/2 ln(det Omega_ee / det V_S)`
//!   in nats, its increment `A(T | S)`, and the canonical correlations, with `A(S) = -1/2 sum
//!   ln(1 - rho_j^2)`. These describe the latent distribution a joint covariance states. They are
//!   not Fisher information about any parameter.
//! - **Information in the experiment.** The exact marginal likelihood `p(y, c_O)` of a subject's
//!   responses and observed covariates under a fixed mask `O`, its score, its observed
//!   information and its expected information, with Louis' identity as a second route.
//!
//! Nothing here shares an algorithm with production. Determinants come from Gaussian elimination
//! and Goodnight's sweep (production reads Cholesky pivots of a joint factor), canonical
//! correlations from bisection on the inertia of `W - x I` (production's eigensolver is Jacobi),
//! derivatives from the dense second-order [`Jet2`] below (production uses packed graded duals),
//! and the nonlinear marginal from a tensor Gauss-Hermite rule on the crate's own Hermite nodes
//! around a finite-difference mode (production's value is one Laplace term).

#![allow(clippy::needless_range_loop)]

use crate::agq::{fd_gradient_hessian, hermite_rule};
use crate::frem::{cholesky, sweep};
use mantra_types::math;
use std::f64::consts::PI;

type Matrix = Vec<Vec<f64>>;

/// The inverse of a square matrix and `ln |det|`, by Gauss-Jordan with partial pivoting; `None`
/// where a pivot vanishes or is not finite.
pub fn reference_inverse_and_log_det(matrix: &[Vec<f64>]) -> Option<(Matrix, f64)> {
    let n = matrix.len();
    let mut a: Matrix = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    let mut log_det = 0.0;
    for c in 0..n {
        let p = (c..n)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .expect("a non-empty column");
        let d = a[p][c];
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        a.swap(c, p);
        log_det += math::ln(d.abs());
        for v in a[c].iter_mut() {
            *v /= d;
        }
        let pivot_row = a[c].clone();
        for r in 0..n {
            let f = a[r][c];
            if r != c && f != 0.0 {
                for (v, s) in a[r].iter_mut().zip(&pivot_row) {
                    *v -= f * s;
                }
            }
        }
    }
    Some((
        a.into_iter().map(|row| row[n..].to_vec()).collect(),
        log_det,
    ))
}

fn sub_matrix(matrix: &[Vec<f64>], rows: &[usize], columns: &[usize]) -> Matrix {
    rows.iter()
        .map(|&r| columns.iter().map(|&c| matrix[r][c]).collect())
        .collect()
}

fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Matrix {
    let columns = b.first().map_or(0, Vec::len);
    a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| row.iter().zip(b).map(|(x, other)| x * other[j]).sum())
                .collect()
        })
        .collect()
}

fn mat_vec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(p, q)| p * q).sum())
        .collect()
}

fn transpose(a: &[Vec<f64>], columns: usize) -> Matrix {
    (0..columns)
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn trace_of_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let n = a.len();
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            total += a[i][j] * b[j][i];
        }
    }
    total
}

/// The eigenvalues of a real symmetric matrix, largest first, by bisection on the inertia of
/// `A - x I` (Sylvester's law: the number of negative pivots of its `L D L^T` elimination is the
/// number of eigenvalues below `x`), between the Gershgorin bounds. Clustered and repeated
/// eigenvalues cost nothing extra; no rotation or iteration on the matrix itself is used.
pub fn reference_symmetric_eigenvalues(matrix: &[Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    let radius = |i: usize| -> f64 {
        (0..n)
            .filter(|&j| j != i)
            .map(|j| matrix[i][j].abs())
            .sum::<f64>()
    };
    let low = (0..n)
        .map(|i| matrix[i][i] - radius(i))
        .fold(f64::INFINITY, f64::min);
    let high = (0..n)
        .map(|i| matrix[i][i] + radius(i))
        .fold(f64::NEG_INFINITY, f64::max);
    let scale = low.abs().max(high.abs()).max(f64::MIN_POSITIVE);
    let below = |x: f64| -> usize {
        let mut a: Matrix = matrix.to_vec();
        for i in 0..n {
            a[i][i] -= x;
        }
        let mut negative = 0;
        for c in 0..n {
            // A zero pivot sits exactly on an eigenvalue of a leading block; a pivot one rounding
            // below it decides the count the same way as any other `x` in the limit from above.
            if a[c][c] == 0.0 {
                a[c][c] = -f64::EPSILON * scale;
            }
            if a[c][c] < 0.0 {
                negative += 1;
            }
            for r in c + 1..n {
                let f = a[r][c] / a[c][c];
                for j in c..n {
                    a[r][j] -= f * a[c][j];
                }
            }
        }
        negative
    };
    (0..n)
        .map(|rank| {
            // The eigenvalue with exactly `n - 1 - rank` eigenvalues below it.
            let wanted = n - 1 - rank;
            let (mut lo, mut hi) = (low - scale * 1e-12, high + scale * 1e-12);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi {
                    break;
                }
                if below(mid) > wanted {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            0.5 * (lo + hi)
        })
        .collect()
}

/// A subset's association with the response effects.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceAssociation {
    /// `A(S) = I(eta; z_S)` in nats, from determinants.
    pub nats: f64,
    /// `rho_j^2`, largest first, one per response effect (zeros past `min(q, |S|)`), exactly as
    /// the eigenvalues come: a value a rounding below zero or above one is reported, not clipped.
    pub squared_canonical_correlations: Vec<f64>,
    /// `min_j (1 - rho_j^2)`: how far the conditional covariance is from losing rank.
    pub smallest_unexplained: f64,
}

/// `ln det` of the remaining covariance of the response effects given `subset`.
fn remaining_log_det(omega: &[Vec<f64>], responses: usize, subset: &[usize]) -> Option<f64> {
    let mut swept = omega.to_vec();
    for &k in subset {
        if swept[responses + k][responses + k] == 0.0 {
            return None;
        }
        sweep(&mut swept, responses + k);
    }
    let rows: Vec<usize> = (0..responses).collect();
    reference_inverse_and_log_det(&sub_matrix(&swept, &rows, &rows)).map(|(_, log_det)| log_det)
}

/// The association of the response effects (the first `responses` rows of the joint covariance
/// `omega`) with the covariate coordinates `subset`; `None` where a block is singular.
pub fn reference_frem_association(
    omega: &[Vec<f64>],
    responses: usize,
    subset: &[usize],
) -> Option<ReferenceAssociation> {
    let rows: Vec<usize> = (0..responses).collect();
    let marginal = sub_matrix(omega, &rows, &rows);
    let nats = 0.5
        * (remaining_log_det(omega, responses, &[])?
            - remaining_log_det(omega, responses, subset)?);
    // W = L^-1 (Omega_ee - V_S) L^-T with Omega_ee = L L^T: its eigenvalues are rho^2.
    let (_, remaining) = crate::frem::reference_frem_conditional_moments(omega, responses, subset);
    let lower = cholesky(&marginal);
    let (lower_inverse, _) = reference_inverse_and_log_det(&lower)?;
    let explained: Matrix = (0..responses)
        .map(|i| {
            (0..responses)
                .map(|j| marginal[i][j] - remaining[i][j])
                .collect()
        })
        .collect();
    let whitened = mat_mul(
        &mat_mul(&lower_inverse, &explained),
        &transpose(&lower_inverse, responses),
    );
    let symmetric: Matrix = (0..responses)
        .map(|i| {
            (0..responses)
                .map(|j| 0.5 * (whitened[i][j] + whitened[j][i]))
                .collect()
        })
        .collect();
    let squared = reference_symmetric_eigenvalues(&symmetric);
    let smallest_unexplained = squared
        .iter()
        .map(|r| 1.0 - r)
        .fold(f64::INFINITY, f64::min);
    Some(ReferenceAssociation {
        nats,
        squared_canonical_correlations: squared,
        smallest_unexplained,
    })
}

/// `A(T | S) = I(eta; z_T | z_S) = 1/2 ln(det V_S / det V_{S u T})` in nats.
pub fn reference_frem_incremental_association(
    omega: &[Vec<f64>],
    responses: usize,
    given: &[usize],
    added: &[usize],
) -> Option<f64> {
    let mut both = given.to_vec();
    both.extend(added.iter().filter(|k| !given.contains(k)));
    Some(
        0.5 * (remaining_log_det(omega, responses, given)?
            - remaining_log_det(omega, responses, &both)?),
    )
}

/// The position of the cell `(a, b)` in the row-major lower half-vectorization of a symmetric
/// matrix: `(0,0), (1,0), (1,1), (2,0), ...`.
pub fn vech_index(a: usize, b: usize) -> usize {
    let (row, column) = if a >= b { (a, b) } else { (b, a) };
    row * (row + 1) / 2 + column
}

/// The derivatives of the conditioning map of a subset with respect to the cells of the joint
/// covariance, in [`vech_index`] order (an off-diagonal cell moves both of its entries).
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceConditioningJacobian {
    /// `coefficients[r][s][cell] = d B_S[r][s] / d Omega_cell`.
    pub coefficients: Vec<Vec<Vec<f64>>>,
    /// `remaining[r][c][cell] = d V_S[r][c] / d Omega_cell`.
    pub remaining: Vec<Vec<Vec<f64>>>,
    /// `association[cell] = d A(S) / d Omega_cell`.
    pub association: Vec<f64>,
}

/// The conditioning map's Jacobian in closed form:
///
/// ```text
/// dB = dOmega_eS Omega_SS^-1 - B dOmega_SS Omega_SS^-1
/// dV = dOmega_ee - dOmega_eS B' - B dOmega_Se + B dOmega_SS B'
/// dA = 1/2 tr(Omega_ee^-1 dOmega_ee) - 1/2 tr(V^-1 dV)
/// ```
pub fn reference_frem_conditioning_jacobian(
    omega: &[Vec<f64>],
    responses: usize,
    subset: &[usize],
) -> Option<ReferenceConditioningJacobian> {
    let dimension = omega.len();
    let cells = dimension * (dimension + 1) / 2;
    let rows: Vec<usize> = (0..responses).collect();
    let columns: Vec<usize> = subset.iter().map(|&k| responses + k).collect();
    let (subset_inverse, _) =
        reference_inverse_and_log_det(&sub_matrix(omega, &columns, &columns))?;
    let (b, v) = crate::frem::reference_frem_conditional_moments(omega, responses, subset);
    let (marginal_inverse, _) = reference_inverse_and_log_det(&sub_matrix(omega, &rows, &rows))?;
    let (remaining_inverse, _) = reference_inverse_and_log_det(&v)?;
    let s = subset.len();
    let mut coefficients = vec![vec![vec![0.0; cells]; s]; responses];
    let mut remaining = vec![vec![vec![0.0; cells]; responses]; responses];
    let mut association = vec![0.0; cells];
    for a in 0..dimension {
        for c in 0..=a {
            let cell = vech_index(a, c);
            let mut d = vec![vec![0.0; dimension]; dimension];
            d[a][c] = 1.0;
            d[c][a] = 1.0;
            let d_ee = sub_matrix(&d, &rows, &rows);
            let d_es = sub_matrix(&d, &rows, &columns);
            let d_ss = sub_matrix(&d, &columns, &columns);
            let b_dss = mat_mul(&b, &d_ss);
            let numerator: Matrix = (0..responses)
                .map(|r| (0..s).map(|k| d_es[r][k] - b_dss[r][k]).collect())
                .collect();
            let db = mat_mul(&numerator, &subset_inverse);
            let b_transpose = transpose(&b, s);
            let des_bt = mat_mul(&d_es, &b_transpose);
            let b_dss_bt = mat_mul(&b_dss, &b_transpose);
            let mut dv = vec![vec![0.0; responses]; responses];
            for r in 0..responses {
                for k in 0..responses {
                    dv[r][k] = d_ee[r][k] - des_bt[r][k] - des_bt[k][r] + b_dss_bt[r][k];
                }
            }
            for r in 0..responses {
                for k in 0..s {
                    coefficients[r][k][cell] = db[r][k];
                }
                for k in 0..responses {
                    remaining[r][k][cell] = dv[r][k];
                }
            }
            association[cell] = 0.5 * trace_of_product(&marginal_inverse, &d_ee)
                - 0.5 * trace_of_product(&remaining_inverse, &dv);
        }
    }
    Some(ReferenceConditioningJacobian {
        coefficients,
        remaining,
        association,
    })
}

/// The delta-method variance `g' I^-1 g` of a scalar with gradient `g` under an information
/// matrix `I` over every coordinate, nuisance coordinates included: the inverse of the efficient
/// information for that scalar. It is not `g_S' (I_SS)^-1 g_S` on a principal submatrix, which is
/// the variance with the other coordinates known.
pub fn reference_delta_variance(information: &[Vec<f64>], gradient: &[f64]) -> Option<f64> {
    let (inverse, _) = reference_inverse_and_log_det(information)?;
    Some(dot(gradient, &mat_vec(&inverse, gradient)))
}

/// Value plus dense first and second partial derivatives in `m` coordinates: the second-order
/// counterpart of [`crate::jet::Jet3`], which carries a third order nothing here reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Jet2 {
    pub m: usize,
    pub v: f64,
    /// `g[i] = d f / d x_i`.
    pub g: Vec<f64>,
    /// `h[i*m + j] = d^2 f / d x_i d x_j`, both halves stored.
    pub h: Vec<f64>,
}

impl Jet2 {
    pub fn constant(m: usize, v: f64) -> Self {
        Jet2 {
            m,
            v,
            g: vec![0.0; m],
            h: vec![0.0; m * m],
        }
    }

    /// The coordinate function `x_index`, evaluated at `v`.
    pub fn variable(m: usize, index: usize, v: f64) -> Self {
        let mut jet = Jet2::constant(m, v);
        jet.g[index] = 1.0;
        jet
    }

    pub fn h_at(&self, i: usize, j: usize) -> f64 {
        self.h[i * self.m + j]
    }

    fn zip(&self, other: &Jet2, f: impl Fn(f64, f64) -> f64) -> Jet2 {
        assert_eq!(self.m, other.m, "jets over different coordinate counts");
        let pair = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| f(*x, *y)).collect();
        Jet2 {
            m: self.m,
            v: f(self.v, other.v),
            g: pair(&self.g, &other.g),
            h: pair(&self.h, &other.h),
        }
    }

    pub fn add(&self, other: &Jet2) -> Jet2 {
        self.zip(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Jet2) -> Jet2 {
        self.zip(other, |a, b| a - b)
    }

    pub fn scale(&self, factor: f64) -> Jet2 {
        Jet2 {
            m: self.m,
            v: self.v * factor,
            g: self.g.iter().map(|x| x * factor).collect(),
            h: self.h.iter().map(|x| x * factor).collect(),
        }
    }

    pub fn neg(&self) -> Jet2 {
        self.scale(-1.0)
    }

    pub fn add_constant(&self, c: f64) -> Jet2 {
        let mut out = self.clone();
        out.v += c;
        out
    }

    /// Leibniz' product rule through second order.
    pub fn mul(&self, other: &Jet2) -> Jet2 {
        assert_eq!(self.m, other.m, "jets over different coordinate counts");
        let m = self.m;
        let (a, b) = (self, other);
        let mut out = Jet2::constant(m, a.v * b.v);
        for i in 0..m {
            out.g[i] = a.v * b.g[i] + a.g[i] * b.v;
            for j in 0..m {
                out.h[i * m + j] =
                    a.v * b.h[i * m + j] + a.h[i * m + j] * b.v + a.g[i] * b.g[j] + a.g[j] * b.g[i];
            }
        }
        out
    }

    /// `f(self)` given `f`, `f'`, `f''` at `self.v`.
    pub fn compose(&self, f0: f64, f1: f64, f2: f64) -> Jet2 {
        let m = self.m;
        let mut out = Jet2::constant(m, f0);
        for i in 0..m {
            out.g[i] = f1 * self.g[i];
            for j in 0..m {
                out.h[i * m + j] = f1 * self.h[i * m + j] + f2 * self.g[i] * self.g[j];
            }
        }
        out
    }

    pub fn exp(&self) -> Jet2 {
        let e = math::exp(self.v);
        self.compose(e, e, e)
    }

    pub fn ln(&self) -> Jet2 {
        let x = self.v;
        self.compose(math::ln(x), 1.0 / x, -1.0 / (x * x))
    }

    pub fn recip(&self) -> Jet2 {
        let x = self.v;
        self.compose(1.0 / x, -1.0 / (x * x), 2.0 / (x * x * x))
    }

    pub fn sqrt(&self) -> Jet2 {
        let r = self.v.sqrt();
        self.compose(r, 0.5 / r, -0.25 / (r * self.v))
    }

    pub fn div(&self, other: &Jet2) -> Jet2 {
        self.mul(&other.recip())
    }

    /// The Hessian as a matrix.
    pub fn hessian(&self) -> Matrix {
        (0..self.m)
            .map(|i| (0..self.m).map(|j| self.h_at(i, j)).collect())
            .collect()
    }
}

/// The lower Cholesky factor of a symmetric matrix of jets, by the textbook recurrence.
pub fn jet_cholesky(matrix: &[Vec<Jet2>]) -> Vec<Vec<Jet2>> {
    let n = matrix.len();
    let mut lower: Vec<Vec<Jet2>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row: Vec<Jet2> = Vec::with_capacity(i + 1);
        for j in 0..=i {
            let mut partial = Jet2::constant(matrix[i][j].m, 0.0);
            for c in 0..j {
                partial = partial.add(&row[c].mul(if i == j { &row[c] } else { &lower[j][c] }));
            }
            let rest = matrix[i][j].sub(&partial);
            row.push(if i == j {
                rest.sqrt()
            } else {
                rest.div(&lower[j][j])
            });
        }
        lower.push(row);
    }
    lower
}

/// `ln N(deviation; 0, L L^T)` over `m` coordinates, for a lower factor `L` of jets.
pub fn jet_gaussian_loglik(m: usize, deviation: &[Jet2], lower: &[Vec<Jet2>]) -> Jet2 {
    let n = deviation.len();
    let mut total = Jet2::constant(m, -0.5 * n as f64 * math::ln(2.0 * PI));
    let mut whitened: Vec<Jet2> = Vec::with_capacity(n);
    for i in 0..n {
        let mut rest = deviation[i].clone();
        for c in 0..i {
            rest = rest.sub(&lower[i][c].mul(&whitened[c]));
        }
        let w = rest.div(&lower[i][i]);
        total = total.sub(&w.mul(&w).scale(0.5)).sub(&lower[i][i].ln());
        whitened.push(w);
    }
    total
}

/// `ln N(y; mean, variance)` for one record.
pub fn jet_normal_loglik(y: f64, mean: &Jet2, variance: &Jet2) -> Jet2 {
    let residual = mean.neg().add_constant(y);
    residual
        .mul(&residual)
        .div(variance)
        .add(&variance.ln())
        .scale(-0.5)
        .add_constant(-0.5 * math::ln(2.0 * PI))
}

/// `ln N(y; mean, sd^2)` for one record from its standard deviation: the same density as
/// [`jet_normal_loglik`], finite down to a standard deviation whose square would underflow.
pub fn jet_normal_loglik_sd(y: f64, mean: &Jet2, sd: &Jet2) -> Jet2 {
    let standardized = mean.neg().add_constant(y).div(sd);
    standardized
        .mul(&standardized)
        .scale(-0.5)
        .sub(&sd.ln())
        .add_constant(-0.5 * math::ln(2.0 * PI))
}

/// The one-compartment oral concentration `D/V ka/(ka - k) (exp(-k t) - exp(-ka t))`, `k =
/// CL/V`, away from `ka = k`. Within `1e-8` of the equal-rate limit, or where a rate is not a
/// number, it has no value here: the result is not a number, which a quadrature reads as a node
/// without a density.
pub fn jet_one_compartment_oral(dose: f64, cl: &Jet2, v: &Jet2, ka: &Jet2, time: f64) -> Jet2 {
    let k = cl.div(v);
    // Written so that a rate that is not a number fails the test as well.
    let separated = (ka.v - k.v).abs() > 1e-8;
    if !separated {
        return Jet2::constant(cl.m, f64::NAN);
    }
    let decay = k.scale(-time).exp().sub(&ka.scale(-time).exp());
    ka.div(&ka.sub(&k)).mul(&decay).div(v).scale(dose)
}

/// The conditioning map of a subset on a joint covariance of jets, by sweeping it: `(B_S, V_S,
/// A(S))`, each a function of whatever coordinates the covariance was written in.
pub fn jet_frem_conditioning(
    omega: &[Vec<Jet2>],
    responses: usize,
    subset: &[usize],
) -> (Vec<Vec<Jet2>>, Vec<Vec<Jet2>>, Jet2) {
    let n = omega.len();
    let m = omega[0][0].m;
    let mut swept: Vec<Vec<Jet2>> = omega.to_vec();
    for &k in subset {
        let p = responses + k;
        let pivot = swept[p][p].clone();
        let before = swept.clone();
        for i in 0..n {
            for j in 0..n {
                swept[i][j] = if i == p && j == p {
                    pivot.recip().neg()
                } else if i == p || j == p {
                    before[i][j].div(&pivot)
                } else {
                    before[i][j].sub(&before[i][p].mul(&before[p][j]).div(&pivot))
                };
            }
        }
    }
    let coefficients = (0..responses)
        .map(|r| {
            subset
                .iter()
                .map(|&k| swept[r][responses + k].clone())
                .collect()
        })
        .collect();
    let remaining: Vec<Vec<Jet2>> = (0..responses)
        .map(|r| (0..responses).map(|c| swept[r][c].clone()).collect())
        .collect();
    let marginal: Vec<Vec<Jet2>> = (0..responses)
        .map(|r| (0..responses).map(|c| omega[r][c].clone()).collect())
        .collect();
    let log_det = |matrix: &[Vec<Jet2>]| -> Jet2 {
        let lower = jet_cholesky(matrix);
        (0..matrix.len()).fold(Jet2::constant(m, 0.0), |sum, i| {
            sum.add(&lower[i][i].ln().scale(2.0))
        })
    };
    let association = log_det(&marginal).sub(&log_det(&remaining)).scale(0.5);
    (coefficients, remaining, association)
}

/// One subject of a linear-Gaussian FREM: `y = X beta + Z eta + eps`, `eps ~ N(0, sigma2 I)`,
/// and covariate coordinates `z = mu + zeta` with `(eta, zeta) ~ N(0, Omega)`; `covariates[k]`
/// is `None` where the mask leaves covariate `k` unobserved.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceLinearFremSubject {
    pub y: Vec<f64>,
    /// `design[i][j] = d E[y_i] / d beta_j`.
    pub design: Vec<Vec<f64>>,
    /// `loading[i][j] = d y_i / d eta_j`.
    pub loading: Vec<Vec<f64>>,
    pub covariates: Vec<Option<f64>>,
}

/// A linear-Gaussian FREM's parameters. Its natural coordinates are `[beta; sigma2; mu;
/// vech(Omega)]` ([`vech_index`] order).
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceLinearFremPoint {
    pub beta: Vec<f64>,
    pub sigma2: f64,
    pub mu: Vec<f64>,
    pub omega: Vec<Vec<f64>>,
}

impl ReferenceLinearFremPoint {
    pub fn natural(&self) -> Vec<f64> {
        let mut out = self.beta.clone();
        out.push(self.sigma2);
        out.extend(&self.mu);
        for a in 0..self.omega.len() {
            for b in 0..=a {
                out.push(self.omega[a][b]);
            }
        }
        out
    }

    /// The point at natural coordinates, for `fixed` fixed effects and `covariates` covariates.
    pub fn at_natural(natural: &[f64], fixed: usize, covariates: usize) -> Self {
        let cells = natural.len() - fixed - 1 - covariates;
        let dimension = (0..).find(|d| d * (d + 1) / 2 >= cells).expect("a size");
        assert_eq!(
            dimension * (dimension + 1) / 2,
            cells,
            "not a half-vectorization"
        );
        let offset = fixed + 1 + covariates;
        let omega = (0..dimension)
            .map(|a| {
                (0..dimension)
                    .map(|b| natural[offset + vech_index(a, b)])
                    .collect()
            })
            .collect();
        ReferenceLinearFremPoint {
            beta: natural[..fixed].to_vec(),
            sigma2: natural[fixed],
            mu: natural[fixed + 1..offset].to_vec(),
            omega,
        }
    }
}

/// The stacked observed vector `(y, z_O)` of a subject at a point: its residual, its covariance
/// and their derivatives over the natural coordinates (both are linear in them).
struct Stacked {
    residual: Vec<f64>,
    covariance: Matrix,
    /// Per natural coordinate, `d mean / d coordinate`.
    mean_derivative: Vec<Vec<f64>>,
    /// Per natural coordinate, `d covariance / d coordinate`.
    covariance_derivative: Vec<Matrix>,
}

fn stacked(subject: &ReferenceLinearFremSubject, point: &ReferenceLinearFremPoint) -> Stacked {
    let n = subject.y.len();
    let p = point.beta.len();
    let covariates = point.mu.len();
    let latent = point.omega.len();
    let q = latent - covariates;
    let observed: Vec<usize> = (0..covariates)
        .filter(|&k| subject.covariates[k].is_some())
        .collect();
    let size = n + observed.len();
    // The stacked loading over (eta, zeta).
    let mut loading = vec![vec![0.0; latent]; size];
    let mut residual = vec![0.0; size];
    for i in 0..n {
        loading[i][..q].copy_from_slice(&subject.loading[i]);
        residual[i] = subject.y[i] - dot(&subject.design[i], &point.beta);
    }
    for (position, &k) in observed.iter().enumerate() {
        loading[n + position][q + k] = 1.0;
        residual[n + position] = subject.covariates[k].expect("observed") - point.mu[k];
    }
    let loading_transpose = transpose(&loading, latent);
    let mut covariance = mat_mul(&mat_mul(&loading, &point.omega), &loading_transpose);
    for i in 0..n {
        covariance[i][i] += point.sigma2;
    }
    let coordinates = p + 1 + covariates + latent * (latent + 1) / 2;
    let mut mean_derivative = vec![vec![0.0; size]; coordinates];
    let mut covariance_derivative = vec![vec![vec![0.0; size]; size]; coordinates];
    for j in 0..p {
        for i in 0..n {
            mean_derivative[j][i] = subject.design[i][j];
        }
    }
    for i in 0..n {
        covariance_derivative[p][i][i] = 1.0;
    }
    for (position, &k) in observed.iter().enumerate() {
        mean_derivative[p + 1 + k][n + position] = 1.0;
    }
    for a in 0..latent {
        for b in 0..=a {
            let target = &mut covariance_derivative[p + 1 + covariates + vech_index(a, b)];
            for i in 0..size {
                for j in 0..size {
                    target[i][j] = loading[i][a] * loading[j][b]
                        + if a == b {
                            0.0
                        } else {
                            loading[i][b] * loading[j][a]
                        };
                }
            }
        }
    }
    Stacked {
        residual,
        covariance,
        mean_derivative,
        covariance_derivative,
    }
}

/// The exact `ln p(y, z_O)` of a linear-Gaussian FREM subject.
pub fn reference_linear_frem_loglik(
    subject: &ReferenceLinearFremSubject,
    point: &ReferenceLinearFremPoint,
) -> Option<f64> {
    let s = stacked(subject, point);
    let (inverse, log_det) = reference_inverse_and_log_det(&s.covariance)?;
    Some(
        -0.5 * s.residual.len() as f64 * math::ln(2.0 * PI)
            - 0.5 * log_det
            - 0.5 * dot(&s.residual, &mat_vec(&inverse, &s.residual)),
    )
}

/// The score, the observed information `-d2 ln p(y, z_O)` and the expected information `E[s s']`
/// of one subject over the natural coordinates, in closed form.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceLinearFremInformation {
    pub score: Vec<f64>,
    pub observed: Matrix,
    /// Depends on the design and the mask alone, never on `y` or the covariate values.
    pub expected: Matrix,
}

/// With `r` the stacked residual, `S` its covariance, `m_k` and `S_k` their derivatives:
///
/// ```text
/// s_k   = m_k' S^-1 r + 1/2 r' S^-1 S_k S^-1 r - 1/2 tr(S^-1 S_k)
/// J_kl  = m_k' S^-1 m_l + m_k' S^-1 S_l S^-1 r + m_l' S^-1 S_k S^-1 r
///         + r' S^-1 S_k S^-1 S_l S^-1 r - 1/2 tr(S^-1 S_k S^-1 S_l)
/// I_kl  = m_k' S^-1 m_l + 1/2 tr(S^-1 S_k S^-1 S_l)
/// ```
pub fn reference_linear_frem_information(
    subject: &ReferenceLinearFremSubject,
    point: &ReferenceLinearFremPoint,
) -> Option<ReferenceLinearFremInformation> {
    let s = stacked(subject, point);
    let (inverse, _) = reference_inverse_and_log_det(&s.covariance)?;
    let coordinates = s.mean_derivative.len();
    let alpha = mat_vec(&inverse, &s.residual);
    // S^-1 S_k, S_k alpha and S^-1 m_k, once per coordinate.
    let scaled: Vec<Matrix> = s
        .covariance_derivative
        .iter()
        .map(|d| mat_mul(&inverse, d))
        .collect();
    let on_alpha: Vec<Vec<f64>> = s
        .covariance_derivative
        .iter()
        .map(|d| mat_vec(d, &alpha))
        .collect();
    let mean_scaled: Vec<Vec<f64>> = s
        .mean_derivative
        .iter()
        .map(|d| mat_vec(&inverse, d))
        .collect();
    let trace = |a: &Matrix| -> f64 { (0..a.len()).map(|i| a[i][i]).sum() };
    let score = (0..coordinates)
        .map(|k| {
            dot(&s.mean_derivative[k], &alpha) + 0.5 * dot(&alpha, &on_alpha[k])
                - 0.5 * trace(&scaled[k])
        })
        .collect();
    let mut observed = vec![vec![0.0; coordinates]; coordinates];
    let mut expected = vec![vec![0.0; coordinates]; coordinates];
    for k in 0..coordinates {
        for l in 0..coordinates {
            let mean = dot(&s.mean_derivative[k], &mean_scaled[l]);
            let pair = trace_of_product(&scaled[k], &scaled[l]);
            expected[k][l] = mean + 0.5 * pair;
            observed[k][l] = mean
                + dot(&mean_scaled[k], &on_alpha[l])
                + dot(&mean_scaled[l], &on_alpha[k])
                + dot(&on_alpha[k], &mat_vec(&inverse, &on_alpha[l]))
                - 0.5 * pair;
        }
    }
    Some(ReferenceLinearFremInformation {
        score,
        observed,
        expected,
    })
}

/// `ln p(y, z_O)` of a linear-Gaussian FREM subject with its parameters written as jets of any
/// coordinates: the route to a score and an observed information in a chart other than the
/// natural one.
pub fn jet_linear_frem_loglik(
    subject: &ReferenceLinearFremSubject,
    beta: &[Jet2],
    sigma2: &Jet2,
    mu: &[Jet2],
    omega: &[Vec<Jet2>],
) -> Jet2 {
    let m = sigma2.m;
    let n = subject.y.len();
    let covariates = mu.len();
    let q = omega.len() - covariates;
    let observed: Vec<usize> = (0..covariates)
        .filter(|&k| subject.covariates[k].is_some())
        .collect();
    let size = n + observed.len();
    let mut loading = vec![vec![0.0; omega.len()]; size];
    let mut deviation: Vec<Jet2> = Vec::with_capacity(size);
    for i in 0..n {
        loading[i][..q].copy_from_slice(&subject.loading[i]);
        let mean = (0..beta.len()).fold(Jet2::constant(m, 0.0), |sum, j| {
            sum.add(&beta[j].scale(subject.design[i][j]))
        });
        deviation.push(mean.neg().add_constant(subject.y[i]));
    }
    for (position, &k) in observed.iter().enumerate() {
        loading[n + position][q + k] = 1.0;
        deviation.push(
            mu[k]
                .neg()
                .add_constant(subject.covariates[k].expect("observed")),
        );
    }
    let covariance: Vec<Vec<Jet2>> = (0..size)
        .map(|i| {
            (0..size)
                .map(|j| {
                    let mut cell = Jet2::constant(m, 0.0);
                    for a in 0..omega.len() {
                        for b in 0..omega.len() {
                            let weight = loading[i][a] * loading[j][b];
                            if weight != 0.0 {
                                cell = cell.add(&omega[a][b].scale(weight));
                            }
                        }
                    }
                    if i == j && i < n {
                        cell.add(sigma2)
                    } else {
                        cell
                    }
                })
                .collect()
        })
        .collect();
    jet_gaussian_loglik(m, &deviation, &jet_cholesky(&covariance))
}

/// Louis' identity for one subject: the observed information as the conditional expectation of
/// the complete-data information less the conditional covariance of the complete-data score.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceLouisTerms {
    /// Fisher's identity: `E[d ln p_complete | observed]`.
    pub score: Vec<f64>,
    /// `E[-d2 ln p_complete | observed]`.
    pub expected_complete: Matrix,
    /// `Cov[d ln p_complete | observed]`: the information the unobserved quantities carry away.
    pub missing: Matrix,
    /// `expected_complete - missing`.
    pub information: Matrix,
}

/// Louis' identity for a linear-Gaussian FREM subject over the natural coordinates, with the
/// complete data `(y, eta, z)`: the latent vector is the response effects **and the missing
/// covariates**. The complete-data score and Hessian are quadratic polynomials of the latent
/// vector, recovered exactly from jets at `1 + 2d + d(d-1)/2` points, and their moments under
/// the Gaussian posterior are closed forms (`E[x'Cx] = tr(CP)`, `Cov[b'x + x'Cx, c'x + x'Dx] =
/// b'Pc + 2 tr(CPDP)` about the posterior mean).
pub fn reference_linear_frem_louis(
    subject: &ReferenceLinearFremSubject,
    point: &ReferenceLinearFremPoint,
) -> Option<ReferenceLouisTerms> {
    let p = point.beta.len();
    let covariates = point.mu.len();
    let latent = point.omega.len();
    let q = latent - covariates;
    let n = subject.y.len();
    let m = p + 1 + covariates + latent * (latent + 1) / 2;
    let observed: Vec<usize> = (0..covariates)
        .filter(|&k| subject.covariates[k].is_some())
        .collect();
    let missing: Vec<usize> = (0..covariates)
        .filter(|&k| subject.covariates[k].is_none())
        .collect();
    // The latent vector's positions in (eta, z), and its posterior N(mean, covariance).
    let kept: Vec<usize> = (0..q).chain(missing.iter().map(|&k| q + k)).collect();
    let seen: Vec<usize> = observed.iter().map(|&k| q + k).collect();
    let d = kept.len();
    let (seen_inverse, _) = reference_inverse_and_log_det(&sub_matrix(&point.omega, &seen, &seen))?;
    let gain = mat_mul(&sub_matrix(&point.omega, &kept, &seen), &seen_inverse);
    let seen_deviation: Vec<f64> = observed
        .iter()
        .map(|&k| subject.covariates[k].expect("observed") - point.mu[k])
        .collect();
    let shift = mat_vec(&gain, &seen_deviation);
    let prior_mean: Vec<f64> = kept
        .iter()
        .enumerate()
        .map(|(i, &position)| {
            shift[i]
                + if position < q {
                    0.0
                } else {
                    point.mu[position - q]
                }
        })
        .collect();
    let mut prior_covariance = sub_matrix(&point.omega, &kept, &kept);
    if !seen.is_empty() {
        let back = mat_mul(&gain, &sub_matrix(&point.omega, &seen, &kept));
        for i in 0..d {
            for j in 0..d {
                prior_covariance[i][j] -= back[i][j];
            }
        }
    }
    let (mut precision, _) = reference_inverse_and_log_det(&prior_covariance)?;
    let mut rhs = mat_vec(&precision, &prior_mean);
    for i in 0..n {
        let residual = subject.y[i] - dot(&subject.design[i], &point.beta);
        for a in 0..q {
            rhs[a] += subject.loading[i][a] * residual / point.sigma2;
            for b in 0..q {
                precision[a][b] += subject.loading[i][a] * subject.loading[i][b] / point.sigma2;
            }
        }
    }
    let (posterior, _) = reference_inverse_and_log_det(&precision)?;
    let mean = mat_vec(&posterior, &rhs);

    // The complete-data log-density as a jet of the natural coordinates at a latent point.
    let beta: Vec<Jet2> = (0..p)
        .map(|j| Jet2::variable(m, j, point.beta[j]))
        .collect();
    let sigma2 = Jet2::variable(m, p, point.sigma2);
    let mu: Vec<Jet2> = (0..covariates)
        .map(|k| Jet2::variable(m, p + 1 + k, point.mu[k]))
        .collect();
    let omega: Vec<Vec<Jet2>> = (0..latent)
        .map(|a| {
            (0..latent)
                .map(|b| {
                    Jet2::variable(m, p + 1 + covariates + vech_index(a, b), point.omega[a][b])
                })
                .collect()
        })
        .collect();
    let lower = jet_cholesky(&omega);
    let complete = |x: &[f64]| -> Jet2 {
        let mut full = vec![0.0; latent];
        for (i, &position) in kept.iter().enumerate() {
            full[position] = x[i];
        }
        for &k in &observed {
            full[q + k] = subject.covariates[k].expect("observed");
        }
        let mut total = Jet2::constant(m, 0.0);
        for i in 0..n {
            let fixed = (0..p).fold(Jet2::constant(m, 0.0), |sum, j| {
                sum.add(&beta[j].scale(subject.design[i][j]))
            });
            let random = dot(&subject.loading[i], &full[..q]);
            total = total.add(&jet_normal_loglik(
                subject.y[i],
                &fixed.add_constant(random),
                &sigma2,
            ));
        }
        let deviation: Vec<Jet2> = (0..latent)
            .map(|a| {
                if a < q {
                    Jet2::constant(m, full[a])
                } else {
                    mu[a - q].neg().add_constant(full[a])
                }
            })
            .collect();
        total.add(&jet_gaussian_loglik(m, &deviation, &lower))
    };
    let at = |moves: &[(usize, f64)]| -> Jet2 {
        let mut x = mean.clone();
        for &(i, step) in moves {
            x[i] += step;
        }
        complete(&x)
    };
    // p(delta) = a + b'delta + delta'C delta for every derivative entry at once.
    let a = at(&[]);
    let plus: Vec<Jet2> = (0..d).map(|i| at(&[(i, 1.0)])).collect();
    let minus: Vec<Jet2> = (0..d).map(|i| at(&[(i, -1.0)])).collect();
    let linear: Vec<Jet2> = (0..d).map(|i| plus[i].sub(&minus[i]).scale(0.5)).collect();
    let mut curvature: Vec<Vec<Jet2>> = vec![vec![Jet2::constant(m, 0.0); d]; d];
    for i in 0..d {
        curvature[i][i] = plus[i].add(&minus[i]).scale(0.5).sub(&a);
    }
    for i in 0..d {
        for j in 0..i {
            let both = at(&[(i, 1.0), (j, 1.0)]);
            let cell = both
                .sub(&a)
                .sub(&linear[i])
                .sub(&linear[j])
                .sub(&curvature[i][i])
                .sub(&curvature[j][j])
                .scale(0.5);
            curvature[i][j] = cell.clone();
            curvature[j][i] = cell;
        }
    }
    // E[p] = a + tr(C P), entry by entry of the jet.
    let mut expected = a.clone();
    for i in 0..d {
        for j in 0..d {
            expected = expected.add(&curvature[i][j].scale(posterior[i][j]));
        }
    }
    let score = expected.g.clone();
    let expected_complete: Matrix = (0..m)
        .map(|k| (0..m).map(|l| -expected.h_at(k, l)).collect())
        .collect();
    // Per coordinate k: b_k (length d) and C_k P (d x d).
    let slopes: Vec<Vec<f64>> = (0..m)
        .map(|k| (0..d).map(|i| linear[i].g[k]).collect())
        .collect();
    let curved: Vec<Matrix> = (0..m)
        .map(|k| {
            let c: Matrix = (0..d)
                .map(|i| (0..d).map(|j| curvature[i][j].g[k]).collect())
                .collect();
            mat_mul(&c, &posterior)
        })
        .collect();
    let mut missing_information = vec![vec![0.0; m]; m];
    let mut information = vec![vec![0.0; m]; m];
    for k in 0..m {
        let spread = mat_vec(&posterior, &slopes[k]);
        for l in 0..m {
            missing_information[k][l] =
                dot(&spread, &slopes[l]) + 2.0 * trace_of_product(&curved[k], &curved[l]);
            information[k][l] = expected_complete[k][l] - missing_information[k][l];
        }
    }
    Some(ReferenceLouisTerms {
        score,
        expected_complete,
        missing: missing_information,
        information,
    })
}

/// The joint Gaussian part of a FREM whose response model is not linear: the joint covariance of
/// `(eta, zeta)` and the covariate means as jets of the caller's coordinates, and one subject's
/// covariate coordinates (`None` where the mask leaves one unobserved).
pub struct ReferenceFremJoint<'a> {
    pub omega: &'a [Vec<Jet2>],
    pub mu: &'a [Jet2],
    pub covariates: &'a [Option<f64>],
}

/// Where a subject's quadrature is centred: a point near the minimum of `objective` over `q`
/// coordinates, by damped Newton steps on central differences from the origin.
///
/// The rule integrates the same function wherever it is centred, and its error is measured by
/// doubling the nodes, so the search stops where the differences stop resolving a descent rather
/// than at a gradient tolerance: on a stiff conditional density a difference step biases the
/// gradient by more than a tolerance fit for a mode would allow. `None` where no finite point
/// with a positive definite curvature is reached.
fn quadrature_centre<F: Fn(&[f64]) -> f64>(objective: &F, q: usize) -> Option<Vec<f64>> {
    let mut x = vec![0.0; q];
    let mut value = objective(&x);
    if !value.is_finite() {
        return None;
    }
    for _ in 0..200 {
        let (gradient, hessian) = fd_gradient_hessian(objective, &x, 1e-5);
        if gradient.iter().any(|g| !g.is_finite()) {
            return None;
        }
        // Levenberg damping until the shifted curvature has an inverse that gives a descent.
        let mut damping = 0.0;
        let step = loop {
            let mut shifted = hessian.clone();
            for (i, row) in shifted.iter_mut().enumerate() {
                row[i] += damping;
            }
            let found = reference_inverse_and_log_det(&shifted).map(|(inverse, _)| {
                mat_vec(&inverse, &gradient)
                    .iter()
                    .map(|v| -v)
                    .collect::<Vec<f64>>()
            });
            match found {
                Some(step) if dot(&step, &gradient) < 0.0 => break Some(step),
                _ if damping > 1e12 => break None,
                _ => damping = if damping == 0.0 { 1e-6 } else { damping * 10.0 },
            }
        };
        let Some(step) = step else { break };
        let mut length = 1.0;
        let mut moved = false;
        while length > 1e-10 {
            let trial: Vec<f64> = x.iter().zip(&step).map(|(a, s)| a + length * s).collect();
            let candidate = objective(&trial);
            if candidate < value {
                moved = dot(&step, &step).sqrt() * length > 1e-10;
                x = trial;
                value = candidate;
                break;
            }
            length *= 0.5;
        }
        if !moved {
            break;
        }
    }
    let (_, hessian) = fd_gradient_hessian(objective, &x, 1e-5);
    let positive = cholesky(&hessian).iter().flatten().all(|v| v.is_finite());
    positive.then_some(x)
}

/// One subject's exact marginal `ln p(y, z_O)` by quadrature over the response effects, with its
/// derivatives over the caller's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceFremMarginal {
    pub loglik: f64,
    pub score: Vec<f64>,
    /// `-d2 ln p(y, z_O)`.
    pub observed_information: Matrix,
    /// Louis' first term with the response effects as the latent vector (missing covariates are
    /// integrated in closed form): `E[-d2 ln p(y, z_O, eta) | y, z_O]`.
    pub expected_complete: Matrix,
    /// Louis' second term, `Cov[d ln p(y, z_O, eta) | y, z_O]`.
    pub missing: Matrix,
    pub mode: Vec<f64>,
    pub nodes_evaluated: usize,
    /// Nodes left out because the density had no finite value there.
    pub nodes_without_density: usize,
}

/// The exact marginal of one subject of a FREM with any response model:
///
/// ```text
/// p(y, z_O) = int p(y | eta) N((eta, z_O - mu_O); 0, Omega[eta u O]) d eta
/// ```
///
/// `response(eta)` is `ln p(y | eta)` as a jet of the caller's coordinates at a numeric `eta`.
/// The covariate factor is the density of the stacked `(eta, z_O)` under the corresponding block
/// of the joint covariance (no conditional distribution is formed), so a missing covariate is
/// integrated exactly by leaving its row out. The integral is a tensor Gauss-Hermite rule of
/// `nodes` points per effect, centred at the integrand's mode and scaled by the factor of its
/// inverse curvature, both found by finite differences of the value; the nodes are numbers, so
/// differentiating the sum differentiates the integral to the rule's own error, which doubling
/// `nodes` measures. `None` where no centre or curvature is found, or no node has a density.
pub fn reference_frem_quadrature_marginal<F: Fn(&[f64]) -> Jet2>(
    response: &F,
    joint: &ReferenceFremJoint<'_>,
    nodes: usize,
) -> Option<ReferenceFremMarginal> {
    let covariates = joint.mu.len();
    let q = joint.omega.len() - covariates;
    let m = joint.omega[0][0].m;
    let observed: Vec<usize> = (0..covariates)
        .filter(|&k| joint.covariates[k].is_some())
        .collect();
    let kept: Vec<usize> = (0..q).chain(observed.iter().map(|&k| q + k)).collect();
    let block: Vec<Vec<Jet2>> = kept
        .iter()
        .map(|&a| kept.iter().map(|&b| joint.omega[a][b].clone()).collect())
        .collect();
    let lower = jet_cholesky(&block);
    let complete = |eta: &[f64]| -> Jet2 {
        let mut deviation: Vec<Jet2> = eta.iter().map(|&e| Jet2::constant(m, e)).collect();
        for &k in &observed {
            deviation.push(
                joint.mu[k]
                    .neg()
                    .add_constant(joint.covariates[k].expect("observed")),
            );
        }
        response(eta).add(&jet_gaussian_loglik(m, &deviation, &lower))
    };
    // A point where the density has no value (a prediction that underflowed) is no candidate
    // for the mode: the search is told so, and steps back from it.
    let objective = |eta: &[f64]| {
        let value = -complete(eta).v;
        if value.is_nan() {
            f64::INFINITY
        } else {
            value
        }
    };
    let mode = quadrature_centre(&objective, q)?;
    let (_, hessian) = fd_gradient_hessian(&objective, &mode, 1e-5);
    let (inverse, log_det_hessian) = reference_inverse_and_log_det(&hessian)?;
    let scale = cholesky(&inverse);
    let rule = hermite_rule(nodes);
    let total = nodes.pow(q as u32);
    let mut terms: Vec<(f64, Jet2)> = Vec::with_capacity(total);
    for index in 0..total {
        let mut rest = index;
        let mut t = vec![0.0; q];
        let mut log_weight = 0.0;
        for j in 0..q {
            let (node, weight) = rule[rest % nodes];
            rest /= nodes;
            t[j] = node;
            log_weight += math::ln(weight) + node * node;
        }
        let eta: Vec<f64> = (0..q)
            .map(|i| {
                mode[i]
                    + std::f64::consts::SQRT_2 * (0..=i).map(|j| scale[i][j] * t[j]).sum::<f64>()
            })
            .collect();
        let value = complete(&eta);
        // A node where the density has no value in floating point (a prediction that underflowed
        // far in a tail) carries no mass the rule could add: it is left out and counted.
        if value.v.is_finite() {
            terms.push((log_weight, value));
        }
    }
    let nodes_without_density = total - terms.len();
    let largest = terms
        .iter()
        .map(|(w, f)| w + f.v)
        .fold(f64::NEG_INFINITY, f64::max);
    if !largest.is_finite() {
        return None;
    }
    let mut sum = Jet2::constant(m, 0.0);
    let mut weights = Vec::with_capacity(total);
    for (log_weight, f) in &terms {
        let term = f.add_constant(log_weight - largest).exp();
        weights.push(term.v);
        sum = sum.add(&term);
    }
    let loglik = sum
        .ln()
        .add_constant(largest + 0.5 * q as f64 * math::ln(2.0 * PI) - 0.5 * log_det_hessian);
    let mut mean_gradient = vec![0.0; m];
    let mut expected_complete = vec![vec![0.0; m]; m];
    let mut outer = vec![vec![0.0; m]; m];
    for ((_, f), weight) in terms.iter().zip(&weights) {
        let share = weight / sum.v;
        for a in 0..m {
            mean_gradient[a] += share * f.g[a];
            for b in 0..m {
                expected_complete[a][b] -= share * f.h_at(a, b);
                outer[a][b] += share * f.g[a] * f.g[b];
            }
        }
    }
    let missing = (0..m)
        .map(|a| {
            (0..m)
                .map(|b| outer[a][b] - mean_gradient[a] * mean_gradient[b])
                .collect()
        })
        .collect();
    Some(ReferenceFremMarginal {
        loglik: loglik.v,
        score: loglik.g.clone(),
        observed_information: loglik
            .hessian()
            .into_iter()
            .map(|row| row.into_iter().map(|v| -v).collect())
            .collect(),
        expected_complete,
        missing,
        mode,
        nodes_evaluated: total,
        nodes_without_density,
    })
}

#[cfg(test)]
mod tests;
