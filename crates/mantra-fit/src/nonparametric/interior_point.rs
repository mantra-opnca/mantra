//! The fixed-grid problem of NPAG (issue #304, `docs/extended-inference.md` section 6, "The
//! problem" and "The certificate"): the mixing weights on given support points that maximize
//! `sum_i ln (Psi p)_i` over the simplex, by Burke's primal-dual interior point as Yamada et al.
//! (2021) Appendix A states it.
//!
//! The solver works on the unnormalized form `min_{lambda >= 0} -sum_i ln (Psi lambda)_i + 1'lambda`,
//! whose solution has `1'lambda = N`, so the weights are `lambda / N`. With the dual `w` and slack
//! `y`, the relaxed KKT system is
//!
//! ```text
//! Psi' w + y = 1,   w_i (Psi lambda)_i = 1,   lambda_k y_k = mu,   lambda, w, y >= 0,
//! ```
//!
//! and one Newton step, with the residuals `r1 = 1 - Psi'w - y`, `r2 = mu 1 - Lambda y` and
//! `r3 = 1 - W Psi lambda`, eliminates `dy = r1 - Psi' dw` and `dlambda = Y^-1 (r2 - Lambda dy)`:
//!
//! ```text
//! (Z W^-1 + Psi Lambda Y^-1 Psi') dw = W^-1 r3 - Psi Y^-1 (r2 - Lambda r1),   Z = diag(Psi lambda),
//! ```
//!
//! an `N x N` symmetric positive definite system (the paper prints its matrix with a minus sign;
//! the elimination gives a plus). Each row of `Psi` is scaled by its largest entry, which leaves the
//! weights unchanged and shifts the objective by a known constant, added back. Where the formed
//! matrix is singular to rounding, near the solution, its factor comes from [`triangular_factor`].
//!
//! **The schedule.** The initial point is `lambda = 1` scaled so that `y >= 1/2`; the primal and the
//! dual steps are taken apart, each `min(1, 0.99995 x` the step to the boundary); `mu` is
//! `sigma lambda'y / K`, with `sigma = 1` where `mu` has reached the tolerance and the
//! complementarity residual has not, and otherwise the largest of `(1 - step_primal)^2`,
//! `(1 - step_dual)^2` and `(rho - mu) / (rho + 100 mu)`, capped at 0.3. The paper's typeset
//! formula for `sigma` is not legible in its public copy; this is the form of LAPKB's
//! implementation, which the paper describes. The run stops when `mu`, the complementarity residual
//! `rho = |1 - W Psi lambda|_inf`, the dual residual `|r1|_inf` and the scaled duality gap
//! `|sum ln w + sum ln (Psi lambda)| / (1 + |sum ln (Psi lambda)|)` are all within the tolerance
//! (`converged`), or at its iteration budget (`iteration_budget`).
//!
//! **Parallel invariance.** The Newton matrix's rows are formed on the subject axis, each entry a
//! left fold over the points in their order; every sum over subjects goes through
//! `mantra_exec::reduce::Accumulator`. Nothing reads a thread count.

use mantra_exec::reduce::Accumulator;
use mantra_exec::Axis;
use mantra_types::{math, MantraError, ReductionOrder, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The fraction of the step to the boundary a step takes (the paper's 0.99995).
const TO_BOUNDARY: f64 = 0.99995;

/// The interior point's declared settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct InteriorPointSettings {
    /// The tolerance on `mu`, the residuals and the scaled duality gap (the paper's `1e-8`).
    pub tolerance: f64,
    /// The iterations allowed before the named budget stop.
    pub max_iterations: usize,
}

impl Default for InteriorPointSettings {
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            max_iterations: 100,
        }
    }
}

impl InteriorPointSettings {
    pub fn validate(&self) -> Result<()> {
        if !(self.tolerance > 0.0 && self.tolerance < 1.0) {
            return Err(MantraError::Validation(format!(
                "interior point: tolerance must lie in (0, 1), got {}",
                self.tolerance
            )));
        }
        if self.max_iterations == 0 {
            return Err(MantraError::Validation(
                "interior point: max_iterations must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// How the interior point stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InteriorPointStop {
    Converged,
    IterationBudget,
}

/// The fixed-grid certificate and the solution it certifies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FixedGridSolution {
    /// The weights on the points, summing to one.
    pub weights: Vec<f64>,
    /// `sum_i ln sum_k p_k Psi_ik` at the weights, on the unscaled scale.
    pub log_likelihood: f64,
    /// Each subject's `ln (Psi p)_i`.
    pub subject_log_densities: Vec<f64>,
    pub stop: InteriorPointStop,
    pub iterations: usize,
    /// At the last iterate: `mu`, the complementarity residual `|1 - W Psi lambda|_inf`, the dual
    /// residual `|1 - Psi'w - y|_inf` and the scaled duality gap.
    pub mu: f64,
    pub complementarity_residual: f64,
    pub dual_residual: f64,
    pub duality_gap: f64,
    /// `1'lambda`, which is `N` at the solution.
    pub lambda_sum: f64,
    /// The directional derivative of the log-likelihood toward each point,
    /// `D_k = sum_i Psi_ik / (Psi p)_i - N`: at most zero on the grid at the optimum. Its largest
    /// value bounds, on this grid only, how far the log-likelihood is from its grid maximum.
    pub directional_derivatives: Vec<f64>,
    pub largest_directional_derivative: f64,
}

/// Each row's largest log entry, and the row scaled by it (`exp(ln Psi_ik - m_i)`, in `[0, 1]`).
/// A subject with no finite entry is refused by name.
pub fn scale_rows(log_psi: &[Vec<f64>], subjects: &[String]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut maxima = Vec::with_capacity(log_psi.len());
    let mut scaled = Vec::with_capacity(log_psi.len());
    for (i, row) in log_psi.iter().enumerate() {
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return Err(MantraError::Numerical(format!(
                "npag: subject {} has no positive likelihood at any support point",
                subjects.get(i).map_or("?", String::as_str)
            )));
        }
        maxima.push(m);
        scaled.push(row.iter().map(|v| math::exp(v - m)).collect());
    }
    Ok((maxima, scaled))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `Psi lambda`, one subject per entry.
fn times(psi: &[Vec<f64>], lambda: &[f64]) -> Vec<f64> {
    psi.iter().map(|row| dot(row, lambda)).collect()
}

/// `Psi' w`, one point per entry, each a left fold over subjects in order.
fn transpose_times(psi: &[Vec<f64>], w: &[f64], order: ReductionOrder) -> Vec<f64> {
    let k = psi.first().map_or(0, Vec::len);
    let mut sum = Accumulator::vector(order, k);
    for (row, wi) in psi.iter().zip(w) {
        let term: Vec<f64> = row.iter().map(|v| v * wi).collect();
        sum.add_slice(&term);
    }
    sum.finish()
}

fn sum_ln(values: &[f64], order: ReductionOrder) -> f64 {
    let mut sum = Accumulator::scalar(order);
    for v in values {
        sum.add(&math::ln(*v));
    }
    sum.finish()
}

/// The largest step in `[0, inf)` keeping `x + t dx > 0`, or infinity.
fn to_boundary(x: &[f64], dx: &[f64]) -> f64 {
    x.iter()
        .zip(dx)
        .filter(|(_, d)| **d < 0.0)
        .map(|(v, d)| -v / d)
        .fold(f64::INFINITY, f64::min)
}

/// The lower factor `R'` of `diag(d) + Psi diag(c) Psi'`, from the orthogonal reduction of the
/// rows `sqrt(c_k) Psi_.k'` and `sqrt(d_i) e_i'` stacked, without forming the product. Near the
/// solution an active point's `c_k = lambda_k / y_k` can pass `1/eps` of the diagonal, and the formed
/// matrix, positive definite as written, is singular to rounding: its condition is the square of the
/// stacked rows'. The rows are taken largest first, which keeps the small ones' digits.
fn triangular_factor(psi: &[Vec<f64>], c: &[f64], d: &[f64]) -> Option<Vec<Vec<f64>>> {
    let n = psi.len();
    let mut rows: Vec<Vec<f64>> = (0..c.len())
        .map(|k| psi.iter().map(|row| row[k] * c[k].sqrt()).collect())
        .collect();
    rows.extend((0..n).map(|i| {
        let mut row = vec![0.0; n];
        row[i] = d[i].sqrt();
        row
    }));
    let size = |row: &[f64]| row.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    rows.sort_by(|a, b| size(b).total_cmp(&size(a)));
    for j in 0..n {
        // The remaining row with the largest entry leads, for the same reason.
        let lead =
            (j..rows.len()).max_by(|&a, &b| rows[a][j].abs().total_cmp(&rows[b][j].abs()))?;
        rows.swap(j, lead);
        let norm = rows[j..].iter().map(|r| r[j] * r[j]).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        let alpha = if rows[j][j] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = rows[j..].iter().map(|r| r[j]).collect();
        v[0] -= alpha;
        let square = dot(&v, &v);
        for column in j..n {
            let along: f64 = rows[j..].iter().zip(&v).map(|(r, v)| r[column] * v).sum();
            for (row, v) in rows[j..].iter_mut().zip(&v) {
                row[column] -= 2.0 * along / square * v;
            }
        }
    }
    // A Cholesky factor has a positive diagonal.
    Some(
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| match j <= i {
                        true => rows[j][i] * rows[j][j].signum(),
                        false => 0.0,
                    })
                    .collect()
            })
            .collect(),
    )
}

/// The weights on the points of `psi` (rows scaled by [`scale_rows`], `maxima` their shifts) that
/// maximize the log-likelihood.
pub fn solve_fixed_grid(
    psi: &[Vec<f64>],
    maxima: &[f64],
    settings: &InteriorPointSettings,
    order: ReductionOrder,
) -> Result<FixedGridSolution> {
    settings.validate()?;
    let n = psi.len();
    let k = psi.first().map_or(0, Vec::len);
    if n == 0 || k == 0 {
        return Err(MantraError::Validation(format!(
            "npag: a fixed-grid problem of {n} subjects and {k} points"
        )));
    }
    let eps = settings.tolerance;
    // The start: lambda = 1, scaled so that Psi'w is at most 1/2 and y = 1 - Psi'w at least 1/2.
    let mut lambda = vec![1.0; k];
    let mut z = times(psi, &lambda);
    let mut w: Vec<f64> = z.iter().map(|v| 1.0 / v).collect();
    let mut ptw = transpose_times(psi, &w, order);
    let shrink = 2.0 * ptw.iter().copied().fold(0.0, f64::max);
    for v in &mut lambda {
        *v *= shrink;
    }
    for v in &mut z {
        *v *= shrink;
    }
    for v in &mut w {
        *v /= shrink;
    }
    for v in &mut ptw {
        *v /= shrink;
    }
    let mut y: Vec<f64> = ptw.iter().map(|v| 1.0 - v).collect();
    let mut mu = dot(&lambda, &y) / k as f64;
    let mut sigma = 0.0;
    let mut iterations = 0;
    let measure = |w: &[f64], y: &[f64], z: &[f64], ptw: &[f64]| {
        let rho = w
            .iter()
            .zip(z)
            .map(|(a, b)| (1.0 - a * b).abs())
            .fold(0.0, f64::max);
        let dual = ptw
            .iter()
            .zip(y)
            .map(|(a, b)| (1.0 - a - b).abs())
            .fold(0.0, f64::max);
        let ln_z = sum_ln(z, order);
        let gap = (sum_ln(w, order) + ln_z).abs() / (1.0 + ln_z.abs());
        (rho, dual, gap)
    };
    let (mut rho, mut dual, mut gap) = measure(&w, &y, &z, &ptw);
    let stop = loop {
        if mu <= eps && rho <= eps && dual <= eps && gap <= eps {
            break InteriorPointStop::Converged;
        }
        if iterations == settings.max_iterations {
            break InteriorPointStop::IterationBudget;
        }
        iterations += 1;
        let target = sigma * mu;
        let inner: Vec<f64> = lambda.iter().zip(&y).map(|(l, v)| l / v).collect();
        // The Newton matrix, a row per subject on the subject axis.
        let rows: Vec<usize> = (0..n).collect();
        let upper = mantra_exec::map(Axis::Subject, &rows, |&i| {
            (i..n)
                .map(|j| {
                    psi[i]
                        .iter()
                        .zip(&psi[j])
                        .zip(&inner)
                        .map(|((a, b), c)| a * c * b)
                        .sum::<f64>()
                })
                .collect::<Vec<f64>>()
        });
        let mut h = vec![vec![0.0; n]; n];
        for (i, row) in upper.into_iter().enumerate() {
            for (offset, value) in row.into_iter().enumerate() {
                h[i][i + offset] = value;
                h[i + offset][i] = value;
            }
            h[i][i] += z[i] / w[i];
        }
        let r1: Vec<f64> = ptw.iter().zip(&y).map(|(a, b)| 1.0 - a - b).collect();
        let r2: Vec<f64> = lambda.iter().zip(&y).map(|(l, v)| target - l * v).collect();
        let r3: Vec<f64> = w.iter().zip(&z).map(|(a, b)| 1.0 - a * b).collect();
        let inner_rhs: Vec<f64> = (0..k).map(|j| (r2[j] - lambda[j] * r1[j]) / y[j]).collect();
        let pushed = times(psi, &inner_rhs);
        let rhs: Vec<f64> = (0..n).map(|i| r3[i] / w[i] - pushed[i]).collect();
        let factor = match mantra_model::cholesky(&h) {
            Ok(factor) => factor,
            Err(_) => {
                let diagonal: Vec<f64> = z.iter().zip(&w).map(|(z, w)| z / w).collect();
                triangular_factor(psi, &inner, &diagonal).ok_or_else(|| {
                    MantraError::Numerical(format!(
                        "npag: the interior point's Newton matrix has no factor at iteration \
                         {iterations}"
                    ))
                })?
            }
        };
        let dw = mantra_engine::solve_cholesky(&factor, &rhs)?;
        let ptdw = transpose_times(psi, &dw, order);
        let dy: Vec<f64> = r1.iter().zip(&ptdw).map(|(a, b)| a - b).collect();
        let dlambda: Vec<f64> = (0..k).map(|j| (r2[j] - lambda[j] * dy[j]) / y[j]).collect();
        let primal = (TO_BOUNDARY * to_boundary(&lambda, &dlambda)).min(1.0);
        let dual_step = (TO_BOUNDARY * to_boundary(&y, &dy).min(to_boundary(&w, &dw))).min(1.0);
        for (l, d) in lambda.iter_mut().zip(&dlambda) {
            *l += primal * d;
        }
        for (v, d) in w.iter_mut().zip(&dw) {
            *v += dual_step * d;
        }
        for (v, d) in y.iter_mut().zip(&dy) {
            *v += dual_step * d;
        }
        z = times(psi, &lambda);
        ptw = transpose_times(psi, &w, order);
        (rho, dual, gap) = measure(&w, &y, &z, &ptw);
        mu = dot(&lambda, &y) / k as f64;
        sigma = if mu <= eps && rho > eps {
            1.0
        } else {
            let a = (1.0 - primal).powi(2);
            let b = (1.0 - dual_step).powi(2);
            let c = (rho - mu) / (rho + 100.0 * mu);
            a.max(b).max(c).min(0.3)
        };
    };
    let lambda_sum: f64 = lambda.iter().sum();
    let weights: Vec<f64> = lambda.iter().map(|l| l / lambda_sum).collect();
    Ok(certify(
        psi,
        maxima,
        weights,
        stop,
        iterations,
        (mu, rho, dual, gap),
        lambda_sum,
        order,
    ))
}

/// The fixed-grid certificate at `weights`.
#[allow(clippy::too_many_arguments)]
fn certify(
    psi: &[Vec<f64>],
    maxima: &[f64],
    weights: Vec<f64>,
    stop: InteriorPointStop,
    iterations: usize,
    (mu, rho, dual, gap): (f64, f64, f64, f64),
    lambda_sum: f64,
    order: ReductionOrder,
) -> FixedGridSolution {
    let n = psi.len();
    let densities = times(psi, &weights);
    let subject_log_densities: Vec<f64> = densities
        .iter()
        .zip(maxima)
        .map(|(d, m)| m + math::ln(*d))
        .collect();
    let mut total = Accumulator::scalar(order);
    for v in &subject_log_densities {
        total.add(v);
    }
    let inverse: Vec<f64> = densities.iter().map(|d| 1.0 / d).collect();
    let directional_derivatives: Vec<f64> = transpose_times(psi, &inverse, order)
        .into_iter()
        .map(|v| v - n as f64)
        .collect();
    let largest = directional_derivatives
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    FixedGridSolution {
        weights,
        log_likelihood: total.finish(),
        subject_log_densities,
        stop,
        iterations,
        mu,
        complementarity_residual: rho,
        dual_residual: dual,
        duality_gap: gap,
        lambda_sum,
        directional_derivatives,
        largest_directional_derivative: largest,
    }
}

/// The directional derivative toward a point mass at a point off the grid, from each subject's
/// `ln p(y_i | eta)` there and the solution's subject densities: a lower bound on the supremum of
/// `D`, never a certificate.
pub fn directional_derivative_at(
    log_likelihoods: &[f64],
    subject_log_densities: &[f64],
    order: ReductionOrder,
) -> f64 {
    let mut sum = Accumulator::scalar(order);
    for (l, d) in log_likelihoods.iter().zip(subject_log_densities) {
        sum.add(&math::exp(l - d));
    }
    sum.finish() - log_likelihoods.len() as f64
}

#[cfg(test)]
mod factor_tests {
    use super::*;

    /// The factor is Cholesky's where the formed matrix has one, and where rounding takes the
    /// matrix's definiteness it still solves the system: `c` spans 24 decades here, and the
    /// solution was chosen before the right-hand side.
    #[test]
    fn the_orthogonal_factor_is_choleskys_and_outlives_it() {
        let psi = vec![
            vec![1.0, 0.4, 0.1, 0.9],
            vec![0.7, 1.0, 0.2, 0.3],
            vec![0.2, 0.5, 1.0, 0.6],
        ];
        let d = [0.5, 1.5, 0.8];
        let formed = |c: &[f64]| -> Vec<Vec<f64>> {
            (0..3)
                .map(|i| {
                    (0..3)
                        .map(|j| {
                            (0..4).map(|k| psi[i][k] * c[k] * psi[j][k]).sum::<f64>()
                                + if i == j { d[i] } else { 0.0 }
                        })
                        .collect()
                })
                .collect()
        };
        let mild = [2.0, 0.1, 3.0, 0.7];
        let expected = mantra_model::cholesky(&formed(&mild)).unwrap();
        let found = triangular_factor(&psi, &mild, &d).unwrap();
        for (a, b) in expected.iter().flatten().zip(found.iter().flatten()) {
            assert!((a - b).abs() < 1e-14, "{expected:?} {found:?}");
        }
        let steep = [1e20, 1e-4, 1e-3, 1e-2];
        assert!(mantra_model::cholesky(&formed(&steep)).is_err());
        let factor = triangular_factor(&psi, &steep, &d).unwrap();
        // Orthogonal to the steep point, so that the right-hand side holds no cancelled digits.
        let x = [0.0, 0.2, -0.7];
        let along: f64 = (0..3).map(|i| psi[i][0] * x[i]).sum();
        assert!(along.abs() < 1e-16);
        let rhs: Vec<f64> = (0..3)
            .map(|i| {
                d[i] * x[i]
                    + (1..4)
                        .map(|k| {
                            psi[i][k] * steep[k] * (0..3).map(|j| psi[j][k] * x[j]).sum::<f64>()
                        })
                        .sum::<f64>()
            })
            .collect();
        let solved = mantra_engine::solve_cholesky(&factor, &rhs).unwrap();
        for (a, b) in solved.iter().zip(&x) {
            assert!((a - b).abs() < 1e-12, "{solved:?}");
        }
    }
}
