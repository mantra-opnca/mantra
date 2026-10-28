//! Independent reference for the lower-Laplace subject terms (issue #222).
//!
//! This module shares **no scientific algorithm** with production's
//! `FirstOrderConditionalGaussianContinuous` (`mantra-information::first_order_gaussian`) or
//! `LaplaceExpectedCurvatureContinuous` (`mantra-engine::expected_curvature`). It takes a subject's
//! predictions as a plain closure `eta -> f(eta)` (one entry per observed record) and per-record
//! variance functions `f -> Var(y | f)`, and rebuilds everything else:
//!
//! - the conditional mode by damped Newton on central finite differences of `Q` (production uses
//!   exact derivative jets and its own whitened search),
//! - the prediction Jacobian `J` by central differences of the predictions,
//! - the Fisher weight `1/V + 1/2 (V'/V)^2` with `V'` by central differences of the variance,
//! - every determinant and solve by its own Gauss-Jordan elimination.
//!
//! The deliberately wrong [`Variant`]s are the plausible implementation errors issue #222 names.

use mantra_types::math;
use std::f64::consts::PI;

/// The correct term or one plausible wrong implementation of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Variant {
    Correct,
    /// Expected curvature: drops the variance's own information `1/2 (V'/V)^2` from the weight
    /// (the Gauss-Newton weight `1/V`).
    DropVarianceInformation,
    /// Conditional law: the residual variance at the conditional prediction `f(eta_hat)` instead
    /// of the population prediction `f(0)`.
    VarianceAtMode,
    /// Conditional law: the mean `f(eta_hat)` without the `- J eta_hat` shift.
    UnshiftedMean,
}

/// One subject, as plain functions.
pub struct Subject<'a> {
    pub observations: &'a [f64],
    pub predictions: &'a dyn Fn(&[f64]) -> Vec<f64>,
    /// `Var(y | f)` of record `j` at prediction `f`.
    pub variance: &'a dyn Fn(usize, f64) -> f64,
    pub omega: &'a [Vec<f64>],
}

fn determinant_and_inverse(matrix: &[Vec<f64>]) -> (f64, Vec<Vec<f64>>) {
    let n = matrix.len();
    let mut a: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut row = row.clone();
            row.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            row
        })
        .collect();
    let mut determinant = 1.0;
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))
            .expect("non-empty");
        if pivot != c {
            a.swap(c, pivot);
            determinant = -determinant;
        }
        let p = a[c][c];
        determinant *= p;
        for value in a[c].iter_mut() {
            *value /= p;
        }
        for r in 0..n {
            if r != c {
                let factor = a[r][c];
                let row_c = a[c].clone();
                for (value, pv) in a[r].iter_mut().zip(&row_c) {
                    *value -= factor * pv;
                }
            }
        }
    }
    (
        determinant,
        a.into_iter().map(|row| row[n..].to_vec()).collect(),
    )
}

fn mat_vec(m: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    m.iter()
        .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect()
}

/// `Q(eta) = 1/2 sum_j [ln 2 pi V_j + (y_j - f_j)^2 / V_j] + 1/2 [q ln 2 pi + ln|Omega| + eta' Omega^-1 eta]`.
pub fn conditional_objective(subject: &Subject<'_>, eta: &[f64]) -> f64 {
    let f = (subject.predictions)(eta);
    let mut value = 0.0;
    for (j, (&y, &fj)) in subject.observations.iter().zip(&f).enumerate() {
        let v = (subject.variance)(j, fj);
        value += 0.5 * (math::ln(2.0 * PI * v) + (y - fj) * (y - fj) / v);
    }
    let (det, inverse) = determinant_and_inverse(subject.omega);
    let q = eta.len() as f64;
    let quad: f64 = eta
        .iter()
        .zip(mat_vec(&inverse, eta))
        .map(|(a, b)| a * b)
        .sum();
    value + 0.5 * (q * math::ln(2.0 * PI) + math::ln(det) + quad)
}

/// The conditional mode by damped Newton on central differences of `Q`.
pub fn mode(subject: &Subject<'_>) -> Vec<f64> {
    let q = subject.omega.len();
    let mut eta = vec![0.0; q];
    let h = 1e-4;
    for _ in 0..200 {
        let at = |e: &[f64]| conditional_objective(subject, e);
        let mut gradient = vec![0.0; q];
        let mut hessian = vec![vec![0.0; q]; q];
        let base = at(&eta);
        for a in 0..q {
            let (mut up, mut down) = (eta.clone(), eta.clone());
            up[a] += h;
            down[a] -= h;
            gradient[a] = (at(&up) - at(&down)) / (2.0 * h);
            hessian[a][a] = (at(&up) - 2.0 * base + at(&down)) / (h * h);
            for b in 0..a {
                let shift = |sa: f64, sb: f64| {
                    let mut e = eta.clone();
                    e[a] += sa;
                    e[b] += sb;
                    at(&e)
                };
                let value =
                    (shift(h, h) - shift(h, -h) - shift(-h, h) + shift(-h, -h)) / (4.0 * h * h);
                hessian[a][b] = value;
                hessian[b][a] = value;
            }
        }
        let (_, inverse) = determinant_and_inverse(&hessian);
        let step = mat_vec(&inverse, &gradient);
        let mut t = 1.0;
        let mut accepted = false;
        while t > 1e-6 {
            let trial: Vec<f64> = eta.iter().zip(&step).map(|(e, s)| e - t * s).collect();
            if at(&trial) <= base {
                eta = trial;
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted || step.iter().map(|s| s.abs()).fold(0.0, f64::max) < 1e-11 {
            break;
        }
    }
    eta
}

fn jacobian(subject: &Subject<'_>, eta: &[f64]) -> Vec<Vec<f64>> {
    let q = eta.len();
    let h = 1e-6;
    let n = subject.observations.len();
    let mut j = vec![vec![0.0; q]; n];
    for k in 0..q {
        let (mut up, mut down) = (eta.to_vec(), eta.to_vec());
        up[k] += h;
        down[k] -= h;
        let (fu, fd) = ((subject.predictions)(&up), (subject.predictions)(&down));
        for i in 0..n {
            j[i][k] = (fu[i] - fd[i]) / (2.0 * h);
        }
    }
    j
}

/// `LaplaceExpectedCurvatureContinuous`'s subject term:
/// `Q(eta_hat) + 1/2 ln|Omega^-1 + sum_j w_j g_j g_j^T| - q/2 ln 2 pi`.
pub fn expected_curvature_nll(subject: &Subject<'_>, variant: Variant) -> f64 {
    let eta = mode(subject);
    let q = eta.len();
    let f = (subject.predictions)(&eta);
    let j = jacobian(subject, &eta);
    let (_, omega_inverse) = determinant_and_inverse(subject.omega);
    let mut h = omega_inverse;
    for (i, &fi) in f.iter().enumerate() {
        let v = (subject.variance)(i, fi);
        let dv = {
            let step = 1e-6 * fi.abs().max(1e-3);
            ((subject.variance)(i, fi + step) - (subject.variance)(i, fi - step)) / (2.0 * step)
        };
        let weight = match variant {
            Variant::DropVarianceInformation => 1.0 / v,
            _ => 1.0 / v + 0.5 * (dv / v) * (dv / v),
        };
        for a in 0..q {
            for b in 0..q {
                h[a][b] += weight * j[i][a] * j[i][b];
            }
        }
    }
    let (det, _) = determinant_and_inverse(&h);
    conditional_objective(subject, &eta) + 0.5 * math::ln(det) - 0.5 * q as f64 * math::ln(2.0 * PI)
}

/// `FirstOrderConditionalGaussianContinuous`'s subject term on the natural scale: the Gaussian
/// negative log density of `y` under `N(f(eta_hat) - J eta_hat, J Omega J^T + diag(Var(y | f(0))))`.
pub fn conditional_gaussian_nll(subject: &Subject<'_>, variant: Variant) -> f64 {
    let eta = mode(subject);
    let q = eta.len();
    let f = (subject.predictions)(&eta);
    let f0 = (subject.predictions)(&vec![0.0; q]);
    let j = jacobian(subject, &eta);
    let n = f.len();
    let mut mean = f.clone();
    if variant != Variant::UnshiftedMean {
        for i in 0..n {
            mean[i] -= (0..q).map(|k| j[i][k] * eta[k]).sum::<f64>();
        }
    }
    let mut v = vec![vec![0.0; n]; n];
    for r in 0..n {
        for c in 0..n {
            for a in 0..q {
                for b in 0..q {
                    v[r][c] += j[r][a] * subject.omega[a][b] * j[c][b];
                }
            }
        }
        let at = if variant == Variant::VarianceAtMode {
            f[r]
        } else {
            f0[r]
        };
        v[r][r] += (subject.variance)(r, at);
    }
    let (det, inverse) = determinant_and_inverse(&v);
    let residual: Vec<f64> = subject
        .observations
        .iter()
        .zip(&mean)
        .map(|(y, m)| y - m)
        .collect();
    let quad: f64 = residual
        .iter()
        .zip(mat_vec(&inverse, &residual))
        .map(|(a, b)| a * b)
        .sum();
    0.5 * (n as f64 * math::ln(2.0 * PI) + math::ln(det) + quad)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a linear model with an additive residual every variant that does not change the law is
    /// the exact marginal: Laplace with the expected curvature, and the conditional law.
    #[test]
    fn a_linear_additive_model_is_exact_for_both_terms() {
        let observations = [1.2, -0.4, 2.0];
        let design = [[1.0, 0.5], [0.3, 1.0], [2.0, -1.0]];
        let predictions = |eta: &[f64]| -> Vec<f64> {
            design
                .iter()
                .map(|row| 0.7 + row[0] * eta[0] + row[1] * eta[1])
                .collect()
        };
        let variance = |_: usize, _: f64| 0.25;
        let omega = vec![vec![0.4, 0.1], vec![0.1, 0.3]];
        let subject = Subject {
            observations: &observations,
            predictions: &predictions,
            variance: &variance,
            omega: &omega,
        };
        // The exact marginal: N(0.7, X Omega X' + 0.25 I).
        let n = 3;
        let mut v = vec![vec![0.0; n]; n];
        for r in 0..n {
            for c in 0..n {
                for a in 0..2 {
                    for b in 0..2 {
                        v[r][c] += design[r][a] * omega[a][b] * design[c][b];
                    }
                }
            }
            v[r][r] += 0.25;
        }
        let (det, inverse) = determinant_and_inverse(&v);
        let residual: Vec<f64> = observations.iter().map(|y| y - 0.7).collect();
        let quad: f64 = residual
            .iter()
            .zip(mat_vec(&inverse, &residual))
            .map(|(a, b)| a * b)
            .sum();
        let exact = 0.5 * (3.0 * math::ln(2.0 * PI) + math::ln(det) + quad);
        let expected = expected_curvature_nll(&subject, Variant::Correct);
        let conditional = conditional_gaussian_nll(&subject, Variant::Correct);
        assert!((expected - exact).abs() < 1e-7, "{expected} vs {exact}");
        assert!(
            (conditional - exact).abs() < 1e-7,
            "{conditional} vs {exact}"
        );
    }
}
