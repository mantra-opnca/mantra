//! Independent joint-Gaussian oracle for a linear Ito SDE observed with Gaussian noise (issue #22,
//! research spike E4).
//!
//! The model is `dX = (A X + b) dt + G dW` from a Gaussian start `X(0) ~ N(m0, P0)`, observed as
//! `y_i = h' X(t_i) + e_i` with `e_i ~ N(0, r)` independent of the path. The records' law is one
//! Gaussian, and this module builds it **directly from the process's mean and covariance
//! functions**, never by a filter recursion over the records:
//!
//! - `m(t) = Phi(t) m0 + integral_0^t Phi(s) b ds`, with `Phi(t) = exp(A t)`, read off one
//!   exponential of the augmented generator `[[A, b], [0, 0]]` at each record's own time from 0;
//! - `P(t) = Phi(t) P0 Phi(t)' + integral_0^t Phi(s) Q Phi(s)' ds`, `Q = G G'`, where the integral
//!   is the vectorized Lyapunov flow `d vec(P)/dt = (I (x) A + A (x) I) vec(P) + vec(Q)`, read off
//!   one exponential of the `(n^2 + 1)` augmented Kronecker-sum generator;
//! - `Cov(X(t), X(s)) = Phi(t - s) P(s)` for `s <= t`.
//!
//! A filter (the production prototype is a continuous-discrete Kalman recursion with a Pade
//! exponential and Van Loan's block exponential) shares none of this: no step of it is a
//! prediction from the previous record. The exponentials here are `jet::expm_jet` (a Taylor
//! series with scaling and squaring), not the engine's Pade approximant, and every derivative
//! comes from the jets' own dense Leibniz arithmetic, not from `mantra_model::DualNumber`.
//!
//! From the joint law the module gives the log-likelihood, its exact score, the exact observed
//! information (the Hessian of the negative log-likelihood, from the jets' second derivatives) and
//! the exact expected (Fisher) information of the records,
//! `I_ij = J_i' S^-1 J_j + 1/2 tr(S^-1 dS_i S^-1 dS_j)`, all with respect to whatever coordinates
//! the caller seeded the jets in.

#![allow(clippy::needless_range_loop)]

use crate::jet::{expm_jet, jet_mat_zeros, Jet3, JetMat};
use mantra_types::math;

/// A linear SDE whose coefficients are jets in the caller's coordinates.
#[derive(Clone, Debug)]
pub struct LinearSdeJets {
    /// Drift matrix `A` (`n x n`).
    pub a: JetMat,
    /// Drift offset `b` (`n`).
    pub b: Vec<Jet3>,
    /// Diffusion covariance `Q = G G'` (`n x n`).
    pub q: JetMat,
    /// Observation row `h` (`n`): `y = h' X + e`.
    pub h: Vec<f64>,
    /// Measurement variance `r` of `e`.
    pub measurement_variance: Jet3,
    /// Initial mean `m0`.
    pub m0: Vec<Jet3>,
    /// Initial covariance `P0`.
    pub p0: JetMat,
}

/// The joint law of the records: mean vector and covariance matrix, as jets.
#[derive(Clone, Debug)]
pub struct JointGaussianJets {
    pub mean: Vec<Jet3>,
    pub covariance: Vec<Vec<Jet3>>,
}

fn coordinates(model: &LinearSdeJets) -> usize {
    model.measurement_variance.m
}

fn mat_mul(a: &JetMat, b: &JetMat) -> JetMat {
    let rows = a.len();
    let inner = b.len();
    let cols = b[0].len();
    let m = a[0][0].m;
    let mut out = vec![vec![Jet3::constant(m, 0.0); cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = Jet3::constant(m, 0.0);
            for k in 0..inner {
                acc = acc.add(&a[i][k].mul(&b[k][j]));
            }
            out[i][j] = acc;
        }
    }
    out
}

fn transpose(a: &JetMat) -> JetMat {
    let rows = a.len();
    let cols = a[0].len();
    (0..cols)
        .map(|j| (0..rows).map(|i| a[i][j].clone()).collect())
        .collect()
}

/// `Phi(t)` and `integral_0^t Phi(s) b ds`, from `exp([[A, b], [0, 0]] t)`.
fn transition_and_offset(model: &LinearSdeJets, t: f64) -> (JetMat, Vec<Jet3>) {
    let n = model.a.len();
    let m = coordinates(model);
    let mut generator = jet_mat_zeros(n + 1, m);
    for i in 0..n {
        for j in 0..n {
            generator[i][j] = model.a[i][j].clone();
        }
        generator[i][n] = model.b[i].clone();
    }
    let exponential = expm_jet(&generator, t);
    let phi: JetMat = (0..n)
        .map(|i| (0..n).map(|j| exponential[i][j].clone()).collect())
        .collect();
    let offset = (0..n).map(|i| exponential[i][n].clone()).collect();
    (phi, offset)
}

/// `integral_0^t Phi(s) Q Phi(s)' ds` by the vectorized Lyapunov flow, column-major `vec`.
fn diffusion_integral(model: &LinearSdeJets, t: f64) -> JetMat {
    let n = model.a.len();
    let m = coordinates(model);
    let size = n * n;
    let mut generator = jet_mat_zeros(size + 1, m);
    // vec index of (i, j) is j * n + i. (I (x) A) and (A (x) I) act on column-major vec(P).
    for j in 0..n {
        for i in 0..n {
            let row = j * n + i;
            for l in 0..n {
                for k in 0..n {
                    let col = l * n + k;
                    let mut entry = Jet3::constant(m, 0.0);
                    if j == l {
                        entry = entry.add(&model.a[i][k]);
                    }
                    if i == k {
                        entry = entry.add(&model.a[j][l]);
                    }
                    generator[row][col] = entry;
                }
            }
            generator[row][size] = model.q[i][j].clone();
        }
    }
    let exponential = expm_jet(&generator, t);
    let mut out = jet_mat_zeros(n, m);
    for j in 0..n {
        for i in 0..n {
            out[i][j] = exponential[j * n + i][size].clone();
        }
    }
    out
}

fn quadratic_row(h: &[f64], matrix: &JetMat, m: usize) -> Jet3 {
    let mut acc = Jet3::constant(m, 0.0);
    for (i, &hi) in h.iter().enumerate() {
        for (j, &hj) in h.iter().enumerate() {
            if hi != 0.0 && hj != 0.0 {
                acc = acc.add(&matrix[i][j].scale(hi * hj));
            }
        }
    }
    acc
}

/// The records' joint Gaussian law at `times` (any order, distinct or repeated).
pub fn joint_gaussian(model: &LinearSdeJets, times: &[f64]) -> Result<JointGaussianJets, String> {
    let n = model.a.len();
    if n == 0
        || model.b.len() != n
        || model.q.len() != n
        || model.h.len() != n
        || model.m0.len() != n
        || model.p0.len() != n
    {
        return Err("linear SDE dimensions disagree".into());
    }
    if times.iter().any(|t| !(t.is_finite() && *t >= 0.0)) {
        return Err("record times must be finite and non-negative".into());
    }
    let m = coordinates(model);
    let k = times.len();
    // State mean and covariance at each record's own time, each from t = 0.
    let mut state_mean = Vec::with_capacity(k);
    let mut state_cov = Vec::with_capacity(k);
    for &t in times {
        let (phi, offset) = transition_and_offset(model, t);
        let mean: Vec<Jet3> = (0..n)
            .map(|i| {
                let mut acc = offset[i].clone();
                for j in 0..n {
                    acc = acc.add(&phi[i][j].mul(&model.m0[j]));
                }
                acc
            })
            .collect();
        let start = mat_mul(&mat_mul(&phi, &model.p0), &transpose(&phi));
        let integral = diffusion_integral(model, t);
        let cov: JetMat = (0..n)
            .map(|i| (0..n).map(|j| start[i][j].add(&integral[i][j])).collect())
            .collect();
        state_mean.push(mean);
        state_cov.push(cov);
    }
    let mean = state_mean
        .iter()
        .map(|state| {
            state
                .iter()
                .zip(&model.h)
                .fold(Jet3::constant(m, 0.0), |acc, (x, &hi)| {
                    acc.add(&x.scale(hi))
                })
        })
        .collect();
    let mut covariance = vec![vec![Jet3::constant(m, 0.0); k]; k];
    for later in 0..k {
        for earlier in 0..k {
            let (s, t) = (times[earlier], times[later]);
            if s > t || (s == t && earlier > later) {
                continue;
            }
            // Cov(X(t), X(s)) = Phi(t - s) P(s).
            let (phi, _) = transition_and_offset(model, t - s);
            let cross = mat_mul(&phi, &state_cov[earlier]);
            let mut entry = quadratic_row(&model.h, &cross, m);
            if earlier == later {
                entry = entry.add(&model.measurement_variance);
            }
            covariance[later][earlier] = entry.clone();
            covariance[earlier][later] = entry;
        }
    }
    Ok(JointGaussianJets { mean, covariance })
}

/// Plain dense Cholesky of a symmetric positive definite matrix (this module's own).
fn cholesky(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = matrix.len();
    let mut lower = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i][j];
            for k in 0..j {
                sum -= lower[i][k] * lower[j][k];
            }
            if i == j {
                if sum.is_nan() || sum <= 0.0 {
                    return Err(format!("joint covariance is not positive definite at {i}"));
                }
                lower[i][i] = sum.sqrt();
            } else {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    Ok(lower)
}

fn solve(lower: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = lower.len();
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= lower[i][k] * z[k];
        }
        z[i] = sum / lower[i][i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = z[i];
        for k in i + 1..n {
            sum -= lower[k][i] * x[k];
        }
        x[i] = sum / lower[i][i];
    }
    x
}

fn inverse(lower: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lower.len();
    let mut columns = Vec::with_capacity(n);
    for j in 0..n {
        let mut e = vec![0.0; n];
        e[j] = 1.0;
        columns.push(solve(lower, &e));
    }
    (0..n)
        .map(|i| (0..n).map(|j| columns[j][i]).collect())
        .collect()
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let inner = b.len();
    let cols = b[0].len();
    let mut out = vec![vec![0.0; cols]; n];
    for i in 0..n {
        for k in 0..inner {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..cols {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn trace_product(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for i in 0..n {
        for k in 0..n {
            sum += a[i][k] * b[k][i];
        }
    }
    sum
}

fn quad(x: &[f64], matrix: &[Vec<f64>], y: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..x.len() {
        for j in 0..y.len() {
            sum += x[i] * matrix[i][j] * y[j];
        }
    }
    sum
}

/// Value, score and observed and expected information of the records' Gaussian law at `y`.
#[derive(Clone, Debug)]
pub struct JointGaussianEvaluation {
    /// `ln p(y)`.
    pub log_likelihood: f64,
    /// `d ln p(y) / d theta`.
    pub score: Vec<f64>,
    /// `-d^2 ln p(y) / d theta d theta'` at `y`.
    pub observed_information: Vec<Vec<f64>>,
    /// `E[-d^2 ln p(y) / d theta d theta']` under the law itself:
    /// `J_i' S^-1 J_j + 1/2 tr(S^-1 dS_i S^-1 dS_j)`.
    pub fisher_information: Vec<Vec<f64>>,
    /// `ln det S`.
    pub log_determinant: f64,
}

/// Evaluates the joint law at the records `y` (same order as the law's times).
pub fn evaluate(law: &JointGaussianJets, y: &[f64]) -> Result<JointGaussianEvaluation, String> {
    let k = law.mean.len();
    if y.len() != k {
        return Err("record count differs from the law's".into());
    }
    let m = if k == 0 { 0 } else { law.mean[0].m };
    let value: Vec<Vec<f64>> = law
        .covariance
        .iter()
        .map(|row| row.iter().map(|entry| entry.v).collect())
        .collect();
    let lower = cholesky(&value)?;
    let inv = inverse(&lower);
    let residual: Vec<f64> = y.iter().zip(&law.mean).map(|(yi, mu)| yi - mu.v).collect();
    let alpha = solve(&lower, &residual);
    let log_determinant: f64 = 2.0
        * lower
            .iter()
            .enumerate()
            .map(|(i, row)| math::ln(row[i]))
            .sum::<f64>();
    let quadratic: f64 = residual.iter().zip(&alpha).map(|(r, a)| r * a).sum();
    let log_likelihood =
        -0.5 * (k as f64 * math::ln(2.0 * std::f64::consts::PI) + log_determinant + quadratic);

    let d_mean: Vec<Vec<f64>> = (0..m)
        .map(|i| law.mean.iter().map(|mu| mu.g[i]).collect())
        .collect();
    let d_cov: Vec<Vec<Vec<f64>>> = (0..m)
        .map(|i| {
            law.covariance
                .iter()
                .map(|row| row.iter().map(|entry| entry.g[i]).collect())
                .collect()
        })
        .collect();
    // Products S^-1 dS_i, used throughout.
    let inv_ds: Vec<Vec<Vec<f64>>> = d_cov.iter().map(|ds| matmul(&inv, ds)).collect();

    let mut score = vec![0.0; m];
    for i in 0..m {
        // d ln p / d theta_i = J_i' S^-1 r - 1/2 tr(S^-1 dS_i) + 1/2 r' S^-1 dS_i S^-1 r.
        let ds_alpha: Vec<f64> = (0..k)
            .map(|a| (0..k).map(|b| d_cov[i][a][b] * alpha[b]).sum())
            .collect();
        let trace: f64 = (0..k).map(|a| inv_ds[i][a][a]).sum();
        score[i] = d_mean[i]
            .iter()
            .zip(&alpha)
            .map(|(j, a)| j * a)
            .sum::<f64>()
            - 0.5 * trace
            + 0.5 * alpha.iter().zip(&ds_alpha).map(|(a, b)| a * b).sum::<f64>();
    }

    let mut fisher = vec![vec![0.0; m]; m];
    let mut observed = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..m {
            let mean_term = quad(&d_mean[i], &inv, &d_mean[j]);
            let trace_term = trace_product(&inv_ds[i], &inv_ds[j]);
            fisher[i][j] = mean_term + 0.5 * trace_term;

            // Second derivatives of the mean and covariance.
            let d2_mean: Vec<f64> = law.mean.iter().map(|mu| mu.h_at(i, j)).collect();
            let d2_cov: Vec<Vec<f64>> = law
                .covariance
                .iter()
                .map(|row| row.iter().map(|entry| entry.h_at(i, j)).collect())
                .collect();
            // -d^2 ln p = 1/2 tr(S^-1 S_ij) - 1/2 tr(S^-1 S_i S^-1 S_j)
            //   - mu_ij' S^-1 r + mu_i' S^-1 S_j S^-1 r + mu_j' S^-1 S_i S^-1 r + mu_i' S^-1 mu_j
            //   + r' S^-1 S_i S^-1 S_j S^-1 r - 1/2 r' S^-1 S_ij S^-1 r.
            let inv_d2 = matmul(&inv, &d2_cov);
            let trace_ij: f64 = (0..k).map(|a| inv_d2[a][a]).sum();
            let si_alpha: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|b| d_cov[i][a][b] * alpha[b]).sum())
                .collect();
            let sj_alpha: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|b| d_cov[j][a][b] * alpha[b]).sum())
                .collect();
            let inv_sj_alpha = solve(&lower, &sj_alpha);
            let inv_si_alpha = solve(&lower, &si_alpha);
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let sij_alpha: Vec<f64> = (0..k)
                .map(|a| (0..k).map(|b| d2_cov[a][b] * alpha[b]).sum())
                .collect();
            observed[i][j] = 0.5 * trace_ij - 0.5 * trace_term - dot(&d2_mean, &alpha)
                + dot(&d_mean[i], &inv_sj_alpha)
                + dot(&d_mean[j], &inv_si_alpha)
                + mean_term
                + dot(&si_alpha, &inv_sj_alpha)
                - 0.5 * dot(&alpha, &sij_alpha);
        }
    }
    Ok(JointGaussianEvaluation {
        log_likelihood,
        score,
        observed_information: observed,
        fisher_information: fisher,
        log_determinant,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scalar OU `dX = theta (mu - X) dt + sigma dW`, `X(0) = x0` known, in coordinates
    /// `(ln theta, mu, ln sigma, ln sigma_e)`.
    fn ou(point: [f64; 4], x0: f64) -> LinearSdeJets {
        let m = 4;
        let theta = Jet3::variable(m, 0, point[0]).exp();
        let mu = Jet3::variable(m, 1, point[1]);
        let sigma = Jet3::variable(m, 2, point[2]).exp();
        let sigma_e = Jet3::variable(m, 3, point[3]).exp();
        LinearSdeJets {
            a: vec![vec![theta.neg()]],
            b: vec![theta.mul(&mu)],
            q: vec![vec![sigma.mul(&sigma)]],
            h: vec![1.0],
            measurement_variance: sigma_e.mul(&sigma_e),
            m0: vec![Jet3::constant(m, x0)],
            p0: vec![vec![Jet3::constant(m, 0.0)]],
        }
    }

    #[test]
    fn ou_law_matches_its_closed_form_and_its_score_matches_differences() {
        let point = [math::ln(1.3), 0.4, math::ln(0.7), math::ln(0.2)];
        let x0 = 2.0;
        let times = [0.0, 0.3, 0.3, 1.1, 2.5, 6.0];
        let law = joint_gaussian(&ou(point, x0), &times).unwrap();
        let theta = math::exp(point[0]);
        let mu = point[1];
        let s2 = math::exp(2.0 * point[2]);
        let r = math::exp(2.0 * point[3]);
        for (a, &s) in times.iter().enumerate() {
            let mean = mu + (x0 - mu) * math::exp(-theta * s);
            assert!((law.mean[a].v - mean).abs() < 1e-13, "mean {a}");
            for (b, &t) in times.iter().enumerate() {
                let (lo, hi) = (s.min(t), s.max(t));
                let mut cov = s2 / (2.0 * theta)
                    * (math::exp(-theta * (hi - lo)) - math::exp(-theta * (hi + lo)));
                if a == b {
                    cov += r;
                }
                assert!((law.covariance[a][b].v - cov).abs() < 1e-13, "cov {a} {b}");
            }
        }
        // A covariance that differs from the closed form would also fail here: the score is
        // checked against central differences of the log-likelihood itself.
        let y = [2.1, 1.5, 1.4, 0.9, 0.3, 0.6];
        let eval = evaluate(&law, &y).unwrap();
        for i in 0..4 {
            let step = 1e-6;
            let mut up = point;
            let mut down = point;
            up[i] += step;
            down[i] -= step;
            let lu = evaluate(&joint_gaussian(&ou(up, x0), &times).unwrap(), &y)
                .unwrap()
                .log_likelihood;
            let ld = evaluate(&joint_gaussian(&ou(down, x0), &times).unwrap(), &y)
                .unwrap()
                .log_likelihood;
            let fd = (lu - ld) / (2.0 * step);
            assert!(
                (eval.score[i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "score {i}"
            );
            for j in 0..4 {
                let su = evaluate(&joint_gaussian(&ou(up, x0), &times).unwrap(), &y)
                    .unwrap()
                    .score[j];
                let sd = evaluate(&joint_gaussian(&ou(down, x0), &times).unwrap(), &y)
                    .unwrap()
                    .score[j];
                let fd = -(su - sd) / (2.0 * step);
                assert!(
                    (eval.observed_information[i][j] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                    "observed information {i} {j}"
                );
            }
        }
        // The Fisher information is symmetric and positive definite here.
        for i in 0..4 {
            for j in 0..4 {
                let (a, b) = (eval.fisher_information[i][j], eval.fisher_information[j][i]);
                assert!((a - b).abs() < 1e-10 * (1.0 + a.abs()));
            }
        }
        assert!(cholesky(&eval.fisher_information).is_ok());
    }
}
