//! Independent oracles for the EM M-step and the iterative two-stage stage (issue #307).
//!
//! Nothing here calls production: the linear-Gaussian EM is written from its textbook closed
//! forms with this crate's own Gauss-Jordan inverse, and the posterior moments of a nonlinear
//! subject are a mode-centred Gauss-Hermite tensor rule over this crate's own Hermite nodes.
//!
//! The linear-Gaussian model is the mu-referenced one the production stage sees:
//!
//! ```text
//! phi_i ~ N(theta, Omega),   y_i | phi_i ~ N(Z_i phi_i, sigma^2 I)
//! ```
//!
//! where the E-step is exact (`phi_i | y_i` is Gaussian), so EM's sequence is determined:
//!
//! ```text
//! V_i = (Z_i' Z_i / sigma^2 + Omega^-1)^-1,   mu_i = V_i (Z_i' y_i / sigma^2 + Omega^-1 theta)
//! theta' = mean_i mu_i
//! Omega' = mean_i [V_i + (mu_i - theta')(mu_i - theta')']
//! sigma^2' = sum_i [ |y_i - Z_i mu_i|^2 + tr(Z_i V_i Z_i') ] / sum_i n_i
//! ```

#![allow(clippy::needless_range_loop)]

use crate::agq::{cholesky_lower, gauss_jordan_inverse, hermite_rule};
use mantra_types::math;

/// One subject of a linear-Gaussian model: its design rows `Z_i` and its observations.
#[derive(Debug, Clone)]
pub struct LinearGaussianSubject {
    pub design: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

/// A point of the linear-Gaussian model.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearGaussianPoint {
    pub theta: Vec<f64>,
    pub omega: Vec<Vec<f64>>,
    pub sigma2: f64,
}

fn mat_vec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// `Z' Z` and `Z' y`.
fn normal_terms(subject: &LinearGaussianSubject, q: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut ztz = vec![vec![0.0; q]; q];
    let mut zty = vec![0.0; q];
    for (row, y) in subject.design.iter().zip(&subject.y) {
        for a in 0..q {
            zty[a] += row[a] * y;
            for b in 0..q {
                ztz[a][b] += row[a] * row[b];
            }
        }
    }
    (ztz, zty)
}

/// The exact posterior of `phi_i`: `(mu_i, V_i)`.
pub fn reference_linear_gaussian_posterior(
    subject: &LinearGaussianSubject,
    point: &LinearGaussianPoint,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    posterior_with_mean(subject, &point.theta, &point.omega, point.sigma2)
}

fn posterior_with_mean(
    subject: &LinearGaussianSubject,
    mean: &[f64],
    omega: &[Vec<f64>],
    sigma2: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let q = mean.len();
    let point = LinearGaussianPoint {
        theta: mean.to_vec(),
        omega: omega.to_vec(),
        sigma2,
    };
    let omega_inverse = gauss_jordan_inverse(&point.omega);
    let (ztz, zty) = normal_terms(subject, q);
    let precision: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| ztz[a][b] / point.sigma2 + omega_inverse[a][b])
                .collect()
        })
        .collect();
    let v = gauss_jordan_inverse(&precision);
    let prior_term = mat_vec(&omega_inverse, &point.theta);
    let rhs: Vec<f64> = (0..q)
        .map(|a| zty[a] / point.sigma2 + prior_term[a])
        .collect();
    (mat_vec(&v, &rhs), v)
}

/// One exact EM iteration of the mu-referenced linear-Gaussian model.
pub fn reference_linear_gaussian_em_step(
    subjects: &[LinearGaussianSubject],
    point: &LinearGaussianPoint,
) -> LinearGaussianPoint {
    let q = point.theta.len();
    let n = subjects.len() as f64;
    let posteriors: Vec<(Vec<f64>, Vec<Vec<f64>>)> = subjects
        .iter()
        .map(|s| reference_linear_gaussian_posterior(s, point))
        .collect();
    let theta: Vec<f64> = (0..q)
        .map(|a| posteriors.iter().map(|(mu, _)| mu[a]).sum::<f64>() / n)
        .collect();
    let mut omega = vec![vec![0.0; q]; q];
    for (mu, v) in &posteriors {
        for a in 0..q {
            for b in 0..q {
                omega[a][b] += (v[a][b] + (mu[a] - theta[a]) * (mu[b] - theta[b])) / n;
            }
        }
    }
    let mut residual = 0.0;
    let mut count = 0.0;
    for (subject, (mu, v)) in subjects.iter().zip(&posteriors) {
        for (row, y) in subject.design.iter().zip(&subject.y) {
            let fitted: f64 = row.iter().zip(mu).map(|(a, b)| a * b).sum();
            let spread: f64 = (0..q)
                .flat_map(|a| (0..q).map(move |b| (a, b)))
                .map(|(a, b)| row[a] * v[a][b] * row[b])
                .sum();
            residual += (y - fitted) * (y - fitted) + spread;
            count += 1.0;
        }
    }
    LinearGaussianPoint {
        theta,
        omega,
        sigma2: residual / count,
    }
}

/// The exact marginal log-likelihood `sum_i ln N(y_i; Z_i theta, Z_i Omega Z_i' + sigma^2 I)` and
/// its score over `(theta, Omega (every cell, symmetric), sigma^2)`.
pub fn reference_linear_gaussian_marginal_score(
    subjects: &[LinearGaussianSubject],
    point: &LinearGaussianPoint,
) -> (f64, Vec<f64>, Vec<Vec<f64>>, f64) {
    let means = vec![point.theta.clone(); subjects.len()];
    let (loglik, per_subject, d_omega, d_sigma2) =
        marginal_score_with_means(subjects, &means, &point.omega, point.sigma2);
    let q = point.theta.len();
    let d_theta = (0..q)
        .map(|k| per_subject.iter().map(|g| g[k]).sum())
        .collect();
    (loglik, d_theta, d_omega, d_sigma2)
}

/// The marginal log-likelihood with subject-specific means of `phi_i`, the score with respect to
/// each subject's mean, and the scores over Omega and sigma^2.
fn marginal_score_with_means(
    subjects: &[LinearGaussianSubject],
    means: &[Vec<f64>],
    omega: &[Vec<f64>],
    sigma2: f64,
) -> (f64, Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
    let q = omega.len();
    let mut loglik = 0.0;
    let mut per_subject = Vec::with_capacity(subjects.len());
    let mut d_omega = vec![vec![0.0; q]; q];
    let mut d_sigma2 = 0.0;
    for (subject, mean) in subjects.iter().zip(means) {
        let m = subject.y.len();
        let mut v = vec![vec![0.0; m]; m];
        for i in 0..m {
            for j in 0..m {
                v[i][j] = (0..q)
                    .flat_map(|a| (0..q).map(move |b| (a, b)))
                    .map(|(a, b)| subject.design[i][a] * omega[a][b] * subject.design[j][b])
                    .sum::<f64>()
                    + if i == j { sigma2 } else { 0.0 };
            }
        }
        let lower = cholesky_lower(&v).expect("a marginal covariance is positive definite");
        let log_det: f64 = 2.0 * (0..m).map(|i| math::ln(lower[i][i])).sum::<f64>();
        let v_inverse = gauss_jordan_inverse(&v);
        let fitted = mat_vec(&subject.design, mean);
        let r: Vec<f64> = (0..m).map(|i| subject.y[i] - fitted[i]).collect();
        let a = mat_vec(&v_inverse, &r);
        loglik -= 0.5
            * (m as f64 * math::ln(2.0 * std::f64::consts::PI)
                + log_det
                + r.iter().zip(&a).map(|(x, y)| x * y).sum::<f64>());
        let p: Vec<Vec<f64>> = (0..m)
            .map(|i| (0..m).map(|j| a[i] * a[j] - v_inverse[i][j]).collect())
            .collect();
        per_subject.push(
            (0..q)
                .map(|k| (0..m).map(|i| subject.design[i][k] * a[i]).sum::<f64>())
                .collect(),
        );
        for k in 0..q {
            for l in 0..q {
                d_omega[k][l] += 0.5
                    * (0..m)
                        .flat_map(|i| (0..m).map(move |j| (i, j)))
                        .map(|(i, j)| subject.design[i][k] * p[i][j] * subject.design[j][l])
                        .sum::<f64>();
            }
        }
        d_sigma2 += 0.5 * (0..m).map(|i| p[i][i]).sum::<f64>();
    }
    (loglik, per_subject, d_omega, d_sigma2)
}

/// A point of the linear-Gaussian model with one covariate on the first effect's mean:
/// `phi_i ~ N(theta + e_0 beta x_i, Omega)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearGaussianCovariatePoint {
    pub theta: Vec<f64>,
    pub beta: f64,
    pub omega: Vec<Vec<f64>>,
    pub sigma2: f64,
}

fn covariate_means(point: &LinearGaussianCovariatePoint, x: &[f64]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|xi| {
            let mut mean = point.theta.clone();
            mean[0] += point.beta * xi;
            mean
        })
        .collect()
}

/// One ECM iteration of the covariate model: the exact posteriors, the mean parameters
/// `(theta, beta)` by GLS of the posterior means at the current Omega, then Omega about the new
/// means and sigma^2. (With subject-specific regressors the joint maximizer of mean and Omega has
/// no closed form; each of these two steps is the exact conditional maximizer.)
pub fn reference_linear_gaussian_ecm_step_with_covariate(
    subjects: &[LinearGaussianSubject],
    x: &[f64],
    point: &LinearGaussianCovariatePoint,
) -> LinearGaussianCovariatePoint {
    let q = point.theta.len();
    let means = covariate_means(point, x);
    let posteriors: Vec<(Vec<f64>, Vec<Vec<f64>>)> = subjects
        .iter()
        .zip(&means)
        .map(|(s, mean)| posterior_with_mean(s, mean, &point.omega, point.sigma2))
        .collect();
    // GLS over psi = (theta, beta): W_i = [I | e_0 x_i].
    let omega_inverse = gauss_jordan_inverse(&point.omega);
    let p = q + 1;
    let mut gram = vec![vec![0.0; p]; p];
    let mut rhs = vec![0.0; p];
    for ((mu, _), xi) in posteriors.iter().zip(x) {
        let w = |r: usize, c: usize| -> f64 {
            if c < q {
                if r == c {
                    1.0
                } else {
                    0.0
                }
            } else if r == 0 {
                *xi
            } else {
                0.0
            }
        };
        for a in 0..p {
            for b in 0..p {
                gram[a][b] += (0..q)
                    .flat_map(|r| (0..q).map(move |c| (r, c)))
                    .map(|(r, c)| w(r, a) * omega_inverse[r][c] * w(c, b))
                    .sum::<f64>();
            }
            rhs[a] += (0..q)
                .flat_map(|r| (0..q).map(move |c| (r, c)))
                .map(|(r, c)| w(r, a) * omega_inverse[r][c] * mu[c])
                .sum::<f64>();
        }
    }
    let psi = mat_vec(&gauss_jordan_inverse(&gram), &rhs);
    let next = LinearGaussianCovariatePoint {
        theta: psi[..q].to_vec(),
        beta: psi[q],
        omega: point.omega.clone(),
        sigma2: point.sigma2,
    };
    let new_means = covariate_means(&next, x);
    let n = subjects.len() as f64;
    let mut omega = vec![vec![0.0; q]; q];
    for ((mu, v), mean) in posteriors.iter().zip(&new_means) {
        for a in 0..q {
            for b in 0..q {
                omega[a][b] += (v[a][b] + (mu[a] - mean[a]) * (mu[b] - mean[b])) / n;
            }
        }
    }
    let mut residual = 0.0;
    let mut count = 0.0;
    for (subject, (mu, v)) in subjects.iter().zip(&posteriors) {
        for (row, y) in subject.design.iter().zip(&subject.y) {
            let fitted: f64 = row.iter().zip(mu).map(|(a, b)| a * b).sum();
            let spread: f64 = (0..q)
                .flat_map(|a| (0..q).map(move |b| (a, b)))
                .map(|(a, b)| row[a] * v[a][b] * row[b])
                .sum();
            residual += (y - fitted) * (y - fitted) + spread;
            count += 1.0;
        }
    }
    LinearGaussianCovariatePoint {
        omega,
        sigma2: residual / count,
        ..next
    }
}

/// The marginal log-likelihood of the covariate model and its score over `(theta, beta, Omega,
/// sigma^2)`.
pub fn reference_linear_gaussian_marginal_score_with_covariate(
    subjects: &[LinearGaussianSubject],
    x: &[f64],
    point: &LinearGaussianCovariatePoint,
) -> (f64, Vec<f64>, f64, Vec<Vec<f64>>, f64) {
    let means = covariate_means(point, x);
    let (loglik, per_subject, d_omega, d_sigma2) =
        marginal_score_with_means(subjects, &means, &point.omega, point.sigma2);
    let q = point.theta.len();
    let d_theta = (0..q)
        .map(|k| per_subject.iter().map(|g| g[k]).sum())
        .collect();
    let d_beta = per_subject.iter().zip(x).map(|(g, xi)| g[0] * xi).sum();
    (loglik, d_theta, d_beta, d_omega, d_sigma2)
}

/// The posterior mean and covariance of a `q`-dimensional latent vector (`q` of one or two) with
/// negative log density `nll` (up to a constant), by a tensor Gauss-Hermite rule of `nodes` per
/// dimension centred at `center` and scaled by the factor `scale` (`x = center + sqrt(2) scale u`):
/// the moments a quadrature E-step supplies, and what a Gaussian E-step at the mode approximates.
pub fn reference_gauss_hermite_posterior_moments<F: Fn(&[f64]) -> f64>(
    nll: &F,
    center: &[f64],
    scale: &[Vec<f64>],
    nodes: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let q = center.len();
    assert!(
        (1..=2).contains(&q),
        "the oracle covers one or two dimensions"
    );
    let rule = hermite_rule(nodes);
    let mut points: Vec<(Vec<f64>, f64)> = Vec::new();
    let reference = nll(center);
    let mut push = |u: &[f64], weight: f64| {
        let x: Vec<f64> = (0..q)
            .map(|i| {
                center[i]
                    + std::f64::consts::SQRT_2 * (0..q).map(|j| scale[i][j] * u[j]).sum::<f64>()
            })
            .collect();
        let u_squared: f64 = u.iter().map(|v| v * v).sum();
        // The rule integrates against exp(-|u|^2); the target is exp(-nll(x)).
        let log_weight = math::ln(weight) + u_squared - (nll(&x) - reference);
        points.push((x, log_weight));
    };
    if q == 1 {
        for &(u, w) in &rule {
            push(&[u], w);
        }
    } else {
        for &(u, wu) in &rule {
            for &(v, wv) in &rule {
                push(&[u, v], wu * wv);
            }
        }
    }
    let largest = points
        .iter()
        .map(|(_, w)| *w)
        .fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = points.iter().map(|(_, w)| math::exp(w - largest)).collect();
    let total: f64 = weights.iter().sum();
    let mut mean = vec![0.0; q];
    for ((x, _), w) in points.iter().zip(&weights) {
        for i in 0..q {
            mean[i] += w * x[i] / total;
        }
    }
    let mut covariance = vec![vec![0.0; q]; q];
    for ((x, _), w) in points.iter().zip(&weights) {
        for i in 0..q {
            for j in 0..q {
                covariance[i][j] += w * (x[i] - mean[i]) * (x[j] - mean[j]) / total;
            }
        }
    }
    (mean, covariance)
}

/// A latent point in latent units, its weight within its subject and an optional covariance.
pub type WeightedLatentPoint = (Vec<f64>, f64, Option<Vec<Vec<f64>>>);

/// The reference closed-form M-step from weighted latent points in latent units: the
/// mu-referenced effects' means move by the weighted mean of their points, and Omega is the mean
/// second moment about the new means, spreads included. Only the case where every effect is
/// mu-referenced (identical regressors, so the GLS is the mean).
pub fn reference_m_step_all_mu_referenced(
    subjects: &[Vec<WeightedLatentPoint>],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let q = subjects[0][0].0.len();
    let n = subjects.len() as f64;
    let mut mean = vec![0.0; q];
    for points in subjects {
        for (eta, weight, _) in points {
            for i in 0..q {
                mean[i] += weight * eta[i] / n;
            }
        }
    }
    let mut omega = vec![vec![0.0; q]; q];
    for points in subjects {
        for (eta, weight, covariance) in points {
            for i in 0..q {
                for j in 0..q {
                    let spread = covariance.as_ref().map_or(0.0, |c| c[i][j]);
                    omega[i][j] += weight * ((eta[i] - mean[i]) * (eta[j] - mean[j]) + spread) / n;
                }
            }
        }
    }
    (mean, omega)
}

/// The complete-data log-likelihood of latent points under `N(delta, omega)`, constants dropped:
/// the weighted sum over points of `-1/2 [ln|Omega| + (eta - delta)' Omega^-1 (eta - delta) +
/// tr(Omega^-1 C)]`. Its stationarity in a declared structure is what an M-step's Omega must
/// satisfy, checked by differencing this function, not by any closed form.
pub fn reference_complete_data_loglik(
    subjects: &[Vec<WeightedLatentPoint>],
    delta: &[f64],
    omega: &[Vec<f64>],
) -> f64 {
    let q = omega.len();
    let lower = cholesky_lower(omega).expect("omega is positive definite");
    let log_det: f64 = 2.0 * (0..q).map(|i| math::ln(lower[i][i])).sum::<f64>();
    let inverse = gauss_jordan_inverse(omega);
    let mut total = 0.0;
    for points in subjects {
        for (eta, weight, covariance) in points {
            let r: Vec<f64> = (0..q).map(|i| eta[i] - delta[i]).collect();
            let quadratic: f64 = (0..q)
                .flat_map(|i| (0..q).map(move |j| (i, j)))
                .map(|(i, j)| r[i] * inverse[i][j] * r[j])
                .sum();
            let spread: f64 = covariance.as_ref().map_or(0.0, |c| {
                (0..q)
                    .flat_map(|i| (0..q).map(move |j| (i, j)))
                    .map(|(i, j)| inverse[i][j] * c[j][i])
                    .sum()
            });
            total += weight * (-0.5 * log_det - 0.5 * quadratic - 0.5 * spread);
        }
    }
    total
}
