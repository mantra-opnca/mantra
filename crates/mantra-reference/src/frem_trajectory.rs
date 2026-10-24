//! Independent oracle for longitudinal FREM (issue #212, Stage 2): a covariate trajectory with
//! subject-level random effects, measured with error, jointly with a response that depends on it.
//!
//! The model is linear-Gaussian so every quantity has a closed form: the latent vector
//! `u = (eta, b0, b1) ~ N(0, Omega)`, the trajectory `q(t) = (a0 + b0) + (a1 + b1) t`, each
//! measurement `c_k = q(t_k) + delta_k` with `delta ~ N(0, s_c)`, and each response
//! `y_j = m + eta + gamma q(t_j) + eps_j` with `eps ~ N(0, s_y)`. Production integrates the same
//! model by Laplace over `(eta, b)` with the trajectory a `generic_ode` state; nothing here does:
//! the joint likelihood is the density of the stacked vector `(c, y)` eliminated by
//! [`reference_gaussian_marginal_loglik`], and the posterior and its predictions come from
//! Goodnight's sweep of the joint covariance of `(u, data)` on the data pivots, never a factor of
//! a Hessian.

use crate::frem::sweep;
use crate::marginal_likelihood::reference_gaussian_marginal_loglik;

/// The model's fixed quantities, in the trajectory's own unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceTrajectoryModel {
    pub intercept: f64,
    pub slope: f64,
    pub response_mean: f64,
    /// `gamma`: the response's structural dependence on the trajectory.
    pub coupling: f64,
    /// Covariance of `(eta, b0, b1)`; its `eta`-`b` cells are the covariance-mediated
    /// association, distinct from `coupling`.
    pub omega: [[f64; 3]; 3],
    pub measurement_variance: f64,
    pub residual_variance: f64,
}

/// One subject's records: `(time, value)`, with `None` for a named missing record, which adds no
/// density. Equal values at equal or different times are separate records.
pub struct ReferenceTrajectorySubject<'a> {
    pub measurements: &'a [(f64, Option<f64>)],
    pub responses: &'a [(f64, Option<f64>)],
}

/// The stacked data `(values, means, residual variances, loadings on u)`, measurements first.
type Stacked = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

fn stacked(subject: &ReferenceTrajectorySubject<'_>, model: &ReferenceTrajectoryModel) -> Stacked {
    let mut values = Vec::new();
    let mut means = Vec::new();
    let mut residual = Vec::new();
    let mut loading = Vec::new();
    for &(time, value) in subject.measurements {
        let Some(value) = value else { continue };
        values.push(value);
        means.push(model.intercept + model.slope * time);
        residual.push(model.measurement_variance);
        loading.push(vec![0.0, 1.0, time]);
    }
    for &(time, value) in subject.responses {
        let Some(value) = value else { continue };
        let g = model.coupling;
        values.push(value);
        means.push(model.response_mean + g * (model.intercept + model.slope * time));
        residual.push(model.residual_variance);
        loading.push(vec![1.0, g, g * time]);
    }
    (values, means, residual, loading)
}

fn omega_rows(model: &ReferenceTrajectoryModel) -> Vec<Vec<f64>> {
    model.omega.iter().map(|row| row.to_vec()).collect()
}

/// The exact joint log-density `ln p(c_O, y_O)` of one subject.
pub fn reference_trajectory_subject_loglik(
    subject: &ReferenceTrajectorySubject<'_>,
    model: &ReferenceTrajectoryModel,
) -> f64 {
    let (values, means, residual, loading) = stacked(subject, model);
    if values.is_empty() {
        return 0.0;
    }
    reference_gaussian_marginal_loglik(&values, &means, &residual, &loading, &omega_rows(model))
}

/// The posterior of `u = (eta, b0, b1)` given the subject's records: mean and covariance.
pub fn reference_trajectory_posterior(
    subject: &ReferenceTrajectorySubject<'_>,
    model: &ReferenceTrajectoryModel,
) -> ([f64; 3], [[f64; 3]; 3]) {
    let (values, means, residual, loading) = stacked(subject, model);
    let n = values.len();
    // The joint covariance of (u, d): [[G, G Z'], [Z G, Z G Z' + R]].
    let g = omega_rows(model);
    let mut joint = vec![vec![0.0; 3 + n]; 3 + n];
    for i in 0..3 {
        for j in 0..3 {
            joint[i][j] = g[i][j];
        }
    }
    let zg: Vec<Vec<f64>> = loading
        .iter()
        .map(|row| {
            (0..3)
                .map(|j| (0..3).map(|k| row[k] * g[k][j]).sum())
                .collect()
        })
        .collect();
    for a in 0..n {
        for j in 0..3 {
            joint[3 + a][j] = zg[a][j];
            joint[j][3 + a] = zg[a][j];
        }
        for b in 0..n {
            joint[3 + a][3 + b] = (0..3).map(|k| zg[a][k] * loading[b][k]).sum::<f64>()
                + if a == b { residual[a] } else { 0.0 };
        }
    }
    for a in 0..n {
        sweep(&mut joint, 3 + a);
    }
    // After sweeping the data pivots: joint[u][d] = G Z' S^-1 and joint[u][u] = G - G Z' S^-1 Z G.
    let mut mean = [0.0; 3];
    let mut covariance = [[0.0; 3]; 3];
    for i in 0..3 {
        mean[i] = (0..n)
            .map(|a| joint[i][3 + a] * (values[a] - means[a]))
            .sum();
        for j in 0..3 {
            covariance[i][j] = joint[i][j];
        }
    }
    (mean, covariance)
}

/// A prediction at time `t` given the subject's records: the posterior mean and variance of the
/// trajectory `q(t)` and of the response's latent value `m + eta + gamma q(t)` (without its
/// residual), from the posterior of `u`.
pub struct ReferenceTrajectoryPrediction {
    pub trajectory_mean: f64,
    pub trajectory_variance: f64,
    pub response_mean: f64,
    pub response_variance: f64,
}

pub fn reference_trajectory_prediction(
    subject: &ReferenceTrajectorySubject<'_>,
    model: &ReferenceTrajectoryModel,
    time: f64,
) -> ReferenceTrajectoryPrediction {
    let (mean, covariance) = reference_trajectory_posterior(subject, model);
    let quadratic = |w: [f64; 3]| -> f64 {
        (0..3)
            .map(|i| (0..3).map(|j| w[i] * covariance[i][j] * w[j]).sum::<f64>())
            .sum()
    };
    let q_loading = [0.0, 1.0, time];
    let g = model.coupling;
    let y_loading = [1.0, g, g * time];
    let q_typical = model.intercept + model.slope * time;
    let dot = |w: [f64; 3]| -> f64 { (0..3).map(|i| w[i] * mean[i]).sum() };
    ReferenceTrajectoryPrediction {
        trajectory_mean: q_typical + dot(q_loading),
        trajectory_variance: quadratic(q_loading),
        response_mean: model.response_mean + g * q_typical + dot(y_loading),
        response_variance: quadratic(y_loading),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::math;

    fn model() -> ReferenceTrajectoryModel {
        ReferenceTrajectoryModel {
            intercept: 3.2,
            slope: 0.05,
            response_mean: 1.0,
            coupling: 0.4,
            omega: [
                [0.09, 0.03, 0.002],
                [0.03, 0.16, -0.004],
                [0.002, -0.004, 0.0009],
            ],
            measurement_variance: 0.01,
            residual_variance: 0.04,
        }
    }

    #[test]
    fn a_subject_with_no_records_has_the_prior() {
        let subject = ReferenceTrajectorySubject {
            measurements: &[(1.0, None)],
            responses: &[],
        };
        assert_eq!(reference_trajectory_subject_loglik(&subject, &model()), 0.0);
        let (mean, covariance) = reference_trajectory_posterior(&subject, &model());
        assert_eq!(mean, [0.0; 3]);
        assert_eq!(covariance, model().omega);
    }

    #[test]
    fn a_named_missing_record_adds_nothing_and_an_equal_repeat_adds_a_record() {
        let m = model();
        let base = ReferenceTrajectorySubject {
            measurements: &[(0.0, Some(3.3))],
            responses: &[(1.0, Some(2.4))],
        };
        let missing = ReferenceTrajectorySubject {
            measurements: &[(0.0, Some(3.3)), (2.0, None)],
            responses: &[(1.0, Some(2.4))],
        };
        let repeated = ReferenceTrajectorySubject {
            measurements: &[(0.0, Some(3.3)), (0.0, Some(3.3))],
            responses: &[(1.0, Some(2.4))],
        };
        let a = reference_trajectory_subject_loglik(&base, &m);
        assert_eq!(a, reference_trajectory_subject_loglik(&missing, &m));
        assert!((a - reference_trajectory_subject_loglik(&repeated, &m)).abs() > 0.1);
    }

    #[test]
    fn the_posterior_agrees_with_the_normal_equations_and_integrates_the_likelihood() {
        // Bayes' rule on a grid in u would be expensive; instead check the posterior against
        // the precision form (G^-1 + Z' R^-1 Z)^-1 Z' R^-1 (d - m), a different algebra, and the
        // log-likelihood against the product rule p(d) = p(d | u) p(u) / p(u | d) at u = 0.
        let m = model();
        let subject = ReferenceTrajectorySubject {
            measurements: &[
                (0.0, Some(3.31)),
                (0.5, Some(3.29)),
                (3.0, None),
                (7.0, Some(3.70)),
            ],
            responses: &[(0.25, Some(2.41)), (4.0, Some(2.55)), (6.0, None)],
        };
        let (values, means, residual, loading) = stacked(&subject, &m);
        let n = values.len();
        let g = omega_rows(&m);
        let invert = |a: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            let k = a.len();
            let mut work: Vec<Vec<f64>> = a.clone();
            for p in 0..k {
                sweep(&mut work, p);
            }
            work.iter()
                .map(|row| row.iter().map(|v| -v).collect())
                .collect()
        };
        let g_inverse = invert(&g);
        let mut precision = g_inverse.clone();
        let mut rhs = [0.0; 3];
        for a in 0..n {
            for i in 0..3 {
                rhs[i] += loading[a][i] * (values[a] - means[a]) / residual[a];
                for j in 0..3 {
                    precision[i][j] += loading[a][i] * loading[a][j] / residual[a];
                }
            }
        }
        let covariance = invert(&precision);
        let (mean, posterior) = reference_trajectory_posterior(&subject, &m);
        for i in 0..3 {
            let want: f64 = (0..3).map(|j| covariance[i][j] * rhs[j]).sum();
            assert!((mean[i] - want).abs() < 1e-12, "mean {i}");
            for j in 0..3 {
                assert!(
                    (posterior[i][j] - covariance[i][j]).abs() < 1e-14,
                    "cov {i}{j}"
                );
            }
        }
        // ln p(d) = ln p(d | 0) + ln p(0) - ln p(0 | d).
        let two_pi = 2.0 * std::f64::consts::PI;
        let ln_conditional: f64 = (0..n)
            .map(|a| {
                -0.5 * (math::ln(two_pi * residual[a])
                    + (values[a] - means[a]).powi(2) / residual[a])
            })
            .sum();
        let log_det = |a: &Vec<Vec<f64>>| -> f64 {
            let mut work = a.clone();
            let mut total = 0.0;
            for p in 0..work.len() {
                total += math::ln(work[p][p]);
                sweep(&mut work, p);
            }
            total
        };
        let ln_prior = -0.5 * (3.0 * math::ln(two_pi) + log_det(&g));
        let quad: f64 = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| mean[i] * precision[i][j] * mean[j])
                    .sum::<f64>()
            })
            .sum();
        let ln_posterior = -0.5 * (3.0 * math::ln(two_pi) - log_det(&precision) + quad);
        let want = ln_conditional + ln_prior - ln_posterior;
        let got = reference_trajectory_subject_loglik(&subject, &m);
        assert!((got - want).abs() < 1e-11, "{got} {want}");
    }

    #[test]
    fn a_prediction_is_the_posterior_pushed_through_the_trajectory() {
        let m = model();
        let subject = ReferenceTrajectorySubject {
            measurements: &[(0.0, Some(3.31)), (7.0, Some(3.70))],
            responses: &[(4.0, Some(2.55))],
        };
        let p = reference_trajectory_prediction(&subject, &m, 10.0);
        let (mean, cov) = reference_trajectory_posterior(&subject, &m);
        assert!((p.trajectory_mean - (3.2 + 0.5 + mean[1] + 10.0 * mean[2])).abs() < 1e-12);
        let want = cov[1][1] + 20.0 * cov[1][2] + 100.0 * cov[2][2];
        assert!((p.trajectory_variance - want).abs() < 1e-14);
        // Without records the prediction is the prior's.
        let empty = ReferenceTrajectorySubject {
            measurements: &[],
            responses: &[],
        };
        let prior = reference_trajectory_prediction(&empty, &m, 10.0);
        let o = m.omega;
        assert!(
            (prior.trajectory_variance - (o[1][1] + 20.0 * o[1][2] + 100.0 * o[2][2])).abs()
                < 1e-15
        );
    }
}
