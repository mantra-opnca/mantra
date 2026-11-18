//! Independent oracles for the SAEM reference stage and the Louis information (issue #54).
//!
//! Nothing here calls production, and nothing here draws a random number: a caller passes the
//! latent draws in. Two things are checked against it.
//!
//! **The stochastic-approximation recursion.** For the mu-referenced linear-Gaussian model of
//! [`crate::em`], `phi_i ~ N(theta, Omega)`, the complete-data likelihood is an exponential
//! family in the statistics `s1_i = phi_i` and `S2 = sum_i phi_i phi_i'`, and textbook SAEM
//! (Delyon, Lavielle and Moulines 1999) is
//!
//! ```text
//! s_k = s_{k-1} + gamma_k (S(draws_k) - s_{k-1}),
//! theta_k = mean_i s1_i,    Omega_k = S2 / N - theta_k theta_k'
//! ```
//!
//! on statistics of the individual parameters, which never move with the population mean.
//! Production carries the same average as moments of the random effects in a whitened basis that
//! changes at every iterate, re-centred and re-based as the mean and the factor move; the two must
//! give the same `theta_k` and `Omega_k` from the same draws.
//!
//! **The observed information.** The marginal likelihood of the linear-Gaussian model is closed
//! form ([`crate::em::reference_linear_gaussian_marginal_score`]), so its observed information
//! over the production chart `[theta; ln sigma; log-Cholesky Omega]` is a second difference of a
//! closed form: what Louis' identity must reproduce to Monte Carlo error.

#![allow(clippy::needless_range_loop)]

use crate::em::{
    reference_linear_gaussian_marginal_score, LinearGaussianPoint, LinearGaussianSubject,
};
use mantra_types::math;

/// The running statistics of textbook SAEM on the individual parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceSaemStatistics {
    /// Each subject's averaged `phi_i`.
    pub first: Vec<Vec<f64>>,
    /// The averaged `sum_i phi_i phi_i'`.
    pub second: Vec<Vec<f64>>,
}

/// One textbook SAEM step: `draws[i]` are subject `i`'s draws of `phi_i` at this iteration
/// (weighted equally), `gamma` the step size. Returns the new statistics, `theta` and `Omega`.
pub fn reference_saem_step(
    previous: Option<&ReferenceSaemStatistics>,
    draws: &[Vec<Vec<f64>>],
    gamma: f64,
) -> (ReferenceSaemStatistics, Vec<f64>, Vec<Vec<f64>>) {
    let n = draws.len();
    let q = draws[0][0].len();
    let mut first = vec![vec![0.0; q]; n];
    let mut second = vec![vec![0.0; q]; q];
    for (i, subject) in draws.iter().enumerate() {
        let share = 1.0 / subject.len() as f64;
        for phi in subject {
            for a in 0..q {
                first[i][a] += share * phi[a];
                for b in 0..q {
                    second[a][b] += share * phi[a] * phi[b];
                }
            }
        }
    }
    if let Some(previous) = previous {
        for i in 0..n {
            for a in 0..q {
                first[i][a] = (1.0 - gamma) * previous.first[i][a] + gamma * first[i][a];
            }
        }
        for a in 0..q {
            for b in 0..q {
                second[a][b] = (1.0 - gamma) * previous.second[a][b] + gamma * second[a][b];
            }
        }
    }
    let theta: Vec<f64> = (0..q)
        .map(|a| first.iter().map(|s| s[a]).sum::<f64>() / n as f64)
        .collect();
    let omega: Vec<Vec<f64>> = (0..q)
        .map(|a| {
            (0..q)
                .map(|b| second[a][b] / n as f64 - theta[a] * theta[b])
                .collect()
        })
        .collect();
    (ReferenceSaemStatistics { first, second }, theta, omega)
}

/// The point of a two-effect linear-Gaussian model at the production chart
/// `[theta_1, theta_2, ln sigma, ln L_11, L_21, ln L_22]`, `Omega = L L'`.
pub fn reference_linear_gaussian_point_at_chart(chart: &[f64]) -> LinearGaussianPoint {
    let (l00, l10, l11) = (math::exp(chart[3]), chart[4], math::exp(chart[5]));
    LinearGaussianPoint {
        theta: vec![chart[0], chart[1]],
        omega: vec![
            vec![l00 * l00, l00 * l10],
            vec![l00 * l10, l10 * l10 + l11 * l11],
        ],
        sigma2: math::exp(2.0 * chart[2]),
    }
}

/// The inverse of [`reference_linear_gaussian_point_at_chart`].
pub fn reference_linear_gaussian_chart_of(point: &LinearGaussianPoint) -> Vec<f64> {
    let l00 = point.omega[0][0].sqrt();
    let l10 = point.omega[1][0] / l00;
    let l11 = (point.omega[1][1] - l10 * l10).sqrt();
    vec![
        point.theta[0],
        point.theta[1],
        0.5 * math::ln(point.sigma2),
        math::ln(l00),
        l10,
        math::ln(l11),
    ]
}

/// The exact marginal negative log-likelihood at a chart point.
pub fn reference_linear_gaussian_marginal_nll(
    subjects: &[LinearGaussianSubject],
    chart: &[f64],
) -> f64 {
    -reference_linear_gaussian_marginal_score(
        subjects,
        &reference_linear_gaussian_point_at_chart(chart),
    )
    .0
}

/// The gradient of the exact marginal negative log-likelihood over the chart, by central
/// differences of the closed form (step `1e-5`).
pub fn reference_linear_gaussian_marginal_gradient(
    subjects: &[LinearGaussianSubject],
    chart: &[f64],
) -> Vec<f64> {
    let h = 1e-5;
    (0..chart.len())
        .map(|a| {
            let mut up = chart.to_vec();
            let mut down = chart.to_vec();
            up[a] += h;
            down[a] -= h;
            (reference_linear_gaussian_marginal_nll(subjects, &up)
                - reference_linear_gaussian_marginal_nll(subjects, &down))
                / (2.0 * h)
        })
        .collect()
}

/// The exact observed information over the chart: the Hessian of the closed-form marginal
/// negative log-likelihood by central second differences (step `1e-4`, error of order `1e-7` of
/// an entry on the fixtures this is used on).
pub fn reference_linear_gaussian_observed_information(
    subjects: &[LinearGaussianSubject],
    chart: &[f64],
) -> Vec<Vec<f64>> {
    let k = chart.len();
    let h = 1e-4;
    let mut out = vec![vec![0.0; k]; k];
    for a in 0..k {
        for b in 0..=a {
            let at = |da: f64, db: f64| {
                let mut x = chart.to_vec();
                x[a] += da * h;
                x[b] += db * h;
                reference_linear_gaussian_marginal_nll(subjects, &x)
            };
            let value =
                (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h);
            out[a][b] = value;
            out[b][a] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::em::reference_linear_gaussian_em_step;

    fn subjects() -> Vec<LinearGaussianSubject> {
        (0..6)
            .map(|i| {
                let shift = f64::from(i) * 0.3 - 0.7;
                LinearGaussianSubject {
                    design: [0.5, 1.0, 2.0, 4.0].iter().map(|&t| vec![1.0, t]).collect(),
                    y: [0.5, 1.0, 2.0, 4.0]
                        .iter()
                        .enumerate()
                        .map(|(j, &t)| {
                            10.0 + shift + (0.5 + 0.1 * shift) * t + 0.1 * f64::from(j as u8 % 2)
                        })
                        .collect(),
                }
            })
            .collect()
    }

    #[test]
    fn the_chart_round_trips_and_the_information_is_symmetric_and_matches_its_gradient() {
        let point = LinearGaussianPoint {
            theta: vec![10.0, 0.5],
            omega: vec![vec![1.0, 0.05], vec![0.05, 0.04]],
            sigma2: 0.09,
        };
        let chart = reference_linear_gaussian_chart_of(&point);
        let back = reference_linear_gaussian_point_at_chart(&chart);
        for a in 0..2 {
            assert!((back.theta[a] - point.theta[a]).abs() < 1e-14);
            for b in 0..2 {
                assert!((back.omega[a][b] - point.omega[a][b]).abs() < 1e-14);
            }
        }
        assert!((back.sigma2 - point.sigma2).abs() < 1e-14);
        // The Hessian's first row is the derivative of the gradient along theta_1.
        let data = subjects();
        let information = reference_linear_gaussian_observed_information(&data, &chart);
        let mut up = chart.clone();
        let mut down = chart.clone();
        up[0] += 1e-4;
        down[0] -= 1e-4;
        let (g_up, g_down) = (
            reference_linear_gaussian_marginal_gradient(&data, &up),
            reference_linear_gaussian_marginal_gradient(&data, &down),
        );
        for b in 0..chart.len() {
            let row = (g_up[b] - g_down[b]) / 2e-4;
            assert!(
                (row - information[0][b]).abs() < 1e-4 * information[0][0].abs().max(1.0),
                "{b}: {row} against {}",
                information[0][b]
            );
        }
        // For theta the marginal is Gaussian in theta: the information is sum_i Z_i' V_i^-1 Z_i,
        // positive.
        assert!(information[0][0] > 0.0 && information[1][1] > 0.0);
    }

    #[test]
    fn with_exact_moments_as_draws_and_step_one_the_recursion_is_the_mean_and_spread_of_the_draws()
    {
        // Two draws per subject, symmetric about a centre: theta is the mean of the centres and
        // Omega the centres' spread plus the draws' own.
        let centres = [[1.0, 2.0], [3.0, -1.0], [-2.0, 0.5]];
        let draws: Vec<Vec<Vec<f64>>> = centres
            .iter()
            .map(|c| vec![vec![c[0] + 0.5, c[1]], vec![c[0] - 0.5, c[1]]])
            .collect();
        let (state, theta, omega) = reference_saem_step(None, &draws, 1.0);
        assert!((theta[0] - 2.0 / 3.0).abs() < 1e-14 && (theta[1] - 0.5).abs() < 1e-14);
        let spread: f64 = centres
            .iter()
            .map(|c| (c[0] - 2.0 / 3.0).powi(2))
            .sum::<f64>()
            / 3.0;
        assert!((omega[0][0] - (spread + 0.25)).abs() < 1e-14);
        // A step of one half toward the same draws changes nothing; toward others it averages.
        let (same, ..) = reference_saem_step(Some(&state), &draws, 0.5);
        assert_eq!(same.second, state.second);
        let moved: Vec<Vec<Vec<f64>>> = draws
            .iter()
            .map(|s| s.iter().map(|p| vec![p[0] + 1.0, p[1]]).collect())
            .collect();
        let (_, theta, _) = reference_saem_step(Some(&state), &moved, 0.5);
        assert!((theta[0] - (2.0 / 3.0 + 0.5)).abs() < 1e-14);
        // The EM step is this crate's own, untouched: referenced so the two stay side by side.
        let point = LinearGaussianPoint {
            theta: vec![10.0, 0.5],
            omega: vec![vec![1.0, 0.05], vec![0.05, 0.04]],
            sigma2: 0.09,
        };
        let next = reference_linear_gaussian_em_step(&subjects(), &point);
        assert!(next.sigma2 > 0.0);
    }
}
