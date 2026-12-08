//! Independent oracles for population priors (issue #202, `docs/population-priors.md`).
//!
//! Textbook densities written directly on the covariance matrix and the parameter values, with
//! this crate's own determinant, inverse, normal CDF and `ln Gamma`. They share no algorithm with
//! `mantra-fit`'s `population_prior`, which works through Cholesky factors in the fit's chart.

use crate::likelihood::{
    reference_determinant, reference_ln_gamma, reference_matrix_inverse, reference_normal_cdf,
};
use mantra_types::math;
use std::f64::consts::PI;

/// The covariance `L L^T` from row-major log-Cholesky coordinates (`ln L_ii`, `L_ij`).
pub fn reference_log_cholesky_covariance(q: usize, coordinates: &[f64]) -> Vec<Vec<f64>> {
    let mut lower = vec![vec![0.0; q]; q];
    let mut k = 0;
    for (i, row) in lower.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate().take(i + 1) {
            *entry = if i == j {
                math::exp(coordinates[k])
            } else {
                coordinates[k]
            };
            k += 1;
        }
    }
    (0..q)
        .map(|i| {
            (0..q)
                .map(|j| (0..q).map(|m| lower[i][m] * lower[j][m]).sum())
                .collect()
        })
        .collect()
}

/// `-ln p(Omega)` of the inverse-Wishart with `nu` degrees of freedom and scale `psi`
/// (Stan Functions Reference, *Inverse Wishart distribution*):
/// `p = |Psi|^(nu/2) / (2^(nu q/2) Gamma_q(nu/2)) |Omega|^-(nu+q+1)/2 exp(-tr(Psi Omega^-1)/2)`.
pub fn reference_inverse_wishart_nll(
    omega: &[Vec<f64>],
    nu: f64,
    psi: &[Vec<f64>],
) -> Result<f64, String> {
    let q = omega.len();
    let qf = q as f64;
    let det_omega = reference_determinant(omega)?;
    let det_psi = reference_determinant(psi)?;
    if det_omega <= 0.0 || det_psi <= 0.0 {
        return Err("inverse-Wishart needs positive definite matrices".into());
    }
    let inverse = reference_matrix_inverse(omega)?;
    let trace: f64 = (0..q)
        .map(|i| (0..q).map(|k| psi[i][k] * inverse[k][i]).sum::<f64>())
        .sum();
    let ln_gamma_q = qf * (qf - 1.0) / 4.0 * math::ln(PI)
        + (1..=q)
            .map(|j| reference_ln_gamma(nu / 2.0 + (1.0 - j as f64) / 2.0))
            .sum::<f64>();
    let ln_p = 0.5 * nu * math::ln(det_psi)
        - 0.5 * nu * qf * math::ln(2.0_f64)
        - ln_gamma_q
        - 0.5 * (nu + qf + 1.0) * math::ln(det_omega)
        - 0.5 * trace;
    Ok(-ln_p)
}

/// `-ln p(v)` of a normal truncated to `(lower, upper)`.
pub fn reference_truncated_normal_nll(
    v: f64,
    mean: f64,
    sd: f64,
    lower: Option<f64>,
    upper: Option<f64>,
) -> f64 {
    let z = (v - mean) / sd;
    let mass = upper.map_or(1.0, |u| reference_normal_cdf((u - mean) / sd))
        - lower.map_or(0.0, |l| reference_normal_cdf((l - mean) / sd));
    0.5 * z * z + math::ln(sd) + 0.5 * math::ln(2.0 * PI) + math::ln(mass)
}

/// `-ln p(v)` of a multivariate normal with covariance `covariance`.
pub fn reference_multivariate_normal_nll(
    v: &[f64],
    mean: &[f64],
    covariance: &[Vec<f64>],
) -> Result<f64, String> {
    let k = v.len();
    let inverse = reference_matrix_inverse(covariance)?;
    let r: Vec<f64> = v.iter().zip(mean).map(|(a, b)| a - b).collect();
    let quadratic: f64 = (0..k)
        .map(|i| (0..k).map(|j| r[i] * inverse[i][j] * r[j]).sum::<f64>())
        .sum();
    let det = reference_determinant(covariance)?;
    Ok(0.5 * quadratic + 0.5 * (k as f64 * math::ln(2.0 * PI) + math::ln(det)))
}

/// The Gaussian update: with a quadratic likelihood of precision `h_d` about `x_hat` and a
/// Gaussian prior `N(mu, c)`, the posterior precision `h_d + c^-1` and mean
/// `(h_d + c^-1)^-1 (h_d x_hat + c^-1 mu)`.
pub fn reference_gaussian_update(
    h_d: &[Vec<f64>],
    x_hat: &[f64],
    c: &[Vec<f64>],
    mu: &[f64],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let k = x_hat.len();
    let c_inverse = reference_matrix_inverse(c)?;
    let precision: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| h_d[i][j] + c_inverse[i][j]).collect())
        .collect();
    let rhs: Vec<f64> = (0..k)
        .map(|i| {
            (0..k)
                .map(|j| h_d[i][j] * x_hat[j] + c_inverse[i][j] * mu[j])
                .sum()
        })
        .collect();
    let covariance = reference_matrix_inverse(&precision)?;
    let mean = (0..k)
        .map(|i| (0..k).map(|j| covariance[i][j] * rhs[j]).sum())
        .collect();
    Ok((mean, precision))
}

/// `-ln N(x; 0, sd^2)`.
fn normal_nll(x: f64, sd: f64) -> f64 {
    0.5 * (x / sd) * (x / sd) + math::ln(sd) + 0.5 * math::ln(2.0 * PI)
}

/// `-ln p(x)` for `x ~ C+(0, s)`.
fn half_cauchy_nll(x: f64, s: f64) -> f64 {
    -math::ln(2.0 / (PI * s)) + math::ln(1.0 + (x / s) * (x / s))
}

/// `-ln p(x)` of a positive scale under the named law: `half_cauchy [s]`, `half_student_t
/// [df, s]`, `half_normal [s]`, `exponential [rate]`, `lognormal [mu, sigma]`, `gamma [shape,
/// rate]`, `inverse_gamma [shape, scale]`, or `fixed` (a constant: no density).
pub fn reference_positive_scale_nll(family: &str, parameters: &[f64], x: f64) -> f64 {
    match family {
        "half_cauchy" => half_cauchy_nll(x, parameters[0]),
        "half_student_t" => {
            let (df, s) = (parameters[0], parameters[1]);
            let density = 2.0
                * math::exp(reference_ln_gamma(0.5 * (df + 1.0)) - reference_ln_gamma(0.5 * df))
                / ((df * PI).sqrt() * s)
                * math::powf(1.0 + x * x / (df * s * s), -0.5 * (df + 1.0));
            -math::ln(density)
        }
        "half_normal" => {
            let s = parameters[0];
            -math::ln((2.0 / PI).sqrt() / s * math::exp(-0.5 * x * x / (s * s)))
        }
        "exponential" => -math::ln(parameters[0] * math::exp(-parameters[0] * x)),
        "lognormal" => {
            let (mu, sigma) = (parameters[0], parameters[1]);
            normal_nll(math::ln(x) - mu, sigma) + math::ln(x)
        }
        "gamma" => gamma_nll(x, parameters[0], parameters[1]),
        // The gamma density of 1 / x times its Jacobian x^-2.
        "inverse_gamma" => gamma_nll(1.0 / x, parameters[0], parameters[1]) + 2.0 * math::ln(x),
        "fixed" => 0.0,
        other => panic!("no positive-scale law named {other}"),
    }
}

/// `-ln p(x)` for `x ~ Gamma(shape, rate)`.
fn gamma_nll(x: f64, shape: f64, rate: f64) -> f64 {
    -shape * math::ln(rate) + reference_ln_gamma(shape) - (shape - 1.0) * math::ln(x) + rate * x
}

/// `-ln p(beta, tau, lambda, [c^2])` of the grouped regularized horseshoe on the scales' own
/// values (issue #379; Piironen and Vehtari 2017, equation 2.8, one local scale per group):
/// `beta_k ~ N(0, (tau lambda~_g / u_k)^2)`, `lambda~^2 = c^2 lambda^2 / (c^2 + tau^2 lambda^2)`,
/// `tau` and each `lambda_g` under the positive-scale law named by `global` and `local`
/// ([`reference_positive_scale_nll`]) and, with `slab = (df, scale)`,
/// `c^2 ~ InvGamma(df/2, df scale^2/2)`.
#[allow(clippy::too_many_arguments)]
pub fn reference_regularized_horseshoe_nll(
    beta: &[f64],
    groups: &[usize],
    units: &[f64],
    tau: f64,
    lambda: &[f64],
    c2: f64,
    global: (&str, &[f64]),
    local: (&str, &[f64]),
    slab: Option<(f64, f64)>,
) -> f64 {
    let mut value = reference_positive_scale_nll(global.0, global.1, tau);
    for l in lambda {
        value += reference_positive_scale_nll(local.0, local.1, *l);
    }
    if let Some((df, scale)) = slab {
        // InvGamma(alpha, beta) of c^2: the gamma density of 1 / c^2 times its Jacobian c^-4.
        let (alpha, rate) = (0.5 * df, 0.5 * df * scale * scale);
        value += gamma_nll(1.0 / c2, alpha, rate) + 2.0 * math::ln(c2);
    }
    for (k, b) in beta.iter().enumerate() {
        let l = lambda[groups[k]];
        let regularized = (c2 * l * l / (c2 + tau * tau * l * l)).sqrt();
        value += normal_nll(*b, tau * regularized / units[k]);
    }
    value
}

/// `-ln p(beta, tau^2, [lambda^2])` of the Bayesian group LASSO on the scales' own values (issue
/// #379; Kyung, Gill, Ghosh and Casella 2010, section 3.2, without their conditioning on a
/// residual variance): `beta_k ~ N(0, tau_g^2 / u_k^2)`,
/// `tau_g^2 ~ Gamma((m_g + 1)/2, (w_g lambda)^2/2)` and, with `hyper = (shape, rate)`,
/// `lambda^2 ~ Gamma(shape, rate)`.
pub fn reference_bayesian_group_lasso_nll(
    beta: &[f64],
    groups: &[usize],
    units: &[f64],
    weights: &[f64],
    tau2: &[f64],
    lambda2: f64,
    hyper: Option<(f64, f64)>,
) -> f64 {
    let mut value = 0.0;
    if let Some((shape, rate)) = hyper {
        value += gamma_nll(lambda2, shape, rate);
    }
    for (g, t) in tau2.iter().enumerate() {
        let size = groups.iter().filter(|member| **member == g).count() as f64;
        value += gamma_nll(
            *t,
            0.5 * (size + 1.0),
            0.5 * weights[g] * weights[g] * lambda2,
        );
    }
    for (k, b) in beta.iter().enumerate() {
        value += normal_nll(*b, tau2[groups[k]].sqrt() / units[k]);
    }
    value
}

/// The trapezoid rule over `v = ln t` on `[-60, 60]` of `exp(log_integrand(t)) t`.
fn log_scale_integral(log_integrand: impl Fn(f64) -> f64) -> f64 {
    let points = 240_001;
    let (low, high) = (-60.0, 60.0);
    let step = (high - low) / (points - 1) as f64;
    let mut sum = 0.0;
    for i in 0..points {
        let v = low + step * i as f64;
        let weight = if i == 0 || i == points - 1 { 0.5 } else { 1.0 };
        sum += weight * math::exp(log_integrand(math::exp(v)) + v);
    }
    sum * step
}

/// `ln int N(x; 0, t I_m) Gamma(t; (m + 1)/2, rate^2/2) dt` by quadrature: the group LASSO's
/// density of one group's (unit-scaled) coefficients with its scale integrated out.
pub fn reference_group_lasso_scale_mixture_log_density(x: &[f64], rate: f64) -> f64 {
    let m = x.len() as f64;
    let norm2: f64 = x.iter().map(|v| v * v).sum();
    math::ln(log_scale_integral(|t| {
        -(0.5 * m * math::ln(2.0 * PI * t) + 0.5 * norm2 / t)
            - gamma_nll(t, 0.5 * (m + 1.0), 0.5 * rate * rate)
    }))
}

/// `ln` of the multivariate Laplace `C_m rate^m exp(-rate ||x||)`,
/// `C_m = Gamma(m/2) / (2 pi^(m/2) Gamma(m))`.
pub fn reference_group_laplace_log_density(x: &[f64], rate: f64) -> f64 {
    let m = x.len() as f64;
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    reference_ln_gamma(0.5 * m) - math::ln(2.0) - 0.5 * m * math::ln(PI) - reference_ln_gamma(m)
        + m * math::ln(rate)
        - rate * norm
}

/// The mean and standard deviation of `tau^2` given a group's coefficients under the Bayesian
/// group LASSO, by quadrature of `p(t | x) prop. t^(-1/2) exp(-||x||^2 / (2 t) - rate^2 t / 2)`
/// (the group's size cancels).
pub fn reference_group_lasso_conditional_scale_moments(norm2: f64, rate: f64) -> (f64, f64) {
    let kernel = |t: f64| -0.5 * math::ln(t) - 0.5 * norm2 / t - 0.5 * rate * rate * t;
    let mass = log_scale_integral(kernel);
    let first = log_scale_integral(|t| kernel(t) + math::ln(t)) / mass;
    let second = log_scale_integral(|t| kernel(t) + 2.0 * math::ln(t)) / mass;
    (first, (second - first * first).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_one_dimensional_inverse_wishart_is_the_inverse_gamma() {
        // IW_1(nu, psi) on a variance is inverse-gamma(nu/2, psi/2).
        let (nu, psi, x) = (7.0, 0.6, 0.13);
        let iw = reference_inverse_wishart_nll(&[vec![x]], nu, &[vec![psi]]).unwrap();
        let (a, b) = (nu / 2.0, psi / 2.0);
        let ig = -(a * math::ln(b) - reference_ln_gamma(a) - (a + 1.0) * math::ln(x) - b / x);
        assert!((iw - ig).abs() < 1e-12, "{iw} vs {ig}");
    }

    #[test]
    fn the_gaussian_update_of_a_scalar_is_the_precision_weighted_mean() {
        let (mean, precision) =
            reference_gaussian_update(&[vec![4.0]], &[1.0], &[vec![0.5]], &[3.0]).unwrap();
        assert!((precision[0][0] - 6.0).abs() < 1e-14);
        assert!((mean[0] - (4.0 * 1.0 + 2.0 * 3.0) / 6.0).abs() < 1e-14);
    }
}
