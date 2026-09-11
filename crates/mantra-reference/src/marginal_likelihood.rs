//! Independent oracles for the population marginal likelihood
//! $\int p(y_i \mid \eta) \, p(\eta) \, d\eta$, used only to audit the Laplace approximation's
//! error for low-dimensional (at most 2 random effects) calibration-ladder tiers (issue #10).
//! Full importance-sampling/quadrature audits of Laplace-pullback metrics at arbitrary
//! dimension are issue #53 / G3 scope, not this module's.
//!
//! Per this crate's "types, not algorithms" contract: the 1D/2D oracles below reuse
//! [`crate::variability::reference_simpson_normal_expectation`] (composite Simpson's rule) as
//! their numerical primitive — a different algorithm from both production's Laplace closure and
//! `mantra-engine::variability::GaussHermiteRule`'s Golub-Welsch adaptive Gauss-Hermite
//! quadrature.

use crate::variability::reference_simpson_normal_expectation;

/// Tier 0's exact closed form for the normal-normal random-intercept model
/// $y_{ij} = \theta + \eta_i + \varepsilon_{ij}$, $\eta_i \sim \mathcal{N}(0, \omega^2)$,
/// $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$ iid. Marginalizing $\eta_i$ analytically gives
/// $y_i \sim \mathcal{N}(\theta \mathbf{1}, \sigma^2 I + \omega^2 J)$ (compound symmetry), whose
/// inverse and determinant have a closed form via the Sherman-Morrison / matrix-determinant
/// lemma. Returns the subject's marginal log-likelihood $\log p(y_i)$.
///
/// Independent of `mantra-engine`'s Cholesky-based eta-prior/observation-likelihood evaluation
/// path — this is a direct multivariate-normal closed form, not a re-derivation of the Laplace
/// closure being audited.
pub fn reference_normal_intercept_marginal_loglik(
    y: &[f64],
    theta: f64,
    omega: f64,
    sigma: f64,
) -> f64 {
    let n = y.len() as f64;
    let omega_sq = omega * omega;
    let sigma_sq = sigma * sigma;

    let deviations: Vec<f64> = y.iter().map(|value| value - theta).collect();
    let sum_sq: f64 = deviations.iter().map(|d| d * d).sum();
    let sum: f64 = deviations.iter().sum();

    let denominator = sigma_sq + n * omega_sq;
    let quadratic_form = (sum_sq - (omega_sq / denominator) * sum * sum) / sigma_sq;
    let log_det = (n - 1.0) * sigma_sq.ln() + denominator.ln();

    -0.5 * n * (2.0 * std::f64::consts::PI).ln() - 0.5 * log_det - 0.5 * quadratic_form
}

/// Numerically stable `log(E_z[exp(-g(z))])` for `z ~ N(0, 1)`, via Simpson's rule under a
/// standard-normal weight with a max-subtraction shift for stability (`g` is a negative
/// log-likelihood, so `exp(-g)` can otherwise under/overflow before the expectation is taken).
///
/// The shift must be an (approximate) minimum of `g` over the integration domain, not `g(0.0)`:
/// when the subject's true conditional mode is far from `z = 0` (e.g. auditing an under-converged
/// population fit, where the population-level eta prior mean is a poor predictor of any one
/// subject's individual optimum), `g` at that mode can be many orders of magnitude below `g(0.0)`,
/// and `exp(-(g(z) - g(0.0)))` then overflows to `f64::INFINITY` right where the integrand's mass
/// actually is. A coarse pre-scan over the same evenly spaced nodes `reference_simpson_normal_
/// expectation` will evaluate finds a safe shift at the cost of one extra pass over `g` — a
/// deliberate cost/robustness tradeoff for this audit-level oracle, not a production hot path.
fn log_expectation_of_negated<F: Fn(f64) -> f64>(g: F, truncation: f64, intervals: usize) -> f64 {
    let n = if intervals % 2 != 0 {
        intervals + 1
    } else {
        intervals
    };
    let mut baseline = g(0.0);
    for i in 0..=n {
        let z = -truncation + (2.0 * truncation) * (i as f64) / (n as f64);
        let value = g(z);
        if value.is_finite() && value < baseline {
            baseline = value;
        }
    }
    let shifted_expectation =
        reference_simpson_normal_expectation(|z| (-(g(z) - baseline)).exp(), truncation, intervals);
    -baseline + shifted_expectation.ln()
}

/// Single-random-effect adaptive-quadrature oracle for the subject marginal log-likelihood
/// $\log \int p(y_i \mid \eta) \, \mathcal{N}(\eta; 0, \omega^2) \, d\eta$, via the change of
/// variables $\eta = \omega z$, $z \sim \mathcal{N}(0, 1)$ (the $\omega$ Jacobian cancels exactly
/// against the change-of-variables density, leaving a plain standard-normal expectation).
///
/// `data_conditional_nll` **must** be the data-only term $-\log p(y_i \mid \eta)$ (e.g.
/// `mantra_engine::observation_nll(&mantra_engine::simulate_subject(model, subject, &[eta])?,
/// &model.residual)?`) — **never** `mantra_engine::conditional_nll`, which already folds in the
/// eta-prior term; using it here would double-count the prior.
///
/// `truncation` is the half-width (in standard-normal units) of the integration domain and
/// `intervals` the Simpson panel count; both should comfortably exceed the posterior's effective
/// support (e.g. `truncation = 8.0`, `intervals = 128` for a well-identified subject).
pub fn reference_marginal_loglik_1d<F: Fn(f64) -> f64>(
    data_conditional_nll: F,
    omega: f64,
    truncation: f64,
    intervals: usize,
) -> f64 {
    log_expectation_of_negated(|z| data_conditional_nll(omega * z), truncation, intervals)
}

/// Two-(possibly correlated)-random-effect adaptive-quadrature oracle, for Tier 2/6's correlated
/// or paired-eta scenarios. `omega_chol` is the lower-triangular Cholesky factor `L` of the 2x2
/// Omega block, so `eta = L * z` for `z = (z1, z2) ~ N(0, I)` — as in the 1D case, the Jacobian
/// of this change of variables cancels exactly against the multivariate-normal density, leaving
/// a plain bivariate-standard-normal expectation (computed by nesting the 1D Simpson oracle,
/// i.e. Fubini's theorem applied to the two independent standard-normal coordinates).
///
/// `data_conditional_nll` must be the data-only term $-\log p(y_i \mid \eta_1, \eta_2)$, with the
/// same double-counting caveat as [`reference_marginal_loglik_1d`].
pub fn reference_marginal_loglik_2d<F: Fn(f64, f64) -> f64>(
    data_conditional_nll: F,
    omega_chol: [[f64; 2]; 2],
    truncation: f64,
    intervals: usize,
) -> f64 {
    let eta = |z1: f64, z2: f64| -> (f64, f64) {
        let eta1 = omega_chol[0][0] * z1;
        let eta2 = omega_chol[1][0] * z1 + omega_chol[1][1] * z2;
        (eta1, eta2)
    };

    // Baseline shift for numerical stability, mirroring `log_expectation_of_negated`'s 1D
    // approach but nested over both coordinates: an approximate minimum of `data_conditional_nll`
    // over the evaluation grid, not the value at (z1=0, z2=0) — see that function's doc for why
    // the latter can overflow the shifted exponential right where the integrand's mass is.
    let n = if intervals % 2 != 0 {
        intervals + 1
    } else {
        intervals
    };
    let (eta1_zero, eta2_zero) = eta(0.0, 0.0);
    let mut baseline = data_conditional_nll(eta1_zero, eta2_zero);
    for i in 0..=n {
        let z1 = -truncation + (2.0 * truncation) * (i as f64) / (n as f64);
        for j in 0..=n {
            let z2 = -truncation + (2.0 * truncation) * (j as f64) / (n as f64);
            let (eta1, eta2) = eta(z1, z2);
            let value = data_conditional_nll(eta1, eta2);
            if value.is_finite() && value < baseline {
                baseline = value;
            }
        }
    }

    let shifted_expectation = reference_simpson_normal_expectation(
        |z1| {
            reference_simpson_normal_expectation(
                |z2| {
                    let (eta1, eta2) = eta(z1, z2);
                    (-(data_conditional_nll(eta1, eta2) - baseline)).exp()
                },
                truncation,
                intervals,
            )
        },
        truncation,
        intervals,
    );

    -baseline + shifted_expectation.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_intercept_closed_form_matches_direct_multivariate_normal_density() {
        // n=2 case: covariance is [[sigma^2+omega^2, omega^2], [omega^2, sigma^2+omega^2]].
        // Compute the reference density directly via its 2x2 inverse/determinant and compare.
        let theta = 3.0;
        let omega = 1.5;
        let sigma = 0.8;
        let y = [4.2, 2.1];

        let omega_sq = omega * omega;
        let sigma_sq = sigma * sigma;
        let a = sigma_sq + omega_sq;
        let b = omega_sq;
        let det: f64 = a * a - b * b;
        let inv_a = a / det;
        let inv_b = -b / det;

        let d0 = y[0] - theta;
        let d1 = y[1] - theta;
        let quadratic_form = inv_a * d0 * d0 + 2.0 * inv_b * d0 * d1 + inv_a * d1 * d1;
        let expected =
            -0.5 * 2.0 * (2.0 * std::f64::consts::PI).ln() - 0.5 * det.ln() - 0.5 * quadratic_form;

        let actual = reference_normal_intercept_marginal_loglik(&y, theta, omega, sigma);
        assert!(
            (actual - expected).abs() < 1e-10,
            "actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn marginal_loglik_1d_matches_closed_form_for_a_normal_intercept_subject() {
        // For the same normal-normal model, the "data_conditional_nll" for a subject observed
        // once is exactly the additive-normal NLL of a single observation given eta.
        let theta = 3.0;
        let omega = 1.5;
        let sigma = 0.8;
        let y0 = 4.2;

        let data_conditional_nll = |eta: f64| {
            let mean = theta + eta;
            let resid = y0 - mean;
            0.5 * (resid * resid) / (sigma * sigma)
                + 0.5 * (2.0 * std::f64::consts::PI * sigma * sigma).ln()
        };

        let quadrature = reference_marginal_loglik_1d(data_conditional_nll, omega, 10.0, 400);
        let closed_form = reference_normal_intercept_marginal_loglik(&[y0], theta, omega, sigma);

        assert!(
            (quadrature - closed_form).abs() < 1e-6,
            "quadrature={quadrature}, closed_form={closed_form}"
        );
    }

    #[test]
    fn marginal_loglik_1d_stays_finite_when_the_mode_is_far_from_zero() {
        // Regression test for a numerical-stability bug found while diagnosing #113: shifting by
        // `g(0.0)` alone (instead of an approximate minimum over the integration domain) overflows
        // `exp(-(g(z) - g(0.0)))` whenever the true conditional mode is far from z=0 with a tight
        // residual scale — exactly the situation auditing an under-converged population fit can
        // produce. theta=0, sigma=0.1, y0=5.0 puts the mode near z=5 (omega=1.0) while
        // g(0.0) - g(mode) is ~1250 — comfortably past `exp`'s ~709 overflow threshold under the
        // old baseline choice, while still leaving the posterior peak (width ~sigma/omega=0.1)
        // well resolved at this test's grid spacing (truncation/intervals = 16/800 = 0.02).
        let theta = 0.0;
        let omega = 1.0;
        let sigma = 0.1;
        let y0 = 5.0;

        let data_conditional_nll = |eta: f64| {
            let resid = y0 - (theta + eta);
            0.5 * (resid * resid) / (sigma * sigma)
                + 0.5 * (2.0 * std::f64::consts::PI * sigma * sigma).ln()
        };

        let quadrature = reference_marginal_loglik_1d(data_conditional_nll, omega, 8.0, 800);
        let closed_form = reference_normal_intercept_marginal_loglik(&[y0], theta, omega, sigma);

        assert!(quadrature.is_finite(), "quadrature={quadrature}");
        assert!(
            (quadrature - closed_form).abs() < 1e-3,
            "quadrature={quadrature}, closed_form={closed_form}"
        );
    }

    #[test]
    fn marginal_loglik_2d_matches_1d_when_second_dimension_is_degenerate() {
        // omega_chol with a zero second row collapses eta2 to 0 deterministically, so the 2D
        // oracle should reduce to the 1D oracle applied to eta1 alone.
        let theta = 1.0;
        let omega = 0.6;
        let sigma = 0.4;
        let y0 = 1.3;

        let data_conditional_nll_1d = |eta: f64| {
            let resid = y0 - (theta + eta);
            0.5 * (resid * resid) / (sigma * sigma)
        };
        let data_conditional_nll_2d = |eta1: f64, _eta2: f64| data_conditional_nll_1d(eta1);

        let one_d = reference_marginal_loglik_1d(data_conditional_nll_1d, omega, 8.0, 128);
        let two_d = reference_marginal_loglik_2d(
            data_conditional_nll_2d,
            [[omega, 0.0], [0.0, 1.0]],
            8.0,
            128,
        );

        assert!((one_d - two_d).abs() < 1e-6, "one_d={one_d}, two_d={two_d}");
    }
}
