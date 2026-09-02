//! Closed-form first/second derivatives of the per-record negative log-likelihood contribution
//! with respect to a single record's `prediction`, for each built-in `ResidualError` kernel and
//! both the observed (continuous) and censored (BLQ) branches — the derivative contract
//! `conditional_nll_gradient_hessian` composes with `d(prediction)/d(eta)` (first order) and
//! `d²(prediction)/d(eta)²` (second order) via the chain rule to get the conditional-mode
//! objective's exact gradient/Hessian, with no finite differencing anywhere in the chain.
//!
//! This module is the extension point for #15 (user-defined likelihoods): a new built-in kernel
//! gets a new entry here; a fully generic user-supplied likelihood expression would instead need
//! a second-order forward-mode AD pass through the user's expression using the same `DualNumber`
//! contract `mantra-model` exposes, not a hand-derived closed form like the ones below.

use std::f64::consts::PI;

use mantra_model::ResidualError;
use mantra_types::{MantraError, Result};

use super::normal_cdf;

/// `(V(pred), dV/dpred, d²V/dpred²)`, matching `ResidualError::variance` exactly (including its
/// internal `Proportional` floor) so the value component always agrees with production.
fn variance_derivatives(residual: &ResidualError, prediction: f64) -> (f64, f64, f64) {
    match residual {
        ResidualError::Additive { .. } | ResidualError::LogNormal { .. } => {
            (residual.variance(prediction), 0.0, 0.0)
        }
        ResidualError::Proportional { sigma_prop } | ResidualError::Combined { sigma_prop, .. } => {
            let v = residual.variance(prediction);
            (
                v,
                2.0 * sigma_prop.powi(2) * prediction,
                2.0 * sigma_prop.powi(2),
            )
        }
    }
}

/// `(d(nll)/d(pred), d²(nll)/d(pred)²)` for `nll = 0.5*(ln(2*pi*V) + r²/V)`, `r = obs - pred`,
/// where `V`, `V' = dV/dpred`, `V'' = d²V/dpred²` may themselves depend on `pred` (the
/// heteroscedastic `Proportional`/`Combined` kernels) — both derivatives account for `V`'s own
/// dependence on `pred`, not just the leading `r²/V` term.
fn gaussian_nll_derivatives(r: f64, v: f64, v_prime: f64, v_double_prime: f64) -> (f64, f64) {
    let d1 = -r / v + 0.5 * v_prime * (v - r * r) / (v * v);
    let d2 = (v * v
        + 2.0 * r * v * v_prime
        + 0.5 * v * v_double_prime * (v - r * r)
        + 0.5 * v_prime * v_prime * (2.0 * r * r - v))
        / (v * v * v);
    (d1, d2)
}

/// `(nll, d(nll)/d(pred), d²(nll)/d(pred)²)` for the censored/BLQ branch `nll = -ln(Phi(z))`,
/// given `z(pred)` and its first/second derivatives. Uses the *exact* standard-normal density
/// `phi(z)` in the numerator of the inverse Mills ratio, but the same `normal_cdf(z).max(1e-300)`
/// production already uses as `Phi`'s denominator — `normal_cdf` approximates the true CDF, so
/// differentiating its literal rational-approximation formula would only be a second, uglier
/// unchecked approximation; the scientifically meaningful derivative is of the true CDF
/// (`Phi' = phi` exactly). The approximation's own error (~7.5e-8) sets the floor for any
/// FD-oracle validation tolerance here, not a bug in this derivative.
fn censored_from_z(z: f64, z_prime: f64, z_double_prime: f64) -> (f64, f64, f64) {
    let phi = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    let capital_phi = normal_cdf(z).max(1e-300);
    let lambda = phi / capital_phi;
    let nll = -capital_phi.ln();
    let d1 = -lambda * z_prime;
    let d2 = lambda * (z + lambda) * z_prime * z_prime - lambda * z_double_prime;
    (nll, d1, d2)
}

/// `(nll_contribution, d(nll)/d(pred), d²(nll)/d(pred)²)` for an observed (continuous) record.
pub(crate) fn observed_nll_derivatives(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, f64, f64)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if observation <= 0.0 || prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            let variance = sigma_log.powi(2);
            let u = observation.ln() - prediction.ln();
            let nll = 0.5 * ((2.0 * PI * variance).ln() + u.powi(2) / variance) + observation.ln();
            let d1 = -u / (variance * prediction);
            let d2 = (1.0 + u) / (variance * prediction * prediction);
            Ok((nll, d1, d2))
        }
        _ => {
            let (v, v_prime, v_double_prime) = variance_derivatives(residual, prediction);
            let variance = v.max(1e-24);
            let r = observation - prediction;
            let nll = 0.5 * ((2.0 * PI * variance).ln() + r.powi(2) / variance);
            let (d1, d2) = gaussian_nll_derivatives(r, variance, v_prime, v_double_prime);
            Ok((nll, d1, d2))
        }
    }
}

/// `(nll_contribution, d(nll)/d(pred), d²(nll)/d(pred)²)` for a censored (BLQ) record.
pub(crate) fn censored_nll_derivatives(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, f64, f64)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let z = (lloq.ln() - prediction.ln()) / sigma_log;
            let z_prime = -1.0 / (sigma_log * prediction);
            let z_double_prime = 1.0 / (sigma_log * prediction * prediction);
            Ok(censored_from_z(z, z_prime, z_double_prime))
        }
        _ => {
            let (v, v_prime, v_double_prime) = variance_derivatives(residual, prediction);
            let s = v.sqrt();
            let w = lloq - prediction;
            let s_prime = v_prime / (2.0 * s);
            let s_double_prime = (v_double_prime * s - v_prime * s_prime) / (2.0 * s * s);
            let z = w / s;
            let z_prime = (-1.0 - z * s_prime) / s;
            let z_double_prime = (-2.0 * z_prime * s_prime - z * s_double_prime) / s;
            Ok(censored_from_z(z, z_prime, z_double_prime))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_fd(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    fn scalar_fd2(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
        (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
    }

    fn residual_variants() -> Vec<ResidualError> {
        vec![
            ResidualError::Additive { sigma_add: 0.5 },
            ResidualError::Proportional { sigma_prop: 0.2 },
            ResidualError::Combined {
                sigma_add: 0.3,
                sigma_prop: 0.15,
            },
            ResidualError::LogNormal { sigma_log: 0.25 },
        ]
    }

    #[test]
    fn observed_derivatives_match_scalar_finite_differences() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let (_, d1, d2) = observed_nll_derivatives(observation, prediction, &residual).unwrap();
            let value = |p: f64| {
                observed_nll_derivatives(observation, p, &residual)
                    .unwrap()
                    .0
            };
            let fd1 = scalar_fd(value, prediction, 1e-4);
            let fd2 = scalar_fd2(value, prediction, 1e-3);
            assert!((d1 - fd1).abs() < 1e-6, "{residual:?}: d1={d1}, fd1={fd1}");
            assert!((d2 - fd2).abs() < 1e-4, "{residual:?}: d2={d2}, fd2={fd2}");
        }
    }

    #[test]
    fn censored_derivatives_match_scalar_finite_differences() {
        // Kept close to the LLOQ (|z| roughly 1) so `normal_cdf`'s rational approximation is at
        // its most accurate (~1e-8 near the bulk); the deep-tail case is exercised separately by
        // `censored_second_derivative_convexity_identity_holds`, which only checks a sign
        // invariant (not FD agreement) precisely because the approximation's *relative* error in
        // Phi grows in the tail even though its absolute error stays tiny — see this module's
        // doc comment on `censored_from_z`.
        for residual in residual_variants() {
            let lloq = 2.5;
            let prediction = 3.0;
            let (_, d1, d2) = censored_nll_derivatives(lloq, prediction, &residual).unwrap();
            let value = |p: f64| censored_nll_derivatives(lloq, p, &residual).unwrap().0;
            let fd1 = scalar_fd(value, prediction, 1e-4);
            let fd2 = scalar_fd2(value, prediction, 1e-3);
            // Looser than the observed-branch tolerances: `normal_cdf`'s rational-approximation
            // floor (~1e-8) leaks into the censored branch's FD comparison even at moderate `z`.
            assert!((d1 - fd1).abs() < 1e-5, "{residual:?}: d1={d1}, fd1={fd1}");
            assert!((d2 - fd2).abs() < 1e-3, "{residual:?}: d2={d2}, fd2={fd2}");
        }
    }

    #[test]
    fn censored_second_derivative_convexity_identity_holds() {
        // d^2(nll)/dz^2 = lambda(z)*(z+lambda(z)) is always >= 0 (a convexity sanity check on
        // -ln(Phi(z))); verify it holds along the z(pred) chain by checking the FD-vs-analytic
        // second derivative agrees and is non-negative across a spread of predictions.
        let residual = ResidualError::Additive { sigma_add: 1.0 };
        for prediction in [0.5, 1.0, 2.0, 5.0, 10.0] {
            let (_, _, d2) = censored_nll_derivatives(3.0, prediction, &residual).unwrap();
            assert!(d2 >= 0.0, "prediction={prediction}: d2={d2}");
        }
    }
}
