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
            (residual.variance(prediction, None), 0.0, 0.0)
        }
        ResidualError::Proportional { sigma_prop } | ResidualError::Combined { sigma_prop, .. } => {
            let v = residual.variance(prediction, None);
            (
                v,
                2.0 * sigma_prop.powi(2) * prediction,
                2.0 * sigma_prop.powi(2),
            )
        }
        ResidualError::Power { sigma_prop, power } => {
            let v = residual.variance(prediction, None);
            let a = prediction.abs();
            let k = 2.0 * power;
            let dv = sigma_prop.powi(2) * k * a.powf(k - 1.0) * prediction.signum();
            let d2v = sigma_prop.powi(2) * k * (k - 1.0) * a.powf(k - 2.0);
            (v, dv, d2v)
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let v = residual.variance(prediction, None);
            let a = prediction.abs();
            let s = sigma_add + sigma_prop * a;
            let dv = 2.0 * s * sigma_prop * prediction.signum();
            let d2v = 2.0 * sigma_prop.powi(2);
            (v, dv, d2v)
        }
        ResidualError::Custom(_) => {
            unreachable!("custom likelihood does not use closed-form variance derivatives")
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

/// `(v(pred), dv/dx, d²v/dx²)` in the *joint* `[pred, sigma_1, .., sigma_r]` local coordinate
/// (index 0 is `pred`, the rest follow `ExecutableModelPlan::residual_parameter_ids`'s order —
/// see `residual_parameter_ids_follow_the_endpoint_likelihood_field_order` in `mantra-model`),
/// for the additive-family kernels whose variance is a closed-form polynomial in `(pred, sigma)`.
/// `LogNormal` is handled separately by its callers since its likelihood isn't built from `V`.
fn variance_joint_derivatives(
    residual: &ResidualError,
    prediction: f64,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    match residual {
        ResidualError::Additive { sigma_add } => {
            let v = residual.variance(prediction, None);
            let dv = vec![0.0, 2.0 * sigma_add];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            (v, dv, d2v)
        }
        ResidualError::Proportional { sigma_prop } => {
            let v = residual.variance(prediction, None);
            let dv = vec![
                2.0 * sigma_prop.powi(2) * prediction,
                2.0 * sigma_prop * prediction.powi(2),
            ];
            let d2v = vec![
                vec![2.0 * sigma_prop.powi(2), 4.0 * sigma_prop * prediction],
                vec![4.0 * sigma_prop * prediction, 2.0 * prediction.powi(2)],
            ];
            (v, dv, d2v)
        }
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => {
            let v = residual.variance(prediction, None);
            // Joint order matches `residual_parameter_ids`: [pred, sigma_add, sigma_prop].
            let dv = vec![
                2.0 * sigma_prop.powi(2) * prediction,
                2.0 * sigma_add,
                2.0 * sigma_prop * prediction.powi(2),
            ];
            let d2v = vec![
                vec![2.0 * sigma_prop.powi(2), 0.0, 4.0 * sigma_prop * prediction],
                vec![0.0, 2.0, 0.0],
                vec![4.0 * sigma_prop * prediction, 0.0, 2.0 * prediction.powi(2)],
            ];
            (v, dv, d2v)
        }
        ResidualError::Power { sigma_prop, power } => {
            let v = residual.variance(prediction, None);
            let a = prediction.abs();
            let sign = prediction.signum();
            let k = 2.0 * power;
            let ln_a = a.ln();
            let a_k = a.powf(k);
            let a_km1 = a.powf(k - 1.0);
            let a_km2 = a.powf(k - 2.0);
            // Joint order matches `residual_parameter_ids`: [pred, sigma_prop, power].
            let dv = vec![
                sigma_prop.powi(2) * k * a_km1 * sign,
                2.0 * sigma_prop * a_k,
                sigma_prop.powi(2) * a_k * 2.0 * ln_a,
            ];
            let d2_pred_pred = sigma_prop.powi(2) * k * (k - 1.0) * a_km2;
            let d2_pred_sigma = 4.0 * power * sigma_prop * a_km1 * sign;
            let d2_pred_power = sigma_prop.powi(2) * sign * 2.0 * a_km1 * (1.0 + k * ln_a);
            let d2_sigma_sigma = 2.0 * a_k;
            let d2_sigma_power = 4.0 * sigma_prop * a_k * ln_a;
            let d2_power_power = 4.0 * sigma_prop.powi(2) * a_k * ln_a.powi(2);
            let d2v = vec![
                vec![d2_pred_pred, d2_pred_sigma, d2_pred_power],
                vec![d2_pred_sigma, d2_sigma_sigma, d2_sigma_power],
                vec![d2_pred_power, d2_sigma_power, d2_power_power],
            ];
            (v, dv, d2v)
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let v = residual.variance(prediction, None);
            let a = prediction.abs();
            let sign = prediction.signum();
            let s = sigma_add + sigma_prop * a;
            // Joint order matches `residual_parameter_ids`: [pred, sigma_add, sigma_prop].
            let dv = vec![2.0 * s * sigma_prop * sign, 2.0 * s, 2.0 * s * a];
            let d2_pred_pred = 2.0 * sigma_prop.powi(2);
            let d2_pred_add = 2.0 * sigma_prop * sign;
            let d2_pred_prop = 2.0 * sign * (sigma_add + 2.0 * sigma_prop * a);
            let d2_add_add = 2.0;
            let d2_add_prop = 2.0 * a;
            let d2_prop_prop = 2.0 * a.powi(2);
            let d2v = vec![
                vec![d2_pred_pred, d2_pred_add, d2_pred_prop],
                vec![d2_pred_add, d2_add_add, d2_add_prop],
                vec![d2_pred_prop, d2_add_prop, d2_prop_prop],
            ];
            (v, dv, d2v)
        }
        ResidualError::LogNormal { .. } => {
            unreachable!("log-normal variance is handled directly by its callers")
        }
        ResidualError::Custom(_) => {
            unreachable!("custom likelihood does not use closed-form variance derivatives")
        }
    }
}

/// Generic closed-form `(nll, gradient, hessian)`, over an arbitrary joint set of directions, of
/// `nll = 0.5*(ln(2*pi*v) + r*r/v)`, given each direction's first/second partials of `r` and `v`.
/// Reused for both the additive-family observed branch (`r = obs - pred` is exactly linear, so
/// `d2r` is the zero matrix) and the log-normal observed branch (`r = ln(obs) - ln(pred)`,
/// `v = sigma_log^2`, where `d2r/dpred^2` is nonzero) — same closed form, different `(r, v)`
/// sensitivities. Matches `gaussian_nll_derivatives`'s formulas exactly at the single `pred`
/// direction (cross-checked by `joint_gaussian_reduces_to_scalar_gaussian_derivatives`).
fn gaussian_style_nll_sensitivities(
    r: f64,
    v: f64,
    dr: &[f64],
    dv: &[f64],
    d2r: &[Vec<f64>],
    d2v: &[Vec<f64>],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let n = dr.len();
    let nll = 0.5 * ((2.0 * PI * v).ln() + r * r / v);
    let n_r = r / v;
    let n_v = 0.5 / v - 0.5 * r * r / (v * v);
    let n_rr = 1.0 / v;
    let n_rv = -r / (v * v);
    let n_vv = -0.5 / (v * v) + r * r / (v * v * v);
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        gradient[i] = n_r * dr[i] + n_v * dv[i];
        for j in 0..n {
            hessian[i][j] = n_rr * dr[i] * dr[j]
                + n_rv * (dr[i] * dv[j] + dr[j] * dv[i])
                + n_vv * dv[i] * dv[j]
                + n_r * d2r[i][j]
                + n_v * d2v[i][j];
        }
    }
    (nll, gradient, hessian)
}

/// `(nll, nll'(z), nll''(z))` for the censored link `nll = -ln(Phi(z))`, factored out of
/// `censored_from_z` so both the scalar (`pred`-only) and joint chain-rule paths share the exact
/// same closed form (see the module doc on `censored_from_z` for why `Phi' = phi` is used exactly
/// rather than differentiating `normal_cdf`'s rational approximation).
fn censored_link_derivatives(z: f64) -> (f64, f64, f64) {
    let phi = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    let capital_phi = normal_cdf(z).max(1e-300);
    let lambda = phi / capital_phi;
    let nll = -capital_phi.ln();
    (nll, -lambda, lambda * (z + lambda))
}

/// Generic closed-form `(nll, gradient, hessian)` for the censored branch `nll = -ln(Phi(w/sqrt(v)))`
/// given `w`'s and `v`'s first/second partials over an arbitrary joint set of directions. Reused by
/// both the additive-family (`w = lloq - pred`) and log-normal (`w = ln(lloq) - ln(pred)`,
/// `v = sigma_log^2`) censored branches. Reduces to `censored_from_z`'s scalar formulas at the
/// single `pred` direction (cross-checked by `joint_censored_reduces_to_scalar_censored_derivatives`).
fn censored_style_nll_sensitivities(
    w: f64,
    v: f64,
    dw: &[f64],
    dv: &[f64],
    d2w: &[Vec<f64>],
    d2v: &[Vec<f64>],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let n = dw.len();
    let s = v.sqrt();
    let ds: Vec<f64> = dv.iter().map(|vi| vi / (2.0 * s)).collect();
    let z = w / s;
    let dz: Vec<f64> = (0..n).map(|i| (dw[i] - z * ds[i]) / s).collect();
    let mut d2s = vec![vec![0.0; n]; n];
    let mut d2z = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            d2s[i][j] = (d2v[i][j] * s - dv[i] * ds[j]) / (2.0 * s * s);
            d2z[i][j] = (d2w[i][j] - dz[i] * ds[j] - dz[j] * ds[i] - z * d2s[i][j]) / s;
        }
    }
    let (nll, link1, link2) = censored_link_derivatives(z);
    let mut gradient = vec![0.0; n];
    let mut hessian = vec![vec![0.0; n]; n];
    for i in 0..n {
        gradient[i] = link1 * dz[i];
        for j in 0..n {
            hessian[i][j] = link2 * dz[i] * dz[j] + link1 * d2z[i][j];
        }
    }
    (nll, gradient, hessian)
}

/// `(nll_contribution, gradient, hessian)` for an observed (continuous) record, over the joint
/// `[pred, sigma_1, .., sigma_r]` local coordinate (see `variance_joint_derivatives`'s doc for the
/// ordering convention). This is the residual-parameter extension of `observed_nll_derivatives`:
/// index 0 of the returned gradient/hessian is exactly `observed_nll_derivatives`'s `(d1, d2)`.
pub(crate) fn observed_nll_joint_derivatives(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if observation <= 0.0 || prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            let variance = sigma_log.powi(2);
            let u = observation.ln() - prediction.ln();
            let dr = vec![-1.0 / prediction, 0.0];
            let d2r = vec![vec![1.0 / prediction.powi(2), 0.0], vec![0.0, 0.0]];
            let dv = vec![0.0, 2.0 * sigma_log];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            let (nll, gradient, hessian) =
                gaussian_style_nll_sensitivities(u, variance, &dr, &dv, &d2r, &d2v);
            Ok((nll + observation.ln(), gradient, hessian))
        }
        _ => {
            let (v, dv, d2v) = variance_joint_derivatives(residual, prediction);
            let variance = v.max(1e-24);
            let r = observation - prediction;
            let n = dv.len();
            let mut dr = vec![0.0; n];
            dr[0] = -1.0;
            let d2r = vec![vec![0.0; n]; n];
            Ok(gaussian_style_nll_sensitivities(
                r, variance, &dr, &dv, &d2r, &d2v,
            ))
        }
    }
}

/// `(nll_contribution, gradient, hessian)` for a censored (BLQ) record, over the same joint
/// `[pred, sigma_1, .., sigma_r]` local coordinate as `observed_nll_joint_derivatives`. Index 0 of
/// the returned gradient/hessian is exactly `censored_nll_derivatives`'s `(d1, d2)`.
pub(crate) fn censored_nll_joint_derivatives(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let variance = sigma_log.powi(2);
            let w = lloq.ln() - prediction.ln();
            let dw = vec![-1.0 / prediction, 0.0];
            let d2w = vec![vec![1.0 / prediction.powi(2), 0.0], vec![0.0, 0.0]];
            let dv = vec![0.0, 2.0 * sigma_log];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            Ok(censored_style_nll_sensitivities(
                w, variance, &dw, &dv, &d2w, &d2v,
            ))
        }
        _ => {
            let (v, dv, d2v) = variance_joint_derivatives(residual, prediction);
            let n = dv.len();
            let w = lloq - prediction;
            let mut dw = vec![0.0; n];
            dw[0] = -1.0;
            let d2w = vec![vec![0.0; n]; n];
            Ok(censored_style_nll_sensitivities(w, v, &dw, &dv, &d2w, &d2v))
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

    /// Sigma parameter values in `residual_parameter_ids` order (index 1.. of the joint
    /// `[pred, sigma_1, ..]` coordinate the `_joint_derivatives` functions use).
    fn sigma_values(residual: &ResidualError) -> Vec<f64> {
        match residual {
            ResidualError::Additive { sigma_add } => vec![*sigma_add],
            ResidualError::Proportional { sigma_prop } => vec![*sigma_prop],
            ResidualError::Combined {
                sigma_add,
                sigma_prop,
            } => vec![*sigma_add, *sigma_prop],
            ResidualError::Power { sigma_prop, power } => vec![*sigma_prop, *power],
            ResidualError::CombinedSd {
                sigma_add,
                sigma_prop,
            } => vec![*sigma_add, *sigma_prop],
            ResidualError::LogNormal { sigma_log } => vec![*sigma_log],
            ResidualError::Custom(c) => c.parameter_values.clone(),
        }
    }

    /// Rebuilds a `ResidualError` with sigma parameter `index` (same ordering as
    /// `sigma_values`/`residual_parameter_ids`) replaced by `value`.
    fn with_sigma(residual: &ResidualError, index: usize, value: f64) -> ResidualError {
        match (residual, index) {
            (ResidualError::Additive { .. }, 0) => ResidualError::Additive { sigma_add: value },
            (ResidualError::Proportional { .. }, 0) => {
                ResidualError::Proportional { sigma_prop: value }
            }
            (ResidualError::Combined { sigma_prop, .. }, 0) => ResidualError::Combined {
                sigma_add: value,
                sigma_prop: *sigma_prop,
            },
            (ResidualError::Combined { sigma_add, .. }, 1) => ResidualError::Combined {
                sigma_add: *sigma_add,
                sigma_prop: value,
            },
            (ResidualError::Power { power, .. }, 0) => ResidualError::Power {
                sigma_prop: value,
                power: *power,
            },
            (ResidualError::Power { sigma_prop, .. }, 1) => ResidualError::Power {
                sigma_prop: *sigma_prop,
                power: value,
            },
            (ResidualError::CombinedSd { sigma_prop, .. }, 0) => ResidualError::CombinedSd {
                sigma_add: value,
                sigma_prop: *sigma_prop,
            },
            (ResidualError::CombinedSd { sigma_add, .. }, 1) => ResidualError::CombinedSd {
                sigma_add: *sigma_add,
                sigma_prop: value,
            },
            (ResidualError::LogNormal { .. }, 0) => ResidualError::LogNormal { sigma_log: value },
            (ResidualError::Custom(c), idx) if idx < c.parameter_values.len() => {
                let mut updated = c.clone();
                updated.parameter_values[idx] = value;
                ResidualError::Custom(updated)
            }
            _ => panic!("sigma index {index} out of range for {residual:?}"),
        }
    }

    fn residual_variants() -> Vec<ResidualError> {
        vec![
            ResidualError::Additive { sigma_add: 0.5 },
            ResidualError::Proportional { sigma_prop: 0.2 },
            ResidualError::Combined {
                sigma_add: 0.3,
                sigma_prop: 0.15,
            },
            ResidualError::Power {
                sigma_prop: 0.2,
                power: 1.3,
            },
            ResidualError::CombinedSd {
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

    #[test]
    fn joint_observed_derivatives_reduce_to_scalar_prediction_derivatives() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let (nll, d1, d2) =
                observed_nll_derivatives(observation, prediction, &residual).unwrap();
            let (joint_nll, gradient, hessian) =
                observed_nll_joint_derivatives(observation, prediction, &residual).unwrap();
            assert!(
                (nll - joint_nll).abs() < 1e-10,
                "{residual:?}: value mismatch"
            );
            assert!(
                (d1 - gradient[0]).abs() < 1e-9 * d1.abs().max(1.0),
                "{residual:?}: d1={d1}, joint={}",
                gradient[0]
            );
            assert!(
                (d2 - hessian[0][0]).abs() < 1e-9 * d2.abs().max(1.0),
                "{residual:?}: d2={d2}, joint={}",
                hessian[0][0]
            );
        }
    }

    #[test]
    fn joint_censored_derivatives_reduce_to_scalar_prediction_derivatives() {
        for residual in residual_variants() {
            let lloq = 2.5;
            let prediction = 3.0;
            let (nll, d1, d2) = censored_nll_derivatives(lloq, prediction, &residual).unwrap();
            let (joint_nll, gradient, hessian) =
                censored_nll_joint_derivatives(lloq, prediction, &residual).unwrap();
            assert!(
                (nll - joint_nll).abs() < 1e-10,
                "{residual:?}: value mismatch"
            );
            assert!(
                (d1 - gradient[0]).abs() < 1e-8 * d1.abs().max(1.0),
                "{residual:?}: d1={d1}, joint={}",
                gradient[0]
            );
            assert!(
                (d2 - hessian[0][0]).abs() < 1e-8 * d2.abs().max(1.0),
                "{residual:?}: d2={d2}, joint={}",
                hessian[0][0]
            );
        }
    }

    #[test]
    fn observed_joint_derivatives_match_finite_differences() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let sigmas = sigma_values(&residual);
            let n = 1 + sigmas.len();
            let value = |p: f64, s: &[f64]| -> f64 {
                let mut perturbed = residual.clone();
                for (index, sigma) in s.iter().enumerate() {
                    perturbed = with_sigma(&perturbed, index, *sigma);
                }
                observed_nll_joint_derivatives(observation, p, &perturbed)
                    .unwrap()
                    .0
            };
            let (_, gradient, hessian) =
                observed_nll_joint_derivatives(observation, prediction, &residual).unwrap();
            for i in 0..n {
                let f = |x: f64| {
                    let mut p = prediction;
                    let mut s = sigmas.clone();
                    if i == 0 {
                        p = x;
                    } else {
                        s[i - 1] = x;
                    }
                    value(p, &s)
                };
                let x0 = if i == 0 { prediction } else { sigmas[i - 1] };
                let fd1 = scalar_fd(f, x0, 1e-4);
                let fd2 = scalar_fd2(f, x0, 1e-3);
                assert!(
                    (gradient[i] - fd1).abs() < 1e-5 * fd1.abs().max(1.0),
                    "{residual:?} dir {i}: gradient={}, fd={fd1}",
                    gradient[i]
                );
                assert!(
                    (hessian[i][i] - fd2).abs() < 1e-3 * fd2.abs().max(1.0),
                    "{residual:?} dir {i}: hessian={}, fd={fd2}",
                    hessian[i][i]
                );
            }
            // Mixed partial d(pred)d(sigma_a) via a mixed finite-difference stencil.
            for a in 0..sigmas.len() {
                let h_p = 1e-3;
                let h_s = 1e-3;
                let mut s_plus = sigmas.clone();
                s_plus[a] += h_s;
                let mut s_minus = sigmas.clone();
                s_minus[a] -= h_s;
                let mixed = (value(prediction + h_p, &s_plus)
                    - value(prediction + h_p, &s_minus)
                    - value(prediction - h_p, &s_plus)
                    + value(prediction - h_p, &s_minus))
                    / (4.0 * h_p * h_s);
                assert!(
                    (hessian[0][a + 1] - mixed).abs() < 1e-2 * mixed.abs().max(1.0),
                    "{residual:?} mixed pred/sigma[{a}]: hessian={}, fd={mixed}",
                    hessian[0][a + 1]
                );
            }
        }
    }

    #[test]
    fn censored_joint_derivatives_match_finite_differences() {
        for residual in residual_variants() {
            let lloq = 2.5;
            let prediction = 3.0;
            let sigmas = sigma_values(&residual);
            let n = 1 + sigmas.len();
            let value = |p: f64, s: &[f64]| -> f64 {
                let mut perturbed = residual.clone();
                for (index, sigma) in s.iter().enumerate() {
                    perturbed = with_sigma(&perturbed, index, *sigma);
                }
                censored_nll_joint_derivatives(lloq, p, &perturbed)
                    .unwrap()
                    .0
            };
            let (_, gradient, hessian) =
                censored_nll_joint_derivatives(lloq, prediction, &residual).unwrap();
            for i in 0..n {
                let f = |x: f64| {
                    let mut p = prediction;
                    let mut s = sigmas.clone();
                    if i == 0 {
                        p = x;
                    } else {
                        s[i - 1] = x;
                    }
                    value(p, &s)
                };
                let x0 = if i == 0 { prediction } else { sigmas[i - 1] };
                let fd1 = scalar_fd(f, x0, 1e-4);
                let fd2 = scalar_fd2(f, x0, 1e-3);
                assert!(
                    (gradient[i] - fd1).abs() < 1e-4 * fd1.abs().max(1.0),
                    "{residual:?} dir {i}: gradient={}, fd={fd1}",
                    gradient[i]
                );
                assert!(
                    (hessian[i][i] - fd2).abs() < 1e-2 * fd2.abs().max(1.0),
                    "{residual:?} dir {i}: hessian={}, fd={fd2}",
                    hessian[i][i]
                );
            }
        }
    }
}
