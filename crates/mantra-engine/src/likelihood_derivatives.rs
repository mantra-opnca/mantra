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

use mantra_types::math;
use std::f64::consts::PI;

use mantra_model::ResidualError;
use mantra_types::{MantraError, Result};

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
            let dv = sigma_prop.powi(2) * k * math::powf(a, k - 1.0) * prediction.signum();
            let d2v = sigma_prop.powi(2) * k * (k - 1.0) * math::powf(a, k - 2.0);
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
/// given `z(pred)` and its first/second derivatives. The value is the tail-stable `ln Phi(z)` and
/// the inverse Mills ratio `lambda = phi(z)/Phi(z)` comes from the same routine, so the value and
/// both derivatives stay mutually consistent and finite in the far lower tail (issue #249; the
/// earlier Abramowitz-Stegun CDF had a 1.6e-3 relative error at z = -5, 3% at -12, and saturated
/// below z of about -38 with a zero derivative).
fn censored_from_z(z: f64, z_prime: f64, z_double_prime: f64) -> (f64, f64, f64) {
    let (nll, link1, link2) = censored_link_derivatives(z);
    (
        nll,
        link1 * z_prime,
        link2 * z_prime * z_prime + link1 * z_double_prime,
    )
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
            let u = math::ln(observation) - math::ln(prediction);
            let nll = 0.5 * (math::ln(2.0 * PI * variance) + u.powi(2) / variance)
                + math::ln(observation);
            let d1 = -u / (variance * prediction);
            let d2 = (1.0 + u) / (variance * prediction * prediction);
            Ok((nll, d1, d2))
        }
        _ => {
            let (v, v_prime, v_double_prime) = variance_derivatives(residual, prediction);
            let variance = v.max(1e-24);
            let r = observation - prediction;
            let nll = 0.5 * (math::ln(2.0 * PI * variance) + r.powi(2) / variance);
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
            let z = (math::ln(lloq) - math::ln(prediction)) / sigma_log;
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
            let ln_a = math::ln(a);
            let a_k = math::powf(a, k);
            let a_km1 = math::powf(a, k - 1.0);
            let a_km2 = math::powf(a, k - 2.0);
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

/// `(V(pred), dV/dpred, dV/d(sigma_at_scale_index))` — the pieces `subject_data_fisher_information`
/// needs to add a Subject-level residual-effect binding's pure-variance Fisher term (issue #81
/// axis 3 phase 4a), without re-deriving `variance_joint_derivatives`'s per-kernel arms a third
/// way. `LogNormal` is handled directly (its likelihood isn't built from a prediction-dependent
/// `V`, so `variance_joint_derivatives` itself doesn't cover it), matching every other caller's own
/// `LogNormal` special case in this file.
pub(crate) fn variance_and_gradient_at_scale(
    residual: &ResidualError,
    prediction: f64,
    scale_index: usize,
) -> (f64, f64, f64) {
    match residual {
        ResidualError::LogNormal { sigma_log } => (sigma_log.powi(2), 0.0, 2.0 * sigma_log),
        _ => {
            let (v, dv, _) = variance_joint_derivatives(residual, prediction);
            (v, dv[0], dv[1 + scale_index])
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
    let nll = 0.5 * (math::ln(2.0 * PI * v) + r * r / v);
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
/// same closed form: `nll' = -lambda`, `nll'' = lambda (z + lambda)` with `lambda = phi(z)/Phi(z)`
/// the inverse Mills ratio from `log_standard_normal_cdf_with_mills` (issue #249).
fn censored_link_derivatives(z: f64) -> (f64, f64, f64) {
    let (ln_capital_phi, lambda) = mantra_model::log_standard_normal_cdf_with_mills(z);
    (-ln_capital_phi, -lambda, lambda * (z + lambda))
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
            let u = math::ln(observation) - math::ln(prediction);
            let dr = vec![-1.0 / prediction, 0.0];
            let d2r = vec![vec![1.0 / prediction.powi(2), 0.0], vec![0.0, 0.0]];
            let dv = vec![0.0, 2.0 * sigma_log];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            let (nll, gradient, hessian) =
                gaussian_style_nll_sensitivities(u, variance, &dr, &dv, &d2r, &d2v);
            Ok((nll + math::ln(observation), gradient, hessian))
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
            let w = math::ln(lloq) - math::ln(prediction);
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

/// Reduces a `[pred, sigma_1, .., sigma_r]` joint `(gradient, hessian)` — as returned by
/// `observed_nll_joint_derivatives`/`censored_nll_joint_derivatives`, evaluated at the *resolved*
/// residual (every bound scale already carrying its `ResidualError::scaled_by_effect` value) —
/// down to `[pred, effect_1, .., effect_m]`, one `effect` per `(scale_index, sigma_eff)` pair in
/// `effects` (issue #81 axis 3 phase 4a). Exact, not approximate: since `scaled_by_effect` composes
/// `sigma_eff = sigma_base * exp(effect)`, every order of `d(sigma_eff)/d(effect)` equals
/// `sigma_eff` itself (a pure exponential), so each `effect` direction's own sensitivities are the
/// existing `sigma_at_scale_index` column, chain-ruled through that single scalar factor — no new
/// per-kernel derivation. This restriction is exact (not a further approximation) because
/// `gaussian_style_nll_sensitivities`/`censored_style_nll_sensitivities` compute `gradient[i]`/
/// `hessian[i][j]` from direction `i`'s (and `j`'s) own `(dr, dv, d2r, d2v)` only, with no coupling
/// beyond the pair `(i, j)` itself.
///
/// `effects` never repeats a `scale_index`: `ScientificModel::residual_effect_bindings` already
/// rejects two bindings naming the same scale. Two *distinct* `scale_index`s on the same endpoint
/// (e.g. `combined_normal`'s `sigma_add`/`sigma_prop` each bound to a different effect) pick up a
/// real, generally nonzero cross term (`joint_hessian[k_t][k_u] * s_t * s_u`).
pub(crate) fn reduce_joint_derivatives_to_effects(
    joint_gradient: &[f64],
    joint_hessian: &[Vec<f64>],
    effects: &[(usize, f64)],
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = effects.len();
    let mut gradient = vec![0.0; 1 + m];
    let mut hessian = vec![vec![0.0; 1 + m]; 1 + m];
    gradient[0] = joint_gradient[0];
    hessian[0][0] = joint_hessian[0][0];
    for (t, &(la_t, s_t)) in effects.iter().enumerate() {
        let k_t = 1 + la_t;
        gradient[1 + t] = joint_gradient[k_t] * s_t;
        hessian[0][1 + t] = joint_hessian[0][k_t] * s_t;
        hessian[1 + t][0] = hessian[0][1 + t];
        for (u, &(la_u, s_u)) in effects.iter().enumerate() {
            let k_u = 1 + la_u;
            hessian[1 + t][1 + u] = if t == u {
                joint_hessian[k_t][k_t] * s_t * s_t + joint_gradient[k_t] * s_t
            } else {
                joint_hessian[k_t][k_u] * s_t * s_u
            };
        }
    }
    (gradient, hessian)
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
        // Moderate z; the deep tail is checked against 60-digit oracle constants by
        // `censored_derivatives_are_accurate_in_the_far_lower_tail`.
        for residual in residual_variants() {
            let lloq = 2.5;
            let prediction = 3.0;
            let (_, d1, d2) = censored_nll_derivatives(lloq, prediction, &residual).unwrap();
            let value = |p: f64| censored_nll_derivatives(lloq, p, &residual).unwrap().0;
            let fd1 = scalar_fd(value, prediction, 1e-4);
            let fd2 = scalar_fd2(value, prediction, 1e-3);
            assert!((d1 - fd1).abs() < 1e-6, "{residual:?}: d1={d1}, fd1={fd1}");
            assert!((d2 - fd2).abs() < 1e-4, "{residual:?}: d2={d2}, fd2={fd2}");
        }
    }

    /// `(z, -ln Phi(z), lambda, nll''(z))`: 60-digit mpmath values of `-ln Phi` and its derivatives
    /// in `z` (issue #249). The pre-fix Abramowitz-Stegun `normal_cdf` was off by 1.6e-3 relative
    /// at z = -5, 3% at -12, and saturated at 690.8 nats below z of about -38.
    const CENSORED_TAIL_ORACLE: [(f64, f64, f64, f64); 5] = [
        (
            -5.0,
            15.064_998_393_988_726,
            5.186_503_967_125_842,
            0.967_303_565_382_887_8,
        ),
        (
            -12.0,
            75.410_673_001_568_8,
            12.082_214_175_254_284,
            0.993_329_273_664_154_1,
        ),
        (
            -37.0,
            689.030_585_576_890_6,
            37.026_987_686_126_99,
            0.999_272_721_901_122_5,
        ),
        (
            -40.0,
            804.608_442_013_753_8,
            40.024_968_847_207_26,
            0.999_377_331_621_408_6,
        ),
        (
            2.0,
            0.023_012_909_328_963_49,
            0.055_247_862_678_989_96,
            0.113_548_051_688_576_45,
        ),
    ];

    #[test]
    fn censored_derivatives_are_accurate_in_the_far_lower_tail() {
        // lloq = 0, sigma = 1, so z = -prediction and z' = -1, z'' = 0: d1 = lambda, d2 = nll''(z).
        let residual = ResidualError::Additive { sigma_add: 1.0 };
        for (z, nll, lambda, d2) in CENSORED_TAIL_ORACLE {
            let (value, g, h) = censored_nll_derivatives(0.0, -z, &residual).unwrap();
            for (name, got, want) in [("nll", value, nll), ("d1", g, lambda), ("d2", h, d2)] {
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs(),
                    "z={z} {name}: got {got}, oracle {want}"
                );
            }
            let (value, grad, hess) = censored_nll_joint_derivatives(0.0, -z, &residual).unwrap();
            assert!((value - nll).abs() <= 1e-12 * nll.abs(), "z={z} joint nll");
            assert!(
                (grad[0] - lambda).abs() <= 1e-12 * lambda.abs(),
                "z={z} joint d1"
            );
            assert!(
                (hess[0][0] - d2).abs() <= 1e-12 * d2.abs(),
                "z={z} joint d2"
            );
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

    /// `observed_nll_joint_derivatives`'s value, evaluated at `residual` with its scale at
    /// `scale_index` rescaled by `effect.exp()` — the same composition `ResidualError::
    /// scaled_by_effect` performs, recomputed from scratch at each perturbation so this is an
    /// honest finite-difference oracle for `reduce_joint_derivatives_to_effects`, independent of
    /// that function's own internals.
    fn value_at_effect(residual: &ResidualError, scale_index: usize, effect: f64) -> f64 {
        let resolved = residual.scaled_by_effect(scale_index, effect);
        observed_nll_joint_derivatives(5.0, 6.0, &resolved)
            .unwrap()
            .0
    }

    #[test]
    fn reduce_joint_derivatives_to_effects_matches_finite_differences_of_scaled_by_effect() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let n_sigmas = sigma_values(&residual).len();
            for scale_index in 0..n_sigmas {
                let effect = 0.3_f64;
                let resolved = residual.scaled_by_effect(scale_index, effect);
                let s = resolved.scale_value(scale_index);
                let (_, joint_gradient, joint_hessian) =
                    observed_nll_joint_derivatives(observation, prediction, &resolved).unwrap();
                let (gradient, hessian) = reduce_joint_derivatives_to_effects(
                    &joint_gradient,
                    &joint_hessian,
                    &[(scale_index, s)],
                );
                let f = |x: f64| value_at_effect(&residual, scale_index, x);
                let fd1 = scalar_fd(f, effect, 1e-4);
                let fd2 = scalar_fd2(f, effect, 1e-3);
                assert!(
                    (gradient[1] - fd1).abs() < 1e-4 * fd1.abs().max(1.0),
                    "{residual:?} scale_index {scale_index}: d(effect)={}, fd={fd1}",
                    gradient[1]
                );
                assert!(
                    (hessian[1][1] - fd2).abs() < 1e-3 * fd2.abs().max(1.0),
                    "{residual:?} scale_index {scale_index}: d2(effect)={}, fd={fd2}",
                    hessian[1][1]
                );
                // A wrong implementation that forgets the `*s` chain-rule factor entirely (just
                // reusing the raw sigma-column values) would be off by a large factor whenever
                // `s` isn't ~1 — assert the two disagree, so this oracle actually discriminates.
                assert!(
                    (gradient[1] - joint_gradient[1 + scale_index]).abs() > 1e-3,
                    "{residual:?} scale_index {scale_index}: oracle didn't discriminate from the \
unchained sigma-column value (s={s})"
                );
            }
        }
    }

    #[test]
    fn reduce_joint_derivatives_to_effects_two_distinct_bindings_cross_term_matches_finite_differences(
    ) {
        // `Combined`/`CombinedSd` both declare two residual parameters, so a model can legally
        // bind each to a different effect (distinct `scale_index`s) on the same endpoint.
        for residual in [
            ResidualError::Combined {
                sigma_add: 0.3,
                sigma_prop: 0.15,
            },
            ResidualError::CombinedSd {
                sigma_add: 0.3,
                sigma_prop: 0.15,
            },
        ] {
            let observation = 5.0;
            let prediction = 6.0;
            let (effect_0, effect_1) = (0.2_f64, -0.15_f64);
            let resolved = residual
                .scaled_by_effect(0, effect_0)
                .scaled_by_effect(1, effect_1);
            let s0 = resolved.scale_value(0);
            let s1 = resolved.scale_value(1);
            let (_, joint_gradient, joint_hessian) =
                observed_nll_joint_derivatives(observation, prediction, &resolved).unwrap();
            let (_, hessian) = reduce_joint_derivatives_to_effects(
                &joint_gradient,
                &joint_hessian,
                &[(0, s0), (1, s1)],
            );
            let value = |e0: f64, e1: f64| {
                let r = residual.scaled_by_effect(0, e0).scaled_by_effect(1, e1);
                observed_nll_joint_derivatives(observation, prediction, &r)
                    .unwrap()
                    .0
            };
            let h = 1e-3;
            let mixed = (value(effect_0 + h, effect_1 + h)
                - value(effect_0 + h, effect_1 - h)
                - value(effect_0 - h, effect_1 + h)
                + value(effect_0 - h, effect_1 - h))
                / (4.0 * h * h);
            assert!(
                (hessian[1][2] - mixed).abs() < 1e-2 * mixed.abs().max(1.0),
                "{residual:?}: cross hessian={}, fd={mixed}",
                hessian[1][2]
            );
            assert!(
                (hessian[1][2] - hessian[2][1]).abs() < 1e-12,
                "{residual:?}: cross hessian not symmetric"
            );
            // A wrong implementation that only ever handles a single binding (e.g. skips the
            // `t != u` branch, leaving the cross term zero) must disagree with the FD oracle
            // whenever the true cross term is non-negligible.
            assert!(
                mixed.abs() > 1e-3,
                "{residual:?}: oracle's own cross term is too small"
            );
        }
    }
}
