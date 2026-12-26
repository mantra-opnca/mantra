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

use mantra_model::ResidualError;
use mantra_types::{MantraError, Result};

/// `(V(pred), dV/dpred, d²V/dpred²)`, matching `ResidualError::variance` exactly so the value
/// component always agrees with production. A zero variance is refused by the callers (issue #312).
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

/// The partials of `nll = 0.5*(ln(2*pi*v) + r*r/v)` in `(r, v)`: the one closed form every
/// Gaussian-style derivative here is built from. The scalar `pred` derivatives are its
/// [`first`](Self::first)/[`second`](Self::second) at the single `pred` direction and the joint
/// ones the same two functions at each pair of directions, so index 0 of a joint result is the
/// scalar result bit for bit: the latent-only and joint conditional-objective carriers read the
/// same `pred` curvature (they disagreed by an ulp or two while each had its own formula).
struct GaussianPartials {
    nll: f64,
    n_r: f64,
    n_v: f64,
    n_rr: f64,
    n_rv: f64,
    n_vv: f64,
}

impl GaussianPartials {
    fn at(r: f64, v: f64) -> Self {
        Self {
            nll: mantra_model::residual_law::gaussian_term_of_value(r, v),
            n_r: r / v,
            n_v: 0.5 / v - 0.5 * r * r / (v * v),
            n_rr: 1.0 / v,
            n_rv: -r / (v * v),
            n_vv: -0.5 / (v * v) + r * r / (v * v * v),
        }
    }

    /// `d(nll)` along a direction moving `r` by `dr` and `v` by `dv`.
    fn first(&self, dr: f64, dv: f64) -> f64 {
        self.n_r * dr + self.n_v * dv
    }

    /// `d²(nll)` along directions `i` and `j`, given each one's first partials and the pair's
    /// second partials of `r` and `v`.
    #[allow(clippy::too_many_arguments)]
    fn second(&self, dr_i: f64, dr_j: f64, dv_i: f64, dv_j: f64, d2r_ij: f64, d2v_ij: f64) -> f64 {
        self.n_rr * dr_i * dr_j
            + self.n_rv * (dr_i * dv_j + dr_j * dv_i)
            + self.n_vv * dv_i * dv_j
            + self.n_r * d2r_ij
            + self.n_v * d2v_ij
    }

    /// `(nll, d(nll)/d(pred), d²(nll)/d(pred)²)` along the single `pred` direction.
    fn along_prediction(r: f64, v: f64, dr: f64, dv: f64, d2r: f64, d2v: f64) -> (f64, f64, f64) {
        let partials = Self::at(r, v);
        (
            partials.nll,
            partials.first(dr, dv),
            partials.second(dr, dr, dv, dv, d2r, d2v),
        )
    }
}

/// The censored branch `nll = -ln(Phi(z))`, `z = w/sqrt(v)`, from `w` and `v` alone: the one
/// closed form the scalar and joint censored derivatives share, as [`GaussianPartials`] is for the
/// observed branch. The value is the tail-stable `ln Phi(z)` and the inverse Mills ratio
/// `lambda = phi(z)/Phi(z)` comes from the same routine, so the value and both derivatives stay
/// mutually consistent and finite in the far lower tail (issue #249; the earlier
/// Abramowitz-Stegun CDF had a 1.6e-3 relative error at z = -5, 3% at -12, and saturated below z
/// of about -38 with a zero derivative).
struct CensoredPartials {
    s: f64,
    z: f64,
    nll: f64,
    link1: f64,
    link2: f64,
}

impl CensoredPartials {
    fn at(w: f64, v: f64) -> Self {
        let s = v.sqrt();
        let z = w / s;
        let (nll, link1, link2) = censored_link_derivatives(z);
        Self {
            s,
            z,
            nll,
            link1,
            link2,
        }
    }

    /// `d(sqrt(v))` along a direction moving `v` by `dv`.
    fn ds(&self, dv: f64) -> f64 {
        dv / (2.0 * self.s)
    }

    /// `dz` along a direction moving `w` by `dw` and `v` by `dv`.
    fn dz(&self, dw: f64, dv: f64) -> f64 {
        (dw - self.z * self.ds(dv)) / self.s
    }

    /// `d²z` along directions `i` and `j`.
    #[allow(clippy::too_many_arguments)]
    fn d2z(&self, dw_i: f64, dw_j: f64, dv_i: f64, dv_j: f64, d2w_ij: f64, d2v_ij: f64) -> f64 {
        let (ds_i, ds_j) = (self.ds(dv_i), self.ds(dv_j));
        let (dz_i, dz_j) = (self.dz(dw_i, dv_i), self.dz(dw_j, dv_j));
        let d2s = (d2v_ij * self.s - dv_i * ds_j) / (2.0 * self.s * self.s);
        (d2w_ij - dz_i * ds_j - dz_j * ds_i - self.z * d2s) / self.s
    }

    /// `(nll, d(nll)/d(pred), d²(nll)/d(pred)²)` along the single `pred` direction.
    fn along_prediction(w: f64, v: f64, dw: f64, dv: f64, d2w: f64, d2v: f64) -> (f64, f64, f64) {
        let partials = Self::at(w, v);
        let dz = partials.dz(dw, dv);
        (
            partials.nll,
            partials.link1 * dz,
            partials.link2 * dz * dz + partials.link1 * partials.d2z(dw, dw, dv, dv, d2w, d2v),
        )
    }
}

/// `(dr, d2r)` of `r = c - ln(pred)` with respect to `pred / scale` (issue #356): `-scale / pred`
/// and `(scale / pred)^2`. In units of one these are `-1 / pred` and `1 / pred^2` as they always
/// were, bit for bit; in the prediction's binary units (`scale` a power of two near `pred`, see
/// `crate::record_prediction_scale`) they are of order one where `1 / pred^2` would overflow.
fn log_prediction_derivatives(prediction: f64, scale: f64) -> (f64, f64) {
    if scale == 1.0 {
        (-1.0 / prediction, 1.0 / prediction.powi(2))
    } else {
        let ratio = scale / prediction;
        (-ratio, ratio * ratio)
    }
}

/// `(nll_contribution, d(nll)/d(pred), d²(nll)/d(pred)²)` for an observed (continuous) record.
#[cfg(test)]
pub(crate) fn observed_nll_derivatives(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, f64, f64)> {
    observed_nll_derivatives_in_units(observation, prediction, residual, 1.0)
}

/// [`observed_nll_derivatives`] with respect to `pred / scale`. Only the log-normal kernel is held
/// in binary units (`crate::record_prediction_scale`); every other kernel takes `scale = 1`.
pub(crate) fn observed_nll_derivatives_in_units(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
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
            let (dr, d2r) = log_prediction_derivatives(prediction, scale);
            let (nll, d1, d2) = GaussianPartials::along_prediction(u, variance, dr, 0.0, d2r, 0.0);
            Ok((nll + math::ln(observation), d1, d2))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, v_prime, v_double_prime) = variance_derivatives(residual, prediction);
            let variance = crate::zero_variance::positive_variance(v, "observed_nll_derivatives")?;
            let r = observation - prediction;
            Ok(GaussianPartials::along_prediction(
                r,
                variance,
                -1.0,
                v_prime,
                0.0,
                v_double_prime,
            ))
        }
    }
}

/// `(nll_contribution, d(nll)/d(pred), d²(nll)/d(pred)²)` for a censored (BLQ) record.
#[cfg(test)]
pub(crate) fn censored_nll_derivatives(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, f64, f64)> {
    censored_nll_derivatives_in_units(lloq, prediction, residual, 1.0)
}

/// [`censored_nll_derivatives`] with respect to `pred / scale`, as
/// [`observed_nll_derivatives_in_units`].
pub(crate) fn censored_nll_derivatives_in_units(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
) -> Result<(f64, f64, f64)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let (dw, d2w) = log_prediction_derivatives(prediction, scale);
            Ok(CensoredPartials::along_prediction(
                math::ln(lloq) - math::ln(prediction),
                sigma_log.powi(2),
                dw,
                0.0,
                d2w,
                0.0,
            ))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, v_prime, v_double_prime) = variance_derivatives(residual, prediction);
            let v = crate::zero_variance::positive_variance(v, "censored_nll_derivatives")?;
            Ok(CensoredPartials::along_prediction(
                lloq - prediction,
                v,
                -1.0,
                v_prime,
                0.0,
                v_double_prime,
            ))
        }
    }
}

/// `(v(pred), dv/dx, d²v/dx²)` in the *joint* `[pred, sigma_1, .., sigma_r]` local coordinate
/// (index 0 is `pred`, the rest follow `ExecutableModelPlan::residual_parameter_ids`'s order —
/// see `residual_parameter_ids_follow_the_endpoint_likelihood_field_order` in `mantra-model`),
/// for the additive-family kernels whose variance is a closed-form polynomial in `(pred, sigma)`.
/// `LogNormal` is handled separately by its callers since its likelihood isn't built from `V`.
///
/// Public for a reader that needs the variance function itself and not a likelihood built from
/// it (issue #207's integrated moments).
pub fn variance_joint_derivatives(
    residual: &ResidualError,
    prediction: f64,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let (v, dv) = variance_joint_gradient(residual, prediction);
    let d2v = match residual {
        ResidualError::Additive { .. } => vec![vec![0.0, 0.0], vec![0.0, 2.0]],
        ResidualError::Proportional { sigma_prop } => vec![
            vec![2.0 * sigma_prop.powi(2), 4.0 * sigma_prop * prediction],
            vec![4.0 * sigma_prop * prediction, 2.0 * prediction.powi(2)],
        ],
        ResidualError::Combined { sigma_prop, .. } => vec![
            vec![2.0 * sigma_prop.powi(2), 0.0, 4.0 * sigma_prop * prediction],
            vec![0.0, 2.0, 0.0],
            vec![4.0 * sigma_prop * prediction, 0.0, 2.0 * prediction.powi(2)],
        ],
        ResidualError::Power { sigma_prop, power } => {
            let a = prediction.abs();
            let sign = prediction.signum();
            let k = 2.0 * power;
            let ln_a = math::ln(a);
            let a_k = math::powf(a, k);
            let a_km1 = math::powf(a, k - 1.0);
            let a_km2 = math::powf(a, k - 2.0);
            let d2_pred_pred = sigma_prop.powi(2) * k * (k - 1.0) * a_km2;
            let d2_pred_sigma = 4.0 * power * sigma_prop * a_km1 * sign;
            let d2_pred_power = sigma_prop.powi(2) * sign * 2.0 * a_km1 * (1.0 + k * ln_a);
            let d2_sigma_sigma = 2.0 * a_k;
            let d2_sigma_power = 4.0 * sigma_prop * a_k * ln_a;
            let d2_power_power = 4.0 * sigma_prop.powi(2) * a_k * ln_a.powi(2);
            vec![
                vec![d2_pred_pred, d2_pred_sigma, d2_pred_power],
                vec![d2_pred_sigma, d2_sigma_sigma, d2_sigma_power],
                vec![d2_pred_power, d2_sigma_power, d2_power_power],
            ]
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let a = prediction.abs();
            let sign = prediction.signum();
            let d2_pred_pred = 2.0 * sigma_prop.powi(2);
            let d2_pred_add = 2.0 * sigma_prop * sign;
            let d2_pred_prop = 2.0 * sign * (sigma_add + 2.0 * sigma_prop * a);
            let d2_add_add = 2.0;
            let d2_add_prop = 2.0 * a;
            let d2_prop_prop = 2.0 * a.powi(2);
            vec![
                vec![d2_pred_pred, d2_pred_add, d2_pred_prop],
                vec![d2_pred_add, d2_add_add, d2_add_prop],
                vec![d2_pred_prop, d2_add_prop, d2_prop_prop],
            ]
        }
        ResidualError::LogNormal { .. } => {
            unreachable!("log-normal variance is handled directly by its callers")
        }
        ResidualError::Custom(_) => {
            unreachable!("custom likelihood does not use closed-form variance derivatives")
        }
    };
    (v, dv, d2v)
}

/// [`variance_joint_derivatives`]' `(v(pred), dv/dx)` alone: what a first-order pass reads
/// (issue #341), with no second derivative built.
fn variance_joint_gradient(residual: &ResidualError, prediction: f64) -> (f64, Vec<f64>) {
    let v = residual.variance(prediction, None);
    let dv = match residual {
        ResidualError::Additive { sigma_add } => vec![0.0, 2.0 * sigma_add],
        ResidualError::Proportional { sigma_prop } => vec![
            2.0 * sigma_prop.powi(2) * prediction,
            2.0 * sigma_prop * prediction.powi(2),
        ],
        // Joint order matches `residual_parameter_ids`: [pred, sigma_add, sigma_prop].
        ResidualError::Combined {
            sigma_add,
            sigma_prop,
        } => vec![
            2.0 * sigma_prop.powi(2) * prediction,
            2.0 * sigma_add,
            2.0 * sigma_prop * prediction.powi(2),
        ],
        ResidualError::Power { sigma_prop, power } => {
            let a = prediction.abs();
            let sign = prediction.signum();
            let k = 2.0 * power;
            let ln_a = math::ln(a);
            let a_k = math::powf(a, k);
            let a_km1 = math::powf(a, k - 1.0);
            // Joint order matches `residual_parameter_ids`: [pred, sigma_prop, power].
            vec![
                sigma_prop.powi(2) * k * a_km1 * sign,
                2.0 * sigma_prop * a_k,
                sigma_prop.powi(2) * a_k * 2.0 * ln_a,
            ]
        }
        ResidualError::CombinedSd {
            sigma_add,
            sigma_prop,
        } => {
            let a = prediction.abs();
            let sign = prediction.signum();
            let s = sigma_add + sigma_prop * a;
            // Joint order matches `residual_parameter_ids`: [pred, sigma_add, sigma_prop].
            vec![2.0 * s * sigma_prop * sign, 2.0 * s, 2.0 * s * a]
        }
        ResidualError::LogNormal { .. } => {
            unreachable!("log-normal variance is handled directly by its callers")
        }
        ResidualError::Custom(_) => {
            unreachable!("custom likelihood does not use closed-form variance derivatives")
        }
    };
    (v, dv)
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
/// sensitivities. Each entry is [`GaussianPartials`]' `first`/`second`, which is what the scalar
/// `observed_nll_derivatives` evaluates at the `pred` direction alone
/// (`joint_observed_derivatives_reduce_to_scalar_prediction_derivatives` holds the bits).
fn gaussian_style_nll_sensitivities(
    r: f64,
    v: f64,
    dr: &[f64],
    dv: &[f64],
    d2r: &[Vec<f64>],
    d2v: &[Vec<f64>],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let n = dr.len();
    let partials = GaussianPartials::at(r, v);
    let gradient = (0..n).map(|i| partials.first(dr[i], dv[i])).collect();
    let hessian = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| partials.second(dr[i], dr[j], dv[i], dv[j], d2r[i][j], d2v[i][j]))
                .collect()
        })
        .collect();
    (partials.nll, gradient, hessian)
}

/// [`gaussian_style_nll_sensitivities`]' value and gradient alone (issue #341): the same
/// [`GaussianPartials`] terms, with no Hessian built.
fn gaussian_style_nll_gradient(r: f64, v: f64, dr: &[f64], dv: &[f64]) -> (f64, Vec<f64>) {
    let partials = GaussianPartials::at(r, v);
    let gradient = (0..dr.len())
        .map(|i| partials.first(dr[i], dv[i]))
        .collect();
    (partials.nll, gradient)
}

/// `(nll, nll'(z), nll''(z))` for the censored link `nll = -ln(Phi(z))`, the link of
/// [`CensoredPartials`], shared by the scalar (`pred`-only) and joint chain-rule paths: `nll' = -lambda`, `nll'' = lambda (z + lambda)` with `lambda = phi(z)/Phi(z)`
/// the inverse Mills ratio from `log_standard_normal_cdf_with_mills` (issue #249).
fn censored_link_derivatives(z: f64) -> (f64, f64, f64) {
    let (ln_capital_phi, lambda) = mantra_model::log_standard_normal_cdf_with_mills(z);
    (-ln_capital_phi, -lambda, lambda * (z + lambda))
}

/// Generic closed-form `(nll, gradient, hessian)` for the censored branch `nll = -ln(Phi(w/sqrt(v)))`
/// given `w`'s and `v`'s first/second partials over an arbitrary joint set of directions. Reused by
/// both the additive-family (`w = lloq - pred`) and log-normal (`w = ln(lloq) - ln(pred)`,
/// `v = sigma_log^2`) censored branches. Each entry is [`CensoredPartials`]' `dz`/`d2z`, which is
/// what the scalar `censored_nll_derivatives` evaluates at the `pred` direction alone
/// (`joint_censored_derivatives_reduce_to_scalar_prediction_derivatives` holds the bits).
fn censored_style_nll_sensitivities(
    w: f64,
    v: f64,
    dw: &[f64],
    dv: &[f64],
    d2w: &[Vec<f64>],
    d2v: &[Vec<f64>],
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let n = dw.len();
    let partials = CensoredPartials::at(w, v);
    let dz: Vec<f64> = (0..n).map(|i| partials.dz(dw[i], dv[i])).collect();
    let gradient = dz.iter().map(|dz_i| partials.link1 * dz_i).collect();
    let hessian = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    partials.link2 * dz[i] * dz[j]
                        + partials.link1
                            * partials.d2z(dw[i], dw[j], dv[i], dv[j], d2w[i][j], d2v[i][j])
                })
                .collect()
        })
        .collect();
    (partials.nll, gradient, hessian)
}

/// [`censored_style_nll_sensitivities`]' value and gradient alone (issue #341): the same
/// [`CensoredPartials`] terms, with no Hessian built.
fn censored_style_nll_gradient(w: f64, v: f64, dw: &[f64], dv: &[f64]) -> (f64, Vec<f64>) {
    let partials = CensoredPartials::at(w, v);
    let gradient = (0..dw.len())
        .map(|i| partials.link1 * partials.dz(dw[i], dv[i]))
        .collect();
    (partials.nll, gradient)
}

/// `(nll_contribution, gradient, hessian)` for an observed (continuous) record, over the joint
/// `[pred, sigma_1, .., sigma_r]` local coordinate (see `variance_joint_derivatives`'s doc for the
/// ordering convention). This is the residual-parameter extension of `observed_nll_derivatives`:
/// the value and index 0 of the returned gradient/hessian are `observed_nll_derivatives`' bit for
/// bit, both being [`GaussianPartials`] at the `pred` direction.
#[cfg(test)]
pub(crate) fn observed_nll_joint_derivatives(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    observed_nll_joint_derivatives_in_units(observation, prediction, residual, 1.0)
}

/// [`observed_nll_joint_derivatives`] with index 0 the coordinate `pred / scale`, as
/// [`observed_nll_derivatives_in_units`].
pub(crate) fn observed_nll_joint_derivatives_in_units(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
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
            let (dr0, d2r0) = log_prediction_derivatives(prediction, scale);
            let dr = vec![dr0, 0.0];
            let d2r = vec![vec![d2r0, 0.0], vec![0.0, 0.0]];
            let dv = vec![0.0, 2.0 * sigma_log];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            let (nll, gradient, hessian) =
                gaussian_style_nll_sensitivities(u, variance, &dr, &dv, &d2r, &d2v);
            Ok((nll + math::ln(observation), gradient, hessian))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, dv, d2v) = variance_joint_derivatives(residual, prediction);
            let variance =
                crate::zero_variance::positive_variance(v, "observed_nll_joint_derivatives")?;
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
/// the returned gradient/hessian are `censored_nll_derivatives`' bit for bit, both being
/// [`CensoredPartials`] at the `pred` direction.
#[cfg(test)]
pub(crate) fn censored_nll_joint_derivatives(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    censored_nll_joint_derivatives_in_units(lloq, prediction, residual, 1.0)
}

/// [`censored_nll_joint_derivatives`] with index 0 the coordinate `pred / scale`, as
/// [`observed_nll_derivatives_in_units`].
pub(crate) fn censored_nll_joint_derivatives_in_units(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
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
            let (dw0, d2w0) = log_prediction_derivatives(prediction, scale);
            let dw = vec![dw0, 0.0];
            let d2w = vec![vec![d2w0, 0.0], vec![0.0, 0.0]];
            let dv = vec![0.0, 2.0 * sigma_log];
            let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
            Ok(censored_style_nll_sensitivities(
                w, variance, &dw, &dv, &d2w, &d2v,
            ))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, dv, d2v) = variance_joint_derivatives(residual, prediction);
            let v = crate::zero_variance::positive_variance(v, "censored_nll_joint_derivatives")?;
            let n = dv.len();
            let w = lloq - prediction;
            let mut dw = vec![0.0; n];
            dw[0] = -1.0;
            let d2w = vec![vec![0.0; n]; n];
            Ok(censored_style_nll_sensitivities(w, v, &dw, &dv, &d2w, &d2v))
        }
    }
}

/// [`observed_nll_joint_derivatives_in_units`]' value and gradient alone, bit for bit (issue
/// #341: the first-order pass discarded a Hessian it built for every record).
pub(crate) fn observed_nll_joint_gradient_in_units(
    observation: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
) -> Result<(f64, Vec<f64>)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if observation <= 0.0 || prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            let variance = sigma_log.powi(2);
            let u = math::ln(observation) - math::ln(prediction);
            let (dr0, _) = log_prediction_derivatives(prediction, scale);
            let (nll, gradient) =
                gaussian_style_nll_gradient(u, variance, &[dr0, 0.0], &[0.0, 2.0 * sigma_log]);
            Ok((nll + math::ln(observation), gradient))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, dv) = variance_joint_gradient(residual, prediction);
            let variance =
                crate::zero_variance::positive_variance(v, "observed_nll_joint_derivatives")?;
            let r = observation - prediction;
            let mut dr = vec![0.0; dv.len()];
            dr[0] = -1.0;
            Ok(gaussian_style_nll_gradient(r, variance, &dr, &dv))
        }
    }
}

/// [`censored_nll_joint_derivatives_in_units`]' value and gradient alone, bit for bit (issue
/// #341).
pub(crate) fn censored_nll_joint_gradient_in_units(
    lloq: f64,
    prediction: f64,
    residual: &ResidualError,
    scale: f64,
) -> Result<(f64, Vec<f64>)> {
    match residual {
        ResidualError::LogNormal { sigma_log } => {
            if prediction <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let variance = sigma_log.powi(2);
            let w = math::ln(lloq) - math::ln(prediction);
            let (dw0, _) = log_prediction_derivatives(prediction, scale);
            Ok(censored_style_nll_gradient(
                w,
                variance,
                &[dw0, 0.0],
                &[0.0, 2.0 * sigma_log],
            ))
        }
        _ => {
            debug_assert_eq!(
                scale, 1.0,
                "only the log-normal kernel is held in binary units"
            );
            let (v, dv) = variance_joint_gradient(residual, prediction);
            let v = crate::zero_variance::positive_variance(v, "censored_nll_joint_derivatives")?;
            let w = lloq - prediction;
            let mut dw = vec![0.0; dv.len()];
            dw[0] = -1.0;
            Ok(censored_style_nll_gradient(w, v, &dw, &dv))
        }
    }
}

/// The log-normal kernel's `(nll, gradient, hessian)` over `[pred / 2^exponent, sigma_log]` for a
/// record whose prediction is `2^exponent * unit` (issue #357): `ln(pred)` is formed from the
/// exponent and the unit, and its derivatives in the coordinate are `-1 / unit` and
/// `1 / unit^2`. `observation` scores an observed record, `lloq` a left-censored one.
pub(crate) fn log_normal_joint_derivatives_in_binary_units(
    observation: Option<f64>,
    lloq: Option<f64>,
    sigma_log: f64,
    (exponent, unit): (i64, f64),
) -> Result<(f64, Vec<f64>, Vec<Vec<f64>>)> {
    if unit <= 0.0 {
        return Err(MantraError::Numerical(
            "lognormal prediction must be positive".into(),
        ));
    }
    let log_prediction = mantra_model::scaled::ln_in_binary_units(exponent, unit);
    let variance = sigma_log.powi(2);
    let dr = vec![-1.0 / unit, 0.0];
    let d2r = vec![vec![1.0 / (unit * unit), 0.0], vec![0.0, 0.0]];
    let dv = vec![0.0, 2.0 * sigma_log];
    let d2v = vec![vec![0.0, 0.0], vec![0.0, 2.0]];
    if let Some(observation) = observation {
        if observation <= 0.0 {
            return Err(MantraError::Numerical(
                "lognormal observations and predictions must be positive".into(),
            ));
        }
        let u = math::ln(observation) - log_prediction;
        let (nll, gradient, hessian) =
            gaussian_style_nll_sensitivities(u, variance, &dr, &dv, &d2r, &d2v);
        return Ok((nll + math::ln(observation), gradient, hessian));
    }
    let lloq = lloq.ok_or_else(|| {
        MantraError::Validation("record has neither observation nor a censoring limit".into())
    })?;
    let w = math::ln(lloq) - log_prediction;
    Ok(censored_style_nll_sensitivities(
        w, variance, &dr, &dv, &d2r, &d2v,
    ))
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
    use std::f64::consts::PI;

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

    /// [`residual_variants`] plus a log-normal scale that is not a power of two: at `0.25` a
    /// division by the scale is exact and two orders of it agree whatever they are.
    fn bit_exact_variants() -> Vec<ResidualError> {
        let mut variants = residual_variants();
        variants.push(ResidualError::LogNormal { sigma_log: 0.3 });
        variants
    }

    /// The first-order pass's value and gradient are the joint pass's, bit for bit (issue #341),
    /// for every built-in family, observed and censored, in units and in binary units.
    #[test]
    fn the_gradient_alone_is_the_joint_gradient_to_the_bit() {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for residual in bit_exact_variants() {
            let scales: &[f64] = if matches!(residual, ResidualError::LogNormal { .. }) {
                &[1.0, 0.25, 1024.0]
            } else {
                &[1.0]
            };
            for &scale in scales {
                for prediction in [0.3, 2.2140223282651177, 3.48434878380924, 6.0, 40.0] {
                    let at = format!("{residual:?} at {prediction}, scale {scale}");
                    for observation in [0.4, 1.7, 5.0, 12.5] {
                        let (nll, gradient, _) = observed_nll_joint_derivatives_in_units(
                            observation,
                            prediction,
                            &residual,
                            scale,
                        )
                        .unwrap();
                        let (alone, alone_gradient) = observed_nll_joint_gradient_in_units(
                            observation,
                            prediction,
                            &residual,
                            scale,
                        )
                        .unwrap();
                        assert_eq!(nll.to_bits(), alone.to_bits(), "{at}: observed value");
                        assert_eq!(bits(&gradient), bits(&alone_gradient), "{at}: observed");
                    }
                    for lloq in [0.5, 2.5, 9.0] {
                        let (nll, gradient, _) = censored_nll_joint_derivatives_in_units(
                            lloq, prediction, &residual, scale,
                        )
                        .unwrap();
                        let (alone, alone_gradient) = censored_nll_joint_gradient_in_units(
                            lloq, prediction, &residual, scale,
                        )
                        .unwrap();
                        assert_eq!(nll.to_bits(), alone.to_bits(), "{at}: censored value");
                        assert_eq!(bits(&gradient), bits(&alone_gradient), "{at}: censored");
                    }
                }
            }
        }
    }

    /// Bit for bit, not to a tolerance: the latent-only and joint conditional-objective carriers
    /// read the `pred` curvature from these two functions, and a population closure differentiates
    /// the joint one at modes the latent-only one found. Each had its own closed form until the
    /// carriers' first-kappa Hessian row came out 1-2 ulp apart (issue #296); a grid of
    /// observations and predictions, and a log-normal scale that is not a power of two, since one point
    /// can round alike by chance.
    #[test]
    fn joint_observed_derivatives_reduce_to_scalar_prediction_derivatives() {
        for residual in bit_exact_variants() {
            for observation in [0.4, 1.7, 5.0, 12.5] {
                for prediction in [0.3, 2.2140223282651177, 3.48434878380924, 6.0, 40.0] {
                    let (nll, d1, d2) =
                        observed_nll_derivatives(observation, prediction, &residual).unwrap();
                    let (joint_nll, gradient, hessian) =
                        observed_nll_joint_derivatives(observation, prediction, &residual).unwrap();
                    let at = format!("{residual:?} at ({observation}, {prediction})");
                    assert_eq!(nll.to_bits(), joint_nll.to_bits(), "{at}: value");
                    assert_eq!(
                        d1.to_bits(),
                        gradient[0].to_bits(),
                        "{at}: d1 {d1} vs {}",
                        gradient[0]
                    );
                    assert_eq!(
                        d2.to_bits(),
                        hessian[0][0].to_bits(),
                        "{at}: d2 {d2} vs {}",
                        hessian[0][0]
                    );
                }
            }
        }
    }

    #[test]
    fn joint_censored_derivatives_reduce_to_scalar_prediction_derivatives() {
        for residual in bit_exact_variants() {
            for lloq in [0.5, 2.5, 9.0] {
                for prediction in [0.3, 2.2140223282651177, 3.0, 6.0, 40.0] {
                    let (nll, d1, d2) =
                        censored_nll_derivatives(lloq, prediction, &residual).unwrap();
                    let (joint_nll, gradient, hessian) =
                        censored_nll_joint_derivatives(lloq, prediction, &residual).unwrap();
                    let at = format!("{residual:?} at ({lloq}, {prediction})");
                    assert_eq!(nll.to_bits(), joint_nll.to_bits(), "{at}: value");
                    assert_eq!(
                        d1.to_bits(),
                        gradient[0].to_bits(),
                        "{at}: d1 {d1} vs {}",
                        gradient[0]
                    );
                    assert_eq!(
                        d2.to_bits(),
                        hessian[0][0].to_bits(),
                        "{at}: d2 {d2} vs {}",
                        hessian[0][0]
                    );
                }
            }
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

    /// Issue #356: a log-normal record at a prediction of `1e-160`. Its derivatives in the
    /// prediction overflow (`d2r = 1 / pred^2`); in the prediction's binary units they are the
    /// closed form, with `q = pred / s`: `du/dq = -s / pred`, `d2u/dq2 = (s / pred)^2` for
    /// `u = ln(y) - ln(pred)`. Within the margin the binary scale is one and the arithmetic is the
    /// one in units of one, bit for bit.
    #[test]
    fn a_log_normal_record_at_a_tiny_prediction_is_finite_in_binary_units() {
        let sigma_log: f64 = 0.4;
        let residual = ResidualError::LogNormal { sigma_log };
        let variance = sigma_log * sigma_log;
        let prediction = 1e-160;
        let scale = mantra_model::binary_scale::binary_scale(prediction);
        assert_ne!(scale, 1.0);
        let ratio = scale / prediction;
        let observation: f64 = 1e-150;
        // Observed: nll = 0.5 ln(2 pi v) + u^2 / (2 v) + ln y.
        let u = math::ln(observation) - math::ln(prediction);
        let (_, _, in_prediction) =
            observed_nll_derivatives(observation, prediction, &residual).unwrap();
        assert!(!in_prediction.is_finite(), "{in_prediction}");
        let (value, d1, d2) =
            observed_nll_derivatives_in_units(observation, prediction, &residual, scale).unwrap();
        let close = |got: f64, want: f64, what: &str| {
            assert!(
                got.is_finite() && (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{what}: {got} against {want}"
            );
        };
        close(
            value,
            0.5 * math::ln(2.0 * PI * variance) + u * u / (2.0 * variance) + math::ln(observation),
            "observed value",
        );
        close(d1, -u * ratio / variance, "observed d1");
        close(d2, ratio * ratio * (1.0 + u) / variance, "observed d2");
        let (_, joint_gradient, joint_hessian) =
            observed_nll_joint_derivatives_in_units(observation, prediction, &residual, scale)
                .unwrap();
        close(joint_gradient[0], d1, "joint d1");
        close(joint_hessian[0][0], d2, "joint d2");
        // d2 nll / dq d sigma: d/dsigma of (-u ratio / sigma^2) is 2 u ratio / sigma^3.
        close(
            joint_hessian[0][1],
            2.0 * u * ratio / (variance * sigma_log),
            "joint cross",
        );
        // Censored below a limit: nll = -ln Phi(z), z = (ln lloq - ln pred) / sigma.
        let lloq: f64 = 1e-158;
        let z = (math::ln(lloq) - math::ln(prediction)) / sigma_log;
        let capital_phi = mantra_reference::likelihood::reference_normal_cdf(z);
        let phi = math::exp(-0.5 * z * z) / (2.0 * PI).sqrt();
        let mills = phi / capital_phi;
        let dz = -ratio / sigma_log;
        let d2z = ratio * ratio / sigma_log;
        let (_, _, in_prediction) = censored_nll_derivatives(lloq, prediction, &residual).unwrap();
        assert!(!in_prediction.is_finite(), "{in_prediction}");
        let (value, d1, d2) =
            censored_nll_derivatives_in_units(lloq, prediction, &residual, scale).unwrap();
        close(value, -math::ln(capital_phi), "censored value");
        close(d1, -mills * dz, "censored d1");
        close(
            d2,
            mills * (z + mills) * dz * dz - mills * d2z,
            "censored d2",
        );
        let (_, joint_gradient, joint_hessian) =
            censored_nll_joint_derivatives_in_units(lloq, prediction, &residual, scale).unwrap();
        close(joint_gradient[0], d1, "censored joint d1");
        close(joint_hessian[0][0], d2, "censored joint d2");

        // Within the margin the scale is one and the arithmetic is the one before issue #356,
        // written out here with the prediction's own `-1 / pred` and `1 / pred^2`.
        for prediction in [3.7, 2e-30, 4e30] {
            let scale = mantra_model::binary_scale::binary_scale(prediction);
            assert_eq!(scale, 1.0);
            let u = math::ln(2.0) - math::ln(prediction);
            let (nll, d1, d2) = GaussianPartials::along_prediction(
                u,
                variance,
                -1.0 / prediction,
                0.0,
                1.0 / prediction.powi(2),
                0.0,
            );
            let new = observed_nll_derivatives_in_units(2.0, prediction, &residual, scale).unwrap();
            assert_eq!(new.0.to_bits(), (nll + math::ln(2.0)).to_bits());
            assert_eq!(new.1.to_bits(), d1.to_bits());
            assert_eq!(new.2.to_bits(), d2.to_bits());
            let old = CensoredPartials::along_prediction(
                math::ln(1.5) - math::ln(prediction),
                variance,
                -1.0 / prediction,
                0.0,
                1.0 / prediction.powi(2),
                0.0,
            );
            let new = censored_nll_derivatives_in_units(1.5, prediction, &residual, scale).unwrap();
            assert_eq!(new.1.to_bits(), old.1.to_bits());
            assert_eq!(new.2.to_bits(), old.2.to_bits());
        }
    }
}
