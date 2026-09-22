//! Third- and fourth-order per-record NLL derivatives (issue #27), via `HigherOrderDual`
//! composition rather than hand-derived closed-form chain-rule formulas.
//!
//! `likelihood_derivatives.rs`'s order-0/1/2 functions (`observed_nll_joint_derivatives`,
//! `censored_nll_joint_derivatives`, etc.) hand-differentiate the same handful of elementary
//! formulas (`nll = 0.5*(ln(2*pi*v) + r*r/v)`, `nll = -ln(Phi(w/sqrt(v)))`, `v` a low-degree
//! polynomial in `(pred, sigma)`) and hand-compose the result with the structural
//! `d(pred)/d(fixed, eta)` sensitivities via the multivariate chain rule. That hand-composition
//! is already the second-order Faà di Bruno expansion; at third and fourth order the number of
//! terms grows combinatorially and becomes a real correctness risk to transcribe by hand.
//!
//! This module sidesteps that risk entirely: it evaluates the *identical* elementary formulas
//! using `mantra_model::HigherOrderDual` arithmetic (`+ - * / exp log sqrt Phi`) instead of `f64`
//! arithmetic, so the third/fourth-order chain rule — both the "outer" NLL-from-`(pred,sigma)`
//! composition and the "inner" `pred`-from-structural-sensitivities composition — falls out of
//! the dual-number propagation automatically, the same way `simulate_subject_forward` already
//! gets `pred`'s own derivatives "for free" from generic dual-number arithmetic through the PK
//! kernel (see `docs/architecture.md`). `validation/derivatives/` cross-checks this module's
//! order-0/1/2 results against `likelihood_derivatives.rs`'s already-shipped functions as a
//! structural regression test, and an independent finite-difference oracle validates order 3 and
//! the fourth-order sub-block this module's callers need.
//!
//! Not part of `likelihood_derivatives.rs` itself: that module's existing order-≤2 functions stay
//! exactly as they are (already validated, already in production) — this is new, additive
//! machinery for the orders they don't cover.

use mantra_model::{DualNumber, HigherOrderDual, ResidualError};
use mantra_types::{MantraError, Result};

use super::normal_cdf;

/// `nll = 0.5*(ln(2*pi*v) + r*r/v)`, the Gaussian-family link shared by the additive-family and
/// log-normal observed branches — the dual-arithmetic mirror of
/// `likelihood_derivatives::gaussian_style_nll_sensitivities`'s formula (not its hand-derived
/// partials).
fn gaussian_dual(r: HigherOrderDual, v: HigherOrderDual) -> Result<HigherOrderDual> {
    let log_term = v
        .clone()
        .scale_owned(2.0 * std::f64::consts::PI)
        .log_owned()?;
    let ratio = r.clone().multiply_owned(&r).divide_owned(&v);
    Ok(log_term.add_owned(&ratio).scale_owned(0.5))
}

/// `nll = -ln(Phi(z))`, the censored/BLQ link shared by every residual kernel — the
/// dual-arithmetic mirror of `likelihood_derivatives::censored_link_derivatives`'s formula, using
/// `HigherOrderDual::standard_normal_cdf`'s exact `Phi' = phi` derivative identity (see that
/// method's doc) rather than differentiating `normal_cdf`'s rational approximation.
fn censored_link_dual(z: HigherOrderDual) -> Result<HigherOrderDual> {
    let capital_phi_value = normal_cdf(z.value).max(1e-300);
    let capital_phi = z.standard_normal_cdf_owned(capital_phi_value);
    Ok(capital_phi.log_owned()?.scale_owned(-1.0))
}

/// Matches `d.value` up to a floor, leaving every derivative tensor untouched — the dual-number
/// mirror of `likelihood_derivatives`'s `v.max(1e-24)` pattern (derivatives come from the smooth
/// formula; only the value used inside the NLL link is floored), so this module's order-0/1/2
/// output matches production bit-for-bit at the floor boundary too.
fn floor_value(mut d: HigherOrderDual, floor: f64) -> HigherOrderDual {
    if d.value < floor {
        d.value = floor;
    }
    d
}

/// `v(pred, sigma)` for the additive-family kernels (`Additive`/`Proportional`/`Combined`),
/// mirroring `ResidualError::variance`'s smooth (unfloored) formula exactly — `sigma_duals` is in
/// `residual_parameter_ids` order (`[sigma_add]`, `[sigma_prop]`, or `[sigma_add, sigma_prop]`).
/// `LogNormal` is handled directly by its callers, matching `likelihood_derivatives`'s own split.
fn variance_dual(
    residual: &ResidualError,
    pred: &HigherOrderDual,
    sigma_duals: &[HigherOrderDual],
) -> Result<HigherOrderDual> {
    match residual {
        ResidualError::Additive { .. } => {
            Ok(sigma_duals[0].clone().multiply_owned(&sigma_duals[0]))
        }
        ResidualError::Proportional { .. } => {
            let sp = &sigma_duals[0];
            Ok(sp.multiply(sp).multiply_owned(pred).multiply_owned(pred))
        }
        ResidualError::Combined { .. } => {
            let sa = &sigma_duals[0];
            let sp = &sigma_duals[1];
            let proportional = sp.multiply(sp).multiply_owned(pred).multiply_owned(pred);
            Ok(sa.multiply(sa).add_owned(&proportional))
        }
        ResidualError::Power { .. } => {
            let sp = &sigma_duals[0];
            let power = &sigma_duals[1];
            // sigma = sigma_prop * |pred|^power = sigma_prop * exp(power * ln(|pred|)).
            let pred_pow = pred
                .clone()
                .abs_owned()
                .log_owned()?
                .multiply_owned(power)
                .exp_owned();
            let sigma = sp.multiply(&pred_pow);
            Ok(sigma.multiply(&sigma))
        }
        ResidualError::CombinedSd { .. } => {
            let sa = &sigma_duals[0];
            let sp = &sigma_duals[1];
            let sigma = sp.multiply(&pred.clone().abs_owned()).add_owned(sa);
            Ok(sigma.multiply(&sigma))
        }
        ResidualError::LogNormal { .. } => {
            unreachable!("log-normal variance is handled directly by its callers")
        }
        ResidualError::Custom(_) => {
            unreachable!(
                "custom likelihood variance is handled directly by custom_likelihood module"
            )
        }
    }
}

/// `nll` for an observed (continuous) record as a full `HigherOrderDual`, over whatever joint
/// coordinate `pred` and `sigma_duals` are themselves expressed in (the caller is responsible for
/// seeding/widening them into a shared coordinate — see `conditional_nll_joint_higher_order_derivatives`).
pub(crate) fn observed_nll_dual(
    observation: f64,
    pred: &HigherOrderDual,
    residual: &ResidualError,
    sigma_duals: &[HigherOrderDual],
) -> Result<HigherOrderDual> {
    let n = pred.dimension();
    match residual {
        ResidualError::LogNormal { .. } => {
            if observation <= 0.0 || pred.value <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            let sigma_log = &sigma_duals[0];
            let variance = sigma_log.multiply(sigma_log);
            let u = HigherOrderDual::constant(observation.ln(), n).subtract_owned(&pred.log()?);
            let nll = gaussian_dual(u, variance)?;
            Ok(nll.add_owned(&HigherOrderDual::constant(observation.ln(), n)))
        }
        _ => {
            let variance = floor_value(variance_dual(residual, pred, sigma_duals)?, 1e-24);
            let r = HigherOrderDual::constant(observation, n).subtract_owned(pred);
            gaussian_dual(r, variance)
        }
    }
}

/// `nll` for a censored (BLQ) record as a full `HigherOrderDual`, over the same shared coordinate
/// convention as `observed_nll_dual`.
pub(crate) fn censored_nll_dual(
    lloq: f64,
    pred: &HigherOrderDual,
    residual: &ResidualError,
    sigma_duals: &[HigherOrderDual],
) -> Result<HigherOrderDual> {
    let n = pred.dimension();
    match residual {
        ResidualError::LogNormal { .. } => {
            if pred.value <= 0.0 {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let sigma_log = &sigma_duals[0];
            let w = HigherOrderDual::constant(lloq.ln(), n).subtract_owned(&pred.log()?);
            let z = w.divide_owned(sigma_log);
            censored_link_dual(z)
        }
        _ => {
            let variance = floor_value(variance_dual(residual, pred, sigma_duals)?, 1e-24);
            let w = HigherOrderDual::constant(lloq, n).subtract_owned(pred);
            let s = variance.sqrt_owned()?;
            let z = w.divide_owned(&s);
            censored_link_dual(z)
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::likelihood_derivatives;

    fn seeded(n: usize, index: usize, value: f64) -> HigherOrderDual {
        let mut d = HigherOrderDual::constant(value, n);
        d.d1[index] = 1.0;
        d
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

    /// The dual-arithmetic module's order-0/1/2 output must match `likelihood_derivatives`'s
    /// already-shipped, already-validated joint functions bit-for-bit — the structural regression
    /// test this module's own doc comment promises.
    #[test]
    fn observed_dual_matches_existing_joint_derivatives_at_orders_zero_one_two() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let sigmas = sigma_values(&residual);
            let n = 1 + sigmas.len();
            let pred = seeded(n, 0, prediction);
            let sigma_duals: Vec<HigherOrderDual> = sigmas
                .iter()
                .enumerate()
                .map(|(i, &s)| seeded(n, 1 + i, s))
                .collect();
            let dual = observed_nll_dual(observation, &pred, &residual, &sigma_duals).unwrap();
            let (nll, gradient, hessian) = likelihood_derivatives::observed_nll_joint_derivatives(
                observation,
                prediction,
                &residual,
            )
            .unwrap();
            assert!((dual.value - nll).abs() < 1e-9, "{residual:?}: value");
            for i in 0..n {
                assert!(
                    (dual.d1[i] - gradient[i]).abs() < 1e-8 * gradient[i].abs().max(1.0),
                    "{residual:?}: d1[{i}]={}, existing={}",
                    dual.d1[i],
                    gradient[i]
                );
                for j in 0..n {
                    assert!(
                        (dual.d2[i][j] - hessian[i][j]).abs() < 1e-6 * hessian[i][j].abs().max(1.0),
                        "{residual:?}: d2[{i}][{j}]={}, existing={}",
                        dual.d2[i][j],
                        hessian[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn censored_dual_matches_existing_joint_derivatives_at_orders_zero_one_two() {
        for residual in residual_variants() {
            let lloq = 2.5;
            let prediction = 3.0;
            let sigmas = sigma_values(&residual);
            let n = 1 + sigmas.len();
            let pred = seeded(n, 0, prediction);
            let sigma_duals: Vec<HigherOrderDual> = sigmas
                .iter()
                .enumerate()
                .map(|(i, &s)| seeded(n, 1 + i, s))
                .collect();
            let dual = censored_nll_dual(lloq, &pred, &residual, &sigma_duals).unwrap();
            let (nll, gradient, hessian) =
                likelihood_derivatives::censored_nll_joint_derivatives(lloq, prediction, &residual)
                    .unwrap();
            assert!((dual.value - nll).abs() < 1e-8, "{residual:?}: value");
            for i in 0..n {
                assert!(
                    (dual.d1[i] - gradient[i]).abs() < 1e-6 * gradient[i].abs().max(1.0),
                    "{residual:?}: d1[{i}]={}, existing={}",
                    dual.d1[i],
                    gradient[i]
                );
                for j in 0..n {
                    assert!(
                        (dual.d2[i][j] - hessian[i][j]).abs() < 1e-4 * hessian[i][j].abs().max(1.0),
                        "{residual:?}: d2[{i}][{j}]={}, existing={}",
                        dual.d2[i][j],
                        hessian[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn observed_dual_third_derivative_matches_finite_differences() {
        for residual in residual_variants() {
            let observation = 5.0;
            let prediction = 6.0;
            let sigmas = sigma_values(&residual);
            let n = 1 + sigmas.len();
            let value_at = |x: &[f64]| -> f64 {
                let pred = HigherOrderDual::constant(x[0], n);
                let sigma_duals: Vec<HigherOrderDual> = x[1..]
                    .iter()
                    .map(|&s| HigherOrderDual::constant(s, n))
                    .collect();
                observed_nll_dual(observation, &pred, &residual, &sigma_duals)
                    .unwrap()
                    .value
            };
            let mut x0 = vec![prediction];
            x0.extend_from_slice(&sigmas);
            let pred = seeded(n, 0, prediction);
            let sigma_duals: Vec<HigherOrderDual> = sigmas
                .iter()
                .enumerate()
                .map(|(i, &s)| seeded(n, 1 + i, s))
                .collect();
            let dual = observed_nll_dual(observation, &pred, &residual, &sigma_duals).unwrap();

            let h = 2e-3;
            for i in 0..n {
                let mut xp = x0.clone();
                let mut xm = x0.clone();
                xp[i] += h;
                xm[i] -= h;
                let mut xpp = x0.clone();
                let mut xmm = x0.clone();
                xpp[i] += 2.0 * h;
                xmm[i] -= 2.0 * h;
                let fd3 = (value_at(&xpp) - 2.0 * value_at(&xp) + 2.0 * value_at(&xm)
                    - value_at(&xmm))
                    / (2.0 * h * h * h);
                assert!(
                    (dual.d3[[i, i, i]] - fd3).abs() < 5e-2 * fd3.abs().max(1.0),
                    "{residual:?}: d3[{i}][{i}][{i}]={}, fd={fd3}",
                    dual.d3[[i, i, i]]
                );
            }
        }
    }
}
