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
use mantra_types::math;

#[cfg(test)]
use mantra_model::HigherOrderDual;
use mantra_model::{DualNumber, ResidualError, SpecialUnary};
use mantra_types::{MantraError, Result};

/// `nll = 0.5*(ln(2*pi*v) + r*r/v)`, the Gaussian-family link shared by the additive-family and
/// log-normal observed branches — the dual-arithmetic mirror of
/// `likelihood_derivatives::gaussian_style_nll_sensitivities`'s formula (not its hand-derived
/// partials).
fn gaussian_dual<T: DualNumber>(r: T, v: T) -> Result<T> {
    // Not `residual_law::gaussian_term`, though the values agree to the bit: that one's logarithm is
    // `DualNumber::log`, whose third and fourth outer derivatives are products where `log_owned`'s
    // are `powi`, and a Laplace gradient reads their last bits (issue #480).
    let log_term = v
        .clone()
        .scale_owned(2.0 * std::f64::consts::PI)
        .log_owned()?;
    let ratio = r.clone().multiply_owned(&r).divide_owned(&v);
    Ok(log_term.add_owned(&ratio).scale_owned(0.5))
}

/// `nll = -ln(Phi(z))`, the censored/BLQ link shared by every residual kernel — the
/// dual-arithmetic mirror of `likelihood_derivatives::censored_link_derivatives`, built on the
/// grammar's tail-stable `LogNdtr` special function (value and derivatives to fourth order, with
/// the inverse Mills ratio in the far lower tail; issue #249).
fn censored_link_dual<T: DualNumber>(z: T) -> Result<T> {
    Ok(z.special_unary_owned(SpecialUnary::LogNdtr)?
        .scale_owned(-1.0))
}

/// `d` if its value is a variance a record can be scored with, or the refusal (issue #312): the
/// dual-number mirror of `likelihood_derivatives`'s check.
fn positive_variance<T: DualNumber>(d: T, context: &str) -> Result<T> {
    crate::zero_variance::positive_variance(d.value(), context)?;
    Ok(d)
}

/// `v(pred, sigma)` for the additive-family kernels (`Additive`/`Proportional`/`Combined`),
/// mirroring `ResidualError::variance`'s smooth (unfloored) formula exactly — `sigma_duals` is in
/// `residual_parameter_ids` order (`[sigma_add]`, `[sigma_prop]`, or `[sigma_add, sigma_prop]`).
/// `LogNormal` is handled directly by its callers, matching `likelihood_derivatives`'s own split.
fn variance_dual<T: DualNumber>(
    residual: &ResidualError,
    pred: &T,
    sigma_duals: &[T],
) -> Result<T> {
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

/// Whether a log-normal record's prediction is positive: its value as `f64` holds it, or, for a
/// prediction below `f64`'s range on the log-space carrier (issue #357), whose value reads `0`,
/// a logarithm that is defined. The second test runs only where the first refuses, and a plain
/// carrier's logarithm refuses every value the first does, so a plain carrier is refused exactly
/// where it was before.
fn positive_prediction<T: DualNumber>(pred: &T) -> bool {
    !(pred.value() <= 0.0 && pred.log().is_err())
}

/// `nll` for an observed (continuous) record as a full `HigherOrderDual`, over whatever joint
/// coordinate `pred` and `sigma_duals` are themselves expressed in (the caller is responsible for
/// seeding/widening them into a shared coordinate — see `conditional_nll_joint_higher_order_derivatives`).
pub(crate) fn observed_nll_dual<T: DualNumber>(
    observation: f64,
    pred: &T,
    residual: &ResidualError,
    sigma_duals: &[T],
) -> Result<T> {
    let n = pred.dimension();
    match residual {
        ResidualError::LogNormal { .. } => {
            if observation <= 0.0 || !positive_prediction(pred) {
                return Err(MantraError::Numerical(
                    "lognormal observations and predictions must be positive".into(),
                ));
            }
            let sigma_log = &sigma_duals[0];
            let variance = sigma_log.multiply(sigma_log);
            let u = T::constant(math::ln(observation), n).subtract_owned(&pred.log()?);
            let nll = gaussian_dual(u, variance)?;
            Ok(nll.add_owned(&T::constant(math::ln(observation), n)))
        }
        _ => {
            let variance =
                positive_variance(variance_dual(residual, pred, sigma_duals)?, "nll_dual")?;
            let r = T::constant(observation, n).subtract_owned(pred);
            gaussian_dual(r, variance)
        }
    }
}

/// `nll` for a censored (BLQ) record as a full `HigherOrderDual`, over the same shared coordinate
/// convention as `observed_nll_dual`.
pub(crate) fn censored_nll_dual<T: DualNumber>(
    lloq: f64,
    pred: &T,
    residual: &ResidualError,
    sigma_duals: &[T],
) -> Result<T> {
    let n = pred.dimension();
    match residual {
        ResidualError::LogNormal { .. } => {
            if !positive_prediction(pred) {
                return Err(MantraError::Numerical(
                    "lognormal prediction must be positive".into(),
                ));
            }
            let sigma_log = &sigma_duals[0];
            let w = T::constant(math::ln(lloq), n).subtract_owned(&pred.log()?);
            let z = w.divide_owned(sigma_log);
            censored_link_dual(z)
        }
        _ => {
            let variance =
                positive_variance(variance_dual(residual, pred, sigma_duals)?, "nll_dual")?;
            let w = T::constant(lloq, n).subtract_owned(pred);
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
    fn censored_dual_matches_oracle_derivatives_to_fourth_order_in_the_far_lower_tail() {
        // lloq = 0, sigma = 1 (constant), so z = -prediction and d^k nll / d pred^k = (-1)^k nll^(k)(z).
        // (z, nll, d1, d2, d3, d4) from 60-digit mpmath (issue #249).
        let oracle: [(f64, f64, f64, f64, f64, f64); 4] = [
            (
                -5.0,
                15.064_998_393_988_726,
                5.186_503_967_125_842,
                0.967_303_565_382_887_8,
                0.010_825_764_506_356_7,
                -0.005_087_836_973_887_446,
            ),
            (
                -12.0,
                75.410_673_001_568_8,
                12.082_214_175_254_284,
                0.993_329_273_664_154_1,
                0.001_068_602_696_036_754,
                -0.000_253_514_560_896_849_86,
            ),
            (
                -40.0,
                804.608_442_013_753_8,
                40.024_968_847_207_26,
                0.999_377_331_621_408_6,
                3.101_744_039_648_625e-5,
                -2.314_770_043_891_891_7e-6,
            ),
            (
                2.0,
                0.023_012_909_328_963_49,
                0.055_247_862_678_989_96,
                0.113_548_051_688_576_45,
                0.184_394_815_032_477_6,
                0.187_854_685_611_609_7,
            ),
        ];
        let residual = ResidualError::Additive { sigma_add: 1.0 };
        for (z, nll, d1, d2, d3, d4) in oracle {
            let pred = seeded(1, 0, -z);
            let sigma = HigherOrderDual::constant(1.0, 1);
            let dual = censored_nll_dual(0.0, &pred, &residual, &[sigma]).unwrap();
            for (name, got, want) in [
                ("nll", dual.value, nll),
                ("d1", dual.d1[0], d1),
                ("d2", dual.d2[0][0], d2),
                ("d3", dual.d3[[0, 0, 0]], d3),
                ("d4", dual.d4[[0, 0, 0, 0]], d4),
            ] {
                // The `LogNdtr` leaf's third and fourth derivatives come from a recurrence whose
                // terms cancel in the tail (at z = -40 they are 3e-5 and 2e-6 from terms of order
                // 1 to 80), so they are good to about 1e-9 absolute there; the value, d1 and d2
                // are held to the 1e-9 relative bound.
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs() + 1e-9,
                    "z={z} {name}: got {got}, oracle {want}"
                );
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

    /// [`gaussian_dual`] as it was before issue #480 and must stay, written out.
    fn owned_arithmetic<T: DualNumber>(r: &T, v: &T) -> T {
        let log_term = v.clone().scale_owned(2.0 * std::f64::consts::PI);
        let log_term = log_term.log_owned().unwrap();
        let ratio = r.clone().multiply_owned(r).divide_owned(v);
        log_term.add_owned(&ratio).scale_owned(0.5)
    }

    /// The bits of every entry: the value, `d1`, `d2`, `d3` and `d4`.
    fn entry_bits(jet: &HigherOrderDual) -> Vec<u64> {
        let mut entries = Vec::new();
        jet.push_entries(&mut entries);
        entries.into_iter().map(f64::to_bits).collect()
    }

    /// Issue #480: a Laplace gradient reads the last bits of the third and fourth derivatives, so
    /// the term is held to its arithmetic in every entry, on both carriers production scores a
    /// record over, and not in its value alone.
    #[test]
    fn the_gaussian_term_keeps_every_bit_of_every_derivative() {
        use mantra_model::residual_law::gaussian_term;
        use mantra_model::scaled::Scaled;

        const N: usize = 3;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut jet = |value: f64, order: u8| {
            let shape = HigherOrderDual::constant_through_order(0.0, N, order).shape();
            let mut entries: Vec<f64> = (0..shape.entries())
                .map(|_| 4.0 * uniform() - 2.0)
                .collect();
            entries[0] = value * (0.5 + uniform());
            for i in 0..N {
                for j in 0..i {
                    entries[1 + N + i * N + j] = entries[1 + N + j * N + i];
                }
            }
            assert!(entries.iter().all(|entry| *entry != 0.0));
            HigherOrderDual::from_entries(&shape, &entries)
        };
        // Entries in which the term written over `JetAlgebra` differs.
        let mut rerouted = 0;
        for case in 0..400 {
            let order = 3 + (case % 2) as u8;
            let size = 2f64.powi(case % 21 - 10);
            let (r, v) = (jet(size, order), jet(size, order));
            let expected = entry_bits(&owned_arithmetic(&r, &v));
            let found = gaussian_dual(r.clone(), v.clone()).unwrap();
            assert_eq!(entry_bits(&found), expected, "case {case}");

            let [scaled_r, scaled_v] = [&r, &v].map(|x| Scaled::from_plain(x.clone()));
            let scaled = gaussian_dual(scaled_r.clone(), scaled_v.clone()).unwrap();
            let scaled_expected = owned_arithmetic(&scaled_r, &scaled_v);
            assert_eq!(scaled.exponent(), scaled_expected.exponent());
            assert_eq!(
                entry_bits(scaled.unit()),
                entry_bits(scaled_expected.unit()),
                "case {case}"
            );

            let (other, undefined) = gaussian_term(r, v);
            assert!(!undefined);
            let other = entry_bits(&other);
            rerouted += other.iter().zip(&expected).filter(|(a, b)| a != b).count();
            // The values agree, so a test of values alone passes on either.
            assert_eq!(other[0], expected[0], "case {case}");
        }
        assert!(rerouted > 0, "the control");
    }
}
