//! The power of two a jet is held in where a function's derivatives grow like powers of `1/x`
//! (issue #356).
//!
//! The logarithm's `k`-th derivative is `(-1)^(k-1) (k-1)! / x^k`. Formed at the jet's value and
//! then multiplied by the jet's own derivatives, the factor `1/x^k` overflows (or `x^k`
//! underflows to zero) while the product it enters is of order one: at a rate `lambda = 1e-160`
//! whose derivatives are of order `lambda`, `d^2 ln(lambda) = h / lambda - g g / lambda^2` is of
//! order one, and `lambda^2` is not a normal number. A Poisson record's second-order pass failed
//! there while its value `lambda - y ln lambda` was finite.
//!
//! The remedy is a change of unit, never of value: the jet is divided by `s = 2^e`, a power of two
//! near its value, the function's derivatives are formed at `x / s`, which lies in `[1, 2)`, and
//! composed with the divided derivatives. `ln(x / s) = ln(x) - ln(s)` has every derivative of
//! `ln(x)`, so the result's derivatives are the logarithm's; its value is `ln(x)` itself. Dividing
//! by a power of two is exact for a normal number, and every rounding commutes with it, so the
//! result is the same number, bit for bit, wherever the unscaled arithmetic stays among the
//! normal numbers; where it does not, the scaled arithmetic is the one with digits left.
//!
//! [`binary_scale`] is one wherever the jet's value is within `2^128` of one in either direction:
//! there every quantity the order-4 arithmetic forms is a normal number, and the arithmetic is
//! the one that ran before, untouched. A caller that takes a record's derivatives in its prediction
//! seeds the prediction with the same scale, so a derivative in the prediction that would itself
//! overflow (`y / lambda^2`) is held as one in `prediction / s` and composed with the prediction's
//! sensitivities divided by `s`; the built-in log-normal residual's hand-written derivatives are
//! held the same way (`mantra-engine`'s `likelihood_derivatives`).
//!
//! The other jet functions whose derivatives are formed at the value as powers of `1/x` take the
//! same route where the function allows it: `sqrt(x) = 2^k sqrt(x / 4^k)` and the fourth-order
//! carrier's `1 / x = (1 / s) (1 / (x / s))` are exact changes of unit, and `lgamma`, `digamma`
//! and `trigamma` below the margin are their recurrences from `1 + x` plus a logarithm or a
//! quotient taken in binary units (`unary_in_binary_units`).

use crate::{DualNumber, Result, SpecialUnary};

/// `|x|` within `[2^-MARGIN, 2^MARGIN]` is held in units of one.
pub const MARGIN: i32 = 128;

/// `2^e` with `e = floor(log2 |x|)`, kept within `[2^-1022, 2^1022]` so that it and its reciprocal
/// are normal numbers, for a finite non-zero `x` with `|x|` outside `[2^-MARGIN, 2^MARGIN]`;
/// one otherwise (and for zero, an infinity or a NaN, which no change of unit helps).
pub fn binary_scale(x: f64) -> f64 {
    let magnitude = x.abs();
    let lower = f64::from_bits(((1023 - MARGIN) as u64) << 52);
    let upper = f64::from_bits(((1023 + MARGIN) as u64) << 52);
    if !magnitude.is_finite() || magnitude == 0.0 || (lower..=upper).contains(&magnitude) {
        return 1.0;
    }
    let exponent = if magnitude < f64::MIN_POSITIVE {
        // A subnormal number: lift it among the normal numbers by an exact power of two first.
        let lifted = magnitude * f64::from_bits((1023 + 64) << 52);
        ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023 - 64
    } else {
        ((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023
    };
    let exponent = exponent.clamp(-1022, 1022);
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// [`binary_scale`] rounded down to an even power of two, a power of four, so that its square
/// root is a power of two too: one wherever [`binary_scale`] is.
pub fn even_binary_scale(x: f64) -> f64 {
    let scale = binary_scale(x);
    if scale == 1.0 {
        return 1.0;
    }
    let exponent = ((scale.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let even = exponent - exponent.rem_euclid(2);
    f64::from_bits(((even.clamp(-1022, 1022) + 1023) as u64) << 52)
}

/// A unary function whose derivatives grow like powers of `1/x` at one end of its domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unary {
    Sqrt,
    Lgamma,
    Digamma,
    Trigamma,
}

/// Whether `x` is positive and below the margin: the side where `lgamma`, `digamma` and
/// `trigamma` behave as `-ln x`, `-1/x` and `1/x^2`.
pub(crate) fn below_margin(x: f64) -> bool {
    x > 0.0 && x < 1.0 && binary_scale(x) != 1.0
}

/// `t` with its value moved to exactly zero, its derivatives untouched.
fn derivatives_only<T: DualNumber>(t: T) -> T {
    let value = t.value();
    t.add_scalar_owned(-value)
}

/// `op` of a jet whose value lies outside the margin, formed where every quantity stays a normal
/// number (issue #356), or `None` where the carrier's own arithmetic runs unchanged, bit for bit:
///
/// - `sqrt(x) = 2^k sqrt(x / 4^k)`, the jet divided by a power of four ([`even_binary_scale`]) and
///   the result multiplied by its root, both exact, so the value is `sqrt(x)` itself and the
///   derivatives `x^(1/2 - n)` are formed at a quotient in `[1, 4)`;
/// - below the margin, by the recurrences `lgamma(x) = lgamma(1 + x) - ln x`,
///   `digamma(x) = digamma(1 + x) - 1/x` and `trigamma(x) = trigamma(1 + x) + 1/x^2`: the first
///   term's derivatives are bounded at `1 + x`, and the second is the logarithm in binary units or
///   a quotient of jets taken in `x`'s binary units. The value is the function's own at `x`, never
///   the sum's.
///
/// Above the margin these three keep the carrier's arithmetic: their derivatives shrink like
/// powers of `1/x` there and no change of unit makes them homogeneous.
pub(crate) fn unary_in_binary_units<T: DualNumber>(x: &T, op: Unary) -> Option<Result<T>> {
    let x0 = x.value();
    match op {
        Unary::Sqrt => {
            let scale = even_binary_scale(x0);
            if scale == 1.0 {
                return None;
            }
            let root = scale.sqrt();
            Some(x.scale(1.0 / scale).sqrt().map(|r| r.scale_owned(root)))
        }
        Unary::Lgamma | Unary::Digamma | Unary::Trigamma if below_margin(x0) => Some((|| {
            let dimension = x.dimension();
            let shifted = x.clone().add_scalar_owned(1.0);
            // `1 / x = (1 / s) (1 / (x / s))`: the quotient taken at `x / s` in `[1, 2)`, where
            // no carrier's quotient rule (some form the divisor's square) leaves the normal
            // numbers, then divided by `s` again, exactly.
            let inverse_scale = 1.0 / binary_scale(x0);
            let unit = x.scale(inverse_scale);
            let (regular, singular, value) = match op {
                Unary::Lgamma => (
                    shifted.lgamma()?,
                    x.log()?.scale_owned(-1.0),
                    crate::special_functions::ln_gamma(x0),
                ),
                Unary::Digamma => (
                    shifted.digamma()?,
                    T::constant(-1.0, dimension)
                        .divide(&unit)
                        .scale_owned(inverse_scale),
                    crate::special_functions::polygamma(0, x0),
                ),
                Unary::Trigamma => (
                    shifted.special_unary(SpecialUnary::Trigamma)?,
                    T::constant(1.0, dimension)
                        .divide(&unit.multiply(&unit))
                        .scale_owned(inverse_scale)
                        .scale_owned(inverse_scale),
                    crate::special_unary_value(SpecialUnary::Trigamma, x0)?,
                ),
                Unary::Sqrt => unreachable!("handled above"),
            };
            Ok(derivatives_only(regular)
                .add_owned(&derivatives_only(singular))
                .add_scalar_owned(value))
        })()),
        Unary::Lgamma | Unary::Digamma | Unary::Trigamma => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_is_one_within_the_margin_and_a_power_of_two_near_the_value_outside_it() {
        for x in [
            1.0,
            -1.0,
            0.3,
            7.5e10,
            2f64.powi(-128),
            2f64.powi(128),
            -2f64.powi(-128),
        ] {
            assert_eq!(binary_scale(x), 1.0, "{x}");
        }
        for x in [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(binary_scale(x), 1.0, "{x}");
        }
        for x in [
            1e-160,
            -3.7e-60,
            2f64.powi(-129),
            1e300,
            5e-310,
            f64::MIN_POSITIVE,
        ] {
            let s = binary_scale(x);
            assert_eq!(
                s.to_bits() & ((1u64 << 52) - 1),
                0,
                "{x}: {s} is a power of two"
            );
            assert!(s.is_normal() && (1.0 / s).is_normal(), "{x}: {s}");
            let unit = x.abs() / s;
            if x.abs() >= f64::MIN_POSITIVE * 2.0 {
                assert!((1.0..2.0).contains(&unit), "{x}: {unit}");
            } else {
                // Below the smallest scale the unit is smaller than one, never larger than two.
                assert!(unit > 0.0 && unit < 2.0, "{x}: {unit}");
            }
        }
        assert_eq!(binary_scale(1e-320), 2f64.powi(-1022));
        assert_eq!(binary_scale(-3.0 * 2f64.powi(-200)), 2f64.powi(-199));
    }

    use crate::fixed_jet::SecondOrderFixed;
    use crate::lanes::F64x;
    use crate::{DualNumber, ForwardValue, HigherOrderDual, SecondOrderDual};

    /// `ln(exp(u))` at `u = -368.4`, where `exp(u)` is about `1e-160`: its derivatives in `u` are
    /// one, then zero at every higher order. `exp(u)`'s own derivatives are all of order `1e-160`,
    /// so `1 / x^2` (and `x^2` itself) leave the normal numbers while every product is of order
    /// one. Before issue #356 each carrier's second derivative was `0 / 0` or `inf - inf` here.
    #[test]
    fn the_logarithm_of_a_tiny_jet_whose_derivatives_share_its_scale_is_exact() {
        for u0 in [-368.4, -700.0, 368.4, 650.0] {
            let mut u = SecondOrderDual::constant(u0, 1);
            u.gradient[0] = 1.0;
            let log = u.exp().log().unwrap();
            assert!(
                (log.value - u0).abs() <= 1e-13 * u0.abs(),
                "{u0}: {}",
                log.value
            );
            assert!(
                (log.gradient[0] - 1.0).abs() < 1e-14,
                "{u0}: {:?}",
                log.gradient
            );
            assert!(log.hessian[0][0].abs() < 1e-14, "{u0}: {:?}", log.hessian);
            let owned = u.exp().log_owned().unwrap();
            assert_eq!(owned, log, "{u0}: the owned form is the same arithmetic");

            let fixed = SecondOrderFixed::<1>::from_dynamic(&u).exp().log().unwrap();
            assert_eq!(fixed.value.to_bits(), log.value.to_bits(), "{u0}");
            assert_eq!(
                fixed.gradient[0].to_bits(),
                log.gradient[0].to_bits(),
                "{u0}"
            );
            assert_eq!(
                fixed.hessian[0][0].to_bits(),
                log.hessian[0][0].to_bits(),
                "{u0}"
            );

            let mut h = HigherOrderDual::constant(u0, 1);
            h.d1[0] = 1.0;
            for higher in [h.exp().log().unwrap(), h.exp().log_owned().unwrap()] {
                assert!((higher.value - u0).abs() <= 1e-13 * u0.abs(), "{u0}");
                assert!((higher.d1[0] - 1.0).abs() < 1e-14, "{u0}: {}", higher.d1[0]);
                for value in [
                    higher.d2[0][0],
                    higher.d3[[0, 0, 0]],
                    higher.d4[[0, 0, 0, 0]],
                ] {
                    assert!(value.abs() < 1e-13, "{u0}: {value}");
                }
            }
        }
    }

    /// Where the arithmetic in units of one stays among the normal numbers, the arithmetic in
    /// binary units is the same number, bit for bit: here a prediction-space seed (gradient one)
    /// at `x = 1.37 2^-200`, outside the margin, so the scaled branch runs, against the formulas
    /// of the unscaled branch evaluated by hand (`-1/x^2`, `2/x^3`, `-6/x^4`, all normal).
    #[test]
    fn outside_the_margin_the_scaled_arithmetic_is_the_unscaled_one_bit_for_bit_where_both_hold() {
        let x = 1.37 * 2f64.powi(-200);
        assert_ne!(binary_scale(x), 1.0);
        let mut seed = SecondOrderDual::constant(x, 1);
        seed.gradient[0] = 1.0;
        let log = seed.log().unwrap();
        assert_eq!(log.gradient[0].to_bits(), (1.0 / x).to_bits());
        assert_eq!(
            log.hessian[0][0].to_bits(),
            (0.0 / x - 1.0 / (x * x)).to_bits()
        );
        let fixed = SecondOrderFixed::<1>::from_dynamic(&seed).log().unwrap();
        assert_eq!(fixed.hessian[0][0].to_bits(), log.hessian[0][0].to_bits());

        let mut h = HigherOrderDual::constant(x, 1);
        h.d1[0] = 1.0;
        let higher = h.log().unwrap();
        assert_eq!(higher.d1[0].to_bits(), (1.0 / x).to_bits());
        assert_eq!(higher.d2[0][0].to_bits(), (-1.0 / (x * x)).to_bits());
        assert_eq!(
            higher.d3[[0, 0, 0]].to_bits(),
            (2.0 / (x * x * x)).to_bits()
        );
        assert_eq!(
            higher.d4[[0, 0, 0, 0]].to_bits(),
            (-6.0 / (x * x * x * x)).to_bits()
        );
        let owned = h.log_owned().unwrap();
        assert_eq!(owned.d2[0][0].to_bits(), (-1.0 / x.powi(2)).to_bits());
        assert_eq!(
            owned.d4[[0, 0, 0, 0]].to_bits(),
            (-6.0 / x.powi(4)).to_bits()
        );
    }

    /// A lane carrier takes each lane in its own units, and a lane in units of one is the scalar
    /// arithmetic: every lane of a mixed carrier equals the scalar carrier on that lane, bit for bit.
    #[test]
    fn a_lane_carrier_takes_each_lane_in_its_own_binary_units() {
        let values = [-368.4, 0.25];
        let mut lanes = HigherOrderDual::<F64x<2>>::from_lanes(|lane| {
            let mut h = HigherOrderDual::constant(values[lane], 1);
            h.d1[0] = 1.0;
            h
        });
        lanes = crate::lanes::JetAlgebra::exp(&lanes);
        let (log, failed) = crate::lanes::JetAlgebra::log(&lanes);
        assert!(!failed.0.iter().any(|&f| f));
        for (lane, &u0) in values.iter().enumerate() {
            let mut h = HigherOrderDual::constant(u0, 1);
            h.d1[0] = 1.0;
            let scalar = h.exp().log().unwrap();
            let got = log.lane(lane);
            assert_eq!(got.value.to_bits(), scalar.value.to_bits(), "lane {lane}");
            assert_eq!(
                got.d2[0][0].to_bits(),
                scalar.d2[0][0].to_bits(),
                "lane {lane}"
            );
            assert_eq!(
                got.d4[[0, 0, 0, 0]].to_bits(),
                scalar.d4[[0, 0, 0, 0]].to_bits(),
                "lane {lane}"
            );
        }
        let fixed = [
            SecondOrderFixed::<1>::from_dynamic(&{
                let mut u = SecondOrderDual::constant(values[0], 1);
                u.gradient[0] = 1.0;
                u
            }),
            SecondOrderFixed::<1>::from_dynamic(&{
                let mut u = SecondOrderDual::constant(values[1], 1);
                u.gradient[0] = 1.0;
                u
            }),
        ];
        let lane_fixed = SecondOrderFixed::<1, F64x<2>> {
            value: F64x([fixed[0].value, fixed[1].value]),
            gradient: [F64x([fixed[0].gradient[0], fixed[1].gradient[0]])],
            hessian: [[F64x([fixed[0].hessian[0][0], fixed[1].hessian[0][0]])]],
        };
        let (lane_log, _) =
            crate::lanes::JetAlgebra::log(&crate::lanes::JetAlgebra::exp(&lane_fixed));
        for (lane, one) in fixed.iter().enumerate() {
            let scalar = one.exp().log().unwrap();
            assert_eq!(
                lane_log.hessian[0][0].0[lane].to_bits(),
                scalar.hessian[0][0].to_bits(),
                "lane {lane}"
            );
        }
    }

    /// `[value, d1, d2, d3, d4]` in `u` of a function of `exp(u)`, absent orders `None`.
    type Orders = [Option<f64>; 5];

    /// The `k`-th derivative in `u` of a function of `exp(u)`.
    type ClosedForm = Box<dyn Fn(usize) -> f64>;

    fn carriers(u0: f64, op: Unary) -> Vec<(&'static str, std::result::Result<Orders, String>)> {
        fn apply<T: DualNumber>(x: &T, op: Unary) -> Result<T> {
            match op {
                Unary::Sqrt => x.sqrt(),
                Unary::Lgamma => x.lgamma(),
                Unary::Digamma => x.digamma(),
                Unary::Trigamma => x.special_unary(SpecialUnary::Trigamma),
            }
        }
        fn apply_owned<T: DualNumber>(x: T, op: Unary) -> Result<T> {
            match op {
                Unary::Sqrt => x.sqrt_owned(),
                Unary::Lgamma => x.lgamma_owned(),
                Unary::Digamma => x.digamma_owned(),
                Unary::Trigamma => x.special_unary_owned(SpecialUnary::Trigamma),
            }
        }
        let checked = |r: Result<Orders>| match r {
            Ok(orders) if orders.iter().flatten().all(|v| v.is_finite()) => Ok(orders),
            Ok(orders) => Err(format!("non-finite: {orders:?}")),
            Err(error) => Err(error.to_string()),
        };
        let mut out = Vec::new();
        let mut second = SecondOrderDual::constant(u0, 1);
        second.gradient[0] = 1.0;
        let second = second.exp();
        let second_orders = |d: SecondOrderDual| -> Orders {
            [
                Some(d.value),
                Some(d.gradient[0]),
                Some(d.hessian[0][0]),
                None,
                None,
            ]
        };
        out.push((
            "SecondOrderDual",
            checked(apply(&second, op).map(second_orders)),
        ));
        out.push((
            "SecondOrderDual owned",
            checked(apply_owned(second.clone(), op).map(second_orders)),
        ));
        let fixed = SecondOrderFixed::<1>::from_dynamic(&second);
        out.push((
            "SecondOrderFixed",
            checked(apply(&fixed, op).map(|d| {
                [
                    Some(d.value),
                    Some(d.gradient[0]),
                    Some(d.hessian[0][0]),
                    None,
                    None,
                ]
            })),
        ));
        let first = ForwardValue {
            value: second.value,
            derivatives: vec![second.gradient[0]],
        };
        out.push((
            "ForwardValue",
            checked(
                apply(&first, op)
                    .map(|d| [Some(d.value), Some(d.derivatives[0]), None, None, None]),
            ),
        ));
        let first_fixed = crate::fixed_jet::FirstOrderFixed::<1>::from_forward(&first);
        out.push((
            "FirstOrderFixed",
            checked(
                apply(&first_fixed, op)
                    .map(|d| [Some(d.value), Some(d.derivatives[0]), None, None, None]),
            ),
        ));
        let mut h = HigherOrderDual::constant(u0, 1);
        h.d1[0] = 1.0;
        let h = h.exp();
        let higher_orders = |d: HigherOrderDual| -> Orders {
            [
                Some(d.value),
                Some(d.d1[0]),
                Some(d.d2[0][0]),
                Some(d.d3[[0, 0, 0]]),
                Some(d.d4[[0, 0, 0, 0]]),
            ]
        };
        out.push(("HigherOrderDual", checked(apply(&h, op).map(higher_orders))));
        out.push((
            "HigherOrderDual owned",
            checked(apply_owned(h, op).map(higher_orders)),
        ));
        out
    }

    /// Each function of `exp(u)` against its closed form in `u`, on every carrier, at a `u` where
    /// the value is a finite number and the function's derivatives at `x = exp(u)`, formed as
    /// powers of `1/x`, are not: before issue #356 every carrier past first order (and the first
    /// order of `digamma` and `trigamma`) returned an infinity or a NaN here.
    ///
    /// - `sqrt(e^u) = e^(u/2)`: `d^k = 2^-k e^(u/2)`, at `u = -700` and `u = 700`;
    /// - `lgamma(e^u) = -u - gamma e^u + O(e^2u)`: `(-1, 0, 0, 0)` to within `1e-150` at `u = -368`;
    /// - `digamma(e^u) = -e^-u - gamma + O(e^u)`: `d^k = (-1)^(k+1) e^-u` at `u = -368`;
    /// - `trigamma(e^u) = e^-2u + zeta(2) + O(e^u)`: `d^k = (-2)^k e^-2u` at `u = -230`.
    #[test]
    fn sqrt_lgamma_digamma_trigamma_and_the_reciprocal_far_from_one_are_their_closed_forms() {
        let gamma = 0.577_215_664_901_532_9;
        let cases: [(Unary, f64, ClosedForm); 5] = [
            (
                Unary::Sqrt,
                -700.0,
                Box::new(|k| 0.5f64.powi(k as i32) * mantra_types::math::exp(-350.0)),
            ),
            (
                Unary::Sqrt,
                700.0,
                Box::new(|k| 0.5f64.powi(k as i32) * mantra_types::math::exp(350.0)),
            ),
            (
                Unary::Lgamma,
                -368.0,
                Box::new(move |k| match k {
                    0 => 368.0 - gamma * mantra_types::math::exp(-368.0),
                    1 => -1.0,
                    _ => 0.0,
                }),
            ),
            (
                Unary::Digamma,
                -368.0,
                Box::new(move |k| {
                    if k == 0 {
                        -mantra_types::math::exp(368.0) - gamma
                    } else if k % 2 == 1 {
                        mantra_types::math::exp(368.0)
                    } else {
                        -mantra_types::math::exp(368.0)
                    }
                }),
            ),
            (
                Unary::Trigamma,
                -230.0,
                Box::new(|k| (-2.0f64).powi(k as i32) * mantra_types::math::exp(460.0)),
            ),
        ];
        for (op, u0, closed) in &cases {
            for (carrier, orders) in carriers(*u0, *op) {
                let orders = orders.unwrap_or_else(|e| panic!("{op:?} at {u0}, {carrier}: {e}"));
                for (k, got) in orders.iter().enumerate() {
                    let Some(got) = got else { continue };
                    let want = closed(k);
                    let tolerance = 1e-12 * want.abs().max(1.0);
                    assert!(
                        (got - want).abs() <= tolerance,
                        "{op:?} at {u0}, {carrier}, order {k}: {got} against {want}"
                    );
                }
            }
        }
        let mut h = HigherOrderDual::constant(-368.0, 1);
        h.d1[0] = 1.0;
        let reciprocal = h.exp().reciprocal();
        let e = mantra_types::math::exp(368.0);
        for (k, (got, want)) in [
            reciprocal.value,
            reciprocal.d1[0],
            reciprocal.d2[0][0],
            reciprocal.d3[[0, 0, 0]],
            reciprocal.d4[[0, 0, 0, 0]],
        ]
        .into_iter()
        .zip([e, -e, e, -e, e])
        .enumerate()
        {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs(),
                "1/x order {k}: {got} against {want}"
            );
        }
    }

    /// Within the margin nothing is rerouted, so each carrier is its arithmetic before issue #356:
    /// here `SecondOrderDual`'s `sqrt` and `lgamma` against its own `compose1` of the outer
    /// derivatives, bit for bit, and the reciprocal against the fourth-order composition.
    #[test]
    fn within_the_margin_the_functions_are_the_carriers_arithmetic_bit_for_bit() {
        for x0 in [0.37, 3.0e-30, 2.5e30] {
            let mut x = SecondOrderDual::constant(x0, 2);
            x.gradient = vec![1.3, -0.4];
            x.hessian[0][1] = 0.2;
            x.hessian[1][0] = 0.2;
            for op in [Unary::Sqrt, Unary::Lgamma, Unary::Digamma, Unary::Trigamma] {
                assert!(unary_in_binary_units(&x, op).is_none(), "{op:?} at {x0}");
            }
            let outer = crate::sqrt_outer(x0).unwrap();
            assert_eq!(x.sqrt().unwrap(), x.compose1(outer[0], outer[1], outer[2]));
            let outer = crate::lgamma_outer(x0).unwrap();
            assert_eq!(
                x.lgamma().unwrap(),
                x.compose1(outer[0], outer[1], outer[2])
            );
        }
    }
}
