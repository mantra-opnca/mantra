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
//! sensitivities divided by `s`.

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
    use crate::{DualNumber, HigherOrderDual, SecondOrderDual};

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
}
