//! A carrier with an unbounded binary exponent (issue #357): `Scaled<T>` holds `2^exponent * unit`
//! for any carrier `T`.
//!
//! A closed-form kernel builds its amounts from factors `exp(-lambda t)`, and at extreme random
//! effects a factor's exponent falls below about `-745`: the amount underflows to exactly `0` in
//! `f64`, and a likelihood that reads its logarithm refuses a record whose true prediction (about
//! `1e-400`, say) has a finite negative log-likelihood. Run over `Scaled<T>`, the kernel carries
//! that amount as an exponent and a unit, and `log` returns the logarithm exactly.
//!
//! The rules, each a change of unit and never of value:
//!
//! - the unit is kept within [`crate::binary_scale::MARGIN`] binary orders of one by dividing it
//!   by a power of two and adding that power to the exponent, which is exact; a unit already within
//!   the margin is left alone, so arithmetic on moderate numbers is the carrier's own, bit for bit;
//! - `*` and `/` add and subtract exponents and multiply or divide units;
//! - `+` and `-` take the larger exponent and divide the other unit by the difference: an addend
//!   that then underflows is the sum's own rounding, as in any floating-point sum;
//! - `exp` of an argument outside `(-700, 700)` splits it as `k ln 2 + r` (Cody and Waite's two-part
//!   `ln 2`, so the split is exact for `|k| < 2^20`) and returns exponent `k` with unit `exp(r)`;
//!   inside that range, and past `2^52`, where an argument has no remainder left, it is the
//!   carrier's `exp`;
//! - `log` is `log(unit) + exponent ln 2`, a plain number with the unit's derivatives over the
//!   unit;
//! - `sqrt` halves an even exponent; `abs` keeps it; a function whose value at a tiny argument is
//!   the argument to rounding (`sin`, `asin`, `atan`, `log1p`, `expm1`, `tanh`) returns it, `erf`
//!   its multiple, and `lgamma` of a tiny argument is `lgamma(1 + x) - ln x`; every other function
//!   is taken on the number converted to the carrier, whose underflow or overflow is then the
//!   value's own.
//!
//! The value a caller reads through [`DualNumber::value`] is the number converted to `f64`, which
//! may be `0`: a reader that needs the number below `f64`'s range reads [`Scaled::exponent`] and
//! [`Scaled::unit`].

use crate::binary_scale::binary_scale;
use crate::{DualNumber, Result, SpecialUnary};

/// `ln 2` in two parts: the high part has enough trailing zeros that `k * LN2_HI` is exact for
/// `|k| < 2^20`.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

/// Below this binary order of magnitude, `x` is its own `sin`, `asin`, `atan`, `log1p`, `expm1`
/// and `tanh` to rounding: the next term is `x^3` or `x^2` relative, below `2^-120`.
const TINY_ORDER: i64 = -60;

/// `2^52`: from here on an `f64` is a whole number, so the remainder of an argument of `exp` over
/// `ln 2` has no digit left, and the carrier's own `exp` (zero or infinity) is the answer. An
/// exponent taken from there would also leave `i64`.
const WHOLE_ARGUMENT: f64 = 4_503_599_627_370_496.0;

/// `ln(2^exponent * unit)` for a positive `unit`: the exponent's multiple of `ln 2` in its two
/// parts, so a logarithm below `f64`'s range is the sum of two exact terms and the unit's own.
pub fn ln_in_binary_units(exponent: i64, unit: f64) -> f64 {
    let k = exponent as f64;
    mantra_types::math::ln(unit) + k * LN2_HI + k * LN2_LO
}

/// `2^e` for `e` in `[-1022, 1023]`.
fn power_of_two(e: i64) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `x * 2^e`, in steps that each stay a normal power of two.
fn scale_f64(mut x: f64, mut e: i64) -> f64 {
    while e != 0 && x != 0.0 && x.is_finite() {
        let step = e.clamp(-1000, 1000);
        x *= power_of_two(step);
        e -= step;
    }
    x
}

/// `t * 2^e`, every entry, in steps that each stay a normal power of two: an entry that
/// underflows or overflows is that entry's own rounding, and a zero entry stays zero.
fn scale_carrier<T: DualNumber>(mut t: T, mut e: i64) -> T {
    // Past `2^-2200` every finite entry has underflowed; past `2^2200` every nonzero one has
    // overflowed. Bound the steps there.
    e = e.clamp(-2200, 2200);
    while e != 0 {
        let step = e.clamp(-1000, 1000);
        t = t.scale_owned(power_of_two(step));
        e -= step;
    }
    t
}

/// `floor(log2 |x|)` for a finite nonzero `x`.
fn binary_order(x: f64) -> i64 {
    let magnitude = x.abs();
    if magnitude < f64::MIN_POSITIVE {
        ((magnitude * power_of_two(64)).to_bits() >> 52) as i64 - 1023 - 64
    } else {
        ((magnitude.to_bits() >> 52) & 0x7ff) as i64 - 1023
    }
}

/// `2^exponent * unit`; see the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct Scaled<T> {
    exponent: i64,
    unit: T,
}

impl<T: DualNumber> Scaled<T> {
    /// `2^exponent * unit`, its unit brought within the margin.
    pub fn new(exponent: i64, unit: T) -> Self {
        let scale = binary_scale(unit.value());
        if scale == 1.0 {
            return Self { exponent, unit };
        }
        let order = binary_order(scale);
        Self {
            exponent: exponent + order,
            unit: unit.scale_owned(1.0 / scale),
        }
    }

    /// `value` itself, exponent zero.
    pub fn from_plain(value: T) -> Self {
        Self::new(0, value)
    }

    /// The binary exponent.
    pub fn exponent(&self) -> i64 {
        self.exponent
    }

    /// The unit: the number divided by `2^exponent`, value and derivatives.
    pub fn unit(&self) -> &T {
        &self.unit
    }

    /// The number as the carrier holds it; an entry below or above `f64`'s range is that entry's
    /// own rounding.
    pub fn to_plain(&self) -> T {
        scale_carrier(self.unit.clone(), self.exponent)
    }

    /// The binary order of the number's magnitude, or `None` for a zero value.
    fn order(&self) -> Option<i64> {
        let value = self.unit.value();
        (value != 0.0 && value.is_finite()).then(|| self.exponent + binary_order(value))
    }

    /// Whether the number is zero in value and every derivative.
    fn is_absent(&self) -> bool {
        self.unit.value() == 0.0 && !self.unit.has_derivatives()
    }

    fn is_tiny(&self) -> bool {
        self.order().is_some_and(|order| order < TINY_ORDER)
    }

    /// `f` of the number converted to the carrier.
    fn through_plain(&self, f: impl FnOnce(T) -> T) -> Self {
        Self::from_plain(f(self.to_plain()))
    }

    fn try_through_plain(&self, f: impl FnOnce(T) -> Result<T>) -> Result<Self> {
        Ok(Self::from_plain(f(self.to_plain())?))
    }

    /// The two operands' units over the larger exponent.
    fn aligned(&self, other: &Self) -> (i64, T, T) {
        let exponent = self.exponent.max(other.exponent);
        (
            exponent,
            scale_carrier(self.unit.clone(), self.exponent - exponent),
            scale_carrier(other.unit.clone(), other.exponent - exponent),
        )
    }

    /// `self + k ln 2` for an integer `k`, the value alone moved.
    fn plus_multiple_of_ln2(value: T, k: i64) -> T {
        if k == 0 {
            return value;
        }
        let k = k as f64;
        value
            .add_scalar_owned(k * LN2_HI)
            .add_scalar_owned(k * LN2_LO)
    }
}

impl<T: DualNumber> DualNumber for Scaled<T> {
    fn constant(value: f64, dimension: usize) -> Self {
        Self::from_plain(T::constant(value, dimension))
    }

    fn with_gradient(value: f64, gradient: &[f64]) -> Option<Self> {
        T::with_gradient(value, gradient).map(Self::from_plain)
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.to_plain().gradient_vector()
    }

    fn value(&self) -> f64 {
        scale_f64(self.unit.value(), self.exponent)
    }

    fn dimension(&self) -> usize {
        self.unit.dimension()
    }

    fn add(&self, other: &Self) -> Self {
        if other.is_absent() {
            return self.clone();
        }
        if self.is_absent() {
            return other.clone();
        }
        let (exponent, left, right) = self.aligned(other);
        Self::new(exponent, left.add_owned(&right))
    }

    fn subtract(&self, other: &Self) -> Self {
        if other.is_absent() {
            return self.clone();
        }
        if self.is_absent() {
            return other.scale(-1.0);
        }
        let (exponent, left, right) = self.aligned(other);
        Self::new(exponent, left.subtract_owned(&right))
    }

    fn multiply(&self, other: &Self) -> Self {
        Self::new(
            self.exponent + other.exponent,
            self.unit.multiply(&other.unit),
        )
    }

    fn divide(&self, other: &Self) -> Self {
        Self::new(
            self.exponent - other.exponent,
            self.unit.divide(&other.unit),
        )
    }

    fn scale(&self, factor: f64) -> Self {
        Self::new(self.exponent, self.unit.scale(factor))
    }

    fn exp(&self) -> Self {
        let argument = self.to_plain();
        let x = argument.value();
        if !x.is_finite() || x.abs() < 700.0 || x.abs() >= WHOLE_ARGUMENT {
            return Self::from_plain(argument.exp_owned());
        }
        let k = (x / std::f64::consts::LN_2).floor() as i64;
        Self::new(k, Self::plus_multiple_of_ln2(argument, -k).exp_owned())
    }

    fn log(&self) -> Result<Self> {
        if self.unit.value() <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(Self::from_plain(Self::plus_multiple_of_ln2(
            self.unit.log()?,
            self.exponent,
        )))
    }

    fn sin(&self) -> Self {
        if self.is_tiny() {
            return self.clone();
        }
        self.through_plain(|x| x.sin_owned())
    }

    fn cos(&self) -> Self {
        self.through_plain(|x| x.cos_owned())
    }

    fn asin(&self) -> Result<Self> {
        if self.is_tiny() {
            return Ok(self.clone());
        }
        self.try_through_plain(|x| x.asin_owned())
    }

    fn atan(&self) -> Self {
        if self.is_tiny() {
            return self.clone();
        }
        self.through_plain(|x| x.atan_owned())
    }

    fn sqrt(&self) -> Result<Self> {
        if self.unit.value() < 0.0 {
            return self.unit.sqrt().map(Self::from_plain);
        }
        let (exponent, unit) = if self.exponent.rem_euclid(2) == 0 {
            (self.exponent, self.unit.clone())
        } else {
            (self.exponent - 1, self.unit.scale(2.0))
        };
        Ok(Self::new(exponent / 2, unit.sqrt_owned()?))
    }

    fn abs(&self) -> Self {
        Self::new(self.exponent, self.unit.abs())
    }

    fn lgamma(&self) -> Result<Self> {
        if self.is_tiny() && self.unit.value() > 0.0 {
            // lgamma(x) = lgamma(1 + x) - ln x, the first term at a point that rounds to one.
            let regular = self.to_plain().add_scalar_owned(1.0).lgamma_owned()?;
            let singular = self.log()?.to_plain();
            return Ok(Self::from_plain(regular.subtract_owned(&singular)));
        }
        self.try_through_plain(|x| x.lgamma_owned())
    }

    fn digamma(&self) -> Result<Self> {
        self.try_through_plain(|x| x.digamma_owned())
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if self.is_tiny() {
            match op {
                SpecialUnary::Log1p | SpecialUnary::Expm1 | SpecialUnary::Tanh => {
                    return Ok(self.clone())
                }
                SpecialUnary::Erf => {
                    return Ok(self.scale(2.0 / std::f64::consts::PI.sqrt()));
                }
                SpecialUnary::LogNdtr
                | SpecialUnary::Trigamma
                | SpecialUnary::Softplus
                | SpecialUnary::Expit => {}
            }
        }
        self.try_through_plain(|x| x.special_unary_owned(op))
    }

    fn min(&self, other: &Self) -> Self {
        let difference = self.subtract(other).unit.value();
        if difference < 0.0 {
            self.clone()
        } else if difference > 0.0 {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        let difference = self.subtract(other).unit.value();
        if difference > 0.0 {
            self.clone()
        } else if difference < 0.0 {
            other.clone()
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn is_finite(&self) -> bool {
        self.unit.is_finite()
    }

    fn derivative_order(&self) -> usize {
        self.unit.derivative_order()
    }

    fn has_derivatives(&self) -> bool {
        self.unit.has_derivatives()
    }

    fn is_exact_zero(&self) -> bool {
        self.unit.is_exact_zero()
    }

    fn value_for_sign(&self) -> f64 {
        self.unit.value()
    }

    fn holds_an_unbounded_exponent(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SecondOrderDual;
    use mantra_types::math;

    fn seeded(value: f64) -> Scaled<SecondOrderDual> {
        let mut x = SecondOrderDual::constant(value, 1);
        x.gradient[0] = 1.0;
        Scaled::from_plain(x)
    }

    /// An argument past `2^52` has no remainder over `ln 2`: its exponential is the carrier's own
    /// zero, whose logarithm is refused, and never an exponent wrapped around `i64`.
    #[test]
    fn an_exponential_of_a_whole_argument_is_the_carriers_own() {
        for x in [-1e300, -1e19, -4_503_599_627_370_496.0] {
            let amount = seeded(x).exp();
            assert_eq!((amount.exponent(), amount.value()), (0, 0.0), "{x}");
            assert!(amount.log().is_err(), "{x}");
        }
        assert_eq!(seeded(1e300).exp().value(), f64::INFINITY);
        // Just inside, the exponent is still the split's.
        assert!(seeded(-4e15).exp().exponent() < -5_000_000_000_000_000);
    }

    /// `exp(-k t)` with `k t = 921` underflows in `f64`; its logarithm, and the logarithm of a
    /// constant times it, are `-921 + ln c` with derivatives in `k` of `-t` and `0`, exactly.
    /// The plain carrier gives `ln(0)`, a refusal.
    #[test]
    fn the_logarithm_of_an_exponential_below_the_range_is_its_argument() {
        let (t, k0) = (8.0, 921.0 / 8.0);
        let k = seeded(k0);
        let amount = k.scale(-t).exp().scale(5.0);
        assert_eq!(amount.value(), 0.0, "the amount is below f64's range");
        assert!(amount.exponent() < -1300, "{}", amount.exponent());
        let log = amount.log().unwrap();
        let want = -921.0 + math::ln(5.0);
        assert!(
            (log.value() - want).abs() <= 1e-13 * want.abs(),
            "{}",
            log.value()
        );
        let unit = log.unit();
        assert!((unit.gradient[0] + t).abs() < 1e-12, "{:?}", unit.gradient);
        assert!(unit.hessian[0][0].abs() < 1e-12, "{:?}", unit.hessian);
        // The plain carrier refuses it.
        let plain = amount.to_plain();
        assert_eq!(plain.value, 0.0);
        assert!(plain.log().is_err());
    }

    /// An amount below the range reads `0` as a value but keeps its sign for a kernel's decisions,
    /// and the carrier says it holds an unbounded exponent; the plain carrier's sign is its value.
    #[test]
    fn a_number_below_the_range_keeps_its_sign() {
        let tiny = seeded(-921.0).exp();
        assert_eq!(tiny.value(), 0.0);
        assert!(tiny.value_for_sign() > 0.0);
        assert!(tiny.scale(-1.0).value_for_sign() < 0.0);
        assert_eq!(
            Scaled::<SecondOrderDual>::constant(0.0, 1).value_for_sign(),
            0.0
        );
        assert!(tiny.holds_an_unbounded_exponent());
        let plain = SecondOrderDual::constant(-3.0, 1);
        assert_eq!(plain.value_for_sign().to_bits(), plain.value().to_bits());
        assert!(!plain.holds_an_unbounded_exponent());
    }

    /// A sum of two exponentials far apart keeps the larger and rounds the smaller away, as any
    /// sum does; two far below the range add as numbers.
    #[test]
    fn sums_align_exponents() {
        let a = Scaled::<SecondOrderDual>::constant(-1000.0, 1).exp();
        let b = Scaled::<SecondOrderDual>::constant(-1000.0 - math::ln(3.0), 1).exp();
        let sum = a.add(&b);
        let want = -1000.0 + math::ln(4.0 / 3.0);
        assert!((sum.log().unwrap().value() - want).abs() < 1e-12);
        let tiny = Scaled::<SecondOrderDual>::constant(-2000.0, 1).exp();
        assert_eq!(a.add(&tiny), a.add(&Scaled::constant(0.0, 1)));
        let difference = a.subtract(&b);
        let want = -1000.0 + math::ln(2.0 / 3.0);
        assert!((difference.log().unwrap().value() - want).abs() < 1e-12);
        assert!(a.min(&b) == b && a.max(&b) == a);
        let root = a.sqrt().unwrap();
        assert!((root.log().unwrap().value() + 500.0).abs() < 1e-12);
    }

    /// Within the margin a scaled number is the carrier's own arithmetic, bit for bit.
    #[test]
    fn within_the_margin_the_arithmetic_is_the_carriers() {
        let x = seeded(0.37);
        let y = seeded(4.5).scale(1.3);
        let plain = |s: Scaled<SecondOrderDual>| {
            assert_eq!(s.exponent(), 0);
            s.unit().clone()
        };
        let (px, py) = (x.unit().clone(), y.unit().clone());
        assert_eq!(plain(x.multiply(&y)), px.multiply(&py));
        assert_eq!(plain(x.add(&y)), px.add(&py));
        assert_eq!(plain(x.divide(&y)), px.divide(&py));
        assert_eq!(plain(x.exp()), px.exp());
        assert_eq!(plain(x.log().unwrap()), px.log().unwrap());
        assert_eq!(plain(x.lgamma().unwrap()), px.lgamma().unwrap());
    }
}
