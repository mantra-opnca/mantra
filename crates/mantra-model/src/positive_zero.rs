//! `DualNumber::is_positive_zero` and `DualNumber::add_positive_zero_owned` on every carrier
//! (issue #17). A kernel that recognises a term as `+0.0` in every entry adds it with the second
//! instead of computing it, so the two must mean exactly what the arithmetic they replace does,
//! down to the sign of a zero: `x + 0.0` is `x` except that `-0.0` becomes `+0.0`.

use crate::{
    DualNumber, FirstOrderFixed, ForwardValue, GradingPolicy, HigherOrderDual, SecondOrderDual,
    SecondOrderFixed,
};

/// Every entry a carrier stores, value first, so that one test body serves the five carriers.
trait Stored: DualNumber {
    fn entries(&mut self) -> Vec<&mut f64>;
    /// What an operation may change besides entries: nothing for the fixed-layout carriers.
    fn shape(&self) -> String {
        String::new()
    }
}

impl Stored for ForwardValue {
    fn entries(&mut self) -> Vec<&mut f64> {
        std::iter::once(&mut self.value)
            .chain(&mut self.derivatives)
            .collect()
    }
}

impl<const N: usize> Stored for FirstOrderFixed<N> {
    fn entries(&mut self) -> Vec<&mut f64> {
        std::iter::once(&mut self.value)
            .chain(&mut self.derivatives)
            .collect()
    }
}

impl Stored for SecondOrderDual {
    fn entries(&mut self) -> Vec<&mut f64> {
        std::iter::once(&mut self.value)
            .chain(&mut self.gradient)
            .chain(self.hessian.as_flat_mut())
            .collect()
    }
}

impl<const N: usize> Stored for SecondOrderFixed<N> {
    fn entries(&mut self) -> Vec<&mut f64> {
        std::iter::once(&mut self.value)
            .chain(&mut self.gradient)
            .chain(self.hessian.iter_mut().flatten())
            .collect()
    }
}

impl Stored for HigherOrderDual {
    fn entries(&mut self) -> Vec<&mut f64> {
        std::iter::once(&mut self.value)
            .chain(&mut self.d1)
            .chain(self.d2.as_flat_mut_slice())
            .chain(self.d3.as_packed_mut_slice())
            .chain(self.d4.as_packed_mut_slice())
            .collect()
    }

    fn shape(&self) -> String {
        format!(
            "{:?} {:?} order {}",
            self.d3.grading(),
            self.d4.grading(),
            self.max_order
        )
    }
}

fn bits<T: Stored>(value: &T) -> Vec<u64> {
    value
        .clone()
        .entries()
        .into_iter()
        .map(|entry| entry.to_bits())
        .collect()
}

/// `zero` with its entries after the value drawn from `pattern` in turn, and the value set.
fn filled<T: Stored>(zero: &T, value: f64, pattern: &[f64]) -> T {
    let mut out = zero.clone();
    for (index, entry) in out.entries().into_iter().enumerate() {
        *entry = if index == 0 {
            value
        } else {
            pattern[index % pattern.len()]
        };
    }
    out
}

/// Entries of both signs, both zeros and widely different magnitudes.
const MIXED: &[f64] = &[-0.0, 1.5, 0.0, -2.25, 1e-300, -0.0, -7e12, 0.0, 3.0];

/// Runs `$body(name, zero)` on the zero of each carrier and shape the kernels propagate. A
/// `HigherOrderDual` is both the dense constant a kernel writes and the graded jets a pass seeds,
/// at every grading policy.
macro_rules! for_each_carrier {
    ($body:ident) => {{
        $body("ForwardValue", ForwardValue::constant(0.0, 3));
        $body("FirstOrderFixed", FirstOrderFixed::<3>::constant(0.0, 3));
        $body("SecondOrderDual", SecondOrderDual::constant(0.0, 3));
        $body("SecondOrderFixed", SecondOrderFixed::<3>::constant(0.0, 3));
        $body(
            "HigherOrderDual, constant",
            HigherOrderDual::constant(0.0, 4),
        );
        for (name, policy, max_order) in [
            ("HigherOrderDual, dense", GradingPolicy::Dense, 4),
            (
                "HigherOrderDual, Hessian grading",
                GradingPolicy::Hessian,
                4,
            ),
            (
                "HigherOrderDual, gradient grading",
                GradingPolicy::Gradient,
                3,
            ),
            (
                "HigherOrderDual, Hessian-vector grading",
                GradingPolicy::HessianVector,
                4,
            ),
        ] {
            $body(
                name,
                HigherOrderDual::constant_through_order_graded(0.0, 4, max_order, 2, policy),
            );
        }
    }};
}

#[test]
fn adding_positive_zero_gives_the_bits_of_adding_a_zero_constant() {
    fn check<T: Stored>(name: &str, zero: T) {
        let x = filled(&zero, -0.0, MIXED);
        let dimension = x.dimension();
        let reference = x.clone().add_owned(&T::constant(0.0, dimension));
        let fast = x.clone().add_positive_zero_owned();
        assert_eq!(bits(&fast), bits(&reference), "{name}");
        assert_eq!(fast.shape(), reference.shape(), "{name}");
        // Control: the sum is not the identity. An override that returned `self` would leave the
        // negative zeros of `x` in place, and they are what this operation exists to get right.
        assert_ne!(bits(&fast), bits(&x), "{name}");
        assert!(
            bits(&fast)
                .iter()
                .all(|entry| *entry != (-0.0_f64).to_bits()),
            "{name}"
        );
    }
    for_each_carrier!(check);
}

#[test]
fn only_a_value_with_every_entry_positive_zero_is_positive_zero() {
    fn check<T: Stored>(name: &str, zero: T) {
        assert!(zero.is_positive_zero(), "{name}");
        let count = bits(&zero).len();
        assert!(count > 1, "{name}");
        for index in 0..count {
            for other in [-0.0, 1e-300, -1.0, f64::NAN] {
                let mut touched = zero.clone();
                *touched.entries()[index] = other;
                assert!(
                    !touched.is_positive_zero(),
                    "{name}: entry {index} = {other}"
                );
            }
        }
    }
    for_each_carrier!(check);
}

/// What the one-compartment step relies on: with no infusion running, the infusion term
/// `(rate / k) * (1 - exp(-k t))` (or `rate * t` when `k` is not positive) is `+0.0` in every
/// entry, whatever the signs of the entries of `k` and of the other factor, because every entry
/// is a sum of signed zeros one of which is `(+0.0) * (a value that is not negative)`.
#[test]
fn a_positive_zero_rate_gives_a_positive_zero_infusion_term() {
    fn check<T: Stored>(name: &str, zero: T) {
        let dimension = zero.dimension();
        let k = filled(&zero, 0.37, MIXED);
        // A rate that never ran is the constant; one that ran and stopped is a difference.
        let stopped = filled(&zero, 2.0, MIXED);
        let rates = [T::constant(0.0, dimension), stopped.subtract(&stopped)];
        for rate in &rates {
            assert!(rate.is_positive_zero(), "{name}");
            for other_value in [0.81, 0.0] {
                let other = filled(&zero, other_value, MIXED);
                let term = rate.divide(&k).multiply_owned(&other);
                assert!(
                    term.is_positive_zero(),
                    "{name}, factor value {other_value}"
                );
                // An elapsed time that depends on a parameter multiplies the rate directly.
                assert!(rate.multiply(&other).is_positive_zero(), "{name}");
            }
            assert!(rate.scale(3.5).is_positive_zero(), "{name}");
            // Control: the claim needs the factor's value not to be negative. With a negative
            // one the term's value is `-0.0`, and this test sees it.
            let negative = filled(&zero, -0.81, MIXED);
            assert!(
                !rate.divide(&k).multiply_owned(&negative).is_positive_zero(),
                "{name}"
            );
        }
    }
    for_each_carrier!(check);
}
