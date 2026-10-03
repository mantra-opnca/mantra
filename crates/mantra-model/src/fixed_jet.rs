//! A second-order jet whose width is a compile-time constant (issue #256, gate D stage 2).
//!
//! [`SecondOrderDual`] sizes its gradient and Hessian at run time, so every tape operation pays for
//! heap indirection, bounds checks and loops whose trip count the compiler cannot see. For the
//! `generic_ode` second-order solve the width is the number of random effects, a handful, and fixed
//! for the whole solve. `SecondOrderFixed<N>` stores the same entries in `[f64; N]` and
//! `[[f64; N]; N]`: it is `Copy`, lives on the stack, and its loops unroll.
//!
//! **The same algorithm, bit for bit.** Every operation evaluates the same floating-point
//! expressions in the same order as [`SecondOrderDual`]'s (reading the old gradient or value before
//! it is overwritten, the Hessian first where it reads them). No FMA, no reassociation, and both
//! Hessian triangles are computed, as there: the existing kernels are not bitwise symmetric
//! (`multiply` adds `g_i h_j` and `h_i g_j` in a different order for the transposed entry), so
//! mirroring one triangle would change bits. `fixed_second_order_matches_the_dynamic_carrier_bit_for_bit`
//! holds every operation to that, and the allocating methods here are the owned ones run on a copy,
//! which the dynamic carrier's own test shows is the same arithmetic.

use crate::{
    abs_outer, asin_outer, atan_outer, cos_outer, digamma_outer, lgamma_outer, sin_outer,
    special_unary_outer, sqrt_outer, DualNumber, FlatSquare, MantraError, Result, SecondOrderDual,
    SpecialUnary,
};

/// Value, gradient and Hessian over exactly `N` coordinates; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrderFixed<const N: usize> {
    pub value: f64,
    pub gradient: [f64; N],
    /// `hessian[i][j]`, both triangles stored, as in [`SecondOrderDual`].
    pub hessian: [[f64; N]; N],
}

// The Hessian rules index three matrices by the same `(i, j)` pair, as the dynamic carrier's do.
#[allow(clippy::needless_range_loop)]
impl<const N: usize> SecondOrderFixed<N> {
    /// Copies a dynamic jet of width `N`. Panics on any other width: the caller selects `N` from
    /// the width, so a mismatch is a programming error, not a data condition.
    pub fn from_dynamic(dual: &SecondOrderDual) -> Self {
        assert_eq!(
            dual.gradient.len(),
            N,
            "SecondOrderFixed<{N}> width mismatch"
        );
        let mut out = Self::zero_value(dual.value);
        out.gradient.copy_from_slice(&dual.gradient);
        for i in 0..N {
            out.hessian[i].copy_from_slice(&dual.hessian[i]);
        }
        out
    }

    /// The dynamic jet with the same entries.
    pub fn to_dynamic(&self) -> SecondOrderDual {
        let mut hessian = FlatSquare::zeros(N);
        for i in 0..N {
            hessian[i].copy_from_slice(&self.hessian[i]);
        }
        SecondOrderDual {
            value: self.value,
            gradient: self.gradient.to_vec(),
            hessian,
        }
    }

    fn zero_value(value: f64) -> Self {
        Self {
            value,
            gradient: [0.0; N],
            hessian: [[0.0; N]; N],
        }
    }

    /// [`SecondOrderDual::compose1_owned`]: `phi(self)` from `phi`'s value and first two derivatives.
    fn compose1_owned(mut self, phi0: f64, phi1: f64, phi2: f64) -> Self {
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] =
                    phi1 * self.hessian[i][j] + phi2 * self.gradient[i] * self.gradient[j];
            }
        }
        for g in self.gradient.iter_mut() {
            *g *= phi1;
        }
        self.value = phi0;
        self
    }
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize> DualNumber for SecondOrderFixed<N> {
    fn constant(value: f64, dimension: usize) -> Self {
        // The tape walk parks a `constant(0.0, 0)` placeholder in a slot while it computes the
        // slot's value (a heap-free no-op for the dynamic carriers), so width 0 means "no width
        // asserted"; any other width must be this one.
        assert!(
            dimension == N || dimension == 0,
            "SecondOrderFixed<{N}> width mismatch (asked for {dimension})"
        );
        Self::zero_value(value)
    }

    fn duplicate_into(&self, _buffer: Self) -> Self {
        *self
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.gradient.to_vec()
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        N
    }

    fn add(&self, other: &Self) -> Self {
        (*self).add_owned(other)
    }

    fn subtract(&self, other: &Self) -> Self {
        (*self).subtract_owned(other)
    }

    fn multiply(&self, other: &Self) -> Self {
        (*self).multiply_owned(other)
    }

    fn divide(&self, other: &Self) -> Self {
        (*self).divide_owned(other)
    }

    fn scale(&self, factor: f64) -> Self {
        (*self).scale_owned(factor)
    }

    fn exp(&self) -> Self {
        (*self).exp_owned()
    }

    fn log(&self) -> Result<Self> {
        (*self).log_owned()
    }

    fn sin(&self) -> Self {
        (*self).sin_owned()
    }

    fn cos(&self) -> Self {
        (*self).cos_owned()
    }

    fn asin(&self) -> Result<Self> {
        (*self).asin_owned()
    }

    fn atan(&self) -> Self {
        (*self).atan_owned()
    }

    fn sqrt(&self) -> Result<Self> {
        (*self).sqrt_owned()
    }

    fn abs(&self) -> Self {
        (*self).abs_owned()
    }

    fn lgamma(&self) -> Result<Self> {
        (*self).lgamma_owned()
    }

    fn digamma(&self) -> Result<Self> {
        (*self).digamma_owned()
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        (*self).special_unary_owned(op)
    }

    fn min(&self, other: &Self) -> Self {
        if self.value < other.value {
            *self
        } else if other.value < self.value {
            *other
        } else {
            self.add(other).scale(0.5)
        }
    }

    fn max(&self, other: &Self) -> Self {
        if self.value > other.value {
            *self
        } else if other.value > self.value {
            *other
        } else {
            self.add(other).scale(0.5)
        }
    }

    // The non-short-circuiting `&` fold of the dynamic carrier: the same predicate, branchless.
    fn is_finite(&self) -> bool {
        let mut ok = self.value.is_finite();
        for i in 0..N {
            ok &= self.gradient[i].is_finite();
            for j in 0..N {
                ok &= self.hessian[i][j].is_finite();
            }
        }
        ok
    }

    fn add_owned(mut self, other: &Self) -> Self {
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] += other.hessian[i][j];
            }
            self.gradient[i] += other.gradient[i];
        }
        self.value += other.value;
        self
    }

    fn subtract_owned(mut self, other: &Self) -> Self {
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] -= other.hessian[i][j];
            }
            self.gradient[i] -= other.gradient[i];
        }
        self.value -= other.value;
        self
    }

    fn multiply_owned(mut self, other: &Self) -> Self {
        let (sv, ov) = (self.value, other.value);
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] = sv * other.hessian[i][j]
                    + ov * self.hessian[i][j]
                    + self.gradient[i] * other.gradient[j]
                    + other.gradient[i] * self.gradient[j];
            }
        }
        for i in 0..N {
            self.gradient[i] = sv * other.gradient[i] + ov * self.gradient[i];
        }
        self.value = sv * ov;
        self
    }

    fn divide_owned(mut self, other: &Self) -> Self {
        let ov = other.value;
        let value = self.value / ov;
        for i in 0..N {
            self.gradient[i] = (self.gradient[i] - value * other.gradient[i]) / ov;
        }
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] = (self.hessian[i][j]
                    - self.gradient[i] * other.gradient[j]
                    - self.gradient[j] * other.gradient[i]
                    - value * other.hessian[i][j])
                    / ov;
            }
        }
        self.value = value;
        self
    }

    fn scale_owned(mut self, factor: f64) -> Self {
        self.value *= factor;
        for g in self.gradient.iter_mut() {
            *g *= factor;
        }
        for row in self.hessian.iter_mut() {
            for h in row.iter_mut() {
                *h *= factor;
            }
        }
        self
    }

    fn exp_owned(mut self) -> Self {
        let value = self.value.exp();
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] =
                    value * (self.hessian[i][j] + self.gradient[i] * self.gradient[j]);
            }
        }
        for g in self.gradient.iter_mut() {
            *g *= value;
        }
        self.value = value;
        self
    }

    fn log_owned(mut self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(MantraError::Numerical(
                "log expression received a non-positive value".into(),
            ));
        }
        let sv = self.value;
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] =
                    self.hessian[i][j] / sv - self.gradient[i] * self.gradient[j] / (sv * sv);
            }
        }
        for g in self.gradient.iter_mut() {
            *g /= sv;
        }
        self.value = sv.ln();
        Ok(self)
    }

    fn sin_owned(self) -> Self {
        let outer = sin_outer(self.value);
        self.compose1_owned(outer[0], outer[1], outer[2])
    }

    fn cos_owned(self) -> Self {
        let outer = cos_outer(self.value);
        self.compose1_owned(outer[0], outer[1], outer[2])
    }

    fn asin_owned(self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn atan_owned(self) -> Self {
        let outer = atan_outer(self.value);
        self.compose1_owned(outer[0], outer[1], outer[2])
    }

    fn sqrt_owned(self) -> Result<Self> {
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn abs_owned(self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1_owned(outer[0], outer[1], outer[2])
    }

    fn lgamma_owned(self) -> Result<Self> {
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn digamma_owned(self) -> Result<Self> {
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn special_unary_owned(self, op: SpecialUnary) -> Result<Self> {
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    // A constant's derivatives are zero, so only the value moves (as in the dynamic carrier).
    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.value += c;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stream of values in `[lo, hi)`.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
        }
    }

    fn dynamic_jet(stream: &mut Stream, n: usize, lo: f64, hi: f64) -> SecondOrderDual {
        let mut dual = SecondOrderDual::constant(stream.next(lo, hi), n);
        for i in 0..n {
            dual.gradient[i] = stream.next(-2.0, 2.0);
            for j in 0..n {
                // Not symmetric on purpose: the carrier never assumes it, so the test does not.
                dual.hessian[i][j] = stream.next(-2.0, 2.0);
            }
        }
        dual
    }

    fn bits(dual: &SecondOrderDual) -> Vec<u64> {
        let mut out = vec![dual.value.to_bits()];
        out.extend(dual.gradient.iter().map(|g| g.to_bits()));
        out.extend(dual.hessian.as_flat().iter().map(|h| h.to_bits()));
        out
    }

    fn agree<const N: usize>(label: &str, fixed: SecondOrderFixed<N>, dynamic: &SecondOrderDual) {
        assert_eq!(
            bits(&fixed.to_dynamic()),
            bits(dynamic),
            "{label} differs bitwise at N = {N}"
        );
    }

    fn agree_result<const N: usize>(
        label: &str,
        fixed: Result<SecondOrderFixed<N>>,
        dynamic: Result<SecondOrderDual>,
    ) {
        match (fixed, dynamic) {
            (Ok(f), Ok(d)) => agree(label, f, &d),
            (Err(f), Err(d)) => assert_eq!(f.to_string(), d.to_string(), "{label} error text"),
            (f, d) => panic!("{label}: fixed {:?} vs dynamic {:?}", f.is_ok(), d.is_ok()),
        }
    }

    fn every_operation_matches<const N: usize>() {
        let mut stream = Stream(0x9e37_79b9_7f4a_7c15 ^ N as u64);
        for _ in 0..200 {
            let a = dynamic_jet(&mut stream, N, 0.2, 3.0);
            let b = dynamic_jet(&mut stream, N, 0.2, 3.0);
            let (fa, fb) = (
                SecondOrderFixed::<N>::from_dynamic(&a),
                SecondOrderFixed::<N>::from_dynamic(&b),
            );
            agree("round trip", fa, &a);
            agree("add", fa.add(&fb), &a.add(&b));
            agree("add_owned", fa.add_owned(&fb), &a.clone().add_owned(&b));
            agree("subtract", fa.subtract(&fb), &a.subtract(&b));
            agree(
                "subtract_owned",
                fa.subtract_owned(&fb),
                &a.clone().subtract_owned(&b),
            );
            agree("multiply", fa.multiply(&fb), &a.multiply(&b));
            agree(
                "multiply_owned",
                fa.multiply_owned(&fb),
                &a.clone().multiply_owned(&b),
            );
            agree("divide", fa.divide(&fb), &a.divide(&b));
            agree(
                "divide_owned",
                fa.divide_owned(&fb),
                &a.clone().divide_owned(&b),
            );
            agree("scale", fa.scale(-1.7), &a.scale(-1.7));
            agree(
                "scale_owned",
                fa.scale_owned(-1.7),
                &a.clone().scale_owned(-1.7),
            );
            agree("exp", fa.exp(), &a.exp());
            agree("exp_owned", fa.exp_owned(), &a.clone().exp_owned());
            agree_result("log", fa.log(), a.log());
            agree_result("log_owned", fa.log_owned(), a.clone().log_owned());
            agree("sin", fa.sin(), &a.sin());
            agree("cos_owned", fa.cos_owned(), &a.clone().cos_owned());
            agree("atan", fa.atan(), &a.atan());
            agree("abs", fa.abs(), &a.abs());
            agree_result("sqrt", fa.sqrt(), a.sqrt());
            agree_result("lgamma", fa.lgamma(), a.lgamma());
            agree_result(
                "digamma_owned",
                fa.digamma_owned(),
                a.clone().digamma_owned(),
            );
            for op in [
                SpecialUnary::Log1p,
                SpecialUnary::Expm1,
                SpecialUnary::Erf,
                SpecialUnary::LogNdtr,
                SpecialUnary::Trigamma,
            ] {
                agree_result("special_unary", fa.special_unary(op), a.special_unary(op));
                agree_result(
                    "special_unary_owned",
                    fa.special_unary_owned(op),
                    a.clone().special_unary_owned(op),
                );
            }
            agree("min", fa.min(&fb), &a.min(&b));
            agree("max", fa.max(&fb), &a.max(&b));
            agree("min tie", fa.min(&fa), &a.min(&a));
            agree("max tie", fa.max(&fa), &a.max(&a));
            agree(
                "add_scalar_owned",
                fa.add_scalar_owned(0.75),
                &a.clone().add_scalar_owned(0.75),
            );
            // Outside the domain: both carriers must refuse, with the same message.
            let outside = dynamic_jet(&mut stream, N, -3.0, -1.5);
            let fo = SecondOrderFixed::<N>::from_dynamic(&outside);
            agree_result("log outside", fo.log(), outside.log());
            agree_result("sqrt outside", fo.sqrt(), outside.sqrt());
            agree_result("asin outside", fo.asin(), outside.asin());
            agree_result("lgamma outside", fo.lgamma(), outside.lgamma());
            // A chain, the way the tape composes them, ending in `duplicate_into` and `constant_into`.
            let chain_fixed = fa
                .multiply(&fb)
                .exp_owned()
                .add_owned(&fb)
                .divide_owned(&fa.add(&fb))
                .sin_owned();
            let chain_dynamic = a
                .clone()
                .multiply_owned(&b)
                .exp_owned()
                .add_owned(&b)
                .divide_owned(&a.add(&b))
                .sin_owned();
            agree("chain", chain_fixed, &chain_dynamic);
            agree("duplicate_into", fa.duplicate_into(fb), &a);
            assert_eq!(
                SecondOrderFixed::<N>::constant_into(2.5, N, fb).to_dynamic(),
                SecondOrderDual::constant(2.5, N)
            );
        }
    }

    #[test]
    fn fixed_second_order_matches_the_dynamic_carrier_bit_for_bit() {
        every_operation_matches::<1>();
        every_operation_matches::<2>();
        every_operation_matches::<3>();
        every_operation_matches::<4>();
        every_operation_matches::<6>();
        every_operation_matches::<8>();
    }

    #[test]
    fn fixed_second_order_is_finite_flags_a_bad_value_gradient_or_hessian_entry() {
        let good = SecondOrderFixed::<3>::constant(1.0, 3);
        assert!(good.is_finite());
        let mut bad = good;
        bad.value = f64::NAN;
        assert!(!bad.is_finite());
        let mut bad = good;
        bad.gradient[2] = f64::INFINITY;
        assert!(!bad.is_finite());
        let mut bad = good;
        bad.hessian[2][0] = f64::NEG_INFINITY;
        assert!(!bad.is_finite());
    }

    #[test]
    #[should_panic(expected = "width mismatch")]
    fn a_fixed_jet_refuses_another_width() {
        let _ = SecondOrderFixed::<3>::constant(1.0, 4);
    }
}
