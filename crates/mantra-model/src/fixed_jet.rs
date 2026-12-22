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

//!
//! **One source for one lane and for several (issue #17).** The arithmetic is written over
//! [`LaneScalar`]: at `f64`, the default, it is the carrier described above, and at
//! [`F64x`](crate::lanes::F64x) every entry holds one number per lane and every operation is the
//! scalar operation in each lane. The lane form implements [`JetAlgebra`](crate::lanes::JetAlgebra), the operations a
//! closed-form kernel computes with; the scalar form is a [`DualNumber`] as before.

use mantra_types::math;
// `JetAlgebra` is named by path below and not imported: it shares method names with `DualNumber`.
use crate::lanes::{F64x, LaneMask, LaneScalar};
use crate::{
    abs_outer, asin_outer, atan_outer, cos_outer, digamma_outer, lgamma_outer, sin_outer,
    special_unary_outer, sqrt_outer, DualNumber, FlatSquare, ForwardValue, Result, SecondOrderDual,
    SpecialUnary,
};

/// Value, gradient and Hessian over exactly `N` coordinates; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrderFixed<const N: usize, S = f64> {
    pub value: S,
    pub gradient: [S; N],
    /// `hessian[i][j]`, both triangles stored, as in [`SecondOrderDual`].
    pub hessian: [[S; N]; N],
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
}

/// The arithmetic, once for one lane and for several. Each method is the operation of
/// [`SecondOrderDual`] it is named for, in that operation's order.
#[allow(clippy::needless_range_loop)]
impl<const N: usize, S: LaneScalar> SecondOrderFixed<N, S> {
    #[inline]
    fn zero_value(value: S) -> Self {
        Self {
            value,
            gradient: [S::splat(0.0); N],
            hessian: [[S::splat(0.0); N]; N],
        }
    }

    /// [`SecondOrderDual::compose1_owned`]: `phi(self)` from `phi`'s value and first two derivatives.
    #[inline]
    fn compose1_owned(mut self, phi0: S, phi1: S, phi2: S) -> Self {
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

    #[inline]
    fn jet_add(mut self, other: &Self) -> Self {
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] += other.hessian[i][j];
            }
            self.gradient[i] += other.gradient[i];
        }
        self.value += other.value;
        self
    }

    #[inline]
    fn jet_subtract(mut self, other: &Self) -> Self {
        for i in 0..N {
            for j in 0..N {
                self.hessian[i][j] -= other.hessian[i][j];
            }
            self.gradient[i] -= other.gradient[i];
        }
        self.value -= other.value;
        self
    }

    #[inline]
    fn jet_multiply(mut self, other: &Self) -> Self {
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

    #[inline]
    fn jet_divide(mut self, other: &Self) -> Self {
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

    #[inline]
    fn jet_scale(mut self, factor: S) -> Self {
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

    #[inline]
    fn jet_exp(mut self) -> Self {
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

    /// The logarithm of a jet whose value is positive.
    #[inline]
    fn jet_log(mut self) -> Self {
        let sv = self.value;
        // Issue #356: each lane in units of its own power of two where its value's square is not
        // a normal number, as the dynamic carrier's `log`; a lane in units of one is that
        // arithmetic exactly.
        let scale = sv.binary_scale();
        if scale.equals(S::splat(1.0)).all() {
            for i in 0..N {
                for j in 0..N {
                    self.hessian[i][j] =
                        self.hessian[i][j] / sv - self.gradient[i] * self.gradient[j] / (sv * sv);
                }
            }
        } else {
            let unit = sv / scale;
            let unit_squared = unit * unit;
            for i in 0..N {
                for j in 0..N {
                    self.hessian[i][j] = self.hessian[i][j] / sv
                        - (self.gradient[i] / scale) * (self.gradient[j] / scale) / unit_squared;
                }
            }
        }
        for g in self.gradient.iter_mut() {
            *g /= sv;
        }
        self.value = sv.ln();
        self
    }

    // The non-short-circuiting `&` fold of the dynamic carrier: the same predicate, branchless.
    #[inline]
    fn jet_is_finite(&self) -> S::Mask {
        let mut ok = self.value.is_finite();
        for i in 0..N {
            ok = ok.and(self.gradient[i].is_finite());
            for j in 0..N {
                ok = ok.and(self.hessian[i][j].is_finite());
            }
        }
        ok
    }

    /// [`crate::lanes::JetAlgebra::entries_within`]: `None` from a scalar that does not answer,
    /// asked of the value before anything is recorded.
    fn jet_entries_within(&self, bound: f64) -> Option<S::Mask> {
        let mut ok = self.value.within_magnitude(bound)?;
        for i in 0..N {
            ok = ok.and(self.gradient[i].within_magnitude(bound)?);
            for j in 0..N {
                ok = ok.and(self.hessian[i][j].within_magnitude(bound)?);
            }
        }
        Some(ok)
    }

    #[inline]
    fn jet_add_positive_zero(mut self) -> Self {
        let zero = S::splat(0.0);
        self.value += zero;
        for entry in &mut self.gradient {
            *entry += zero;
        }
        for entry in self.hessian.iter_mut().flatten() {
            *entry += zero;
        }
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

    /// The default's answer (the value and gradient exactly zero), read in place: a kernel asks
    /// it of every factor of a matrix product (issue #434).
    fn is_exact_zero(&self) -> bool {
        self.value == 0.0 && self.gradient.iter().all(|g| *g == 0.0)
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
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        (*self).sqrt_owned()
    }

    fn abs(&self) -> Self {
        (*self).abs_owned()
    }

    fn lgamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        (*self).lgamma_owned()
    }

    fn digamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        (*self).digamma_owned()
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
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
        self.jet_is_finite()
    }

    fn entries_within(&self, bound: f64) -> Option<bool> {
        self.jet_entries_within(bound)
    }

    fn derivative_order(&self) -> usize {
        2
    }

    fn has_derivatives(&self) -> bool {
        self.gradient
            .iter()
            .chain(self.hessian.iter().flatten())
            .any(|d| *d != 0.0)
    }

    fn add_owned(self, other: &Self) -> Self {
        self.jet_add(other)
    }

    fn subtract_owned(self, other: &Self) -> Self {
        self.jet_subtract(other)
    }

    fn multiply_owned(self, other: &Self) -> Self {
        self.jet_multiply(other)
    }

    fn divide_owned(self, other: &Self) -> Self {
        self.jet_divide(other)
    }

    fn scale_owned(self, factor: f64) -> Self {
        self.jet_scale(factor)
    }

    fn exp_owned(self) -> Self {
        self.jet_exp()
    }

    fn log_owned(self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(self.jet_log())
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
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn abs_owned(self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1_owned(outer[0], outer[1], outer[2])
    }

    fn lgamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn digamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    fn special_unary_owned(self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                &self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1], outer[2]))
    }

    // A constant's derivatives are zero, so only the value moves (as in the dynamic carrier).
    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.value += c;
        self
    }

    fn is_positive_zero(&self) -> bool {
        crate::is_positive_zero(self.value)
            && self.gradient.iter().copied().all(crate::is_positive_zero)
            && self
                .hessian
                .iter()
                .flatten()
                .copied()
                .all(crate::is_positive_zero)
    }

    fn add_positive_zero_owned(self) -> Self {
        self.jet_add_positive_zero()
    }
}

/// `[sin x, cos x]` with each call kept apart. [`crate::sin_outer`] computes both in one function, and on a platform whose libm has a
/// fused `sincos` the optimizer may merge the pair into it, which on some inputs returns a sine one unit in the last place from the
/// stand-alone `sin` (macOS: `x = 0.6690603093755458`). Whether it merges depends on the inlining context, so a carrier that must
/// reproduce [`ForwardValue`]'s bits takes the stand-alone calls (`black_box` hides that the arguments are equal).
#[inline]
fn sin_cos_apart(x: f64) -> (f64, f64) {
    (math::sin(x), math::cos(std::hint::black_box(x)))
}

/// Value and gradient over exactly `N` coordinates, the first-order sibling of [`SecondOrderFixed`] (issue #256, jet right-hand-side
/// micro-wins): [`ForwardValue`]'s arithmetic with the derivatives in `[f64; N]` on the stack instead of a `Vec<f64>`. The same
/// contract as the second-order carrier: every operation evaluates the floating-point expressions of [`ForwardValue`]'s owned
/// operations in the same order, so a tape walk over this carrier gives `ForwardValue`'s bits (`fixed_first_order_matches_forward_value_bit_for_bit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstOrderFixed<const N: usize, S = f64> {
    pub value: S,
    pub derivatives: [S; N],
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize> FirstOrderFixed<N> {
    /// Copies a dynamic value of width `N`. Panics on any other width (the caller selects `N` from the width).
    pub fn from_forward(value: &ForwardValue) -> Self {
        assert_eq!(
            value.derivatives.len(),
            N,
            "FirstOrderFixed<{N}> width mismatch"
        );
        let mut derivatives = [0.0; N];
        derivatives.copy_from_slice(&value.derivatives);
        Self {
            value: value.value,
            derivatives,
        }
    }

    /// The dynamic value with the same entries.
    pub fn to_forward(&self) -> ForwardValue {
        ForwardValue {
            value: self.value,
            derivatives: self.derivatives.to_vec(),
        }
    }

    /// [`ForwardValue::compose1`]: `phi(self)` from `phi`'s value and first derivative, into a new value (the allocating
    /// `DualNumber` methods use it, as `ForwardValue`'s do, so a transcendental's value comes out of the same
    /// `sin_outer`/`cos_outer` call shape in both carriers).
    fn compose1(&self, phi0: f64, phi1: f64) -> Self {
        let mut derivatives = [0.0; N];
        for i in 0..N {
            derivatives[i] = phi1 * self.derivatives[i];
        }
        Self {
            value: phi0,
            derivatives,
        }
    }

    /// [`ForwardValue::compose1_owned`]: `phi(self)` from `phi`'s value and first derivative.
    fn compose1_owned(mut self, phi0: f64, phi1: f64) -> Self {
        for d in self.derivatives.iter_mut() {
            *d *= phi1;
        }
        self.value = phi0;
        self
    }
}

/// The arithmetic, once for one lane and for several. Each method is the owned operation of
/// [`ForwardValue`] it is named for, in that operation's order.
#[allow(clippy::needless_range_loop)]
impl<const N: usize, S: LaneScalar> FirstOrderFixed<N, S> {
    #[inline]
    fn jet_add(mut self, other: &Self) -> Self {
        for i in 0..N {
            self.derivatives[i] += other.derivatives[i];
        }
        self.value += other.value;
        self
    }

    #[inline]
    fn jet_subtract(mut self, other: &Self) -> Self {
        for i in 0..N {
            self.derivatives[i] -= other.derivatives[i];
        }
        self.value -= other.value;
        self
    }

    #[inline]
    fn jet_multiply(mut self, other: &Self) -> Self {
        let self_value = self.value;
        for i in 0..N {
            self.derivatives[i] =
                self.derivatives[i] * other.value + self_value * other.derivatives[i];
        }
        self.value = self_value * other.value;
        self
    }

    #[inline]
    fn jet_divide(mut self, other: &Self) -> Self {
        let self_value = self.value;
        for i in 0..N {
            self.derivatives[i] = (self.derivatives[i] * other.value
                - self_value * other.derivatives[i])
                / other.value.squared();
        }
        self.value = self_value / other.value;
        self
    }

    #[inline]
    fn jet_scale(mut self, factor: S) -> Self {
        self.value *= factor;
        for d in self.derivatives.iter_mut() {
            *d *= factor;
        }
        self
    }

    #[inline]
    fn jet_exp(mut self) -> Self {
        let value = self.value.exp();
        for d in self.derivatives.iter_mut() {
            *d *= value;
        }
        self.value = value;
        self
    }

    /// The logarithm of a jet whose value is positive.
    #[inline]
    fn jet_log(mut self) -> Self {
        let value = self.value;
        for d in self.derivatives.iter_mut() {
            *d /= value;
        }
        self.value = value.ln();
        self
    }

    // `ForwardValue`'s non-short-circuiting `&` fold, branchless.
    #[inline]
    fn jet_is_finite(&self) -> S::Mask {
        let mut ok = self.value.is_finite();
        for i in 0..N {
            ok = ok.and(self.derivatives[i].is_finite());
        }
        ok
    }

    /// [`crate::lanes::JetAlgebra::entries_within`]: `None` from a scalar that does not answer,
    /// asked of the value before anything is recorded.
    fn jet_entries_within(&self, bound: f64) -> Option<S::Mask> {
        let mut ok = self.value.within_magnitude(bound)?;
        for i in 0..N {
            ok = ok.and(self.derivatives[i].within_magnitude(bound)?);
        }
        Some(ok)
    }

    #[inline]
    fn jet_add_positive_zero(mut self) -> Self {
        let zero = S::splat(0.0);
        self.value += zero;
        for derivative in &mut self.derivatives {
            *derivative += zero;
        }
        self
    }
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize> DualNumber for FirstOrderFixed<N> {
    fn constant(value: f64, dimension: usize) -> Self {
        // Width 0 is the tape walk's placeholder (see `SecondOrderFixed::constant`); any other width must be this one.
        assert!(
            dimension == N || dimension == 0,
            "FirstOrderFixed<{N}> width mismatch (asked for {dimension})"
        );
        Self {
            value,
            derivatives: [0.0; N],
        }
    }

    fn duplicate_into(&self, _buffer: Self) -> Self {
        *self
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.derivatives.to_vec()
    }

    /// The default's answer (the value and gradient exactly zero), read in place (issue #434).
    fn is_exact_zero(&self) -> bool {
        self.value == 0.0 && self.derivatives.iter().all(|d| *d == 0.0)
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
        let (s, c) = sin_cos_apart(self.value);
        self.compose1(s, c)
    }

    fn cos(&self) -> Self {
        let (s, c) = sin_cos_apart(self.value);
        self.compose1(c, -s)
    }

    fn asin(&self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn atan(&self) -> Self {
        let outer = atan_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn sqrt(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn abs(&self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1(outer[0], outer[1])
    }

    fn lgamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn digamma(&self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1(outer[0], outer[1]))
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

    fn is_finite(&self) -> bool {
        self.jet_is_finite()
    }

    fn entries_within(&self, bound: f64) -> Option<bool> {
        self.jet_entries_within(bound)
    }

    fn derivative_order(&self) -> usize {
        1
    }

    fn has_derivatives(&self) -> bool {
        self.derivatives.iter().any(|d| *d != 0.0)
    }

    fn add_owned(self, other: &Self) -> Self {
        self.jet_add(other)
    }

    fn subtract_owned(self, other: &Self) -> Self {
        self.jet_subtract(other)
    }

    fn multiply_owned(self, other: &Self) -> Self {
        self.jet_multiply(other)
    }

    fn divide_owned(self, other: &Self) -> Self {
        self.jet_divide(other)
    }

    fn scale_owned(self, factor: f64) -> Self {
        self.jet_scale(factor)
    }

    fn exp_owned(self) -> Self {
        self.jet_exp()
    }

    fn log_owned(self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(self.jet_log())
    }

    fn sin_owned(self) -> Self {
        let (s, c) = sin_cos_apart(self.value);
        self.compose1_owned(s, c)
    }

    fn cos_owned(self) -> Self {
        let (s, c) = sin_cos_apart(self.value);
        self.compose1_owned(c, -s)
    }

    fn asin_owned(self) -> Result<Self> {
        let outer = asin_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1]))
    }

    fn atan_owned(self) -> Self {
        let outer = atan_outer(self.value);
        self.compose1_owned(outer[0], outer[1])
    }

    fn sqrt_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Sqrt)
        {
            return result;
        }
        let outer = sqrt_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1]))
    }

    fn abs_owned(self) -> Self {
        let outer = abs_outer(self.value);
        self.compose1_owned(outer[0], outer[1])
    }

    fn lgamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Lgamma)
        {
            return result;
        }
        let outer = lgamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1]))
    }

    fn digamma_owned(self) -> Result<Self> {
        if let Some(result) =
            crate::binary_scale::unary_in_binary_units(&self, crate::binary_scale::Unary::Digamma)
        {
            return result;
        }
        let outer = digamma_outer(self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1]))
    }

    fn special_unary_owned(self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = crate::binary_scale::unary_in_binary_units(
                &self,
                crate::binary_scale::Unary::Trigamma,
            ) {
                return result;
            }
        }
        let outer = special_unary_outer(op, self.value)?;
        Ok(self.compose1_owned(outer[0], outer[1]))
    }

    // A constant's derivatives are zero, so only the value moves (as in `ForwardValue`).
    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.value += c;
        self
    }

    fn is_positive_zero(&self) -> bool {
        crate::is_positive_zero(self.value)
            && self
                .derivatives
                .iter()
                .copied()
                .all(crate::is_positive_zero)
    }

    fn add_positive_zero_owned(self) -> Self {
        self.jet_add_positive_zero()
    }
}

/// The recorded carriers' `min` and `max`: `a` where `takes_a`, `b` where `takes_b`, and the
/// average the scalar carriers take at a tie (or a NaN) otherwise, selected and not guarded. A
/// network of `k` rectifiers has up to `2^k` patterns of active units, and a guard on each would
/// make every pattern a program of its own (issue #448); the arms cost less than a guard does.
fn recorded_extremum<T: crate::lanes::JetAlgebra>(
    takes_a: crate::lanes::MaskOf<T>,
    takes_b: crate::lanes::MaskOf<T>,
    a: &T,
    b: &T,
    tie: &T,
) -> T {
    T::select(takes_a, a, &T::select(takes_b, b, tie))
}

/// A `select`'s condition between two recorded values.
fn recorded_comparison(
    comparison: crate::SelectComparison,
    lhs: Recorded,
    rhs: Recorded,
) -> <Recorded as LaneScalar>::Mask {
    match comparison {
        crate::SelectComparison::Eq => lhs.equals(rhs),
        crate::SelectComparison::Gt => rhs.less_than(lhs),
        crate::SelectComparison::Ge => rhs.at_most(lhs),
    }
}

/// The tape's number over a recording (issue #425): the first-order carrier's own operations,
/// recorded.
///
/// What the `f64` carrier decides by reading a value is decided here by a mask of the
/// recording, which guards it: a logarithm's domain, a power's positive base, a `select`, a
/// result that is not finite, the side `min` and `max` take, where a function is defined, and
/// which form a square root or a gamma function takes. A function the carrier composes from a
/// sequence (`asin_outer` and its siblings) is a call of the engine's own function
/// ([`HostFunction`]). Every other read of a value pins it ([`Recorded::pinned`]): the program
/// then holds only where that number is the one recorded, so no program holds a decision it
/// does not guard.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecordedTapeJet<const N: usize>(
    pub(crate) FirstOrderFixed<N, crate::lanes::recorded::Recorded>,
);

use crate::lanes::recorded::{HostFunction, HostTest, OuterRule, Recorded};

impl<const N: usize> RecordedTapeJet<N> {
    /// [`FirstOrderFixed::compose1_owned`]: `phi(self)` from `phi`'s value and first derivative.
    fn compose1(mut self, phi0: Recorded, phi1: Recorded) -> Self {
        for d in self.0.derivatives.iter_mut() {
            *d *= phi1;
        }
        self.0.value = phi0;
        self
    }

    /// `rule` of `self` by the carrier's chain rule, or the rule's own error where it has no
    /// value at `self`.
    fn outer(self, rule: OuterRule) -> Result<Self> {
        let x = self.0.value;
        if !x.host_test(HostTest::Defined(rule)).all() {
            // The rule's own error: the walk reports it, and the recording is refused with it.
            return Err(match rule {
                OuterRule::Asin => crate::asin_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Sqrt => crate::sqrt_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Lgamma => crate::lgamma_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Digamma => crate::digamma_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Special(op) => {
                    crate::special_unary_outer(op, x.recorded_value()).map(|_| ())
                }
                OuterRule::Atan | OuterRule::Abs => Ok(()),
            }
            .expect_err("a rule with no value at a point reports why"));
        }
        Ok(self.compose1(
            x.host(HostFunction::Outer { rule, order: 0 }),
            x.host(HostFunction::Outer { rule, order: 1 }),
        ))
    }

    /// A gamma function: by the carrier's rule above the margin, and below it by the
    /// recurrence of [`crate::binary_scale::unary_in_binary_units`], which reads the value and
    /// so pins it.
    fn gamma(self, rule: OuterRule, unary: crate::binary_scale::Unary) -> Result<Self> {
        if self.0.value.host_test(HostTest::BelowMargin).all() {
            return crate::binary_scale::unary_in_binary_units(&self, unary)
                .expect("below the margin a gamma function is taken in binary units");
        }
        self.outer(rule)
    }
}

impl<const N: usize> DualNumber for RecordedTapeJet<N> {
    fn constant(value: f64, dimension: usize) -> Self {
        assert!(
            dimension == N || dimension == 0,
            "FirstOrderFixed<{N}> width mismatch (asked for {dimension})"
        );
        Self(FirstOrderFixed {
            value: LaneScalar::splat(value),
            derivatives: [LaneScalar::splat(0.0); N],
        })
    }

    fn duplicate_into(&self, _buffer: Self) -> Self {
        *self
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.0.derivatives.iter().map(|d| d.pinned()).collect()
    }

    fn value(&self) -> f64 {
        self.0.value.pinned()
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
        let x = self.0.value;
        self.compose1(x.host(HostFunction::Sin), x.host(HostFunction::Cos))
    }

    fn cos(&self) -> Self {
        let x = self.0.value;
        let sine = x.host(HostFunction::Sin);
        self.compose1(x.host(HostFunction::Cos), -sine)
    }

    fn asin(&self) -> Result<Self> {
        self.outer(OuterRule::Asin)
    }

    fn atan(&self) -> Self {
        self.outer(OuterRule::Atan)
            .expect("atan has a value everywhere")
    }

    fn sqrt(&self) -> Result<Self> {
        if !self.0.value.host_test(HostTest::EvenBinaryScaleIsOne).all() {
            return crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Sqrt,
            )
            .expect("outside the margin a square root is taken in binary units");
        }
        self.outer(OuterRule::Sqrt)
    }

    fn abs(&self) -> Self {
        self.outer(OuterRule::Abs)
            .expect("abs has a value everywhere")
    }

    fn lgamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Lgamma, crate::binary_scale::Unary::Lgamma)
    }

    fn digamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Digamma, crate::binary_scale::Unary::Digamma)
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            return self.gamma(OuterRule::Special(op), crate::binary_scale::Unary::Trigamma);
        }
        self.outer(OuterRule::Special(op))
    }

    fn min(&self, other: &Self) -> Self {
        Self(recorded_extremum(
            self.0.value.less_than(other.0.value),
            other.0.value.less_than(self.0.value),
            &self.0,
            &other.0,
            &self.add(other).scale(0.5).0,
        ))
    }

    fn max(&self, other: &Self) -> Self {
        Self(recorded_extremum(
            other.0.value.less_than(self.0.value),
            self.0.value.less_than(other.0.value),
            &self.0,
            &other.0,
            &self.add(other).scale(0.5).0,
        ))
    }

    fn magnitude_exceeds(&self, other: &Self) -> bool {
        self.0.value.magnitude_exceeds(other.0.value)
    }

    fn negligible_pivot(&self, entries: &[Self], tolerance: f64) -> bool {
        self.0
            .value
            .negligible_pivot(entries.iter().map(|entry| entry.0.value), tolerance)
    }

    fn is_finite(&self) -> bool {
        self.0.jet_is_finite().all()
    }

    fn derivative_order(&self) -> usize {
        1
    }

    fn has_derivatives(&self) -> bool {
        let zero: Recorded = LaneScalar::splat(0.0);
        let mut none = <Recorded as LaneScalar>::Mask::splat(true);
        for derivative in self.0.derivatives {
            none = none.and(derivative.equals(zero));
        }
        !none.all()
    }

    fn add_owned(self, other: &Self) -> Self {
        Self(self.0.jet_add(&other.0))
    }

    fn subtract_owned(self, other: &Self) -> Self {
        Self(self.0.jet_subtract(&other.0))
    }

    fn multiply_owned(self, other: &Self) -> Self {
        Self(self.0.jet_multiply(&other.0))
    }

    fn divide_owned(self, other: &Self) -> Self {
        Self(self.0.jet_divide(&other.0))
    }

    fn scale_owned(self, factor: f64) -> Self {
        Self(self.0.jet_scale(LaneScalar::splat(factor)))
    }

    fn exp_owned(self) -> Self {
        Self(self.0.jet_exp())
    }

    fn log_owned(self) -> Result<Self> {
        if self.0.value.at_most(LaneScalar::splat(0.0)).all() {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(Self(self.0.jet_log()))
    }

    // `pow_dual`'s first branch, the base positive, on a guard that the base is positive. Its
    // others read the operands, and so pin them.
    fn pow_owned(self, exponent: Self) -> Result<Self> {
        let zero: Recorded = LaneScalar::splat(0.0);
        if zero.less_than(self.0.value).all() {
            return Ok(exponent.multiply_owned(&self.log()?).exp_owned());
        }
        crate::pow_dual(self, exponent)
    }

    fn comparison_holds(comparison: crate::SelectComparison, lhs: &Self, rhs: &Self) -> bool {
        recorded_comparison(comparison, lhs.0.value, rhs.0.value).all()
    }

    fn selects_arms() -> bool {
        true
    }

    fn select_arm(
        comparison: crate::SelectComparison,
        lhs: &Self,
        rhs: &Self,
        then: &Self,
        otherwise: &Self,
    ) -> Self {
        let holds = recorded_comparison(comparison, lhs.0.value, rhs.0.value);
        Self(crate::lanes::JetAlgebra::select(
            holds,
            &then.0,
            &otherwise.0,
        ))
    }

    fn magnitude_at_least(&self, bound: f64) -> bool {
        let bound: Recorded = LaneScalar::splat(bound);
        bound.at_most(self.0.value.abs()).all()
    }

    // A constant's derivatives are zero, so only the value moves (as in `ForwardValue`).
    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.0.value += LaneScalar::splat(c);
        self
    }

    fn is_positive_zero(&self) -> bool {
        let mut all = self.0.value.is_positive_zero();
        for derivative in self.0.derivatives {
            all = all.and(derivative.is_positive_zero());
        }
        all.all()
    }

    fn add_positive_zero_owned(self) -> Self {
        Self(self.0.jet_add_positive_zero())
    }
}

/// [`RecordedTapeJet`]'s second-order sibling (issue #425): [`SecondOrderFixed`]'s own
/// operations over recorded numbers, each decision the `f64` carrier makes by reading a value
/// guarded or pinned as there.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RecordedSecondOrderTapeJet<const N: usize>(
    pub(crate) SecondOrderFixed<N, crate::lanes::recorded::Recorded>,
);

impl<const N: usize> RecordedSecondOrderTapeJet<N> {
    /// `scale` by a number of the recording (a fused call's weight).
    pub(crate) fn scaled(&self, factor: Recorded) -> Self {
        Self(self.0.jet_scale(factor))
    }

    /// `constant` of a number of the recording.
    pub(crate) fn lifted(value: Recorded) -> Self {
        Self(SecondOrderFixed::zero_value(value))
    }

    /// `rule` of `self` by the carrier's chain rule, or the rule's own error where it has no
    /// value at `self`.
    fn outer(self, rule: OuterRule) -> Result<Self> {
        let x = self.0.value;
        if !x.host_test(HostTest::Defined(rule)).all() {
            return Err(match rule {
                OuterRule::Asin => crate::asin_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Sqrt => crate::sqrt_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Lgamma => crate::lgamma_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Digamma => crate::digamma_outer(x.recorded_value()).map(|_| ()),
                OuterRule::Special(op) => {
                    crate::special_unary_outer(op, x.recorded_value()).map(|_| ())
                }
                OuterRule::Atan | OuterRule::Abs => Ok(()),
            }
            .expect_err("a rule with no value at a point reports why"));
        }
        Ok(Self(self.0.compose1_owned(
            x.host(HostFunction::Outer { rule, order: 0 }),
            x.host(HostFunction::Outer { rule, order: 1 }),
            x.host(HostFunction::Outer { rule, order: 2 }),
        )))
    }

    /// A gamma function, as [`RecordedTapeJet::gamma`].
    fn gamma(self, rule: OuterRule, unary: crate::binary_scale::Unary) -> Result<Self> {
        if self.0.value.host_test(HostTest::BelowMargin).all() {
            return crate::binary_scale::unary_in_binary_units(&self, unary)
                .expect("below the margin a gamma function is taken in binary units");
        }
        self.outer(rule)
    }
}

impl<const N: usize> DualNumber for RecordedSecondOrderTapeJet<N> {
    fn constant(value: f64, dimension: usize) -> Self {
        assert!(
            dimension == N || dimension == 0,
            "SecondOrderFixed<{N}> width mismatch (asked for {dimension})"
        );
        Self(SecondOrderFixed::zero_value(LaneScalar::splat(value)))
    }

    fn duplicate_into(&self, _buffer: Self) -> Self {
        *self
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.0.gradient.iter().map(|d| d.pinned()).collect()
    }

    fn value(&self) -> f64 {
        self.0.value.pinned()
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

    // `sin_outer` and `cos_outer`'s sequences; a tape that reads either is never made a program
    // (the `f64` carrier may take the pair from one fused call).
    fn sin(&self) -> Self {
        let x = self.0.value;
        let sine = x.host(HostFunction::Sin);
        Self(
            self.0
                .compose1_owned(sine, x.host(HostFunction::Cos), -sine),
        )
    }

    fn cos(&self) -> Self {
        let x = self.0.value;
        let cosine = x.host(HostFunction::Cos);
        Self(
            self.0
                .compose1_owned(cosine, -x.host(HostFunction::Sin), -cosine),
        )
    }

    fn asin(&self) -> Result<Self> {
        self.outer(OuterRule::Asin)
    }

    fn atan(&self) -> Self {
        self.outer(OuterRule::Atan)
            .expect("atan has a value everywhere")
    }

    fn sqrt(&self) -> Result<Self> {
        if !self.0.value.host_test(HostTest::EvenBinaryScaleIsOne).all() {
            return crate::binary_scale::unary_in_binary_units(
                self,
                crate::binary_scale::Unary::Sqrt,
            )
            .expect("outside the margin a square root is taken in binary units");
        }
        self.outer(OuterRule::Sqrt)
    }

    fn abs(&self) -> Self {
        self.outer(OuterRule::Abs)
            .expect("abs has a value everywhere")
    }

    fn lgamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Lgamma, crate::binary_scale::Unary::Lgamma)
    }

    fn digamma(&self) -> Result<Self> {
        self.gamma(OuterRule::Digamma, crate::binary_scale::Unary::Digamma)
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            return self.gamma(OuterRule::Special(op), crate::binary_scale::Unary::Trigamma);
        }
        self.outer(OuterRule::Special(op))
    }

    fn min(&self, other: &Self) -> Self {
        Self(recorded_extremum(
            self.0.value.less_than(other.0.value),
            other.0.value.less_than(self.0.value),
            &self.0,
            &other.0,
            &self.add(other).scale(0.5).0,
        ))
    }

    fn max(&self, other: &Self) -> Self {
        Self(recorded_extremum(
            other.0.value.less_than(self.0.value),
            self.0.value.less_than(other.0.value),
            &self.0,
            &other.0,
            &self.add(other).scale(0.5).0,
        ))
    }

    fn magnitude_exceeds(&self, other: &Self) -> bool {
        self.0.value.magnitude_exceeds(other.0.value)
    }

    fn negligible_pivot(&self, entries: &[Self], tolerance: f64) -> bool {
        self.0
            .value
            .negligible_pivot(entries.iter().map(|entry| entry.0.value), tolerance)
    }

    fn is_finite(&self) -> bool {
        self.0.jet_is_finite().all()
    }

    fn derivative_order(&self) -> usize {
        2
    }

    fn has_derivatives(&self) -> bool {
        let zero: Recorded = LaneScalar::splat(0.0);
        let mut none = <Recorded as LaneScalar>::Mask::splat(true);
        for derivative in self
            .0
            .gradient
            .iter()
            .chain(self.0.hessian.iter().flatten())
        {
            none = none.and(derivative.equals(zero));
        }
        !none.all()
    }

    fn add_owned(self, other: &Self) -> Self {
        Self(self.0.jet_add(&other.0))
    }

    fn subtract_owned(self, other: &Self) -> Self {
        Self(self.0.jet_subtract(&other.0))
    }

    fn multiply_owned(self, other: &Self) -> Self {
        Self(self.0.jet_multiply(&other.0))
    }

    fn divide_owned(self, other: &Self) -> Self {
        Self(self.0.jet_divide(&other.0))
    }

    fn scale_owned(self, factor: f64) -> Self {
        Self(self.0.jet_scale(LaneScalar::splat(factor)))
    }

    fn exp_owned(self) -> Self {
        Self(self.0.jet_exp())
    }

    fn log_owned(self) -> Result<Self> {
        if self.0.value.at_most(LaneScalar::splat(0.0)).all() {
            return Err(crate::log_of_a_non_positive_value());
        }
        Ok(Self(self.0.jet_log()))
    }

    // As [`RecordedTapeJet::pow_owned`].
    fn pow_owned(self, exponent: Self) -> Result<Self> {
        let zero: Recorded = LaneScalar::splat(0.0);
        if zero.less_than(self.0.value).all() {
            return Ok(exponent.multiply_owned(&self.log()?).exp_owned());
        }
        crate::pow_dual(self, exponent)
    }

    fn comparison_holds(comparison: crate::SelectComparison, lhs: &Self, rhs: &Self) -> bool {
        recorded_comparison(comparison, lhs.0.value, rhs.0.value).all()
    }

    fn selects_arms() -> bool {
        true
    }

    fn select_arm(
        comparison: crate::SelectComparison,
        lhs: &Self,
        rhs: &Self,
        then: &Self,
        otherwise: &Self,
    ) -> Self {
        let holds = recorded_comparison(comparison, lhs.0.value, rhs.0.value);
        Self(crate::lanes::JetAlgebra::select(
            holds,
            &then.0,
            &otherwise.0,
        ))
    }

    fn magnitude_at_least(&self, bound: f64) -> bool {
        let bound: Recorded = LaneScalar::splat(bound);
        bound.at_most(self.0.value.abs()).all()
    }

    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.0.value += LaneScalar::splat(c);
        self
    }

    fn is_positive_zero(&self) -> bool {
        let mut all = self.0.value.is_positive_zero();
        for derivative in self
            .0
            .gradient
            .iter()
            .chain(self.0.hessian.iter().flatten())
        {
            all = all.and(derivative.is_positive_zero());
        }
        all.all()
    }

    fn add_positive_zero_owned(self) -> Self {
        Self(self.0.jet_add_positive_zero())
    }
}

/// The lane forms of the two carriers: `L` evaluations side by side, each lane the scalar
/// carrier's arithmetic (`lanes_match_the_scalar_carrier_bit_for_bit`).
macro_rules! lane_carrier {
    ($carrier:ident, $doc:literal) => {
        impl<const N: usize, const L: usize> $carrier<N, F64x<L>> {
            #[doc = $doc]
            pub fn from_lanes(lane: impl Fn(usize) -> $carrier<N>) -> Self {
                let lanes: [$carrier<N>; L] = std::array::from_fn(lane);
                Self::gather(&lanes)
            }
        }

        impl<const N: usize, const L: usize> crate::lanes::LaneCarrier for $carrier<N, F64x<L>> {
            type One = $carrier<N>;

            fn from_lanes(lane: impl Fn(usize) -> $carrier<N>) -> Self {
                Self::from_lanes(lane)
            }

            fn lane(&self, lane: usize) -> $carrier<N> {
                self.lane(lane)
            }
        }

        impl<const N: usize, const L: usize> crate::lanes::Laned<L> for $carrier<N> {
            type Lanes = $carrier<N, F64x<L>>;
        }
    };
}

/// [`JetAlgebra`](crate::lanes::JetAlgebra) for a fixed-width carrier over a scalar that is not `f64`: the lane form
/// (`F64x`) and the recording form (`Recorded`, issue #425). One body, so the two are the same
/// operations in the same order.
macro_rules! jet_algebra {
    ($carrier:ident, [$($generics:tt)*], $scalar:ty) => {
        impl<const N: usize, $($generics)*> crate::lanes::JetAlgebra for $carrier<N, $scalar> {
            type Scalar = $scalar;

            #[inline]
            fn constant(value: f64, dimension: usize) -> Self {
                <Self as crate::lanes::JetAlgebra>::from_value(<$scalar as LaneScalar>::splat(value), dimension)
            }

            #[inline]
            fn from_value(value: $scalar, dimension: usize) -> Self {
                // Width 0 is "no width asserted", as for the scalar carrier.
                assert!(
                    dimension == N || dimension == 0,
                    concat!(stringify!($carrier), "<{}> width mismatch (asked for {})"),
                    N,
                    dimension
                );
                Self::zero_derivatives(value)
            }

            #[inline]
            fn value(&self) -> $scalar {
                self.value
            }

            #[inline]
            fn dimension(&self) -> usize {
                N
            }

            #[inline]
            fn add(&self, other: &Self) -> Self {
                (*self).jet_add(other)
            }

            #[inline]
            fn subtract(&self, other: &Self) -> Self {
                (*self).jet_subtract(other)
            }

            #[inline]
            fn multiply(&self, other: &Self) -> Self {
                (*self).jet_multiply(other)
            }

            #[inline]
            fn divide(&self, other: &Self) -> Self {
                (*self).jet_divide(other)
            }

            #[inline]
            fn scale(&self, factor: f64) -> Self {
                (*self).jet_scale(<$scalar as LaneScalar>::splat(factor))
            }

            #[inline]
            fn scale_by(&self, factor: $scalar) -> Self {
                (*self).jet_scale(factor)
            }

            #[inline]
            fn exp(&self) -> Self {
                (*self).jet_exp()
            }

            #[inline]
            fn log(&self) -> (Self, <$scalar as LaneScalar>::Mask) {
                ((*self).jet_log(), self.value.at_most(<$scalar as LaneScalar>::splat(0.0)))
            }

            #[inline]
            fn add_owned(self, other: &Self) -> Self {
                self.jet_add(other)
            }

            #[inline]
            fn subtract_owned(self, other: &Self) -> Self {
                self.jet_subtract(other)
            }

            #[inline]
            fn multiply_owned(self, other: &Self) -> Self {
                self.jet_multiply(other)
            }

            #[inline]
            fn divide_owned(self, other: &Self) -> Self {
                self.jet_divide(other)
            }

            #[inline]
            fn scale_owned(self, factor: f64) -> Self {
                self.jet_scale(<$scalar as LaneScalar>::splat(factor))
            }

            #[inline]
            fn scale_by_owned(self, factor: $scalar) -> Self {
                self.jet_scale(factor)
            }

            #[inline]
            fn exp_owned(self) -> Self {
                self.jet_exp()
            }

            #[inline]
            fn is_finite(&self) -> <$scalar as LaneScalar>::Mask {
                self.jet_is_finite()
            }

            #[inline]
            fn is_exact_zero(&self) -> <$scalar as LaneScalar>::Mask {
                self.jet_is_exact_zero()
            }

            #[inline]
            fn entries_within(&self, bound: f64) -> Option<<$scalar as LaneScalar>::Mask> {
                self.jet_entries_within(bound)
            }

            #[inline]
            fn is_positive_zero(&self) -> <$scalar as LaneScalar>::Mask {
                self.jet_is_positive_zero()
            }

            #[inline]
            fn add_positive_zero_owned(self) -> Self {
                self.jet_add_positive_zero()
            }

            #[inline]
            fn select(mask: <$scalar as LaneScalar>::Mask, when_set: &Self, otherwise: &Self) -> Self {
                Self::jet_select(mask, when_set, otherwise)
            }
        }
    };
}

lane_carrier!(
    SecondOrderFixed,
    "`L` scalar jets side by side: lane `l` of every entry is that entry of `lane(l)`."
);
lane_carrier!(
    FirstOrderFixed,
    "`L` scalar values side by side: lane `l` of every entry is that entry of `lane(l)`."
);
jet_algebra!(SecondOrderFixed, [const L: usize], F64x<L>);
jet_algebra!(FirstOrderFixed, [const L: usize], F64x<L>);
jet_algebra!(SecondOrderFixed, [], crate::lanes::recorded::Recorded);
jet_algebra!(FirstOrderFixed, [], crate::lanes::recorded::Recorded);

#[allow(clippy::needless_range_loop)]
impl<const N: usize, S: LaneScalar> SecondOrderFixed<N, S> {
    fn zero_derivatives(value: S) -> Self {
        Self::zero_value(value)
    }

    /// The value and the gradient, as `DualNumber::is_exact_zero` asks of the scalar carrier.
    fn jet_is_exact_zero(&self) -> S::Mask {
        let zero = S::splat(0.0);
        (0..N).fold(self.value.equals(zero), |lanes, i| {
            lanes.and(self.gradient[i].equals(zero))
        })
    }

    fn jet_is_positive_zero(&self) -> S::Mask {
        let mut zero = self.value.is_positive_zero();
        for i in 0..N {
            zero = zero.and(self.gradient[i].is_positive_zero());
            for j in 0..N {
                zero = zero.and(self.hessian[i][j].is_positive_zero());
            }
        }
        zero
    }

    fn jet_select(mask: S::Mask, when_set: &Self, otherwise: &Self) -> Self {
        let mut out = Self::zero_value(S::select(mask, when_set.value, otherwise.value));
        for i in 0..N {
            out.gradient[i] = S::select(mask, when_set.gradient[i], otherwise.gradient[i]);
            for j in 0..N {
                out.hessian[i][j] =
                    S::select(mask, when_set.hessian[i][j], otherwise.hessian[i][j]);
            }
        }
        out
    }
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize, const L: usize> SecondOrderFixed<N, F64x<L>> {
    fn gather(lanes: &[SecondOrderFixed<N>; L]) -> Self {
        let mut out = Self::zero_value(F64x::from_lanes(|lane| lanes[lane].value));
        for i in 0..N {
            out.gradient[i] = F64x::from_lanes(|lane| lanes[lane].gradient[i]);
            for j in 0..N {
                out.hessian[i][j] = F64x::from_lanes(|lane| lanes[lane].hessian[i][j]);
            }
        }
        out
    }

    /// The scalar jet in lane `lane`.
    pub fn lane(&self, lane: usize) -> SecondOrderFixed<N> {
        let mut out = SecondOrderFixed::<N>::zero_value(self.value.lane(lane));
        for i in 0..N {
            out.gradient[i] = self.gradient[i].lane(lane);
            for j in 0..N {
                out.hessian[i][j] = self.hessian[i][j].lane(lane);
            }
        }
        out
    }
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize, S: LaneScalar> FirstOrderFixed<N, S> {
    fn zero_derivatives(value: S) -> Self {
        Self {
            value,
            derivatives: [S::splat(0.0); N],
        }
    }

    /// The value and the derivatives, as `DualNumber::is_exact_zero` asks of the scalar carrier.
    fn jet_is_exact_zero(&self) -> S::Mask {
        let zero = S::splat(0.0);
        (0..N).fold(self.value.equals(zero), |lanes, i| {
            lanes.and(self.derivatives[i].equals(zero))
        })
    }

    fn jet_is_positive_zero(&self) -> S::Mask {
        let mut zero = self.value.is_positive_zero();
        for i in 0..N {
            zero = zero.and(self.derivatives[i].is_positive_zero());
        }
        zero
    }

    fn jet_select(mask: S::Mask, when_set: &Self, otherwise: &Self) -> Self {
        let mut out = Self::zero_derivatives(S::select(mask, when_set.value, otherwise.value));
        for i in 0..N {
            out.derivatives[i] = S::select(mask, when_set.derivatives[i], otherwise.derivatives[i]);
        }
        out
    }
}

#[allow(clippy::needless_range_loop)]
impl<const N: usize, const L: usize> FirstOrderFixed<N, F64x<L>> {
    fn gather(lanes: &[FirstOrderFixed<N>; L]) -> Self {
        let mut out = Self::zero_derivatives(F64x::from_lanes(|lane| lanes[lane].value));
        for i in 0..N {
            out.derivatives[i] = F64x::from_lanes(|lane| lanes[lane].derivatives[i]);
        }
        out
    }

    /// The scalar value in lane `lane`.
    pub fn lane(&self, lane: usize) -> FirstOrderFixed<N> {
        let mut derivatives = [0.0; N];
        for i in 0..N {
            derivatives[i] = self.derivatives[i].lane(lane);
        }
        FirstOrderFixed {
            value: self.value.lane(lane),
            derivatives,
        }
    }
}

/// A fixed-width carrier as its entries in a fixed order: the value, then the first-order
/// entries, then (second order) the Hessian by rows, both triangles.
///
/// It is how a carrier crosses into and out of a flat scalar program (issue #425): the program's
/// inputs and outputs are entries, and a carrier rebuilt from the entries a carrier wrote is that
/// carrier, entry for entry.
pub trait FlatCarrier<S: LaneScalar>: Sized {
    /// How many entries the carrier holds.
    const ENTRIES: usize;
    /// The carrier whose entries are the first [`Self::ENTRIES`] of `entries`.
    fn from_entries(entries: &[S]) -> Self;
    /// Appends the carrier's entries to `entries`.
    fn push_entries(&self, entries: &mut Vec<S>);
}

impl<const N: usize, S: LaneScalar> FlatCarrier<S> for FirstOrderFixed<N, S> {
    const ENTRIES: usize = 1 + N;

    fn from_entries(entries: &[S]) -> Self {
        Self {
            value: entries[0],
            derivatives: std::array::from_fn(|i| entries[1 + i]),
        }
    }

    fn push_entries(&self, entries: &mut Vec<S>) {
        entries.push(self.value);
        entries.extend_from_slice(&self.derivatives);
    }
}

impl<const N: usize, S: LaneScalar> FlatCarrier<S> for SecondOrderFixed<N, S> {
    const ENTRIES: usize = 1 + N + N * N;

    fn from_entries(entries: &[S]) -> Self {
        Self {
            value: entries[0],
            gradient: std::array::from_fn(|i| entries[1 + i]),
            hessian: std::array::from_fn(|i| std::array::from_fn(|j| entries[1 + N + i * N + j])),
        }
    }

    fn push_entries(&self, entries: &mut Vec<S>) {
        entries.push(self.value);
        entries.extend_from_slice(&self.gradient);
        for row in &self.hessian {
            entries.extend_from_slice(row);
        }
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

    fn forward_jet(stream: &mut Stream, n: usize, lo: f64, hi: f64) -> ForwardValue {
        ForwardValue {
            value: stream.next(lo, hi),
            derivatives: (0..n).map(|_| stream.next(-2.0, 2.0)).collect(),
        }
    }

    fn forward_bits(value: &ForwardValue) -> Vec<u64> {
        let mut out = vec![value.value.to_bits()];
        out.extend(value.derivatives.iter().map(|d| d.to_bits()));
        out
    }

    fn agree_first<const N: usize>(label: &str, fixed: FirstOrderFixed<N>, dynamic: &ForwardValue) {
        assert_eq!(
            forward_bits(&fixed.to_forward()),
            forward_bits(dynamic),
            "{label} differs bitwise at N = {N}"
        );
    }

    fn agree_first_result<const N: usize>(
        label: &str,
        fixed: Result<FirstOrderFixed<N>>,
        dynamic: Result<ForwardValue>,
    ) {
        match (fixed, dynamic) {
            (Ok(f), Ok(d)) => agree_first(label, f, &d),
            (Err(f), Err(d)) => assert_eq!(f.to_string(), d.to_string(), "{label} error text"),
            (f, d) => panic!("{label}: fixed {:?} vs dynamic {:?}", f.is_ok(), d.is_ok()),
        }
    }

    fn every_first_order_operation_matches<const N: usize>() {
        let mut stream = Stream(0x2545_f491_4f6c_dd1d ^ N as u64);
        for _ in 0..200 {
            let a = forward_jet(&mut stream, N, 0.2, 3.0);
            let b = forward_jet(&mut stream, N, 0.2, 3.0);
            let (fa, fb) = (
                FirstOrderFixed::<N>::from_forward(&a),
                FirstOrderFixed::<N>::from_forward(&b),
            );
            agree_first("round trip", fa, &a);
            agree_first("add", fa.add(&fb), &a.add(&b));
            agree_first("add_owned", fa.add_owned(&fb), &a.clone().add_owned(&b));
            agree_first("subtract", fa.subtract(&fb), &a.subtract(&b));
            agree_first(
                "subtract_owned",
                fa.subtract_owned(&fb),
                &a.clone().subtract_owned(&b),
            );
            agree_first("multiply", fa.multiply(&fb), &a.multiply(&b));
            agree_first(
                "multiply_owned",
                fa.multiply_owned(&fb),
                &a.clone().multiply_owned(&b),
            );
            agree_first("divide", fa.divide(&fb), &a.divide(&b));
            agree_first(
                "divide_owned",
                fa.divide_owned(&fb),
                &a.clone().divide_owned(&b),
            );
            agree_first("scale", fa.scale(-1.7), &a.scale(-1.7));
            agree_first(
                "scale_owned",
                fa.scale_owned(-1.7),
                &a.clone().scale_owned(-1.7),
            );
            agree_first("exp", fa.exp(), &a.exp());
            agree_first("exp_owned", fa.exp_owned(), &a.clone().exp_owned());
            agree_first_result("log", fa.log(), a.log());
            agree_first_result("log_owned", fa.log_owned(), a.clone().log_owned());
            agree_first("sin", fa.sin(), &a.sin());
            agree_first("cos_owned", fa.cos_owned(), &a.clone().cos_owned());
            agree_first("sin_owned", fa.sin_owned(), &a.clone().sin_owned());
            agree_first("cos", fa.cos(), &a.cos());
            agree_first("atan", fa.atan(), &a.atan());
            agree_first("abs", fa.abs(), &a.abs());
            agree_first_result("asin", fa.asin(), a.asin());
            agree_first_result("sqrt", fa.sqrt(), a.sqrt());
            agree_first_result("lgamma", fa.lgamma(), a.lgamma());
            agree_first_result(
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
                agree_first_result("special_unary", fa.special_unary(op), a.special_unary(op));
                agree_first_result(
                    "special_unary_owned",
                    fa.special_unary_owned(op),
                    a.clone().special_unary_owned(op),
                );
            }
            agree_first("min", fa.min(&fb), &a.min(&b));
            agree_first("max", fa.max(&fb), &a.max(&b));
            agree_first("min tie", fa.min(&fa), &a.min(&a));
            agree_first("max tie", fa.max(&fa), &a.max(&a));
            agree_first(
                "add_scalar_owned",
                fa.add_scalar_owned(0.75),
                &a.clone().add_scalar_owned(0.75),
            );
            let outside = forward_jet(&mut stream, N, -3.0, -1.5);
            let fo = FirstOrderFixed::<N>::from_forward(&outside);
            agree_first_result("log outside", fo.log(), outside.log());
            agree_first_result("sqrt outside", fo.sqrt(), outside.sqrt());
            agree_first_result("asin outside", fo.asin(), outside.asin());
            agree_first_result("lgamma outside", fo.lgamma(), outside.lgamma());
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
            agree_first("chain", chain_fixed, &chain_dynamic);
            agree_first("duplicate_into", fa.duplicate_into(fb), &a);
            assert_eq!(
                FirstOrderFixed::<N>::constant_into(2.5, N, fb).to_forward(),
                ForwardValue::constant(2.5, N)
            );
        }
    }

    #[test]
    fn fixed_first_order_matches_forward_value_bit_for_bit() {
        every_first_order_operation_matches::<1>();
        every_first_order_operation_matches::<2>();
        every_first_order_operation_matches::<3>();
        every_first_order_operation_matches::<6>();
        every_first_order_operation_matches::<8>();
        every_first_order_operation_matches::<10>();
    }

    #[test]
    fn fixed_first_order_is_finite_flags_a_bad_value_or_derivative() {
        let good = FirstOrderFixed::<3>::constant(1.0, 3);
        assert!(good.is_finite());
        let mut bad = good;
        bad.value = f64::NAN;
        assert!(!bad.is_finite());
        let mut bad = good;
        bad.derivatives[2] = f64::INFINITY;
        assert!(!bad.is_finite());
    }

    #[test]
    #[should_panic(expected = "width mismatch")]
    fn a_fixed_first_order_value_refuses_another_width() {
        let _ = FirstOrderFixed::<3>::constant(1.0, 4);
    }
}
