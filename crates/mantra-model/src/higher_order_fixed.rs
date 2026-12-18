//! A third- or fourth-order jet over a number of coordinates fixed at compile time, every slot
//! retained (issue #434).
//!
//! [`HigherOrderDual`] sizes and grades its tensors at run time: every operation allocates its
//! result and ranks each slot it reads. The factored joint pass (`mantra-engine`'s
//! `factored_joint`) runs a kernel over its `M` individual values as coordinates of their own,
//! dense, a handful of them: `HigherOrderFixed<M, P3, P4>` holds that jet in arrays, `Copy` and on
//! the stack, with the slots each rule reads worked out at compile time. It is the shape a
//! compiled or device program of the same pass takes: straight-line arithmetic over a fixed
//! layout, with no decision that depends on a value but those the rules' binary units make.
//!
//! `P3` is the number of order-3 slots, `M (M + 1) (M + 2) / 6`, and `P4` the number of order-4
//! slots, `M (M + 1) (M + 2) (M + 3) / 24`, or `0` for a third-order jet; a const assertion holds
//! both (Rust cannot yet derive an array length from `M`). Slots are the nondecreasing index
//! tuples in lexicographic order. The Hessian is stored whole, both triangles written alike.
//!
//! The rules are the calculus [`HigherOrderDual`] computes, each in a fixed order of its own: the
//! product by Leibniz, the quotient by solving the product for the quotient's slots from the
//! lowest order up (no power of the divisor is formed), and every unary function by Faà di
//! Bruno's formula over its derivatives at the value (the closed forms `HigherOrderDual` reads,
//! in the same binary units). The same derivatives, not the same bits: what this carrier
//! computes is held to `HigherOrderDual` to rounding by the tests below.

use mantra_types::math;

use crate::higher_order_dual::log_outer;
use crate::lanes::LaneScalar;
use crate::{
    abs_outer, asin_outer, atan_outer, cos_outer, digamma_outer, lgamma_outer, sin_outer,
    special_unary_outer, sqrt_outer, DualNumber, Grading, HigherOrderDual, Result, SpecialUnary,
};

/// Value and derivatives through order 3 (`P4 == 0`) or 4 over exactly `M` coordinates; see the
/// module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HigherOrderFixed<const M: usize, const P3: usize, const P4: usize, S = f64> {
    pub value: S,
    pub d1: [S; M],
    /// `d2[i][j]`, both triangles.
    pub d2: [[S; M]; M],
    /// The order-3 slots in lexicographic order of `i <= j <= k`.
    pub d3: [S; P3],
    /// The order-4 slots in lexicographic order of `i <= j <= k <= l`; empty at third order.
    pub d4: [S; P4],
}

/// The position of the nondecreasing triple `(i, j, k)` among the order-3 slots of `m`
/// coordinates.
const fn rank3(m: usize, i: usize, j: usize, k: usize) -> usize {
    let mut rank = 0;
    let mut a = 0;
    while a < i {
        let n = m - a;
        rank += n * (n + 1) / 2;
        a += 1;
    }
    let mut b = i;
    while b < j {
        rank += m - b;
        b += 1;
    }
    rank + (k - j)
}

/// The position of the nondecreasing quadruple `(i, j, k, l)` among the order-4 slots of `m`
/// coordinates: the quadruples that start below `i`, then the triple `(j, k, l)` among those of
/// the coordinates from `i` on.
const fn rank4(m: usize, i: usize, j: usize, k: usize, l: usize) -> usize {
    let mut rank = 0;
    let mut a = 0;
    while a < i {
        let n = m - a;
        rank += n * (n + 1) * (n + 2) / 6;
        a += 1;
    }
    rank + rank3(m - i, j - i, k - i, l - i)
}

/// Where each order-3 and order-4 slot of `M` coordinates lies among those of `U >= M`
/// coordinates whose first `M` they are.
#[allow(clippy::type_complexity)]
const fn widening<const M: usize, const P3: usize, const P4: usize, const U: usize>(
) -> ([usize; P3], [usize; P4]) {
    let mut d3 = [0; P3];
    let mut d4 = [0; P4];
    let mut s3 = 0;
    let mut s4 = 0;
    let mut i = 0;
    while i < M {
        let mut j = i;
        while j < M {
            let mut k = j;
            while k < M {
                d3[s3] = rank3(U, i, j, k);
                s3 += 1;
                let mut l = k;
                while l < M && P4 > 0 {
                    d4[s4] = rank4(U, i, j, k, l);
                    s4 += 1;
                    l += 1;
                }
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    (d3, d4)
}

/// The slot maps of a widening from `M` to `U` coordinates, worked out at compile time.
struct Widening<
    const M: usize,
    const P3: usize,
    const P4: usize,
    const U: usize,
    const Q3: usize,
    const Q4: usize,
>;

impl<
        const M: usize,
        const P3: usize,
        const P4: usize,
        const U: usize,
        const Q3: usize,
        const Q4: usize,
    > Widening<M, P3, P4, U, Q3, Q4>
{
    const SHAPE: () = {
        assert!(U >= M, "a widening keeps every coordinate");
        assert!((P4 == 0) == (Q4 == 0), "a widening keeps the order");
    };
    #[allow(clippy::type_complexity)]
    const MAP: ([usize; P3], [usize; P4]) = widening::<M, P3, P4, U>();
}

/// The order-3 slots of `M` coordinates.
const fn slots3<const M: usize, const P3: usize>() -> [[usize; 3]; P3] {
    let mut out = [[0; 3]; P3];
    let mut slot = 0;
    let mut i = 0;
    while i < M {
        let mut j = i;
        while j < M {
            let mut k = j;
            while k < M {
                out[slot] = [i, j, k];
                slot += 1;
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    out
}

/// The order-4 slots of `M` coordinates, each with the order-3 positions of its four sub-triples
/// `(j, k, l)`, `(i, k, l)`, `(i, j, l)` and `(i, j, k)`.
#[allow(clippy::type_complexity)]
const fn slots4<const M: usize, const P4: usize>() -> ([[usize; 4]; P4], [[usize; 4]; P4]) {
    let mut out = [[0; 4]; P4];
    let mut sub = [[0; 4]; P4];
    if P4 == 0 {
        return (out, sub);
    }
    let mut slot = 0;
    let mut i = 0;
    while i < M {
        let mut j = i;
        while j < M {
            let mut k = j;
            while k < M {
                let mut l = k;
                while l < M {
                    out[slot] = [i, j, k, l];
                    sub[slot] = [
                        rank3(M, j, k, l),
                        rank3(M, i, k, l),
                        rank3(M, i, j, l),
                        rank3(M, i, j, k),
                    ];
                    slot += 1;
                    l += 1;
                }
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    (out, sub)
}

impl<const M: usize, const P3: usize, const P4: usize, S: LaneScalar>
    HigherOrderFixed<M, P3, P4, S>
{
    const SHAPE: () = {
        assert!(
            P3 == M * (M + 1) * (M + 2) / 6,
            "P3 is the order-3 slot count of M"
        );
        assert!(
            P4 == 0 || P4 == M * (M + 1) * (M + 2) * (M + 3) / 24,
            "P4 is 0 or the order-4 slot count of M"
        );
    };
    const SLOTS3: [[usize; 3]; P3] = slots3::<M, P3>();
    const SLOTS4: ([[usize; 4]; P4], [[usize; 4]; P4]) = slots4::<M, P4>();

    /// The highest order this carrier holds.
    pub const ORDER: u8 = if P4 == 0 { 3 } else { 4 };

    /// A value with every derivative zero.
    #[inline]
    pub fn zero_value(value: S) -> Self {
        let () = Self::SHAPE;
        let zero = S::splat(0.0);
        Self {
            value,
            d1: [zero; M],
            d2: [[zero; M]; M],
            d3: [zero; P3],
            d4: [zero; P4],
        }
    }

    /// Coordinate `index` at `value`: derivative one in its own direction, every other zero.
    pub fn coordinate(value: S, index: usize) -> Self {
        let mut out = Self::zero_value(value);
        out.d1[index] = S::splat(1.0);
        out
    }

    fn map(mut self, f: impl Fn(S) -> S) -> Self {
        self.value = f(self.value);
        self.d1 = self.d1.map(&f);
        self.d2 = self.d2.map(|row| row.map(&f));
        self.d3 = self.d3.map(&f);
        self.d4 = self.d4.map(&f);
        self
    }

    fn zip(mut self, other: &Self, f: impl Fn(S, S) -> S) -> Self {
        self.value = f(self.value, other.value);
        for i in 0..M {
            self.d1[i] = f(self.d1[i], other.d1[i]);
            for j in 0..M {
                self.d2[i][j] = f(self.d2[i][j], other.d2[i][j]);
            }
        }
        for s in 0..P3 {
            self.d3[s] = f(self.d3[s], other.d3[s]);
        }
        for s in 0..P4 {
            self.d4[s] = f(self.d4[s], other.d4[s]);
        }
        self
    }

    /// Every entry, value first.
    fn entries(&self) -> impl Iterator<Item = S> + '_ {
        std::iter::once(self.value)
            .chain(self.d1.iter().copied())
            .chain(self.d2.iter().flatten().copied())
            .chain(self.d3.iter().copied())
            .chain(self.d4.iter().copied())
    }

    /// `self * factor`, entry by entry.
    pub fn jet_scale(self, factor: S) -> Self {
        self.map(|x| x * factor)
    }

    /// The product's terms at order 2 but `a_ij b`, for `(i, j)`.
    #[inline]
    fn rest2(a: &Self, b: &Self, i: usize, j: usize) -> S {
        a.value * b.d2[i][j] + a.d1[i] * b.d1[j] + a.d1[j] * b.d1[i]
    }

    /// The product's terms at order 3 but `a_ijk b`, for slot `s = (i, j, k)`.
    #[inline]
    fn rest3(a: &Self, b: &Self, s: usize, [i, j, k]: [usize; 3]) -> S {
        a.value * b.d3[s]
            + a.d1[i] * b.d2[j][k]
            + a.d1[j] * b.d2[i][k]
            + a.d1[k] * b.d2[i][j]
            + a.d2[i][j] * b.d1[k]
            + a.d2[i][k] * b.d1[j]
            + a.d2[j][k] * b.d1[i]
    }

    /// The product's terms at order 4 but `a_ijkl b`, for slot `s = (i, j, k, l)` whose
    /// sub-triples are at `sub`.
    #[inline]
    fn rest4(a: &Self, b: &Self, s: usize, [i, j, k, l]: [usize; 4], sub: [usize; 4]) -> S {
        let [jkl, ikl, ijl, ijk] = sub;
        a.value * b.d4[s]
            + a.d1[i] * b.d3[jkl]
            + a.d1[j] * b.d3[ikl]
            + a.d1[k] * b.d3[ijl]
            + a.d1[l] * b.d3[ijk]
            + a.d3[jkl] * b.d1[i]
            + a.d3[ikl] * b.d1[j]
            + a.d3[ijl] * b.d1[k]
            + a.d3[ijk] * b.d1[l]
            + a.d2[i][j] * b.d2[k][l]
            + a.d2[k][l] * b.d2[i][j]
            + a.d2[i][k] * b.d2[j][l]
            + a.d2[j][l] * b.d2[i][k]
            + a.d2[i][l] * b.d2[j][k]
            + a.d2[j][k] * b.d2[i][l]
    }

    /// `a * b` by Leibniz's rule.
    pub fn jet_multiply(a: &Self, b: &Self) -> Self {
        let mut out = Self::zero_value(a.value * b.value);
        for i in 0..M {
            out.d1[i] = a.value * b.d1[i] + a.d1[i] * b.value;
        }
        for i in 0..M {
            for j in i..M {
                let entry = Self::rest2(a, b, i, j) + a.d2[i][j] * b.value;
                out.d2[i][j] = entry;
                out.d2[j][i] = entry;
            }
        }
        for (s, &index) in Self::SLOTS3.iter().enumerate() {
            out.d3[s] = Self::rest3(a, b, s, index) + a.d3[s] * b.value;
        }
        let (slots, subs) = &Self::SLOTS4;
        for s in 0..P4 {
            out.d4[s] = Self::rest4(a, b, s, slots[s], subs[s]) + a.d4[s] * b.value;
        }
        out
    }

    /// `a / b`: the quotient `q` with `q * b = a`, each slot solved from the product's rule with
    /// the quotient's lower orders, `q_I = (a_I - rest_I(q, b)) / b`.
    pub fn jet_divide(a: &Self, b: &Self) -> Self {
        let mut q = Self::zero_value(a.value / b.value);
        for i in 0..M {
            q.d1[i] = (a.d1[i] - q.value * b.d1[i]) / b.value;
        }
        for i in 0..M {
            for j in i..M {
                let entry = (a.d2[i][j] - Self::rest2(&q, b, i, j)) / b.value;
                q.d2[i][j] = entry;
                q.d2[j][i] = entry;
            }
        }
        for (s, &index) in Self::SLOTS3.iter().enumerate() {
            q.d3[s] = (a.d3[s] - Self::rest3(&q, b, s, index)) / b.value;
        }
        let (slots, subs) = &Self::SLOTS4;
        for s in 0..P4 {
            q.d4[s] = (a.d4[s] - Self::rest4(&q, b, s, slots[s], subs[s])) / b.value;
        }
        q
    }

    /// `f(x)` for the function whose value and first four derivatives at `x`'s value are
    /// `outer`, by Faà di Bruno's formula.
    pub fn compose(x: &Self, outer: &[S; 5]) -> Self {
        let [f0, f1, f2, f3, f4] = *outer;
        let mut out = Self::zero_value(f0);
        for i in 0..M {
            out.d1[i] = f1 * x.d1[i];
        }
        for i in 0..M {
            for j in i..M {
                let entry = f1 * x.d2[i][j] + f2 * (x.d1[i] * x.d1[j]);
                out.d2[i][j] = entry;
                out.d2[j][i] = entry;
            }
        }
        for (s, &[i, j, k]) in Self::SLOTS3.iter().enumerate() {
            out.d3[s] = f1 * x.d3[s]
                + f2 * (x.d2[i][j] * x.d1[k] + x.d2[i][k] * x.d1[j] + x.d2[j][k] * x.d1[i])
                + f3 * (x.d1[i] * x.d1[j] * x.d1[k]);
        }
        let (slots, subs) = &Self::SLOTS4;
        for s in 0..P4 {
            let [i, j, k, l] = slots[s];
            let [jkl, ikl, ijl, ijk] = subs[s];
            let (a, b, c, d) = (x.d1[i], x.d1[j], x.d1[k], x.d1[l]);
            out.d4[s] = f1 * x.d4[s]
                + f2 * (x.d3[ijk] * d
                    + x.d3[ijl] * c
                    + x.d3[ikl] * b
                    + x.d3[jkl] * a
                    + x.d2[i][j] * x.d2[k][l]
                    + x.d2[i][k] * x.d2[j][l]
                    + x.d2[i][l] * x.d2[j][k])
                + f3 * (x.d2[i][j] * c * d
                    + x.d2[i][k] * b * d
                    + x.d2[i][l] * b * c
                    + x.d2[j][k] * a * d
                    + x.d2[j][l] * a * c
                    + x.d2[k][l] * a * b)
                + f4 * (a * b * c * d);
        }
        out
    }
}

impl<const M: usize, const P3: usize, const P4: usize> HigherOrderFixed<M, P3, P4> {
    /// The jet over `U >= M` coordinates whose first `M` are its own, every derivative in the
    /// others zero.
    pub fn widen<const U: usize, const Q3: usize, const Q4: usize>(
        &self,
    ) -> HigherOrderFixed<U, Q3, Q4> {
        let () = Widening::<M, P3, P4, U, Q3, Q4>::SHAPE;
        let (map3, map4) = &Widening::<M, P3, P4, U, Q3, Q4>::MAP;
        let mut out = HigherOrderFixed::<U, Q3, Q4>::zero_value(self.value);
        out.d1[..M].copy_from_slice(&self.d1);
        for i in 0..M {
            out.d2[i][..M].copy_from_slice(&self.d2[i]);
        }
        for (&slot, &entry) in map3.iter().zip(&self.d3) {
            out.d3[slot] = entry;
        }
        for (&slot, &entry) in map4.iter().zip(&self.d4) {
            out.d4[slot] = entry;
        }
        out
    }

    /// `1 / self`, by the quotient rule (no power of the value is formed).
    pub fn reciprocal(self) -> Self {
        Self::jet_divide(&Self::zero_value(1.0), &self)
    }

    /// The jet as a [`HigherOrderDual`] of `M` coordinates with the given gradings, which must
    /// retain every slot of their orders (a dense grading, or a gradient or Hessian grading with
    /// no theta coordinate).
    pub fn to_higher_order(&self, d3_grading: Grading, d4_grading: Grading) -> HigherOrderDual {
        let mut out =
            HigherOrderDual::dimension_zeros_graded(M, Self::ORDER, d3_grading, d4_grading);
        out.value = self.value;
        out.d1.copy_from_slice(&self.d1);
        for i in 0..M {
            for j in i..M {
                out.d2.set_symmetric(i, j, self.d2[i][j]);
            }
        }
        for (s, &index) in Self::SLOTS3.iter().enumerate() {
            assert!(
                out.d3.retains(index),
                "the grading retains every order-3 slot"
            );
            out.d3[index] = self.d3[s];
        }
        for (s, &index) in Self::SLOTS4.0.iter().enumerate() {
            assert!(
                out.d4.retains(index),
                "the grading retains every order-4 slot"
            );
            out.d4[index] = self.d4[s];
        }
        out
    }

    fn in_binary_units(&self, op: crate::binary_scale::Unary) -> Option<Result<Self>> {
        crate::binary_scale::unary_in_binary_units(self, op)
    }
}

impl<const M: usize, const P3: usize, const P4: usize> DualNumber for HigherOrderFixed<M, P3, P4> {
    fn constant(value: f64, dimension: usize) -> Self {
        // Width 0 asks for no width, as `SecondOrderFixed`'s placeholder does.
        assert!(
            dimension == M || dimension == 0,
            "HigherOrderFixed<{M}> width mismatch (asked for {dimension})"
        );
        Self::zero_value(value)
    }

    fn duplicate_into(&self, _buffer: Self) -> Self {
        *self
    }

    fn gradient_vector(&self) -> Vec<f64> {
        self.d1.to_vec()
    }

    /// The default's answer (the value and gradient exactly zero), read in place (issue #434).
    fn is_exact_zero(&self) -> bool {
        self.value == 0.0 && self.d1.iter().all(|d| *d == 0.0)
    }

    fn value(&self) -> f64 {
        self.value
    }

    fn dimension(&self) -> usize {
        M
    }

    fn add(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a + b)
    }

    fn subtract(&self, other: &Self) -> Self {
        self.zip(other, |a, b| a - b)
    }

    fn multiply(&self, other: &Self) -> Self {
        Self::jet_multiply(self, other)
    }

    fn divide(&self, other: &Self) -> Self {
        Self::jet_divide(self, other)
    }

    fn scale(&self, factor: f64) -> Self {
        self.jet_scale(factor)
    }

    fn exp(&self) -> Self {
        let e = math::exp(self.value);
        Self::compose(self, &[e; 5])
    }

    fn log(&self) -> Result<Self> {
        if self.value <= 0.0 {
            return Err(crate::log_of_a_non_positive_value());
        }
        // `ln(x / s)` has every derivative of `ln(x)`; its derivatives are formed at `x / s`
        // in `[1, 2)` where `s` is the value's power of two (issue #356).
        let x = self.value;
        let scale = crate::binary_scale::binary_scale(x);
        if scale == 1.0 {
            return Ok(Self::compose(self, &log_outer(x)));
        }
        let unit = self.jet_scale(1.0 / scale);
        let mut out = Self::compose(&unit, &log_outer(unit.value));
        out.value = math::ln(x);
        Ok(out)
    }

    fn sin(&self) -> Self {
        Self::compose(self, &sin_outer(self.value))
    }

    fn cos(&self) -> Self {
        Self::compose(self, &cos_outer(self.value))
    }

    fn asin(&self) -> Result<Self> {
        Ok(Self::compose(self, &asin_outer(self.value)?))
    }

    fn atan(&self) -> Self {
        Self::compose(self, &atan_outer(self.value))
    }

    fn sqrt(&self) -> Result<Self> {
        if let Some(result) = self.in_binary_units(crate::binary_scale::Unary::Sqrt) {
            return result;
        }
        Ok(Self::compose(self, &sqrt_outer(self.value)?))
    }

    fn abs(&self) -> Self {
        Self::compose(self, &abs_outer(self.value))
    }

    fn lgamma(&self) -> Result<Self> {
        if let Some(result) = self.in_binary_units(crate::binary_scale::Unary::Lgamma) {
            return result;
        }
        Ok(Self::compose(self, &lgamma_outer(self.value)?))
    }

    fn digamma(&self) -> Result<Self> {
        if let Some(result) = self.in_binary_units(crate::binary_scale::Unary::Digamma) {
            return result;
        }
        Ok(Self::compose(self, &digamma_outer(self.value)?))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        if op == SpecialUnary::Trigamma {
            if let Some(result) = self.in_binary_units(crate::binary_scale::Unary::Trigamma) {
                return result;
            }
        }
        Ok(Self::compose(self, &special_unary_outer(op, self.value)?))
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
        self.entries().all(f64::is_finite)
    }

    fn derivative_order(&self) -> usize {
        usize::from(Self::ORDER)
    }

    fn has_derivatives(&self) -> bool {
        self.entries().skip(1).any(|entry| entry != 0.0)
    }

    fn add_scalar_owned(mut self, c: f64) -> Self {
        self.value += c;
        self
    }

    fn is_positive_zero(&self) -> bool {
        self.entries().all(crate::is_positive_zero)
    }

    fn entries_within(&self, bound: f64) -> Option<bool> {
        Some(self.entries().all(|entry| entry.abs() <= bound))
    }

    fn add_positive_zero_owned(self) -> Self {
        self.map(|x| x + 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GradingPolicy;

    type Third = HigherOrderFixed<3, 10, 0>;
    type Fourth = HigherOrderFixed<3, 10, 15>;

    /// The same jet on the dynamic carrier: dense, through `order`.
    fn dynamic(value: f64, index: usize, order: u8) -> HigherOrderDual {
        HigherOrderDual::seeded_coordinate_through_order(
            value,
            3,
            order,
            0,
            GradingPolicy::Hessian,
            index,
            [1.0, 0.0, 0.0, 0.0],
            None,
        )
    }

    /// A nonlinear function of three coordinates on any carrier: every rule the carrier has,
    /// products and quotients of results of the unary rules among them.
    fn program<T: DualNumber>(x: &[T]) -> T {
        let a = x[0].multiply(&x[1]).exp();
        let b = x[2].divide(&x[0].add(&x[1])).log().unwrap();
        let c = x[1].sqrt().unwrap().multiply(&x[2].sin());
        let d = x[0].lgamma().unwrap().subtract(&x[2].atan().scale(3.0));
        let e = a.divide(&b.multiply(&b).add_scalar_owned(1.5));
        e.add(&c).multiply(&d).add(&x[0].abs().cos())
    }

    fn agree(fixed: &HigherOrderDual, reference: &HigherOrderDual) {
        let entries = |dual: &HigherOrderDual| -> Vec<f64> {
            let mut out = vec![dual.value];
            out.extend(&dual.d1);
            for i in 0..3 {
                for j in i..3 {
                    out.push(dual.d2.get(i, j));
                }
            }
            for i in 0..3 {
                for j in i..3 {
                    for k in j..3 {
                        out.push(dual.d3[[i, j, k]]);
                        if dual.max_order >= 4 {
                            for l in k..3 {
                                out.push(dual.d4[[i, j, k, l]]);
                            }
                        }
                    }
                }
            }
            out
        };
        let (a, b) = (entries(fixed), entries(reference));
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (slot, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-13 * scale,
                "slot {slot}: {x} against {y} (scale {scale})"
            );
        }
    }

    /// Every rule of the fixed carrier is the dynamic carrier's derivative, at third and fourth
    /// order, at a point in units of one and at one in binary units far from one (where the
    /// logarithm, square root and quotient take their scaled forms). A term of Leibniz's or Faà di
    /// Bruno's rule dropped or counted twice, or a sub-triple read at the wrong slot, is off by
    /// the size of a whole term.
    #[test]
    fn the_fixed_higher_order_jet_is_the_dynamic_jet_derivative() {
        for point in [[0.7, 1.3, 0.4], [3.0e-3, 2.5, 7.0e2]] {
            let third: Vec<Third> = (0..3).map(|i| Third::coordinate(point[i], i)).collect();
            let fourth: Vec<Fourth> = (0..3).map(|i| Fourth::coordinate(point[i], i)).collect();
            let dense = Grading::dense();
            agree(
                &program(&third).to_higher_order(dense, dense),
                &program(&(0..3).map(|i| dynamic(point[i], i, 3)).collect::<Vec<_>>()),
            );
            agree(
                &program(&fourth).to_higher_order(dense, dense),
                &program(&(0..3).map(|i| dynamic(point[i], i, 4)).collect::<Vec<_>>()),
            );
        }
    }

    /// A widened jet holds each entry at the same coordinates of the wider one, and zero in the
    /// new coordinates: the dynamic carrier's embedding of the same jet.
    #[test]
    fn a_widened_jet_is_the_embedding_of_its_coordinates() {
        let point = [0.7, 1.3, 0.4];
        let fixed: Vec<Fourth> = (0..3).map(|i| Fourth::coordinate(point[i], i)).collect();
        let wide: HigherOrderFixed<5, 35, 70> = program(&fixed).widen();
        let dense = Grading::dense();
        let narrow = program(&fixed).to_higher_order(dense, dense);
        let embedded = narrow.embed(&[0, 1, 2], 5, 0);
        let widened = wide.to_higher_order(dense, dense);
        assert_eq!(widened.value.to_bits(), embedded.value.to_bits());
        for i in 0..5 {
            assert_eq!(widened.d1[i].to_bits(), embedded.d1[i].to_bits());
            for j in i..5 {
                assert_eq!(
                    widened.d2.get(i, j).to_bits(),
                    embedded.d2.get(i, j).to_bits()
                );
                for k in j..5 {
                    assert_eq!(
                        widened.d3[[i, j, k]].to_bits(),
                        embedded.d3[[i, j, k]].to_bits()
                    );
                    for l in k..5 {
                        assert_eq!(
                            widened.d4[[i, j, k, l]].to_bits(),
                            embedded.d4[[i, j, k, l]].to_bits(),
                            "({i}, {j}, {k}, {l})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_slot_tables_rank_every_sub_triple() {
        let (slots, subs) = Fourth::SLOTS4;
        for (slot, [i, j, k, l]) in slots.iter().copied().enumerate() {
            for (position, triple) in [[j, k, l], [i, k, l], [i, j, l], [i, j, k]]
                .into_iter()
                .enumerate()
            {
                assert_eq!(Fourth::SLOTS3[subs[slot][position]], triple);
            }
        }
        assert_eq!(slots.len(), 15);
    }
}
