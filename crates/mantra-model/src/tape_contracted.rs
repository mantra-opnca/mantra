//! A `generic_ode` tape walked over contracted second-order jets, and its transpose (issue #455).
//!
//! The implicit-adjoint `LaplaceContinuous` gradient reads the third derivatives of a solve only
//! contracted with weights that are fixed at the conditional mode: `H^-1 = V V'` on two latent
//! indices. With the directions `D = B V` a scalar `u(eta)` needs then only
//!
//! ```text
//! v = u,   d_j = Du[D_j],   l = sum_j D^2 u[D_j, D_j]
//! ```
//!
//! ([`ContractedJet`]), and the objective's `1/2 <H^-1, g_ww>` is half the `l` of `g`. Under a
//! function `phi` the triple goes to `(phi, phi' d, phi' l + phi'' |d|^2)`, whose transpose reads
//! `phi` to third order. One reverse sweep of `v + l / 2` therefore gives the gradient of
//! `g + 1/2 <H^-1, g_ww>` for every leaf at once, whatever their number.
//!
//! The sweep gives more than that total. With the cotangent of `l` fixed at one half and that of
//! `d` at zero where the sweep starts, a leaf's cotangent of `l` is half its share of `dg`, and its
//! cotangent of `d_j` is the mixed derivative `D_j (dg / d leaf)`. The direct term, the
//! log-determinant term and the mode's own correction, which is `-dg_eta/dx` against `B lambda`,
//! a combination of the directions, are all read from the one sweep.
//!
//! The operations are the tape's, laid out again so that what does not read the state is walked
//! once per segment and swept once per segment, and so that a sum of products with factors that
//! carry no derivative (a neuron) is one operation. Every operation must be smooth: the
//! nonsmooth ones and `select` are refused by name.

use super::*;

mod program;
pub use program::{SweepFunction, SweepOp, SweepProgram};

/// What the jets hold their entries in: `f64`, or [`Tangent`], a number with its derivative along
/// each of a few directions. The same program run on tangents is the exact derivative of what it
/// computes on `f64`: a sweep that gives a gradient then gives the Hessian's action (issue #455).
pub trait SweepScalar:
    Copy
    + std::fmt::Debug
    + PartialEq
    + Send
    + Sync
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::AddAssign
{
    /// Whether it carries a tangent; a function's next derivative is then needed.
    const MOVES: bool;
    const LANES: usize;
    fn constant(value: f64) -> Self;
    fn value(self) -> f64;
    fn times(self, factor: f64) -> Self;
    /// Zero with every tangent.
    fn is_zero(self) -> bool;
    fn is_finite(self) -> bool;
    fn tangent(self, lane: usize) -> f64;
    /// `value`, moving with each of `through` at the rate beside it.
    fn moving(value: f64, through: &[(f64, Self)]) -> Self;
    fn from_tangents(value: f64, tangent: impl FnMut(usize) -> f64) -> Self;

    /// The sum, from the zero `f64`'s own `Sum` starts at.
    fn sum(terms: impl Iterator<Item = Self>) -> Self {
        terms.fold(Self::constant(-0.0), |sum, term| sum + term)
    }
}

impl SweepScalar for f64 {
    const MOVES: bool = false;
    const LANES: usize = 0;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self
    }
    #[inline(always)]
    fn times(self, factor: f64) -> Self {
        self * factor
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    fn tangent(self, _: usize) -> f64 {
        0.0
    }
    #[inline(always)]
    fn moving(value: f64, _: &[(f64, Self)]) -> Self {
        value
    }
    fn from_tangents(value: f64, _: impl FnMut(usize) -> f64) -> Self {
        value
    }
}

/// A number and its derivatives along `K` directions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tangent<const K: usize> {
    pub value: f64,
    pub along: [f64; K],
}

impl<const K: usize> Tangent<K> {
    #[inline(always)]
    fn zip(self, other: Self, value: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            value,
            along: std::array::from_fn(|k| f(self.along[k], other.along[k])),
        }
    }
}

impl<const K: usize> std::ops::Add for Tangent<K> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, self.value + other.value, |a, b| a + b)
    }
}

impl<const K: usize> std::ops::Sub for Tangent<K> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, self.value - other.value, |a, b| a - b)
    }
}

impl<const K: usize> std::ops::Mul for Tangent<K> {
    type Output = Self;
    // The product and quotient rules.
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.zip(other, self.value * other.value, |a, b| {
            a * other.value + self.value * b
        })
    }
}

impl<const K: usize> std::ops::Div for Tangent<K> {
    type Output = Self;
    // The product and quotient rules.
    #[allow(clippy::suspicious_arithmetic_impl)]
    #[inline(always)]
    fn div(self, other: Self) -> Self {
        let quotient = self.value / other.value;
        self.zip(other, quotient, |a, b| (a - quotient * b) / other.value)
    }
}

impl<const K: usize> std::ops::Neg for Tangent<K> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.times(-1.0)
    }
}

impl<const K: usize> std::ops::AddAssign for Tangent<K> {
    #[inline(always)]
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<const K: usize> SweepScalar for Tangent<K> {
    const MOVES: bool = true;
    const LANES: usize = K;
    #[inline(always)]
    fn constant(value: f64) -> Self {
        Self {
            value,
            along: [0.0; K],
        }
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self.value
    }
    #[inline(always)]
    fn times(self, factor: f64) -> Self {
        Self {
            value: self.value * factor,
            along: self.along.map(|a| a * factor),
        }
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.value == 0.0 && self.along.iter().all(|a| *a == 0.0)
    }
    fn is_finite(self) -> bool {
        self.value.is_finite() && self.along.iter().all(|a| a.is_finite())
    }
    fn tangent(self, lane: usize) -> f64 {
        self.along[lane]
    }
    #[inline(always)]
    fn moving(value: f64, through: &[(f64, Self)]) -> Self {
        let mut out = Self::constant(value);
        for (rate, x) in through {
            for (out, x) in out.along.iter_mut().zip(&x.along) {
                *out += rate * x;
            }
        }
        out
    }
    fn from_tangents(value: f64, tangent: impl FnMut(usize) -> f64) -> Self {
        Self {
            value,
            along: std::array::from_fn(tangent),
        }
    }
}

/// A scalar the walk carries: its value and what it holds of its derivatives in the random
/// effects, each entry a [`SweepScalar`].
pub trait SmoothJet: Clone {
    type Scalar: SweepScalar;
    fn zero() -> Self;
    fn constant(value: Self::Scalar) -> Self;
    fn value(&self) -> Self::Scalar;
    /// `self += factor * other`.
    fn add_scaled(&mut self, factor: f64, other: &Self);
    /// [`Self::add_scaled`] by a factor that carries no derivative in the random effects.
    fn add_product(&mut self, factor: Self::Scalar, other: &Self);
    fn multiply(&self, other: &Self) -> Self;
    /// `phi(self)` from `[phi, phi', phi'', phi''']` at the value.
    fn unary(&self, outer: &[Self::Scalar; 4]) -> Self;
    /// `f(self, other)` from `f`'s derivatives at the values.
    fn binary(&self, other: &Self, f: &BinaryJet<Self::Scalar>) -> Self;
}

/// A function of two arguments with its derivatives through third order.
type BinaryJet<T> = HigherOrderFixed<2, 4, 0, T>;

/// Value, gradient and Hessian over `Q` random effects; `S = 1 + Q + Q (Q + 1) / 2`, the Hessian
/// by its upper triangle row by row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EtaJet<const Q: usize, const S: usize, T = f64>(pub [T; S]);

impl<const Q: usize, const S: usize, T: SweepScalar> EtaJet<Q, S, T> {
    const SHAPE: () = assert!(S == 1 + Q + Q * (Q + 1) / 2);

    /// The coordinate `index` itself, at `value`.
    pub fn coordinate(value: T, index: usize) -> Self {
        let mut jet = Self::constant(value);
        jet.0[1 + index] = T::constant(1.0);
        jet
    }

    pub fn gradient(&self) -> &[T] {
        &self.0[1..=Q]
    }

    /// Calls `visit(a, b, entry)` for the Hessian's entries `a <= b`.
    pub fn for_each_second(&self, mut visit: impl FnMut(usize, usize, T)) {
        let mut at = 1 + Q;
        for a in 0..Q {
            for b in a..Q {
                visit(a, b, self.0[at]);
                at += 1;
            }
        }
    }
}

impl<const Q: usize, const S: usize, T: SweepScalar> SmoothJet for EtaJet<Q, S, T> {
    type Scalar = T;

    #[inline(always)]
    fn zero() -> Self {
        Self([T::constant(0.0); S])
    }

    fn constant(value: T) -> Self {
        let () = Self::SHAPE;
        let mut jet = Self::zero();
        jet.0[0] = value;
        jet
    }

    fn value(&self) -> T {
        self.0[0]
    }

    #[inline]
    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += b.times(factor);
        }
    }

    #[inline]
    fn add_product(&mut self, factor: T, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += factor * *b;
        }
    }

    #[inline]
    fn multiply(&self, other: &Self) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut out = [T::constant(0.0); S];
        for i in 0..S {
            out[i] = x[0] * y[i] + y[0] * x[i];
        }
        out[0] = x[0] * y[0];
        let mut at = 1 + Q;
        for a in 1..=Q {
            for b in a..=Q {
                out[at] += x[a] * y[b] + x[b] * y[a];
                at += 1;
            }
        }
        Self(out)
    }

    #[inline]
    fn unary(&self, outer: &[T; 4]) -> Self {
        let x = &self.0;
        let mut out = [T::constant(0.0); S];
        for i in 0..S {
            out[i] = outer[1] * x[i];
        }
        out[0] = outer[0];
        let mut at = 1 + Q;
        for a in 1..=Q {
            for b in a..=Q {
                out[at] += outer[2] * x[a] * x[b];
                at += 1;
            }
        }
        Self(out)
    }

    fn binary(&self, other: &Self, f: &BinaryJet<T>) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut out = [T::constant(0.0); S];
        for i in 0..S {
            out[i] = f.d1[0] * x[i] + f.d1[1] * y[i];
        }
        out[0] = f.value;
        let mut at = 1 + Q;
        for a in 1..=Q {
            for b in a..=Q {
                out[at] += f.d2[0][0] * x[a] * x[b]
                    + f.d2[0][1] * (x[a] * y[b] + x[b] * y[a])
                    + f.d2[1][1] * y[a] * y[b];
                at += 1;
            }
        }
        Self(out)
    }
}

/// `[v, l, d_1, .., d_K]` with `C = K + 2`: the value, the summed second derivative along the
/// directions, and the derivative along each. Also the shape of a cotangent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContractedJet<const C: usize, T = f64>(pub [T; C]);

/// Where [`ContractedJet`] holds the summed second derivative, and its first direction. A jet of one
/// entry is the value alone, and its sweep the gradient alone: the first entry of a wider sweep's
/// cotangents at no direction, bit for bit where every derivative is finite (issue #484).
pub const CONTRACTED_SECOND: usize = 1;
pub const CONTRACTED_DIRECTIONS: usize = 2;

#[inline]
fn directions<const C: usize, T: SweepScalar>(a: &[T; C], b: &[T; C]) -> T {
    let mut sum = T::constant(0.0);
    for j in CONTRACTED_DIRECTIONS..C {
        sum += a[j] * b[j];
    }
    sum
}

impl<const C: usize, T: SweepScalar> SmoothJet for ContractedJet<C, T> {
    type Scalar = T;

    #[inline(always)]
    fn zero() -> Self {
        Self([T::constant(0.0); C])
    }

    fn constant(value: T) -> Self {
        let mut jet = Self::zero();
        jet.0[0] = value;
        jet
    }

    fn value(&self) -> T {
        self.0[0]
    }

    #[inline]
    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += b.times(factor);
        }
    }

    #[inline]
    fn add_product(&mut self, factor: T, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a += factor * *b;
        }
    }

    #[inline]
    fn multiply(&self, other: &Self) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut out = [T::constant(0.0); C];
        for i in 0..C {
            out[i] = x[0] * y[i] + y[0] * x[i];
        }
        out[0] = x[0] * y[0];
        if C > CONTRACTED_SECOND {
            out[CONTRACTED_SECOND] += directions(x, y).times(2.0);
        }
        Self(out)
    }

    #[inline]
    fn unary(&self, outer: &[T; 4]) -> Self {
        let x = &self.0;
        let mut out = [T::constant(0.0); C];
        for i in 0..C {
            out[i] = outer[1] * x[i];
        }
        out[0] = outer[0];
        if C > CONTRACTED_SECOND {
            out[CONTRACTED_SECOND] += outer[2] * directions(x, x);
        }
        Self(out)
    }

    fn binary(&self, other: &Self, f: &BinaryJet<T>) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut out = [T::constant(0.0); C];
        for i in 0..C {
            out[i] = f.d1[0] * x[i] + f.d1[1] * y[i];
        }
        out[0] = f.value;
        if C > CONTRACTED_SECOND {
            out[CONTRACTED_SECOND] += f.d2[0][0] * directions(x, x)
                + f.d2[0][1].times(2.0) * directions(x, y)
                + f.d2[1][1] * directions(y, y);
        }
        Self(out)
    }
}

impl<const C: usize, T: SweepScalar> ContractedJet<C, T> {
    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|entry| entry.is_zero())
    }

    /// The cotangent of one factor where its product with `other` has the cotangent `out`.
    #[inline]
    fn pull_factor(other: &Self, out: &Self) -> Self {
        let (y, o) = (&other.0, &out.0);
        let mut back = [T::constant(0.0); C];
        for i in 0..C {
            back[i] = y[0] * o[i];
        }
        if C <= CONTRACTED_SECOND {
            return Self(back);
        }
        back[0] += directions(y, o) + y[1] * o[1];
        for j in CONTRACTED_DIRECTIONS..C {
            back[j] += o[1].times(2.0) * y[j];
        }
        Self(back)
    }

    /// The cotangent of `self` where `phi(self)` has the cotangent `out`.
    #[inline]
    fn pull_unary(&self, outer: &[T; 4], out: &Self) -> Self {
        let (x, o) = (&self.0, &out.0);
        let mut back = [T::constant(0.0); C];
        for i in 0..C {
            back[i] = outer[1] * o[i];
        }
        if C <= CONTRACTED_SECOND {
            return Self(back);
        }
        back[0] += outer[2] * (directions(x, o) + o[1] * x[1]) + outer[3] * o[1] * directions(x, x);
        for j in CONTRACTED_DIRECTIONS..C {
            back[j] += outer[2].times(2.0) * o[1] * x[j];
        }
        Self(back)
    }
}

/// The cotangents of both arguments of `f` where its value has the cotangent `out`.
fn pull_binary<const C: usize, T: SweepScalar>(
    arguments: [&ContractedJet<C, T>; 2],
    f: &BinaryJet<T>,
    out: &ContractedJet<C, T>,
) -> [ContractedJet<C, T>; 2] {
    let o = &out.0;
    let x = arguments.map(|jet| &jet.0);
    let square = |m: usize, n: usize| directions(x[m], x[n]);
    std::array::from_fn(|u| {
        let mut back = [T::constant(0.0); C];
        for i in 0..C {
            back[i] = f.d1[u] * o[i];
        }
        if C <= CONTRACTED_SECOND {
            return ContractedJet(back);
        }
        for (m, argument) in x.iter().enumerate() {
            back[0] += f.d2[u][m] * (directions(argument, o) + o[1] * argument[1]);
            for j in CONTRACTED_DIRECTIONS..C {
                back[j] += o[1].times(2.0) * f.d2[u][m] * argument[j];
            }
        }
        // `f_u00 |x|^2 + 2 f_u01 <x, y> + f_u11 |y|^2`; the order-3 slots are 000, 001, 011, 111.
        back[0] += o[1]
            * (f.d3[u] * square(0, 0)
                + f.d3[u + 1].times(2.0) * square(0, 1)
                + f.d3[u + 2] * square(1, 1));
        ContractedJet(back)
    })
}

/// A jet that holds a value, gradient and Hessian over the random effects: what the forward solve
/// carries ([`EtaJet`], or [`WideEta`] at a width no copy of the pass is compiled for).
pub trait SecondOrderJet: SmoothJet {
    /// The coordinate `index` itself, at `value`.
    fn coordinate(value: Self::Scalar, index: usize) -> Self;
    fn gradient(&self) -> &[Self::Scalar];
    /// Calls `visit(a, b, entry)` for the Hessian's entries `a <= b`.
    fn for_each_second(&self, visit: impl FnMut(usize, usize, Self::Scalar));
}

impl<const Q: usize, const S: usize, T: SweepScalar> SecondOrderJet for EtaJet<Q, S, T> {
    fn coordinate(value: T, index: usize) -> Self {
        Self::coordinate(value, index)
    }
    fn gradient(&self) -> &[T] {
        self.gradient()
    }
    fn for_each_second(&self, visit: impl FnMut(usize, usize, T)) {
        self.for_each_second(visit)
    }
}

/// A contracted jet, which is also the shape of a cotangent: what the backward sweep carries
/// ([`ContractedJet`], or [`WideContracted`]).
pub trait Cotangent: SmoothJet {
    /// `[v, l, d_1, ..]`, or the value alone.
    fn entries(&self) -> &[Self::Scalar];
    fn entries_mut(&mut self) -> &mut [Self::Scalar];
    fn is_zero(&self) -> bool {
        self.entries().iter().all(|entry| entry.is_zero())
    }
    /// The cotangent of one factor where its product with `other` has the cotangent `out`.
    fn pull_factor(other: &Self, out: &Self) -> Self;
    /// The cotangent of `self` where `phi(self)` has the cotangent `out`.
    fn pull_unary(&self, outer: &[Self::Scalar; 4], out: &Self) -> Self;
    /// The cotangents of both arguments of `f` where its value has the cotangent `out`.
    fn pull_binary(arguments: [&Self; 2], f: &BinaryJet<Self::Scalar>, out: &Self) -> [Self; 2];
}

impl<const C: usize, T: SweepScalar> Cotangent for ContractedJet<C, T> {
    fn entries(&self) -> &[T] {
        &self.0
    }
    fn entries_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.is_zero()
    }
    #[inline]
    fn pull_factor(other: &Self, out: &Self) -> Self {
        Self::pull_factor(other, out)
    }
    #[inline]
    fn pull_unary(&self, outer: &[T; 4], out: &Self) -> Self {
        self.pull_unary(outer, out)
    }
    #[inline]
    fn pull_binary(arguments: [&Self; 2], f: &BinaryJet<T>, out: &Self) -> [Self; 2] {
        pull_binary(arguments, f, out)
    }
}

/// How many random effects a pass carries, and the jets it carries them in. [`Compiled`] is a copy
/// of the pass for one width, its jets arrays on the stack; [`AnyWidth`] is one copy for every
/// width, its jets on the heap (issue #502). Both run the same operations in the same order, so
/// a width gives the same bits under either.
pub trait SweepWidth {
    type Eta<T: SweepScalar>: SecondOrderJet<Scalar = T>;
    type Contracted<T: SweepScalar>: Cotangent<Scalar = T>;
    fn random_effects() -> usize;
    /// Entries of [`Self::Eta`] and of [`Self::Contracted`].
    fn eta_entries() -> usize;
    fn contracted_entries() -> usize;
}

/// The pass compiled for `Q` random effects: `S = 1 + Q + Q (Q + 1) / 2` and `C = Q + 2`, or
/// `C = 1` with no random effect, the gradient alone.
pub struct Compiled<const Q: usize, const S: usize, const C: usize>;

impl<const Q: usize, const S: usize, const C: usize> SweepWidth for Compiled<Q, S, C> {
    type Eta<T: SweepScalar> = EtaJet<Q, S, T>;
    type Contracted<T: SweepScalar> = ContractedJet<C, T>;
    fn random_effects() -> usize {
        const { assert!(C == Q + CONTRACTED_DIRECTIONS || (Q == 0 && C == 1)) };
        Q
    }
    fn eta_entries() -> usize {
        S
    }
    fn contracted_entries() -> usize {
        C
    }
}

thread_local! {
    /// The random effects of the [`AnyWidth`] pass this thread is running.
    static WIDTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The pass at a width known when it runs. A pass runs on one thread from start to end, and
/// declares its width there with [`AnyWidth::enter`] before it makes a jet.
pub struct AnyWidth;

/// Restores the width that was in force when it was made.
pub struct WidthInForce(usize);

impl AnyWidth {
    pub fn enter(random_effects: usize) -> WidthInForce {
        WidthInForce(WIDTH.replace(random_effects))
    }
}

impl Drop for WidthInForce {
    fn drop(&mut self) {
        WIDTH.set(self.0);
    }
}

impl SweepWidth for AnyWidth {
    type Eta<T: SweepScalar> = WideEta<T>;
    type Contracted<T: SweepScalar> = WideContracted<T>;
    fn random_effects() -> usize {
        WIDTH.get()
    }
    fn eta_entries() -> usize {
        let q = WIDTH.get();
        1 + q + q * (q + 1) / 2
    }
    fn contracted_entries() -> usize {
        WIDTH.get() + CONTRACTED_DIRECTIONS
    }
}

/// [`EtaJet`] at the width in force: the same entries in the same order, on the heap.
#[derive(Debug, Clone, PartialEq)]
pub struct WideEta<T = f64> {
    q: usize,
    entries: Box<[T]>,
}

impl<T: SweepScalar> WideEta<T> {
    /// The jet whose entries are `entries`, [`EtaJet`]'s in its order, at the width in force.
    pub fn of_entries(entries: &[T]) -> Self {
        assert_eq!(entries.len(), AnyWidth::eta_entries());
        Self {
            q: WIDTH.get(),
            entries: entries.into(),
        }
    }

    pub fn entries(&self) -> &[T] {
        &self.entries
    }

    fn like(&self) -> Self {
        Self {
            q: self.q,
            entries: vec![T::constant(0.0); self.entries.len()].into_boxed_slice(),
        }
    }
}

impl<T: SweepScalar> SmoothJet for WideEta<T> {
    type Scalar = T;

    fn zero() -> Self {
        Self {
            q: WIDTH.get(),
            entries: vec![T::constant(0.0); AnyWidth::eta_entries()].into_boxed_slice(),
        }
    }

    fn constant(value: T) -> Self {
        let mut jet = Self::zero();
        jet.entries[0] = value;
        jet
    }

    fn value(&self) -> T {
        self.entries[0]
    }

    #[inline]
    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (a, b) in self.entries.iter_mut().zip(other.entries.iter()) {
            *a += b.times(factor);
        }
    }

    #[inline]
    fn add_product(&mut self, factor: T, other: &Self) {
        for (a, b) in self.entries.iter_mut().zip(other.entries.iter()) {
            *a += factor * *b;
        }
    }

    #[inline]
    fn multiply(&self, other: &Self) -> Self {
        let (x, y, q) = (&self.entries, &other.entries, self.q);
        let mut jet = self.like();
        let out = &mut jet.entries;
        for i in 0..x.len() {
            out[i] = x[0] * y[i] + y[0] * x[i];
        }
        out[0] = x[0] * y[0];
        let mut at = 1 + q;
        for a in 1..=q {
            for b in a..=q {
                out[at] += x[a] * y[b] + x[b] * y[a];
                at += 1;
            }
        }
        jet
    }

    #[inline]
    fn unary(&self, outer: &[T; 4]) -> Self {
        let (x, q) = (&self.entries, self.q);
        let mut jet = self.like();
        let out = &mut jet.entries;
        for i in 0..x.len() {
            out[i] = outer[1] * x[i];
        }
        out[0] = outer[0];
        let mut at = 1 + q;
        for a in 1..=q {
            for b in a..=q {
                out[at] += outer[2] * x[a] * x[b];
                at += 1;
            }
        }
        jet
    }

    fn binary(&self, other: &Self, f: &BinaryJet<T>) -> Self {
        let (x, y, q) = (&self.entries, &other.entries, self.q);
        let mut jet = self.like();
        let out = &mut jet.entries;
        for i in 0..x.len() {
            out[i] = f.d1[0] * x[i] + f.d1[1] * y[i];
        }
        out[0] = f.value;
        let mut at = 1 + q;
        for a in 1..=q {
            for b in a..=q {
                out[at] += f.d2[0][0] * x[a] * x[b]
                    + f.d2[0][1] * (x[a] * y[b] + x[b] * y[a])
                    + f.d2[1][1] * y[a] * y[b];
                at += 1;
            }
        }
        jet
    }
}

impl<T: SweepScalar> SecondOrderJet for WideEta<T> {
    fn coordinate(value: T, index: usize) -> Self {
        let mut jet = Self::constant(value);
        jet.entries[1 + index] = T::constant(1.0);
        jet
    }

    fn gradient(&self) -> &[T] {
        &self.entries[1..=self.q]
    }

    fn for_each_second(&self, mut visit: impl FnMut(usize, usize, T)) {
        let mut at = 1 + self.q;
        for a in 0..self.q {
            for b in a..self.q {
                visit(a, b, self.entries[at]);
                at += 1;
            }
        }
    }
}

/// [`ContractedJet`] at the width in force: the same entries in the same order, on the heap.
#[derive(Debug, Clone, PartialEq)]
pub struct WideContracted<T = f64>(Box<[T]>);

#[inline]
fn wide_directions<T: SweepScalar>(a: &[T], b: &[T]) -> T {
    let mut sum = T::constant(0.0);
    for j in CONTRACTED_DIRECTIONS..a.len() {
        sum += a[j] * b[j];
    }
    sum
}

impl<T: SweepScalar> WideContracted<T> {
    fn like(&self) -> Self {
        Self(vec![T::constant(0.0); self.0.len()].into_boxed_slice())
    }
}

impl<T: SweepScalar> WideContracted<T> {
    /// The jet whose entries are `entries`, [`ContractedJet`]'s in its order.
    pub fn of_entries(entries: &[T]) -> Self {
        Self(entries.into())
    }
}

impl<T: SweepScalar> SmoothJet for WideContracted<T> {
    type Scalar = T;

    fn zero() -> Self {
        Self(vec![T::constant(0.0); AnyWidth::contracted_entries()].into_boxed_slice())
    }

    fn constant(value: T) -> Self {
        let mut jet = Self::zero();
        jet.0[0] = value;
        jet
    }

    fn value(&self) -> T {
        self.0[0]
    }

    #[inline]
    fn add_scaled(&mut self, factor: f64, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += b.times(factor);
        }
    }

    #[inline]
    fn add_product(&mut self, factor: T, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += factor * *b;
        }
    }

    #[inline]
    fn multiply(&self, other: &Self) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut jet = self.like();
        let out = &mut jet.0;
        for i in 0..x.len() {
            out[i] = x[0] * y[i] + y[0] * x[i];
        }
        out[0] = x[0] * y[0];
        out[CONTRACTED_SECOND] += wide_directions(x, y).times(2.0);
        jet
    }

    #[inline]
    fn unary(&self, outer: &[T; 4]) -> Self {
        let x = &self.0;
        let mut jet = self.like();
        let out = &mut jet.0;
        for i in 0..x.len() {
            out[i] = outer[1] * x[i];
        }
        out[0] = outer[0];
        out[CONTRACTED_SECOND] += outer[2] * wide_directions(x, x);
        jet
    }

    fn binary(&self, other: &Self, f: &BinaryJet<T>) -> Self {
        let (x, y) = (&self.0, &other.0);
        let mut jet = self.like();
        let out = &mut jet.0;
        for i in 0..x.len() {
            out[i] = f.d1[0] * x[i] + f.d1[1] * y[i];
        }
        out[0] = f.value;
        out[CONTRACTED_SECOND] += f.d2[0][0] * wide_directions(x, x)
            + f.d2[0][1].times(2.0) * wide_directions(x, y)
            + f.d2[1][1] * wide_directions(y, y);
        jet
    }
}

impl<T: SweepScalar> Cotangent for WideContracted<T> {
    fn entries(&self) -> &[T] {
        &self.0
    }

    fn entries_mut(&mut self) -> &mut [T] {
        &mut self.0
    }

    #[inline]
    fn pull_factor(other: &Self, out: &Self) -> Self {
        let (y, o) = (&other.0, &out.0);
        let mut jet = out.like();
        let back = &mut jet.0;
        for i in 0..o.len() {
            back[i] = y[0] * o[i];
        }
        back[0] += wide_directions(y, o) + y[1] * o[1];
        for j in CONTRACTED_DIRECTIONS..o.len() {
            back[j] += o[1].times(2.0) * y[j];
        }
        jet
    }

    #[inline]
    fn pull_unary(&self, outer: &[T; 4], out: &Self) -> Self {
        let (x, o) = (&self.0, &out.0);
        let mut jet = out.like();
        let back = &mut jet.0;
        for i in 0..o.len() {
            back[i] = outer[1] * o[i];
        }
        back[0] += outer[2] * (wide_directions(x, o) + o[1] * x[1])
            + outer[3] * o[1] * wide_directions(x, x);
        for j in CONTRACTED_DIRECTIONS..o.len() {
            back[j] += outer[2].times(2.0) * o[1] * x[j];
        }
        jet
    }

    fn pull_binary(arguments: [&Self; 2], f: &BinaryJet<T>, out: &Self) -> [Self; 2] {
        let o = &out.0;
        let x = arguments.map(|jet| &jet.0);
        let square = |m: usize, n: usize| wide_directions(x[m], x[n]);
        std::array::from_fn(|u| {
            let mut jet = out.like();
            let back = &mut jet.0;
            for i in 0..o.len() {
                back[i] = f.d1[u] * o[i];
            }
            for (m, argument) in x.iter().enumerate() {
                back[0] += f.d2[u][m] * (wide_directions(argument, o) + o[1] * argument[1]);
                for j in CONTRACTED_DIRECTIONS..o.len() {
                    back[j] += o[1].times(2.0) * f.d2[u][m] * argument[j];
                }
            }
            back[0] += o[1]
                * (f.d3[u] * square(0, 0)
                    + f.d3[u + 1].times(2.0) * square(0, 1)
                    + f.d3[u + 2] * square(1, 1));
            jet
        })
    }
}

/// A function of one slot.
#[derive(Debug, Clone, PartialEq)]
enum Unary {
    Exp,
    Tanh,
    Expit,
    Softplus,
    Reciprocal,
    /// Any other smooth operation of the tape, reading slot 0: differentiated by the tape's own
    /// rule for it.
    Probed(TapeOp),
}

/// `[phi, phi', phi'', phi''']` of the logistic function at `x`.
fn expit_outer(x: f64) -> [f64; 4] {
    use mantra_types::math::exp;
    let s = if x >= 0.0 {
        1.0 / (1.0 + exp(-x))
    } else {
        let e = exp(x);
        e / (1.0 + e)
    };
    let first = s * (1.0 - s);
    [
        s,
        first,
        first * (1.0 - 2.0 * s),
        first * (1.0 - 6.0 * first),
    ]
}

/// `op`, which reads its operands from slots `0..`, on the fixed carrier's coordinates.
fn probe<const M: usize, const P3: usize, const P4: usize>(
    op: &TapeOp,
    at: [f64; M],
) -> Result<HigherOrderFixed<M, P3, P4>> {
    let operands: [HigherOrderFixed<M, P3, P4>; M] =
        std::array::from_fn(|i| HigherOrderFixed::coordinate(at[i], i));
    let none: &[HigherOrderFixed<M, P3, P4>] = &[];
    let leaves = TapeLeaves::Slices {
        fixed: none,
        random: none,
        state: none,
    };
    execute_tape_op(op, &operands, M, leaves, HigherOrderFixed::zero_value(0.0))
}

impl Unary {
    fn outer(&self, x: f64) -> Result<[f64; 4]> {
        use mantra_types::math;
        Ok(match self {
            Self::Exp => [math::exp(x); 4],
            Self::Tanh => {
                let t = math::tanh(x);
                let first = 1.0 - t * t;
                [t, first, -2.0 * t * first, first * (6.0 * t * t - 2.0)]
            }
            Self::Expit => expit_outer(x),
            Self::Softplus => {
                let [s, first, second, _] = expit_outer(x);
                [
                    x.max(0.0) + math::ln_1p(math::exp(-x.abs())),
                    s,
                    first,
                    second,
                ]
            }
            Self::Reciprocal => {
                let r = 1.0 / x;
                [r, -r * r, 2.0 * r * r * r, -6.0 * r * r * r * r]
            }
            Self::Probed(op) => {
                let jet = probe::<1, 1, 0>(op, [x])?;
                [jet.value, jet.d1[0], jet.d2[0][0], jet.d3[0]]
            }
        })
    }

    /// `phi''''` at `x`, from `outer`, the derivatives below it.
    fn fourth(&self, x: f64, outer: &[f64; 4]) -> Result<f64> {
        Ok(match self {
            Self::Exp => outer[0],
            Self::Tanh => 8.0 * outer[0] * outer[1] * (2.0 - 3.0 * outer[0] * outer[0]),
            Self::Expit => outer[2] * (1.0 - 12.0 * outer[1]),
            Self::Softplus => outer[2] * (1.0 - 6.0 * outer[2]),
            Self::Reciprocal => 24.0 * outer[0].powi(5),
            Self::Probed(op) => probe::<1, 1, 1>(op, [x])?.d4[0],
        })
    }

    /// [`Self::outer`] at `x`, each derivative moving with it.
    #[inline]
    fn outer_at<T: SweepScalar>(&self, x: T) -> Result<[T; 4]> {
        let outer = self.outer(x.value())?;
        if !T::MOVES {
            return Ok(outer.map(T::constant));
        }
        let fourth = self.fourth(x.value(), &outer)?;
        let next = [outer[1], outer[2], outer[3], fourth];
        Ok(std::array::from_fn(|k| {
            T::moving(outer[k], &[(next[k], x)])
        }))
    }
}

/// `op`'s derivatives through third order at `at`, each moving with both arguments.
fn binary_at<T: SweepScalar>(op: &TapeOp, at: [T; 2]) -> Result<BinaryJet<T>> {
    let values = [at[0].value(), at[1].value()];
    if !T::MOVES {
        let f = probe::<2, 4, 0>(op, values)?;
        return Ok(HigherOrderFixed {
            value: T::constant(f.value),
            d1: f.d1.map(T::constant),
            d2: f.d2.map(|row| row.map(T::constant)),
            d3: f.d3.map(T::constant),
            d4: [],
        });
    }
    let f = probe::<2, 4, 5>(op, values)?;
    // Moving an argument appends its index: slot `s` of an order counts the second argument's.
    let moving =
        |value: f64, next: [f64; 2]| T::moving(value, &[(next[0], at[0]), (next[1], at[1])]);
    Ok(HigherOrderFixed {
        value: moving(f.value, f.d1),
        d1: std::array::from_fn(|a| moving(f.d1[a], f.d2[a])),
        d2: std::array::from_fn(|a| {
            std::array::from_fn(|b| moving(f.d2[a][b], [f.d3[a + b], f.d3[a + b + 1]]))
        }),
        d3: std::array::from_fn(|s| moving(f.d3[s], [f.d4[s], f.d4[s + 1]])),
        d4: [],
    })
}

type Slot = u32;

/// One operation; its result is the slot of its own position.
#[derive(Debug, Clone, PartialEq)]
enum Operation {
    Constant(f64),
    Fixed(usize),
    Random(usize),
    State(usize),
    /// `sum of terms[a] + sum over pairs of value(static) * moving`: a pair's first slot carries
    /// no derivative.
    Sum {
        terms: std::ops::Range<usize>,
        pairs: std::ops::Range<usize>,
    },
    Subtract(Slot, Slot),
    Negate(Slot),
    /// The first slot carries no derivative.
    Scale(Slot, Slot),
    Multiply(Slot, Slot),
    Unary(Unary, Slot),
    Binary(TapeOp, Slot, Slot),
}

impl Operation {
    fn renumber(
        &mut self,
        to: &[Slot],
        old: (&[Slot], &[(Slot, Slot)]),
        new: (&mut Vec<Slot>, &mut Vec<(Slot, Slot)>),
    ) {
        let map = |slot: &mut Slot| *slot = to[*slot as usize];
        match self {
            Self::Constant(_) | Self::Fixed(_) | Self::Random(_) | Self::State(_) => {}
            Self::Sum { terms, pairs } => {
                let (first_term, first_pair) = (new.0.len(), new.1.len());
                new.0
                    .extend(old.0[terms.clone()].iter().map(|&s| to[s as usize]));
                new.1.extend(
                    old.1[pairs.clone()]
                        .iter()
                        .map(|&(s, m)| (to[s as usize], to[m as usize])),
                );
                *terms = first_term..new.0.len();
                *pairs = first_pair..new.1.len();
            }
            Self::Negate(a) | Self::Unary(_, a) => map(a),
            Self::Subtract(a, b)
            | Self::Scale(a, b)
            | Self::Multiply(a, b)
            | Self::Binary(_, a, b) => {
                map(a);
                map(b);
            }
        }
    }
}

/// A tape laid out for the contracted walk and its transpose; see the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct ContractedTape {
    operations: Vec<Operation>,
    terms: Vec<Slot>,
    pairs: Vec<(Slot, Slot)>,
    /// Operations before this one do not read the state.
    first_stage: usize,
    outputs: Vec<Slot>,
    fixed_leaves: Vec<SemanticId>,
    random_leaves: Vec<SemanticId>,
    state_leaves: Vec<SemanticId>,
}

/// The operations while they are collected, in dependency order, each with what it reads.
#[derive(Default)]
struct Builder {
    operations: Vec<Operation>,
    terms: Vec<Slot>,
    pairs: Vec<(Slot, Slot)>,
    /// Whether the slot reads the state, and whether it carries a derivative (the state or a
    /// random effect).
    reads_state: Vec<bool>,
    moves: Vec<bool>,
}

impl Builder {
    fn push(&mut self, operation: Operation, reads: &[Slot]) -> Slot {
        let any = |flags: &[bool]| reads.iter().any(|&slot| flags[slot as usize]);
        let reads_state = matches!(operation, Operation::State(_)) || any(&self.reads_state);
        let moves =
            matches!(operation, Operation::State(_) | Operation::Random(_)) || any(&self.moves);
        self.operations.push(operation);
        self.reads_state.push(reads_state);
        self.moves.push(moves);
        (self.operations.len() - 1) as Slot
    }

    fn product(&mut self, a: Slot, b: Slot) -> Slot {
        let operation = match (self.moves[a as usize], self.moves[b as usize]) {
            (false, true) => Operation::Scale(a, b),
            (true, false) => Operation::Scale(b, a),
            _ => Operation::Multiply(a, b),
        };
        self.push(operation, &[a, b])
    }
}

impl ContractedTape {
    /// `tape` laid out for the walk, or why it is not covered.
    fn build(tape: &GenericOdeTape) -> std::result::Result<Self, String> {
        let nonsmooth = |what: &str| {
            Err(format!(
                "the expression uses `{what}`, which is not smooth; the contracted adjoint \
                 differentiates to third order"
            ))
        };
        let mut readers = vec![0usize; tape.ops.len()];
        for op in &tape.ops {
            if !matches!(op, TapeOp::Select { .. }) {
                for slot in tape_reverse::on_own_slots(op).1 {
                    readers[slot] += 1;
                }
            }
        }
        for &slot in &tape.output_slot {
            readers[slot] += 1;
        }
        let mut builder = Builder::default();
        // Where each of the tape's slots went.
        let mut at: Vec<Slot> = Vec::with_capacity(tape.ops.len());
        for op in &tape.ops {
            let slot = match op {
                TapeOp::Constant(value) => builder.push(Operation::Constant(*value), &[]),
                TapeOp::Fixed(_, index) => builder.push(Operation::Fixed(*index), &[]),
                TapeOp::RandomEffect(_, index) => builder.push(Operation::Random(*index), &[]),
                TapeOp::State(_, index) => builder.push(Operation::State(*index), &[]),
                TapeOp::Add(args) => {
                    let (first_term, first_pair) = (builder.terms.len(), builder.pairs.len());
                    let mut reads = Vec::with_capacity(args.len());
                    for &arg in args {
                        let slot = at[arg];
                        // A product with a constant factor that only this sum reads is taken into
                        // the sum; its own operation is left without a reader and dropped below.
                        match builder.operations[slot as usize] {
                            Operation::Scale(factor, moving) if readers[arg] == 1 => {
                                builder.pairs.push((factor, moving));
                                reads.extend([factor, moving]);
                            }
                            _ => {
                                builder.terms.push(slot);
                                reads.push(slot);
                            }
                        }
                    }
                    let operation = Operation::Sum {
                        terms: first_term..builder.terms.len(),
                        pairs: first_pair..builder.pairs.len(),
                    };
                    builder.push(operation, &reads)
                }
                TapeOp::Multiply(args) => match args.split_first() {
                    None => builder.push(Operation::Constant(1.0), &[]),
                    Some((&first, rest)) => rest
                        .iter()
                        .fold(at[first], |product, &arg| builder.product(product, at[arg])),
                },
                TapeOp::Subtract(a, b) => {
                    let (a, b) = (at[*a], at[*b]);
                    builder.push(Operation::Subtract(a, b), &[a, b])
                }
                TapeOp::Divide(a, b) => {
                    let (a, b) = (at[*a], at[*b]);
                    let inverse = builder.push(Operation::Unary(Unary::Reciprocal, b), &[b]);
                    builder.product(a, inverse)
                }
                TapeOp::Negate(a) => {
                    let a = at[*a];
                    builder.push(Operation::Negate(a), &[a])
                }
                TapeOp::Exp(a)
                | TapeOp::Tanh(a)
                | TapeOp::Expit(a)
                | TapeOp::Softplus(a)
                | TapeOp::Log1pExp(a)
                | TapeOp::Log(a)
                | TapeOp::Sin(a)
                | TapeOp::Cos(a)
                | TapeOp::Tan(a)
                | TapeOp::Asin(a)
                | TapeOp::Acos(a)
                | TapeOp::Atan(a)
                | TapeOp::Sinh(a)
                | TapeOp::Cosh(a)
                | TapeOp::Asinh(a)
                | TapeOp::Acosh(a)
                | TapeOp::Atanh(a)
                | TapeOp::Logit(a)
                | TapeOp::Lgamma(a)
                | TapeOp::Digamma(a)
                | TapeOp::Special(a, _)
                | TapeOp::Sqrt(a) => {
                    let a = at[*a];
                    let unary = match op {
                        TapeOp::Exp(_) => Unary::Exp,
                        TapeOp::Tanh(_) => Unary::Tanh,
                        TapeOp::Expit(_) => Unary::Expit,
                        TapeOp::Softplus(_) | TapeOp::Log1pExp(_) => Unary::Softplus,
                        other => Unary::Probed(tape_reverse::on_own_slots(other).0),
                    };
                    builder.push(Operation::Unary(unary, a), &[a])
                }
                TapeOp::Pow(a, b) | TapeOp::BoxCox(a, b) => {
                    let (a, b) = (at[*a], at[*b]);
                    let moved = tape_reverse::on_own_slots(op).0;
                    builder.push(Operation::Binary(moved, a, b), &[a, b])
                }
                TapeOp::Relu(_) => return nonsmooth("relu"),
                TapeOp::Abs(_) => return nonsmooth("abs"),
                TapeOp::Min(..) => return nonsmooth("min"),
                TapeOp::Max(..) => return nonsmooth("max"),
                TapeOp::Select { .. } => return nonsmooth("select"),
                TapeOp::LinearAlgebra { .. } => {
                    return Err(
                        "the expression solves a linear system (`linear_algebra`), whose \
                                third-order transpose the contracted adjoint does not write"
                            .into(),
                    )
                }
            };
            at.push(slot);
        }
        Ok(Self::laid_out(
            builder,
            tape.output_slot.iter().map(|&slot| at[slot]).collect(),
            tape,
        ))
    }

    /// The operations something reads, those that do not read the state first.
    fn laid_out(builder: Builder, outputs: Vec<Slot>, tape: &GenericOdeTape) -> Self {
        let mut wanted = vec![false; builder.operations.len()];
        for &slot in &outputs {
            wanted[slot as usize] = true;
        }
        for (slot, operation) in builder.operations.iter().enumerate().rev() {
            if !wanted[slot] {
                continue;
            }
            match operation {
                Operation::Constant(_)
                | Operation::Fixed(_)
                | Operation::Random(_)
                | Operation::State(_) => {}
                Operation::Sum { terms, pairs } => {
                    for &term in &builder.terms[terms.clone()] {
                        wanted[term as usize] = true;
                    }
                    for &(factor, moving) in &builder.pairs[pairs.clone()] {
                        wanted[factor as usize] = true;
                        wanted[moving as usize] = true;
                    }
                }
                Operation::Negate(a) | Operation::Unary(_, a) => wanted[*a as usize] = true,
                Operation::Subtract(a, b)
                | Operation::Scale(a, b)
                | Operation::Multiply(a, b)
                | Operation::Binary(_, a, b) => {
                    wanted[*a as usize] = true;
                    wanted[*b as usize] = true;
                }
            }
        }
        let count = builder.operations.len();
        let order: Vec<usize> = [false, true]
            .into_iter()
            .flat_map(|stage| {
                let (wanted, reads_state) = (&wanted, &builder.reads_state);
                (0..count).filter(move |&slot| wanted[slot] && reads_state[slot] == stage)
            })
            .collect();
        let mut to = vec![Slot::MAX; count];
        for (new, &old) in order.iter().enumerate() {
            to[old] = new as Slot;
        }
        let first_stage = order
            .iter()
            .filter(|&&slot| !builder.reads_state[slot])
            .count();
        let (mut terms, mut pairs) = (Vec::new(), Vec::new());
        let operations = order
            .iter()
            .map(|&old| {
                let mut operation = builder.operations[old].clone();
                operation.renumber(
                    &to,
                    (&builder.terms, &builder.pairs),
                    (&mut terms, &mut pairs),
                );
                operation
            })
            .collect();
        Self {
            operations,
            terms,
            pairs,
            first_stage,
            outputs: outputs.iter().map(|&slot| to[slot as usize]).collect(),
            fixed_leaves: tape.fixed_leaves.clone(),
            random_leaves: tape.random_leaves.clone(),
            state_leaves: tape.state_leaves.clone(),
        }
    }

    /// The fixed-effect and covariate leaves, in the order [`Self::begin`] takes them.
    pub fn fixed_leaves(&self) -> &[SemanticId] {
        &self.fixed_leaves
    }

    pub fn random_leaves(&self) -> &[SemanticId] {
        &self.random_leaves
    }

    pub fn state_leaves(&self) -> &[SemanticId] {
        &self.state_leaves
    }

    pub fn output_count(&self) -> usize {
        self.outputs.len()
    }

    /// Operations walked at each stage; the others are walked once per segment.
    pub fn stage_operations(&self) -> usize {
        self.operations.len() - self.first_stage
    }

    fn walk<J: SmoothJet>(
        &self,
        range: std::ops::Range<usize>,
        slots: &mut [J],
        leaf: impl Fn(&Operation) -> J,
    ) -> Result<()> {
        for slot in range {
            let operation = &self.operations[slot];
            let get = |at: &Slot| &slots[*at as usize];
            let value = match operation {
                Operation::Constant(value) => J::constant(J::Scalar::constant(*value)),
                Operation::Fixed(_) | Operation::Random(_) | Operation::State(_) => leaf(operation),
                Operation::Sum { terms, pairs } => {
                    let mut sum = J::zero();
                    for term in &self.terms[terms.clone()] {
                        sum.add_scaled(1.0, get(term));
                    }
                    for (factor, moving) in &self.pairs[pairs.clone()] {
                        sum.add_product(get(factor).value(), get(moving));
                    }
                    sum
                }
                Operation::Subtract(a, b) => {
                    let mut out = get(a).clone();
                    out.add_scaled(-1.0, get(b));
                    out
                }
                Operation::Negate(a) => {
                    let mut out = J::zero();
                    out.add_scaled(-1.0, get(a));
                    out
                }
                Operation::Scale(factor, a) => {
                    let mut out = J::zero();
                    out.add_product(get(factor).value(), get(a));
                    out
                }
                Operation::Multiply(a, b) => get(a).multiply(get(b)),
                Operation::Unary(unary, a) => {
                    let a = get(a);
                    a.unary(&unary.outer_at(a.value())?)
                }
                Operation::Binary(op, a, b) => {
                    let (a, b) = (get(a), get(b));
                    a.binary(b, &binary_at(op, [a.value(), b.value()])?)
                }
            };
            slots[slot] = value;
        }
        Ok(())
    }

    /// Walks what does not read the state, at the leaves of a segment. `slots` is kept for the
    /// segment's [`Self::stage`]s.
    pub fn begin<J: SmoothJet>(
        &self,
        fixed: &[J::Scalar],
        random: &[J],
        slots: &mut Vec<J>,
    ) -> Result<()> {
        slots.clear();
        slots.resize(self.operations.len(), J::zero());
        self.walk(0..self.first_stage, slots, |operation| match operation {
            Operation::Fixed(index) => J::constant(fixed[*index]),
            Operation::Random(index) => random[*index].clone(),
            _ => J::zero(),
        })
    }

    /// Walks the rest at `state`; the outputs are then read by [`Self::output`].
    pub fn stage<J: SmoothJet>(&self, state: &[J], slots: &mut [J]) -> Result<()> {
        self.walk(
            self.first_stage..self.operations.len(),
            slots,
            |operation| match operation {
                Operation::State(index) => state[*index].clone(),
                _ => J::zero(),
            },
        )
    }

    pub fn output<J: SmoothJet>(&self, index: usize, slots: &[J]) -> J {
        slots[self.outputs[index] as usize].clone()
    }

    fn pull<J: Cotangent>(
        &self,
        range: std::ops::Range<usize>,
        slots: &[J],
        back: &mut [J],
        mut leaf: impl FnMut(&Operation, &J),
    ) -> Result<()> {
        let get = |at: &Slot| &slots[*at as usize];
        for slot in range.rev() {
            let out = back[slot].clone();
            if out.is_zero() {
                continue;
            }
            match &self.operations[slot] {
                Operation::Constant(_) => {}
                operation @ (Operation::Fixed(_) | Operation::Random(_) | Operation::State(_)) => {
                    leaf(operation, &out)
                }
                Operation::Sum { terms, pairs } => {
                    for &term in &self.terms[terms.clone()] {
                        back[term as usize].add_scaled(1.0, &out);
                    }
                    for (factor, moving) in &self.pairs[pairs.clone()] {
                        let weight = get(factor).value();
                        back[*factor as usize].add_scaled(1.0, &J::pull_factor(get(moving), &out));
                        back[*moving as usize].add_product(weight, &out);
                    }
                }
                Operation::Subtract(a, b) => {
                    back[*a as usize].add_scaled(1.0, &out);
                    back[*b as usize].add_scaled(-1.0, &out);
                }
                Operation::Negate(a) => back[*a as usize].add_scaled(-1.0, &out),
                Operation::Scale(factor, a) => {
                    let weight = get(factor).value();
                    back[*factor as usize].add_scaled(1.0, &J::pull_factor(get(a), &out));
                    back[*a as usize].add_product(weight, &out);
                }
                Operation::Multiply(a, b) => {
                    let (x, y) = (get(a), get(b));
                    let (to_a, to_b) = (J::pull_factor(y, &out), J::pull_factor(x, &out));
                    back[*a as usize].add_scaled(1.0, &to_a);
                    back[*b as usize].add_scaled(1.0, &to_b);
                }
                Operation::Unary(unary, a) => {
                    let x = get(a);
                    let pulled = x.pull_unary(&unary.outer_at(x.value())?, &out);
                    back[*a as usize].add_scaled(1.0, &pulled);
                }
                Operation::Binary(op, a, b) => {
                    let (x, y) = (get(a), get(b));
                    let f = binary_at(op, [x.value(), y.value()])?;
                    let [to_a, to_b] = J::pull_binary([x, y], &f, &out);
                    back[*a as usize].add_scaled(1.0, &to_a);
                    back[*b as usize].add_scaled(1.0, &to_b);
                }
            }
        }
        Ok(())
    }

    /// Clears the cotangents of a segment.
    pub fn begin_pull<J: Cotangent>(&self, back: &mut Vec<J>) {
        back.clear();
        back.resize(self.operations.len(), J::zero());
    }

    /// Sweeps one stage back from the outputs' cotangents: adds the state leaves' cotangents to
    /// `state`, and leaves what reaches the segment's own operations in `back` until
    /// [`Self::end_pull`]. `slots` holds the stage's walk.
    pub fn pull_stage<J: Cotangent>(
        &self,
        slots: &[J],
        outputs: &[J],
        back: &mut [J],
        state: &mut [J],
    ) -> Result<()> {
        back[self.first_stage..].fill(J::zero());
        for (&slot, cotangent) in self.outputs.iter().zip(outputs) {
            back[slot as usize].add_scaled(1.0, cotangent);
        }
        self.pull(
            self.first_stage..self.operations.len(),
            slots,
            back,
            |operation, out| {
                if let Operation::State(index) = operation {
                    state[*index].add_scaled(1.0, out);
                }
            },
        )
    }

    /// Sweeps the segment's own operations back once, adding the fixed and random leaves'
    /// cotangents to `fixed` and `random`.
    pub fn end_pull<J: Cotangent>(
        &self,
        slots: &[J],
        back: &mut [J],
        fixed: &mut [J],
        random: &mut [J],
    ) -> Result<()> {
        self.pull(
            0..self.first_stage,
            slots,
            back,
            |operation, out| match operation {
                Operation::Fixed(index) => fixed[*index].add_scaled(1.0, out),
                Operation::Random(index) => random[*index].add_scaled(1.0, out),
                _ => {}
            },
        )
    }
}

impl ExecutableModelPlan {
    /// The `generic_ode` component's right-hand side laid out for the contracted walk (issue
    /// #455), one output per compartment, or why it is not covered.
    pub fn contracted_dynamics(&self) -> std::result::Result<ContractedTape, String> {
        match &self.kernel {
            CompiledComponent::GenericOde(kernel) => ContractedTape::build(&kernel.tape),
            _ => Err("the structural component is not a `generic_ode`".into()),
        }
    }

    /// What `endpoint` observes, laid out likewise with one output; `None` for an endpoint that
    /// observes a compartment as it is.
    pub fn contracted_readout(
        &self,
        endpoint: usize,
    ) -> std::result::Result<Option<ContractedTape>, String> {
        let compiled = &self.endpoints[endpoint];
        if compiled.compartment_index.is_some() {
            return Ok(None);
        }
        let output = compiled
            .output
            .and_then(|output| self.outputs.get(output))
            .ok_or_else(|| {
                "an endpoint observes neither a compartment nor an output".to_string()
            })?;
        let definitions: BTreeMap<SemanticId, &Expression> = self
            .individual_parameter_definitions
            .iter()
            .map(|(id, expression)| (id.clone(), expression))
            .collect();
        let tape = build_generic_ode_tape(std::slice::from_ref(&output.expression), &definitions)
            .map_err(|error| error.to_string())?;
        ContractedTape::build(&tape).map(Some)
    }

    /// The values the state starts at or an assignment sets (`Self::initial_state`, a
    /// [`CompiledAssignment`]'s), laid out likewise with one output per entry of `values`. They
    /// read no state, so the walk is [`ContractedTape::begin`]'s alone.
    pub fn contracted_state_values(
        &self,
        values: &[CompiledInitialValue],
    ) -> std::result::Result<ContractedTape, String> {
        let definitions: BTreeMap<SemanticId, &Expression> = self
            .individual_parameter_definitions
            .iter()
            .map(|(id, expression)| (id.clone(), expression))
            .collect();
        let expressions: Vec<Expression> = values
            .iter()
            .map(|entry| match &entry.source {
                InitialValueSource::Literal { value } => Expression::Constant { value: *value },
                InitialValueSource::Individual { id } => Expression::Individual { id: id.clone() },
            })
            .collect();
        let tape = build_generic_ode_tape(&expressions, &definitions)
            .map_err(|error| error.to_string())?;
        ContractedTape::build(&tape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x` is a state, `e` a random effect and `p`, `k` fixed: every operation the walk writes out
    /// or probes, over an output that reads each leaf by several paths.
    fn tape() -> ContractedTape {
        let id = |name: &str| SemanticId(name.into());
        let parse = |json: serde_json::Value| -> Expression {
            serde_json::from_value(json).expect("an expression")
        };
        let fixed = |name: &str| serde_json::json!({"op": "fixed", "id": name});
        let x = serde_json::json!({"op": "state", "id": "x"});
        let e = serde_json::json!({"op": "random_effect", "id": "e"});
        let neuron = serde_json::json!({"op": "add", "args": [
            fixed("k"),
            {"op": "multiply", "args": [fixed("p"), x]},
            {"op": "multiply", "args": [fixed("k"), e, x]}]});
        let first = parse(serde_json::json!({"op": "add", "args": [
            {"op": "tanh", "arg": neuron},
            {"op": "divide",
             "numerator": {"op": "multiply", "args": [fixed("p"), {"op": "exp", "arg": e}, x]},
             "denominator": {"op": "add", "args": [fixed("k"), x]}},
            {"op": "negate", "arg": {"op": "softplus", "arg": neuron}}]}));
        let second = parse(serde_json::json!({"op": "subtract",
            "left": {"op": "pow", "base": x, "exponent": {"op": "add", "args": [fixed("p"), e]}},
            "right": {"op": "multiply", "args": [
                {"op": "expit", "arg": neuron},
                {"op": "sin", "arg": {"op": "log", "arg": x}},
                {"op": "sqrt", "arg": fixed("k")}]}}));
        let raw = build_generic_ode_tape(&[first, second], &BTreeMap::new()).unwrap();
        assert_eq!(raw.state_leaves, [id("x")]);
        ContractedTape::build(&raw).unwrap()
    }

    /// `[fixed..., random, state]` in the tape's leaf order.
    fn point(tape: &ContractedTape) -> ([f64; 2], f64, f64) {
        let at = |id: &SemanticId| if id.0 == "p" { 0.7 } else { 1.3 };
        let fixed = [at(&tape.fixed_leaves[0]), at(&tape.fixed_leaves[1])];
        (fixed, 0.31, 1.9)
    }

    /// The outputs' second-order jet over `(e, x)`, the two leaves that move.
    fn outputs(tape: &ContractedTape, fixed: [f64; 2], e: f64, x: f64) -> [EtaJet<2, 6>; 2] {
        let mut slots = Vec::new();
        tape.begin(&fixed, &[EtaJet::coordinate(e, 0)], &mut slots)
            .unwrap();
        tape.stage(&[EtaJet::coordinate(x, 1)], &mut slots).unwrap();
        [tape.output(0, &slots), tape.output(1, &slots)]
    }

    #[test]
    fn the_written_derivatives_are_the_tape_s_own() {
        for (unary, op) in [
            (Unary::Exp, TapeOp::Exp(0)),
            (Unary::Tanh, TapeOp::Tanh(0)),
            (Unary::Expit, TapeOp::Expit(0)),
            (Unary::Softplus, TapeOp::Softplus(0)),
            (Unary::Softplus, TapeOp::Log1pExp(0)),
        ] {
            for x in [-3.1, -0.4, 0.2, 2.7] {
                let written = unary.outer(x).unwrap();
                let probed = Unary::Probed(op.clone()).outer(x).unwrap();
                for (a, b) in written.iter().zip(&probed) {
                    assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0), "{op:?} {a} {b}");
                }
            }
        }
        let reciprocal = Unary::Reciprocal.outer(-1.7).unwrap();
        let power = probe::<2, 4, 0>(&TapeOp::Divide(0, 1), [1.0, -1.7]).unwrap();
        for (a, b) in reciprocal
            .iter()
            .zip([power.value, power.d1[1], power.d2[1][1], power.d3[3]])
        {
            assert!((a - b).abs() <= 1e-14 * b.abs().max(1.0), "{a} {b}");
        }
    }

    /// The contracted walk is the second-order walk contracted with the directions, and the sweep
    /// is the gradient of `a . v + b . l` by central differences of that walk: every leaf's
    /// cotangent of the value, of each direction and of the second derivative.
    #[test]
    fn the_sweep_is_the_transpose_of_the_contracted_walk() {
        let tape = tape();
        let (fixed, e, x) = point(&tape);
        // Two directions in `(e, x)`, and a second derivative of `x` of its own.
        let d = [[0.8, -0.3], [0.5, 1.1]];
        let curvature = 0.45;
        let walk = |fixed: [f64; 2], random: ContractedJet<4>, state: ContractedJet<4>| {
            let mut slots = Vec::new();
            tape.begin(&fixed, &[random], &mut slots).unwrap();
            tape.stage(&[state], &mut slots).unwrap();
            ([0, 1].map(|i| tape.output(i, &slots)), slots)
        };
        let random = ContractedJet([e, 0.0, d[0][0], d[1][0]]);
        let state = ContractedJet([x, curvature, d[0][1], d[1][1]]);
        let (contracted, slots) = walk(fixed, random, state);
        for (jet, contracted) in outputs(&tape, fixed, e, x).iter().zip(&contracted) {
            let g = jet.gradient();
            let mut second = g[1] * curvature;
            jet.for_each_second(|a, b, h| {
                let times = if a == b { 1.0 } else { 2.0 };
                second += times * h * d.iter().map(|d| d[a] * d[b]).sum::<f64>();
            });
            let expected = [
                jet.value(),
                second,
                g[0] * d[0][0] + g[1] * d[0][1],
                g[0] * d[1][0] + g[1] * d[1][1],
            ];
            for (a, b) in contracted.0.iter().zip(expected) {
                assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} {b}");
            }
        }

        let weights = [
            ContractedJet([0.9, 0.5, -0.2, 0.4]),
            ContractedJet([-1.2, 0.35, 0.6, 0.1]),
        ];
        let scalar = |fixed, random, state| -> f64 {
            let (out, _) = walk(fixed, random, state);
            out.iter()
                .zip(&weights)
                .flat_map(|(o, w)| o.0.iter().zip(&w.0).map(|(a, b)| a * b))
                .sum()
        };
        let mut back = Vec::new();
        tape.begin_pull(&mut back);
        let mut to_state = [ContractedJet::zero(); 1];
        let mut to_fixed = [ContractedJet::zero(); 2];
        let mut to_random = [ContractedJet::zero(); 1];
        tape.pull_stage(&slots, &weights, &mut back, &mut to_state)
            .unwrap();
        tape.end_pull(&slots, &mut back, &mut to_fixed, &mut to_random)
            .unwrap();
        let h = 1e-5;
        let near = |name: &str, given: f64, difference: f64| {
            assert!(
                (given - difference).abs() <= 1e-8 * difference.abs().max(1.0),
                "{name}: {given} {difference}"
            );
        };
        for i in 0..2 {
            let moved = |by: f64| {
                let mut fixed = fixed;
                fixed[i] += by;
                scalar(fixed, random, state)
            };
            near(
                "fixed",
                to_fixed[i].0[0],
                (moved(h) - moved(-h)) / (2.0 * h),
            );
        }
        for entry in 0..4 {
            let moved = |by: f64| {
                let mut leaf = random;
                leaf.0[entry] += by;
                scalar(fixed, leaf, state)
            };
            near(
                "random",
                to_random[0].0[entry],
                (moved(h) - moved(-h)) / (2.0 * h),
            );
            let moved = |by: f64| {
                let mut leaf = state;
                leaf.0[entry] += by;
                scalar(fixed, random, leaf)
            };
            near(
                "state",
                to_state[0].0[entry],
                (moved(h) - moved(-h)) / (2.0 * h),
            );
        }
    }

    /// Every leaf's cotangent, `[state, fixed..., random]`, from the outputs' `weights`.
    fn swept<const C: usize>(
        tape: &ContractedTape,
        fixed: &[f64],
        random: &[f64],
        state: f64,
        weights: &[ContractedJet<C>],
    ) -> Vec<ContractedJet<C>> {
        let random: Vec<_> = random.iter().map(|&e| ContractedJet::constant(e)).collect();
        let (mut slots, mut back) = (Vec::new(), Vec::new());
        tape.begin(fixed, &random, &mut slots).unwrap();
        tape.stage(&[ContractedJet::constant(state)], &mut slots)
            .unwrap();
        tape.begin_pull(&mut back);
        let mut to_state = vec![ContractedJet::zero()];
        let mut to_fixed = vec![ContractedJet::zero(); fixed.len()];
        let mut to_random = vec![ContractedJet::zero(); random.len()];
        tape.pull_stage(&slots, weights, &mut back, &mut to_state)
            .unwrap();
        tape.end_pull(&slots, &mut back, &mut to_fixed, &mut to_random)
            .unwrap();
        [to_state, to_fixed, to_random].concat()
    }

    /// One carrier is the gradient of the wider sweep at no direction, to the bit; and where a
    /// second derivative overflows and the first does not, the gradient the wider sweep loses to
    /// `inf * 0` (issue #484).
    #[test]
    fn one_carrier_is_the_gradient_of_the_wider_sweep() {
        let tape = tape();
        let (fixed, e, x) = point(&tape);
        for weights in [[0.9, -1.2], [0.0, 1.0], [-0.0, 3e-320]] {
            let one = swept(&tape, &fixed, &[e], x, &weights.map(|w| ContractedJet([w])));
            let two = weights.map(|w| ContractedJet([w, 0.5 * w]));
            let two = swept(&tape, &fixed, &[e], x, &two);
            for (one, two) in one.iter().zip(&two) {
                assert_eq!(one.0[0].to_bits(), two.0[0].to_bits());
            }
        }

        // `1 / x` near zero: its second derivative overflows and its first does not.
        let inverse = Expression::Divide {
            numerator: Box::new(Expression::Constant { value: 1.0 }),
            denominator: Box::new(Expression::State {
                id: SemanticId("x".into()),
            }),
        };
        let raw = build_generic_ode_tape(&[inverse], &BTreeMap::new()).unwrap();
        let tape = ContractedTape::build(&raw).unwrap();
        let one = swept(&tape, &[], &[], 1e-110, &[ContractedJet([1.0])]);
        assert!((one[0].0[0] / -1e220 - 1.0).abs() < 1e-14);
        let two = swept(&tape, &[], &[], 1e-110, &[ContractedJet([1.0, 0.5])]);
        assert!(two[0].0[0].is_nan());
    }

    #[test]
    fn a_nonsmooth_operation_is_refused_by_name() {
        let arg = Box::new(Expression::State {
            id: SemanticId("x".into()),
        });
        for (expression, name) in [
            (Expression::Relu { arg: arg.clone() }, "relu"),
            (Expression::Abs { arg: arg.clone() }, "abs"),
        ] {
            let raw = build_generic_ode_tape(&[expression], &BTreeMap::new()).unwrap();
            let refusal = ContractedTape::build(&raw).unwrap_err();
            assert!(refusal.contains(&format!("`{name}`")), "{refusal}");
        }
    }
}
