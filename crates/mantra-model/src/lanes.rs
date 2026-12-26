//! Lanes: several independent evaluations carried through one pass (issue #17).
//!
//! A kernel pass over one subject at one parameter vector is a fixed sequence of arithmetic on a
//! derivative carrier. The same sequence serves several subjects, or several parameter vectors of
//! one subject, when every number in it becomes a short array with one entry per evaluation: a
//! **lane**. That is the form a vector unit or an accelerator executes, and this module is the
//! arithmetic it needs, on this machine's CPU and with no dependency.
//!
//! **One lane is one scalar evaluation, bit for bit.** A lane operation applies the scalar
//! operation to each lane on its own, in the scalar order: no lane reads another, nothing is
//! reassociated or fused, and an elementary function is the scalar function called once per lane.
//! The fixed-width carriers are written once over [`LaneScalar`] (`fixed_jet.rs`), so the scalar
//! carrier and its lane form are the same source instantiated at `f64` and at [`F64x`].
//!
//! **Where a scalar kernel branches on a value, a lane kernel selects.** [`JetAlgebra`] is the
//! part of [`DualNumber`] a closed-form kernel computes with, with the value a mask is taken of
//! in place of the value an `if` reads. [`branch`] is the one construct: with a scalar carrier
//! its mask is a `bool` and exactly one arm runs, as an `if` would; with lanes it runs the one
//! arm every lane agrees on, or both and takes each lane's own. Every [`DualNumber`] is a
//! [`JetAlgebra`] of one lane through the blanket implementation below, so a kernel written over
//! [`JetAlgebra`] is the kernel every scalar caller runs.
//!
//! The two traits name their shared operations alike (`add`, `multiply`, `exp`, ...) so that a
//! kernel moves from one to the other by its bound. A module must therefore not bring both into
//! method scope: name `JetAlgebra` by path in a bound and leave it out of `use`, or the compiler
//! reports every such call as ambiguous.

use mantra_types::math;
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::DualNumber;

/// One truth value per lane.
pub trait LaneMask: Copy + Debug + PartialEq {
    fn splat(value: bool) -> Self;
    fn from_lanes(lane: impl FnMut(usize) -> bool) -> Self;
    /// Every lane is set.
    fn all(self) -> bool;
    /// At least one lane is set.
    fn any(self) -> bool;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
    fn not(self) -> Self;
    fn lane(self, lane: usize) -> bool;
    /// `self.and(other())`, with `other` evaluated only if a lane is still set: on one lane the
    /// short-circuit `&&`.
    #[inline]
    fn and_then(self, other: impl FnOnce() -> Self) -> Self {
        if self.any() {
            self.and(other())
        } else {
            self
        }
    }
}

impl LaneMask for bool {
    #[inline]
    fn splat(value: bool) -> Self {
        value
    }

    #[inline]
    fn from_lanes(mut lane: impl FnMut(usize) -> bool) -> Self {
        lane(0)
    }

    #[inline]
    fn all(self) -> bool {
        self
    }

    #[inline]
    fn any(self) -> bool {
        self
    }

    #[inline]
    fn and(self, other: Self) -> Self {
        self & other
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        self | other
    }

    #[inline]
    fn not(self) -> Self {
        !self
    }

    #[inline]
    fn lane(self, _lane: usize) -> bool {
        self
    }
}

/// The mask of [`F64x`]: one `bool` per lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskX<const L: usize>(pub [bool; L]);

impl<const L: usize> LaneMask for MaskX<L> {
    #[inline]
    fn splat(value: bool) -> Self {
        Self([value; L])
    }

    #[inline]
    fn from_lanes(lane: impl FnMut(usize) -> bool) -> Self {
        Self(std::array::from_fn(lane))
    }

    #[inline]
    fn all(self) -> bool {
        self.0.iter().all(|&lane| lane)
    }

    #[inline]
    fn any(self) -> bool {
        self.0.iter().any(|&lane| lane)
    }

    #[inline]
    fn and(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane] & other.0[lane]))
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane] | other.0[lane]))
    }

    #[inline]
    fn not(self) -> Self {
        Self(std::array::from_fn(|lane| !self.0[lane]))
    }

    #[inline]
    fn lane(self, lane: usize) -> bool {
        self.0[lane]
    }
}

/// The number a fixed-width carrier is made of: an `f64`, or one `f64` per lane.
///
/// Every operation acts on each lane as the `f64` operation of the same name does, so a lane of
/// a result holds the bits the scalar computation of that lane gives.
pub trait LaneScalar:
    Copy
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    type Mask: LaneMask;
    const LANES: usize;

    /// `value` in every lane.
    fn splat(value: f64) -> Self;
    fn from_lanes(lane: impl FnMut(usize) -> f64) -> Self;
    fn lane(self, lane: usize) -> f64;
    fn exp(self) -> Self;
    /// `f64::ln`.
    fn ln(self) -> Self;
    /// `f64::powi(2)`, the call the scalar carriers make.
    fn squared(self) -> Self;
    fn abs(self) -> Self;
    fn less_than(self, other: Self) -> Self::Mask;
    fn at_most(self, other: Self) -> Self::Mask;
    /// `==` on `f64`: the two zeros are equal and a NaN equals nothing.
    fn equals(self, other: Self) -> Self::Mask;
    fn is_finite(self) -> Self::Mask;
    /// Exactly `+0.0`: `-0.0` compares equal to zero and is not it.
    fn is_positive_zero(self) -> Self::Mask;
    /// The lanes whose magnitude is at most `bound` (a NaN's is not), or `None` from a scalar
    /// that does not answer: the recording scalar, whose answer would be a guard of its program
    /// (issue #434). A kernel asking it computes what the answer would have let it leave out.
    fn within_magnitude(self, bound: f64) -> Option<Self::Mask>;
    /// Each lane of `when_set` where the mask is set and of `otherwise` where it is not.
    fn select(mask: Self::Mask, when_set: Self, otherwise: Self) -> Self;
    /// [`crate::binary_scale::binary_scale`] of each lane (issue #356): the power of two a
    /// carrier divides a lane by before a rule whose terms would leave the normal numbers. A
    /// recording carries it as a call of the program (issue #425) rather than a value host code
    /// read.
    #[inline]
    fn binary_scale(self) -> Self {
        Self::from_lanes(|lane| crate::binary_scale::binary_scale(self.lane(lane)))
    }
    /// [`crate::special_functions::ln_ndtr`] of each lane, a call of the program in a recording.
    #[inline]
    fn ln_ndtr(self) -> Self {
        Self::from_lanes(|lane| crate::special_functions::ln_ndtr(self.lane(lane)))
    }
    /// `f64::sqrt` of each lane, a call of the program in a recording.
    #[inline]
    fn sqrt(self) -> Self {
        Self::from_lanes(|lane| self.lane(lane).sqrt())
    }
}

impl LaneScalar for f64 {
    type Mask = bool;
    const LANES: usize = 1;

    #[inline]
    fn splat(value: f64) -> Self {
        value
    }

    #[inline]
    fn from_lanes(mut lane: impl FnMut(usize) -> f64) -> Self {
        lane(0)
    }

    #[inline]
    fn lane(self, _lane: usize) -> f64 {
        self
    }

    #[inline]
    fn exp(self) -> Self {
        math::exp(self)
    }

    #[inline]
    fn ln(self) -> Self {
        math::ln(self)
    }

    #[inline]
    fn squared(self) -> Self {
        self.powi(2)
    }

    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }

    #[inline]
    fn less_than(self, other: Self) -> bool {
        self < other
    }

    #[inline]
    fn at_most(self, other: Self) -> bool {
        self <= other
    }

    #[inline]
    fn equals(self, other: Self) -> bool {
        self == other
    }

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline]
    fn is_positive_zero(self) -> bool {
        crate::is_positive_zero(self)
    }

    #[inline]
    fn within_magnitude(self, bound: f64) -> Option<bool> {
        Some(self.abs() <= bound)
    }

    #[inline]
    fn select(mask: bool, when_set: Self, otherwise: Self) -> Self {
        if mask {
            when_set
        } else {
            otherwise
        }
    }
}

/// `L` lanes of `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct F64x<const L: usize>(pub [f64; L]);

macro_rules! lane_binary {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident, $op:tt) => {
        impl<const L: usize> $trait for F64x<L> {
            type Output = Self;

            #[inline]
            fn $method(self, other: Self) -> Self {
                Self(std::array::from_fn(|lane| self.0[lane] $op other.0[lane]))
            }
        }

        impl<const L: usize> $assign_trait for F64x<L> {
            #[inline]
            fn $assign_method(&mut self, other: Self) {
                *self = *self $op other;
            }
        }
    };
}

lane_binary!(Add, add, AddAssign, add_assign, +);
lane_binary!(Sub, sub, SubAssign, sub_assign, -);
lane_binary!(Mul, mul, MulAssign, mul_assign, *);
lane_binary!(Div, div, DivAssign, div_assign, /);

impl<const L: usize> Neg for F64x<L> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(std::array::from_fn(|lane| -self.0[lane]))
    }
}

impl<const L: usize> LaneScalar for F64x<L> {
    type Mask = MaskX<L>;
    const LANES: usize = L;

    #[inline]
    fn splat(value: f64) -> Self {
        Self([value; L])
    }

    #[inline]
    fn from_lanes(lane: impl FnMut(usize) -> f64) -> Self {
        Self(std::array::from_fn(lane))
    }

    #[inline]
    fn lane(self, lane: usize) -> f64 {
        self.0[lane]
    }

    #[inline]
    fn exp(self) -> Self {
        Self(std::array::from_fn(|lane| math::exp(self.0[lane])))
    }

    #[inline]
    fn ln(self) -> Self {
        Self(std::array::from_fn(|lane| math::ln(self.0[lane])))
    }

    #[inline]
    fn squared(self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].powi(2)))
    }

    #[inline]
    fn abs(self) -> Self {
        Self(std::array::from_fn(|lane| self.0[lane].abs()))
    }

    #[inline]
    fn less_than(self, other: Self) -> MaskX<L> {
        MaskX(std::array::from_fn(|lane| self.0[lane] < other.0[lane]))
    }

    #[inline]
    fn at_most(self, other: Self) -> MaskX<L> {
        MaskX(std::array::from_fn(|lane| self.0[lane] <= other.0[lane]))
    }

    #[inline]
    fn equals(self, other: Self) -> MaskX<L> {
        MaskX(std::array::from_fn(|lane| self.0[lane] == other.0[lane]))
    }

    #[inline]
    fn is_finite(self) -> MaskX<L> {
        MaskX(std::array::from_fn(|lane| self.0[lane].is_finite()))
    }

    #[inline]
    fn is_positive_zero(self) -> MaskX<L> {
        MaskX(std::array::from_fn(|lane| {
            crate::is_positive_zero(self.0[lane])
        }))
    }

    #[inline]
    fn within_magnitude(self, bound: f64) -> Option<MaskX<L>> {
        Some(MaskX(std::array::from_fn(|lane| {
            self.0[lane].abs() <= bound
        })))
    }

    #[inline]
    fn select(mask: MaskX<L>, when_set: Self, otherwise: Self) -> Self {
        Self(std::array::from_fn(|lane| {
            if mask.0[lane] {
                when_set.0[lane]
            } else {
                otherwise.0[lane]
            }
        }))
    }
}

/// The mask of a carrier's scalar.
pub type MaskOf<T> = <<T as JetAlgebra>::Scalar as LaneScalar>::Mask;

/// What a closed-form kernel computes with: the total operations of [`DualNumber`], over a
/// carrier of one lane or of several. See the module documentation.
pub trait JetAlgebra: Clone {
    type Scalar: LaneScalar;

    /// `value` in every lane, with zero derivatives.
    fn constant(value: f64, dimension: usize) -> Self;
    /// `value`, with zero derivatives.
    fn from_value(value: Self::Scalar, dimension: usize) -> Self;
    fn value(&self) -> Self::Scalar;
    fn dimension(&self) -> usize;
    fn add(&self, other: &Self) -> Self;
    fn subtract(&self, other: &Self) -> Self;
    fn multiply(&self, other: &Self) -> Self;
    fn divide(&self, other: &Self) -> Self;
    /// `self * factor`, the same factor in every lane.
    fn scale(&self, factor: f64) -> Self;
    /// `self * factor`, each lane by its own factor.
    fn scale_by(&self, factor: Self::Scalar) -> Self;
    fn exp(&self) -> Self;
    /// [`DualNumber::log`] in every lane, and the lanes in which the scalar carrier reports an
    /// error (a value that is not positive). What such a lane holds is not a result: a kernel
    /// that takes it has met what its scalar loop reports.
    fn log(&self) -> (Self, MaskOf<Self>);
    fn add_owned(self, other: &Self) -> Self;
    fn subtract_owned(self, other: &Self) -> Self;
    fn multiply_owned(self, other: &Self) -> Self;
    fn divide_owned(self, other: &Self) -> Self;
    fn scale_owned(self, factor: f64) -> Self;
    fn scale_by_owned(self, factor: Self::Scalar) -> Self;
    fn exp_owned(self) -> Self;
    /// The lanes whose value and every derivative entry is finite.
    fn is_finite(&self) -> MaskOf<Self>;
    /// The lanes in which the scalar carrier answers [`DualNumber::is_exact_zero`]: exactly
    /// those, since a kernel that leaves a term out where it holds and one that computes the
    /// term do not return the same bits.
    fn is_exact_zero(&self) -> MaskOf<Self>;
    /// The lanes whose value and every derivative entry is `+0.0`
    /// ([`DualNumber::is_positive_zero`]). A carrier may answer unset for a lane that is: the
    /// kernel then computes the term it could have left out.
    fn is_positive_zero(&self) -> MaskOf<Self>;
    /// The lanes whose value and every derivative entry are at most `bound` in magnitude (a
    /// NaN's is not), or `None` from a carrier that does not answer
    /// ([`LaneScalar::within_magnitude`], [`DualNumber::entries_within`]): a kernel then
    /// computes what the bound would have shown it need not.
    fn entries_within(&self, bound: f64) -> Option<MaskOf<Self>> {
        let _ = bound;
        None
    }
    /// [`DualNumber::value_for_sign`] in every lane: the value, whose sign and zeros a lane
    /// carrier holds as they are.
    fn value_for_sign(&self) -> Self::Scalar {
        self.value()
    }
    /// [`DualNumber::add_positive_zero_owned`], in every lane.
    fn add_positive_zero_owned(self) -> Self;
    /// Each lane of `when_set` where the mask is set and of `otherwise` where it is not, value
    /// and every derivative entry.
    fn select(mask: MaskOf<Self>, when_set: &Self, otherwise: &Self) -> Self;
}

impl<T: DualNumber> JetAlgebra for T {
    type Scalar = f64;

    #[inline]
    fn constant(value: f64, dimension: usize) -> Self {
        <T as DualNumber>::constant(value, dimension)
    }

    #[inline]
    fn from_value(value: f64, dimension: usize) -> Self {
        <T as DualNumber>::constant(value, dimension)
    }

    #[inline]
    fn value(&self) -> f64 {
        DualNumber::value(self)
    }

    #[inline]
    fn dimension(&self) -> usize {
        DualNumber::dimension(self)
    }

    #[inline]
    fn add(&self, other: &Self) -> Self {
        DualNumber::add(self, other)
    }

    #[inline]
    fn subtract(&self, other: &Self) -> Self {
        DualNumber::subtract(self, other)
    }

    #[inline]
    fn multiply(&self, other: &Self) -> Self {
        DualNumber::multiply(self, other)
    }

    #[inline]
    fn divide(&self, other: &Self) -> Self {
        DualNumber::divide(self, other)
    }

    #[inline]
    fn scale(&self, factor: f64) -> Self {
        DualNumber::scale(self, factor)
    }

    #[inline]
    fn scale_by(&self, factor: f64) -> Self {
        DualNumber::scale(self, factor)
    }

    #[inline]
    fn exp(&self) -> Self {
        DualNumber::exp(self)
    }

    #[inline]
    fn log(&self) -> (Self, bool) {
        match DualNumber::log(self) {
            Ok(log) => (log, false),
            Err(_) => (self.clone(), true),
        }
    }

    #[inline]
    fn add_owned(self, other: &Self) -> Self {
        DualNumber::add_owned(self, other)
    }

    #[inline]
    fn subtract_owned(self, other: &Self) -> Self {
        DualNumber::subtract_owned(self, other)
    }

    #[inline]
    fn multiply_owned(self, other: &Self) -> Self {
        DualNumber::multiply_owned(self, other)
    }

    #[inline]
    fn divide_owned(self, other: &Self) -> Self {
        DualNumber::divide_owned(self, other)
    }

    #[inline]
    fn scale_owned(self, factor: f64) -> Self {
        DualNumber::scale_owned(self, factor)
    }

    #[inline]
    fn scale_by_owned(self, factor: f64) -> Self {
        DualNumber::scale_owned(self, factor)
    }

    #[inline]
    fn exp_owned(self) -> Self {
        DualNumber::exp_owned(self)
    }

    #[inline]
    fn is_finite(&self) -> bool {
        DualNumber::is_finite(self)
    }

    #[inline]
    fn is_exact_zero(&self) -> bool {
        DualNumber::is_exact_zero(self)
    }

    #[inline]
    fn is_positive_zero(&self) -> bool {
        DualNumber::is_positive_zero(self)
    }

    #[inline]
    fn entries_within(&self, bound: f64) -> Option<bool> {
        DualNumber::entries_within(self, bound)
    }

    #[inline]
    fn value_for_sign(&self) -> f64 {
        DualNumber::value_for_sign(self)
    }

    #[inline]
    fn add_positive_zero_owned(self) -> Self {
        DualNumber::add_positive_zero_owned(self)
    }

    #[inline]
    fn select(mask: bool, when_set: &Self, otherwise: &Self) -> Self {
        if mask {
            when_set.clone()
        } else {
            otherwise.clone()
        }
    }
}

/// How a scalar carrier stores what it holds, where that is not fixed by its type
/// ([`DualNumber::lane_shape`]): the lanes of one lane carrier share it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LaneShape {
    pub dimension: usize,
    pub max_order: u8,
    /// The gradings of the third-order and fourth-order tensors, and how many entries the
    /// fourth-order one stores.
    pub gradings: Option<(crate::Grading, crate::Grading, usize)>,
    /// How many leading rows of the second-order tensor are short (theta-linear, issue #103).
    pub d2_theta: usize,
}

/// A carrier of several lanes, each of which is the scalar carrier [`Self::One`].
pub trait LaneCarrier: JetAlgebra {
    type One: DualNumber;
    /// The carrier whose lane `l` is `lane(l)`, entry for entry. The lanes share one
    /// [`DualNumber::lane_shape`].
    fn from_lanes(lane: impl Fn(usize) -> Self::One) -> Self;
    /// The scalar carrier in lane `lane`.
    fn lane(&self, lane: usize) -> Self::One;
}

/// A scalar carrier with a lane form of `L` lanes.
pub trait Laned<const L: usize>: DualNumber {
    type Lanes: LaneCarrier<One = Self, Scalar = F64x<L>>;
}

/// `when_set()` where the mask is set and `otherwise()` where it is not.
///
/// An arm runs only if some lane takes it, so a scalar carrier runs exactly one, as the `if` this
/// replaces did. With lanes that disagree both run over every lane and each lane keeps its own:
/// an arm must therefore be safe to evaluate on a lane that will not keep it (floating-point
/// arithmetic is; it yields a NaN or an infinity that the selection discards).
#[inline]
pub fn branch<T: JetAlgebra>(
    mask: MaskOf<T>,
    when_set: impl FnOnce() -> T,
    otherwise: impl FnOnce() -> T,
) -> T {
    if mask.all() {
        when_set()
    } else if !mask.any() {
        otherwise()
    } else {
        T::select(mask, &when_set(), &otherwise())
    }
}

/// [`DualNumber::max`] in every lane: the operand with the greater value, and the mean of the two
/// where neither is greater (a tie, or a NaN).
#[inline]
pub fn max<T: JetAlgebra>(left: &T, right: &T) -> T {
    branch(
        right.value().less_than(left.value()),
        || left.clone(),
        || {
            branch(
                left.value().less_than(right.value()),
                || right.clone(),
                || left.add(right).scale(0.5),
            )
        },
    )
}

/// [`branch`] for arms that consume one value: `when_set(input)` where the mask is set and
/// `otherwise(input)` where it is not. A scalar carrier moves `input` into the one arm it runs;
/// only lanes that disagree copy it.
#[inline]
pub fn branch_on<T: JetAlgebra>(
    mask: MaskOf<T>,
    input: T,
    when_set: impl FnOnce(T) -> T,
    otherwise: impl FnOnce(T) -> T,
) -> T {
    if mask.all() {
        when_set(input)
    } else if !mask.any() {
        otherwise(input)
    } else {
        let set = when_set(input.clone());
        T::select(mask, &set, &otherwise(input))
    }
}

pub mod looped;
pub mod recorded;
pub(crate) mod tape;

#[cfg(test)]
mod tape_tests;
#[cfg(test)]
mod tests;
