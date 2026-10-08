//! The arithmetic of a closed-form kernel's step, written once for one lane and for several
//! (issue #17).
//!
//! A step here is generic over [`JetAlgebra`]: a scalar caller runs it over any derivative
//! carrier, as before, and a lane pass runs the same source over a lane carrier. Where the
//! scalar step branched on a value it now takes a mask and goes through
//! [`mantra_model::lanes::branch`], which on one lane runs the one arm the `if` ran.
//!
//! This module and its children do not import `DualNumber`: the two traits share method names,
//! and a module that has both in method scope cannot call either (see `mantra_model::lanes`).

use mantra_model::lanes::{branch, JetAlgebra, LaneMask, LaneScalar, MaskOf};

pub(crate) mod one_compartment;

/// An elapsed time between consecutive events. `Fixed` is a plain data interval, one per lane;
/// `Dual` carries the derivative of an interval whose end points depend on model parameters.
#[derive(Debug, Clone)]
pub(crate) enum Elapsed<T: JetAlgebra> {
    Fixed(T::Scalar),
    Dual(T),
}

impl<T: JetAlgebra> Elapsed<T> {
    /// The lanes whose interval is an exactly-known zero; a zero-valued `Dual` still carries a
    /// derivative and must not be skipped.
    pub fn is_exactly_zero(&self) -> MaskOf<T> {
        match self {
            Self::Fixed(value) => value.equals(T::Scalar::splat(0.0)),
            Self::Dual(_) => MaskOf::<T>::splat(false),
        }
    }

    /// `rate * elapsed`.
    pub fn times(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(*value),
            Self::Dual(dual) => rate.multiply(dual),
        }
    }

    /// `rate * elapsed`, reusing `rate`'s storage.
    pub fn times_owned(&self, rate: T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by_owned(*value),
            Self::Dual(dual) => rate.multiply_owned(dual),
        }
    }

    /// `exp(rate * elapsed)`.
    pub fn grow(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(*value).exp(),
            Self::Dual(dual) => rate.multiply(dual).exp_owned(),
        }
    }

    /// `exp(-rate * elapsed)`.
    pub fn decay(&self, rate: &T) -> T {
        match self {
            Self::Fixed(value) => rate.scale_by(-*value).exp_owned(),
            Self::Dual(dual) => rate.multiply(dual).scale_owned(-1.0).exp_owned(),
        }
    }
}

/// Stable `phi(x) = (1 - exp(-x)) / x`, including its derivative at zero. The series branch
/// avoids both value cancellation and the incorrect coordinate derivatives produced by treating
/// the `Ka == k` limiting value as if `Ka` and `k` moved together. Generic over the carrier:
/// first order for prediction-level sensitivities, second order for the conditional-mode
/// objective's exact gradient/Hessian, one lane or several: one propagation kernel, not a
/// duplicate per order or per width.
pub(crate) fn one_minus_exp_neg_over<T: JetAlgebra>(value: &T) -> T {
    let near_zero = value.value().abs().at_most(T::Scalar::splat(1e-4));
    branch(
        near_zero,
        || {
            let dimension = value.dimension();
            let one = T::constant(1.0, dimension);
            let square = value.multiply(value);
            let cube = square.multiply(value);
            let fourth = cube.multiply(value);
            one.add_owned(&value.scale(-0.5))
                .add_owned(&square.scale(1.0 / 6.0))
                .add_owned(&cube.scale(-1.0 / 24.0))
                .add_owned(&fourth.scale(1.0 / 120.0))
        },
        || {
            T::constant(1.0, value.dimension())
                .subtract_owned(&value.scale(-1.0).exp())
                .divide_owned(value)
        },
    )
}
