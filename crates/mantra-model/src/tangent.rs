//! A derivative carrier extended by one more direction (issue #317): `value + tangent * eps`
//! with `eps^2 = 0`, both parts carriers of the same algebra. An expression evaluated on it
//! returns its value and its derivative along that direction, each with the derivatives its
//! carriers hold. A processed value reads the time derivative of its source along the flow this
//! way (the state's tangent is the right-hand side, the time's is one), never by a difference:
//! the derivative of an extremum's location and of a crossing time follow from it exactly.
//!
//! Every rule is the first-order chain rule of the operation, written in the carrier's own
//! arithmetic. An operation whose derivative the grammar has no operation for (`trigamma`'s, a
//! tetragamma) is refused by name.

use mantra_types::{MantraError, Result};

use crate::{DualNumber, SpecialUnary};

/// `value + tangent * eps`, `eps^2 = 0`.
#[derive(Debug, Clone)]
pub struct Tangent<T> {
    pub value: T,
    pub tangent: T,
}

impl<T: DualNumber> Tangent<T> {
    pub fn new(value: T, tangent: T) -> Self {
        Self { value, tangent }
    }

    /// A value that does not move along the direction.
    pub fn fixed(value: T) -> Self {
        let tangent = T::constant(0.0, value.dimension());
        Self { value, tangent }
    }

    /// `phi(value)` with `phi'(value)` given: the chain rule.
    fn chain(value: T, derivative: T, tangent: &T) -> Self {
        Self {
            value,
            tangent: derivative.multiply(tangent),
        }
    }
}

impl<T: DualNumber> DualNumber for Tangent<T> {
    fn constant(value: f64, dimension: usize) -> Self {
        Self::fixed(T::constant(value, dimension))
    }

    fn value(&self) -> f64 {
        self.value.value()
    }

    fn dimension(&self) -> usize {
        self.value.dimension()
    }

    fn add(&self, other: &Self) -> Self {
        Self::new(
            self.value.add(&other.value),
            self.tangent.add(&other.tangent),
        )
    }

    fn subtract(&self, other: &Self) -> Self {
        Self::new(
            self.value.subtract(&other.value),
            self.tangent.subtract(&other.tangent),
        )
    }

    fn multiply(&self, other: &Self) -> Self {
        Self::new(
            self.value.multiply(&other.value),
            self.value
                .multiply(&other.tangent)
                .add(&self.tangent.multiply(&other.value)),
        )
    }

    fn divide(&self, other: &Self) -> Self {
        let quotient = self.value.divide(&other.value);
        let tangent = self
            .tangent
            .subtract(&quotient.multiply(&other.tangent))
            .divide(&other.value);
        Self::new(quotient, tangent)
    }

    fn scale(&self, factor: f64) -> Self {
        Self::new(self.value.scale(factor), self.tangent.scale(factor))
    }

    fn exp(&self) -> Self {
        let e = self.value.exp();
        Self::chain(e.clone(), e, &self.tangent)
    }

    fn log(&self) -> Result<Self> {
        let one = T::constant(1.0, self.dimension());
        Ok(Self::chain(
            self.value.log()?,
            one.divide(&self.value),
            &self.tangent,
        ))
    }

    fn sin(&self) -> Self {
        Self::chain(self.value.sin(), self.value.cos(), &self.tangent)
    }

    fn cos(&self) -> Self {
        Self::chain(
            self.value.cos(),
            self.value.sin().scale(-1.0),
            &self.tangent,
        )
    }

    fn asin(&self) -> Result<Self> {
        let one = T::constant(1.0, self.dimension());
        let root = one.subtract(&self.value.multiply(&self.value)).sqrt()?;
        Ok(Self::chain(
            self.value.asin()?,
            one.divide(&root),
            &self.tangent,
        ))
    }

    fn atan(&self) -> Self {
        let one = T::constant(1.0, self.dimension());
        let derivative = one.divide(&one.add(&self.value.multiply(&self.value)));
        Self::chain(self.value.atan(), derivative, &self.tangent)
    }

    fn sqrt(&self) -> Result<Self> {
        let root = self.value.sqrt()?;
        let derivative = T::constant(1.0, self.dimension()).divide(&root.scale(2.0));
        Ok(Self::chain(root, derivative, &self.tangent))
    }

    fn abs(&self) -> Self {
        let sign = if self.value.value() < 0.0 { -1.0 } else { 1.0 };
        Self::new(self.value.abs(), self.tangent.scale(sign))
    }

    fn lgamma(&self) -> Result<Self> {
        Ok(Self::chain(
            self.value.lgamma()?,
            self.value.digamma()?,
            &self.tangent,
        ))
    }

    fn digamma(&self) -> Result<Self> {
        Ok(Self::chain(
            self.value.digamma()?,
            self.value.special_unary(SpecialUnary::Trigamma)?,
            &self.tangent,
        ))
    }

    fn special_unary(&self, op: SpecialUnary) -> Result<Self> {
        let dimension = self.dimension();
        let one = T::constant(1.0, dimension);
        let x = &self.value;
        let derivative = match op {
            // d log1p(x) = 1 / (1 + x)
            SpecialUnary::Log1p => one.divide(&one.add(x)),
            // d expm1(x) = exp(x)
            SpecialUnary::Expm1 => x.exp(),
            // d erf(x) = 2 / sqrt(pi) exp(-x^2)
            SpecialUnary::Erf => x
                .multiply(x)
                .scale(-1.0)
                .exp()
                .scale(std::f64::consts::FRAC_2_SQRT_PI),
            // d log Phi(x) = phi(x) / Phi(x) = exp(-x^2 / 2 - log Phi(x)) / sqrt(2 pi)
            SpecialUnary::LogNdtr => x
                .multiply(x)
                .scale(-0.5)
                .subtract(&x.special_unary(SpecialUnary::LogNdtr)?)
                .exp()
                .scale(0.398_942_280_401_432_7),
            // d tanh(x) = sech^2(x) = 4 expit(2x) expit(-2x), neither factor cancelling
            SpecialUnary::Tanh => x
                .scale(2.0)
                .special_unary(SpecialUnary::Expit)?
                .multiply(&x.scale(-2.0).special_unary(SpecialUnary::Expit)?)
                .scale(4.0),
            // d softplus(x) = expit(x)
            SpecialUnary::Softplus => x.special_unary(SpecialUnary::Expit)?,
            // d expit(x) = expit(x) expit(-x)
            SpecialUnary::Expit => x
                .special_unary(SpecialUnary::Expit)?
                .multiply(&x.scale(-1.0).special_unary(SpecialUnary::Expit)?),
            SpecialUnary::Trigamma => {
                return Err(MantraError::Unsupported(
                    "the derivative of `trigamma` along a processed value's flow is the \
                     tetragamma, which the grammar has no operation for (issue #317)"
                        .into(),
                ))
            }
        };
        Ok(Self::chain(x.special_unary(op)?, derivative, &self.tangent))
    }

    fn min(&self, other: &Self) -> Self {
        if other.value() < self.value() {
            other.clone()
        } else {
            self.clone()
        }
    }

    fn max(&self, other: &Self) -> Self {
        if other.value() > self.value() {
            other.clone()
        } else {
            self.clone()
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite() && self.tangent.is_finite()
    }

    fn derivative_order(&self) -> usize {
        self.value.derivative_order()
    }

    fn has_derivatives(&self) -> bool {
        self.value.has_derivatives()
    }

    fn is_exact_zero(&self) -> bool {
        self.value.is_exact_zero() && self.tangent.is_exact_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{special_unary_outer, ForwardValue};

    #[test]
    fn stable_activation_tangents_are_their_closed_form_derivatives() {
        // A unit tangent on a constant value: the tangent is then `phi'(x)` itself.
        for op in [
            SpecialUnary::Tanh,
            SpecialUnary::Softplus,
            SpecialUnary::Expit,
        ] {
            for x in [-750.0, -20.0, -0.7, 0.0, 1.1, 20.0, 750.0] {
                let carrier =
                    Tangent::new(ForwardValue::constant(x, 0), ForwardValue::constant(1.0, 0));
                let out = carrier.special_unary(op).unwrap();
                let exact = special_unary_outer(op, x).unwrap();
                assert_eq!(out.value(), exact[0], "{op:?} at {x}");
                let slope = out.tangent.value();
                assert!(
                    (slope - exact[1]).abs() <= 1e-14 * exact[1].abs().max(1e-300),
                    "{op:?} at {x}: {slope} vs {}",
                    exact[1]
                );
            }
        }
    }
}
