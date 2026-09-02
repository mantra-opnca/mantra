//! A minimal generic-scalar trait plus a forward-mode dual number, both
//! independently implemented here (not imported from `mantra-model`) so the
//! spike's oracle and its diffsol-facing parameter-derivative plumbing share
//! no algorithm with either candidate solver or with MANTRA's own AD types.

use std::ops::{Add, Mul, Neg, Sub};

/// Scalar operations needed to evaluate a linear system's matrix generically
/// over plain `f64` (for values) or `Dual` (for exact parameter derivatives).
pub trait Real:
    Clone + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    /// Multiply by a plain constant (never carries a derivative of its own).
    fn scale(self, s: f64) -> Self;
    /// The underlying `f64` value (drops any derivative information).
    fn value(self) -> f64;
    /// `self / other` (quotient rule for `Dual`). Not needed by the generic
    /// matrix-exponential machinery, but every fixture's rate constants
    /// (`CL/V`, `Q/V2`, ...) need it.
    fn div(self, other: Self) -> Self;
}

impl Real for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_f64(v: f64) -> Self {
        v
    }
    fn scale(self, s: f64) -> Self {
        self * s
    }
    fn value(self) -> f64 {
        self
    }
    fn div(self, other: Self) -> Self {
        self / other
    }
}

/// Forward-mode dual number: a value plus a directional derivative along a
/// caller-chosen direction (or the full gradient, if seeded with a basis
/// vector per call). `grad` is broadcast-compatible with an empty vector
/// (meaning "no parameter dependence yet, length unknown"), so literal
/// constants written as `Dual::from_f64(2.0)` compose freely with variables
/// of any parameter count.
#[derive(Clone, Debug)]
pub struct Dual {
    pub value: f64,
    pub grad: Vec<f64>,
}

impl Dual {
    pub fn constant(value: f64) -> Self {
        Dual {
            value,
            grad: Vec::new(),
        }
    }

    /// A variable seeded with an explicit tangent/gradient vector.
    pub fn variable(value: f64, grad: Vec<f64>) -> Self {
        Dual { value, grad }
    }

    fn broadcast_len(a: &[f64], b: &[f64]) -> usize {
        if a.is_empty() {
            b.len()
        } else if b.is_empty() {
            a.len()
        } else {
            assert_eq!(a.len(), b.len(), "Dual gradient length mismatch");
            a.len()
        }
    }

    fn get(g: &[f64], n: usize, i: usize) -> f64 {
        if g.is_empty() {
            debug_assert!(n == 0 || i < n);
            0.0
        } else {
            g[i]
        }
    }
}

impl Add for Dual {
    type Output = Dual;
    fn add(self, rhs: Dual) -> Dual {
        let n = Dual::broadcast_len(&self.grad, &rhs.grad);
        let grad = (0..n)
            .map(|i| Dual::get(&self.grad, n, i) + Dual::get(&rhs.grad, n, i))
            .collect();
        Dual {
            value: self.value + rhs.value,
            grad,
        }
    }
}

impl Sub for Dual {
    type Output = Dual;
    fn sub(self, rhs: Dual) -> Dual {
        let n = Dual::broadcast_len(&self.grad, &rhs.grad);
        let grad = (0..n)
            .map(|i| Dual::get(&self.grad, n, i) - Dual::get(&rhs.grad, n, i))
            .collect();
        Dual {
            value: self.value - rhs.value,
            grad,
        }
    }
}

impl Mul for Dual {
    type Output = Dual;
    #[allow(clippy::suspicious_arithmetic_impl)] // product rule: d(uv) = u'v + uv'
    fn mul(self, rhs: Dual) -> Dual {
        let n = Dual::broadcast_len(&self.grad, &rhs.grad);
        let grad = (0..n)
            .map(|i| {
                Dual::get(&self.grad, n, i) * rhs.value + self.value * Dual::get(&rhs.grad, n, i)
            })
            .collect();
        Dual {
            value: self.value * rhs.value,
            grad,
        }
    }
}

impl Neg for Dual {
    type Output = Dual;
    fn neg(self) -> Dual {
        Dual {
            value: -self.value,
            grad: self.grad.into_iter().map(|g| -g).collect(),
        }
    }
}

impl Real for Dual {
    fn zero() -> Self {
        Dual::constant(0.0)
    }
    fn one() -> Self {
        Dual::constant(1.0)
    }
    fn from_f64(v: f64) -> Self {
        Dual::constant(v)
    }
    fn scale(self, s: f64) -> Self {
        Dual {
            value: self.value * s,
            grad: self.grad.into_iter().map(|g| g * s).collect(),
        }
    }
    fn value(self) -> f64 {
        self.value
    }
    fn div(self, other: Self) -> Self {
        // Quotient rule via reciprocal-then-multiply: d(1/b) = -db/b^2.
        let inv_value = 1.0 / other.value;
        let n = if other.grad.is_empty() {
            self.grad.len()
        } else {
            other.grad.len()
        };
        let get = |g: &Vec<f64>, i: usize| if g.is_empty() { 0.0 } else { g[i] };
        let inv_grad: Vec<f64> = (0..n)
            .map(|i| -get(&other.grad, i) * inv_value * inv_value)
            .collect();
        let inv = Dual::variable(inv_value, inv_grad);
        self * inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_product_rule() {
        // d/dp [p * p] at p=3 is 2*p = 6.
        let p = Dual::variable(3.0, vec![1.0]);
        let y = p.clone() * p;
        assert_eq!(y.value, 9.0);
        assert_eq!(y.grad, vec![6.0]);
    }

    #[test]
    fn dual_quotient_rule() {
        // d/dCL [CL/V] at CL=3.5,V=35 (V held fixed) is 1/V.
        let cl = Dual::variable(3.5, vec![1.0, 0.0]);
        let v = Dual::variable(35.0, vec![0.0, 1.0]);
        let k = cl.div(v);
        assert!((k.value - 0.1).abs() < 1e-12);
        assert!((k.grad[0] - 1.0 / 35.0).abs() < 1e-12);
        // d/dV [CL/V] = -CL/V^2
        assert!((k.grad[1] - (-3.5 / (35.0 * 35.0))).abs() < 1e-12);
    }

    #[test]
    fn dual_broadcasts_constants() {
        let p = Dual::variable(2.0, vec![1.0, 0.0]);
        let q = Dual::variable(5.0, vec![0.0, 1.0]);
        let y = Dual::from_f64(3.0) * p + q;
        assert_eq!(y.value, 11.0);
        assert_eq!(y.grad, vec![3.0, 1.0]);
    }
}
