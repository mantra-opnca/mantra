//! The log CDF of the standard skew-normal, `ln F(z; alpha)` (issue #67), as one likelihood
//! operator: `F(z; alpha) = Phi(z) - 2 T(z, alpha)` with `T` Owen's T function.
//!
//! It is a leaf, not an expression-graph composition, for two reasons. The accurate evaluation
//! needs a different formula in different regions of `(z, alpha)` (the difference `Phi - 2T`
//! cancels exactly where `F` is small), and the grammar forbids a `select` that reads a parameter;
//! and a dual-number algorithm may branch on plain values (as the incomplete-beta continued
//! fraction does) because the function it computes is smooth across the branch boundary. The
//! algorithm is written once over [`DualNumber`], so every derivative order the grammar carries is
//! the derivative of the algorithm itself, and the scalar value is the same code on a
//! zero-dimensional carrier.
//!
//! * `z >= 0` or `alpha <= 0`: `F = Phi(z) - 2 T(|z|, alpha)`, no cancellation.
//! * `z < 0`, `alpha > 0`: `F = Phi(z) - 2 T(|z|, alpha)` cancels, so the tail is integrated
//!   directly as positive terms. For `0 < alpha <= 1`,
//!   `F = Phi(-h)^2 + (1 - alpha)/pi int_0^1 g(t) ds` with `t = alpha + (1 - alpha) s`,
//!   `g(t) = exp(-h^2 (1 + t^2)/2)/(1 + t^2)` and `h = -z` (from
//!   `T(h, inf) - T(h, 1) = Phi(-h)^2 / 2`). For `alpha > 1`,
//!   `F = 2 phi(h) int_0^V exp(-h v - v^2/2) Phi(-alpha (h + v)) dv`, cut at the `V` where the
//!   integrand has fallen `e^-40` below its start, `(1 + alpha^2)(V^2/2 + h V) = 40`.
//! * `T(h, a)` for `h >= 0` is the 48-point Gauss-Legendre rule on
//!   `(a / 2 pi) int_0^1 exp(-h^2 (1 + a^2 s^2)/2)/(1 + a^2 s^2) ds` for `0 <= a <= 1`, the
//!   inversion `T(h, a) = Phi(h)/2 + Phi(ah)/2 - Phi(h) Phi(ah) - T(ah, 1/a)` for `a > 1`, and odd in
//!   `a`.
//!
//! Against 80-digit quadrature the relative error of `F` is `~1e-13` for `F` down to `~1e-25`
//! (`~5e-9` in the far tail below that) and a value below `~1e-300` is not representable.

use crate::{DualNumber, MantraError, Result, SpecialUnary};
use mantra_types::math;
use std::sync::OnceLock;

const NODES: usize = 48;
/// `e`-folds of decay after which the `alpha > 1` tail integrand is dropped.
const TAIL_EFOLDS: f64 = 40.0;

/// Gauss-Legendre nodes and weights on `[0, 1]` (Newton iteration on `P_n`).
fn nodes() -> &'static [(f64, f64)] {
    static CACHE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let n = NODES;
        (0..n)
            .map(|i| {
                let mut x = math::cos(std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5));
                let mut derivative = 1.0;
                for _ in 0..100 {
                    let (mut p0, mut p1) = (1.0, x);
                    for j in 2..=n {
                        let p2 = ((2 * j - 1) as f64 * x * p1 - (j - 1) as f64 * p0) / j as f64;
                        p0 = p1;
                        p1 = p2;
                    }
                    derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                    let step = p1 / derivative;
                    x -= step;
                    if step.abs() < 1e-16 {
                        break;
                    }
                }
                let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
                (0.5 * (x + 1.0), 0.5 * weight)
            })
            .collect()
    })
}

fn ndtr<T: DualNumber>(x: &T) -> Result<T> {
    Ok(x.special_unary(SpecialUnary::LogNdtr)?.exp())
}

fn negate<T: DualNumber>(x: &T) -> T {
    x.scale(-1.0)
}

/// `T(h, a)` for `0 <= a <= 1`, any real `h`.
fn owen_t_unit<T: DualNumber>(h: &T, a: &T) -> T {
    let one = T::constant(1.0, h.dimension());
    let h2 = h.multiply(h);
    let a2 = a.multiply(a);
    let mut sum = T::constant(0.0, h.dimension());
    for &(s, w) in nodes() {
        let q = one.add(&a2.scale(s * s));
        sum = sum.add(&h2.multiply(&q).scale(-0.5).exp().divide(&q).scale(w));
    }
    a.multiply(&sum).scale(1.0 / (2.0 * std::f64::consts::PI))
}

/// `T(h, a)` for `h >= 0` and `a >= 0`.
fn owen_t_nonnegative<T: DualNumber>(h: &T, a: &T) -> Result<T> {
    if a.value() <= 1.0 {
        return Ok(owen_t_unit(h, a));
    }
    let ah = a.multiply(h);
    let (ph, pah) = (ndtr(h)?, ndtr(&ah)?);
    let reflected = owen_t_unit(&ah, &T::constant(1.0, h.dimension()).divide(a));
    Ok(ph
        .scale(0.5)
        .add(&pah.scale(0.5))
        .subtract(&ph.multiply(&pah))
        .subtract(&reflected))
}

/// `T(h, a)` for `h >= 0` and any real `a`.
fn owen_t<T: DualNumber>(h: &T, a: &T) -> Result<T> {
    if a.value() >= 0.0 {
        owen_t_nonnegative(h, a)
    } else {
        Ok(negate(&owen_t_nonnegative(h, &negate(a))?))
    }
}

/// `F(-h; alpha)` for `h > 0` and `alpha > 0`, integrated directly as positive terms.
fn left_tail<T: DualNumber>(h: &T, alpha: &T) -> Result<T> {
    let dimension = h.dimension();
    let one = T::constant(1.0, dimension);
    let h2 = h.multiply(h);
    if alpha.value() <= 1.0 {
        let span = one.subtract(alpha);
        let mut sum = T::constant(0.0, dimension);
        for &(s, w) in nodes() {
            let t = alpha.add(&span.scale(s));
            let q = one.add(&t.multiply(&t));
            sum = sum.add(&h2.multiply(&q).scale(-0.5).exp().divide(&q).scale(w));
        }
        let mass = ndtr(&negate(h))?;
        return Ok(mass
            .multiply(&mass)
            .add(&span.multiply(&sum).scale(1.0 / std::f64::consts::PI)));
    }
    let alpha2 = alpha.multiply(alpha);
    let a = one.add(&alpha2).scale(0.5);
    let b = one.add(&alpha2).multiply(h);
    let cutoff = b
        .multiply(&b)
        .add(&a.scale(4.0 * TAIL_EFOLDS))
        .sqrt()?
        .subtract(&b)
        .divide(&a.scale(2.0));
    let mut sum = T::constant(0.0, dimension);
    for &(s, w) in nodes() {
        let v = cutoff.scale(s);
        let ln_phi = negate(&alpha.multiply(&h.add(&v))).special_unary(SpecialUnary::LogNdtr)?;
        let exponent = negate(&h.multiply(&v))
            .subtract(&v.multiply(&v).scale(0.5))
            .add(&ln_phi);
        sum = sum.add(&exponent.exp().scale(w));
    }
    Ok(h.multiply(h)
        .scale(-0.5)
        .exp()
        .multiply(&cutoff)
        .multiply(&sum)
        .scale(2.0 / (2.0 * std::f64::consts::PI).sqrt()))
}

/// `F(z; alpha)`.
fn skew_normal_cdf<T: DualNumber>(z: &T, alpha: &T) -> Result<T> {
    if z.value() >= 0.0 || alpha.value() <= 0.0 {
        Ok(ndtr(z)?.subtract(&owen_t(&z.abs(), alpha)?.scale(2.0)))
    } else {
        left_tail(&negate(z), alpha)
    }
}

/// `ln F(z; alpha)`; a value at or below zero (not representable) is a domain error, like every
/// other `ln` of a probability that underflows.
pub(crate) fn ln_skew_normal_cdf<T: DualNumber>(z: &T, alpha: &T) -> Result<T> {
    if !z.value().is_finite() || !alpha.value().is_finite() {
        return Err(MantraError::Numerical(
            "ln_skew_normal_cdf expression received a non-finite argument".into(),
        ));
    }
    skew_normal_cdf(z, alpha)?.log()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ForwardValue;

    fn ln_f(z: f64, alpha: f64) -> f64 {
        ln_skew_normal_cdf(
            &ForwardValue::constant(z, 0),
            &ForwardValue::constant(alpha, 0),
        )
        .unwrap()
        .value()
    }

    fn ln_ndtr(z: f64) -> f64 {
        crate::special_functions::ln_ndtr(z)
    }

    #[test]
    fn alpha_zero_is_the_normal_cdf_and_alpha_one_is_its_square() {
        // `F(z; 0) = Phi(z)` and `F(z; 1) = Phi(z)^2` (the maximum of two normals): closed forms
        // that hit the three regions (`z >= 0`, `z < 0` with `alpha <= 1`) and the `alpha = 1`
        // boundary between the unit and inversion branches of `T`.
        for z in [-6.0, -3.0, -1.0, -0.2, 0.0, 0.4, 2.0, 5.0] {
            assert!((ln_f(z, 0.0) - ln_ndtr(z)).abs() < 1e-13, "alpha 0, z {z}");
            assert!(
                (ln_f(z, 1.0) - 2.0 * ln_ndtr(z)).abs() < 1e-12 * (1.0 + ln_ndtr(z).abs()),
                "alpha 1, z {z}: {} vs {}",
                ln_f(z, 1.0),
                2.0 * ln_ndtr(z)
            );
        }
    }

    #[test]
    fn the_cdf_and_survival_function_sum_to_one_in_every_region() {
        // `S(z; alpha) = F(-z; -alpha)`, so `F(z; alpha) + F(-z; -alpha) = 1` ties the direct
        // left-tail integrals (`z < 0, alpha > 0`) to the differenced form (`alpha < 0`).
        for alpha in [-30.0, -3.0, -0.5, 0.3, 1.0, 1.7, 8.0, 40.0] {
            for z in [-4.0, -1.5, -0.3, 0.2, 1.0, 2.5, 4.0] {
                // A tail below `~1e-300` (`alpha z` large and against the skew) is a domain error.
                if alpha * z > 15.0 || alpha * z < -15.0 {
                    continue;
                }
                let total = math::exp(ln_f(z, alpha)) + math::exp(ln_f(-z, -alpha));
                assert!((total - 1.0).abs() < 1e-13, "alpha {alpha}, z {z}: {total}");
            }
        }
    }

    #[test]
    fn the_left_tail_is_a_direct_integral_not_a_difference_of_probabilities() {
        // `F(-2; 8) ~ e^-138.796...`; `Phi(-2) - 2 T(2, 8)` has no correct digit there. The value is
        // the 50-digit quadrature of `2 phi(t) Phi(8 t)` over `(-inf, -2]`.
        assert!((ln_f(-2.0, 8.0) - (-138.796_298_516_265)).abs() < 1e-9);
    }

    #[test]
    fn a_non_finite_argument_is_a_domain_error() {
        let z = ForwardValue::constant(f64::NAN, 0);
        let alpha = ForwardValue::constant(1.0, 0);
        assert!(ln_skew_normal_cdf(&z, &alpha).is_err());
    }
}
