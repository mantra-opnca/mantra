//! Independent reference oracle for bounded and greater-than parameter domain charts and their
//! higher-order derivatives.
//!
//! Evaluates the scaled-logit and shifted-log retractions, their inverses, and independently
//! computes 1st through 4th order derivatives via finite-difference stencils rather than
//! analytical recurrence.

use mantra_types::math;
/// Retraction map from unconstrained coordinate theta to bounded parameter p in (lower, upper).
pub fn reference_bounded_retract(lower: f64, upper: f64, theta: f64) -> f64 {
    let s = if theta >= 0.0 {
        1.0 / (1.0 + math::exp(-theta))
    } else {
        let e = math::exp(theta);
        e / (1.0 + e)
    };
    lower + (upper - lower) * s
}

/// Inverse map from bounded parameter p in (lower, upper) to unconstrained coordinate theta.
pub fn reference_bounded_coordinate(lower: f64, upper: f64, p: f64) -> f64 {
    assert!(p > lower && p < upper, "p must be in (lower, upper)");
    math::ln((p - lower) / (upper - p))
}

/// Computes the 1st through 4th order derivatives of the retraction map with respect to theta
/// using independent central finite differences at step size h.
///
/// Returns `(d1, d2, d3, d4)`.
pub fn reference_bounded_finite_difference_derivatives(
    lower: f64,
    upper: f64,
    theta: f64,
    h: f64,
) -> (f64, f64, f64, f64) {
    central_difference_derivatives(|t| reference_bounded_retract(lower, upper, t), theta, h)
}

/// Retraction map from unconstrained coordinate theta to a greater-than parameter p in
/// `(lower, inf)` (issue #190's shifted-log chart).
pub fn reference_greater_than_retract(lower: f64, theta: f64) -> f64 {
    lower + math::exp(theta)
}

/// Inverse map from a greater-than parameter p in `(lower, inf)` to its coordinate theta.
pub fn reference_greater_than_coordinate(lower: f64, p: f64) -> f64 {
    assert!(p > lower, "p must be in (lower, inf)");
    math::ln(p - lower)
}

/// 1st through 4th order derivatives of the greater-than retraction with respect to theta, by
/// the same independent central finite differences as
/// [`reference_bounded_finite_difference_derivatives`].
pub fn reference_greater_than_finite_difference_derivatives(
    lower: f64,
    theta: f64,
    h: f64,
) -> (f64, f64, f64, f64) {
    central_difference_derivatives(|t| reference_greater_than_retract(lower, t), theta, h)
}

/// Retraction of the square chart `p = theta^2` onto `[0, inf)` (issue #190's structural
/// `nonnegative` domain).
pub fn reference_square_retract(theta: f64) -> f64 {
    theta * theta
}

/// Canonical (`theta >= 0`) coordinate of `p >= 0` on the square chart.
pub fn reference_square_coordinate(p: f64) -> f64 {
    assert!(p >= 0.0, "p must be in [0, inf)");
    p.sqrt()
}

/// 1st through 4th order derivatives of the square retraction, by the same independent central
/// finite differences as [`reference_bounded_finite_difference_derivatives`].
pub fn reference_square_finite_difference_derivatives(theta: f64, h: f64) -> (f64, f64, f64, f64) {
    central_difference_derivatives(reference_square_retract, theta, h)
}

fn central_difference_derivatives<F: Fn(f64) -> f64>(
    f: F,
    theta: f64,
    h: f64,
) -> (f64, f64, f64, f64) {
    let f_m2 = f(theta - 2.0 * h);
    let f_m1 = f(theta - h);
    let f_0 = f(theta);
    let f_p1 = f(theta + h);
    let f_p2 = f(theta + 2.0 * h);

    // Standard central differences:
    // O(h^2) first derivative
    let d1 = (f_p1 - f_m1) / (2.0 * h);
    // O(h^2) second derivative
    let d2 = (f_p1 - 2.0 * f_0 + f_m1) / (h * h);
    // O(h^2) third derivative
    let d3 = (f_p2 - 2.0 * f_p1 + 2.0 * f_m1 - f_m2) / (2.0 * h.powi(3));
    // O(h^2) fourth derivative
    let d4 = (f_p2 - 4.0 * f_p1 + 6.0 * f_0 - 4.0 * f_m1 + f_m2) / h.powi(4);

    (d1, d2, d3, d4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_bounded_round_trips() {
        let (l, u) = (1.0, 5.0);
        for &p in &[1.01, 1.5, 2.0, 3.0, 4.0, 4.8, 4.99] {
            let theta = reference_bounded_coordinate(l, u, p);
            let recovered = reference_bounded_retract(l, u, theta);
            assert!((recovered - p).abs() < 1e-13);
        }
    }

    #[test]
    fn reference_derivatives_behave_correctly() {
        let (l, u) = (0.0, 1.0);
        let (d1, d2, d3, d4) = reference_bounded_finite_difference_derivatives(l, u, 0.0, 1e-3);
        assert!((d1 - 0.25).abs() < 1e-6);
        assert!(d2.abs() < 1e-6);
        assert!((d3 - (-0.125)).abs() < 1e-4);
        assert!(d4.abs() < 1e-3);
    }

    /// Production `ParameterDomain::Nonnegative` (fixed-effect square chart) against this oracle,
    /// including `p = 0`. A log chart (the residual-scale convention) fails at every point.
    #[test]
    fn production_nonnegative_chart_matches_reference() {
        let domain = mantra_model::ParameterDomain::Nonnegative;
        for p in [0.0, 1e-6, 0.075, 1.0, 12.0] {
            let theta = domain.to_coordinate(p).unwrap();
            assert!((theta - reference_square_coordinate(p)).abs() < 1e-12);
            let back = domain.from_coordinate(theta).unwrap();
            assert!((back - reference_square_retract(theta)).abs() < 1e-12 * p.max(1.0));
            let exact = domain.coordinate_derivatives(p);
            // The retraction is a quadratic, so the central stencils are exact up to rounding for
            // any step; a large step keeps the fourth-order stencil's `1/h^4` rounding small.
            let reference = reference_square_finite_difference_derivatives(theta, 0.05);
            let scale = p.max(1.0);
            for (order, (e, r), tolerance) in [
                (1, (exact.0, reference.0), 1e-9),
                (2, (exact.1, reference.1), 1e-9),
                (3, (exact.2, reference.2), 1e-8),
                (4, (exact.3, reference.3), 1e-6),
            ] {
                assert!(
                    (e - r).abs() < tolerance * scale,
                    "p {p} order {order}: exact {e} vs reference {r}"
                );
            }
        }
    }

    /// Production `ParameterDomain::GreaterThan` against this oracle: the chart, its inverse, and
    /// every derivative order `coordinate_derivatives` reports. A plain `Positive` chart (no
    /// shift) or a sign error in the shift fails every assertion below for `lower != 0`.
    #[test]
    fn production_greater_than_chart_matches_reference() {
        for lower in [-1.0, 0.25, 3.0] {
            let domain = mantra_model::ParameterDomain::GreaterThan { lower };
            for offset in [1e-3, 0.1, 1.0, 7.5] {
                let p = lower + offset;
                let theta = domain.to_coordinate(p).unwrap();
                let reference_theta = reference_greater_than_coordinate(lower, p);
                assert!((theta - reference_theta).abs() < 1e-12);
                let back = domain.from_coordinate(theta).unwrap();
                assert!((back - reference_greater_than_retract(lower, theta)).abs() < 1e-12);
                let exact = domain.coordinate_derivatives(p);
                // The fourth-order stencil's rounding is about `16 eps |p| / h^4`: `1e-2` at
                // `h = 1e-3` and `p = 3.1`, ten times its bound, so it takes `h = 0.05` (rounding
                // `2e-9`, truncation `h^2 f^(6) / 6`, `4e-5`), as the square chart's test does.
                let h = 1e-3;
                let mut reference =
                    reference_greater_than_finite_difference_derivatives(lower, theta, h);
                reference.3 =
                    reference_greater_than_finite_difference_derivatives(lower, theta, 0.05).3;
                let scale = offset.max(1.0);
                for (order, (e, r), tolerance) in [
                    (1, (exact.0, reference.0), 1e-6),
                    (2, (exact.1, reference.1), 1e-6),
                    (3, (exact.2, reference.2), 1e-5),
                    (4, (exact.3, reference.3), 1e-3),
                ] {
                    assert!(
                        (e - r).abs() < tolerance * scale,
                        "lower {lower} offset {offset} order {order}: exact {e} vs reference {r}"
                    );
                }
            }
        }
    }
}
