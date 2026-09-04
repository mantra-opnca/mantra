//! Independent reference oracle for bounded parameter domain charts and higher-order derivatives.
//!
//! Evaluates the scaled-logit retraction, its inverse, and independently computes 1st through
//! 4th order derivatives via finite-difference stencils rather than analytical recurrence.

/// Retraction map from unconstrained coordinate theta to bounded parameter p in (lower, upper).
pub fn reference_bounded_retract(lower: f64, upper: f64, theta: f64) -> f64 {
    let s = if theta >= 0.0 {
        1.0 / (1.0 + (-theta).exp())
    } else {
        let e = theta.exp();
        e / (1.0 + e)
    };
    lower + (upper - lower) * s
}

/// Inverse map from bounded parameter p in (lower, upper) to unconstrained coordinate theta.
pub fn reference_bounded_coordinate(lower: f64, upper: f64, p: f64) -> f64 {
    assert!(p > lower && p < upper, "p must be in (lower, upper)");
    ((p - lower) / (upper - p)).ln()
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
    let f = |t: f64| reference_bounded_retract(lower, upper, t);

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
}
