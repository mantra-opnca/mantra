//! Generic numerical special functions (`ln_gamma`, `polygamma`) used to build the grammar's
//! `lgamma`/`digamma` closed-form derivatives (see [`crate::DualNumber::lgamma`]/`digamma`).
//!
//! These are textbook numerical utilities, analogous to `f64::exp`/`f64::ln` themselves, not "the
//! scientific algorithm being checked" per `AGENTS.md`'s production/reference-independence
//! invariant — the thing under independent validation is the *derivative* machinery built on top
//! of these values (checked against a finite-difference oracle in `higher_order_dual.rs` and
//! `lib.rs`'s test modules), not the elementary special functions themselves. That's why this
//! module lives directly in `mantra-model` rather than being routed through `mantra-reference`.
//!
//! Neither function domain-checks its input (garbage-in-garbage-out, like `f64::ln`) — the
//! grammar's `x > 0` requirement for `lgamma`/`digamma` is enforced by their `DualNumber` trait
//! methods, not here.

/// `ln(Gamma(x))` via the Lanczos approximation (`g = 7`, 9-term coefficient series), valid for
/// `x > 0`. No reflection formula for the negative real axis: the grammar restricts `lgamma`
/// to `x > 0`, so it is never needed.
pub(crate) fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_312e-7,
    ];

    let xm1 = x - 1.0;
    let mut a = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (xm1 + i as f64);
    }
    let t = xm1 + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (xm1 + 0.5) * t.ln() - t + a.ln()
}

/// The even-indexed Bernoulli numbers `B_2, B_4, ..., B_16`, used by the asymptotic series below.
const BERNOULLI_EVEN: [(u32, f64); 8] = [
    (2, 1.0 / 6.0),
    (4, -1.0 / 30.0),
    (6, 1.0 / 42.0),
    (8, -1.0 / 30.0),
    (10, 5.0 / 66.0),
    (12, -691.0 / 2730.0),
    (14, 7.0 / 6.0),
    (16, -3617.0 / 510.0),
];

fn factorial(n: u32) -> f64 {
    (1..=n).map(f64::from).product::<f64>().max(1.0)
}

/// The polygamma function `psi^(n)(x)`, the `n`-th derivative of the digamma function (`n = 0`
/// is digamma itself). Valid for `x > 0` and `n` in `0..=4` (the orders the grammar's `lgamma`
/// (needs `n = 0..=3`) and `digamma` (needs `n = 0..=4`) primitives require).
///
/// Implementation: shift `x` up by integer steps (via the standard recurrence
/// `psi^(n)(x) = psi^(n)(x+1) + (-1)^(n+1) n! / x^(n+1)`) until it is large enough for the
/// Bernoulli-number asymptotic series to be accurate to machine precision, then undo the shift by
/// accumulating the correction terms — the standard technique used by Boost/Cephes/SciPy.
pub(crate) fn polygamma(n: u32, x0: f64) -> f64 {
    const SHIFT_THRESHOLD: f64 = 20.0;

    let mut x = x0;
    let mut correction = 0.0;
    let fact_n = factorial(n);
    // (-1)^(n+1)
    let sign_shift = if n % 2 == 0 { -1.0 } else { 1.0 };
    while x < SHIFT_THRESHOLD {
        correction += sign_shift * fact_n / x.powi(n as i32 + 1);
        x += 1.0;
    }

    if n == 0 {
        let mut series = x.ln() - 1.0 / (2.0 * x);
        for &(order, coefficient) in &BERNOULLI_EVEN {
            series -= coefficient / (order as f64 * x.powi(order as i32));
        }
        series + correction
    } else {
        // (-1)^(n-1)
        let sign = if (n - 1) % 2 == 0 { 1.0 } else { -1.0 };
        let mut series =
            sign * (factorial(n - 1) / x.powi(n as i32) + fact_n / (2.0 * x.powi(n as i32 + 1)));
        for &(order, coefficient) in &BERNOULLI_EVEN {
            series += sign * coefficient / factorial(order)
                * factorial(order + n - 1)
                * x.powi(-((order + n) as i32));
        }
        series + correction
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn ln_gamma_matches_known_closed_forms() {
        assert_close(ln_gamma(0.5), 0.5 * std::f64::consts::PI.ln(), 1e-12);
        assert_close(ln_gamma(1.0), 0.0, 1e-12);
        assert_close(ln_gamma(2.0), 0.0, 1e-12);
        assert_close(ln_gamma(5.0), 24.0_f64.ln(), 1e-12);
        assert_close(
            ln_gamma(10.0),
            (1..=9_u32).map(f64::from).product::<f64>().ln(),
            1e-10,
        );
    }

    #[test]
    fn polygamma_order_zero_matches_known_closed_forms() {
        assert_close(polygamma(0, 1.0), -EULER_MASCHERONI, 1e-12);
        assert_close(
            polygamma(0, 0.5),
            -EULER_MASCHERONI - 2.0 * 2.0_f64.ln(),
            1e-12,
        );
    }

    #[test]
    fn polygamma_order_one_matches_known_closed_forms() {
        let pi = std::f64::consts::PI;
        assert_close(polygamma(1, 1.0), pi * pi / 6.0, 1e-11);
        assert_close(polygamma(1, 0.5), pi * pi / 2.0, 1e-11);
    }

    #[test]
    fn polygamma_recurrence_is_self_consistent() {
        // psi^(n)(x+1) = psi^(n)(x) + (-1)^n * n! / x^(n+1)
        for n in 0..=4u32 {
            for &x in &[0.3, 1.7, 5.5, 15.0] {
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                let expected = polygamma(n, x) + sign * factorial(n) / x.powi(n as i32 + 1);
                assert_close(polygamma(n, x + 1.0), expected, 1e-9);
            }
        }
    }
}
