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

/// `erf(x)` for `|x| < 1` by the non-alternating series
/// `2/sqrt(pi) * exp(-x^2) * sum_n 2^n x^(2n+1) / (1*3*...*(2n+1))`, every term of which has the sign
/// of `x`, so there is no cancellation.
fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut n = 0.0_f64;
    loop {
        n += 1.0;
        term *= 2.0 * x2 / (2.0 * n + 1.0);
        sum += term;
        if term.abs() < 1e-18 * sum.abs() || n > 200.0 {
            break;
        }
    }
    2.0 / std::f64::consts::PI.sqrt() * (-x2).exp() * sum
}

/// `exp(u^2) * erfc(u)` for `u >= 1` via the continued fraction
/// `1 / (sqrt(pi) * (u + (1/2)/(u + 1/(u + (3/2)/(u + ...)))))`, evaluated bottom-up with a fixed
/// depth that converges to machine precision on the whole range (the error decays like
/// `exp(-2 u sqrt(2N))`, which is below `1e-16` at `u = 1`, `N = 400`).
pub(crate) fn erfcx_continued_fraction(u: f64) -> f64 {
    let mut t = u;
    for k in (1..=400).rev() {
        t = u + 0.5 * f64::from(k) / t;
    }
    1.0 / (std::f64::consts::PI.sqrt() * t)
}

/// The error function, accurate to about `1e-15` relative on the whole real line.
pub(crate) fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        erf_series(x)
    } else {
        let erfc = (-a * a).exp() * erfcx_continued_fraction(a);
        (1.0 - erfc).copysign(x)
    }
}

/// The complementary error function, accurate in relative terms in the upper tail (it never
/// forms `1 - erf` for `x >= 1`).
pub(crate) fn erfc(x: f64) -> f64 {
    if x >= 1.0 {
        (-x * x).exp() * erfcx_continued_fraction(x)
    } else if x <= -1.0 {
        2.0 - erfc(-x)
    } else {
        1.0 - erf_series(x)
    }
}

/// `ln Phi(x)` for the standard normal CDF, stable in both tails: the lower tail goes through the
/// scaled complementary error function so it neither underflows nor cancels, and the upper tail
/// through `ln_1p(-Phi(-x))`.
pub(crate) fn ln_ndtr(x: f64) -> f64 {
    let u = -x / std::f64::consts::SQRT_2;
    if u >= 1.0 {
        -std::f64::consts::LN_2 - u * u + erfcx_continued_fraction(u).ln()
    } else if u > -1.0 {
        (0.5 * (1.0 - erf_series(u))).ln()
    } else {
        (-0.5 * erfc(-u)).ln_1p()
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

    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            ((actual - expected) / expected).abs() < tolerance,
            "expected {expected}, got {actual} (relative diff {})",
            ((actual - expected) / expected).abs()
        );
    }

    #[test]
    fn erf_and_erfc_match_tabulated_values_on_both_branches() {
        // Reference values from the standard high-precision tables (Abramowitz & Stegun 7.1).
        assert_relative(erf(0.5), 0.520_499_877_813_046_5, 1e-14);
        assert_relative(erf(1.0), 0.842_700_792_949_714_9, 1e-14);
        assert_relative(erf(2.0), 0.995_322_265_018_952_7, 1e-14);
        assert_relative(erf(-0.25), -0.276_326_390_168_236_9, 1e-14);
        assert_relative(erfc(3.0), 2.209_049_699_858_544e-5, 1e-12);
        assert_relative(erfc(5.0), 1.537_459_794_428_035e-12, 1e-12);
        assert_relative(erfc(10.0), 2.088_487_583_762_545e-45, 1e-12);
        assert_relative(erfc(-2.0), 1.995_322_265_018_952_7, 1e-14);
        assert!((erf(0.0)).abs() < 1e-300);
        // The two branches must agree at the switch point `|x| = 1`.
        assert_relative(erf(1.0 - 1e-13), erf(1.0), 1e-12);
        assert_relative(erfc(1.0 - 1e-13), erfc(1.0), 1e-12);
    }

    #[test]
    fn ln_ndtr_matches_tabulated_values_in_both_tails() {
        assert_relative(ln_ndtr(0.0), -std::f64::consts::LN_2, 1e-14);
        assert_relative(ln_ndtr(-1.0), -1.841_021_645_009_263_6, 1e-13);
        assert_relative(ln_ndtr(-10.0), -53.231_285_150_512_47, 1e-13);
        assert_relative(ln_ndtr(-40.0), -804.608_442_013_753_8, 1e-13);
        assert_relative(ln_ndtr(3.0), -0.001_350_809_964_748_193_8, 1e-11);
        // Far upper tail: Phi -> 1, so ln Phi -> -Phi(-x), not 0 and not -inf.
        assert!(ln_ndtr(30.0) < 0.0 && ln_ndtr(30.0) > -1e-100);
        // The lower-tail asymptote must stay finite where a naive `ln(Phi)` underflows.
        assert!(ln_ndtr(-100.0).is_finite());
    }
}
