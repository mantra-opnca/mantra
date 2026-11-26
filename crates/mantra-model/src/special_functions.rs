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

use mantra_types::math;
/// Below this argument `ln_gamma` takes the recurrence `ln Gamma(x) = ln Gamma(1 + x) - ln x`.
const LANCZOS_SMALLEST: f64 = 1.0 / 256.0;

/// `ln(Gamma(x))` via the Lanczos approximation (`g = 7`, 9-term coefficient series), valid for
/// `x > 0`. No reflection formula for the negative real axis: the grammar restricts `lgamma`
/// to `x > 0`, so it is never needed.
///
/// Below `2^-8` it is `ln Gamma(1 + x) - ln x`, the Lanczos form taken at `1 + x` (issue #356).
/// The Lanczos sum's first term divides by `(x - 1) + 1`, which rounds `x` to the spacing of the
/// numbers near one: its relative error is about `eps / x`, so the form lost digits as `x` fell
/// and returned an infinity below about `1e-16`, where `ln Gamma(x) = -ln x - gamma x + ...` is
/// finite down to the smallest subnormal. From `2^-8` up the form is unchanged, bit for bit.
pub fn ln_gamma(x: f64) -> f64 {
    if x > 0.0 && x < LANCZOS_SMALLEST {
        return lanczos_ln_gamma(1.0 + x) - math::ln(x);
    }
    lanczos_ln_gamma(x)
}

fn lanczos_ln_gamma(x: f64) -> f64 {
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
    0.5 * math::ln(2.0 * std::f64::consts::PI) + (xm1 + 0.5) * math::ln(t) - t + math::ln(a)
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
/// is digamma itself). Valid for `x > 0` and `n` in `0..=5` (the orders the grammar's `lgamma`
/// (needs `n = 0..=3`), `digamma` (needs `n = 0..=4`) and `trigamma` (needs `n = 1..=5`, since
/// `trigamma = psi^(1)` and its own 4th derivative is `psi^(5)`) primitives require).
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
    let sign_shift = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
    while x < SHIFT_THRESHOLD {
        correction += sign_shift * fact_n / x.powi(n as i32 + 1);
        x += 1.0;
    }

    if n == 0 {
        let mut series = math::ln(x) - 1.0 / (2.0 * x);
        for &(order, coefficient) in &BERNOULLI_EVEN {
            series -= coefficient / (order as f64 * x.powi(order as i32));
        }
        series + correction
    } else {
        // (-1)^(n-1)
        let sign = if (n - 1).is_multiple_of(2) { 1.0 } else { -1.0 };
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

/// The regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)`, for `a > 0`,
/// `x >= 0`. Standard textbook algorithm (Numerical Recipes §6.2): the power series
/// `P(a,x) = x^a e^-x / Gamma(a) * sum_{n>=0} x^n / ((a+1)(a+2)...(a+n))` when `x < a + 1` (it
/// converges fastest there), else `Q(a,x) = 1 - P(a,x)` from the continued-fraction form of
/// `Gamma(a,x)` (modified Lentz's method) when `x >= a + 1`. `x = 0` returns `P = 0` directly (the
/// series is exact there; `x.ln()` would otherwise diverge).
pub(crate) fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        gamma_series(a, x)
    } else {
        1.0 - gamma_continued_fraction(a, x)
    }
}

/// The regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`, computed directly from
/// whichever of the series/continued-fraction forms is accurate in the branch `x` falls in, rather
/// than as `1.0 - regularized_gamma_p(a, x)` (which would lose relative precision whenever `P` is
/// close to 1, i.e. deep in `Q`'s own accurate regime).
pub(crate) fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        1.0 - gamma_series(a, x)
    } else {
        gamma_continued_fraction(a, x)
    }
}

/// Shared with the `T: DualNumber` mirror of this algorithm (`regularized_gamma_p_dual` in
/// `lib.rs`), so a derivative-carrying evaluation and this value-only one can never silently
/// truncate the same series/continued fraction at different points.
pub(crate) const INCOMPLETE_GAMMA_MAX_ITERATIONS: u32 = 500;
pub(crate) const INCOMPLETE_GAMMA_EPSILON: f64 = 1e-16;
pub(crate) const INCOMPLETE_GAMMA_TINY: f64 = 1e-300;

/// `P(a,x)` by direct series summation, accurate for `x < a + 1`.
fn gamma_series(a: f64, x: f64) -> f64 {
    let (sum, log_prefactor) = gamma_series_core(a, x);
    sum * math::exp(log_prefactor)
}

/// `Q(a,x)` by the modified Lentz continued fraction, accurate for `x >= a + 1`.
fn gamma_continued_fraction(a: f64, x: f64) -> f64 {
    let (h, log_prefactor) = gamma_continued_fraction_core(a, x);
    math::exp(log_prefactor) * h
}

/// `ln P(a, x)`, computed directly in log space (`ln(sum) + log_prefactor`, never forming the
/// linear-scale `P(a,x)` itself) so it stays finite deep in `P`'s own vanishing tail, where
/// `regularized_gamma_p(a,x).ln()` would underflow to an exact `0.0` well before the true value is
/// anywhere near the smallest representable `f64` -- a family whose observed value looks
/// "surprising" under a trial parameter (routine during a conditional-mode search or a genuinely
/// mismatched fit, not a rare pathology) reaches this regime easily. Issue #82, stage 8e correction;
/// `Cdf` construction uses this instead of `regularized_gamma_p(a, x).ln()`.
pub(crate) fn ln_regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < a + 1.0 {
        let (sum, log_prefactor) = gamma_series_core(a, x);
        math::ln(sum) + log_prefactor
    } else {
        // P = 1 - Q; Q itself is not near zero in this branch (that is why the algorithm uses the
        // continued fraction here instead of the series), so `ln(1 - Q)` needs no special care.
        math::ln(1.0 - gamma_continued_fraction(a, x))
    }
}

/// `ln Q(a, x)`; see `ln_regularized_gamma_p`.
pub(crate) fn ln_regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        math::ln(1.0 - gamma_series(a, x))
    } else {
        let (h, log_prefactor) = gamma_continued_fraction_core(a, x);
        math::ln(h) + log_prefactor
    }
}

/// The series-summation core shared by `gamma_series` (linear value) and `ln_regularized_gamma_p`
/// (log value): the raw series total and the log prefactor `a*ln(x) - x - lgamma(a)`, before the
/// caller decides whether to multiply-then-return or add-in-log-space-then-return.
fn gamma_series_core(a: f64, x: f64) -> (f64, f64) {
    let gln = ln_gamma(a);
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 0..INCOMPLETE_GAMMA_MAX_ITERATIONS {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * INCOMPLETE_GAMMA_EPSILON {
            break;
        }
    }
    (sum, -x + a * math::ln(x) - gln)
}

/// The continued-fraction core shared by `gamma_continued_fraction` (linear value) and
/// `ln_regularized_gamma_q` (log value); see `gamma_series_core`.
fn gamma_continued_fraction_core(a: f64, x: f64) -> (f64, f64) {
    let gln = ln_gamma(a);
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / INCOMPLETE_GAMMA_TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=INCOMPLETE_GAMMA_MAX_ITERATIONS {
        let an = -(f64::from(i)) * (f64::from(i) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < INCOMPLETE_GAMMA_TINY {
            d = INCOMPLETE_GAMMA_TINY;
        }
        c = b + an / c;
        if c.abs() < INCOMPLETE_GAMMA_TINY {
            c = INCOMPLETE_GAMMA_TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < INCOMPLETE_GAMMA_EPSILON {
            break;
        }
    }
    (h, -x + a * math::ln(x) - gln)
}

/// Shared with the `T: DualNumber` mirror (`incomplete_beta_ix_dual` in `lib.rs`); see
/// `INCOMPLETE_GAMMA_MAX_ITERATIONS`.
pub(crate) const INCOMPLETE_BETA_MAX_ITERATIONS: u32 = 500;
pub(crate) const INCOMPLETE_BETA_EPSILON: f64 = 1e-16;
pub(crate) const INCOMPLETE_BETA_TINY: f64 = 1e-300;

/// The regularized incomplete beta function `I_x(a, b)`, for `a > 0`, `b > 0`, `0 <= x <= 1`.
/// Standard textbook algorithm (Numerical Recipes §6.4): a continued fraction for the (smaller,
/// faster-converging) argument, with the complementary-argument symmetry
/// `I_x(a,b) = 1 - I_{1-x}(b,a)` used to always evaluate the fraction in its well-conditioned
/// regime (`x < (a+1)/(a+b+2)`).
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = math::exp(
        ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * math::ln(x) + b * math::ln(1.0 - x),
    );
    if x < (a + 1.0) / (a + b + 2.0) {
        front * incomplete_beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - front * incomplete_beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// `ln I_x(a, b)`, computed directly in log space in the branch where the continued fraction is
/// evaluated (`x < (a+1)/(a+b+2)`, where `I_x` itself can be arbitrarily close to `0`); the other
/// branch reuses `regularized_incomplete_beta` directly, since `I_x` is close to `1` there (not `0`)
/// and needs no such care. See `ln_regularized_gamma_p`'s doc comment for why this exists.
pub(crate) fn ln_regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 1.0 {
        return 0.0;
    }
    if x < (a + 1.0) / (a + b + 2.0) {
        let log_front =
            ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * math::ln(x) + b * math::ln(1.0 - x);
        log_front + math::ln(incomplete_beta_continued_fraction(a, b, x)) - math::ln(a)
    } else {
        math::ln(regularized_incomplete_beta(x, a, b))
    }
}

/// The continued fraction underlying `regularized_incomplete_beta`, evaluated by the modified
/// Lentz method (Numerical Recipes §6.4, `betacf`).
fn incomplete_beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < INCOMPLETE_BETA_TINY {
        d = INCOMPLETE_BETA_TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=INCOMPLETE_BETA_MAX_ITERATIONS {
        let mf = f64::from(m);
        let m2 = 2.0 * mf;

        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < INCOMPLETE_BETA_TINY {
            d = INCOMPLETE_BETA_TINY;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < INCOMPLETE_BETA_TINY {
            c = INCOMPLETE_BETA_TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < INCOMPLETE_BETA_TINY {
            d = INCOMPLETE_BETA_TINY;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < INCOMPLETE_BETA_TINY {
            c = INCOMPLETE_BETA_TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;

        if (del - 1.0).abs() < INCOMPLETE_BETA_EPSILON {
            break;
        }
    }
    h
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
    2.0 / std::f64::consts::PI.sqrt() * math::exp(-x2) * sum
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
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        erf_series(x)
    } else {
        let erfc = math::exp(-a * a) * erfcx_continued_fraction(a);
        (1.0 - erfc).copysign(x)
    }
}

/// The complementary error function, accurate in relative terms in the upper tail (it never
/// forms `1 - erf` for `x >= 1`).
pub(crate) fn erfc(x: f64) -> f64 {
    if x >= 1.0 {
        math::exp(-x * x) * erfcx_continued_fraction(x)
    } else if x <= -1.0 {
        2.0 - erfc(-x)
    } else {
        1.0 - erf_series(x)
    }
}

/// `ln Phi(x)` for the standard normal CDF, stable in both tails: the lower tail goes through the
/// scaled complementary error function so it neither underflows nor cancels, and the upper tail
/// through `ln_1p(-Phi(-x))`.
pub fn ln_ndtr(x: f64) -> f64 {
    let u = -x / std::f64::consts::SQRT_2;
    if u >= 1.0 {
        -std::f64::consts::LN_2 - u * u + math::ln(erfcx_continued_fraction(u))
    } else if u > -1.0 {
        math::ln(0.5 * (1.0 - erf_series(u)))
    } else {
        math::ln_1p(-0.5 * erfc(-u))
    }
}

/// `(ln Phi(x), lambda(x))` with `lambda = phi(x) / Phi(x)` the inverse Mills ratio, both stable in
/// either tail. In the far lower tail (`u = -x/sqrt(2) >= 1`) `lambda = sqrt(2/pi) / erfcx(u)` is
/// computed without exponentiating a large quantity, so the rounding error of `ln Phi` cannot leak
/// into `lambda` (and through its recurrence into every higher derivative of `ln Phi`).
pub(crate) fn ln_ndtr_with_mills(x: f64) -> (f64, f64) {
    let value = ln_ndtr(x);
    let u = -x / std::f64::consts::SQRT_2;
    let lambda = if u >= 1.0 {
        (2.0 / std::f64::consts::PI).sqrt() / erfcx_continued_fraction(u)
    } else {
        math::exp(-0.5 * x * x - 0.5 * math::ln(2.0 * std::f64::consts::PI) - value)
    };
    (value, lambda)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

    /// Issue #356: `ln Gamma(x)` at small `x` against its Taylor series at zero,
    /// `-ln x - gamma x + sum_{k >= 2} (-1)^k zeta(k) x^k / k`, which shares nothing with the
    /// Lanczos form (terms to `k = 7` leave a remainder below `x^8 / 8`). The Lanczos form alone lost
    /// digits as `eps / x` and returned an infinity below about `1e-16`; from `2^-8` up the
    /// function is that form, bit for bit.
    #[test]
    fn ln_gamma_at_small_arguments_is_its_series_at_zero() {
        // zeta(2), ..., zeta(7).
        let zeta = [
            1.644_934_066_848_226_4,
            1.202_056_903_159_594_2,
            1.082_323_233_711_138_2,
            1.036_927_755_143_37,
            1.017_343_061_984_449,
            1.008_349_277_381_922_8,
        ];
        for x in [
            3.0e-3, 1.0e-5, 1.0e-8, 1.0e-12, 1.0e-16, 1.0e-30, 1.0e-160, 1.0e-300, 5.0e-320,
        ] {
            let mut series = -math::ln(x) - EULER_MASCHERONI * x;
            for (j, z) in zeta.iter().enumerate() {
                let k = j as i32 + 2;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                series += sign * z * x.powi(k) / f64::from(k);
            }
            let got = ln_gamma(x);
            assert!(
                got.is_finite() && (got - series).abs() <= 4e-15 * series.abs(),
                "x = {x}: {got} against the series {series}"
            );
        }
        for x in [LANCZOS_SMALLEST, 0.01, 0.37, 1.0, 2.5, 171.3] {
            assert_eq!(ln_gamma(x).to_bits(), lanczos_ln_gamma(x).to_bits(), "{x}");
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() < tolerance,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn ln_gamma_matches_known_closed_forms() {
        assert_close(ln_gamma(0.5), 0.5 * math::ln(std::f64::consts::PI), 1e-12);
        assert_close(ln_gamma(1.0), 0.0, 1e-12);
        assert_close(ln_gamma(2.0), 0.0, 1e-12);
        assert_close(ln_gamma(5.0), math::ln(24.0_f64), 1e-12);
        assert_close(
            ln_gamma(10.0),
            math::ln((1..=9_u32).map(f64::from).product::<f64>()),
            1e-10,
        );
    }

    #[test]
    fn polygamma_order_zero_matches_known_closed_forms() {
        assert_close(polygamma(0, 1.0), -EULER_MASCHERONI, 1e-12);
        assert_close(
            polygamma(0, 0.5),
            -EULER_MASCHERONI - 2.0 * math::ln(2.0_f64),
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
        for n in 0..=5u32 {
            for &x in &[0.3, 1.7, 5.5, 15.0] {
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                let expected = polygamma(n, x) + sign * factorial(n) / x.powi(n as i32 + 1);
                assert_close(polygamma(n, x + 1.0), expected, 1e-9);
            }
        }
    }

    #[test]
    fn regularized_gamma_p_matches_known_closed_forms() {
        // P(1, x) = 1 - e^-x (the exponential CDF).
        for &x in &[0.1, 0.5, 1.0, 2.0, 5.0, 20.0] {
            assert_relative(regularized_gamma_p(1.0, x), 1.0 - math::exp(-x), 1e-13);
        }
        // P(a, 0) = 0, Q(a, 0) = 1, for any a > 0.
        assert_close(regularized_gamma_p(3.0, 0.0), 0.0, 1e-300);
        assert_close(regularized_gamma_q(3.0, 0.0), 1.0, 1e-300);
        // P + Q = 1 everywhere, on both sides of the series/continued-fraction switch (x = a+1).
        for &(a, x) in &[
            (2.0, 1.0),
            (2.0, 5.0),
            (0.5, 0.4),
            (0.5, 3.0),
            (50.0, 49.0),
            (50.0, 51.0),
        ] {
            assert_close(
                regularized_gamma_p(a, x) + regularized_gamma_q(a, x),
                1.0,
                1e-13,
            );
        }
        // Half-integer shape: P(1/2, x) = erf(sqrt(x)) (chi-square df=1 CDF).
        for &x in &[0.1, 1.0, 4.0, 9.0] {
            assert_relative(regularized_gamma_p(0.5, x), erf(x.sqrt()), 1e-12);
        }
    }

    #[test]
    fn regularized_incomplete_beta_matches_known_closed_forms() {
        // I_x(1, 1) = x (the beta(1,1) = uniform distribution).
        for &x in &[0.1, 0.5, 0.9] {
            assert_relative(regularized_incomplete_beta(x, 1.0, 1.0), x, 1e-13);
        }
        // Boundary values.
        assert_close(regularized_incomplete_beta(0.0, 2.0, 3.0), 0.0, 1e-300);
        assert_close(regularized_incomplete_beta(1.0, 2.0, 3.0), 1.0, 1e-300);
        // Symmetry: I_x(a,b) = 1 - I_{1-x}(b,a).
        for &(x, a, b) in &[(0.3, 2.0, 5.0), (0.7, 1.5, 0.5), (0.5, 10.0, 10.0)] {
            assert_close(
                regularized_incomplete_beta(x, a, b),
                1.0 - regularized_incomplete_beta(1.0 - x, b, a),
                1e-12,
            );
        }
        // I_{0.5}(a, a) = 0.5 by symmetry of the a = b case.
        for &a in &[1.0, 2.5, 10.0] {
            assert_close(regularized_incomplete_beta(0.5, a, a), 0.5, 1e-12);
        }
    }

    #[test]
    fn ln_regularized_gamma_p_q_match_the_linear_versions_where_they_do_not_underflow() {
        for &(a, x) in &[(2.5, 3.0), (0.4, 0.3), (10.0, 12.0), (0.5, 20.0)] {
            assert_close(
                ln_regularized_gamma_p(a, x),
                math::ln(regularized_gamma_p(a, x)),
                1e-9,
            );
            assert_close(
                ln_regularized_gamma_q(a, x),
                math::ln(regularized_gamma_q(a, x)),
                1e-9,
            );
        }
    }

    #[test]
    fn ln_regularized_gamma_q_stays_finite_where_the_linear_version_underflows_to_zero() {
        // Q(1, 800): Gamma(shape=1, rate=1) is Exponential(1), so Q(1, x) = exp(-x) exactly and
        // ln Q(1, 800) = -800 exactly -- a known closed form, independent of this module's own
        // internals, to check the log-space path against. The true value is far below the smallest
        // positive f64, so the linear version underflows to an exact 0.0 (whose .ln() is a domain
        // error, not a large finite number) -- exactly the failure this function exists to avoid.
        assert_eq!(regularized_gamma_q(1.0, 800.0), 0.0);
        assert_close(ln_regularized_gamma_q(1.0, 800.0), -800.0, 1e-9);
        // And the complementary case: P(800, 1) underflows the same way.
        assert_eq!(regularized_gamma_p(800.0, 1.0), 0.0);
        assert!(ln_regularized_gamma_p(800.0, 1.0).is_finite());
    }

    #[test]
    fn ln_regularized_incomplete_beta_matches_the_linear_version_and_stays_finite_in_the_tail() {
        for &(x, a, b) in &[(0.3, 2.0, 5.0), (0.7, 1.5, 0.5), (0.5, 10.0, 10.0)] {
            assert_close(
                ln_regularized_incomplete_beta(x, a, b),
                math::ln(regularized_incomplete_beta(x, a, b)),
                1e-9,
            );
        }
        // I_x(a,b) far in its own vanishing tail: a tiny x with a large a underflows the linear
        // version but not the log-space one.
        assert_eq!(regularized_incomplete_beta(1e-8, 50.0, 2.0), 0.0);
        assert!(ln_regularized_incomplete_beta(1e-8, 50.0, 2.0).is_finite());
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
