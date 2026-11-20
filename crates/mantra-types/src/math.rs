//! The elementary functions every crate computes with (issue #296).
//!
//! `f64::exp`, `f64::ln`, `f64::powf` and the other transcendental methods of `std` call the
//! platform's C runtime (macOS libm, the UCRT on Windows, glibc), and those round differently in
//! the last bit: on 2.2 million inputs across ten functions, macOS and Windows disagreed on 0.01%
//! to 40% of them. A fit, an integrator's step count or a near-tie (a degenerate eigenvector's sign,
//! the design a search selects) followed the platform, so committed evidence compared only where it
//! was recorded. These are the pure-Rust `libm` crate's implementations, which compute the same bits
//! on every platform and toolchain (the same 2.2 million inputs agree bit for bit), within one unit
//! in the last place of the exact value (`tanh` within two). The `std` methods are refused by the
//! workspace's `clippy.toml`. `sqrt` is correctly rounded by IEEE 754 and `powi` is compiled from
//! Rust's own builtins on every target, so neither is routed here.

/// `e^x`.
#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// `e^x - 1`, accurate near zero.
#[inline]
pub fn exp_m1(x: f64) -> f64 {
    libm::expm1(x)
}

/// `2^x`.
#[inline]
pub fn exp2(x: f64) -> f64 {
    libm::exp2(x)
}

/// The natural logarithm.
#[inline]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// `ln(1 + x)`, accurate near zero.
#[inline]
pub fn ln_1p(x: f64) -> f64 {
    libm::log1p(x)
}

/// The base-10 logarithm.
#[inline]
pub fn log10(x: f64) -> f64 {
    libm::log10(x)
}

/// The base-2 logarithm.
#[inline]
pub fn log2(x: f64) -> f64 {
    libm::log2(x)
}

/// `x^y`.
#[inline]
pub fn powf(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// `(sin x, cos x)`.
#[inline]
pub fn sin_cos(x: f64) -> (f64, f64) {
    libm::sincos(x)
}

#[inline]
pub fn tan(x: f64) -> f64 {
    libm::tan(x)
}

#[inline]
pub fn asin(x: f64) -> f64 {
    libm::asin(x)
}

#[inline]
pub fn acos(x: f64) -> f64 {
    libm::acos(x)
}

#[inline]
pub fn atan(x: f64) -> f64 {
    libm::atan(x)
}

/// The angle of `(x, y)`, as `f64::atan2` is `y.atan2(x)`.
#[inline]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[inline]
pub fn sinh(x: f64) -> f64 {
    libm::sinh(x)
}

#[inline]
pub fn cosh(x: f64) -> f64 {
    libm::cosh(x)
}

#[inline]
pub fn tanh(x: f64) -> f64 {
    libm::tanh(x)
}

#[inline]
pub fn asinh(x: f64) -> f64 {
    libm::asinh(x)
}

#[inline]
pub fn acosh(x: f64) -> f64 {
    libm::acosh(x)
}

#[inline]
pub fn atanh(x: f64) -> f64 {
    libm::atanh(x)
}

#[inline]
pub fn cbrt(x: f64) -> f64 {
    libm::cbrt(x)
}

/// `sqrt(x^2 + y^2)` without undue overflow.
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// `x * y + z` rounded once. Without a fused multiply-add instruction (baseline x86_64) `std` calls
/// the C runtime's `fma`.
#[inline]
pub fn mul_add(x: f64, y: f64, z: f64) -> f64 {
    libm::fma(x, y, z)
}

/// `ln sum_i exp(t_i)`, by the largest term (issue #348: the one plain-`f64` reduction every
/// reporting path reads). The rule for a term that is not finite is declared: a NaN term gives NaN;
/// a `+inf` term gives `+inf`; no terms, or every term `-inf`, give `-inf` (a probability of zero).
pub fn log_sum_exp(terms: &[f64]) -> f64 {
    if terms.iter().any(|term| term.is_nan()) {
        return f64::NAN;
    }
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + ln(terms.iter().map(|term| exp(term - max)).sum::<f64>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_sum_exp_reduces_by_the_largest_term_and_declares_the_non_finite_cases() {
        assert_eq!(log_sum_exp(&[0.0, 0.0]), ln(2.0));
        assert_eq!(log_sum_exp(&[1000.0, 1000.0]), 1000.0 + ln(2.0));
        assert_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
        assert_eq!(
            log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
        assert_eq!(log_sum_exp(&[f64::NEG_INFINITY, 0.0]), 0.0);
        assert_eq!(log_sum_exp(&[f64::INFINITY, 0.0]), f64::INFINITY);
        assert!(log_sum_exp(&[f64::NAN, f64::NEG_INFINITY]).is_nan());
        assert!(log_sum_exp(&[f64::NAN, 1.0]).is_nan());
    }

    /// The values a platform's own functions agree on to the last place are what these give.
    #[test]
    fn exact_cases_are_exact() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(powf(2.0, 10.0), 1024.0);
        assert_eq!(exp_m1(0.0), 0.0);
        assert_eq!(ln_1p(0.0), 0.0);
        assert_eq!(atan2(0.0, 1.0), 0.0);
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
        assert_eq!(mul_add(2.0, 3.0, 1.0), 7.0);
        assert_eq!(hypot(3.0, 4.0), 5.0);
        assert_eq!(cbrt(27.0), 3.0);
    }

    /// The bits on three inputs, as macOS aarch64 and Windows x86_64 both computed them: a change of
    /// implementation (a `libm` upgrade) is a change of every committed result and must show here.
    #[test]
    fn the_bits_are_the_recorded_ones() {
        // `exp(1)` is one unit in the last place above the correctly rounded `e`
        // (`0x4005bf0a8b145769`), within the crate's stated accuracy.
        assert_eq!(exp(1.0).to_bits(), 0x4005bf0a8b14576a);
        assert_eq!(ln(10.0).to_bits(), 0x40026bb1bbb55516);
        assert_eq!(powf(1.5, 2.5).to_bits(), 0x40060b9fd68a4554);
    }
}
