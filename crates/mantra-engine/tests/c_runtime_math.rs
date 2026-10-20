//! Issue #296: the C runtime's math symbols are `mantra_types::math`'s in a binary that links
//! diffsol and nalgebra, which call them through `std` (`num_traits::Pow` is `f64::powf`, simba's
//! `hypot` is `f64::hypot`). The platform's own `pow` differs from `libm`'s on about one input in
//! ten of these (macOS aarch64 and Windows x86_64 alike), so a lost binding fails here.

use mantra_types::math;

extern "C" {
    fn pow(x: f64, y: f64) -> f64;
    fn hypot(x: f64, y: f64) -> f64;
    fn exp(x: f64) -> f64;
    fn log(x: f64) -> f64;
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
#[allow(clippy::disallowed_methods)] // what `num_traits::Pow` and simba call is the point here
fn the_c_runtime_math_symbols_are_libm_in_a_binary_that_links_diffsol() {
    let mut rng = Lcg(296);
    for _ in 0..20_000 {
        let base = math::exp(-7.0 + 14.0 * rng.next());
        let exponent = -3.0 + 6.0 * rng.next();
        let x = -50.0 + 100.0 * rng.next();
        let expected = math::powf(base, exponent).to_bits();
        assert_eq!(
            unsafe { pow(base, exponent) }.to_bits(),
            expected,
            "pow({base}, {exponent})"
        );
        assert_eq!(
            base.powf(exponent).to_bits(),
            expected,
            "f64::powf({base}, {exponent})"
        );
        assert_eq!(
            unsafe { hypot(base, exponent) }.to_bits(),
            math::hypot(base, exponent).to_bits()
        );
        assert_eq!(
            base.hypot(exponent).to_bits(),
            math::hypot(base, exponent).to_bits()
        );
        assert_eq!(
            unsafe { exp(x) }.to_bits(),
            math::exp(x).to_bits(),
            "exp({x})"
        );
        assert_eq!(
            unsafe { log(base) }.to_bits(),
            math::ln(base).to_bits(),
            "log({base})"
        );
    }
}
