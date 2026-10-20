//! The C runtime's math symbols, defined over the pure-Rust `libm` (issue #296).
//!
//! Every crate in the workspace computes its transcendentals through [`crate::math`], which the
//! workspace's `clippy.toml` enforces. Dependencies do not: diffsol's step-size control raises to
//! a power through `num_traits::Pow` (`f64::powf`) on every adaptive step and when it picks an
//! initial step, and nalgebra's singular-value decomposition takes `hypot` through simba. Those
//! `std` methods call the platform's C runtime, so an integrator's steps, and everything after
//! them, followed the platform. Defining the symbols here binds every such call in a binary that
//! links this crate (all of them do) to the same `libm` implementations `crate::math` uses: a
//! definition in the program is preferred over the C runtime's on macOS and Windows and in a
//! Linux executable (on MSVC `std` calls `hypot` as `_hypot`, defined here too). A Linux shared
//! library (the R package) binds its own references to its own
//! definitions only when linked with `-Bsymbolic`, which the R package's `configure` writes into
//! its `Makevars` on every platform but macOS.
//! `mantra-engine`'s `c_runtime_math` test holds the binding.
//!
//! With the `c-math-audit` feature each symbol also records, to stderr, the first three distinct
//! call sites that reach it: the way to find a dependency that still computes through the C
//! runtime.

#[cfg(feature = "c-math-audit")]
fn record(name: &'static str) {
    use std::sync::Mutex;
    static SEEN: Mutex<Vec<(&'static str, String)>> = Mutex::new(Vec::new());
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let caller = trace
        .lines()
        .filter(|line| {
            line.contains(": ")
                && !line.contains("c_runtime_math")
                && !line.contains("backtrace")
                && !line.contains("std::")
                && !line.contains("core::")
        })
        .take(3)
        .collect::<Vec<_>>()
        .join(" <- ");
    if let Ok(mut seen) = SEEN.lock() {
        let count = seen
            .iter()
            .filter(|(seen_name, _)| *seen_name == name)
            .count();
        if count < 3 && !seen.iter().any(|(n, c)| *n == name && *c == caller) {
            eprintln!("C-MATH-AUDIT {name}: {caller}");
            seen.push((name, caller));
        }
    }
}

#[cfg(not(feature = "c-math-audit"))]
#[inline(always)]
fn record(_name: &'static str) {}

macro_rules! unary {
    ($($symbol:ident => $libm:ident),* $(,)?) => {$(
        #[no_mangle]
        pub extern "C" fn $symbol(x: f64) -> f64 {
            record(stringify!($symbol));
            libm::$libm(x)
        }
    )*};
}

macro_rules! binary {
    ($($symbol:ident => $libm:ident),* $(,)?) => {$(
        #[no_mangle]
        pub extern "C" fn $symbol(x: f64, y: f64) -> f64 {
            record(stringify!($symbol));
            libm::$libm(x, y)
        }
    )*};
}

unary!(
    exp => exp, exp2 => exp2, expm1 => expm1, log => log, log2 => log2, log10 => log10,
    log1p => log1p, sin => sin, cos => cos, tan => tan, sinh => sinh, cosh => cosh,
    tanh => tanh, asin => asin, acos => acos, atan => atan, cbrt => cbrt, asinh => asinh,
    acosh => acosh, atanh => atanh,
);
binary!(pow => pow, atan2 => atan2, hypot => hypot);

/// The MSVC C runtime's name for `hypot`, which `std`'s `f64::hypot` calls there.
#[cfg(target_env = "msvc")]
#[no_mangle]
pub extern "C" fn _hypot(x: f64, y: f64) -> f64 {
    record("_hypot");
    libm::hypot(x, y)
}

/// `x * y + z` rounded once, which `f64::mul_add` calls without a fused multiply-add instruction.
#[no_mangle]
pub extern "C" fn fma(x: f64, y: f64, z: f64) -> f64 {
    record("fma");
    libm::fma(x, y, z)
}
