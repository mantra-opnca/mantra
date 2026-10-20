//! Independent oracle for a `generic_ode` component dosed via `GenericOdeDosing::Transit` (issue
//! #93): the transit input rate $R_{\mathrm{in}}(t)$ (a plain Gamma/Erlang density — no
//! convolution is needed once the receiving disposition is arbitrary, unlike
//! `transit_absorption_linear`'s own closed form) fed as a forcing term into a fixed-step RK4
//! integration of the receiving ODE. Shares no code with `mantra-engine::ode` or
//! `mantra-engine::transit_absorption`: the density reuses only this crate's own
//! [`independent_lgamma`], and the integrator is a textbook classical RK4, not diffsol.
//!
//! Two oracle roles:
//! 1. [`transit_input_rate_reference`] alone, cross-checked against `transit_absorption_linear`'s
//!    own oracle machinery by mass conservation (see this crate's tests).
//! 2. [`integrate_transit_forced_ode`], generic over an arbitrary (possibly nonlinear) RHS
//!    closure `f(t, y) -> dy/dt` that itself adds the forcing — letting the *same* oracle validate
//!    both a linear receiving disposition (reproducing `transit_absorption_linear`) and a
//!    genuinely nonlinear one (e.g. Michaelis-Menten elimination), which no existing oracle in
//!    this crate exercises together with transit dosing.
use mantra_types::math;

use crate::independent_lgamma;

/// $R_{\mathrm{in}}(\Delta t) = D \cdot F \cdot \frac{k_{\mathrm{tr}}^N}{\Gamma(N)} \Delta t^{N-1} e^{-k_{\mathrm{tr}} \Delta t}$,
/// zero for `elapsed <= 0`. An independent re-derivation of the same closed form
/// `mantra_engine::transit_absorption::transit_input_rate` computes (there, generic over
/// `DualNumber` for exact derivatives; here, plain `f64` only — this crate never needs
/// derivatives of its own oracles, only their values).
pub fn transit_input_rate_reference(
    ktr: f64,
    n: f64,
    bioavailability: f64,
    dose_amount: f64,
    elapsed: f64,
) -> f64 {
    if elapsed <= 0.0 || dose_amount == 0.0 {
        return 0.0;
    }
    let log_density =
        n * math::ln(ktr) - independent_lgamma(n) + (n - 1.0) * math::ln(elapsed) - ktr * elapsed;
    math::exp(log_density) * bioavailability * dose_amount
}

/// Sums [`transit_input_rate_reference`] over every dose in `doses` (`(nominal_time, amount)`
/// pairs) whose nominal time is at or before `t`.
pub fn transit_forcing_reference(
    doses: &[(f64, f64)],
    ktr: f64,
    n: f64,
    bioavailability: f64,
    t: f64,
) -> f64 {
    doses
        .iter()
        .filter(|&&(dose_time, _)| dose_time <= t)
        .map(|&(dose_time, amount)| {
            transit_input_rate_reference(ktr, n, bioavailability, amount, t - dose_time)
        })
        .sum()
}

/// Classical fixed-step RK4 integration of `dy/dt = rhs(t, y)` from `(t0, y0)` to `t_end`, in
/// `steps` equal substeps. `rhs` is the *whole* right-hand side, including whatever forcing term
/// the caller has already folded in (see this module's doc comment) — this function knows nothing
/// about transit dosing specifically, only about integrating an arbitrary vector field.
pub fn integrate_transit_forced_ode<F: Fn(f64, &[f64]) -> Vec<f64>>(
    rhs: F,
    t0: f64,
    y0: &[f64],
    t_end: f64,
    steps: usize,
) -> Vec<f64> {
    let n = y0.len();
    let mut y = y0.to_vec();
    let mut t = t0;
    let h = (t_end - t0) / steps as f64;
    if h == 0.0 {
        return y;
    }
    let add_scaled = |a: &[f64], b: &[f64], scale: f64| -> Vec<f64> {
        (0..n).map(|i| a[i] + scale * b[i]).collect()
    };
    for _ in 0..steps {
        let k1 = rhs(t, &y);
        let k2 = rhs(t + h / 2.0, &add_scaled(&y, &k1, h / 2.0));
        let k3 = rhs(t + h / 2.0, &add_scaled(&y, &k2, h / 2.0));
        let k4 = rhs(t + h, &add_scaled(&y, &k3, h));
        for i in 0..n {
            y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        t += h;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mass conservation: integrating the bare density over elapsed time recovers the dosed
    /// amount, the same property `mantra_engine::transit_absorption`'s own unit test checks for
    /// the production kernel — an independent confirmation the two implementations agree on what
    /// "the transit input rate" means, not just that each is internally consistent.
    #[test]
    fn transit_input_rate_reference_integrates_to_the_dosed_amount() {
        let dose = 100.0;
        for ktr in [0.3_f64, 1.2, 3.0] {
            for n in [1.0_f64, 2.5, 5.0] {
                let bio = 0.8;
                let f = |t: f64| transit_input_rate_reference(ktr, n, bio, dose, t);
                let upper = (n + 15.0 * n.sqrt() + 20.0) / ktr;
                let mass = crate::adaptive_simpson(&f, 0.0, upper, 1e-12, 60);
                let expected = dose * bio;
                assert!(
                    (mass - expected).abs() < 1e-6 * expected,
                    "ktr={ktr}, n={n}: integrated mass {mass}, expected {expected}"
                );
            }
        }
    }

    /// RK4 alone, on a trivial `dy/dt = -y` decay with no forcing: reproduces `exp(-t)` to RK4's
    /// own local-truncation-error bound, confirming the integrator itself before it's trusted to
    /// carry the transit forcing.
    #[test]
    fn rk4_matches_exponential_decay() {
        let y = integrate_transit_forced_ode(|_t, y| vec![-y[0]], 0.0, &[1.0], 3.0, 300);
        let expected = math::exp(-3.0_f64);
        assert!((y[0] - expected).abs() < 1e-8);
    }
}
