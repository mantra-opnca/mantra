//! Independent closed-form oracle for a genuinely **nonlinear** `GenericOde` fixture — single-
//! compartment IV bolus with Michaelis-Menten elimination, `dA/dt = -Vmax*A/(Km+A)`, `A(0) = Dose`
//! (issue #31). Unlike `crates/mantra-reference/src/ode.rs`'s matrix-exponential oracle (which only
//! evaluates `exp(A(p)*t)` for a parameter-dependent but *state-independent* `A`, and so cannot
//! validate a state-dependent RHS at all), this fixture's exact solution is the Lambert W function:
//! separating variables and integrating gives `Km*ln(A/A0) + (A - A0) = -Vmax*t`; substituting
//! `x = A/Km` turns this into `x*e^x = z`, i.e. `A(t) = Km*W0(z)` where
//! `z = (A0/Km)*exp((A0 - Vmax*t)/Km)`. This is the *exact* solution (a standard MM-elimination
//! identity), not an approximation.
//!
//! `lambert_w0` is evaluated by Halley's method on the root-finding problem `w*e^w - z = 0` — a
//! scalar transcendental root-find, algorithmically unrelated to diffsol's adaptive multistep BDF
//! stepper (`mantra_engine::ode`), in the same spirit `ode.rs`'s scaling-and-squaring `expm` was
//! accepted as independent of diffsol in `validation/solver-spike/README.md`.
//!
//! Parameter sensitivities are obtained by chain-ruling the standard Lambert-W derivative
//! identities `dW/dz = W/(z*(1+W))` and `d²W/dz² = -W²*(W+2)/(z²*(1+W)³)` (both independently
//! re-derived from `W*e^W = z` by implicit differentiation, not merely quoted — see the module
//! tests) through `z(Vmax, Km, t)`, exactly as `ode.rs`'s functions differentiate the matrix
//! exponential through `A(p)`. Individual-parameter partials (`d/dVmax`, `d/dKm`) are returned raw;
//! composing them into a joint `[log Vmax, log Km, eta_Vmax]` coordinate is the calling example's
//! job (`crates/mantra-engine/examples/ode_nonlinear_*_independent_oracle_validation.rs`), matching
//! `ode_second_order_independent_oracle_validation.rs`'s own division of labor.
//!
//! Third-/fourth-order sensitivities are **not provided here** — see
//! `validation/ode/README.md`'s Michaelis-Menten section for why: `log z` is not a linear
//! functional of `[log Vmax, log Km]` (the `1/Km` factor in `(A0 - Vmax*t)/Km` breaks the
//! monomial/pure-exponential trick `ode.rs`'s higher-order oracle relies on), so a third-/fourth-
//! order oracle would need a fresh, undesigned multivariate Faà-di-Bruno expansion. Documented as an
//! explicit scope limit, not a silent omission.

/// Lambert W, principal branch (`W0`), via Halley's method on `w*e^w - z = 0`. Domain: `z >= 0`
/// only (Michaelis-Menten's `z` is always positive for `A0, Km, Vmax > 0`, `t >= 0`) — the branch
/// point near `z = -1/e` is never approached, so a single fixed-form seed suffices everywhere.
pub fn lambert_w0(z: f64) -> f64 {
    debug_assert!(z >= 0.0 && z.is_finite());
    if z == 0.0 {
        return 0.0;
    }
    // Seed: Winitzki's global approximation (accurate to a few percent for every z >= 0, no
    // singularity anywhere on that domain — unlike a log-log asymptotic seed, which blows up as
    // z -> 1). Halley's method below has cubic convergence, so a few-percent seed reaches f64
    // precision in a handful of iterations regardless of z's magnitude.
    let l1 = (1.0 + z).ln();
    let l2 = (1.0 + l1).ln();
    let mut w = l1 * (1.0 - l2 / (2.0 + l1));
    // Halley's method: cubically convergent, a handful of steps reach f64 precision.
    for _ in 0..8 {
        let ew = w.exp();
        let wew = w * ew;
        let f = wew - z;
        let denom = ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0);
        if denom == 0.0 {
            break;
        }
        let step = f / denom;
        w -= step;
        if step.abs() < 1e-15 * w.abs().max(1.0) {
            break;
        }
    }
    w
}

/// `z(Vmax, Km, t)` and its natural-log, both needed by every function below.
fn z_and_log_z(vmax: f64, km: f64, a0: f64, t: f64) -> (f64, f64) {
    let log_z = a0.ln() - km.ln() + (a0 - vmax * t) / km;
    (log_z.exp(), log_z)
}

/// Exact closed-form state `A(t) = Km*W0(z)`, `z = (A0/Km)*exp((A0 - Vmax*t)/Km)`.
pub fn michaelis_menten_state(vmax: f64, km: f64, a0: f64, t: f64) -> f64 {
    let (z, _) = z_and_log_z(vmax, km, a0, t);
    km * lambert_w0(z)
}

/// State plus exact first-order sensitivities `[dA/dVmax, dA/dKm]`, via
/// `dA/dVmax = -t*W/(1+W)` and `dA/dKm = W*(W-f)/(1+W)` where `f = (A0 - Vmax*t)/Km` — both
/// independently re-derived from `A = Km*W(z)` and `dW/dz = W/(z*(1+W))` (see module tests for the
/// derivation cross-check against finite differences of `michaelis_menten_state`).
pub fn michaelis_menten_state_and_sensitivity(
    vmax: f64,
    km: f64,
    a0: f64,
    t: f64,
) -> (f64, [f64; 2]) {
    let (z, _) = z_and_log_z(vmax, km, a0, t);
    let w = lambert_w0(z);
    let f = (a0 - vmax * t) / km;
    let a = km * w;
    let d_vmax = -t * w / (1.0 + w);
    let d_km = w * (w - f) / (1.0 + w);
    (a, [d_vmax, d_km])
}

/// State plus exact first- and second-order sensitivities (gradient `[dA/dVmax, dA/dKm]`, Hessian
/// `[[d²A/dVmax², d²A/dVmax dKm], [d²A/dVmax dKm, d²A/dKm²]]`), via one further implicit
/// differentiation of `dW/dz = W/(z(1+W))`:
///
/// - `d²A/dVmax² = t²*W / (Km*(1+W)³)`
/// - `d²A/dVmax dKm = t*W*(1+f) / (Km*(1+W)³)`
/// - `d²A/dKm² = W*((1+f)² - (1+W)²) / (Km*(1+W)³)`
///
/// where `f = (A0 - Vmax*t)/Km`. Independently re-derived (not quoted) from
/// `d²W/dz² = -W²(W+2)/(z²(1+W)³)`; cross-checked in the module tests both against finite
/// differences of the first-order sensitivity closed forms above and against the exact boundary
/// identity `W(z(t=0)) = f(t=0) = A0/Km`, under which every second partial vanishes at `t=0`
/// (`A(0) = A0` has no Vmax/Km-dependence at any order).
pub fn michaelis_menten_state_and_second_order_sensitivity(
    vmax: f64,
    km: f64,
    a0: f64,
    t: f64,
) -> (f64, [f64; 2], [[f64; 2]; 2]) {
    let (z, _) = z_and_log_z(vmax, km, a0, t);
    let w = lambert_w0(z);
    let f = (a0 - vmax * t) / km;
    let a = km * w;
    let one_plus_w = 1.0 + w;
    let d_vmax = -t * w / one_plus_w;
    let d_km = w * (w - f) / one_plus_w;
    let denom = km * one_plus_w.powi(3);
    let d_vmax_vmax = t * t * w / denom;
    let d_vmax_km = t * w * (1.0 + f) / denom;
    let d_km_km = w * ((1.0 + f).powi(2) - one_plus_w.powi(2)) / denom;
    (
        a,
        [d_vmax, d_km],
        [[d_vmax_vmax, d_vmax_km], [d_vmax_km, d_km_km]],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambert_w0_matches_known_values() {
        assert!(lambert_w0(0.0).abs() < 1e-15);
        assert!((lambert_w0(std::f64::consts::E) - 1.0).abs() < 1e-13);
        // The omega constant: W(1) = Omega ~= 0.5671432904097838.
        assert!((lambert_w0(1.0) - 0.5671432904097838).abs() < 1e-13);
    }

    #[test]
    fn lambert_w0_round_trips_over_a_wide_range() {
        for &z in &[1e-6, 1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 1e3, 1e6, 1e12] {
            let w = lambert_w0(z);
            let reconstructed = w * w.exp();
            let scale = z.abs().max(1.0);
            assert!(
                (reconstructed - z).abs() / scale < 1e-10,
                "z={z}: w={w}, w*e^w={reconstructed}"
            );
        }
    }

    #[test]
    fn state_matches_dose_at_t_zero() {
        let (a0, km, vmax) = (100.0, 80.0, 40.0);
        let a = michaelis_menten_state(vmax, km, a0, 0.0);
        assert!((a - a0).abs() / a0 < 1e-12);
    }

    #[test]
    fn state_is_positive_and_monotonically_decreasing() {
        let (a0, km, vmax) = (100.0, 80.0, 40.0);
        let mut previous = a0;
        for &t in &[0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0] {
            let a = michaelis_menten_state(vmax, km, a0, t);
            assert!(a > 0.0 && a < previous, "t={t}: a={a}, previous={previous}");
            previous = a;
        }
    }

    #[test]
    fn first_order_sensitivity_matches_finite_difference_of_state() {
        let (a0, km, vmax, t) = (100.0, 80.0, 40.0, 2.0);
        let (_, [d_vmax, d_km]) = michaelis_menten_state_and_sensitivity(vmax, km, a0, t);

        let h_vmax = 1e-5 * vmax;
        let fd_vmax = (michaelis_menten_state(vmax + h_vmax, km, a0, t)
            - michaelis_menten_state(vmax - h_vmax, km, a0, t))
            / (2.0 * h_vmax);
        assert!(
            (d_vmax - fd_vmax).abs() / fd_vmax.abs() < 1e-6,
            "dA/dVmax: closed={d_vmax} fd={fd_vmax}"
        );

        let h_km = 1e-5 * km;
        let fd_km = (michaelis_menten_state(vmax, km + h_km, a0, t)
            - michaelis_menten_state(vmax, km - h_km, a0, t))
            / (2.0 * h_km);
        assert!(
            (d_km - fd_km).abs() / fd_km.abs() < 1e-6,
            "dA/dKm: closed={d_km} fd={fd_km}"
        );
    }

    #[test]
    fn first_order_sensitivity_vanishes_at_t_zero() {
        let (a0, km, vmax) = (100.0, 80.0, 40.0);
        let (_, [d_vmax, d_km]) = michaelis_menten_state_and_sensitivity(vmax, km, a0, 0.0);
        assert!(d_vmax.abs() < 1e-9, "d_vmax={d_vmax}");
        assert!(d_km.abs() < 1e-9, "d_km={d_km}");
    }

    #[test]
    fn second_order_sensitivity_matches_finite_difference_of_first_order() {
        let (a0, km, vmax, t) = (100.0, 80.0, 40.0, 2.0);
        let (_, _, hessian) = michaelis_menten_state_and_second_order_sensitivity(vmax, km, a0, t);

        let h_vmax = 1e-4 * vmax;
        let (_, [dp_vmax, _]) = michaelis_menten_state_and_sensitivity(vmax + h_vmax, km, a0, t);
        let (_, [dm_vmax, _]) = michaelis_menten_state_and_sensitivity(vmax - h_vmax, km, a0, t);
        let fd_vmax_vmax = (dp_vmax - dm_vmax) / (2.0 * h_vmax);
        assert!(
            (hessian[0][0] - fd_vmax_vmax).abs() / fd_vmax_vmax.abs() < 1e-5,
            "d2A/dVmax2: closed={} fd={fd_vmax_vmax}",
            hessian[0][0]
        );

        let h_km = 1e-4 * km;
        let (_, [dp_vmax_km, _]) = michaelis_menten_state_and_sensitivity(vmax, km + h_km, a0, t);
        let (_, [dm_vmax_km, _]) = michaelis_menten_state_and_sensitivity(vmax, km - h_km, a0, t);
        let fd_vmax_km = (dp_vmax_km - dm_vmax_km) / (2.0 * h_km);
        assert!(
            (hessian[0][1] - fd_vmax_km).abs() / fd_vmax_km.abs() < 1e-5,
            "d2A/dVmaxdKm: closed={} fd={fd_vmax_km}",
            hessian[0][1]
        );

        let (_, [_, dp_km_km]) = michaelis_menten_state_and_sensitivity(vmax, km + h_km, a0, t);
        let (_, [_, dm_km_km]) = michaelis_menten_state_and_sensitivity(vmax, km - h_km, a0, t);
        let fd_km_km = (dp_km_km - dm_km_km) / (2.0 * h_km);
        assert!(
            (hessian[1][1] - fd_km_km).abs() / fd_km_km.abs() < 1e-5,
            "d2A/dKm2: closed={} fd={fd_km_km}",
            hessian[1][1]
        );
    }

    #[test]
    fn second_order_sensitivity_vanishes_at_t_zero() {
        let (a0, km, vmax) = (100.0, 80.0, 40.0);
        let (_, _, hessian) =
            michaelis_menten_state_and_second_order_sensitivity(vmax, km, a0, 0.0);
        for row in &hessian {
            for &value in row {
                assert!(value.abs() < 1e-9, "expected 0 at t=0, got {value}");
            }
        }
    }
}
