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
//! Third-/fourth-order sensitivities are **not provided by the closed-form functions here** — see
//! `validation/ode/README.md`'s Michaelis-Menten section for why: `log z` is not a linear
//! functional of `[log Vmax, log Km]` (the `1/Km` factor in `(A0 - Vmax*t)/Km` breaks the
//! monomial/pure-exponential trick `ode.rs`'s higher-order oracle relies on). Issue #105 adds
//! [`michaelis_menten_state_jet`], which carries the state through third order as a
//! [`crate::jet::Jet3`] in arbitrary coordinates — including a parameter-dependent initial
//! amount — using the Faà-di-Bruno expansion of `W0` about `z`. Fourth order remains a scope limit.
use mantra_types::math;

use crate::jet::Jet3;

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
    let l1 = math::ln(1.0 + z);
    let l2 = math::ln(1.0 + l1);
    let mut w = l1 * (1.0 - l2 / (2.0 + l1));
    // Halley's method: cubically convergent, a handful of steps reach f64 precision.
    for _ in 0..8 {
        let ew = math::exp(w);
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
    let log_z = math::ln(a0) - math::ln(km) + (a0 - vmax * t) / km;
    (math::exp(log_z), log_z)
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

/// `A(t) = Km * W0(z)` as a [`Jet3`] through third order in whatever coordinates `vmax`, `km` and
/// `a0` are jets of (issue #105: `a0` may itself depend on the parameters, e.g. a baseline
/// `A0 * exp(eta)`, and may be exactly zero).
///
/// `z = (a0 / km) * exp((a0 - vmax*t) / km)` is formed *without* a logarithm, so `a0 = 0` is exact:
/// `W0(0) = 0` and `dA/da0 = exp(-vmax*t/km)` there. The derivatives of `W0` with respect to `z`
/// are written in terms of `w = W0(z)` alone, from `w*e^w = z`: with `g(w) = e^-w/(1+w)`, the first
/// three derivatives are `g`, `g'(w) g` and `(g''(w) g + g'(w)^2) g`, where
/// `g' = -e^-w (2+w)/(1+w)^2` and `g'' = e^-w (w^2+4w+5)/(1+w)^3` — nonsingular at `z = 0`, unlike
/// the `W/(z(1+W))` form the first- and second-order functions above use.
pub fn michaelis_menten_state_jet(vmax: &Jet3, km: &Jet3, a0: &Jet3, t: f64) -> Jet3 {
    let exponent = a0.sub(&vmax.scale(t)).div(km);
    let z = a0.div(km).mul(&exponent.exp());
    let w = lambert_w0(z.v);
    let (e, d) = (math::exp(-w), 1.0 + w);
    let g = e / d;
    let g1 = -e * (2.0 + w) / (d * d);
    let g2 = e * (w * w + 4.0 * w + 5.0) / (d * d * d);
    z.compose(w, g, g1 * g, (g2 * g + g1 * g1) * g).mul(km)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Jet of the state in `[vmax, km, a0]` against the closed-form first/second-order functions
    /// (independent derivations) and central finite differences of the lower-order jet for the
    /// rest, including every A0 derivative.
    #[test]
    fn state_jet_matches_the_closed_form_sensitivities() {
        let (vmax, km, a0, t) = (40.0, 80.0, 100.0, 2.0);
        let at = |x: [f64; 3]| {
            michaelis_menten_state_jet(
                &Jet3::variable(3, 0, x[0]),
                &Jet3::variable(3, 1, x[1]),
                &Jet3::variable(3, 2, x[2]),
                t,
            )
        };
        let base = [vmax, km, a0];
        let jet = at(base);
        let (a, [d_vmax, d_km], hessian) =
            michaelis_menten_state_and_second_order_sensitivity(vmax, km, a0, t);
        assert!((jet.v - a).abs() < 1e-11 * a);
        assert!((jet.g[0] - d_vmax).abs() < 1e-11 * (1.0 + d_vmax.abs()));
        assert!((jet.g[1] - d_km).abs() < 1e-11 * (1.0 + d_km.abs()));
        for (i, row) in hessian.iter().enumerate() {
            for (j, &expected) in row.iter().enumerate() {
                assert!(
                    (jet.h_at(i, j) - expected).abs() < 1e-10 * (1.0 + expected.abs()),
                    "h[{i}][{j}] {} vs {expected}",
                    jet.h_at(i, j)
                );
            }
        }
        for i in 0..3 {
            let h = 1e-5 * base[i];
            let (mut up, mut down) = (base, base);
            up[i] += h;
            down[i] -= h;
            let (u, d) = (at(up), at(down));
            for j in 0..3 {
                let fd = (u.g[j] - d.g[j]) / (2.0 * h);
                assert!(
                    (jet.h_at(i, j) - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                    "h[{i}][{j}]"
                );
                for k in 0..3 {
                    let fd3 = (u.h_at(j, k) - d.h_at(j, k)) / (2.0 * h);
                    assert!(
                        (jet.t_at(i, j, k) - fd3).abs() < 1e-5 * (1.0 + fd3.abs()),
                        "t[{i}][{j}][{k}] {} vs {fd3}",
                        jet.t_at(i, j, k)
                    );
                }
            }
        }
    }

    /// At `a0 = 0` the state is exactly 0 and `dA/da0 = exp(-vmax t / km)`. With
    /// `z = (c/km) a (1 + a/km + ...)`, `c = exp(-vmax t / km)`, and `W = z - z^2 + ...`, the second
    /// derivative is `km (2 c/km^2 - 2 c^2/km^2)`.
    #[test]
    fn state_jet_is_exact_at_a_zero_baseline() {
        let (vmax, km, t) = (40.0, 80.0, 3.0);
        let jet = michaelis_menten_state_jet(
            &Jet3::constant(1, vmax),
            &Jet3::constant(1, km),
            &Jet3::variable(1, 0, 0.0),
            t,
        );
        let decay = math::exp(-vmax * t / km);
        assert_eq!(jet.v, 0.0);
        assert!((jet.g[0] - decay).abs() < 1e-14);
        let d2 = km * (2.0 * decay / (km * km) - 2.0 * decay * decay / (km * km));
        assert!(
            (jet.h_at(0, 0) - d2).abs() < 1e-13,
            "{} vs {d2}",
            jet.h_at(0, 0)
        );
        let tiny = michaelis_menten_state_jet(
            &Jet3::constant(1, vmax),
            &Jet3::constant(1, km),
            &Jet3::variable(1, 0, 1e-9),
            t,
        );
        assert!((tiny.g[0] - decay).abs() < 1e-7);
    }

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
            let reconstructed = w * math::exp(w);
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
