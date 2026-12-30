//! Steady states of a repeated dose in closed form (issue #495), the reference of the engine's
//! periodic solve. Two results that share nothing with it: the superposition of an unending
//! history of oral doses, a geometric series summed by hand, and the trough of a saturable
//! elimination under a repeated bolus, which its implicit time equation gives exactly.
//!
//! Each is written on [`Jet3`], so its derivatives to third order are the oracle's own.

use crate::jet::Jet3;

/// The central amount `since` after a dose at the steady state of `dose` every `interval`, with
/// first-order absorption `ka` and elimination `k`:
///
/// `D ka / (ka - k) (exp(-k t) / (1 - exp(-k tau)) - exp(-ka t) / (1 - exp(-ka tau)))`.
pub fn oral_cycle(ka: &Jet3, k: &Jet3, dose: f64, interval: f64, since: f64) -> Jet3 {
    let accumulated = |rate: &Jet3| {
        let left = rate.scale(-interval).exp().neg().add_constant(1.0);
        rate.scale(-since).exp().div(&left)
    };
    ka.scale(dose)
        .div(&ka.sub(k))
        .mul(&accumulated(k).sub(&accumulated(ka)))
}

/// The amount just before a dose at the steady state of a bolus `dose` every `interval` under
/// `dx/dt = -vmax x / (km + x)`.
///
/// Between doses `km ln x + x` falls by `vmax tau`. Over one cycle `x` goes from `trough + dose` to
/// `trough`, so `km ln((trough + dose) / trough) = vmax tau - dose`, and
/// `trough = dose / (exp((vmax tau - dose) / km) - 1)`: positive only where the elimination can
/// keep up, `vmax tau > dose`.
pub fn michaelis_menten_trough(vmax: &Jet3, km: &Jet3, dose: f64, interval: f64) -> Jet3 {
    let spare = vmax.scale(interval).add_constant(-dose).div(km);
    spare.exp().add_constant(-1.0).recip().scale(dose)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mantra_types::math;

    /// The series of `oral_cycle` summed term by term, and the trough put back through one cycle
    /// integrated by classical Runge-Kutta steps.
    #[test]
    fn the_closed_forms_are_the_series_and_the_cycle_they_sum() {
        let (ka, k) = (0.9_f64, 0.12_f64);
        let one = |t: f64| 100.0 * ka / (ka - k) * (math::exp(-k * t) - math::exp(-ka * t));
        let series: f64 = (0..400).map(|n| one(3.0 + 12.0 * n as f64)).sum();
        let constant = |value| Jet3::constant(1, value);
        let found = oral_cycle(&constant(ka), &constant(k), 100.0, 12.0, 3.0).v;
        assert!((found - series).abs() < 1e-11 * series, "{found} {series}");

        let (vmax, km) = (25.0, 80.0);
        let trough = michaelis_menten_trough(&constant(vmax), &constant(km), 100.0, 12.0).v;
        let slope = |x: f64| -vmax * x / (km + x);
        let (steps, mut x) = (2000, trough + 100.0);
        let h = 12.0 / steps as f64;
        for _ in 0..steps {
            let a = slope(x);
            let b = slope(x + 0.5 * h * a);
            let c = slope(x + 0.5 * h * b);
            let d = slope(x + h * c);
            x += h / 6.0 * (a + 2.0 * b + 2.0 * c + d);
        }
        assert!((x - trough).abs() < 1e-10 * trough, "{x} {trough}");
    }
}
