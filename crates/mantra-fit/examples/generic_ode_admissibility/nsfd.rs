//! A Mickens-style nonstandard finite-difference step (issue #14, phase 1).
//!
//! `(y_i' - y_i) / phi(h) = sum_j p_ij(y) + q_i - y_i' * (sum_j p_ji(y)) / y_i`: production
//! explicit, each species' own destruction implicit and nonlocal (its rate per unit amount at the
//! step's start, times its amount at the end). Every amount stays nonnegative for every step, since
//! `y_i' = (y_i + phi P_i) / (1 + phi D_i / y_i)` with `P_i, D_i >= 0`. Mass is not conserved: a
//! flow leaves its donor at the end-of-step amount and reaches its receiver at the start-of-step
//! rate, so the two differ by the step's error. That is the scheme's declared price, measured.
//!
//! The denominator is Mickens' `phi(h) = (exp(lambda h) - 1) / lambda` for a declared rate
//! `lambda`: with it the step is exact for `y' = -lambda y` (`y / (1 + phi lambda) = y exp(-lambda
//! h)`), so for one-compartment Michaelis-Menten with `lambda = Vmax / Km` it is exact where the
//! amount is far below `Km` (Mickens 1994; the denominator a fixture uses is the scoring script's
//! declaration). It is first order elsewhere; a step's error is estimated by step doubling.

use crate::mprk::Work;
use crate::pds::Pds;
use mantra_types::math;

pub fn phi(lambda: f64, dt: f64) -> f64 {
    if lambda * dt < 1e-8 {
        dt * (1.0 + 0.5 * lambda * dt)
    } else {
        math::exp_m1(lambda * dt) / lambda
    }
}

/// One NSFD step of length `dt`.
pub fn step(pds: &Pds, y: &[f64], q: &[f64], dt: f64, lambda: f64, work: &mut Work) -> Vec<f64> {
    work.flow_evaluations += 1;
    let n = y.len();
    let mut production = q.to_vec();
    let mut destruction = vec![0.0; n];
    pds.flows(y, |i, j, p| {
        production[i] += p;
        destruction[j] += p;
    });
    let h = phi(lambda, dt);
    (0..n)
        .map(|i| {
            let per_amount = if y[i] > 0.0 {
                destruction[i] / y[i]
            } else {
                0.0
            };
            (y[i] + h * production[i]) / (1.0 + h * per_amount)
        })
        .collect()
}

/// `(two half steps, one full step)`: the step-doubling pair the controller compares.
pub fn doubled(
    pds: &Pds,
    y: &[f64],
    q: &[f64],
    dt: f64,
    lambda: f64,
    work: &mut Work,
) -> (Vec<f64>, Vec<f64>) {
    let half = step(pds, y, q, 0.5 * dt, lambda, work);
    let two_halves = step(pds, &half, q, 0.5 * dt, lambda, work);
    let full = step(pds, y, q, dt, lambda, work);
    (two_halves, full)
}
