//! Modified Patankar schemes for a declared production-destruction system (issue #14, phase 1).
//!
//! Each stage solves `A x = b` where `A` has a positive diagonal, nonpositive off-diagonal entries
//! and unit column sums (an M-matrix with `A^-1 >= 0`) and `b >= 0`, so every stage value is
//! nonnegative for every step size, and a flow enters its receiver's row and its donor's row with
//! the same coefficient on the same unknown, so the flows' total is conserved to rounding. Those
//! two properties are algebraic: they hold for any step, which is the claim under test; the
//! accuracy is the scheme's order, measured, not assumed.
//!
//! - `mpe`: modified Patankar-Euler (Burchard, Deleersnijder & Meister 2003), first order.
//! - `mprk22`: MPRK22 with `alpha = 1` (Kopecz & Meister 2018, Numer. Math. 138), second order; the
//!   MPE stage it starts from is its embedded first-order solution.
//! - `mpdec(K)`: modified Patankar deferred correction (Offner, Torlo et al. 2020, Appl. Numer.
//!   Math. 153), `K` corrections on `K - 1` equispaced subintervals, order `K`; correction `K - 1`
//!   is its embedded solution.
//!
//! A state-independent production `q` (synthesis, an infusion) is explicit: it adds `dt * c * q`
//! to `b`, which keeps `b >= 0` and is exact for a production constant over the step.

use crate::pds::Pds;

/// What one step's linear solves cost.
#[derive(Debug, Default, Clone, Copy)]
pub struct Work {
    pub flow_evaluations: u64,
    pub linear_solves: u64,
    /// MPDeC terms with a negative quadrature weight whose Patankar weight would divide by an
    /// empty receiver: folded into the same flow's nonnegative terms (see `mpdec_stage`).
    pub folded_terms: u64,
}

/// Solves the `n x n` system `a x = b` by Gaussian elimination with partial pivoting.
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        if a[pivot][col].abs() < 1e-300 || !a[pivot][col].is_finite() {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let (upper, lower) = a.split_at_mut(col + 1);
        let pivot_row = &upper[col];
        for (offset, row) in lower.iter_mut().enumerate() {
            let factor = row[col] / pivot_row[col];
            if factor != 0.0 {
                for (entry, &pivot_entry) in row[col..].iter_mut().zip(&pivot_row[col..]) {
                    *entry -= factor * pivot_entry;
                }
                b[col + 1 + offset] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in row + 1..n {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    Some(x)
}

/// The flows of `pds` at `y` as `(receiver, donor, rate)`.
fn flows_at(pds: &Pds, y: &[f64], work: &mut Work) -> Vec<(usize, usize, f64)> {
    work.flow_evaluations += 1;
    let mut out = Vec::new();
    pds.flows(y, |i, j, p| {
        if p > 0.0 {
            out.push((i, j, p));
        }
    });
    out
}

/// One Patankar-weighted implicit stage: `x = y0 + dt * (sum of the weighted flows) + dt * c q`,
/// where each flow `(i, j, w)` contributes `w x_j / sigma_j` (donor-weighted) to row `i` and its
/// negative to row `j`. A flow whose donor weight is zero carries no amount (it vanishes with its
/// donor) and is dropped.
#[allow(clippy::too_many_arguments)]
fn patankar_stage(
    n: usize,
    y0: &[f64],
    weighted: &[(usize, usize, f64)],
    sigma: &[f64],
    q: &[f64],
    c: f64,
    dt: f64,
    work: &mut Work,
) -> Option<Vec<f64>> {
    let mut a = vec![vec![0.0; n]; n];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for &(i, j, w) in weighted {
        if sigma[j] <= 0.0 {
            continue;
        }
        let coefficient = dt * w / sigma[j];
        a[j][j] += coefficient;
        a[i][j] -= coefficient;
    }
    let b: Vec<f64> = (0..n).map(|i| y0[i] + dt * c * q[i]).collect();
    work.linear_solves += 1;
    solve(a, b)
}

/// Modified Patankar-Euler: one first-order step.
pub fn mpe(pds: &Pds, y: &[f64], q: &[f64], dt: f64, work: &mut Work) -> Option<Vec<f64>> {
    let flows = flows_at(pds, y, work);
    patankar_stage(y.len(), y, &flows, y, q, 1.0, dt, work)
}

/// MPRK22 (`alpha = 1`): `(second order, embedded MPE)`.
pub fn mprk22(
    pds: &Pds,
    y: &[f64],
    q: &[f64],
    dt: f64,
    work: &mut Work,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let first = flows_at(pds, y, work);
    let stage = patankar_stage(n, y, &first, y, q, 1.0, dt, work)?;
    let second = flows_at(pds, &stage, work);
    let mut averaged: Vec<(usize, usize, f64)> =
        first.iter().map(|&(i, j, p)| (i, j, 0.5 * p)).collect();
    averaged.extend(second.iter().map(|&(i, j, p)| (i, j, 0.5 * p)));
    let next = patankar_stage(n, y, &averaged, &stage, q, 1.0, dt, work)?;
    Some((next, stage))
}

/// `theta[m][r] = integral over [0, m/M] of the r-th Lagrange basis polynomial on the equispaced
/// nodes `0, 1/M, ..., 1`: the subtimestep quadrature weights of MPDeC.
pub fn mpdec_weights(m_intervals: usize) -> Vec<Vec<f64>> {
    let nodes: Vec<f64> = (0..=m_intervals)
        .map(|k| k as f64 / m_intervals as f64)
        .collect();
    let mut theta = vec![vec![0.0; m_intervals + 1]; m_intervals + 1];
    for r in 0..=m_intervals {
        // Coefficients of l_r(t) = prod_{k != r} (t - t_k) / (t_r - t_k), lowest degree first.
        let mut coefficients = vec![1.0];
        let mut denominator = 1.0;
        for (k, &node) in nodes.iter().enumerate() {
            if k == r {
                continue;
            }
            let mut next = vec![0.0; coefficients.len() + 1];
            for (d, &c) in coefficients.iter().enumerate() {
                next[d + 1] += c;
                next[d] -= node * c;
            }
            coefficients = next;
            denominator *= nodes[r] - node;
        }
        for (m, &upper) in nodes.iter().enumerate() {
            theta[m][r] = coefficients
                .iter()
                .enumerate()
                .map(|(d, &c)| c * upper.powi(d as i32 + 1) / (d as f64 + 1.0))
                .sum::<f64>()
                / denominator;
        }
    }
    theta
}

/// MPDeC with `corrections` corrections on `corrections - 1` subintervals:
/// `(order corrections, embedded correction corrections - 1)` at the step's end.
///
/// Correction `k` at subtimestep `m` solves
/// `x_i = y0_i + dt sum_r theta[m][r] (sum_j p_ij(y_r) x_g / s_g - sum_j p_ji(y_r) x_g / s_g)`
/// with `y_r` and `s` correction `k - 1`'s values (at subtimestep `r`, and at `m`), and `g` the
/// flow's donor where `theta >= 0`, its receiver where `theta < 0` (Offner et al. eq. 21).
/// Where a flow's receiver is still empty (the first correction from a zero state), its
/// negative-weight terms are added into its nonnegative ones before weighting by the donor; in
/// the first correction every subtimestep holds the start state, so the sum is
/// `(m/M) p >= 0` and the fold is exact. A fold that leaves a negative sum is not taken: the term
/// is dropped and counted (`Work::folded_terms`).
pub fn mpdec(
    pds: &Pds,
    y: &[f64],
    q: &[f64],
    dt: f64,
    corrections: usize,
    theta: &[Vec<f64>],
    work: &mut Work,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let m_intervals = corrections - 1;
    let mut previous: Vec<Vec<f64>> = vec![y.to_vec(); m_intervals + 1];
    let mut embedded = y.to_vec();
    for k in 1..=corrections {
        let flows: Vec<Vec<(usize, usize, f64)>> = previous
            .iter()
            .map(|state| flows_at(pds, state, work))
            .collect();
        let mut current = previous.clone();
        for m in 1..=m_intervals {
            current[m] = mpdec_stage(n, y, q, dt, &theta[m], &flows, &previous[m], work)?;
        }
        if k == corrections - 1 {
            embedded = current[m_intervals].clone();
        }
        previous = current;
    }
    Some((previous[m_intervals].clone(), embedded))
}

#[allow(clippy::too_many_arguments)]
fn mpdec_stage(
    n: usize,
    y0: &[f64],
    q: &[f64],
    dt: f64,
    theta: &[f64],
    flows: &[Vec<(usize, usize, f64)>],
    sigma: &[f64],
    work: &mut Work,
) -> Option<Vec<f64>> {
    // Sum each flow's weighted rates by which unknown carries them: the donor (theta >= 0) or the
    // receiver (theta < 0).
    use std::collections::BTreeMap;
    let mut by_donor: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut by_receiver: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for (r, at_r) in flows.iter().enumerate() {
        for &(i, j, p) in at_r {
            if theta[r] >= 0.0 {
                *by_donor.entry((i, j)).or_insert(0.0) += theta[r] * p;
            } else {
                *by_receiver.entry((i, j)).or_insert(0.0) += theta[r] * p;
            }
        }
    }
    let mut a = vec![vec![0.0; n]; n];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for (&(i, j), &w) in &by_receiver {
        if sigma[i] > 0.0 {
            // `w < 0`: row i gets `-dt w x_i / s_i` on its diagonal (positive), row j `dt w x_i / s_i`.
            let coefficient = dt * w / sigma[i];
            a[i][i] -= coefficient;
            a[j][i] += coefficient;
        } else {
            let folded = by_donor.entry((i, j)).or_insert(0.0);
            *folded += w;
            if *folded < 0.0 {
                *folded = 0.0;
                work.folded_terms += 1;
            }
        }
    }
    for (&(i, j), &w) in &by_donor {
        if sigma[j] <= 0.0 || w == 0.0 {
            continue;
        }
        let coefficient = dt * w / sigma[j];
        a[j][j] += coefficient;
        a[i][j] -= coefficient;
    }
    let c: f64 = theta.iter().sum();
    let b: Vec<f64> = (0..n).map(|i| y0[i] + dt * c * q[i]).collect();
    work.linear_solves += 1;
    solve(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two algebraic claims, at step sizes from far inside to far beyond any stability or
    /// accuracy limit: every amount stays nonnegative and the flows' total is kept to rounding,
    /// the rounding of a solve whose stage-matrix entries grow as `dt` times the fastest rate per
    /// unit amount (about 2000 per hour in both systems).
    #[test]
    fn patankar_steps_are_positive_and_conservative_at_every_step_size() {
        let systems = [
            (
                Pds::Linear2 {
                    k10: 0.05,
                    k12: 1000.0,
                    k21: 1000.0,
                },
                vec![100.0, 0.0, 0.0],
            ),
            (
                Pds::Tmdd {
                    kel: 0.1,
                    kon: 100.0,
                    koff: 0.2,
                    kint: 0.1,
                    ksyn: 0.0,
                    kdeg: 0.2,
                },
                vec![20.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
        ];
        let theta3 = mpdec_weights(2);
        let theta4 = mpdec_weights(3);
        for (pds, y) in &systems {
            let q = vec![0.0; y.len()];
            let total: f64 = y.iter().sum();
            for dt in [1e-4, 1e-2, 1.0, 1e2, 1e4] {
                let mut work = Work::default();
                let steps = [
                    mprk22(pds, y, &q, dt, &mut work).unwrap(),
                    mpdec(pds, y, &q, dt, 3, &theta3, &mut work).unwrap(),
                    mpdec(pds, y, &q, dt, 4, &theta4, &mut work).unwrap(),
                ];
                for (high, low) in steps {
                    for state in [high, low] {
                        assert!(
                            state.iter().all(|&v| v >= 0.0),
                            "{pds:?} dt={dt}: {state:?}"
                        );
                        let sum: f64 = state.iter().sum();
                        let rounding = 1e-14 * (1.0 + 2000.0 * dt) * total;
                        assert!((sum - total).abs() <= rounding, "{pds:?} dt={dt}: {sum}");
                    }
                }
            }
        }
    }

    #[test]
    fn mpdec_weights_integrate_polynomials_of_degree_m_exactly() {
        for m_intervals in 1..=4 {
            let theta = mpdec_weights(m_intervals);
            for (m, row) in theta.iter().enumerate() {
                let upper = m as f64 / m_intervals as f64;
                for degree in 0..=m_intervals {
                    let quadrature: f64 = row
                        .iter()
                        .enumerate()
                        .map(|(r, w)| w * (r as f64 / m_intervals as f64).powi(degree as i32))
                        .sum();
                    let exact = upper.powi(degree as i32 + 1) / (degree as f64 + 1.0);
                    assert!(
                        (quadrature - exact).abs() < 1e-13,
                        "{m_intervals} {m} {degree}"
                    );
                }
            }
        }
    }
}
