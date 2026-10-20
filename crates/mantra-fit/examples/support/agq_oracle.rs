//! The true-integral oracle the AGQ evidence shares (issue #252): the exact marginal of each subject
//! by *unwindowed* composite Simpson over the full prior domain, an algorithm unrelated to
//! Gauss-Hermite. Shared by `agq_evidence` (value ladder) and `agq_grid_factor_benchmark` (the two
//! grid orientations), so the two cannot disagree about what "the true integral" is.
#![allow(dead_code)]

use mantra_data::SegmentedPopulation;
use mantra_engine::{observation_nll, simulate_subject};
use mantra_model::{ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;

/// `-ln E_z[exp(-g(z))]` for `z ~ N(0, I)` by *unwindowed* composite Simpson over `[-9, 9]^q`,
/// shifted by the smallest value on a coarse scan for stability. The windowed oracles in
/// `mantra_reference::marginal_likelihood` size their window from the curvature at the mode; they
/// missed the plateau tail of a weakly identified posterior (the data likelihood saturates as the
/// elimination rate goes to zero) until issue #265 added their tail check, and they remain a
/// mode-centred audit. This evidence targets exactly that regime, so it keeps the independent
/// full-prior-domain integral (no window, no mode location) and checks it by doubling the panels;
/// the fixed windowed 1D oracle agrees with it to ~1e-14 on the one-effect fixture.
pub fn full_domain_neg_log_marginal(
    dimension: usize,
    g: &dyn Fn(&[f64]) -> f64,
    intervals: usize,
) -> f64 {
    use mantra_reference::variability::reference_simpson_normal_expectation_on_interval;
    let (lo, hi) = (-9.0_f64, 9.0_f64);
    let scan = 41usize;
    let mut minimum = f64::INFINITY;
    let mut index = vec![0usize; dimension];
    loop {
        let z: Vec<f64> = index
            .iter()
            .map(|&i| lo + (hi - lo) * i as f64 / (scan - 1) as f64)
            .collect();
        minimum = minimum.min(g(&z));
        let mut axis = dimension;
        loop {
            if axis == 0 {
                let integral = match dimension {
                    1 => reference_simpson_normal_expectation_on_interval(
                        |z| math::exp(-(g(&[z]) - minimum)),
                        lo,
                        hi,
                        intervals,
                    ),
                    2 => reference_simpson_normal_expectation_on_interval(
                        |a| {
                            reference_simpson_normal_expectation_on_interval(
                                |b| math::exp(-(g(&[a, b]) - minimum)),
                                lo,
                                hi,
                                intervals,
                            )
                        },
                        lo,
                        hi,
                        intervals,
                    ),
                    other => panic!("no Simpson oracle for q = {other}"),
                };
                return minimum - math::ln(integral);
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < scan {
                break;
            }
            index[axis] = 0;
        }
    }
}

/// The true `-ln` marginal of every subject at one of two panel counts (the finer is the oracle
/// value; the pair gives its self-convergence). `g(z)` is the data-only negative log density at
/// `eta = L z` with `L L^T = Omega`; the prior is the standard-normal weight.
pub fn oracle_marginals(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    fine: bool,
) -> Vec<(String, f64)> {
    let intervals = match (plan.eta_dimension(), fine) {
        (1, false) => 4000,
        (1, true) => 8000,
        (_, false) => 240,
        (_, true) => 480,
    };
    let omega = plan.omega.clone();
    let q = plan.eta_dimension();
    let mut lower = vec![vec![0.0; q]; q];
    for i in 0..q {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            lower[i][j] = if i == j {
                (omega[i][i] - sum).sqrt()
            } else {
                (omega[i][j] - sum) / lower[j][j]
            };
        }
    }
    people
        .subjects
        .iter()
        .map(|subject| {
            let data_nll = |eta: &[f64]| -> f64 {
                simulate_subject(plan, subject, eta, GenericOdeSolverPolicy::default())
                    .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
                    .unwrap_or(f64::INFINITY)
            };
            let g = |z: &[f64]| -> f64 {
                let eta: Vec<f64> = (0..q)
                    .map(|a| (0..=a).map(|b| lower[a][b] * z[b]).sum())
                    .collect();
                data_nll(&eta)
            };
            (
                subject.subject.0.clone(),
                full_domain_neg_log_marginal(q, &g, intervals),
            )
        })
        .collect()
}
