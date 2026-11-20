//! Issue #304 (NPAG): the fixed-grid weights by the primal-dual interior point, held to the
//! multiplicative-EM oracle (`mantra-reference`'s `nonparametric.rs`, an independent algorithm) on
//! the objective and every subject's density, never on the weights (not unique where columns are
//! dependent). The certificate is non-positive on the grid; a row's scale moves the objective by
//! itself and the weights only by rounding; the budget stop is named; and the solution is the same bits
//! at 1, 2 and 8 threads.

use mantra_fit::nonparametric::interior_point::{
    directional_derivative_at, scale_rows, solve_fixed_grid, FixedGridSolution,
    InteriorPointSettings, InteriorPointStop,
};
use mantra_reference::nonparametric::multiplicative_em;
use mantra_types::{math, ReductionOrder};

/// A deterministic uniform stream.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// `ln Psi` for `n` subjects with one-dimensional Gaussian likelihoods centred on two clusters,
/// at `k` grid points over [-3, 3]: the mixing law the oracle and the solver must agree on.
fn clustered(n: usize, k: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Lcg(seed);
    let grid: Vec<f64> = (0..k)
        .map(|j| -3.0 + 6.0 * j as f64 / (k - 1) as f64)
        .collect();
    (0..n)
        .map(|i| {
            let centre = if i % 3 == 0 { -1.2 } else { 0.9 } + 0.4 * (rng.next() - 0.5);
            let sd = 0.3 + 0.2 * rng.next();
            grid.iter()
                .map(|x| -0.5 * ((x - centre) / sd).powi(2) - math::ln(sd))
                .collect()
        })
        .collect()
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("s{i}")).collect()
}

fn solve(log_psi: &[Vec<f64>]) -> FixedGridSolution {
    let (maxima, psi) = scale_rows(log_psi, &names(log_psi.len())).unwrap();
    solve_fixed_grid(
        &psi,
        &maxima,
        &InteriorPointSettings::default(),
        ReductionOrder::OrderedLeftFold,
    )
    .unwrap()
}

#[test]
fn the_interior_point_agrees_with_multiplicative_em_and_certifies_the_grid() {
    let log_psi = clustered(40, 61, 304);
    let fit = solve(&log_psi);
    assert_eq!(fit.stop, InteriorPointStop::Converged);
    assert!(fit.complementarity_residual <= 1e-8 && fit.duality_gap <= 1e-8 && fit.mu <= 1e-8);
    assert!((fit.lambda_sum - 40.0).abs() < 1e-6, "{}", fit.lambda_sum);
    assert!((fit.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    // On the grid at the optimum, D_k <= 0, to the solver's tolerance.
    assert!(
        fit.largest_directional_derivative < 1e-6,
        "{}",
        fit.largest_directional_derivative
    );
    let oracle = multiplicative_em(&log_psi, 1e-7, 2_000_000);
    assert!(oracle.directional_derivatives.iter().all(|d| *d <= 1e-7));
    // EM approaches the maximum from below; the bound on the shortfall is its largest D.
    assert!(oracle.log_likelihood <= fit.log_likelihood + 1e-9);
    assert!(
        fit.log_likelihood - oracle.log_likelihood < 1e-6,
        "{} vs {}",
        fit.log_likelihood,
        oracle.log_likelihood
    );
    for (a, b) in fit
        .subject_log_densities
        .iter()
        .zip(&oracle.subject_log_densities)
    {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
    // The off-grid probe at a grid column is that column's D.
    let column: Vec<f64> = log_psi.iter().map(|row| row[17]).collect();
    let probe = directional_derivative_at(
        &column,
        &fit.subject_log_densities,
        ReductionOrder::OrderedLeftFold,
    );
    assert!((probe - fit.directional_derivatives[17]).abs() < 1e-9);
}

#[test]
fn dependent_columns_give_the_same_objective_whatever_the_weights() {
    let mut log_psi = clustered(20, 21, 7);
    for row in &mut log_psi {
        let copy = row[10];
        row.push(copy);
    }
    let fit = solve(&log_psi);
    let oracle = multiplicative_em(&log_psi, 1e-7, 2_000_000);
    assert!((fit.log_likelihood - oracle.log_likelihood).abs() < 1e-6);
    // The duplicate shares its twin's mass in some proportion; only the sum is determined.
    let without = solve(
        &log_psi
            .iter()
            .map(|row| row[..21].to_vec())
            .collect::<Vec<_>>(),
    );
    assert!((fit.weights[10] + fit.weights[21] - without.weights[10]).abs() < 1e-5);
}

#[test]
fn two_separated_subjects_take_half_the_weight_each() {
    let fit = solve(&[vec![0.0, -60.0], vec![-60.0, 0.0]]);
    assert!((fit.weights[0] - 0.5).abs() < 1e-8, "{:?}", fit.weights);
    assert!((fit.log_likelihood - 2.0 * math::ln(0.5)).abs() < 1e-8);
}

#[test]
fn a_rows_scale_moves_the_objective_by_itself_and_the_weights_only_by_rounding() {
    let log_psi = clustered(15, 31, 11);
    let fit = solve(&log_psi);
    let mut shifted = log_psi.clone();
    for v in &mut shifted[3] {
        *v += 250.0;
    }
    let moved = solve(&shifted);
    assert!((moved.log_likelihood - fit.log_likelihood - 250.0).abs() < 1e-9);
    // Equal up to the rounding of `ln Psi - max` after the shift.
    for (a, b) in moved.weights.iter().zip(&fit.weights) {
        assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
    }
}

#[test]
fn the_budget_stop_is_named_and_a_subject_with_no_likelihood_is_refused() {
    let log_psi = clustered(15, 31, 13);
    let (maxima, psi) = scale_rows(&log_psi, &names(15)).unwrap();
    let short = solve_fixed_grid(
        &psi,
        &maxima,
        &InteriorPointSettings {
            max_iterations: 2,
            ..Default::default()
        },
        ReductionOrder::OrderedLeftFold,
    )
    .unwrap();
    assert_eq!(short.stop, InteriorPointStop::IterationBudget);
    assert_eq!(short.iterations, 2);
    let mut dead = log_psi;
    dead[4] = vec![f64::NEG_INFINITY; 31];
    let error = scale_rows(&dead, &names(15)).unwrap_err().to_string();
    assert!(error.contains("subject s4"), "{error}");
}

#[test]
fn the_solution_is_the_same_bits_at_every_thread_count() {
    let log_psi = clustered(30, 41, 17);
    let at = |threads: usize| {
        mantra_exec::scope(Some(threads), || {
            serde_json::to_string(&solve(&log_psi)).unwrap()
        })
        .unwrap()
    };
    let one = at(1);
    assert_eq!(one, at(2));
    assert_eq!(one, at(8));
}
