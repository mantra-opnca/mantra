//! Issue #68: parameter recovery through the default `Rtr` for a model whose expression solves a
//! linear system built from `omega` cells. The scenario is described in
//! `support/linear_algebra.rs`.

use mantra_types::math;
#[path = "support/linear_algebra.rs"]
mod scenario;
#[path = "support/omega_sigma.rs"]
mod support;

use scenario::{
    cohort, conditional_variance, five_cohort, five_explained_variance, five_slope_value,
    five_start_plan, start_plan, PATH_A, PATH_C, PATH_D, SEEDS, TRUE_CLC, TRUE_OMEGA,
};
use support::{fit, median};

/// **Primary evidence for `linear_algebra`.** The solve-based model recovers `CLC`; the marginal
/// control is off by the factor the conditional correction supplies.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_solve_over_omega_cells_recovers_the_conditional_mean_clearance_that_the_marginal_model_misses()
{
    let cohorts: Vec<_> = SEEDS.iter().map(|&s| cohort(s)).collect();
    let estimates = |conditional: bool| -> Vec<f64> {
        cohorts
            .iter()
            .map(|population| {
                let fitted = fit(&start_plan(conditional), population);
                assert!(fitted.converged, "conditional={conditional} must converge");
                assert!(fitted.gradient_norm < 1e-3, "{}", fitted.gradient_norm);
                fitted.fixed["CLC"]
            })
            .collect()
    };
    let by_solve = median(estimates(true));
    let marginal = median(estimates(false));
    // The marginal model must absorb the difference of the two corrections:
    // CLC' exp(-Omega_CC / 2) = CLC exp(-s2 / 2), so it estimates CLC * exp(beta^2 Omega_VV / 2).
    let bias = math::exp(0.5 * (TRUE_OMEGA[0][0] - conditional_variance(&TRUE_OMEGA)));
    println!(
        "CLC {TRUE_CLC}: solve {by_solve:.4} ({:+.1}%), marginal {marginal:.4} ({:+.1}%), \
expected marginal bias factor {bias:.4}",
        100.0 * (by_solve / TRUE_CLC - 1.0),
        100.0 * (marginal / TRUE_CLC - 1.0)
    );
    assert!((by_solve / TRUE_CLC - 1.0).abs() < 0.10, "{by_solve}");
    assert!(
        (marginal / TRUE_CLC - bias).abs() < 0.10,
        "the marginal control should land near {bias} x truth, got {}",
        marginal / TRUE_CLC
    );
    assert!(
        (by_solve - TRUE_CLC).abs() < (marginal - TRUE_CLC).abs(),
        "the solve model must be closer to the truth than the control"
    );
}

/// The 5x5 motivating case through the default `Rtr`: severity's independent impact needs a 4x4
/// solve over the baseline covariance. The covariance cells are held (PK data cannot identify 15 of
/// them), so this checks that a 5x5 solve inside the fitted conditional model recovers `CLC` where
/// the marginal correction misses by `exp(b' Sigma_xx b / 2)`.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_five_by_five_conditional_slope_model_recovers_clearance_that_the_marginal_correction_misses() {
    let cohorts: Vec<_> = SEEDS.iter().map(|&s| five_cohort(s)).collect();
    let estimates = |conditional: bool| -> Vec<f64> {
        cohorts
            .iter()
            .map(|population| {
                let fitted = fit(&five_start_plan(conditional), population);
                assert!(fitted.converged, "conditional={conditional} must converge");
                fitted.fixed["CLC"]
            })
            .collect()
    };
    let (solve_estimates, marginal_estimates) = (estimates(true), estimates(false));
    println!("5x5 per seed: solve {solve_estimates:.3?}, marginal {marginal_estimates:.3?}");
    let by_solve = median(solve_estimates);
    let marginal = median(marginal_estimates);
    let bias = math::exp(0.5 * five_explained_variance());
    println!(
        "5x5 CLC {TRUE_CLC}: solve {by_solve:.4} ({:+.1}%), marginal {marginal:.4} ({:+.1}%), \
expected marginal bias factor {bias:.4}",
        100.0 * (by_solve / TRUE_CLC - 1.0),
        100.0 * (marginal / TRUE_CLC - 1.0)
    );
    assert!((by_solve / TRUE_CLC - 1.0).abs() < 0.08, "{by_solve}");
    // Both models fit the same data with the same held covariance, so the control's estimate is the
    // solve model's times the factor the correction absorbs, up to optimization tolerance.
    assert!(
        (marginal / by_solve / bias - 1.0).abs() < 0.02,
        "marginal / solve = {}, predicted {bias}",
        marginal / by_solve
    );
    assert!(
        marginal / TRUE_CLC - 1.0 > 0.5 * (bias - 1.0),
        "the marginal control must be visibly biased: {marginal}"
    );
    assert!(
        bias > 1.2,
        "the scenario must make the correction matter: {bias}"
    );
}

/// The conditional slopes the model reads back through its own solves equal the path coefficients
/// the covariance was built from, a ground truth no solver produced, and the direct and indirect
/// effects of a biomarker on severity sum to the slope of a separate 3x3 solve of severity on the
/// biomarkers alone (the total effect).
#[test]
fn the_five_by_five_solves_return_the_path_coefficients_the_covariance_was_built_from() {
    for j in 0..3 {
        let progression = five_slope_value(3, 3, j);
        assert!(
            (progression - PATH_A[j]).abs() < 1e-12,
            "PROG on BM{j}: {progression}"
        );
        let direct = five_slope_value(4, 4, j);
        assert!(
            (direct - PATH_D[j]).abs() < 1e-12,
            "SEV direct on BM{j}: {direct}"
        );
        let total = five_slope_value(3, 4, j);
        assert!(
            (total - (direct + progression * five_slope_value(4, 4, 3))).abs() < 1e-12,
            "total {total} != direct + indirect"
        );
    }
    let to_progression = five_slope_value(4, 4, 3);
    assert!((to_progression - PATH_C).abs() < 1e-12, "{to_progression}");
}
