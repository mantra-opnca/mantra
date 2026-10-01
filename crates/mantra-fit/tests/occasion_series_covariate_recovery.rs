//! Issue #245: parameter recovery through the occasion-aware Laplace fit when a covariate changes
//! inside an occasion, with two controls on the very same data (`support/
//! occasion_series_covariate_recovery.rs`, shared with the evidence example).
//!
//! The exact-weight fit must recover `theta` and `CL`. The baseline-frozen control (the weight a
//! time-invariant covariate would carry) and the occasion-entry control (reseeding at occasion
//! boundaries only, the behaviour this issue replaces) are fitted to the same observations and must
//! fit worse (an inflated residual SD and a far larger objective): they are what a fit that does not
//! execute the breakpoints reports.

#[path = "support/occasion_series_covariate_recovery.rs"]
mod fixture;

use fixture::{fit, fit_from, FitSummary, Weights, CL, OMEGA_VAR, PI_VAR, SIGMA, THETA};

fn headline(what: &str, f: &FitSummary) {
    println!(
        "{what}: converged {} after {} iterations, objective {:.3}; CL {:.3} (true {CL}); \
         theta {:.3} (true {THETA}); SIGMA {:.3} (true {SIGMA}); Omega {:.3} (true {OMEGA_VAR}); \
         occasion variance {:.3} (true {PI_VAR})",
        f.converged,
        f.iterations,
        f.objective,
        f.cl,
        f.theta,
        f.sigma,
        f.omega,
        f.occasion_variance
    );
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn a_covariate_changing_inside_occasions_is_recovered_and_its_controls_are_not() {
    let exact = fit(Weights::Exact);
    headline("exact weights", &exact);
    assert!(exact.converged);
    assert!(
        (exact.theta - THETA).abs() < 0.15,
        "theta {} vs true {THETA}",
        exact.theta
    );
    assert!((exact.cl - CL).abs() / CL < 0.12, "CL {} vs {CL}", exact.cl);
    assert!(
        (exact.sigma - SIGMA).abs() / SIGMA < 0.25,
        "SIGMA {} vs {SIGMA}",
        exact.sigma
    );

    let frozen = fit(Weights::BaselineFrozen);
    headline("baseline-frozen control", &frozen);
    let entry = fit(Weights::AtOccasionEntry);
    headline("occasion-entry control", &entry);
    for (what, control) in [("baseline-frozen", &frozen), ("occasion-entry", &entry)] {
        // The within-occasion weight swing a control never sees has nowhere to go but the residual:
        // its SD roughly doubles and its objective is worse by hundreds of units. Its `theta` is
        // *not* reliably worse here (the between-subject baselines also inform it), so none is
        // claimed.
        assert!(
            control.sigma > 1.5 * exact.sigma,
            "{what}: residual SD {} should be inflated against {}",
            control.sigma,
            exact.sigma
        );
        assert!(
            control.objective > exact.objective + 100.0,
            "{what}: objective {} should be far worse than the exact fit's {}",
            control.objective,
            exact.objective
        );
    }
}

/// Issue #246: the fit used to stop at start-dependent objectives (203 against 194, CL 5.07 against
/// 4.26) and report `converged`, because a plateau rule fired at a gradient norm of ~0.1 against a
/// 1e-3 tolerance, and the quadratic model omitted the log-determinant's curvature. From starts
/// well off on `CL` and `theta` the fit must now converge, with the gradient test, to one optimum.
#[test]
#[ignore = "heavy: run with just check-heavy"]
fn the_occasion_fit_reaches_the_same_optimum_from_different_starts() {
    let starts = [(5.2, 0.3), (5.2, 0.75), (4.0, 0.3), (2.8, 0.5)];
    let fits: Vec<FitSummary> = starts
        .iter()
        .map(|&(cl, theta)| fit_from(Weights::Exact, cl, theta))
        .collect();
    for (start, f) in starts.iter().zip(&fits) {
        headline(&format!("start {start:?}"), f);
        assert!(f.converged, "start {start:?} did not converge");
        assert!(
            (f.objective - fits[0].objective).abs() < 0.05,
            "start {start:?}: objective {} vs {}",
            f.objective,
            fits[0].objective
        );
        assert!(
            (f.cl - fits[0].cl).abs() < 0.05,
            "start {start:?}: CL {}",
            f.cl
        );
        assert!((f.omega - fits[0].omega).abs() < 0.005);
    }
}
