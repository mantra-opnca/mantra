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

use fixture::{fit, FitSummary, Weights, CL, OMEGA_VAR, PI_VAR, SIGMA, THETA};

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
