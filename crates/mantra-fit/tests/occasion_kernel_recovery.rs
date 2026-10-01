//! Issue #100: parameter recovery through the occasion-aware Laplace fit and through lumped group
//! etas on the kernels that gained occasion derivative orders (Michaelis-Menten, zero-order
//! elimination, `mammillary_linear` and `matrix_exponential`), with a naive control on the very same
//! data. The data come from a model-independent RK4 integrator and a plain RNG
//! (`support/occasion_kernel_recovery.rs`, shared with
//! `examples/occasion_kernel_recovery_evidence.rs`, so the committed numbers and these tests run
//! identical code).

#[path = "support/occasion_kernel_recovery.rs"]
mod fixture;

use fixture::{
    fit_lumped, fit_naive, fit_occasion, FitSummary, Kernel, OMEGA_VAR, PI_VAR, SUBJECTS,
};

fn relative(fitted: f64, truth: f64) -> f64 {
    (fitted - truth).abs() / truth
}

fn headline(kernel: Kernel, what: &str, fit: &FitSummary) {
    println!(
        "{} {what}: converged {} after {} iterations, objective {:.3}; {:?}; SIGMA {:.3} (true {}); \
         Omega {:.3} (true {OMEGA_VAR}); occasion variance {:?} (true {PI_VAR})",
        kernel.label(),
        fit.converged,
        fit.iterations,
        fit.objective,
        fit.parameters,
        fit.sigma,
        kernel.sigma(),
        fit.omega,
        fit.occasion_variance
    );
}

fn assert_recovered(kernel: Kernel, what: &str, fit: &FitSummary) {
    let truth = kernel.truth();
    assert!(fit.converged, "{} {what}: did not converge", kernel.label());
    assert!(
        relative(fit.parameters[0].1, truth[0].1) < 0.15,
        "{} {what}: {} fitted {} vs true {}",
        kernel.label(),
        truth[0].0,
        fit.parameters[0].1,
        truth[0].1
    );
    assert!(
        relative(fit.sigma, kernel.sigma()) < 0.25,
        "{} {what}: residual SD {} vs true {}",
        kernel.label(),
        fit.sigma,
        kernel.sigma()
    );
    let pi = fit.occasion_variance.expect("an occasion fit reports one");
    assert!(
        pi > 0.4 * PI_VAR && pi < 2.2 * PI_VAR,
        "{} {what}: occasion variance {pi} vs true {PI_VAR}",
        kernel.label()
    );
}

fn recover(kernel: Kernel) {
    let occasion = fit_occasion(kernel, SUBJECTS);
    headline(kernel, "occasion fit", &occasion);
    assert_recovered(kernel, "occasion fit", &occasion);
    // Naive control: the between-occasion variability has nowhere to go but the residual.
    let naive = fit_naive(kernel, SUBJECTS);
    headline(kernel, "naive control", &naive);
    assert!(
        naive.sigma > 1.5 * occasion.sigma,
        "{}: the naive control's residual SD {} should be inflated against {}",
        kernel.label(),
        naive.sigma,
        occasion.sigma
    );
}

fn recover_lumped(kernel: Kernel) {
    let lumped = fit_lumped(kernel, SUBJECTS);
    headline(kernel, "lumped fit", &lumped);
    assert_recovered(kernel, "lumped fit", &lumped);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn michaelis_menten_recovers_under_occasion_variability() {
    recover(Kernel::MichaelisMenten);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn zero_order_elimination_recovers_under_occasion_variability() {
    recover(Kernel::ZeroOrder);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn mammillary_recovers_under_occasion_variability() {
    recover(Kernel::Mammillary);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn matrix_exponential_recovers_under_occasion_variability() {
    recover(Kernel::MatrixExponential);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn transit_recovers_under_occasion_variability() {
    recover(Kernel::Transit);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn transit_recovers_under_lumped_occasion_etas() {
    recover_lumped(Kernel::Transit);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn michaelis_menten_recovers_under_lumped_occasion_etas() {
    recover_lumped(Kernel::MichaelisMenten);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn zero_order_elimination_recovers_under_lumped_occasion_etas() {
    recover_lumped(Kernel::ZeroOrder);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn mammillary_recovers_under_lumped_occasion_etas() {
    recover_lumped(Kernel::Mammillary);
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn matrix_exponential_recovers_under_lumped_occasion_etas() {
    recover_lumped(Kernel::MatrixExponential);
}
