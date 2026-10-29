//! Issue #185: an occasion-level fit on the `generic_ode` integrator. The Michaelis-Menten model
//! of `support/occasion_kernel_recovery.rs` written as a `generic_ode`
//! (`generic_ode_michaelis_menten`), forced onto the integrator, is fitted by `mantra fit`'s
//! occasion fitter on the same RK4-generated data as the analytical Michaelis-Menten kernel. The
//! analytical fit is the oracle: the two are the same model and must reach the same optimum, to
//! the solver's tolerance. The integrator fit must also recover the truth.

#[path = "support/occasion_kernel_recovery.rs"]
mod fixture;

use fixture::{
    fit_any_occasion, generic_ode_michaelis_menten, plan, policy, population, start_of, FitSummary,
    Kernel, PI_VAR, SEED, SUBJECTS,
};
use mantra_fit::FitConfig;
use mantra_model::GenericOdeBackendChoice;

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

fn every_estimate(fit: &FitSummary) -> Vec<(String, f64)> {
    let mut estimates = fit.parameters.clone();
    estimates.push(("SIGMA".into(), fit.sigma));
    estimates.push(("Omega".into(), fit.omega));
    estimates.push(("Pi".into(), fit.occasion_variance.unwrap()));
    estimates
}

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn an_occasion_fit_on_the_generic_ode_integrator_reaches_the_analytical_kernels_optimum() {
    let kernel = Kernel::MichaelisMenten;
    let data = population(kernel, SEED, SUBJECTS);
    let start = kernel.model(
        &start_of(kernel),
        0.2,
        2.0 * kernel.sigma(),
        fixture::Mode::Occasion,
    );
    let analytical = plan(&start);
    let integrated = plan(&generic_ode_michaelis_menten(&start));
    let mut forced = policy();
    forced.generic_ode_solver.backend = GenericOdeBackendChoice::Integrator;
    assert!(integrated.is_numerically_integrated(forced.generic_ode_solver.backend));
    assert!(!analytical.is_numerically_integrated(GenericOdeBackendChoice::Auto));
    let config = FitConfig {
        max_iterations: 400,
        ..FitConfig::default()
    };
    let started = std::time::Instant::now();
    let oracle = fit_any_occasion(&analytical, &data, &policy(), &config, kernel);
    let analytical_seconds = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let fit = fit_any_occasion(&integrated, &data, &forced, &config, kernel);
    println!(
        "analytical: converged {} in {} iterations ({analytical_seconds:.1} s), objective {}; \
         generic_ode integrator: converged {} in {} iterations ({:.1} s), objective {}",
        oracle.converged,
        oracle.iterations,
        oracle.objective,
        fit.converged,
        fit.iterations,
        started.elapsed().as_secs_f64(),
        fit.objective
    );
    assert!(oracle.converged && fit.converged);
    assert!(
        relative(fit.objective, oracle.objective) < 1e-4,
        "objective {} against the analytical {}",
        fit.objective,
        oracle.objective
    );
    for ((id, value), (_, reference)) in every_estimate(&fit).iter().zip(every_estimate(&oracle)) {
        assert!(
            relative(*value, reference) < 1e-3,
            "{id}: {value} on the integrator against {reference} on the analytical kernel"
        );
    }
    // Truth recovery, at the thresholds the analytical kernels' recovery test uses.
    let truth = kernel.truth();
    assert!(relative(fit.parameters[0].1, truth[0].1) < 0.15);
    assert!(relative(fit.sigma, kernel.sigma()) < 0.25);
    let pi = fit.occasion_variance.unwrap();
    assert!(pi > 0.4 * PI_VAR && pi < 2.2 * PI_VAR, "Pi {pi}");
}
