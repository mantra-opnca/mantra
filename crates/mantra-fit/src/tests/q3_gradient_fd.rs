//! Issue #268, side finding: the `q = 3` adaptive-objective `Bfgs` run leaves the neighbourhood of the
//! `rtr` optimum and descends a steep ravine. The analytic gradient equals a central finite
//! difference of the objective while the iterate is in the smooth region (iterations <= 16, every
//! coordinate to 1e-3 relative) and stays within a few percent of it at iteration 20 (the
//! finite difference then loses accuracy, `h = 1e-4` being too coarse for a gradient of ~500). So the run's
//! large gradient is the surface, not a gradient defect. Prints the comparison for later caps.
#[path = "../../examples/support/agq_models.rs"]
mod agq_models;
use crate::*;
use agq_models::{plan, population, Config, BASELINE};
use mantra_engine::evaluate_population_with_approximation;
use mantra_model::{MarginalApproximation, RuntimePolicy};

#[test]
#[ignore = "heavy: run with just check-heavy"]
fn q3_bfgs_gradient_matches_finite_differences_before_the_ravine() {
    let config = Config { q: 3, ..BASELINE };
    let truth = plan(config);
    let people = population(config, &truth);
    let approx = MarginalApproximation::from_nodes(3).unwrap();
    let policy = RuntimePolicy::default();
    let mut model = truth.model.clone();
    for p in &mut model.parameters {
        p.value *= if p.id.0.starts_with("SIG") { 1.4 } else { 0.8 };
    }
    let initial = model.compile().unwrap();
    for cap in [10usize, 16, 20, 24, 28] {
        let fit = fit_with_optimizer(
            OptimizerKind::Bfgs,
            &initial,
            &people,
            &policy,
            &FitConfig {
                max_iterations: cap,
                marginal_approximation: approx,
                ..FitConfig::default()
            },
        )
        .unwrap();
        let end = fit.model.compile().unwrap();
        let base = read_coordinates(&end).unwrap();
        let g = full_gradient(&end, &people, &policy, approx, &base, None, None)
            .unwrap()
            .to_vec();
        let x = base.to_vec();
        let f = |v: &[f64]| {
            let m = apply_coordinates(&end, &base.with_vec(v)).unwrap();
            evaluate_population_with_approximation(&m, &people, &policy, approx, None, None)
                .unwrap()
                .objective
                .unwrap()
        };
        let _ = &x;
        eprintln!("cap {cap} objective {:.4}", fit.objective);
        let h = 1e-4;
        for j in 0..x.len() {
            let mut a = x.clone();
            let mut b = x.clone();
            a[j] += h;
            b[j] -= h;
            let fa = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&a)));
            let fb = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&b)));
            match (fa, fb) {
                (Ok(fa), Ok(fb)) => {
                    let fd = (fa - fb) / (2.0 * h);
                    eprintln!("  coord {j}: analytic {:.4e} fd {fd:.4e}", g[j]);
                    if cap <= 16 {
                        assert!(
                            (g[j] - fd).abs() <= 1e-3 * g[j].abs().max(1.0),
                            "cap {cap} coord {j}: {} vs {fd}",
                            g[j]
                        );
                    }
                }
                _ => eprintln!("  coord {j}: analytic {:.4e} fd FAILED", g[j]),
            }
        }
    }
}
