//! The gradient a fitter reads alone (issue #425): where no closure curvature is read at the
//! same point, the `LaplaceContinuous` closure is taken without the log-determinant curvature
//! (the third-order jet in place of the fourth-order one). That is a change of cost only: the
//! gradient is the exact closure's bit for bit. A numerically integrated plan on the default
//! higher-order method (`bdf`), whose error-controlled steps depend on the jet's width, keeps the
//! exact closure; on `rodas4_jet`, which steps on the primal alone, it takes the narrower one
//! too (issue #435).

use crate::*;
use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    MarginalApproximation, RuntimePolicy,
};

/// Every `fixtures/` model with an events file of the same stem, compiled, with its events.
fn fixture_pairs() -> Vec<(String, ExecutableModelPlan, SegmentedPopulation)> {
    let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter_map(|name| name.strip_suffix(".model.json").map(str::to_owned))
        .collect();
    names.sort();
    names
        .into_iter()
        .filter_map(|stem| {
            let events = std::fs::read(format!("{root}/{stem}.events.json")).ok()?;
            let plan =
                load_model_package(&std::fs::read(format!("{root}/{stem}.model.json")).ok()?)
                    .ok()?
                    .package
                    .compile()
                    .ok()?;
            let population =
                compile_event_document(&load_event_document(&events).ok()?.document).ok()?;
            Some((stem, plan, population))
        })
        .collect()
}

#[test]
fn gradient_alone_is_the_closure_gradient_to_the_bit() {
    let pairs = fixture_pairs();
    sweep(&pairs, &RuntimePolicy::default(), false);
    let mut primal_steps = RuntimePolicy::default();
    primal_steps.generic_ode_solver.higher_order = GenericOdeSolverMethod::Rodas4Jet;
    sweep(&pairs, &primal_steps, true);
    // Every `generic_ode` plan on the integrator, the affine ones too.
    primal_steps.generic_ode_solver.backend = GenericOdeBackendChoice::Integrator;
    sweep(&pairs, &primal_steps, true);
}

/// Every pair's gradient read alone against the exact closure's under `policy`, where an
/// integrated plan takes the narrower closure exactly when `integrated_narrows`.
fn sweep(
    pairs: &[(String, ExecutableModelPlan, SegmentedPopulation)],
    policy: &RuntimePolicy,
    integrated_narrows: bool,
) {
    let policy = policy.clone();
    let laplace = MarginalApproximation::LaplaceContinuous;
    let (mut narrowed, mut integrated, mut both_refused) = (0, 0, 0);
    for (stem, plan, population) in pairs {
        let Ok(base) = read_coordinates(plan) else {
            continue;
        };
        clear_closure_cache();
        let alone = crate::derivatives::full_gradient_for(
            plan,
            population,
            &policy,
            laplace,
            &base,
            None,
            None,
            crate::derivatives::GradientUse::Alone,
        );
        // The narrower closure's Hessian is not the exact one: it never enters the cache.
        let cached_after_alone =
            crate::derivatives::cached_closure(&base.to_vec(), laplace.resolve()).is_some();
        clear_closure_cache();
        let exact = full_gradient(plan, population, &policy, laplace, &base, None, None);
        match (alone, exact) {
            (Ok(alone), Ok(exact)) => {
                let alone = alone.to_vec();
                let exact = exact.to_vec();
                assert_eq!(alone.len(), exact.len(), "{stem}");
                for (index, (a, b)) in alone.iter().zip(&exact).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{stem}[{index}]: the gradient read alone is {a:e}, the closure's {b:e}"
                    );
                }
                let mixture = plan.population_mixture.is_some();
                if plan.is_numerically_integrated(policy.generic_ode_solver.backend) {
                    integrated += 1;
                    if integrated_narrows {
                        assert!(
                            !cached_after_alone || mixture,
                            "{stem}: an integrated plan stepping on the primal takes the narrower closure"
                        );
                    } else {
                        assert!(
                            cached_after_alone || mixture,
                            "{stem}: a numerically integrated plan takes the exact closure"
                        );
                    }
                } else if !mixture {
                    narrowed += 1;
                    assert!(
                        !cached_after_alone,
                        "{stem}: the narrower closure was written into the closure cache"
                    );
                }
            }
            (Err(alone), Err(exact)) => {
                both_refused += 1;
                assert_eq!(alone.to_string(), exact.to_string(), "{stem}");
            }
            (alone, exact) => panic!(
                "{stem}: the gradient read alone is {:?}, the closure's {:?}",
                alone.map(|g| g.to_vec()),
                exact.map(|g| g.to_vec())
            ),
        }
    }
    // A sweep in which nothing took the narrower closure, or no integrated plan was compared,
    // would prove nothing about either branch.
    assert!(
        narrowed >= 15,
        "only {narrowed} plans took the narrower closure"
    );
    assert!(
        integrated >= 1,
        "no numerically integrated plan was compared"
    );
    eprintln!(
        "integrated plans narrowed: {integrated_narrows}; narrowed {narrowed}, integrated \
{integrated}, both refused {both_refused}"
    );
}
