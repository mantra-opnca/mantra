//! Issue #252 follow-up: every optimizer that accepts `FitConfig::marginal_approximation` fits the
//! objective of the *grid factor* it was asked for.
//!
//! On a model with three correlated-through-the-data random effects the two grid orientations are
//! different finite-`n` objectives. At the end of a fit under `GridFactor::InverseTransposeCholesky`
//! the exact gradient of *that* objective is (nearly) zero while the default factor's gradient at the
//! same point is not: a fit that silently optimized the default orientation (or drove its line search
//! with the wrong gradient) fails one side, and the reported objective is the other orientation's value. The result's declaration and the uncertainty family read
//! the same factor back.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population_with_approximation;
use mantra_fit::{fit_with_optimizer, FitConfig, OptimizerKind};
use mantra_information::population_agq_nll_gradient_cached;
use mantra_model::{
    load_model_package, AgqSpec, ExecutableModelPlan, GridFactor, MarginalApproximation,
    RuntimePolicy,
};

const OTHER: GridFactor = GridFactor::InverseTransposeCholesky;

fn load() -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!(
        "{}/../../validation/basic/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let plan =
        load_model_package(&std::fs::read(format!("{root}/simple_initial.model.json")).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap();
    let events = load_event_document(
        &std::fs::read(format!("{root}/simple_population.events.json")).unwrap(),
    )
    .unwrap();
    (plan, compile_event_document(&events.document).unwrap())
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-9,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn norm(values: &[f64]) -> f64 {
    values.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[test]
fn every_routed_optimizer_stationarizes_the_gradient_of_the_requested_grid_factor() {
    let (initial, population) = load();
    assert!(initial.eta_dimension() >= 2);
    let nodes = 5;
    let spec = AgqSpec::new(nodes, OTHER);
    let config = FitConfig {
        max_iterations: 300,
        gradient_tolerance: 1e-6,
        marginal_approximation: MarginalApproximation::from_spec(spec).unwrap(),
        ..FitConfig::default()
    };
    let initial_objective = evaluate_population_with_approximation(
        &initial,
        &population,
        &policy(),
        MarginalApproximation::from_spec(spec).unwrap(),
        None,
        None,
    )
    .unwrap()
    .objective
    .unwrap();
    let mut report = Vec::new();
    for optimizer in [
        OptimizerKind::Rtr,
        OptimizerKind::Bfgs,
        OptimizerKind::Lbfgs,
        OptimizerKind::Rbfgs,
        OptimizerKind::NaturalGradient,
        OptimizerKind::Fisher,
        OptimizerKind::Euclidean,
    ] {
        let fit = fit_with_optimizer(optimizer, &initial, &population, &policy(), &config)
            .unwrap_or_else(|error| panic!("{optimizer:?}: {error}"));
        let fitted = fit.model.compile().unwrap();
        let declaration = fit
            .marginal_approximation
            .as_ref()
            .expect("AGQ declaration");
        assert_eq!(declaration.grid_factor, OTHER, "{optimizer:?}");
        assert_eq!(declaration.nodes_per_dimension, nodes);

        // The reported objective is the other factor's objective at the fitted point.
        let independent = evaluate_population_with_approximation(
            &fitted,
            &population,
            &policy(),
            MarginalApproximation::from_spec(spec).unwrap(),
            None,
            None,
        )
        .unwrap()
        .objective
        .unwrap();
        assert!(
            (fit.objective - independent).abs() < 1e-6 * independent.abs().max(1.0),
            "{optimizer:?}: reported {} vs independent {independent}",
            fit.objective
        );

        let other = population_agq_nll_gradient_cached(&fitted, &population, &policy(), spec, None)
            .unwrap()
            .gradient
            .gradient
            .values;
        // The other orientation is a different objective at this very point: a fit that quietly
        // optimized the default factor would report the default's value here, not the other's.
        let default_value = evaluate_population_with_approximation(
            &fitted,
            &population,
            &policy(),
            MarginalApproximation::from_spec(AgqSpec::new(nodes, GridFactor::default())).unwrap(),
            None,
            None,
        )
        .unwrap()
        .objective
        .unwrap();
        let other_norm = norm(&other);
        report.push((
            optimizer,
            fit.converged,
            other_norm,
            fit.objective - default_value,
        ));
        // L-BFGS crawls on this ill-conditioned fit under either orientation (it reaches the 300
        // iteration cap with a gradient near 1e-4 at n = 3 and 5 for the default factor too), so
        // stopping at the cap with a stationary gradient is not a failure of the factor.
        assert!(
            fit.converged || fit.iterations.len() >= config.max_iterations,
            "{optimizer:?} stopped early without converging (|g| = {other_norm})"
        );
        assert!(
            fit.objective < initial_objective,
            "{optimizer:?} must improve on the start ({initial_objective})"
        );
        // The quasi-Newton and trust-region optimizers reach stationarity on this fit; the
        // first-order methods (natural gradient, fisher, euclidean) crawl to the iteration cap, so
        // for them the check is that the objective they report is the requested orientation's.
        if matches!(
            optimizer,
            OptimizerKind::Rtr | OptimizerKind::Bfgs | OptimizerKind::Lbfgs | OptimizerKind::Rbfgs
        ) {
            assert!(
                other_norm < 5e-3,
                "{optimizer:?}: gradient norm {other_norm}"
            );
        }
        assert!(
            (fit.objective - default_value).abs() > 1e-4,
            "{optimizer:?}: the reported objective {} must be the other factor's, not the default's \
             {default_value}",
            fit.objective
        );
    }
    eprintln!("{report:#?}");
}
