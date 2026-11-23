//! The network forward realization of the implicit-adjoint `LaplaceContinuous` gradient (issue
//! #103): the forward-jet adjoint under `GradingPolicy::ThetaLinear`, each network call fused, for
//! a network inside a `generic_ode` right-hand side, which the network reduction cannot take. Its
//! higher-order pass runs on the jet stepper, whose step decisions read primal values only, so on
//! that stepper it rides the forward jet's steps and the two agree to rounding: a dropped or
//! misread slot shows.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    population_laplace_nll_implicit_adjoint_gradient_cached_shared,
    population_laplace_nll_implicit_adjoint_gradient_network_forward,
    population_laplace_nll_implicit_function_theorem_closure,
};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// The hybrid example bound to its population's renal series, as `mantra fit` binds it.
fn plan(population: &SegmentedPopulation) -> ExecutableModelPlan {
    let plan = load_model_package(&fixture("neural_hybrid_ode.model.json"))
        .unwrap()
        .package
        .compile()
        .unwrap();
    mantra_engine::covariates::bind_series_backed_covariates(plan, &population.declarations)
        .unwrap()
}

fn population() -> SegmentedPopulation {
    let events = load_event_document(&fixture("neural_hybrid_ode.events.json")).unwrap();
    compile_event_document(&events.document).unwrap()
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f64::max)
}

fn jet_stepper() -> RuntimePolicy {
    let mut policy = RuntimePolicy::default();
    policy.generic_ode_solver.higher_order = mantra_model::GenericOdeSolverMethod::Rodas4Jet;
    policy
}

/// On the jet stepper the network forward realization is the forward-jet adjoint and the full
/// closure to rounding. Fails under a dropped theta-eta slot, a misread fused call (an input
/// Jacobian, a weight term, a product's cross term) or a literal of the wrong shape.
#[test]
fn network_forward_is_the_implicit_adjoint_gradient_for_a_network_in_the_dynamics() {
    let population = population();
    let plan = plan(&population);
    let policy = jet_stepper();
    let forward = population_laplace_nll_implicit_adjoint_gradient_network_forward(
        &plan,
        &population,
        &policy,
        None,
    )
    .unwrap();
    let adjoint = population_laplace_nll_implicit_adjoint_gradient_cached_shared(
        &plan,
        &population,
        &policy,
        None,
        None,
    )
    .unwrap();
    let (closure, _) =
        population_laplace_nll_implicit_function_theorem_closure(&plan, &population, &policy)
            .unwrap();
    let names = &forward.gradient.gradient.parameters;
    assert_eq!(names, &adjoint.gradient.gradient.parameters);
    assert_eq!(names, &closure.gradient.parameters);
    assert!(forward.failed_subjects.is_empty());
    let got = &forward.gradient.gradient.values;
    let vs_adjoint = worst(got, &adjoint.gradient.gradient.values);
    let vs_closure = worst(got, &closure.gradient.values);
    // The closure's lower orders come from passes on the policy's other steppers, so it is the
    // adjoint's gradient to the solver's tolerance (issue #333): the forward jet differs from it by
    // as much, about `3e-7` here, and the realization adds nothing to that.
    let reference = worst(&adjoint.gradient.gradient.values, &closure.gradient.values);
    assert!(
        vs_adjoint < 1e-11,
        "vs the forward-jet adjoint: {vs_adjoint:e}"
    );
    assert!(vs_closure < 1e-6, "vs the full closure: {vs_closure:e}");
    assert!(
        (vs_closure - reference).abs() < 1e-10,
        "vs the closure {vs_closure:e}, the forward jet's own gap {reference:e}"
    );
    // The weights carry a gradient of their own, so the check is not of zeros.
    let weights = names
        .iter()
        .zip(got)
        .filter(|(name, _)| name.contains("FLUX_"))
        .map(|(_, value)| value.abs())
        .fold(0.0, f64::max);
    assert!(weights > 1e-6, "{weights:e}");
}

/// The route takes the jet stepper whatever the policy names at higher order: under the default
/// `bdf` it gives, bit for bit, what it gives when the policy names the jet stepper.
#[test]
fn network_forward_runs_on_the_jet_stepper_whatever_the_policy_names() {
    let population = population();
    let plan = plan(&population);
    let run = |policy: &RuntimePolicy| {
        population_laplace_nll_implicit_adjoint_gradient_network_forward(
            &plan,
            &population,
            policy,
            None,
        )
        .unwrap()
        .gradient
        .gradient
        .values
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    };
    assert_eq!(run(&RuntimePolicy::default()), run(&jet_stepper()));
}

#[test]
fn the_network_forward_gradient_is_bitwise_thread_invariant() {
    let population = population();
    let plan = plan(&population);
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..RuntimePolicy::default()
        };
        population_laplace_nll_implicit_adjoint_gradient_network_forward(
            &plan,
            &population,
            &policy,
            None,
        )
        .unwrap()
        .gradient
        .gradient
        .values
        .iter()
        .map(|v| v.to_bits())
        .collect::<Vec<_>>()
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}
