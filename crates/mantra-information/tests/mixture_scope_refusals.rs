//! Every population-mixture closure refuses a plan with no `population_mixture` by name, rather
//! than returning a one-class closure under the mixture's name; the same entry points accept a
//! mixture plan.

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_information::{
    population_mixture_agq_nll_closure_cached,
    population_mixture_agq_nll_closure_with_sensitivities_cached,
    population_mixture_agq_nll_gradient_with_sensitivities_cached,
    population_mixture_laplace_nll_implicit_adjoint_gradient_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached,
};
use mantra_model::{load_model_package, AgqSpec, ExecutableModelPlan, RuntimePolicy};

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn population() -> SegmentedPopulation {
    compile_event_document(
        &load_event_document(include_bytes!(
            "../../../fixtures/one_compartment_oral.events.json"
        ))
        .unwrap()
        .document,
    )
    .unwrap()
}

fn spec() -> AgqSpec {
    AgqSpec::new(2, Default::default())
}

/// Each entry point's error, or `None` where it succeeded.
fn errors(plan: &ExecutableModelPlan) -> Vec<(&'static str, Option<String>)> {
    let population = population();
    let policy = RuntimePolicy::default();
    let message = |r: Result<(), mantra_types::MantraError>| r.err().map(|e| e.to_string());
    vec![
        (
            "laplace closure",
            message(
                population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
                    plan,
                    &population,
                    &policy,
                    None,
                )
                .map(|_| ()),
            ),
        ),
        (
            "laplace closure with sensitivities",
            message(
                population_mixture_laplace_nll_implicit_function_theorem_closure_with_sensitivities_cached(
                    plan,
                    &population,
                    &policy,
                    None,
                )
                .map(|_| ()),
            ),
        ),
        (
            "batched laplace closure",
            message(
                population_mixture_laplace_nll_implicit_function_theorem_closure_batched_cached(
                    plan,
                    std::slice::from_ref(&population),
                    &policy,
                    None,
                )
                .and_then(|results| results.into_iter().collect::<Result<Vec<_>, _>>())
                .map(|_| ()),
            ),
        ),
        (
            "adjoint gradient",
            message(
                population_mixture_laplace_nll_implicit_adjoint_gradient_cached(
                    plan,
                    &population,
                    &policy,
                )
                .map(|_| ()),
            ),
        ),
        (
            "agq closure",
            message(
                population_mixture_agq_nll_closure_cached(plan, &population, &policy, spec(), None)
                    .map(|_| ()),
            ),
        ),
        (
            "agq closure with sensitivities",
            message(
                population_mixture_agq_nll_closure_with_sensitivities_cached(
                    plan,
                    &population,
                    &policy,
                    spec(),
                    None,
                )
                .map(|_| ()),
            ),
        ),
        (
            "agq gradient with sensitivities",
            message(
                population_mixture_agq_nll_gradient_with_sensitivities_cached(
                    plan,
                    &population,
                    &policy,
                    spec(),
                    None,
                )
                .map(|_| ()),
            ),
        ),
    ]
}

#[test]
fn every_mixture_closure_refuses_a_plan_without_a_mixture() {
    let plan = plan_of(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ));
    assert!(plan.population_mixture.is_none());
    for (case, error) in errors(&plan) {
        let error = error.unwrap_or_default();
        assert!(
            error.contains("needs a population_mixture-bearing plan"),
            "{case}: {error}"
        );
    }
}

#[test]
fn every_mixture_closure_accepts_a_mixture_plan() {
    let plan = plan_of(include_bytes!(
        "../../../validation/population_mixture/fixtures/two_class_recovery.model.json"
    ));
    for (case, error) in errors(&plan) {
        assert!(error.is_none(), "{case}: {error:?}");
    }
}
