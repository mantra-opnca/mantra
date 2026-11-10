//! Issue #222: the `LaplaceExpectedCurvatureContinuous` closure's weight jets for the power and
//! SD-additive combined residuals (the power one through `exp(k ln|f|)`), checked against central
//! differences of the engine's own value; its refusal of an empty population; and a missing
//! record, which adds nothing to the closure.

use mantra_data::{compile_event_document, load_event_document, EventKind, SegmentedPopulation};
use mantra_engine::agq::evaluate_population_with_approximation;
use mantra_information::expected_curvature_closure::population_expected_curvature_nll_closure_cached;
use mantra_manifolds::covariance_chart::CovarianceChart;
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};

const EC: MarginalApproximation = MarginalApproximation::LaplaceExpectedCurvatureContinuous;

fn plan_of(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn oral_population() -> SegmentedPopulation {
    let events = load_event_document(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral.events.json"
    ))
    .unwrap();
    compile_event_document(&events.document).unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-12,
        ..RuntimePolicy::default()
    }
}

fn coordinates(plan: &ExecutableModelPlan) -> Vec<f64> {
    let mut x = plan.free_fixed_coordinates();
    x.extend(plan.free_residual_log_coordinates());
    x.extend(
        plan.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    x
}

fn at(plan: &ExecutableModelPlan, x: &[f64]) -> ExecutableModelPlan {
    let p = plan.free_fixed_coordinates().len();
    let r = plan.free_residual_log_coordinates().len();
    plan.with_free_fixed_coordinates(&x[..p])
        .unwrap()
        .with_free_residual_log_coordinates(&x[p..p + r])
        .unwrap()
        .with_free_omega_coordinates(&x[p + r..])
        .unwrap()
}

fn value(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    evaluate_population_with_approximation(plan, population, &policy(), EC, None, None)
        .unwrap()
        .objective
        .unwrap()
}

/// The closure's value is the engine's and its gradient is the engine value's central
/// difference in every coordinate, residual scales and the power exponent included.
fn assert_closure_differentiates_the_engine(case: &str, plan: &ExecutableModelPlan) {
    let population = oral_population();
    let closure =
        population_expected_curvature_nll_closure_cached(plan, &population, &policy(), None, false)
            .unwrap();
    let engine = value(plan, &population);
    assert!(
        (closure.objective - engine).abs() <= 1e-9 * engine.abs().max(1.0),
        "{case} value: closure {} vs engine {engine}",
        closure.objective
    );
    let gradient = &closure.gradient.gradient.values;
    let x = coordinates(plan);
    assert_eq!(gradient.len(), x.len(), "{case}");
    let h = 1e-5;
    for a in 0..x.len() {
        let (mut up, mut down) = (x.clone(), x.clone());
        up[a] += h;
        down[a] -= h;
        let fd =
            (value(&at(plan, &up), &population) - value(&at(plan, &down), &population)) / (2.0 * h);
        assert!(
            (gradient[a] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
            "{case} gradient {a} ({}): {} vs {fd}",
            closure.gradient.gradient.parameters[a],
            gradient[a]
        );
    }
}

#[test]
fn the_power_residual_weight_jet_differentiates_the_engines_value() {
    let plan = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_power.model.json"
    ));
    assert_closure_differentiates_the_engine("power", &plan);
}

#[test]
fn the_sd_additive_combined_weight_jet_differentiates_the_engines_value() {
    let plan = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_combined_sd.model.json"
    ));
    assert_closure_differentiates_the_engine("combined_sd", &plan);
}

#[test]
fn an_empty_population_is_refused_and_a_missing_record_adds_nothing() {
    let plan = plan_of(include_bytes!(
        "../../../validation/first_order_gaussian/fixtures/oral_combined.model.json"
    ));
    let population = oral_population();
    let empty = SegmentedPopulation {
        subjects: Vec::new(),
        total_records: 0,
        ..population.clone()
    };
    let error =
        population_expected_curvature_nll_closure_cached(&plan, &empty, &policy(), None, false)
            .err()
            .unwrap()
            .to_string();
    assert!(
        error.contains("population contains zero subjects"),
        "{error}"
    );

    // A subject whose every observation is declared missing contributes only its prior's
    // (zero) term: the population's value and gradient are unchanged by adding it.
    let mut with_missing = population.clone();
    let mut extra = population.subjects[0].clone();
    extra.subject.0 = "ALL_MISSING".into();
    let next_row = population
        .subjects
        .iter()
        .flat_map(|s| &s.events)
        .map(|r| r.source_row + 1)
        .max()
        .unwrap();
    for (offset, record) in extra.events.iter_mut().enumerate() {
        record.subject = extra.subject.clone();
        record.source_row = next_row + offset;
        if record.event.is_observation() {
            record.event = EventKind::MissingObservation;
        }
    }
    with_missing.total_records += extra.events.len();
    with_missing.subjects.push(extra);
    let base = population_expected_curvature_nll_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
        false,
    )
    .unwrap();
    let more = population_expected_curvature_nll_closure_cached(
        &plan,
        &with_missing,
        &policy(),
        None,
        false,
    )
    .unwrap();
    assert!(
        (base.objective - more.objective).abs() <= 1e-10 * base.objective.abs().max(1.0),
        "{} vs {}",
        base.objective,
        more.objective
    );
    for (a, b) in base
        .gradient
        .gradient
        .values
        .iter()
        .zip(&more.gradient.gradient.values)
    {
        assert!((a - b).abs() <= 1e-10 * a.abs().max(1.0), "{a} vs {b}");
    }
}
