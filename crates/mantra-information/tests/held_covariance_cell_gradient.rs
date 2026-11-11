//! The exact Laplace gradient and Hessian over the free coordinates of a plan that holds one
//! interior covariance cell (issues #209, #325): central differences of the objective along the
//! held chart. The dependent factor entry moves with several coordinates, so a gradient that
//! missed its chain term (the moving basis' dependent entry) fails here whichever optimizer would
//! have read it, on the single-level closure and the `population_mixture` one alike.

#![allow(clippy::needless_range_loop)]

use mantra_data::{compile_event_document, load_event_document, SegmentedPopulation};
use mantra_engine::evaluate_population;
use mantra_information::population_laplace_nll_implicit_function_theorem_closure;
use mantra_manifolds::CovarianceChart;
use mantra_model::held::{resolve_held_parameters, HeldParameterRequest, HeldTarget};
use mantra_model::{load_model_package, ExecutableModelPlan, RuntimePolicy, SemanticId};

fn held_plan(
    plan: &ExecutableModelPlan,
    a: &str,
    b: &str,
    correlation: bool,
) -> ExecutableModelPlan {
    let block = plan.model.random_effects[0].id.clone();
    let effects = [SemanticId(a.into()), SemanticId(b.into())];
    let request = HeldParameterRequest::new(vec![if correlation {
        HeldTarget::CorrelationCell { block, effects }
    } else {
        HeldTarget::CovarianceCell { block, effects }
    }]);
    plan.with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap()
}

fn objective(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    evaluate_population(plan, population, &RuntimePolicy::default())
        .unwrap()
        .objective
        .expect("a finite objective")
}

/// The Omega coordinates of `plan`, moved off the declared start so the dependent entry is not at
/// a symmetric point.
fn moved(plan: &ExecutableModelPlan) -> (ExecutableModelPlan, Vec<f64>) {
    let coordinates: Vec<f64> = plan
        .free_omega_chart_point()
        .unwrap()
        .coordinates()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(c, x)| x + 0.08 * mantra_types::math::cos(c as f64 + 1.0))
        .collect();
    (
        plan.with_free_omega_coordinates(&coordinates).unwrap(),
        coordinates,
    )
}

/// Central differences of `objective` along each Omega coordinate against `gradient`'s Omega block
/// (the last `coordinates.len()` entries of theta).
fn assert_omega_gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    coordinates: &[f64],
    theta_gradient: &[f64],
    label: &str,
) {
    let m = coordinates.len();
    let offset = theta_gradient.len() - m;
    let h = 1e-5;
    for c in 0..m {
        let at = |delta: f64| {
            let mut x = coordinates.to_vec();
            x[c] += delta;
            objective(&plan.with_free_omega_coordinates(&x).unwrap(), population)
        };
        let fd = (at(h) - at(-h)) / (2.0 * h);
        let exact = theta_gradient[offset + c];
        assert!(
            (fd - exact).abs() <= 1e-5 * (1.0 + exact.abs()),
            "{label}: coordinate {c}: finite difference {fd} against the exact gradient {exact}"
        );
    }
}

fn cell_study() -> (ExecutableModelPlan, SegmentedPopulation) {
    let plan = load_model_package(include_bytes!(
        "../../../validation/parameter_holding/fixtures/cell_initial.model.json"
    ))
    .unwrap()
    .package
    .compile()
    .unwrap();
    let mut document = load_event_document(include_bytes!(
        "../../../validation/parameter_holding/fixtures/cell_population.events.json"
    ))
    .unwrap()
    .document;
    // The first eight subjects: the derivative identity does not depend on the cohort.
    let keep: Vec<_> = document
        .records
        .iter()
        .map(|record| record.subject.clone())
        .fold(Vec::new(), |mut seen, subject| {
            if !seen.contains(&subject) {
                seen.push(subject);
            }
            seen
        })
        .into_iter()
        .take(8)
        .collect();
    document
        .records
        .retain(|record| keep.contains(&record.subject));
    (plan, compile_event_document(&document).unwrap())
}

#[test]
fn the_single_level_laplace_gradient_and_hessian_follow_the_held_chart() {
    let (plan, population) = cell_study();
    // A correlation needs the group's first effect in its pair (issue #325).
    for (a, b, correlation) in [
        ("ETA_V", "ETA_CL", false),
        ("ETA_KA", "ETA_CL", false),
        ("ETA_KA", "ETA_V", false),
        ("ETA_V", "ETA_CL", true),
        ("ETA_KA", "ETA_CL", true),
    ] {
        let (point, coordinates) = moved(&held_plan(&plan, a, b, correlation));
        let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
            &point,
            &population,
            &RuntimePolicy::default(),
        )
        .unwrap();
        assert_omega_gradient(
            &point,
            &population,
            &coordinates,
            &gradient.gradient.values,
            &format!("{a},{b} correlation {correlation}"),
        );
        // The Hessian's Omega block against differences of the gradient.
        let m = coordinates.len();
        let size = gradient.gradient.values.len();
        let offset = size - m;
        let h = 1e-5;
        for c in 0..m {
            let gradient_at = |delta: f64| {
                let mut x = coordinates.clone();
                x[c] += delta;
                population_laplace_nll_implicit_function_theorem_closure(
                    &point.with_free_omega_coordinates(&x).unwrap(),
                    &population,
                    &RuntimePolicy::default(),
                )
                .unwrap()
                .0
                .gradient
                .values
            };
            let (plus, minus) = (gradient_at(h), gradient_at(-h));
            for e in 0..m {
                let fd = (plus[offset + e] - minus[offset + e]) / (2.0 * h);
                let exact = hessian.information.values[offset + c][offset + e];
                assert!(
                    (fd - exact).abs() <= 1e-4 * (1.0 + exact.abs()),
                    "{a},{b} correlation {correlation}: Hessian ({c}, {e}): finite difference {fd} against {exact}"
                );
            }
        }
    }
}

/// Issue #325: a held correlation and a held covariance cell in different rows, one slice of the cone,
/// with the exact gradient and Hessian over the chart that drops both coordinates.
#[test]
fn the_gradient_and_hessian_follow_a_correlation_and_a_covariance_cell_held_together() {
    let (plan, population) = cell_study();
    let block = plan.model.random_effects[0].id.clone();
    let id = |name: &str| SemanticId(name.into());
    // Effects CL, V, KA: Corr(V, CL) is row 1, Cov(KA, V) row 2.
    let request = HeldParameterRequest::new(vec![
        HeldTarget::CorrelationCell {
            block: block.clone(),
            effects: [id("ETA_V"), id("ETA_CL")],
        },
        HeldTarget::CovarianceCell {
            block,
            effects: [id("ETA_KA"), id("ETA_V")],
        },
    ]);
    let held = plan
        .with_held_parameters(&resolve_held_parameters(&plan.model, &request).unwrap())
        .unwrap();
    let (point, coordinates) = moved(&held);
    assert_eq!(coordinates.len(), 4);
    let (gradient, hessian) = population_laplace_nll_implicit_function_theorem_closure(
        &point,
        &population,
        &RuntimePolicy::default(),
    )
    .unwrap();
    assert_omega_gradient(
        &point,
        &population,
        &coordinates,
        &gradient.gradient.values,
        "correlation and cell",
    );
    let m = coordinates.len();
    let offset = gradient.gradient.values.len() - m;
    let h = 1e-5;
    for c in 0..m {
        let gradient_at = |delta: f64| {
            let mut x = coordinates.clone();
            x[c] += delta;
            population_laplace_nll_implicit_function_theorem_closure(
                &point.with_free_omega_coordinates(&x).unwrap(),
                &population,
                &RuntimePolicy::default(),
            )
            .unwrap()
            .0
            .gradient
            .values
        };
        let (plus, minus) = (gradient_at(h), gradient_at(-h));
        for e in 0..m {
            let fd = (plus[offset + e] - minus[offset + e]) / (2.0 * h);
            let exact = hessian.information.values[offset + c][offset + e];
            assert!(
                (fd - exact).abs() <= 1e-4 * (1.0 + exact.abs()),
                "Hessian ({c}, {e}): finite difference {fd} against {exact}"
            );
        }
    }
}
