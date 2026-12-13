//! Issue #252 follow-up: the adaptive Gauss-Hermite objective on a `population_mixture` plan.
//!
//! Each class is integrated on its own grid and the classes are combined by the finite-mixture
//! identity, `marginal_nll_i = -logsumexp_k(ln w_k - AGQ_ik)`. The gates are the plain path's:
//!
//! - the value matches the independent reference (`mantra_reference::agq`: its own Hermite rule,
//!   mode search and Hessian, fed only the production class-bound conditional density) combined by
//!   a plain logsumexp, and wrong references are far away;
//! - one node is the Laplace mixture closure, bit for bit in value and to round-off in derivatives;
//! - the exact gradient (theta and the fitted weight block, in the additive-log-ratio chart) and
//!   observed Hessian match finite differences of the same finite-`n` objective, with and without a
//!   class covariance override (whose base-Omega columns are masked).

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{
    bind_mixture_class, conditional_nll, evaluate_population_with_approximation, MixtureModeCache,
};
use mantra_information::{
    population_mixture_agq_nll_closure_cached,
    population_mixture_agq_nll_closure_with_sensitivities_cached,
    population_mixture_agq_nll_gradient_with_sensitivities_cached,
    population_mixture_laplace_nll_implicit_function_theorem_closure_cached, InformationKind,
    PopulationGradientKind, PopulationMixtureClosure,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::{ProbabilitySimplexPoint, SpdPoint};
use mantra_model::{
    load_model_package, AgqSpec, ExecutableModelPlan, GenericOdeSolverPolicy, GridFactor,
    MarginalApproximation, RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
use mantra_types::math;
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

/// One eta on the elimination rate, a class-dependent typical rate (`mixture_condition`), optional
/// covariance override of the FAST class, fixed or fitted weights.
fn plan(override_fast: bool, fitted_weights: bool) -> ExecutableModelPlan {
    build_plan(override_fast, fitted_weights, false)
}

/// The same mixture with a second, correlated random effect (the peripheral transfer rate), so the
/// random-effect dimension is two and the grid factor matters.
fn plan_two_effects(override_fast: bool, fitted_weights: bool) -> ExecutableModelPlan {
    build_plan(override_fast, fitted_weights, true)
}

fn build_plan(override_fast: bool, fitted_weights: bool, two_effects: bool) -> ExecutableModelPlan {
    let override_matrix: Value = if two_effects {
        json!([[0.25, 0.05], [0.05, 0.2]])
    } else {
        json!([[0.25]])
    };
    let fast: Value = if override_fast {
        json!({"id": "FAST", "random_effect_covariance_overrides": {"IIV": override_matrix}})
    } else {
        json!({"id": "FAST"})
    };
    let weights: Value = if fitted_weights {
        json!({"kind": "fit", "initial": [0.4, 0.6]})
    } else {
        json!({"kind": "fixed", "values": [0.4, 0.6]})
    };
    let mut parameters = vec![
        json!({"id": "KE_SLOW", "value": 0.07, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "KE_FAST", "value": 0.35, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}),
        json!({"id": "SIGMA", "value": 5.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}),
    ];
    let random_effects = if two_effects {
        json!([{"id": "IIV", "effects": ["ETA_KE", "ETA_K12"], "covariance": [[0.15, 0.05], [0.05, 0.2]]}])
    } else {
        json!([{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[0.15]]}])
    };
    let mut individual = vec![
        json!({"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
        {"op": "mixture_condition", "mixture": "COHORT", "equal_to": "SLOW",
         "then": {"op": "fixed", "id": "KE_SLOW"},
         "otherwise": {"op": "fixed", "id": "KE_FAST"}},
        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}),
    ];
    let component = if two_effects {
        parameters.push(json!({"id": "K12", "value": 0.25, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"}));
        individual.push(json!({"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "K12"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K12"}}]}}));
        json!({
            "kind": "matrix_exponential", "id": "PK", "compartments": ["Central", "Periph"],
            "transfers": [{"from": "Central", "to": "Periph", "rate": "k12"}],
            "eliminations": [{"compartment": "Central", "rate": "ke"}],
            "dose_compartment": "Central"
        })
    } else {
        json!({
            "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
            "eliminations": [{"compartment": "Central", "rate": "ke"}],
            "dose_compartment": "Central"
        })
    };
    load_model_package(
        &serde_json::to_vec(&json!({
            "schema_version": "mantra.model-package/v1alpha5",
            "scientific_model": {
                "id": "agq-mixture",
                "parameters": parameters,
                "random_effects": random_effects,
                "individual_parameters": individual,
                "components": [component],
                "endpoints": [{"id": "DV", "component": "PK",
                               "prediction": {"compartment": {"id": "Central"}},
                               "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}],
                "population_mixture": {
                    "id": "COHORT",
                    "classes": [{"id": "SLOW"}, fast],
                    "weights": weights
                }
            },
            "data_bindings": [], "capability_requirements": [], "extensions": {}
        }))
        .unwrap(),
    )
    .unwrap()
    .package
    .compile()
    .unwrap()
}

fn population() -> SegmentedPopulation {
    let rows: [(&str, &[(f64, f64)]); 6] = [
        ("a", &[(2.0, 80.0), (8.0, 58.0)]),
        ("b", &[(3.0, 45.0), (9.0, 14.0)]),
        ("c", &[(1.5, 90.0)]),
        ("d", &[(6.0, 12.0), (12.0, 2.0)]),
        ("e", &[(4.0, 70.0), (10.0, 33.0)]),
        ("f", &[(5.0, 25.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in rows {
        records.push(EventRecord {
            record_values: Default::default(),
            nominal_time: None,
            endpoint: None,
            subject: SubjectId(name.into()),
            time: 0.0,
            order: None,
            source_row: 0,
            event: EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount: Some(100.0),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        });
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(EventRecord {
                record_values: Default::default(),
                nominal_time: None,
                endpoint: Some(SemanticId("DV".into())),
                subject: SubjectId(name.into()),
                time: *time,
                order: None,
                source_row: row + 1,
                event: EventKind::Observation { value: *value },
            });
        }
    }
    compile_events(&records).unwrap()
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky]` and the fitted weights' ALR chart.
fn plan_at(base: &ExecutableModelPlan, theta: &[f64], phi: Option<&[f64]>) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let (fixed, rest) = theta.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let mut plan = base
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    let matrix = SpdPoint::from_coordinates(base.eta_dimension(), omega)
        .unwrap()
        .matrix()
        .clone();
    plan = plan.with_omega(&matrix).unwrap();
    if let Some(phi) = phi {
        let weights = ProbabilitySimplexPoint::from_coordinates(2, phi)
            .unwrap()
            .probabilities;
        plan = plan.with_mixture_weights(weights).unwrap();
    }
    plan
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta.extend(base.omega_chart_point().unwrap().coordinates().unwrap());
    theta
}

fn phi_of(base: &ExecutableModelPlan) -> Vec<f64> {
    ProbabilitySimplexPoint::new(
        base.population_mixture
            .as_ref()
            .unwrap()
            .weights
            .values()
            .to_vec(),
    )
    .unwrap()
    .coordinates()
    .unwrap()
}

fn objective(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    spec: impl Into<AgqSpec>,
) -> f64 {
    evaluate_population_with_approximation(
        plan,
        people,
        &policy(),
        MarginalApproximation::from_spec(spec.into()).unwrap(),
        None,
        None,
    )
    .unwrap()
    .objective
    .unwrap()
}

fn closure(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    spec: impl Into<AgqSpec>,
) -> PopulationMixtureClosure {
    population_mixture_agq_nll_closure_cached(plan, people, &policy(), spec, None).unwrap()
}

fn assert_close(a: f64, b: f64, tol: f64, what: &str) {
    assert!(
        (a - b).abs() <= tol * b.abs().max(1.0),
        "{what}: {a} vs {b}"
    );
}

/// The independent reference total: per class its own AGQ on the class-bound density, combined by a
/// plain logsumexp with the declared weights.
fn reference_total(
    plan: &ExecutableModelPlan,
    people: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> f64 {
    let mixture = plan.population_mixture.as_ref().unwrap();
    let weights = mixture.weights.values().to_vec();
    people
        .subjects
        .iter()
        .map(|subject| {
            let terms: Vec<f64> = mixture
                .classes
                .iter()
                .zip(&weights)
                .map(|(class, weight)| {
                    let class_plan = bind_mixture_class(plan, class).unwrap();
                    let q = |eta: &[f64]| -> f64 {
                        conditional_nll(
                            &class_plan,
                            subject,
                            eta,
                            GenericOdeSolverPolicy::default(),
                        )
                        .unwrap_or(f64::INFINITY)
                    };
                    let nll =
                        reference_agq_nll(&q, &vec![0.0; plan.eta_dimension()], nodes, variant)
                            .expect("reference mode search converges")
                            .nll;
                    math::ln(*weight) - nll
                })
                .collect();
            let max = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            -(max + math::ln(terms.iter().map(|t| math::exp(t - max)).sum::<f64>()))
        })
        .sum()
}

#[test]
fn the_mixture_objective_matches_the_independent_reference_and_wrong_references_fail() {
    let people = population();
    for override_fast in [false, true] {
        let model = plan(override_fast, false);
        for nodes in [1, 3, 5] {
            let production = objective(&model, &people, nodes);
            let reference = reference_total(&model, &people, nodes, Variant::Correct);
            assert_close(
                production,
                reference,
                1e-6,
                &format!("override {override_fast} n={nodes}"),
            );
        }
        let production = objective(&model, &people, 5);
        for variant in [Variant::OmitGaussianCorrection, Variant::DropNormalization] {
            let wrong = reference_total(&model, &people, 5, variant);
            assert!(
                (production - wrong).abs() > 1e-2,
                "{variant:?} must be far from the mixture objective ({production} vs {wrong})"
            );
        }
    }
}

#[test]
fn one_node_is_the_laplace_mixture_closure_and_the_labels_name_the_objective() {
    let people = population();
    let model = plan(true, true);
    let agq = closure(&model, &people, 1);
    let laplace = population_mixture_laplace_nll_implicit_function_theorem_closure_cached(
        &model,
        &people,
        &policy(),
        None,
    )
    .unwrap();
    for (a, l) in agq
        .gradient
        .gradient
        .values
        .iter()
        .zip(&laplace.gradient.gradient.values)
    {
        assert_close(*a, *l, 1e-8, "n=1 theta gradient");
    }
    for (row_a, row_l) in agq
        .hessian
        .information
        .values
        .iter()
        .zip(&laplace.hessian.information.values)
    {
        for (a, l) in row_a.iter().zip(row_l) {
            assert_close(*a, *l, 1e-7, "n=1 theta hessian");
        }
    }
    let (aw, lw) = (
        agq.weight.as_ref().unwrap(),
        laplace.weight.as_ref().unwrap(),
    );
    for (a, l) in aw.gradient.iter().zip(&lw.gradient) {
        assert_close(*a, *l, 1e-8, "n=1 weight gradient");
    }
    // The labels: adaptive, never Laplace.
    let adaptive = closure(&model, &people, 5);
    assert_eq!(
        adaptive.hessian.information.kind,
        InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension: std::num::NonZeroUsize::new(5).unwrap(),
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        }
    );
    assert!(adaptive
        .hessian
        .information
        .expectation
        .contains("AdaptiveGaussHermiteContinuous (5 nodes per dimension)"));
}

#[test]
fn mixture_gradient_matches_finite_differences_of_the_objective() {
    let people = population();
    for override_fast in [false, true] {
        let model = plan(override_fast, true);
        let theta = theta_of(&model);
        let phi = phi_of(&model);
        for nodes in [3, 5] {
            let analytic = closure(&model, &people, nodes);
            let h = 1e-5;
            for i in 0..theta.len() {
                let (mut plus, mut minus) = (theta.clone(), theta.clone());
                plus[i] += h;
                minus[i] -= h;
                let fd = (objective(&plan_at(&model, &plus, Some(&phi)), &people, nodes)
                    - objective(&plan_at(&model, &minus, Some(&phi)), &people, nodes))
                    / (2.0 * h);
                assert_close(
                    analytic.gradient.gradient.values[i],
                    fd,
                    2e-5,
                    &format!("override {override_fast} n={nodes} theta[{i}]"),
                );
            }
            // The fitted weights' additive-log-ratio coordinate.
            let weight = analytic.weight.as_ref().expect("fitted weights");
            let (mut plus, mut minus) = (phi.clone(), phi.clone());
            plus[0] += h;
            minus[0] -= h;
            let fd = (objective(&plan_at(&model, &theta, Some(&plus)), &people, nodes)
                - objective(&plan_at(&model, &theta, Some(&minus)), &people, nodes))
                / (2.0 * h);
            assert_close(
                weight.gradient[0],
                fd,
                2e-5,
                &format!("override {override_fast} n={nodes} phi[0]"),
            );
        }
    }
}

#[test]
fn mixture_hessian_matches_finite_differences_of_the_gradient() {
    let people = population();
    for override_fast in [false, true] {
        let model = plan(override_fast, true);
        let theta = theta_of(&model);
        let phi = phi_of(&model);
        let nodes = 3;
        let analytic = closure(&model, &people, nodes);
        let hessian = &analytic.hessian.information.values;
        let weight = analytic.weight.as_ref().unwrap();
        let h = 1e-4;
        for j in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[j] += h;
            minus[j] -= h;
            let gp = closure(&plan_at(&model, &plus, Some(&phi)), &people, nodes);
            let gm = closure(&plan_at(&model, &minus, Some(&phi)), &people, nodes);
            for i in 0..theta.len() {
                let fd =
                    (gp.gradient.gradient.values[i] - gm.gradient.gradient.values[i]) / (2.0 * h);
                let scale = fd.abs().max(1.0);
                assert!(
                    (hessian[i][j] - fd).abs() <= 5e-4 * scale,
                    "override {override_fast} hessian[{i}][{j}] {} vs fd {fd}",
                    hessian[i][j]
                );
            }
            // theta/weight cross curvature: d(weight gradient)/d(theta_j).
            let fd_cross = (gp.weight.as_ref().unwrap().gradient[0]
                - gm.weight.as_ref().unwrap().gradient[0])
                / (2.0 * h);
            assert!(
                (weight.theta_cross[0][j] - fd_cross).abs() <= 5e-4 * fd_cross.abs().max(1.0),
                "override {override_fast} cross[{j}] {} vs fd {fd_cross}",
                weight.theta_cross[0][j]
            );
        }
        // weight/weight curvature.
        let (mut plus, mut minus) = (phi.clone(), phi.clone());
        plus[0] += h;
        minus[0] -= h;
        let wp = closure(&plan_at(&model, &theta, Some(&plus)), &people, nodes);
        let wm = closure(&plan_at(&model, &theta, Some(&minus)), &people, nodes);
        let fd = (wp.weight.as_ref().unwrap().gradient[0]
            - wm.weight.as_ref().unwrap().gradient[0])
            / (2.0 * h);
        assert!(
            (weight.hessian[0][0] - fd).abs() <= 5e-4 * fd.abs().max(1.0),
            "weight hessian {} vs fd {fd}",
            weight.hessian[0][0]
        );
    }
}

#[test]
fn the_single_class_closure_refuses_a_mixture_plan_by_name() {
    let people = population();
    let error = mantra_information::population_agq_nll_gradient_cached(
        &plan(false, false),
        &people,
        &policy(),
        3,
        None,
    )
    .err()
    .expect("the single-class closure must not run a mixture plan")
    .to_string();
    assert!(
        error.contains("population_mixture")
            && error.contains("PopulationMixtureAgqNllObservedHessian"),
        "{error}"
    );
}

#[test]
fn the_mixture_cache_changes_the_seed_not_the_value() {
    // A warm per-class cache is a seed for the mode search only: the objective is the same number.
    let people = population();
    let model = plan(false, false);
    let cold = objective(&model, &people, 5);
    let cache = MixtureModeCache::new();
    let warm = mantra_engine::evaluate_population_with_approximation_and_mixture_cache(
        &model,
        &people,
        &policy(),
        MarginalApproximation::from_nodes(5).unwrap(),
        None,
        None,
        Some(&cache),
    )
    .unwrap()
    .objective
    .unwrap();
    assert_eq!(cold.to_bits(), warm.to_bits());
}

/// The gradient-only entry point (first-order node blocks, no Louis term) returns what the full
/// closure's gradient parts are: the theta gradient, the fitted-weight gradient with its per-subject
/// scores, and every class's mode sensitivity and accepted mode.
#[test]
fn the_gradient_only_mixture_path_equals_the_full_closures_gradient_parts() {
    for (override_fast, fitted_weights) in [(false, true), (true, true), (false, false)] {
        let base = plan(override_fast, fitted_weights);
        let people = population();
        for nodes in [3usize, 5] {
            let (full, full_sensitivities, full_modes) =
                population_mixture_agq_nll_closure_with_sensitivities_cached(
                    &base,
                    &people,
                    &policy(),
                    nodes,
                    None,
                )
                .unwrap();
            let (lean, lean_sensitivities, lean_modes) =
                population_mixture_agq_nll_gradient_with_sensitivities_cached(
                    &base,
                    &people,
                    &policy(),
                    nodes,
                    None,
                )
                .unwrap();
            let label = format!("override={override_fast} fitted={fitted_weights} n={nodes}");
            assert_eq!(
                lean.gradient.gradient.kind,
                PopulationGradientKind::PopulationMixtureAgqNllGradient,
                "{label}"
            );
            assert_eq!(
                lean.gradient.gradient.parameters, full.gradient.gradient.parameters,
                "{label}"
            );
            for (i, (a, b)) in lean
                .gradient
                .gradient
                .values
                .iter()
                .zip(&full.gradient.gradient.values)
                .enumerate()
            {
                assert_close(*a, *b, 1e-10, &format!("{label} theta gradient[{i}]"));
            }
            match (&lean.weight, &full.weight) {
                (Some(lean), Some(full)) => {
                    for (i, (a, b)) in lean.gradient.iter().zip(&full.gradient).enumerate() {
                        assert_close(*a, *b, 1e-10, &format!("{label} weight gradient[{i}]"));
                    }
                    for (a, b) in lean.subject_scores.iter().zip(&full.subject_scores) {
                        assert_eq!(a.subject, b.subject, "{label}");
                        for (x, y) in a.values.iter().zip(&b.values) {
                            assert_close(*x, *y, 1e-10, &format!("{label} subject score"));
                        }
                    }
                }
                (None, None) => {}
                _ => panic!("{label}: weight block present in one result only"),
            }
            assert_eq!(lean_modes, full_modes, "{label}: accepted modes");
            for (class, maps) in &full_sensitivities {
                for (subject, rows) in maps {
                    let lean_rows = &lean_sensitivities[class][subject];
                    for (row, lean_row) in rows.iter().zip(lean_rows) {
                        for (a, b) in row.iter().zip(lean_row) {
                            assert_close(*b, *a, 1e-10, &format!("{label} sensitivity"));
                        }
                    }
                }
            }
        }
    }
}

/// The class-marginalized objective under the other grid factor (`L_H^-T`): the value matches the
/// independent reference built on that orientation and differs from the default's, and its exact
/// gradient (theta and the fitted-weight block) and Hessian are those of its own objective.
#[test]
fn the_other_grid_factor_is_integrated_inside_each_class_marginal() {
    let people = population();
    let other = |n: usize| AgqSpec::new(n, GridFactor::InverseTransposeCholesky);
    for override_fast in [false, true] {
        let model = plan_two_effects(override_fast, true);
        assert_eq!(model.eta_dimension(), 2);
        let theta = theta_of(&model);
        let phi = phi_of(&model);
        let nodes = 3;
        let default_value = objective(&model, &people, nodes);
        let other_value = objective(&model, &people, other(nodes));
        let reference = reference_total(&model, &people, nodes, Variant::InverseTransposeCholesky);
        let reference_default = reference_total(&model, &people, nodes, Variant::Correct);
        assert_close(
            default_value,
            reference_default,
            1e-6,
            "default value vs its reference",
        );
        assert_close(
            other_value,
            reference,
            1e-6,
            "other-factor value vs its reference",
        );
        assert!(
            (default_value - other_value).abs() > 1e-7,
            "the two factors must be different objectives ({default_value} vs {other_value})"
        );
        let analytic = closure(&model, &people, other(nodes));
        let h = 1e-5;
        for i in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            let fd = (objective(&plan_at(&model, &plus, Some(&phi)), &people, other(nodes))
                - objective(&plan_at(&model, &minus, Some(&phi)), &people, other(nodes)))
                / (2.0 * h);
            assert_close(
                analytic.gradient.gradient.values[i],
                fd,
                2e-5,
                &format!("other factor, override {override_fast} theta[{i}]"),
            );
        }
        let weight = analytic.weight.as_ref().expect("fitted weights");
        let (mut plus, mut minus) = (phi.clone(), phi.clone());
        plus[0] += h;
        minus[0] -= h;
        let fd = (objective(&plan_at(&model, &theta, Some(&plus)), &people, other(nodes))
            - objective(
                &plan_at(&model, &theta, Some(&minus)),
                &people,
                other(nodes),
            ))
            / (2.0 * h);
        assert_close(weight.gradient[0], fd, 2e-5, "other factor phi[0]");
        // The Hessian of the same objective: finite differences of its own gradient.
        let hessian = &analytic.hessian.information.values;
        let h2 = 1e-4;
        for j in 0..theta.len() {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[j] += h2;
            minus[j] -= h2;
            let gp = closure(&plan_at(&model, &plus, Some(&phi)), &people, other(nodes))
                .gradient
                .gradient
                .values;
            let gm = closure(&plan_at(&model, &minus, Some(&phi)), &people, other(nodes))
                .gradient
                .gradient
                .values;
            for i in 0..theta.len() {
                let fd = (gp[i] - gm[i]) / (2.0 * h2);
                assert!(
                    (hessian[i][j] - fd).abs() <= 5e-4 * fd.abs().max(1.0),
                    "other factor override {override_fast}: hessian[{i}][{j}] {} vs {fd}",
                    hessian[i][j]
                );
            }
        }
    }
}

/// The information dispatcher's adaptive mixture kind is the closure's observed Hessian of the
/// same node count, with the fitted weight's additive-log-ratio coordinate trailing: the theta
/// block, the theta/weight cross curvature and the weight curvature each in place, mirrored.
#[test]
fn the_dispatched_mixture_agq_hessian_is_the_closures_with_its_weight_block() {
    let people = population();
    let model = plan(false, true);
    let nodes = std::num::NonZeroUsize::new(3).unwrap();
    let dispatched = mantra_information::information_decomposition(
        InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension: nodes,
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        },
        &model,
        &people,
        &policy(),
        1e-4,
    )
    .unwrap();
    let parts = closure(&model, &people, 3);
    let theta = &parts.hessian.information.values;
    let weight = parts.weight.as_ref().unwrap();
    let d = theta.len();
    let values = &dispatched.information.values;
    assert_eq!(values.len(), d + 1);
    for i in 0..d {
        for j in 0..d {
            assert_eq!(values[i][j], theta[i][j], "theta block [{i}][{j}]");
        }
        assert_eq!(values[d][i], weight.theta_cross[0][i], "cross [{i}]");
        assert_eq!(
            values[i][d], weight.theta_cross[0][i],
            "cross [{i}] mirrored"
        );
    }
    assert_eq!(values[d][d], weight.hessian[0][0]);
    assert_eq!(
        dispatched.information.kind,
        InformationKind::PopulationMixtureAgqNllObservedHessian {
            nodes_per_dimension: nodes,
            grid_factor: Default::default(),
            anchor: mantra_model::GridAnchor::default(),
        }
    );
    assert_eq!(dispatched.information.parameters.len(), d + 1);
    assert_eq!(
        &dispatched.information.parameters[..d],
        &parts.hessian.information.parameters[..]
    );
}
