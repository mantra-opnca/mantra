//! Issue #252 follow-up: scopes the first release rejected and that are now integrated by the
//! adaptive Gauss-Hermite objective: `iov_lumped` (a masked flat eta vector), a free `sigma` leaf, and
//! `unidentifiable_eta_policy = strict_error`.
//!
//! Each lift is held to the same four gates as the plain path: the one-node objective *is* the
//! Laplace closure, the exact gradient and Hessian match finite differences of the same finite-`n`
//! objective, the objective matches the independent reference (own Hermite rule, own mode, own
//! Hessian, fed only the production conditional density), and a wrong reference fails.

use mantra_data::{
    compile_event_document, compile_events, load_event_document, DoseAdministration, EventKind,
    EventRecord, SegmentedPopulation,
};
use mantra_engine::{conditional_nll, evaluate_population_with_approximation, SubjectErrorKind};
use mantra_information::{
    population_agq_nll_gradient_cached, population_agq_nll_observed_hessian_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy, UnidentifiableEtaPolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn fixture(name: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    fixture_in(&root, name, name)
}

fn fixture_in(root: &str, model: &str, events: &str) -> (ExecutableModelPlan, SegmentedPopulation) {
    let model = load_model_package(&std::fs::read(format!("{root}/{model}.model.json")).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let events =
        load_event_document(&std::fs::read(format!("{root}/{events}.events.json")).unwrap())
            .unwrap();
    (model, compile_event_document(&events.document).unwrap())
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky]` -> a perturbed plan. The covariance
/// dimension is the *free* covariance (an `iov_lumped` model's `same` ties collapse five etas to a
/// 3 x 3 chart), scattered back through `expand_omega_like`, not the eta dimension.
fn plan_at(base: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let q = base.omega_free_dimension();
    let (fixed, rest) = theta.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let plan = base
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    let free = SpdPoint::from_coordinates(q, omega)
        .unwrap()
        .matrix()
        .clone();
    plan.with_omega(&base.expand_omega_like(&free)).unwrap()
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta.extend(
        base.free_omega_chart_point()
            .unwrap()
            .coordinates()
            .unwrap(),
    );
    theta
}

fn objective(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: usize,
) -> f64 {
    evaluate_population_with_approximation(
        plan,
        population,
        policy,
        MarginalApproximation::from_nodes(nodes).unwrap(),
        None,
        None,
    )
    .unwrap()
    .objective
    .unwrap()
}

fn gradient(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: usize,
) -> Vec<f64> {
    population_agq_nll_gradient_cached(plan, population, policy, nodes, None)
        .unwrap()
        .gradient
        .gradient
        .values
}

fn fd_gradient(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    policy: &RuntimePolicy,
    nodes: usize,
    h: f64,
) -> Vec<f64> {
    let theta = theta_of(base);
    (0..theta.len())
        .map(|i| {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            (objective(&plan_at(base, &plus), population, policy, nodes)
                - objective(&plan_at(base, &minus), population, policy, nodes))
                / (2.0 * h)
        })
        .collect()
}

fn assert_vectors(analytic: &[f64], reference: &[f64], tolerance: f64, label: &str) {
    assert_eq!(analytic.len(), reference.len(), "{label}");
    for (i, (a, f)) in analytic.iter().zip(reference).enumerate() {
        assert!(
            (a - f).abs() <= tolerance * f.abs().max(1.0),
            "{label}[{i}]: analytic {a} vs reference {f}"
        );
    }
}

/// The independent reference total: its own Hermite rule, mode search and Hessian, fed only the
/// production conditional negative log density.
fn reference_total(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> f64 {
    population
        .subjects
        .iter()
        .map(|subject| {
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(plan, subject, eta, GenericOdeSolverPolicy::default())
                    .unwrap_or(f64::INFINITY)
            };
            reference_agq_nll(&q, &vec![0.0; plan.eta_dimension()], nodes, variant)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

// ---- iov_lumped ---------------------------------------------------------------------------------

#[test]
fn iov_lumped_one_node_is_the_laplace_closure_gradient() {
    let (plan, population) = fixture("one_compartment_oral_iov_lumped");
    assert!(!plan.iov_lumped.is_empty());
    let agq = population_agq_nll_gradient_cached(&plan, &population, &policy(), 1, None).unwrap();
    let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    assert_eq!(
        agq.gradient.gradient.parameters,
        laplace.gradient.parameters
    );
    assert_vectors(
        &agq.gradient.gradient.values,
        &laplace.gradient.values,
        1e-8,
        "n=1 vs Laplace closure",
    );
}

#[test]
fn iov_lumped_gradient_matches_finite_differences_of_the_objective() {
    let (plan, population) = fixture("one_compartment_oral_iov_lumped");
    for nodes in [3, 5] {
        let analytic = gradient(&plan, &population, &policy(), nodes);
        let fd = fd_gradient(&plan, &population, &policy(), nodes, 1e-5);
        assert_vectors(&analytic, &fd, 2e-5, &format!("iov_lumped n={nodes}"));
    }
}

#[test]
fn iov_lumped_hessian_matches_finite_differences_of_the_gradient() {
    let (plan, population) = fixture("one_compartment_oral_iov_lumped");
    let nodes = 3;
    let analytic =
        population_agq_nll_observed_hessian_cached(&plan, &population, &policy(), nodes, None)
            .unwrap()
            .hessian
            .unwrap()
            .information
            .values;
    let theta = theta_of(&plan);
    let h = 1e-4;
    for j in 0..theta.len() {
        let (mut plus, mut minus) = (theta.clone(), theta.clone());
        plus[j] += h;
        minus[j] -= h;
        let gp = gradient(&plan_at(&plan, &plus), &population, &policy(), nodes);
        let gm = gradient(&plan_at(&plan, &minus), &population, &policy(), nodes);
        for i in 0..theta.len() {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            let scale = fd.abs().max(1.0);
            assert!(
                (analytic[i][j] - fd).abs() <= 5e-4 * scale,
                "iov_lumped hessian[{i}][{j}] analytic {} vs finite difference {fd}",
                analytic[i][j]
            );
        }
    }
}

#[test]
fn iov_lumped_objective_matches_the_independent_reference_and_wrong_references_fail() {
    let (plan, population) = fixture("one_compartment_oral_iov_lumped");
    for nodes in [1, 3, 5] {
        let production = objective(&plan, &population, &policy(), nodes);
        let reference = reference_total(&plan, &population, nodes, Variant::Correct);
        assert!(
            (production - reference).abs() <= 1e-6 * production.abs().max(1.0),
            "n={nodes}: production {production} vs independent reference {reference}"
        );
    }
    let production = objective(&plan, &population, &policy(), 5);
    for variant in [Variant::OmitGaussianCorrection, Variant::DropNormalization] {
        let wrong = reference_total(&plan, &population, 5, variant);
        assert!(
            (production - wrong).abs() > 1e-2,
            "{variant:?} must be far from production ({production} vs {wrong})"
        );
    }
}

// ---- strict_error -------------------------------------------------------------------------------

fn one_eta_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-strict",
            "parameters": [
                {"id": "KE", "value": 0.2, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 4.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[0.4]]}],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Central"], "transfers": [],
                "eliminations": [{"compartment": "Central", "rate": "ke"}],
                "dose_compartment": "Central"
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn bolus(subject: &str) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId(subject.into()),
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
    }
}

fn observation(subject: &str, row: usize, time: f64, value: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: Some(SemanticId("DV".into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event: EventKind::Observation { value },
    }
}

/// Two subjects with observations and one that is dosed but never observed: its eta is exactly
/// unidentifiable, which `strict_error` must report as a typed subject failure.
fn strict_population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for (name, rows) in [
        ("a", [(2.0, 61.0), (8.0, 24.0)]),
        ("b", [(1.5, 70.0), (6.0, 21.0)]),
    ] {
        records.push(bolus(name));
        for (row, (time, value)) in rows.iter().enumerate() {
            records.push(observation(name, row + 1, *time, *value));
        }
    }
    records.push(bolus("ghost"));
    compile_events(&records).unwrap()
}

#[test]
fn strict_error_values_gradients_and_failures_are_one_consistent_objective() {
    let plan = one_eta_plan();
    let population = strict_population();
    let strict = RuntimePolicy {
        unidentifiable_eta_policy: UnidentifiableEtaPolicy::StrictError,
        capture_subject_failures: true,
        ..policy()
    };
    let nodes = 5;
    let evaluation = evaluate_population_with_approximation(
        &plan,
        &population,
        &strict,
        MarginalApproximation::from_nodes(nodes).unwrap(),
        None,
        None,
    )
    .unwrap();
    // The failure is typed, names the subject, and stays in the report rather than being dropped.
    let failures = &evaluation.failures;
    assert_eq!(failures.len(), 1, "{failures:?}");
    assert_eq!(failures[0].subject.0, "ghost");
    assert_eq!(
        failures[0].error_kind,
        SubjectErrorKind::UnidentifiableRandomEffect
    );
    // The gradient closure fails the same subject, so both sides score the same two subjects.
    let closure =
        population_agq_nll_gradient_cached(&plan, &population, &strict, nodes, None).unwrap();
    let failed = &closure.declaration.failed_subjects;
    assert_eq!(failed, &vec!["ghost".to_string()], "{failed:?}");
    let fd = fd_gradient(&plan, &population, &strict, nodes, 1e-5);
    assert_vectors(
        &closure.gradient.gradient.values,
        &fd,
        2e-5,
        "strict_error gradient",
    );
    // Without the unidentifiable subject strict_error changes nothing: the same objective as ignore.
    let identified: Vec<EventRecord> = {
        let mut records = Vec::new();
        for (name, rows) in [
            ("a", [(2.0, 61.0), (8.0, 24.0)]),
            ("b", [(1.5, 70.0), (6.0, 21.0)]),
        ] {
            records.push(bolus(name));
            for (row, (time, value)) in rows.iter().enumerate() {
                records.push(observation(name, row + 1, *time, *value));
            }
        }
        records
    };
    let identified = compile_events(&identified).unwrap();
    assert_eq!(
        objective(&plan, &identified, &strict, nodes).to_bits(),
        objective(&plan, &identified, &policy(), nodes).to_bits(),
        "strict_error must be a pure gate on an identified population"
    );
    assert_eq!(
        evaluation.objective.unwrap().to_bits(),
        objective(&plan, &identified, &policy(), nodes).to_bits(),
        "the failed subject is excluded from the objective and kept in the failure list"
    );
}

// ---- sigma leaf ---------------------------------------------------------------------------------

/// A `sigma` read outside its own likelihood makes the structural prediction a function of a residual
/// parameter. The plain Laplace chain folds it onto the residual coordinate inside the engine's
/// joint derivative functions, which the adaptive grid calls at every node, so the AGQ gradient and
/// Hessian carry `d(prediction)/d(sigma)` at every node too.
#[test]
fn sigma_leaf_is_differentiated_at_every_node() {
    let root = format!(
        "{}/../../validation/omega_sigma_leaves/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let (plan, population) =
        fixture_in(&root, "sigma_mean_scale_variance_form", "sigma_mean_scale");
    assert!(
        !plan.free_omega_sigma_reads().is_empty(),
        "the fixture must read a sigma outside its likelihood"
    );
    let agq = population_agq_nll_gradient_cached(&plan, &population, &policy(), 1, None).unwrap();
    let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    assert_vectors(
        &agq.gradient.gradient.values,
        &laplace.gradient.values,
        1e-8,
        "sigma leaf n=1 vs Laplace closure",
    );
    for nodes in [1, 3, 5] {
        let analytic = gradient(&plan, &population, &policy(), nodes);
        let fd = fd_gradient(&plan, &population, &policy(), nodes, 1e-5);
        assert_vectors(&analytic, &fd, 2e-5, &format!("sigma leaf n={nodes}"));
    }
}

// ---- omega-cell leaf (issue #97's covariance fold) ---------------------------------------------

fn omega_leaf_fixture() -> (ExecutableModelPlan, SegmentedPopulation) {
    let root = format!(
        "{}/../../validation/omega_sigma_leaves/fixtures",
        env!("CARGO_MANIFEST_DIR")
    );
    let (plan, population) =
        fixture_in(&root, "omega_mean_scale_variance_form", "omega_mean_scale");
    assert!(
        !plan.free_omega_cell_reads().is_empty(),
        "the fixture must read a free omega cell"
    );
    (plan, population)
}

/// An `omega` cell makes the prediction a function of the covariance. The adaptive objective is a
/// smooth scalar of the promoted cell coordinates, so folding its gradient, Hessian and mode
/// sensitivity onto the covariance chart (the same chain rule the Laplace closure uses) must give
/// the derivatives of the same finite-`n` objective.
#[test]
fn omega_cell_fold_gives_the_derivatives_of_the_adaptive_objective() {
    let (plan, population) = omega_leaf_fixture();
    // One node is the Laplace closure's own folded gradient.
    let agq = population_agq_nll_gradient_cached(&plan, &population, &policy(), 1, None).unwrap();
    let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    assert_eq!(
        agq.gradient.gradient.parameters,
        laplace.gradient.parameters
    );
    assert_vectors(
        &agq.gradient.gradient.values,
        &laplace.gradient.values,
        1e-8,
        "omega-cell n=1 vs Laplace closure",
    );
    for nodes in [3, 5] {
        let analytic = gradient(&plan, &population, &policy(), nodes);
        let fd = fd_gradient(&plan, &population, &policy(), nodes, 1e-5);
        assert_vectors(&analytic, &fd, 5e-5, &format!("omega cell n={nodes}"));
    }
}

#[test]
fn omega_cell_fold_hessian_matches_finite_differences_of_the_gradient() {
    let (plan, population) = omega_leaf_fixture();
    let nodes = 3;
    let analytic =
        population_agq_nll_observed_hessian_cached(&plan, &population, &policy(), nodes, None)
            .unwrap()
            .hessian
            .unwrap()
            .information
            .values;
    let theta = theta_of(&plan);
    let h = 1e-4;
    for j in 0..theta.len() {
        let (mut plus, mut minus) = (theta.clone(), theta.clone());
        plus[j] += h;
        minus[j] -= h;
        let gp = gradient(&plan_at(&plan, &plus), &population, &policy(), nodes);
        let gm = gradient(&plan_at(&plan, &minus), &population, &policy(), nodes);
        for i in 0..theta.len() {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            let scale = fd
                .abs()
                .max(analytic[i][i].abs().sqrt() * analytic[j][j].abs().sqrt())
                .max(1.0);
            assert!(
                (analytic[i][j] - fd).abs() <= 5e-4 * scale,
                "omega-cell hessian[{i}][{j}] analytic {} vs finite difference {fd}",
                analytic[i][j]
            );
        }
    }
}

#[test]
fn omega_cell_objective_matches_the_independent_reference() {
    let (plan, population) = omega_leaf_fixture();
    for nodes in [1, 3] {
        let production = objective(&plan, &population, &policy(), nodes);
        let reference = reference_total(&plan, &population, nodes, Variant::Correct);
        assert!(
            (production - reference).abs() <= 1e-6 * production.abs().max(1.0),
            "n={nodes}: production {production} vs independent reference {reference}"
        );
    }
    let production = objective(&plan, &population, &policy(), 3);
    let wrong = reference_total(&plan, &population, 3, Variant::OmitGaussianCorrection);
    assert!((production - wrong).abs() > 1e-2, "{production} vs {wrong}");
}
