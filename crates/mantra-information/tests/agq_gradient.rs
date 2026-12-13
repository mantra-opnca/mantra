//! Issue #252, stage 2: the exact gradient of the adaptive Gauss-Hermite objective.
//!
//! The production gradient (`population_agq_nll_gradient_cached`) is checked against
//!
//! - the existing `LaplaceContinuous` implicit-function-theorem closure at one node (identity),
//! - central finite differences of the *AGQ objective itself* (`evaluate_population_with_approximation`
//!   re-solving the conditional mode at each perturbed `theta`, an independent code path), over
//!   the fixed, residual and `Omega` log-Cholesky coordinates, for a dense two-effect `Omega`,
//!   two endpoints, and a non-Gaussian posterior, at several node counts,
//! - a `generic_ode` kernel (the full second-order jet through an ODE system).
//!
//! The non-Gaussian cases are the ones that discriminate: on an exactly Gaussian posterior the
//! node-motion terms vanish and a frozen-node mutant would pass.

#![allow(clippy::needless_range_loop)]

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::evaluate_population_with_approximation;
use mantra_information::{
    population_agq_nll_gradient_cached,
    population_laplace_nll_implicit_function_theorem_closure_cached,
};
use mantra_manifolds::CovarianceChart;
use mantra_manifolds::SpdPoint;
use mantra_model::{load_model_package, ExecutableModelPlan, MarginalApproximation, RuntimePolicy};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

fn record(
    subject: &str,
    row: usize,
    time: f64,
    endpoint: Option<&str>,
    event: EventKind,
) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId(subject.into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn bolus(subject: &str, amount: f64) -> EventRecord {
    record(
        subject,
        0,
        0.0,
        None,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(amount),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )
}

// ---- fixture: two effects (dense Omega), two endpoints, strongly non-Gaussian posterior ----------
//
// One-compartment IV bolus into `Central`, parent -> `Periph` transfer. Clearance and the
// transfer rate both carry exponential random effects, so the posterior is skewed in both
// directions and correlated through the prior. Sparse data keep it weakly identified.

fn two_effect_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-gradient-two-effect",
            "parameters": [
                {"id": "KE", "value": 0.22, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "K12", "value": 0.35, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "KM", "value": 0.12, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIG_ADD", "value": 6.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIG_PROP", "value": 0.3, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_KE", "ETA_K12"], "covariance": [[0.5, 0.2], [0.2, 0.4]]}
            ],
            "individual_parameters": [
                {"id": "ke", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}},
                {"id": "k12", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "K12"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K12"}}]}},
                {"id": "km", "unit": {"symbol": "1/h"}, "expression": {"op": "fixed", "id": "KM"}}
            ],
            "components": [{
                "kind": "matrix_exponential", "id": "PK", "compartments": ["Parent", "Metabolite"],
                "transfers": [{"from": "Parent", "to": "Metabolite", "rate": "k12"}],
                "eliminations": [
                    {"compartment": "Parent", "rate": "ke"},
                    {"compartment": "Metabolite", "rate": "km"}
                ],
                "dose_compartment": "Parent"
            }],
            "endpoints": [
                {"id": "PARENT", "component": "PK", "prediction": {"compartment": {"id": "Parent"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG_ADD"}},
                {"id": "METABOLITE", "component": "PK", "prediction": {"compartment": {"id": "Metabolite"}},
                 "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn two_effect_population() -> SegmentedPopulation {
    type Rows<'a> = &'a [(f64, &'a str, f64)];
    let data: [(&str, Rows); 3] = [
        (
            "a",
            &[
                (2.0, "PARENT", 61.0),
                (8.0, "PARENT", 24.0),
                (3.0, "METABOLITE", 9.0),
                (10.0, "METABOLITE", 17.0),
            ],
        ),
        (
            "b",
            &[
                (1.5, "PARENT", 70.0),
                (6.0, "METABOLITE", 21.0),
                (14.0, "METABOLITE", 12.0),
            ],
        ),
        (
            "c",
            &[
                (4.0, "PARENT", 33.0),
                (12.0, "PARENT", 8.0),
                (5.0, "METABOLITE", 15.0),
            ],
        ),
    ];
    let mut records = Vec::new();
    for (name, observations) in data {
        records.push(bolus(name, 100.0));
        for (row, (time, endpoint, value)) in observations.iter().enumerate() {
            records.push(record(
                name,
                row + 1,
                *time,
                Some(endpoint),
                EventKind::Observation { value: *value },
            ));
        }
    }
    compile_events(&records).unwrap()
}

/// `theta = [fixed_log; residual_log; omega_log_cholesky]` -> a perturbed plan.
fn plan_at(base: &ExecutableModelPlan, theta: &[f64]) -> ExecutableModelPlan {
    let p = base.fixed_parameter_ids.len();
    let r = base.residual_parameter_count();
    let q = base.eta_dimension();
    let (fixed, rest) = theta.split_at(p);
    let (residual, omega) = rest.split_at(r);
    let plan = base
        .with_fixed_log_coordinates(fixed)
        .unwrap()
        .with_residual_log_coordinates(residual)
        .unwrap();
    let matrix = SpdPoint::from_coordinates(q, omega)
        .unwrap()
        .matrix()
        .clone();
    plan.with_omega(&matrix).unwrap()
}

fn theta_of(base: &ExecutableModelPlan) -> Vec<f64> {
    let mut theta = base.fixed_log_coordinates();
    theta.extend(base.residual_log_coordinates());
    theta.extend(base.omega_chart_point().unwrap().coordinates().unwrap());
    theta
}

fn objective(plan: &ExecutableModelPlan, population: &SegmentedPopulation, nodes: usize) -> f64 {
    evaluate_population_with_approximation(
        plan,
        population,
        &policy(),
        MarginalApproximation::from_nodes(nodes).unwrap(),
        None,
        None,
    )
    .unwrap()
    .objective
    .unwrap()
}

fn fd_gradient(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    h: f64,
) -> Vec<f64> {
    let theta = theta_of(base);
    (0..theta.len())
        .map(|i| {
            let mut plus = theta.clone();
            plus[i] += h;
            let mut minus = theta.clone();
            minus[i] -= h;
            (objective(&plan_at(base, &plus), population, nodes)
                - objective(&plan_at(base, &minus), population, nodes))
                / (2.0 * h)
        })
        .collect()
}

fn assert_gradient_matches(analytic: &[f64], fd: &[f64], tolerance: f64, label: &str) {
    assert_eq!(analytic.len(), fd.len());
    for (i, (a, f)) in analytic.iter().zip(fd).enumerate() {
        assert!(
            (a - f).abs() <= tolerance * f.abs().max(1.0),
            "{label}: gradient[{i}] analytic {a} vs finite difference {f}"
        );
    }
}

#[test]
fn one_node_reproduces_the_laplace_closure_gradient() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let agq = population_agq_nll_gradient_cached(&plan, &population, &policy(), 1, None).unwrap();
    let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    for (i, (a, l)) in agq
        .gradient
        .gradient
        .values
        .iter()
        .zip(&laplace.gradient.values)
        .enumerate()
    {
        assert!(
            (a - l).abs() <= 1e-8 * l.abs().max(1.0),
            "n=1 gradient[{i}]: {a} vs Laplace closure {l}"
        );
    }
    assert_eq!(
        agq.gradient.gradient.parameters,
        laplace.gradient.parameters
    );
}

#[test]
fn gradient_matches_finite_differences_of_the_agq_objective_at_every_node_count() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    for nodes in [3usize, 5, 7] {
        let analytic =
            population_agq_nll_gradient_cached(&plan, &population, &policy(), nodes, None).unwrap();
        let fd = fd_gradient(&plan, &population, nodes, 1e-4);
        assert_gradient_matches(
            &analytic.gradient.gradient.values,
            &fd,
            2e-5,
            &format!("n={nodes}"),
        );
        // The value the gradient differentiates is the value the evaluator reports.
        let value = objective(&plan, &population, nodes);
        assert!(
            (analytic.objective - value).abs() <= 1e-8 * value.abs().max(1.0),
            "n={nodes}: closure objective {} vs evaluator {value}",
            analytic.objective
        );
        assert_eq!(analytic.declaration.nodes_per_subject, nodes * nodes);
    }
}

/// The adaptive nodes move with `theta`. A gradient that holds them fixed (drops `dL` and/or the
/// mode response) is a different function, and on this skewed posterior it must visibly disagree
/// with the finite difference of the objective it claims to differentiate. This is the control
/// that proves the finite-difference test above can see node motion.
#[test]
fn a_gradient_with_frozen_nodes_is_not_the_gradient_of_the_objective() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let nodes = 5;
    let fd = fd_gradient(&plan, &population, nodes, 1e-4);
    let laplace_gradient_at_agq_nodes = {
        // The n = 1 closure is the exact gradient of a *different* objective (Laplace); using it
        // for the n = 5 objective is the "ignore the higher-resolution target" mutant.
        let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
            &plan,
            &population,
            &policy(),
            None,
        )
        .unwrap();
        laplace.gradient.values
    };
    let worst = laplace_gradient_at_agq_nodes
        .iter()
        .zip(&fd)
        .map(|(l, f)| (l - f).abs() / f.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        worst > 1e-3,
        "the Laplace gradient must be distinguishable from the n=5 objective's gradient here (worst relative gap {worst})"
    );
}

#[test]
fn gradient_is_bitwise_identical_across_thread_counts() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        population_agq_nll_gradient_cached(&plan, &population, &policy, 5, None).unwrap()
    };
    let one = run(1);
    for threads in [2, 4] {
        let other = run(threads);
        assert_eq!(one.objective.to_bits(), other.objective.to_bits());
        let bits = |g: &mantra_information::PopulationAgqGradient| -> Vec<u64> {
            g.gradient
                .gradient
                .values
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        assert_eq!(bits(&one), bits(&other));
    }
}

#[test]
fn unsupported_scopes_are_explicit_errors() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let tight = RuntimePolicy {
        max_quadrature_points_per_subject: 8,
        ..policy()
    };
    let error = population_agq_nll_gradient_cached(&plan, &population, &tight, 3, None)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("3^2 = 9"), "{error}");
}

// ---- generic_ode kernel: the same contraction through the ODE second-order jet ------------------

/// `dC/dt = KIN exp(eta_in) - KE exp(eta_ke) C`: zero-order input and first-order loss, both with
/// exponential random effects, so the posterior is skewed in two directions and the system is a
/// genuine ODE (no closed-form kernel is used).
fn ode_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-gradient-generic-ode",
            "parameters": [
                {"id": "KIN", "value": 6.0, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "KE", "value": 0.3, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": 4.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA_IN", "ETA_KE"], "covariance": [[0.35, 0.1], [0.1, 0.3]]}
            ],
            "individual_parameters": [
                {"id": "kin_i", "unit": {"symbol": "1"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KIN"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_IN"}}]}},
                {"id": "ke_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "KE"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_KE"}}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "subtract",
                    "left": {"op": "individual", "id": "kin_i"},
                    "right": {"op": "multiply", "args": [
                        {"op": "individual", "id": "ke_i"}, {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn ode_population() -> SegmentedPopulation {
    let data: [(&str, &[(f64, f64)]); 3] = [
        ("a", &[(1.0, 38.0), (5.0, 30.0), (12.0, 21.0)]),
        ("b", &[(2.0, 45.0), (9.0, 19.0)]),
        ("c", &[(3.0, 29.0), (6.0, 26.0), (14.0, 18.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in data {
        records.push(bolus(name, 40.0));
        for (row, (time, value)) in observations.iter().enumerate() {
            records.push(record(
                name,
                row + 1,
                *time,
                Some("DV"),
                EventKind::Observation { value: *value },
            ));
        }
    }
    compile_events(&records).unwrap()
}

#[test]
fn generic_ode_gradient_matches_finite_differences_and_the_one_node_closure() {
    let plan = ode_plan();
    let population = ode_population();
    let analytic =
        population_agq_nll_gradient_cached(&plan, &population, &policy(), 5, None).unwrap();
    let fd = fd_gradient(&plan, &population, 5, 2e-4);
    // ODE solver tolerance sets the finite-difference noise floor (documented in the evidence).
    assert_gradient_matches(
        &analytic.gradient.gradient.values,
        &fd,
        5e-4,
        "generic_ode n=5",
    );
    let one = population_agq_nll_gradient_cached(&plan, &population, &policy(), 1, None).unwrap();
    let (laplace, _) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    for (i, (a, l)) in one
        .gradient
        .gradient
        .values
        .iter()
        .zip(&laplace.gradient.values)
        .enumerate()
    {
        assert!(
            (a - l).abs() <= 1e-7 * l.abs().max(1.0),
            "generic_ode n=1 gradient[{i}]: {a} vs Laplace closure {l}"
        );
    }
}

#[test]
fn censored_and_missing_records_keep_their_states_at_every_node() {
    let plan = two_effect_plan();
    let mut records = Vec::new();
    for subject in &two_effect_population().subjects {
        records.extend(subject.events.iter().cloned());
    }
    let next_row = records.len() + 10;
    // Subject `c`: a left-censored parent sample, a missing metabolite sample and an excluded one.
    records.push(record(
        "c",
        next_row,
        16.0,
        Some("PARENT"),
        EventKind::left_censored(6.0),
    ));
    records.push(record(
        "c",
        next_row + 1,
        18.0,
        Some("METABOLITE"),
        EventKind::MissingObservation,
    ));
    records.push(record(
        "c",
        next_row + 2,
        20.0,
        Some("PARENT"),
        EventKind::ExcludedObservation {
            value: Some(99.0),
            reason: "sample mix-up".into(),
        },
    ));
    let population = compile_events(&records).unwrap();
    let analytic =
        population_agq_nll_gradient_cached(&plan, &population, &policy(), 5, None).unwrap();
    let fd = fd_gradient(&plan, &population, 5, 1e-4);
    assert_gradient_matches(
        &analytic.gradient.gradient.values,
        &fd,
        5e-5,
        "censored n=5",
    );
    // The censored record is not dropped: removing it changes the objective.
    let without = two_effect_population();
    let with_value = objective(&plan, &population, 5);
    let without_value = objective(&plan, &without, 5);
    assert!(
        (with_value - without_value).abs() > 1e-3,
        "{with_value} vs {without_value}"
    );
}

// ---- stage 3: the exact observed negative Hessian of the same finite-n objective ---------------

use mantra_information::{
    information_decomposition, population_agq_nll_observed_hessian_cached, InformationKind,
};

fn agq_hessian(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
) -> Vec<Vec<f64>> {
    population_agq_nll_observed_hessian_cached(plan, population, &policy(), nodes, None)
        .unwrap()
        .hessian
        .unwrap()
        .information
        .values
}

fn agq_gradient_at(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    theta: &[f64],
    nodes: usize,
) -> Vec<f64> {
    population_agq_nll_gradient_cached(&plan_at(base, theta), population, &policy(), nodes, None)
        .unwrap()
        .gradient
        .gradient
        .values
}

/// Central differences of the analytic AGQ gradient (itself validated against finite differences
/// of the objective above): `H[i][j] ~ (g_i(theta + h e_j) - g_i(theta - h e_j)) / 2h`.
fn fd_hessian_of_gradient(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    h: f64,
) -> Vec<Vec<f64>> {
    let theta = theta_of(base);
    let dim = theta.len();
    let mut out = vec![vec![0.0; dim]; dim];
    for j in 0..dim {
        let mut plus = theta.clone();
        plus[j] += h;
        let mut minus = theta.clone();
        minus[j] -= h;
        let (gp, gm) = (
            agq_gradient_at(base, population, &plus, nodes),
            agq_gradient_at(base, population, &minus, nodes),
        );
        for i in 0..dim {
            out[i][j] = (gp[i] - gm[i]) / (2.0 * h);
        }
    }
    out
}

fn assert_matrix_matches(analytic: &[Vec<f64>], fd: &[Vec<f64>], tolerance: f64, label: &str) {
    for i in 0..analytic.len() {
        for j in 0..analytic.len() {
            // Compare against the larger of the entry and the row/column scale so a genuinely
            // near-zero entry is not held to a relative tolerance of itself.
            let scale = fd[i][j]
                .abs()
                .max(fd[j][j].abs().sqrt() * fd[i][i].abs().sqrt())
                .max(1.0);
            assert!(
                (analytic[i][j] - fd[i][j]).abs() <= tolerance * scale,
                "{label}: hessian[{i}][{j}] analytic {} vs finite difference {}",
                analytic[i][j],
                fd[i][j]
            );
        }
    }
}

#[test]
fn one_node_hessian_reproduces_the_laplace_observed_hessian() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let agq = agq_hessian(&plan, &population, 1);
    let (_, laplace) = population_laplace_nll_implicit_function_theorem_closure_cached(
        &plan,
        &population,
        &policy(),
        None,
    )
    .unwrap();
    for i in 0..agq.len() {
        for j in 0..agq.len() {
            let l = laplace.information.values[i][j];
            assert!(
                (agq[i][j] - l).abs() <= 1e-7 * l.abs().max(1.0),
                "n=1 hessian[{i}][{j}]: {} vs Laplace closure {l}",
                agq[i][j]
            );
        }
    }
}

#[test]
fn hessian_matches_finite_differences_of_the_gradient_at_every_node_count() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    for nodes in [3usize, 5, 7] {
        let analytic = agq_hessian(&plan, &population, nodes);
        let fd = fd_hessian_of_gradient(&plan, &population, nodes, 1e-4);
        assert_matrix_matches(&analytic, &fd, 5e-5, &format!("n={nodes}"));
        for i in 0..analytic.len() {
            for j in 0..i {
                assert_eq!(
                    analytic[i][j].to_bits(),
                    analytic[j][i].to_bits(),
                    "symmetric"
                );
            }
        }
    }
}

/// An independent second check that does not go through the analytic gradient at all: the second
/// central difference of the objective on a few entries (looser, as second differences of a
/// solved-mode objective carry the mode search's noise).
#[test]
fn hessian_matches_second_differences_of_the_objective() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let nodes = 5;
    let analytic = agq_hessian(&plan, &population, nodes);
    let theta = theta_of(&plan);
    let value = |t: &[f64]| objective(&plan_at(&plan, t), &population, nodes);
    let h = 2e-3;
    let dim = theta.len();
    // A fixed effect, a residual scale and an Omega coordinate, diagonal and crossed.
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    for &(i, j) in &[
        (0, 0),
        (0, 1),
        (p, p),
        (0, p),
        (p + r, p + r),
        (0, p + r),
        (p + r, p + r + 1),
    ] {
        assert!(i < dim && j < dim);
        let at = |di: f64, dj: f64| {
            let mut t = theta.clone();
            t[i] += di;
            t[j] += dj;
            value(&t)
        };
        let fd = if i == j {
            (at(h, 0.0) - 2.0 * at(0.0, 0.0) + at(-h, 0.0)) / (h * h)
        } else {
            (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h)
        };
        assert!(
            (analytic[i][j] - fd).abs() <= 2e-3 * fd.abs().max(1.0),
            "second difference [{i}][{j}]: analytic {} vs {fd}",
            analytic[i][j]
        );
    }
}

#[test]
fn generic_ode_hessian_matches_finite_differences_of_the_gradient() {
    let plan = ode_plan();
    let population = ode_population();
    let analytic = agq_hessian(&plan, &population, 5);
    let fd = fd_hessian_of_gradient(&plan, &population, 5, 2e-4);
    assert_matrix_matches(&analytic, &fd, 2e-3, "generic_ode n=5");
}

#[test]
fn the_dispatcher_names_the_kind_with_its_node_count() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let kind = InformationKind::PopulationAgqNllObservedHessian {
        nodes_per_dimension: std::num::NonZeroUsize::new(5).unwrap(),
        grid_factor: Default::default(),
        anchor: Default::default(),
    };
    let decomposition =
        information_decomposition(kind, &plan, &population, &policy(), 1e-4).unwrap();
    assert_eq!(decomposition.information.kind, kind);
    assert!(decomposition
        .information
        .random_effect_treatment
        .contains("5 nodes per dimension"));
    assert_eq!(
        decomposition.information.values,
        agq_hessian(&plan, &population, 5)
    );
    assert_ne!(
        kind,
        InformationKind::PopulationLaplaceNllObservedHessian,
        "an AGQ curvature is never the Laplace one"
    );
    let json = serde_json::to_string(&kind).unwrap();
    assert!(
        json.contains("population_agq_nll_observed_hessian") && json.contains('5'),
        "{json}"
    );
}

#[test]
fn hessian_is_bitwise_identical_across_thread_counts() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        population_agq_nll_observed_hessian_cached(&plan, &population, &policy, 5, None)
            .unwrap()
            .hessian
            .unwrap()
            .information
            .values
    };
    let one = run(1);
    for threads in [2, 4] {
        let other = run(threads);
        for (a, b) in one.iter().flatten().zip(other.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn adaptive_curvature_phase_has_no_agq_analogue() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let excluded = RuntimePolicy {
        logdet_hessian: mantra_model::LogDetHessianModel::Excluded,
        ..policy()
    };
    let error = population_agq_nll_observed_hessian_cached(&plan, &population, &excluded, 3, None)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("exact by definition"), "{error}");
}

// ---- gradient and Hessian against the independent reference's own finite differences ------------
//
// The reference (`mantra_reference::agq`) re-solves the conditional mode by finite-difference
// Newton, builds its own grid and sums it itself; differentiating *its* objective by central
// differences over the population parameters, re-solving the mode at every perturbed point, gives a
// gradient and Hessian that share no algorithm with the production derivative path.

use mantra_engine::conditional_nll;
use mantra_reference::agq::{
    frozen_grid_nll, reference_agq_grid, reference_agq_nll, ReferenceGrid, Variant,
};

fn reference_population_nll(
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
                conditional_nll(
                    plan,
                    subject,
                    eta,
                    mantra_model::GenericOdeSolverPolicy::default(),
                )
                .unwrap_or(f64::INFINITY)
            };
            reference_agq_nll(&q, &vec![0.0; plan.eta_dimension()], nodes, variant)
                .expect("reference mode search converges")
                .nll
        })
        .sum()
}

fn reference_fd_gradient(
    base: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
    h: f64,
) -> Vec<f64> {
    let theta = theta_of(base);
    (0..theta.len())
        .map(|i| {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            (reference_population_nll(&plan_at(base, &plus), population, nodes, variant)
                - reference_population_nll(&plan_at(base, &minus), population, nodes, variant))
                / (2.0 * h)
        })
        .collect()
}

#[test]
fn production_gradient_matches_the_independent_reference_finite_differences() {
    for (label, plan, population, tolerance) in [
        (
            "dense Omega, two endpoints",
            two_effect_plan(),
            two_effect_population(),
            5e-4,
        ),
        (
            "generic_ode, dense Omega",
            ode_plan(),
            ode_population(),
            2e-3,
        ),
    ] {
        for nodes in [3usize, 5] {
            let production =
                population_agq_nll_gradient_cached(&plan, &population, &policy(), nodes, None)
                    .unwrap()
                    .gradient
                    .gradient
                    .values;
            let reference =
                reference_fd_gradient(&plan, &population, nodes, Variant::Correct, 1e-3);
            assert_gradient_matches(
                &production,
                &reference,
                tolerance,
                &format!("{label} n={nodes}"),
            );
        }
    }
}

/// A production gradient with any of these errors would disagree with the correct reference;
/// equivalently, each wrong reference's gradient is far from the production gradient. (A dropped
/// constant has no gradient, so it is distinguished at the value level only.)
#[test]
fn wrong_references_have_gradients_far_from_production() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let nodes = 5;
    let production = population_agq_nll_gradient_cached(&plan, &population, &policy(), nodes, None)
        .unwrap()
        .gradient
        .gradient
        .values;
    for variant in [
        Variant::OmitGaussianCorrection,
        Variant::ScaleByHessian,
        Variant::PruneByRawWeight(0.05),
    ] {
        let wrong = reference_fd_gradient(&plan, &population, nodes, variant, 1e-3);
        let worst = production
            .iter()
            .zip(&wrong)
            .map(|(p, w)| (p - w).abs() / w.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        assert!(worst > 1e-2, "{variant:?}: worst relative gap {worst}");
    }
}

/// Freezing the adaptive nodes at the base point (the grid, its weights and `1/2 ln|H|` held fixed
/// while the parameters move) is a different function; its finite-difference gradient is far from
/// the production gradient of the objective whose nodes do move.
#[test]
fn a_reference_with_frozen_nodes_has_a_gradient_far_from_production() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let nodes = 5;
    let production = population_agq_nll_gradient_cached(&plan, &population, &policy(), nodes, None)
        .unwrap()
        .gradient
        .gradient
        .values;
    let theta = theta_of(&plan);
    // One frozen grid per subject at the base point.
    let grids: Vec<(usize, ReferenceGrid)> = population
        .subjects
        .iter()
        .enumerate()
        .map(|(index, subject)| {
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(
                    &plan,
                    subject,
                    eta,
                    mantra_model::GenericOdeSolverPolicy::default(),
                )
                .unwrap_or(f64::INFINITY)
            };
            (
                index,
                reference_agq_grid(&q, &vec![0.0; plan.eta_dimension()], nodes).unwrap(),
            )
        })
        .collect();
    let frozen_objective = |t: &[f64]| -> f64 {
        let perturbed = plan_at(&plan, t);
        grids
            .iter()
            .map(|(index, grid)| {
                let subject = &population.subjects[*index];
                let q = |eta: &[f64]| -> f64 {
                    conditional_nll(
                        &perturbed,
                        subject,
                        eta,
                        mantra_model::GenericOdeSolverPolicy::default(),
                    )
                    .unwrap_or(f64::INFINITY)
                };
                frozen_grid_nll(grid, &q)
            })
            .sum()
    };
    let h = 1e-3;
    let frozen: Vec<f64> = (0..theta.len())
        .map(|i| {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus[i] += h;
            minus[i] -= h;
            (frozen_objective(&plus) - frozen_objective(&minus)) / (2.0 * h)
        })
        .collect();
    let worst = production
        .iter()
        .zip(&frozen)
        .map(|(p, f)| (p - f).abs() / f.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        worst > 1e-2,
        "the frozen-node gradient must be distinguishable from production (worst gap {worst})"
    );
}

#[test]
fn production_hessian_matches_the_independent_reference_second_differences() {
    let plan = two_effect_plan();
    let population = two_effect_population();
    let nodes = 5;
    let production = agq_hessian(&plan, &population, nodes);
    let theta = theta_of(&plan);
    let h = 2e-3;
    let value = |t: &[f64]| {
        reference_population_nll(&plan_at(&plan, t), &population, nodes, Variant::Correct)
    };
    let centre = value(&theta);
    let scale = production
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let p = plan.fixed_parameter_ids.len();
    let r = plan.residual_parameter_count();
    for &(i, j) in &[
        (0usize, 0usize),
        (0, 1),
        (p, p),
        (0, p),
        (p + r, p + r),
        (0, p + r),
        (p + r, p + r + 1),
    ] {
        let at = |di: f64, dj: f64| {
            let mut t = theta.clone();
            t[i] += di;
            t[j] += dj;
            value(&t)
        };
        let reference = if i == j {
            (at(h, 0.0) - 2.0 * centre + at(-h, 0.0)) / (h * h)
        } else {
            (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h)
        };
        assert!(
            (production[i][j] - reference).abs() <= 5e-3 * scale.max(1.0),
            "[{i}][{j}]: production {} vs reference second difference {reference}",
            production[i][j]
        );
    }
}
