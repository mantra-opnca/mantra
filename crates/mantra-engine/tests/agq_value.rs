//! Issue #252, value path: `AdaptiveGaussHermiteContinuous` against independent oracles.
//!
//! - **Exact identity** (normal-normal, dense `Omega`, two endpoints): a `generic_ode` ramp linear
//!   in both random effects with additive-normal residuals makes every subject marginal exactly
//!   Gaussian, so the adaptive grid must equal the closed form `N(m, Z G Z' + S)` for *every* node
//!   count. A mutant that omits the `exp(|x|^2)` correction, scales by `H` instead of `H^-1`, or
//!   drops a normalization constant fails here at `n >= 2`.
//! - **Resolution** (non-Gaussian one-eta model): the error against the independent nested-Simpson
//!   oracle (`mantra-reference`, which shares no algorithm with Golub-Welsch) decreases over
//!   `n = 1, 3, 5, 9`, and `n = 1` is the Laplace value exactly.
//! - Scope refusals, the resource guard, typed node failures that stay in the denominator, and
//!   bitwise thread-count invariance.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{
    evaluate_population_with_approximation, evaluate_population_with_predicted_seed,
    observation_nll, simulate_subject, EvaluationStage, PopulationStatus,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy, ADAPTIVE_GAUSS_HERMITE_NAME,
};
use mantra_reference::marginal_likelihood::{
    reference_gaussian_marginal_loglik, reference_marginal_loglik_1d,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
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

fn policy() -> RuntimePolicy {
    RuntimePolicy {
        eta_tolerance: 1e-11,
        eta_max_iterations: 400,
        ..RuntimePolicy::default()
    }
}

// ---- exact Gaussian: two endpoints, dense Omega ------------------------------------------------

const DOSE: f64 = 10.0;
const R1: f64 = 0.8;
const R2: f64 = -0.4;
const SIG1: f64 = 0.9;
const SIG2: f64 = 0.6;
const OMEGA: [[f64; 2]; 2] = [[0.30, 0.12], [0.12, 0.20]];

fn gaussian_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-exact-gaussian",
            "parameters": [
                {"id": "R1", "value": R1, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "R2", "value": R2, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIG1", "value": SIG1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"},
                {"id": "SIG2", "value": SIG2, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [
                {"id": "IIV", "effects": ["ETA1", "ETA2"], "covariance": [[OMEGA[0][0], OMEGA[0][1]], [OMEGA[1][0], OMEGA[1][1]]]}
            ],
            "individual_parameters": [
                {"id": "r1_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R1"}, {"op": "random_effect", "id": "ETA1"}]}},
                {"id": "r2_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "R2"}, {"op": "random_effect", "id": "ETA2"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central", "Periph"],
                "derivatives": [{"op": "individual", "id": "r1_i"}, {"op": "individual", "id": "r2_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [
                {"id": "DV1", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG1"}},
                {"id": "DV2", "component": "PK", "prediction": {"compartment": {"id": "Periph"}},
                 "likelihood": {"kind": "additive_normal", "sigma_add": "SIG2"}}
            ]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

/// `(time, endpoint index, value)` of one subject's observations.
type Observations = Vec<(f64, usize, f64)>;

fn gaussian_subjects() -> Vec<(String, Observations)> {
    vec![
        (
            "s1".into(),
            vec![
                (1.0, 0, 18.4),
                (3.0, 0, 11.5),
                (1.0, 1, -0.2),
                (3.0, 1, -2.1),
                (6.0, 1, -1.5),
            ],
        ),
        (
            "s2".into(),
            vec![
                (2.0, 0, 13.1),
                (5.0, 0, 15.2),
                (2.0, 1, -1.3),
                (5.0, 1, -3.0),
            ],
        ),
        (
            "s3".into(),
            vec![(1.5, 0, 9.9), (4.0, 1, 0.7), (7.0, 1, -0.1)],
        ),
    ]
}

fn gaussian_population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for (name, observations) in gaussian_subjects() {
        records.push(bolus(&name, DOSE));
        for (row, (time, endpoint, value)) in observations.iter().enumerate() {
            let id = ["DV1", "DV2"][*endpoint];
            records.push(record(
                &name,
                row + 1,
                *time,
                Some(id),
                EventKind::Observation { value: *value },
            ));
        }
    }
    compile_events(&records).unwrap()
}

/// The closed-form population NLL: `y_i ~ N(m_i, Z_i G Z_i' + S_i)`, where record `(t, DV1)` has
/// mean `D + R1 t` and design row `(t, 0)`, and `(t, DV2)` has mean `R2 t` and row `(0, t)`.
fn gaussian_closed_form_nll() -> f64 {
    let mut total = 0.0;
    for (_, observations) in gaussian_subjects() {
        let y: Vec<f64> = observations.iter().map(|o| o.2).collect();
        let mean: Vec<f64> = observations
            .iter()
            .map(|&(t, e, _)| if e == 0 { DOSE + R1 * t } else { R2 * t })
            .collect();
        let residual_variance: Vec<f64> = observations
            .iter()
            .map(|&(_, e, _)| if e == 0 { SIG1 * SIG1 } else { SIG2 * SIG2 })
            .collect();
        let z: Vec<Vec<f64>> = observations
            .iter()
            .map(|&(t, e, _)| if e == 0 { vec![t, 0.0] } else { vec![0.0, t] })
            .collect();
        let g = vec![OMEGA[0].to_vec(), OMEGA[1].to_vec()];
        total -= reference_gaussian_marginal_loglik(&y, &mean, &residual_variance, &z, &g);
    }
    total
}

fn agq(nodes: usize) -> MarginalApproximation {
    MarginalApproximation::from_nodes(nodes).unwrap()
}

#[test]
fn exact_gaussian_marginal_matches_closed_form_for_every_node_count() {
    let plan = gaussian_plan();
    let population = gaussian_population();
    let exact = gaussian_closed_form_nll();
    for nodes in [1usize, 2, 3, 5, 7] {
        let evaluation = evaluate_population_with_approximation(
            &plan,
            &population,
            &policy(),
            agq(nodes),
            None,
            None,
        )
        .unwrap();
        let objective = evaluation.objective.unwrap();
        assert!(
            (objective - exact).abs() < 1e-7 * exact.abs().max(1.0),
            "n={nodes}: {objective} vs closed form {exact}"
        );
        if nodes == 1 {
            assert_eq!(evaluation.objective_name, "LaplaceContinuous");
            assert!(evaluation.marginal_approximation.is_none());
        } else {
            assert_eq!(evaluation.objective_name, ADAPTIVE_GAUSS_HERMITE_NAME);
            let declaration = evaluation.marginal_approximation.as_ref().unwrap();
            assert_eq!(declaration.nodes_per_dimension, nodes);
            assert_eq!(declaration.random_effect_dimension, 2);
            assert_eq!(declaration.nodes_per_subject, nodes * nodes);
            for subject in &evaluation.subjects {
                let quadrature = subject.quadrature.as_ref().unwrap();
                assert_eq!(quadrature.nodes, nodes * nodes);
                // Exactly Gaussian: the grid finds no mass the Laplace value missed.
                assert!(quadrature.log_marginal_gain.abs() < 1e-7, "{quadrature:?}");
            }
        }
    }
}

#[test]
fn one_node_is_byte_identical_to_the_existing_laplace_path() {
    let plan = gaussian_plan();
    let population = gaussian_population();
    let existing =
        evaluate_population_with_predicted_seed(&plan, &population, &policy(), None, None, None)
            .unwrap();
    let resolved = evaluate_population_with_approximation(
        &plan,
        &population,
        &policy(),
        MarginalApproximation::from_nodes(1).unwrap(),
        None,
        None,
    )
    .unwrap();
    assert_eq!(existing, resolved);
    assert_eq!(
        serde_json::to_string(&existing).unwrap(),
        serde_json::to_string(&resolved).unwrap()
    );
}

// ---- non-Gaussian one-eta model: resolution against the independent Simpson oracle ------------

const KE: f64 = 0.25;
const NG_OMEGA: f64 = 1.0;
const NG_SIGMA: f64 = 25.0;

fn non_gaussian_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-non-gaussian",
            "parameters": [
                {"id": "KE", "value": KE, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": NG_SIGMA, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[NG_OMEGA]]}],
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

/// Sparse, noisy, late samples: a skewed, weakly identified posterior where Laplace visibly errs.
fn non_gaussian_population() -> SegmentedPopulation {
    let data: [(&str, [(f64, f64); 2]); 3] = [
        ("a", [(2.0, 55.0), (9.0, 22.0)]),
        ("b", [(3.0, 38.0), (12.0, 3.0)]),
        ("c", [(1.5, 70.0), (6.0, 24.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in data {
        records.push(bolus(name, 100.0));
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

fn oracle_nll(plan: &ExecutableModelPlan, population: &SegmentedPopulation) -> f64 {
    let mut total = 0.0;
    for subject in &population.subjects {
        let data_nll = |eta: f64| -> f64 {
            simulate_subject(plan, subject, &[eta], GenericOdeSolverPolicy::default())
                .and_then(|predictions| observation_nll(&predictions, plan.primary_residual()))
                .unwrap_or(f64::INFINITY)
        };
        total -= reference_marginal_loglik_1d(data_nll, NG_OMEGA.sqrt(), 9.0, 600);
    }
    total
}

#[test]
fn non_gaussian_error_decreases_with_node_count_against_the_simpson_oracle() {
    let plan = non_gaussian_plan();
    let population = non_gaussian_population();
    let oracle = oracle_nll(&plan, &population);
    let mut errors = Vec::new();
    for nodes in [1usize, 3, 5, 9, 15] {
        let evaluation = evaluate_population_with_approximation(
            &plan,
            &population,
            &policy(),
            agq(nodes),
            None,
            None,
        )
        .unwrap();
        errors.push((nodes, (evaluation.objective.unwrap() - oracle).abs()));
    }
    // The control: the one-node approximation visibly errs on this data, or the ladder proves nothing.
    assert!(
        errors[0].1 > 5e-3,
        "Laplace error too small to discriminate: {errors:?}"
    );
    for pair in errors.windows(2) {
        assert!(
            pair[1].1 < pair[0].1,
            "error must fall as nodes grow: {errors:?}"
        );
    }
    assert!(
        errors[3].1 < 1e-3 * errors[0].1.max(1.0),
        "n=9 should be near-converged: {errors:?}"
    );
}

#[test]
fn grid_byproducts_report_the_resolution_they_measure() {
    let plan = non_gaussian_plan();
    let population = non_gaussian_population();
    let shell_mean = |nodes: usize| {
        let evaluation = evaluate_population_with_approximation(
            &plan,
            &population,
            &policy(),
            agq(nodes),
            None,
            None,
        )
        .unwrap();
        let mut total = 0.0;
        for subject in &evaluation.subjects {
            let quadrature = subject.quadrature.as_ref().unwrap();
            // The byproducts are consistent with the subject's own reported terms.
            assert!(
                (quadrature.laplace_nll - quadrature.log_marginal_gain - subject.laplace_nll).abs()
                    < 1e-12
            );
            assert!(
                quadrature.effective_nodes >= 1.0 && quadrature.effective_nodes <= nodes as f64
            );
            let shell = quadrature.outer_shell_mass.unwrap();
            assert!((0.0..=1.0).contains(&shell));
            total += shell;
        }
        total / evaluation.subjects.len() as f64
    };
    // Mass on the outermost nodes is the grid truncating the posterior: it must fall as the grid
    // grows, and a 3-node grid on this weakly identified posterior must visibly truncate it.
    let (coarse, medium, fine) = (shell_mean(3), shell_mean(7), shell_mean(15));
    assert!(coarse > 0.05, "n=3 shell mass {coarse}");
    assert!(coarse > medium && medium > fine, "{coarse} {medium} {fine}");
    assert!(
        fine < 0.1 * medium,
        "n=15 shell mass {fine} vs n=7 {medium}"
    );
    // `n <= 2` has no interior, so there is no meaningful shell.
    let evaluation =
        evaluate_population_with_approximation(&plan, &population, &policy(), agq(2), None, None)
            .unwrap();
    assert!(evaluation.subjects[0]
        .quadrature
        .as_ref()
        .unwrap()
        .outer_shell_mass
        .is_none());
}

// ---- refusals, guard, typed failures, determinism ----------------------------------------------

#[test]
fn resource_guard_refuses_with_requested_and_permitted_sizes_and_never_reduces_n() {
    let plan = gaussian_plan();
    let tight = RuntimePolicy {
        max_quadrature_points_per_subject: 8,
        ..policy()
    };
    let error = evaluate_population_with_approximation(
        &plan,
        &gaussian_population(),
        &tight,
        agq(3),
        None,
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("3^2 = 9") && error.contains("= 8"),
        "{error}"
    );
}

#[test]
fn unsupported_scopes_are_explicit_errors_never_one_node_fallbacks() {
    let plan = gaussian_plan();
    let population = gaussian_population();
    let shrink = RuntimePolicy {
        unidentifiable_eta_policy: mantra_model::UnidentifiableEtaPolicy::ShrinkToPriorMean,
        ..policy()
    };
    let error =
        evaluate_population_with_approximation(&plan, &population, &shrink, agq(3), None, None)
            .unwrap_err()
            .to_string();
    assert!(error.contains("unidentifiable_eta_policy"), "{error}");

    for fixture in [
        "one_compartment_oral_iov_formulation.model.json",
        "one_compartment_oral_bounded_iov.model.json",
        "one_compartment_iv_bolus_group_iov.model.json",
    ] {
        let bytes = std::fs::read(format!(
            "{}/../../fixtures/{fixture}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let hierarchical_plan = load_model_package(&bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let error = evaluate_population_with_approximation(
            &hierarchical_plan,
            &population,
            &policy(),
            agq(3),
            None,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("unsupported feature"),
            "{fixture} must be an explicit unsupported-scope error, got: {error}"
        );
    }
}

/// A log-normal endpoint rejects a non-positive prediction. The ramp is positive at the mode and
/// negative at the far node of a weakly identified, wide-prior subject, so the failure is *at a
/// quadrature node*, typed with the node's coordinates, and the subject stays in the denominator.
fn node_failure_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-node-failure",
            "parameters": [
                {"id": "RATE", "value": -0.3, "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIGLOG", "value": 0.5, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA"], "covariance": [[0.5]]}],
            "individual_parameters": [
                {"id": "rate_i", "unit": {"symbol": "1"}, "expression": {"op": "add", "args": [
                    {"op": "fixed", "id": "RATE"}, {"op": "random_effect", "id": "ETA"}]}}
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "individual", "id": "rate_i"}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}
            }],
            "endpoints": [{"id": "DV", "component": "PK",
                           "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "log_normal", "sigma_log": "SIGLOG"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    }))
}

fn node_failure_population() -> SegmentedPopulation {
    let mut records = Vec::new();
    for name in ["ok1", "ok2"] {
        records.push(bolus(name, 5.0));
        records.push(record(
            name,
            1,
            10.0,
            Some("DV"),
            EventKind::Observation { value: 2.0 },
        ));
    }
    compile_events(&records).unwrap()
}

#[test]
fn a_failed_node_is_typed_with_coordinates_and_stays_in_the_denominator() {
    let plan = node_failure_plan();
    let population = node_failure_population();
    let captured = RuntimePolicy {
        capture_subject_failures: true,
        ..policy()
    };
    // n = 1 is the Laplace path and evaluates both subjects fine.
    let laplace =
        evaluate_population_with_approximation(&plan, &population, &captured, agq(1), None, None)
            .unwrap();
    assert_eq!(laplace.failures.len(), 0);

    let evaluation =
        evaluate_population_with_approximation(&plan, &population, &captured, agq(9), None, None)
            .unwrap();
    assert_eq!(evaluation.total_subjects, 2);
    assert_eq!(evaluation.failures.len() + evaluation.subjects.len(), 2);
    assert!(
        !evaluation.failures.is_empty(),
        "the wide grid must reach a non-positive prediction"
    );
    for failure in &evaluation.failures {
        assert_eq!(failure.stage, EvaluationStage::QuadratureNode);
        let state = failure.partial_state.as_ref().unwrap();
        assert_eq!(state.eta.len(), 1, "node coordinates are retained");
        assert!(state.iteration < 9, "node ordinal is retained");
    }
    let declaration = evaluation.marginal_approximation.as_ref().unwrap();
    assert_eq!(declaration.failed_subjects.len(), evaluation.failures.len());
    assert!(matches!(
        evaluation.status,
        PopulationStatus::PartialSuccess | PopulationStatus::Failed
    ));
    // Without capture, the first failing subject in canonical order is named, not skipped.
    let error =
        evaluate_population_with_approximation(&plan, &population, &policy(), agq(9), None, None)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("QuadratureNode") && error.contains("ok1"),
        "{error}"
    );
}

#[test]
fn objective_is_bitwise_identical_across_thread_counts() {
    let plan = non_gaussian_plan();
    let population = non_gaussian_population();
    let run = |threads: usize| {
        let policy = RuntimePolicy {
            num_threads: Some(threads),
            ..policy()
        };
        evaluate_population_with_approximation(&plan, &population, &policy, agq(7), None, None)
            .unwrap()
    };
    let one = run(1);
    for threads in [2, 4] {
        let other = run(threads);
        assert_eq!(
            one.objective.unwrap().to_bits(),
            other.objective.unwrap().to_bits()
        );
        assert_eq!(
            serde_json::to_string(&one).unwrap(),
            serde_json::to_string(&other).unwrap()
        );
    }
}

// `q = 0` has no engine-level case: the compiler requires exactly one subject-level random-effect
// block ("the initial executable subset requires exactly one subject-level random-effect block"),
// so a plan can never reach `evaluate_subject_agq` with an empty eta. The grid-level contract (one
// effective point for every `n`, weight 1) is tested in `mantra_model::quadrature`.
