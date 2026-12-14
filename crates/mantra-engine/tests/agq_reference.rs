//! Issue #252: production `AdaptiveGaussHermiteContinuous` against the algorithmically independent
//! reference (`mantra_reference::agq`).
//!
//! The reference takes `Q(eta)` as a closure (the engine's own `conditional_nll`, so both sides
//! score the same model) and rebuilds the rest: it re-solves the conditional mode by finite-
//! difference Newton, forms its own finite-difference Hessian, generates its own Hermite rule by
//! Newton on the recurrence, and sums the grid with a plain two-pass log-sum-exp. Production reads
//! exact jets and uses Golub-Welsch, so agreement is not an artifact of a shared algorithm.
//!
//! The reference's deliberately wrong variants (no `exp(|x|^2)` correction, `H` for `H^-1`, a
//! dropped normalization constant, pruning by raw Hermite weight) each disagree with production by
//! far more than the agreement tolerance, so a production implementation with one of those errors
//! would fail this test.

use mantra_data::{
    compile_events, DoseAdministration, EventKind, EventRecord, SegmentedPopulation,
};
use mantra_engine::{conditional_nll, evaluate_population_with_approximation};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, MarginalApproximation,
    RuntimePolicy,
};
use mantra_reference::agq::{reference_agq_nll, Variant};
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

fn dose(subject: &str, amount: f64) -> EventRecord {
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

// ---- fixtures: dense Omega + two endpoints (+ censoring), generic_ode, skewed 1-D ---------------

fn two_effect_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-ref-two-effect",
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

type Rows<'a> = &'a [(f64, &'a str, f64)];

fn two_effect_population(with_censoring: bool) -> SegmentedPopulation {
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
        records.push(dose(name, 100.0));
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
    if with_censoring {
        records.push(record(
            "c",
            40,
            16.0,
            Some("PARENT"),
            EventKind::left_censored(6.0),
        ));
        records.push(record(
            "c",
            41,
            18.0,
            Some("METABOLITE"),
            EventKind::MissingObservation,
        ));
    }
    compile_events(&records).unwrap()
}

fn ode_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-ref-generic-ode",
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
        records.push(dose(name, 40.0));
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

fn skewed_plan() -> ExecutableModelPlan {
    compile(&json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "agq-ref-skewed",
            "parameters": [
                {"id": "KE", "value": 0.25, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA", "value": 25.0, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KE"], "covariance": [[1.0]]}],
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

fn skewed_population() -> SegmentedPopulation {
    let data: [(&str, &[(f64, f64)]); 3] = [
        ("a", &[(2.0, 55.0), (9.0, 22.0)]),
        ("b", &[(3.0, 38.0), (12.0, 3.0)]),
        ("c", &[(1.5, 70.0), (6.0, 24.0)]),
    ];
    let mut records = Vec::new();
    for (name, observations) in data {
        records.push(dose(name, 100.0));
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

/// `(production per-subject marginal, reference per-subject marginal)` for every subject.
fn compare(
    plan: &ExecutableModelPlan,
    population: &SegmentedPopulation,
    nodes: usize,
    variant: Variant,
) -> Vec<(f64, f64)> {
    let production = evaluate_population_with_approximation(
        plan,
        population,
        &policy(),
        MarginalApproximation::from_nodes(nodes).unwrap(),
        None,
        None,
    )
    .unwrap();
    let q_dimension = plan.eta_dimension();
    production
        .subjects
        .iter()
        .map(|subject_evaluation| {
            let subject = population
                .subjects
                .iter()
                .find(|s| s.subject == subject_evaluation.subject)
                .unwrap();
            let q = |eta: &[f64]| -> f64 {
                conditional_nll(plan, subject, eta, GenericOdeSolverPolicy::default())
                    .unwrap_or(f64::INFINITY)
            };
            let reference = reference_agq_nll(&q, &vec![0.0; q_dimension], nodes, variant)
                .unwrap_or_else(|| {
                    let (gradient, _) = mantra_reference::agq::fd_gradient_hessian(&q, &vec![0.0; q_dimension], 1e-4);
                    panic!("the reference mode search did not converge for subject {:?}; fd gradient at 0 = {gradient:?}", subject.subject)
                });
            (subject_evaluation.laplace_nll, reference.nll)
        })
        .collect()
}

fn fixtures() -> Vec<(&'static str, ExecutableModelPlan, SegmentedPopulation)> {
    vec![
        ("skewed 1-D", skewed_plan(), skewed_population()),
        (
            "dense Omega, two endpoints",
            two_effect_plan(),
            two_effect_population(false),
        ),
        (
            "dense Omega, two endpoints, censored + missing",
            two_effect_plan(),
            two_effect_population(true),
        ),
        ("generic_ode, dense Omega", ode_plan(), ode_population()),
    ]
}

#[test]
fn production_agrees_with_the_independent_reference_at_every_node_count() {
    for (name, plan, population) in fixtures() {
        for nodes in [2usize, 3, 5, 7] {
            for (index, (production, reference)) in
                compare(&plan, &population, nodes, Variant::Correct)
                    .iter()
                    .enumerate()
            {
                assert!(
                    (production - reference).abs() < 2e-5 * reference.abs().max(1.0),
                    "{name} n={nodes} subject {index}: production {production} vs reference {reference}"
                );
            }
        }
    }
}

#[test]
fn each_plausible_implementation_error_is_far_from_production() {
    for (name, plan, population) in fixtures() {
        let nodes = 5;
        for variant in [
            Variant::OmitGaussianCorrection,
            Variant::ScaleByHessian,
            Variant::DropNormalization,
            Variant::PruneByRawWeight(0.05),
        ] {
            let gaps: Vec<f64> = compare(&plan, &population, nodes, variant)
                .iter()
                .map(|(production, wrong)| (production - wrong).abs())
                .collect();
            let worst = gaps.iter().cloned().fold(0.0_f64, f64::max);
            assert!(
                worst > 1e-3,
                "{name}: {variant:?} is within {worst} of production, so a production \
                 implementation with that error would not be caught (gaps {gaps:?})"
            );
        }
    }
}

/// The production rule against the reference's (Newton on the Hermite polynomials, the weight from
/// its closed form) at every order class the grid accepts, each weight relative to itself: the
/// grid multiplies an outer one by `exp(x^2)`, so an absolute agreement there is no agreement.
#[test]
fn the_rule_is_the_references_to_relative_accuracy_at_every_weight() {
    for order in [3, 15, 30, 45, 60, 80, mantra_model::MAX_NODES_PER_DIMENSION] {
        let production = mantra_model::gauss_hermite::nodes_and_weights(order).unwrap();
        for (ours, (node, weight)) in production
            .iter()
            .zip(mantra_reference::agq::hermite_rule(order))
        {
            assert!((ours.node - node).abs() < 1e-12, "order {order}");
            assert!(
                (ours.weight / weight - 1.0).abs() < 1e-6,
                "order {order} at {node}: {} against {weight}",
                ours.weight
            );
        }
    }
}
