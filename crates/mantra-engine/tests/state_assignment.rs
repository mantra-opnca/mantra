//! Issue #329, slice 3: a reset to a declared state assignment.
//!
//! A two-state linear `generic_ode` (`A' = -K_i A`, `B' = -KB B`) whose assignment `medium` sets
//! `A` to `AS_i = AS exp(ETA_V)` and leaves `B` alone. Expected values are the closed-form solution
//! written here, not any kernel's: a kernel that applied the initial state instead of the
//! assignment, reset `B` too, or dropped `d(AS_i)/d(theta)` fails.

use mantra_data::{compile_events, EventKind, EventRecord};
use mantra_engine::{
    conditional_nll, conditional_nll_adjoint_gradient, conditional_nll_gradient, simulate_subject,
    simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_joint_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
    GradingPolicy, SemanticId,
};
use mantra_types::math;
use mantra_types::SubjectId;
use serde_json::{json, Value};

const CL: f64 = 4.0;
const V: f64 = 20.0;
const AS: f64 = 30.0;
const KB: f64 = 0.3;
const B0: f64 = 5.0;
const DOSE: f64 = 100.0;
const AT: f64 = 2.0;

fn document(assignments: Value) -> Value {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_oral.model.json"
    ))
    .unwrap();
    let scientific = &mut document["scientific_model"];
    let parameters = scientific["parameters"].as_array_mut().unwrap();
    parameters.retain(|p| p["id"] != "Ka");
    parameters.push(json!({"id": "AS", "value": AS, "unit": {"symbol": "mg"},
                           "domain": "positive", "role": "structural"}));
    parameters.push(json!({"id": "KB", "value": KB, "unit": {"symbol": "1/h"},
                           "domain": "positive", "role": "structural"}));
    for id in ["SIGMA_ADD", "SIGMA_PROP"] {
        let mut sigma = parameters.iter().find(|p| p["id"] == id).unwrap().clone();
        sigma["id"] = json!(format!("{id}_B"));
        parameters.push(sigma);
    }
    let individual = scientific["individual_parameters"].as_array_mut().unwrap();
    individual.retain(|p| p["id"] != "Ka_i");
    individual.push(json!({
        "id": "K_i", "unit": {"symbol": "1/h"},
        "expression": {"op": "divide",
                       "numerator": {"op": "individual", "id": "CL_i"},
                       "denominator": {"op": "individual", "id": "V_i"}}
    }));
    individual.push(json!({
        "id": "AS_i", "unit": {"symbol": "mg"},
        "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "AS"},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}
    }));
    let group = &mut scientific["random_effects"][0];
    group["effects"].as_array_mut().unwrap().pop();
    group["covariance"].as_array_mut().unwrap().pop();
    for row in group["covariance"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    let mut component = json!({
        "kind": "generic_ode", "id": "PK", "compartments": ["A", "B"],
        "derivatives": [
            {"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}},
            {"op": "negate", "arg": {"op": "multiply", "args": [
                {"op": "fixed", "id": "KB"}, {"op": "state", "id": "B"}]}}],
        "dosing": {"mode": "direct", "dose_compartment": "A"},
        "initial_state": {"B": {"source": "literal", "value": B0}}
    });
    if !assignments.is_null() {
        component["assignments"] = assignments;
    }
    scientific["components"] = json!([component]);
    let mut endpoint_b = scientific["endpoints"][0].clone();
    scientific["endpoints"][0]["prediction"] = json!({"compartment": {"id": "A"}});
    endpoint_b["id"] = json!("DV_B");
    endpoint_b["prediction"] = json!({"compartment": {"id": "B"}});
    endpoint_b["likelihood"]["sigma_add"] = json!("SIGMA_ADD_B");
    endpoint_b["likelihood"]["sigma_prop"] = json!("SIGMA_PROP_B");
    scientific["endpoints"]
        .as_array_mut()
        .unwrap()
        .push(endpoint_b);
    document
}

fn medium() -> Value {
    json!([{"id": "medium", "values": {"A": {"source": "individual", "id": "AS_i"}}}])
}

fn compile_document(document: &Value) -> Result<ExecutableModelPlan, String> {
    let package = load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|error| error.to_string())?
        .package;
    package.compile().map_err(|error| error.to_string())
}

fn compile(assignments: Value) -> Result<ExecutableModelPlan, String> {
    compile_document(&document(assignments))
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

fn observe(row: usize, time: f64, endpoint: &str, value: f64) -> EventRecord {
    record(row, time, Some(endpoint), EventKind::Observation { value })
}

fn assign(row: usize, time: f64, assignment: &str) -> EventRecord {
    record(
        row,
        time,
        None,
        EventKind::Reset {
            compartments: Vec::new(),
            assignment: Some(assignment.into()),
            steady_state: None,
        },
    )
}

fn records() -> Vec<EventRecord> {
    vec![
        record(
            0,
            0.0,
            None,
            EventKind::Dose {
                administration: mantra_data::DoseAdministration::Iv,
                amount: Some(DOSE),
                rate: None,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        observe(1, 1.0, "DV", 4.0),
        assign(2, AT, "medium"),
        observe(3, 3.0, "DV", 25.0),
        observe(4, 3.0, "DV_B", 2.0),
    ]
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

/// The closed form at `eta = [ETA_CL, ETA_V]`, for the observations of [`records`] in order.
fn expected(eta: [f64; 2]) -> [f64; 3] {
    let k = CL / V * math::exp(eta[0] - eta[1]);
    [
        DOSE * math::exp(-k),
        AS * math::exp(eta[1]) * math::exp(-k * (3.0 - AT)),
        B0 * math::exp(-KB * 3.0),
    ]
}

#[test]
fn an_assignment_sets_its_states_and_leaves_the_others_on_both_backends() {
    let plan = compile(medium()).unwrap();
    let population = compile_events(&records()).unwrap();
    let eta = [0.15, -0.2];
    for (policy, tolerance) in [
        (GenericOdeSolverPolicy::default(), 1e-12),
        (integrator(), 1e-5),
    ] {
        let actual: Vec<f64> = simulate_subject(&plan, &population.subjects[0], &eta, policy)
            .unwrap()
            .into_iter()
            .map(|prediction| prediction.prediction)
            .collect();
        for (actual, want) in actual.iter().zip(expected(eta)) {
            assert!(
                (actual - want).abs() < tolerance * want,
                "{:?}: {actual} vs {want}",
                policy.backend
            );
        }
    }
}

#[test]
fn an_assignment_carries_exact_derivatives_at_every_order() {
    let plan = compile(medium()).unwrap();
    let ids: Vec<&str> = plan
        .fixed_parameter_ids
        .iter()
        .map(|id| id.0.as_str())
        .collect();
    let at = |id: &str| ids.iter().position(|candidate| *candidate == id).unwrap();
    let (cl, v, as_, kb) = (at("CL"), at("V"), at("AS"), at("KB"));
    let p = ids.len();
    let eta = [0.15, -0.2];
    let population = compile_events(&records()).unwrap();
    let subject = &population.subjects[0];
    let a3 = expected(eta)[1];
    let b3 = expected(eta)[2];
    let k = CL / V * math::exp(eta[0] - eta[1]);
    // After the assignment A = AS e^{ETA_V} e^{-k (t - AT)}, so on the log chart
    // dA/dlogCL = dA/dETA_CL = -k (t - AT) A, dA/dlogV = k (t - AT) A, dA/dlogAS = A,
    // dA/dETA_V = A + k (t - AT) A, and KB does not reach it; the dose before it is gone.
    let kt = k * (3.0 - AT);
    let mut want = vec![0.0; p + 2];
    want[cl] = -kt * a3;
    want[v] = kt * a3;
    want[as_] = a3;
    want[kb] = 0.0;
    want[p] = -kt * a3;
    want[p + 1] = a3 + kt * a3;
    for (policy, tolerance) in [
        (GenericOdeSolverPolicy::default(), 1e-9),
        (integrator(), 1e-4),
    ] {
        let first = simulate_subject_with_sensitivities(&plan, subject, &eta, policy).unwrap();
        let flat: Vec<f64> = first[1]
            .fixed_log_derivatives
            .iter()
            .chain(&first[1].eta_derivatives)
            .copied()
            .collect();
        for (actual, want) in flat.iter().zip(&want) {
            assert!(
                (actual - want).abs() < tolerance,
                "{:?} first {actual} vs {want}",
                policy.backend
            );
        }
        // B is untouched by the assignment: only KB reaches it.
        assert!((first[2].fixed_log_derivatives[kb] - (-KB * 3.0 * b3)).abs() < tolerance);
        assert!(first[2].fixed_log_derivatives[as_].abs() < tolerance);
        let joint =
            simulate_subject_with_joint_second_order_sensitivities(&plan, subject, &eta, policy)
                .unwrap()
                .remove(1);
        for (actual, want) in joint.gradient.iter().zip(&want) {
            assert!(
                (actual - want).abs() < tolerance,
                "{:?} second {actual} vs {want}",
                policy.backend
            );
        }
        // Linear in AS on the log chart: d²A/dlogAS² = A, d²A/dlogAS dETA_V = A + k (t-AT) A.
        assert!((joint.hessian[as_][as_] - a3).abs() < tolerance);
        assert!((joint.hessian[as_][p + 1] - (a3 + kt * a3)).abs() < tolerance);
        let higher = simulate_subject_with_joint_higher_order_sensitivities(
            &plan,
            subject,
            &eta,
            GradingPolicy::Dense,
            policy,
        )
        .unwrap()
        .remove(1);
        for (actual, want) in higher.dual.d1.iter().zip(&want) {
            assert!(
                (actual - want).abs() < tolerance,
                "{:?} higher {actual} vs {want}",
                policy.backend
            );
        }
        assert!((higher.dual.d3[[as_, as_, as_]] - a3).abs() < tolerance);
    }
}

#[test]
fn an_assignment_that_reads_the_event_time_is_evaluated_at_the_reset() {
    // AS_i = AS * time / (1 h): the reset at t = AT assigns AT * AS.
    let mut document = document(medium());
    let individual = document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap();
    let as_i = individual.iter_mut().find(|p| p["id"] == "AS_i").unwrap();
    as_i["expression"] = json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "AS"},
        {"op": "divide", "numerator": {"op": "time", "unit": {"symbol": "h"}},
         "denominator": {"op": "fixed", "id": "ONE_H"}}]});
    document["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "ONE_H", "value": 1.0, "unit": {"symbol": "h"},
                     "domain": "positive", "role": "structural"}));
    let plan = compile_document(&document).unwrap();
    let population = compile_events(&records()).unwrap();
    let k = CL / V;
    let want = AS * AT * math::exp(-k * (3.0 - AT));
    for policy in [GenericOdeSolverPolicy::default(), integrator()] {
        let actual = simulate_subject(&plan, &population.subjects[0], &[0.0, 0.0], policy).unwrap();
        assert!(
            (actual[1].prediction - want).abs() < 1e-5 * want,
            "{:?}: {} vs {want}",
            policy.backend,
            actual[1].prediction
        );
    }
}

#[test]
fn an_undeclared_assignment_and_unsupported_paths_are_refused_by_name() {
    let plan = compile(medium()).unwrap();
    let mut events = records();
    events[2] = assign(2, AT, "washout");
    let population = compile_events(&events).unwrap();
    for policy in [GenericOdeSolverPolicy::default(), integrator()] {
        let error = simulate_subject(&plan, &population.subjects[0], &[0.0, 0.0], policy)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("\"washout\"") && error.contains("declared: medium"),
            "{error}"
        );
    }
}

#[test]
fn the_checkpointed_adjoint_crosses_the_assignment() {
    // Issue #329, slice 5: the reset to the assignment opens an adjoint chunk whose start carries
    // the assignment's derivatives; a chunk that restored the declared state, or seeded the
    // assignment as a constant, misses AS_i's ETA_V dependence.
    let plan = compile(medium()).unwrap();
    let population = compile_events(&records()).unwrap();
    let subject = &population.subjects[0];
    let bdf = GenericOdeSolverPolicy {
        first_order: mantra_model::GenericOdeSolverMethod::Bdf,
        ..integrator()
    };
    let eta = [0.15, -0.2];
    let adjoint = conditional_nll_adjoint_gradient(&plan, subject, &eta, bdf).unwrap();
    let (_, dense, _) =
        mantra_engine::conditional_nll_joint_gradient_hessian(&plan, subject, &eta, bdf).unwrap();
    assert_eq!(adjoint.len(), dense.len());
    for (a, d) in adjoint.iter().zip(&dense) {
        assert!(
            (a - d).abs() <= 1e-5 * (1.0 + d.abs()),
            "adjoint {a} against dense {d}"
        );
    }
}

#[test]
fn the_grammar_refuses_a_malformed_assignment() {
    let duplicate = json!([
        {"id": "medium", "values": {"A": {"source": "literal", "value": 1.0}}},
        {"id": "medium", "values": {"B": {"source": "literal", "value": 1.0}}}]);
    let error = compile(duplicate).unwrap_err();
    assert!(error.contains("declared more than once"), "{error}");
    let error = compile(json!([{"id": "medium", "values": {}}])).unwrap_err();
    assert!(error.contains("assigns no state"), "{error}");
    let unknown = json!([{"id": "medium", "values": {"C": {"source": "literal", "value": 1.0}}}]);
    let error = compile(unknown).unwrap_err();
    assert!(
        error.contains("state assignment medium names \"C\""),
        "{error}"
    );
    let negative = json!([{"id": "medium", "values": {"A": {"source": "literal", "value": -1.0}}}]);
    let error = compile(negative).unwrap_err();
    assert!(error.contains("non-negative"), "{error}");

    // A reset may not name compartments beside an assignment.
    let both = EventKind::Reset {
        compartments: vec!["A".into()],
        assignment: Some("medium".into()),
        steady_state: None,
    };
    let error = compile_events(&[record(0, 1.0, None, both)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("may not name compartments too"), "{error}");
}

#[test]
fn a_model_without_assignments_keeps_its_canonical_form_and_hash() {
    let load = |assignments: Value| {
        load_model_package(&serde_json::to_vec(&document(assignments)).unwrap())
            .unwrap()
            .package
    };
    let (without, empty) = (load(Value::Null), load(json!([])));
    assert_eq!(
        without.semantic_hash().unwrap(),
        empty.semantic_hash().unwrap()
    );
    let canonical = serde_json::to_value(&empty).unwrap();
    assert!(canonical["scientific_model"]["components"][0]
        .get("assignments")
        .is_none());
    assert_ne!(
        without.semantic_hash().unwrap(),
        load(medium()).semantic_hash().unwrap()
    );
}

#[test]
fn the_conditional_objective_gradient_crosses_the_assignment() {
    // Central differences of the conditional NLL in eta, against its exact gradient: the records
    // after the assignment read AS_i's ETA_V dependence, so a pass that seeded the assignment as a
    // constant fails here.
    let plan = compile(medium()).unwrap();
    let population = compile_events(&records()).unwrap();
    let subject = &population.subjects[0];
    let eta = [0.15, -0.2];
    for policy in [GenericOdeSolverPolicy::default(), integrator()] {
        let (_, gradient) = conditional_nll_gradient(&plan, subject, &eta, policy).unwrap();
        for j in 0..2 {
            let h = 1e-5;
            let mut up = eta;
            let mut down = eta;
            up[j] += h;
            down[j] -= h;
            let difference = (conditional_nll(&plan, subject, &up, policy).unwrap()
                - conditional_nll(&plan, subject, &down, policy).unwrap())
                / (2.0 * h);
            assert!(
                (gradient[j] - difference).abs() < 1e-5 * (1.0 + difference.abs()),
                "{:?} eta {j}: {} vs {difference}",
                policy.backend,
                gradient[j]
            );
        }
    }
}

/// A state assignment's value is evaluated once, with the subject's constant covariates, so one that
/// reads a covariate that changes within the subject is refused by name when the plan is bound: read
/// by the value's own parameter, or by a parameter that one reads. The same covariate in the dynamics
/// alone, and a constant one in the value, still bind.
#[test]
fn a_value_on_a_changing_covariate_is_refused_when_the_plan_is_bound() {
    // `expressions` replace, or add, individual parameters.
    let bind = |expressions: &[(&str, &str, Value)], changes: bool| {
        let mut document = document(medium());
        let individual = document["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap();
        for (id, unit, expression) in expressions {
            individual.retain(|p| p["id"] != *id);
            individual.push(json!({"id": id, "unit": {"symbol": unit}, "expression": expression}));
        }
        let plan = compile_document(&document).unwrap();
        let declared = json!([{"id": "WT", "missingness": {"policy": "forbidden"},
            "value": {"type": "numeric", "unit": "1", "lower": 0.1, "upper": 10.0}}]);
        let kind = if changes { "series" } else { "covariates" };
        let declarations = serde_json::from_value(json!({kind: declared})).unwrap();
        mantra_engine::covariates::bind_series_backed_covariates(plan, &declarations)
            .map(|_| ())
            .map_err(|error| error.to_string())
    };
    let weight = json!({"op": "covariate", "id": "WT"});
    let scaled = json!({"op": "multiply", "args": [{"op": "fixed", "id": "AS"}, weight]});
    let direct = [("AS_i", "mg", scaled.clone())];
    let through = [
        ("BASE_i", "mg", scaled),
        ("AS_i", "mg", json!({"op": "individual", "id": "BASE_i"})),
    ];
    for value in [&direct[..], &through[..]] {
        let message = bind(value, true).expect_err("accepted");
        assert!(
            message.contains(
                "state assignment medium reads individual parameter AS_i (series-backed covariate"
            ),
            "{message}"
        );
        bind(value, false).unwrap();
    }
    let dynamics = json!({"op": "divide",
        "numerator": {"op": "multiply", "args": [{"op": "individual", "id": "CL_i"}, weight]},
        "denominator": {"op": "individual", "id": "V_i"}});
    bind(&[("K_i", "1/h", dynamics)], true).unwrap();
}
