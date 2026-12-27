//! Issue #326, Stage 8: a closed-form component whose rules its own kernel does not run is compiled
//! as the generic_ode it solves (composition's lowering) and runs every event feature there; the
//! plan says so in a compilation notice. What a kernel runs itself (issue #332) is
//! `model_events_native.rs`; here a dose value the model supplies, which changes nothing, keeps
//! each model lowered. The #194 rescue model, written as a
//! `one_compartment_linear` IV bolus with `V = 1` (its central amount is the concentration) and
//! `CL = k V`, gives the generic_ode fixture's predictions and derivatives.

use mantra_data::{compile_event_document, CanonicalEventDocument};
use mantra_engine::{simulate_subject, simulate_subject_with_second_order_sensitivities};
use mantra_model::{load_model_package, GenericOdeSolverPolicy, GenericOdeTolerances};
use serde_json::{json, Value};

const MODEL: &[u8] = include_bytes!("../../../validation/model_events/fixtures/rescue.model.json");
const EVENTS: &[u8] =
    include_bytes!("../../../validation/model_events/fixtures/rescue.events.json");

fn policy() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: mantra_model::GenericOdeBackendChoice::Integrator,
        tolerances: GenericOdeTolerances {
            rtol: 1e-12,
            atol: 1e-14,
            ..GenericOdeTolerances::default()
        },
        ..GenericOdeSolverPolicy::default()
    }
}

/// Declares a dose value equal to the data's own (a bioavailability of one), which only the
/// integrator's loop runs beside rules.
fn keep_lowered(science: &mut Value) {
    let one = json!({"bioavailability": {"source": "literal", "value": 1.0}});
    let component = &mut science["components"][0];
    if component["dosing"]["mode"] == "routes" {
        component["dosing"]["extravascular"]["dose_values"] = one;
    } else if component.get("routes").is_some() {
        component["routes"]["extravascular"]["dose_values"] = one;
    } else {
        science["dose_values"] = one;
    }
}

fn closed_form() -> Value {
    let mut model: Value = serde_json::from_slice(MODEL).unwrap();
    let science = &mut model["scientific_model"];
    science["components"] = json!([{"kind": "one_compartment_linear", "id": "PK",
                                     "administration": "iv_bolus",
                                     "clearance": "CL_i", "volume": "V_i"}]);
    let individuals = science["individual_parameters"].as_array_mut().unwrap();
    individuals.push(json!({"id": "V_i", "unit": {"symbol": "L"},
                            "expression": {"op": "constant", "value": 1.0}}));
    individuals.push(json!({"id": "CL_i", "unit": {"symbol": "L/h"},
                            "expression": {"op": "multiply", "args": [
                                {"op": "individual", "id": "K_i"},
                                {"op": "individual", "id": "V_i"}]}}));
    science["endpoints"][0]["prediction"] = json!("central_concentration");
    model
}

#[test]
fn a_closed_form_component_with_rules_runs_as_the_generic_ode_it_solves() {
    let reference = load_model_package(MODEL)
        .unwrap()
        .package
        .compile()
        .unwrap();
    let mut authored = closed_form();
    keep_lowered(&mut authored["scientific_model"]);
    let plan = load_model_package(&serde_json::to_vec(&authored).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let notices = plan.compilation_notices();
    assert_eq!(notices.len(), 1, "{notices:?}");
    let notice = serde_json::to_value(&notices[0]).unwrap();
    assert_eq!(notice["code"], "lowered_for_model_events");
    assert_eq!(notice["authored_kind"], "one_compartment_linear");
    let document: CanonicalEventDocument = serde_json::from_slice(EVENTS).unwrap();
    let subject = compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0);
    let eta = [0.1, -0.05];
    let want =
        simulate_subject_with_second_order_sensitivities(&reference, &subject, &eta, policy())
            .unwrap();
    let got =
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &eta, policy()).unwrap();
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(&want) {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * (1.0 + b.abs());
        assert!(close(got.prediction.prediction, want.prediction.prediction));
        for k in 0..2 {
            assert!(close(got.eta_gradient[k], want.eta_gradient[k]), "{k}");
            assert!(
                close(got.eta_hessian[k][k], want.eta_hessian[k][k]),
                "{k}{k}"
            );
        }
    }
    // Without rules the closed form is untouched.
    let mut plain = closed_form();
    plain["scientific_model"]["model_events"] = json!([]);
    let plain = load_model_package(&serde_json::to_vec(&plain).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(plain.compilation_notices().is_empty());
    assert!(simulate_subject(&plain, &subject, &eta, policy()).is_ok());
}

/// Issue #326, Stage 8: for each closed-form kind the lowering writes, a rule that gives a second
/// dose 6.123 h after the state start runs on the lowered generic_ode and matches the closed form
/// itself given that dose as a supplied record (its explicit-table twin), to the integrator's
/// tolerance.
#[test]
fn every_lowered_kind_matches_its_closed_form_given_the_events_as_records() {
    let cases: [(&str, &[u8], &str); 5] = [
        (
            "one_compartment_linear",
            include_bytes!("../../../fixtures/one_compartment_iv_initial_state.model.json"),
            "iv",
        ),
        (
            "one_compartment_michaelis_menten",
            include_bytes!(
                "../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"
            ),
            "iv",
        ),
        (
            "mammillary_linear",
            include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
            "iv",
        ),
        (
            "mammillary_linear (routes)",
            include_bytes!("../../../fixtures/mammillary_multi_route_depot.model.json"),
            "extravascular",
        ),
        (
            "matrix_exponential",
            include_bytes!(
                "../../../fixtures/two_compartment_depot_matrix_exponential_multi_route.model.json"
            ),
            "iv",
        ),
    ];
    for (kind, bytes, administration) in cases {
        let authored: Value = serde_json::from_slice(bytes).unwrap();
        let mut with_rule = authored.clone();
        with_rule["scientific_model"]["model_events"] = json!([{
            "id": "second", "trigger": {"kind": "state_start"},
            "events": [{"delay": {"source": "literal", "value": 6.123}, "unit": {"symbol": "h"},
                        "action": {"kind": "dose", "administration": administration,
                                   "amount": {"source": "literal", "value": 50.0}}}]}]);
        keep_lowered(&mut with_rule["scientific_model"]);
        let lowered = load_model_package(&serde_json::to_vec(&with_rule).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap_or_else(|error| panic!("{kind}: {error}"));
        assert_eq!(
            serde_json::to_value(&lowered.compilation_notices()[0]).unwrap()["code"],
            "lowered_for_model_events",
            "{kind}"
        );
        let closed = load_model_package(bytes)
            .unwrap()
            .package
            .compile()
            .unwrap();
        let mut records = vec![
            json!({"subject": "1", "time": 0.0, "order": 0, "source_row": 0,
                                      "kind": "dose", "administration": administration,
                                      "amount": 100.0}),
        ];
        let mut twin = records.clone();
        twin.push(
            json!({"subject": "1", "time": 6.123, "order": 0, "source_row": 100,
                         "kind": "dose", "administration": administration, "amount": 50.0}),
        );
        for (row, time) in [1.0, 3.0, 5.0, 8.0, 12.0, 18.0, 24.0].iter().enumerate() {
            let observation = json!({"subject": "1", "time": time, "order": 1,
                                     "source_row": row + 1, "kind": "observation", "value": 1.0});
            records.push(observation.clone());
            twin.push(observation);
        }
        let subject_of = |records: Vec<Value>| {
            let document: CanonicalEventDocument = serde_json::from_value(json!({
                "schema_version": "mantra.events/v1alpha5",
                "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                "records": records}))
            .unwrap();
            compile_event_document(&document)
                .unwrap()
                .subjects
                .remove(0)
        };
        let eta = vec![0.05; lowered.eta_dimension()];
        let got = simulate_subject(&lowered, &subject_of(records), &eta, policy())
            .unwrap_or_else(|error| panic!("{kind}: {error}"));
        let want = simulate_subject(&closed, &subject_of(twin), &eta, policy()).unwrap();
        assert_eq!(got.len(), want.len(), "{kind}");
        for (got, want) in got.iter().zip(&want) {
            assert!(
                (got.prediction - want.prediction).abs() <= 1e-8 * (1.0 + want.prediction.abs()),
                "{kind} at {}: {} against the closed form's {}",
                got.time,
                got.prediction,
                want.prediction
            );
        }
    }
}
