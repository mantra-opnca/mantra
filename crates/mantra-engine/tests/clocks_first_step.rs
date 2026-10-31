//! Issue #303, Stage 8: a solve whose right-hand side reads time starts with a first step chosen
//! inside the solve.
//!
//! The fixture is the newborn's weight loss of the worked example, cut down to its loss term:
//! `dA/dt = -(KM age / T50 + KB exp(G age)) A` from `A0 exp(ETA_A)` at birth, the state starting at
//! birth, `age` read as `time_since` the `BIRTH` marker. At birth the loss rate is only `KB`
//! (`4.82e-7` per hour), so diffsol's first-step estimate, a hundredth of the state's time constant,
//! probed the right-hand side about 20,000 h past birth, where `exp(G age)` overflows; the first
//! step came out near `1e-50` and the joint higher-order solve failed at birth. The closed form is
//! `A = A0 exp(ETA_A) exp(-KM age^2 / (2 T50) - KB (exp(G age) - 1) / G)`, so every derivative in
//! `ETA_A` is `A` itself.

use mantra_data::{compile_event_document, CanonicalEventDocument, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_higher_order_sensitivities,
    simulate_subject_with_second_order_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::math;
use serde_json::json;

const KM: f64 = 0.00199;
const T50: f64 = 46.3;
const KB: f64 = 4.82e-7;
const G: f64 = 0.0448;
const A0: f64 = 3.61;
const BIRTH: f64 = -80.0;
const ETA: [f64; 1] = [0.1];

fn age() -> serde_json::Value {
    json!({"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"},
           "select": "first", "side": "after", "unit": {"symbol": "h"}})
}

fn plan() -> ExecutableModelPlan {
    let parameter = |id: &str, value: f64, unit: &str, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": unit},
               "domain": "positive", "role": role})
    };
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let loss = json!({"op": "add", "args": [
        {"op": "multiply", "args": [fixed("KM"),
            {"op": "divide", "numerator": age(), "denominator": fixed("T50")}]},
        {"op": "multiply", "args": [fixed("KB"),
            {"op": "exp", "arg": {"op": "multiply", "args": [fixed("G"), age()]}}]}]});
    let document = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "clocks-first-step",
            "parameters": [
                parameter("KM", KM, "1/h", "structural"), parameter("T50", T50, "h", "structural"),
                parameter("KB", KB, "1/h", "structural"), parameter("G", G, "1/h", "structural"),
                parameter("A0", A0, "mg", "structural"),
                parameter("SIGMA_PROP", 0.1, "1", "residual")],
            "random_effects": [{"id": "IIV", "effects": ["ETA_A"], "covariance": [[0.01]]}],
            "individual_parameters": [{"id": "A0_i", "unit": {"symbol": "mg"},
                "expression": {"op": "multiply", "args": [fixed("A0"),
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_A"}}]}}],
            "components": [{
                "kind": "generic_ode", "id": "W", "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    loss, {"op": "state", "id": "A"}]}}],
                "initial_state": {"A": {"source": "individual", "id": "A0_i"}},
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "state_units": {"A": {"symbol": "mg"}}}],
            "endpoints": [{"id": "DV", "component": "W", "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]},
        "data_bindings": [], "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {}
    });
    load_model_package(document.to_string().as_bytes())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn subject() -> SubjectEvents {
    let mut records = vec![
        json!({"subject": "1", "time": BIRTH, "order": -2, "source_row": 0,
               "kind": "state_start"}),
        json!({"subject": "1", "time": BIRTH, "order": -1, "source_row": 1,
               "kind": "series_event", "series": "BIRTH"}),
    ];
    for (k, age) in [24.0, 48.0, 72.0, 96.0, 120.0, 144.0, 168.0]
        .iter()
        .enumerate()
    {
        records.push(json!({"subject": "1", "time": BIRTH + age, "order": null,
                            "source_row": k + 2, "kind": "observation", "value": 3.0}));
    }
    let document: CanonicalEventDocument = serde_json::from_value(json!({
        "schema_version": "mantra.events/v1alpha5",
        "timeline": {"origin": {"name": "first_dose"}},
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "series": [{"id": "BIRTH", "value": {"type": "marker"},
                    "missingness": {"policy": "forbidden"}}],
        "records": records
    }))
    .unwrap();
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn amount(time: f64) -> f64 {
    let age = time - BIRTH;
    A0 * math::exp(ETA[0])
        * math::exp(-KM * age * age / (2.0 * T50) - KB * (math::exp(G * age) - 1.0) / G)
}

fn assert_close(label: &str, got: f64, exact: f64) {
    let error = (got - exact).abs() / exact.abs();
    assert!(
        error < 1e-6,
        "{label}: {got} against {exact} (relative {error:e})"
    );
}

#[test]
fn every_order_starts_inside_the_solve_where_the_state_barely_moves_at_its_start() {
    let plan = plan();
    let subject = subject();
    let e = plan.fixed_parameter_ids.len();
    let policy = GenericOdeSolverPolicy::default;
    for row in simulate_subject(&plan, &subject, &ETA, policy()).unwrap() {
        assert_close(
            &format!("value at {}", row.time),
            row.prediction,
            amount(row.time),
        );
    }
    for row in simulate_subject_with_sensitivities(&plan, &subject, &ETA, policy()).unwrap() {
        let t = row.prediction.time;
        assert_close(
            &format!("dA/dETA_A at {t}"),
            row.eta_derivatives[0],
            amount(t),
        );
    }
    for row in
        simulate_subject_with_second_order_sensitivities(&plan, &subject, &ETA, policy()).unwrap()
    {
        let t = row.prediction.time;
        assert_close(
            &format!("d2A/dETA_A2 at {t}"),
            row.eta_hessian[0][0],
            amount(t),
        );
    }
    let rows = simulate_subject_with_joint_higher_order_sensitivities(
        &plan,
        &subject,
        &ETA,
        GradingPolicy::Dense,
        policy(),
    )
    .unwrap();
    assert_eq!(rows.len(), 7);
    for row in rows {
        let t = row.prediction.time;
        assert_close(&format!("A at {t}"), row.prediction.prediction, amount(t));
        assert_close(
            &format!("d3A/dETA_A3 at {t}"),
            row.dual.d3[[e, e, e]],
            amount(t),
        );
        assert_close(
            &format!("d4A/dETA_A4 at {t}"),
            row.dual.d4[[e, e, e, e]],
            amount(t),
        );
    }
}
