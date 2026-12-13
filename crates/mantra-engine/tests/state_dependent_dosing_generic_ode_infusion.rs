//! Issue #197: a recorded infusion into a `generic_ode` whose `dose_values` source the dose's
//! amount or bioavailability.
//!
//! The infusion's rate is `F·AMT/duration`, where `F` reads the pre-dose amount, so it depends on
//! the parameters and on the state at the dose; with only a rate recorded and the amount sourced
//! by the model, the infusion also stops at a time that moves (`amount/rate`). Before issue #197 a
//! `generic_ode` refused both on either backend. It now runs them as a constant input level of the
//! right-hand side (the integrator) or as the linear loop's own infusion (the matrix exponential
//! of a component proved affine), and both are held here to the analytical one-compartment kernel,
//! an independent closed form, at value, first and second order.
use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const V: f64 = 20.0;
const ETA: [f64; 2] = [0.15, -0.2];

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

/// `analytical`: a one-compartment `infusion` component; `ode`: the same disposition as a
/// `generic_ode` (affine in its state, so compiled onto the matrix exponential).
fn document(kind: &str, sources_amount: bool) -> Value {
    let compartment = if kind == "analytical" {
        "central"
    } else {
        "Central"
    };
    let component = if kind == "analytical" {
        json!({"kind": "one_compartment_linear", "id": "PK", "administration": "infusion",
               "clearance": "CL_i", "volume": "V_i"})
    } else {
        json!({"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
               "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                   {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                    "denominator": {"op": "individual", "id": "V_i"}},
                   {"op": "state", "id": "Central"}]}}],
               "dosing": {"mode": "direct", "dose_compartment": "Central"}})
    };
    let prediction = if kind == "analytical" {
        json!("central_concentration")
    } else {
        json!({"compartment": {"id": "Central"}})
    };
    let mut dose_values = json!({"bioavailability": {"source": "individual", "id": "F_i"}});
    if sources_amount {
        dose_values["amount"] = json!({"source": "individual", "id": "AMT_i"});
    }
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "generic-ode-model-infusion",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": V, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "F0", "value": 0.9, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "D50", "value": 30.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "AMT", "value": 120.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_PROP", "value": 0.1, "unit": {"symbol": "1"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_A"],
                                "covariance": [[0.09, 0.0], [0.0, 0.04]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"},
                 "expression": {"op": "multiply", "args": [fixed("CL"),
                     {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
                {"id": "F_i", "unit": {"symbol": "1"},
                 "expression": {"op": "divide", "numerator": fixed("F0"),
                     "denominator": {"op": "add", "args": [
                         {"op": "constant", "value": 1.0},
                         {"op": "divide", "numerator": {"op": "state", "id": compartment},
                          "denominator": fixed("D50")}]}}},
                {"id": "AMT_i", "unit": {"symbol": "mg"},
                 "expression": {"op": "multiply", "args": [fixed("AMT"),
                     {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_A"}}]}}
            ],
            "components": [component],
            "dose_values": dose_values,
            "endpoints": [{"id": "DV", "component": "PK", "prediction": prediction,
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIGMA_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

fn plan(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: None,
        subject: SubjectId("s1".into()),
        time,
        order: None,
        source_row: row,
        event,
    }
}

/// Three infusions overlapping the observations. `amount`: what each dose records (`None` when
/// the model sources it); `duration`: whether each records its duration (else only its rate).
fn subject(amount: Option<f64>, duration: bool) -> SubjectEvents {
    let mut records = Vec::new();
    let mut row = 0;
    let mut push = |time: f64, event: EventKind, records: &mut Vec<EventRecord>| {
        records.push(record(row, time, event));
        row += 1;
    };
    for (time, rate) in [(0.0, 40.0), (6.0, 60.0), (13.0, 30.0)] {
        push(
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount,
                // A recorded amount takes its duration alone (the rate follows); a model amount
                // takes a rate and a duration, or a rate alone.
                rate: amount.is_none().then_some(rate),
                duration: duration.then_some(2.5),
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
            &mut records,
        );
    }
    for time in [0.5, 1.7, 3.0, 6.4, 8.2, 13.9, 16.0, 24.0] {
        push(time, EventKind::Observation { value: 1.0 }, &mut records);
    }
    records.sort_by(|a, b| a.time.total_cmp(&b.time));
    for (index, record) in records.iter_mut().enumerate() {
        record.source_row = index;
    }
    if amount.is_none() && !duration {
        // `compile_events` refuses a dose that records only a rate and no amount (the model's
        // amount is not known to the data compiler); a caller may still build the subject.
        return SubjectEvents {
            subject: SubjectId("s1".into()),
            events: records,
        };
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance * (1.0 + b.abs())
}

#[test]
fn a_recorded_infusion_of_a_model_sourced_dose_matches_the_analytical_kernel_on_both_backends() {
    // (sources the amount, records the duration): F alone with a fixed window; the amount too,
    // with a recorded rate and duration; the amount with only a rate, whose stop then moves.
    for (sources_amount, records_duration) in [(false, true), (true, true), (true, false)] {
        let recorded_amount = (!sources_amount).then_some(100.0);
        let subject = subject(recorded_amount, records_duration);
        let analytical = plan(&document("analytical", sources_amount));
        let ode = plan(&document("ode", sources_amount));
        let solver = GenericOdeSolverPolicy::default();
        let truth = simulate_subject(&analytical, &subject, &ETA, solver).unwrap();
        let truth_first =
            simulate_subject_with_sensitivities(&analytical, &subject, &ETA, solver).unwrap();
        let truth_second =
            simulate_subject_with_second_order_sensitivities(&analytical, &subject, &ETA, solver)
                .unwrap();
        for (backend, policy, tolerance) in [
            (
                "matrix exponential",
                GenericOdeSolverPolicy::default(),
                1e-10,
            ),
            ("integrator", integrator(), 1e-5),
        ] {
            let what = format!("{backend} (amount {sources_amount}, duration {records_duration})");
            let got = simulate_subject(&ode, &subject, &ETA, policy).unwrap();
            for (g, t) in got.iter().zip(&truth) {
                assert!(
                    close(g.prediction / V, t.prediction, tolerance),
                    "{what}: value {} vs {}",
                    g.prediction / V,
                    t.prediction
                );
            }
            let first = simulate_subject_with_sensitivities(&ode, &subject, &ETA, policy).unwrap();
            for (g, t) in first.iter().zip(&truth_first) {
                for (a, b) in g.eta_derivatives.iter().zip(&t.eta_derivatives) {
                    assert!(
                        close(a / V, *b, 10.0 * tolerance),
                        "{what}: first {a} vs {b}"
                    );
                }
            }
            let second =
                simulate_subject_with_second_order_sensitivities(&ode, &subject, &ETA, policy)
                    .unwrap();
            for (g, t) in second.iter().zip(&truth_second) {
                for (row_g, row_t) in g.eta_hessian.iter().zip(&t.eta_hessian) {
                    for (a, b) in row_g.iter().zip(row_t) {
                        assert!(
                            close(a / V, *b, 100.0 * tolerance),
                            "{what}: hessian {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_model_without_a_recorded_infusion_keeps_its_backend_and_reads_no_time() {
    // The input level is a constant zero unless such an infusion runs: the proved-affine
    // component stays on the matrix exponential, and the solve reads no event time.
    let ode = plan(&document("ode", true));
    assert_eq!(
        ode.generic_ode_backend(GenericOdeBackendChoice::Auto),
        Some(mantra_model::CompiledGenericOdeBackend::MatrixExponential)
    );
    assert!(!ode.dynamics_read_time());
}
