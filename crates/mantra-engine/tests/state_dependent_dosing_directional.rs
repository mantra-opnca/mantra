//! Issue #197: the `generic_ode` directional (JVP) primitives with model `dose_values`.
//!
//! `simulate_subject_with_directional_sensitivities` and `conditional_nll_directional_derivative`
//! refused every model `dose_values` (their dose jumps were assumed state-independent). They now
//! resolve each dose on the scheduler: a bioavailability that reads the pre-dose amount, a lag that
//! moves the dose (and reads the state), a model-timed infusion, and a recorded rate whose stop
//! moves with a model-sourced amount. Each is held to the forward first-order pass, an independent
//! solve, contracted with the same directions, and the objective's directional derivative to the
//! joint gradient.
use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_directional_derivative, conditional_nll_joint_gradient_hessian,
    simulate_subject_with_directional_sensitivities, simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverPolicy,
};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const ETA: [f64; 3] = [0.15, -0.2, 0.1];

#[derive(Clone, Copy, Debug)]
enum Case {
    /// A bolus whose bioavailability reads the pre-dose amount.
    StateF,
    /// A bolus lagged by a parameter that reads the pre-dose amount.
    StateLag,
    /// An infusion whose duration the model supplies.
    ModelDuration,
    /// An infusion recording only its rate, of an amount the model supplies: its stop moves.
    ModelAmountRecordedRate,
}

const CASES: [Case; 4] = [
    Case::StateF,
    Case::StateLag,
    Case::ModelDuration,
    Case::ModelAmountRecordedRate,
];

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}
fn scaled(base: &str, eta: &str) -> Value {
    json!({"op": "multiply", "args": [fixed(base),
        {"op": "exp", "arg": {"op": "random_effect", "id": eta}}]})
}
fn saturating(numerator: Value) -> Value {
    json!({"op": "divide", "numerator": numerator,
        "denominator": {"op": "add", "args": [{"op": "constant", "value": 1.0},
            {"op": "divide", "numerator": {"op": "state", "id": "Central"},
             "denominator": fixed("D50")}]}})
}

fn document(case: Case) -> Value {
    let dose_values = match case {
        Case::StateF => json!({"bioavailability": {"source": "individual", "id": "F_i"}}),
        Case::StateLag => json!({"lag": {"source": "individual", "id": "LAG_i"}}),
        Case::ModelDuration => json!({"duration": {"source": "individual", "id": "DUR_i"},
                                      "bioavailability": {"source": "individual", "id": "F_i"}}),
        Case::ModelAmountRecordedRate => {
            json!({"amount": {"source": "individual", "id": "AMT_i"}})
        }
    };
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "directional-dose-values",
            "parameters": [
                {"id": "CL", "value": 4.0, "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": 20.0, "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "F0", "value": 0.9, "unit": {"symbol": "1"}, "domain": "positive", "role": "structural"},
                {"id": "D50", "value": 30.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "L0", "value": 1.5, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "D0", "value": 2.0, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "AMT", "value": 120.0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": 0.5, "unit": {"symbol": "mg"}, "domain": "nonnegative", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_CL", "ETA_T", "ETA_A"],
                                "covariance": [[0.09, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.04]]}],
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": scaled("CL", "ETA_CL")},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": fixed("V")},
                {"id": "F_i", "unit": {"symbol": "1"}, "expression": saturating(fixed("F0"))},
                {"id": "LAG_i", "unit": {"symbol": "h"}, "expression": saturating(scaled("L0", "ETA_T"))},
                {"id": "DUR_i", "unit": {"symbol": "h"}, "expression": scaled("D0", "ETA_T")},
                {"id": "AMT_i", "unit": {"symbol": "mg"}, "expression": scaled("AMT", "ETA_A")}
            ],
            "components": [{"kind": "generic_ode", "id": "PK", "compartments": ["Central"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "divide", "numerator": {"op": "individual", "id": "CL_i"},
                     "denominator": {"op": "individual", "id": "V_i"}},
                    {"op": "state", "id": "Central"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "Central"}}],
            "dose_values": dose_values,
            "endpoints": [{"id": "DV", "component": "PK", "prediction": {"compartment": {"id": "Central"}},
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    })
}

/// The individual parameters a case does not read are dropped (an unread parameter that reads
/// the state would have no consumer).
fn plan(case: Case) -> ExecutableModelPlan {
    let mut document = document(case);
    let keep: &[&str] = match case {
        Case::StateF => &["CL_i", "V_i", "F_i"],
        Case::StateLag => &["CL_i", "V_i", "LAG_i"],
        Case::ModelDuration => &["CL_i", "V_i", "F_i", "DUR_i"],
        Case::ModelAmountRecordedRate => &["CL_i", "V_i", "AMT_i"],
    };
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| keep.contains(&parameter["id"].as_str().unwrap()));
    load_model_package(&serde_json::to_vec(&document).unwrap())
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

fn subject(case: Case) -> SubjectEvents {
    let (amount, rate) = match case {
        Case::StateF | Case::StateLag | Case::ModelDuration => (Some(100.0), None),
        Case::ModelAmountRecordedRate => (None, Some(40.0)),
    };
    let mut records: Vec<(f64, EventKind)> = Vec::new();
    for time in [0.0, 6.0, 13.0] {
        records.push((
            time,
            EventKind::Dose {
                administration: DoseAdministration::Iv,
                amount,
                rate,
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ));
    }
    for (index, time) in [0.7, 2.9, 4.4, 7.3, 9.1, 14.2, 18.0, 26.0]
        .iter()
        .enumerate()
    {
        records.push((
            *time,
            EventKind::Observation {
                value: 2.0 + 0.3 * index as f64,
            },
        ));
    }
    records.sort_by(|a, b| a.0.total_cmp(&b.0));
    let events: Vec<EventRecord> = records
        .into_iter()
        .enumerate()
        .map(|(row, (time, event))| record(row, time, event))
        .collect();
    if rate.is_some() {
        // A rate with no amount is refused by the data compiler; a caller may build it.
        return SubjectEvents {
            subject: SubjectId("s1".into()),
            events,
        };
    }
    compile_events(&events).unwrap().subjects.remove(0)
}

fn integrator() -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        ..GenericOdeSolverPolicy::default()
    }
}

/// Directions over `[fixed_log (7); eta (3)]`.
fn directions(plan: &ExecutableModelPlan) -> Vec<Vec<f64>> {
    let width = plan.fixed_parameter_ids.len() + plan.eta_ids.len();
    (0..3)
        .map(|k| {
            (0..width)
                .map(|j| (((j + 3 * k) * 37 % 11) as f64 - 5.0) / 7.0)
                .collect()
        })
        .collect()
}

#[test]
fn the_directional_sensitivities_of_model_dose_values_match_the_forward_pass_contracted() {
    for case in CASES {
        let plan = plan(case);
        let subject = subject(case);
        let directions = directions(&plan);
        let forward = simulate_subject_with_sensitivities(&plan, &subject, &ETA, integrator())
            .unwrap_or_else(|error| panic!("{case:?}: forward: {error}"));
        let directional = simulate_subject_with_directional_sensitivities(
            &plan,
            &subject,
            &ETA,
            &directions,
            integrator(),
        )
        .unwrap_or_else(|error| panic!("{case:?}: directional: {error}"));
        assert_eq!(forward.len(), directional.len());
        let mut moved = false;
        for (f, d) in forward.iter().zip(&directional) {
            assert!(
                (f.prediction.prediction - d.prediction.prediction).abs()
                    <= 1e-6 * (1.0 + f.prediction.prediction.abs()),
                "{case:?}: value"
            );
            let gradient: Vec<f64> = f
                .fixed_log_derivatives
                .iter()
                .chain(&f.eta_derivatives)
                .copied()
                .collect();
            for (direction, got) in directions.iter().zip(&d.directional_derivatives) {
                let expected: f64 = gradient.iter().zip(direction).map(|(g, v)| g * v).sum();
                moved |= expected.abs() > 1e-3;
                assert!(
                    (got - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "{case:?} at t = {}: {got} vs {expected}",
                    f.prediction.time
                );
            }
        }
        assert!(moved, "{case:?}: the directions moved nothing");
    }
}

#[test]
fn the_objectives_directional_derivative_with_model_dose_values_is_the_gradient_contracted() {
    for case in [Case::StateF, Case::StateLag, Case::ModelDuration] {
        let plan = plan(case);
        let subject = subject(case);
        let p = plan.fixed_parameter_ids.len();
        let r = plan.residual_parameter_count();
        let width = p + r + plan.eta_ids.len();
        let directions: Vec<Vec<f64>> = (0..2)
            .map(|k| {
                (0..width)
                    .map(|j| (((j + 5 * k) * 29 % 13) as f64 - 6.0) / 9.0)
                    .collect()
            })
            .collect();
        let (_, gradient, _) =
            conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, integrator()).unwrap();
        let got = conditional_nll_directional_derivative(
            &plan,
            &subject,
            &ETA,
            &directions,
            integrator(),
        )
        .unwrap_or_else(|error| panic!("{case:?}: {error}"));
        for (direction, got) in directions.iter().zip(&got) {
            let expected: f64 = gradient.iter().zip(direction).map(|(g, v)| g * v).sum();
            assert!(
                (got - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                "{case:?}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn a_spread_dose_stays_refused_by_name_on_the_directional_path() {
    let mut document = document(Case::StateLag);
    document["scientific_model"]["dose_values"]["lag_spread"] =
        json!({"width": 0.5, "unit": {"symbol": "h"}});
    document["scientific_model"]["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .retain(|parameter| ["CL_i", "V_i", "LAG_i"].contains(&parameter["id"].as_str().unwrap()));
    let plan = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    let error = simulate_subject_with_directional_sensitivities(
        &plan,
        &subject(Case::StateLag),
        &ETA,
        &directions(&plan),
        integrator(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("spread"), "{error}");
}

// --------------------------------------------------------------------------------------------
// The checkpointed adjoint (issue #197)
// --------------------------------------------------------------------------------------------

/// `subject(case)` with a reset of every compartment at 10 h, which the adjoint chains as a
/// boundary like any other.
fn subject_with_reset(case: Case) -> SubjectEvents {
    let mut subject = subject(case);
    let row = subject.events.len();
    subject.events.push(record(
        row,
        10.0,
        EventKind::Reset {
            compartments: Vec::new(),
            assignment: None,
            steady_state: None,
        },
    ));
    subject.events.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then(a.source_row.cmp(&b.source_row))
    });
    subject
}

#[test]
fn the_adjoint_gradient_with_model_dose_values_is_the_forward_joint_gradient() {
    use mantra_engine::conditional_nll_adjoint_gradient;
    for case in CASES {
        let plan = plan(case);
        for (label, subject) in [
            ("plain", subject(case)),
            ("with a reset", subject_with_reset(case)),
        ] {
            let (_, expected, _) =
                conditional_nll_joint_gradient_hessian(&plan, &subject, &ETA, integrator())
                    .unwrap_or_else(|error| panic!("{case:?} {label}: forward: {error}"));
            let got = conditional_nll_adjoint_gradient(&plan, &subject, &ETA, integrator())
                .unwrap_or_else(|error| panic!("{case:?} {label}: adjoint: {error}"));
            assert_eq!(got.len(), expected.len());
            for (k, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4 * (1.0 + e.abs()),
                    "{case:?} {label}: d/dx[{k}]: adjoint {g} vs forward {e}"
                );
            }
        }
    }
}
