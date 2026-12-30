//! Issue #303, Stage 2: the signed timeline. A subject's state begins at its `state_start`
//! record (event time zero where it declares none), which may be before the origin; the declared
//! `initial_state` is applied there and, when it reads the event time, re-evaluated at each reset.
//!
//! Each test fails under the plausible wrong implementation: a kernel that still starts its state
//! at time zero, a baseline evaluated at zero (or once) instead of where it is applied, or an
//! execution that is not invariant under moving every record and the state start together.

use mantra_data::{
    compile_event_document, load_event_document, EventKind, EventRecord, SubjectEvents,
};
use mantra_engine::{
    conditional_nll_adjoint_gradient, simulate_subject, simulate_subject_with_sensitivities,
};
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use mantra_types::math;
use serde_json::{json, Value};

fn compile(bytes: &[u8]) -> ExecutableModelPlan {
    load_model_package(bytes)
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn compile_value(value: &Value) -> ExecutableModelPlan {
    compile(&serde_json::to_vec(value).unwrap())
}

fn first_subject(bytes: &[u8]) -> SubjectEvents {
    let document = load_event_document(bytes).unwrap().document;
    compile_event_document(&document)
        .unwrap()
        .subjects
        .remove(0)
}

fn state_start(subject: &SubjectEvents, time: f64) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: subject.subject.clone(),
        time,
        order: None,
        source_row: usize::MAX,
        endpoint: None,
        event: EventKind::StateStart { equilibrate: None },
    }
}

/// `subject` with every record moved by `shift` and its state starting `shift` from zero: the
/// same history on a timeline whose origin is `-shift` later.
fn shifted(subject: &SubjectEvents, shift: f64) -> SubjectEvents {
    let mut events = vec![state_start(subject, shift)];
    events.extend(subject.events.iter().map(|record| EventRecord {
        time: record.time + shift,
        ..record.clone()
    }));
    SubjectEvents {
        subject: subject.subject.clone(),
        events,
    }
}

fn backend(name: &str) -> GenericOdeSolverPolicy {
    GenericOdeSolverPolicy {
        backend: serde_json::from_value(json!(name)).unwrap(),
        ..GenericOdeSolverPolicy::default()
    }
}

fn relative(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-12)
}

const SHIFT: f64 = -8.0;

/// Every kernel family, on a fixture that exercises it.
const ORIGIN_SHIFT_CASES: &[(&str, &[u8], &[u8], &str)] = &[
    (
        "one_compartment_linear, oral",
        include_bytes!("../../../fixtures/one_compartment_oral.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
        "auto",
    ),
    (
        "one_compartment_linear, declared initial state",
        include_bytes!("../../../fixtures/one_compartment_iv_initial_state.model.json"),
        include_bytes!("../../../fixtures/one_compartment_iv_initial_state.events.json"),
        "auto",
    ),
    (
        "mammillary_linear, two compartments",
        include_bytes!("../../../fixtures/mammillary_two_compartment.model.json"),
        include_bytes!("../../../fixtures/mammillary_two_compartment.events.json"),
        "auto",
    ),
    (
        "mammillary_linear, zero- and first-order absorption",
        include_bytes!("../../../fixtures/mammillary_k0ka.model.json"),
        include_bytes!("../../../fixtures/mammillary_k0ka.events.json"),
        "auto",
    ),
    (
        "one_compartment_michaelis_menten",
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.model.json"),
        include_bytes!("../../../fixtures/one_compartment_michaelis_menten_multi_dose.events.json"),
        "auto",
    ),
    (
        "one_compartment_zero_order_elimination",
        include_bytes!(
            "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.model.json"
        ),
        include_bytes!(
            "../../../fixtures/one_compartment_zero_order_elimination_multi_dose.events.json"
        ),
        "auto",
    ),
    (
        "transit_absorption_linear",
        include_bytes!("../../../fixtures/one_compartment_transit_fixed_n.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral.events.json"),
        "auto",
    ),
    (
        "matrix_exponential",
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.model.json"),
        include_bytes!("../../../fixtures/two_compartment_matrix_exponential.events.json"),
        "auto",
    ),
    (
        "generic_ode, proved affine (matrix exponential)",
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json"),
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json"),
        "auto",
    ),
    (
        "generic_ode, integrator",
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json"),
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json"),
        "integrator",
    ),
    (
        "generic_ode, nonlinear",
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.model.json"),
        include_bytes!("../../../fixtures/one_compartment_iv_bolus_michaelis_menten.events.json"),
        "integrator",
    ),
    (
        "iov_lumped",
        include_bytes!("../../../fixtures/one_compartment_oral_iov_lumped.model.json"),
        include_bytes!("../../../fixtures/one_compartment_oral_iov_lumped.events.json"),
        "auto",
    ),
];

/// The origin-shift control: a model that reads no event time cannot tell where zero is, so
/// moving every record and the state start together moves every prediction and leaves its value
/// and its derivatives where they were. A kernel that starts its state at zero instead integrates
/// eight hours of nothing first, or starts a declared baseline eight hours early.
#[test]
fn a_model_that_reads_no_time_is_invariant_under_moving_the_origin() {
    for (name, model, events, solver) in ORIGIN_SHIFT_CASES {
        let plan = compile(model);
        assert!(!plan.reads_time, "{name} reads no time");
        let subject = first_subject(events);
        let moved = shifted(&subject, SHIFT);
        let eta = vec![0.05; plan.eta_dimension()];
        let base = simulate_subject(&plan, &subject, &eta, backend(solver)).unwrap();
        let after = simulate_subject(&plan, &moved, &eta, backend(solver)).unwrap();
        assert_eq!(base.len(), after.len(), "{name}");
        assert!(base.iter().any(|p| p.prediction.abs() > 1e-6), "{name}");
        for (a, b) in base.iter().zip(&after) {
            assert_eq!(a.time + SHIFT, b.time, "{name}");
            assert!(
                (a.prediction - b.prediction).abs() <= 1e-9 * a.prediction.abs().max(1e-6),
                "{name} at {}: {} against {}",
                a.time,
                a.prediction,
                b.prediction
            );
        }
        if plan.iov_lumped.is_empty() {
            let base = simulate_subject_with_sensitivities(&plan, &subject, &eta, backend(solver))
                .unwrap();
            let after =
                simulate_subject_with_sensitivities(&plan, &moved, &eta, backend(solver)).unwrap();
            for (a, b) in base.iter().zip(&after) {
                for (da, db) in a.eta_derivatives.iter().zip(&b.eta_derivatives) {
                    assert!(
                        (da - db).abs() <= 1e-7 * da.abs().max(1e-6),
                        "{name} d/deta at {}: {da} against {db}",
                        a.prediction.time
                    );
                }
            }
        }
    }
}

const ONE_VALUE_MODEL: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.model.json");
const ONE_VALUE_EVENTS: &[u8] =
    include_bytes!("../../../validation/clocks/fixtures/one_value.events.json");

/// The one-value fixture's clock state `dT/dt = 1` starts at zero where the state starts, so its
/// output `time - T` is the state start itself at every record: `-4` here, against `0` from a
/// kernel that starts at the origin. Its doses (`DRATE * time`, at 2 and 12) and its amounts do
/// not move, since nothing was dosed before the origin.
#[test]
fn the_state_begins_at_its_declared_start_before_the_origin() {
    let plan = compile(ONE_VALUE_MODEL);
    let mut subject = first_subject(ONE_VALUE_EVENTS);
    subject.events.insert(0, state_start(&subject, -4.0));
    let gap = plan
        .endpoints
        .iter()
        .position(|endpoint| endpoint.id.0 == "GAP")
        .unwrap();
    for solver in ["auto", "integrator"] {
        let predictions = simulate_subject(&plan, &subject, &[0.0], backend(solver)).unwrap();
        for prediction in &predictions {
            let t = prediction.time;
            if prediction.endpoint == gap {
                assert!(
                    (prediction.prediction + 4.0).abs() < 1e-9,
                    "{solver} gap at {t}: {}",
                    prediction.prediction
                );
                continue;
            }
            let mut amount = 0.0;
            for (dose_time, dose) in [(2.0, 20.0), (12.0, 120.0)] {
                if dose_time <= t {
                    amount += dose * math::exp(-0.2 * (t - dose_time));
                }
            }
            assert!(
                amount == 0.0 && prediction.prediction.abs() < 1e-12
                    || relative(prediction.prediction, amount) < 1e-6,
                "{solver} amount at {t}"
            );
        }
    }
}

const A0: f64 = 50.0;
const TAU: f64 = 10.0;

/// `A0 (2 + time / TAU)`: a baseline that reads the event time.
fn timed_baseline(time: f64) -> f64 {
    A0 * (2.0 + time / TAU)
}

fn baseline_expression() -> Value {
    json!({"op": "multiply", "args": [
        {"op": "fixed", "id": "A0"},
        {"op": "add", "args": [
            {"op": "constant", "value": 2.0},
            {"op": "divide",
             "numerator": {"op": "time", "unit": {"symbol": "h"}},
             "denominator": {"op": "fixed", "id": "TAU"}}
        ]}
    ]})
}

/// A `generic_ode` elimination `dA/dt = -K A` whose baseline reads the event time.
fn timed_baseline_ode() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "timed-baseline",
            "parameters": [
                {"id": "K", "value": 0.1, "unit": {"symbol": "1/h"}, "domain": "positive", "role": "structural"},
                {"id": "A0", "value": A0, "unit": {"symbol": "mg"}, "domain": "positive", "role": "structural"},
                {"id": "TAU", "value": TAU, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"},
                {"id": "SIG", "value": 0.5, "unit": {"symbol": "mg"}, "domain": "positive", "role": "residual"}
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "K_i", "unit": {"symbol": "1/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "K"},
                    {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}
                ]}},
                {"id": "A0_i", "unit": {"symbol": "mg"}, "expression": baseline_expression()}
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}
                ]}}],
                "dosing": {"mode": "routes", "iv": {"compartment": "A"}},
                "initial_state": {"A": {"source": "individual", "id": "A0_i"}},
                "state_units": {"A": {"symbol": "mg"}}
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIG"}
            }]
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal", "clock.event_time"],
        "extensions": {}
    })
}

fn record(time: f64, row: usize, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        subject: mantra_types::SubjectId("1".into()),
        time,
        order: None,
        source_row: row,
        endpoint: None,
        event,
    }
}

/// State start at -2, observations either side of the origin, a reset at 3 and two after it.
fn timed_baseline_subject() -> SubjectEvents {
    let observe = |time, row| record(time, row, EventKind::Observation { value: 1.0 });
    SubjectEvents {
        subject: mantra_types::SubjectId("1".into()),
        events: vec![
            record(-2.0, 0, EventKind::StateStart { equilibrate: None }),
            observe(-1.0, 1),
            observe(1.0, 2),
            record(
                3.0,
                3,
                EventKind::Reset {
                    compartments: Vec::new(),
                    assignment: None,
                    steady_state: None,
                },
            ),
            observe(4.0, 4),
            observe(6.0, 5),
        ],
    }
}

/// The baseline in force at each observation: `A0 (2 + t0 / TAU)` from the state start, then from
/// the reset, each decaying from where it was applied. Evaluated at zero both times (the wrong
/// clock) it is `2 A0` throughout.
fn timed_baseline_oracle(t: f64, k: f64) -> f64 {
    let applied = if t < 3.0 { -2.0 } else { 3.0 };
    timed_baseline(applied) * math::exp(-k * (t - applied))
}

#[test]
fn a_baseline_that_reads_time_is_applied_at_the_state_start_and_at_each_reset() {
    let subject = timed_baseline_subject();
    let plan = compile_value(&timed_baseline_ode());
    for solver in ["auto", "integrator"] {
        let predictions = simulate_subject(&plan, &subject, &[0.0], backend(solver)).unwrap();
        assert_eq!(predictions.len(), 4);
        for prediction in &predictions {
            let expected = timed_baseline_oracle(prediction.time, 0.1);
            assert!(
                relative(prediction.prediction, expected) < 1e-7,
                "{solver} at {}: {} against {expected}",
                prediction.time,
                prediction.prediction
            );
        }
    }
}

/// The same baseline on the closed-form one-compartment kernel, where it is a concentration
/// `A / V` of the declared central amount.
#[test]
fn a_closed_form_kernel_applies_a_time_reading_baseline_where_it_is_applied() {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../fixtures/one_compartment_iv_initial_state.model.json"
    ))
    .unwrap();
    let model = &mut document["scientific_model"];
    let parameters = model["parameters"].as_array_mut().unwrap();
    for parameter in parameters.iter_mut() {
        if parameter["id"] == "A0" {
            parameter["value"] = json!(A0);
        }
    }
    parameters.push(json!({"id": "TAU", "value": TAU, "unit": {"symbol": "h"}, "domain": "positive", "role": "structural"}));
    for individual in model["individual_parameters"].as_array_mut().unwrap() {
        if individual["id"] == "A0_i" {
            individual["expression"] = baseline_expression();
        }
    }
    let value = |id: &str| {
        model["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let (cl, v) = (value("CL"), value("V"));
    document["capability_requirements"]
        .as_array_mut()
        .unwrap()
        .push(json!("clock.event_time"));
    let plan = compile_value(&document);
    let predictions = simulate_subject(
        &plan,
        &timed_baseline_subject(),
        &vec![0.0; plan.eta_dimension()],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(predictions.len(), 4);
    for prediction in &predictions {
        let expected = timed_baseline_oracle(prediction.time, cl / v) / v;
        assert!(
            relative(prediction.prediction, expected) < 1e-12,
            "at {}: {} against {expected}",
            prediction.time,
            prediction.prediction
        );
    }
}

/// The checkpointed adjoint chains its chunks from time zero: a subject whose state starts
/// elsewhere is moved there (issue #329, slice 5), so its gradient is the unmoved subject's.
#[test]
fn the_checkpointed_adjoint_moves_a_state_start_away_from_zero() {
    let (model, events) = (
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.model.json"),
        include_bytes!("../../../fixtures/two_compartment_iv_bolus.events.json"),
    );
    let plan = compile(model);
    let eta = vec![0.0; plan.eta_dimension()];
    let subject = first_subject(events);
    let at_zero =
        conditional_nll_adjoint_gradient(&plan, &subject, &eta, backend("integrator")).unwrap();
    let moved = conditional_nll_adjoint_gradient(
        &plan,
        &shifted(&subject, SHIFT),
        &eta,
        backend("integrator"),
    )
    .unwrap();
    for (a, b) in moved.iter().zip(&at_zero) {
        assert!((a - b).abs() <= 1e-8 * (1.0 + b.abs()), "{a} against {b}");
    }
}

/// A FREM trajectory starts where the subject's state does: a numeric origin is a check of every
/// subject's state start, and `{"anchor": "state_start"}` follows each subject's own.
#[test]
fn a_trajectory_origin_is_checked_against_the_subjects_state_start() {
    let mut document: Value = serde_json::from_slice(include_bytes!(
        "../../../validation/frem/longitudinal/fixtures/linear_trajectory.model.json"
    ))
    .unwrap();
    let starts_early = SubjectEvents {
        subject: mantra_types::SubjectId("1".into()),
        events: vec![record(-1.0, 0, EventKind::StateStart { equilibrate: None })],
    };
    let plan = compile_value(&document);
    let error = mantra_engine::frem::check_trajectory_measurements(&plan, &starts_early)
        .unwrap_err()
        .to_string();
    assert!(error.contains("state starts at -1"), "{error}");
    document["scientific_model"]["frem"]["trajectories"][0]["time_origin"] =
        json!({"anchor": "state_start"});
    let plan = compile_value(&document);
    mantra_engine::frem::check_trajectory_measurements(&plan, &starts_early).unwrap();
}
