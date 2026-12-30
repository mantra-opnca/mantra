//! Issue #329, slices 3 and 5: an equilibrated state start and a reset to a declared state
//! assignment on the paths that carry them, and on the paths that refuse them by name.
//!
//! - an affine `generic_ode` proved for the matrix-exponential backend starts at its equilibrium,
//!   written here by hand, on that backend and on the integrator alike;
//! - a model-triggered event's schedule refuses an equilibrated start by name;
//! - a transit-dosed `generic_ode` refuses a reset to a declared assignment, on the forward pass
//!   and on the checkpointed adjoint;
//! - the joint pass through fourth order of a subject with no scored record is the zero of the
//!   pass's shape, never a failure.

use mantra_data::{compile_events, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    conditional_nll_adjoint_gradient, conditional_nll_joint_higher_order_derivatives,
    simulate_subject,
};
use mantra_model::CompilationNoticeCode;
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeBackendChoice, GenericOdeSolverMethod,
    GenericOdeSolverPolicy, GradingPolicy, SemanticId,
};
use mantra_types::equilibration::{RootMethod, StartEquilibration};
use mantra_types::SubjectId;
use serde_json::{json, Value};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(format!("{ROOT}{path}")).unwrap()).unwrap()
}

fn compile(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

fn record(row: usize, time: f64, endpoint: Option<&str>, event: EventKind) -> EventRecord {
    EventRecord {
        record_values: Default::default(),
        nominal_time: None,
        endpoint: endpoint.map(|id| SemanticId(id.into())),
        subject: SubjectId("s1".into()),
        time,
        order: Some(i32::try_from(row).unwrap()),
        source_row: row,
        event,
    }
}

fn subject(records: &[EventRecord]) -> SubjectEvents {
    compile_events(records).unwrap().subjects.remove(0)
}

fn newton() -> StartEquilibration {
    StartEquilibration {
        assignment: None,
        method: RootMethod::Newton,
        residual_tolerance: 1e-10,
        absolute_floor: 1e-12,
        max_iterations: 50,
        covariates: Default::default(),
    }
}

fn fixed(id: &str) -> Value {
    json!({"op": "fixed", "id": id})
}

fn state(id: &str) -> Value {
    json!({"op": "state", "id": id})
}

fn parameter(document: &Value, id: &str) -> f64 {
    document["scientific_model"]["parameters"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["id"] == id)
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

/// The binding fixture's states with affine dynamics: `L' = KOFF (R0 V - L)`, `R' = -KOFF R`,
/// `C' = KOFF (L - C)`. Its equilibrium is `L = C = R0 V`, `R = 0`, so the complex concentration
/// `C / V` starts at `R0` and stays there.
fn affine_binding() -> Value {
    let mut document = read("fixtures/reactions/binding.model.json");
    let component = &mut document["scientific_model"]["components"][0];
    component.as_object_mut().unwrap().remove("reactions");
    let rate = |difference: Value| json!({"op": "multiply", "args": [fixed("KOFF"), difference]});
    component["derivatives"] = json!([
        rate(json!({"op": "subtract",
            "left": {"op": "multiply", "args": [fixed("R0"), fixed("V")]},
            "right": state("L")})),
        {"op": "negate", "arg": rate(state("R"))},
        rate(json!({"op": "subtract", "left": state("L"), "right": state("C")}))
    ]);
    document
}

#[test]
fn an_affine_system_starts_at_its_equilibrium_on_the_matrix_exponential_backend() {
    let document = affine_binding();
    let plan = compile(&document);
    assert!(
        plan.compilation_notices().iter().any(
            |notice| notice.code == CompilationNoticeCode::ProvedAffineMatrixExponentialBackend
        ),
        "{:?}",
        plan.compilation_notices()
    );
    let records = [
        record(
            0,
            0.0,
            None,
            EventKind::StateStart {
                equilibrate: Some(newton()),
            },
        ),
        record(
            1,
            0.0,
            Some("COMPLEX"),
            EventKind::Observation { value: 1.0 },
        ),
        record(
            2,
            5.0,
            Some("COMPLEX"),
            EventKind::Observation { value: 1.0 },
        ),
    ];
    let subject = subject(&records);
    let r0 = parameter(&document, "R0");
    for backend in [
        GenericOdeBackendChoice::Auto,
        GenericOdeBackendChoice::Integrator,
    ] {
        let solver = GenericOdeSolverPolicy {
            backend,
            ..GenericOdeSolverPolicy::default()
        };
        let predictions = simulate_subject(&plan, &subject, &[], solver).unwrap();
        assert_eq!(predictions.len(), 2);
        for prediction in &predictions {
            assert!(
                (prediction.prediction - r0).abs() <= 1e-9 * r0,
                "{backend:?}: {} at {} against {r0}",
                prediction.prediction,
                prediction.time
            );
        }
    }
    // The declared start (`L = L0 V`, `R = R0 V`, `C = 0`) is not the equilibrium: without the
    // declaration the complex starts at zero.
    let declared = subject_with_start(None);
    let predictions =
        simulate_subject(&plan, &declared, &[], GenericOdeSolverPolicy::default()).unwrap();
    assert_eq!(predictions[0].prediction, 0.0);
}

fn subject_with_start(equilibrate: Option<StartEquilibration>) -> SubjectEvents {
    subject(&[
        record(0, 0.0, None, EventKind::StateStart { equilibrate }),
        record(
            1,
            0.0,
            Some("COMPLEX"),
            EventKind::Observation { value: 1.0 },
        ),
        record(
            2,
            5.0,
            Some("COMPLEX"),
            EventKind::Observation { value: 1.0 },
        ),
    ])
}

#[test]
fn a_model_triggered_event_schedule_refuses_an_equilibrated_start() {
    let mut document = read("fixtures/reactions/binding.model.json");
    document["scientific_model"]["model_events"] = json!([
        {"id": "late", "trigger": {"kind": "state_start"},
         "events": [{"delay": {"source": "literal", "value": 100.0}, "unit": {"symbol": "h"},
                     "action": {"kind": "breakpoint"}}]}
    ]);
    let plan = compile(&document);
    // The same rule over a declared start runs.
    simulate_subject(
        &plan,
        &subject_with_start(None),
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    let error = simulate_subject(
        &plan,
        &subject_with_start(Some(newton())),
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains(
            "subject s1: a model-triggered event's schedule does not start a subject at an \
             equilibrated state start"
        ),
        "{error}"
    );
}

/// The transit-dosed `generic_ode` fixture with a declared assignment `wash` emptying `Central`,
/// and a subject dosed at 0 whose reset at `reset_at` names it.
fn transit_with_assignment(reset_at: f64) -> (ExecutableModelPlan, SubjectEvents, Vec<f64>) {
    let mut document = read("fixtures/generic_ode_transit_fixed_n.model.json");
    document["scientific_model"]["components"][0]["assignments"] = json!([
        {"id": "wash", "values": {"Central": {"source": "literal", "value": 0.0}}}]);
    let plan = compile(&document);
    let mut records = vec![
        record(0, 0.0, None, EventKind::ExtravascularDose { amount: 60.0 }),
        record(
            1,
            reset_at,
            None,
            EventKind::Reset {
                compartments: Vec::new(),
                assignment: Some("wash".into()),
                steady_state: None,
            },
        ),
    ];
    records.extend(
        [1.0, 4.0, 9.0]
            .iter()
            .enumerate()
            .map(|(i, t)| record(i + 2, *t, Some("DV"), EventKind::Observation { value: 1.0 })),
    );
    let eta = vec![0.0; plan.eta_dimension()];
    (plan, subject(&records), eta)
}

#[test]
fn a_transit_dosed_ode_refuses_a_reset_to_an_assignment_by_name() {
    let (plan, subject, eta) = transit_with_assignment(6.0);
    let error = simulate_subject(&plan, &subject, &eta, GenericOdeSolverPolicy::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "a transit-dosed generic_ode does not apply a reset to a declared state assignment"
        ),
        "{error}"
    );

    // The checkpointed adjoint refuses it at the start too.
    let (plan, subject, eta) = transit_with_assignment(0.0);
    let bdf = GenericOdeSolverPolicy {
        backend: GenericOdeBackendChoice::Integrator,
        first_order: GenericOdeSolverMethod::Bdf,
        ..GenericOdeSolverPolicy::default()
    };
    let error = conditional_nll_adjoint_gradient(&plan, &subject, &eta, bdf)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("does not apply a reset to a declared state assignment"),
        "{error}"
    );
}

#[test]
fn a_subject_with_no_scored_record_has_a_zero_fourth_order_term() {
    let plan = compile(&read("fixtures/one_compartment_oral.model.json"));
    let subject = subject(&[record(
        0,
        0.0,
        None,
        EventKind::ExtravascularDose { amount: 100.0 },
    )]);
    let q = plan.eta_dimension();
    let n = plan.fixed_parameter_ids.len() + plan.residual_parameter_count() + q;
    let dual = conditional_nll_joint_higher_order_derivatives(
        &plan,
        &subject,
        &vec![0.0; q],
        GradingPolicy::Dense,
        GenericOdeSolverPolicy::default(),
    )
    .unwrap();
    assert_eq!(dual.value, 0.0);
    assert_eq!(dual.d1, vec![0.0; n]);
    for i in 0..n {
        for j in 0..n {
            assert_eq!(dual.d2[i][j], 0.0);
            for k in 0..n {
                assert_eq!(dual.d3[[i, j, k]], 0.0);
                for l in 0..n {
                    assert_eq!(dual.d4[[i, j, k, l]], 0.0);
                }
            }
        }
    }
}
