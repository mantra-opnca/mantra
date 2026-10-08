//! A long stiff solve is not stopped for the Newton retries it has needed in total (issue #270).
//!
//! diffsol counts Newton convergence failures over the whole life of a solver and stopped a solve
//! past fifty of them. The second- and higher-order `generic_ode` solves meet such a failure every
//! few dozen steps on a stiff model (their implicit stepper is handed a block-diagonal Jacobian),
//! so a subject sampled late ran out of the fifty while its solve was making progress, and the
//! pass was reported as `NonlinearSolverDiverged`.

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{simulate_subject_with_joint_higher_order_sensitivities, telemetry};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverMethod, GenericOdeSolverPolicy,
    GradingPolicy,
};
use mantra_types::{SemanticId, SubjectId};
use serde_json::{json, Value};

/// Target-mediated disposition with fast binding: the ligand binds its receptor at about 2,000/h
/// at the dose and is eliminated at 0.05/h.
fn plan() -> ExecutableModelPlan {
    let fixed = |id: &str| json!({"op": "fixed", "id": id});
    let ind = |id: &str| json!({"op": "individual", "id": id});
    let state = |id: &str| json!({"op": "state", "id": id});
    let mul = |args: Vec<Value>| json!({"op": "multiply", "args": args});
    let sub = |left: Value, right: Value| json!({"op": "subtract", "left": left, "right": right});
    let add = |args: Vec<Value>| json!({"op": "add", "args": args});
    let with_effect = |name: &str, typical: &str, effect: &str| {
        json!({"id": name, "unit": {"symbol": "1"}, "expression": mul(vec![fixed(typical),
            json!({"op": "exp", "arg": {"op": "random_effect", "id": effect}})])})
    };
    let plain = |name: &str, typical: &str| json!({"id": name, "unit": {"symbol": "1"}, "expression": fixed(typical)});
    let parameter = |id: &str, value: f64, role: &str| {
        json!({"id": id, "value": value, "unit": {"symbol": "1"},
               "domain": if role == "residual" { "nonnegative" } else { "positive" }, "role": role})
    };
    let binding = mul(vec![ind("kon"), state("Ligand"), state("Receptor")]);
    let release = mul(vec![ind("koff"), state("Complex")]);
    let package = json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "stiff-binding",
            "parameters": [
                parameter("KEL", 0.05, "structural"), parameter("R0", 10.0, "structural"),
                parameter("KON", 20.0, "structural"), parameter("KOFF", 2.0, "structural"),
                parameter("KINT", 0.1, "structural"), parameter("KDEG", 0.2, "structural"),
                parameter("SIG_PROP", 0.15, "residual")
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_KEL", "ETA_R0"],
                                "covariance": [[0.09, 0.0], [0.0, 0.09]]}],
            "individual_parameters": [
                with_effect("kel", "KEL", "ETA_KEL"), with_effect("r0", "R0", "ETA_R0"),
                plain("kon", "KON"), plain("koff", "KOFF"), plain("kint", "KINT"), plain("kdeg", "KDEG")
            ],
            "components": [{
                "kind": "generic_ode", "id": "PK", "compartments": ["Ligand", "Receptor", "Complex"],
                "derivatives": [
                    add(vec![sub(release.clone(), binding.clone()),
                             json!({"op": "negate", "arg": mul(vec![ind("kel"), state("Ligand")])})]),
                    add(vec![sub(release.clone(), binding.clone()),
                             mul(vec![ind("kdeg"), sub(ind("r0"), state("Receptor"))])]),
                    sub(binding, mul(vec![add(vec![ind("koff"), ind("kint")]), state("Complex")]))
                ],
                "dosing": {"mode": "direct", "dose_compartment": "Ligand"},
                "initial_state": {"Receptor": {"source": "individual", "id": "r0"}}
            }],
            "endpoints": [{"id": "LIGAND", "component": "PK", "prediction": {"compartment": {"id": "Ligand"}},
                           "likelihood": {"kind": "proportional_normal", "sigma_prop": "SIG_PROP"}}]
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {}
    });
    load_model_package(&serde_json::to_vec(&package).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// One dose and eight samples, the last one late in the slow tail.
fn subject() -> SubjectEvents {
    let record = |time: f64, row: usize, event: EventKind| EventRecord {
        endpoint: matches!(event, EventKind::Observation { .. })
            .then(|| SemanticId("LIGAND".into())),
        subject: SubjectId("late".into()),
        time,
        order: None,
        source_row: row,
        event,
    };
    let mut records = vec![record(
        0.0,
        0,
        EventKind::Dose {
            administration: DoseAdministration::Iv,
            amount: Some(100.0),
            rate: None,
            duration: None,
            lag: None,
            bioavailability: None,
            tags: Default::default(),
        },
    )];
    for (row, time) in [0.13, 0.4, 1.0, 1.5, 4.7, 12.9, 22.1, 68.0]
        .into_iter()
        .enumerate()
    {
        records.push(record(time, row + 1, EventKind::Observation { value: 1.0 }));
    }
    compile_events(&records).unwrap().subjects.remove(0)
}

/// The pass's numbers by derivative order, per record.
fn by_order(
    plan: &ExecutableModelPlan,
    subject: &SubjectEvents,
    solver: GenericOdeSolverPolicy,
) -> Vec<[Vec<f64>; 5]> {
    simulate_subject_with_joint_higher_order_sensitivities(
        plan,
        subject,
        &[0.18, 0.29],
        GradingPolicy::Hessian,
        solver,
    )
    .unwrap()
    .into_iter()
    .map(|row| {
        [
            vec![row.dual.value],
            row.dual.d1.clone(),
            row.dual.d2.as_flat_slice().to_vec(),
            row.dual.d3.as_packed_slice().to_vec(),
            row.dual.d4.as_packed_slice().to_vec(),
        ]
    })
    .collect()
}

#[test]
fn a_solve_that_keeps_stepping_is_not_stopped_for_its_newton_retries() {
    let (plan, subject) = (plan(), subject());

    telemetry::enable();
    telemetry::reset();
    let default = by_order(&plan, &subject, GenericOdeSolverPolicy::default());
    let counted = telemetry::snapshot();
    telemetry::disable();
    // The pass is the case of the issue only if it needs more retries than diffsol allowed.
    let retries: u64 = counted
        .by_order
        .iter()
        .map(|order| order.newton_failures)
        .sum();
    let steps: u64 = counted.by_order.iter().map(|order| order.steps).sum();
    assert!(retries > 50, "{retries} retries in {steps} steps");
    assert!(steps > retries, "{retries} retries in {steps} steps");

    // What it returns is the solution: the Rosenbrock stepper, which has no Newton iteration,
    // agrees at every derivative order, each read against its largest magnitude over the records.
    let other = by_order(
        &plan,
        &subject,
        GenericOdeSolverPolicy {
            higher_order: GenericOdeSolverMethod::Rodas4Jet,
            ..GenericOdeSolverPolicy::default()
        },
    );
    for order in 0..5 {
        let (mut apart, mut size) = (0.0_f64, 0.0_f64);
        for (row, wanted) in default.iter().zip(&other) {
            for (a, b) in row[order].iter().zip(&wanted[order]) {
                apart = apart.max((a - b).abs());
                size = size.max(b.abs());
            }
        }
        assert!(apart / size < 1e-6, "order {order}: {:.3e}", apart / size);
    }
}
