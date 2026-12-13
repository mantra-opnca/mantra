//! Characterization of which dose shapes each kernel accepts today (issue #259, stage 0).
//!
//! Issue #259 moves dose-route acceptance from five-odd duplicated per-kernel checks to one
//! resolver driven by a compiled route table, and then lets a model declare more than one route.
//! The refactor must leave every legacy declaration accepting and rejecting exactly the same dose
//! shapes, including the asymmetries (a legacy `infusion` one-compartment model accepts a bolus, a
//! legacy `iv_bolus` one rejects an infusion, a transit kernel absorbs an IV bolus). This test
//! runs every kernel and legacy declaration against the four dose shapes on every derivative
//! entry point that has its own event loop, and records only accept/reject plus the error
//! variant, so error wording may change while the decision may not.
//!
//! The golden file was generated from the code *before* the refactor. Regenerate only for an
//! intended change in acceptance: `MANTRA_UPDATE_GOLDEN=1 cargo test -p mantra-engine --test
//! route_acceptance_matrix`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mantra_data::{compile_events, DoseAdministration, EventKind, EventRecord, SubjectEvents};
use mantra_engine::{
    simulate_subject, simulate_subject_with_joint_second_order_sensitivities,
    simulate_subject_with_sensitivities,
};
use mantra_model::{
    load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy, GradingPolicy,
};
use mantra_types::{MantraError, SubjectId};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn plan_of(document: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(document).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap()
}

/// `(name, document)` for each kernel and legacy dose declaration.
fn models() -> Vec<(&'static str, Value)> {
    let one_compartment = |administration: &str| {
        let mut document = fixture("one_compartment_oral.model.json");
        let component = &mut document["scientific_model"]["components"][0];
        component["administration"] = json!(administration);
        component["absorption_rate"] = Value::Null;
        document
    };
    vec![
        (
            "one_compartment/extravascular_first_order",
            fixture("one_compartment_oral.model.json"),
        ),
        ("one_compartment/iv_bolus", one_compartment("iv_bolus")),
        ("one_compartment/infusion", one_compartment("infusion")),
        (
            "mammillary/direct_iv_bolus",
            fixture("mammillary_two_compartment.model.json"),
        ),
        (
            "mammillary/direct_infusion",
            fixture("mammillary_three_compartment.model.json"),
        ),
        (
            "mammillary/depot_bolus",
            fixture("mammillary_four_compartment_extravascular.model.json"),
        ),
        (
            "mammillary/depot_dual_zero_order_and_bolus",
            fixture("mammillary_dual_absorption.model.json"),
        ),
        (
            "mammillary/absorption_k0ka",
            fixture("mammillary_k0ka.model.json"),
        ),
        (
            "mammillary/complex_transit_and_released_depot",
            fixture("mammillary_complex_transit_late_depot.model.json"),
        ),
        (
            "transit/fixed_n",
            fixture("one_compartment_transit_fixed_n.model.json"),
        ),
        (
            "transit/savic",
            fixture("two_compartment_transit_savic.model.json"),
        ),
        (
            "generic_ode/direct",
            fixture("two_compartment_iv_bolus.model.json"),
        ),
        (
            "generic_ode/transit",
            fixture("generic_ode_transit_fixed_n.model.json"),
        ),
        (
            "matrix_exponential",
            fixture("two_compartment_matrix_exponential.model.json"),
        ),
        (
            "michaelis_menten",
            fixture("one_compartment_michaelis_menten_multi_dose.model.json"),
        ),
        (
            "zero_order_elimination",
            fixture("one_compartment_zero_order_elimination_multi_dose.model.json"),
        ),
    ]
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

/// One dose of the named shape at t = 0 and one observation at t = 2.
fn subject(shape: &str) -> SubjectEvents {
    let (administration, finite) = match shape {
        "iv_bolus" => (DoseAdministration::Iv, false),
        "iv_infusion" => (DoseAdministration::Iv, true),
        "extravascular_instantaneous" => (DoseAdministration::Extravascular, false),
        "extravascular_finite" => (DoseAdministration::Extravascular, true),
        other => panic!("unknown shape {other}"),
    };
    compile_events(&[
        record(
            0,
            0.0,
            EventKind::Dose {
                administration,
                amount: Some(100.0),
                rate: finite.then_some(50.0),
                duration: None,
                lag: None,
                bioavailability: None,
                tags: Default::default(),
            },
        ),
        record(1, 2.0, EventKind::Observation { value: 1.0 }),
    ])
    .unwrap()
    .subjects
    .remove(0)
}

fn outcome<T>(result: Result<T, MantraError>) -> String {
    match result {
        Ok(_) => "accept".into(),
        Err(MantraError::Validation(_)) => "reject:Validation".into(),
        Err(MantraError::Unsupported(_)) => "reject:Unsupported".into(),
        Err(other) => format!("reject:other:{:?}", std::mem::discriminant(&other)),
    }
}

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/route_acceptance_matrix.json")
}

#[test]
fn every_kernel_and_legacy_declaration_accepts_the_recorded_dose_shapes() {
    let solver = GenericOdeSolverPolicy::default();
    let mut actual = BTreeMap::new();
    for (name, document) in models() {
        let plan = plan_of(&document);
        let eta = vec![0.0; plan.eta_dimension()];
        for shape in [
            "iv_bolus",
            "iv_infusion",
            "extravascular_instantaneous",
            "extravascular_finite",
        ] {
            let subject = subject(shape);
            let mut put = |entry: &str, value: String| {
                actual.insert(format!("{name}/{shape}/{entry}"), value);
            };
            put(
                "value",
                outcome(simulate_subject(&plan, &subject, &eta, solver)),
            );
            put(
                "first_order",
                outcome(simulate_subject_with_sensitivities(
                    &plan, &subject, &eta, solver,
                )),
            );
            put(
                "joint_second_order",
                outcome(simulate_subject_with_joint_second_order_sensitivities(
                    &plan, &subject, &eta, solver,
                )),
            );
        }
    }
    let _ = GradingPolicy::Dense;
    let path = golden_path();
    if std::env::var_os("MANTRA_UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&actual).unwrap() + "\n").unwrap();
        return;
    }
    let expected: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(&path).expect("golden file")).unwrap();
    let mut differences = Vec::new();
    for (key, want) in &expected {
        match actual.get(key) {
            Some(got) if got == want => {}
            Some(got) => differences.push(format!("{key}: recorded {want}, now {got}")),
            None => differences.push(format!("{key}: no longer produced")),
        }
    }
    for key in actual.keys().filter(|key| !expected.contains_key(*key)) {
        differences.push(format!("{key}: not in the golden file"));
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}
