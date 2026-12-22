//! SBML export (issue #329, slice 3, `docs/exchange.md`): a package written as SBML and read back
//! by the import simulates as the package did, by declared reactions and by rate rules; what SBML
//! cannot hold is lossy by name, and what the export does not write is refused by name.

use mantra_data::{compile_event_document, load_event_document};
use mantra_engine::simulate_subject;
use mantra_exchange::{export_sbml, import_sbml, SbmlExportRequest, SbmlImportRequest};
use mantra_interop::TranslationClass;
use mantra_model::{load_model_package, ExecutableModelPlan, GenericOdeSolverPolicy};
use serde_json::{json, Value};

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(path: &str) -> Value {
    let bytes = std::fs::read(root().join(path)).unwrap();
    serde_json::to_value(load_model_package(&bytes).unwrap().package).unwrap()
}

fn plan(package: &Value) -> ExecutableModelPlan {
    load_model_package(&serde_json::to_vec(package).unwrap())
        .unwrap_or_else(|e| panic!("{e}\n{package:#}"))
        .package
        .compile()
        .unwrap_or_else(|e| panic!("{e}\n{package:#}"))
}

/// The endpoint `endpoint`'s predictions at `times` (h).
fn predicted(plan: &ExecutableModelPlan, endpoint: &str, times: &[f64]) -> Vec<f64> {
    let records: Vec<Value> = times
        .iter()
        .enumerate()
        .map(|(row, t)| {
            json!({"subject": "s", "time": t, "order": 0, "source_row": row,
                   "kind": "observation", "endpoint": endpoint, "value": 1.0})
        })
        .collect();
    let events = json!({"schema_version": "mantra.events/v1alpha5",
                        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
                        "records": records});
    let document = load_event_document(&serde_json::to_vec(&events).unwrap())
        .unwrap()
        .document;
    let population = compile_event_document(&document).unwrap();
    simulate_subject(
        plan,
        &population.subjects[0],
        &[],
        GenericOdeSolverPolicy::default(),
    )
    .unwrap()
    .into_iter()
    .map(|p| p.prediction)
    .collect()
}

/// Exports `package`, imports the document back observing every output, and compares each
/// endpoint that reads an output with the output read back.
fn round_trip(package: &Value) -> (Value, mantra_exchange::SbmlExport) {
    let exported = export_sbml(
        package,
        &SbmlExportRequest {
            allow_lossy: true,
            ..Default::default()
        },
    )
    .unwrap();
    let outputs: Vec<String> = package["scientific_model"]["interface"]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o["id"].as_str().unwrap().to_string())
        .collect();
    let imported = import_sbml(
        &exported.document,
        &SbmlImportRequest {
            observe: outputs.clone(),
            allow_lossy: true,
            ..SbmlImportRequest::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}\n{}", exported.document));
    let (original, again) = (plan(package), plan(&imported.package));
    let times = [0.0, 0.25, 1.0, 2.5, 6.0, 12.0];
    for endpoint in package["scientific_model"]["endpoints"].as_array().unwrap() {
        let Some(output) = endpoint["prediction"]["output"]["id"].as_str() else {
            continue;
        };
        let before = predicted(&original, endpoint["id"].as_str().unwrap(), &times);
        let after = predicted(&again, output, &times);
        for (i, t) in times.iter().enumerate() {
            let scale = before[i].abs().max(1e-12);
            assert!(
                (before[i] - after[i]).abs() <= 1e-6 * scale,
                "{output} at {t}: {} before, {} after\n{}",
                before[i],
                after[i],
                exported.document
            );
        }
    }
    (imported.package, exported)
}

/// Replaces each covariate read by a fixed parameter `<id>_value` declared in `units`: SBML has no
/// per-subject data, and the export refuses a covariate by name.
fn without_covariates(value: &mut Value) {
    match value {
        Value::Object(map) if map.get("op").and_then(Value::as_str) == Some("covariate") => {
            let id = format!("{}_value", map["id"].as_str().unwrap());
            *value = json!({"op": "fixed", "id": id});
        }
        Value::Object(map) => map.values_mut().for_each(without_covariates),
        Value::Array(items) => items.iter_mut().for_each(without_covariates),
        _ => {}
    }
}

#[test]
fn a_reaction_network_round_trips_through_sbml() {
    let mut package = fixture("fixtures/reactions/ligand_receptor_signal.model.json");
    let refused = export_sbml(
        &package,
        &SbmlExportRequest {
            allow_lossy: true,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        refused.contains("has no SBML form unless the caller sets its value"),
        "{refused}"
    );
    without_covariates(&mut package["scientific_model"]["individual_parameters"]);
    let parameters = package["scientific_model"]["parameters"]
        .as_array_mut()
        .unwrap();
    for (id, value, unit) in [("L0_value", 3.0, "nmol/L"), ("INHIB_value", 0.0, "1")] {
        parameters.push(json!({"id": id, "value": value, "unit": {"symbol": unit},
                               "domain": "real", "role": "structural"}));
    }
    let (imported, exported) = round_trip(&package);
    // The reactions are written and read back as reactions.
    let declared = package["scientific_model"]["components"][0]["reactions"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(
        imported["scientific_model"]["components"][0]["reactions"]
            .as_array()
            .unwrap()
            .len(),
        declared
    );
    assert_eq!(exported.document.matches("<reaction ").count(), declared);
    assert_eq!(exported.document.matches("<rateRule").count(), 0);
    // Endpoints and dosing are lost by name; the reactions are exact.
    let lossy: Vec<&str> = exported
        .certificate
        .entries
        .iter()
        .filter(|e| matches!(e.class, TranslationClass::Lossy))
        .map(|e| e.construct.as_str())
        .collect();
    assert!(
        lossy.contains(&"endpoints") && lossy.contains(&"dosing"),
        "{lossy:?}"
    );
    assert!(exported.certificate.accepted());
    // Byte determinism.
    let again = export_sbml(
        &package,
        &SbmlExportRequest {
            allow_lossy: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(again.document, exported.document);
}

#[test]
fn derivatives_without_reactions_round_trip_as_rate_rules() {
    let mut package = fixture("fixtures/reactions/reversible.model.json");
    let component = &mut package["scientific_model"]["components"][0];
    component
        .as_object_mut()
        .unwrap()
        .remove("reactions")
        .unwrap();
    component["initial_state"] = json!({"A": {"source": "literal", "value": 5.0}});
    let (_, exported) = round_trip(&package);
    assert_eq!(exported.document.matches("<rateRule").count(), 2);
    assert_eq!(exported.document.matches("<reaction ").count(), 0);
    // An output sharing a state's id: SBML has one namespace, so the species is renamed.
    package["scientific_model"]["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "A", "expression": {"op": "state", "id": "A"}}));
    let renamed = export_sbml(
        &package,
        &SbmlExportRequest {
            allow_lossy: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(renamed.document.contains(r#"<species id="A_state""#));
    assert!(renamed
        .document
        .contains(r#"<rateRule variable="A_state">"#));
    assert!(renamed.document.contains(
        r#"<assignmentRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>A_state</ci>"#
    ));
    assert!(renamed
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "species ids"
            && matches!(e.class, TranslationClass::EquivalentRewrite)));
}

#[test]
fn algebraic_variables_round_trip_as_algebraic_rules() {
    // Issue #22: the reversible pair with its back flux `Z = KR * B` held as an algebraic
    // variable, so the dynamics read the constraint's root; the guess is off the root.
    let mut package = fixture("fixtures/reactions/reversible.model.json");
    let component = &mut package["scientific_model"]["components"][0];
    component
        .as_object_mut()
        .unwrap()
        .remove("reactions")
        .unwrap();
    // A held state `H` (derivative zero, in no reaction) that the constraint reads: SBML needs it
    // a constant species, or the rule reads two undetermined symbols (Test Suite case 00555).
    component["initial_state"] = json!({"A": {"source": "literal", "value": 5.0},
                                        "H": {"source": "literal", "value": 2.0}});
    component["compartments"] = json!(["A", "B", "H"]);
    component["state_units"]["H"] = json!({"symbol": "mg"});
    let forward = json!({"op": "multiply", "args": [{"op": "fixed", "id": "KF"},
                                                    {"op": "state", "id": "A"}]});
    let z = json!({"op": "state", "id": "Z"});
    component["derivatives"] = json!([
        {"op": "subtract", "left": z, "right": forward},
        {"op": "subtract", "left": forward, "right": z},
        {"op": "constant", "value": 0.0}
    ]);
    // 0 = H Z - KR B H, so Z = KR B while H is not zero.
    component["algebraic"] = json!([{
        "id": "Z",
        "unit": {"symbol": "mg/h"},
        "constraint": {"op": "subtract",
                       "left": {"op": "multiply", "args": [{"op": "state", "id": "H"}, z]},
                       "right": {"op": "multiply", "args": [{"op": "fixed", "id": "KR"},
                                                            {"op": "state", "id": "B"},
                                                            {"op": "state", "id": "H"}]}},
        "guess": 0.5
    }]);
    // An output sharing the variable's id, observed: SBML has one namespace, so the variable is
    // written `Z_state` (as the import of SBML Test Suite case 00182 names its output).
    let model = &mut package["scientific_model"];
    model["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "Z", "expression": z}));
    model["parameters"].as_array_mut().unwrap().push(
        json!({"id": "SD_Z", "value": 0.05, "unit": {"symbol": "mg/h"}, "domain": "nonnegative",
               "role": "residual"}),
    );
    model["endpoints"].as_array_mut().unwrap().push(json!({
        "id": "Z_OBS", "component": "AB", "unit": {"symbol": "mg/h"},
        "prediction": {"output": {"id": "Z"}},
        "likelihood": {"kind": "additive_normal", "sigma_add": "SD_Z"}
    }));
    let (again, exported) = round_trip(&package);
    assert_eq!(exported.document.matches("<algebraicRule>").count(), 1);
    assert_eq!(exported.document.matches("<rateRule").count(), 2);
    let held = exported
        .document
        .split(r#"<species id="H""#)
        .nth(1)
        .unwrap();
    let held = &held[..held.find("/>").unwrap()];
    assert!(held.ends_with(r#"constant="true""#), "{held}");
    assert!(
        exported
            .document
            .contains(r#"<parameter id="Z_state" value="0.5" units="#),
        "{}",
        exported.document
    );
    assert!(exported
        .certificate
        .entries
        .iter()
        .any(|e| e.construct == "algebraic" && matches!(e.class, TranslationClass::Exact)));
    let read_back = &again["scientific_model"]["components"][0]["algebraic"];
    assert_eq!(read_back[0]["id"], "Z_state", "{read_back:#}");
    assert_eq!(read_back[0]["guess"], 0.5, "{read_back:#}");
}

#[test]
fn what_sbml_export_does_not_write_is_refused_by_name() {
    let reversible = fixture("fixtures/reactions/reversible.model.json");
    let strict = SbmlExportRequest {
        allow_lossy: false,
        ..Default::default()
    };
    let lossy = export_sbml(&reversible, &strict).unwrap_err();
    assert!(lossy.contains("pass --allow-lossy"), "{lossy}");
    assert!(lossy.contains("endpoints"), "{lossy}");
    let allow = SbmlExportRequest {
        allow_lossy: true,
        ..Default::default()
    };
    let analytical = fixture("fixtures/one_compartment_oral.model.json");
    let refused = export_sbml(&analytical, &allow).unwrap_err();
    assert!(
        refused.contains("writes a `generic_ode` component"),
        "{refused}"
    );
    let algebra = fixture("fixtures/generic_ode_michaelis_menten_linear_algebra.model.json");
    let refused = export_sbml(&algebra, &allow).unwrap_err();
    assert!(refused.contains("no MathML form"), "{refused}");
    let mut renamed = reversible.clone();
    renamed["scientific_model"]["parameters"][0]["id"] = json!("k.f");
    let refused = export_sbml(&renamed, &allow).unwrap_err();
    assert!(refused.contains("is not an SBML identifier"), "{refused}");
    let mut events = reversible.clone();
    events["scientific_model"]["model_events"] = json!([{"id": "x"}]);
    let refused = export_sbml(&events, &allow).unwrap_err();
    assert!(refused.contains("declares `model_events`"), "{refused}");
}
