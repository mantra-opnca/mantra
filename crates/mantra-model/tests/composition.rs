//! Issue #34: flattening a composition. The numerical agreement of each flattened composition
//! with a monolith written by hand is `validation/model_composition`'s flatten oracle; these hold
//! what the flattening records and what it refuses.

use std::collections::BTreeMap;

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::{load_model_package, ModelPackage, StructuralComponent};
use mantra_types::SemanticId;
use serde_json::{json, Value};

fn root(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root(path)).unwrap()).unwrap()
}

fn composition(name: &str) -> (Value, BTreeMap<String, Value>) {
    let document = read(&format!(
        "validation/model_composition/fixtures/{name}.composition.json"
    ));
    let children = document["children"]
        .as_array()
        .unwrap()
        .iter()
        .map(|child| {
            (
                child["namespace"].as_str().unwrap().to_string(),
                read(child["source"].as_str().unwrap()),
            )
        })
        .collect();
    (document, children)
}

fn run(
    document: &Value,
    children: &BTreeMap<String, Value>,
) -> mantra_types::Result<mantra_model::composition::flatten::FlattenedComposition> {
    let document: ModelComposition = serde_json::from_value(document.clone()).unwrap();
    let packages: BTreeMap<String, ModelPackage> = children
        .iter()
        .map(|(namespace, value)| {
            let bytes = serde_json::to_vec(value).unwrap();
            (
                namespace.clone(),
                load_model_package(&bytes).unwrap().package,
            )
        })
        .collect();
    flatten(&document, &packages)
}

/// Pins each child to the hash it has now, so a mutation fails for its own reason.
fn repin(document: &mut Value, children: &BTreeMap<String, Value>) {
    for child in document["children"].as_array_mut().unwrap() {
        let namespace = child["namespace"].as_str().unwrap();
        let bytes = serde_json::to_vec(&children[namespace]).unwrap();
        let package = load_model_package(&bytes).unwrap().package;
        child["semantic_hash"] = json!(package.semantic_hash().unwrap());
    }
}

#[test]
fn a_linked_composition_records_its_link_owner_and_independent_groups() {
    let (document, children) = composition("pkpd_effect_emax");
    let flattened = run(&document, &children).unwrap();
    let record = &flattened.record;
    assert_eq!(record.dose_owner, "pk");
    assert_eq!(record.links.len(), 1);
    assert!(record.disconnected.is_empty() && record.feedback.is_empty());
    assert_eq!(record.children[0].lowering.kind, "one_compartment_linear");
    let model = &flattened.package.scientific_model;
    let ids: Vec<&str> = model.endpoints.iter().map(|e| e.id.0.as_str()).collect();
    assert_eq!(ids, ["pk.CONC", "pd.EFFECT"]);
    let Some(mantra_model::CovarianceStructure::BlockDiagonal { blocks }) =
        &model.random_effects[0].structure
    else {
        panic!("the composite Omega is block-diagonal by child");
    };
    assert_eq!(blocks.len(), 2);
    // No covariate the link replaced is read any more.
    let text = serde_json::to_string(model).unwrap();
    assert!(!text.contains(r#""op":"covariate","id":"CP""#), "{text}");
    flattened.package.compile().unwrap();
}

#[test]
fn feedback_through_a_state_is_recorded_and_its_parameter_written_into_the_derivatives() {
    let (document, children) = composition("autoinduction");
    let flattened = run(&document, &children).unwrap();
    assert_eq!(
        flattened.record.feedback,
        vec![vec!["pk".to_string(), "enz".to_string()]]
    );
    assert_eq!(
        flattened.record.children[0].inlined_individual_parameters,
        vec!["pk.CL_i".to_string()]
    );
    let model = &flattened.package.scientific_model;
    assert!(model
        .individual_parameters
        .iter()
        .all(|p| p.id.0 != "pk.CL_i"));
    let StructuralComponent::GenericOde { derivatives, .. } = &model.components[0] else {
        panic!("a composite is a generic_ode");
    };
    let text = serde_json::to_string(derivatives).unwrap();
    assert!(
        text.contains(r#""id":"enz.E""#),
        "the enzyme state drives the PK balance"
    );
}

#[test]
fn a_composition_names_its_children_by_hash_and_its_identity_ignores_where_they_were_found() {
    let (document, children) = composition("pkpd_effect_emax");
    let parsed: ModelComposition = serde_json::from_value(document.clone()).unwrap();
    let mut moved = parsed.clone();
    for child in &mut moved.children {
        child.source = Some("elsewhere".into());
    }
    assert_eq!(
        parsed.semantic_hash().unwrap(),
        moved.semantic_hash().unwrap()
    );

    let mut changed = children.clone();
    changed.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["value"] = json!(0.9);
    let error = run(&document, &changed).err().unwrap().to_string();
    assert!(error.contains("pinned to semantic hash"), "{error}");
}

#[test]
fn a_link_in_the_wrong_unit_and_a_loop_without_a_state_are_refused() {
    let (mut document, mut children) = composition("pkpd_effect_emax");
    children.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"][0]["unit"] =
        json!({"symbol": "ug/L"});
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("give the link a scale"), "{error}");
    // With the conversion declared, it flattens.
    document["links"][0]["scale"] = json!({"value": 1000.0, "unit": {"symbol": "ug/mg"}});
    run(&document, &children).unwrap();
    // A scale is a conversion, so its value is checked against its unit: `1 ug/mg` is a
    // thousandth, and a bare `1000` with no unit to say what it converts is no conversion.
    for scale in [
        json!({"value": 1.0, "unit": {"symbol": "ug/mg"}}),
        json!({"value": 1000.0, "unit": {"symbol": "1"}}),
        json!({"value": 1000.0, "unit": {"symbol": "ug/L"}}),
    ] {
        document["links"][0]["scale"] = scale.clone();
        let error = run(&document, &children).err().unwrap().to_string();
        assert!(
            error.contains("is not a unit conversion") && error.contains("the factor is 1000"),
            "{scale}: {error}"
        );
    }
    // Units are compared by the unit engine, not by their spelling.
    children.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"][0]["unit"] =
        json!({"symbol": "ug/mL"});
    document["links"][0]
        .as_object_mut()
        .unwrap()
        .remove("scale");
    repin(&mut document, &children);
    run(&document, &children).unwrap();
    // An output a link reads declares its unit, or the link could not be checked.
    children.get_mut("pk").unwrap()["scientific_model"]["interface"]["outputs"][0]
        .as_object_mut()
        .unwrap()
        .remove("unit");
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("declares no unit"), "{error}");

    let (mut document, mut children) = composition("pkpd_effect_emax");
    let mut pd = children["pd"].clone();
    pd["scientific_model"]["interface"]["outputs"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "PASS", "unit": {"symbol": "mg/L"},
                     "expression": {"op": "covariate", "id": "CP"}}));
    children.insert("pd".into(), pd.clone());
    children.insert("pd2".into(), pd);
    document["children"]
        .as_array_mut()
        .unwrap()
        .push(json!({"namespace": "pd2", "semantic_hash": ""}));
    document["links"] = json!([
        {"from": {"child": "pd", "port": "PASS"}, "to": {"child": "pd2", "port": "CP_IN"}},
        {"from": {"child": "pd2", "port": "PASS"}, "to": {"child": "pd", "port": "CP_IN"}}]);
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("algebraic loop"), "{error}");
}

#[test]
fn an_integral_is_its_source_times_a_time_on_the_model_time_axis() {
    let (mut document, mut children) = composition("auc_driven");
    let integral = |unit: &str| {
        json!({"kind": "integral", "id": "AUC2", "from": {"child": "pk", "port": "CP"},
               "unit": {"symbol": unit}})
    };
    document["processing"]
        .as_array_mut()
        .unwrap()
        .push(integral("mg/L"));
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(
        error.contains("not its source's unit (mg/L) times a time"),
        "{error}"
    );

    // Which time is the model's to say. Once the PK child declares its concentration's unit, its
    // lowered states are amounts in mg and its derivatives imply hours, so an integral in minutes
    // is refused by the flattened model's unit check; in hours it flattens, and the integral's
    // state carries its unit.
    children.get_mut("pk").unwrap()["scientific_model"]["endpoints"][0]["unit"] =
        json!({"symbol": "mg/L"});
    repin(&mut document, &children);
    document["processing"][1] = integral("mg.min/L");
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("one solve has one time unit"), "{error}");
    document["processing"][1] = integral("h.mg/L");
    let flattened = run(&document, &children).unwrap();
    let StructuralComponent::GenericOde { state_units, .. } =
        &flattened.package.scientific_model.components[0]
    else {
        panic!("a composite is a generic_ode");
    };
    assert_eq!(
        state_units[&SemanticId("processing.AUC2".into())].symbol,
        "h.mg/L"
    );
    assert!(state_units.contains_key(&SemanticId("pk.central".into())));
    let plan = flattened.package.compile().unwrap();
    assert!(
        plan.unit_report
            .implied_time_units
            .iter()
            .any(|(label, _)| label.contains("processing.AUC2")),
        "{:?}",
        plan.unit_report
    );
}

#[test]
fn shared_parameters_and_shared_data_covariates_agree_on_their_unit_by_the_engine() {
    let (mut document, mut children) = composition("pkpd_effect_emax");
    // Two children read body weight from the data: one port remains, in a unit both agree on.
    for child in ["pk", "pd"] {
        let parameter =
            &mut children.get_mut(child).unwrap()["scientific_model"]["individual_parameters"][0];
        let expression = parameter["expression"].take();
        parameter["expression"] = json!({"op": "multiply", "args": [expression,
            {"op": "pow", "base": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                   "denominator": {"op": "constant", "value": 70.0}},
             "exponent": {"op": "constant", "value": 0.75}}]});
    }
    children.get_mut("pk").unwrap()["scientific_model"]["interface"]["inputs"] =
        json!([{"id": "WT_IN", "covariate": "WT", "unit": {"symbol": "kg"}}]);
    let mut pd_inputs = children["pd"]["scientific_model"]["interface"]["inputs"].clone();
    pd_inputs
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "WT_IN", "covariate": "WT", "unit": {"symbol": "10^3.g"}}));
    children.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"] = pd_inputs.clone();
    repin(&mut document, &children);
    let flattened = run(&document, &children).unwrap();
    let inputs = &flattened
        .package
        .scientific_model
        .interface
        .as_ref()
        .unwrap()
        .inputs;
    assert_eq!(
        inputs
            .iter()
            .filter(|p| p.covariate == SemanticId("WT".into()))
            .count(),
        1
    );
    pd_inputs[1]["unit"] = json!({"symbol": "g"});
    children.get_mut("pd").unwrap()["scientific_model"]["interface"]["inputs"] = pd_inputs;
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("must agree on its unit"), "{error}");

    // A shared parameter's members may spell one unit two ways, but not declare two.
    let (mut document, mut children) = composition("pkpd_effect_emax");
    document["shared_parameters"] = json!([{"id": "K", "value": 0.4, "members": [
        {"child": "pk", "parameter": "KA"}, {"child": "pd", "parameter": "KE0"}]}]);
    children.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["unit"] =
        json!({"symbol": "h-1"});
    repin(&mut document, &children);
    run(&document, &children).unwrap();
    children.get_mut("pd").unwrap()["scientific_model"]["parameters"][0]["unit"] =
        json!({"symbol": "1/min"});
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(
        error.contains("differ in unit (1/h against 1/min)"),
        "{error}"
    );
}

#[test]
fn a_processing_node_is_a_state_a_link_reads() {
    let (document, children) = composition("auc_driven");
    let flattened = run(&document, &children).unwrap();
    let ids: Vec<&str> = flattened
        .record
        .processing
        .iter()
        .map(|node| node.id.as_str())
        .collect();
    assert_eq!(ids, vec!["processing.AUC"]);
    assert_eq!(flattened.record.processing[0].kind, "integral");
    assert!(flattened.record.processing[0]
        .meaning
        .contains("cumulative integral from the state start"));
    // The node's source child drives the child that reads it: neither is disconnected.
    assert!(flattened.record.disconnected.is_empty());
    let StructuralComponent::GenericOde { compartments, .. } =
        &flattened.package.scientific_model.components[0]
    else {
        panic!("a composite is a generic_ode");
    };
    assert_eq!(compartments.last().unwrap().0, "processing.AUC");
}

fn opioids() -> Value {
    read("fixtures/opioids.unit-definitions.json")
}

/// Issue #240: a link may declare its conversion by units, read under the composition's and the
/// children's unit definitions, and flattens to a `conversion_factor` leaf.
#[test]
fn a_link_declares_its_conversion_by_units_under_the_definitions_in_scope() {
    let (mut document, mut children) = composition("pkpd_effect_emax");
    // The PD child reads the concentration in nmol of morphine per litre.
    let pd = children.get_mut("pd").unwrap();
    pd["scientific_model"]["interface"]["inputs"][0]["unit"] =
        json!({"symbol": "nmol{morphine}/L"});
    for list in ["parameters", "individual_parameters"] {
        for p in pd["scientific_model"][list].as_array_mut().unwrap() {
            if p["unit"]["symbol"] == "mg/L" {
                p["unit"] = json!({"symbol": "nmol{morphine}/L"});
            }
        }
    }
    children.get_mut("pk").unwrap()["scientific_model"]["interface"]["outputs"][0]["unit"] =
        json!({"symbol": "mg{morphine}/L"});
    document["unit_definitions"] = opioids();
    repin(&mut document, &children);
    // Without a conversion the units disagree, and the refusal names the declared factor.
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(
        error.contains("give the link a scale or a conversion") && error.contains("3504.59"),
        "{error}"
    );
    // A literal scale cannot state a molar mass: `1e6/285.34 nmol/mg` is not a unit conversion.
    document["links"][0]["scale"] = json!({"value": 1e6 / 285.34, "unit": {"symbol": "nmol/mg"}});
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("not a unit conversion"), "{error}");
    // Both at once is refused.
    document["links"][0]["conversion"] =
        json!({"from": {"symbol": "mg{morphine}"}, "to": {"symbol": "nmol{morphine}"}});
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("both a scale and a conversion"), "{error}");
    document["links"][0]
        .as_object_mut()
        .unwrap()
        .remove("scale");
    let flattened = run(&document, &children).unwrap();
    let model = &flattened.package.scientific_model;
    assert!(model.unit_definitions.is_some());
    assert!(serde_json::to_string(&model.components)
        .unwrap()
        .contains("conversion_factor"));
    flattened.package.compile().unwrap();
    // Another substance's molar mass does not convert morphine.
    document["links"][0]["conversion"] =
        json!({"from": {"symbol": "mg{oxycodone}"}, "to": {"symbol": "nmol{oxycodone}"}});
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("not the input's"), "{error}");
    // Nor does a substance no definition declares.
    document["links"][0]["conversion"] =
        json!({"from": {"symbol": "mg{codeine}"}, "to": {"symbol": "nmol{codeine}"}});
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(error.contains("no conversion"), "{error}");
    // A child that declares morphine differently is refused by name.
    let mut other = opioids();
    other["substances"][0]["molar_mass"]["value"] = json!(285.0);
    children.get_mut("pd").unwrap()["scientific_model"]["unit_definitions"] = other;
    repin(&mut document, &children);
    let error = run(&document, &children).err().unwrap().to_string();
    assert!(
        error.contains("child pd's unit definitions disagree") && error.contains("morphine"),
        "{error}"
    );
}
