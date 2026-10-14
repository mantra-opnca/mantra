//! Issue #34: flattening a composition. The numerical agreement of each flattened composition
//! with a monolith written by hand is `validation/model_composition`'s flatten oracle; these hold
//! what the flattening records and what it refuses.

use std::collections::BTreeMap;

use mantra_model::composition::document::ModelComposition;
use mantra_model::composition::flatten::flatten;
use mantra_model::{load_model_package, ModelPackage, StructuralComponent};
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
    assert!(record.links[0].unit_checked);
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
fn a_processing_node_is_a_state_a_link_reads() {
    let (document, children) = composition("auc_driven");
    let flattened = run(&document, &children).unwrap();
    assert_eq!(
        flattened.record.processing,
        vec!["processing.AUC".to_string()]
    );
    let StructuralComponent::GenericOde { compartments, .. } =
        &flattened.package.scientific_model.components[0]
    else {
        panic!("a composite is a generic_ode");
    };
    assert_eq!(compartments.last().unwrap().0, "processing.AUC");
}
