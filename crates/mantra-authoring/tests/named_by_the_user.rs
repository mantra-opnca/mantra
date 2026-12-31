//! A builder that creates a few declarations takes their names (issue #507): the ones given are
//! the ones written, everywhere they are read, and a name for each is required once any is given.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::ModelPackage;
use serde_json::{json, Value};

const ORAL: &[u8] = include_bytes!("../../../fixtures/one_compartment_oral.model.json");

fn applied(operation: Value) -> Result<ModelPackage, String> {
    let operation: TransformOperation = serde_json::from_value(operation).unwrap();
    let applied = apply_operations(ORAL, &[operation], Gate::Compile).map_err(|e| e.to_string())?;
    Ok(serde_json::from_slice(&applied.bytes).unwrap())
}

fn model(package: &ModelPackage) -> Value {
    serde_json::to_value(&package.scientific_model).unwrap()
}

fn ids(list: &Value) -> Vec<&str> {
    list.as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect()
}

#[test]
fn a_peripheral_is_read_through_the_individual_parameters_named_for_it() {
    let parameter = |id: &str, value: f64, unit: &str| json!({"id": id, "value": value, "unit": unit, "domain": "positive"});
    let operation = |individuals: Value| {
        let mut operation = json!({
            "kind": "add_peripheral",
            "clearance": parameter("Q", 2.0, "L/h"),
            "volume": parameter("V2", 30.0, "L"),
        });
        if !individuals.is_null() {
            operation["individuals"] = individuals;
        }
        operation
    };
    let named = model(&applied(operation(json!(["exchange", "tissue"]))).unwrap());
    let peripheral = &named["components"][0]["peripherals"][0];
    assert_eq!(peripheral["clearance"], "exchange");
    assert_eq!(peripheral["volume"], "tissue");
    let declared = ids(&named["individual_parameters"]);
    assert!(declared.contains(&"exchange") && declared.contains(&"tissue"));
    assert!(!declared.contains(&"Q_i") && !declared.contains(&"V2_i"));

    let default = model(&applied(operation(Value::Null)).unwrap());
    assert_eq!(
        default["components"][0]["peripherals"][0]["clearance"],
        "Q_i"
    );
}

#[test]
fn lumped_occasion_effects_take_the_names_given_in_occasion_order() {
    let operation = |effects: Value| {
        json!({
            "kind": "add_iov_lumped", "id": "IOV_CL", "individual_parameter": "CL_i",
            "block": "IIV", "max_groups": 2, "variance": 0.04, "effects": effects,
            "rule": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"},
                     "before_first_boundary": "own_occasion"},
        })
    };
    let written = model(&applied(operation(json!(["first_visit", "second_visit"]))).unwrap());
    assert_eq!(
        written["iov_lumped"][0]["group_etas"],
        json!(["first_visit", "second_visit"])
    );
    let effects = written["random_effects"][0]["effects"].to_string();
    assert!(
        effects.contains("first_visit") && !effects.contains("OCC1"),
        "{effects}"
    );
    let refused = applied(operation(json!(["only_one"]))).unwrap_err();
    assert!(
        refused.contains("1 effects are named for 2 occasion groups"),
        "{refused}"
    );
}

#[test]
fn a_mixture_s_class_parameters_take_the_names_given_in_class_order() {
    let operation = |ids: Value| {
        json!({
            "kind": "add_population_mixture", "id": "METABOLISM", "classes": ["SLOW", "FAST"],
            "weights": {"kind": "fit", "initial": [0.3, 0.7]},
            "split": [{"parameter": "CL", "values": [2.0, 6.0], "ids": ids}],
        })
    };
    let written = applied(operation(json!(["poor_clearance", "good_clearance"]))).unwrap();
    let written = model(&written);
    let parameters = written["parameters"].as_array().unwrap();
    let value = |id: &str| {
        parameters
            .iter()
            .find(|p| p["id"] == id)
            .map(|p| p["value"].as_f64().unwrap())
    };
    assert_eq!(value("poor_clearance"), Some(2.0));
    assert_eq!(value("good_clearance"), Some(6.0));
    assert_eq!(value("CL_SLOW"), None);
    // Each class reads its own: the first class's branch its parameter, the last the other.
    let clearance = written["individual_parameters"][0]["expression"].to_string();
    let (then, otherwise) = clearance.split_once("poor_clearance").unwrap();
    assert!(
        then.contains("SLOW") || otherwise.contains("SLOW"),
        "{clearance}"
    );
    assert!(clearance.contains("good_clearance"), "{clearance}");
    let refused = applied(operation(json!(["poor_clearance"]))).unwrap_err();
    assert!(
        refused.contains("names 1 class parameters for 2 classes"),
        "{refused}"
    );
}
