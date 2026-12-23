//! `apply_network` (issue #447): what it writes, and each refusal by its own words.

use serde_json::{json, Value};

use crate::test_support::fixture;
use crate::{apply_operations, Gate, TransformOperation, NETWORK_EDIT_SCHEMA};
use mantra_model::ModelPackage;

const ORAL: &str = "fixtures/one_compartment_oral.model.json";
const NEURAL: &str = "fixtures/neural_covariate.model.json";

fn digest(bytes: &[u8]) -> String {
    let package: ModelPackage = serde_json::from_slice(bytes).unwrap();
    package.package_hash().unwrap()
}

fn base(name: &str) -> Vec<u8> {
    crate::package_document(&fixture(name), Gate::Compile)
        .unwrap()
        .to_string()
        .into_bytes()
}

/// `1 + 0.2 tanh((WT - 70) / 15)` on clearance: one programmed unit.
fn weight_edit(base: &[u8], action: &str, id: &str) -> Value {
    json!({
        "schema_version": NETWORK_EDIT_SCHEMA,
        "base_digest": digest(base),
        "action": action,
        "network": {
            "id": id,
            "inputs": [{"id": "WT", "unit": {"symbol": "kg"}, "center": 70.0, "scale": 15.0}],
            "layers": [{"kind": "dense", "width": 1, "activation": "tanh",
                        "weights": [{"constant": 1.0}]}],
            "outputs": [{"id": "EFFECT", "unit": {"symbol": "1"}, "transform": "identity",
                         "offset": 1.0, "scale": 0.2}]
        },
        "calls": [{"site": {"kind": "individual_parameter", "id": "CL_i"},
                   "expression": {"op": "multiply", "args": [
                       {"op": "fixed", "id": "CL"},
                       {"op": "network", "network": id, "output": "EFFECT",
                        "inputs": [{"op": "covariate", "id": "WT"}]},
                       {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_CL"}}]}}],
        "reads": ["WT"]
    })
}

/// Two inputs into two units, whose weights read by columns are another network.
fn two_input_edit(base: &[u8]) -> Value {
    let mut edit = weight_edit(base, "insert", "N");
    edit["network"]["inputs"] = json!([
        {"id": "WT", "unit": {"symbol": "kg"}, "center": 0.0, "scale": 100.0},
        {"id": "VOL", "unit": {"symbol": "L"}, "center": 0.0, "scale": 10.0}]);
    edit["network"]["layers"] = json!([
        {"kind": "dense", "width": 2, "activation": "identity",
         "weights": [{"constant": 1.0}, {"constant": 0.0}, {"constant": 0.5}, {"constant": 0.5}]},
        {"kind": "dense", "width": 1, "activation": "identity",
         "weights": [{"constant": 1.0}, {"constant": 2.0}]}]);
    edit["network"]["outputs"][0]["offset"] = json!(0.0);
    edit["network"]["outputs"][0]["scale"] = json!(1.0);
    edit["calls"][0]["expression"]["args"][1]["inputs"] =
        json!([{"op": "covariate", "id": "WT"}, {"op": "fixed", "id": "V"}]);
    edit["reads"] = json!(["WT", "V"]);
    // x = (0.7, 2): units 0.7 and 1.35, output 3.4. By columns the units would be 1.7 and 1.
    edit["checks"] = json!([{"at": {"WT": 70.0, "VOL": 20.0}, "expect": {"EFFECT": 3.4},
                             "tolerance": 1e-12}]);
    edit
}

fn apply(base: &[u8], edit: &Value) -> Result<Vec<u8>, String> {
    let operation: TransformOperation =
        serde_json::from_value(json!({"kind": "apply_network", "edit": edit}))
            .map_err(|e| e.to_string())?;
    apply_operations(base, &[operation], Gate::Load)
        .map(|out| {
            assert!(out.compiles, "{:?}", out.compile_error);
            out.bytes
        })
        .map_err(|e| e.to_string())
}

fn refused(base: &[u8], edit: &Value, words: &str) {
    let error = apply(base, edit).expect_err(words);
    assert!(error.contains(words), "{error}\nwanted: {words}");
}

#[test]
fn a_programmed_network_adds_no_parameter_and_changes_only_its_site() {
    let base = base(ORAL);
    let operation = serde_json::from_value(
        json!({"kind": "apply_network", "edit": weight_edit(&base, "insert", "EFF")}),
    )
    .unwrap();
    let out = apply_operations(&base, &[operation], Gate::Compile).unwrap();
    let paths: Vec<&str> = out.diff.changes.iter().map(|c| c.path.as_str()).collect();
    assert!(
        paths
            .iter()
            .all(|p| p.starts_with("scientific_model.networks")
                || p.starts_with("scientific_model.individual_parameters[id=CL_i].expression")
                || p.starts_with("capability_requirements")),
        "{paths:?}"
    );
    let read = |bytes: &[u8]| -> ModelPackage { serde_json::from_slice(bytes).unwrap() };
    let (before, after) = (read(&base), read(&out.bytes));
    assert_eq!(
        before.scientific_model.parameters,
        after.scientific_model.parameters
    );
    let (old, new) = (before.compile().unwrap(), after.compile().unwrap());
    assert_eq!(old.fixed_parameter_ids, new.fixed_parameter_ids);
    assert!(new.networks[0].parameters.is_empty());
    assert_eq!(after.scientific_model.networks[0].initialization, None);
}

#[test]
fn replacing_a_drawn_network_removes_the_weights_only_it_read() {
    let base = base(NEURAL);
    let mut edit = weight_edit(&base, "replace", "EFF");
    edit["reads"] = json!([]);
    let out: ModelPackage = serde_json::from_slice(&apply(&base, &edit).unwrap()).unwrap();
    let ids: Vec<&str> = out
        .scientific_model
        .parameters
        .iter()
        .map(|p| p.id.0.as_str())
        .collect();
    assert_eq!(ids, ["CL", "V", "Ka", "SIGMA_ADD", "SIGMA_PROP"]);
    refused(
        &base,
        &weight_edit(&base, "insert", "EFF"),
        "already declares a network `EFF`",
    );
    refused(
        &base,
        &weight_edit(&base, "replace", "OTHER"),
        "no network `OTHER` to replace",
    );
}

#[test]
fn a_stale_base_a_recipe_and_a_foreign_schema_are_refused() {
    let base = base(ORAL);
    let mut stale = weight_edit(&base, "insert", "EFF");
    stale["base_digest"] = json!(digest(&self::base(NEURAL)));
    refused(&base, &stale, "the base is stale");
    let mut drawn = weight_edit(&base, "insert", "EFF");
    drawn["network"]["initialization"] =
        json!({"method": "glorot_uniform", "seed": 1, "digest": "sha256:0"});
    refused(&base, &drawn, "declares an initialization");
    let mut foreign = weight_edit(&base, "insert", "EFF");
    foreign["schema_version"] = json!("mantra.network-edit/v0");
    refused(&base, &foreign, "declares schema");
}

#[test]
fn weights_in_the_wrong_order_or_number_are_refused() {
    let base = base(ORAL);
    apply(&base, &two_input_edit(&base)).unwrap();
    let mut columns = two_input_edit(&base);
    columns["network"]["layers"][0]["weights"] =
        json!([{"constant": 1.0}, {"constant": 0.5}, {"constant": 0.0}, {"constant": 0.5}]);
    refused(&base, &columns, "row-major, one row of inputs per unit");
    // A matrix with two readings is not accepted on the author's word.
    let mut untold = two_input_edit(&base);
    untold["checks"] = json!([]);
    refused(&base, &untold, "no check tells the two apart");
    let mut blind = two_input_edit(&base);
    blind["checks"][0] = json!({"at": {"WT": 0.0, "VOL": 0.0}, "expect": {"EFFECT": 0.0},
                                "tolerance": 1e-12});
    refused(&base, &blind, "no check tells the two apart");
    let mut short = two_input_edit(&base);
    short["network"]["layers"][0]["weights"]
        .as_array_mut()
        .unwrap()
        .pop();
    refused(&base, &short, "2 * 2 = 4 weights, got 3");
    let mut other_inputs = two_input_edit(&base);
    other_inputs["checks"][0]["at"] = json!({"WT": 70.0});
    refused(&base, &other_inputs, "gives the inputs");
    let mut loose = two_input_edit(&base);
    loose["checks"][0]["tolerance"] = json!(0.0);
    refused(&base, &loose, "positive tolerance");
    let mut unknown = two_input_edit(&base);
    unknown["checks"][0]["expect"] = json!({"GAIN": 1.0});
    refused(&base, &unknown, "no output of network");
}

#[test]
fn units_scales_and_activations_are_refused_by_name() {
    let base = base(ORAL);
    let with = |pointer: &str, value: Value| {
        let mut edit = weight_edit(&base, "insert", "EFF");
        *edit.pointer_mut(pointer).unwrap() = value;
        edit
    };
    refused(
        &base,
        &with("/network/outputs/0/unit/symbol", json!("L/h")),
        "does not compile",
    );
    refused(
        &base,
        &with("/network/inputs/0/scale", json!(0.0)),
        "finite, nonzero scale",
    );
    refused(
        &base,
        &with("/network/outputs/0/scale", json!(0.0)),
        "finite, nonzero scale",
    );
    refused(
        &base,
        &with("/network/layers/0/activation", json!("relu")),
        "`relu` is refused",
    );
    refused(
        &base,
        &with("/network/layers/0/activation", json!("sin")),
        "unknown variant `sin`",
    );
    // JSON holds no infinity, so a non-finite number is a typed caller's.
    let mut operation: crate::NetworkEdit =
        serde_json::from_value(weight_edit(&base, "insert", "EFF")).unwrap();
    operation.network.inputs[0].scale = f64::INFINITY;
    let error = apply_operations(
        &base,
        &[TransformOperation::ApplyNetwork {
            edit: Box::new(operation),
        }],
        Gate::Load,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("finite, nonzero scale"), "{error}");
}

#[test]
fn reads_and_call_sites_the_edit_does_not_state_are_refused() {
    let base = base(ORAL);
    let mut unstated = weight_edit(&base, "insert", "EFF");
    unstated["reads"] = json!([]);
    refused(&base, &unstated, "a call site reads `WT`");
    let mut unread = weight_edit(&base, "insert", "EFF");
    unread["reads"] = json!(["WT", "AGE"]);
    refused(&base, &unread, "states `AGE`, which no call site reads");
    let mut clock = weight_edit(&base, "insert", "EFF");
    clock["calls"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op": "exp", "arg": {"op": "divide",
            "numerator": {"op": "time", "unit": {"symbol": "h"}},
            "denominator": {"op": "time", "unit": {"symbol": "h"}}}}));
    refused(&base, &clock, "a call site reads `time`");
    let mut idle = weight_edit(&base, "insert", "EFF");
    idle["calls"][0]["expression"] = json!({"op": "fixed", "id": "CL"});
    idle["reads"] = json!([]);
    refused(&base, &idle, "does not call network `EFF`");
    let mut nowhere = weight_edit(&base, "insert", "EFF");
    nowhere["calls"][0]["site"]["id"] = json!("CL_j");
    refused(&base, &nowhere, "no individual parameter `CL_j`");
    let mut none = weight_edit(&base, "insert", "EFF");
    none["calls"] = json!([]);
    refused(&base, &none, "no call site reads network");
    let mut twice = weight_edit(&base, "insert", "EFF");
    let call = twice["calls"][0].clone();
    twice["calls"].as_array_mut().unwrap().push(call);
    refused(&base, &twice, "is named twice");
}

#[test]
fn a_call_another_expression_shares_must_be_named() {
    let base = base(ORAL);
    let mut both = weight_edit(&base, "insert", "EFF");
    both["calls"].as_array_mut().unwrap().push(json!({
        "site": {"kind": "individual_parameter", "id": "V_i"},
        "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "V"},
            {"op": "network", "network": "EFF", "output": "EFFECT",
             "inputs": [{"op": "covariate", "id": "WT"}]},
            {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}));
    let shared = apply(&base, &both).unwrap();
    let mut one = weight_edit(&shared, "replace", "EFF");
    one["reads"] = json!([]);
    refused(&shared, &one, "individual_parameters[1].expression");
    refused(&shared, &one, "a shared call changes for every reader");
}

#[test]
fn a_parameter_in_two_places_must_be_stated_as_shared() {
    let base = base(NEURAL);
    let weight = json!({"parameter": "EFF_L1_W0_0"});
    // In two slots of the new network, while the old one, which also read it, is replaced.
    let mut twice = weight_edit(&base, "replace", "EFF");
    twice["reads"] = json!([]);
    twice["network"]["layers"][0]["weights"][0] = weight.clone();
    apply(&base, &twice).unwrap();
    twice["network"]["layers"][0]["bias"] = json!([weight]);
    refused(&base, &twice, "is read at 2 positions");
    twice["shared_parameters"] = json!(["EFF_L1_W0_0"]);
    apply(&base, &twice).unwrap();
    // In another network.
    let mut other = weight_edit(&base, "insert", "TWO");
    other["calls"][0]["site"]["id"] = json!("V_i");
    other["calls"][0]["expression"]["args"][0]["id"] = json!("V");
    other["calls"][0]["expression"]["args"][2]["arg"]["id"] = json!("ETA_V");
    other["network"]["layers"][0]["weights"][0] = json!({"parameter": "EFF_L1_W0_0"});
    refused(&base, &other, "`shared_parameters` does not state it");
    // Stated and not shared.
    let mut idle = weight_edit(&base, "replace", "EFF");
    idle["reads"] = json!([]);
    idle["shared_parameters"] = json!(["V"]);
    refused(&base, &idle, "states `V`, which no slot names");
    idle["network"]["layers"][0]["weights"][0] = json!({"parameter": "EFF_L1_W0_0"});
    idle["shared_parameters"] = json!(["EFF_L1_W0_0"]);
    refused(&base, &idle, "which one slot alone reads");
    // A scale parameter is no weight.
    let mut volume = weight_edit(&base, "replace", "EFF");
    volume["network"]["layers"][0]["weights"][0] = json!({"parameter": "V"});
    refused(
        &base,
        &volume,
        "must be structural, on the real domain and dimensionless",
    );
}

#[test]
fn a_derivative_and_an_output_port_are_call_sites() {
    let base = base("fixtures/neural_hybrid_ode.model.json");
    let document: Value = serde_json::from_slice(&base).unwrap();
    let network = &document["scientific_model"]["networks"][0];
    let component = &document["scientific_model"]["components"][0];
    let index = component["compartments"]
        .as_array()
        .unwrap()
        .iter()
        .position(|s| s == "Central")
        .unwrap();
    let mut programmed = network.clone();
    programmed.as_object_mut().unwrap().remove("initialization");
    programmed["layers"] = json!([{"kind": "dense", "width": 1, "activation": "tanh",
        "weights": [{"constant": -0.1}, {"constant": 0.2}]}]);
    let edit = |state: &str| {
        json!({
            "schema_version": NETWORK_EDIT_SCHEMA, "base_digest": digest(&base),
            "action": "replace", "network": programmed,
            "calls": [{"site": {"kind": "derivative", "state": state},
                       "expression": component["derivatives"][index]}]})
    };
    let out: ModelPackage =
        serde_json::from_slice(&apply(&base, &edit("Central")).unwrap()).unwrap();
    assert_eq!(out.scientific_model.networks[0].parameters(), []);
    refused(&base, &edit("Nowhere"), "no derivative of `Nowhere`");

    let mut port = edit("Central");
    port["calls"][0]["site"] = json!({"kind": "output", "id": "CONC"});
    refused(&base, &port, "no output port `CONC`");
    let base = self::base(ORAL);
    let with_port = apply_operations(
        &base,
        &[TransformOperation::AddOutput {
            id: "TYPICAL".into(),
            unit: Some("L/h".into()),
            expression: serde_json::from_value(json!({"op": "fixed", "id": "CL"})).unwrap(),
        }],
        Gate::Compile,
    )
    .unwrap()
    .bytes;
    let mut read = weight_edit(&with_port, "insert", "EFF");
    read["calls"][0]["site"] = json!({"kind": "output", "id": "TYPICAL"});
    read["calls"][0]["expression"]["args"]
        .as_array_mut()
        .unwrap()
        .pop();
    apply(&with_port, &read).unwrap();
}
