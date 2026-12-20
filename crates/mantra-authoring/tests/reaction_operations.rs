//! Reaction declarations (issue #329): `add_reaction`, `remove_reaction` and
//! `derive_derivatives` keep the derivatives proved equal to `N v`, each refusal is by name, a
//! rename reaches the stoichiometry's state keys, and the model map draws declared reactions as
//! flows with `declared_reaction` provenance.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use mantra_model::load_model_package;
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn applied(source: &Value, list: Value) -> Value {
    let operations: Vec<TransformOperation> = serde_json::from_value(list).unwrap();
    let done = apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &operations,
        Gate::Load,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    serde_json::from_slice(&done.bytes).unwrap()
}

fn refused(source: &Value, list: Value) -> String {
    let operations: Vec<TransformOperation> = serde_json::from_value(list).unwrap();
    apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &operations,
        Gate::Load,
    )
    .expect_err("the operations are refused")
    .message
}

fn compiles(document: &Value) -> Result<(), String> {
    let package = load_model_package(&serde_json::to_vec(document).unwrap())
        .map_err(|e| e.to_string())?
        .package;
    package.compile().map(|_| ()).map_err(|e| e.to_string())
}

fn degradation() -> Value {
    json!({"id": "complex_loss", "stoichiometry": {"C": -1},
           "rate": {"kind": "mass_action", "forward": {"op": "fixed", "id": "KOFF"}}})
}

#[test]
fn adding_and_removing_a_reaction_keeps_the_derivatives_proved() {
    let source = fixture("reactions/binding.model.json");
    let added = applied(
        &source,
        json!([{"kind": "add_reaction", "reaction": degradation()}]),
    );
    compiles(&added).unwrap();
    assert_eq!(
        added["scientific_model"]["components"][0]["reactions"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    // Removed again, the derivatives are `N v` of the reaction that remains.
    let removed = applied(
        &added,
        json!([{"kind": "remove_reaction", "id": "complex_loss"}]),
    );
    compiles(&removed).unwrap();
    // Declared without its terms, the compiler refuses the declaration by its unmatched terms.
    let declared_only = applied(
        &source,
        json!([{"kind": "add_reaction", "reaction": degradation(), "declare_only": true}]),
    );
    let error = compiles(&declared_only).unwrap_err();
    assert!(error.contains("derivative of C"), "{error}");
    // `derive_derivatives` writes them from the declaration.
    let derived = applied(&declared_only, json!([{"kind": "derive_derivatives"}]));
    compiles(&derived).unwrap();
}

#[test]
fn reaction_operations_refuse_by_name() {
    let source = fixture("reactions/binding.model.json");
    for (list, needle) in [
        (
            json!([{"kind": "add_reaction", "reaction":
                {"id": "binding", "stoichiometry": {"C": -1},
                 "rate": {"kind": "expression", "expression": {"op": "constant", "value": 1.0}}}}]),
            "already declares a reaction",
        ),
        (
            json!([{"kind": "add_reaction", "reaction":
                {"id": "leak", "stoichiometry": {"X": -1},
                 "rate": {"kind": "expression", "expression": {"op": "constant", "value": 1.0}}}}]),
            "not a state",
        ),
        (
            json!([{"kind": "remove_reaction", "id": "nothing"}]),
            "declares no reaction",
        ),
    ] {
        let error = refused(&source, list);
        assert!(error.contains(needle), "{needle}: {error}");
    }
    // Derivatives that are not `N v` cannot lose a reaction's terms; the declaration alone can go.
    let mut drifted = source.clone();
    drifted["scientific_model"]["components"][0]["derivatives"][2] =
        json!({"op": "constant", "value": 0.0});
    let error = refused(
        &drifted,
        json!([{"kind": "remove_reaction", "id": "binding"}]),
    );
    assert!(error.contains("--declare-only"), "{error}");
    let removed = applied(
        &drifted,
        json!([{"kind": "remove_reaction", "id": "binding", "declare_only": true}]),
    );
    compiles(&removed).unwrap();
    // A model whose component is not a generic_ode has no reactions to declare.
    let closed = fixture("one_compartment_oral.model.json");
    let error = refused(
        &closed,
        json!([{"kind": "add_reaction", "reaction": degradation()}]),
    );
    assert!(error.contains("generic_ode"), "{error}");
}

#[test]
fn a_state_rename_reaches_the_stoichiometry() {
    let source = fixture("reactions/binding.model.json");
    let renamed = applied(
        &source,
        json!([{"kind": "rename", "class": "state", "from": "C", "to": "COMPLEX_AMOUNT"}]),
    );
    let reaction = &renamed["scientific_model"]["components"][0]["reactions"][0];
    assert_eq!(reaction["stoichiometry"]["COMPLEX_AMOUNT"], json!(1.0));
    assert!(reaction["stoichiometry"].get("C").is_none());
    compiles(&renamed).unwrap();
}

#[test]
fn the_model_map_draws_declared_reactions_as_flows() {
    let package = load_model_package(
        &serde_json::to_vec(&fixture("reactions/ligand_receptor_signal.model.json")).unwrap(),
    )
    .unwrap()
    .package;
    let map = mantra_authoring::model_map::project(&package).unwrap();
    let declared: Vec<(&str, &str, &str)> = map
        .relations
        .iter()
        .filter(|r| r.provenance == "declared_reaction")
        .map(|r| (r.kind.name(), r.source.as_str(), r.target.as_str()))
        .collect();
    // Binding moves L and R into C; degradation, internalization and decay are removals.
    for (kind, source, target) in [
        ("transfer", "state:L", "state:C"),
        ("transfer", "state:R", "state:C"),
    ] {
        assert!(
            declared.contains(&(kind, source, target)),
            "{kind} {source} -> {target} in {declared:?}"
        );
    }
    assert_eq!(
        declared.iter().filter(|(k, _, _)| *k == "removal").count(),
        3,
        "{declared:?}"
    );
    assert!(map
        .omissions
        .iter()
        .all(|o| o.code != "generic_ode_flows_not_inferred"));
}

fn wash() -> Value {
    json!({"id": "wash", "values": {"L": {"source": "literal", "value": 0.0},
                                    "C": {"source": "individual", "id": "R0_i"}}})
}

#[test]
fn state_assignments_are_added_renamed_and_removed_by_name() {
    let source = fixture("reactions/binding.model.json");
    let added = applied(
        &source,
        json!([{"kind": "add_assignment", "assignment": wash()}]),
    );
    compiles(&added).unwrap();
    assert_eq!(
        added["scientific_model"]["components"][0]["assignments"],
        json!([wash()])
    );
    // A rename of a state or an individual parameter reaches the assignment's keys and values.
    let renamed = applied(
        &added,
        json!([{"kind": "rename", "class": "state", "from": "L", "to": "LIGAND"},
               {"kind": "rename", "class": "individual", "from": "R0_i", "to": "R_START"}]),
    );
    let values = &renamed["scientific_model"]["components"][0]["assignments"][0]["values"];
    assert_eq!(values["LIGAND"], json!({"source": "literal", "value": 0.0}));
    assert_eq!(values["C"], json!({"source": "individual", "id": "R_START"}));
    assert!(values.get("L").is_none());
    compiles(&renamed).unwrap();
    let removed = applied(
        &added,
        json!([{"kind": "remove_assignment", "id": "wash"}]),
    );
    assert!(removed["scientific_model"]["components"][0]
        .get("assignments")
        .is_none());
    let mut expected = added.clone();
    expected["scientific_model"]["components"][0]
        .as_object_mut()
        .unwrap()
        .remove("assignments");
    assert_eq!(removed, expected);
    for (list, needle) in [
        (
            json!([{"kind": "add_assignment", "assignment": wash()},
                   {"kind": "add_assignment", "assignment": wash()}]),
            "already declares a state assignment `wash`",
        ),
        (
            json!([{"kind": "add_assignment", "assignment":
                {"id": "x", "values": {"Q": {"source": "literal", "value": 1.0}}}}]),
            "names `Q`, which is not a state",
        ),
        (
            json!([{"kind": "remove_assignment", "id": "wash"}]),
            "declares no state assignment `wash`",
        ),
    ] {
        let error = refused(&source, list);
        assert!(error.contains(needle), "{needle}: {error}");
    }
    let closed = fixture("one_compartment_oral.model.json");
    let error = refused(
        &closed,
        json!([{"kind": "add_assignment", "assignment": wash()}]),
    );
    assert!(error.contains("generic_ode"), "{error}");
}
