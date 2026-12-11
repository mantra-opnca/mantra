//! The operations issue #396 added for a shared hidden chain, a model-event rule and a rule
//! register: each one added and removed back to the model it started from, and each refused by
//! name where it would duplicate a declaration, name one the model lacks, or orphan a member
//! endpoint or a rule triggered by the one removed.

use mantra_authoring::{apply_operations, Gate, TransformOperation};
use serde_json::{json, Value};

fn fixture(name: &str) -> Value {
    let path = format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn operations(list: Value) -> Vec<TransformOperation> {
    serde_json::from_value(list).unwrap()
}

fn applied(source: &Value, list: Value) -> Value {
    let done = apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &operations(list),
        Gate::Load,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    serde_json::from_slice(&done.bytes).unwrap()
}

/// The refusal and the index of the operation refused.
fn refused(source: &Value, list: Value) -> (usize, String) {
    let error = apply_operations(
        &serde_json::to_vec(source).unwrap(),
        &operations(list),
        Gate::Load,
    )
    .expect_err("the operations are refused");
    (
        error.operation.expect("an operation is named"),
        error.message,
    )
}

fn chain() -> Value {
    json!({"id": "DISEASE", "states": ["calm", "flare"],
           "initial": [{"state": "calm"}, {"state": "flare", "logit": {"constant": {"value": -2.0}}}],
           "transitions": [
               {"from": "calm", "to": [{"state": "calm"},
                                       {"state": "flare", "logit": {"constant": {"value": -3.0}}}]},
               {"from": "flare", "to": [{"state": "calm", "logit": {"constant": {"value": -1.0}}},
                                        {"state": "flare"}]}]})
}

fn rule(id: &str, trigger: Value) -> Value {
    json!({"id": id, "trigger": trigger,
           "events": [{"delay": {"source": "literal", "value": 2.0}, "unit": {"symbol": "h"},
                       "action": {"kind": "dose", "administration": "extravascular",
                                  "amount": {"source": "literal", "value": 5.0}}}]})
}

#[test]
fn a_hidden_chain_is_added_and_removed_and_refused_by_name() {
    let oral = fixture("one_compartment_oral.model.json");
    let with = applied(
        &oral,
        json!([{"kind": "add_hidden_chain", "chain": chain()}]),
    );
    assert_eq!(
        with["scientific_model"]["hidden_markov_chains"][0]["id"],
        "DISEASE"
    );
    let without = applied(
        &with,
        json!([{"kind": "remove_hidden_chain", "id": "DISEASE"}]),
    );
    assert_eq!(without["scientific_model"], oral["scientific_model"]);

    let twice = json!([{"kind": "add_hidden_chain", "chain": chain()},
                       {"kind": "add_hidden_chain", "chain": chain()}]);
    assert_eq!(
        refused(&oral, twice),
        (
            1,
            "add_hidden_chain: the model already declares a hidden chain `DISEASE`".to_string()
        )
    );
    assert_eq!(
        refused(
            &oral,
            json!([{"kind": "remove_hidden_chain", "id": "DISEASE"}])
        ),
        (
            0,
            "remove_hidden_chain: the model declares no hidden chain `DISEASE`".to_string()
        )
    );
    // A chain its member endpoints still name stays: removing it would leave them unjoined.
    let shared = fixture("hidden_markov_shared_chain_bivariate.model.json");
    let (index, message) = refused(
        &shared,
        json!([{"kind": "remove_hidden_chain", "id": "copd"}]),
    );
    assert_eq!(index, 0);
    assert_eq!(
        message,
        "remove_hidden_chain: endpoints FEV1, PRO are members of the hidden chain `copd`; remove them or give them \
         another likelihood first"
    );
}

#[test]
fn a_model_event_rule_is_added_and_removed_and_refused_by_name() {
    let oral = fixture("one_compartment_oral.model.json");
    let start = json!({"kind": "state_start"});
    let with = applied(
        &oral,
        json!([{"kind": "add_model_event_rule", "rule": rule("EXTRA", start.clone())}]),
    );
    assert_eq!(with["scientific_model"]["model_events"][0]["id"], "EXTRA");
    let without = applied(
        &with,
        json!([{"kind": "remove_model_event_rule", "id": "EXTRA"}]),
    );
    assert_eq!(without["scientific_model"], oral["scientific_model"]);

    let twice = json!([{"kind": "add_model_event_rule", "rule": rule("EXTRA", start.clone())},
                       {"kind": "add_model_event_rule", "rule": rule("EXTRA", start.clone())}]);
    assert_eq!(
        refused(&oral, twice),
        (
            1,
            "add_model_event_rule: the model already declares a model-event rule `EXTRA`"
                .to_string()
        )
    );
    assert_eq!(
        refused(
            &oral,
            json!([{"kind": "remove_model_event_rule", "id": "EXTRA"}])
        ),
        (
            0,
            "remove_model_event_rule: the model declares no model-event rule `EXTRA`".to_string()
        )
    );
    // A rule another rule's events are triggered by stays while that rule does.
    let chained = applied(
        &with,
        json!([{"kind": "add_model_event_rule",
        "rule": rule("FOLLOW", json!({"kind": "event", "rule": "EXTRA", "ordinal": 0}))}]),
    );
    assert_eq!(
        refused(&chained, json!([{"kind": "remove_model_event_rule", "id": "EXTRA"}])),
        (0, "remove_model_event_rule: the rule `FOLLOW` is triggered by the rule `EXTRA`; remove it first".to_string())
    );
    let both_gone = applied(
        &chained,
        json!([{"kind": "remove_model_event_rule", "id": "FOLLOW"},
                                             {"kind": "remove_model_event_rule", "id": "EXTRA"}]),
    );
    assert_eq!(both_gone["scientific_model"], oral["scientific_model"]);
}

#[test]
fn a_model_event_register_is_added_and_removed_and_refused_by_name() {
    let oral = fixture("one_compartment_oral.model.json");
    let register = json!({"id": "DOSES", "initial": 0.0});
    let with = applied(
        &oral,
        json!([{"kind": "add_model_event_register", "register": register}]),
    );
    assert_eq!(
        with["scientific_model"]["model_event_registers"],
        json!([register])
    );
    let without = applied(
        &with,
        json!([{"kind": "remove_model_event_register", "id": "DOSES"}]),
    );
    assert_eq!(without["scientific_model"], oral["scientific_model"]);

    let twice = json!([{"kind": "add_model_event_register", "register": register},
                       {"kind": "add_model_event_register", "register": register}]);
    assert_eq!(
        refused(&oral, twice),
        (
            1,
            "add_model_event_register: the model already declares a model-event register `DOSES`"
                .to_string()
        )
    );
    assert_eq!(
        refused(
            &oral,
            json!([{"kind": "remove_model_event_register", "id": "DOSES"}])
        ),
        (
            0,
            "remove_model_event_register: the model declares no model-event register `DOSES`"
                .to_string()
        )
    );
}
