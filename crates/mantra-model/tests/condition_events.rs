//! The grammar of rules triggered by a condition (issue #479): what it takes, and every refusal by
//! name. What such a rule does along a solve is held in `mantra-engine`'s test of the same name.

use mantra_model::load_model_package;
use mantra_types::Result;
use serde_json::{json, Value};

/// `A' = -K_i A` with one rule: `A` is given 5 more where it has fallen to 2.
fn document() -> Value {
    json!({
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "condition-grammar",
            "parameters": [
                {"id": "K", "value": 0.3, "unit": {"symbol": "1/h"}, "domain": "positive",
                 "role": "structural"},
                {"id": "SIGMA", "value": 0.1, "unit": {"symbol": "mg"}, "domain": "nonnegative",
                 "role": "residual"},
            ],
            "random_effects": [{"id": "IIV", "effects": ["ETA_K"], "covariance": [[0.09]]}],
            "individual_parameters": [
                {"id": "K_i", "unit": {"symbol": "1/h"}, "expression":
                    {"op": "multiply", "args": [{"op": "fixed", "id": "K"},
                        {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_K"}}]}},
            ],
            "components": [{
                "kind": "generic_ode",
                "id": "PK",
                "compartments": ["A"],
                "derivatives": [{"op": "negate", "arg": {"op": "multiply", "args": [
                    {"op": "individual", "id": "K_i"}, {"op": "state", "id": "A"}]}}],
                "dosing": {"mode": "direct", "dose_compartment": "A"},
                "initial_state": {"A": {"source": "literal", "value": 10.0}},
            }],
            "endpoints": [{
                "id": "DV",
                "component": "PK",
                "prediction": {"compartment": {"id": "A"}},
                "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA"},
            }],
            "model_events": [{
                "id": "top-up",
                "trigger": {
                    "kind": "condition",
                    "when": {"any": [{"all": [
                        {"cmp": "ge", "lhs": {"op": "constant", "value": 2.0},
                         "rhs": {"op": "state", "id": "A"}}]}]},
                    "initial_value": true,
                    "persistent": true,
                },
                "events": [{
                    "delay": {"source": "literal", "value": 0.0},
                    "unit": {"symbol": "h"},
                    "state_read": "before_application",
                    "action": {"kind": "assign", "targets": [{"compartment": "A", "value":
                        {"op": "add", "args": [{"op": "state", "id": "A"},
                                               {"op": "constant", "value": 5.0}]}}]},
                }],
            }],
        },
        "data_bindings": [],
        "capability_requirements": ["pk.generic_ode", "iiv.lognormal"],
        "extensions": {},
    })
}

fn compiled(document: &Value) -> Result<mantra_model::ExecutableModelPlan> {
    load_model_package(&serde_json::to_vec(document).unwrap())?
        .package
        .compile()
}

/// A rule is read, written back as it was declared, and compiled to a condition: the plan has
/// something to carry, and no solve has decided it yet.
#[test]
fn a_condition_rule_round_trips_and_compiles() {
    let document = document();
    let package = load_model_package(&serde_json::to_vec(&document).unwrap())
        .unwrap()
        .package;
    assert_eq!(
        serde_json::to_value(&package.scientific_model.model_events).unwrap(),
        document["scientific_model"]["model_events"]
    );
    let plan = package.compile().unwrap();
    assert!(!plan.model_events.is_empty());
    assert!(plan.model_events.rules.is_empty());
    assert!(plan.model_events.condition_decisions.is_none());
    let condition = &plan.model_events.conditions[0];
    assert_eq!((condition.position, condition.targets[0].0), (0, 0));
}

/// A rule's declaration is part of the model's meaning: whether an event survives its condition
/// changes the semantic hash.
#[test]
fn what_a_condition_rule_declares_is_in_the_semantic_hash() {
    let hash = |document: &Value| {
        load_model_package(&serde_json::to_vec(document).unwrap())
            .unwrap()
            .package
            .semantic_hash()
            .unwrap()
    };
    let mut other = document();
    other["scientific_model"]["model_events"][0]["trigger"]["persistent"] = json!(false);
    assert_ne!(hash(&document()), hash(&other));
}

#[test]
fn every_part_a_condition_rule_does_not_take_is_refused_by_name() {
    let rule = "/scientific_model/model_events/0";
    let event = "/scientific_model/model_events/0/events/0";
    let trigger = "/scientific_model/model_events/0/trigger";
    let side = "/scientific_model/model_events/0/trigger/when/any/0/all/0/lhs";
    let set = |at: &str, field: &str, value: Value| {
        let mut document = document();
        document.pointer_mut(at).unwrap()[field] = value;
        document
    };
    let read = |expression: Value| {
        let mut document = document();
        *document.pointer_mut(side).unwrap() = expression;
        document
    };
    let model = "/scientific_model";
    let mut twice = document();
    let copy = twice["scientific_model"]["model_events"][0].clone();
    twice["scientific_model"]["model_events"]
        .as_array_mut()
        .unwrap()
        .push(copy);
    let mut beside = document();
    beside["scientific_model"]["model_events"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "scheduled",
            "trigger": {"kind": "state_start"},
            "events": [{"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
                        "action": {"kind": "breakpoint"}}],
        }));
    let mut two = document();
    let event_copy = two.pointer(event).unwrap().clone();
    two.pointer_mut(rule).unwrap()["events"]
        .as_array_mut()
        .unwrap()
        .push(event_copy);
    let mut unread = set(event, "state_read", Value::Null);
    unread
        .pointer_mut(event)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("state_read");
    let target = |targets: Value| {
        set(
            event,
            "action",
            json!({"kind": "assign", "targets": targets}),
        )
    };
    let one = json!({"op": "constant", "value": 1.0});
    let cases: Vec<(Value, &str)> = vec![
        (twice, "declared more than once"),
        (
            beside,
            "a model's rules are all triggered by conditions or none is",
        ),
        (two, "emits 2 events"),
        (unread, "does not declare at which instant"),
        (
            target(json!([{"compartment": "A", "value": one}])),
            "no amount it gives reads",
        ),
        (
            target(json!([{"compartment": "Z", "value": {"op": "state", "id": "A"}}])),
            "compartment Z an amount, which the component does not declare",
        ),
        (
            target(
                json!([{"compartment": "A", "value": {"op": "state", "id": "A"}},
                          {"compartment": "A", "value": {"op": "state", "id": "A"}}]),
            ),
            "compartment A two amounts",
        ),
        (set(rule, "priority", json!(1)), "`precedence`"),
        (
            set(
                rule,
                "guard",
                json!({"any": [{"all": [{"cmp": "gt", "lhs": one, "rhs": one}]}]}),
            ),
            "`guard`",
        ),
        (
            set(trigger, "when", json!({"any": []})),
            "at least one clause",
        ),
        (
            set(trigger, "when", json!({"any": [{"all": []}]})),
            "at least one comparison",
        ),
        (
            set(event, "delay", json!({"source": "literal", "value": -1.0})),
            "not a finite number of zero or more",
        ),
        (
            set(event, "unit", json!({"symbol": "mg"})),
            "not a unit of time",
        ),
        (read(json!({"op": "state", "id": "Z"})), "compartment Z"),
        (
            read(json!({"op": "observation"})),
            "a record's data (`observation`)",
        ),
        (
            read(json!({"op": "register", "id": "R"})),
            "reads register R",
        ),
        (
            read(json!({"op": "nominal_time", "unit": {"symbol": "h"}})),
            "an anchored clock (`nominal_time`)",
        ),
    ];
    for (document, needle) in cases {
        let error = compiled(&document).unwrap_err().to_string();
        assert!(error.contains(needle), "{needle}: {error}");
    }
    // Effects above the subject level.
    let mut occasion = document();
    occasion.pointer_mut(model).unwrap()["random_effects"]
        .as_array_mut()
        .unwrap()
        .push(
            json!({"id": "IOV", "effects": ["KAPPA"], "covariance": [[0.04]],
                     "level": {"occasion": {"trigger": {"kind": "dose"}, "sharing": {"mode": "independent"}, "before_first_boundary": "own_occasion"}}}),
        );
    let error = compiled(&occasion).unwrap_err().to_string();
    assert!(
        error.contains("above or below the subject level"),
        "{error}"
    );
}
