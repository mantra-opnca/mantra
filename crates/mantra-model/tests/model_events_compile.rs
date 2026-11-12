//! Compile-time contract of model-triggered events (issue #194): what compiles, how a `repeat`
//! series expands, and every named refusal.

use mantra_model::load_model_package;
use serde_json::{json, Value};

fn base() -> Value {
    let path = format!(
        "{}/../../fixtures/generic_ode_multi_route.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut model: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let scientific = &mut model["scientific_model"];
    scientific["parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "TRES", "value": 24.0, "unit": {"symbol": "h"},
            "domain": "positive", "role": "structural"
        }));
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "TRES_i", "unit": {"symbol": "h"},
            "expression": {"op": "fixed", "id": "TRES"}
        }));
    model
}

fn with_events(events: Value) -> Value {
    let mut model = base();
    model["scientific_model"]["model_events"] = events;
    model
}

fn compile(model: &Value) -> Result<mantra_model::ExecutableModelPlan, String> {
    load_model_package(&serde_json::to_vec(model).unwrap())
        .map_err(|e| e.to_string())?
        .package
        .compile()
        .map_err(|e| e.to_string())
}

fn rescue_rule() -> Value {
    json!({
        "id": "rescue",
        "trigger": {"kind": "state_start"},
        "events": [{
            "delay": {"source": "individual", "id": "TRES_i"},
            "unit": {"symbol": "h"},
            "action": {"kind": "dose", "administration": "iv",
                       "amount": {"source": "literal", "value": 50.0}}
        }]
    })
}

fn refused(model: Value, needle: &str) {
    let error = compile(&model).expect_err("must be refused");
    assert!(error.contains(needle), "wanted `{needle}` in: {error}");
    assert!(error.contains("#194"), "a refusal names the issue: {error}");
}

#[test]
fn a_package_without_rules_is_unchanged() {
    let plan = compile(&base()).unwrap();
    assert!(plan.model_events.is_empty());
    let hash_without = {
        let text = serde_json::to_string(&base()).unwrap();
        assert!(!text.contains("model_events"));
        text
    };
    assert!(!hash_without.is_empty());
}

#[test]
fn a_rule_compiles_and_a_repeat_series_expands_in_order() {
    let mut rule = rescue_rule();
    rule["events"][0]["repeat"] = json!({
        "count": 3, "interval": {"source": "literal", "value": 12.0}
    });
    let plan = compile(&with_events(json!([rule]))).unwrap();
    let compiled = &plan.model_events.rules[0];
    assert_eq!(compiled.events.len(), 3);
    let ordinals: Vec<u32> = compiled.events.iter().map(|e| e.ordinal).collect();
    assert_eq!(ordinals, vec![0, 1, 2]);
    let coefficients: Vec<Vec<f64>> = compiled
        .events
        .iter()
        .map(|e| e.delay.iter().map(|t| t.coefficient).collect())
        .collect();
    assert_eq!(
        coefficients,
        vec![vec![1.0], vec![1.0, 1.0], vec![1.0, 2.0]]
    );
}

#[test]
fn a_chain_of_rules_resolves_the_parent() {
    let child = json!({
        "id": "followup",
        "trigger": {"kind": "event", "rule": "rescue", "ordinal": 0},
        "events": [{
            "delay": {"source": "literal", "value": 6.0},
            "unit": {"symbol": "h"},
            "action": {"kind": "breakpoint"}
        }]
    });
    let plan = compile(&with_events(json!([rescue_rule(), child]))).unwrap();
    assert!(matches!(
        plan.model_events.rules[1].trigger,
        mantra_model::model_events::CompiledTrigger::Event {
            rule: 0,
            ordinal: 0
        }
    ));
}

#[test]
fn every_unsupported_shape_is_refused_by_name() {
    // A later parent, an unknown parent, a self trigger: the causal order must be total.
    let mut late = rescue_rule();
    late["id"] = json!("late");
    late["trigger"] = json!({"kind": "event", "rule": "rescue", "ordinal": 0});
    refused(
        with_events(json!([late.clone(), rescue_rule()])),
        "not declared before it",
    );
    let mut own = rescue_rule();
    own["trigger"] = json!({"kind": "event", "rule": "rescue", "ordinal": 0});
    refused(with_events(json!([own])), "a cycle");
    let mut ordinal = late.clone();
    ordinal["trigger"]["ordinal"] = json!(4);
    refused(
        with_events(json!([rescue_rule(), ordinal])),
        "which emits 1",
    );
    // Delays.
    for value in [0.0, -3.0] {
        let mut rule = rescue_rule();
        rule["events"][0]["delay"] = json!({"source": "literal", "value": value});
        refused(with_events(json!([rule])), "is not positive");
    }
    let mut empty = rescue_rule();
    empty["events"] = json!([]);
    refused(with_events(json!([empty])), "emits no event");
    let mut zero_count = rescue_rule();
    zero_count["events"][0]["repeat"] =
        json!({"count": 0, "interval": {"source": "literal", "value": 1.0}});
    refused(with_events(json!([zero_count])), "`repeat.count` is 0");
    let mut bad_interval = rescue_rule();
    bad_interval["events"][0]["repeat"] =
        json!({"count": 2, "interval": {"source": "literal", "value": 0.0}});
    refused(with_events(json!([bad_interval])), "`repeat.interval`");
    let mut huge = rescue_rule();
    huge["events"][0]["repeat"] =
        json!({"count": 20000, "interval": {"source": "literal", "value": 1.0}});
    refused(
        with_events(json!([huge])),
        "events after `repeat` is expanded",
    );
    // A unit that is not a time, an unknown individual, an unknown compartment.
    let mut unit = rescue_rule();
    unit["events"][0]["unit"] = json!({"symbol": "mg"});
    refused(with_events(json!([unit])), "is not a unit of time");
    let mut unknown = rescue_rule();
    unknown["events"][0]["delay"] = json!({"source": "individual", "id": "NOPE"});
    refused(with_events(json!([unknown])), "which is not declared");
    let mut reset = rescue_rule();
    reset["events"][0]["action"] = json!({"kind": "reset", "compartments": ["Nowhere"]});
    refused(with_events(json!([reset])), "does not declare");
    // Triggers a model cannot start a rule on.
    let mut previous = rescue_rule();
    previous["trigger"] = json!({"kind": "record", "anchor": {"kind": "previous_record"},
                                 "select": "each"});
    refused(with_events(json!([previous])), "previous_record");
    let mut start = rescue_rule();
    start["trigger"] = json!({"kind": "record", "anchor": {"kind": "state_start"},
                              "select": "first"});
    refused(with_events(json!([start])), "use the `state_start` trigger");
    // Duplicate ids.
    refused(
        with_events(json!([rescue_rule(), rescue_rule()])),
        "declared more than once",
    );
}

#[test]
fn a_dose_the_component_does_not_accept_is_refused() {
    let mut model = with_events(json!([rescue_rule()]));
    model["scientific_model"]["components"][0]["dosing"] =
        json!({"mode": "routes", "extravascular": {"kind": "direct", "compartment": "Depot"}});
    refused(model, "a generated dose the component does not accept");
}

#[test]
fn another_kernel_runs_as_the_generic_ode_it_solves_or_is_refused() {
    // Issue #326, Stage 8: a closed-form component with rules compiles as the generic_ode it
    // solves, named in a compilation notice; one the lowering cannot write is refused by name.
    let read = |name: &str| -> Value {
        let path = format!("{}/../../fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let rule = json!([{
        "id": "rescue",
        "trigger": {"kind": "state_start"},
        "events": [{"delay": {"source": "literal", "value": 24.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "breakpoint"}}]
    }]);
    let mut model = read("one_compartment_oral.model.json");
    model["scientific_model"]["model_events"] = rule.clone();
    let plan = load_model_package(&serde_json::to_vec(&model).unwrap())
        .unwrap()
        .package
        .compile()
        .unwrap();
    assert!(matches!(
        plan.kernel,
        mantra_model::CompiledComponent::GenericOde(_)
    ));
    let notice = serde_json::to_value(&plan.compilation_notices()[0]).unwrap();
    assert_eq!(notice["code"], "lowered_for_model_events");
    assert_eq!(notice["authored_kind"], "one_compartment_linear");
    let mut clamped = read("one_compartment_zero_order_elimination_multi_dose.model.json");
    clamped["scientific_model"]["model_events"] = rule;
    refused(clamped, "cannot be written as one");
}

#[test]
fn the_matrix_exponential_backend_is_refused_by_name() {
    let plan = compile(&with_events(json!([rescue_rule()]))).unwrap();
    let error = plan
        .with_generic_ode_backend(mantra_model::CompiledGenericOdeBackend::MatrixExponential)
        .unwrap_err()
        .to_string();
    assert!(error.contains("model-triggered events"), "{error}");
}

#[test]
fn transit_dosing_is_refused_by_name() {
    let path = format!(
        "{}/../../fixtures/generic_ode_transit_fixed_n.model.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut model: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    model["scientific_model"]["model_events"] = json!([{
        "id": "rescue",
        "trigger": {"kind": "state_start"},
        "events": [{"delay": {"source": "literal", "value": 24.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "breakpoint"}}]
    }]);
    refused(model, "transit dosing");
}

#[test]
fn a_value_read_from_the_state_is_refused_by_name() {
    let mut model = base();
    let scientific = &mut model["scientific_model"];
    scientific["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "id": "FROM_STATE", "unit": {"symbol": "h"},
            "expression": {"op": "state", "id": "Central"}
        }));
    scientific["model_events"] = json!([{
        "id": "rescue",
        "trigger": {"kind": "state_start"},
        "events": [{"delay": {"source": "individual", "id": "FROM_STATE"},
                    "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}}]
    }]);
    // The compiler refuses a state-reading individual parameter that nothing consumes (issue #99)
    // before any rule is checked, so a rule cannot read the state either.
    let error = compile(&model).expect_err("must be refused");
    assert!(error.contains("read compartment state"), "{error}");
}

fn threshold_rule(expression: Value) -> Value {
    json!({
        "id": "rescue",
        "trigger": {"kind": "threshold", "expression": expression,
                    "threshold": {"source": "literal", "value": 20.0}, "direction": "falling"},
        "events": [{"delay": {"source": "literal", "value": 0.0}, "unit": {"symbol": "h"},
                    "action": {"kind": "breakpoint"}}]
    })
}

#[test]
fn a_threshold_trigger_compiles_and_allows_an_event_at_the_crossing() {
    let state = json!({"op": "state", "id": "Central"});
    let plan = compile(&with_events(json!([threshold_rule(state)]))).unwrap();
    assert!(matches!(
        plan.model_events.rules[0].trigger,
        mantra_model::model_events::CompiledTrigger::Threshold { .. }
    ));
}

#[test]
fn every_unsupported_threshold_is_refused_by_name() {
    let constant = json!({"op": "constant", "value": 3.0});
    refused(
        with_events(json!([threshold_rule(constant)])),
        "reads no compartment amount",
    );
    let unknown = json!({"op": "state", "id": "Nowhere"});
    refused(
        with_events(json!([threshold_rule(unknown)])),
        "which the component does not declare",
    );
    let clock = json!({"op": "add", "args": [{"op": "state", "id": "Central"},
                                             {"op": "time", "unit": {"symbol": "h"}}]});
    refused(
        with_events(json!([threshold_rule(clock)])),
        "reads the event time",
    );
    let state = json!({"op": "state", "id": "Central"});
    let mut negative = threshold_rule(state.clone());
    negative["trigger"]["hysteresis"] = json!(-1.0);
    refused(with_events(json!([negative])), "hysteresis -1");
    // Issue #326: crossings are located inside the solve; there is no scan to resolve.
    let mut scanned = threshold_rule(state.clone());
    scanned["trigger"]["resolution"] = json!(256);
    assert!(
        load_model_package(&serde_json::to_vec(&with_events(json!([scanned]))).unwrap()).is_err()
    );
    // The readable leaf has no anchored clock to lower to.
    let mut model = with_events(json!([threshold_rule(state)]));
    model["scientific_model"]["components"][0]["derivatives"][0] = json!({
        "op": "model_event_reached", "rule": "rescue", "ordinal": 0});
    let error = match load_model_package(&serde_json::to_vec(&model).unwrap()) {
        Err(error) => error.to_string(),
        Ok(loaded) => loaded.package.compile().unwrap_err().to_string(),
    };
    assert!(error.contains("threshold trigger"), "{error}");
}
