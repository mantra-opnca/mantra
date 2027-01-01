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
fn another_kernel_runs_its_rules_or_the_generic_ode_it_solves_or_is_refused() {
    // Issue #332: a closed form that runs its rules itself keeps its kernel and has no notice.
    // Issue #326, Stage 8: a feature it cannot run compiles the model as the generic_ode it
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
    let compiled = |model: &Value| {
        load_model_package(&serde_json::to_vec(model).unwrap())
            .unwrap()
            .package
            .compile()
            .unwrap()
    };
    let plan = compiled(&model);
    assert!(matches!(
        plan.kernel,
        mantra_model::CompiledComponent::OneCompartmentLinear(_)
    ));
    assert!(plan.compilation_notices().is_empty());
    model["scientific_model"]["model_events"][0]["guard"] = json!({"any": [{"all": [
        {"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
         "rhs": {"op": "constant", "value": 1.0}}]}]});
    let plan = compiled(&model);
    assert!(matches!(
        plan.kernel,
        mantra_model::CompiledComponent::GenericOde(_)
    ));
    let notice = serde_json::to_value(&plan.compilation_notices()[0]).unwrap();
    assert_eq!(notice["code"], "lowered_for_model_events");
    assert_eq!(notice["authored_kind"], "one_compartment_linear");
    assert!(notice["reason"].as_str().unwrap().contains("guard"));
    // The zero-order clamp has no smooth right-hand side, so its kernel runs the rules it can
    // (issue #332) and the lowering's refusal is met only by a rule it cannot.
    let mut clamped = read("one_compartment_zero_order_elimination_multi_dose.model.json");
    clamped["scientific_model"]["model_events"] = rule;
    let plan = compiled(&clamped);
    assert!(matches!(
        plan.kernel,
        mantra_model::CompiledComponent::OneCompartmentZeroOrderElimination(_)
    ));
    assert!(plan.compilation_notices().is_empty());
    clamped["scientific_model"]["model_events"][0]["guard"] = json!({"any": [{"all": [
        {"cmp": "gt", "lhs": {"op": "assessed", "endpoint": "DV"},
         "rhs": {"op": "constant", "value": 1.0}}]}]});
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

/// Issue #326: what registers, thresholds, state reads, anchors and the reached leaf may not be,
/// each refused by name.
#[test]
fn every_unsupported_register_threshold_read_and_anchor_is_refused_by_name() {
    fn guard_on(lhs: Value) -> Value {
        json!({"any": [{"all": [{"cmp": "gt", "lhs": lhs,
                                 "rhs": {"op": "constant", "value": 0.0}}]}]})
    }
    fn state_read_dose(amount: Value) -> Value {
        json!({"delay": {"source": "literal", "value": 1.0}, "unit": {"symbol": "h"},
               "state_read": "at_trigger",
               "action": {"kind": "dose", "administration": "iv", "amount": amount}})
    }
    fn with_individual(model: &mut Value, id: &str, unit: &str, expression: Value) {
        model["scientific_model"]["individual_parameters"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": id, "unit": {"symbol": unit}, "expression": expression}));
    }
    fn central() -> Value {
        json!({"op": "state", "id": "Central"})
    }
    type Case = (&'static str, Box<dyn Fn() -> Value>);
    let cases: Vec<Case> = vec![
        (
            "is declared, but the model declares no model event rule",
            Box::new(|| {
                let mut model = base();
                model["scientific_model"]["model_event_registers"] =
                    json!([{"id": "hold", "initial": 0.0}]);
                model
            }),
        ),
        (
            "model event register `a::b`: an id is non-empty and has no `::`",
            Box::new(|| {
                let mut model = with_events(json!([rescue_rule()]));
                model["scientific_model"]["model_event_registers"] =
                    json!([{"id": "a::b", "initial": 0.0}]);
                model
            }),
        ),
        (
            "model event register hold is declared more than once",
            Box::new(|| {
                let mut model = with_events(json!([rescue_rule()]));
                model["scientific_model"]["model_event_registers"] =
                    json!([{"id": "hold", "initial": 0.0}, {"id": "hold", "initial": 1.0}]);
                model
            }),
        ),
        (
            "a threshold is a literal or an individual parameter",
            Box::new(|| {
                let mut rule = threshold_rule(json!({"op": "state", "id": "Central"}));
                rule["trigger"]["threshold"] = json!({"source": "expression",
                    "expression": {"op": "constant", "value": 20.0}});
                with_events(json!([rule]))
            }),
        ),
        (
            "a guarded threshold rule fires once",
            Box::new(|| {
                let mut rule = threshold_rule(json!({"op": "state", "id": "Central"}));
                rule["lifecycle"] = json!("once");
                rule["guard"] = guard_on(json!({"op": "assessed", "endpoint": "DV"}));
                with_events(json!([rule]))
            }),
        ),
        (
            "which reads the compartment state",
            Box::new(|| {
                let mut model = base();
                with_individual(
                    &mut model,
                    "HALF_i",
                    "mg",
                    json!({"op": "multiply", "args": [{"op": "constant", "value": 0.5}, central()]}),
                );
                // A supplied dose's amount may read the state (issue #99), so the parameter is
                // consumed; a generated dose reading it must still say which state it reads.
                model["scientific_model"]["components"][0]["dosing"]["iv"]["dose_values"] =
                    json!({"amount": {"source": "individual", "id": "HALF_i"}});
                let mut rule = rescue_rule();
                rule["events"][0]["action"]["amount"] =
                    json!({"source": "individual", "id": "HALF_i"});
                model["scientific_model"]["model_events"] = json!([rule]);
                model
            }),
        ),
        (
            "which reads the event time",
            Box::new(|| {
                let mut model = base();
                with_individual(
                    &mut model,
                    "CLOCK_i",
                    "h",
                    json!({"op": "time", "unit": {"symbol": "h"}}),
                );
                let mut rule = rescue_rule();
                rule["events"][0]["delay"] = json!({"source": "individual", "id": "CLOCK_i"});
                model["scientific_model"]["model_events"] = json!([rule]);
                model
            }),
        ),
        (
            "reads compartment Nowhere, which the component does not declare",
            Box::new(|| {
                let mut rule = rescue_rule();
                rule["events"][0] = state_read_dose(json!({"source": "expression",
                    "expression": {"op": "state", "id": "Nowhere"}}));
                with_events(json!([rule]))
            }),
        ),
        (
            "a record trigger on anchor `occasion_start`",
            Box::new(|| {
                let mut rule = rescue_rule();
                rule["trigger"] = json!({"kind": "record", "anchor": {"kind": "occasion_start"},
                                         "select": "each"});
                with_events(json!([rule]))
            }),
        ),
        (
            "a record trigger on anchor `period_start`",
            Box::new(|| {
                let mut rule = rescue_rule();
                rule["trigger"] = json!({"kind": "record", "anchor": {"kind": "period_start"},
                                         "select": "each"});
                with_events(json!([rule]))
            }),
        ),
        (
            "so there is no event 5",
            Box::new(|| {
                let mut model = with_events(json!([rescue_rule()]));
                model["scientific_model"]["components"][0]["derivatives"][0] = json!({
                    "op": "multiply", "args": [
                        {"op": "model_event_reached", "rule": "rescue", "ordinal": 5},
                        central()]});
                model
            }),
        ),
        (
            "the chain mixes delay units",
            Box::new(|| {
                let mut child = rescue_rule();
                child["id"] = json!("child");
                child["trigger"] = json!({"kind": "event", "rule": "rescue", "ordinal": 0});
                child["events"][0]["delay"] = json!({"source": "literal", "value": 30.0});
                child["events"][0]["unit"] = json!({"symbol": "min"});
                let mut model = with_events(json!([rescue_rule(), child]));
                model["scientific_model"]["components"][0]["derivatives"][0] = json!({
                    "op": "multiply", "args": [
                        {"op": "model_event_reached", "rule": "child", "ordinal": 0},
                        central()]});
                model
            }),
        ),
        (
            "reads register nope, which `model_event_registers` does not declare",
            Box::new(|| {
                let mut rule = rescue_rule();
                rule["guard"] = guard_on(json!({"op": "register", "id": "nope"}));
                with_events(json!([rule]))
            }),
        ),
        (
            "reads what endpoint NOPE assesses, but the model declares no such endpoint",
            Box::new(|| {
                let mut rule = rescue_rule();
                rule["guard"] = guard_on(json!({"op": "assessed", "endpoint": "NOPE"}));
                with_events(json!([rule]))
            }),
        ),
    ];
    for (needle, model) in cases {
        let error = compile(&model()).expect_err(needle);
        assert!(error.contains(needle), "wanted `{needle}` in: {error}");
        assert!(
            error.contains("#194") || error.contains("#326"),
            "a refusal names the issue: {error}"
        );
    }
}

/// Over every closed-form fixture: with a rule, each keeps its own kernel (issue #332, no notice),
/// compiles as the generic_ode it solves (issue #326, named in its notice), or is refused by name, by the lowering or as a
/// combination native support would need (issue #332) or an inferred occasion process does not
/// carry (issue #293); no other outcome.
#[test]
fn every_closed_form_fixture_with_a_rule_is_native_lowered_or_refused_by_name() {
    let directory = format!("{}/../../fixtures", env!("CARGO_MANIFEST_DIR"));
    let mut names: Vec<String> = std::fs::read_dir(&directory)
        .unwrap()
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.ends_with(".model.json"))
        .collect();
    names.sort();
    let (mut native, mut lowered, mut refused_by_name) = (0, 0, 0);
    for name in names {
        let Ok(mut model) =
            serde_json::from_slice::<Value>(&std::fs::read(format!("{directory}/{name}")).unwrap())
        else {
            continue;
        };
        let Some(components) = model["scientific_model"]["components"].as_array() else {
            continue;
        };
        if components.len() != 1 || components[0]["kind"] == "generic_ode" {
            continue;
        }
        if compile(&model).is_err() {
            continue;
        }
        model["scientific_model"]["model_events"] = json!([{
            "id": "mark", "trigger": {"kind": "state_start"},
            "events": [{"delay": {"source": "literal", "value": 1.0e-3},
                        "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}}]}]);
        match compile(&model) {
            Ok(plan) if !matches!(plan.kernel, mantra_model::CompiledComponent::GenericOde(_)) => {
                let notices = serde_json::to_string(&plan.compilation_notices()).unwrap();
                assert!(!notices.contains("lowered_for"), "{name}: {notices}");
                native += 1;
            }
            Ok(plan) => {
                let notice = serde_json::to_value(&plan.compilation_notices()[0]).unwrap();
                assert_eq!(notice["code"], "lowered_for_model_events", "{name}");
                assert_eq!(notice["authored_kind"], components_kind(&model), "{name}");
                lowered += 1;
            }
            Err(error) => {
                assert!(
                    error.contains("cannot be written as one")
                        || error.contains("native support is issue #332")
                        // An inferred occasion process refuses model events by name (#293).
                        || error.contains("not supported beside model-triggered events")
                        // The lowering makes a generic_ode, which lumped effects beside an
                        // occasion block have no loop for (#512).
                        || error.contains("the model runs as a generic_ode"),
                    "{name}: {error}"
                );
                refused_by_name += 1;
            }
        }
    }
    eprintln!("native {native}, lowered {lowered}, refused {refused_by_name}");
    assert!(
        native >= 5 && lowered >= 5 && refused_by_name >= 3,
        "{native} {lowered} {refused_by_name}"
    );
}

fn components_kind(model: &Value) -> Value {
    model["scientific_model"]["components"][0]["kind"].clone()
}

/// Issue #326, Stage 8: a model-level `dose_values` block of a single-route kernel becomes its
/// lowered route's own (the two are mutually exclusive on a route set); a smooth-imputed
/// covariate, which the closed form resamples at events and a generic_ode reads continuously, is
/// refused by the lowering by name.
#[test]
fn the_lowering_moves_model_dose_values_and_refuses_a_smooth_covariate() {
    let read = |path: &str| -> Value {
        let path = format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let mark = json!([{"id": "mark", "trigger": {"kind": "state_start"},
                       "events": [{"delay": {"source": "literal", "value": 1.0},
                                   "unit": {"symbol": "h"}, "action": {"kind": "breakpoint"}}]}]);
    let mut model = read("fixtures/one_compartment_oral.model.json");
    let science = &mut model["scientific_model"];
    science["individual_parameters"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "LAG_i", "unit": {"symbol": "h"},
                     "expression": {"op": "constant", "value": 0.5}}));
    science["dose_values"] = json!({"lag": {"source": "individual", "id": "LAG_i"}});
    science["model_events"] = mark.clone();
    // The plan keeps the authored model (issue #388); the lowering it executes moves the block.
    let plan = compile(&model).unwrap();
    assert!(plan.model.dose_values.is_some());
    assert!(matches!(
        plan.kernel,
        mantra_model::CompiledComponent::GenericOde(_)
    ));
    let (lowered, _) = mantra_model::composition::lower::lower_model(&plan.model).unwrap();
    assert!(lowered.dose_values.is_none());
    let dosing = serde_json::to_value(&lowered.components[0]).unwrap()["dosing"].clone();
    assert_eq!(
        dosing["extravascular"]["dose_values"]["lag"]["id"], "LAG_i",
        "{dosing}"
    );
    let mut smooth =
        read("validation/covariates_time_varying/fixtures/oracle_smooth_one_compartment_linear.model.json");
    smooth["scientific_model"]["model_events"] = mark;
    let error = compile(&smooth).unwrap_err();
    assert!(error.contains("is smooth-imputed"), "{error}");
}
