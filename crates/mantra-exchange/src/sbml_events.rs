//! SBML events (issue #479) as rules triggered by a condition (`docs/model-events.md`): the
//! trigger, with its initial value and persistence, the delay, the priority, which SBML and the
//! grammar both order from the largest down, and the assignments, all given at once.
//!
//! **What an event changes is a state.** A species already is one, held in amount: a value SBML
//! gives as a concentration is multiplied by the size its compartment has just before the event's
//! assignments, one of which may change that size (the test suite's case 01779). A parameter, a compartment or a stoichiometry an event changes is a state of zero
//! rate, or of its rate rule's.
//!
//! **What is refused by name** here: a concentration computed where the event fires whose
//! compartment may have another size where it is applied. What depends on the trajectory (an order SBML leaves to chance, a trigger
//! that is touched and not crossed) is refused by the solve.

use std::collections::BTreeSet;

use mantra_interop::TranslationClass;
use roxmltree::Node;
use serde_json::{json, Value};

use crate::mathml::{Resolve, Translator};
use crate::sbml::{
    boolean, child, elements, fresh, list, moves, number_of, Certificate, Context, Model, Symbol,
};

/// The symbols the events of a `<model>` change. An assignment without math changes nothing.
pub(crate) fn changed(model: Node<'_, '_>) -> BTreeSet<String> {
    list(model, "listOfEvents", "event")
        .into_iter()
        .flat_map(|event| list(event, "listOfEventAssignments", "eventAssignment"))
        .filter(|assignment| child(*assignment, "math").is_some())
        .filter_map(|assignment| assignment.attribute("variable").map(str::to_string))
        .collect()
}

/// The states an expression reads.
fn states_read(value: &Value, into: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            if map.get("op").and_then(Value::as_str) == Some("state") {
                into.extend(map.get("id").and_then(Value::as_str).map(str::to_string));
            }
            map.values().for_each(|inner| states_read(inner, into));
        }
        Value::Array(items) => items.iter().for_each(|inner| states_read(inner, into)),
        _ => {}
    }
}

/// The math of an element's child `of`, where it has both.
fn math_of<'a, 'input>(node: Node<'a, 'input>, of: &str) -> Option<Node<'a, 'input>> {
    child(node, of).and_then(|part| child(part, "math"))
}

/// The document's events as the package's model event rules, in document order.
pub(crate) fn rules<'a, 'input>(
    model: Node<'a, 'input>,
    symbols: &Model<'a, 'input>,
    translator: &Translator<'_, 'a, 'input>,
    level3: bool,
    taken: &mut BTreeSet<String>,
    certificate: &mut Certificate,
) -> Result<Vec<Value>, String> {
    let events = list(model, "listOfEvents", "event");
    let mut rules = Vec::new();
    for (position, event) in events.iter().enumerate() {
        let declared = event.attribute("id").map(str::to_string);
        let id = declared.unwrap_or_else(|| fresh(format!("event_{}", position + 1), taken));
        let named = |e: String| format!("event `{id}`: {e}");
        for part in elements(*event) {
            let part = part.tag_name().name();
            if !matches!(
                part,
                "trigger"
                    | "delay"
                    | "priority"
                    | "listOfEventAssignments"
                    | "notes"
                    | "annotation"
            ) {
                return Err(named(format!("the element <{part}> is not read")));
            }
        }
        let context = Context::dynamics(symbols, translator);
        let read = |math: Node<'a, 'input>| translator.math(math, &context);
        let mut dropped = |why: &str| {
            certificate.add(
                format!("event {id}"),
                TranslationClass::EquivalentRewrite,
                format!("{why}: not declared"),
            );
        };
        let Some(trigger) = child(*event, "trigger") else {
            dropped("has no trigger, so it never fires (Level 3 Version 2)");
            continue;
        };
        let Some(condition) = child(trigger, "math") else {
            dropped("its trigger has no math, so it never fires (Level 3 Version 2)");
            continue;
        };
        let clauses = translator
            .condition(condition, &context)
            .and_then(|condition| condition.clauses())
            .map_err(|e| named(format!("its trigger: {e}")))?;
        if clauses.is_empty() {
            dropped("its trigger never holds");
            continue;
        }
        let any: Vec<Value> = clauses
            .into_iter()
            .map(|all| match all.is_empty() {
                // A trigger that always holds.
                true => {
                    json!({"all": [{"cmp": "ge", "lhs": number_of(1.0), "rhs": number_of(0.0)}]})
                }
                false => json!({"all": all}),
            })
            .collect();
        let default = (!level3).then_some(true);
        let initial = boolean(trigger, "initialValue", default).map_err(named)?;
        let persistent = boolean(trigger, "persistent", default).map_err(named)?;
        let at_trigger = boolean(*event, "useValuesFromTriggerTime", default).map_err(named)?;

        // What it gives, as SBML reads each symbol.
        let mut given: Vec<(String, Value)> = Vec::new();
        for assignment in list(*event, "listOfEventAssignments", "eventAssignment") {
            let variable = assignment
                .attribute("variable")
                .ok_or_else(|| named("an assignment without a variable".into()))?;
            if let Some(math) = child(assignment, "math") {
                let value =
                    read(math).map_err(|e| named(format!("what it gives `{variable}`: {e}")))?;
                given.push((variable.to_string(), value));
            }
        }
        if given.is_empty() {
            dropped("changes nothing");
            continue;
        }
        let delay = match math_of(*event, "delay") {
            Some(math) => read(math).map_err(|e| named(format!("its delay: {e}")))?,
            None => number_of(0.0),
        };
        let at_once = delay["value"].as_f64() == Some(0.0);
        // What another event may change between this one's firing and its assignments.
        let elsewhere: BTreeSet<String> = events
            .iter()
            .filter(|other| *other != event)
            .flat_map(|other| list(*other, "listOfEventAssignments", "eventAssignment"))
            .filter_map(|assignment| assignment.attribute("variable").map(str::to_string))
            .collect();
        // The size just before the assignments, whatever the same event makes of it.
        let size_of = |compartment: &str| -> Result<Value, String> {
            let size = context.symbol(compartment)?;
            let mut read = BTreeSet::new();
            states_read(&size, &mut read);
            if at_trigger && moves(&size) && (!at_once || !read.is_disjoint(&elsewhere)) {
                return Err(format!(
                    "its values are computed where it fires, and the size of `{compartment}` may \
                     be another where they are given: not held"
                ));
            }
            Ok(size)
        };
        let mut targets = Vec::new();
        for (variable, value) in &given {
            let Some(Symbol::State {
                state,
                per_size,
                from,
            }) = symbols.symbols.get(variable)
            else {
                return Err(named(format!(
                    "it changes `{variable}`, which a rule sets or the model does not declare"
                )));
            };
            let mut value = value.clone();
            if let Some(compartment) = per_size {
                let size = size_of(compartment)
                    .map_err(|e| named(format!("what it gives `{variable}`: {e}")))?;
                value = json!({"op": "multiply", "args": [value, size]});
            }
            if let Some(from) = from {
                value = json!({"op": "subtract", "left": value, "right": from});
            }
            targets.push(json!({"compartment": state, "value": value}));
        }
        let unit = symbols.time_unit.as_ref().ok_or_else(|| {
            named("the model declares no time unit UCUM can express: pass --time-unit".into())
        })?;
        let mut trigger_json = json!({
            "kind": "condition",
            "when": {"any": any},
            "initial_value": initial,
            "persistent": persistent,
        });
        if let Some(math) = math_of(*event, "priority") {
            trigger_json["precedence"] =
                read(math).map_err(|e| named(format!("its priority: {e}")))?;
        }
        let mut emitted = json!({
            "delay": match delay["value"].as_f64() {
                Some(value) => json!({"source": "literal", "value": value}),
                None => json!({"source": "expression", "expression": delay}),
            },
            "unit": {"symbol": unit},
            "action": {"kind": "assign", "targets": targets},
        });
        if targets.iter().any(|target| moves(&target["value"])) {
            emitted["state_read"] = json!(if at_trigger {
                "at_trigger"
            } else {
                "before_application"
            });
        }
        rules.push(json!({"id": id, "trigger": trigger_json, "events": [emitted]}));
    }
    if !rules.is_empty() {
        certificate.add(
            "events",
            TranslationClass::EquivalentRewrite,
            "each event is a model event rule triggered by a condition; a parameter, compartment \
             or stoichiometry an event changes is held as a state, and events due together whose \
             order SBML leaves to chance are refused where the order matters",
        );
    }
    Ok(rules)
}
