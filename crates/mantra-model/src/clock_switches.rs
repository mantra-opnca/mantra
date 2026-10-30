//! Where a `generic_ode`'s dynamics switch in time (issue #303).
//!
//! A nonsmooth function of the event time inside the dynamics (`select` on `time`, `max`, `min`,
//! `abs` or `relu` of something that reads it) changes the right-hand side at an instant the
//! integrator must stop at: stepping across it silently is not acceptable (an adaptive solver
//! steps over a kink with an error it cannot see, and the step counts then move with the
//! parameters, the issue #34 precedent). Compilation derives each such instant here, as the root
//! of `slope * time + offset`, and the engine stops every solve there. A switch whose instant is
//! not affine in `time`, or whose coefficients are not data, is refused by name: the solver would
//! otherwise have to search for it.

use std::collections::{BTreeMap, BTreeSet};

use mantra_types::{MantraError, Result, SemanticId};

use crate::{expression_reads_time, Expression, SelectComparison};

/// One switch of a `generic_ode`'s dynamics: the right-hand side changes where
/// `slope * time + offset = 0`. Both coefficients read only constants and covariates, so the
/// instant is a function of the subject's data alone.
#[derive(Debug, Clone, PartialEq)]
pub struct ClockSwitch {
    pub slope: Expression,
    pub offset: Expression,
    /// The operation that switches, for messages and introspection (`select`, `max`, ...).
    pub operation: &'static str,
}

/// Every switch in `derivatives`, following individual parameters into their definitions.
pub(crate) fn derive_clock_switches(
    derivatives: &[Expression],
    definitions: &BTreeMap<SemanticId, Expression>,
) -> Result<Vec<ClockSwitch>> {
    let mut switches = Vec::new();
    let mut visited = BTreeSet::new();
    for derivative in derivatives {
        walk(derivative, definitions, &mut visited, &mut switches)?;
    }
    let mut unique: Vec<ClockSwitch> = Vec::new();
    for switch in switches {
        if !unique.contains(&switch) {
            unique.push(switch);
        }
    }
    Ok(unique)
}

fn walk(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    visited: &mut BTreeSet<SemanticId>,
    out: &mut Vec<ClockSwitch>,
) -> Result<()> {
    use Expression as E;
    match expression {
        E::Individual { id } => {
            if visited.insert(id.clone()) {
                if let Some(definition) = definitions.get(id) {
                    walk(definition, definitions, visited, out)?;
                }
            }
            return Ok(());
        }
        E::Select { cmp, lhs, rhs, .. } => {
            let difference = E::Subtract {
                left: lhs.clone(),
                right: rhs.clone(),
            };
            if reads_literal_time(&difference, definitions) && *cmp == SelectComparison::Eq {
                return Err(refusal(
                    "select",
                    "compares the event time for equality, which holds at a single instant",
                ));
            }
            push_switch("select", &difference, definitions, out)?;
        }
        E::Max { left, right } | E::Min { left, right } => {
            let operation = if matches!(expression, E::Max { .. }) {
                "max"
            } else {
                "min"
            };
            let difference = E::Subtract {
                left: left.clone(),
                right: right.clone(),
            };
            push_switch(operation, &difference, definitions, out)?;
        }
        E::Abs { arg } => push_switch("abs", arg, definitions, out)?,
        E::Relu { arg } => push_switch("relu", arg, definitions, out)?,
        _ => {}
    }
    for child in direct_children(expression) {
        walk(&child, definitions, visited, out)?;
    }
    Ok(())
}

/// Records the switch of `operation` at the root of `switching`, when `switching` reads the
/// event time; refuses one whose root is not a data-determined instant.
fn push_switch(
    operation: &'static str,
    switching: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
    out: &mut Vec<ClockSwitch>,
) -> Result<()> {
    // A clock is the event time plus a per-subject constant between its anchor instants, where
    // every solve stops already (issue #303); `has_time_anchor` changes only there.
    let inlined = crate::clocks::clocks_as_data(&inline(switching, definitions));
    if !expression_reads_time(&inlined) {
        return Ok(());
    }
    let Some((slope, offset)) = affine_in_time(&inlined) else {
        return Err(refusal(
            operation,
            "switches where an expression that is not affine in `time` crosses zero, which the \
solver would have to search for",
        ));
    };
    for coefficient in [&slope, &offset] {
        if let Some(leaf) = first_non_data_leaf(coefficient) {
            return Err(refusal(
                operation,
                &format!(
                    "switches at an instant that depends on `{leaf}`, not on the subject's data \
alone; a switch instant that moves with the parameters is not yet supported"
                ),
            ));
        }
    }
    out.push(ClockSwitch {
        slope,
        offset,
        operation,
    });
    Ok(())
}

fn refusal(operation: &str, why: &str) -> MantraError {
    MantraError::Unsupported(format!(
        "a generic_ode derivative applies `{operation}` to the event time and {why} (issue #303)"
    ))
}

/// Whether `expression` reads the event time between anchor instants: a literal `time` or an
/// anchored clock's value, not only a clock's definedness.
fn reads_literal_time(
    expression: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
) -> bool {
    expression_reads_time(&crate::clocks::clocks_as_data(&inline(
        expression,
        definitions,
    )))
}

/// `expression` with every individual parameter replaced by its definition.
fn inline(expression: &Expression, definitions: &BTreeMap<SemanticId, Expression>) -> Expression {
    let mut value = serde_json::to_value(expression).expect("expressions serialize");
    inline_value(&mut value, definitions, &mut BTreeSet::new());
    serde_json::from_value(value).expect("an inlined expression deserializes")
}

fn inline_value(
    value: &mut serde_json::Value,
    definitions: &BTreeMap<SemanticId, Expression>,
    stack: &mut BTreeSet<String>,
) {
    match value {
        serde_json::Value::Object(map) => {
            if map.get("op").and_then(serde_json::Value::as_str) == Some("individual") {
                if let Some(id) = map.get("id").and_then(serde_json::Value::as_str) {
                    if let Some(definition) = definitions.get(&SemanticId(id.to_owned())) {
                        if stack.insert(id.to_owned()) {
                            let mut replacement =
                                serde_json::to_value(definition).expect("expressions serialize");
                            inline_value(&mut replacement, definitions, stack);
                            stack.remove(id);
                            *value = replacement;
                            return;
                        }
                    }
                }
            }
            for child in map.values_mut() {
                inline_value(child, definitions, stack);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                inline_value(item, definitions, stack);
            }
        }
        _ => {}
    }
}

/// `(a, b)` with `expression = a * time + b` and neither reading `time`, or `None` where the
/// expression is not affine in `time`.
fn affine_in_time(expression: &Expression) -> Option<(Expression, Expression)> {
    use Expression as E;
    let zero = || E::Constant { value: 0.0 };
    if !expression_reads_time(expression) {
        return Some((zero(), expression.clone()));
    }
    match expression {
        E::Time { .. } => Some((E::Constant { value: 1.0 }, zero())),
        E::Add { args } => {
            let parts = args
                .iter()
                .map(affine_in_time)
                .collect::<Option<Vec<_>>>()?;
            let (slopes, offsets): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
            Some((E::Add { args: slopes }, E::Add { args: offsets }))
        }
        E::Subtract { left, right } => {
            let (a1, b1) = affine_in_time(left)?;
            let (a2, b2) = affine_in_time(right)?;
            Some((
                E::Subtract {
                    left: Box::new(a1),
                    right: Box::new(a2),
                },
                E::Subtract {
                    left: Box::new(b1),
                    right: Box::new(b2),
                },
            ))
        }
        E::Negate { arg } => {
            let (a, b) = affine_in_time(arg)?;
            Some((
                E::Negate { arg: Box::new(a) },
                E::Negate { arg: Box::new(b) },
            ))
        }
        E::Multiply { args } => {
            let timed: Vec<usize> = (0..args.len())
                .filter(|&i| expression_reads_time(&args[i]))
                .collect();
            let [index] = timed.as_slice() else {
                return None;
            };
            let (a, b) = affine_in_time(&args[*index])?;
            let rest: Vec<Expression> = args
                .iter()
                .enumerate()
                .filter(|(i, _)| i != index)
                .map(|(_, arg)| arg.clone())
                .collect();
            let scaled = |coefficient: Expression| {
                let mut factors = rest.clone();
                factors.push(coefficient);
                E::Multiply { args: factors }
            };
            Some((scaled(a), scaled(b)))
        }
        E::Divide {
            numerator,
            denominator,
        } if !expression_reads_time(denominator) => {
            let (a, b) = affine_in_time(numerator)?;
            Some((
                E::Divide {
                    numerator: Box::new(a),
                    denominator: denominator.clone(),
                },
                E::Divide {
                    numerator: Box::new(b),
                    denominator: denominator.clone(),
                },
            ))
        }
        _ => None,
    }
}

/// The first leaf of `expression` that is not data (a constant or a covariate), named for a
/// message, or `None` where every leaf is data.
fn first_non_data_leaf(expression: &Expression) -> Option<String> {
    let value = serde_json::to_value(expression).ok()?;
    first_non_data(&value)
}

fn first_non_data(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::Object(map) => {
            match map.get("op").and_then(serde_json::Value::as_str) {
                Some("fixed" | "random_effect" | "individual" | "state" | "omega" | "sigma") => {
                    let id = map
                        .get("id")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("?");
                    return Some(id.to_owned());
                }
                Some("has_covariate_occurred") => {
                    return Some("a marker series, which changes in time".to_owned())
                }
                _ => {}
            }
            map.values().find_map(first_non_data)
        }
        serde_json::Value::Array(items) => items.iter().find_map(first_non_data),
        _ => None,
    }
}

/// The direct sub-expressions of `expression`, through its serialized form.
pub(crate) fn direct_children(expression: &Expression) -> Vec<Expression> {
    let Ok(serde_json::Value::Object(map)) = serde_json::to_value(expression) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (key, value) in &map {
        if key == "op" {
            continue;
        }
        collect_expressions(value, &mut out);
    }
    out
}

fn collect_expressions(value: &serde_json::Value, out: &mut Vec<Expression>) {
    match value {
        serde_json::Value::Object(map) if map.contains_key("op") => {
            if let Ok(expression) = serde_json::from_value(value.clone()) {
                out.push(expression);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_expressions(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for child in map.values() {
                collect_expressions(child, out);
            }
        }
        _ => {}
    }
}
