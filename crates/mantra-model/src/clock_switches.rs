//! Where a `generic_ode`'s dynamics switch in time (issue #303).
//!
//! A nonsmooth function of the event time inside the dynamics (`select` on `time`, `max`, `min`,
//! `abs` or `relu` of something that reads it) changes the right-hand side at an instant the
//! integrator must stop at: stepping across it silently is not acceptable (an adaptive solver
//! steps over a kink with an error it cannot see, and the step counts then move with the
//! parameters, the issue #34 precedent). Compilation derives each such instant here, as the root
//! of `slope * time + offset`, and the engine stops every solve there. A switch whose instant is
//! not affine in `time`, or whose coefficients read the state, a covariance cell or a marker, is
//! refused by name: the solver would otherwise have to search for it.
//!
//! A switch whose coefficients read a fixed parameter or a random effect *moves* with them
//! (Stage 5): its instant is a function of the parameters, the solve stops at its current value,
//! and the engine carries the state's derivatives across it by composing the flows of the two
//! sides (`mantra_engine`'s `switch_jumps`). For that, each such switch keeps the node that
//! switches, and compilation decides that node in the dynamics by a data slot holding the side
//! ([`ClockSwitch::side`], `switch_side_id`), which the engine sets per segment.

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
    /// The node that switches, as written (a `select`, `max`, `min`, `abs` or `relu`).
    pub node: Expression,
    /// Whether the instant reads a fixed parameter or a random effect (Stage 5): it is then
    /// computed per evaluation, with its derivatives, rather than once from the data.
    pub moving: bool,
    /// The covariates (and clock slots) the two coefficients read, found once here: a schedule is
    /// laid out per evaluation (issue #448).
    pub covariates: BTreeSet<SemanticId>,
}

/// One instant of a moving switch for one subject (Stage 5): which switch, its time with the
/// derivatives the parameters give it, and which side holds before it.
#[derive(Debug, Clone)]
pub struct MovingSwitchInstant<T> {
    pub switch: usize,
    pub time: T,
    /// Whether `slope * time + offset` is positive before the instant.
    pub before_positive: bool,
}

/// A change of the side of a moving switch for one subject (Stage 5): from `time` on, switch
/// `switch` is on its positive side when `positive`. A change at a root of the switch carries the
/// instant; one at the start of a piece of an anchored clock (or at minus infinity) does not.
#[derive(Debug, Clone)]
pub struct SideChange<T> {
    pub time: f64,
    pub switch: usize,
    pub positive: bool,
    pub instant: Option<MovingSwitchInstant<T>>,
}

impl ClockSwitch {
    /// The node held on one side of its switch: where `slope * time + offset` is positive
    /// (`positive`) or negative. A `select` takes the branch its comparison picks there (`gt` and
    /// `ge` hold on the positive side), `max(l, r)` is `l` where `l - r` is positive, `min(l, r)`
    /// is `r` there, `relu(x)` is `x` or zero and `abs(x)` is `x` or `-x`.
    pub fn side(&self, positive: bool) -> Expression {
        use Expression as E;
        match &self.node {
            E::Select {
                then, otherwise, ..
            } => {
                if positive {
                    (**then).clone()
                } else {
                    (**otherwise).clone()
                }
            }
            E::Max { left, right } => {
                if positive {
                    (**left).clone()
                } else {
                    (**right).clone()
                }
            }
            E::Min { left, right } => {
                if positive {
                    (**right).clone()
                } else {
                    (**left).clone()
                }
            }
            E::Relu { arg } => {
                if positive {
                    (**arg).clone()
                } else {
                    E::Constant { value: 0.0 }
                }
            }
            E::Abs { arg } => {
                if positive {
                    (**arg).clone()
                } else {
                    E::Negate { arg: arg.clone() }
                }
            }
            other => other.clone(),
        }
    }
}

/// `expression` with every smoothed `select` replaced by its blend (`crate::smoothed_select`),
/// innermost first, so the dynamics' switches are the blend's own kinks.
pub(crate) fn expand_smoothing(expression: &Expression) -> Expression {
    let mut value = serde_json::to_value(expression).expect("expressions serialize");
    expand_value(&mut value);
    serde_json::from_value(value).expect("an expanded expression deserializes")
}

fn expand_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            for child in map.values_mut() {
                expand_value(child);
            }
            if map.get("op").and_then(serde_json::Value::as_str) == Some("select")
                && map.get("smoothing").is_some_and(|s| !s.is_null())
            {
                if let Ok(Expression::Select {
                    lhs,
                    rhs,
                    then,
                    otherwise,
                    smoothing: Some(smoothing),
                    ..
                }) = serde_json::from_value::<Expression>(serde_json::Value::Object(map.clone()))
                {
                    *value = serde_json::to_value(crate::smoothed_select(
                        &lhs, &rhs, &then, &otherwise, &smoothing,
                    ))
                    .expect("expressions serialize");
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(expand_value),
        _ => {}
    }
}

/// `expression` with every occurrence of `node` replaced by `replacement` (structural equality).
pub(crate) fn replace_node(
    expression: &Expression,
    node: &Expression,
    replacement: &Expression,
) -> Expression {
    let mut value = serde_json::to_value(expression).expect("expressions serialize");
    let node = serde_json::to_value(node).expect("expressions serialize");
    let replacement = serde_json::to_value(replacement).expect("expressions serialize");
    replace_value(&mut value, &node, &replacement);
    serde_json::from_value(value).expect("a rewritten expression deserializes")
}

fn replace_value(
    value: &mut serde_json::Value,
    node: &serde_json::Value,
    replacement: &serde_json::Value,
) {
    if value == node {
        *value = replacement.clone();
        return;
    }
    match value {
        serde_json::Value::Object(map) => {
            for child in map.values_mut() {
                replace_value(child, node, replacement);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                replace_value(item, node, replacement);
            }
        }
        _ => {}
    }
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
        // A smoothed `select` is its blend, whose `max` and `min` are kinks (issue #303).
        E::Select {
            lhs,
            rhs,
            then,
            otherwise,
            smoothing: Some(smoothing),
            ..
        } => {
            let blend = crate::smoothed_select(lhs, rhs, then, otherwise, smoothing);
            return walk(&blend, definitions, visited, out);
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
            push_switch("select", expression, &difference, definitions, out)?;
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
            push_switch(operation, expression, &difference, definitions, out)?;
        }
        E::Abs { arg } => push_switch("abs", expression, arg, definitions, out)?,
        E::Relu { arg } => push_switch("relu", expression, arg, definitions, out)?,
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
    node: &Expression,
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
    let mut moving = false;
    for coefficient in [&slope, &offset] {
        match first_non_data_leaf(coefficient) {
            None => {}
            Some(Leaf::Parameter) => moving = true,
            Some(Leaf::Other(leaf)) => {
                return Err(refusal(
                    operation,
                    &format!(
                        "switches at an instant that depends on `{leaf}`; a switch instant may \
read the subject's data, fixed parameters and random effects, never the state, a covariance cell or \
a marker, whose instant the solver would have to search for"
                    ),
                ));
            }
        }
    }
    let covariates = [&slope, &offset]
        .into_iter()
        .flat_map(|coefficient| crate::expression_leaf_ids(coefficient, "covariate"))
        .collect();
    out.push(ClockSwitch {
        slope,
        offset,
        operation,
        node: node.clone(),
        moving,
        covariates,
    });
    Ok(())
}

/// Whether `lhs` against `rhs` compares the event time (or a clock) with something that reads a
/// fixed parameter or random effect, individual parameters followed: a switch at an instant that
/// moves with the parameters (Stage 5).
pub(crate) fn is_moving_time_comparison(
    lhs: &Expression,
    rhs: &Expression,
    definitions: &BTreeMap<SemanticId, Expression>,
) -> bool {
    let difference = Expression::Subtract {
        left: Box::new(lhs.clone()),
        right: Box::new(rhs.clone()),
    };
    let inlined = crate::clocks::clocks_as_data(&inline(&difference, definitions));
    expression_reads_time(&inlined)
        && matches!(first_non_data_leaf(&inlined), Some(Leaf::Parameter))
}

/// Whether `lhs` against `rhs` compares the event time (or a clock) with data, fixed parameters,
/// random effects and individual parameters only: a switch in time, which `select` may make
/// wherever the instant is then validated (inside dynamics, by [`derive_clock_switches`]; in a
/// pointwise context, refused when it moves with the parameters).
pub(crate) fn is_time_comparison(lhs: &Expression, rhs: &Expression) -> bool {
    let difference = Expression::Subtract {
        left: Box::new(lhs.clone()),
        right: Box::new(rhs.clone()),
    };
    if !expression_reads_time(&crate::clocks::clocks_as_data(&difference)) {
        return false;
    }
    let mut value = serde_json::to_value(&difference).expect("expressions serialize");
    strip_parameters(&mut value);
    serde_json::from_value::<Expression>(value)
        .map(|stripped| crate::expression_reads_only_data(&stripped))
        .unwrap_or(false)
}

fn strip_parameters(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            if matches!(
                map.get("op").and_then(serde_json::Value::as_str),
                Some("fixed" | "random_effect" | "individual")
            ) {
                *value = serde_json::json!({"op": "constant", "value": 1.0});
                return;
            }
            for child in map.values_mut() {
                strip_parameters(child);
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(strip_parameters),
        _ => {}
    }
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

/// A leaf of a switch coefficient that is not data.
enum Leaf {
    /// A fixed parameter or random effect (an individual parameter is inlined before this):
    /// the switch moves with it.
    Parameter,
    /// Anything else the instant may not read, named for a message.
    Other(String),
}

/// The first leaf of `expression` that is not data (a constant or a covariate), preferring one
/// the instant may not read at all, or `None` where every leaf is data.
fn first_non_data_leaf(expression: &Expression) -> Option<Leaf> {
    let value = serde_json::to_value(expression).ok()?;
    let mut leaves = Vec::new();
    non_data_leaves(&value, &mut leaves);
    let other = leaves
        .iter()
        .position(|leaf| matches!(leaf, Leaf::Other(_)));
    match other {
        Some(index) => Some(leaves.swap_remove(index)),
        None => leaves.into_iter().next(),
    }
}

fn non_data_leaves(value: &serde_json::Value, out: &mut Vec<Leaf>) {
    match value {
        serde_json::Value::Object(map) => {
            let id = || {
                map.get("id")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("?")
                    .to_owned()
            };
            match map.get("op").and_then(serde_json::Value::as_str) {
                Some("fixed" | "random_effect") => return out.push(Leaf::Parameter),
                Some("individual" | "state" | "omega" | "sigma") => {
                    return out.push(Leaf::Other(id()))
                }
                Some("has_covariate_occurred") => {
                    return out.push(Leaf::Other(
                        "a marker series, which changes in time".to_owned(),
                    ))
                }
                _ => {}
            }
            for child in map.values() {
                non_data_leaves(child, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                non_data_leaves(item, out);
            }
        }
        _ => {}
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
