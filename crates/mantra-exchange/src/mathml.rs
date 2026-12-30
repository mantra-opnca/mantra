//! The MathML content subset SBML Core uses, read into MANTRA's expression grammar (JSON).
//!
//! Held: `cn` (integer, real, e-notation, rational), `ci`, the `time` and `avogadro` symbols,
//! `pi` and `exponentiale`, and `apply` of `plus`, `minus`, `times`, `divide`, `power`, `root`,
//! `exp`, `ln`, `log`, `abs`, `min`, `max`, the trigonometric and hyperbolic functions and their
//! inverses, a call of a declared function definition (inlined) and, where the resolver has it, the
//! `rateOf` symbol. A boolean is read whole ([`Condition`]) from `gt`, `geq`, `lt`, `leq`, `eq`,
//! `neq`, `and`, `or`, `xor`, `not`, `implies`, a `piecewise` of booleans and the boolean constants.
//! It chooses between the pieces of a `piecewise` as nested `select`s, where it reads no state; it
//! is one or zero where a number is read; and it triggers an event as clauses of comparisons.
//! Everything else is refused by its element name.

use std::collections::BTreeMap;

use roxmltree::Node;
use serde_json::{json, Value};

/// A declared function definition: its bound variables and its body.
#[derive(Clone)]
pub struct Lambda<'a, 'input> {
    pub parameters: Vec<String>,
    pub body: Node<'a, 'input>,
}

/// What a translation resolves a name and the time symbol to.
pub trait Resolve {
    /// The expression a model symbol reads.
    fn symbol(&self, id: &str) -> Result<Value, String>;
    /// The expression the `time` symbol reads.
    fn time(&self) -> Result<Value, String>;
    /// The expression of the rate a model symbol changes at.
    fn rate_of(&self, _id: &str) -> Result<Value, String> {
        Err("the rateOf symbol is not held".into())
    }
}

/// The most clauses an event's trigger is written out as.
const MAX_CLAUSES: usize = 256;

/// A boolean, its comparisons as the grammar writes them (`gt`, `ge` and `eq`).
#[derive(Debug, Clone)]
pub enum Condition {
    Holds(bool),
    Compare {
        cmp: &'static str,
        lhs: Value,
        rhs: Value,
    },
    Not(Box<Condition>),
    All(Vec<Condition>),
    Any(Vec<Condition>),
}

impl Condition {
    fn compare(cmp: &'static str, lhs: Value, rhs: Value) -> Self {
        Self::Compare { cmp, lhs, rhs }
    }

    fn not(self) -> Self {
        Self::Not(Box::new(self))
    }

    /// Whether this comparison holds exactly where `other` does not, as each is written.
    fn opposes(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Compare { cmp, lhs, rhs },
                Self::Compare {
                    cmp: other,
                    lhs: left,
                    rhs: right,
                },
            ) => {
                matches!((*cmp, *other), ("gt", "ge") | ("ge", "gt")) && lhs == right && rhs == left
            }
            _ => false,
        }
    }

    /// The condition as clauses: it holds where every comparison of one of them does. No clause
    /// is a condition that never holds, an empty one a condition that always does.
    pub fn clauses(&self) -> Result<Vec<Vec<Value>>, String> {
        self.written_out(false)
    }

    fn written_out(&self, negated: bool) -> Result<Vec<Vec<Value>>, String> {
        let one =
            |cmp: &str, lhs: &Value, rhs: &Value| vec![json!({"cmp": cmp, "lhs": lhs, "rhs": rhs})];
        let clauses = match (self, negated) {
            (Self::Holds(holds), _) if *holds != negated => vec![Vec::new()],
            (Self::Holds(_), _) => Vec::new(),
            (Self::Compare { cmp, lhs, rhs }, false) => vec![one(cmp, lhs, rhs)],
            (Self::Compare { cmp, lhs, rhs }, true) => match *cmp {
                "gt" => vec![one("ge", rhs, lhs)],
                "ge" => vec![one("gt", rhs, lhs)],
                _ => vec![one("gt", lhs, rhs), one("gt", rhs, lhs)],
            },
            (Self::Not(inner), _) => inner.written_out(!negated)?,
            (Self::All(parts), false) | (Self::Any(parts), true) => {
                let mut product: Vec<Vec<Value>> = vec![Vec::new()];
                for part in parts {
                    let part = part.written_out(negated)?;
                    if product.len() * part.len() > MAX_CLAUSES {
                        return Err(format!(
                            "a condition of more than {MAX_CLAUSES} clauses is not held"
                        ));
                    }
                    product = product
                        .iter()
                        .flat_map(|clause| {
                            part.iter()
                                .map(|more| clause.iter().chain(more).cloned().collect())
                        })
                        .collect();
                }
                product
            }
            (Self::Any(parts), false) | (Self::All(parts), true) => {
                let mut sum = Vec::new();
                for part in parts {
                    sum.extend(part.written_out(negated)?);
                }
                sum
            }
        };
        if clauses.len() > MAX_CLAUSES {
            return Err(format!(
                "a condition of more than {MAX_CLAUSES} clauses is not held"
            ));
        }
        Ok(clauses)
    }

    /// `then` where the condition holds, else `otherwise`, as nested `select`s.
    fn choose(&self, then: Value, otherwise: Value) -> Result<Value, String> {
        match self {
            Self::Holds(true) => Ok(then),
            Self::Holds(false) => Ok(otherwise),
            Self::Not(inner) => inner.choose(otherwise, then),
            Self::All(parts) => {
                let mut acc = then;
                for part in parts.iter().rev() {
                    acc = part.choose(acc, otherwise.clone())?;
                }
                Ok(acc)
            }
            Self::Any(parts) => {
                let mut acc = otherwise;
                for part in parts.iter().rev() {
                    acc = part.choose(then.clone(), acc)?;
                }
                Ok(acc)
            }
            Self::Compare { cmp, lhs, rhs } => {
                if reads_state(lhs) || reads_state(rhs) {
                    return Err(
                        "a piecewise condition that reads a species or other state (a switch the \
                         solver would have to locate) is not held"
                            .into(),
                    );
                }
                // Beside the time a parameter sets when the branch changes, a switch instant that
                // moves with it (`docs/model-ir.md`, "Switch instants that move with the
                // parameters").
                let switch = *cmp != "eq" && (reads_time(lhs) || reads_time(rhs));
                if let Some(id) = read_parameter(lhs)
                    .or_else(|| read_parameter(rhs))
                    .filter(|_| !switch)
                {
                    return Err(format!(
                        "a piecewise condition that reads the parameter `{id}` and not the time is \
                         not held (its branch would jump where the parameter crosses a value)"
                    ));
                }
                Ok(json!({"op": "select", "cmp": cmp, "lhs": lhs, "rhs": rhs,
                          "then": then, "otherwise": otherwise}))
            }
        }
    }
}

/// The MathML elements whose value is a boolean.
fn is_boolean(head: &str) -> bool {
    matches!(
        head,
        "eq" | "neq" | "gt" | "geq" | "lt" | "leq" | "and" | "or" | "not" | "xor" | "implies"
    )
}

/// A translator over one document's function definitions.
pub struct Translator<'f, 'a, 'input> {
    pub functions: &'f BTreeMap<String, Lambda<'a, 'input>>,
    /// Set where an expression of the initial instant read the time, which is 0 there.
    pub initial_time: std::cell::Cell<bool>,
}

fn elements<'a, 'input>(node: Node<'a, 'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|n| n.is_element())
}

fn name<'a>(node: Node<'a, '_>) -> &'a str {
    node.tag_name().name()
}

/// The number an expression of numbers alone is.
fn known(value: &Value) -> Option<f64> {
    fn literal(value: &Value) -> bool {
        match value {
            Value::Object(map) => {
                !matches!(
                    map.get("op").and_then(Value::as_str),
                    Some("time" | "covariate")
                ) && map.values().all(literal)
            }
            Value::Array(items) => items.iter().all(literal),
            _ => true,
        }
    }
    if !literal(value) {
        return None;
    }
    let expression = serde_json::from_value(value.clone()).ok()?;
    mantra_model::mu_reference::evaluate_data_expression(&expression, &BTreeMap::new()).ok()
}

/// A function of numbers alone as its number: it has a value where its derivative has none
/// (`arcsin(1)`), and nothing moves it. Arithmetic stays as it is written.
fn folded(value: Value) -> Value {
    if matches!(
        value.get("op").and_then(Value::as_str),
        None | Some("constant" | "negate" | "add" | "multiply" | "subtract" | "divide")
    ) {
        return value;
    }
    match known(&value) {
        Some(number) if number.is_finite() => constant(number),
        _ => value,
    }
}

/// The largest integer exponent written out as a product.
const PRODUCT_EXPONENT: f64 = 8.0;

/// A power. The grammar's `pow` refuses a negative base whatever the exponent, where an integer
/// power of one has a value, so a literal integer exponent is written as the product it is.
pub fn power(base: Value, exponent: Value) -> Value {
    match known(&exponent) {
        Some(n) if n.fract() == 0.0 && (1.0..=PRODUCT_EXPONENT).contains(&n.abs()) => {
            let product = if n.abs() == 1.0 {
                base
            } else {
                json!({"op": "multiply", "args": vec![base; n.abs() as usize]})
            };
            if n > 0.0 {
                product
            } else {
                json!({"op": "divide", "numerator": constant(1.0), "denominator": product})
            }
        }
        _ => json!({"op": "pow", "base": base, "exponent": exponent}),
    }
}

fn constant(value: f64) -> Value {
    json!({"op": "constant", "value": value})
}

/// The first parameter an expression reads (a fixed or individual parameter, or a random
/// effect): a condition on one is refused, since the grammar's `select` compares time, data and
/// constants only and its branch never moves with a parameter.
fn read_parameter(value: &Value) -> Option<String> {
    match value {
        Value::Object(map) => {
            if matches!(
                map.get("op").and_then(Value::as_str),
                Some("fixed" | "individual" | "random_effect")
            ) {
                return map.get("id").and_then(Value::as_str).map(str::to_string);
            }
            map.values().find_map(read_parameter)
        }
        Value::Array(items) => items.iter().find_map(read_parameter),
        _ => None,
    }
}

/// Whether an expression reads the time.
fn reads_time(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some("time") || map.values().any(reads_time)
        }
        Value::Array(items) => items.iter().any(reads_time),
        _ => false,
    }
}

/// Whether an expression reads a state: a condition on one is refused.
pub fn reads_state(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            map.get("op").and_then(Value::as_str) == Some("state") || map.values().any(reads_state)
        }
        Value::Array(items) => items.iter().any(reads_state),
        _ => false,
    }
}

impl<'f, 'a, 'input> Translator<'f, 'a, 'input> {
    /// The expression of a `<math>` element (or of its one child).
    pub fn math(&self, math: Node<'a, 'input>, resolve: &dyn Resolve) -> Result<Value, String> {
        let node = if name(math) == "math" {
            let mut children = elements(math);
            let first = children
                .next()
                .ok_or_else(|| "an empty <math> element".to_string())?;
            if children.next().is_some() {
                return Err("a <math> element with more than one child".into());
            }
            first
        } else {
            math
        };
        self.expression(node, resolve, None)
    }

    /// The boolean of a `<math>` element.
    pub fn condition(
        &self,
        math: Node<'a, 'input>,
        resolve: &dyn Resolve,
    ) -> Result<Condition, String> {
        let mut children = elements(math);
        match (children.next(), children.next()) {
            (Some(node), None) => self.boolean(node, resolve, None),
            _ => Err("a <math> element without exactly one child".into()),
        }
    }

    fn expression(
        &self,
        node: Node<'a, 'input>,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Value, String> {
        match name(node) {
            "cn" => number(node).map(constant),
            "ci" => {
                let id = node.text().unwrap_or("").trim();
                match scope {
                    Some(bound) => bound.get(id).cloned().ok_or_else(|| {
                        format!(
                            "a function definition's body reads `{id}`, which is not one of its \
                             arguments"
                        )
                    }),
                    None => resolve.symbol(id),
                }
            }
            "csymbol" => self.csymbol(node, resolve),
            "pi" => Ok(constant(std::f64::consts::PI)),
            "exponentiale" => Ok(constant(std::f64::consts::E)),
            "true" => Ok(constant(1.0)),
            "false" => Ok(constant(0.0)),
            "piecewise" => self.piecewise(node, resolve, scope),
            "apply" => self.apply(node, resolve, scope).map(folded),
            "semantics" => {
                // The first child is the content; annotations are dropped by the caller's entry.
                let first = elements(node)
                    .next()
                    .ok_or_else(|| "an empty <semantics> element".to_string())?;
                self.expression(first, resolve, scope)
            }
            other => Err(format!(
                "the MathML element <{other}> is not in the subset SBML import reads"
            )),
        }
    }

    fn csymbol(&self, node: Node<'a, 'input>, resolve: &dyn Resolve) -> Result<Value, String> {
        let url = node.attribute("definitionURL").unwrap_or("");
        if url.ends_with("/time") {
            resolve.time()
        } else if url.ends_with("/avogadro") {
            // The value the SBML specification fixes, not the later exact one of the SI.
            Ok(constant(6.022_141_79e23))
        } else if url.ends_with("/delay") {
            Err("the delay symbol (a delay differential equation) is not held".into())
        } else if url.ends_with("/rateOf") {
            Err("the rateOf symbol is not held".into())
        } else {
            Err(format!("the MathML symbol `{url}` is not held"))
        }
    }

    fn arguments(
        &self,
        nodes: &[Node<'a, 'input>],
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Vec<Value>, String> {
        nodes
            .iter()
            .map(|n| self.expression(*n, resolve, scope))
            .collect()
    }

    fn apply(
        &self,
        node: Node<'a, 'input>,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Value, String> {
        let mut children: Vec<Node<'a, 'input>> = elements(node).collect();
        if children.is_empty() {
            return Err("an empty <apply> element".into());
        }
        let head = children.remove(0);
        let qualifier = |wanted: &str| children.iter().find(|c| name(**c) == wanted).copied();
        let operands: Vec<Node<'a, 'input>> = children
            .iter()
            .filter(|c| !matches!(name(**c), "bvar" | "degree" | "logbase"))
            .copied()
            .collect();
        let head_name = name(head);
        // An <apply> around nothing but another is a pair of brackets.
        if head_name == "apply" && children.is_empty() {
            return self.expression(head, resolve, scope);
        }
        if head_name == "ci" {
            let (body, bound) = self.call(head, &operands, resolve, scope)?;
            return self.expression(body, resolve, Some(&bound));
        }
        if head_name == "csymbol" {
            let url = head.attribute("definitionURL").unwrap_or("");
            if url.ends_with("/rateOf") {
                return match (operands.as_slice(), scope) {
                    ([one], None) if name(*one) == "ci" => {
                        resolve.rate_of(one.text().unwrap_or("").trim())
                    }
                    _ => Err(
                        "the rateOf symbol of anything but one symbol of the model is not \
                              held"
                            .into(),
                    ),
                };
            }
            return self.csymbol(head, resolve).and_then(|_| {
                Err("a MathML symbol applied as a function is not held".to_string())
            });
        }
        if is_boolean(head_name) {
            return self
                .boolean(node, resolve, scope)?
                .choose(constant(1.0), constant(0.0));
        }
        let args = self.arguments(&operands, resolve, scope)?;
        let count = args.len();
        let one = |op: &str| -> Result<Value, String> {
            if count != 1 {
                return Err(format!("<{head_name}> takes one argument, given {count}"));
            }
            Ok(json!({"op": op, "arg": args[0].clone()}))
        };
        match head_name {
            "plus" => Ok(match count {
                0 => constant(0.0),
                1 => args[0].clone(),
                _ => json!({"op": "add", "args": args}),
            }),
            "times" => Ok(match count {
                0 => constant(1.0),
                1 => args[0].clone(),
                _ => json!({"op": "multiply", "args": args}),
            }),
            "minus" => match count {
                1 => Ok(json!({"op": "negate", "arg": args[0].clone()})),
                2 => {
                    Ok(json!({"op": "subtract", "left": args[0].clone(), "right": args[1].clone()}))
                }
                _ => Err(format!("<minus> takes one or two arguments, given {count}")),
            },
            "divide" if count == 2 => Ok(
                json!({"op": "divide", "numerator": args[0].clone(), "denominator": args[1].clone()}),
            ),
            "power" if count == 2 => Ok(power(args[0].clone(), args[1].clone())),
            "root" if count == 1 => match qualifier("degree") {
                None => Ok(json!({"op": "sqrt", "arg": args[0].clone()})),
                Some(degree) => {
                    let inner = elements(degree)
                        .next()
                        .ok_or_else(|| "an empty <degree>".to_string())?;
                    let degree = self.expression(inner, resolve, scope)?;
                    Ok(json!({"op": "pow", "base": args[0].clone(),
                              "exponent": {"op": "divide", "numerator": constant(1.0),
                                           "denominator": degree}}))
                }
            },
            "exp" => one("exp"),
            "ln" => one("log"),
            "log" if count == 1 => {
                let base = match qualifier("logbase") {
                    None => constant(10.0),
                    Some(base) => {
                        let inner = elements(base)
                            .next()
                            .ok_or_else(|| "an empty <logbase>".to_string())?;
                        self.expression(inner, resolve, scope)?
                    }
                };
                Ok(json!({"op": "divide",
                          "numerator": {"op": "log", "arg": args[0].clone()},
                          "denominator": {"op": "log", "arg": base}}))
            }
            "abs" => one("abs"),
            "sin" => one("sin"),
            "cos" => one("cos"),
            "tan" => one("tan"),
            "arcsin" => one("asin"),
            "arccos" => one("acos"),
            "arctan" => one("atan"),
            "sinh" => one("sinh"),
            "cosh" => one("cosh"),
            "tanh" => one("tanh"),
            "arcsinh" => one("asinh"),
            "arccosh" => one("acosh"),
            "arctanh" => one("atanh"),
            // The reciprocal functions, and their inverses at the reciprocal.
            "sec" | "csc" | "cot" | "sech" | "csch" | "coth" => {
                let of = match head_name {
                    "sec" => "cos",
                    "csc" => "sin",
                    "cot" => "tan",
                    "sech" => "cosh",
                    "csch" => "sinh",
                    _ => "tanh",
                };
                Ok(json!({"op": "divide", "numerator": constant(1.0), "denominator": one(of)?}))
            }
            "arcsec" | "arccsc" | "arccot" | "arcsech" | "arccsch" | "arccoth" => {
                let of = match head_name {
                    "arcsec" => "acos",
                    "arccsc" => "asin",
                    "arccot" => "atan",
                    "arcsech" => "acosh",
                    "arccsch" => "asinh",
                    _ => "atanh",
                };
                let [of_one] = args.as_slice() else {
                    return Err(format!("<{head_name}> takes one argument, given {count}"));
                };
                Ok(
                    json!({"op": of, "arg": {"op": "divide", "numerator": constant(1.0),
                                            "denominator": of_one}}),
                )
            }
            // Step functions: their value where every argument is a number, and refused elsewhere,
            // where their jumps would have to be located.
            "floor" | "ceiling" | "factorial" | "quotient" | "rem" => {
                let numbers: Option<Vec<f64>> = args.iter().map(known).collect();
                let value = match (head_name, numbers.as_deref()) {
                    ("floor", Some([x])) => x.floor(),
                    ("ceiling", Some([x])) => x.ceil(),
                    ("factorial", Some([x])) if *x >= 0.0 && *x <= 170.0 && x.fract() == 0.0 => {
                        (1..=*x as u32).map(f64::from).product()
                    }
                    ("quotient", Some([a, b])) => (a / b).trunc(),
                    ("rem", Some([a, b])) => a % b,
                    _ => {
                        return Err(format!(
                            "the MathML function <{head_name}> (with {count} arguments) of \
                             anything but numbers it is defined for is not in the subset SBML \
                             import reads"
                        ))
                    }
                };
                if !value.is_finite() {
                    return Err(format!("<{head_name}> of these numbers is not finite"));
                }
                Ok(constant(value))
            }
            "min" | "max" if count >= 1 => {
                let mut iter = args.into_iter();
                let mut acc = iter.next().unwrap_or(Value::Null);
                for next in iter {
                    acc = json!({"op": head_name, "left": acc, "right": next});
                }
                Ok(acc)
            }
            other => Err(format!(
                "the MathML function <{other}> (with {count} arguments) is not in the subset SBML \
                 import reads"
            )),
        }
    }

    /// The body of the function definition `head` names and its arguments' values.
    #[allow(clippy::type_complexity)]
    fn call(
        &self,
        head: Node<'a, 'input>,
        operands: &[Node<'a, 'input>],
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<(Node<'a, 'input>, BTreeMap<String, Value>), String> {
        let id = head.text().unwrap_or("").trim();
        let lambda = self.functions.get(id).ok_or_else(|| {
            format!("`{id}` is applied as a function but no function definition declares it")
        })?;
        if lambda.parameters.len() != operands.len() {
            return Err(format!(
                "function `{id}` takes {} arguments and is applied to {}",
                lambda.parameters.len(),
                operands.len()
            ));
        }
        let values = self.arguments(operands, resolve, scope)?;
        let bound = lambda.parameters.iter().cloned().zip(values).collect();
        Ok((lambda.body, bound))
    }

    fn piecewise(
        &self,
        node: Node<'a, 'input>,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Value, String> {
        let mut pieces = Vec::new();
        let mut otherwise = None;
        for child in elements(node) {
            match name(child) {
                "piece" => {
                    let parts: Vec<Node<'a, 'input>> = elements(child).collect();
                    if parts.len() != 2 {
                        return Err("a <piece> without exactly a value and a condition".into());
                    }
                    pieces.push((
                        self.expression(parts[0], resolve, scope)?,
                        self.boolean(parts[1], resolve, scope)?,
                    ));
                }
                "otherwise" => {
                    let inner = elements(child)
                        .next()
                        .ok_or_else(|| "an empty <otherwise>".to_string())?;
                    otherwise = Some(self.expression(inner, resolve, scope)?);
                }
                other => return Err(format!("<{other}> inside <piecewise>")),
            }
        }
        // Without an <otherwise> the value is undefined where no piece holds. Where an earlier
        // piece holds exactly where the last does not, there is no such place.
        let mut acc =
            match (otherwise, pieces.split_last()) {
                (Some(value), _) => value,
                (None, Some(((value, last), earlier)))
                    if earlier.iter().any(|(_, condition)| condition.opposes(last)) =>
                {
                    let value = value.clone();
                    pieces.pop();
                    value
                }
                _ => return Err(
                    "a piecewise with no <otherwise> (undefined where no piece holds) is not held"
                        .into(),
                ),
            };
        for (value, condition) in pieces.into_iter().rev() {
            acc = condition.choose(value, acc)?;
        }
        Ok(acc)
    }

    /// A boolean expression. A number where a boolean is read holds unless it is zero.
    fn boolean(
        &self,
        node: Node<'a, 'input>,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Condition, String> {
        let number = || -> Result<Condition, String> {
            let value = self.expression(node, resolve, scope)?;
            Ok(match value["value"].as_f64() {
                Some(value) if value.is_finite() => Condition::Holds(value != 0.0),
                _ => Condition::compare("eq", value, constant(0.0)).not(),
            })
        };
        match name(node) {
            "true" => return Ok(Condition::Holds(true)),
            "false" => return Ok(Condition::Holds(false)),
            "piecewise" => return self.boolean_pieces(node, resolve, scope),
            "apply" => {}
            _ => return number(),
        }
        let mut children: Vec<Node<'a, 'input>> = elements(node).collect();
        if children.is_empty() {
            return Err("an empty condition".into());
        }
        let head = children.remove(0);
        let parts = || {
            children
                .iter()
                .map(|part| self.boolean(*part, resolve, scope))
                .collect::<Result<Vec<Condition>, String>>()
        };
        Ok(match name(head) {
            "ci" => {
                let (body, bound) = self.call(head, &children, resolve, scope)?;
                self.boolean(body, resolve, Some(&bound))?
            }
            "and" => Condition::All(parts()?),
            "or" => Condition::Any(parts()?),
            "xor" => parts()?.into_iter().fold(Condition::Holds(false), |a, b| {
                Condition::Any(vec![
                    Condition::All(vec![a.clone(), b.clone().not()]),
                    Condition::All(vec![a.not(), b]),
                ])
            }),
            "not" if children.len() == 1 => parts()?.remove(0).not(),
            "implies" if children.len() == 2 => {
                let mut parts = parts()?;
                let then = parts.remove(1);
                Condition::Any(vec![parts.remove(0).not(), then])
            }
            head @ ("eq" | "neq" | "gt" | "geq" | "lt" | "leq") => {
                if children.len() < 2 || (head == "neq" && children.len() != 2) {
                    return Err(format!(
                        "a <{head}> condition over {} arguments is not held",
                        children.len()
                    ));
                }
                let sides = self.arguments(&children, resolve, scope)?;
                let mut pairs: Vec<Condition> = sides
                    .windows(2)
                    .map(|pair| {
                        let (a, b) = (pair[0].clone(), pair[1].clone());
                        match head {
                            "eq" => Condition::compare("eq", a, b),
                            "neq" => Condition::compare("eq", a, b).not(),
                            "gt" => Condition::compare("gt", a, b),
                            "geq" => Condition::compare("ge", a, b),
                            "lt" => Condition::compare("gt", b, a),
                            _ => Condition::compare("ge", b, a),
                        }
                    })
                    .collect();
                if pairs.len() == 1 {
                    pairs.remove(0)
                } else {
                    Condition::All(pairs)
                }
            }
            head if is_boolean(head) => {
                return Err(format!(
                    "a <{head}> condition over {} arguments is not held",
                    children.len()
                ))
            }
            _ => number()?,
        })
    }

    /// A `piecewise` whose pieces are booleans.
    fn boolean_pieces(
        &self,
        node: Node<'a, 'input>,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Condition, String> {
        let mut acc = None;
        let children: Vec<Node<'a, 'input>> = elements(node).collect();
        for child in children.into_iter().rev() {
            let parts: Vec<Node<'a, 'input>> = elements(child).collect();
            acc = Some(match (name(child), parts.as_slice(), acc) {
                ("otherwise", [value], None) => self.boolean(*value, resolve, scope)?,
                ("piece", [value, condition], Some(otherwise)) => {
                    let value = self.boolean(*value, resolve, scope)?;
                    let condition = self.boolean(*condition, resolve, scope)?;
                    Condition::Any(vec![
                        Condition::All(vec![condition.clone(), value]),
                        Condition::All(vec![condition.not(), otherwise]),
                    ])
                }
                _ => {
                    return Err(
                        "a piecewise of conditions without a last <otherwise> is not held".into(),
                    )
                }
            });
        }
        acc.ok_or_else(|| "an empty <piecewise>".to_string())
    }
}

/// The value of a `<cn>` element.
fn number(node: Node<'_, '_>) -> Result<f64, String> {
    let kind = node.attribute("type").unwrap_or("real");
    let parts: Vec<String> = node
        .children()
        .filter(|c| c.is_text())
        .map(|c| c.text().unwrap_or("").trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    let parse = |text: &str| -> Result<f64, String> {
        let value: f64 = text
            .parse()
            .map_err(|_| format!("`{text}` is not a number"))?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(format!("the number `{text}` is not finite"))
        }
    };
    match (kind, parts.as_slice()) {
        ("integer" | "real" | "double", [one]) => parse(one),
        ("e-notation", [mantissa, exponent]) => parse(&format!("{mantissa}e{exponent}")),
        ("rational", [numerator, denominator]) => Ok(parse(numerator)? / parse(denominator)?),
        _ => Err(format!(
            "a <cn type=\"{kind}\"> of {} parts is not held",
            parts.len()
        )),
    }
}
