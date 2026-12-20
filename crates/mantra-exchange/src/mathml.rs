//! The MathML content subset SBML Core uses, read into MANTRA's expression grammar (JSON).
//!
//! Held: `cn` (integer, real, e-notation, rational), `ci`, the `time` and `avogadro` symbols,
//! `pi` and `exponentiale`, and `apply` of `plus`, `minus`, `times`, `divide`, `power`, `root`,
//! `exp`, `ln`, `log`, `abs`, `min`, `max`, the trigonometric and hyperbolic functions and their
//! inverses, and a call of a declared function definition (inlined). `piecewise` becomes nested
//! `select`s over `gt`, `geq`, `lt`, `leq`, `eq`, `neq`, `and`, `or`, `not` and the boolean
//! constants, where no condition reads a state. Everything else is refused by its element name.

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
}

/// A translator over one document's function definitions.
pub struct Translator<'f, 'a, 'input> {
    pub functions: &'f BTreeMap<String, Lambda<'a, 'input>>,
}

fn elements<'a, 'input>(node: Node<'a, 'input>) -> impl Iterator<Item = Node<'a, 'input>> {
    node.children().filter(|n| n.is_element())
}

fn name<'a>(node: Node<'a, '_>) -> &'a str {
    node.tag_name().name()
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
            "piecewise" => self.piecewise(node, resolve, scope),
            "apply" => self.apply(node, resolve, scope),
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
            Ok(constant(6.022_140_76e23))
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
        if head_name == "ci" {
            let id = head.text().unwrap_or("").trim().to_string();
            let lambda = self.functions.get(&id).ok_or_else(|| {
                format!("`{id}` is applied as a function but no function definition declares it")
            })?;
            if lambda.parameters.len() != operands.len() {
                return Err(format!(
                    "function `{id}` takes {} arguments and is applied to {}",
                    lambda.parameters.len(),
                    operands.len()
                ));
            }
            let values = self.arguments(&operands, resolve, scope)?;
            let bound: BTreeMap<String, Value> =
                lambda.parameters.iter().cloned().zip(values).collect();
            return self.expression(lambda.body, resolve, Some(&bound));
        }
        if head_name == "csymbol" {
            return self.csymbol(head, resolve).and_then(|_| {
                Err("a MathML symbol applied as a function is not held".to_string())
            });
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
            "power" if count == 2 => {
                Ok(json!({"op": "pow", "base": args[0].clone(), "exponent": args[1].clone()}))
            }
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
            "min" | "max" if count >= 1 => {
                let mut iter = args.into_iter();
                let mut acc = iter.next().unwrap_or(Value::Null);
                for next in iter {
                    acc = json!({"op": head_name, "left": acc, "right": next});
                }
                Ok(acc)
            }
            "eq" | "neq" | "gt" | "geq" | "lt" | "leq" | "and" | "or" | "not" | "xor" => Err(
                format!("a boolean <{head_name}> outside a piecewise condition is not held"),
            ),
            other => Err(format!(
                "the MathML function <{other}> (with {count} arguments) is not in the subset SBML \
                 import reads"
            )),
        }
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
                    pieces.push((self.expression(parts[0], resolve, scope)?, parts[1]));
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
        let mut acc = otherwise.ok_or_else(|| {
            "a piecewise with no <otherwise> (undefined where no piece holds) is not held"
                .to_string()
        })?;
        for (value, condition) in pieces.into_iter().rev() {
            acc = self.condition(condition, value, acc, resolve, scope)?;
        }
        Ok(acc)
    }

    /// `then` where `condition` holds, else `otherwise`, as nested `select`s.
    fn condition(
        &self,
        condition: Node<'a, 'input>,
        then: Value,
        otherwise: Value,
        resolve: &dyn Resolve,
        scope: Option<&BTreeMap<String, Value>>,
    ) -> Result<Value, String> {
        match name(condition) {
            "true" => return Ok(then),
            "false" => return Ok(otherwise),
            "apply" => {}
            other => return Err(format!("a piecewise condition <{other}> is not held")),
        }
        let mut children: Vec<Node<'a, 'input>> = elements(condition).collect();
        if children.is_empty() {
            return Err("an empty piecewise condition".into());
        }
        let head = name(children.remove(0)).to_string();
        match head.as_str() {
            "and" => {
                let mut acc = then;
                for part in children.into_iter().rev() {
                    acc = self.condition(part, acc, otherwise.clone(), resolve, scope)?;
                }
                Ok(acc)
            }
            "or" => {
                let mut acc = otherwise;
                for part in children.into_iter().rev() {
                    acc = self.condition(part, then.clone(), acc, resolve, scope)?;
                }
                Ok(acc)
            }
            "not" if children.len() == 1 => {
                self.condition(children[0], otherwise, then, resolve, scope)
            }
            "eq" | "neq" | "gt" | "geq" | "lt" | "leq" => {
                if children.len() != 2 {
                    return Err(format!(
                        "a <{head}> condition over {} arguments is not held",
                        children.len()
                    ));
                }
                let a = self.expression(children[0], resolve, scope)?;
                let b = self.expression(children[1], resolve, scope)?;
                if reads_state(&a) || reads_state(&b) {
                    return Err(
                        "a piecewise condition that reads a species or other state (a switch the \
                         solver would have to locate) is not held"
                            .into(),
                    );
                }
                if let Some(id) = read_parameter(&a).or_else(|| read_parameter(&b)) {
                    return Err(format!(
                        "a piecewise condition that reads the parameter `{id}` is not held (a \
                         select compares time and constants, so its branch would not move with \
                         the parameter)"
                    ));
                }
                let select = |cmp: &str, lhs: Value, rhs: Value, then: Value, otherwise: Value| {
                    json!({"op": "select", "cmp": cmp, "lhs": lhs, "rhs": rhs,
                           "then": then, "otherwise": otherwise})
                };
                Ok(match head.as_str() {
                    "eq" => select("eq", a, b, then, otherwise),
                    "neq" => select("eq", a, b, otherwise, then),
                    "gt" => select("gt", a, b, then, otherwise),
                    "geq" => select("ge", a, b, then, otherwise),
                    "lt" => select("gt", b, a, then, otherwise),
                    _ => select("ge", b, a, then, otherwise),
                })
            }
            other => Err(format!("a piecewise condition <{other}> is not held")),
        }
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
