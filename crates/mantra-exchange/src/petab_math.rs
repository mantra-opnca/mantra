//! PEtab v2 math expressions (issue #329, slice 3): the infix grammar of the PEtab v2 data format
//! read into a tree, and written out as SBML MathML (an observable formula, a condition's target
//! value), as a MANTRA expression (a noise formula), or folded to a number (a covariate target).
//!
//! Precedence, loosest first: `||`; `&&`; `==` `!=`; `<` `<=` `>` `>=`; `+` `-`; `*` `/`; unary
//! `+` `-` `!`; `^`. So `-2^2` is `-(2^2)`. A chain of `^` with no parentheses (`a^b^c`) and a
//! chain of comparisons are refused by name rather than given an associativity the reader may not
//! share. `inf` is a number, `time` the simulated time, `true` and `false` booleans.

use std::collections::BTreeSet;

use serde_json::{json, Value};

/// A parsed expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Ast {
    Number(f64),
    Boolean(bool),
    Symbol(String),
    Unary(Unary, Box<Ast>),
    Binary(Binary, Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unary {
    Negate,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    And,
    Or,
}

impl Binary {
    fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Less
                | Self::LessEqual
                | Self::Greater
                | Self::GreaterEqual
                | Self::Equal
                | Self::NotEqual
        )
    }

    fn mathml(self) -> &'static str {
        match self {
            Self::Add => "plus",
            Self::Subtract => "minus",
            Self::Multiply => "times",
            Self::Divide => "divide",
            Self::Power => "power",
            Self::Less => "lt",
            Self::LessEqual => "leq",
            Self::Greater => "gt",
            Self::GreaterEqual => "geq",
            Self::Equal => "eq",
            Self::NotEqual => "neq",
            Self::And => "and",
            Self::Or => "or",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Name(String),
    Operator(&'static str),
    Open,
    Close,
    Comma,
}

const OPERATORS: [&str; 15] = [
    "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "^", "<", ">", "!", "=",
];

fn tokens(text: &str) -> Result<Vec<Token>, String> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    i = j;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let literal = &text[start..i];
            let value: f64 = literal
                .parse()
                .map_err(|_| format!("`{literal}` is not a number"))?;
            out.push(Token::Number(value));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token::Name(text[start..i].to_string()));
        } else if c == '(' {
            out.push(Token::Open);
            i += 1;
        } else if c == ')' {
            out.push(Token::Close);
            i += 1;
        } else if c == ',' {
            out.push(Token::Comma);
            i += 1;
        } else if let Some(op) = OPERATORS.iter().find(|op| text[i..].starts_with(**op)) {
            if *op == "=" {
                return Err("`=` is not an operator (equality is `==`)".into());
            }
            out.push(Token::Operator(op));
            i += op.len();
        } else {
            return Err(format!("`{c}` is not part of PEtab's math grammar"));
        }
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
}

type Level = fn(&mut Parser) -> Result<Ast, String>;

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at)
    }

    fn operator(&self) -> Option<&'static str> {
        match self.peek() {
            Some(Token::Operator(op)) => Some(op),
            _ => None,
        }
    }

    fn next(&mut self) -> Option<Token> {
        let token = self.tokens.get(self.at).cloned();
        self.at += 1;
        token
    }

    fn binary_level(&mut self, operators: &[(&str, Binary)], lower: Level) -> Result<Ast, String> {
        let mut left = lower(self)?;
        while let Some(op) = self.operator() {
            let Some((_, binary)) = operators.iter().find(|(o, _)| *o == op) else {
                break;
            };
            self.at += 1;
            let right = lower(self)?;
            if binary.is_comparison() {
                if let Ast::Binary(inner, ..) = &left {
                    if inner.is_comparison() {
                        return Err(
                            "a chain of comparisons is not read: write each with `&&`".into()
                        );
                    }
                }
            }
            left = Ast::Binary(*binary, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn or(&mut self) -> Result<Ast, String> {
        self.binary_level(&[("||", Binary::Or)], Self::and)
    }

    fn and(&mut self) -> Result<Ast, String> {
        self.binary_level(&[("&&", Binary::And)], Self::equality)
    }

    fn equality(&mut self) -> Result<Ast, String> {
        self.binary_level(
            &[("==", Binary::Equal), ("!=", Binary::NotEqual)],
            Self::comparison,
        )
    }

    fn comparison(&mut self) -> Result<Ast, String> {
        self.binary_level(
            &[
                ("<", Binary::Less),
                ("<=", Binary::LessEqual),
                (">", Binary::Greater),
                (">=", Binary::GreaterEqual),
            ],
            Self::sum,
        )
    }

    fn sum(&mut self) -> Result<Ast, String> {
        self.binary_level(
            &[("+", Binary::Add), ("-", Binary::Subtract)],
            Self::product,
        )
    }

    fn product(&mut self) -> Result<Ast, String> {
        self.binary_level(
            &[("*", Binary::Multiply), ("/", Binary::Divide)],
            Self::unary,
        )
    }

    fn unary(&mut self) -> Result<Ast, String> {
        match self.operator() {
            Some("-") => {
                self.at += 1;
                Ok(Ast::Unary(Unary::Negate, Box::new(self.unary()?)))
            }
            Some("+") => {
                self.at += 1;
                self.unary()
            }
            Some("!") => {
                self.at += 1;
                Ok(Ast::Unary(Unary::Not, Box::new(self.unary()?)))
            }
            _ => self.power(),
        }
    }

    /// `base ^ exponent`, the exponent a signed primary: `a^-b` is read, `a^b^c` is refused.
    fn power(&mut self) -> Result<Ast, String> {
        let base = self.primary()?;
        if self.operator() != Some("^") {
            return Ok(base);
        }
        self.at += 1;
        let mut negations = 0;
        while matches!(self.operator(), Some("-") | Some("+")) {
            if self.operator() == Some("-") {
                negations += 1;
            }
            self.at += 1;
        }
        let mut exponent = self.primary()?;
        if self.operator() == Some("^") {
            return Err("a chain of `^` is not read: parenthesize it".into());
        }
        for _ in 0..negations {
            exponent = Ast::Unary(Unary::Negate, Box::new(exponent));
        }
        Ok(Ast::Binary(
            Binary::Power,
            Box::new(base),
            Box::new(exponent),
        ))
    }

    fn primary(&mut self) -> Result<Ast, String> {
        match self.next() {
            Some(Token::Number(value)) => Ok(Ast::Number(value)),
            Some(Token::Open) => {
                let inner = self.or()?;
                match self.next() {
                    Some(Token::Close) => Ok(inner),
                    _ => Err("a `(` is not closed".into()),
                }
            }
            Some(Token::Name(name)) => {
                if self.peek() == Some(&Token::Open) {
                    self.at += 1;
                    let mut args = Vec::new();
                    if self.peek() == Some(&Token::Close) {
                        self.at += 1;
                    } else {
                        loop {
                            args.push(self.or()?);
                            match self.next() {
                                Some(Token::Comma) => continue,
                                Some(Token::Close) => break,
                                _ => return Err(format!("the call `{name}(` is not closed")),
                            }
                        }
                    }
                    return Ok(Ast::Call(name, args));
                }
                Ok(match name.as_str() {
                    "inf" => Ast::Number(f64::INFINITY),
                    "true" => Ast::Boolean(true),
                    "false" => Ast::Boolean(false),
                    "nan" => return Err("`nan` is not a PEtab number".into()),
                    _ => Ast::Symbol(name),
                })
            }
            Some(other) => Err(format!("unexpected `{}`", describe(&other))),
            None => Err("the expression ends early".into()),
        }
    }
}

fn describe(token: &Token) -> String {
    match token {
        Token::Number(v) => format!("{v}"),
        Token::Name(n) => n.clone(),
        Token::Operator(o) => (*o).to_string(),
        Token::Open => "(".into(),
        Token::Close => ")".into(),
        Token::Comma => ",".into(),
    }
}

/// Parses one PEtab math expression.
pub fn parse(text: &str) -> Result<Ast, String> {
    let tokens = tokens(text)?;
    if tokens.is_empty() {
        return Err("the expression is empty".into());
    }
    let mut parser = Parser { tokens, at: 0 };
    let ast = parser.or()?;
    if parser.at < parser.tokens.len() {
        return Err(format!(
            "unexpected `{}` after a complete expression",
            describe(&parser.tokens[parser.at])
        ));
    }
    Ok(ast)
}

impl Ast {
    /// Every symbol read, `time` included.
    pub fn symbols(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Number(_) | Self::Boolean(_) => {}
            Self::Symbol(s) => {
                out.insert(s.clone());
            }
            Self::Unary(_, a) => a.symbols(out),
            Self::Binary(_, a, b) => {
                a.symbols(out);
                b.symbols(out);
            }
            Self::Call(_, args) => args.iter().for_each(|a| a.symbols(out)),
        }
    }

    pub fn symbol_set(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.symbols(&mut out);
        out
    }

    /// The expression with each symbol `substitute` answers replaced.
    pub fn substitute(&self, substitute: &dyn Fn(&str) -> Option<Ast>) -> Ast {
        match self {
            Self::Symbol(s) => substitute(s).unwrap_or_else(|| self.clone()),
            Self::Number(_) | Self::Boolean(_) => self.clone(),
            Self::Unary(op, a) => Self::Unary(*op, Box::new(a.substitute(substitute))),
            Self::Binary(op, a, b) => Self::Binary(
                *op,
                Box::new(a.substitute(substitute)),
                Box::new(b.substitute(substitute)),
            ),
            Self::Call(name, args) => Self::Call(
                name.clone(),
                args.iter().map(|a| a.substitute(substitute)).collect(),
            ),
        }
    }
}

fn arity(name: &str, args: &[Ast], expected: usize) -> Result<(), String> {
    if args.len() == expected {
        Ok(())
    } else {
        Err(format!(
            "`{name}` takes {expected} argument(s), not {}",
            args.len()
        ))
    }
}

/// The functions written as a MathML element of the same name.
const SAME_NAMED: [&str; 14] = [
    "exp", "abs", "sin", "cos", "tan", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "arcsinh", "arccosh", "arctanh",
];

/// The reciprocal functions, written `1 / f(x)` (an equivalent rewrite).
const RECIPROCALS: [(&str, &str); 6] = [
    ("cot", "tan"),
    ("sec", "cos"),
    ("csc", "sin"),
    ("coth", "tanh"),
    ("sech", "cosh"),
    ("csch", "sinh"),
];

fn number_mathml(value: f64) -> Result<String, String> {
    if value.is_finite() {
        Ok(format!("<cn>{value:?}</cn>"))
    } else {
        Err("an infinite number has no place in a model expression".into())
    }
}

/// The terms of `a op b op c ...` as the parser nests it, `((a op b) op c)`, in order. Written as
/// one n-ary element they are folded from the left as before; nested, a sum over a few hundred
/// species passes the JSON reader's depth (issue #479).
fn chain<'a>(op: Binary, left: &'a Ast, right: &'a Ast) -> Vec<&'a Ast> {
    let mut terms = vec![right];
    let mut rest = left;
    while let Ast::Binary(inner, a, b) = rest {
        if *inner != op {
            break;
        }
        terms.push(b);
        rest = a;
    }
    terms.push(rest);
    terms.reverse();
    terms
}

/// SBML Level 3 MathML content for the expression (no `<math>` wrapper).
pub fn mathml(ast: &Ast) -> Result<String, String> {
    Ok(match ast {
        Ast::Number(v) => number_mathml(*v)?,
        Ast::Boolean(_) => return Err("a boolean literal is not read in a model expression".into()),
        Ast::Symbol(s) if s == "time" => "<csymbol encoding=\"text\" \
             definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol>"
            .to_string(),
        Ast::Symbol(s) => format!("<ci>{s}</ci>"),
        Ast::Unary(Unary::Negate, a) => format!("<apply><minus/>{}</apply>", mathml(a)?),
        Ast::Unary(Unary::Not, a) => format!("<apply><not/>{}</apply>", mathml(a)?),
        Ast::Binary(op @ (Binary::Add | Binary::Multiply), a, b) => {
            let terms: Result<Vec<String>, String> =
                chain(*op, a, b).into_iter().map(mathml).collect();
            format!("<apply><{}/>{}</apply>", op.mathml(), terms?.concat())
        }
        Ast::Binary(op, a, b) => format!(
            "<apply><{}/>{}{}</apply>",
            op.mathml(),
            mathml(a)?,
            mathml(b)?
        ),
        Ast::Call(name, args) => call_mathml(name, args)?,
    })
}

fn call_mathml(name: &str, args: &[Ast]) -> Result<String, String> {
    let one = |element: &str| -> Result<String, String> {
        arity(name, args, 1)?;
        Ok(format!("<apply><{element}/>{}</apply>", mathml(&args[0])?))
    };
    if SAME_NAMED.contains(&name) {
        return one(name);
    }
    if let Some((_, base)) = RECIPROCALS.iter().find(|(n, _)| *n == name) {
        arity(name, args, 1)?;
        return Ok(format!(
            "<apply><divide/><cn>1.0</cn><apply><{base}/>{}</apply></apply>",
            mathml(&args[0])?
        ));
    }
    match name {
        "sqrt" => one("root"),
        "ln" => one("ln"),
        "log" if args.len() == 1 => one("ln"),
        "log" => {
            arity(name, args, 2)?;
            Ok(format!(
                "<apply><log/><logbase>{}</logbase>{}</apply>",
                mathml(&args[1])?,
                mathml(&args[0])?
            ))
        }
        "log10" => one("log"),
        "log2" => {
            arity(name, args, 1)?;
            Ok(format!(
                "<apply><log/><logbase><cn>2.0</cn></logbase>{}</apply>",
                mathml(&args[0])?
            ))
        }
        "pow" => {
            arity(name, args, 2)?;
            Ok(format!(
                "<apply><power/>{}{}</apply>",
                mathml(&args[0])?,
                mathml(&args[1])?
            ))
        }
        "min" | "max" => {
            if args.len() < 2 {
                return Err(format!("`{name}` takes at least two arguments"));
            }
            let inner: Result<Vec<String>, String> = args.iter().map(mathml).collect();
            Ok(format!("<apply><{name}/>{}</apply>", inner?.concat()))
        }
        "sign" => {
            arity(name, args, 1)?;
            let x = mathml(&args[0])?;
            Ok(format!(
                "<piecewise><piece><cn>1.0</cn><apply><gt/>{x}<cn>0.0</cn></apply></piece>\
                 <piece><cn>-1.0</cn><apply><lt/>{x}<cn>0.0</cn></apply></piece>\
                 <otherwise><cn>0.0</cn></otherwise></piecewise>"
            ))
        }
        "piecewise" => {
            if args.len().is_multiple_of(2) {
                return Err(
                    "a `piecewise` with no final otherwise value is not read (PEtab \
                     `piecewise(value, condition, ..., otherwise)`)"
                        .into(),
                );
            }
            let mut out = String::from("<piecewise>");
            for pair in args[..args.len() - 1].chunks(2) {
                out.push_str(&format!(
                    "<piece>{}{}</piece>",
                    mathml(&pair[0])?,
                    mathml(&pair[1])?
                ));
            }
            out.push_str(&format!(
                "<otherwise>{}</otherwise></piecewise>",
                mathml(&args[args.len() - 1])?
            ));
            Ok(out)
        }
        other => Err(format!(
            "the function `{other}` has no translation here (the inverse reciprocal functions \
             and any function PEtab does not name are refused)"
        )),
    }
}

/// A MANTRA expression for a noise formula: `resolve` gives each symbol's leaf, or refuses it.
pub fn expression(
    ast: &Ast,
    resolve: &dyn Fn(&str) -> Result<Value, String>,
) -> Result<Value, String> {
    let e = |a: &Ast| expression(a, resolve);
    let terms = |op: Binary, a: &Ast, b: &Ast| -> Result<Vec<Value>, String> {
        chain(op, a, b).into_iter().map(e).collect()
    };
    Ok(match ast {
        Ast::Number(v) if v.is_finite() => json!({"op": "constant", "value": v}),
        Ast::Number(_) => return Err("an infinite number in a noise formula".into()),
        Ast::Boolean(_) => return Err("a boolean in a noise formula".into()),
        Ast::Symbol(s) => resolve(s)?,
        Ast::Unary(Unary::Negate, a) => json!({"op": "negate", "arg": e(a)?}),
        Ast::Unary(Unary::Not, _) => return Err("a logical operator in a noise formula".into()),
        Ast::Binary(op, a, b) => match op {
            Binary::Add => json!({"op": "add", "args": terms(*op, a, b)?}),
            Binary::Subtract => json!({"op": "subtract", "left": e(a)?, "right": e(b)?}),
            Binary::Multiply => json!({"op": "multiply", "args": terms(*op, a, b)?}),
            Binary::Divide => json!({"op": "divide", "numerator": e(a)?, "denominator": e(b)?}),
            Binary::Power => crate::mathml::power(e(a)?, e(b)?),
            _ => return Err(format!("the operator `{}` in a noise formula", op.mathml())),
        },
        Ast::Call(name, args) => {
            let one = |op: &str| -> Result<Value, String> {
                arity(name, args, 1)?;
                Ok(json!({"op": op, "arg": e(&args[0])?}))
            };
            let log_base = |x: Value, base: f64| {
                json!({"op": "divide", "numerator": {"op": "log", "arg": x},
                       "denominator": {"op": "constant", "value": mantra_types::math::ln(base)}})
            };
            match name.as_str() {
                "exp" | "sqrt" | "abs" => one(name)?,
                "ln" => one("log")?,
                "log" if args.len() == 1 => one("log")?,
                "log" => {
                    arity(name, args, 2)?;
                    json!({"op": "divide", "numerator": {"op": "log", "arg": e(&args[0])?},
                           "denominator": {"op": "log", "arg": e(&args[1])?}})
                }
                "log10" => {
                    arity(name, args, 1)?;
                    log_base(e(&args[0])?, 10.0)
                }
                "log2" => {
                    arity(name, args, 1)?;
                    log_base(e(&args[0])?, 2.0)
                }
                "pow" => {
                    arity(name, args, 2)?;
                    crate::mathml::power(e(&args[0])?, e(&args[1])?)
                }
                "min" | "max" => {
                    if args.len() < 2 {
                        return Err(format!("`{name}` takes at least two arguments"));
                    }
                    let mut folded = e(&args[0])?;
                    for arg in &args[1..] {
                        folded = json!({"op": name, "left": folded, "right": e(arg)?});
                    }
                    folded
                }
                other => {
                    return Err(format!(
                        "the function `{other}` is not read in a noise formula"
                    ))
                }
            }
        }
    })
}

/// The expression's value where every symbol has one, or why it has none.
pub fn evaluate(ast: &Ast, value_of: &dyn Fn(&str) -> Result<f64, String>) -> Result<f64, String> {
    use mantra_types::math;
    let v = |a: &Ast| evaluate(a, value_of);
    let truth = |x: f64| x != 0.0;
    let flag = |b: bool| if b { 1.0 } else { 0.0 };
    Ok(match ast {
        Ast::Number(x) => *x,
        Ast::Boolean(b) => flag(*b),
        Ast::Symbol(s) => value_of(s)?,
        Ast::Unary(Unary::Negate, a) => -v(a)?,
        Ast::Unary(Unary::Not, a) => flag(!truth(v(a)?)),
        Ast::Binary(op, a, b) => {
            let (x, y) = (v(a)?, v(b)?);
            match op {
                Binary::Add => x + y,
                Binary::Subtract => x - y,
                Binary::Multiply => x * y,
                Binary::Divide => x / y,
                Binary::Power => math::powf(x, y),
                Binary::Less => flag(x < y),
                Binary::LessEqual => flag(x <= y),
                Binary::Greater => flag(x > y),
                Binary::GreaterEqual => flag(x >= y),
                Binary::Equal => flag(x == y),
                Binary::NotEqual => flag(x != y),
                Binary::And => flag(truth(x) && truth(y)),
                Binary::Or => flag(truth(x) || truth(y)),
            }
        }
        Ast::Call(name, args) => {
            let values: Vec<f64> = args.iter().map(v).collect::<Result<_, _>>()?;
            let one = |f: fn(f64) -> f64| -> Result<f64, String> {
                arity(name, args, 1)?;
                Ok(f(values[0]))
            };
            match name.as_str() {
                "exp" => one(math::exp)?,
                "sqrt" => one(f64::sqrt)?,
                "abs" => one(f64::abs)?,
                "log" if values.len() == 2 => math::ln(values[0]) / math::ln(values[1]),
                "log" | "ln" => one(math::ln)?,
                "log10" => one(math::log10)?,
                "log2" => one(math::log2)?,
                "pow" => {
                    arity(name, args, 2)?;
                    math::powf(values[0], values[1])
                }
                "min" if values.len() >= 2 => values.iter().copied().fold(f64::INFINITY, f64::min),
                "max" if values.len() >= 2 => {
                    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                }
                "sin" => one(math::sin)?,
                "cos" => one(math::cos)?,
                "tan" => one(math::tan)?,
                "sign" => one(|x| {
                    if x > 0.0 {
                        1.0
                    } else if x < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                })?,
                other => return Err(format!("the function `{other}` is not folded to a number")),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(name: &str) -> Ast {
        Ast::Symbol(name.into())
    }

    fn none(_: &str) -> Result<f64, String> {
        Err("none".into())
    }

    #[test]
    fn precedence_binds_power_above_negation_and_products_above_sums() {
        let value = |text: &str| evaluate(&parse(text).unwrap(), &none).unwrap();
        assert_eq!(value("-2^2"), -4.0);
        assert_eq!(value("2^-1"), 0.5);
        assert_eq!(value("1 + 2 * 3"), 7.0);
        assert_eq!(value("(1 + 2) * 3"), 9.0);
        assert_eq!(value("8 / 4 / 2"), 1.0);
        assert_eq!(value("1 - 2 - 3"), -4.0);
        assert_eq!(value("1 < 2 && !(3 < 2) || false"), 1.0);
        assert_eq!(value("1.5e-1 * 2E1"), 3.0);
        assert_eq!(value("sign(-3) + max(1, 4, 2)"), 3.0);
        assert_eq!(
            parse("a * b + c").unwrap(),
            Ast::Binary(
                Binary::Add,
                Box::new(Ast::Binary(
                    Binary::Multiply,
                    Box::new(s("a")),
                    Box::new(s("b"))
                )),
                Box::new(s("c"))
            )
        );
        assert_eq!(parse("inf").unwrap(), Ast::Number(f64::INFINITY));
    }

    #[test]
    fn ambiguous_and_malformed_expressions_are_refused_by_name() {
        for (text, needle) in [
            ("a^b^c", "chain of `^`"),
            ("a < b < c", "chain of comparisons"),
            ("a = b", "`=` is not an operator"),
            ("a b", "after a complete expression"),
            ("(a", "not closed"),
            ("f(a", "not closed"),
            ("a $ b", "not part of PEtab"),
            ("nan", "`nan`"),
            ("", "empty"),
        ] {
            let error = parse(text).unwrap_err();
            assert!(error.contains(needle), "{text}: {error}");
        }
    }

    #[test]
    fn mathml_names_each_function_and_refuses_what_it_cannot_write() {
        let written = |text: &str| mathml(&parse(text).unwrap());
        assert_eq!(
            written("log10(x)").unwrap(),
            "<apply><log/><ci>x</ci></apply>"
        );
        assert_eq!(written("log(x)").unwrap(), "<apply><ln/><ci>x</ci></apply>");
        assert_eq!(
            written("sec(x)").unwrap(),
            "<apply><divide/><cn>1.0</cn><apply><cos/><ci>x</ci></apply></apply>"
        );
        assert_eq!(
            written("x^2").unwrap(),
            "<apply><power/><ci>x</ci><cn>2.0</cn></apply>"
        );
        assert!(written("time").unwrap().contains("symbols/time"));
        assert!(written("arccot(x)").unwrap_err().contains("arccot"));
        assert!(written("piecewise(1, x > 0)")
            .unwrap_err()
            .contains("otherwise"));
        assert!(written("x * inf").unwrap_err().contains("infinite"));
    }

    /// A sum over a few hundred species stays one level deep, in the order it was written, and only
    /// its own operator is gathered (issue #479).
    #[test]
    fn a_long_sum_is_one_n_ary_element_in_its_own_order() {
        let written = |text: &str| mathml(&parse(text).unwrap()).unwrap();
        assert_eq!(
            written("a + b * c * d + (e + f) - g"),
            "<apply><minus/><apply><plus/><ci>a</ci><apply><times/><ci>b</ci><ci>c</ci><ci>d</ci>\
             </apply><apply><plus/><ci>e</ci><ci>f</ci></apply></apply><ci>g</ci></apply>"
        );
        let names: Vec<String> = (0..400).map(|i| format!("2 * s{i}")).collect();
        let ast = parse(&names.join(" + ")).unwrap();
        assert_eq!(mathml(&ast).unwrap().matches("<plus/>").count(), 1);
        let leaf = |name: &str| -> Result<Value, String> { Ok(json!({"op": "fixed", "id": name})) };
        let value = expression(&ast, &leaf).unwrap();
        let args = value["args"].as_array().unwrap();
        assert_eq!(args.len(), 400);
        assert_eq!(args[399]["args"][1]["id"], "s399");
        // The nested form of these 400 terms does not come back from the JSON reader.
        serde_json::from_str::<Value>(&value.to_string()).unwrap();
    }

    #[test]
    fn noise_expressions_resolve_every_symbol_through_the_caller() {
        let resolve = |name: &str| -> Result<Value, String> {
            match name {
                "obs" => Ok(json!({"op": "prediction"})),
                "sd" => Ok(json!({"op": "fixed", "id": "sd"})),
                other => Err(format!("`{other}`")),
            }
        };
        let value = expression(&parse("sqrt(sd^2 + (0.1*obs)^2)").unwrap(), &resolve).unwrap();
        assert_eq!(value["op"], "sqrt");
        assert!(expression(&parse("k * 2").unwrap(), &resolve)
            .unwrap_err()
            .contains("`k`"));
        let max = expression(&parse("max(sd, 1, 2)").unwrap(), &resolve).unwrap();
        assert_eq!(max["op"], "max");
        assert_eq!(max["left"]["op"], "max");
    }
}
